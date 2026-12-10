//! Pre-build binary cache preview (`jix cache-status <target>`).
//!
//! Walks the evaluated derivation closure, checks local `/nix/store` validity via
//! `nix-daemon`, and queries configured binary caches (`cache.nixos.org`, Cachix, S3, etc.)
//! in parallel over a pooled in-process Rust HTTP/HTTPS client (`jix_vm::http`).

use std::collections::{HashMap, HashSet};

use jix_vm::{NixDaemonClient, Vm, collect_drv_closure};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct CachedRemoteHit {
    pub name: String,
    pub out_path: String,
    pub substituter: String,
    pub file_size: u64,
    pub nar_size: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct LocalBuildItem {
    pub name: String,
    pub drv_path: String,
    pub out_path: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CacheStatusReport {
    pub total_outputs: usize,
    pub local_valid: usize,
    pub remote_cached: Vec<CachedRemoteHit>,
    pub will_build_locally: Vec<LocalBuildItem>,
    pub substituters: Vec<String>,
}

/// Check a list of store output paths against the local Nix store (`nix-daemon`) and all
/// configured binary cache substituters in parallel, returning `out_path -> "local" | "<substituter>"`
/// for every path that is already cached.
pub fn find_cached_store_paths(
    vm: &Vm,
    out_paths: &[String],
    store_override: Option<&str>,
    extra_substituters: &[String],
) -> HashMap<String, String> {
    let mut cached: HashMap<String, String> = HashMap::new();
    let mut unique: Vec<String> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for p in out_paths {
        if !p.is_empty() && seen.insert(p.as_str()) {
            unique.push(p.clone());
        }
    }
    if unique.is_empty() {
        return cached;
    }

    let mut substituters: Vec<String> = if vm.config.substituters.is_empty() {
        vec!["https://cache.nixos.org".to_owned()]
    } else {
        vm.config.substituters.clone()
    };
    for s in extra_substituters {
        let trimmed = s.trim_end_matches('/').to_owned();
        if !trimmed.is_empty() && !substituters.contains(&trimmed) {
            substituters.push(trimmed);
        }
    }

    // 1. Local `/nix/store` validity check via single nix-daemon connection (or fs fallback)
    let mut daemon = NixDaemonClient::connect_configured(store_override, &vm.config).ok();
    let mut remaining: Vec<String> = Vec::new();
    for out in unique {
        let valid = if let Some(ref mut client) = daemon {
            client
                .is_valid_path(&out)
                .unwrap_or_else(|_| std::path::Path::new(&out).exists())
        } else {
            std::path::Path::new(&out).exists()
        };
        if valid {
            cached.insert(out, "local".to_owned());
        } else {
            remaining.push(out);
        }
    }
    drop(daemon);

    // 2. Parallel HTTP `.narinfo` probes against each substituter
    for sub in &substituters {
        if remaining.is_empty() {
            break;
        }
        let hashes: Vec<(usize, &str)> = remaining
            .iter()
            .enumerate()
            .filter_map(|(i, out)| extract_store_hash(out).map(|h| (i, h)))
            .collect();
        let hits = query_narinfo_batch(sub, &hashes);
        let mut next_remaining = Vec::with_capacity(remaining.len().saturating_sub(hits.len()));
        for (i, out_path) in remaining.into_iter().enumerate() {
            if hits.contains_key(&i) {
                cached.insert(out_path, sub.clone());
            } else {
                next_remaining.push(out_path);
            }
        }
        remaining = next_remaining;
    }

    cached
}

pub fn check_cache_status(
    vm: &Vm,
    root_drv: &str,
    store_override: Option<&str>,
    extra_substituters: &[String],
) -> CacheStatusReport {
    let raw_closure = collect_drv_closure(vm, root_drv);
    let mut seen = HashSet::new();
    let closure: Vec<(String, String, String)> = raw_closure
        .into_iter()
        .filter(|(_, out, _)| seen.insert(out.clone()))
        .collect();

    let mut substituters: Vec<String> = if vm.config.substituters.is_empty() {
        vec!["https://cache.nixos.org".to_owned()]
    } else {
        vm.config.substituters.clone()
    };
    for s in extra_substituters {
        let trimmed = s.trim_end_matches('/').to_owned();
        if !trimmed.is_empty() && !substituters.contains(&trimmed) {
            substituters.push(trimmed);
        }
    }

    // 1. Check local `/nix/store` validity via a single nix-daemon connection (or fs fallback)
    let mut daemon = NixDaemonClient::connect_configured(store_override, &vm.config).ok();
    let mut local_valid = 0usize;
    let mut missing: Vec<(String, String, String)> = Vec::new();
    for (drv, out, name) in closure {
        let valid = if let Some(ref mut client) = daemon {
            client
                .is_valid_path(&out)
                .unwrap_or_else(|_| std::path::Path::new(&out).exists())
        } else {
            std::path::Path::new(&out).exists()
        };
        if valid {
            local_valid += 1;
        } else {
            missing.push((drv, out, name));
        }
    }
    drop(daemon);

    // 2. Query remote substituters using batched HTTP/2 multiplexed `curl --parallel`
    let mut remote_cached = Vec::new();
    let mut remaining = missing;

    for sub in &substituters {
        if remaining.is_empty() {
            break;
        }
        let hashes: Vec<(usize, &str)> = remaining
            .iter()
            .enumerate()
            .filter_map(|(i, (_, out, _))| extract_store_hash(out).map(|h| (i, h)))
            .collect();
        let hits = query_narinfo_batch(sub, &hashes);
        let mut next_remaining = Vec::with_capacity(remaining.len().saturating_sub(hits.len()));
        for (i, (drv_path, out_path, name)) in remaining.into_iter().enumerate() {
            if let Some((file_size, nar_size)) = hits.get(&i).copied() {
                remote_cached.push(CachedRemoteHit {
                    name,
                    out_path,
                    substituter: sub.clone(),
                    file_size,
                    nar_size,
                });
            } else {
                next_remaining.push((drv_path, out_path, name));
            }
        }
        remaining = next_remaining;
    }

    let will_build_locally: Vec<LocalBuildItem> = remaining
        .into_iter()
        .map(|(drv_path, out_path, name)| LocalBuildItem {
            name,
            drv_path,
            out_path,
        })
        .collect();

    let total_outputs = local_valid + remote_cached.len() + will_build_locally.len();
    CacheStatusReport {
        total_outputs,
        local_valid,
        remote_cached,
        will_build_locally,
        substituters,
    }
}

pub fn print_cache_status_report(r: &CacheStatusReport) {
    let dl_bytes: u64 = r.remote_cached.iter().map(|h| h.file_size).sum();
    let nar_bytes: u64 = r.remote_cached.iter().map(|h| h.nar_size).sum();

    println!(
        "jix cache-status ({} total outputs in closure)",
        r.total_outputs
    );
    println!("  ✓ Local (/nix/store):      {:>4} path(s)", r.local_valid);
    println!(
        "  ↓ Remote binary cache:     {:>4} path(s) ({:.1} MB download / {:.1} MB unpacked)",
        r.remote_cached.len(),
        dl_bytes as f64 / (1024.0 * 1024.0),
        nar_bytes as f64 / (1024.0 * 1024.0),
    );
    println!(
        "  ⚙ Will build locally:      {:>4} path(s)",
        r.will_build_locally.len()
    );
    if !r.will_build_locally.is_empty() {
        println!("\nDerivations to build locally:");
        for item in &r.will_build_locally {
            println!("  - {} ({})", item.name, item.drv_path);
        }
    }
}

fn extract_store_hash(store_path: &str) -> Option<&str> {
    let rest = store_path.strip_prefix("/nix/store/")?;
    if rest.len() > 33 && rest.as_bytes()[32] == b'-' {
        Some(&rest[..32])
    } else {
        None
    }
}

/// Query a batch of `<hash>.narinfo` entries against `substituter` in parallel over a pooled
/// in-process HTTP/HTTPS client (`jix_vm::http`).
fn query_narinfo_batch(substituter: &str, hashes: &[(usize, &str)]) -> HashMap<usize, (u64, u64)> {
    use rayon::prelude::*;

    if hashes.is_empty() {
        return HashMap::new();
    }
    let base = substituter.trim_end_matches('/');
    let client = jix_vm::http::agent_with_timeout(
        std::time::Duration::from_secs(5),
        std::time::Duration::from_secs(8),
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(hashes.len().min(16))
        .build();

    let run = || {
        hashes
            .par_iter()
            .filter_map(|&(idx, hash)| {
                let url = format!("{base}/{hash}.narinfo");
                let resp = jix_vm::http::get_bytes_with_agent(&client, &url, &[], None).ok()?;
                if !(200..300).contains(&resp.status) {
                    return None;
                }
                let body = String::from_utf8_lossy(&resp.body);
                if !body.contains("StorePath:") {
                    return None;
                }
                let mut file_size = 0u64;
                let mut nar_size = 0u64;
                for line in body.lines() {
                    if let Some(v) = line.strip_prefix("FileSize:") {
                        file_size = v.trim().parse().unwrap_or(0);
                    } else if let Some(v) = line.strip_prefix("NarSize:") {
                        nar_size = v.trim().parse().unwrap_or(0);
                    }
                }
                Some((idx, (file_size, nar_size)))
            })
            .collect::<HashMap<usize, (u64, u64)>>()
    };

    match pool {
        Ok(p) => p.install(run),
        Err(_) => run(),
    }
}
