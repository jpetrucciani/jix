//! Pre-build binary cache preview (`jix cache-status <target>`).
//!
//! Walks the evaluated derivation closure, checks local `/nix/store` validity via
//! `nix-daemon`, and queries configured binary caches (`cache.nixos.org`, Cachix, S3, etc.)
//! using batched HTTP/2 multiplexed parallel requests (`curl --parallel --parallel-max 32`)
//! so checking 700+ closure paths completes in ~1 second instead of spawning 700+ processes.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::process::{Command, Stdio};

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

/// Query a batch of `<hash>.narinfo` entries against `substituter` in ONE HTTP/2 multiplexed
/// `curl --parallel --parallel-max 32` invocation (writing each response to a temp dir to avoid
/// stdout interleaving).
fn query_narinfo_batch(substituter: &str, hashes: &[(usize, &str)]) -> HashMap<usize, (u64, u64)> {
    let mut hits = HashMap::new();
    if hashes.is_empty() {
        return hits;
    }
    let tmp_dir = std::env::temp_dir().join(format!(
        "jix-narinfo-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    if std::fs::create_dir_all(&tmp_dir).is_err() {
        return hits;
    }

    let base = substituter.trim_end_matches('/');
    let mut cfg = String::with_capacity(hashes.len() * 128);
    for &(idx, hash) in hashes {
        let out_file = tmp_dir.join(format!("{idx}.narinfo"));
        cfg.push_str(&format!(
            "url = \"{base}/{hash}.narinfo\"\noutput = \"{}\"\n",
            out_file.display()
        ));
    }

    let child_res = Command::new("curl")
        .args([
            "--parallel",
            "--parallel-max",
            "32",
            "--http2",
            "-sfL",
            "--max-time",
            "8",
            "--config",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    if let Ok(mut child) = child_res {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(cfg.as_bytes());
        }
        let _ = child.wait();
    }

    for &(idx, _) in hashes {
        let out_file = tmp_dir.join(format!("{idx}.narinfo"));
        if let Ok(body) = std::fs::read_to_string(&out_file)
            && body.contains("StorePath:")
        {
            let mut file_size = 0u64;
            let mut nar_size = 0u64;
            for line in body.lines() {
                if let Some(v) = line.strip_prefix("FileSize:") {
                    file_size = v.trim().parse().unwrap_or(0);
                } else if let Some(v) = line.strip_prefix("NarSize:") {
                    nar_size = v.trim().parse().unwrap_or(0);
                }
            }
            hits.insert(idx, (file_size, nar_size));
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
    hits
}
