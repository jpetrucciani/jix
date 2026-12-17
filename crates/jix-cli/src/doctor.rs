//! One-command Nix & `jix` environment health check (`jix doctor`).
//!
//! Checks:
//! 1. `jix` binary version, JIT support, and parallel thread-pool sizing
//! 2. `nix-daemon` connectivity & ping latency
//! 3. `eval.redb` L1.5 cache size, dead roots, stale codecs, and bloat status
//! 4. Resident `jixd` daemon status, uptime, and RSS
//! 5. Local `flake.lock` duplicate-input audit (when run in a flake repo)
//! 6. Configured binary cache substituters reachability & HTTP RTT (unless `--offline`)
//! 7. `direnv` stdlib integration (`~/.config/direnv/lib/jix.sh`, `JIX_OVERRIDE_DIRENV`)
//! 8. Signing key file permissions (`JIX_PUSH_SECRET_KEY_FILE`)

use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use jix_cache::EvalCache;
use jix_vm::JixConfig;
use serde::Serialize;

#[derive(Clone, Debug)]
pub struct DoctorOptions {
    pub offline: bool,
    pub json: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    Ok,
    Warn,
    Error,
}

#[derive(Clone, Debug, Serialize)]
pub struct DoctorCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DoctorReport {
    pub ok: usize,
    pub warnings: usize,
    pub errors: usize,
    pub checks: Vec<DoctorCheck>,
}

pub fn run_doctor_checks(opts: &DoctorOptions, cfg: &JixConfig) -> DoctorReport {
    let mut checks = Vec::new();

    // 1. jix runtime & JIT
    let jit_enabled = cfg!(feature = "jit");
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let threads = std::env::var("JIX_THREADS")
        .ok()
        .unwrap_or_else(|| format!("auto ({})", cpus.min(16)));
    checks.push(DoctorCheck {
        name: "jix runtime".to_owned(),
        status: CheckStatus::Ok,
        detail: format!(
            "v{} (jit={}, cpus={}, pool={threads})",
            env!("CARGO_PKG_VERSION"),
            if jit_enabled { "enabled" } else { "disabled" },
            cpus
        ),
        hint: if !jit_enabled {
            Some("build with `--features jit` for Cranelift Value-JIT acceleration".to_owned())
        } else {
            None
        },
    });

    // 2. nix-daemon connectivity & latency
    let t_daemon = Instant::now();
    match jix_vm::NixDaemonClient::connect_default() {
        Ok(mut client) => {
            let _ = client.is_valid_path("/nix/store/00000000000000000000000000000000-jix-ping");
            let rtt = t_daemon.elapsed().as_secs_f64() * 1000.0;
            checks.push(DoctorCheck {
                name: "nix-daemon".to_owned(),
                status: if rtt > 250.0 {
                    CheckStatus::Warn
                } else {
                    CheckStatus::Ok
                },
                detail: format!("connected (ping {:.1} ms)", rtt),
                hint: None,
            });
        }
        Err(e) => {
            checks.push(DoctorCheck {
                name: "nix-daemon".to_owned(),
                status: CheckStatus::Warn,
                detail: format!("unreachable ({e})"),
                hint: Some(
                    "Nix-less eval still works via `JIX_NO_NIX=1`, or start nix-daemon for builds"
                        .to_owned(),
                ),
            });
        }
    }

    // 3. L1.5 eval.redb cache health
    let db_path = crate::cache_db_path(cfg);
    if db_path.exists() {
        let sz_bytes = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);
        let sz_mb = sz_bytes as f64 / (1024.0 * 1024.0);
        let cap_mb = cfg.l15_max_bytes as f64 / (1024.0 * 1024.0);
        let over_cap = cfg.l15_max_bytes > 0 && sz_bytes > cfg.l15_max_bytes;
        let stale_hint = if let Ok(cache) = EvalCache::open(&db_path)
            && let Ok(gc) = cache.gc_l15_and_l2_with_policy(
                true,
                Some(jix_ir::BYTECODE_CODEC_VERSION),
                None,
                &std::collections::BTreeSet::new(),
            ) {
            if gc.dead_store_roots > 0 || gc.stale_codec_removed > 0 || over_cap {
                Some((
                    CheckStatus::Warn,
                    format!(
                        "{sz_mb:.1} MiB (cap {cap_mb:.0} MiB; {} dead roots, {} stale codec blobs)",
                        gc.dead_store_roots, gc.stale_codec_removed
                    ),
                    Some(
                        "run `jix cache gc` to prune stale entries and compact eval.redb"
                            .to_owned(),
                    ),
                ))
            } else {
                Some((
                    CheckStatus::Ok,
                    format!("{sz_mb:.1} MiB (cap {cap_mb:.0} MiB, clean)"),
                    None,
                ))
            }
        } else {
            None
        };
        let (st, det, hint) = stale_hint.unwrap_or((
            if over_cap {
                CheckStatus::Warn
            } else {
                CheckStatus::Ok
            },
            format!("{sz_mb:.1} MiB ({})", db_path.display()),
            over_cap.then(|| "run `jix cache gc` to compact eval.redb".to_owned()),
        ));
        checks.push(DoctorCheck {
            name: "L1.5 cache".to_owned(),
            status: st,
            detail: det,
            hint,
        });
    } else {
        checks.push(DoctorCheck {
            name: "L1.5 cache".to_owned(),
            status: CheckStatus::Ok,
            detail: format!("not initialized yet ({})", db_path.display()),
            hint: None,
        });
    }

    // 4. Resident jixd daemon status
    #[cfg(unix)]
    {
        let sock = crate::eval_daemon::default_socket_path();
        if sock.exists() {
            match crate::eval_daemon::unix::send_request(
                &sock,
                &crate::eval_daemon::DaemonRequest::Ping,
            ) {
                Ok(crate::eval_daemon::DaemonResponse::Pong {
                    pid,
                    uptime_secs,
                    requests_served,
                    rss_mb,
                    ..
                }) => {
                    checks.push(DoctorCheck {
                        name: "jixd daemon".to_owned(),
                        status: CheckStatus::Ok,
                        detail: format!(
                            "running (pid={pid}, up={uptime_secs}s, reqs={requests_served}, rss={rss_mb:.1} MiB)"
                        ),
                        hint: None,
                    });
                }
                _ => {
                    checks.push(DoctorCheck {
                        name: "jixd daemon".to_owned(),
                        status: CheckStatus::Warn,
                        detail: format!("stale socket at {}", sock.display()),
                        hint: Some("run `jix daemon start` to restart jixd".to_owned()),
                    });
                }
            }
        } else {
            checks.push(DoctorCheck {
                name: "jixd daemon".to_owned(),
                status: CheckStatus::Ok,
                detail: "not running (optional — starts on demand with `--daemon`)".to_owned(),
                hint: None,
            });
        }
    }

    // 5. Local flake.lock duplicate-input audit
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let lock_path = cwd.join("flake.lock");
    if lock_path.is_file() {
        checks.push(audit_flake_lock(&lock_path));
    }

    // 6. Binary cache substituter reachability (unless --offline)
    if !opts.offline {
        let mut subs: Vec<String> = cfg.substituters.clone();
        subs.extend(cfg.extra_substituters.clone());
        subs.sort();
        subs.dedup();
        if subs.is_empty() {
            subs.push("https://cache.nixos.org".to_owned());
        }
        for sub in subs.into_iter().take(4) {
            if !sub.starts_with("http://") && !sub.starts_with("https://") {
                continue;
            }
            let url = format!("{}/nix-cache-info", sub.trim_end_matches('/'));
            let t0 = Instant::now();
            match jix_vm::http::get_bytes(&url, &[], Some(std::time::Duration::from_secs(5))) {
                Ok(resp) if (200..300).contains(&resp.status) => {
                    let rtt = t0.elapsed().as_secs_f64() * 1000.0;
                    checks.push(DoctorCheck {
                        name: format!("cache {sub}"),
                        status: if rtt > 1000.0 {
                            CheckStatus::Warn
                        } else {
                            CheckStatus::Ok
                        },
                        detail: format!("reachable (HTTP {} in {:.0} ms)", resp.status, rtt),
                        hint: None,
                    });
                }
                Ok(resp) => {
                    checks.push(DoctorCheck {
                        name: format!("cache {sub}"),
                        status: CheckStatus::Warn,
                        detail: format!("HTTP {}", resp.status),
                        hint: Some("verify substituter URL or credentials".to_owned()),
                    });
                }
                Err(e) => {
                    checks.push(DoctorCheck {
                        name: format!("cache {sub}"),
                        status: CheckStatus::Warn,
                        detail: format!("unreachable ({e})"),
                        hint: None,
                    });
                }
            }
        }
    }

    // 7. direnv hook status
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let direnv_hook = home
        .as_ref()
        .map(|h| h.join(".config/direnv/lib/jix.sh"))
        .filter(|p| p.exists());
    let override_env = std::env::var("JIX_OVERRIDE_DIRENV").ok().as_deref() == Some("1");
    checks.push(DoctorCheck {
        name: "direnv hook".to_owned(),
        status: CheckStatus::Ok,
        detail: match (direnv_hook, override_env) {
            (Some(p), true) => format!("installed ({}, JIX_OVERRIDE_DIRENV=1)", p.display()),
            (Some(p), false) => format!("installed ({})", p.display()),
            (None, true) => "JIX_OVERRIDE_DIRENV=1 set".to_owned(),
            (None, false) => "not installed in ~/.config/direnv/lib/jix.sh".to_owned(),
        },
        hint: None,
    });

    // 8. Signing key permissions (Unix)
    #[cfg(unix)]
    if let Ok(key_path) = std::env::var("JIX_PUSH_SECRET_KEY_FILE")
        && !key_path.is_empty()
    {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::metadata(&key_path) {
            Ok(meta) => {
                let mode = meta.permissions().mode() & 0o777;
                if mode & 0o077 != 0 {
                    checks.push(DoctorCheck {
                        name: "signing key".to_owned(),
                        status: CheckStatus::Warn,
                        detail: format!("{key_path} has permissive mode {:04o}", mode),
                        hint: Some(format!("run `chmod 600 {key_path}`")),
                    });
                } else {
                    checks.push(DoctorCheck {
                        name: "signing key".to_owned(),
                        status: CheckStatus::Ok,
                        detail: format!("{key_path} (mode {:04o})", mode),
                        hint: None,
                    });
                }
            }
            Err(e) => {
                checks.push(DoctorCheck {
                    name: "signing key".to_owned(),
                    status: CheckStatus::Error,
                    detail: format!("cannot read {key_path}: {e}"),
                    hint: Some("verify JIX_PUSH_SECRET_KEY_FILE".to_owned()),
                });
            }
        }
    }

    let ok = checks
        .iter()
        .filter(|c| c.status == CheckStatus::Ok)
        .count();
    let warnings = checks
        .iter()
        .filter(|c| c.status == CheckStatus::Warn)
        .count();
    let errors = checks
        .iter()
        .filter(|c| c.status == CheckStatus::Error)
        .count();

    DoctorReport {
        ok,
        warnings,
        errors,
        checks,
    }
}

pub fn audit_flake_lock(lock_path: &Path) -> DoctorCheck {
    let Ok(raw) = std::fs::read_to_string(lock_path) else {
        return DoctorCheck {
            name: "flake.lock".to_owned(),
            status: CheckStatus::Warn,
            detail: "unreadable".to_owned(),
            hint: None,
        };
    };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return DoctorCheck {
            name: "flake.lock".to_owned(),
            status: CheckStatus::Error,
            detail: "invalid JSON".to_owned(),
            hint: None,
        };
    };
    let mut by_repo: BTreeMap<String, usize> = BTreeMap::new();
    let mut node_count = 0usize;
    if let Some(nodes) = json.get("nodes").and_then(|v| v.as_object()) {
        for (name, node) in nodes {
            if name == "root" {
                continue;
            }
            node_count += 1;
            if let Some(locked) = node.get("locked")
                && let (Some(owner), Some(repo)) = (
                    locked.get("owner").and_then(|v| v.as_str()),
                    locked.get("repo").and_then(|v| v.as_str()),
                )
            {
                *by_repo.entry(format!("{owner}/{repo}")).or_insert(0) += 1;
            }
        }
    }
    let dup_nixpkgs = by_repo.get("NixOS/nixpkgs").copied().unwrap_or(0);
    if dup_nixpkgs > 1 {
        DoctorCheck {
            name: "flake.lock".to_owned(),
            status: CheckStatus::Warn,
            detail: format!(
                "{node_count} inputs, {dup_nixpkgs} duplicate NixOS/nixpkgs pins"
            ),
            hint: Some(
                "run `jix flake inputs --tui` to inspect duplicate inputs and generate `.follows` fixes"
                    .to_owned(),
            ),
        }
    } else {
        DoctorCheck {
            name: "flake.lock".to_owned(),
            status: CheckStatus::Ok,
            detail: format!("{node_count} locked inputs, no duplicate nixpkgs"),
            hint: None,
        }
    }
}

pub fn run_doctor_cmd(opts: DoctorOptions, cfg: &JixConfig) -> ExitCode {
    let report = run_doctor_checks(&opts, cfg);
    if opts.json {
        if let Ok(s) = serde_json::to_string_pretty(&report) {
            println!("{s}");
        }
    } else {
        let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
        let (green, yellow, red, bold, dim, reset) = if color {
            (
                "\x1b[32m", "\x1b[33m", "\x1b[31m", "\x1b[1m", "\x1b[2m", "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "")
        };
        println!("{bold}jix doctor{reset}");
        for c in &report.checks {
            let icon = match c.status {
                CheckStatus::Ok => format!("{green}✓{reset}"),
                CheckStatus::Warn => format!("{yellow}⚠{reset}"),
                CheckStatus::Error => format!("{red}✗{reset}"),
            };
            println!("  {icon} {bold}{:<20}{reset} {}", c.name, c.detail);
            if let Some(ref h) = c.hint {
                println!("    {dim}hint: {h}{reset}");
            }
        }
        println!(
            "\nsummary: {} ok, {} warning(s), {} error(s)",
            report.ok, report.warnings, report.errors
        );
    }

    if report.errors > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audits_duplicate_nixpkgs_in_flake_lock() {
        let tmp = std::env::temp_dir().join(format!("jix-doctor-test-{}.json", std::process::id()));
        let sample = r#"{
            "nodes": {
                "root": { "inputs": { "a": "a", "b": "b" } },
                "a": { "locked": { "owner": "NixOS", "repo": "nixpkgs" } },
                "b": { "locked": { "owner": "NixOS", "repo": "nixpkgs" } }
            }
        }"#;
        std::fs::write(&tmp, sample).unwrap();
        let chk = audit_flake_lock(&tmp);
        assert_eq!(chk.status, CheckStatus::Warn);
        assert!(chk.detail.contains("2 duplicate NixOS/nixpkgs"));
        let _ = std::fs::remove_file(&tmp);
    }
}
