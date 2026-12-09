//! Resident warm Nix evaluator server (`jix daemon` / `jix eval --daemon`).
//!
//! Keeps a persistent `Vm` in RAM with immutable `/nix/store/` `import_cache`,
//! `flake_cache`, `nar_path_cache`, and compiled bytecode hot across CLI invocations.
//! Even brand-new, uncached expressions against `nixpkgs` evaluate in tens of milliseconds
//! instead of re-bootstrapping `nixpkgs` (~850 ms) on every command.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum DaemonRequest {
    Ping,
    Shutdown,
    Eval {
        cwd: String,
        target: Option<String>,
        expr: Option<String>,
        strict: bool,
        json: bool,
        raw: bool,
        include: Vec<String>,
        nix_args: Vec<(String, String)>,
        nix_argstrs: Vec<(String, String)>,
        options: Vec<(String, String)>,
        override_inputs: Vec<(String, String)>,
    },
    DevEnv {
        cwd: String,
        resolved_target: String,
        #[serde(default)]
        packages: Vec<String>,
        use_cache: bool,
        store_override: Option<String>,
        include: Vec<String>,
        options: Vec<(String, String)>,
        override_inputs: Vec<(String, String)>,
        #[serde(default)]
        nix_args: Vec<(String, String)>,
        #[serde(default)]
        nix_argstrs: Vec<(String, String)>,
        #[serde(default)]
        impure: bool,
    },
    WatchEval {
        cwd: String,
        target: Option<String>,
        expr: Option<String>,
        strict: bool,
        json: bool,
        raw: bool,
        include: Vec<String>,
        options: Vec<(String, String)>,
        override_inputs: Vec<(String, String)>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum DaemonResponse {
    Pong {
        pid: u32,
        uptime_secs: u64,
        requests_served: u64,
        chunks_loaded: usize,
        cached_imports: usize,
        cached_flakes: usize,
        rss_mb: f64,
        arena_mb: f64,
        max_rss_mb: u64,
        vm_recycles: u64,
    },
    ShuttingDown,
    EvalResult {
        ok: bool,
        stdout: String,
        stderr: String,
        eval_ms: f64,
    },
    DevEnvResult {
        ok: bool,
        result: Option<crate::devenv::DevEnvResult>,
        stderr: String,
        eval_ms: f64,
    },
    WatchEvalResult {
        ok: bool,
        stdout: String,
        stderr: String,
        eval_ms: f64,
        mutable_paths: Vec<String>,
    },
}

/// Read current process resident set size (RSS) in MiB from `/proc/self/status` on Linux.
pub fn current_rss_mb() -> f64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:")
                && let Some(kb_str) = rest.split_whitespace().next()
                && let Ok(kb) = kb_str.parse::<u64>()
            {
                return kb as f64 / 1024.0;
            }
        }
    }
    0.0
}

pub fn default_socket_path() -> PathBuf {
    if let Ok(p) = std::env::var("JIX_DAEMON_SOCKET") {
        return PathBuf::from(p);
    }
    let cache = jix_cache::EvalCache::default_path();
    let dir = cache.parent().unwrap_or_else(|| Path::new("/tmp"));
    dir.join("jixd.sock")
}

#[cfg(unix)]
pub mod unix {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::process::{Command, Stdio};

    use jix_cache::EvalCache;
    use jix_vm::{JixConfig, Vm, eval_installable, parse_installable};

    pub fn send_request(sock: &Path, req: &DaemonRequest) -> Result<DaemonResponse, String> {
        let mut stream =
            UnixStream::connect(sock).map_err(|e| format!("cannot connect to jixd: {e}"))?;
        let line = serde_json::to_string(req).map_err(|e| e.to_string())?;
        stream
            .write_all(line.as_bytes())
            .and_then(|_| stream.write_all(b"\n"))
            .and_then(|_| stream.flush())
            .map_err(|e| format!("write to jixd failed: {e}"))?;

        let mut reader = BufReader::new(stream);
        let mut resp_line = String::new();
        reader
            .read_line(&mut resp_line)
            .map_err(|e| format!("read from jixd failed: {e}"))?;
        serde_json::from_str(&resp_line).map_err(|e| format!("invalid jixd response: {e}"))
    }

    /// Ensure `jixd` is running, auto-spawning a detached background daemon if needed.
    pub fn ensure_daemon_running(sock: &Path) -> Result<(), String> {
        if send_request(sock, &DaemonRequest::Ping).is_ok() {
            return Ok(());
        }
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut cmd = Command::new(exe);
        cmd.args(["daemon", "start", "--foreground", "--socket"])
            .arg(sock)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.spawn()
            .map_err(|e| format!("failed to auto-spawn jix daemon: {e}"))?;

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if send_request(sock, &DaemonRequest::Ping).is_ok() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(format!(
            "timed out waiting for jix daemon at '{}'",
            sock.display()
        ))
    }

    /// Run the resident eval daemon loop in the foreground.
    #[allow(clippy::too_many_arguments)]
    pub fn run_server(
        sock: &Path,
        prewarm: bool,
        max_rss_mb: u64,
        cache_path: &Path,
        apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
        apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
        apply_args_fn: impl Fn(
            &mut Vm,
            jix_value::Value,
            &[(String, String)],
            &[(String, String)],
        ) -> Result<jix_value::Value, jix_vm::EvalError>,
        extract_drv_fn: impl Fn(
            &mut Vm,
            jix_value::Value,
        ) -> Result<(String, String, Option<String>), String>,
    ) -> Result<(), String> {
        if let Some(parent) = sock.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if sock.exists() {
            if send_request(sock, &DaemonRequest::Ping).is_ok() {
                return Err(format!(
                    "jix daemon is already running at '{}'",
                    sock.display()
                ));
            }
            let _ = std::fs::remove_file(sock);
        }

        let listener = UnixListener::bind(sock)
            .map_err(|e| format!("failed to bind '{}': {e}", sock.display()))?;
        let started = Instant::now();
        let mut requests_served: u64 = 0;
        let mut vm_recycles: u64 = 0;

        let cfg = JixConfig::load();
        let make_fresh_vm = |do_prewarm: bool| -> Vm {
            let mut v = Vm::new();
            if let Ok(db) = EvalCache::open(cache_path)
                && cfg.enable_l15_cache
            {
                v.attach_l15_cache(&db);
                if do_prewarm && let Some(np) = v.default_nixpkgs_path() {
                    let expr = format!("import {} {{}}", np.display());
                    let _ = v.eval_str(&expr);
                    v.flush_l15_cache(&db);
                    v.attach_l15_cache(&db);
                }
            }
            v
        };
        let mut vm = make_fresh_vm(prewarm);

        for stream_res in listener.incoming() {
            let Ok(stream) = stream_res else {
                continue;
            };
            let mut reader = BufReader::new(match stream.try_clone() {
                Ok(s) => s,
                Err(_) => continue,
            });
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
                continue;
            }
            let req: DaemonRequest = match serde_json::from_str(&line) {
                Ok(r) => r,
                Err(_) => continue,
            };

            let mut writer = stream;
            match req {
                DaemonRequest::Ping => {
                    let hs = vm.heap.stats();
                    let resp = DaemonResponse::Pong {
                        pid: std::process::id(),
                        uptime_secs: started.elapsed().as_secs(),
                        requests_served,
                        chunks_loaded: vm.chunks.len(),
                        cached_imports: vm.cached_import_count(),
                        cached_flakes: vm.cached_flake_count(),
                        rss_mb: current_rss_mb(),
                        arena_mb: hs.arena_bytes as f64 / (1024.0 * 1024.0),
                        max_rss_mb,
                        vm_recycles,
                    };
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                }
                DaemonRequest::Shutdown => {
                    let _ = writeln!(
                        writer,
                        "{}",
                        serde_json::to_string(&DaemonResponse::ShuttingDown).unwrap_or_default()
                    );
                    let _ = std::fs::remove_file(sock);
                    break;
                }
                DaemonRequest::Eval {
                    cwd,
                    target,
                    expr,
                    strict,
                    json,
                    raw,
                    include,
                    nix_args,
                    nix_argstrs,
                    options,
                    override_inputs,
                } => {
                    requests_served += 1;
                    let t0 = Instant::now();
                    vm.reset_for_next_request(PathBuf::from(&cwd));
                    apply_overrides_fn(&mut vm, None, &options, &override_inputs);
                    apply_includes_fn(&mut vm, include);

                    let val_res = if let Some(ref e) = expr {
                        vm.eval_str(e)
                    } else if let Some(ref t) = target {
                        if let Some(inst) = parse_installable(t) {
                            eval_installable(&mut vm, &inst, false)
                        } else {
                            let p = Path::new(t);
                            let full = if p.is_absolute() {
                                p.to_path_buf()
                            } else {
                                PathBuf::from(&cwd).join(p)
                            };
                            vm.eval_file(&full)
                        }
                    } else {
                        vm.eval_file(&PathBuf::from(&cwd).join("default.nix"))
                    }
                    .and_then(|v| apply_args_fn(&mut vm, v, &nix_args, &nix_argstrs));

                    let resp = match val_res {
                        Err(e) => DaemonResponse::EvalResult {
                            ok: false,
                            stdout: String::new(),
                            stderr: format!("error: {e}\n"),
                            eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        },
                        Ok(val) => {
                            if raw {
                                if let Some((sid, _)) = vm.heap.get_string(val) {
                                    DaemonResponse::EvalResult {
                                        ok: true,
                                        stdout: vm.interner.resolve(sid).to_owned(),
                                        stderr: String::new(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                    }
                                } else {
                                    DaemonResponse::EvalResult {
                                        ok: false,
                                        stdout: String::new(),
                                        stderr: "error: `--raw` requires a string result\n"
                                            .to_owned(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                    }
                                }
                            } else {
                                let formatted = if json {
                                    vm.format_json(val)
                                } else {
                                    vm.format_value(val, strict)
                                };
                                match formatted {
                                    Ok(s) => DaemonResponse::EvalResult {
                                        ok: true,
                                        stdout: format!("{s}\n"),
                                        stderr: String::new(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                    },
                                    Err(e) => DaemonResponse::EvalResult {
                                        ok: false,
                                        stdout: String::new(),
                                        stderr: format!("error: {e}\n"),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                    },
                                }
                            }
                        }
                    };
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                    // Auto-recycle the append-only VM arena cleanly between requests if RSS exceeds cap!
                    if max_rss_mb > 0 && current_rss_mb() >= max_rss_mb as f64 {
                        vm = make_fresh_vm(false);
                        vm_recycles += 1;
                    }
                }
                DaemonRequest::DevEnv {
                    cwd,
                    resolved_target,
                    packages,
                    use_cache,
                    store_override,
                    include,
                    options,
                    override_inputs,
                    nix_args,
                    nix_argstrs,
                    impure,
                } => {
                    requests_served += 1;
                    let t0 = Instant::now();
                    let cwd_path = PathBuf::from(&cwd);
                    vm.reset_for_next_request(cwd_path.clone());
                    apply_overrides_fn(
                        &mut vm,
                        store_override.as_deref(),
                        &options,
                        &override_inputs,
                    );
                    apply_includes_fn(&mut vm, include.clone());
                    vm.allow_impure = impure;
                    vm.enable_vfs_tracing();

                    let resp = match crate::devenv::compute_dev_env_in_vm(
                        &mut vm,
                        &cwd_path,
                        &resolved_target,
                        &packages,
                        &nix_args,
                        &nix_argstrs,
                        cache_path,
                        store_override.as_deref(),
                        false,
                        &extract_drv_fn,
                    ) {
                        Ok(result) => {
                            if use_cache
                                && let Some(vfs) = vm.take_vfs_trace()
                                && let Ok(db) = EvalCache::open(cache_path)
                            {
                                let key = crate::devenv::make_dev_env_cache_key(
                                    &resolved_target,
                                    &packages,
                                    &options,
                                    &override_inputs,
                                    &include,
                                    &nix_args,
                                    &nix_argstrs,
                                    impure,
                                );
                                crate::devenv::commit_cached_dev_env(&db, &key, &result, vfs);
                            }
                            DaemonResponse::DevEnvResult {
                                ok: true,
                                result: Some(result),
                                stderr: String::new(),
                                eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            }
                        }
                        Err(e) => DaemonResponse::DevEnvResult {
                            ok: false,
                            result: None,
                            stderr: format!("error: {e}\n"),
                            eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        },
                    };
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                    if max_rss_mb > 0 && current_rss_mb() >= max_rss_mb as f64 {
                        vm = make_fresh_vm(false);
                        vm_recycles += 1;
                    }
                }
                DaemonRequest::WatchEval {
                    cwd,
                    target,
                    expr,
                    strict,
                    json,
                    raw,
                    include,
                    options,
                    override_inputs,
                } => {
                    requests_served += 1;
                    let t0 = Instant::now();
                    vm.reset_for_next_request(PathBuf::from(&cwd));
                    apply_overrides_fn(&mut vm, None, &options, &override_inputs);
                    apply_includes_fn(&mut vm, include);
                    vm.enable_vfs_tracing();

                    let val_res = if let Some(ref e) = expr {
                        vm.eval_str(e)
                    } else if let Some(ref t) = target {
                        if let Some(inst) = parse_installable(t) {
                            eval_installable(&mut vm, &inst, false)
                        } else {
                            let p = Path::new(t);
                            let full = if p.is_absolute() {
                                p.to_path_buf()
                            } else {
                                PathBuf::from(&cwd).join(p)
                            };
                            vm.eval_file(&full)
                        }
                    } else {
                        vm.eval_file(&PathBuf::from(&cwd).join("default.nix"))
                    };

                    let mutable_paths: Vec<String> = vm
                        .take_vfs_trace()
                        .map(|vfs| {
                            crate::watch::collect_mutable_paths(&vfs)
                                .into_iter()
                                .map(|p| p.to_string_lossy().into_owned())
                                .collect()
                        })
                        .unwrap_or_default();

                    let resp = match val_res {
                        Err(e) => DaemonResponse::WatchEvalResult {
                            ok: false,
                            stdout: String::new(),
                            stderr: format!("error: {e}\n"),
                            eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            mutable_paths,
                        },
                        Ok(val) => {
                            if raw {
                                if let Some((sid, _)) = vm.heap.get_string(val) {
                                    DaemonResponse::WatchEvalResult {
                                        ok: true,
                                        stdout: vm.interner.resolve(sid).to_owned(),
                                        stderr: String::new(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        mutable_paths,
                                    }
                                } else {
                                    DaemonResponse::WatchEvalResult {
                                        ok: false,
                                        stdout: String::new(),
                                        stderr: "error: `--raw` requires a string result\n"
                                            .to_owned(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        mutable_paths,
                                    }
                                }
                            } else {
                                let formatted = if json {
                                    vm.format_json(val)
                                } else {
                                    vm.format_value(val, strict)
                                };
                                match formatted {
                                    Ok(s) => DaemonResponse::WatchEvalResult {
                                        ok: true,
                                        stdout: format!("{s}\n"),
                                        stderr: String::new(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        mutable_paths,
                                    },
                                    Err(e) => DaemonResponse::WatchEvalResult {
                                        ok: false,
                                        stdout: String::new(),
                                        stderr: format!("error: {e}\n"),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        mutable_paths,
                                    },
                                }
                            }
                        }
                    };
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                    if max_rss_mb > 0 && current_rss_mb() >= max_rss_mb as f64 {
                        vm = make_fresh_vm(false);
                        vm_recycles += 1;
                    }
                }
            }
        }
        Ok(())
    }
}
