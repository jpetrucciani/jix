//! Resident warm Nix evaluator server (`jix daemon` / `jix eval --daemon`).
//!
//! Keeps a persistent `Vm` in RAM with immutable `/nix/store/` `import_cache`,
//! `flake_cache`, `nar_path_cache`, and compiled bytecode hot across CLI invocations.
//! Even brand-new, uncached expressions against `nixpkgs` evaluate in tens of milliseconds
//! instead of re-bootstrapping `nixpkgs` (~850 ms) on every command.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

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

/// Fast filesystem stat fingerprint used by `jixd` to keep local workspace `flake_cache`
/// and `import_cache` entries warm in RAM across requests whenever zero mutable files changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MutableStamp {
    exists: bool,
    is_dir: bool,
    len: u64,
    modified: Option<SystemTime>,
    dir_entries_hash: u64,
}

type DaemonEnvKey = (Vec<(String, String)>, Vec<(String, String)>, Vec<String>);

#[derive(Default, Debug)]
pub(crate) struct MutableCacheState {
    stamps: HashMap<PathBuf, MutableStamp>,
    last_env_key: Option<DaemonEnvKey>,
    /// Set if a large mutable directory tree (> 512 entries) was hashed into `nar_path_cache`,
    /// forcing a conservative mutable cache clear on the next request to guarantee zero staleness.
    tainted_large_dir: bool,
}

impl MutableCacheState {
    pub(crate) fn clear(&mut self) {
        self.stamps.clear();
        self.last_env_key = None;
        self.tainted_large_dir = false;
    }

    pub(crate) fn stamp_path(path: &Path) -> MutableStamp {
        match std::fs::metadata(path) {
            Ok(meta) => {
                let is_dir = meta.is_dir();
                let dir_entries_hash = if is_dir {
                    let mut names = Vec::new();
                    if let Ok(rd) = std::fs::read_dir(path) {
                        for entry in rd.flatten() {
                            names.push(entry.file_name().to_string_lossy().into_owned());
                        }
                    }
                    names.sort_unstable();
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    names.hash(&mut hasher);
                    hasher.finish()
                } else {
                    0
                };
                MutableStamp {
                    exists: true,
                    is_dir,
                    len: meta.len(),
                    modified: meta.modified().ok(),
                    dir_entries_hash,
                }
            }
            Err(_) => MutableStamp {
                exists: false,
                is_dir: false,
                len: 0,
                modified: None,
                dir_entries_hash: 0,
            },
        }
    }

    pub(crate) fn can_reuse(&self, env_key: &DaemonEnvKey) -> bool {
        if self.tainted_large_dir
            || self.stamps.is_empty()
            || self.last_env_key.as_ref() != Some(env_key)
        {
            return false;
        }
        self.stamps
            .iter()
            .all(|(path, prev)| Self::stamp_path(path) == *prev)
    }

    pub(crate) fn record_paths(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        for p in paths {
            if p.starts_with("/nix/store/") || p.as_os_str().is_empty() {
                continue;
            }
            self.stamps
                .entry(p.clone())
                .or_insert_with(|| Self::stamp_path(&p));
        }
    }

    /// Track mutable paths cached in `nar_path_cache` (recursively stamping small directories
    /// up to 512 entries, or tainting if a huge directory tree was hashed).
    pub(crate) fn record_nar_paths(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        const MAX_DIR_ENTRIES: usize = 512;
        for root in paths {
            if root.starts_with("/nix/store/") || root.as_os_str().is_empty() {
                continue;
            }
            let st = Self::stamp_path(&root);
            let is_dir = st.is_dir;
            self.stamps.entry(root.clone()).or_insert(st);
            if is_dir {
                let mut stack = vec![root];
                let mut seen = 0usize;
                while let Some(dir) = stack.pop() {
                    let Ok(rd) = std::fs::read_dir(&dir) else {
                        self.tainted_large_dir = true;
                        return;
                    };
                    for entry in rd.flatten() {
                        seen += 1;
                        if seen > MAX_DIR_ENTRIES {
                            self.tainted_large_dir = true;
                            return;
                        }
                        let p = entry.path();
                        let s = Self::stamp_path(&p);
                        if s.is_dir {
                            stack.push(p.clone());
                        }
                        self.stamps.entry(p).or_insert(s);
                    }
                }
            }
        }
    }

    pub(crate) fn set_env_key(&mut self, env_key: DaemonEnvKey) {
        self.last_env_key = Some(env_key);
    }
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

    /// Fire-and-forget non-blocking auto-start for `jix lsp`.
    /// Checks socket connectability in ~10 µs (safe even while an existing daemon is busy warming
    /// a flake) and spawns `jix daemon start --foreground --idle-timeout <secs>` if none is listening.
    /// Returns `true` if a new daemon was spawned.
    pub fn spawn_daemon_background(
        sock: &Path,
        prewarm_flake: Option<&str>,
        idle_timeout_secs: u64,
    ) -> bool {
        if sock.exists() && UnixStream::connect(sock).is_ok() {
            return false;
        }
        let Ok(exe) = std::env::current_exe() else {
            return false;
        };
        let mut cmd = Command::new(exe);
        cmd.args([
            "daemon",
            "start",
            "--foreground",
            "--idle-timeout",
            &idle_timeout_secs.to_string(),
            "--socket",
        ])
        .arg(sock);
        if let Some(fref) = prewarm_flake {
            cmd.args(["--prewarm-flake", fref]);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.spawn().is_ok()
    }

    /// Run the resident eval daemon loop in the foreground.
    #[allow(clippy::too_many_arguments)]
    pub fn run_server(
        sock: &Path,
        prewarm: bool,
        prewarm_flake: Option<String>,
        max_rss_mb: u64,
        idle_timeout_secs: u64,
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
        if idle_timeout_secs > 0 {
            let _ = listener.set_nonblocking(true);
        }
        let started = Instant::now();
        let mut requests_served: u64 = 0;
        let mut vm_recycles: u64 = 0;
        let mut mutable_cache = MutableCacheState::default();

        let cfg = JixConfig::load();
        let make_fresh_vm =
            |do_prewarm: bool, flake_opt: Option<&str>, mcache: &mut MutableCacheState| -> Vm {
                mcache.clear();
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
                if let Some(fref) = flake_opt {
                    v.enable_vfs_tracing();
                    if let Some(inst) = parse_installable(fref) {
                        let _ = eval_installable(&mut v, &inst, false);
                    } else {
                        let _ = jix_vm::eval_flake(&mut v, fref, jix_syntax::Span::default(), 0);
                    }
                    if let Some(vfs) = v.take_vfs_trace() {
                        mcache.record_paths(crate::watch::collect_mutable_paths(&vfs));
                        mcache.record_nar_paths(v.mutable_nar_paths());
                        mcache.set_env_key((Vec::new(), Vec::new(), Vec::new()));
                    }
                    if let Ok(db) = EvalCache::open(cache_path)
                        && cfg.enable_l15_cache
                    {
                        v.flush_l15_cache(&db);
                    }
                }
                v
            };
        let mut vm = make_fresh_vm(prewarm, prewarm_flake.as_deref(), &mut mutable_cache);
        let mut last_activity = Instant::now();

        loop {
            let stream = match listener.accept() {
                Ok((s, _)) => {
                    let _ = s.set_nonblocking(false);
                    s
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if idle_timeout_secs > 0
                        && last_activity.elapsed() >= Duration::from_secs(idle_timeout_secs)
                    {
                        let _ = std::fs::remove_file(sock);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(250));
                    continue;
                }
                Err(_) => continue,
            };
            last_activity = Instant::now();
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
                    let env_key = (options.clone(), override_inputs.clone(), include.clone());
                    if mutable_cache.can_reuse(&env_key) {
                        vm.reset_for_next_request_keep_mutable(PathBuf::from(&cwd));
                    } else {
                        vm.reset_for_next_request(PathBuf::from(&cwd));
                        mutable_cache.clear();
                    }
                    mutable_cache.set_env_key(env_key);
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
                                if let Some((sid, _)) = vm.heap.get_string(val, &vm.interner) {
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
                    if let Some(vfs) = vm.take_vfs_trace() {
                        mutable_cache.record_paths(crate::watch::collect_mutable_paths(&vfs));
                    }
                    mutable_cache.record_nar_paths(vm.mutable_nar_paths());
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                    // Auto-recycle the append-only VM arena cleanly between requests if RSS exceeds cap!
                    if max_rss_mb > 0 && current_rss_mb() >= max_rss_mb as f64 {
                        vm = make_fresh_vm(false, None, &mut mutable_cache);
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
                    mutable_cache.clear();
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
                        vm = make_fresh_vm(false, None, &mut mutable_cache);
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
                    let env_key = (options.clone(), override_inputs.clone(), include.clone());
                    if mutable_cache.can_reuse(&env_key) {
                        vm.reset_for_next_request_keep_mutable(PathBuf::from(&cwd));
                    } else {
                        vm.reset_for_next_request(PathBuf::from(&cwd));
                        mutable_cache.clear();
                    }
                    mutable_cache.set_env_key(env_key);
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

                    let mut collected_mutable = Vec::new();
                    if let Some(vfs) = vm.take_vfs_trace() {
                        collected_mutable.extend(crate::watch::collect_mutable_paths(&vfs));
                    }
                    let mutable_paths: Vec<String> = collected_mutable
                        .iter()
                        .map(|p| p.to_string_lossy().into_owned())
                        .collect();
                    mutable_cache.record_paths(collected_mutable);
                    mutable_cache.record_nar_paths(vm.mutable_nar_paths());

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
                                if let Some((sid, _)) = vm.heap.get_string(val, &vm.interner) {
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
                        vm = make_fresh_vm(false, None, &mut mutable_cache);
                        vm_recycles += 1;
                    }
                }
            }
            last_activity = Instant::now();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutable_cache_invalidates_on_edit_delete_dir_change_and_env_change() {
        let dir = std::env::temp_dir().join(format!(
            "jix_daemon_mcache_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("flake.nix");
        std::fs::write(&f, "{ outputs = _: {}; }\n").unwrap();

        let env_a: DaemonEnvKey = (vec![], vec![], vec![]);
        let env_b: DaemonEnvKey = (
            vec![("system".into(), "aarch64-linux".into())],
            vec![],
            vec![],
        );

        let mut cache = MutableCacheState::default();
        assert!(!cache.can_reuse(&env_a));

        cache.record_paths([f.clone(), dir.clone()]);
        cache.set_env_key(env_a.clone());
        assert!(cache.can_reuse(&env_a));
        assert!(!cache.can_reuse(&env_b));

        // Modify file length -> must invalidate immediately
        std::fs::write(&f, "{ outputs = _: { x = 1; }; }\n").unwrap();
        assert!(!cache.can_reuse(&env_a));

        // Re-record clean state
        cache.clear();
        cache.record_paths([f.clone(), dir.clone()]);
        cache.set_env_key(env_a.clone());
        assert!(cache.can_reuse(&env_a));

        // Adding a new file in the tracked directory -> dir_entries_hash changes -> invalidates!
        let extra = dir.join("new.nix");
        std::fs::write(&extra, "1\n").unwrap();
        assert!(!cache.can_reuse(&env_a));

        // Re-record and delete -> must invalidate!
        cache.clear();
        cache.record_paths([extra.clone()]);
        cache.set_env_key(env_a.clone());
        assert!(cache.can_reuse(&env_a));
        std::fs::remove_file(&extra).unwrap();
        assert!(!cache.can_reuse(&env_a));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn daemon_idle_timeout_exits_and_removes_socket() {
        let dir = std::env::temp_dir().join(format!(
            "jix_daemon_idle_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("jixd.sock");
        let cache_db = dir.join("eval.redb");

        let sock_srv = sock.clone();
        let cache_srv = cache_db.clone();
        let handle = std::thread::spawn(move || {
            unix::run_server(
                &sock_srv,
                false,
                None,
                0,
                1, // 1-second idle timeout
                &cache_srv,
                |_, _, _, _| {},
                |_, _| {},
                |_, v, _, _| Ok(v),
                |_, _| Err("unused".into()),
            )
        });

        // Wait briefly for socket bind, send a Ping, then let it idle out.
        let mut pinged = false;
        for _ in 0..40 {
            if matches!(
                unix::send_request(&sock, &DaemonRequest::Ping),
                Ok(DaemonResponse::Pong { .. })
            ) {
                pinged = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(pinged, "daemon never became ready at {}", sock.display());

        let res = handle.join().expect("daemon thread panicked");
        assert!(res.is_ok(), "daemon exited with error: {res:?}");
        assert!(
            !sock.exists(),
            "socket should be cleaned up on idle exit: {}",
            sock.display()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
