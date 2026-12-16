//! Dependency-aware live watch mode (`jix watch`).
//!
//! Runs an initial evaluation with `Vm::enable_vfs_tracing()`, collects every mutable
//! (non-`/nix/store/`) file, directory, and existence check touched by the evaluator,
//! polls filesystem metadata every `interval_ms`, and re-runs cleanly whenever any
//! tracked dependency changes — re-discovering updated dependencies on every run!

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime};

use jix_cache::{EvalCache, TracedVfs};
use jix_value::Value;
use jix_vm::{
    Installable, JixConfig, Vm, build_derivation_with_store, detect_current_system, eval_flake,
    eval_installable, parse_installable,
};

/// Action executed on each watch trigger.
#[derive(Clone, Debug)]
pub enum WatchMode {
    Eval { strict: bool, json: bool, raw: bool },
    Build { no_link: bool, out_link: PathBuf },
    Check { no_build: bool, jobs: Option<usize> },
}

/// Lightweight filesystem fingerprint for a watched path.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PathStamp {
    exists: bool,
    is_dir: bool,
    len: u64,
    modified: Option<SystemTime>,
    /// For directories, sorted entry names so file creation/deletion is caught even on
    /// coarse-granularity filesystems.
    dir_entries: Vec<String>,
}

/// Run dependency-aware live watch loop until interrupted (Ctrl-C).
///
/// Keeps a resident warm `Vm` (or routes through `jixd` when `--daemon` / running daemon is
/// available) so immutable `/nix/store/` imports, flakes, and bytecode stay hot in RAM while
/// mutable workspace files are re-read cleanly on every save.
#[allow(clippy::too_many_arguments)]
pub fn run_watch(
    mode: WatchMode,
    target: Option<&str>,
    expr: Option<&str>,
    interval_ms: u64,
    use_daemon: bool,
    store_override: Option<&str>,
    options: &[(String, String)],
    override_inputs: &[(String, String)],
    includes: &[String],
) -> ExitCode {
    let poll_interval = Duration::from_millis(interval_ms.max(50));
    let mut warm_vm: Option<Vm> = None;

    let mut watched: BTreeSet<PathBuf> = BTreeSet::new();
    let (_, initial_deps) = run_once(
        &mode,
        target,
        expr,
        use_daemon,
        &mut warm_vm,
        store_override,
        options,
        override_inputs,
        includes,
    );
    watched.extend(initial_deps);
    add_fallback_target_paths(&mut watched, target, &mode);

    if watched.is_empty() {
        eprintln!(
            "[jix watch] warning: no mutable files outside /nix/store were traced; watching current directory"
        );
        if let Ok(cwd) = std::env::current_dir() {
            watched.insert(cwd);
        }
    }

    print_watched_summary(&watched, poll_interval);
    let mut snapshot = snapshot_paths(&watched);

    loop {
        std::thread::sleep(poll_interval);
        let changed = detect_changes(&watched, &mut snapshot);
        if changed.is_empty() {
            continue;
        }

        let changed_list: Vec<String> = changed.iter().take(4).map(|p| display_rel(p)).collect();
        let extra = if changed.len() > 4 {
            format!(" (+{} more)", changed.len() - 4)
        } else {
            String::new()
        };
        eprintln!(
            "\n[jix watch] change detected: {}{} — re-running...",
            changed_list.join(", "),
            extra
        );

        let (ok, new_deps) = run_once(
            &mode,
            target,
            expr,
            use_daemon,
            &mut warm_vm,
            store_override,
            options,
            override_inputs,
            includes,
        );

        if ok && !new_deps.is_empty() {
            let mut next_watched = new_deps;
            add_fallback_target_paths(&mut next_watched, target, &mode);
            if next_watched != watched {
                watched = next_watched;
                print_watched_summary(&watched, poll_interval);
            }
        } else if !new_deps.is_empty() {
            // On transient eval/syntax errors, keep previous watched paths merged with any newly
            // traced paths so fixing the error still triggers a re-run.
            watched.extend(new_deps);
        }

        snapshot = snapshot_paths(&watched);
    }
}

/// Prepare or reuse the warm in-process `Vm` (recycling if arena exceeds 1 GiB).
fn prepare_warm_vm<'a>(
    slot: &'a mut Option<Vm>,
    store_override: Option<&str>,
    options: &[(String, String)],
    override_inputs: &[(String, String)],
    includes: &[String],
) -> &'a mut Vm {
    let should_recycle = slot
        .as_ref()
        .is_some_and(|v| v.heap.stats().arena_bytes > 1024 * 1024 * 1024);
    if should_recycle {
        *slot = None;
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match slot {
        Some(vm) => {
            vm.reset_for_next_request(cwd);
            apply_vm_config(vm, store_override, options, override_inputs, includes);
            vm
        }
        None => {
            let mut vm = Vm::new();
            apply_vm_config(&mut vm, store_override, options, override_inputs, includes);
            *slot = Some(vm);
            slot.as_mut().unwrap()
        }
    }
}

/// Execute one pass of `mode` with VFS tracing enabled and return `(succeeded, mutable_paths)`.
#[allow(clippy::too_many_arguments)]
fn run_once(
    mode: &WatchMode,
    target: Option<&str>,
    expr: Option<&str>,
    use_daemon: bool,
    warm_vm: &mut Option<Vm>,
    store_override: Option<&str>,
    options: &[(String, String)],
    override_inputs: &[(String, String)],
    includes: &[String],
) -> (bool, BTreeSet<PathBuf>) {
    let t0 = Instant::now();
    match mode {
        WatchMode::Eval { strict, json, raw } => {
            #[cfg(unix)]
            {
                let cfg = JixConfig::load();
                let sock = crate::eval_daemon::default_socket_path();
                let want_daemon = use_daemon || cfg.use_daemon;
                let daemon_ready = if want_daemon {
                    crate::eval_daemon::unix::ensure_daemon_running(&sock).is_ok()
                } else {
                    sock.exists()
                        && crate::eval_daemon::unix::send_request(
                            &sock,
                            &crate::eval_daemon::DaemonRequest::Ping,
                        )
                        .is_ok()
                };
                if daemon_ready {
                    let cwd = std::env::current_dir()
                        .unwrap_or_else(|_| PathBuf::from("."))
                        .to_string_lossy()
                        .into_owned();
                    let req = crate::eval_daemon::DaemonRequest::WatchEval {
                        cwd,
                        target: target.map(ToOwned::to_owned),
                        expr: expr.map(ToOwned::to_owned),
                        strict: *strict,
                        json: *json,
                        raw: *raw,
                        include: includes.to_vec(),
                        options: options.to_vec(),
                        override_inputs: override_inputs.to_vec(),
                    };
                    if let Ok(crate::eval_daemon::DaemonResponse::WatchEvalResult {
                        ok,
                        stdout,
                        stderr,
                        eval_ms,
                        mutable_paths,
                    }) = crate::eval_daemon::unix::send_request(&sock, &req)
                    {
                        if !stdout.is_empty() {
                            print!("{stdout}");
                        }
                        if !stderr.is_empty() {
                            eprint!("{stderr}");
                        }
                        eprintln!(
                            "[jix watch] eval {} in {eval_ms:.1}ms (via jixd)",
                            if ok { "succeeded" } else { "failed" }
                        );
                        let deps: BTreeSet<PathBuf> =
                            mutable_paths.into_iter().map(PathBuf::from).collect();
                        return (ok, deps);
                    }
                }
            }

            let vm = prepare_warm_vm(warm_vm, store_override, options, override_inputs, includes);
            vm.enable_vfs_tracing();

            let res = eval_target(vm, target, expr, false);
            let deps = vm
                .take_vfs_trace()
                .map(|vfs| collect_mutable_paths(&vfs))
                .unwrap_or_default();

            let ok = match res {
                Ok(val) => {
                    if *raw {
                        if let Some((sid, _)) = vm.heap.get_string(val, &vm.interner) {
                            print!("{}", vm.interner.resolve(sid));
                            true
                        } else {
                            eprintln!("error: `--raw` requires a string result");
                            false
                        }
                    } else {
                        let formatted = if *json {
                            vm.format_json(val)
                        } else {
                            vm.format_value(val, *strict)
                        };
                        match formatted {
                            Ok(s) => {
                                println!("{s}");
                                true
                            }
                            Err(e) => {
                                crate::diagnostics::render_error(vm, &e);
                                false
                            }
                        }
                    }
                }
                Err(e) => {
                    crate::diagnostics::render_error(vm, &e);
                    false
                }
            };

            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[jix watch] eval {} in {ms:.1}ms (warm vm)",
                if ok { "succeeded" } else { "failed" }
            );
            (ok, deps)
        }

        WatchMode::Build { no_link, out_link } => {
            let vm = prepare_warm_vm(warm_vm, store_override, options, override_inputs, includes);
            vm.enable_vfs_tracing();

            let val_res = eval_target(vm, target, expr, true);
            let deps = vm
                .take_vfs_trace()
                .map(|vfs| collect_mutable_paths(&vfs))
                .unwrap_or_default();

            let ok = match val_res {
                Err(e) => {
                    crate::diagnostics::render_error(vm, &e);
                    false
                }
                Ok(val) => match extract_drv_and_out(vm, val) {
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        false
                    }
                    Ok((drv_path, out_path)) => {
                        match build_derivation_with_store(
                            vm,
                            &drv_path,
                            "out",
                            &out_path,
                            store_override,
                            true,
                        ) {
                            Ok(outcome) => {
                                if !*no_link
                                    && let Err(e) = create_out_link(&outcome.output_path, out_link)
                                {
                                    eprintln!(
                                        "warning: could not create symlink '{}': {e}",
                                        out_link.display()
                                    );
                                }
                                println!("{}", outcome.output_path);
                                true
                            }
                            Err(msg) => {
                                eprintln!("error: {msg}");
                                false
                            }
                        }
                    }
                },
            };

            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[jix watch] build {} in {ms:.1}ms",
                if ok { "succeeded" } else { "failed" }
            );
            (ok, deps)
        }

        WatchMode::Check { no_build, jobs } => {
            let flake_ref = target.unwrap_or(".");
            // Trace flake + check discovery so all mutable files referenced by the flake are watched
            let mut trace_vm = Vm::new();
            apply_vm_config(
                &mut trace_vm,
                store_override,
                options,
                override_inputs,
                includes,
            );
            trace_vm.enable_vfs_tracing();

            if let Ok(fl) = eval_flake(&mut trace_vm, flake_ref, jix_syntax::Span::default(), 0) {
                let sys = detect_current_system().to_owned();
                force_flake_checks_for_trace(&mut trace_vm, fl, &sys);
            }
            let deps = trace_vm
                .take_vfs_trace()
                .map(|vfs| collect_mutable_paths(&vfs))
                .unwrap_or_default();
            std::mem::forget(trace_vm);

            let cfg = JixConfig::load();
            let cache_path = cfg
                .cache_dir
                .as_ref()
                .map(|d| d.join("eval.redb"))
                .unwrap_or_else(EvalCache::default_path);
            let code = crate::ci_jobs::run_flake_check(
                flake_ref,
                &crate::ci_jobs::FlakeCheckOptions {
                    no_build: *no_build,
                    all_systems: false,
                    jobs: *jobs,
                    json: false,
                    keep_going: true,
                    only: None,
                },
                store_override,
                options,
                override_inputs,
                &cache_path,
            );
            let ok = code == ExitCode::SUCCESS;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[jix watch] check {} in {ms:.1}ms",
                if ok { "passed" } else { "failed" }
            );
            (ok, deps)
        }
    }
}

/// Extract all mutable (non-`/nix/store/`) file, directory, and existence-check paths
/// recorded by `TracedVfs`.
pub fn collect_mutable_paths(vfs: &TracedVfs) -> BTreeSet<PathBuf> {
    let mut out = BTreeSet::new();
    for p in vfs
        .file_hashes
        .keys()
        .chain(vfs.dir_hashes.keys())
        .chain(vfs.exists_checks.keys())
    {
        if !p.starts_with("/nix/store/") && !p.is_empty() {
            out.insert(PathBuf::from(p));
        }
    }
    out
}

fn add_fallback_target_paths(
    watched: &mut BTreeSet<PathBuf>,
    target: Option<&str>,
    mode: &WatchMode,
) {
    if let Some(t) = target {
        let p = Path::new(t);
        if p.exists() && !t.starts_with("/nix/store/") {
            let canon = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
            watched.insert(canon.clone());
            if canon.is_dir() {
                for name in ["flake.nix", "flake.lock", "default.nix"] {
                    let cand = canon.join(name);
                    if cand.exists() {
                        watched.insert(cand);
                    }
                }
            }
        } else if let Some((fref, _)) = t.split_once('#') {
            let fp = Path::new(fref);
            if fp.exists() && !fref.starts_with("/nix/store/") {
                let canon = fp.canonicalize().unwrap_or_else(|_| fp.to_path_buf());
                for name in ["flake.nix", "flake.lock"] {
                    let cand = canon.join(name);
                    if cand.exists() {
                        watched.insert(cand);
                    }
                }
            }
        }
    } else {
        let candidates: &[&str] = match mode {
            WatchMode::Check { .. } => &["flake.nix", "flake.lock"],
            WatchMode::Build { .. } => &["flake.nix", "flake.lock", "default.nix"],
            WatchMode::Eval { .. } => &["default.nix"],
        };
        for c in candidates {
            let p = Path::new(c);
            if p.exists() {
                watched.insert(p.canonicalize().unwrap_or_else(|_| p.to_path_buf()));
            }
        }
    }
}

fn stamp_path(path: &Path) -> PathStamp {
    match std::fs::metadata(path) {
        Ok(meta) => {
            let is_dir = meta.is_dir();
            let dir_entries = if is_dir {
                let mut names = Vec::new();
                if let Ok(rd) = std::fs::read_dir(path) {
                    for entry in rd.flatten() {
                        names.push(entry.file_name().to_string_lossy().into_owned());
                    }
                }
                names.sort_unstable();
                names
            } else {
                Vec::new()
            };
            PathStamp {
                exists: true,
                is_dir,
                len: meta.len(),
                modified: meta.modified().ok(),
                dir_entries,
            }
        }
        Err(_) => PathStamp {
            exists: false,
            is_dir: false,
            len: 0,
            modified: None,
            dir_entries: Vec::new(),
        },
    }
}

fn snapshot_paths(paths: &BTreeSet<PathBuf>) -> BTreeMap<PathBuf, PathStamp> {
    paths.iter().map(|p| (p.clone(), stamp_path(p))).collect()
}

fn detect_changes(
    paths: &BTreeSet<PathBuf>,
    prev: &mut BTreeMap<PathBuf, PathStamp>,
) -> Vec<PathBuf> {
    let mut changed = Vec::new();
    for p in paths {
        let cur = stamp_path(p);
        if prev.get(p) != Some(&cur) {
            changed.push(p.clone());
            prev.insert(p.clone(), cur);
        }
    }
    changed
}

fn print_watched_summary(watched: &BTreeSet<PathBuf>, poll_interval: Duration) {
    eprintln!(
        "[jix watch] watching {} mutable path(s) (polling every {}ms):",
        watched.len(),
        poll_interval.as_millis()
    );
    for p in watched.iter().take(12) {
        eprintln!("  • {}", display_rel(p));
    }
    if watched.len() > 12 {
        eprintln!("  • ... (+{} more)", watched.len() - 12);
    }
}

fn display_rel(p: &Path) -> String {
    if let Ok(cwd) = std::env::current_dir()
        && let Ok(rel) = p.strip_prefix(&cwd)
    {
        return rel.display().to_string();
    }
    p.display().to_string()
}

fn apply_vm_config(
    vm: &mut Vm,
    store_override: Option<&str>,
    options: &[(String, String)],
    override_inputs: &[(String, String)],
    includes: &[String],
) {
    if let Some(s) = store_override {
        vm.config.store = Some(s.to_owned());
    }
    for (k, v) in options {
        vm.config.apply_option(k, v);
    }
    for (inp, fref) in override_inputs {
        vm.flake_input_overrides.insert(inp.clone(), fref.clone());
    }
    for inc in includes {
        if let Some((prefix, path)) = inc.split_once('=') {
            vm.add_search_path(prefix.to_owned(), PathBuf::from(path));
        } else {
            vm.add_search_path(String::new(), PathBuf::from(inc));
        }
    }
}

fn eval_target(
    vm: &mut Vm,
    target: Option<&str>,
    expr: Option<&str>,
    prefer_packages: bool,
) -> Result<Value, jix_vm::EvalError> {
    if let Some(e) = expr {
        vm.eval_str(e)
    } else if let Some(t) = target {
        if let Some(inst) = parse_installable(t) {
            eval_installable(vm, &inst, prefer_packages)
        } else if prefer_packages
            && (Path::new(t).join("flake.nix").exists()
                || (!Path::new(t).exists() && !t.ends_with(".nix")))
        {
            let inst = Installable {
                flake_ref: t.to_owned(),
                attr_path: None,
            };
            eval_installable(vm, &inst, true)
        } else {
            vm.eval_file(Path::new(t))
        }
    } else if prefer_packages && Path::new("flake.nix").exists() {
        let inst = Installable {
            flake_ref: ".".to_owned(),
            attr_path: None,
        };
        eval_installable(vm, &inst, true)
    } else {
        vm.eval_file(Path::new("default.nix"))
    }
}

fn extract_drv_and_out(vm: &mut Vm, val: Value) -> Result<(String, String), String> {
    let val = vm.force(val).map_err(|e| e.to_string())?;
    let Some(aid) = val.as_attrset() else {
        return Err(format!(
            "target evaluated to a {}, expected a derivation attrset",
            val.type_name()
        ));
    };
    let drv_sym = vm.interner.intern("drvPath");
    let out_sym = vm.interner.intern("outPath");
    let drv_v = vm
        .heap
        .attrset_get(aid, drv_sym)
        .ok_or_else(|| "derivation attrset has no 'drvPath'".to_owned())?;
    let drv_v = vm.force(drv_v).map_err(|e| e.to_string())?;
    let out_v = vm
        .heap
        .attrset_get(aid, out_sym)
        .ok_or_else(|| "derivation attrset has no 'outPath'".to_owned())?;
    let out_v = vm.force(out_v).map_err(|e| e.to_string())?;

    let drv_path = vm
        .heap
        .get_string(drv_v, &vm.interner)
        .map(|(sid, _)| vm.interner.resolve(sid).to_owned())
        .ok_or_else(|| "'drvPath' is not a string".to_owned())?;
    let out_path = vm
        .heap
        .get_string(out_v, &vm.interner)
        .map(|(sid, _)| vm.interner.resolve(sid).to_owned())
        .ok_or_else(|| "'outPath' is not a string".to_owned())?;
    Ok((drv_path, out_path))
}

fn force_flake_checks_for_trace(vm: &mut Vm, fl: Value, sys: &str) {
    let Ok(fl) = vm.force(fl) else { return };
    let Some(aid) = fl.as_attrset() else { return };
    let checks_sym = vm.interner.intern("checks");
    let Some(cv) = vm.heap.attrset_get(aid, checks_sym) else {
        return;
    };
    let Ok(cv) = vm.force(cv) else { return };
    let Some(caid) = cv.as_attrset() else { return };
    let sys_sym = vm.interner.intern(sys);
    let Some(sv) = vm.heap.attrset_get(caid, sys_sym) else {
        return;
    };
    let Ok(sv) = vm.force(sv) else { return };
    let Some(said) = sv.as_attrset() else { return };
    let keys: Vec<_> = vm.heap.attrset_keys(said).to_vec();
    let drv_sym = vm.interner.intern("drvPath");
    for k in keys {
        if let Some(item) = vm.heap.attrset_get(said, k)
            && let Ok(item) = vm.force(item)
            && let Some(iaid) = item.as_attrset()
            && let Some(dv) = vm.heap.attrset_get(iaid, drv_sym)
        {
            let _ = vm.force(dv);
        }
    }
}

#[cfg(unix)]
fn create_out_link(out_path: &str, link_path: &Path) -> std::io::Result<()> {
    if link_path.symlink_metadata().is_ok() {
        let _ = std::fs::remove_file(link_path);
    }
    std::os::unix::fs::symlink(out_path, link_path)
}

#[cfg(not(unix))]
fn create_out_link(_out_path: &str, _link_path: &Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_mutable_paths_filters_nix_store() {
        let mut vfs = TracedVfs::new();
        vfs.file_hashes.insert(
            "/nix/store/00000000000000000000000000000000-nixpkgs".to_owned(),
            "immutable-store".to_owned(),
        );
        vfs.file_hashes
            .insert("/tmp/project/default.nix".to_owned(), "abc123".to_owned());
        vfs.dir_hashes
            .insert("/tmp/project/lib".to_owned(), "def456".to_owned());
        vfs.exists_checks
            .insert("/tmp/project/override.nix".to_owned(), false);
        vfs.exists_checks.insert(
            "/nix/store/11111111111111111111111111111111-foo".to_owned(),
            true,
        );

        let paths = collect_mutable_paths(&vfs);
        assert_eq!(paths.len(), 3);
        assert!(paths.contains(Path::new("/tmp/project/default.nix")));
        assert!(paths.contains(Path::new("/tmp/project/lib")));
        assert!(paths.contains(Path::new("/tmp/project/override.nix")));
    }

    #[test]
    fn detect_changes_catches_file_modify_and_create() {
        let base = std::env::temp_dir().join(format!("jix-watch-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let file_a = base.join("a.nix");
        let file_b = base.join("b.nix");
        std::fs::write(&file_a, "1 + 1\n").unwrap();

        let mut watched = BTreeSet::new();
        watched.insert(file_a.clone());
        watched.insert(file_b.clone());

        let mut snap = snapshot_paths(&watched);
        assert!(detect_changes(&watched, &mut snap).is_empty());

        // Modify file_a (different length guarantees immediate stamp change even on 1s mtime fs)
        std::fs::write(&file_a, "1 + 2 + 3\n").unwrap();
        let ch1 = detect_changes(&watched, &mut snap);
        assert_eq!(ch1, vec![file_a.clone()]);

        // Create previously non-existent file_b
        std::fs::write(&file_b, "42\n").unwrap();
        let ch2 = detect_changes(&watched, &mut snap);
        assert_eq!(ch2, vec![file_b.clone()]);

        let _ = std::fs::remove_dir_all(&base);
    }
}
