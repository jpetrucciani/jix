//! Instant `jix print-dev-env` & `direnv` drop-in (`use jix` / `use nix`) engine.
//!
//! Supports:
//! - Flakes: `.#devShells.<sys>.default`, `.#myShell`, `github:owner/repo`
//! - Legacy Nix files: `shell.nix`, `default.nix` (including `pkgs.mkShell` AND `pkgs.buildEnv`!)
//!
//! Caches the generated shell environment script in our lock-free, zero-write L2 cache
//! (`~1-2 ms` warm hit!), validating `flake.nix`, `flake.lock`, `shell.nix`, `default.nix`,
//! and all realized `/nix/store/` paths so `direnv` shell entry is instantaneous.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{IsTerminal, Write as IoWrite};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use jix_cache::EvalCache;
use jix_vm::{
    JixConfig, NixDaemonClient, Vm, build_derivation_with_store, detect_current_system,
    eval_installable, load_drv, parse_installable,
};

/// Internal Nix/stdenv derivation env keys that should NOT be exported verbatim into a user's
/// interactive shell (they belong to the Nix builder sandbox, not `direnv`).
const SKIP_ENV_KEYS: &[&str] = &[
    "__json",
    "__structuredAttrs",
    "args",
    "buildCommand",
    "buildInputs",
    "builder",
    "cmakeFlags",
    "configureFlags",
    "depsBuildBuild",
    "depsBuildBuildPropagated",
    "depsBuildTarget",
    "depsBuildTargetPropagated",
    "depsHostHost",
    "depsHostHostPropagated",
    "depsTargetTarget",
    "depsTargetTargetPropagated",
    "doCheck",
    "doInstallCheck",
    "dontUnpack",
    "ignoreCollisions",
    "manifest",
    "mesonFlags",
    "name",
    "nativeBuildInputs",
    "out",
    "outputs",
    "passAsFile",
    "patches",
    "paths",
    "pathsToLink",
    "phases",
    "postBuild",
    "preferLocalBuild",
    "propagatedBuildInputs",
    "propagatedNativeBuildInputs",
    "shellHook",
    "src",
    "stdenv",
    "strictDeps",
    "system",
    "extraOutputsToInstall",
];

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DevEnvResult {
    pub bash_script: String,
    pub bin_dirs: Vec<PathBuf>,
    pub exported_vars: BTreeMap<String, String>,
    pub shell_hook: Option<String>,
    pub from_cache: bool,
}

fn is_quiet_env() -> bool {
    std::env::var("JIX_QUIET").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn display_target_label(resolved_target: &str, cwd: &Path) -> String {
    let cwd_str = cwd.to_string_lossy();
    if let Some(rest) = resolved_target.strip_prefix(cwd_str.as_ref()) {
        if rest.is_empty() {
            return ".".to_owned();
        }
        if let Some(stripped) = rest.strip_prefix('/') {
            return stripped.to_owned();
        }
        if rest.starts_with('#') {
            return format!(".{rest}");
        }
    }
    resolved_target.to_owned()
}

fn short_drv_name(drv_path: &str) -> &str {
    let base = drv_path.rsplit('/').next().unwrap_or(drv_path);
    let no_hash = if base.len() > 33 && base.as_bytes()[32] == b'-' {
        &base[33..]
    } else {
        base
    };
    no_hash.strip_suffix(".drv").unwrap_or(no_hash)
}

fn format_duration_short(d: Duration) -> String {
    let ms = d.as_secs_f64() * 1000.0;
    if ms < 1000.0 {
        format!("{ms:.0}ms")
    } else {
        format!("{:.2}s", d.as_secs_f64())
    }
}

fn emit_status_inline(msg: &str) {
    let mut err = std::io::stderr();
    if err.is_terminal() {
        let _ = write!(err, "\r\x1b[2K{msg}");
    } else {
        let _ = writeln!(err, "{msg}");
    }
    let _ = err.flush();
}

fn finish_status_line(msg: &str) {
    let mut err = std::io::stderr();
    if err.is_terminal() {
        let _ = writeln!(err, "\r\x1b[2K{msg}");
    } else {
        let _ = writeln!(err, "{msg}");
    }
    let _ = err.flush();
}

/// Evaluate a dev environment inside an existing (potentially warm `jixd`) `Vm`,
/// realize missing inputs, pin GC-safe indirect roots, and return `DevEnvResult`.
#[allow(clippy::too_many_arguments)]
pub fn compute_dev_env_in_vm(
    vm: &mut Vm,
    cwd: &Path,
    resolved_target: &str,
    cache_path: &Path,
    store_override: Option<&str>,
    show_progress: bool,
    extract_drv_fn: impl Fn(
        &mut Vm,
        jix_value::Value,
    ) -> Result<(String, String, Option<String>), String>,
) -> Result<DevEnvResult, String> {
    let t_start = Instant::now();
    let label = display_target_label(resolved_target, cwd);
    if show_progress {
        emit_status_inline(&format!("jix: evaluating {label}..."));
    }

    let val = if let Some(inst) = parse_installable(resolved_target) {
        eval_devshell_installable(vm, &inst)?
    } else {
        let path = PathBuf::from(resolved_target);
        let mut v = vm.eval_file(&path).map_err(|e| e.to_string())?;
        // Auto-call top-level `{ pkgs ? ... }: ...` functions with `{}` (matching `nix-shell`)
        if v.tag() == jix_value::ValueTag::Closure {
            v = vm.call_with_empty_set(v).map_err(|e| e.to_string())?;
        }
        v
    };

    let mut bin_dirs: Vec<PathBuf> = Vec::new();
    let mut pkg_config_dirs: Vec<PathBuf> = Vec::new();
    let mut exported_vars: BTreeMap<String, String> = BTreeMap::new();
    let mut shell_hook: Option<String> = None;
    let mut realized_store_paths: BTreeSet<String> = BTreeSet::new();

    // Extract derivation inputs from the evaluated value (mkShell, buildEnv, or plain derivation)
    let mut input_drvs_to_realize: Vec<(String, String)> = Vec::new();

    // Check attrset fields (`nativeBuildInputs`, `buildInputs`, `packages`, `paths`, `inputsFrom`, `env`, `shellHook`)
    if let Some(aid) = val.as_attrset() {
        let collect_list_drvs = |vm: &mut Vm,
                                 set_id: jix_value::AttrSetId,
                                 attrs: &[&str],
                                 dst: &mut Vec<(String, String)>| {
            for attr in attrs {
                let sym = vm.interner.intern(attr);
                if let Some(lv) = vm.heap.attrset_get(set_id, sym)
                    && let Ok(lv) = vm.force(lv)
                    && let Some(lid) = lv.as_list()
                {
                    let items: Vec<_> = vm.heap.list(lid).to_vec();
                    for item in items {
                        if let Ok(iv) = vm.force(item)
                            && let Ok((dp, op, _)) = extract_drv_fn(vm, iv)
                        {
                            dst.push((dp, op));
                        }
                    }
                }
            }
        };

        collect_list_drvs(
            vm,
            aid,
            &[
                "nativeBuildInputs",
                "buildInputs",
                "packages",
                "paths",
                "propagatedBuildInputs",
                "propagatedNativeBuildInputs",
                "depsBuildBuild",
            ],
            &mut input_drvs_to_realize,
        );

        // Also unpack `inputsFrom` (used heavily by `pkgs.mkShell { inputsFrom = [ pkg ]; }`)
        let if_sym = vm.interner.intern("inputsFrom");
        if let Some(ifv) = vm.heap.attrset_get(aid, if_sym)
            && let Ok(ifv) = vm.force(ifv)
            && let Some(lid) = ifv.as_list()
        {
            let items: Vec<_> = vm.heap.list(lid).to_vec();
            for item in items {
                if let Ok(iv) = vm.force(item)
                    && let Some(sub_aid) = iv.as_attrset()
                {
                    collect_list_drvs(
                        vm,
                        sub_aid,
                        &[
                            "nativeBuildInputs",
                            "buildInputs",
                            "propagatedBuildInputs",
                            "propagatedNativeBuildInputs",
                        ],
                        &mut input_drvs_to_realize,
                    );
                }
            }
        }

        // Check `shellHook`
        let hook_sym = vm.interner.intern("shellHook");
        if let Some(hv) = vm.heap.attrset_get(aid, hook_sym)
            && let Ok(hv) = vm.force(hv)
            && let Some((sid, _)) = vm.heap.get_string(hv)
        {
            let h = vm.interner.resolve(sid).trim().to_owned();
            if !h.is_empty() {
                shell_hook = Some(h);
            }
        }

        // Check `env` attrset (e.g. `mkShell { env = { FOO = "bar"; }; }` or `buildEnv.overrideAttrs { env = ...; }`)
        let env_sym = vm.interner.intern("env");
        if let Some(ev) = vm.heap.attrset_get(aid, env_sym)
            && let Ok(ev) = vm.force(ev)
            && let Some(eaid) = ev.as_attrset()
        {
            let keys: Vec<_> = vm.heap.attrset_keys(eaid).to_vec();
            for k in keys {
                if let Some(kv) = vm.heap.attrset_get(eaid, k)
                    && let Ok(kv) = vm.force(kv)
                {
                    let kname = vm.interner.resolve(k).to_owned();
                    if let Some((sid, _)) = vm.heap.get_string(kv) {
                        exported_vars.insert(kname, vm.interner.resolve(sid).to_owned());
                    } else if let Some(n) = vm.heap.get_int(kv) {
                        exported_vars.insert(kname, n.to_string());
                    }
                }
            }
        }
    }

    // Also inspect the top-level derivation's own ATerm env for custom env vars (like `mkShell { FOO = "bar"; }`)
    if let Ok((drv_path, _out_path, _)) = extract_drv_fn(vm, val)
        && let Ok(parsed) = load_drv(vm, &drv_path)
    {
        for (k, v) in &parsed.env {
            if !SKIP_ENV_KEYS.contains(&k.as_str()) && is_valid_shell_ident(k) {
                exported_vars.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        if shell_hook.is_none()
            && let Some(h) = parsed.env.get("shellHook")
        {
            let trimmed = h.trim();
            if !trimmed.is_empty() {
                shell_hook = Some(trimmed.to_owned());
            }
        }
        // If no explicit list attrs were found (e.g. custom derivation), fall back to `inputDrvs`
        if input_drvs_to_realize.is_empty() {
            for dep_drv in parsed.input_drvs.keys() {
                if let Ok(dep_parsed) = load_drv(vm, dep_drv)
                    && let Some((op, _, _)) = dep_parsed.outputs.get("out")
                {
                    input_drvs_to_realize.push((dep_drv.clone(), op.clone()));
                }
            }
        }
    }

    // Pre-check all input derivations on a single `nix-daemon` connection first so we know
    // up front how many missing inputs need realization (and can report `[k/N]` + live nom TUI).
    let mut seen_drvs = BTreeSet::new();
    let mut missing_drvs: Vec<(String, String)> = Vec::new();
    let mut daemon_check = NixDaemonClient::connect_configured(store_override, &vm.config).ok();
    for (dp, op) in input_drvs_to_realize {
        if !seen_drvs.insert(dp.clone()) {
            continue;
        }
        let already_valid = if !op.is_empty() {
            if let Some(ref mut c) = daemon_check {
                c.is_valid_path(&op).unwrap_or(false)
            } else {
                Path::new(&op).exists()
            }
        } else {
            false
        };

        if already_valid {
            realized_store_paths.insert(op);
        } else {
            missing_drvs.push((dp, op));
        }
    }

    if !missing_drvs.is_empty() {
        // Drop check client before building so we don't hold two connections unnecessarily.
        daemon_check = None;
        let total = missing_drvs.len();
        if show_progress {
            finish_status_line(&format!(
                "jix: realizing {total} missing devShell input{}...",
                if total == 1 { "" } else { "s" }
            ));
        }
        for (idx, (dp, op)) in missing_drvs.into_iter().enumerate() {
            if show_progress {
                eprintln!("jix: [{}/{}] {}", idx + 1, total, short_drv_name(&dp));
            }
            match build_derivation_with_store(vm, &dp, "out", &op, store_override, show_progress) {
                Ok(o) => {
                    realized_store_paths.insert(o.output_path);
                }
                Err(_) => continue,
            }
        }
    }

    // BFS transitive `nix-support/propagated-build-inputs` & `propagated-native-build-inputs`
    // so C headers, pkg-config files, Python site-packages, and transitive CLI tools are included!
    let mut queue: std::collections::VecDeque<String> =
        realized_store_paths.iter().cloned().collect();
    let mut visited_store: BTreeSet<String> = realized_store_paths.clone();
    let mut python_dirs: Vec<PathBuf> = Vec::new();
    let mut include_dirs: Vec<PathBuf> = Vec::new();
    let mut lib_dirs: Vec<PathBuf> = Vec::new();

    while let Some(sp) = queue.pop_front() {
        let root = PathBuf::from(&sp);
        let b = root.join("bin");
        if b.exists() && !bin_dirs.contains(&b) {
            bin_dirs.push(b);
        }
        for pc in &[root.join("lib/pkgconfig"), root.join("share/pkgconfig")] {
            if pc.exists() && !pkg_config_dirs.contains(pc) {
                pkg_config_dirs.push(pc.clone());
            }
        }
        let inc = root.join("include");
        if inc.exists() && !include_dirs.contains(&inc) {
            include_dirs.push(inc);
        }
        let lib = root.join("lib");
        if lib.exists() {
            if !lib_dirs.contains(&lib) {
                lib_dirs.push(lib.clone());
            }
            // Detect Python `lib/python3.*/site-packages`
            if let Ok(rd) = std::fs::read_dir(&lib) {
                for ent in rd.flatten() {
                    let fname = ent.file_name().to_string_lossy().into_owned();
                    if fname.starts_with("python") {
                        let sp_dir = ent.path().join("site-packages");
                        if sp_dir.exists() && !python_dirs.contains(&sp_dir) {
                            python_dirs.push(sp_dir);
                        }
                    }
                }
            }
        }

        // Propagated inputs files in `nix-support/`
        for prop_file in &[
            "nix-support/propagated-build-inputs",
            "nix-support/propagated-native-build-inputs",
        ] {
            if let Ok(txt) = std::fs::read_to_string(root.join(prop_file)) {
                for tok in txt.split_whitespace() {
                    if tok.starts_with("/nix/store/")
                        && Path::new(tok).exists()
                        && visited_store.insert(tok.to_owned())
                    {
                        realized_store_paths.insert(tok.to_owned());
                        queue.push_back(tok.to_owned());
                    }
                }
            }
        }
    }

    // Pin indirect GC roots (just like `nix-direnv`) so `nix-collect-garbage` never deletes cached devShell inputs!
    if !realized_store_paths.is_empty() {
        let gc_dir = gc_roots_dir_for(cwd, resolved_target, cache_path);
        let symlinks = write_gc_root_symlinks(&gc_dir, &realized_store_paths);
        if !symlinks.is_empty() {
            let mut client = daemon_check
                .take()
                .or_else(|| NixDaemonClient::connect_configured(store_override, &vm.config).ok());
            if let Some(ref mut c) = client {
                for link in &symlinks {
                    let _ = c.add_indirect_root(&link.to_string_lossy());
                }
            }
        }
    }

    // Record all realized store paths as VFS deps so GC invalidates the cached dev-env automatically!
    if let Some(ref mut vfs) = vm.vfs_trace {
        for sp in &realized_store_paths {
            vfs.record_immutable_store_file(Path::new(sp));
        }
    }

    let bash_script = render_bash_dev_env(
        &bin_dirs,
        &pkg_config_dirs,
        &python_dirs,
        &include_dirs,
        &lib_dirs,
        &exported_vars,
        shell_hook.as_deref(),
    );

    if show_progress {
        finish_status_line(&format!(
            "jix: dev-env ready in {} ({} store path{}, GC-rooted)",
            format_duration_short(t_start.elapsed()),
            realized_store_paths.len(),
            if realized_store_paths.len() == 1 {
                ""
            } else {
                "s"
            }
        ));
    }

    Ok(DevEnvResult {
        bash_script,
        bin_dirs,
        exported_vars,
        shell_hook,
        from_cache: false,
    })
}

/// Resolve and evaluate a dev environment target (flake ref, `shell.nix`, or `default.nix`),
/// realizing any missing input store paths via `nix-daemon`, pinning GC-safe indirect roots,
/// and returning an eval-able bash script plus structured `PATH` / env vars.
#[allow(clippy::too_many_arguments)]
pub fn compute_dev_env(
    target: Option<&str>,
    use_cache: bool,
    use_daemon: bool,
    cfg: &JixConfig,
    cache_path: &Path,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    includes: &[String],
    extract_drv_fn: impl Fn(
        &mut Vm,
        jix_value::Value,
    ) -> Result<(String, String, Option<String>), String>,
    apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
) -> Result<DevEnvResult, String> {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let resolved_target = resolve_dev_target(target, &cwd);

    // 1. Lock-free L2 cache fast path (~1-2 ms!)
    let cache_handle = if use_cache {
        let key = EvalCache::make_key(&format!("devenv:{resolved_target}"), false, false, true);
        if let Ok(db) = EvalCache::open(cache_path) {
            if let Ok(Some(cached_json)) = db.lookup(&key)
                && let Ok(cached) = serde_json::from_str::<CachedDevEnv>(&cached_json)
            {
                return Ok(DevEnvResult {
                    bash_script: cached.bash_script,
                    bin_dirs: cached.bin_dirs.into_iter().map(PathBuf::from).collect(),
                    exported_vars: cached.exported_vars,
                    shell_hook: cached.shell_hook,
                    from_cache: true,
                });
            }
            Some((db, key))
        } else {
            None
        }
    } else {
        None
    };

    let show_progress = !is_quiet_env();
    let target_label = display_target_label(&resolved_target, &cwd);

    // 2. Resident `jixd` fast path on L2 cache miss (~50-150ms instead of ~3.9s!):
    // Used when `--daemon` or `use-daemon = true`, OR opportunistically if `jixd` is already running!
    #[cfg(unix)]
    {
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
            let t_daemon = Instant::now();
            if show_progress {
                emit_status_inline(&format!("jix: evaluating {target_label} (via jixd)..."));
            }
            let req = crate::eval_daemon::DaemonRequest::DevEnv {
                cwd: cwd.to_string_lossy().into_owned(),
                resolved_target: resolved_target.clone(),
                use_cache,
                store_override: store_override.map(ToOwned::to_owned),
                include: includes.to_vec(),
                options: cli_options.to_vec(),
                override_inputs: cli_override_inputs.to_vec(),
            };
            if let Ok(crate::eval_daemon::DaemonResponse::DevEnvResult {
                ok: true,
                result: Some(res),
                ..
            }) = crate::eval_daemon::unix::send_request(&sock, &req)
            {
                if show_progress {
                    finish_status_line(&format!(
                        "jix: dev-env ready in {} ({} bin dir{}, via jixd)",
                        format_duration_short(t_daemon.elapsed()),
                        res.bin_dirs.len(),
                        if res.bin_dirs.len() == 1 { "" } else { "s" }
                    ));
                }
                return Ok(res);
            }
        }
    }

    // 3. Local VM fallback with VFS tracing + L1.5 cache
    let mut vm = Vm::new();
    apply_overrides_fn(&mut vm, store_override, cli_options, cli_override_inputs);
    if let Some((ref db, _)) = cache_handle {
        vm.enable_vfs_tracing();
        if vm.config.enable_l15_cache {
            vm.attach_l15_cache(db);
        }
    }
    apply_includes_fn(&mut vm, includes.to_vec());

    let result = compute_dev_env_in_vm(
        &mut vm,
        &cwd,
        &resolved_target,
        cache_path,
        store_override,
        show_progress,
        extract_drv_fn,
    )?;

    // Flush L1.5 bytecode & commit L2 dev-env cache
    if let Some((db, key)) = cache_handle {
        vm.flush_l15_cache(&db);
        if let Some(vfs) = vm.take_vfs_trace() {
            commit_cached_dev_env(&db, &key, &result, vfs);
        }
    }

    std::mem::forget(vm);
    Ok(result)
}

pub fn commit_cached_dev_env(
    db: &EvalCache,
    key: &str,
    result: &DevEnvResult,
    vfs: jix_cache::TracedVfs,
) {
    let cached = CachedDevEnv {
        bash_script: result.bash_script.clone(),
        bin_dirs: result
            .bin_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        exported_vars: result.exported_vars.clone(),
        shell_hook: result.shell_hook.clone(),
    };
    if let Ok(json) = serde_json::to_string(&cached) {
        let _ = db.commit(key, &vfs.into_entry(json));
    }
}

/// Choose the GC root symlink directory: `.direnv/jix-gcroots/` when inside a `direnv` project,
/// otherwise `<cache_dir>/gcroots/<hash_of_target>/`.
pub(crate) fn gc_roots_dir_for(cwd: &Path, resolved_target: &str, cache_path: &Path) -> PathBuf {
    let direnv_dir = cwd.join(".direnv");
    if direnv_dir.is_dir() {
        return direnv_dir.join("jix-gcroots");
    }
    let key = EvalCache::make_key(&format!("gcroot:{resolved_target}"), false, false, true);
    let short = &key[..16.min(key.len())];
    cache_path
        .parent()
        .unwrap_or_else(|| Path::new("/tmp"))
        .join("gcroots")
        .join(short)
}

/// Write symlinks for every realized `/nix/store/...` path into `gc_dir` and prune stale symlinks
/// from previous generations so old devShells become eligible for garbage collection.
pub(crate) fn write_gc_root_symlinks(
    gc_dir: &Path,
    store_paths: &BTreeSet<String>,
) -> Vec<PathBuf> {
    if std::fs::create_dir_all(gc_dir).is_err() {
        return Vec::new();
    }
    let mut desired: BTreeMap<String, PathBuf> = BTreeMap::new();
    for sp in store_paths {
        let Some(base) = Path::new(sp).file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        desired.insert(base.to_owned(), PathBuf::from(sp));
    }

    // Prune stale symlinks no longer in this devShell
    if let Ok(entries) = std::fs::read_dir(gc_dir) {
        for ent in entries.flatten() {
            let fname = ent.file_name().to_string_lossy().into_owned();
            if !desired.contains_key(&fname) {
                let _ = std::fs::remove_file(ent.path());
            }
        }
    }

    let mut created = Vec::with_capacity(desired.len());
    #[cfg(unix)]
    for (fname, target) in desired {
        let link = gc_dir.join(fname);
        if let Ok(existing) = std::fs::read_link(&link)
            && existing == target
        {
            created.push(link);
            continue;
        }
        let _ = std::fs::remove_file(&link);
        if std::os::unix::fs::symlink(&target, &link).is_ok() {
            created.push(link);
        }
    }
    #[cfg(not(unix))]
    let _ = desired;
    created
}

/// Resolve a flake installable following upstream `nix develop` / `use flake` precedence:
/// - `.#` or `.`: `devShells.<sys>.default` -> `devShell.<sys>` -> `packages.<sys>.default`
/// - `.#foo`: `devShells.<sys>.foo` -> `packages.<sys>.foo` -> `legacyPackages.<sys>.foo` -> `foo`
fn eval_devshell_installable(
    vm: &mut Vm,
    inst: &jix_vm::Installable,
) -> Result<jix_value::Value, String> {
    let sys = detect_current_system();
    let candidates: Vec<Option<String>> = match inst.attr_path.as_deref() {
        None | Some("") => vec![
            Some(format!("devShells.\"{sys}\".default")),
            Some(format!("devShell.\"{sys}\"")),
            Some(format!("packages.\"{sys}\".default")),
        ],
        Some(ap)
            if ap.starts_with("devShells.")
                || ap.starts_with("devShell.")
                || ap.starts_with("packages.")
                || ap.starts_with("legacyPackages.") =>
        {
            vec![Some(ap.to_owned())]
        }
        Some(ap) => vec![
            Some(format!("devShells.\"{sys}\".{ap}")),
            Some(format!("packages.\"{sys}\".{ap}")),
            Some(format!("legacyPackages.\"{sys}\".{ap}")),
            Some(ap.to_owned()),
        ],
    };

    let mut last_err = String::new();
    for attr_path in candidates {
        let try_inst = jix_vm::Installable {
            flake_ref: inst.flake_ref.clone(),
            attr_path,
        };
        match eval_installable(vm, &try_inst, false) {
            Ok(v) => return Ok(v),
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(last_err)
}

fn resolve_dev_target(target: Option<&str>, cwd: &Path) -> String {
    if let Some(t) = target {
        if parse_installable(t).is_some() {
            return t.to_owned();
        }
        let p = Path::new(t);
        if p.is_dir() {
            if p.join("flake.nix").exists() {
                return format!("{}#", t.trim_end_matches('/'));
            }
            if p.join("shell.nix").exists() {
                return p
                    .join("shell.nix")
                    .canonicalize()
                    .unwrap_or_else(|_| p.join("shell.nix"))
                    .to_string_lossy()
                    .into_owned();
            }
            if p.join("default.nix").exists() {
                return p
                    .join("default.nix")
                    .canonicalize()
                    .unwrap_or_else(|_| p.join("default.nix"))
                    .to_string_lossy()
                    .into_owned();
            }
        }
        return p
            .canonicalize()
            .unwrap_or_else(|_| p.to_path_buf())
            .to_string_lossy()
            .into_owned();
    }
    // Auto-detect in cwd: prefer `shell.nix` > `flake.nix` > `default.nix` (matching `use nix` / `nix develop`)
    if cwd.join("shell.nix").exists() {
        return cwd.join("shell.nix").to_string_lossy().into_owned();
    }
    if cwd.join("flake.nix").exists() {
        return format!("{}#", cwd.display());
    }
    if cwd.join("default.nix").exists() {
        return cwd.join("default.nix").to_string_lossy().into_owned();
    }
    format!("{}#", cwd.display())
}

fn is_valid_shell_ident(k: &str) -> bool {
    let mut bytes = k.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn sh_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn render_bash_dev_env(
    bin_dirs: &[PathBuf],
    pkg_config_dirs: &[PathBuf],
    python_dirs: &[PathBuf],
    include_dirs: &[PathBuf],
    lib_dirs: &[PathBuf],
    exported_vars: &BTreeMap<String, String>,
    shell_hook: Option<&str>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Generated by jix print-dev-env");
    if !bin_dirs.is_empty() {
        let joined: String = bin_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(":");
        let _ = writeln!(out, "export PATH={}:\"$PATH\"", sh_quote(&joined));
    }
    if !pkg_config_dirs.is_empty() {
        let joined: String = pkg_config_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(":");
        let _ = writeln!(
            out,
            "export PKG_CONFIG_PATH={}${{PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}}",
            sh_quote(&joined)
        );
    }
    if !python_dirs.is_empty() {
        let joined: String = python_dirs
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(":");
        let _ = writeln!(
            out,
            "export PYTHONPATH={}${{PYTHONPATH:+:$PYTHONPATH}}",
            sh_quote(&joined)
        );
    }
    if !include_dirs.is_empty() {
        let flags: String = include_dirs
            .iter()
            .map(|p| format!("-isystem {}", p.display()))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(
            out,
            "export NIX_CFLAGS_COMPILE={}${{NIX_CFLAGS_COMPILE:+ $NIX_CFLAGS_COMPILE}}",
            sh_quote(&flags)
        );
    }
    if !lib_dirs.is_empty() {
        let flags: String = lib_dirs
            .iter()
            .map(|p| format!("-L{}", p.display()))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(
            out,
            "export NIX_LDFLAGS={}${{NIX_LDFLAGS:+ $NIX_LDFLAGS}}",
            sh_quote(&flags)
        );
    }
    for (k, v) in exported_vars {
        let _ = writeln!(out, "export {k}={}", sh_quote(v));
    }
    let _ = writeln!(out, "export IN_NIX_SHELL='impure'");
    let _ = writeln!(out, "export IN_JIX_SHELL='1'");
    if let Some(hook) = shell_hook {
        let _ = writeln!(out, "{hook}");
    }
    out
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CachedDevEnv {
    bash_script: String,
    bin_dirs: Vec<String>,
    exported_vars: BTreeMap<String, String>,
    shell_hook: Option<String>,
}

/// Print a drop-in `direnv` stdlib integration (`~/.config/direnv/lib/jix.sh`).
pub fn direnv_rc_snippet() -> &'static str {
    r#"# jix direnv integration — drop-in replacement for `use nix` / `use flake`
# Install once:
#   mkdir -p ~/.config/direnv/lib
#   jix direnv-rc > ~/.config/direnv/lib/jix.sh
#
# Then in any `.envrc`:
#   use jix                     # auto-detects shell.nix, flake.nix, or default.nix (~1-2 ms cached!)
#   use jix || use nix          # try jix, fall back cleanly to upstream nix on any error
#   use jix .# || use flake     # try jix flake devShell, fall back cleanly to `use flake`
#   use jix .#dev               # explicit flake devShell
#   use jix default.nix
#
# To make existing `.envrc` files with `use nix` / `use flake` automatically try jix first
# (and fall back to upstream `use_nix` / `use_flake` if jix ever fails):
#   export JIX_OVERRIDE_DIRENV=1

use_jix() {
  local target="${1:-}"
  for f in flake.nix flake.lock shell.nix default.nix; do
    if [[ -f "$f" ]]; then
      watch_file "$f"
    fi
  done
  local env_script
  if [[ -n "$target" ]]; then
    env_script="$(jix print-dev-env --cache "$target")" || return 1
  else
    env_script="$(jix print-dev-env --cache)" || return 1
  fi
  eval "$env_script"
}

if [[ "${JIX_OVERRIDE_DIRENV:-0}" == "1" ]]; then
  if declare -F use_nix >/dev/null 2>&1 && ! declare -F _jix_orig_use_nix >/dev/null 2>&1; then
    eval "$(declare -f use_nix | sed '1s/^use_nix/_jix_orig_use_nix/')"
  fi
  if declare -F use_flake >/dev/null 2>&1 && ! declare -F _jix_orig_use_flake >/dev/null 2>&1; then
    eval "$(declare -f use_flake | sed '1s/^use_flake/_jix_orig_use_flake/')"
  fi

  use_nix() {
    if [[ $# -gt 0 ]]; then
      use_jix "$@" && return 0
    elif [[ -f shell.nix ]]; then
      use_jix shell.nix && return 0
    elif [[ -f default.nix ]]; then
      use_jix default.nix && return 0
    else
      use_jix && return 0
    fi
    if declare -F _jix_orig_use_nix >/dev/null 2>&1; then
      log_status "jix failed; falling back to upstream use_nix"
      _jix_orig_use_nix "$@"
    else
      return 1
    fi
  }

  use_flake() {
    local target="${1:-.#}"
    # Skip non-flag flake ref (e.g. `use flake .#dev` or `use flake`)
    if [[ "$target" == -* ]]; then
      target=".#"
    fi
    use_jix "$target" && return 0
    if declare -F _jix_orig_use_flake >/dev/null 2>&1; then
      log_status "jix failed; falling back to upstream use_flake"
      _jix_orig_use_flake "$@"
    else
      return 1
    fi
  }
fi
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gc_roots_create_and_prune_stale_symlinks() {
        let base = std::env::temp_dir().join(format!("jix-gcroot-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let direnv = base.join(".direnv");
        std::fs::create_dir_all(&direnv).unwrap();

        let gc_dir = gc_roots_dir_for(&base, "default.nix", Path::new("/tmp/cache.redb"));
        assert_eq!(gc_dir, direnv.join("jix-gcroots"));

        let mut set1 = BTreeSet::new();
        set1.insert("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-pkg-a".to_owned());
        set1.insert("/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-pkg-b".to_owned());
        let links1 = write_gc_root_symlinks(&gc_dir, &set1);
        assert_eq!(links1.len(), 2);
        assert!(
            gc_dir
                .join("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-pkg-a")
                .symlink_metadata()
                .is_ok()
        );

        let mut set2 = BTreeSet::new();
        set2.insert("/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-pkg-b".to_owned());
        set2.insert("/nix/store/cccccccccccccccccccccccccccccccc-pkg-c".to_owned());
        let links2 = write_gc_root_symlinks(&gc_dir, &set2);
        assert_eq!(links2.len(), 2);
        assert!(
            gc_dir
                .join("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-pkg-a")
                .symlink_metadata()
                .is_err(),
            "stale symlink should be pruned"
        );
        assert!(
            gc_dir
                .join("cccccccccccccccccccccccccccccccc-pkg-c")
                .symlink_metadata()
                .is_ok()
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn progress_formatting_helpers() {
        let cwd = Path::new("/home/user/proj");
        assert_eq!(
            display_target_label("/home/user/proj/default.nix", cwd),
            "default.nix"
        );
        assert_eq!(display_target_label("/home/user/proj#", cwd), ".#");
        assert_eq!(display_target_label("/home/user/proj#dev", cwd), ".#dev");
        assert_eq!(
            short_drv_name("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-openssl-3.5.9.drv"),
            "openssl-3.5.9"
        );
        assert_eq!(format_duration_short(Duration::from_millis(185)), "185ms");
        assert_eq!(format_duration_short(Duration::from_millis(1420)), "1.42s");
    }
}
