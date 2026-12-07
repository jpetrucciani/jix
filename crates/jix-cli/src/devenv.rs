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
use std::path::{Path, PathBuf};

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

#[derive(Clone, Debug)]
pub struct DevEnvResult {
    pub bash_script: String,
    pub bin_dirs: Vec<PathBuf>,
    pub exported_vars: BTreeMap<String, String>,
    pub shell_hook: Option<String>,
    pub from_cache: bool,
}

/// Resolve and evaluate a dev environment target (flake ref, `shell.nix`, or `default.nix`),
/// realizing any missing input store paths via `nix-daemon`, and return an eval-able bash script
/// plus structured `PATH` / env vars for `jix develop` and `direnv`.
#[allow(clippy::too_many_arguments)]
pub fn compute_dev_env(
    target: Option<&str>,
    use_cache: bool,
    _cfg: &JixConfig,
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

    // 2. Evaluate target in VM with VFS tracing + L1.5 cache
    let mut vm = Vm::new();
    apply_overrides_fn(&mut vm, store_override, cli_options, cli_override_inputs);
    if let Some((ref db, _)) = cache_handle {
        vm.enable_vfs_tracing();
        if vm.config.enable_l15_cache {
            vm.attach_l15_cache(db);
        }
    }
    apply_includes_fn(&mut vm, includes.to_vec());

    let val = if let Some(inst) = parse_installable(&resolved_target) {
        eval_devshell_installable(&mut vm, &inst)?
    } else {
        let path = PathBuf::from(&resolved_target);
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
            &mut vm,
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
                        &mut vm,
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
    if let Ok((drv_path, _out_path, _)) = extract_drv_fn(&mut vm, val)
        && let Ok(parsed) = load_drv(&vm, &drv_path)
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
                if let Ok(dep_parsed) = load_drv(&vm, dep_drv)
                    && let Some((op, _, _)) = dep_parsed.outputs.get("out")
                {
                    input_drvs_to_realize.push((dep_drv.clone(), op.clone()));
                }
            }
        }
    }

    // Flush L1.5 bytecode before building/realizing
    if let Some((ref db, _)) = cache_handle {
        vm.flush_l15_cache(db);
    }

    // Realize missing inputs via `nix-daemon` (fast-path checks validity on a single daemon connection first!)
    let mut seen_drvs = BTreeSet::new();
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

        let out_path = if already_valid {
            op
        } else {
            // Drop check client before build so we don't hold two connections unnecessarily
            daemon_check = None;
            match build_derivation_with_store(&vm, &dp, "out", &op, store_override, false) {
                Ok(o) => o.output_path,
                Err(_) => continue,
            }
        };

        realized_store_paths.insert(out_path.clone());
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

    if let Some((db, key)) = cache_handle
        && let Some(vfs) = vm.take_vfs_trace()
    {
        let cached = CachedDevEnv {
            bash_script: bash_script.clone(),
            bin_dirs: bin_dirs
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            exported_vars: exported_vars.clone(),
            shell_hook: shell_hook.clone(),
        };
        if let Ok(json) = serde_json::to_string(&cached) {
            let _ = db.commit(&key, &vfs.into_entry(json));
        }
    }

    std::mem::forget(vm);
    Ok(DevEnvResult {
        bash_script,
        bin_dirs,
        exported_vars,
        shell_hook,
        from_cache: false,
    })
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
