//! Instant `jix print-dev-env` & `direnv` drop-in (`use jix` / `use nix`) engine.
//!
//! Supports:
//! - Flakes: `.#devShells.<sys>.default`, `.#myShell`, `github:owner/repo`
//! - Legacy Nix files: `shell.nix`, `default.nix` (including `pkgs.mkShell` AND `pkgs.buildEnv`!)
//!
//! Caches the generated shell environment script in our lock-free, zero-write L2 cache
//! (`~1-2 ms` warm hit!), validating `flake.nix`, `flake.lock`, `shell.nix`, `default.nix`,
//! and all realized `/nix/store/` paths so `direnv` shell entry is instantaneous.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{IsTerminal, Write as IoWrite};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use jix_cache::EvalCache;
use jix_vm::{
    JixConfig, NixDaemonClient, Vm, build_derivations_with_store, detect_current_system,
    eval_installable, load_drv, parse_installable,
};

/// Versioned L2 cache key prefix for rendered dev-env scripts (bump whenever rendering/realization
/// semantics change so stale entries from older `jix` versions automatically invalidate).
pub const DEVENV_CACHE_KEY_PREFIX: &str = "jix-env:v4:";

/// Build a complete L2 cache key for a dev-env evaluation that distinguishes CLI overrides,
/// `-p` packages, `-I` search paths, `--arg`/`--argstr`, `--impure`, and `NIX_PATH`.
#[allow(clippy::too_many_arguments)]
pub fn make_dev_env_cache_key(
    resolved_target: &str,
    packages: &[String],
    options: &[(String, String)],
    override_inputs: &[(String, String)],
    includes: &[String],
    nix_args: &[(String, String)],
    nix_argstrs: &[(String, String)],
    impure: bool,
) -> String {
    let mut raw = String::from(DEVENV_CACHE_KEY_PREFIX);
    if packages.is_empty() {
        raw.push_str(resolved_target);
    } else {
        raw.push_str("pkgs:");
        raw.push_str(&packages.join(","));
    }
    if impure {
        raw.push_str("|impure=1");
    }
    if !options.is_empty() {
        raw.push_str("|opt=");
        for (k, v) in options {
            let _ = write!(raw, "{k}={v};");
        }
    }
    if !override_inputs.is_empty() {
        raw.push_str("|ov=");
        for (k, v) in override_inputs {
            let _ = write!(raw, "{k}={v};");
        }
    }
    if !includes.is_empty() {
        raw.push_str("|I=");
        raw.push_str(&includes.join(":"));
    }
    if !nix_args.is_empty() {
        raw.push_str("|arg=");
        for (k, v) in nix_args {
            let _ = write!(raw, "{k}={v};");
        }
    }
    if !nix_argstrs.is_empty() {
        raw.push_str("|argstr=");
        for (k, v) in nix_argstrs {
            let _ = write!(raw, "{k}={v};");
        }
    }
    if let Ok(np) = std::env::var("NIX_PATH")
        && !np.is_empty()
    {
        raw.push_str("|NIX_PATH=");
        raw.push_str(&np);
    }
    EvalCache::make_key(&raw, false, false, true)
}

/// Build a synthetic Nix expression for `jix print-dev-env -p pkg1 pkg2 ...` (`use nix -p ...`).
pub fn build_packages_shell_expr(packages: &[String]) -> Result<String, String> {
    if packages.is_empty() {
        return Err("no packages specified for -p/--packages".to_owned());
    }
    let mut cleaned = Vec::with_capacity(packages.len());
    for pkg in packages {
        let p = pkg.trim();
        if p.is_empty() {
            continue;
        }
        if !p
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'+'))
        {
            return Err(format!("invalid package attribute name '{p}'"));
        }
        cleaned.push(p.to_owned());
    }
    if cleaned.is_empty() {
        return Err("no valid packages specified for -p/--packages".to_owned());
    }
    Ok(format!(
        "let pkgs = if (builtins.tryEval <nixpkgs>).success then import <nixpkgs> {{}} else (builtins.getFlake \"nixpkgs\").legacyPackages.${{builtins.currentSystem}}; in {{ buildInputs = with pkgs; [ {} ]; }}",
        cleaned.join(" ")
    ))
}

/// Internal Nix/stdenv derivation env keys that should NOT be exported verbatim into a user's
/// interactive shell (they belong to the Nix builder sandbox, not `direnv`).
const SKIP_ENV_KEYS: &[&str] = &[
    "__ignoreNulls",
    "__json",
    "__structuredAttrs",
    "allowSubstitutes",
    "args",
    "buildCommand",
    "buildInputs",
    "buildPhase",
    "builder",
    "checkCollisionContents",
    "chosenOutputs",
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
    "extraOutputsToInstall",
    "extraPathsFrom",
    "extraPrefix",
    "ignoreCollisions",
    "ignoreSingleFileOutputs",
    "includeClosures",
    "manifest",
    "mesonFlags",
    "name",
    "nativeBuildInputs",
    "out",
    "outputChecks",
    "outputs",
    "passAsFile",
    "patches",
    "paths",
    "pathsToLink",
    "phases",
    "pkgs",
    "postBuild",
    "preferLocalBuild",
    "propagatedBuildInputs",
    "propagatedNativeBuildInputs",
    "shellHook",
    "src",
    "stdenv",
    "strictDeps",
    "system",
    "userHook",
];

#[derive(Clone, Debug)]
struct DevInputDrv {
    drv_path: String,
    output_name: String,
    out_path: String,
    /// True for PATH/build-input packages (`buildInputs`, `nativeBuildInputs`, `packages`, `paths`,
    /// `inputsFrom`, etc.); false for string-context-only deps of `shellHook` or exported env vars
    /// (e.g. `${pkgs.busybox}/bin/tr` or `${_UV_SITE}`), which MUST be realized & GC-rooted
    /// without polluting `$PATH`.
    add_to_path: bool,
}

fn push_drv_from_context(vm: &Vm, ctx_id: u32, add_to_path: bool, dst: &mut Vec<DevInputDrv>) {
    for elem in vm.heap.contexts.get(ctx_id) {
        match *elem {
            jix_value::ContextElement::DrvOutput { drv_path, output } => {
                let dp = vm.interner.resolve(drv_path).to_owned();
                let out_name = vm.interner.resolve(output).to_owned();
                let op = load_drv(vm, &dp)
                    .ok()
                    .and_then(|p| p.outputs.get(&out_name).map(|(o, _, _)| o.clone()))
                    .unwrap_or_default();
                dst.push(DevInputDrv {
                    drv_path: dp,
                    output_name: out_name,
                    out_path: op,
                    add_to_path,
                });
            }
            jix_value::ContextElement::AllDrvOutputs(drv_path) => {
                let dp = vm.interner.resolve(drv_path).to_owned();
                if let Ok(parsed) = load_drv(vm, &dp) {
                    for (out_name, (op, _, _)) in parsed.outputs {
                        dst.push(DevInputDrv {
                            drv_path: dp.clone(),
                            output_name: out_name,
                            out_path: op,
                            add_to_path,
                        });
                    }
                }
            }
            jix_value::ContextElement::Plain(_) => {}
        }
    }
}

fn extract_output_name(vm: &mut Vm, aid: jix_value::AttrSetId) -> String {
    let on_sym = vm.interner.intern("outputName");
    if let Some(ov) = vm.heap.attrset_get(aid, on_sym)
        && let Ok(ov) = vm.force(ov)
        && let Some((s, _)) = vm.heap.get_str(ov, &vm.interner)
        && !s.is_empty()
    {
        return s.to_owned();
    }
    "out".to_owned()
}

fn collect_drvs_from_value(
    vm: &mut Vm,
    val: jix_value::Value,
    add_to_path: bool,
    dst: &mut Vec<DevInputDrv>,
    extract_drv_fn: &impl Fn(
        &mut Vm,
        jix_value::Value,
    ) -> Result<(String, String, Option<String>), String>,
    depth: usize,
) -> Result<(), String> {
    if depth > 16 {
        return Ok(());
    }
    let v = vm
        .force(val)
        .map_err(|e| crate::diagnostics::format_eval_error(vm, &e, false))?;
    if let Some(lid) = v.as_list() {
        let items: Vec<_> = vm.heap.list(lid).to_vec();
        let mut par_triggered = false;
        for (i, &item) in items.iter().enumerate() {
            let t0 = (!par_triggered && i < 4 && items.len() >= 4).then(std::time::Instant::now);
            collect_drvs_from_value(vm, item, add_to_path, dst, extract_drv_fn, depth + 1)?;
            if let Some(start) = t0
                && Vm::should_parallel_force(items.len() - i, start.elapsed().as_nanos() as u64)
            {
                par_triggered = true;
                vm.speculative_parallel_force_drvs(&items[i + 1..], 2);
            }
        }
        return Ok(());
    }
    if let Some(aid) = v.as_attrset() {
        let drv_sym = vm.interner.intern("drvPath");
        if vm.heap.attrset_get(aid, drv_sym).is_some() {
            let (dp, op, _) = extract_drv_fn(vm, v)?;
            let out_name = extract_output_name(vm, aid);
            dst.push(DevInputDrv {
                drv_path: dp.clone(),
                output_name: out_name.clone(),
                out_path: op,
                add_to_path,
            });
            if add_to_path {
                // Also inspect `meta.outputsToInstall` (e.g. `["bin" "man"]`) and sibling `"bin"`
                // output for multi-output derivations (like `curl`, `openssl`, `jq`) whose default
                // output is `"out"` while binaries live in `"bin"`.
                let mut extra_outs: Vec<String> = Vec::new();
                let meta_sym = vm.interner.intern("meta");
                if let Some(mv) = vm.heap.attrset_get(aid, meta_sym)
                    && let Ok(mv) = vm.force(mv)
                    && let Some(maid) = mv.as_attrset()
                {
                    let oti_sym = vm.interner.intern("outputsToInstall");
                    if let Some(ov) = vm.heap.attrset_get(maid, oti_sym)
                        && let Ok(ov) = vm.force(ov)
                        && let Some(olid) = ov.as_list()
                    {
                        let oitems: Vec<_> = vm.heap.list(olid).to_vec();
                        for oi in oitems {
                            if let Ok(oiv) = vm.force(oi)
                                && let Some((s, _)) = vm.heap.get_str(oiv, &vm.interner)
                            {
                                let s = s.to_owned();
                                if s != out_name && !extra_outs.contains(&s) {
                                    extra_outs.push(s);
                                }
                            }
                        }
                    }
                }
                if out_name == "out" && !extra_outs.iter().any(|s| s == "bin") {
                    extra_outs.push("bin".to_owned());
                }
                for extra in extra_outs {
                    let sym = vm.interner.intern(&extra);
                    if let Some(sub) = vm.heap.attrset_get(aid, sym)
                        && let Ok(sub_v) = vm.force(sub)
                        && let Ok((sub_dp, sub_op, _)) = extract_drv_fn(vm, sub_v)
                        && sub_dp == dp
                    {
                        dst.push(DevInputDrv {
                            drv_path: sub_dp,
                            output_name: extra,
                            out_path: sub_op,
                            add_to_path: true,
                        });
                    }
                }
            }
            return Ok(());
        }
        // Handle `pkgs.buildEnv` `{ name = ...; path = drv; priority = ...; }` entries
        let path_sym = vm.interner.intern("path");
        if let Some(pv) = vm.heap.attrset_get(aid, path_sym) {
            collect_drvs_from_value(vm, pv, add_to_path, dst, extract_drv_fn, depth + 1)?;
            return Ok(());
        }
        // Handle `pkgs.buildEnv` `chosenOutputs` `{ paths = [ drv ... ]; priority = ...; }` entries
        let paths_sym = vm.interner.intern("paths");
        if let Some(psv) = vm.heap.attrset_get(aid, paths_sym) {
            collect_drvs_from_value(vm, psv, add_to_path, dst, extract_drv_fn, depth + 1)?;
        }
        return Ok(());
    }
    if let Some((_, ctx_id)) = vm.heap.get_str(v, &vm.interner)
        && ctx_id != 0
    {
        push_drv_from_context(vm, ctx_id, add_to_path, dst);
    }
    Ok(())
}

/// Extract all `/nix/store/<32-char-hash>-<name>` root store paths appearing in a shell string
/// or exported env var value.
fn extract_store_paths_from_text(text: &str, out: &mut BTreeSet<String>) {
    const PREFIX: &str = "/nix/store/";
    let bytes = text.as_bytes();
    let mut i = 0;
    while let Some(rel) = text[i..].find(PREFIX) {
        let start = i + rel;
        let name_start = start + PREFIX.len();
        if name_start + 33 <= bytes.len() && bytes[name_start + 32] == b'-' {
            let mut end = name_start + 33;
            while end < bytes.len() {
                let b = bytes[end];
                if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.' | b'_' | b'?' | b'=')
                {
                    end += 1;
                } else {
                    break;
                }
            }
            if end > name_start + 33 {
                out.insert(text[start..end].to_owned());
            }
            i = end;
        } else {
            i = name_start;
        }
    }
}

/// Parse `__structuredAttrs` JSON (`parsed.env["__json"]`) into shell env exports and optional `shellHook`.
fn extract_structured_attrs_env(
    json_str: &str,
    exported_vars: &mut BTreeMap<String, String>,
    shell_hook: &mut Option<String>,
) {
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(json_str)
    else {
        return;
    };
    if shell_hook.is_none()
        && let Some(serde_json::Value::String(h)) = map.get("shellHook")
    {
        let trimmed = h.trim();
        if !trimmed.is_empty() {
            *shell_hook = Some(trimmed.to_owned());
        }
    }
    for (k, v) in map {
        if SKIP_ENV_KEYS.contains(&k.as_str()) || !is_valid_shell_ident(&k) {
            continue;
        }
        let val_str = match v {
            serde_json::Value::String(s) => Some(s),
            serde_json::Value::Number(n) => Some(n.to_string()),
            serde_json::Value::Bool(true) => Some("1".to_owned()),
            _ => None,
        };
        if let Some(s) = val_str {
            exported_vars.entry(k).or_insert(s);
        }
    }
}

fn is_allowed_setup_hook_var(key: &str) -> bool {
    const ALLOWED_HOOK_VARS: &[&str] = &[
        "JAVA_HOME",
        "SDKROOT",
        "DEVELOPER_DIR",
        "MACOSX_DEPLOYMENT_TARGET",
        "LIBCLANG_PATH",
        "PKG_CONFIG",
        "SSL_CERT_FILE",
        "NIX_SSL_CERT_FILE",
        "LOCALE_ARCHIVE",
        "CARGO_HOME",
        "RUST_SRC_PATH",
        "GOROOT",
    ];
    ALLOWED_HOOK_VARS.contains(&key)
        || key.starts_with("NIX_CC_WRAPPER_TARGET_HOST_")
        || key.starts_with("NIX_BINTOOLS_WRAPPER_TARGET_HOST_")
        || key.starts_with("NIX_PKG_CONFIG_WRAPPER_TARGET_HOST_")
}

/// Extract simple literal `export KEY=VAL` lines from a package's `nix-support/setup-hook`
/// without executing stdenv-only shell helper functions (`addEnvHooks`, `addToSearchPath`, etc.).
///
/// Crucially, this also extracts Nix wrapper role-activation exports
/// (`NIX_CC_WRAPPER_TARGET_HOST_<salt>=1`, `NIX_BINTOOLS_WRAPPER_TARGET_HOST_<salt>=1`,
/// `NIX_PKG_CONFIG_WRAPPER_TARGET_HOST_<salt>=1`) so wrapped `clang`/`gcc`/`ld`/`pkg-config`
/// actually consume `NIX_CFLAGS_COMPILE`, `NIX_LDFLAGS`, and `PKG_CONFIG_PATH`.
fn extract_safe_setup_hook_exports(hook_text: &str, exported_vars: &mut BTreeMap<String, String>) {
    for raw_line in hook_text.lines() {
        let line = raw_line.trim();
        let Some(rest) = line.strip_prefix("export ") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some((k, v)) = rest.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if !is_allowed_setup_hook_var(key) || !is_valid_shell_ident(key) {
            continue;
        }
        let val = v.trim().trim_end_matches(';').trim();
        // Reject dynamic shell substitutions or expansions so we never emit broken syntax
        if val.contains("$(") || val.contains('`') || val.contains('$') {
            continue;
        }
        let unquoted = if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            &val[1..val.len() - 1]
        } else {
            val
        };
        if !unquoted.is_empty() {
            exported_vars
                .entry(key.to_owned())
                .or_insert_with(|| unquoted.to_owned());
        }
    }
}

/// Extract mutable local file paths read during evaluation from `TracedVfs` so `direnv`
/// automatically watches transitive local imports (`./pins/*.json`, `./overlays/*.nix`, etc.).
fn collect_watched_local_files(vm: &Vm) -> Vec<String> {
    let Some(ref vfs) = vm.vfs_trace else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for path_str in vfs.file_hashes.keys() {
        if path_str.starts_with("/nix/store/")
            || path_str.contains("/.direnv/")
            || path_str.starts_with("/etc/")
            || path_str.starts_with("/proc/")
        {
            continue;
        }
        let p = Path::new(path_str);
        if p.is_file() {
            files.push(path_str.clone());
        }
    }
    files
}

/// Match Nixpkgs `binutils-wrapper` `bintoolsWrapper_addLDVars`: only treat a `lib/` directory
/// as a linker/CMake library directory when it actually contains library artifacts (skipping
/// `lib/cmake`, `lib/pkgconfig`, `lib/python3.*`, etc. that bloat `NIX_LDFLAGS`).
fn dir_has_library_files(dir: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("lib")
            || s.ends_with(".a")
            || s.ends_with(".so")
            || s.contains(".so.")
            || s.ends_with(".dylib")
            || s.ends_with(".tbd")
        {
            return true;
        }
    }
    false
}

#[derive(Default)]
struct DevSearchPaths {
    bin_dirs: Vec<PathBuf>,
    pkg_config_dirs: Vec<PathBuf>,
    python_dirs: Vec<PathBuf>,
    include_dirs: Vec<PathBuf>,
    framework_dirs: Vec<PathBuf>,
    lib_dirs: Vec<PathBuf>,
    cmake_prefix_dirs: Vec<PathBuf>,
    nixpkgs_cmake_prefix_dirs: Vec<PathBuf>,
    xdg_data_dirs: Vec<PathBuf>,
    aclocal_dirs: Vec<PathBuf>,
    man_dirs: Vec<PathBuf>,
    gi_typelib_dirs: Vec<PathBuf>,
}

impl DevSearchPaths {
    fn to_prepend_map(&self) -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        let join_colon = |dirs: &[PathBuf]| -> String {
            dirs.iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(":")
        };
        if !self.bin_dirs.is_empty() {
            m.insert("PATH".to_owned(), join_colon(&self.bin_dirs));
        }
        if !self.pkg_config_dirs.is_empty() {
            m.insert(
                "PKG_CONFIG_PATH".to_owned(),
                join_colon(&self.pkg_config_dirs),
            );
        }
        if !self.python_dirs.is_empty() {
            m.insert("PYTHONPATH".to_owned(), join_colon(&self.python_dirs));
        }
        if !self.include_dirs.is_empty() || !self.framework_dirs.is_empty() {
            let mut flags = Vec::with_capacity(self.include_dirs.len() + self.framework_dirs.len());
            for p in &self.include_dirs {
                flags.push(format!("-isystem {}", p.display()));
            }
            for p in &self.framework_dirs {
                flags.push(format!("-iframework {}", p.display()));
            }
            m.insert("NIX_CFLAGS_COMPILE".to_owned(), flags.join(" "));
        }
        if !self.include_dirs.is_empty() {
            m.insert(
                "CMAKE_INCLUDE_PATH".to_owned(),
                join_colon(&self.include_dirs),
            );
        }
        if !self.framework_dirs.is_empty() {
            m.insert(
                "CMAKE_FRAMEWORK_PATH".to_owned(),
                join_colon(&self.framework_dirs),
            );
        }
        if !self.lib_dirs.is_empty() {
            let flags = self
                .lib_dirs
                .iter()
                .map(|p| format!("-L{}", p.display()))
                .collect::<Vec<_>>()
                .join(" ");
            m.insert("NIX_LDFLAGS".to_owned(), flags);
            m.insert("CMAKE_LIBRARY_PATH".to_owned(), join_colon(&self.lib_dirs));
        }
        if !self.cmake_prefix_dirs.is_empty() {
            m.insert(
                "CMAKE_PREFIX_PATH".to_owned(),
                join_colon(&self.cmake_prefix_dirs),
            );
        }
        if !self.nixpkgs_cmake_prefix_dirs.is_empty() {
            m.insert(
                "NIXPKGS_CMAKE_PREFIX_PATH".to_owned(),
                join_colon(&self.nixpkgs_cmake_prefix_dirs),
            );
        }
        if !self.xdg_data_dirs.is_empty() {
            m.insert("XDG_DATA_DIRS".to_owned(), join_colon(&self.xdg_data_dirs));
        }
        if !self.aclocal_dirs.is_empty() {
            m.insert("ACLOCAL_PATH".to_owned(), join_colon(&self.aclocal_dirs));
        }
        if !self.man_dirs.is_empty() {
            m.insert("MANPATH".to_owned(), join_colon(&self.man_dirs));
        }
        if !self.gi_typelib_dirs.is_empty() {
            m.insert(
                "GI_TYPELIB_PATH".to_owned(),
                join_colon(&self.gi_typelib_dirs),
            );
        }
        m
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DevEnvResult {
    pub bash_script: String,
    pub bin_dirs: Vec<PathBuf>,
    pub exported_vars: BTreeMap<String, String>,
    pub shell_hook: Option<String>,
    #[serde(default)]
    pub watched_files: Vec<String>,
    #[serde(default)]
    pub path_vars: BTreeMap<String, String>,
    #[serde(default)]
    pub realized_store_paths: Vec<String>,
    pub from_cache: bool,
}

impl DevEnvResult {
    /// Render upstream-compatible `nix print-dev-env --json` output:
    /// `{ "variables": { "<NAME>": { "type": "exported" | "var", "value": "..." } }, "bashFunctions": {} }`.
    pub fn render_nix_json(&self) -> String {
        let mut vars = serde_json::Map::new();
        for (k, v) in &self.path_vars {
            let merged = if k == "PATH" {
                match std::env::var("PATH") {
                    Ok(cur) if !cur.is_empty() => format!("{v}:{cur}"),
                    _ => v.clone(),
                }
            } else if k == "NIX_CFLAGS_COMPILE" || k == "NIX_LDFLAGS" {
                match std::env::var(k) {
                    Ok(cur) if !cur.is_empty() => format!("{v} {cur}"),
                    _ => v.clone(),
                }
            } else {
                match std::env::var(k) {
                    Ok(cur) if !cur.is_empty() => format!("{v}:{cur}"),
                    _ => v.clone(),
                }
            };
            vars.insert(
                k.clone(),
                serde_json::json!({ "type": "exported", "value": merged }),
            );
        }
        for (k, v) in &self.exported_vars {
            vars.insert(
                k.clone(),
                serde_json::json!({ "type": "exported", "value": v }),
            );
        }
        vars.insert(
            "IN_NIX_SHELL".to_owned(),
            serde_json::json!({ "type": "exported", "value": "impure" }),
        );
        vars.insert(
            "IN_JIX_SHELL".to_owned(),
            serde_json::json!({ "type": "exported", "value": "1" }),
        );
        if let Some(ref hook) = self.shell_hook {
            vars.insert(
                "shellHook".to_owned(),
                serde_json::json!({ "type": "var", "value": hook }),
            );
        }
        let root = serde_json::json!({
            "variables": vars,
            "bashFunctions": {},
        });
        serde_json::to_string_pretty(&root).unwrap_or_else(|_| "{}".to_owned())
    }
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
/// realize missing inputs in a single parallel batch, pin GC-safe indirect roots,
/// collect transitive local watched files, and return `DevEnvResult`.
#[allow(clippy::too_many_arguments)]
pub fn compute_dev_env_in_vm(
    vm: &mut Vm,
    cwd: &Path,
    resolved_target: &str,
    packages: &[String],
    nix_args: &[(String, String)],
    nix_argstrs: &[(String, String)],
    cache_path: &Path,
    store_override: Option<&str>,
    show_progress: bool,
    extract_drv_fn: impl Fn(
        &mut Vm,
        jix_value::Value,
    ) -> Result<(String, String, Option<String>), String>,
) -> Result<DevEnvResult, String> {
    let t_start = Instant::now();
    let label = if packages.is_empty() {
        display_target_label(resolved_target, cwd)
    } else {
        format!("-p {}", packages.join(" "))
    };
    if show_progress {
        emit_status_inline(&format!("jix-env: evaluating {label}..."));
    }

    let val = if !packages.is_empty() {
        let expr = build_packages_shell_expr(packages)?;
        vm.eval_str(&expr)
            .map_err(|e| crate::diagnostics::format_eval_error(vm, &e, false))?
    } else if let Some(inst) = parse_installable(resolved_target) {
        eval_devshell_installable(vm, &inst)?
    } else {
        let path = PathBuf::from(resolved_target);
        let mut v = vm
            .eval_file(&path)
            .map_err(|e| crate::diagnostics::format_eval_error(vm, &e, false))?;
        // Auto-call top-level `{ pkgs ? ... }: ...` functions with CLI `--arg`/`--argstr` or `{}`
        if v.tag() == jix_value::ValueTag::Closure {
            if nix_args.is_empty() && nix_argstrs.is_empty() {
                v = vm
                    .call_with_empty_set(v)
                    .map_err(|e| crate::diagnostics::format_eval_error(vm, &e, false))?;
            } else {
                let mut pairs: Vec<(String, jix_value::Value)> = Vec::new();
                for (name, expr_str) in nix_args {
                    let av = vm
                        .eval_str(expr_str)
                        .map_err(|e| crate::diagnostics::format_eval_error(vm, &e, false))?;
                    pairs.push((name.clone(), av));
                }
                for (name, s) in nix_argstrs {
                    let sid = vm.interner.intern(s);
                    pairs.push((name.clone(), jix_value::Value::string_plain(sid)));
                }
                v = vm
                    .call_with_attr_args(v, pairs)
                    .map_err(|e| crate::diagnostics::format_eval_error(vm, &e, false))?;
            }
        }
        v
    };

    let mut exported_vars: BTreeMap<String, String> = BTreeMap::new();
    let mut shell_hook: Option<String> = None;
    let mut realized_store_paths: BTreeSet<String> = BTreeSet::new();

    // Extract derivation inputs from the evaluated value (mkShell, buildEnv, or plain derivation)
    let mut input_drvs_to_realize: Vec<DevInputDrv> = Vec::new();

    const PATH_INPUT_ATTRS: &[&str] = &[
        "nativeBuildInputs",
        "buildInputs",
        "packages",
        "paths",
        "propagatedBuildInputs",
        "propagatedNativeBuildInputs",
        "depsBuildBuild",
        "depsHostHost",
        "depsTargetTarget",
    ];

    // Check attrset fields (`nativeBuildInputs`, `buildInputs`, `packages`, `paths`, `inputsFrom`, `env`, `shellHook`)
    if let Some(aid) = val.as_attrset() {
        let collect_list_drvs = |vm: &mut Vm,
                                 set_id: jix_value::AttrSetId,
                                 attrs: &[&str],
                                 dst: &mut Vec<DevInputDrv>|
         -> Result<(), String> {
            for attr in attrs {
                let sym = vm.interner.intern(attr);
                if let Some(lv) = vm.heap.attrset_get(set_id, sym) {
                    collect_drvs_from_value(vm, lv, true, dst, &extract_drv_fn, 0)
                        .map_err(|e| format!("failed to evaluate `{attr}`: {e}"))?;
                }
            }
            Ok(())
        };

        let clear_on_err = |e: String| -> String {
            if show_progress {
                finish_status_line(&format!("jix-env: failed evaluating {label}"));
            }
            e
        };

        collect_list_drvs(vm, aid, PATH_INPUT_ATTRS, &mut input_drvs_to_realize)
            .map_err(clear_on_err)?;

        // Also check `drvAttrs` if top-level didn't expose the build inputs directly
        if input_drvs_to_realize.is_empty() {
            let da_sym = vm.interner.intern("drvAttrs");
            if let Some(dav) = vm.heap.attrset_get(aid, da_sym) {
                let dav = vm.force(dav).map_err(|e| {
                    let msg = crate::diagnostics::format_eval_error(vm, &e, false);
                    clear_on_err(format!("failed to evaluate `drvAttrs`: {msg}"))
                })?;
                if let Some(daid) = dav.as_attrset() {
                    collect_list_drvs(vm, daid, PATH_INPUT_ATTRS, &mut input_drvs_to_realize)
                        .map_err(clear_on_err)?;
                    if input_drvs_to_realize.is_empty() {
                        collect_list_drvs(vm, daid, &["chosenOutputs"], &mut input_drvs_to_realize)
                            .map_err(clear_on_err)?;
                    }
                }
            }
        }

        // Also unpack `inputsFrom` (used heavily by `pkgs.mkShell { inputsFrom = [ pkg ]; }`)
        let if_sym = vm.interner.intern("inputsFrom");
        if let Some(ifv) = vm.heap.attrset_get(aid, if_sym) {
            let ifv = vm.force(ifv).map_err(|e| {
                let msg = crate::diagnostics::format_eval_error(vm, &e, false);
                clear_on_err(format!("failed to evaluate `inputsFrom`: {msg}"))
            })?;
            if let Some(lid) = ifv.as_list() {
                let items: Vec<_> = vm.heap.list(lid).to_vec();
                for item in items {
                    let iv = vm.force(item).map_err(|e| {
                        let msg = crate::diagnostics::format_eval_error(vm, &e, false);
                        clear_on_err(format!("failed to evaluate `inputsFrom` entry: {msg}"))
                    })?;
                    if let Some(sub_aid) = iv.as_attrset() {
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
                        )
                        .map_err(clear_on_err)?;
                    }
                }
            }
        }

        // For `pkgs.mkShell` / `stdenv.mkDerivation` (not `mkShellNoCC` or `buildEnv`, where
        // `stdenv.cc == null`), include `stdenv.cc` after user-declared inputs so an explicit
        // compiler in `packages`/`buildInputs` always takes precedence, without pulling in
        // `stdenv`'s `initialPath` (`coreutils`, `gnugrep`, etc.).
        let stdenv_sym = vm.interner.intern("stdenv");
        let stdenv_val = vm.heap.attrset_get(aid, stdenv_sym).or_else(|| {
            let da_sym = vm.interner.intern("drvAttrs");
            vm.heap
                .attrset_get(aid, da_sym)
                .and_then(|dav| vm.force(dav).ok())
                .and_then(|dav| dav.as_attrset())
                .and_then(|daid| vm.heap.attrset_get(daid, stdenv_sym))
        });
        if let Some(sv) = stdenv_val
            && let Ok(sv) = vm.force(sv)
            && let Some(said) = sv.as_attrset()
        {
            let cc_sym = vm.interner.intern("cc");
            if let Some(ccv) = vm.heap.attrset_get(said, cc_sym)
                && let Ok(ccv) = vm.force(ccv)
                && ccv.as_attrset().is_some()
            {
                let _ = collect_drvs_from_value(
                    vm,
                    ccv,
                    true,
                    &mut input_drvs_to_realize,
                    &extract_drv_fn,
                    0,
                );
            }
        }

        // Check `shellHook` (and realize any string-context deps like `${pkgs.busybox}/bin/tr` or `${_UV_SITE}`!)
        let hook_sym = vm.interner.intern("shellHook");
        if let Some(hv) = vm.heap.attrset_get(aid, hook_sym) {
            let hv = vm.force(hv).map_err(|e| {
                let msg = crate::diagnostics::format_eval_error(vm, &e, false);
                clear_on_err(format!("failed to evaluate `shellHook`: {msg}"))
            })?;
            if let Some((s, ctx_id)) = vm.heap.get_str(hv, &vm.interner) {
                let h = s.trim().to_owned();
                if ctx_id != 0 {
                    push_drv_from_context(vm, ctx_id, false, &mut input_drvs_to_realize);
                }
                if !h.is_empty() {
                    shell_hook = Some(h);
                }
            }
        }

        // Check `env` attrset (e.g. `mkShell { env = { FOO = "bar"; }; }` or `buildEnv.overrideAttrs { env = ...; }`)
        let env_sym = vm.interner.intern("env");
        if let Some(ev) = vm.heap.attrset_get(aid, env_sym) {
            let ev = vm.force(ev).map_err(|e| {
                let msg = crate::diagnostics::format_eval_error(vm, &e, false);
                clear_on_err(format!("failed to evaluate `env`: {msg}"))
            })?;
            if let Some(eaid) = ev.as_attrset() {
                let keys: Vec<_> = vm.heap.attrset_keys(eaid).to_vec();
                for k in keys {
                    if let Some(kv) = vm.heap.attrset_get(eaid, k) {
                        let kname = vm.interner.resolve(k).to_owned();
                        let kv = vm.force(kv).map_err(|e| {
                            let msg = crate::diagnostics::format_eval_error(vm, &e, false);
                            clear_on_err(format!("failed to evaluate `env.{kname}`: {msg}"))
                        })?;
                        if let Some((s, ctx_id)) = vm.heap.get_str(kv, &vm.interner) {
                            let val_owned = s.to_owned();
                            if ctx_id != 0 {
                                push_drv_from_context(
                                    vm,
                                    ctx_id,
                                    false,
                                    &mut input_drvs_to_realize,
                                );
                            }
                            exported_vars.insert(kname, val_owned);
                        } else if let Some(n) = vm.heap.get_int(kv) {
                            exported_vars.insert(kname, n.to_string());
                        }
                    }
                }
            }
        }
    }

    // Also inspect the top-level derivation's own ATerm env & `__structuredAttrs` (`__json`)
    // for custom env vars (e.g. `mkShell { FOO = "bar"; }` or `buildEnv.overrideAttrs (_: { NIXUP = ...; } // uvEnvVars)`),
    // and ensure every store path referenced in `shellHook` / exported env vars is realized.
    // Note: if `val` is a derivation (has `drvPath`), propagate evaluation errors instead of
    // silently returning a partial/empty devShell without env vars or PATH entries!
    let is_derivation = val.as_attrset().is_some_and(|aid| {
        let drv_sym = vm.interner.intern("drvPath");
        vm.heap.attrset_get(aid, drv_sym).is_some()
    });
    if is_derivation {
        let has_path_inputs = input_drvs_to_realize.iter().any(|d| d.add_to_path);

        // Fast path for `buildEnv` / `mkShell`: when we ALREADY collected the PATH input
        // derivations AND `val.drvAttrs` is a standard (non-`__structuredAttrs`, default-outputs)
        // derivation, extract custom env vars, `shellHook`, and string-context deps directly from
        // `drvAttrs` (skipping `SKIP_ENV_KEYS` like `builder`, `pkgs`, `buildCommand`, `stdenv`)!
        // This avoids forcing `buildEnv.drvPath` (which otherwise forces `perl`, `stdenvNoCC`,
        // `builtins.toJSON` of all `paths`, and `derivationStrict` of the wrapper derivation that
        // `jix print-dev-env` never builds!).
        let mut handled_via_drv_attrs = false;
        if has_path_inputs
            && let Some(aid) = val.as_attrset()
            && let Some(dav) = vm.heap.attrset_get(aid, vm.interner.intern("drvAttrs"))
            && let Ok(dav_forced) = vm.force(dav)
            && let Some(daid) = dav_forced.as_attrset()
        {
            let sa_sym = vm.interner.intern("__structuredAttrs");
            let is_structured = vm
                .heap
                .attrset_get(daid, sa_sym)
                .and_then(|v| vm.force(v).ok())
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let outs_sym = vm.interner.intern("outputs");
            let has_custom_outputs = vm.heap.attrset_get(daid, outs_sym).is_some_and(|ov| {
                let Ok(ov) = vm.force(ov) else {
                    return true;
                };
                let Some(lid) = ov.as_list() else {
                    return true;
                };
                let items = vm.heap.list(lid);
                if items.len() != 1 {
                    return true;
                }
                let Ok(first) = vm.force(items[0]) else {
                    return true;
                };
                vm.heap
                    .get_str(first, &vm.interner)
                    .map(|(s, _)| s != "out")
                    .unwrap_or(true)
            });

            if !is_structured && !has_custom_outputs {
                let ignore_nulls = vm
                    .heap
                    .attrset_get(daid, vm.interner.intern("ignoreNulls"))
                    .or_else(|| {
                        vm.heap
                            .attrset_get(daid, vm.interner.intern("__ignoreNulls"))
                    })
                    .and_then(|v| vm.force(v).ok())
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);

                let keys: Vec<_> = vm.heap.attrset_keys(daid).to_vec();
                for k in keys {
                    let kname = vm.interner.resolve(k).to_owned();
                    let is_hook = kname == "shellHook";
                    if !is_hook
                        && (kname == "ignoreNulls"
                            || SKIP_ENV_KEYS.contains(&kname.as_str())
                            || !is_valid_shell_ident(&kname))
                    {
                        continue;
                    }
                    if is_hook && shell_hook.is_some() {
                        continue;
                    }
                    if !is_hook && exported_vars.contains_key(&kname) {
                        continue;
                    }
                    let Some(kv) = vm.heap.attrset_get(daid, k) else {
                        continue;
                    };
                    let kv = vm.force(kv).map_err(|e| {
                        if show_progress {
                            finish_status_line(&format!("jix-env: failed evaluating {label}"));
                        }
                        let msg = crate::diagnostics::format_eval_error(vm, &e, false);
                        format!("failed to evaluate devShell derivation: {msg}")
                    })?;
                    if ignore_nulls && kv.is_null() {
                        continue;
                    }
                    let (val_str, ctx_id) = vm.coerce_drv_env_value(kv).map_err(|e| {
                        if show_progress {
                            finish_status_line(&format!("jix-env: failed evaluating {label}"));
                        }
                        let msg = crate::diagnostics::format_eval_error(vm, &e, false);
                        format!("failed to evaluate devShell derivation: {msg}")
                    })?;
                    if ctx_id != 0 {
                        push_drv_from_context(vm, ctx_id, false, &mut input_drvs_to_realize);
                    }
                    if is_hook {
                        let trimmed = val_str.trim();
                        if !trimmed.is_empty() {
                            shell_hook = Some(trimmed.to_owned());
                        }
                    } else {
                        exported_vars.entry(kname).or_insert(val_str);
                    }
                }
                handled_via_drv_attrs = true;
            }
        }

        if !handled_via_drv_attrs {
            let (drv_path, _out_path, _) = extract_drv_fn(vm, val).map_err(|e| {
                if show_progress {
                    finish_status_line(&format!("jix-env: failed evaluating {label}"));
                }
                format!("failed to evaluate devShell derivation: {e}")
            })?;
            let parsed = load_drv(vm, &drv_path).map_err(|e| {
                if show_progress {
                    finish_status_line(&format!("jix-env: failed evaluating {label}"));
                }
                format!("failed to load devShell derivation '{drv_path}': {e}")
            })?;
            if let Some(json_str) = parsed.env.get("__json") {
                extract_structured_attrs_env(json_str, &mut exported_vars, &mut shell_hook);
            }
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

            // Collect every `/nix/store/<hash>-<name>` path referenced in `shellHook` or exported env vars
            // (handles ATerm / `__structuredAttrs` strings like `${pkgs.busybox}/bin/tr` and `${_UV_SITE}`
            // whose derivations are in `parsed.input_drvs` rather than `buildInputs`).
            let mut referenced_store_paths = BTreeSet::new();
            if let Some(ref hook) = shell_hook {
                extract_store_paths_from_text(hook, &mut referenced_store_paths);
            }
            for v in exported_vars.values() {
                extract_store_paths_from_text(v, &mut referenced_store_paths);
            }

            if !has_path_inputs || !referenced_store_paths.is_empty() {
                for (dep_drv, req_outputs) in &parsed.input_drvs {
                    let Ok(dep_parsed) = load_drv(vm, dep_drv) else {
                        continue;
                    };
                    let outs: Vec<&str> = if req_outputs.is_empty() {
                        vec!["out"]
                    } else {
                        req_outputs.iter().map(String::as_str).collect()
                    };
                    for out_name in outs {
                        let Some((op, _, _)) = dep_parsed.outputs.get(out_name) else {
                            continue;
                        };
                        if !has_path_inputs {
                            input_drvs_to_realize.push(DevInputDrv {
                                drv_path: dep_drv.clone(),
                                output_name: out_name.to_owned(),
                                out_path: op.clone(),
                                add_to_path: true,
                            });
                        } else if referenced_store_paths.contains(op) {
                            input_drvs_to_realize.push(DevInputDrv {
                                drv_path: dep_drv.clone(),
                                output_name: out_name.to_owned(),
                                out_path: op.clone(),
                                add_to_path: false,
                            });
                        }
                    }
                }
            }
        }
    }

    // Deduplicate by `(drv_path, output_name)` while preserving exact user-declared insertion order!
    let mut ordered_inputs: Vec<DevInputDrv> = Vec::with_capacity(input_drvs_to_realize.len());
    let mut dedup_idx: HashMap<(String, String), usize> = HashMap::new();
    for item in input_drvs_to_realize {
        let key = (item.drv_path.clone(), item.output_name.clone());
        if let Some(&idx) = dedup_idx.get(&key) {
            let slot = &mut ordered_inputs[idx];
            if slot.out_path.is_empty() && !item.out_path.is_empty() {
                slot.out_path = item.out_path;
            }
            slot.add_to_path |= item.add_to_path;
        } else {
            dedup_idx.insert(key, ordered_inputs.len());
            ordered_inputs.push(item);
        }
    }

    // Pre-check all input derivations in ONE batched `wopQueryValidPaths` RPC on `nix-daemon`
    // (collapsing N sequential round-trips into a single RPC!).
    let mut resolved_outputs: Vec<Option<String>> = vec![None; ordered_inputs.len()];
    let mut missing_indices: Vec<usize> = Vec::new();
    let mut daemon_check = NixDaemonClient::connect_configured(store_override, &vm.config).ok();
    let valid_set = if let Some(ref mut c) = daemon_check {
        let candidates: Vec<String> = ordered_inputs
            .iter()
            .filter(|it| !it.out_path.is_empty())
            .map(|it| it.out_path.clone())
            .collect();
        c.query_valid_paths(&candidates).ok()
    } else {
        None
    };
    for (idx, item) in ordered_inputs.iter().enumerate() {
        let already_valid = if !item.out_path.is_empty() {
            if let Some(ref vset) = valid_set {
                vset.contains(&item.out_path)
            } else {
                Path::new(&item.out_path).exists()
            }
        } else {
            false
        };

        if already_valid {
            resolved_outputs[idx] = Some(item.out_path.clone());
        } else {
            missing_indices.push(idx);
        }
    }

    if !missing_indices.is_empty() {
        // Drop check client before building so we don't hold two connections unnecessarily.
        daemon_check = None;
        let total = missing_indices.len();
        if show_progress {
            if total == 1 {
                finish_status_line(&format!(
                    "jix-env: realizing {}...",
                    short_drv_name(&ordered_inputs[missing_indices[0]].drv_path)
                ));
            } else {
                finish_status_line(&format!(
                    "jix-env: realizing {total} missing devShell inputs in parallel..."
                ));
            }
        }
        let batch_targets: Vec<(String, String, String)> = missing_indices
            .iter()
            .map(|&i| {
                let it = &ordered_inputs[i];
                (
                    it.drv_path.clone(),
                    it.output_name.clone(),
                    it.out_path.clone(),
                )
            })
            .collect();
        let outcomes =
            build_derivations_with_store(vm, &batch_targets, store_override, show_progress)
                .map_err(|e| format!("failed to realize {total} devShell input(s): {e}"))?;
        if outcomes.len() != missing_indices.len() {
            return Err(format!(
                "devShell batch realization returned {} outcomes for {} inputs",
                outcomes.len(),
                missing_indices.len()
            ));
        }
        for (&orig_idx, outcome) in missing_indices.iter().zip(outcomes) {
            resolved_outputs[orig_idx] = Some(outcome.output_path);
        }
    }

    // Assemble realized store paths in exact user-declared order for PATH/search-path precedence,
    // while keeping `realized_store_paths` (BTreeSet) for GC roots & VFS deps.
    let mut ordered_path_stores: Vec<String> = Vec::new();
    let mut visited_store: HashSet<String> = HashSet::new();
    for (item, maybe_op) in ordered_inputs.iter().zip(resolved_outputs) {
        let Some(op) = maybe_op else {
            continue;
        };
        if op.is_empty() {
            continue;
        }
        realized_store_paths.insert(op.clone());
        if item.add_to_path && visited_store.insert(op.clone()) {
            ordered_path_stores.push(op);
        }
    }

    // Ordered BFS over transitive `nix-support/propagated-build-inputs` & `propagated-native-build-inputs`
    // for PATH/build-input packages: preserves user-declared order, populates standard stdenv search
    // paths (`PATH`, `PKG_CONFIG_PATH`, `PYTHONPATH`, `NIX_CFLAGS_COMPILE`, `NIX_LDFLAGS`,
    // `CMAKE_PREFIX_PATH`, `XDG_DATA_DIRS`, `ACLOCAL_PATH`, `MANPATH`, `GI_TYPELIB_PATH`),
    // detects `stdenv.cc` / `JAVA_HOME` / macOS `SDKROOT`, and extracts safe `setup-hook` exports.
    let mut queue: std::collections::VecDeque<String> = ordered_path_stores.into_iter().collect();
    let mut search = DevSearchPaths::default();

    while let Some(sp) = queue.pop_front() {
        let root = PathBuf::from(&sp);
        let b = root.join("bin");
        if b.exists() && !search.bin_dirs.contains(&b) {
            search.bin_dirs.push(b);
        }
        for pc in &[root.join("lib/pkgconfig"), root.join("share/pkgconfig")] {
            if pc.exists() && !search.pkg_config_dirs.contains(pc) {
                search.pkg_config_dirs.push(pc.clone());
            }
        }
        let inc = root.join("include");
        if inc.exists() {
            if !search.include_dirs.contains(&inc) {
                search.include_dirs.push(inc);
            }
            if !search.nixpkgs_cmake_prefix_dirs.contains(&root) {
                search.nixpkgs_cmake_prefix_dirs.push(root.clone());
            }
        }
        let frameworks = root.join("Library/Frameworks");
        if frameworks.exists() {
            if !search.framework_dirs.contains(&frameworks) {
                search.framework_dirs.push(frameworks);
            }
            if !search.nixpkgs_cmake_prefix_dirs.contains(&root) {
                search.nixpkgs_cmake_prefix_dirs.push(root.clone());
            }
        }
        let lib64 = root.join("lib64");
        if std::fs::symlink_metadata(&lib64).is_ok_and(|m| m.is_dir()) {
            if !search.lib_dirs.contains(&lib64) {
                search.lib_dirs.push(lib64.clone());
            }
            if lib64.join("cmake").exists() && !search.cmake_prefix_dirs.contains(&root) {
                search.cmake_prefix_dirs.push(root.clone());
            }
            if !search.nixpkgs_cmake_prefix_dirs.contains(&root) {
                search.nixpkgs_cmake_prefix_dirs.push(root.clone());
            }
        }
        let lib = root.join("lib");
        if lib.exists() {
            if dir_has_library_files(&lib) {
                if !search.lib_dirs.contains(&lib) {
                    search.lib_dirs.push(lib.clone());
                }
                if !search.nixpkgs_cmake_prefix_dirs.contains(&root) {
                    search.nixpkgs_cmake_prefix_dirs.push(root.clone());
                }
            }
            if lib.join("cmake").exists() {
                if !search.cmake_prefix_dirs.contains(&root) {
                    search.cmake_prefix_dirs.push(root.clone());
                }
                if !search.nixpkgs_cmake_prefix_dirs.contains(&root) {
                    search.nixpkgs_cmake_prefix_dirs.push(root.clone());
                }
            }
            let gi = lib.join("girepository-1.0");
            if gi.exists() && !search.gi_typelib_dirs.contains(&gi) {
                search.gi_typelib_dirs.push(gi);
            }
            // Detect Python `lib/python3.*/site-packages`
            if let Ok(rd) = std::fs::read_dir(&lib) {
                for ent in rd.flatten() {
                    let fname = ent.file_name().to_string_lossy().into_owned();
                    if fname.starts_with("python") {
                        let sp_dir = ent.path().join("site-packages");
                        if sp_dir.exists() && !search.python_dirs.contains(&sp_dir) {
                            search.python_dirs.push(sp_dir);
                        }
                    }
                }
            }
        }
        let share = root.join("share");
        if share.exists() {
            if share.join("cmake").exists() {
                if !search.cmake_prefix_dirs.contains(&root) {
                    search.cmake_prefix_dirs.push(root.clone());
                }
                if !search.nixpkgs_cmake_prefix_dirs.contains(&root) {
                    search.nixpkgs_cmake_prefix_dirs.push(root.clone());
                }
            }
            let aclocal = share.join("aclocal");
            if aclocal.exists() && !search.aclocal_dirs.contains(&aclocal) {
                search.aclocal_dirs.push(aclocal);
            }
            let man = share.join("man");
            if man.exists() && !search.man_dirs.contains(&man) {
                search.man_dirs.push(man);
            }
            if [
                "applications",
                "glib-2.0",
                "icons",
                "mime",
                "bash-completion",
                "zsh",
                "fish",
            ]
            .iter()
            .any(|sub| share.join(sub).exists())
                && !search.xdg_data_dirs.contains(&share)
            {
                search.xdg_data_dirs.push(share);
            }
        }

        // Detect cc-wrapper (`stdenv.cc`), binutils-wrapper, JDK (`JAVA_HOME`), macOS SDK (`SDKROOT`),
        // and safe `setup-hook` exports
        if root.join("nix-support/orig-cc").exists() {
            exported_vars
                .entry("NIX_CC".to_owned())
                .or_insert_with(|| sp.clone());
            exported_vars
                .entry("NIX_STORE".to_owned())
                .or_insert_with(|| "/nix/store".to_owned());
            for (cand_cc, cand_cxx) in [
                ("bin/clang", "bin/clang++"),
                ("bin/gcc", "bin/g++"),
                ("bin/cc", "bin/c++"),
            ] {
                let cc_bin = root.join(cand_cc);
                if cc_bin.exists() {
                    exported_vars
                        .entry("CC".to_owned())
                        .or_insert_with(|| cc_bin.to_string_lossy().into_owned());
                    let cxx_bin = root.join(cand_cxx);
                    if cxx_bin.exists() {
                        exported_vars
                            .entry("CXX".to_owned())
                            .or_insert_with(|| cxx_bin.to_string_lossy().into_owned());
                    }
                    break;
                }
            }
        }
        if root.join("nix-support/orig-bintools").exists() {
            exported_vars
                .entry("NIX_BINTOOLS".to_owned())
                .or_insert_with(|| sp.clone());
            exported_vars
                .entry("NIX_STORE".to_owned())
                .or_insert_with(|| "/nix/store".to_owned());
        }
        if root.join("lib/openjdk").exists() {
            exported_vars
                .entry("JAVA_HOME".to_owned())
                .or_insert_with(|| root.join("lib/openjdk").to_string_lossy().into_owned());
        } else if root.join("bin/javac").exists() {
            exported_vars
                .entry("JAVA_HOME".to_owned())
                .or_insert_with(|| sp.clone());
        }
        let mac_sdk = root.join("Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk");
        if mac_sdk.exists() {
            exported_vars
                .entry("SDKROOT".to_owned())
                .or_insert_with(|| mac_sdk.to_string_lossy().into_owned());
            exported_vars
                .entry("DEVELOPER_DIR".to_owned())
                .or_insert_with(|| sp.clone());
        }
        if let Ok(hook_txt) = std::fs::read_to_string(root.join("nix-support/setup-hook")) {
            extract_safe_setup_hook_exports(&hook_txt, &mut exported_vars);
        }

        // Propagated inputs files in `nix-support/`
        for prop_file in &[
            "nix-support/propagated-build-inputs",
            "nix-support/propagated-native-build-inputs",
            "nix-support/propagated-host-host-deps",
            "nix-support/propagated-target-target-deps",
            "nix-support/propagated-user-env-packages",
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

    // Collect mutable local file dependencies BEFORE recording store paths so `direnv`
    // automatically reloads whenever any imported local `.nix` / `.json` / `.toml` changes!
    let watched_files = collect_watched_local_files(vm);

    // Pin indirect GC roots (just like `nix-direnv`) so `nix-collect-garbage` never deletes cached devShell inputs!
    // Uses advisory `flock`, atomic temp-symlink + `rename`, and registers indirect roots BEFORE
    // pruning stale symlinks (verified by `tla/DevEnvGcRoots.tla`).
    if !realized_store_paths.is_empty() {
        let gc_target = if packages.is_empty() {
            resolved_target.to_owned()
        } else {
            format!("pkgs:{}", packages.join(","))
        };
        let gc_dir = gc_roots_dir_for(cwd, &gc_target, cache_path);
        let mut client = daemon_check
            .take()
            .or_else(|| NixDaemonClient::connect_configured(store_override, &vm.config).ok());
        let _ = pin_gc_root_symlinks_with_client(&gc_dir, &realized_store_paths, client.as_mut());
    }

    // Record all realized store paths as VFS deps so GC invalidates the cached dev-env automatically!
    if let Some(ref mut vfs) = vm.vfs_trace {
        for sp in &realized_store_paths {
            vfs.record_immutable_store_file(Path::new(sp));
        }
    }

    let path_vars = search.to_prepend_map();
    let bash_script = render_bash_dev_env(
        &path_vars,
        &exported_vars,
        &watched_files,
        shell_hook.as_deref(),
    );

    if show_progress {
        finish_status_line(&format!(
            "jix-env: ready in {} ({} store path{}, GC-rooted)",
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
        bin_dirs: search.bin_dirs,
        exported_vars,
        shell_hook,
        watched_files,
        path_vars,
        realized_store_paths: realized_store_paths.into_iter().collect(),
        from_cache: false,
    })
}

/// Resolve and evaluate a dev environment target (flake ref, `shell.nix`, `default.nix`, or `-p` packages),
/// realizing any missing input store paths in parallel via `nix-daemon`, pinning GC-safe indirect roots,
/// and returning an eval-able bash script plus structured `PATH` / env vars.
#[allow(clippy::too_many_arguments)]
pub fn compute_dev_env(
    target: Option<&str>,
    packages: &[String],
    use_cache: bool,
    use_daemon: bool,
    cfg: &JixConfig,
    cache_path: &Path,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    includes: &[String],
    nix_args: &[(String, String)],
    nix_argstrs: &[(String, String)],
    impure: bool,
    extract_drv_fn: impl Fn(
        &mut Vm,
        jix_value::Value,
    ) -> Result<(String, String, Option<String>), String>,
    apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
) -> Result<DevEnvResult, String> {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let resolved_target = if packages.is_empty() {
        resolve_dev_target(target, &cwd)
    } else {
        String::new()
    };

    // 1. Lock-free L2 cache fast path (~1-2 ms!)
    let cache_handle = if use_cache {
        let key = make_dev_env_cache_key(
            &resolved_target,
            packages,
            cli_options,
            cli_override_inputs,
            includes,
            nix_args,
            nix_argstrs,
            impure,
        );
        if let Ok(db) = EvalCache::open(cache_path) {
            if let Ok(Some(cached_json)) = db.lookup(&key)
                && let Ok(cached) = serde_json::from_str::<CachedDevEnv>(&cached_json)
            {
                return Ok(DevEnvResult {
                    bash_script: cached.bash_script,
                    bin_dirs: cached.bin_dirs.into_iter().map(PathBuf::from).collect(),
                    exported_vars: cached.exported_vars,
                    shell_hook: cached.shell_hook,
                    watched_files: cached.watched_files,
                    path_vars: cached.path_vars,
                    realized_store_paths: cached.realized_store_paths,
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
    let target_label = if packages.is_empty() {
        display_target_label(&resolved_target, &cwd)
    } else {
        format!("-p {}", packages.join(" "))
    };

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
                emit_status_inline(&format!("jix-env: evaluating {target_label} (via jixd)..."));
            }
            let req = crate::eval_daemon::DaemonRequest::DevEnv {
                cwd: cwd.to_string_lossy().into_owned(),
                resolved_target: resolved_target.clone(),
                packages: packages.to_vec(),
                use_cache,
                store_override: store_override.map(ToOwned::to_owned),
                include: includes.to_vec(),
                options: cli_options.to_vec(),
                override_inputs: cli_override_inputs.to_vec(),
                nix_args: nix_args.to_vec(),
                nix_argstrs: nix_argstrs.to_vec(),
                impure,
            };
            match crate::eval_daemon::unix::send_request(&sock, &req) {
                Ok(crate::eval_daemon::DaemonResponse::DevEnvResult {
                    ok: true,
                    result: Some(res),
                    ..
                }) => {
                    if show_progress {
                        finish_status_line(&format!(
                            "jix-env: ready in {} ({} bin dir{}, via jixd)",
                            format_duration_short(t_daemon.elapsed()),
                            res.bin_dirs.len(),
                            if res.bin_dirs.len() == 1 { "" } else { "s" }
                        ));
                    }
                    return Ok(res);
                }
                Ok(crate::eval_daemon::DaemonResponse::DevEnvResult {
                    ok: false, stderr, ..
                }) if !stderr.trim().is_empty() => {
                    if show_progress {
                        finish_status_line(&format!("jix-env: failed evaluating {target_label}"));
                    }
                    return Err(stderr);
                }
                _ => {}
            }
        }
    }

    // 3. Local VM fallback with VFS tracing (always on so `watch_file` catches transitive local imports!) + L1.5 cache
    let mut vm = Vm::new();
    apply_overrides_fn(&mut vm, store_override, cli_options, cli_override_inputs);
    vm.enable_vfs_tracing();
    let mut l15_standalone_db: Option<EvalCache> = None;
    if vm.config.enable_l15_cache {
        if let Some((ref db, _)) = cache_handle {
            vm.attach_l15_cache(db);
        } else if let Ok(db) = EvalCache::open(cache_path) {
            vm.attach_l15_cache(&db);
            l15_standalone_db = Some(db);
        }
    }
    apply_includes_fn(&mut vm, includes.to_vec());

    let result = compute_dev_env_in_vm(
        &mut vm,
        &cwd,
        &resolved_target,
        packages,
        nix_args,
        nix_argstrs,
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
    } else if let Some(db) = l15_standalone_db {
        vm.flush_l15_cache(&db);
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
        watched_files: result.watched_files.clone(),
        path_vars: result.path_vars.clone(),
        realized_store_paths: result.realized_store_paths.clone(),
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

const GC_ROOTS_LOCK_FILE: &str = ".jix-gcroots.lock";

/// Atomically pin symlinks for every realized `/nix/store/...` path into `gc_dir`, register
/// indirect GC roots with `nix-daemon`, and ONLY THEN prune stale symlinks from previous
/// generations — serialized under a per-directory `flock` (`tla/DevEnvGcRoots.tla`).
pub(crate) fn pin_gc_root_symlinks_with_client(
    gc_dir: &Path,
    store_paths: &BTreeSet<String>,
    mut client: Option<&mut NixDaemonClient>,
) -> Vec<PathBuf> {
    if std::fs::create_dir_all(gc_dir).is_err() {
        return Vec::new();
    }

    // Acquire advisory exclusive flock so concurrent `direnv` / `jix develop` shells cannot
    // race on symlink replacement or prune each other's freshly created roots.
    let lock_path = gc_dir.join(GC_ROOTS_LOCK_FILE);
    #[cfg(unix)]
    let _flock = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .ok()
        .and_then(|f| nix::fcntl::Flock::lock(f, nix::fcntl::FlockArg::LockExclusive).ok());

    let mut desired: BTreeMap<String, PathBuf> = BTreeMap::new();
    for sp in store_paths {
        let Some(base) = Path::new(sp).file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        desired.insert(base.to_owned(), PathBuf::from(sp));
    }

    // 1. Atomically create/replace desired symlinks FIRST (temp-symlink + `rename`: never
    //    leaves a missing-symlink gap and never hits `EEXIST`).
    let mut created = Vec::with_capacity(desired.len());
    let mut newly_created = Vec::new();
    #[cfg(unix)]
    for (idx, (fname, target)) in desired.iter().enumerate() {
        let link = gc_dir.join(fname);
        if let Ok(existing) = std::fs::read_link(&link)
            && existing == *target
        {
            created.push(link);
            continue;
        }
        let tmp = gc_dir.join(format!(".jix-tmp-{}-{idx}", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        if std::os::unix::fs::symlink(target, &tmp).is_ok() {
            if std::fs::rename(&tmp, &link).is_ok() {
                newly_created.push(link.clone());
                created.push(link);
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }

    // 2. Register indirect GC roots for newly created/updated symlinks BEFORE pruning stale
    //    symlinks so GC can never observe a zero-root gap during a devShell transition (`NoZeroRootGap`).
    if let Some(ref mut c) = client {
        for link in &newly_created {
            let _ = c.add_indirect_root(&link.to_string_lossy());
        }
    }

    // 3. Prune stale symlinks no longer in this devShell (preserving the lockfile).
    if let Ok(entries) = std::fs::read_dir(gc_dir) {
        for ent in entries.flatten() {
            let fname = ent.file_name().to_string_lossy().into_owned();
            if fname == GC_ROOTS_LOCK_FILE || fname.starts_with(".jix-tmp-") {
                continue;
            }
            if !desired.contains_key(&fname) {
                let _ = std::fs::remove_file(ent.path());
            }
        }
    }

    created
}

/// Write symlinks for every realized `/nix/store/...` path into `gc_dir` and prune stale symlinks
/// from previous generations so old devShells become eligible for garbage collection.
#[cfg(test)]
pub(crate) fn write_gc_root_symlinks(
    gc_dir: &Path,
    store_paths: &BTreeSet<String>,
) -> Vec<PathBuf> {
    pin_gc_root_symlinks_with_client(gc_dir, store_paths, None)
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
            Err(e) => {
                let msg = e.to_string();
                let is_missing_output = msg.contains("flake does not provide attribute")
                    || msg.starts_with("attribute 'devShells' missing")
                    || msg.starts_with("attribute 'devShell' missing")
                    || msg.starts_with("attribute 'packages' missing")
                    || msg.starts_with("attribute 'legacyPackages' missing")
                    || msg.starts_with("attribute 'default' missing");
                if !is_missing_output {
                    return Err(crate::diagnostics::format_eval_error(vm, &e, false));
                }
                last_err = crate::diagnostics::format_eval_error(vm, &e, false);
            }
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
    path_vars: &BTreeMap<String, String>,
    exported_vars: &BTreeMap<String, String>,
    watched_files: &[String],
    shell_hook: Option<&str>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Generated by jix print-dev-env");
    if !watched_files.is_empty() {
        let _ = writeln!(out, "if declare -F watch_file >/dev/null 2>&1; then");
        for chunk in watched_files.chunks(64) {
            let quoted: Vec<String> = chunk.iter().map(|f| sh_quote(f)).collect();
            let _ = writeln!(out, "  watch_file {}", quoted.join(" "));
        }
        let _ = writeln!(out, "fi");
    }
    // Emit `PATH` first, then other colon- or space-delimited search paths in deterministic order.
    if let Some(p) = path_vars.get("PATH") {
        let _ = writeln!(out, "export PATH={}:\"$PATH\"", sh_quote(p));
    }
    const COLON_VARS: &[&str] = &[
        "PKG_CONFIG_PATH",
        "PYTHONPATH",
        "CMAKE_PREFIX_PATH",
        "NIXPKGS_CMAKE_PREFIX_PATH",
        "CMAKE_INCLUDE_PATH",
        "CMAKE_LIBRARY_PATH",
        "CMAKE_FRAMEWORK_PATH",
        "XDG_DATA_DIRS",
        "ACLOCAL_PATH",
        "MANPATH",
        "GI_TYPELIB_PATH",
    ];
    for &var in COLON_VARS {
        if let Some(v) = path_vars.get(var) {
            let _ = writeln!(out, "export {var}={}${{{var}:+:${var}}}", sh_quote(v));
        }
    }
    const SPACE_VARS: &[&str] = &["NIX_CFLAGS_COMPILE", "NIX_LDFLAGS"];
    for &var in SPACE_VARS {
        if let Some(v) = path_vars.get(var) {
            let _ = writeln!(out, "export {var}={}${{{var}:+ ${var}}}", sh_quote(v));
        }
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
    #[serde(default)]
    watched_files: Vec<String>,
    #[serde(default)]
    path_vars: BTreeMap<String, String>,
    #[serde(default)]
    realized_store_paths: Vec<String>,
}

/// Sanitize a devShell label/directory name into a Nix-store-safe suffix (e.g. `jix-dev-env-ops`).
pub(crate) fn sanitize_manifest_name(label: &str) -> String {
    let base = label
        .rsplit('/')
        .next()
        .unwrap_or(label)
        .trim_end_matches(".nix")
        .trim_matches('#');
    let mut clean: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = clean.trim_matches(|c: char| c == '-' || c == '.');
    if trimmed.is_empty() {
        "jix-dev-env".to_owned()
    } else {
        clean = trimmed.chars().take(48).collect();
        format!("jix-dev-env-{clean}")
    }
}

/// Register a single lightweight `/nix/store/<hash>-jix-dev-env-<name>` closure manifest via
/// `wopAddTextToStore` whose Nix store `references` point to every realized devShell path.
///
/// Works identically for `default.nix` (`buildEnv`), `shell.nix` (`mkShell`), and flakes
/// (`devShells.<sys>.default`) with zero build time and zero symlink collisions, so `./result`
/// can be passed straight to `nixcache`, `jix push`, `nix copy`, `cachix`, or `attic`.
pub fn register_dev_env_manifest(
    label: &str,
    store_paths: &[String],
    store_override: Option<&str>,
    cfg: &JixConfig,
) -> Result<String, String> {
    let mut unique: BTreeSet<String> = BTreeSet::new();
    for p in store_paths {
        if p.starts_with("/nix/store/") && !p.is_empty() {
            unique.insert(p.clone());
        }
    }
    if unique.is_empty() {
        return Err("devShell resolved to zero /nix/store paths".to_owned());
    }
    let refs: Vec<String> = unique.into_iter().collect();
    let mut body = format!("# jix dev-env closure manifest ({} paths)\n", refs.len());
    for r in &refs {
        let _ = writeln!(body, "{r}");
    }
    let suffix = sanitize_manifest_name(label);
    let mut client = NixDaemonClient::connect_configured(store_override, cfg)?;
    client.add_text_to_store(&suffix, &body, &refs)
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
#   use jix .#dev --impure      # explicit flake devShell with flags
#   use jix -p jq curl          # ad-hoc nixpkgs packages (drop-in for `use nix -p ...`)
#   use jix default.nix
#
# To make existing `.envrc` files with `use nix` / `use flake` automatically try jix first
# (and fall back to upstream `use_nix` / `use_flake` if jix ever fails):
#   export JIX_OVERRIDE_DIRENV=1

use_jix() {
  for f in flake.nix flake.lock shell.nix default.nix; do
    if [[ -f "$f" ]]; then
      watch_file "$f"
    fi
  done
  local env_script
  env_script="$(jix print-dev-env --cache "$@")" || return 1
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
    if [[ $# -gt 0 && "$1" != -* ]]; then
      use_jix "$@" && return 0
    else
      use_jix ".#" "$@" && return 0
    fi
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

    #[test]
    fn extract_store_paths_and_structured_attrs_env_handles_buildenv_override_attrs() {
        let json = r#"{
            "NIXUP": "0.0.8",
            "_UV_SITE": "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-uv-venv/lib/python3.13/site-packages",
            "CUSTOM_NUM": 42,
            "CUSTOM_FLAG": true,
            "checkCollisionContents": true,
            "allowSubstitutes": false,
            "pkgs": [{"paths": ["/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-jq-1.8"]}],
            "outputs": ["out"],
            "shellHook": "export PATH=$(echo $PATH | /nix/store/cccccccccccccccccccccccccccccccc-busybox-1.37.0/bin/tr ':' '\\n')\nln -sf /nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-uv-venv/lib/python3.13/site-packages .direnv/site"
        }"#;

        let mut exported = BTreeMap::new();
        let mut hook = None;
        extract_structured_attrs_env(json, &mut exported, &mut hook);

        assert_eq!(exported.get("NIXUP").map(String::as_str), Some("0.0.8"));
        assert_eq!(
            exported.get("_UV_SITE").map(String::as_str),
            Some(
                "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-uv-venv/lib/python3.13/site-packages"
            )
        );
        assert_eq!(exported.get("CUSTOM_NUM").map(String::as_str), Some("42"));
        assert_eq!(exported.get("CUSTOM_FLAG").map(String::as_str), Some("1"));
        assert!(!exported.contains_key("checkCollisionContents"));
        assert!(!exported.contains_key("allowSubstitutes"));
        assert!(!exported.contains_key("pkgs"));
        assert!(!exported.contains_key("outputs"));
        assert!(hook.as_deref().unwrap().contains("busybox-1.37.0/bin/tr"));

        let mut refs = BTreeSet::new();
        extract_store_paths_from_text(hook.as_deref().unwrap(), &mut refs);
        for v in exported.values() {
            extract_store_paths_from_text(v, &mut refs);
        }
        assert!(refs.contains("/nix/store/cccccccccccccccccccccccccccccccc-busybox-1.37.0"));
        assert!(refs.contains("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-uv-venv"));
    }

    #[test]
    fn collect_drvs_flattens_nested_lists_unwraps_buildenv_path_and_preserves_output_name() {
        let mut vm = Vm::new();
        let expr = r#"
            let
              d1 = builtins.derivation { name = "pkg-a"; builder = "/bin/sh"; system = "x86_64-linux"; };
              d2 = builtins.derivation { name = "pkg-b"; builder = "/bin/sh"; system = "x86_64-linux"; outputs = [ "out" "bin" ]; };
            in [ [ d1 ] { name = "wrapped"; path = d2.bin; priority = 5; } ]
        "#;
        let val = vm.eval_str(expr).unwrap();
        let mut out = Vec::new();
        collect_drvs_from_value(
            &mut vm,
            val,
            true,
            &mut out,
            &|vm, v| crate::extract_drv_paths(vm, v),
            0,
        )
        .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].output_name, "out");
        assert!(out[0].drv_path.ends_with("-pkg-a.drv"));
        assert_eq!(out[1].output_name, "bin");
        assert!(out[1].drv_path.ends_with("-pkg-b.drv"));
        assert!(out[0].add_to_path && out[1].add_to_path);
    }

    #[test]
    fn collect_drvs_discovers_sibling_bin_output_for_multi_output_packages() {
        let mut vm = Vm::new();
        let expr = r#"
            let
              d = builtins.derivation { name = "curl-test"; builder = "/bin/sh"; system = "x86_64-linux"; outputs = [ "out" "bin" "man" ]; };
            in [ d ]
        "#;
        let val = vm.eval_str(expr).unwrap();
        let mut out = Vec::new();
        collect_drvs_from_value(
            &mut vm,
            val,
            true,
            &mut out,
            &|vm, v| crate::extract_drv_paths(vm, v),
            0,
        )
        .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].output_name, "out");
        assert_eq!(out[1].output_name, "bin");
    }

    #[test]
    fn collect_drvs_propagates_eval_errors_and_unwraps_chosen_outputs() {
        let mut vm = Vm::new();
        let chosen = vm
            .eval_str(
                r#"
                let d = builtins.derivation { name = "pog-script"; builder = "/bin/sh"; system = "x86_64-linux"; };
                in [ { paths = [ d ]; priority = 5; } ]
            "#,
            )
            .unwrap();
        let mut out = Vec::new();
        collect_drvs_from_value(
            &mut vm,
            chosen,
            true,
            &mut out,
            &|vm, v| crate::extract_drv_paths(vm, v),
            0,
        )
        .unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].drv_path.ends_with("-pog-script.drv"));

        let broken = vm.eval_str(r#"[ (throw "missing-ops-pkg") ]"#).unwrap();
        let err = collect_drvs_from_value(
            &mut vm,
            broken,
            true,
            &mut out,
            &|vm, v| crate::extract_drv_paths(vm, v),
            0,
        )
        .unwrap_err();
        assert!(
            err.contains("missing-ops-pkg"),
            "expected eval error to propagate instead of returning empty, got: {err}"
        );
    }

    #[test]
    fn compute_dev_env_surfaces_eval_errors_instead_of_empty_shell() {
        let dir = std::env::temp_dir().join(format!("jix-devenv-err-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let nix_file = dir.join("default.nix");
        std::fs::write(
            &nix_file,
            r#"{
              buildInputs = throw "boom-in-buildInputs";
              shellHook = "echo should-not-run";
            }"#,
        )
        .unwrap();

        let mut vm = Vm::new();
        let err = compute_dev_env_in_vm(
            &mut vm,
            &dir,
            &nix_file.to_string_lossy(),
            &[],
            &[],
            &[],
            &dir.join("cache.redb"),
            None,
            false,
            crate::extract_drv_paths,
        )
        .unwrap_err();
        assert!(
            err.contains("boom-in-buildInputs"),
            "expected buildInputs error to surface, got: {err}"
        );

        let drv_err_file = dir.join("drv_err.nix");
        std::fs::write(
            &drv_err_file,
            r#"{
              drvPath = throw "boom-in-drvPath";
              outPath = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-fake";
              shellHook = "echo should-not-run";
            }"#,
        )
        .unwrap();
        let mut vm2 = Vm::new();
        let err2 = compute_dev_env_in_vm(
            &mut vm2,
            &dir,
            &drv_err_file.to_string_lossy(),
            &[],
            &[],
            &[],
            &dir.join("cache.redb"),
            None,
            false,
            crate::extract_drv_paths,
        )
        .unwrap_err();
        assert!(
            err2.contains("boom-in-drvPath"),
            "expected drvPath error to surface, got: {err2}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_key_distinguishes_overrides_packages_and_impure() {
        let k_base = make_dev_env_cache_key("/p/default.nix", &[], &[], &[], &[], &[], &[], false);
        let k_impure = make_dev_env_cache_key("/p/default.nix", &[], &[], &[], &[], &[], &[], true);
        let k_ov = make_dev_env_cache_key(
            "/p/default.nix",
            &[],
            &[],
            &[("nixpkgs".to_owned(), "github:NixOS/nixpkgs".to_owned())],
            &[],
            &[],
            &[],
            false,
        );
        let k_pkgs = make_dev_env_cache_key(
            "",
            &["jq".to_owned(), "curl".to_owned()],
            &[],
            &[],
            &[],
            &[],
            &[],
            false,
        );
        assert_ne!(k_base, k_impure);
        assert_ne!(k_base, k_ov);
        assert_ne!(k_base, k_pkgs);
    }

    #[test]
    fn packages_shell_expr_validates_and_renders() {
        let expr =
            build_packages_shell_expr(&["jq".to_owned(), "python3Packages.httpx".to_owned()])
                .unwrap();
        assert!(expr.contains("with pkgs; [ jq python3Packages.httpx ]"));
        assert!(build_packages_shell_expr(&["jq; rm -rf /".to_owned()]).is_err());
    }

    #[test]
    fn safe_setup_hook_exports_and_nix_json_and_watch_file_rendering() {
        let mut exported = BTreeMap::new();
        extract_safe_setup_hook_exports(
            "addEnvHooks \"$hostOffset\" foo\nexport JAVA_HOME=\"/nix/store/aaaa-jdk/lib/openjdk\"\nexport SDKROOT='/nix/store/bbbb-sdk'\nexport LIBCLANG_PATH=$(bad)\nexport RANDOM_VAR=ignored\n",
            &mut exported,
        );
        assert_eq!(
            exported.get("JAVA_HOME").map(String::as_str),
            Some("/nix/store/aaaa-jdk/lib/openjdk")
        );
        assert_eq!(
            exported.get("SDKROOT").map(String::as_str),
            Some("/nix/store/bbbb-sdk")
        );
        assert!(!exported.contains_key("LIBCLANG_PATH"));
        assert!(!exported.contains_key("RANDOM_VAR"));

        let mut path_vars = BTreeMap::new();
        path_vars.insert(
            "PATH".to_owned(),
            "/nix/store/zzz-first/bin:/nix/store/aaa-second/bin".to_owned(),
        );
        path_vars.insert(
            "CMAKE_PREFIX_PATH".to_owned(),
            "/nix/store/ccc-cmake-pkg".to_owned(),
        );
        let watched = vec![
            "/repo/default.nix".to_owned(),
            "/repo/pins/jpetrucciani.json".to_owned(),
        ];
        let bash = render_bash_dev_env(&path_vars, &exported, &watched, Some("echo hi"));
        assert!(bash.contains("watch_file '/repo/default.nix' '/repo/pins/jpetrucciani.json'"));
        assert!(bash.contains(
            "export PATH='/nix/store/zzz-first/bin:/nix/store/aaa-second/bin':\"$PATH\""
        ));
        assert!(bash.contains("export CMAKE_PREFIX_PATH='/nix/store/ccc-cmake-pkg'${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"));
        assert!(bash.contains("export JAVA_HOME='/nix/store/aaaa-jdk/lib/openjdk'"));

        let res = DevEnvResult {
            bash_script: bash,
            bin_dirs: vec![PathBuf::from("/nix/store/zzz-first/bin")],
            exported_vars: exported,
            shell_hook: Some("echo hi".to_owned()),
            watched_files: watched,
            path_vars,
            realized_store_paths: vec!["/nix/store/zzz-first".to_owned()],
            from_cache: false,
        };
        let json: serde_json::Value = serde_json::from_str(&res.render_nix_json()).unwrap();
        assert_eq!(json["variables"]["JAVA_HOME"]["type"], "exported");
        assert_eq!(
            json["variables"]["JAVA_HOME"]["value"],
            "/nix/store/aaaa-jdk/lib/openjdk"
        );
        assert_eq!(json["variables"]["shellHook"]["type"], "var");
        assert_eq!(json["variables"]["shellHook"]["value"], "echo hi");
        assert!(json["bashFunctions"].is_object());

        assert_eq!(sanitize_manifest_name("ops"), "jix-dev-env-ops");
        assert_eq!(
            sanitize_manifest_name("/home/me/ops/default.nix"),
            "jix-dev-env-default"
        );
        assert_eq!(sanitize_manifest_name(".#ci"), "jix-dev-env-ci");
        assert_eq!(sanitize_manifest_name(".#"), "jix-dev-env");
    }

    #[test]
    fn wrapper_role_exports_and_cmake_search_paths_are_rendered() {
        let mut exported = BTreeMap::new();
        let hook = r#"
function getTargetRoleWrapper() {
    case $targetOffset in
        -1)
            export NIX_CC_WRAPPER_TARGET_BUILD_x86_64_unknown_linux_gnu=1
            export NIX_BINTOOLS_WRAPPER_TARGET_BUILD_x86_64_unknown_linux_gnu=1
            ;;
        0)
            export NIX_CC_WRAPPER_TARGET_HOST_x86_64_unknown_linux_gnu=1
            export NIX_BINTOOLS_WRAPPER_TARGET_HOST_x86_64_unknown_linux_gnu=1
            export NIX_PKG_CONFIG_WRAPPER_TARGET_HOST_arm64_apple_darwin=1
            ;;
        1)
            export NIX_CC_WRAPPER_TARGET_TARGET_x86_64_unknown_linux_gnu=1
            ;;
    esac
}
"#;
        extract_safe_setup_hook_exports(hook, &mut exported);
        assert_eq!(
            exported
                .get("NIX_CC_WRAPPER_TARGET_HOST_x86_64_unknown_linux_gnu")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            exported
                .get("NIX_BINTOOLS_WRAPPER_TARGET_HOST_x86_64_unknown_linux_gnu")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            exported
                .get("NIX_PKG_CONFIG_WRAPPER_TARGET_HOST_arm64_apple_darwin")
                .map(String::as_str),
            Some("1")
        );
        assert!(!exported.contains_key("NIX_CC_WRAPPER_TARGET_BUILD_x86_64_unknown_linux_gnu"));
        assert!(!exported.contains_key("NIX_CC_WRAPPER_TARGET_TARGET_x86_64_unknown_linux_gnu"));

        let mut sp = DevSearchPaths::default();
        sp.include_dirs
            .push(PathBuf::from("/nix/store/aaa-openssl/include"));
        sp.lib_dirs
            .push(PathBuf::from("/nix/store/aaa-openssl/lib"));
        sp.framework_dirs
            .push(PathBuf::from("/nix/store/bbb-sdk/Library/Frameworks"));
        sp.nixpkgs_cmake_prefix_dirs
            .push(PathBuf::from("/nix/store/aaa-openssl"));
        sp.cmake_prefix_dirs
            .push(PathBuf::from("/nix/store/ccc-gtest"));

        let path_vars = sp.to_prepend_map();
        assert_eq!(
            path_vars.get("CMAKE_INCLUDE_PATH").map(String::as_str),
            Some("/nix/store/aaa-openssl/include")
        );
        assert_eq!(
            path_vars.get("CMAKE_LIBRARY_PATH").map(String::as_str),
            Some("/nix/store/aaa-openssl/lib")
        );
        assert_eq!(
            path_vars.get("CMAKE_FRAMEWORK_PATH").map(String::as_str),
            Some("/nix/store/bbb-sdk/Library/Frameworks")
        );
        assert_eq!(
            path_vars
                .get("NIXPKGS_CMAKE_PREFIX_PATH")
                .map(String::as_str),
            Some("/nix/store/aaa-openssl")
        );
        assert_eq!(
            path_vars.get("NIX_CFLAGS_COMPILE").map(String::as_str),
            Some(
                "-isystem /nix/store/aaa-openssl/include -iframework /nix/store/bbb-sdk/Library/Frameworks"
            )
        );
        assert_eq!(
            path_vars.get("NIX_LDFLAGS").map(String::as_str),
            Some("-L/nix/store/aaa-openssl/lib")
        );

        let bash = render_bash_dev_env(&path_vars, &exported, &[], None);
        assert!(bash.contains("export NIXPKGS_CMAKE_PREFIX_PATH='/nix/store/aaa-openssl'${NIXPKGS_CMAKE_PREFIX_PATH:+:$NIXPKGS_CMAKE_PREFIX_PATH}"));
        assert!(bash.contains("export CMAKE_INCLUDE_PATH='/nix/store/aaa-openssl/include'${CMAKE_INCLUDE_PATH:+:$CMAKE_INCLUDE_PATH}"));
        assert!(bash.contains("export CMAKE_LIBRARY_PATH='/nix/store/aaa-openssl/lib'${CMAKE_LIBRARY_PATH:+:$CMAKE_LIBRARY_PATH}"));
        assert!(bash.contains("export CMAKE_FRAMEWORK_PATH='/nix/store/bbb-sdk/Library/Frameworks'${CMAKE_FRAMEWORK_PATH:+:$CMAKE_FRAMEWORK_PATH}"));
        assert!(bash.contains("export NIX_CC_WRAPPER_TARGET_HOST_x86_64_unknown_linux_gnu='1'"));
        assert!(
            bash.contains("export NIX_BINTOOLS_WRAPPER_TARGET_HOST_x86_64_unknown_linux_gnu='1'")
        );
    }

    #[test]
    fn dir_has_library_files_filters_non_library_dirs() {
        let base = std::env::temp_dir().join(format!("jix-libdir-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let py_only = base.join("py_only/lib");
        std::fs::create_dir_all(py_only.join("python3.11")).unwrap();
        std::fs::create_dir_all(py_only.join("pkgconfig")).unwrap();
        std::fs::create_dir_all(py_only.join("cmake")).unwrap();
        assert!(!dir_has_library_files(&py_only));

        let with_lib = base.join("openssl/lib");
        std::fs::create_dir_all(&with_lib).unwrap();
        std::fs::write(with_lib.join("libcrypto.so.3"), b"").unwrap();
        assert!(dir_has_library_files(&with_lib));

        let _ = std::fs::remove_dir_all(&base);
    }
}
