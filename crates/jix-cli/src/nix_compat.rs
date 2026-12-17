//! Upstream `nix` CLI conformance commands (`fmt`, `path-info`, `hash`, `derivation`,
//! `copy`, `key`, `nar`, `config`, `registry`, plus extended `store` & `flake` subcommands).
//!
//! All primitives reuse `jix-vm` (`NixDaemonClient`, `write_nar_filtered`, `convert_hash`,
//! `load_drv`, `http`, `flake`) and `push::ed25519` directly in pure Rust (`#![forbid(unsafe_code)]`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Args, Subcommand, ValueEnum};
use jix_cache::EvalCache;
use jix_syntax::Span;
use jix_vm::{
    GcAction, JixConfig, NixDaemonClient, PathInfo, Vm, build_derivation_with_store,
    build_derivations_with_store, collect_drv_closure, convert_hash, detect_current_system,
    eval_flake, eval_installable, extract_archive_to_dir, inspect_flake_metadata, load_drv,
    md5_hex, normalize_fod_hash, parse_installable, resolve_flake_source, sha1_hex, sha256_hex,
    split_output_spec, to_nix_base32, write_nar_filtered,
};
use serde::{Deserialize, Serialize};

use crate::closure_diff::format_bytes_human;
use crate::diagnostics;
use crate::push::ed25519::{NixPublicKey, NixSigningKey, SigningKey, base64_encode};

// ===========================================================================
// 1. `jix fmt` / `jix formatter`
// ===========================================================================

#[derive(Args, Debug)]
pub struct FmtCliArgs {
    /// Flake reference providing `formatter.<system>` (defaults to `.`)
    #[arg(long, default_value = ".")]
    pub flake: String,

    /// Pass `--check` to the formatter (fail if any file needs reformatting)
    #[arg(long)]
    pub check: bool,

    /// Enable persistent L2 eval cache (`~3ms` warm formatter resolution)
    #[arg(long)]
    pub cache: bool,

    /// Explicit formatter binary override (skips flake `formatter.<system>` eval)
    #[arg(long, value_name = "BIN")]
    pub formatter: Option<String>,

    /// Files, directories, or flags forwarded to the formatter (defaults to `.`)
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub args: Vec<String>,
}

fn build_fmt_l2_key(
    cwd: &Path,
    attr_target: &str,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
) -> String {
    use std::fmt::Write as _;
    let canon_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    let mut raw = format!("fmt|cwd:{}|target:{attr_target}", canon_cwd.display());
    if !cli_options.is_empty() {
        let mut opts: Vec<(&str, &str)> = cli_options
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        opts.sort_unstable();
        raw.push_str("|opt=");
        for (k, v) in opts {
            let _ = write!(raw, "{k}={v};");
        }
    }
    if !cli_override_inputs.is_empty() {
        let mut ovs: Vec<(&str, &str)> = cli_override_inputs
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        ovs.sort_unstable();
        raw.push_str("|ov=");
        for (k, v) in ovs {
            let _ = write!(raw, "{k}={v};");
        }
    }
    EvalCache::make_key(&raw, false, false, false)
}

/// Resolve and run the flake's `formatter.<system>` (100% conformant with `nix fmt`),
/// falling back cleanly to `nixpkgs-fmt` / `nixfmt` / `alejandra` on `PATH` when no flake
/// formatter is declared.
pub fn run_fmt(
    args: FmtCliArgs,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    let mut forward_args = Vec::new();
    if args.check {
        forward_args.push("--check".to_owned());
    }
    if args.args.is_empty() {
        forward_args.push(".".to_owned());
    } else {
        forward_args.extend(args.args);
    }

    // Explicit `--formatter <bin>` override
    if let Some(ref bin) = args.formatter {
        return exec_formatter(Path::new(bin), &forward_args);
    }

    // Standard `nix fmt`: evaluate `<flake>#formatter.<system>` (with L1.5/L2 cache!)
    let flake_has_file = args.flake != "." || Path::new("flake.nix").is_file();

    if flake_has_file {
        let cfg = JixConfig::load();
        let sys = detect_current_system();
        let attr_target = format!("{}#formatter.{sys}", args.flake);
        let use_cache = args.cache || cfg.enable_cache;
        let db = if use_cache {
            EvalCache::open(&crate::cache_db_path(&cfg)).ok()
        } else {
            None
        };

        // Fast ~2ms L2 cache lookup for `<flake>#formatter.<system>` binary path!
        // Include canonical `cwd`, `--option`, and `--override-input` so two repos using `.`
        // never collide in the shared L2 cache.
        let l2_key = build_fmt_l2_key(
            &std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            &attr_target,
            cli_options,
            cli_override_inputs,
        );
        if let Some(ref d) = db
            && let Ok(Some(cached_exe)) = d.lookup(&l2_key)
        {
            let exe_path = PathBuf::from(cached_exe.trim());
            if exe_path.is_file() {
                return exec_formatter(&exe_path, &forward_args);
            }
        }

        let mut vm = Vm::new();
        crate::apply_cli_overrides_pairs(&mut vm, store_override, cli_options, cli_override_inputs);
        if let Some(ref d) = db {
            vm.attach_l15_cache(d);
            vm.enable_vfs_tracing();
        }

        if let Some(inst) = parse_installable(&attr_target) {
            match eval_installable(&mut vm, &inst, false) {
                Ok(val) => match crate::extract_drv_paths(&mut vm, val) {
                    Ok((drv_path, out_path, main_prog)) => {
                        if let Some(ref d) = db {
                            vm.flush_l15_cache(d);
                        }
                        let outcome = match build_derivation_with_store(
                            &vm,
                            &drv_path,
                            "out",
                            &out_path,
                            store_override,
                            true,
                        ) {
                            Ok(o) => o,
                            Err(msg) => {
                                eprintln!("error: {msg}");
                                std::mem::forget(vm);
                                return ExitCode::FAILURE;
                            }
                        };
                        let exe =
                            match resolve_package_exe(&outcome.output_path, main_prog.as_deref()) {
                                Ok(p) => p,
                                Err(msg) => {
                                    eprintln!("error: {msg}");
                                    std::mem::forget(vm);
                                    return ExitCode::FAILURE;
                                }
                            };
                        if let Some(ref d) = db
                            && let Some(vfs) = vm.vfs_trace.take()
                        {
                            let _ = d.commit(
                                &l2_key,
                                &vfs.into_entry(exe.to_string_lossy().into_owned()),
                            );
                        }
                        std::mem::forget(vm);
                        return exec_formatter(&exe, &forward_args);
                    }
                    Err(msg) => {
                        eprintln!("error: formatter.{sys}: {msg}");
                        std::mem::forget(vm);
                        return ExitCode::FAILURE;
                    }
                },
                Err(e) => {
                    // Only fall back when the flake simply doesn't define `formatter.<system>`.
                    let is_missing = matches!(
                        e,
                        jix_vm::EvalError::Runtime {
                            kind: jix_vm::RuntimeErrorKind::MissingAttribute,
                            ..
                        }
                    );
                    if !is_missing {
                        diagnostics::render_error_opts(&vm, &e, show_trace);
                        std::mem::forget(vm);
                        return ExitCode::FAILURE;
                    }
                    std::mem::forget(vm);
                }
            }
        }
    }

    // Fallback outside flakes or when `formatter.<system>` is not defined: prefer `nixpkgs-fmt`!
    for candidate in ["nixpkgs-fmt", "nixfmt", "alejandra"] {
        if find_in_path(candidate).is_some() {
            return exec_formatter(Path::new(candidate), &forward_args);
        }
    }

    eprintln!(
        "error: flake '{}' does not define `formatter.{}` and none of `nixpkgs-fmt`, `nixfmt`, or `alejandra` were found on PATH",
        args.flake,
        detect_current_system()
    );
    ExitCode::FAILURE
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let p = dir.join(bin);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn resolve_package_exe(out_path: &str, main_prog: Option<&str>) -> Result<PathBuf, String> {
    let bin_dir = PathBuf::from(out_path).join("bin");
    if let Some(prog) = main_prog {
        let cand = bin_dir.join(prog);
        if cand.exists() {
            return Ok(cand);
        }
    }
    if let Ok(mut rd) = std::fs::read_dir(&bin_dir) {
        let mut entries: Vec<PathBuf> = rd.by_ref().flatten().map(|e| e.path()).collect();
        entries.sort();
        if let Some(first) = entries.into_iter().next() {
            return Ok(first);
        }
    }
    Err(format!(
        "cannot find formatter executable in '{}'",
        bin_dir.display()
    ))
}

fn exec_formatter(exe: &Path, args: &[String]) -> ExitCode {
    match Command::new(exe).args(args).status() {
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!(
                "error: failed to execute formatter '{}': {e}",
                exe.display()
            );
            ExitCode::FAILURE
        }
    }
}

// ===========================================================================
// 2. `jix path-info`
// ===========================================================================

#[derive(Args, Debug)]
#[command(disable_help_flag = true)]
pub struct PathInfoCliArgs {
    /// Print help
    #[arg(long, action = clap::ArgAction::Help)]
    pub help: Option<bool>,

    /// Store paths, symlinks, `.drv` paths, or flake installables (defaults to `.#default` if none and not `--stdin`)
    pub targets: Vec<String>,

    /// Output machine-readable JSON
    #[arg(long)]
    pub json: bool,

    /// JSON output format version (`1` = array, `2` = `{ info, storeDir, version }` object)
    #[arg(long, default_value_t = 1)]
    pub json_format: u8,

    /// Include full runtime dependency closure of each target
    #[arg(short = 'r', long)]
    pub recursive: bool,

    /// Print the unpacked NAR size of each path
    #[arg(short = 's', long)]
    pub size: bool,

    /// Print the total closure size of each path
    #[arg(short = 'S', long)]
    pub closure_size: bool,

    /// Print human-readable sizes (e.g. `14.2 MiB`)
    #[arg(short = 'h', long)]
    pub human_readable: bool,

    /// Show signatures & trust status
    #[arg(long)]
    pub sigs: bool,

    /// Query the deriver `.drv` path instead of the store path
    #[arg(long)]
    pub derivation: bool,

    /// Read store paths / installables from stdin (one per line)
    #[arg(long)]
    pub stdin: bool,

    /// Add an entry to `NIX_PATH` search paths
    #[arg(short = 'I', long = "include", value_name = "PATH")]
    pub include: Vec<String>,
}

fn hex_sha256_to_sri(nar_hash: &str) -> String {
    if nar_hash.starts_with("sha256-") {
        return nar_hash.to_owned();
    }
    let raw_hex = nar_hash.strip_prefix("sha256:").unwrap_or(nar_hash);
    if raw_hex.len() == 64
        && raw_hex.bytes().all(|b| b.is_ascii_hexdigit())
        && let Ok(sri) = convert_hash(raw_hex, Some("sha256"), "sri")
    {
        return sri;
    }
    nar_hash.to_owned()
}

fn hex_sha256_to_nix_base32(nar_hash: &str) -> String {
    let raw_hex = nar_hash.strip_prefix("sha256:").unwrap_or(nar_hash);
    if raw_hex.len() == 64
        && raw_hex.bytes().all(|b| b.is_ascii_hexdigit())
        && let Ok(b32) = convert_hash(raw_hex, Some("sha256"), "nix32")
    {
        return format!("sha256:{b32}");
    }
    nar_hash.to_owned()
}

fn parse_ca_json(ca: &str) -> serde_json::Value {
    if ca.is_empty() {
        return serde_json::Value::Null;
    }
    if let Some(rest) = ca.strip_prefix("fixed:r:") {
        return serde_json::json!({ "method": "nar", "hash": hex_sha256_to_sri(rest) });
    }
    if let Some(rest) = ca.strip_prefix("fixed:") {
        return serde_json::json!({ "method": "flat", "hash": hex_sha256_to_sri(rest) });
    }
    if let Some(rest) = ca.strip_prefix("text:") {
        return serde_json::json!({ "method": "text", "hash": hex_sha256_to_sri(rest) });
    }
    serde_json::Value::String(ca.to_owned())
}

fn format_path_info_json_v1(infos: &[PathInfo]) -> serde_json::Value {
    let mut arr = Vec::with_capacity(infos.len());
    for info in infos {
        let mut obj = serde_json::Map::new();
        obj.insert("path".to_owned(), serde_json::json!(info.store_path));
        obj.insert(
            "narHash".to_owned(),
            serde_json::json!(hex_sha256_to_sri(&info.nar_hash)),
        );
        obj.insert("narSize".to_owned(), serde_json::json!(info.nar_size));
        obj.insert("references".to_owned(), serde_json::json!(info.references));
        if !info.deriver.is_empty() {
            obj.insert("deriver".to_owned(), serde_json::json!(info.deriver));
        }
        if info.registration_time > 0 {
            obj.insert(
                "registrationTime".to_owned(),
                serde_json::json!(info.registration_time),
            );
        }
        if !info.sigs.is_empty() {
            obj.insert("signatures".to_owned(), serde_json::json!(info.sigs));
        }
        if info.ultimate {
            obj.insert("ultimate".to_owned(), serde_json::json!(true));
        }
        if !info.ca.is_empty() {
            obj.insert("ca".to_owned(), serde_json::json!(info.ca));
        }
        obj.insert("valid".to_owned(), serde_json::json!(true));
        arr.push(serde_json::Value::Object(obj));
    }
    serde_json::Value::Array(arr)
}

fn format_path_info_json_v2(infos: &[PathInfo]) -> serde_json::Value {
    let mut info_map = serde_json::Map::new();
    for info in infos {
        let key = info
            .store_path
            .strip_prefix("/nix/store/")
            .unwrap_or(&info.store_path)
            .to_owned();
        let refs_rel: Vec<&str> = info
            .references
            .iter()
            .map(|r| r.strip_prefix("/nix/store/").unwrap_or(r.as_str()))
            .collect();
        let deriver_val = if info.deriver.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::json!(
                info.deriver
                    .strip_prefix("/nix/store/")
                    .unwrap_or(&info.deriver)
            )
        };
        info_map.insert(
            key,
            serde_json::json!({
                "ca": parse_ca_json(&info.ca),
                "deriver": deriver_val,
                "narHash": hex_sha256_to_sri(&info.nar_hash),
                "narSize": info.nar_size,
                "references": refs_rel,
                "registrationTime": info.registration_time,
                "signatures": info.sigs,
                "storeDir": "/nix/store",
                "ultimate": info.ultimate,
                "version": 2,
            }),
        );
    }
    serde_json::json!({
        "info": info_map,
        "storeDir": "/nix/store",
        "version": 2,
    })
}

pub fn resolve_store_targets(
    raw_targets: &[String],
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    include: Vec<String>,
    show_trace: bool,
) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut eval_targets = Vec::new();

    for t in raw_targets {
        let trimmed = t.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("/nix/store/") {
            out.push(trimmed.trim_end_matches('/').to_owned());
            continue;
        }
        let p = Path::new(trimmed);
        if p.symlink_metadata().is_ok()
            && let Ok(canon) = std::fs::canonicalize(p)
        {
            let s = canon.to_string_lossy();
            if s.starts_with("/nix/store/") {
                out.push(s.into_owned());
                continue;
            }
        }
        eval_targets.push(trimmed.to_owned());
    }

    if !eval_targets.is_empty() {
        let mut vm = Vm::new();
        crate::apply_cli_overrides_pairs(&mut vm, store_override, cli_options, cli_override_inputs);
        crate::apply_includes(&mut vm, include);
        for spec in &eval_targets {
            let (base, out_spec) = split_output_spec(spec);
            let val = match crate::eval_build_target(&mut vm, Some(base), None) {
                Ok(v) => v,
                Err(e) => {
                    diagnostics::render_error_opts(&vm, &e, show_trace);
                    std::mem::forget(vm);
                    return Err(format!("failed to evaluate '{spec}'"));
                }
            };
            let mut drvs = Vec::new();
            crate::collect_build_targets_with_outputs(&mut vm, val, &out_spec, &mut drvs, 0)?;
            for (_, _, out_path) in drvs {
                if !out_path.is_empty() {
                    out.push(out_path);
                }
            }
        }
        std::mem::forget(vm);
    }

    Ok(out)
}

pub fn run_path_info(
    args: PathInfoCliArgs,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    let mut raw_targets = args.targets;
    if args.stdin {
        let stdin = io::stdin();
        for line in stdin.lock().lines().map_while(Result::ok) {
            for tok in line.split_whitespace() {
                raw_targets.push(tok.to_owned());
            }
        }
    }
    if raw_targets.is_empty() {
        raw_targets.push(".#default".to_owned());
    }

    let resolved = match resolve_store_targets(
        &raw_targets,
        store_override,
        cli_options,
        cli_override_inputs,
        args.include,
        show_trace,
    ) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut cfg = JixConfig::load();
    for (k, v) in cli_options {
        cfg.apply_option(k, v);
    }
    let mut client = match NixDaemonClient::connect_configured(store_override, &cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to connect to nix-daemon: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut infos: Vec<PathInfo> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    for sp in &resolved {
        if args.recursive {
            match client.query_closure(sp) {
                Ok(closure) => {
                    for item in closure {
                        if seen.insert(item.store_path.clone()) {
                            infos.push(item);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            match client.query_path_info(sp) {
                Ok(Some(info)) => {
                    if seen.insert(info.store_path.clone()) {
                        infos.push(info);
                    }
                }
                Ok(None) => {
                    eprintln!("error: path '{sp}' is not valid");
                    return ExitCode::FAILURE;
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    if args.json {
        let doc = if args.json_format >= 2 {
            format_path_info_json_v2(&infos)
        } else {
            format_path_info_json_v1(&infos)
        };
        match serde_json::to_string_pretty(&doc) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    // Optional closure sizes map
    let mut closure_sizes: HashMap<String, u64> = HashMap::new();
    if args.closure_size {
        for info in &infos {
            if let Ok(cl) = client.query_closure(&info.store_path) {
                let sum: u64 = cl.iter().map(|c| c.nar_size).sum();
                closure_sizes.insert(info.store_path.clone(), sum);
            }
        }
    }

    for info in &infos {
        let mut cols = vec![info.store_path.clone()];
        if args.derivation && !info.deriver.is_empty() {
            cols.push(info.deriver.clone());
        }
        if args.size {
            if args.human_readable {
                cols.push(format_bytes_human(info.nar_size));
            } else {
                cols.push(info.nar_size.to_string());
            }
        }
        if args.closure_size {
            let sz = closure_sizes
                .get(&info.store_path)
                .copied()
                .unwrap_or(info.nar_size);
            if args.human_readable {
                cols.push(format_bytes_human(sz));
            } else {
                cols.push(sz.to_string());
            }
        }
        if args.sigs {
            let trust = if info.ultimate {
                "ultimate"
            } else {
                "untrusted"
            };
            let sig_str = if info.sigs.is_empty() {
                trust.to_owned()
            } else {
                format!("{trust} {}", info.sigs.join(" "))
            };
            cols.push(sig_str);
        }
        println!("{}", cols.join("\t"));
    }

    ExitCode::SUCCESS
}

// ===========================================================================
// 3. `jix hash` (`file`, `path`, `convert`, `to-sri`, `to-base32`, `to-base64`, `to-base16`)
// ===========================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum HashAlgoArg {
    Md5,
    Sha1,
    Sha256,
    Sha512,
}

impl HashAlgoArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Md5 => "md5",
            Self::Sha1 => "sha1",
            Self::Sha256 => "sha256",
            Self::Sha512 => "sha512",
        }
    }
}

#[derive(Args, Debug)]
pub struct HashCliArgs {
    #[command(subcommand)]
    pub action: HashCommands,
}

#[derive(Subcommand, Debug)]
pub enum HashCommands {
    /// Print cryptographic hash of a regular file (flat bytes)
    File {
        /// Hash algorithm (`md5`, `sha1`, `sha256`, `sha512`)
        #[arg(long = "type", alias = "hash-algo", value_enum, default_value_t = HashAlgoArg::Sha256)]
        algo: HashAlgoArg,

        /// Format as SRI (`sha256-...`, default)
        #[arg(long)]
        sri: bool,

        /// Format as Nix base32
        #[arg(long)]
        base32: bool,

        /// Format as base64
        #[arg(long)]
        base64: bool,

        /// Format as lowercase hexadecimal (base16)
        #[arg(long)]
        base16: bool,

        /// File path(s) to hash
        #[arg(required = true)]
        paths: Vec<PathBuf>,
    },

    /// Print cryptographic hash of the NAR serialisation of a file or directory
    Path {
        /// Hash algorithm (`md5`, `sha1`, `sha256`, `sha512`)
        #[arg(long = "type", alias = "hash-algo", value_enum, default_value_t = HashAlgoArg::Sha256)]
        algo: HashAlgoArg,

        /// Format as SRI (`sha256-...`, default)
        #[arg(long)]
        sri: bool,

        /// Format as Nix base32
        #[arg(long)]
        base32: bool,

        /// Format as base64
        #[arg(long)]
        base64: bool,

        /// Format as lowercase hexadecimal (base16)
        #[arg(long)]
        base16: bool,

        /// Path(s) to NAR-hash
        #[arg(required = true)]
        paths: Vec<PathBuf>,
    },

    /// Convert a hash between `sri`, `nix32`/`base32`, `base64`, and `base16`
    Convert {
        /// Hash algorithm (optional when hash includes `algo:` or `algo-` prefix)
        #[arg(long = "hash-algo", alias = "type", value_enum)]
        algo: Option<HashAlgoArg>,

        /// Input format (`base16`, `base32`, `nix32`, `base64`, `sri`)
        #[arg(long)]
        from: Option<String>,

        /// Output format (`sri`, `nix32`, `base32`, `base64`, `base16`)
        #[arg(long, default_value = "sri")]
        to: String,

        /// Hash string(s) to convert
        #[arg(required = true)]
        hashes: Vec<String>,
    },

    /// Convert a hash to SRI format (`sha256-...`)
    #[command(name = "to-sri")]
    ToSri {
        #[arg(long = "type", alias = "hash-algo", value_enum)]
        algo: Option<HashAlgoArg>,
        #[arg(required = true)]
        hashes: Vec<String>,
    },

    /// Convert a hash to Nix base32 format
    #[command(name = "to-base32")]
    ToBase32 {
        #[arg(long = "type", alias = "hash-algo", value_enum)]
        algo: Option<HashAlgoArg>,
        #[arg(required = true)]
        hashes: Vec<String>,
    },

    /// Convert a hash to base64 format
    #[command(name = "to-base64")]
    ToBase64 {
        #[arg(long = "type", alias = "hash-algo", value_enum)]
        algo: Option<HashAlgoArg>,
        #[arg(required = true)]
        hashes: Vec<String>,
    },

    /// Convert a hash to lowercase base16 (hex) format
    #[command(name = "to-base16")]
    ToBase16 {
        #[arg(long = "type", alias = "hash-algo", value_enum)]
        algo: Option<HashAlgoArg>,
        #[arg(required = true)]
        hashes: Vec<String>,
    },
}

fn select_hash_format(base32: bool, base64: bool, base16: bool) -> &'static str {
    if base32 {
        "nix32"
    } else if base64 {
        "base64"
    } else if base16 {
        "base16"
    } else {
        "sri"
    }
}

fn normalize_fmt_alias(fmt: &str) -> &str {
    match fmt {
        "base32" => "nix32",
        other => other,
    }
}

enum HashStreamWriter {
    Sha256(sha2::Sha256),
    Sha512(sha2::Sha512),
    Sha1(Vec<u8>),
    Md5(Vec<u8>),
}

impl HashStreamWriter {
    fn new(algo: HashAlgoArg) -> Self {
        use sha2::Digest as _;
        match algo {
            HashAlgoArg::Sha256 => Self::Sha256(sha2::Sha256::new()),
            HashAlgoArg::Sha512 => Self::Sha512(sha2::Sha512::new()),
            HashAlgoArg::Sha1 => Self::Sha1(Vec::new()),
            HashAlgoArg::Md5 => Self::Md5(Vec::new()),
        }
    }

    fn finish_hex(self) -> String {
        use sha2::Digest as _;
        let fmt_hex = |bytes: &[u8]| {
            let mut s = String::with_capacity(bytes.len() * 2);
            for &b in bytes {
                use std::fmt::Write as _;
                let _ = write!(s, "{b:02x}");
            }
            s
        };
        match self {
            Self::Sha256(h) => fmt_hex(&h.finalize()),
            Self::Sha512(h) => fmt_hex(&h.finalize()),
            Self::Sha1(buf) => sha1_hex(&buf),
            Self::Md5(buf) => md5_hex(&buf),
        }
    }
}

impl io::Write for HashStreamWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        use sha2::Digest as _;
        match self {
            Self::Sha256(h) => h.update(buf),
            Self::Sha512(h) => h.update(buf),
            Self::Sha1(v) | Self::Md5(v) => v.extend_from_slice(buf),
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub fn run_hash(args: HashCliArgs) -> ExitCode {
    match args.action {
        HashCommands::File {
            algo,
            sri: _,
            base32,
            base64,
            base16,
            paths,
        } => {
            let fmt = select_hash_format(base32, base64, base16);
            for p in &paths {
                let mut file = match std::fs::File::open(p) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("error: cannot read '{}': {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                };
                let mut hasher = HashStreamWriter::new(algo);
                if let Err(e) = io::copy(&mut file, &mut hasher) {
                    eprintln!("error: cannot read '{}': {e}", p.display());
                    return ExitCode::FAILURE;
                }
                let hex = hasher.finish_hex();
                match convert_hash(&hex, Some(algo.as_str()), fmt) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            ExitCode::SUCCESS
        }
        HashCommands::Path {
            algo,
            sri: _,
            base32,
            base64,
            base16,
            paths,
        } => {
            let fmt = select_hash_format(base32, base64, base16);
            for p in &paths {
                let mut hasher = HashStreamWriter::new(algo);
                if let Err(e) = write_nar_filtered(&mut hasher, p, None) {
                    eprintln!("error: failed to serialize NAR for '{}': {e}", p.display());
                    return ExitCode::FAILURE;
                }
                let hex = hasher.finish_hex();
                match convert_hash(&hex, Some(algo.as_str()), fmt) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            ExitCode::SUCCESS
        }
        HashCommands::Convert {
            algo,
            from: _,
            to,
            hashes,
        } => {
            let to_fmt = normalize_fmt_alias(&to);
            for h in &hashes {
                match convert_hash(h, algo.map(HashAlgoArg::as_str), to_fmt) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            ExitCode::SUCCESS
        }
        HashCommands::ToSri { algo, hashes } => convert_hashes_to(&hashes, algo, "sri"),
        HashCommands::ToBase32 { algo, hashes } => convert_hashes_to(&hashes, algo, "nix32"),
        HashCommands::ToBase64 { algo, hashes } => convert_hashes_to(&hashes, algo, "base64"),
        HashCommands::ToBase16 { algo, hashes } => convert_hashes_to(&hashes, algo, "base16"),
    }
}

fn convert_hashes_to(hashes: &[String], algo: Option<HashAlgoArg>, to_fmt: &str) -> ExitCode {
    for h in hashes {
        match convert_hash(h, algo.map(HashAlgoArg::as_str), to_fmt) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

// ===========================================================================
// 4. `jix derivation show`
// ===========================================================================

#[derive(Args, Debug)]
pub struct DerivationCliArgs {
    #[command(subcommand)]
    pub action: DerivationCommands,
}

#[derive(Subcommand, Debug)]
pub enum DerivationCommands {
    /// Show the contents of one or more Nix derivations as JSON
    Show {
        /// Flake installables or `/nix/store/*.drv` paths (defaults to `.#default`)
        targets: Vec<String>,

        /// Include all transitive input derivations recursively
        #[arg(short = 'r', long)]
        recursive: bool,

        /// Add an entry to `NIX_PATH` search paths
        #[arg(short = 'I', long = "include", value_name = "PATH")]
        include: Vec<String>,
    },
}

pub fn run_derivation(
    args: DerivationCliArgs,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    match args.action {
        DerivationCommands::Show {
            targets,
            recursive,
            include,
        } => {
            let targets = if targets.is_empty() {
                vec![".#default".to_owned()]
            } else {
                targets
            };

            let mut vm = Vm::new();
            crate::apply_cli_overrides_pairs(
                &mut vm,
                store_override,
                cli_options,
                cli_override_inputs,
            );
            crate::apply_includes(&mut vm, include);

            let mut root_drvs: Vec<String> = Vec::new();
            for spec in &targets {
                let (base, out_spec) = split_output_spec(spec);
                if base.starts_with("/nix/store/") && base.ends_with(".drv") {
                    root_drvs.push(base.to_owned());
                    continue;
                }
                let val = match crate::eval_build_target(&mut vm, Some(base), None) {
                    Ok(v) => v,
                    Err(e) => {
                        diagnostics::render_error_opts(&vm, &e, show_trace);
                        std::mem::forget(vm);
                        return ExitCode::FAILURE;
                    }
                };
                let mut collected = Vec::new();
                if let Err(msg) = crate::collect_build_targets_with_outputs(
                    &mut vm,
                    val,
                    &out_spec,
                    &mut collected,
                    0,
                ) {
                    eprintln!("error: {spec}: {msg}");
                    std::mem::forget(vm);
                    return ExitCode::FAILURE;
                }
                for (dp, _, _) in collected {
                    if !root_drvs.contains(&dp) {
                        root_drvs.push(dp);
                    }
                }
            }

            let mut all_drvs: BTreeSet<String> = BTreeSet::new();
            for dp in &root_drvs {
                if recursive {
                    for (p, _, _) in collect_drv_closure(&vm, dp) {
                        all_drvs.insert(p);
                    }
                } else {
                    all_drvs.insert(dp.clone());
                }
            }

            let mut root_obj = serde_json::Map::new();
            for dp in &all_drvs {
                let parsed = match load_drv(&vm, dp) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::mem::forget(vm);
                        return ExitCode::FAILURE;
                    }
                };
                let mut outputs_obj = serde_json::Map::new();
                for (name, (path, hash_algo, hash)) in &parsed.outputs {
                    let mut out_entry = serde_json::Map::new();
                    out_entry.insert("path".to_owned(), serde_json::json!(path));
                    if !hash_algo.is_empty() {
                        out_entry.insert("hashAlgo".to_owned(), serde_json::json!(hash_algo));
                    }
                    if !hash.is_empty() {
                        out_entry.insert("hash".to_owned(), serde_json::json!(hash));
                    }
                    outputs_obj.insert(name.clone(), serde_json::Value::Object(out_entry));
                }
                let mut input_drvs_obj = serde_json::Map::new();
                for (idrv, outs) in &parsed.input_drvs {
                    input_drvs_obj.insert(
                        idrv.clone(),
                        serde_json::json!({ "outputs": outs, "dynamicOutputs": {} }),
                    );
                }
                let drv_name = parsed.env.get("name").cloned().unwrap_or_else(|| {
                    dp.rsplit('/')
                        .next()
                        .and_then(|s| s.get(33..))
                        .unwrap_or(dp)
                        .strip_suffix(".drv")
                        .unwrap_or(dp)
                        .to_owned()
                });
                root_obj.insert(
                    dp.clone(),
                    serde_json::json!({
                        "args": parsed.args,
                        "builder": parsed.builder,
                        "env": parsed.env,
                        "inputDrvs": input_drvs_obj,
                        "inputSrcs": parsed.input_srcs,
                        "name": drv_name,
                        "outputs": outputs_obj,
                        "system": parsed.platform,
                    }),
                );
            }

            match serde_json::to_string_pretty(&serde_json::Value::Object(root_obj)) {
                Ok(s) => println!("{s}"),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::mem::forget(vm);
                    return ExitCode::FAILURE;
                }
            }
            std::mem::forget(vm);
            ExitCode::SUCCESS
        }
    }
}

// ===========================================================================
// 5. `jix copy` (`--from` / `--to`)
// ===========================================================================

#[derive(Args, Debug)]
pub struct CopyCliArgs {
    /// Store paths, symlinks, or flake installables to copy
    pub targets: Vec<String>,

    /// Source store URI (defaults to local `/nix/store` daemon)
    #[arg(long)]
    pub from: Option<String>,

    /// Destination store URI (`s3://`, `file://`, `cachix://`, `ssh-ng://`)
    #[arg(long)]
    pub to: Option<String>,

    /// Do not verify signatures on copied store paths
    #[arg(long)]
    pub no_check_sigs: bool,

    /// Allow destination store to substitute paths from its own binary caches
    #[arg(short = 's', long)]
    pub substitute_on_destination: bool,

    /// Copy only the exact target path(s), not their dependency closures
    #[arg(long)]
    pub no_deps: bool,

    /// NAR compression (`zstd`, `xz`, `none`) for binary cache uploads
    #[arg(long)]
    pub compression: Option<String>,

    /// Ed25519 signing key file for binary cache uploads
    #[arg(long)]
    pub secret_key_file: Option<PathBuf>,

    /// Preview copy without transferring data
    #[arg(long)]
    pub dry_run: bool,

    /// Output machine-readable JSON
    #[arg(long)]
    pub json: bool,

    /// Parallel transfer concurrency
    #[arg(short = 'j', long, default_value_t = 16)]
    pub jobs: usize,
}

pub fn run_copy(
    args: CopyCliArgs,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    // Case 1: `--to <URI>` from local store (no `--from`, or `--from auto|daemon`) -> native parallel `jix push`!
    let from_is_local = args
        .from
        .as_deref()
        .is_none_or(|f| f.is_empty() || f == "auto" || f == "daemon");

    if from_is_local {
        if let Some(ref to_uri) = args.to {
            let mut targets = args.targets;
            if targets.is_empty() {
                targets.push(".#default".to_owned());
            }
            let mut store_paths = Vec::new();
            for t in &targets {
                let p = Path::new(t);
                if t.starts_with("/nix/store/") {
                    store_paths.push(t.trim_end_matches('/').to_owned());
                } else if p.symlink_metadata().is_ok()
                    && let Ok(c) = std::fs::canonicalize(p)
                    && c.to_string_lossy().starts_with("/nix/store/")
                {
                    store_paths.push(c.to_string_lossy().into_owned());
                } else {
                    match resolve_store_targets(
                        std::slice::from_ref(t),
                        store_override,
                        cli_options,
                        cli_override_inputs,
                        Vec::new(),
                        show_trace,
                    ) {
                        Ok(sps) => store_paths.extend(sps),
                        Err(e) => {
                            eprintln!("error: {e}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
            }
            let mut cfg = JixConfig::load();
            for (k, v) in cli_options {
                cfg.apply_option(k, v);
            }
            let comp = match args.compression.as_deref() {
                None => None,
                Some("zstd") => Some(crate::push::PushCompression::Zstd),
                Some("xz") => Some(crate::push::PushCompression::Xz),
                Some("none") => Some(crate::push::PushCompression::None),
                Some(other) => {
                    eprintln!("error: unknown compression '{other}' (expected zstd, xz, or none)");
                    return ExitCode::FAILURE;
                }
            };
            let opts = crate::push::PushOptions {
                to: to_uri.clone(),
                include_deps: !args.no_deps,
                endpoint: None,
                region: None,
                compression: comp,
                secret_key_file: args.secret_key_file,
                dry_run: args.dry_run,
                progress: crate::push::PushProgressMode::Auto,
                json: args.json,
                no_truncate: false,
                jobs: Some(args.jobs),
            };
            return match crate::push::run_push_store_roots(
                &store_paths,
                &opts,
                &cfg,
                store_override,
            ) {
                Ok(msg) => {
                    if !msg.is_empty() {
                        println!("{msg}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        eprintln!("error: `jix copy` requires `--to <URI>` or `--from <URI>`");
        return ExitCode::FAILURE;
    }

    // Case 2: `--from <URI>` pulling into local store (no `--to`) via native `nix-daemon` `ensure_path`!
    let from_uri = args.from.as_deref().unwrap();
    if args.to.is_none()
        && !args.no_check_sigs
        && (from_uri.starts_with("https://")
            || from_uri.starts_with("http://")
            || from_uri.starts_with("file://")
            || from_uri.starts_with("s3://"))
        && args.targets.iter().all(|t| t.starts_with("/nix/store/"))
    {
        if args.dry_run {
            for sp in &args.targets {
                println!("would copy '{sp}' from '{from_uri}'");
            }
            return ExitCode::SUCCESS;
        }
        let mut cfg = JixConfig::load();
        for (k, v) in cli_options {
            cfg.apply_option(k, v);
        }
        cfg.extra_substituters.push(from_uri.to_owned());
        let mut client = match NixDaemonClient::connect_configured(store_override, &cfg) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: failed to connect to nix-daemon: {e}");
                return ExitCode::FAILURE;
            }
        };
        for sp in &args.targets {
            if let Err(e) = client.ensure_path(sp, true) {
                eprintln!("error: failed to copy '{sp}' from '{from_uri}': {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    // Case 3: Remote-to-remote or `--from ssh-ng://` / `--no-check-sigs` pull: delegate to `nix copy`
    let mut cmd = Command::new("nix");
    cmd.args([
        "--extra-experimental-features",
        "nix-command flakes",
        "copy",
    ]);
    if let Some(ref f) = args.from {
        cmd.args(["--from", f]);
    }
    if let Some(ref t) = args.to {
        cmd.args(["--to", t]);
    }
    if args.no_check_sigs {
        cmd.arg("--no-check-sigs");
    }
    if args.substitute_on_destination {
        cmd.arg("--substitute-on-destination");
    }
    for target in &args.targets {
        cmd.arg(target);
    }
    match cmd.status() {
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("error: failed to invoke `nix copy`: {e}");
            ExitCode::FAILURE
        }
    }
}

// ===========================================================================
// 6. `jix key` (`generate-secret`, `convert-secret-to-public`)
// ===========================================================================

#[derive(Args, Debug)]
pub struct KeyCliArgs {
    #[command(subcommand)]
    pub action: KeyCommands,
}

#[derive(Subcommand, Debug)]
pub enum KeyCommands {
    /// Generate a new Ed25519 Nix binary cache secret signing key (`<name>:<base64>`)
    #[command(name = "generate-secret")]
    GenerateSecret {
        /// Key identifier prefix (e.g. `cache.example.org-1`)
        #[arg(long)]
        key_name: String,
    },

    /// Read a Nix secret signing key from stdin and print its matching public key
    #[command(name = "convert-secret-to-public")]
    ConvertSecretToPublic,
}

fn read_os_random_32() -> Result<[u8; 32], String> {
    let mut seed = [0u8; 32];
    let mut f = std::fs::File::open("/dev/urandom")
        .map_err(|e| format!("failed to open /dev/urandom: {e}"))?;
    f.read_exact(&mut seed)
        .map_err(|e| format!("failed to read 32 random bytes from /dev/urandom: {e}"))?;
    Ok(seed)
}

pub fn generate_nix_secret_key(key_name: &str) -> Result<String, String> {
    let name = key_name.trim();
    if name.is_empty() || name.chars().any(char::is_whitespace) || name.contains(':') {
        return Err(format!(
            "invalid key name '{key_name}' (must be non-empty without whitespace or ':')"
        ));
    }
    let seed = read_os_random_32()?;
    let sk = SigningKey::from_seed(seed);
    let mut raw64 = [0u8; 64];
    raw64[..32].copy_from_slice(&seed);
    raw64[32..64].copy_from_slice(&sk.public_key_bytes());
    Ok(format!("{name}:{}", base64_encode(&raw64)))
}

pub fn run_key(args: KeyCliArgs) -> ExitCode {
    match args.action {
        KeyCommands::GenerateSecret { key_name } => match generate_nix_secret_key(&key_name) {
            Ok(secret) => {
                println!("{secret}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        KeyCommands::ConvertSecretToPublic => {
            let mut input = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut input) {
                eprintln!("error: failed to read secret key from stdin: {e}");
                return ExitCode::FAILURE;
            }
            match NixSigningKey::parse(&input) {
                Ok(key) => {
                    use std::io::IsTerminal;
                    let pub_key = key.public_key_nix();
                    if io::stdout().is_terminal() {
                        println!("{pub_key}");
                    } else {
                        print!("{pub_key}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

// ===========================================================================
// 7. `jix nar` (`pack` / `dump-path`, `ls`, `cat`) — pure-Rust NAR reader/writer
// ===========================================================================

#[derive(Args, Debug)]
pub struct NarCliArgs {
    #[command(subcommand)]
    pub action: NarCommands,
}

#[derive(Subcommand, Debug)]
pub enum NarCommands {
    /// Serialise a filesystem path to stdout in canonical NAR format
    #[command(visible_alias = "dump-path")]
    Pack {
        /// Path to serialise as NAR
        path: PathBuf,
    },

    /// List entries inside a `.nar` archive or directory
    Ls {
        /// Path to a `.nar` file or store directory
        nar: PathBuf,

        /// Relative path inside the archive (defaults to `/`)
        #[arg(default_value = "/")]
        path: String,

        /// List subdirectories recursively
        #[arg(short = 'R', long)]
        recursive: bool,

        /// Long listing format
        #[arg(short = 'l', long)]
        long: bool,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Print the contents of a file inside a `.nar` archive or store path
    Cat {
        /// Path to a `.nar` file or store directory
        nar: PathBuf,

        /// Relative path of the file inside the archive
        path: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NarNode {
    Regular {
        executable: bool,
        size: u64,
        contents: Vec<u8>,
    },
    Symlink {
        target: String,
    },
    Directory {
        entries: BTreeMap<String, NarNode>,
    },
}

impl NarNode {
    fn to_json(&self) -> serde_json::Value {
        match self {
            Self::Regular {
                executable, size, ..
            } => {
                let mut m = serde_json::Map::new();
                m.insert("type".to_owned(), serde_json::json!("regular"));
                m.insert("size".to_owned(), serde_json::json!(size));
                if *executable {
                    m.insert("executable".to_owned(), serde_json::json!(true));
                }
                serde_json::Value::Object(m)
            }
            Self::Symlink { target } => serde_json::json!({
                "type": "symlink",
                "target": target,
            }),
            Self::Directory { entries } => {
                let mut emap = serde_json::Map::new();
                for (k, v) in entries {
                    emap.insert(k.clone(), v.to_json());
                }
                serde_json::json!({
                    "type": "directory",
                    "entries": emap,
                })
            }
        }
    }

    fn lookup(&self, rel: &str) -> Option<&Self> {
        let mut cur = self;
        for seg in rel.split('/').filter(|s| !s.is_empty() && *s != ".") {
            match cur {
                Self::Directory { entries } => {
                    cur = entries.get(seg)?;
                }
                _ => return None,
            }
        }
        Some(cur)
    }
}

fn read_nar_bytes<R: Read>(r: &mut R) -> Result<Vec<u8>, String> {
    let mut len_buf = [0u8; 8];
    r.read_exact(&mut len_buf)
        .map_err(|e| format!("unexpected EOF reading NAR length: {e}"))?;
    let len = u64::from_le_bytes(len_buf) as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)
        .map_err(|e| format!("unexpected EOF reading NAR payload ({len} bytes): {e}"))?;
    let pad = (8 - (len % 8)) % 8;
    if pad > 0 {
        let mut pad_buf = [0u8; 8];
        r.read_exact(&mut pad_buf[..pad])
            .map_err(|e| format!("unexpected EOF reading NAR padding: {e}"))?;
    }
    Ok(buf)
}

fn read_nar_str<R: Read>(r: &mut R) -> Result<String, String> {
    let b = read_nar_bytes(r)?;
    String::from_utf8(b).map_err(|e| format!("invalid UTF-8 in NAR field: {e}"))
}

fn expect_nar_tok<R: Read>(r: &mut R, expected: &str) -> Result<(), String> {
    let got = read_nar_str(r)?;
    if got != expected {
        return Err(format!("invalid NAR: expected '{expected}', got '{got}'"));
    }
    Ok(())
}

fn skip_nar_bytes<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut len_buf = [0u8; 8];
    r.read_exact(&mut len_buf)
        .map_err(|e| format!("unexpected EOF reading NAR length: {e}"))?;
    let len = u64::from_le_bytes(len_buf);
    let pad = (8 - (len % 8)) % 8;
    let total = len.saturating_add(pad);
    let copied = io::copy(&mut r.take(total), &mut io::sink())
        .map_err(|e| format!("failed skipping NAR payload ({len} bytes): {e}"))?;
    if copied != total {
        return Err(format!(
            "unexpected EOF skipping NAR payload ({copied}/{total} bytes)"
        ));
    }
    Ok(len)
}

fn parse_nar_node<R: Read>(r: &mut R, load_contents: bool) -> Result<NarNode, String> {
    expect_nar_tok(r, "(")?;
    expect_nar_tok(r, "type")?;
    let kind = read_nar_str(r)?;
    match kind.as_str() {
        "regular" => {
            let mut executable = false;
            let mut size = 0u64;
            let mut contents = Vec::new();
            loop {
                let tok = read_nar_str(r)?;
                match tok.as_str() {
                    ")" => break,
                    "executable" => {
                        let _ = read_nar_str(r)?;
                        executable = true;
                    }
                    "contents" => {
                        if load_contents {
                            contents = read_nar_bytes(r)?;
                            size = contents.len() as u64;
                        } else {
                            size = skip_nar_bytes(r)?;
                        }
                    }
                    other => return Err(format!("unexpected NAR regular token '{other}'")),
                }
            }
            Ok(NarNode::Regular {
                executable,
                size,
                contents,
            })
        }
        "symlink" => {
            expect_nar_tok(r, "target")?;
            let target = read_nar_str(r)?;
            expect_nar_tok(r, ")")?;
            Ok(NarNode::Symlink { target })
        }
        "directory" => {
            let mut entries = BTreeMap::new();
            loop {
                let tok = read_nar_str(r)?;
                match tok.as_str() {
                    ")" => break,
                    "entry" => {
                        expect_nar_tok(r, "(")?;
                        expect_nar_tok(r, "name")?;
                        let name = read_nar_str(r)?;
                        expect_nar_tok(r, "node")?;
                        let child = parse_nar_node(r, load_contents)?;
                        expect_nar_tok(r, ")")?;
                        entries.insert(name, child);
                    }
                    other => return Err(format!("unexpected NAR directory token '{other}'")),
                }
            }
            Ok(NarNode::Directory { entries })
        }
        other => Err(format!("unknown NAR node type '{other}'")),
    }
}

pub fn parse_nar<R: Read>(r: &mut R) -> Result<NarNode, String> {
    expect_nar_tok(r, "nix-archive-1")?;
    parse_nar_node(r, true)
}

fn parse_nar_metadata<R: Read>(r: &mut R) -> Result<NarNode, String> {
    expect_nar_tok(r, "nix-archive-1")?;
    parse_nar_node(r, false)
}

fn walk_fs_metadata(path: &Path) -> Result<NarNode, String> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("cannot stat '{}': {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        let target = std::fs::read_link(path)
            .map_err(|e| format!("cannot readlink '{}': {e}", path.display()))?;
        return Ok(NarNode::Symlink {
            target: target.to_string_lossy().into_owned(),
        });
    }
    if meta.is_file() {
        #[cfg(unix)]
        let executable = {
            use std::os::unix::fs::PermissionsExt as _;
            (meta.permissions().mode() & 0o111) != 0
        };
        #[cfg(not(unix))]
        let executable = false;
        return Ok(NarNode::Regular {
            executable,
            size: meta.len(),
            contents: Vec::new(),
        });
    }
    if meta.is_dir() {
        let mut entries = BTreeMap::new();
        let rd = std::fs::read_dir(path)
            .map_err(|e| format!("cannot read directory '{}': {e}", path.display()))?;
        for ent in rd {
            let ent = ent.map_err(|e| format!("error reading '{}': {e}", path.display()))?;
            let name = ent.file_name().to_string_lossy().into_owned();
            let child = walk_fs_metadata(&ent.path())?;
            entries.insert(name, child);
        }
        return Ok(NarNode::Directory { entries });
    }
    Err(format!("unsupported filesystem entry '{}'", path.display()))
}

fn print_nar_ls(node: &NarNode, prefix: &str, recursive: bool, long: bool) {
    match node {
        NarNode::Directory { entries } => {
            for (name, child) in entries {
                let full = if prefix.is_empty() {
                    name.clone()
                } else {
                    format!("{prefix}/{name}")
                };
                if long {
                    match child {
                        NarNode::Regular {
                            executable, size, ..
                        } => {
                            let mode = if *executable {
                                "-r-xr-xr-x"
                            } else {
                                "-r--r--r--"
                            };
                            println!("{mode} {:>10} {full}", size);
                        }
                        NarNode::Symlink { target } => {
                            println!("lrwxrwxrwx {:>10} {full} -> {target}", 0);
                        }
                        NarNode::Directory { .. } => {
                            println!("dr-xr-xr-x {:>10} {full}", 0);
                        }
                    }
                } else {
                    println!("{full}");
                }
                if recursive && matches!(child, NarNode::Directory { .. }) {
                    print_nar_ls(child, &full, true, long);
                }
            }
        }
        NarNode::Regular {
            executable, size, ..
        } => {
            if long {
                let mode = if *executable {
                    "-r-xr-xr-x"
                } else {
                    "-r--r--r--"
                };
                println!("{mode} {:>10} {prefix}", size);
            } else {
                println!("{prefix}");
            }
        }
        NarNode::Symlink { target } => {
            if long {
                println!("lrwxrwxrwx {:>10} {prefix} -> {target}", 0);
            } else {
                println!("{prefix}");
            }
        }
    }
}

fn load_nar_or_fs_for_ls(path: &Path) -> Result<NarNode, String> {
    if path.is_file() {
        let mut f = io::BufReader::new(
            std::fs::File::open(path)
                .map_err(|e| format!("cannot open '{}': {e}", path.display()))?,
        );
        return parse_nar_metadata(&mut f);
    }
    walk_fs_metadata(path)
}

fn load_nar_or_fs(path: &Path) -> Result<NarNode, String> {
    if path.is_file() {
        let mut f = io::BufReader::new(
            std::fs::File::open(path)
                .map_err(|e| format!("cannot open '{}': {e}", path.display()))?,
        );
        return parse_nar(&mut f);
    }
    let mut buf = Vec::new();
    write_nar_filtered(&mut buf, path, None)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    parse_nar(&mut &buf[..])
}

pub fn run_nar(args: NarCliArgs) -> ExitCode {
    match args.action {
        NarCommands::Pack { path } => {
            let stdout = io::stdout();
            let mut lock = stdout.lock();
            if let Err(e) = write_nar_filtered(&mut lock, &path, None) {
                eprintln!("error: failed to pack NAR for '{}': {e}", path.display());
                return ExitCode::FAILURE;
            }
            let _ = lock.flush();
            ExitCode::SUCCESS
        }
        NarCommands::Ls {
            nar,
            path,
            recursive,
            long,
            json,
        } => {
            let root = match load_nar_or_fs_for_ls(&nar) {
                Ok(n) => n,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let Some(node) = root.lookup(&path) else {
                eprintln!("error: path '{path}' not found in '{}'", nar.display());
                return ExitCode::FAILURE;
            };
            if json {
                match serde_json::to_string_pretty(&node.to_json()) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                print_nar_ls(node, "", recursive, long);
            }
            ExitCode::SUCCESS
        }
        NarCommands::Cat { nar, path } => {
            let root = match load_nar_or_fs(&nar) {
                Ok(n) => n,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match root.lookup(&path) {
                Some(NarNode::Regular { contents, .. }) => {
                    let stdout = io::stdout();
                    let mut lock = stdout.lock();
                    if let Err(e) = lock.write_all(contents) {
                        eprintln!("error: write failed: {e}");
                        return ExitCode::FAILURE;
                    }
                    ExitCode::SUCCESS
                }
                Some(_) => {
                    eprintln!("error: '{path}' is not a regular file");
                    ExitCode::FAILURE
                }
                None => {
                    eprintln!("error: path '{path}' not found in '{}'", nar.display());
                    ExitCode::FAILURE
                }
            }
        }
    }
}

// ===========================================================================
// 8. `jix config` (`show`, `check`)
// ===========================================================================

#[derive(Args, Debug)]
pub struct ConfigCliArgs {
    #[command(subcommand)]
    pub action: ConfigCommands,
}

#[derive(Subcommand, Debug)]
pub enum ConfigCommands {
    /// Show the effective merged `nix.conf` + `jix.conf` configuration
    Show {
        /// Optional single setting name to inspect (e.g. `substituters`, `build-progress`)
        setting: Option<String>,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Check Nix store, daemon, substituter, and `jix` cache configuration health
    Check,
}

fn config_settings_map(cfg: &JixConfig) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    m.insert(
        "build-progress".to_owned(),
        format!("{:?}", cfg.build_progress).to_ascii_lowercase(),
    );
    m.insert(
        "builders".to_owned(),
        cfg.builders.clone().unwrap_or_default(),
    );
    m.insert(
        "cache-dir".to_owned(),
        cfg.cache_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| {
                crate::cache_db_path(cfg)
                    .parent()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default()
            }),
    );
    m.insert(
        "cores".to_owned(),
        cfg.cores
            .map(|c| c.to_string())
            .unwrap_or_else(|| "0".to_owned()),
    );
    m.insert("enable-cache".to_owned(), cfg.enable_cache.to_string());
    m.insert(
        "experimental-features".to_owned(),
        "nix-command flakes".to_owned(),
    );
    m.insert(
        "extra-substituters".to_owned(),
        cfg.extra_substituters.join(" "),
    );
    m.insert("keep-going".to_owned(), cfg.keep_going.to_string());
    m.insert(
        "max-jobs".to_owned(),
        cfg.max_jobs
            .map(|j| j.to_string())
            .unwrap_or_else(|| "auto".to_owned()),
    );
    m.insert(
        "print-build-logs".to_owned(),
        cfg.print_build_logs.to_string(),
    );
    m.insert(
        "store".to_owned(),
        cfg.store.clone().unwrap_or_else(|| "auto".to_owned()),
    );
    m.insert("substituters".to_owned(), cfg.substituters.join(" "));
    m.insert("system".to_owned(), detect_current_system());
    for (k, v) in &cfg.raw_nix_settings {
        m.entry(k.clone()).or_insert_with(|| v.clone());
    }
    m
}

pub fn run_config(
    args: ConfigCliArgs,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
) -> ExitCode {
    let mut cfg = JixConfig::load();
    if let Some(s) = store_override {
        cfg.store = Some(s.to_owned());
    }
    for (k, v) in cli_options {
        cfg.apply_option(k, v);
    }

    match args.action {
        ConfigCommands::Show { setting, json } => {
            let map = config_settings_map(&cfg);
            if let Some(name) = setting {
                let Some(val) = map.get(&name) else {
                    eprintln!("error: unknown configuration setting '{name}'");
                    return ExitCode::FAILURE;
                };
                if json {
                    println!("{}", serde_json::json!({ name: val }));
                } else {
                    println!("{val}");
                }
                return ExitCode::SUCCESS;
            }
            if json {
                let mut obj = serde_json::Map::new();
                for (k, v) in map {
                    obj.insert(k, serde_json::json!({ "value": v }));
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::Value::Object(obj))
                        .unwrap_or_default()
                );
            } else {
                for (k, v) in map {
                    println!("{k} = {v}");
                }
            }
            ExitCode::SUCCESS
        }
        ConfigCommands::Check => {
            let mut ok = true;
            println!("System:       {}", detect_current_system());
            match NixDaemonClient::connect_configured(store_override, &cfg) {
                Ok(c) => {
                    println!("nix-daemon:   ok (Nix {})", c.daemon_nix_version);
                }
                Err(e) => {
                    println!("nix-daemon:   FAILED ({e})");
                    ok = false;
                }
            }
            let db_path = crate::cache_db_path(&cfg);
            match EvalCache::open(&db_path) {
                Ok(_) => println!("L1.5/L2 DB:   ok ({})", db_path.display()),
                Err(e) => {
                    println!("L1.5/L2 DB:   warning ({e})");
                }
            }
            let mut all_subs = Vec::new();
            for s in cfg.substituters.iter().chain(cfg.extra_substituters.iter()) {
                let norm = s.trim_end_matches('/');
                if !all_subs
                    .iter()
                    .any(|e: &String| e.trim_end_matches('/') == norm)
                {
                    all_subs.push(s.clone());
                }
            }
            println!("Substituters: {}", all_subs.join(" "));
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

// ===========================================================================
// 9. `jix registry` (`list`, `add`, `remove`, `pin`)
// ===========================================================================

#[derive(Args, Debug)]
pub struct RegistryCliArgs {
    #[command(subcommand)]
    pub action: RegistryCommands,
}

#[derive(Subcommand, Debug)]
pub enum RegistryCommands {
    /// List all entries across user, system, and global flake registries
    List,

    /// Add or replace a flake entry in the user registry (`~/.config/nix/registry.json`)
    Add {
        /// Flake identifier (e.g. `nixpkgs`, `myflake`)
        from: String,

        /// Target flake URL (e.g. `github:NixOS/nixpkgs/nixos-unstable`, `path:/home/user/cfg`)
        to: String,
    },

    /// Remove a flake entry from the user registry (`~/.config/nix/registry.json`)
    Remove {
        /// Flake identifier to remove
        from: String,
    },

    /// Pin a flake identifier in the user registry to its currently resolved locked revision
    Pin {
        /// Flake identifier to pin
        from: String,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct UserRegistryDoc {
    #[serde(default)]
    flakes: Vec<serde_json::Value>,
    #[serde(default = "default_reg_version")]
    version: u32,
}

fn default_reg_version() -> u32 {
    2
}

fn user_registry_path() -> Result<PathBuf, String> {
    if let Ok(cfg_home) = std::env::var("XDG_CONFIG_HOME")
        && !cfg_home.trim().is_empty()
    {
        return Ok(PathBuf::from(cfg_home).join("nix/registry.json"));
    }
    let home = std::env::var("HOME")
        .map_err(|_| "cannot determine HOME for user flake registry".to_owned())?;
    Ok(PathBuf::from(home).join(".config/nix/registry.json"))
}

fn format_reg_ref(v: &serde_json::Value) -> String {
    let kind = v
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    match kind {
        "indirect" => format!(
            "flake:{}",
            v.get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
        ),
        "path" => format!(
            "path:{}",
            v.get("path")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
        ),
        "github" | "gitlab" | "sourcehut" => {
            let owner = v
                .get("owner")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let repo = v
                .get("repo")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let tail = v
                .get("rev")
                .or_else(|| v.get("ref"))
                .and_then(serde_json::Value::as_str);
            match tail {
                Some(r) => format!("{kind}:{owner}/{repo}/{r}"),
                None => format!("{kind}:{owner}/{repo}"),
            }
        }
        "git" | "tarball" => v
            .get("url")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned(),
        _ => v.to_string(),
    }
}

fn parse_to_registry_json(raw_to: &str) -> serde_json::Value {
    let trimmed = raw_to.trim();
    if let Some(p) = trimmed.strip_prefix("path:") {
        return serde_json::json!({ "type": "path", "path": p });
    }
    if trimmed.starts_with('/') || trimmed == "." || trimmed.starts_with("./") {
        let abs = std::fs::canonicalize(trimmed).unwrap_or_else(|_| PathBuf::from(trimmed));
        return serde_json::json!({ "type": "path", "path": abs.to_string_lossy() });
    }
    for kind in ["github", "gitlab", "sourcehut"] {
        if let Some(rest) = trimmed.strip_prefix(&format!("{kind}:")) {
            let base = rest.split_once('?').map(|(b, _)| b).unwrap_or(rest);
            let mut parts = base.splitn(3, '/');
            if let (Some(owner), Some(repo)) = (parts.next(), parts.next()) {
                let mut obj = serde_json::Map::new();
                obj.insert("type".to_owned(), serde_json::json!(kind));
                obj.insert("owner".to_owned(), serde_json::json!(owner));
                obj.insert("repo".to_owned(), serde_json::json!(repo));
                if let Some(tail) = parts.next().filter(|s| !s.is_empty()) {
                    let is_rev = (tail.len() == 40 || tail.len() == 64)
                        && tail.bytes().all(|b| b.is_ascii_hexdigit());
                    obj.insert(
                        if is_rev { "rev" } else { "ref" }.to_owned(),
                        serde_json::json!(tail),
                    );
                }
                return serde_json::Value::Object(obj);
            }
        }
    }
    if let Some(rest) = trimmed.strip_prefix("git+") {
        return serde_json::json!({ "type": "git", "url": rest });
    }
    serde_json::json!({ "type": "tarball", "url": trimmed })
}

#[cfg(unix)]
struct RegistryLockGuard {
    _flock: nix::fcntl::Flock<std::fs::File>,
}

#[cfg(not(unix))]
struct RegistryLockGuard;

fn acquire_registry_lock(reg_path: &Path) -> Result<RegistryLockGuard, String> {
    if let Some(parent) = reg_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create '{}': {e}", parent.display()))?;
    }
    #[cfg(unix)]
    {
        let lock_path = reg_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(".registry.json.jix-lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| format!("cannot open registry lock '{}': {e}", lock_path.display()))?;
        let flock = nix::fcntl::Flock::lock(file, nix::fcntl::FlockArg::LockExclusive)
            .map_err(|(_, e)| format!("cannot lock '{}': {e}", lock_path.display()))?;
        Ok(RegistryLockGuard { _flock: flock })
    }
    #[cfg(not(unix))]
    {
        Ok(RegistryLockGuard)
    }
}

fn write_user_registry_atomic(path: &Path, doc: &UserRegistryDoc) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create '{}': {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(doc)
        .map_err(|e| format!("failed to serialize registry.json: {e}"))?;
    let tmp = path.with_extension(format!("json.jix-tmp-{}", std::process::id()));
    std::fs::write(&tmp, format!("{json}\n"))
        .map_err(|e| format!("cannot write '{}': {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot replace '{}': {e}", path.display())
    })
}

pub fn run_registry(args: RegistryCliArgs) -> ExitCode {
    match args.action {
        RegistryCommands::List => {
            let mut sources: Vec<(&str, PathBuf)> = Vec::new();
            if let Ok(u) = user_registry_path() {
                sources.push(("user  ", u));
            }
            sources.push(("system", PathBuf::from("/etc/nix/registry.json")));
            if let Ok(home) = std::env::var("HOME") {
                sources.push((
                    "global",
                    PathBuf::from(home).join(".cache/nix/flake-registry.json"),
                ));
            }
            let stdout = io::stdout();
            let mut lock = stdout.lock();
            for (tier, p) in sources {
                let Ok(text) = std::fs::read_to_string(&p) else {
                    continue;
                };
                let Ok(doc) = serde_json::from_str::<UserRegistryDoc>(&text) else {
                    continue;
                };
                for entry in &doc.flakes {
                    let from_s = entry.get("from").map(format_reg_ref).unwrap_or_default();
                    let to_s = entry.get("to").map(format_reg_ref).unwrap_or_default();
                    if writeln!(lock, "{tier} {from_s} {to_s}").is_err() {
                        return ExitCode::SUCCESS;
                    }
                }
            }
            ExitCode::SUCCESS
        }
        RegistryCommands::Add { from, to } => {
            let id = from.strip_prefix("flake:").unwrap_or(&from).to_owned();
            let reg_path = match user_registry_path() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let _lock = match acquire_registry_lock(&reg_path) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut doc: UserRegistryDoc = std::fs::read_to_string(&reg_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default();
            doc.flakes.retain(|e| {
                e.pointer("/from/id").and_then(serde_json::Value::as_str) != Some(id.as_str())
            });
            doc.flakes.push(serde_json::json!({
                "from": { "id": id, "type": "indirect" },
                "to": parse_to_registry_json(&to),
            }));
            match write_user_registry_atomic(&reg_path, &doc) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        RegistryCommands::Remove { from } => {
            let id = from.strip_prefix("flake:").unwrap_or(&from).to_owned();
            let reg_path = match user_registry_path() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let _lock = match acquire_registry_lock(&reg_path) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut doc: UserRegistryDoc = std::fs::read_to_string(&reg_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default();
            let before = doc.flakes.len();
            doc.flakes.retain(|e| {
                e.pointer("/from/id").and_then(serde_json::Value::as_str) != Some(id.as_str())
            });
            if doc.flakes.len() == before {
                eprintln!(
                    "warning: flake '{id}' was not present in '{}'",
                    reg_path.display()
                );
            }
            match write_user_registry_atomic(&reg_path, &doc) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        RegistryCommands::Pin { from } => {
            let id = from.strip_prefix("flake:").unwrap_or(&from).to_owned();
            let mut vm = Vm::new();
            let info = match resolve_flake_source(&mut vm, &id, Span::default(), 0) {
                Ok(i) => i,
                Err(e) => {
                    diagnostics::render_error(&vm, &e);
                    std::mem::forget(vm);
                    return ExitCode::FAILURE;
                }
            };
            let locked = info
                .locked_url
                .clone()
                .unwrap_or_else(|| format!("path:{}", info.path.display()));
            std::mem::forget(vm);
            run_registry(RegistryCliArgs {
                action: RegistryCommands::Add {
                    from: id,
                    to: locked,
                },
            })
        }
    }
}

// ===========================================================================
// 10. Extended `jix store` helpers (`add`, `delete`, `sign`, `verify`, `prefetch-file`, `path-from-hash-part`, `optimise`)
// ===========================================================================

pub fn run_store_add(
    path: &Path,
    mode: &str,
    name: Option<&str>,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
) -> ExitCode {
    let recursive = match mode {
        "nar" | "recursive" => true,
        "flat" => false,
        other => {
            eprintln!("error: invalid --mode '{other}' (expected 'nar' or 'flat')");
            return ExitCode::FAILURE;
        }
    };
    let store_name = name
        .map(str::to_owned)
        .or_else(|| path.file_name().and_then(|s| s.to_str()).map(str::to_owned))
        .unwrap_or_else(|| "source".to_owned());

    let mut cfg = JixConfig::load();
    for (k, v) in cli_options {
        cfg.apply_option(k, v);
    }
    let mut client = match NixDaemonClient::connect_configured(store_override, &cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to connect to nix-daemon: {e}");
            return ExitCode::FAILURE;
        }
    };
    match client.add_path_to_store(&store_name, path, None, recursive) {
        Ok(sp) => {
            println!("{sp}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

pub fn run_store_delete(
    paths: &[String],
    ignore_liveness: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
) -> ExitCode {
    let mut cfg = JixConfig::load();
    for (k, v) in cli_options {
        cfg.apply_option(k, v);
    }
    let mut client = match NixDaemonClient::connect_configured(store_override, &cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to connect to nix-daemon: {e}");
            return ExitCode::FAILURE;
        }
    };
    match client.collect_garbage(
        GcAction::DeleteSpecific,
        paths,
        ignore_liveness,
        u64::MAX,
        true,
    ) {
        Ok((deleted, freed)) => {
            eprintln!(
                "{} store path(s) deleted, {} freed",
                deleted.len(),
                format_bytes_human(freed)
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

pub fn run_store_sign(
    key_file: &Path,
    paths: &[String],
    recursive: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
) -> ExitCode {
    let key_text = match std::fs::read_to_string(key_file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "error: cannot read signing key '{}': {e}",
                key_file.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let key = match NixSigningKey::parse(&key_text) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut cfg = JixConfig::load();
    for (k, v) in cli_options {
        cfg.apply_option(k, v);
    }
    let mut client = match NixDaemonClient::connect_configured(store_override, &cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to connect to nix-daemon: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut to_sign: Vec<PathInfo> = Vec::new();
    let mut seen = BTreeSet::new();
    for sp in paths {
        if recursive {
            match client.query_closure(sp) {
                Ok(cl) => {
                    for info in cl {
                        if seen.insert(info.store_path.clone()) {
                            to_sign.push(info);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            match client.query_path_info(sp) {
                Ok(Some(info)) => {
                    if seen.insert(info.store_path.clone()) {
                        to_sign.push(info);
                    }
                }
                Ok(None) => {
                    eprintln!("error: store path '{sp}' is not valid");
                    return ExitCode::FAILURE;
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    let mut signed = 0usize;
    for info in &to_sign {
        let mut refs = info.references.clone();
        refs.sort();
        let nar_b32 = hex_sha256_to_nix_base32(&info.nar_hash);
        let fp = format!(
            "1;{};{};{};{}",
            info.store_path,
            nar_b32,
            info.nar_size,
            refs.join(",")
        );
        let sig = key.sign_fingerprint(&fp);
        if let Err(e) = client.add_signatures(&info.store_path, &[sig]) {
            eprintln!(
                "error: failed to add signature for '{}': {e}",
                info.store_path
            );
            return ExitCode::FAILURE;
        }
        signed += 1;
    }
    eprintln!(
        "signed {signed} store path(s) with key '{}'",
        key.key_name()
    );
    ExitCode::SUCCESS
}

pub fn run_store_prefetch_file(
    url: &str,
    name: Option<&str>,
    expected_hash: Option<&str>,
    unpack: bool,
    json: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
) -> ExitCode {
    let fname = name
        .map(str::to_owned)
        .or_else(|| {
            url.split('?')
                .next()
                .and_then(|u| u.rsplit('/').next())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "source".to_owned());

    let tmp_root = std::env::temp_dir().join(format!("jix-prefetch-file-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    if let Err(e) = std::fs::create_dir_all(&tmp_root) {
        eprintln!("error: cannot create temp dir: {e}");
        return ExitCode::FAILURE;
    }
    let dl_path = tmp_root.join(&fname);
    if let Err(e) = jix_vm::http::get_to_file_retry(
        url,
        &[],
        &dl_path,
        Some(std::time::Duration::from_secs(300)),
        3,
    ) {
        let _ = std::fs::remove_dir_all(&tmp_root);
        eprintln!("error: failed to download '{url}': {e}");
        return ExitCode::FAILURE;
    }

    let upload_path = if unpack {
        let extract_dir = tmp_root.join("unpacked");
        let _ = std::fs::create_dir_all(&extract_dir);
        if let Err(e) = extract_archive_to_dir(url, &dl_path, &extract_dir) {
            let _ = std::fs::remove_dir_all(&tmp_root);
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        // Unwrap single top-level directory if present
        let mut entries = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&extract_dir) {
            for ent in rd.flatten() {
                if ent.file_name() != "pax_global_header" {
                    entries.push(ent.path());
                }
            }
        }
        if entries.len() == 1 && entries[0].is_dir() {
            entries.remove(0)
        } else {
            extract_dir
        }
    } else {
        dl_path.clone()
    };

    let actual_hex = if unpack {
        let mut nar = Vec::new();
        if let Err(e) = write_nar_filtered(&mut nar, &upload_path, None) {
            let _ = std::fs::remove_dir_all(&tmp_root);
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        sha256_hex(&nar)
    } else {
        match std::fs::read(&upload_path) {
            Ok(b) => sha256_hex(&b),
            Err(e) => {
                let _ = std::fs::remove_dir_all(&tmp_root);
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    if let Some(exp) = expected_hash {
        match normalize_fod_hash(exp, Some("sha256")) {
            Ok((_, exp_hex)) if exp_hex != actual_hex => {
                let _ = std::fs::remove_dir_all(&tmp_root);
                let got_sri =
                    convert_hash(&actual_hex, Some("sha256"), "sri").unwrap_or(actual_hex);
                eprintln!("error: hash mismatch for '{url}': expected {exp}, got {got_sri}");
                return ExitCode::FAILURE;
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&tmp_root);
                eprintln!("error: invalid --expected-hash '{exp}': {e}");
                return ExitCode::FAILURE;
            }
            _ => {}
        }
    }

    let mut cfg = JixConfig::load();
    for (k, v) in cli_options {
        cfg.apply_option(k, v);
    }
    let mut client = match NixDaemonClient::connect_configured(store_override, &cfg) {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp_root);
            eprintln!("error: failed to connect to nix-daemon: {e}");
            return ExitCode::FAILURE;
        }
    };

    let store_path = match client.add_path_to_store(&fname, &upload_path, None, unpack) {
        Ok(sp) => sp,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp_root);
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let _ = std::fs::remove_dir_all(&tmp_root);

    let sri = convert_hash(&actual_hex, Some("sha256"), "sri")
        .unwrap_or_else(|_| format!("sha256:{actual_hex}"));
    if json {
        println!(
            "{}",
            serde_json::json!({
                "hash": sri,
                "storePath": store_path,
            })
        );
    } else {
        eprintln!("Downloaded '{url}' to '{store_path}' (hash '{sri}').");
    }
    ExitCode::SUCCESS
}

pub fn run_store_path_from_hash_part(
    hash_part: &str,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
) -> ExitCode {
    let mut cfg = JixConfig::load();
    for (k, v) in cli_options {
        cfg.apply_option(k, v);
    }
    let mut client = match NixDaemonClient::connect_configured(store_override, &cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to connect to nix-daemon: {e}");
            return ExitCode::FAILURE;
        }
    };
    match client.query_path_from_hash_part(hash_part) {
        Ok(Some(sp)) => {
            println!("{sp}");
            ExitCode::SUCCESS
        }
        Ok(None) => {
            eprintln!("error: no store path found for hash part '{hash_part}'");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

pub fn run_store_optimise(
    store_override: Option<&str>,
    cli_options: &[(String, String)],
) -> ExitCode {
    let mut cfg = JixConfig::load();
    for (k, v) in cli_options {
        cfg.apply_option(k, v);
    }
    let mut client = match NixDaemonClient::connect_configured(store_override, &cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to connect to nix-daemon: {e}");
            return ExitCode::FAILURE;
        }
    };
    match client.optimise_store(true) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

struct Sha256StreamWriter {
    hasher: sha2::Sha256,
    bytes: u64,
}

impl Sha256StreamWriter {
    fn new() -> Self {
        use sha2::Digest as _;
        Self {
            hasher: sha2::Sha256::new(),
            bytes: 0,
        }
    }

    fn finish_hex(self) -> (String, u64) {
        use sha2::Digest as _;
        let digest = self.hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(hex, "{b:02x}");
        }
        (hex, self.bytes)
    }
}

impl io::Write for Sha256StreamWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        use sha2::Digest as _;
        self.hasher.update(buf);
        self.bytes += buf.len() as u64;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn load_trusted_public_keys(
    cfg: &JixConfig,
    extra_cli_keys: &[String],
) -> Result<Vec<NixPublicKey>, String> {
    let mut specs: Vec<String> = Vec::new();
    for setting in ["trusted-public-keys", "extra-trusted-public-keys"] {
        if let Some(val) = cfg.raw_nix_settings.get(setting) {
            specs.extend(val.split_whitespace().map(str::to_owned));
        }
    }
    for raw in extra_cli_keys {
        specs.extend(raw.split_whitespace().map(str::to_owned));
    }
    if specs.is_empty() {
        // Upstream Nix always trusts cache.nixos.org-1 by default if not overridden.
        specs.push("cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY=".to_owned());
    }
    let mut keys = Vec::new();
    let mut seen = BTreeSet::new();
    for spec in specs {
        if seen.insert(spec.clone()) {
            keys.push(NixPublicKey::parse(&spec)?);
        }
    }
    Ok(keys)
}

fn path_info_fingerprint(info: &PathInfo) -> String {
    let mut refs = info.references.clone();
    refs.sort();
    let nar_b32 = hex_sha256_to_nix_base32(&info.nar_hash);
    format!(
        "1;{};{};{};{}",
        info.store_path,
        nar_b32,
        info.nar_size,
        refs.join(",")
    )
}

fn count_valid_sigs(info: &PathInfo, trusted_keys: &[NixPublicKey]) -> usize {
    let fp = path_info_fingerprint(info);
    let mut matched_key_names = BTreeSet::new();
    for sig in &info.sigs {
        for key in trusted_keys {
            if key.verify_fingerprint(&fp, sig) {
                matched_key_names.insert(key.key_name().to_owned());
            }
        }
    }
    matched_key_names.len()
}

fn is_path_trusted(info: &PathInfo, trusted_keys: &[NixPublicKey], sigs_needed: usize) -> bool {
    let valid_sigs = count_valid_sigs(info, trusted_keys);
    if sigs_needed > 0 {
        valid_sigs >= sigs_needed
    } else {
        info.ultimate || valid_sigs >= 1
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_store_verify(
    paths: &[String],
    recursive: bool,
    sigs_needed: usize,
    trusted_public_keys: &[String],
    no_contents: bool,
    no_trust: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
) -> ExitCode {
    let mut cfg = JixConfig::load();
    for (k, v) in cli_options {
        cfg.apply_option(k, v);
    }
    let keys = if no_trust {
        Vec::new()
    } else {
        match load_trusted_public_keys(&cfg, trusted_public_keys) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    let mut client = match NixDaemonClient::connect_configured(store_override, &cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to connect to nix-daemon: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut targets: Vec<PathInfo> = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in paths {
        let Some(sp) = crate::resolve_local_store_path(raw) else {
            eprintln!("error: '{raw}' is not a valid local /nix/store path");
            return ExitCode::FAILURE;
        };
        if recursive {
            match client.query_closure(&sp) {
                Ok(list) => {
                    for info in list {
                        if seen.insert(info.store_path.clone()) {
                            targets.push(info);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else if seen.insert(sp.clone()) {
            match client.query_path_info(&sp) {
                Ok(Some(info)) => targets.push(info),
                Ok(None) => {
                    eprintln!("error: path '{sp}' is not valid in /nix/store");
                    return ExitCode::FAILURE;
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    use rayon::prelude::*;
    let results: Vec<(bool, bool, Vec<String>)> = targets
        .par_iter()
        .map(|info| {
            let mut is_corrupted = false;
            let mut is_untrusted = false;
            let mut errs = Vec::new();

            if !no_contents {
                let p = Path::new(&info.store_path);
                let mut hasher = Sha256StreamWriter::new();
                match write_nar_filtered(&mut hasher, p, None) {
                    Ok(()) => {
                        let (actual_hex, actual_size) = hasher.finish_hex();
                        let expected_hex = info
                            .nar_hash
                            .strip_prefix("sha256:")
                            .unwrap_or(&info.nar_hash);
                        if actual_hex != expected_hex || actual_size != info.nar_size {
                            is_corrupted = true;
                            errs.push(format!(
                                "path '{}' was modified! expected hash 'sha256:{}' ({} bytes), got 'sha256:{}' ({} bytes)",
                                info.store_path, expected_hex, info.nar_size, actual_hex, actual_size
                            ));
                        }
                    }
                    Err(e) => {
                        is_corrupted = true;
                        errs.push(format!("path '{}' could not be read: {e}", info.store_path));
                    }
                }
            }

            if !no_trust && !is_path_trusted(info, &keys, sigs_needed) {
                is_untrusted = true;
                let got_sigs = count_valid_sigs(info, &keys);
                if sigs_needed > 0 {
                    errs.push(format!(
                        "path '{}' is untrusted (valid signatures: {got_sigs}, required: {sigs_needed})",
                        info.store_path
                    ));
                } else {
                    errs.push(format!(
                        "path '{}' is untrusted (not locally built and has 0 valid signatures from trusted keys)",
                        info.store_path
                    ));
                }
            }

            (is_corrupted, is_untrusted, errs)
        })
        .collect();

    let mut untrusted = 0usize;
    let mut corrupted = 0usize;
    for (c, u, errs) in results {
        if c {
            corrupted += 1;
        }
        if u {
            untrusted += 1;
        }
        for msg in errs {
            eprintln!("{msg}");
        }
    }

    if corrupted > 0 || untrusted > 0 {
        eprintln!(
            "error: verification failed ({} checked, {corrupted} corrupted, {untrusted} untrusted)",
            targets.len()
        );
        ExitCode::FAILURE
    } else {
        eprintln!("✓ verified {} store path(s)", targets.len());
        ExitCode::SUCCESS
    }
}

// ===========================================================================
// 11. Extended `jix flake` helpers (`init`, `new`, `prefetch`, `prefetch-inputs`, `clone`, `metadata --json`, `show --json`)
// ===========================================================================

fn copy_template_tree(src: &Path, dst: &Path, overwrite: bool) -> Result<Vec<PathBuf>, String> {
    let mut created = Vec::new();
    std::fs::create_dir_all(dst)
        .map_err(|e| format!("cannot create directory '{}': {e}", dst.display()))?;
    let rd = std::fs::read_dir(src)
        .map_err(|e| format!("cannot read template directory '{}': {e}", src.display()))?;
    for entry in rd.flatten() {
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        let meta =
            std::fs::symlink_metadata(&sp).map_err(|e| format!("stat '{}': {e}", sp.display()))?;
        if meta.file_type().is_dir() {
            created.extend(copy_template_tree(&sp, &dp, overwrite)?);
        } else {
            if dp.exists() && !overwrite {
                eprintln!("warning: skipping existing file '{}'", dp.display());
                continue;
            }
            if meta.file_type().is_symlink() {
                #[cfg(unix)]
                {
                    let target = std::fs::read_link(&sp)
                        .map_err(|e| format!("readlink '{}': {e}", sp.display()))?;
                    let _ = std::fs::remove_file(&dp);
                    std::os::unix::fs::symlink(&target, &dp)
                        .map_err(|e| format!("symlink '{}': {e}", dp.display()))?;
                }
            } else {
                std::fs::copy(&sp, &dp)
                    .map_err(|e| format!("copy '{}' -> '{}': {e}", sp.display(), dp.display()))?;
                // Nix store files are read-only (0444/0555); make copied template files user-writable!
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    if let Ok(m) = std::fs::metadata(&dp) {
                        let mode = m.permissions().mode() | 0o200;
                        let _ =
                            std::fs::set_permissions(&dp, std::fs::Permissions::from_mode(mode));
                    }
                }
            }
            created.push(dp);
        }
    }
    Ok(created)
}

pub fn run_flake_template(
    template_ref: &str,
    dest_dir: &Path,
    is_new: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    if is_new && dest_dir.exists() {
        eprintln!(
            "error: destination '{}' already exists (use `jix flake init` inside an existing directory)",
            dest_dir.display()
        );
        return ExitCode::FAILURE;
    }

    let (flake_part, tmpl_name) = match template_ref.split_once('#') {
        Some((f, a)) => (
            if f.is_empty() { "templates" } else { f },
            if a.is_empty() { "default" } else { a },
        ),
        None => (template_ref, "default"),
    };

    let mut vm = Vm::new();
    crate::apply_cli_overrides_pairs(&mut vm, store_override, cli_options, cli_override_inputs);

    let flake_val = match eval_flake(&mut vm, flake_part, Span::default(), 0) {
        Ok(v) => v,
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, show_trace);
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };

    // Look up `templates.<tmpl_name>` (or legacy `defaultTemplate`)
    let tmpl_val = {
        let mut found = None;
        if let Ok(fv) = vm.force(flake_val)
            && let Some(aid) = fv.as_attrset()
        {
            let tmpls_sym = vm.interner.intern("templates");
            if let Some(tv) = vm.heap.attrset_get(aid, tmpls_sym)
                && let Ok(tv) = vm.force(tv)
                && let Some(taid) = tv.as_attrset()
            {
                let name_sym = vm.interner.intern(tmpl_name);
                if let Some(entry) = vm.heap.attrset_get(taid, name_sym) {
                    found = Some(entry);
                }
            }
            if found.is_none() && tmpl_name == "default" {
                let def_sym = vm.interner.intern("defaultTemplate");
                found = vm.heap.attrset_get(aid, def_sym);
            }
        }
        found
    };

    let Some(tv) = tmpl_val else {
        eprintln!("error: flake '{flake_part}' does not provide template '{tmpl_name}'");
        std::mem::forget(vm);
        return ExitCode::FAILURE;
    };

    let tv = match vm.force(tv) {
        Ok(v) => v,
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, show_trace);
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };
    let Some(taid) = tv.as_attrset() else {
        eprintln!("error: template '{tmpl_name}' is not an attribute set");
        std::mem::forget(vm);
        return ExitCode::FAILURE;
    };

    let path_sym = vm.interner.intern("path");
    let Some(pv) = vm.heap.attrset_get(taid, path_sym) else {
        eprintln!("error: template '{tmpl_name}' has no `path` attribute");
        std::mem::forget(vm);
        return ExitCode::FAILURE;
    };
    let src_path_str = match vm.force(pv) {
        Ok(v) => {
            if let Some((sid, _)) = vm.heap.get_string(v, &vm.interner) {
                vm.interner.resolve(sid).to_owned()
            } else if let Some(pid) = v.as_path() {
                vm.heap.path(pid).to_owned()
            } else {
                eprintln!("error: template '{tmpl_name}'.path must be a path or string");
                std::mem::forget(vm);
                return ExitCode::FAILURE;
            }
        }
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, show_trace);
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };
    let src_dir = vm
        .virtual_store_mounts
        .get(&src_path_str)
        .map(|m| m.host_root.clone())
        .unwrap_or_else(|| PathBuf::from(&src_path_str));

    let welcome_text = {
        let wsym = vm.interner.intern("welcomeText");
        vm.heap
            .attrset_get(taid, wsym)
            .and_then(|v| vm.force(v).ok())
            .and_then(|v| vm.heap.get_string(v, &vm.interner))
            .map(|(sid, _)| vm.interner.resolve(sid).to_owned())
    };

    match copy_template_tree(&src_dir, dest_dir, false) {
        Ok(files) => {
            for f in &files {
                eprintln!("wrote: {}", f.display());
            }
            if let Some(wt) = welcome_text {
                println!("\n{wt}");
            }
            std::mem::forget(vm);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::mem::forget(vm);
            ExitCode::FAILURE
        }
    }
}

pub fn run_flake_prefetch(
    flake_ref: &str,
    json: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    let mut vm = Vm::new();
    crate::apply_cli_overrides_pairs(&mut vm, store_override, cli_options, cli_override_inputs);
    let info = match resolve_flake_source(&mut vm, flake_ref, Span::default(), 0) {
        Ok(i) => i,
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, show_trace);
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };

    let store_path = info.path.to_string_lossy().into_owned();
    let hash = info.nar_hash.clone().unwrap_or_else(|| {
        let mut nar = Vec::new();
        if write_nar_filtered(&mut nar, &info.path, None).is_ok() {
            let hex = sha256_hex(&nar);
            convert_hash(&hex, Some("sha256"), "sri").unwrap_or(hex)
        } else {
            String::new()
        }
    });

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "hash": hash,
                "storePath": store_path,
                "originalUrl": info.original_ref,
                "lockedUrl": info.locked_url,
                "rev": info.rev,
                "lastModified": info.last_modified,
            }))
            .unwrap_or_default()
        );
    } else {
        eprintln!("Downloaded '{flake_ref}' to '{store_path}' (hash '{hash}').");
    }
    std::mem::forget(vm);
    ExitCode::SUCCESS
}

pub fn run_flake_prefetch_inputs(
    flake_ref: &str,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    let mut vm = Vm::new();
    crate::apply_cli_overrides_pairs(&mut vm, store_override, cli_options, cli_override_inputs);
    match inspect_flake_metadata(&mut vm, flake_ref) {
        Ok(meta) => {
            eprintln!(
                "Prefetched {} input(s) for '{}'",
                meta.inputs.len(),
                flake_ref
            );
            std::mem::forget(vm);
            ExitCode::SUCCESS
        }
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, show_trace);
            std::mem::forget(vm);
            ExitCode::FAILURE
        }
    }
}

pub fn run_flake_clone(
    flake_ref: &str,
    dest: &Path,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    if dest.exists() {
        eprintln!("error: destination '{}' already exists", dest.display());
        return ExitCode::FAILURE;
    }
    let mut vm = Vm::new();
    crate::apply_cli_overrides_pairs(&mut vm, store_override, cli_options, cli_override_inputs);
    let info = match resolve_flake_source(&mut vm, flake_ref, Span::default(), 0) {
        Ok(i) => i,
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, show_trace);
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };

    // If the resolved URL is a GitHub/GitLab/Git URL, clone via `git clone`; otherwise copy source tree.
    let git_url = info.locked_url.as_deref().and_then(|u| {
        if let Some(rest) = u.strip_prefix("github:") {
            let base = rest.split_once('?').map(|(b, _)| b).unwrap_or(rest);
            let mut segs = base.split('/');
            let (owner, repo) = (segs.next()?, segs.next()?);
            Some(format!("https://github.com/{owner}/{repo}.git"))
        } else if let Some(rest) = u.strip_prefix("gitlab:") {
            let base = rest.split_once('?').map(|(b, _)| b).unwrap_or(rest);
            let mut segs = base.split('/');
            let (owner, repo) = (segs.next()?, segs.next()?);
            Some(format!("https://gitlab.com/{owner}/{repo}.git"))
        } else {
            u.strip_prefix("git+")
                .map(|r| r.split_once('?').map(|(b, _)| b).unwrap_or(r).to_owned())
        }
    });

    if let Some(url) = git_url {
        let status = Command::new("git").args(["clone", &url]).arg(dest).status();
        std::mem::forget(vm);
        return match status {
            Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
            Err(e) => {
                eprintln!("error: failed to run `git clone`: {e}");
                ExitCode::FAILURE
            }
        };
    }

    match copy_template_tree(&info.path, dest, false) {
        Ok(_) => {
            std::mem::forget(vm);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::mem::forget(vm);
            ExitCode::FAILURE
        }
    }
}

/// Evaluate & run a flake `apps.<system>.<attr>` (`{ type = "app"; program = "..."; }`),
/// realizing any derivations referenced in `program`'s string context before executing!
/// Returns `Ok(Some(ExitCode))` if an app matched, or `Ok(None)` if the target should fall
/// back to standard derivation (`packages.<system>`) execution.
pub fn try_run_flake_app(
    vm: &mut Vm,
    target: &str,
    args: &[String],
    store_override: Option<&str>,
) -> Result<Option<ExitCode>, String> {
    let Some(inst) = parse_installable(target) else {
        return Ok(None);
    };
    let sys = detect_current_system();
    let app_attr = match inst.attr_path.as_deref() {
        None | Some("") => format!("apps.{sys}.default"),
        Some(a) if a.starts_with("apps.") => a.to_owned(),
        Some(a) => format!("apps.{sys}.{a}"),
    };
    let app_inst = jix_vm::Installable {
        flake_ref: inst.flake_ref,
        attr_path: Some(app_attr),
    };
    let Ok(val) = eval_installable(vm, &app_inst, false) else {
        return Ok(None);
    };
    let Ok(val) = vm.force(val) else {
        return Ok(None);
    };
    let Some(aid) = val.as_attrset() else {
        return Ok(None);
    };
    let type_sym = vm.interner.intern("type");
    let is_app = vm
        .heap
        .attrset_get(aid, type_sym)
        .and_then(|v| vm.force(v).ok())
        .and_then(|v| vm.heap.get_string(v, &vm.interner))
        .is_some_and(|(sid, _)| vm.interner.resolve(sid) == "app");
    if !is_app {
        return Ok(None);
    }

    let prog_sym = vm.interner.intern("program");
    let Some(pv) = vm.heap.attrset_get(aid, prog_sym) else {
        return Err("flake app attribute set is missing `program`".to_owned());
    };
    let pv = vm.force(pv).map_err(|e| e.to_string())?;
    let Some((sid, ctx_id)) = vm.heap.get_string(pv, &vm.interner) else {
        return Err("flake app `program` must be a string".to_owned());
    };
    let program = vm.interner.resolve(sid).to_owned();

    // Realize any derivations referenced in `program`'s string context!
    let mut build_targets: Vec<(String, String, String)> = Vec::new();
    for elem in vm.heap.contexts.get(ctx_id) {
        if let jix_value::ContextElement::DrvOutput { drv_path, output } = elem {
            let dp = vm.interner.resolve(*drv_path).to_owned();
            let out_name = vm.interner.resolve(*output).to_owned();
            let out_path = load_drv(vm, &dp)
                .ok()
                .and_then(|p| p.outputs.get(&out_name).map(|(op, _, _)| op.clone()))
                .unwrap_or_default();
            build_targets.push((dp, out_name, out_path));
        }
    }
    if !build_targets.is_empty() {
        build_derivations_with_store(vm, &build_targets, store_override, true)?;
    }

    match Command::new(&program).args(args).status() {
        Ok(st) => Ok(Some(ExitCode::from(st.code().unwrap_or(1) as u8))),
        Err(e) => Err(format!("failed to execute app '{program}': {e}")),
    }
}

/// Write an evaluated Nix string or nested attrset of strings/paths into `dest_dir`
/// (`jix eval --write-to <DIR>`).
pub fn write_eval_value_to_dir(
    vm: &mut Vm,
    val: jix_value::Value,
    dest: &Path,
) -> Result<(), jix_vm::EvalError> {
    let v = vm.force(val)?;
    if let Some((sid, _)) = vm.heap.get_string(v, &vm.interner) {
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                jix_vm::EvalError::runtime(
                    jix_vm::RuntimeErrorKind::IoError,
                    format!("cannot create '{}': {e}", parent.display()),
                    0,
                    jix_syntax::Span::default(),
                )
            })?;
        }
        std::fs::write(dest, vm.interner.resolve(sid).as_bytes()).map_err(|e| {
            jix_vm::EvalError::runtime(
                jix_vm::RuntimeErrorKind::IoError,
                format!("cannot write '{}': {e}", dest.display()),
                0,
                jix_syntax::Span::default(),
            )
        })?;
        return Ok(());
    }
    if let Some(aid) = v.as_attrset() {
        std::fs::create_dir_all(dest).map_err(|e| {
            jix_vm::EvalError::runtime(
                jix_vm::RuntimeErrorKind::IoError,
                format!("cannot create directory '{}': {e}", dest.display()),
                0,
                jix_syntax::Span::default(),
            )
        })?;
        let entries: Vec<(String, jix_value::Value)> = {
            let keys = vm.heap.attrset_keys(aid);
            let vals = vm.heap.attrset_values(aid);
            keys.iter()
                .zip(vals.iter())
                .map(|(&k, &v)| (vm.interner.resolve(k).to_owned(), v))
                .collect()
        };
        for (name, child) in entries {
            if name.is_empty() || name.contains('/') || name == "." || name == ".." {
                return Err(jix_vm::EvalError::runtime(
                    jix_vm::RuntimeErrorKind::Other,
                    format!("invalid filename '{name}' for `--write-to`"),
                    0,
                    jix_syntax::Span::default(),
                ));
            }
            write_eval_value_to_dir(vm, child, &dest.join(name))?;
        }
        return Ok(());
    }
    Err(jix_vm::EvalError::runtime(
        jix_vm::RuntimeErrorKind::TypeError,
        format!(
            "`--write-to` expects a string or nested attribute set of strings, got {}",
            v.type_name()
        ),
        0,
        jix_syntax::Span::default(),
    ))
}

/// Helper to make `to_nix_base32` available for tests / future callers without dead_code warnings.
#[allow(dead_code)]
pub fn format_store_hash_part(digest: &[u8]) -> String {
    to_nix_base32(digest)
}

// ===========================================================================
// Unit tests (strictly synthetic paths — zero real `/nix/store/` hashes!)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const SYNTH_PATH: &str = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-demo-1.0";
    const SYNTH_DEP: &str = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-lib-2.0";

    #[test]
    fn key_generate_and_convert_roundtrip() {
        let secret = generate_nix_secret_key("cache.test.local-1").unwrap();
        assert!(secret.starts_with("cache.test.local-1:"));
        let parsed = NixSigningKey::parse(&secret).unwrap();
        let pub_key = parsed.public_key_nix();
        assert!(pub_key.starts_with("cache.test.local-1:"));
        assert_ne!(secret, pub_key);
        assert!(generate_nix_secret_key("bad name").is_err());
        assert!(generate_nix_secret_key("bad:name").is_err());
    }

    #[test]
    fn nar_pack_parse_ls_and_cat_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("jix-nar-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("bin")).unwrap();
        std::fs::write(tmp.join("hello.txt"), b"hello nar\n").unwrap();
        std::fs::write(tmp.join("bin/tool"), b"#!/bin/sh\necho ok\n").unwrap();

        let mut nar_bytes = Vec::new();
        write_nar_filtered(&mut nar_bytes, &tmp, None).unwrap();

        let parsed = parse_nar(&mut &nar_bytes[..]).unwrap();
        match parsed.lookup("/hello.txt") {
            Some(NarNode::Regular { contents, .. }) => assert_eq!(contents, b"hello nar\n"),
            other => panic!("unexpected node: {other:?}"),
        }
        assert!(parsed.lookup("/bin/tool").is_some());
        let json = parsed.to_json();
        assert_eq!(json["type"], "directory");
        assert_eq!(json["entries"]["hello.txt"]["size"], 10);

        // Metadata-only NAR parse and direct FS walk must produce identical JSON without loading payloads!
        let meta_nar = parse_nar_metadata(&mut &nar_bytes[..]).unwrap();
        let meta_fs = walk_fs_metadata(&tmp).unwrap();
        assert_eq!(meta_nar.to_json(), json);
        assert_eq!(meta_fs.to_json(), json);
        match meta_nar.lookup("/hello.txt") {
            Some(NarNode::Regular { size, contents, .. }) => {
                assert_eq!(*size, 10);
                assert!(
                    contents.is_empty(),
                    "metadata mode must not buffer file bytes"
                );
            }
            other => panic!("unexpected meta node: {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn path_info_json_v1_and_v2_match_nix_schemas() {
        let info = PathInfo {
            store_path: SYNTH_PATH.to_owned(),
            deriver: format!("{SYNTH_PATH}.drv"),
            nar_hash: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
            references: vec![SYNTH_DEP.to_owned()],
            registration_time: 1_700_000_000,
            nar_size: 4096,
            ultimate: true,
            sigs: vec!["cache.test-1:AAAA".to_owned()],
            ca: "fixed:r:sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                .to_owned(),
        };

        let v1 = format_path_info_json_v1(std::slice::from_ref(&info));
        assert_eq!(v1[0]["path"], SYNTH_PATH);
        assert_eq!(v1[0]["narSize"], 4096);
        assert!(v1[0]["narHash"].as_str().unwrap().starts_with("sha256-"));

        let v2 = format_path_info_json_v2(&[info]);
        assert_eq!(v2["version"], 2);
        assert_eq!(v2["storeDir"], "/nix/store");
        let entry = &v2["info"]["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-demo-1.0"];
        assert_eq!(entry["ca"]["method"], "nar");
        assert_eq!(
            entry["references"][0],
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-lib-2.0"
        );
    }

    #[test]
    fn hash_algorithms_and_format_conversions_work() {
        let mut h = HashStreamWriter::new(HashAlgoArg::Sha256);
        h.write_all(b"").unwrap();
        let empty_sha256 = h.finish_hex();
        let sri = convert_hash(&empty_sha256, Some("sha256"), "sri").unwrap();
        assert_eq!(sri, "sha256-47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=");
        let b32 = convert_hash(&sri, None, "nix32").unwrap();
        assert_eq!(b32, "0mdqa9w1p6cmli6976v4wi0sw9r4p5prkj7lzfd1877wk11c9c73");

        let mut h512 = HashStreamWriter::new(HashAlgoArg::Sha512);
        h512.write_all(b"abc").unwrap();
        assert_eq!(h512.finish_hex().len(), 128);
    }

    #[test]
    fn write_eval_value_to_dir_writes_nested_attrset() {
        let tmp = std::env::temp_dir().join(format!("jix-write-to-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let mut vm = Vm::new();
        let val = vm
            .eval_str(r#"{ "a.txt" = "hello"; sub = { "b.txt" = "world"; }; }"#)
            .unwrap();
        write_eval_value_to_dir(&mut vm, val, &tmp).unwrap();
        assert_eq!(std::fs::read_to_string(tmp.join("a.txt")).unwrap(), "hello");
        assert_eq!(
            std::fs::read_to_string(tmp.join("sub/b.txt")).unwrap(),
            "world"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn fmt_l2_key_isolates_cwd_and_overrides() {
        let k1 = build_fmt_l2_key(
            Path::new("/tmp/repo-a"),
            ".#formatter.x86_64-linux",
            &[],
            &[],
        );
        let k2 = build_fmt_l2_key(
            Path::new("/tmp/repo-b"),
            ".#formatter.x86_64-linux",
            &[],
            &[],
        );
        let k3 = build_fmt_l2_key(
            Path::new("/tmp/repo-a"),
            ".#formatter.x86_64-linux",
            &[],
            &[("nixpkgs".to_owned(), "path:/tmp/np".to_owned())],
        );
        assert_ne!(k1, k2, "different cwd must produce distinct fmt L2 keys");
        assert_ne!(
            k1, k3,
            "different --override-input must produce distinct fmt L2 keys"
        );
    }

    #[test]
    fn store_verify_checks_ed25519_signatures_and_ultimate() {
        let sk = NixSigningKey::parse(
            "jix-verify-1:Ze29c9euOQEeGSMAcpVVEkLr7NcHQZmXNTDNwV5ZtoqNpA/PdMBDA7bdPyPZz2iz+65moXjYdjrenduHnjEiiA==",
        )
        .unwrap();
        let pk = NixPublicKey::parse(&sk.public_key_nix()).unwrap();

        let mut info = PathInfo {
            store_path: "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-verify-demo".to_owned(),
            deriver: String::new(),
            nar_hash: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
            references: vec![],
            registration_time: 0,
            nar_size: 128,
            ultimate: false,
            sigs: vec![],
            ca: String::new(),
        };

        let pks = [pk];

        // Unsigned non-ultimate path must fail trust check
        assert!(!is_path_trusted(&info, &pks, 0));

        // Locally built (`ultimate = true`) passes with sigs_needed == 0, fails with sigs_needed == 1
        info.ultimate = true;
        assert!(is_path_trusted(&info, &pks, 0));
        assert!(!is_path_trusted(&info, &pks, 1));

        // Valid signature passes with sigs_needed == 0 and sigs_needed == 1, fails with sigs_needed == 2
        info.ultimate = false;
        let fp = path_info_fingerprint(&info);
        info.sigs.push(sk.sign_fingerprint(&fp));
        assert!(is_path_trusted(&info, &pks, 0));
        assert!(is_path_trusted(&info, &pks, 1));
        assert!(!is_path_trusted(&info, &pks, 2));

        // Mutated nar_size invalidates the signature!
        info.nar_size = 129;
        assert!(!is_path_trusted(&info, &pks, 0));
    }
}
