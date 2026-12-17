//! Parallel binary cache puller (`jix pull --from <URI> [TARGETS...]`).
//!
//! Fetches missing store paths and their transitive runtime closures from remote or local
//! Nix binary caches in parallel using pooled in-process HTTP (`jix_vm::http` / `ureq`) or
//! direct filesystem reads (`file://`), verifies RFC 8032 Ed25519 `.narinfo` signatures
//! (`crate::push::ed25519`), decompresses `.nar.zst` (`ruzstd`), `.nar.gz` (`flate2`),
//! `.nar`, `.nar.xz`, and `.nar.bz2` payloads in parallel, verifies `NarHash` (SHA-256)
//! and `FileHash`, topologically orders dependencies before dependents, and streams the
//! verified closure into `nix-daemon` via `wopAddMultipleToStore (44)`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::Args;
use jix_vm::nar::{
    ParsedNarInfo, decompress_nar, extract_store_hash, parse_narinfo, verify_nar_sha256,
};
use jix_vm::{
    BatchStoreUploadItem, BuildProgressMode, JixConfig, NixDaemonClient, Vm, collect_drv_closure,
    detect_current_system, eval_installable, parse_drv_aterm, parse_installable, sha256_hex,
};
use rayon::prelude::*;
use serde::Serialize;

use crate::push::ed25519::NixPublicKey;
use crate::push::{
    AwsCredentials, CachixTarget, FileCacheTarget, S3Target, format_amz_date_utc, parse_cachix_uri,
    parse_file_cache_uri, parse_s3_uri, redact_uri_for_display, sign_aws_sigv4,
};

const EMPTY_SHA256_HEX: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// CLI arguments for `jix pull --from <URI> [TARGETS...]`.
#[derive(Args, Clone, Debug)]
#[allow(dead_code)]
pub struct PullArgs {
    /// Target(s): `/nix/store/...` paths, `.drv` files, flake installables (`.#pkg`), or `.nix` files
    pub targets: Vec<String>,

    /// Source binary cache URI (`https://...`, `http://...`, `file:///...`, `s3://...`, `cachix://<name>`; defaults to `$JIX_PULL_URI`)
    #[arg(long, value_name = "URI")]
    pub from: Option<String>,

    /// Evaluate and pull the entire devShell closure (supports flakes, `shell.nix`, and `default.nix`)
    #[arg(long)]
    pub dev: bool,

    /// Custom S3-compatible endpoint URL (e.g. Cloudflare R2, MinIO)
    #[arg(long, value_name = "URL")]
    pub endpoint: Option<String>,

    /// AWS S3 region (overrides URI `?region=`, `AWS_REGION`, and `~/.aws/config`)
    #[arg(long, value_name = "REGION")]
    pub region: Option<String>,

    /// Maximum concurrent `.narinfo` / NAR download & decompression workers (default: 8)
    #[arg(short = 'j', long, value_name = "N")]
    pub jobs: Option<usize>,

    /// Preview missing paths, download size, and signature verification without fetching NARs or writing to `/nix/store`
    #[arg(long)]
    pub dry_run: bool,

    /// Output structured machine-readable JSON summary
    #[arg(long)]
    pub json: bool,

    /// Opt-in skip Ed25519 `.narinfo` signature verification (also sets `dont_check_sigs` when uploading to `nix-daemon`)
    #[arg(long)]
    pub no_verify: bool,

    /// Additional Nix binary cache public keys (`<name>:<base64-pub>`); repeatable or whitespace-separated
    #[arg(long = "trusted-public-keys", value_name = "KEYS")]
    pub trusted_public_keys: Vec<String>,
}

/// Programmatic options controlling `jix pull`.
#[derive(Clone, Debug)]
pub struct PullOptions {
    pub from: String,
    pub endpoint: Option<String>,
    pub region: Option<String>,
    pub jobs: Option<usize>,
    pub dry_run: bool,
    pub json: bool,
    pub no_verify: bool,
    pub trusted_public_keys: Vec<String>,
    pub quiet: bool,
}

impl PullOptions {
    pub fn effective_jobs(&self, item_count: usize) -> usize {
        self.jobs.unwrap_or(8).clamp(1, 32).min(item_count.max(1))
    }
}

/// Resolved binary cache source backend for `jix pull`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PullSource {
    Http { base_url: String },
    File(FileCacheTarget),
    S3(S3Target),
    Cachix(CachixTarget),
}

impl PullSource {
    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::Http { .. } => "http",
            Self::File(_) => "file",
            Self::S3(_) => "s3",
            Self::Cachix(_) => "cachix",
        }
    }
}

/// Parse a `--from <URI>` binary cache source (`https://`, `http://`, `file://`, `s3://`, `cachix://`).
pub fn parse_pull_source(
    raw: &str,
    cli_endpoint: Option<&str>,
    cli_region: Option<&str>,
) -> Result<PullSource, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("source binary cache URI cannot be empty".to_owned());
    }
    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        let base_url = trimmed.trim_end_matches('/').to_owned();
        if base_url == "https://" || base_url == "http://" {
            return Err(format!("missing host in binary cache URI '{raw}'"));
        }
        Ok(PullSource::Http { base_url })
    } else if trimmed.starts_with("file://") {
        Ok(PullSource::File(parse_file_cache_uri(trimmed)?))
    } else if trimmed.starts_with("s3://") {
        Ok(PullSource::S3(parse_s3_uri(
            trimmed,
            cli_endpoint,
            cli_region,
        )?))
    } else if trimmed.starts_with("cachix://") {
        Ok(PullSource::Cachix(parse_cachix_uri(trimmed)?))
    } else {
        Err(format!(
            "unsupported --from URI '{raw}' (expected https://, http://, file:///, s3://, or cachix://)"
        ))
    }
}

/// Per-path summary emitted in `PullReport` (`--json` / `--dry-run`).
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct PulledPathEntry {
    pub store_path: String,
    pub compression: String,
    pub file_size: u64,
    pub nar_size: u64,
    pub nar_hash: String,
    pub verified_by: Option<String>,
}

/// Structured result returned by `jix pull`.
#[derive(Clone, Debug, Serialize)]
pub struct PullReport {
    pub dry_run: bool,
    pub backend: String,
    pub from: String,
    pub root_targets: Vec<String>,
    pub already_local: usize,
    pub missing_count: usize,
    pub pulled_count: usize,
    pub download_bytes: u64,
    pub nar_bytes: u64,
    pub signatures_verified: bool,
    pub elapsed_ms: f64,
    pub paths: Vec<PulledPathEntry>,
}

impl PullReport {
    pub fn format_human(&self) -> String {
        let mut out = String::new();
        if self.dry_run {
            let _ = writeln!(out, "jix pull --dry-run <- {}", self.from);
        } else {
            let _ = writeln!(out, "jix pull <- {}", self.from);
        }
        let _ = writeln!(out, "  backend:       {}", self.backend);
        let _ = writeln!(out, "  already_local: {}", self.already_local);
        if self.dry_run {
            let _ = writeln!(out, "  would_pull:    {} path(s)", self.missing_count);
        } else {
            let _ = writeln!(out, "  pulled:        {} path(s)", self.pulled_count);
        }
        let _ = writeln!(
            out,
            "  download_size: {}",
            format_bytes_human(self.download_bytes)
        );
        let _ = writeln!(
            out,
            "  unpacked_size: {}",
            format_bytes_human(self.nar_bytes)
        );
        let _ = writeln!(
            out,
            "  signatures:    {}",
            if self.signatures_verified {
                "verified"
            } else {
                "skipped (--no-verify)"
            }
        );
        let _ = writeln!(out, "  elapsed:       {:.1}ms", self.elapsed_ms);
        if self.dry_run && !self.paths.is_empty() {
            let limit = 20usize;
            for entry in self.paths.iter().take(limit) {
                let _ = writeln!(
                    out,
                    "    - {} ({} -> {}, {})",
                    entry.store_path,
                    format_bytes_human(entry.file_size),
                    format_bytes_human(entry.nar_size),
                    entry.compression,
                );
            }
            if self.paths.len() > limit {
                let _ = writeln!(out, "    ... and {} more path(s)", self.paths.len() - limit);
            }
        }
        out
    }

    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| format!("failed serializing pull JSON report: {e}"))
    }
}

/// Top-level CLI entry point intended to be wired into `Commands::Pull(pull::PullArgs)` in `main.rs`.
#[allow(dead_code)]
pub fn run_pull_cli(args: PullArgs, store_override: Option<&str>, global_quiet: bool) -> ExitCode {
    let cfg = JixConfig::load();
    let from_uri = match args.from.or_else(|| {
        std::env::var("JIX_PULL_URI")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    }) {
        Some(u) => u,
        None => {
            eprintln!(
                "error: no source binary cache URI specified (pass --from <URI> or set JIX_PULL_URI)"
            );
            return ExitCode::FAILURE;
        }
    };

    let env_quiet = std::env::var("JIX_QUIET")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let quiet =
        global_quiet || env_quiet || args.json || cfg.build_progress == BuildProgressMode::Quiet;

    let opts = PullOptions {
        from: from_uri,
        endpoint: args.endpoint,
        region: args.region,
        jobs: args.jobs,
        dry_run: args.dry_run,
        json: args.json,
        no_verify: args.no_verify,
        trusted_public_keys: args.trusted_public_keys,
        quiet,
    };

    let root_paths = match resolve_pull_targets(&args.targets, args.dev, &cfg) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    match run_pull(&opts, &root_paths, &cfg, store_override) {
        Ok(report) => {
            if opts.json {
                match report.to_json_pretty() {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                print!("{}", report.format_human());
            }
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

/// Resolve CLI targets (store paths, `.drv` files, flake installables, `.nix` files, or `--dev`)
/// into concrete root `/nix/store/<hash>-<name>` store paths without building them locally.
#[allow(dead_code)]
pub fn resolve_pull_targets(
    targets: &[String],
    dev: bool,
    cfg: &JixConfig,
) -> Result<Vec<String>, String> {
    let mut roots: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let push_unique = |roots: &mut Vec<String>, seen: &mut HashSet<String>, p: String| {
        if extract_store_hash(&p).is_some() && !p.ends_with(".drv") && seen.insert(p.clone()) {
            roots.push(p);
        }
    };

    if dev {
        let mut vm = Vm::new();
        vm.config = cfg.clone();
        let sys = cfg
            .system
            .clone()
            .unwrap_or_else(|| detect_current_system().to_owned());
        let val = if let Some(first) = targets.first() {
            if first.contains('#') {
                let inst = parse_installable(first)
                    .ok_or_else(|| format!("invalid flake installable '{first}'"))?;
                eval_installable(&mut vm, &inst, false).map_err(|e| format!("{e}"))?
            } else {
                let p = Path::new(first);
                if p.is_file() {
                    vm.eval_file(p).map_err(|e| format!("{e}"))?
                } else {
                    let spec = format!("{first}#devShells.{sys}.default");
                    let inst = parse_installable(&spec)
                        .ok_or_else(|| format!("invalid flake installable '{spec}'"))?;
                    eval_installable(&mut vm, &inst, false).map_err(|e| format!("{e}"))?
                }
            }
        } else if Path::new("flake.nix").is_file() {
            let spec = format!(".#devShells.{sys}.default");
            let inst = parse_installable(&spec)
                .ok_or_else(|| format!("invalid flake installable '{spec}'"))?;
            eval_installable(&mut vm, &inst, false).map_err(|e| format!("{e}"))?
        } else if Path::new("shell.nix").is_file() {
            vm.eval_file(Path::new("shell.nix"))
                .map_err(|e| format!("{e}"))?
        } else if Path::new("default.nix").is_file() {
            vm.eval_file(Path::new("default.nix"))
                .map_err(|e| format!("{e}"))?
        } else {
            return Err(
                "cannot resolve --dev target (no flake.nix, shell.nix, or default.nix found)"
                    .to_owned(),
            );
        };

        let drv_paths = extract_drv_paths_from_value(&mut vm, val)?;
        if drv_paths.is_empty() {
            return Err("devShell target did not evaluate to a derivation".to_owned());
        }
        // For a devShell derivation, pull all input derivation outputs in its closure!
        for drv in &drv_paths {
            for (dep_drv, out_path, _name) in collect_drv_closure(&vm, drv) {
                if dep_drv != *drv {
                    push_unique(&mut roots, &mut seen, out_path);
                }
            }
        }
        if roots.is_empty() {
            // Fallback: include the derivation's own outputs if it had no inputDrvs.
            for drv in &drv_paths {
                for (_dep_drv, out_path, _name) in collect_drv_closure(&vm, drv) {
                    push_unique(&mut roots, &mut seen, out_path);
                }
            }
        }
        return Ok(roots);
    }

    if targets.is_empty() {
        return Err(
            "no pull targets specified (pass /nix/store/... paths, flake targets like .#default, or --dev)"
                .to_owned(),
        );
    }

    let mut eval_targets: Vec<&str> = Vec::new();
    for t in targets {
        if extract_store_hash(t).is_some() {
            if t.ends_with(".drv") {
                let aterm = std::fs::read_to_string(t)
                    .map_err(|e| format!("failed reading derivation '{t}': {e}"))?;
                let parsed = parse_drv_aterm(&aterm)
                    .map_err(|e| format!("failed parsing derivation '{t}': {e}"))?;
                for (out_path, _, _) in parsed.outputs.values() {
                    push_unique(&mut roots, &mut seen, out_path.clone());
                }
            } else {
                push_unique(&mut roots, &mut seen, t.clone());
            }
        } else {
            eval_targets.push(t.as_str());
        }
    }

    if !eval_targets.is_empty() {
        let mut vm = Vm::new();
        vm.config = cfg.clone();
        for target in eval_targets {
            let p = Path::new(target);
            let val = if !target.contains('#') && p.is_file() {
                vm.eval_file(p).map_err(|e| format!("{e}"))?
            } else {
                let inst = parse_installable(target)
                    .ok_or_else(|| format!("invalid flake installable '{target}'"))?;
                eval_installable(&mut vm, &inst, true).map_err(|e| format!("{e}"))?
            };
            let outs = extract_out_paths_from_value(&mut vm, val)?;
            if outs.is_empty() {
                return Err(format!(
                    "target '{target}' did not evaluate to a derivation or store path"
                ));
            }
            for out_path in outs {
                push_unique(&mut roots, &mut seen, out_path);
            }
        }
    }

    if roots.is_empty() {
        return Err("no valid /nix/store paths resolved from pull targets".to_owned());
    }
    Ok(roots)
}

fn extract_drv_paths_from_value(vm: &mut Vm, val: jix_value::Value) -> Result<Vec<String>, String> {
    let v = vm.force(val).map_err(|e| format!("{e}"))?;
    let mut out = Vec::new();
    if let Some(aid) = v.as_attrset() {
        let drv_sym = vm.interner.intern("drvPath");
        if let Some(dv) = vm.heap.attrset_get(aid, drv_sym) {
            let fv = vm.force(dv).map_err(|e| format!("{e}"))?;
            if let Some((s, _)) = vm.heap.get_str(fv, &vm.interner) {
                out.push(s.to_owned());
            }
        }
    } else if let Some(lid) = v.as_list() {
        let items = vm.heap.list(lid).to_vec();
        for item in items {
            out.extend(extract_drv_paths_from_value(vm, item)?);
        }
    }
    Ok(out)
}

fn extract_out_paths_from_value(vm: &mut Vm, val: jix_value::Value) -> Result<Vec<String>, String> {
    let v = vm.force(val).map_err(|e| format!("{e}"))?;
    let mut out = Vec::new();
    if let Some((s, _)) = vm.heap.get_str(v, &vm.interner) {
        if extract_store_hash(s).is_some() {
            out.push(s.to_owned());
        }
    } else if let Some(aid) = v.as_attrset() {
        let out_sym = vm.interner.intern("outPath");
        if let Some(ov) = vm.heap.attrset_get(aid, out_sym) {
            let fv = vm.force(ov).map_err(|e| format!("{e}"))?;
            if let Some((s, _)) = vm.heap.get_str(fv, &vm.interner) {
                out.push(s.to_owned());
            }
        }
    } else if let Some(lid) = v.as_list() {
        let items = vm.heap.list(lid).to_vec();
        for item in items {
            out.extend(extract_out_paths_from_value(vm, item)?);
        }
    }
    Ok(out)
}

/// Parse all trusted public keys from CLI `--trusted-public-keys` plus `nix.conf` / `NIX_CONFIG`.
pub fn load_trusted_public_keys(
    cli_keys: &[String],
    cfg: &JixConfig,
) -> Result<Vec<NixPublicKey>, String> {
    let mut raw_specs: Vec<String> = Vec::new();
    for spec in cfg.effective_trusted_public_keys() {
        for tok in spec.split_whitespace() {
            if !tok.is_empty() && !raw_specs.iter().any(|k| k == tok) {
                raw_specs.push(tok.to_owned());
            }
        }
    }
    for spec in cli_keys {
        for tok in spec.split_whitespace() {
            if !tok.is_empty() && !raw_specs.iter().any(|k| k == tok) {
                raw_specs.push(tok.to_owned());
            }
        }
    }
    let mut parsed = Vec::with_capacity(raw_specs.len());
    for spec in &raw_specs {
        parsed.push(NixPublicKey::parse(spec)?);
    }
    Ok(parsed)
}

/// Verify a `.narinfo` against `trusted_keys`. Returns `Ok(key_name)` for the first trusted key
/// whose Ed25519 signature over `narinfo.fingerprint()` is valid, or an explanatory error.
pub fn verify_narinfo_signatures(
    narinfo: &ParsedNarInfo,
    trusted_keys: &[NixPublicKey],
) -> Result<String, String> {
    let fingerprint = narinfo.fingerprint();
    for sig in &narinfo.sigs {
        for key in trusted_keys {
            if key.verify_fingerprint(&fingerprint, sig) {
                return Ok(key.key_name().to_owned());
            }
        }
    }
    let present_keys: Vec<&str> = narinfo
        .sigs
        .iter()
        .filter_map(|s| s.split_once(':').map(|(k, _)| k))
        .collect();
    let trusted_names: Vec<&str> = trusted_keys.iter().map(NixPublicKey::key_name).collect();
    if present_keys.is_empty() {
        Err(format!(
            "unsigned store path '{}' (pass --no-verify to allow unsigned paths)",
            narinfo.store_path
        ))
    } else {
        Err(format!(
            "signature verification failed for '{}': signed by [{}], trusted keys [{}]",
            narinfo.store_path,
            present_keys.join(", "),
            trusted_names.join(", "),
        ))
    }
}

/// Topologically sort store paths so that every dependency appears BEFORE its dependents
/// (required by `nix-daemon` `wopAddMultipleToStore`). Self-references and mutual cycles are
/// broken deterministically.
pub fn topo_sort_narinfos(infos: &[ParsedNarInfo]) -> Vec<usize> {
    let mut index_by_path: HashMap<&str, usize> = HashMap::with_capacity(infos.len());
    for (idx, info) in infos.iter().enumerate() {
        index_by_path.insert(info.store_path.as_str(), idx);
    }

    // Kahn's algorithm with deterministic BTreeSet tie-breaking:
    // Edge `dep -> dependent` (so `dep` has lower in-degree and comes first).
    let mut in_degree = vec![0usize; infos.len()];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); infos.len()];

    for (idx, info) in infos.iter().enumerate() {
        let mut seen_deps: HashSet<usize> = HashSet::new();
        for ref_path in &info.references {
            if let Some(&dep_idx) = index_by_path.get(ref_path.as_str())
                && dep_idx != idx
                && seen_deps.insert(dep_idx)
            {
                dependents[dep_idx].push(idx);
                in_degree[idx] += 1;
            }
        }
    }

    let mut ready: BTreeSet<usize> = BTreeSet::new();
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.insert(idx);
        }
    }

    let mut order = Vec::with_capacity(infos.len());
    let mut emitted = vec![false; infos.len()];
    while let Some(cur) = ready.pop_first() {
        emitted[cur] = true;
        order.push(cur);
        for &next in &dependents[cur] {
            in_degree[next] = in_degree[next].saturating_sub(1);
            if in_degree[next] == 0 && !emitted[next] {
                ready.insert(next);
            }
        }
    }

    // Break any residual mutual reference cycles deterministically.
    if order.len() < infos.len() {
        for (idx, &was_emitted) in emitted.iter().enumerate() {
            if !was_emitted {
                order.push(idx);
            }
        }
    }
    order
}

struct PullBackend {
    source: PullSource,
    agent: jix_vm::http::Agent,
    s3_creds: Option<AwsCredentials>,
    cachix_token: Option<String>,
}

impl PullBackend {
    fn new(source: PullSource) -> Result<Self, String> {
        let agent =
            jix_vm::http::agent_with_timeout(Duration::from_secs(15), Duration::from_secs(180));
        let s3_creds = match &source {
            PullSource::S3(s3) => AwsCredentials::resolve(s3.profile.as_deref()).ok(),
            _ => None,
        };
        let cachix_token = match &source {
            PullSource::Cachix(_) => std::env::var("CACHIX_AUTH_TOKEN")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
            _ => None,
        };
        Ok(Self {
            source,
            agent,
            s3_creds,
            cachix_token,
        })
    }

    fn fetch_rel(&self, rel: &str) -> Result<Vec<u8>, String> {
        let rel = rel.trim_start_matches('/');
        if rel.split('/').any(|seg| seg == "..") {
            return Err(format!("invalid relative binary cache path '{rel}'"));
        }
        match &self.source {
            PullSource::File(fc) => {
                let full = fc.root.join(rel);
                std::fs::read(&full)
                    .map_err(|e| format!("failed reading '{}': {e}", full.display()))
            }
            PullSource::Http { base_url } => {
                let url = format!("{base_url}/{rel}");
                self.http_get_retry(&url, &[])
            }
            PullSource::Cachix(cx) => {
                let url = format!("https://{}.cachix.org/{rel}", cx.cache_name);
                if let Some(ref tok) = self.cachix_token {
                    let auth = format!("Bearer {tok}");
                    self.http_get_retry(&url, &[("Authorization", auth.as_str())])
                } else {
                    self.http_get_retry(&url, &[])
                }
            }
            PullSource::S3(s3) => {
                let key = s3.object_key(rel);
                let (url, host, canonical_uri) = s3.object_url_parts(&key)?;
                if let Some(ref creds) = self.s3_creds {
                    let secs = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let (amz_date, _) = format_amz_date_utc(secs);
                    let sig = sign_aws_sigv4(
                        "GET",
                        &host,
                        &canonical_uri,
                        "",
                        &s3.region,
                        "s3",
                        creds,
                        &amz_date,
                        EMPTY_SHA256_HEX,
                    );
                    let mut headers: Vec<(&str, &str)> = vec![
                        ("Host", host.as_str()),
                        ("x-amz-date", sig.amz_date.as_str()),
                        ("x-amz-content-sha256", sig.payload_sha256.as_str()),
                        ("Authorization", sig.authorization.as_str()),
                    ];
                    if let Some(ref tok) = creds.session_token {
                        headers.push(("x-amz-security-token", tok.as_str()));
                    }
                    self.http_get_retry(&url, &headers)
                } else {
                    // Public S3 bucket fallback (unsigned GET)
                    self.http_get_retry(&url, &[])
                }
            }
        }
    }

    fn http_get_retry(&self, url: &str, headers: &[(&str, &str)]) -> Result<Vec<u8>, String> {
        let mut last_err = String::new();
        for attempt in 0..=2u32 {
            if attempt > 0 {
                std::thread::sleep(Duration::from_millis(250 * (1u64 << (attempt - 1))));
            }
            match jix_vm::http::get_bytes_with_agent(&self.agent, url, headers, None) {
                Ok(resp) if (200..300).contains(&resp.status) => return Ok(resp.body),
                Ok(resp) => {
                    let retryable = matches!(resp.status, 408 | 429 | 500 | 502 | 503 | 504);
                    last_err = format!("HTTP {} fetching '{url}'", resp.status);
                    if !retryable {
                        return Err(last_err);
                    }
                }
                Err(e) => {
                    last_err = format!("HTTP error fetching '{url}': {e}");
                }
            }
        }
        Err(last_err)
    }
}

/// Verified, downloaded, and decompressed store object ready for `nix-daemon` batch upload.
#[derive(Clone, Debug)]
pub struct FetchedPullItem {
    pub narinfo: ParsedNarInfo,
    #[allow(dead_code)]
    pub verified_by: Option<String>,
    pub compressed_size: u64,
    pub nar: Vec<u8>,
}

impl FetchedPullItem {
    pub fn into_batch_upload_item(self) -> BatchStoreUploadItem {
        BatchStoreUploadItem {
            store_path: self.narinfo.store_path,
            deriver: self.narinfo.deriver.unwrap_or_default(),
            references: self.narinfo.references,
            registration_time: 0,
            ultimate: false,
            sigs: self.narinfo.sigs,
            nar: self.nar,
            nar_hash_hex: self.narinfo.nar_hash_hex,
            ca: self.narinfo.ca.unwrap_or_default(),
        }
    }
}

/// Discover, verify, and (unless `dry_run`) download & decompress the full missing closure
/// for `root_paths` from `opts.from`, without requiring a live `nix-daemon` when `is_valid_fn`
/// supplies local store validity.
pub fn fetch_closure_from_cache<F>(
    opts: &PullOptions,
    root_paths: &[String],
    cfg: &JixConfig,
    mut is_valid_batch: F,
) -> Result<(PullReport, Vec<FetchedPullItem>), String>
where
    F: FnMut(&[String]) -> HashSet<String>,
{
    let t0 = Instant::now();
    if root_paths.is_empty() {
        return Err("no store paths specified to pull".to_owned());
    }
    for p in root_paths {
        if extract_store_hash(p).is_none() {
            return Err(format!("invalid /nix/store path '{p}'"));
        }
    }

    let source = parse_pull_source(&opts.from, opts.endpoint.as_deref(), opts.region.as_deref())?;
    let backend_name = source.backend_name().to_owned();
    let display_from = redact_uri_for_display(&opts.from);
    let trusted_keys = if opts.no_verify {
        Vec::new()
    } else {
        load_trusted_public_keys(&opts.trusted_public_keys, cfg)?
    };
    let backend = PullBackend::new(source)?;

    // Phase 1: Parallel BFS `.narinfo` closure discovery (skipping anything already valid locally).
    let mut dedup_roots: Vec<String> = Vec::new();
    let mut visited: HashSet<String> = HashSet::new();
    for r in root_paths {
        if visited.insert(r.clone()) {
            dedup_roots.push(r.clone());
        }
    }

    let initial_valid = is_valid_batch(&dedup_roots);
    let mut already_local = initial_valid.len();
    let mut frontier: Vec<String> = dedup_roots
        .iter()
        .filter(|p| !initial_valid.contains(p.as_str()))
        .cloned()
        .collect();

    let mut discovered: BTreeMap<String, (ParsedNarInfo, Option<String>)> = BTreeMap::new();

    if !opts.quiet && !frontier.is_empty() {
        log_progress(&format!(
            "jix pull: querying .narinfo metadata from {display_from}..."
        ));
    }

    while !frontier.is_empty() {
        let jobs = opts.effective_jobs(frontier.len());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(jobs)
            .build()
            .map_err(|e| format!("failed creating pull worker pool: {e}"))?;

        type WaveEntry = (String, ParsedNarInfo, Option<String>);
        let wave_results: Vec<Result<WaveEntry, String>> = pool.install(|| {
            frontier
                .par_iter()
                .map(|store_path| {
                    let hash = extract_store_hash(store_path)
                        .ok_or_else(|| format!("invalid store path '{store_path}'"))?;
                    let raw = backend.fetch_rel(&format!("{hash}.narinfo"))?;
                    let text = String::from_utf8(raw).map_err(|e| {
                        format!("invalid UTF-8 in {hash}.narinfo for '{store_path}': {e}")
                    })?;
                    let info = parse_narinfo(&text)
                        .map_err(|e| format!("malformed {hash}.narinfo for '{store_path}': {e}"))?;
                    if info.store_path != *store_path {
                        return Err(format!(
                            ".narinfo StorePath mismatch: requested '{store_path}', got '{}'",
                            info.store_path
                        ));
                    }
                    let verified_by = if opts.no_verify {
                        None
                    } else {
                        Some(verify_narinfo_signatures(&info, &trusted_keys)?)
                    };
                    Ok((store_path.clone(), info, verified_by))
                })
                .collect()
        });

        let mut next_candidates: Vec<String> = Vec::new();
        for res in wave_results {
            let (sp, info, verified_by) = res?;
            for r in &info.references {
                if r != &sp && visited.insert(r.clone()) {
                    next_candidates.push(r.clone());
                }
            }
            discovered.insert(sp, (info, verified_by));
        }

        if next_candidates.is_empty() {
            frontier.clear();
        } else {
            let valid_refs = is_valid_batch(&next_candidates);
            already_local += valid_refs.len();
            frontier = next_candidates
                .into_iter()
                .filter(|p| !valid_refs.contains(p.as_str()))
                .collect();
        }
    }

    // Topologically order all missing paths (dependencies before dependents).
    let raw_list: Vec<(ParsedNarInfo, Option<String>)> = discovered.into_values().collect();
    let infos_only: Vec<ParsedNarInfo> = raw_list.iter().map(|(i, _)| i.clone()).collect();
    let order = topo_sort_narinfos(&infos_only);
    let ordered: Vec<(ParsedNarInfo, Option<String>)> =
        order.into_iter().map(|idx| raw_list[idx].clone()).collect();

    let total_download_est: u64 = ordered
        .iter()
        .map(|(info, _)| info.file_size.unwrap_or(info.nar_size))
        .sum();
    let total_nar_bytes: u64 = ordered.iter().map(|(info, _)| info.nar_size).sum();

    let entries: Vec<PulledPathEntry> = ordered
        .iter()
        .map(|(info, vby)| PulledPathEntry {
            store_path: info.store_path.clone(),
            compression: info.compression.clone(),
            file_size: info.file_size.unwrap_or(info.nar_size),
            nar_size: info.nar_size,
            nar_hash: format!("sha256:{}", info.nar_hash_nix32),
            verified_by: vby.clone(),
        })
        .collect();

    if opts.dry_run || ordered.is_empty() {
        let report = PullReport {
            dry_run: opts.dry_run,
            backend: backend_name,
            from: display_from,
            root_targets: dedup_roots,
            already_local,
            missing_count: ordered.len(),
            pulled_count: 0,
            download_bytes: total_download_est,
            nar_bytes: total_nar_bytes,
            signatures_verified: !opts.no_verify,
            elapsed_ms: (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
            paths: entries,
        };
        return Ok((report, Vec::new()));
    }

    // Phase 2: Parallel NAR download, decompression, and SHA-256 verification.
    let total_missing = ordered.len();
    let done_count = AtomicUsize::new(0);
    let downloaded_bytes = AtomicU64::new(0);
    let quiet = opts.quiet;
    let jobs = opts.effective_jobs(total_missing);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .map_err(|e| format!("failed creating pull download pool: {e}"))?;

    if !quiet {
        log_progress(&format!(
            "jix pull: downloading {total_missing} missing path(s) ({}, {jobs} workers)...",
            format_bytes_human(total_download_est)
        ));
    }

    let fetched_results: Vec<Result<FetchedPullItem, String>> = pool.install(|| {
        ordered
            .into_par_iter()
            .map(|(info, verified_by)| {
                let compressed = backend.fetch_rel(&info.url).map_err(|e| {
                    format!("failed downloading '{}' ({}): {e}", info.store_path, info.url)
                })?;
                let compressed_size = compressed.len() as u64;
                if let Some(exp_file_size) = info.file_size
                    && compressed_size != exp_file_size
                {
                    return Err(format!(
                        "FileSize mismatch for '{}': expected {exp_file_size} bytes, got {compressed_size} bytes",
                        info.store_path
                    ));
                }
                if let Some(ref exp_file_hex) = info.file_hash_hex {
                    let actual_file_hex = sha256_hex(&compressed);
                    if !actual_file_hex.eq_ignore_ascii_case(exp_file_hex) {
                        return Err(format!(
                            "FileHash mismatch for '{}': expected {exp_file_hex}, got {actual_file_hex}",
                            info.store_path
                        ));
                    }
                }
                let nar = decompress_nar(&info.compression, &compressed).map_err(|e| {
                    format!(
                        "failed decompressing '{}' ({}): {e}",
                        info.store_path, info.compression
                    )
                })?;
                verify_nar_sha256(&nar, &info.nar_hash_hex, Some(info.nar_size)).map_err(|e| {
                    format!("NarHash verification failed for '{}': {e}", info.store_path)
                })?;

                let n = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                let bytes_so_far =
                    downloaded_bytes.fetch_add(compressed_size, Ordering::Relaxed) + compressed_size;
                if !quiet {
                    let short_name = info
                        .store_path
                        .strip_prefix("/nix/store/")
                        .and_then(|r| r.get(33..))
                        .unwrap_or(&info.store_path);
                    log_progress(&format!(
                        "jix pull: [{n}/{total_missing}] ↓ {short_name} ({}, total {})",
                        format_bytes_human(compressed_size),
                        format_bytes_human(bytes_so_far),
                    ));
                }

                Ok(FetchedPullItem {
                    narinfo: info,
                    verified_by,
                    compressed_size,
                    nar,
                })
            })
            .collect()
    });

    let mut items: Vec<FetchedPullItem> = Vec::with_capacity(total_missing);
    let mut actual_download_bytes = 0u64;
    for res in fetched_results {
        let item = res?;
        actual_download_bytes += item.compressed_size;
        items.push(item);
    }

    let report = PullReport {
        dry_run: false,
        backend: backend_name,
        from: display_from,
        root_targets: dedup_roots,
        already_local,
        missing_count: items.len(),
        pulled_count: items.len(),
        download_bytes: actual_download_bytes,
        nar_bytes: total_nar_bytes,
        signatures_verified: !opts.no_verify,
        elapsed_ms: (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
        paths: entries,
    };
    Ok((report, items))
}

/// Pull missing paths for `root_paths` from `opts.from` into local `nix-daemon` via
/// `wopAddMultipleToStore (44)`.
pub fn run_pull(
    opts: &PullOptions,
    root_paths: &[String],
    cfg: &JixConfig,
    store_override: Option<&str>,
) -> Result<PullReport, String> {
    let t0 = Instant::now();
    let mut daemon = NixDaemonClient::connect_configured(store_override, cfg).ok();

    let (mut report, fetched_items) = fetch_closure_from_cache(opts, root_paths, cfg, |paths| {
        if let Some(ref mut client) = daemon
            && let Ok(valid) = client.query_valid_paths(paths)
        {
            return valid;
        }
        paths
            .iter()
            .filter(|p| Path::new(p.as_str()).exists())
            .cloned()
            .collect()
    })?;

    if opts.dry_run || fetched_items.is_empty() {
        report.elapsed_ms = (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0;
        return Ok(report);
    }

    let mut client = match daemon {
        Some(c) => c,
        None => NixDaemonClient::connect_configured(store_override, cfg)?,
    };

    if !opts.quiet {
        log_progress(&format!(
            "jix pull: registering {} path(s) in nix-daemon...",
            fetched_items.len()
        ));
    }

    // Stream into `nix-daemon` in bounded-memory batches (~64 MiB uncompressed per batch)
    // preserving strict topological dependency order.
    const MAX_BATCH_BYTES: usize = 64 * 1024 * 1024;
    let mut batch: Vec<BatchStoreUploadItem> = Vec::new();
    let mut batch_bytes = 0usize;
    let mut queue: VecDeque<FetchedPullItem> = fetched_items.into();

    while let Some(item) = queue.pop_front() {
        let item_len = item.nar.len();
        if !batch.is_empty() && batch_bytes + item_len > MAX_BATCH_BYTES {
            client.add_multiple_to_store_with_opts(&batch, opts.no_verify)?;
            batch.clear();
            batch_bytes = 0;
        }
        batch_bytes += item_len;
        batch.push(item.into_batch_upload_item());
    }
    if !batch.is_empty() {
        client.add_multiple_to_store_with_opts(&batch, opts.no_verify)?;
    }

    report.elapsed_ms = (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0;
    Ok(report)
}

fn log_progress(msg: &str) {
    let mut stderr = io::stderr().lock();
    let _ = writeln!(stderr, "{msg}");
    let _ = stderr.flush();
}

fn format_bytes_human(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::push::ed25519::NixSigningKey;
    use crate::push::{
        NarInfo, PushCompression, PushOptions, PushProgressMode, format_narinfo,
        push_store_paths_with_options, sign_narinfo,
    };
    use std::io::Read as _;
    use std::net::TcpListener;
    use std::path::PathBuf;

    const TEST_SECRET_KEY: &str = "jix-test-1:Ze29c9euOQEeGSMAcpVVEkLr7NcHQZmXNTDNwV5ZtoqNpA/PdMBDA7bdPyPZz2iz+65moXjYdjrenduHnjEiiA==";
    const TEST_PUBLIC_KEY: &str = "jix-test-1:jaQPz3TAQwO23T8j2c9os/uuZqF42HY63p3bh54xIog=";
    const WRONG_PUBLIC_KEY: &str = "other-key-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY=";

    fn compress_zstd_or_none(data: &[u8]) -> (Vec<u8>, PushCompression) {
        let mut child = match std::process::Command::new("zstd")
            .args(["-c", "-q", "-3"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => return (data.to_vec(), PushCompression::None),
        };
        let mut stdin = child.stdin.take().unwrap();
        let data_owned = data.to_vec();
        let writer = std::thread::spawn(move || {
            let _ = stdin.write_all(&data_owned);
        });
        let output = child.wait_with_output().unwrap();
        let _ = writer.join();
        if output.status.success() {
            (output.stdout, PushCompression::Zstd)
        } else {
            (data.to_vec(), PushCompression::None)
        }
    }

    fn write_cache_entry(
        cache_root: &Path,
        payload_dir: &Path,
        name: &str,
        references: Vec<String>,
        compression: PushCompression,
        signing_key: Option<&NixSigningKey>,
    ) -> (String, Vec<u8>) {
        std::fs::create_dir_all(cache_root.join("nar")).unwrap();
        let mut nar_bytes = Vec::new();
        jix_vm::write_nar_filtered(&mut nar_bytes, payload_dir, None).unwrap();
        let nar_hex = sha256_hex(&nar_bytes);
        let nar_nix32 = jix_vm::convert_hash(&nar_hex, Some("sha256"), "nix32").unwrap();
        let store_path = format!(
            "/nix/store/{}-{name}",
            &jix_vm::convert_hash(
                &sha256_hex(format!("source:sha256:{nar_hex}:/nix/store:{name}").as_bytes()),
                Some("sha256"),
                "nix32"
            )
            .unwrap()[..32]
        );
        let store_hash = extract_store_hash(&store_path).unwrap().to_owned();

        let (compressed, actual_comp) = match compression {
            PushCompression::Zstd => compress_zstd_or_none(&nar_bytes),
            PushCompression::None => (nar_bytes.clone(), PushCompression::None),
            PushCompression::Xz => (nar_bytes.clone(), PushCompression::None),
        };
        let file_hex = sha256_hex(&compressed);
        let file_nix32 = jix_vm::convert_hash(&file_hex, Some("sha256"), "nix32").unwrap();
        let rel_url = format!("nar/{file_nix32}.{}", actual_comp.file_ext());
        std::fs::write(cache_root.join(&rel_url), &compressed).unwrap();

        let mut ni = NarInfo {
            store_path: store_path.clone(),
            url: rel_url,
            compression: actual_comp,
            file_hash_nix32: file_nix32,
            file_size: compressed.len() as u64,
            nar_hash_nix32: nar_nix32,
            nar_size: nar_bytes.len() as u64,
            references,
            deriver: None,
            sig: None,
        };
        if let Some(key) = signing_key {
            ni.sig = Some(sign_narinfo(&ni, key));
        }
        let body = format_narinfo(&ni);
        std::fs::write(cache_root.join(format!("{store_hash}.narinfo")), body).unwrap();
        (store_path, nar_bytes)
    }

    #[test]
    fn parse_pull_source_supports_all_uri_schemes() {
        assert_eq!(
            parse_pull_source("https://cache.nixos.org/", None, None).unwrap(),
            PullSource::Http {
                base_url: "https://cache.nixos.org".to_owned()
            }
        );
        assert_eq!(
            parse_pull_source("http://127.0.0.1:8080", None, None).unwrap(),
            PullSource::Http {
                base_url: "http://127.0.0.1:8080".to_owned()
            }
        );
        match parse_pull_source("file:///tmp/my-cache", None, None).unwrap() {
            PullSource::File(fc) => assert_eq!(fc.root, PathBuf::from("/tmp/my-cache")),
            other => panic!("expected File, got {other:?}"),
        }
        match parse_pull_source(
            "s3://nix-cache/prod?endpoint=https://acct.r2.cloudflarestorage.com&region=auto&profile=r2",
            None,
            None,
        )
        .unwrap()
        {
            PullSource::S3(s3) => {
                assert_eq!(s3.bucket, "nix-cache");
                assert_eq!(s3.prefix, "prod");
                assert_eq!(
                    s3.endpoint.as_deref(),
                    Some("https://acct.r2.cloudflarestorage.com")
                );
                assert_eq!(s3.region, "auto");
                assert_eq!(s3.profile.as_deref(), Some("r2"));
            }
            other => panic!("expected S3, got {other:?}"),
        }
        match parse_pull_source("cachix://nix-community", None, None).unwrap() {
            PullSource::Cachix(cx) => assert_eq!(cx.cache_name, "nix-community"),
            other => panic!("expected Cachix, got {other:?}"),
        }
        assert!(parse_pull_source("ftp://example.com", None, None).is_err());
        assert!(parse_pull_source("", None, None).is_err());
    }

    #[test]
    fn pull_file_cache_zstd_ed25519_verification_dry_run_json_and_tamper_rejection() {
        let tmp = std::env::temp_dir().join(format!("jix-pull-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let cache_root = tmp.join("cache");
        let dep_dir = tmp.join("dep-src");
        let root_dir = tmp.join("root-src");
        std::fs::create_dir_all(&dep_dir).unwrap();
        std::fs::create_dir_all(&root_dir).unwrap();
        std::fs::write(dep_dir.join("lib.txt"), "shared library bytes\n").unwrap();
        std::fs::write(root_dir.join("app.txt"), "application binary bytes\n").unwrap();

        let key = NixSigningKey::parse(TEST_SECRET_KEY).unwrap();
        let (dep_path, dep_nar) = write_cache_entry(
            &cache_root,
            &dep_dir,
            "dep-lib",
            vec![],
            PushCompression::Zstd,
            Some(&key),
        );
        let (root_path, root_nar) = write_cache_entry(
            &cache_root,
            &root_dir,
            "my-app",
            vec![dep_path.clone()],
            PushCompression::Zstd,
            Some(&key),
        );

        let cfg = JixConfig {
            trusted_public_keys: vec![TEST_PUBLIC_KEY.to_owned()],
            ..Default::default()
        };

        // 1. `--dry-run --json` discovers transitive closure (`root -> dep`) without fetching NARs.
        let dry_opts = PullOptions {
            from: format!("file://{}", cache_root.display()),
            endpoint: None,
            region: None,
            jobs: Some(4),
            dry_run: true,
            json: true,
            no_verify: false,
            trusted_public_keys: vec![],
            quiet: true,
        };
        let (dry_report, dry_items) =
            fetch_closure_from_cache(&dry_opts, std::slice::from_ref(&root_path), &cfg, |_| {
                HashSet::new()
            })
            .unwrap();
        assert!(dry_items.is_empty(), "dry-run must not download NARs");
        assert!(dry_report.dry_run);
        assert_eq!(dry_report.backend, "file");
        assert_eq!(dry_report.missing_count, 2);
        assert_eq!(dry_report.already_local, 0);
        assert!(dry_report.signatures_verified);
        // Dependency must be ordered strictly before dependent!
        assert_eq!(dry_report.paths[0].store_path, dep_path);
        assert_eq!(dry_report.paths[1].store_path, root_path);
        assert_eq!(
            dry_report.paths[0].verified_by.as_deref(),
            Some("jix-test-1")
        );
        let json_str = dry_report.to_json_pretty().unwrap();
        let parsed_json: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed_json["dry_run"], true);
        assert_eq!(parsed_json["missing_count"], 2);
        assert_eq!(parsed_json["paths"][0]["store_path"], dep_path);
        assert_eq!(parsed_json["paths"][1]["store_path"], root_path);

        // 2. Full parallel pull: downloads, decompresses `.nar.zst`, verifies Ed25519 + NarHash!
        let mut pull_opts = dry_opts.clone();
        pull_opts.dry_run = false;
        let (pull_report, fetched) =
            fetch_closure_from_cache(&pull_opts, std::slice::from_ref(&root_path), &cfg, |_| {
                HashSet::new()
            })
            .unwrap();
        assert_eq!(pull_report.pulled_count, 2);
        assert_eq!(fetched.len(), 2);
        assert_eq!(fetched[0].narinfo.store_path, dep_path);
        assert_eq!(fetched[0].nar, dep_nar);
        assert_eq!(fetched[1].narinfo.store_path, root_path);
        assert_eq!(fetched[1].nar, root_nar);

        // 3. When `dep_path` is already local, only `root_path` is fetched!
        let (partial_report, partial_items) = fetch_closure_from_cache(
            &pull_opts,
            std::slice::from_ref(&root_path),
            &cfg,
            |paths| paths.iter().filter(|p| **p == dep_path).cloned().collect(),
        )
        .unwrap();
        assert_eq!(partial_report.already_local, 1);
        assert_eq!(partial_report.pulled_count, 1);
        assert_eq!(partial_items.len(), 1);
        assert_eq!(partial_items[0].narinfo.store_path, root_path);

        // 4. Untrusted public key MUST reject the signed `.narinfo`!
        let bad_cfg = JixConfig {
            trusted_public_keys: vec![WRONG_PUBLIC_KEY.to_owned()],
            ..Default::default()
        };
        let sig_err = fetch_closure_from_cache(
            &pull_opts,
            std::slice::from_ref(&root_path),
            &bad_cfg,
            |_| HashSet::new(),
        )
        .unwrap_err();
        assert!(
            sig_err.contains("signature verification failed"),
            "unexpected sig error: {sig_err}"
        );

        // 5. `--trusted-public-keys` CLI override makes verification succeed even if nix.conf lacks it!
        let mut cli_key_opts = pull_opts.clone();
        cli_key_opts.trusted_public_keys = vec![TEST_PUBLIC_KEY.to_owned()];
        let (ok_report, _) = fetch_closure_from_cache(
            &cli_key_opts,
            std::slice::from_ref(&root_path),
            &bad_cfg,
            |_| HashSet::new(),
        )
        .unwrap();
        assert_eq!(ok_report.pulled_count, 2);

        // 6. `--no-verify` skips Ed25519 signature check while STILL enforcing NarHash!
        let mut noverify_opts = pull_opts.clone();
        noverify_opts.no_verify = true;
        let (nv_report, _) = fetch_closure_from_cache(
            &noverify_opts,
            std::slice::from_ref(&root_path),
            &bad_cfg,
            |_| HashSet::new(),
        )
        .unwrap();
        assert!(!nv_report.signatures_verified);
        assert_eq!(nv_report.pulled_count, 2);

        // 7. Tampering with the NAR file on disk MUST fail integrity verification!
        let dep_hash = extract_store_hash(&dep_path).unwrap();
        let dep_ni_text =
            std::fs::read_to_string(cache_root.join(format!("{dep_hash}.narinfo"))).unwrap();
        let dep_ni = parse_narinfo(&dep_ni_text).unwrap();
        let mut tampered = std::fs::read(cache_root.join(&dep_ni.url)).unwrap();
        tampered[0] ^= 0xff;
        std::fs::write(cache_root.join(&dep_ni.url), &tampered).unwrap();
        let hash_err = fetch_closure_from_cache(
            &noverify_opts,
            std::slice::from_ref(&root_path),
            &cfg,
            |_| HashSet::new(),
        )
        .unwrap_err();
        assert!(
            hash_err.contains("FileHash mismatch")
                || hash_err.contains("NarHash")
                || hash_err.contains("decompressing"),
            "expected tamper error, got: {hash_err}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn pull_roundtrip_from_crate_push_file_cache_and_http_cache() {
        let tmp = std::env::temp_dir().join(format!("jix-pull-http-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let cache_root = tmp.join("cache");

        // If a real `/nix/store` path exists locally (e.g. from the Rust/Nix toolchain), push it
        // into a local `file://` binary cache using `crate::push::push_store_paths_with_options`
        // with Ed25519 signing + Zstd, then pull & verify it via `pull.rs`!
        let key_file = tmp.join("signing.sec");
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(&key_file, TEST_SECRET_KEY).unwrap();

        if let Ok(entries) = std::fs::read_dir("/nix/store")
            && let Some(sample_store_path) = entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .find(|p| {
                    p.is_file()
                        && p.metadata().map(|m| m.len() < 16 * 1024).unwrap_or(false)
                        && p.to_str().is_some_and(|s| extract_store_hash(s).is_some())
                })
                .and_then(|p| p.to_str().map(str::to_owned))
        {
            let push_opts = PushOptions {
                to: format!("file://{}", cache_root.display()),
                include_deps: false,
                endpoint: None,
                region: None,
                compression: Some(PushCompression::Zstd),
                secret_key_file: Some(key_file.clone()),
                dry_run: false,
                progress: PushProgressMode::None,
                json: false,
                no_truncate: false,
                jobs: Some(2),
            };
            let cfg = JixConfig::default();
            let push_summary = push_store_paths_with_options(
                std::slice::from_ref(&sample_store_path),
                &push_opts,
                &cfg,
            )
            .unwrap();
            assert!(push_summary.contains("uploaded:"), "{push_summary}");

            let pull_opts = PullOptions {
                from: format!("file://{}", cache_root.display()),
                endpoint: None,
                region: None,
                jobs: Some(2),
                dry_run: false,
                json: false,
                no_verify: false,
                trusted_public_keys: vec![TEST_PUBLIC_KEY.to_owned()],
                quiet: true,
            };
            let (rep, items) = fetch_closure_from_cache(
                &pull_opts,
                std::slice::from_ref(&sample_store_path),
                &cfg,
                |paths| {
                    // Since we pushed only `sample_store_path` (`include_deps: false`), treat
                    // any transitive references as already valid locally.
                    paths
                        .iter()
                        .filter(|p| **p != sample_store_path)
                        .cloned()
                        .collect()
                },
            )
            .unwrap();
            assert_eq!(rep.pulled_count, 1);
            assert_eq!(items.len(), 1);
            assert_eq!(items[0].narinfo.store_path, sample_store_path);
            assert_eq!(items[0].verified_by.as_deref(), Some("jix-test-1"));
        }

        // Also verify parallel HTTP binary cache pull over a real local `TcpListener`!
        let http_cache = tmp.join("http-cache");
        let payload_dir = tmp.join("http-payload");
        std::fs::create_dir_all(&payload_dir).unwrap();
        std::fs::write(payload_dir.join("data.txt"), "over-the-wire HTTP NAR\n").unwrap();
        let key = NixSigningKey::parse(TEST_SECRET_KEY).unwrap();
        let (http_sp, expected_nar) = write_cache_entry(
            &http_cache,
            &payload_dir,
            "http-pkg",
            vec![],
            PushCompression::None,
            Some(&key),
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let serve_root = http_cache.clone();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/")
                    .trim_start_matches('/');
                let file_path = serve_root.join(path);
                if let Ok(body) = std::fs::read(&file_path) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    stream.write_all(hdr.as_bytes()).unwrap();
                    stream.write_all(&body).unwrap();
                } else {
                    stream
                        .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .unwrap();
                }
            }
        });

        let http_opts = PullOptions {
            from: format!("http://{addr}"),
            endpoint: None,
            region: None,
            jobs: Some(2),
            dry_run: false,
            json: false,
            no_verify: false,
            trusted_public_keys: vec![TEST_PUBLIC_KEY.to_owned()],
            quiet: true,
        };
        let cfg = JixConfig::default();
        let (http_rep, http_items) =
            fetch_closure_from_cache(&http_opts, std::slice::from_ref(&http_sp), &cfg, |_| {
                HashSet::new()
            })
            .unwrap();
        server.join().unwrap();

        assert_eq!(http_rep.backend, "http");
        assert_eq!(http_rep.pulled_count, 1);
        assert_eq!(http_items[0].nar, expected_nar);
        assert_eq!(http_items[0].verified_by.as_deref(), Some("jix-test-1"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
