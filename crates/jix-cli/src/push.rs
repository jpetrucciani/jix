//! Parallel binary cache / remote Nix store push (`jix push`).
//!
//! Supports four destination families:
//! - Local / remote Nix daemon (`ssh-ng://...`, `unix://...`, `daemon`) via framed `wopAddToStore`
//! - S3-compatible object stores (`s3://<bucket>[/<prefix>]`, including AWS S3, Cloudflare R2,
//!   and MinIO via `--endpoint <URL>`) using pure-Rust NAR serialization, `zstd`/`xz`/uncompressed
//!   compression, `.narinfo` generation, native RFC 8032 Ed25519 `.narinfo` signing (`sha2`),
//!   AWS SigV4 signing (`sha2`), and `curl` HEAD/PUT
//! - Cachix binary caches (`cachix://<cache-name>`) via the Cachix HTTP API + `CACHIX_AUTH_TOKEN`

#[path = "ed25519.rs"]
pub mod ed25519;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::ValueEnum;
use jix_vm::{
    BatchStoreUploadItem, JixConfig, NixDaemonClient, PathInfo, Vm, collect_drv_closure, load_drv,
    write_nar_filtered,
};
use parking_lot::Mutex;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use self::ed25519::NixSigningKey;

const NIX_B32_CHARS: &[u8; 32] = b"0123456789abcdfghijklmnpqrsvwxyz";

/// Compression algorithm for binary cache NAR uploads (`s3://` and `cachix://`).
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PushCompression {
    #[default]
    Zstd,
    Xz,
    None,
}

impl PushCompression {
    pub fn as_narinfo_str(self) -> &'static str {
        match self {
            Self::Zstd => "zstd",
            Self::Xz => "xz",
            Self::None => "none",
        }
    }

    pub fn file_ext(self) -> &'static str {
        match self {
            Self::Zstd => "nar.zst",
            Self::Xz => "nar.xz",
            Self::None => "nar",
        }
    }
}

/// Progress output mode for `jix push` (`--progress=auto|tty|plain|json|none`).
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PushProgressMode {
    #[default]
    Auto,
    Tty,
    Plain,
    Json,
    None,
}

/// Options controlling `jix push` across Nix daemon, S3, file://, and Cachix targets.
#[derive(Clone, Debug)]
pub struct PushOptions {
    pub to: String,
    pub include_deps: bool,
    pub endpoint: Option<String>,
    pub region: Option<String>,
    /// Explicit CLI compression override (`None` defers to URI `?compression=...` or `Zstd`).
    pub compression: Option<PushCompression>,
    pub secret_key_file: Option<PathBuf>,
    pub dry_run: bool,
    pub progress: PushProgressMode,
    pub json: bool,
    pub no_truncate: bool,
    pub jobs: Option<usize>,
}

impl PushOptions {
    pub fn for_daemon(to: String, include_deps: bool) -> Self {
        Self {
            to,
            include_deps,
            endpoint: None,
            region: None,
            compression: None,
            secret_key_file: None,
            dry_run: false,
            progress: PushProgressMode::Auto,
            json: false,
            no_truncate: false,
            jobs: None,
        }
    }

    pub fn effective_jobs(&self, item_count: usize) -> usize {
        self.jobs.unwrap_or(4).clamp(1, 32).min(item_count.max(1))
    }

    pub fn effective_compression(&self, uri_default: Option<PushCompression>) -> PushCompression {
        self.compression
            .or(uri_default)
            .unwrap_or(PushCompression::Zstd)
    }

    /// Resolve Ed25519 signing secret key path in precedence order:
    /// 1. `--secret-key-file` CLI flag
    /// 2. `JIX_PUSH_SECRET_KEY_FILE` environment variable
    /// 3. URI `?secret-key=...` query parameter
    pub fn effective_secret_key_file(&self, uri_default: Option<&Path>) -> Option<PathBuf> {
        if let Some(ref p) = self.secret_key_file {
            return Some(p.clone());
        }
        if let Ok(env_path) = std::env::var("JIX_PUSH_SECRET_KEY_FILE") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
        uri_default.map(Path::to_path_buf)
    }
}

/// Redact sensitive query parameters (such as `secret-key=...`, `token=...`,
/// `aws-secret-access-key=...`) from a destination URI before printing to logs or JSON.
pub fn redact_uri_for_display(raw: &str) -> String {
    let Some((base, query)) = raw.split_once('?') else {
        return raw.to_owned();
    };
    let redacted: Vec<String> = query
        .split('&')
        .map(|part| {
            if let Some((k, _v)) = part.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if matches!(
                    kl.as_str(),
                    "secret-key"
                        | "secret_key"
                        | "aws-secret-access-key"
                        | "secret-access-key"
                        | "token"
                        | "access-token"
                        | "password"
                        | "auth"
                ) {
                    return format!("{k}=***");
                }
            }
            part.to_owned()
        })
        .collect();
    format!("{base}?{}", redacted.join("&"))
}

/// Parsed `file:///path/to/cache` local binary cache destination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileCacheTarget {
    pub root: PathBuf,
    pub secret_key_file: Option<PathBuf>,
    pub compression: Option<PushCompression>,
}

/// Parsed `s3://<bucket>[/<prefix>]` binary cache destination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3Target {
    pub bucket: String,
    pub prefix: String,
    pub region: String,
    pub endpoint: Option<String>,
    pub profile: Option<String>,
    pub secret_key_file: Option<PathBuf>,
    pub compression: Option<PushCompression>,
}

impl S3Target {
    /// Join a cache-relative object key (`<hash>.narinfo`, `nar/<hash>.nar.zst`) with optional prefix.
    pub fn object_key(&self, rel: &str) -> String {
        let rel = rel.trim_start_matches('/');
        if self.prefix.is_empty() {
            rel.to_owned()
        } else {
            format!("{}/{rel}", self.prefix)
        }
    }

    /// Build `(full_url, host_header, canonical_uri)` for an S3 object key.
    ///
    /// Uses path-style addressing when a custom `--endpoint` is configured (Cloudflare R2, MinIO,
    /// custom S3 gateways) and virtual-hosted style for standard AWS S3.
    pub fn object_url_parts(&self, key: &str) -> Result<(String, String, String), String> {
        let encoded_key = aws_uri_encode_path(key);
        if let Some(ref ep) = self.endpoint {
            let trimmed = ep.trim().trim_end_matches('/');
            let (scheme, rest) = trimmed.split_once("://").ok_or_else(|| {
                format!("invalid --endpoint URL '{ep}' (expected http:// or https://)")
            })?;
            let (host, base_path) = match rest.split_once('/') {
                Some((h, p)) => (h.to_owned(), p.trim_matches('/').to_owned()),
                None => (rest.to_owned(), String::new()),
            };
            if host.is_empty() {
                return Err(format!("missing host in --endpoint URL '{ep}'"));
            }
            let enc_bucket = aws_uri_encode_segment(&self.bucket);
            let canonical_uri = if base_path.is_empty() {
                format!("/{enc_bucket}/{encoded_key}")
            } else {
                format!(
                    "/{}/{enc_bucket}/{encoded_key}",
                    aws_uri_encode_path(&base_path)
                )
            };
            let url = format!("{scheme}://{host}{canonical_uri}");
            Ok((url, host, canonical_uri))
        } else {
            let host = format!("{}.s3.{}.amazonaws.com", self.bucket, self.region);
            let canonical_uri = format!("/{encoded_key}");
            let url = format!("https://{host}{canonical_uri}");
            Ok((url, host, canonical_uri))
        }
    }
}

/// Parsed `cachix://<cache-name>` binary cache destination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachixTarget {
    pub cache_name: String,
    pub api_base: String,
}

/// Resolved push destination family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PushTarget {
    NixDaemon(String),
    S3(S3Target),
    FileCache(FileCacheTarget),
    Cachix(CachixTarget),
}

fn percent_decode_query(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_compression_str(raw: &str) -> Result<PushCompression, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "zstd" => Ok(PushCompression::Zstd),
        "xz" => Ok(PushCompression::Xz),
        "none" => Ok(PushCompression::None),
        other => Err(format!(
            "unsupported S3 compression '{other}' (expected 'zstd', 'xz', or 'none')"
        )),
    }
}

/// Parse an `s3://<bucket>[/<prefix>][?region=...&endpoint=...&profile=...&secret-key=...&compression=...]` URI.
///
/// Matches upstream Nix (`nix copy --to s3://...`) & `nixcache` (`POG_URI`) conventions for both
/// AWS S3 and S3-compatible stores like Cloudflare R2 and MinIO.
pub fn parse_s3_uri(
    raw: &str,
    cli_endpoint: Option<&str>,
    cli_region: Option<&str>,
) -> Result<S3Target, String> {
    let rest = raw
        .trim()
        .strip_prefix("s3://")
        .ok_or_else(|| format!("not an s3:// URI: '{raw}'"))?;
    let (path_part, query_part) = rest.split_once('?').unwrap_or((rest, ""));
    let path_part = path_part.trim_start_matches('/');
    let (bucket, prefix) = match path_part.split_once('/') {
        Some((b, p)) => (b.trim(), p.trim_matches('/')),
        None => (path_part.trim(), ""),
    };
    if bucket.is_empty() || bucket.chars().any(char::is_whitespace) {
        return Err(format!("invalid S3 bucket name in '{raw}'"));
    }

    let mut query_region: Option<String> = None;
    let mut query_endpoint: Option<String> = None;
    let mut query_scheme: Option<String> = None;
    let mut query_profile: Option<String> = None;
    let mut query_secret_key: Option<PathBuf> = None;
    let mut query_compression: Option<PushCompression> = None;

    for kv in query_part.split('&').filter(|s| !s.is_empty()) {
        if let Some((k, raw_v)) = kv.split_once('=') {
            let v = percent_decode_query(raw_v);
            let v = v.trim();
            if v.is_empty() {
                continue;
            }
            match k {
                "region" => query_region = Some(v.to_owned()),
                "endpoint" => query_endpoint = Some(v.to_owned()),
                "scheme" => query_scheme = Some(v.to_owned()),
                "profile" => query_profile = Some(v.to_owned()),
                "secret-key" => query_secret_key = Some(PathBuf::from(v)),
                "compression" => query_compression = Some(parse_compression_str(v)?),
                _ => {}
            }
        }
    }

    let scheme = query_scheme.as_deref().unwrap_or("https");
    let endpoint = cli_endpoint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(query_endpoint)
        .map(|ep| {
            if ep.contains("://") {
                ep
            } else {
                format!("{scheme}://{ep}")
            }
        });

    let region = cli_region
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(query_region)
        .or_else(|| {
            std::env::var("AWS_REGION")
                .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| read_aws_config_region(query_profile.as_deref()))
        .unwrap_or_else(|| "us-east-1".to_owned());

    Ok(S3Target {
        bucket: bucket.to_owned(),
        prefix: prefix.to_owned(),
        region,
        endpoint,
        profile: query_profile,
        secret_key_file: query_secret_key,
        compression: query_compression,
    })
}

/// Parse a `cachix://<cache-name>` URI.
pub fn parse_cachix_uri(raw: &str) -> Result<CachixTarget, String> {
    let rest = raw
        .trim()
        .strip_prefix("cachix://")
        .ok_or_else(|| format!("not a cachix:// URI: '{raw}'"))?;
    let name = rest.trim_matches('/');
    if name.is_empty()
        || name.contains('/')
        || name.chars().any(char::is_whitespace)
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!(
            "invalid Cachix cache name in '{raw}' (expected 'cachix://<cache-name>')"
        ));
    }
    Ok(CachixTarget {
        cache_name: name.to_owned(),
        api_base: "https://cachix.org".to_owned(),
    })
}

/// Parse a `file:///path/to/cache[?compression=zstd|xz|none&secret-key=/path/to/key]` URI.
pub fn parse_file_cache_uri(raw: &str) -> Result<FileCacheTarget, String> {
    let rest = raw
        .trim()
        .strip_prefix("file://")
        .ok_or_else(|| format!("not a file:// URI: '{raw}'"))?;
    let (raw_path, query_part) = rest.split_once('?').unwrap_or((rest, ""));
    let decoded_path = percent_decode_query(raw_path);
    let path_str = decoded_path
        .strip_prefix("localhost")
        .unwrap_or(&decoded_path)
        .trim();
    if path_str.is_empty() {
        return Err(format!("missing directory path in '{raw}'"));
    }

    let mut secret_key_file: Option<PathBuf> = None;
    let mut compression: Option<PushCompression> = None;
    for kv in query_part.split('&').filter(|s| !s.is_empty()) {
        if let Some((k, raw_v)) = kv.split_once('=') {
            let v = percent_decode_query(raw_v);
            let v = v.trim();
            if v.is_empty() {
                continue;
            }
            match k {
                "secret-key" => secret_key_file = Some(PathBuf::from(v)),
                "compression" => compression = Some(parse_compression_str(v)?),
                _ => {}
            }
        }
    }

    Ok(FileCacheTarget {
        root: PathBuf::from(path_str),
        secret_key_file,
        compression,
    })
}

/// Classify a `--to` URI into `S3`, `FileCache`, `Cachix`, or `NixDaemon`.
pub fn parse_push_target(opts: &PushOptions) -> Result<PushTarget, String> {
    let trimmed = opts.to.trim();
    if trimmed.starts_with("s3://") {
        Ok(PushTarget::S3(parse_s3_uri(
            trimmed,
            opts.endpoint.as_deref(),
            opts.region.as_deref(),
        )?))
    } else if trimmed.starts_with("file://") {
        Ok(PushTarget::FileCache(parse_file_cache_uri(trimmed)?))
    } else if trimmed.starts_with("cachix://") {
        Ok(PushTarget::Cachix(parse_cachix_uri(trimmed)?))
    } else {
        Ok(PushTarget::NixDaemon(trimmed.to_owned()))
    }
}

/// Push a derivation's outputs (and optionally its full closure) using `opts`.
pub fn run_push(vm: &Vm, root_drv: &str, opts: &PushOptions) -> Result<String, String> {
    let targets = collect_push_targets(vm, root_drv, opts.include_deps)?;
    if targets.is_empty() {
        return Err(format!("derivation '{root_drv}' has no output store paths"));
    }
    let paths: Vec<String> = targets.into_iter().map(|(p, _)| p).collect();
    push_store_paths_with_options(&paths, opts, &vm.config)
}

/// Push one or more already-realized local `/nix/store/...` root paths (e.g. `./result`,
/// `./result-*`, or a `jix build --dev` closure manifest) and optionally their full runtime
/// closures via `NixDaemonClient::query_closure`.
pub fn run_push_store_roots(
    roots: &[String],
    opts: &PushOptions,
    cfg: &JixConfig,
    local_store_override: Option<&str>,
) -> Result<String, String> {
    if roots.is_empty() {
        return Err("no store paths to push".to_owned());
    }
    let mut seen = HashSet::new();
    let mut all_paths: Vec<String> = Vec::new();
    if opts.include_deps {
        let mut local = NixDaemonClient::connect_configured(local_store_override, cfg)?;
        for root in roots {
            let infos = local.query_closure(root)?;
            for info in infos {
                if seen.insert(info.store_path.clone()) {
                    all_paths.push(info.store_path);
                }
            }
        }
    } else {
        for root in roots {
            if seen.insert(root.clone()) {
                all_paths.push(root.clone());
            }
        }
    }
    push_store_paths_with_options(&all_paths, opts, cfg)
}

/// Push the runtime closure of a realized output path (`out_path`) to `to_store`, falling back
/// to the `.drv` DAG closure if the local daemon closure query is unavailable.
pub fn run_push_runtime_closure(
    vm: &Vm,
    root_drv: &str,
    out_path: &str,
    to_store: &str,
    local_store_override: Option<&str>,
) -> Result<String, String> {
    run_push_runtime_closure_inner(
        vm,
        root_drv,
        out_path,
        to_store,
        local_store_override,
        PushProgressMode::Auto,
        None,
    )
}

/// Like [`run_push_runtime_closure`], but disables `PushProgressTracker` stderr output so
/// callers with their own multi-host renderer (e.g. `jix fleet apply`) retain sole control
/// of stderr.
#[allow(dead_code)]
pub fn run_push_runtime_closure_quiet(
    vm: &Vm,
    root_drv: &str,
    out_path: &str,
    to_store: &str,
    local_store_override: Option<&str>,
) -> Result<String, String> {
    run_push_runtime_closure_inner(
        vm,
        root_drv,
        out_path,
        to_store,
        local_store_override,
        PushProgressMode::None,
        None,
    )
}

/// Like [`run_push_runtime_closure_quiet`], streaming compact live status updates (checked counts,
/// uploaded path counts, and MiB transferred) to `on_status` for multi-host fleet progress bars.
pub fn run_push_runtime_closure_progress(
    vm: &Vm,
    root_drv: &str,
    out_path: &str,
    to_store: &str,
    local_store_override: Option<&str>,
    mut on_status: impl FnMut(&str),
) -> Result<String, String> {
    run_push_runtime_closure_inner(
        vm,
        root_drv,
        out_path,
        to_store,
        local_store_override,
        PushProgressMode::None,
        Some(&mut on_status),
    )
}

fn run_push_runtime_closure_inner(
    vm: &Vm,
    root_drv: &str,
    out_path: &str,
    to_store: &str,
    local_store_override: Option<&str>,
    progress: PushProgressMode,
    mut on_status: Option<&mut dyn FnMut(&str)>,
) -> Result<String, String> {
    if let Some(cb) = on_status.as_deref_mut() {
        cb("resolving local closure...");
    }
    let paths: Vec<String> = if let Ok(mut local) =
        NixDaemonClient::connect_configured(local_store_override, &vm.config)
        && let Ok(infos) = local.query_closure(out_path)
        && !infos.is_empty()
    {
        infos.into_iter().map(|i| i.store_path).collect()
    } else {
        collect_push_targets(vm, root_drv, true)?
            .into_iter()
            .map(|(p, _)| p)
            .collect()
    };
    let mut opts = PushOptions::for_daemon(to_store.to_owned(), true);
    opts.progress = progress;
    match parse_push_target(&opts)? {
        PushTarget::NixDaemon(dest) => {
            push_via_daemon_with_status(&paths, &dest, &opts, &vm.config, on_status)
        }
        _ => push_store_paths_with_options(&paths, &opts, &vm.config),
    }
}

/// Dispatch store path pushing to Nix daemon, S3 binary cache, `file://` binary cache, or Cachix.
pub fn push_store_paths_with_options(
    paths: &[String],
    opts: &PushOptions,
    cfg: &JixConfig,
) -> Result<String, String> {
    if paths.is_empty() {
        return Err("no store paths to push".to_owned());
    }
    match parse_push_target(opts)? {
        PushTarget::NixDaemon(to_store) => push_via_daemon(paths, &to_store, opts, cfg),
        PushTarget::S3(s3) => push_via_s3(paths, &s3, opts, cfg),
        PushTarget::FileCache(file_cache) => push_via_file_cache(paths, &file_cache, opts, cfg),
        PushTarget::Cachix(cachix) => push_via_cachix(paths, &cachix, opts, cfg),
    }
}

// ============================================================================
// Live Push Progress Reporter (`auto | tty | plain | json | none`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedProgressMode {
    Tty,
    Plain,
    Json,
    None,
}

fn resolve_progress_mode(mode: PushProgressMode) -> ResolvedProgressMode {
    match mode {
        PushProgressMode::Auto => {
            if io::stderr().is_terminal()
                && std::env::var_os("NO_COLOR").is_none()
                && std::env::var("TERM").ok().as_deref() != Some("dumb")
            {
                ResolvedProgressMode::Tty
            } else {
                ResolvedProgressMode::Plain
            }
        }
        PushProgressMode::Tty => ResolvedProgressMode::Tty,
        PushProgressMode::Plain => ResolvedProgressMode::Plain,
        PushProgressMode::Json => ResolvedProgressMode::Json,
        PushProgressMode::None => ResolvedProgressMode::None,
    }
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

fn avg_mb_per_sec(bytes: u64, elapsed_ms: f64) -> Option<f64> {
    if bytes == 0 || elapsed_ms <= 1.0 {
        return None;
    }
    let mb = bytes as f64 / (1024.0 * 1024.0);
    let secs = elapsed_ms / 1000.0;
    Some(((mb / secs) * 10.0).round() / 10.0)
}

fn format_bytes_with_rate(bytes: u64, elapsed_ms: f64) -> String {
    let base = format_bytes_human(bytes);
    if let Some(mbps) = avg_mb_per_sec(bytes, elapsed_ms) {
        format!("{base} ({mbps:.1} MB/s)")
    } else {
        base
    }
}

struct ActiveUpload {
    store_path: String,
    name: String,
    file_size: u64,
}

struct ProgressState {
    checked: usize,
    already_present: usize,
    uploaded: usize,
    failed: usize,
    bytes_uploaded: u64,
    active: Vec<ActiveUpload>,
    spinner_idx: usize,
    last_tty_draw: Instant,
    last_plain_log: Instant,
    tty_drawn: bool,
    recorded_events: Option<Vec<String>>,
}

/// RAII active-upload guard enforcing `tla/PushProgress.tla`'s `ActiveClearedOnExit` invariant:
/// if an upload returns early with `Err` (or unwinds), `Drop` removes the path from `active`
/// and records `path_failed` automatically.
struct ActiveUploadGuard<'a> {
    tracker: &'a PushProgressTracker,
    store_path: String,
    file_size: u64,
    nar_size: u64,
    finished: bool,
}

impl<'a> ActiveUploadGuard<'a> {
    fn finish_ok(mut self, elapsed_ms: f64) {
        self.finished = true;
        self.tracker
            .on_path_uploaded(&self.store_path, self.file_size, self.nar_size, elapsed_ms);
    }

    fn finish_err(mut self, err: &str) {
        self.finished = true;
        self.tracker.on_path_failed(&self.store_path, err);
    }
}

impl Drop for ActiveUploadGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.tracker
                .on_path_failed(&self.store_path, "upload aborted");
        }
    }
}

struct PushProgressTracker {
    mode: ResolvedProgressMode,
    term_cols: usize,
    to_display: String,
    total_paths: usize,
    skipped_unbuilt: usize,
    started_at: Instant,
    state: Mutex<ProgressState>,
}

impl PushProgressTracker {
    fn new(
        mode: PushProgressMode,
        to_display: String,
        total_paths: usize,
        skipped_unbuilt: usize,
    ) -> Self {
        let resolved = resolve_progress_mode(mode);
        let term_cols = if resolved == ResolvedProgressMode::Tty {
            crate::tui_explore::detect_term_size().0
        } else {
            100
        };
        let now = Instant::now();
        let tracker = Self {
            mode: resolved,
            term_cols,
            to_display,
            total_paths,
            skipped_unbuilt,
            started_at: now,
            state: Mutex::new(ProgressState {
                checked: 0,
                already_present: 0,
                uploaded: 0,
                failed: 0,
                bytes_uploaded: 0,
                active: Vec::new(),
                spinner_idx: 0,
                last_tty_draw: now - Duration::from_secs(1),
                last_plain_log: now,
                tty_drawn: false,
                recorded_events: None,
            }),
        };
        tracker.emit_closure_resolved();
        tracker
    }

    #[cfg(test)]
    fn new_recording_json(to_display: String, total_paths: usize, skipped_unbuilt: usize) -> Self {
        let now = Instant::now();
        let tracker = Self {
            mode: ResolvedProgressMode::Json,
            term_cols: 100,
            to_display,
            total_paths,
            skipped_unbuilt,
            started_at: now,
            state: Mutex::new(ProgressState {
                checked: 0,
                already_present: 0,
                uploaded: 0,
                failed: 0,
                bytes_uploaded: 0,
                active: Vec::new(),
                spinner_idx: 0,
                last_tty_draw: now,
                last_plain_log: now,
                tty_drawn: false,
                recorded_events: Some(Vec::new()),
            }),
        };
        tracker.emit_closure_resolved();
        tracker
    }

    #[cfg(test)]
    fn take_recorded_events(&self) -> Vec<String> {
        self.state.lock().recorded_events.take().unwrap_or_default()
    }

    fn emit_json_line(&self, state: &mut ProgressState, val: serde_json::Value) {
        if let Ok(line) = serde_json::to_string(&val) {
            if let Some(ref mut rec) = state.recorded_events {
                rec.push(line);
            } else {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "{line}");
                let _ = stderr.flush();
            }
        }
    }

    fn emit_closure_resolved(&self) {
        let mut st = self.state.lock();
        match self.mode {
            ResolvedProgressMode::Json => {
                let ev = serde_json::json!({
                    "event": "closure_resolved",
                    "to": self.to_display,
                    "total_paths": self.total_paths,
                    "skipped_unbuilt": self.skipped_unbuilt,
                });
                self.emit_json_line(&mut st, ev);
            }
            ResolvedProgressMode::Plain if self.total_paths > 0 => {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(
                    stderr,
                    "jix push: resolved {} path(s) -> {}",
                    self.total_paths, self.to_display
                );
            }
            ResolvedProgressMode::Tty => {
                self.draw_tty_locked(&mut st, true);
            }
            _ => {}
        }
    }

    fn on_path_cached(&self, store_path: &str) {
        let mut st = self.state.lock();
        st.checked += 1;
        st.already_present += 1;
        match self.mode {
            ResolvedProgressMode::Json => {
                let ev = serde_json::json!({
                    "event": "path_cached",
                    "path": store_path,
                    "checked": st.checked,
                    "total": self.total_paths,
                });
                self.emit_json_line(&mut st, ev);
            }
            ResolvedProgressMode::Tty => {
                self.draw_tty_locked(&mut st, false);
            }
            ResolvedProgressMode::Plain => {
                if st.last_plain_log.elapsed() >= Duration::from_secs(2)
                    || st.checked == self.total_paths
                {
                    st.last_plain_log = Instant::now();
                    let mut stderr = io::stderr().lock();
                    let _ = writeln!(
                        stderr,
                        "jix push: [{}/{}] uploaded {}, cached {} ({})",
                        st.checked,
                        self.total_paths,
                        st.uploaded,
                        st.already_present,
                        format_bytes_human(st.bytes_uploaded),
                    );
                }
            }
            ResolvedProgressMode::None => {}
        }
    }

    fn on_path_uploading(&self, store_path: &str, file_size: u64, nar_size: u64) {
        let mut st = self.state.lock();
        let name = store_path_name(store_path).to_owned();
        st.active.push(ActiveUpload {
            store_path: store_path.to_owned(),
            name: name.clone(),
            file_size,
        });
        match self.mode {
            ResolvedProgressMode::Json => {
                let ev = serde_json::json!({
                    "event": "path_uploading",
                    "path": store_path,
                    "name": name,
                    "file_size": file_size,
                    "nar_size": nar_size,
                    "checked": st.checked,
                    "total": self.total_paths,
                });
                self.emit_json_line(&mut st, ev);
            }
            ResolvedProgressMode::Tty => {
                self.draw_tty_locked(&mut st, true);
            }
            ResolvedProgressMode::Plain | ResolvedProgressMode::None => {}
        }
    }

    fn on_path_uploaded(&self, store_path: &str, file_size: u64, nar_size: u64, elapsed_ms: f64) {
        let mut st = self.state.lock();
        let name = store_path_name(store_path).to_owned();
        if let Some(pos) = st.active.iter().position(|a| a.store_path == store_path) {
            st.active.swap_remove(pos);
        }
        st.checked += 1;
        st.uploaded += 1;
        st.bytes_uploaded += file_size;
        match self.mode {
            ResolvedProgressMode::Json => {
                let ev = serde_json::json!({
                    "event": "path_uploaded",
                    "path": store_path,
                    "name": name,
                    "file_size": file_size,
                    "nar_size": nar_size,
                    "elapsed_ms": (elapsed_ms * 10.0).round() / 10.0,
                    "checked": st.checked,
                    "total": self.total_paths,
                    "uploaded": st.uploaded,
                    "bytes_uploaded": st.bytes_uploaded,
                });
                self.emit_json_line(&mut st, ev);
            }
            ResolvedProgressMode::Tty => {
                self.draw_tty_locked(&mut st, true);
            }
            ResolvedProgressMode::Plain => {
                st.last_plain_log = Instant::now();
                let mut stderr = io::stderr().lock();
                let _ = writeln!(
                    stderr,
                    "jix push: [{}/{}] ↑ {name} ({}, {:.1}s)",
                    st.checked,
                    self.total_paths,
                    format_bytes_human(file_size),
                    elapsed_ms / 1000.0,
                );
            }
            ResolvedProgressMode::None => {}
        }
    }

    fn begin_upload(
        &self,
        store_path: &str,
        file_size: u64,
        nar_size: u64,
    ) -> ActiveUploadGuard<'_> {
        self.on_path_uploading(store_path, file_size, nar_size);
        ActiveUploadGuard {
            tracker: self,
            store_path: store_path.to_owned(),
            file_size,
            nar_size,
            finished: false,
        }
    }

    fn on_path_failed(&self, store_path: &str, err: &str) {
        let mut st = self.state.lock();
        let name = store_path_name(store_path).to_owned();
        if let Some(pos) = st.active.iter().position(|a| a.store_path == store_path) {
            st.active.swap_remove(pos);
        }
        st.checked += 1;
        st.failed += 1;
        match self.mode {
            ResolvedProgressMode::Json => {
                let ev = serde_json::json!({
                    "event": "path_failed",
                    "path": store_path,
                    "name": name,
                    "error": err,
                    "checked": st.checked,
                    "total": self.total_paths,
                    "failed": st.failed,
                });
                self.emit_json_line(&mut st, ev);
            }
            ResolvedProgressMode::Tty => {
                self.draw_tty_locked(&mut st, true);
            }
            ResolvedProgressMode::Plain => {
                st.last_plain_log = Instant::now();
                let mut stderr = io::stderr().lock();
                let _ = writeln!(
                    stderr,
                    "jix push: [{}/{}] ✗ {name}: {err}",
                    st.checked, self.total_paths,
                );
            }
            ResolvedProgressMode::None => {}
        }
    }

    fn on_finish(&self, is_error: bool) -> u64 {
        let mut st = self.state.lock();
        st.active.clear();
        let bytes = st.bytes_uploaded;
        match self.mode {
            ResolvedProgressMode::Tty => {
                if st.tty_drawn {
                    let mut stderr = io::stderr().lock();
                    let _ = write!(stderr, "\r\x1b[2K");
                    let _ = stderr.flush();
                    st.tty_drawn = false;
                }
            }
            ResolvedProgressMode::Json => {
                let elapsed_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
                let ev = serde_json::json!({
                    "event": "summary",
                    "to": self.to_display,
                    "total_paths": self.total_paths,
                    "uploaded": st.uploaded,
                    "already_present": st.already_present,
                    "failed": st.failed,
                    "skipped_unbuilt": self.skipped_unbuilt,
                    "bytes_uploaded": bytes,
                    "avg_mb_per_sec": avg_mb_per_sec(bytes, elapsed_ms),
                    "elapsed_ms": (elapsed_ms * 10.0).round() / 10.0,
                    "error": is_error,
                });
                self.emit_json_line(&mut st, ev);
            }
            ResolvedProgressMode::Plain | ResolvedProgressMode::None => {}
        }
        bytes
    }

    fn draw_tty_locked(&self, st: &mut ProgressState, force: bool) {
        if !force && st.last_tty_draw.elapsed() < Duration::from_millis(80) {
            return;
        }
        st.last_tty_draw = Instant::now();
        const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let frame = SPINNER[st.spinner_idx % SPINNER.len()];
        st.spinner_idx = st.spinner_idx.wrapping_add(1);

        let elapsed = self.started_at.elapsed().as_secs_f64();
        let speed_str = if elapsed > 0.05 && st.bytes_uploaded > 0 {
            let mbps = (st.bytes_uploaded as f64 / (1024.0 * 1024.0)) / elapsed;
            format!(", {mbps:.1} MB/s")
        } else {
            String::new()
        };
        let largest_active = st
            .active
            .iter()
            .max_by_key(|a| a.file_size)
            .map(|a| {
                let short = crate::tui_explore::truncate_chars(&a.name, 28);
                format!(" · ⚙ {short} ({})", format_bytes_human(a.file_size))
            })
            .unwrap_or_default();

        let raw_line = format!(
            "{frame} jix push [{elapsed:.1}s] · {}/{} · ↑ {} ({}{speed_str}) · ✓ {} cached{largest_active}",
            st.checked,
            self.total_paths,
            st.uploaded,
            format_bytes_human(st.bytes_uploaded),
            st.already_present,
        );
        // Reserve 2 cells so wide glyphs (`⚙`) never wrap onto a second line.
        let clamped =
            crate::tui_explore::truncate_chars(&raw_line, self.term_cols.saturating_sub(2).max(32));
        let payload = format!("\x1b[?2026h\r\x1b[2K{clamped}\x1b[?2026l");
        let mut stderr = io::stderr().lock();
        let _ = stderr.write_all(payload.as_bytes());
        let _ = stderr.flush();
        st.tty_drawn = true;
    }
}

fn format_dry_run_path_list(
    out: &mut String,
    paths: &[String],
    no_truncate: bool,
    suffix_fn: Option<&dyn Fn(&str) -> String>,
) {
    let limit = if no_truncate { paths.len() } else { 20 };
    for p in paths.iter().take(limit) {
        if let Some(f) = suffix_fn {
            let _ = writeln!(out, "    - {p} -> {}", f(p));
        } else {
            let _ = writeln!(out, "    - {p}");
        }
    }
    if !no_truncate && paths.len() > 20 {
        let _ = writeln!(
            out,
            "    ... and {} more (pass --no-truncate or --json to list all)",
            paths.len() - 20
        );
    }
}

/// Topologically order `missing` store paths so every dependency referenced in `info_map`
/// strictly precedes its dependents (ignoring self-references and paths outside `missing`).
fn topo_sort_store_paths(missing: &[String], info_map: &HashMap<String, PathInfo>) -> Vec<String> {
    let missing_set: HashSet<&str> = missing.iter().map(String::as_str).collect();
    let mut visited: HashSet<&str> = HashSet::with_capacity(missing.len());
    let mut ordered: Vec<String> = Vec::with_capacity(missing.len());

    fn dfs<'a>(
        p: &'a str,
        missing_set: &HashSet<&'a str>,
        info_map: &'a HashMap<String, PathInfo>,
        visited: &mut HashSet<&'a str>,
        ordered: &mut Vec<String>,
    ) {
        if !visited.insert(p) {
            return;
        }
        if let Some(info) = info_map.get(p) {
            for r in &info.references {
                let rs = r.as_str();
                if rs != p && missing_set.contains(rs) {
                    dfs(rs, missing_set, info_map, visited, ordered);
                }
            }
        }
        ordered.push(p.to_owned());
    }

    for p in missing {
        dfs(
            p.as_str(),
            &missing_set,
            info_map,
            &mut visited,
            &mut ordered,
        );
    }
    ordered
}

fn push_via_daemon(
    paths: &[String],
    to_store: &str,
    opts: &PushOptions,
    cfg: &JixConfig,
) -> Result<String, String> {
    push_via_daemon_with_status(paths, to_store, opts, cfg, None)
}

fn push_via_daemon_with_status(
    paths: &[String],
    to_store: &str,
    opts: &PushOptions,
    cfg: &JixConfig,
    mut on_status: Option<&mut dyn FnMut(&str)>,
) -> Result<String, String> {
    let t0 = Instant::now();
    let display_to = redact_uri_for_display(to_store);

    if opts.dry_run {
        let (unique, skipped_unbuilt) = dedup_local_and_unbuilt(paths);
        if opts.json {
            let doc = serde_json::json!({
                "dry_run": true,
                "backend": "daemon",
                "to": display_to,
                "would_upload": unique.len(),
                "skipped_unbuilt": skipped_unbuilt.len(),
                "paths": unique,
            });
            return serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("failed serializing dry-run JSON: {e}"));
        }
        let mut out = String::new();
        let _ = writeln!(out, "jix push --dry-run -> {display_to}");
        let _ = writeln!(out, "  would_upload:    {} path(s)", unique.len());
        if !skipped_unbuilt.is_empty() {
            let _ = writeln!(out, "  skipped_unbuilt: {}", skipped_unbuilt.len());
        }
        format_dry_run_path_list(&mut out, &unique, opts.no_truncate, None);
        return Ok(out);
    }

    let (local_candidates, skipped_unbuilt) = dedup_local_and_unbuilt(paths);
    let progress = PushProgressTracker::new(
        opts.progress,
        display_to.clone(),
        local_candidates.len(),
        skipped_unbuilt.len(),
    );

    if let Some(cb) = on_status.as_deref_mut() {
        cb(&format!(
            "checking {} path(s) on {display_to}...",
            local_candidates.len()
        ));
    }

    // 1. Single-RTT batch remote validity check (`wopQueryValidPaths (31)`).
    let mut remote = match NixDaemonClient::connect_configured(Some(to_store), cfg) {
        Ok(c) => c,
        Err(e) => {
            progress.on_finish(true);
            return Err(e);
        }
    };
    let valid_remote = match remote.query_valid_paths(&local_candidates) {
        Ok(set) => set,
        Err(e) => {
            progress.on_finish(true);
            return Err(format!(
                "failed checking valid paths on '{display_to}': {e}"
            ));
        }
    };

    let mut already_present = 0usize;
    let mut missing_local: Vec<String> = Vec::new();
    for out_path in &local_candidates {
        if valid_remote.contains(out_path) {
            already_present += 1;
            progress.on_path_cached(out_path);
        } else {
            missing_local.push(out_path.clone());
        }
    }

    // 2. Upload missing paths in topological order via batched `wopAddMultipleToStore (44)`,
    //    preserving exact built store paths, references, derivers, and signatures (matching `nix copy`).
    let mut uploaded = 0usize;
    let mut total_nar_bytes = 0u64;
    if !missing_local.is_empty() {
        let signing_key = match opts.effective_secret_key_file(None) {
            Some(ref kf) => match load_nix_signing_key(kf) {
                Ok(k) => Some(k),
                Err(e) => {
                    progress.on_finish(true);
                    return Err(e);
                }
            },
            None => None,
        };

        // Query local PathInfo metadata in pipelined 64-way batches so we preserve exact
        // input-addressed store paths, references, deriver, and upstream signatures.
        let mut info_map: HashMap<String, PathInfo> = HashMap::with_capacity(missing_local.len());
        if let Ok(mut local) = NixDaemonClient::connect_default()
            && let Ok(infos) = local.query_path_infos(&missing_local)
        {
            for info in infos.into_iter().flatten() {
                info_map.insert(info.store_path.clone(), info);
            }
        }

        let ordered_missing = topo_sort_store_paths(&missing_local, &info_map);
        let total_missing = ordered_missing.len();

        if let Some(cb) = on_status.as_deref_mut() {
            cb(&format!(
                "pushing closure (0/{total_missing} paths, {already_present} cached)..."
            ));
        }

        const MAX_BATCH_ITEMS: usize = 64;
        const MAX_BATCH_BYTES: usize = 32 * 1024 * 1024;
        let mut batch: Vec<BatchStoreUploadItem> = Vec::with_capacity(MAX_BATCH_ITEMS);
        let mut batch_bytes: usize = 0;

        let flush_batch = |remote: &mut NixDaemonClient,
                           batch: &mut Vec<BatchStoreUploadItem>,
                           uploaded: &mut usize,
                           total_nar_bytes: &mut u64,
                           on_status: &mut Option<&mut dyn FnMut(&str)>|
         -> Result<(), String> {
            if batch.is_empty() {
                return Ok(());
            }
            let batch_len = batch.len();
            let bytes_in_batch: u64 = batch.iter().map(|i| i.nar.len() as u64).sum();
            let dont_check_sigs = batch.iter().any(|i| i.ca.is_empty() && i.sigs.is_empty());
            let ut = Instant::now();
            let first_path = batch[0].store_path.clone();
            let guard = progress.begin_upload(&first_path, bytes_in_batch, bytes_in_batch);
            if let Err(e) = remote.add_multiple_to_store_with_opts(batch, dont_check_sigs) {
                let hint = if e.contains("not privileged")
                    || e.contains("trusted")
                    || e.contains("lacks a signature")
                {
                    "; hint: add your SSH user to nix.settings.trusted-users on the target host, sign with --secret-key-file, or use --build-on-target"
                } else {
                    ""
                };
                let msg =
                    format!("failed uploading {batch_len} path(s) to '{display_to}': {e}{hint}");
                guard.finish_err(&msg);
                return Err(msg);
            }
            let ms = ut.elapsed().as_secs_f64() * 1000.0;
            guard.finish_ok(ms);
            // Count remaining paths in batch for progress tracker
            for extra in batch.iter().skip(1) {
                let g = progress.begin_upload(&extra.store_path, 0, 0);
                g.finish_ok(0.0);
            }
            *uploaded += batch_len;
            *total_nar_bytes += bytes_in_batch;
            batch.clear();
            if let Some(cb) = on_status.as_deref_mut() {
                let mib = *total_nar_bytes as f64 / (1024.0 * 1024.0);
                cb(&format!(
                    "pushing closure ({uploaded}/{total_missing} paths, {mib:.1} MiB)..."
                ));
            }
            Ok(())
        };

        for out_path in &ordered_missing {
            let mut nar = Vec::with_capacity(4096);
            if let Err(e) = write_nar_filtered(&mut nar, Path::new(out_path), None) {
                progress.on_finish(true);
                return Err(format!("failed serializing NAR for '{out_path}': {e}"));
            }
            let nar_digest = Sha256::digest(&nar);
            let nar_hex = bytes_to_hex(&nar_digest);
            let nar_b32 = encode_nix_base32(&nar_digest);

            let item = if let Some(info) = info_map.get(out_path) {
                let mut refs = info.references.clone();
                refs.sort();
                refs.dedup();
                let mut sigs = info.sigs.clone();
                if let Some(ref key) = signing_key {
                    let fp = format!(
                        "1;{out_path};sha256:{nar_b32};{};{}",
                        nar.len(),
                        refs.join(",")
                    );
                    let sig = key.sign_fingerprint(&fp);
                    if !sigs.contains(&sig) {
                        sigs.push(sig);
                    }
                }
                BatchStoreUploadItem {
                    store_path: out_path.clone(),
                    deriver: info.deriver.clone(),
                    references: refs,
                    registration_time: info.registration_time,
                    ultimate: info.ultimate,
                    sigs,
                    nar,
                    nar_hash_hex: nar_hex,
                    ca: info.ca.clone(),
                }
            } else {
                let mut sigs = Vec::new();
                if let Some(ref key) = signing_key {
                    let fp = format!("1;{out_path};sha256:{nar_b32};{};", nar.len());
                    sigs.push(key.sign_fingerprint(&fp));
                }
                BatchStoreUploadItem {
                    store_path: out_path.clone(),
                    deriver: String::new(),
                    references: Vec::new(),
                    registration_time: 0,
                    ultimate: false,
                    sigs,
                    nar,
                    nar_hash_hex: nar_hex,
                    ca: format!("fixed:r:sha256:{nar_b32}"),
                }
            };

            if !batch.is_empty()
                && (batch.len() >= MAX_BATCH_ITEMS
                    || batch_bytes + item.nar.len() > MAX_BATCH_BYTES)
            {
                if let Err(e) = flush_batch(
                    &mut remote,
                    &mut batch,
                    &mut uploaded,
                    &mut total_nar_bytes,
                    &mut on_status,
                ) {
                    progress.on_finish(true);
                    return Err(e);
                }
                batch_bytes = 0;
            }
            batch_bytes += item.nar.len();
            batch.push(item);
        }

        if let Err(e) = flush_batch(
            &mut remote,
            &mut batch,
            &mut uploaded,
            &mut total_nar_bytes,
            &mut on_status,
        ) {
            progress.on_finish(true);
            return Err(e);
        }
    }

    let bytes_uploaded = progress.on_finish(false).max(total_nar_bytes);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if opts.json {
        let doc = serde_json::json!({
            "dry_run": false,
            "backend": "daemon",
            "to": display_to,
            "already_present": already_present,
            "uploaded": uploaded,
            "skipped_unbuilt": skipped_unbuilt.len(),
            "bytes_uploaded": bytes_uploaded,
            "elapsed_ms": (elapsed_ms * 10.0).round() / 10.0,
        });
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("failed serializing push JSON: {e}"));
    }
    if opts.progress == PushProgressMode::None {
        let mib = bytes_uploaded as f64 / (1024.0 * 1024.0);
        return Ok(format!(
            "{uploaded} uploaded ({mib:.1} MiB), {already_present} cached"
        ));
    }
    let mut out = String::new();
    let _ = writeln!(out, "jix push -> {display_to}");
    let _ = writeln!(out, "  already_present: {already_present}");
    let _ = writeln!(out, "  uploaded:        {uploaded}");
    if !skipped_unbuilt.is_empty() {
        let _ = writeln!(
            out,
            "  skipped_unbuilt: {} (build locally first before pushing)",
            skipped_unbuilt.len()
        );
    }
    let _ = writeln!(out, "  elapsed:         {elapsed_ms:.1}ms");
    Ok(out)
}

// ============================================================================
// Pure-Rust NAR serialization, compression & `.narinfo` generation
// ============================================================================

fn write_nar_bytes<W: Write>(w: &mut W, bytes: &[u8]) -> io::Result<()> {
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)?;
    let pad = (8 - (bytes.len() % 8)) % 8;
    if pad > 0 {
        let zeros = [0u8; 8];
        w.write_all(&zeros[..pad])?;
    }
    Ok(())
}

#[inline]
fn write_nar_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    write_nar_bytes(w, s.as_bytes())
}

#[cfg(unix)]
fn is_executable(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    (meta.permissions().mode() & 0o111) != 0
}

#[cfg(not(unix))]
fn is_executable(_meta: &std::fs::Metadata) -> bool {
    false
}

fn dump_nar_node<W: Write>(w: &mut W, path: &Path, file_buf: &mut [u8]) -> io::Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    let ft = meta.file_type();

    write_nar_str(w, "(")?;
    write_nar_str(w, "type")?;

    if ft.is_symlink() {
        write_nar_str(w, "symlink")?;
        write_nar_str(w, "target")?;
        let target = std::fs::read_link(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            write_nar_bytes(w, target.as_os_str().as_bytes())?;
        }
        #[cfg(not(unix))]
        {
            write_nar_str(w, &target.to_string_lossy())?;
        }
    } else if ft.is_file() {
        write_nar_str(w, "regular")?;
        if is_executable(&meta) {
            write_nar_str(w, "executable")?;
            write_nar_str(w, "")?;
        }
        write_nar_str(w, "contents")?;
        let file_len = meta.len();
        w.write_all(&file_len.to_le_bytes())?;
        if file_len > 0 {
            use std::io::Read as _;
            let mut f = std::fs::File::open(path)?;
            let mut remaining = file_len;
            while remaining > 0 {
                let to_read = (remaining as usize).min(file_buf.len());
                let n = f.read(&mut file_buf[..to_read])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("unexpected EOF while reading '{}'", path.display()),
                    ));
                }
                w.write_all(&file_buf[..n])?;
                remaining -= n as u64;
            }
            let pad = (8 - ((file_len % 8) as usize)) % 8;
            if pad > 0 {
                let zeros = [0u8; 8];
                w.write_all(&zeros[..pad])?;
            }
        }
    } else if ft.is_dir() {
        write_nar_str(w, "directory")?;
        let mut entries: Vec<(Vec<u8>, PathBuf)> = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let fname = entry.file_name();
            #[cfg(unix)]
            let name_bytes = {
                use std::os::unix::ffi::OsStrExt;
                fname.as_bytes().to_vec()
            };
            #[cfg(not(unix))]
            let name_bytes = fname.to_string_lossy().into_owned().into_bytes();
            entries.push((name_bytes, entry.path()));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (name_bytes, child_path) in entries {
            write_nar_str(w, "entry")?;
            write_nar_str(w, "(")?;
            write_nar_str(w, "name")?;
            write_nar_bytes(w, &name_bytes)?;
            write_nar_str(w, "node")?;
            dump_nar_node(w, &child_path, file_buf)?;
            write_nar_str(w, ")")?;
        }
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unsupported file type in NAR dump: '{}'", path.display()),
        ));
    }

    write_nar_str(w, ")")?;
    Ok(())
}

/// Stream a filesystem path as canonical Nix Archive (NAR) bytes into any `Write` sink.
fn serialize_nar_to_writer<W: Write>(path: &Path, w: &mut W) -> io::Result<()> {
    let mut file_buf = vec![0u8; 64 * 1024];
    write_nar_str(w, "nix-archive-1")?;
    dump_nar_node(w, path, &mut file_buf)
}

/// Serialize a filesystem path to canonical Nix Archive (NAR) bytes in pure safe Rust.
#[cfg(test)]
pub fn serialize_nar(path: &Path) -> io::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(4096);
    serialize_nar_to_writer(path, &mut buf)?;
    Ok(buf)
}

struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
    bytes_written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes_written: 0,
        }
    }

    fn finish(mut self) -> io::Result<(W, [u8; 32], u64)> {
        self.inner.flush()?;
        let digest = self.hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        Ok((self.inner, out, self.bytes_written))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.bytes_written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Encode raw hash bytes in Nix's reversed-order base32 alphabet (`0-9a-df-np-sv-z`).
pub fn encode_nix_base32(bytes: &[u8]) -> String {
    let len = (bytes.len() * 8).div_ceil(5);
    let mut out = String::with_capacity(len);
    for n in (0..len).rev() {
        let b = n * 5;
        let i = b / 8;
        let j = b % 8;
        let mut c = (bytes[i] >> j) as usize;
        if i + 1 < bytes.len() && j > 3 {
            c |= (bytes[i + 1] as usize) << (8 - j);
        }
        out.push(NIX_B32_CHARS[c & 0x1f] as char);
    }
    out
}

pub fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    bytes_to_hex(&sha256_bytes(data))
}

/// Feed `input` to `child`'s stdin on a scoped thread while draining stdout/stderr concurrently,
/// preventing OS pipe buffer deadlocks (64 KiB on Linux / 16–64 KiB on macOS) on large payloads.
#[cfg(test)]
fn pipe_stdin_and_wait(
    mut child: std::process::Child,
    input: &[u8],
) -> io::Result<(io::Result<()>, std::process::Output)> {
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "missing child stdin pipe"))?;
    std::thread::scope(|s| {
        let writer = s.spawn(move || {
            let res = stdin.write_all(input);
            drop(stdin);
            res
        });
        let out = child.wait_with_output();
        let write_res = writer
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("stdin writer thread panicked")));
        out.map(|o| (write_res, o))
    })
}

/// Compress NAR bytes via `zstd` or `xz` CLI, falling back gracefully to uncompressed `none`
/// if the external compressor binary is unavailable.
#[cfg(test)]
pub fn compress_nar_bytes(
    nar_bytes: &[u8],
    requested: PushCompression,
) -> Result<(Vec<u8>, PushCompression), String> {
    let (prog, args): (&str, &[&str]) = match requested {
        PushCompression::None => return Ok((nar_bytes.to_vec(), PushCompression::None)),
        PushCompression::Zstd => ("zstd", &["-c", "-q", "-3", "-T4"]),
        PushCompression::Xz => ("xz", &["-c", "-q", "-T0"]),
    };

    let child = match Command::new(prog)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            eprintln!(
                "warning: '{prog}' not found on PATH; falling back to uncompressed NAR upload"
            );
            return Ok((nar_bytes.to_vec(), PushCompression::None));
        }
        Err(e) => return Err(format!("failed spawning '{prog}': {e}")),
    };

    let (write_res, output) = pipe_stdin_and_wait(child, nar_bytes)
        .map_err(|e| format!("failed waiting for '{prog}': {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("'{prog}' compression failed: {}", stderr.trim()));
    }
    if let Err(e) = write_res {
        return Err(format!("failed writing NAR to '{prog}': {e}"));
    }
    Ok((output.stdout, requested))
}

/// Metadata required to render a Nix binary cache `.narinfo` document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NarInfo {
    pub store_path: String,
    pub url: String,
    pub compression: PushCompression,
    pub file_hash_nix32: String,
    pub file_size: u64,
    pub nar_hash_nix32: String,
    pub nar_size: u64,
    /// Full `/nix/store/<hash>-<name>` reference paths.
    pub references: Vec<String>,
    /// Optional deriver path (`/nix/store/<hash>-<name>.drv` or basename).
    pub deriver: Option<String>,
    /// Optional Nix Ed25519 signature (`<key-name>:<base64-sig>`).
    pub sig: Option<String>,
}

/// Compute the canonical Nix narinfo signing fingerprint:
/// `1;<store_path>;sha256:<nar_hash_nix32>;<nar_size>;<comma-separated sorted full ref paths>`.
pub fn narinfo_fingerprint(info: &NarInfo) -> String {
    let sorted_refs: BTreeSet<&str> = info.references.iter().map(String::as_str).collect();
    let refs_joined: Vec<&str> = sorted_refs.into_iter().collect();
    format!(
        "1;{};sha256:{};{};{}",
        info.store_path,
        info.nar_hash_nix32,
        info.nar_size,
        refs_joined.join(",")
    )
}

/// Format a `.narinfo` document compliant with Nix binary caches (`cache.nixos.org`, S3, R2, MinIO).
pub fn format_narinfo(info: &NarInfo) -> String {
    let mut ref_basenames: BTreeSet<&str> = BTreeSet::new();
    for r in &info.references {
        let base = r.strip_prefix("/nix/store/").unwrap_or(r.as_str());
        if !base.is_empty() {
            ref_basenames.insert(base);
        }
    }
    let refs_line: Vec<&str> = ref_basenames.into_iter().collect();

    let mut out = String::new();
    let _ = writeln!(out, "StorePath: {}", info.store_path);
    let _ = writeln!(out, "URL: {}", info.url);
    let _ = writeln!(out, "Compression: {}", info.compression.as_narinfo_str());
    let _ = writeln!(out, "FileHash: sha256:{}", info.file_hash_nix32);
    let _ = writeln!(out, "FileSize: {}", info.file_size);
    let _ = writeln!(out, "NarHash: sha256:{}", info.nar_hash_nix32);
    let _ = writeln!(out, "NarSize: {}", info.nar_size);
    if refs_line.is_empty() {
        let _ = writeln!(out, "References: ");
    } else {
        let _ = writeln!(out, "References: {}", refs_line.join(" "));
    }
    if let Some(ref drv) = info.deriver
        && !drv.is_empty()
    {
        let base = drv.strip_prefix("/nix/store/").unwrap_or(drv.as_str());
        let _ = writeln!(out, "Deriver: {base}");
    }
    if let Some(ref sig) = info.sig
        && !sig.is_empty()
    {
        let _ = writeln!(out, "Sig: {sig}");
    }
    out
}

/// Validate a Nix secret key file (`<key-name>:<base64-secret>`) and extract `<key-name>`.
#[allow(dead_code)]
pub fn parse_nix_secret_key_name(contents: &str) -> Result<String, String> {
    let trimmed = contents.trim();
    let (name, secret) = trimmed.split_once(':').ok_or_else(|| {
        "invalid Nix secret key format (expected '<key-name>:<base64-secret>')".to_owned()
    })?;
    if name.trim().is_empty() || secret.trim().is_empty() {
        return Err(
            "invalid Nix secret key format (both key name and base64 secret must be non-empty)"
                .to_owned(),
        );
    }
    Ok(name.trim().to_owned())
}

/// Read and parse a Nix Ed25519 secret key file (`<key-name>:<base64-secret>`).
pub fn load_nix_signing_key(key_file: &Path) -> Result<NixSigningKey, String> {
    let contents = std::fs::read_to_string(key_file).map_err(|e| {
        format!(
            "failed reading --secret-key-file '{}': {e}",
            key_file.display()
        )
    })?;
    NixSigningKey::parse(&contents)
}

/// Sign a `.narinfo` record natively in pure Rust (RFC 8032 Ed25519), returning
/// `<key-name>:<base64(64-byte-sig)>`.
pub fn sign_narinfo(info: &NarInfo, key: &NixSigningKey) -> String {
    let fingerprint = narinfo_fingerprint(info);
    key.sign_fingerprint(&fingerprint)
}

struct PreparedArtifact {
    store_hash: String,
    nar_info: NarInfo,
    compressed_nar: Vec<u8>,
}

struct StreamNarStats {
    nar_size: u64,
    nar_hash: [u8; 32],
    file_size: u64,
    file_hash: [u8; 32],
    compression: PushCompression,
}

/// Stream NAR serialization directly through `zstd` / `xz` into `out_sink` while computing BOTH
/// the uncompressed NAR SHA-256 (`NarHash`/`NarSize`) AND the compressed output SHA-256
/// (`FileHash`/`FileSize`) in flight — zero full-NAR RAM buffer, zero post-compression hash pass.
fn stream_serialize_and_compress_nar_into<W: Write + Send>(
    store_path: &Path,
    requested: PushCompression,
    out_sink: W,
) -> Result<(W, StreamNarStats), String> {
    let (prog, args): (&str, &[&str]) = match requested {
        PushCompression::None => {
            let mut hw = HashingWriter::new(out_sink);
            serialize_nar_to_writer(store_path, &mut hw).map_err(|e| {
                format!("failed serializing NAR for '{}': {e}", store_path.display())
            })?;
            let (inner, hash, nar_size) = hw.finish().map_err(|e| {
                format!("failed finalizing NAR for '{}': {e}", store_path.display())
            })?;
            return Ok((
                inner,
                StreamNarStats {
                    nar_size,
                    nar_hash: hash,
                    file_size: nar_size,
                    file_hash: hash,
                    compression: PushCompression::None,
                },
            ));
        }
        PushCompression::Zstd => ("zstd", &["-c", "-q", "-3", "-T4"]),
        PushCompression::Xz => ("xz", &["-c", "-q", "-T0"]),
    };

    let mut child = match Command::new(prog)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            eprintln!(
                "warning: '{prog}' not found on PATH; falling back to uncompressed NAR upload"
            );
            return stream_serialize_and_compress_nar_into(
                store_path,
                PushCompression::None,
                out_sink,
            );
        }
        Err(e) => return Err(format!("failed spawning '{prog}': {e}")),
    };

    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| format!("missing stdin pipe for '{prog}'"))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("missing stdout pipe for '{prog}'"))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| format!("missing stderr pipe for '{prog}'"))?;

    let (write_res, read_res, stderr_bytes) = std::thread::scope(|s| {
        let writer = s.spawn(move || -> io::Result<([u8; 32], u64)> {
            let mut hw = HashingWriter::new(io::BufWriter::with_capacity(256 * 1024, stdin));
            serialize_nar_to_writer(store_path, &mut hw)?;
            let (buf_w, hash, nar_size) = hw.finish()?;
            drop(buf_w);
            Ok((hash, nar_size))
        });
        let stderr_reader = s.spawn(move || -> Vec<u8> {
            use std::io::Read as _;
            let mut buf = Vec::new();
            let _ = stderr.read_to_end(&mut buf);
            buf
        });

        let mut out_hw = HashingWriter::new(out_sink);
        let mut copy_buf = vec![0u8; 256 * 1024];
        let copy_res: io::Result<(W, [u8; 32], u64)> = (|| {
            use std::io::Read as _;
            loop {
                let n = stdout.read(&mut copy_buf)?;
                if n == 0 {
                    break;
                }
                out_hw.write_all(&copy_buf[..n])?;
            }
            out_hw.finish()
        })();

        let wres = writer
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("NAR writer thread panicked")));
        let err_buf = stderr_reader.join().unwrap_or_default();
        (wres, copy_res, err_buf)
    });

    let status = child
        .wait()
        .map_err(|e| format!("failed waiting for '{prog}': {e}"))?;
    if !status.success() {
        let stderr_text = String::from_utf8_lossy(&stderr_bytes);
        return Err(format!(
            "'{prog}' compression failed: {}",
            stderr_text.trim()
        ));
    }
    let (nar_hash, nar_size) = write_res.map_err(|e| {
        format!(
            "failed streaming NAR for '{}' into '{prog}': {e}",
            store_path.display()
        )
    })?;
    let (inner, file_hash, file_size) = read_res.map_err(|e| {
        format!(
            "failed reading compressed NAR for '{}' from '{prog}': {e}",
            store_path.display()
        )
    })?;
    Ok((
        inner,
        StreamNarStats {
            nar_size,
            nar_hash,
            file_size,
            file_hash,
            compression: requested,
        },
    ))
}

fn build_nar_info(
    store_path: &str,
    path_info: Option<&PathInfo>,
    stats: &StreamNarStats,
    signing_key: Option<&NixSigningKey>,
) -> NarInfo {
    let nar_hash_nix32 = encode_nix_base32(&stats.nar_hash);
    let file_hash_nix32 = encode_nix_base32(&stats.file_hash);
    let url = format!("nar/{file_hash_nix32}.{}", stats.compression.file_ext());

    let references = path_info
        .map(|pi| pi.references.clone())
        .unwrap_or_default();
    let deriver = path_info
        .map(|pi| pi.deriver.clone())
        .filter(|d| !d.is_empty());

    let mut nar_info = NarInfo {
        store_path: store_path.to_owned(),
        url,
        compression: stats.compression,
        file_hash_nix32,
        file_size: stats.file_size,
        nar_hash_nix32,
        nar_size: stats.nar_size,
        references,
        deriver,
        sig: None,
    };
    if let Some(key) = signing_key {
        nar_info.sig = Some(sign_narinfo(&nar_info, key));
    }
    nar_info
}

fn prepare_store_artifact(
    store_path: &str,
    path_info: Option<&PathInfo>,
    compression: PushCompression,
    signing_key: Option<&NixSigningKey>,
) -> Result<PreparedArtifact, String> {
    let store_hash = extract_store_hash(store_path)
        .ok_or_else(|| format!("invalid /nix/store path '{store_path}'"))?
        .to_owned();

    let cap = match compression {
        PushCompression::None => path_info
            .map(|pi| (pi.nar_size as usize).min(256 * 1024 * 1024))
            .unwrap_or(4096),
        PushCompression::Zstd | PushCompression::Xz => path_info
            .map(|pi| ((pi.nar_size / 3) as usize).clamp(4096, 64 * 1024 * 1024))
            .unwrap_or(4096),
    };
    let (compressed_nar, stats) = stream_serialize_and_compress_nar_into(
        Path::new(store_path),
        compression,
        Vec::with_capacity(cap),
    )?;
    let nar_info = build_nar_info(store_path, path_info, &stats, signing_key);

    Ok(PreparedArtifact {
        store_hash,
        nar_info,
        compressed_nar,
    })
}

// ============================================================================
// AWS Signature Version 4 (HMAC-SHA256 using `sha2`)
// ============================================================================

/// Pure-Rust RFC 2104 HMAC-SHA256 built directly on `sha2::Sha256`.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut k_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = sha256_bytes(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let outer_digest = outer.finalize();

    let mut out = [0u8; 32];
    out.copy_from_slice(&outer_digest);
    out
}

/// URI-encode a single path segment per AWS SigV4 rules (unreserved: `A-Z`, `a-z`, `0-9`, `-`, `_`, `.`, `~`).
pub fn aws_uri_encode_segment(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// URI-encode an S3 key path, preserving `/` separators.
pub fn aws_uri_encode_path(path: &str) -> String {
    path.split('/')
        .map(aws_uri_encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

/// Convert UNIX epoch seconds into `(amz_date "YYYYMMDDTHHMMSSZ", date_stamp "YYYYMMDD")` in UTC.
pub fn format_amz_date_utc(unix_secs: u64) -> (String, String) {
    let secs_of_day = unix_secs % 86_400;
    let days = (unix_secs / 86_400) as i64;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil-from-days algorithm (proleptic Gregorian calendar, UTC)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    let date_stamp = format!("{year:04}{month:02}{day:02}");
    let amz_date = format!("{date_stamp}T{hour:02}{minute:02}{second:02}Z");
    (amz_date, date_stamp)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AwsCredentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
}

/// Parse an AWS shared credentials INI file (`~/.aws/credentials` or `$AWS_SHARED_CREDENTIALS_FILE`)
/// for a given profile section (e.g. `"default"` or `"r2"`).
pub fn parse_aws_credentials_ini(contents: &str, profile: &str) -> Option<AwsCredentials> {
    let target_header = profile.trim();
    let mut in_section = false;
    let mut access_key: Option<String> = None;
    let mut secret_key: Option<String> = None;
    let mut session_token: Option<String> = None;

    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[')
            && let Some(section) = rest.strip_suffix(']')
        {
            let sec = section.trim();
            in_section = sec == target_header || sec == format!("profile {target_header}");
            continue;
        }
        if !in_section {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if val.is_empty() {
                continue;
            }
            match key.as_str() {
                "aws_access_key_id" => access_key = Some(val.to_owned()),
                "aws_secret_access_key" => secret_key = Some(val.to_owned()),
                "aws_session_token" => session_token = Some(val.to_owned()),
                _ => {}
            }
        }
    }

    Some(AwsCredentials {
        access_key_id: access_key?,
        secret_access_key: secret_key?,
        session_token,
    })
}

fn aws_credentials_file_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("AWS_SHARED_CREDENTIALS_FILE") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".aws").join("credentials"))
}

fn aws_config_file_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("AWS_CONFIG_FILE") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".aws").join("config"))
}

fn read_aws_config_region(explicit_profile: Option<&str>) -> Option<String> {
    let profile = explicit_profile
        .map(str::to_owned)
        .or_else(|| {
            std::env::var("AWS_PROFILE")
                .or_else(|_| std::env::var("AWS_DEFAULT_PROFILE"))
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "default".to_owned());
    let path = aws_config_file_path()?;
    let contents = std::fs::read_to_string(path).ok()?;
    let mut in_section = false;
    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[')
            && let Some(section) = rest.strip_suffix(']')
        {
            let sec = section.trim();
            in_section = sec == profile || sec == format!("profile {profile}");
            continue;
        }
        if !in_section {
            continue;
        }
        if let Some((k, v)) = line.split_once('=')
            && k.trim().eq_ignore_ascii_case("region")
        {
            let val = v.trim();
            if !val.is_empty() {
                return Some(val.to_owned());
            }
        }
    }
    None
}

impl AwsCredentials {
    pub fn from_env() -> Result<Self, String> {
        let access_key_id = std::env::var("AWS_ACCESS_KEY_ID")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                "AWS_ACCESS_KEY_ID environment variable is required to push to s3://".to_owned()
            })?;
        let secret_access_key = std::env::var("AWS_SECRET_ACCESS_KEY")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                "AWS_SECRET_ACCESS_KEY environment variable is required to push to s3://".to_owned()
            })?;
        let session_token = std::env::var("AWS_SESSION_TOKEN")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        Ok(Self {
            access_key_id,
            secret_access_key,
            session_token,
        })
    }

    /// Resolve AWS / Cloudflare R2 credentials from environment variables (`aws-vault` / CI)
    /// and `$AWS_SHARED_CREDENTIALS_FILE` / `~/.aws/credentials` (respecting `?profile=...`
    /// and `AWS_PROFILE`).
    pub fn resolve(explicit_profile: Option<&str>) -> Result<Self, String> {
        let from_file = |profile: &str| -> Option<Self> {
            let path = aws_credentials_file_path()?;
            let contents = std::fs::read_to_string(path).ok()?;
            parse_aws_credentials_ini(&contents, profile)
        };

        // If the `s3://` URI explicitly asked for `?profile=<name>`, honor that profile first.
        if let Some(prof) = explicit_profile {
            if let Some(creds) = from_file(prof) {
                return Ok(creds);
            }
            if let Ok(creds) = Self::from_env() {
                return Ok(creds);
            }
            return Err(format!(
                "AWS credentials for profile '{prof}' not found in AWS_SHARED_CREDENTIALS_FILE / ~/.aws/credentials or environment"
            ));
        }

        // Standard AWS SDK order: env vars first (works seamlessly with `aws-vault` / CI),
        // then `$AWS_SHARED_CREDENTIALS_FILE` / `~/.aws/credentials`.
        if let Ok(creds) = Self::from_env() {
            return Ok(creds);
        }
        let profile = std::env::var("AWS_PROFILE")
            .or_else(|_| std::env::var("AWS_DEFAULT_PROFILE"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "default".to_owned());
        if let Some(creds) = from_file(&profile) {
            return Ok(creds);
        }
        Err(format!(
            "AWS/R2 credentials not found: set AWS_ACCESS_KEY_ID & AWS_SECRET_ACCESS_KEY or configure profile '{profile}' in ~/.aws/credentials (or AWS_SHARED_CREDENTIALS_FILE)"
        ))
    }
}

/// Signed AWS SigV4 request headers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SigV4Headers {
    pub authorization: String,
    pub amz_date: String,
    pub payload_sha256: String,
    pub signature_hex: String,
    pub canonical_request: String,
    pub string_to_sign: String,
}

/// Sign an AWS S3 HTTP request using Signature Version 4 (`AWS4-HMAC-SHA256`).
#[allow(clippy::too_many_arguments)]
pub fn sign_aws_sigv4(
    method: &str,
    host: &str,
    canonical_uri: &str,
    canonical_query: &str,
    region: &str,
    service: &str,
    creds: &AwsCredentials,
    amz_date: &str,
    payload_sha256_hex: &str,
) -> SigV4Headers {
    let date_stamp = amz_date.get(..8).unwrap_or(amz_date);

    let mut header_pairs: Vec<(&str, String)> = vec![
        ("host", host.trim().to_owned()),
        ("x-amz-content-sha256", payload_sha256_hex.to_owned()),
        ("x-amz-date", amz_date.to_owned()),
    ];
    if let Some(ref tok) = creds.session_token {
        header_pairs.push(("x-amz-security-token", tok.clone()));
    }
    header_pairs.sort_by(|a, b| a.0.cmp(b.0));

    let mut canonical_headers = String::new();
    let mut signed_header_names = Vec::with_capacity(header_pairs.len());
    for (k, v) in &header_pairs {
        let _ = writeln!(canonical_headers, "{k}:{v}");
        signed_header_names.push(*k);
    }
    let signed_headers = signed_header_names.join(";");

    let canonical_request = format!(
        "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{payload_sha256_hex}"
    );
    let canonical_req_hash = sha256_hex(canonical_request.as_bytes());
    let credential_scope = format!("{date_stamp}/{region}/{service}/aws4_request");
    let string_to_sign =
        format!("AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{canonical_req_hash}");

    let mut k_secret = Vec::with_capacity(4 + creds.secret_access_key.len());
    k_secret.extend_from_slice(b"AWS4");
    k_secret.extend_from_slice(creds.secret_access_key.as_bytes());

    let k_date = hmac_sha256(&k_secret, date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature_hex = bytes_to_hex(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={}/{credential_scope}, SignedHeaders={signed_headers}, Signature={signature_hex}",
        creds.access_key_id
    );

    SigV4Headers {
        authorization,
        amz_date: amz_date.to_owned(),
        payload_sha256: payload_sha256_hex.to_owned(),
        signature_hex,
        canonical_request,
        string_to_sign,
    }
}

fn current_amz_date() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_amz_date_utc(secs).0
}

fn is_retryable_http_status(code: u16) -> bool {
    matches!(code, 408 | 429 | 500 | 502 | 503 | 504)
}

fn format_http_error_detail(resp_body: &[u8]) -> String {
    let body = String::from_utf8_lossy(resp_body);
    let body = body.trim();
    if body.is_empty() {
        return "empty error response".to_owned();
    }
    if body.len() > 512 {
        let mut end = 512;
        while !body.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}…", &body[..end])
    } else {
        body.to_owned()
    }
}

fn s3_head_exists_with_agent(
    client: &jix_vm::http::Agent,
    s3: &S3Target,
    creds: &AwsCredentials,
    rel_key: &str,
) -> Result<bool, String> {
    let key = s3.object_key(rel_key);
    let (url, host, canonical_uri) = s3.object_url_parts(&key)?;
    let empty_sha = sha256_hex(&[]);
    let mut last_err = String::new();

    for attempt in 0..3u32 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(500 * (1u64 << attempt)));
        }
        let amz_date = current_amz_date();
        let sig = sign_aws_sigv4(
            "HEAD",
            &host,
            &canonical_uri,
            "",
            &s3.region,
            "s3",
            creds,
            &amz_date,
            &empty_sha,
        );

        let mut hdrs: Vec<(&str, &str)> = vec![
            ("Host", host.as_str()),
            ("x-amz-date", sig.amz_date.as_str()),
            ("x-amz-content-sha256", sig.payload_sha256.as_str()),
            ("Authorization", sig.authorization.as_str()),
        ];
        if let Some(ref tok) = creds.session_token {
            hdrs.push(("x-amz-security-token", tok.as_str()));
        }

        match jix_vm::http::head_status_with_agent(
            client,
            &url,
            &hdrs,
            Some(std::time::Duration::from_secs(30)),
        ) {
            Ok(200) => return Ok(true),
            Ok(404) => return Ok(false),
            Ok(other) if is_retryable_http_status(other) => {
                last_err = format!("S3 HEAD '{url}' returned transient HTTP {other}");
            }
            Ok(other) => {
                return Err(format!("S3 HEAD '{url}' returned unexpected HTTP {other}"));
            }
            Err(e) => {
                last_err = format!("S3 HEAD '{url}' failed: {e}");
            }
        }
    }
    Err(last_err)
}

fn s3_head_exists(s3: &S3Target, creds: &AwsCredentials, rel_key: &str) -> Result<bool, String> {
    s3_head_exists_with_agent(jix_vm::http::agent(), s3, creds, rel_key)
}

/// Check existence of `rel_keys` over a pooled in-process HTTP/HTTPS agent so all HEAD
/// requests reuse a single keep-alive TCP/TLS connection with automatic retries on transient errors.
fn s3_head_exists_batch(
    s3: &S3Target,
    creds: &AwsCredentials,
    rel_keys: &[String],
) -> Result<Vec<bool>, String> {
    if rel_keys.is_empty() {
        return Ok(Vec::new());
    }
    let client = jix_vm::http::agent();
    let mut results = Vec::with_capacity(rel_keys.len());
    for rel_key in rel_keys {
        results.push(s3_head_exists_with_agent(client, s3, creds, rel_key)?);
    }
    Ok(results)
}

fn s3_put_object(
    s3: &S3Target,
    creds: &AwsCredentials,
    rel_key: &str,
    body: &[u8],
    content_type: &str,
) -> Result<(), String> {
    let key = s3.object_key(rel_key);
    let (url, host, canonical_uri) = s3.object_url_parts(&key)?;
    let payload_sha = sha256_hex(body);
    let client = jix_vm::http::agent();
    let mut last_err = String::new();

    for attempt in 0..3u32 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(500 * (1u64 << attempt)));
        }
        let amz_date = current_amz_date();
        let sig = sign_aws_sigv4(
            "PUT",
            &host,
            &canonical_uri,
            "",
            &s3.region,
            "s3",
            creds,
            &amz_date,
            &payload_sha,
        );

        let mut hdrs: Vec<(&str, &str)> = vec![
            ("Host", host.as_str()),
            ("Content-Type", content_type),
            ("x-amz-date", sig.amz_date.as_str()),
            ("x-amz-content-sha256", sig.payload_sha256.as_str()),
            ("Authorization", sig.authorization.as_str()),
        ];
        if let Some(ref tok) = creds.session_token {
            hdrs.push(("x-amz-security-token", tok.as_str()));
        }

        match jix_vm::http::put_bytes_with_agent(client, &url, &hdrs, body, None) {
            Ok(resp) if (200..300).contains(&resp.status) => return Ok(()),
            Ok(resp) => {
                let detail = format_http_error_detail(&resp.body);
                let msg = format!("S3 PUT '{url}' failed (HTTP {}): {detail}", resp.status);
                let is_fatal_4xx =
                    (400..500).contains(&resp.status) && !is_retryable_http_status(resp.status);
                if !is_fatal_4xx {
                    last_err = msg;
                    continue;
                }
                return Err(msg);
            }
            Err(e) => {
                last_err = format!("S3 PUT '{url}' failed: {e}");
                continue;
            }
        }
    }
    Err(last_err)
}

fn query_local_path_infos(paths: &[String], cfg: &JixConfig) -> HashMap<String, PathInfo> {
    let mut map = HashMap::new();
    let Ok(mut daemon) = NixDaemonClient::connect_configured(None, cfg) else {
        return map;
    };
    for p in paths {
        if let Ok(Some(info)) = daemon.query_path_info(p) {
            map.insert(p.clone(), info);
        }
    }
    map
}

fn dedup_local_and_unbuilt(paths: &[String]) -> (Vec<String>, Vec<String>) {
    let mut seen = HashSet::with_capacity(paths.len());
    let mut local = Vec::new();
    let mut unbuilt = Vec::new();
    for p in paths {
        if !seen.insert(p.as_str()) {
            continue;
        }
        if Path::new(p).exists() {
            local.push(p.clone());
        } else {
            unbuilt.push(p.clone());
        }
    }
    (local, unbuilt)
}

fn push_via_s3(
    paths: &[String],
    s3: &S3Target,
    opts: &PushOptions,
    cfg: &JixConfig,
) -> Result<String, String> {
    let t0 = Instant::now();
    let display_to = redact_uri_for_display(&opts.to);
    let (local_paths, skipped_unbuilt) = dedup_local_and_unbuilt(paths);
    let compression = opts.effective_compression(s3.compression);

    // Load and validate Ed25519 signing key early (`--secret-key-file` > `JIX_PUSH_SECRET_KEY_FILE` > URI `?secret-key=`)
    let effective_key_file = opts.effective_secret_key_file(s3.secret_key_file.as_deref());
    let signing_key = if let Some(ref key_file) = effective_key_file {
        Some(load_nix_signing_key(key_file)?)
    } else {
        None
    };

    if opts.dry_run {
        let endpoint_desc = s3.endpoint.as_deref().unwrap_or("AWS S3");
        if opts.json {
            let entries: Vec<serde_json::Value> = local_paths
                .iter()
                .map(|p| {
                    let hash = extract_store_hash(p).unwrap_or("unknown");
                    serde_json::json!({
                        "store_path": p,
                        "narinfo_key": s3.object_key(&format!("{hash}.narinfo")),
                    })
                })
                .collect();
            let doc = serde_json::json!({
                "dry_run": true,
                "backend": "s3",
                "to": display_to,
                "bucket": s3.bucket,
                "region": s3.region,
                "endpoint": endpoint_desc,
                "prefix": s3.prefix,
                "profile": s3.profile,
                "compression": compression.as_narinfo_str(),
                "signing_key": signing_key.as_ref().map(NixSigningKey::key_name),
                "would_upload": local_paths.len(),
                "skipped_unbuilt": skipped_unbuilt.len(),
                "paths": entries,
            });
            return serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("failed serializing dry-run JSON: {e}"));
        }
        let mut out = String::new();
        let _ = writeln!(out, "jix push --dry-run -> {display_to}");
        let _ = writeln!(
            out,
            "  bucket:          {} (region: {}, endpoint: {})",
            s3.bucket, s3.region, endpoint_desc
        );
        if !s3.prefix.is_empty() {
            let _ = writeln!(out, "  prefix:          {}", s3.prefix);
        }
        if let Some(ref prof) = s3.profile {
            let _ = writeln!(out, "  profile:         {prof}");
        }
        let _ = writeln!(out, "  compression:     {}", compression.as_narinfo_str());
        let _ = writeln!(
            out,
            "  signing_key:     {}",
            signing_key
                .as_ref()
                .map(NixSigningKey::key_name)
                .unwrap_or("none")
        );
        let _ = writeln!(out, "  would_upload:    {} path(s)", local_paths.len());
        if !skipped_unbuilt.is_empty() {
            let _ = writeln!(out, "  skipped_unbuilt: {}", skipped_unbuilt.len());
        }
        let key_fmt = |p: &str| {
            let hash = extract_store_hash(p).unwrap_or("unknown");
            s3.object_key(&format!("{hash}.narinfo"))
        };
        format_dry_run_path_list(&mut out, &local_paths, opts.no_truncate, Some(&key_fmt));
        return Ok(out);
    }

    let creds = AwsCredentials::resolve(s3.profile.as_deref())?;

    // Ensure `nix-cache-info` exists on the bucket/prefix
    if !s3_head_exists(s3, &creds, "nix-cache-info").unwrap_or(true) {
        let cache_info = b"StoreDir: /nix/store\nWantMassQuery: 1\nPriority: 40\n";
        s3_put_object(s3, &creds, "nix-cache-info", cache_info, "text/plain")?;
    }

    let progress = PushProgressTracker::new(
        opts.progress,
        display_to.clone(),
        local_paths.len(),
        skipped_unbuilt.len(),
    );

    let num_workers = opts.effective_jobs(local_paths.len());
    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(num_workers)
        .build()
    {
        Ok(p) => p,
        Err(e) => {
            progress.on_finish(true);
            return Err(format!("failed creating S3 upload worker pool: {e}"));
        }
    };

    // Phase 1: Batched HTTP/2 HEAD checks (16 keys per reused TCP/TLS connection per worker)
    let mut keyed_paths: Vec<(String, String)> = Vec::with_capacity(local_paths.len());
    for store_path in &local_paths {
        let Some(hash) = extract_store_hash(store_path) else {
            progress.on_finish(true);
            return Err(format!("invalid store path '{store_path}'"));
        };
        keyed_paths.push((format!("{hash}.narinfo"), store_path.clone()));
    }

    type HeadBatchResult = Result<Vec<(String, String, bool)>, String>;
    let head_chunks: Vec<&[(String, String)]> = keyed_paths.chunks(16).collect();
    let head_results: Vec<HeadBatchResult> = pool.install(|| {
        head_chunks
            .par_iter()
            .map(|chunk| {
                let rel_keys: Vec<String> = chunk.iter().map(|(k, _)| k.clone()).collect();
                let exists_vec = s3_head_exists_batch(s3, &creds, &rel_keys)?;
                let mut out = Vec::with_capacity(chunk.len());
                for ((rel_key, store_path), exists) in chunk.iter().zip(exists_vec) {
                    if exists {
                        progress.on_path_cached(store_path);
                    }
                    out.push((rel_key.clone(), store_path.clone(), exists));
                }
                Ok(out)
            })
            .collect()
    });

    let mut already_present = 0usize;
    let mut missing_items: Vec<(String, String)> = Vec::new();
    for res in head_results {
        match res {
            Ok(batch) => {
                for (rel_key, store_path, exists) in batch {
                    if exists {
                        already_present += 1;
                    } else {
                        missing_items.push((rel_key, store_path));
                    }
                }
            }
            Err(e) => {
                progress.on_finish(true);
                return Err(e);
            }
        }
    }

    // Phase 2: Query `PathInfo` lazily ONLY for paths that actually need uploading!
    let missing_paths: Vec<String> = missing_items.iter().map(|(_, p)| p.clone()).collect();
    let path_infos = if missing_paths.is_empty() {
        HashMap::new()
    } else {
        query_local_path_infos(&missing_paths, cfg)
    };

    // Phase 3: Parallel NAR-then-narinfo uploads with RAII `ActiveUploadGuard`
    let signing_key_ref = signing_key.as_ref();
    let upload_results: Vec<Result<(), String>> = pool.install(|| {
        missing_items
            .par_iter()
            .map(|(narinfo_rel, store_path)| {
                let ut = Instant::now();
                let artifact = prepare_store_artifact(
                    store_path,
                    path_infos.get(store_path),
                    compression,
                    signing_key_ref,
                )?;
                let file_size = artifact.nar_info.file_size;
                let nar_size = artifact.nar_info.nar_size;
                let guard = progress.begin_upload(store_path, file_size, nar_size);
                // Upload NAR payload first, then `.narinfo` so cache remains consistent
                if let Err(e) = s3_put_object(
                    s3,
                    &creds,
                    &artifact.nar_info.url,
                    &artifact.compressed_nar,
                    "application/x-nix-nar",
                ) {
                    guard.finish_err(&e);
                    return Err(e);
                }
                let narinfo_body = format_narinfo(&artifact.nar_info);
                if let Err(e) = s3_put_object(
                    s3,
                    &creds,
                    narinfo_rel,
                    narinfo_body.as_bytes(),
                    "text/x-nix-narinfo",
                ) {
                    guard.finish_err(&e);
                    return Err(e);
                }
                guard.finish_ok(ut.elapsed().as_secs_f64() * 1000.0);
                Ok(())
            })
            .collect()
    });

    let mut uploaded = 0usize;
    for res in upload_results {
        match res {
            Ok(()) => uploaded += 1,
            Err(e) => {
                progress.on_finish(true);
                return Err(e);
            }
        }
    }

    let bytes_uploaded = progress.on_finish(false);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if opts.json {
        let doc = serde_json::json!({
            "dry_run": false,
            "backend": "s3",
            "to": display_to,
            "already_present": already_present,
            "uploaded": uploaded,
            "skipped_unbuilt": skipped_unbuilt.len(),
            "bytes_uploaded": bytes_uploaded,
            "avg_mb_per_sec": avg_mb_per_sec(bytes_uploaded, elapsed_ms),
            "compression": compression.as_narinfo_str(),
            "elapsed_ms": (elapsed_ms * 10.0).round() / 10.0,
        });
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("failed serializing push JSON: {e}"));
    }
    let mut out = String::new();
    let _ = writeln!(out, "jix push -> {display_to}");
    let _ = writeln!(out, "  already_present: {already_present}");
    let _ = writeln!(out, "  uploaded:        {uploaded}");
    let _ = writeln!(
        out,
        "  bytes_uploaded:  {}",
        format_bytes_with_rate(bytes_uploaded, elapsed_ms)
    );
    let _ = writeln!(out, "  compression:     {}", compression.as_narinfo_str());
    if !skipped_unbuilt.is_empty() {
        let _ = writeln!(
            out,
            "  skipped_unbuilt: {} (build locally first before pushing)",
            skipped_unbuilt.len()
        );
    }
    let _ = writeln!(out, "  elapsed:         {elapsed_ms:.1}ms");
    Ok(out)
}

// ============================================================================
// Local `file://` Binary Cache Push (`file:///path/to/cache`)
// ============================================================================

fn atomic_write_file(dst: &Path, bytes: &[u8]) -> Result<(), String> {
    static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating dir '{}': {e}", parent.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = dst.file_name().and_then(|s| s.to_str()).unwrap_or("obj");
    let tmp = dst.with_file_name(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| format!("failed writing '{}': {e}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("failed committing '{}': {e}", dst.display()));
    }
    Ok(())
}

struct TempFileCleanup {
    path: Option<PathBuf>,
}

impl TempFileCleanup {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn push_via_file_cache(
    paths: &[String],
    target: &FileCacheTarget,
    opts: &PushOptions,
    cfg: &JixConfig,
) -> Result<String, String> {
    let t0 = Instant::now();
    let display_to = redact_uri_for_display(&opts.to);
    let (local_paths, skipped_unbuilt) = dedup_local_and_unbuilt(paths);
    let compression = opts.effective_compression(target.compression);

    let effective_key_file = opts.effective_secret_key_file(target.secret_key_file.as_deref());
    let signing_key = if let Some(ref key_file) = effective_key_file {
        Some(load_nix_signing_key(key_file)?)
    } else {
        None
    };

    if opts.dry_run {
        if opts.json {
            let entries: Vec<serde_json::Value> = local_paths
                .iter()
                .map(|p| {
                    let hash = extract_store_hash(p).unwrap_or("unknown");
                    serde_json::json!({
                        "store_path": p,
                        "narinfo_path": target.root.join(format!("{hash}.narinfo")).display().to_string(),
                    })
                })
                .collect();
            let doc = serde_json::json!({
                "dry_run": true,
                "backend": "file",
                "to": display_to,
                "root": target.root.display().to_string(),
                "compression": compression.as_narinfo_str(),
                "signing_key": signing_key.as_ref().map(NixSigningKey::key_name),
                "would_upload": local_paths.len(),
                "skipped_unbuilt": skipped_unbuilt.len(),
                "paths": entries,
            });
            return serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("failed serializing dry-run JSON: {e}"));
        }
        let mut out = String::new();
        let _ = writeln!(out, "jix push --dry-run -> {display_to}");
        let _ = writeln!(out, "  directory:       {}", target.root.display());
        let _ = writeln!(out, "  compression:     {}", compression.as_narinfo_str());
        let _ = writeln!(
            out,
            "  signing_key:     {}",
            signing_key
                .as_ref()
                .map(NixSigningKey::key_name)
                .unwrap_or("none")
        );
        let _ = writeln!(out, "  would_upload:    {} path(s)", local_paths.len());
        if !skipped_unbuilt.is_empty() {
            let _ = writeln!(out, "  skipped_unbuilt: {}", skipped_unbuilt.len());
        }
        let key_fmt = |p: &str| {
            let hash = extract_store_hash(p).unwrap_or("unknown");
            format!("{hash}.narinfo")
        };
        format_dry_run_path_list(&mut out, &local_paths, opts.no_truncate, Some(&key_fmt));
        return Ok(out);
    }

    std::fs::create_dir_all(target.root.join("nar")).map_err(|e| {
        format!(
            "failed creating file cache '{}': {e}",
            target.root.display()
        )
    })?;
    let cache_info_path = target.root.join("nix-cache-info");
    if !cache_info_path.exists() {
        atomic_write_file(
            &cache_info_path,
            b"StoreDir: /nix/store\nWantMassQuery: 1\nPriority: 40\n",
        )?;
    }

    let progress = PushProgressTracker::new(
        opts.progress,
        display_to.clone(),
        local_paths.len(),
        skipped_unbuilt.len(),
    );

    // Phase 1: Instant local existence check
    let mut already_present = 0usize;
    let mut missing_items: Vec<(PathBuf, String)> = Vec::new();
    for store_path in &local_paths {
        let Some(hash) = extract_store_hash(store_path) else {
            progress.on_finish(true);
            return Err(format!("invalid store path '{store_path}'"));
        };
        let narinfo_dst = target.root.join(format!("{hash}.narinfo"));
        if narinfo_dst.exists() {
            progress.on_path_cached(store_path);
            already_present += 1;
        } else {
            missing_items.push((narinfo_dst, store_path.clone()));
        }
    }

    // Phase 2: Query `PathInfo` lazily ONLY for missing paths
    let missing_paths: Vec<String> = missing_items.iter().map(|(_, p)| p.clone()).collect();
    let path_infos = if missing_paths.is_empty() {
        HashMap::new()
    } else {
        query_local_path_infos(&missing_paths, cfg)
    };

    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(opts.effective_jobs(missing_items.len()))
        .build()
    {
        Ok(p) => p,
        Err(e) => {
            progress.on_finish(true);
            return Err(format!("failed creating file cache worker pool: {e}"));
        }
    };

    static NAR_TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
    let nar_dir = target.root.join("nar");
    let signing_key_ref = signing_key.as_ref();
    let results: Vec<Result<(), String>> = pool.install(|| {
        missing_items
            .par_iter()
            .map(|(narinfo_dst, store_path)| {
                let ut = Instant::now();
                let seq = NAR_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let tmp_nar = nar_dir.join(format!(".nar.{}.{seq}.tmp", std::process::id()));
                let mut cleanup = TempFileCleanup::new(tmp_nar.clone());
                let tmp_file = std::fs::File::create(&tmp_nar).map_err(|e| {
                    format!("failed creating temp NAR '{}': {e}", tmp_nar.display())
                })?;

                // Stream NAR -> compressor -> HashingWriter -> `.tmp` file in a single pass
                // (zero full-NAR RAM buffer, zero post-compression SHA-256 pass).
                let (mut buf_writer, stats) = stream_serialize_and_compress_nar_into(
                    Path::new(store_path),
                    compression,
                    io::BufWriter::with_capacity(256 * 1024, tmp_file),
                )?;
                buf_writer.flush().map_err(|e| {
                    format!("failed flushing temp NAR '{}': {e}", tmp_nar.display())
                })?;
                drop(buf_writer);

                let nar_info = build_nar_info(
                    store_path,
                    path_infos.get(store_path),
                    &stats,
                    signing_key_ref,
                );
                let guard =
                    progress.begin_upload(store_path, nar_info.file_size, nar_info.nar_size);

                // Commit NAR strictly before `.narinfo` (atomic rename + atomic `.narinfo` write)
                let nar_dst = target.root.join(&nar_info.url);
                if let Err(e) = std::fs::rename(&tmp_nar, &nar_dst) {
                    let msg = format!("failed committing '{}': {e}", nar_dst.display());
                    guard.finish_err(&msg);
                    return Err(msg);
                }
                cleanup.disarm();

                let narinfo_body = format_narinfo(&nar_info);
                if let Err(e) = atomic_write_file(narinfo_dst, narinfo_body.as_bytes()) {
                    guard.finish_err(&e);
                    return Err(e);
                }

                guard.finish_ok(ut.elapsed().as_secs_f64() * 1000.0);
                Ok(())
            })
            .collect()
    });

    let mut uploaded = 0usize;
    for res in results {
        match res {
            Ok(()) => uploaded += 1,
            Err(e) => {
                progress.on_finish(true);
                return Err(e);
            }
        }
    }

    let bytes_uploaded = progress.on_finish(false);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if opts.json {
        let doc = serde_json::json!({
            "dry_run": false,
            "backend": "file",
            "to": display_to,
            "root": target.root.display().to_string(),
            "already_present": already_present,
            "uploaded": uploaded,
            "skipped_unbuilt": skipped_unbuilt.len(),
            "bytes_uploaded": bytes_uploaded,
            "avg_mb_per_sec": avg_mb_per_sec(bytes_uploaded, elapsed_ms),
            "compression": compression.as_narinfo_str(),
            "elapsed_ms": (elapsed_ms * 10.0).round() / 10.0,
        });
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("failed serializing push JSON: {e}"));
    }
    let mut out = String::new();
    let _ = writeln!(out, "jix push -> {display_to}");
    let _ = writeln!(out, "  already_present: {already_present}");
    let _ = writeln!(out, "  uploaded:        {uploaded}");
    let _ = writeln!(
        out,
        "  bytes_uploaded:  {}",
        format_bytes_with_rate(bytes_uploaded, elapsed_ms)
    );
    let _ = writeln!(out, "  compression:     {}", compression.as_narinfo_str());
    if !skipped_unbuilt.is_empty() {
        let _ = writeln!(
            out,
            "  skipped_unbuilt: {} (build locally first before pushing)",
            skipped_unbuilt.len()
        );
    }
    let _ = writeln!(out, "  elapsed:         {elapsed_ms:.1}ms");
    Ok(out)
}

// ============================================================================
// Cachix Binary Cache HTTP API Push (`cachix://<cache-name>`)
// ============================================================================

fn cachix_query_missing_hashes(
    cachix: &CachixTarget,
    token: &str,
    hashes: &[String],
) -> Result<HashSet<String>, String> {
    let url = format!(
        "{}/api/v1/cache/{}/narinfo",
        cachix.api_base, cachix.cache_name
    );
    let body = serde_json::to_string(hashes)
        .map_err(|e| format!("failed serializing Cachix query body: {e}"))?;
    let auth = format!("Bearer {token}");
    let resp = jix_vm::http::post_bytes(
        &url,
        &[
            ("Content-Type", "application/json"),
            ("Authorization", auth.as_str()),
        ],
        body.as_bytes(),
        Some(std::time::Duration::from_secs(60)),
    )
    .map_err(|e| format!("Cachix existence check failed: {e}"))?;

    if !(200..300).contains(&resp.status) {
        let detail = format_http_error_detail(&resp.body);
        return Err(format!(
            "Cachix existence check failed (HTTP {}): {detail}",
            resp.status
        ));
    }

    // Cachix `/api/v1/cache/<name>/narinfo` returns the JSON array of missing store hashes.
    let missing: Vec<String> = serde_json::from_slice(&resp.body)
        .map_err(|e| format!("failed parsing Cachix narinfo response: {e}"))?;
    Ok(missing.into_iter().collect())
}

fn cachix_upload_artifact(
    cachix: &CachixTarget,
    token: &str,
    artifact: &PreparedArtifact,
) -> Result<(), String> {
    let auth = format!("Bearer {token}");
    // 1. Upload compressed NAR stream to Cachix
    let nar_url = format!(
        "{}/api/v1/cache/{}/nar?compression={}",
        cachix.api_base,
        cachix.cache_name,
        artifact.nar_info.compression.as_narinfo_str()
    );
    let nar_resp = jix_vm::http::post_bytes(
        &nar_url,
        &[
            ("Content-Type", "application/octet-stream"),
            ("Authorization", auth.as_str()),
        ],
        &artifact.compressed_nar,
        None,
    )
    .map_err(|e| {
        format!(
            "Cachix NAR upload failed for '{}': {e}",
            artifact.nar_info.store_path
        )
    })?;

    if !(200..300).contains(&nar_resp.status) {
        let detail = format_http_error_detail(&nar_resp.body);
        return Err(format!(
            "Cachix NAR upload failed for '{}' (HTTP {}): {detail}",
            artifact.nar_info.store_path, nar_resp.status
        ));
    }

    // 2. Register `.narinfo` metadata with Cachix
    let suffix = store_path_name(&artifact.nar_info.store_path);
    let refs: Vec<&str> = artifact
        .nar_info
        .references
        .iter()
        .map(|r| r.strip_prefix("/nix/store/").unwrap_or(r.as_str()))
        .collect();
    let payload = serde_json::json!({
        "cStoreHash": artifact.store_hash,
        "cStoreSuffix": suffix,
        "cNarHash": format!("sha256:{}", artifact.nar_info.nar_hash_nix32),
        "cNarSize": artifact.nar_info.nar_size,
        "cFileHash": format!("sha256:{}", artifact.nar_info.file_hash_nix32),
        "cFileSize": artifact.nar_info.file_size,
        "cReferences": refs,
        "cDeriver": artifact.nar_info.deriver.as_deref().map(|d| d.strip_prefix("/nix/store/").unwrap_or(d)).unwrap_or(""),
        "cSig": artifact.nar_info.sig.as_deref().unwrap_or(""),
    });
    let payload_str = serde_json::to_string(&payload)
        .map_err(|e| format!("failed serializing Cachix narinfo JSON: {e}"))?;

    let info_url = format!(
        "{}/api/v1/cache/{}/{}.narinfo",
        cachix.api_base, cachix.cache_name, artifact.store_hash
    );
    let info_resp = jix_vm::http::post_bytes(
        &info_url,
        &[
            ("Content-Type", "application/json"),
            ("Authorization", auth.as_str()),
        ],
        payload_str.as_bytes(),
        Some(std::time::Duration::from_secs(30)),
    )
    .map_err(|e| {
        format!(
            "Cachix narinfo upload failed for '{}': {e}",
            artifact.nar_info.store_path
        )
    })?;
    if !(200..300).contains(&info_resp.status) {
        let detail = format_http_error_detail(&info_resp.body);
        return Err(format!(
            "Cachix narinfo upload failed for '{}' (HTTP {}): {detail}",
            artifact.nar_info.store_path, info_resp.status
        ));
    }

    Ok(())
}

fn push_via_cachix(
    paths: &[String],
    cachix: &CachixTarget,
    opts: &PushOptions,
    cfg: &JixConfig,
) -> Result<String, String> {
    let t0 = Instant::now();
    let display_to = format!("cachix://{}", cachix.cache_name);
    let (local_paths, skipped_unbuilt) = dedup_local_and_unbuilt(paths);
    let compression = opts.effective_compression(None);

    let effective_key_file = opts.effective_secret_key_file(None);
    let signing_key = if let Some(ref key_file) = effective_key_file {
        Some(load_nix_signing_key(key_file)?)
    } else {
        None
    };

    let token = std::env::var("CACHIX_AUTH_TOKEN")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    if opts.dry_run {
        if opts.json {
            let doc = serde_json::json!({
                "dry_run": true,
                "backend": "cachix",
                "to": display_to,
                "auth_token_set": token.is_some(),
                "compression": compression.as_narinfo_str(),
                "signing_key": signing_key.as_ref().map(NixSigningKey::key_name),
                "would_upload": local_paths.len(),
                "skipped_unbuilt": skipped_unbuilt.len(),
                "paths": local_paths,
            });
            return serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("failed serializing dry-run JSON: {e}"));
        }
        let mut out = String::new();
        let _ = writeln!(out, "jix push --dry-run -> {display_to}");
        let _ = writeln!(
            out,
            "  auth_token:      {}",
            if token.is_some() {
                "CACHIX_AUTH_TOKEN set"
            } else {
                "CACHIX_AUTH_TOKEN not set (required for non-dry-run push)"
            }
        );
        let _ = writeln!(out, "  compression:     {}", compression.as_narinfo_str());
        let _ = writeln!(
            out,
            "  signing_key:     {}",
            signing_key
                .as_ref()
                .map(NixSigningKey::key_name)
                .unwrap_or("none")
        );
        let _ = writeln!(out, "  would_upload:    {} path(s)", local_paths.len());
        if !skipped_unbuilt.is_empty() {
            let _ = writeln!(out, "  skipped_unbuilt: {}", skipped_unbuilt.len());
        }
        format_dry_run_path_list(&mut out, &local_paths, opts.no_truncate, None);
        return Ok(out);
    }

    let token = token.ok_or_else(|| {
        format!(
            "CACHIX_AUTH_TOKEN environment variable is required to push to 'cachix://{}' \
             (create an auth token at https://app.cachix.org/personal-auth-tokens)",
            cachix.cache_name
        )
    })?;

    let progress = PushProgressTracker::new(
        opts.progress,
        display_to.clone(),
        local_paths.len(),
        skipped_unbuilt.len(),
    );

    let mut hash_to_path: Vec<(String, String)> = Vec::with_capacity(local_paths.len());
    for p in &local_paths {
        let hash = match extract_store_hash(p) {
            Some(h) => h.to_owned(),
            None => {
                progress.on_finish(true);
                return Err(format!("invalid /nix/store path '{p}'"));
            }
        };
        hash_to_path.push((hash, p.clone()));
    }
    let all_hashes: Vec<String> = hash_to_path.iter().map(|(h, _)| h.clone()).collect();
    let missing_hashes = match cachix_query_missing_hashes(cachix, &token, &all_hashes) {
        Ok(m) => m,
        Err(e) => {
            progress.on_finish(true);
            return Err(e);
        }
    };

    let mut to_upload: Vec<String> = Vec::new();
    for (h, p) in hash_to_path {
        if missing_hashes.contains(&h) {
            to_upload.push(p);
        } else {
            progress.on_path_cached(&p);
        }
    }
    let already_present = local_paths.len().saturating_sub(to_upload.len());

    let path_infos = query_local_path_infos(&to_upload, cfg);
    let signing_key_ref = signing_key.as_ref();

    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(opts.effective_jobs(to_upload.len()))
        .build()
    {
        Ok(p) => p,
        Err(e) => {
            progress.on_finish(true);
            return Err(format!("failed creating Cachix upload worker pool: {e}"));
        }
    };

    let results: Vec<Result<(), String>> = pool.install(|| {
        to_upload
            .par_iter()
            .map(|store_path| {
                let ut = Instant::now();
                let artifact = prepare_store_artifact(
                    store_path,
                    path_infos.get(store_path),
                    compression,
                    signing_key_ref,
                )?;
                let file_size = artifact.nar_info.file_size;
                let nar_size = artifact.nar_info.nar_size;
                let guard = progress.begin_upload(store_path, file_size, nar_size);
                if let Err(e) = cachix_upload_artifact(cachix, &token, &artifact) {
                    guard.finish_err(&e);
                    return Err(e);
                }
                guard.finish_ok(ut.elapsed().as_secs_f64() * 1000.0);
                Ok(())
            })
            .collect()
    });
    for res in results {
        if let Err(e) = res {
            progress.on_finish(true);
            return Err(e);
        }
    }

    let bytes_uploaded = progress.on_finish(false);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if opts.json {
        let doc = serde_json::json!({
            "dry_run": false,
            "backend": "cachix",
            "to": display_to,
            "already_present": already_present,
            "uploaded": to_upload.len(),
            "skipped_unbuilt": skipped_unbuilt.len(),
            "bytes_uploaded": bytes_uploaded,
            "avg_mb_per_sec": avg_mb_per_sec(bytes_uploaded, elapsed_ms),
            "compression": compression.as_narinfo_str(),
            "elapsed_ms": (elapsed_ms * 10.0).round() / 10.0,
        });
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("failed serializing push JSON: {e}"));
    }
    let mut out = String::new();
    let _ = writeln!(out, "jix push -> {display_to}");
    let _ = writeln!(out, "  already_present: {already_present}");
    let _ = writeln!(out, "  uploaded:        {}", to_upload.len());
    let _ = writeln!(
        out,
        "  bytes_uploaded:  {}",
        format_bytes_with_rate(bytes_uploaded, elapsed_ms)
    );
    let _ = writeln!(out, "  compression:     {}", compression.as_narinfo_str());
    if !skipped_unbuilt.is_empty() {
        let _ = writeln!(
            out,
            "  skipped_unbuilt: {} (build locally first before pushing)",
            skipped_unbuilt.len()
        );
    }
    let _ = writeln!(out, "  elapsed:         {elapsed_ms:.1}ms");
    Ok(out)
}

/// Gather deduplicated `(out_path, label)` pairs to push (in dependency-first order when
/// `include_deps` is true).
fn collect_push_targets(
    vm: &Vm,
    root_drv: &str,
    include_deps: bool,
) -> Result<Vec<(String, String)>, String> {
    let parsed = load_drv(vm, root_drv)?;

    let mut seen = HashSet::new();
    let mut targets = Vec::new();
    if include_deps {
        for (_drv, out_path, label) in collect_drv_closure(vm, root_drv) {
            if !out_path.is_empty() && seen.insert(out_path.clone()) {
                targets.push((out_path, label));
            }
        }
    } else {
        let name = parsed
            .env
            .get("name")
            .cloned()
            .unwrap_or_else(|| store_path_name(root_drv).to_owned());
        for (out_name, (out_path, _, _)) in parsed.outputs {
            if !out_path.is_empty() && seen.insert(out_path.clone()) {
                let label = if out_name == "out" {
                    name.clone()
                } else {
                    format!("{name}:{out_name}")
                };
                targets.push((out_path, label));
            }
        }
    }
    Ok(targets)
}

/// Extract the `<name>` suffix from `/nix/store/<32-char-hash>-<name>`.
fn store_path_name(store_path: &str) -> &str {
    let base = store_path.rsplit('/').next().unwrap_or(store_path);
    if base.len() > 33 && base.as_bytes()[32] == b'-' {
        &base[33..]
    } else {
        base
    }
}

/// Extract the 32-character Nix store hash from `/nix/store/<32-char-hash>-<name>`.
pub fn extract_store_hash(store_path: &str) -> Option<&str> {
    let rest = store_path.strip_prefix("/nix/store/")?;
    if rest.len() > 33 && rest.as_bytes()[32] == b'-' {
        Some(&rest[..32])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jix_vm::PendingDrv;
    use std::collections::BTreeMap;

    fn fake_pending(drv_path: &str, aterm: &str) -> PendingDrv {
        PendingDrv {
            drv_path: drv_path.to_owned(),
            suffix: store_path_name(drv_path).to_owned(),
            aterm: aterm.to_owned(),
            modulo_hash: String::new(),
            refs: Vec::new(),
            input_drvs: Vec::new(),
            outputs: BTreeMap::new(),
        }
    }

    #[test]
    fn store_path_name_strips_hash_prefix() {
        assert_eq!(
            store_path_name("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-2.12.1"),
            "hello-2.12.1"
        );
        assert_eq!(store_path_name("/tmp/plain-file"), "plain-file");
    }

    #[test]
    fn collect_push_targets_respects_include_deps() {
        let mut vm = Vm::new();
        let dep_drv = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-dep-1.0.drv";
        let root_drv = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0.drv";

        let dep_aterm = r#"Derive([("out","/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-dep-1.0","","")],[],[],"x86_64-linux","/bin/sh",[],[("name","dep-1.0")])"#;
        let root_aterm = format!(
            r#"Derive([("out","/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0","","")],[("{dep_drv}",["out"])],[],"x86_64-linux","/bin/sh",[],[("name","app-1.0")])"#
        );

        vm.pending_drvs
            .insert(dep_drv.to_owned(), fake_pending(dep_drv, dep_aterm));
        vm.pending_drvs
            .insert(root_drv.to_owned(), fake_pending(root_drv, &root_aterm));

        let root_only = collect_push_targets(&vm, root_drv, false).unwrap();
        assert_eq!(root_only.len(), 1);
        assert_eq!(
            root_only[0].0,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0"
        );

        let with_deps = collect_push_targets(&vm, root_drv, true).unwrap();
        assert_eq!(with_deps.len(), 2);
        assert_eq!(
            with_deps[0].0,
            "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-dep-1.0"
        );
        assert_eq!(
            with_deps[1].0,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0"
        );
    }

    #[test]
    fn s3_uri_parsing_and_url_construction() {
        let t1 = parse_s3_uri("s3://my-nix-cache", None, Some("eu-west-1")).unwrap();
        assert_eq!(t1.bucket, "my-nix-cache");
        assert_eq!(t1.prefix, "");
        assert_eq!(t1.region, "eu-west-1");
        assert_eq!(t1.endpoint, None);
        let (url, host, uri) = t1.object_url_parts("abc.narinfo").unwrap();
        assert_eq!(
            url,
            "https://my-nix-cache.s3.eu-west-1.amazonaws.com/abc.narinfo"
        );
        assert_eq!(host, "my-nix-cache.s3.eu-west-1.amazonaws.com");
        assert_eq!(uri, "/abc.narinfo");

        // Cloudflare R2 / MinIO custom endpoint with prefix
        let t2 = parse_s3_uri(
            "s3://r2-bucket/nix/prod/",
            Some("https://acct123.r2.cloudflarestorage.com/"),
            Some("auto"),
        )
        .unwrap();
        assert_eq!(t2.bucket, "r2-bucket");
        assert_eq!(t2.prefix, "nix/prod");
        assert_eq!(t2.region, "auto");
        let key = t2.object_key("nar/xyz.nar.zst");
        assert_eq!(key, "nix/prod/nar/xyz.nar.zst");
        let (url2, host2, uri2) = t2.object_url_parts(&key).unwrap();
        assert_eq!(
            url2,
            "https://acct123.r2.cloudflarestorage.com/r2-bucket/nix/prod/nar/xyz.nar.zst"
        );
        assert_eq!(host2, "acct123.r2.cloudflarestorage.com");
        assert_eq!(uri2, "/r2-bucket/nix/prod/nar/xyz.nar.zst");

        // Query parameters supported when CLI flags omitted (Cloudflare R2 + AWS S3 + nixcache POG_URI)
        let t3 = parse_s3_uri(
            "s3://local-bucket/cache?region=us-west-2&endpoint=http://127.0.0.1:9000",
            None,
            None,
        )
        .unwrap();
        assert_eq!(t3.region, "us-west-2");
        assert_eq!(t3.endpoint.as_deref(), Some("http://127.0.0.1:9000"));

        let t4 = parse_s3_uri(
            "s3://g7c-cache?endpoint=acct999.r2.cloudflarestorage.com&region=auto&profile=r2&compression=xz&secret-key=%2Ftmp%2Fcache.priv.pem",
            None,
            None,
        )
        .unwrap();
        assert_eq!(t4.bucket, "g7c-cache");
        assert_eq!(t4.region, "auto");
        assert_eq!(
            t4.endpoint.as_deref(),
            Some("https://acct999.r2.cloudflarestorage.com")
        );
        assert_eq!(t4.profile.as_deref(), Some("r2"));
        assert_eq!(t4.compression, Some(PushCompression::Xz));
        assert_eq!(
            t4.secret_key_file,
            Some(PathBuf::from("/tmp/cache.priv.pem"))
        );

        let creds_ini = r#"
# Personal R2 + Work AWS profiles
[default]
aws_access_key_id = AKIA_DEFAULT
aws_secret_access_key = SECRET_DEFAULT

[r2]
aws_access_key_id = R2_KEY_123
aws_secret_access_key = R2_SECRET_456
aws_session_token = R2_TOK_789
"#;
        let def_c = parse_aws_credentials_ini(creds_ini, "default").unwrap();
        assert_eq!(def_c.access_key_id, "AKIA_DEFAULT");
        assert_eq!(def_c.secret_access_key, "SECRET_DEFAULT");
        assert_eq!(def_c.session_token, None);

        let r2_c = parse_aws_credentials_ini(creds_ini, "r2").unwrap();
        assert_eq!(r2_c.access_key_id, "R2_KEY_123");
        assert_eq!(r2_c.secret_access_key, "R2_SECRET_456");
        assert_eq!(r2_c.session_token.as_deref(), Some("R2_TOK_789"));
        assert!(parse_aws_credentials_ini(creds_ini, "missing").is_none());

        assert!(parse_s3_uri("s3://", None, None).is_err());
        assert!(parse_s3_uri("https://example.com", None, None).is_err());
    }

    #[test]
    fn cachix_uri_parsing() {
        let c = parse_cachix_uri("cachix://my-team-cache").unwrap();
        assert_eq!(c.cache_name, "my-team-cache");
        assert_eq!(c.api_base, "https://cachix.org");

        let c2 = parse_cachix_uri("cachix://jix_ci/").unwrap();
        assert_eq!(c2.cache_name, "jix_ci");

        assert!(parse_cachix_uri("cachix://").is_err());
        assert!(parse_cachix_uri("cachix://bad/nested").is_err());
        assert!(parse_cachix_uri("cachix://bad space").is_err());
        assert!(parse_cachix_uri("s3://bucket").is_err());
    }

    #[test]
    fn rfc4231_hmac_sha256_and_aws_sigv4_official_vector() {
        // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            bytes_to_hex(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // AWS S3 Signature Version 4 official documentation example:
        // GET /test.txt on examplebucket.s3.amazonaws.com, us-east-1, 20130524T000000Z
        let creds = AwsCredentials {
            access_key_id: "AKIAIOSFODNN7EXAMPLE".to_owned(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_owned(),
            session_token: None,
        };
        let empty_sha = sha256_hex(&[]);
        assert_eq!(
            empty_sha,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        // AWS S3 Signature Version 4 official documentation Example 3 (GET Bucket Lifecycle):
        // GET /?lifecycle= on examplebucket.s3.amazonaws.com, us-east-1, 20130524T000000Z
        let lifecycle = sign_aws_sigv4(
            "GET",
            "examplebucket.s3.amazonaws.com",
            "/",
            "lifecycle=",
            "us-east-1",
            "s3",
            &creds,
            "20130524T000000Z",
            &empty_sha,
        );
        assert_eq!(
            lifecycle.signature_hex,
            "fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"
        );
        assert_eq!(
            lifecycle.authorization,
            "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature=fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"
        );

        // Standard 3-header object GET without Range header
        let signed = sign_aws_sigv4(
            "GET",
            "examplebucket.s3.amazonaws.com",
            "/test.txt",
            "",
            "us-east-1",
            "s3",
            &creds,
            "20130524T000000Z",
            &empty_sha,
        );
        assert_eq!(
            signed.canonical_request,
            "GET\n/test.txt\n\nhost:examplebucket.s3.amazonaws.com\nx-amz-content-sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\nx-amz-date:20130524T000000Z\n\nhost;x-amz-content-sha256;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            signed.signature_hex,
            "df548e2ce037944d03f3e68682813b093763996d597cf890ca3d9037fd231eb4"
        );

        // Verify UTC timestamp formatting (2013-05-24T00:00:00Z = 1369353600)
        assert_eq!(
            format_amz_date_utc(1_369_353_600),
            ("20130524T000000Z".to_owned(), "20130524".to_owned())
        );
    }

    #[test]
    fn narinfo_formatting_and_fingerprint() {
        let info = NarInfo {
            store_path: "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-2.12.1".to_owned(),
            url: "nar/1abc2def.nar.zst".to_owned(),
            compression: PushCompression::Zstd,
            file_hash_nix32: "1abc2def".to_owned(),
            file_size: 4096,
            nar_hash_nix32: "0xyz9876".to_owned(),
            nar_size: 16384,
            references: vec![
                "/nix/store/cccccccccccccccccccccccccccccccc-glibc-2.40".to_owned(),
                "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-gcc-lib-14".to_owned(),
            ],
            deriver: Some(
                "/nix/store/dddddddddddddddddddddddddddddddd-hello-2.12.1.drv".to_owned(),
            ),
            sig: Some("mycache.example.org-1:AAAA==".to_owned()),
        };

        let rendered = format_narinfo(&info);
        let expected = "\
StorePath: /nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-2.12.1
URL: nar/1abc2def.nar.zst
Compression: zstd
FileHash: sha256:1abc2def
FileSize: 4096
NarHash: sha256:0xyz9876
NarSize: 16384
References: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-gcc-lib-14 cccccccccccccccccccccccccccccccc-glibc-2.40
Deriver: dddddddddddddddddddddddddddddddd-hello-2.12.1.drv
Sig: mycache.example.org-1:AAAA==
";
        assert_eq!(rendered, expected);

        assert_eq!(
            narinfo_fingerprint(&info),
            "1;/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-2.12.1;sha256:0xyz9876;16384;/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-gcc-lib-14,/nix/store/cccccccccccccccccccccccccccccccc-glibc-2.40"
        );

        assert_eq!(
            parse_nix_secret_key_name("cache.local-1:c2VjcmV0").unwrap(),
            "cache.local-1"
        );
        assert!(parse_nix_secret_key_name("no-colon").is_err());
    }

    #[test]
    fn serialize_nar_regular_file_and_dry_run_outputs() {
        let tmp = std::env::temp_dir().join(format!("jix-push-nar-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let file = tmp.join("hello.txt");
        std::fs::write(&file, b"hello nix\n").unwrap();

        let nar = serialize_nar(&file).unwrap();
        // Starts with nix-archive-1 framed string (13 bytes, padded to 16)
        assert_eq!(&nar[..8], &(13u64.to_le_bytes()));
        assert_eq!(&nar[8..21], b"nix-archive-1");
        assert!(nar.len().is_multiple_of(8));

        // Verify dry-run works cleanly for S3 and Cachix without network or credentials
        let cfg = JixConfig::default();
        let s3_opts = PushOptions {
            to: "s3://my-bucket/cache".to_owned(),
            include_deps: true,
            endpoint: Some("https://r2.example.com".to_owned()),
            region: Some("auto".to_owned()),
            compression: Some(PushCompression::Zstd),
            secret_key_file: None,
            dry_run: true,
            progress: PushProgressMode::None,
            json: false,
            no_truncate: false,
            jobs: None,
        };
        let s3_dry =
            push_store_paths_with_options(&[file.to_string_lossy().into_owned()], &s3_opts, &cfg)
                .unwrap();
        assert!(s3_dry.contains("jix push --dry-run -> s3://my-bucket/cache"));
        assert!(s3_dry.contains("https://r2.example.com"));

        let cachix_opts = PushOptions {
            to: "cachix://my-cache".to_owned(),
            include_deps: true,
            endpoint: None,
            region: None,
            compression: Some(PushCompression::Zstd),
            secret_key_file: None,
            dry_run: true,
            progress: PushProgressMode::None,
            json: false,
            no_truncate: false,
            jobs: None,
        };
        let cachix_dry = push_store_paths_with_options(
            &[file.to_string_lossy().into_owned()],
            &cachix_opts,
            &cfg,
        )
        .unwrap();
        assert!(cachix_dry.contains("jix push --dry-run -> cachix://my-cache"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn native_ed25519_narinfo_signing_end_to_end() {
        let tmp =
            std::env::temp_dir().join(format!("jix-push-ed25519-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let file = tmp.join("hello.txt");
        std::fs::write(&file, b"hello nix\n").unwrap();

        let key_file = tmp.join("cache.sec");
        std::fs::write(
            &key_file,
            "jix-test-1:Ze29c9euOQEeGSMAcpVVEkLr7NcHQZmXNTDNwV5ZtoqNpA/PdMBDA7bdPyPZz2iz+65moXjYdjrenduHnjEiiA==\n",
        )
        .unwrap();

        let key = load_nix_signing_key(&key_file).unwrap();
        assert_eq!(key.key_name(), "jix-test-1");
        assert_eq!(
            key.public_key_nix(),
            "jix-test-1:jaQPz3TAQwO23T8j2c9os/uuZqF42HY63p3bh54xIog="
        );

        let nar = serialize_nar(&file).unwrap();
        let nar_size = nar.len() as u64;
        let nar_hash_nix32 = encode_nix_base32(&sha256_bytes(&nar));
        assert_eq!(nar_size, 128);
        assert_eq!(
            nar_hash_nix32,
            "0qd9gwb4fpfkzh40a160wq4ibxyfd5c6saxyxi0gaasickdn6s7n"
        );

        let mut info = NarInfo {
            store_path: concat!("/nix/store/", "lp8nmnbkyv6z6fhl5izaq4l1v6z2qq1x-hello.txt")
                .to_owned(),
            url: format!("nar/{nar_hash_nix32}.nar"),
            compression: PushCompression::None,
            file_hash_nix32: nar_hash_nix32.clone(),
            file_size: nar_size,
            nar_hash_nix32,
            nar_size,
            references: Vec::new(),
            deriver: None,
            sig: None,
        };
        let sig = sign_narinfo(&info, &key);
        assert_eq!(
            sig,
            "jix-test-1:jwxO3MyYCR6AY76OeKl8/Rc0LjY28Vz8DUsExRLo1f+kqibxfQxpenaGkG6xv8ZpURMKxjDu6sn5FlaIcmi6CQ=="
        );
        info.sig = Some(sig.clone());
        let rendered = format_narinfo(&info);
        assert!(rendered.contains(&format!("Sig: {sig}\n")));

        // Verify dry-run validates real Ed25519 secret key file cleanly without invoking `nix`.
        let cfg = JixConfig::default();
        let s3_opts = PushOptions {
            to: "s3://my-bucket/cache".to_owned(),
            include_deps: true,
            endpoint: None,
            region: Some("us-east-1".to_owned()),
            compression: Some(PushCompression::Zstd),
            secret_key_file: Some(key_file.clone()),
            dry_run: true,
            progress: PushProgressMode::None,
            json: false,
            no_truncate: false,
            jobs: None,
        };
        let s3_dry =
            push_store_paths_with_options(&[file.to_string_lossy().into_owned()], &s3_opts, &cfg)
                .unwrap();
        assert!(s3_dry.contains("signing_key:     jix-test-1"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn compress_nar_bytes_handles_large_payload_exceeding_os_pipe_buffer() {
        // Generate 2 MiB of high-entropy pseudo-random bytes so the compressed output (~2 MiB)
        // vastly exceeds Linux (64 KiB) and macOS (16–64 KiB) OS pipe buffers; sequential
        // stdin-write-then-wait deadlocks permanently on this input.
        let mut payload = Vec::with_capacity(2 * 1024 * 1024);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..(2 * 1024 * 1024 / 8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            payload.extend_from_slice(&state.to_le_bytes());
        }

        let (compressed, used) = compress_nar_bytes(&payload, PushCompression::Zstd).unwrap();
        assert!(
            compressed.len() > 256 * 1024,
            "expected >256 KiB output to exercise concurrent stdin/stdout draining, got {}",
            compressed.len()
        );
        if used == PushCompression::Zstd {
            // Verify zstd frame magic header (`28 B5 2F FD`)
            assert_eq!(&compressed[..4], &[0x28, 0xB5, 0x2F, 0xFD]);
        }
    }

    #[test]
    fn s3_put_object_sends_exact_content_length_without_chunked_encoding() {
        use std::io::Read;
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            let mut captured = Vec::new();
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut header_buf = Vec::new();
                let mut byte = [0u8; 1];
                while !header_buf.ends_with(b"\r\n\r\n") {
                    stream.read_exact(&mut byte).unwrap();
                    header_buf.push(byte[0]);
                }
                let header_str = String::from_utf8(header_buf).unwrap();
                let mut content_len = 0usize;
                for line in header_str.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0u8; content_len];
                stream.read_exact(&mut body).unwrap();
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .unwrap();
                captured.push((header_str, body));
            }
            captured
        });

        let s3 = S3Target {
            bucket: "test-bucket".to_owned(),
            prefix: String::new(),
            region: "auto".to_owned(),
            endpoint: Some(format!("http://{addr}")),
            profile: None,
            secret_key_file: None,
            compression: Some(PushCompression::Zstd),
        };
        let creds = AwsCredentials {
            access_key_id: "AKIAEXAMPLE".to_owned(),
            secret_access_key: "secret".to_owned(),
            session_token: None,
        };

        let big_payload: Vec<u8> = (0..(256 * 1024)).map(|i| (i % 251) as u8).collect();
        s3_put_object(
            &s3,
            &creds,
            "nar/test.nar.zst",
            &big_payload,
            "application/x-nix-nar",
        )
        .unwrap();
        s3_put_object(&s3, &creds, "nar/empty.nar", &[], "application/x-nix-nar").unwrap();

        let captured = server.join().unwrap();
        assert_eq!(captured.len(), 2);

        let (hdr_big, body_big) = &captured[0];
        let hdr_big_lower = hdr_big.to_ascii_lowercase();
        assert!(
            hdr_big_lower.contains("content-length: 262144\r\n"),
            "missing exact Content-Length:\n{hdr_big}"
        );
        assert!(
            !hdr_big_lower.contains("transfer-encoding:"),
            "must NOT send Transfer-Encoding: chunked (R2 rejects with HTTP 400):\n{hdr_big}"
        );
        assert!(
            !hdr_big_lower.contains("expect:"),
            "must NOT send Expect header:\n{hdr_big}"
        );
        assert!(
            hdr_big_lower.contains(&format!(
                "x-amz-content-sha256: {}\r\n",
                sha256_hex(&big_payload)
            )),
            "missing matching x-amz-content-sha256:\n{hdr_big}"
        );
        assert_eq!(body_big, &big_payload);

        let (hdr_empty, body_empty) = &captured[1];
        let hdr_empty_lower = hdr_empty.to_ascii_lowercase();
        assert!(
            hdr_empty_lower.contains("content-length: 0\r\n"),
            "missing Content-Length: 0:\n{hdr_empty}"
        );
        assert!(!hdr_empty_lower.contains("transfer-encoding:"));
        assert!(body_empty.is_empty());
    }

    #[test]
    fn s3_put_object_surfaces_http_400_xml_body_without_retrying() {
        use std::io::Read;
        use std::net::TcpListener;
        use std::sync::Arc;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_srv = Arc::clone(&attempts);

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            attempts_srv.fetch_add(1, Ordering::SeqCst);
            // Drain the complete HTTP request (headers + Content-Length body) before
            // closing so macOS/BSD TCP does not emit a TCP RST that wipes out the 400
            // response in curl's receive buffer.
            let mut header_buf = Vec::new();
            let mut byte = [0u8; 1];
            while !header_buf.ends_with(b"\r\n\r\n") {
                if stream.read_exact(&mut byte).is_err() {
                    break;
                }
                header_buf.push(byte[0]);
            }
            let header_str = String::from_utf8_lossy(&header_buf);
            let mut content_len = 0usize;
            for line in header_str.lines().skip(1) {
                if let Some((k, v)) = line.split_once(':')
                    && k.eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
            if content_len > 0 {
                let mut body = vec![0u8; content_len];
                let _ = stream.read_exact(&mut body);
            }
            let xml = "<Error><Code>InvalidRequest</Code><Message>Rejected by R2</Message></Error>";
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{xml}",
                xml.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
            let _ = stream.shutdown(std::net::Shutdown::Write);
        });

        let s3 = S3Target {
            bucket: "test-bucket".to_owned(),
            prefix: String::new(),
            region: "auto".to_owned(),
            endpoint: Some(format!("http://{addr}")),
            profile: None,
            secret_key_file: None,
            compression: None,
        };
        let creds = AwsCredentials {
            access_key_id: "AKIAEXAMPLE".to_owned(),
            secret_access_key: "secret".to_owned(),
            session_token: None,
        };

        let err = s3_put_object(
            &s3,
            &creds,
            "nar/bad.nar.zst",
            &vec![0x55u8; 128 * 1024],
            "application/x-nix-nar",
        )
        .unwrap_err();
        server.join().unwrap();

        assert_eq!(
            attempts.load(Ordering::SeqCst),
            1,
            "HTTP 400 must fail immediately without retrying"
        );
        assert!(err.contains("HTTP 400"), "expected HTTP 400 in: {err}");
        assert!(
            err.contains("<Code>InvalidRequest</Code>"),
            "expected S3/R2 XML error body in: {err}"
        );
    }

    #[test]
    fn redact_uri_for_display_masks_secret_params() {
        assert_eq!(
            redact_uri_for_display(
                "s3://my-cache?profile=cloudflare&endpoint=https://r2.example.com&secret-key=/etc/nix/cache.sec&compression=zstd"
            ),
            "s3://my-cache?profile=cloudflare&endpoint=https://r2.example.com&secret-key=***&compression=zstd"
        );
        assert_eq!(
            redact_uri_for_display("file:///tmp/cache?token=abc123&compression=none"),
            "file:///tmp/cache?token=***&compression=none"
        );
        assert_eq!(
            redact_uri_for_display("ssh-ng://builder@host"),
            "ssh-ng://builder@host"
        );
    }

    #[test]
    fn file_cache_push_end_to_end_with_signing_and_dry_run_json() {
        let tmp = std::env::temp_dir().join(format!("jix-file-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let cache_dir = tmp.join("cache");
        let fake_store = tmp.join("store");
        std::fs::create_dir_all(&fake_store).unwrap();

        // Create 25 fake store-shaped paths to verify `--no-truncate` and `--json` dry-run!
        let mut fake_paths = Vec::new();
        for i in 0..25usize {
            let p = fake_store.join(format!("{i:032}-pkg-{i}"));
            std::fs::write(&p, format!("payload-{i}\n")).unwrap();
            fake_paths.push(p.to_string_lossy().into_owned());
        }

        let key_file = tmp.join("cache.sec");
        std::fs::write(
            &key_file,
            "jix-test-1:Ze29c9euOQEeGSMAcpVVEkLr7NcHQZmXNTDNwV5ZtoqNpA/PdMBDA7bdPyPZz2iz+65moXjYdjrenduHnjEiiA==\n",
        )
        .unwrap();

        let uri = format!(
            "file://{}?compression=none&secret-key={}",
            cache_dir.display(),
            key_file.display()
        );
        let cfg = JixConfig::default();

        // 1. Default dry-run redacts secret-key and truncates at 20
        let dry_default = push_store_paths_with_options(
            &fake_paths,
            &PushOptions {
                to: uri.clone(),
                include_deps: false,
                endpoint: None,
                region: None,
                compression: None,
                secret_key_file: None,
                dry_run: true,
                progress: PushProgressMode::None,
                json: false,
                no_truncate: false,
                jobs: None,
            },
            &cfg,
        )
        .unwrap();
        assert!(dry_default.contains("secret-key=***"));
        assert!(!dry_default.contains("cache.sec"));
        assert!(dry_default.contains("... and 5 more"));

        // 2. `--no-truncate` prints all 25 paths
        let dry_full = push_store_paths_with_options(
            &fake_paths,
            &PushOptions {
                to: uri.clone(),
                include_deps: false,
                endpoint: None,
                region: None,
                compression: None,
                secret_key_file: None,
                dry_run: true,
                progress: PushProgressMode::None,
                json: false,
                no_truncate: true,
                jobs: None,
            },
            &cfg,
        )
        .unwrap();
        assert!(!dry_full.contains("... and"));
        assert!(dry_full.contains("pkg-24"));

        // 3. `--dry-run --json` returns full structured JSON with all 25 paths and redacted URI
        let dry_json_str = push_store_paths_with_options(
            &fake_paths,
            &PushOptions {
                to: uri.clone(),
                include_deps: false,
                endpoint: None,
                region: None,
                compression: None,
                secret_key_file: None,
                dry_run: true,
                progress: PushProgressMode::None,
                json: true,
                no_truncate: false,
                jobs: None,
            },
            &cfg,
        )
        .unwrap();
        let dry_json: serde_json::Value = serde_json::from_str(&dry_json_str).unwrap();
        assert_eq!(dry_json["backend"], "file");
        assert_eq!(dry_json["would_upload"], 25);
        assert_eq!(dry_json["paths"].as_array().unwrap().len(), 25);
        assert!(dry_json["to"].as_str().unwrap().contains("secret-key=***"));

        // 4. Actual push to `file://` creates `nix-cache-info`, NARs, and signed `.narinfo`s.
        let real_store_files: Vec<String> = std::fs::read_dir("/nix/store")
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .filter_map(|e| {
                let p = e.path();
                let meta = std::fs::symlink_metadata(&p).ok()?;
                if meta.is_file() && meta.len() < 8192 {
                    let s = p.to_string_lossy().into_owned();
                    if extract_store_hash(&s).is_some() {
                        return Some(s);
                    }
                }
                None
            })
            .take(2)
            .collect();

        if !real_store_files.is_empty() {
            let expected = real_store_files.len();
            let first_push = push_store_paths_with_options(
                &real_store_files,
                &PushOptions {
                    to: uri.clone(),
                    include_deps: false,
                    endpoint: None,
                    region: None,
                    compression: None,
                    secret_key_file: None,
                    dry_run: false,
                    progress: PushProgressMode::None,
                    json: true,
                    no_truncate: false,
                    jobs: None,
                },
                &cfg,
            )
            .unwrap();
            let first_json: serde_json::Value = serde_json::from_str(&first_push).unwrap();
            assert_eq!(first_json["uploaded"], expected);
            assert_eq!(first_json["already_present"], 0);
            assert!(cache_dir.join("nix-cache-info").exists());
            let hash0 = extract_store_hash(&real_store_files[0]).unwrap();
            let narinfo0 =
                std::fs::read_to_string(cache_dir.join(format!("{hash0}.narinfo"))).unwrap();
            assert!(narinfo0.contains("Sig: jix-test-1:"));

            // 5. Second push hits cache for all paths!
            let second_push = push_store_paths_with_options(
                &real_store_files,
                &PushOptions {
                    to: uri,
                    include_deps: false,
                    endpoint: None,
                    region: None,
                    compression: None,
                    secret_key_file: None,
                    dry_run: false,
                    progress: PushProgressMode::None,
                    json: true,
                    no_truncate: false,
                    jobs: None,
                },
                &cfg,
            )
            .unwrap();
            let second_json: serde_json::Value = serde_json::from_str(&second_push).unwrap();
            assert_eq!(second_json["uploaded"], 0);
            assert_eq!(second_json["already_present"], expected);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn push_progress_tracker_emits_expected_ndjson_events() {
        let tracker =
            PushProgressTracker::new_recording_json("s3://bucket?secret-key=***".to_owned(), 2, 0);
        tracker.on_path_cached("/nix/store/00000000000000000000000000000000-cached");
        tracker.on_path_uploading(
            "/nix/store/11111111111111111111111111111111-fresh",
            4096,
            8192,
        );
        tracker.on_path_uploaded(
            "/nix/store/11111111111111111111111111111111-fresh",
            4096,
            8192,
            12.3,
        );
        let bytes = tracker.on_finish(false);
        assert_eq!(bytes, 4096);

        let events: Vec<serde_json::Value> = tracker
            .take_recorded_events()
            .into_iter()
            .map(|l| serde_json::from_str(&l).unwrap())
            .collect();
        let kinds: Vec<&str> = events
            .iter()
            .map(|e| e["event"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            vec![
                "closure_resolved",
                "path_cached",
                "path_uploading",
                "path_uploaded",
                "summary"
            ]
        );
        assert_eq!(events[4]["uploaded"], 1);
        assert_eq!(events[4]["already_present"], 1);
        assert_eq!(events[4]["bytes_uploaded"], 4096);
    }

    #[test]
    fn push_progress_active_guard_clears_active_on_error_and_emits_path_failed() {
        let tracker = PushProgressTracker::new_recording_json("s3://bucket".to_owned(), 2, 0);
        {
            let guard = tracker.begin_upload(
                "/nix/store/11111111111111111111111111111111-failpkg",
                1024,
                2048,
            );
            assert_eq!(tracker.state.lock().active.len(), 1);
            guard.finish_err("HTTP 503");
        }
        assert!(
            tracker.state.lock().active.is_empty(),
            "failed upload must never remain in active set (PushProgress.tla ActiveClearedOnExit)"
        );
        {
            // Dropping guard without calling finish_ok/finish_err (e.g. `?` early return) must also clear active!
            let _guard = tracker.begin_upload(
                "/nix/store/22222222222222222222222222222222-abortpkg",
                512,
                1024,
            );
            assert_eq!(tracker.state.lock().active.len(), 1);
        }
        assert!(tracker.state.lock().active.is_empty());
        let _ = tracker.on_finish(true);

        let events: Vec<serde_json::Value> = tracker
            .take_recorded_events()
            .into_iter()
            .map(|l| serde_json::from_str(&l).unwrap())
            .collect();
        let kinds: Vec<&str> = events
            .iter()
            .map(|e| e["event"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            vec![
                "closure_resolved",
                "path_uploading",
                "path_failed",
                "path_uploading",
                "path_failed",
                "summary"
            ]
        );
        assert_eq!(events[5]["failed"], 2);
        assert_eq!(events[5]["error"], true);
    }

    #[test]
    fn s3_head_exists_batch_checks_multiple_objects_on_reused_connection() {
        use std::io::Read;
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            let mut conn_count = 0usize;
            let mut handled = 0usize;
            while handled < 4 {
                let (mut stream, _) = listener.accept().unwrap();
                conn_count += 1;
                loop {
                    let mut header_buf = Vec::new();
                    let mut byte = [0u8; 1];
                    let mut eof = false;
                    while !header_buf.ends_with(b"\r\n\r\n") {
                        match stream.read(&mut byte) {
                            Ok(0) | Err(_) => {
                                eof = true;
                                break;
                            }
                            Ok(_) => header_buf.push(byte[0]),
                        }
                    }
                    if eof || header_buf.is_empty() {
                        break;
                    }
                    let req = String::from_utf8_lossy(&header_buf);
                    let first_line = req.lines().next().unwrap_or("");
                    let status = if first_line.contains("present") {
                        "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n"
                    } else {
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n"
                    };
                    stream.write_all(status.as_bytes()).unwrap();
                    handled += 1;
                    if handled >= 4 {
                        break;
                    }
                }
            }
            conn_count
        });

        let s3 = S3Target {
            bucket: "test-bucket".to_owned(),
            prefix: String::new(),
            region: "auto".to_owned(),
            endpoint: Some(format!("http://{addr}")),
            profile: None,
            secret_key_file: None,
            compression: None,
        };
        let creds = AwsCredentials {
            access_key_id: "AKIAEXAMPLE".to_owned(),
            secret_access_key: "secret".to_owned(),
            session_token: None,
        };

        let keys = vec![
            "present1.narinfo".to_owned(),
            "missing1.narinfo".to_owned(),
            "present2.narinfo".to_owned(),
            "missing2.narinfo".to_owned(),
        ];
        let results = s3_head_exists_batch(&s3, &creds, &keys).unwrap();
        let conn_count = server.join().unwrap();

        assert_eq!(results, vec![true, false, true, false]);
        assert_eq!(
            conn_count, 1,
            "all 4 batched HEAD requests should reuse a single TCP connection"
        );
    }

    #[test]
    fn topo_sort_store_paths_orders_dependencies_before_dependents() {
        let mk = |p: &str, refs: &[&str]| {
            (
                p.to_owned(),
                PathInfo {
                    store_path: p.to_owned(),
                    deriver: String::new(),
                    nar_hash: String::new(),
                    references: refs.iter().map(|s| (*s).to_owned()).collect(),
                    registration_time: 0,
                    nar_size: 0,
                    ultimate: false,
                    sigs: Vec::new(),
                    ca: String::new(),
                },
            )
        };
        let a = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-top";
        let b = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-mid";
        let c = "/nix/store/cccccccccccccccccccccccccccccccc-leaf";
        let ext = "/nix/store/dddddddddddddddddddddddddddddddd-already-on-remote";

        let info_map: HashMap<String, PathInfo> = [
            mk(a, &[a, b, ext]), // includes self-ref and external ref
            mk(b, &[c]),
            mk(c, &[c]),
        ]
        .into_iter()
        .collect();

        let ordered = topo_sort_store_paths(&[a.to_owned(), b.to_owned(), c.to_owned()], &info_map);
        assert_eq!(ordered, vec![c.to_owned(), b.to_owned(), a.to_owned()]);
    }
}
