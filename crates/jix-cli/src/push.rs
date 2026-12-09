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
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::ValueEnum;
use jix_vm::{JixConfig, NixDaemonClient, PathInfo, Vm, collect_drv_closure, load_drv};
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

/// Options controlling `jix push` across Nix daemon, S3, and Cachix targets.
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
        }
    }

    pub fn effective_compression(&self, uri_default: Option<PushCompression>) -> PushCompression {
        self.compression
            .or(uri_default)
            .unwrap_or(PushCompression::Zstd)
    }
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

/// Classify a `--to` URI into `S3`, `Cachix`, or `NixDaemon`.
pub fn parse_push_target(opts: &PushOptions) -> Result<PushTarget, String> {
    let trimmed = opts.to.trim();
    if trimmed.starts_with("s3://") {
        Ok(PushTarget::S3(parse_s3_uri(
            trimmed,
            opts.endpoint.as_deref(),
            opts.region.as_deref(),
        )?))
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
    push_store_paths(&paths, to_store, &vm.config)
}

/// Push an explicit list of local `/nix/store/...` paths to `to_store` (`ssh-ng://...`,
/// `unix://...`, etc.), skipping paths already valid on the remote store.
pub fn push_store_paths(
    paths: &[String],
    to_store: &str,
    cfg: &JixConfig,
) -> Result<String, String> {
    let opts = PushOptions::for_daemon(to_store.to_owned(), true);
    push_store_paths_with_options(paths, &opts, cfg)
}

/// Dispatch store path pushing to Nix daemon, S3 binary cache, or Cachix.
pub fn push_store_paths_with_options(
    paths: &[String],
    opts: &PushOptions,
    cfg: &JixConfig,
) -> Result<String, String> {
    if paths.is_empty() {
        return Err("no store paths to push".to_owned());
    }
    match parse_push_target(opts)? {
        PushTarget::NixDaemon(to_store) => push_via_daemon(paths, &to_store, opts.dry_run, cfg),
        PushTarget::S3(s3) => push_via_s3(paths, &s3, opts, cfg),
        PushTarget::Cachix(cachix) => push_via_cachix(paths, &cachix, opts, cfg),
    }
}

fn push_via_daemon(
    paths: &[String],
    to_store: &str,
    dry_run: bool,
    cfg: &JixConfig,
) -> Result<String, String> {
    let t0 = Instant::now();

    if dry_run {
        let mut unique = Vec::new();
        let mut seen = HashSet::with_capacity(paths.len());
        let mut skipped_unbuilt = 0usize;
        for p in paths {
            if seen.insert(p.as_str()) {
                if Path::new(p).exists() {
                    unique.push(p.clone());
                } else {
                    skipped_unbuilt += 1;
                }
            }
        }
        let mut out = String::new();
        let _ = writeln!(out, "jix push --dry-run -> {to_store}");
        let _ = writeln!(out, "  would_upload:    {} path(s)", unique.len());
        if skipped_unbuilt > 0 {
            let _ = writeln!(out, "  skipped_unbuilt: {skipped_unbuilt}");
        }
        for p in unique.iter().take(20) {
            let _ = writeln!(out, "    - {p}");
        }
        if unique.len() > 20 {
            let _ = writeln!(out, "    ... and {} more", unique.len() - 20);
        }
        return Ok(out);
    }

    // 1. Single-connection remote validity check for the whole candidate set
    let mut remote = NixDaemonClient::connect_configured(Some(to_store), cfg)?;
    let mut already_present = 0usize;
    let mut missing_local: Vec<String> = Vec::new();
    let mut skipped_unbuilt: Vec<String> = Vec::new();
    let mut seen = HashSet::with_capacity(paths.len());

    for out_path in paths {
        if !seen.insert(out_path.as_str()) {
            continue;
        }
        match remote.is_valid_path(out_path) {
            Ok(true) => {
                already_present += 1;
            }
            Ok(false) => {
                if Path::new(out_path).exists() {
                    missing_local.push(out_path.clone());
                } else {
                    skipped_unbuilt.push(out_path.clone());
                }
            }
            Err(e) => {
                return Err(format!(
                    "failed checking validity of '{out_path}' on '{to_store}': {e}"
                ));
            }
        }
    }

    // 2. Upload missing valid local paths via streaming NARs (`wopAddToStore`)
    let mut uploaded = 0usize;
    if missing_local.len() == 1 {
        let out_path = &missing_local[0];
        let name = store_path_name(out_path);
        remote
            .add_path_to_store(name, Path::new(out_path), None, true)
            .map_err(|e| format!("failed uploading '{out_path}' to '{to_store}': {e}"))?;
        uploaded = 1;
    } else if missing_local.len() > 1 {
        drop(remote);
        let num_workers = missing_local.len().min(4);
        let chunk_size = missing_local.len().div_ceil(num_workers);
        let chunks: Vec<&[String]> = missing_local.chunks(chunk_size).collect();

        let results: Vec<Result<usize, String>> = chunks
            .into_par_iter()
            .map(|batch| {
                let mut client = NixDaemonClient::connect_configured(Some(to_store), cfg)?;
                let mut count = 0usize;
                for out_path in batch {
                    let name = store_path_name(out_path);
                    client
                        .add_path_to_store(name, Path::new(out_path), None, true)
                        .map_err(|e| {
                            format!("failed uploading '{out_path}' to '{to_store}': {e}")
                        })?;
                    count += 1;
                }
                Ok(count)
            })
            .collect();

        for res in results {
            uploaded += res?;
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut out = String::new();
    let _ = writeln!(out, "jix push -> {to_store}");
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

fn dump_nar_node<W: Write>(w: &mut W, path: &Path) -> io::Result<()> {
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
        let data = std::fs::read(path)?;
        write_nar_bytes(w, &data)?;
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
            dump_nar_node(w, &child_path)?;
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

/// Serialize a filesystem path to canonical Nix Archive (NAR) bytes in pure safe Rust.
pub fn serialize_nar(path: &Path) -> io::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(4096);
    write_nar_str(&mut buf, "nix-archive-1")?;
    dump_nar_node(&mut buf, path)?;
    Ok(buf)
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
pub fn compress_nar_bytes(
    nar_bytes: &[u8],
    requested: PushCompression,
) -> Result<(Vec<u8>, PushCompression), String> {
    let (prog, args): (&str, &[&str]) = match requested {
        PushCompression::None => return Ok((nar_bytes.to_vec(), PushCompression::None)),
        // Cap per-process zstd threads to 2 so 4 parallel upload workers don't oversubscribe CI CPUs.
        PushCompression::Zstd => ("zstd", &["-c", "-q", "-T2"]),
        PushCompression::Xz => ("xz", &["-c", "-q"]),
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

fn prepare_store_artifact(
    store_path: &str,
    path_info: Option<&PathInfo>,
    compression: PushCompression,
    signing_key: Option<&NixSigningKey>,
) -> Result<PreparedArtifact, String> {
    let store_hash = extract_store_hash(store_path)
        .ok_or_else(|| format!("invalid /nix/store path '{store_path}'"))?
        .to_owned();

    let nar_bytes = serialize_nar(Path::new(store_path))
        .map_err(|e| format!("failed serializing NAR for '{store_path}': {e}"))?;
    let nar_size = nar_bytes.len() as u64;
    let nar_hash_nix32 = encode_nix_base32(&sha256_bytes(&nar_bytes));

    let (compressed_nar, actual_comp) = compress_nar_bytes(&nar_bytes, compression)?;
    drop(nar_bytes);
    let file_size = compressed_nar.len() as u64;
    let file_hash_nix32 = encode_nix_base32(&sha256_bytes(&compressed_nar));
    let url = format!("nar/{file_hash_nix32}.{}", actual_comp.file_ext());

    let references = path_info
        .map(|pi| pi.references.clone())
        .unwrap_or_default();
    let deriver = path_info
        .map(|pi| pi.deriver.clone())
        .filter(|d| !d.is_empty());

    let mut nar_info = NarInfo {
        store_path: store_path.to_owned(),
        url,
        compression: actual_comp,
        file_hash_nix32,
        file_size,
        nar_hash_nix32,
        nar_size,
        references,
        deriver,
        sig: None,
    };
    if let Some(key) = signing_key {
        nar_info.sig = Some(sign_narinfo(&nar_info, key));
    }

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

fn is_retryable_http_status(code: &str) -> bool {
    matches!(code, "408" | "429" | "500" | "502" | "503" | "504")
}

/// RAII temporary file used for `--upload-file` / `--data-binary @<path>` uploads so `curl`
/// stats the exact length and sends a single native `Content-Length` header without
/// `Transfer-Encoding: chunked` or stdin pipe `EPIPE` races.
struct TempUploadFile {
    path: PathBuf,
}

impl TempUploadFile {
    fn write(prefix: &str, bytes: &[u8]) -> Result<Self, String> {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("jix-{prefix}-{}-{seq}.tmp", std::process::id()));
        std::fs::write(&path, bytes).map_err(|e| {
            format!(
                "failed writing temporary upload file '{}': {e}",
                path.display()
            )
        })?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempUploadFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn split_curl_body_and_status(stdout: &str) -> (&str, &str) {
    match stdout.rsplit_once('\n') {
        Some((body, code)) => (body.trim(), code.trim()),
        None => ("", stdout.trim()),
    }
}

fn format_curl_error_detail(resp_body: &str, stderr: &str) -> String {
    let body = resp_body.trim();
    let err = stderr.trim();
    let clipped_body = if body.len() > 512 {
        let mut end = 512;
        while !body.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}…", &body[..end])
    } else {
        body.to_owned()
    };
    match (clipped_body.is_empty(), err.is_empty()) {
        (false, false) => format!("{clipped_body} ({err})"),
        (false, true) => clipped_body,
        (true, false) => err.to_owned(),
        (true, true) => "empty error response".to_owned(),
    }
}

fn s3_head_exists(s3: &S3Target, creds: &AwsCredentials, rel_key: &str) -> Result<bool, String> {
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

        let mut cmd = Command::new("curl");
        cmd.args([
            "-sS",
            "-I",
            "--connect-timeout",
            "15",
            "--max-time",
            "30",
            "-o",
            "/dev/null",
            "-w",
            "%{http_code}",
        ])
        .args(["-H", &format!("Host: {host}")])
        .args(["-H", &format!("x-amz-date: {}", sig.amz_date)])
        .args([
            "-H",
            &format!("x-amz-content-sha256: {}", sig.payload_sha256),
        ])
        .args(["-H", &format!("Authorization: {}", sig.authorization)]);
        if let Some(ref tok) = creds.session_token {
            cmd.args(["-H", &format!("x-amz-security-token: {tok}")]);
        }
        cmd.arg(&url);

        match cmd.output() {
            Ok(out) if out.status.success() => {
                let code = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                match code.as_str() {
                    "200" => return Ok(true),
                    "404" => return Ok(false),
                    other if is_retryable_http_status(other) => {
                        last_err = format!("S3 HEAD '{url}' returned transient HTTP {other}");
                    }
                    other => {
                        return Err(format!("S3 HEAD '{url}' returned unexpected HTTP {other}"));
                    }
                }
            }
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr);
                last_err = format!("S3 HEAD '{url}' failed: {}", stderr.trim());
            }
            Err(e) => {
                return Err(format!("failed running `curl` for S3 HEAD '{url}': {e}"));
            }
        }
    }
    Err(last_err)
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
    let tmp = TempUploadFile::write("s3-put", body)?;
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

        let mut cmd = Command::new("curl");
        // Upload from a regular file via `--upload-file` so `curl` stats the exact file size and
        // sends a single native `Content-Length` header without `Transfer-Encoding: chunked`
        // (note: `-T - -H "Content-Length: N"` causes curl to emit BOTH `Transfer-Encoding: chunked`
        // and `Content-Length`, which Cloudflare R2 / S3 immediately reject with HTTP 400).
        cmd.args(["-sS", "-X", "PUT", "--upload-file"])
            .arg(tmp.path())
            .args([
                "--connect-timeout",
                "15",
                "--speed-time",
                "60",
                "--speed-limit",
                "1024",
                "-w",
                "\n%{http_code}",
            ])
            .args(["-H", &format!("Host: {host}")])
            .args(["-H", &format!("Content-Type: {content_type}")])
            .args(["-H", "Expect:"])
            .args(["-H", &format!("x-amz-date: {}", sig.amz_date)])
            .args([
                "-H",
                &format!("x-amz-content-sha256: {}", sig.payload_sha256),
            ])
            .args(["-H", &format!("Authorization: {}", sig.authorization)]);
        if let Some(ref tok) = creds.session_token {
            cmd.args(["-H", &format!("x-amz-security-token: {tok}")]);
        }
        cmd.arg(&url);

        let out = cmd
            .output()
            .map_err(|e| format!("failed running `curl` for S3 PUT '{url}': {e}"))?;
        let stdout_str = String::from_utf8_lossy(&out.stdout);
        let (resp_body, code) = split_curl_body_and_status(&stdout_str);
        if out.status.success() && code.starts_with('2') {
            return Ok(());
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        let detail = format_curl_error_detail(resp_body, &stderr);
        let msg = format!("S3 PUT '{url}' failed (HTTP {code}): {detail}");
        let is_fatal_4xx = code.starts_with('4') && !is_retryable_http_status(code);
        if !is_fatal_4xx
            && (!out.status.success() || is_retryable_http_status(code) || code.is_empty())
        {
            last_err = msg;
            continue;
        }
        return Err(msg);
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
    let (local_paths, skipped_unbuilt) = dedup_local_and_unbuilt(paths);
    let compression = opts.effective_compression(s3.compression);

    // Load and validate Ed25519 signing key early if provided (CLI flag or URI `?secret-key=...`)
    let effective_key_file = opts
        .secret_key_file
        .as_ref()
        .or(s3.secret_key_file.as_ref());
    let signing_key = if let Some(key_file) = effective_key_file {
        Some(load_nix_signing_key(key_file)?)
    } else {
        None
    };

    if opts.dry_run {
        let mut out = String::new();
        let endpoint_desc = s3.endpoint.as_deref().unwrap_or("AWS S3");
        let _ = writeln!(out, "jix push --dry-run -> {}", opts.to);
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
        for p in local_paths.iter().take(20) {
            let hash = extract_store_hash(p).unwrap_or("unknown");
            let narinfo_key = s3.object_key(&format!("{hash}.narinfo"));
            let _ = writeln!(out, "    - {p} -> {narinfo_key}");
        }
        if local_paths.len() > 20 {
            let _ = writeln!(out, "    ... and {} more", local_paths.len() - 20);
        }
        return Ok(out);
    }

    let creds = AwsCredentials::resolve(s3.profile.as_deref())?;
    let path_infos = query_local_path_infos(&local_paths, cfg);

    // Ensure `nix-cache-info` exists on the bucket/prefix
    if !s3_head_exists(s3, &creds, "nix-cache-info").unwrap_or(true) {
        let cache_info = b"StoreDir: /nix/store\nWantMassQuery: 1\nPriority: 40\n";
        s3_put_object(s3, &creds, "nix-cache-info", cache_info, "text/plain")?;
    }

    // Parallel HEAD checks + NAR/narinfo uploads (bounded to 4 workers)
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(local_paths.len().clamp(1, 4))
        .build()
        .map_err(|e| format!("failed creating S3 upload worker pool: {e}"))?;

    let signing_key_ref = signing_key.as_ref();

    let results: Vec<Result<bool, String>> = pool.install(|| {
        local_paths
            .par_iter()
            .map(|store_path| {
                let hash = extract_store_hash(store_path)
                    .ok_or_else(|| format!("invalid store path '{store_path}'"))?;
                let narinfo_rel = format!("{hash}.narinfo");
                if s3_head_exists(s3, &creds, &narinfo_rel)? {
                    return Ok(false); // already present
                }
                let artifact = prepare_store_artifact(
                    store_path,
                    path_infos.get(store_path),
                    compression,
                    signing_key_ref,
                )?;
                // Upload NAR payload first, then `.narinfo` so cache remains consistent
                s3_put_object(
                    s3,
                    &creds,
                    &artifact.nar_info.url,
                    &artifact.compressed_nar,
                    "application/x-nix-nar",
                )?;
                let narinfo_body = format_narinfo(&artifact.nar_info);
                s3_put_object(
                    s3,
                    &creds,
                    &narinfo_rel,
                    narinfo_body.as_bytes(),
                    "text/x-nix-narinfo",
                )?;
                Ok(true) // uploaded
            })
            .collect()
    });

    let mut already_present = 0usize;
    let mut uploaded = 0usize;
    for res in results {
        if res? {
            uploaded += 1;
        } else {
            already_present += 1;
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut out = String::new();
    let _ = writeln!(out, "jix push -> {}", opts.to);
    let _ = writeln!(out, "  already_present: {already_present}");
    let _ = writeln!(out, "  uploaded:        {uploaded}");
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

    let child = Command::new("curl")
        .args([
            "-sS",
            "-X",
            "POST",
            "--connect-timeout",
            "15",
            "--max-time",
            "60",
            "-H",
            "Content-Type: application/json",
            "-H",
            &format!("Authorization: Bearer {token}"),
            "-H",
            "Expect:",
            "--data-binary",
            "@-",
            "-w",
            "\n%{http_code}",
            &url,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed spawning `curl` for Cachix query: {e}"))?;

    let (write_res, out) = pipe_stdin_and_wait(child, body.as_bytes())
        .map_err(|e| format!("failed waiting for Cachix query: {e}"))?;
    let stdout_str = String::from_utf8_lossy(&out.stdout);
    let (resp_body, code) = stdout_str
        .rsplit_once('\n')
        .unwrap_or(("", stdout_str.trim()));
    if !out.status.success() || !code.starts_with('2') || write_res.is_err() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "Cachix existence check failed (HTTP {code}): {} {}",
            resp_body.trim(),
            stderr.trim()
        ));
    }

    // Cachix `/api/v1/cache/<name>/narinfo` returns the JSON array of missing store hashes.
    let missing: Vec<String> = serde_json::from_str(resp_body.trim())
        .map_err(|e| format!("failed parsing Cachix narinfo response: {e}"))?;
    Ok(missing.into_iter().collect())
}

fn cachix_upload_artifact(
    cachix: &CachixTarget,
    token: &str,
    artifact: &PreparedArtifact,
) -> Result<(), String> {
    // 1. Upload compressed NAR stream to Cachix
    let nar_url = format!(
        "{}/api/v1/cache/{}/nar?compression={}",
        cachix.api_base,
        cachix.cache_name,
        artifact.nar_info.compression.as_narinfo_str()
    );
    let nar_tmp = TempUploadFile::write("cachix-nar", &artifact.compressed_nar)?;
    let mut data_arg = std::ffi::OsString::from("@");
    data_arg.push(nar_tmp.path().as_os_str());
    let nar_out = Command::new("curl")
        .args([
            "-sS",
            "-X",
            "POST",
            "--connect-timeout",
            "15",
            "--speed-time",
            "60",
            "--speed-limit",
            "1024",
            "-H",
            "Content-Type: application/octet-stream",
            "-H",
            &format!("Authorization: Bearer {token}"),
            "-H",
            "Expect:",
            "--data-binary",
        ])
        .arg(&data_arg)
        .args(["-w", "\n%{http_code}", &nar_url])
        .output()
        .map_err(|e| format!("failed running `curl` for Cachix NAR upload: {e}"))?;

    let nar_stdout = String::from_utf8_lossy(&nar_out.stdout);
    let (nar_resp_body, nar_code) = split_curl_body_and_status(&nar_stdout);
    if !nar_out.status.success() || !nar_code.starts_with('2') {
        let stderr = String::from_utf8_lossy(&nar_out.stderr);
        let detail = format_curl_error_detail(nar_resp_body, &stderr);
        return Err(format!(
            "Cachix NAR upload failed for '{}' (HTTP {nar_code}): {detail}",
            artifact.nar_info.store_path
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
    let info_child = Command::new("curl")
        .args([
            "-sS",
            "-X",
            "POST",
            "--connect-timeout",
            "15",
            "--max-time",
            "30",
            "-H",
            "Content-Type: application/json",
            "-H",
            &format!("Authorization: Bearer {token}"),
            "-H",
            "Expect:",
            "--data-binary",
            "@-",
            "-o",
            "/dev/null",
            "-w",
            "%{http_code}",
            &info_url,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed spawning `curl` for Cachix narinfo upload: {e}"))?;

    let (info_write_res, info_out) = pipe_stdin_and_wait(info_child, payload_str.as_bytes())
        .map_err(|e| format!("failed waiting for Cachix narinfo upload: {e}"))?;
    let info_code = String::from_utf8_lossy(&info_out.stdout).trim().to_owned();
    if !info_out.status.success() || !info_code.starts_with('2') || info_write_res.is_err() {
        let stderr = String::from_utf8_lossy(&info_out.stderr);
        return Err(format!(
            "Cachix narinfo upload failed for '{}' (HTTP {info_code}): {}",
            artifact.nar_info.store_path,
            stderr.trim()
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
    let (local_paths, skipped_unbuilt) = dedup_local_and_unbuilt(paths);

    let signing_key = if let Some(ref key_file) = opts.secret_key_file {
        Some(load_nix_signing_key(key_file)?)
    } else {
        None
    };

    let token = std::env::var("CACHIX_AUTH_TOKEN")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    if opts.dry_run {
        let mut out = String::new();
        let _ = writeln!(out, "jix push --dry-run -> cachix://{}", cachix.cache_name);
        let _ = writeln!(
            out,
            "  auth_token:      {}",
            if token.is_some() {
                "CACHIX_AUTH_TOKEN set"
            } else {
                "CACHIX_AUTH_TOKEN not set (required for non-dry-run push)"
            }
        );
        let _ = writeln!(
            out,
            "  compression:     {}",
            opts.effective_compression(None).as_narinfo_str()
        );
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
        for p in local_paths.iter().take(20) {
            let _ = writeln!(out, "    - {p}");
        }
        if local_paths.len() > 20 {
            let _ = writeln!(out, "    ... and {} more", local_paths.len() - 20);
        }
        return Ok(out);
    }

    let token = token.ok_or_else(|| {
        format!(
            "CACHIX_AUTH_TOKEN environment variable is required to push to 'cachix://{}' \
             (create an auth token at https://app.cachix.org/personal-auth-tokens)",
            cachix.cache_name
        )
    })?;

    let mut hash_to_path: Vec<(String, String)> = Vec::with_capacity(local_paths.len());
    for p in &local_paths {
        let hash = extract_store_hash(p)
            .ok_or_else(|| format!("invalid /nix/store path '{p}'"))?
            .to_owned();
        hash_to_path.push((hash, p.clone()));
    }
    let all_hashes: Vec<String> = hash_to_path.iter().map(|(h, _)| h.clone()).collect();
    let missing_hashes = cachix_query_missing_hashes(cachix, &token, &all_hashes)?;

    let to_upload: Vec<String> = hash_to_path
        .into_iter()
        .filter(|(h, _)| missing_hashes.contains(h))
        .map(|(_, p)| p)
        .collect();
    let already_present = local_paths.len().saturating_sub(to_upload.len());

    let path_infos = query_local_path_infos(&to_upload, cfg);
    let signing_key_ref = signing_key.as_ref();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(to_upload.len().clamp(1, 4))
        .build()
        .map_err(|e| format!("failed creating Cachix upload worker pool: {e}"))?;

    let compression = opts.effective_compression(None);
    let results: Vec<Result<(), String>> = pool.install(|| {
        to_upload
            .par_iter()
            .map(|store_path| {
                let artifact = prepare_store_artifact(
                    store_path,
                    path_infos.get(store_path),
                    compression,
                    signing_key_ref,
                )?;
                cachix_upload_artifact(cachix, &token, &artifact)
            })
            .collect()
    });
    for res in results {
        res?;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut out = String::new();
    let _ = writeln!(out, "jix push -> cachix://{}", cachix.cache_name);
    let _ = writeln!(out, "  already_present: {already_present}");
    let _ = writeln!(out, "  uploaded:        {}", to_upload.len());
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
            store_path: "/nix/store/lp8nmnbkyv6z6fhl5izaq4l1v6z2qq1x-hello.txt".to_owned(),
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
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let xml = "<Error><Code>InvalidRequest</Code><Message>Rejected by R2</Message></Error>";
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{xml}",
                xml.len()
            );
            let _ = stream.write_all(resp.as_bytes());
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
}
