//! First-class Nix Flakes & `nix-command` evaluator (enabled by default in `jix`).
//!
//! Resolution priority for indirect flake refs (e.g. `nixpkgs#hello`):
//! 1. `NIX_PATH`'s `nixpkgs=` entry (canonicalized to its immutable `/nix/store/` path!)
//!    for `"nixpkgs"`, enabling instant L1.5 bytecode & `readDir` caching.
//! 2. User flake registry (`~/.config/nix/registry.json`).
//! 3. System flake registry (`/etc/nix/registry.json`).
//! 4. Remote URLs (`github:...`, `git+...`, etc.) resolved via `flake.lock` or
//!    `nix flake prefetch --json` into `/nix/store/`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use jix_syntax::Span;
use jix_value::{AttrEntry, Value, ValueTag};
use serde::Deserialize;

use crate::error::{EvalError, RuntimeErrorKind};
use crate::source::SourceId;
use crate::vm::{Vm, detect_current_system};

static NIXLESS_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Returns `true` when `JIX_NO_NIX` explicitly disables `/nix/store` lookups and `nix` subprocesses
/// (useful for CI jobs without Nix installed and for testing Nix-less evaluation on NixOS).
pub fn no_nix_mode() -> bool {
    std::env::var("JIX_NO_NIX").is_ok_and(|v| {
        let t = v.trim();
        t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes")
    })
}

fn command_in_path(bin: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_var) {
        if dir.join(bin).is_file() {
            return true;
        }
    }
    false
}

/// Returns `true` when a local `/nix/store` and `nix` CLI are available for `nix flake prefetch`.
pub fn nix_store_usable() -> bool {
    !no_nix_mode() && Path::new("/nix/store").is_dir() && command_in_path("nix")
}

/// Nix output selector parsed from a trailing `^<outputs>` suffix (e.g. `^out`, `^bin,lib`, `^*`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputSpec {
    /// No explicit `^...` selector — build the derivation's default output (`outputName` or `"out"`).
    Default,
    /// Explicit comma-separated output names (`^out`, `^bin,lib`, `^dev`).
    Names(Vec<String>),
    /// All outputs declared on the derivation (`^*`).
    All,
}

fn is_valid_output_name(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'+'))
}

/// Split an optional trailing Nix output selector (`^out`, `^bin,lib`, `^*`) from an
/// installable, attribute path, or `/nix/store/*.drv` path.
///
/// Ignores `^` characters inside quoted attribute segments (e.g. `.#"foo^bar"`).
pub fn split_output_spec(spec: &str) -> (&str, OutputSpec) {
    let bytes = spec.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut last_caret: Option<usize> = None;

    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' if in_quotes => escaped = true,
            b'"' => in_quotes = !in_quotes,
            b'^' if !in_quotes => last_caret = Some(i),
            _ => {}
        }
    }

    let Some(idx) = last_caret else {
        return (spec, OutputSpec::Default);
    };
    let base = &spec[..idx];
    let suffix = &spec[idx + 1..];
    if base.is_empty() || suffix.is_empty() {
        return (spec, OutputSpec::Default);
    }
    if suffix == "*" {
        return (base, OutputSpec::All);
    }
    let parts: Vec<String> = suffix.split(',').map(str::to_owned).collect();
    if parts.iter().all(|p| is_valid_output_name(p)) {
        (base, OutputSpec::Names(parts))
    } else {
        (spec, OutputSpec::Default)
    }
}

/// Parsed Nix installable (`<flake-ref>#<attr-path>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Installable {
    pub flake_ref: String,
    pub attr_path: Option<String>,
}

/// Parse an installable string containing `#` (e.g. `.#default`, `nixpkgs#hello.outPath`, `.#skopeo^out`).
/// Strips any trailing `^<outputs>` selector (use `split_output_spec` to inspect the requested outputs).
pub fn parse_installable(spec: &str) -> Option<Installable> {
    let (base, _) = split_output_spec(spec);
    let (fref, attr) = base.split_once('#')?;
    let flake_ref = if fref.is_empty() {
        ".".to_owned()
    } else {
        fref.to_owned()
    };
    let attr_path = if attr.is_empty() {
        None
    } else {
        Some(attr.to_owned())
    };
    Some(Installable {
        flake_ref,
        attr_path,
    })
}

/// Split a Nix attribute path like `legacyPackages."x86_64-linux".hello` into segments.
pub fn split_attr_path(path: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = path.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => in_quotes = !in_quotes,
            '\\' if in_quotes => {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            '.' if !in_quotes => {
                if !cur.is_empty() {
                    parts.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

/// Resolved source tree metadata for a flake or non-flake input.
#[derive(Clone, Debug)]
pub struct FlakeSourceInfo {
    pub path: PathBuf,
    pub original_ref: String,
    pub locked_url: Option<String>,
    pub rev: Option<String>,
    pub dirty_rev: Option<String>,
    pub nar_hash: Option<String>,
    pub last_modified: i64,
}

/// Result of evaluating a flake installable with full Nix-compatible provenance metadata
/// (`original_url`, `locked_url`, and resolved `attr_path`) for `jix profile` manifests.
#[derive(Clone, Debug)]
pub struct ResolvedInstallable {
    pub value: Value,
    pub source_info: FlakeSourceInfo,
    pub resolved_attr_path: String,
    pub original_url: String,
    pub locked_url: String,
}

/// Summary metadata returned by `jix flake metadata`.
#[derive(Clone, Debug)]
pub struct FlakeMetadata {
    pub resolved_path: PathBuf,
    pub original_ref: String,
    pub description: Option<String>,
    pub rev: Option<String>,
    pub nar_hash: Option<String>,
    pub inputs: Vec<(String, PathBuf)>,
}

#[derive(Deserialize)]
struct RegistryFile {
    #[serde(default)]
    flakes: Vec<RegistryEntry>,
}

#[derive(Deserialize)]
struct RegistryEntry {
    from: RegistryFrom,
    to: RegistryTo,
}

#[derive(Deserialize)]
struct RegistryFrom {
    id: Option<String>,
}

#[derive(Deserialize)]
struct RegistryTo {
    #[serde(rename = "type")]
    kind: Option<String>,
    path: Option<String>,
    owner: Option<String>,
    repo: Option<String>,
    host: Option<String>,
    dir: Option<String>,
    #[serde(rename = "ref")]
    git_ref: Option<String>,
    rev: Option<String>,
    url: Option<String>,
}

#[derive(Deserialize)]
struct FlakeLock {
    nodes: BTreeMap<String, LockNode>,
    root: String,
}

#[derive(Deserialize)]
struct LockNode {
    #[serde(default)]
    flake: Option<bool>,
    #[serde(default)]
    inputs: BTreeMap<String, LockInputRef>,
    #[serde(default)]
    locked: Option<LockedSpec>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum LockInputRef {
    NodeName(String),
    Follows(Vec<String>),
}

#[derive(Deserialize, Clone, Debug)]
struct LockedSpec {
    #[serde(rename = "type")]
    kind: String,
    host: Option<String>,
    path: Option<String>,
    owner: Option<String>,
    repo: Option<String>,
    rev: Option<String>,
    url: Option<String>,
    dir: Option<String>,
    #[serde(default)]
    submodules: Option<bool>,
    #[serde(rename = "narHash")]
    nar_hash: Option<String>,
    #[serde(rename = "lastModified")]
    last_modified: Option<i64>,
}

fn percent_encode_path_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write;
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

fn url_looks_like_zip(url: &str, archive_path: &Path) -> bool {
    let base = url.split('?').next().unwrap_or(url);
    if base.to_ascii_lowercase().ends_with(".zip") {
        return true;
    }
    if let Ok(mut f) = std::fs::File::open(archive_path) {
        use std::io::Read;
        let mut magic = [0u8; 4];
        if f.read_exact(&mut magic).is_ok() && magic == *b"PK\x03\x04" {
            return true;
        }
    }
    false
}

fn extract_tar_reader<R: std::io::Read>(reader: R, extract_dir: &Path) -> Result<(), String> {
    let mut archive = tar::Archive::new(reader);
    archive.set_preserve_permissions(true);
    archive.set_preserve_mtime(false);
    archive.set_unpack_xattrs(false);

    let entries = archive
        .entries()
        .map_err(|e| format!("failed reading tar archive: {e}"))?;
    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("corrupt tar entry: {e}"))?;
        let etype = entry.header().entry_type();
        if etype.is_pax_global_extensions()
            || etype.is_pax_local_extensions()
            || etype.is_gnu_longname()
            || etype.is_gnu_longlink()
        {
            continue;
        }
        if etype.is_dir() {
            // Create directories with owner-writable permissions so read-only tar directory
            // modes (e.g. 0555) never block extracting child entries or cleanup.
            let rel = entry
                .path()
                .map_err(|e| format!("invalid tar directory path: {e}"))?;
            let mut dst = extract_dir.to_path_buf();
            for comp in rel.components() {
                if let std::path::Component::Normal(c) = comp {
                    dst.push(c);
                }
            }
            std::fs::create_dir_all(&dst)
                .map_err(|e| format!("failed creating dir '{}': {e}", dst.display()))?;
            continue;
        }
        entry
            .unpack_in(extract_dir)
            .map_err(|e| format!("failed extracting tar entry: {e}"))?;
    }
    Ok(())
}

/// Extract a downloaded flake/fetchTarball archive into `extract_dir`.
///
/// Handles `.tar.zst` (`ruzstd`), `.tar.gz`/`.tgz` (`flate2` pure Rust), and plain `.tar`
/// completely in-process with zero external `tar`/`zstd`/`gzip` subprocesses so `jix-static`
/// works in minimal containers without system archive tools on `PATH`. Falls back to `unzip`
/// or `tar -xf` only for `.zip`, `.tar.xz`, and `.tar.bz2`.
pub fn extract_archive_to_dir(
    url: &str,
    archive_path: &Path,
    extract_dir: &Path,
) -> Result<(), String> {
    use std::io::Read;

    let mut header = [0u8; 265];
    let n = {
        let mut f = std::fs::File::open(archive_path)
            .map_err(|e| format!("failed opening archive '{}': {e}", archive_path.display()))?;
        let mut total = 0usize;
        while total < header.len() {
            match f.read(&mut header[total..]) {
                Ok(0) => break,
                Ok(k) => total += k,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(format!(
                        "failed reading archive header '{}': {e}",
                        archive_path.display()
                    ));
                }
            }
        }
        total
    };

    // 1. Zstd-compressed tarball (`.tar.zst`, e.g. `nixexprs.tar.zst`) — 100% pure Rust!
    if n >= 4 && header[..4] == [0x28, 0xB5, 0x2F, 0xFD] {
        let file = std::fs::File::open(archive_path)
            .map_err(|e| format!("failed opening zstd archive: {e}"))?;
        let reader = std::io::BufReader::new(file);
        let decoder = ruzstd::StreamingDecoder::new(reader)
            .map_err(|e| format!("failed initializing zstd decoder: {e}"))?;
        return extract_tar_reader(decoder, extract_dir);
    }

    // 2. Gzip-compressed tarball (`.tar.gz`, `.tgz`, GitHub/GitLab archives) — 100% pure Rust!
    if n >= 2 && header[..2] == [0x1F, 0x8B] {
        let file = std::fs::File::open(archive_path)
            .map_err(|e| format!("failed opening gzip archive: {e}"))?;
        let reader = std::io::BufReader::new(file);
        let decoder = flate2::read::MultiGzDecoder::new(reader);
        return extract_tar_reader(decoder, extract_dir);
    }

    // 3. Uncompressed POSIX/GNU tar (`.tar`) — 100% pure Rust!
    if n >= 262 && &header[257..262] == b"ustar" {
        let file = std::fs::File::open(archive_path)
            .map_err(|e| format!("failed opening tar archive: {e}"))?;
        let reader = std::io::BufReader::new(file);
        return extract_tar_reader(reader, extract_dir);
    }

    // 4. Fallback for `.zip`, `.tar.xz`, `.tar.bz2`
    let unpack_out = if url_looks_like_zip(url, archive_path) {
        Command::new("unzip")
            .arg("-q")
            .arg(archive_path)
            .arg("-d")
            .arg(extract_dir)
            .output()
    } else {
        Command::new("tar")
            .arg("-xf")
            .arg(archive_path)
            .arg("-C")
            .arg(extract_dir)
            .output()
    }
    .map_err(|e| format!("failed to unpack archive from '{url}': {e}"))?;

    if !unpack_out.status.success() {
        let stderr = String::from_utf8_lossy(&unpack_out.stderr);
        return Err(format!(
            "failed to extract archive from '{url}': {}",
            stderr.trim()
        ));
    }
    Ok(())
}

/// Find the unpacked tree root inside `extract_dir`: if `extract_dir` contains a single
/// top-level directory (standard GitHub/GitLab/tarball layout), return that directory;
/// otherwise return `extract_dir` itself.
fn find_unpacked_root(extract_dir: &Path) -> std::io::Result<PathBuf> {
    let mut entries = Vec::new();
    for entry in std::fs::read_dir(extract_dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        if fname == "pax_global_header" {
            continue;
        }
        entries.push(entry);
    }
    if entries.len() == 1 && entries[0].file_type()?.is_dir() {
        Ok(entries[0].path())
    } else {
        Ok(extract_dir.to_path_buf())
    }
}

/// Download a tarball/zip via `curl`, unpack it, verify its SHA-256 NAR hash (when pinned),
/// store it atomically in `<cache_dir>/flake-sources/<store_basename>`, and register a
/// virtual `/nix/store/<store_basename>` mount on `vm`.
fn fetch_and_unpack_archive_to_virtual_store(
    vm: &mut Vm,
    url: &str,
    auth_header: Option<&str>,
    store_name: &str,
    expected_sha256_hex: Option<&str>,
    span: Span,
    source_id: SourceId,
) -> Result<(String, String), EvalError> {
    let sources_dir = vm.config.flake_sources_dir();
    std::fs::create_dir_all(&sources_dir).map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!(
                "cannot create flake source cache directory '{}': {e}",
                sources_dir.display()
            ),
            source_id,
            span,
        )
    })?;

    // Fast cache check if expected hash is already known!
    if let Some(exp_hex) = expected_sha256_hex {
        let store_path =
            crate::builtins::make_store_path("/nix/store", "source", exp_hex, store_name);
        if let Some(base) = store_path.strip_prefix("/nix/store/") {
            let cached = sources_dir.join(base);
            if cached.exists() {
                vm.mount_virtual_store_path(store_path.clone(), cached, Some(exp_hex.to_owned()));
                return Ok((store_path, exp_hex.to_owned()));
            }
        }
    }

    if vm.config.offline {
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("cannot download '{url}' in --offline mode (not present in local cache)"),
            source_id,
            span,
        ));
    }

    let seq = NIXLESS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = sources_dir.join(format!(".tmp-{}-{seq}", std::process::id()));
    let extract_dir = tmp_dir.join("extract");
    let archive_path = tmp_dir.join("archive");
    std::fs::create_dir_all(&extract_dir).map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("cannot create temp dir '{}': {e}", extract_dir.display()),
            source_id,
            span,
        )
    })?;

    let cleanup = |dir: &Path| {
        let _ = std::fs::remove_dir_all(dir);
    };

    let mut hdrs: Vec<(&str, &str)> = Vec::new();
    if let Some(hdr) = auth_header
        && let Some(pair) = crate::http::split_header_line(hdr)
    {
        hdrs.push(pair);
    }

    if let Err(err) = crate::http::get_to_file_retry(
        url,
        &hdrs,
        &archive_path,
        Some(std::time::Duration::from_secs(300)),
        3,
    ) {
        cleanup(&tmp_dir);
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("failed to download '{url}': {err}"),
            source_id,
            span,
        ));
    }

    if let Err(msg) = extract_archive_to_dir(url, &archive_path, &extract_dir) {
        cleanup(&tmp_dir);
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            msg,
            source_id,
            span,
        ));
    }

    let unpacked_root = find_unpacked_root(&extract_dir).map_err(|e| {
        cleanup(&tmp_dir);
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("failed to inspect unpacked archive from '{url}': {e}"),
            source_id,
            span,
        )
    })?;

    let actual_hex = crate::nar::nar_sha256_hex_filtered(&unpacked_root, None).map_err(|e| {
        cleanup(&tmp_dir);
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("failed to hash unpacked source from '{url}': {e}"),
            source_id,
            span,
        )
    })?;

    if let Some(exp_hex) = expected_sha256_hex
        && actual_hex != exp_hex
    {
        cleanup(&tmp_dir);
        return Err(EvalError::runtime(
            RuntimeErrorKind::Other,
            format!(
                "NAR hash mismatch for '{url}': expected sha256:{exp_hex}, got sha256:{actual_hex}"
            ),
            source_id,
            span,
        ));
    }

    let store_path =
        crate::builtins::make_store_path("/nix/store", "source", &actual_hex, store_name);
    let base_name = store_path
        .strip_prefix("/nix/store/")
        .unwrap_or(&store_path);
    let final_dir = sources_dir.join(base_name);

    if !final_dir.exists()
        && let Err(e) = std::fs::rename(&unpacked_root, &final_dir)
        && !final_dir.exists()
    {
        cleanup(&tmp_dir);
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!(
                "failed to commit unpacked source to '{}': {e}",
                final_dir.display()
            ),
            source_id,
            span,
        ));
    }
    cleanup(&tmp_dir);

    vm.mount_virtual_store_path(store_path.clone(), final_dir, Some(actual_hex.clone()));
    Ok((store_path, actual_hex))
}

/// Shallow-clone a locked `git` flake input via `git`, strip `.git`, verify its NAR hash,
/// commit to `<cache_dir>/flake-sources/`, and mount virtually at `/nix/store/<hash>-source`.
fn fetch_git_to_virtual_store(
    vm: &mut Vm,
    url: &str,
    rev: &str,
    submodules: bool,
    expected_sha256_hex: Option<&str>,
    span: Span,
    source_id: SourceId,
) -> Result<(String, String), EvalError> {
    if vm.config.offline {
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("cannot fetch git repository '{url}' ({rev}) in --offline mode"),
            source_id,
            span,
        ));
    }
    let sources_dir = vm.config.flake_sources_dir();
    std::fs::create_dir_all(&sources_dir).map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!(
                "cannot create flake source cache directory '{}': {e}",
                sources_dir.display()
            ),
            source_id,
            span,
        )
    })?;

    let seq = NIXLESS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = sources_dir.join(format!(".tmp-git-{}-{seq}", std::process::id()));
    let repo_dir = tmp_dir.join("repo");
    std::fs::create_dir_all(&repo_dir).map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("cannot create temp git dir '{}': {e}", repo_dir.display()),
            source_id,
            span,
        )
    })?;
    let cleanup = |dir: &Path| {
        let _ = std::fs::remove_dir_all(dir);
    };

    let run_git = |args: &[&str]| -> Result<(), EvalError> {
        let out = Command::new("git")
            .current_dir(&repo_dir)
            .args(args)
            .output()
            .map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("failed to invoke `git` for '{url}': {e}"),
                    source_id,
                    span,
                )
            })?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!(
                    "`git {}` failed for '{url}': {}",
                    args.join(" "),
                    stderr.trim()
                ),
                source_id,
                span,
            ));
        }
        Ok(())
    };

    if let Err(e) = run_git(&["init", "-q"])
        .and_then(|()| run_git(&["fetch", "-q", "--depth", "1", url, rev]))
        .and_then(|()| run_git(&["checkout", "-q", "FETCH_HEAD"]))
        .and_then(|()| {
            if submodules {
                run_git(&[
                    "submodule",
                    "update",
                    "--init",
                    "--recursive",
                    "--depth",
                    "1",
                ])
            } else {
                Ok(())
            }
        })
    {
        cleanup(&tmp_dir);
        return Err(e);
    }

    let _ = std::fs::remove_dir_all(repo_dir.join(".git"));
    let actual_hex = crate::nar::nar_sha256_hex_filtered(&repo_dir, None).map_err(|e| {
        cleanup(&tmp_dir);
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("failed to hash git checkout from '{url}': {e}"),
            source_id,
            span,
        )
    })?;

    if let Some(exp_hex) = expected_sha256_hex
        && actual_hex != exp_hex
    {
        cleanup(&tmp_dir);
        return Err(EvalError::runtime(
            RuntimeErrorKind::Other,
            format!(
                "NAR hash mismatch for git '{url}' ({rev}): expected sha256:{exp_hex}, got sha256:{actual_hex}"
            ),
            source_id,
            span,
        ));
    }

    let store_path =
        crate::builtins::make_store_path("/nix/store", "source", &actual_hex, "source");
    let base_name = store_path
        .strip_prefix("/nix/store/")
        .unwrap_or(&store_path);
    let final_dir = sources_dir.join(base_name);

    if !final_dir.exists()
        && let Err(e) = std::fs::rename(&repo_dir, &final_dir)
        && !final_dir.exists()
    {
        cleanup(&tmp_dir);
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!(
                "failed to commit git checkout to '{}': {e}",
                final_dir.display()
            ),
            source_id,
            span,
        ));
    }
    cleanup(&tmp_dir);

    vm.mount_virtual_store_path(store_path.clone(), final_dir, Some(actual_hex.clone()));
    Ok((store_path, actual_hex))
}

/// Public helper for `builtins.fetchTarball` direct/Nix-less fetching (`exec_builtin.rs`).
pub(crate) fn fetch_tarball_nixless(
    vm: &mut Vm,
    url: &str,
    name: &str,
    expected_sha256_hex: Option<&str>,
    span: Span,
    source_id: SourceId,
) -> Result<String, EvalError> {
    let t0 = std::time::Instant::now();
    let (store_path, _hex) = fetch_and_unpack_archive_to_virtual_store(
        vm,
        url,
        None,
        name,
        expected_sha256_hex,
        span,
        source_id,
    )?;
    vm.profile.fetch_ns += t0.elapsed().as_nanos() as u64;
    vm.profile.fetch_calls += 1;
    if let Some(mount) = vm.virtual_store_mounts.get(&store_path) {
        vm.pending_store_paths.insert(
            store_path.clone(),
            crate::daemon::PendingStorePath {
                fs_path: mount.host_root.clone(),
                name: name.to_owned(),
                allowed_files: None,
                recursive: true,
            },
        );
    }
    Ok(store_path)
}

/// Public helper for `builtins.fetchurl` direct/Nix-less fetching (`exec_builtin.rs`).
/// Downloads a single file with `curl`, verifies its flat SHA-256 hash (when pinned), stores it
/// atomically under `<cache_dir>/flake-sources/<store_basename>`, mounts virtually, and registers
/// it in `vm.pending_store_paths` (`recursive: false`) so `jix build` / `jix run` can upload it
/// to `nix-daemon` via `wopAddToStore` (`fixed:sha256`) if needed.
pub(crate) fn fetch_url_nixless(
    vm: &mut Vm,
    url: &str,
    name: &str,
    expected_sha256_hex: Option<&str>,
    span: Span,
    source_id: SourceId,
) -> Result<String, EvalError> {
    let sources_dir = vm.config.flake_sources_dir();
    std::fs::create_dir_all(&sources_dir).map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!(
                "cannot create flake source cache directory '{}': {e}",
                sources_dir.display()
            ),
            source_id,
            span,
        )
    })?;

    let flat_store_path = |hex: &str| {
        let inner = crate::builtins::sha256_hex(format!("fixed:out:sha256:{hex}:").as_bytes());
        crate::builtins::make_store_path("/nix/store", "output:out", &inner, name)
    };

    if let Some(exp_hex) = expected_sha256_hex {
        let candidate = flat_store_path(exp_hex);
        if let Some(base) = candidate.strip_prefix("/nix/store/") {
            let cached = sources_dir.join(base);
            if cached.is_file() {
                vm.mount_virtual_store_file(candidate.clone(), cached.clone());
                vm.pending_store_paths.insert(
                    candidate.clone(),
                    crate::daemon::PendingStorePath {
                        fs_path: cached,
                        name: name.to_owned(),
                        allowed_files: None,
                        recursive: false,
                    },
                );
                return Ok(candidate);
            }
        }
    }

    if vm.config.offline {
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("cannot download '{url}' in --offline mode (not present in local cache)"),
            source_id,
            span,
        ));
    }

    let t0 = std::time::Instant::now();
    let seq = NIXLESS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_file = sources_dir.join(format!(".tmp-url-{}-{seq}", std::process::id()));
    let dl_res = crate::http::get_to_file_retry(
        url,
        &[],
        &tmp_file,
        Some(std::time::Duration::from_secs(300)),
        3,
    );
    vm.profile.fetch_ns += t0.elapsed().as_nanos() as u64;
    vm.profile.fetch_calls += 1;

    if let Err(err) = dl_res {
        let _ = std::fs::remove_file(&tmp_file);
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("failed to download '{url}': {err}"),
            source_id,
            span,
        ));
    }

    let bytes = std::fs::read(&tmp_file).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_file);
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("failed to read downloaded file for '{url}': {e}"),
            source_id,
            span,
        )
    })?;
    let actual_hex = crate::builtins::sha256_hex(&bytes);
    if let Some(exp_hex) = expected_sha256_hex
        && actual_hex != exp_hex
    {
        let _ = std::fs::remove_file(&tmp_file);
        return Err(EvalError::runtime(
            RuntimeErrorKind::Other,
            format!(
                "hash mismatch for '{url}': expected sha256:{exp_hex}, got sha256:{actual_hex}"
            ),
            source_id,
            span,
        ));
    }

    let store_path = flat_store_path(&actual_hex);
    let base_name = store_path
        .strip_prefix("/nix/store/")
        .unwrap_or(&store_path);
    let final_file = sources_dir.join(base_name);
    if !final_file.exists()
        && let Err(e) = std::fs::rename(&tmp_file, &final_file)
        && !final_file.exists()
    {
        let _ = std::fs::remove_file(&tmp_file);
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!(
                "failed to commit downloaded file to '{}': {e}",
                final_file.display()
            ),
            source_id,
            span,
        ));
    }
    let _ = std::fs::remove_file(&tmp_file);

    vm.mount_virtual_store_file(store_path.clone(), final_file.clone());
    vm.pending_store_paths.insert(
        store_path.clone(),
        crate::daemon::PendingStorePath {
            fs_path: final_file,
            name: name.to_owned(),
            allowed_files: None,
            recursive: false,
        },
    );
    Ok(store_path)
}

impl LockedSpec {
    fn expected_store_path_and_hex(&self) -> Option<(String, String)> {
        let nar_hash = self.nar_hash.as_deref()?;
        let (algo, hex) = crate::nar::normalize_fod_hash(nar_hash, None).ok()?;
        if algo != "sha256" {
            return None;
        }
        let store_path = crate::builtins::make_store_path("/nix/store", "source", &hex, "source");
        Some((store_path, hex))
    }

    /// Fast zero-subprocess lookup for locked flake inputs already present in `/nix/store`
    /// or previously fetched into `<cache_dir>/flake-sources/` (Nix-less cache).
    fn try_resolve_local_or_cached(&self, vm: &mut Vm) -> Option<FlakeSourceInfo> {
        let (store_path, hex) = self.expected_store_path_and_hex()?;
        let nar_hash = self.nar_hash.clone();
        let logical_base = PathBuf::from(&store_path);
        let logical_path = match &self.dir {
            Some(sub) if !sub.is_empty() => logical_base.join(sub),
            _ => logical_base.clone(),
        };

        // Tier 0: native `/nix/store/<hash>-source` (unless `JIX_NO_NIX=1` forces Nix-less mode).
        if !no_nix_mode() && logical_base.exists() && logical_path.exists() {
            let locked_url = self.to_locked_flake_url();
            return Some(FlakeSourceInfo {
                path: logical_path,
                original_ref: self.to_flake_url().unwrap_or_default(),
                locked_url,
                rev: self.rev.clone(),
                dirty_rev: None,
                nar_hash,
                last_modified: self.last_modified.unwrap_or(0),
            });
        }

        // Tier 1: Nix-less `<cache_dir>/flake-sources/<hash>-source` virtual store mount.
        let base_name = store_path.strip_prefix("/nix/store/")?;
        let cached_host = vm.config.flake_sources_dir().join(base_name);
        let host_check = match &self.dir {
            Some(sub) if !sub.is_empty() => cached_host.join(sub),
            _ => cached_host.clone(),
        };
        if cached_host.exists() && host_check.exists() {
            vm.mount_virtual_store_path(store_path, cached_host, Some(hex));
            let locked_url = self.to_locked_flake_url();
            return Some(FlakeSourceInfo {
                path: logical_path,
                original_ref: self.to_flake_url().unwrap_or_default(),
                locked_url,
                rev: self.rev.clone(),
                dirty_rev: None,
                nar_hash,
                last_modified: self.last_modified.unwrap_or(0),
            });
        }

        None
    }

    /// Fetch a locked flake input directly without requiring Nix or `/nix/store`:
    /// downloads via `curl` + `tar` (or shallow `git`), verifies `locked.narHash` with
    /// pure-Rust NAR hashing, stores atomically in `<cache_dir>/flake-sources/`, and mounts
    /// virtually at `/nix/store/<hash>-source` so all `.drv` hashes match Nix bit-for-bit.
    fn fetch_nixless(
        &self,
        vm: &mut Vm,
        span: Span,
        source_id: SourceId,
    ) -> Result<Option<FlakeSourceInfo>, EvalError> {
        let expected_hex = self.expected_store_path_and_hex().map(|(_, h)| h);
        let store_path = match self.kind.as_str() {
            "github" => {
                let Some(owner) = self.owner.as_deref() else {
                    return Ok(None);
                };
                let Some(repo) = self.repo.as_deref() else {
                    return Ok(None);
                };
                let Some(rev) = self.rev.as_deref() else {
                    return Ok(None);
                };
                let host = self.host.as_deref().unwrap_or("github.com");
                let archive_url = format!("https://{host}/{owner}/{repo}/archive/{rev}.tar.gz");
                if let Some(tok) = vm.config.access_token_for_host(host) {
                    let api_url = if host.eq_ignore_ascii_case("github.com") {
                        format!("https://api.github.com/repos/{owner}/{repo}/tarball/{rev}")
                    } else {
                        format!("https://{host}/api/v3/repos/{owner}/{repo}/tarball/{rev}")
                    };
                    let hdr = format!("Authorization: Bearer {tok}");
                    match fetch_and_unpack_archive_to_virtual_store(
                        vm,
                        &api_url,
                        Some(&hdr),
                        "source",
                        expected_hex.as_deref(),
                        span,
                        source_id,
                    ) {
                        Ok((sp, _)) => sp,
                        Err(_) => {
                            fetch_and_unpack_archive_to_virtual_store(
                                vm,
                                &archive_url,
                                None,
                                "source",
                                expected_hex.as_deref(),
                                span,
                                source_id,
                            )?
                            .0
                        }
                    }
                } else {
                    fetch_and_unpack_archive_to_virtual_store(
                        vm,
                        &archive_url,
                        None,
                        "source",
                        expected_hex.as_deref(),
                        span,
                        source_id,
                    )?
                    .0
                }
            }
            "gitlab" => {
                let Some(owner) = self.owner.as_deref() else {
                    return Ok(None);
                };
                let Some(repo) = self.repo.as_deref() else {
                    return Ok(None);
                };
                let Some(rev) = self.rev.as_deref() else {
                    return Ok(None);
                };
                let host = self.host.as_deref().unwrap_or("gitlab.com");
                let proj = format!(
                    "{}%2F{}",
                    percent_encode_path_segment(owner),
                    percent_encode_path_segment(repo)
                );
                let url = format!(
                    "https://{host}/api/v4/projects/{proj}/repository/archive.tar.gz?sha={rev}"
                );
                let hdr = vm
                    .config
                    .access_token_for_host(host)
                    .map(|t| format!("PRIVATE-TOKEN: {t}"));
                fetch_and_unpack_archive_to_virtual_store(
                    vm,
                    &url,
                    hdr.as_deref(),
                    "source",
                    expected_hex.as_deref(),
                    span,
                    source_id,
                )?
                .0
            }
            "sourcehut" => {
                let Some(owner) = self.owner.as_deref() else {
                    return Ok(None);
                };
                let Some(repo) = self.repo.as_deref() else {
                    return Ok(None);
                };
                let Some(rev) = self.rev.as_deref() else {
                    return Ok(None);
                };
                let host = self.host.as_deref().unwrap_or("git.sr.ht");
                let url = format!("https://{host}/{owner}/{repo}/archive/{rev}.tar.gz");
                fetch_and_unpack_archive_to_virtual_store(
                    vm,
                    &url,
                    None,
                    "source",
                    expected_hex.as_deref(),
                    span,
                    source_id,
                )?
                .0
            }
            "tarball" => {
                let Some(url) = self.url.as_deref() else {
                    return Ok(None);
                };
                fetch_and_unpack_archive_to_virtual_store(
                    vm,
                    url,
                    None,
                    "source",
                    expected_hex.as_deref(),
                    span,
                    source_id,
                )?
                .0
            }
            "git" => {
                let Some(url) = self.url.as_deref() else {
                    return Ok(None);
                };
                let Some(rev) = self.rev.as_deref() else {
                    return Ok(None);
                };
                fetch_git_to_virtual_store(
                    vm,
                    url,
                    rev,
                    self.submodules.unwrap_or(false),
                    expected_hex.as_deref(),
                    span,
                    source_id,
                )?
                .0
            }
            _ => return Ok(None),
        };

        let logical_base = PathBuf::from(&store_path);
        let logical_path = match &self.dir {
            Some(sub) if !sub.is_empty() => logical_base.join(sub),
            _ => logical_base,
        };
        Ok(Some(FlakeSourceInfo {
            path: logical_path,
            original_ref: self.to_flake_url().unwrap_or_default(),
            locked_url: self.to_locked_flake_url(),
            rev: self.rev.clone(),
            dirty_rev: None,
            nar_hash: self.nar_hash.clone(),
            last_modified: self.last_modified.unwrap_or(0),
        }))
    }

    fn to_locked_flake_url(&self) -> Option<String> {
        let mut base = self.to_flake_url()?;
        if let Some(ref nh) = self.nar_hash {
            let encoded = nh.replace('+', "%2B").replace('=', "%3D");
            let sep = if base.contains('?') { '&' } else { '?' };
            base.push_str(&format!("{sep}narHash={encoded}"));
        }
        Some(base)
    }

    fn to_flake_url(&self) -> Option<String> {
        match self.kind.as_str() {
            "path" => self.path.as_ref().map(|p| format!("path:{p}")),
            "github" => {
                let owner = self.owner.as_deref()?;
                let repo = self.repo.as_deref()?;
                if let Some(rev) = &self.rev {
                    Some(format!("github:{owner}/{repo}/{rev}"))
                } else {
                    Some(format!("github:{owner}/{repo}"))
                }
            }
            "gitlab" => {
                let owner = self.owner.as_deref()?;
                let repo = self.repo.as_deref()?;
                if let Some(rev) = &self.rev {
                    Some(format!("gitlab:{owner}/{repo}/{rev}"))
                } else {
                    Some(format!("gitlab:{owner}/{repo}"))
                }
            }
            "sourcehut" => {
                let owner = self.owner.as_deref()?;
                let repo = self.repo.as_deref()?;
                if let Some(rev) = &self.rev {
                    Some(format!("sourcehut:{owner}/{repo}/{rev}"))
                } else {
                    Some(format!("sourcehut:{owner}/{repo}"))
                }
            }
            "git" => {
                let url = self.url.as_deref()?;
                if let Some(rev) = &self.rev {
                    Some(format!("git+{url}?rev={rev}"))
                } else {
                    Some(format!("git+{url}"))
                }
            }
            "tarball" => self.url.clone(),
            _ => None,
        }
    }
}

/// Parse a direct remote flake ref (`github:owner/repo/ref`, `gitlab:...`, `sourcehut:...`,
/// `https://...`) into a synthetic `LockedSpec` so `jix eval github:owner/repo/rev#...`
/// also works without Nix installed!
fn parse_direct_remote_ref_for_nixless(raw_ref: &str) -> Option<LockedSpec> {
    let (base, query) = raw_ref.split_once('?').unwrap_or((raw_ref, ""));
    let mut dir = None;
    let mut host = None;
    let mut rev_q = None;
    let mut ref_q = None;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            match k {
                "dir" if !v.is_empty() => dir = Some(v.to_owned()),
                "host" if !v.is_empty() => host = Some(v.to_owned()),
                "rev" if !v.is_empty() => rev_q = Some(v.to_owned()),
                "ref" if !v.is_empty() => ref_q = Some(v.to_owned()),
                _ => {}
            }
        }
    }

    for kind in ["github", "gitlab", "sourcehut"] {
        if let Some(rest) = base.strip_prefix(&format!("{kind}:")) {
            let mut parts = rest.splitn(3, '/');
            let owner = parts.next()?.to_owned();
            let repo = parts.next()?.to_owned();
            let rev = parts
                .next()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or(rev_q)
                .or(ref_q)
                .unwrap_or_else(|| "HEAD".to_owned());
            return Some(LockedSpec {
                kind: kind.to_owned(),
                host,
                path: None,
                owner: Some(owner),
                repo: Some(repo),
                rev: Some(rev),
                url: None,
                dir,
                submodules: None,
                nar_hash: None,
                last_modified: None,
            });
        }
    }

    if base.starts_with("https://") || base.starts_with("http://") {
        return Some(LockedSpec {
            kind: "tarball".to_owned(),
            host: None,
            path: None,
            owner: None,
            repo: None,
            rev: None,
            url: Some(raw_ref.to_owned()),
            dir,
            submodules: None,
            nar_hash: None,
            last_modified: None,
        });
    }

    None
}

/// Resolve a flake reference string into a local filesystem/store directory.
pub fn resolve_flake_source(
    vm: &mut Vm,
    raw_ref: &str,
    span: Span,
    source_id: SourceId,
) -> Result<FlakeSourceInfo, EvalError> {
    let trimmed = raw_ref.trim();
    // Strip optional query params for local path / registry refs (`path:/foo?narHash=...`)
    let (base_ref, query) = trimmed.split_once('?').unwrap_or((trimmed, ""));
    let query_opt = (!query.is_empty()).then_some(query);

    // 1. Explicit `path:` or filesystem paths (`.`, `./...`, `../...`, `/...`, `git+file://...`)
    if let Some(rest) = base_ref.strip_prefix("path:") {
        return resolve_local_dir(vm, Path::new(rest), raw_ref, true, span, source_id);
    }
    if let Some(rest) = base_ref.strip_prefix("git+file://") {
        let local = rest.strip_prefix("localhost").unwrap_or(rest);
        if Path::new(local).exists() {
            return resolve_local_dir(vm, Path::new(local), raw_ref, false, span, source_id);
        }
    }
    if base_ref == "."
        || base_ref == ".."
        || base_ref.starts_with("./")
        || base_ref.starts_with("../")
        || base_ref.starts_with('/')
    {
        return resolve_local_dir(vm, Path::new(base_ref), raw_ref, false, span, source_id);
    }

    // 2. Default `nixpkgs` resolution via `NIX_PATH`'s `nixpkgs=` entry (only when no `/<ref>` override)!
    let reg_candidate = base_ref.strip_prefix("flake:").unwrap_or(base_ref);
    if reg_candidate == "nixpkgs"
        && query_opt.is_none()
        && !no_nix_mode()
        && let Some(np) = vm.default_nixpkgs_path()
        && np.exists()
    {
        let locked_url = Some(format!("path:{}", np.display()));
        return Ok(FlakeSourceInfo {
            path: np,
            original_ref: raw_ref.to_owned(),
            locked_url,
            rev: None,
            dirty_rev: None,
            nar_hash: None,
            last_modified: 0,
        });
    }

    // 3. Flake registries (`~/.config/nix/registry.json`, `/etc/nix/registry.json`,
    //    `~/.cache/nix/flake-registry.json`, and well-known global defaults), preserving `/<ref>`
    //    and `?query` overrides! Supports both indirect `nixpkgs` and explicit `flake:nixpkgs`.
    if !reg_candidate.contains(':') {
        let (reg_id, sub_ref) = match reg_candidate.split_once('/') {
            Some((id, r)) if !r.is_empty() => (id, Some(r)),
            _ => (reg_candidate, None),
        };
        if let Some(resolved) = lookup_registry_target(reg_id, sub_ref, query_opt) {
            return resolve_flake_source(vm, &resolved, span, source_id);
        }
    }

    // 4. Remote flake URL (`github:...`, `git+...`, etc.):
    //    If Nix is unavailable (or `JIX_NO_NIX=1`), fetch directly into the virtual store cache;
    //    otherwise try `nix flake prefetch --json` and fall back to Nix-less fetch on failure.
    if !nix_store_usable()
        && let Some(spec) = parse_direct_remote_ref_for_nixless(trimmed)
        && let Some(info) = spec.fetch_nixless(vm, span, source_id)?
    {
        return Ok(info);
    }
    match prefetch_flake_url(vm, raw_ref, span, source_id) {
        Ok(info) => Ok(info),
        Err(nix_err) => {
            if let Some(spec) = parse_direct_remote_ref_for_nixless(trimmed)
                && let Ok(Some(info)) = spec.fetch_nixless(vm, span, source_id)
            {
                return Ok(info);
            }
            Err(nix_err)
        }
    }
}

/// Check if `dir` (or any ancestor directory) contains a `.git` entry so we never spawn `git`
/// on `/nix/store/...` or plain non-Git directories.
fn has_git_ancestor(dir: &Path) -> bool {
    if dir.starts_with("/nix/store") {
        return false;
    }
    let mut cur = Some(dir);
    while let Some(d) = cur {
        if d.join(".git").exists() {
            return true;
        }
        cur = d.parent();
    }
    false
}

/// Probe a local Git working tree for upstream-Nix-compatible `self` metadata:
/// - Clean tree: `(Some(head_sha), None, head_commit_timestamp)`
/// - Dirty tree: `(None, Some("<head_sha>-dirty"), head_commit_timestamp)`
fn probe_local_git_metadata(dir: &Path) -> Option<(Option<String>, Option<String>, i64)> {
    if !has_git_ancestor(dir) {
        return None;
    }
    let log_out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["log", "-1", "--format=%H%n%ct", "HEAD"])
        .output()
        .ok()?;
    if !log_out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&log_out.stdout);
    let mut lines = text.lines();
    let head_rev = lines.next()?.trim().to_owned();
    if head_rev.len() != 40 || !head_rev.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let commit_ts = lines
        .next()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .unwrap_or(0);

    let is_dirty = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()
        .ok()
        .is_some_and(|st| st.status.success() && !st.stdout.is_empty());

    if is_dirty {
        Some((None, Some(format!("{head_rev}-dirty")), commit_ts))
    } else {
        Some((Some(head_rev), None, commit_ts))
    }
}

fn dir_flake_mtime(dir: &Path) -> i64 {
    let probe = dir.join("flake.nix");
    std::fs::metadata(&probe)
        .or_else(|_| std::fs::metadata(dir))
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn resolve_local_dir(
    vm: &Vm,
    path: &Path,
    original_ref: &str,
    is_explicit_path: bool,
    span: Span,
    source_id: SourceId,
) -> Result<FlakeSourceInfo, EvalError> {
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else {
        vm.base_dir.join(path)
    };
    let canon = resolved.canonicalize().map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("cannot resolve flake path '{}': {e}", resolved.display()),
            source_id,
            span,
        )
    })?;
    let (rev, dirty_rev, last_modified) =
        if !is_explicit_path && let Some((r, dr, ts)) = probe_local_git_metadata(&canon) {
            (r, dr, ts)
        } else {
            (None, None, dir_flake_mtime(&canon))
        };
    let locked_url = if !is_explicit_path && (rev.is_some() || dirty_rev.is_some()) {
        if let Some(ref r) = rev {
            Some(format!("git+file://{}?rev={r}", canon.display()))
        } else {
            Some(format!("git+file://{}", canon.display()))
        }
    } else {
        Some(format!("path:{}", canon.display()))
    };
    Ok(FlakeSourceInfo {
        path: canon,
        original_ref: original_ref.to_owned(),
        locked_url,
        rev,
        dirty_rev,
        nar_hash: None,
        last_modified,
    })
}

fn format_registry_target(
    entry: &RegistryTo,
    id: &str,
    sub_ref: Option<&str>,
    query: Option<&str>,
) -> Option<String> {
    let base = match entry.kind.as_deref()? {
        "path" => {
            // A local `path:` registry entry cannot accept a `/<branch-or-rev>` override;
            // fall through to later registries (e.g. global `github:NixOS/nixpkgs`) when `sub_ref` is given.
            if sub_ref.is_some() {
                return None;
            }
            format!("path:{}", entry.path.as_deref()?)
        }
        kind @ ("github" | "gitlab" | "sourcehut") => {
            let owner = entry.owner.as_deref()?;
            let repo = entry.repo.as_deref()?;
            let effective_ref = sub_ref
                .or(entry.rev.as_deref())
                .or(entry.git_ref.as_deref());
            let mut url = match effective_ref {
                Some(r) if !r.is_empty() => format!("{kind}:{owner}/{repo}/{r}"),
                _ => format!("{kind}:{owner}/{repo}"),
            };
            let mut extra_q: Vec<String> = Vec::new();
            if let Some(ref h) = entry.host {
                extra_q.push(format!("host={h}"));
            }
            if let Some(ref d) = entry.dir {
                extra_q.push(format!("dir={d}"));
            }
            if !extra_q.is_empty() {
                url.push('?');
                url.push_str(&extra_q.join("&"));
            }
            url
        }
        "git" => {
            let mut url = entry.url.clone()?;
            if let Some(sr) = sub_ref {
                let param = if sr.len() == 40 && sr.bytes().all(|b| b.is_ascii_hexdigit()) {
                    format!("rev={sr}")
                } else {
                    format!("ref={sr}")
                };
                url.push(if url.contains('?') { '&' } else { '?' });
                url.push_str(&param);
            }
            url
        }
        "tarball" => {
            let url = entry.url.as_deref()?;
            if let Some(sr) = sub_ref {
                if id == "nixpkgs" && url.contains("channels.nixos.org/") {
                    let ext = if url.ends_with(".tar.zst") {
                        ".tar.zst"
                    } else {
                        ".tar.xz"
                    };
                    format!("https://channels.nixos.org/{sr}/nixexprs{ext}")
                } else {
                    // Tarball URL doesn't support arbitrary ref override; let later registries handle it.
                    return None;
                }
            } else {
                url.to_owned()
            }
        }
        _ => return None,
    };

    if let Some(q) = query
        && !q.is_empty()
    {
        let sep = if base.contains('?') { '&' } else { '?' };
        Some(format!("{base}{sep}{q}"))
    } else {
        Some(base)
    }
}

/// Resolve an indirect flake registry identifier (with optional `/<sub_ref>` and `?query`)
/// across:
/// 1. User registry (`~/.config/nix/registry.json`)
/// 2. System registry (`/etc/nix/registry.json`)
/// 3. Cached global Nix registry (`~/.cache/nix/flake-registry.json`)
/// 4. Well-known upstream global registry defaults (`nixpkgs`, `flake-utils`, `home-manager`, etc.)
pub fn lookup_registry_target(
    id: &str,
    sub_ref: Option<&str>,
    query: Option<&str>,
) -> Option<String> {
    let mut candidates = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        let home_path = PathBuf::from(&home);
        candidates.push(home_path.join(".config/nix/registry.json"));
        candidates.push(PathBuf::from("/etc/nix/registry.json"));
        candidates.push(home_path.join(".cache/nix/flake-registry.json"));
    } else {
        candidates.push(PathBuf::from("/etc/nix/registry.json"));
    }

    for reg_path in candidates {
        let Ok(text) = std::fs::read_to_string(&reg_path) else {
            continue;
        };
        let Ok(reg) = serde_json::from_str::<RegistryFile>(&text) else {
            continue;
        };
        for entry in &reg.flakes {
            if entry.from.id.as_deref() == Some(id)
                && let Some(resolved) = format_registry_target(&entry.to, id, sub_ref, query)
            {
                return Some(resolved);
            }
        }
    }

    // Built-in fallback for common global flake-registry entries (useful on fresh CI runners
    // without a cached `~/.cache/nix/flake-registry.json`!).
    let builtin_to = match id {
        "nixpkgs" => Some(("NixOS", "nixpkgs", None)),
        "nixpkgs-darwin" => Some(("NixOS", "nixpkgs", Some("nixpkgs-25.05-darwin"))),
        "templates" => Some(("NixOS", "templates", None)),
        "bundlers" => Some(("NixOS", "bundlers", None)),
        "nix" => Some(("NixOS", "nix", None)),
        "flake-utils" => Some(("numtide", "flake-utils", None)),
        "home-manager" => Some(("nix-community", "home-manager", None)),
        "flake-compat" => Some(("edolstra", "flake-compat", None)),
        "darwin" | "nix-darwin" => Some(("LnL7", "nix-darwin", None)),
        "systems" => Some(("nix-systems", "default", None)),
        _ => None,
    };
    if let Some((owner, repo, default_ref)) = builtin_to {
        let entry = RegistryTo {
            kind: Some("github".to_owned()),
            path: None,
            owner: Some(owner.to_owned()),
            repo: Some(repo.to_owned()),
            host: None,
            dir: None,
            git_ref: default_ref.map(str::to_owned),
            rev: None,
            url: None,
        };
        return format_registry_target(&entry, id, sub_ref, query);
    }
    None
}

#[derive(Deserialize)]
struct PrefetchOutput {
    #[serde(rename = "storePath")]
    store_path: String,
    hash: Option<String>,
    locked: Option<LockedSpec>,
}

#[derive(serde::Serialize, Deserialize)]
struct CachedPrefetchEntry {
    url: String,
    store_path: String,
    #[serde(default)]
    locked_url: Option<String>,
    rev: Option<String>,
    nar_hash: Option<String>,
    last_modified: i64,
}

static PREFETCH_MEM_CACHE: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, FlakeSourceInfo>>,
> = std::sync::OnceLock::new();

fn is_hex_git_rev(s: &str) -> bool {
    (s.len() == 40 || s.len() == 64) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Returns true iff `url` unambiguously pins an immutable revision or content hash
/// (e.g., `git+https://...?rev=<40-hex>`, `github:owner/repo/<40-hex>`, or `?narHash=sha256-...`),
/// so its `/nix/store/<hash>-source` resolution can be safely cached across evaluations as long
/// as that store path still exists on disk.
fn is_immutable_prefetch_url(url: &str) -> bool {
    let trimmed = url.trim();
    if let Some((_, query)) = trimmed.split_once('?') {
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                if k == "rev" && is_hex_git_rev(v) {
                    return true;
                }
                if k == "narHash" && v.starts_with("sha256-") && v.len() >= 50 {
                    return true;
                }
            }
        }
    }
    for prefix in ["github:", "gitlab:", "sourcehut:"] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let path_part = rest.split_once('?').map(|(p, _)| p).unwrap_or(rest);
            let mut segs = path_part.split('/');
            let _owner = segs.next();
            let _repo = segs.next();
            if let Some(rev) = segs.next()
                && segs.next().is_none()
                && is_hex_git_rev(rev)
            {
                return true;
            }
        }
    }
    false
}

fn prefetch_cache_file(vm: &Vm, url: &str) -> PathBuf {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(url.as_bytes());
    let digest = h.finalize();
    let mut hex = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    let sources_dir = vm.config.flake_sources_dir();
    let base = sources_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or(sources_dir);
    base.join("prefetch").join(format!("{hex}.json"))
}

fn try_load_cached_prefetch(vm: &Vm, url: &str) -> Option<FlakeSourceInfo> {
    if !is_immutable_prefetch_url(url) {
        return None;
    }
    // 1. In-process memo (zero syscalls beyond `.exists()` across workers/repeated calls)
    let mem = PREFETCH_MEM_CACHE.get_or_init(|| std::sync::Mutex::new(Default::default()));
    if let Ok(guard) = mem.lock()
        && let Some(info) = guard.get(url).cloned()
        && info.path.exists()
    {
        return Some(info);
    }
    // 2. Persistent lock-free per-URL JSON entry in `<cache_dir>/prefetch/<hash>.json`
    let cache_path = prefetch_cache_file(vm, url);
    let bytes = std::fs::read(&cache_path).ok()?;
    let entry: CachedPrefetchEntry = serde_json::from_slice(&bytes).ok()?;
    if entry.url != url {
        return None;
    }
    let store_path = PathBuf::from(&entry.store_path);
    if !store_path.exists() {
        let _ = std::fs::remove_file(&cache_path);
        return None;
    }
    let info = FlakeSourceInfo {
        path: store_path,
        original_ref: url.to_owned(),
        locked_url: entry.locked_url.or_else(|| Some(url.to_owned())),
        rev: entry.rev,
        dirty_rev: None,
        nar_hash: entry.nar_hash,
        last_modified: entry.last_modified,
    };
    if let Ok(mut guard) = mem.lock() {
        guard.insert(url.to_owned(), info.clone());
    }
    Some(info)
}

fn store_cached_prefetch(vm: &Vm, url: &str, info: &FlakeSourceInfo) {
    if !is_immutable_prefetch_url(url) || !info.path.exists() {
        return;
    }
    let mem = PREFETCH_MEM_CACHE.get_or_init(|| std::sync::Mutex::new(Default::default()));
    if let Ok(mut guard) = mem.lock() {
        guard.insert(url.to_owned(), info.clone());
    }

    let cache_path = prefetch_cache_file(vm, url);
    if let Some(parent) = cache_path.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return;
    }
    let entry = CachedPrefetchEntry {
        url: url.to_owned(),
        store_path: info.path.to_string_lossy().into_owned(),
        locked_url: info.locked_url.clone(),
        rev: info.rev.clone(),
        nar_hash: info.nar_hash.clone(),
        last_modified: info.last_modified,
    };
    if let Ok(bytes) = serde_json::to_vec(&entry) {
        let seq = NIXLESS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = cache_path.with_extension(format!("{}.{seq}.tmp", std::process::id()));
        if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, &cache_path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

fn prefetch_flake_url(
    vm: &Vm,
    url: &str,
    span: Span,
    source_id: SourceId,
) -> Result<FlakeSourceInfo, EvalError> {
    if !vm.config.refresh
        && let Some(cached) = try_load_cached_prefetch(vm, url)
    {
        return Ok(cached);
    }

    if vm.config.offline {
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!(
                "cannot fetch remote flake '{url}' in --offline mode (not present in local store or prefetch cache)"
            ),
            source_id,
            span,
        ));
    }

    let mut cmd = Command::new("nix");
    cmd.args([
        "--extra-experimental-features",
        "nix-command flakes",
        "flake",
        "prefetch",
        "--json",
    ]);
    if vm.config.refresh {
        cmd.arg("--refresh");
    }
    cmd.arg(url);
    let out = cmd.output().map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("failed to invoke `nix flake prefetch` for '{url}': {e}"),
            source_id,
            span,
        )
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("cannot fetch flake '{url}': {}", stderr.trim()),
            source_id,
            span,
        ));
    }
    let parsed: PrefetchOutput = serde_json::from_slice(&out.stdout).map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::Other,
            format!("invalid JSON from `nix flake prefetch` for '{url}': {e}"),
            source_id,
            span,
        )
    })?;
    let rev = parsed.locked.as_ref().and_then(|l| l.rev.clone());
    let last_modified = parsed
        .locked
        .as_ref()
        .and_then(|l| l.last_modified)
        .unwrap_or(0);
    let nar_hash = parsed
        .hash
        .or_else(|| parsed.locked.as_ref().and_then(|l| l.nar_hash.clone()));
    let locked_url = parsed
        .locked
        .as_ref()
        .and_then(|l| {
            let mut l_clone = l.clone();
            if l_clone.nar_hash.is_none() {
                l_clone.nar_hash = nar_hash.clone();
            }
            l_clone.to_locked_flake_url()
        })
        .or_else(|| Some(url.to_owned()));
    let info = FlakeSourceInfo {
        path: PathBuf::from(parsed.store_path),
        original_ref: url.to_owned(),
        locked_url,
        rev,
        dirty_rev: None,
        nar_hash,
        last_modified,
    };
    store_cached_prefetch(vm, url, &info);
    Ok(info)
}

pub(crate) fn format_last_modified_date(secs: i64) -> String {
    if secs <= 0 {
        return "19700101000000".to_owned();
    }
    // Simple UTC YYYYMMDDHHMMSS conversion (Howard Hinnant civil-from-days algorithm).
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}{hh:02}{mm:02}{ss:02}")
}

/// Build the `sourceInfo` + base attributes (`outPath`, `lastModified`, `rev`, `narHash`, etc.).
fn build_source_info_attrset(vm: &mut Vm, info: &FlakeSourceInfo) -> Value {
    let out_path_str = info.path.to_string_lossy();
    let out_path_sid = vm.interner.intern(&out_path_str);
    let out_path_val = if out_path_str.starts_with("/nix/store/") {
        let ctx = vm
            .heap
            .contexts
            .single(jix_value::ContextElement::Plain(out_path_sid));
        vm.heap.make_string(out_path_sid, ctx)
    } else {
        Value::string_plain(out_path_sid)
    };
    let lm_date = format_last_modified_date(info.last_modified);

    let mut entries = vec![
        AttrEntry {
            key: vm.syms.out_path,
            value: out_path_val,
        },
        AttrEntry {
            key: vm.interner.intern("lastModified"),
            value: vm.heap.make_int(info.last_modified),
        },
        AttrEntry {
            key: vm.interner.intern("lastModifiedDate"),
            value: Value::string_plain(vm.interner.intern(&lm_date)),
        },
    ];
    if let Some(ref rev) = info.rev {
        entries.push(AttrEntry {
            key: vm.interner.intern("rev"),
            value: Value::string_plain(vm.interner.intern(rev)),
        });
        let short = &rev[..rev.len().min(7)];
        entries.push(AttrEntry {
            key: vm.interner.intern("shortRev"),
            value: Value::string_plain(vm.interner.intern(short)),
        });
    }
    if let Some(ref dirty_rev) = info.dirty_rev {
        entries.push(AttrEntry {
            key: vm.interner.intern("dirtyRev"),
            value: Value::string_plain(vm.interner.intern(dirty_rev)),
        });
        let base = dirty_rev.strip_suffix("-dirty").unwrap_or(dirty_rev);
        let short_dirty = format!("{}-dirty", &base[..base.len().min(7)]);
        entries.push(AttrEntry {
            key: vm.interner.intern("dirtyShortRev"),
            value: Value::string_plain(vm.interner.intern(&short_dirty)),
        });
    }
    if let Some(ref nh) = info.nar_hash {
        entries.push(AttrEntry {
            key: vm.interner.intern("narHash"),
            value: Value::string_plain(vm.interner.intern(nh)),
        });
    }
    Value::attrset(vm.heap.alloc_attrset(entries))
}

fn resolve_lock_node_name<'a>(lock: &'a FlakeLock, input_ref: &'a LockInputRef) -> Option<&'a str> {
    match input_ref {
        LockInputRef::NodeName(name) => Some(name.as_str()),
        LockInputRef::Follows(path) => {
            let mut cur = lock.root.as_str();
            for step in path {
                let node = lock.nodes.get(cur)?;
                let next_ref = node.inputs.get(step)?;
                cur = resolve_lock_node_name(lock, next_ref)?;
            }
            Some(cur)
        }
    }
}

/// Stored `flake.lock` state backing lazy per-input thunks (`BuiltinId::LazyFlakeInput`).
///
/// Matches upstream Nix's lazy flake input semantics: locked inputs are ONLY fetched and
/// evaluated when `outputs` actually forces them, avoiding unnecessary network/prefetch work
/// for unused inputs (e.g. `home-manager`, `nixos-hardware`, or a secondary `nixpkgs` pin).
pub(crate) struct FlakeLockState {
    lock: FlakeLock,
    node_names: Vec<String>,
    node_indices: BTreeMap<String, usize>,
    node_cache: BTreeMap<String, Value>,
}

impl FlakeLockState {
    fn new(lock: FlakeLock) -> Self {
        let mut node_names = Vec::with_capacity(lock.nodes.len());
        let mut node_indices = BTreeMap::new();
        for (idx, name) in lock.nodes.keys().enumerate() {
            node_names.push(name.clone());
            node_indices.insert(name.clone(), idx);
        }
        Self {
            lock,
            node_names,
            node_indices,
            node_cache: BTreeMap::new(),
        }
    }

    pub(crate) fn cached_node_value(&self, node_idx: usize) -> Option<Value> {
        let name = self.node_names.get(node_idx)?;
        self.node_cache.get(name).copied()
    }

    pub(crate) fn node_name(&self, node_idx: usize) -> Option<&str> {
        self.node_names.get(node_idx).map(String::as_str)
    }

    pub(crate) fn insert_cached_node(&mut self, name: String, val: Value) {
        self.node_cache.entry(name).or_insert(val);
    }

    /// Read-only resolution for non-flake (`flake = false`) locked inputs whose store path
    /// already exists natively in `/nix/store/` or is already mounted in `virtual_store_mounts`.
    pub(crate) fn resolve_non_flake_local_node(
        &self,
        node_idx: usize,
        virtual_store_mounts: &jix_arena::FxHashMap<String, crate::vm::VirtualStoreMount>,
    ) -> Option<(String, FlakeSourceInfo)> {
        let node_name = self.node_names.get(node_idx)?;
        let node = self.lock.nodes.get(node_name)?;
        if node.flake != Some(false) {
            return None;
        }
        let locked = node.locked.as_ref()?;
        let (store_path, _) = locked.expected_store_path_and_hex()?;
        let logical_base = PathBuf::from(&store_path);
        let logical_path = match &locked.dir {
            Some(sub) if !sub.is_empty() => logical_base.join(sub),
            _ => logical_base.clone(),
        };
        let available = if !no_nix_mode() && logical_base.exists() && logical_path.exists() {
            true
        } else if let Some(mount) = virtual_store_mounts.get(&store_path) {
            let host_check = match &locked.dir {
                Some(sub) if !sub.is_empty() => mount.host_root.join(sub),
                _ => mount.host_root.clone(),
            };
            mount.host_root.exists() && host_check.exists()
        } else {
            false
        };
        if !available {
            return None;
        }
        Some((
            node_name.clone(),
            FlakeSourceInfo {
                path: logical_path,
                original_ref: locked.to_flake_url().unwrap_or_default(),
                locked_url: locked.to_locked_flake_url(),
                rev: locked.rev.clone(),
                dirty_rev: None,
                nar_hash: locked.nar_hash.clone(),
                last_modified: locked.last_modified.unwrap_or(0),
            },
        ))
    }
}

/// Evaluate a single locked `flake.lock` node on demand when its lazy input thunk is forced.
pub(crate) fn eval_locked_node_by_id(
    vm: &mut Vm,
    lock_id: usize,
    node_idx: usize,
    span: Span,
    source_id: SourceId,
) -> Result<Value, EvalError> {
    let (node_name, cached_opt, locked, is_flake, sub_input_specs) = {
        let state = vm.flake_locks.get(lock_id).ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::Other,
                format!("invalid flake lock id {lock_id}"),
                source_id,
                span,
            )
        })?;
        let node_name = state.node_names.get(node_idx).cloned().ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::Other,
                format!("invalid flake lock node index {node_idx}"),
                source_id,
                span,
            )
        })?;
        if let Some(&cached) = state.node_cache.get(&node_name) {
            return Ok(cached);
        }
        let node = state.lock.nodes.get(&node_name).ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::Other,
                format!("missing flake.lock node '{node_name}'"),
                source_id,
                span,
            )
        })?;
        let locked = node.locked.clone().ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::Other,
                format!("flake.lock node '{node_name}' has no locked entry"),
                source_id,
                span,
            )
        })?;
        let mut sub_specs = Vec::with_capacity(node.inputs.len());
        for (inp_name, inp_ref) in &node.inputs {
            if let Some(target_name) = resolve_lock_node_name(&state.lock, inp_ref)
                && let Some(&target_idx) = state.node_indices.get(target_name)
            {
                sub_specs.push((inp_name.clone(), target_idx));
            }
        }
        (node_name, None::<Value>, locked, node.flake, sub_specs)
    };
    let _ = cached_opt;

    // Tier 0 & Tier 1: zero-subprocess lookup from `/nix/store/<narHash>-source` or
    // `<cache_dir>/flake-sources/<narHash>-source` (virtual store mount).
    let mut info = if let Some(local) = locked.try_resolve_local_or_cached(vm) {
        local
    } else if locked.kind == "path" {
        let p = locked.path.as_deref().ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::Other,
                format!("flake.lock path node '{node_name}' is missing 'path'"),
                source_id,
                span,
            )
        })?;
        resolve_local_dir(
            vm,
            Path::new(p),
            &format!("path:{p}"),
            true,
            span,
            source_id,
        )?
    } else {
        // Tier 2: fast direct curl+tar+NAR-verify fetch into `<cache_dir>/flake-sources/`
        // (avoids per-input `nix flake prefetch` startup & daemon overhead on cold Linux/macOS CI
        // runners, and caches automatically across runs in `~/.cache/jix/flake-sources/`!).
        let t_fetch = std::time::Instant::now();
        let direct = locked.fetch_nixless(vm, span, source_id);
        match direct {
            Ok(Some(fetched)) => {
                vm.profile.fetch_ns += t_fetch.elapsed().as_nanos() as u64;
                vm.profile.fetch_calls += 1;
                fetched
            }
            Ok(None) | Err(_) if nix_store_usable() => {
                let url = locked.to_flake_url().ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!(
                            "unsupported flake.lock input type '{}' for node '{node_name}'",
                            locked.kind
                        ),
                        source_id,
                        span,
                    )
                })?;
                let res = resolve_flake_source(vm, &url, span, source_id)?;
                vm.profile.fetch_ns += t_fetch.elapsed().as_nanos() as u64;
                vm.profile.fetch_calls += 1;
                res
            }
            Ok(None) => {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::Other,
                    format!(
                        "unsupported flake.lock input type '{}' for Nix-less evaluation of node '{node_name}'",
                        locked.kind
                    ),
                    source_id,
                    span,
                ));
            }
            Err(e) => return Err(e),
        }
    };
    if info.rev.is_none() {
        info.rev = locked.rev.clone();
    }
    if info.nar_hash.is_none() {
        info.nar_hash = locked.nar_hash.clone();
    }
    if info.last_modified == 0
        && let Some(lm) = locked.last_modified
    {
        info.last_modified = lm;
    }

    if is_flake == Some(false) {
        let src_val = build_source_info_attrset(vm, &info);
        if let Some(state) = vm.flake_locks.get_mut(lock_id) {
            state.node_cache.insert(node_name, src_val);
        }
        return Ok(src_val);
    }

    // Sub-flake inputs are ALSO lazy thunks pointing into the same lockfile (memoized!).
    let mut sub_inputs: Vec<(String, Value)> = Vec::with_capacity(sub_input_specs.len());
    for (inp_name, target_idx) in sub_input_specs {
        let thunk_val = vm.make_lazy_flake_input_thunk(lock_id, target_idx);
        sub_inputs.push((inp_name, thunk_val));
    }
    let val = eval_flake_dir_with_inputs(vm, &info, Some(sub_inputs), span, source_id)?;
    if let Some(state) = vm.flake_locks.get_mut(lock_id) {
        state.node_cache.insert(node_name, val);
    }
    Ok(val)
}

/// Evaluate a flake reference (e.g. `"nixpkgs"`, `"."`, `"/etc/nixpkgs-path"`) and return its
/// full evaluated flake attrset (`self`).
pub fn eval_flake(
    vm: &mut Vm,
    flake_ref: &str,
    span: Span,
    source_id: SourceId,
) -> Result<Value, EvalError> {
    let info = resolve_flake_source(vm, flake_ref, span, source_id)?;
    eval_flake_dir_with_inputs(vm, &info, None, span, source_id)
}

/// Inspect flake metadata (`jix flake metadata`).
pub fn inspect_flake_metadata(vm: &mut Vm, flake_ref: &str) -> Result<FlakeMetadata, EvalError> {
    let span = Span::default();
    let info = resolve_flake_source(vm, flake_ref, span, 0)?;
    let flake_nix = info.path.join("flake.nix");
    let raw = vm.import_file(&flake_nix, &[], span, 0)?;
    let aid = vm.expect_attrset(raw, span, 0)?;
    let desc_sym = vm.interner.intern("description");
    let description = if let Some(dv) = vm.heap.attrset_get(aid, desc_sym) {
        let (sid, _) = vm.expect_string(dv, span, 0)?;
        Some(vm.interner.resolve(sid).to_owned())
    } else {
        None
    };

    let mut inputs = Vec::new();
    let lock_path = info.path.join("flake.lock");
    if vm.vfs_path_exists(&lock_path)
        && let Ok(text) = vm.vfs_read_to_string(&lock_path)
        && let Ok(lock) = serde_json::from_str::<FlakeLock>(&text)
        && let Some(root_node) = lock.nodes.get(&lock.root)
    {
        for (name, inp_ref) in &root_node.inputs {
            if let Some(node_name) = resolve_lock_node_name(&lock, inp_ref)
                && let Some(node) = lock.nodes.get(node_name)
                && let Some(locked) = &node.locked
            {
                if let Some(local) = locked.try_resolve_local_or_cached(vm) {
                    inputs.push((name.clone(), local.path));
                } else if !nix_store_usable()
                    && let Ok(Some(src)) = locked.fetch_nixless(vm, span, 0)
                {
                    inputs.push((name.clone(), src.path));
                } else if let Some(url) = locked.to_flake_url()
                    && let Ok(src) = resolve_flake_source(vm, &url, span, 0)
                {
                    inputs.push((name.clone(), src.path));
                }
            }
        }
    }

    Ok(FlakeMetadata {
        resolved_path: info.path,
        original_ref: info.original_ref,
        description,
        rev: info.rev,
        nar_hash: info.nar_hash,
        inputs,
    })
}

/// Recursive node in the `nix flake archive --json` output tree.
#[derive(Clone, Debug, serde::Serialize)]
pub struct FlakeArchiveNode {
    pub path: String,
    pub inputs: BTreeMap<String, FlakeArchiveNode>,
}

/// Resolved flake root + transitive locked inputs ready for `jix flake archive [--to <URI>]`.
#[derive(Clone, Debug)]
pub struct FlakeArchiveTree {
    pub root: FlakeArchiveNode,
    /// Deduplicated list of store paths (root + all transitive inputs) to push/archive.
    pub store_paths: Vec<String>,
}

/// When archiving a local Git flake (not an explicit `path:` ref), restrict the archived tree to
/// Git-tracked files (plus their ancestor directories) — matching upstream `nix flake archive`
/// and avoiding copying `.git/`, `target/`, `.direnv/`, or untracked build artifacts.
fn collect_git_tracked_allowed_set(dir: &Path) -> Option<std::collections::BTreeSet<PathBuf>> {
    if !dir.join(".git").exists() {
        return None;
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["ls-files", "-z"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let mut allowed = std::collections::BTreeSet::new();
    allowed.insert(dir.to_path_buf());
    for entry in out.stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let Ok(rel) = std::str::from_utf8(entry) else {
            continue;
        };
        let full = dir.join(rel);
        if std::fs::symlink_metadata(&full).is_err() {
            continue;
        }
        let mut cur = full.as_path();
        while cur != dir {
            if !allowed.insert(cur.to_path_buf()) {
                break;
            }
            match cur.parent() {
                Some(p) => cur = p,
                None => break,
            }
        }
    }
    Some(allowed)
}

fn ensure_dir_in_local_store(
    vm: &mut Vm,
    dir: &Path,
    use_git_filter: bool,
    store_override: Option<&str>,
) -> Result<String, String> {
    let dir_str = dir.to_string_lossy();
    if dir_str.starts_with("/nix/store/") && dir.exists() {
        return Ok(dir_str.into_owned());
    }
    // Check if this is a virtual store path backed by `<cache_dir>/flake-sources/`
    if let Some(mount) = vm.virtual_store_mounts.get(dir_str.as_ref()) {
        let host_clone = mount.host_root.clone();
        if let Ok(mut daemon) =
            crate::daemon::NixDaemonClient::connect_configured(store_override, &vm.config)
        {
            if let Ok(expected) =
                crate::nar::compute_nar_store_path_filtered(&host_clone, Some("source"), None)
                && Path::new(&expected).exists()
                && daemon.is_valid_path(&expected).unwrap_or(false)
            {
                return Ok(expected);
            }
            if let Ok(added) = daemon.add_path_to_store("source", &host_clone, None, true) {
                return Ok(added);
            }
        }
        return Ok(host_clone.to_string_lossy().into_owned());
    }
    let allowed = if use_git_filter {
        collect_git_tracked_allowed_set(dir)
    } else {
        None
    };
    if let Ok(mut daemon) =
        crate::daemon::NixDaemonClient::connect_configured(store_override, &vm.config)
    {
        // Fast path: hash the tree in streaming pure Rust first and check `is_valid_path`
        // so already-registered `path:` roots skip buffering & streaming 100+ MB over the
        // `nix-daemon` Unix socket on every run.
        if let Ok(expected) =
            crate::nar::compute_nar_store_path_filtered(dir, Some("source"), allowed.as_ref())
            && Path::new(&expected).exists()
            && daemon.is_valid_path(&expected).unwrap_or(false)
        {
            return Ok(expected);
        }
        if let Ok(added) = daemon.add_path_to_store("source", dir, allowed.as_ref(), true) {
            return Ok(added);
        }
    }
    // Fallback when nix-daemon is unavailable: compute store path or use directory directly
    Ok(dir_str.into_owned())
}

struct ArchiveResolveState {
    visited: std::collections::HashSet<String>,
    resolved_cache: std::collections::HashMap<String, FlakeArchiveNode>,
    all_paths: Vec<String>,
    all_seen: std::collections::HashSet<String>,
}

fn resolve_archive_lock_node(
    vm: &mut Vm,
    lock: &FlakeLock,
    node_name: &str,
    store_override: Option<&str>,
    st: &mut ArchiveResolveState,
) -> Result<FlakeArchiveNode, String> {
    if let Some(existing) = st.resolved_cache.get(node_name) {
        return Ok(existing.clone());
    }
    let Some(node) = lock.nodes.get(node_name) else {
        return Err(format!("flake.lock is missing node '{node_name}'"));
    };
    let span = Span::default();
    let raw_path = if let Some(ref locked) = node.locked {
        if let Some(local) = locked.try_resolve_local_or_cached(vm) {
            local.path
        } else if let Ok(Some(src)) = locked.fetch_nixless(vm, span, 0) {
            src.path
        } else if let Some(url) = locked.to_flake_url() {
            resolve_flake_source(vm, &url, span, 0)
                .map_err(|e| format!("failed resolving flake input '{node_name}' ({url}): {e}"))?
                .path
        } else {
            return Err(format!(
                "cannot resolve locked flake input '{node_name}' (unsupported type '{}')",
                locked.kind
            ));
        }
    } else {
        return Err(format!("flake.lock node '{node_name}' has no locked entry"));
    };

    let store_path = ensure_dir_in_local_store(vm, &raw_path, false, store_override)?;
    if st.all_seen.insert(store_path.clone()) {
        st.all_paths.push(store_path.clone());
    }

    let mut inputs_map = BTreeMap::new();
    if st.visited.insert(node_name.to_owned()) {
        for (inp_name, inp_ref) in &node.inputs {
            if let Some(child_node_name) = resolve_lock_node_name(lock, inp_ref)
                && child_node_name != lock.root
            {
                let child =
                    resolve_archive_lock_node(vm, lock, child_node_name, store_override, st)?;
                inputs_map.insert(inp_name.clone(), child);
            }
        }
        st.visited.remove(node_name);
    }

    let archive_node = FlakeArchiveNode {
        path: store_path,
        inputs: inputs_map,
    };
    st.resolved_cache
        .insert(node_name.to_owned(), archive_node.clone());
    Ok(archive_node)
}

/// Resolve a flake's source tree and all transitive locked inputs into `/nix/store` paths
/// for `jix flake archive [--to <URI>]`.
pub fn resolve_flake_archive_tree(
    vm: &mut Vm,
    flake_ref: &str,
    store_override: Option<&str>,
) -> Result<FlakeArchiveTree, String> {
    let span = Span::default();
    let info = resolve_flake_source(vm, flake_ref, span, 0)
        .map_err(|e| format!("cannot resolve flake '{flake_ref}': {e}"))?;
    let use_git_filter = !flake_ref.trim().starts_with("path:");
    let root_store_path =
        ensure_dir_in_local_store(vm, &info.path, use_git_filter, store_override)?;

    let mut st = ArchiveResolveState {
        visited: std::collections::HashSet::new(),
        resolved_cache: std::collections::HashMap::new(),
        all_paths: vec![root_store_path.clone()],
        all_seen: std::collections::HashSet::from([root_store_path.clone()]),
    };

    let mut root_inputs = BTreeMap::new();
    let lock_path = info.path.join("flake.lock");
    if lock_path.exists() {
        let text = std::fs::read_to_string(&lock_path)
            .map_err(|e| format!("failed reading '{}': {e}", lock_path.display()))?;
        let lock: FlakeLock = serde_json::from_str(&text)
            .map_err(|e| format!("failed parsing '{}': {e}", lock_path.display()))?;
        if let Some(root_node) = lock.nodes.get(&lock.root) {
            for (inp_name, inp_ref) in &root_node.inputs {
                if let Some(child_node_name) = resolve_lock_node_name(&lock, inp_ref)
                    && child_node_name != lock.root
                {
                    let child = resolve_archive_lock_node(
                        vm,
                        &lock,
                        child_node_name,
                        store_override,
                        &mut st,
                    )?;
                    root_inputs.insert(inp_name.clone(), child);
                }
            }
        }
    }

    Ok(FlakeArchiveTree {
        root: FlakeArchiveNode {
            path: root_store_path,
            inputs: root_inputs,
        },
        store_paths: st.all_paths,
    })
}

fn eval_flake_dir_with_inputs(
    vm: &mut Vm,
    info: &FlakeSourceInfo,
    explicit_inputs: Option<Vec<(String, Value)>>,
    span: Span,
    source_id: SourceId,
) -> Result<Value, EvalError> {
    vm.pure_eval = true;
    if !vm.allowed_pure_roots.contains(&info.path) {
        vm.allowed_pure_roots.push(info.path.clone());
    }
    if explicit_inputs.is_none()
        && vm.flake_input_overrides.is_empty()
        && let Some(&cached) = vm.flake_cache.get(&info.path)
    {
        return Ok(cached);
    }

    let flake_nix = info.path.join("flake.nix");
    if !vm.vfs_path_exists(&flake_nix) {
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("'{}' does not contain a 'flake.nix'", info.path.display()),
            source_id,
            span,
        ));
    }

    let flake_expr = vm.import_file(&flake_nix, &[], span, source_id)?;
    let flake_aid = vm.expect_attrset(flake_expr, span, source_id)?;

    let outputs_sym = vm.interner.intern("outputs");
    let outputs_fn = vm.heap.attrset_get(flake_aid, outputs_sym).ok_or_else(|| {
        EvalError::runtime(
            RuntimeErrorKind::MissingAttribute,
            format!("flake '{}' is missing 'outputs'", info.path.display()),
            source_id,
            span,
        )
    })?;

    // Resolve inputs:
    // 1. Explicit locked inputs passed from parent lockfile
    // 2. Local `flake.lock` if present
    // 3. Unlocked `inputs` attrset in `flake.nix` (with `nixpkgs` defaulting to `NIX_PATH`'s `nixpkgs=`!)
    let resolved_inputs: Vec<(String, Value)> = if let Some(inps) = explicit_inputs {
        inps
    } else {
        let lock_path = info.path.join("flake.lock");
        if vm.vfs_path_exists(&lock_path) {
            let text = vm.vfs_read_to_string(&lock_path).map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("cannot read '{}': {e}", lock_path.display()),
                    source_id,
                    span,
                )
            })?;
            let lock: FlakeLock = serde_json::from_str(&text).map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::Other,
                    format!("invalid '{}': {e}", lock_path.display()),
                    source_id,
                    span,
                )
            })?;
            let state = FlakeLockState::new(lock);
            let mut root_specs: Vec<(String, Option<String>, Option<usize>)> = Vec::new();
            if let Some(root_node) = state.lock.nodes.get(&state.lock.root) {
                for (inp_name, inp_ref) in &root_node.inputs {
                    if let Some(override_ref) = vm.flake_input_overrides.get(inp_name).cloned() {
                        root_specs.push((inp_name.clone(), Some(override_ref), None));
                    } else if let Some(target_node) = resolve_lock_node_name(&state.lock, inp_ref)
                        && let Some(&target_idx) = state.node_indices.get(target_node)
                    {
                        root_specs.push((inp_name.clone(), None, Some(target_idx)));
                    }
                }
            }
            let lock_id = vm.flake_locks.len();
            vm.flake_locks.push(state);
            let mut list = Vec::with_capacity(root_specs.len());
            for (inp_name, override_ref, target_idx) in root_specs {
                if let Some(ov) = override_ref {
                    let val = eval_flake(vm, &ov, span, source_id)?;
                    list.push((inp_name, val));
                } else if let Some(idx) = target_idx {
                    let thunk_val = vm.make_lazy_flake_input_thunk(lock_id, idx);
                    list.push((inp_name, thunk_val));
                }
            }
            list
        } else {
            resolve_unlocked_inputs(vm, flake_aid, span, source_id)?
        }
    };

    // Build `inputs` attrset + `outputs` call argument `{ self = self_thunk; ...inputs }`
    let self_thunk = vm.heap.alloc_placeholder_thunk();
    let self_sym = vm.interner.intern("self");
    let mut call_entries = Vec::with_capacity(resolved_inputs.len() + 1);
    let mut inputs_entries = Vec::with_capacity(resolved_inputs.len());
    call_entries.push(AttrEntry {
        key: self_sym,
        value: Value::thunk(self_thunk),
    });
    for (name, val) in resolved_inputs {
        let sym = vm.interner.intern(&name);
        call_entries.push(AttrEntry {
            key: sym,
            value: val,
        });
        inputs_entries.push(AttrEntry {
            key: sym,
            value: val,
        });
    }
    let call_arg = Value::attrset(vm.heap.alloc_attrset(call_entries));
    let inputs_attrset = Value::attrset(vm.heap.alloc_attrset(inputs_entries));

    // Call `outputs { self; ...inputs }`!
    let outputs_val = vm.call_value(outputs_fn, call_arg, span, source_id)?;
    let outputs_aid = vm.expect_attrset(outputs_val, span, source_id)?;

    // Build final `self` attrset: `base_self // outputs_result` + `outputs`, `inputs`, `sourceInfo`, `_type = "flake"`.
    let source_info_val = build_source_info_attrset(vm, info);
    let source_info_aid = source_info_val.as_attrset().unwrap();

    let mut meta_entries = vec![
        AttrEntry {
            key: vm.interner.intern("_type"),
            value: Value::string_plain(vm.interner.intern("flake")),
        },
        AttrEntry {
            key: vm.interner.intern("inputs"),
            value: inputs_attrset,
        },
        AttrEntry {
            key: outputs_sym,
            value: outputs_val,
        },
        AttrEntry {
            key: vm.interner.intern("sourceInfo"),
            value: source_info_val,
        },
    ];
    // Include top-level `outPath`, `lastModified`, `lastModifiedDate`, `rev`, `shortRev`, `narHash`
    for i in 0..vm.heap.attrset_len(source_info_aid) {
        meta_entries.push(AttrEntry {
            key: vm.heap.attrset_keys(source_info_aid)[i],
            value: vm.heap.attrset_values(source_info_aid)[i],
        });
    }
    let meta_aid = vm.heap.alloc_attrset(meta_entries);
    let merged_aid = vm.heap.attrset_update(meta_aid, outputs_aid);
    let final_self = Value::attrset(merged_aid);
    vm.heap.finish_thunk(self_thunk, final_self);

    if vm.flake_input_overrides.is_empty() {
        vm.flake_cache.insert(info.path.clone(), final_self);
    }
    Ok(final_self)
}

fn resolve_unlocked_inputs(
    vm: &mut Vm,
    flake_aid: jix_value::AttrSetId,
    span: Span,
    source_id: SourceId,
) -> Result<Vec<(String, Value)>, EvalError> {
    let inputs_sym = vm.interner.intern("inputs");
    let Some(inputs_val) = vm.heap.attrset_get(flake_aid, inputs_sym) else {
        return Ok(Vec::new());
    };
    let inputs_aid = vm.expect_attrset(inputs_val, span, source_id)?;
    let url_sym = vm.interner.intern("url");
    let flake_sym = vm.interner.intern("flake");
    let len = vm.heap.attrset_len(inputs_aid);

    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let key_sym = vm.heap.attrset_keys(inputs_aid)[i];
        let val = vm.heap.attrset_values(inputs_aid)[i];
        let inp_name = vm.interner.resolve(key_sym).to_owned();
        let spec_aid = vm.expect_attrset(val, span, source_id)?;

        let is_flake = if let Some(fv) = vm.heap.attrset_get(spec_aid, flake_sym) {
            vm.expect_bool(fv, span, source_id)?
        } else {
            true
        };

        let url = if let Some(uv) = vm.heap.attrset_get(spec_aid, url_sym) {
            let (sid, _) = vm.expect_string(uv, span, source_id)?;
            let raw_url = vm.interner.resolve(sid).to_owned();
            // For unlocked `nixpkgs` inputs when `NIX_PATH` specifies `nixpkgs=`, use it directly!
            if inp_name == "nixpkgs"
                && raw_url.starts_with("github:NixOS/nixpkgs")
                && vm.default_nixpkgs_path().is_some()
            {
                "nixpkgs".to_owned()
            } else {
                raw_url
            }
        } else {
            inp_name.clone()
        };

        let src = resolve_flake_source(vm, &url, span, source_id)?;
        let inp_val = if is_flake {
            eval_flake_dir_with_inputs(vm, &src, None, span, source_id)?
        } else {
            build_source_info_attrset(vm, &src)
        };
        out.push((inp_name, inp_val));
    }
    Ok(out)
}

fn select_attr_segments(
    vm: &mut Vm,
    root: Value,
    segments: &[String],
) -> Result<Option<Value>, EvalError> {
    let mut cur = vm.force(root)?;
    for seg in segments {
        let Some(aid) = cur.as_attrset() else {
            return Ok(None);
        };
        let sym = vm.interner.intern(seg);
        let Some(next) = vm.heap.attrset_get(aid, sym) else {
            return Ok(None);
        };
        cur = vm.force(next)?;
    }
    Ok(Some(cur))
}

/// Format attribute path segments as a canonical Nix dotted attribute path,
/// quoting any segment that isn't a bare Nix identifier.
fn format_attr_path_segments(segments: &[String]) -> String {
    segments
        .iter()
        .map(|seg| {
            let valid_ident = !seg.is_empty()
                && seg
                    .as_bytes()
                    .first()
                    .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                && seg
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\'' | b'-'));
            if valid_ident {
                seg.clone()
            } else {
                let escaped = seg.replace('\\', "\\\\").replace('"', "\\\"");
                format!("\"{escaped}\"")
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Normalize a user-supplied flake ref into upstream Nix's canonical `originalUrl` format
/// for `manifest.json` (e.g. `nixpkgs` -> `flake:nixpkgs`, `.` -> `git+file:///...` or `path:/...`).
fn normalize_original_flake_url(raw_ref: &str, info: &FlakeSourceInfo) -> String {
    let trimmed = raw_ref.trim();
    if trimmed == "."
        || trimmed == ".."
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with('/')
    {
        if info.rev.is_some() || info.dirty_rev.is_some() {
            return format!("git+file://{}", info.path.display());
        }
        return format!("path:{}", info.path.display());
    }
    if !trimmed.contains(':') {
        return format!("flake:{trimmed}");
    }
    trimmed.to_owned()
}

/// Evaluate a flake installable (`nixpkgs#hello`, `.#default`, `flake:j#gh`) and return both the
/// evaluated value and full Nix-compatible provenance metadata (`originalUrl`, locked `url`, and
/// resolved `attrPath` such as `packages.x86_64-linux.hello` or `legacyPackages.x86_64-linux.gh`).
pub fn eval_installable_resolved(
    vm: &mut Vm,
    inst: &Installable,
    prefer_packages: bool,
) -> Result<ResolvedInstallable, EvalError> {
    let span = Span::default();
    let info = resolve_flake_source(vm, &inst.flake_ref, span, 0)?;
    let flake_val = eval_flake_dir_with_inputs(vm, &info, None, span, 0)?;
    let system = detect_current_system();

    let original_url = normalize_original_flake_url(&inst.flake_ref, &info);
    let locked_url = info
        .locked_url
        .clone()
        .unwrap_or_else(|| format!("path:{}", info.path.display()));

    let Some(ref raw_attr) = inst.attr_path else {
        if prefer_packages {
            let def_path = vec!["packages".to_owned(), system.clone(), "default".to_owned()];
            if let Some(v) = select_attr_segments(vm, flake_val, &def_path)? {
                return Ok(ResolvedInstallable {
                    value: v,
                    source_info: info,
                    resolved_attr_path: format_attr_path_segments(&def_path),
                    original_url,
                    locked_url,
                });
            }
            let legacy_def = vec!["defaultPackage".to_owned(), system];
            if let Some(v) = select_attr_segments(vm, flake_val, &legacy_def)? {
                return Ok(ResolvedInstallable {
                    value: v,
                    source_info: info,
                    resolved_attr_path: format_attr_path_segments(&legacy_def),
                    original_url,
                    locked_url,
                });
            }
        }
        return Ok(ResolvedInstallable {
            value: flake_val,
            source_info: info,
            resolved_attr_path: String::new(),
            original_url,
            locked_url,
        });
    };

    let segs = split_attr_path(raw_attr);
    let mut candidates: Vec<Vec<String>> = Vec::with_capacity(3);
    if prefer_packages {
        let mut p1 = vec!["packages".to_owned(), system.clone()];
        p1.extend(segs.iter().cloned());
        candidates.push(p1);
        let mut p2 = vec!["legacyPackages".to_owned(), system];
        p2.extend(segs.iter().cloned());
        candidates.push(p2);
        candidates.push(segs.clone());
    } else {
        candidates.push(segs.clone());
        let mut p1 = vec!["packages".to_owned(), system.clone()];
        p1.extend(segs.iter().cloned());
        candidates.push(p1);
        let mut p2 = vec!["legacyPackages".to_owned(), system];
        p2.extend(segs.iter().cloned());
        candidates.push(p2);
    }

    for cand in &candidates {
        if let Some(v) = select_attr_segments(vm, flake_val, cand)? {
            return Ok(ResolvedInstallable {
                value: v,
                source_info: info,
                resolved_attr_path: format_attr_path_segments(cand),
                original_url,
                locked_url,
            });
        }
    }

    Err(EvalError::runtime(
        RuntimeErrorKind::MissingAttribute,
        format!(
            "flake '{}' does not provide attribute '{}'",
            inst.flake_ref, raw_attr
        ),
        0,
        span,
    ))
}

/// Evaluate a flake installable (`nixpkgs#hello.outPath`, `.#devShells...`) using standard
/// `nix eval` resolution order:
/// 1. Direct attribute path on flake outputs (e.g. `nixpkgs#lib.version`).
/// 2. `packages.<system>.<attr>`
/// 3. `legacyPackages.<system>.<attr>`
pub fn eval_installable(
    vm: &mut Vm,
    inst: &Installable,
    prefer_packages: bool,
) -> Result<Value, EvalError> {
    eval_installable_resolved(vm, inst, prefer_packages).map(|r| r.value)
}

/// Structured output produced by [`format_flake_show_opts`].
#[derive(Clone, Debug)]
pub struct FlakeShowResult {
    /// Human-readable Nix-style Unicode tree (`path:...`, `├──`, `└──`).
    pub tree: String,
    /// Structured JSON mirroring upstream `nix flake show --json`.
    pub json: serde_json::Value,
}

fn try_eval_string_attr(vm: &mut Vm, aid: jix_value::AttrSetId, name: &str) -> Option<String> {
    let sym = vm.interner.intern(name);
    let raw = vm.heap.attrset_get(aid, sym)?;
    let v = vm.force(raw).ok()?;
    let (sid, _) = vm.heap.get_string(v, &vm.interner)?;
    Some(vm.interner.resolve(sid).to_owned())
}

fn describe_flake_leaf(vm: &mut Vm, category: &str, val: Value) -> (String, serde_json::Value) {
    match vm.force(val) {
        Err(e) => (
            format!("<error: {e}>"),
            serde_json::json!({ "type": "unknown", "error": e.to_string() }),
        ),
        Ok(v) => match category {
            "packages" | "legacyPackages" | "checks" | "devShells" | "formatter" => {
                if let Some(aid) = v.as_attrset() {
                    let is_drv =
                        try_eval_string_attr(vm, aid, "type").as_deref() == Some("derivation");
                    let name = try_eval_string_attr(vm, aid, "name");
                    let desc = if is_drv {
                        let kind = match category {
                            "devShells" => "development environment",
                            "checks" => "derivation",
                            _ => "package",
                        };
                        let json_type = match category {
                            "devShells" => "derivation",
                            "checks" => "derivation",
                            _ => "derivation",
                        };
                        let label = match name.as_deref() {
                            Some(n) => format!("{kind} '{n}'"),
                            None => kind.to_owned(),
                        };
                        let mut obj = serde_json::Map::new();
                        obj.insert("type".to_owned(), serde_json::json!(json_type));
                        if let Some(n) = name {
                            obj.insert("name".to_owned(), serde_json::json!(n));
                        }
                        return (label, serde_json::Value::Object(obj));
                    } else {
                        let len = vm.heap.attrset_len(aid);
                        (
                            format!("attribute set ({len} attrs)"),
                            serde_json::json!({ "type": "unknown" }),
                        )
                    };
                    return desc;
                }
                (
                    v.type_name().to_owned(),
                    serde_json::json!({ "type": "unknown" }),
                )
            }
            "apps" => {
                if let Some(aid) = v.as_attrset()
                    && try_eval_string_attr(vm, aid, "type").as_deref() == Some("app")
                {
                    let desc = try_eval_string_attr(vm, aid, "description");
                    let label = match desc.as_deref() {
                        Some(d) => format!("app: {d}"),
                        None => "app".to_owned(),
                    };
                    let mut obj = serde_json::Map::new();
                    obj.insert("type".to_owned(), serde_json::json!("app"));
                    if let Some(d) = desc {
                        obj.insert("description".to_owned(), serde_json::json!(d));
                    }
                    return (label, serde_json::Value::Object(obj));
                }
                ("app".to_owned(), serde_json::json!({ "type": "app" }))
            }
            "nixosConfigurations" => (
                "NixOS configuration".to_owned(),
                serde_json::json!({ "type": "nixos-configuration" }),
            ),
            "darwinConfigurations" => (
                "Darwin configuration".to_owned(),
                serde_json::json!({ "type": "darwin-configuration" }),
            ),
            "homeConfigurations" => (
                "Home Manager configuration".to_owned(),
                serde_json::json!({ "type": "home-configuration" }),
            ),
            "nixosModules" => (
                "NixOS module".to_owned(),
                serde_json::json!({ "type": "nixos-module" }),
            ),
            "darwinModules" => (
                "Darwin module".to_owned(),
                serde_json::json!({ "type": "darwin-module" }),
            ),
            "homeModules" => (
                "Home Manager module".to_owned(),
                serde_json::json!({ "type": "home-module" }),
            ),
            "overlays" => (
                "Nixpkgs overlay".to_owned(),
                serde_json::json!({ "type": "nixpkgs-overlay" }),
            ),
            "templates" => {
                let desc = v
                    .as_attrset()
                    .and_then(|aid| try_eval_string_attr(vm, aid, "description"));
                let label = match desc.as_deref() {
                    Some(d) => format!("template: {d}"),
                    None => "template".to_owned(),
                };
                let mut obj = serde_json::Map::new();
                obj.insert("type".to_owned(), serde_json::json!("template"));
                if let Some(d) = desc {
                    obj.insert("description".to_owned(), serde_json::json!(d));
                }
                (label, serde_json::Value::Object(obj))
            }
            _ => match v.tag() {
                ValueTag::AttrSet => {
                    let sub = v.as_attrset().unwrap();
                    (
                        format!("attribute set ({} attrs)", vm.heap.attrset_len(sub)),
                        serde_json::json!({ "type": "unknown" }),
                    )
                }
                ValueTag::Closure | ValueTag::Builtin => (
                    "function".to_owned(),
                    serde_json::json!({ "type": "unknown" }),
                ),
                ValueTag::List => {
                    let lid = v.as_list().unwrap();
                    (
                        format!("list ({} items)", vm.heap.list(lid).len()),
                        serde_json::json!({ "type": "unknown" }),
                    )
                }
                _ => (
                    v.type_name().to_owned(),
                    serde_json::json!({ "type": "unknown" }),
                ),
            },
        },
    }
}

/// Produce a detailed Nix-compatible tree + structured JSON of a flake's outputs (`jix flake show`).
pub fn format_flake_show_opts(
    vm: &mut Vm,
    flake_ref: &str,
    all_systems: bool,
    legacy: bool,
) -> Result<FlakeShowResult, EvalError> {
    let span = Span::default();
    let info = resolve_flake_source(vm, flake_ref, span, 0)?;
    let flake_val = eval_flake_dir_with_inputs(vm, &info, None, span, 0)?;
    let aid = vm.expect_attrset(flake_val, span, 0)?;
    let outputs_sym = vm.interner.intern("outputs");
    let out_val = vm.heap.attrset_get(aid, outputs_sym).unwrap_or(flake_val);
    let out_aid = vm.expect_attrset(out_val, span, 0)?;

    let current_sys = detect_current_system();

    let mut keys: Vec<jix_arena::StringId> = vm.heap.attrset_keys(out_aid).to_vec();
    keys.sort_unstable_by(|&a, &b| vm.interner.resolve(a).cmp(vm.interner.resolve(b)));

    let mut lines = vec![format!("path:{}", info.path.display())];
    let mut root_json = serde_json::Map::new();

    for (idx, key) in keys.iter().enumerate() {
        let kname = vm.interner.resolve(*key).to_owned();
        let is_last_top = idx + 1 == keys.len();
        let branch = if is_last_top {
            "└──"
        } else {
            "├──"
        };
        let child_prefix = if is_last_top { "    " } else { "│   " };
        let val = vm.heap.attrset_get(out_aid, *key).unwrap();

        match kname.as_str() {
            "legacyPackages" if !legacy => {
                lines.push(format!(
                    "{branch} {kname}: omitted (use '--legacy' to show)"
                ));
                root_json.insert(kname, serde_json::json!({}));
            }
            "packages" | "devShells" | "checks" | "apps" | "legacyPackages" => {
                let forced = match vm.force(val) {
                    Ok(v) => v,
                    Err(e) => {
                        lines.push(format!("{branch} {kname}: <error: {e}>"));
                        root_json.insert(kname, serde_json::json!({ "error": e.to_string() }));
                        continue;
                    }
                };
                let Some(sys_aid) = forced.as_attrset() else {
                    lines.push(format!("{branch} {kname}: {}", forced.type_name()));
                    root_json.insert(kname, serde_json::json!({ "type": "unknown" }));
                    continue;
                };
                let mut sys_keys: Vec<jix_arena::StringId> = vm.heap.attrset_keys(sys_aid).to_vec();
                sys_keys
                    .sort_unstable_by(|&a, &b| vm.interner.resolve(a).cmp(vm.interner.resolve(b)));
                lines.push(format!("{branch} {kname}"));
                let mut sys_map = serde_json::Map::new();
                for (s_idx, skey) in sys_keys.iter().enumerate() {
                    let sname = vm.interner.resolve(*skey).to_owned();
                    let is_last_sys = s_idx + 1 == sys_keys.len();
                    let s_branch = if is_last_sys {
                        "└──"
                    } else {
                        "├──"
                    };
                    let s_prefix = if is_last_sys { "    " } else { "│   " };
                    if !all_systems && sname != current_sys {
                        lines.push(format!(
                            "{child_prefix}{s_branch} {sname}: omitted (use '--all-systems' to show)"
                        ));
                        sys_map.insert(sname, serde_json::json!({}));
                        continue;
                    }
                    let sval = vm.heap.attrset_get(sys_aid, *skey).unwrap();
                    let s_forced = match vm.force(sval) {
                        Ok(v) => v,
                        Err(e) => {
                            lines.push(format!("{child_prefix}{s_branch} {sname}: <error: {e}>"));
                            sys_map.insert(sname, serde_json::json!({ "error": e.to_string() }));
                            continue;
                        }
                    };
                    let Some(pkg_aid) = s_forced.as_attrset() else {
                        lines.push(format!(
                            "{child_prefix}{s_branch} {sname}: {}",
                            s_forced.type_name()
                        ));
                        sys_map.insert(sname, serde_json::json!({ "type": "unknown" }));
                        continue;
                    };
                    let mut pkg_keys: Vec<jix_arena::StringId> =
                        vm.heap.attrset_keys(pkg_aid).to_vec();
                    pkg_keys.sort_unstable_by(|&a, &b| {
                        vm.interner.resolve(a).cmp(vm.interner.resolve(b))
                    });
                    lines.push(format!("{child_prefix}{s_branch} {sname}"));
                    let mut pkg_map = serde_json::Map::new();
                    for (p_idx, pkey) in pkg_keys.iter().enumerate() {
                        let pname = vm.interner.resolve(*pkey).to_owned();
                        let p_branch = if p_idx + 1 == pkg_keys.len() {
                            "└──"
                        } else {
                            "├──"
                        };
                        let pval = vm.heap.attrset_get(pkg_aid, *pkey).unwrap();
                        let (desc, jval) = describe_flake_leaf(vm, &kname, pval);
                        lines.push(format!(
                            "{child_prefix}{s_prefix}{p_branch} {pname}: {desc}"
                        ));
                        pkg_map.insert(pname, jval);
                    }
                    sys_map.insert(sname, serde_json::Value::Object(pkg_map));
                }
                root_json.insert(kname, serde_json::Value::Object(sys_map));
            }
            "formatter" => {
                let forced = match vm.force(val) {
                    Ok(v) => v,
                    Err(e) => {
                        lines.push(format!("{branch} {kname}: <error: {e}>"));
                        root_json.insert(kname, serde_json::json!({ "error": e.to_string() }));
                        continue;
                    }
                };
                let Some(sys_aid) = forced.as_attrset() else {
                    lines.push(format!("{branch} {kname}: {}", forced.type_name()));
                    root_json.insert(kname, serde_json::json!({ "type": "unknown" }));
                    continue;
                };
                let mut sys_keys: Vec<jix_arena::StringId> = vm.heap.attrset_keys(sys_aid).to_vec();
                sys_keys
                    .sort_unstable_by(|&a, &b| vm.interner.resolve(a).cmp(vm.interner.resolve(b)));
                lines.push(format!("{branch} {kname}"));
                let mut sys_map = serde_json::Map::new();
                for (s_idx, skey) in sys_keys.iter().enumerate() {
                    let sname = vm.interner.resolve(*skey).to_owned();
                    let s_branch = if s_idx + 1 == sys_keys.len() {
                        "└──"
                    } else {
                        "├──"
                    };
                    if !all_systems && sname != current_sys {
                        lines.push(format!(
                            "{child_prefix}{s_branch} {sname}: omitted (use '--all-systems' to show)"
                        ));
                        sys_map.insert(sname, serde_json::json!({}));
                        continue;
                    }
                    let sval = vm.heap.attrset_get(sys_aid, *skey).unwrap();
                    let (desc, jval) = describe_flake_leaf(vm, "formatter", sval);
                    lines.push(format!("{child_prefix}{s_branch} {sname}: {desc}"));
                    sys_map.insert(sname, jval);
                }
                root_json.insert(kname, serde_json::Value::Object(sys_map));
            }
            "nixosConfigurations"
            | "darwinConfigurations"
            | "homeConfigurations"
            | "nixosModules"
            | "darwinModules"
            | "homeModules"
            | "overlays"
            | "templates" => {
                let forced = match vm.force(val) {
                    Ok(v) => v,
                    Err(e) => {
                        lines.push(format!("{branch} {kname}: <error: {e}>"));
                        root_json.insert(kname, serde_json::json!({ "error": e.to_string() }));
                        continue;
                    }
                };
                let Some(sub_aid) = forced.as_attrset() else {
                    lines.push(format!("{branch} {kname}: {}", forced.type_name()));
                    root_json.insert(kname, serde_json::json!({ "type": "unknown" }));
                    continue;
                };
                let mut sub_keys: Vec<jix_arena::StringId> = vm.heap.attrset_keys(sub_aid).to_vec();
                sub_keys
                    .sort_unstable_by(|&a, &b| vm.interner.resolve(a).cmp(vm.interner.resolve(b)));
                lines.push(format!("{branch} {kname}"));
                let mut sub_map = serde_json::Map::new();
                for (c_idx, ckey) in sub_keys.iter().enumerate() {
                    let cname = vm.interner.resolve(*ckey).to_owned();
                    let c_branch = if c_idx + 1 == sub_keys.len() {
                        "└──"
                    } else {
                        "├──"
                    };
                    let cval = vm.heap.attrset_get(sub_aid, *ckey).unwrap();
                    let (desc, jval) = describe_flake_leaf(vm, &kname, cval);
                    lines.push(format!("{child_prefix}{c_branch} {cname}: {desc}"));
                    sub_map.insert(cname, jval);
                }
                root_json.insert(kname, serde_json::Value::Object(sub_map));
            }
            _ => {
                let (desc, jval) = describe_flake_leaf(vm, &kname, val);
                lines.push(format!("{branch} {kname}: {desc}"));
                root_json.insert(kname, jval);
            }
        }
    }

    Ok(FlakeShowResult {
        tree: lines.join("\n"),
        json: serde_json::Value::Object(root_json),
    })
}

/// Produce a concise summary of a flake's outputs (`jix flake show`).
pub fn format_flake_show(vm: &mut Vm, flake_ref: &str) -> Result<String, EvalError> {
    format_flake_show_opts(vm, flake_ref, false, false).map(|r| r.tree)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn build_sample_tar_bytes() -> Vec<u8> {
        let mut tar_bytes = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut tar_bytes);

            let mut dir_hdr = tar::Header::new_gnu();
            dir_hdr.set_entry_type(tar::EntryType::Directory);
            dir_hdr.set_mode(0o555); // read-only dir mode must still allow child extraction!
            dir_hdr.set_size(0);
            dir_hdr.set_cksum();
            builder
                .append_data(&mut dir_hdr, "repo-abc123", &[][..])
                .unwrap();

            let mut flake_hdr = tar::Header::new_gnu();
            let flake_src = b"{ outputs = { self }: { ok = true; }; }\n";
            flake_hdr.set_entry_type(tar::EntryType::Regular);
            flake_hdr.set_mode(0o644);
            flake_hdr.set_size(flake_src.len() as u64);
            flake_hdr.set_cksum();
            builder
                .append_data(&mut flake_hdr, "repo-abc123/flake.nix", &flake_src[..])
                .unwrap();

            let mut bin_hdr = tar::Header::new_gnu();
            let bin_src = b"#!/bin/sh\necho hi\n";
            bin_hdr.set_entry_type(tar::EntryType::Regular);
            bin_hdr.set_mode(0o755);
            bin_hdr.set_size(bin_src.len() as u64);
            bin_hdr.set_cksum();
            builder
                .append_data(&mut bin_hdr, "repo-abc123/run.sh", &bin_src[..])
                .unwrap();

            let mut sym_hdr = tar::Header::new_gnu();
            sym_hdr.set_entry_type(tar::EntryType::Symlink);
            sym_hdr.set_mode(0o777);
            sym_hdr.set_size(0);
            builder
                .append_link(&mut sym_hdr, "repo-abc123/link.nix", "flake.nix")
                .unwrap();

            builder.finish().unwrap();
        }
        tar_bytes
    }

    /// Encode bytes into a valid RFC 8878 Zstandard frame using raw blocks (`Block_Type = 0`).
    fn wrap_zstd_raw_frame(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + 32);
        out.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]); // Zstd magic
        out.push(0xA0); // Single_Segment_Flag = 1, FCS_Field_Size = 2 (4-byte LE size)
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        let mut offset = 0usize;
        while offset < data.len() {
            let chunk_len = (data.len() - offset).min(128 * 1024);
            let is_last = offset + chunk_len == data.len();
            let hdr: u32 = ((chunk_len as u32) << 3) | u32::from(is_last);
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            out.extend_from_slice(&data[offset..offset + chunk_len]);
            offset += chunk_len;
        }
        out
    }

    #[test]
    fn extract_archive_to_dir_unpacks_tar_gz_and_tar_zst_in_pure_rust() {
        let tar_bytes = build_sample_tar_bytes();
        let base = std::env::temp_dir().join(format!("jix-pure-unpack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        // 1. `.tar.gz`
        let gz_path = base.join("sample.tar.gz");
        {
            let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            enc.write_all(&tar_bytes).unwrap();
            let gz_bytes = enc.finish().unwrap();
            std::fs::write(&gz_path, gz_bytes).unwrap();
        }
        let gz_out = base.join("out-gz");
        std::fs::create_dir_all(&gz_out).unwrap();
        extract_archive_to_dir("https://example.invalid/sample.tar.gz", &gz_path, &gz_out).unwrap();
        let gz_root = find_unpacked_root(&gz_out).unwrap();
        assert_eq!(
            std::fs::read_to_string(gz_root.join("flake.nix")).unwrap(),
            "{ outputs = { self }: { ok = true; }; }\n"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(gz_root.join("run.sh"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0, "executable bit must be preserved");
        }
        assert_eq!(
            std::fs::read_link(gz_root.join("link.nix")).unwrap(),
            PathBuf::from("flake.nix")
        );

        // 2. `.tar.zst`
        let zst_path = base.join("sample.tar.zst");
        std::fs::write(&zst_path, wrap_zstd_raw_frame(&tar_bytes)).unwrap();
        let zst_out = base.join("out-zst");
        std::fs::create_dir_all(&zst_out).unwrap();
        extract_archive_to_dir(
            "https://example.invalid/nixexprs.tar.zst",
            &zst_path,
            &zst_out,
        )
        .unwrap();
        let zst_root = find_unpacked_root(&zst_out).unwrap();
        assert_eq!(
            crate::nar::nar_sha256_hex_filtered(&gz_root, None).unwrap(),
            crate::nar::nar_sha256_hex_filtered(&zst_root, None).unwrap(),
            "NAR hash must be identical between .tar.gz and .tar.zst pure-Rust unpacks"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn is_immutable_prefetch_url_only_accepts_pinned_revs_or_hashes() {
        let sha = "0123456789abcdef0123456789abcdef01234567";
        assert!(is_immutable_prefetch_url(&format!(
            "git+https://github.com/MinishLab/semble?rev={sha}"
        )));
        assert!(is_immutable_prefetch_url(&format!(
            "github:NixOS/nixpkgs/{sha}"
        )));
        assert!(is_immutable_prefetch_url(
            "https://example.com/src.tar.gz?narHash=sha256-vDHt8+8+SWxE2IIL/ZWqsbqk1v6wcEED9KhHfwxzmR8="
        ));
        assert!(!is_immutable_prefetch_url(
            "git+https://github.com/MinishLab/semble"
        ));
        assert!(!is_immutable_prefetch_url(
            "github:NixOS/nixpkgs/nixos-unstable"
        ));
        assert!(!is_immutable_prefetch_url(
            "git+https://example.com/repo?rev=main"
        ));
    }

    #[test]
    fn registry_lookup_preserves_sub_ref_and_query_and_skips_path_on_ref_override() {
        // `path:` entry cannot carry a `/<sub_ref>` override -> returns None so global fallback handles it.
        let path_entry = RegistryTo {
            kind: Some("path".to_owned()),
            path: Some("/nix/store/aaaa-source".to_owned()),
            owner: None,
            repo: None,
            host: None,
            dir: None,
            git_ref: None,
            rev: None,
            url: None,
        };
        assert_eq!(
            format_registry_target(&path_entry, "nixpkgs", None, None).as_deref(),
            Some("path:/nix/store/aaaa-source")
        );
        assert_eq!(
            format_registry_target(&path_entry, "nixpkgs", Some("nixos-25.05"), None),
            None
        );

        // `github:` entry preserves `/<sub_ref>` and `?dir=...` query params.
        let gh_entry = RegistryTo {
            kind: Some("github".to_owned()),
            path: None,
            owner: Some("NixOS".to_owned()),
            repo: Some("nixpkgs".to_owned()),
            host: None,
            dir: None,
            git_ref: None,
            rev: None,
            url: None,
        };
        assert_eq!(
            format_registry_target(&gh_entry, "nixpkgs", Some("nixos-25.05"), Some("dir=sub"))
                .as_deref(),
            Some("github:NixOS/nixpkgs/nixos-25.05?dir=sub")
        );

        // End-to-end `lookup_registry_target` resolves `nixpkgs/nixos-25.05` cleanly even when
        // `/etc/nix/registry.json` maps `nixpkgs` to a local `path:/nix/store/...`.
        let resolved = lookup_registry_target("nixpkgs", Some("nixos-25.05"), None).unwrap();
        assert!(
            resolved.contains("nixos-25.05"),
            "expected sub_ref preserved in '{resolved}'"
        );
        assert!(
            !resolved.starts_with("path:"),
            "must not drop sub_ref onto a path: target: '{resolved}'"
        );
    }

    #[test]
    fn local_git_flake_metadata_distinguishes_clean_dirty_and_explicit_path() {
        let dir = std::env::temp_dir().join(format!(
            "jix-git-meta-test-{}-{}",
            std::process::id(),
            NIXLESS_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let run_git = |args: &[&str]| {
            let st = Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(args)
                .env("GIT_AUTHOR_NAME", "jix-test")
                .env("GIT_AUTHOR_EMAIL", "jix@example.invalid")
                .env("GIT_COMMITTER_NAME", "jix-test")
                .env("GIT_COMMITTER_EMAIL", "jix@example.invalid")
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };

        run_git(&["init", "-q"]);
        std::fs::write(
            dir.join("flake.nix"),
            "{ outputs = { self }: { rev = self.rev or null; dirtyRev = self.dirtyRev or null; dirtyShortRev = self.dirtyShortRev or null; lm = self.lastModified; }; }\n",
        )
        .unwrap();
        run_git(&["add", "flake.nix"]);
        run_git(&["commit", "-q", "-m", "initial"]);

        // 1. Clean Git repo -> `rev` populated, `dirty_rev` None, `last_modified` > 0.
        let (rev_clean, dirty_clean, ts_clean) = probe_local_git_metadata(&dir).unwrap();
        let sha = rev_clean.expect("clean git repo must expose rev");
        assert_eq!(sha.len(), 40);
        assert!(dirty_clean.is_none());
        assert!(ts_clean > 1_500_000_000);

        // 2. Dirty tracked file -> `rev` None, `dirty_rev` == "<sha>-dirty".
        std::fs::write(
            dir.join("flake.nix"),
            "{ outputs = { self }: { rev = self.rev or null; dirtyRev = self.dirtyRev or null; dirtyShortRev = self.dirtyShortRev or null; lm = self.lastModified; }; } # edited\n",
        )
        .unwrap();
        let (rev_dirty, dirty_rev, ts_dirty) = probe_local_git_metadata(&dir).unwrap();
        assert!(rev_dirty.is_none(), "dirty git repo must omit `rev`");
        assert_eq!(dirty_rev.as_deref(), Some(format!("{sha}-dirty").as_str()));
        assert_eq!(ts_dirty, ts_clean);

        // 3. Explicit `path:` ref omits both `rev` and `dirty_rev`, while still setting `last_modified > 0`.
        let mut vm = Vm::new();
        let src_id = vm.sources.add("<test>", None, String::new());
        let path_info = resolve_flake_source(
            &mut vm,
            &format!("path:{}", dir.display()),
            Span::new(0, 0),
            src_id,
        )
        .unwrap();
        assert!(path_info.rev.is_none());
        assert!(path_info.dirty_rev.is_none());
        assert!(path_info.last_modified > 1_500_000_000);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_flag_rejects_uncached_remote_flake_and_show_expands_tree() {
        let mut vm = Vm::new();
        vm.config.apply_option("offline", "true");
        vm.config.apply_option("refresh", "true");
        assert!(vm.config.offline);
        assert!(vm.config.refresh);
        assert!(vm.config.substituters.is_empty());

        let src_id = vm.sources.add("<test>", None, String::new());
        let err = resolve_flake_source(
            &mut vm,
            "https://example.invalid/definitely-uncached-flake-jix-test.tar.gz",
            Span::new(0, 0),
            src_id,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("--offline"),
            "expected --offline error, got: {err}"
        );

        // Create a tiny local flake and test `format_flake_show_opts`
        let dir = std::env::temp_dir().join(format!(
            "jix-flake-show-test-{}-{}",
            std::process::id(),
            NIXLESS_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sys = detect_current_system();
        let other_sys = if sys == "x86_64-linux" {
            "aarch64-darwin"
        } else {
            "x86_64-linux"
        };
        let flake_nix = format!(
            r#"{{
  outputs = {{ self }}: {{
    packages."{sys}".hello = derivation {{
      name = "hello-1.0";
      system = "{sys}";
      builder = "/bin/sh";
    }};
    packages."{other_sys}".hello = derivation {{
      name = "hello-1.0";
      system = "{other_sys}";
      builder = "/bin/sh";
    }};
    legacyPackages."{sys}".extra = derivation {{
      name = "extra-2.0";
      system = "{sys}";
      builder = "/bin/sh";
    }};
    overlays.default = final: prev: {{}};
    templates.starter = {{ path = ./.; description = "Starter template"; }};
  }};
}}"#
        );
        std::fs::write(dir.join("flake.nix"), flake_nix).unwrap();

        let mut show_vm = Vm::new();
        let res_default = format_flake_show_opts(
            &mut show_vm,
            &format!("path:{}", dir.display()),
            false,
            false,
        )
        .unwrap();
        assert!(
            res_default.tree.contains("hello: package 'hello-1.0'"),
            "tree:\n{}",
            res_default.tree
        );
        assert!(
            res_default.tree.contains(&format!(
                "{other_sys}: omitted (use '--all-systems' to show)"
            )),
            "tree:\n{}",
            res_default.tree
        );
        assert!(
            res_default
                .tree
                .contains("legacyPackages: omitted (use '--legacy' to show)"),
            "tree:\n{}",
            res_default.tree
        );
        assert!(
            res_default.tree.contains("default: Nixpkgs overlay"),
            "tree:\n{}",
            res_default.tree
        );
        assert!(
            res_default
                .tree
                .contains("starter: template: Starter template"),
            "tree:\n{}",
            res_default.tree
        );
        assert_eq!(
            res_default.json["packages"][&sys]["hello"]["name"],
            "hello-1.0"
        );
        assert_eq!(
            res_default.json["packages"][&sys]["hello"]["type"],
            "derivation"
        );

        let res_all =
            format_flake_show_opts(&mut show_vm, &format!("path:{}", dir.display()), true, true)
                .unwrap();
        assert!(
            res_all.tree.contains("extra: package 'extra-2.0'"),
            "legacy tree:\n{}",
            res_all.tree
        );
        assert_eq!(
            res_all.json["packages"][other_sys]["hello"]["name"],
            "hello-1.0"
        );
        assert_eq!(
            res_all.json["legacyPackages"][&sys]["extra"]["name"],
            "extra-2.0"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
