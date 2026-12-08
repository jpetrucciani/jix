//! Instant binary locator (`jix which <cmd>`) and comma runner (`jix , <cmd> [args...]`).
//!
//! - Builds & caches a fast local binary-to-store-path index from `/nix/store/*/bin/`
//!   (keyed by `/nix/store` directory mtime for `<10 ms` warm lookups).
//! - Optionally queries `~/.cache/nix-index/files` (via `nix-locate` or direct text index parsing)
//!   when installed.
//! - Falls back to cached `crate::search` nixpkgs package indices plus a built-in map of common
//!   CLI binaries whose command name differs from their nixpkgs attribute (e.g. `rg` -> `ripgrep`).
//! - `jix , <cmd> [args...]` (alias `jix comma`) runs `<cmd>` immediately from `/nix/store` if
//!   already present, or evaluates & builds `nixpkgs#<pkg>` via `nix-daemon` and executes it!

use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Instant, UNIX_EPOCH};

use jix_cache::EvalCache;
use jix_vm::{Installable, JixConfig, Vm, build_derivation_with_store, eval_installable};
use rayon::prelude::*;
use serde::Serialize;

use crate::closure_diff::{compare_versions, parse_store_path_name};
use crate::diagnostics;
use crate::search;

const BIN_INDEX_MAGIC: &str = "# jix-bin-index v1";
const DEFAULT_STORE_DIR: &str = "/nix/store";

/// Common commands whose binary name differs from their primary `nixpkgs` attribute name.
const KNOWN_BIN_PACKAGES: &[(&str, &str)] = &[
    ("7z", "p7zip"),
    ("ag", "silver-searcher"),
    ("awk", "gawk"),
    ("convert", "imagemagick"),
    ("dig", "dnsutils"),
    ("dot", "graphviz"),
    ("du", "coreutils"),
    ("ffprobe", "ffmpeg"),
    ("gpg", "gnupg"),
    ("gs", "ghostscript"),
    ("helm", "kubernetes-helm"),
    ("identify", "imagemagick"),
    ("ls", "coreutils"),
    ("magick", "imagemagick"),
    ("make", "gnumake"),
    ("nc", "netcat"),
    ("npm", "nodejs"),
    ("npx", "nodejs"),
    ("nslookup", "dnsutils"),
    ("nvim", "neovim"),
    ("pdflatex", "texliveSmall"),
    ("pip", "python3Packages.pip"),
    ("psql", "postgresql"),
    ("rg", "ripgrep"),
    ("scp", "openssh"),
    ("sed", "gnused"),
    ("sha256sum", "coreutils"),
    ("sqlite3", "sqlite"),
    ("ssh", "openssh"),
    ("tar", "gnutar"),
    ("tsc", "typescript"),
    ("vi", "vim"),
    ("yq", "yq-go"),
];

/// Where a `jix which` hit originated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum WhichSource {
    LocalStore,
    NixIndex,
    SearchIndex,
    KnownMapping,
}

impl WhichSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::LocalStore => "local /nix/store",
            Self::NixIndex => "nix-index",
            Self::SearchIndex => "nixpkgs index",
            Self::KnownMapping => "nixpkgs",
        }
    }
}

/// One package/binary candidate returned by `jix which <cmd>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WhichHit {
    pub command: String,
    pub package: String,
    pub version: String,
    pub description: String,
    pub source: WhichSource,
    pub in_store: bool,
    pub binary_path: Option<String>,
    pub store_path: Option<String>,
}

/// One indexed binary row from `/nix/store/*/bin/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreBinEntry {
    pub bin_name: String,
    pub pname: String,
    pub version: String,
    pub store_path: String,
}

/// Look up a well-known nixpkgs attribute name for a CLI binary name.
pub fn known_package_for_command(cmd: &str) -> Option<&'static str> {
    KNOWN_BIN_PACKAGES
        .binary_search_by_key(&cmd, |&(k, _)| k)
        .ok()
        .map(|i| KNOWN_BIN_PACKAGES[i].1)
}

fn store_mtime_tag(store_dir: &Path) -> String {
    std::fs::metadata(store_dir)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| format!("{}.{}", d.as_secs(), d.subsec_nanos()))
        .unwrap_or_else(|| "0.0".to_owned())
}

fn cache_root_dir(cfg: &JixConfig) -> PathBuf {
    if let Some(ref d) = cfg.cache_dir {
        d.clone()
    } else {
        EvalCache::default_path()
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".cache/jix"))
    }
}

/// Scan `<store_dir>/*/bin/*` in parallel and return all discovered executable entries.
pub fn scan_store_bins(store_dir: &Path) -> Vec<StoreBinEntry> {
    let Ok(rd) = std::fs::read_dir(store_dir) else {
        return Vec::new();
    };
    let top_entries: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|name| !name.ends_with(".drv") && !name.ends_with(".lock"))
        })
        .collect();

    let mut bins: Vec<StoreBinEntry> = top_entries
        .par_iter()
        .flat_map_iter(|store_entry| {
            let bin_dir = store_entry.join("bin");
            let Ok(brd) = std::fs::read_dir(&bin_dir) else {
                return Vec::new();
            };
            let store_path = store_entry.to_string_lossy().into_owned();
            let (pname, version) = parse_store_path_name(&store_path);
            let mut local = Vec::new();
            for be in brd.flatten() {
                let fname = be.file_name();
                let Some(bname) = fname.to_str() else {
                    continue;
                };
                if bname.is_empty() || bname.starts_with('.') {
                    continue;
                }
                local.push(StoreBinEntry {
                    bin_name: bname.to_owned(),
                    pname: pname.clone(),
                    version: version.clone(),
                    store_path: store_path.clone(),
                });
            }
            local
        })
        .collect();

    bins.sort_unstable_by(|a, b| {
        a.bin_name
            .cmp(&b.bin_name)
            .then_with(|| b.version.cmp(&a.version))
            .then_with(|| a.store_path.cmp(&b.store_path))
    });
    bins
}

/// Serialize store binary entries to our compact TSV cache format.
pub fn serialize_bin_index(mtime_tag: &str, entries: &[StoreBinEntry]) -> String {
    let mut out = String::with_capacity(entries.len() * 64 + 64);
    let _ = writeln!(out, "{BIN_INDEX_MAGIC} mtime={mtime_tag}");
    for e in entries {
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}",
            e.bin_name, e.pname, e.version, e.store_path
        );
    }
    out
}

/// Load the cached `/nix/store/*/bin/` TSV index (rebuilding in parallel if missing, stale, or
/// `refresh` is requested).
pub fn load_or_build_bin_index(store_dir: &Path, cache_dir: &Path, refresh: bool) -> String {
    let mtime_tag = store_mtime_tag(store_dir);
    let expected_header = format!("{BIN_INDEX_MAGIC} mtime={mtime_tag}");
    let index_path = cache_dir.join("which").join("store-bins.tsv");

    if !refresh
        && let Ok(content) = std::fs::read_to_string(&index_path)
        && content.lines().next() == Some(expected_header.as_str())
    {
        return content;
    }

    let entries = scan_store_bins(store_dir);
    let serialized = serialize_bin_index(&mtime_tag, &entries);

    if let Some(parent) = index_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = index_path.with_extension(format!("tsv.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &serialized).is_ok() {
        let _ = std::fs::rename(&tmp, &index_path);
    }
    serialized
}

/// Zero-allocation exact lookup for `cmd` inside the serialized store binary TSV index.
pub fn lookup_in_bin_index(content: &str, cmd: &str) -> Vec<WhichHit> {
    let mut hits = Vec::new();
    let prefix = format!("{cmd}\t");
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix(&prefix) {
            let mut parts = rest.splitn(3, '\t');
            let pname = parts.next().unwrap_or("");
            let version = parts.next().unwrap_or("");
            let store_path = parts.next().unwrap_or("");
            if store_path.is_empty() {
                continue;
            }
            let bin_path = format!("{store_path}/bin/{cmd}");
            hits.push(WhichHit {
                command: cmd.to_owned(),
                package: if pname.is_empty() {
                    cmd.to_owned()
                } else {
                    pname.to_owned()
                },
                version: version.to_owned(),
                description: String::new(),
                source: WhichSource::LocalStore,
                in_store: true,
                binary_path: Some(bin_path),
                store_path: Some(store_path.to_owned()),
            });
        }
    }
    // Prefer newest version first, then shorter package name (e.g. `ripgrep` over `ripgrep-all`).
    hits.sort_by(|a, b| {
        a.package
            .len()
            .cmp(&b.package.len())
            .then_with(|| compare_versions(&b.version, &a.version))
            .then_with(|| a.store_path.cmp(&b.store_path))
    });
    hits
}

/// Locate `~/.cache/nix-index/files` (respecting `XDG_CACHE_HOME`).
pub fn default_nix_index_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        let p = PathBuf::from(xdg).join("nix-index/files");
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".cache/nix-index/files");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Parse lines from `nix-locate --top-level --whole-name --at-root /bin/<cmd>` or a plain
/// text nix-index listing (`<attr>.<out> <size> <type> /bin/<cmd>`).
pub fn parse_nix_locate_output(output: &str, cmd: &str) -> Vec<WhichHit> {
    let mut hits = Vec::new();
    let mut seen = HashSet::new();
    let wanted_path = format!("/bin/{cmd}");

    for raw_line in output.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let Some(raw_attr) = fields.next() else {
            continue;
        };
        let path_field = fields.last().unwrap_or("");
        if !path_field.is_empty()
            && path_field != wanted_path
            && !path_field.ends_with(&wanted_path)
        {
            continue;
        }
        // Strip trailing `.out` / `.bin` output suffix from nix-locate attr names
        let pkg = raw_attr
            .strip_suffix(".out")
            .or_else(|| raw_attr.strip_suffix(".bin"))
            .unwrap_or(raw_attr);
        if pkg.is_empty() || !seen.insert(pkg.to_owned()) {
            continue;
        }
        hits.push(WhichHit {
            command: cmd.to_owned(),
            package: pkg.to_owned(),
            version: String::new(),
            description: String::new(),
            source: WhichSource::NixIndex,
            in_store: false,
            binary_path: None,
            store_path: None,
        });
    }
    hits
}

/// Query `~/.cache/nix-index/files` if installed (using `nix-locate` for binary zstd DBs or direct
/// plain-text parsing if the file is plain text).
fn query_nix_index(cmd: &str) -> Vec<WhichHit> {
    let Some(idx_path) = default_nix_index_path() else {
        return Vec::new();
    };
    let target_bin = format!("/bin/{cmd}");
    if let Ok(out) = Command::new("nix-locate")
        .args(["--top-level", "--whole-name", "--at-root", &target_bin])
        .output()
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        return parse_nix_locate_output(&text, cmd);
    }
    // Fallback: if the file is plain text (e.g. custom/test nix-index), scan directly.
    if let Ok(bytes) = std::fs::read(&idx_path)
        && !bytes.starts_with(b"NIXI")
        && let Ok(text) = std::str::from_utf8(&bytes)
    {
        return parse_nix_locate_output(text, cmd);
    }
    Vec::new()
}

/// Find the most recently modified cached `crate::search` TSV index under `<cache_dir>/search/`.
fn find_latest_search_index(cache_dir: &Path) -> Option<PathBuf> {
    let search_dir = cache_dir.join("search");
    let rd = std::fs::read_dir(&search_dir).ok()?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("tsv") {
            continue;
        }
        let mtime = entry
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .unwrap_or(UNIX_EPOCH);
        if best.as_ref().is_none_or(|(bt, _)| mtime > *bt) {
            best = Some((mtime, p));
        }
    }
    best.map(|(_, p)| p)
}

/// Search an existing `crate::search` TSV index buffer for exact/high-confidence matches for `cmd`.
pub fn lookup_in_search_index(content: &str, cmd: &str, limit: usize) -> Vec<WhichHit> {
    let query_name = known_package_for_command(cmd).unwrap_or(cmd);
    let (search_hits, _) = search::search_index_content(content, query_name, limit.max(5));
    search_hits
        .into_iter()
        .filter(|h| {
            h.attr.eq_ignore_ascii_case(query_name)
                || h.pname.eq_ignore_ascii_case(query_name)
                || h.attr.eq_ignore_ascii_case(cmd)
                || h.pname.eq_ignore_ascii_case(cmd)
                || h.score >= 500
        })
        .take(limit)
        .map(|h| WhichHit {
            command: cmd.to_owned(),
            package: h.attr,
            version: h.version,
            description: h.description,
            source: WhichSource::SearchIndex,
            in_store: false,
            binary_path: None,
            store_path: None,
        })
        .collect()
}

/// Resolve all providing packages/binaries for `cmd` across:
/// 1. Cached local `/nix/store/*/bin/` index
/// 2. Optional `~/.cache/nix-index/files`
/// 3. Cached `crate::search` nixpkgs index
/// 4. Built-in known command -> nixpkgs mapping
pub fn resolve_command_hits(
    cmd: &str,
    store_dir: &Path,
    cache_dir: &Path,
    refresh: bool,
) -> Vec<WhichHit> {
    let mut results = Vec::new();
    let mut seen_pkgs: HashSet<(String, bool)> = HashSet::new();

    // 1. Local `/nix/store/*/bin/` cached index
    let bin_idx = load_or_build_bin_index(store_dir, cache_dir, refresh);
    for hit in lookup_in_bin_index(&bin_idx, cmd) {
        if seen_pkgs.insert((hit.package.clone(), true)) {
            results.push(hit);
        }
    }

    // 2. Optional `~/.cache/nix-index/files`
    for hit in query_nix_index(cmd) {
        if seen_pkgs.insert((hit.package.clone(), false)) {
            results.push(hit);
        }
    }

    // 3. Cached `crate::search` package index (fast, zero cold Nix eval!)
    if let Some(search_idx_path) = find_latest_search_index(cache_dir)
        && let Ok(content) = std::fs::read_to_string(&search_idx_path)
    {
        for hit in lookup_in_search_index(&content, cmd, 5) {
            if seen_pkgs.insert((hit.package.clone(), false)) {
                results.push(hit);
            }
        }
    }

    // 4. Known command-to-nixpkgs attr mapping
    if let Some(mapped) = known_package_for_command(cmd)
        && seen_pkgs.insert((mapped.to_owned(), false))
    {
        results.push(WhichHit {
            command: cmd.to_owned(),
            package: mapped.to_owned(),
            version: String::new(),
            description: String::new(),
            source: WhichSource::KnownMapping,
            in_store: false,
            binary_path: None,
            store_path: None,
        });
    }

    results
}

/// Format `jix which <cmd>` hits for terminal display.
pub fn format_which_hits(cmd: &str, hits: &[WhichHit], elapsed_ms: f64, use_color: bool) -> String {
    let (bold, green, cyan, dim, yellow, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[32m", "\x1b[36m", "\x1b[2m", "\x1b[33m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "")
    };

    let mut out = String::new();
    if hits.is_empty() {
        let _ = writeln!(
            out,
            "{yellow}No provider found for '{cmd}'{reset} {dim}({elapsed_ms:.1} ms){reset}"
        );
        let _ = writeln!(
            out,
            "{dim}Hint: run `jix , {cmd}` to try building `nixpkgs#{cmd}`, or `jix search {cmd}` to build the package index.{reset}"
        );
        return out;
    }

    let _ = writeln!(
        out,
        "{bold}Providers for `{cmd}`{reset} {dim}({} hit(s) in {elapsed_ms:.1} ms){reset}:",
        hits.len()
    );
    for hit in hits {
        let badge = if hit.in_store {
            format!("{green}[local /nix/store]{reset}")
        } else {
            format!("{cyan}[{}]{reset}", hit.source.label())
        };
        let ver = if hit.version.is_empty() {
            String::new()
        } else {
            format!(" {dim}{}{reset}", hit.version)
        };
        let _ = write!(out, "  {bold}{}{reset}{ver}  {badge}", hit.package);
        if let Some(ref bp) = hit.binary_path {
            let _ = write!(out, "  {dim}{bp}{reset}");
        } else if !hit.description.is_empty() {
            let _ = write!(out, "  {dim}— {}{reset}", hit.description);
        }
        let _ = writeln!(out);
    }
    out
}

/// Entry point for `jix which <cmd> [--json] [--refresh]`.
pub fn run_which(cmd: &str, json: bool, refresh: bool) -> ExitCode {
    let t0 = Instant::now();
    let cfg = JixConfig::load();
    let cache_dir = cache_root_dir(&cfg);
    let hits = resolve_command_hits(cmd, Path::new(DEFAULT_STORE_DIR), &cache_dir, refresh);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if json {
        #[derive(Serialize)]
        struct WhichJson<'a> {
            command: &'a str,
            elapsed_ms: f64,
            hits: &'a [WhichHit],
        }
        let payload = WhichJson {
            command: cmd,
            elapsed_ms,
            hits: &hits,
        };
        match serde_json::to_string_pretty(&payload) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: failed to serialize output: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let use_color = std::io::stdout().is_terminal();
        print!("{}", format_which_hits(cmd, &hits, elapsed_ms, use_color));
    }

    if hits.is_empty() {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// Select the best candidate nixpkgs attribute name for `jix , <cmd>` when not already in `/nix/store`.
pub fn pick_remote_package_attr(cmd: &str, hits: &[WhichHit]) -> String {
    if let Some(hit) = hits.iter().find(|h| h.source == WhichSource::NixIndex) {
        return hit.package.clone();
    }
    if let Some(mapped) = known_package_for_command(cmd) {
        return mapped.to_owned();
    }
    if let Some(hit) = hits.iter().find(|h| h.source == WhichSource::SearchIndex) {
        return hit.package.clone();
    }
    cmd.to_owned()
}

/// Entry point for `jix , <cmd> [args...]` (and alias `jix comma`).
///
/// 1. Checks local `/nix/store/*/bin/<cmd>` via the fast index and executes immediately if present.
/// 2. Otherwise resolves the nixpkgs attribute, evaluates & builds `nixpkgs#<pkg>`, and runs it!
#[allow(clippy::too_many_arguments)]
pub fn run_comma<ApplyOv, ApplyInc, ExtractDrv>(
    cmd_name: &str,
    args: &[String],
    flake: &str,
    cache_db_path: &Path,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    include: &[String],
    show_trace: bool,
    apply_overrides: ApplyOv,
    apply_includes: ApplyInc,
    extract_drv_paths: ExtractDrv,
) -> ExitCode
where
    ApplyOv: FnOnce(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: FnOnce(&mut Vm, Vec<String>),
    ExtractDrv:
        FnOnce(&mut Vm, jix_value::Value) -> Result<(String, String, Option<String>), String>,
{
    let cfg = JixConfig::load();
    let cache_dir = cache_root_dir(&cfg);

    // 1. Instant local `/nix/store/*/bin/<cmd>` fast path!
    let hits = resolve_command_hits(cmd_name, Path::new(DEFAULT_STORE_DIR), &cache_dir, false);
    for hit in hits.iter().filter(|h| h.in_store) {
        if let Some(ref bp) = hit.binary_path
            && Path::new(bp).is_file()
        {
            return exec_binary(Path::new(bp), args);
        }
    }

    // 2. Evaluate & build `<flake>#<pkg>` natively via Vm + nix-daemon
    let pkg_attr = pick_remote_package_attr(cmd_name, &hits);
    eprintln!("jix ,: '{cmd_name}' not in local /nix/store — building '{flake}#{pkg_attr}'...");

    let db = EvalCache::open(cache_db_path).ok();
    let mut vm = Vm::new();
    apply_overrides(&mut vm, store_override, cli_options, cli_override_inputs);
    if let Some(ref d) = db {
        vm.attach_l15_cache(d);
    }
    apply_includes(&mut vm, include.to_vec());

    let inst = Installable {
        flake_ref: flake.to_owned(),
        attr_path: Some(pkg_attr.clone()),
    };
    let val = match eval_installable(&mut vm, &inst, true) {
        Ok(v) => v,
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, show_trace);
            return ExitCode::FAILURE;
        }
    };
    let (drv_path, out_path, main_prog) = match extract_drv_paths(&mut vm, val) {
        Ok(t) => t,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(d) = db {
        vm.flush_l15_cache(&d);
    }

    let outcome =
        match build_derivation_with_store(&vm, &drv_path, "out", &out_path, store_override, true) {
            Ok(o) => o,
            Err(msg) => {
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
        };

    let bin_dir = PathBuf::from(&outcome.output_path).join("bin");
    let exe = if bin_dir.join(cmd_name).is_file() {
        bin_dir.join(cmd_name)
    } else if let Some(ref mp) = main_prog
        && bin_dir.join(mp).is_file()
    {
        bin_dir.join(mp)
    } else if let Ok(mut rd) = std::fs::read_dir(&bin_dir)
        && let Some(Ok(first)) = rd.next()
    {
        first.path()
    } else {
        eprintln!(
            "error: built '{}' but could not find '{cmd_name}' in '{}'",
            outcome.output_path,
            bin_dir.display()
        );
        return ExitCode::FAILURE;
    };

    std::mem::forget(vm);
    exec_binary(&exe, args)
}

fn exec_binary(exe: &Path, args: &[String]) -> ExitCode {
    match Command::new(exe).args(args).status() {
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("error: failed to execute '{}': {e}", exe.display());
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_and_cache_local_store_bins_and_lookup_fast() {
        let tmp = std::env::temp_dir().join(format!("jix-which-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let store = tmp.join("store");
        let cache = tmp.join("cache");

        let rg_bin = store.join("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-ripgrep-14.1.0/bin");
        let jq_bin = store.join("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-jq-1.7.1/bin");
        std::fs::create_dir_all(&rg_bin).unwrap();
        std::fs::create_dir_all(&jq_bin).unwrap();
        std::fs::write(rg_bin.join("rg"), "#!/bin/sh\n").unwrap();
        std::fs::write(jq_bin.join("jq"), "#!/bin/sh\n").unwrap();

        let hits = resolve_command_hits("rg", &store, &cache, true);
        assert!(!hits.is_empty());
        assert!(hits[0].in_store);
        assert_eq!(hits[0].source, WhichSource::LocalStore);
        assert_eq!(hits[0].package, "ripgrep");
        assert_eq!(hits[0].version, "14.1.0");
        assert!(hits[0].binary_path.as_deref().unwrap().ends_with("/bin/rg"));

        // Second lookup uses warm cached TSV index
        let hits2 = resolve_command_hits("jq", &store, &cache, false);
        assert_eq!(hits2.len(), 1);
        assert!(hits2[0].in_store);
        assert_eq!(hits2[0].package, "jq");

        // Remote known mapping for missing command
        let hits_dig = resolve_command_hits("dig", &store, &cache, false);
        assert_eq!(hits_dig.len(), 1);
        assert!(!hits_dig[0].in_store);
        assert_eq!(hits_dig[0].package, "dnsutils");
        assert_eq!(pick_remote_package_attr("dig", &hits_dig), "dnsutils");

        let rendered = format_which_hits("rg", &hits, 1.2, false);
        assert!(rendered.contains("ripgrep"));
        assert!(rendered.contains("[local /nix/store]"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parse_nix_locate_and_search_index_fallback() {
        let locate_out = "\
ripgrep.out          1,234,567 x /bin/rg\n\
ripgrep-all.out        500,000 x /bin/rga\n\
ripgrep.bin          1,234,567 x /bin/rg\n";
        let hits = parse_nix_locate_output(locate_out, "rg");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].package, "ripgrep");
        assert_eq!(hits[0].source, WhichSource::NixIndex);

        let search_tsv = "\
# jix-search-index v1 | flake=nixpkgs\n\
jq\tjq\t1.7.1\tCommand-line JSON processor\n\
ripgrep\tripgrep\t14.1.1\tFast line-oriented search tool\n";
        let sh = lookup_in_search_index(search_tsv, "rg", 5);
        assert_eq!(sh.len(), 1);
        assert_eq!(sh[0].package, "ripgrep");
        assert_eq!(sh[0].source, WhichSource::SearchIndex);
        assert_eq!(sh[0].description, "Fast line-oriented search tool");
    }

    #[test]
    fn known_bin_packages_table_is_sorted_for_binary_search() {
        for pair in KNOWN_BIN_PACKAGES.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "KNOWN_BIN_PACKAGES must be strictly sorted: {} >= {}",
                pair[0].0,
                pair[1].0
            );
        }
        assert_eq!(known_package_for_command("rg"), Some("ripgrep"));
        assert_eq!(known_package_for_command("nvim"), Some("neovim"));
        assert_eq!(known_package_for_command("nonexistent-xyz"), None);
    }
}
