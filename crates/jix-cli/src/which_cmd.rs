//! Instant binary locator (`jix which <cmd>`) and native `,` runner (`$out/bin/,` / `jix , <cmd> [args...]`).
//!
//! Powered by a 4-tier fast path and a compiled `redb` binary index (`comma-index.redb`):
//! 1. **Tier 0 — Local `/nix/store/*/bin/` cache (`~1–2 ms`)**: mtime-keyed parallel store scan;
//!    executes already-installed binaries immediately with zero eval and zero daemon RPC.
//! 2. **Tier 1 — Zero-Eval Direct Substitute (`wopEnsurePath`)**: downloads & compiles
//!    `nix-index-database` (`index-<system>-small`, ~1.8 MB zstd `NIXI` `frcode`) + custom packages
//!    from `comma-flake` (default `github:jpetrucciani/nix`) into a `<1 ms` O(log n) `redb` B-tree
//!    storing exact `/nix/store/<hash>-<name>` paths, then substitutes directly via `nix-daemon`
//!    without evaluating `nixpkgs`!
//! 3. **Tier 2 — Warm `jix` Eval + Native `nix-daemon` Build**: evaluates `<flake>#<attr>`
//!    (falling back to `nixpkgs#<attr>`) via L1.5-cached `Vm` and builds with the live `nom` TUI.
//! 4. **Tier 3 — Built-in Interactive Picker + Sticky Choices**: zero-dependency raw TTY chooser
//!    (reusing `nix::sys::termios`, `#![forbid(unsafe_code)]`) when multiple packages provide `<cmd>`,
//!    remembering your choice per command in `redb` (override anytime with `, -c <cmd>`).

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use jix_cache::EvalCache;
use jix_vm::{
    Installable, JixConfig, NixDaemonClient, Vm, build_derivation_with_store,
    detect_current_system, eval_installable,
};
use rayon::prelude::*;
use redb::{Database, TableDefinition};
use serde::{Deserialize, Serialize};

use crate::closure_diff::{compare_versions, parse_store_path_name};
use crate::diagnostics;

const BIN_INDEX_MAGIC: &str = "# jix-bin-index v1";
const DEFAULT_STORE_DIR: &str = "/nix/store";
const NIXI_MAGIC: &[u8; 4] = b"NIXI";
const NIXI_VERSION: u64 = 1;

const COMMA_BINS_TABLE: TableDefinition<&str, &str> = TableDefinition::new("comma_bins_v1");
const COMMA_CHOICES_TABLE: TableDefinition<&str, &str> = TableDefinition::new("comma_choices_v1");
const COMMA_META_TABLE: TableDefinition<&str, &str> = TableDefinition::new("comma_meta_v1");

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

/// Where a `jix which` / `,` candidate originated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WhichSource {
    LocalStore,
    FlakeOverlay,
    NixIndexDb,
    NixIndex,
    SearchIndex,
    KnownMapping,
}

impl WhichSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::LocalStore => "local /nix/store",
            Self::FlakeOverlay => "jpkgs",
            Self::NixIndexDb => "nix-index-db",
            Self::NixIndex => "nix-index",
            Self::SearchIndex => "nixpkgs index",
            Self::KnownMapping => "nixpkgs",
        }
    }
}

/// One compiled candidate stored in `comma-index.redb` (`comma_bins_v1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommaEntry {
    pub attr: String,
    #[serde(default = "default_out")]
    pub output: String,
    #[serde(default)]
    pub toplevel: bool,
    #[serde(default)]
    pub store_path: String,
    /// Non-empty for custom packages indexed from `comma-flake` (e.g. `github:jpetrucciani/nix`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub flake_ref: String,
}

fn default_out() -> String {
    "out".to_owned()
}

/// One package/binary candidate returned by `jix which <cmd>` or `, <cmd>`.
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flake_ref: Option<String>,
}

/// One indexed binary row from `/nix/store/*/bin/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreBinEntry {
    pub bin_name: String,
    pub pname: String,
    pub version: String,
    pub store_path: String,
}

/// Options parsed for `jix ,` / `,` (BusyBox `argv[0]` dispatch or CLI subcommand).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CommaOptions {
    pub cmd: Option<String>,
    pub args: Vec<String>,
    pub flake: Option<String>,
    pub package: Option<String>,
    pub choose: bool,
    pub update: bool,
    pub empty_env: bool,
    pub pinned: bool,
    pub no_substitute: bool,
    pub help: bool,
}

/// Parse raw `comma` argv (everything after `argv[0]`, stopping flag parsing at the first
/// positional `<cmd>` so flags after `<cmd>` like `, jq -r .foo` pass straight through to `<cmd>`).
pub fn parse_comma_argv(raw_args: &[String]) -> Result<CommaOptions, String> {
    let mut opts = CommaOptions::default();
    let mut i = 0usize;
    while i < raw_args.len() {
        let a = raw_args[i].as_str();
        if opts.cmd.is_some() {
            opts.args.push(raw_args[i].clone());
            i += 1;
            continue;
        }
        match a {
            "--" => {
                if i + 1 < raw_args.len() {
                    opts.cmd = Some(raw_args[i + 1].clone());
                    opts.args.extend(raw_args[i + 2..].iter().cloned());
                }
                break;
            }
            "-h" | "--help" => {
                opts.help = true;
                return Ok(opts);
            }
            "-u" | "--update" => opts.update = true,
            "-c" | "--choose" => opts.choose = true,
            "-e" | "--empty" => opts.empty_env = true,
            "--pinned" => opts.pinned = true,
            "--no-substitute" => opts.no_substitute = true,
            "-p" | "--package" => {
                let Some(val) = raw_args.get(i + 1) else {
                    return Err(format!(
                        "option '{a}' requires a package attribute argument"
                    ));
                };
                opts.package = Some(val.clone());
                i += 1;
            }
            "--flake" => {
                let Some(val) = raw_args.get(i + 1) else {
                    return Err("option '--flake' requires a flake reference argument".to_owned());
                };
                opts.flake = Some(val.clone());
                i += 1;
            }
            s if s.starts_with("--package=") => {
                opts.package = Some(s["--package=".len()..].to_owned());
            }
            s if s.starts_with("--flake=") => {
                opts.flake = Some(s["--flake=".len()..].to_owned());
            }
            s if s.starts_with('-') => {
                return Err(format!(
                    "unknown comma option '{s}' (use `-- {s}` to pass it to a command, or `--help`)"
                ));
            }
            _ => {
                opts.cmd = Some(raw_args[i].clone());
            }
        }
        i += 1;
    }
    Ok(opts)
}

pub fn comma_help_text() -> &'static str {
    "jix , (native comma) — run any binary without installing it\n\
\n\
Usage: , [OPTIONS] <CMD> [ARGS...]\n\
       jix , [OPTIONS] <CMD> [ARGS...]\n\
\n\
Options:\n\
  -u, --update           Fetch & compile nix-index-database + configured flake packages\n\
  -c, --choose           Open interactive chooser and remember selection for <CMD>\n\
  -p, --package <ATTR>   Run <CMD> from an explicit package attribute (e.g. `-p ripgrep rg`)\n\
  -e, --empty            Run <CMD> in a minimal cleared environment\n\
      --flake <REF>      Flake to track for custom packages & builds (default: jix.conf `comma-flake`)\n\
      --pinned           Skip zero-eval direct substitution and evaluate from <flake>\n\
      --no-substitute    Disable direct `wopEnsurePath` fast path\n\
  -h, --help             Print this help message\n"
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

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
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

pub fn comma_db_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("comma-index.redb")
}

// ============================================================================
// Tier 0: Fast mtime-cached local `/nix/store/*/bin/` scanner
// ============================================================================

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
            let sp = store_entry.to_string_lossy().into_owned();
            let (pname, version) = parse_store_path_name(&sp);
            if matches!(
                pname.as_str(),
                "home-manager-path" | "system-path" | "profile" | "user-environment"
            ) || pname.starts_with("nixos-system-")
            {
                return Vec::new();
            }
            let mut local = Vec::new();
            for ent in brd.flatten() {
                let bname = ent.file_name().to_string_lossy().into_owned();
                if bname.is_empty() || bname.starts_with('.') {
                    continue;
                }
                local.push(StoreBinEntry {
                    bin_name: bname,
                    pname: pname.clone(),
                    version: version.clone(),
                    store_path: sp.clone(),
                });
            }
            local
        })
        .collect();

    bins.sort_by(|a, b| {
        a.bin_name
            .cmp(&b.bin_name)
            .then_with(|| compare_versions(&b.version, &a.version))
            .then_with(|| a.pname.cmp(&b.pname))
            .then_with(|| a.store_path.cmp(&b.store_path))
    });
    bins
}

fn serialize_bin_index(mtime_tag: &str, entries: &[StoreBinEntry]) -> String {
    let mut out = String::with_capacity(entries.len() * 80 + 64);
    let _ = writeln!(out, "{BIN_INDEX_MAGIC} | mtime={mtime_tag}");
    for e in entries {
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}",
            e.bin_name, e.pname, e.version, e.store_path
        );
    }
    out
}

fn parse_bin_index(content: &str, expected_mtime: Option<&str>) -> Option<Vec<StoreBinEntry>> {
    let mut lines = content.lines();
    let header = lines.next()?;
    if !header.starts_with(BIN_INDEX_MAGIC) {
        return None;
    }
    if let Some(exp) = expected_mtime {
        let tag = header.split("mtime=").nth(1)?.trim();
        if tag != exp {
            return None;
        }
    }
    let mut entries = Vec::new();
    for line in lines {
        let mut parts = line.splitn(4, '\t');
        let (Some(bin_name), Some(pname), Some(version), Some(store_path)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        entries.push(StoreBinEntry {
            bin_name: bin_name.to_owned(),
            pname: pname.to_owned(),
            version: version.to_owned(),
            store_path: store_path.to_owned(),
        });
    }
    Some(entries)
}

/// Load the cached `/nix/store/*/bin/` TSV index (rebuilding in parallel if missing, stale, or
/// `--refresh` was requested).
pub fn load_or_build_bin_index(
    store_dir: &Path,
    cache_dir: &Path,
    refresh: bool,
) -> Vec<StoreBinEntry> {
    let idx_path = cache_dir.join("which-bins-v1.tsv");
    let mtime_tag = store_mtime_tag(store_dir);

    if !refresh
        && let Ok(content) = std::fs::read_to_string(&idx_path)
        && let Some(entries) = parse_bin_index(&content, Some(&mtime_tag))
    {
        return entries;
    }

    let entries = scan_store_bins(store_dir);
    let serialized = serialize_bin_index(&mtime_tag, &entries);
    if std::fs::create_dir_all(cache_dir).is_ok() {
        let tmp = idx_path.with_extension("tsv.tmp");
        if std::fs::write(&tmp, serialized).is_ok() {
            let _ = std::fs::rename(&tmp, &idx_path);
        }
    }
    entries
}

/// Binary-search all local `/nix/store/*/bin/<cmd>` entries matching `cmd` exactly.
pub fn lookup_in_bin_index(entries: &[StoreBinEntry], cmd: &str) -> Vec<WhichHit> {
    let start = entries.partition_point(|e| e.bin_name.as_str() < cmd);
    let mut hits = Vec::new();
    for e in entries.get(start..).unwrap_or(&[]) {
        if e.bin_name != cmd {
            break;
        }
        let bin_path = format!("{}/bin/{}", e.store_path, e.bin_name);
        if !Path::new(&bin_path).exists() {
            continue;
        }
        hits.push(WhichHit {
            command: cmd.to_owned(),
            package: e.pname.clone(),
            version: e.version.clone(),
            description: String::new(),
            source: WhichSource::LocalStore,
            in_store: true,
            binary_path: Some(bin_path),
            store_path: Some(e.store_path.clone()),
            output: None,
            flake_ref: None,
        });
    }
    hits
}

// ============================================================================
// Pure-Rust `nix-index-database` (`NIXI` v1 `frcode`) parser & `redb` compiler
// ============================================================================

#[derive(Deserialize)]
struct NixiOrigin {
    attr: String,
    #[serde(default = "default_out")]
    output: String,
    #[serde(default)]
    toplevel: bool,
}

#[derive(Deserialize)]
struct NixiPkg {
    store_dir: String,
    hash: String,
    name: String,
    origin: NixiOrigin,
}

/// Parse a decompressed `nix-index` `NIXI` v1 `frcode` payload into a map of
/// `bin_name -> Vec<CommaEntry>` (covering all `/bin/<name>` executables and symlinks).
pub fn parse_nixi_payload(
    data: &[u8],
) -> Result<(BTreeMap<String, Vec<CommaEntry>>, usize), String> {
    let n = data.len();
    let mut i = 0usize;
    let mut prev: Vec<u8> = Vec::new();
    let mut entry: Vec<u8> = Vec::new();
    let mut count_len: isize = 0;
    let mut cur_bins: Vec<String> = Vec::new();
    let mut pkgs_seen = 0usize;
    let mut bins_map: BTreeMap<String, Vec<CommaEntry>> = BTreeMap::new();

    while i < n {
        let Some(rel_nul) = data[i..].iter().position(|&b| b == 0) else {
            return Err(format!("malformed NIXI record at offset {i}: missing NUL"));
        };
        let nul = i + rel_nul;
        let meta = &data[i..nul];
        let mut pos = nul + 1;
        if pos >= n {
            return Err(format!(
                "malformed NIXI record at offset {i}: truncated delta"
            ));
        }
        let delta_b = data[pos];
        pos += 1;
        let delta: isize = if delta_b == 0x80 {
            if pos + 2 > n {
                return Err(format!(
                    "malformed NIXI record at offset {i}: truncated 16-bit delta"
                ));
            }
            let d = i16::from_be_bytes([data[pos], data[pos + 1]]) as isize;
            pos += 2;
            d
        } else {
            (delta_b as i8) as isize
        };

        let Some(rel_nl) = data[pos..].iter().position(|&b| b == b'\n') else {
            return Err(format!(
                "malformed NIXI record at offset {pos}: missing newline"
            ));
        };
        let nl = pos + rel_nl;
        let suffix = &data[pos..nl];
        i = nl + 1;

        count_len += delta;
        if count_len < 0 || (count_len as usize) > prev.len() {
            return Err(format!(
                "corrupted frcode prefix length {count_len} (prev={}) at offset {i}",
                prev.len()
            ));
        }
        let keep = count_len as usize;
        entry.clear();
        entry.extend_from_slice(&prev[..keep]);
        entry.extend_from_slice(suffix);
        std::mem::swap(&mut prev, &mut entry);
        let cur = &prev;

        if meta == b"p" {
            pkgs_seen += 1;
            if !cur_bins.is_empty() {
                if let Ok(pkg) = serde_json::from_slice::<NixiPkg>(cur) {
                    let store_path = format!("{}/{}-{}", pkg.store_dir, pkg.hash, pkg.name);
                    for bin in cur_bins.drain(..) {
                        bins_map.entry(bin).or_default().push(CommaEntry {
                            attr: pkg.origin.attr.clone(),
                            output: pkg.origin.output.clone(),
                            toplevel: pkg.origin.toplevel,
                            store_path: store_path.clone(),
                            flake_ref: String::new(),
                        });
                    }
                } else {
                    cur_bins.clear();
                }
            }
        } else if let Some(&kind) = meta.last()
            && matches!(kind, b'x' | b's')
            && cur.starts_with(b"/bin/")
        {
            let rest = &cur[5..];
            if !rest.is_empty() && !rest.starts_with(b".") && !rest.contains(&b'/') {
                cur_bins.push(String::from_utf8_lossy(rest).into_owned());
            }
        }
    }

    Ok((bins_map, pkgs_seen))
}

/// Decompress a `NIXI` v1 zstd file (`index-<system>-small` or `~/.cache/nix-index/files`)
/// via `zstd -dc` and parse all `/bin/` entries.
pub fn parse_nixi_file(path: &Path) -> Result<(BTreeMap<String, Vec<CommaEntry>>, usize), String> {
    let raw = std::fs::read(path)
        .map_err(|e| format!("failed to read NIXI index '{}': {e}", path.display()))?;
    if raw.len() < 12 || &raw[..4] != NIXI_MAGIC {
        return Err(format!(
            "'{}' is not a valid NIXI database (missing NIXI magic header)",
            path.display()
        ));
    }
    let ver = u64::from_le_bytes(raw[4..12].try_into().unwrap());
    if ver != NIXI_VERSION {
        return Err(format!(
            "unsupported NIXI database version {ver} (expected {NIXI_VERSION})"
        ));
    }

    let zstd_payload = &raw[12..];
    let mut child = Command::new("zstd")
        .args(["-dc", "--no-progress"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to invoke `zstd -dc` to decompress NIXI index: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write as _;
        // Write on a scoped thread so large pipes never deadlock against stdout reads.
        std::thread::scope(|s| {
            let writer = s.spawn(move || stdin.write_all(zstd_payload));
            let output = child.wait_with_output();
            let write_res = writer.join();
            match (write_res, output) {
                (_, Ok(out)) if out.status.success() => parse_nixi_payload(&out.stdout),
                (_, Ok(out)) => Err(format!(
                    "`zstd -dc` failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                )),
                (_, Err(e)) => Err(format!("`zstd -dc` failed: {e}")),
            }
        })
    } else {
        Err("failed to open stdin pipe for `zstd -dc`".to_owned())
    }
}

/// Deterministically rank and deduplicate candidates for a single command `bin_name`:
/// custom flake/overlay packages first → toplevel → exact attr match → top-level (no dots) → shorter attr.
pub fn rank_comma_entries(bin_name: &str, entries: &mut Vec<CommaEntry>) {
    entries.sort_by(|a, b| {
        let a_overlay = !a.flake_ref.is_empty();
        let b_overlay = !b.flake_ref.is_empty();
        let a_exact = a.attr == bin_name;
        let b_exact = b.attr == bin_name;
        let a_leaf_exact = a.attr.rsplit('.').next() == Some(bin_name);
        let b_leaf_exact = b.attr.rsplit('.').next() == Some(bin_name);
        let a_flat = !a.attr.contains('.');
        let b_flat = !b.attr.contains('.');
        let a_bin_out = a.output == "bin" || a.output == "out";
        let b_bin_out = b.output == "bin" || b.output == "out";

        b_overlay
            .cmp(&a_overlay)
            .then_with(|| b.toplevel.cmp(&a.toplevel))
            .then_with(|| b_exact.cmp(&a_exact))
            .then_with(|| b_flat.cmp(&a_flat))
            .then_with(|| b_leaf_exact.cmp(&a_leaf_exact))
            .then_with(|| b_bin_out.cmp(&a_bin_out))
            .then_with(|| a.attr.len().cmp(&b.attr.len()))
            .then_with(|| a.attr.cmp(&b.attr))
    });

    let mut seen: HashSet<(String, String)> = HashSet::new();
    entries.retain(|e| seen.insert((e.attr.clone(), e.flake_ref.clone())));
}

/// Write compiled `bin_name -> Vec<CommaEntry>` into `<cache_dir>/comma-index.redb` atomically
/// (preserving any existing user sticky choices in `comma_choices_v1`).
pub fn write_comma_db(
    db_path: &Path,
    bins_map: &mut BTreeMap<String, Vec<CommaEntry>>,
    system: &str,
    flake_ref: &str,
    nix_index_pkgs: usize,
    flake_pkgs: usize,
) -> Result<(), String> {
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create cache dir '{}': {e}", parent.display()))?;
    }
    let db = Database::create(db_path)
        .map_err(|e| format!("failed to open '{}': {e}", db_path.display()))?;
    let write_txn = db
        .begin_write()
        .map_err(|e| format!("failed to begin redb write txn: {e}"))?;
    {
        // Clear stale bin rows while preserving `comma_choices_v1`!
        let _ = write_txn.delete_table(COMMA_BINS_TABLE);
        let mut bins_tbl = write_txn
            .open_table(COMMA_BINS_TABLE)
            .map_err(|e| format!("failed to open comma_bins_v1: {e}"))?;
        for (bin_name, entries) in bins_map.iter_mut() {
            rank_comma_entries(bin_name, entries);
            if let Ok(json) = serde_json::to_string(entries) {
                let _ = bins_tbl.insert(bin_name.as_str(), json.as_str());
            }
        }
        // Ensure choices table exists
        let _ = write_txn.open_table(COMMA_CHOICES_TABLE);

        let mut meta_tbl = write_txn
            .open_table(COMMA_META_TABLE)
            .map_err(|e| format!("failed to open comma_meta_v1: {e}"))?;
        let now = now_unix_secs().to_string();
        let nix_s = nix_index_pkgs.to_string();
        let flk_s = flake_pkgs.to_string();
        let cnt_s = bins_map.len().to_string();
        let _ = meta_tbl.insert("system", system);
        let _ = meta_tbl.insert("flake_ref", flake_ref);
        let _ = meta_tbl.insert("updated_unix", now.as_str());
        let _ = meta_tbl.insert("nix_index_pkgs", nix_s.as_str());
        let _ = meta_tbl.insert("flake_pkgs", flk_s.as_str());
        let _ = meta_tbl.insert("unique_bins", cnt_s.as_str());
    }
    write_txn
        .commit()
        .map_err(|e| format!("failed to commit comma-index.redb: {e}"))?;
    Ok(())
}

/// Sub-millisecond O(log n) lookup in `comma-index.redb`.
pub fn lookup_comma_db(db_path: &Path, cmd: &str) -> Vec<CommaEntry> {
    let Ok(db) = Database::open(db_path) else {
        return Vec::new();
    };
    let Ok(rtxn) = db.begin_read() else {
        return Vec::new();
    };
    let Ok(tbl) = rtxn.open_table(COMMA_BINS_TABLE) else {
        return Vec::new();
    };
    let Ok(Some(val)) = tbl.get(cmd) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<CommaEntry>>(val.value()).unwrap_or_default()
}

/// Read remembered sticky package choice for `cmd` (if the user picked one previously).
pub fn load_sticky_choice(db_path: &Path, cmd: &str) -> Option<String> {
    let db = Database::open(db_path).ok()?;
    let rtxn = db.begin_read().ok()?;
    let tbl = rtxn.open_table(COMMA_CHOICES_TABLE).ok()?;
    tbl.get(cmd).ok()?.map(|v| v.value().to_owned())
}

/// Save a sticky package choice for `cmd` in `comma-index.redb`.
pub fn save_sticky_choice(db_path: &Path, cmd: &str, chosen_attr: &str) -> Result<(), String> {
    if let Some(parent) = db_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let db = Database::create(db_path)
        .map_err(|e| format!("failed to open '{}': {e}", db_path.display()))?;
    let wtxn = db
        .begin_write()
        .map_err(|e| format!("failed to begin write txn: {e}"))?;
    {
        let mut tbl = wtxn
            .open_table(COMMA_CHOICES_TABLE)
            .map_err(|e| format!("failed to open comma_choices_v1: {e}"))?;
        tbl.insert(cmd, chosen_attr)
            .map_err(|e| format!("failed to store sticky choice: {e}"))?;
    }
    wtxn.commit()
        .map_err(|e| format!("failed to commit sticky choice: {e}"))?;
    Ok(())
}

/// Return how old `comma-index.redb` is in seconds (or `None` if missing / unreadable).
pub fn comma_db_age_secs(db_path: &Path) -> Option<u64> {
    let db = Database::open(db_path).ok()?;
    let rtxn = db.begin_read().ok()?;
    let tbl = rtxn.open_table(COMMA_META_TABLE).ok()?;
    let updated: u64 = tbl.get("updated_unix").ok()??.value().parse().ok()?;
    Some(now_unix_secs().saturating_sub(updated))
}

/// Default `nix-index-database` small index download URL for `system`
/// (e.g. `index-x86_64-linux-small`, `index-aarch64-darwin-small`).
pub fn default_nix_index_db_url(system: &str) -> String {
    format!(
        "https://github.com/nix-community/nix-index-database/releases/latest/download/index-{system}-small"
    )
}

/// Index custom packages exported by `flake_ref`'s `packages.<system>` (e.g. `github:jpetrucciani/nix`)
/// into `bins_map` with their exact `outPath` store paths and `mainProgram` / attr names.
fn index_custom_flake_packages(
    flake_ref: &str,
    system: &str,
    cache_db_path: &Path,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    bins_map: &mut BTreeMap<String, Vec<CommaEntry>>,
) -> Result<usize, String> {
    if flake_ref.is_empty() || flake_ref == "nixpkgs" {
        return Ok(0);
    }

    let db = EvalCache::open(cache_db_path).ok();
    let mut vm = Vm::new();
    vm.config = JixConfig::load();
    if let Some(s) = store_override {
        vm.config.store = Some(s.to_owned());
    }
    for (k, v) in cli_options {
        vm.config.apply_option(k, v);
    }
    for (k, v) in cli_override_inputs {
        vm.flake_input_overrides.insert(k.clone(), v.clone());
    }
    if let Some(ref d) = db
        && vm.config.enable_l15_cache
    {
        vm.attach_l15_cache(d);
    }

    let escaped_flake = flake_ref.replace('\\', "\\\\").replace('"', "\\\"");
    let escaped_sys = system.replace('\\', "\\\\").replace('"', "\\\"");
    let expr = format!(
        r#"let
  f = builtins.getFlake "{escaped_flake}";
  pkgs = f.packages."{escaped_sys}" or {{}};
  names = builtins.attrNames pkgs;
in builtins.toJSON (builtins.filter (x: x != null) (map (n:
  let r = builtins.tryEval (
    let p = pkgs.${{n}};
        mp = if (p ? meta && p.meta ? mainProgram) then p.meta.mainProgram else "";
        pn = if p ? pname then p.pname else "";
        op = if p ? outPath then builtins.unsafeDiscardStringContext p.outPath else "";
    in {{ attr = n; mainProgram = mp; pname = pn; storePath = op; }}
  );
  in if r.success then r.value else null
) names))"#
    );

    let val = vm.eval_str(&expr).map_err(|e| e.to_string())?;
    let val = vm.force(val).map_err(|e| e.to_string())?;
    if let Some(ref d) = db {
        vm.flush_l15_cache(d);
    }
    let Some((sid, _)) = vm.heap.get_string(val, &vm.interner) else {
        return Err("flake package indexer did not return JSON string".to_owned());
    };
    let json_str = vm.interner.resolve(sid).to_owned();
    std::mem::forget(vm);

    #[derive(Deserialize)]
    struct FlakePkgRow {
        attr: String,
        #[serde(rename = "mainProgram")]
        main_program: String,
        pname: String,
        #[serde(rename = "storePath")]
        store_path: String,
    }

    let rows: Vec<FlakePkgRow> = serde_json::from_str(&json_str)
        .map_err(|e| format!("failed to parse flake package JSON: {e}"))?;
    let count = rows.len();
    for row in rows {
        let mut names = Vec::new();
        if !row.main_program.is_empty() {
            names.push(row.main_program);
        }
        if !names.iter().any(|x| x == &row.attr) {
            names.push(row.attr.clone());
        }
        if !row.pname.is_empty() && !names.iter().any(|x| x == &row.pname) {
            names.push(row.pname);
        }
        for bin in names {
            bins_map.entry(bin).or_default().push(CommaEntry {
                attr: row.attr.clone(),
                output: "out".to_owned(),
                toplevel: true,
                store_path: row.store_path.clone(),
                flake_ref: flake_ref.to_owned(),
            });
        }
    }
    Ok(count)
}

/// Download `nix-index-database` (`index-<system>-small`), optionally index custom packages from
/// `flake_ref` (default `github:jpetrucciani/nix`), and compile both into `comma-index.redb`.
pub fn update_comma_db(
    cfg: &JixConfig,
    flake_ref: &str,
    cache_db_path: &Path,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
) -> Result<(usize, usize, usize), String> {
    let t0 = Instant::now();
    let cache_dir = cache_root_dir(cfg);
    let db_path = comma_db_path(&cache_dir);
    let system = detect_current_system();
    let url = cfg
        .comma_index_url
        .clone()
        .unwrap_or_else(|| default_nix_index_db_url(&system));

    std::fs::create_dir_all(&cache_dir).map_err(|e| format!("failed to create cache dir: {e}"))?;
    let tmp_nixi = cache_dir.join(format!("nix-index-{system}-small.tmp"));

    eprintln!("jix ,: fetching nix-index-database ({system})...");
    let dl = jix_vm::http::get_to_file_retry(
        &url,
        &[],
        &tmp_nixi,
        Some(std::time::Duration::from_secs(180)),
        2,
    );

    let (mut bins_map, nix_pkgs) = match dl {
        Ok(_) => {
            let res = parse_nixi_file(&tmp_nixi);
            let _ = std::fs::remove_file(&tmp_nixi);
            res?
        }
        Err(_) => {
            let _ = std::fs::remove_file(&tmp_nixi);
            // Graceful fallback to existing local `~/.cache/nix-index/files` when offline!
            if let Some(local_nixi) = find_local_nix_index_file() {
                eprintln!(
                    "jix ,: network fetch failed — compiling local '{}'...",
                    local_nixi.display()
                );
                parse_nixi_file(&local_nixi)?
            } else {
                return Err(format!(
                    "failed to download nix-index-database from '{url}' (and no local ~/.cache/nix-index/files found)"
                ));
            }
        }
    };

    let flake_pkgs = if !flake_ref.is_empty() && flake_ref != "nixpkgs" {
        eprintln!("jix ,: indexing custom packages from '{flake_ref}'...");
        match index_custom_flake_packages(
            flake_ref,
            &system,
            cache_db_path,
            store_override,
            cli_options,
            cli_override_inputs,
            &mut bins_map,
        ) {
            Ok(n) => n,
            Err(e) => {
                eprintln!(
                    "jix ,: warning: could not index custom packages from '{flake_ref}': {e}"
                );
                0
            }
        }
    } else {
        0
    };

    let unique_bins = bins_map.len();
    write_comma_db(
        &db_path,
        &mut bins_map,
        &system,
        flake_ref,
        nix_pkgs,
        flake_pkgs,
    )?;
    eprintln!(
        "jix ,: compiled {unique_bins} commands ({nix_pkgs} nixpkgs + {flake_pkgs} custom flake pkgs) in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    Ok((unique_bins, nix_pkgs, flake_pkgs))
}

fn find_local_nix_index_file() -> Option<PathBuf> {
    let xdg_cache = std::env::var("XDG_CACHE_HOME")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".cache"))
        })?;
    let p = xdg_cache.join("nix-index").join("files");
    if p.is_file() { Some(p) } else { None }
}

// ============================================================================
// Legacy `nix-locate` & `crate::search` index fallbacks
// ============================================================================

/// Parse `nix-locate --minimal` or full tabular `nix-locate` output into `WhichHit` rows.
pub fn parse_nix_locate_output(output: &str, cmd: &str) -> Vec<WhichHit> {
    let mut seen = HashSet::new();
    let mut hits = Vec::new();
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        let Some(&first) = parts.first() else {
            continue;
        };
        // If full tabular output includes a path column, ensure it matches `/bin/<cmd>` exactly.
        if let Some(&last) = parts.last()
            && parts.len() > 1
            && last.starts_with('/')
            && last != format!("/bin/{cmd}")
        {
            continue;
        }
        let pkg = first.split('.').next().unwrap_or(first).to_owned();
        if pkg.is_empty() || !seen.insert(pkg.clone()) {
            continue;
        }
        hits.push(WhichHit {
            command: cmd.to_owned(),
            package: pkg,
            version: String::new(),
            description: String::new(),
            source: WhichSource::NixIndex,
            in_store: false,
            binary_path: None,
            store_path: None,
            output: None,
            flake_ref: None,
        });
    }
    hits
}

fn query_nix_index_cli(cmd: &str) -> Vec<WhichHit> {
    if find_local_nix_index_file().is_none() {
        return Vec::new();
    }
    let out = Command::new("nix-locate")
        .args([
            "--minimal",
            "--no-group",
            "--type=x",
            "--type=s",
            "--top-level",
            "--whole-name",
            "--at-root",
            &format!("/bin/{cmd}"),
        ])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            parse_nix_locate_output(&String::from_utf8_lossy(&o.stdout), cmd)
        }
        _ => Vec::new(),
    }
}

fn find_latest_search_index(cache_dir: &Path) -> Option<PathBuf> {
    let rd = std::fs::read_dir(cache_dir).ok()?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for ent in rd.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        if name.starts_with("search-") && name.ends_with(".tsv") {
            let mtime = ent
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .unwrap_or(UNIX_EPOCH);
            if best.as_ref().is_none_or(|(t, _)| mtime > *t) {
                best = Some((mtime, ent.path()));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Query a cached `crate::search` TSV index string for packages likely providing `cmd`.
pub fn lookup_in_search_index(tsv: &str, cmd: &str, limit: usize) -> Vec<WhichHit> {
    let needle = known_package_for_command(cmd).unwrap_or(cmd);
    let needle_lower = needle.to_ascii_lowercase();
    let cmd_lower = cmd.to_ascii_lowercase();
    let mut hits = Vec::new();
    for line in tsv.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(4, '\t');
        let (Some(attr), Some(pname), Some(version), Some(desc)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let a = attr.to_ascii_lowercase();
        let p = pname.to_ascii_lowercase();
        if a == cmd_lower
            || p == cmd_lower
            || a == needle_lower
            || p == needle_lower
            || a.ends_with(&format!(".{cmd_lower}"))
        {
            hits.push(WhichHit {
                command: cmd.to_owned(),
                package: attr.to_owned(),
                version: version.to_owned(),
                description: desc.to_owned(),
                source: WhichSource::SearchIndex,
                in_store: false,
                binary_path: None,
                store_path: None,
                output: None,
                flake_ref: None,
            });
            if hits.len() >= limit {
                break;
            }
        }
    }
    hits
}

// ============================================================================
// Unified Command Resolver (`jix which` + `jix ,`)
// ============================================================================

/// Resolve all providing packages/binaries for `cmd` across:
/// 1. Cached local `/nix/store/*/bin/` index
/// 2. Compiled `comma-index.redb` (`nix-index-database` + custom `comma-flake` packages)
/// 3. Optional `nix-locate` CLI (if `comma-index.redb` is not yet built)
/// 4. Cached `crate::search` nixpkgs index
/// 5. Built-in known command -> nixpkgs mapping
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

    // 2. Compiled sub-millisecond `comma-index.redb` (`nix-index-database` + custom flake pkgs)
    let db_path = comma_db_path(cache_dir);
    let db_entries = lookup_comma_db(&db_path, cmd);
    let used_compiled_db = !db_entries.is_empty();
    for entry in db_entries {
        let local_bin = if !entry.store_path.is_empty() {
            let p = format!("{}/bin/{cmd}", entry.store_path);
            if Path::new(&p).is_file() {
                Some(p)
            } else {
                None
            }
        } else {
            None
        };
        let in_store = local_bin.is_some();
        if !seen_pkgs.insert((entry.attr.clone(), in_store)) {
            continue;
        }
        let (_, version) = if !entry.store_path.is_empty() {
            parse_store_path_name(&entry.store_path)
        } else {
            (String::new(), String::new())
        };
        let source = if !entry.flake_ref.is_empty() {
            WhichSource::FlakeOverlay
        } else {
            WhichSource::NixIndexDb
        };
        results.push(WhichHit {
            command: cmd.to_owned(),
            package: entry.attr,
            version,
            description: String::new(),
            source,
            in_store,
            binary_path: local_bin,
            store_path: if entry.store_path.is_empty() {
                None
            } else {
                Some(entry.store_path)
            },
            output: Some(entry.output),
            flake_ref: if entry.flake_ref.is_empty() {
                None
            } else {
                Some(entry.flake_ref)
            },
        });
    }

    // 3. Legacy `nix-locate` fallback only if `comma-index.redb` had no hit
    if !used_compiled_db {
        for hit in query_nix_index_cli(cmd) {
            if seen_pkgs.insert((hit.package.clone(), false)) {
                results.push(hit);
            }
        }
    }

    // 4. Cached `crate::search` package index (fast, zero cold Nix eval!)
    if let Some(search_idx_path) = find_latest_search_index(cache_dir)
        && let Ok(content) = std::fs::read_to_string(&search_idx_path)
    {
        for hit in lookup_in_search_index(&content, cmd, 5) {
            if seen_pkgs.insert((hit.package.clone(), false)) {
                results.push(hit);
            }
        }
    }

    // 5. Known command-to-nixpkgs attr mapping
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
            output: None,
            flake_ref: None,
        });
    }

    results
}

/// Format `jix which <cmd>` hits for terminal display.
pub fn format_which_hits(cmd: &str, hits: &[WhichHit], elapsed_ms: f64, use_color: bool) -> String {
    let (bold, green, cyan, magenta, dim, yellow, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[32m", "\x1b[36m", "\x1b[35m", "\x1b[2m", "\x1b[33m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let mut out = String::new();
    if hits.is_empty() {
        let _ = writeln!(
            out,
            "{yellow}No provider found for '{cmd}'{reset} {dim}({elapsed_ms:.1} ms){reset}"
        );
        let _ = writeln!(
            out,
            "{dim}Hint: run `jix , -u` to fetch the nix-index-database + flake bin index, or `jix , {cmd}` to run it.{reset}"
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
        } else if hit.source == WhichSource::FlakeOverlay {
            format!("{magenta}[{}]{reset}", hit.source.label())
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
    if let Some(hit) = hits.iter().find(|h| {
        matches!(
            h.source,
            WhichSource::FlakeOverlay | WhichSource::NixIndexDb
        )
    }) {
        return hit.package.clone();
    }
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

// ============================================================================
// Tier 3: Zero-dependency Interactive Raw-TTY Chooser (Unix)
// ============================================================================

#[cfg(unix)]
fn pick_candidate_interactive(cmd: &str, candidates: &[WhichHit]) -> Option<usize> {
    use std::io::{Read, Write};
    use std::os::fd::AsFd;

    use nix::sys::termios::{SetArg, SpecialCharacterIndices, cfmakeraw, tcgetattr, tcsetattr};

    if candidates.is_empty() {
        return None;
    }
    let stdin = std::io::stdin();
    let mut stderr = std::io::stderr();
    if !stdin.is_terminal() || !stderr.is_terminal() {
        return Some(0);
    }

    let orig = tcgetattr(stdin.as_fd()).ok()?;
    let mut raw = orig.clone();
    cfmakeraw(&mut raw);
    raw.control_chars[SpecialCharacterIndices::VMIN as usize] = 1;
    raw.control_chars[SpecialCharacterIndices::VTIME as usize] = 0;
    if tcsetattr(stdin.as_fd(), SetArg::TCSANOW, &raw).is_err() {
        return Some(0);
    }

    let mut filter = String::new();
    let mut cursor = 0usize;
    let max_rows = 12usize;

    let result = (|| -> Option<usize> {
        let mut handle = stdin.lock();
        let mut buf = [0u8; 4];
        let _ = write!(stderr, "\x1b[?1049h\x1b[?25l");
        let _ = stderr.flush();

        loop {
            let fl = filter.to_ascii_lowercase();
            let filtered: Vec<usize> = candidates
                .iter()
                .enumerate()
                .filter(|(_, h)| {
                    fl.is_empty()
                        || h.package.to_ascii_lowercase().contains(&fl)
                        || h.version.to_ascii_lowercase().contains(&fl)
                        || h.source.label().contains(&fl)
                })
                .map(|(i, _)| i)
                .collect();
            if cursor >= filtered.len() {
                cursor = filtered.len().saturating_sub(1);
            }

            let _ = write!(stderr, "\x1b[H\x1b[2J");
            let _ = write!(
                stderr,
                "\x1b[1mjix ,\x1b[0m — choose package providing `\x1b[36m{cmd}\x1b[0m`  \x1b[2m(↑/↓ move · type filter · Enter select · Esc cancel)\x1b[0m\r\n"
            );
            let _ = write!(stderr, "Filter: {filter}_\r\n\r\n");

            if filtered.is_empty() {
                let _ = write!(stderr, "  \x1b[33m(no matches)\x1b[0m\r\n");
            } else {
                let start = cursor.saturating_sub(max_rows / 2);
                let end = (start + max_rows).min(filtered.len());
                for (row_idx, &orig_idx) in filtered[start..end].iter().enumerate() {
                    let abs_idx = start + row_idx;
                    let h = &candidates[orig_idx];
                    let sel = abs_idx == cursor;
                    let prefix = if sel { "\x1b[7m > " } else { "   " };
                    let suffix = if sel { " \x1b[0m" } else { "" };
                    let badge = if h.in_store {
                        "[in store]"
                    } else {
                        h.source.label()
                    };
                    let ver = if h.version.is_empty() {
                        String::new()
                    } else {
                        format!(" {}", h.version)
                    };
                    let _ = write!(
                        stderr,
                        "{prefix}{:<34}{:<14} {badge}{suffix}\r\n",
                        h.package, ver
                    );
                }
            }
            let _ = stderr.flush();

            let n = handle.read(&mut buf[..1]).ok()?;
            if n == 0 {
                return None;
            }
            match buf[0] {
                b'\r' | b'\n' => return filtered.get(cursor).copied(),
                3 | 4 => return None,                    // Ctrl-C / Ctrl-D
                16 => cursor = cursor.saturating_sub(1), // Ctrl-P
                14 => {
                    if cursor + 1 < filtered.len() {
                        cursor += 1;
                    }
                }
                127 | 8 => {
                    filter.pop();
                    cursor = 0;
                }
                0x1b => {
                    // Check arrow key escape sequence
                    let mut tmp = raw.clone();
                    tmp.control_chars[SpecialCharacterIndices::VMIN as usize] = 0;
                    tmp.control_chars[SpecialCharacterIndices::VTIME as usize] = 1;
                    let _ = tcsetattr(stdin.as_fd(), SetArg::TCSANOW, &tmp);
                    let m = handle.read(&mut buf[1..3]).unwrap_or(0);
                    let _ = tcsetattr(stdin.as_fd(), SetArg::TCSANOW, &raw);
                    if m == 0 {
                        return None; // Plain Esc
                    }
                    if m == 2 && buf[1] == b'[' {
                        match buf[2] {
                            b'A' => cursor = cursor.saturating_sub(1),
                            b'B' if cursor + 1 < filtered.len() => cursor += 1,
                            _ => {}
                        }
                    }
                }
                c if c.is_ascii_graphic() || c == b' ' => {
                    filter.push(c as char);
                    cursor = 0;
                }
                _ => {}
            }
        }
    })();

    let _ = write!(stderr, "\x1b[?25h\x1b[?1049l");
    let _ = stderr.flush();
    let _ = tcsetattr(stdin.as_fd(), SetArg::TCSANOW, &orig);
    result
}

#[cfg(not(unix))]
fn pick_candidate_interactive(_cmd: &str, candidates: &[WhichHit]) -> Option<usize> {
    if candidates.is_empty() { None } else { Some(0) }
}

// ============================================================================
// 4-Tier Native Comma Runner (`jix ,` / `$out/bin/,`)
// ============================================================================

/// Full-featured native comma runner (`jix ,` / `$out/bin/,`).
#[allow(clippy::too_many_arguments)]
pub fn run_comma_opts<ApplyOv, ApplyInc, ExtractDrv>(
    opts: CommaOptions,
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
    ApplyOv: Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: Fn(&mut Vm, Vec<String>),
    ExtractDrv: Fn(&mut Vm, jix_value::Value) -> Result<(String, String, Option<String>), String>,
{
    if opts.help {
        print!("{}", comma_help_text());
        return ExitCode::SUCCESS;
    }

    let cfg = JixConfig::load();
    let cache_dir = cache_root_dir(&cfg);
    let db_path = comma_db_path(&cache_dir);
    let flake = opts.flake.as_deref().unwrap_or(&cfg.comma_flake);

    if opts.update {
        if let Err(e) = update_comma_db(
            &cfg,
            flake,
            cache_db_path,
            store_override,
            cli_options,
            cli_override_inputs,
        ) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        if opts.cmd.is_none() {
            return ExitCode::SUCCESS;
        }
    }

    let Some(cmd_name) = opts.cmd.as_deref() else {
        eprint!("{}", comma_help_text());
        return ExitCode::FAILURE;
    };

    // Auto-bootstrap `comma-index.redb` on first run if missing (and not explicit `-p`)
    if opts.package.is_none() && !db_path.is_file() {
        let _ = update_comma_db(
            &cfg,
            flake,
            cache_db_path,
            store_override,
            cli_options,
            cli_override_inputs,
        );
    } else if opts.package.is_none()
        && cfg.comma_auto_update_days > 0
        && let Some(age) = comma_db_age_secs(&db_path)
        && age > cfg.comma_auto_update_days.saturating_mul(86_400)
    {
        eprintln!(
            "jix ,: index is {} days old (run `jix , -u` to refresh)",
            age / 86_400
        );
    }

    // Explicit `-p <pkg>` bypasses database lookup
    if let Some(ref explicit_pkg) = opts.package {
        return eval_build_and_exec(
            cmd_name,
            explicit_pkg,
            "out",
            flake,
            &opts.args,
            opts.empty_env,
            cache_db_path,
            store_override,
            cli_options,
            cli_override_inputs,
            include,
            show_trace,
            &apply_overrides,
            &apply_includes,
            &extract_drv_paths,
        );
    }

    // Gather all candidates across local `/nix/store`, compiled `comma-index.redb`, and fallbacks
    let hits = resolve_command_hits(cmd_name, Path::new(DEFAULT_STORE_DIR), &cache_dir, false);

    // Tier 0: Instant local `/nix/store/*/bin/<cmd>` fast path (unless user forced `-c` / `--pinned`)
    if !opts.choose && !opts.pinned {
        let sticky = load_sticky_choice(&db_path, cmd_name);
        if let Some(ref wanted) = sticky
            && let Some(hit) = hits.iter().find(|h| h.in_store && h.package == *wanted)
            && let Some(ref bp) = hit.binary_path
            && Path::new(bp).is_file()
        {
            return exec_binary(Path::new(bp), &opts.args, opts.empty_env);
        }
        if sticky.is_none() {
            for hit in hits.iter().filter(|h| h.in_store) {
                if let Some(ref bp) = hit.binary_path
                    && Path::new(bp).is_file()
                {
                    return exec_binary(Path::new(bp), &opts.args, opts.empty_env);
                }
            }
        }
    }

    // Choose candidate (sticky choice, single match, or interactive TTY picker)
    let chosen: Option<WhichHit> = if hits.is_empty() {
        None
    } else if !opts.choose
        && let Some(sticky) = load_sticky_choice(&db_path, cmd_name)
        && let Some(hit) = hits.iter().find(|h| h.package == sticky)
    {
        Some(hit.clone())
    } else if opts.choose || (hits.len() > 1 && !hits[0].in_store && hits[0].package != cmd_name) {
        if let Some(idx) = pick_candidate_interactive(cmd_name, &hits) {
            let pick = hits[idx].clone();
            let _ = save_sticky_choice(&db_path, cmd_name, &pick.package);
            Some(pick)
        } else {
            return ExitCode::FAILURE;
        }
    } else {
        Some(hits[0].clone())
    };

    if let Some(ref hit) = chosen {
        // Local store hit (e.g. chosen interactively via `-c`)
        if !opts.pinned
            && let Some(ref bp) = hit.binary_path
            && Path::new(bp).is_file()
        {
            return exec_binary(Path::new(bp), &opts.args, opts.empty_env);
        }

        // Tier 1: Zero-eval direct substitution via `nix-daemon` `wopEnsurePath (10)`!
        if !opts.pinned
            && !opts.no_substitute
            && let Some(ref sp) = hit.store_path
            && sp.starts_with("/nix/store/")
        {
            let bin_path = PathBuf::from(sp).join("bin").join(cmd_name);
            if bin_path.is_file() {
                return exec_binary(&bin_path, &opts.args, opts.empty_env);
            }
            if let Ok(mut client) = NixDaemonClient::connect_configured(store_override, &cfg) {
                eprintln!(
                    "jix ,: substituting '{}' ({}) directly...",
                    hit.package,
                    hit.source.label()
                );
                if client.ensure_path(sp, true).is_ok() && bin_path.is_file() {
                    return exec_binary(&bin_path, &opts.args, opts.empty_env);
                }
            }
        }

        // Tier 2: Evaluate & build `<flake>#<pkg>` natively via Vm + nix-daemon
        let target_flake = hit.flake_ref.as_deref().unwrap_or(flake);
        let out_name = hit.output.as_deref().unwrap_or("out");
        return eval_build_and_exec(
            cmd_name,
            &hit.package,
            out_name,
            target_flake,
            &opts.args,
            opts.empty_env,
            cache_db_path,
            store_override,
            cli_options,
            cli_override_inputs,
            include,
            show_trace,
            &apply_overrides,
            &apply_includes,
            &extract_drv_paths,
        );
    }

    // Fallback when no index hit exists: try `<flake>#<cmd>` directly
    let pkg_attr = pick_remote_package_attr(cmd_name, &hits);
    eval_build_and_exec(
        cmd_name,
        &pkg_attr,
        "out",
        flake,
        &opts.args,
        opts.empty_env,
        cache_db_path,
        store_override,
        cli_options,
        cli_override_inputs,
        include,
        show_trace,
        &apply_overrides,
        &apply_includes,
        &extract_drv_paths,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_build_and_exec<ApplyOv, ApplyInc, ExtractDrv>(
    cmd_name: &str,
    pkg_attr: &str,
    output_name: &str,
    flake: &str,
    args: &[String],
    empty_env: bool,
    cache_db_path: &Path,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    include: &[String],
    show_trace: bool,
    apply_overrides: &ApplyOv,
    apply_includes: &ApplyInc,
    extract_drv_paths: &ExtractDrv,
) -> ExitCode
where
    ApplyOv: Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: Fn(&mut Vm, Vec<String>),
    ExtractDrv: Fn(&mut Vm, jix_value::Value) -> Result<(String, String, Option<String>), String>,
{
    eprintln!("jix ,: building '{flake}#{pkg_attr}'...");

    let db = EvalCache::open(cache_db_path).ok();
    let mut vm = Vm::new();
    apply_overrides(&mut vm, store_override, cli_options, cli_override_inputs);
    if let Some(ref d) = db {
        vm.attach_l15_cache(d);
    }
    apply_includes(&mut vm, include.to_vec());

    let inst = Installable {
        flake_ref: flake.to_owned(),
        attr_path: Some(pkg_attr.to_owned()),
    };
    let val = match eval_installable(&mut vm, &inst, true) {
        Ok(v) => v,
        Err(first_err) if flake != "nixpkgs" => {
            // Fall back cleanly to upstream `nixpkgs#<pkg_attr>` if custom flake didn't expose it
            let fallback = Installable {
                flake_ref: "nixpkgs".to_owned(),
                attr_path: Some(pkg_attr.to_owned()),
            };
            match eval_installable(&mut vm, &fallback, true) {
                Ok(v) => v,
                Err(_) => {
                    diagnostics::render_error_opts(&vm, &first_err, show_trace);
                    return ExitCode::FAILURE;
                }
            }
        }
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, show_trace);
            return ExitCode::FAILURE;
        }
    };

    // If the index pointed to a non-default output (like `jq.bin`), select it when present.
    let target_val = if output_name != "out"
        && let Ok(forced) = vm.force(val)
        && let Some(aid) = forced.as_attrset()
    {
        let sym = vm.interner.intern(output_name);
        vm.heap.attrset_get(aid, sym).unwrap_or(forced)
    } else {
        val
    };

    let (drv_path, out_path, main_prog) = match extract_drv_paths(&mut vm, target_val) {
        Ok(t) => t,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(d) = db {
        vm.flush_l15_cache(&d);
    }

    let outcome = match build_derivation_with_store(
        &vm,
        &drv_path,
        output_name,
        &out_path,
        store_override,
        true,
    ) {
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
    exec_binary(&exe, args, empty_env)
}

fn exec_binary(exe: &Path, args: &[String], empty_env: bool) -> ExitCode {
    let mut cmd = Command::new(exe);
    cmd.args(args);
    if empty_env {
        let home = std::env::var("HOME").ok();
        let term = std::env::var("TERM").ok();
        cmd.env_clear();
        if let Some(h) = home {
            cmd.env("HOME", h);
        }
        if let Some(t) = term {
            cmd.env("TERM", t);
        }
        if let Some(parent) = exe.parent() {
            cmd.env("PATH", parent);
        }
    }
    match cmd.status() {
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

    #[test]
    fn nixi_frcode_parser_handles_newline_deltas_and_redb_roundtrip() {
        // Construct a valid frcode payload including:
        // - executable `/bin/pdfopen` (len 12, count_len = 0 -> delta 0)
        // - symlink `/bin/pdfclose` sharing `/bin/pdf` (len 8, delta +8)
        // - another executable `/bin/pdfclose2` sharing `/bin/pdfclose` (delta +5? let's test delta = 0x0a == '\n'!)
        // Wait: `"/bin/0123456789"` -> `"/bin/0123456789a"` has shared prefix 10 (`0x0a` == `\n`!)
        let mut payload = Vec::new();
        // Record 1: `/bin/0123456789` (delta 0)
        payload.extend_from_slice(b"123x\x00\x00/bin/0123456789\n");
        // Record 2: `/bin/01234X` sharing 10 bytes (`0x0a` == '\n'!) -> delta = +10 (0x0a)
        payload.extend_from_slice(b"/nix/store/target s\x00\x0aX\n");
        // Record 3: hidden wrapper `.wrapped` (must be skipped!) -> delta = -5 (sharing `/bin/`)
        payload.extend_from_slice(b"10x\x00\xfb.wrapped\n");
        // Record 4: package JSON -> delta = -5 (reset to 0)
        payload.extend_from_slice(
            b"p\x00\xfb{\"store_dir\":\"/nix/store\",\"hash\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"name\":\"demo-1.0\",\"origin\":{\"attr\":\"demo\",\"output\":\"bin\",\"toplevel\":true}}\n",
        );

        let (mut bins, pkgs) = parse_nixi_payload(&payload).unwrap();
        assert_eq!(pkgs, 1);
        assert!(bins.contains_key("0123456789"));
        assert!(bins.contains_key("01234X"));
        assert!(!bins.contains_key(".wrapped"));
        assert_eq!(bins["01234X"][0].attr, "demo");
        assert_eq!(bins["01234X"][0].output, "bin");
        assert_eq!(
            bins["01234X"][0].store_path,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-demo-1.0"
        );

        // Add a custom overlay candidate for the same bin and verify ranking puts overlay first!
        bins.get_mut("01234X").unwrap().push(CommaEntry {
            attr: "demo-custom".to_owned(),
            output: "out".to_owned(),
            toplevel: true,
            store_path: "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-demo-custom-2.0".to_owned(),
            flake_ref: "github:jpetrucciani/nix".to_owned(),
        });

        let tmp = std::env::temp_dir().join(format!("jix-comma-redb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let db_path = comma_db_path(&tmp);
        write_comma_db(
            &db_path,
            &mut bins,
            "x86_64-linux",
            "github:jpetrucciani/nix",
            1,
            1,
        )
        .unwrap();

        let looked = lookup_comma_db(&db_path, "01234X");
        assert_eq!(looked.len(), 2);
        assert_eq!(looked[0].attr, "demo-custom");
        assert_eq!(looked[0].flake_ref, "github:jpetrucciani/nix");
        assert_eq!(looked[1].attr, "demo");

        // Sticky choice survives DB lookup & updates
        assert_eq!(load_sticky_choice(&db_path, "01234X"), None);
        save_sticky_choice(&db_path, "01234X", "demo").unwrap();
        assert_eq!(
            load_sticky_choice(&db_path, "01234X").as_deref(),
            Some("demo")
        );

        // Re-writing the bin index preserves sticky choices!
        write_comma_db(
            &db_path,
            &mut bins,
            "x86_64-linux",
            "github:jpetrucciani/nix",
            1,
            1,
        )
        .unwrap();
        assert_eq!(
            load_sticky_choice(&db_path, "01234X").as_deref(),
            Some("demo")
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parse_comma_argv_stops_flags_at_first_command() {
        let args: Vec<String> = ["-c", "--flake", "jpkgs", "jq", "-u", "-r", ".version"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let opts = parse_comma_argv(&args).unwrap();
        assert!(opts.choose);
        assert!(!opts.update, "-u after `jq` must go to `jq`, not comma!");
        assert_eq!(opts.flake.as_deref(), Some("jpkgs"));
        assert_eq!(opts.cmd.as_deref(), Some("jq"));
        assert_eq!(opts.args, vec!["-u", "-r", ".version"]);

        let upd: Vec<String> = ["-u"].into_iter().map(str::to_owned).collect();
        let opts_u = parse_comma_argv(&upd).unwrap();
        assert!(opts_u.update);
        assert!(opts_u.cmd.is_none());

        let pkg: Vec<String> = ["-p", "ripgrep", "--empty", "rg", "--version"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let opts_p = parse_comma_argv(&pkg).unwrap();
        assert_eq!(opts_p.package.as_deref(), Some("ripgrep"));
        assert!(opts_p.empty_env);
        assert_eq!(opts_p.cmd.as_deref(), Some("rg"));
        assert_eq!(opts_p.args, vec!["--version"]);
    }
}
