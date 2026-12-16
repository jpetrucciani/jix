//! Sub-15ms package search (`jix search <query>`) backed by a persistent cache index.
//!
//! - Lazily builds a compact TSV search index `(attr, pname, version, description)` keyed by
//!   the locked nixpkgs/flake store path (or local `flake.lock` fingerprint) in the jix cache dir.
//! - Zero-allocation ASCII case-insensitive token + fuzzy subsequence scoring over the mmap/loaded
//!   index buffer so warm searches across tens of thousands of packages complete in a few ms.
//! - Annotates top hits with local `/nix/store` presence (`in_store` / `store_path`).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use jix_cache::EvalCache;
use jix_syntax::Span;
use jix_value::Value;
use jix_vm::{JixConfig, Vm, detect_current_system, eval_flake, resolve_flake_source};
use serde::{Deserialize, Serialize};

use crate::closure_diff;

const INDEX_MAGIC: &str = "# jix-search-index v1";

/// Non-package top-level attributes in nixpkgs / flakes that should be skipped during indexing.
const SKIP_TOP_LEVEL_ATTRS: &[&str] = &[
    "__splicedPackages",
    "appendOverlays",
    "applyPatches",
    "buildPackages",
    "callPackage",
    "config",
    "extend",
    "hostPlatform",
    "lib",
    "newScope",
    "overlays",
    "override",
    "pkgs",
    "pkgsCross",
    "pkgsMusl",
    "pkgsStatic",
    "pkgsi686Linux",
    "recurseForDerivations",
    "stdenv",
    "system",
    "targetPackages",
    "targetPlatform",
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchEntry {
    pub attr: String,
    pub pname: String,
    pub version: String,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchHit {
    pub attr: String,
    pub pname: String,
    pub version: String,
    pub description: String,
    pub score: i64,
    pub in_store: bool,
    pub store_path: Option<String>,
}

/// Deterministic 64-bit FNV-1a hex digest for cache index filenames.
fn fnv1a_hex(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// Compute the persistent index file path inside `<cache_dir>/search/` keyed by the resolved
/// flake store path (and `flake.lock` contents when mutable), plus system architecture.
pub fn compute_index_path(cache_dir: &Path, resolved_store_path: &Path, system: &str) -> PathBuf {
    let mut key_material = format!("{}|{system}", resolved_store_path.display());
    if !resolved_store_path.starts_with("/nix/store") {
        let lock_path = resolved_store_path.join("flake.lock");
        if let Ok(lock_bytes) = std::fs::read(&lock_path) {
            key_material.push('|');
            key_material.push_str(&fnv1a_hex(&lock_bytes));
        } else if let Ok(flake_bytes) = std::fs::read(resolved_store_path.join("flake.nix")) {
            key_material.push('|');
            key_material.push_str(&fnv1a_hex(&flake_bytes));
        }
    }
    let digest = fnv1a_hex(key_material.as_bytes());
    cache_dir.join("search").join(format!("index-{digest}.tsv"))
}

fn sanitize_field(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\t' | '\n' | '\r' => ' ',
            other => other,
        })
        .collect::<String>()
        .trim()
        .to_owned()
}

/// Serialize search entries into our compact line-oriented TSV index format.
pub fn serialize_index(meta_comment: &str, entries: &[SearchEntry]) -> String {
    let mut out = String::with_capacity(entries.len() * 80 + 128);
    let _ = writeln!(out, "{INDEX_MAGIC} | {}", sanitize_field(meta_comment));
    for e in entries {
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}",
            sanitize_field(&e.attr),
            sanitize_field(&e.pname),
            sanitize_field(&e.version),
            sanitize_field(&e.description),
        );
    }
    out
}

/// Parse a serialized TSV search index back into `Vec<SearchEntry>`.
#[cfg(test)]
pub fn parse_index(content: &str) -> Vec<SearchEntry> {
    let mut entries = Vec::new();
    for line in content.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(4, '\t');
        let Some(attr) = parts.next() else { continue };
        let pname = parts.next().unwrap_or("");
        let version = parts.next().unwrap_or("");
        let description = parts.next().unwrap_or("");
        if !attr.is_empty() {
            entries.push(SearchEntry {
                attr: attr.to_owned(),
                pname: pname.to_owned(),
                version: version.to_owned(),
                description: description.to_owned(),
            });
        }
    }
    entries
}

/// Zero-allocation ASCII case-insensitive substring search (`needle_lower` must be lowercase).
#[inline]
fn find_ascii_ci(haystack: &str, needle_lower: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() {
        return Some(0);
    }
    if n.len() > h.len() {
        return None;
    }
    let first = n[0];
    let limit = h.len() - n.len();
    let mut i = 0;
    while i <= limit {
        if h[i].to_ascii_lowercase() == first {
            let mut matched = true;
            let mut j = 1;
            while j < n.len() {
                if h[i + j].to_ascii_lowercase() != n[j] {
                    matched = false;
                    break;
                }
                j += 1;
            }
            if matched {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

#[inline]
fn is_boundary_before(haystack: &str, pos: usize) -> bool {
    if pos == 0 {
        return true;
    }
    matches!(
        haystack.as_bytes()[pos - 1],
        b'-' | b'_' | b'.' | b'/' | b' '
    )
}

/// Zero-allocation ASCII case-insensitive fuzzy subsequence scorer.
/// Returns `Some(score)` if every byte in `needle_lower` appears in order in `haystack`.
#[inline]
fn fuzzy_subseq_score_ci(haystack: &str, needle_lower: &str) -> Option<i64> {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return None;
    }
    let mut ni = 0usize;
    let mut score = 60i64;
    let mut first_match = 0usize;
    let mut prev_match: Option<usize> = None;

    for (hi, &hb) in h.iter().enumerate() {
        if hb.to_ascii_lowercase() == n[ni] {
            if let Some(prev) = prev_match {
                if hi == prev + 1 {
                    score += 14; // consecutive characters bonus
                } else {
                    score -= ((hi - prev - 1) * 3) as i64;
                }
            } else {
                first_match = hi;
                // First match near the beginning gets a bonus
                score += (16usize.saturating_sub(hi.min(16))) as i64;
            }
            if is_boundary_before(haystack, hi) {
                score += 10;
            }
            prev_match = Some(hi);
            ni += 1;
            if ni == n.len() {
                // Penalize loose matches spanning a long haystack
                let span = hi.saturating_sub(first_match) + 1;
                let extra_chars = span.saturating_sub(n.len());
                score -= (extra_chars * 2) as i64;
                return Some(score.max(10));
            }
        }
    }
    None
}

/// Score a single candidate `(attr, pname, description)` against a lowercase query and its
/// whitespace-split tokens. Returns `None` if any query token fails to match.
pub fn score_candidate(
    query_lower: &str,
    tokens: &[&str],
    attr: &str,
    pname: &str,
    description: &str,
) -> Option<i64> {
    if tokens.is_empty() {
        return None;
    }

    let mut total_score: i64 = 0;

    // Whole-query bonuses on attr / pname
    if attr.eq_ignore_ascii_case(query_lower) || pname.eq_ignore_ascii_case(query_lower) {
        total_score += 1000;
    } else if attr.len() >= query_lower.len()
        && attr.is_char_boundary(query_lower.len())
        && attr[..query_lower.len()].eq_ignore_ascii_case(query_lower)
    {
        total_score += 520;
    } else if pname.len() >= query_lower.len()
        && pname.is_char_boundary(query_lower.len())
        && pname[..query_lower.len()].eq_ignore_ascii_case(query_lower)
    {
        total_score += 500;
    }

    // Every token must match at least one field (name/attr substring, name/attr fuzzy, or desc)
    for &tok in tokens {
        let mut best_tok = 0i64;

        if attr.eq_ignore_ascii_case(tok) || pname.eq_ignore_ascii_case(tok) {
            best_tok = best_tok.max(400);
        } else if let Some(pos) = find_ascii_ci(attr, tok) {
            let bonus = if pos == 0 {
                260
            } else if is_boundary_before(attr, pos) {
                210
            } else {
                140
            };
            best_tok = best_tok.max(bonus);
        } else if let Some(pos) = find_ascii_ci(pname, tok) {
            let bonus = if pos == 0 {
                250
            } else if is_boundary_before(pname, pos) {
                200
            } else {
                130
            };
            best_tok = best_tok.max(bonus);
        }

        if let Some(pos) = find_ascii_ci(description, tok) {
            let desc_bonus = if is_boundary_before(description, pos) {
                65
            } else {
                40
            };
            // Combine if name already matched, or use description as the match.
            if best_tok > 0 {
                best_tok += desc_bonus / 2;
            } else {
                best_tok = desc_bonus;
            }
        }

        // Fall back to fuzzy subsequence match on attr / pname (only for tokens >= 2 chars)
        if best_tok == 0 && tok.len() >= 2 {
            if let Some(fscore) = fuzzy_subseq_score_ci(attr, tok) {
                best_tok = best_tok.max(fscore);
            }
            if let Some(fscore) = fuzzy_subseq_score_ci(pname, tok) {
                best_tok = best_tok.max(fscore);
            }
        }

        if best_tok == 0 {
            return None;
        }
        total_score += best_tok;
    }

    // Slight tie-breaker favoring concise attribute names (e.g. `ripgrep` over `vimPlugins.ripgrep`)
    let len_penalty = (attr.len().min(60) as i64) / 2;
    Some(total_score - len_penalty)
}

/// Search an in-memory TSV index buffer with zero allocations for non-matching lines.
/// Returns `(top_hits, total_indexed_packages)`.
pub fn search_index_content(content: &str, query: &str, limit: usize) -> (Vec<SearchHit>, usize) {
    let query_lower = query.trim().to_ascii_lowercase();
    let tokens: Vec<&str> = query_lower.split_whitespace().collect();
    if tokens.is_empty() || limit == 0 {
        let total = content
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .count();
        return (Vec::new(), total);
    }

    let mut total = 0usize;
    let mut matches: Vec<(i64, &str, &str, &str, &str)> = Vec::new();

    for line in content.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        total += 1;
        let mut parts = line.splitn(4, '\t');
        let Some(attr) = parts.next() else { continue };
        let pname = parts.next().unwrap_or("");
        let version = parts.next().unwrap_or("");
        let description = parts.next().unwrap_or("");

        if let Some(score) = score_candidate(&query_lower, &tokens, attr, pname, description) {
            matches.push((score, attr, pname, version, description));
        }
    }

    // Sort descending by score, then ascending by attr name for deterministic output.
    matches.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    matches.truncate(limit);

    let hits = matches
        .into_iter()
        .map(|(score, attr, pname, version, description)| SearchHit {
            attr: attr.to_owned(),
            pname: pname.to_owned(),
            version: version.to_owned(),
            description: description.to_owned(),
            score,
            in_store: false,
            store_path: None,
        })
        .collect();

    (hits, total)
}

/// Check local `/nix/store` presence for the top search hits in a single directory pass.
pub fn annotate_local_store_hits(hits: &mut [SearchHit], store_dir: &Path) {
    if hits.is_empty() || !store_dir.is_dir() {
        return;
    }

    // Build lookup maps: exact `<pname>-<version>` -> indices, and `<pname>` -> indices (when version empty)
    let mut exact_targets: HashMap<String, Vec<usize>> = HashMap::new();
    let mut name_only_targets: HashMap<String, Vec<usize>> = HashMap::new();

    for (idx, hit) in hits.iter().enumerate() {
        let base_name = if !hit.pname.is_empty() {
            hit.pname.as_str()
        } else {
            hit.attr.rsplit('.').next().unwrap_or(&hit.attr)
        };
        if !hit.version.is_empty() {
            let key = format!("{base_name}-{}", hit.version);
            exact_targets.entry(key).or_default().push(idx);
        } else {
            name_only_targets
                .entry(base_name.to_owned())
                .or_default()
                .push(idx);
        }
    }

    let Ok(rd) = std::fs::read_dir(store_dir) else {
        return;
    };
    for entry in rd.flatten() {
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else {
            continue;
        };
        if name_str.ends_with(".drv") || name_str.ends_with(".lock") {
            continue;
        }
        // Strip `<32-char-nixbase32-hash>-` prefix
        if name_str.len() <= 33 || name_str.as_bytes()[32] != b'-' {
            continue;
        }
        let suffix = &name_str[33..];

        // Exact `<pname>-<version>` match (or multi-output `<pname>-<version>-bin` / `-lib`)
        if let Some(indices) = exact_targets.get(suffix) {
            let full_path = store_dir.join(name_str).to_string_lossy().into_owned();
            for &i in indices {
                hits[i].in_store = true;
                hits[i].store_path = Some(full_path.clone());
            }
            continue;
        }
        if let Some((prefix, _out_suffix)) = suffix.rsplit_once('-')
            && let Some(indices) = exact_targets.get(prefix)
        {
            let full_path = store_dir.join(name_str).to_string_lossy().into_owned();
            for &i in indices {
                if !hits[i].in_store {
                    hits[i].in_store = true;
                    hits[i].store_path = Some(full_path.clone());
                }
            }
            continue;
        }
        if let Some(indices) = name_only_targets.get(suffix) {
            let full_path = store_dir.join(name_str).to_string_lossy().into_owned();
            for &i in indices {
                hits[i].in_store = true;
                hits[i].store_path = Some(full_path.clone());
            }
        }
    }
}

/// Extract a plain string attribute from an attrset, tolerating evaluation errors.
fn try_get_string_attr(vm: &mut Vm, aid: jix_value::AttrSetId, key: &str) -> Option<String> {
    let sym = vm.interner.intern(key);
    let val = vm.heap.attrset_get(aid, sym)?;
    let forced = vm.force(val).ok()?;
    let (sid, _) = vm.heap.get_string(forced, &vm.interner)?;
    Some(vm.interner.resolve(sid).to_owned())
}

/// Extract `(pname, version, description)` from a derivation attrset value.
fn extract_package_entry(vm: &mut Vm, attr: &str, val: Value) -> Option<SearchEntry> {
    let forced = vm.force(val).ok()?;
    let aid = forced.as_attrset()?;

    // Verify this attrset looks like a derivation (`type == "derivation"` or has `name`/`pname`).
    let is_drv = try_get_string_attr(vm, aid, "type").as_deref() == Some("derivation");
    let raw_pname = try_get_string_attr(vm, aid, "pname");
    let raw_version = try_get_string_attr(vm, aid, "version");
    let raw_name = if raw_pname.is_none() || raw_version.is_none() {
        try_get_string_attr(vm, aid, "name")
    } else {
        None
    };

    if !is_drv && raw_pname.is_none() && raw_name.is_none() {
        return None;
    }

    let (pname, version) = match (raw_pname, raw_version, raw_name) {
        (Some(p), Some(v), _) => (p, v),
        (Some(p), None, Some(n)) => {
            let (_, v) = closure_diff::parse_store_path_name(&n);
            (p, v)
        }
        (Some(p), None, None) => (p, String::new()),
        (None, Some(v), Some(n)) => {
            let (p, _) = closure_diff::parse_store_path_name(&n);
            (p, v)
        }
        (None, None, Some(n)) => closure_diff::parse_store_path_name(&n),
        (None, Some(v), None) => (attr.to_owned(), v),
        (None, None, None) => (attr.to_owned(), String::new()),
    };

    // Extract `meta.description` (silently skip if `meta` is missing or throws)
    let mut description = String::new();
    let meta_sym = vm.interner.intern("meta");
    if let Some(meta_v) = vm.heap.attrset_get(aid, meta_sym)
        && let Ok(meta_forced) = vm.force(meta_v)
        && let Some(meta_aid) = meta_forced.as_attrset()
        && let Some(desc) = try_get_string_attr(vm, meta_aid, "description")
    {
        description = desc;
    }

    Some(SearchEntry {
        attr: attr.to_owned(),
        pname,
        version,
        description,
    })
}

/// Index all derivations in a package attrset (e.g. `packages.<sys>` or `legacyPackages.<sys>`).
fn collect_entries_from_attrset(
    vm: &mut Vm,
    pkg_set: Value,
    seen: &mut HashSet<String>,
    out: &mut Vec<SearchEntry>,
) {
    let Ok(forced) = vm.force(pkg_set) else {
        return;
    };
    let Some(aid) = forced.as_attrset() else {
        return;
    };
    let pairs: Vec<(String, Value)> = vm
        .heap
        .attrset_keys(aid)
        .iter()
        .zip(vm.heap.attrset_values(aid).iter())
        .map(|(&k, &v)| (vm.interner.resolve(k).to_owned(), v))
        .collect();

    for (key, val) in pairs {
        if key.starts_with('_') || SKIP_TOP_LEVEL_ATTRS.contains(&key.as_str()) {
            continue;
        }
        if !seen.insert(key.clone()) {
            continue;
        }
        if let Some(entry) = extract_package_entry(vm, &key, val) {
            out.push(entry);
        }
    }
}

/// Select a dotted path of attribute names from `root`.
fn select_path(vm: &mut Vm, mut cur: Value, segs: &[&str]) -> Option<Value> {
    for &seg in segs {
        let forced = vm.force(cur).ok()?;
        let aid = forced.as_attrset()?;
        let sym = vm.interner.intern(seg);
        cur = vm.heap.attrset_get(aid, sym)?;
    }
    Some(cur)
}

/// Build the package search index for `flake_ref` and write it atomically to `index_path`.
#[allow(clippy::too_many_arguments)]
fn build_and_save_index<ApplyOv, ApplyInc>(
    flake_ref: &str,
    system: &str,
    index_path: &Path,
    cache_db_path: &Path,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    include: &[String],
    apply_overrides: ApplyOv,
    apply_includes: ApplyInc,
) -> Result<String, String>
where
    ApplyOv: FnOnce(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: FnOnce(&mut Vm, Vec<String>),
{
    let t0 = Instant::now();
    eprintln!("jix search: building package index for '{flake_ref}' ({system})...");

    let db = EvalCache::open(cache_db_path).ok();
    let mut vm = Vm::new();
    apply_overrides(&mut vm, store_override, cli_options, cli_override_inputs);
    if let Some(ref d) = db {
        vm.attach_l15_cache(d);
    }
    apply_includes(&mut vm, include.to_vec());

    let flake_val =
        eval_flake(&mut vm, flake_ref, Span::default(), 0).map_err(|e| e.to_string())?;

    let mut seen = HashSet::new();
    let mut entries = Vec::new();

    if let Some(pkgs) = select_path(&mut vm, flake_val, &["packages", system]) {
        collect_entries_from_attrset(&mut vm, pkgs, &mut seen, &mut entries);
    }
    if let Some(legacy) = select_path(&mut vm, flake_val, &["legacyPackages", system]) {
        collect_entries_from_attrset(&mut vm, legacy, &mut seen, &mut entries);
    }

    if let Some(d) = db {
        vm.flush_l15_cache(&d);
    }
    std::mem::forget(vm);

    entries.sort_by(|a, b| a.attr.cmp(&b.attr));
    let meta = format!("flake={flake_ref} system={system} count={}", entries.len());
    let serialized = serialize_index(&meta, &entries);

    if let Some(parent) = index_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp_path = index_path.with_extension(format!("tsv.tmp.{}", std::process::id()));
    if std::fs::write(&tmp_path, &serialized).is_ok() {
        let _ = std::fs::rename(&tmp_path, index_path);
    }

    eprintln!(
        "jix search: indexed {} packages in {:.0}ms (cached at {})",
        entries.len(),
        t0.elapsed().as_secs_f64() * 1000.0,
        index_path.display()
    );
    Ok(serialized)
}

/// Format search hits for human-readable terminal display.
pub fn format_search_hits(
    hits: &[SearchHit],
    flake_ref: &str,
    total_indexed: usize,
    elapsed_ms: f64,
    use_color: bool,
) -> String {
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
            "No packages matching query in '{flake_ref}' ({total_indexed} indexed, {elapsed_ms:.1}ms)."
        );
        return out;
    }

    for hit in hits {
        let ver_part = if hit.version.is_empty() {
            String::new()
        } else {
            format!(" {dim}({}){reset}", hit.version)
        };
        let store_badge = if hit.in_store {
            format!(" {green}[in /nix/store]{reset}")
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "{bold}{cyan}{flake_ref}#{}{reset}{ver_part}{store_badge}",
            hit.attr
        );
        if !hit.description.is_empty() {
            let _ = writeln!(out, "  {}", hit.description);
        }
    }
    let _ = writeln!(
        out,
        "{dim}Showing {} hit(s) out of {total_indexed} indexed packages in {yellow}{elapsed_ms:.2}ms{reset}",
        hits.len()
    );
    out
}

/// Zero-VM fast path for resolving local flake paths (`.`, `./...`, `/...`, `path:...`)
/// and default `nixpkgs` (`cfg.default_nixpkgs` or `NIX_PATH`) so warm searches avoid
/// initializing a `Vm` altogether.
fn fast_resolve_flake_path(flake_ref: &str, cfg: &JixConfig) -> Option<PathBuf> {
    let trimmed = flake_ref.trim();
    let (base_ref, _) = trimmed.split_once('?').unwrap_or((trimmed, ""));
    if let Some(rest) = base_ref.strip_prefix("path:") {
        return Path::new(rest).canonicalize().ok();
    }
    if base_ref == "."
        || base_ref == ".."
        || base_ref.starts_with("./")
        || base_ref.starts_with("../")
        || base_ref.starts_with('/')
    {
        return Path::new(base_ref).canonicalize().ok();
    }
    if base_ref == "nixpkgs" {
        if let Some(ref p) = cfg.default_nixpkgs
            && p.exists()
        {
            return Some(p.clone());
        }
        if let Ok(nix_path) = std::env::var("NIX_PATH") {
            for entry in nix_path.split(':') {
                if let Some(val) = entry.strip_prefix("nixpkgs=") {
                    let p = PathBuf::from(val);
                    if p.exists() {
                        return Some(p);
                    }
                }
            }
        }
        for entry in &cfg.nix_path {
            if let Some(val) = entry.strip_prefix("nixpkgs=") {
                let p = PathBuf::from(val);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Entry point for `jix search [query] [--flake <ref>] [--limit <N>] [--json] [--refresh] [--tui]`.
#[allow(clippy::too_many_arguments)]
pub fn run_search<ApplyOv, ApplyInc>(
    query: &str,
    flake_ref: &str,
    limit: usize,
    json: bool,
    refresh: bool,
    tui: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    include: &[String],
    apply_overrides: ApplyOv,
    apply_includes: ApplyInc,
) -> ExitCode
where
    ApplyOv: FnOnce(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: FnOnce(&mut Vm, Vec<String>),
{
    let t0 = Instant::now();
    let cfg = JixConfig::load();
    let cache_dir = cfg.cache_dir.clone().unwrap_or_else(|| {
        EvalCache::default_path()
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("/tmp/jix-cache"))
    });
    let cache_db_path = cache_dir.join("eval.redb");
    let system = cfg.system.clone().unwrap_or_else(detect_current_system);

    // Resolve flake store path cheaply without evaluating the flake (zero-VM fast path first!)
    let resolved_path = if let Some(p) = fast_resolve_flake_path(flake_ref, &cfg) {
        p
    } else {
        let mut probe_vm = Vm::new();
        let res = match resolve_flake_source(&mut probe_vm, flake_ref, Span::default(), 0) {
            Ok(info) => info.path,
            Err(e) => {
                eprintln!("error: failed to resolve flake '{flake_ref}': {e}");
                return ExitCode::FAILURE;
            }
        };
        drop(probe_vm);
        res
    };

    let index_path = compute_index_path(&cache_dir, &resolved_path, &system);

    let content = if !refresh && index_path.is_file() {
        match std::fs::read_to_string(&index_path) {
            Ok(c) if c.starts_with(INDEX_MAGIC) => c,
            _ => match build_and_save_index(
                flake_ref,
                &system,
                &index_path,
                &cache_db_path,
                store_override,
                cli_options,
                cli_override_inputs,
                include,
                apply_overrides,
                apply_includes,
            ) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            },
        }
    } else {
        match build_and_save_index(
            flake_ref,
            &system,
            &index_path,
            &cache_db_path,
            store_override,
            cli_options,
            cli_override_inputs,
            include,
            apply_overrides,
            apply_includes,
        ) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    if tui && !json {
        match crate::tui_views::run_search_tui(
            flake_ref.to_owned(),
            content.clone(),
            query.to_owned(),
        ) {
            Ok(Some(crate::tui_views::SearchTuiAction::Quit))
            | Ok(Some(crate::tui_views::SearchTuiAction::Continue)) => return ExitCode::SUCCESS,
            Ok(Some(crate::tui_views::SearchTuiAction::PrintPackage(hit))) => {
                let use_color = std::io::stdout().is_terminal();
                print!(
                    "{}",
                    format_search_hits(
                        &[hit],
                        flake_ref,
                        1,
                        t0.elapsed().as_secs_f64() * 1000.0,
                        use_color
                    )
                );
                return ExitCode::SUCCESS;
            }
            Ok(Some(crate::tui_views::SearchTuiAction::RunPackage(spec))) => {
                let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("jix"));
                return match std::process::Command::new(exe)
                    .args(["run", &spec])
                    .status()
                {
                    Ok(st) if st.success() => ExitCode::SUCCESS,
                    Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
                    Err(e) => {
                        eprintln!("error launching `jix run {spec}`: {e}");
                        ExitCode::FAILURE
                    }
                };
            }
            Ok(Some(crate::tui_views::SearchTuiAction::ShellPackage(spec))) => {
                let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("jix"));
                return match std::process::Command::new(exe)
                    .args(["shell", &spec])
                    .status()
                {
                    Ok(st) if st.success() => ExitCode::SUCCESS,
                    Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
                    Err(e) => {
                        eprintln!("error launching `jix shell {spec}`: {e}");
                        ExitCode::FAILURE
                    }
                };
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("error running search TUI: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if query.trim().is_empty() {
        eprintln!("error: provide a search query to `jix search <query>` (or pass `--tui`)");
        return ExitCode::FAILURE;
    }

    let (mut hits, total_indexed) = search_index_content(&content, query, limit);
    annotate_local_store_hits(&mut hits, Path::new("/nix/store"));
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if json {
        match serde_json::to_string_pretty(&hits) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: failed to serialize search results: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let use_color = std::io::stdout().is_terminal();
        print!(
            "{}",
            format_search_hits(&hits, flake_ref, total_indexed, elapsed_ms, use_color)
        );
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_serialize_and_parse_roundtrip() {
        let entries = vec![
            SearchEntry {
                attr: "ripgrep".to_owned(),
                pname: "ripgrep".to_owned(),
                version: "14.1.0".to_owned(),
                description: "Utility that combines\tusability with\nfast search".to_owned(),
            },
            SearchEntry {
                attr: "fd".to_owned(),
                pname: "fd".to_owned(),
                version: "10.2.0".to_owned(),
                description: "Simple, fast and user-friendly alternative to find".to_owned(),
            },
        ];

        let tsv = serialize_index("flake=nixpkgs system=x86_64-linux", &entries);
        assert!(tsv.starts_with(INDEX_MAGIC));
        let parsed = parse_index(&tsv);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].attr, "ripgrep");
        assert_eq!(parsed[0].version, "14.1.0");
        assert_eq!(
            parsed[0].description,
            "Utility that combines usability with fast search"
        );
        assert_eq!(parsed[1], entries[1]);
    }

    #[test]
    fn scoring_ranks_exact_over_prefix_over_fuzzy_and_description() {
        let entries = vec![
            SearchEntry {
                attr: "ripgrep".to_owned(),
                pname: "ripgrep".to_owned(),
                version: "14.1.0".to_owned(),
                description: "Recursively searches directories for a regex pattern".to_owned(),
            },
            SearchEntry {
                attr: "ripgrep-all".to_owned(),
                pname: "ripgrep-all".to_owned(),
                version: "0.10.6".to_owned(),
                description: "ripgrep, but also search in PDFs and E-Books".to_owned(),
            },
            SearchEntry {
                attr: "rust-pet-grep".to_owned(),
                pname: "rust-pet-grep".to_owned(),
                version: "1.0.0".to_owned(),
                description: "Toy tool".to_owned(),
            },
            SearchEntry {
                attr: "bat".to_owned(),
                pname: "bat".to_owned(),
                version: "0.24.0".to_owned(),
                description: "Cat clone with syntax highlighting and git integration".to_owned(),
            },
        ];
        let tsv = serialize_index("test", &entries);

        // Exact query should rank `ripgrep` #1, `ripgrep-all` #2
        let (hits, total) = search_index_content(&tsv, "ripgrep", 10);
        assert_eq!(total, 4);
        assert!(hits.len() >= 2);
        assert_eq!(hits[0].attr, "ripgrep");
        assert_eq!(hits[1].attr, "ripgrep-all");
        assert!(hits[0].score > hits[1].score);

        // Multi-token description query
        let (hits, _) = search_index_content(&tsv, "syntax highlighting", 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].attr, "bat");

        // Fuzzy query `rgp` matches `ripgrep`
        let (hits, _) = search_index_content(&tsv, "rgp", 10);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].attr, "ripgrep");
    }

    #[test]
    fn annotate_local_store_hits_detects_present_packages() {
        let tmp = std::env::temp_dir().join(format!("jix-search-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let fake_store_entry = tmp.join("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-ripgrep-14.1.0");
        std::fs::create_dir_all(&fake_store_entry).unwrap();
        // `.drv` should be ignored
        let fake_drv = tmp.join("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-fd-10.2.0.drv");
        std::fs::write(&fake_drv, "").unwrap();

        let mut hits = vec![
            SearchHit {
                attr: "ripgrep".to_owned(),
                pname: "ripgrep".to_owned(),
                version: "14.1.0".to_owned(),
                description: String::new(),
                score: 1000,
                in_store: false,
                store_path: None,
            },
            SearchHit {
                attr: "fd".to_owned(),
                pname: "fd".to_owned(),
                version: "10.2.0".to_owned(),
                description: String::new(),
                score: 900,
                in_store: false,
                store_path: None,
            },
        ];

        annotate_local_store_hits(&mut hits, &tmp);
        assert!(hits[0].in_store);
        assert_eq!(
            hits[0].store_path.as_deref(),
            Some(fake_store_entry.to_string_lossy().as_ref())
        );
        assert!(!hits[1].in_store);
        assert_eq!(hits[1].store_path, None);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn compute_index_path_changes_when_store_or_system_changes() {
        let cache = Path::new("/tmp/jix-cache");
        let p1 = compute_index_path(cache, Path::new("/nix/store/aaa-source"), "x86_64-linux");
        let p2 = compute_index_path(cache, Path::new("/nix/store/bbb-source"), "x86_64-linux");
        let p3 = compute_index_path(cache, Path::new("/nix/store/aaa-source"), "aarch64-linux");
        assert_ne!(p1, p2);
        assert_ne!(p1, p3);
        assert!(p1.starts_with(cache.join("search")));
    }
}
