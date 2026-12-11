//! Closure package version differ (`jix diff-closures`, `nvd`/`dix`-style).
//!
//! Compares two Nix store paths, symlinks (e.g. `/run/current-system`), `.drv` paths,
//! `.nix` files, or flake installables:
//! - Queries full runtime closures natively via `nix-daemon` (`wopQueryPathInfo` BFS over
//!   references with exact unpacked NAR sizes), with fallback to `nix-store -qR` or `.drv`
//!   DAG inspection for unrealized derivations.
//! - Parses `/nix/store/<32-char-hash>-<pname>-<version>` into `(pname, version)`.
//! - Groups packages into Added (`[A]`), Removed (`[R]`), Upgraded (`[U]`), Downgraded (`[D]`),
//!   and Changed (`[C]`), plus package count and unpacked size deltas.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use jix_vm::{JixConfig, NixDaemonClient, Vm, collect_drv_closure, load_drv};
use serde::Serialize;

pub const DEFAULT_SYSTEM_PATH: &str = "/run/current-system";

const KNOWN_OUTPUT_SUFFIXES: &[&str] = &[
    "bin", "dev", "doc", "info", "lib", "man", "out", "static", "debug",
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ClosureEntry {
    pub store_path: String,
    pub nar_size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ChangeKind {
    Added,
    Removed,
    Upgraded,
    Downgraded,
    Changed,
}

impl ChangeKind {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Added => "[A]",
            Self::Removed => "[R]",
            Self::Upgraded => "[U]",
            Self::Downgraded => "[D]",
            Self::Changed => "[C]",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PackageChange {
    pub kind: ChangeKind,
    pub pname: String,
    pub old_versions: Vec<String>,
    pub new_versions: Vec<String>,
    pub size_delta_bytes: i64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ClosureDiffReport {
    pub from_label: String,
    pub to_label: String,
    pub added: Vec<PackageChange>,
    pub removed: Vec<PackageChange>,
    pub changed: Vec<PackageChange>,
    pub old_path_count: usize,
    pub new_path_count: usize,
    pub old_package_count: usize,
    pub new_package_count: usize,
    pub rebuilt_same_version: usize,
    pub old_total_bytes: u64,
    pub new_total_bytes: u64,
    pub size_delta_bytes: i64,
}

impl ClosureDiffReport {
    pub fn has_version_changes(&self) -> bool {
        !self.added.is_empty() || !self.removed.is_empty() || !self.changed.is_empty()
    }
}

/// Parse `/nix/store/<32-char-hash>-<pname>-<version>` into `(pname, version)`.
///
/// Strips known multi-output suffixes (`-bin`, `-dev`, `-lib`, `-man`, `-doc`, etc.) from the
/// version portion so multiple outputs of the same package group cleanly under one entry.
pub fn parse_store_path_name(store_path: &str) -> (String, String) {
    let trimmed = store_path.trim().trim_end_matches('/');
    let base = trimmed.rsplit('/').next().unwrap_or(trimmed);
    let without_hash = if base.len() > 33 && base.as_bytes()[32] == b'-' {
        &base[33..]
    } else {
        base
    };
    let name = without_hash.strip_suffix(".drv").unwrap_or(without_hash);

    let bytes = name.as_bytes();
    for i in 1..bytes.len().saturating_sub(1) {
        if bytes[i] == b'-' && bytes[i + 1].is_ascii_digit() {
            let pname = &name[..i];
            let raw_ver = &name[i + 1..];
            let version = strip_output_suffix(raw_ver);
            return (pname.to_owned(), version.to_owned());
        }
    }

    (name.to_owned(), String::new())
}

fn strip_output_suffix(version: &str) -> &str {
    if let Some((prefix, suffix)) = version.rsplit_once('-')
        && !prefix.is_empty()
        && KNOWN_OUTPUT_SUFFIXES.contains(&suffix)
    {
        return prefix;
    }
    version
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum VerToken<'a> {
    Num(&'a str),
    Text(&'a str),
}

fn tokenize_version(s: &str) -> Vec<VerToken<'_>> {
    let mut tokens = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b'.' | b'-' | b'_' | b'+') {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            tokens.push(VerToken::Num(&s[start..i]));
        } else {
            let start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_digit()
                && !matches!(bytes[i], b'.' | b'-' | b'_' | b'+')
            {
                i += 1;
            }
            tokens.push(VerToken::Text(&s[start..i]));
        }
    }
    tokens
}

fn prerelease_rank(s: &str) -> Option<u8> {
    if s.eq_ignore_ascii_case("alpha") {
        Some(1)
    } else if s.eq_ignore_ascii_case("beta") {
        Some(2)
    } else if s.eq_ignore_ascii_case("pre") {
        Some(3)
    } else if s.eq_ignore_ascii_case("rc") {
        Some(4)
    } else {
        None
    }
}

fn cmp_numeric_str(a: &str, b: &str) -> Ordering {
    let a_trim = a.trim_start_matches('0');
    let b_trim = b.trim_start_matches('0');
    a_trim
        .len()
        .cmp(&b_trim.len())
        .then_with(|| a_trim.cmp(b_trim))
}

/// Compare two Nix package version strings using natural/Nix version ordering
/// (e.g. `3.3.2 < 3.3.10`, `1.0-rc1 < 1.0`, `2.0-alpha < 2.0-beta < 2.0-pre < 2.0`).
pub fn compare_versions(a: &str, b: &str) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    let ta = tokenize_version(a);
    let tb = tokenize_version(b);
    let max_len = ta.len().max(tb.len());

    for idx in 0..max_len {
        match (ta.get(idx), tb.get(idx)) {
            (Some(VerToken::Num(na)), Some(VerToken::Num(nb))) => {
                let ord = cmp_numeric_str(na, nb);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            (Some(VerToken::Text(sa)), Some(VerToken::Text(sb))) => {
                let ord = match (prerelease_rank(sa), prerelease_rank(sb)) {
                    (Some(ra), Some(rb)) => ra.cmp(&rb),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => sa.cmp(sb),
                };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            (Some(VerToken::Num(_)), Some(VerToken::Text(_))) => {
                return Ordering::Greater;
            }
            (Some(VerToken::Text(_)), Some(VerToken::Num(_))) => {
                return Ordering::Less;
            }
            (Some(VerToken::Text(sa)), None) => {
                if prerelease_rank(sa).is_some() {
                    return Ordering::Less;
                }
                return Ordering::Greater;
            }
            (None, Some(VerToken::Text(sb))) => {
                if prerelease_rank(sb).is_some() {
                    return Ordering::Greater;
                }
                return Ordering::Less;
            }
            (Some(VerToken::Num(_)), None) => return Ordering::Greater,
            (None, Some(VerToken::Num(_))) => return Ordering::Less,
            (None, None) => break,
        }
    }

    a.cmp(b)
}

#[derive(Default)]
struct PackageGroup {
    versions: BTreeSet<String>,
    paths: BTreeSet<String>,
    total_bytes: u64,
}

fn group_closure(entries: &[ClosureEntry]) -> (BTreeMap<String, PackageGroup>, usize, u64) {
    let mut unique_paths: HashMap<&str, u64> = HashMap::with_capacity(entries.len());
    for e in entries {
        unique_paths
            .entry(e.store_path.as_str())
            .and_modify(|sz| {
                if e.nar_size > *sz {
                    *sz = e.nar_size;
                }
            })
            .or_insert(e.nar_size);
    }

    let mut groups: BTreeMap<String, PackageGroup> = BTreeMap::new();
    let mut total_bytes = 0u64;
    for (path, size) in &unique_paths {
        total_bytes = total_bytes.saturating_add(*size);
        let (pname, version) = parse_store_path_name(path);
        let entry = groups.entry(pname).or_default();
        if !version.is_empty() {
            entry.versions.insert(version);
        }
        entry.paths.insert((*path).to_owned());
        entry.total_bytes = entry.total_bytes.saturating_add(*size);
    }

    (groups, unique_paths.len(), total_bytes)
}

fn sorted_versions(set: &BTreeSet<String>) -> Vec<String> {
    let mut list: Vec<String> = set.iter().cloned().collect();
    list.sort_by(|a, b| compare_versions(a, b));
    list
}

fn classify_version_change(old_vers: &[String], new_vers: &[String]) -> ChangeKind {
    if old_vers.is_empty() || new_vers.is_empty() {
        return ChangeKind::Changed;
    }
    let old_min = &old_vers[0];
    let old_max = &old_vers[old_vers.len() - 1];
    let new_min = &new_vers[0];
    let new_max = &new_vers[new_vers.len() - 1];

    let max_cmp = compare_versions(old_max, new_max);
    let min_cmp = compare_versions(old_min, new_min);

    if max_cmp == Ordering::Less && min_cmp != Ordering::Greater {
        ChangeKind::Upgraded
    } else if max_cmp == Ordering::Greater && min_cmp != Ordering::Less {
        ChangeKind::Downgraded
    } else if max_cmp == Ordering::Equal && min_cmp == Ordering::Less {
        ChangeKind::Upgraded
    } else if max_cmp == Ordering::Equal && min_cmp == Ordering::Greater {
        ChangeKind::Downgraded
    } else {
        ChangeKind::Changed
    }
}

/// Pure closure diff computation between two closures of `ClosureEntry`.
pub fn compute_closure_diff(
    from_label: &str,
    to_label: &str,
    old_entries: &[ClosureEntry],
    new_entries: &[ClosureEntry],
) -> ClosureDiffReport {
    let (old_groups, old_path_count, old_total_bytes) = group_closure(old_entries);
    let (new_groups, new_path_count, new_total_bytes) = group_closure(new_entries);

    let all_names: BTreeSet<&str> = old_groups
        .keys()
        .chain(new_groups.keys())
        .map(String::as_str)
        .collect();

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut changed = Vec::new();
    let mut rebuilt_same_version = 0usize;

    for name in all_names {
        match (old_groups.get(name), new_groups.get(name)) {
            (None, Some(ng)) => {
                added.push(PackageChange {
                    kind: ChangeKind::Added,
                    pname: name.to_owned(),
                    old_versions: Vec::new(),
                    new_versions: sorted_versions(&ng.versions),
                    size_delta_bytes: ng.total_bytes as i64,
                });
            }
            (Some(og), None) => {
                removed.push(PackageChange {
                    kind: ChangeKind::Removed,
                    pname: name.to_owned(),
                    old_versions: sorted_versions(&og.versions),
                    new_versions: Vec::new(),
                    size_delta_bytes: -(og.total_bytes as i64),
                });
            }
            (Some(og), Some(ng)) => {
                if og.versions != ng.versions {
                    let old_v = sorted_versions(&og.versions);
                    let new_v = sorted_versions(&ng.versions);
                    let kind = classify_version_change(&old_v, &new_v);
                    changed.push(PackageChange {
                        kind,
                        pname: name.to_owned(),
                        old_versions: old_v,
                        new_versions: new_v,
                        size_delta_bytes: ng.total_bytes as i64 - og.total_bytes as i64,
                    });
                } else if og.paths != ng.paths {
                    rebuilt_same_version += 1;
                }
            }
            (None, None) => {}
        }
    }

    ClosureDiffReport {
        from_label: from_label.to_owned(),
        to_label: to_label.to_owned(),
        added,
        removed,
        changed,
        old_path_count,
        new_path_count,
        old_package_count: old_groups.len(),
        new_package_count: new_groups.len(),
        rebuilt_same_version,
        old_total_bytes,
        new_total_bytes,
        size_delta_bytes: new_total_bytes as i64 - old_total_bytes as i64,
    }
}

/// Query the runtime closure of an already-realized store path (or symlink like `/run/current-system`)
/// natively via `nix-daemon` (`wopQueryPathInfo` BFS with exact NAR sizes), falling back to
/// `nix-store -qR` if the daemon socket is unavailable.
pub fn query_runtime_closure(
    path: &str,
    store_override: Option<&str>,
    cfg: &JixConfig,
) -> Result<(String, Vec<ClosureEntry>), String> {
    let resolved = if Path::new(path).exists() {
        std::fs::canonicalize(path)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| path.to_owned())
    } else {
        path.to_owned()
    };

    if !resolved.starts_with("/nix/store/") {
        return Err(format!(
            "path '{path}' (resolved to '{resolved}') is not a /nix/store path"
        ));
    }

    if let Ok(mut client) = NixDaemonClient::connect_configured(store_override, cfg)
        && let Ok(infos) = client.query_closure(&resolved)
    {
        let entries = infos
            .into_iter()
            .map(|info| ClosureEntry {
                store_path: info.store_path,
                nar_size: info.nar_size,
            })
            .collect();
        return Ok((resolved, entries));
    }

    // Fallback: invoke `nix-store -qR <path>` when nix-daemon socket is unavailable
    let out = Command::new("nix-store")
        .args(["-qR", &resolved])
        .output()
        .map_err(|e| {
            format!("failed to query closure for '{resolved}' via nix-daemon or nix-store -qR: {e}")
        })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "failed to query closure for '{resolved}': {}",
            stderr.trim()
        ));
    }
    let entries = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|p| ClosureEntry {
            store_path: p.to_owned(),
            nar_size: 0,
        })
        .collect();
    Ok((resolved, entries))
}

/// Fallback closure collection from a `.drv` DAG when the output path has not been realized yet.
pub fn query_drv_dag_closure(
    vm: &Vm,
    drv_path: &str,
    store_override: Option<&str>,
) -> Vec<ClosureEntry> {
    let raw = collect_drv_closure(vm, drv_path);
    let mut daemon = NixDaemonClient::connect_configured(store_override, &vm.config).ok();
    let mut seen = BTreeSet::new();
    let mut entries = Vec::with_capacity(raw.len());
    for (_drv, out_path, _name) in raw {
        if !seen.insert(out_path.clone()) {
            continue;
        }
        let nar_size = daemon
            .as_mut()
            .and_then(|c| c.query_path_info(&out_path).ok().flatten())
            .map(|info| info.nar_size)
            .unwrap_or(0);
        entries.push(ClosureEntry {
            store_path: out_path,
            nar_size,
        });
    }
    entries
}

/// Reusable library API: diff two realized store paths (or symlinks like `/run/current-system`).
pub fn diff_store_closures(
    path_a: &str,
    path_b: &str,
    store_override: Option<&str>,
    cfg: &JixConfig,
) -> Result<ClosureDiffReport, String> {
    let (label_a, entries_a) = query_runtime_closure(path_a, store_override, cfg)?;
    let (label_b, entries_b) = query_runtime_closure(path_b, store_override, cfg)?;
    Ok(compute_closure_diff(
        &label_a, &label_b, &entries_a, &entries_b,
    ))
}

/// Kind of closure returned by [`resolve_target_closure`], used to prevent apples-to-oranges
/// diffs between a realized runtime closure and an unbuilt build-time `.drv` DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedClosureKind {
    Runtime,
    BuildDrvDag,
}

/// Resolve any target (store path, symlink, `.drv`, flake installable, or `.nix` file) into
/// `(display_label, closure_entries, kind)`, preferring the realized runtime closure via
/// `nix-daemon` and falling back to the `.drv` DAG if unrealized.
pub fn resolve_target_closure<EvalFn, ExtractFn>(
    vm: &mut Vm,
    target: &str,
    store_override: Option<&str>,
    eval_target: EvalFn,
    extract_drv: ExtractFn,
) -> Result<(String, Vec<ClosureEntry>, ResolvedClosureKind), String>
where
    EvalFn:
        FnOnce(&mut Vm, Option<&str>, Option<&str>) -> Result<jix_value::Value, jix_vm::EvalError>,
    ExtractFn:
        FnOnce(&mut Vm, jix_value::Value) -> Result<(String, String, Option<String>), String>,
{
    // 1. Existing store path or symlink resolving into `/nix/store/...` (not a `.drv`)
    if !target.ends_with(".drv") {
        let p = Path::new(target);
        if target.starts_with("/nix/store/")
            || (p.exists()
                && std::fs::canonicalize(p)
                    .map(|c| c.to_string_lossy().starts_with("/nix/store/"))
                    .unwrap_or(false))
        {
            let (label, entries) = query_runtime_closure(target, store_override, &vm.config)?;
            return Ok((label, entries, ResolvedClosureKind::Runtime));
        }
    }

    // 2. Direct `/nix/store/*.drv` path
    let (drv_path, out_path) = if target.starts_with("/nix/store/") && target.ends_with(".drv") {
        let parsed = load_drv(vm, target)?;
        let out = parsed
            .outputs
            .get("out")
            .or_else(|| parsed.outputs.values().next())
            .map(|(p, _, _)| p.clone())
            .unwrap_or_default();
        (target.to_owned(), out)
    } else {
        // 3. Flake installable or `.nix` file
        let val = eval_target(vm, Some(target), None).map_err(|e| e.to_string())?;
        let (drv, out, _) = extract_drv(vm, val)?;
        (drv, out)
    };

    // Prefer exact runtime closure when realized in `/nix/store`, else fall back to `.drv` DAG!
    if !out_path.is_empty()
        && let Ok((resolved, entries)) =
            query_runtime_closure(&out_path, store_override, &vm.config)
    {
        return Ok((resolved, entries, ResolvedClosureKind::Runtime));
    }

    let dag_entries = query_drv_dag_closure(vm, &drv_path, store_override);
    if dag_entries.is_empty() {
        return Err(format!("could not resolve closure for '{target}'"));
    }
    Ok((
        format!("{drv_path} (unbuilt .drv DAG)"),
        dag_entries,
        ResolvedClosureKind::BuildDrvDag,
    ))
}

pub fn format_bytes_human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub fn format_size_delta(delta: i64) -> String {
    if delta == 0 {
        return "±0 B".to_owned();
    }
    let sign = if delta > 0 { "+" } else { "-" };
    let abs = delta.unsigned_abs();
    format!("{sign}{}", format_bytes_human(abs))
}

fn format_count_delta(old: usize, new: usize) -> String {
    let diff = new as isize - old as isize;
    if diff > 0 {
        format!("+{diff}")
    } else if diff < 0 {
        format!("{diff}")
    } else {
        "±0".to_owned()
    }
}

fn format_versions_list(vers: &[String]) -> String {
    if vers.is_empty() {
        "<none>".to_owned()
    } else {
        vers.join(", ")
    }
}

/// Render a human-readable `nvd`/`dix`-style closure diff report.
/// Emits ANSI color codes only when `use_color` is true.
pub fn format_closure_diff(report: &ClosureDiffReport, use_color: bool) -> String {
    let (bold, dim, green, red, cyan, yellow, magenta, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[2m", "\x1b[32m", "\x1b[31m", "\x1b[36m", "\x1b[33m", "\x1b[35m",
            "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "", "")
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{bold}Closure diff:{reset} {} {dim}->{reset} {}",
        report.from_label, report.to_label
    );

    if !report.added.is_empty() {
        let _ = writeln!(
            out,
            "\n{bold}{green}Added packages ({}):{reset}",
            report.added.len()
        );
        for pkg in &report.added {
            let ver = format_versions_list(&pkg.new_versions);
            let sz = if pkg.size_delta_bytes != 0 {
                format!(" {dim}({}){reset}", format_size_delta(pkg.size_delta_bytes))
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "  {bold}{green}{}{reset} {bold}{}{reset}: {green}{ver}{reset}{sz}",
                pkg.kind.tag(),
                pkg.pname
            );
        }
    }

    if !report.removed.is_empty() {
        let _ = writeln!(
            out,
            "\n{bold}{red}Removed packages ({}):{reset}",
            report.removed.len()
        );
        for pkg in &report.removed {
            let ver = format_versions_list(&pkg.old_versions);
            let sz = if pkg.size_delta_bytes != 0 {
                format!(" {dim}({}){reset}", format_size_delta(pkg.size_delta_bytes))
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "  {bold}{red}{}{reset} {bold}{}{reset}: {red}{ver}{reset}{sz}",
                pkg.kind.tag(),
                pkg.pname
            );
        }
    }

    if !report.changed.is_empty() {
        let _ = writeln!(
            out,
            "\n{bold}{cyan}Changed packages ({}):{reset}",
            report.changed.len()
        );
        for pkg in &report.changed {
            let tag_color = match pkg.kind {
                ChangeKind::Upgraded => cyan,
                ChangeKind::Downgraded => yellow,
                ChangeKind::Changed => magenta,
                ChangeKind::Added => green,
                ChangeKind::Removed => red,
            };
            let old_v = format_versions_list(&pkg.old_versions);
            let new_v = format_versions_list(&pkg.new_versions);
            let sz = if pkg.size_delta_bytes != 0 {
                format!(" {dim}({}){reset}", format_size_delta(pkg.size_delta_bytes))
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "  {bold}{tag_color}{}{reset} {bold}{}{reset}: {dim}{old_v}{reset} -> {tag_color}{new_v}{reset}{sz}",
                pkg.kind.tag(),
                pkg.pname
            );
        }
    }

    if !report.has_version_changes() {
        let _ = writeln!(out, "\n  No package version changes.");
    }

    let pkg_delta = format_count_delta(report.old_package_count, report.new_package_count);
    let path_delta = format_count_delta(report.old_path_count, report.new_path_count);
    let rebuilt_note = if report.rebuilt_same_version > 0 {
        format!(", {} rebuilt", report.rebuilt_same_version)
    } else {
        String::new()
    };
    let size_delta = format_size_delta(report.size_delta_bytes);
    let size_color = if report.size_delta_bytes > 0 {
        yellow
    } else if report.size_delta_bytes < 0 {
        green
    } else {
        dim
    };

    let _ = writeln!(out, "\n{bold}Closure summary:{reset}");
    let _ = writeln!(
        out,
        "  Packages:    {} -> {} ({pkg_delta}) | Store paths: {} -> {} ({path_delta}{rebuilt_note})",
        report.old_package_count,
        report.new_package_count,
        report.old_path_count,
        report.new_path_count,
    );
    let _ = writeln!(
        out,
        "  Total size:  {} -> {} ({size_color}{size_delta}{reset})",
        format_bytes_human(report.old_total_bytes),
        format_bytes_human(report.new_total_bytes),
    );

    out
}

pub fn format_closure_diff_json(report: &ClosureDiffReport) -> Result<String, String> {
    let mut s = serde_json::to_string_pretty(report)
        .map_err(|e| format!("failed to serialize closure diff JSON: {e}"))?;
    s.push('\n');
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_store_path_names_handles_real_nixpkgs_patterns() {
        assert_eq!(
            parse_store_path_name("/nix/store/0123456789abcdfghijklmnpqrsvwxyz-openssl-3.3.2"),
            ("openssl".to_owned(), "3.3.2".to_owned())
        );
        assert_eq!(
            parse_store_path_name("/nix/store/0123456789abcdfghijklmnpqrsvwxyz-openssl-3.3.2-bin"),
            ("openssl".to_owned(), "3.3.2".to_owned())
        );
        assert_eq!(
            parse_store_path_name("/nix/store/0123456789abcdfghijklmnpqrsvwxyz-glibc-2.39-52-dev"),
            ("glibc".to_owned(), "2.39-52".to_owned())
        );
        assert_eq!(
            parse_store_path_name(
                "/nix/store/0123456789abcdfghijklmnpqrsvwxyz-python3.12-urllib3-2.2.1"
            ),
            ("python3.12-urllib3".to_owned(), "2.2.1".to_owned())
        );
        assert_eq!(
            parse_store_path_name("/nix/store/0123456789abcdfghijklmnpqrsvwxyz-gtk+3-3.24.43.drv"),
            ("gtk+3".to_owned(), "3.24.43".to_owned())
        );
        assert_eq!(
            parse_store_path_name("/nix/store/0123456789abcdfghijklmnpqrsvwxyz-etc"),
            ("etc".to_owned(), String::new())
        );
        assert_eq!(
            parse_store_path_name(
                "/nix/store/0123456789abcdfghijklmnpqrsvwxyz-nixos-system-voyager-24.11.20241101"
            ),
            (
                "nixos-system-voyager".to_owned(),
                "24.11.20241101".to_owned()
            )
        );
    }

    #[test]
    fn natural_version_ordering_handles_numeric_and_prerelease() {
        assert_eq!(compare_versions("3.3.1", "3.3.2"), Ordering::Less);
        assert_eq!(compare_versions("3.3.2", "3.3.10"), Ordering::Less);
        assert_eq!(compare_versions("1.0-rc1", "1.0"), Ordering::Less);
        assert_eq!(compare_versions("2.0-alpha", "2.0-beta"), Ordering::Less);
        assert_eq!(compare_versions("2.0-beta", "2.0-pre"), Ordering::Less);
        assert_eq!(compare_versions("2.0-pre", "2.0-rc1"), Ordering::Less);
        assert_eq!(compare_versions("2.39", "2.39-52"), Ordering::Less);
        assert_eq!(compare_versions("1.2.3", "1.2.3"), Ordering::Equal);
    }

    #[test]
    fn compute_closure_diff_groups_added_removed_upgraded_downgraded_and_rebuilt() {
        let old = vec![
            ClosureEntry {
                store_path: "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-openssl-3.3.1".to_owned(),
                nar_size: 2_000_000,
            },
            ClosureEntry {
                store_path: "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-openssl-3.3.1-bin"
                    .to_owned(),
                nar_size: 500_000,
            },
            ClosureEntry {
                store_path: "/nix/store/cccccccccccccccccccccccccccccccc-curl-8.9.1".to_owned(),
                nar_size: 1_000_000,
            },
            ClosureEntry {
                store_path: "/nix/store/dddddddddddddddddddddddddddddddd-ag-2.2.0".to_owned(),
                nar_size: 400_000,
            },
            ClosureEntry {
                store_path: "/nix/store/eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee-zlib-1.3.1".to_owned(),
                nar_size: 300_000,
            },
        ];
        let new = vec![
            ClosureEntry {
                store_path: "/nix/store/11111111111111111111111111111111-openssl-3.3.2".to_owned(),
                nar_size: 2_100_000,
            },
            ClosureEntry {
                store_path: "/nix/store/22222222222222222222222222222222-openssl-3.3.2-bin"
                    .to_owned(),
                nar_size: 550_000,
            },
            ClosureEntry {
                store_path: "/nix/store/33333333333333333333333333333333-curl-8.8.0".to_owned(),
                nar_size: 950_000,
            },
            ClosureEntry {
                store_path: "/nix/store/44444444444444444444444444444444-ripgrep-14.1.0".to_owned(),
                nar_size: 3_000_000,
            },
            // Same version as old zlib, different store hash => rebuilt
            ClosureEntry {
                store_path: "/nix/store/55555555555555555555555555555555-zlib-1.3.1".to_owned(),
                nar_size: 300_000,
            },
        ];

        let report = compute_closure_diff("/run/current-system", "/nix/store/new", &old, &new);

        assert_eq!(report.added.len(), 1);
        assert_eq!(report.added[0].pname, "ripgrep");
        assert_eq!(report.added[0].kind, ChangeKind::Added);
        assert_eq!(report.added[0].new_versions, vec!["14.1.0"]);

        assert_eq!(report.removed.len(), 1);
        assert_eq!(report.removed[0].pname, "ag");
        assert_eq!(report.removed[0].kind, ChangeKind::Removed);

        assert_eq!(report.changed.len(), 2);
        assert_eq!(report.changed[0].pname, "curl");
        assert_eq!(report.changed[0].kind, ChangeKind::Downgraded);
        assert_eq!(report.changed[1].pname, "openssl");
        assert_eq!(report.changed[1].kind, ChangeKind::Upgraded);
        assert_eq!(report.changed[1].old_versions, vec!["3.3.1"]);
        assert_eq!(report.changed[1].new_versions, vec!["3.3.2"]);
        assert_eq!(report.changed[1].size_delta_bytes, 150_000);

        assert_eq!(report.rebuilt_same_version, 1);
        assert_eq!(report.old_path_count, 5);
        assert_eq!(report.new_path_count, 5);
        assert_eq!(report.old_package_count, 4);
        assert_eq!(report.new_package_count, 4);
        assert_eq!(report.old_total_bytes, 4_200_000);
        assert_eq!(report.new_total_bytes, 6_900_000);
        assert_eq!(report.size_delta_bytes, 2_700_000);

        // Plain formatting: zero ANSI escapes
        let plain = format_closure_diff(&report, false);
        assert!(!plain.contains('\x1b'), "plain output had ANSI:\n{plain}");
        assert!(plain.contains("[A] ripgrep: 14.1.0"));
        assert!(plain.contains("[R] ag: 2.2.0"));
        assert!(plain.contains("[U] openssl: 3.3.1 -> 3.3.2"));
        assert!(plain.contains("[D] curl: 8.9.1 -> 8.8.0"));
        assert!(plain.contains("1 rebuilt"));
        assert!(plain.contains("Closure summary:"));

        // Color formatting: includes ANSI escapes
        let colored = format_closure_diff(&report, true);
        assert!(colored.contains('\x1b'));
        assert!(colored.contains("openssl"));

        // JSON formatting round-trips cleanly
        let json_str = format_closure_diff_json(&report).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(v["size_delta_bytes"], 2_700_000);
        assert_eq!(v["changed"][1]["kind"], "upgraded");
    }

    #[test]
    fn size_formatting_helpers() {
        assert_eq!(format_bytes_human(0), "0 B");
        assert_eq!(format_bytes_human(1536), "1.5 KiB");
        assert_eq!(format_bytes_human(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(format_bytes_human(2 * 1024 * 1024 * 1024), "2.00 GiB");
        assert_eq!(format_size_delta(0), "±0 B");
        assert_eq!(format_size_delta(2048), "+2.0 KiB");
        assert_eq!(format_size_delta(-2048), "-2.0 KiB");
    }
}
