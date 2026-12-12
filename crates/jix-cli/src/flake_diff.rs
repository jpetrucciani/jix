//! `jix flake diff <base> [target]` — PR impact analyzer comparing flake outputs across
//! two git refs (e.g. `main` vs working tree `.`) or two flake references in a single shared VM.
//!
//! - Materializes git refs via `git archive` into an RAII temp directory without touching
//!   the working tree or git worktrees.
//! - Evaluates selected flake output sections (`packages`, `checks`, `devShells`,
//!   `nixosConfigurations`, `darwinConfigurations`) in a single shared VM so `nixpkgs` is
//!   loaded once and in-memory `.drv` contents remain available for `--why` (`why-changed`).
//! - Outputs a clean colorized report or `--json` for CI selective build sharding.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use jix_value::Value;
use jix_vm::{
    Vm, build_derivations_with_store, detect_current_system, diff_derivations, eval_flake,
};
use serde::Serialize;

const DEFAULT_SECTIONS: &[&str] = &[
    "packages",
    "checks",
    "devShells",
    "nixosConfigurations",
    "darwinConfigurations",
];

#[derive(Clone, Debug)]
pub struct FlakeDiffOptions {
    pub base: String,
    pub target: String,
    pub system: Option<String>,
    pub only: Option<String>,
    pub why: bool,
    pub max_why: usize,
    pub uncached: bool,
    pub build: bool,
    pub extra_substituters: Vec<String>,
    pub store_override: Option<String>,
    pub json: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FlakeOutputRef {
    pub section: String,
    pub name: String,
    pub attr_path: String,
    pub drv_path: String,
    pub out_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_by: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ChangedFlakeOutput {
    pub section: String,
    pub name: String,
    pub attr_path: String,
    pub old_drv: String,
    pub new_drv: String,
    pub old_out: Option<String>,
    pub new_out: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_by: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FlakeDiffReport {
    pub base: String,
    pub target: String,
    pub system: String,
    pub added: Vec<FlakeOutputRef>,
    pub removed: Vec<FlakeOutputRef>,
    pub changed: Vec<ChangedFlakeOutput>,
    pub unchanged_count: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub cached_skipped_count: usize,
    pub affected_attrs: Vec<String>,
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}

pub(crate) struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Resolve a git ref (branch/tag/commit) into an RAII temporary directory via `git archive`,
/// or pass through an existing flake reference (`path:...`, `.`, `github:...`, `/...`) as-is.
pub(crate) fn materialize_flake_ref(spec: &str) -> Result<(String, Option<TempDirGuard>), String> {
    let is_explicit_flake = spec == "."
        || spec == ".."
        || spec.starts_with("./")
        || spec.starts_with("../")
        || spec.starts_with('/')
        || spec.contains(':');
    if is_explicit_flake {
        let p = Path::new(spec);
        if p.exists() && !spec.contains(':') {
            let abs = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
            return Ok((format!("path:{}", abs.display()), None));
        }
        return Ok((spec.to_owned(), None));
    }

    // Check if `spec` is a valid Git commit/ref in the current repository.
    let verify = Command::new("git")
        .args([
            "rev-parse",
            "--verify",
            "--quiet",
            &format!("{spec}^{{commit}}"),
        ])
        .output()
        .map_err(|e| format!("failed to run `git` to resolve '{spec}': {e}"))?;
    if !verify.status.success() {
        // Not a git ref; let `eval_flake` try resolving it as a flake registry/indirect ref.
        return Ok((spec.to_owned(), None));
    }
    let commit = String::from_utf8_lossy(&verify.stdout).trim().to_owned();

    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("jix-flake-diff-{}-{seq}", std::process::id()));
    std::fs::create_dir_all(&tmp)
        .map_err(|e| format!("failed creating temp dir '{}': {e}", tmp.display()))?;

    let mut git_child = Command::new("git")
        .args(["archive", "--format=tar", &commit])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed running `git archive {commit}`: {e}"))?;

    let mut tar_bytes = Vec::new();
    if let Some(mut out) = git_child.stdout.take() {
        use std::io::Read as _;
        out.read_to_end(&mut tar_bytes)
            .map_err(|e| format!("failed reading `git archive` stream: {e}"))?;
    }
    let status = git_child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on `git archive`: {e}"))?;
    if !status.status.success() {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(format!(
            "`git archive {spec}` failed: {}",
            String::from_utf8_lossy(&status.stderr).trim()
        ));
    }

    // Unpack using pure-Rust `tar` crate (zero external `tar` dependency!)
    let cursor = std::io::Cursor::new(tar_bytes);
    let mut archive = tar::Archive::new(cursor);
    if let Err(e) = archive.unpack(&tmp) {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(format!(
            "failed unpacking `git archive {spec}` into '{}': {e}",
            tmp.display()
        ));
    }

    Ok((format!("path:{}", tmp.display()), Some(TempDirGuard(tmp))))
}

/// Parse `--only` comma-separated section filter.
pub fn parse_diff_sections(only: Option<&str>) -> Result<Vec<String>, String> {
    let Some(raw) = only else {
        return Ok(DEFAULT_SECTIONS.iter().map(|s| (*s).to_owned()).collect());
    };
    let mut out = Vec::new();
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if !DEFAULT_SECTIONS.contains(&part) {
            return Err(format!(
                "unknown flake diff section '{part}' (expected one of: {})",
                DEFAULT_SECTIONS.join(", ")
            ));
        }
        if !out.iter().any(|s| s == part) {
            out.push(part.to_owned());
        }
    }
    if out.is_empty() {
        return Err("`--only` must specify at least one section".to_owned());
    }
    Ok(out)
}

fn force_string_attr(vm: &mut Vm, set: Value, key: &str) -> Option<String> {
    let val = vm.force(set).ok()?;
    let id = val.as_attrset()?;
    let sym = vm.interner.intern(key);
    let raw = vm.heap.attrset_get(id, sym)?;
    let forced = vm.force(raw).ok()?;
    let s_val = vm
        .expect_string(forced, jix_syntax::Span::default(), 0)
        .ok()?;
    Some(vm.interner.resolve(s_val.0).to_owned())
}

fn resolve_attr_chain(vm: &mut Vm, root: Value, path: &[&str]) -> Option<Value> {
    let mut cur = vm.force(root).ok()?;
    for &seg in path {
        let id = cur.as_attrset()?;
        let sym = vm.interner.intern(seg);
        let next = vm.heap.attrset_get(id, sym)?;
        cur = vm.force(next).ok()?;
    }
    Some(cur)
}

fn collect_flake_outputs(
    vm: &mut Vm,
    flake_ref: &str,
    system: &str,
    sections: &[String],
) -> Result<BTreeMap<(String, String), FlakeOutputRef>, String> {
    let root =
        eval_flake(vm, flake_ref, jix_syntax::Span::default(), 0).map_err(|e| format!("{e}"))?;
    let mut out = BTreeMap::new();

    for section in sections {
        let sec_str = section.as_str();
        let container_opt = match sec_str {
            "packages" | "checks" | "devShells" => resolve_attr_chain(vm, root, &[sec_str, system]),
            "nixosConfigurations" | "darwinConfigurations" => {
                resolve_attr_chain(vm, root, &[sec_str])
            }
            _ => None,
        };
        let Some(container) = container_opt else {
            continue;
        };
        let Some(cid) = container.as_attrset() else {
            continue;
        };
        let entries: Vec<(String, Value)> = vm
            .heap
            .attrset_entries_vec(cid)
            .into_iter()
            .map(|e| (vm.interner.resolve(e.key).to_owned(), e.value))
            .collect();

        for (name, val) in entries {
            let drv_val_opt = match sec_str {
                "nixosConfigurations" => {
                    resolve_attr_chain(vm, val, &["config", "system", "build", "toplevel"])
                }
                "darwinConfigurations" => resolve_attr_chain(vm, val, &["system"]),
                _ => vm.force(val).ok(),
            };
            let Some(drv_val) = drv_val_opt else {
                continue;
            };
            let Some(drv_path) = force_string_attr(vm, drv_val, "drvPath") else {
                continue;
            };
            let out_path = force_string_attr(vm, drv_val, "outPath");
            let attr_path = match sec_str {
                "packages" | "checks" | "devShells" => format!("{sec_str}.{system}.{name}"),
                _ => format!("{sec_str}.{name}"),
            };
            out.insert(
                (section.clone(), name.clone()),
                FlakeOutputRef {
                    section: section.clone(),
                    name,
                    attr_path,
                    drv_path,
                    out_path,
                    cached_by: None,
                },
            );
        }
    }

    Ok(out)
}

/// Pure diff computation comparing two evaluated output maps.
pub fn compute_flake_diff(
    base_label: &str,
    target_label: &str,
    system: &str,
    base_map: &BTreeMap<(String, String), FlakeOutputRef>,
    target_map: &BTreeMap<(String, String), FlakeOutputRef>,
) -> FlakeDiffReport {
    let mut keys: BTreeSet<&(String, String)> = BTreeSet::new();
    keys.extend(base_map.keys());
    keys.extend(target_map.keys());

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut changed = Vec::new();
    let mut unchanged_count = 0usize;
    let mut affected_attrs = Vec::new();

    for k in keys {
        match (base_map.get(k), target_map.get(k)) {
            (None, Some(t)) => {
                affected_attrs.push(t.attr_path.clone());
                added.push(t.clone());
            }
            (Some(b), None) => {
                removed.push(b.clone());
            }
            (Some(b), Some(t)) => {
                if b.drv_path != t.drv_path {
                    affected_attrs.push(t.attr_path.clone());
                    changed.push(ChangedFlakeOutput {
                        section: t.section.clone(),
                        name: t.name.clone(),
                        attr_path: t.attr_path.clone(),
                        old_drv: b.drv_path.clone(),
                        new_drv: t.drv_path.clone(),
                        old_out: b.out_path.clone(),
                        new_out: t.out_path.clone(),
                        why: None,
                        cached_by: None,
                    });
                } else {
                    unchanged_count += 1;
                }
            }
            (None, None) => {}
        }
    }

    FlakeDiffReport {
        base: base_label.to_owned(),
        target: target_label.to_owned(),
        system: system.to_owned(),
        added,
        removed,
        changed,
        unchanged_count,
        cached_skipped_count: 0,
        affected_attrs,
    }
}

/// Filter `report` down to only added/changed outputs whose output store paths are NOT present
/// in `cached_map` (`out_path -> "local" | "<substituter>"`), updating `cached_skipped_count`
/// and `affected_attrs`.
pub fn apply_uncached_filter(
    report: &mut FlakeDiffReport,
    cached_map: &std::collections::HashMap<String, String>,
) {
    let mut skipped = 0usize;
    let mut new_added = Vec::with_capacity(report.added.len());
    for mut item in std::mem::take(&mut report.added) {
        if let Some(ref out) = item.out_path
            && let Some(src) = cached_map.get(out)
        {
            item.cached_by = Some(src.clone());
            skipped += 1;
        } else {
            new_added.push(item);
        }
    }
    report.added = new_added;

    let mut new_changed = Vec::with_capacity(report.changed.len());
    for mut item in std::mem::take(&mut report.changed) {
        if let Some(ref out) = item.new_out
            && let Some(src) = cached_map.get(out)
        {
            item.cached_by = Some(src.clone());
            skipped += 1;
        } else {
            new_changed.push(item);
        }
    }
    report.changed = new_changed;
    report.cached_skipped_count = skipped;

    let mut attrs: Vec<String> = report
        .added
        .iter()
        .map(|a| a.attr_path.clone())
        .chain(report.changed.iter().map(|c| c.attr_path.clone()))
        .collect();
    attrs.sort();
    attrs.dedup();
    report.affected_attrs = attrs;
}

/// Format a human-readable flake diff report.
pub fn format_flake_diff(report: &FlakeDiffReport, use_color: bool) -> String {
    let (bold, green, red, yellow, dim, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[2m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "")
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{bold}jix flake diff{reset} {} → {} ({})",
        report.base, report.target, report.system
    );
    let cached_note = if report.cached_skipped_count > 0 {
        format!(
            "  {dim}✓{} already cached{reset}",
            report.cached_skipped_count
        )
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "  {green}+{} added{reset}  {yellow}~{} changed{reset}  {red}-{} removed{reset}  {dim}={} unchanged{reset}{cached_note}",
        report.added.len(),
        report.changed.len(),
        report.removed.len(),
        report.unchanged_count,
    );

    if report.added.is_empty() && report.removed.is_empty() && report.changed.is_empty() {
        let _ = writeln!(out, "\nNo flake output derivations changed.");
        return out;
    }

    if !report.added.is_empty() {
        let _ = writeln!(out, "\n{bold}{green}Added ({}):{reset}", report.added.len());
        for a in &report.added {
            let _ = writeln!(out, "  {green}+{reset} {}", a.attr_path);
        }
    }
    if !report.removed.is_empty() {
        let _ = writeln!(
            out,
            "\n{bold}{red}Removed ({}):{reset}",
            report.removed.len()
        );
        for r in &report.removed {
            let _ = writeln!(out, "  {red}-{reset} {}", r.attr_path);
        }
    }
    if !report.changed.is_empty() {
        let _ = writeln!(
            out,
            "\n{bold}{yellow}Changed ({}):{reset}",
            report.changed.len()
        );
        for c in &report.changed {
            let _ = writeln!(out, "  {yellow}~{reset} {}", c.attr_path);
            if let Some(ref why) = c.why {
                for line in why.lines().take(12) {
                    let _ = writeln!(out, "      {dim}{line}{reset}");
                }
            }
        }
    }

    out
}

pub fn run_flake_diff(vm: &mut Vm, opts: &FlakeDiffOptions) -> ExitCode {
    let sections = match parse_diff_sections(opts.only.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let system = opts.system.clone().unwrap_or_else(detect_current_system);

    let (base_ref, _base_guard) = match materialize_flake_ref(&opts.base) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error resolving base ref '{}': {e}", opts.base);
            return ExitCode::FAILURE;
        }
    };
    let (target_ref, _target_guard) = match materialize_flake_ref(&opts.target) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error resolving target ref '{}': {e}", opts.target);
            return ExitCode::FAILURE;
        }
    };

    if !opts.json {
        eprintln!(
            "jix flake diff: evaluating '{}' and '{}' ({})...",
            opts.base, opts.target, system
        );
    }

    let base_map = match collect_flake_outputs(vm, &base_ref, &system, &sections) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error evaluating base '{}': {e}", opts.base);
            return ExitCode::FAILURE;
        }
    };
    let target_map = match collect_flake_outputs(vm, &target_ref, &system, &sections) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error evaluating target '{}': {e}", opts.target);
            return ExitCode::FAILURE;
        }
    };

    let mut report = compute_flake_diff(&opts.base, &opts.target, &system, &base_map, &target_map);

    if opts.uncached && (!report.added.is_empty() || !report.changed.is_empty()) {
        let out_paths: Vec<String> = report
            .added
            .iter()
            .filter_map(|a| a.out_path.clone())
            .chain(report.changed.iter().filter_map(|c| c.new_out.clone()))
            .collect();
        if !opts.json {
            eprintln!(
                "jix flake diff: checking binary cache status for {} affected output(s)...",
                out_paths.len()
            );
        }
        let cached_map = crate::cache_status::find_cached_store_paths(
            vm,
            &out_paths,
            opts.store_override.as_deref(),
            &opts.extra_substituters,
        );
        apply_uncached_filter(&mut report, &cached_map);
    }

    if opts.why && !report.changed.is_empty() {
        for c in report.changed.iter_mut().take(opts.max_why) {
            if let Ok(diff_text) = diff_derivations(vm, &c.old_drv, &c.new_drv, 6) {
                c.why = Some(diff_text);
            }
        }
    }

    if opts.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error serializing flake diff JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let use_color = std::io::stdout().is_terminal();
        print!("{}", format_flake_diff(&report, use_color));
    }

    if opts.build {
        let drvs: Vec<(String, String, String)> = report
            .added
            .iter()
            .map(|a| {
                (
                    a.drv_path.clone(),
                    a.out_path.clone().unwrap_or_default(),
                    a.attr_path.clone(),
                )
            })
            .chain(report.changed.iter().map(|c| {
                (
                    c.new_drv.clone(),
                    c.new_out.clone().unwrap_or_default(),
                    c.attr_path.clone(),
                )
            }))
            .collect();
        if drvs.is_empty() {
            if !opts.json {
                eprintln!(
                    "jix flake diff --build: nothing to build (0 affected uncached outputs)."
                );
            }
        } else {
            if !opts.json {
                eprintln!(
                    "jix flake diff --build: building {} affected derivation(s)...",
                    drvs.len()
                );
            }
            if let Err(e) =
                build_derivations_with_store(vm, &drvs, opts.store_override.as_deref(), true)
            {
                eprintln!("error building affected derivations: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(section: &str, name: &str, drv: &str) -> ((String, String), FlakeOutputRef) {
        (
            (section.to_owned(), name.to_owned()),
            FlakeOutputRef {
                section: section.to_owned(),
                name: name.to_owned(),
                attr_path: format!("{section}.x86_64-linux.{name}"),
                drv_path: format!("/nix/store/{drv}.drv"),
                out_path: Some(format!("/nix/store/{drv}")),
                cached_by: None,
            },
        )
    }

    #[test]
    fn compute_and_format_flake_diff_classifies_added_removed_changed_unchanged() {
        let base: BTreeMap<_, _> = [
            mk("packages", "hello", "aaa-hello"),
            mk("packages", "oldpkg", "bbb-oldpkg"),
            mk("packages", "changed", "ccc-changed-v1"),
        ]
        .into_iter()
        .collect();

        let target: BTreeMap<_, _> = [
            mk("packages", "hello", "aaa-hello"),
            mk("packages", "newpkg", "ddd-newpkg"),
            mk("packages", "changed", "eee-changed-v2"),
        ]
        .into_iter()
        .collect();

        let report = compute_flake_diff("main", ".", "x86_64-linux", &base, &target);
        assert_eq!(report.added.len(), 1);
        assert_eq!(report.added[0].name, "newpkg");
        assert_eq!(report.removed.len(), 1);
        assert_eq!(report.removed[0].name, "oldpkg");
        assert_eq!(report.changed.len(), 1);
        assert_eq!(report.changed[0].name, "changed");
        assert_eq!(report.unchanged_count, 1);
        assert_eq!(
            report.affected_attrs,
            vec![
                "packages.x86_64-linux.changed",
                "packages.x86_64-linux.newpkg",
            ]
        );

        let rendered = format_flake_diff(&report, false);
        assert!(rendered.contains("+1 added"));
        assert!(rendered.contains("~1 changed"));
        assert!(rendered.contains("-1 removed"));
        assert!(rendered.contains("=1 unchanged"));
        assert!(rendered.contains("packages.x86_64-linux.changed"));
    }

    #[test]
    fn parse_diff_sections_validates_names() {
        assert_eq!(
            parse_diff_sections(Some("packages,nixosConfigurations")).unwrap(),
            vec!["packages", "nixosConfigurations"]
        );
        assert!(parse_diff_sections(Some("bogus")).is_err());
    }

    #[test]
    fn apply_uncached_filter_drops_cached_outputs_and_records_count() {
        let base: BTreeMap<_, _> = [mk("packages", "changed", "ccc-v1")].into_iter().collect();
        let target: BTreeMap<_, _> = [
            mk("packages", "changed", "ccc-v2"),
            mk("packages", "new-cached", "ddd-cached"),
            mk("packages", "new-uncached", "eee-uncached"),
        ]
        .into_iter()
        .collect();
        let mut report = compute_flake_diff("main", ".", "x86_64-linux", &base, &target);
        let mut cached = std::collections::HashMap::new();
        cached.insert(
            "/nix/store/ddd-cached".to_owned(),
            "https://cache.g7c.us".to_owned(),
        );
        cached.insert("/nix/store/ccc-v2".to_owned(), "local".to_owned());

        apply_uncached_filter(&mut report, &cached);
        assert_eq!(report.cached_skipped_count, 2);
        assert_eq!(report.changed.len(), 0);
        assert_eq!(report.added.len(), 1);
        assert_eq!(report.added[0].name, "new-uncached");
        assert_eq!(
            report.affected_attrs,
            vec!["packages.x86_64-linux.new-uncached"]
        );
        let rendered = format_flake_diff(&report, false);
        assert!(rendered.contains("✓2 already cached"), "{rendered}");
    }
}
