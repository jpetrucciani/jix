//! Semantic rebuild root-cause analyzer (`jix why-rebuild`).
//!
//! Diffs two derivation DAGs in memory (zero builds, zero store writes) and flips traditional
//! top-down `nix-diff` output upside down:
//! - Pairs upgraded dependencies by parsed `pname` (e.g. `openssl-3.4.0` <-> `openssl-3.4.1`)
//! - Strips cascading store-path hash renames from `env` / `args` / `builder`
//! - Diffs actual `inputSrcs` file & directory contents (in-memory `pending_text_files`,
//!   `pending_store_paths`, `virtual_store_mounts`, or `/nix/store`) down to single-byte or
//!   line-level edits and flags stray non-code files in unfiltered `./.` sources
//! - Ranks leaf root causes by **blast radius** (invalidated derivations & uncached count)
//!   with shortest invalidation chains to the target derivation.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::Args;
use jix_vm::{NixDaemonClient, ParsedDrv, Vm, detect_current_system, load_drv, parse_installable};
use serde::Serialize;

use crate::cache_status::find_cached_store_paths;
use crate::closure_diff::parse_store_path_name;
use crate::diagnostics;
use crate::flake_diff::{TempDirGuard, materialize_flake_ref};
#[cfg(unix)]
use crate::tui_explore::raw_tty;
use crate::tui_explore::{Key, detect_term_size, render_bar, truncate_chars};
use crate::tui_views::launch_editor_at;

const MAX_DIR_ENTRIES: usize = 50_000;
const MAX_TEXT_DIFF_BYTES: usize = 512 * 1024;
const MAX_DIFF_PREVIEW_LINES: usize = 8;

#[derive(Args, Debug)]
pub struct WhyRebuildCliArgs {
    /// Target(s) to compare:
    /// - 0 args: auto-compare `./result` (or git `HEAD`/`HEAD~1`) against `.#default` or host system
    /// - 1 arg: compare `--base` (defaults to `HEAD` if dirty, else `HEAD~1`) against `<TARGET>`
    /// - 2 args: compare `<OLD>` against `<NEW>` (`.drv`, `./result`, `/run/current-system`, flake installable, or `.nix`)
    pub targets: Vec<String>,

    /// Explicit baseline git ref (`HEAD`, `origin/main`, `HEAD~1`), flake ref, `.drv`, or realized path (`./result`, `/run/current-system`)
    #[arg(short = 'b', long, value_name = "REF_OR_PATH")]
    pub base: Option<String>,

    /// Maximum number of root causes to show (`0` = all)
    #[arg(long, default_value_t = 15)]
    pub top: usize,

    /// Maximum derivation DAG traversal depth
    #[arg(long, default_value_t = 48)]
    pub max_depth: usize,

    /// Skip binary-cache / local-store probes for uncached counts
    #[arg(long = "no-cache-check")]
    pub no_cache_check: bool,

    /// Additional binary cache URLs to probe when computing uncached blast radius
    #[arg(long = "extra-substituter", value_name = "URL")]
    pub extra_substituters: Vec<String>,

    /// Hide shortest invalidation chains (`root -> ... -> target`)
    #[arg(long = "no-chains")]
    pub no_chains: bool,

    /// Output machine-readable JSON (for CI PR comments and tooling)
    #[arg(long)]
    pub json: bool,

    /// Output GitHub/GitLab PR-comment Markdown with collapsible root-cause diffs
    #[arg(long, alias = "md")]
    pub markdown: bool,

    /// Launch interactive split-pane root-cause explorer TUI
    #[arg(long)]
    pub tui: bool,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    pub include: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DirectChange {
    Platform {
        old: String,
        new: String,
    },
    Builder {
        old: String,
        new: String,
    },
    Args {
        old: Vec<String>,
        new: Vec<String>,
    },
    EnvChanged {
        key: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        old_preview: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        new_preview: Option<String>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        diff_lines: Vec<String>,
    },
    InputSrcChanged {
        name: String,
        old_path: String,
        new_path: String,
        summary: String,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        details: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        hint: Option<String>,
    },
    InputSrcAdded {
        path: String,
    },
    InputSrcRemoved {
        path: String,
    },
    InputDrvAdded {
        name: String,
        drv_path: String,
    },
    InputDrvRemoved {
        name: String,
        drv_path: String,
    },
    InputDrvOutputsChanged {
        name: String,
        old_outputs: Vec<String>,
        new_outputs: Vec<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RebuildRootCause {
    pub name: String,
    pub old_name: String,
    pub new_name: String,
    pub old_drv: String,
    pub new_drv: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_out: Option<String>,
    pub invalidated_drvs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncached_drvs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_drvs: Option<usize>,
    pub changes: Vec<DirectChange>,
    pub shortest_chain: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WhyRebuildReport {
    pub old_label: String,
    pub new_label: String,
    pub old_drv: String,
    pub new_drv: String,
    pub identical: bool,
    pub total_changed_drvs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_uncached_drvs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_cached_drvs: Option<usize>,
    pub root_causes: Vec<RebuildRootCause>,
}

type DrvPair = (String, String);

/// Analyze why `drv_b` differs from `drv_a`, returning bottom-up root causes ranked by blast radius.
#[allow(clippy::too_many_arguments)]
pub fn analyze_rebuild(
    vm: &Vm,
    old_label: &str,
    new_label: &str,
    drv_a: &str,
    drv_b: &str,
    max_depth: usize,
    cache_check: bool,
    store_override: Option<&str>,
    extra_substituters: &[String],
) -> Result<WhyRebuildReport, String> {
    if drv_a == drv_b {
        return Ok(WhyRebuildReport {
            old_label: old_label.to_owned(),
            new_label: new_label.to_owned(),
            old_drv: drv_a.to_owned(),
            new_drv: drv_b.to_owned(),
            identical: true,
            total_changed_drvs: 0,
            total_uncached_drvs: cache_check.then_some(0),
            total_cached_drvs: cache_check.then_some(0),
            root_causes: Vec::new(),
        });
    }

    let mut parsed_cache: HashMap<String, ParsedDrv> = HashMap::new();
    let mut visited_pairs: HashMap<(String, String), NodeAnalysis> = HashMap::new();
    let mut reverse_edges: HashMap<(String, String), Vec<(String, String)>> = HashMap::new();

    let root_pair = (drv_a.to_owned(), drv_b.to_owned());
    walk_pair(
        vm,
        &root_pair,
        0,
        max_depth,
        &mut parsed_cache,
        &mut visited_pairs,
        &mut reverse_edges,
    )?;

    let total_changed_drvs = visited_pairs.len();

    // Optional batched local-store + binary-cache probe for all changed new derivations.
    let cached_map: Option<HashMap<String, String>> = if cache_check {
        let out_paths: Vec<String> = visited_pairs
            .values()
            .filter_map(|n| n.new_out.clone())
            .collect();
        Some(find_cached_store_paths(
            vm,
            &out_paths,
            store_override,
            extra_substituters,
        ))
    } else {
        None
    };

    let (total_uncached_drvs, total_cached_drvs) = if let Some(ref cmap) = cached_map {
        let mut unc = 0usize;
        let mut cac = 0usize;
        for node in visited_pairs.values() {
            if let Some(ref op) = node.new_out {
                if cmap.contains_key(op) {
                    cac += 1;
                } else {
                    unc += 1;
                }
            }
        }
        (Some(unc), Some(cac))
    } else {
        (None, None)
    };

    // Build root causes for every node with direct (non-cascading) changes.
    let mut root_causes: Vec<RebuildRootCause> = Vec::new();
    for (pair, analysis) in &visited_pairs {
        if analysis.direct_changes.is_empty() {
            continue;
        }
        let (invalidated_set, shortest_chain_pairs) =
            compute_blast_radius_and_chain(pair, &root_pair, &reverse_edges);

        let (uncached_drvs, cached_drvs) = if let Some(ref cmap) = cached_map {
            let mut unc = 0usize;
            let mut cac = 0usize;
            for p in &invalidated_set {
                if let Some(node) = visited_pairs.get(p)
                    && let Some(ref op) = node.new_out
                {
                    if cmap.contains_key(op) {
                        cac += 1;
                    } else {
                        unc += 1;
                    }
                }
            }
            (Some(unc), Some(cac))
        } else {
            (None, None)
        };

        let shortest_chain: Vec<String> = shortest_chain_pairs
            .iter()
            .map(|(_, nb)| drv_short_name(nb).to_owned())
            .collect();

        let old_name = drv_short_name(&pair.0).to_owned();
        let new_name = drv_short_name(&pair.1).to_owned();
        let (pname, _) = parse_store_path_name(pair.1.strip_suffix(".drv").unwrap_or(&pair.1));
        let display_name = if pname.is_empty() {
            new_name.clone()
        } else {
            pname
        };

        root_causes.push(RebuildRootCause {
            name: display_name,
            old_name,
            new_name,
            old_drv: pair.0.clone(),
            new_drv: pair.1.clone(),
            new_out: analysis.new_out.clone(),
            invalidated_drvs: invalidated_set.len(),
            uncached_drvs,
            cached_drvs,
            changes: analysis.direct_changes.clone(),
            shortest_chain,
        });
    }

    // Sort biggest uncached impact first, then total blast radius, then name.
    root_causes.sort_by(|a, b| {
        b.uncached_drvs
            .unwrap_or(0)
            .cmp(&a.uncached_drvs.unwrap_or(0))
            .then_with(|| b.invalidated_drvs.cmp(&a.invalidated_drvs))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.new_drv.cmp(&b.new_drv))
    });

    Ok(WhyRebuildReport {
        old_label: old_label.to_owned(),
        new_label: new_label.to_owned(),
        old_drv: drv_a.to_owned(),
        new_drv: drv_b.to_owned(),
        identical: false,
        total_changed_drvs,
        total_uncached_drvs,
        total_cached_drvs,
        root_causes,
    })
}

#[derive(Clone, Debug)]
struct NodeAnalysis {
    new_out: Option<String>,
    direct_changes: Vec<DirectChange>,
}

fn load_drv_cached<'a>(
    vm: &Vm,
    drv_path: &str,
    cache: &'a mut HashMap<String, ParsedDrv>,
) -> Result<&'a ParsedDrv, String> {
    if !cache.contains_key(drv_path) {
        let parsed = load_drv(vm, drv_path)?;
        cache.insert(drv_path.to_owned(), parsed);
    }
    Ok(&cache[drv_path])
}

fn primary_out_path(drv: &ParsedDrv) -> Option<String> {
    drv.outputs
        .get("out")
        .or_else(|| drv.outputs.values().next())
        .map(|(p, _, _)| p.clone())
        .filter(|p| !p.is_empty())
}

fn walk_pair(
    vm: &Vm,
    pair: &(String, String),
    depth: usize,
    max_depth: usize,
    parsed_cache: &mut HashMap<String, ParsedDrv>,
    visited: &mut HashMap<(String, String), NodeAnalysis>,
    reverse_edges: &mut HashMap<(String, String), Vec<(String, String)>>,
) -> Result<(), String> {
    if visited.contains_key(pair) || depth > max_depth {
        return Ok(());
    }

    let a = load_drv_cached(vm, &pair.0, parsed_cache)?.clone();
    let b = load_drv_cached(vm, &pair.1, parsed_cache)?.clone();
    let new_out = primary_out_path(&b);

    let mut direct_changes: Vec<DirectChange> = Vec::new();
    let mut renamed_paths: BTreeMap<String, String> = BTreeMap::new();

    // 1. Pair `inputDrvs` (exact short-name first, then `pname` across version bumps).
    let (paired_drvs, added_drvs, removed_drvs, output_changes) =
        pair_input_drvs(&a.input_drvs, &b.input_drvs);

    for (da, db) in &paired_drvs {
        if let (Ok(pa), Ok(pb)) = (
            load_drv_cached(vm, da, parsed_cache).cloned(),
            load_drv_cached(vm, db, parsed_cache).cloned(),
        ) {
            for (oname, (op_a, _, _)) in &pa.outputs {
                if let Some((op_b, _, _)) = pb.outputs.get(oname)
                    && !op_a.is_empty()
                    && !op_b.is_empty()
                    && op_a != op_b
                {
                    renamed_paths.insert(op_a.clone(), op_b.clone());
                }
            }
        }
    }

    // 2. Pair `inputSrcs` and diff their contents!
    let (paired_srcs, added_srcs, removed_srcs) = pair_input_srcs(&a.input_srcs, &b.input_srcs);
    for (sa, sb) in &paired_srcs {
        renamed_paths.insert(sa.clone(), sb.clone());
        let (summary, details, hint) = diff_input_source_contents(vm, sa, sb);
        direct_changes.push(DirectChange::InputSrcChanged {
            name: store_short_name(sb).to_owned(),
            old_path: sa.clone(),
            new_path: sb.clone(),
            summary,
            details,
            hint,
        });
    }
    for s in added_srcs {
        direct_changes.push(DirectChange::InputSrcAdded { path: s });
    }
    for s in removed_srcs {
        direct_changes.push(DirectChange::InputSrcRemoved { path: s });
    }

    // 3. Platform, builder, args (stripping cascading renamed input paths!)
    if a.platform != b.platform {
        direct_changes.push(DirectChange::Platform {
            old: a.platform.clone(),
            new: b.platform.clone(),
        });
    }
    if normalize_renamed(&a.builder, &renamed_paths) != b.builder {
        direct_changes.push(DirectChange::Builder {
            old: a.builder.clone(),
            new: b.builder.clone(),
        });
    }
    let norm_args_a: Vec<String> = a
        .args
        .iter()
        .map(|arg| normalize_renamed(arg, &renamed_paths))
        .collect();
    if norm_args_a != b.args {
        direct_changes.push(DirectChange::Args {
            old: a.args.clone(),
            new: b.args.clone(),
        });
    }

    // 4. `inputDrvs` genuinely added, removed, or output-set changed
    for (name, old_o, new_o) in output_changes {
        direct_changes.push(DirectChange::InputDrvOutputsChanged {
            name,
            old_outputs: old_o,
            new_outputs: new_o,
        });
    }
    for d in added_drvs {
        direct_changes.push(DirectChange::InputDrvAdded {
            name: drv_short_name(&d).to_owned(),
            drv_path: d,
        });
    }
    for d in removed_drvs {
        direct_changes.push(DirectChange::InputDrvRemoved {
            name: drv_short_name(&d).to_owned(),
            drv_path: d,
        });
    }

    // 5. Env vars (filtering self output paths and cascading renamed input paths!)
    let mut env_keys: BTreeSet<&str> = a
        .env
        .keys()
        .chain(b.env.keys())
        .map(String::as_str)
        .collect();
    for out_name in a.outputs.keys().chain(b.outputs.keys()) {
        env_keys.remove(out_name.as_str());
    }
    for k in env_keys {
        let va = a.env.get(k);
        let vb = b.env.get(k);
        if va == vb {
            continue;
        }
        match (va, vb) {
            (Some(sa), Some(sb)) => {
                let norm_a = normalize_renamed(sa, &renamed_paths);
                if norm_a != *sb {
                    let diff_lines = compact_text_diff(&norm_a, sb, MAX_DIFF_PREVIEW_LINES);
                    direct_changes.push(DirectChange::EnvChanged {
                        key: k.to_owned(),
                        old_preview: Some(preview_value(&norm_a)),
                        new_preview: Some(preview_value(sb)),
                        diff_lines,
                    });
                }
            }
            (Some(sa), None) => {
                direct_changes.push(DirectChange::EnvChanged {
                    key: k.to_owned(),
                    old_preview: Some(preview_value(sa)),
                    new_preview: None,
                    diff_lines: Vec::new(),
                });
            }
            (None, Some(sb)) => {
                direct_changes.push(DirectChange::EnvChanged {
                    key: k.to_owned(),
                    old_preview: None,
                    new_preview: Some(preview_value(sb)),
                    diff_lines: Vec::new(),
                });
            }
            (None, None) => {}
        }
    }

    visited.insert(
        pair.clone(),
        NodeAnalysis {
            new_out,
            direct_changes,
        },
    );

    // 6. Recurse into paired changed `inputDrvs` and record reverse edges child -> parent.
    for (da, db) in paired_drvs {
        if da == db {
            continue;
        }
        let child_pair = (da, db);
        reverse_edges
            .entry(child_pair.clone())
            .or_default()
            .push(pair.clone());
        walk_pair(
            vm,
            &child_pair,
            depth + 1,
            max_depth,
            parsed_cache,
            visited,
            reverse_edges,
        )?;
    }

    Ok(())
}

/// Pair `inputDrvs` by exact short name first, then by parsed `pname` (so version bumps like
/// `openssl-3.4.0.drv` -> `openssl-3.4.1.drv` are linked instead of reported as remove + add).
#[allow(clippy::type_complexity)]
fn pair_input_drvs(
    a: &BTreeMap<String, Vec<String>>,
    b: &BTreeMap<String, Vec<String>>,
) -> (
    Vec<(String, String)>,
    Vec<String>,
    Vec<String>,
    Vec<(String, Vec<String>, Vec<String>)>,
) {
    let mut paired: Vec<(String, String)> = Vec::new();
    let mut output_changes: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();

    // Remove identical drv paths first (still check if requested output sets changed!).
    let mut rem_a: BTreeSet<&str> = BTreeSet::new();
    let mut rem_b: BTreeSet<&str> = BTreeSet::new();
    for (k, outs_a) in a {
        if let Some(outs_b) = b.get(k) {
            if outs_a != outs_b {
                output_changes.push((drv_short_name(k).to_owned(), outs_a.clone(), outs_b.clone()));
            }
        } else {
            rem_a.insert(k.as_str());
        }
    }
    for k in b.keys() {
        if !a.contains_key(k) {
            rem_b.insert(k.as_str());
        }
    }

    // Pass 1: exact `drv_short_name` match (1-to-1)
    let mut by_short_a: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut by_short_b: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for &p in &rem_a {
        by_short_a.entry(drv_short_name(p)).or_default().push(p);
    }
    for &p in &rem_b {
        by_short_b.entry(drv_short_name(p)).or_default().push(p);
    }
    let mut matched_a: HashSet<&str> = HashSet::new();
    let mut matched_b: HashSet<&str> = HashSet::new();
    for (sname, la) in &by_short_a {
        if let Some(lb) = by_short_b.get(sname)
            && la.len() == 1
            && lb.len() == 1
        {
            paired.push((la[0].to_owned(), lb[0].to_owned()));
            matched_a.insert(la[0]);
            matched_b.insert(lb[0]);
        }
    }

    // Pass 2: parsed `pname` match across version bumps (1-to-1)
    let mut by_pname_a: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    let mut by_pname_b: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for &p in &rem_a {
        if !matched_a.contains(p) {
            let (pname, _) = parse_store_path_name(p.strip_suffix(".drv").unwrap_or(p));
            if !pname.is_empty() {
                by_pname_a.entry(pname).or_default().push(p);
            }
        }
    }
    for &p in &rem_b {
        if !matched_b.contains(p) {
            let (pname, _) = parse_store_path_name(p.strip_suffix(".drv").unwrap_or(p));
            if !pname.is_empty() {
                by_pname_b.entry(pname).or_default().push(p);
            }
        }
    }
    for (pname, la) in &by_pname_a {
        if let Some(lb) = by_pname_b.get(pname)
            && la.len() == 1
            && lb.len() == 1
        {
            paired.push((la[0].to_owned(), lb[0].to_owned()));
            matched_a.insert(la[0]);
            matched_b.insert(lb[0]);
        }
    }

    let removed: Vec<String> = rem_a
        .into_iter()
        .filter(|p| !matched_a.contains(p))
        .map(str::to_owned)
        .collect();
    let added: Vec<String> = rem_b
        .into_iter()
        .filter(|p| !matched_b.contains(p))
        .map(str::to_owned)
        .collect();

    (paired, added, removed, output_changes)
}

fn pair_input_srcs(
    a: &[String],
    b: &[String],
) -> (Vec<(String, String)>, Vec<String>, Vec<String>) {
    let sa: BTreeSet<&str> = a.iter().map(String::as_str).collect();
    let sb: BTreeSet<&str> = b.iter().map(String::as_str).collect();
    let only_a: Vec<&str> = sa.difference(&sb).copied().collect();
    let only_b: Vec<&str> = sb.difference(&sa).copied().collect();

    let mut paired = Vec::new();
    let mut matched_a: HashSet<&str> = HashSet::new();
    let mut matched_b: HashSet<&str> = HashSet::new();

    // Pass 1: exact short-name match (`source` <-> `source`, `default.nix` <-> `default.nix`)
    let mut by_short_a: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut by_short_b: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for &p in &only_a {
        by_short_a.entry(store_short_name(p)).or_default().push(p);
    }
    for &p in &only_b {
        by_short_b.entry(store_short_name(p)).or_default().push(p);
    }
    for (sname, la) in &by_short_a {
        if let Some(lb) = by_short_b.get(sname)
            && la.len() == 1
            && lb.len() == 1
        {
            paired.push((la[0].to_owned(), lb[0].to_owned()));
            matched_a.insert(la[0]);
            matched_b.insert(lb[0]);
        }
    }

    // Pass 2: parsed `pname` match (e.g. `openssl-3.4.0.tar.gz` <-> `openssl-3.4.1.tar.gz`)
    let mut by_pname_a: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    let mut by_pname_b: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for &p in &only_a {
        if !matched_a.contains(p) {
            let (pname, _) = parse_store_path_name(p);
            if !pname.is_empty() {
                by_pname_a.entry(pname).or_default().push(p);
            }
        }
    }
    for &p in &only_b {
        if !matched_b.contains(p) {
            let (pname, _) = parse_store_path_name(p);
            if !pname.is_empty() {
                by_pname_b.entry(pname).or_default().push(p);
            }
        }
    }
    for (pname, la) in &by_pname_a {
        if let Some(lb) = by_pname_b.get(pname)
            && la.len() == 1
            && lb.len() == 1
        {
            paired.push((la[0].to_owned(), lb[0].to_owned()));
            matched_a.insert(la[0]);
            matched_b.insert(lb[0]);
        }
    }

    let removed = only_a
        .into_iter()
        .filter(|p| !matched_a.contains(p))
        .map(str::to_owned)
        .collect();
    let added = only_b
        .into_iter()
        .filter(|p| !matched_b.contains(p))
        .map(str::to_owned)
        .collect();
    (paired, added, removed)
}

fn compute_blast_radius_and_chain(
    start: &DrvPair,
    target: &DrvPair,
    reverse_edges: &HashMap<DrvPair, Vec<DrvPair>>,
) -> (HashSet<DrvPair>, Vec<DrvPair>) {
    let mut visited: HashSet<(String, String)> = HashSet::new();
    let mut prev: HashMap<(String, String), (String, String)> = HashMap::new();
    let mut q: VecDeque<(String, String)> = VecDeque::new();

    visited.insert(start.clone());
    q.push_back(start.clone());

    while let Some(cur) = q.pop_front() {
        if let Some(parents) = reverse_edges.get(&cur) {
            for p in parents {
                if visited.insert(p.clone()) {
                    prev.insert(p.clone(), cur.clone());
                    q.push_back(p.clone());
                }
            }
        }
    }

    // Reconstruct shortest path `start -> ... -> target`
    let mut chain = Vec::new();
    if visited.contains(target) {
        let mut cur = target.clone();
        chain.push(cur.clone());
        while cur != *start {
            let Some(p) = prev.get(&cur) else {
                break;
            };
            cur = p.clone();
            chain.push(cur.clone());
        }
        chain.reverse();
    } else {
        chain.push(start.clone());
    }

    (visited, chain)
}

fn normalize_renamed(s: &str, renamed: &BTreeMap<String, String>) -> String {
    let mut out = s.to_owned();
    for (old_p, new_p) in renamed {
        if out.contains(old_p.as_str()) {
            out = out.replace(old_p.as_str(), new_p.as_str());
        }
    }
    out
}

enum ResolvedSource<'a> {
    InMemoryText(&'a str),
    HostPath {
        path: PathBuf,
        allowed: Option<&'a BTreeSet<PathBuf>>,
    },
    Unavailable,
}

fn resolve_input_source<'a>(vm: &'a Vm, store_path: &str) -> ResolvedSource<'a> {
    if let Some(tf) = vm.pending_text_files.get(store_path) {
        return ResolvedSource::InMemoryText(&tf.content);
    }
    if let Some(sp) = vm.pending_store_paths.get(store_path) {
        return ResolvedSource::HostPath {
            path: sp.fs_path.clone(),
            allowed: sp.allowed_files.as_ref(),
        };
    }
    if let Some(vmount) = vm.virtual_store_mounts.get(store_path) {
        return ResolvedSource::HostPath {
            path: vmount.host_root.clone(),
            allowed: None,
        };
    }
    let p = PathBuf::from(store_path);
    if p.exists() || p.symlink_metadata().is_ok() {
        return ResolvedSource::HostPath {
            path: p,
            allowed: None,
        };
    }
    ResolvedSource::Unavailable
}

fn diff_input_source_contents(
    vm: &Vm,
    old_store_path: &str,
    new_store_path: &str,
) -> (String, Vec<String>, Option<String>) {
    let old_src = resolve_input_source(vm, old_store_path);
    let new_src = resolve_input_source(vm, new_store_path);

    match (old_src, new_src) {
        (ResolvedSource::InMemoryText(a), ResolvedSource::InMemoryText(b)) => {
            diff_bytes_pair(a.as_bytes(), b.as_bytes())
        }
        (ResolvedSource::InMemoryText(a), ResolvedSource::HostPath { path, .. })
            if path.is_file() =>
        {
            match std::fs::read(&path) {
                Ok(b) => diff_bytes_pair(a.as_bytes(), &b),
                Err(_) => ("source content changed".to_owned(), Vec::new(), None),
            }
        }
        (ResolvedSource::HostPath { path, .. }, ResolvedSource::InMemoryText(b))
            if path.is_file() =>
        {
            match std::fs::read(&path) {
                Ok(a) => diff_bytes_pair(&a, b.as_bytes()),
                Err(_) => ("source content changed".to_owned(), Vec::new(), None),
            }
        }
        (
            ResolvedSource::HostPath {
                path: pa,
                allowed: aa,
            },
            ResolvedSource::HostPath {
                path: pb,
                allowed: ab,
            },
        ) => {
            let ma = std::fs::symlink_metadata(&pa);
            let mb = std::fs::symlink_metadata(&pb);
            match (ma, mb) {
                (Ok(ma), Ok(mb)) if ma.is_dir() && mb.is_dir() => {
                    diff_directory_sources(&pa, aa, &pb, ab)
                }
                (Ok(ma), Ok(mb)) if ma.is_file() && mb.is_file() => {
                    match (std::fs::read(&pa), std::fs::read(&pb)) {
                        (Ok(ba), Ok(bb)) => {
                            let (mut sum, det, hint) = diff_bytes_pair(&ba, &bb);
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::PermissionsExt as _;
                                let ea = (ma.permissions().mode() & 0o111) != 0;
                                let eb = (mb.permissions().mode() & 0o111) != 0;
                                if ea != eb {
                                    if ba == bb {
                                        sum = format!(
                                            "executable bit changed ({} -> {})",
                                            if ea { "+x" } else { "-x" },
                                            if eb { "+x" } else { "-x" }
                                        );
                                    } else {
                                        sum.push_str(&format!(
                                            ", mode {} -> {}",
                                            if ea { "+x" } else { "-x" },
                                            if eb { "+x" } else { "-x" }
                                        ));
                                    }
                                }
                            }
                            (sum, det, hint)
                        }
                        _ => ("file changed".to_owned(), Vec::new(), None),
                    }
                }
                (Ok(ma), Ok(mb)) if ma.file_type().is_symlink() && mb.file_type().is_symlink() => {
                    let ta = std::fs::read_link(&pa)
                        .map(|p| p.display().to_string())
                        .unwrap_or_default();
                    let tb = std::fs::read_link(&pb)
                        .map(|p| p.display().to_string())
                        .unwrap_or_default();
                    (
                        format!("symlink target changed: {ta} -> {tb}"),
                        Vec::new(),
                        None,
                    )
                }
                _ => ("source tree/type changed".to_owned(), Vec::new(), None),
            }
        }
        _ => (
            "source hash changed (content not present locally)".to_owned(),
            Vec::new(),
            None,
        ),
    }
}

fn diff_bytes_pair(a: &[u8], b: &[u8]) -> (String, Vec<String>, Option<String>) {
    if a == b {
        return (
            "identical bytes (metadata/mode changed)".to_owned(),
            Vec::new(),
            None,
        );
    }
    let is_text = a.len() <= MAX_TEXT_DIFF_BYTES
        && b.len() <= MAX_TEXT_DIFF_BYTES
        && !a.contains(&0)
        && !b.contains(&0);
    if is_text && let (Ok(sa), Ok(sb)) = (std::str::from_utf8(a), std::str::from_utf8(b)) {
        let diff_lines = compact_text_diff(sa, sb, MAX_DIFF_PREVIEW_LINES);
        let (added, removed) = count_line_delta(sa, sb);
        return (
            format!("text file changed (+{added}/-{removed} lines)"),
            diff_lines,
            None,
        );
    }
    // Binary / single-byte diff!
    let first_diff = a
        .iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()));
    let byte_detail = match (a.get(first_diff), b.get(first_diff)) {
        (Some(ba), Some(bb)) => {
            format!("first diff at byte 0x{first_diff:x} (0x{ba:02x} -> 0x{bb:02x})")
        }
        (Some(ba), None) => format!("truncated at byte 0x{first_diff:x} (was 0x{ba:02x})"),
        (None, Some(bb)) => format!("extended at byte 0x{first_diff:x} (added 0x{bb:02x})"),
        (None, None) => String::new(),
    };
    (
        format!(
            "binary file changed ({} B -> {} B, {byte_detail})",
            a.len(),
            b.len()
        ),
        Vec::new(),
        None,
    )
}

#[derive(Clone, Debug)]
enum DirEntryInfo {
    File { path: PathBuf, len: u64, exec: bool },
    Symlink { target: PathBuf },
    Dir,
}

fn collect_dir_entries(
    root: &Path,
    allowed: Option<&BTreeSet<PathBuf>>,
) -> (BTreeMap<String, DirEntryInfo>, bool) {
    let mut map = BTreeMap::new();
    let mut truncated = false;
    let mut stack: Vec<(PathBuf, String)> = vec![(root.to_path_buf(), String::new())];

    while let Some((dir, rel_prefix)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<_> = rd.flatten().collect();
        children.sort_by_key(|e| e.file_name());
        for ent in children {
            if map.len() >= MAX_DIR_ENTRIES {
                truncated = true;
                return (map, truncated);
            }
            let p = ent.path();
            if let Some(allow) = allowed
                && !allow.contains(&p)
            {
                continue;
            }
            let fname = ent.file_name().to_string_lossy().into_owned();
            let rel = if rel_prefix.is_empty() {
                fname
            } else {
                format!("{rel_prefix}/{fname}")
            };
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                let target = std::fs::read_link(&p).unwrap_or_default();
                map.insert(rel, DirEntryInfo::Symlink { target });
            } else if meta.is_dir() {
                map.insert(rel.clone(), DirEntryInfo::Dir);
                stack.push((p, rel));
            } else if meta.is_file() {
                #[cfg(unix)]
                let exec = {
                    use std::os::unix::fs::PermissionsExt as _;
                    (meta.permissions().mode() & 0o111) != 0
                };
                #[cfg(not(unix))]
                let exec = false;
                map.insert(
                    rel,
                    DirEntryInfo::File {
                        path: p,
                        len: meta.len(),
                        exec,
                    },
                );
            }
        }
    }
    (map, truncated)
}

fn looks_like_non_code_source_file(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    let base = lower.rsplit('/').next().unwrap_or(&lower);
    base == "readme.md"
        || base == "changelog.md"
        || base == "license"
        || base == "flake.lock"
        || base == ".envrc"
        || base == "result"
        || base.starts_with("result-")
        || lower.starts_with("docs/")
        || lower.starts_with(".git/")
        || base == ".git"
}

fn diff_directory_sources(
    root_a: &Path,
    allowed_a: Option<&BTreeSet<PathBuf>>,
    root_b: &Path,
    allowed_b: Option<&BTreeSet<PathBuf>>,
) -> (String, Vec<String>, Option<String>) {
    let (map_a, trunc_a) = collect_dir_entries(root_a, allowed_a);
    let (map_b, trunc_b) = collect_dir_entries(root_b, allowed_b);

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut modified: Vec<(String, String, Vec<String>)> = Vec::new();
    let mut non_code_hits: Vec<String> = Vec::new();

    for (rel, eb) in &map_b {
        match map_a.get(rel) {
            None => {
                if !matches!(eb, DirEntryInfo::Dir) {
                    added.push(rel.clone());
                    if looks_like_non_code_source_file(rel) {
                        non_code_hits.push(rel.clone());
                    }
                }
            }
            Some(ea) => match (ea, eb) {
                (
                    DirEntryInfo::File {
                        path: pa,
                        len: la,
                        exec: xa,
                    },
                    DirEntryInfo::File {
                        path: pb,
                        len: lb,
                        exec: xb,
                    },
                ) => {
                    let bytes_diff = if la != lb {
                        true
                    } else if let (Ok(ba), Ok(bb)) = (std::fs::read(pa), std::fs::read(pb)) {
                        ba != bb
                    } else {
                        false
                    };
                    if bytes_diff || xa != xb {
                        let (desc, preview) = if bytes_diff {
                            match (std::fs::read(pa), std::fs::read(pb)) {
                                (Ok(ba), Ok(bb)) => {
                                    let (s, d, _) = diff_bytes_pair(&ba, &bb);
                                    (s, d)
                                }
                                _ => ("modified".to_owned(), Vec::new()),
                            }
                        } else {
                            (
                                format!(
                                    "mode {} -> {}",
                                    if *xa { "+x" } else { "-x" },
                                    if *xb { "+x" } else { "-x" }
                                ),
                                Vec::new(),
                            )
                        };
                        if looks_like_non_code_source_file(rel) {
                            non_code_hits.push(rel.clone());
                        }
                        modified.push((rel.clone(), desc, preview));
                    }
                }
                (DirEntryInfo::Symlink { target: ta }, DirEntryInfo::Symlink { target: tb })
                    if ta != tb =>
                {
                    modified.push((
                        rel.clone(),
                        format!("symlink {} -> {}", ta.display(), tb.display()),
                        Vec::new(),
                    ));
                }
                (DirEntryInfo::Dir, DirEntryInfo::Dir) => {}
                (DirEntryInfo::Symlink { .. }, DirEntryInfo::Symlink { .. }) => {}
                _ => {
                    modified.push((rel.clone(), "entry type changed".to_owned(), Vec::new()));
                }
            },
        }
    }
    for (rel, ea) in &map_a {
        if !map_b.contains_key(rel) && !matches!(ea, DirEntryInfo::Dir) {
            removed.push(rel.clone());
            if looks_like_non_code_source_file(rel) {
                non_code_hits.push(rel.clone());
            }
        }
    }

    let mut summary_parts = Vec::new();
    if !modified.is_empty() {
        summary_parts.push(format!("{} modified", modified.len()));
    }
    if !added.is_empty() {
        summary_parts.push(format!("{} added", added.len()));
    }
    if !removed.is_empty() {
        summary_parts.push(format!("{} removed", removed.len()));
    }
    if trunc_a || trunc_b {
        summary_parts.push("tree scan capped".to_owned());
    }
    let summary = if summary_parts.is_empty() {
        "directory tree changed".to_owned()
    } else {
        format!("directory diff ({})", summary_parts.join(", "))
    };

    let mut details = Vec::new();
    for rel in added.iter().take(6) {
        details.push(format!("+ {rel}"));
    }
    if added.len() > 6 {
        details.push(format!("  ... and {} more added file(s)", added.len() - 6));
    }
    for rel in removed.iter().take(6) {
        details.push(format!("- {rel}"));
    }
    if removed.len() > 6 {
        details.push(format!(
            "  ... and {} more removed file(s)",
            removed.len() - 6
        ));
    }
    for (idx, (rel, desc, preview)) in modified.iter().take(6).enumerate() {
        details.push(format!("~ {rel} ({desc})"));
        if idx < 2 {
            for line in preview.iter().take(4) {
                details.push(format!("    {line}"));
            }
        }
    }
    if modified.len() > 6 {
        details.push(format!(
            "  ... and {} more modified file(s)",
            modified.len() - 6
        ));
    }

    let hint = if !non_code_hits.is_empty() && modified.len() + added.len() + removed.len() <= 10 {
        Some(format!(
            "non-code file ({}) invalidated this directory source — consider `lib.fileset` or `cleanSourceWith`",
            non_code_hits[0]
        ))
    } else {
        None
    };

    (summary, details, hint)
}

fn count_line_delta(a: &str, b: &str) -> (usize, usize) {
    let mut ca: HashMap<&str, usize> = HashMap::new();
    for l in a.lines() {
        *ca.entry(l).or_insert(0) += 1;
    }
    let mut added = 0usize;
    for l in b.lines() {
        if let Some(cnt) = ca.get_mut(l)
            && *cnt > 0
        {
            *cnt -= 1;
        } else {
            added += 1;
        }
    }
    let removed: usize = ca.values().sum();
    (added, removed)
}

fn compact_text_diff(a: &str, b: &str, max_lines: usize) -> Vec<String> {
    if !a.contains('\n') && !b.contains('\n') {
        return vec![
            format!("- {}", preview_value(a)),
            format!("+ {}", preview_value(b)),
        ];
    }
    let la: Vec<&str> = a.lines().collect();
    let lb: Vec<&str> = b.lines().collect();
    let sa: HashSet<&str> = la.iter().copied().collect();
    let sb: HashSet<&str> = lb.iter().copied().collect();
    let mut out = Vec::new();
    for line in &la {
        if !sb.contains(line) {
            out.push(format!("- {}", truncate_line(line, 120)));
            if out.len() >= max_lines / 2 {
                break;
            }
        }
    }
    for line in &lb {
        if !sa.contains(line) {
            out.push(format!("+ {}", truncate_line(line, 120)));
            if out.len() >= max_lines {
                break;
            }
        }
    }
    out
}

fn truncate_line(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_owned()
    } else {
        let clipped: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{clipped}…")
    }
}

fn preview_value(s: &str) -> String {
    if s.len() <= 140 && !s.contains('\n') {
        format!("{s:?}")
    } else {
        let first = s.lines().next().unwrap_or("");
        format!(
            "{:?}… ({} bytes, {} lines)",
            truncate_line(first, 80),
            s.len(),
            s.lines().count()
        )
    }
}

fn store_short_name(store_path: &str) -> &str {
    let base = store_path.rsplit('/').next().unwrap_or(store_path);
    if base.len() > 33 && base.as_bytes()[32] == b'-' {
        &base[33..]
    } else {
        base
    }
}

fn drv_short_name(drv_path: &str) -> &str {
    let short = store_short_name(drv_path);
    short.strip_suffix(".drv").unwrap_or(short)
}

/// Format a [`WhyRebuildReport`] for terminal or plain stdout.
pub fn format_why_rebuild(
    report: &WhyRebuildReport,
    top: usize,
    show_chains: bool,
    color: bool,
) -> String {
    let (bold, dim, red, green, yellow, cyan, reset) = if color {
        (
            "\x1b[1m", "\x1b[2m", "\x1b[31m", "\x1b[32m", "\x1b[33m", "\x1b[36m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{bold}jix why-rebuild{reset}: {} → {}",
        report.old_label, report.new_label
    );
    if report.identical {
        let _ = writeln!(
            out,
            "{green}✓ Derivations are identical (no rebuild triggered).{reset}"
        );
        let _ = writeln!(out, "  {dim}{}{reset}", report.new_drv);
        return out;
    }

    let cache_summary = match (report.total_uncached_drvs, report.total_cached_drvs) {
        (Some(u), Some(c)) => format!(" · {red}{u} uncached{reset}, {green}{c} cached{reset}"),
        _ => String::new(),
    };
    let _ = writeln!(
        out,
        "  {bold}Impact:{reset} {} derivation(s) changed{cache_summary} · {} root cause(s) found\n",
        report.total_changed_drvs,
        report.root_causes.len()
    );

    if report.root_causes.is_empty() {
        let _ = writeln!(
            out,
            "  {yellow}(No direct root cause isolated within max_depth; try `--max-depth 96` or `jix why-changed`.){reset}"
        );
        return out;
    }

    let limit = if top == 0 {
        report.root_causes.len()
    } else {
        top.min(report.root_causes.len())
    };

    for (idx, rc) in report.root_causes.iter().take(limit).enumerate() {
        let impact_badge = match rc.uncached_drvs {
            Some(u) if u > 0 => format!(
                "invalidates {bold}{}{reset} drv(s) ({red}{u} uncached{reset})",
                rc.invalidated_drvs
            ),
            Some(0) => format!(
                "invalidates {bold}{}{reset} drv(s) ({green}all cached{reset})",
                rc.invalidated_drvs
            ),
            _ => format!("invalidates {bold}{}{reset} drv(s)", rc.invalidated_drvs),
        };
        let ver_transition = if rc.old_name != rc.new_name {
            format!("{} → {}", rc.old_name, rc.new_name)
        } else {
            rc.new_name.clone()
        };

        let _ = writeln!(
            out,
            "{bold}#{:<2}{reset} {cyan}{ver_transition}{reset}  [{impact_badge}]",
            idx + 1
        );

        for ch in &rc.changes {
            match ch {
                DirectChange::Platform { old, new } => {
                    let _ = writeln!(
                        out,
                        "    • platform: {red}{old}{reset} → {green}{new}{reset}"
                    );
                }
                DirectChange::Builder { old, new } => {
                    let _ = writeln!(
                        out,
                        "    • builder: {red}{old}{reset} → {green}{new}{reset}"
                    );
                }
                DirectChange::Args { old, new } => {
                    let _ = writeln!(out, "    • args changed:");
                    let _ = writeln!(out, "      {red}- {old:?}{reset}");
                    let _ = writeln!(out, "      {green}+ {new:?}{reset}");
                }
                DirectChange::EnvChanged {
                    key,
                    old_preview,
                    new_preview,
                    diff_lines,
                } => match (old_preview, new_preview) {
                    (Some(op), Some(np)) if diff_lines.len() <= 2 => {
                        let _ = writeln!(
                            out,
                            "    • env {bold}{key}{reset}: {red}{op}{reset} → {green}{np}{reset}"
                        );
                    }
                    (Some(_), Some(_)) => {
                        let _ = writeln!(out, "    • env {bold}{key}{reset} changed:");
                        for dl in diff_lines {
                            let col = if dl.starts_with('-') {
                                red
                            } else if dl.starts_with('+') {
                                green
                            } else {
                                dim
                            };
                            let _ = writeln!(out, "      {col}{dl}{reset}");
                        }
                    }
                    (Some(op), None) => {
                        let _ = writeln!(
                            out,
                            "    • env {bold}{key}{reset} removed: {red}{op}{reset}"
                        );
                    }
                    (None, Some(np)) => {
                        let _ = writeln!(
                            out,
                            "    • env {bold}{key}{reset} added: {green}{np}{reset}"
                        );
                    }
                    (None, None) => {}
                },
                DirectChange::InputSrcChanged {
                    name,
                    summary,
                    details,
                    hint,
                    ..
                } => {
                    let _ = writeln!(out, "    • inputSrc {bold}{name}{reset}: {summary}");
                    for d in details {
                        let col = if d.starts_with('+') {
                            green
                        } else if d.starts_with('-') {
                            red
                        } else if d.starts_with('~') {
                            yellow
                        } else {
                            dim
                        };
                        let _ = writeln!(out, "      {col}{d}{reset}");
                    }
                    if let Some(h) = hint {
                        let _ = writeln!(out, "      {yellow}hint: {h}{reset}");
                    }
                }
                DirectChange::InputSrcAdded { path } => {
                    let _ = writeln!(
                        out,
                        "    • inputSrc added: {green}{}{reset}",
                        store_short_name(path)
                    );
                }
                DirectChange::InputSrcRemoved { path } => {
                    let _ = writeln!(
                        out,
                        "    • inputSrc removed: {red}{}{reset}",
                        store_short_name(path)
                    );
                }
                DirectChange::InputDrvAdded { name, .. } => {
                    let _ = writeln!(out, "    • dependency added: {green}+{name}{reset}");
                }
                DirectChange::InputDrvRemoved { name, .. } => {
                    let _ = writeln!(out, "    • dependency removed: {red}-{name}{reset}");
                }
                DirectChange::InputDrvOutputsChanged {
                    name,
                    old_outputs,
                    new_outputs,
                } => {
                    let _ = writeln!(
                        out,
                        "    • dependency outputs changed ({name}): {old_outputs:?} → {new_outputs:?}"
                    );
                }
            }
        }

        if show_chains && rc.shortest_chain.len() > 1 {
            let chain_str = if rc.shortest_chain.len() <= 6 {
                rc.shortest_chain.join(" → ")
            } else {
                format!(
                    "{} → {} → … ({} hops) … → {}",
                    rc.shortest_chain[0],
                    rc.shortest_chain[1],
                    rc.shortest_chain.len() - 3,
                    rc.shortest_chain[rc.shortest_chain.len() - 1]
                )
            };
            let _ = writeln!(out, "    {dim}chain: {chain_str}{reset}");
        }
        out.push('\n');
    }

    if report.root_causes.len() > limit {
        let _ = writeln!(
            out,
            "{dim}... and {} more root cause(s) (pass `--top 0` to show all){reset}",
            report.root_causes.len() - limit
        );
    }

    out
}

fn md_escape_cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

fn summarize_primary_trigger(rc: &RebuildRootCause) -> String {
    let Some(first) = rc.changes.first() else {
        return "changed".to_owned();
    };
    let head = match first {
        DirectChange::Platform { old, new } => format!("platform `{old}` → `{new}`"),
        DirectChange::Builder { .. } => "builder changed".to_owned(),
        DirectChange::Args { .. } => "builder args changed".to_owned(),
        DirectChange::EnvChanged {
            key,
            old_preview,
            new_preview,
            ..
        } => match (old_preview, new_preview) {
            (Some(_), Some(_)) => format!("env `{key}` changed"),
            (Some(_), None) => format!("env `{key}` removed"),
            (None, Some(_)) => format!("env `{key}` added"),
            (None, None) => format!("env `{key}`"),
        },
        DirectChange::InputSrcChanged { name, summary, .. } => {
            format!("inputSrc `{name}` ({summary})")
        }
        DirectChange::InputSrcAdded { path } => {
            format!("inputSrc `+{}`", store_short_name(path))
        }
        DirectChange::InputSrcRemoved { path } => {
            format!("inputSrc `-{}`", store_short_name(path))
        }
        DirectChange::InputDrvAdded { name, .. } => format!("dep `+{name}`"),
        DirectChange::InputDrvRemoved { name, .. } => format!("dep `-{name}`"),
        DirectChange::InputDrvOutputsChanged { name, .. } => {
            format!("dep `{name}` outputs changed")
        }
    };
    if rc.changes.len() > 1 {
        format!("{head} (+{} more)", rc.changes.len() - 1)
    } else {
        head
    }
}

/// Format a [`WhyRebuildReport`] as GitHub/GitLab PR-comment Markdown with an impact
/// summary table and collapsible `<details>` blocks for each root cause.
pub fn format_why_rebuild_markdown(
    report: &WhyRebuildReport,
    top: usize,
    show_chains: bool,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "## `jix why-rebuild`: `{}` → `{}`\n",
        report.old_label, report.new_label
    );

    if report.identical {
        let _ = writeln!(
            out,
            "> **No rebuild triggered** — derivations are identical (`{}`).",
            report.new_drv
        );
        return out;
    }

    let _ = writeln!(out, "| Metric | Count |");
    let _ = writeln!(out, "| --- | ---: |");
    let _ = writeln!(
        out,
        "| Changed derivations | **{}** |",
        report.total_changed_drvs
    );
    if let (Some(u), Some(c)) = (report.total_uncached_drvs, report.total_cached_drvs) {
        let _ = writeln!(out, "| Uncached (will build) | **{u}** |");
        let _ = writeln!(out, "| Cached (substitutable / local) | {c} |");
    }
    let _ = writeln!(
        out,
        "| Root causes isolated | **{}** |\n",
        report.root_causes.len()
    );

    if report.root_causes.is_empty() {
        let _ = writeln!(
            out,
            "> No direct root cause isolated within `max_depth`; try `--max-depth 96` or `jix why-changed`."
        );
        return out;
    }

    let limit = if top == 0 {
        report.root_causes.len()
    } else {
        top.min(report.root_causes.len())
    };
    let has_cache_info = report.total_uncached_drvs.is_some();

    if has_cache_info {
        let _ = writeln!(
            out,
            "| # | Root Cause | Invalidated | Uncached | Primary Trigger |"
        );
        let _ = writeln!(out, "| ---: | --- | ---: | ---: | --- |");
    } else {
        let _ = writeln!(out, "| # | Root Cause | Invalidated | Primary Trigger |");
        let _ = writeln!(out, "| ---: | --- | ---: | --- |");
    }

    for (idx, rc) in report.root_causes.iter().take(limit).enumerate() {
        let ver = if rc.old_name != rc.new_name {
            format!("`{}` → `{}`", rc.old_name, rc.new_name)
        } else {
            format!("`{}`", rc.new_name)
        };
        let trigger = md_escape_cell(&summarize_primary_trigger(rc));
        if has_cache_info {
            let unc = rc
                .uncached_drvs
                .map(|u| u.to_string())
                .unwrap_or_else(|| "—".to_owned());
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} |",
                idx + 1,
                md_escape_cell(&ver),
                rc.invalidated_drvs,
                unc,
                trigger
            );
        } else {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} |",
                idx + 1,
                md_escape_cell(&ver),
                rc.invalidated_drvs,
                trigger
            );
        }
    }
    out.push('\n');

    for (idx, rc) in report.root_causes.iter().take(limit).enumerate() {
        let ver_html = if rc.old_name != rc.new_name {
            format!(
                "<code>{}</code> → <code>{}</code>",
                rc.old_name, rc.new_name
            )
        } else {
            format!("<code>{}</code>", rc.new_name)
        };
        let badge = match rc.uncached_drvs {
            Some(u) if u > 0 => format!(
                "invalidates <strong>{}</strong> drv(s), <strong>{u}</strong> uncached",
                rc.invalidated_drvs
            ),
            Some(0) => format!(
                "invalidates <strong>{}</strong> drv(s), all cached",
                rc.invalidated_drvs
            ),
            _ => format!(
                "invalidates <strong>{}</strong> drv(s)",
                rc.invalidated_drvs
            ),
        };
        let _ = writeln!(
            out,
            "<details>\n<summary><strong>#{}</strong> {ver_html} — {badge}</summary>\n",
            idx + 1
        );

        for ch in &rc.changes {
            match ch {
                DirectChange::Platform { old, new } => {
                    let _ = writeln!(out, "- **platform**: `{old}` → `{new}`");
                }
                DirectChange::Builder { old, new } => {
                    let _ = writeln!(out, "- **builder**: `{old}` → `{new}`");
                }
                DirectChange::Args { old, new } => {
                    let _ = writeln!(out, "- **args** changed:");
                    let _ = writeln!(out, "```diff\n- {old:?}\n+ {new:?}\n```");
                }
                DirectChange::EnvChanged {
                    key,
                    old_preview,
                    new_preview,
                    diff_lines,
                } => match (old_preview, new_preview) {
                    (Some(op), Some(np)) if diff_lines.len() <= 2 => {
                        let _ = writeln!(out, "- **env `{key}`**: `{op}` → `{np}`");
                    }
                    (Some(_), Some(_)) => {
                        let _ = writeln!(out, "- **env `{key}`** changed:");
                        let _ = writeln!(out, "```diff");
                        for dl in diff_lines {
                            let _ = writeln!(out, "{dl}");
                        }
                        let _ = writeln!(out, "```");
                    }
                    (Some(op), None) => {
                        let _ = writeln!(out, "- **env `{key}`** removed: `{op}`");
                    }
                    (None, Some(np)) => {
                        let _ = writeln!(out, "- **env `{key}`** added: `{np}`");
                    }
                    (None, None) => {}
                },
                DirectChange::InputSrcChanged {
                    name,
                    summary,
                    details,
                    hint,
                    ..
                } => {
                    let _ = writeln!(out, "- **inputSrc `{name}`**: {summary}");
                    if !details.is_empty() {
                        let _ = writeln!(out, "```diff");
                        for d in details {
                            let _ = writeln!(out, "{d}");
                        }
                        let _ = writeln!(out, "```");
                    }
                    if let Some(h) = hint {
                        let _ = writeln!(out, "  > **Hint:** {h}");
                    }
                }
                DirectChange::InputSrcAdded { path } => {
                    let _ = writeln!(out, "- **inputSrc added**: `{}`", store_short_name(path));
                }
                DirectChange::InputSrcRemoved { path } => {
                    let _ = writeln!(out, "- **inputSrc removed**: `{}`", store_short_name(path));
                }
                DirectChange::InputDrvAdded { name, .. } => {
                    let _ = writeln!(out, "- **dependency added**: `+{name}`");
                }
                DirectChange::InputDrvRemoved { name, .. } => {
                    let _ = writeln!(out, "- **dependency removed**: `-{name}`");
                }
                DirectChange::InputDrvOutputsChanged {
                    name,
                    old_outputs,
                    new_outputs,
                } => {
                    let _ = writeln!(
                        out,
                        "- **dependency outputs changed (`{name}`)**: `{old_outputs:?}` → `{new_outputs:?}`"
                    );
                }
            }
        }

        if show_chains && rc.shortest_chain.len() > 1 {
            let chain_str = rc.shortest_chain.join(" → ");
            let _ = writeln!(out, "\n**Shortest chain:** `{chain_str}`");
        }
        let _ = writeln!(out, "\n</details>\n");
    }

    if report.root_causes.len() > limit {
        let _ = writeln!(
            out,
            "_… and {} more root cause(s) (pass `--top 0` to include all)._",
            report.root_causes.len() - limit
        );
    }

    out
}

// ============================================================================
// Interactive Split-Pane TUI (`jix why-rebuild --tui`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhyRebuildSortMode {
    Uncached,
    BlastRadius,
    Name,
}

impl WhyRebuildSortMode {
    pub fn next(self) -> Self {
        match self {
            Self::Uncached => Self::BlastRadius,
            Self::BlastRadius => Self::Name,
            Self::Name => Self::Uncached,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Uncached => "uncached",
            Self::BlastRadius => "blast-radius",
            Self::Name => "name",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WhyRebuildTuiAction {
    Continue,
    Quit,
    OpenEditor(PathBuf),
}

pub struct WhyRebuildTuiState {
    pub report: WhyRebuildReport,
    pub source_fs_paths: HashMap<String, PathBuf>,
    pub sort: WhyRebuildSortMode,
    pub cursor: usize,
    pub scroll: usize,
    pub detail_scroll: usize,
    pub search_query: String,
    pub search_editing: bool,
    pub full_chain: bool,
    pub status_message: Option<String>,
}

impl WhyRebuildTuiState {
    pub fn new(report: WhyRebuildReport, source_fs_paths: HashMap<String, PathBuf>) -> Self {
        let sort = if report.total_uncached_drvs.is_some() {
            WhyRebuildSortMode::Uncached
        } else {
            WhyRebuildSortMode::BlastRadius
        };
        Self {
            report,
            source_fs_paths,
            sort,
            cursor: 0,
            scroll: 0,
            detail_scroll: 0,
            search_query: String::new(),
            search_editing: false,
            full_chain: false,
            status_message: None,
        }
    }

    pub fn visible_indices(&self) -> Vec<usize> {
        let q = self.search_query.trim().to_ascii_lowercase();
        let mut indices: Vec<usize> = self
            .report
            .root_causes
            .iter()
            .enumerate()
            .filter(|(_, rc)| {
                if q.is_empty() {
                    return true;
                }
                if rc.name.to_ascii_lowercase().contains(&q)
                    || rc.old_name.to_ascii_lowercase().contains(&q)
                    || rc.new_name.to_ascii_lowercase().contains(&q)
                    || rc
                        .shortest_chain
                        .iter()
                        .any(|hop| hop.to_ascii_lowercase().contains(&q))
                {
                    return true;
                }
                rc.changes.iter().any(|ch| match ch {
                    DirectChange::EnvChanged { key, .. } => key.to_ascii_lowercase().contains(&q),
                    DirectChange::InputSrcChanged {
                        name,
                        summary,
                        details,
                        ..
                    } => {
                        name.to_ascii_lowercase().contains(&q)
                            || summary.to_ascii_lowercase().contains(&q)
                            || details.iter().any(|d| d.to_ascii_lowercase().contains(&q))
                    }
                    DirectChange::InputDrvAdded { name, .. }
                    | DirectChange::InputDrvRemoved { name, .. }
                    | DirectChange::InputDrvOutputsChanged { name, .. } => {
                        name.to_ascii_lowercase().contains(&q)
                    }
                    DirectChange::InputSrcAdded { path }
                    | DirectChange::InputSrcRemoved { path } => {
                        path.to_ascii_lowercase().contains(&q)
                    }
                    DirectChange::Platform { old, new } | DirectChange::Builder { old, new } => {
                        old.to_ascii_lowercase().contains(&q)
                            || new.to_ascii_lowercase().contains(&q)
                    }
                    DirectChange::Args { .. } => "args".contains(&q),
                })
            })
            .map(|(i, _)| i)
            .collect();

        indices.sort_by(|&ia, &ib| {
            let a = &self.report.root_causes[ia];
            let b = &self.report.root_causes[ib];
            match self.sort {
                WhyRebuildSortMode::Uncached => b
                    .uncached_drvs
                    .unwrap_or(0)
                    .cmp(&a.uncached_drvs.unwrap_or(0))
                    .then_with(|| b.invalidated_drvs.cmp(&a.invalidated_drvs))
                    .then_with(|| a.name.cmp(&b.name)),
                WhyRebuildSortMode::BlastRadius => b
                    .invalidated_drvs
                    .cmp(&a.invalidated_drvs)
                    .then_with(|| {
                        b.uncached_drvs
                            .unwrap_or(0)
                            .cmp(&a.uncached_drvs.unwrap_or(0))
                    })
                    .then_with(|| a.name.cmp(&b.name)),
                WhyRebuildSortMode::Name => a
                    .name
                    .cmp(&b.name)
                    .then_with(|| b.invalidated_drvs.cmp(&a.invalidated_drvs)),
            }
        });
        indices
    }

    pub fn selected_cause(&self) -> Option<&RebuildRootCause> {
        let vis = self.visible_indices();
        vis.get(self.cursor)
            .and_then(|&i| self.report.root_causes.get(i))
    }

    pub fn selected_editable_path(&self) -> Option<PathBuf> {
        let rc = self.selected_cause()?;
        for ch in &rc.changes {
            if let DirectChange::InputSrcChanged {
                new_path, details, ..
            } = ch
            {
                if let Some(fs_root) = self.source_fs_paths.get(new_path) {
                    if fs_root.is_file() {
                        return Some(fs_root.clone());
                    }
                    if fs_root.is_dir() {
                        // Prefer the first modified or added relative file inside the changed source directory!
                        for d in details {
                            let rel = d
                                .strip_prefix("~ ")
                                .or_else(|| d.strip_prefix("+ "))
                                .and_then(|rest| rest.split(" (").next())
                                .map(str::trim);
                            if let Some(rel_path) = rel {
                                let candidate = fs_root.join(rel_path);
                                if candidate.is_file() {
                                    return Some(candidate);
                                }
                            }
                        }
                        return Some(fs_root.clone());
                    }
                }
                let p = Path::new(new_path);
                if p.exists() {
                    return Some(p.to_path_buf());
                }
            }
        }
        let drv = Path::new(&rc.new_drv);
        if drv.exists() {
            return Some(drv.to_path_buf());
        }
        None
    }

    pub fn adjust_scroll(&mut self, visible_rows: usize) {
        let rows = visible_rows.max(1);
        let len = self.visible_indices().len();
        if len == 0 {
            self.cursor = 0;
            self.scroll = 0;
            return;
        }
        if self.cursor >= len {
            self.cursor = len - 1;
        }
        if self.cursor < self.scroll {
            self.scroll = self.cursor;
        } else if self.cursor >= self.scroll + rows {
            self.scroll = self.cursor + 1 - rows;
        }
    }

    pub fn handle_event(
        &mut self,
        key: Key,
        ch: Option<char>,
        visible_rows: usize,
    ) -> WhyRebuildTuiAction {
        self.status_message = None;
        let page = visible_rows.max(1);

        if self.search_editing {
            match key {
                Key::Enter => {
                    self.search_editing = false;
                    self.adjust_scroll(page);
                }
                Key::Quit => {
                    self.search_editing = false;
                    self.search_query.clear();
                    self.cursor = 0;
                    self.scroll = 0;
                    self.detail_scroll = 0;
                }
                Key::Back => {
                    self.search_query.pop();
                    self.cursor = 0;
                    self.scroll = 0;
                    self.detail_scroll = 0;
                }
                _ => {
                    if let Some(c) = ch
                        && !c.is_control()
                    {
                        self.search_query.push(c);
                        self.cursor = 0;
                        self.scroll = 0;
                        self.detail_scroll = 0;
                    }
                }
            }
            return WhyRebuildTuiAction::Continue;
        }

        let len = self.visible_indices().len();
        match key {
            Key::Quit => {
                if !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.cursor = 0;
                    self.scroll = 0;
                    self.detail_scroll = 0;
                    return WhyRebuildTuiAction::Continue;
                }
                return WhyRebuildTuiAction::Quit;
            }
            Key::Search => self.search_editing = true,
            Key::ToggleSort => {
                self.sort = self.sort.next();
                self.cursor = 0;
                self.scroll = 0;
                self.detail_scroll = 0;
                self.status_message = Some(format!("Sorted by {}", self.sort.label()));
            }
            Key::Enter => {
                self.full_chain = !self.full_chain;
            }
            Key::Down => {
                if len > 0 && self.cursor + 1 < len {
                    self.cursor += 1;
                    self.detail_scroll = 0;
                }
                self.adjust_scroll(page);
            }
            Key::Up => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.detail_scroll = 0;
                }
                self.adjust_scroll(page);
            }
            Key::PageDown => {
                if len > 0 {
                    self.cursor = (self.cursor + page).min(len - 1);
                    self.detail_scroll = 0;
                }
                self.adjust_scroll(page);
            }
            Key::PageUp => {
                self.cursor = self.cursor.saturating_sub(page);
                self.detail_scroll = 0;
                self.adjust_scroll(page);
            }
            Key::Home => {
                self.cursor = 0;
                self.scroll = 0;
                self.detail_scroll = 0;
            }
            Key::End => {
                if len > 0 {
                    self.cursor = len - 1;
                    self.detail_scroll = 0;
                }
                self.adjust_scroll(page);
            }
            Key::Edit => {
                if let Some(path) = self.selected_editable_path() {
                    return WhyRebuildTuiAction::OpenEditor(path);
                }
                self.status_message = Some(
                    "No local source file or .drv on disk for selected root cause.".to_owned(),
                );
            }
            _ => {
                if ch == Some('J') {
                    self.detail_scroll = self.detail_scroll.saturating_add(1);
                } else if ch == Some('K') {
                    self.detail_scroll = self.detail_scroll.saturating_sub(1);
                }
            }
        }
        WhyRebuildTuiAction::Continue
    }

    fn build_detail_lines(&self, width: usize, use_ansi: bool) -> Vec<String> {
        let (bold, dim, red, green, yellow, cyan, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[31m", "\x1b[32m", "\x1b[33m", "\x1b[36m", "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "")
        };

        let Some(rc) = self.selected_cause() else {
            return vec!["(no root cause selected)".to_owned()];
        };

        let mut lines = Vec::new();
        let ver = if rc.old_name != rc.new_name {
            format!("{} → {}", rc.old_name, rc.new_name)
        } else {
            rc.new_name.clone()
        };
        lines.push(format!(
            "{bold}{cyan}{}{reset}",
            truncate_chars(&ver, width.max(12))
        ));

        let badge = match (rc.uncached_drvs, rc.cached_drvs) {
            (Some(u), Some(c)) => format!(
                "Blast radius: {bold}{}{reset} drv(s) · {red}{u} uncached{reset}, {green}{c} cached{reset}",
                rc.invalidated_drvs
            ),
            _ => format!("Blast radius: {bold}{}{reset} drv(s)", rc.invalidated_drvs),
        };
        lines.push(badge);
        lines.push(format!(
            "{dim}new: {}{reset}",
            truncate_chars(&rc.new_drv, width.saturating_sub(5).max(12))
        ));
        lines.push(String::new());
        lines.push(format!(
            "{bold}Direct changes ({}):{reset}",
            rc.changes.len()
        ));

        let max_w = width.saturating_sub(4).max(16);
        for ch in &rc.changes {
            match ch {
                DirectChange::Platform { old, new } => {
                    lines.push(format!(
                        "  • platform: {red}{old}{reset} → {green}{new}{reset}"
                    ));
                }
                DirectChange::Builder { old, new } => {
                    lines.push(format!(
                        "  • builder: {red}{}{reset} → {green}{}{reset}",
                        truncate_chars(old, max_w / 2),
                        truncate_chars(new, max_w / 2)
                    ));
                }
                DirectChange::Args { old, new } => {
                    lines.push("  • args changed:".to_owned());
                    lines.push(format!(
                        "    {red}- {}{reset}",
                        truncate_chars(&format!("{old:?}"), max_w)
                    ));
                    lines.push(format!(
                        "    {green}+ {}{reset}",
                        truncate_chars(&format!("{new:?}"), max_w)
                    ));
                }
                DirectChange::EnvChanged {
                    key,
                    old_preview,
                    new_preview,
                    diff_lines,
                } => match (old_preview, new_preview) {
                    (Some(op), Some(np)) if diff_lines.len() <= 2 => {
                        lines.push(format!(
                            "  • env {bold}{key}{reset}: {red}{}{reset} → {green}{}{reset}",
                            truncate_chars(op, max_w / 2),
                            truncate_chars(np, max_w / 2)
                        ));
                    }
                    (Some(_), Some(_)) => {
                        lines.push(format!("  • env {bold}{key}{reset} changed:"));
                        for dl in diff_lines {
                            let col = if dl.starts_with('-') {
                                red
                            } else if dl.starts_with('+') {
                                green
                            } else {
                                dim
                            };
                            lines.push(format!("    {col}{}{reset}", truncate_chars(dl, max_w)));
                        }
                    }
                    (Some(op), None) => {
                        lines.push(format!(
                            "  • env {bold}{key}{reset} removed: {red}{}{reset}",
                            truncate_chars(op, max_w)
                        ));
                    }
                    (None, Some(np)) => {
                        lines.push(format!(
                            "  • env {bold}{key}{reset} added: {green}{}{reset}",
                            truncate_chars(np, max_w)
                        ));
                    }
                    (None, None) => {}
                },
                DirectChange::InputSrcChanged {
                    name,
                    summary,
                    details,
                    hint,
                    ..
                } => {
                    lines.push(format!(
                        "  • inputSrc {bold}{name}{reset}: {}",
                        truncate_chars(summary, max_w)
                    ));
                    for d in details {
                        let col = if d.starts_with('+') {
                            green
                        } else if d.starts_with('-') {
                            red
                        } else if d.starts_with('~') {
                            yellow
                        } else {
                            dim
                        };
                        lines.push(format!("    {col}{}{reset}", truncate_chars(d, max_w)));
                    }
                    if let Some(h) = hint {
                        lines.push(format!(
                            "    {yellow}hint: {}{reset}",
                            truncate_chars(h, max_w)
                        ));
                    }
                }
                DirectChange::InputSrcAdded { path } => {
                    lines.push(format!(
                        "  • inputSrc added: {green}{}{reset}",
                        truncate_chars(store_short_name(path), max_w)
                    ));
                }
                DirectChange::InputSrcRemoved { path } => {
                    lines.push(format!(
                        "  • inputSrc removed: {red}{}{reset}",
                        truncate_chars(store_short_name(path), max_w)
                    ));
                }
                DirectChange::InputDrvAdded { name, .. } => {
                    lines.push(format!("  • dependency added: {green}+{name}{reset}"));
                }
                DirectChange::InputDrvRemoved { name, .. } => {
                    lines.push(format!("  • dependency removed: {red}-{name}{reset}"));
                }
                DirectChange::InputDrvOutputsChanged {
                    name,
                    old_outputs,
                    new_outputs,
                } => {
                    lines.push(format!(
                        "  • dep outputs ({name}): {old_outputs:?} → {new_outputs:?}"
                    ));
                }
            }
        }

        if rc.shortest_chain.len() > 1 {
            lines.push(String::new());
            lines.push(format!(
                "{bold}Shortest invalidation chain ({} hops):{reset}",
                rc.shortest_chain.len() - 1
            ));
            if self.full_chain || rc.shortest_chain.len() <= 6 {
                for (i, hop) in rc.shortest_chain.iter().enumerate() {
                    let prefix = if i == 0 {
                        "  ┌ "
                    } else if i + 1 == rc.shortest_chain.len() {
                        "  └ "
                    } else {
                        "  │ "
                    };
                    lines.push(format!(
                        "{dim}{prefix}{reset}{}",
                        truncate_chars(hop, max_w)
                    ));
                }
            } else {
                lines.push(format!(
                    "  ┌ {}",
                    truncate_chars(&rc.shortest_chain[0], max_w)
                ));
                lines.push(format!(
                    "  │ {}",
                    truncate_chars(&rc.shortest_chain[1], max_w)
                ));
                lines.push(format!(
                    "  {dim}│ … ({} more hops — press Enter to expand){reset}",
                    rc.shortest_chain.len() - 3
                ));
                lines.push(format!(
                    "  └ {}",
                    truncate_chars(&rc.shortest_chain[rc.shortest_chain.len() - 1], max_w)
                ));
            }
        }

        if let Some(edit_path) = self.selected_editable_path() {
            lines.push(String::new());
            lines.push(format!(
                "{dim}[e] open: {}{reset}",
                truncate_chars(&edit_path.display().to_string(), max_w)
            ));
        }

        lines
    }

    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, red, green, yellow, cyan, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[31m", "\x1b[32m", "\x1b[33m", "\x1b[36m",
                "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "", "")
        };

        let w = width.max(68);
        let h = height.max(14);
        let vis = self.visible_indices();

        let search_badge = if self.search_editing {
            format!("  |  search: {yellow}/{}▌{reset}", self.search_query)
        } else if !self.search_query.is_empty() {
            format!("  |  filter: {yellow}/{}{reset}", self.search_query)
        } else {
            String::new()
        };

        let mut out = String::new();
        let _ = writeln!(
            out,
            "{bold}jix why-rebuild --tui{reset}: {cyan}{}{reset} → {cyan}{}{reset}  |  sort: {yellow}{}{reset}{search_badge}",
            truncate_chars(&self.report.old_label, 28),
            truncate_chars(&self.report.new_label, 28),
            self.sort.label()
        );
        let cache_str = match (
            self.report.total_uncached_drvs,
            self.report.total_cached_drvs,
        ) {
            (Some(u), Some(c)) => format!(" · {red}{u} uncached{reset}, {green}{c} cached{reset}"),
            _ => String::new(),
        };
        let _ = writeln!(
            out,
            "{dim}Impact: {} drv(s) changed{cache_str}{dim} · {}/{} root causes shown{reset}",
            self.report.total_changed_drvs,
            vis.len(),
            self.report.root_causes.len()
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(160)));

        let body_rows = h.saturating_sub(6).max(4);
        let max_blast = self
            .report
            .root_causes
            .iter()
            .map(|r| r.invalidated_drvs as u64)
            .max()
            .unwrap_or(1)
            .max(1);

        if w >= 96 {
            // Side-by-side split pane: left = ranked root causes, right = live detail inspector.
            let left_w = ((w * 42) / 100).clamp(36, 58);
            let right_w = w.saturating_sub(left_w + 3).max(24);
            let detail_lines = self.build_detail_lines(right_w, use_ansi);

            let start = self.scroll.min(vis.len().saturating_sub(1));
            for row in 0..body_rows {
                let left_cell = if vis.is_empty() {
                    if row == 0 {
                        format!("{:<width$}", "  (no matching root causes)", width = left_w)
                    } else {
                        " ".repeat(left_w)
                    }
                } else if let Some(&rc_idx) = vis.get(start + row) {
                    let rc = &self.report.root_causes[rc_idx];
                    let is_sel = start + row == self.cursor;
                    let ptr = if is_sel { ">" } else { " " };
                    let bar = render_bar(rc.invalidated_drvs as u64, max_blast, 6);
                    let badge = match rc.uncached_drvs {
                        Some(u) => format!("[{u:>3}/{:<3}]", rc.invalidated_drvs),
                        None => format!("[{:>4}]", rc.invalidated_drvs),
                    };
                    let name_w = left_w
                        .saturating_sub(bar.chars().count() + badge.len() + 6)
                        .max(8);
                    let label = truncate_chars(&rc.name, name_w);
                    let plain = format!("{ptr} {bar} {badge} {label}");
                    let pad = left_w.saturating_sub(plain.chars().count());
                    if is_sel {
                        format!("{rev}{plain}{}{reset}", " ".repeat(pad))
                    } else {
                        let badge_col = match rc.uncached_drvs {
                            Some(u) if u > 0 => red,
                            Some(0) => green,
                            _ => cyan,
                        };
                        format!(
                            "{ptr} {dim}{bar}{reset} {badge_col}{badge}{reset} {label}{}",
                            " ".repeat(pad)
                        )
                    }
                } else {
                    " ".repeat(left_w)
                };

                let right_cell = detail_lines
                    .get(self.detail_scroll + row)
                    .map(String::as_str)
                    .unwrap_or("");
                let _ = writeln!(out, "{left_cell} {dim}│{reset} {right_cell}");
            }
        } else {
            // Compact vertical split for narrower terminals.
            let list_rows = (body_rows / 2).max(3);
            let detail_rows = body_rows.saturating_sub(list_rows + 1).max(2);
            let start = self.scroll.min(vis.len().saturating_sub(1));
            for row in 0..list_rows {
                if let Some(&rc_idx) = vis.get(start + row) {
                    let rc = &self.report.root_causes[rc_idx];
                    let is_sel = start + row == self.cursor;
                    let ptr = if is_sel { ">" } else { " " };
                    let badge = match rc.uncached_drvs {
                        Some(u) => format!("[{u}/{}]", rc.invalidated_drvs),
                        None => format!("[{}]", rc.invalidated_drvs),
                    };
                    let name_w = w.saturating_sub(badge.len() + 6).max(12);
                    let label = truncate_chars(&rc.name, name_w);
                    if is_sel {
                        let _ = writeln!(out, "{rev}{ptr} {badge} {label}{reset}");
                    } else {
                        let _ = writeln!(out, "{ptr} {cyan}{badge}{reset} {label}");
                    }
                } else if row == 0 && vis.is_empty() {
                    let _ = writeln!(out, "  (no matching root causes)");
                } else {
                    let _ = writeln!(out);
                }
            }
            let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(160)));
            let detail_lines = self.build_detail_lines(w.saturating_sub(2), use_ansi);
            for row in 0..detail_rows {
                let line = detail_lines
                    .get(self.detail_scroll + row)
                    .map(String::as_str)
                    .unwrap_or("");
                let _ = writeln!(out, "{line}");
            }
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(160)));
        if let Some(ref msg) = self.status_message {
            let _ = writeln!(out, "{yellow}{msg}{reset}");
        } else {
            let _ = writeln!(
                out,
                "{dim}Keys: j/k/↑↓ move  J/K scroll detail  / search  s sort  Enter expand chain  e open in $EDITOR  q quit{reset}"
            );
        }
        out
    }
}

pub fn run_why_rebuild_tui(
    report: WhyRebuildReport,
    source_fs_paths: HashMap<String, PathBuf>,
) -> Result<bool, String> {
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Ok(false);
    }

    #[cfg(unix)]
    {
        let mut state = WhyRebuildTuiState::new(report, source_fs_paths);
        loop {
            let action = {
                let tty = raw_tty::RawTerminal::enter()?;
                loop {
                    let (w, h) = detect_term_size();
                    let visible_rows = if w >= 96 {
                        h.saturating_sub(6).max(4)
                    } else {
                        (h.saturating_sub(6) / 2).max(3)
                    };
                    state.adjust_scroll(visible_rows);
                    let frame = state.render(w, h, true);
                    tty.draw(&frame)
                        .map_err(|e| format!("terminal write error: {e}"))?;
                    let (key, ch) = tty
                        .read_event()
                        .map_err(|e| format!("terminal read error: {e}"))?;
                    match state.handle_event(key, ch, visible_rows) {
                        WhyRebuildTuiAction::Continue => {}
                        act => break act,
                    }
                }
            };
            // `RawTerminal` is now dropped (restoring normal terminal state) before opening `$EDITOR`.
            match action {
                WhyRebuildTuiAction::Quit => return Ok(true),
                WhyRebuildTuiAction::OpenEditor(path) => {
                    if let Err(e) = launch_editor_at(&path.display().to_string(), 1) {
                        state.status_message = Some(e);
                    }
                }
                WhyRebuildTuiAction::Continue => {}
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = (report, source_fs_paths);
        Ok(false)
    }
}

fn default_git_base_ref() -> Option<String> {
    let in_git = Command::new("git")
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .ok()
        .is_some_and(|o| o.status.success());
    if !in_git {
        return None;
    }
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .is_some_and(|o| o.status.success() && !o.stdout.is_empty());
    if dirty {
        Some("HEAD".to_owned())
    } else {
        // Working tree clean -> compare previous commit HEAD~1 against HEAD if available.
        let has_prev = Command::new("git")
            .args(["rev-parse", "--verify", "--quiet", "HEAD~1^{commit}"])
            .output()
            .ok()
            .is_some_and(|o| o.status.success());
        if has_prev {
            Some("HEAD~1".to_owned())
        } else {
            Some("HEAD".to_owned())
        }
    }
}

fn detect_local_hostname() -> Option<String> {
    if let Ok(h) = std::env::var("HOSTNAME")
        && !h.trim().is_empty()
    {
        return Some(h.trim().to_owned());
    }
    if let Ok(h) = std::fs::read_to_string("/etc/hostname")
        && !h.trim().is_empty()
    {
        return Some(h.trim().to_owned());
    }
    Command::new("hostname")
        .arg("-s")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn resolve_store_path_deriver(
    vm: &Vm,
    store_path: &str,
    store_override: Option<&str>,
) -> Result<String, String> {
    if store_path.ends_with(".drv") {
        return Ok(store_path.to_owned());
    }
    let mut client =
        NixDaemonClient::connect_configured(store_override, &vm.config).map_err(|e| {
            format!("failed to connect to nix-daemon to resolve deriver of '{store_path}': {e}")
        })?;
    let info = client
        .query_path_info(store_path)?
        .ok_or_else(|| format!("store path '{store_path}' is not valid in /nix/store"))?;
    if info.deriver.is_empty() {
        return Err(format!(
            "store path '{store_path}' has no recorded deriver (pass `--base <git-ref>` to evaluate the old .drv from git instead)"
        ));
    }
    if !Path::new(&info.deriver).exists() && !vm.pending_drvs.contains_key(&info.deriver) {
        return Err(format!(
            "deriver '{}' for '{store_path}' was garbage-collected from /nix/store (pass `--base HEAD` or `--base origin/main` to evaluate the old .drv in memory)",
            info.deriver
        ));
    }
    Ok(info.deriver)
}

fn rewrite_installable_for_base(base_flake_ref: &str, target: &str) -> String {
    if let Some((_, attr)) = target.split_once('#') {
        format!("{base_flake_ref}#{attr}")
    } else if target == "." {
        base_flake_ref.to_owned()
    } else {
        format!("{base_flake_ref}#{target}")
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_target_to_drv<F, G>(
    vm: &mut Vm,
    spec: &str,
    store_override: Option<&str>,
    nix_args: &[(String, String)],
    nix_argstrs: &[(String, String)],
    show_trace: bool,
    eval_build_target: F,
    extract_drv_paths: G,
) -> Result<String, String>
where
    F: Fn(&mut Vm, Option<&str>, Option<&str>) -> Result<jix_value::Value, jix_vm::EvalError>,
    G: Fn(&mut Vm, jix_value::Value) -> Result<(String, String, Option<String>), String>,
{
    let trimmed = spec.trim();
    if trimmed.starts_with("/nix/store/") && trimmed.ends_with(".drv") {
        return Ok(trimmed.to_owned());
    }
    if let Some(local_sp) = crate::resolve_local_store_path(trimmed) {
        return resolve_store_path_deriver(vm, &local_sp, store_override);
    }
    let val = eval_build_target(vm, Some(trimmed), None)
        .and_then(|v| crate::apply_cli_func_args_pairs(vm, v, nix_args, nix_argstrs))
        .map_err(|e| diagnostics::format_eval_error(vm, &e, show_trace))?;
    let (drv_path, _, _) = extract_drv_paths(vm, val)?;
    Ok(drv_path)
}

fn auto_detect_default_target() -> String {
    if Path::new("flake.nix").is_file() {
        if let Some(host) = detect_local_hostname() {
            let sys = detect_current_system();
            // Prefer `.#default`, falling back to host system config if the flake is a NixOS/Darwin config repo.
            let text = std::fs::read_to_string("flake.nix").unwrap_or_default();
            if !text.contains("packages") && !text.contains("defaultPackage") {
                if sys.ends_with("-darwin") && text.contains("darwinConfigurations") {
                    return format!(".#darwinConfigurations.{host}.system");
                }
                if text.contains("nixosConfigurations") {
                    return format!(".#nixosConfigurations.{host}.config.system.build.toplevel");
                }
            }
        }
        return ".#default".to_owned();
    }
    "default.nix".to_owned()
}

#[allow(clippy::too_many_arguments)]
pub fn run_why_rebuild<F, G, H, I>(
    args: WhyRebuildCliArgs,
    cli_offline: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    nix_args: &[(String, String)],
    nix_argstrs: &[(String, String)],
    show_trace: bool,
    eval_build_target: F,
    extract_drv_paths: G,
    apply_cli_overrides: H,
    apply_includes: I,
) -> ExitCode
where
    F: Fn(&mut Vm, Option<&str>, Option<&str>) -> Result<jix_value::Value, jix_vm::EvalError>
        + Copy,
    G: Fn(&mut Vm, jix_value::Value) -> Result<(String, String, Option<String>), String> + Copy,
    H: Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    I: Fn(&mut Vm, Vec<String>),
{
    let mut vm = Vm::new();
    apply_cli_overrides(&mut vm, store_override, cli_options, cli_override_inputs);
    apply_includes(&mut vm, args.include);

    let mut _guards: Vec<TempDirGuard> = Vec::new();

    let (old_label, new_label, drv_a, drv_b) = match args.targets.as_slice() {
        [old_spec, new_spec] => {
            let da = match resolve_target_to_drv(
                &mut vm,
                old_spec,
                store_override,
                nix_args,
                nix_argstrs,
                show_trace,
                eval_build_target,
                extract_drv_paths,
            ) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("error: cannot resolve baseline '{old_spec}': {e}");
                    std::mem::forget(vm);
                    return ExitCode::FAILURE;
                }
            };
            let db = match resolve_target_to_drv(
                &mut vm,
                new_spec,
                store_override,
                nix_args,
                nix_argstrs,
                show_trace,
                eval_build_target,
                extract_drv_paths,
            ) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("error: cannot resolve target '{new_spec}': {e}");
                    std::mem::forget(vm);
                    return ExitCode::FAILURE;
                }
            };
            (old_spec.clone(), new_spec.clone(), da, db)
        }
        [] | [_] => {
            let target_spec = args
                .targets
                .first()
                .cloned()
                .unwrap_or_else(auto_detect_default_target);

            // Determine baseline: explicit `--base`, or `./result` (0-arg mode), or git `HEAD`/`HEAD~1`, or `/run/current-system`.
            let base_spec = if let Some(ref b) = args.base {
                b.clone()
            } else if args.targets.is_empty()
                && crate::resolve_local_store_path("./result").is_some()
            {
                "./result".to_owned()
            } else if let Some(git_ref) = default_git_base_ref() {
                git_ref
            } else if Path::new("/run/current-system").exists() {
                "/run/current-system".to_owned()
            } else {
                eprintln!(
                    "error: cannot auto-detect a baseline to compare against; pass two targets (`jix why-rebuild <old> <new>`) or `--base <git-ref|./result>`"
                );
                std::mem::forget(vm);
                return ExitCode::FAILURE;
            };

            let (old_label, old_eval_spec) = if base_spec.starts_with("/nix/store/")
                || crate::resolve_local_store_path(&base_spec).is_some()
                || parse_installable(&base_spec).is_some()
            {
                (base_spec.clone(), base_spec.clone())
            } else {
                match materialize_flake_ref(&base_spec) {
                    Ok((mat_ref, guard)) => {
                        if let Some(g) = guard {
                            _guards.push(g);
                        }
                        let rewritten = rewrite_installable_for_base(&mat_ref, &target_spec);
                        let label = if let Some((_, attr)) = target_spec.split_once('#') {
                            format!("{base_spec}#{attr}")
                        } else {
                            base_spec.clone()
                        };
                        (label, rewritten)
                    }
                    Err(e) => {
                        eprintln!("error: failed to materialize baseline '{base_spec}': {e}");
                        std::mem::forget(vm);
                        return ExitCode::FAILURE;
                    }
                }
            };

            // Evaluate BOTH in the SAME VM so nixpkgs & shared store sources stay hot and
            // in-memory `pending_drvs` / `pending_store_paths` remain available for diffing!
            let da = match resolve_target_to_drv(
                &mut vm,
                &old_eval_spec,
                store_override,
                nix_args,
                nix_argstrs,
                show_trace,
                eval_build_target,
                extract_drv_paths,
            ) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("error: cannot resolve baseline '{old_label}': {e}");
                    std::mem::forget(vm);
                    return ExitCode::FAILURE;
                }
            };
            let db = match resolve_target_to_drv(
                &mut vm,
                &target_spec,
                store_override,
                nix_args,
                nix_argstrs,
                show_trace,
                eval_build_target,
                extract_drv_paths,
            ) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("error: cannot resolve target '{target_spec}': {e}");
                    std::mem::forget(vm);
                    return ExitCode::FAILURE;
                }
            };
            (old_label, target_spec, da, db)
        }
        _ => {
            eprintln!(
                "error: expected 0, 1, or 2 targets (`jix why-rebuild [<old>] [<new>]` or `jix why-rebuild --base <ref> <target>`)"
            );
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };

    let do_cache_check = !args.no_cache_check && !cli_offline && !vm.config.offline;
    let report = match analyze_rebuild(
        &vm,
        &old_label,
        &new_label,
        &drv_a,
        &drv_b,
        args.max_depth,
        do_cache_check,
        store_override,
        &args.extra_substituters,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };

    if args.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: failed to serialize JSON: {e}");
                std::mem::forget(vm);
                return ExitCode::FAILURE;
            }
        }
    } else if args.markdown {
        print!(
            "{}",
            format_why_rebuild_markdown(&report, args.top, !args.no_chains)
        );
    } else if args.tui && !report.identical {
        let mut source_fs_paths: HashMap<String, PathBuf> = HashMap::new();
        for (sp, pending) in &vm.pending_store_paths {
            source_fs_paths.insert(sp.clone(), pending.fs_path.clone());
        }
        match run_why_rebuild_tui(report.clone(), source_fs_paths) {
            Ok(true) => {}
            Ok(false) => {
                // Non-TTY fallback: print clean plain report.
                print!(
                    "{}",
                    format_why_rebuild(&report, args.top, !args.no_chains, false)
                );
            }
            Err(e) => {
                eprintln!("error: TUI failed: {e}");
                std::mem::forget(vm);
                return ExitCode::FAILURE;
            }
        }
    } else {
        let color = std::io::stdout().is_terminal();
        print!(
            "{}",
            format_why_rebuild(&report, args.top, !args.no_chains, color)
        );
    }

    std::mem::forget(vm);
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use jix_vm::{PendingDrv, PendingStorePath, PendingTextFile};

    fn insert_drv(vm: &mut Vm, drv_path: &str, aterm: &str) {
        vm.pending_drvs.insert(
            drv_path.to_owned(),
            PendingDrv {
                drv_path: drv_path.to_owned(),
                suffix: String::new(),
                aterm: aterm.to_owned(),
                modulo_hash: String::new(),
                refs: Vec::new(),
                input_drvs: Vec::new(),
                outputs: BTreeMap::new(),
            },
        );
    }

    #[test]
    fn ranks_leaf_root_causes_by_blast_radius_and_strips_cascading_hashes() {
        let mut vm = Vm::new();

        // Synthetic store paths only (FOD-safe!).
        let ssl_old_drv = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-openssl-3.4.0.drv";
        let ssl_new_drv = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-openssl-3.4.1.drv";
        let ssl_old_out = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-openssl-3.4.0";
        let ssl_new_out = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-openssl-3.4.1";

        let curl_old_drv = "/nix/store/cccccccccccccccccccccccccccccccc-curl-8.10.0.drv";
        let curl_new_drv = "/nix/store/dddddddddddddddddddddddddddddddd-curl-8.10.0.drv";
        let curl_old_out = "/nix/store/cccccccccccccccccccccccccccccccc-curl-8.10.0";
        let curl_new_out = "/nix/store/dddddddddddddddddddddddddddddddd-curl-8.10.0";

        let git_old_drv = "/nix/store/11111111111111111111111111111111-git-2.47.0.drv";
        let git_new_drv = "/nix/store/22222222222222222222222222222222-git-2.47.0.drv";
        let git_old_out = "/nix/store/11111111111111111111111111111111-git-2.47.0";
        let git_new_out = "/nix/store/22222222222222222222222222222222-git-2.47.0";

        let app_old_drv = "/nix/store/33333333333333333333333333333333-my-app-1.0.drv";
        let app_new_drv = "/nix/store/44444444444444444444444444444444-my-app-1.0.drv";
        let app_old_out = "/nix/store/33333333333333333333333333333333-my-app-1.0";
        let app_new_out = "/nix/store/44444444444444444444444444444444-my-app-1.0";

        let cfg_old_src = "/nix/store/55555555555555555555555555555555-config.toml";
        let cfg_new_src = "/nix/store/66666666666666666666666666666666-config.toml";

        vm.pending_text_files.insert(
            cfg_old_src.to_owned(),
            PendingTextFile {
                store_path: cfg_old_src.to_owned(),
                name: "config.toml".to_owned(),
                content: "timeout = 30\nworkers = 4\n".to_owned(),
                refs: vec![],
            },
        );
        vm.pending_text_files.insert(
            cfg_new_src.to_owned(),
            PendingTextFile {
                store_path: cfg_new_src.to_owned(),
                name: "config.toml".to_owned(),
                content: "timeout = 60\nworkers = 4\n".to_owned(),
                refs: vec![],
            },
        );

        // Leaf 1: openssl bumped 3.4.0 -> 3.4.1 (version env changed)
        insert_drv(
            &mut vm,
            ssl_old_drv,
            &format!(
                r#"Derive([("out","{ssl_old_out}","","")],[],[],"x86_64-linux","/bin/sh",[],[("name","openssl-3.4.0"),("out","{ssl_old_out}"),("version","3.4.0")])"#
            ),
        );
        insert_drv(
            &mut vm,
            ssl_new_drv,
            &format!(
                r#"Derive([("out","{ssl_new_out}","","")],[],[],"x86_64-linux","/bin/sh",[],[("name","openssl-3.4.1"),("out","{ssl_new_out}"),("version","3.4.1")])"#
            ),
        );

        // Middle: curl only cascades openssl hash (NO direct change!)
        insert_drv(
            &mut vm,
            curl_old_drv,
            &format!(
                r#"Derive([("out","{curl_old_out}","","")],[("{ssl_old_drv}",["out"])],[],"x86_64-linux","/bin/sh",[],[("buildInputs","{ssl_old_out}"),("name","curl-8.10.0"),("out","{curl_old_out}")])"#
            ),
        );
        insert_drv(
            &mut vm,
            curl_new_drv,
            &format!(
                r#"Derive([("out","{curl_new_out}","","")],[("{ssl_new_drv}",["out"])],[],"x86_64-linux","/bin/sh",[],[("buildInputs","{ssl_new_out}"),("name","curl-8.10.0"),("out","{curl_new_out}")])"#
            ),
        );

        // Middle: git only cascades openssl + curl hashes (NO direct change!)
        insert_drv(
            &mut vm,
            git_old_drv,
            &format!(
                r#"Derive([("out","{git_old_out}","","")],[("{curl_old_drv}",["out"]),("{ssl_old_drv}",["out"])],[],"x86_64-linux","/bin/sh",[],[("buildInputs","{curl_old_out} {ssl_old_out}"),("name","git-2.47.0"),("out","{git_old_out}")])"#
            ),
        );
        insert_drv(
            &mut vm,
            git_new_drv,
            &format!(
                r#"Derive([("out","{git_new_out}","","")],[("{curl_new_drv}",["out"]),("{ssl_new_drv}",["out"])],[],"x86_64-linux","/bin/sh",[],[("buildInputs","{curl_new_out} {ssl_new_out}"),("name","git-2.47.0"),("out","{git_new_out}")])"#
            ),
        );

        // Top: my-app cascades git + curl AND directly changed config.toml inputSrc!
        insert_drv(
            &mut vm,
            app_old_drv,
            &format!(
                r#"Derive([("out","{app_old_out}","","")],[("{curl_old_drv}",["out"]),("{git_old_drv}",["out"])],["{cfg_old_src}"],"x86_64-linux","/bin/sh",[],[("buildInputs","{curl_old_out} {git_old_out}"),("cfg","{cfg_old_src}"),("name","my-app-1.0"),("out","{app_old_out}")])"#
            ),
        );
        insert_drv(
            &mut vm,
            app_new_drv,
            &format!(
                r#"Derive([("out","{app_new_out}","","")],[("{curl_new_drv}",["out"]),("{git_new_drv}",["out"])],["{cfg_new_src}"],"x86_64-linux","/bin/sh",[],[("buildInputs","{curl_new_out} {git_new_out}"),("cfg","{cfg_new_src}"),("name","my-app-1.0"),("out","{app_new_out}")])"#
            ),
        );

        let report = analyze_rebuild(
            &vm,
            "HEAD",
            ".#my-app",
            app_old_drv,
            app_new_drv,
            16,
            false,
            None,
            &[],
        )
        .unwrap();

        assert!(!report.identical);
        assert_eq!(report.total_changed_drvs, 4);
        // curl and git must NOT be listed as root causes (only cascading hash renames!)
        assert_eq!(report.root_causes.len(), 2);

        // #1 must be openssl (invalidates all 4 drvs: openssl, curl, git, my-app)
        assert_eq!(report.root_causes[0].name, "openssl");
        assert_eq!(report.root_causes[0].old_name, "openssl-3.4.0");
        assert_eq!(report.root_causes[0].new_name, "openssl-3.4.1");
        assert_eq!(report.root_causes[0].invalidated_drvs, 4);
        assert_eq!(
            report.root_causes[0]
                .shortest_chain
                .first()
                .map(String::as_str),
            Some("openssl-3.4.1")
        );
        assert_eq!(
            report.root_causes[0]
                .shortest_chain
                .last()
                .map(String::as_str),
            Some("my-app-1.0")
        );

        // #2 must be my-app (invalidates 1 drv) with exact line diff of config.toml!
        assert_eq!(report.root_causes[1].name, "my-app");
        assert_eq!(report.root_causes[1].invalidated_drvs, 1);
        let rendered = format_why_rebuild(&report, 10, true, false);
        assert!(
            rendered.contains("openssl-3.4.0 → openssl-3.4.1"),
            "{rendered}"
        );
        assert!(rendered.contains("timeout = 30"), "{rendered}");
        assert!(rendered.contains("timeout = 60"), "{rendered}");
    }

    #[test]
    fn diffs_directory_sources_and_flags_non_code_files_and_single_byte_binary() {
        let base =
            std::env::temp_dir().join(format!("jix-why-rebuild-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir_a = base.join("a");
        let dir_b = base.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        std::fs::write(dir_a.join("main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(dir_b.join("main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(dir_b.join("README.md"), "# Edited docs\n").unwrap();

        let mut vm = Vm::new();
        let src_a = "/nix/store/77777777777777777777777777777777-source";
        let src_b = "/nix/store/88888888888888888888888888888888-source";
        vm.pending_store_paths.insert(
            src_a.to_owned(),
            PendingStorePath {
                fs_path: dir_a,
                name: "source".to_owned(),
                allowed_files: None,
                recursive: true,
            },
        );
        vm.pending_store_paths.insert(
            src_b.to_owned(),
            PendingStorePath {
                fs_path: dir_b,
                name: "source".to_owned(),
                allowed_files: None,
                recursive: true,
            },
        );

        let (summary, details, hint) = diff_input_source_contents(&vm, src_a, src_b);
        assert!(summary.contains("1 added"), "summary: {summary}");
        assert!(details.iter().any(|d| d.contains("+ README.md")));
        assert!(
            hint.as_deref()
                .is_some_and(|h| h.contains("README.md") && h.contains("lib.fileset")),
            "expected non-code source hint, got: {hint:?}"
        );

        // Single-byte binary diff check
        let (bin_sum, _, _) = diff_bytes_pair(&[0x00, 0x01, 0x02, 0x03], &[0x00, 0x01, 0xff, 0x03]);
        assert!(
            bin_sum.contains("0x2") && bin_sum.contains("0x02 -> 0xff"),
            "bin_sum: {bin_sum}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn formats_markdown_pr_comment_and_drives_tui_state() {
        let report = WhyRebuildReport {
            old_label: "HEAD".to_owned(),
            new_label: ".#my-app".to_owned(),
            old_drv: "/nix/store/33333333333333333333333333333333-my-app-1.0.drv".to_owned(),
            new_drv: "/nix/store/44444444444444444444444444444444-my-app-1.0.drv".to_owned(),
            identical: false,
            total_changed_drvs: 4,
            total_uncached_drvs: Some(3),
            total_cached_drvs: Some(1),
            root_causes: vec![
                RebuildRootCause {
                    name: "openssl".to_owned(),
                    old_name: "openssl-3.4.0".to_owned(),
                    new_name: "openssl-3.4.1".to_owned(),
                    old_drv: "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-openssl-3.4.0.drv"
                        .to_owned(),
                    new_drv: "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-openssl-3.4.1.drv"
                        .to_owned(),
                    new_out: Some(
                        "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-openssl-3.4.1".to_owned(),
                    ),
                    invalidated_drvs: 4,
                    uncached_drvs: Some(3),
                    cached_drvs: Some(1),
                    changes: vec![DirectChange::EnvChanged {
                        key: "version".to_owned(),
                        old_preview: Some("\"3.4.0\"".to_owned()),
                        new_preview: Some("\"3.4.1\"".to_owned()),
                        diff_lines: vec!["- \"3.4.0\"".to_owned(), "+ \"3.4.1\"".to_owned()],
                    }],
                    shortest_chain: vec![
                        "openssl-3.4.1".to_owned(),
                        "curl-8.10.0".to_owned(),
                        "my-app-1.0".to_owned(),
                    ],
                },
                RebuildRootCause {
                    name: "my-app".to_owned(),
                    old_name: "my-app-1.0".to_owned(),
                    new_name: "my-app-1.0".to_owned(),
                    old_drv: "/nix/store/33333333333333333333333333333333-my-app-1.0.drv"
                        .to_owned(),
                    new_drv: "/nix/store/44444444444444444444444444444444-my-app-1.0.drv"
                        .to_owned(),
                    new_out: Some(
                        "/nix/store/44444444444444444444444444444444-my-app-1.0".to_owned(),
                    ),
                    invalidated_drvs: 1,
                    uncached_drvs: Some(1),
                    cached_drvs: Some(0),
                    changes: vec![DirectChange::InputSrcChanged {
                        name: "source".to_owned(),
                        old_path: "/nix/store/55555555555555555555555555555555-source".to_owned(),
                        new_path: "/nix/store/66666666666666666666666666666666-source".to_owned(),
                        summary: "1 added".to_owned(),
                        details: vec!["+ README.md (14 B)".to_owned()],
                        hint: Some(
                            "source directory changed only non-code file(s) (README.md); filter with `lib.fileset`".to_owned(),
                        ),
                    }],
                    shortest_chain: vec!["my-app-1.0".to_owned()],
                },
            ],
        };

        let md = format_why_rebuild_markdown(&report, 10, true);
        assert!(md.contains("## `jix why-rebuild`: `HEAD` → `.#my-app`"));
        assert!(md.contains("| Uncached (will build) | **3** |"));
        assert!(md.contains("<details>"));
        assert!(md.contains("```diff\n+ README.md (14 B)\n```"));
        assert!(md.contains("`openssl-3.4.1 → curl-8.10.0 → my-app-1.0`"));

        // TUI state: sort cycling, live search, and wide + narrow rendering
        let mut tui = WhyRebuildTuiState::new(report, HashMap::new());
        assert_eq!(tui.sort, WhyRebuildSortMode::Uncached);
        assert_eq!(
            tui.selected_cause().map(|c| c.name.as_str()),
            Some("openssl")
        );

        // Cycle sort: Uncached -> BlastRadius -> Name (`my-app` sorts before `openssl`)
        tui.handle_event(Key::ToggleSort, Some('s'), 10);
        assert_eq!(tui.sort, WhyRebuildSortMode::BlastRadius);
        tui.handle_event(Key::ToggleSort, Some('s'), 10);
        assert_eq!(tui.sort, WhyRebuildSortMode::Name);
        assert_eq!(
            tui.selected_cause().map(|c| c.name.as_str()),
            Some("my-app")
        );

        // Search filter narrows to `README`
        tui.handle_event(Key::Search, Some('/'), 10);
        for c in "readme".chars() {
            tui.handle_event(Key::Unknown, Some(c), 10);
        }
        tui.handle_event(Key::Enter, None, 10);
        assert_eq!(tui.visible_indices().len(), 1);
        assert_eq!(
            tui.selected_cause().map(|c| c.name.as_str()),
            Some("my-app")
        );

        let wide = tui.render(120, 24, false);
        assert!(wide.contains("jix why-rebuild --tui"));
        assert!(wide.contains("README.md"));
        let narrow = tui.render(76, 20, false);
        assert!(narrow.contains("jix why-rebuild --tui"));
        assert!(narrow.contains("my-app"));
    }
}
