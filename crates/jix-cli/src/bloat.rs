//! Pre-build closure bloat explorer (`jix size` & `jix why-depends`).
//!
//! - `run_why_depends`: BFS over the derivation DAG (`input_drvs` + `input_srcs`) using
//!   `jix_vm::load_drv` (works purely in memory before building!) to find the shortest
//!   dependency chain(s) matching a target package name or store path.
//! - `run_closure_size`: Collects every unique output in the transitive closure, measures
//!   local sizes on disk or queries remote binary cache `.narinfo` (`NarSize`/`FileSize`)
//!   in parallel, and renders a ranked top-N bar chart (or JSON).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;

use jix_vm::{NixDaemonClient, Vm, collect_drv_closure, load_drv};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct ClosureSizeEntry {
    pub name: String,
    pub out_path: String,
    pub drv_path: String,
    pub nar_size: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_size: Option<u64>,
    pub source: &'static str,
    pub percent: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ClosureSizeReport {
    pub root_drv: String,
    pub total_outputs: usize,
    pub local_outputs: usize,
    pub cached_outputs: usize,
    pub unbuilt_outputs: usize,
    pub total_bytes: u64,
    pub total_human: String,
    pub top: Vec<ClosureSizeEntry>,
}

#[derive(Clone, Debug)]
struct EdgeInfo {
    parent: String,
    edge_label: String,
}

/// Find the shortest dependency chain(s) from `root_drv` to any dependency matching `needle`
/// (matched against drv path, output path, short package name, or `input_srcs`).
pub fn run_why_depends(vm: &Vm, root_drv: &str, needle: &str) -> Result<String, String> {
    let needle = needle.trim();
    if needle.is_empty() {
        return Err("needle must not be empty".to_owned());
    }

    let root_parsed = load_drv(vm, root_drv)?;
    let root_name = drv_display_name(root_drv, Some(&root_parsed));

    // Check if root itself matches directly
    let root_outs: Vec<&str> = root_parsed
        .outputs
        .values()
        .map(|(p, _, _)| p.as_str())
        .collect();
    if matches_needle(root_drv, &root_name, &root_outs, needle) {
        return Ok(format!(
            "Root derivation directly matches \"{needle}\":\n  {root_name} ({root_drv})\n"
        ));
    }

    let mut visited_drvs: HashSet<String> = HashSet::new();
    let mut visited_srcs: HashSet<String> = HashSet::new();
    let mut parent: HashMap<String, EdgeInfo> = HashMap::new();
    let mut display_names: HashMap<String, String> = HashMap::new();
    display_names.insert(root_drv.to_owned(), root_name.clone());

    let mut queue: VecDeque<String> = VecDeque::new();
    visited_drvs.insert(root_drv.to_owned());
    queue.push_back(root_drv.to_owned());

    let mut matches: Vec<(String, bool)> = Vec::new();
    const MAX_MATCHES: usize = 5;

    while let Some(cur) = queue.pop_front() {
        let Ok(parsed) = load_drv(vm, &cur) else {
            continue;
        };

        // Check `input_srcs` first (direct file/source dependencies of `cur`)
        for src in &parsed.input_srcs {
            if !visited_srcs.insert(src.clone()) {
                continue;
            }
            let sname = store_short_name(src).to_owned();
            display_names.insert(src.clone(), sname.clone());
            parent.insert(
                src.clone(),
                EdgeInfo {
                    parent: cur.clone(),
                    edge_label: "src".to_owned(),
                },
            );
            if matches_needle(src, &sname, &[], needle) {
                matches.push((src.clone(), true));
                if matches.len() >= MAX_MATCHES {
                    break;
                }
            }
        }
        if matches.len() >= MAX_MATCHES {
            break;
        }

        // Check `input_drvs` in deterministic BTreeMap order
        for (dep_drv, req_outs) in &parsed.input_drvs {
            if !visited_drvs.insert(dep_drv.clone()) {
                continue;
            }
            let dep_parsed = load_drv(vm, dep_drv).ok();
            let dname = drv_display_name(dep_drv, dep_parsed.as_ref());
            display_names.insert(dep_drv.clone(), dname.clone());

            let edge_label = if req_outs.is_empty() {
                "out".to_owned()
            } else {
                req_outs.join(",")
            };
            parent.insert(
                dep_drv.clone(),
                EdgeInfo {
                    parent: cur.clone(),
                    edge_label,
                },
            );

            let dep_outs: Vec<&str> = dep_parsed
                .as_ref()
                .map(|p| p.outputs.values().map(|(op, _, _)| op.as_str()).collect())
                .unwrap_or_default();

            if matches_needle(dep_drv, &dname, &dep_outs, needle) {
                matches.push((dep_drv.clone(), false));
                if matches.len() >= MAX_MATCHES {
                    break;
                }
                // Do not expand past a matched node — we want the shortest entry point.
            } else {
                queue.push_back(dep_drv.clone());
            }
        }
        if matches.len() >= MAX_MATCHES {
            break;
        }
    }

    if matches.is_empty() {
        return Ok(format!(
            "'{root_name}' does not depend on '{needle}' (searched {} derivation(s)).\n",
            visited_drvs.len()
        ));
    }

    let mut out = String::new();
    let _ = writeln!(out, "Why {root_name} depends on \"{needle}\":");

    for (idx, (target, _is_src)) in matches.iter().enumerate() {
        let mut chain: Vec<(String, Option<String>)> = Vec::new();
        let mut cur = target.clone();
        while let Some(info) = parent.get(&cur) {
            chain.push((cur.clone(), Some(info.edge_label.clone())));
            cur = info.parent.clone();
        }
        chain.push((cur, None));
        chain.reverse();

        let hops = chain.len().saturating_sub(1);
        let arrow_chain: Vec<&str> = chain
            .iter()
            .map(|(p, _)| {
                display_names
                    .get(p)
                    .map(String::as_str)
                    .unwrap_or_else(|| store_short_name(p))
            })
            .collect();

        let _ = writeln!(out);
        if matches.len() == 1 {
            let _ = writeln!(
                out,
                "Shortest chain ({hops} {}):",
                if hops == 1 { "hop" } else { "hops" }
            );
        } else {
            let _ = writeln!(
                out,
                "Match #{} ({hops} {}):",
                idx + 1,
                if hops == 1 { "hop" } else { "hops" }
            );
        }
        let _ = writeln!(out, "  {}", arrow_chain.join(" -> "));
        let _ = writeln!(out, "  Paths:");
        for (step_idx, (path, edge)) in chain.iter().enumerate() {
            if step_idx == 0 {
                let _ = writeln!(out, "    {path}");
            } else {
                let lbl = edge.as_deref().unwrap_or("out");
                let _ = writeln!(out, "      -> {path} [{lbl}]");
            }
        }
    }

    Ok(out)
}

/// Normalize a `/nix/store/...` path (stripping trailing slashes or subpaths like `/bin/foo`)
/// to its top-level `/nix/store/<hash>-<name>` store path.
fn normalize_top_store_path(p: &str) -> Option<String> {
    let rest = p.strip_prefix("/nix/store/")?;
    let first = rest.split('/').next()?;
    if first.is_empty() {
        return None;
    }
    Some(format!("/nix/store/{first}"))
}

/// Resolve a direct store path or filesystem symlink (such as `./result`, `./result/`,
/// `/run/current-system`, or `/nix/var/nix/profiles/system`) into a `/nix/store/...` path
/// (or `.drv` path) without invoking the Nix evaluator.
pub fn resolve_direct_store_target(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed.contains('#') {
        return None;
    }
    if trimmed.starts_with("/nix/store/") {
        if trimmed.ends_with(".drv") {
            return Some(trimmed.to_owned());
        }
        return normalize_top_store_path(trimmed);
    }
    let path = Path::new(trimmed);
    if !path.exists() {
        return None;
    }
    let canon = path.canonicalize().ok()?;
    let canon_str = canon.to_str()?;
    if canon_str.ends_with(".drv") && canon_str.starts_with("/nix/store/") {
        return Some(canon_str.to_owned());
    }
    normalize_top_store_path(canon_str)
}

/// Auto-resolve a default target for `jix size` / `jix bloat` when no explicit target or
/// `-E` expression is supplied:
/// 1. `./result` (if it exists and resolves into `/nix/store/...`)
/// 2. `/run/current-system` (when neither `flake.nix` nor `default.nix` exists in `cwd`)
pub fn auto_resolve_default_size_target(cwd: &Path) -> Option<String> {
    let result_link = cwd.join("result");
    if let Some(sp) = result_link.to_str().and_then(resolve_direct_store_target) {
        return Some(sp);
    }
    if !cwd.join("flake.nix").exists() && !cwd.join("default.nix").exists() {
        return resolve_direct_store_target("/run/current-system");
    }
    None
}

/// Measure and rank the largest store outputs in a derivation's transitive closure
/// (using local filesystem size for realized paths and parallel `.narinfo` queries for
/// unbuilt paths cached on substituters), or directly measure a realized `/nix/store/...`
/// runtime closure via `nix-daemon`.
pub fn run_closure_size(
    vm: &Vm,
    root_drv: &str,
    top_n: usize,
    store_override: Option<&str>,
    json: bool,
) -> Result<String, String> {
    if !root_drv.ends_with(".drv") {
        let mut client = NixDaemonClient::connect_configured(store_override, &vm.config)?;
        let infos = client.query_closure(root_drv)?;
        if infos.is_empty() {
            return Err(format!(
                "store path '{root_drv}' is not valid in nix-daemon"
            ));
        }
        let root_name = store_short_name(root_drv).to_owned();
        let total_outputs = infos.len();
        let total_bytes: u64 = infos.iter().map(|i| i.nar_size).sum();
        let mut ranked: Vec<ClosureSizeEntry> = infos
            .into_iter()
            .map(|info| ClosureSizeEntry {
                name: store_short_name(&info.store_path).to_owned(),
                out_path: info.store_path,
                drv_path: info.deriver,
                nar_size: info.nar_size,
                file_size: None,
                source: "local",
                percent: if total_bytes > 0 {
                    (info.nar_size as f64 / total_bytes as f64) * 100.0
                } else {
                    0.0
                },
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.nar_size
                .cmp(&a.nar_size)
                .then_with(|| a.name.cmp(&b.name))
        });
        let limit = if top_n == 0 {
            ranked.len()
        } else {
            top_n.min(ranked.len())
        };
        let top_entries: Vec<ClosureSizeEntry> = ranked.into_iter().take(limit).collect();

        if json {
            let report = ClosureSizeReport {
                root_drv: root_drv.to_owned(),
                total_outputs,
                local_outputs: total_outputs,
                cached_outputs: 0,
                unbuilt_outputs: 0,
                total_bytes,
                total_human: human_bytes(total_bytes),
                top: top_entries,
            };
            let mut s = serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize JSON: {e}"))?;
            s.push('\n');
            return Ok(s);
        }

        let mut out = String::new();
        let _ = writeln!(out, "Closure Size Breakdown: {root_name}");
        let _ = writeln!(
            out,
            "  Total outputs: {total_outputs} ({total_outputs} local, 0 cached, 0 unbuilt)"
        );
        let _ = writeln!(out, "  Total size:    {}", human_bytes(total_bytes));
        if !top_entries.is_empty() {
            let _ = writeln!(out, "\nTop {} largest outputs:", top_entries.len());
            let max_bytes = top_entries
                .iter()
                .map(|e| e.nar_size)
                .max()
                .unwrap_or(1)
                .max(1);
            let bar_width = 24usize;
            for (i, e) in top_entries.iter().enumerate() {
                let filled =
                    ((e.nar_size as f64 / max_bytes as f64) * bar_width as f64).round() as usize;
                let bar: String =
                    "█".repeat(filled) + &"░".repeat(bar_width.saturating_sub(filled));
                let label = truncate_label(&e.name, 30);
                let _ = writeln!(
                    out,
                    "  {:>2}. {:<30} {:>10} ({:>5.1}%) {} [{}]",
                    i + 1,
                    label,
                    human_bytes(e.nar_size),
                    e.percent,
                    bar,
                    e.source
                );
            }
        }
        return Ok(out);
    }

    let root_parsed = load_drv(vm, root_drv)?;
    let root_name = drv_display_name(root_drv, Some(&root_parsed));

    let raw_closure = collect_drv_closure(vm, root_drv);
    let mut seen = HashSet::new();
    let closure: Vec<(String, String, String)> = raw_closure
        .into_iter()
        .filter(|(_, out, _)| seen.insert(out.clone()))
        .collect();

    let substituters: Vec<String> = if vm.config.substituters.is_empty() {
        vec!["https://cache.nixos.org".to_owned()]
    } else {
        vm.config.substituters.clone()
    };

    // Optional daemon check for local validity when a custom local daemon is configured
    let mut daemon = NixDaemonClient::connect_configured(store_override, &vm.config).ok();
    let mut classified: Vec<(String, String, String, bool)> = Vec::with_capacity(closure.len());
    for (drv, out, name) in closure {
        let on_disk = Path::new(&out).exists();
        let is_local = if on_disk {
            true
        } else if let Some(ref mut client) = daemon {
            client.is_valid_path(&out).unwrap_or(false) && Path::new(&out).exists()
        } else {
            false
        };
        classified.push((drv, out, name, is_local));
    }
    drop(daemon);

    // Measure local sizes via parallel fs walk, and query unbuilt outputs via narinfo in parallel
    let measured: Vec<ClosureSizeEntry> = classified
        .into_par_iter()
        .map(|(drv_path, out_path, name, is_local)| {
            if is_local {
                let bytes = walk_path_size(Path::new(&out_path));
                ClosureSizeEntry {
                    name,
                    out_path,
                    drv_path,
                    nar_size: bytes,
                    file_size: None,
                    source: "local",
                    percent: 0.0,
                }
            } else {
                if let Some(hash) = extract_store_hash(&out_path) {
                    for sub in &substituters {
                        if let Some((file_size, nar_size)) = query_narinfo(sub, hash) {
                            return ClosureSizeEntry {
                                name,
                                out_path,
                                drv_path,
                                nar_size,
                                file_size: Some(file_size),
                                source: "cache",
                                percent: 0.0,
                            };
                        }
                    }
                }
                ClosureSizeEntry {
                    name,
                    out_path,
                    drv_path,
                    nar_size: 0,
                    file_size: None,
                    source: "unbuilt",
                    percent: 0.0,
                }
            }
        })
        .collect();

    let total_outputs = measured.len();
    let local_outputs = measured.iter().filter(|e| e.source == "local").count();
    let cached_outputs = measured.iter().filter(|e| e.source == "cache").count();
    let unbuilt_outputs = measured.iter().filter(|e| e.source == "unbuilt").count();
    let total_bytes: u64 = measured.iter().map(|e| e.nar_size).sum();

    let mut ranked = measured;
    ranked.sort_by(|a, b| {
        b.nar_size
            .cmp(&a.nar_size)
            .then_with(|| a.name.cmp(&b.name))
    });
    for entry in &mut ranked {
        entry.percent = if total_bytes > 0 {
            (entry.nar_size as f64 / total_bytes as f64) * 100.0
        } else {
            0.0
        };
    }

    let limit = if top_n == 0 {
        ranked.len()
    } else {
        top_n.min(ranked.len())
    };
    let top_entries: Vec<ClosureSizeEntry> = ranked.into_iter().take(limit).collect();

    if json {
        let report = ClosureSizeReport {
            root_drv: root_drv.to_owned(),
            total_outputs,
            local_outputs,
            cached_outputs,
            unbuilt_outputs,
            total_bytes,
            total_human: human_bytes(total_bytes),
            top: top_entries,
        };
        let mut s = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize JSON: {e}"))?;
        s.push('\n');
        return Ok(s);
    }

    let mut out = String::new();
    let _ = writeln!(out, "Closure Size Breakdown: {root_name}");
    let _ = writeln!(
        out,
        "  Total outputs: {total_outputs} ({local_outputs} local, {cached_outputs} cached, {unbuilt_outputs} unbuilt)"
    );
    let _ = writeln!(out, "  Total size:    {}", human_bytes(total_bytes));

    if !top_entries.is_empty() {
        let _ = writeln!(out, "\nTop {} largest outputs:", top_entries.len());
        let max_bytes = top_entries
            .iter()
            .map(|e| e.nar_size)
            .max()
            .unwrap_or(1)
            .max(1);
        let bar_width = 24usize;

        for (i, e) in top_entries.iter().enumerate() {
            let filled =
                ((e.nar_size as f64 / max_bytes as f64) * bar_width as f64).round() as usize;
            let bar: String = "█".repeat(filled) + &"░".repeat(bar_width.saturating_sub(filled));
            let label = truncate_label(&e.name, 30);
            let size_str = if e.source == "unbuilt" {
                "unbuilt".to_owned()
            } else {
                human_bytes(e.nar_size)
            };
            let _ = writeln!(
                out,
                "  {:>2}. {:<30} {:>10} ({:>5.1}%) {} [{}]",
                i + 1,
                label,
                size_str,
                e.percent,
                bar,
                e.source
            );
        }
    }

    Ok(out)
}

/// Build an interactive `BloatGraph` for `jix size --tui` / `jix bloat --tui`.
///
/// Prefers exact runtime references & NAR sizes via `NixDaemonClient::query_closure`
/// (walking `PathInfo.references`) when the target output is valid locally, falling back
/// to the pre-build `.drv` DAG (`input_drvs` + local/narinfo sizes) when unbuilt.
pub fn build_closure_bloat_graph(
    vm: &Vm,
    root_drv: &str,
    store_override: Option<&str>,
) -> Result<crate::tui_explore::BloatGraph, String> {
    use crate::tui_explore::{BloatGraph, BloatNode};

    // Determine primary store output path (either direct store path or root drv's `out`)
    let (root_label, primary_out, parsed_root) = if root_drv.ends_with(".drv") {
        let parsed = load_drv(vm, root_drv)?;
        let label = drv_display_name(root_drv, Some(&parsed));
        let out_p = parsed
            .outputs
            .get("out")
            .or_else(|| parsed.outputs.values().next())
            .map(|(p, _, _)| p.clone());
        (label, out_p, Some(parsed))
    } else {
        let label = store_short_name(root_drv).to_owned();
        (label, Some(root_drv.to_owned()), None)
    };

    // 1. Fast path: exact runtime closure & `PathInfo.references` from `nix-daemon`
    if let Some(ref out_path) = primary_out
        && let Ok(mut client) = NixDaemonClient::connect_configured(store_override, &vm.config)
        && let Ok(infos) = client.query_closure(out_path)
        && !infos.is_empty()
    {
        let mut nodes = HashMap::with_capacity(infos.len());
        let mut top_level = Vec::with_capacity(infos.len());
        let mut total_bytes = 0u64;

        for info in infos {
            total_bytes = total_bytes.saturating_add(info.nar_size);
            let sp = info.store_path;
            let name = store_short_name(&sp).to_owned();
            let references: Vec<String> =
                info.references.into_iter().filter(|r| r != &sp).collect();
            top_level.push(sp.clone());
            nodes.insert(
                sp.clone(),
                BloatNode {
                    store_path: sp,
                    name,
                    nar_size: info.nar_size,
                    closure_size: info.nar_size,
                    source: "local",
                    references,
                },
            );
        }

        return Ok(BloatGraph {
            root_label,
            total_bytes,
            nodes,
            top_level,
        });
    }

    // 2. Fallback: pre-build `.drv` DAG closure with `input_drvs` edges + local/narinfo sizes
    if parsed_root.is_none() {
        return Err(format!(
            "store path '{root_drv}' is not valid in nix-daemon and is not a .drv"
        ));
    }

    let raw_closure = collect_drv_closure(vm, root_drv);
    let mut seen = HashSet::new();
    let closure: Vec<(String, String, String)> = raw_closure
        .into_iter()
        .filter(|(_, out, _)| seen.insert(out.clone()))
        .collect();

    // Map each drv_path -> its output store paths so we can wire direct references between outputs
    let mut drv_to_outs: HashMap<String, Vec<String>> = HashMap::new();
    for (drv, out, _) in &closure {
        drv_to_outs
            .entry(drv.clone())
            .or_default()
            .push(out.clone());
    }

    let substituters: Vec<String> = if vm.config.substituters.is_empty() {
        vec!["https://cache.nixos.org".to_owned()]
    } else {
        vm.config.substituters.clone()
    };

    let mut nodes: HashMap<String, BloatNode> = HashMap::with_capacity(closure.len());
    let mut top_level: Vec<String> = Vec::with_capacity(closure.len());
    let mut total_bytes = 0u64;

    let measured: Vec<(String, String, String, u64, &'static str)> = closure
        .into_par_iter()
        .map(|(drv_path, out_path, name)| {
            if Path::new(&out_path).exists() {
                let bytes = walk_path_size(Path::new(&out_path));
                (drv_path, out_path, name, bytes, "local")
            } else {
                if let Some(hash) = extract_store_hash(&out_path) {
                    for sub in &substituters {
                        if let Some((_file_sz, nar_sz)) = query_narinfo(sub, hash) {
                            return (drv_path, out_path, name, nar_sz, "cache");
                        }
                    }
                }
                (drv_path, out_path, name, 0, "unbuilt")
            }
        })
        .collect();

    for (drv_path, out_path, name, nar_size, source) in measured {
        total_bytes = total_bytes.saturating_add(nar_size);
        let mut refs = Vec::new();
        if let Ok(parsed) = load_drv(vm, &drv_path) {
            let mut ref_seen = HashSet::new();
            for dep_drv in parsed.input_drvs.keys() {
                if let Some(dep_outs) = drv_to_outs.get(dep_drv) {
                    for dep_out in dep_outs {
                        if dep_out != &out_path && ref_seen.insert(dep_out.as_str()) {
                            refs.push(dep_out.clone());
                        }
                    }
                }
            }
        }
        top_level.push(out_path.clone());
        nodes.insert(
            out_path.clone(),
            BloatNode {
                store_path: out_path,
                name,
                nar_size,
                closure_size: nar_size,
                source,
                references: refs,
            },
        );
    }

    Ok(BloatGraph {
        root_label,
        total_bytes,
        nodes,
        top_level,
    })
}

/// Launch interactive closure bloat TUI (`jix size --tui` / `jix bloat --tui`),
/// gracefully falling back to the standard table when not connected to a TTY.
pub fn run_closure_size_tui(
    vm: &Vm,
    root_drv: &str,
    top_n: usize,
    store_override: Option<&str>,
) -> Result<Option<String>, String> {
    let graph = build_closure_bloat_graph(vm, root_drv, store_override)?;
    if crate::tui_explore::run_bloat_tui(graph.clone())? {
        Ok(None)
    } else if root_drv.ends_with(".drv") {
        run_closure_size(vm, root_drv, top_n, store_override, false).map(Some)
    } else {
        Ok(Some(format_bloat_graph_table(&graph, top_n)))
    }
}

fn format_bloat_graph_table(graph: &crate::tui_explore::BloatGraph, top_n: usize) -> String {
    let mut entries: Vec<&crate::tui_explore::BloatNode> = graph.nodes.values().collect();
    entries.sort_by(|a, b| {
        b.nar_size
            .cmp(&a.nar_size)
            .then_with(|| a.name.cmp(&b.name))
    });
    let limit = if top_n == 0 {
        entries.len()
    } else {
        top_n.min(entries.len())
    };
    let top_entries = &entries[..limit];

    let mut out = String::new();
    let _ = writeln!(out, "Closure Size Breakdown: {}", graph.root_label);
    let _ = writeln!(out, "  Total outputs: {}", graph.nodes.len());
    let _ = writeln!(out, "  Total size:    {}", human_bytes(graph.total_bytes));
    if !top_entries.is_empty() {
        let _ = writeln!(out, "\nTop {} largest outputs:", top_entries.len());
        let max_bytes = top_entries
            .iter()
            .map(|e| e.nar_size)
            .max()
            .unwrap_or(1)
            .max(1);
        let bar_width = 24usize;
        for (i, e) in top_entries.iter().enumerate() {
            let filled =
                ((e.nar_size as f64 / max_bytes as f64) * bar_width as f64).round() as usize;
            let bar: String = "█".repeat(filled) + &"░".repeat(bar_width.saturating_sub(filled));
            let label = truncate_label(&e.name, 30);
            let pct = if graph.total_bytes > 0 {
                (e.nar_size as f64 / graph.total_bytes as f64) * 100.0
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "  {:>2}. {:<30} {:>10} ({:>5.1}%) {} [{}]",
                i + 1,
                label,
                human_bytes(e.nar_size),
                pct,
                bar,
                e.source
            );
        }
    }
    out
}

fn drv_display_name(drv_path: &str, parsed: Option<&jix_vm::ParsedDrv>) -> String {
    if let Some(p) = parsed
        && let Some(name) = p.env.get("name")
        && !name.is_empty()
    {
        return name.clone();
    }
    store_short_name(drv_path).to_owned()
}

fn store_short_name(path: &str) -> &str {
    let base = path.rsplit('/').next().unwrap_or(path);
    let no_hash = if base.len() > 33 && base.as_bytes()[32] == b'-' {
        &base[33..]
    } else {
        base
    };
    no_hash.strip_suffix(".drv").unwrap_or(no_hash)
}

fn matches_needle(path: &str, short_name: &str, out_paths: &[&str], needle: &str) -> bool {
    if path == needle || short_name == needle || out_paths.contains(&needle) {
        return true;
    }
    path.contains(needle)
        || short_name.contains(needle)
        || out_paths.iter().any(|p| p.contains(needle))
}

fn extract_store_hash(store_path: &str) -> Option<&str> {
    let rest = store_path.strip_prefix("/nix/store/")?;
    if rest.len() > 33 && rest.as_bytes()[32] == b'-' {
        Some(&rest[..32])
    } else {
        None
    }
}

fn walk_path_size(root: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(root) else {
        return 0;
    };
    if !meta.is_dir() {
        return meta.len();
    }
    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(m) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if m.is_dir() {
                stack.push(path);
            } else {
                total = total.saturating_add(m.len());
            }
        }
    }
    total
}

fn query_narinfo(substituter: &str, hash: &str) -> Option<(u64, u64)> {
    let base = substituter.trim_end_matches('/');
    let url = format!("{base}/{hash}.narinfo");
    let resp = jix_vm::http::get_bytes(&url, &[], Some(std::time::Duration::from_secs(3))).ok()?;
    if !(200..300).contains(&resp.status) {
        return None;
    }
    parse_narinfo_sizes(&String::from_utf8_lossy(&resp.body))
}

fn parse_narinfo_sizes(body: &str) -> Option<(u64, u64)> {
    let mut file_size = 0u64;
    let mut nar_size = 0u64;
    let mut found = false;
    for line in body.lines() {
        if let Some(v) = line.strip_prefix("FileSize:") {
            file_size = v.trim().parse().unwrap_or(0);
            found = true;
        } else if let Some(v) = line.strip_prefix("NarSize:") {
            nar_size = v.trim().parse().unwrap_or(0);
            found = true;
        }
    }
    if found {
        Some((file_size, nar_size))
    } else {
        None
    }
}

fn human_bytes(bytes: u64) -> String {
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

fn truncate_label(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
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
            suffix: store_short_name(drv_path).to_owned(),
            aterm: aterm.to_owned(),
            modulo_hash: String::new(),
            refs: Vec::new(),
            input_drvs: Vec::new(),
            outputs: BTreeMap::new(),
        }
    }

    #[test]
    fn why_depends_finds_shortest_chain_and_src() {
        let mut vm = Vm::new();
        let drv_leaf = "/nix/store/cccccccccccccccccccccccccccccccc-openssl-3.0.drv";
        let drv_mid = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-curl-8.0.drv";
        let drv_root = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-myapp-1.0.drv";
        let src_patch = "/nix/store/dddddddddddddddddddddddddddddddd-fix.patch";

        let aterm_leaf = format!(
            r#"Derive([("out","/nix/store/cccccccccccccccccccccccccccccccc-openssl-3.0","","")],[],["{src_patch}"],"x86_64-linux","/bin/sh",[],[("name","openssl-3.0")])"#
        );
        let aterm_mid = format!(
            r#"Derive([("out","/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-curl-8.0","","")],[("{drv_leaf}",["out"])],[],"x86_64-linux","/bin/sh",[],[("name","curl-8.0")])"#
        );
        let aterm_root = format!(
            r#"Derive([("out","/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-myapp-1.0","","")],[("{drv_mid}",["out"])],[],"x86_64-linux","/bin/sh",[],[("name","myapp-1.0")])"#
        );

        vm.pending_drvs
            .insert(drv_leaf.to_owned(), fake_pending(drv_leaf, &aterm_leaf));
        vm.pending_drvs
            .insert(drv_mid.to_owned(), fake_pending(drv_mid, &aterm_mid));
        vm.pending_drvs
            .insert(drv_root.to_owned(), fake_pending(drv_root, &aterm_root));

        let res = run_why_depends(&vm, drv_root, "openssl").unwrap();
        assert!(
            res.contains("myapp-1.0 -> curl-8.0 -> openssl-3.0"),
            "got:\n{res}"
        );

        let res_src = run_why_depends(&vm, drv_root, "fix.patch").unwrap();
        assert!(
            res_src.contains("myapp-1.0 -> curl-8.0 -> openssl-3.0 -> fix.patch"),
            "got:\n{res_src}"
        );

        let res_none = run_why_depends(&vm, drv_root, "nonexistent-pkg").unwrap();
        assert!(res_none.contains("does not depend on"), "got:\n{res_none}");
    }

    #[test]
    fn helpers_parse_and_format_correctly() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(2048), "2.0 KiB");
        assert_eq!(human_bytes(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(
            parse_narinfo_sizes("StorePath: /nix/store/abc\nFileSize: 1234\nNarSize: 5678\n"),
            Some((1234, 5678))
        );
        assert_eq!(
            extract_store_hash("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-1.0"),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
    }

    #[test]
    fn resolve_direct_store_target_handles_store_paths_subpaths_and_symlinks() {
        assert_eq!(
            resolve_direct_store_target("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-1.0/"),
            Some("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-1.0".to_owned())
        );
        assert_eq!(
            resolve_direct_store_target(
                "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-1.0/bin/hello"
            ),
            Some("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-1.0".to_owned())
        );
        assert_eq!(
            resolve_direct_store_target("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello.drv"),
            Some("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello.drv".to_owned())
        );
        assert_eq!(resolve_direct_store_target(".#default"), None);
        assert_eq!(resolve_direct_store_target("nixpkgs#hello"), None);

        // If /run/current-system exists on this NixOS/nix-darwin host, it resolves into /nix/store/
        if Path::new("/run/current-system").exists() {
            let resolved = resolve_direct_store_target("/run/current-system");
            assert!(
                resolved
                    .as_deref()
                    .is_some_and(|p| p.starts_with("/nix/store/")),
                "expected /nix/store/... for /run/current-system, got {resolved:?}"
            );
        }
    }
}
