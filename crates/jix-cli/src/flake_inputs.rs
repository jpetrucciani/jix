#![forbid(unsafe_code)]
//! `jix flake inputs [--tui] [--duplicates] [--json]` — Flake lockfile dependency inspector,
//! duplicate-input detector, `.follows` fix generator, and interactive TUI explorer.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value as JsonValue;

use crate::tui_explore::{Key, detect_term_size, raw_tty, truncate_chars};

#[derive(Clone, Debug, Serialize)]
pub struct InputEdge {
    pub parent_node: String,
    pub parent_root_input: Option<String>,
    pub input_name: String,
    pub via_follows: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct FlakeInputNode {
    pub node_id: String,
    pub root_input_names: Vec<String>,
    pub is_direct: bool,
    pub source_type: String,
    pub source_display: String,
    pub identity_key: String,
    pub rev: Option<String>,
    pub short_rev: Option<String>,
    pub nar_hash: Option<String>,
    pub last_modified: Option<i64>,
    pub age_days: Option<i64>,
    pub is_flake: bool,
    pub referenced_by: Vec<InputEdge>,
    pub children: Vec<(String, String)>,
    pub duplicate_count: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct FollowsSuggestion {
    pub identity_key: String,
    pub target_node: String,
    pub snippet: String,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct DuplicateGroup {
    pub identity_key: String,
    pub source_display: String,
    pub node_ids: Vec<String>,
    pub distinct_revs: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct FlakeInputsReport {
    pub lock_path: PathBuf,
    pub total_nodes: usize,
    pub direct_count: usize,
    pub transitive_count: usize,
    pub duplicate_groups: Vec<DuplicateGroup>,
    pub follows_suggestions: Vec<FollowsSuggestion>,
    pub nodes: Vec<FlakeInputNode>,
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn format_source_and_identity(
    locked: Option<&JsonValue>,
    orig: Option<&JsonValue>,
) -> (String, String, String) {
    let obj = locked.or(orig).and_then(JsonValue::as_object);
    let Some(map) = obj else {
        return (
            "unknown".to_owned(),
            "<unknown>".to_owned(),
            "unknown".to_owned(),
        );
    };
    let typ = map
        .get("type")
        .and_then(JsonValue::as_str)
        .unwrap_or("unknown")
        .to_owned();
    match typ.as_str() {
        "github" | "gitlab" | "sourcehut" => {
            let owner = map.get("owner").and_then(JsonValue::as_str).unwrap_or("?");
            let repo = map.get("repo").and_then(JsonValue::as_str).unwrap_or("?");
            let host = map.get("host").and_then(JsonValue::as_str);
            let display = match host {
                Some(h) if !h.is_empty() => format!("{typ}:{owner}/{repo} ({h})"),
                _ => format!("{typ}:{owner}/{repo}"),
            };
            let id = if typ == "github"
                && owner.eq_ignore_ascii_case("nixos")
                && repo.eq_ignore_ascii_case("nixpkgs")
                && host.is_none()
            {
                "nixpkgs".to_owned()
            } else {
                format!(
                    "{typ}:{}/{}{}",
                    owner.to_ascii_lowercase(),
                    repo.to_ascii_lowercase(),
                    host.map(|h| format!("@{}", h.to_ascii_lowercase()))
                        .unwrap_or_default()
                )
            };
            (typ, display, id)
        }
        "git" | "tarball" | "file" | "hg" => {
            let url = map
                .get("url")
                .and_then(JsonValue::as_str)
                .unwrap_or("<url>");
            let norm = url
                .trim_end_matches('/')
                .trim_end_matches(".git")
                .to_ascii_lowercase();
            let id = if norm.contains("releases.nixos.org/nixpkgs/")
                || norm.contains("releases.nixos.org/nixos/")
                || norm.contains("channels.nixos.org/")
                || norm.contains("github.com/nixos/nixpkgs")
            {
                "nixpkgs".to_owned()
            } else {
                format!("{typ}:{norm}")
            };
            (typ.clone(), format!("{typ}:{url}"), id)
        }
        "path" => {
            let p = map.get("path").and_then(JsonValue::as_str).unwrap_or(".");
            (typ, format!("path:{p}"), format!("path:{p}"))
        }
        _ => {
            let id = map.get("id").and_then(JsonValue::as_str).unwrap_or(&typ);
            (typ.clone(), format!("{typ}:{id}"), format!("{typ}:{id}"))
        }
    }
}

fn resolve_follows(
    nodes_map: &serde_json::Map<String, JsonValue>,
    root_name: &str,
    path: &[String],
) -> Option<String> {
    let mut cur = root_name.to_owned();
    for seg in path {
        let node = nodes_map.get(&cur)?;
        let inputs = node.get("inputs")?.as_object()?;
        match inputs.get(seg)? {
            JsonValue::String(next) => cur = next.clone(),
            JsonValue::Array(arr) => {
                let sub: Vec<String> = arr
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                cur = resolve_follows(nodes_map, root_name, &sub)?;
            }
            _ => return None,
        }
    }
    Some(cur)
}

/// Parse `flake.lock` inside `flake_dir` and build the full input dependency + duplicate report.
pub fn analyze_flake_inputs(flake_dir: &Path) -> Result<FlakeInputsReport, String> {
    let lock_path = flake_dir.join("flake.lock");
    let raw = std::fs::read_to_string(&lock_path)
        .map_err(|e| format!("cannot read '{}': {e}", lock_path.display()))?;
    analyze_flake_lock_str(&lock_path, &raw)
}

pub fn analyze_flake_lock_str(lock_path: &Path, raw: &str) -> Result<FlakeInputsReport, String> {
    let doc: JsonValue = serde_json::from_str(raw)
        .map_err(|e| format!("invalid JSON in '{}': {e}", lock_path.display()))?;
    let root_name = doc
        .get("root")
        .and_then(JsonValue::as_str)
        .unwrap_or("root");
    let nodes_map = doc
        .get("nodes")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| format!("'{}' is missing 'nodes' object", lock_path.display()))?;

    let mut direct_map: HashMap<String, Vec<String>> = HashMap::new();
    let mut node_to_root_name: HashMap<String, String> = HashMap::new();
    if let Some(root_inputs) = nodes_map
        .get(root_name)
        .and_then(|n| n.get("inputs"))
        .and_then(JsonValue::as_object)
    {
        for (inp_name, target_val) in root_inputs {
            let resolved = match target_val {
                JsonValue::String(s) => Some(s.clone()),
                JsonValue::Array(arr) => {
                    let path: Vec<String> = arr
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect();
                    resolve_follows(nodes_map, root_name, &path)
                }
                _ => None,
            };
            if let Some(tid) = resolved {
                direct_map
                    .entry(tid.clone())
                    .or_default()
                    .push(inp_name.clone());
                node_to_root_name
                    .entry(tid)
                    .or_insert_with(|| inp_name.clone());
            }
        }
    }
    for v in direct_map.values_mut() {
        v.sort();
    }

    // Build reverse edges and children for every node
    let mut incoming: HashMap<String, Vec<InputEdge>> = HashMap::new();
    let mut outgoing: HashMap<String, Vec<(String, String)>> = HashMap::new();
    for (nid, nval) in nodes_map {
        let Some(inputs) = nval.get("inputs").and_then(JsonValue::as_object) else {
            continue;
        };
        let parent_root = if nid == root_name {
            None
        } else {
            node_to_root_name.get(nid).cloned()
        };
        let mut child_list = Vec::new();
        for (inp_name, target_val) in inputs {
            let (resolved, via_follows) = match target_val {
                JsonValue::String(s) => (Some(s.clone()), false),
                JsonValue::Array(arr) => {
                    let path: Vec<String> = arr
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect();
                    (resolve_follows(nodes_map, root_name, &path), true)
                }
                _ => (None, false),
            };
            if let Some(tid) = resolved {
                child_list.push((inp_name.clone(), tid.clone()));
                incoming.entry(tid).or_default().push(InputEdge {
                    parent_node: nid.clone(),
                    parent_root_input: parent_root.clone(),
                    input_name: inp_name.clone(),
                    via_follows,
                });
            }
        }
        child_list.sort();
        outgoing.insert(nid.clone(), child_list);
    }

    let now = now_unix_secs();
    let mut nodes: Vec<FlakeInputNode> = Vec::new();
    let mut by_identity: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (nid, nval) in nodes_map {
        if nid == root_name {
            continue;
        }
        let locked = nval.get("locked");
        let orig = nval.get("original");
        let (source_type, source_display, identity_key) = format_source_and_identity(locked, orig);
        let rev = locked
            .and_then(|l| l.get("rev"))
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        let short_rev = rev
            .as_deref()
            .map(|r| r.chars().take(7).collect::<String>());
        let nar_hash = locked
            .and_then(|l| l.get("narHash"))
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        let last_modified = locked
            .and_then(|l| l.get("lastModified"))
            .and_then(JsonValue::as_i64);
        let age_days = last_modified.map(|ts| ((now - ts).max(0)) / 86_400);
        let is_flake = nval
            .get("flake")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);

        let root_input_names = direct_map.remove(nid).unwrap_or_default();
        let is_direct = !root_input_names.is_empty();
        let mut refs = incoming.remove(nid).unwrap_or_default();
        refs.sort_by(|a, b| {
            a.parent_node
                .cmp(&b.parent_node)
                .then_with(|| a.input_name.cmp(&b.input_name))
        });
        let children = outgoing.remove(nid).unwrap_or_default();

        if identity_key != "unknown" {
            by_identity
                .entry(identity_key.clone())
                .or_default()
                .push(nid.clone());
        }

        nodes.push(FlakeInputNode {
            node_id: nid.clone(),
            root_input_names,
            is_direct,
            source_type,
            source_display,
            identity_key,
            rev,
            short_rev,
            nar_hash,
            last_modified,
            age_days,
            is_flake,
            referenced_by: refs,
            children,
            duplicate_count: 1,
        });
    }

    // Build duplicate groups and annotate duplicate counts
    let node_lookup: HashMap<String, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.node_id.clone(), i))
        .collect();

    let mut duplicate_groups: Vec<DuplicateGroup> = Vec::new();
    let mut follows_suggestions: Vec<FollowsSuggestion> = Vec::new();
    let mut seen_snippets: BTreeSet<String> = BTreeSet::new();

    for (identity_key, mut nids) in by_identity {
        if nids.len() < 2 {
            continue;
        }
        nids.sort();
        let distinct_revs: BTreeSet<String> = nids
            .iter()
            .filter_map(|id| {
                let n = &nodes[*node_lookup.get(id)?];
                n.rev.clone().or_else(|| n.nar_hash.clone())
            })
            .collect();
        let source_display = nids
            .first()
            .and_then(|id| node_lookup.get(id))
            .map(|&i| nodes[i].source_display.clone())
            .unwrap_or_else(|| identity_key.clone());

        // Pick canonical target to follow (prefer a direct root input!)
        let canonical_root_name: Option<String> = nids.iter().find_map(|id| {
            let n = &nodes[*node_lookup.get(id)?];
            n.root_input_names.first().cloned()
        });
        // Fallback: pick the first direct parent's `<parent>/<child>` path if no direct root input
        let fallback_follow_target: Option<String> = if canonical_root_name.is_none() {
            nids.iter().find_map(|id| {
                let n = &nodes[*node_lookup.get(id)?];
                n.referenced_by.iter().find_map(|e| {
                    e.parent_root_input
                        .as_ref()
                        .map(|p| format!("{p}/{}", e.input_name))
                })
            })
        } else {
            None
        };

        let count = nids.len();
        for id in &nids {
            if let Some(&idx) = node_lookup.get(id) {
                nodes[idx].duplicate_count = count;
                // Generate `.follows` suggestions for non-direct or secondary nodes
                let follow_target = canonical_root_name
                    .as_deref()
                    .or(fallback_follow_target.as_deref());
                if let Some(target_follow) = follow_target {
                    for edge in &nodes[idx].referenced_by {
                        if edge.via_follows || edge.parent_node == root_name {
                            continue;
                        }
                        if let Some(ref parent_root) = edge.parent_root_input {
                            let lhs = format!("{parent_root}/{}", edge.input_name);
                            if lhs == target_follow {
                                continue;
                            }
                            let snippet = format!(
                                "{parent_root}.inputs.{}.follows = \"{target_follow}\";",
                                edge.input_name
                            );
                            if seen_snippets.insert(snippet.clone()) {
                                follows_suggestions.push(FollowsSuggestion {
                                    identity_key: identity_key.clone(),
                                    target_node: id.clone(),
                                    snippet,
                                    reason: format!(
                                        "deduplicates '{id}' ({source_display}) onto '{target_follow}'"
                                    ),
                                });
                            }
                        }
                    }
                }
            }
        }

        duplicate_groups.push(DuplicateGroup {
            identity_key,
            source_display,
            node_ids: nids,
            distinct_revs: distinct_revs.len().max(1),
        });
    }

    duplicate_groups.sort_by(|a, b| {
        b.node_ids
            .len()
            .cmp(&a.node_ids.len())
            .then_with(|| a.identity_key.cmp(&b.identity_key))
    });

    nodes.sort_by(|a, b| {
        b.is_direct
            .cmp(&a.is_direct)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    let direct_count = nodes.iter().filter(|n| n.is_direct).count();
    let total_nodes = nodes.len();
    let transitive_count = total_nodes.saturating_sub(direct_count);

    Ok(FlakeInputsReport {
        lock_path: lock_path.to_path_buf(),
        total_nodes,
        direct_count,
        transitive_count,
        duplicate_groups,
        follows_suggestions,
        nodes,
    })
}

fn format_age_short(age_days: Option<i64>) -> String {
    match age_days {
        None => "-".to_owned(),
        Some(0) => "today".to_owned(),
        Some(d) if d < 30 => format!("{d}d ago"),
        Some(d) if d < 365 => format!("{}mo ago", d / 30),
        Some(d) => format!("{:.1}y ago", d as f64 / 365.0),
    }
}

pub fn format_inputs_report(
    report: &FlakeInputsReport,
    duplicates_only: bool,
    use_color: bool,
) -> String {
    let (bold, dim, cyan, green, yellow, red, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[2m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[31m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{bold}Flake Inputs{reset} ({}) — {} total ({} direct, {} transitive, {} duplicate group{})",
        report.lock_path.display(),
        report.total_nodes,
        report.direct_count,
        report.transitive_count,
        report.duplicate_groups.len(),
        if report.duplicate_groups.len() == 1 {
            ""
        } else {
            "s"
        }
    );

    let shown: Vec<&FlakeInputNode> = report
        .nodes
        .iter()
        .filter(|n| !duplicates_only || n.duplicate_count > 1)
        .collect();

    if shown.is_empty() {
        if duplicates_only {
            let _ = writeln!(
                out,
                "\n  {green}✓ No duplicate flake inputs detected!{reset}"
            );
        } else {
            let _ = writeln!(out, "\n  (no locked inputs)");
        }
        return out;
    }

    let _ = writeln!(
        out,
        "\n{dim}  {:<24} {:<36} {:<9} {:<9} FLAGS{reset}",
        "INPUT", "SOURCE", "REV", "AGE"
    );
    let _ = writeln!(out, "{dim}  {}{reset}", "-".repeat(92));

    for n in shown {
        let label = if let Some(first_root) = n.root_input_names.first() {
            if first_root == &n.node_id {
                n.node_id.clone()
            } else {
                format!("{first_root} ({})", n.node_id)
            }
        } else {
            format!("↳ {}", n.node_id)
        };
        let rev = n.short_rev.as_deref().unwrap_or("-");
        let age = format_age_short(n.age_days);
        let age_col = match n.age_days {
            Some(d) if d >= 180 => red,
            Some(d) if d >= 45 => yellow,
            Some(_) => green,
            None => dim,
        };
        let mut flags = Vec::new();
        if n.is_direct {
            flags.push(format!("{cyan}direct{reset}"));
        }
        if !n.is_flake {
            flags.push(format!("{dim}flake=false{reset}"));
        }
        if n.duplicate_count > 1 {
            flags.push(format!("{yellow}DUP ×{}{reset}", n.duplicate_count));
        }
        let _ = writeln!(
            out,
            "  {:<24} {:<36} {:<9} {age_col}{:<9}{reset} {}",
            truncate_chars(&label, 24),
            truncate_chars(&n.source_display, 36),
            rev,
            age,
            flags.join(" ")
        );
    }

    if !report.duplicate_groups.is_empty() {
        let _ = writeln!(out, "\n{bold}{yellow}Duplicate Inputs:{reset}");
        for g in &report.duplicate_groups {
            let _ = writeln!(
                out,
                "  • {bold}{}{reset} ({} copies, {} distinct rev{}): {}",
                g.source_display,
                g.node_ids.len(),
                g.distinct_revs,
                if g.distinct_revs == 1 { "" } else { "s" },
                g.node_ids.join(", ")
            );
        }
    }

    if !report.follows_suggestions.is_empty() {
        let _ = writeln!(
            out,
            "\n{bold}{cyan}Suggested `.follows` fixes for flake.nix:{reset}"
        );
        for s in &report.follows_suggestions {
            let _ = writeln!(
                out,
                "  {green}{}{reset}  {dim}# {}{reset}",
                s.snippet, s.reason
            );
        }
    }

    out
}

// ============================================================================
// Interactive TUI (`jix flake inputs --tui`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputsSortMode {
    Default,
    Oldest,
    Duplicates,
}

impl InputsSortMode {
    fn label(self) -> &'static str {
        match self {
            Self::Default => "direct+name",
            Self::Oldest => "age (oldest)",
            Self::Duplicates => "duplicates",
        }
    }
    fn next(self) -> Self {
        match self {
            Self::Default => Self::Oldest,
            Self::Oldest => Self::Duplicates,
            Self::Duplicates => Self::Default,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputsTuiAction {
    Continue,
    Quit,
    UpdateInput(String),
}

pub struct FlakeInputsTuiState {
    pub report: FlakeInputsReport,
    pub filtered: Vec<usize>,
    pub cursor: usize,
    pub scroll: usize,
    pub duplicates_only: bool,
    pub sort_mode: InputsSortMode,
    pub search_mode: bool,
    pub search_query: String,
    pub show_follows_overlay: bool,
    pub status_msg: Option<String>,
}

impl FlakeInputsTuiState {
    pub fn new(report: FlakeInputsReport, duplicates_only: bool) -> Self {
        let mut s = Self {
            report,
            filtered: Vec::new(),
            cursor: 0,
            scroll: 0,
            duplicates_only,
            sort_mode: InputsSortMode::Default,
            search_mode: false,
            search_query: String::new(),
            show_follows_overlay: false,
            status_msg: None,
        };
        s.rebuild_view();
        s
    }

    pub fn reload(&mut self, report: FlakeInputsReport, msg: String) {
        self.report = report;
        self.status_msg = Some(msg);
        self.rebuild_view();
    }

    pub fn rebuild_view(&mut self) {
        let q = self.search_query.trim().to_ascii_lowercase();
        let mut idxs: Vec<usize> = self
            .report
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| {
                if self.duplicates_only && n.duplicate_count <= 1 {
                    return false;
                }
                if q.is_empty() {
                    return true;
                }
                n.node_id.to_ascii_lowercase().contains(&q)
                    || n.source_display.to_ascii_lowercase().contains(&q)
                    || n.root_input_names
                        .iter()
                        .any(|r| r.to_ascii_lowercase().contains(&q))
            })
            .map(|(i, _)| i)
            .collect();

        match self.sort_mode {
            InputsSortMode::Default => {
                idxs.sort_by(|&a, &b| {
                    let na = &self.report.nodes[a];
                    let nb = &self.report.nodes[b];
                    nb.is_direct
                        .cmp(&na.is_direct)
                        .then_with(|| na.node_id.cmp(&nb.node_id))
                });
            }
            InputsSortMode::Oldest => {
                idxs.sort_by(|&a, &b| {
                    let na = &self.report.nodes[a];
                    let nb = &self.report.nodes[b];
                    nb.age_days
                        .unwrap_or(-1)
                        .cmp(&na.age_days.unwrap_or(-1))
                        .then_with(|| na.node_id.cmp(&nb.node_id))
                });
            }
            InputsSortMode::Duplicates => {
                idxs.sort_by(|&a, &b| {
                    let na = &self.report.nodes[a];
                    let nb = &self.report.nodes[b];
                    nb.duplicate_count
                        .cmp(&na.duplicate_count)
                        .then_with(|| na.identity_key.cmp(&nb.identity_key))
                        .then_with(|| na.node_id.cmp(&nb.node_id))
                });
            }
        }

        self.filtered = idxs;
        if self.filtered.is_empty() {
            self.cursor = 0;
            self.scroll = 0;
        } else if self.cursor >= self.filtered.len() {
            self.cursor = self.filtered.len() - 1;
        }
    }

    pub fn selected(&self) -> Option<&FlakeInputNode> {
        self.filtered
            .get(self.cursor)
            .and_then(|&i| self.report.nodes.get(i))
    }

    pub fn handle_event(
        &mut self,
        key: Key,
        raw_char: Option<char>,
        visible_rows: usize,
    ) -> InputsTuiAction {
        if self.search_mode {
            match key {
                Key::Enter => self.search_mode = false,
                Key::Quit => {
                    self.search_mode = false;
                    self.search_query.clear();
                    self.rebuild_view();
                }
                Key::Back => {
                    self.search_query.pop();
                    self.rebuild_view();
                }
                _ => {
                    if let Some(c) = raw_char
                        && !c.is_control()
                    {
                        self.search_query.push(c);
                        self.rebuild_view();
                    }
                }
            }
            return InputsTuiAction::Continue;
        }

        let len = self.filtered.len();
        let page = visible_rows.max(1);
        match key {
            Key::Quit => {
                if self.show_follows_overlay {
                    self.show_follows_overlay = false;
                } else if !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.rebuild_view();
                } else {
                    return InputsTuiAction::Quit;
                }
            }
            Key::Up => {
                self.cursor = self.cursor.saturating_sub(1);
                if self.cursor < self.scroll {
                    self.scroll = self.cursor;
                }
            }
            Key::Down => {
                if self.cursor + 1 < len {
                    self.cursor += 1;
                    if self.cursor >= self.scroll + page {
                        self.scroll = self.cursor + 1 - page;
                    }
                }
            }
            Key::Home => {
                self.cursor = 0;
                self.scroll = 0;
            }
            Key::End => {
                if len > 0 {
                    self.cursor = len - 1;
                    self.scroll = self.cursor.saturating_sub(page.saturating_sub(1));
                }
            }
            Key::PageUp => {
                self.cursor = self.cursor.saturating_sub(page);
                self.scroll = self.scroll.saturating_sub(page);
            }
            Key::PageDown => {
                if len > 0 {
                    self.cursor = (self.cursor + page).min(len - 1);
                    if self.cursor >= self.scroll + page {
                        self.scroll = self.cursor + 1 - page;
                    }
                }
            }
            Key::Delete => {
                // `d` toggles duplicates-only filter
                self.duplicates_only = !self.duplicates_only;
                self.rebuild_view();
            }
            Key::ToggleSort => {
                self.sort_mode = self.sort_mode.next();
                self.rebuild_view();
            }
            Key::Filter => {
                // `f` toggles `.follows` fix overlay
                self.show_follows_overlay = !self.show_follows_overlay;
            }
            Key::Search => {
                self.search_mode = true;
            }
            Key::Unlink => {
                // `u` updates the selected root input
                if let Some(sel) = self.selected() {
                    if let Some(root_name) = sel.root_input_names.first() {
                        return InputsTuiAction::UpdateInput(root_name.clone());
                    }
                    self.status_msg = Some(format!(
                        "'{}' is a transitive input — add a `.follows` or update its parent",
                        sel.node_id
                    ));
                }
            }
            _ => {}
        }
        InputsTuiAction::Continue
    }

    pub fn render(&self, cols: usize, rows: usize) -> String {
        let mut out = String::with_capacity(4096);

        let dup_badge = if self.duplicates_only {
            "  \x1b[33m[DUPLICATES ONLY]\x1b[0m"
        } else {
            ""
        };
        let search_badge = if self.search_mode {
            format!("  \x1b[36m/{}_\x1b[0m", self.search_query)
        } else if !self.search_query.is_empty() {
            format!("  \x1b[36mfilter: {}\x1b[0m", self.search_query)
        } else {
            String::new()
        };
        let _ = write!(
            out,
            "\x1b[1m\x1b[36mjix flake inputs --tui\x1b[0m  |  {} inputs ({} direct, {} dup groups)  |  sort: \x1b[33m{}\x1b[0m{dup_badge}{search_badge}\r\n",
            self.report.total_nodes,
            self.report.direct_count,
            self.report.duplicate_groups.len(),
            self.sort_mode.label()
        );
        let _ = write!(out, "\x1b[2m{}\x1b[0m\r\n", "─".repeat(cols.min(140)));

        let body_rows = rows.saturating_sub(5).max(6);

        if self.show_follows_overlay {
            let _ = write!(
                out,
                "\x1b[1m\x1b[33mSuggested `.follows` fixes ({}):\x1b[0m  (press `f` or `Esc` to return)\r\n\r\n",
                self.report.follows_suggestions.len()
            );
            if self.report.follows_suggestions.is_empty() {
                let _ = write!(
                    out,
                    "  \x1b[32m✓ No duplicate inputs requiring `.follows`!\x1b[0m\r\n"
                );
            } else {
                for s in self
                    .report
                    .follows_suggestions
                    .iter()
                    .take(body_rows.saturating_sub(3))
                {
                    let _ = write!(
                        out,
                        "  \x1b[32m{}\x1b[0m\r\n    \x1b[2m# {}\x1b[0m\r\n",
                        truncate_chars(&s.snippet, cols.saturating_sub(4)),
                        truncate_chars(&s.reason, cols.saturating_sub(6))
                    );
                }
            }
        } else {
            let list_rows = (body_rows * 3 / 5).max(4);
            let detail_rows = body_rows.saturating_sub(list_rows + 1);

            if self.filtered.is_empty() {
                let _ = write!(out, "  \x1b[2m(no matching inputs)\x1b[0m\r\n");
            } else {
                let end = (self.scroll + list_rows).min(self.filtered.len());
                for pos in self.scroll..end {
                    let node = &self.report.nodes[self.filtered[pos]];
                    let is_sel = pos == self.cursor;
                    let prefix = if is_sel { "\x1b[7m> " } else { "  " };
                    let suffix = if is_sel { "\x1b[0m" } else { "" };
                    let label = if let Some(r) = node.root_input_names.first() {
                        r.clone()
                    } else {
                        format!("↳ {}", node.node_id)
                    };
                    let age = format_age_short(node.age_days);
                    let rev = node.short_rev.as_deref().unwrap_or("-");
                    let dup = if node.duplicate_count > 1 {
                        format!(" [DUP ×{}]", node.duplicate_count)
                    } else {
                        String::new()
                    };
                    let line = format!(
                        "{:<22} {:<32} {:<8} {:<9}{}",
                        truncate_chars(&label, 22),
                        truncate_chars(&node.source_display, 32),
                        rev,
                        age,
                        dup
                    );
                    let _ = write!(
                        out,
                        "{prefix}{}{suffix}\r\n",
                        truncate_chars(&line, cols.saturating_sub(2))
                    );
                }
                for _ in (end - self.scroll)..list_rows {
                    let _ = write!(out, "\r\n");
                }
            }

            let _ = write!(out, "\x1b[2m{}\x1b[0m\r\n", "─".repeat(cols.min(140)));
            if let Some(sel) = self.selected() {
                let mut lines: Vec<String> = Vec::new();
                lines.push(format!(
                    "\x1b[1m{}\x1b[0m  ({})  {}  rev: {}",
                    sel.node_id,
                    if sel.is_direct {
                        "direct"
                    } else {
                        "transitive"
                    },
                    sel.source_display,
                    sel.rev.as_deref().unwrap_or("-")
                ));
                if let Some(ref nh) = sel.nar_hash {
                    lines.push(format!("  \x1b[2mnarHash:\x1b[0m   {nh}"));
                }
                if !sel.referenced_by.is_empty() {
                    let refs: Vec<String> = sel
                        .referenced_by
                        .iter()
                        .map(|e| {
                            if e.via_follows {
                                format!("{}.{} (follows)", e.parent_node, e.input_name)
                            } else {
                                format!("{}.{}", e.parent_node, e.input_name)
                            }
                        })
                        .collect();
                    lines.push(format!(
                        "  \x1b[2mpulled by:\x1b[0m {}",
                        truncate_chars(&refs.join(", "), cols.saturating_sub(14))
                    ));
                }
                if !sel.children.is_empty() {
                    let kids: Vec<String> = sel
                        .children
                        .iter()
                        .map(|(k, v)| format!("{k}->{v}"))
                        .collect();
                    lines.push(format!(
                        "  \x1b[2minputs:\x1b[0m    {}",
                        truncate_chars(&kids.join(", "), cols.saturating_sub(14))
                    ));
                }
                for s in self
                    .report
                    .follows_suggestions
                    .iter()
                    .filter(|s| s.target_node == sel.node_id)
                {
                    lines.push(format!("  \x1b[32mfix:\x1b[0m       {}", s.snippet));
                }
                for l in lines.into_iter().take(detail_rows) {
                    let _ = write!(out, "{l}\r\n");
                }
            }
        }

        if let Some(ref msg) = self.status_msg {
            let _ = write!(
                out,
                "\x1b[33m{}\x1b[0m\r\n",
                truncate_chars(msg, cols.saturating_sub(2))
            );
        }
        let _ = write!(
            out,
            "\x1b[2mj/k:move  d:dups-only  s:sort  /:search  f:follows-fixes  u:update-input  q:quit\x1b[0m"
        );
        out
    }
}

pub fn run_flake_inputs(
    flake_dir: &Path,
    tui: bool,
    duplicates_only: bool,
    json: bool,
) -> ExitCode {
    let report = match analyze_flake_inputs(flake_dir) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => {
                println!("{s}");
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("error serializing JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if tui && std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
        #[cfg(unix)]
        {
            return run_flake_inputs_tui_loop(flake_dir, report, duplicates_only);
        }
    }

    let use_color = std::io::stdout().is_terminal();
    print!(
        "{}",
        format_inputs_report(&report, duplicates_only, use_color)
    );
    ExitCode::SUCCESS
}

#[cfg(unix)]
fn run_flake_inputs_tui_loop(
    flake_dir: &Path,
    initial: FlakeInputsReport,
    duplicates_only: bool,
) -> ExitCode {
    let mut state = FlakeInputsTuiState::new(initial, duplicates_only);

    loop {
        let raw = match raw_tty::RawTerminal::enter() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error entering TUI: {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut stdout = std::io::stdout();
        let _ = write!(stdout, "\x1b[?1049h\x1b[?25l");
        let _ = stdout.flush();

        let action = loop {
            let (cols, rows) = detect_term_size();
            let vis = (rows.saturating_sub(5) * 3 / 5).max(4);
            let frame = state.render(cols, rows);
            let _ = raw.draw(&frame);

            match raw.read_event() {
                Ok((k, ch)) => match state.handle_event(k, ch, vis) {
                    InputsTuiAction::Continue => {}
                    other => break other,
                },
                Err(_) => break InputsTuiAction::Quit,
            }
        };

        let _ = write!(stdout, "\x1b[?25h\x1b[?1049l");
        let _ = stdout.flush();
        drop(raw);

        match action {
            InputsTuiAction::Quit | InputsTuiAction::Continue => return ExitCode::SUCCESS,
            InputsTuiAction::UpdateInput(inp_name) => {
                eprintln!("Updating flake input '{inp_name}'...");
                let opts = crate::flake_update::FlakeUpdateOptions {
                    inputs: vec![inp_name.clone()],
                    ..Default::default()
                };
                let code = crate::flake_update::run_flake_update_with_opts(flake_dir, &opts);
                if let Ok(refreshed) = analyze_flake_inputs(flake_dir) {
                    let msg = if code == ExitCode::SUCCESS {
                        format!("Updated '{inp_name}' successfully")
                    } else {
                        format!("Update of '{inp_name}' exited with error")
                    };
                    state.reload(refreshed, msg);
                } else {
                    state.status_msg = Some(format!("Finished updating '{inp_name}'"));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_LOCK: &str = r#"{
      "nodes": {
        "flake-utils": {
          "locked": { "lastModified": 1700000000, "narHash": "sha256-aaa=", "owner": "numtide", "repo": "flake-utils", "rev": "1111111111111111", "type": "github" },
          "original": { "owner": "numtide", "repo": "flake-utils", "type": "github" }
        },
        "nixpkgs": {
          "locked": { "lastModified": 1760000000, "narHash": "sha256-bbb=", "owner": "NixOS", "repo": "nixpkgs", "rev": "2222222222222222", "type": "github" },
          "original": { "owner": "NixOS", "repo": "nixpkgs", "type": "github" }
        },
        "nixpkgs_2": {
          "locked": { "lastModified": 1750000000, "narHash": "sha256-ccc=", "owner": "NixOS", "repo": "nixpkgs", "rev": "3333333333333333", "type": "github" },
          "original": { "owner": "NixOS", "repo": "nixpkgs", "type": "github" }
        },
        "rust-overlay": {
          "inputs": { "nixpkgs": "nixpkgs_2" },
          "locked": { "lastModified": 1760000000, "narHash": "sha256-ddd=", "owner": "oxalica", "repo": "rust-overlay", "rev": "4444444444444444", "type": "github" },
          "original": { "owner": "oxalica", "repo": "rust-overlay", "type": "github" }
        },
        "root": {
          "inputs": {
            "flake-utils": "flake-utils",
            "nixpkgs": "nixpkgs",
            "rust-overlay": "rust-overlay"
          }
        }
      },
      "root": "root",
      "version": 7
    }"#;

    #[test]
    fn detects_duplicate_nixpkgs_and_generates_follows_fix() {
        let rep = analyze_flake_lock_str(Path::new("/tmp/flake.lock"), SAMPLE_LOCK).unwrap();
        assert_eq!(rep.total_nodes, 4);
        assert_eq!(rep.direct_count, 3);
        assert_eq!(rep.transitive_count, 1);
        assert_eq!(rep.duplicate_groups.len(), 1);
        assert_eq!(rep.duplicate_groups[0].identity_key, "nixpkgs");
        assert_eq!(rep.duplicate_groups[0].distinct_revs, 2);
        assert_eq!(rep.follows_suggestions.len(), 1);
        assert_eq!(
            rep.follows_suggestions[0].snippet,
            "rust-overlay.inputs.nixpkgs.follows = \"nixpkgs\";"
        );
    }

    #[test]
    fn tui_state_filters_sorts_and_toggles_follows_overlay() {
        let rep = analyze_flake_lock_str(Path::new("/tmp/flake.lock"), SAMPLE_LOCK).unwrap();
        let mut st = FlakeInputsTuiState::new(rep, false);
        assert_eq!(st.filtered.len(), 4);

        // Toggle duplicates-only
        st.handle_event(Key::Delete, Some('d'), 10);
        assert_eq!(st.filtered.len(), 2);

        // Toggle follows overlay
        st.handle_event(Key::Filter, Some('f'), 10);
        assert!(st.show_follows_overlay);
        let frame = st.render(100, 24);
        assert!(frame.contains("rust-overlay.inputs.nixpkgs.follows"));

        // Esc/Quit closes overlay first
        st.handle_event(Key::Quit, None, 10);
        assert!(!st.show_follows_overlay);
    }
}
