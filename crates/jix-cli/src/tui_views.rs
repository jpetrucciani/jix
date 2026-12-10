//! Additional interactive raw-terminal ANSI TUIs (`#![forbid(unsafe_code)]`):
//!
//! 1. `jix generations --tui` — NixOS / Home-Manager generation time-machine with live
//!    closure diff preview, rollback (`r`), and multi-select pruning (`Space` + `d`).
//! 2. `jix diff-closures --tui` — interactive upgrade auditor with size-delta sorting (`s`),
//!    change-kind filtering (`f`), live search (`/`), and inline `why-depends` chain (`w`).
//! 3. `jix eval --profile --tui` — in-terminal flame explorer across Files / Functions /
//!    Derivations with `$EDITOR` jump (`e`) to the exact hot line.
//! 4. `jix search --tui` — instant `<5ms` interactive fuzzy package browser with live
//!    description preview, run (`r`), shell (`s`), and print (`Enter`).
//! 5. `jix log --tui` — build-failure post-mortem browser over `/nix/var/log/nix/drvs/`
//!    with phase filtering (`f`), error-line jumping (`e`), and live search (`/`).

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use jix_vm::{JixConfig, NixDaemonClient, ProfileRow, ProfileSnapshot};

use crate::closure_diff::{
    ChangeKind, ClosureDiffReport, PackageChange, diff_store_closures, format_size_delta,
    parse_store_path_name,
};
use crate::generations::{GenerationEntry, format_utc_timestamp};
use crate::log_cmd::{DEFAULT_LOG_DIR, detect_phase_name, is_error_line, read_log_file};
use crate::search::{SearchHit, annotate_local_store_hits, search_index_content};
#[cfg(unix)]
use crate::tui_explore::raw_tty;
use crate::tui_explore::{Key, detect_term_size, render_bar, truncate_chars};

// ============================================================================
// 1. Interactive Generations Time-Machine (`jix generations --tui`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GenerationsTuiAction {
    Continue,
    Quit,
    Rollback(u64),
    DeleteMarked(Vec<u64>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GenConfirm {
    None,
    Rollback(u64),
    DeleteMarked,
}

#[derive(Clone, Debug)]
pub struct GenerationsTuiState {
    pub profile_label: String,
    pub entries: Vec<GenerationEntry>,
    pub dry_run: bool,
    pub cursor: usize,
    pub scroll: usize,
    pub marked: HashSet<u64>,
    pub search_query: String,
    pub search_editing: bool,
    confirm: GenConfirm,
    pub diff_cache: HashMap<u64, Result<ClosureDiffReport, String>>,
    pub status_message: Option<String>,
}

impl GenerationsTuiState {
    pub fn new(profile_label: String, entries: Vec<GenerationEntry>, dry_run: bool) -> Self {
        Self {
            profile_label,
            entries,
            dry_run,
            cursor: 0,
            scroll: 0,
            marked: HashSet::new(),
            search_query: String::new(),
            search_editing: false,
            confirm: GenConfirm::None,
            diff_cache: HashMap::new(),
            status_message: None,
        }
    }

    pub fn current_entry(&self) -> Option<&GenerationEntry> {
        self.entries
            .iter()
            .find(|e| e.is_current)
            .or_else(|| self.entries.first())
    }

    pub fn visible_indices(&self) -> Vec<usize> {
        let q = self.search_query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return (0..self.entries.len()).collect();
        }
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.number.to_string().contains(&q)
                    || e.label.to_ascii_lowercase().contains(&q)
                    || e.timestamp_utc.to_ascii_lowercase().contains(&q)
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn selected_entry(&self) -> Option<&GenerationEntry> {
        let vis = self.visible_indices();
        vis.get(self.cursor).and_then(|&i| self.entries.get(i))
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

    pub fn ensure_selected_diff(&mut self, store_override: Option<&str>) {
        let Some(sel) = self.selected_entry().cloned() else {
            return;
        };
        if self.diff_cache.contains_key(&sel.number) {
            return;
        }
        let Some(cur) = self.current_entry().cloned() else {
            return;
        };
        let cfg = JixConfig::load();
        if sel.number == cur.number {
            // Compare current against previous generation if one exists
            if let Some(prev) = self.entries.iter().find(|e| e.number < cur.number) {
                let res =
                    diff_store_closures(&prev.store_path, &cur.store_path, store_override, &cfg)
                        .map(|mut r| {
                            r.from_label = format!("gen {}", prev.number);
                            r.to_label = format!("gen {} (current)", cur.number);
                            r
                        });
                self.diff_cache.insert(sel.number, res);
            }
            return;
        }
        let res = diff_store_closures(&sel.store_path, &cur.store_path, store_override, &cfg).map(
            |mut r| {
                r.from_label = format!("gen {}", sel.number);
                r.to_label = format!("gen {} (current)", cur.number);
                r
            },
        );
        self.diff_cache.insert(sel.number, res);
    }

    pub fn handle_event(
        &mut self,
        key: Key,
        ch: Option<char>,
        visible_rows: usize,
    ) -> GenerationsTuiAction {
        self.status_message = None;
        let page = visible_rows.max(1);

        if self.confirm != GenConfirm::None {
            let pending = self.confirm;
            match key {
                Key::ConfirmYes | Key::Enter => {
                    self.confirm = GenConfirm::None;
                    match pending {
                        GenConfirm::Rollback(gen_num) => {
                            return GenerationsTuiAction::Rollback(gen_num);
                        }
                        GenConfirm::DeleteMarked => {
                            let mut nums: Vec<u64> = self.marked.iter().copied().collect();
                            nums.sort_unstable();
                            return GenerationsTuiAction::DeleteMarked(nums);
                        }
                        GenConfirm::None => {}
                    }
                }
                Key::ConfirmNo | Key::Quit | Key::Back => {
                    self.confirm = GenConfirm::None;
                    self.status_message = Some("Cancelled.".to_owned());
                }
                _ => {}
            }
            return GenerationsTuiAction::Continue;
        }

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
                }
                Key::Back => {
                    self.search_query.pop();
                    self.cursor = 0;
                    self.scroll = 0;
                }
                _ => {
                    if let Some(c) = ch
                        && !c.is_control()
                    {
                        self.search_query.push(c);
                        self.cursor = 0;
                        self.scroll = 0;
                    }
                }
            }
            return GenerationsTuiAction::Continue;
        }

        let len = self.visible_indices().len();
        match key {
            Key::Quit => {
                if !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.cursor = 0;
                    self.scroll = 0;
                    return GenerationsTuiAction::Continue;
                }
                return GenerationsTuiAction::Quit;
            }
            Key::Search => self.search_editing = true,
            Key::Down => {
                if len > 0 && self.cursor + 1 < len {
                    self.cursor += 1;
                }
                self.adjust_scroll(page);
            }
            Key::Up => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                }
                self.adjust_scroll(page);
            }
            Key::Home => {
                self.cursor = 0;
                self.adjust_scroll(page);
            }
            Key::End => {
                if len > 0 {
                    self.cursor = len - 1;
                }
                self.adjust_scroll(page);
            }
            Key::PageDown => {
                if len > 0 {
                    self.cursor = (self.cursor + page).min(len - 1);
                }
                self.adjust_scroll(page);
            }
            Key::PageUp => {
                self.cursor = self.cursor.saturating_sub(page);
                self.adjust_scroll(page);
            }
            Key::Space => {
                if let Some(sel) = self.selected_entry().cloned() {
                    if sel.is_current {
                        self.status_message =
                            Some("Cannot mark the active current generation for deletion.".into());
                    } else if !self.marked.remove(&sel.number) {
                        self.marked.insert(sel.number);
                    }
                }
            }
            Key::ReverseRefs => {
                // `r` triggers rollback confirmation to selected generation
                if let Some(sel) = self.selected_entry().cloned() {
                    if sel.is_current {
                        self.status_message =
                            Some(format!("Generation {} is already active.", sel.number));
                    } else {
                        self.confirm = GenConfirm::Rollback(sel.number);
                    }
                }
            }
            Key::Delete => {
                if self.marked.is_empty() {
                    self.status_message = Some(
                        "No generations marked — press Space to mark old generations first.".into(),
                    );
                } else {
                    self.confirm = GenConfirm::DeleteMarked;
                }
            }
            _ => {}
        }
        GenerationsTuiAction::Continue
    }

    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, cyan, green, red, yellow, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[36m", "\x1b[32m", "\x1b[31m", "\x1b[33m",
                "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "", "")
        };

        let w = width.max(64);
        let list_rows = height.saturating_sub(14).max(3);
        let vis = self.visible_indices();

        let search_badge = if self.search_editing {
            format!("  |  search: {yellow}/{}▌{reset}", self.search_query)
        } else if !self.search_query.is_empty() {
            format!("  |  filter: {yellow}/{}{reset}", self.search_query)
        } else {
            String::new()
        };
        let dry_badge = if self.dry_run {
            format!("  {yellow}[DRY-RUN]{reset}")
        } else {
            String::new()
        };

        let mut out = String::new();
        let _ = writeln!(
            out,
            "{bold}jix generations --tui{reset}{dry_badge}  |  {cyan}{}{reset}  |  {} gens  |  marked: {red}{}{reset}{search_badge}",
            truncate_chars(&self.profile_label, 34),
            self.entries.len(),
            self.marked.len(),
        );
        let _ = writeln!(
            out,
            "{bold}    {:>6}  {:19}  LABEL{reset}",
            "GEN", "TIMESTAMP (UTC)"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));

        let label_col = w.saturating_sub(35).max(16);
        if vis.is_empty() {
            let _ = writeln!(out, "  (no matching generations)");
            for _ in 1..list_rows {
                let _ = writeln!(out);
            }
        } else {
            let start = self.scroll.min(vis.len().saturating_sub(1));
            let end = (start + list_rows).min(vis.len());
            for (pos, &idx) in vis[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let e = &self.entries[idx];
                let is_sel = row_idx == self.cursor;
                let ptr = if is_sel { ">" } else { " " };
                let mark = if e.is_current {
                    "*"
                } else if self.marked.contains(&e.number) {
                    "x"
                } else {
                    " "
                };
                let lbl = truncate_chars(&e.label, label_col);
                if is_sel {
                    let _ = writeln!(
                        out,
                        "{rev}{ptr} [{mark}] {:>4}  {:19}  {lbl}{reset}",
                        e.number, e.timestamp_utc
                    );
                } else if e.is_current {
                    let _ = writeln!(
                        out,
                        "{ptr} {green}[*]{reset} {bold}{:>4}{reset}  {:19}  {green}{lbl}{reset}",
                        e.number, e.timestamp_utc
                    );
                } else if self.marked.contains(&e.number) {
                    let _ = writeln!(
                        out,
                        "{ptr} {red}[x]{reset} {:>4}  {:19}  {red}{lbl}{reset}",
                        e.number, e.timestamp_utc
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{ptr} [ ] {:>4}  {dim}{:19}{reset}  {lbl}",
                        e.number, e.timestamp_utc
                    );
                }
            }
            for _ in (end - start)..list_rows {
                let _ = writeln!(out);
            }
        }

        // Bottom live closure diff preview pane (7 lines)
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        let mut preview_lines = 0usize;
        if let Some(sel) = self.selected_entry() {
            match self.diff_cache.get(&sel.number) {
                Some(Ok(rep)) => {
                    let _ = writeln!(
                        out,
                        "{bold}Closure diff ({} → {}):{reset}  {green}+{} added{reset}  {yellow}~{} changed{reset}  {red}-{} removed{reset}  ({cyan}{}{reset})",
                        rep.from_label,
                        rep.to_label,
                        rep.added.len(),
                        rep.changed.len(),
                        rep.removed.len(),
                        format_size_delta(rep.size_delta_bytes),
                    );
                    preview_lines += 1;
                    let mut top: Vec<&PackageChange> = rep
                        .added
                        .iter()
                        .chain(rep.changed.iter())
                        .chain(rep.removed.iter())
                        .collect();
                    top.sort_by(|a, b| {
                        b.size_delta_bytes
                            .unsigned_abs()
                            .cmp(&a.size_delta_bytes.unsigned_abs())
                    });
                    if top.is_empty() {
                        let _ = writeln!(out, "  {dim}(identical package versions){reset}");
                        preview_lines += 1;
                    } else {
                        for ch in top.into_iter().take(5) {
                            let ver = match ch.kind {
                                ChangeKind::Added => ch.new_versions.join(","),
                                ChangeKind::Removed => ch.old_versions.join(","),
                                _ => format!(
                                    "{} → {}",
                                    ch.old_versions.join(","),
                                    ch.new_versions.join(",")
                                ),
                            };
                            let line = format!(
                                "  {} {:24} {:28} ({})",
                                ch.kind.tag(),
                                truncate_chars(&ch.pname, 24),
                                truncate_chars(&ver, 28),
                                format_size_delta(ch.size_delta_bytes),
                            );
                            let _ = writeln!(out, "{}", truncate_chars(&line, w));
                            preview_lines += 1;
                        }
                    }
                }
                Some(Err(e)) => {
                    let _ = writeln!(
                        out,
                        "{dim}Closure diff unavailable: {}{reset}",
                        truncate_chars(e, w.saturating_sub(28))
                    );
                    preview_lines += 1;
                }
                None => {
                    let _ = writeln!(
                        out,
                        "{dim}Selected: gen {} ({}){reset}",
                        sel.number,
                        truncate_chars(&sel.store_path, w.saturating_sub(24))
                    );
                    preview_lines += 1;
                }
            }
        }
        while preview_lines < 6 {
            let _ = writeln!(out);
            preview_lines += 1;
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        match self.confirm {
            GenConfirm::Rollback(gen_num) => {
                let _ = writeln!(
                    out,
                    "{bold}{yellow}Roll back to generation {gen_num}? Press [y/Enter] to confirm, [n/Esc] to cancel.{reset}"
                );
            }
            GenConfirm::DeleteMarked => {
                let _ = writeln!(
                    out,
                    "{bold}{red}Delete {} marked generation link(s)? Press [y/Enter] to confirm, [n/Esc] to cancel.{reset}",
                    self.marked.len()
                );
            }
            GenConfirm::None => {
                if let Some(ref msg) = self.status_message {
                    let _ = writeln!(out, "{yellow}{msg}{reset}");
                } else {
                    let _ = writeln!(out);
                }
            }
        }
        let _ = write!(
            out,
            "{dim}Keys: j/k move  Space mark  d delete marked  r rollback to selected  / search  q/Esc quit{reset}"
        );
        out
    }
}

pub fn run_generations_tui(
    profile_label: String,
    entries: Vec<GenerationEntry>,
    dry_run: bool,
    store_override: Option<&str>,
) -> Result<Option<GenerationsTuiAction>, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Ok(None);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = GenerationsTuiState::new(profile_label, entries, dry_run);
        loop {
            let (w, h) = detect_term_size();
            let list_rows = h.saturating_sub(14).max(3);
            state.adjust_scroll(list_rows);
            state.ensure_selected_diff(store_override);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let (key, ch) = tty
                .read_event()
                .map_err(|e| format!("terminal read error: {e}"))?;
            match state.handle_event(key, ch, list_rows) {
                GenerationsTuiAction::Continue => {}
                action => return Ok(Some(action)),
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = (profile_label, entries, dry_run, store_override);
        Ok(None)
    }
}

// ============================================================================
// 2. Interactive Closure Upgrade Auditor (`jix diff-closures --tui`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffFilterMode {
    All,
    Added,
    Changed,
    Removed,
}

impl DiffFilterMode {
    pub fn next(self) -> Self {
        match self {
            Self::All => Self::Added,
            Self::Added => Self::Changed,
            Self::Changed => Self::Removed,
            Self::Removed => Self::All,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Added => "added",
            Self::Changed => "changed",
            Self::Removed => "removed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffSortMode {
    SizeDelta,
    Name,
}

impl DiffSortMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::SizeDelta => Self::Name,
            Self::Name => Self::SizeDelta,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SizeDelta => "size-delta",
            Self::Name => "name",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DiffClosuresTuiState {
    pub report: ClosureDiffReport,
    pub items: Vec<PackageChange>,
    pub filter: DiffFilterMode,
    pub sort: DiffSortMode,
    pub search_query: String,
    pub search_editing: bool,
    pub show_why: bool,
    pub why_cache: HashMap<String, String>,
    pub cursor: usize,
    pub scroll: usize,
}

impl DiffClosuresTuiState {
    pub fn new(report: ClosureDiffReport) -> Self {
        let mut items: Vec<PackageChange> = report
            .added
            .iter()
            .chain(report.changed.iter())
            .chain(report.removed.iter())
            .cloned()
            .collect();
        sort_diff_items(&mut items, DiffSortMode::SizeDelta);
        Self {
            report,
            items,
            filter: DiffFilterMode::All,
            sort: DiffSortMode::SizeDelta,
            search_query: String::new(),
            search_editing: false,
            show_why: false,
            why_cache: HashMap::new(),
            cursor: 0,
            scroll: 0,
        }
    }

    pub fn visible_indices(&self) -> Vec<usize> {
        let q = self.search_query.trim().to_ascii_lowercase();
        self.items
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                let kind_ok = match self.filter {
                    DiffFilterMode::All => true,
                    DiffFilterMode::Added => item.kind == ChangeKind::Added,
                    DiffFilterMode::Removed => item.kind == ChangeKind::Removed,
                    DiffFilterMode::Changed => matches!(
                        item.kind,
                        ChangeKind::Upgraded | ChangeKind::Downgraded | ChangeKind::Changed
                    ),
                };
                if !kind_ok {
                    return false;
                }
                if q.is_empty() {
                    return true;
                }
                item.pname.to_ascii_lowercase().contains(&q)
                    || item
                        .old_versions
                        .iter()
                        .any(|v| v.to_ascii_lowercase().contains(&q))
                    || item
                        .new_versions
                        .iter()
                        .any(|v| v.to_ascii_lowercase().contains(&q))
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn selected_item(&self) -> Option<&PackageChange> {
        let vis = self.visible_indices();
        vis.get(self.cursor).and_then(|&i| self.items.get(i))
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

    pub fn handle_event(&mut self, key: Key, ch: Option<char>, visible_rows: usize) -> bool {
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
                }
                Key::Back => {
                    self.search_query.pop();
                    self.cursor = 0;
                    self.scroll = 0;
                }
                _ => {
                    if let Some(c) = ch
                        && !c.is_control()
                    {
                        self.search_query.push(c);
                        self.cursor = 0;
                        self.scroll = 0;
                    }
                }
            }
            return true;
        }

        let len = self.visible_indices().len();
        match key {
            Key::Quit => {
                if !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.cursor = 0;
                    self.scroll = 0;
                    return true;
                }
                return false;
            }
            Key::Search => self.search_editing = true,
            Key::Why => self.show_why = !self.show_why,
            Key::Filter => {
                self.filter = self.filter.next();
                self.cursor = 0;
                self.scroll = 0;
            }
            Key::ToggleSort => {
                self.sort = self.sort.toggle();
                sort_diff_items(&mut self.items, self.sort);
                self.cursor = 0;
                self.scroll = 0;
            }
            Key::Down => {
                if len > 0 && self.cursor + 1 < len {
                    self.cursor += 1;
                }
                self.adjust_scroll(page);
            }
            Key::Up => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                }
                self.adjust_scroll(page);
            }
            Key::Home => {
                self.cursor = 0;
                self.adjust_scroll(page);
            }
            Key::End => {
                if len > 0 {
                    self.cursor = len - 1;
                }
                self.adjust_scroll(page);
            }
            Key::PageDown => {
                if len > 0 {
                    self.cursor = (self.cursor + page).min(len - 1);
                }
                self.adjust_scroll(page);
            }
            Key::PageUp => {
                self.cursor = self.cursor.saturating_sub(page);
                self.adjust_scroll(page);
            }
            _ => {}
        }
        true
    }

    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, cyan, green, red, yellow, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[36m", "\x1b[32m", "\x1b[31m", "\x1b[33m",
                "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "", "")
        };

        let w = width.max(64);
        let extra = usize::from(self.show_why);
        let visible_rows = height.saturating_sub(7 + extra).max(1);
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
            "{bold}jix diff-closures --tui{reset}  |  {green}+{}{reset} {yellow}~{}{reset} {red}-{}{reset}  |  delta: {cyan}{}{reset}  |  view: {cyan}{}{reset}  sort: {cyan}{}{reset}{search_badge}",
            self.report.added.len(),
            self.report.changed.len(),
            self.report.removed.len(),
            format_size_delta(self.report.size_delta_bytes),
            self.filter.label(),
            self.sort.label(),
        );
        let _ = writeln!(
            out,
            "{dim}{} → {}  ({}/{} shown){reset}",
            truncate_chars(&self.report.from_label, w / 3),
            truncate_chars(&self.report.to_label, w / 3),
            vis.len(),
            self.items.len(),
        );
        let _ = writeln!(
            out,
            "{bold}  TAG  {:>11}  {:28}  VERSIONS{reset}",
            "SIZE DELTA", "PACKAGE"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));

        let ver_col = w.saturating_sub(50).max(16);
        if vis.is_empty() {
            let _ = writeln!(out, "  (no matching package changes)");
        } else {
            let start = self.scroll.min(vis.len().saturating_sub(1));
            let end = (start + visible_rows).min(vis.len());
            for (pos, &idx) in vis[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let ch = &self.items[idx];
                let is_sel = row_idx == self.cursor;
                let ptr = if is_sel { ">" } else { " " };
                let ver = match ch.kind {
                    ChangeKind::Added => ch.new_versions.join(", "),
                    ChangeKind::Removed => ch.old_versions.join(", "),
                    _ => format!(
                        "{} → {}",
                        ch.old_versions.join(", "),
                        ch.new_versions.join(", ")
                    ),
                };
                let delta = format_size_delta(ch.size_delta_bytes);
                let pname = truncate_chars(&ch.pname, 28);
                let ver_s = truncate_chars(&ver, ver_col);
                let color = match ch.kind {
                    ChangeKind::Added => green,
                    ChangeKind::Removed => red,
                    ChangeKind::Upgraded | ChangeKind::Downgraded | ChangeKind::Changed => yellow,
                };
                if is_sel {
                    let _ = writeln!(
                        out,
                        "{rev}{ptr} {}  {:>11}  {pname:28}  {ver_s}{reset}",
                        ch.kind.tag(),
                        delta
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{ptr} {color}{}{reset}  {:>11}  {bold}{pname:28}{reset}  {ver_s}",
                        ch.kind.tag(),
                        delta
                    );
                }
            }
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        if self.show_why {
            let why_text = self
                .selected_item()
                .and_then(|sel| self.why_cache.get(&sel.pname))
                .map(String::as_str)
                .unwrap_or("(press w on a local store closure to trace runtime why-depends)");
            let _ = writeln!(
                out,
                "{green}Why:{reset} {}",
                truncate_chars(why_text, w.saturating_sub(6).max(20))
            );
        }
        let _ = write!(
            out,
            "{dim}Keys: j/k move  f filter (all/added/changed/removed)  s sort (size/name)  w why-depends  / search  q quit{reset}"
        );
        out
    }
}

fn sort_diff_items(items: &mut [PackageChange], mode: DiffSortMode) {
    items.sort_by(|a, b| match mode {
        DiffSortMode::SizeDelta => b
            .size_delta_bytes
            .unsigned_abs()
            .cmp(&a.size_delta_bytes.unsigned_abs())
            .then_with(|| a.pname.cmp(&b.pname)),
        DiffSortMode::Name => a.pname.cmp(&b.pname),
    });
}

/// Trace the shortest runtime `nix-daemon` reference chain from `root_store_path` to any path
/// whose parsed package name equals `target_pname`.
fn trace_runtime_why_depends(
    root_store_path: &str,
    target_pname: &str,
    store_override: Option<&str>,
) -> Option<String> {
    if !root_store_path.starts_with("/nix/store/") {
        return None;
    }
    let cfg = JixConfig::load();
    let mut client = NixDaemonClient::connect_configured(store_override, &cfg).ok()?;
    let mut visited: HashSet<String> = HashSet::new();
    let mut parent: HashMap<String, String> = HashMap::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    visited.insert(root_store_path.to_owned());
    queue.push_back(root_store_path.to_owned());

    while let Some(cur) = queue.pop_front() {
        let (pname, _) = parse_store_path_name(&cur);
        if pname == target_pname {
            let mut chain = vec![cur.clone()];
            let mut back = cur;
            while let Some(p) = parent.get(&back) {
                chain.push(p.clone());
                back = p.clone();
            }
            chain.reverse();
            let names: Vec<String> = chain
                .iter()
                .map(|p| {
                    let (n, v) = parse_store_path_name(p);
                    if v.is_empty() { n } else { format!("{n}-{v}") }
                })
                .collect();
            return Some(names.join(" → "));
        }
        if let Ok(Some(info)) = client.query_path_info(&cur) {
            for r in info.references {
                if r != cur && visited.insert(r.clone()) {
                    parent.insert(r.clone(), cur.clone());
                    queue.push_back(r);
                }
            }
        }
    }
    None
}

pub fn run_diff_closures_tui(
    report: ClosureDiffReport,
    root_from: &str,
    root_to: &str,
    store_override: Option<&str>,
) -> Result<bool, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Ok(false);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = DiffClosuresTuiState::new(report);
        loop {
            let (w, h) = detect_term_size();
            let extra = usize::from(state.show_why);
            let visible_rows = h.saturating_sub(7 + extra).max(1);
            state.adjust_scroll(visible_rows);
            if state.show_why
                && let Some(sel) = state.selected_item().cloned()
                && !state.why_cache.contains_key(&sel.pname)
            {
                let root = if sel.kind == ChangeKind::Removed {
                    root_from
                } else {
                    root_to
                };
                let chain = trace_runtime_why_depends(root, &sel.pname, store_override)
                    .unwrap_or_else(|| {
                        format!("no runtime reference path found for '{}'", sel.pname)
                    });
                state.why_cache.insert(sel.pname, chain);
            }
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let (key, ch) = tty
                .read_event()
                .map_err(|e| format!("terminal read error: {e}"))?;
            if !state.handle_event(key, ch, visible_rows) {
                return Ok(true);
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = (report, root_from, root_to, store_override);
        Ok(false)
    }
}

// ============================================================================
// 3. Interactive Eval Flame Explorer (`jix eval --profile --tui`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileTab {
    Files,
    Functions,
    Derivations,
}

impl ProfileTab {
    pub fn next(self) -> Self {
        match self {
            Self::Files => Self::Functions,
            Self::Functions => Self::Derivations,
            Self::Derivations => Self::Files,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Files => "Files",
            Self::Functions => "Functions",
            Self::Derivations => "Derivations",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileSortMode {
    SelfTime,
    TotalTime,
    Calls,
}

impl ProfileSortMode {
    pub fn next(self) -> Self {
        match self {
            Self::SelfTime => Self::TotalTime,
            Self::TotalTime => Self::Calls,
            Self::Calls => Self::SelfTime,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SelfTime => "self",
            Self::TotalTime => "total",
            Self::Calls => "calls",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProfileTuiAction {
    Continue,
    Quit,
    EditLocation { file: String, line: usize },
}

#[derive(Clone, Debug)]
pub struct ProfileTuiState {
    pub snapshot: ProfileSnapshot,
    pub tab: ProfileTab,
    pub sort: ProfileSortMode,
    pub search_query: String,
    pub search_editing: bool,
    pub cursor: usize,
    pub scroll: usize,
    pub status_message: Option<String>,
}

impl ProfileTuiState {
    pub fn new(snapshot: ProfileSnapshot) -> Self {
        Self {
            snapshot,
            tab: ProfileTab::Files,
            sort: ProfileSortMode::SelfTime,
            search_query: String::new(),
            search_editing: false,
            cursor: 0,
            scroll: 0,
            status_message: None,
        }
    }

    fn active_rows(&self) -> &[ProfileRow] {
        match self.tab {
            ProfileTab::Files => &self.snapshot.files,
            ProfileTab::Functions => &self.snapshot.functions,
            ProfileTab::Derivations => &self.snapshot.derivations,
        }
    }

    pub fn visible_rows_sorted(&self) -> Vec<&ProfileRow> {
        let q = self.search_query.trim().to_ascii_lowercase();
        let mut rows: Vec<&ProfileRow> = self
            .active_rows()
            .iter()
            .filter(|r| q.is_empty() || r.label.to_ascii_lowercase().contains(&q))
            .collect();
        rows.sort_by(|a, b| match self.sort {
            ProfileSortMode::SelfTime => b
                .self_ns
                .cmp(&a.self_ns)
                .then_with(|| b.total_ns.cmp(&a.total_ns)),
            ProfileSortMode::TotalTime => b
                .total_ns
                .cmp(&a.total_ns)
                .then_with(|| b.self_ns.cmp(&a.self_ns)),
            ProfileSortMode::Calls => b
                .calls
                .cmp(&a.calls)
                .then_with(|| b.self_ns.cmp(&a.self_ns)),
        });
        rows
    }

    pub fn selected_row(&self) -> Option<&ProfileRow> {
        let rows = self.visible_rows_sorted();
        rows.get(self.cursor).copied()
    }

    pub fn adjust_scroll(&mut self, visible_rows: usize) {
        let rows = visible_rows.max(1);
        let len = self.visible_rows_sorted().len();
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
    ) -> ProfileTuiAction {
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
                }
                Key::Back => {
                    self.search_query.pop();
                    self.cursor = 0;
                    self.scroll = 0;
                }
                _ => {
                    if let Some(c) = ch
                        && !c.is_control()
                    {
                        self.search_query.push(c);
                        self.cursor = 0;
                        self.scroll = 0;
                    }
                }
            }
            return ProfileTuiAction::Continue;
        }

        if let Some(c) = ch {
            match c {
                '1' => {
                    self.tab = ProfileTab::Files;
                    self.cursor = 0;
                    self.scroll = 0;
                    return ProfileTuiAction::Continue;
                }
                '2' => {
                    self.tab = ProfileTab::Functions;
                    self.cursor = 0;
                    self.scroll = 0;
                    return ProfileTuiAction::Continue;
                }
                '3' => {
                    self.tab = ProfileTab::Derivations;
                    self.cursor = 0;
                    self.scroll = 0;
                    return ProfileTuiAction::Continue;
                }
                _ => {}
            }
        }

        let len = self.visible_rows_sorted().len();
        match key {
            Key::Quit => {
                if !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.cursor = 0;
                    self.scroll = 0;
                    return ProfileTuiAction::Continue;
                }
                return ProfileTuiAction::Quit;
            }
            Key::Search => self.search_editing = true,
            Key::Filter => {
                self.tab = self.tab.next();
                self.cursor = 0;
                self.scroll = 0;
            }
            Key::ToggleSort => {
                self.sort = self.sort.next();
                self.cursor = 0;
                self.scroll = 0;
            }
            Key::Edit => {
                if let Some(sel) = self.selected_row() {
                    if let Some(ref f) = sel.file_path {
                        return ProfileTuiAction::EditLocation {
                            file: f.clone(),
                            line: sel.line.max(1),
                        };
                    }
                    self.status_message = Some("Selected entry has no local source file.".into());
                }
            }
            Key::Down => {
                if len > 0 && self.cursor + 1 < len {
                    self.cursor += 1;
                }
                self.adjust_scroll(page);
            }
            Key::Up => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                }
                self.adjust_scroll(page);
            }
            Key::Home => {
                self.cursor = 0;
                self.adjust_scroll(page);
            }
            Key::End => {
                if len > 0 {
                    self.cursor = len - 1;
                }
                self.adjust_scroll(page);
            }
            Key::PageDown => {
                if len > 0 {
                    self.cursor = (self.cursor + page).min(len - 1);
                }
                self.adjust_scroll(page);
            }
            Key::PageUp => {
                self.cursor = self.cursor.saturating_sub(page);
                self.adjust_scroll(page);
            }
            _ => {}
        }
        ProfileTuiAction::Continue
    }

    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, cyan, green, yellow, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "")
        };

        let w = width.max(68);
        let visible_rows = height.saturating_sub(7).max(1);
        let rows = self.visible_rows_sorted();
        let denom_ns = self.snapshot.total_self_ns.max(1);
        let max_metric = rows
            .iter()
            .map(|r| match self.sort {
                ProfileSortMode::SelfTime => r.self_ns,
                ProfileSortMode::TotalTime => r.total_ns,
                ProfileSortMode::Calls => r.calls,
            })
            .max()
            .unwrap_or(1)
            .max(1);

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
            "{bold}jix eval --profile --tui{reset}  |  tab: {cyan}[{}]{reset} (1:Files 2:Funcs 3:Drvs)  |  sort: {cyan}{}{reset}  |  {green}{:.1}ms{reset}{search_badge}",
            self.tab.label(),
            self.sort.label(),
            self.snapshot.total_self_ns as f64 / 1e6,
        );
        let _ = writeln!(
            out,
            "{dim}Calls: {}  |  Files: {}  |  Functions: {}  |  Derivations: {}  ({} shown){reset}",
            self.snapshot.total_calls,
            self.snapshot.files.len(),
            self.snapshot.functions.len(),
            self.snapshot.derivations.len(),
            rows.len(),
        );
        let _ = writeln!(
            out,
            "{bold}  {:^14}  {:>5}  {:>9}  {:>9}  {:>8}  LOCATION{reset}",
            "HOT BAR", "PCT", "SELF ms", "TOTAL ms", "CALLS"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));

        let loc_col = w.saturating_sub(58).max(18);
        if rows.is_empty() {
            let _ = writeln!(out, "  (no matching profile entries)");
        } else {
            let start = self.scroll.min(rows.len().saturating_sub(1));
            let end = (start + visible_rows).min(rows.len());
            for (pos, r) in rows[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let is_sel = row_idx == self.cursor;
                let ptr = if is_sel { ">" } else { " " };
                let metric = match self.sort {
                    ProfileSortMode::SelfTime => r.self_ns,
                    ProfileSortMode::TotalTime => r.total_ns,
                    ProfileSortMode::Calls => r.calls,
                };
                let bar = render_bar(metric, max_metric, 14);
                let pct = (r.self_ns as f64 / denom_ns as f64) * 100.0;
                let lbl = truncate_chars(&r.label, loc_col);
                if is_sel {
                    let _ = writeln!(
                        out,
                        "{rev}{ptr} {bar}  {:>4.1}%  {:>9.2}  {:>9.2}  {:>8}  {lbl}{reset}",
                        pct,
                        r.self_ns as f64 / 1e6,
                        r.total_ns as f64 / 1e6,
                        r.calls,
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{ptr} {bar}  {:>4.1}%  {cyan}{:>9.2}{reset}  {:>9.2}  {dim}{:>8}{reset}  {lbl}",
                        pct,
                        r.self_ns as f64 / 1e6,
                        r.total_ns as f64 / 1e6,
                        r.calls,
                    );
                }
            }
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        if let Some(ref msg) = self.status_message {
            let _ = writeln!(out, "{yellow}{msg}{reset}");
        } else if let Some(sel) = self.selected_row() {
            let src = sel
                .file_path
                .as_deref()
                .map(|p| format!("{p}:{}", sel.line))
                .unwrap_or_else(|| sel.label.clone());
            let _ = writeln!(
                out,
                "{dim}Selected: {}{reset}",
                truncate_chars(&src, w.saturating_sub(12).max(20))
            );
        } else {
            let _ = writeln!(out);
        }
        let _ = write!(
            out,
            "{dim}Keys: j/k move  1/2/3 or f switch tab  s sort (self/total/calls)  / search  e open in $EDITOR  q quit{reset}"
        );
        out
    }
}

pub fn run_profile_tui(snapshot: ProfileSnapshot) -> Result<Option<ProfileTuiAction>, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Ok(None);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = ProfileTuiState::new(snapshot);
        loop {
            let (w, h) = detect_term_size();
            let visible_rows = h.saturating_sub(7).max(1);
            state.adjust_scroll(visible_rows);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let (key, ch) = tty
                .read_event()
                .map_err(|e| format!("terminal read error: {e}"))?;
            match state.handle_event(key, ch, visible_rows) {
                ProfileTuiAction::Continue => {}
                action => return Ok(Some(action)),
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = snapshot;
        Ok(None)
    }
}

// ============================================================================
// 4. Interactive Package Browser (`jix search --tui [query]`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchTuiAction {
    Continue,
    Quit,
    RunPackage(String),
    ShellPackage(String),
    PrintPackage(SearchHit),
}

pub struct SearchTuiState {
    pub flake_ref: String,
    pub index_content: String,
    pub total_indexed: usize,
    pub query: String,
    pub search_editing: bool,
    pub hits: Vec<SearchHit>,
    pub cursor: usize,
    pub scroll: usize,
    pub limit: usize,
}

impl SearchTuiState {
    pub fn new(flake_ref: String, index_content: String, initial_query: String) -> Self {
        let mut st = Self {
            flake_ref,
            index_content,
            total_indexed: 0,
            query: initial_query.clone(),
            search_editing: initial_query.is_empty(),
            hits: Vec::new(),
            cursor: 0,
            scroll: 0,
            limit: 80,
        };
        st.refresh_hits();
        st
    }

    pub fn refresh_hits(&mut self) {
        let effective_q = self.query.trim();
        let (mut hits, total) = if effective_q.is_empty() {
            // Show first `limit` entries cleanly when query is empty
            let mut out = Vec::with_capacity(self.limit);
            let mut count = 0usize;
            for line in self.index_content.lines().skip(1) {
                if line.is_empty() {
                    continue;
                }
                count += 1;
                if out.len() < self.limit {
                    let mut parts = line.splitn(4, '\t');
                    let attr = parts.next().unwrap_or("").to_owned();
                    let pname = parts.next().unwrap_or("").to_owned();
                    let version = parts.next().unwrap_or("").to_owned();
                    let description = parts.next().unwrap_or("").to_owned();
                    out.push(SearchHit {
                        attr,
                        pname,
                        version,
                        description,
                        score: 0,
                        in_store: false,
                        store_path: None,
                    });
                }
            }
            (out, count)
        } else {
            search_index_content(&self.index_content, effective_q, self.limit)
        };
        annotate_local_store_hits(&mut hits, Path::new("/nix/store"));
        self.hits = hits;
        self.total_indexed = total;
        self.cursor = 0;
        self.scroll = 0;
    }

    pub fn selected_hit(&self) -> Option<&SearchHit> {
        self.hits.get(self.cursor)
    }

    pub fn adjust_scroll(&mut self, visible_rows: usize) {
        let rows = visible_rows.max(1);
        if self.hits.is_empty() {
            self.cursor = 0;
            self.scroll = 0;
            return;
        }
        if self.cursor >= self.hits.len() {
            self.cursor = self.hits.len() - 1;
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
    ) -> SearchTuiAction {
        let page = visible_rows.max(1);
        if self.search_editing {
            match key {
                Key::Enter => {
                    self.search_editing = false;
                    self.adjust_scroll(page);
                }
                Key::Quit => {
                    if self.query.is_empty() {
                        return SearchTuiAction::Quit;
                    }
                    self.search_editing = false;
                }
                Key::Back => {
                    self.query.pop();
                    self.refresh_hits();
                }
                Key::Down => {
                    self.search_editing = false;
                    if !self.hits.is_empty() && self.cursor + 1 < self.hits.len() {
                        self.cursor += 1;
                    }
                    self.adjust_scroll(page);
                }
                Key::Up => {
                    self.search_editing = false;
                    if self.cursor > 0 {
                        self.cursor -= 1;
                    }
                    self.adjust_scroll(page);
                }
                _ => {
                    if let Some(c) = ch
                        && !c.is_control()
                    {
                        self.query.push(c);
                        self.refresh_hits();
                    }
                }
            }
            return SearchTuiAction::Continue;
        }

        match key {
            Key::Quit => return SearchTuiAction::Quit,
            Key::Search => self.search_editing = true,
            Key::Down => {
                if !self.hits.is_empty() && self.cursor + 1 < self.hits.len() {
                    self.cursor += 1;
                }
                self.adjust_scroll(page);
            }
            Key::Up => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                }
                self.adjust_scroll(page);
            }
            Key::Home => {
                self.cursor = 0;
                self.adjust_scroll(page);
            }
            Key::End => {
                if !self.hits.is_empty() {
                    self.cursor = self.hits.len() - 1;
                }
                self.adjust_scroll(page);
            }
            Key::PageDown => {
                if !self.hits.is_empty() {
                    self.cursor = (self.cursor + page).min(self.hits.len() - 1);
                }
                self.adjust_scroll(page);
            }
            Key::PageUp => {
                self.cursor = self.cursor.saturating_sub(page);
                self.adjust_scroll(page);
            }
            Key::ReverseRefs => {
                // `r` runs the selected package (`jix run <flake>#<attr>`)
                if let Some(hit) = self.selected_hit() {
                    return SearchTuiAction::RunPackage(format!("{}#{}", self.flake_ref, hit.attr));
                }
            }
            Key::ToggleSort => {
                // `s` opens a shell with the selected package (`jix shell <flake>#<attr>`)
                if let Some(hit) = self.selected_hit() {
                    return SearchTuiAction::ShellPackage(format!(
                        "{}#{}",
                        self.flake_ref, hit.attr
                    ));
                }
            }
            Key::Enter => {
                if let Some(hit) = self.selected_hit().cloned() {
                    return SearchTuiAction::PrintPackage(hit);
                }
            }
            _ => {}
        }
        SearchTuiAction::Continue
    }

    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, cyan, green, yellow, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "")
        };

        let w = width.max(64);
        let list_rows = height.saturating_sub(11).max(3);

        let query_display = if self.search_editing {
            format!("{yellow}/{}▌{reset}", self.query)
        } else if !self.query.is_empty() {
            format!("{yellow}/{}{reset}", self.query)
        } else {
            format!("{dim}(press / to search){reset}")
        };

        let mut out = String::new();
        let _ = writeln!(
            out,
            "{bold}jix search --tui{reset}  |  flake: {cyan}{}{reset}  |  {green}{}{reset}/{} pkgs  |  query: {query_display}",
            self.flake_ref,
            self.hits.len(),
            self.total_indexed,
        );
        let _ = writeln!(
            out,
            "{bold}    {:30}  {:16}  DESCRIPTION{reset}",
            "ATTRIBUTE", "VERSION"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));

        let desc_col = w.saturating_sub(54).max(16);
        if self.hits.is_empty() {
            let _ = writeln!(out, "  (no matching packages)");
            for _ in 1..list_rows {
                let _ = writeln!(out);
            }
        } else {
            let start = self.scroll.min(self.hits.len().saturating_sub(1));
            let end = (start + list_rows).min(self.hits.len());
            for (pos, hit) in self.hits[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let is_sel = row_idx == self.cursor;
                let ptr = if is_sel { ">" } else { " " };
                let badge = if hit.in_store { "●" } else { " " };
                let attr_s = truncate_chars(&hit.attr, 30);
                let ver_s = truncate_chars(&hit.version, 16);
                let desc_s = truncate_chars(&hit.description, desc_col);
                if is_sel {
                    let _ = writeln!(
                        out,
                        "{rev}{ptr} {badge} {attr_s:30}  {ver_s:16}  {desc_s}{reset}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{ptr} {green}{badge}{reset} {cyan}{attr_s:30}{reset}  {dim}{ver_s:16}{reset}  {desc_s}"
                    );
                }
            }
            for _ in (end - start)..list_rows {
                let _ = writeln!(out);
            }
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        if let Some(sel) = self.selected_hit() {
            let max_v = w.saturating_sub(14).max(20);
            let _ = writeln!(
                out,
                "{bold}Package:{reset}  {cyan}{}#{}{reset}  ({} {})",
                self.flake_ref, sel.attr, sel.pname, sel.version
            );
            let _ = writeln!(
                out,
                "{dim}Desc:{reset}     {}",
                truncate_chars(
                    if sel.description.is_empty() {
                        "—"
                    } else {
                        &sel.description
                    },
                    max_v
                )
            );
            let store_line = sel
                .store_path
                .as_deref()
                .map(|p| format!("local: {p}"))
                .unwrap_or_else(|| "not yet in local /nix/store".to_owned());
            let _ = writeln!(
                out,
                "{dim}Store:{reset}    {}",
                truncate_chars(&store_line, max_v)
            );
        } else {
            for _ in 0..3 {
                let _ = writeln!(out);
            }
        }
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        let _ = write!(
            out,
            "{dim}Keys: / search  j/k move  r run package  s enter jix shell  Enter print  q/Esc quit{reset}"
        );
        out
    }
}

pub fn run_search_tui(
    flake_ref: String,
    index_content: String,
    initial_query: String,
) -> Result<Option<SearchTuiAction>, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Ok(None);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = SearchTuiState::new(flake_ref, index_content, initial_query);
        loop {
            let (w, h) = detect_term_size();
            let list_rows = h.saturating_sub(11).max(3);
            state.adjust_scroll(list_rows);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let (key, ch) = tty
                .read_event()
                .map_err(|e| format!("terminal read error: {e}"))?;
            match state.handle_event(key, ch, list_rows) {
                SearchTuiAction::Continue => {}
                action => return Ok(Some(action)),
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = (flake_ref, index_content, initial_query);
        Ok(None)
    }
}

// ============================================================================
// 5. Interactive Build Log Browser & Post-Mortem Viewer (`jix log --tui`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct RecentLogEntry {
    pub name: String,
    pub path: PathBuf,
    pub modified_secs: u64,
    pub modified_utc: String,
    pub size_bytes: u64,
}

/// Scan `/nix/var/log/nix/drvs/<2chars>/<rest>` for recent build logs, newest first.
pub fn scan_recent_build_logs(log_dir: &Path, limit: usize) -> Vec<RecentLogEntry> {
    let mut entries = Vec::new();
    let Ok(buckets) = std::fs::read_dir(log_dir) else {
        return entries;
    };
    for bucket in buckets.flatten() {
        let bpath = bucket.path();
        if !bpath.is_dir() {
            continue;
        }
        let Ok(files) = std::fs::read_dir(&bpath) else {
            continue;
        };
        for f in files.flatten() {
            let path = f.path();
            if !path.is_file() {
                continue;
            }
            let Ok(meta) = f.metadata() else {
                continue;
            };
            let modified_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown");
            let clean_name = fname
                .trim_end_matches(".bz2")
                .trim_end_matches(".gz")
                .trim_end_matches(".drv");
            let short = clean_name
                .split_once('-')
                .map(|(_, rest)| rest)
                .unwrap_or(clean_name);
            entries.push(RecentLogEntry {
                name: short.to_owned(),
                path,
                modified_secs,
                modified_utc: format_utc_timestamp(modified_secs),
                size_bytes: meta.len(),
            });
        }
    }
    entries.sort_by_key(|a| std::cmp::Reverse(a.modified_secs));
    entries.truncate(limit);
    entries
}

#[derive(Clone, Debug)]
pub struct ParsedLogLine {
    pub line_no: usize,
    pub phase: String,
    pub text: String,
    pub is_error: bool,
    pub is_phase_banner: bool,
}

#[derive(Clone, Debug)]
pub struct LogViewerDoc {
    pub title: String,
    pub lines: Vec<ParsedLogLine>,
    pub phases: Vec<String>,
    pub error_count: usize,
}

impl LogViewerDoc {
    pub fn parse(title: String, raw: &str) -> Self {
        let mut lines = Vec::new();
        let mut phase_order = Vec::new();
        let mut phase_seen = BTreeSet::new();
        let mut cur_phase = "setup".to_owned();
        let mut error_count = 0usize;

        for (idx, raw_line) in raw.lines().enumerate() {
            let trimmed = raw_line.trim();
            if let Some(p) = detect_phase_name(trimmed) {
                cur_phase = p.clone();
                if phase_seen.insert(p.clone()) {
                    phase_order.push(p);
                }
                if trimmed.starts_with("@nix ") {
                    continue;
                }
                lines.push(ParsedLogLine {
                    line_no: idx + 1,
                    phase: cur_phase.clone(),
                    text: raw_line.to_owned(),
                    is_error: false,
                    is_phase_banner: true,
                });
                continue;
            }
            if trimmed.starts_with("@nix ") {
                continue;
            }
            let err = is_error_line(raw_line);
            if err {
                error_count += 1;
            }
            lines.push(ParsedLogLine {
                line_no: idx + 1,
                phase: cur_phase.clone(),
                text: raw_line.to_owned(),
                is_error: err,
                is_phase_banner: false,
            });
        }

        Self {
            title,
            lines,
            phases: phase_order,
            error_count,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LogPhaseFilter {
    All,
    ErrorsOnly,
    Phase(String),
}

impl LogPhaseFilter {
    pub fn label(&self) -> String {
        match self {
            Self::All => "all".to_owned(),
            Self::ErrorsOnly => "errors-only".to_owned(),
            Self::Phase(p) => p.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct LogTuiState {
    pub recent: Vec<RecentLogEntry>,
    pub list_cursor: usize,
    pub list_scroll: usize,
    pub active_doc: Option<LogViewerDoc>,
    pub filter: LogPhaseFilter,
    pub search_query: String,
    pub search_editing: bool,
    pub doc_scroll: usize,
    pub status_message: Option<String>,
}

impl LogTuiState {
    pub fn browser(recent: Vec<RecentLogEntry>) -> Self {
        Self {
            recent,
            list_cursor: 0,
            list_scroll: 0,
            active_doc: None,
            filter: LogPhaseFilter::All,
            search_query: String::new(),
            search_editing: false,
            doc_scroll: 0,
            status_message: None,
        }
    }

    pub fn single_doc(doc: LogViewerDoc) -> Self {
        let mut st = Self::browser(Vec::new());
        st.open_doc(doc);
        st
    }

    pub fn open_doc(&mut self, doc: LogViewerDoc) {
        // Auto-scroll to the first error line (or tail) for instant post-mortem focus!
        let first_err = doc.lines.iter().position(|l| l.is_error);
        let init_scroll = first_err
            .map(|i| i.saturating_sub(4))
            .unwrap_or_else(|| doc.lines.len().saturating_sub(20));
        self.active_doc = Some(doc);
        self.filter = LogPhaseFilter::All;
        self.search_query.clear();
        self.search_editing = false;
        self.doc_scroll = init_scroll;
    }

    pub fn filtered_doc_lines(&self) -> Vec<&ParsedLogLine> {
        let Some(ref doc) = self.active_doc else {
            return Vec::new();
        };
        let q = self.search_query.trim().to_ascii_lowercase();
        doc.lines
            .iter()
            .filter(|l| {
                let phase_ok = match &self.filter {
                    LogPhaseFilter::All => true,
                    LogPhaseFilter::ErrorsOnly => l.is_error,
                    LogPhaseFilter::Phase(p) => l.phase == *p,
                };
                phase_ok && (q.is_empty() || l.text.to_ascii_lowercase().contains(&q))
            })
            .collect()
    }

    fn cycle_filter(&mut self) {
        let Some(ref doc) = self.active_doc else {
            return;
        };
        self.filter = match &self.filter {
            LogPhaseFilter::All => LogPhaseFilter::ErrorsOnly,
            LogPhaseFilter::ErrorsOnly => doc
                .phases
                .first()
                .cloned()
                .map(LogPhaseFilter::Phase)
                .unwrap_or(LogPhaseFilter::All),
            LogPhaseFilter::Phase(cur) => {
                if let Some(pos) = doc.phases.iter().position(|p| p == cur)
                    && let Some(next_p) = doc.phases.get(pos + 1)
                {
                    LogPhaseFilter::Phase(next_p.clone())
                } else {
                    LogPhaseFilter::All
                }
            }
        };
        self.doc_scroll = 0;
    }

    pub fn handle_event(&mut self, key: Key, ch: Option<char>, visible_rows: usize) -> bool {
        self.status_message = None;
        let page = visible_rows.max(1);

        if self.search_editing {
            match key {
                Key::Enter => self.search_editing = false,
                Key::Quit => {
                    self.search_editing = false;
                    self.search_query.clear();
                    self.doc_scroll = 0;
                    self.list_cursor = 0;
                    self.list_scroll = 0;
                }
                Key::Back => {
                    self.search_query.pop();
                    self.doc_scroll = 0;
                    self.list_cursor = 0;
                    self.list_scroll = 0;
                }
                _ => {
                    if let Some(c) = ch
                        && !c.is_control()
                    {
                        self.search_query.push(c);
                        self.doc_scroll = 0;
                        self.list_cursor = 0;
                        self.list_scroll = 0;
                    }
                }
            }
            return true;
        }

        if self.active_doc.is_some() {
            let total = self.filtered_doc_lines().len();
            let max_scroll = total.saturating_sub(page);
            match key {
                Key::Quit => {
                    if !self.search_query.is_empty() {
                        self.search_query.clear();
                        self.doc_scroll = 0;
                        return true;
                    }
                    return false;
                }
                Key::Back => {
                    if !self.recent.is_empty() {
                        self.active_doc = None;
                        self.search_query.clear();
                        return true;
                    }
                    return false;
                }
                Key::Search => self.search_editing = true,
                Key::Filter => self.cycle_filter(),
                Key::Edit | Key::ConfirmNo => {
                    // `e` or `n` jumps to next error line
                    let lines = self.filtered_doc_lines();
                    let next_err = lines
                        .iter()
                        .enumerate()
                        .skip(self.doc_scroll + 1)
                        .find(|(_, l)| l.is_error)
                        .or_else(|| lines.iter().enumerate().find(|(_, l)| l.is_error));
                    if let Some((idx, _)) = next_err {
                        self.doc_scroll = idx.min(max_scroll);
                    } else {
                        self.status_message =
                            Some("No error lines detected in current view.".into());
                    }
                }
                Key::Down => self.doc_scroll = (self.doc_scroll + 1).min(max_scroll),
                Key::Up => self.doc_scroll = self.doc_scroll.saturating_sub(1),
                Key::PageDown => self.doc_scroll = (self.doc_scroll + page).min(max_scroll),
                Key::PageUp => self.doc_scroll = self.doc_scroll.saturating_sub(page),
                Key::Home => self.doc_scroll = 0,
                Key::End => self.doc_scroll = max_scroll,
                _ => {}
            }
            return true;
        }

        // Browser mode (list of recent `/nix/var/log/nix/drvs/` logs)
        let vis_recent: Vec<usize> = {
            let q = self.search_query.trim().to_ascii_lowercase();
            self.recent
                .iter()
                .enumerate()
                .filter(|(_, e)| q.is_empty() || e.name.to_ascii_lowercase().contains(&q))
                .map(|(i, _)| i)
                .collect()
        };
        let len = vis_recent.len();
        match key {
            Key::Quit => {
                if !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.list_cursor = 0;
                    self.list_scroll = 0;
                    return true;
                }
                return false;
            }
            Key::Search => self.search_editing = true,
            Key::Down => {
                if len > 0 && self.list_cursor + 1 < len {
                    self.list_cursor += 1;
                }
            }
            Key::Up => self.list_cursor = self.list_cursor.saturating_sub(1),
            Key::Home => self.list_cursor = 0,
            Key::End => {
                if len > 0 {
                    self.list_cursor = len - 1;
                }
            }
            Key::PageDown => {
                if len > 0 {
                    self.list_cursor = (self.list_cursor + page).min(len - 1);
                }
            }
            Key::PageUp => self.list_cursor = self.list_cursor.saturating_sub(page),
            Key::Enter => {
                if let Some(&idx) = vis_recent.get(self.list_cursor)
                    && let Some(entry) = self.recent.get(idx).cloned()
                {
                    match read_log_file(&entry.path) {
                        Ok(raw) => self.open_doc(LogViewerDoc::parse(entry.name, &raw)),
                        Err(e) => self.status_message = Some(format!("Failed to open log: {e}")),
                    }
                }
            }
            _ => {}
        }
        if len > 0 {
            if self.list_cursor < self.list_scroll {
                self.list_scroll = self.list_cursor;
            } else if self.list_cursor >= self.list_scroll + page {
                self.list_scroll = self.list_cursor + 1 - page;
            }
        }
        true
    }

    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, cyan, red, yellow, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[36m", "\x1b[31m", "\x1b[33m", "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "")
        };

        let w = width.max(64);
        let visible_rows = height.saturating_sub(6).max(1);
        let search_badge = if self.search_editing {
            format!("  |  search: {yellow}/{}▌{reset}", self.search_query)
        } else if !self.search_query.is_empty() {
            format!("  |  filter: {yellow}/{}{reset}", self.search_query)
        } else {
            String::new()
        };

        let mut out = String::new();
        if let Some(ref doc) = self.active_doc {
            let lines = self.filtered_doc_lines();
            let _ = writeln!(
                out,
                "{bold}jix log --tui{reset}  |  {cyan}{}{reset}  |  phase: {cyan}{}{reset}  |  errors: {red}{}{reset}  |  lines: {}/{}{search_badge}",
                truncate_chars(&doc.title, 32),
                self.filter.label(),
                doc.error_count,
                lines.len(),
                doc.lines.len(),
            );
            let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));

            let text_col = w.saturating_sub(10).max(20);
            if lines.is_empty() {
                let _ = writeln!(out, "  (no log lines match current filter)");
            } else {
                let start = self.doc_scroll.min(lines.len().saturating_sub(1));
                let end = (start + visible_rows).min(lines.len());
                for l in &lines[start..end] {
                    let body = truncate_chars(&l.text, text_col);
                    if l.is_error {
                        let _ = writeln!(out, "{red}{:>6} │ {body}{reset}", l.line_no);
                    } else if l.is_phase_banner {
                        let _ = writeln!(out, "{bold}{cyan}{:>6} │ {body}{reset}", l.line_no);
                    } else {
                        let _ = writeln!(out, "{dim}{:>6} │{reset} {body}", l.line_no);
                    }
                }
            }

            let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
            if let Some(ref msg) = self.status_message {
                let _ = writeln!(out, "{yellow}{msg}{reset}");
            } else {
                let _ = writeln!(
                    out,
                    "{dim}Phases: {}{reset}",
                    truncate_chars(
                        &if doc.phases.is_empty() {
                            "none".to_owned()
                        } else {
                            doc.phases.join(", ")
                        },
                        w.saturating_sub(10)
                    )
                );
            }
            let back_hint = if self.recent.is_empty() {
                ""
            } else {
                "  Backspace list"
            };
            let _ = write!(
                out,
                "{dim}Keys: j/k/PgUp/PgDn scroll  f filter phase/errors  e next error  / search{back_hint}  q quit{reset}"
            );
            return out;
        }

        // Browser list view
        let q = self.search_query.trim().to_ascii_lowercase();
        let vis: Vec<&RecentLogEntry> = self
            .recent
            .iter()
            .filter(|e| q.is_empty() || e.name.to_ascii_lowercase().contains(&q))
            .collect();
        let _ = writeln!(
            out,
            "{bold}jix log --tui{reset}  |  {DEFAULT_LOG_DIR}  |  {}/{} recent build logs{search_badge}",
            vis.len(),
            self.recent.len(),
        );
        let _ = writeln!(
            out,
            "{bold}  {:19}  {:>9}  DERIVATION{reset}",
            "MODIFIED (UTC)", "LOG SIZE"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));

        let name_col = w.saturating_sub(36).max(20);
        if vis.is_empty() {
            let _ = writeln!(out, "  (no build logs found in {DEFAULT_LOG_DIR})");
        } else {
            let start = self.list_scroll.min(vis.len().saturating_sub(1));
            let end = (start + visible_rows).min(vis.len());
            for (pos, entry) in vis[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let is_sel = row_idx == self.list_cursor;
                let ptr = if is_sel { ">" } else { " " };
                let sz = crate::closure_diff::format_bytes_human(entry.size_bytes);
                let nm = truncate_chars(&entry.name, name_col);
                if is_sel {
                    let _ = writeln!(
                        out,
                        "{rev}{ptr} {:19}  {:>9}  {nm}{reset}",
                        entry.modified_utc, sz
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{ptr} {dim}{:19}{reset}  {:>9}  {cyan}{nm}{reset}",
                        entry.modified_utc, sz
                    );
                }
            }
        }
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        if let Some(ref msg) = self.status_message {
            let _ = writeln!(out, "{yellow}{msg}{reset}");
        } else {
            let _ = writeln!(out);
        }
        let _ = write!(
            out,
            "{dim}Keys: j/k move  Enter open build log  / search  q/Esc quit{reset}"
        );
        out
    }
}

pub fn run_log_tui(initial_doc: Option<LogViewerDoc>) -> Result<bool, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Ok(false);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = match initial_doc {
            Some(doc) => LogTuiState::single_doc(doc),
            None => LogTuiState::browser(scan_recent_build_logs(Path::new(DEFAULT_LOG_DIR), 150)),
        };
        loop {
            let (w, h) = detect_term_size();
            let visible_rows = h.saturating_sub(6).max(1);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let (key, ch) = tty
                .read_event()
                .map_err(|e| format!("terminal read error: {e}"))?;
            if !state.handle_event(key, ch, visible_rows) {
                return Ok(true);
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = initial_doc;
        Ok(false)
    }
}

/// Launch `$EDITOR` (or `$VISUAL` / `vi`) at `file:line`.
pub fn launch_editor_at(file: &str, line: usize) -> Result<(), String> {
    let editor = std::env::var("VISUAL")
        .or_else(|_| std::env::var("EDITOR"))
        .unwrap_or_else(|_| "vi".to_owned());
    let mut cmd = std::process::Command::new(&editor);
    if editor.contains("code") || editor.contains("zed") || editor.contains("cursor") {
        cmd.args(["-g", &format!("{file}:{line}")]);
    } else {
        cmd.args([&format!("+{line}"), file]);
    }
    let st = cmd
        .status()
        .map_err(|e| format!("failed launching editor '{editor}': {e}"))?;
    if st.success() {
        Ok(())
    } else {
        Err(format!(
            "editor '{editor}' exited with status {}",
            st.code().unwrap_or(1)
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generations_tui_mark_delete_and_rollback_confirm() {
        let entries = vec![
            GenerationEntry {
                number: 142,
                is_current: true,
                timestamp_secs: Some(1_700_000_000),
                timestamp_utc: "2023-11-14 22:13:20".into(),
                label: "NixOS 25.05".into(),
                store_path: "/nix/store/aaa-nixos-142".into(),
                link_path: PathBuf::from("/nix/var/nix/profiles/system-142-link"),
            },
            GenerationEntry {
                number: 141,
                is_current: false,
                timestamp_secs: Some(1_699_900_000),
                timestamp_utc: "2023-11-13 18:26:40".into(),
                label: "NixOS 25.05".into(),
                store_path: "/nix/store/bbb-nixos-141".into(),
                link_path: PathBuf::from("/nix/var/nix/profiles/system-141-link"),
            },
        ];
        let mut st = GenerationsTuiState::new("system".into(), entries, true);
        // Marking current gen is blocked
        st.handle_event(Key::Space, Some(' '), 10);
        assert!(st.marked.is_empty());
        // Move to gen 141, mark, then delete -> confirm -> DeleteMarked([141])
        st.handle_event(Key::Down, Some('j'), 10);
        st.handle_event(Key::Space, Some(' '), 10);
        assert!(st.marked.contains(&141));
        assert_eq!(
            st.handle_event(Key::Delete, Some('d'), 10),
            GenerationsTuiAction::Continue
        );
        assert_eq!(
            st.handle_event(Key::ConfirmYes, Some('y'), 10),
            GenerationsTuiAction::DeleteMarked(vec![141])
        );
        // Rollback flow
        assert_eq!(
            st.handle_event(Key::ReverseRefs, Some('r'), 10),
            GenerationsTuiAction::Continue
        );
        assert_eq!(
            st.handle_event(Key::Enter, None, 10),
            GenerationsTuiAction::Rollback(141)
        );
    }

    #[test]
    fn diff_closures_tui_filters_sorts_and_renders_why() {
        let rep = ClosureDiffReport {
            from_label: "old".into(),
            to_label: "new".into(),
            added: vec![PackageChange {
                kind: ChangeKind::Added,
                pname: "llvm".into(),
                old_versions: vec![],
                new_versions: vec!["19.1".into()],
                size_delta_bytes: 200_000_000,
            }],
            removed: vec![PackageChange {
                kind: ChangeKind::Removed,
                pname: "gcc".into(),
                old_versions: vec!["13.2".into()],
                new_versions: vec![],
                size_delta_bytes: -50_000_000,
            }],
            changed: vec![PackageChange {
                kind: ChangeKind::Upgraded,
                pname: "openssl".into(),
                old_versions: vec!["3.2".into()],
                new_versions: vec!["3.3".into()],
                size_delta_bytes: 1_000_000,
            }],
            old_path_count: 10,
            new_path_count: 11,
            old_package_count: 10,
            new_package_count: 11,
            rebuilt_same_version: 0,
            old_total_bytes: 100_000_000,
            new_total_bytes: 251_000_000,
            size_delta_bytes: 151_000_000,
        };
        let mut st = DiffClosuresTuiState::new(rep);
        // Sorted by abs size delta -> llvm first
        assert_eq!(st.selected_item().unwrap().pname, "llvm");
        // Filter to Added -> only llvm
        st.handle_event(Key::Filter, Some('f'), 10);
        assert_eq!(st.visible_indices().len(), 1);
        // Toggle why-depends display
        st.why_cache
            .insert("llvm".into(), "system → rustc → llvm".into());
        st.handle_event(Key::Why, Some('w'), 10);
        let snap = st.render(100, 20, false);
        assert!(snap.contains("system → rustc → llvm"), "{snap}");
    }

    #[test]
    fn profile_tui_switches_tabs_sorts_and_edits() {
        let snap = ProfileSnapshot {
            total_calls: 5000,
            total_self_ns: 200_000_000,
            files: vec![ProfileRow {
                label: "lib/modules.nix".into(),
                self_ns: 150_000_000,
                total_ns: 200_000_000,
                calls: 4000,
                file_path: Some("/tmp/modules.nix".into()),
                line: 1,
            }],
            functions: vec![ProfileRow {
                label: "lib/modules.nix:463 (<anon>)".into(),
                self_ns: 120_000_000,
                total_ns: 180_000_000,
                calls: 1000,
                file_path: Some("/tmp/modules.nix".into()),
                line: 463,
            }],
            derivations: vec![],
        };
        let mut st = ProfileTuiState::new(snap);
        assert_eq!(st.tab, ProfileTab::Files);
        st.handle_event(Key::Unknown, Some('2'), 10);
        assert_eq!(st.tab, ProfileTab::Functions);
        assert_eq!(
            st.handle_event(Key::Edit, Some('e'), 10),
            ProfileTuiAction::EditLocation {
                file: "/tmp/modules.nix".into(),
                line: 463
            }
        );
        let rendered = st.render(100, 18, false);
        assert!(rendered.contains("jix eval --profile --tui"), "{rendered}");
        assert!(rendered.contains("lib/modules.nix:463"), "{rendered}");
    }

    #[test]
    fn search_tui_live_query_and_actions() {
        let idx = "# jix-search-index v1 | test\nripgrep\tripgrep\t14.1.0\tFast regex search tool\nfd\tfd\t10.0.0\tSimple fast find alternative\n";
        let mut st = SearchTuiState::new("nixpkgs".into(), idx.into(), "ripgrep".into());
        assert_eq!(st.hits.len(), 1);
        assert_eq!(st.hits[0].attr, "ripgrep");
        assert_eq!(
            st.handle_event(Key::ReverseRefs, Some('r'), 10),
            SearchTuiAction::RunPackage("nixpkgs#ripgrep".into())
        );
        assert_eq!(
            st.handle_event(Key::ToggleSort, Some('s'), 10),
            SearchTuiAction::ShellPackage("nixpkgs#ripgrep".into())
        );
        let rendered = st.render(100, 18, false);
        assert!(rendered.contains("Fast regex search tool"), "{rendered}");
    }

    #[test]
    fn log_tui_parses_phases_filters_errors_and_jumps() {
        let raw = "Running phase: unpackPhase\nunpacking...\nRunning phase: buildPhase\ncompiling foo.c\nerror: undefined reference to `bar`\n";
        let doc = LogViewerDoc::parse("foo-1.0".into(), raw);
        assert_eq!(doc.phases, vec!["unpackPhase", "buildPhase"]);
        assert_eq!(doc.error_count, 1);

        let mut st = LogTuiState::single_doc(doc);
        // Filter cycles All -> ErrorsOnly
        st.handle_event(Key::Filter, Some('f'), 10);
        assert_eq!(st.filter, LogPhaseFilter::ErrorsOnly);
        assert_eq!(st.filtered_doc_lines().len(), 1);
        let rendered = st.render(100, 18, false);
        assert!(rendered.contains("undefined reference"), "{rendered}");
    }
}
