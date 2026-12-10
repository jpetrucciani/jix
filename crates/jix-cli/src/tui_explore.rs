//! Interactive `ncdu`-style raw-terminal ANSI TUI for `jix gc --tui` and `jix size --tui` / `jix bloat --tui`.
//!
//! - Zero new external dependencies (`nix::sys::termios` on Unix, `#![forbid(unsafe_code)]`).
//! - Graceful non-TTY fallback printing the standard report table.
//! - Pure deterministic state machines (`GcTuiState`, `BloatTuiState`) and pure renderers so
//!   navigation, marking, sorting, pruning confirmation, and reference drill-down are fully unit-tested.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::{self, IsTerminal};
use std::path::Path;

use crate::closure_diff::format_bytes_human;
use crate::gc_cmd::{
    GcReport, GcRootAnalysis, RootHealth, RootOrigin, compute_combined_reclaimable_bytes,
    format_gc_report,
};

/// Normalized keyboard input events for the interactive TUI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    Enter,
    Back,
    Space,
    ToggleSort,
    Delete,
    Unlink,
    Filter,
    Search,
    GroupByProject,
    Why,
    ReverseRefs,
    Edit,
    ConfirmYes,
    ConfirmNo,
    Home,
    End,
    PageUp,
    PageDown,
    Quit,
    Unknown,
}

/// Parse raw terminal input bytes into a normalized `Key`.
pub fn parse_key_bytes(bytes: &[u8]) -> Key {
    match bytes {
        [b'j'] | [b'\x1b', b'[', b'B'] | [b'\x1b', b'O', b'B'] => Key::Down,
        [b'k'] | [b'\x1b', b'[', b'A'] | [b'\x1b', b'O', b'A'] => Key::Up,
        [b'\r'] | [b'\n'] | [b'l'] | [b'\x1b', b'[', b'C'] | [b'\x1b', b'O', b'C'] => Key::Enter,
        [0x7f] | [0x08] | [b'h'] | [b'\x1b', b'[', b'D'] | [b'\x1b', b'O', b'D'] => Key::Back,
        [b' '] => Key::Space,
        [b's'] | [b'S'] => Key::ToggleSort,
        [b'd'] | [b'D'] => Key::Delete,
        [b'u'] | [b'U'] => Key::Unlink,
        [b'f'] | [b'F'] => Key::Filter,
        [b'/'] => Key::Search,
        [b'p'] | [b'P'] => Key::GroupByProject,
        [b'w'] | [b'W'] => Key::Why,
        [b'r'] | [b'R'] => Key::ReverseRefs,
        [b'e'] | [b'E'] => Key::Edit,
        [b'y'] | [b'Y'] => Key::ConfirmYes,
        [b'n'] | [b'N'] => Key::ConfirmNo,
        [b'g'] | [b'\x1b', b'[', b'H'] | [b'\x1b', b'[', b'1', b'~'] => Key::Home,
        [b'G'] | [b'\x1b', b'[', b'F'] | [b'\x1b', b'[', b'4', b'~'] => Key::End,
        [b'\x1b', b'[', b'5', b'~'] => Key::PageUp,
        [b'\x1b', b'[', b'6', b'~'] => Key::PageDown,
        [b'q'] | [b'Q'] | [0x1b] | [0x03] => Key::Quit,
        _ => Key::Unknown,
    }
}

/// Detect terminal `(width, height)` safely without `unsafe` ioctls.
pub fn detect_term_size() -> (usize, usize) {
    if let (Ok(c), Ok(l)) = (std::env::var("COLUMNS"), std::env::var("LINES"))
        && let (Ok(w), Ok(h)) = (c.trim().parse::<usize>(), l.trim().parse::<usize>())
        && w >= 40
        && h >= 10
    {
        return (w, h);
    }
    #[cfg(unix)]
    {
        if let Ok(tty) = std::fs::File::open("/dev/tty")
            && let Ok(out) = std::process::Command::new("stty")
                .arg("size")
                .stdin(tty)
                .stderr(std::process::Stdio::null())
                .output()
            && out.status.success()
        {
            let s = String::from_utf8_lossy(&out.stdout);
            let mut parts = s.split_whitespace();
            if let (Some(rows_s), Some(cols_s)) = (parts.next(), parts.next())
                && let (Ok(rows), Ok(cols)) = (rows_s.parse::<usize>(), cols_s.parse::<usize>())
                && cols >= 40
                && rows >= 10
            {
                return (cols, rows);
            }
        }
    }
    (100, 28)
}

#[cfg(unix)]
pub(crate) mod raw_tty {
    use std::io::{self, Read, Write};
    use std::os::fd::AsFd;

    use nix::sys::termios::{
        SetArg, SpecialCharacterIndices, Termios, cfmakeraw, tcgetattr, tcsetattr,
    };

    use super::{Key, parse_key_bytes};

    /// RAII guard that switches stdin into raw mode + enters alternate screen buffer,
    /// restoring original termios and cursor visibility unconditionally on drop.
    pub struct RawTerminal {
        orig: Termios,
        raw: Termios,
    }

    impl RawTerminal {
        pub fn enter() -> Result<Self, String> {
            let stdin = io::stdin();
            let orig = tcgetattr(stdin.as_fd())
                .map_err(|e| format!("failed to read terminal attributes: {e}"))?;
            let mut raw = orig.clone();
            cfmakeraw(&mut raw);
            raw.control_chars[SpecialCharacterIndices::VMIN as usize] = 1;
            raw.control_chars[SpecialCharacterIndices::VTIME as usize] = 0;
            tcsetattr(stdin.as_fd(), SetArg::TCSANOW, &raw)
                .map_err(|e| format!("failed to enter raw terminal mode: {e}"))?;

            let mut stdout = io::stdout();
            let _ = stdout.write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
            let _ = stdout.flush();

            Ok(Self { orig, raw })
        }

        pub fn draw(&self, frame: &str) -> io::Result<()> {
            let mut buf = String::with_capacity(frame.len() + 256);
            buf.push_str("\x1b[?2026h\x1b[H");
            let mut first = true;
            for line in frame.split('\n') {
                if !first {
                    buf.push_str("\r\n");
                }
                first = false;
                buf.push_str("\x1b[2K");
                buf.push_str(line);
            }
            buf.push_str("\x1b[J\x1b[?2026l");
            let mut stdout = io::stdout().lock();
            stdout.write_all(buf.as_bytes())?;
            stdout.flush()
        }

        /// Read a normalized `Key` plus optional printable ASCII character (used for live `/` search).
        pub fn read_event(&self) -> io::Result<(Key, Option<char>)> {
            let stdin = io::stdin();
            let mut handle = stdin.lock();
            let mut buf = [0u8; 8];
            let n = handle.read(&mut buf[..1])?;
            if n == 0 {
                return Ok((Key::Quit, None));
            }
            if buf[0] == 0x1b {
                // Switch briefly to timed non-blocking read (100 ms) to capture multi-byte ANSI
                // escape sequences (`\x1b[A`, `\x1b[5~`) while still recognizing standalone `Esc`.
                let mut timed = self.raw.clone();
                timed.control_chars[SpecialCharacterIndices::VMIN as usize] = 0;
                timed.control_chars[SpecialCharacterIndices::VTIME as usize] = 1;
                let _ = tcsetattr(stdin.as_fd(), SetArg::TCSANOW, &timed);
                let extra = handle.read(&mut buf[1..6]).unwrap_or(0);
                let _ = tcsetattr(stdin.as_fd(), SetArg::TCSANOW, &self.raw);
                return Ok((parse_key_bytes(&buf[..1 + extra]), None));
            }
            let b = buf[0];
            let raw_char = if (0x20..=0x7e).contains(&b) {
                Some(b as char)
            } else {
                None
            };
            Ok((parse_key_bytes(&buf[..1]), raw_char))
        }
    }

    impl Drop for RawTerminal {
        fn drop(&mut self) {
            let stdin = io::stdin();
            let _ = tcsetattr(stdin.as_fd(), SetArg::TCSANOW, &self.orig);
            let mut stdout = io::stdout();
            let _ = stdout.write_all(b"\x1b[0m\x1b[?25h\x1b[?1049l");
            let _ = stdout.flush();
        }
    }
}

pub(crate) fn render_bar(value: u64, max_value: u64, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let filled = if max_value == 0 {
        0
    } else {
        (((value as f64 / max_value as f64) * width as f64).round() as usize).min(width)
    };
    let mut s = String::with_capacity(width * 3);
    for _ in 0..filled {
        s.push('█');
    }
    for _ in 0..(width - filled) {
        s.push('░');
    }
    s
}

pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        s.to_owned()
    } else if max_chars == 1 {
        "…".to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    }
}

fn health_status_label(health: &RootHealth) -> &'static str {
    match health {
        RootHealth::Active => "alive",
        RootHealth::Stale { .. } => "stale",
        RootHealth::Broken { .. } => "broken",
    }
}

// ============================================================================
// GC Roots Interactive TUI (`jix gc --tui`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcSortMode {
    UniqueBytes,
    TotalBytes,
}

impl GcSortMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::UniqueBytes => "unique",
            Self::TotalBytes => "total",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::UniqueBytes => Self::TotalBytes,
            Self::TotalBytes => Self::UniqueBytes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcFilterMode {
    All,
    Projects,
    StaleOrBroken,
}

impl GcFilterMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Projects => "projects",
            Self::StaleOrBroken => "stale/broken",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::All => Self::Projects,
            Self::Projects => Self::StaleOrBroken,
            Self::StaleOrBroken => Self::All,
        }
    }

    fn matches(self, root: &GcRootAnalysis) -> bool {
        match self {
            Self::All => true,
            Self::Projects => matches!(
                root.origin,
                RootOrigin::AutoGcRoot | RootOrigin::DirenvJixRoot
            ),
            Self::StaleOrBroken => !matches!(root.health, RootHealth::Active),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcConfirmMode {
    PruneAndGc,
    UnlinkOnly,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GcTuiAction {
    Continue,
    Quit,
    /// User confirmed removing the given root indices (indices into `GcReport.roots`).
    /// When `run_gc` is `false`, only the root symlinks are unlinked without invoking store GC.
    Prune {
        indices: Vec<usize>,
        run_gc: bool,
    },
}

/// A visible row in `jix gc --tui` (either a single root or a grouped project directory).
#[derive(Clone, Debug)]
pub struct GcDisplayRow {
    pub key: String,
    pub label: String,
    pub root_indices: Vec<usize>,
    pub unique_bytes: u64,
    pub total_bytes: u64,
    pub age_days: Option<u64>,
    pub health: RootHealth,
    pub closure_path_count: usize,
    pub unique_path_count: usize,
}

/// Derive a human-readable project directory group key for a GC root.
pub fn project_group_key(root: &GcRootAnalysis) -> String {
    match &root.origin {
        RootOrigin::ProfileGeneration { profile, .. } => format!("profile:{profile}"),
        RootOrigin::AutoGcRoot | RootOrigin::DirenvJixRoot => {
            if let Some(pos) = root.display_path.find("/.direnv/") {
                let prefix = &root.display_path[..pos];
                if prefix.is_empty() {
                    "/".to_owned()
                } else {
                    format!("{prefix}/")
                }
            } else if let Some(parent) = Path::new(&root.display_path).parent() {
                let s = parent.to_string_lossy();
                if s.is_empty() || s == "/" {
                    "/".to_owned()
                } else {
                    format!("{s}/")
                }
            } else {
                root.display_path.clone()
            }
        }
    }
}

fn health_severity(h: &RootHealth) -> u8 {
    match h {
        RootHealth::Active => 0,
        RootHealth::Stale { .. } => 1,
        RootHealth::Broken { .. } => 2,
    }
}

/// Interactive state machine for `jix gc --tui`.
#[derive(Clone, Debug)]
pub struct GcTuiState {
    pub roots: Vec<GcRootAnalysis>,
    pub path_sizes: HashMap<String, u64>,
    pub total_unique_store_bytes: u64,
    pub total_unique_store_paths: usize,
    pub rows: Vec<GcDisplayRow>,
    pub sort_mode: GcSortMode,
    pub filter_mode: GcFilterMode,
    pub group_by_project: bool,
    pub search_mode: bool,
    pub search_query: String,
    pub cursor: usize,
    pub scroll: usize,
    pub marked: HashSet<usize>,
    pub confirm_mode: Option<GcConfirmMode>,
    pub dry_run: bool,
    pub no_gc: bool,
    pub status_message: Option<String>,
}

impl GcTuiState {
    pub fn new(
        report: &GcReport,
        path_sizes: HashMap<String, u64>,
        dry_run: bool,
        no_gc: bool,
    ) -> Self {
        let mut state = Self {
            roots: report.roots.clone(),
            path_sizes,
            total_unique_store_bytes: report.total_unique_store_bytes,
            total_unique_store_paths: report.total_unique_store_paths,
            rows: Vec::new(),
            sort_mode: GcSortMode::UniqueBytes,
            filter_mode: GcFilterMode::All,
            group_by_project: false,
            search_mode: false,
            search_query: String::new(),
            cursor: 0,
            scroll: 0,
            marked: HashSet::new(),
            confirm_mode: None,
            dry_run,
            no_gc,
            status_message: None,
        };
        state.rebuild_rows();
        state
    }

    pub fn rebuild_rows(&mut self) {
        let selected_key = self.rows.get(self.cursor).map(|r| r.key.clone());
        let query_lower = self.search_query.to_ascii_lowercase();

        let matching_indices: Vec<usize> = self
            .roots
            .iter()
            .enumerate()
            .filter(|(_, r)| self.filter_mode.matches(r))
            .map(|(i, _)| i)
            .collect();

        let mut rows = if self.group_by_project {
            let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for idx in matching_indices {
                let key = project_group_key(&self.roots[idx]);
                groups.entry(key).or_default().push(idx);
            }

            let mut out = Vec::with_capacity(groups.len());
            for (group_key, indices) in groups {
                let label = if indices.len() == 1 {
                    self.roots[indices[0]].display_path.clone()
                } else {
                    format!("{group_key} ({} roots)", indices.len())
                };
                if !query_lower.is_empty()
                    && !label.to_ascii_lowercase().contains(&query_lower)
                    && !indices.iter().any(|&i| {
                        self.roots[i]
                            .display_path
                            .to_ascii_lowercase()
                            .contains(&query_lower)
                    })
                {
                    continue;
                }

                let idx_set: HashSet<usize> = indices.iter().copied().collect();
                let (unique_bytes, unique_path_count) = if indices.len() == 1 {
                    let r = &self.roots[indices[0]];
                    (r.unique_bytes, r.unique_path_count)
                } else {
                    compute_combined_reclaimable_bytes(&self.roots, &idx_set, &self.path_sizes)
                };

                let mut union_paths: HashSet<&str> = HashSet::new();
                let mut max_age: Option<u64> = None;
                let mut worst_health = RootHealth::Active;
                for &i in &indices {
                    let r = &self.roots[i];
                    for p in &r.closure_paths {
                        union_paths.insert(p.as_str());
                    }
                    if let Some(age) = r.age_days {
                        max_age = Some(max_age.map_or(age, |cur| cur.max(age)));
                    }
                    if health_severity(&r.health) > health_severity(&worst_health) {
                        worst_health = r.health.clone();
                    }
                }
                let total_bytes: u64 = union_paths
                    .iter()
                    .map(|p| self.path_sizes.get(*p).copied().unwrap_or(0))
                    .sum();

                out.push(GcDisplayRow {
                    key: group_key,
                    label,
                    root_indices: indices,
                    unique_bytes,
                    total_bytes,
                    age_days: max_age,
                    health: worst_health,
                    closure_path_count: union_paths.len(),
                    unique_path_count,
                });
            }
            out
        } else {
            let mut out = Vec::with_capacity(matching_indices.len());
            for idx in matching_indices {
                let r = &self.roots[idx];
                if !query_lower.is_empty()
                    && !r.display_path.to_ascii_lowercase().contains(&query_lower)
                {
                    continue;
                }
                out.push(GcDisplayRow {
                    key: format!("root:{idx}"),
                    label: r.display_path.clone(),
                    root_indices: vec![idx],
                    unique_bytes: r.unique_bytes,
                    total_bytes: r.total_bytes,
                    age_days: r.age_days,
                    health: r.health.clone(),
                    closure_path_count: r.closure_path_count,
                    unique_path_count: r.unique_path_count,
                });
            }
            out
        };

        let mode = self.sort_mode;
        rows.sort_by(|a, b| match mode {
            GcSortMode::UniqueBytes => b
                .unique_bytes
                .cmp(&a.unique_bytes)
                .then_with(|| b.total_bytes.cmp(&a.total_bytes))
                .then_with(|| a.label.cmp(&b.label)),
            GcSortMode::TotalBytes => b
                .total_bytes
                .cmp(&a.total_bytes)
                .then_with(|| b.unique_bytes.cmp(&a.unique_bytes))
                .then_with(|| a.label.cmp(&b.label)),
        });

        self.rows = rows;
        if let Some(key) = selected_key
            && let Some(new_pos) = self.rows.iter().position(|r| r.key == key)
        {
            self.cursor = new_pos;
        } else if !self.rows.is_empty() {
            self.cursor = self.cursor.min(self.rows.len() - 1);
        } else {
            self.cursor = 0;
        }
    }

    pub fn selected_row(&self) -> Option<&GcDisplayRow> {
        self.rows.get(self.cursor)
    }

    /// Compute exact combined reclaimable `(bytes, path_count)` for all currently marked roots.
    pub fn marked_reclaimable(&self) -> (u64, usize) {
        if self.marked.is_empty() {
            return (0, 0);
        }
        compute_combined_reclaimable_bytes(&self.roots, &self.marked, &self.path_sizes)
    }

    pub fn adjust_scroll(&mut self, visible_rows: usize) {
        let rows = visible_rows.max(1);
        if self.cursor < self.scroll {
            self.scroll = self.cursor;
        } else if self.cursor >= self.scroll + rows {
            self.scroll = self.cursor + 1 - rows;
        }
    }

    #[cfg(test)]
    pub fn handle_key(&mut self, key: Key, visible_rows: usize) -> GcTuiAction {
        self.handle_input(key, None, visible_rows)
    }

    pub fn handle_input(
        &mut self,
        key: Key,
        raw_char: Option<char>,
        visible_rows: usize,
    ) -> GcTuiAction {
        let page = visible_rows.max(1);

        if self.search_mode {
            match (key, raw_char) {
                (Key::Enter, None) => {
                    self.search_mode = false;
                    self.status_message = if self.search_query.is_empty() {
                        Some("Search cleared.".to_owned())
                    } else {
                        Some(format!(
                            "Filtered by '{}' ({} row(s); Esc to clear)",
                            self.search_query,
                            self.rows.len()
                        ))
                    };
                }
                (Key::Quit, None) => {
                    self.search_mode = false;
                    self.search_query.clear();
                    self.rebuild_rows();
                    self.adjust_scroll(page);
                    self.status_message = Some("Search cancelled.".to_owned());
                }
                (Key::Back, None) => {
                    self.search_query.pop();
                    self.rebuild_rows();
                    self.adjust_scroll(page);
                }
                (_, Some(ch)) if !ch.is_control() => {
                    self.search_query.push(ch);
                    self.rebuild_rows();
                    self.adjust_scroll(page);
                }
                _ => {}
            }
            return GcTuiAction::Continue;
        }

        if let Some(mode) = self.confirm_mode {
            match key {
                Key::ConfirmYes | Key::Enter => {
                    self.confirm_mode = None;
                    let mut indices: Vec<usize> = self.marked.iter().copied().collect();
                    indices.sort_unstable();
                    let run_gc = matches!(mode, GcConfirmMode::PruneAndGc) && !self.no_gc;
                    return GcTuiAction::Prune { indices, run_gc };
                }
                Key::ConfirmNo | Key::Quit | Key::Back => {
                    self.confirm_mode = None;
                    self.status_message = Some("Action cancelled.".to_owned());
                    return GcTuiAction::Continue;
                }
                _ => return GcTuiAction::Continue,
            }
        }

        self.status_message = None;
        let len = self.rows.len();

        match key {
            Key::Quit => {
                // Pressing standalone Esc when a search query is active clears the search first
                if raw_char.is_none() && !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.rebuild_rows();
                    self.adjust_scroll(page);
                    self.status_message = Some("Search filter cleared.".to_owned());
                    return GcTuiAction::Continue;
                }
                return GcTuiAction::Quit;
            }
            Key::Down => {
                if len > 0 && self.cursor + 1 < len {
                    self.cursor += 1;
                    self.adjust_scroll(page);
                }
            }
            Key::Up => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.adjust_scroll(page);
                }
            }
            Key::Home => {
                self.cursor = 0;
                self.adjust_scroll(page);
            }
            Key::End => {
                if len > 0 {
                    self.cursor = len - 1;
                    self.adjust_scroll(page);
                }
            }
            Key::PageDown => {
                if len > 0 {
                    self.cursor = (self.cursor + page).min(len - 1);
                    self.adjust_scroll(page);
                }
            }
            Key::PageUp => {
                self.cursor = self.cursor.saturating_sub(page);
                self.adjust_scroll(page);
            }
            Key::Space => {
                if let Some(row) = self.rows.get(self.cursor) {
                    let indices = row.root_indices.clone();
                    let all_marked = indices.iter().all(|idx| self.marked.contains(idx));
                    if all_marked {
                        for idx in indices {
                            self.marked.remove(&idx);
                        }
                    } else {
                        for idx in indices {
                            self.marked.insert(idx);
                        }
                    }
                    if self.cursor + 1 < len {
                        self.cursor += 1;
                        self.adjust_scroll(page);
                    }
                }
            }
            Key::ToggleSort => {
                self.sort_mode = self.sort_mode.toggle();
                self.rebuild_rows();
                self.adjust_scroll(page);
                self.status_message = Some(format!(
                    "Sorted by {} bytes (descending)",
                    self.sort_mode.label()
                ));
            }
            Key::Filter => {
                self.filter_mode = self.filter_mode.next();
                self.rebuild_rows();
                self.adjust_scroll(page);
                self.status_message = Some(format!(
                    "Filter: {} ({} row(s))",
                    self.filter_mode.label(),
                    self.rows.len()
                ));
            }
            Key::GroupByProject => {
                self.group_by_project = !self.group_by_project;
                self.rebuild_rows();
                self.adjust_scroll(page);
                self.status_message = Some(if self.group_by_project {
                    format!(
                        "Grouped by project directory ({} group(s))",
                        self.rows.len()
                    )
                } else {
                    format!("Flat root view ({} root(s))", self.rows.len())
                });
            }
            Key::Search => {
                self.search_mode = true;
            }
            Key::Delete => {
                if self.marked.is_empty() {
                    self.status_message =
                        Some("No roots marked — press Space to mark roots first.".to_owned());
                } else {
                    self.confirm_mode = Some(if self.no_gc {
                        GcConfirmMode::UnlinkOnly
                    } else {
                        GcConfirmMode::PruneAndGc
                    });
                }
            }
            Key::Unlink => {
                if self.marked.is_empty() {
                    self.status_message =
                        Some("No roots marked — press Space to mark roots first.".to_owned());
                } else {
                    self.confirm_mode = Some(GcConfirmMode::UnlinkOnly);
                }
            }
            _ => {}
        }
        GcTuiAction::Continue
    }

    /// Render the complete TUI frame for a terminal of `(width, height)`.
    /// Set `use_ansi` to `false` for clean plain-text test snapshots.
    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, cyan, green, yellow, red, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[31m",
                "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "", "")
        };

        let w = width.max(66);
        let visible_rows = height.saturating_sub(7).max(1);
        let (reclaim_bytes, reclaim_paths) = self.marked_reclaimable();

        let mut out = String::new();
        let mode_badge = match (self.dry_run, self.no_gc) {
            (true, _) => " [DRY-RUN]",
            (false, true) => " [NO-GC]",
            (false, false) => "",
        };
        let view_label = if self.group_by_project {
            "projects"
        } else {
            "flat"
        };
        let search_badge = if !self.search_query.is_empty() {
            format!("  |  /{}", self.search_query)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "{bold}jix gc --tui{mode_badge}{reset}  |  showing: {}/{}  |  union: {} ({} paths)  |  sort: {cyan}{}{reset}  |  filter: {cyan}{}{reset}  |  view: {cyan}{view_label}{reset}{search_badge}",
            self.rows.len(),
            self.roots.len(),
            format_bytes_human(self.total_unique_store_bytes),
            self.total_unique_store_paths,
            self.sort_mode.label(),
            self.filter_mode.label(),
        );
        let _ = writeln!(
            out,
            "Marked: {bold}{}{reset} root(s)  |  Estimated reclaimable: {green}{}{reset} ({} store path(s))",
            self.marked.len(),
            format_bytes_human(reclaim_bytes),
            reclaim_paths,
        );
        let _ = writeln!(
            out,
            "{bold}  MK  {:^14}  {:>6}  {:>10}  {:>10}  {:>5}  {:<6}  ROOT{reset}",
            "USAGE", "PCT", "UNIQUE", "CLOSURE", "AGE", "STATUS"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(128)));

        let bar_width = 14usize;
        let max_metric = self
            .rows
            .iter()
            .map(|r| match self.sort_mode {
                GcSortMode::UniqueBytes => r.unique_bytes,
                GcSortMode::TotalBytes => r.total_bytes,
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let denom_bytes = self.total_unique_store_bytes.max(max_metric).max(1);

        // Columns before ROOT: 2 (cursor) + 3 ([x]) + 2 + 14 (bar) + 2 + 6 (pct) + 2 + 10 (uniq) + 2 + 10 (tot) + 2 + 5 (age) + 2 + 6 (status) + 2 = 70
        let path_col_width = w.saturating_sub(70).max(16);

        if self.rows.is_empty() {
            if self.roots.is_empty() {
                let _ = writeln!(out, "  (no GC roots discovered)");
            } else {
                let _ = writeln!(
                    out,
                    "  (no roots match current filter '{}' / search '{}')",
                    self.filter_mode.label(),
                    self.search_query
                );
            }
        } else {
            let start = self.scroll.min(self.rows.len().saturating_sub(1));
            let end = (start + visible_rows).min(self.rows.len());
            for (pos, row) in self.rows[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let is_selected = row_idx == self.cursor;
                let marked_count = row
                    .root_indices
                    .iter()
                    .filter(|idx| self.marked.contains(idx))
                    .count();
                let mark_str = if marked_count == 0 {
                    "[ ]"
                } else if marked_count == row.root_indices.len() {
                    "[x]"
                } else {
                    "[-]"
                };
                let metric = match self.sort_mode {
                    GcSortMode::UniqueBytes => row.unique_bytes,
                    GcSortMode::TotalBytes => row.total_bytes,
                };
                let pct = (metric as f64 / denom_bytes as f64) * 100.0;
                let bar = render_bar(metric, max_metric, bar_width);
                let age_str = row
                    .age_days
                    .map(|d| format!("{d}d"))
                    .unwrap_or_else(|| "-".to_owned());
                let status = health_status_label(&row.health);
                let st_col = if is_selected {
                    ""
                } else {
                    match row.health {
                        RootHealth::Active => green,
                        RootHealth::Stale { .. } => yellow,
                        RootHealth::Broken { .. } => red,
                    }
                };
                let st_end = if is_selected { "" } else { reset };
                let pointer = if is_selected { ">" } else { " " };
                let path_display = truncate_chars(&row.label, path_col_width);

                if is_selected {
                    let _ = writeln!(
                        out,
                        "{rev}{pointer} {mark_str} {bar}  {:>5.1}%  {:>10}  {:>10}  {:>5}  {:<6}  {path_display}{reset}",
                        pct,
                        format_bytes_human(row.unique_bytes),
                        format_bytes_human(row.total_bytes),
                        age_str,
                        status,
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pointer} {mark_str} {bar}  {:>5.1}%  {cyan}{:>10}{reset}  {:>10}  {dim}{:>5}{reset}  {st_col}{:<6}{st_end}  {path_display}",
                        pct,
                        format_bytes_human(row.unique_bytes),
                        format_bytes_human(row.total_bytes),
                        age_str,
                        status,
                    );
                }
            }
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(128)));
        if self.search_mode {
            let _ = writeln!(
                out,
                "{bold}{cyan}SEARCH: /{}_  ({} match(es))  [Enter = apply, Esc = clear]{reset}",
                self.search_query,
                self.rows.len(),
            );
        } else if let Some(confirm) = self.confirm_mode {
            let prompt = match (self.dry_run, confirm) {
                (true, GcConfirmMode::UnlinkOnly) => format!(
                    "Dry-run preview unlink {} marked root(s) (no GC; ~{} / {} paths reclaimable)",
                    self.marked.len(),
                    format_bytes_human(reclaim_bytes),
                    reclaim_paths
                ),
                (true, GcConfirmMode::PruneAndGc) => format!(
                    "Dry-run preview prune {} marked root(s) (reclaim ~{} / {} paths)",
                    self.marked.len(),
                    format_bytes_human(reclaim_bytes),
                    reclaim_paths
                ),
                (false, GcConfirmMode::UnlinkOnly) => format!(
                    "Unlink {} marked root(s) WITHOUT running GC (~{} / {} paths reclaimable later)",
                    self.marked.len(),
                    format_bytes_human(reclaim_bytes),
                    reclaim_paths
                ),
                (false, GcConfirmMode::PruneAndGc) => format!(
                    "Prune {} marked root(s) + run GC (reclaim ~{} / {} paths)",
                    self.marked.len(),
                    format_bytes_human(reclaim_bytes),
                    reclaim_paths
                ),
            };
            let _ = writeln!(
                out,
                "{bold}{yellow}CONFIRM: {prompt}? [y/Enter = confirm, n/Esc = cancel]{reset}",
            );
        } else if let Some(ref msg) = self.status_message {
            let _ = writeln!(out, "{yellow}{msg}{reset}");
        } else if let Some(row) = self.selected_row() {
            let reason = match &row.health {
                RootHealth::Active => "alive".to_owned(),
                RootHealth::Stale { reason } => format!("stale: {reason}"),
                RootHealth::Broken { reason } => format!("broken: {reason}"),
            };
            let _ = writeln!(
                out,
                "{dim}Selected: {} ({}, {} closure paths, {} unique){reset}",
                truncate_chars(&row.label, w.saturating_sub(42).max(16)),
                reason,
                row.closure_path_count,
                row.unique_path_count,
            );
        } else {
            let _ = writeln!(out);
        }

        let _ = write!(
            out,
            "{dim}Keys: j/k move  Space mark  u unlink-only  d unlink+GC  f filter  / search  p group  s sort  q quit{reset}"
        );
        out
    }
}

/// Outcome of running the interactive `jix gc --tui` session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GcTuiOutcome {
    /// Non-TTY fallback already printed the standard table.
    FallbackNonTty,
    /// User quit without pruning.
    Quit,
    /// User confirmed unlinking/pruning the returned root indices (into `report.roots`).
    PruneIndices { indices: Vec<usize>, run_gc: bool },
}

/// Run the interactive GC root TUI (`jix gc --tui`), falling back gracefully to printing
/// the standard table when stdin or stdout is not a TTY.
pub fn run_gc_tui(
    report: &GcReport,
    path_sizes: HashMap<String, u64>,
    dry_run: bool,
    no_gc: bool,
) -> Result<GcTuiOutcome, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        print!("{}", format_gc_report(report, false));
        return Ok(GcTuiOutcome::FallbackNonTty);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = GcTuiState::new(report, path_sizes, dry_run, no_gc);
        loop {
            let (w, h) = detect_term_size();
            let visible_rows = h.saturating_sub(7).max(1);
            state.adjust_scroll(visible_rows);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let (key, raw_char) = tty
                .read_event()
                .map_err(|e| format!("terminal read error: {e}"))?;
            match state.handle_input(key, raw_char, visible_rows) {
                GcTuiAction::Continue => {}
                GcTuiAction::Quit => return Ok(GcTuiOutcome::Quit),
                GcTuiAction::Prune { indices, run_gc } => {
                    return Ok(GcTuiOutcome::PruneIndices { indices, run_gc });
                }
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = (path_sizes, dry_run, no_gc);
        print!("{}", format_gc_report(report, false));
        Ok(GcTuiOutcome::FallbackNonTty)
    }
}

// ============================================================================
// Closure Size / Bloat Interactive TUI (`jix size --tui` / `jix bloat --tui`)
// ============================================================================

/// A node in the interactive closure size explorer graph.
#[derive(Clone, Debug)]
pub struct BloatNode {
    pub store_path: String,
    pub name: String,
    /// Self (unpacked NAR) size in bytes.
    pub nar_size: u64,
    /// Transitive closure size in bytes reachable from this node.
    pub closure_size: u64,
    pub source: &'static str,
    /// Direct runtime (or `.drv`) reference store paths (excluding self-reference).
    pub references: Vec<String>,
}

/// Complete closure graph backing `jix size --tui` / `jix bloat --tui`.
#[derive(Clone, Debug)]
pub struct BloatGraph {
    pub root_label: String,
    pub total_bytes: u64,
    pub nodes: HashMap<String, BloatNode>,
    pub top_level: Vec<String>,
}

impl BloatGraph {
    /// Compute transitive `closure_size` for every node using BFS over `references`.
    pub fn compute_closure_sizes(&mut self) {
        let keys: Vec<String> = self.nodes.keys().cloned().collect();
        let mut computed: HashMap<String, u64> = HashMap::with_capacity(keys.len());
        for start in &keys {
            let mut visited: HashSet<&str> = HashSet::new();
            let mut queue: VecDeque<&str> = VecDeque::new();
            visited.insert(start.as_str());
            queue.push_back(start.as_str());
            let mut sum = 0u64;
            while let Some(cur) = queue.pop_front() {
                if let Some(node) = self.nodes.get(cur) {
                    sum = sum.saturating_add(node.nar_size);
                    for r in &node.references {
                        if visited.insert(r.as_str()) {
                            queue.push_back(r.as_str());
                        }
                    }
                }
            }
            computed.insert(start.clone(), sum);
        }
        for (k, sz) in computed {
            if let Some(n) = self.nodes.get_mut(&k) {
                n.closure_size = sz;
            }
        }
    }

    /// Find the shortest dependency chain from a root node (largest/first `top_level` node or
    /// any `top_level` node with no incoming edges) to `target` via BFS over `references`.
    pub fn shortest_why_chain(&self, target: &str) -> Option<Vec<String>> {
        if !self.nodes.contains_key(target) {
            return None;
        }
        // Identify true roots (nodes referenced by no other node in `self.nodes`), falling back
        // to the largest-closure `top_level` entry if the graph is cyclic or flat.
        let mut has_incoming: HashSet<&str> = HashSet::new();
        for (p, n) in &self.nodes {
            for r in &n.references {
                if r != p && self.nodes.contains_key(r) {
                    has_incoming.insert(r.as_str());
                }
            }
        }
        let mut starts: Vec<&str> = self
            .top_level
            .iter()
            .map(String::as_str)
            .filter(|p| !has_incoming.contains(p))
            .collect();
        if starts.is_empty()
            && let Some(best) = self
                .top_level
                .iter()
                .max_by_key(|p| self.nodes.get(*p).map(|n| n.closure_size).unwrap_or(0))
        {
            starts.push(best.as_str());
        }
        if starts.contains(&target) {
            return Some(vec![target.to_owned()]);
        }

        let mut visited: HashSet<&str> = HashSet::new();
        let mut parent: HashMap<&str, &str> = HashMap::new();
        let mut queue: VecDeque<&str> = VecDeque::new();
        for s in starts {
            if visited.insert(s) {
                queue.push_back(s);
            }
        }
        while let Some(cur) = queue.pop_front() {
            let Some(node) = self.nodes.get(cur) else {
                continue;
            };
            for r in &node.references {
                if r == cur || !self.nodes.contains_key(r) {
                    continue;
                }
                if visited.insert(r.as_str()) {
                    parent.insert(r.as_str(), cur);
                    if r == target {
                        let mut chain = vec![r.clone()];
                        let mut back = cur;
                        chain.push(back.to_owned());
                        while let Some(&p) = parent.get(back) {
                            chain.push(p.to_owned());
                            back = p;
                        }
                        chain.reverse();
                        return Some(chain);
                    }
                    queue.push_back(r.as_str());
                }
            }
        }
        None
    }

    /// Return all store paths in the graph that directly reference `target`.
    pub fn reverse_references(&self, target: &str) -> Vec<String> {
        self.nodes
            .iter()
            .filter(|(p, n)| p.as_str() != target && n.references.iter().any(|r| r == target))
            .map(|(p, _)| p.clone())
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BloatSortMode {
    SelfSize,
    ClosureSize,
}

impl BloatSortMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SelfSize => "self",
            Self::ClosureSize => "closure",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::SelfSize => Self::ClosureSize,
            Self::ClosureSize => Self::SelfSize,
        }
    }
}

/// A single level on the breadcrumb navigation stack.
#[derive(Clone, Debug)]
pub struct BloatFrame {
    pub title: String,
    pub items: Vec<String>,
    pub cursor: usize,
    pub scroll: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BloatTuiAction {
    Continue,
    Quit,
}

/// Interactive state machine for `jix size --tui` / `jix bloat --tui`.
#[derive(Clone, Debug)]
pub struct BloatTuiState {
    pub graph: BloatGraph,
    pub stack: Vec<BloatFrame>,
    pub sort_mode: BloatSortMode,
    pub search_query: String,
    pub search_editing: bool,
    pub show_why: bool,
    pub status_message: Option<String>,
}

impl BloatTuiState {
    pub fn new(mut graph: BloatGraph) -> Self {
        graph.compute_closure_sizes();
        let mut root_items = graph.top_level.clone();
        sort_bloat_items(&graph, &mut root_items, BloatSortMode::SelfSize);
        let root_frame = BloatFrame {
            title: graph.root_label.clone(),
            items: root_items,
            cursor: 0,
            scroll: 0,
        };
        Self {
            graph,
            stack: vec![root_frame],
            sort_mode: BloatSortMode::SelfSize,
            search_query: String::new(),
            search_editing: false,
            show_why: false,
            status_message: None,
        }
    }

    pub fn current_frame(&self) -> &BloatFrame {
        self.stack.last().expect("stack always has root frame")
    }

    fn current_frame_mut(&mut self) -> &mut BloatFrame {
        self.stack.last_mut().expect("stack always has root frame")
    }

    pub fn breadcrumbs(&self) -> Vec<&str> {
        self.stack.iter().map(|f| f.title.as_str()).collect()
    }

    /// Return the visible store paths in the current frame after applying `search_query`.
    pub fn visible_items(&self) -> Vec<&str> {
        let frame = self.current_frame();
        let needle = self.search_query.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return frame.items.iter().map(String::as_str).collect();
        }
        frame
            .items
            .iter()
            .filter(|p| {
                let name_match = self
                    .graph
                    .nodes
                    .get(p.as_str())
                    .map(|n| n.name.to_ascii_lowercase().contains(&needle))
                    .unwrap_or(false);
                name_match || p.to_ascii_lowercase().contains(&needle)
            })
            .map(String::as_str)
            .collect()
    }

    pub fn selected_store_path(&self) -> Option<&str> {
        let visible = self.visible_items();
        let cursor = self.current_frame().cursor;
        visible.get(cursor).copied()
    }

    pub fn adjust_scroll(&mut self, visible_rows: usize) {
        let rows = visible_rows.max(1);
        let vis_len = self.visible_items().len();
        let frame = self.current_frame_mut();
        if vis_len == 0 {
            frame.cursor = 0;
            frame.scroll = 0;
            return;
        }
        if frame.cursor >= vis_len {
            frame.cursor = vis_len - 1;
        }
        if frame.cursor < frame.scroll {
            frame.scroll = frame.cursor;
        } else if frame.cursor >= frame.scroll + rows {
            frame.scroll = frame.cursor + 1 - rows;
        }
    }

    #[cfg(test)]
    pub fn handle_key(&mut self, key: Key, visible_rows: usize) -> BloatTuiAction {
        self.handle_event(key, None, visible_rows)
    }

    pub fn handle_event(
        &mut self,
        key: Key,
        ch: Option<char>,
        visible_rows: usize,
    ) -> BloatTuiAction {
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
                    self.current_frame_mut().cursor = 0;
                    self.current_frame_mut().scroll = 0;
                }
                Key::Back => {
                    self.search_query.pop();
                    self.current_frame_mut().cursor = 0;
                    self.current_frame_mut().scroll = 0;
                }
                _ => {
                    if let Some(c) = ch
                        && !c.is_control()
                    {
                        self.search_query.push(c);
                        self.current_frame_mut().cursor = 0;
                        self.current_frame_mut().scroll = 0;
                    }
                }
            }
            return BloatTuiAction::Continue;
        }

        let vis_len = self.visible_items().len();
        match key {
            Key::Quit => {
                if !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.current_frame_mut().cursor = 0;
                    self.current_frame_mut().scroll = 0;
                    return BloatTuiAction::Continue;
                }
                return BloatTuiAction::Quit;
            }
            Key::Search => {
                self.search_editing = true;
            }
            Key::Why => {
                self.show_why = !self.show_why;
            }
            Key::ReverseRefs => {
                let Some(sel_path) = self.selected_store_path().map(str::to_owned) else {
                    return BloatTuiAction::Continue;
                };
                let label = self
                    .graph
                    .nodes
                    .get(&sel_path)
                    .map(|n| n.name.clone())
                    .unwrap_or_else(|| sel_path.clone());
                let mut rev = self.graph.reverse_references(&sel_path);
                if rev.is_empty() {
                    self.status_message = Some(format!(
                        "No other paths in this closure reference '{label}' (root path)."
                    ));
                } else {
                    sort_bloat_items(&self.graph, &mut rev, self.sort_mode);
                    self.search_query.clear();
                    self.stack.push(BloatFrame {
                        title: format!("← {label}"),
                        items: rev,
                        cursor: 0,
                        scroll: 0,
                    });
                }
            }
            Key::Down => {
                let frame = self.current_frame_mut();
                if vis_len > 0 && frame.cursor + 1 < vis_len {
                    frame.cursor += 1;
                }
                self.adjust_scroll(page);
            }
            Key::Up => {
                let frame = self.current_frame_mut();
                if frame.cursor > 0 {
                    frame.cursor -= 1;
                }
                self.adjust_scroll(page);
            }
            Key::Home => {
                self.current_frame_mut().cursor = 0;
                self.adjust_scroll(page);
            }
            Key::End => {
                let frame = self.current_frame_mut();
                if vis_len > 0 {
                    frame.cursor = vis_len - 1;
                }
                self.adjust_scroll(page);
            }
            Key::PageDown => {
                let frame = self.current_frame_mut();
                if vis_len > 0 {
                    frame.cursor = (frame.cursor + page).min(vis_len - 1);
                }
                self.adjust_scroll(page);
            }
            Key::PageUp => {
                let frame = self.current_frame_mut();
                frame.cursor = frame.cursor.saturating_sub(page);
                self.adjust_scroll(page);
            }
            Key::Enter => {
                let Some(sel_path) = self.selected_store_path().map(str::to_owned) else {
                    return BloatTuiAction::Continue;
                };
                if let Some(node) = self.graph.nodes.get(&sel_path) {
                    let mut refs: Vec<String> = node
                        .references
                        .iter()
                        .filter(|r| *r != &sel_path && self.graph.nodes.contains_key(*r))
                        .cloned()
                        .collect();
                    if refs.is_empty() {
                        self.status_message = Some(format!(
                            "'{}' has no direct references (leaf store path).",
                            node.name
                        ));
                    } else {
                        sort_bloat_items(&self.graph, &mut refs, self.sort_mode);
                        self.search_query.clear();
                        self.stack.push(BloatFrame {
                            title: node.name.clone(),
                            items: refs,
                            cursor: 0,
                            scroll: 0,
                        });
                    }
                }
            }
            Key::Back => {
                if self.stack.len() > 1 {
                    self.search_query.clear();
                    self.stack.pop();
                    self.adjust_scroll(page);
                } else {
                    self.status_message = Some("Already at root closure.".to_owned());
                }
            }
            Key::ToggleSort => {
                self.sort_mode = self.sort_mode.toggle();
                let mode = self.sort_mode;
                let graph = &self.graph;
                for frame in &mut self.stack {
                    let cur_path = frame.items.get(frame.cursor).cloned();
                    sort_bloat_items(graph, &mut frame.items, mode);
                    if let Some(p) = cur_path
                        && let Some(pos) = frame.items.iter().position(|x| x == &p)
                    {
                        frame.cursor = pos;
                    }
                }
                self.adjust_scroll(page);
                self.status_message = Some(format!("Sorted by {} size", self.sort_mode.label()));
            }
            _ => {}
        }
        BloatTuiAction::Continue
    }

    /// Render the closure explorer frame for `(width, height)`.
    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, cyan, green, yellow, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "")
        };

        let w = width.max(60);
        let extra_footer = usize::from(self.show_why);
        let visible_rows = height.saturating_sub(7 + extra_footer).max(1);
        let frame = self.current_frame();
        let vis_items = self.visible_items();
        let breadcrumb = self.breadcrumbs().join(" > ");

        let level_bytes: u64 = vis_items
            .iter()
            .filter_map(|p| self.graph.nodes.get(*p))
            .map(|n| n.nar_size)
            .sum();
        let max_metric = vis_items
            .iter()
            .filter_map(|p| self.graph.nodes.get(*p))
            .map(|n| match self.sort_mode {
                BloatSortMode::SelfSize => n.nar_size,
                BloatSortMode::ClosureSize => n.closure_size,
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let pct_denom = match self.sort_mode {
            BloatSortMode::SelfSize => {
                if self.stack.len() == 1 && self.search_query.is_empty() {
                    self.graph.total_bytes.max(1)
                } else {
                    level_bytes.max(1)
                }
            }
            BloatSortMode::ClosureSize => self.graph.total_bytes.max(max_metric).max(1),
        };

        let mut out = String::new();
        let search_badge = if self.search_editing {
            format!("  |  search: {yellow}/{}▌{reset}", self.search_query)
        } else if !self.search_query.is_empty() {
            format!("  |  filter: {yellow}/{}{reset}", self.search_query)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "{bold}jix bloat --tui{reset}  |  total closure: {green}{}{reset} ({} paths)  |  sort: {cyan}{}{reset}{search_badge}",
            format_bytes_human(self.graph.total_bytes),
            self.graph.nodes.len(),
            self.sort_mode.label(),
        );
        let _ = writeln!(
            out,
            "Path: {cyan}{}{reset}  ({}/{} items, self sum: {})",
            truncate_chars(&breadcrumb, w.saturating_sub(40).max(20)),
            vis_items.len(),
            frame.items.len(),
            format_bytes_human(level_bytes),
        );
        let _ = writeln!(
            out,
            "{bold}  {:^16}  {:>6}  {:>10}  {:>10}  {:>6}  STORE PATH{reset}",
            "SIZE BAR", "PCT", "SELF", "CLOSURE", "REFS"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));

        let bar_width = 16usize;
        // Columns before name: 2 + 16 + 2 + 6 + 2 + 10 + 2 + 10 + 2 + 6 + 2 = 60
        let name_col = w.saturating_sub(60).max(18);

        if vis_items.is_empty() {
            let _ = writeln!(out, "  (no matching store paths)");
        } else {
            let start = frame.scroll.min(vis_items.len().saturating_sub(1));
            let end = (start + visible_rows).min(vis_items.len());
            for (pos, path) in vis_items[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let Some(node) = self.graph.nodes.get(*path) else {
                    continue;
                };
                let is_selected = row_idx == frame.cursor;
                let metric = match self.sort_mode {
                    BloatSortMode::SelfSize => node.nar_size,
                    BloatSortMode::ClosureSize => node.closure_size,
                };
                let pct = (metric as f64 / pct_denom as f64) * 100.0;
                let bar = render_bar(metric, max_metric, bar_width);
                let ref_count = node
                    .references
                    .iter()
                    .filter(|r| *r != &node.store_path && self.graph.nodes.contains_key(*r))
                    .count();
                let ref_badge = if ref_count > 0 {
                    format!("▸{ref_count:>4}")
                } else {
                    "  leaf".to_owned()
                };
                let pointer = if is_selected { ">" } else { " " };
                let label = truncate_chars(&node.name, name_col);

                if is_selected {
                    let _ = writeln!(
                        out,
                        "{rev}{pointer} {bar}  {:>5.1}%  {:>10}  {:>10}  {ref_badge}  {label}{reset}",
                        pct,
                        format_bytes_human(node.nar_size),
                        format_bytes_human(node.closure_size),
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pointer} {bar}  {:>5.1}%  {cyan}{:>10}{reset}  {:>10}  {dim}{ref_badge}{reset}  {label}",
                        pct,
                        format_bytes_human(node.nar_size),
                        format_bytes_human(node.closure_size),
                    );
                }
            }
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        if self.show_why {
            let chain_text = self
                .selected_store_path()
                .and_then(|sel| self.graph.shortest_why_chain(sel))
                .map(|chain| {
                    chain
                        .iter()
                        .map(|p| {
                            self.graph
                                .nodes
                                .get(p)
                                .map(|n| n.name.as_str())
                                .unwrap_or(p.as_str())
                        })
                        .collect::<Vec<_>>()
                        .join(" → ")
                })
                .unwrap_or_else(|| "(no path from root)".to_owned());
            let _ = writeln!(
                out,
                "{green}Why:{reset} {}",
                truncate_chars(&chain_text, w.saturating_sub(6).max(20))
            );
        }
        if let Some(ref msg) = self.status_message {
            let _ = writeln!(out, "{yellow}{msg}{reset}");
        } else if let Some(sel) = self.selected_store_path()
            && let Some(node) = self.graph.nodes.get(sel)
        {
            let rev_count = self.graph.reverse_references(sel).len();
            let _ = writeln!(
                out,
                "{dim}Selected: {} [{} · {} referrer(s)]{reset}",
                truncate_chars(&node.store_path, w.saturating_sub(36).max(20)),
                node.source,
                rev_count
            );
        } else {
            let _ = writeln!(out);
        }

        let _ = write!(
            out,
            "{dim}Keys: j/k move  Enter refs  r referrers  Backspace back  w why-depends  / search  s sort  q quit{reset}"
        );
        out
    }
}

fn bloat_sort_key(n: Option<&BloatNode>, mode: BloatSortMode) -> (u64, u64, &str) {
    match (n, mode) {
        (Some(x), BloatSortMode::SelfSize) => (x.nar_size, x.closure_size, x.name.as_str()),
        (Some(x), BloatSortMode::ClosureSize) => (x.closure_size, x.nar_size, x.name.as_str()),
        (None, _) => (0, 0, ""),
    }
}

fn sort_bloat_items(graph: &BloatGraph, items: &mut [String], mode: BloatSortMode) {
    items.sort_by(|a, b| {
        let (ma, sa, name_a) = bloat_sort_key(graph.nodes.get(a), mode);
        let (mb, sb, name_b) = bloat_sort_key(graph.nodes.get(b), mode);
        mb.cmp(&ma)
            .then_with(|| sb.cmp(&sa))
            .then_with(|| name_a.cmp(name_b))
            .then_with(|| a.cmp(b))
    });
}

/// Run the interactive closure size TUI (`jix size --tui` / `jix bloat --tui`).
/// Returns `Ok(true)` if the interactive TUI ran, or `Ok(false)` if stdout/stdin is not a TTY
/// (so the caller should fall back to printing the standard table).
pub fn run_bloat_tui(graph: BloatGraph) -> Result<bool, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Ok(false);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = BloatTuiState::new(graph);
        loop {
            let (w, h) = detect_term_size();
            let extra_footer = usize::from(state.show_why);
            let visible_rows = h.saturating_sub(7 + extra_footer).max(1);
            state.adjust_scroll(visible_rows);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let (key, ch) = tty
                .read_event()
                .map_err(|e| format!("terminal read error: {e}"))?;
            match state.handle_event(key, ch, visible_rows) {
                BloatTuiAction::Continue => {}
                BloatTuiAction::Quit => return Ok(true),
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = graph;
        Ok(false)
    }
}

// ============================================================================
// Interactive NixOS / Darwin / Home Manager Option Explorer (`jix options --tui`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptionsTuiAction {
    Continue,
    Quit,
    PrintSelected(crate::options_cmd::OptionMatch),
    EditSelected(crate::options_cmd::OptionMatch),
}

#[derive(Clone, Debug)]
pub struct OptionsTuiState {
    pub title: String,
    pub items: Vec<crate::options_cmd::OptionMatch>,
    pub search_query: String,
    pub search_editing: bool,
    pub cursor: usize,
    pub scroll: usize,
}

impl OptionsTuiState {
    pub fn new(
        title: String,
        items: Vec<crate::options_cmd::OptionMatch>,
        initial_query: String,
    ) -> Self {
        Self {
            title,
            items,
            search_query: initial_query,
            search_editing: false,
            cursor: 0,
            scroll: 0,
        }
    }

    pub fn visible_indices(&self) -> Vec<usize> {
        let q = self.search_query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return (0..self.items.len()).collect();
        }
        let tokens: Vec<&str> = q.split_whitespace().collect();
        self.items
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                let path_l = item.path.to_ascii_lowercase();
                let desc_l = item.description.to_ascii_lowercase();
                let type_l = item.type_desc.to_ascii_lowercase();
                tokens
                    .iter()
                    .all(|tok| path_l.contains(tok) || desc_l.contains(tok) || type_l.contains(tok))
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn selected_item(&self) -> Option<&crate::options_cmd::OptionMatch> {
        let vis = self.visible_indices();
        vis.get(self.cursor).and_then(|&idx| self.items.get(idx))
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
    ) -> OptionsTuiAction {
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
            return OptionsTuiAction::Continue;
        }

        let len = self.visible_indices().len();
        match key {
            Key::Quit => {
                if !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.cursor = 0;
                    self.scroll = 0;
                    return OptionsTuiAction::Continue;
                }
                return OptionsTuiAction::Quit;
            }
            Key::Search => {
                self.search_editing = true;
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
            Key::Edit => {
                if let Some(sel) = self.selected_item().cloned() {
                    return OptionsTuiAction::EditSelected(sel);
                }
            }
            Key::Enter => {
                if let Some(sel) = self.selected_item().cloned() {
                    return OptionsTuiAction::PrintSelected(sel);
                }
            }
            _ => {}
        }
        OptionsTuiAction::Continue
    }

    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, cyan, green, yellow, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "")
        };

        let w = width.max(60);
        // Header (3) + Divider (1) + Detail preview (7) + Footer (1) = 12 fixed rows
        let list_rows = height.saturating_sub(12).max(3);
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
            "{bold}jix options --tui{reset}  |  {cyan}{}{reset}  |  {green}{}{reset}/{} options{search_badge}",
            truncate_chars(&self.title, 36),
            vis.len(),
            self.items.len(),
        );
        let _ = writeln!(
            out,
            "{bold}  {:44}  {:24}  CURRENT VALUE{reset}",
            "OPTION", "TYPE"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));

        let val_col = w.saturating_sub(74).max(16);
        if vis.is_empty() {
            let _ = writeln!(out, "  (no matching options — press Esc to clear filter)");
            for _ in 1..list_rows {
                let _ = writeln!(out);
            }
        } else {
            let start = self.scroll.min(vis.len().saturating_sub(1));
            let end = (start + list_rows).min(vis.len());
            for (pos, &idx) in vis[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let item = &self.items[idx];
                let is_sel = row_idx == self.cursor;
                let ptr = if is_sel { ">" } else { " " };
                let path_s = truncate_chars(&item.path, 44);
                let type_s = truncate_chars(&item.type_desc, 24);
                let cur_s = truncate_chars(item.current_value.as_deref().unwrap_or("—"), val_col);
                if is_sel {
                    let _ = writeln!(out, "{rev}{ptr} {path_s:44}  {type_s:24}  {cur_s}{reset}");
                } else {
                    let _ = writeln!(
                        out,
                        "{ptr} {cyan}{path_s:44}{reset}  {dim}{type_s:24}{reset}  {green}{cur_s}{reset}"
                    );
                }
            }
            for _ in (end - start)..list_rows {
                let _ = writeln!(out);
            }
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        if let Some(sel) = self.selected_item() {
            let max_v = w.saturating_sub(14).max(20);
            let _ = writeln!(
                out,
                "{bold}Option:{reset}   {cyan}{}{reset}",
                truncate_chars(&sel.path, max_v)
            );
            let _ = writeln!(
                out,
                "{dim}Type:{reset}     {}",
                truncate_chars(&sel.type_desc, max_v)
            );
            let _ = writeln!(
                out,
                "{dim}Value:{reset}    {green}{}{reset}",
                truncate_chars(sel.current_value.as_deref().unwrap_or("—"), max_v)
            );
            let _ = writeln!(
                out,
                "{dim}Default:{reset}  {}",
                truncate_chars(sel.default_text.as_deref().unwrap_or("—"), max_v)
            );
            let desc_line = sel
                .description
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            let _ = writeln!(
                out,
                "{dim}Desc:{reset}     {}",
                truncate_chars(
                    if desc_line.is_empty() {
                        "—"
                    } else {
                        &desc_line
                    },
                    max_v
                )
            );
            let decl = sel
                .position
                .as_deref()
                .or_else(|| sel.declarations.first().map(String::as_str))
                .unwrap_or("—");
            let _ = writeln!(out, "{dim}Declared:{reset} {}", truncate_chars(decl, max_v));
        } else {
            for _ in 0..6 {
                let _ = writeln!(out);
            }
        }
        let _ = write!(
            out,
            "{dim}Keys: j/k/↑↓ move  / search  e edit in $EDITOR  Enter print detail  q/Esc quit{reset}"
        );
        out
    }
}

/// Run the interactive NixOS/Darwin/Home-Manager option explorer (`jix options --tui`).
/// Returns `Ok(None)` when stdin/stdout is not a TTY (caller should fall back to plain text).
pub fn run_options_tui(
    title: String,
    items: Vec<crate::options_cmd::OptionMatch>,
    initial_query: String,
) -> Result<Option<OptionsTuiAction>, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Ok(None);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = OptionsTuiState::new(title, items, initial_query);
        loop {
            let (w, h) = detect_term_size();
            let list_rows = h.saturating_sub(12).max(3);
            state.adjust_scroll(list_rows);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let (key, ch) = tty
                .read_event()
                .map_err(|e| format!("terminal read error: {e}"))?;
            match state.handle_event(key, ch, list_rows) {
                OptionsTuiAction::Continue => {}
                action => return Ok(Some(action)),
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = (title, items, initial_query);
        Ok(None)
    }
}

// ============================================================================
// Interactive Flake Update Input Picker TUI (`jix flake update -i`)
// ============================================================================

use crate::flake_update::{
    InputChangeStatus, InputDiffRow, format_age_delta, format_input_diff_table,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlakeUpdateTuiAction {
    Continue,
    Quit,
    Apply(Vec<String>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlakeUpdateTuiOutcome {
    FallbackNonTty,
    Quit,
    Apply(Vec<String>),
}

#[derive(Clone, Debug)]
pub struct FlakeUpdateTuiState {
    pub rows: Vec<InputDiffRow>,
    pub selected: HashSet<usize>,
    pub cursor: usize,
    pub scroll: usize,
    pub status_message: Option<String>,
}

impl FlakeUpdateTuiState {
    pub fn new(rows: Vec<InputDiffRow>) -> Self {
        let mut selected = HashSet::new();
        for (idx, r) in rows.iter().enumerate() {
            if r.status != InputChangeStatus::UpToDate {
                selected.insert(idx);
            }
        }
        Self {
            rows,
            selected,
            cursor: 0,
            scroll: 0,
            status_message: None,
        }
    }

    pub fn adjust_scroll(&mut self, visible_rows: usize) {
        let rows = visible_rows.max(1);
        if self.cursor < self.scroll {
            self.scroll = self.cursor;
        } else if self.cursor >= self.scroll + rows {
            self.scroll = self.cursor + 1 - rows;
        }
    }

    pub fn handle_input(
        &mut self,
        key: Key,
        raw_char: Option<char>,
        visible_rows: usize,
    ) -> FlakeUpdateTuiAction {
        self.status_message = None;
        let len = self.rows.len();
        let page = visible_rows.max(1);

        if matches!(raw_char, Some('a' | 'A')) {
            self.selected.clear();
            for (idx, r) in self.rows.iter().enumerate() {
                if r.status != InputChangeStatus::UpToDate {
                    self.selected.insert(idx);
                }
            }
            self.status_message = Some(format!(
                "Selected {} outdated input(s).",
                self.selected.len()
            ));
            return FlakeUpdateTuiAction::Continue;
        }

        match key {
            Key::Quit => return FlakeUpdateTuiAction::Quit,
            Key::Down => {
                if len > 0 && self.cursor + 1 < len {
                    self.cursor += 1;
                    self.adjust_scroll(page);
                }
            }
            Key::Up => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.adjust_scroll(page);
                }
            }
            Key::Home => {
                self.cursor = 0;
                self.adjust_scroll(page);
            }
            Key::End => {
                if len > 0 {
                    self.cursor = len - 1;
                    self.adjust_scroll(page);
                }
            }
            Key::PageDown => {
                if len > 0 {
                    self.cursor = (self.cursor + page).min(len - 1);
                    self.adjust_scroll(page);
                }
            }
            Key::PageUp => {
                self.cursor = self.cursor.saturating_sub(page);
                self.adjust_scroll(page);
            }
            Key::Space => {
                if self.cursor < len {
                    if !self.selected.remove(&self.cursor) {
                        self.selected.insert(self.cursor);
                    }
                    if self.cursor + 1 < len {
                        self.cursor += 1;
                        self.adjust_scroll(page);
                    }
                }
            }
            Key::ConfirmNo => {
                self.selected.clear();
                self.status_message = Some("Cleared all selections.".to_owned());
            }
            Key::Enter => {
                let mut names: Vec<String> = self
                    .rows
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.selected.contains(i))
                    .map(|(_, r)| r.name.clone())
                    .collect();
                names.sort();
                return FlakeUpdateTuiAction::Apply(names);
            }
            _ => {}
        }
        FlakeUpdateTuiAction::Continue
    }

    pub fn render(&self, width: usize, height: usize, use_ansi: bool) -> String {
        let (bold, dim, rev, cyan, green, yellow, reset) = if use_ansi {
            (
                "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "", "")
        };
        let w = width.max(72);
        let visible_rows = height.saturating_sub(6).max(1);
        let outdated_count = self
            .rows
            .iter()
            .filter(|r| r.status != InputChangeStatus::UpToDate)
            .count();

        let mut out = String::new();
        let _ = writeln!(
            out,
            "{bold}jix flake update -i{reset}  |  inputs: {} ({yellow}{outdated_count} outdated{reset})  |  selected: {green}{}{reset}",
            self.rows.len(),
            self.selected.len(),
        );
        let _ = writeln!(
            out,
            "{bold}  MK  {:<18}  {:<10}  {:<7}  {:<7}  {:<12}  SUMMARY{reset}",
            "INPUT", "STATUS", "OLD", "NEW", "DELTA"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(128)));

        let summary_width = w.saturating_sub(68).max(16);
        if self.rows.is_empty() {
            let _ = writeln!(out, "  (no updatable flake inputs found)");
        } else {
            let start = self.scroll.min(self.rows.len().saturating_sub(1));
            let end = (start + visible_rows).min(self.rows.len());
            for (pos, row) in self.rows[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let is_cur = row_idx == self.cursor;
                let is_sel = self.selected.contains(&row_idx);
                let pointer = if is_cur { ">" } else { " " };
                let mark = if is_sel { "[x]" } else { "[ ]" };
                let (st_label, st_col) = match row.status {
                    InputChangeStatus::Updated => ("outdated", yellow),
                    InputChangeStatus::Locked => ("new", cyan),
                    InputChangeStatus::UpToDate => ("up-to-date", green),
                };
                let old_short = row
                    .old_rev
                    .as_deref()
                    .map(|s| &s[..s.len().min(7)])
                    .unwrap_or("<none>");
                let new_short = row
                    .new_rev
                    .as_deref()
                    .map(|s| &s[..s.len().min(7)])
                    .unwrap_or("<none>");
                let delta = if row.status == InputChangeStatus::Updated {
                    format_age_delta(row.old_last_modified, row.new_last_modified)
                } else {
                    "-".to_owned()
                };
                let summary = truncate_chars(row.summary.as_deref().unwrap_or("-"), summary_width);
                let name_disp = truncate_chars(&row.name, 18);
                if is_cur {
                    let _ = writeln!(
                        out,
                        "{rev}{pointer} {mark} {:<18}  {:<10}  {:<7}  {:<7}  {:<12}  {summary}{reset}",
                        name_disp,
                        st_label,
                        old_short,
                        new_short,
                        truncate_chars(&delta, 12),
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pointer} {mark} {:<18}  {st_col}{:<10}{reset}  {dim}{:<7}{reset}  {:<7}  {:<12}  {dim}{summary}{reset}",
                        name_disp,
                        st_label,
                        old_short,
                        new_short,
                        truncate_chars(&delta, 12),
                    );
                }
            }
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(128)));
        if let Some(ref msg) = self.status_message {
            let _ = writeln!(out, "{yellow}{msg}{reset}");
        } else {
            let _ = writeln!(
                out,
                "{dim}Selected {} input(s) to bump in flake.lock{reset}",
                self.selected.len()
            );
        }
        let _ = write!(
            out,
            "{dim}Keys: j/k move  Space toggle  a all outdated  n clear  Enter apply updates  q/Esc cancel{reset}"
        );
        out
    }
}

pub fn run_flake_update_tui(rows: &[InputDiffRow]) -> Result<FlakeUpdateTuiOutcome, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        print!("{}", format_input_diff_table(rows, true, false));
        return Ok(FlakeUpdateTuiOutcome::FallbackNonTty);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = FlakeUpdateTuiState::new(rows.to_vec());
        loop {
            let (w, h) = detect_term_size();
            let visible_rows = h.saturating_sub(6).max(1);
            state.adjust_scroll(visible_rows);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let (key, raw_char) = tty
                .read_event()
                .map_err(|e| format!("terminal read error: {e}"))?;
            match state.handle_input(key, raw_char, visible_rows) {
                FlakeUpdateTuiAction::Continue => {}
                FlakeUpdateTuiAction::Quit => return Ok(FlakeUpdateTuiOutcome::Quit),
                FlakeUpdateTuiAction::Apply(names) => {
                    return Ok(FlakeUpdateTuiOutcome::Apply(names));
                }
            }
        }
    }

    #[cfg(not(unix))]
    {
        print!("{}", format_input_diff_table(rows, true, false));
        Ok(FlakeUpdateTuiOutcome::FallbackNonTty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc_cmd::{DiscoveredRoot, RootClosureInput, RootOrigin, analyze_root_closures};
    use std::path::PathBuf;

    fn sample_gc_state(dry_run: bool) -> GcTuiState {
        let mut sizes = HashMap::new();
        sizes.insert("/nix/store/aaa-glibc".to_owned(), 200 * 1024 * 1024);
        sizes.insert("/nix/store/bbb-old-only".to_owned(), 500 * 1024 * 1024);
        sizes.insert("/nix/store/ccc-curr-only".to_owned(), 100 * 1024 * 1024);
        sizes.insert("/nix/store/ddd-shared-big".to_owned(), 900 * 1024 * 1024);

        let mk = |name: &str, health: RootHealth| DiscoveredRoot {
            display_path: PathBuf::from(name),
            prune_path: PathBuf::from(name),
            auto_link_path: None,
            store_path: Some(format!(
                "/nix/store/00000000000000000000000000000000-{name}"
            )),
            origin: RootOrigin::AutoGcRoot,
            health,
            age_secs: Some(10 * 86_400),
        };

        let inputs = vec![
            RootClosureInput {
                root: mk(
                    "/home/user/old-result",
                    RootHealth::Stale {
                        reason: "older than 30d".into(),
                    },
                ),
                closure_paths: vec![
                    "/nix/store/aaa-glibc".into(),
                    "/nix/store/bbb-old-only".into(),
                ],
            },
            RootClosureInput {
                root: mk("/nix/var/nix/profiles/system-42-link", RootHealth::Active),
                closure_paths: vec![
                    "/nix/store/aaa-glibc".into(),
                    "/nix/store/ccc-curr-only".into(),
                    "/nix/store/ddd-shared-big".into(),
                ],
            },
            RootClosureInput {
                root: mk(
                    "/tmp/broken-link",
                    RootHealth::Broken {
                        reason: "dangling symlink".into(),
                    },
                ),
                closure_paths: vec![],
            },
        ];

        let report = analyze_root_closures(inputs, &sizes);
        GcTuiState::new(&report, sizes, dry_run, false)
    }

    #[test]
    fn key_parser_handles_vim_arrows_and_controls() {
        assert_eq!(parse_key_bytes(b"j"), Key::Down);
        assert_eq!(parse_key_bytes(b"\x1b[B"), Key::Down);
        assert_eq!(parse_key_bytes(b"k"), Key::Up);
        assert_eq!(parse_key_bytes(b"\x1b[A"), Key::Up);
        assert_eq!(parse_key_bytes(b" "), Key::Space);
        assert_eq!(parse_key_bytes(b"s"), Key::ToggleSort);
        assert_eq!(parse_key_bytes(b"d"), Key::Delete);
        assert_eq!(parse_key_bytes(b"u"), Key::Unlink);
        assert_eq!(parse_key_bytes(b"f"), Key::Filter);
        assert_eq!(parse_key_bytes(b"/"), Key::Search);
        assert_eq!(parse_key_bytes(b"p"), Key::GroupByProject);
        assert_eq!(parse_key_bytes(b"\r"), Key::Enter);
        assert_eq!(parse_key_bytes(b"\x1b[C"), Key::Enter);
        assert_eq!(parse_key_bytes(b"\x7f"), Key::Back);
        assert_eq!(parse_key_bytes(b"h"), Key::Back);
        assert_eq!(parse_key_bytes(b"\x1b[D"), Key::Back);
        assert_eq!(parse_key_bytes(b"q"), Key::Quit);
        assert_eq!(parse_key_bytes(b"\x1b"), Key::Quit);
    }

    #[test]
    fn gc_tui_navigation_marking_sorting_prune_and_snapshot() {
        let mut state = sample_gc_state(false);
        assert_eq!(state.roots.len(), 3);
        assert_eq!(state.sort_mode, GcSortMode::UniqueBytes);

        // Initial sort by unique bytes: system-42-link (1000 MiB) > old-result (500 MiB) > broken-link (0)
        assert_eq!(state.rows[0].label, "/nix/var/nix/profiles/system-42-link");
        assert_eq!(state.rows[1].label, "/home/user/old-result");
        assert_eq!(state.rows[2].label, "/tmp/broken-link");

        // Navigate down to stale old-result and mark it with Space (cursor auto-advances to broken-link)
        assert_eq!(state.handle_key(Key::Down, 10), GcTuiAction::Continue);
        assert_eq!(state.cursor, 1);
        assert_eq!(state.handle_key(Key::Space, 10), GcTuiAction::Continue);
        assert_eq!(state.marked.len(), 1);
        assert_eq!(state.cursor, 2);

        // Mark broken-link too
        assert_eq!(state.handle_key(Key::Space, 10), GcTuiAction::Continue);
        assert_eq!(state.marked.len(), 2);

        // Combined reclaimable is 500 MiB (bbb-old-only) across 1 store path
        let (reclaim_bytes, reclaim_paths) = state.marked_reclaimable();
        assert_eq!(reclaim_bytes, 500 * 1024 * 1024);
        assert_eq!(reclaim_paths, 1);

        // Toggle sort to TotalBytes and verify status message + render snapshot (including AGE column)
        assert_eq!(state.handle_key(Key::ToggleSort, 10), GcTuiAction::Continue);
        assert_eq!(state.sort_mode, GcSortMode::TotalBytes);

        let snap = state.render(110, 20, false);
        assert!(snap.contains("jix gc --tui"), "snapshot:\n{snap}");
        assert!(snap.contains("sort: total"), "snapshot:\n{snap}");
        assert!(snap.contains("AGE"), "snapshot:\n{snap}");
        assert!(snap.contains("10d"), "snapshot:\n{snap}");
        assert!(snap.contains("Marked: 2 root(s)"), "snapshot:\n{snap}");
        assert!(snap.contains("500.0 MiB"), "snapshot:\n{snap}");
        assert!(snap.contains("alive"), "snapshot:\n{snap}");
        assert!(snap.contains("stale"), "snapshot:\n{snap}");
        assert!(snap.contains("broken"), "snapshot:\n{snap}");
        assert!(snap.contains("[x]"), "snapshot:\n{snap}");

        // Press 'u' to unlink-only (no GC) and confirm with 'y'
        assert_eq!(state.handle_key(Key::Unlink, 10), GcTuiAction::Continue);
        assert_eq!(state.confirm_mode, Some(GcConfirmMode::UnlinkOnly));
        let unlink_snap = state.render(110, 20, false);
        assert!(
            unlink_snap.contains("Unlink 2 marked root(s) WITHOUT running GC"),
            "unlink confirm:\n{unlink_snap}"
        );
        match state.handle_key(Key::ConfirmYes, 10) {
            GcTuiAction::Prune { indices, run_gc } => {
                assert_eq!(indices.len(), 2);
                assert!(!run_gc);
            }
            other => panic!("expected Prune unlink-only, got {other:?}"),
        }

        // Press 'd' to enter PruneAndGc confirmation, 'n' to cancel, then 'd' + 'y' to confirm prune + GC
        assert_eq!(state.handle_key(Key::Delete, 10), GcTuiAction::Continue);
        assert_eq!(state.confirm_mode, Some(GcConfirmMode::PruneAndGc));
        let confirm_snap = state.render(110, 20, false);
        assert!(
            confirm_snap.contains("CONFIRM: Prune 2 marked root(s) + run GC"),
            "confirm:\n{confirm_snap}"
        );
        assert_eq!(state.handle_key(Key::ConfirmNo, 10), GcTuiAction::Continue);
        assert_eq!(state.confirm_mode, None);

        assert_eq!(state.handle_key(Key::Delete, 10), GcTuiAction::Continue);
        match state.handle_key(Key::ConfirmYes, 10) {
            GcTuiAction::Prune { indices, run_gc } => {
                assert_eq!(indices.len(), 2);
                assert!(run_gc);
            }
            other => panic!("expected Prune+GC, got {other:?}"),
        }

        // Dry-run badge check
        let dry_state = sample_gc_state(true);
        let dry_snap = dry_state.render(110, 20, false);
        assert!(dry_snap.contains("[DRY-RUN]"), "dry snapshot:\n{dry_snap}");
    }

    #[test]
    fn gc_tui_filter_search_and_project_grouping() {
        let mut sizes = HashMap::new();
        sizes.insert("/nix/store/aaa-shared".to_owned(), 100 * 1024 * 1024);
        sizes.insert("/nix/store/bbb-proj-shared".to_owned(), 400 * 1024 * 1024);
        sizes.insert("/nix/store/ccc-proj-r1".to_owned(), 50 * 1024 * 1024);
        sizes.insert("/nix/store/ddd-proj-r2".to_owned(), 25 * 1024 * 1024);
        sizes.insert("/nix/store/eee-sys".to_owned(), 200 * 1024 * 1024);

        let inputs = vec![
            RootClosureInput {
                root: DiscoveredRoot {
                    display_path: PathBuf::from(
                        "/home/jacobi/dev/old-ops/.direnv/jix-gcroots/env-0",
                    ),
                    prune_path: PathBuf::from("/home/jacobi/dev/old-ops/.direnv/jix-gcroots/env-0"),
                    auto_link_path: None,
                    store_path: Some("/nix/store/ccc-proj-r1".into()),
                    origin: RootOrigin::DirenvJixRoot,
                    health: RootHealth::Stale {
                        reason: "45d old".into(),
                    },
                    age_secs: Some(45 * 86_400),
                },
                closure_paths: vec![
                    "/nix/store/aaa-shared".into(),
                    "/nix/store/bbb-proj-shared".into(),
                    "/nix/store/ccc-proj-r1".into(),
                ],
            },
            RootClosureInput {
                root: DiscoveredRoot {
                    display_path: PathBuf::from("/home/jacobi/dev/old-ops/result"),
                    prune_path: PathBuf::from("/home/jacobi/dev/old-ops/result"),
                    auto_link_path: Some(PathBuf::from("/nix/var/nix/gcroots/auto/hash1")),
                    store_path: Some("/nix/store/ddd-proj-r2".into()),
                    origin: RootOrigin::AutoGcRoot,
                    health: RootHealth::Active,
                    age_secs: Some(5 * 86_400),
                },
                closure_paths: vec![
                    "/nix/store/aaa-shared".into(),
                    "/nix/store/bbb-proj-shared".into(),
                    "/nix/store/ddd-proj-r2".into(),
                ],
            },
            RootClosureInput {
                root: DiscoveredRoot {
                    display_path: PathBuf::from("/nix/var/nix/profiles/system-99-link"),
                    prune_path: PathBuf::from("/nix/var/nix/profiles/system-99-link"),
                    auto_link_path: None,
                    store_path: Some("/nix/store/eee-sys".into()),
                    origin: RootOrigin::ProfileGeneration {
                        profile: "system".into(),
                        generation: 99,
                        is_current: true,
                    },
                    health: RootHealth::Active,
                    age_secs: Some(2 * 86_400),
                },
                closure_paths: vec!["/nix/store/aaa-shared".into(), "/nix/store/eee-sys".into()],
            },
        ];

        let report = analyze_root_closures(inputs, &sizes);
        let mut state = GcTuiState::new(&report, sizes, false, false);
        assert_eq!(state.rows.len(), 3);

        // Toggle project grouping (`p`): both old-ops roots collapse into one row whose combined
        // unique reclaimable bytes include `bbb-proj-shared` (400 + 50 + 25 = 475 MiB)!
        assert_eq!(
            state.handle_key(Key::GroupByProject, 10),
            GcTuiAction::Continue
        );
        assert!(state.group_by_project);
        assert_eq!(state.rows.len(), 2);
        assert_eq!(state.rows[0].label, "/home/jacobi/dev/old-ops/ (2 roots)");
        assert_eq!(state.rows[0].unique_bytes, 475 * 1024 * 1024);
        assert_eq!(state.rows[0].age_days, Some(45));

        // Pressing Space marks both underlying roots in one keypress
        assert_eq!(state.handle_key(Key::Space, 10), GcTuiAction::Continue);
        assert_eq!(state.marked.len(), 2);
        let (reclaim, paths) = state.marked_reclaimable();
        assert_eq!(reclaim, 475 * 1024 * 1024);
        assert_eq!(paths, 3);

        // Filter toggle (`f`): Projects hides profile generation; StaleOrBroken keeps only stale root
        assert_eq!(state.handle_key(Key::Filter, 10), GcTuiAction::Continue);
        assert_eq!(state.filter_mode, GcFilterMode::Projects);
        assert_eq!(state.rows.len(), 1);
        assert!(state.rows[0].label.contains("old-ops"));

        assert_eq!(state.handle_key(Key::Filter, 10), GcTuiAction::Continue);
        assert_eq!(state.filter_mode, GcFilterMode::StaleOrBroken);
        assert_eq!(state.rows.len(), 1);

        // Reset filter to All, switch back to flat, test `/` live search
        assert_eq!(state.handle_key(Key::Filter, 10), GcTuiAction::Continue);
        assert_eq!(state.filter_mode, GcFilterMode::All);
        assert_eq!(
            state.handle_key(Key::GroupByProject, 10),
            GcTuiAction::Continue
        );
        assert_eq!(state.rows.len(), 3);

        // Enter search mode and type "ops" (including letters that are shortcuts in normal mode!)
        assert_eq!(
            state.handle_input(Key::Search, Some('/'), 10),
            GcTuiAction::Continue
        );
        assert!(state.search_mode);
        for ch in ['o', 'p', 's'] {
            state.handle_input(parse_key_bytes(&[ch as u8]), Some(ch), 10);
        }
        assert_eq!(state.search_query, "ops");
        assert_eq!(state.rows.len(), 2);

        // Backspace removes 's', then Enter applies search
        state.handle_input(Key::Back, None, 10);
        assert_eq!(state.search_query, "op");
        state.handle_input(Key::Enter, None, 10);
        assert!(!state.search_mode);
        assert_eq!(state.rows.len(), 2);

        // Esc in normal mode clears active search before quitting
        assert_eq!(
            state.handle_input(Key::Quit, None, 10),
            GcTuiAction::Continue
        );
        assert!(state.search_query.is_empty());
        assert_eq!(state.rows.len(), 3);
    }

    #[test]
    fn bloat_tui_drill_down_and_breadcrumb_navigation() {
        let p_root = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-myapp-1.0".to_owned();
        let p_mid = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-openssl-3.3".to_owned();
        let p_leaf = "/nix/store/cccccccccccccccccccccccccccccccc-glibc-2.40".to_owned();

        let mut nodes = HashMap::new();
        nodes.insert(
            p_root.clone(),
            BloatNode {
                store_path: p_root.clone(),
                name: "myapp-1.0".to_owned(),
                nar_size: 2 * 1024 * 1024,
                closure_size: 0,
                source: "local",
                references: vec![p_root.clone(), p_mid.clone(), p_leaf.clone()],
            },
        );
        nodes.insert(
            p_mid.clone(),
            BloatNode {
                store_path: p_mid.clone(),
                name: "openssl-3.3".to_owned(),
                nar_size: 12 * 1024 * 1024,
                closure_size: 0,
                source: "local",
                references: vec![p_leaf.clone()],
            },
        );
        nodes.insert(
            p_leaf.clone(),
            BloatNode {
                store_path: p_leaf.clone(),
                name: "glibc-2.40".to_owned(),
                nar_size: 30 * 1024 * 1024,
                closure_size: 0,
                source: "local",
                references: vec![],
            },
        );

        let graph = BloatGraph {
            root_label: "myapp-1.0".to_owned(),
            total_bytes: 44 * 1024 * 1024,
            nodes,
            top_level: vec![p_root.clone(), p_mid.clone(), p_leaf.clone()],
        };

        let mut state = BloatTuiState::new(graph);
        assert_eq!(state.breadcrumbs(), vec!["myapp-1.0"]);
        // Sorted descending by SelfSize: glibc (30M), openssl (12M), myapp (2M)
        assert_eq!(state.selected_store_path(), Some(p_leaf.as_str()));

        // Pressing Enter on leaf glibc shows status message without pushing frame
        assert_eq!(state.handle_key(Key::Enter, 10), BloatTuiAction::Continue);
        assert_eq!(state.stack.len(), 1);
        assert!(
            state
                .status_message
                .as_deref()
                .unwrap_or("")
                .contains("leaf store path")
        );

        // Move down to openssl-3.3 and drill in
        assert_eq!(state.handle_key(Key::Down, 10), BloatTuiAction::Continue);
        assert_eq!(state.selected_store_path(), Some(p_mid.as_str()));
        assert_eq!(state.handle_key(Key::Enter, 10), BloatTuiAction::Continue);
        assert_eq!(state.stack.len(), 2);
        assert_eq!(state.breadcrumbs(), vec!["myapp-1.0", "openssl-3.3"]);
        assert_eq!(state.current_frame().items, vec![p_leaf.clone()]);

        let drill_snap = state.render(100, 20, false);
        assert!(
            drill_snap.contains("myapp-1.0 > openssl-3.3"),
            "drill snapshot:\n{drill_snap}"
        );
        assert!(
            drill_snap.contains("glibc-2.40"),
            "drill snapshot:\n{drill_snap}"
        );

        // Backspace / h returns to root frame with cursor preserved on openssl-3.3
        assert_eq!(state.handle_key(Key::Back, 10), BloatTuiAction::Continue);
        assert_eq!(state.stack.len(), 1);
        assert_eq!(state.selected_store_path(), Some(p_mid.as_str()));

        // Toggle sort to ClosureSize: myapp (44M) > openssl (42M) > glibc (30M)
        assert_eq!(
            state.handle_key(Key::ToggleSort, 10),
            BloatTuiAction::Continue
        );
        assert_eq!(state.sort_mode, BloatSortMode::ClosureSize);
        assert_eq!(state.current_frame().items[0], p_root);

        // Quit returns Quit
        assert_eq!(state.handle_key(Key::Quit, 10), BloatTuiAction::Quit);
    }

    #[test]
    fn flake_update_tui_preselects_outdated_toggles_and_applies() {
        let rows = vec![
            InputDiffRow {
                name: "nixpkgs".into(),
                kind: "github".into(),
                old_rev: Some("1111111aaaa".into()),
                new_rev: Some("2222222bbbb".into()),
                old_last_modified: Some(1_700_000_000),
                new_last_modified: Some(1_700_172_800),
                status: InputChangeStatus::Updated,
                uploaded_to_store: false,
                summary: Some("staging-next merge".into()),
            },
            InputDiffRow {
                name: "flake-utils".into(),
                kind: "github".into(),
                old_rev: Some("aaaaaaa1111".into()),
                new_rev: Some("aaaaaaa1111".into()),
                old_last_modified: Some(1_700_000_000),
                new_last_modified: Some(1_700_000_000),
                status: InputChangeStatus::UpToDate,
                uploaded_to_store: false,
                summary: Some("ci: bump".into()),
            },
        ];

        let mut state = FlakeUpdateTuiState::new(rows);
        // Only outdated nixpkgs is pre-selected
        assert_eq!(state.selected.len(), 1);
        assert!(state.selected.contains(&0));

        let snap = state.render(100, 18, false);
        assert!(snap.contains("jix flake update -i"), "{snap}");
        assert!(snap.contains("staging-next merge"), "{snap}");
        assert!(snap.contains("outdated"), "{snap}");
        assert!(snap.contains("up-to-date"), "{snap}");

        // Clear all with `n`, then select all outdated with `a`, then Enter applies `nixpkgs`
        assert_eq!(
            state.handle_input(Key::ConfirmNo, Some('n'), 10),
            FlakeUpdateTuiAction::Continue
        );
        assert!(state.selected.is_empty());
        assert_eq!(
            state.handle_input(Key::Unknown, Some('a'), 10),
            FlakeUpdateTuiAction::Continue
        );
        assert_eq!(
            state.handle_input(Key::Enter, None, 10),
            FlakeUpdateTuiAction::Apply(vec!["nixpkgs".to_owned()])
        );
    }

    #[test]
    fn bloat_tui_why_depends_reverse_refs_and_search() {
        let mut nodes = HashMap::new();
        nodes.insert(
            "/nix/store/aaaa-app".into(),
            BloatNode {
                store_path: "/nix/store/aaaa-app".into(),
                name: "app".into(),
                nar_size: 100,
                closure_size: 0,
                references: vec!["/nix/store/bbbb-mid".into()],
                source: "local",
            },
        );
        nodes.insert(
            "/nix/store/bbbb-mid".into(),
            BloatNode {
                store_path: "/nix/store/bbbb-mid".into(),
                name: "mid-lib".into(),
                nar_size: 500,
                closure_size: 0,
                references: vec!["/nix/store/cccc-huge".into()],
                source: "local",
            },
        );
        nodes.insert(
            "/nix/store/cccc-huge".into(),
            BloatNode {
                store_path: "/nix/store/cccc-huge".into(),
                name: "huge-llvm".into(),
                nar_size: 9000,
                closure_size: 0,
                references: vec![],
                source: "local",
            },
        );
        let graph = BloatGraph {
            root_label: "app".into(),
            total_bytes: 9600,
            top_level: vec![
                "/nix/store/aaaa-app".into(),
                "/nix/store/bbbb-mid".into(),
                "/nix/store/cccc-huge".into(),
            ],
            nodes,
        };
        let mut state = BloatTuiState::new(graph);
        // Biggest by self size is huge-llvm (cursor 0)
        assert_eq!(state.selected_store_path(), Some("/nix/store/cccc-huge"));
        // Toggle `w` why-depends chain -> should render app -> mid-lib -> huge-llvm
        state.handle_key(Key::Why, 10);
        let frame = state.render(100, 20, false);
        assert!(frame.contains("app → mid-lib → huge-llvm"), "{frame}");

        // Press `r` reverse refs on huge-llvm -> should drill into `← huge-llvm` containing mid-lib
        state.handle_key(Key::ReverseRefs, 10);
        assert_eq!(state.selected_store_path(), Some("/nix/store/bbbb-mid"));
        assert!(state.breadcrumbs().last().unwrap().contains("← huge-llvm"));
        state.handle_key(Key::Back, 10);

        // Live `/` search for "mid"
        state.handle_event(Key::Search, Some('/'), 10);
        for c in "mid".chars() {
            state.handle_event(Key::Unknown, Some(c), 10);
        }
        state.handle_event(Key::Enter, None, 10);
        assert_eq!(state.visible_items(), vec!["/nix/store/bbbb-mid"]);
    }

    #[test]
    fn options_tui_search_preview_and_actions() {
        let items = vec![
            crate::options_cmd::OptionMatch {
                path: "services.caddy.enable".into(),
                type_desc: "boolean".into(),
                default_text: Some("false".into()),
                current_value: Some("true".into()),
                description: "Whether to enable Caddy web server.".into(),
                declarations: vec!["/nix/store/xxx/caddy.nix".into()],
                position: Some("/nix/store/xxx/caddy.nix:42".into()),
            },
            crate::options_cmd::OptionMatch {
                path: "boot.loader.grub.enable".into(),
                type_desc: "boolean".into(),
                default_text: Some("false".into()),
                current_value: Some("true".into()),
                description: "Enable GRUB bootloader.".into(),
                declarations: vec!["/nix/store/xxx/grub.nix".into()],
                position: Some("/nix/store/xxx/grub.nix:10".into()),
            },
        ];
        let mut st = OptionsTuiState::new(".#voyager".into(), items, String::new());
        let frame = st.render(100, 22, false);
        assert!(frame.contains("jix options --tui"), "{frame}");
        assert!(frame.contains("services.caddy.enable"), "{frame}");
        assert!(frame.contains("Whether to enable Caddy"), "{frame}");

        // Search for "grub"
        st.handle_event(Key::Search, Some('/'), 10);
        for c in "grub".chars() {
            st.handle_event(Key::Unknown, Some(c), 10);
        }
        st.handle_event(Key::Enter, None, 10);
        assert_eq!(st.visible_indices(), vec![1]);
        assert_eq!(
            st.handle_event(Key::Edit, Some('e'), 10),
            OptionsTuiAction::EditSelected(st.items[1].clone())
        );
        assert_eq!(
            st.handle_event(Key::Enter, None, 10),
            OptionsTuiAction::PrintSelected(st.items[1].clone())
        );
    }
}
