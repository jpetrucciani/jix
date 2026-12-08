//! Interactive `ncdu`-style raw-terminal ANSI TUI for `jix gc --tui` and `jix size --tui` / `jix bloat --tui`.
//!
//! - Zero new external dependencies (`nix::sys::termios` on Unix, `#![forbid(unsafe_code)]`).
//! - Graceful non-TTY fallback printing the standard report table.
//! - Pure deterministic state machines (`GcTuiState`, `BloatTuiState`) and pure renderers so
//!   navigation, marking, sorting, pruning confirmation, and reference drill-down are fully unit-tested.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::{self, IsTerminal};

use crate::closure_diff::format_bytes_human;
use crate::gc_cmd::{
    GcReport, GcRootAnalysis, RootHealth, compute_combined_reclaimable_bytes, format_gc_report,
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
mod raw_tty {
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
            let mut stdout = io::stdout();
            stdout.write_all(b"\x1b[H\x1b[2J")?;
            let mut first = true;
            for line in frame.split('\n') {
                if !first {
                    stdout.write_all(b"\r\n")?;
                }
                first = false;
                stdout.write_all(line.as_bytes())?;
            }
            stdout.flush()
        }

        pub fn read_key(&self) -> io::Result<Key> {
            let stdin = io::stdin();
            let mut handle = stdin.lock();
            let mut buf = [0u8; 8];
            let n = handle.read(&mut buf[..1])?;
            if n == 0 {
                return Ok(Key::Quit);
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
                return Ok(parse_key_bytes(&buf[..1 + extra]));
            }
            Ok(parse_key_bytes(&buf[..1]))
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

fn render_bar(value: u64, max_value: u64, width: usize) -> String {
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

fn truncate_chars(s: &str, max_chars: usize) -> String {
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GcTuiAction {
    Continue,
    Quit,
    /// User confirmed pruning the given root indices (indices into `GcReport.roots`).
    Prune(Vec<usize>),
}

/// Interactive state machine for `jix gc --tui`.
#[derive(Clone, Debug)]
pub struct GcTuiState {
    pub roots: Vec<GcRootAnalysis>,
    pub path_sizes: HashMap<String, u64>,
    pub total_unique_store_bytes: u64,
    pub total_unique_store_paths: usize,
    pub order: Vec<usize>,
    pub sort_mode: GcSortMode,
    pub cursor: usize,
    pub scroll: usize,
    pub marked: HashSet<usize>,
    pub confirming_prune: bool,
    pub dry_run: bool,
    pub status_message: Option<String>,
}

impl GcTuiState {
    pub fn new(report: &GcReport, path_sizes: HashMap<String, u64>, dry_run: bool) -> Self {
        let order: Vec<usize> = (0..report.roots.len()).collect();
        let mut state = Self {
            roots: report.roots.clone(),
            path_sizes,
            total_unique_store_bytes: report.total_unique_store_bytes,
            total_unique_store_paths: report.total_unique_store_paths,
            order,
            sort_mode: GcSortMode::UniqueBytes,
            cursor: 0,
            scroll: 0,
            marked: HashSet::new(),
            confirming_prune: false,
            dry_run,
            status_message: None,
        };
        state.resort();
        state
    }

    pub fn resort(&mut self) {
        let selected_root = self.selected_root_index();
        let mode = self.sort_mode;
        let roots = &self.roots;
        self.order.sort_by(|&a, &b| {
            let ra = &roots[a];
            let rb = &roots[b];
            match mode {
                GcSortMode::UniqueBytes => rb
                    .unique_bytes
                    .cmp(&ra.unique_bytes)
                    .then_with(|| rb.total_bytes.cmp(&ra.total_bytes))
                    .then_with(|| ra.display_path.cmp(&rb.display_path)),
                GcSortMode::TotalBytes => rb
                    .total_bytes
                    .cmp(&ra.total_bytes)
                    .then_with(|| rb.unique_bytes.cmp(&ra.unique_bytes))
                    .then_with(|| ra.display_path.cmp(&rb.display_path)),
            }
        });
        if let Some(root_idx) = selected_root
            && let Some(new_pos) = self.order.iter().position(|&idx| idx == root_idx)
        {
            self.cursor = new_pos;
        } else if !self.order.is_empty() {
            self.cursor = self.cursor.min(self.order.len() - 1);
        } else {
            self.cursor = 0;
        }
    }

    pub fn selected_root_index(&self) -> Option<usize> {
        self.order.get(self.cursor).copied()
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

    pub fn handle_key(&mut self, key: Key, visible_rows: usize) -> GcTuiAction {
        if self.confirming_prune {
            match key {
                Key::ConfirmYes | Key::Enter => {
                    self.confirming_prune = false;
                    let mut indices: Vec<usize> = self.marked.iter().copied().collect();
                    indices.sort_unstable();
                    return GcTuiAction::Prune(indices);
                }
                Key::ConfirmNo | Key::Quit | Key::Back => {
                    self.confirming_prune = false;
                    self.status_message = Some("Prune cancelled.".to_owned());
                    return GcTuiAction::Continue;
                }
                _ => return GcTuiAction::Continue,
            }
        }

        self.status_message = None;
        let len = self.order.len();
        let page = visible_rows.max(1);

        match key {
            Key::Quit => return GcTuiAction::Quit,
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
                if let Some(root_idx) = self.selected_root_index() {
                    if !self.marked.remove(&root_idx) {
                        self.marked.insert(root_idx);
                    }
                    if self.cursor + 1 < len {
                        self.cursor += 1;
                        self.adjust_scroll(page);
                    }
                }
            }
            Key::ToggleSort => {
                self.sort_mode = self.sort_mode.toggle();
                self.resort();
                self.adjust_scroll(page);
                self.status_message = Some(format!(
                    "Sorted by {} bytes (descending)",
                    self.sort_mode.label()
                ));
            }
            Key::Delete => {
                if self.marked.is_empty() {
                    self.status_message =
                        Some("No roots marked — press Space to mark roots first.".to_owned());
                } else {
                    self.confirming_prune = true;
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

        let w = width.max(60);
        let visible_rows = height.saturating_sub(7).max(1);
        let (reclaim_bytes, reclaim_paths) = self.marked_reclaimable();

        let mut out = String::new();
        let mode_badge = if self.dry_run { " [DRY-RUN]" } else { "" };
        let _ = writeln!(
            out,
            "{bold}jix gc --tui{mode_badge}{reset}  |  roots: {}  |  store union: {} ({} paths)  |  sort: {cyan}{}{reset}",
            self.roots.len(),
            format_bytes_human(self.total_unique_store_bytes),
            self.total_unique_store_paths,
            self.sort_mode.label(),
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
            "{bold}  MK  {:^14}  {:>6}  {:>10}  {:>10}  {:<6}  ROOT{reset}",
            "USAGE", "PCT", "UNIQUE", "CLOSURE", "STATUS"
        );
        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));

        let bar_width = 14usize;
        let max_metric = self
            .roots
            .iter()
            .map(|r| match self.sort_mode {
                GcSortMode::UniqueBytes => r.unique_bytes,
                GcSortMode::TotalBytes => r.total_bytes,
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let denom_bytes = self.total_unique_store_bytes.max(max_metric).max(1);

        // Columns before ROOT: 2 (cursor) + 3 ([x]) + 2 + 14 (bar) + 2 + 6 (pct) + 2 + 10 (uniq) + 2 + 10 (tot) + 2 + 6 (status) + 2 = 63
        let path_col_width = w.saturating_sub(63).max(16);

        if self.order.is_empty() {
            let _ = writeln!(out, "  (no GC roots discovered)");
        } else {
            let start = self.scroll.min(self.order.len().saturating_sub(1));
            let end = (start + visible_rows).min(self.order.len());
            for (pos, &root_idx) in self.order[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let r = &self.roots[root_idx];
                let is_selected = row_idx == self.cursor;
                let is_marked = self.marked.contains(&root_idx);
                let metric = match self.sort_mode {
                    GcSortMode::UniqueBytes => r.unique_bytes,
                    GcSortMode::TotalBytes => r.total_bytes,
                };
                let pct = (metric as f64 / denom_bytes as f64) * 100.0;
                let bar = render_bar(metric, max_metric, bar_width);
                let status = health_status_label(&r.health);
                let st_col = if is_selected {
                    ""
                } else {
                    match r.health {
                        RootHealth::Active => green,
                        RootHealth::Stale { .. } => yellow,
                        RootHealth::Broken { .. } => red,
                    }
                };
                let st_end = if is_selected { "" } else { reset };
                let mark_str = if is_marked { "[x]" } else { "[ ]" };
                let pointer = if is_selected { ">" } else { " " };
                let path_display = truncate_chars(&r.display_path, path_col_width);

                if is_selected {
                    let _ = writeln!(
                        out,
                        "{rev}{pointer} {mark_str} {bar}  {:>5.1}%  {:>10}  {:>10}  {:<6}  {path_display}{reset}",
                        pct,
                        format_bytes_human(r.unique_bytes),
                        format_bytes_human(r.total_bytes),
                        status,
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pointer} {mark_str} {bar}  {:>5.1}%  {cyan}{:>10}{reset}  {:>10}  {st_col}{:<6}{st_end}  {path_display}",
                        pct,
                        format_bytes_human(r.unique_bytes),
                        format_bytes_human(r.total_bytes),
                        status,
                    );
                }
            }
        }

        let _ = writeln!(out, "{dim}{}{reset}", "─".repeat(w.min(120)));
        if self.confirming_prune {
            let verb = if self.dry_run {
                "Dry-run preview prune"
            } else {
                "Prune"
            };
            let _ = writeln!(
                out,
                "{bold}{yellow}CONFIRM: {verb} {} marked root(s) (reclaim ~{} / {} paths)? [y/Enter = confirm, n/Esc = cancel]{reset}",
                self.marked.len(),
                format_bytes_human(reclaim_bytes),
                reclaim_paths
            );
        } else if let Some(ref msg) = self.status_message {
            let _ = writeln!(out, "{yellow}{msg}{reset}");
        } else if let Some(idx) = self.selected_root_index() {
            let r = &self.roots[idx];
            let reason = match &r.health {
                RootHealth::Active => "alive".to_owned(),
                RootHealth::Stale { reason } => format!("stale: {reason}"),
                RootHealth::Broken { reason } => format!("broken: {reason}"),
            };
            let _ = writeln!(
                out,
                "{dim}Selected: {} ({}, {} closure paths, {} unique){reset}",
                truncate_chars(&r.display_path, w.saturating_sub(42).max(16)),
                reason,
                r.closure_path_count,
                r.unique_path_count,
            );
        } else {
            let _ = writeln!(out);
        }

        let _ = write!(
            out,
            "{dim}Keys: j/k/↑↓ move  Space mark  s sort (unique/total)  d prune marked  q/Esc quit{reset}"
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
    /// User confirmed pruning the returned root indices (into `report.roots`).
    PruneIndices(Vec<usize>),
}

/// Run the interactive GC root TUI (`jix gc --tui`), falling back gracefully to printing
/// the standard table when stdin or stdout is not a TTY.
pub fn run_gc_tui(
    report: &GcReport,
    path_sizes: HashMap<String, u64>,
    dry_run: bool,
) -> Result<GcTuiOutcome, String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        print!("{}", format_gc_report(report, false));
        return Ok(GcTuiOutcome::FallbackNonTty);
    }

    #[cfg(unix)]
    {
        let tty = raw_tty::RawTerminal::enter()?;
        let mut state = GcTuiState::new(report, path_sizes, dry_run);
        loop {
            let (w, h) = detect_term_size();
            let visible_rows = h.saturating_sub(7).max(1);
            state.adjust_scroll(visible_rows);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let key = tty
                .read_key()
                .map_err(|e| format!("terminal read error: {e}"))?;
            match state.handle_key(key, visible_rows) {
                GcTuiAction::Continue => {}
                GcTuiAction::Quit => return Ok(GcTuiOutcome::Quit),
                GcTuiAction::Prune(indices) => return Ok(GcTuiOutcome::PruneIndices(indices)),
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = (path_sizes, dry_run);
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

    pub fn selected_store_path(&self) -> Option<&str> {
        let frame = self.current_frame();
        frame.items.get(frame.cursor).map(String::as_str)
    }

    pub fn adjust_scroll(&mut self, visible_rows: usize) {
        let rows = visible_rows.max(1);
        let frame = self.current_frame_mut();
        if frame.cursor < frame.scroll {
            frame.scroll = frame.cursor;
        } else if frame.cursor >= frame.scroll + rows {
            frame.scroll = frame.cursor + 1 - rows;
        }
    }

    pub fn handle_key(&mut self, key: Key, visible_rows: usize) -> BloatTuiAction {
        self.status_message = None;
        let page = visible_rows.max(1);

        match key {
            Key::Quit => return BloatTuiAction::Quit,
            Key::Down => {
                let frame = self.current_frame_mut();
                if !frame.items.is_empty() && frame.cursor + 1 < frame.items.len() {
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
                if !frame.items.is_empty() {
                    frame.cursor = frame.items.len() - 1;
                }
                self.adjust_scroll(page);
            }
            Key::PageDown => {
                let frame = self.current_frame_mut();
                if !frame.items.is_empty() {
                    frame.cursor = (frame.cursor + page).min(frame.items.len() - 1);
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
        let visible_rows = height.saturating_sub(7).max(1);
        let frame = self.current_frame();
        let breadcrumb = self.breadcrumbs().join(" > ");

        let level_bytes: u64 = frame
            .items
            .iter()
            .filter_map(|p| self.graph.nodes.get(p))
            .map(|n| n.nar_size)
            .sum();
        let max_metric = frame
            .items
            .iter()
            .filter_map(|p| self.graph.nodes.get(p))
            .map(|n| match self.sort_mode {
                BloatSortMode::SelfSize => n.nar_size,
                BloatSortMode::ClosureSize => n.closure_size,
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let pct_denom = match self.sort_mode {
            BloatSortMode::SelfSize => {
                if self.stack.len() == 1 {
                    self.graph.total_bytes.max(1)
                } else {
                    level_bytes.max(1)
                }
            }
            BloatSortMode::ClosureSize => self.graph.total_bytes.max(max_metric).max(1),
        };

        let mut out = String::new();
        let _ = writeln!(
            out,
            "{bold}jix size --tui{reset}  |  total closure: {green}{}{reset} ({} paths)  |  sort: {cyan}{}{reset}",
            format_bytes_human(self.graph.total_bytes),
            self.graph.nodes.len(),
            self.sort_mode.label(),
        );
        let _ = writeln!(
            out,
            "Path: {cyan}{}{reset}  ({} items, self sum: {})",
            truncate_chars(&breadcrumb, w.saturating_sub(36).max(20)),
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

        if frame.items.is_empty() {
            let _ = writeln!(out, "  (empty)");
        } else {
            let start = frame.scroll.min(frame.items.len().saturating_sub(1));
            let end = (start + visible_rows).min(frame.items.len());
            for (pos, path) in frame.items[start..end].iter().enumerate() {
                let row_idx = start + pos;
                let Some(node) = self.graph.nodes.get(path) else {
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
        if let Some(ref msg) = self.status_message {
            let _ = writeln!(out, "{yellow}{msg}{reset}");
        } else if let Some(sel) = self.selected_store_path()
            && let Some(node) = self.graph.nodes.get(sel)
        {
            let _ = writeln!(
                out,
                "{dim}Selected: {} [{}]{reset}",
                truncate_chars(&node.store_path, w.saturating_sub(22).max(20)),
                node.source
            );
        } else {
            let _ = writeln!(out);
        }

        let _ = write!(
            out,
            "{dim}Keys: j/k/↑↓ move  Enter drill into refs  Backspace/h back  s sort (self/closure)  q/Esc quit{reset}"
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
            let visible_rows = h.saturating_sub(7).max(1);
            state.adjust_scroll(visible_rows);
            let frame = state.render(w, h, true);
            tty.draw(&frame)
                .map_err(|e| format!("terminal write error: {e}"))?;
            let key = tty
                .read_key()
                .map_err(|e| format!("terminal read error: {e}"))?;
            match state.handle_key(key, visible_rows) {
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
        GcTuiState::new(&report, sizes, dry_run)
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

        // Initial sort by unique bytes: old-result (500 MiB) > system-42-link (1000 MiB? wait ddd is unique too!)
        // Wait: ddd-shared-big is only referenced by system-42-link so system-42-link has 1000 MiB unique,
        // old-result has 500 MiB unique, broken-link has 0.
        assert_eq!(
            state.roots[state.order[0]].display_path,
            "/nix/var/nix/profiles/system-42-link"
        );
        assert_eq!(
            state.roots[state.order[1]].display_path,
            "/home/user/old-result"
        );
        assert_eq!(state.roots[state.order[2]].display_path, "/tmp/broken-link");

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

        // Toggle sort to TotalBytes and verify status message + render snapshot
        assert_eq!(state.handle_key(Key::ToggleSort, 10), GcTuiAction::Continue);
        assert_eq!(state.sort_mode, GcSortMode::TotalBytes);

        let snap = state.render(100, 20, false);
        assert!(snap.contains("jix gc --tui"), "snapshot:\n{snap}");
        assert!(snap.contains("sort: total"), "snapshot:\n{snap}");
        assert!(snap.contains("Marked: 2 root(s)"), "snapshot:\n{snap}");
        assert!(snap.contains("500.0 MiB"), "snapshot:\n{snap}");
        assert!(snap.contains("alive"), "snapshot:\n{snap}");
        assert!(snap.contains("stale"), "snapshot:\n{snap}");
        assert!(snap.contains("broken"), "snapshot:\n{snap}");
        assert!(snap.contains("[x]"), "snapshot:\n{snap}");

        // Press 'd' to enter confirmation, 'n' to cancel, then 'd' + 'y' to confirm prune
        assert_eq!(state.handle_key(Key::Delete, 10), GcTuiAction::Continue);
        assert!(state.confirming_prune);
        let confirm_snap = state.render(100, 20, false);
        assert!(
            confirm_snap.contains("CONFIRM: Prune 2 marked root(s)"),
            "confirm:\n{confirm_snap}"
        );
        assert_eq!(state.handle_key(Key::ConfirmNo, 10), GcTuiAction::Continue);
        assert!(!state.confirming_prune);

        assert_eq!(state.handle_key(Key::Delete, 10), GcTuiAction::Continue);
        match state.handle_key(Key::ConfirmYes, 10) {
            GcTuiAction::Prune(indices) => assert_eq!(indices.len(), 2),
            other => panic!("expected Prune, got {other:?}"),
        }

        // Dry-run badge check
        let dry_state = sample_gc_state(true);
        let dry_snap = dry_state.render(100, 20, false);
        assert!(dry_snap.contains("[DRY-RUN]"), "dry snapshot:\n{dry_snap}");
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
}
