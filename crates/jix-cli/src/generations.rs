//! NixOS & Home-Manager generation browser, closure differ, and rollback tool
//! (`jix generations [list|diff|rollback]`).
//!
//! - `jix generations [list]` (`--profile <path>`, `--home-manager`, `--json`): lists generations
//!   with generation number, UTC timestamp, NixOS/Home-Manager label, current marker (`*`), and
//!   resolved `/nix/store/...` path.
//! - `jix generations diff <genA> <genB>`: runs native `crate::closure_diff` between any two
//!   generations (supports numeric IDs plus `current` and `prev`).
//! - `jix generations rollback [genN] [--dry-run]`: switches cleanly back to the previous (or
//!   specified) generation.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::UNIX_EPOCH;

use jix_vm::JixConfig;
use serde::Serialize;

use crate::closure_diff::{
    diff_store_closures, format_closure_diff, format_closure_diff_json, parse_store_path_name,
};
use crate::gc_cmd::parse_profile_generation_name;
use crate::rebuild::{format_command, is_running_as_root};

pub const DEFAULT_SYSTEM_PROFILE: &str = "/nix/var/nix/profiles/system";

/// Kind of Nix profile being inspected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProfileKind {
    NixOsSystem,
    HomeManager,
    Generic,
}

/// One discovered profile generation entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GenerationEntry {
    pub number: u64,
    pub is_current: bool,
    pub timestamp_secs: Option<u64>,
    pub timestamp_utc: String,
    pub label: String,
    pub store_path: String,
    pub link_path: PathBuf,
}

/// Determine the profile path and `ProfileKind` from `--profile` / `--home-manager`.
pub fn resolve_profile_path(
    explicit_profile: Option<&Path>,
    home_manager: bool,
) -> (PathBuf, ProfileKind) {
    if let Some(p) = explicit_profile {
        let kind = classify_profile_path(p);
        return (p.to_path_buf(), kind);
    }
    if home_manager {
        return (default_home_manager_profile(), ProfileKind::HomeManager);
    }
    (
        PathBuf::from(DEFAULT_SYSTEM_PROFILE),
        ProfileKind::NixOsSystem,
    )
}

fn classify_profile_path(path: &Path) -> ProfileKind {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    if fname == "system" {
        ProfileKind::NixOsSystem
    } else if fname.contains("home-manager") {
        ProfileKind::HomeManager
    } else {
        ProfileKind::Generic
    }
}

/// Locate the standard Home-Manager profile path (`~/.local/state/nix/profiles/home-manager`,
/// falling back to `/nix/var/nix/profiles/per-user/$USER/home-manager`).
pub fn default_home_manager_profile() -> PathBuf {
    if let Ok(state_home) = std::env::var("XDG_STATE_HOME")
        && !state_home.trim().is_empty()
    {
        let p = PathBuf::from(state_home).join("nix/profiles/home-manager");
        if p.symlink_metadata().is_ok() || p.parent().is_some_and(Path::is_dir) {
            return p;
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let xdg = PathBuf::from(&home).join(".local/state/nix/profiles/home-manager");
        if xdg.symlink_metadata().is_ok() {
            return xdg;
        }
        if let Ok(user) = std::env::var("USER") {
            let legacy = PathBuf::from(format!(
                "/nix/var/nix/profiles/per-user/{user}/home-manager"
            ));
            if legacy.symlink_metadata().is_ok() {
                return legacy;
            }
        }
        return xdg;
    }
    PathBuf::from("/nix/var/nix/profiles/home-manager")
}

/// Format Unix epoch seconds as `YYYY-MM-DD HH:MM:SS` UTC (pure Rust, Howard Hinnant's algorithm).
pub fn format_utc_timestamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}")
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

/// Detect a human-readable NixOS / Home-Manager / package label for a generation store path.
pub fn detect_generation_label(store_path: &str, kind: ProfileKind) -> String {
    let sp = Path::new(store_path);
    if kind == ProfileKind::NixOsSystem {
        let mut parts = Vec::new();
        if let Ok(ver) = std::fs::read_to_string(sp.join("nixos-version")) {
            let v = ver.trim();
            if !v.is_empty() {
                parts.push(format!("NixOS {v}"));
            }
        }
        if let Ok(cfg_name) = std::fs::read_to_string(sp.join("configuration-name")) {
            let c = cfg_name.trim();
            if !c.is_empty() {
                parts.push(format!("({c})"));
            }
        }
        if !parts.is_empty() {
            return parts.join(" ");
        }
        if let Ok(ver) = std::fs::read_to_string(sp.join("darwin-version")) {
            let v = ver.trim();
            if !v.is_empty() {
                return format!("nix-darwin {v}");
            }
        }
    } else if kind == ProfileKind::HomeManager {
        if let Ok(ver) = std::fs::read_to_string(sp.join("hm-version")) {
            let v = ver.trim();
            if !v.is_empty() {
                return format!("Home Manager {v}");
            }
        }
        return "Home Manager".to_owned();
    }

    let (pname, ver) = parse_store_path_name(store_path);
    if ver.is_empty() {
        pname
    } else {
        format!("{pname}-{ver}")
    }
}

/// Scan a Nix profile path (e.g. `/nix/var/nix/profiles/system`) for all `<profile>-<N>-link`
/// generations, sorted descending by generation number (newest first).
pub fn list_profile_generations(
    profile_path: &Path,
    kind: ProfileKind,
) -> Result<Vec<GenerationEntry>, String> {
    let dir = profile_path.parent().ok_or_else(|| {
        format!(
            "profile path '{}' has no parent directory",
            profile_path.display()
        )
    })?;
    let profile_name = profile_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid profile path '{}'", profile_path.display()))?;

    if !dir.is_dir() {
        return Err(format!(
            "profiles directory '{}' does not exist",
            dir.display()
        ));
    }

    // Determine which `<profile>-<N>-link` the active `<profile>` symlink points to.
    let current_gen: Option<u64> = std::fs::read_link(profile_path)
        .ok()
        .and_then(|target| {
            target
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(parse_profile_generation_name)
        })
        .filter(|(p, _)| p == profile_name)
        .map(|(_, n)| n);

    let rd = std::fs::read_dir(dir)
        .map_err(|e| format!("failed to read profiles directory '{}': {e}", dir.display()))?;

    let mut entries = Vec::new();
    for item in rd.flatten() {
        let link_path = item.path();
        let Some(fname) = link_path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some((p, gen_num)) = parse_profile_generation_name(fname) else {
            continue;
        };
        if p != profile_name {
            continue;
        }

        let timestamp_secs = std::fs::symlink_metadata(&link_path)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs());
        let timestamp_utc = timestamp_secs
            .map(format_utc_timestamp)
            .unwrap_or_else(|| "-".to_owned());

        let store_path = std::fs::canonicalize(&link_path)
            .or_else(|_| std::fs::read_link(&link_path))
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "<broken>".to_owned());

        let label = detect_generation_label(&store_path, kind);
        entries.push(GenerationEntry {
            number: gen_num,
            is_current: current_gen == Some(gen_num),
            timestamp_secs,
            timestamp_utc,
            label,
            store_path,
            link_path,
        });
    }

    // Sort newest generation first.
    entries.sort_by_key(|e| std::cmp::Reverse(e.number));
    Ok(entries)
}

/// Resolve a generation selector (`"142"`, `"current"`, `"prev"` / `"previous"` / `"-1"`) against
/// a list of discovered generations (newest first).
pub fn resolve_generation_selector<'a>(
    gens: &'a [GenerationEntry],
    selector: &str,
) -> Result<&'a GenerationEntry, String> {
    let trimmed = selector.trim();
    if trimmed.eq_ignore_ascii_case("current") || trimmed == "cur" {
        return gens
            .iter()
            .find(|g| g.is_current)
            .or_else(|| gens.first())
            .ok_or_else(|| "no generations found in profile".to_owned());
    }
    if trimmed.eq_ignore_ascii_case("prev")
        || trimmed.eq_ignore_ascii_case("previous")
        || trimmed == "-1"
    {
        return select_rollback_target(gens, None);
    }
    let num = trimmed.parse::<u64>().map_err(|_| {
        format!(
            "invalid generation selector '{selector}' (expected a generation number, 'current', or 'prev')"
        )
    })?;
    gens.iter()
        .find(|g| g.number == num)
        .ok_or_else(|| format!("generation {num} not found in profile"))
}

/// Pick the rollback target generation: explicit `target_gen` if given, otherwise the newest
/// generation strictly older than the current generation (or second-newest if none marked current).
pub fn select_rollback_target(
    gens: &[GenerationEntry],
    target_gen: Option<u64>,
) -> Result<&GenerationEntry, String> {
    if let Some(n) = target_gen {
        return gens
            .iter()
            .find(|g| g.number == n)
            .ok_or_else(|| format!("generation {n} not found in profile"));
    }

    if let Some(cur) = gens.iter().find(|g| g.is_current) {
        gens.iter()
            .filter(|g| g.number < cur.number)
            .max_by_key(|g| g.number)
            .ok_or_else(|| {
                format!(
                    "no previous generation older than current generation {}",
                    cur.number
                )
            })
    } else {
        gens.get(1)
            .ok_or_else(|| "need at least 2 generations to roll back".to_owned())
    }
}

/// Build the local commands needed to switch `profile_path` back to `target`.
pub fn build_rollback_commands(
    profile_path: &Path,
    kind: ProfileKind,
    target: &GenerationEntry,
    use_sudo: bool,
) -> Vec<(String, Vec<String>)> {
    let mut cmds = Vec::new();
    let prof_str = profile_path.to_string_lossy().into_owned();
    let gen_str = target.number.to_string();

    let mut switch_args = vec![
        "-p".to_owned(),
        prof_str,
        "--switch-generation".to_owned(),
        gen_str,
    ];
    if use_sudo {
        switch_args.insert(0, "nix-env".to_owned());
        cmds.push(("sudo".to_owned(), switch_args));
    } else {
        cmds.push(("nix-env".to_owned(), switch_args));
    }

    match kind {
        ProfileKind::NixOsSystem => {
            let stc = format!("{}/bin/switch-to-configuration", target.store_path);
            let darwin_act = format!("{}/activate", target.store_path);
            if Path::new(&stc).exists() || !Path::new(&darwin_act).exists() {
                if use_sudo {
                    cmds.push(("sudo".to_owned(), vec![stc, "switch".to_owned()]));
                } else {
                    cmds.push((stc, vec!["switch".to_owned()]));
                }
            } else if use_sudo {
                cmds.push(("sudo".to_owned(), vec![darwin_act]));
            } else {
                cmds.push((darwin_act, Vec::new()));
            }
        }
        ProfileKind::HomeManager => {
            let act = format!("{}/activate", target.store_path);
            cmds.push((act, Vec::new()));
        }
        ProfileKind::Generic => {}
    }

    cmds
}

/// Format the generation browser table for terminal output.
pub fn format_generations_table(
    profile_path: &Path,
    gens: &[GenerationEntry],
    use_color: bool,
) -> String {
    let (bold, green, cyan, dim, reset) = if use_color {
        ("\x1b[1m", "\x1b[32m", "\x1b[36m", "\x1b[2m", "\x1b[0m")
    } else {
        ("", "", "", "", "")
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{bold}Generations{reset} {dim}({} — {} total){reset}",
        profile_path.display(),
        gens.len()
    );
    if gens.is_empty() {
        let _ = writeln!(out, "  (no generations found)");
        return out;
    }

    let _ = writeln!(
        out,
        "{bold}{:>6}  {:^3}  {:<19}  {:<26}  STORE PATH{reset}",
        "GEN", "CUR", "TIMESTAMP (UTC)", "LABEL"
    );
    let _ = writeln!(out, "{dim}{}{reset}", "-".repeat(96));

    for g in gens {
        let marker = if g.is_current { "*" } else { " " };
        let row_col = if g.is_current { green } else { "" };
        let label = if g.label.len() > 26 {
            format!("{}…", &g.label[..25])
        } else {
            g.label.clone()
        };
        let _ = writeln!(
            out,
            "{row_col}{:>6}  {:^3}{reset}  {:<19}  {cyan}{:<26}{reset}  {dim}{}{reset}",
            g.number, marker, g.timestamp_utc, label, g.store_path
        );
    }

    out
}

/// Entry point for `jix generations --tui`.
pub fn run_tui(
    profile_override: Option<&Path>,
    home_manager: bool,
    dry_run: bool,
    store_override: Option<&str>,
) -> ExitCode {
    let (profile_path, kind) = resolve_profile_path(profile_override, home_manager);
    let gens = match list_profile_generations(&profile_path, kind) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let label = profile_path.display().to_string();
    match crate::tui_views::run_generations_tui(label, gens.clone(), dry_run, store_override) {
        Ok(Some(crate::tui_views::GenerationsTuiAction::Quit))
        | Ok(Some(crate::tui_views::GenerationsTuiAction::Continue)) => ExitCode::SUCCESS,
        Ok(Some(crate::tui_views::GenerationsTuiAction::Rollback(gen_num))) => run_rollback(
            Some(gen_num),
            dry_run,
            profile_override,
            home_manager,
            false,
            store_override,
        ),
        Ok(Some(crate::tui_views::GenerationsTuiAction::DeleteMarked(nums))) => {
            let mut removed = 0usize;
            for num in nums {
                if let Some(entry) = gens.iter().find(|g| g.number == num && !g.is_current) {
                    if dry_run {
                        println!("[dry-run] would remove {}", entry.link_path.display());
                        removed += 1;
                    } else if let Err(e) = std::fs::remove_file(&entry.link_path) {
                        // Fall back to `sudo rm -f` for root-owned system profile links
                        if kind == ProfileKind::NixOsSystem && !is_running_as_root() {
                            let st = Command::new("sudo")
                                .args(["rm", "-f"])
                                .arg(&entry.link_path)
                                .status();
                            if st.is_ok_and(|s| s.success()) {
                                println!("Removed {}", entry.link_path.display());
                                removed += 1;
                                continue;
                            }
                        }
                        eprintln!(
                            "error: failed removing '{}': {e}",
                            entry.link_path.display()
                        );
                        return ExitCode::FAILURE;
                    } else {
                        println!("Removed {}", entry.link_path.display());
                        removed += 1;
                    }
                }
            }
            println!(
                "jix generations: {} {removed} generation link(s).",
                if dry_run { "would remove" } else { "removed" }
            );
            ExitCode::SUCCESS
        }
        Ok(None) => run_list(profile_override, home_manager, false),
        Err(e) => {
            eprintln!("error running generations TUI: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Entry point for `jix generations list`.
pub fn run_list(profile_override: Option<&Path>, home_manager: bool, json: bool) -> ExitCode {
    let (profile_path, kind) = resolve_profile_path(profile_override, home_manager);
    let gens = match list_profile_generations(&profile_path, kind) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if json {
        #[derive(Serialize)]
        struct ListJson<'a> {
            profile: String,
            kind: ProfileKind,
            generations: &'a [GenerationEntry],
        }
        let payload = ListJson {
            profile: profile_path.to_string_lossy().into_owned(),
            kind,
            generations: &gens,
        };
        match serde_json::to_string_pretty(&payload) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: failed to serialize generations: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let use_color = std::io::stdout().is_terminal();
        print!(
            "{}",
            format_generations_table(&profile_path, &gens, use_color)
        );
    }
    ExitCode::SUCCESS
}

/// Entry point for `jix generations diff <genA> <genB>`.
pub fn run_diff(
    gen_a: &str,
    gen_b: &str,
    profile_override: Option<&Path>,
    home_manager: bool,
    json: bool,
    store_override: Option<&str>,
) -> ExitCode {
    let (profile_path, kind) = resolve_profile_path(profile_override, home_manager);
    let gens = match list_profile_generations(&profile_path, kind) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let entry_a = match resolve_generation_selector(&gens, gen_a) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error resolving first generation '{gen_a}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let entry_b = match resolve_generation_selector(&gens, gen_b) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error resolving second generation '{gen_b}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let cfg = JixConfig::load();
    let mut report = match diff_store_closures(
        &entry_a.store_path,
        &entry_b.store_path,
        store_override,
        &cfg,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error diffing generations: {e}");
            return ExitCode::FAILURE;
        }
    };
    report.from_label = format!("gen {} ({})", entry_a.number, entry_a.store_path);
    report.to_label = format!("gen {} ({})", entry_b.number, entry_b.store_path);

    if json {
        match format_closure_diff_json(&report) {
            Ok(s) => print!("{s}"),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let use_color = std::io::stdout().is_terminal();
        print!("{}", format_closure_diff(&report, use_color));
    }
    ExitCode::SUCCESS
}

/// Entry point for `jix generations rollback [genN] [--dry-run]`.
pub fn run_rollback(
    target_gen: Option<u64>,
    dry_run: bool,
    profile_override: Option<&Path>,
    home_manager: bool,
    no_sudo: bool,
    store_override: Option<&str>,
) -> ExitCode {
    let (profile_path, kind) = resolve_profile_path(profile_override, home_manager);
    let gens = match list_profile_generations(&profile_path, kind) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let target = match select_rollback_target(&gens, target_gen) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let current = gens.iter().find(|g| g.is_current);
    let use_sudo = !no_sudo && kind == ProfileKind::NixOsSystem && !is_running_as_root();
    let cmds = build_rollback_commands(&profile_path, kind, target, use_sudo);

    println!(
        "Rolling back {} to generation {} ({} — {})",
        profile_path.display(),
        target.number,
        target.label,
        target.store_path
    );

    if let Some(cur) = current
        && cur.number != target.number
    {
        let cfg = JixConfig::load();
        if let Ok(mut report) =
            diff_store_closures(&cur.store_path, &target.store_path, store_override, &cfg)
        {
            report.from_label = format!("gen {} (current)", cur.number);
            report.to_label = format!("gen {} (rollback target)", target.number);
            let use_color = std::io::stdout().is_terminal();
            print!("\n{}", format_closure_diff(&report, use_color));
        }
    }

    if dry_run {
        println!("\nDry-run: would execute:");
        for (prog, args) in &cmds {
            println!("  {}", format_command(prog, args));
        }
        return ExitCode::SUCCESS;
    }

    for (prog, args) in &cmds {
        eprintln!(
            "jix generations: running `{}`...",
            format_command(prog, args)
        );
        match Command::new(prog).args(args).status() {
            Ok(st) if st.success() => {}
            Ok(st) => {
                let code = st.code().unwrap_or(1);
                eprintln!(
                    "error: `{}` exited with status {code}",
                    format_command(prog, args)
                );
                return ExitCode::from(code as u8);
            }
            Err(e) => {
                eprintln!("error: failed to run `{}`: {e}", format_command(prog, args));
                return ExitCode::FAILURE;
            }
        }
    }

    println!(
        "Successfully rolled back {} to generation {}.",
        profile_path.display(),
        target.number
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_timestamp_formatting_matches_epoch_and_known_dates() {
        assert_eq!(format_utc_timestamp(0), "1970-01-01 00:00:00");
        assert_eq!(format_utc_timestamp(1_739_197_381), "2025-02-10 14:23:01");
    }

    #[test]
    fn scan_mock_profiles_dir_lists_diffs_and_plans_rollback() {
        let tmp = std::env::temp_dir().join(format!("jix-gens-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let profiles = tmp.join("profiles");
        let store1 = tmp.join("store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-nixos-system-24.11");
        let store2 = tmp.join("store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-nixos-system-25.05");
        let store3 = tmp.join("store/cccccccccccccccccccccccccccccccc-nixos-system-25.05");
        std::fs::create_dir_all(&profiles).unwrap();
        std::fs::create_dir_all(&store1).unwrap();
        std::fs::create_dir_all(&store2).unwrap();
        std::fs::create_dir_all(&store3).unwrap();
        std::fs::write(store1.join("nixos-version"), "24.11.20241201\n").unwrap();
        std::fs::write(store2.join("nixos-version"), "25.05.20250115\n").unwrap();
        std::fs::write(store3.join("nixos-version"), "25.05.20250210\n").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(&store1, profiles.join("system-10-link")).unwrap();
            symlink(&store2, profiles.join("system-11-link")).unwrap();
            symlink(&store3, profiles.join("system-12-link")).unwrap();
            symlink("system-12-link", profiles.join("system")).unwrap();

            let profile_path = profiles.join("system");
            let gens = list_profile_generations(&profile_path, ProfileKind::NixOsSystem).unwrap();
            assert_eq!(gens.len(), 3);
            // Sorted newest first
            assert_eq!(gens[0].number, 12);
            assert!(gens[0].is_current);
            assert_eq!(gens[0].label, "NixOS 25.05.20250210");
            assert_eq!(gens[1].number, 11);
            assert!(!gens[1].is_current);
            assert_eq!(gens[2].number, 10);

            // Selectors: current, prev, explicit number
            assert_eq!(
                resolve_generation_selector(&gens, "current")
                    .unwrap()
                    .number,
                12
            );
            assert_eq!(
                resolve_generation_selector(&gens, "prev").unwrap().number,
                11
            );
            assert_eq!(resolve_generation_selector(&gens, "10").unwrap().number, 10);
            assert!(resolve_generation_selector(&gens, "999").is_err());

            // Rollback target defaults to gen 11
            let rb = select_rollback_target(&gens, None).unwrap();
            assert_eq!(rb.number, 11);

            let cmds = build_rollback_commands(&profile_path, ProfileKind::NixOsSystem, rb, true);
            assert_eq!(cmds.len(), 2);
            assert_eq!(cmds[0].0, "sudo");
            assert!(cmds[0].1.contains(&"--switch-generation".to_owned()));
            assert!(cmds[0].1.contains(&"11".to_owned()));
            assert!(cmds[1].1[0].ends_with("/bin/switch-to-configuration"));
            assert_eq!(cmds[1].1[1], "switch");

            let table = format_generations_table(&profile_path, &gens, false);
            assert!(table.contains("12"));
            assert!(table.contains("*"));
            assert!(table.contains("NixOS 25.05.20250210"));
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn home_manager_rollback_uses_activate_without_sudo() {
        let entry = GenerationEntry {
            number: 42,
            is_current: false,
            timestamp_secs: Some(1_739_197_381),
            timestamp_utc: format_utc_timestamp(1_739_197_381),
            label: "Home Manager".to_owned(),
            store_path: "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-home-manager-generation"
                .to_owned(),
            link_path: PathBuf::from("/home/u/.local/state/nix/profiles/home-manager-42-link"),
        };
        let cmds = build_rollback_commands(
            Path::new("/home/u/.local/state/nix/profiles/home-manager"),
            ProfileKind::HomeManager,
            &entry,
            false,
        );
        assert_eq!(cmds.len(), 2);
        assert_eq!(cmds[0].0, "nix-env");
        assert_eq!(
            cmds[1].0,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-home-manager-generation/activate"
        );
    }
}
