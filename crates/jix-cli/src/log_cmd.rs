//! Build log viewer (`jix log <target>`) and automatic failure summary extractor.
//!
//! Resolves flake installables, `.nix` files, `/nix/store/*.drv`, or realized `/nix/store/*`
//! paths to their `.drv`, locates the build log under `/nix/var/log/nix/drvs/<2chars>/<rest>`
//! (supporting plain, `.bz2` via `bzip2 -dc`, `.gz` via `gzip -dc`, with fallback to `nix log`),
//! and extracts structured failure summaries (failing Nix phase + root error lines + tail)
//! wired into `jix build` and `jix rebuild` error handling.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use jix_vm::{JixConfig, NixDaemonClient, Vm, parse_installable};

#[cfg(unix)]
use crate::eval_daemon;

pub const DEFAULT_LOG_DIR: &str = "/nix/var/log/nix/drvs";

/// Structured summary extracted from a failed Nix build log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailureSummary {
    /// Last Nix stdenv phase observed before failure (e.g. `buildPhase`, `checkPhase`).
    pub failing_phase: Option<String>,
    /// Key error lines detected in the log (in chronological order, capped at `max_lines`).
    pub error_lines: Vec<String>,
    /// Final `max_lines` relevant (non-protocol) lines from the build log.
    pub tail_lines: Vec<String>,
    /// Total number of non-protocol lines in the build log.
    pub total_lines: usize,
}

impl FailureSummary {
    /// Render a concise, human-readable failure summary suitable for stderr output.
    pub fn format(&self, use_color: bool) -> String {
        let (bold, red, yellow, cyan, dim, reset) = if use_color {
            (
                "\x1b[1m", "\x1b[31m", "\x1b[33m", "\x1b[36m", "\x1b[2m", "\x1b[0m",
            )
        } else {
            ("", "", "", "", "", "")
        };

        let mut out = String::new();
        let _ = writeln!(out, "{bold}{red}--- Build Failure Summary ---{reset}");
        if let Some(ref phase) = self.failing_phase {
            let _ = writeln!(out, "{bold}Failing phase:{reset} {yellow}{phase}{reset}");
        }
        if !self.error_lines.is_empty() {
            let _ = writeln!(
                out,
                "{bold}Detected errors ({}):{reset}",
                self.error_lines.len()
            );
            for line in &self.error_lines {
                let _ = writeln!(out, "  {red}>{reset} {line}");
            }
        }
        if !self.tail_lines.is_empty() {
            let _ = writeln!(
                out,
                "{bold}Last {} log line(s){reset} {dim}(of {} total){reset}:",
                self.tail_lines.len(),
                self.total_lines
            );
            for line in &self.tail_lines {
                if is_error_line(line) {
                    let _ = writeln!(out, "  {red}{line}{reset}");
                } else if detect_phase_name(line).is_some() {
                    let _ = writeln!(out, "  {cyan}{line}{reset}");
                } else {
                    let _ = writeln!(out, "  {line}");
                }
            }
        }
        out
    }
}

/// Detect whether a log line announces entering a Nix build phase.
pub(crate) fn detect_phase_name(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Nix structured internal protocol: `@nix { "action": "setPhase", "phase": "buildPhase" }`
    if let Some(json_part) = trimmed.strip_prefix("@nix ") {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_part.trim())
            && val.get("action").and_then(|v| v.as_str()) == Some("setPhase")
            && let Some(phase) = val.get("phase").and_then(|v| v.as_str())
            && !phase.is_empty()
        {
            return Some(phase.to_owned());
        }
        return None;
    }

    // Modern nixpkgs stdenv header: `Running phase: buildPhase`
    if let Some(rest) = trimmed.strip_prefix("Running phase:") {
        let phase = rest.split_whitespace().next().unwrap_or("");
        if !phase.is_empty() {
            return Some(phase.to_owned());
        }
    }

    // Classic stdenv phase banners
    match trimmed {
        "unpacking sources" => return Some("unpackPhase".to_owned()),
        "patching sources" => return Some("patchPhase".to_owned()),
        "updateAutotoolsGnuConfigScriptsPhase" => {
            return Some("updateAutotoolsGnuConfigScriptsPhase".to_owned());
        }
        "configuring" => return Some("configurePhase".to_owned()),
        "building" => return Some("buildPhase".to_owned()),
        "running tests" => return Some("checkPhase".to_owned()),
        "installing" => return Some("installPhase".to_owned()),
        "post-installation fixup" => return Some("fixupPhase".to_owned()),
        "running install tests" => return Some("installCheckPhase".to_owned()),
        "creating distribution" => return Some("distPhase".to_owned()),
        _ => {}
    }

    // Explicit `<name>Phase` headers like `executing buildPhase` or `buildPhase:`
    for tok in trimmed.split_whitespace() {
        let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if clean.ends_with("Phase") && clean.len() > "Phase".len() && trimmed.len() < 80 {
            let lower_line = trimmed.to_ascii_lowercase();
            if lower_line.starts_with("running ")
                || lower_line.starts_with("executing ")
                || lower_line.starts_with("starting ")
                || trimmed.starts_with(clean)
            {
                return Some(clean.to_owned());
            }
        }
    }

    None
}

/// Heuristic classifier for build error lines across C/C++, Rust, Nix, Make, Ninja, CMake, Python,
/// shell scripts, and test runners.
pub fn is_error_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with("@nix ") {
        return false;
    }

    let lower = trimmed.to_ascii_lowercase();

    // Filter out common benign zero-error summary lines.
    if lower.contains("0 errors")
        || lower.contains("0 failed")
        || lower.contains("no errors")
        || lower.contains("without error")
    {
        return false;
    }

    // Exact / strong markers
    let strong_substrings = [
        "error:",
        "error[e",
        "fatal error:",
        "fatal:",
        "[error]",
        "cmake error",
        "make: ***",
        "ninja: build stopped",
        "undefined reference to",
        "multiple definition of",
        "cannot find -l",
        "ld returned 1 exit status",
        "command not found",
        "no such file or directory",
        "permission denied",
        "segmentation fault",
        "assertionerror",
        "syntaxerror",
        "traceback (most recent call last)",
        "panicked at",
        "test result: failed",
        "builder for '",
        "failed with exit code",
    ];
    for needle in strong_substrings {
        if lower.contains(needle) {
            return true;
        }
    }

    // Prefix / uppercase-sensitive markers (avoid matching normal words like "default" or "failsafe")
    trimmed.starts_with("ERROR ")
        || trimmed.starts_with("ERROR:")
        || trimmed.starts_with("FAIL ")
        || trimmed.starts_with("FAIL:")
        || trimmed.starts_with("FAILED:")
        || trimmed.starts_with("FAILED ")
        || trimmed.contains(" FAILED ")
        || trimmed.ends_with(" FAILED")
        || trimmed.starts_with("panic:")
        || trimmed.starts_with("Exception:")
}

/// Extract the failing Nix phase, highlighted error lines, and last `max_lines` relevant lines
/// from a build log.
pub fn extract_failure_summary(log: &str, max_lines: usize) -> FailureSummary {
    let mut failing_phase: Option<String> = None;
    let mut relevant_lines: Vec<String> = Vec::new();
    let mut error_lines: Vec<String> = Vec::new();

    for raw_line in log.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(phase) = detect_phase_name(line) {
            failing_phase = Some(phase);
        }
        if line.trim_start().starts_with("@nix ") {
            continue;
        }
        relevant_lines.push(line.to_owned());
        if is_error_line(line) {
            error_lines.push(line.trim().to_owned());
        }
    }

    // Trim trailing empty lines so tail shows meaningful output.
    while relevant_lines.last().is_some_and(|l| l.trim().is_empty()) {
        relevant_lines.pop();
    }

    let total_lines = relevant_lines.len();
    let cap = max_lines.max(1);

    // Keep up to `cap` error lines, preserving the first few root errors + final errors if huge.
    if error_lines.len() > cap {
        let head_count = cap / 2;
        let tail_count = cap - head_count;
        let mut selected = Vec::with_capacity(cap);
        selected.extend_from_slice(&error_lines[..head_count]);
        selected.extend_from_slice(&error_lines[error_lines.len() - tail_count..]);
        error_lines = selected;
    }

    let tail_start = total_lines.saturating_sub(cap);
    let tail_lines = relevant_lines[tail_start..].to_vec();

    FailureSummary {
        failing_phase,
        error_lines,
        tail_lines,
        total_lines,
    }
}

/// Construct the candidate log file paths under `log_dir` for a `/nix/store/<hash>-<name>.drv`.
///
/// Nix stores build logs at `<log_dir>/<first2>/<rest>[.bz2|.gz]`.
pub fn candidate_log_paths(drv_path: &str, log_dir: &Path) -> Vec<PathBuf> {
    let base = drv_path.rsplit('/').next().unwrap_or(drv_path);
    if base.len() < 3 {
        return Vec::new();
    }
    let prefix = &base[..2];
    let rest = &base[2..];
    let dir = log_dir.join(prefix);
    vec![
        dir.join(rest),
        dir.join(format!("{rest}.bz2")),
        dir.join(format!("{rest}.gz")),
    ]
}

/// Read a build log file, automatically decompressing `.bz2` via `bzip2 -dc` and `.gz` via
/// `gzip -dc`.
pub fn read_log_file(path: &Path) -> Result<String, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    if ext == "bz2" {
        let out = Command::new("bzip2")
            .args(["-dc"])
            .arg(path)
            .output()
            .map_err(|e| format!("failed to run `bzip2 -dc {}`: {e}", path.display()))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "`bzip2 -dc {}` failed: {}",
                path.display(),
                stderr.trim()
            ));
        }
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    if ext == "gz" {
        let out = Command::new("gzip")
            .args(["-dc"])
            .arg(path)
            .output()
            .map_err(|e| format!("failed to run `gzip -dc {}`: {e}", path.display()))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "`gzip -dc {}` failed: {}",
                path.display(),
                stderr.trim()
            ));
        }
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }

    let bytes =
        std::fs::read(path).map_err(|e| format!("failed to read log '{}': {e}", path.display()))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Locate and read a build log for `drv_path` from `log_dir` (plain, `.bz2`, `.gz`).
pub fn find_log_in_dir(
    drv_path: &str,
    log_dir: &Path,
) -> Result<Option<(PathBuf, String)>, String> {
    for candidate in candidate_log_paths(drv_path, log_dir) {
        if candidate.is_file() {
            let content = read_log_file(&candidate)?;
            return Ok(Some((candidate, content)));
        }
    }
    Ok(None)
}

/// Fetch the build log for a derivation:
/// 1. Local `/nix/var/log/nix/drvs/<2chars>/<rest>[.bz2|.gz]`
/// 2. Clean fallback to `nix log <drv>` (and `nix-store --read-log <drv>`).
pub fn fetch_drv_log(drv_path: &str) -> Result<String, String> {
    if let Ok(Some((_path, content))) = find_log_in_dir(drv_path, Path::new(DEFAULT_LOG_DIR)) {
        return Ok(content);
    }

    // Fallback 1: `nix log <drv>`
    if let Ok(out) = Command::new("nix").args(["log", drv_path]).output()
        && out.status.success()
    {
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }

    // Fallback 2: `nix-store --read-log <drv>`
    if let Ok(out) = Command::new("nix-store")
        .args(["--read-log", drv_path])
        .output()
        && out.status.success()
    {
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }

    Err(format!(
        "no build log found for '{drv_path}' in '{DEFAULT_LOG_DIR}' or via `nix log`"
    ))
}

/// Extract a failing `/nix/store/<hash>-<name>.drv` path mentioned inside a `nix-daemon` error
/// message (e.g. `builder for '/nix/store/...-foo.drv' failed with exit code 1`).
pub fn extract_failed_drv_from_error(err_msg: &str) -> Option<String> {
    let mut search = err_msg;
    while let Some(idx) = search.find("/nix/store/") {
        let slice = &search[idx..];
        let end = slice
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '\'' | '"' | ')' | ']' | ',' | ';' | ':')
            })
            .unwrap_or(slice.len());
        let candidate = &slice[..end];
        if candidate.ends_with(".drv") && candidate.len() > "/nix/store/".len() + 33 {
            return Some(candidate.to_owned());
        }
        search = &slice["/nix/store/".len()..];
    }
    None
}

/// Automatic failure diagnostics hook for `jix build` and `jix rebuild`.
///
/// Inspects the failed derivation's build log (preferring any specific dependency `.drv` named
/// in `build_err`), extracts the failing phase + root error lines via `extract_failure_summary`,
/// and prints a concise summary to stderr.
pub fn report_build_failure(root_drv: &str, build_err: &str) {
    let failed_drv = extract_failed_drv_from_error(build_err);
    let target_drv = failed_drv.as_deref().unwrap_or(root_drv);

    let log_res = fetch_drv_log(target_drv).or_else(|e| {
        if target_drv != root_drv {
            fetch_drv_log(root_drv)
        } else {
            Err(e)
        }
    });

    if let Ok(log) = log_res {
        let summary = extract_failure_summary(&log, 20);
        let use_color = std::io::stderr().is_terminal();
        eprint!("\n{}", summary.format(use_color));
        eprintln!("hint: run `jix log {target_drv}` to inspect the full build log");
    }
}

/// Format build log lines for terminal output (`--tail`, `--raw`, and ANSI phase/error highlight).
pub fn format_log_output(log: &str, tail: Option<usize>, raw: bool, use_color: bool) -> String {
    if raw {
        let lines: Vec<&str> = log.lines().collect();
        let start = tail.map_or(0, |n| lines.len().saturating_sub(n));
        let mut out = lines[start..].join("\n");
        if !out.is_empty() && log.ends_with('\n') {
            out.push('\n');
        }
        return out;
    }

    let (cyan, red, bold, reset) = if use_color {
        ("\x1b[36m", "\x1b[31m", "\x1b[1m", "\x1b[0m")
    } else {
        ("", "", "", "")
    };

    let mut cleaned: Vec<String> = Vec::new();
    let mut last_phase: Option<String> = None;
    for raw_line in log.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim_start().starts_with("@nix ") {
            if let Some(phase) = detect_phase_name(line)
                && last_phase.as_deref() != Some(phase.as_str())
            {
                cleaned.push(format!("{bold}{cyan}==> Phase: {phase}{reset}"));
                last_phase = Some(phase);
            }
            continue;
        }
        if is_error_line(line) {
            cleaned.push(format!("{red}{line}{reset}"));
        } else if let Some(phase) = detect_phase_name(line) {
            last_phase = Some(phase);
            cleaned.push(format!("{bold}{cyan}{line}{reset}"));
        } else {
            cleaned.push(line.to_owned());
        }
    }

    let start = tail.map_or(0, |n| cleaned.len().saturating_sub(n));
    let mut out = cleaned[start..].join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

/// Resolve a CLI target (direct `.drv`, realized `/nix/store/*` output path, flake installable, or
/// `.nix` file) into its `/nix/store/*.drv` path.
#[allow(clippy::too_many_arguments)]
fn resolve_target_to_drv<EvalFn, ExtractFn, ApplyOv, ApplyInc>(
    target: &str,
    use_daemon: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    include: &[String],
    eval_target: EvalFn,
    extract_drv: ExtractFn,
    apply_overrides: ApplyOv,
    apply_includes: ApplyInc,
) -> Result<String, String>
where
    EvalFn:
        FnOnce(&mut Vm, Option<&str>, Option<&str>) -> Result<jix_value::Value, jix_vm::EvalError>,
    ExtractFn:
        FnOnce(&mut Vm, jix_value::Value) -> Result<(String, String, Option<String>), String>,
    ApplyOv: FnOnce(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: FnOnce(&mut Vm, Vec<String>),
{
    let trimmed = target.trim();

    // 1. Direct `/nix/store/*.drv`
    if trimmed.starts_with("/nix/store/") && trimmed.ends_with(".drv") {
        return Ok(trimmed.to_owned());
    }

    let cfg = JixConfig::load();

    // 2. Realized `/nix/store/...` path or symlink to `/nix/store/...` -> query deriver
    let as_path = Path::new(trimmed);
    let maybe_store = if trimmed.starts_with("/nix/store/") {
        Some(trimmed.to_owned())
    } else if as_path.exists()
        && !trimmed.ends_with(".nix")
        && let Ok(canon) = std::fs::canonicalize(as_path)
        && canon.to_string_lossy().starts_with("/nix/store/")
    {
        Some(canon.to_string_lossy().into_owned())
    } else {
        None
    };

    if let Some(store_path) = maybe_store {
        if let Ok(mut client) = NixDaemonClient::connect_configured(store_override, &cfg)
            && let Ok(Some(info)) = client.query_path_info(&store_path)
            && !info.deriver.is_empty()
        {
            return Ok(info.deriver);
        }
        if let Ok(out) = Command::new("nix-store")
            .args(["-qd", &store_path])
            .output()
            && out.status.success()
        {
            let drv = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if drv.ends_with(".drv") {
                return Ok(drv);
            }
        }
    }

    // 3. Fast path via resident warm `jixd` (if already running or explicitly requested)
    #[cfg(unix)]
    if parse_installable(trimmed).is_some() {
        let sock = eval_daemon::default_socket_path();
        let daemon_ready = if use_daemon || cfg.use_daemon {
            eval_daemon::unix::ensure_daemon_running(&sock).is_ok()
        } else {
            eval_daemon::unix::send_request(&sock, &eval_daemon::DaemonRequest::Ping).is_ok()
        };
        if daemon_ready {
            let cwd = std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .to_string_lossy()
                .into_owned();
            let req = eval_daemon::DaemonRequest::Eval {
                cwd,
                target: Some(format!("{trimmed}.drvPath")),
                expr: None,
                strict: false,
                json: false,
                raw: true,
                include: include.to_vec(),
                nix_args: Vec::new(),
                nix_argstrs: Vec::new(),
                options: cli_options.to_vec(),
                override_inputs: cli_override_inputs.to_vec(),
            };
            if let Ok(eval_daemon::DaemonResponse::EvalResult {
                ok: true, stdout, ..
            }) = eval_daemon::unix::send_request(&sock, &req)
            {
                let drv = stdout.trim().to_owned();
                if drv.starts_with("/nix/store/") && drv.ends_with(".drv") {
                    return Ok(drv);
                }
            }
        }
    }
    #[cfg(not(unix))]
    let _ = use_daemon;

    // 4. Local VM fallback
    let mut vm = Vm::new();
    apply_overrides(&mut vm, store_override, cli_options, cli_override_inputs);
    apply_includes(&mut vm, include.to_vec());
    let val = eval_target(&mut vm, Some(trimmed), None).map_err(|e| e.to_string())?;
    let (drv_path, _, _) = extract_drv(&mut vm, val)?;
    std::mem::forget(vm);
    Ok(drv_path)
}

/// Entry point for `jix log [target] [--tail N] [--raw] [--tui]`.
#[allow(clippy::too_many_arguments)]
pub fn run_log<EvalFn, ExtractFn, ApplyOv, ApplyInc>(
    target: Option<&str>,
    tail: Option<usize>,
    raw: bool,
    tui: bool,
    use_daemon: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    include: &[String],
    eval_target: EvalFn,
    extract_drv: ExtractFn,
    apply_overrides: ApplyOv,
    apply_includes: ApplyInc,
) -> ExitCode
where
    EvalFn:
        FnOnce(&mut Vm, Option<&str>, Option<&str>) -> Result<jix_value::Value, jix_vm::EvalError>,
    ExtractFn:
        FnOnce(&mut Vm, jix_value::Value) -> Result<(String, String, Option<String>), String>,
    ApplyOv: FnOnce(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: FnOnce(&mut Vm, Vec<String>),
{
    if tui && target.is_none() {
        return match crate::tui_views::run_log_tui(None) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => {
                eprintln!("error: `jix log --tui` without a target requires an interactive TTY");
                ExitCode::FAILURE
            }
            Err(e) => {
                eprintln!("error running log TUI: {e}");
                ExitCode::FAILURE
            }
        };
    }

    let Some(target) = target else {
        eprintln!(
            "error: provide a target to `jix log <target>` (or pass `--tui` to browse recent logs)"
        );
        return ExitCode::FAILURE;
    };

    let drv_path = match resolve_target_to_drv(
        target,
        use_daemon,
        store_override,
        cli_options,
        cli_override_inputs,
        include,
        eval_target,
        extract_drv,
        apply_overrides,
        apply_includes,
    ) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: failed to resolve '{target}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let content = match fetch_drv_log(&drv_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if tui {
        let doc = crate::tui_views::LogViewerDoc::parse(target.to_owned(), &content);
        match crate::tui_views::run_log_tui(Some(doc)) {
            Ok(true) => return ExitCode::SUCCESS,
            Ok(false) => {}
            Err(e) => {
                eprintln!("error running log TUI: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let use_color = !raw && std::io::stdout().is_terminal();
    print!("{}", format_log_output(&content, tail, raw, use_color));
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_failure_summary_detects_phase_and_errors() {
        let log = r#"@nix { "action": "setPhase", "phase": "unpackPhase" }
Running phase: unpackPhase
unpacking source archive /nix/store/abc-src
@nix { "action": "setPhase", "phase": "buildPhase" }
Running phase: buildPhase
compiling foo.rs
error[E0425]: cannot find value `missing_var` in this scope
  --> src/main.rs:12:5
warning: 0 errors in doc tests
error: could not compile `foo` (bin "foo") due to 1 previous error
"#;
        let summary = extract_failure_summary(log, 5);
        assert_eq!(summary.failing_phase.as_deref(), Some("buildPhase"));
        assert_eq!(summary.error_lines.len(), 2);
        assert!(summary.error_lines[0].contains("E0425"));
        assert!(summary.error_lines[1].contains("could not compile"));
        assert_eq!(summary.tail_lines.len(), 5);
        assert_eq!(summary.total_lines, 8);

        let rendered = summary.format(false);
        assert!(rendered.contains("Failing phase: buildPhase"));
        assert!(rendered.contains("Detected errors (2):"));
        assert!(rendered.contains("E0425"));
    }

    #[test]
    fn extract_failure_summary_handles_check_phase_classic_headers() {
        let log = "unpacking sources\nbuilding\nrunning tests\nFAIL test_overflow\nmake: *** [Makefile:42: check] Error 2\n";
        let summary = extract_failure_summary(log, 10);
        assert_eq!(summary.failing_phase.as_deref(), Some("checkPhase"));
        assert_eq!(summary.error_lines.len(), 2);
        assert!(summary.error_lines[0].contains("FAIL test_overflow"));
        assert!(summary.error_lines[1].contains("make: ***"));
    }

    #[test]
    fn candidate_log_paths_splits_first_two_chars() {
        let drv = "/nix/store/ab123456789012345678901234567890-hello-2.12.drv";
        let paths = candidate_log_paths(drv, Path::new("/nix/var/log/nix/drvs"));
        assert_eq!(
            paths,
            vec![
                PathBuf::from(
                    "/nix/var/log/nix/drvs/ab/123456789012345678901234567890-hello-2.12.drv"
                ),
                PathBuf::from(
                    "/nix/var/log/nix/drvs/ab/123456789012345678901234567890-hello-2.12.drv.bz2"
                ),
                PathBuf::from(
                    "/nix/var/log/nix/drvs/ab/123456789012345678901234567890-hello-2.12.drv.gz"
                ),
            ]
        );
    }

    #[test]
    fn extract_failed_drv_from_daemon_error_message() {
        let err = "error: builder for '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-broken-1.0.drv' failed with exit code 1";
        assert_eq!(
            extract_failed_drv_from_error(err).as_deref(),
            Some("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-broken-1.0.drv")
        );
        assert_eq!(extract_failed_drv_from_error("generic failure"), None);
    }

    #[test]
    fn read_plain_log_from_temp_dir_and_format_tail() {
        let tmp = std::env::temp_dir().join(format!("jix-log-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let drv = "/nix/store/zz000000000000000000000000000000-demo-1.0.drv";
        let log_file = tmp
            .join("zz")
            .join("000000000000000000000000000000-demo-1.0.drv");
        std::fs::create_dir_all(log_file.parent().unwrap()).unwrap();
        std::fs::write(&log_file, "line1\nline2\nline3\nline4\n").unwrap();

        let found = find_log_in_dir(drv, &tmp).unwrap().expect("log found");
        assert_eq!(found.0, log_file);
        assert_eq!(found.1, "line1\nline2\nline3\nline4\n");

        let tailed = format_log_output(&found.1, Some(2), true, false);
        assert_eq!(tailed, "line3\nline4\n");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
