//! Built-in Nix expression & flake evaluator benchmarker (`jix bench`).
//!
//! Features:
//! - Accurate warmup + multi-run timing (`median`, `min`, `max`, `mean`, `stddev`)
//! - `--compare-nix`: side-by-side comparison against upstream `nix` / `nix-instantiate` with exact parity check
//! - `--base <git-ref>`: compares current tree vs a Git ref (via temporary worktree)
//! - `--profile-diff`: per-file exclusive self-time diff between `--base` and current
//! - `--max-regression <pct>`: CI regression gate (exits non-zero if slower by > `<pct>%`)
//! - `--json`: machine-readable benchmark report

use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use serde::Serialize;

#[derive(Clone, Debug)]
pub struct BenchOptions {
    pub target: Option<String>,
    pub expr: Option<String>,
    pub runs: usize,
    pub warmup: usize,
    pub cache: bool,
    pub l15_cache: bool,
    pub strict: bool,
    pub impure: bool,
    pub compare_nix: bool,
    pub base_ref: Option<String>,
    pub profile_diff: bool,
    pub max_regression_pct: Option<f64>,
    pub json: bool,
    pub include: Vec<String>,
    pub options: Vec<(String, String)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct TimingStats {
    pub runs: usize,
    pub median_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
    pub stddev_ms: f64,
    pub samples_ms: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FileDelta {
    pub file: String,
    pub base_ms: f64,
    pub current_ms: f64,
    pub delta_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct BenchReport {
    pub label: String,
    pub current: TimingStats,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline: Option<TimingStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_ref: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nix: Option<TimingStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speedup_vs_nix: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parity_exact: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub profile_diff: Vec<FileDelta>,
    pub regression_exceeded: bool,
}

pub fn compute_stats(samples: &[f64]) -> TimingStats {
    if samples.is_empty() {
        return TimingStats {
            runs: 0,
            median_ms: 0.0,
            min_ms: 0.0,
            max_ms: 0.0,
            mean_ms: 0.0,
            stddev_ms: 0.0,
            samples_ms: Vec::new(),
        };
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median_ms = if n.is_multiple_of(2) {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    };
    let mean_ms = sorted.iter().sum::<f64>() / (n as f64);
    let var = sorted
        .iter()
        .map(|x| {
            let d = x - mean_ms;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    TimingStats {
        runs: n,
        median_ms,
        min_ms: sorted[0],
        max_ms: sorted[n - 1],
        mean_ms,
        stddev_ms: var.sqrt(),
        samples_ms: samples.to_vec(),
    }
}

fn run_jix_eval_timed(
    jix_exe: &Path,
    cwd: &Path,
    opts: &BenchOptions,
    capture_profile: bool,
) -> Result<(f64, String, BTreeMap<String, f64>), String> {
    let mut cmd = Command::new(jix_exe);
    cmd.current_dir(cwd).arg("eval");
    if opts.strict {
        cmd.arg("--strict");
    }
    if opts.impure {
        cmd.arg("--impure");
    }
    cmd.args([
        "--option",
        "cache",
        if opts.cache { "true" } else { "false" },
    ]);
    cmd.args([
        "--option",
        "l15-cache",
        if opts.l15_cache { "true" } else { "false" },
    ]);
    if capture_profile {
        cmd.arg("--profile");
    }
    for inc in &opts.include {
        cmd.args(["-I", inc]);
    }
    for (k, v) in &opts.options {
        cmd.args(["--option", k, v]);
    }
    if let Some(ref e) = opts.expr {
        cmd.args(["-E", e]);
    } else if let Some(ref t) = opts.target {
        cmd.arg(t);
    } else {
        cmd.arg("default.nix");
    }
    if !capture_profile {
        cmd.env("JIX_QUIET", "1");
    }

    let t0 = Instant::now();
    let out = cmd
        .output()
        .map_err(|e| format!("failed spawning jix: {e}"))?;
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !out.status.success() {
        return Err(format!(
            "jix eval failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    let prof = if capture_profile {
        parse_profile_top_files(&String::from_utf8_lossy(&out.stderr))
    } else {
        BTreeMap::new()
    };
    Ok((dt_ms, stdout, prof))
}

fn run_upstream_nix_timed(cwd: &Path, opts: &BenchOptions) -> Result<(f64, String), String> {
    let mut cmd = if let Some(ref e) = opts.expr {
        let mut c = Command::new("nix-instantiate");
        c.current_dir(cwd).arg("--eval");
        if opts.strict {
            c.arg("--strict");
        }
        c.args(["-E", e]);
        c
    } else if let Some(ref t) = opts.target {
        if t.contains('#') {
            let mut c = Command::new("nix");
            c.current_dir(cwd).args(["eval", t]);
            if opts.impure {
                c.arg("--impure");
            }
            c
        } else {
            let mut c = Command::new("nix-instantiate");
            c.current_dir(cwd).arg("--eval");
            if opts.strict {
                c.arg("--strict");
            }
            c.arg(t);
            c
        }
    } else {
        let mut c = Command::new("nix-instantiate");
        c.current_dir(cwd).args(["--eval", "default.nix"]);
        c
    };

    let t0 = Instant::now();
    let out = cmd
        .output()
        .map_err(|e| format!("failed spawning upstream nix: {e}"))?;
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !out.status.success() {
        return Err(format!(
            "upstream nix failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok((
        dt_ms,
        String::from_utf8_lossy(&out.stdout).trim().to_owned(),
    ))
}

/// Parse `Top 20 Files (by self/exclusive time)` lines from `jix eval --profile` stderr.
pub fn parse_profile_top_files(stderr: &str) -> BTreeMap<String, f64> {
    let mut map = BTreeMap::new();
    let mut in_files = false;
    for line in stderr.lines() {
        let t = line.trim();
        if t.starts_with("Top ") && t.contains("Files") {
            in_files = true;
            continue;
        }
        if in_files && t.starts_with("Top ") {
            break;
        }
        if !in_files || t.is_empty() || t.starts_with("Self ms") || t.starts_with("---") {
            continue;
        }
        let parts: Vec<&str> = t.split_whitespace().collect();
        if parts.len() >= 4
            && let Ok(self_ms) = parts[0].parse::<f64>()
        {
            let file = parts[3..].join(" ");
            map.insert(file, self_ms);
        }
    }
    map
}

pub fn compute_profile_diff(
    base: &BTreeMap<String, f64>,
    cur: &BTreeMap<String, f64>,
) -> Vec<FileDelta> {
    let mut deltas = Vec::new();
    let mut keys: Vec<&String> = base.keys().chain(cur.keys()).collect();
    keys.sort();
    keys.dedup();
    for k in keys {
        let b = base.get(k).copied().unwrap_or(0.0);
        let c = cur.get(k).copied().unwrap_or(0.0);
        let d = c - b;
        if d.abs() >= 1.0 {
            deltas.push(FileDelta {
                file: k.clone(),
                base_ms: b,
                current_ms: c,
                delta_ms: d,
            });
        }
    }
    deltas.sort_by(|a, b| b.delta_ms.abs().total_cmp(&a.delta_ms.abs()));
    deltas.truncate(15);
    deltas
}

pub fn run_bench_cmd(opts: BenchOptions) -> ExitCode {
    let jix_exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: cannot locate current jix executable: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let label = opts
        .expr
        .as_deref()
        .map(|e| {
            if e.len() > 60 {
                format!("{}...", &e[..57])
            } else {
                e.to_owned()
            }
        })
        .or_else(|| opts.target.clone())
        .unwrap_or_else(|| "default.nix".to_owned());

    let runs = opts.runs.max(1);
    let mut cur_samples = Vec::with_capacity(runs);
    let mut cur_out = String::new();
    for i in 0..(opts.warmup + runs) {
        match run_jix_eval_timed(&jix_exe, &cwd, &opts, false) {
            Ok((dt, out, _)) => {
                cur_out = out;
                if i >= opts.warmup {
                    cur_samples.push(dt);
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    let cur_stats = compute_stats(&cur_samples);

    let cur_prof = if opts.profile_diff && opts.base_ref.is_some() {
        run_jix_eval_timed(&jix_exe, &cwd, &opts, true)
            .map(|(_, _, p)| p)
            .unwrap_or_default()
    } else {
        BTreeMap::new()
    };

    // Optional `--base <git-ref>` comparison via temporary git worktree
    let mut base_stats_opt = None;
    let mut delta_pct = None;
    let mut profile_diff = Vec::new();
    if let Some(ref base_ref) = opts.base_ref {
        let wt_dir = std::env::temp_dir().join(format!("jix-bench-wt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&wt_dir);
        let add_ok = Command::new("git")
            .current_dir(&cwd)
            .args([
                "worktree",
                "add",
                "--detach",
                &wt_dir.to_string_lossy(),
                base_ref,
            ])
            .output();
        match add_ok {
            Ok(o) if o.status.success() => {
                let mut base_samples = Vec::with_capacity(runs);
                for i in 0..(opts.warmup + runs) {
                    if let Ok((dt, _, _)) = run_jix_eval_timed(&jix_exe, &wt_dir, &opts, false)
                        && i >= opts.warmup
                    {
                        base_samples.push(dt);
                    }
                }
                if !base_samples.is_empty() {
                    let bs = compute_stats(&base_samples);
                    if bs.median_ms > 0.0 {
                        delta_pct =
                            Some(((cur_stats.median_ms - bs.median_ms) / bs.median_ms) * 100.0);
                    }
                    base_stats_opt = Some(bs);
                }
                if opts.profile_diff
                    && let Ok((_, _, bp)) = run_jix_eval_timed(&jix_exe, &wt_dir, &opts, true)
                {
                    profile_diff = compute_profile_diff(&bp, &cur_prof);
                }
                let _ = Command::new("git")
                    .current_dir(&cwd)
                    .args(["worktree", "remove", "--force", &wt_dir.to_string_lossy()])
                    .output();
            }
            Ok(o) => {
                eprintln!(
                    "error: git worktree add failed for '{}': {}",
                    base_ref,
                    String::from_utf8_lossy(&o.stderr).trim()
                );
                return ExitCode::FAILURE;
            }
            Err(e) => {
                eprintln!("error: failed running git worktree: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    // Optional `--compare-nix` side-by-side run
    let mut nix_stats_opt = None;
    let mut speedup_vs_nix = None;
    let mut parity_exact = None;
    if opts.compare_nix {
        let nix_runs = runs.min(3);
        let mut nix_samples = Vec::with_capacity(nix_runs);
        let mut nix_out = String::new();
        for i in 0..(1 + nix_runs) {
            match run_upstream_nix_timed(&cwd, &opts) {
                Ok((dt, out)) => {
                    nix_out = out;
                    if i >= 1 {
                        nix_samples.push(dt);
                    }
                }
                Err(e) => {
                    eprintln!("warning: {e}");
                    break;
                }
            }
        }
        if !nix_samples.is_empty() {
            let ns = compute_stats(&nix_samples);
            if cur_stats.median_ms > 0.0 {
                speedup_vs_nix = Some(ns.median_ms / cur_stats.median_ms);
            }
            parity_exact = Some(cur_out == nix_out);
            nix_stats_opt = Some(ns);
        }
    }

    let regression_exceeded = opts
        .max_regression_pct
        .zip(delta_pct)
        .is_some_and(|(limit, pct)| pct > limit);

    let report = BenchReport {
        label,
        current: cur_stats,
        baseline: base_stats_opt,
        base_ref: opts.base_ref.clone(),
        delta_pct,
        nix: nix_stats_opt,
        speedup_vs_nix,
        parity_exact,
        profile_diff,
        regression_exceeded,
    };

    if opts.json {
        if let Ok(s) = serde_json::to_string_pretty(&report) {
            println!("{s}");
        }
    } else {
        print_bench_report(&report);
    }

    if report.regression_exceeded {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn print_bench_report(r: &BenchReport) {
    let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let (bold, green, red, cyan, dim, reset) = if color {
        (
            "\x1b[1m", "\x1b[32m", "\x1b[31m", "\x1b[36m", "\x1b[2m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "")
    };

    println!("{bold}jix bench{reset}: {cyan}{}{reset}", r.label);
    println!(
        "  jix current:  median={bold}{:.2} ms{reset}  min={:.2} ms  max={:.2} ms  stddev={:.2} ms  {dim}(n={}){reset}",
        r.current.median_ms,
        r.current.min_ms,
        r.current.max_ms,
        r.current.stddev_ms,
        r.current.runs
    );
    if let (Some(base), Some(bref), Some(pct)) = (&r.baseline, &r.base_ref, r.delta_pct) {
        let sign = if pct >= 0.0 { "+" } else { "" };
        let tint = if pct > 5.0 { red } else { green };
        println!(
            "  base ({bref}):  median={:.2} ms  delta={tint}{bold}{sign}{pct:.1}%{reset}",
            base.median_ms
        );
    }
    if let (Some(nix), Some(sp)) = (&r.nix, r.speedup_vs_nix) {
        let parity = match r.parity_exact {
            Some(true) => format!("{green}EXACT{reset}"),
            Some(false) => format!("{red}MISMATCH{reset}"),
            None => "—".to_owned(),
        };
        println!(
            "  upstream nix: median={:.2} ms  speedup={green}{bold}{sp:.2}×{reset}  parity={parity}",
            nix.median_ms
        );
    }
    if !r.profile_diff.is_empty() {
        println!("\n{bold}Top per-file self-time changes (--profile-diff):{reset}");
        for d in &r.profile_diff {
            let tint = if d.delta_ms > 0.0 { red } else { green };
            let sign = if d.delta_ms > 0.0 { "+" } else { "" };
            println!(
                "  {tint}{sign}{:>7.1} ms{reset}  {dim}({:.1} -> {:.1} ms){reset}  {}",
                d.delta_ms, d.base_ms, d.current_ms, d.file
            );
        }
    }
    if r.regression_exceeded {
        eprintln!("\n{red}{bold}FAIL:{reset} regression exceeded --max-regression threshold");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_and_profile_diff_compute_accurately() {
        let s = compute_stats(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_eq!(s.runs, 5);
        assert_eq!(s.median_ms, 30.0);
        assert_eq!(s.min_ms, 10.0);
        assert_eq!(s.max_ms, 50.0);
        assert_eq!(s.mean_ms, 30.0);

        let stderr = r#"
=== jix eval profile (100 chunk invocations, 1 derivations) ===

Top 20 Files (by self/exclusive time):
    Self ms   Total ms     Calls  File
  ------------------------------------------------------------------------
     120.50     400.00        10  /repo/mods/foo.nix
      15.00      50.00         2  /repo/mods/bar.nix

Top 20 Functions / Thunks (by self/exclusive time):
"#;
        let cur = parse_profile_top_files(stderr);
        assert_eq!(cur.get("/repo/mods/foo.nix"), Some(&120.50));
        let mut base = BTreeMap::new();
        base.insert("/repo/mods/foo.nix".to_owned(), 20.50);
        let diff = compute_profile_diff(&base, &cur);
        assert_eq!(diff[0].file, "/repo/mods/foo.nix");
        assert!((diff[0].delta_ms - 100.0).abs() < 0.01);
    }
}
