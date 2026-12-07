use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use jix_vm::Vm;

#[derive(Debug)]
pub struct DiffSummary {
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub jix_total: Duration,
    pub nix_total: Duration,
    pub failures: Vec<DiffFailure>,
}

#[derive(Debug)]
pub struct DiffFailure {
    pub case: String,
    pub expected: String,
    pub actual: String,
}

/// Evaluate a single expression with both `jix` and `nix-instantiate --eval --strict`
/// and compare their outputs.
pub fn diff_expr(expr: &str, json: bool) -> Result<(Duration, Duration), DiffFailure> {
    let t0 = Instant::now();
    let mut vm = Vm::new();
    let jix_res = vm.eval_str(expr).and_then(|v| {
        if json {
            vm.format_json(v)
        } else {
            vm.format_value(v, true)
        }
    });
    let jix_dur = t0.elapsed();

    let t1 = Instant::now();
    let mut cmd = Command::new("nix-instantiate");
    cmd.args(["--eval", "--strict"]);
    if json {
        cmd.arg("--json");
    }
    cmd.args(["-E", expr]);
    let nix_out = cmd.output().expect("failed to invoke nix-instantiate");
    let nix_dur = t1.elapsed();

    if nix_out.status.success() {
        let nix_str = String::from_utf8_lossy(&nix_out.stdout).trim().to_owned();
        match jix_res {
            Ok(jix_str) if jix_str == nix_str => Ok((jix_dur, nix_dur)),
            Ok(jix_str) => Err(DiffFailure {
                case: expr.to_owned(),
                expected: nix_str,
                actual: jix_str,
            }),
            Err(e) => Err(DiffFailure {
                case: expr.to_owned(),
                expected: nix_str,
                actual: format!("<jix error: {e}>"),
            }),
        }
    } else {
        // Upstream Nix failed -> jix must also fail!
        match jix_res {
            Err(_) => Ok((jix_dur, nix_dur)),
            Ok(jix_str) => Err(DiffFailure {
                case: expr.to_owned(),
                expected: format!(
                    "<nix error: {}>",
                    String::from_utf8_lossy(&nix_out.stderr).trim()
                ),
                actual: jix_str,
            }),
        }
    }
}

/// Run differential tests over a directory of `.nix` files (supports upstream Nix/Lix
/// `eval-okay-*.nix`, `eval-fail-*.nix`, `parse-okay-*.nix`, `parse-fail-*.nix` conventions,
/// or any `.nix` files).
pub fn diff_directory(dir: &Path, json: bool) -> DiffSummary {
    let mut files: Vec<PathBuf> = Vec::new();
    collect_nix_files(dir, &mut files);
    files.sort();

    let mut summary = DiffSummary {
        passed: 0,
        failed: 0,
        skipped: 0,
        jix_total: Duration::ZERO,
        nix_total: Duration::ZERO,
        failures: Vec::new(),
    };

    for path in files {
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();

        // Skip helper files inside Nix lang test suites that aren't standalone tests
        if !fname.ends_with(".nix") || fname.starts_with("lib") {
            summary.skipped += 1;
            continue;
        }

        let t0 = Instant::now();
        let mut vm = Vm::new();
        let jix_res = vm.eval_file(&path).and_then(|v| {
            if json {
                vm.format_json(v)
            } else {
                vm.format_value(v, true)
            }
        });
        summary.jix_total += t0.elapsed();

        let t1 = Instant::now();
        let mut cmd = Command::new("nix-instantiate");
        cmd.args(["--eval", "--strict"]);
        if json {
            cmd.arg("--json");
        }
        cmd.arg(&path);
        let Ok(nix_out) = cmd.output() else {
            summary.skipped += 1;
            continue;
        };
        summary.nix_total += t1.elapsed();

        let case = path.display().to_string();
        if nix_out.status.success() {
            let nix_str = String::from_utf8_lossy(&nix_out.stdout).trim().to_owned();
            match jix_res {
                Ok(jix_str) if jix_str == nix_str => summary.passed += 1,
                Ok(jix_str) => {
                    summary.failed += 1;
                    summary.failures.push(DiffFailure {
                        case,
                        expected: nix_str,
                        actual: jix_str,
                    });
                }
                Err(e) => {
                    summary.failed += 1;
                    summary.failures.push(DiffFailure {
                        case,
                        expected: nix_str,
                        actual: format!("<jix error: {e}>"),
                    });
                }
            }
        } else {
            match jix_res {
                Err(_) => summary.passed += 1,
                Ok(jix_str) => {
                    summary.failed += 1;
                    summary.failures.push(DiffFailure {
                        case,
                        expected: "<nix error>".into(),
                        actual: jix_str,
                    });
                }
            }
        }
    }

    summary
}

fn collect_nix_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
        return;
    }
    if let Ok(rd) = std::fs::read_dir(path) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("nix") {
                out.push(p);
            }
        }
    }
}
