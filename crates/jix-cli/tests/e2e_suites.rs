#![forbid(unsafe_code)]

//! Official upstream Lix (`tests/functional2/lang/`) and Snix/Tvix
//! (`snix/eval/src/tests/{snix_tests,nix_tests}/`) language conformance E2E suites.
//!
//! Runs in-process directly against `jix-syntax`, `jix-ir`, and `jix-vm` with
//! zero subprocess overhead so all ~500 upstream tests execute in <1 second.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use jix_syntax::parse;
use jix_vm::Vm;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn eval_file_strict(path: &Path) -> Result<String, String> {
    let mut vm = Vm::new();
    let val = vm.eval_file(path).map_err(|e| e.to_string())?;
    vm.format_value(val, true).map_err(|e| e.to_string())
}

fn run_snix_suite(subdir: &str, known_divergences: &[&str]) -> (usize, usize) {
    let dir = repo_root().join("tests/e2e/snix-eval").join(subdir);
    assert!(
        dir.is_dir(),
        "missing vendored Snix suite dir {}",
        dir.display()
    );

    let skip: BTreeSet<&str> = known_divergences.iter().copied().collect();
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("nix"))
        .collect();
    entries.sort();

    let pwd = dir.canonicalize().unwrap().to_string_lossy().into_owned();
    let mut passed = 0usize;
    let mut skipped = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for path in entries {
        let fname = path.file_name().unwrap().to_str().unwrap();
        if skip.contains(fname) {
            skipped += 1;
            continue;
        }
        if fname.starts_with("parse-okay-") {
            let src = fs::read_to_string(&path).unwrap();
            match parse(&src) {
                Ok(_) => passed += 1,
                Err(e) => failures.push(format!("{subdir}/{fname}: parse-okay failed: {e}")),
            }
        } else if fname.starts_with("parse-fail-") {
            let src = fs::read_to_string(&path).unwrap();
            match parse(&src) {
                Err(_) => passed += 1,
                Ok(_) => {
                    // CppNix `--parse` also performs static semantic checks (duplicate attrs,
                    // undefined variables, duplicate formals) which jix checks in `jix-ir`.
                    match eval_file_strict(&path) {
                        Err(_) => passed += 1,
                        Ok(_) => failures.push(format!(
                            "{subdir}/{fname}: parse-fail unexpectedly parsed & evaluated"
                        )),
                    }
                }
            }
        } else if fname.starts_with("eval-fail-") {
            match eval_file_strict(&path) {
                Err(_) => passed += 1,
                Ok(out) => failures.push(format!(
                    "{subdir}/{fname}: eval-fail unexpectedly succeeded with: {out}"
                )),
            }
        } else if fname.starts_with("eval-okay-") {
            let exp_path = path.with_extension("exp");
            let flags_path = path.with_extension("flags");
            if !exp_path.exists() || flags_path.exists() {
                skipped += 1;
                continue;
            }
            let expected = fs::read_to_string(&exp_path).unwrap().trim().to_owned();
            match eval_file_strict(&path) {
                Ok(out) => {
                    let norm = out.replace(&pwd, "/pwd/lang");
                    if norm == expected {
                        passed += 1;
                    } else {
                        failures.push(format!(
                            "{subdir}/{fname}: mismatch\n  got: {norm}\n  exp: {expected}"
                        ));
                    }
                }
                Err(e) => failures.push(format!("{subdir}/{fname}: eval-okay failed: {e}")),
            }
        } else {
            skipped += 1;
        }
    }

    assert!(
        failures.is_empty(),
        "Snix suite `{subdir}` had {} failures ({passed} passed, {skipped} skipped):\n{}",
        failures.len(),
        failures.join("\n")
    );
    (passed, skipped)
}

#[test]
fn e2e_snix_nix_tests_conformance() {
    // 100% pass rate across all parse-okay, parse-fail, eval-okay, and eval-fail cases!
    let (passed, skipped) = run_snix_suite("nix_tests", &[]);
    assert!(
        passed >= 85,
        "expected >= 85 passing nix_tests, got {passed} (skipped {skipped})"
    );
    eprintln!("[e2e] snix/nix_tests: {passed} passed, {skipped} skipped");
}

#[test]
fn e2e_snix_tvix_tests_conformance() {
    // Only 1 intentional divergence: Snix tests Nix 2.3/2.18 strict `replaceStrings` `to` list,
    // whereas modern upstream Nix 2.34.9 & Lix evaluate `to` elements lazily (Nix PR #8490).
    let (passed, skipped) = run_snix_suite(
        "snix_tests",
        &["eval-okay-builtins-replace-strings-propagate-catchable.nix"],
    );
    assert!(
        passed >= 205,
        "expected >= 205 passing snix_tests, got {passed} (skipped {skipped})"
    );
    eprintln!("[e2e] snix/snix_tests: {passed} passed, {skipped} skipped");
}

#[test]
fn e2e_lix_functional2_lang_conformance() {
    let lix_root = repo_root().join("tests/e2e/lix-lang");
    assert!(
        lix_root.is_dir(),
        "missing vendored Lix suite dir {}",
        lix_root.display()
    );

    // Explicitly tracked Lix-specific / harness-dependent tests (0 silent regressions allowed!).
    let known_unsupported: BTreeSet<&str> = [
        // Requires Lix's test harness setup (specific symlink/FIFO fixtures or HOME=/pwd):
        "builtins.pathExists/in.nix",
        "builtins.readDir/in.nix",
        "builtins.readFileType/in.nix",
        "path/in-string-interpolation.nix",
        "search-path/in-fetchurl.nix",
        "search-path/in.nix",
        // Lix-specific stricter checks / test harness nuances:
        "builtins.toJSON/in-invalid-utf8.nix",
        "eq/in-pointer-equality.nix",
        "floor-ceil-out-of-range/in.nix",
        // Lix-only divergence: Lix rejects bare CR line endings, while upstream Nix
        // (and `snix/nix_tests/parse-okay-crlf.nix`) accepts them.
        "line-endings-crlf/in.nix",
    ]
    .into_iter()
    .collect();

    let stage_root = std::env::temp_dir().join(format!("jix-lix-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage_root);
    fs::create_dir_all(&stage_root).unwrap();

    let lib_nix = lix_root.join("lib.nix");
    let mut dirs: Vec<PathBuf> = fs::read_dir(&lix_root)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir() && p.file_name().and_then(|s| s.to_str()) != Some("assets"))
        .collect();
    dirs.sort();

    let mut passed = 0usize;
    let mut skipped = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for dir in dirs {
        let dname = dir.file_name().unwrap().to_str().unwrap();
        let cases = discover_lix_cases(&dir);
        if cases.is_empty() {
            continue;
        }
        let stage = stage_root.join(dname);
        copy_dir_simple(&dir, &stage);
        if lib_nix.exists() && !stage.join("lib.nix").exists() {
            let _ = fs::copy(&lib_nix, stage.join("lib.nix"));
        }
        let stage_canon = stage.canonicalize().unwrap().to_string_lossy().into_owned();

        for (runner, inp_name, has_special_flags) in cases {
            let key = format!("{dname}/{inp_name}");
            if has_special_flags || known_unsupported.contains(key.as_str()) {
                skipped += 1;
                continue;
            }
            let src_inp = dir.join(&inp_name);
            if !src_inp.exists() {
                skipped += 1;
                continue;
            }
            // Lix's test runner stages every `in*.nix` as `in.nix` from the pristine source dir.
            let staged_inp = stage.join("in.nix");
            let _ = fs::copy(&src_inp, &staged_inp);

            match runner.as_str() {
                "parse-okay" => match fs::read_to_string(&staged_inp) {
                    Err(_) => skipped += 1, // non-UTF-8 byte-string test
                    Ok(src) => match parse(&src) {
                        Ok(_) => passed += 1,
                        Err(e) => failures.push(format!("lix/{key}: parse-okay failed: {e}")),
                    },
                },
                "parse-fail" => match fs::read_to_string(&staged_inp) {
                    Err(_) => passed += 1, // invalid UTF-8 is rejected
                    Ok(src) => match parse(&src) {
                        Err(_) => passed += 1,
                        Ok(_) => {
                            // Some Lix parse-fail tests are caught during IR compilation
                            // (e.g. rec-set-merges undefined var in non-rec merged set).
                            match eval_file_strict(&staged_inp) {
                                Err(_) => passed += 1,
                                Ok(out) => failures.push(format!(
                                    "lix/{key}: parse-fail unexpectedly succeeded: {out}"
                                )),
                            }
                        }
                    },
                },
                "eval-fail" => match eval_file_strict(&staged_inp) {
                    Err(_) => passed += 1,
                    Ok(out) => failures.push(format!(
                        "lix/{key}: eval-fail unexpectedly succeeded: {out}"
                    )),
                },
                "eval-okay" => {
                    let stem = Path::new(&inp_name).file_stem().unwrap().to_str().unwrap();
                    let suffix = stem.strip_prefix("in").unwrap_or("");
                    let out_exp = dir.join(format!("eval-okay{suffix}.out.exp"));
                    if !out_exp.exists() {
                        skipped += 1;
                        continue;
                    }
                    let expected = fs::read_to_string(&out_exp).unwrap().trim().to_owned();
                    match eval_file_strict(&staged_inp) {
                        Ok(out) => {
                            let norm = out.replace(&stage_canon, "/pwd");
                            if norm == expected {
                                passed += 1;
                            } else {
                                failures.push(format!(
                                    "lix/{key}: mismatch\n  got: {norm}\n  exp: {expected}"
                                ));
                            }
                        }
                        Err(e) => failures.push(format!("lix/{key}: eval-okay failed: {e}")),
                    }
                }
                _ => skipped += 1,
            }
        }
    }

    let _ = fs::remove_dir_all(&stage_root);

    assert!(
        failures.is_empty(),
        "Lix functional2/lang suite had {} failures ({passed} passed, {skipped} skipped):\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(
        passed >= 180,
        "expected >= 180 passing Lix lang tests, got {passed} (skipped {skipped})"
    );
    eprintln!("[e2e] lix/functional2/lang: {passed} passed, {skipped} skipped");
}

fn discover_lix_cases(dir: &Path) -> Vec<(String, String, bool)> {
    let mut out = Vec::new();
    let toml_path = dir.join("test.toml");
    if toml_path.exists() {
        let raw = fs::read_to_string(&toml_path).unwrap();
        if let Ok(serde_json::Value::Object(root)) = jix_vm::toml::parse_toml(&raw)
            && let Some(serde_json::Value::Array(tests)) = root.get("test")
        {
            for t in tests {
                let runner = t
                    .get("runner")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let flags: Vec<&str> = t
                    .get("flags")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
                    .unwrap_or_default();
                let special = flags.iter().any(|&f| {
                    matches!(
                        f,
                        "--xml"
                            | "--eval-store"
                            | "--extra-experimental-features"
                            | "--extra-deprecated-features"
                            | "--read-only-mode"
                            | "--restrict-eval"
                            | "--option"
                            | "--arg"
                            | "--argstr"
                            | "--show-trace"
                    )
                });
                let ins: Vec<String> = match t.get("in") {
                    Some(serde_json::Value::String(s)) => vec![s.clone()],
                    Some(serde_json::Value::Array(arr)) => arr
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect(),
                    _ => vec!["in.nix".to_owned()],
                };
                for inp in ins {
                    out.push((runner.clone(), inp, special));
                }
            }
            return out;
        }
    }

    // Fallback: infer cases from `*.out.exp` / `*.err.exp` files in the directory.
    let mut exps: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .filter(|n| n.ends_with(".exp"))
        .collect();
    exps.sort();
    for name in exps {
        if let Some(rest) = name
            .strip_prefix("eval-okay")
            .and_then(|s| s.strip_suffix(".out.exp"))
        {
            let inp = if rest.is_empty() {
                "in.nix".to_owned()
            } else {
                format!("in{rest}.nix")
            };
            out.push(("eval-okay".to_owned(), inp, false));
        } else if let Some(rest) = name
            .strip_prefix("eval-fail")
            .and_then(|s| s.strip_suffix(".err.exp"))
        {
            let inp = if rest.is_empty() {
                "in.nix".to_owned()
            } else {
                format!("in{rest}.nix")
            };
            out.push(("eval-fail".to_owned(), inp, false));
        } else if let Some(rest) = name
            .strip_prefix("parse-okay")
            .and_then(|s| s.strip_suffix(".out.exp"))
        {
            let inp = if rest.is_empty() {
                "in.nix".to_owned()
            } else {
                format!("in{rest}.nix")
            };
            out.push(("parse-okay".to_owned(), inp, false));
        } else if let Some(rest) = name
            .strip_prefix("parse-fail")
            .and_then(|s| s.strip_suffix(".err.exp"))
        {
            let inp = if rest.is_empty() {
                "in.nix".to_owned()
            } else {
                format!("in{rest}.nix")
            };
            out.push(("parse-fail".to_owned(), inp, false));
        }
    }
    out
}

fn copy_dir_simple(src: &Path, dst: &Path) {
    let _ = fs::create_dir_all(dst);
    if let Ok(rd) = fs::read_dir(src) {
        for entry in rd.flatten() {
            let p = entry.path();
            let target = dst.join(entry.file_name());
            if let Ok(meta) = fs::symlink_metadata(&p) {
                if meta.file_type().is_dir() {
                    copy_dir_simple(&p, &target);
                } else if meta.file_type().is_file() {
                    let _ = fs::copy(&p, &target);
                }
            }
        }
    }
}

#[test]
fn cli_eval_lazy_attrset_ifd_retries_with_record_drvs() {
    // Regression test for lazy attrset IFD (`{ baseBin = builtins.readFile d; }`) evaluated
    // via `jix eval --strict`, `--json`, and `--write-to`: WHNF eval succeeds while
    // `record_drvs == false`, and deep forcing triggers `NeedsDrvRecording` during rendering.
    // The CLI must retry with `record_drvs = true` and NEVER surface
    // "requires derivation recording" in any mode (runs in CI even without a live nix-daemon).
    let exe = env!("CARGO_BIN_EXE_jix");
    let tmp = std::env::temp_dir().join(format!(
        "jix-ifd-cli-reg-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = fs::remove_dir_all(&tmp);

    for (mode_idx, extra_args) in [
        vec!["--strict".to_owned()],
        vec!["--json".to_owned()],
        vec![
            "--write-to".to_owned(),
            tmp.join("out").display().to_string(),
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let uniq = format!(
            "jix-ifd-reg-{}-{mode_idx}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let expr = format!(
            r#"let d = derivation {{
              name = "{uniq}";
              system = builtins.currentSystem;
              builder = "/bin/sh";
              args = [ "-c" "echo ok > $out" ];
            }}; in {{ "base.txt" = builtins.readFile d; }}"#
        );
        let out = std::process::Command::new(exe)
            .args(["eval", "--option", "cache", "false"])
            .args(&extra_args)
            .args(["-E", &expr])
            .output()
            .expect("spawn jix eval");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("requires derivation recording"),
            "jix eval {extra_args:?} leaked NeedsDrvRecording instead of retrying with record_drvs=true:\n{stderr}"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}
