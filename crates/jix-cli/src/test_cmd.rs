//! Built-in parallel Nix unit-test runner (`jix test`).
//!
//! Supports `nix-unit` / `lib.debug.runTests` suites:
//! - `{ testName = { expr = ...; expected = ...; }; }`
//! - `{ testErr = { expr = ...; expectedError = { type ? "..."; msg ? "..."; }; }; }`
//! - `{ testBool = x == y; }` (boolean assertions for `test*` keys)
//! - Nested test groups (`{ math = { testAdd = ...; }; }` -> `math.testAdd`)
//!
//! Runs test cases in parallel with structural colored diffs on failure,
//! `--filter`, `--watch`, `--json`, and `--junit <path>` XML export.

use std::collections::{BTreeMap, BTreeSet};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime};

use jix_value::{Value, ValueTag};
use jix_vm::{EvalError, Vm, eval_installable, parse_installable};
use rayon::prelude::*;
use regex::Regex;
use serde::Serialize;

#[derive(Clone, Debug)]
pub struct TestOptions {
    pub targets: Vec<String>,
    pub expr: Option<String>,
    pub filter: Option<String>,
    pub jobs: usize,
    pub fail_fast: bool,
    pub watch: bool,
    pub json: bool,
    pub junit: Option<PathBuf>,
    pub include: Vec<String>,
    pub options: Vec<(String, String)>,
    pub override_inputs: Vec<(String, String)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct TestCaseResult {
    pub name: String,
    pub source: String,
    pub status: String, // "passed" | "failed" | "error"
    pub duration_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<Vec<DiffLine>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DiffLine {
    pub kind: DiffKind,
    pub text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DiffKind {
    Context,
    Removed,
    Added,
    Header,
}

#[derive(Clone, Debug, Serialize)]
pub struct TestSuiteReport {
    pub passed: usize,
    pub failed: usize,
    pub errors: usize,
    pub filtered_out: usize,
    pub duration_ms: f64,
    pub cases: Vec<TestCaseResult>,
}

#[derive(Clone, Debug)]
enum TestSource {
    File(PathBuf),
    Expr(String),
    Flake(String),
}

impl TestSource {
    fn label(&self) -> String {
        match self {
            Self::File(p) => p.display().to_string(),
            Self::Expr(_) => "<expr>".to_owned(),
            Self::Flake(f) => f.clone(),
        }
    }
}

/// Discover test files in `cwd` when no explicit targets or `--expr` are given.
pub fn discover_test_files(root: &Path) -> Vec<PathBuf> {
    let mut found = BTreeSet::new();
    let root_tests = root.join("tests.nix");
    if root_tests.is_file() {
        found.insert(root_tests);
    }
    if let Ok(rd) = std::fs::read_dir(root) {
        for entry in rd.filter_map(Result::ok) {
            let p = entry.path();
            if p.is_file()
                && let Some(name) = p.file_name().and_then(|s| s.to_str())
                && (name.ends_with("_test.nix") || name.ends_with(".test.nix"))
            {
                found.insert(p);
            }
        }
    }
    let tests_dir = root.join("tests");
    if tests_dir.is_dir() {
        collect_test_nix_recursive(&tests_dir, 0, &mut found);
    }
    found.into_iter().collect()
}

fn collect_test_nix_recursive(dir: &Path, depth: usize, out: &mut BTreeSet<PathBuf>) {
    if depth > 4 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.filter_map(Result::ok) {
        let p = entry.path();
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') || matches!(name, "e2e" | "fixtures" | "node_modules" | "target") {
            continue;
        }
        if p.is_dir() {
            collect_test_nix_recursive(&p, depth + 1, out);
        } else if p.is_file()
            && (name.ends_with("_test.nix") || name.ends_with(".test.nix") || name == "tests.nix")
        {
            out.insert(p);
        }
    }
}

/// Compute a structured, human-friendly diff between two strict Nix `Value`s.
pub fn diff_nix_values(vm: &mut Vm, expected: Value, actual: Value) -> Vec<DiffLine> {
    let mut lines = Vec::new();
    diff_values_rec(vm, expected, actual, "", 0, &mut lines);
    lines
}

fn diff_values_rec(
    vm: &mut Vm,
    expected: Value,
    actual: Value,
    path: &str,
    depth: usize,
    out: &mut Vec<DiffLine>,
) {
    if depth > 16 || out.len() > 200 {
        return;
    }
    let Ok(ev) = vm.force(expected) else {
        return;
    };
    let Ok(av) = vm.force(actual) else {
        return;
    };
    let prefix = if path.is_empty() {
        String::new()
    } else {
        format!("{path}: ")
    };

    match (ev.tag(), av.tag()) {
        (ValueTag::AttrSet, ValueTag::AttrSet) => {
            let e_aid = ev.as_attrset().unwrap();
            let a_aid = av.as_attrset().unwrap();
            let mut e_map: BTreeMap<String, Value> = BTreeMap::new();
            for i in 0..vm.heap.attrset_len(e_aid) {
                let k = vm
                    .interner
                    .resolve(vm.heap.attrset_keys(e_aid)[i])
                    .to_owned();
                e_map.insert(k, vm.heap.attrset_values(e_aid)[i]);
            }
            let mut a_map: BTreeMap<String, Value> = BTreeMap::new();
            for i in 0..vm.heap.attrset_len(a_aid) {
                let k = vm
                    .interner
                    .resolve(vm.heap.attrset_keys(a_aid)[i])
                    .to_owned();
                a_map.insert(k, vm.heap.attrset_values(a_aid)[i]);
            }
            let all_keys: BTreeSet<&String> = e_map.keys().chain(a_map.keys()).collect();
            for k in all_keys {
                let child_path = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                match (e_map.get(k), a_map.get(k)) {
                    (Some(&ev_c), None) => {
                        let s = vm
                            .format_value(ev_c, true)
                            .unwrap_or_else(|_| "<err>".into());
                        out.push(DiffLine {
                            kind: DiffKind::Removed,
                            text: format!("- {child_path} = {s}  (missing in actual)"),
                        });
                    }
                    (None, Some(&av_c)) => {
                        let s = vm
                            .format_value(av_c, true)
                            .unwrap_or_else(|_| "<err>".into());
                        out.push(DiffLine {
                            kind: DiffKind::Added,
                            text: format!("+ {child_path} = {s}  (unexpected in actual)"),
                        });
                    }
                    (Some(&ev_c), Some(&av_c)) => {
                        let eq = vm.values_equal_public(ev_c, av_c).unwrap_or(false);
                        if !eq {
                            diff_values_rec(vm, ev_c, av_c, &child_path, depth + 1, out);
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        (ValueTag::List, ValueTag::List) => {
            let e_items = vm.heap.list(ev.as_list().unwrap()).to_vec();
            let a_items = vm.heap.list(av.as_list().unwrap()).to_vec();
            if e_items.len() != a_items.len() {
                out.push(DiffLine {
                    kind: DiffKind::Header,
                    text: format!(
                        "{prefix}list length mismatch: expected {}, got {}",
                        e_items.len(),
                        a_items.len()
                    ),
                });
            }
            let max_len = e_items.len().max(a_items.len());
            for i in 0..max_len {
                let child_path = format!("{path}[{i}]");
                match (e_items.get(i), a_items.get(i)) {
                    (Some(&ec), None) => {
                        let s = vm.format_value(ec, true).unwrap_or_else(|_| "<err>".into());
                        out.push(DiffLine {
                            kind: DiffKind::Removed,
                            text: format!("- {child_path} = {s}"),
                        });
                    }
                    (None, Some(&ac)) => {
                        let s = vm.format_value(ac, true).unwrap_or_else(|_| "<err>".into());
                        out.push(DiffLine {
                            kind: DiffKind::Added,
                            text: format!("+ {child_path} = {s}"),
                        });
                    }
                    (Some(&ec), Some(&ac)) => {
                        let eq = vm.values_equal_public(ec, ac).unwrap_or(false);
                        if !eq {
                            diff_values_rec(vm, ec, ac, &child_path, depth + 1, out);
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        (ValueTag::String, ValueTag::String) => {
            let es = vm
                .heap
                .get_str(ev, &vm.interner)
                .map(|(s, _)| s.to_owned())
                .unwrap_or_default();
            let as_ = vm
                .heap
                .get_str(av, &vm.interner)
                .map(|(s, _)| s.to_owned())
                .unwrap_or_default();
            if es.contains('\n') || as_.contains('\n') {
                if !path.is_empty() {
                    out.push(DiffLine {
                        kind: DiffKind::Header,
                        text: format!("string mismatch at {path}:"),
                    });
                }
                let elines: Vec<&str> = es.lines().collect();
                let alines: Vec<&str> = as_.lines().collect();
                let n = elines.len().max(alines.len());
                for i in 0..n {
                    match (elines.get(i), alines.get(i)) {
                        (Some(&el), Some(&al)) if el == al => {
                            out.push(DiffLine {
                                kind: DiffKind::Context,
                                text: format!("  {:>3} | {el}", i + 1),
                            });
                        }
                        (Some(&el), Some(&al)) => {
                            out.push(DiffLine {
                                kind: DiffKind::Removed,
                                text: format!("- {:>3} | {el}", i + 1),
                            });
                            out.push(DiffLine {
                                kind: DiffKind::Added,
                                text: format!("+ {:>3} | {al}", i + 1),
                            });
                        }
                        (Some(&el), None) => {
                            out.push(DiffLine {
                                kind: DiffKind::Removed,
                                text: format!("- {:>3} | {el}", i + 1),
                            });
                        }
                        (None, Some(&al)) => {
                            out.push(DiffLine {
                                kind: DiffKind::Added,
                                text: format!("+ {:>3} | {al}", i + 1),
                            });
                        }
                        (None, None) => {}
                    }
                }
            } else {
                out.push(DiffLine {
                    kind: DiffKind::Removed,
                    text: format!("- {prefix}{es:?}"),
                });
                out.push(DiffLine {
                    kind: DiffKind::Added,
                    text: format!("+ {prefix}{as_:?}"),
                });
            }
        }
        _ => {
            let es = vm.format_value(ev, true).unwrap_or_else(|_| "<err>".into());
            let as_ = vm.format_value(av, true).unwrap_or_else(|_| "<err>".into());
            out.push(DiffLine {
                kind: DiffKind::Removed,
                text: format!("- {prefix}{es}"),
            });
            out.push(DiffLine {
                kind: DiffKind::Added,
                text: format!("+ {prefix}{as_}"),
            });
        }
    }
}

/// Evaluate a single source into its list of test case paths, then run each case.
fn collect_and_run_source(source: &TestSource, opts: &TestOptions) -> (Vec<TestCaseResult>, usize) {
    let (results, filtered) = collect_and_run_source_inner(source, opts, false);
    let needs_drv_recording = results.iter().any(|r| {
        r.status == "error"
            && r.message
                .as_deref()
                .is_some_and(|m| m.contains("requires derivation recording"))
    });
    if needs_drv_recording {
        return collect_and_run_source_inner(source, opts, true);
    }
    (results, filtered)
}

fn collect_and_run_source_inner(
    source: &TestSource,
    opts: &TestOptions,
    record_drvs: bool,
) -> (Vec<TestCaseResult>, usize) {
    let mut vm = Vm::new();
    vm.record_drvs = record_drvs;
    for inc in &opts.include {
        if let Some((k, v)) = inc.split_once('=') {
            vm.add_search_path(k.to_owned(), PathBuf::from(v));
        } else {
            vm.add_search_path(String::new(), PathBuf::from(inc));
        }
    }
    for (k, v) in &opts.options {
        vm.config.apply_option(k, v);
    }
    for (name, target) in &opts.override_inputs {
        vm.flake_input_overrides
            .insert(name.clone(), target.clone());
    }

    let root_res = match source {
        TestSource::File(p) => vm.eval_file(p),
        TestSource::Expr(e) => vm.eval_str(e),
        TestSource::Flake(f) => {
            if let Some(inst) = parse_installable(f) {
                eval_installable(&mut vm, &inst, false)
            } else {
                vm.eval_file(Path::new(f))
            }
        }
    };

    let root_val = match root_res {
        Ok(v) => v,
        Err(e) => {
            return (
                vec![TestCaseResult {
                    name: source.label(),
                    source: source.label(),
                    status: "error".to_owned(),
                    duration_ms: 0.0,
                    message: Some(format!("failed loading test suite: {e}")),
                    diff: None,
                    expected: None,
                    actual: None,
                }],
                0,
            );
        }
    };

    // If root is a function `{ lib ? ..., ... }: { test... }`, call it with `{}` if all args have defaults
    let root_val = match vm.force(root_val) {
        Ok(v) if v.is_function() => match vm.call_with_attr_args(v, Vec::new()) {
            Ok(applied) => applied,
            Err(e) => {
                return (
                    vec![TestCaseResult {
                        name: source.label(),
                        source: source.label(),
                        status: "error".to_owned(),
                        duration_ms: 0.0,
                        message: Some(format!("test file is a function requiring arguments: {e}")),
                        diff: None,
                        expected: None,
                        actual: None,
                    }],
                    0,
                );
            }
        },
        Ok(v) => v,
        Err(e) => {
            return (
                vec![TestCaseResult {
                    name: source.label(),
                    source: source.label(),
                    status: "error".to_owned(),
                    duration_ms: 0.0,
                    message: Some(e.to_string()),
                    diff: None,
                    expected: None,
                    actual: None,
                }],
                0,
            );
        }
    };

    let mut discovered: Vec<(String, Value)> = Vec::new();
    let mut filtered_out = 0usize;
    collect_test_cases(&mut vm, root_val, "", &mut discovered);

    let mut results = Vec::new();
    for (name, case_val) in discovered {
        if let Some(ref flt) = opts.filter
            && !name.contains(flt.as_str())
        {
            filtered_out += 1;
            continue;
        }
        let res = run_single_case(&mut vm, &name, &source.label(), case_val);
        let failed = res.status != "passed";
        results.push(res);
        if failed && opts.fail_fast {
            break;
        }
    }
    (results, filtered_out)
}

fn collect_test_cases(vm: &mut Vm, val: Value, prefix: &str, out: &mut Vec<(String, Value)>) {
    let Ok(v) = vm.force(val) else {
        if !prefix.is_empty() {
            out.push((prefix.to_owned(), val));
        }
        return;
    };
    let Some(aid) = v.as_attrset() else {
        if !prefix.is_empty() {
            out.push((prefix.to_owned(), v));
        }
        return;
    };
    let expr_sym = vm.interner.intern("expr");
    let expected_sym = vm.interner.intern("expected");
    let exp_err_sym = vm.interner.intern("expectedError");

    // Is this attrset itself a single test case `{ expr = ...; expected = ...; }` or `{ expr = ...; expectedError = ...; }`?
    if vm.heap.attrset_get(aid, expr_sym).is_some()
        && (vm.heap.attrset_get(aid, expected_sym).is_some()
            || vm.heap.attrset_get(aid, exp_err_sym).is_some())
    {
        let name = if prefix.is_empty() {
            "<root>".to_owned()
        } else {
            prefix.to_owned()
        };
        out.push((name, v));
        return;
    }

    let len = vm.heap.attrset_len(aid);
    let mut pairs: Vec<(String, Value)> = Vec::with_capacity(len);
    for i in 0..len {
        let k = vm.interner.resolve(vm.heap.attrset_keys(aid)[i]).to_owned();
        pairs.push((k, vm.heap.attrset_values(aid)[i]));
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0));

    for (k, child) in pairs {
        let full = if prefix.is_empty() {
            k.clone()
        } else {
            format!("{prefix}.{k}")
        };
        if k.starts_with("test") {
            // Could be a leaf `{ expr, expected }`, a boolean assertion, OR a nested group of `test*`
            if let Ok(fc) = vm.force(child)
                && let Some(caid) = fc.as_attrset()
            {
                let is_leaf = vm.heap.attrset_get(caid, expr_sym).is_some()
                    && (vm.heap.attrset_get(caid, expected_sym).is_some()
                        || vm.heap.attrset_get(caid, exp_err_sym).is_some());
                if is_leaf {
                    out.push((full, fc));
                } else {
                    collect_test_cases(vm, fc, &full, out);
                }
            } else {
                out.push((full, child));
            }
        } else if let Ok(fc) = vm.force(child)
            && fc.as_attrset().is_some()
        {
            // Recurse into sub-suites (e.g. `{ math = { testAdd = ...; }; }`)
            collect_test_cases(vm, fc, &full, out);
        }
    }
}

fn error_kind_label(err: &EvalError) -> &'static str {
    match err {
        EvalError::Parse { .. } => "ParseError",
        EvalError::Compile { .. } => "CompileError",
        EvalError::Runtime { kind, .. } => match kind {
            jix_vm::RuntimeErrorKind::TypeError => "TypeError",
            jix_vm::RuntimeErrorKind::MissingAttribute => "MissingAttribute",
            jix_vm::RuntimeErrorKind::AssertionFailed => "AssertionError",
            jix_vm::RuntimeErrorKind::Thrown => "ThrownError",
            jix_vm::RuntimeErrorKind::Aborted => "AbortError",
            jix_vm::RuntimeErrorKind::InfiniteRecursion => "InfiniteRecursion",
            jix_vm::RuntimeErrorKind::DivisionByZero => "DivisionByZero",
            jix_vm::RuntimeErrorKind::IoError => "IoError",
            _ => "EvalError",
        },
    }
}

fn run_single_case(vm: &mut Vm, name: &str, source: &str, case_val: Value) -> TestCaseResult {
    let t0 = Instant::now();
    let forced = match vm.force(case_val) {
        Ok(v) => v,
        Err(e) => {
            return TestCaseResult {
                name: name.to_owned(),
                source: source.to_owned(),
                status: "error".to_owned(),
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                message: Some(e.to_string()),
                diff: None,
                expected: None,
                actual: None,
            };
        }
    };

    // Boolean leaf assertion (`testFoo = 1 + 1 == 2;`)
    if let Some(b) = forced.as_bool() {
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        return if b {
            TestCaseResult {
                name: name.to_owned(),
                source: source.to_owned(),
                status: "passed".to_owned(),
                duration_ms: dt,
                message: None,
                diff: None,
                expected: None,
                actual: None,
            }
        } else {
            TestCaseResult {
                name: name.to_owned(),
                source: source.to_owned(),
                status: "failed".to_owned(),
                duration_ms: dt,
                message: Some("boolean assertion evaluated to false".to_owned()),
                diff: Some(vec![
                    DiffLine {
                        kind: DiffKind::Removed,
                        text: "- true".to_owned(),
                    },
                    DiffLine {
                        kind: DiffKind::Added,
                        text: "+ false".to_owned(),
                    },
                ]),
                expected: Some("true".to_owned()),
                actual: Some("false".to_owned()),
            }
        };
    }

    let Some(aid) = forced.as_attrset() else {
        return TestCaseResult {
            name: name.to_owned(),
            source: source.to_owned(),
            status: "error".to_owned(),
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            message: Some(format!(
                "test case must be a bool or {{ expr; expected | expectedError; }}, got {}",
                forced.type_name()
            )),
            diff: None,
            expected: None,
            actual: None,
        };
    };

    let expr_sym = vm.interner.intern("expr");
    let expected_sym = vm.interner.intern("expected");
    let exp_err_sym = vm.interner.intern("expectedError");

    let Some(expr_val) = vm.heap.attrset_get(aid, expr_sym) else {
        return TestCaseResult {
            name: name.to_owned(),
            source: source.to_owned(),
            status: "error".to_owned(),
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            message: Some("test attrset missing 'expr'".to_owned()),
            diff: None,
            expected: None,
            actual: None,
        };
    };

    // Case A: `expectedError = { type ? "..."; msg ? "..."; };`
    if let Some(err_spec_val) = vm.heap.attrset_get(aid, exp_err_sym) {
        let mut expected_type: Option<String> = None;
        let mut expected_msg: Option<String> = None;
        if let Ok(ev) = vm.force(err_spec_val)
            && let Some(eaid) = ev.as_attrset()
        {
            let type_sym = vm.interner.intern("type");
            let msg_sym = vm.interner.intern("msg");
            if let Some(tv) = vm.heap.attrset_get(eaid, type_sym)
                && let Ok(ftv) = vm.force(tv)
                && let Some((s, _)) = vm.heap.get_str(ftv, &vm.interner)
            {
                expected_type = Some(s.to_owned());
            }
            if let Some(mv) = vm.heap.attrset_get(eaid, msg_sym)
                && let Ok(fmv) = vm.force(mv)
                && let Some((s, _)) = vm.heap.get_str(fmv, &vm.interner)
            {
                expected_msg = Some(s.to_owned());
            }
        }

        let eval_res = vm.format_value(expr_val, true);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        return match eval_res {
            Ok(rendered) => TestCaseResult {
                name: name.to_owned(),
                source: source.to_owned(),
                status: "failed".to_owned(),
                duration_ms: dt,
                message: Some(format!(
                    "expected error, but expression succeeded with: {rendered}"
                )),
                diff: None,
                expected: expected_msg.or(expected_type),
                actual: Some(rendered),
            },
            Err(e) => {
                let actual_type = error_kind_label(&e);
                let actual_msg = e.to_string();
                if let Some(ref want_t) = expected_type
                    && want_t != "EvalError"
                    && !actual_type.eq_ignore_ascii_case(want_t)
                    && !actual_type.contains(want_t.as_str())
                {
                    return TestCaseResult {
                        name: name.to_owned(),
                        source: source.to_owned(),
                        status: "failed".to_owned(),
                        duration_ms: dt,
                        message: Some(format!(
                            "error type mismatch: expected '{want_t}', got '{actual_type}' ({actual_msg})"
                        )),
                        diff: None,
                        expected: Some(want_t.clone()),
                        actual: Some(actual_type.to_owned()),
                    };
                }
                if let Some(ref want_m) = expected_msg {
                    let matched = Regex::new(want_m)
                        .map(|re| re.is_match(&actual_msg))
                        .unwrap_or_else(|_| actual_msg.contains(want_m.as_str()));
                    if !matched {
                        return TestCaseResult {
                            name: name.to_owned(),
                            source: source.to_owned(),
                            status: "failed".to_owned(),
                            duration_ms: dt,
                            message: Some(format!(
                                "error message did not match pattern '{want_m}'"
                            )),
                            diff: Some(vec![
                                DiffLine {
                                    kind: DiffKind::Removed,
                                    text: format!("- pattern: {want_m}"),
                                },
                                DiffLine {
                                    kind: DiffKind::Added,
                                    text: format!("+ actual:  {actual_msg}"),
                                },
                            ]),
                            expected: Some(want_m.clone()),
                            actual: Some(actual_msg),
                        };
                    }
                }
                TestCaseResult {
                    name: name.to_owned(),
                    source: source.to_owned(),
                    status: "passed".to_owned(),
                    duration_ms: dt,
                    message: None,
                    diff: None,
                    expected: None,
                    actual: None,
                }
            }
        };
    }

    // Case B: `{ expr = ...; expected = ...; }`
    let Some(expected_val) = vm.heap.attrset_get(aid, expected_sym) else {
        return TestCaseResult {
            name: name.to_owned(),
            source: source.to_owned(),
            status: "error".to_owned(),
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            message: Some("test attrset missing 'expected' or 'expectedError'".to_owned()),
            diff: None,
            expected: None,
            actual: None,
        };
    };

    let actual_fmt = match vm.format_value(expr_val, true) {
        Ok(s) => s,
        Err(e) => {
            return TestCaseResult {
                name: name.to_owned(),
                source: source.to_owned(),
                status: "error".to_owned(),
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                message: Some(format!("while evaluating 'expr': {e}")),
                diff: None,
                expected: None,
                actual: None,
            };
        }
    };
    let expected_fmt = match vm.format_value(expected_val, true) {
        Ok(s) => s,
        Err(e) => {
            return TestCaseResult {
                name: name.to_owned(),
                source: source.to_owned(),
                status: "error".to_owned(),
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                message: Some(format!("while evaluating 'expected': {e}")),
                diff: None,
                expected: None,
                actual: None,
            };
        }
    };

    let equal = vm
        .values_equal_public(expr_val, expected_val)
        .unwrap_or(actual_fmt == expected_fmt);
    let dt = t0.elapsed().as_secs_f64() * 1000.0;
    if equal {
        TestCaseResult {
            name: name.to_owned(),
            source: source.to_owned(),
            status: "passed".to_owned(),
            duration_ms: dt,
            message: None,
            diff: None,
            expected: None,
            actual: None,
        }
    } else {
        let diff = diff_nix_values(vm, expected_val, expr_val);
        TestCaseResult {
            name: name.to_owned(),
            source: source.to_owned(),
            status: "failed".to_owned(),
            duration_ms: dt,
            message: Some("assertion failed: expected != actual".to_owned()),
            diff: Some(diff),
            expected: Some(expected_fmt),
            actual: Some(actual_fmt),
        }
    }
}

pub fn execute_test_suite(opts: &TestOptions) -> TestSuiteReport {
    let t0 = Instant::now();
    let sources: Vec<TestSource> = if let Some(ref e) = opts.expr {
        vec![TestSource::Expr(e.clone())]
    } else if !opts.targets.is_empty() {
        opts.targets
            .iter()
            .map(|t| {
                let p = PathBuf::from(t);
                if p.exists() && !t.contains('#') {
                    TestSource::File(p)
                } else {
                    TestSource::Flake(t.clone())
                }
            })
            .collect()
    } else {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        discover_test_files(&cwd)
            .into_iter()
            .map(TestSource::File)
            .collect()
    };

    let num_threads = if opts.jobs > 0 {
        opts.jobs
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4)
    };

    let per_source: Vec<(Vec<TestCaseResult>, usize)> = if sources.len() <= 1 || num_threads <= 1 {
        sources
            .iter()
            .map(|s| collect_and_run_source(s, opts))
            .collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads.min(sources.len()))
            .stack_size(16 * 1024 * 1024)
            .build();
        match pool {
            Ok(p) => p.install(|| {
                sources
                    .par_iter()
                    .map(|s| collect_and_run_source(s, opts))
                    .collect()
            }),
            Err(_) => sources
                .iter()
                .map(|s| collect_and_run_source(s, opts))
                .collect(),
        }
    };

    let mut cases = Vec::new();
    let mut filtered_out = 0usize;
    for (mut c, f) in per_source {
        cases.append(&mut c);
        filtered_out += f;
    }

    let passed = cases.iter().filter(|c| c.status == "passed").count();
    let failed = cases.iter().filter(|c| c.status == "failed").count();
    let errors = cases.iter().filter(|c| c.status == "error").count();

    TestSuiteReport {
        passed,
        failed,
        errors,
        filtered_out,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        cases,
    }
}

pub fn render_junit_xml(report: &TestSuiteReport) -> String {
    let mut xml = String::new();
    let total = report.cases.len();
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str(&format!(
        "<testsuite name=\"jix test\" tests=\"{total}\" failures=\"{}\" errors=\"{}\" time=\"{:.4}\">\n",
        report.failed,
        report.errors,
        report.duration_ms / 1000.0
    ));
    for c in &report.cases {
        let cname = xml_escape(&c.source);
        let tname = xml_escape(&c.name);
        let secs = c.duration_ms / 1000.0;
        if c.status == "passed" {
            xml.push_str(&format!(
                "  <testcase classname=\"{cname}\" name=\"{tname}\" time=\"{secs:.4}\" />\n"
            ));
        } else {
            let tag = if c.status == "error" {
                "error"
            } else {
                "failure"
            };
            let msg = xml_escape(c.message.as_deref().unwrap_or("test failed"));
            let mut body = String::new();
            if let Some(ref diff) = c.diff {
                for l in diff {
                    body.push_str(&l.text);
                    body.push('\n');
                }
            }
            let body_esc = xml_escape(&body);
            xml.push_str(&format!(
                "  <testcase classname=\"{cname}\" name=\"{tname}\" time=\"{secs:.4}\">\n    <{tag} message=\"{msg}\">{body_esc}</{tag}>\n  </testcase>\n"
            ));
        }
    }
    xml.push_str("</testsuite>\n");
    xml
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn print_report(report: &TestSuiteReport, json: bool) {
    if json {
        if let Ok(s) = serde_json::to_string_pretty(report) {
            println!("{s}");
        }
        return;
    }
    let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let (green, red, yellow, cyan, dim, bold, reset) = if color {
        (
            "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[36m", "\x1b[2m", "\x1b[1m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    if report.cases.is_empty() {
        println!(
            "{yellow}No Nix tests found{reset} (pass a `.nix` file, `--expr`, flake attr `.#tests`, or create `*_test.nix` / `tests.nix`)."
        );
        return;
    }

    println!(
        "{bold}running {} test{}{reset}",
        report.cases.len(),
        if report.cases.len() == 1 { "" } else { "s" }
    );
    for c in &report.cases {
        match c.status.as_str() {
            "passed" => {
                println!(
                    "  {green}✓{reset} {} {dim}({:.2}ms){reset}",
                    c.name, c.duration_ms
                );
            }
            "failed" => {
                println!(
                    "  {red}✗{reset} {bold}{}{reset} {dim}({:.2}ms){reset}",
                    c.name, c.duration_ms
                );
            }
            _ => {
                println!(
                    "  {red}!{reset} {bold}{}{reset} {dim}[error] ({:.2}ms){reset}",
                    c.name, c.duration_ms
                );
            }
        }
    }

    let failures: Vec<&TestCaseResult> = report
        .cases
        .iter()
        .filter(|c| c.status != "passed")
        .collect();
    if !failures.is_empty() {
        println!("\n{bold}{red}failures:{reset}");
        for f in &failures {
            println!("\n{bold}---- {} ({}) ----{reset}", f.name, f.source);
            if let Some(ref msg) = f.message {
                println!("  {red}{msg}{reset}");
            }
            if let Some(ref diff) = f.diff {
                println!("  {dim}diff (- expected / + actual):{reset}");
                for line in diff {
                    match line.kind {
                        DiffKind::Removed => println!("    {red}{}{reset}", line.text),
                        DiffKind::Added => println!("    {green}{}{reset}", line.text),
                        DiffKind::Header => println!("    {cyan}{}{reset}", line.text),
                        DiffKind::Context => println!("    {dim}{}{reset}", line.text),
                    }
                }
            }
        }
    }

    let status_badge = if report.failed == 0 && report.errors == 0 {
        format!("{green}{bold}ok{reset}")
    } else {
        format!("{red}{bold}FAILED{reset}")
    };
    println!(
        "\ntest result: {status_badge}. {} passed; {} failed; {} errors; {} filtered out; finished in {:.2}ms",
        report.passed, report.failed, report.errors, report.filtered_out, report.duration_ms
    );
}

fn snapshot_nix_mtimes(root: &Path) -> BTreeMap<PathBuf, SystemTime> {
    let mut map = BTreeMap::new();
    fn walk(dir: &Path, depth: usize, out: &mut BTreeMap<PathBuf, SystemTime>) {
        if depth > 4 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in rd.filter_map(Result::ok) {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.') || matches!(name, "target" | "node_modules" | "result") {
                continue;
            }
            if p.is_dir() {
                walk(&p, depth + 1, out);
            } else if name.ends_with(".nix")
                && let Ok(meta) = std::fs::metadata(&p)
                && let Ok(mtime) = meta.modified()
            {
                out.insert(p, mtime);
            }
        }
    }
    walk(root, 0, &mut map);
    map
}

pub fn run_test_cmd(opts: TestOptions) -> ExitCode {
    if !opts.watch {
        let report = execute_test_suite(&opts);
        if let Some(ref junit_path) = opts.junit {
            let xml = render_junit_xml(&report);
            if let Err(e) = std::fs::write(junit_path, xml) {
                eprintln!(
                    "error: failed writing JUnit XML '{}': {e}",
                    junit_path.display()
                );
                return ExitCode::FAILURE;
            }
        }
        print_report(&report, opts.json);
        return if report.failed == 0 && report.errors == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut prev = snapshot_nix_mtimes(&cwd);
    loop {
        let report = execute_test_suite(&opts);
        print_report(&report, opts.json);
        eprintln!("\n[jix test --watch] waiting for .nix changes (Ctrl-C to stop)...");
        loop {
            std::thread::sleep(Duration::from_millis(350));
            let cur = snapshot_nix_mtimes(&cwd);
            if cur != prev {
                prev = cur;
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_opts(expr: &str) -> TestOptions {
        TestOptions {
            targets: Vec::new(),
            expr: Some(expr.to_owned()),
            filter: None,
            jobs: 2,
            fail_fast: false,
            watch: false,
            json: false,
            junit: None,
            include: Vec::new(),
            options: Vec::new(),
            override_inputs: Vec::new(),
        }
    }

    #[test]
    fn runs_passing_failing_expected_error_nested_and_boolean_tests() {
        let expr = r#"{
            testAdd = { expr = 1 + 2; expected = 3; };
            testBoolOk = (2 * 3 == 6);
            testAttrDiff = {
                expr = { a = 1; b = { x = 10; extra = true; }; };
                expected = { a = 1; b = { x = 20; missing = false; }; };
            };
            testExpectedErr = {
                expr = builtins.throw "kaboom: invalid input";
                expectedError = { type = "ThrownError"; msg = "kaboom"; };
            };
            testExpectedErrMissed = {
                expr = 42;
                expectedError = { msg = "should fail"; };
            };
            nested = {
                testStringDiff = {
                    expr = "line1\nline2_bad\nline3";
                    expected = "line1\nline2_ok\nline3";
                };
            };
        }"#;
        let report = execute_test_suite(&base_opts(expr));
        assert_eq!(report.passed, 3, "cases={:?}", report.cases);
        assert_eq!(report.failed, 3, "cases={:?}", report.cases);
        assert_eq!(report.errors, 0);

        let attr_fail = report
            .cases
            .iter()
            .find(|c| c.name == "testAttrDiff")
            .unwrap();
        let diff_text: String = attr_fail
            .diff
            .as_ref()
            .unwrap()
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(diff_text.contains("b.missing"), "{diff_text}");
        assert!(diff_text.contains("b.extra"), "{diff_text}");
        assert!(diff_text.contains("b.x"), "{diff_text}");

        let xml = render_junit_xml(&report);
        assert!(xml.contains("<testsuite name=\"jix test\" tests=\"6\" failures=\"3\""));
        assert!(xml.contains("nested.testStringDiff"));
    }

    #[test]
    fn filter_and_file_discovery_work() {
        let mut opts = base_opts(
            r#"{ testAlpha = { expr = 1; expected = 1; }; testBeta = { expr = 2; expected = 2; }; }"#,
        );
        opts.filter = Some("Beta".to_owned());
        let report = execute_test_suite(&opts);
        assert_eq!(report.passed, 1);
        assert_eq!(report.filtered_out, 1);
        assert_eq!(report.cases[0].name, "testBeta");
    }
}
