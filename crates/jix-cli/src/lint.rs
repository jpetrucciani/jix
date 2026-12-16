//! Built-in Nix static & performance linter (`jix lint`).
//!
//! Powered directly by `jix-syntax`'s flat arena AST — checks for dead bindings,
//! redundant `rec` attrsets, unpinned fetchers, expensive directory-copying string
//! interpolations (`${./.}` / `${pkgs.path}`), and empty `let ... in` blocks.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ariadne::{Color, Label, Report, ReportKind, Source};
use jix_syntax::{Ast, AttrSegment, Binding, Expr, ExprId, Param, Span, StringPart, parse};
use serde::Serialize;

/// A single static or performance lint finding with its exact source span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LintFinding {
    pub rule: &'static str,
    pub severity: &'static str,
    pub message: String,
    pub span: Span,
    pub help: Option<String>,
}

#[derive(Serialize)]
struct JsonLintFinding {
    file: String,
    rule: String,
    severity: String,
    message: String,
    line: usize,
    column: usize,
    span_start: u32,
    span_end: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    help: Option<String>,
}

/// Analyze a Nix source string and return core static/perf lint findings sorted by span.
///
/// Used by `jix lsp` (which runs `lsp_indicators` separately with LSP tags/quickfixes).
pub fn lint_source(src: &str) -> Vec<LintFinding> {
    let Ok(ast) = parse(src) else {
        return Vec::new();
    };
    let mut findings = Vec::new();
    visit_expr(&ast, src, ast.root, &mut findings);
    findings.sort_by_key(|f| (f.span.start, f.span.end, f.rule));
    findings
}

/// Full CLI linter entry point: combines core static/perf rules with the shared LSP
/// safety & dead-code checks (`nested-with`, `impure-search-path`, `legacy-let`,
/// `placeholder-hash`, `unused-flake-input`, `unreachable-branch`, `unused-at-param`,
/// single-arg `unused-lambda-param`, and `shadowed-variable`).
pub fn lint_source_with_path(src: &str, path: Option<&Path>) -> Vec<LintFinding> {
    let Ok(ast) = parse(src) else {
        return Vec::new();
    };
    let mut findings = Vec::new();
    visit_expr(&ast, src, ast.root, &mut findings);
    let mut seen: HashSet<(u32, u32, &'static str)> = findings
        .iter()
        .map(|f| (f.span.start, f.span.end, f.rule))
        .collect();
    for f in crate::lsp::collect_cli_indicator_lints(&ast, src, path) {
        if seen.insert((f.span.start, f.span.end, f.rule)) {
            findings.push(f);
        }
    }
    findings.sort_by_key(|f| (f.span.start, f.span.end, f.rule));
    findings
}

/// Lint one or more `.nix` files or directories recursively, printing either `ariadne`
/// diagnostics or JSON. Returns `ExitCode::FAILURE` on parse errors or (when
/// `deny_warnings` is true) on any warning.
pub fn run_lint(paths: &[PathBuf], json: bool, deny_warnings: bool) -> ExitCode {
    let files = collect_nix_files(paths);
    if files.is_empty() {
        if json {
            println!("[]");
        } else {
            eprintln!("jix lint: no .nix files found");
        }
        return ExitCode::SUCCESS;
    }

    let mut json_findings: Vec<JsonLintFinding> = Vec::new();
    let mut warning_count = 0usize;
    let mut hint_count = 0usize;
    let mut error_count = 0usize;

    for file in &files {
        let display = file.display().to_string();
        let src = match std::fs::read_to_string(file) {
            Ok(s) => s,
            Err(e) => {
                error_count += 1;
                if json {
                    json_findings.push(JsonLintFinding {
                        file: display,
                        rule: "io-error".to_owned(),
                        severity: "error".to_owned(),
                        message: format!("failed to read file: {e}"),
                        line: 1,
                        column: 1,
                        span_start: 0,
                        span_end: 0,
                        help: None,
                    });
                } else {
                    eprintln!("error: failed to read '{}': {e}", file.display());
                }
                continue;
            }
        };

        if let Err(err) = parse(&src) {
            error_count += 1;
            if json {
                let (line, column) = offset_to_line_col(&src, err.span.start as usize);
                json_findings.push(JsonLintFinding {
                    file: display,
                    rule: "parse-error".to_owned(),
                    severity: "error".to_owned(),
                    message: err.to_string(),
                    line,
                    column,
                    span_start: err.span.start,
                    span_end: err.span.end,
                    help: None,
                });
            } else {
                render_finding(
                    &display,
                    &src,
                    &LintFinding {
                        rule: "parse-error",
                        severity: "error",
                        message: err.to_string(),
                        span: err.span,
                        help: None,
                    },
                );
            }
            continue;
        }

        let findings = lint_source_with_path(&src, Some(file));
        for f in findings {
            match f.severity {
                "error" => error_count += 1,
                "hint" => hint_count += 1,
                _ => warning_count += 1,
            }
            if json {
                let (line, column) = offset_to_line_col(&src, f.span.start as usize);
                json_findings.push(JsonLintFinding {
                    file: display.clone(),
                    rule: f.rule.to_owned(),
                    severity: f.severity.to_owned(),
                    message: f.message,
                    line,
                    column,
                    span_start: f.span.start,
                    span_end: f.span.end,
                    help: f.help,
                });
            } else {
                render_finding(&display, &src, &f);
            }
        }
    }

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json_findings).unwrap_or_else(|_| "[]".to_owned())
        );
    } else if hint_count > 0 {
        eprintln!(
            "jix lint: checked {} file(s), {} warning(s), {} hint(s), {} error(s)",
            files.len(),
            warning_count,
            hint_count,
            error_count
        );
    } else {
        eprintln!(
            "jix lint: checked {} file(s), {} warning(s), {} error(s)",
            files.len(),
            warning_count,
            error_count
        );
    }

    if error_count > 0 || (deny_warnings && warning_count > 0) {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn render_finding(file_name: &str, src: &str, f: &LintFinding) {
    let len = src.len();
    let start = (f.span.start as usize).min(len);
    let end = (f.span.end as usize).max(start).min(len);
    let range = start..end;

    let (kind, color) = match f.severity {
        "error" => (ReportKind::Error, Color::Red),
        "hint" => (ReportKind::Advice, Color::Cyan),
        _ => (ReportKind::Warning, Color::Yellow),
    };

    let mut report = Report::build(kind, (file_name, range.clone()))
        .with_code(f.rule)
        .with_message(&f.message)
        .with_label(
            Label::new((file_name, range))
                .with_message(&f.message)
                .with_color(color),
        );
    if let Some(ref help) = f.help {
        report = report.with_help(help);
    }
    let _ = report.finish().eprint((file_name, Source::from(src)));
}

fn collect_nix_files(paths: &[PathBuf]) -> Vec<PathBuf> {
    let roots: Vec<PathBuf> = if paths.is_empty() {
        vec![PathBuf::from(".")]
    } else {
        paths.to_vec()
    };

    let mut out = Vec::new();
    for root in roots {
        if root.is_file() {
            out.push(root);
        } else if root.is_dir() {
            walk_nix_dir(&root, &mut out);
        } else {
            // Keep nonexistent explicit paths so run_lint reports the I/O error clearly
            out.push(root);
        }
    }
    out.sort();
    out.dedup();
    out
}

fn walk_nix_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            ".git" | "target" | "node_modules" | "result" | ".direnv"
        ) {
            continue;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            walk_nix_dir(&path, out);
        } else if ft.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e == "nix")
        {
            out.push(path);
        }
    }
}

fn offset_to_line_col(src: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(src.len());
    let prefix = &src[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let last_nl = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let col = prefix[last_nl..].chars().count() + 1;
    (line, col)
}

fn visit_expr(ast: &Ast, src: &str, id: ExprId, findings: &mut Vec<LintFinding>) {
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::Ident(_) | Expr::SearchPath(_) | Expr::Uri(_) => {}

        Expr::String(parts) => {
            check_perf_store_path_interp(ast, src, parts, findings);
            for part in ast.string_parts(parts) {
                if let StringPart::Interp(e) = *part {
                    visit_expr(ast, src, e, findings);
                }
            }
        }

        Expr::Path { parts, .. } => {
            for part in ast.string_parts(parts) {
                if let StringPart::Interp(e) = *part {
                    visit_expr(ast, src, e, findings);
                }
            }
        }

        Expr::List(items) => {
            for &e in ast.expr_list(items) {
                visit_expr(ast, src, e, findings);
            }
        }

        Expr::Unary { operand, .. } => visit_expr(ast, src, operand, findings),

        Expr::Binary { lhs, rhs, .. } => {
            visit_expr(ast, src, lhs, findings);
            visit_expr(ast, src, rhs, findings);
        }

        Expr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            visit_expr(ast, src, cond, findings);
            visit_expr(ast, src, then_branch, findings);
            visit_expr(ast, src, else_branch, findings);
        }

        Expr::Assert { cond, body } => {
            visit_expr(ast, src, cond, findings);
            visit_expr(ast, src, body, findings);
        }

        Expr::With { env, body } => {
            visit_expr(ast, src, env, findings);
            visit_expr(ast, src, body, findings);
        }

        Expr::Select {
            target,
            path,
            default,
        } => {
            visit_expr(ast, src, target, findings);
            visit_attr_segments(ast, src, path, findings);
            if let Some(d) = default {
                visit_expr(ast, src, d, findings);
            }
        }

        Expr::HasAttr { target, path } => {
            visit_expr(ast, src, target, findings);
            visit_attr_segments(ast, src, path, findings);
        }

        Expr::Apply { func, arg } => {
            check_unpinned_fetcher(ast, src, id, func, arg, findings);
            visit_expr(ast, src, func, findings);
            visit_expr(ast, src, arg, findings);
        }

        Expr::Lambda { param, body } => {
            check_unused_lambda_params(ast, src, param, body, findings);
            if let Param::Pattern { formals, .. } = param {
                for fp in ast.formal_params(formals) {
                    if let Some(def) = fp.default {
                        visit_expr(ast, src, def, findings);
                    }
                }
            }
            visit_expr(ast, src, body, findings);
        }

        Expr::LetIn { bindings, body } => {
            let bslice = ast.bindings(bindings);
            if bslice.is_empty() {
                findings.push(LintFinding {
                    rule: "empty-let",
                    severity: "warning",
                    message: "empty `let ... in` block has no bindings".to_owned(),
                    span: ast.span(id),
                    help: Some("remove the redundant `let ... in` wrapper".to_owned()),
                });
            } else {
                check_unused_let_bindings(ast, src, bindings, body, findings);
            }
            visit_bindings(ast, src, bindings, findings);
            visit_expr(ast, src, body, findings);
        }

        Expr::AttrSet {
            is_rec,
            is_legacy_let,
            bindings,
        } => {
            if is_rec && !is_legacy_let {
                check_redundant_rec(ast, src, id, bindings, findings);
            }
            visit_bindings(ast, src, bindings, findings);
        }
        Expr::LazySource(_) => {}
    }
}

fn visit_bindings(
    ast: &Ast,
    src: &str,
    bindings: jix_syntax::Range,
    findings: &mut Vec<LintFinding>,
) {
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, value, .. } => {
                visit_attr_segments(ast, src, path, findings);
                visit_expr(ast, src, value, findings);
            }
            Binding::Inherit { from, attrs, .. } => {
                if let Some(e) = from {
                    visit_expr(ast, src, e, findings);
                }
                visit_attr_segments(ast, src, attrs, findings);
            }
        }
    }
}

fn visit_attr_segments(
    ast: &Ast,
    src: &str,
    path: jix_syntax::Range,
    findings: &mut Vec<LintFinding>,
) {
    for seg in ast.attr_segments(path) {
        match *seg {
            AttrSegment::Ident(_) => {}
            AttrSegment::String { parts, .. } => {
                for p in ast.string_parts(parts) {
                    if let StringPart::Interp(e) = *p {
                        visit_expr(ast, src, e, findings);
                    }
                }
            }
            AttrSegment::Dynamic { expr, .. } => visit_expr(ast, src, expr, findings),
        }
    }
}

/// Rule: `unused-let-binding`
fn check_unused_let_bindings(
    ast: &Ast,
    src: &str,
    bindings: jix_syntax::Range,
    body: ExprId,
    findings: &mut Vec<LintFinding>,
) {
    // Map each bound name -> first definition span
    let mut defined: BTreeMap<&str, Span> = BTreeMap::new();
    // Per binding entry: (owned_names, free_vars_referenced_by_this_binding)
    let mut binding_refs: Vec<(HashSet<&str>, HashSet<&str>)> = Vec::new();

    for b in ast.bindings(bindings) {
        let mut owned = HashSet::new();
        let mut refs = HashSet::new();
        match *b {
            Binding::Attr { path, value, .. } => {
                let segs = ast.attr_segments(path);
                if let Some(AttrSegment::Ident(sp)) = segs.first() {
                    let name = sp.slice(src);
                    defined.entry(name).or_insert(*sp);
                    owned.insert(name);
                }
                collect_free_vars_segments(ast, src, path, &mut Vec::new(), &mut refs);
                collect_free_vars(ast, src, value, &mut Vec::new(), &mut refs);
            }
            Binding::Inherit { from, attrs, .. } => {
                for seg in ast.attr_segments(attrs) {
                    if let AttrSegment::Ident(sp) = *seg {
                        let name = sp.slice(src);
                        defined.entry(name).or_insert(sp);
                        owned.insert(name);
                    }
                }
                if let Some(from_expr) = from {
                    collect_free_vars(ast, src, from_expr, &mut Vec::new(), &mut refs);
                }
                collect_free_vars_segments(ast, src, attrs, &mut Vec::new(), &mut refs);
            }
        }
        binding_refs.push((owned, refs));
    }

    let mut body_refs = HashSet::new();
    collect_free_vars(ast, src, body, &mut Vec::new(), &mut body_refs);

    // Transitive reachability from `body` (and any intentionally `_`-prefixed bindings)
    // so dead binding chains like `let a = b; b = 1; in 0` flag BOTH `a` and `b`.
    let mut reachable: HashSet<&str> = body_refs;
    for &name in defined.keys() {
        if name.starts_with('_') {
            reachable.insert(name);
        }
    }
    loop {
        let mut changed = false;
        for (owned, refs) in &binding_refs {
            if owned.iter().any(|n| reachable.contains(n)) {
                for &r in refs {
                    if defined.contains_key(r) && reachable.insert(r) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    for (name, span) in defined {
        if name.starts_with('_') {
            continue;
        }
        if !reachable.contains(name) {
            findings.push(LintFinding {
                rule: "unused-let-binding",
                severity: "warning",
                message: format!("unused `let` binding `{name}`"),
                span,
                help: Some(format!(
                    "remove `{name}` or prefix it with `_` if intentionally unused"
                )),
            });
        }
    }
}

/// Rule: `unused-lambda-param`
fn check_unused_lambda_params(
    ast: &Ast,
    src: &str,
    param: Param,
    body: ExprId,
    findings: &mut Vec<LintFinding>,
) {
    let Param::Pattern {
        bind,
        formals,
        ellipsis,
    } = param
    else {
        return;
    };
    if ellipsis || bind.is_some() {
        return;
    }

    let formal_list = ast.formal_params(formals);
    if formal_list.is_empty() {
        return;
    }

    let mut body_refs = HashSet::new();
    collect_free_vars(ast, src, body, &mut Vec::new(), &mut body_refs);

    // Also collect references from each formal's default expression (a formal may be used in
    // another formal's default, e.g. `{ a, b ? a + 1 }: b`).
    let default_refs: Vec<HashSet<&str>> = formal_list
        .iter()
        .map(|fp| {
            let mut refs = HashSet::new();
            if let Some(def) = fp.default {
                collect_free_vars(ast, src, def, &mut Vec::new(), &mut refs);
            }
            refs
        })
        .collect();

    for (idx, fp) in formal_list.iter().enumerate() {
        let name = fp.name.slice(src);
        if name.starts_with('_') {
            continue;
        }
        let used_in_body = body_refs.contains(name);
        let used_in_other_default = default_refs
            .iter()
            .enumerate()
            .any(|(j, refs)| j != idx && refs.contains(name));
        if !used_in_body && !used_in_other_default {
            findings.push(LintFinding {
                rule: "unused-lambda-param",
                severity: "warning",
                message: format!("unused lambda parameter `{name}`"),
                span: fp.name,
                help: Some(format!(
                    "remove `{name}` from the argument pattern or prefix it with `_`"
                )),
            });
        }
    }
}

/// Rule: `redundant-rec`
fn check_redundant_rec(
    ast: &Ast,
    src: &str,
    expr_id: ExprId,
    bindings: jix_syntax::Range,
    findings: &mut Vec<LintFinding>,
) {
    let mut bound_names: HashSet<&str> = HashSet::new();
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, .. } => {
                if let Some(AttrSegment::Ident(sp)) = ast.attr_segments(path).first() {
                    bound_names.insert(sp.slice(src));
                }
            }
            Binding::Inherit { attrs, .. } => {
                for seg in ast.attr_segments(attrs) {
                    if let AttrSegment::Ident(sp) = *seg {
                        bound_names.insert(sp.slice(src));
                    }
                }
            }
        }
    }

    let mut refs_inside = HashSet::new();
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, value, .. } => {
                collect_free_vars_segments(ast, src, path, &mut Vec::new(), &mut refs_inside);
                collect_free_vars(ast, src, value, &mut Vec::new(), &mut refs_inside);
            }
            Binding::Inherit { from, attrs, .. } => {
                // Note: `inherit x;` (from: None) references the ENCLOSING scope, not siblings.
                if let Some(e) = from {
                    collect_free_vars(ast, src, e, &mut Vec::new(), &mut refs_inside);
                }
                collect_free_vars_segments(ast, src, attrs, &mut Vec::new(), &mut refs_inside);
            }
        }
    }

    let any_ref = bound_names.iter().any(|name| refs_inside.contains(name));
    if !any_ref {
        findings.push(LintFinding {
            rule: "redundant-rec",
            severity: "warning",
            message: "`rec` attribute set does not reference any of its own bindings".to_owned(),
            span: ast.span(expr_id),
            help: Some(
                "remove `rec` to simplify evaluation and avoid extra thunk indirection".to_owned(),
            ),
        });
    }
}

/// Rule: `unpinned-fetcher`
fn check_unpinned_fetcher(
    ast: &Ast,
    src: &str,
    apply_id: ExprId,
    func: ExprId,
    arg: ExprId,
    findings: &mut Vec<LintFinding>,
) {
    let fetcher_name = match ast.expr(func) {
        Expr::Ident(sp) => {
            let n = sp.slice(src);
            if matches!(n, "fetchTarball" | "fetchGit" | "fetchurl") {
                Some(n)
            } else {
                None
            }
        }
        Expr::Select { path, .. } => {
            if let Some(AttrSegment::Ident(sp)) = ast.attr_segments(path).last() {
                let n = sp.slice(src);
                if matches!(n, "fetchTarball" | "fetchGit" | "fetchurl") {
                    Some(n)
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };

    let Some(fetcher) = fetcher_name else {
        return;
    };

    match ast.expr(arg) {
        Expr::String(_) | Expr::Uri(_) => {
            findings.push(LintFinding {
                rule: "unpinned-fetcher",
                severity: "warning",
                message: format!(
                    "unpinned `{fetcher}` call with a plain URL (not reproducible)"
                ),
                span: ast.span(apply_id),
                help: Some(
                    "pass an attribute set with `url` and `sha256` / `hash` (or `rev` for `fetchGit`)"
                        .to_owned(),
                ),
            });
        }
        Expr::AttrSet { bindings, .. } => {
            let mut has_pin = false;
            for b in ast.bindings(bindings) {
                match *b {
                    Binding::Attr { path, .. } => {
                        if let Some(AttrSegment::Ident(sp)) = ast.attr_segments(path).first()
                            && is_pin_attr(fetcher, sp.slice(src))
                        {
                            has_pin = true;
                            break;
                        }
                    }
                    Binding::Inherit { attrs, .. } => {
                        for seg in ast.attr_segments(attrs) {
                            if let AttrSegment::Ident(sp) = *seg
                                && is_pin_attr(fetcher, sp.slice(src))
                            {
                                has_pin = true;
                                break;
                            }
                        }
                    }
                }
            }
            if !has_pin {
                findings.push(LintFinding {
                    rule: "unpinned-fetcher",
                    severity: "warning",
                    message: format!(
                        "unpinned `{fetcher}` call is missing `sha256`, `hash`, or `rev`"
                    ),
                    span: ast.span(apply_id),
                    help: Some(
                        "add `sha256` / `hash` (or `rev` for `fetchGit`) for reproducible builds"
                            .to_owned(),
                    ),
                });
            }
        }
        _ => {}
    }
}

fn is_pin_attr(fetcher: &str, attr: &str) -> bool {
    match fetcher {
        "fetchGit" => matches!(attr, "rev" | "sha256" | "hash" | "narHash"),
        _ => matches!(attr, "sha256" | "hash" | "narHash" | "outputHash"),
    }
}

/// Rule: `perf-store-path-interp`
fn check_perf_store_path_interp(
    ast: &Ast,
    src: &str,
    parts: jix_syntax::Range,
    findings: &mut Vec<LintFinding>,
) {
    for part in ast.string_parts(parts) {
        let StringPart::Interp(e) = *part else {
            continue;
        };
        if let Some(kind) = detect_expensive_store_path(ast, src, e) {
            let (message, help) = match kind {
                ExpensivePathKind::DotDir => (
                    "interpolating `./.` into a string copies and NAR-hashes the entire directory into `/nix/store`".to_owned(),
                    "use `builtins.path` / `lib.fileset` or reference a specific file instead".to_owned(),
                ),
                ExpensivePathKind::PkgsPath => (
                    "interpolating `pkgs.path` into a string triggers a full nixpkgs directory NAR copy".to_owned(),
                    "avoid string-interpolating `pkgs.path`; import specific files or pass store paths directly".to_owned(),
                ),
            };
            findings.push(LintFinding {
                rule: "perf-store-path-interp",
                severity: "warning",
                message,
                span: ast.span(e),
                help: Some(help),
            });
        }
    }
}

enum ExpensivePathKind {
    DotDir,
    PkgsPath,
}

fn detect_expensive_store_path(ast: &Ast, src: &str, id: ExprId) -> Option<ExpensivePathKind> {
    match ast.expr(id) {
        Expr::Path { is_home: false, .. } => {
            let raw = ast.span(id).slice(src).trim();
            if raw == "./." || raw == "." || raw == "./" || raw.ends_with("/.") {
                Some(ExpensivePathKind::DotDir)
            } else {
                None
            }
        }
        Expr::Select { target, path, .. } => {
            let segs = ast.attr_segments(path);
            let is_path_attr =
                matches!(segs.last(), Some(AttrSegment::Ident(sp)) if sp.slice(src) == "path");
            if is_path_attr && is_pkgs_expr(ast, src, target) {
                Some(ExpensivePathKind::PkgsPath)
            } else {
                None
            }
        }
        Expr::Apply { func, arg } => {
            let is_to_string = match ast.expr(func) {
                Expr::Ident(sp) => sp.slice(src) == "toString",
                Expr::Select { path, .. } => {
                    matches!(ast.attr_segments(path).last(), Some(AttrSegment::Ident(sp)) if sp.slice(src) == "toString")
                }
                _ => false,
            };
            if is_to_string {
                detect_expensive_store_path(ast, src, arg)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_pkgs_expr(ast: &Ast, src: &str, id: ExprId) -> bool {
    match ast.expr(id) {
        Expr::Ident(sp) => sp.slice(src) == "pkgs",
        Expr::Select { path, .. } => {
            matches!(ast.attr_segments(path).last(), Some(AttrSegment::Ident(sp)) if sp.slice(src) == "pkgs")
        }
        _ => false,
    }
}

/// Collect all free variable names referenced inside `id` (respecting lexical shadowing).
fn collect_free_vars<'a>(
    ast: &Ast,
    src: &'a str,
    id: ExprId,
    shadowed: &mut Vec<HashSet<&'a str>>,
    out: &mut HashSet<&'a str>,
) {
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::SearchPath(_) | Expr::Uri(_) => {}
        Expr::Ident(sp) => {
            let name = sp.slice(src);
            if !shadowed.iter().any(|s| s.contains(name)) {
                out.insert(name);
            }
        }
        Expr::String(parts) | Expr::Path { parts, .. } => {
            for p in ast.string_parts(parts) {
                if let StringPart::Interp(e) = *p {
                    collect_free_vars(ast, src, e, shadowed, out);
                }
            }
        }
        Expr::List(items) => {
            for &e in ast.expr_list(items) {
                collect_free_vars(ast, src, e, shadowed, out);
            }
        }
        Expr::Unary { operand, .. } => collect_free_vars(ast, src, operand, shadowed, out),
        Expr::Binary { lhs, rhs, .. } => {
            collect_free_vars(ast, src, lhs, shadowed, out);
            collect_free_vars(ast, src, rhs, shadowed, out);
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_free_vars(ast, src, cond, shadowed, out);
            collect_free_vars(ast, src, then_branch, shadowed, out);
            collect_free_vars(ast, src, else_branch, shadowed, out);
        }
        Expr::Assert { cond, body } | Expr::With { env: cond, body } => {
            collect_free_vars(ast, src, cond, shadowed, out);
            collect_free_vars(ast, src, body, shadowed, out);
        }
        Expr::Apply { func, arg } => {
            collect_free_vars(ast, src, func, shadowed, out);
            collect_free_vars(ast, src, arg, shadowed, out);
        }
        Expr::Select {
            target,
            path,
            default,
        } => {
            collect_free_vars(ast, src, target, shadowed, out);
            collect_free_vars_segments(ast, src, path, shadowed, out);
            if let Some(d) = default {
                collect_free_vars(ast, src, d, shadowed, out);
            }
        }
        Expr::HasAttr { target, path } => {
            collect_free_vars(ast, src, target, shadowed, out);
            collect_free_vars_segments(ast, src, path, shadowed, out);
        }
        Expr::Lambda { param, body } => {
            let mut frame = HashSet::new();
            match param {
                Param::Ident(sp) => {
                    frame.insert(sp.slice(src));
                }
                Param::Pattern { bind, formals, .. } => {
                    if let Some(b) = bind {
                        frame.insert(b.slice(src));
                    }
                    for fp in ast.formal_params(formals) {
                        frame.insert(fp.name.slice(src));
                    }
                }
            }
            shadowed.push(frame);
            if let Param::Pattern { formals, .. } = param {
                for fp in ast.formal_params(formals) {
                    if let Some(def) = fp.default {
                        collect_free_vars(ast, src, def, shadowed, out);
                    }
                }
            }
            collect_free_vars(ast, src, body, shadowed, out);
            shadowed.pop();
        }
        Expr::LetIn { bindings, body } => {
            collect_free_vars_recursive_bindings(ast, src, bindings, Some(body), shadowed, out);
        }
        Expr::AttrSet {
            is_rec,
            is_legacy_let,
            bindings,
        } => {
            if is_rec || is_legacy_let {
                collect_free_vars_recursive_bindings(ast, src, bindings, None, shadowed, out);
            } else {
                for b in ast.bindings(bindings) {
                    match *b {
                        Binding::Attr { path, value, .. } => {
                            collect_free_vars_segments(ast, src, path, shadowed, out);
                            collect_free_vars(ast, src, value, shadowed, out);
                        }
                        Binding::Inherit { from, attrs, .. } => {
                            if let Some(e) = from {
                                collect_free_vars(ast, src, e, shadowed, out);
                            } else {
                                for seg in ast.attr_segments(attrs) {
                                    if let AttrSegment::Ident(sp) = *seg {
                                        let name = sp.slice(src);
                                        if !shadowed.iter().any(|s| s.contains(name)) {
                                            out.insert(name);
                                        }
                                    }
                                }
                            }
                            collect_free_vars_segments(ast, src, attrs, shadowed, out);
                        }
                    }
                }
            }
        }
        Expr::LazySource(_) => {}
    }
}

fn collect_free_vars_recursive_bindings<'a>(
    ast: &Ast,
    src: &'a str,
    bindings: jix_syntax::Range,
    body: Option<ExprId>,
    shadowed: &mut Vec<HashSet<&'a str>>,
    out: &mut HashSet<&'a str>,
) {
    let mut frame = HashSet::new();
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, .. } => {
                if let Some(AttrSegment::Ident(sp)) = ast.attr_segments(path).first() {
                    frame.insert(sp.slice(src));
                }
            }
            Binding::Inherit { from, attrs, .. } => {
                for seg in ast.attr_segments(attrs) {
                    if let AttrSegment::Ident(sp) = *seg {
                        let name = sp.slice(src);
                        // Plain `inherit x;` reads `x` from the ENCLOSING scope!
                        if from.is_none() && !shadowed.iter().any(|s| s.contains(name)) {
                            out.insert(name);
                        }
                        frame.insert(name);
                    }
                }
            }
        }
    }
    shadowed.push(frame);
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, value, .. } => {
                collect_free_vars_segments(ast, src, path, shadowed, out);
                collect_free_vars(ast, src, value, shadowed, out);
            }
            Binding::Inherit { from, attrs, .. } => {
                if let Some(e) = from {
                    collect_free_vars(ast, src, e, shadowed, out);
                }
                collect_free_vars_segments(ast, src, attrs, shadowed, out);
            }
        }
    }
    if let Some(b) = body {
        collect_free_vars(ast, src, b, shadowed, out);
    }
    shadowed.pop();
}

fn collect_free_vars_segments<'a>(
    ast: &Ast,
    src: &'a str,
    path: jix_syntax::Range,
    shadowed: &mut Vec<HashSet<&'a str>>,
    out: &mut HashSet<&'a str>,
) {
    for seg in ast.attr_segments(path) {
        match *seg {
            AttrSegment::Ident(_) => {}
            AttrSegment::String { parts, .. } => {
                for p in ast.string_parts(parts) {
                    if let StringPart::Interp(e) = *p {
                        collect_free_vars(ast, src, e, shadowed, out);
                    }
                }
            }
            AttrSegment::Dynamic { expr, .. } => {
                collect_free_vars(ast, src, expr, shadowed, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules(src: &str) -> Vec<&'static str> {
        lint_source(src).into_iter().map(|f| f.rule).collect()
    }

    #[test]
    fn rule_unused_let_binding() {
        assert_eq!(rules("let x = 1; y = 2; in x"), vec!["unused-let-binding"]);
        // Sibling usage counts as used
        assert!(rules("let x = 1; y = x + 1; in y").is_empty());
        // Underscore-prefixed binding is allowed
        assert!(rules("let _ignored = 1; x = 2; in x").is_empty());
        // Shadowed outer binding is unused!
        assert_eq!(
            rules("let x = 1; in let x = 2; in x"),
            vec!["unused-let-binding"]
        );
        // Transitively dead binding chain flags BOTH `a` and `b`
        assert_eq!(
            rules("let a = b; b = 1; c = 2; in c"),
            vec!["unused-let-binding", "unused-let-binding"]
        );
        // Self-recursive dead binding is also flagged
        assert_eq!(rules("let f = x: f x; in 1"), vec!["unused-let-binding"]);
    }

    #[test]
    fn rule_unused_lambda_param() {
        assert_eq!(
            rules("{ pkgs, lib }: pkgs.hello"),
            vec!["unused-lambda-param"]
        );
        // Ellipsis or @args suppresses unused-lambda-param
        assert!(rules("{ pkgs, lib, ... }: pkgs.hello").is_empty());
        assert!(rules("args@{ pkgs, lib }: args.pkgs.hello").is_empty());
        // Used in another formal's default value counts as used
        assert!(rules("{ a, b ? a + 1 }: b").is_empty());
    }

    #[test]
    fn rule_redundant_rec() {
        assert_eq!(rules("rec { a = 1; b = 2; }"), vec!["redundant-rec"]);
        assert!(rules("rec { a = 1; b = a + 1; }").is_empty());
        assert!(rules("{ a = 1; b = 2; }").is_empty());
    }

    #[test]
    fn rule_unpinned_fetcher() {
        assert_eq!(
            rules(r#"builtins.fetchTarball "https://example.com/a.tar.gz""#),
            vec!["unpinned-fetcher"]
        );
        assert_eq!(
            rules(r#"fetchGit { url = "https://example.com/repo.git"; }"#),
            vec!["unpinned-fetcher"]
        );
        assert_eq!(
            rules(r#"fetchurl { url = "https://example.com/file"; }"#),
            vec!["unpinned-fetcher"]
        );
        // Pinned versions pass cleanly
        assert!(
            rules(
                r#"builtins.fetchTarball { url = "https://example.com/a.tar.gz"; sha256 = "000"; }"#
            )
            .is_empty()
        );
        assert!(
            rules(r#"fetchGit { url = "https://example.com/repo.git"; rev = "abcdef"; }"#)
                .is_empty()
        );
        assert!(
            rules(r#"pkgs.fetchurl { url = "https://example.com/file"; hash = "sha256-xyz"; }"#)
                .is_empty()
        );
    }

    #[test]
    fn rule_perf_store_path_interp() {
        assert_eq!(rules(r#""${./.}""#), vec!["perf-store-path-interp"]);
        assert_eq!(
            rules(r#"pkgs: "${pkgs.path}/lib""#),
            vec!["perf-store-path-interp"]
        );
        // Specific file interpolation is fine
        assert!(rules(r#""${./Cargo.toml}""#).is_empty());
    }

    #[test]
    fn rule_empty_let() {
        assert_eq!(rules("let in 42"), vec!["empty-let"]);
    }

    #[test]
    fn cli_indicator_rules_cover_safety_and_dead_code() {
        let with_path = |src: &str, path: Option<&str>| -> Vec<&'static str> {
            lint_source_with_path(src, path.map(Path::new))
                .into_iter()
                .map(|f| f.rule)
                .collect()
        };

        assert!(with_path("with a; with b; x", None).contains(&"nested-with"));
        assert!(with_path("let { body = 1; }", None).contains(&"legacy-let"));
        assert!(with_path(r#"{ hash = lib.fakeHash; }"#, None).contains(&"placeholder-hash"));
        assert!(with_path("if true then 1 else 2", None).contains(&"unreachable-branch"));
        assert!(with_path("lib.mkIf false { a = 1; }", None).contains(&"unreachable-branch"));
        assert!(with_path("args@{ pkgs, ... }: pkgs.hello", None).contains(&"unused-at-param"));
        assert!(with_path("x: 42", None).contains(&"unused-lambda-param"));
        assert!(
            with_path("let x = 1; in let x = x + 1; in x", None).contains(&"shadowed-variable")
        );

        let flake_src = r#"{
            inputs.nixpkgs.url = "github:NixOS/nixpkgs";
            inputs.unused.url = "github:NixOS/nixpkgs";
            outputs = { self, nixpkgs }: { x = import <nixpkgs> {}; };
        }"#;
        let flake_rules = with_path(flake_src, Some("flake.nix"));
        assert!(flake_rules.contains(&"unused-flake-input"));
        assert!(flake_rules.contains(&"impure-search-path"));
    }
}
