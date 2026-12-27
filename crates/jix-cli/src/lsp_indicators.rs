//! High-signal visual LSP indicators, Code Lenses, Color Swatches, `inlayHint/resolve`,
//! and static/live Nix safety diagnostics for `jix lsp`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use jix_ir::GLOBAL_NAMES;
use jix_syntax::{Ast, AttrSegment, Binding, Expr, ExprId, Param, Span, StringPart, parse};
use serde_json::{Value as Json, json};

use super::extras::{
    ExtraDiagFinding, FOD_HASH_ATTRS, LspRuntimeSettings, enclosing_with_envs_at,
    expr_to_dotted_segments, format_relative_age, is_bool_literal, is_placeholder_hash_expr,
    merge_lsp_config, static_string_literal,
};
use super::*;

// --- 1. Static Unused, Dead-Code, Shadowing, Placeholder-Hash & Nix Safety Diagnostics ---

/// Boilerplate Nix module/overlay parameter names that are commonly nested across modules
/// (e.g. `flake.nix` defining inline `nixosModules` with `{ pkgs, lib, ... }:`).
const SHADOW_EXEMPT_PARAM_NAMES: &[&str] = &[
    "self", "super", "final", "prev", "pkgs", "lib", "config", "inputs", "outputs", "system",
    "name", "value",
];

pub(super) fn collect_indicator_diagnostics(
    uri: &str,
    ast: &Ast,
    src: &str,
    include_lint: bool,
) -> Vec<ExtraDiagFinding> {
    let mut out = Vec::new();
    let scopes = analyze_scopes(ast, src);

    // Always surface placeholder-hash warnings (independent of style lint) so the user
    // immediately sees a yellow squiggly + Quick Fix + clickable Code Lens.
    collect_placeholder_hash_findings(ast, src, &mut out);

    // Nix safety warnings: nested `with`, impure `<...>` in flakes, legacy `let { body = ...; }`
    collect_nix_safety_findings(uri, ast, src, &mut out);

    // Static eval-performance hints: accidental nixpkgs re-import in modules, IFD yq/python YAML shells
    collect_eval_perf_hints(uri, ast, src, &mut out);

    if include_lint {
        collect_unused_and_dead_findings(uri, ast, src, &scopes, &mut out);
        collect_shadowed_variable_findings(uri, ast, src, &mut out);
    }

    out
}

/// Emit yellow warning squigglies on placeholder hashes (`lib.fakeHash`, `""`, `"sha256-AAAA..."`, etc.)
/// inside FOD hash attributes so Quick Fix (`Cmd+.`) and Code Lens are immediately discoverable.
fn collect_placeholder_hash_findings(ast: &Ast, src: &str, out: &mut Vec<ExtraDiagFinding>) {
    for b in &ast.bindings {
        let Binding::Attr { path, value, .. } = *b else {
            continue;
        };
        let segs = ast.attr_segments(path);
        let Some(&last) = segs.last() else {
            continue;
        };
        let Some(attr) = attr_segment_static_name(ast, last, src) else {
            continue;
        };
        if FOD_HASH_ATTRS.contains(&attr.as_str()) && is_placeholder_hash_expr(ast, src, value) {
            out.push(ExtraDiagFinding {
                code: "placeholder-hash",
                severity: 2,
                span: ast.span(value),
                message: format!(
                    "placeholder hash in `{attr}` — use Code Lens or Quick Fix to compute via `jix fix-hash`"
                ),
                tags: Vec::new(),
                quickfix: None,
                related: Vec::new(),
            });
        }
    }
}

/// Collect unused single-arg lambdas, unused `@args` bindings, unused `flake.nix` inputs,
/// and unreachable `if true`/`if false`/`mkIf false` branches — all tagged with
/// `DiagnosticTag::Unnecessary` (`[1]`) so editors grey/dim them out cleanly.
fn collect_unused_and_dead_findings(
    uri: &str,
    ast: &Ast,
    src: &str,
    scopes: &ScopeAnalysis,
    out: &mut Vec<ExtraDiagFinding>,
) {
    let mut used_syms: HashSet<usize> = HashSet::new();
    for occ in &scopes.occurrences {
        if occ.kind != OccurrenceKind::Decl {
            used_syms.insert(occ.symbol_id);
        }
    }

    for (idx, expr) in ast.exprs.iter().enumerate() {
        let expr_span = ast.spans[idx];
        match *expr {
            // 1. Unused single-ident lambda param: `x: 42`
            Expr::Lambda {
                param: Param::Ident(sp),
                ..
            } => {
                let name = sp.slice(src);
                if name.starts_with('_') {
                    continue;
                }
                if let Some(sym_id) = scopes
                    .occurrences
                    .iter()
                    .find(|o| o.kind == OccurrenceKind::Decl && o.span == sp)
                    .map(|o| o.symbol_id)
                    && !used_syms.contains(&sym_id)
                {
                    out.push(ExtraDiagFinding {
                        code: "unused-lambda-param",
                        severity: 2,
                        span: sp,
                        message: format!("unused lambda parameter `{name}`"),
                        tags: vec![1], // DiagnosticTag::Unnecessary
                        quickfix: Some((
                            format!("Prefix unused parameter `{name}` with `_`"),
                            sp,
                            format!("_{name}"),
                        )),
                        related: Vec::new(),
                    });
                }
            }
            // 2. Unused `@args` pattern binding: `args@{ pkgs, ... }: pkgs.hello`
            Expr::Lambda {
                param: Param::Pattern {
                    bind: Some(bsp), ..
                },
                ..
            } => {
                let name = bsp.slice(src);
                if name.starts_with('_') {
                    continue;
                }
                if let Some(sym_id) = scopes
                    .occurrences
                    .iter()
                    .find(|o| o.kind == OccurrenceKind::Decl && o.span == bsp)
                    .map(|o| o.symbol_id)
                    && !used_syms.contains(&sym_id)
                {
                    out.push(ExtraDiagFinding {
                        code: "unused-at-param",
                        severity: 4, // Hint (dimmed cleanly)
                        span: bsp,
                        message: format!("unused `@`-pattern binding `{name}`"),
                        tags: vec![1], // DiagnosticTag::Unnecessary
                        quickfix: Some((
                            format!("Prefix unused `@`-binding `{name}` with `_`"),
                            bsp,
                            format!("_{name}"),
                        )),
                        related: Vec::new(),
                    });
                }
            }
            // 3. Dead `if true` / `if false` branches
            Expr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                match is_bool_literal(ast, src, cond) {
                    Some(true) => {
                        let keep = ast.span(then_branch).slice(src).to_owned();
                        out.push(ExtraDiagFinding {
                            code: "unreachable-branch",
                            severity: 4,
                            span: ast.span(else_branch),
                            message: "unreachable `else` branch (condition is always `true`)"
                                .to_owned(),
                            tags: vec![1], // DiagnosticTag::Unnecessary
                            quickfix: Some((
                                "Replace `if true` with `then` branch".to_owned(),
                                expr_span,
                                keep,
                            )),
                            related: Vec::new(),
                        });
                    }
                    Some(false) => {
                        let keep = ast.span(else_branch).slice(src).to_owned();
                        out.push(ExtraDiagFinding {
                            code: "unreachable-branch",
                            severity: 4,
                            span: ast.span(then_branch),
                            message: "unreachable `then` branch (condition is always `false`)"
                                .to_owned(),
                            tags: vec![1], // DiagnosticTag::Unnecessary
                            quickfix: Some((
                                "Replace `if false` with `else` branch".to_owned(),
                                expr_span,
                                keep,
                            )),
                            related: Vec::new(),
                        });
                    }
                    None => {}
                }
            }
            // 4. Dead `lib.mkIf false { ... }` / `mkIf false { ... }` branches
            Expr::Apply { func, arg } => {
                if let Expr::Apply {
                    func: inner_fn,
                    arg: cond_arg,
                } = ast.expr(func)
                    && is_mk_if_callee(ast, src, inner_fn)
                    && is_bool_literal(ast, src, cond_arg) == Some(false)
                {
                    out.push(ExtraDiagFinding {
                        code: "unreachable-branch",
                        severity: 4,
                        span: ast.span(arg),
                        message: "unreachable `mkIf false` branch (block is never enabled)"
                            .to_owned(),
                        tags: vec![1], // DiagnosticTag::Unnecessary
                        quickfix: None,
                        related: Vec::new(),
                    });
                }
            }
            _ => {}
        }
    }

    // 5. Unused `flake.nix` inputs
    collect_unused_flake_input_findings(uri, ast, src, out);
}

fn is_mk_if_callee(ast: &Ast, src: &str, id: ExprId) -> bool {
    match ast.expr(id) {
        Expr::Ident(sp) => sp.slice(src) == "mkIf",
        Expr::Select { path, .. } => matches!(
            ast.attr_segments(path).last(),
            Some(AttrSegment::Ident(sp)) if sp.slice(src) == "mkIf"
        ),
        _ => false,
    }
}

fn collect_unused_flake_input_findings(
    uri: &str,
    ast: &Ast,
    src: &str,
    out: &mut Vec<ExtraDiagFinding>,
) {
    let is_flake = uri_to_path(uri)
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .as_deref()
        == Some("flake.nix");
    if !is_flake {
        return;
    }
    let Some(root_bindings) = find_flake_root_attrset(ast) else {
        return;
    };

    // Inspect `outputs` lambda parameter: only report unused inputs when `outputs` destructures
    // inputs as `{ self, nixpkgs, ... }:` without an `@args` catch-all binding.
    let mut outputs_formals: Option<HashSet<String>> = None;
    let mut followed_roots: HashSet<String> = HashSet::new();

    for b in ast.bindings(root_bindings) {
        let Binding::Attr { path, value, .. } = *b else {
            continue;
        };
        let segs = ast.attr_segments(path);
        let Some(first_name) = segs
            .first()
            .and_then(|&seg| attr_segment_static_name(ast, seg, src))
        else {
            continue;
        };
        if first_name == "outputs" && segs.len() == 1 {
            if let Expr::Lambda {
                param:
                    Param::Pattern {
                        bind: None,
                        formals,
                        ..
                    },
                ..
            } = ast.expr(value)
            {
                let mut set = HashSet::new();
                for fp in ast.formal_params(formals) {
                    set.insert(fp.name.slice(src).to_owned());
                }
                outputs_formals = Some(set);
            }
        } else if first_name == "inputs" {
            // Collect `.follows = "<target>"` references across `inputs`
            if segs
                .last()
                .and_then(|&s| attr_segment_static_name(ast, s, src))
                .as_deref()
                == Some("follows")
                && let Some(target) = static_string_literal(ast, value)
                && let Some(root) = target.split('/').next()
                && !root.is_empty()
            {
                followed_roots.insert(root.to_owned());
            }
            collect_follows_targets_in_expr(ast, src, value, &mut followed_roots);
        }
    }

    let Some(used_in_outputs) = outputs_formals else {
        return;
    };

    let mut seen_decl_names = HashSet::new();
    for decl in find_flake_input_decls(ast, src) {
        if !seen_decl_names.insert(decl.name.clone()) {
            continue;
        }
        if decl.name.starts_with('_')
            || used_in_outputs.contains(&decl.name)
            || followed_roots.contains(&decl.name)
        {
            continue;
        }
        out.push(ExtraDiagFinding {
            code: "unused-flake-input",
            severity: 4, // Hint (dimmed cleanly)
            span: decl.name_span,
            message: format!(
                "flake input `{}` is declared but not referenced in `outputs`",
                decl.name
            ),
            tags: vec![1], // DiagnosticTag::Unnecessary
            quickfix: None,
            related: Vec::new(),
        });
    }
}

fn collect_follows_targets_in_expr(ast: &Ast, src: &str, id: ExprId, out: &mut HashSet<String>) {
    if let Expr::AttrSet { bindings, .. } = ast.expr(id) {
        for b in ast.bindings(bindings) {
            if let Binding::Attr { path, value, .. } = *b {
                let segs = ast.attr_segments(path);
                if segs
                    .last()
                    .and_then(|&s| attr_segment_static_name(ast, s, src))
                    .as_deref()
                    == Some("follows")
                    && let Some(target) = static_string_literal(ast, value)
                    && let Some(root) = target.split('/').next()
                    && !root.is_empty()
                {
                    out.insert(root.to_owned());
                } else {
                    collect_follows_targets_in_expr(ast, src, value, out);
                }
            }
        }
    }
}

/// Detect lexical variable shadowing with clickable `relatedInformation` pointing to the
/// outer binding that was shadowed.
fn collect_shadowed_variable_findings(
    uri: &str,
    ast: &Ast,
    src: &str,
    out: &mut Vec<ExtraDiagFinding>,
) {
    // Each scope frame maps `name -> (decl_span, is_let)`
    let mut scopes: Vec<HashMap<&str, (Span, bool)>> = Vec::new();
    visit_shadow_expr(uri, ast, src, ast.root, &mut scopes, out);
}

fn lookup_outer_shadow(scopes: &[HashMap<&str, (Span, bool)>], name: &str) -> Option<(Span, bool)> {
    for frame in scopes.iter().rev() {
        if let Some(&entry) = frame.get(name) {
            return Some(entry);
        }
    }
    None
}

fn report_shadow(
    uri: &str,
    scopes: &[HashMap<&str, (Span, bool)>],
    name: &str,
    inner_span: Span,
    inner_is_let: bool,
    out: &mut Vec<ExtraDiagFinding>,
) {
    if name.starts_with('_') {
        return;
    }
    let Some((outer_span, outer_is_let)) = lookup_outer_shadow(scopes, name) else {
        return;
    };
    // Avoid noisy hints when nested Nix modules/overlays re-bind standard params (`pkgs`, `lib`, etc.)
    if !inner_is_let && !outer_is_let && SHADOW_EXEMPT_PARAM_NAMES.contains(&name) {
        return;
    }
    let outer_kind = if outer_is_let {
        "`let` binding"
    } else {
        "parameter"
    };
    let mut related = Vec::new();
    if !uri.is_empty() {
        related.push((
            uri.to_owned(),
            outer_span,
            format!("previous {outer_kind} `{name}` is declared here"),
        ));
    }
    out.push(ExtraDiagFinding {
        code: "shadowed-variable",
        severity: 4, // Hint
        span: inner_span,
        message: format!("`{name}` shadows an outer {outer_kind}"),
        tags: Vec::new(),
        quickfix: None,
        related,
    });
}

fn visit_shadow_expr<'a>(
    uri: &str,
    ast: &Ast,
    src: &'a str,
    id: ExprId,
    scopes: &mut Vec<HashMap<&'a str, (Span, bool)>>,
    out: &mut Vec<ExtraDiagFinding>,
) {
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::Ident(_) | Expr::SearchPath(_) | Expr::Uri(_) => {}
        Expr::String(parts) | Expr::Path { parts, .. } => {
            for p in ast.string_parts(parts) {
                if let StringPart::Interp(e) = *p {
                    visit_shadow_expr(uri, ast, src, e, scopes, out);
                }
            }
        }
        Expr::List(items) => {
            for &e in ast.expr_list(items) {
                visit_shadow_expr(uri, ast, src, e, scopes, out);
            }
        }
        Expr::Unary { operand, .. } => visit_shadow_expr(uri, ast, src, operand, scopes, out),
        Expr::Binary { lhs, rhs, .. } => {
            visit_shadow_expr(uri, ast, src, lhs, scopes, out);
            visit_shadow_expr(uri, ast, src, rhs, scopes, out);
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            visit_shadow_expr(uri, ast, src, cond, scopes, out);
            visit_shadow_expr(uri, ast, src, then_branch, scopes, out);
            visit_shadow_expr(uri, ast, src, else_branch, scopes, out);
        }
        Expr::Assert { cond, body } | Expr::With { env: cond, body } => {
            visit_shadow_expr(uri, ast, src, cond, scopes, out);
            visit_shadow_expr(uri, ast, src, body, scopes, out);
        }
        Expr::Apply { func, arg } => {
            visit_shadow_expr(uri, ast, src, func, scopes, out);
            visit_shadow_expr(uri, ast, src, arg, scopes, out);
        }
        Expr::Select {
            target,
            path,
            default,
        } => {
            visit_shadow_expr(uri, ast, src, target, scopes, out);
            visit_shadow_segments(uri, ast, src, path, scopes, out);
            if let Some(d) = default {
                visit_shadow_expr(uri, ast, src, d, scopes, out);
            }
        }
        Expr::HasAttr { target, path } => {
            visit_shadow_expr(uri, ast, src, target, scopes, out);
            visit_shadow_segments(uri, ast, src, path, scopes, out);
        }
        Expr::Lambda { param, body } => {
            let mut frame: HashMap<&'a str, (Span, bool)> = HashMap::new();
            match param {
                Param::Ident(sp) => {
                    let name = sp.slice(src);
                    report_shadow(uri, scopes, name, sp, false, out);
                    frame.insert(name, (sp, false));
                }
                Param::Pattern { bind, formals, .. } => {
                    if let Some(b) = bind {
                        let name = b.slice(src);
                        report_shadow(uri, scopes, name, b, false, out);
                        frame.insert(name, (b, false));
                    }
                    for fp in ast.formal_params(formals) {
                        let name = fp.name.slice(src);
                        report_shadow(uri, scopes, name, fp.name, false, out);
                        frame.insert(name, (fp.name, false));
                    }
                }
            }
            scopes.push(frame);
            if let Param::Pattern { formals, .. } = param {
                for fp in ast.formal_params(formals) {
                    if let Some(def) = fp.default {
                        visit_shadow_expr(uri, ast, src, def, scopes, out);
                    }
                }
            }
            visit_shadow_expr(uri, ast, src, body, scopes, out);
            scopes.pop();
        }
        Expr::LetIn { bindings, body } => {
            let mut frame: HashMap<&'a str, (Span, bool)> = HashMap::new();
            for b in ast.bindings(bindings) {
                match *b {
                    Binding::Attr { path, .. } => {
                        if let Some(AttrSegment::Ident(sp)) = ast.attr_segments(path).first() {
                            let name = sp.slice(src);
                            if !frame.contains_key(name) {
                                report_shadow(uri, scopes, name, *sp, true, out);
                                frame.insert(name, (*sp, true));
                            }
                        }
                    }
                    Binding::Inherit { from, attrs, .. } => {
                        for seg in ast.attr_segments(attrs) {
                            if let AttrSegment::Ident(sp) = *seg {
                                let name = sp.slice(src);
                                // Plain `inherit x;` intentionally forwards outer `x`; only flag `inherit (src) x;`
                                if from.is_some() && !frame.contains_key(name) {
                                    report_shadow(uri, scopes, name, sp, true, out);
                                }
                                frame.entry(name).or_insert((sp, true));
                            }
                        }
                    }
                }
            }
            scopes.push(frame);
            for b in ast.bindings(bindings) {
                match *b {
                    Binding::Attr { path, value, .. } => {
                        visit_shadow_segments(uri, ast, src, path, scopes, out);
                        visit_shadow_expr(uri, ast, src, value, scopes, out);
                    }
                    Binding::Inherit { from, attrs, .. } => {
                        if let Some(e) = from {
                            visit_shadow_expr(uri, ast, src, e, scopes, out);
                        }
                        visit_shadow_segments(uri, ast, src, attrs, scopes, out);
                    }
                }
            }
            visit_shadow_expr(uri, ast, src, body, scopes, out);
            scopes.pop();
        }
        Expr::AttrSet { bindings, .. } => {
            for b in ast.bindings(bindings) {
                match *b {
                    Binding::Attr { path, value, .. } => {
                        visit_shadow_segments(uri, ast, src, path, scopes, out);
                        visit_shadow_expr(uri, ast, src, value, scopes, out);
                    }
                    Binding::Inherit { from, attrs, .. } => {
                        if let Some(e) = from {
                            visit_shadow_expr(uri, ast, src, e, scopes, out);
                        }
                        visit_shadow_segments(uri, ast, src, attrs, scopes, out);
                    }
                }
            }
        }
        Expr::LazySource(_) => {}
    }
}

fn visit_shadow_segments<'a>(
    uri: &str,
    ast: &Ast,
    src: &'a str,
    path: jix_syntax::Range,
    scopes: &mut Vec<HashMap<&'a str, (Span, bool)>>,
    out: &mut Vec<ExtraDiagFinding>,
) {
    for seg in ast.attr_segments(path) {
        match *seg {
            AttrSegment::Ident(_) => {}
            AttrSegment::String { parts, .. } => {
                for p in ast.string_parts(parts) {
                    if let StringPart::Interp(e) = *p {
                        visit_shadow_expr(uri, ast, src, e, scopes, out);
                    }
                }
            }
            AttrSegment::Dynamic { expr, .. } => {
                visit_shadow_expr(uri, ast, src, expr, scopes, out)
            }
        }
    }
}

/// Static Nix safety checks:
/// - `nested-with`: nested `with a; with b; ...` ambiguity warning with `relatedInformation`
/// - `impure-search-path`: `<nixpkgs>` inside a flake repository
/// - `legacy-let`: deprecated `let { body = ...; }` syntax with `DiagnosticTag::Deprecated`
fn collect_nix_safety_findings(uri: &str, ast: &Ast, src: &str, out: &mut Vec<ExtraDiagFinding>) {
    let in_flake_repo = uri_to_path(uri).is_some_and(|p| {
        p.file_name().and_then(|n| n.to_str()) == Some("flake.nix")
            || find_nearest_flake_nix(&p).is_some()
    });

    let mut outer_withs: Vec<(Span, String)> = Vec::new();
    visit_safety_expr(
        uri,
        ast,
        src,
        ast.root,
        in_flake_repo,
        &mut outer_withs,
        out,
    );
}

fn visit_safety_expr(
    uri: &str,
    ast: &Ast,
    src: &str,
    id: ExprId,
    in_flake_repo: bool,
    outer_withs: &mut Vec<(Span, String)>,
    out: &mut Vec<ExtraDiagFinding>,
) {
    let span = ast.span(id);
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::Ident(_) | Expr::Uri(_) => {}
        Expr::SearchPath(_) => {
            if in_flake_repo {
                let raw = span.slice(src).trim();
                out.push(ExtraDiagFinding {
                    code: "impure-search-path",
                    severity: 2,
                    span,
                    message: format!(
                        "impure search path `{raw}` fails in pure flake evaluation — pass `pkgs` or `inputs` instead"
                    ),
                    tags: Vec::new(),
                    quickfix: None,
                    related: Vec::new(),
                });
            }
        }
        Expr::String(parts) | Expr::Path { parts, .. } => {
            for p in ast.string_parts(parts) {
                if let StringPart::Interp(e) = *p {
                    visit_safety_expr(uri, ast, src, e, in_flake_repo, outer_withs, out);
                }
            }
        }
        Expr::List(items) => {
            for &e in ast.expr_list(items) {
                visit_safety_expr(uri, ast, src, e, in_flake_repo, outer_withs, out);
            }
        }
        Expr::Unary { operand, .. } => {
            visit_safety_expr(uri, ast, src, operand, in_flake_repo, outer_withs, out);
        }
        Expr::Binary { lhs, rhs, .. } => {
            visit_safety_expr(uri, ast, src, lhs, in_flake_repo, outer_withs, out);
            visit_safety_expr(uri, ast, src, rhs, in_flake_repo, outer_withs, out);
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            visit_safety_expr(uri, ast, src, cond, in_flake_repo, outer_withs, out);
            visit_safety_expr(uri, ast, src, then_branch, in_flake_repo, outer_withs, out);
            visit_safety_expr(uri, ast, src, else_branch, in_flake_repo, outer_withs, out);
        }
        Expr::Assert { cond, body } => {
            visit_safety_expr(uri, ast, src, cond, in_flake_repo, outer_withs, out);
            visit_safety_expr(uri, ast, src, body, in_flake_repo, outer_withs, out);
        }
        Expr::With { env, body } => {
            let env_span = ast.span(env);
            let env_label = env_span.slice(src).trim().to_owned();
            let header_span = Span::new(span.start, env_span.end);
            if let Some((outer_span, outer_env)) = outer_withs.last() {
                let mut related = Vec::new();
                if !uri.is_empty() {
                    related.push((
                        uri.to_owned(),
                        *outer_span,
                        format!("outer `with {outer_env};` is here"),
                    ));
                }
                out.push(ExtraDiagFinding {
                    code: "nested-with",
                    severity: 2,
                    span: header_span,
                    message: format!(
                        "nested `with {env_label};` shadows outer `with {outer_env};` — attribute lookup can be ambiguous"
                    ),
                    tags: Vec::new(),
                    quickfix: None,
                    related,
                });
            }
            visit_safety_expr(uri, ast, src, env, in_flake_repo, outer_withs, out);
            outer_withs.push((header_span, env_label));
            visit_safety_expr(uri, ast, src, body, in_flake_repo, outer_withs, out);
            outer_withs.pop();
        }
        Expr::Apply { func, arg } => {
            visit_safety_expr(uri, ast, src, func, in_flake_repo, outer_withs, out);
            visit_safety_expr(uri, ast, src, arg, in_flake_repo, outer_withs, out);
        }
        Expr::Select {
            target,
            path,
            default,
        } => {
            visit_safety_expr(uri, ast, src, target, in_flake_repo, outer_withs, out);
            visit_safety_segments(uri, ast, src, path, in_flake_repo, outer_withs, out);
            if let Some(d) = default {
                visit_safety_expr(uri, ast, src, d, in_flake_repo, outer_withs, out);
            }
        }
        Expr::HasAttr { target, path } => {
            visit_safety_expr(uri, ast, src, target, in_flake_repo, outer_withs, out);
            visit_safety_segments(uri, ast, src, path, in_flake_repo, outer_withs, out);
        }
        Expr::Lambda { param, body } => {
            if let Param::Pattern { formals, .. } = param {
                for fp in ast.formal_params(formals) {
                    if let Some(def) = fp.default {
                        visit_safety_expr(uri, ast, src, def, in_flake_repo, outer_withs, out);
                    }
                }
            }
            visit_safety_expr(uri, ast, src, body, in_flake_repo, outer_withs, out);
        }
        Expr::LetIn { bindings, body } => {
            visit_safety_bindings(uri, ast, src, bindings, in_flake_repo, outer_withs, out);
            visit_safety_expr(uri, ast, src, body, in_flake_repo, outer_withs, out);
        }
        Expr::AttrSet {
            is_legacy_let,
            bindings,
            ..
        } => {
            if is_legacy_let {
                let end = (span.start as usize + 3).min(span.end as usize) as u32;
                out.push(ExtraDiagFinding {
                    code: "legacy-let",
                    severity: 2,
                    span: Span::new(span.start, end),
                    message:
                        "legacy `let { body = ...; }` syntax is deprecated — use `let ... in ...`"
                            .to_owned(),
                    tags: vec![2], // DiagnosticTag::Deprecated (strikethrough)
                    quickfix: None,
                    related: Vec::new(),
                });
            }
            visit_safety_bindings(uri, ast, src, bindings, in_flake_repo, outer_withs, out);
        }
        Expr::LazySource(_) => {}
    }
}

fn visit_safety_bindings(
    uri: &str,
    ast: &Ast,
    src: &str,
    bindings: jix_syntax::Range,
    in_flake_repo: bool,
    outer_withs: &mut Vec<(Span, String)>,
    out: &mut Vec<ExtraDiagFinding>,
) {
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, value, .. } => {
                visit_safety_segments(uri, ast, src, path, in_flake_repo, outer_withs, out);
                visit_safety_expr(uri, ast, src, value, in_flake_repo, outer_withs, out);
            }
            Binding::Inherit { from, attrs, .. } => {
                if let Some(e) = from {
                    visit_safety_expr(uri, ast, src, e, in_flake_repo, outer_withs, out);
                }
                visit_safety_segments(uri, ast, src, attrs, in_flake_repo, outer_withs, out);
            }
        }
    }
}

fn visit_safety_segments(
    uri: &str,
    ast: &Ast,
    src: &str,
    path: jix_syntax::Range,
    in_flake_repo: bool,
    outer_withs: &mut Vec<(Span, String)>,
    out: &mut Vec<ExtraDiagFinding>,
) {
    for seg in ast.attr_segments(path) {
        match *seg {
            AttrSegment::Ident(_) => {}
            AttrSegment::String { parts, .. } => {
                for p in ast.string_parts(parts) {
                    if let StringPart::Interp(e) = *p {
                        visit_safety_expr(uri, ast, src, e, in_flake_repo, outer_withs, out);
                    }
                }
            }
            AttrSegment::Dynamic { expr, .. } => {
                visit_safety_expr(uri, ast, src, expr, in_flake_repo, outer_withs, out);
            }
        }
    }
}

// --- 2. Live Package `meta.broken` / `meta.insecure` / `meta.unfree` Warnings (via `jixd`) ---

const NON_PKG_ATTRS: &[&str] = &[
    "lib",
    "stdenv",
    "callPackage",
    "mkShell",
    "mkShellNoCC",
    "buildEnv",
    "symlinkJoin",
    "runCommand",
    "runCommandLocal",
    "writeText",
    "writeTextFile",
    "writeShellScript",
    "writeShellScriptBin",
    "writeShellApplication",
    "fetchurl",
    "fetchFromGitHub",
    "fetchFromGitLab",
    "fetchgit",
    "path",
    "system",
    "pkgs",
    "override",
    "extend",
    "appendOverlays",
    "formats",
    "writers",
    "rustPlatform",
    "buildGoModule",
    "python3Packages",
    "nodePackages",
    "haskellPackages",
    "texlive",
    "xorg",
    "kdePackages",
    "gnome",
    "darwin",
    "linuxPackages",
    "nixos",
];

/// Collect `(pkg_name, span)` references from `pkgs.<name>` and `with pkgs; [ <name> ... ]`.
pub(super) fn collect_pkgs_references(ast: &Ast, src: &str) -> Vec<(String, Span)> {
    let scopes = analyze_scopes(ast, src);
    let mut refs: Vec<(String, Span)> = Vec::new();

    for expr in &ast.exprs {
        match *expr {
            Expr::Select {
                target,
                path,
                default: None,
            } => {
                let is_pkgs = match ast.expr(target) {
                    Expr::Ident(sp) => sp.slice(src) == "pkgs",
                    Expr::Select { path: tp, .. } => matches!(
                        ast.attr_segments(tp).last(),
                        Some(AttrSegment::Ident(sp)) if sp.slice(src) == "pkgs"
                    ),
                    _ => false,
                };
                if !is_pkgs {
                    continue;
                }
                let segs = ast.attr_segments(path);
                if segs.len() == 1
                    && let Some(name) = attr_segment_static_name(ast, segs[0], src)
                    && !NON_PKG_ATTRS.contains(&name.as_str())
                {
                    refs.push((name, segs[0].span()));
                }
            }
            Expr::With { env, body } => {
                let is_with_pkgs = expr_to_dotted_segments(ast, src, env)
                    .and_then(|s| s.last().cloned())
                    .as_deref()
                    == Some("pkgs");
                if !is_with_pkgs {
                    continue;
                }
                if let Expr::List(items) = ast.expr(body) {
                    for &item in ast.expr_list(items) {
                        if let Expr::Ident(sp) = ast.expr(item) {
                            let name = sp.slice(src);
                            if !scopes.ident_resolutions.contains_key(&sp)
                                && !GLOBAL_NAMES.contains(&name)
                                && !NIX_KEYWORDS.contains(&name)
                                && !NON_PKG_ATTRS.contains(&name)
                            {
                                refs.push((name.to_owned(), sp));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Deduplicate identical spans while preserving order
    let mut seen_spans = HashSet::new();
    refs.retain(|(_, sp)| seen_spans.insert(*sp));
    refs
}

/// Build a single batched Nix expression inspecting `meta.broken`, `meta.insecure`,
/// `meta.unfree`, and `meta.knownVulnerabilities` for all referenced packages without
/// triggering `checkMeta` eval failures.
pub(super) fn build_batch_pkg_meta_expr(pkgs_root_expr: &str, names: &[String]) -> String {
    let quoted: Vec<String> = names
        .iter()
        .map(|n| format!("\"{}\"", nix_escape_string(n)))
        .collect();
    format!(
        "let __p = ({pkgs_root_expr}); __names = [ {} ]; __inspect = n: if !(builtins.isAttrs __p) || !(__p ? ${{n}}) then null else let __t = builtins.tryEval (__p.${{n}}); in if !__t.success || !(builtins.isAttrs __t.value) then null else let __mt = builtins.tryEval (__t.value.meta or null); in if !__mt.success || !(builtins.isAttrs __mt.value) then null else let __m = __mt.value; __b = (builtins.tryEval (__m.broken or false)).value or false; __i = (builtins.tryEval (__m.insecure or false)).value or false; __u = (builtins.tryEval (__m.unfree or false)).value or false; __v = let __vl = (builtins.tryEval (__m.knownVulnerabilities or [])).value or []; in if builtins.isList __vl then builtins.length __vl else 0; in {{ broken = __b == true; insecure = __i == true; unfree = __u == true; vulns = __v; }}; in builtins.map __inspect __names",
        quoted.join(" ")
    )
}

pub(super) fn validate_pkg_meta_entry(
    name: &str,
    span: Span,
    entry: &Json,
    out: &mut Vec<ExtraDiagFinding>,
) {
    let Some(obj) = entry.as_object() else {
        return;
    };
    if obj.get("broken").and_then(Json::as_bool) == Some(true) {
        out.push(ExtraDiagFinding {
            code: "broken-package",
            severity: 2,
            span,
            message: format!("package `{name}` is marked broken in nixpkgs (`meta.broken = true`)"),
            tags: vec![2], // DiagnosticTag::Deprecated (strikethrough)
            quickfix: None,
            related: Vec::new(),
        });
    }
    let vulns = obj.get("vulns").and_then(Json::as_u64).unwrap_or(0);
    if obj.get("insecure").and_then(Json::as_bool) == Some(true) || vulns > 0 {
        let detail = if vulns > 0 {
            format!(" ({vulns} known vulnerability/vulnerabilities)")
        } else {
            String::new()
        };
        out.push(ExtraDiagFinding {
            code: "insecure-package",
            severity: 2,
            span,
            message: format!("package `{name}` is marked insecure in nixpkgs{detail}"),
            tags: Vec::new(),
            quickfix: None,
            related: Vec::new(),
        });
    }
    if obj.get("unfree").and_then(Json::as_bool) == Some(true) {
        out.push(ExtraDiagFinding {
            code: "unfree-package",
            severity: 3, // Information
            span,
            message: format!("package `{name}` has an unfree license (`meta.unfree = true`)"),
            tags: Vec::new(),
            quickfix: None,
            related: Vec::new(),
        });
    }
}

pub(super) fn collect_live_package_meta_diagnostics(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &LspRuntimeSettings,
    text: &str,
    ast: &Ast,
) -> Vec<ExtraDiagFinding> {
    let refs = collect_pkgs_references(ast, text);
    if refs.is_empty() {
        return Vec::new();
    }
    let file_path = uri_to_path(uri);
    let (file_cfg, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
    let lsp_config = merge_lsp_config(file_cfg, runtime_settings);
    let flake_ref = discover_flake_ref(
        file_path.as_deref(),
        workspace_roots,
        &lsp_config,
        config_dir.as_deref(),
    );
    let top_params = extract_top_level_params(text);
    let Some(pkgs_root) = build_param_root_expr(
        "pkgs",
        &top_params,
        flake_ref.as_deref(),
        &lsp_config,
        file_path.as_deref(),
    ) else {
        return Vec::new();
    };

    // Deduplicate unique names (capped at 40 per doc for speed)
    let mut unique_names: Vec<String> = Vec::new();
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    for (name, _) in &refs {
        if unique_names.len() >= 40 {
            break;
        }
        if !name_to_idx.contains_key(name) {
            let idx = unique_names.len();
            name_to_idx.insert(name.clone(), idx);
            unique_names.push(name.clone());
        }
    }
    if unique_names.is_empty() {
        return Vec::new();
    }

    let query = build_batch_pkg_meta_expr(&pkgs_root, &unique_names);
    let Some(Json::Array(results)) =
        try_jixd_eval_json_cached(cache, uri, &query, JIXD_DIAG_TIMEOUT_MS)
    else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for (name, span) in &refs {
        if let Some(&idx) = name_to_idx.get(name)
            && let Some(entry) = results.get(idx)
        {
            validate_pkg_meta_entry(name, *span, entry, &mut out);
        }
    }
    out
}

// --- 3. Inline Color Swatches (`textDocument/documentColor` & `colorPresentation`) ---

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn hex_byte(hi: u8, lo: u8) -> Option<u8> {
    Some((hex_nibble(hi)? << 4) | hex_nibble(lo)?)
}

fn parse_hex_color(bytes: &[u8]) -> Option<(f64, f64, f64, f64)> {
    match bytes.len() {
        3 => {
            let r = hex_nibble(bytes[0])? * 17;
            let g = hex_nibble(bytes[1])? * 17;
            let b = hex_nibble(bytes[2])? * 17;
            Some((r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0, 1.0))
        }
        4 => {
            let r = hex_nibble(bytes[0])? * 17;
            let g = hex_nibble(bytes[1])? * 17;
            let b = hex_nibble(bytes[2])? * 17;
            let a = hex_nibble(bytes[3])? * 17;
            Some((
                r as f64 / 255.0,
                g as f64 / 255.0,
                b as f64 / 255.0,
                a as f64 / 255.0,
            ))
        }
        6 => {
            let r = hex_byte(bytes[0], bytes[1])?;
            let g = hex_byte(bytes[2], bytes[3])?;
            let b = hex_byte(bytes[4], bytes[5])?;
            Some((r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0, 1.0))
        }
        8 => {
            let r = hex_byte(bytes[0], bytes[1])?;
            let g = hex_byte(bytes[2], bytes[3])?;
            let b = hex_byte(bytes[4], bytes[5])?;
            let a = hex_byte(bytes[6], bytes[7])?;
            Some((
                r as f64 / 255.0,
                g as f64 / 255.0,
                b as f64 / 255.0,
                a as f64 / 255.0,
            ))
        }
        _ => None,
    }
}

fn parse_rgb_func(slice: &str) -> Option<(usize, (f64, f64, f64, f64))> {
    let is_rgba = slice.starts_with("rgba(");
    let prefix_len = if is_rgba {
        5
    } else if slice.starts_with("rgb(") {
        4
    } else {
        return None;
    };
    let close = slice[prefix_len..].find(')')?;
    let inner = &slice[prefix_len..prefix_len + close];
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    let (r_s, g_s, b_s, a_opt) = match (is_rgba, parts.as_slice()) {
        (false, [r, g, b]) => (*r, *g, *b, None),
        (true, [r, g, b, a]) => (*r, *g, *b, Some(*a)),
        _ => return None,
    };
    let r: u16 = r_s.parse().ok()?;
    let g: u16 = g_s.parse().ok()?;
    let b: u16 = b_s.parse().ok()?;
    if r > 255 || g > 255 || b > 255 {
        return None;
    }
    let a = if let Some(a_str) = a_opt {
        let v: f64 = a_str.parse().ok()?;
        if !(0.0..=1.0).contains(&v) {
            return None;
        }
        v
    } else {
        1.0
    };
    Some((
        prefix_len + close + 1,
        (r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0, a),
    ))
}

fn is_valid_color_prefix_boundary(prev: Option<u8>) -> bool {
    match prev {
        None => true,
        Some(b) => matches!(
            b,
            b'"' | b'\'' | b' ' | b'\t' | b'\n' | b'\r' | b':' | b'=' | b'(' | b',' | b';' | b'['
        ),
    }
}

fn is_valid_color_suffix_boundary(next: Option<u8>) -> bool {
    match next {
        None => true,
        Some(b) => !b.is_ascii_alphanumeric() && b != b'_' && b != b'-',
    }
}

/// Scan a raw Nix string literal token (double-quoted or `'' ... ''`) for CSS hex and
/// `rgb(...)` / `rgba(...)` color literals, skipping `${ ... }` interpolations.
fn scan_colors_in_string_span(
    text: &str,
    span: Span,
    seen_starts: &mut HashSet<usize>,
    out: &mut Vec<Json>,
) {
    let raw_start = span.start as usize;
    let raw_end = (span.end as usize).min(text.len());
    if raw_end <= raw_start + 1 {
        return;
    }
    let Some(raw) = text.get(raw_start..raw_end) else {
        return;
    };
    let (inner_offset, inner) =
        if let Some(s) = raw.strip_prefix("''").and_then(|s| s.strip_suffix("''")) {
            (raw_start + 2, s)
        } else if let Some(s) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            (raw_start + 1, s)
        } else {
            return;
        };

    let bytes = inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Skip `${ ... }` interpolations
        if bytes[i] == b'$' && bytes.get(i + 1) == Some(&b'{') {
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            continue;
        }

        // Skip URLs (`http://...` / `https://...`) so `#anchor` fragments aren't matched as colors.
        // Match on raw bytes so multi-byte UTF-8 characters inside strings never panic.
        if bytes[i..].starts_with(b"http://") || bytes[i..].starts_with(b"https://") {
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'"'
                && bytes[i] != b'\''
            {
                i += 1;
            }
            continue;
        }

        let prev = if i > 0 { Some(bytes[i - 1]) } else { None };
        if bytes[i] == b'#' && is_valid_color_prefix_boundary(prev) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
                j += 1;
            }
            let hex_len = j - (i + 1);
            let next = bytes.get(j).copied();
            if matches!(hex_len, 3 | 4 | 6 | 8)
                && is_valid_color_suffix_boundary(next)
                && let Some((r, g, b, a)) = parse_hex_color(&bytes[i + 1..j])
            {
                let abs_start = inner_offset + i;
                let abs_end = inner_offset + j;
                if seen_starts.insert(abs_start) {
                    out.push(json!({
                        "range": span_to_range_json(text, abs_start, abs_end),
                        "color": { "red": r, "green": g, "blue": b, "alpha": a }
                    }));
                }
                i = j;
                continue;
            }
        } else if (bytes[i] == b'r')
            && is_valid_color_prefix_boundary(prev)
            && let Some((len, (r, g, b, a))) = inner.get(i..).and_then(parse_rgb_func)
        {
            let abs_start = inner_offset + i;
            let abs_end = abs_start + len;
            if seen_starts.insert(abs_start) {
                out.push(json!({
                    "range": span_to_range_json(text, abs_start, abs_end),
                    "color": { "red": r, "green": g, "blue": b, "alpha": a }
                }));
            }
            i += len;
            continue;
        }
        i += 1;
    }
}

pub(super) fn compute_document_colors(text: &str) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen_starts = HashSet::new();
    for (idx, expr) in ast.exprs.iter().enumerate() {
        if matches!(*expr, Expr::String(_)) {
            scan_colors_in_string_span(text, ast.spans[idx], &mut seen_starts, &mut out);
        }
    }
    out
}

pub(super) fn compute_color_presentations(
    range: &Json,
    red: f64,
    green: f64,
    blue: f64,
    alpha: f64,
) -> Vec<Json> {
    let r = (red * 255.0).round().clamp(0.0, 255.0) as u8;
    let g = (green * 255.0).round().clamp(0.0, 255.0) as u8;
    let b = (blue * 255.0).round().clamp(0.0, 255.0) as u8;
    let a = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;

    let (hex_label, rgb_label) = if a == 255 {
        (
            format!("#{r:02x}{g:02x}{b:02x}"),
            format!("rgb({r}, {g}, {b})"),
        )
    } else {
        let a_str = format!("{:.2}", alpha.clamp(0.0, 1.0));
        let a_clean = a_str.trim_end_matches('0').trim_end_matches('.');
        (
            format!("#{r:02x}{g:02x}{b:02x}{a:02x}"),
            format!("rgba({r}, {g}, {b}, {a_clean})"),
        )
    };

    vec![
        json!({
            "label": hex_label,
            "textEdit": { "range": range, "newText": hex_label }
        }),
        json!({
            "label": rgb_label,
            "textEdit": { "range": range, "newText": rgb_label }
        }),
    ]
}

// --- 4. Clickable Code Lenses (`textDocument/codeLens`) & Command Execution ---

pub(super) fn compute_code_lenses(uri: &str, text: &str) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let mut lenses: Vec<Json> = Vec::new();

    // 1. Clickable `⚡ Fix <attr> with jix fix-hash` lens on every placeholder hash
    for b in &ast.bindings {
        let Binding::Attr {
            path,
            value,
            span: bspan,
        } = *b
        else {
            continue;
        };
        let segs = ast.attr_segments(path);
        if let Some(&last) = segs.last()
            && let Some(attr) = attr_segment_static_name(&ast, last, text)
            && FOD_HASH_ATTRS.contains(&attr.as_str())
            && is_placeholder_hash_expr(&ast, text, value)
        {
            lenses.push(json!({
                "range": span_to_range_json(text, bspan.start as usize, bspan.end as usize),
                "command": {
                    "title": format!("⚡ Auto-update `{attr}` with jix fix-hash"),
                    "command": "jix.fixHash",
                    "arguments": [uri]
                }
            }));
        }
    }

    // 2. Clickable `▶ Eval` / `🔨 Build` lenses on `flake.nix` outputs
    let is_flake = uri_to_path(uri)
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .as_deref()
        == Some("flake.nix");
    if is_flake {
        collect_flake_output_code_lenses(uri, &ast, text, &mut lenses);
    }

    lenses.truncate(32);
    lenses
}

fn collect_flake_output_code_lenses(uri: &str, ast: &Ast, src: &str, out: &mut Vec<Json>) {
    let Some(root_bindings) = find_flake_root_attrset(ast) else {
        return;
    };
    for b in ast.bindings(root_bindings) {
        let Binding::Attr { path, value, .. } = *b else {
            continue;
        };
        let segs = ast.attr_segments(path);
        if segs.len() == 1
            && attr_segment_static_name(ast, segs[0], src).as_deref() == Some("outputs")
        {
            walk_flake_outputs_for_lenses(uri, ast, src, value, out, 0);
        }
    }
}

fn walk_flake_outputs_for_lenses(
    uri: &str,
    ast: &Ast,
    src: &str,
    id: ExprId,
    out: &mut Vec<Json>,
    depth: usize,
) {
    if depth > 8 || out.len() >= 32 {
        return;
    }
    match ast.expr(id) {
        Expr::Lambda { body, .. }
        | Expr::LetIn { body, .. }
        | Expr::With { body, .. }
        | Expr::Assert { body, .. } => {
            walk_flake_outputs_for_lenses(uri, ast, src, body, out, depth + 1);
        }
        Expr::Binary {
            op: BinaryOp::Update,
            lhs,
            rhs,
        } => {
            walk_flake_outputs_for_lenses(uri, ast, src, lhs, out, depth + 1);
            walk_flake_outputs_for_lenses(uri, ast, src, rhs, out, depth + 1);
        }
        Expr::Apply { func, arg } => {
            // Handles `flake-utils.lib.eachDefaultSystem (system: { packages = ...; })`
            walk_flake_outputs_for_lenses(uri, ast, src, arg, out, depth + 1);
            walk_flake_outputs_for_lenses(uri, ast, src, func, out, depth + 1);
        }
        Expr::AttrSet { bindings, .. } => {
            for b in ast.bindings(bindings) {
                if out.len() >= 32 {
                    break;
                }
                let Binding::Attr { path, value, .. } = *b else {
                    continue;
                };
                let segs = ast.attr_segments(path);
                let names: Vec<String> = segs
                    .iter()
                    .filter_map(|&s| attr_segment_static_name(ast, s, src))
                    .collect();
                let Some(first) = names.first().map(String::as_str) else {
                    continue;
                };
                match first {
                    "packages" | "devShells" | "checks" => {
                        // Direct `packages.default = ...` (inside `eachDefaultSystem`) or
                        // `packages = { default = ...; }` or `packages.x86_64-linux.default = ...`
                        if names.len() >= 2 {
                            let target_name = names.last().unwrap();
                            let installable = format!(".#{target_name}");
                            push_eval_build_lenses(uri, src, segs[0].span(), &installable, out);
                        } else if let Expr::AttrSet {
                            bindings: inner, ..
                        } = ast.expr(value)
                        {
                            for ib in ast.bindings(inner) {
                                if out.len() >= 32 {
                                    break;
                                }
                                let Binding::Attr {
                                    path: ipath,
                                    value: ival,
                                    ..
                                } = *ib
                                else {
                                    continue;
                                };
                                let isegs = ast.attr_segments(ipath);
                                if let Some(&seg0) = isegs.first()
                                    && let Some(k0) = attr_segment_static_name(ast, seg0, src)
                                {
                                    // If key looks like a system triple (`x86_64-linux`, `aarch64-darwin`), descend one level
                                    if is_system_key(&k0) {
                                        if let Expr::AttrSet {
                                            bindings: pkg_b, ..
                                        } = ast.expr(ival)
                                        {
                                            for pb in ast.bindings(pkg_b) {
                                                if out.len() >= 32 {
                                                    break;
                                                }
                                                if let Binding::Attr { path: ppath, .. } = *pb
                                                    && let Some(&pseg) =
                                                        ast.attr_segments(ppath).first()
                                                    && let Some(pname) =
                                                        attr_segment_static_name(ast, pseg, src)
                                                {
                                                    let inst = format!(".#{first}.{k0}.{pname}");
                                                    push_eval_build_lenses(
                                                        uri,
                                                        src,
                                                        pseg.span(),
                                                        &inst,
                                                        out,
                                                    );
                                                }
                                            }
                                        }
                                    } else {
                                        let inst = if first == "packages" {
                                            format!(".#{k0}")
                                        } else {
                                            format!(".#{first}.{k0}")
                                        };
                                        push_eval_build_lenses(uri, src, seg0.span(), &inst, out);
                                    }
                                }
                            }
                        }
                    }
                    "nixosConfigurations" | "darwinConfigurations" => {
                        if names.len() >= 2 {
                            let host = &names[1];
                            let attr = if first == "nixosConfigurations" {
                                format!(".#nixosConfigurations.{host}.config.system.build.toplevel")
                            } else {
                                format!(".#darwinConfigurations.{host}.system")
                            };
                            push_eval_build_lenses(uri, src, segs[1].span(), &attr, out);
                        } else if let Expr::AttrSet {
                            bindings: inner, ..
                        } = ast.expr(value)
                        {
                            for ib in ast.bindings(inner) {
                                if out.len() >= 32 {
                                    break;
                                }
                                if let Binding::Attr { path: ipath, .. } = *ib
                                    && let Some(&hseg) = ast.attr_segments(ipath).first()
                                    && let Some(host) = attr_segment_static_name(ast, hseg, src)
                                {
                                    let attr = if first == "nixosConfigurations" {
                                        format!(
                                            ".#nixosConfigurations.{host}.config.system.build.toplevel"
                                        )
                                    } else {
                                        format!(".#darwinConfigurations.{host}.system")
                                    };
                                    push_eval_build_lenses(uri, src, hseg.span(), &attr, out);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn is_system_key(k: &str) -> bool {
    matches!(
        k,
        "x86_64-linux" | "aarch64-linux" | "x86_64-darwin" | "aarch64-darwin"
    )
}

fn push_eval_build_lenses(
    uri: &str,
    src: &str,
    span: Span,
    installable: &str,
    out: &mut Vec<Json>,
) {
    let range = span_to_range_json(src, span.start as usize, span.end as usize);
    let short_label = installable
        .strip_suffix(".config.system.build.toplevel")
        .or_else(|| installable.strip_suffix(".system"))
        .unwrap_or(installable);
    out.push(json!({
        "range": range,
        "command": {
            "title": format!("▶ Eval {short_label}"),
            "command": "jix.evalTarget",
            "arguments": [uri, installable]
        }
    }));
    out.push(json!({
        "range": range,
        "command": {
            "title": format!("🔨 Build {short_label}"),
            "command": "jix.buildTarget",
            "arguments": [uri, installable]
        }
    }));
    out.push(json!({
        "range": range,
        "command": {
            "title": format!("📊 Profile {short_label}"),
            "command": "jix.profileTarget",
            "arguments": [uri, installable]
        }
    }));
    out.push(json!({
        "range": range,
        "command": {
            "title": format!("🔍 Why-Rebuild {short_label}"),
            "command": "jix.whyRebuildTarget",
            "arguments": [uri, installable]
        }
    }));
}

fn work_dir_for_uri(uri: &str) -> Option<PathBuf> {
    let path = uri_to_path(uri)?;
    find_nearest_flake_nix(&path)
        .and_then(|f| f.parent().map(PathBuf::from))
        .or_else(|| path.parent().map(PathBuf::from))
}

pub(super) fn execute_eval_target_command(args: Option<&[Json]>) -> (u8, String) {
    let Some(uri) = args.and_then(|a| a.first()).and_then(Json::as_str) else {
        return (1, "jix.evalTarget: missing document URI".to_owned());
    };
    let target = args
        .and_then(|a| a.get(1))
        .and_then(Json::as_str)
        .unwrap_or(".#default");
    let Ok(exe) = std::env::current_exe() else {
        return (1, "jix.evalTarget: could not locate jix binary".to_owned());
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["eval", "--cache", target]);
    if let Some(dir) = work_dir_for_uri(uri) {
        cmd.current_dir(dir);
    }
    match cmd.output() {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            let preview = if stdout.chars().count() > 240 {
                let mut s: String = stdout.chars().take(240).collect();
                s.push('…');
                s
            } else {
                stdout
            };
            (3, format!("jix eval {target} => {preview}"))
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let first = stderr
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("eval failed");
            (1, format!("jix eval {target} failed: {first}"))
        }
        Err(e) => (1, format!("jix eval failed to start: {e}")),
    }
}

pub(super) fn execute_build_target_command(args: Option<&[Json]>) -> (u8, String) {
    let Some(uri) = args.and_then(|a| a.first()).and_then(Json::as_str) else {
        return (1, "jix.buildTarget: missing document URI".to_owned());
    };
    let target = args
        .and_then(|a| a.get(1))
        .and_then(Json::as_str)
        .unwrap_or(".#default");
    let Ok(exe) = std::env::current_exe() else {
        return (1, "jix.buildTarget: could not locate jix binary".to_owned());
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["build", "--no-link", "--print-out-paths", target]);
    if let Some(dir) = work_dir_for_uri(uri) {
        cmd.current_dir(dir);
    }
    match cmd.output() {
        Ok(out) if out.status.success() => {
            let paths: Vec<&str> = std::str::from_utf8(&out.stdout)
                .unwrap_or("")
                .lines()
                .filter(|l| !l.trim().is_empty())
                .collect();
            (
                3,
                format!("jix build {target} succeeded: {}", paths.join(", ")),
            )
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let first = stderr
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("build failed");
            (1, format!("jix build {target} failed: {first}"))
        }
        Err(e) => (1, format!("jix build failed to start: {e}")),
    }
}

pub(super) fn execute_profile_target_command(args: Option<&[Json]>) -> (u8, String) {
    let Some(uri) = args.and_then(|a| a.first()).and_then(Json::as_str) else {
        return (1, "jix.profileTarget: missing document URI".to_owned());
    };
    let target = args
        .and_then(|a| a.get(1))
        .and_then(Json::as_str)
        .unwrap_or(".#default");
    let Ok(exe) = std::env::current_exe() else {
        return (
            1,
            "jix.profileTarget: could not locate jix binary".to_owned(),
        );
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["eval", "--profile", "--stats", target]);
    if let Some(dir) = work_dir_for_uri(uri) {
        cmd.current_dir(dir);
    }
    match cmd.output() {
        Ok(out) if out.status.success() => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let mut summary_lines: Vec<&str> = Vec::new();
            let mut in_files = false;
            for line in stderr.lines() {
                let t = line.trim();
                if t.starts_with("=== Top") && t.contains("Files") {
                    in_files = true;
                    continue;
                }
                if t.starts_with("=== ") {
                    in_files = false;
                }
                if t.starts_with("wall_time")
                    || t.starts_with("eval:")
                    || (in_files && !t.is_empty() && summary_lines.len() < 6)
                {
                    summary_lines.push(t);
                }
            }
            if summary_lines.is_empty() {
                (3, format!("jix profile {target}: completed cleanly"))
            } else {
                (
                    3,
                    format!("jix profile {target}:\n{}", summary_lines.join("\n")),
                )
            }
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let first = stderr
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("profile failed");
            (1, format!("jix profile {target} failed: {first}"))
        }
        Err(e) => (1, format!("jix profile failed to start: {e}")),
    }
}

pub(super) fn execute_why_rebuild_target_command(args: Option<&[Json]>) -> (u8, String) {
    let Some(uri) = args.and_then(|a| a.first()).and_then(Json::as_str) else {
        return (1, "jix.whyRebuildTarget: missing document URI".to_owned());
    };
    let target = args
        .and_then(|a| a.get(1))
        .and_then(Json::as_str)
        .unwrap_or(".#default");
    let Ok(exe) = std::env::current_exe() else {
        return (
            1,
            "jix.whyRebuildTarget: could not locate jix binary".to_owned(),
        );
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["why-rebuild", target]);
    if let Some(dir) = work_dir_for_uri(uri) {
        cmd.current_dir(dir);
    }
    match cmd.output() {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let top: Vec<&str> = stdout
                .lines()
                .filter(|l| !l.trim().is_empty())
                .take(8)
                .collect();
            if top.is_empty() {
                (
                    3,
                    format!("jix why-rebuild {target}: no differences detected"),
                )
            } else {
                (3, format!("jix why-rebuild {target}:\n{}", top.join("\n")))
            }
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let first = stderr
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("why-rebuild failed");
            (1, format!("jix why-rebuild {target} failed: {first}"))
        }
        Err(e) => (1, format!("jix why-rebuild failed to start: {e}")),
    }
}

/// Static evaluation-performance hint diagnostics (Info severity = 3):
/// - `reimport-nixpkgs`: `import nixpkgs { ... }` or `import <nixpkgs> { ... }` inside a module/overlay file
/// - `ifd-yaml-shell`: `runCommand` shell invoking `yq` or `python` YAML parsing (suggests native `builtins.jix.*`)
fn collect_eval_perf_hints(uri: &str, ast: &Ast, src: &str, out: &mut Vec<ExtraDiagFinding>) {
    let file_name =
        uri_to_path(uri).and_then(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned));
    let is_entry_file = matches!(
        file_name.as_deref(),
        Some("flake.nix" | "default.nix" | "shell.nix")
    );
    let is_module_like = !is_entry_file
        && match ast.expr(ast.root) {
            Expr::Lambda {
                param: Param::Pattern { formals, .. },
                ..
            } => ast
                .formal_params(formals)
                .iter()
                .any(|fp| matches!(fp.name.slice(src), "pkgs" | "lib" | "config" | "osConfig")),
            Expr::Lambda {
                param: Param::Ident(sp),
                ..
            } => matches!(sp.slice(src), "final" | "self"),
            _ => false,
        };

    for (idx, expr) in ast.exprs.iter().enumerate() {
        let span = ast.spans[idx];
        let Expr::Apply { func, arg } = *expr else {
            continue;
        };

        // 1. Re-importing nixpkgs inside a module/overlay: `(import nixpkgs) { ... }` or `(import <nixpkgs>) { ... }`
        if is_module_like
            && matches!(ast.expr(arg), Expr::AttrSet { .. })
            && let Expr::Apply {
                func: import_fn,
                arg: import_target,
            } = ast.expr(func)
            && matches!(ast.expr(import_fn), Expr::Ident(sp) if sp.slice(src) == "import")
        {
            let target_is_nixpkgs = match ast.expr(import_target) {
                Expr::Ident(sp) => sp.slice(src) == "nixpkgs",
                Expr::SearchPath(sp) => sp.slice(src).trim() == "<nixpkgs>",
                Expr::Select { path, .. } => {
                    ast.attr_segments(path)
                        .last()
                        .and_then(|&s| attr_segment_static_name(ast, s, src))
                        .as_deref()
                        == Some("nixpkgs")
                }
                _ => false,
            };
            if target_is_nixpkgs {
                out.push(ExtraDiagFinding {
                    code: "reimport-nixpkgs",
                    severity: 3, // Info
                    span,
                    message: "re-importing `nixpkgs` inside a module/overlay duplicates package-set evaluation — prefer reusing the existing `pkgs` argument".to_owned(),
                    tags: Vec::new(),
                    quickfix: None,
                    related: Vec::new(),
                });
            }
        }

        // 2. `runCommand` / `pkgs.runCommand` shell invoking `yq` or `python` YAML parsing
        if let Some(script) = static_string_literal(ast, arg) {
            let lower = script.to_ascii_lowercase();
            let looks_like_yaml_shell = lower.contains("yq ")
                || lower.contains("/yq ")
                || (lower.contains("python") && lower.contains("yaml"));
            if looks_like_yaml_shell && is_run_command_call(ast, src, func) {
                out.push(ExtraDiagFinding {
                    code: "ifd-yaml-shell",
                    severity: 3, // Info
                    span,
                    message: "shell YAML conversion via `runCommand` can trigger IFD or extra derivations — consider native `builtins.jix.fromYAMLDocs or ...` / `builtins.jix.toYAML or ...`".to_owned(),
                    tags: Vec::new(),
                    quickfix: None,
                    related: Vec::new(),
                });
            }
        }
    }
}

fn is_run_command_call(ast: &Ast, src: &str, mut id: ExprId) -> bool {
    // Walk up curried `runCommand name attrs script` / `pkgs.runCommandNoCC name attrs script`
    for _ in 0..4 {
        match ast.expr(id) {
            Expr::Ident(sp) => {
                let n = sp.slice(src);
                return matches!(
                    n,
                    "runCommand" | "runCommandCC" | "runCommandLocal" | "runCommandNoCC"
                );
            }
            Expr::Select { path, .. } => {
                if let Some(last) = ast
                    .attr_segments(path)
                    .last()
                    .and_then(|&s| attr_segment_static_name(ast, s, src))
                {
                    return matches!(
                        last.as_str(),
                        "runCommand" | "runCommandCC" | "runCommandLocal" | "runCommandNoCC"
                    );
                }
                return false;
            }
            Expr::Apply { func, .. } => id = func,
            _ => return false,
        }
    }
    false
}

// --- 5. Nested-`with` Origin Inlay Hints & `inlayHint/resolve` ---

/// Inside ambiguous nested `with a; with b; ...` blocks (depth >= 2), emit subtle `<env>.`
/// origin inlay hints for bare identifiers resolved statically to an enclosing `with` attrset.
pub(super) fn compute_nested_with_inlay_hints(
    uri: &str,
    text: &str,
    req_start: usize,
    req_end: usize,
    open_docs: &HashMap<String, String>,
) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let scopes = analyze_scopes(&ast, text);
    let mut hints = Vec::new();
    let mut seen_offsets = HashSet::new();

    for (idx, expr) in ast.exprs.iter().enumerate() {
        let Expr::Ident(sp) = *expr else {
            continue;
        };
        let off = sp.start as usize;
        if off < req_start || off > req_end || !seen_offsets.insert(off) {
            continue;
        }
        let name = sp.slice(text);
        if scopes.ident_resolutions.contains_key(&sp)
            || GLOBAL_NAMES.contains(&name)
            || NIX_KEYWORDS.contains(&name)
        {
            continue;
        }
        let envs = enclosing_with_envs_at(&ast, text, off);
        if envs.len() < 2 {
            continue;
        }
        for (env_expr, env_segs_opt) in envs {
            let env_label = env_segs_opt
                .as_ref()
                .map(|s| s.join("."))
                .unwrap_or_else(|| ast.span(env_expr).slice(text).trim().to_owned());
            if resolve_expr_to_attr_target(
                uri,
                &ast,
                text,
                &scopes,
                env_expr,
                &[name.to_owned()],
                name.to_owned(),
                open_docs,
            )
            .is_some()
            {
                let (line, character) = offset_to_line_col(text, off);
                hints.push(json!({
                    "position": { "line": line, "character": character },
                    "label": format!("{env_label}."),
                    "kind": 2,
                    "paddingLeft": false,
                    "paddingRight": false,
                    "data": {
                        "kind": "withOrigin",
                        "env": env_label,
                        "attr": name
                    }
                }));
                break;
            }
        }
        let _ = idx;
    }

    hints
}

fn format_unix_date_utc(secs: u64) -> String {
    // Civil date conversion (Howard Hinnant's algorithm) — zero external deps
    let days = (secs / 86_400) as i64;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

/// Handle LSP `inlayHint/resolve` to populate rich Markdown tooltips lazily on hover.
pub(super) fn resolve_inlay_hint(mut hint: Json, open_docs: &HashMap<String, String>) -> Json {
    let Some(data) = hint.get("data").cloned() else {
        return hint;
    };
    let kind = data.get("kind").and_then(Json::as_str).unwrap_or("");
    let tooltip_md: Option<String> = match kind {
        "flakeLock" => {
            let uri = data.get("uri").and_then(Json::as_str).unwrap_or("");
            let input = data.get("input").and_then(Json::as_str).unwrap_or("");
            build_flake_lock_tooltip(uri, input)
        }
        "withOrigin" => {
            let env = data.get("env").and_then(Json::as_str).unwrap_or("");
            let attr = data.get("attr").and_then(Json::as_str).unwrap_or("");
            if !env.is_empty() && !attr.is_empty() {
                Some(format!(
                    "Attribute **`{attr}`** resolved from enclosing **`with {env};`** scope."
                ))
            } else {
                None
            }
        }
        "letType" => {
            let uri = data.get("uri").and_then(Json::as_str).unwrap_or("");
            let name = data.get("name").and_then(Json::as_str).unwrap_or("");
            let ty = data.get("type").and_then(Json::as_str).unwrap_or("");
            let snippet = open_docs.get(uri).and_then(|src| {
                let start = data.get("rhsStart").and_then(Json::as_u64)? as usize;
                let end = data.get("rhsEnd").and_then(Json::as_u64)? as usize;
                src.get(start..end.min(src.len()))
                    .and_then(format_nix_hover_snippet)
            });
            if !name.is_empty() && !ty.is_empty() {
                let mut md = format!("**`{name}`** — inferred type **`{ty}`**");
                if let Some(snip) = snippet {
                    md.push_str(&format!("\n\n```nix\n{snip}\n```"));
                }
                Some(md)
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(md) = tooltip_md
        && let Some(map) = hint.as_object_mut()
    {
        map.insert(
            "tooltip".to_owned(),
            json!({
                "kind": "markdown",
                "value": md
            }),
        );
    }
    hint
}

fn build_flake_lock_tooltip(uri: &str, input_name: &str) -> Option<String> {
    let cur_path = uri_to_path(uri)?;
    let lock_path = cur_path.parent()?.join("flake.lock");
    let lock_text = std::fs::read_to_string(&lock_path).ok()?;
    let lock_json: Json = serde_json::from_str(&lock_text).ok()?;
    let node_key = resolve_lock_node_key(&lock_json, input_name)?;
    let node = lock_json.pointer(&format!("/nodes/{node_key}"))?;
    let locked = node.get("locked")?;

    let mut lines = vec![format!("**Flake input `{input_name}`** (`flake.lock`)")];
    let ltype = locked.get("type").and_then(Json::as_str);
    if let (Some(t), Some(owner), Some(repo)) = (
        ltype,
        locked.get("owner").and_then(Json::as_str),
        locked.get("repo").and_then(Json::as_str),
    ) {
        lines.push(format!("- **Source:** `{t}:{owner}/{repo}`"));
    } else if let Some(url) = locked.get("url").and_then(Json::as_str) {
        lines.push(format!("- **URL:** `{url}`"));
    }
    if let Some(rev) = locked.get("rev").and_then(Json::as_str) {
        lines.push(format!("- **Revision:** `{rev}`"));
    }
    if let Some(ts) = locked.get("lastModified").and_then(Json::as_u64) {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let date = format_unix_date_utc(ts);
        let age = format_relative_age(ts, now_secs);
        lines.push(format!("- **Locked:** `{date}` ({age})"));
    }
    if let Some(nar_hash) = locked.get("narHash").and_then(Json::as_str) {
        lines.push(format!("- **NAR hash:** `{nar_hash}`"));
    }
    Some(lines.join("\n"))
}

// --- Unit & Protocol Tests ---

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unused_single_lambda_at_param_dead_branches_and_placeholder_hash() {
        let src = r#"let
  f = unusedArg: 42;
  g = unusedAt@{ a, ... }: a;
  d1 = if true then 1 else 2;
  d2 = if false then 3 else 4;
  d3 = lib.mkIf false { enable = true; };
  pkg = { hash = lib.fakeHash; cargoHash = ""; };
in [ f g d1 d2 d3 pkg ]
"#;
        let diags = collect_diagnostics(src);
        let has = |code: &str, sev: u64, tags: Option<Json>| {
            diags.iter().any(|d| {
                d.get("code").and_then(Json::as_str) == Some(code)
                    && d.get("severity").and_then(Json::as_u64) == Some(sev)
                    && (tags.is_none() || d.get("tags") == tags.as_ref())
            })
        };

        // Single-ident unused lambda param: Warning (2) + Unnecessary ([1])
        assert!(
            has("unused-lambda-param", 2, Some(json!([1]))),
            "diags: {diags:#?}"
        );
        // Unused `@` binding: Hint (4) + Unnecessary ([1])
        assert!(
            has("unused-at-param", 4, Some(json!([1]))),
            "diags: {diags:#?}"
        );
        // Unreachable branches (`if true`, `if false`, `mkIf false`): 3 dimmed hints
        let unreachable_count = diags
            .iter()
            .filter(|d| {
                d.get("code").and_then(Json::as_str) == Some("unreachable-branch")
                    && d.get("tags") == Some(&json!([1]))
            })
            .count();
        assert_eq!(unreachable_count, 3, "diags: {diags:#?}");

        // Placeholder hashes: 2 yellow warning squigglies (`lib.fakeHash` and `""`)
        let placeholder_count = diags
            .iter()
            .filter(|d| {
                d.get("code").and_then(Json::as_str) == Some("placeholder-hash")
                    && d.get("severity").and_then(Json::as_u64) == Some(2)
            })
            .count();
        assert_eq!(placeholder_count, 2, "diags: {diags:#?}");

        // Code lenses include clickable auto-update links for BOTH placeholder hashes
        let lenses = compute_code_lenses("file:///tmp/pkg.nix", src);
        assert_eq!(lenses.len(), 2, "lenses: {lenses:#?}");
        assert_eq!(
            lenses[0].pointer("/command/command").and_then(Json::as_str),
            Some("jix.fixHash")
        );
        assert_eq!(
            lenses[1].pointer("/command/command").and_then(Json::as_str),
            Some("jix.fixHash")
        );
    }

    #[test]
    fn unused_flake_input_and_flake_output_code_lenses() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-ind-flake-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let flake_path = dir.join("flake.nix");
        let flake_src = r#"{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    used-via-follows.url = "github:numtide/flake-utils";
    helper = {
      url = "github:example/helper";
      inputs.utils.follows = "used-via-follows";
    };
    never-used.url = "github:example/dead";
  };
  outputs = { self, nixpkgs, helper }: {
    packages.x86_64-linux.default = nixpkgs.legacyPackages.x86_64-linux.hello;
    nixosConfigurations.voyager = {};
  };
}
"#;
        std::fs::write(&flake_path, flake_src).unwrap();
        let uri = path_to_uri(&flake_path);
        let mut cache = JixdEvalCache::with_default_ttl();
        let diags =
            collect_diagnostics_for_doc(&mut cache, &uri, std::slice::from_ref(&dir), flake_src);

        let unused_inputs: Vec<&str> = diags
            .iter()
            .filter(|d| {
                d.get("code").and_then(Json::as_str) == Some("unused-flake-input")
                    && d.get("tags") == Some(&json!([1]))
            })
            .filter_map(|d| d.get("message").and_then(Json::as_str))
            .collect();
        assert_eq!(
            unused_inputs.len(),
            1,
            "expected only never-used: {diags:#?}"
        );
        assert!(
            unused_inputs[0].contains("never-used"),
            "got: {unused_inputs:?}"
        );

        let lenses = compute_code_lenses(&uri, flake_src);
        let cmds: Vec<&str> = lenses
            .iter()
            .filter_map(|l| l.pointer("/command/command").and_then(Json::as_str))
            .collect();
        assert!(cmds.contains(&"jix.evalTarget"), "lenses: {lenses:#?}");
        assert!(cmds.contains(&"jix.buildTarget"), "lenses: {lenses:#?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplicate_attr_shadowing_nested_with_impure_search_path_and_legacy_let() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-ind-safety-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("flake.nix"), "{ outputs = { self }: {}; }\n").unwrap();
        let mod_path = dir.join("mod.nix");
        let src = r#"let
  x = 1;
  dup = { a = 1; a = 2; };
  inner = let x = 2; in x;
  nested = with { a = 1; }; with { b = 2; }; a + b;
  impure = <nixpkgs>;
  old = let { body = 1; };
in [ x dup inner nested impure old ]
"#;
        std::fs::write(&mod_path, src).unwrap();
        let uri = path_to_uri(&mod_path);
        let mut cache = JixdEvalCache::with_default_ttl();
        let diags = collect_diagnostics_for_doc(&mut cache, &uri, std::slice::from_ref(&dir), src);

        // `duplicate-attr` has clickable `relatedInformation`
        let dup = diags
            .iter()
            .find(|d| d.get("code").and_then(Json::as_str) == Some("duplicate-attr"))
            .expect("duplicate-attr diag");
        assert!(
            dup.pointer("/relatedInformation/0/location/uri")
                .and_then(Json::as_str)
                == Some(uri.as_str()),
            "expected relatedInformation on duplicate-attr: {dup:#?}"
        );

        // `shadowed-variable` has clickable `relatedInformation`
        let shadow = diags
            .iter()
            .find(|d| d.get("code").and_then(Json::as_str) == Some("shadowed-variable"))
            .expect("shadowed-variable diag");
        assert!(
            shadow
                .pointer("/relatedInformation/0/location/range/start/line")
                .and_then(Json::as_u64)
                == Some(1),
            "expected relatedInformation pointing to line 1: {shadow:#?}"
        );

        // `nested-with` has Warning + clickable `relatedInformation`
        let nw = diags
            .iter()
            .find(|d| d.get("code").and_then(Json::as_str) == Some("nested-with"))
            .expect("nested-with diag");
        assert!(
            nw.pointer("/relatedInformation/0/location").is_some(),
            "got: {nw:#?}"
        );

        // `impure-search-path` inside a flake repo
        assert!(
            diags
                .iter()
                .any(|d| d.get("code").and_then(Json::as_str) == Some("impure-search-path"))
        );

        // `legacy-let` carries Deprecated ([2]) strikethrough
        assert!(diags.iter().any(|d| {
            d.get("code").and_then(Json::as_str) == Some("legacy-let")
                && d.get("tags") == Some(&json!([2]))
        }));

        // Nested-`with` origin inlay hints resolve `a` -> `{ a = 1; }.` and `b` -> `{ b = 2; }.`
        let whints = compute_nested_with_inlay_hints(&uri, src, 0, src.len(), &HashMap::new());
        assert_eq!(whints.len(), 2, "nested with hints: {whints:#?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn document_colors_and_color_presentations() {
        let src = r##"{
  bg = "#1e1e2e";
  fg = "#cdd6f4cc";
  short = "#0f8";
  accent = "rgb(137, 180, 250)";
  alpha = "rgba(30, 30, 46, 0.5)";
  url = "https://example.com/page#abcdef";
  css = ''
    color: #f38ba8;
    background: #11111b;
  '';
}
"##;
        let colors = compute_document_colors(src);
        assert_eq!(
            colors.len(),
            7,
            "expected 7 colors (excluding URL anchor): {colors:#?}"
        );
        // Verify first color `#1e1e2e` -> r=30/255, g=30/255, b=46/255
        let r = colors[0]
            .pointer("/color/red")
            .and_then(Json::as_f64)
            .unwrap();
        assert!((r - 30.0 / 255.0).abs() < 1e-4);

        let range = colors[0].get("range").unwrap();
        let pres =
            compute_color_presentations(range, 30.0 / 255.0, 30.0 / 255.0, 46.0 / 255.0, 1.0);
        assert_eq!(pres[0].get("label").and_then(Json::as_str), Some("#1e1e2e"));
        assert_eq!(
            pres[1].get("label").and_then(Json::as_str),
            Some("rgb(30, 30, 46)")
        );

        let pres_alpha = compute_color_presentations(range, 1.0, 0.0, 0.0, 0.5);
        assert_eq!(
            pres_alpha[0].get("label").and_then(Json::as_str),
            Some("#ff000080")
        );
        assert_eq!(
            pres_alpha[1].get("label").and_then(Json::as_str),
            Some("rgba(255, 0, 0, 0.5)")
        );
    }

    #[test]
    fn batch_pkg_meta_eval_in_real_vm() {
        let mock_pkgs = r#"{
  hello = { meta = { broken = false; insecure = false; unfree = false; }; };
  oldPkg = { meta = { broken = true; }; };
  vulnPkg = { meta = { insecure = true; knownVulnerabilities = [ "CVE-2026-0001" ]; }; };
  spotify = { meta = { unfree = true; }; };
}"#;
        let names: Vec<String> = vec![
            "hello".into(),
            "oldPkg".into(),
            "vulnPkg".into(),
            "spotify".into(),
        ];
        let expr = build_batch_pkg_meta_expr(mock_pkgs, &names);
        let mut vm = jix_vm::Vm::new();
        let val = vm.eval_str(&expr).unwrap();
        let results: Vec<Json> = serde_json::from_str(&vm.format_json(val).unwrap()).unwrap();
        assert_eq!(results.len(), 4);

        let mut findings = Vec::new();
        for (name, entry) in names.iter().zip(results.iter()) {
            validate_pkg_meta_entry(name, Span::new(0, 5), entry, &mut findings);
        }
        assert_eq!(findings.len(), 3, "findings: {findings:#?}");
        assert_eq!(findings[0].code, "broken-package");
        assert_eq!(findings[0].tags, vec![2]);
        assert_eq!(findings[1].code, "insecure-package");
        assert!(findings[1].message.contains("1 known"));
        assert_eq!(findings[2].code, "unfree-package");
        assert_eq!(findings[2].severity, 3);
    }

    #[test]
    fn json_rpc_code_lens_colors_and_inlay_hint_resolve() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-ind-rpc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let flake_path = dir.join("flake.nix");
        let flake_src = r##"{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { self, nixpkgs }: {
    theme = "#1e1e2e";
    pkg = { hash = lib.fakeHash; };
  };
}
"##;
        let lock_src = r#"{
  "nodes": {
    "nixpkgs": {
      "locked": {
        "type": "github",
        "owner": "NixOS",
        "repo": "nixpkgs",
        "lastModified": 1700000000,
        "narHash": "sha256-testNarHash==",
        "rev": "abcdef1234567890abcdef1234567890abcdef12"
      }
    },
    "root": { "inputs": { "nixpkgs": "nixpkgs" } }
  },
  "root": "root",
  "version": 7
}
"#;
        std::fs::write(&flake_path, flake_src).unwrap();
        std::fs::write(dir.join("flake.lock"), lock_src).unwrap();
        let uri = path_to_uri(&flake_path);

        let frame = |v: Json| -> Vec<u8> {
            let s = serde_json::to_string(&v).unwrap();
            format!("Content-Length: {}\r\n\r\n{}", s.len(), s).into_bytes()
        };

        let mut input = Vec::new();
        input.extend(frame(
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
        ));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "nix", "version": 1, "text": flake_src } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/documentColor",
            "params": { "textDocument": { "uri": uri } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/codeLens",
            "params": { "textDocument": { "uri": uri } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "inlayHint/resolve",
            "params": {
                "position": { "line": 1, "character": 59 },
                "label": " · abcdef1",
                "data": { "kind": "flakeLock", "uri": uri, "input": "nixpkgs" }
            }
        })));
        input.extend(frame(
            json!({ "jsonrpc": "2.0", "id": 5, "method": "shutdown" }),
        ));
        input.extend(frame(json!({ "jsonrpc": "2.0", "method": "exit" })));

        let mut reader = io::Cursor::new(input);
        let mut output = Vec::new();
        assert_eq!(run_lsp_io(&mut reader, &mut output), ExitCode::SUCCESS);

        let mut out_reader = io::Cursor::new(output);
        let mut messages = Vec::new();
        while let Some(msg) = read_rpc_message(&mut out_reader) {
            messages.push(msg);
        }

        let init = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(1))
            .unwrap();
        assert_eq!(
            init.pointer("/result/capabilities/colorProvider")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert!(
            init.pointer("/result/capabilities/codeLensProvider")
                .is_some()
        );
        assert_eq!(
            init.pointer("/result/capabilities/inlayHintProvider/resolveProvider")
                .and_then(Json::as_bool),
            Some(true)
        );

        let colors = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(2))
            .unwrap();
        assert_eq!(
            colors
                .pointer("/result")
                .and_then(Json::as_array)
                .unwrap()
                .len(),
            1
        );

        let lenses = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(3))
            .unwrap();
        assert!(
            lenses
                .pointer("/result")
                .and_then(Json::as_array)
                .unwrap()
                .iter()
                .any(|l| {
                    l.pointer("/command/command").and_then(Json::as_str) == Some("jix.fixHash")
                })
        );

        let resolved = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(4))
            .unwrap();
        let tip = resolved
            .pointer("/result/tooltip/value")
            .and_then(Json::as_str)
            .unwrap_or("");
        assert!(tip.contains("github:NixOS/nixpkgs"), "tip: {tip}");
        assert!(tip.contains("abcdef1234567890"), "tip: {tip}");
        assert!(tip.contains("sha256-testNarHash=="), "tip: {tip}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn eval_perf_hints_and_profile_why_rebuild_lenses() {
        let mod_src = r#"{ pkgs, lib, nixpkgs, ... }: {
  badPkgs = import nixpkgs { system = "x86_64-linux"; };
  manifest = pkgs.runCommand "manifest.json" {} "yq -o=json . input.yaml > $out";
}"#;
        let ast = parse(mod_src).unwrap();
        let findings = collect_indicator_diagnostics("file:///tmp/module.nix", &ast, mod_src, true);
        assert!(
            findings.iter().any(|f| f.code == "reimport-nixpkgs"),
            "expected reimport-nixpkgs finding, got: {findings:#?}"
        );
        assert!(
            findings.iter().any(|f| f.code == "ifd-yaml-shell"),
            "expected ifd-yaml-shell finding, got: {findings:#?}"
        );

        let mut lenses = Vec::new();
        push_eval_build_lenses(
            "file:///tmp/flake.nix",
            "packages.x86_64-linux.app = {};",
            Span::new(0, 8),
            ".#packages.x86_64-linux.app",
            &mut lenses,
        );
        let cmds: Vec<&str> = lenses
            .iter()
            .filter_map(|l| l.pointer("/command/command").and_then(Json::as_str))
            .collect();
        assert!(cmds.contains(&"jix.evalTarget"), "cmds: {cmds:?}");
        assert!(cmds.contains(&"jix.buildTarget"), "cmds: {cmds:?}");
        assert!(cmds.contains(&"jix.profileTarget"), "cmds: {cmds:?}");
        assert!(cmds.contains(&"jix.whyRebuildTarget"), "cmds: {cmds:?}");
    }

    #[test]
    fn document_colors_handles_multibyte_utf8_strings_without_panicking() {
        let src = r##"{
  prompt = "ᛗ — ready 🚀 #1e1e2e";
  block = ''
    icon = ᛗ;
    url = https://example.com/#deadbeef;
    fg = rgb(12, 34, 56);
    note = "日本語 #ff00aa";
  '';
}"##;
        let colors = compute_document_colors(src);
        assert_eq!(
            colors.len(),
            3,
            "expected 3 colors (#1e1e2e, rgb(12,34,56), #ff00aa), got: {colors:#?}"
        );
    }
}
