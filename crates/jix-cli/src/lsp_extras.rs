//! Extended LSP intelligence, diagnostics, navigation, completions, and runtime settings
//! for `jix lsp` (2A diagnostics & typing checks, 2B navigation/hover/completions, 2C protocol polish).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use jix_ir::GLOBAL_NAMES;
use jix_syntax::{
    Ast, AttrSegment, BinaryOp, Binding, Expr, ExprId, Param, Span, StringPart, parse,
};
use serde_json::{Value as Json, json};

use super::*;

// --- 2C: Runtime Settings (`initializationOptions` & `workspace/didChangeConfiguration`) ---

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct LspRuntimeSettings {
    pub flake: Option<String>,
    pub host: Option<String>,
    pub home_user: Option<String>,
    pub bindings: HashMap<String, String>,
    pub formatter: Option<String>,
    pub inlay_hints: Option<bool>,
    pub code_lens: Option<bool>,
    pub color_swatches: Option<bool>,
    pub lint: Option<bool>,
    pub auto_start_daemon: Option<bool>,
}

pub(super) fn parse_lsp_settings_json(raw: &Json) -> LspRuntimeSettings {
    let mut out = LspRuntimeSettings::default();
    let root = raw
        .pointer("/settings/jix")
        .or_else(|| raw.get("jix"))
        .or_else(|| raw.get("settings"))
        .unwrap_or(raw);
    let Some(obj) = root.as_object() else {
        return out;
    };

    if let Some(s) = obj.get("flake").and_then(Json::as_str)
        && !s.trim().is_empty()
    {
        out.flake = Some(s.trim().to_owned());
    }
    if let Some(s) = obj.get("host").and_then(Json::as_str)
        && !s.trim().is_empty()
    {
        out.host = Some(s.trim().to_owned());
    }
    if let Some(s) = obj
        .get("homeUser")
        .or_else(|| obj.get("home_user"))
        .or_else(|| obj.get("home-user"))
        .and_then(Json::as_str)
        && !s.trim().is_empty()
    {
        out.home_user = Some(s.trim().to_owned());
    }
    if let Some(s) = obj.get("formatter").and_then(Json::as_str)
        && !s.trim().is_empty()
    {
        out.formatter = Some(s.trim().to_owned());
    }
    if let Some(b) = obj
        .get("inlayHints")
        .or_else(|| obj.get("inlay_hints"))
        .and_then(|v| {
            v.as_bool()
                .or_else(|| v.get("enable").and_then(Json::as_bool))
        })
    {
        out.inlay_hints = Some(b);
    }
    if let Some(b) = obj
        .get("codeLens")
        .or_else(|| obj.get("code_lens"))
        .and_then(|v| {
            v.as_bool()
                .or_else(|| v.get("enable").and_then(Json::as_bool))
        })
    {
        out.code_lens = Some(b);
    }
    if let Some(b) = obj
        .get("colorSwatches")
        .or_else(|| obj.get("color_swatches"))
        .or_else(|| obj.get("colors"))
        .and_then(|v| {
            v.as_bool()
                .or_else(|| v.get("enable").and_then(Json::as_bool))
        })
    {
        out.color_swatches = Some(b);
    }
    if let Some(b) = obj.get("lint").and_then(|v| {
        v.as_bool()
            .or_else(|| v.get("enable").and_then(Json::as_bool))
    }) {
        out.lint = Some(b);
    }
    if let Some(b) = obj
        .get("autoStartDaemon")
        .or_else(|| obj.get("auto_start_daemon"))
        .or_else(|| root.pointer("/daemon/autoStart"))
        .and_then(Json::as_bool)
    {
        out.auto_start_daemon = Some(b);
    }
    if let Some(bmap) = obj.get("bindings").and_then(Json::as_object) {
        for (k, v) in bmap {
            if let Some(expr) = v.as_str()
                && !k.is_empty()
                && !expr.trim().is_empty()
            {
                out.bindings.insert(k.clone(), expr.trim().to_owned());
            }
        }
    }
    out
}

pub(super) fn merge_lsp_config(mut file_cfg: LspConfig, runtime: &LspRuntimeSettings) -> LspConfig {
    if file_cfg.flake.is_none() {
        file_cfg.flake = runtime.flake.clone();
    }
    if file_cfg.host.is_none() {
        file_cfg.host = runtime.host.clone();
    }
    if file_cfg.home_user.is_none() {
        file_cfg.home_user = runtime.home_user.clone();
    }
    for (k, v) in &runtime.bindings {
        file_cfg
            .bindings
            .entry(k.clone())
            .or_insert_with(|| v.clone());
    }
    file_cfg
}

pub(super) fn format_document_with_setting(text: &str, formatter: Option<&str>) -> Vec<Json> {
    let Some(raw) = formatter.map(str::trim).filter(|s| !s.is_empty()) else {
        return format_document_edits(text);
    };
    match raw {
        "builtin" | "none" => format_document_with_formatters(text, &[]),
        "nixfmt" => format_document_with_formatters(text, &[("nixfmt", &[])]),
        "nixpkgs-fmt" => format_document_with_formatters(text, &[("nixpkgs-fmt", &[])]),
        "alejandra" => format_document_with_formatters(text, &[("alejandra", &["--quiet"])]),
        custom => {
            let parts: Vec<&str> = custom.split_whitespace().collect();
            if let Some((&bin, args)) = parts.split_first() {
                format_document_with_formatters(text, &[(bin, args)])
            } else {
                format_document_edits(text)
            }
        }
    }
}

pub(super) fn make_watch_files_registration_request(req_id: &str) -> Json {
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "client/registerCapability",
        "params": {
            "registrations": [
                {
                    "id": "jix-lsp-watch-files",
                    "method": "workspace/didChangeWatchedFiles",
                    "registerOptions": {
                        "watchers": [
                            { "globPattern": "**/flake.nix" },
                            { "globPattern": "**/flake.lock" },
                            { "globPattern": "**/.jix-lsp.toml" }
                        ]
                    }
                }
            ]
        }
    })
}

// --- 2A: Static Diagnostics & Quick-Fixes ---

#[derive(Clone, Debug)]
pub(super) struct ExtraDiagFinding {
    pub code: &'static str,
    pub severity: u8,
    pub span: Span,
    pub message: String,
    pub tags: Vec<u8>,
    pub quickfix: Option<(String, Span, String)>,
    pub related: Vec<(String, Span, String)>,
}

pub(super) fn make_extra_diag_json(text: &str, f: &ExtraDiagFinding) -> Json {
    let (sl, sc) = offset_to_line_col(text, f.span.start as usize);
    let (el, ec) = offset_to_line_col(text, f.span.end as usize);
    let mut obj = json!({
        "range": {
            "start": { "line": sl, "character": sc },
            "end": { "line": el, "character": ec }
        },
        "severity": f.severity,
        "code": f.code,
        "source": "jix-lsp",
        "message": f.message
    });
    if let Some(map) = obj.as_object_mut() {
        if !f.tags.is_empty() {
            map.insert("tags".to_owned(), json!(f.tags));
        }
        if !f.related.is_empty() {
            let rel: Vec<Json> = f
                .related
                .iter()
                .map(|(ruri, rspan, rmsg)| {
                    json!({
                        "location": {
                            "uri": ruri,
                            "range": span_to_range_json(text, rspan.start as usize, rspan.end as usize)
                        },
                        "message": rmsg
                    })
                })
                .collect();
            map.insert("relatedInformation".to_owned(), Json::Array(rel));
        }
    }
    obj
}

fn find_best_fuzzy_name(needle: &str, candidates: &[&str]) -> Option<String> {
    let needle_len = needle.chars().count();
    let max_dist = if needle_len <= 2 { 1 } else { 2 };
    let mut best: Option<(usize, &str)> = None;
    for &cand in candidates {
        if cand.starts_with("__") || cand == needle {
            continue;
        }
        let cand_len = cand.chars().count();
        if needle_len == 1 && cand_len == 1 {
            continue;
        }
        let dist = damerau_levenshtein(needle, cand);
        if dist == 0 || dist > max_dist || dist >= needle_len.max(cand_len) {
            continue;
        }
        if best.is_none_or(|(bd, bs)| (dist, cand) < (bd, bs)) {
            best = Some((dist, cand));
        }
    }
    best.map(|(_, s)| s.to_owned())
}

/// Collect ALL undefined variables outside `with` scopes, with fuzzy "did you mean" suggestions.
pub(super) fn collect_undefined_var_findings(ast: &Ast, src: &str) -> Vec<ExtraDiagFinding> {
    let mut out = Vec::new();
    let mut scopes: Vec<HashSet<&str>> = Vec::new();
    visit_undef_expr(ast, src, ast.root, &mut scopes, 0, &mut out);
    out
}

fn is_defined_in_scopes(scopes: &[HashSet<&str>], name: &str) -> bool {
    scopes.iter().rev().any(|f| f.contains(name)) || GLOBAL_NAMES.contains(&name)
}

fn report_undef_ident(
    scopes: &[HashSet<&str>],
    sp: Span,
    name: &str,
    out: &mut Vec<ExtraDiagFinding>,
) {
    let mut cands: Vec<&str> = Vec::new();
    for frame in scopes {
        cands.extend(frame.iter().copied());
    }
    cands.extend(GLOBAL_NAMES.iter().copied());
    let suggestion = find_best_fuzzy_name(name, &cands);
    let message = match suggestion {
        Some(ref s) => format!("undefined variable `{name}` — did you mean `{s}`?"),
        None => format!("undefined variable `{name}`"),
    };
    let quickfix = suggestion.map(|s| (format!("Replace `{name}` with `{s}`"), sp, s));
    out.push(ExtraDiagFinding {
        code: "undefined-variable",
        severity: 1,
        span: sp,
        message,
        tags: Vec::new(),
        quickfix,
        related: Vec::new(),
    });
}

fn visit_undef_attr_segments<'a>(
    ast: &Ast,
    src: &'a str,
    path: jix_syntax::Range,
    scopes: &mut Vec<HashSet<&'a str>>,
    with_depth: usize,
    out: &mut Vec<ExtraDiagFinding>,
) {
    for seg in ast.attr_segments(path) {
        match *seg {
            AttrSegment::Ident(_) => {}
            AttrSegment::String { parts, .. } => {
                for p in ast.string_parts(parts) {
                    if let StringPart::Interp(e) = *p {
                        visit_undef_expr(ast, src, e, scopes, with_depth, out);
                    }
                }
            }
            AttrSegment::Dynamic { expr, .. } => {
                visit_undef_expr(ast, src, expr, scopes, with_depth, out);
            }
        }
    }
}

fn visit_undef_recursive_bindings<'a>(
    ast: &Ast,
    src: &'a str,
    bindings: jix_syntax::Range,
    body: Option<ExprId>,
    scopes: &mut Vec<HashSet<&'a str>>,
    with_depth: usize,
    out: &mut Vec<ExtraDiagFinding>,
) {
    let mut frame: HashSet<&'a str> = HashSet::new();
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
                        if from.is_none() && with_depth == 0 && !is_defined_in_scopes(scopes, name)
                        {
                            report_undef_ident(scopes, sp, name, out);
                        }
                        frame.insert(name);
                    }
                }
            }
        }
    }
    scopes.push(frame);
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, value, .. } => {
                visit_undef_attr_segments(ast, src, path, scopes, with_depth, out);
                visit_undef_expr(ast, src, value, scopes, with_depth, out);
            }
            Binding::Inherit { from, attrs, .. } => {
                if let Some(e) = from {
                    visit_undef_expr(ast, src, e, scopes, with_depth, out);
                }
                visit_undef_attr_segments(ast, src, attrs, scopes, with_depth, out);
            }
        }
    }
    if let Some(b) = body {
        visit_undef_expr(ast, src, b, scopes, with_depth, out);
    }
    scopes.pop();
}

fn visit_undef_expr<'a>(
    ast: &Ast,
    src: &'a str,
    id: ExprId,
    scopes: &mut Vec<HashSet<&'a str>>,
    with_depth: usize,
    out: &mut Vec<ExtraDiagFinding>,
) {
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::SearchPath(_) | Expr::Uri(_) => {}
        Expr::Ident(sp) => {
            if with_depth == 0 {
                let name = sp.slice(src);
                if !is_defined_in_scopes(scopes, name) {
                    report_undef_ident(scopes, sp, name, out);
                }
            }
        }
        Expr::String(parts) | Expr::Path { parts, .. } => {
            for p in ast.string_parts(parts) {
                if let StringPart::Interp(e) = *p {
                    visit_undef_expr(ast, src, e, scopes, with_depth, out);
                }
            }
        }
        Expr::List(items) => {
            for &e in ast.expr_list(items) {
                visit_undef_expr(ast, src, e, scopes, with_depth, out);
            }
        }
        Expr::Unary { operand, .. } => {
            visit_undef_expr(ast, src, operand, scopes, with_depth, out);
        }
        Expr::Binary { lhs, rhs, .. } => {
            visit_undef_expr(ast, src, lhs, scopes, with_depth, out);
            visit_undef_expr(ast, src, rhs, scopes, with_depth, out);
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            visit_undef_expr(ast, src, cond, scopes, with_depth, out);
            visit_undef_expr(ast, src, then_branch, scopes, with_depth, out);
            visit_undef_expr(ast, src, else_branch, scopes, with_depth, out);
        }
        Expr::Assert { cond, body } => {
            visit_undef_expr(ast, src, cond, scopes, with_depth, out);
            visit_undef_expr(ast, src, body, scopes, with_depth, out);
        }
        Expr::With { env, body } => {
            visit_undef_expr(ast, src, env, scopes, with_depth, out);
            visit_undef_expr(ast, src, body, scopes, with_depth + 1, out);
        }
        Expr::Select {
            target,
            path,
            default,
        } => {
            visit_undef_expr(ast, src, target, scopes, with_depth, out);
            visit_undef_attr_segments(ast, src, path, scopes, with_depth, out);
            if let Some(d) = default {
                visit_undef_expr(ast, src, d, scopes, with_depth, out);
            }
        }
        Expr::HasAttr { target, path } => {
            visit_undef_expr(ast, src, target, scopes, with_depth, out);
            visit_undef_attr_segments(ast, src, path, scopes, with_depth, out);
        }
        Expr::Apply { func, arg } => {
            visit_undef_expr(ast, src, func, scopes, with_depth, out);
            visit_undef_expr(ast, src, arg, scopes, with_depth, out);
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
            scopes.push(frame);
            if let Param::Pattern { formals, .. } = param {
                for fp in ast.formal_params(formals) {
                    if let Some(def) = fp.default {
                        visit_undef_expr(ast, src, def, scopes, with_depth, out);
                    }
                }
            }
            visit_undef_expr(ast, src, body, scopes, with_depth, out);
            scopes.pop();
        }
        Expr::LetIn { bindings, body } => {
            visit_undef_recursive_bindings(ast, src, bindings, Some(body), scopes, with_depth, out);
        }
        Expr::AttrSet {
            is_rec,
            is_legacy_let,
            bindings,
        } => {
            if is_rec || is_legacy_let {
                visit_undef_recursive_bindings(ast, src, bindings, None, scopes, with_depth, out);
            } else {
                for b in ast.bindings(bindings) {
                    match *b {
                        Binding::Attr { path, value, .. } => {
                            visit_undef_attr_segments(ast, src, path, scopes, with_depth, out);
                            visit_undef_expr(ast, src, value, scopes, with_depth, out);
                        }
                        Binding::Inherit { from, attrs, .. } => {
                            if let Some(e) = from {
                                visit_undef_expr(ast, src, e, scopes, with_depth, out);
                            } else if with_depth == 0 {
                                for seg in ast.attr_segments(attrs) {
                                    if let AttrSegment::Ident(sp) = *seg {
                                        let name = sp.slice(src);
                                        if !is_defined_in_scopes(scopes, name) {
                                            report_undef_ident(scopes, sp, name, out);
                                        }
                                    }
                                }
                            }
                            visit_undef_attr_segments(ast, src, attrs, scopes, with_depth, out);
                        }
                    }
                }
            }
        }
        Expr::LazySource(_) => {}
    }
}

/// Static operator & condition type mismatch checks (zero-daemon).
pub(super) fn collect_static_type_findings(ast: &Ast, src: &str) -> Vec<ExtraDiagFinding> {
    let local_types = build_local_type_map(ast, src);
    let mut out = Vec::new();
    let is_num = |t: &str| matches!(t, "Int" | "Float");
    let is_str_or_path = |t: &str| matches!(t, "String" | "Path");
    let is_concrete_non_list = |t: &str| {
        matches!(
            t,
            "Int" | "Float" | "String" | "Path" | "Bool" | "Null" | "AttrSet"
        )
    };
    let is_concrete_non_attrs = |t: &str| {
        matches!(
            t,
            "Int" | "Float" | "String" | "Path" | "Bool" | "Null" | "List"
        )
    };

    for (idx, expr) in ast.exprs.iter().enumerate() {
        let span = ast.spans[idx];
        match *expr {
            Expr::Binary { op, lhs, rhs } => {
                let lt = infer_expr_type_hint(ast, src, lhs, &local_types, 0);
                let rt = infer_expr_type_hint(ast, src, rhs, &local_types, 0);
                match op {
                    BinaryOp::Add => {
                        if let (Some(l), Some(r)) = (lt.as_deref(), rt.as_deref()) {
                            let ok = (is_num(l) && is_num(r))
                                || (is_str_or_path(l) && is_str_or_path(r));
                            if !ok && !l.contains("->") && !r.contains("->") {
                                let hint = if l == "List" && r == "List" {
                                    " — use `++` to concatenate lists"
                                } else if l == "AttrSet" && r == "AttrSet" {
                                    " — use `//` to merge attribute sets"
                                } else if (l == "String" && is_num(r))
                                    || (is_num(l) && r == "String")
                                {
                                    " — use `toString` or string interpolation `\"${...}\"`"
                                } else {
                                    ""
                                };
                                out.push(ExtraDiagFinding {
                                    code: "type-mismatch",
                                    severity: 1,
                                    span,
                                    message: format!("cannot apply `+` to `{l}` and `{r}`{hint}"),
                                    tags: Vec::new(),
                                    quickfix: None,
                                    related: Vec::new(),
                                });
                            }
                        }
                    }
                    BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                        let op_str = match op {
                            BinaryOp::Sub => "-",
                            BinaryOp::Mul => "*",
                            _ => "/",
                        };
                        for (side_ty, side_id) in [(lt.as_deref(), lhs), (rt.as_deref(), rhs)] {
                            if let Some(t) = side_ty
                                && !is_num(t)
                                && !t.contains("->")
                            {
                                out.push(ExtraDiagFinding {
                                    code: "type-mismatch",
                                    severity: 1,
                                    span: ast.span(side_id),
                                    message: format!(
                                        "operator `{op_str}` expects a number (`Int` or `Float`), found `{t}`"
                                    ),
                                    tags: Vec::new(),
                                    quickfix: None,
                                    related: Vec::new(),
                                });
                            }
                        }
                    }
                    BinaryOp::Concat => {
                        for (side_ty, side_id) in [(lt.as_deref(), lhs), (rt.as_deref(), rhs)] {
                            if let Some(t) = side_ty
                                && is_concrete_non_list(t)
                            {
                                let hint = if t == "AttrSet" {
                                    " — did you mean `//`?"
                                } else {
                                    ""
                                };
                                out.push(ExtraDiagFinding {
                                    code: "type-mismatch",
                                    severity: 1,
                                    span: ast.span(side_id),
                                    message: format!(
                                        "operator `++` expects a `List`, found `{t}`{hint}"
                                    ),
                                    tags: Vec::new(),
                                    quickfix: None,
                                    related: Vec::new(),
                                });
                            }
                        }
                    }
                    BinaryOp::Update => {
                        for (side_ty, side_id) in [(lt.as_deref(), lhs), (rt.as_deref(), rhs)] {
                            if let Some(t) = side_ty
                                && is_concrete_non_attrs(t)
                            {
                                let hint = if t == "List" {
                                    " — did you mean `++`?"
                                } else {
                                    ""
                                };
                                out.push(ExtraDiagFinding {
                                    code: "type-mismatch",
                                    severity: 1,
                                    span: ast.span(side_id),
                                    message: format!(
                                        "operator `//` expects an `AttrSet`, found `{t}`{hint}"
                                    ),
                                    tags: Vec::new(),
                                    quickfix: None,
                                    related: Vec::new(),
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
            Expr::If { cond, .. } => {
                if let Some(ct) = infer_expr_type_hint(ast, src, cond, &local_types, 0)
                    && matches!(
                        ct.as_str(),
                        "Int" | "Float" | "String" | "Path" | "List" | "AttrSet" | "Null"
                    )
                {
                    out.push(ExtraDiagFinding {
                        code: "type-mismatch",
                        severity: 1,
                        span: ast.span(cond),
                        message: format!("condition of `if` must be `Bool`, found `{ct}`"),
                        tags: Vec::new(),
                        quickfix: None,
                        related: Vec::new(),
                    });
                }
            }
            _ => {}
        }
    }
    out
}

/// Detect `inputs.<unknown>` when a sibling/ancestor `flake.nix` declares `inputs`.
pub(super) fn collect_missing_flake_input_findings(
    uri: &str,
    ast: &Ast,
    src: &str,
) -> Vec<ExtraDiagFinding> {
    let Some(cur_path) = uri_to_path(uri) else {
        return Vec::new();
    };
    let is_flake_nix = cur_path.file_name().and_then(|n| n.to_str()) == Some("flake.nix");
    let declared: Vec<String> = if is_flake_nix {
        find_flake_input_decls(ast, src)
            .into_iter()
            .map(|d| d.name)
            .collect()
    } else if let Some(flake_path) = find_nearest_flake_nix(&cur_path)
        && let Ok(flake_text) = std::fs::read_to_string(&flake_path)
        && let Ok(flake_ast) = parse(&flake_text)
    {
        find_flake_input_decls(&flake_ast, &flake_text)
            .into_iter()
            .map(|d| d.name)
            .collect()
    } else {
        return Vec::new();
    };
    if declared.is_empty() {
        return Vec::new();
    }
    let declared_set: HashSet<&str> = declared.iter().map(String::as_str).collect();
    let cand_refs: Vec<&str> = declared.iter().map(String::as_str).collect();
    let scopes = analyze_scopes(ast, src);

    let mut out = Vec::new();
    for expr in &ast.exprs {
        if let Expr::Select {
            target,
            path,
            default: None,
        } = *expr
            && let Expr::Ident(tsp) = ast.expr(target)
            && tsp.slice(src) == "inputs"
        {
            // Skip if `inputs` is locally bound by a `let`/`rec` binding (not a module param).
            if let Some(&sym_id) = scopes.ident_resolutions.get(&tsp)
                && matches!(
                    scopes.symbols[sym_id].kind,
                    LocalBindingKind::LetAttr
                        | LocalBindingKind::LetInherit { .. }
                        | LocalBindingKind::RecAttr
                        | LocalBindingKind::RecInherit { .. }
                )
            {
                continue;
            }
            if let Some(&AttrSegment::Ident(isp)) = ast.attr_segments(path).first() {
                let name = isp.slice(src);
                if name != "self" && !declared_set.contains(name) {
                    let fuzzy = find_best_fuzzy_name(name, &cand_refs);
                    let message = match fuzzy {
                        Some(ref m) => format!(
                            "flake input `{name}` is not declared in `flake.nix` — did you mean `{m}`?"
                        ),
                        None => {
                            format!("flake input `{name}` is not declared in `flake.nix`")
                        }
                    };
                    let quickfix = fuzzy.map(|m| (format!("Replace `{name}` with `{m}`"), isp, m));
                    out.push(ExtraDiagFinding {
                        code: "missing-flake-input",
                        severity: 2,
                        span: isp,
                        message,
                        tags: Vec::new(),
                        quickfix,
                        related: Vec::new(),
                    });
                }
            }
        }
    }
    out
}

pub(super) fn is_bool_literal(ast: &Ast, src: &str, id: ExprId) -> Option<bool> {
    if let Expr::Ident(sp) = ast.expr(id) {
        match sp.slice(src) {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        }
    } else {
        None
    }
}

fn needs_negation_parens(ast: &Ast, id: ExprId) -> bool {
    !matches!(
        ast.expr(id),
        Expr::Ident(_) | Expr::Select { default: None, .. }
    )
}

fn format_negated_expr(ast: &Ast, src: &str, id: ExprId) -> String {
    let raw = ast.span(id).slice(src);
    if needs_negation_parens(ast, id) {
        format!("!({raw})")
    } else {
        format!("!{raw}")
    }
}

/// Statix / deadnix-style LSP checks with one-click quick-fixes + `DiagnosticTag::Unnecessary` hints:
/// - `unused-ellipsis-param`: dimmed hint for unused `{ pkgs, lib, ... }:` params
/// - `manual-inherit`: `{ a = a; }` -> `inherit a;`, `{ a = x.a; }` -> `inherit (x) a;`
/// - `bool-comparison`: `x == true` -> `x`, `x == false` -> `!x`
/// - `redundant-if-bool`: `if c then true else false` -> `c`
pub(super) fn collect_style_and_hint_findings(ast: &Ast, src: &str) -> Vec<ExtraDiagFinding> {
    let mut out = Vec::new();
    let scopes = analyze_scopes(ast, src);

    // 1. Unused formal params inside `{ pkgs, lib, ... }:` (Hint + Unnecessary dimming)
    let mut used_syms: HashSet<usize> = HashSet::new();
    for occ in &scopes.occurrences {
        if occ.kind != OccurrenceKind::Decl {
            used_syms.insert(occ.symbol_id);
        }
    }
    for expr in &ast.exprs {
        if let Expr::Lambda {
            param:
                Param::Pattern {
                    bind: None,
                    formals,
                    ellipsis: true,
                },
            ..
        } = *expr
        {
            for fp in ast.formal_params(formals) {
                let name = fp.name.slice(src);
                if name.starts_with('_') {
                    continue;
                }
                if let Some(sym_id) = scopes
                    .occurrences
                    .iter()
                    .find(|o| o.kind == OccurrenceKind::Decl && o.span == fp.name)
                    .map(|o| o.symbol_id)
                    && !used_syms.contains(&sym_id)
                {
                    out.push(ExtraDiagFinding {
                        code: "unused-ellipsis-param",
                        severity: 4, // Hint (dimmed cleanly by Zed/VS Code)
                        span: fp.name,
                        message: format!("unused parameter `{name}`"),
                        tags: vec![1], // DiagnosticTag::Unnecessary
                        quickfix: Some((
                            format!("Prefix unused parameter `{name}` with `_`"),
                            fp.name,
                            format!("_{name}"),
                        )),
                        related: Vec::new(),
                    });
                }
            }
        }
    }

    // 2. `manual-inherit` inside non-`rec` attribute sets
    for expr in &ast.exprs {
        if let Expr::AttrSet {
            is_rec: false,
            is_legacy_let: false,
            bindings,
        } = *expr
        {
            for b in ast.bindings(bindings) {
                if let Binding::Attr {
                    path,
                    value,
                    span: bspan,
                } = *b
                {
                    let segs = ast.attr_segments(path);
                    if segs.len() != 1 {
                        continue;
                    }
                    let AttrSegment::Ident(ksp) = segs[0] else {
                        continue;
                    };
                    let key = ksp.slice(src);
                    if !is_bare_nix_attr_ident(key) {
                        continue;
                    }
                    match ast.expr(value) {
                        Expr::Ident(vsp) if vsp.slice(src) == key => {
                            out.push(ExtraDiagFinding {
                                code: "manual-inherit",
                                severity: 4,
                                span: bspan,
                                message: format!(
                                    "binding `{key} = {key};` can be written as `inherit {key};`"
                                ),
                                tags: Vec::new(),
                                quickfix: Some((
                                    format!("Replace with `inherit {key};`"),
                                    bspan,
                                    format!("inherit {key};"),
                                )),
                                related: Vec::new(),
                            });
                        }
                        Expr::Select {
                            target,
                            path: vpath,
                            default: None,
                        } => {
                            let vsegs = ast.attr_segments(vpath);
                            if vsegs.len() == 1
                                && let AttrSegment::Ident(last_sp) = vsegs[0]
                                && last_sp.slice(src) == key
                                && matches!(
                                    ast.expr(target),
                                    Expr::Ident(_) | Expr::Select { default: None, .. }
                                )
                            {
                                let from_src = ast.span(target).slice(src);
                                out.push(ExtraDiagFinding {
                                    code: "manual-inherit",
                                    severity: 4,
                                    span: bspan,
                                    message: format!(
                                        "binding `{key} = {from_src}.{key};` can be written as `inherit ({from_src}) {key};`"
                                    ),
                                    tags: Vec::new(),
                                    quickfix: Some((
                                        format!("Replace with `inherit ({from_src}) {key};`"),
                                        bspan,
                                        format!("inherit ({from_src}) {key};"),
                                    )),
                                    related: Vec::new(),
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // 3. `bool-comparison` & `redundant-if-bool`
    for (idx, expr) in ast.exprs.iter().enumerate() {
        let span = ast.spans[idx];
        match *expr {
            Expr::Binary {
                op: op @ (BinaryOp::Eq | BinaryOp::Neq),
                lhs,
                rhs,
            } => {
                let pair = match (
                    is_bool_literal(ast, src, lhs),
                    is_bool_literal(ast, src, rhs),
                ) {
                    (Some(b), None) => Some((rhs, b)),
                    (None, Some(b)) => Some((lhs, b)),
                    _ => None,
                };
                if let Some((other, bval)) = pair {
                    let keep_positive =
                        (op == BinaryOp::Eq && bval) || (op == BinaryOp::Neq && !bval);
                    let replacement = if keep_positive {
                        ast.span(other).slice(src).to_owned()
                    } else {
                        format_negated_expr(ast, src, other)
                    };
                    out.push(ExtraDiagFinding {
                        code: "bool-comparison",
                        severity: 2,
                        span,
                        message: format!(
                            "redundant boolean comparison — simplify to `{replacement}`"
                        ),
                        tags: Vec::new(),
                        quickfix: Some((format!("Simplify to `{replacement}`"), span, replacement)),
                        related: Vec::new(),
                    });
                }
            }
            Expr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                match (
                    is_bool_literal(ast, src, then_branch),
                    is_bool_literal(ast, src, else_branch),
                ) {
                    (Some(true), Some(false)) => {
                        let replacement = ast.span(cond).slice(src).to_owned();
                        out.push(ExtraDiagFinding {
                            code: "redundant-if-bool",
                            severity: 2,
                            span,
                            message: format!(
                                "redundant `if ... then true else false` — simplify to `{replacement}`"
                            ),
                            tags: Vec::new(),
                            quickfix: Some((
                                format!("Simplify to `{replacement}`"),
                                span,
                                replacement,
                            )),
                            related: Vec::new(),
                        });
                    }
                    (Some(false), Some(true)) => {
                        let replacement = format_negated_expr(ast, src, cond);
                        out.push(ExtraDiagFinding {
                            code: "redundant-if-bool",
                            severity: 2,
                            span,
                            message: format!(
                                "redundant `if ... then false else true` — simplify to `{replacement}`"
                            ),
                            tags: Vec::new(),
                            quickfix: Some((
                                format!("Simplify to `{replacement}`"),
                                span,
                                replacement,
                            )),
                            related: Vec::new(),
                        });
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    out
}

// --- 2A: Live NixOS / nix-darwin / Home-Manager Option Validation (via `jixd`) ---

struct ModuleOptionAssignment {
    segments: Vec<String>,
    prefer_home: bool,
    key_span: Span,
    val_span: Span,
    val_type: Option<String>,
    val_string_lit: Option<String>,
}

pub(super) fn static_string_literal(ast: &Ast, id: ExprId) -> Option<String> {
    let Expr::String(parts) = ast.expr(id) else {
        return None;
    };
    let mut s = String::new();
    for p in ast.string_parts(parts) {
        match *p {
            StringPart::Literal(sid) => s.push_str(ast.str(sid)),
            StringPart::Interp(_) => return None,
        }
    }
    Some(s)
}

fn collect_module_option_assignments(ast: &Ast, src: &str) -> Vec<ModuleOptionAssignment> {
    let Some((root_bindings, _)) = find_top_level_exported_attrset(ast) else {
        return Vec::new();
    };
    let local_types = build_local_type_map(ast, src);
    let mut out = Vec::new();
    walk_module_bindings(ast, src, root_bindings, &[], &local_types, &mut out, 0);
    out.truncate(40);
    out
}

fn walk_module_bindings(
    ast: &Ast,
    src: &str,
    bindings: jix_syntax::Range,
    prefix: &[String],
    local_types: &HashMap<String, String>,
    out: &mut Vec<ModuleOptionAssignment>,
    depth: usize,
) {
    if depth > 6 || out.len() >= 40 {
        return;
    }
    const META_KEYS: &[&str] = &[
        "imports",
        "options",
        "meta",
        "_file",
        "key",
        "disabledModules",
    ];
    for b in ast.bindings(bindings) {
        let Binding::Attr { path, value, .. } = *b else {
            continue;
        };
        let psegs = ast.attr_segments(path);
        let mut names = Vec::with_capacity(psegs.len());
        let mut all_static = true;
        for &seg in psegs {
            if let Some(n) = attr_segment_static_name(ast, seg, src) {
                names.push((n, seg.span()));
            } else {
                all_static = false;
                break;
            }
        }
        if !all_static || names.is_empty() {
            continue;
        }
        if prefix.is_empty() && META_KEYS.contains(&names[0].0.as_str()) {
            continue;
        }
        let mut full_raw: Vec<String> = prefix.to_vec();
        full_raw.extend(names.iter().map(|(n, _)| n.clone()));
        let key_span = names.last().unwrap().1;

        match ast.expr(value) {
            Expr::AttrSet {
                bindings: inner,
                is_legacy_let: false,
                ..
            } => {
                if !ast.bindings(inner).is_empty() {
                    walk_module_bindings(ast, src, inner, &full_raw, local_types, out, depth + 1);
                }
            }
            _ => {
                let (norm, prefer_home) = normalize_module_option_prefix(full_raw);
                if norm.is_empty() {
                    continue;
                }
                let val_type = infer_expr_type_hint(ast, src, value, local_types, 0);
                let val_string_lit = static_string_literal(ast, value);
                out.push(ModuleOptionAssignment {
                    segments: norm,
                    prefer_home,
                    key_span,
                    val_span: ast.span(value),
                    val_type,
                    val_string_lit,
                });
            }
        }
    }
}

pub(super) fn build_batch_option_validate_expr(
    options_root_expr: &str,
    paths: &[Vec<String>],
) -> String {
    let list_items: Vec<String> = paths
        .iter()
        .map(|segs| {
            let quoted: Vec<String> = segs
                .iter()
                .map(|s| format!("\"{}\"", nix_escape_string(s)))
                .collect();
            format!("[ {} ]", quoted.join(" "))
        })
        .collect();
    format!(
        "let __opts = ({options_root_expr}); __paths = [ {} ]; __check = segs: let __n = builtins.length segs; __walk = cur: i: if !builtins.isAttrs cur then {{ ok = false; parentFreeform = false; siblings = []; }} else if i == __n then {{ ok = true; isOption = ((cur._type or null) == \"option\"); }} else if ((cur._type or null) == \"option\") then {{ ok = true; isOption = true; freeform = true; }} else let __k = builtins.elemAt segs i; in if cur ? ${{__k}} then __walk cur.${{__k}} (i + 1) else {{ ok = false; badIdx = i; badKey = __k; parentFreeform = false; siblings = builtins.filter (n: n != \"_module\" && n != \"_type\") (builtins.attrNames cur); }}; __res = if __opts == null then {{ skip = true; }} else __walk __opts 0; in if (__res.skip or false) then {{ status = \"skip\"; }} else if !(__res.ok or false) then {{ status = \"unknown\"; badKey = __res.badKey or \"\"; siblings = let __all = __res.siblings or []; __len = builtins.length __all; __cap = if __len > 200 then 200 else __len; in builtins.genList (i: builtins.elemAt __all i) __cap; }} else if (__res.freeform or false) then {{ status = \"ok\"; }} else let __target = builtins.foldl' (acc: k: acc.${{k}}) __opts segs; __isOpt = builtins.isAttrs __target && ((__target._type or null) == \"option\"); __tyName = if __isOpt then (builtins.tryEval (__target.type.name or null)).value or null else null; __tyDesc = if __isOpt then (builtins.tryEval (__target.type.description or null)).value or null else null; __vis = if __isOpt then (builtins.tryEval (__target.visible or true)).value or true else true; __descRaw = if __isOpt then (builtins.tryEval (__target.description or null)).value or null else null; __descStr = if builtins.isString __descRaw then __descRaw else if builtins.isAttrs __descRaw && builtins.isString (__descRaw.text or null) then __descRaw.text else \"\"; in {{ status = \"ok\"; isOption = __isOpt; typeName = __tyName; typeDesc = __tyDesc; deprecated = (__vis == false) || (builtins.stringLength __descStr >= 10 && builtins.substring 0 10 __descStr == \"Deprecated\"); }}; in builtins.map __check __paths",
        list_items.join(" ")
    )
}

pub(super) fn parse_enum_values_from_type_desc(type_desc: &str) -> Vec<String> {
    let Some(pos) = type_desc.find("one of ") else {
        return Vec::new();
    };
    let rest = &type_desc[pos + "one of ".len()..];
    let mut out = Vec::new();
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                out.push(rest[start..i].to_owned());
                i += 1;
            }
        } else if bytes[i] == b'\n' || bytes[i] == b')' {
            break;
        } else {
            i += 1;
        }
    }
    out
}

pub(super) fn validate_option_entry_against_assignment(
    segs: &[String],
    key_span: Span,
    val_span: Span,
    val_type: Option<&str>,
    val_string_lit: Option<&str>,
    entry: &Json,
    out: &mut Vec<ExtraDiagFinding>,
) {
    let status = entry.get("status").and_then(Json::as_str).unwrap_or("skip");
    if status == "unknown" {
        let bad_key = entry
            .get("badKey")
            .and_then(Json::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| segs.last().map(String::as_str).unwrap_or(""));
        let siblings: Vec<&str> = entry
            .get("siblings")
            .and_then(Json::as_array)
            .map(|arr| arr.iter().filter_map(Json::as_str).collect())
            .unwrap_or_default();
        let fuzzy = find_best_fuzzy_name(bad_key, &siblings);
        let full_path = segs.join(".");
        let message = match fuzzy {
            Some(ref m) => format!("unknown option `{full_path}` — did you mean `{m}`?"),
            None => format!("unknown option `{full_path}`"),
        };
        let quickfix = if bad_key == segs.last().map(String::as_str).unwrap_or("") {
            fuzzy.map(|m| {
                (
                    format!("Replace `{bad_key}` with `{m}`"),
                    key_span,
                    nix_format_attr_segment(&m),
                )
            })
        } else {
            None
        };
        out.push(ExtraDiagFinding {
            code: "unknown-option",
            severity: 2,
            span: key_span,
            message,
            tags: Vec::new(),
            quickfix,
            related: Vec::new(),
        });
        return;
    }

    if status != "ok"
        || !entry
            .get("isOption")
            .and_then(Json::as_bool)
            .unwrap_or(false)
    {
        return;
    }

    let full_path = segs.join(".");
    if entry
        .get("deprecated")
        .and_then(Json::as_bool)
        .unwrap_or(false)
    {
        out.push(ExtraDiagFinding {
            code: "deprecated-option",
            severity: 2,
            span: key_span,
            message: format!("option `{full_path}` is deprecated"),
            tags: vec![2], // DiagnosticTag::Deprecated (strikethrough)
            quickfix: None,
            related: Vec::new(),
        });
    }

    let ty_name = entry.get("typeName").and_then(Json::as_str).unwrap_or("");
    let ty_desc = entry.get("typeDesc").and_then(Json::as_str).unwrap_or("");
    let Some(vt) = val_type else {
        return;
    };
    let is_nullable = ty_name == "nullOr" || ty_desc.starts_with("null or ");
    if is_nullable && vt == "Null" {
        return;
    }

    // Enum string value check
    let enum_vals = parse_enum_values_from_type_desc(ty_desc);
    if !enum_vals.is_empty()
        && let Some(lit) = val_string_lit
        && !enum_vals.iter().any(|v| v == lit)
    {
        let cands: Vec<&str> = enum_vals.iter().map(String::as_str).collect();
        let fuzzy = find_best_fuzzy_name(lit, &cands);
        let allowed = enum_vals
            .iter()
            .take(8)
            .map(|v| format!("\"{v}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let message = match fuzzy {
            Some(ref m) => format!(
                "invalid value `\"{lit}\"` for `{full_path}` (expected one of {allowed}) — did you mean `\"{m}\"`?"
            ),
            None => {
                format!("invalid value `\"{lit}\"` for `{full_path}` (expected one of {allowed})")
            }
        };
        let quickfix = fuzzy.map(|m| {
            (
                format!("Replace with `\"{m}\"`"),
                val_span,
                format!("\"{}\"", nix_escape_string(&m)),
            )
        });
        out.push(ExtraDiagFinding {
            code: "option-type-mismatch",
            severity: 1,
            span: val_span,
            message,
            tags: Vec::new(),
            quickfix,
            related: Vec::new(),
        });
        return;
    }

    let mismatch = match ty_name {
        "bool" => !matches!(vt, "Bool"),
        "int" | "signedInt" | "unsignedInt" | "port" => !matches!(vt, "Int"),
        "float" => !matches!(vt, "Float" | "Int"),
        "str" | "singleLineStr" | "lines" => !matches!(vt, "String" | "Path"),
        "listOf" | "nonEmptyListOf" => !matches!(vt, "List"),
        "attrsOf" | "lazyAttrsOf" | "submodule" => !matches!(vt, "AttrSet"),
        _ => false,
    };
    if mismatch && !vt.contains("->") {
        let expected = if !ty_desc.is_empty() {
            ty_desc
        } else {
            ty_name
        };
        out.push(ExtraDiagFinding {
            code: "option-type-mismatch",
            severity: 1,
            span: val_span,
            message: format!("option `{full_path}` expects `{expected}`, found `{vt}`"),
            tags: Vec::new(),
            quickfix: None,
            related: Vec::new(),
        });
    }
}

pub(super) fn collect_live_option_diagnostics(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &LspRuntimeSettings,
    text: &str,
    ast: &Ast,
) -> Vec<ExtraDiagFinding> {
    let top_params = extract_top_level_params(text);
    if !is_module_document(&top_params) {
        return Vec::new();
    }
    let file_path = uri_to_path(uri);
    let (file_cfg, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
    let lsp_config = merge_lsp_config(file_cfg, runtime_settings);
    let Some(fref) = discover_flake_ref(
        file_path.as_deref(),
        workspace_roots,
        &lsp_config,
        config_dir.as_deref(),
    ) else {
        return Vec::new();
    };
    let assignments = collect_module_option_assignments(ast, text);
    if assignments.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    for prefer_home in [false, true] {
        let subset: Vec<&ModuleOptionAssignment> = assignments
            .iter()
            .filter(|a| a.prefer_home == prefer_home)
            .collect();
        if subset.is_empty() {
            continue;
        }
        let opts_root =
            build_options_root_expr(&fref, &lsp_config, file_path.as_deref(), prefer_home);
        let paths: Vec<Vec<String>> = subset.iter().map(|a| a.segments.clone()).collect();
        let query = build_batch_option_validate_expr(&opts_root, &paths);
        let Some(Json::Array(results)) =
            try_jixd_eval_json_cached(cache, uri, &query, JIXD_DIAG_TIMEOUT_MS)
        else {
            continue;
        };
        for (assign, entry) in subset.iter().zip(results.iter()) {
            validate_option_entry_against_assignment(
                &assign.segments,
                assign.key_span,
                assign.val_span,
                assign.val_type.as_deref(),
                assign.val_string_lit.as_deref(),
                entry,
                &mut out,
            );
        }
    }
    out
}

// --- 2B: Document Highlight, Signature Help, Folding, Selection Range, Document Links ---

pub(super) fn compute_document_highlights(text: &str, line: usize, col: usize) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let off = line_col_to_offset(text, line, col);
    let scopes = analyze_scopes(&ast, text);
    let Some(occ) = scopes.find_occurrence_at(off) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for o in &scopes.occurrences {
        if o.symbol_id != occ.symbol_id {
            continue;
        }
        let kind = match o.kind {
            OccurrenceKind::Decl => 3, // Write
            OccurrenceKind::IdentRef | OccurrenceKind::InheritSelfRef { .. } => 2, // Read
        };
        out.push(json!({
            "range": span_to_range_json(text, o.span.start as usize, o.span.end as usize),
            "kind": kind
        }));
    }
    out
}

fn split_nix_type_arrow_params(sig: &str) -> Vec<String> {
    let rhs = sig.split_once("::").map(|(_, r)| r.trim()).unwrap_or(sig);
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let bytes = rhs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b'-' if depth == 0 && i + 1 < bytes.len() && bytes[i + 1] == b'>' => {
                parts.push(rhs[start..i].trim().to_owned());
                i += 2;
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    if start < rhs.len() {
        parts.push(rhs[start..].trim().to_owned());
    }
    // Last component is the return type; earlier components are parameters.
    if parts.len() >= 2 {
        parts.pop();
        parts
    } else {
        Vec::new()
    }
}

pub(super) fn compute_signature_help(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &LspRuntimeSettings,
    text: &str,
    line: usize,
    col: usize,
) -> Option<Json> {
    let off = line_col_to_offset(text, line, col);

    // 1. Inside an attrset argument call: `callee { ... }` (local lambda or live `jixd` callee)
    if let Some(call_ctx) = extract_call_attrset_context(text, off) {
        let callee_display = call_ctx.callee_segments.join(".");
        let mut formals: Option<Vec<(String, bool)>> = None;
        if call_ctx.callee_segments.len() == 1 {
            formals = extract_local_lambda_formals(text, &call_ctx.callee_segments[0]);
        }
        if formals.is_none() {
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
            let aliases = extract_local_aliases(text);
            let resolved = resolve_alias_chain(&call_ctx.callee_segments, &aliases);
            if let Some(root_param) = resolved.first()
                && let Some(root_expr) = build_param_root_expr(
                    root_param,
                    &top_params,
                    flake_ref.as_deref(),
                    &lsp_config,
                    file_path.as_deref(),
                )
            {
                let callee_expr = nix_select_path(&root_expr, &resolved[1..]);
                let query = build_function_args_expr(&callee_expr);
                if let Some(Json::Object(map)) = try_jixd_eval_json_cached(cache, uri, &query, 1000)
                {
                    let mut list: Vec<(String, bool)> = map
                        .into_iter()
                        .map(|(k, v)| (k, v.as_bool().unwrap_or(false)))
                        .collect();
                    list.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    if !list.is_empty() {
                        formals = Some(list);
                    }
                }
            }
        }
        if let Some(list) = formals
            && !list.is_empty()
        {
            let param_labels: Vec<String> = list
                .iter()
                .map(|(n, opt)| {
                    if *opt {
                        format!("{n} ? ...")
                    } else {
                        n.clone()
                    }
                })
                .collect();
            let sig_label = format!("{callee_display} {{ {} }}", param_labels.join(", "));
            let params_json: Vec<Json> = param_labels
                .iter()
                .map(|lbl| json!({ "label": lbl }))
                .collect();
            let active = list
                .iter()
                .position(|(n, _)| {
                    if !call_ctx.typed_prefix.is_empty() {
                        n.starts_with(&call_ctx.typed_prefix)
                    } else {
                        !call_ctx.existing_keys.contains(n)
                    }
                })
                .unwrap_or(0);
            return Some(json!({
                "signatures": [{
                    "label": sig_label,
                    "parameters": params_json
                }],
                "activeSignature": 0,
                "activeParameter": active
            }));
        }
    }

    // 2. Curried builtin call: `builtins.replaceStrings [ ... ] [ ... ]|` or `map (x: x) |`
    let prefix = &text[..off.min(text.len())];
    let lex = scan_nix_tokens(prefix);
    if lex.ended_in_string_or_comment || lex.tokens.is_empty() {
        return None;
    }
    let toks = &lex.tokens;
    // Walk back to the start of the current top-level expression at depth 0.
    let mut depth = 0usize;
    let mut expr_start = 0usize;
    for i in (0..toks.len()).rev() {
        match &toks[i].kind {
            LexTokKind::RParen | LexTokKind::RBracket | LexTokKind::RBrace => depth += 1,
            LexTokKind::LParen | LexTokKind::LBracket | LexTokKind::LBrace => {
                if depth == 0 {
                    expr_start = i + 1;
                    break;
                }
                depth -= 1;
            }
            LexTokKind::Assign | LexTokKind::Semi | LexTokKind::Colon | LexTokKind::Comma
                if depth == 0 =>
            {
                expr_start = i + 1;
                break;
            }
            LexTokKind::Ident(kw)
                if depth == 0
                    && matches!(kw.as_str(), "in" | "then" | "else" | "with" | "assert") =>
            {
                expr_start = i + 1;
                break;
            }
            _ => {}
        }
    }
    let slice = &toks[expr_start..];
    if slice.is_empty() {
        return None;
    }

    // Identify leading `builtins.<name>` or top-level builtin `<name>`.
    let (doc, after_callee_idx) = if slice.len() >= 3
        && matches!(&slice[0].kind, LexTokKind::Ident(s) if s == "builtins")
        && matches!(slice[1].kind, LexTokKind::Dot)
        && let LexTokKind::Ident(ref bname) = slice[2].kind
    {
        (lookup_builtin_doc(bname)?, 3usize)
    } else if let LexTokKind::Ident(ref bname) = slice[0].kind {
        let d = lookup_builtin_doc(bname)?;
        if !d.top_level {
            return None;
        }
        (d, 1usize)
    } else {
        return None;
    };

    let param_types = split_nix_type_arrow_params(doc.signature);
    if param_types.is_empty() {
        return None;
    }

    // Count completed top-level argument atoms after the callee.
    let mut arg_count = 0usize;
    let mut d = 0usize;
    let mut idx = after_callee_idx;
    while idx < slice.len() {
        match slice[idx].kind {
            LexTokKind::LParen | LexTokKind::LBracket | LexTokKind::LBrace => {
                if d == 0 {
                    arg_count += 1;
                }
                d += 1;
            }
            LexTokKind::RParen | LexTokKind::RBracket | LexTokKind::RBrace => {
                d = d.saturating_sub(1);
            }
            LexTokKind::Dot if d == 0 => {
                // `a.b` is part of the same argument atom; skip next ident
                idx += 1;
            }
            _ if d == 0 => {
                arg_count += 1;
            }
            _ => {}
        }
        idx += 1;
    }
    let trailing_ws = prefix
        .as_bytes()
        .last()
        .is_some_and(|b| b.is_ascii_whitespace());
    let active_param = if arg_count == 0 {
        0
    } else if trailing_ws {
        arg_count.min(param_types.len().saturating_sub(1))
    } else {
        arg_count
            .saturating_sub(1)
            .min(param_types.len().saturating_sub(1))
    };

    let params_json: Vec<Json> = param_types.iter().map(|p| json!({ "label": p })).collect();
    Some(json!({
        "signatures": [{
            "label": doc.signature,
            "documentation": {
                "kind": "markdown",
                "value": format!("{}\n\n```nix\n{}\n```", doc.description, doc.example)
            },
            "parameters": params_json
        }],
        "activeSignature": 0,
        "activeParameter": active_param
    }))
}

/// Relative filesystem path completions for `./<Tab>` and `../<Tab>`.
pub(super) fn complete_relative_path(uri: &str, text: &str, off: usize) -> Option<Vec<Json>> {
    let doc_dir = uri_to_path(uri).and_then(|p| p.parent().map(PathBuf::from))?;
    let bytes = text.as_bytes();
    let end = off.min(bytes.len());
    let is_path_char =
        |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'+');
    let mut start = end;
    while start > 0 && is_path_char(bytes[start - 1]) {
        start -= 1;
    }
    let raw = &text[start..end];
    if !raw.starts_with("./") && !raw.starts_with("../") {
        return None;
    }
    let slash_pos = raw.rfind('/')?;
    let dir_part = &raw[..=slash_pos];
    let typed_prefix = &raw[slash_pos + 1..];
    let target_dir = doc_dir.join(dir_part);
    let rd = std::fs::read_dir(&target_dir).ok()?;

    let mut entries: Vec<(String, bool)> = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if should_skip_workspace_dir(&name)
            || (!typed_prefix.is_empty() && !name.starts_with(typed_prefix))
        {
            continue;
        }
        let is_dir = entry.file_type().is_ok_and(|ft| ft.is_dir());
        entries.push((name, is_dir));
    }
    entries.sort_by(|a, b| {
        let a_nix = !a.1 && a.0.ends_with(".nix");
        let b_nix = !b.1 && b.0.ends_with(".nix");
        b_nix
            .cmp(&a_nix)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    let items: Vec<Json> = entries
        .into_iter()
        .take(100)
        .map(|(name, is_dir)| {
            let label = if is_dir {
                format!("{name}/")
            } else {
                name.clone()
            };
            let kind = if is_dir { 19 } else { 17 }; // Folder / File
            let detail = if is_dir {
                "directory"
            } else if name.ends_with(".nix") {
                "Nix file"
            } else {
                "file"
            };
            json!({
                "label": label,
                "kind": kind,
                "detail": detail
            })
        })
        .collect();
    if items.is_empty() { None } else { Some(items) }
}

/// Complete boolean / enum / nullable values when cursor is right after `<option> = ` in a module.
pub(super) fn complete_module_option_value(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &LspRuntimeSettings,
    text: &str,
    off: usize,
) -> Option<Vec<Json>> {
    let top_params = extract_top_level_params(text);
    if !is_module_document(&top_params) {
        return None;
    }
    // Locate nearest `=` on the current statement before `off`.
    let prefix = &text[..off.min(text.len())];
    let eq_pos = prefix.rfind('=')?;
    let after_eq = &prefix[eq_pos + 1..];
    if after_eq.contains(';') || after_eq.contains('{') || after_eq.contains('\n') {
        return None;
    }
    let before_eq = prefix[..eq_pos].trim_end();
    if before_eq.is_empty() {
        return None;
    }
    let (opt_segs, prefer_home) =
        extract_module_option_path_for_hover(text, before_eq.len().saturating_sub(1))?;

    let file_path = uri_to_path(uri);
    let (file_cfg, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
    let lsp_config = merge_lsp_config(file_cfg, runtime_settings);
    let fref = discover_flake_ref(
        file_path.as_deref(),
        workspace_roots,
        &lsp_config,
        config_dir.as_deref(),
    )?;
    let opts_root = build_options_root_expr(&fref, &lsp_config, file_path.as_deref(), prefer_home);
    let query = build_option_hover_expr(&opts_root, &opt_segs);
    let val = try_jixd_eval_json_cached(cache, uri, &query, 1500)?;
    format_option_value_completions(&val, after_eq.trim_start())
}

pub(super) fn format_option_value_completions(val: &Json, typed: &str) -> Option<Vec<Json>> {
    if !val.get("isOption").and_then(Json::as_bool).unwrap_or(false) {
        return None;
    }
    let ty = val.get("type").and_then(Json::as_str).unwrap_or("");
    let default_val = val.get("default").and_then(Json::as_str);
    let mut items = Vec::new();
    let is_nullable = ty.starts_with("null or ");

    let enum_vals = parse_enum_values_from_type_desc(ty);
    if !enum_vals.is_empty() {
        for ev in enum_vals {
            let quoted = format!("\"{}\"", nix_escape_string(&ev));
            if !typed.is_empty()
                && !quoted.starts_with(typed)
                && !ev.starts_with(typed.trim_matches('"'))
            {
                continue;
            }
            let detail = if default_val == Some(quoted.as_str()) {
                "enum value (default)"
            } else {
                "enum value"
            };
            items.push(json!({
                "label": quoted,
                "kind": 20, // EnumMember
                "detail": detail
            }));
        }
    } else if ty == "boolean" || ty == "null or boolean" {
        for b in ["true", "false"] {
            if !typed.is_empty() && !b.starts_with(typed) {
                continue;
            }
            let detail = if default_val == Some(b) {
                "boolean (default)"
            } else {
                "boolean"
            };
            items.push(json!({
                "label": b,
                "kind": 12, // Value
                "detail": detail
            }));
        }
    }

    if is_nullable && (typed.is_empty() || "null".starts_with(typed)) {
        items.push(json!({
            "label": "null",
            "kind": 12,
            "detail": "null (unset)"
        }));
    }

    if items.is_empty() { None } else { Some(items) }
}

/// Extract RFC 145 `/** ... */` docblock or contiguous `# ...` line comments directly above `decl_start`.
pub(super) fn extract_doc_comment_or_rfc145_above(text: &str, decl_start: usize) -> Option<String> {
    let clamped = decl_start.min(text.len());
    let prefix = &text[..clamped];
    let decl_line_start = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
    if decl_line_start == 0 {
        return None;
    }
    let before = text[..decl_line_start.saturating_sub(1)].trim_end_matches([' ', '\t', '\r']);
    if let Some(without_close) = before.strip_suffix("*/")
        && let Some(open_idx) = without_close.rfind("/*")
    {
        let raw_inner = &without_close[open_idx + 2..];
        let body = raw_inner.strip_prefix('*').unwrap_or(raw_inner);
        let cleaned_lines: Vec<String> = body
            .lines()
            .map(|l| {
                let t = l.trim_start();
                let stripped = t
                    .strip_prefix('*')
                    .map(|r| r.strip_prefix(' ').unwrap_or(r));
                stripped.unwrap_or(l).trim_end().to_owned()
            })
            .collect();
        let start = cleaned_lines
            .iter()
            .position(|l| !l.trim().is_empty())
            .unwrap_or(cleaned_lines.len());
        let end = cleaned_lines
            .iter()
            .rposition(|l| !l.trim().is_empty())
            .map(|i| i + 1)
            .unwrap_or(start);
        if start < end {
            let slice = &cleaned_lines[start..end];
            let min_indent = slice
                .iter()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.len() - l.trim_start().len())
                .min()
                .unwrap_or(0);
            let formatted = slice
                .iter()
                .map(|l| {
                    if l.len() >= min_indent {
                        &l[min_indent..]
                    } else {
                        l.as_str()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            if !formatted.trim().is_empty() {
                return Some(formatted);
            }
        }
    }

    // Fallback: contiguous `# ...` comment lines
    let raw_before = &text[..decl_line_start.saturating_sub(1)];
    let mut lines: Vec<&str> = Vec::new();
    for raw_line in raw_before.rsplit('\n') {
        let trimmed = raw_line.trim();
        if let Some(rest) = trimmed.strip_prefix('#') {
            lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        } else {
            break;
        }
    }
    if lines.is_empty() {
        return None;
    }
    lines.reverse();
    let doc = lines.join("\n").trim().to_owned();
    if doc.is_empty() { None } else { Some(doc) }
}

/// Read an RFC 145 `/** ... */` or `#` doc comment from a resolved `{ file, line }` position
/// (used to enrich `lib.*` / `pkgs.*` live hover with upstream `nixpkgs/lib` docs!).
pub(super) fn read_doc_comment_at_file_line(file: &str, line_1based: u64) -> Option<String> {
    let path = Path::new(file);
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() > MAX_WORKSPACE_FILE_BYTES {
        return None;
    }
    let content = std::fs::read_to_string(path).ok()?;
    let line_0 = (line_1based.saturating_sub(1)) as usize;
    let off = line_col_to_offset(&content, line_0, 0);
    let doc = extract_doc_comment_or_rfc145_above(&content, off)?;
    // Cap long nixpkgs/lib docblocks cleanly for hover popups
    let lines: Vec<&str> = doc.lines().collect();
    if lines.len() <= 24 {
        Some(doc)
    } else {
        let mut trimmed = lines[..24].join("\n");
        trimmed.push_str("\n…");
        Some(trimmed)
    }
}

/// Clickable `textDocument/documentLink` for `./paths`, `https://...`, and `github:`/`gitlab:`/`sourcehut:` flake URLs.
pub(super) fn compute_document_links(uri: &str, text: &str) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let doc_dir = uri_to_path(uri).and_then(|p| p.parent().map(PathBuf::from));
    let mut links = Vec::new();

    for (idx, expr) in ast.exprs.iter().enumerate() {
        let span = ast.spans[idx];
        match *expr {
            Expr::Path { .. } => {
                if let Some(rel) = static_relative_path_literal(&ast, ExprId(idx as u32))
                    && let Some(ref dir) = doc_dir
                {
                    let mut target = dir.join(&rel);
                    if target.is_dir() {
                        target = target.join("default.nix");
                    }
                    if target.exists() {
                        links.push(json!({
                            "range": span_to_range_json(text, span.start as usize, span.end as usize),
                            "target": path_to_uri(&target),
                            "tooltip": format!("Open {rel}")
                        }));
                    }
                }
            }
            Expr::Uri(_) => {
                let raw = span.slice(text).trim();
                if raw.starts_with("http://") || raw.starts_with("https://") {
                    links.push(json!({
                        "range": span_to_range_json(text, span.start as usize, span.end as usize),
                        "target": raw
                    }));
                }
            }
            Expr::String(_) => {
                if let Some(s) = static_string_literal(&ast, ExprId(idx as u32))
                    && let Some(target_url) = flake_or_http_url_to_link(&s)
                {
                    links.push(json!({
                        "range": span_to_range_json(text, span.start as usize, span.end as usize),
                        "target": target_url,
                        "tooltip": format!("Open {target_url}")
                    }));
                }
            }
            _ => {}
        }
    }
    links
}

fn flake_or_http_url_to_link(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        if !trimmed.contains(char::is_whitespace) {
            return Some(trimmed.to_owned());
        }
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix("github:") {
        let base = rest.split('?').next().unwrap_or(rest);
        let parts: Vec<&str> = base.split('/').collect();
        if parts.len() >= 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            return Some(format!("https://github.com/{}/{}", parts[0], parts[1]));
        }
    }
    if let Some(rest) = trimmed.strip_prefix("gitlab:") {
        let base = rest.split('?').next().unwrap_or(rest);
        let parts: Vec<&str> = base.split('/').collect();
        if parts.len() >= 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            return Some(format!("https://gitlab.com/{}/{}", parts[0], parts[1]));
        }
    }
    if let Some(rest) = trimmed.strip_prefix("sourcehut:") {
        let base = rest.split('?').next().unwrap_or(rest);
        let parts: Vec<&str> = base.split('/').collect();
        if parts.len() >= 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            return Some(format!("https://git.sr.ht/{}/{}", parts[0], parts[1]));
        }
    }
    None
}

/// Multi-line folding ranges for `{ ... }`, `[ ... ]`, `let ... in`, `'' ... ''`, and `/* ... */`.
pub(super) fn compute_folding_ranges(text: &str) -> Vec<Json> {
    let mut ranges: Vec<(usize, usize, &'static str)> = Vec::new();
    if let Ok(ast) = parse(text) {
        for (idx, expr) in ast.exprs.iter().enumerate() {
            let kind = match *expr {
                Expr::AttrSet { .. } | Expr::List(_) | Expr::LetIn { .. } => "region",
                Expr::String(_) if ast.spans[idx].slice(text).starts_with("''") => "region",
                _ => continue,
            };
            let sp = ast.spans[idx];
            let (sl, _) = offset_to_line_col(text, sp.start as usize);
            let (el, _) = offset_to_line_col(text, sp.end as usize);
            if el > sl {
                ranges.push((sl, el, kind));
            }
        }
    }

    // Also detect multi-line `/* ... */` block comments.
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            let end = (i + 2).min(bytes.len());
            let (sl, _) = offset_to_line_col(text, start);
            let (el, _) = offset_to_line_col(text, end);
            if el > sl {
                ranges.push((sl, el, "comment"));
            }
            i = end;
        } else {
            i += 1;
        }
    }

    ranges.sort_by_key(|&(s, e, _)| (s, e));
    ranges.dedup_by_key(|r| (r.0, r.1));
    ranges
        .into_iter()
        .map(|(sl, el, kind)| {
            json!({
                "startLine": sl,
                "endLine": el,
                "kind": kind
            })
        })
        .collect()
}

/// AST-aware `textDocument/selectionRange` chain from innermost expression to full document.
pub(super) fn compute_selection_ranges(text: &str, positions: &[(usize, usize)]) -> Vec<Json> {
    let ast = parse(text).ok();
    positions
        .iter()
        .map(|&(line, col)| {
            let off = line_col_to_offset(text, line, col) as u32;
            let mut spans: Vec<(usize, usize)> = Vec::new();
            if let Some(ref a) = ast {
                for &sp in &a.spans {
                    if sp.start <= off && off <= sp.end && sp.end > sp.start {
                        spans.push((sp.start as usize, sp.end as usize));
                    }
                }
            }
            spans.push((0, text.len()));
            // Sort innermost -> outermost (smallest span first)
            spans.sort_by_key(|&(s, e)| (e.saturating_sub(s), std::cmp::Reverse(s)));
            spans.dedup();

            // Build nested SelectionRange from outermost inward
            let mut cur: Option<Json> = None;
            for (s, e) in spans.into_iter().rev() {
                let mut node = json!({
                    "range": span_to_range_json(text, s, e)
                });
                if let Some(parent) = cur
                    && let Some(map) = node.as_object_mut()
                {
                    map.insert("parent".to_owned(), parent);
                }
                cur = Some(node);
            }
            cur.unwrap_or_else(|| json!({ "range": span_to_range_json(text, 0, text.len()) }))
        })
        .collect()
}

// --- 2B: `flake.nix` Lock-Rev Inlay Hints & `jix.fixHash` Code Action ---

pub(super) fn format_relative_age(last_modified: u64, now_secs: u64) -> String {
    let delta = now_secs.saturating_sub(last_modified);
    if delta < 3600 {
        format!("{}m ago", (delta / 60).max(1))
    } else if delta < 86_400 {
        format!("{}h ago", delta / 3600)
    } else if delta < 86_400 * 60 {
        format!("{}d ago", delta / 86_400)
    } else if delta < 86_400 * 365 {
        format!("{}mo ago", delta / (86_400 * 30))
    } else {
        format!("{}y ago", delta / (86_400 * 365))
    }
}

pub(super) fn compute_flake_lock_inlay_hints(
    uri: &str,
    text: &str,
    req_start: usize,
    req_end: usize,
) -> Vec<Json> {
    let Some(cur_path) = uri_to_path(uri) else {
        return Vec::new();
    };
    if cur_path.file_name().and_then(|n| n.to_str()) != Some("flake.nix") {
        return Vec::new();
    }
    let Some(lock_path) = cur_path.parent().map(|d| d.join("flake.lock")) else {
        return Vec::new();
    };
    let Ok(lock_text) = std::fs::read_to_string(&lock_path) else {
        return Vec::new();
    };
    let Ok(lock_json) = serde_json::from_str::<Json>(&lock_text) else {
        return Vec::new();
    };
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut hints = Vec::new();
    let mut seen_names = HashSet::new();
    for decl in find_flake_input_decls(&ast, text) {
        if !seen_names.insert(decl.name.clone()) {
            continue;
        }
        let Some(node_key) = resolve_lock_node_key(&lock_json, &decl.name) else {
            continue;
        };
        let Some(node) = lock_json.pointer(&format!("/nodes/{node_key}")) else {
            continue;
        };
        let Some(locked) = node.get("locked") else {
            continue;
        };
        let rev_short = locked
            .get("rev")
            .and_then(Json::as_str)
            .map(|r| &r[..r.len().min(7)]);
        let age = locked
            .get("lastModified")
            .and_then(Json::as_u64)
            .map(|ts| format_relative_age(ts, now_secs));
        let label = match (rev_short, age) {
            (Some(r), Some(a)) => format!(" · {r} ({a})"),
            (Some(r), None) => format!(" · {r}"),
            (None, Some(a)) => format!(" · locked ({a})"),
            (None, None) => continue,
        };
        // Place at end of the declaration's line.
        let decl_start = decl.name_span.start as usize;
        let line_end = text[decl_start..]
            .find('\n')
            .map(|rel| decl_start + rel)
            .unwrap_or(text.len());
        if line_end < req_start || line_end > req_end {
            continue;
        }
        let (line, character) = offset_to_line_col(text, line_end);
        hints.push(json!({
            "position": { "line": line, "character": character },
            "label": label,
            "kind": 2,
            "paddingLeft": true,
            "paddingRight": false,
            "data": {
                "kind": "flakeLock",
                "uri": uri,
                "input": decl.name
            }
        }));
    }
    hints
}

pub(super) const FOD_HASH_ATTRS: &[&str] = &[
    "hash",
    "sha256",
    "cargoHash",
    "cargoSha256",
    "vendorHash",
    "vendorSha256",
    "npmDepsHash",
    "pnpmDepsHash",
    "outputHash",
];

pub(super) fn is_placeholder_hash_expr(ast: &Ast, src: &str, value: ExprId) -> bool {
    if let Some(s) = static_string_literal(ast, value) {
        return s.is_empty()
            || s.starts_with("sha256-AAAA")
            || s == "0000000000000000000000000000000000000000000000000000";
    }
    let raw = ast.span(value).slice(src).trim();
    matches!(
        raw,
        "lib.fakeHash"
            | "lib.fakeSha256"
            | "lib.fakeSha512"
            | "pkgs.lib.fakeHash"
            | "pkgs.lib.fakeSha256"
            | "pkgs.lib.fakeSha512"
    )
}

pub(super) fn collect_fix_hash_code_actions(
    uri: &str,
    ast: &Ast,
    text: &str,
    req_start: usize,
    req_end: usize,
) -> Vec<Json> {
    let mut actions = Vec::new();
    for b in &ast.bindings {
        if let Binding::Attr {
            path,
            value,
            span: bspan,
        } = *b
        {
            let s = bspan.start as usize;
            let e = bspan.end as usize;
            if e < req_start || s > req_end {
                continue;
            }
            let segs = ast.attr_segments(path);
            if let Some(&last) = segs.last()
                && let Some(attr) = attr_segment_static_name(ast, last, text)
                && FOD_HASH_ATTRS.contains(&attr.as_str())
                && is_placeholder_hash_expr(ast, text, value)
            {
                let val_span = ast.span(value);
                let diag = make_extra_diag_json(
                    text,
                    &ExtraDiagFinding {
                        code: "placeholder-hash",
                        severity: 2,
                        span: val_span,
                        message: format!(
                            "placeholder hash in `{attr}` — use Code Lens or Quick Fix to compute via `jix fix-hash`"
                        ),
                        tags: Vec::new(),
                        quickfix: None,
                        related: Vec::new(),
                    },
                );
                actions.push(json!({
                    "title": format!("Fix `{attr}` with `jix fix-hash`"),
                    "kind": "quickfix",
                    "isPreferred": true,
                    "diagnostics": [diag],
                    "command": {
                        "title": "Fix hash with jix fix-hash",
                        "command": "jix.fixHash",
                        "arguments": [uri]
                    }
                }));
            }
        }
    }
    actions
}

pub(super) fn execute_fix_hash_command(args: Option<&[Json]>) -> (u8, String) {
    let Some(uri) = args.and_then(|a| a.first()).and_then(Json::as_str) else {
        return (1, "jix.fixHash: missing document URI".to_owned());
    };
    let Some(path) = uri_to_path(uri) else {
        return (1, format!("jix.fixHash: invalid file URI `{uri}`"));
    };
    let target_opt = args.and_then(|a| a.get(1)).and_then(Json::as_str);
    let Ok(exe) = std::env::current_exe() else {
        return (1, "jix.fixHash: could not locate jix binary".to_owned());
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["fix-hash", "--path"]).arg(&path);
    if let Some(target) = target_opt
        && !target.trim().is_empty()
    {
        cmd.arg(target.trim());
    }
    // Prefer nearest flake root as working directory so `jix fix-hash` can evaluate `.#default`
    // even when patching a nested `pkgs/foo/default.nix`.
    let work_dir = find_nearest_flake_nix(&path)
        .and_then(|f| f.parent().map(PathBuf::from))
        .or_else(|| path.parent().map(PathBuf::from));
    if let Some(dir) = work_dir {
        cmd.current_dir(dir);
    }
    match cmd.output() {
        Ok(out) if out.status.success() => (3, format!("jix fix-hash updated {}", path.display())),
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let first_line = stderr
                .lines()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("fix-hash failed");
            (1, format!("jix fix-hash failed: {first_line}"))
        }
        Err(e) => (1, format!("jix fix-hash failed to start: {e}")),
    }
}

// --- Incremental Document Sync (`textDocumentSync.change = 2`) ---

/// Convert a 0-based `(line, utf16_col)` LSP position to a UTF-8 byte offset in `text`.
/// Columns past the end of a line clamp cleanly to the end of that line (before `\r\n` / `\n`).
fn utf16_pos_to_byte_offset(text: &str, target_line: usize, target_col: usize) -> usize {
    let mut offset = 0usize;
    for (line_idx, seg) in text.split_inclusive('\n').enumerate() {
        if line_idx == target_line {
            let content = seg
                .strip_suffix('\n')
                .unwrap_or(seg)
                .strip_suffix('\r')
                .unwrap_or_else(|| seg.strip_suffix('\n').unwrap_or(seg));
            let mut utf16 = 0usize;
            for (idx, ch) in content.char_indices() {
                if utf16 >= target_col {
                    return offset + idx;
                }
                utf16 += ch.len_utf16();
            }
            return offset + content.len();
        }
        offset += seg.len();
    }
    // If `target_line` points to a trailing empty line after a final `\n` or past EOF,
    // `text.len()` is the exact byte offset.
    text.len()
}

/// Apply LSP `contentChanges` sequentially, supporting both ranged incremental edits
/// (`range` + `text`) and full-document replacements (`text` without `range`).
pub(super) fn apply_content_changes(current: &str, changes: &[Json]) -> String {
    let mut buf = current.to_owned();
    for change in changes {
        let Some(new_text) = change.get("text").and_then(Json::as_str) else {
            continue;
        };
        if let Some(range) = change.get("range")
            && let (Some(sl), Some(sc), Some(el), Some(ec)) = (
                range.pointer("/start/line").and_then(Json::as_u64),
                range.pointer("/start/character").and_then(Json::as_u64),
                range.pointer("/end/line").and_then(Json::as_u64),
                range.pointer("/end/character").and_then(Json::as_u64),
            )
        {
            let start = utf16_pos_to_byte_offset(&buf, sl as usize, sc as usize);
            let end = utf16_pos_to_byte_offset(&buf, el as usize, ec as usize).max(start);
            buf.replace_range(start..end, new_text);
        } else {
            buf = new_text.to_owned();
        }
    }
    buf
}

// --- Hierarchical `textDocument/documentSymbol` Outline & Breadcrumbs ---

fn symbol_kind_for_expr(ast: &Ast, src: &str, mut expr_id: ExprId) -> u8 {
    for _ in 0..8 {
        match ast.expr(expr_id) {
            Expr::LetIn { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
                expr_id = body;
            }
            Expr::Lambda { .. } => return 12,            // Function
            Expr::AttrSet { .. } => return 2,            // Module
            Expr::List(_) => return 18,                  // Array
            Expr::String(_) | Expr::Uri(_) => return 15, // String
            Expr::Int(_) | Expr::Float(_) => return 16,  // Number
            Expr::Path { .. } | Expr::SearchPath(_) => return 14, // Constant
            Expr::Ident(sp) => {
                return match sp.slice(src) {
                    "true" | "false" => 17, // Boolean
                    "null" => 21,           // Null
                    _ => 13,                // Variable
                };
            }
            Expr::Binary {
                op: BinaryOp::Update,
                ..
            } => return 2, // Module
            _ => return 13, // Variable
        }
    }
    13
}

fn expr_callee_leaf_name(ast: &Ast, src: &str, expr_id: ExprId) -> Option<String> {
    match ast.expr(expr_id) {
        Expr::Ident(sp) => Some(sp.slice(src).to_owned()),
        Expr::Select { path, .. } => ast
            .attr_segments(path)
            .last()
            .and_then(|&seg| attr_segment_static_name(ast, seg, src)),
        Expr::Apply { func, .. } => expr_callee_leaf_name(ast, src, func),
        _ => None,
    }
}

fn collect_symbols_from_bindings(
    ast: &Ast,
    src: &str,
    bindings: jix_syntax::Range,
    local_types: &HashMap<String, String>,
    depth: usize,
    out: &mut Vec<Json>,
) {
    if depth > 16 {
        return;
    }
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr {
                path,
                value,
                span: bspan,
            } => {
                let segs = ast.attr_segments(path);
                let (Some(&first), Some(&last)) = (segs.first(), segs.last()) else {
                    continue;
                };
                let name = {
                    let mut parts = Vec::with_capacity(segs.len());
                    for &seg in segs {
                        if let Some(s) = attr_segment_static_name(ast, seg, src) {
                            parts.push(s);
                        } else {
                            let raw = seg.span().slice(src).trim();
                            if !raw.is_empty() {
                                parts.push(raw.to_owned());
                            }
                        }
                    }
                    parts.join(".")
                };
                if name.is_empty() {
                    continue;
                }
                let r_start = bspan.start as usize;
                let r_end = (bspan.end as usize).max(r_start);
                let sel_start = (first.span().start as usize).clamp(r_start, r_end);
                let sel_end = (last.span().end as usize).clamp(sel_start, r_end);
                let range = span_to_range_json(src, r_start, r_end);
                let sel_range = span_to_range_json(src, sel_start, sel_end);

                let kind = symbol_kind_for_expr(ast, src, value);
                let detail = infer_expr_type_hint(ast, src, value, local_types, 0);
                let mut children = Vec::new();
                collect_symbols_from_expr(ast, src, value, local_types, depth + 1, &mut children);

                let mut sym = json!({
                    "name": name,
                    "kind": kind,
                    "range": range,
                    "selectionRange": sel_range
                });
                if let Some(map) = sym.as_object_mut() {
                    if let Some(d) = detail {
                        map.insert("detail".to_owned(), Json::String(d));
                    }
                    if !children.is_empty() {
                        map.insert("children".to_owned(), Json::Array(children));
                    }
                }
                out.push(sym);
            }
            Binding::Inherit {
                attrs, span: bspan, ..
            } => {
                let segs = ast.attr_segments(attrs);
                let use_full = segs.len() == 1;
                for &seg in segs {
                    let Some(name) = attr_segment_static_name(ast, seg, src) else {
                        continue;
                    };
                    if name.is_empty() {
                        continue;
                    }
                    let sp = seg.span();
                    let r_start = if use_full {
                        bspan.start as usize
                    } else {
                        sp.start as usize
                    };
                    let r_end = if use_full {
                        (bspan.end as usize).max(r_start)
                    } else {
                        (sp.end as usize).max(r_start)
                    };
                    let sel_start = (sp.start as usize).clamp(r_start, r_end);
                    let sel_end = (sp.end as usize).clamp(sel_start, r_end);
                    out.push(json!({
                        "name": name,
                        "detail": "inherit",
                        "kind": 13,
                        "range": span_to_range_json(src, r_start, r_end),
                        "selectionRange": span_to_range_json(src, sel_start, sel_end)
                    }));
                }
            }
        }
    }
}

fn collect_symbols_from_expr(
    ast: &Ast,
    src: &str,
    expr_id: ExprId,
    local_types: &HashMap<String, String>,
    depth: usize,
    out: &mut Vec<Json>,
) {
    if depth > 16 {
        return;
    }
    match ast.expr(expr_id) {
        Expr::Lambda { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
            collect_symbols_from_expr(ast, src, body, local_types, depth + 1, out);
        }
        Expr::LetIn { bindings, body } => {
            collect_symbols_from_bindings(ast, src, bindings, local_types, depth, out);
            collect_symbols_from_expr(ast, src, body, local_types, depth + 1, out);
        }
        Expr::AttrSet { bindings, .. } => {
            collect_symbols_from_bindings(ast, src, bindings, local_types, depth, out);
        }
        Expr::Binary {
            op: BinaryOp::Update,
            lhs,
            rhs,
        } => {
            collect_symbols_from_expr(ast, src, lhs, local_types, depth + 1, out);
            collect_symbols_from_expr(ast, src, rhs, local_types, depth + 1, out);
        }
        Expr::If {
            then_branch,
            else_branch,
            ..
        } => {
            collect_symbols_from_expr(ast, src, then_branch, local_types, depth + 1, out);
            collect_symbols_from_expr(ast, src, else_branch, local_types, depth + 1, out);
        }
        Expr::Apply { func, arg } => {
            if let Some(callee) = expr_callee_leaf_name(ast, src, func) {
                match callee.as_str() {
                    "mkIf" | "mkDefault" | "mkForce" | "mkAfter" | "mkBefore" | "mkOrder"
                    | "mkOverride" => {
                        collect_symbols_from_expr(ast, src, arg, local_types, depth + 1, out);
                    }
                    "mkMerge" => {
                        if let Expr::List(items) = ast.expr(arg) {
                            for &item in ast.expr_list(items) {
                                collect_symbols_from_expr(
                                    ast,
                                    src,
                                    item,
                                    local_types,
                                    depth + 1,
                                    out,
                                );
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

pub(super) fn collect_hierarchical_document_symbols(text: &str) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let local_types = build_local_type_map(&ast, text);
    let mut out = Vec::new();
    collect_symbols_from_expr(&ast, text, ast.root, &local_types, 0, &mut out);
    out
}

// --- Static Dotted Completions (Local Attrsets & `import ./lib.nix`) ---

/// Close any unclosed delimiters at EOF so mid-edit Nix files parse without shifting
/// byte offsets before `off`.
fn close_unclosed_delimiters_at_eof(src: &str) -> String {
    let lex = scan_nix_tokens(src);
    let mut stack: Vec<char> = Vec::new();
    for tok in &lex.tokens {
        match tok.kind {
            LexTokKind::LBrace => stack.push('}'),
            LexTokKind::LParen => stack.push(')'),
            LexTokKind::LBracket => stack.push(']'),
            LexTokKind::RBrace if stack.last() == Some(&'}') => {
                stack.pop();
            }
            LexTokKind::RParen if stack.last() == Some(&')') => {
                stack.pop();
            }
            LexTokKind::RBracket if stack.last() == Some(&']') => {
                stack.pop();
            }
            _ => {}
        }
    }
    let mut out = src.to_owned();
    while let Some(ch) = stack.pop() {
        if ch == '}' {
            out.push(';');
        }
        out.push(ch);
    }
    out
}

fn repair_nix_for_parse_at(
    src: &str,
    off: usize,
    blank_range: Option<(usize, usize)>,
) -> Option<(Ast, String)> {
    let mut base = src.to_owned();
    if let Some((s, e)) = blank_range {
        let s = s.min(base.len());
        let e = e.min(base.len()).max(s);
        let spaces = " ".repeat(e - s);
        base.replace_range(s..e, &spaces);
    }
    if let Ok(ast) = parse(&base) {
        return Some((ast, base));
    }
    // If cursor is inside an unclosed `[ ... ]` or `{ ... }`, try closing delimiters at EOF.
    let closed = close_unclosed_delimiters_at_eof(&base);
    if let Ok(ast) = parse(&closed) {
        return Some((ast, closed));
    }
    // Last resort: truncate after `off` and close open delimiters.
    let cut = off.min(base.len());
    let truncated = close_unclosed_delimiters_at_eof(&base[..cut]);
    parse(&truncated).ok().map(|ast| (ast, truncated))
}

fn completion_kind_for_expr(ast: &Ast, src: &str, mut expr_id: ExprId) -> u8 {
    for _ in 0..6 {
        match ast.expr(expr_id) {
            Expr::LetIn { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
                expr_id = body;
            }
            Expr::Lambda { .. } => return 3,  // Function
            Expr::AttrSet { .. } => return 9, // Module
            Expr::Int(_) | Expr::Float(_) | Expr::String(_) | Expr::Uri(_) | Expr::Path { .. } => {
                return 12; // Value
            }
            Expr::Ident(sp) if matches!(sp.slice(src), "true" | "false" | "null") => return 12,
            _ => return 10, // Property
        }
    }
    10
}

#[allow(clippy::too_many_arguments)]
fn collect_static_attrset_entries(
    ast: &Ast,
    src: &str,
    bindings: jix_syntax::Range,
    path_prefix: &[String],
    typed_prefix: &str,
    origin_label: &str,
    sort_prefix: Option<&str>,
    seen: &mut HashSet<String>,
    out: &mut Vec<Json>,
) {
    let local_types = build_local_type_map(ast, src);
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, value, .. } => {
                let psegs = ast.attr_segments(path);
                let mut names = Vec::with_capacity(psegs.len());
                for &seg in psegs {
                    let Some(n) = attr_segment_static_name(ast, seg, src) else {
                        break;
                    };
                    names.push((n, seg.span()));
                }
                if names.is_empty() {
                    continue;
                }
                if path_prefix.is_empty() {
                    let (key, key_span) = &names[0];
                    if !typed_prefix.is_empty() && !key.starts_with(typed_prefix) {
                        continue;
                    }
                    if !seen.insert(key.clone()) {
                        continue;
                    }
                    let (kind, ty_str, val_snip) = if names.len() == 1 {
                        let kind = completion_kind_for_expr(ast, src, value);
                        let ty = infer_expr_type_hint(ast, src, value, &local_types, 0);
                        let snip = format_nix_hover_snippet(ast.span(value).slice(src));
                        (kind, ty, snip)
                    } else {
                        (9u8, Some("attrset".to_owned()), None)
                    };
                    let detail = match ty_str.as_deref() {
                        Some(ty) => format!("{ty} ({origin_label})"),
                        None => origin_label.to_owned(),
                    };
                    let mut md = format!("**`{key}`** *({origin_label})*");
                    if let Some(ty) = ty_str {
                        md.push_str(&format!("\n\n**Type:** `{ty}`"));
                    }
                    if let Some(doc) = extract_doc_comment_above(src, key_span.start as usize) {
                        md.push_str(&format!("\n\n{doc}"));
                    }
                    if let Some(snip) = val_snip {
                        md.push_str(&format!("\n\n```nix\n{snip}\n```"));
                    }
                    let mut item = json!({
                        "label": key,
                        "kind": kind,
                        "detail": detail,
                        "documentation": {
                            "kind": "markdown",
                            "value": md
                        }
                    });
                    if let (Some(sp), Some(map)) = (sort_prefix, item.as_object_mut()) {
                        map.insert("sortText".to_owned(), Json::String(format!("{sp}_{key}")));
                    }
                    out.push(item);
                } else if names.len() > path_prefix.len()
                    && names.iter().zip(path_prefix).all(|((n, _), p)| n == p)
                {
                    let (key, key_span) = &names[path_prefix.len()];
                    if !typed_prefix.is_empty() && !key.starts_with(typed_prefix) {
                        continue;
                    }
                    if !seen.insert(key.clone()) {
                        continue;
                    }
                    let is_leaf = names.len() == path_prefix.len() + 1;
                    let (kind, ty_str, val_snip) = if is_leaf {
                        let kind = completion_kind_for_expr(ast, src, value);
                        let ty = infer_expr_type_hint(ast, src, value, &local_types, 0);
                        let snip = format_nix_hover_snippet(ast.span(value).slice(src));
                        (kind, ty, snip)
                    } else {
                        (9u8, Some("attrset".to_owned()), None)
                    };
                    let detail = match ty_str.as_deref() {
                        Some(ty) => format!("{ty} ({origin_label})"),
                        None => origin_label.to_owned(),
                    };
                    let mut md = format!("**`{key}`** *({origin_label})*");
                    if let Some(ty) = ty_str {
                        md.push_str(&format!("\n\n**Type:** `{ty}`"));
                    }
                    if let Some(doc) = extract_doc_comment_above(src, key_span.start as usize) {
                        md.push_str(&format!("\n\n{doc}"));
                    }
                    if let Some(snip) = val_snip {
                        md.push_str(&format!("\n\n```nix\n{snip}\n```"));
                    }
                    let mut item = json!({
                        "label": key,
                        "kind": kind,
                        "detail": detail,
                        "documentation": {
                            "kind": "markdown",
                            "value": md
                        }
                    });
                    if let (Some(sp), Some(map)) = (sort_prefix, item.as_object_mut()) {
                        map.insert("sortText".to_owned(), Json::String(format!("{sp}_{key}")));
                    }
                    out.push(item);
                } else if names.len() <= path_prefix.len()
                    && names.iter().zip(path_prefix).all(|((n, _), p)| n == p)
                {
                    let mut cur = value;
                    for _ in 0..4 {
                        match ast.expr(cur) {
                            Expr::LetIn { body, .. }
                            | Expr::With { body, .. }
                            | Expr::Assert { body, .. } => cur = body,
                            Expr::AttrSet {
                                bindings: inner, ..
                            } => {
                                collect_static_attrset_entries(
                                    ast,
                                    src,
                                    inner,
                                    &path_prefix[names.len()..],
                                    typed_prefix,
                                    origin_label,
                                    sort_prefix,
                                    seen,
                                    out,
                                );
                                break;
                            }
                            _ => break,
                        }
                    }
                }
            }
            Binding::Inherit { attrs, .. } if path_prefix.is_empty() => {
                for &seg in ast.attr_segments(attrs) {
                    let Some(key) = attr_segment_static_name(ast, seg, src) else {
                        continue;
                    };
                    if !typed_prefix.is_empty() && !key.starts_with(typed_prefix) {
                        continue;
                    }
                    if !seen.insert(key.clone()) {
                        continue;
                    }
                    let mut item = json!({
                        "label": key,
                        "kind": 10,
                        "detail": format!("inherited ({origin_label})")
                    });
                    if let (Some(sp), Some(map)) = (sort_prefix, item.as_object_mut()) {
                        map.insert("sortText".to_owned(), Json::String(format!("{sp}_{key}")));
                    }
                    out.push(item);
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_static_attrset_completions_from_expr(
    uri: &str,
    ast: &Ast,
    src: &str,
    scopes: &ScopeAnalysis,
    base_expr: ExprId,
    sub_segs: &[String],
    typed_prefix: &str,
    origin_label: &str,
    sort_prefix: Option<&str>,
    open_docs: &HashMap<String, String>,
) -> Vec<Json> {
    let cur_dir = uri_to_path(uri).and_then(|p| p.parent().map(PathBuf::from));
    let mut cur = base_expr;
    let mut pending: Vec<String> = sub_segs.iter().rev().cloned().collect();
    let mut visited_syms: HashSet<usize> = HashSet::new();

    for _ in 0..16 {
        if let Some(ref dir) = cur_dir
            && let Some(target_path) = resolve_import_target_in_expr(ast, src, cur, dir)
            && let Some((_, target_src)) = load_nix_doc_text(&target_path, open_docs)
            && let Ok(target_ast) = parse(&target_src)
            && let Some((bindings, _)) = find_top_level_exported_attrset(&target_ast)
        {
            let target_segs: Vec<String> = pending.iter().rev().cloned().collect();
            let fname = target_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| origin_label.to_owned());
            let ext_origin = if origin_label.starts_with("via with ") {
                format!("{origin_label} ({fname})")
            } else {
                fname
            };
            let mut seen = HashSet::new();
            let mut out = Vec::new();
            collect_static_attrset_entries(
                &target_ast,
                &target_src,
                bindings,
                &target_segs,
                typed_prefix,
                &ext_origin,
                sort_prefix,
                &mut seen,
                &mut out,
            );
            return out;
        }

        match ast.expr(cur) {
            Expr::AttrSet { bindings, .. } => {
                let target_segs: Vec<String> = pending.iter().rev().cloned().collect();
                let mut seen = HashSet::new();
                let mut out = Vec::new();
                collect_static_attrset_entries(
                    ast,
                    src,
                    bindings,
                    &target_segs,
                    typed_prefix,
                    origin_label,
                    sort_prefix,
                    &mut seen,
                    &mut out,
                );
                return out;
            }
            Expr::Ident(sp) => {
                let Some(&sym_id) = scopes.ident_resolutions.get(&sp) else {
                    return Vec::new();
                };
                if !visited_syms.insert(sym_id) {
                    return Vec::new();
                }
                let sym = &scopes.symbols[sym_id];
                if let Some(rhs) = sym.rhs_expr {
                    cur = rhs;
                } else if sym.kind == LocalBindingKind::LambdaFormal
                    && let Some(def) = find_formal_param_default(ast, sym.decl_span)
                {
                    cur = def;
                } else {
                    return Vec::new();
                }
            }
            Expr::Select {
                target,
                path,
                default: None,
            } => {
                let psegs = ast.attr_segments(path);
                let mut names = Vec::with_capacity(psegs.len());
                for &seg in psegs {
                    let Some(n) = attr_segment_static_name(ast, seg, src) else {
                        return Vec::new();
                    };
                    names.push(n);
                }
                for n in names.into_iter().rev() {
                    pending.push(n);
                }
                cur = target;
            }
            Expr::LetIn { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
                cur = body;
            }
            _ => return Vec::new(),
        }
    }
    Vec::new()
}

/// Complete attributes of local attrsets (`cfg.`, `cfg.server.`) and imported files
/// (`let m = import ./lib.nix; in m.`), working even when the trailing `.` makes the
/// buffer temporarily unparseable.
pub(super) fn complete_static_dotted_attr(
    uri: &str,
    src: &str,
    off: usize,
    dot_ctx: &DottedCompletionContext,
    open_docs: &HashMap<String, String>,
) -> Option<Vec<Json>> {
    let off = off.min(src.len());
    let lex = scan_nix_tokens(&src[..off]);
    let toks = &lex.tokens;
    if toks.is_empty() {
        return None;
    }

    // Locate the trailing `.` token and the root identifier token of `dot_ctx.base_segments`.
    let mut dot_idx = toks.len() - 1;
    if let LexTokKind::Ident(_) = toks[dot_idx].kind
        && toks[dot_idx].end == off
        && dot_idx >= 1
        && matches!(toks[dot_idx - 1].kind, LexTokKind::Dot)
    {
        dot_idx -= 1;
    }
    if !matches!(toks[dot_idx].kind, LexTokKind::Dot) || dot_idx == 0 {
        return None;
    }
    let dot_start = toks[dot_idx].end.saturating_sub(1);

    let mut cur = dot_idx - 1;
    let tok_start = |t: &LexTok| -> usize {
        match &t.kind {
            LexTokKind::Ident(s) => t.end.saturating_sub(s.len()),
            _ => t.end.saturating_sub(1),
        }
    };
    let mut root_start = tok_start(&toks[cur]);
    while cur >= 2
        && matches!(toks[cur].kind, LexTokKind::Ident(_))
        && matches!(toks[cur - 1].kind, LexTokKind::Dot)
    {
        cur -= 2;
        root_start = tok_start(&toks[cur]);
    }

    let (ast, parse_src) = if let Ok(ast) = parse(src) {
        (ast, src.to_owned())
    } else {
        repair_nix_for_parse_at(src, off, Some((dot_start, off)))?
    };

    let scopes = analyze_scopes(&ast, &parse_src);
    let occ = scopes.find_occurrence_at(root_start)?;
    let sym = &scopes.symbols[occ.symbol_id];
    let root_expr = sym.rhs_expr.or_else(|| {
        if sym.kind == LocalBindingKind::LambdaFormal {
            find_formal_param_default(&ast, sym.decl_span)
        } else {
            None
        }
    })?;

    let display = dot_ctx.base_segments.join(".");
    let items = collect_static_attrset_completions_from_expr(
        uri,
        &ast,
        &parse_src,
        &scopes,
        root_expr,
        &dot_ctx.base_segments[1..],
        &dot_ctx.typed_prefix,
        &display,
        None,
        open_docs,
    );
    if items.is_empty() { None } else { Some(items) }
}

// --- `with pkgs;` Hover, Go-to-Definition & Completions ---

pub(super) fn expr_to_dotted_segments(
    ast: &Ast,
    src: &str,
    expr_id: ExprId,
) -> Option<Vec<String>> {
    match ast.expr(expr_id) {
        Expr::Ident(sp) => Some(vec![sp.slice(src).to_owned()]),
        Expr::Select {
            target,
            path,
            default: None,
        } => {
            let mut segs = expr_to_dotted_segments(ast, src, target)?;
            for &seg in ast.attr_segments(path) {
                segs.push(attr_segment_static_name(ast, seg, src)?);
            }
            Some(segs)
        }
        _ => None,
    }
}

/// Return enclosing `with <env>; <body>` scopes containing byte offset `off`, ordered innermost-first.
pub(super) fn enclosing_with_envs_at(
    ast: &Ast,
    src: &str,
    off: usize,
) -> Vec<(ExprId, Option<Vec<String>>)> {
    let off_u32 = off as u32;
    let mut hits: Vec<(u32, ExprId, Option<Vec<String>>)> = Vec::new();
    for expr in &ast.exprs {
        if let Expr::With { env, body } = *expr {
            let bsp = ast.span(body);
            if off_u32 >= bsp.start && off_u32 <= bsp.end {
                let len = bsp.end.saturating_sub(bsp.start);
                hits.push((len, env, expr_to_dotted_segments(ast, src, env)));
            }
        }
    }
    hits.sort_by_key(|(len, _, _)| *len);
    hits.into_iter().map(|(_, env, segs)| (env, segs)).collect()
}

/// Lexical fallback for enclosing `with <env>;` scopes in incomplete/mid-edit Nix buffers.
/// Returns `(enclosing_envs_innermost_first, inside_list)`.
pub(super) fn enclosing_with_envs_lexical(src: &str, off: usize) -> (Vec<Vec<String>>, bool) {
    let off = off.min(src.len());
    let lex = scan_nix_tokens(&src[..off]);
    if lex.ended_in_string_or_comment {
        return (Vec::new(), false);
    }
    let toks = &lex.tokens;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Delim {
        Brace,
        Paren,
        Bracket,
    }

    let mut delim_stack: Vec<(Delim, usize)> = Vec::new();
    // (env_segments, delim_depth_where_with_was_opened)
    let mut with_stack: Vec<(Vec<String>, usize)> = Vec::new();

    let mut i = 0usize;
    while i < toks.len() {
        match &toks[i].kind {
            LexTokKind::LBrace => delim_stack.push((Delim::Brace, with_stack.len())),
            LexTokKind::LParen => delim_stack.push((Delim::Paren, with_stack.len())),
            LexTokKind::LBracket => delim_stack.push((Delim::Bracket, with_stack.len())),
            LexTokKind::RBrace => {
                if let Some((Delim::Brace, saved)) = delim_stack.pop() {
                    with_stack.truncate(saved);
                }
            }
            LexTokKind::RParen => {
                if let Some((Delim::Paren, saved)) = delim_stack.pop() {
                    with_stack.truncate(saved);
                }
            }
            LexTokKind::RBracket => {
                if let Some((Delim::Bracket, saved)) = delim_stack.pop() {
                    with_stack.truncate(saved);
                }
            }
            LexTokKind::Semi => {
                let cur_depth = delim_stack.len();
                while with_stack.last().is_some_and(|(_, d)| *d == cur_depth) {
                    with_stack.pop();
                }
            }
            LexTokKind::Ident(kw) if kw == "in" => {
                let cur_depth = delim_stack.len();
                while with_stack.last().is_some_and(|(_, d)| *d == cur_depth) {
                    with_stack.pop();
                }
            }
            LexTokKind::Ident(kw) if kw == "with" => {
                let cur_depth = delim_stack.len();
                let mut j = i + 1;
                let mut segs: Vec<String> = Vec::new();
                while j < toks.len() {
                    match &toks[j].kind {
                        LexTokKind::Ident(id) if !NIX_KEYWORDS.contains(&id.as_str()) => {
                            segs.push(id.clone());
                            j += 1;
                            if matches!(toks.get(j).map(|t| &t.kind), Some(LexTokKind::Dot)) {
                                j += 1;
                            } else {
                                break;
                            }
                        }
                        _ => break,
                    }
                }
                if !segs.is_empty()
                    && matches!(toks.get(j).map(|t| &t.kind), Some(LexTokKind::Semi))
                {
                    with_stack.push((segs, cur_depth));
                    i = j + 1;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let in_list = delim_stack
        .last()
        .is_some_and(|(d, _)| *d == Delim::Bracket);
    let mut envs: Vec<Vec<String>> = with_stack.into_iter().rev().map(|(s, _)| s).collect();
    envs.dedup();
    (envs, in_list)
}

fn is_cursor_on_binding_key(ast: &Ast, off: usize) -> bool {
    let off_u32 = off as u32;
    for b in &ast.bindings {
        match *b {
            Binding::Attr { path, .. } => {
                for &seg in ast.attr_segments(path) {
                    let sp = seg.span();
                    if off_u32 >= sp.start && off_u32 <= sp.end {
                        return true;
                    }
                }
            }
            Binding::Inherit { attrs, .. } => {
                for &seg in ast.attr_segments(attrs) {
                    let sp = seg.span();
                    if off_u32 >= sp.start && off_u32 <= sp.end {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_with_hover(
    cache: &mut JixdEvalCache,
    uri: &str,
    ast: &Ast,
    text: &str,
    off: usize,
    word: &str,
    scopes: &ScopeAnalysis,
    open_docs: &HashMap<String, String>,
    top_params: &[String],
    aliases: &HashMap<String, Vec<String>>,
    flake_ref: Option<&str>,
    lsp_config: &LspConfig,
    file_path: Option<&Path>,
) -> Option<Json> {
    if is_cursor_on_binding_key(ast, off) {
        return None;
    }
    let with_envs = enclosing_with_envs_at(ast, text, off);
    if with_envs.is_empty() {
        return None;
    }

    for (env_expr, env_segs_opt) in with_envs {
        let env_label = env_segs_opt
            .as_ref()
            .map(|s| s.join("."))
            .unwrap_or_else(|| ast.span(env_expr).slice(text).trim().to_owned());

        // 1. `with builtins;`
        if env_segs_opt.as_deref() == Some(&["builtins".to_owned()][..])
            && let Some(doc) = lookup_builtin_doc(word)
        {
            let md = format!(
                "{}\n\n*(via `with builtins;`)*",
                format_builtin_markdown(doc, true)
            );
            return Some(json!({
                "contents": { "kind": "markdown", "value": md }
            }));
        }

        // 2. Static local attrset or `import ./lib.nix` inside `with`
        if let Some(target) = resolve_expr_to_attr_target(
            uri,
            ast,
            text,
            scopes,
            env_expr,
            &[word.to_owned()],
            word.to_owned(),
            open_docs,
        ) {
            let mut md = format_static_attr_target_hover(&target);
            md.push_str(&format!("\n\n*(via `with {env_label};`)*"));
            return Some(json!({
                "contents": { "kind": "markdown", "value": md }
            }));
        }

        // 3. Live `jixd` evaluation for `with pkgs;`, `with lib;`, `with pkgs.python3Packages;`, etc.
        if let Some(env_segs) = env_segs_opt {
            let resolved_env = resolve_alias_chain(&env_segs, aliases);
            if let Some(root_param) = resolved_env.first()
                && let Some(root_expr) =
                    build_param_root_expr(root_param, top_params, flake_ref, lsp_config, file_path)
            {
                let mut attr_segs: Vec<String> = resolved_env[1..].to_vec();
                attr_segs.push(word.to_owned());
                let target_expr = nix_select_path(&root_expr, &attr_segs);
                if let Some(preview) = try_jixd_eval_preview_cached(cache, uri, &target_expr, 1000)
                {
                    let mut md = format!(
                        "**`{word}`** *(via `with {env_label};`)*\n\n**Live (`jixd`):** {preview}"
                    );
                    let pos_query = build_attr_pos_expr(&root_expr, &resolved_env[1..], word);
                    if let Some(pos_json) = try_jixd_eval_json_cached(cache, uri, &pos_query, 600)
                        && let Some(file) = pos_json.get("file").and_then(Json::as_str)
                    {
                        let line_1 = pos_json.get("line").and_then(Json::as_u64).unwrap_or(1);
                        if let Some(doc) = read_doc_comment_at_file_line(file, line_1) {
                            md.push_str(&format!("\n\n---\n\n{doc}"));
                        }
                    }
                    return Some(json!({
                        "contents": { "kind": "markdown", "value": md }
                    }));
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_with_definition(
    cache: &mut JixdEvalCache,
    uri: &str,
    ast: &Ast,
    text: &str,
    off: usize,
    word: &str,
    scopes: &ScopeAnalysis,
    open_docs: &HashMap<String, String>,
    top_params: &[String],
    aliases: &HashMap<String, Vec<String>>,
    flake_ref: Option<&str>,
    lsp_config: &LspConfig,
    file_path: Option<&Path>,
) -> Option<Json> {
    if is_cursor_on_binding_key(ast, off) {
        return None;
    }
    let with_envs = enclosing_with_envs_at(ast, text, off);
    if with_envs.is_empty() {
        return None;
    }

    for (env_expr, env_segs_opt) in with_envs {
        // 1. Static local attrset or cross-file `import ./lib.nix`
        if let Some(target) = resolve_expr_to_attr_target(
            uri,
            ast,
            text,
            scopes,
            env_expr,
            &[word.to_owned()],
            word.to_owned(),
            open_docs,
        ) {
            return Some(json!({
                "uri": target.uri,
                "range": span_to_range_json(
                    &target.src,
                    target.key_span.start as usize,
                    target.key_span.end as usize
                )
            }));
        }

        // 2. Live `jixd` (`unsafeGetAttrPos` / `meta.position`)
        if let Some(env_segs) = env_segs_opt {
            let resolved_env = resolve_alias_chain(&env_segs, aliases);
            if let Some(root_param) = resolved_env.first()
                && let Some(root_expr) =
                    build_param_root_expr(root_param, top_params, flake_ref, lsp_config, file_path)
            {
                let query = build_attr_pos_expr(&root_expr, &resolved_env[1..], word);
                if let Some(pos_json) = try_jixd_eval_json_cached(cache, uri, &query, 1500)
                    && let Some(loc) = parse_jixd_position_json(&pos_json)
                {
                    return Some(loc);
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_with_completions(
    cache: &mut JixdEvalCache,
    uri: &str,
    src: &str,
    off: usize,
    open_docs: &HashMap<String, String>,
    top_params: &[String],
    aliases: &HashMap<String, Vec<String>>,
    flake_ref: Option<&str>,
    lsp_config: &LspConfig,
    file_path: Option<&Path>,
) -> Vec<Json> {
    let off = off.min(src.len());
    let lex = scan_nix_tokens(&src[..off]);
    if lex.ended_in_string_or_comment {
        return Vec::new();
    }
    // Extract partial identifier typed right at the cursor (if any).
    let typed_prefix = if let Some(last) = lex.tokens.last()
        && last.end == off
        && let LexTokKind::Ident(ref s) = last.kind
        && !NIX_KEYWORDS.contains(&s.as_str())
    {
        s.clone()
    } else {
        String::new()
    };

    let (lex_envs, in_list) = enclosing_with_envs_lexical(src, off);
    let parsed = repair_nix_for_parse_at(src, off, None);

    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // 1. Static local/imported `with` completions (using AST when parseable/repairable)
    let mut ast_env_chains: Vec<Vec<String>> = Vec::new();
    if let Some((ref ast, ref parse_src)) = parsed {
        let scopes = analyze_scopes(ast, parse_src);
        for (env_expr, env_segs_opt) in enclosing_with_envs_at(ast, parse_src, off) {
            let env_label = env_segs_opt
                .as_ref()
                .map(|s| s.join("."))
                .unwrap_or_else(|| ast.span(env_expr).slice(parse_src).trim().to_owned());
            if let Some(ref segs) = env_segs_opt {
                ast_env_chains.push(segs.clone());
            }
            let origin = format!("via with {env_label}");
            let static_items = collect_static_attrset_completions_from_expr(
                uri,
                ast,
                parse_src,
                &scopes,
                env_expr,
                &[],
                &typed_prefix,
                &origin,
                Some("0"),
                open_docs,
            );
            for item in static_items {
                if let Some(lbl) = item.get("label").and_then(Json::as_str)
                    && seen.insert(lbl.to_owned())
                {
                    out.push(item);
                }
            }
        }
    }

    // Merge AST env chains + lexical fallback env chains (preserving innermost-first order).
    let mut env_chains = ast_env_chains;
    for chain in lex_envs {
        if !env_chains.contains(&chain) {
            env_chains.push(chain);
        }
    }

    // 2. `with builtins;` and live `jixd` completions for `with pkgs;`, `with lib;`, etc.
    for env_segs in env_chains {
        let env_label = env_segs.join(".");
        if env_segs.len() == 1 && env_segs[0] == "builtins" {
            for doc in BUILTIN_DOCS {
                if doc.name == "builtins" {
                    continue;
                }
                if !typed_prefix.is_empty() && !doc.name.starts_with(&typed_prefix) {
                    continue;
                }
                if seen.insert(doc.name.to_owned()) {
                    let mut item = builtin_completion_item(doc, true);
                    if let Some(map) = item.as_object_mut() {
                        map.insert(
                            "detail".to_owned(),
                            Json::String(format!("{} (via with builtins)", doc.signature)),
                        );
                        map.insert(
                            "sortText".to_owned(),
                            Json::String(format!("0_{}", doc.name)),
                        );
                    }
                    out.push(item);
                }
            }
            continue;
        }

        // Only hit `jixd` for live `with` completions when the user has typed a prefix or is inside `[ ... ]`.
        if typed_prefix.is_empty() && !in_list {
            continue;
        }
        let resolved_env = resolve_alias_chain(&env_segs, aliases);
        if let Some(root_param) = resolved_env.first()
            && let Some(root_expr) =
                build_param_root_expr(root_param, top_params, flake_ref, lsp_config, file_path)
        {
            let target_expr = nix_select_path(&root_expr, &resolved_env[1..]);
            let query = build_attr_completions_expr(&target_expr, &typed_prefix);
            if let Some(val) = try_jixd_eval_json_cached(cache, uri, &query, 1500) {
                let origin = format!("via with {env_label}");
                for mut item in format_attr_completion_items(&val, &origin) {
                    if let Some(lbl) = item.get("label").and_then(Json::as_str).map(str::to_owned)
                        && seen.insert(lbl.clone())
                    {
                        if let Some(map) = item.as_object_mut() {
                            map.insert("sortText".to_owned(), Json::String(format!("0_{lbl}")));
                        }
                        out.push(item);
                    }
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_error_undefined_variables_and_fuzzy_quickfixes() {
        let src = "{ pkgs }: pkga + builtins.toString misssing";
        let diags = collect_diagnostics(src);
        let undefs: Vec<&Json> = diags
            .iter()
            .filter(|d| d.get("code").and_then(Json::as_str) == Some("undefined-variable"))
            .collect();
        assert_eq!(undefs.len(), 2, "expected BOTH undefined vars: {diags:#?}");
        assert!(
            undefs[0]
                .get("message")
                .and_then(Json::as_str)
                .unwrap()
                .contains("did you mean `pkgs`"),
            "got: {undefs:#?}"
        );

        let actions = compute_code_actions("file:///tmp/u.nix", src, 0, src.len());
        assert!(
            actions.iter().any(|a| {
                a.get("title")
                    .and_then(Json::as_str)
                    .is_some_and(|t| t.contains("Replace `pkga` with `pkgs`"))
            }),
            "expected fuzzy quickfix for pkga: {actions:#?}"
        );

        // Inside `with pkgs;`, free identifiers must NOT be flagged as undefined.
        let with_diags = collect_diagnostics("{ pkgs }: with pkgs; [ hello jq ]");
        assert!(
            !with_diags
                .iter()
                .any(|d| d.get("code").and_then(Json::as_str) == Some("undefined-variable")),
            "with-bound vars must not be flagged: {with_diags:#?}"
        );
    }

    #[test]
    fn static_type_mismatch_and_missing_flake_input_checks() {
        let bad = r#"let
  a = "hi" + 1;
  b = [ 1 ] // { x = 1; };
  c = { x = 1; } ++ [ 2 ];
  d = if "nope" then 1 else 2;
  ok1 = 1 + 2.5;
  ok2 = ./foo + "/bar";
in [ a b c d ok1 ok2 ]
"#;
        let diags = collect_diagnostics(bad);
        let ty_diags: Vec<&Json> = diags
            .iter()
            .filter(|d| d.get("code").and_then(Json::as_str) == Some("type-mismatch"))
            .collect();
        assert_eq!(ty_diags.len(), 4, "got type diags: {ty_diags:#?}");

        // Missing flake input check against a real temp `flake.nix`
        let dir = std::env::temp_dir().join(format!("jix-lsp-minput-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("flake.nix"),
            "{ inputs = { nixpkgs.url = \"github:NixOS/nixpkgs\"; }; outputs = { self, nixpkgs }: {}; }\n",
        )
        .unwrap();
        let mod_path = dir.join("mod.nix");
        let mod_src = "{ inputs, ... }: inputs.nixpgks\n";
        std::fs::write(&mod_path, mod_src).unwrap();
        let mod_uri = path_to_uri(&mod_path);

        let mut cache = JixdEvalCache::with_default_ttl();
        let m_diags =
            collect_diagnostics_for_doc(&mut cache, &mod_uri, std::slice::from_ref(&dir), mod_src);
        assert!(
            m_diags.iter().any(|d| {
                d.get("code").and_then(Json::as_str) == Some("missing-flake-input")
                    && d.get("message")
                        .and_then(Json::as_str)
                        .is_some_and(|m| m.contains("did you mean `nixpkgs`"))
            }),
            "got: {m_diags:#?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn statix_deadnix_hints_unnecessary_tags_and_quickfixes() {
        let src = r#"{ pkgs, unusedParam, ... }:
let
  dead = 1;
  a = pkgs.hello;
  flag = true;
in
{
  a = a;
  git = pkgs.git;
  b1 = flag == true;
  b2 = if flag then false else true;
}
"#;
        let diags = collect_diagnostics(src);
        // `unused-let-binding` carries DiagnosticTag::Unnecessary ([1])
        assert!(diags.iter().any(|d| {
            d.get("code").and_then(Json::as_str) == Some("unused-let-binding")
                && d.get("tags") == Some(&json!([1]))
        }));
        // `unused-ellipsis-param` is Hint (4) + Unnecessary ([1])
        assert!(diags.iter().any(|d| {
            d.get("code").and_then(Json::as_str) == Some("unused-ellipsis-param")
                && d.get("severity").and_then(Json::as_u64) == Some(4)
                && d.get("tags") == Some(&json!([1]))
        }));
        assert!(
            diags
                .iter()
                .filter(|d| d.get("code").and_then(Json::as_str) == Some("manual-inherit"))
                .count()
                == 2
        );
        assert!(
            diags
                .iter()
                .any(|d| d.get("code").and_then(Json::as_str) == Some("bool-comparison"))
        );
        assert!(
            diags
                .iter()
                .any(|d| d.get("code").and_then(Json::as_str) == Some("redundant-if-bool"))
        );

        let actions = compute_code_actions("file:///tmp/style.nix", src, 0, src.len());
        let titles: Vec<&str> = actions
            .iter()
            .filter_map(|a| a.get("title").and_then(Json::as_str))
            .collect();
        assert!(
            titles.contains(&"Replace with `inherit a;`"),
            "titles: {titles:?}"
        );
        assert!(
            titles.contains(&"Replace with `inherit (pkgs) git;`"),
            "titles: {titles:?}"
        );
        assert!(titles.contains(&"Simplify to `flag`"), "titles: {titles:?}");
        assert!(
            titles.contains(&"Simplify to `!flag`"),
            "titles: {titles:?}"
        );
    }

    #[test]
    fn nixos_option_batch_validation_and_value_completions_in_real_vm() {
        let mock_opts = r#"{
  services = {
    nginx = {
      enable = {
        _type = "option";
        type = { name = "bool"; description = "boolean"; };
        default = false;
      };
      logLevel = {
        _type = "option";
        type = { name = "enum"; description = "one of \"debug\", \"info\", \"warn\""; };
        default = "info";
      };
      legacyMode = {
        _type = "option";
        type = { name = "bool"; description = "boolean"; };
        visible = false;
        description = "Deprecated option";
      };
      virtualHosts = {
        _type = "option";
        type = { name = "attrsOf"; description = "attribute set of submodule"; };
      };
    };
  };
}"#;
        let paths = vec![
            vec!["services".into(), "nginx".into(), "enable".into()],
            vec!["services".into(), "ngnix".into(), "enable".into()],
            vec!["services".into(), "nginx".into(), "logLevel".into()],
            vec!["services".into(), "nginx".into(), "legacyMode".into()],
            vec![
                "services".into(),
                "nginx".into(),
                "virtualHosts".into(),
                "example.com".into(),
                "forceSSL".into(),
            ],
        ];
        let expr = build_batch_option_validate_expr(mock_opts, &paths);
        let mut vm = jix_vm::Vm::new();
        let val = vm.eval_str(&expr).unwrap();
        let results: Vec<Json> = serde_json::from_str(&vm.format_json(val).unwrap()).unwrap();
        assert_eq!(results.len(), 5);

        let mut findings = Vec::new();
        // 1. Bool option given String -> option-type-mismatch
        validate_option_entry_against_assignment(
            &paths[0],
            Span::new(0, 6),
            Span::new(9, 15),
            Some("String"),
            Some("true"),
            &results[0],
            &mut findings,
        );
        // 2. Typo `services.ngnix` -> unknown-option with fuzzy suggestion `nginx`
        validate_option_entry_against_assignment(
            &paths[1],
            Span::new(0, 5),
            Span::new(8, 12),
            Some("Bool"),
            None,
            &results[1],
            &mut findings,
        );
        // 3. Enum option given typo `"inof"` -> option-type-mismatch + fuzzy quickfix `"info"`
        validate_option_entry_against_assignment(
            &paths[2],
            Span::new(0, 8),
            Span::new(11, 17),
            Some("String"),
            Some("inof"),
            &results[2],
            &mut findings,
        );
        // 4. Deprecated option -> deprecated-option with tags [2]
        validate_option_entry_against_assignment(
            &paths[3],
            Span::new(0, 10),
            Span::new(13, 17),
            Some("Bool"),
            None,
            &results[3],
            &mut findings,
        );
        // 5. Freeform/submodule child under `virtualHosts` -> NO false unknown-option!
        validate_option_entry_against_assignment(
            &paths[4],
            Span::new(0, 8),
            Span::new(11, 15),
            Some("Bool"),
            None,
            &results[4],
            &mut findings,
        );

        assert_eq!(findings.len(), 4, "findings: {findings:#?}");
        assert_eq!(findings[0].code, "option-type-mismatch");
        assert_eq!(findings[1].code, "unknown-option");
        assert!(findings[1].message.contains("did you mean `nginx`"));
        assert_eq!(findings[2].code, "option-type-mismatch");
        assert!(findings[2].message.contains("did you mean `\"info\"`"));
        assert_eq!(findings[3].code, "deprecated-option");
        assert_eq!(findings[3].tags, vec![2]);

        // Option value completions for bool and enum
        let bool_items = format_option_value_completions(
            &json!({ "isOption": true, "type": "null or boolean", "default": "false" }),
            "",
        )
        .unwrap();
        let bool_labels: Vec<&str> = bool_items
            .iter()
            .filter_map(|i| i.get("label").and_then(Json::as_str))
            .collect();
        assert_eq!(bool_labels, vec!["true", "false", "null"]);

        let enum_items = format_option_value_completions(
            &json!({ "isOption": true, "type": "one of \"debug\", \"info\", \"warn\"", "default": "\"info\"" }),
            "",
        )
        .unwrap();
        let enum_labels: Vec<&str> = enum_items
            .iter()
            .filter_map(|i| i.get("label").and_then(Json::as_str))
            .collect();
        assert_eq!(enum_labels, vec!["\"debug\"", "\"info\"", "\"warn\""]);
    }

    #[test]
    fn rfc145_docblocks_highlights_signature_help_links_folding_selection_and_flake_hints() {
        // 1. RFC 145 `/** ... */` docblock extraction
        let rfc_src = r#"{
  /**
   * Map a function over an attribute set.
   *
   * # Type
   * `mapAttrs :: (String -> a -> b) -> AttrSet -> AttrSet`
   */
  myMap = f: s: builtins.mapAttrs f s;
}
"#;
        let my_map_off = rfc_src.find("myMap =").unwrap();
        let doc = extract_doc_comment_or_rfc145_above(rfc_src, my_map_off).unwrap();
        assert!(
            doc.contains("Map a function over an attribute set."),
            "got:\n{doc}"
        );
        assert!(doc.contains("# Type"), "got:\n{doc}");
        assert!(!doc.contains("/**"), "got:\n{doc}");

        // 2. Document highlights (Write on decl, Read on uses, ignores shadowed inner `x`)
        let hl_src = "let x = 1; f = x: x + 1; in x + (f x)";
        let hls = compute_document_highlights(hl_src, 0, 4);
        assert_eq!(hls.len(), 3, "got: {hls:#?}");
        assert_eq!(hls[0].get("kind").and_then(Json::as_u64), Some(3));
        assert_eq!(hls[1].get("kind").and_then(Json::as_u64), Some(2));
        assert_eq!(hls[2].get("kind").and_then(Json::as_u64), Some(2));

        // 3. Signature help for curried builtin & local pattern lambda
        let mut cache = JixdEvalCache::with_default_ttl();
        let settings = LspRuntimeSettings::default();
        let sig_src = "builtins.replaceStrings [ \"a\" ] ";
        let sig = compute_signature_help(
            &mut cache,
            "file:///tmp/s.nix",
            &[],
            &settings,
            sig_src,
            0,
            sig_src.len(),
        )
        .unwrap();
        assert_eq!(sig.get("activeParameter").and_then(Json::as_u64), Some(1));

        let lam_sig_src = "let f = { name, port ? 80 }: name; in f { name = \"x\"; ";
        let lam_sig = compute_signature_help(
            &mut cache,
            "file:///tmp/s.nix",
            &[],
            &settings,
            lam_sig_src,
            0,
            lam_sig_src.len(),
        )
        .unwrap();
        assert_eq!(
            lam_sig.get("activeParameter").and_then(Json::as_u64),
            Some(1)
        );

        // 4. Relative path completions, document links, folding, selection ranges, flake lock hints & fix-hash action
        let dir = std::env::temp_dir().join(format!("jix-lsp-2b-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("modules")).unwrap();
        std::fs::write(dir.join("helper.nix"), "{ }\n").unwrap();
        let flake_path = dir.join("flake.nix");
        let flake_src = r#"{
  /* multi-line
     comment */
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };
  outputs = { self, nixpkgs }: {
    a = import ./helper.nix;
    drv = {
      hash = lib.fakeHash;
    };
    script = ''
      echo hi
    '';
  };
}
"#;
        let lock_src = r#"{
  "nodes": {
    "nixpkgs": {
      "locked": {
        "lastModified": 1700000000,
        "rev": "abcdef1234567890"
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
        let flake_uri = path_to_uri(&flake_path);

        // Relative path completion
        let path_src = "import ./";
        let p_items = complete_relative_path(&flake_uri, path_src, path_src.len()).unwrap();
        let p_labels: Vec<&str> = p_items
            .iter()
            .filter_map(|i| i.get("label").and_then(Json::as_str))
            .collect();
        assert!(p_labels.contains(&"helper.nix"), "got: {p_labels:?}");
        assert!(p_labels.contains(&"modules/"), "got: {p_labels:?}");

        // Document links (github: + ./helper.nix)
        let links = compute_document_links(&flake_uri, flake_src);
        let targets: Vec<&str> = links
            .iter()
            .filter_map(|l| l.get("target").and_then(Json::as_str))
            .collect();
        assert!(
            targets.contains(&"https://github.com/NixOS/nixpkgs"),
            "got: {targets:?}"
        );
        assert!(
            targets.iter().any(|t| t.ends_with("/helper.nix")),
            "got: {targets:?}"
        );

        // Folding ranges (attrsets, indented string, block comment)
        let folds = compute_folding_ranges(flake_src);
        assert!(
            folds
                .iter()
                .any(|f| f.get("kind").and_then(Json::as_str) == Some("comment"))
        );
        assert!(
            folds
                .iter()
                .any(|f| f.get("kind").and_then(Json::as_str) == Some("region"))
        );

        // Selection ranges (nested parent chain)
        let sels = compute_selection_ranges(flake_src, &[(4, 10)]);
        assert_eq!(sels.len(), 1);
        assert!(
            sels[0].get("parent").is_some(),
            "expected nested parent range: {sels:#?}"
        );

        // Flake lock inlay hints
        let lock_hints = compute_flake_lock_inlay_hints(&flake_uri, flake_src, 0, flake_src.len());
        assert_eq!(lock_hints.len(), 1, "got: {lock_hints:#?}");
        assert!(
            lock_hints[0]
                .get("label")
                .and_then(Json::as_str)
                .unwrap()
                .contains("abcdef1"),
            "got: {lock_hints:#?}"
        );

        // `jix.fixHash` code action on `hash = lib.fakeHash;`
        let hash_off = flake_src.find("hash = lib.fakeHash;").unwrap();
        let ast = parse(flake_src).unwrap();
        let fix_actions =
            collect_fix_hash_code_actions(&flake_uri, &ast, flake_src, hash_off, hash_off + 20);
        assert_eq!(fix_actions.len(), 1);
        assert_eq!(
            fix_actions[0]
                .pointer("/command/command")
                .and_then(Json::as_str),
            Some("jix.fixHash")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_rpc_2c_capabilities_settings_dynamic_watch_and_cancel_request() {
        let frame = |v: Json| -> Vec<u8> {
            let s = serde_json::to_string(&v).unwrap();
            format!("Content-Length: {}\r\n\r\n{}", s.len(), s).into_bytes()
        };
        let uri = "file:///tmp/jix-2c-test.nix";
        let src = "let x = 1; in x";

        let mut input = Vec::new();
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "capabilities": {
                    "workspace": {
                        "didChangeWatchedFiles": { "dynamicRegistration": true }
                    },
                    "window": { "workDoneProgress": true }
                },
                "initializationOptions": {
                    "formatter": "builtin",
                    "inlayHints": false
                }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "initialized",
            "params": {}
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": { "uri": uri, "languageId": "nix", "version": 1, "text": src }
            }
        })));
        // Inlay hints disabled via initializationOptions -> empty result
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": { "uri": uri },
                "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 15 } }
            }
        })));
        // Re-enable inlayHints via `workspace/didChangeConfiguration`
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "workspace/didChangeConfiguration",
            "params": { "settings": { "jix": { "inlayHints": true } } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": { "uri": uri },
                "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 15 } }
            }
        })));
        // Cancel request id 4 before it is handled -> must return LSP error -32800
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "$/cancelRequest",
            "params": { "id": 4 }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "textDocument/hover",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 0, "character": 4 } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "textDocument/documentHighlight",
            "params": { "textDocument": { "uri": uri }, "position": { "line": 0, "character": 4 } }
        })));
        input.extend(frame(
            json!({ "jsonrpc": "2.0", "id": 6, "method": "shutdown" }),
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

        // Verify all new capabilities
        let init = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(1))
            .unwrap();
        assert_eq!(
            init.pointer("/result/capabilities/documentHighlightProvider")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert_eq!(
            init.pointer("/result/capabilities/foldingRangeProvider")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert_eq!(
            init.pointer("/result/capabilities/selectionRangeProvider")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert!(
            init.pointer("/result/capabilities/signatureHelpProvider")
                .is_some()
        );
        assert!(
            init.pointer("/result/capabilities/documentLinkProvider")
                .is_some()
        );
        assert!(
            init.pointer("/result/capabilities/executeCommandProvider")
                .is_some()
        );

        // Dynamic `client/registerCapability` sent on `initialized`
        assert!(messages.iter().any(|m| {
            m.get("method").and_then(Json::as_str) == Some("client/registerCapability")
        }));

        // Inlay hints off on id 2, on after didChangeConfiguration on id 3
        let ih2 = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(2))
            .unwrap();
        assert!(
            ih2.pointer("/result")
                .and_then(Json::as_array)
                .unwrap()
                .is_empty()
        );
        let ih3 = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(3))
            .unwrap();
        assert!(
            !ih3.pointer("/result")
                .and_then(Json::as_array)
                .unwrap()
                .is_empty()
        );

        // Cancelled id 4 returns -32800
        let cancel4 = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(4))
            .unwrap();
        assert_eq!(
            cancel4.pointer("/error/code").and_then(Json::as_i64),
            Some(-32800)
        );

        // Document highlight on id 5 returns 2 occurrences of `x`
        let hl5 = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(5))
            .unwrap();
        assert_eq!(
            hl5.pointer("/result")
                .and_then(Json::as_array)
                .unwrap()
                .len(),
            2
        );
        // Verify incremental sync capability (`change: 2`)
        assert_eq!(
            init.pointer("/result/capabilities/textDocumentSync/change")
                .and_then(Json::as_i64),
            Some(2)
        );
    }

    #[test]
    fn incremental_did_change_ranged_utf16_and_full_sync() {
        // Sequential ranged edits + UTF-16 surrogate pair + EOL clamping
        let initial = "let\n  msg = \"hi 😀\";\nin msg\n";
        let changes = vec![
            // Replace "hi 😀" inner text after emoji (col 15..16 = `"`) -> insert `!` before closing quote
            // Line 1: `  msg = "hi 😀";`
            // utf16 cols: `  msg = "hi ` = 12, `😀` = 2 -> col 14 is closing `"`
            json!({
                "range": {
                    "start": { "line": 1, "character": 14 },
                    "end": { "line": 1, "character": 14 }
                },
                "text": "!"
            }),
            // Rename `msg` on line 2 using over-long end char (clamps to EOL, keeps `\n`)
            json!({
                "range": {
                    "start": { "line": 2, "character": 3 },
                    "end": { "line": 2, "character": 99 }
                },
                "text": "msg + \"\""
            }),
        ];
        let updated = apply_content_changes(initial, &changes);
        assert_eq!(updated, "let\n  msg = \"hi 😀!\";\nin msg + \"\"\n");

        // Full-document replacement (no `range`) still works seamlessly
        let full = apply_content_changes(&updated, &[json!({ "text": "42\n" })]);
        assert_eq!(full, "42\n");

        // End-to-end JSON-RPC test: open -> incremental didChange -> hover edited symbol
        use std::io;
        let frame = |val: Json| -> Vec<u8> {
            let body = val.to_string();
            format!("Content-Length: {}\r\n\r\n{}", body.len(), body).into_bytes()
        };
        let uri = "file:///tmp/jix-incr-sync.nix";
        let mut input = Vec::new();
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": uri,
                    "languageId": "nix",
                    "version": 1,
                    "text": "let a = 1; in a\n"
                }
            }
        })));
        // Incrementally change `a = 1` -> `a = "hello"`
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": uri, "version": 2 },
                "contentChanges": [
                    {
                        "range": {
                            "start": { "line": 0, "character": 8 },
                            "end": { "line": 0, "character": 9 }
                        },
                        "text": "\"hello\""
                    }
                ]
            }
        })));
        // Hover on `a` in `in a` (now at col 20: `let a = "hello"; in a`)
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/hover",
            "params": {
                "textDocument": { "uri": uri },
                "position": { "line": 0, "character": 20 }
            }
        })));
        input.extend(frame(
            json!({ "jsonrpc": "2.0", "id": 3, "method": "shutdown" }),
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
        let hover = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(2))
            .unwrap();
        let md = hover
            .pointer("/result/contents/value")
            .and_then(Json::as_str)
            .unwrap_or("");
        assert!(
            md.contains("**Type:** `String`") && md.contains("\"hello\""),
            "expected updated string hover after incremental edit, got: {md}"
        );
    }

    #[test]
    fn hierarchical_document_symbols_outline_and_kinds() {
        let src = r#"{ pkgs, lib }:
let
  helper = x: x + 1;
  flag = true;
in
{
  inherit flag;
  services = {
    nginx = {
      enable = true;
      port = 8080;
      name = "web";
      tags = [ "http" ];
    };
  };
  extra = lib.mkIf flag {
    nested.key = 42;
  };
}
"#;
        let syms = collect_document_symbols(src);
        let find_sym = |list: &[Json], name: &str| -> Option<Json> {
            list.iter()
                .find(|s| s.get("name").and_then(Json::as_str) == Some(name))
                .cloned()
        };

        // Top-level symbols include `helper` (Function=12), `flag` (Bool=17), `services` (Module=2), `extra`
        let helper = find_sym(&syms, "helper").expect("helper symbol");
        assert_eq!(helper.get("kind").and_then(Json::as_u64), Some(12));
        let flag = find_sym(&syms, "flag").expect("flag symbol");
        assert_eq!(flag.get("kind").and_then(Json::as_u64), Some(17));

        let services = find_sym(&syms, "services").expect("services symbol");
        assert_eq!(services.get("kind").and_then(Json::as_u64), Some(2));
        let services_children = services
            .get("children")
            .and_then(Json::as_array)
            .expect("services children");
        let nginx = find_sym(services_children, "nginx").expect("nginx child");
        let nginx_children = nginx
            .get("children")
            .and_then(Json::as_array)
            .expect("nginx children");
        assert_eq!(
            find_sym(nginx_children, "port")
                .unwrap()
                .get("kind")
                .and_then(Json::as_u64),
            Some(16)
        );
        assert_eq!(
            find_sym(nginx_children, "name")
                .unwrap()
                .get("kind")
                .and_then(Json::as_u64),
            Some(15)
        );
        assert_eq!(
            find_sym(nginx_children, "tags")
                .unwrap()
                .get("kind")
                .and_then(Json::as_u64),
            Some(18)
        );

        // `lib.mkIf` wrapper children are surfaced under `extra`
        let extra = find_sym(&syms, "extra").expect("extra symbol");
        let extra_children = extra
            .get("children")
            .and_then(Json::as_array)
            .expect("extra mkIf children");
        assert!(find_sym(extra_children, "nested.key").is_some());

        // Strictly validate LSP invariant: range contains selectionRange on every symbol recursively
        fn check_invariants(list: &[Json]) {
            for s in list {
                let r_sl = s
                    .pointer("/range/start/line")
                    .and_then(Json::as_u64)
                    .unwrap();
                let r_sc = s
                    .pointer("/range/start/character")
                    .and_then(Json::as_u64)
                    .unwrap();
                let r_el = s.pointer("/range/end/line").and_then(Json::as_u64).unwrap();
                let r_ec = s
                    .pointer("/range/end/character")
                    .and_then(Json::as_u64)
                    .unwrap();
                let s_sl = s
                    .pointer("/selectionRange/start/line")
                    .and_then(Json::as_u64)
                    .unwrap();
                let s_sc = s
                    .pointer("/selectionRange/start/character")
                    .and_then(Json::as_u64)
                    .unwrap();
                let s_el = s
                    .pointer("/selectionRange/end/line")
                    .and_then(Json::as_u64)
                    .unwrap();
                let s_ec = s
                    .pointer("/selectionRange/end/character")
                    .and_then(Json::as_u64)
                    .unwrap();
                assert!(
                    (r_sl, r_sc) <= (s_sl, s_sc),
                    "selectionRange starts before range: {s:#?}"
                );
                assert!(
                    (s_el, s_ec) <= (r_el, r_ec),
                    "selectionRange ends after range: {s:#?}"
                );
                if let Some(ch) = s.get("children").and_then(Json::as_array) {
                    check_invariants(ch);
                }
            }
        }
        check_invariants(&syms);
    }

    #[test]
    fn static_dotted_completions_local_and_cross_file_import() {
        // 1. Local nested attrset with trailing `.` (temporarily unparseable!)
        let local_src = "let\n  cfg = {\n    # Listen host\n    server.host = \"127.0.0.1\";\n    server.port = 8080;\n    debug = true;\n  };\nin\ncfg.";
        let items = build_completions_at(Some(local_src), Some(8), Some(4));
        let labels: Vec<&str> = items
            .iter()
            .filter_map(|i| i.get("label").and_then(Json::as_str))
            .collect();
        assert!(
            labels.contains(&"server"),
            "expected `server` in {labels:?}"
        );
        assert!(labels.contains(&"debug"), "expected `debug` in {labels:?}");

        // 2. Deeper dotted path `cfg.server.` with prefix `p`
        let deep_src = "let\n  cfg = {\n    server.host = \"127.0.0.1\";\n    # HTTP port\n    server.port = 8080;\n  };\nin\ncfg.server.";
        let deep_items = build_completions_at(Some(deep_src), Some(7), Some(11));
        let deep_labels: Vec<&str> = deep_items
            .iter()
            .filter_map(|i| i.get("label").and_then(Json::as_str))
            .collect();
        assert_eq!(deep_labels.len(), 2, "got: {deep_labels:?}");
        assert!(deep_labels.contains(&"host") && deep_labels.contains(&"port"));
        let port_item = deep_items
            .iter()
            .find(|i| i.get("label").and_then(Json::as_str) == Some("port"))
            .unwrap();
        assert!(
            port_item
                .pointer("/documentation/value")
                .and_then(Json::as_str)
                .is_some_and(|d| d.contains("HTTP port")),
            "expected doc comment on port item: {port_item:#?}"
        );

        // 3. Formal parameter default `{ cfg ? { alpha = 1; beta = 2; } }: cfg.`
        let formal_src = "{ cfg ? { alpha = 1; beta = 2; } }: cfg.";
        let formal_items = build_completions_at(Some(formal_src), Some(0), Some(formal_src.len()));
        let formal_labels: Vec<&str> = formal_items
            .iter()
            .filter_map(|i| i.get("label").and_then(Json::as_str))
            .collect();
        assert!(formal_labels.contains(&"alpha") && formal_labels.contains(&"beta"));

        // 4. Cross-file `import ./lib.nix` dotted completion
        let dir = std::env::temp_dir().join(format!("jix-lsp-dot-imp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lib_path = dir.join("lib.nix");
        std::fs::write(
            &lib_path,
            "{\n  /** Greet a user. */\n  greet = name: \"hello \" + name;\n  version = \"1.0\";\n}\n",
        )
        .unwrap();
        let main_path = dir.join("main.nix");
        let main_uri = path_to_uri(&main_path);
        let main_src = "let helper = import ./lib.nix; in helper.";
        let mut cache = JixdEvalCache::with_default_ttl();
        let imp_items = build_completions_for_doc_with_settings(
            &mut cache,
            &main_uri,
            std::slice::from_ref(&dir),
            &LspRuntimeSettings::default(),
            &HashMap::new(),
            Some(main_src),
            Some(0),
            Some(main_src.len()),
        );
        let greet_item = imp_items
            .iter()
            .find(|i| i.get("label").and_then(Json::as_str) == Some("greet"))
            .expect("greet completion from ./lib.nix");
        assert_eq!(greet_item.get("kind").and_then(Json::as_u64), Some(3)); // Function
        assert!(
            greet_item
                .pointer("/documentation/value")
                .and_then(Json::as_str)
                .is_some_and(|d| d.contains("Greet a user.")),
            "expected RFC 145 doc on imported attr: {greet_item:#?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn with_scope_hover_definition_and_completions() {
        // 1. Lexical `with` env scanner handles nesting, `;` boundaries, and list detection
        let (envs1, in_list1) = enclosing_with_envs_lexical("{ pkgs }: with pkgs; [ rip", 26);
        assert_eq!(envs1, vec![vec!["pkgs".to_owned()]]);
        assert!(in_list1);

        let (envs2, in_list2) =
            enclosing_with_envs_lexical("{ pkgs }: { a = with pkgs; [ jq ]; b = x", 40);
        assert!(envs2.is_empty(), "semicolon must end `with`: {envs2:?}");
        assert!(!in_list2);

        let (envs3, _) = enclosing_with_envs_lexical("with pkgs; with lib; mkIf", 25);
        assert_eq!(envs3, vec![vec!["lib".to_owned()], vec!["pkgs".to_owned()]]);

        // 2. Static local `with` hover, go-to-definition, and completions
        let src = "let\n  tools = {\n    # Fast search tool\n    ripgrep = \"rg\";\n    fd = \"fd\";\n  };\nin\nwith tools; [ ripgrep ]\n";
        let hover = compute_hover("file:///tmp/with-test.nix", src, 7, 16)
            .expect("hover on `ripgrep` via `with tools;`");
        let md = hover
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(
            md.contains("Fast search tool") && md.contains("via `with tools;`"),
            "got hover: {md}"
        );

        let def = compute_definition("file:///tmp/with-test.nix", src, 7, 16)
            .expect("definition of `ripgrep` via `with tools;`");
        assert_eq!(
            def.pointer("/range/start/line").and_then(Json::as_u64),
            Some(3)
        );

        // Mid-edit unclosed list completion inside `with tools; [ rip`
        let mid_edit = "let\n  tools = {\n    ripgrep = \"rg\";\n    fd = \"fd\";\n  };\nin\nwith tools; [ rip";
        let comp = build_completions_at(Some(mid_edit), Some(6), Some(17));
        let rg_item = comp
            .iter()
            .find(|i| i.get("label").and_then(Json::as_str) == Some("ripgrep"))
            .expect("expected `ripgrep` completion via `with tools;`");
        assert!(
            rg_item
                .get("detail")
                .and_then(Json::as_str)
                .is_some_and(|d| d.contains("via with tools")),
            "got item: {rg_item:#?}"
        );

        // 3. Lexical shadowing takes precedence over `with` (matches Nix semantics!)
        let shadowed =
            "let\n  tools = { foo = \"from-with\"; };\n  foo = 42;\nin\nwith tools; foo\n";
        let sh_hover = compute_hover("file:///tmp/shadow.nix", shadowed, 4, 13).unwrap();
        let sh_md = sh_hover
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(
            sh_md.contains("**Type:** `Int`") && !sh_md.contains("from-with"),
            "lexical binding must shadow `with`: {sh_md}"
        );

        // 4. Cross-file `with (import ./lib.nix);` hover & go-to-definition
        let dir = std::env::temp_dir().join(format!("jix-lsp-with-imp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lib_path = dir.join("lib.nix");
        std::fs::write(&lib_path, "{\n  # Magic helper\n  magic = 7;\n}\n").unwrap();
        let main_path = dir.join("main.nix");
        let main_uri = path_to_uri(&main_path);
        let main_src = "with (import ./lib.nix); magic\n";
        let imp_def = compute_definition(&main_uri, main_src, 0, 26)
            .expect("go-to-def for `magic` via `with (import ./lib.nix);`");
        assert_eq!(
            imp_def.get("uri").and_then(Json::as_str),
            Some(path_to_uri(&lib_path).as_str())
        );
        assert_eq!(
            imp_def.pointer("/range/start/line").and_then(Json::as_u64),
            Some(2)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
