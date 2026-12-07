//! Integrated Nix Language Server (`jix lsp`, JSON-RPC 2.0 over stdio).
//!
//! Powered directly by `jix-syntax` and `jix-ir`:
//! - Real-time parse & compile diagnostics (`publishDiagnostics`)
//! - Completions for Nix builtins, globals, keywords, and local bindings
//! - Hover documentation for builtins & local bindings
//! - Document symbols outline (`let` & attrset bindings)
//! - Go-to-definition for local bindings & relative `.nix` imports

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use jix_arena::Interner;
use jix_ir::{GLOBAL_NAMES, compile};
use jix_syntax::{Ast, AttrSegment, Binding, Expr, Span, parse};
use serde_json::{Value as Json, json};

const NIX_KEYWORDS: &[&str] = &[
    "assert", "else", "if", "in", "inherit", "let", "or", "rec", "then", "with",
];

const BUILTIN_DOCS: &[(&str, &str)] = &[
    (
        "builtins",
        "Attrset containing all built-in Nix functions and constants.",
    ),
    (
        "derivation",
        "Create a Nix build derivation (wrapper around `builtins.derivationStrict`).",
    ),
    (
        "import",
        "`import <path>`: Load and evaluate a Nix file or directory (`default.nix`).",
    ),
    (
        "map",
        "`map f list`: Apply `f` lazily to every element of `list`.",
    ),
    (
        "throw",
        "`throw msg`: Abort evaluation with a catchable error (`builtins.tryEval`).",
    ),
    ("abort", "`abort msg`: Uncatchably abort evaluation."),
    (
        "toString",
        "`toString x`: Coerce a value (string, path, int, list, drv) to a string.",
    ),
    (
        "fetchTarball",
        "Fetch and unpack a tarball URL (with optional `sha256` / `name`).",
    ),
    (
        "fetchTree",
        "Fetch a flake/source tree (`github`, `git`, `tarball`, `path`, etc.).",
    ),
    ("getFlake", "`builtins.getFlake ref`: Evaluate a Nix flake."),
    (
        "filter",
        "`builtins.filter pred list`: Keep elements where `pred x` is `true`.",
    ),
    (
        "foldl'",
        "`builtins.foldl' op nul list`: Strict left fold over a list.",
    ),
    (
        "attrNames",
        "`builtins.attrNames set`: Sorted list of attribute names in `set`.",
    ),
    (
        "attrValues",
        "`builtins.attrValues set`: List of attribute values in sorted key order.",
    ),
    (
        "mapAttrs",
        "`builtins.mapAttrs (name: val: ...) set`: Transform every attribute value.",
    ),
    (
        "fromJSON",
        "`builtins.fromJSON str`: Parse a JSON string into a Nix value.",
    ),
    (
        "toJSON",
        "`builtins.toJSON val`: Serialize a Nix value to JSON.",
    ),
    (
        "readFile",
        "`builtins.readFile path`: Read a file's contents as a string.",
    ),
    (
        "readDir",
        "`builtins.readDir path`: Return an attrset mapping directory entries to types.",
    ),
    (
        "pathExists",
        "`builtins.pathExists path`: Return `true` if `path` exists on disk.",
    ),
];

pub fn run_lsp() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    let mut docs: HashMap<String, String> = HashMap::new();
    let mut shutdown_requested = false;

    while let Some(msg) = read_rpc_message(&mut reader) {
        let method = msg.get("method").and_then(Json::as_str).unwrap_or("");
        let id = msg.get("id").cloned();

        match method {
            "initialize" => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "serverInfo": {
                            "name": "jix-lsp",
                            "version": env!("CARGO_PKG_VERSION")
                        },
                        "capabilities": {
                            "textDocumentSync": 1,
                            "hoverProvider": true,
                            "definitionProvider": true,
                            "documentSymbolProvider": true,
                            "completionProvider": {
                                "triggerCharacters": [".", ":"]
                            }
                        }
                    }
                });
                let _ = write_rpc_message(&mut writer, &resp);
            }
            "initialized" => {}
            "shutdown" => {
                shutdown_requested = true;
                if let Some(req_id) = id {
                    let _ = write_rpc_message(
                        &mut writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": Json::Null }),
                    );
                }
            }
            "exit" => {
                return if shutdown_requested {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            "textDocument/didOpen" => {
                if let Some(td) = msg.pointer("/params/textDocument")
                    && let (Some(uri), Some(text)) = (
                        td.get("uri").and_then(Json::as_str),
                        td.get("text").and_then(Json::as_str),
                    )
                {
                    docs.insert(uri.to_owned(), text.to_owned());
                    publish_diagnostics(&mut writer, uri, text);
                }
            }
            "textDocument/didChange" => {
                if let Some(uri) = msg
                    .pointer("/params/textDocument/uri")
                    .and_then(Json::as_str)
                    && let Some(changes) = msg
                        .pointer("/params/contentChanges")
                        .and_then(Json::as_array)
                    && let Some(last) = changes.last()
                    && let Some(text) = last.get("text").and_then(Json::as_str)
                {
                    docs.insert(uri.to_owned(), text.to_owned());
                    publish_diagnostics(&mut writer, uri, text);
                }
            }
            "textDocument/didClose" => {
                if let Some(uri) = msg
                    .pointer("/params/textDocument/uri")
                    .and_then(Json::as_str)
                {
                    docs.remove(uri);
                    let notif = json!({
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": { "uri": uri, "diagnostics": [] }
                    });
                    let _ = write_rpc_message(&mut writer, &notif);
                }
            }
            "textDocument/documentSymbol" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let symbols = docs
                        .get(uri)
                        .map(|t| collect_document_symbols(t))
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        &mut writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": symbols }),
                    );
                }
            }
            "textDocument/completion" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let items = build_completions(docs.get(uri).map(String::as_str));
                    let _ = write_rpc_message(
                        &mut writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": items }),
                    );
                }
            }
            "textDocument/hover" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let hover = docs
                        .get(uri)
                        .and_then(|t| compute_hover(uri, t, line, col))
                        .unwrap_or(Json::Null);
                    let _ = write_rpc_message(
                        &mut writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": hover }),
                    );
                }
            }
            "textDocument/definition" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let loc = docs
                        .get(uri)
                        .and_then(|t| compute_definition(uri, t, line, col))
                        .unwrap_or(Json::Null);
                    let _ = write_rpc_message(
                        &mut writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": loc }),
                    );
                }
            }
            _ => {
                if let Some(req_id) = id {
                    let _ = write_rpc_message(
                        &mut writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": Json::Null }),
                    );
                }
            }
        }
    }
    ExitCode::SUCCESS
}

fn read_rpc_message(reader: &mut impl BufRead) -> Option<Json> {
    let mut content_len: Option<usize> = None;
    let mut header = String::new();
    loop {
        header.clear();
        let n = reader.read_line(&mut header).ok()?;
        if n == 0 {
            return None;
        }
        let trimmed = header.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(val) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            content_len = val.trim().parse().ok();
        }
    }
    let len = content_len?;
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).ok()?;
    serde_json::from_slice(&body).ok()
}

fn write_rpc_message(writer: &mut impl Write, val: &Json) -> io::Result<()> {
    let body = serde_json::to_string(val).unwrap_or_default();
    write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
    writer.flush()
}

fn publish_diagnostics(writer: &mut impl Write, uri: &str, text: &str) {
    let mut diags = Vec::new();
    match parse(text) {
        Err(err) => {
            diags.push(make_diag(text, err.span, &err.to_string(), 1));
        }
        Ok(ast) => {
            let interner = Interner::new();
            if let Err(cerr) = compile(&ast, text, &interner, 0, 0, &[]) {
                diags.push(make_diag(text, cerr.span, &cerr.message, 1));
            }
        }
    }
    let notif = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/publishDiagnostics",
        "params": {
            "uri": uri,
            "diagnostics": diags
        }
    });
    let _ = write_rpc_message(writer, &notif);
}

fn make_diag(text: &str, span: Span, msg: &str, severity: u8) -> Json {
    let (sl, sc) = offset_to_line_col(text, span.start as usize);
    let (el, ec) = offset_to_line_col(text, span.end as usize);
    json!({
        "range": {
            "start": { "line": sl, "character": sc },
            "end": { "line": el, "character": ec }
        },
        "severity": severity,
        "source": "jix",
        "message": msg
    })
}

fn offset_to_line_col(text: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(text.len());
    let prefix = &text[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count();
    let last_nl = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let col = prefix[last_nl..].encode_utf16().count();
    (line, col)
}

fn line_col_to_offset(text: &str, target_line: usize, target_col: usize) -> usize {
    let mut offset = 0usize;
    for (line, seg) in text.split_inclusive('\n').enumerate() {
        if line == target_line {
            let mut utf16 = 0usize;
            for (idx, ch) in seg.char_indices() {
                if utf16 >= target_col {
                    return offset + idx;
                }
                utf16 += ch.len_utf16();
            }
            return offset + seg.len();
        }
        offset += seg.len();
    }
    text.len()
}

fn collect_bindings(ast: &Ast, src: &str) -> Vec<(String, Span)> {
    let mut out = Vec::new();
    for expr in &ast.exprs {
        match *expr {
            Expr::LetIn { bindings, .. } | Expr::AttrSet { bindings, .. } => {
                for b in ast.bindings(bindings) {
                    if let Binding::Attr { path, .. } = *b {
                        let segs = ast.attr_segments(path);
                        if let Some(AttrSegment::Ident(sp)) = segs.first() {
                            out.push((sp.slice(src).to_owned(), *sp));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn collect_document_symbols(text: &str) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    collect_bindings(&ast, text)
        .into_iter()
        .map(|(name, span)| {
            let (sl, sc) = offset_to_line_col(text, span.start as usize);
            let (el, ec) = offset_to_line_col(text, span.end as usize);
            let range = json!({
                "start": { "line": sl, "character": sc },
                "end": { "line": el, "character": ec }
            });
            json!({
                "name": name,
                "kind": 13,
                "range": range,
                "selectionRange": range
            })
        })
        .collect()
}

fn build_completions(text: Option<&str>) -> Vec<Json> {
    let mut items = Vec::new();
    for &kw in NIX_KEYWORDS {
        items.push(json!({ "label": kw, "kind": 14 }));
    }
    for &g in GLOBAL_NAMES {
        if !g.starts_with("__") {
            items.push(json!({ "label": g, "kind": 3 }));
        }
    }
    for &(name, doc) in BUILTIN_DOCS {
        items.push(json!({
            "label": name,
            "kind": 3,
            "detail": "Nix builtin",
            "documentation": doc
        }));
    }
    if let Some(src) = text
        && let Ok(ast) = parse(src)
    {
        let mut seen = std::collections::HashSet::new();
        for (name, _) in collect_bindings(&ast, src) {
            if seen.insert(name.clone()) {
                items.push(json!({ "label": name, "kind": 6, "detail": "local binding" }));
            }
        }
    }
    items
}

fn word_at(text: &str, offset: usize) -> Option<&str> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut pos = offset.min(bytes.len().saturating_sub(1));
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'\'';
    if !is_id(bytes[pos]) && pos > 0 && is_id(bytes[pos - 1]) {
        pos -= 1;
    }
    if !is_id(bytes[pos]) {
        return None;
    }
    let mut start = pos;
    while start > 0 && is_id(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_id(bytes[end]) {
        end += 1;
    }
    text.get(start..end)
}

fn dotted_expr_at(text: &str, offset: usize) -> Option<&str> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut pos = offset.min(bytes.len().saturating_sub(1));
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'\'';
    if !is_id(bytes[pos]) && pos > 0 && is_id(bytes[pos - 1]) {
        pos -= 1;
    }
    if !is_id(bytes[pos]) {
        return None;
    }
    // Expand end only to the end of the identifier under the cursor (so hovering `hello` in
    // `pkgs.hello.meta` yields `pkgs.hello`).
    let mut end = pos + 1;
    while end < bytes.len() && is_id(bytes[end]) {
        end += 1;
    }
    // Expand start backwards across `.ident` chains.
    let mut start = pos;
    loop {
        while start > 0 && is_id(bytes[start - 1]) {
            start -= 1;
        }
        if start >= 2 && bytes[start - 1] == b'.' && is_id(bytes[start - 2]) {
            start -= 2;
        } else {
            break;
        }
    }
    text.get(start..end)
}

fn find_binding_rhs_expr(ast: &Ast, src: &str, target_name: &str) -> Option<String> {
    for expr in &ast.exprs {
        match *expr {
            Expr::LetIn { bindings, .. } => {
                let mut found = false;
                let mut all_bindings_src = String::new();
                for b in ast.bindings(bindings) {
                    match *b {
                        Binding::Attr { path, span, .. } => {
                            let segs = ast.attr_segments(path);
                            if let Some(AttrSegment::Ident(sp)) = segs.first()
                                && sp.slice(src) == target_name
                            {
                                found = true;
                            }
                            all_bindings_src.push_str(span.slice(src));
                            all_bindings_src.push('\n');
                        }
                        Binding::Inherit { span, .. } => {
                            all_bindings_src.push_str(span.slice(src));
                            all_bindings_src.push('\n');
                        }
                    }
                }
                if found {
                    return Some(format!("let\n{all_bindings_src}in {target_name}"));
                }
            }
            Expr::AttrSet { bindings, .. } => {
                for b in ast.bindings(bindings) {
                    if let Binding::Attr { path, value, .. } = *b {
                        let segs = ast.attr_segments(path);
                        if segs.len() == 1
                            && let Some(AttrSegment::Ident(sp)) = segs.first()
                            && sp.slice(src) == target_name
                        {
                            return Some(ast.span(value).slice(src).to_owned());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn build_live_preview_expr(value_expr: &str) -> String {
    format!(
        "let __jix_v = ({value_expr}); __jix_ty = builtins.typeOf __jix_v; __jix_isDrv = __jix_ty == \"set\" && (__jix_v.type or null) == \"derivation\"; in if __jix_isDrv then \"derivation `\" + (__jix_v.name or \"?\") + \"`\" + (if (__jix_v.meta.description or \"\") != \"\" then \" — \" + __jix_v.meta.description else \"\") else if __jix_ty == \"set\" then \"attrset (\" + toString (builtins.length (builtins.attrNames __jix_v)) + \" attrs)\" else if __jix_ty == \"lambda\" then \"function\" else if __jix_ty == \"list\" then \"list (\" + toString (builtins.length __jix_v) + \" items)\" else __jix_ty + \": \" + builtins.toJSON __jix_v"
    )
}

fn uri_to_cwd(uri: &str) -> String {
    if let Some(dir) = uri
        .strip_prefix("file://")
        .and_then(|p| PathBuf::from(p).parent().map(PathBuf::from))
        && dir.exists()
    {
        return dir.to_string_lossy().into_owned();
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .to_string_lossy()
        .into_owned()
}

#[cfg(unix)]
fn try_jixd_eval_preview(uri: &str, value_expr: &str) -> Option<String> {
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use crate::eval_daemon::{DaemonRequest, DaemonResponse, default_socket_path};

    let sock = default_socket_path();
    if !sock.exists() {
        return None;
    }

    let send_quick = |req: &DaemonRequest, timeout: Duration| -> Option<DaemonResponse> {
        let mut stream = UnixStream::connect(&sock).ok()?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let line = serde_json::to_string(req).ok()?;
        stream.write_all(line.as_bytes()).ok()?;
        stream.write_all(b"\n").ok()?;
        stream.flush().ok()?;
        let mut reader = BufReader::new(stream);
        let mut resp_line = String::new();
        reader.read_line(&mut resp_line).ok()?;
        serde_json::from_str(&resp_line).ok()
    };

    // Non-spawning liveness check first so we fail instantaneously if socket is stale
    if !matches!(
        send_quick(&DaemonRequest::Ping, Duration::from_millis(100)),
        Some(DaemonResponse::Pong { .. })
    ) {
        return None;
    }

    let expr = build_live_preview_expr(value_expr);
    let req = DaemonRequest::Eval {
        cwd: uri_to_cwd(uri),
        target: None,
        expr: Some(expr),
        strict: false,
        json: false,
        raw: true,
        include: Vec::new(),
        nix_args: Vec::new(),
        nix_argstrs: Vec::new(),
        options: Vec::new(),
        override_inputs: Vec::new(),
    };

    match send_quick(&req, Duration::from_millis(500)) {
        Some(DaemonResponse::EvalResult {
            ok: true, stdout, ..
        }) => {
            let trimmed = stdout.trim();
            if trimmed.is_empty() {
                None
            } else {
                let preview: String = trimmed.chars().take(240).collect();
                Some(preview)
            }
        }
        _ => None,
    }
}

#[cfg(not(unix))]
fn try_jixd_eval_preview(_uri: &str, _value_expr: &str) -> Option<String> {
    None
}

fn compute_hover(uri: &str, text: &str, line: usize, col: usize) -> Option<Json> {
    let off = line_col_to_offset(text, line, col);
    let dotted = dotted_expr_at(text, off);
    let word = word_at(text, off)?;

    // 1. Live hover for `pkgs.<attr>` (when `jixd` is running)
    if let Some(expr_chain) = dotted
        && let Some(attr_rest) = expr_chain.strip_prefix("pkgs.")
        && !attr_rest.is_empty()
    {
        let pkgs_expr = format!("(import <nixpkgs> {{}}).{attr_rest}");
        if let Some(preview) = try_jixd_eval_preview(uri, &pkgs_expr) {
            return Some(json!({
                "contents": {
                    "kind": "markdown",
                    "value": format!("**`{expr_chain}`**\n\n**Live (`jixd`):** {preview}")
                }
            }));
        }
    }

    // 2. Builtin documentation
    for &(name, doc) in BUILTIN_DOCS {
        if name == word {
            return Some(json!({
                "contents": { "kind": "markdown", "value": format!("**`{name}`** (Nix builtin)\n\n{doc}") }
            }));
        }
    }

    // 3. Local binding (with optional live evaluated preview via `jixd`)
    if let Ok(ast) = parse(text) {
        for (name, span) in collect_bindings(&ast, text) {
            if name == word {
                let (bl, _) = offset_to_line_col(text, span.start as usize);
                let mut md = format!("`{name}` — defined at line {}", bl + 1);
                if let Some(rhs_expr) = find_binding_rhs_expr(&ast, text, &name)
                    && let Some(preview) = try_jixd_eval_preview(uri, &rhs_expr)
                {
                    md.push_str(&format!("\n\n**Live (`jixd`):** {preview}"));
                }
                return Some(json!({
                    "contents": { "kind": "markdown", "value": md }
                }));
            }
        }
    }
    None
}

fn compute_definition(uri: &str, text: &str, line: usize, col: usize) -> Option<Json> {
    let off = line_col_to_offset(text, line, col);

    // Check if cursor is on a relative path token (e.g. `./foo.nix`)
    if let Some(dir) = uri
        .strip_prefix("file://")
        .and_then(|p| PathBuf::from(p).parent().map(PathBuf::from))
    {
        let token = path_token_at(text, off);
        if let Some(tok) = token
            && (tok.starts_with("./") || tok.starts_with("../"))
        {
            let mut target = dir.join(tok);
            if target.is_dir() {
                target = target.join("default.nix");
            }
            if target.exists() {
                let canon = target.canonicalize().unwrap_or(target);
                return Some(json!({
                    "uri": format!("file://{}", canon.display()),
                    "range": {
                        "start": { "line": 0, "character": 0 },
                        "end": { "line": 0, "character": 0 }
                    }
                }));
            }
        }
    }

    let word = word_at(text, off)?;
    let ast = parse(text).ok()?;
    for (name, span) in collect_bindings(&ast, text) {
        if name == word {
            let (sl, sc) = offset_to_line_col(text, span.start as usize);
            let (el, ec) = offset_to_line_col(text, span.end as usize);
            return Some(json!({
                "uri": uri,
                "range": {
                    "start": { "line": sl, "character": sc },
                    "end": { "line": el, "character": ec }
                }
            }));
        }
    }
    None
}

fn path_token_at(text: &str, offset: usize) -> Option<&str> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let pos = offset.min(bytes.len().saturating_sub(1));
    let is_path =
        |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'+');
    if !is_path(bytes[pos]) {
        return None;
    }
    let mut start = pos;
    while start > 0 && is_path(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_path(bytes[end]) {
        end += 1;
    }
    text.get(start..end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotted_expr_extracts_prefix_up_to_cursor() {
        let src = "pkgs.hello.meta.description";
        assert_eq!(dotted_expr_at(src, 0), Some("pkgs"));
        assert_eq!(dotted_expr_at(src, 6), Some("pkgs.hello"));
        assert_eq!(dotted_expr_at(src, 12), Some("pkgs.hello.meta"));
    }

    #[test]
    fn static_hover_works_without_daemon() {
        let src = "let greeting = \"hi\"; in greeting";
        let hover = compute_hover("file:///tmp/test.nix", src, 0, 26).unwrap();
        let val = hover
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(val.contains("`greeting` — defined at line 1"), "got: {val}");
    }

    #[test]
    fn live_preview_expr_parses_cleanly() {
        let expr = build_live_preview_expr("1 + 2");
        assert!(parse(&expr).is_ok(), "preview expr failed to parse: {expr}");
    }
}
