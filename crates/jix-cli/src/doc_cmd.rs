//! Instant offline documentation reader (`jix doc <query>`).
//!
//! Resolves documentation from three sources in order:
//! 1. Built-in reference for `builtins.*` and all 21 `builtins.jix.*` extensions (< 1 ms).
//! 2. RFC 145 `/** ... */` doc comments scanned from `nixpkgs/lib/*.nix` or local `--file`/`--dir`.
//! 3. NixOS / `nix-darwin` / Home Manager `options` trees (when `--flake` is passed or query is an option path).

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde::Serialize;

#[derive(Clone, Debug)]
pub struct DocOptions {
    pub query: String,
    pub file: Option<PathBuf>,
    pub dir: Option<PathBuf>,
    pub flake: Option<String>,
    pub list: bool,
    pub json: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct DocEntry {
    pub name: String,
    pub kind: String, // "builtin" | "jix-builtin" | "lib" | "option"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub example: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// Complete static reference table for all `builtins.jix.*` native extensions
/// (also reused by `jix lsp` for hover & completion documentation!).
pub const JIX_BUILTIN_DOCS: &[(&str, &str, &str, &str, &str)] = &[
    (
        "toYAML",
        "Any -> String",
        "Serialize a Nix value into canonical deterministic YAML 1.2 (sorted keys, 2-space indent, proper scalar quoting, preserves string contexts).",
        "builtins.jix.toYAML { name = \"svc\"; port = 8080; }",
        "builtins.jix.toYAML or (lib.generators.toYAML { })",
    ),
    (
        "toYAMLDoc",
        "Any -> String",
        "Serialize a Nix value as a single YAML document prefixed with `---\\n`.",
        "builtins.jix.toYAMLDoc { apiVersion = \"v1\"; kind = \"Namespace\"; }",
        "builtins.jix.toYAMLDoc or (x: \"---\\n${lib.generators.toYAML { } x}\\n\")",
    ),
    (
        "toYAMLDocs",
        "[Any] -> String",
        "Serialize a list of Nix values as a multi-document `---\\n` YAML stream (ideal for Kubernetes manifests).",
        "builtins.jix.toYAMLDocs [ nsManifest deployManifest ]",
        "builtins.jix.toYAMLDocs or (xs: lib.concatStringsSep \"\\n\" (map (x: \"---\\n${lib.generators.toYAML { } x}\") xs))",
    ),
    (
        "fromYAML",
        "String -> Any",
        "Parse a single YAML 1.2 document into a Nix value. Errors on multi-doc streams (use `fromYAMLDocs` instead).",
        "builtins.jix.fromYAML (builtins.readFile ./config.yaml)",
        "builtins.jix.fromYAML or (_: throw \"fromYAML requires jix\")",
    ),
    (
        "fromYAMLDocs",
        "String -> [Any]",
        "Parse a multi-document YAML 1.2 stream into a list of Nix values. Respects top-level `---`/`...` markers without breaking inside `|`/`>` block scalars; supports `&anchor`/`*alias` and `<<:` merge keys.",
        "builtins.jix.fromYAMLDocs (builtins.readFile ./manifests.yaml)",
        "builtins.jix.fromYAMLDocs or (_: throw \"fromYAMLDocs requires jix\")",
    ),
    (
        "toTOML",
        "AttrSet -> String",
        "Serialize a Nix attrset into deterministic TOML v1.0 (sorted keys, `[table]` and `[[array_of_tables]]` sections, preserves string contexts).",
        "builtins.jix.toTOML { package = { name = \"app\"; version = \"1.0.0\"; }; }",
        "builtins.jix.toTOML or (pkgs.formats.toml { }).generate",
    ),
    (
        "fromTOML",
        "String -> AttrSet",
        "Zero-copy TOML parser (symmetry alias for standard `builtins.fromTOML`).",
        "builtins.jix.fromTOML (builtins.readFile ./Cargo.toml)",
        "builtins.jix.fromTOML or builtins.fromTOML",
    ),
    (
        "toJSONPretty",
        "Any -> String",
        "Serialize a Nix value into deterministic 2-space pretty-printed JSON (preserves string contexts).",
        "builtins.jix.toJSONPretty { a = 1; b = [ 2 3 ]; }",
        "builtins.jix.toJSONPretty or builtins.toJSON",
    ),
    (
        "fromCSV",
        "String -> [AttrSet]",
        "Parse an RFC 4180 CSV string into a list of attrsets keyed by the header row (handles quoted commas, `\"\"` escapes, and embedded newlines).",
        "builtins.jix.fromCSV \"name,port\\nweb,8080\\n\"",
        "builtins.jix.fromCSV or (_: throw \"fromCSV requires jix\")",
    ),
    (
        "fromCSVRows",
        "String -> [[String]]",
        "Parse an RFC 4180 CSV string into raw rows (`[[String]]`) without interpreting a header row.",
        "builtins.jix.fromCSVRows \"a,b\\n1,2\\n\"",
        "builtins.jix.fromCSVRows or (_: throw \"fromCSVRows requires jix\")",
    ),
    (
        "toCSV",
        "([AttrSet] | [[Scalar]]) -> String",
        "Serialize a list of attrsets (emitting sorted column headers) or a list of lists into RFC 4180 CSV.",
        "builtins.jix.toCSV [ { name = \"web\"; port = 8080; } ]",
        "builtins.jix.toCSV or (_: throw \"toCSV requires jix\")",
    ),
    (
        "fromINI",
        "String -> AttrSet",
        "Parse an INI configuration string into nested attrsets (`[section]` -> `{ section = { k = v; }; }`).",
        "builtins.jix.fromINI \"[core]\\neditor = nvim\\n\"",
        "builtins.jix.fromINI or (_: throw \"fromINI requires jix\")",
    ),
    (
        "toINI",
        "AttrSet -> String",
        "Serialize a nested attrset of sections into deterministic INI format (lists emit repeated `key=val` lines).",
        "builtins.jix.toINI { core = { editor = \"nvim\"; }; }",
        "builtins.jix.toINI or (lib.generators.toINI { })",
    ),
    (
        "fromEnv",
        "String -> AttrSet",
        "Parse a `.env` file string into an attrset (handles optional `export ` prefix, `#` comments, and single/double quotes).",
        "builtins.jix.fromEnv (builtins.readFile ./.env)",
        "builtins.jix.fromEnv or (_: throw \"fromEnv requires jix\")",
    ),
    (
        "toBase64",
        "String -> String",
        "Encode a string as standard RFC 4648 Base64 (preserves string context; great for Kubernetes `Secret.data`).",
        "builtins.jix.toBase64 \"hello world\"",
        "builtins.jix.toBase64 or (_: throw \"toBase64 requires jix\")",
    ),
    (
        "fromBase64",
        "String -> String",
        "Decode standard or URL-safe Base64 (ignoring whitespace and optional `=` padding) into a UTF-8 string.",
        "builtins.jix.fromBase64 \"aGVsbG8gd29ybGQ=\"",
        "builtins.jix.fromBase64 or (_: throw \"fromBase64 requires jix\")",
    ),
    (
        "toHex",
        "String -> String",
        "Encode UTF-8 string bytes as lowercase hexadecimal.",
        "builtins.jix.toHex \"Az\"",
        "builtins.jix.toHex or (_: throw \"toHex requires jix\")",
    ),
    (
        "fromHex",
        "String -> String",
        "Decode a hexadecimal string into a UTF-8 string.",
        "builtins.jix.fromHex \"417a\"",
        "builtins.jix.fromHex or (_: throw \"fromHex requires jix\")",
    ),
    (
        "urlEncode",
        "String -> String",
        "Percent-encode a string per RFC 3986 (`A-Za-z0-9-_.~` left unescaped).",
        "builtins.jix.urlEncode \"a b/c?d=1\"",
        "builtins.jix.urlEncode or (_: throw \"urlEncode requires jix\")",
    ),
    (
        "urlDecode",
        "String -> String",
        "Decode an RFC 3986 percent-encoded string into UTF-8.",
        "builtins.jix.urlDecode \"a%20b%2Fc%3Fd%3D1\"",
        "builtins.jix.urlDecode or (_: throw \"urlDecode requires jix\")",
    ),
    (
        "deepMerge",
        "AttrSet -> AttrSet -> AttrSet",
        "100% lazy recursive attrset merge matching `nixpkgs.lib.recursiveUpdate` semantics in native Rust (also parallel-safe inside `ParWorker`).",
        "builtins.jix.deepMerge { a.x = 1; } { a.y = 2; }",
        "builtins.jix.deepMerge or lib.recursiveUpdate",
    ),
    (
        "globMatch",
        "String -> String -> Bool",
        "Match a string against a glob pattern supporting `*` (non-`/`), `**` (any incl. `/`), `?`, and `[a-z]`/`[!0-9]` classes.",
        "builtins.jix.globMatch \"src/**/*.nix\" \"src/a/b/foo.nix\"",
        "builtins.jix.globMatch or (_: _: throw \"globMatch requires jix\")",
    ),
];

/// Extract RFC 145 `/** ... */` doc comments paired with the following Nix binding name.
pub fn parse_rfc145_docs(src: &str, file_label: &str) -> Vec<DocEntry> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;

    while i + 3 < bytes.len() {
        if &bytes[i..i + 3] == b"/**" && bytes.get(i + 3) != Some(&b'*') {
            let doc_start = i + 3;
            let Some(end_rel) = src[doc_start..].find("*/") else {
                break;
            };
            let raw_doc = &src[doc_start..doc_start + end_rel];
            let after_pos = doc_start + end_rel + 2;
            let line_num = src[..i].bytes().filter(|&b| b == b'\n').count() + 1;

            // Find the binding name right after the doc comment (`foo = ...;`)
            let rest = src[after_pos..].trim_start();
            if let Some(binding_name) = extract_binding_name(rest) {
                let cleaned = clean_rfc145_comment(raw_doc);
                let (summary, signature, example) = split_doc_sections(&cleaned);
                out.push(DocEntry {
                    name: binding_name,
                    kind: "lib".to_owned(),
                    signature,
                    summary,
                    body: Some(cleaned),
                    example,
                    fallback: None,
                    source: Some(format!("{file_label}:{line_num}")),
                });
            }
            i = after_pos;
        } else {
            i += 1;
        }
    }
    out
}

fn extract_binding_name(rest: &str) -> Option<String> {
    // Skip any inline `# ...` comments between `/** */` and the binding
    let mut s = rest;
    loop {
        s = s.trim_start();
        if s.starts_with('#') {
            let nl = s.find('\n')?;
            s = &s[nl + 1..];
        } else {
            break;
        }
    }
    let eq = s.find('=')?;
    let lhs = s[..eq].trim();
    if lhs.is_empty() || lhs.contains('\n') || lhs.contains(';') || lhs.starts_with("let") {
        return None;
    }
    // Strip trailing whitespace or quotes on attr paths like `foo.bar`
    if lhs
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '\'' | '.'))
    {
        Some(lhs.to_owned())
    } else {
        None
    }
}

fn clean_rfc145_comment(raw: &str) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    // Strip common leading indentation & optional leading `* `
    let stripped: Vec<&str> = lines
        .iter()
        .map(|l| {
            let t = l.trim_start();
            if let Some(rest) = t.strip_prefix("* ") {
                rest
            } else if t == "*" {
                ""
            } else {
                l
            }
        })
        .collect();
    let min_indent = stripped
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.bytes().take_while(|&b| b == b' ').count())
        .min()
        .unwrap_or(0);
    let mut out = Vec::with_capacity(stripped.len());
    for l in stripped {
        if l.len() >= min_indent {
            out.push(&l[min_indent..]);
        } else {
            out.push(l.trim());
        }
    }
    out.join("\n").trim().to_owned()
}

fn split_doc_sections(doc: &str) -> (String, Option<String>, Option<String>) {
    let mut summary_lines = Vec::new();
    let mut sig = None;
    let mut example = None;
    let mut section = "summary";
    let mut buf = Vec::new();

    let flush = |sec: &str,
                 buf: &mut Vec<String>,
                 sig: &mut Option<String>,
                 example: &mut Option<String>| {
        let joined = buf.join("\n").trim().to_owned();
        if !joined.is_empty() {
            match sec {
                "type" => *sig = Some(joined.replace("```", "").trim().to_owned()),
                "examples" => *example = Some(joined),
                _ => {}
            }
        }
        buf.clear();
    };

    for line in doc.lines() {
        let t = line.trim();
        if let Some(hdr) = t.strip_prefix("# ") {
            flush(section, &mut buf, &mut sig, &mut example);
            let h = hdr.trim().to_ascii_lowercase();
            section = if h.starts_with("type") {
                "type"
            } else if h.starts_with("example") {
                "examples"
            } else {
                "other"
            };
            continue;
        }
        if section == "summary" {
            if t.is_empty() && !summary_lines.is_empty() {
                section = "other";
            } else if !t.is_empty() {
                summary_lines.push(t.to_owned());
            }
        } else if !t.starts_with(":::") {
            buf.push(line.to_owned());
        }
    }
    flush(section, &mut buf, &mut sig, &mut example);
    (summary_lines.join(" "), sig, example)
}

fn find_nixpkgs_lib_dir() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from("/etc/nixpkgs-path/lib"),
        PathBuf::from("/etc/nixpkgs/lib"),
    ];
    for c in candidates {
        if c.is_dir() {
            return Some(c);
        }
    }
    if let Ok(np) = std::env::var("NIX_PATH") {
        for part in np.split(':') {
            if let Some(path) = part.strip_prefix("nixpkgs=") {
                let lib = PathBuf::from(path).join("lib");
                if lib.is_dir() {
                    return Some(lib);
                }
            }
        }
    }
    None
}

fn scan_nix_docs_in_dir(dir: &Path) -> Vec<DocEntry> {
    let mut entries = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return entries;
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("nix"))
        .collect();
    files.sort();
    for f in files {
        if let Ok(src) = std::fs::read_to_string(&f) {
            let stem = f
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("lib")
                .to_owned();
            let label = f.display().to_string();
            for mut d in parse_rfc145_docs(&src, &label) {
                if !d.name.contains('.') && stem != "default" {
                    d.name = format!("lib.{stem}.{}", d.name);
                }
                entries.push(d);
            }
        }
    }
    entries
}

pub fn lookup_docs(opts: &DocOptions) -> Vec<DocEntry> {
    let q = opts.query.trim();
    let q_lower = q.to_ascii_lowercase();
    let mut all: Vec<DocEntry> = Vec::new();

    // 1. `builtins.jix.*` native reference
    for &(name, sig, summary, example, fallback) in JIX_BUILTIN_DOCS {
        all.push(DocEntry {
            name: format!("builtins.jix.{name}"),
            kind: "jix-builtin".to_owned(),
            signature: Some(sig.to_owned()),
            summary: summary.to_owned(),
            body: None,
            example: Some(example.to_owned()),
            fallback: Some(fallback.to_owned()),
            source: Some("built-in (jix)".to_owned()),
        });
    }

    // 2. Standard Nix `builtins.*`
    for &bid in jix_vm::BuiltinId::ALL {
        let name = bid.name();
        all.push(DocEntry {
            name: format!("builtins.{name}"),
            kind: "builtin".to_owned(),
            signature: Some(format!("arity {}", bid.arity())),
            summary: format!(
                "Standard Nix builtin `builtins.{name}` (arity {}).",
                bid.arity()
            ),
            body: None,
            example: None,
            fallback: None,
            source: Some("built-in (Nix)".to_owned()),
        });
    }

    // 3. Explicit `--file` / `--dir` / `--flake` or auto-discovered `nixpkgs/lib/*.nix`
    if let Some(ref f) = opts.file {
        if let Ok(src) = std::fs::read_to_string(f) {
            all.extend(parse_rfc145_docs(&src, &f.display().to_string()));
        }
    } else if let Some(ref d) = opts.dir {
        all.extend(scan_nix_docs_in_dir(d));
    } else if let Some(ref flake_ref) = opts.flake {
        let p = Path::new(flake_ref.strip_prefix("path:").unwrap_or(flake_ref));
        if p.is_dir() {
            all.extend(scan_nix_docs_in_dir(p));
        }
        if !q.is_empty()
            && let Some(opt_doc) = lookup_flake_option_doc(flake_ref, q)
        {
            all.push(opt_doc);
        }
    } else if let Some(lib_dir) = find_nixpkgs_lib_dir() {
        all.extend(scan_nix_docs_in_dir(&lib_dir));
    }

    if q.is_empty() || opts.list {
        if q.is_empty() {
            return all;
        }
        return all
            .into_iter()
            .filter(|e| e.name.to_ascii_lowercase().contains(&q_lower))
            .collect();
    }

    // Exact match on full name or leaf name (e.g. `toYAML`, `builtins.jix.toYAML`, `recursiveUpdate`)
    let exact: Vec<DocEntry> = all
        .iter()
        .filter(|e| {
            let nl = e.name.to_ascii_lowercase();
            let leaf = nl.rsplit('.').next().unwrap_or(&nl);
            nl == q_lower
                || leaf == q_lower
                || nl == format!("builtins.jix.{q_lower}")
                || nl == format!("builtins.{q_lower}")
                || nl == format!("lib.{q_lower}")
        })
        .cloned()
        .collect();
    if !exact.is_empty() {
        return exact;
    }

    // Substring match fallback
    all.into_iter()
        .filter(|e| {
            e.name.to_ascii_lowercase().contains(&q_lower)
                || e.summary.to_ascii_lowercase().contains(&q_lower)
        })
        .take(15)
        .collect()
}

/// Best-effort NixOS / Home Manager option lookup against `<flake_ref>#options.<query>`.
fn lookup_flake_option_doc(flake_ref: &str, query: &str) -> Option<DocEntry> {
    let clean_q = query.trim().trim_start_matches("options.");
    if clean_q.is_empty() {
        return None;
    }
    let installable_str = if flake_ref.contains('#') {
        format!("{flake_ref}.{clean_q}")
    } else {
        format!("{flake_ref}#options.{clean_q}")
    };
    let inst = jix_vm::parse_installable(&installable_str)?;
    let mut vm = jix_vm::Vm::new();
    let val = jix_vm::eval_installable(&mut vm, &inst, false).ok()?;
    let forced = vm.force(val).ok()?;
    let aid = forced.as_attrset()?;
    let desc_sym = vm.interner.intern("description");
    let type_sym = vm.interner.intern("type");
    let example_sym = vm.interner.intern("example");

    let extract_str = |vm: &mut jix_vm::Vm, v: jix_value::Value| -> Option<String> {
        let fv = vm.force(v).ok()?;
        let (sid, _) = vm.heap.get_string(fv, &vm.interner)?;
        Some(vm.interner.resolve(sid).to_owned())
    };

    let desc = vm
        .heap
        .attrset_get(aid, desc_sym)
        .and_then(|v| extract_str(&mut vm, v))
        .unwrap_or_default();
    let ty = vm.heap.attrset_get(aid, type_sym).and_then(|v| {
        let tid = vm.force(v).ok()?.as_attrset()?;
        let dv = vm.heap.attrset_get(tid, desc_sym)?;
        extract_str(&mut vm, dv)
    });
    let example = vm
        .heap
        .attrset_get(aid, example_sym)
        .and_then(|v| vm.format_value(v, true).ok());
    if desc.is_empty() && ty.is_none() {
        return None;
    }
    Some(DocEntry {
        name: clean_q.to_owned(),
        kind: "option".to_owned(),
        signature: ty,
        summary: desc.lines().next().unwrap_or("").trim().to_owned(),
        body: if desc.contains('\n') {
            Some(desc)
        } else {
            None
        },
        example,
        fallback: None,
        source: Some(flake_ref.to_owned()),
    })
}

pub fn run_doc_cmd(opts: DocOptions) -> ExitCode {
    let matches = lookup_docs(&opts);

    if opts.json {
        if let Ok(s) = serde_json::to_string_pretty(&matches) {
            println!("{s}");
        }
        return if matches.is_empty() {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        };
    }

    let color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let (bold, cyan, green, yellow, dim, reset) = if color {
        (
            "\x1b[1m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[2m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "")
    };

    if matches.is_empty() {
        eprintln!(
            "{yellow}No documentation found for '{}'{reset} (try `jix doc --list`, `jix doc builtins.jix`, or `--file <path>`).",
            opts.query
        );
        return ExitCode::FAILURE;
    }

    if opts.list || matches.len() > 3 {
        println!("{bold}Matching symbols ({}):{reset}", matches.len());
        for e in &matches {
            let sig = e
                .signature
                .as_deref()
                .map(|s| format!(" {dim}:: {s}{reset}"))
                .unwrap_or_default();
            println!("  {cyan}{}{reset}{sig}  {dim}[{}]{reset}", e.name, e.kind);
            if !e.summary.is_empty() {
                println!("    {}", e.summary);
            }
        }
        return ExitCode::SUCCESS;
    }

    for (idx, e) in matches.iter().enumerate() {
        if idx > 0 {
            println!("\n{dim}────────────────────────────────────────{reset}\n");
        }
        println!("{bold}{cyan}{}{reset} {dim}[{}]{reset}", e.name, e.kind);
        if let Some(ref sig) = e.signature {
            println!("  {green}Type:{reset}     {sig}");
        }
        if let Some(ref src) = e.source {
            println!("  {dim}Source:   {src}{reset}");
        }
        if let Some(ref body) = e.body {
            println!("\n{body}");
        } else {
            println!("\n{}", e.summary);
            if let Some(ref ex) = e.example {
                println!("\n{bold}Example:{reset}\n  {ex}");
            }
        }
        if let Some(ref fb) = e.fallback {
            println!("\n{bold}Upstream Nix fallback:{reset}\n  {fb}");
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rfc145_doc_comments_and_jix_builtins() {
        let sample = r#"
        {
          /**
            Recursively merge two attribute sets.

            # Type

            ```
            recursiveUpdate :: AttrSet -> AttrSet -> AttrSet
            ```

            # Examples
            ```nix
            recursiveUpdate { a.x = 1; } { a.y = 2; }
            ```
          */
          recursiveUpdate = lhs: rhs: lhs // rhs;
        }
        "#;
        let docs = parse_rfc145_docs(sample, "attrsets.nix");
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].name, "recursiveUpdate");
        assert!(docs[0].summary.contains("Recursively merge"));
        assert_eq!(
            docs[0].signature.as_deref(),
            Some("recursiveUpdate :: AttrSet -> AttrSet -> AttrSet")
        );

        let jix_res = lookup_docs(&DocOptions {
            query: "fromYAMLDocs".to_owned(),
            file: None,
            dir: None,
            flake: None,
            list: false,
            json: false,
        });
        assert_eq!(jix_res.len(), 1);
        assert_eq!(jix_res[0].name, "builtins.jix.fromYAMLDocs");
        assert!(jix_res[0].fallback.is_some());
    }
}
