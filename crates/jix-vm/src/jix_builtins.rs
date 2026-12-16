//! Native `jix`-accelerated pure builtins exposed under `builtins.jix.*`.
//!
//! All functions in this module are 100% pure, deterministic, and `#![forbid(unsafe_code)]`,
//! designed to be used with safe upstream-Nix fallbacks (`builtins.jix.toYAML or ...`).

use std::collections::BTreeSet;

use jix_arena::Interner;
use jix_syntax::Span;
use jix_value::{AttrEntry, Value, ValueTag};

use crate::error::{EvalError, RuntimeErrorKind};
use crate::source::SourceId;
use crate::vm::Vm;

// =============================================================================
// Intermediate JSON-like tree for YAML / TOML / INI serialization
// =============================================================================

#[derive(Debug, Clone)]
enum SerVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<SerVal>),
    Map(Vec<(String, SerVal)>),
}

/// Convert a Nix `Value` into a deterministic `SerVal` tree (accumulating string contexts),
/// following the same coercion rules as `builtins.toJSON` (`outPath`, `__toString`, paths).
fn value_to_ser(
    vm: &mut Vm,
    val: Value,
    ctx: &mut u32,
    depth: u32,
    span: Span,
    source_id: SourceId,
) -> Result<SerVal, EvalError> {
    if depth > 256 {
        return Err(EvalError::runtime(
            RuntimeErrorKind::Other,
            "maximum serialization nesting depth exceeded",
            source_id,
            span,
        ));
    }
    let v = vm.force(val)?;
    match v.tag() {
        ValueTag::Null => Ok(SerVal::Null),
        ValueTag::Bool => Ok(SerVal::Bool(v.as_bool().unwrap())),
        ValueTag::Int => Ok(SerVal::Int(vm.heap.get_int(v).unwrap())),
        ValueTag::Float => {
            let f = v.as_float().unwrap();
            if f.is_nan() || f.is_infinite() {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::Other,
                    "cannot serialize NaN or infinite float",
                    source_id,
                    span,
                ));
            }
            Ok(SerVal::Float(f))
        }
        ValueTag::String => {
            let (s, sctx) = vm.heap.get_str(v, &vm.interner).unwrap();
            let owned = s.to_owned();
            *ctx = vm.heap.contexts.merge(*ctx, sctx);
            Ok(SerVal::Str(owned))
        }
        ValueTag::Path => {
            let (s, pctx) = vm.coerce_to_string(v, false, span, source_id)?;
            *ctx = vm.heap.contexts.merge(*ctx, pctx);
            Ok(SerVal::Str(s))
        }
        ValueTag::List => {
            let lid = v.as_list().unwrap();
            let items: Vec<Value> = vm.heap.list(lid).to_vec();
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(value_to_ser(vm, item, ctx, depth + 1, span, source_id)?);
            }
            Ok(SerVal::List(out))
        }
        ValueTag::AttrSet => {
            let aid = v.as_attrset().unwrap();
            if vm.heap.attrset_get(aid, vm.syms.out_path).is_some()
                || vm.heap.attrset_get(aid, vm.syms.to_string).is_some()
            {
                let (s, sctx) = vm.coerce_to_string(v, false, span, source_id)?;
                *ctx = vm.heap.contexts.merge(*ctx, sctx);
                return Ok(SerVal::Str(s));
            }
            let len = vm.heap.attrset_len(aid);
            let mut pairs: Vec<(String, Value)> = Vec::with_capacity(len);
            for i in 0..len {
                let k = vm.heap.attrset_keys(aid)[i];
                let val_i = vm.heap.attrset_values(aid)[i];
                pairs.push((vm.interner.resolve(k).to_owned(), val_i));
            }
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            let mut out = Vec::with_capacity(pairs.len());
            for (k, val_i) in pairs {
                let sv = value_to_ser(vm, val_i, ctx, depth + 1, span, source_id)?;
                out.push((k, sv));
            }
            Ok(SerVal::Map(out))
        }
        _ => Err(EvalError::runtime(
            RuntimeErrorKind::TypeError,
            format!("cannot serialize a value of type '{}'", v.type_name()),
            source_id,
            span,
        )),
    }
}

fn ser_to_value(vm: &mut Vm, sv: SerVal) -> Value {
    match sv {
        SerVal::Null => Value::null(),
        SerVal::Bool(b) => Value::bool(b),
        SerVal::Int(i) => vm.heap.make_int(i),
        SerVal::Float(f) => Value::float(f),
        SerVal::Str(s) => vm.heap.make_str(&s, 0, &vm.interner),
        SerVal::List(items) => {
            if items.is_empty() {
                return vm.empty_list_val();
            }
            let vals: Vec<Value> = items.into_iter().map(|x| ser_to_value(vm, x)).collect();
            Value::list(vm.heap.alloc_list(&vals))
        }
        SerVal::Map(entries) => {
            if entries.is_empty() {
                return vm.empty_attrset_val();
            }
            let mut attr_entries = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                let sym = vm.interner.intern(&k);
                let val = ser_to_value(vm, v);
                attr_entries.push(AttrEntry {
                    key: sym,
                    value: val,
                });
            }
            Value::attrset(vm.heap.alloc_attrset(attr_entries))
        }
    }
}

// =============================================================================
// YAML 1.2 Serializer (`toYAML`, `toYAMLDoc`, `toYAMLDocs`)
// =============================================================================

fn yaml_needs_quotes(s: &str, is_key: bool) -> bool {
    if s.is_empty() {
        return true;
    }
    let bytes = s.as_bytes();
    if bytes[0].is_ascii_whitespace() || bytes[bytes.len() - 1].is_ascii_whitespace() {
        return true;
    }
    // Reserved YAML 1.1 & 1.2 scalars (booleans, nulls, special floats)
    let lower = s.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "null"
            | "~"
            | "true"
            | "false"
            | "yes"
            | "no"
            | "on"
            | "off"
            | "y"
            | "n"
            | ".nan"
            | ".inf"
            | "+.inf"
            | "-.inf"
    ) {
        return true;
    }
    // Numeric-looking strings must be quoted so round-tripping preserves string type
    if s.parse::<i64>().is_ok()
        || s.parse::<f64>().is_ok()
        || s.starts_with("0x")
        || s.starts_with("0X")
        || s.starts_with("0o")
        || s.starts_with("0O")
        || s.starts_with("0b")
        || s.starts_with("0B")
    {
        return true;
    }
    // Document markers
    if s == "---" || s == "..." {
        return true;
    }
    // Leading YAML indicator characters
    if matches!(
        bytes[0],
        b'-' | b'?'
            | b':'
            | b','
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'#'
            | b'&'
            | b'*'
            | b'!'
            | b'|'
            | b'>'
            | b'\''
            | b'"'
            | b'%'
            | b'@'
            | b'`'
    ) {
        return true;
    }
    for (i, ch) in s.char_indices() {
        if ch.is_control()
            || matches!(
                ch,
                '\n' | '\r' | '\t' | '\u{0085}' | '\u{2028}' | '\u{2029}'
            )
        {
            return true;
        }
        if matches!(ch, '{' | '}' | '[' | ']' | ',' | '"' | '\'' | '\\') {
            return true;
        }
        if ch == ':' {
            let next = s[i + 1..].chars().next();
            if is_key || next.is_none() || next.is_some_and(char::is_whitespace) {
                return true;
            }
        }
        if ch == '#' && i > 0 && s[..i].ends_with(char::is_whitespace) {
            return true;
        }
    }
    false
}

fn push_yaml_quoted(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || c == '\x7f' => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_yaml_scalar(out: &mut String, s: &str, indent: usize, allow_block: bool) {
    if allow_block
        && s.contains('\n')
        && !s
            .chars()
            .any(|c| c != '\n' && (c.is_control() || c == '\r'))
    {
        let trailing_nl = s.ends_with('\n');
        let double_trailing_nl = s.ends_with("\n\n");
        let chomp = if !trailing_nl {
            "|-"
        } else if double_trailing_nl {
            "|+"
        } else {
            "|"
        };
        let body = if trailing_nl && !double_trailing_nl {
            &s[..s.len() - 1]
        } else {
            s
        };
        // If first non-empty line starts with space, emit explicit indent indicator `2`
        let needs_indent_ind = body
            .split('\n')
            .find(|l| !l.is_empty())
            .is_some_and(|l| l.starts_with(' '));
        out.push_str(chomp);
        if needs_indent_ind {
            out.push('2');
        }
        for line in body.split('\n') {
            out.push('\n');
            if !line.is_empty() {
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push_str(line);
            }
        }
        return;
    }
    if yaml_needs_quotes(s, false) {
        push_yaml_quoted(out, s);
    } else {
        out.push_str(s);
    }
}

fn write_yaml_value(out: &mut String, val: &SerVal, indent: usize, at_line_start: bool) {
    match val {
        SerVal::Null => out.push_str("null"),
        SerVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        SerVal::Int(i) => {
            use std::fmt::Write;
            let _ = write!(out, "{i}");
        }
        SerVal::Float(f) => {
            use std::fmt::Write;
            let _ = write!(out, "{f}");
        }
        SerVal::Str(s) => push_yaml_scalar(out, s, indent + 2, !at_line_start),
        SerVal::List(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 || !at_line_start {
                    out.push('\n');
                    for _ in 0..indent {
                        out.push(' ');
                    }
                }
                match item {
                    SerVal::Map(entries) if !entries.is_empty() => {
                        out.push_str("- ");
                        write_yaml_map_entries(out, entries, indent + 2, true);
                    }
                    SerVal::List(sub) if !sub.is_empty() => {
                        out.push('-');
                        write_yaml_value(out, item, indent + 2, false);
                    }
                    _ => {
                        out.push_str("- ");
                        write_yaml_value(out, item, indent + 2, false);
                    }
                }
            }
        }
        SerVal::Map(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            if !at_line_start {
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
            }
            write_yaml_map_entries(out, entries, indent, true);
        }
    }
}

fn write_yaml_map_entries(
    out: &mut String,
    entries: &[(String, SerVal)],
    indent: usize,
    first_already_indented: bool,
) {
    for (idx, (k, v)) in entries.iter().enumerate() {
        if idx > 0 || !first_already_indented {
            out.push('\n');
            for _ in 0..indent {
                out.push(' ');
            }
        }
        if yaml_needs_quotes(k, true) {
            push_yaml_quoted(out, k);
        } else {
            out.push_str(k);
        }
        match v {
            SerVal::Map(m) if !m.is_empty() => {
                out.push(':');
                write_yaml_value(out, v, indent + 2, false);
            }
            SerVal::List(l) if !l.is_empty() => {
                out.push(':');
                write_yaml_value(out, v, indent, false);
            }
            _ => {
                out.push_str(": ");
                write_yaml_value(out, v, indent, false);
            }
        }
    }
}

fn serialize_yaml_str(val: &SerVal) -> String {
    let mut out = String::with_capacity(128);
    write_yaml_value(&mut out, val, 0, true);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

// =============================================================================
// YAML 1.2 Single & Multi-Document Parser (`fromYAML`, `fromYAMLDocs`)
// =============================================================================

struct YamlParser<'a> {
    lines: Vec<&'a str>,
    pos: usize,
    anchors: std::collections::HashMap<String, SerVal>,
}

impl<'a> YamlParser<'a> {
    fn new(input: &'a str) -> Self {
        let stripped = input.strip_prefix('\u{feff}').unwrap_or(input);
        let lines: Vec<&'a str> = stripped
            .split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l))
            .collect();
        Self {
            lines,
            pos: 0,
            anchors: std::collections::HashMap::new(),
        }
    }

    fn is_doc_start(line: &str) -> bool {
        if let Some(rest) = line.strip_prefix("---") {
            rest.is_empty() || rest.starts_with(|c: char| c.is_ascii_whitespace())
        } else {
            false
        }
    }

    fn is_doc_end(line: &str) -> bool {
        if let Some(rest) = line.strip_prefix("...") {
            rest.is_empty() || rest.starts_with(|c: char| c.is_ascii_whitespace())
        } else {
            false
        }
    }

    fn skip_blank_and_comments(&mut self) {
        while self.pos < self.lines.len() {
            let trimmed = self.lines[self.pos].trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('%') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_stream(&mut self) -> Result<Vec<SerVal>, String> {
        let mut docs = Vec::new();
        loop {
            self.skip_blank_and_comments();
            if self.pos >= self.lines.len() {
                break;
            }
            if Self::is_doc_end(self.lines[self.pos]) {
                self.pos += 1;
                continue;
            }
            let mut explicit_start = false;
            if Self::is_doc_start(self.lines[self.pos]) {
                explicit_start = true;
                let rest = self.lines[self.pos][3..].trim();
                self.pos += 1;
                if !rest.is_empty() && !rest.starts_with('#') {
                    // Inline scalar/flow value on the `---` line itself
                    let val = self.parse_inline_value(rest, 0)?;
                    docs.push(val);
                    continue;
                }
            }
            self.skip_blank_and_comments();
            if self.pos >= self.lines.len()
                || Self::is_doc_start(self.lines[self.pos])
                || Self::is_doc_end(self.lines[self.pos])
            {
                if explicit_start {
                    // Skip empty document between `---` markers (matches K8s / yaml_docs filtering)
                    continue;
                }
                break;
            }
            self.anchors.clear();
            let indent = leading_spaces(self.lines[self.pos]);
            let doc = self.parse_block_node(indent)?;
            docs.push(doc);
        }
        Ok(docs)
    }

    fn parse_block_node(&mut self, min_indent: usize) -> Result<SerVal, String> {
        self.skip_blank_and_comments();
        if self.pos >= self.lines.len() {
            return Ok(SerVal::Null);
        }
        let line = self.lines[self.pos];
        if Self::is_doc_start(line) || Self::is_doc_end(line) {
            return Ok(SerVal::Null);
        }
        let indent = leading_spaces(line);
        if indent < min_indent {
            return Ok(SerVal::Null);
        }
        let content = &line[indent..];

        // Sequence item (`-` alone or `- ...`)
        if is_seq_item(content) {
            return self.parse_block_seq(indent);
        }
        // Flow collection starting at block level
        if content.starts_with('{') || content.starts_with('[') {
            return self.parse_multiline_flow();
        }
        // Mapping entry (`key: ...`)
        if find_mapping_colon(content).is_some() {
            return self.parse_block_map(indent);
        }
        // Standalone scalar / anchor / block scalar
        self.pos += 1;
        self.parse_inline_value(content, indent)
    }

    fn parse_block_seq(&mut self, seq_indent: usize) -> Result<SerVal, String> {
        let mut items = Vec::new();
        loop {
            self.skip_blank_and_comments();
            if self.pos >= self.lines.len() {
                break;
            }
            let line = self.lines[self.pos];
            if Self::is_doc_start(line) || Self::is_doc_end(line) {
                break;
            }
            let indent = leading_spaces(line);
            if indent != seq_indent {
                break;
            }
            let content = &line[indent..];
            if !is_seq_item(content) {
                break;
            }
            let after_dash = if content.len() > 1 { &content[1..] } else { "" };
            let after_ws = after_dash.trim_start_matches(' ');
            let item_indent = indent + 1 + (after_dash.len() - after_ws.len());
            self.pos += 1;

            if after_ws.is_empty() || after_ws.starts_with('#') {
                // Nested node on subsequent lines
                self.skip_blank_and_comments();
                if self.pos >= self.lines.len()
                    || Self::is_doc_start(self.lines[self.pos])
                    || Self::is_doc_end(self.lines[self.pos])
                {
                    items.push(SerVal::Null);
                } else {
                    let next_indent = leading_spaces(self.lines[self.pos]);
                    if next_indent > seq_indent {
                        items.push(self.parse_block_node(next_indent)?);
                    } else {
                        items.push(SerVal::Null);
                    }
                }
            } else if is_seq_item(after_ws) {
                // Compact nested sequence `- - item`
                let nested = self.parse_compact_seq(after_ws, item_indent)?;
                items.push(nested);
            } else if find_mapping_colon(after_ws).is_some() {
                // Compact mapping `- key: val` followed by sibling keys at `item_indent`
                let nested = self.parse_compact_map(after_ws, item_indent)?;
                items.push(nested);
            } else {
                let v = self.parse_inline_value(after_ws, item_indent)?;
                items.push(v);
            }
        }
        Ok(SerVal::List(items))
    }

    fn parse_compact_seq(
        &mut self,
        first_content: &str,
        seq_indent: usize,
    ) -> Result<SerVal, String> {
        let mut items = Vec::new();
        let after_dash = if first_content.len() > 1 {
            &first_content[1..]
        } else {
            ""
        };
        let after_ws = after_dash.trim_start_matches(' ');
        let inner_indent = seq_indent + 1 + (after_dash.len() - after_ws.len());
        if after_ws.is_empty() || after_ws.starts_with('#') {
            items.push(self.parse_block_node(seq_indent + 1)?);
        } else if is_seq_item(after_ws) {
            items.push(self.parse_compact_seq(after_ws, inner_indent)?);
        } else if find_mapping_colon(after_ws).is_some() {
            items.push(self.parse_compact_map(after_ws, inner_indent)?);
        } else {
            items.push(self.parse_inline_value(after_ws, inner_indent)?);
        }
        // Parse any remaining items at `seq_indent`
        self.skip_blank_and_comments();
        if self.pos < self.lines.len()
            && !Self::is_doc_start(self.lines[self.pos])
            && !Self::is_doc_end(self.lines[self.pos])
            && leading_spaces(self.lines[self.pos]) == seq_indent
            && is_seq_item(&self.lines[self.pos][seq_indent..])
            && let SerVal::List(rest) = self.parse_block_seq(seq_indent)?
        {
            items.extend(rest);
        }
        Ok(SerVal::List(items))
    }

    fn parse_compact_map(
        &mut self,
        first_entry: &str,
        map_indent: usize,
    ) -> Result<SerVal, String> {
        let mut entries: Vec<(String, SerVal)> = Vec::new();
        self.parse_map_entry_into(first_entry, map_indent, &mut entries)?;
        self.parse_block_map_into(map_indent, &mut entries)?;
        Ok(SerVal::Map(entries))
    }

    fn parse_block_map(&mut self, map_indent: usize) -> Result<SerVal, String> {
        let mut entries: Vec<(String, SerVal)> = Vec::new();
        self.parse_block_map_into(map_indent, &mut entries)?;
        Ok(SerVal::Map(entries))
    }

    fn parse_block_map_into(
        &mut self,
        map_indent: usize,
        entries: &mut Vec<(String, SerVal)>,
    ) -> Result<(), String> {
        loop {
            self.skip_blank_and_comments();
            if self.pos >= self.lines.len() {
                break;
            }
            let line = self.lines[self.pos];
            if Self::is_doc_start(line) || Self::is_doc_end(line) {
                break;
            }
            let indent = leading_spaces(line);
            if indent != map_indent {
                break;
            }
            let content = &line[indent..];
            if is_seq_item(content) || find_mapping_colon(content).is_none() {
                break;
            }
            self.pos += 1;
            self.parse_map_entry_into(content, map_indent, entries)?;
        }
        Ok(())
    }

    fn parse_map_entry_into(
        &mut self,
        content: &str,
        map_indent: usize,
        entries: &mut Vec<(String, SerVal)>,
    ) -> Result<(), String> {
        let colon_pos = find_mapping_colon(content)
            .ok_or_else(|| format!("invalid YAML mapping entry: {content}"))?;
        let raw_key = content[..colon_pos].trim();
        let key = parse_yaml_key(raw_key)?;
        let rest = content[colon_pos + 1..].trim_start();

        let (anchor, rest_no_anchor) = split_anchor_prefix(rest);
        let val = if rest_no_anchor.is_empty() || rest_no_anchor.starts_with('#') {
            self.skip_blank_and_comments();
            if self.pos >= self.lines.len()
                || Self::is_doc_start(self.lines[self.pos])
                || Self::is_doc_end(self.lines[self.pos])
            {
                SerVal::Null
            } else {
                let next_indent = leading_spaces(self.lines[self.pos]);
                let next_content = &self.lines[self.pos][next_indent..];
                if next_indent > map_indent
                    || (next_indent == map_indent && is_seq_item(next_content))
                {
                    self.parse_block_node(next_indent)?
                } else {
                    SerVal::Null
                }
            }
        } else {
            self.parse_inline_value(rest_no_anchor, map_indent)?
        };

        if let Some(anc) = anchor {
            self.anchors.insert(anc.to_owned(), val.clone());
        }

        // YAML 1.1/1.2 merge key `<<: *anchor` or `<<: [*a, *b]`
        if key == "<<" {
            match val {
                SerVal::Map(merged) => {
                    for (mk, mv) in merged {
                        if !entries.iter().any(|(ek, _)| ek == &mk) {
                            entries.push((mk, mv));
                        }
                    }
                }
                SerVal::List(list) => {
                    for item in list {
                        if let SerVal::Map(merged) = item {
                            for (mk, mv) in merged {
                                if !entries.iter().any(|(ek, _)| ek == &mk) {
                                    entries.push((mk, mv));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            return Ok(());
        }

        if let Some(existing) = entries.iter_mut().find(|(ek, _)| ek == &key) {
            existing.1 = val;
        } else {
            entries.push((key, val));
        }
        Ok(())
    }

    fn parse_inline_value(&mut self, raw: &str, parent_indent: usize) -> Result<SerVal, String> {
        let trimmed = raw.trim();
        let (anchor, after_anchor) = split_anchor_prefix(trimmed);
        let (tag, s) = split_tag_prefix(after_anchor);

        let val = if let Some(alias_name) = s.strip_prefix('*') {
            let name = strip_inline_comment(alias_name).trim();
            self.anchors
                .get(name)
                .cloned()
                .ok_or_else(|| format!("unknown YAML alias '*{name}'"))?
        } else if s.starts_with('|') || s.starts_with('>') {
            let text = self.parse_block_scalar(s, parent_indent)?;
            SerVal::Str(text)
        } else if s.starts_with('{') || s.starts_with('[') {
            self.parse_flow_starting_with(s)?
        } else if s.starts_with('"') {
            let (parsed, _) = parse_double_quoted(s)?;
            SerVal::Str(parsed)
        } else if s.starts_with('\'') {
            let (parsed, _) = parse_single_quoted(s)?;
            SerVal::Str(parsed)
        } else {
            let plain = strip_inline_comment(s).trim();
            // Check for multi-line plain scalar continuation indented deeper than parent
            let mut full = plain.to_owned();
            while self.pos < self.lines.len() {
                let nl = self.lines[self.pos];
                if Self::is_doc_start(nl) || Self::is_doc_end(nl) {
                    break;
                }
                let ni = leading_spaces(nl);
                let nc = nl[ni..].trim();
                if nc.is_empty() || nc.starts_with('#') {
                    break;
                }
                if ni <= parent_indent || is_seq_item(nc) || find_mapping_colon(nc).is_some() {
                    break;
                }
                full.push(' ');
                full.push_str(strip_inline_comment(nc).trim());
                self.pos += 1;
            }
            if tag == Some("!!str") {
                SerVal::Str(full)
            } else {
                parse_yaml_plain_scalar(&full)
            }
        };

        if let Some(anc) = anchor {
            self.anchors.insert(anc.to_owned(), val.clone());
        }
        Ok(val)
    }

    fn parse_block_scalar(&mut self, header: &str, parent_indent: usize) -> Result<String, String> {
        let folded = header.starts_with('>');
        let rest = strip_inline_comment(&header[1..]).trim();
        let mut chomp = 'c'; // 'c' = clip, '-' = strip, '+' = keep
        let mut explicit_indent: Option<usize> = None;
        for ch in rest.chars() {
            match ch {
                '-' | '+' => chomp = ch,
                '1'..='9' => explicit_indent = Some((ch as u8 - b'0') as usize),
                ' ' | '\t' => {}
                _ => return Err(format!("invalid YAML block scalar header: {header}")),
            }
        }
        let mut raw_lines: Vec<&str> = Vec::new();
        let mut content_indent: Option<usize> = explicit_indent.map(|d| parent_indent + d);

        while self.pos < self.lines.len() {
            let line = self.lines[self.pos];
            if Self::is_doc_start(line) || Self::is_doc_end(line) {
                break;
            }
            let spaces = leading_spaces(line);
            let is_blank = line[spaces..].is_empty();
            if is_blank {
                raw_lines.push(line);
                self.pos += 1;
                continue;
            }
            let ci = match content_indent {
                Some(ci) => ci,
                None => {
                    if spaces <= parent_indent {
                        break;
                    }
                    content_indent = Some(spaces);
                    spaces
                }
            };
            if spaces < ci {
                break;
            }
            raw_lines.push(&line[ci..]);
            self.pos += 1;
        }

        let ci = content_indent.unwrap_or(parent_indent + 1);
        let stripped_lines: Vec<&str> = raw_lines
            .into_iter()
            .map(|l| {
                if l.trim().is_empty() {
                    if l.len() > ci { &l[ci..] } else { "" }
                } else {
                    l
                }
            })
            .collect();

        // Separate trailing blank lines for chomping
        let mut non_blank_end = stripped_lines.len();
        while non_blank_end > 0 && stripped_lines[non_blank_end - 1].is_empty() {
            non_blank_end -= 1;
        }
        let body = &stripped_lines[..non_blank_end];
        let trailing_blanks = stripped_lines.len() - non_blank_end;

        let mut out = String::new();
        if !folded {
            for (i, line) in body.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                out.push_str(line);
            }
        } else {
            let mut prev_more_indented = false;
            let mut blank_run = 0usize;
            for (i, &line) in body.iter().enumerate() {
                if line.is_empty() {
                    blank_run += 1;
                    continue;
                }
                let more_indented = line.starts_with(' ') || line.starts_with('\t');
                if i > 0 {
                    if blank_run > 0 {
                        for _ in 0..blank_run {
                            out.push('\n');
                        }
                        if prev_more_indented || more_indented {
                            out.push('\n');
                        }
                    } else if prev_more_indented || more_indented {
                        out.push('\n');
                    } else {
                        out.push(' ');
                    }
                }
                blank_run = 0;
                out.push_str(line);
                prev_more_indented = more_indented;
            }
        }

        match chomp {
            '-' => {}
            '+' => {
                if !body.is_empty() {
                    out.push('\n');
                }
                for _ in 0..trailing_blanks {
                    out.push('\n');
                }
            }
            _ => {
                if !body.is_empty() {
                    out.push('\n');
                }
            }
        }
        Ok(out)
    }

    fn parse_multiline_flow(&mut self) -> Result<SerVal, String> {
        let first = self.lines[self.pos].trim().to_owned();
        self.pos += 1;
        self.parse_flow_starting_with(&first)
    }

    fn parse_flow_starting_with(&mut self, first: &str) -> Result<SerVal, String> {
        let mut buf = first.to_owned();
        while !flow_balanced(&buf) && self.pos < self.lines.len() {
            buf.push(' ');
            buf.push_str(self.lines[self.pos].trim());
            self.pos += 1;
        }
        let mut cursor = FlowCursor {
            s: &buf,
            pos: 0,
            anchors: &mut self.anchors,
        };
        cursor.parse_value()
    }
}

struct FlowCursor<'a, 'b> {
    s: &'a str,
    pos: usize,
    anchors: &'b mut std::collections::HashMap<String, SerVal>,
}

impl<'a, 'b> FlowCursor<'a, 'b> {
    fn skip_ws(&mut self) {
        let b = self.s.as_bytes();
        while self.pos < b.len() {
            if b[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            } else if b[self.pos] == b'#' {
                while self.pos < b.len() && b[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<SerVal, String> {
        self.skip_ws();
        let mut anchor: Option<String> = None;
        if self.peek() == Some(b'&') {
            self.pos += 1;
            let start = self.pos;
            while let Some(c) = self.peek() {
                if c.is_ascii_whitespace() || matches!(c, b',' | b'[' | b']' | b'{' | b'}') {
                    break;
                }
                self.pos += 1;
            }
            anchor = Some(self.s[start..self.pos].to_owned());
            self.skip_ws();
        }
        let val = match self.peek() {
            Some(b'[') => self.parse_seq()?,
            Some(b'{') => self.parse_map()?,
            Some(b'"') => {
                let (st, consumed) = parse_double_quoted(&self.s[self.pos..])?;
                self.pos += consumed;
                SerVal::Str(st)
            }
            Some(b'\'') => {
                let (st, consumed) = parse_single_quoted(&self.s[self.pos..])?;
                self.pos += consumed;
                SerVal::Str(st)
            }
            Some(b'*') => {
                self.pos += 1;
                let start = self.pos;
                while let Some(c) = self.peek() {
                    if c.is_ascii_whitespace() || matches!(c, b',' | b'[' | b']' | b'{' | b'}') {
                        break;
                    }
                    self.pos += 1;
                }
                let name = &self.s[start..self.pos];
                self.anchors
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("unknown YAML alias '*{name}'"))?
            }
            Some(_) => {
                let start = self.pos;
                while let Some(c) = self.peek() {
                    if matches!(c, b',' | b']' | b'}') {
                        break;
                    }
                    self.pos += 1;
                }
                parse_yaml_plain_scalar(self.s[start..self.pos].trim())
            }
            None => SerVal::Null,
        };
        if let Some(anc) = anchor {
            self.anchors.insert(anc, val.clone());
        }
        Ok(val)
    }

    fn parse_seq(&mut self) -> Result<SerVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                break;
            }
            if self.peek().is_none() {
                return Err("unterminated YAML flow sequence '['".to_owned());
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else if self.peek() == Some(b']') {
                self.pos += 1;
                break;
            } else {
                return Err(format!(
                    "expected ',' or ']' in YAML flow sequence near '{}'",
                    &self.s[self.pos..]
                ));
            }
        }
        Ok(SerVal::List(items))
    }

    fn parse_map(&mut self) -> Result<SerVal, String> {
        self.pos += 1; // '{'
        let mut entries: Vec<(String, SerVal)> = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                break;
            }
            if self.peek().is_none() {
                return Err("unterminated YAML flow mapping '{'".to_owned());
            }
            let key = match self.peek() {
                Some(b'"') => {
                    let (st, consumed) = parse_double_quoted(&self.s[self.pos..])?;
                    self.pos += consumed;
                    st
                }
                Some(b'\'') => {
                    let (st, consumed) = parse_single_quoted(&self.s[self.pos..])?;
                    self.pos += consumed;
                    st
                }
                _ => {
                    let start = self.pos;
                    while let Some(c) = self.peek() {
                        if matches!(c, b':' | b',' | b'}') {
                            break;
                        }
                        self.pos += 1;
                    }
                    self.s[start..self.pos].trim().to_owned()
                }
            };
            self.skip_ws();
            let val = if self.peek() == Some(b':') {
                self.pos += 1;
                self.skip_ws();
                if matches!(self.peek(), Some(b',') | Some(b'}') | None) {
                    SerVal::Null
                } else {
                    self.parse_value()?
                }
            } else {
                SerVal::Null
            };
            if let Some(existing) = entries.iter_mut().find(|(ek, _)| ek == &key) {
                existing.1 = val;
            } else {
                entries.push((key, val));
            }
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else if self.peek() == Some(b'}') {
                self.pos += 1;
                break;
            } else {
                return Err(format!(
                    "expected ',' or '}}' in YAML flow mapping near '{}'",
                    &self.s[self.pos..]
                ));
            }
        }
        Ok(SerVal::Map(entries))
    }
}

fn leading_spaces(s: &str) -> usize {
    s.bytes().take_while(|&b| b == b' ').count()
}

fn is_seq_item(s: &str) -> bool {
    s == "-" || s.starts_with("- ") || s.starts_with("-\t")
}

fn find_mapping_colon(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;
    while i < b.len() {
        let c = b[i];
        if in_double {
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if c == b'\'' {
                if i + 1 < b.len() && b[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }
        match c {
            b'"' => in_double = true,
            b'\'' => in_single = true,
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b'#' if i == 0 || b[i - 1].is_ascii_whitespace() => return None,
            b':' if brace_depth == 0
                && bracket_depth == 0
                && (i + 1 == b.len() || b[i + 1].is_ascii_whitespace()) =>
            {
                return Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn flow_balanced(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut depth = 0i32;
    while i < b.len() {
        let c = b[i];
        if in_double {
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if c == b'\'' {
                if i + 1 < b.len() && b[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }
        match c {
            b'"' => in_double = true,
            b'\'' => in_single = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    depth <= 0 && !in_single && !in_double
}

fn split_anchor_prefix(s: &str) -> (Option<&str>, &str) {
    if let Some(rest) = s.strip_prefix('&') {
        let end = rest
            .find(|c: char| c.is_ascii_whitespace())
            .unwrap_or(rest.len());
        (Some(&rest[..end]), rest[end..].trim_start())
    } else {
        (None, s)
    }
}

fn split_tag_prefix(s: &str) -> (Option<&str>, &str) {
    if s.starts_with('!') {
        let end = s.find(|c: char| c.is_ascii_whitespace()).unwrap_or(s.len());
        (Some(&s[..end]), s[end..].trim_start())
    } else {
        (None, s)
    }
}

fn strip_inline_comment(s: &str) -> &str {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'#' && (i == 0 || b[i - 1].is_ascii_whitespace()) {
            return &s[..i];
        }
        i += 1;
    }
    s
}

fn parse_yaml_key(raw: &str) -> Result<String, String> {
    if raw.starts_with('"') {
        Ok(parse_double_quoted(raw)?.0)
    } else if raw.starts_with('\'') {
        Ok(parse_single_quoted(raw)?.0)
    } else {
        Ok(raw.to_owned())
    }
}

fn parse_double_quoted(s: &str) -> Result<(String, usize), String> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'"') {
        return Err("expected '\"'".to_owned());
    }
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Ok((out, i + 1));
        }
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                return Err("unterminated escape in double-quoted YAML string".to_owned());
            }
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'0' => out.push('\0'),
                b'x' => {
                    let hex = s
                        .get(i + 1..i + 3)
                        .ok_or_else(|| "short \\x escape in YAML string".to_owned())?;
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|_| format!("invalid \\x escape '{hex}'"))?;
                    out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                    i += 2;
                }
                b'u' => {
                    let hex = s
                        .get(i + 1..i + 5)
                        .ok_or_else(|| "short \\u escape in YAML string".to_owned())?;
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|_| format!("invalid \\u escape '{hex}'"))?;
                    out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                    i += 4;
                }
                b'U' => {
                    let hex = s
                        .get(i + 1..i + 9)
                        .ok_or_else(|| "short \\U escape in YAML string".to_owned())?;
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|_| format!("invalid \\U escape '{hex}'"))?;
                    out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                    i += 8;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Err("unterminated double-quoted YAML string".to_owned())
}

fn parse_single_quoted(s: &str) -> Result<(String, usize), String> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'\'') {
        return Err("expected '\''".to_owned());
    }
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                out.push('\'');
                i += 2;
                continue;
            }
            return Ok((out, i + 1));
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Err("unterminated single-quoted YAML string".to_owned())
}

fn parse_yaml_plain_scalar(s: &str) -> SerVal {
    match s {
        "" | "null" | "Null" | "NULL" | "~" => return SerVal::Null,
        "true" | "True" | "TRUE" => return SerVal::Bool(true),
        "false" | "False" | "FALSE" => return SerVal::Bool(false),
        _ => {}
    }
    // Hex / octal integer (YAML 1.2)
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))
        && let Ok(n) = i64::from_str_radix(hex, 16)
    {
        return SerVal::Int(n);
    }
    if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O"))
        && let Ok(n) = i64::from_str_radix(oct, 8)
    {
        return SerVal::Int(n);
    }
    // Decimal int (no leading zero unless "0")
    if let Ok(n) = s.parse::<i64>() {
        let bare = s.strip_prefix(['+', '-']).unwrap_or(s);
        if bare == "0" || !bare.starts_with('0') {
            return SerVal::Int(n);
        }
    }
    // Float (require `.` or `e`/`E` so integers don't turn into floats)
    if (s.contains('.') || s.contains('e') || s.contains('E'))
        && let Ok(f) = s.parse::<f64>()
        && f.is_finite()
    {
        return SerVal::Float(f);
    }
    SerVal::Str(s.to_owned())
}

// =============================================================================
// TOML v1.0 Serializer (`toTOML`)
// =============================================================================

fn is_bare_toml_key(k: &str) -> bool {
    !k.is_empty()
        && k.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn push_toml_key(out: &mut String, k: &str) {
    if is_bare_toml_key(k) {
        out.push_str(k);
    } else {
        push_yaml_quoted(out, k);
    }
}

fn is_array_of_tables(items: &[SerVal]) -> bool {
    !items.is_empty() && items.iter().all(|v| matches!(v, SerVal::Map(_)))
}

fn write_toml_inline(out: &mut String, val: &SerVal) -> Result<(), String> {
    match val {
        SerVal::Null => Err("TOML does not support null values".to_owned()),
        SerVal::Bool(b) => {
            out.push_str(if *b { "true" } else { "false" });
            Ok(())
        }
        SerVal::Int(i) => {
            use std::fmt::Write;
            let _ = write!(out, "{i}");
            Ok(())
        }
        SerVal::Float(f) => {
            let s = format!("{f}");
            out.push_str(&s);
            if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                out.push_str(".0");
            }
            Ok(())
        }
        SerVal::Str(s) => {
            push_yaml_quoted(out, s);
            Ok(())
        }
        SerVal::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_toml_inline(out, item)?;
            }
            out.push(']');
            Ok(())
        }
        SerVal::Map(entries) => {
            out.push('{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_toml_key(out, k);
                out.push_str(" = ");
                write_toml_inline(out, v)?;
            }
            out.push('}');
            Ok(())
        }
    }
}

fn write_toml_table(
    out: &mut String,
    path: &[String],
    entries: &[(String, SerVal)],
) -> Result<(), String> {
    // 1. Emit scalar / plain-array key-value pairs first
    for (k, v) in entries {
        match v {
            SerVal::Map(_) => continue,
            SerVal::List(items) if is_array_of_tables(items) => continue,
            _ => {
                push_toml_key(out, k);
                out.push_str(" = ");
                write_toml_inline(out, v)?;
                out.push('\n');
            }
        }
    }
    // 2. Emit sub-tables `[a.b]` and arrays of tables `[[a.b]]`
    for (k, v) in entries {
        let mut child_path = Vec::with_capacity(path.len() + 1);
        child_path.extend_from_slice(path);
        child_path.push(k.clone());
        match v {
            SerVal::Map(sub) => {
                // Only emit `[table]` header if it has direct non-table keys OR is empty
                let has_direct = sub.is_empty()
                    || sub.iter().any(|(_, sv)| {
                        !matches!(sv, SerVal::Map(_))
                            && !matches!(sv, SerVal::List(l) if is_array_of_tables(l))
                    });
                if has_direct {
                    if !out.is_empty() && !out.ends_with("\n\n") {
                        out.push('\n');
                    }
                    out.push('[');
                    for (i, seg) in child_path.iter().enumerate() {
                        if i > 0 {
                            out.push('.');
                        }
                        push_toml_key(out, seg);
                    }
                    out.push_str("]\n");
                }
                write_toml_table(out, &child_path, sub)?;
            }
            SerVal::List(items) if is_array_of_tables(items) => {
                for item in items {
                    if let SerVal::Map(sub) = item {
                        if !out.is_empty() && !out.ends_with("\n\n") {
                            out.push('\n');
                        }
                        out.push_str("[[");
                        for (i, seg) in child_path.iter().enumerate() {
                            if i > 0 {
                                out.push('.');
                            }
                            push_toml_key(out, seg);
                        }
                        out.push_str("]]\n");
                        write_toml_table(out, &child_path, sub)?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

// =============================================================================
// RFC 4180 CSV Parser & Serializer (`fromCSV`, `fromCSVRows`, `toCSV`)
// =============================================================================

fn parse_csv_rows(input: &str) -> Result<Vec<Vec<String>>, String> {
    let s = input.strip_prefix('\u{feff}').unwrap_or(input);
    if s.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = s.as_bytes();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let mut field = String::new();
        if bytes[i] == b'"' {
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        field.push('"');
                        i += 2;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    let ch = s[i..].chars().next().unwrap();
                    field.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err("unterminated quoted field in CSV".to_owned());
            }
            row.push(field);
            if i < bytes.len() {
                match bytes[i] {
                    b',' => {
                        i += 1;
                        if i == bytes.len() {
                            row.push(String::new());
                        }
                    }
                    b'\r' => {
                        i += 1;
                        if i < bytes.len() && bytes[i] == b'\n' {
                            i += 1;
                        }
                        rows.push(std::mem::take(&mut row));
                    }
                    b'\n' => {
                        i += 1;
                        rows.push(std::mem::take(&mut row));
                    }
                    other => {
                        return Err(format!(
                            "unexpected character '{}' after closing CSV quote",
                            other as char
                        ));
                    }
                }
            }
        } else {
            let start = i;
            while i < bytes.len() && !matches!(bytes[i], b',' | b'\r' | b'\n') {
                i += 1;
            }
            row.push(s[start..i].to_owned());
            if i < bytes.len() {
                match bytes[i] {
                    b',' => {
                        i += 1;
                        if i == bytes.len() {
                            row.push(String::new());
                        }
                    }
                    b'\r' => {
                        i += 1;
                        if i < bytes.len() && bytes[i] == b'\n' {
                            i += 1;
                        }
                        rows.push(std::mem::take(&mut row));
                    }
                    b'\n' => {
                        i += 1;
                        rows.push(std::mem::take(&mut row));
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
    if !row.is_empty() {
        rows.push(row);
    }
    Ok(rows)
}

fn push_csv_field(out: &mut String, s: &str) {
    if s.contains([',', '"', '\n', '\r']) {
        out.push('"');
        for ch in s.chars() {
            if ch == '"' {
                out.push_str("\"\"");
            } else {
                out.push(ch);
            }
        }
        out.push('"');
    } else {
        out.push_str(s);
    }
}

fn ser_scalar_to_csv_str(v: &SerVal) -> Result<String, String> {
    match v {
        SerVal::Null => Ok(String::new()),
        SerVal::Bool(b) => Ok(if *b { "true" } else { "false" }.to_owned()),
        SerVal::Int(i) => Ok(i.to_string()),
        SerVal::Float(f) => Ok(f.to_string()),
        SerVal::Str(s) => Ok(s.clone()),
        _ => Err("CSV cells must be scalar values".to_owned()),
    }
}

// =============================================================================
// INI & `.env` Parsers / Serializers (`fromINI`, `toINI`, `fromEnv`)
// =============================================================================

fn parse_ini(input: &str) -> Result<SerVal, String> {
    let mut root: Vec<(String, SerVal)> = Vec::new();
    let mut current_section: Option<(String, Vec<(String, SerVal)>)> = None;

    let flush_section = |root: &mut Vec<(String, SerVal)>,
                         sec: Option<(String, Vec<(String, SerVal)>)>| {
        if let Some((name, entries)) = sec {
            if let Some(existing) = root.iter_mut().find(|(k, _)| k == &name) {
                if let SerVal::Map(m) = &mut existing.1 {
                    for (ek, ev) in entries {
                        if let Some(slot) = m.iter_mut().find(|(k, _)| k == &ek) {
                            slot.1 = ev;
                        } else {
                            m.push((ek, ev));
                        }
                    }
                } else {
                    existing.1 = SerVal::Map(entries);
                }
            } else {
                root.push((name, SerVal::Map(entries)));
            }
        }
    };

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            flush_section(&mut root, current_section.take());
            let sec_name = line[1..line.len() - 1].trim().to_owned();
            current_section = Some((sec_name, Vec::new()));
            continue;
        }
        let Some(eq) = line.find('=').or_else(|| line.find(':')) else {
            return Err(format!("invalid INI line: {line}"));
        };
        let key = line[..eq].trim().to_owned();
        let raw_val = line[eq + 1..].trim();
        let val_str = if raw_val.starts_with('"') && raw_val.ends_with('"') && raw_val.len() >= 2 {
            parse_double_quoted(raw_val)?.0
        } else if raw_val.starts_with('\'') && raw_val.ends_with('\'') && raw_val.len() >= 2 {
            raw_val[1..raw_val.len() - 1].to_owned()
        } else {
            raw_val.to_owned()
        };
        let target = match current_section {
            Some((_, ref mut entries)) => entries,
            None => &mut root,
        };
        if let Some(slot) = target.iter_mut().find(|(k, _)| k == &key) {
            slot.1 = SerVal::Str(val_str);
        } else {
            target.push((key, SerVal::Str(val_str)));
        }
    }
    flush_section(&mut root, current_section.take());
    Ok(SerVal::Map(root))
}

fn serialize_ini(val: &SerVal) -> Result<String, String> {
    let SerVal::Map(sections) = val else {
        return Err("toINI expects an attrset of sections".to_owned());
    };
    let mut out = String::new();
    let emit_kv = |out: &mut String, k: &str, v: &SerVal| -> Result<(), String> {
        match v {
            SerVal::List(items) => {
                for item in items {
                    out.push_str(k);
                    out.push('=');
                    out.push_str(&ser_scalar_to_csv_str(item)?);
                    out.push('\n');
                }
            }
            _ => {
                out.push_str(k);
                out.push('=');
                out.push_str(&ser_scalar_to_csv_str(v)?);
                out.push('\n');
            }
        }
        Ok(())
    };
    // Global non-section keys first
    for (k, v) in sections {
        if !matches!(v, SerVal::Map(_)) {
            emit_kv(&mut out, k, v)?;
        }
    }
    // Sections `[name]`
    for (sec, v) in sections {
        if let SerVal::Map(kvs) = v {
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push('\n');
            }
            out.push('[');
            out.push_str(sec);
            out.push_str("]\n");
            for (k, kv) in kvs {
                emit_kv(&mut out, k, kv)?;
            }
        }
    }
    Ok(out)
}

fn parse_dotenv(input: &str) -> Result<SerVal, String> {
    let mut entries: Vec<(String, SerVal)> = Vec::new();
    for raw_line in input.lines() {
        let mut line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("export ") {
            line = rest.trim_start();
        }
        let Some(eq) = line.find('=') else {
            return Err(format!("invalid .env line: {line}"));
        };
        let key = line[..eq].trim().to_owned();
        let raw_val = line[eq + 1..].trim();
        let val = if raw_val.starts_with('"') {
            parse_double_quoted(raw_val)?.0
        } else if raw_val.starts_with('\'') {
            parse_single_quoted(raw_val)?.0
        } else {
            strip_inline_comment(raw_val).trim().to_owned()
        };
        if let Some(slot) = entries.iter_mut().find(|(k, _)| k == &key) {
            slot.1 = SerVal::Str(val);
        } else {
            entries.push((key, SerVal::Str(val)));
        }
    }
    Ok(SerVal::Map(entries))
}

// =============================================================================
// Base64, Hex, URL Codec, Glob Matcher
// =============================================================================

const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(crate) fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
        out.push(B64_ENC[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

pub(crate) fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut vals: Vec<u8> = Vec::with_capacity(input.len());
    let mut pad = 0usize;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad += 1;
            continue;
        }
        if pad > 0 {
            return Err("unexpected data after '=' padding in base64".to_owned());
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(format!("invalid base64 byte '{}'", b as char)),
        };
        vals.push(v);
    }
    if vals.len() % 4 == 1 {
        return Err("invalid base64 length".to_owned());
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let (chunks, rem) = vals.as_chunks::<4>();
    for c in chunks {
        let n =
            ((c[0] as u32) << 18) | ((c[1] as u32) << 12) | ((c[2] as u32) << 6) | (c[3] as u32);
        out.push((n >> 16) as u8);
        out.push((n >> 8) as u8);
        out.push(n as u8);
    }
    match rem.len() {
        0 => {}
        2 => {
            let n = ((rem[0] as u32) << 18) | ((rem[1] as u32) << 12);
            out.push((n >> 16) as u8);
        }
        3 => {
            let n = ((rem[0] as u32) << 18) | ((rem[1] as u32) << 12) | ((rem[2] as u32) << 6);
            out.push((n >> 16) as u8);
            out.push((n >> 8) as u8);
        }
        _ => unreachable!(),
    }
    Ok(out)
}

pub(crate) fn hex_encode(input: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(input.len() * 2);
    for &b in input {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

pub(crate) fn hex_decode(input: &str) -> Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err("hex string must have even length".to_owned());
    }
    let hex_val = |b: u8| -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(format!("invalid hex digit '{}'", b as char)),
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        out.push((hex_val(pair[0])? << 4) | hex_val(pair[1])?);
    }
    Ok(out)
}

pub(crate) fn url_encode(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0xf) as usize] as char);
        }
    }
    out
}

pub(crate) fn url_decode(input: &str) -> Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("incomplete percent-encoding in urlDecode".to_owned());
            }
            let hi = hex_decode(std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or(""))?;
            out.push(hi[0]);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|e| format!("urlDecode produced invalid UTF-8: {e}"))
}

/// Glob matcher supporting `*` (non-`/`), `**` (any incl. `/`), `?` (single non-`/`),
/// and `[abc]` / `[a-z]` / `[!a-z]` character classes.
pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let mut memo: Vec<Option<bool>> = vec![None; (p.len() + 1) * (t.len() + 1)];
    glob_match_rec(&p, &t, 0, 0, &mut memo)
}

fn glob_match_rec(p: &[char], t: &[char], pi: usize, ti: usize, memo: &mut [Option<bool>]) -> bool {
    let stride = t.len() + 1;
    let idx = pi * stride + ti;
    if let Some(hit) = memo[idx] {
        return hit;
    }
    let res = if pi == p.len() {
        ti == t.len()
    } else if p[pi] == '*' {
        let is_double = pi + 1 < p.len() && p[pi + 1] == '*';
        if is_double {
            // `**` matches zero or more of ANY character (including `/`)
            let next_pi = if pi + 2 < p.len() && p[pi + 2] == '/' {
                pi + 3
            } else {
                pi + 2
            };
            glob_match_rec(p, t, next_pi, ti, memo)
                || (pi + 2 < p.len() && glob_match_rec(p, t, pi + 2, ti, memo))
                || (ti < t.len() && glob_match_rec(p, t, pi, ti + 1, memo))
        } else {
            // Single `*` matches zero or more non-`/` characters
            glob_match_rec(p, t, pi + 1, ti, memo)
                || (ti < t.len() && t[ti] != '/' && glob_match_rec(p, t, pi, ti + 1, memo))
        }
    } else if ti == t.len() {
        false
    } else if p[pi] == '?' {
        t[ti] != '/' && glob_match_rec(p, t, pi + 1, ti + 1, memo)
    } else if p[pi] == '[' {
        if let Some((matched, next_pi)) = match_char_class(p, pi, t[ti]) {
            matched && glob_match_rec(p, t, next_pi, ti + 1, memo)
        } else {
            p[pi] == t[ti] && glob_match_rec(p, t, pi + 1, ti + 1, memo)
        }
    } else {
        p[pi] == t[ti] && glob_match_rec(p, t, pi + 1, ti + 1, memo)
    };
    memo[idx] = Some(res);
    res
}

fn match_char_class(p: &[char], start: usize, ch: char) -> Option<(bool, usize)> {
    let mut i = start + 1;
    if i >= p.len() {
        return None;
    }
    let negate = p[i] == '!' || p[i] == '^';
    if negate {
        i += 1;
    }
    let mut matched = false;
    while i < p.len() && p[i] != ']' {
        if i + 2 < p.len() && p[i + 1] == '-' && p[i + 2] != ']' {
            if ch >= p[i] && ch <= p[i + 2] {
                matched = true;
            }
            i += 3;
        } else {
            if ch == p[i] {
                matched = true;
            }
            i += 1;
        }
    }
    if i < p.len() && p[i] == ']' {
        Some((if negate { !matched } else { matched }, i + 1))
    } else {
        None
    }
}

// =============================================================================
// VM Dispatch Entry Points
// =============================================================================

impl Vm {
    #[inline(never)]
    pub(crate) fn exec_jix_builtin(
        &mut self,
        bid: crate::builtins::BuiltinId,
        args: &[Value],
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        use crate::builtins::BuiltinId;
        match bid {
            BuiltinId::JixToYAML => {
                let mut ctx = 0u32;
                let sv = value_to_ser(self, args[0], &mut ctx, 0, span, source_id)?;
                let yaml = serialize_yaml_str(&sv);
                Ok(self.heap.make_str(&yaml, ctx, &self.interner))
            }
            BuiltinId::JixToYAMLDoc => {
                let mut ctx = 0u32;
                let sv = value_to_ser(self, args[0], &mut ctx, 0, span, source_id)?;
                let yaml = serialize_yaml_str(&sv);
                let doc = format!("---\n{yaml}");
                Ok(self.heap.make_str(&doc, ctx, &self.interner))
            }
            BuiltinId::JixToYAMLDocs => {
                let lid = self.expect_list(args[0], span, source_id)?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let mut ctx = 0u32;
                let mut out = String::new();
                for item in items {
                    let sv = value_to_ser(self, item, &mut ctx, 0, span, source_id)?;
                    out.push_str("---\n");
                    out.push_str(&serialize_yaml_str(&sv));
                }
                Ok(self.heap.make_str(&out, ctx, &self.interner))
            }
            BuiltinId::JixFromYAML => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let mut parser = YamlParser::new(&s);
                let mut docs = parser.parse_stream().map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromYAML error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                if docs.is_empty() {
                    return Ok(Value::null());
                }
                if docs.len() > 1 {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!(
                            "fromYAML received {} YAML documents; use builtins.jix.fromYAMLDocs for multi-document YAML streams",
                            docs.len()
                        ),
                        source_id,
                        span,
                    ));
                }
                Ok(ser_to_value(self, docs.pop().unwrap()))
            }
            BuiltinId::JixFromYAMLDocs => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let mut parser = YamlParser::new(&s);
                let docs = parser.parse_stream().map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromYAMLDocs error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                if docs.is_empty() {
                    return Ok(self.empty_list_val());
                }
                let vals: Vec<Value> = docs.into_iter().map(|d| ser_to_value(self, d)).collect();
                Ok(Value::list(self.heap.alloc_list(&vals)))
            }
            BuiltinId::JixToTOML => {
                let mut ctx = 0u32;
                let sv = value_to_ser(self, args[0], &mut ctx, 0, span, source_id)?;
                let SerVal::Map(entries) = sv else {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::TypeError,
                        "toTOML expects an attrset at the root",
                        source_id,
                        span,
                    ));
                };
                let mut out = String::new();
                write_toml_table(&mut out, &[], &entries).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("toTOML error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                Ok(self.heap.make_str(&out, ctx, &self.interner))
            }
            BuiltinId::JixToJSONPretty => {
                let mut ctx = 0u32;
                let sv = value_to_ser(self, args[0], &mut ctx, 0, span, source_id)?;
                let json = ser_to_json_value(sv);
                let s = serde_json::to_string_pretty(&json).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("toJSONPretty error: {e}"),
                        source_id,
                        span,
                    )
                })?;
                Ok(self.heap.make_str(&s, ctx, &self.interner))
            }
            BuiltinId::JixFromCSV => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let rows = parse_csv_rows(&s).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromCSV error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                if rows.len() <= 1 {
                    return Ok(self.empty_list_val());
                }
                let header_syms: Vec<_> = rows[0].iter().map(|h| self.interner.intern(h)).collect();
                let mut out = Vec::with_capacity(rows.len() - 1);
                for row in &rows[1..] {
                    let mut entries = Vec::with_capacity(header_syms.len());
                    for (idx, &hsym) in header_syms.iter().enumerate() {
                        let cell = row.get(idx).map(String::as_str).unwrap_or("");
                        entries.push(AttrEntry {
                            key: hsym,
                            value: self.heap.make_str(cell, 0, &self.interner),
                        });
                    }
                    out.push(Value::attrset(self.heap.alloc_attrset(entries)));
                }
                Ok(Value::list(self.heap.alloc_list(&out)))
            }
            BuiltinId::JixFromCSVRows => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let rows = parse_csv_rows(&s).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromCSVRows error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                if rows.is_empty() {
                    return Ok(self.empty_list_val());
                }
                let mut out = Vec::with_capacity(rows.len());
                for row in rows {
                    let vals: Vec<Value> = row
                        .iter()
                        .map(|c| self.heap.make_str(c, 0, &self.interner))
                        .collect();
                    out.push(Value::list(self.heap.alloc_list(&vals)));
                }
                Ok(Value::list(self.heap.alloc_list(&out)))
            }
            BuiltinId::JixToCSV => {
                let mut ctx = 0u32;
                let sv = value_to_ser(self, args[0], &mut ctx, 0, span, source_id)?;
                let SerVal::List(rows) = sv else {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::TypeError,
                        "toCSV expects a list of lists or a list of attrsets",
                        source_id,
                        span,
                    ));
                };
                if rows.is_empty() {
                    return Ok(self.heap.make_str("", ctx, &self.interner));
                }
                let mut out = String::new();
                if matches!(rows[0], SerVal::Map(_)) {
                    let mut cols: BTreeSet<String> = BTreeSet::new();
                    for r in &rows {
                        let SerVal::Map(m) = r else {
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::TypeError,
                                "toCSV: all rows must be attrsets when the first row is an attrset",
                                source_id,
                                span,
                            ));
                        };
                        for (k, _) in m {
                            cols.insert(k.clone());
                        }
                    }
                    let col_list: Vec<String> = cols.into_iter().collect();
                    for (i, c) in col_list.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        push_csv_field(&mut out, c);
                    }
                    out.push('\n');
                    for r in &rows {
                        if let SerVal::Map(m) = r {
                            for (i, c) in col_list.iter().enumerate() {
                                if i > 0 {
                                    out.push(',');
                                }
                                if let Some((_, v)) = m.iter().find(|(k, _)| k == c) {
                                    let cell = ser_scalar_to_csv_str(v).map_err(|msg| {
                                        EvalError::runtime(
                                            RuntimeErrorKind::TypeError,
                                            msg,
                                            source_id,
                                            span,
                                        )
                                    })?;
                                    push_csv_field(&mut out, &cell);
                                }
                            }
                            out.push('\n');
                        }
                    }
                } else {
                    for r in &rows {
                        let SerVal::List(cells) = r else {
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::TypeError,
                                "toCSV: all rows must be lists when the first row is a list",
                                source_id,
                                span,
                            ));
                        };
                        for (i, cell) in cells.iter().enumerate() {
                            if i > 0 {
                                out.push(',');
                            }
                            let cs = ser_scalar_to_csv_str(cell).map_err(|msg| {
                                EvalError::runtime(
                                    RuntimeErrorKind::TypeError,
                                    msg,
                                    source_id,
                                    span,
                                )
                            })?;
                            push_csv_field(&mut out, &cs);
                        }
                        out.push('\n');
                    }
                }
                Ok(self.heap.make_str(&out, ctx, &self.interner))
            }
            BuiltinId::JixFromINI => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let sv = parse_ini(&s).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromINI error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                Ok(ser_to_value(self, sv))
            }
            BuiltinId::JixToINI => {
                let mut ctx = 0u32;
                let sv = value_to_ser(self, args[0], &mut ctx, 0, span, source_id)?;
                let ini = serialize_ini(&sv).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("toINI error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                Ok(self.heap.make_str(&ini, ctx, &self.interner))
            }
            BuiltinId::JixFromEnv => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let sv = parse_dotenv(&s).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromEnv error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                Ok(ser_to_value(self, sv))
            }
            BuiltinId::JixToBase64 => {
                let (s, ctx) = self.expect_string_owned(args[0], span, source_id)?;
                let enc = base64_encode(s.as_bytes());
                Ok(self.heap.make_str(&enc, ctx, &self.interner))
            }
            BuiltinId::JixFromBase64 => {
                let (s, ctx) = self.expect_string_owned(args[0], span, source_id)?;
                let bytes = base64_decode(&s).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromBase64 error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                let decoded = String::from_utf8(bytes).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromBase64 produced invalid UTF-8: {e}"),
                        source_id,
                        span,
                    )
                })?;
                Ok(self.heap.make_str(&decoded, ctx, &self.interner))
            }
            BuiltinId::JixToHex => {
                let (s, ctx) = self.expect_string_owned(args[0], span, source_id)?;
                let enc = hex_encode(s.as_bytes());
                Ok(self.heap.make_str(&enc, ctx, &self.interner))
            }
            BuiltinId::JixFromHex => {
                let (s, ctx) = self.expect_string_owned(args[0], span, source_id)?;
                let bytes = hex_decode(&s).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromHex error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                let decoded = String::from_utf8(bytes).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("fromHex produced invalid UTF-8: {e}"),
                        source_id,
                        span,
                    )
                })?;
                Ok(self.heap.make_str(&decoded, ctx, &self.interner))
            }
            BuiltinId::JixUrlEncode => {
                let (s, ctx) = self.expect_string_owned(args[0], span, source_id)?;
                let enc = url_encode(&s);
                Ok(self.heap.make_str(&enc, ctx, &self.interner))
            }
            BuiltinId::JixUrlDecode => {
                let (s, ctx) = self.expect_string_owned(args[0], span, source_id)?;
                let dec = url_decode(&s).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("urlDecode error: {msg}"),
                        source_id,
                        span,
                    )
                })?;
                Ok(self.heap.make_str(&dec, ctx, &self.interner))
            }
            BuiltinId::JixDeepMerge => self.exec_jix_deep_merge(args[0], args[1], span, source_id),
            BuiltinId::JixGlobMatch => {
                let (pat, _) = self.expect_string_owned(args[0], span, source_id)?;
                let (text, _) = self.expect_string_owned(args[1], span, source_id)?;
                Ok(Value::bool(glob_match(&pat, &text)))
            }
            _ => unreachable!("unexpected non-jix builtin in exec_jix_builtin"),
        }
    }

    /// Lazy recursive attrset merge matching `nixpkgs.lib.recursiveUpdate` semantics:
    /// non-overlapping keys keep their thunks unevaluated; overlapping keys merge immediately
    /// when both are already-evaluated attrsets, short-circuit to `rv` when either is a
    /// non-attrset WHNF value, and defer via a lazy `JixDeepMerge` thunk otherwise.
    fn exec_jix_deep_merge(
        &mut self,
        lhs: Value,
        rhs: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let lv = self.force(lhs)?;
        let rv = self.force(rhs)?;
        let (Some(laid), Some(raid)) = (lv.as_attrset(), rv.as_attrset()) else {
            return Ok(rv);
        };
        let llen = self.heap.attrset_len(laid);
        let rlen = self.heap.attrset_len(raid);
        if llen == 0 {
            return Ok(rv);
        }
        if rlen == 0 {
            return Ok(lv);
        }
        let lkeys = self.heap.attrset_keys(laid).to_vec();
        let lvals = self.heap.attrset_values(laid).to_vec();
        let rkeys = self.heap.attrset_keys(raid).to_vec();
        let rvals = self.heap.attrset_values(raid).to_vec();

        let mut merged: Vec<AttrEntry> = Vec::with_capacity(llen + rlen);
        let (mut i, mut j) = (0usize, 0usize);
        let deep_merge_fn = Value::builtin(crate::builtins::BuiltinId::JixDeepMerge as u16);

        while i < llen && j < rlen {
            let lk = lkeys[i];
            let rk = rkeys[j];
            if lk == rk {
                let a = lvals[i];
                let b = rvals[j];
                let val = if a.is_thunk() || b.is_thunk() {
                    if (!b.is_thunk() && b.as_attrset().is_none())
                        || (!a.is_thunk() && a.as_attrset().is_none())
                    {
                        b
                    } else {
                        self.make_call2_thunk(deep_merge_fn, a, b, span, source_id)
                    }
                } else if a.as_attrset().is_some() && b.as_attrset().is_some() {
                    self.exec_jix_deep_merge(a, b, span, source_id)?
                } else {
                    b
                };
                merged.push(AttrEntry {
                    key: lk,
                    value: val,
                });
                i += 1;
                j += 1;
            } else if lk < rk {
                merged.push(AttrEntry {
                    key: lk,
                    value: lvals[i],
                });
                i += 1;
            } else {
                merged.push(AttrEntry {
                    key: rk,
                    value: rvals[j],
                });
                j += 1;
            }
        }
        while i < llen {
            merged.push(AttrEntry {
                key: lkeys[i],
                value: lvals[i],
            });
            i += 1;
        }
        while j < rlen {
            merged.push(AttrEntry {
                key: rkeys[j],
                value: rvals[j],
            });
            j += 1;
        }
        // `lkeys` and `rkeys` are sorted by `StringId` in `AttrSet`, so `merged` is already sorted!
        let _ = Interner::resolve;
        Ok(Value::attrset(self.heap.alloc_attrset_sorted(&merged)))
    }
}

fn ser_to_json_value(sv: SerVal) -> serde_json::Value {
    match sv {
        SerVal::Null => serde_json::Value::Null,
        SerVal::Bool(b) => serde_json::Value::Bool(b),
        SerVal::Int(i) => serde_json::Value::Number(i.into()),
        SerVal::Float(f) => serde_json::Number::from_f64(f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        SerVal::Str(s) => serde_json::Value::String(s),
        SerVal::List(items) => {
            serde_json::Value::Array(items.into_iter().map(ser_to_json_value).collect())
        }
        SerVal::Map(entries) => {
            let mut m = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                m.insert(k, ser_to_json_value(v));
            }
            serde_json::Value::Object(m)
        }
    }
}
