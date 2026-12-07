use std::collections::BTreeSet;
use std::fmt::Write;

use jix_syntax::Span;
use jix_value::{AttrEntry, Value, ValueTag};

use crate::error::{EvalError, RuntimeErrorKind};
use crate::source::SourceId;
use crate::vm::Vm;

/// Format a Nix value matching `nix-instantiate --eval` (or `--strict` if `strict = true`).
pub fn format_nix_value(vm: &mut Vm, val: Value, strict: bool) -> Result<String, EvalError> {
    let mut out = String::new();
    let mut visited_sets = BTreeSet::new();
    let mut visited_lists = BTreeSet::new();
    format_nix_rec(
        vm,
        val,
        strict,
        &mut visited_sets,
        &mut visited_lists,
        &mut out,
    )?;
    Ok(out)
}

fn format_nix_rec(
    vm: &mut Vm,
    val: Value,
    strict: bool,
    visited_sets: &mut BTreeSet<u32>,
    visited_lists: &mut BTreeSet<u32>,
    out: &mut String,
) -> Result<(), EvalError> {
    let val = if strict {
        vm.force(val)?
    } else if val.is_thunk() {
        out.push_str("<CODE>");
        return Ok(());
    } else {
        val
    };

    match val.tag() {
        ValueTag::Null => out.push_str("null"),
        ValueTag::Bool => out.push_str(if val.as_bool().unwrap() {
            "true"
        } else {
            "false"
        }),
        ValueTag::Int => {
            let _ = write!(out, "{}", vm.heap.get_int(val).unwrap());
        }
        ValueTag::Float => {
            let f = val.as_float().unwrap();
            format_nix_float(f, out);
        }
        ValueTag::String => {
            let (sid, _) = vm.heap.get_string(val).unwrap();
            let s = vm.interner.resolve(sid).to_owned();
            escape_nix_string(&s, out);
        }
        ValueTag::Path => {
            let pid = val.as_path().unwrap();
            out.push_str(vm.heap.path(pid));
        }
        ValueTag::List => {
            let lid = val.as_list().unwrap();
            if !visited_lists.insert(lid.0) {
                out.push_str("«repeated»");
                return Ok(());
            }
            let items: Vec<Value> = vm.heap.list(lid).to_vec();
            out.push('[');
            for item in items {
                out.push(' ');
                format_nix_rec(vm, item, strict, visited_sets, visited_lists, out)?;
            }
            out.push_str(" ]");
            visited_lists.remove(&lid.0);
        }
        ValueTag::AttrSet => {
            let aid = val.as_attrset().unwrap();
            if !visited_sets.insert(aid.0) {
                out.push_str("«repeated»");
                return Ok(());
            }
            let mut pairs: Vec<(String, Value)> = vm
                .heap
                .attrset_keys(aid)
                .iter()
                .zip(vm.heap.attrset_values(aid).iter())
                .map(|(&k, &v)| (vm.interner.resolve(k).to_owned(), v))
                .collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));

            out.push('{');
            for (k, v) in pairs {
                out.push(' ');
                format_attr_name(&k, out);
                out.push_str(" = ");
                format_nix_rec(vm, v, strict, visited_sets, visited_lists, out)?;
                out.push(';');
            }
            out.push_str(" }");
            visited_sets.remove(&aid.0);
        }
        ValueTag::Closure => out.push_str("<LAMBDA>"),
        ValueTag::Builtin => {
            if val.as_builtin().unwrap().1.is_some() {
                out.push_str("<PRIMOP-APP>");
            } else {
                out.push_str("<PRIMOP>");
            }
        }
        ValueTag::Thunk => out.push_str("<CODE>"),
    }
    Ok(())
}

fn format_nix_float(f: f64, out: &mut String) {
    // Match Nix / C++ `std::ostream` (`%.6g`) float formatting.
    if f.is_nan() {
        out.push_str("nan");
        return;
    }
    if f.is_infinite() {
        if f.is_sign_negative() {
            out.push_str("-inf");
        } else {
            out.push_str("inf");
        }
        return;
    }
    if f == 0.0 {
        if f.is_sign_negative() {
            out.push_str("-0");
        } else {
            out.push('0');
        }
        return;
    }
    let sign = if f.is_sign_negative() { "-" } else { "" };
    let abs = f.abs();
    let sci = format!("{abs:.5e}");
    let (mantissa, exp_str) = sci.split_once('e').unwrap();
    let exp: i32 = exp_str.parse().unwrap();
    if !(-4..6).contains(&exp) {
        let trimmed = mantissa.trim_end_matches('0').trim_end_matches('.');
        let exp_sign = if exp < 0 { '-' } else { '+' };
        let _ = write!(out, "{sign}{trimmed}e{exp_sign}{:02}", exp.unsigned_abs());
    } else {
        let prec = (5 - exp).max(0) as usize;
        let fixed = format!("{abs:.prec$}");
        let trimmed = if fixed.contains('.') {
            fixed.trim_end_matches('0').trim_end_matches('.')
        } else {
            &fixed
        };
        let _ = write!(out, "{sign}{trimmed}");
    }
}

pub fn escape_nix_string(s: &str, out: &mut String) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = s[i..].chars().next().unwrap();
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '$' if bytes.get(i + 1) == Some(&b'{') => out.push_str("\\$"),
            c => out.push(c),
        }
        i += ch.len_utf8();
    }
    out.push('"');
}

fn format_attr_name(name: &str, out: &mut String) {
    if is_valid_unquoted_ident(name) {
        out.push_str(name);
    } else {
        escape_nix_string(name, out);
    }
}

fn is_valid_unquoted_ident(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if matches!(
        s,
        "assert" | "else" | "if" | "in" | "inherit" | "let" | "rec" | "then" | "with"
    ) {
        return false;
    }
    let bytes = s.as_bytes();
    if !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\'' | b'-'))
}

/// Serialize a Nix `Value` into Nix's canonical `builtins.toXML` representation.
pub fn value_to_xml(
    vm: &mut Vm,
    val: Value,
    _span: Span,
    _source_id: SourceId,
) -> Result<(String, u32), EvalError> {
    let mut out = String::from("<?xml version='1.0' encoding='utf-8'?>\n<expr>\n");
    let mut ctx = 0u32;
    write_xml_value(vm, val, 1, &mut ctx, &mut out)?;
    out.push_str("</expr>\n");
    Ok((out, ctx))
}

fn xml_escape_attr(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '\n' => out.push_str("&#xA;"),
            '\r' => out.push_str("&#xD;"),
            '\t' => out.push_str("&#x9;"),
            c => out.push(c),
        }
    }
}

fn write_xml_value(
    vm: &mut Vm,
    val: Value,
    indent: usize,
    ctx: &mut u32,
    out: &mut String,
) -> Result<(), EvalError> {
    let val = vm.force(val)?;
    for _ in 0..(indent * 2) {
        out.push(' ');
    }
    match val.tag() {
        ValueTag::Null => out.push_str("<null />\n"),
        ValueTag::Bool => {
            let b = if val.as_bool().unwrap() {
                "true"
            } else {
                "false"
            };
            let _ = writeln!(out, "<bool value=\"{b}\" />");
        }
        ValueTag::Int => {
            let _ = writeln!(out, "<int value=\"{}\" />", vm.heap.get_int(val).unwrap());
        }
        ValueTag::Float => {
            out.push_str("<float value=\"");
            format_nix_float(val.as_float().unwrap(), out);
            out.push_str("\" />\n");
        }
        ValueTag::String => {
            let (sid, sctx) = vm.heap.get_string(val).unwrap();
            *ctx = vm.heap.contexts.merge(*ctx, sctx);
            let s = vm.interner.resolve(sid).to_owned();
            out.push_str("<string value=\"");
            xml_escape_attr(&s, out);
            out.push_str("\" />\n");
        }
        ValueTag::Path => {
            let pid = val.as_path().unwrap();
            let p = vm.heap.path(pid).to_owned();
            out.push_str("<path value=\"");
            xml_escape_attr(&p, out);
            out.push_str("\" />\n");
        }
        ValueTag::List => {
            let lid = val.as_list().unwrap();
            let items: Vec<Value> = vm.heap.list(lid).to_vec();
            if items.is_empty() {
                out.push_str("<list />\n");
            } else {
                out.push_str("<list>\n");
                for item in items {
                    write_xml_value(vm, item, indent + 1, ctx, out)?;
                }
                for _ in 0..(indent * 2) {
                    out.push(' ');
                }
                out.push_str("</list>\n");
            }
        }
        ValueTag::AttrSet => {
            let aid = val.as_attrset().unwrap();
            let mut pairs: Vec<(String, Value)> = vm
                .heap
                .attrset_keys(aid)
                .iter()
                .zip(vm.heap.attrset_values(aid).iter())
                .map(|(&k, &v)| (vm.interner.resolve(k).to_owned(), v))
                .collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            if pairs.is_empty() {
                out.push_str("<attrs />\n");
            } else {
                out.push_str("<attrs>\n");
                for (k, v) in pairs {
                    for _ in 0..((indent + 1) * 2) {
                        out.push(' ');
                    }
                    out.push_str("<attr name=\"");
                    xml_escape_attr(&k, out);
                    out.push_str("\">\n");
                    write_xml_value(vm, v, indent + 2, ctx, out)?;
                    for _ in 0..((indent + 1) * 2) {
                        out.push(' ');
                    }
                    out.push_str("</attr>\n");
                }
                for _ in 0..(indent * 2) {
                    out.push(' ');
                }
                out.push_str("</attrs>\n");
            }
        }
        ValueTag::Closure | ValueTag::Builtin => out.push_str("<unevaluated />\n"),
        ValueTag::Thunk => unreachable!("forced above"),
    }
    Ok(())
}

/// Convert a Nix `Value` to a `serde_json::Value` (plus accumulated string context ID).
pub fn value_to_json(
    vm: &mut Vm,
    val: Value,
    span: Span,
    source_id: SourceId,
) -> Result<(serde_json::Value, u32), EvalError> {
    let val = vm.force(val)?;
    match val.tag() {
        ValueTag::Null => Ok((serde_json::Value::Null, 0)),
        ValueTag::Bool => Ok((serde_json::Value::Bool(val.as_bool().unwrap()), 0)),
        ValueTag::Int => Ok((
            serde_json::Value::Number(vm.heap.get_int(val).unwrap().into()),
            0,
        )),
        ValueTag::Float => {
            let f = val.as_float().unwrap();
            let num = serde_json::Number::from_f64(f).ok_or_else(|| {
                EvalError::runtime(
                    RuntimeErrorKind::TypeError,
                    "cannot serialize NaN or infinity to JSON",
                    source_id,
                    span,
                )
            })?;
            Ok((serde_json::Value::Number(num), 0))
        }
        ValueTag::String => {
            let (sid, ctx) = vm.heap.get_string(val).unwrap();
            Ok((
                serde_json::Value::String(vm.interner.resolve(sid).to_owned()),
                ctx,
            ))
        }
        ValueTag::Path => {
            let (s, ctx) = vm.coerce_to_string(val, false, span, source_id)?;
            Ok((serde_json::Value::String(s), ctx))
        }
        ValueTag::List => {
            let lid = val.as_list().unwrap();
            let items: Vec<Value> = vm.heap.list(lid).to_vec();
            let mut arr = Vec::with_capacity(items.len());
            let mut ctx = 0u32;
            for item in items {
                let (jv, c) = value_to_json(vm, item, span, source_id)?;
                arr.push(jv);
                ctx = vm.heap.contexts.merge(ctx, c);
            }
            Ok((serde_json::Value::Array(arr), ctx))
        }
        ValueTag::AttrSet => {
            let aid = val.as_attrset().unwrap();
            let out_path_sym = vm.interner.intern("outPath");
            let to_string_sym = vm.interner.intern("__toString");
            if vm.heap.attrset_get(aid, out_path_sym).is_some()
                || vm.heap.attrset_get(aid, to_string_sym).is_some()
            {
                let (s, ctx) = vm.coerce_to_string(val, false, span, source_id)?;
                return Ok((serde_json::Value::String(s), ctx));
            }

            let mut pairs: Vec<(String, Value)> = vm
                .heap
                .attrset_keys(aid)
                .iter()
                .zip(vm.heap.attrset_values(aid).iter())
                .map(|(&k, &v)| (vm.interner.resolve(k).to_owned(), v))
                .collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));

            let mut map = serde_json::Map::with_capacity(pairs.len());
            let mut ctx = 0u32;
            for (k, v) in pairs {
                let (jv, c) = value_to_json(vm, v, span, source_id)?;
                map.insert(k, jv);
                ctx = vm.heap.contexts.merge(ctx, c);
            }
            Ok((serde_json::Value::Object(map), ctx))
        }
        ValueTag::Closure | ValueTag::Builtin => Err(EvalError::runtime(
            RuntimeErrorKind::TypeError,
            "cannot convert a function to JSON",
            source_id,
            span,
        )),
        ValueTag::Thunk => unreachable!("forced above"),
    }
}

/// Convert a parsed `serde_json::Value` into a Nix `Value`.
pub fn json_to_value(vm: &mut Vm, jv: &serde_json::Value) -> Value {
    match jv {
        serde_json::Value::Null => Value::null(),
        serde_json::Value::Bool(b) => Value::bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                vm.heap.make_int(i)
            } else {
                Value::float(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => {
            let sid = vm.interner.intern(s);
            Value::string_plain(sid)
        }
        serde_json::Value::Array(arr) => {
            let vals: Vec<Value> = arr.iter().map(|v| json_to_value(vm, v)).collect();
            Value::list(vm.heap.alloc_list(&vals))
        }
        serde_json::Value::Object(map) => {
            let mut entries = Vec::with_capacity(map.len());
            for (k, v) in map {
                let key = vm.interner.intern(k);
                let value = json_to_value(vm, v);
                entries.push(AttrEntry { key, value });
            }
            Value::attrset(vm.heap.alloc_attrset(entries))
        }
    }
}
