//! High-speed zero-dependency TOML 1.0 parser for `builtins.fromTOML` (`#![forbid(unsafe_code)]`).
//!
//! Uses a flat indexed table arena with a direct O(1) current-table cursor, zero-copy `Cow<'a, str>`
//! byte scanning for unescaped strings, and direct `StringId` -> `ValueHeap`/`WorkerHeap` conversion
//! (avoiding `serde_json::Value` / `BTreeMap` / `String` intermediate allocations on multi-MB
//! manifests like `oxalica`'s `channel-rust-nightly.toml`).

use std::borrow::Cow;

use jix_arena::{FxHashMap, Interner, StringId};
use jix_value::{AttrEntry, Value, ValueHeap, WorkerHeap};
use serde_json::{Map, Number, Value as JsonValue};

/// Parse a TOML document directly into a `ValueHeap` Nix attrset (zero `serde_json` overhead).
pub fn parse_toml_to_value(
    input: &str,
    heap: &mut ValueHeap,
    interner: &Interner,
) -> Result<Value, String> {
    let arena = DirectTomlParser::new(input, interner).parse_document()?;
    Ok(arena.materialize_main(0, heap, interner))
}

/// Parse a TOML document directly into a `WorkerHeap` Nix attrset (zero `serde_json` overhead).
pub fn parse_toml_to_worker_value(
    input: &str,
    heap: &WorkerHeap<'_>,
    interner: &Interner,
) -> Result<Value, String> {
    let arena = DirectTomlParser::new(input, interner).parse_document()?;
    Ok(arena.materialize_worker(0, heap, interner))
}

/// Parse a TOML document into a `serde_json::Value::Object` (used by tests & tooling).
pub fn parse_toml(input: &str) -> Result<JsonValue, String> {
    let interner = Interner::new();
    let arena = DirectTomlParser::new(input, &interner).parse_document()?;
    Ok(arena.to_json_table(0, &interner))
}

enum TomlVal<'a> {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Cow<'a, str>),
    Array(u32),
    Table(u32),
}

struct TomlTable<'a> {
    entries: Vec<(StringId, TomlVal<'a>)>,
    /// Lazily populated hash index once a table exceeds 16 entries for O(1) key lookup.
    index: Option<FxHashMap<StringId, usize>>,
}

impl<'a> TomlTable<'a> {
    #[inline]
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: None,
        }
    }

    #[inline]
    fn find_idx(&self, key: StringId) -> Option<usize> {
        if let Some(ref map) = self.index {
            map.get(&key).copied()
        } else {
            self.entries.iter().position(|(k, _)| *k == key)
        }
    }

    #[inline]
    fn insert(&mut self, key: StringId, val: TomlVal<'a>) -> usize {
        if let Some(idx) = self.find_idx(key) {
            self.entries[idx].1 = val;
            return idx;
        }
        let idx = self.entries.len();
        self.entries.push((key, val));
        if let Some(ref mut map) = self.index {
            map.insert(key, idx);
        } else if self.entries.len() > 16 {
            let mut map = FxHashMap::default();
            map.reserve(self.entries.len() * 2);
            for (i, (k, _)) in self.entries.iter().enumerate() {
                map.insert(*k, i);
            }
            self.index = Some(map);
        }
        idx
    }
}

struct TomlArena<'a> {
    tables: Vec<TomlTable<'a>>,
    arrays: Vec<Vec<TomlVal<'a>>>,
}

impl<'a> TomlArena<'a> {
    fn new() -> Self {
        let mut tables = Vec::with_capacity(64);
        tables.push(TomlTable::new());
        Self {
            tables,
            arrays: Vec::with_capacity(32),
        }
    }

    #[inline]
    fn alloc_table(&mut self) -> u32 {
        let id = self.tables.len() as u32;
        self.tables.push(TomlTable::new());
        id
    }

    #[inline]
    fn alloc_array(&mut self, items: Vec<TomlVal<'a>>) -> u32 {
        let id = self.arrays.len() as u32;
        self.arrays.push(items);
        id
    }

    fn ensure_table(&mut self, root: u32, keys: &[StringId]) -> Result<u32, String> {
        let mut cur = root;
        for &k in keys {
            if let Some(idx) = self.tables[cur as usize].find_idx(k) {
                cur = match self.tables[cur as usize].entries[idx].1 {
                    TomlVal::Table(tid) => tid,
                    TomlVal::Array(aid) => match self.arrays[aid as usize].last() {
                        Some(&TomlVal::Table(tid)) => tid,
                        _ => return Err("TOML key conflicts with non-table".to_owned()),
                    },
                    _ => return Err("TOML key conflicts with scalar".to_owned()),
                };
            } else {
                let tid = self.alloc_table();
                self.tables[cur as usize].insert(k, TomlVal::Table(tid));
                cur = tid;
            }
        }
        Ok(cur)
    }

    fn ensure_array_table(&mut self, root: u32, keys: &[StringId]) -> Result<u32, String> {
        let (&last, prefix) = keys
            .split_last()
            .ok_or_else(|| "empty TOML array-of-tables key".to_owned())?;
        let parent = self.ensure_table(root, prefix)?;
        if let Some(idx) = self.tables[parent as usize].find_idx(last) {
            match self.tables[parent as usize].entries[idx].1 {
                TomlVal::Array(aid) => {
                    let tid = self.alloc_table();
                    self.arrays[aid as usize].push(TomlVal::Table(tid));
                    Ok(tid)
                }
                _ => Err("TOML array-of-tables conflicts with non-array".to_owned()),
            }
        } else {
            let tid = self.alloc_table();
            let aid = self.alloc_array(vec![TomlVal::Table(tid)]);
            self.tables[parent as usize].insert(last, TomlVal::Array(aid));
            Ok(tid)
        }
    }

    fn insert_nested(
        &mut self,
        target: u32,
        keys: &[StringId],
        val: TomlVal<'a>,
    ) -> Result<(), String> {
        let (&last, prefix) = keys
            .split_last()
            .ok_or_else(|| "empty TOML key".to_owned())?;
        let mut cur = target;
        for &k in prefix {
            if let Some(idx) = self.tables[cur as usize].find_idx(k) {
                cur = match self.tables[cur as usize].entries[idx].1 {
                    TomlVal::Table(tid) => tid,
                    _ => return Err("TOML key is not a table".to_owned()),
                };
            } else {
                let tid = self.alloc_table();
                self.tables[cur as usize].insert(k, TomlVal::Table(tid));
                cur = tid;
            }
        }
        self.tables[cur as usize].insert(last, val);
        Ok(())
    }

    fn materialize_main(&self, tid: u32, heap: &mut ValueHeap, interner: &Interner) -> Value {
        let tbl = &self.tables[tid as usize];
        let mut entries = Vec::with_capacity(tbl.entries.len());
        for (k, v) in &tbl.entries {
            entries.push(AttrEntry {
                key: *k,
                value: self.materialize_val_main(v, heap, interner),
            });
        }
        Value::attrset(heap.alloc_attrset(entries))
    }

    fn materialize_val_main(
        &self,
        val: &TomlVal<'a>,
        heap: &mut ValueHeap,
        interner: &Interner,
    ) -> Value {
        match val {
            TomlVal::Bool(b) => Value::bool(*b),
            TomlVal::Int(n) => heap.make_int(*n),
            TomlVal::Float(f) => Value::float(*f),
            TomlVal::Str(s) => heap.make_str(s.as_ref(), 0, interner),
            TomlVal::Table(tid) => self.materialize_main(*tid, heap, interner),
            TomlVal::Array(aid) => {
                let arr = &self.arrays[*aid as usize];
                let mut vals = Vec::with_capacity(arr.len());
                for item in arr {
                    vals.push(self.materialize_val_main(item, heap, interner));
                }
                Value::list(heap.alloc_list(&vals))
            }
        }
    }

    fn materialize_worker(&self, tid: u32, heap: &WorkerHeap<'_>, interner: &Interner) -> Value {
        let tbl = &self.tables[tid as usize];
        let mut entries = Vec::with_capacity(tbl.entries.len());
        for (k, v) in &tbl.entries {
            entries.push(AttrEntry {
                key: *k,
                value: self.materialize_val_worker(v, heap, interner),
            });
        }
        Value::attrset(heap.alloc_attrset(entries))
    }

    fn materialize_val_worker(
        &self,
        val: &TomlVal<'a>,
        heap: &WorkerHeap<'_>,
        interner: &Interner,
    ) -> Value {
        match val {
            TomlVal::Bool(b) => Value::bool(*b),
            TomlVal::Int(n) => heap.make_int(*n),
            TomlVal::Float(f) => Value::float(*f),
            TomlVal::Str(s) => heap.make_str(s.as_ref(), 0, interner),
            TomlVal::Table(tid) => self.materialize_worker(*tid, heap, interner),
            TomlVal::Array(aid) => {
                let arr = &self.arrays[*aid as usize];
                let mut vals = Vec::with_capacity(arr.len());
                for item in arr {
                    vals.push(self.materialize_val_worker(item, heap, interner));
                }
                Value::list(heap.alloc_list(&vals))
            }
        }
    }

    fn to_json_table(&self, tid: u32, interner: &Interner) -> JsonValue {
        let tbl = &self.tables[tid as usize];
        let mut map = Map::new();
        for (k, v) in &tbl.entries {
            map.insert(
                interner.resolve(*k).to_owned(),
                self.to_json_val(v, interner),
            );
        }
        JsonValue::Object(map)
    }

    fn to_json_val(&self, val: &TomlVal<'a>, interner: &Interner) -> JsonValue {
        match val {
            TomlVal::Bool(b) => JsonValue::Bool(*b),
            TomlVal::Int(n) => JsonValue::Number((*n).into()),
            TomlVal::Float(f) => Number::from_f64(*f)
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
            TomlVal::Str(s) => JsonValue::String(s.as_ref().to_owned()),
            TomlVal::Table(tid) => self.to_json_table(*tid, interner),
            TomlVal::Array(aid) => JsonValue::Array(
                self.arrays[*aid as usize]
                    .iter()
                    .map(|v| self.to_json_val(v, interner))
                    .collect(),
            ),
        }
    }
}

struct DirectTomlParser<'a, 'i> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    interner: &'i Interner,
    key_cache: FxHashMap<&'a str, StringId>,
    key_scratch: Vec<StringId>,
    arena: TomlArena<'a>,
}

impl<'a, 'i> DirectTomlParser<'a, 'i> {
    fn new(src: &'a str, interner: &'i Interner) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            interner,
            key_cache: FxHashMap::default(),
            key_scratch: Vec::with_capacity(8),
            arena: TomlArena::new(),
        }
    }

    #[inline(always)]
    fn intern_key(&mut self, s: Cow<'a, str>) -> StringId {
        match s {
            Cow::Borrowed(b) => {
                if let Some(&id) = self.key_cache.get(b) {
                    return id;
                }
                let id = self.interner.intern(b);
                self.key_cache.insert(b, id);
                id
            }
            Cow::Owned(o) => self.interner.intern(&o),
        }
    }

    #[inline(always)]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline(always)]
    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    #[inline(always)]
    fn skip_ws_inline(&mut self) {
        let bytes = self.bytes;
        let mut p = self.pos;
        while p < bytes.len() && matches!(bytes[p], b' ' | b'\t') {
            p += 1;
        }
        self.pos = p;
    }

    #[inline]
    fn skip_ws_and_comments(&mut self) {
        let bytes = self.bytes;
        let mut p = self.pos;
        while p < bytes.len() {
            match bytes[p] {
                b' ' | b'\t' | b'\r' | b'\n' => p += 1,
                b'#' => {
                    p += 1;
                    while p < bytes.len() && bytes[p] != b'\n' {
                        p += 1;
                    }
                    if p < bytes.len() {
                        p += 1;
                    }
                }
                _ => break,
            }
        }
        self.pos = p;
    }

    #[inline]
    fn expect_eol_or_eof(&mut self) -> Result<(), String> {
        self.skip_ws_inline();
        match self.peek() {
            None => Ok(()),
            Some(b'\n' | b'\r') => {
                while matches!(self.peek(), Some(b'\r' | b'\n')) {
                    self.pos += 1;
                }
                Ok(())
            }
            Some(b'#') => {
                while let Some(b) = self.peek() {
                    self.pos += 1;
                    if b == b'\n' {
                        break;
                    }
                }
                Ok(())
            }
            Some(other) => Err(format!(
                "unexpected character '{}' at end of TOML line",
                other as char
            )),
        }
    }

    fn parse_document(mut self) -> Result<TomlArena<'a>, String> {
        let mut cur_table: u32 = 0;

        loop {
            self.skip_ws_and_comments();
            let Some(b) = self.peek() else {
                break;
            };
            if b == b'[' {
                self.pos += 1;
                if self.peek() == Some(b'[') {
                    self.pos += 1;
                    let mut keys = std::mem::take(&mut self.key_scratch);
                    self.parse_key_path_into(&mut keys)?;
                    self.skip_ws_inline();
                    if self.bump() != Some(b']') || self.bump() != Some(b']') {
                        return Err("expected ']]' closing TOML array-of-tables header".to_owned());
                    }
                    self.expect_eol_or_eof()?;
                    cur_table = self.arena.ensure_array_table(0, &keys)?;
                    self.key_scratch = keys;
                } else {
                    let mut keys = std::mem::take(&mut self.key_scratch);
                    self.parse_key_path_into(&mut keys)?;
                    self.skip_ws_inline();
                    if self.bump() != Some(b']') {
                        return Err("expected ']' closing TOML table header".to_owned());
                    }
                    self.expect_eol_or_eof()?;
                    cur_table = self.arena.ensure_table(0, &keys)?;
                    self.key_scratch = keys;
                }
            } else {
                let mut keys = std::mem::take(&mut self.key_scratch);
                self.parse_key_path_into(&mut keys)?;
                self.skip_ws_inline();
                if self.bump() != Some(b'=') {
                    return Err("expected '=' in TOML key-value pair".to_owned());
                }
                self.skip_ws_inline();
                let val = self.parse_value()?;
                self.expect_eol_or_eof()?;
                if keys.len() == 1 {
                    self.arena.tables[cur_table as usize].insert(keys[0], val);
                } else {
                    self.arena.insert_nested(cur_table, &keys, val)?;
                }
                self.key_scratch = keys;
            }
        }
        Ok(self.arena)
    }

    fn parse_key_path_into(&mut self, out: &mut Vec<StringId>) -> Result<(), String> {
        out.clear();
        loop {
            self.skip_ws_inline();
            let k = self.parse_single_key()?;
            let sid = self.intern_key(k);
            out.push(sid);
            self.skip_ws_inline();
            if self.peek() == Some(b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    #[inline]
    fn parse_single_key(&mut self) -> Result<Cow<'a, str>, String> {
        match self.peek() {
            Some(b'"') => self.parse_basic_string(),
            Some(b'\'') => self.parse_literal_string(),
            Some(_) => {
                let start = self.pos;
                let bytes = self.bytes;
                let mut p = start;
                while p < bytes.len() {
                    let b = bytes[p];
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                        p += 1;
                    } else {
                        break;
                    }
                }
                self.pos = p;
                if p == start {
                    return Err("expected TOML key".to_owned());
                }
                Ok(Cow::Borrowed(&self.src[start..p]))
            }
            None => Err("unexpected EOF while parsing TOML key".to_owned()),
        }
    }

    fn parse_value(&mut self) -> Result<TomlVal<'a>, String> {
        self.skip_ws_inline();
        match self.peek() {
            Some(b'"') => {
                if self.bytes[self.pos..].starts_with(b"\"\"\"") {
                    self.parse_multiline_basic_string().map(TomlVal::Str)
                } else {
                    self.parse_basic_string().map(TomlVal::Str)
                }
            }
            Some(b'\'') => {
                if self.bytes[self.pos..].starts_with(b"'''") {
                    self.parse_multiline_literal_string().map(TomlVal::Str)
                } else {
                    self.parse_literal_string().map(TomlVal::Str)
                }
            }
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_inline_table(),
            Some(_) => self.parse_primitive(),
            None => Err("unexpected EOF while parsing TOML value".to_owned()),
        }
    }

    /// Zero-copy fast path for basic strings without backslashes (99.9% of TOML strings).
    #[inline]
    fn parse_basic_string(&mut self) -> Result<Cow<'a, str>, String> {
        if self.bump() != Some(b'"') {
            return Err("expected '\"'".to_owned());
        }
        let start = self.pos;
        let bytes = self.bytes;
        let mut p = start;
        while p < bytes.len() {
            let b = bytes[p];
            if b == b'"' {
                self.pos = p + 1;
                return Ok(Cow::Borrowed(&self.src[start..p]));
            }
            if b == b'\\' {
                let mut out = String::with_capacity((p - start) + 16);
                out.push_str(&self.src[start..p]);
                self.pos = p + 1;
                out.push(self.parse_escape()?);
                return self.finish_escaped_basic_string(out);
            }
            p += 1;
        }
        Err("unterminated TOML string".to_owned())
    }

    #[cold]
    fn finish_escaped_basic_string(&mut self, mut out: String) -> Result<Cow<'a, str>, String> {
        let bytes = self.bytes;
        loop {
            let seg_start = self.pos;
            while self.pos < bytes.len() {
                let b = bytes[self.pos];
                if b == b'"' {
                    out.push_str(&self.src[seg_start..self.pos]);
                    self.pos += 1;
                    return Ok(Cow::Owned(out));
                }
                if b == b'\\' {
                    out.push_str(&self.src[seg_start..self.pos]);
                    self.pos += 1;
                    out.push(self.parse_escape()?);
                    break;
                }
                self.pos += 1;
            }
            if self.pos >= bytes.len() {
                return Err("unterminated TOML string".to_owned());
            }
        }
    }

    fn parse_multiline_basic_string(&mut self) -> Result<Cow<'a, str>, String> {
        self.pos += 3;
        if self.peek() == Some(b'\r') {
            self.pos += 1;
        }
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        }
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            if self.bytes[self.pos..].starts_with(b"\"\"\"") {
                self.pos += 3;
                return Ok(Cow::Owned(out));
            }
            if self.peek() == Some(b'\\') {
                self.pos += 1;
                if matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                    while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                        self.pos += 1;
                    }
                } else {
                    out.push(self.parse_escape()?);
                }
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap();
                self.pos += ch.len_utf8();
                out.push(ch);
            }
        }
        Err("unterminated TOML multiline string".to_owned())
    }

    #[inline]
    fn parse_literal_string(&mut self) -> Result<Cow<'a, str>, String> {
        if self.bump() != Some(b'\'') {
            return Err("expected '\''".to_owned());
        }
        let start = self.pos;
        let bytes = self.bytes;
        let mut p = start;
        while p < bytes.len() {
            if bytes[p] == b'\'' {
                self.pos = p + 1;
                return Ok(Cow::Borrowed(&self.src[start..p]));
            }
            p += 1;
        }
        Err("unterminated TOML literal string".to_owned())
    }

    fn parse_multiline_literal_string(&mut self) -> Result<Cow<'a, str>, String> {
        self.pos += 3;
        if self.peek() == Some(b'\r') {
            self.pos += 1;
        }
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        }
        let start = self.pos;
        while self.pos < self.bytes.len() {
            if self.bytes[self.pos..].starts_with(b"'''") {
                let s = &self.src[start..self.pos];
                self.pos += 3;
                return Ok(Cow::Borrowed(s));
            }
            self.pos += 1;
        }
        Err("unterminated TOML multiline literal string".to_owned())
    }

    fn parse_escape(&mut self) -> Result<char, String> {
        match self.bump() {
            Some(b'b') => Ok('\u{0008}'),
            Some(b't') => Ok('\t'),
            Some(b'n') => Ok('\n'),
            Some(b'f') => Ok('\u{000c}'),
            Some(b'r') => Ok('\r'),
            Some(b'"') => Ok('"'),
            Some(b'\\') => Ok('\\'),
            Some(b'u') => self.parse_unicode_escape(4),
            Some(b'U') => self.parse_unicode_escape(8),
            Some(other) => Err(format!("invalid TOML escape '\\{}'", other as char)),
            None => Err("unexpected EOF in TOML escape".to_owned()),
        }
    }

    fn parse_unicode_escape(&mut self, digits: usize) -> Result<char, String> {
        let end = self.pos + digits;
        let hex = self
            .src
            .get(self.pos..end)
            .ok_or_else(|| "truncated unicode escape in TOML".to_owned())?;
        self.pos = end;
        let code =
            u32::from_str_radix(hex, 16).map_err(|_| format!("invalid unicode escape '{hex}'"))?;
        char::from_u32(code).ok_or_else(|| format!("invalid unicode scalar '{hex}'"))
    }

    fn parse_array(&mut self) -> Result<TomlVal<'a>, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(TomlVal::Array(self.arena.alloc_array(items)));
            }
            items.push(self.parse_value()?);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(TomlVal::Array(self.arena.alloc_array(items)));
                }
                _ => return Err("expected ',' or ']' in TOML array".to_owned()),
            }
        }
    }

    fn parse_inline_table(&mut self) -> Result<TomlVal<'a>, String> {
        self.pos += 1; // '{'
        let tid = self.arena.alloc_table();
        self.skip_ws_inline();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(TomlVal::Table(tid));
        }
        let mut keys = Vec::with_capacity(4);
        loop {
            self.skip_ws_inline();
            self.parse_key_path_into(&mut keys)?;
            self.skip_ws_inline();
            if self.bump() != Some(b'=') {
                return Err("expected '=' in TOML inline table".to_owned());
            }
            self.skip_ws_inline();
            let val = self.parse_value()?;
            if keys.len() == 1 {
                self.arena.tables[tid as usize].insert(keys[0], val);
            } else {
                self.arena.insert_nested(tid, &keys, val)?;
            }
            self.skip_ws_inline();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(TomlVal::Table(tid));
                }
                _ => return Err("expected ',' or '}' in TOML inline table".to_owned()),
            }
        }
    }

    fn parse_primitive(&mut self) -> Result<TomlVal<'a>, String> {
        let start = self.pos;
        let bytes = self.bytes;
        let mut p = start;
        while p < bytes.len() {
            if matches!(
                bytes[p],
                b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'#'
            ) {
                break;
            }
            p += 1;
        }
        self.pos = p;
        let raw = &self.src[start..p];
        if raw == "true" {
            return Ok(TomlVal::Bool(true));
        }
        if raw == "false" {
            return Ok(TomlVal::Bool(false));
        }
        let cleaned: Cow<'a, str> = if raw.contains('_') {
            Cow::Owned(raw.replace('_', ""))
        } else {
            Cow::Borrowed(raw)
        };
        let cs = cleaned.as_ref();
        if let Some(hex) = cs.strip_prefix("0x") {
            let n = i64::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid TOML hex int '{raw}'"))?;
            return Ok(TomlVal::Int(n));
        }
        if let Some(oct) = cs.strip_prefix("0o") {
            let n = i64::from_str_radix(oct, 8)
                .map_err(|_| format!("invalid TOML octal int '{raw}'"))?;
            return Ok(TomlVal::Int(n));
        }
        if let Some(bin) = cs.strip_prefix("0b") {
            let n = i64::from_str_radix(bin, 2)
                .map_err(|_| format!("invalid TOML binary int '{raw}'"))?;
            return Ok(TomlVal::Int(n));
        }
        if let Ok(n) = cs.parse::<i64>() {
            return Ok(TomlVal::Int(n));
        }
        let digits_part = cs
            .strip_prefix('+')
            .or_else(|| cs.strip_prefix('-'))
            .unwrap_or(cs);
        if !digits_part.is_empty() && digits_part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("TOML integer out of 64-bit signed range: '{raw}'"));
        }
        if let Ok(f) = cs.parse::<f64>()
            && f.is_finite()
        {
            return Ok(TomlVal::Float(f));
        }
        // TOML dates/datetimes fall back cleanly to strings in Nix `fromTOML`
        Ok(TomlVal::Str(Cow::Borrowed(raw)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cargo_like_toml() {
        let src = r#"
            # comment
            [package]
            name = "jix"
            version = "0.1.0"
            edition = 2024
            publish = false

            [[bin]]
            name = "jix"
            path = "src/main.rs"

            [dependencies]
            foo = { version = "1.0", features = ["a", "b"] }
        "#;
        let v = parse_toml(src).unwrap();
        assert_eq!(v["package"]["name"], "jix");
        assert_eq!(v["package"]["edition"], 2024);
        assert_eq!(v["package"]["publish"], false);
        assert_eq!(v["bin"][0]["name"], "jix");
        assert_eq!(v["dependencies"]["foo"]["features"][1], "b");
    }
}
