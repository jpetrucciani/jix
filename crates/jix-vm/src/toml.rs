//! Lightweight zero-dependency TOML 1.0 parser for `builtins.fromTOML` (`#![forbid(unsafe_code)]`).

use serde_json::{Map, Number, Value as JsonValue};

/// Parse a TOML document into a `serde_json::Value::Object` ready for `json_to_value`.
pub fn parse_toml(input: &str) -> Result<JsonValue, String> {
    let mut parser = TomlParser::new(input);
    parser.parse_document()
}

struct TomlParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> TomlParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws_inline(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => self.pos += 1,
                Some(b'#') => {
                    while let Some(b) = self.peek() {
                        self.pos += 1;
                        if b == b'\n' {
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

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

    fn parse_document(&mut self) -> Result<JsonValue, String> {
        let mut root = Map::new();
        let mut cur_path: Vec<String> = Vec::new();
        let mut cur_is_array = false;

        loop {
            self.skip_ws_and_comments();
            let Some(b) = self.peek() else {
                break;
            };
            if b == b'[' {
                self.pos += 1;
                if self.peek() == Some(b'[') {
                    self.pos += 1;
                    let keys = self.parse_key_path()?;
                    self.skip_ws_inline();
                    if self.bump() != Some(b']') || self.bump() != Some(b']') {
                        return Err("expected ']]' closing TOML array-of-tables header".to_owned());
                    }
                    self.expect_eol_or_eof()?;
                    ensure_array_table(&mut root, &keys)?;
                    cur_path = keys;
                    cur_is_array = true;
                } else {
                    let keys = self.parse_key_path()?;
                    self.skip_ws_inline();
                    if self.bump() != Some(b']') {
                        return Err("expected ']' closing TOML table header".to_owned());
                    }
                    self.expect_eol_or_eof()?;
                    ensure_table(&mut root, &keys)?;
                    cur_path = keys;
                    cur_is_array = false;
                }
            } else {
                let keys = self.parse_key_path()?;
                self.skip_ws_inline();
                if self.bump() != Some(b'=') {
                    return Err("expected '=' in TOML key-value pair".to_owned());
                }
                self.skip_ws_inline();
                let val = self.parse_value()?;
                self.expect_eol_or_eof()?;
                let target = navigate_current_mut(&mut root, &cur_path, cur_is_array)?;
                insert_nested(target, &keys, val)?;
            }
        }
        Ok(JsonValue::Object(root))
    }

    fn parse_key_path(&mut self) -> Result<Vec<String>, String> {
        let mut keys = Vec::new();
        loop {
            self.skip_ws_inline();
            keys.push(self.parse_single_key()?);
            self.skip_ws_inline();
            if self.peek() == Some(b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(keys)
    }

    fn parse_single_key(&mut self) -> Result<String, String> {
        match self.peek() {
            Some(b'"') => self.parse_basic_string(),
            Some(b'\'') => self.parse_literal_string(),
            Some(_) => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.pos == start {
                    return Err("expected TOML key".to_owned());
                }
                Ok(self.src[start..self.pos].to_owned())
            }
            None => Err("unexpected EOF while parsing TOML key".to_owned()),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws_inline();
        match self.peek() {
            Some(b'"') => {
                if self.src[self.pos..].starts_with("\"\"\"") {
                    self.parse_multiline_basic_string().map(JsonValue::String)
                } else {
                    self.parse_basic_string().map(JsonValue::String)
                }
            }
            Some(b'\'') => {
                if self.src[self.pos..].starts_with("'''") {
                    self.parse_multiline_literal_string().map(JsonValue::String)
                } else {
                    self.parse_literal_string().map(JsonValue::String)
                }
            }
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_inline_table(),
            Some(_) => self.parse_primitive(),
            None => Err("unexpected EOF while parsing TOML value".to_owned()),
        }
    }

    fn parse_basic_string(&mut self) -> Result<String, String> {
        if self.bump() != Some(b'"') {
            return Err("expected '\"'".to_owned());
        }
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                out.push(self.parse_escape()?);
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap();
                self.pos += ch.len_utf8();
                out.push(ch);
            }
        }
        Err("unterminated TOML string".to_owned())
    }

    fn parse_multiline_basic_string(&mut self) -> Result<String, String> {
        self.pos += 3;
        if self.peek() == Some(b'\r') {
            self.pos += 1;
        }
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        }
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            if self.src[self.pos..].starts_with("\"\"\"") {
                self.pos += 3;
                return Ok(out);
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

    fn parse_literal_string(&mut self) -> Result<String, String> {
        if self.bump() != Some(b'\'') {
            return Err("expected '\''".to_owned());
        }
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'\'' {
                let s = self.src[start..self.pos].to_owned();
                self.pos += 1;
                return Ok(s);
            }
            self.pos += 1;
        }
        Err("unterminated TOML literal string".to_owned())
    }

    fn parse_multiline_literal_string(&mut self) -> Result<String, String> {
        self.pos += 3;
        if self.peek() == Some(b'\r') {
            self.pos += 1;
        }
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        }
        let start = self.pos;
        while self.pos < self.bytes.len() {
            if self.src[self.pos..].starts_with("'''") {
                let s = self.src[start..self.pos].to_owned();
                self.pos += 3;
                return Ok(s);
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

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err("expected ',' or ']' in TOML array".to_owned()),
            }
        }
    }

    fn parse_inline_table(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        let mut map = Map::new();
        self.skip_ws_inline();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws_inline();
            let keys = self.parse_key_path()?;
            self.skip_ws_inline();
            if self.bump() != Some(b'=') {
                return Err("expected '=' in TOML inline table".to_owned());
            }
            self.skip_ws_inline();
            let val = self.parse_value()?;
            insert_nested(&mut map, &keys, val)?;
            self.skip_ws_inline();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err("expected ',' or '}' in TOML inline table".to_owned()),
            }
        }
    }

    fn parse_primitive(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'#') {
                break;
            }
            self.pos += 1;
        }
        let raw = &self.src[start..self.pos];
        if raw == "true" {
            return Ok(JsonValue::Bool(true));
        }
        if raw == "false" {
            return Ok(JsonValue::Bool(false));
        }
        let cleaned = raw.replace('_', "");
        if let Some(hex) = cleaned.strip_prefix("0x") {
            let n = i64::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid TOML hex int '{raw}'"))?;
            return Ok(JsonValue::Number(n.into()));
        }
        if let Some(oct) = cleaned.strip_prefix("0o") {
            let n = i64::from_str_radix(oct, 8)
                .map_err(|_| format!("invalid TOML octal int '{raw}'"))?;
            return Ok(JsonValue::Number(n.into()));
        }
        if let Some(bin) = cleaned.strip_prefix("0b") {
            let n = i64::from_str_radix(bin, 2)
                .map_err(|_| format!("invalid TOML binary int '{raw}'"))?;
            return Ok(JsonValue::Number(n.into()));
        }
        if let Ok(n) = cleaned.parse::<i64>() {
            return Ok(JsonValue::Number(n.into()));
        }
        // Reject out-of-range integer literals (e.g. > i64::MAX or < i64::MIN) instead of
        // silently converting them to floats (matching Nix `builtins.fromTOML`).
        let digits_part = cleaned
            .strip_prefix('+')
            .or_else(|| cleaned.strip_prefix('-'))
            .unwrap_or(&cleaned);
        if !digits_part.is_empty() && digits_part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("TOML integer out of 64-bit signed range: '{raw}'"));
        }
        if let Ok(f) = cleaned.parse::<f64>()
            && let Some(num) = Number::from_f64(f)
        {
            return Ok(JsonValue::Number(num));
        }
        // TOML dates/datetimes fall back cleanly to strings in Nix `fromTOML`
        Ok(JsonValue::String(raw.to_owned()))
    }
}

fn ensure_table(root: &mut Map<String, JsonValue>, keys: &[String]) -> Result<(), String> {
    let mut cur = root;
    for k in keys {
        let entry = cur
            .entry(k.clone())
            .or_insert_with(|| JsonValue::Object(Map::new()));
        cur = match entry {
            JsonValue::Object(m) => m,
            JsonValue::Array(arr) => match arr.last_mut() {
                Some(JsonValue::Object(m)) => m,
                _ => return Err(format!("TOML key '{k}' conflicts with non-table")),
            },
            _ => return Err(format!("TOML key '{k}' conflicts with scalar")),
        };
    }
    Ok(())
}

fn ensure_array_table(root: &mut Map<String, JsonValue>, keys: &[String]) -> Result<(), String> {
    let (last, prefix) = keys
        .split_last()
        .ok_or_else(|| "empty TOML array-of-tables key".to_owned())?;
    let mut cur = root;
    for k in prefix {
        let entry = cur
            .entry(k.clone())
            .or_insert_with(|| JsonValue::Object(Map::new()));
        cur = match entry {
            JsonValue::Object(m) => m,
            JsonValue::Array(arr) => match arr.last_mut() {
                Some(JsonValue::Object(m)) => m,
                _ => return Err(format!("TOML key '{k}' conflicts with non-table")),
            },
            _ => return Err(format!("TOML key '{k}' conflicts with scalar")),
        };
    }
    let entry = cur
        .entry(last.clone())
        .or_insert_with(|| JsonValue::Array(Vec::new()));
    match entry {
        JsonValue::Array(arr) => {
            arr.push(JsonValue::Object(Map::new()));
            Ok(())
        }
        _ => Err(format!(
            "TOML array-of-tables '{last}' conflicts with non-array"
        )),
    }
}

fn navigate_current_mut<'a>(
    root: &'a mut Map<String, JsonValue>,
    path: &[String],
    is_array: bool,
) -> Result<&'a mut Map<String, JsonValue>, String> {
    let mut cur = root;
    for (idx, k) in path.iter().enumerate() {
        let is_last = idx + 1 == path.len();
        let entry = cur
            .get_mut(k)
            .ok_or_else(|| format!("missing TOML table '{k}'"))?;
        cur = match entry {
            JsonValue::Object(m) => m,
            JsonValue::Array(arr) if !is_last || is_array => match arr.last_mut() {
                Some(JsonValue::Object(m)) => m,
                _ => return Err(format!("TOML key '{k}' is not an array of tables")),
            },
            _ => return Err(format!("TOML key '{k}' is not a table")),
        };
    }
    Ok(cur)
}

fn insert_nested(
    target: &mut Map<String, JsonValue>,
    keys: &[String],
    val: JsonValue,
) -> Result<(), String> {
    let (last, prefix) = keys
        .split_last()
        .ok_or_else(|| "empty TOML key".to_owned())?;
    let mut cur = target;
    for k in prefix {
        let entry = cur
            .entry(k.clone())
            .or_insert_with(|| JsonValue::Object(Map::new()));
        cur = match entry {
            JsonValue::Object(m) => m,
            _ => return Err(format!("TOML key '{k}' is not a table")),
        };
    }
    cur.insert(last.clone(), val);
    Ok(())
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
