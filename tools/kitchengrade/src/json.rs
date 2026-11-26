//! Strict, allocation-bounded RFC 8259 JSON parser and canonical deterministic writer.
//!
//! Enforces `MAX_DEPTH = 64`, `MAX_BYTES = 16 MiB`, duplicate-key refusal, and
//! finite-only canonical number formatting with zero external dependencies.

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Maximum permitted nesting depth for parsed JSON documents.
pub const MAX_DEPTH: usize = 64;
/// Maximum permitted byte length for a single parsed JSON input.
pub const MAX_BYTES: usize = 16 * 1024 * 1024;
/// Maximum permitted JSON value nodes per document.
pub const MAX_NODES: usize = 500_000;

/// Parsed JSON value tree using deterministic `BTreeMap` key ordering.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Raw validated JSON number text.
    Number(String),
    /// Unescaped UTF-8 string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Sorted JSON object (duplicate keys refused at parse time).
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Borrow as an object map.
    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Borrow as an array slice.
    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// Borrow as a string slice.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Borrow as a boolean.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Parse a JSON number as a finite `f64`.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(raw) => raw.parse::<f64>().ok().filter(|v| v.is_finite()),
            _ => None,
        }
    }

    /// Parse a JSON number as an `i64`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Number(raw) => raw.parse::<i64>().ok(),
            _ => None,
        }
    }
}

/// Parse a strict RFC 8259 JSON document, refusing duplicate object keys and trailing bytes.
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    if input.len() > MAX_BYTES {
        return Err(format!(
            "JSON input of {} bytes exceeds MAX_BYTES ({MAX_BYTES})",
            input.len()
        ));
    }
    let mut parser = Parser {
        input,
        cursor: 0,
        nodes: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.cursor != parser.input.len() {
        return Err(format!(
            "trailing bytes after JSON at byte {}",
            parser.cursor
        ));
    }
    Ok(val)
}

struct Parser<'a> {
    input: &'a str,
    cursor: usize,
    nodes: usize,
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        let bytes = self.input.as_bytes();
        while let Some(&b) = bytes.get(self.cursor) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.cursor += 1;
            } else {
                break;
            }
        }
    }

    fn next_byte(&mut self) -> Result<u8, String> {
        let b = *self
            .input
            .as_bytes()
            .get(self.cursor)
            .ok_or_else(|| "unexpected end of JSON input".to_string())?;
        self.cursor += 1;
        Ok(b)
    }

    fn expect(&mut self, lit: &[u8]) -> Result<(), String> {
        let end = self.cursor.saturating_add(lit.len());
        if self.input.as_bytes().get(self.cursor..end) == Some(lit) {
            self.cursor = end;
            Ok(())
        } else {
            Err(format!(
                "expected {:?} at byte {}",
                String::from_utf8_lossy(lit),
                self.cursor
            ))
        }
    }

    fn hex4(&mut self) -> Result<u16, String> {
        let mut v = 0u16;
        for _ in 0..4 {
            let b = self.next_byte()?;
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err("invalid Unicode escape hex digit".to_string()),
            };
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b"\"")?;
        let mut out = String::new();
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => break,
                b'\\' => match self.next_byte()? {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hi = self.hex4()?;
                        let cp = if (0xd800..=0xdbff).contains(&hi) {
                            self.expect(b"\\u")?;
                            let lo = self.hex4()?;
                            if !(0xdc00..=0xdfff).contains(&lo) {
                                return Err("invalid low UTF-16 surrogate".to_string());
                            }
                            0x1_0000 + ((u32::from(hi) - 0xd800) << 10) + (u32::from(lo) - 0xdc00)
                        } else if (0xdc00..=0xdfff).contains(&hi) {
                            return Err("unpaired low UTF-16 surrogate".to_string());
                        } else {
                            u32::from(hi)
                        };
                        let ch = char::from_u32(cp)
                            .ok_or_else(|| "invalid Unicode scalar".to_string())?;
                        out.push(ch);
                    }
                    _ => return Err("invalid JSON escape sequence".to_string()),
                },
                0x00..=0x1f => return Err("raw control character in JSON string".to_string()),
                0x20..=0x7f => out.push(char::from(b)),
                _ => {
                    self.cursor -= 1;
                    let ch = self.input[self.cursor..]
                        .chars()
                        .next()
                        .ok_or_else(|| "invalid UTF-8 in JSON string".to_string())?;
                    self.cursor += ch.len_utf8();
                    out.push(ch);
                }
            }
        }
        Ok(out)
    }

    fn parse_number(&mut self) -> Result<String, String> {
        let start = self.cursor;
        let bytes = self.input.as_bytes();
        if bytes.get(self.cursor) == Some(&b'-') {
            self.cursor += 1;
        }
        match bytes.get(self.cursor).copied() {
            Some(b'0') => {
                self.cursor += 1;
                if bytes.get(self.cursor).is_some_and(u8::is_ascii_digit) {
                    return Err("leading zero in JSON number".to_string());
                }
            }
            Some(b'1'..=b'9') => {
                self.cursor += 1;
                while bytes.get(self.cursor).is_some_and(u8::is_ascii_digit) {
                    self.cursor += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at byte {start}")),
        }
        if bytes.get(self.cursor) == Some(&b'.') {
            self.cursor += 1;
            let frac_start = self.cursor;
            while bytes.get(self.cursor).is_some_and(u8::is_ascii_digit) {
                self.cursor += 1;
            }
            if self.cursor == frac_start {
                return Err("empty fraction in JSON number".to_string());
            }
        }
        if bytes
            .get(self.cursor)
            .is_some_and(|b| matches!(b, b'e' | b'E'))
        {
            self.cursor += 1;
            if bytes
                .get(self.cursor)
                .is_some_and(|b| matches!(b, b'+' | b'-'))
            {
                self.cursor += 1;
            }
            let exp_start = self.cursor;
            while bytes.get(self.cursor).is_some_and(u8::is_ascii_digit) {
                self.cursor += 1;
            }
            if self.cursor == exp_start {
                return Err("empty exponent in JSON number".to_string());
            }
        }
        Ok(self.input[start..self.cursor].to_string())
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_DEPTH {
            return Err(format!(
                "JSON nesting depth exceeds MAX_DEPTH ({MAX_DEPTH})"
            ));
        }
        if self.nodes >= MAX_NODES {
            return Err(format!("JSON node count exceeds MAX_NODES ({MAX_NODES})"));
        }
        self.nodes += 1;
        self.skip_ws();
        match self.input.as_bytes().get(self.cursor).copied() {
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => {
                self.cursor += 1;
                let mut items = Vec::new();
                self.skip_ws();
                if self.input.as_bytes().get(self.cursor) == Some(&b']') {
                    self.cursor += 1;
                    return Ok(JsonValue::Array(items));
                }
                loop {
                    items.push(self.parse_value(depth + 1)?);
                    self.skip_ws();
                    match self.next_byte()? {
                        b',' => {}
                        b']' => break,
                        _ => return Err("expected ',' or ']' in JSON array".to_string()),
                    }
                }
                Ok(JsonValue::Array(items))
            }
            Some(b'{') => {
                self.cursor += 1;
                let mut map = BTreeMap::new();
                self.skip_ws();
                if self.input.as_bytes().get(self.cursor) == Some(&b'}') {
                    self.cursor += 1;
                    return Ok(JsonValue::Object(map));
                }
                loop {
                    self.skip_ws();
                    let key = self.parse_string()?;
                    self.skip_ws();
                    self.expect(b":")?;
                    let val = self.parse_value(depth + 1)?;
                    if map.insert(key.clone(), val).is_some() {
                        return Err(format!("duplicate JSON object key {key:?}"));
                    }
                    self.skip_ws();
                    match self.next_byte()? {
                        b',' => {}
                        b'}' => break,
                        _ => return Err("expected ',' or '}' in JSON object".to_string()),
                    }
                }
                Ok(JsonValue::Object(map))
            }
            Some(b'n') => {
                self.expect(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                self.expect(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JsonValue::Number),
            _ => Err(format!("unexpected JSON token at byte {}", self.cursor)),
        }
    }
}

/// Escape a string for JSON emission (without outer quotes).
#[must_use]
pub fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Render a JSON-quoted string literal.
#[must_use]
pub fn json_string(raw: &str) -> String {
    format!("\"{}\"", json_escape(raw))
}

/// Format a finite floating-point number canonically (normalizing `-0.0` to `0.0`).
pub fn format_f64_canonical(val: f64) -> Result<String, String> {
    if !val.is_finite() {
        return Err(format!(
            "non-finite float {val} cannot be serialized to JSON"
        ));
    }
    let clean = if val == 0.0 { 0.0 } else { val };
    Ok(format!("{clean:.9e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_keys_are_refused() {
        let err = parse_json(r#"{"a":1,"a":2}"#).unwrap_err();
        assert!(err.contains("duplicate JSON object key"));
    }

    #[test]
    fn canonical_f64_rejects_nan_and_normalizes_neg_zero() {
        assert!(format_f64_canonical(f64::NAN).is_err());
        assert!(format_f64_canonical(f64::INFINITY).is_err());
        assert_eq!(
            format_f64_canonical(-0.0).expect("clean zero"),
            format_f64_canonical(0.0).expect("clean zero")
        );
    }
}
