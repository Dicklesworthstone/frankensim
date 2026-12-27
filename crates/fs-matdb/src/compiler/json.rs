//! Bounded JSON decoder shared by ASHRAE 205 and the Cargo receipt reader.
//! Preserve number spelling so normalization receipts can name the input.

use std::collections::BTreeMap;

#[derive(Debug)]
pub(crate) enum JsonValue {
    Null,
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
    #[allow(
        dead_code,
        reason = "xtask reads booleans in Cargo metadata, the ASHRAE importer ignores them"
    )]
    Bool(bool),
    Number(String),
}

pub(crate) struct JsonParser<'a> {
    input: &'a str,
    cursor: usize,
    nodes: usize,
    max_string_bytes: usize,
}

impl<'a> JsonParser<'a> {
    pub(crate) fn with_string_limit(input: &'a str, max_string_bytes: usize) -> Self {
        Self {
            input,
            cursor: 0,
            nodes: 0,
            max_string_bytes,
        }
    }

    fn skip_space(&mut self) {
        while self
            .input
            .as_bytes()
            .get(self.cursor)
            .is_some_and(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
        {
            self.cursor += 1;
        }
    }

    fn byte(&mut self) -> Result<u8, String> {
        let byte = *self
            .input
            .as_bytes()
            .get(self.cursor)
            .ok_or_else(|| "unexpected end of Cargo metadata JSON".to_string())?;
        self.cursor += 1;
        Ok(byte)
    }

    fn expect(&mut self, literal: &[u8]) -> Result<(), String> {
        if self
            .input
            .as_bytes()
            .get(self.cursor..self.cursor + literal.len())
            == Some(literal)
        {
            self.cursor += literal.len();
            Ok(())
        } else {
            Err(format!(
                "expected {:?} at Cargo metadata byte {}",
                String::from_utf8_lossy(literal),
                self.cursor
            ))
        }
    }

    fn hex4(&mut self) -> Result<u16, String> {
        let mut value = 0u16;
        for _ in 0..4 {
            let byte = self.byte()?;
            let digit = match byte {
                b'0'..=b'9' => u16::from(byte - b'0'),
                b'a'..=b'f' => u16::from(byte - b'a' + 10),
                b'A'..=b'F' => u16::from(byte - b'A' + 10),
                _ => return Err("invalid Cargo metadata Unicode escape".to_string()),
            };
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b"\"")?;
        let mut out = String::new();
        loop {
            let byte = self.byte()?;
            match byte {
                b'"' => break,
                b'\\' => match self.byte()? {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let high = self.hex4()?;
                        let codepoint = if (0xd800..=0xdbff).contains(&high) {
                            self.expect(b"\\u")?;
                            let low = self.hex4()?;
                            if !(0xdc00..=0xdfff).contains(&low) {
                                return Err("invalid Cargo metadata low surrogate".to_string());
                            }
                            0x1_0000
                                + ((u32::from(high) - 0xd800) << 10)
                                + (u32::from(low) - 0xdc00)
                        } else {
                            if (0xdc00..=0xdfff).contains(&high) {
                                return Err("unpaired Cargo metadata low surrogate".to_string());
                            }
                            u32::from(high)
                        };
                        out.push(
                            char::from_u32(codepoint)
                                .ok_or_else(|| "invalid Cargo metadata scalar".to_string())?,
                        );
                    }
                    _ => return Err("invalid Cargo metadata JSON escape".to_string()),
                },
                0x00..=0x1f => return Err("raw control in Cargo metadata string".to_string()),
                0x20..=0x7f => out.push(char::from(byte)),
                _ => {
                    self.cursor -= 1;
                    let character = self.input[self.cursor..]
                        .chars()
                        .next()
                        .ok_or_else(|| "invalid Cargo metadata UTF-8".to_string())?;
                    self.cursor += character.len_utf8();
                    out.push(character);
                }
            }
            if out.len() > self.max_string_bytes {
                return Err("Cargo metadata string exceeds processing bound".to_string());
            }
        }
        Ok(out)
    }

    fn number(&mut self) -> Result<String, String> {
        let start = self.cursor;
        if self.input.as_bytes().get(self.cursor) == Some(&b'-') {
            self.cursor += 1;
        }
        match self.input.as_bytes().get(self.cursor).copied() {
            Some(b'0') => {
                self.cursor += 1;
                if self
                    .input
                    .as_bytes()
                    .get(self.cursor)
                    .is_some_and(u8::is_ascii_digit)
                {
                    return Err("invalid Cargo metadata number with a leading zero".to_string());
                }
            }
            Some(b'1'..=b'9') => {
                self.cursor += 1;
                while self
                    .input
                    .as_bytes()
                    .get(self.cursor)
                    .is_some_and(u8::is_ascii_digit)
                {
                    self.cursor += 1;
                }
            }
            _ => return Err("invalid Cargo metadata number".to_string()),
        }
        if self.input.as_bytes().get(self.cursor) == Some(&b'.') {
            self.cursor += 1;
            let fraction = self.cursor;
            while self
                .input
                .as_bytes()
                .get(self.cursor)
                .is_some_and(u8::is_ascii_digit)
            {
                self.cursor += 1;
            }
            if self.cursor == fraction {
                return Err("invalid Cargo metadata number fraction".to_string());
            }
        }
        if self
            .input
            .as_bytes()
            .get(self.cursor)
            .is_some_and(|byte| matches!(byte, b'e' | b'E'))
        {
            self.cursor += 1;
            if self
                .input
                .as_bytes()
                .get(self.cursor)
                .is_some_and(|byte| matches!(byte, b'+' | b'-'))
            {
                self.cursor += 1;
            }
            let exponent = self.cursor;
            while self
                .input
                .as_bytes()
                .get(self.cursor)
                .is_some_and(u8::is_ascii_digit)
            {
                self.cursor += 1;
            }
            if self.cursor == exponent {
                return Err("invalid Cargo metadata number exponent".to_string());
            }
        }
        Ok(self.input[start..self.cursor].to_string())
    }

    fn value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > 128 || self.nodes >= 2_000_000 {
            return Err("Cargo metadata JSON exceeds depth/node bounds".to_string());
        }
        self.nodes += 1;
        self.skip_space();
        match self.input.as_bytes().get(self.cursor).copied() {
            Some(b'"') => self.string().map(JsonValue::String),
            Some(b'[') => {
                self.cursor += 1;
                let mut values = Vec::new();
                self.skip_space();
                if self.input.as_bytes().get(self.cursor) == Some(&b']') {
                    self.cursor += 1;
                    return Ok(JsonValue::Array(values));
                }
                loop {
                    values.push(self.value(depth + 1)?);
                    self.skip_space();
                    match self.byte()? {
                        b',' => {}
                        b']' => break,
                        _ => return Err("invalid Cargo metadata array".to_string()),
                    }
                }
                Ok(JsonValue::Array(values))
            }
            Some(b'{') => {
                self.cursor += 1;
                let mut values = BTreeMap::new();
                self.skip_space();
                if self.input.as_bytes().get(self.cursor) == Some(&b'}') {
                    self.cursor += 1;
                    return Ok(JsonValue::Object(values));
                }
                loop {
                    self.skip_space();
                    let key = self.string()?;
                    self.skip_space();
                    self.expect(b":")?;
                    let value = self.value(depth + 1)?;
                    if values.insert(key.clone(), value).is_some() {
                        return Err(format!("duplicate Cargo metadata key {key:?}"));
                    }
                    self.skip_space();
                    match self.byte()? {
                        b',' => {}
                        b'}' => break,
                        _ => return Err("invalid Cargo metadata object".to_string()),
                    }
                }
                Ok(JsonValue::Object(values))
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
            Some(b'-' | b'0'..=b'9') => self.number().map(JsonValue::Number),
            _ => Err(format!(
                "unexpected Cargo metadata token at byte {}",
                self.cursor
            )),
        }
    }

    pub(crate) fn finish(mut self) -> Result<JsonValue, String> {
        let value = self.value(0)?;
        self.skip_space();
        if self.cursor != self.input.len() {
            return Err("trailing bytes after Cargo metadata JSON".to_string());
        }
        Ok(value)
    }
}
