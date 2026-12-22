//! Strict, allocation-bounded JSON reader for the CLI's own retained receipts.
//!
//! The solve stages write their receipts with hand-rolled writers (no serde
//! in the Franken-only runtime graph). The report stage and the export verbs
//! must read those receipts back from the ledger without trusting them: a
//! receipt is an artifact, and an artifact may be truncated, forged, or from
//! an older writer. This reader therefore:
//!
//! - accepts exactly RFC 8259 JSON (objects, arrays, strings, numbers,
//!   `true`/`false`/`null`), with no comments, no trailing commas, no NaN;
//! - refuses inputs deeper than [`MAX_DEPTH`] or longer than [`MAX_BYTES`]
//!   so a hostile artifact cannot exhaust the stack or memory;
//! - keeps the original number spelling alongside the parsed `f64`, because
//!   receipt identities are computed over the exact bytes the writer emitted;
//! - preserves object key order (receipt writers emit canonical order, and
//!   the report renders in that order).
//!
//! It makes no semantic claim: a value that parses is merely well-formed.

use std::fmt;

/// Maximum accepted nesting depth (objects and arrays combined).
pub const MAX_DEPTH: usize = 64;
/// Maximum accepted input length in bytes.
pub const MAX_BYTES: usize = 64 * 1024 * 1024;

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// `null`.
    Null,
    /// `true` / `false`.
    Bool(bool),
    /// A number with its exact source spelling.
    Number { value: f64, raw: String },
    /// A string with escapes resolved.
    Str(String),
    /// An array in source order.
    Array(Vec<JsonValue>),
    /// An object in source order (duplicate keys refused).
    Object(Vec<(String, JsonValue)>),
}

/// A parse refusal with a byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonReadError {
    /// Byte offset where the problem was detected.
    pub offset: usize,
    /// What was wrong.
    pub what: String,
}

impl fmt::Display for JsonReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid JSON at byte {}: {}", self.offset, self.what)
    }
}

impl JsonValue {
    /// Parse one complete JSON document.
    ///
    /// # Errors
    /// [`JsonReadError`] on any syntax violation, on trailing bytes, on
    /// duplicate object keys, or when the depth or size bounds are exceeded.
    pub fn parse(text: &str) -> Result<JsonValue, JsonReadError> {
        if text.len() > MAX_BYTES {
            return Err(JsonReadError {
                offset: 0,
                what: format!(
                    "document is {} bytes, above the {MAX_BYTES}-byte bound",
                    text.len()
                ),
            });
        }
        let mut parser = Parser {
            text,
            bytes: text.as_bytes(),
            pos: 0,
        };
        parser.skip_ws();
        let value = parser.value(0)?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(parser.error("trailing bytes after the document"));
        }
        Ok(value)
    }

    /// Object member lookup by exact key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(members) => members.iter().find_map(|(k, v)| (k == key).then_some(v)),
            _ => None,
        }
    }

    /// Nested lookup along a key path.
    #[must_use]
    pub fn path(&self, keys: &[&str]) -> Option<&JsonValue> {
        keys.iter().try_fold(self, |node, key| node.get(key))
    }

    /// The string payload, if this is a string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// The numeric value, if this is a number.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number { value, .. } => Some(*value),
            _ => None,
        }
    }

    /// The exact number spelling, if this is a number.
    #[must_use]
    pub fn number_raw(&self) -> Option<&str> {
        match self {
            JsonValue::Number { raw, .. } => Some(raw.as_str()),
            _ => None,
        }
    }

    /// The array items, if this is an array.
    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// The object members in source order, if this is an object.
    #[must_use]
    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(members) => Some(members.as_slice()),
            _ => None,
        }
    }

    /// String member by key, or `None` when absent or not a string.
    #[must_use]
    pub fn str_field(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(JsonValue::as_str)
    }

    /// Numeric member by key, or `None` when absent or not a number.
    #[must_use]
    pub fn f64_field(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(JsonValue::as_f64)
    }
}

struct Parser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn error(&self, what: impl Into<String>) -> JsonReadError {
        JsonReadError {
            offset: self.pos,
            what: what.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect_literal(&mut self, literal: &str) -> Result<(), JsonReadError> {
        if self.bytes[self.pos..].starts_with(literal.as_bytes()) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err(self.error(format!("expected `{literal}`")))
        }
    }

    fn value(&mut self, depth: usize) -> Result<JsonValue, JsonReadError> {
        if depth > MAX_DEPTH {
            return Err(self.error(format!("nesting deeper than {MAX_DEPTH}")));
        }
        match self.peek() {
            None => Err(self.error("unexpected end of input")),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(JsonValue::Str),
            Some(b't') => self.expect_literal("true").map(|()| JsonValue::Bool(true)),
            Some(b'f') => self
                .expect_literal("false")
                .map(|()| JsonValue::Bool(false)),
            Some(b'n') => self.expect_literal("null").map(|()| JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(other) => Err(self.error(format!("unexpected byte 0x{other:02x}"))),
        }
    }

    fn object(&mut self, depth: usize) -> Result<JsonValue, JsonReadError> {
        self.pos += 1; // '{'
        let mut members: Vec<(String, JsonValue)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(members));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.error("expected a string key"));
            }
            let key = self.string()?;
            if members.iter().any(|(existing, _)| *existing == key) {
                return Err(self.error(format!("duplicate key `{key}`")));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.error("expected `:` after key"));
            }
            self.pos += 1;
            self.skip_ws();
            let value = self.value(depth + 1)?;
            members.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(members));
                }
                _ => return Err(self.error("expected `,` or `}` in object")),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<JsonValue, JsonReadError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.error("expected `,` or `]` in array")),
            }
        }
    }

    fn number(&mut self) -> Result<JsonValue, JsonReadError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.error("expected a digit")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error("expected a digit after `.`"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error("expected a digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = &self.text[start..self.pos];
        let value: f64 = raw
            .parse()
            .map_err(|_| self.error(format!("number `{raw}` does not parse")))?;
        if !value.is_finite() {
            return Err(self.error(format!("number `{raw}` is not finite")));
        }
        Ok(JsonValue::Number {
            value,
            raw: raw.to_string(),
        })
    }

    fn string(&mut self) -> Result<String, JsonReadError> {
        self.pos += 1; // opening quote
        let start = self.pos;
        // Fast path: scan contiguous plain UTF-8 bytes up to `"`, `\`, or control
        // byte (< 0x20). Every stop byte is ASCII (< 0x80), so `start..self.pos`
        // always lies on UTF-8 char boundaries inside `self.text` without
        // re-validating the remainder of the document.
        while let Some(&byte) = self.bytes.get(self.pos) {
            if byte == b'"' {
                let out = self.text[start..self.pos].to_owned();
                self.pos += 1;
                return Ok(out);
            }
            if byte == b'\\' || byte < 0x20 {
                break;
            }
            self.pos += 1;
        }
        let mut out = String::from(&self.text[start..self.pos]);
        loop {
            let Some(byte) = self.peek() else {
                return Err(self.error("unterminated string"));
            };
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let Some(escape) = self.peek() else {
                        return Err(self.error("unterminated escape"));
                    };
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let unit = self.hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&unit) {
                                // Surrogate pair.
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err(self.error("unpaired high surrogate"));
                                }
                                self.pos += 2;
                                let low = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(self.error("invalid low surrogate"));
                                }
                                let code = 0x10000
                                    + ((u32::from(unit) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                char::from_u32(code)
                                    .ok_or_else(|| self.error("invalid code point"))?
                            } else if (0xDC00..=0xDFFF).contains(&unit) {
                                return Err(self.error("unpaired low surrogate"));
                            } else {
                                char::from_u32(u32::from(unit))
                                    .ok_or_else(|| self.error("invalid code point"))?
                            };
                            out.push(ch);
                        }
                        other => {
                            return Err(self.error(format!("invalid escape `\\{}`", other as char)));
                        }
                    }
                }
                0x00..=0x1F => return Err(self.error("raw control character in string")),
                _ => {
                    let chunk_start = self.pos;
                    while let Some(&b) = self.bytes.get(self.pos) {
                        if b == b'"' || b == b'\\' || b < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    out.push_str(&self.text[chunk_start..self.pos]);
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u16, JsonReadError> {
        let end = self.pos + 4;
        if end > self.bytes.len() {
            return Err(self.error("truncated \\u escape"));
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..end])
            .map_err(|_| self.error("\\u escape is not UTF-8"))?;
        let unit = u16::from_str_radix(hex, 16).map_err(|_| self.error("invalid \\u escape"))?;
        self.pos = end;
        Ok(unit)
    }
}

/// Remove insignificant whitespace (outside strings) from JSON text.
///
/// Fixture-rewriting tests edit request JSON by exact substring; the tracked
/// examples may be pretty-printed or compact. Compacting first makes those
/// edits independent of formatting, so a reformatted fixture cannot turn a
/// perturbation into a silent no-op. String contents are left untouched.
#[must_use]
pub fn compact(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let (mut in_string, mut escaped) = (false, false);
    for ch in text.chars() {
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else if ch == '"' {
            in_string = true;
            out.push(ch);
        } else if !matches!(ch, ' ' | '\n' | '\r' | '\t') {
            out.push(ch);
        }
    }
    out
}

/// Non-generic binary search over `0..len` using a dynamic comparator.
///
/// Keeping the search loop non-generic avoids monomorphizing `BTreeMap` /
/// `slice::binary_search_by` across dozens of key/value types in the browser
/// WASM build (`frankensim-hzfis.17`).
#[inline(never)]
pub(crate) fn bsearch_by(
    len: usize,
    cmp: &mut dyn FnMut(usize) -> core::cmp::Ordering,
) -> Result<usize, usize> {
    let (mut lo, mut hi) = (0usize, len);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match cmp(mid) {
            core::cmp::Ordering::Less => lo = mid + 1,
            core::cmp::Ordering::Greater => hi = mid,
            core::cmp::Ordering::Equal => return Ok(mid),
        }
    }
    Err(lo)
}

/// Non-generic O(n log n) stable bottom-up merge sort for `usize` slices.
///
/// One monomorphic copy replaces hundreds of `core::slice::sort` closure
/// instantiations in the WASM bundle while preserving exact `slice::sort_by`
/// stability and deterministic ordering.
#[inline(never)]
pub(crate) fn sort_usize_by(
    xs: &mut [usize],
    cmp: &mut dyn FnMut(usize, usize) -> core::cmp::Ordering,
) {
    let n = xs.len();
    if n < 2 {
        return;
    }
    let mut buf = vec![0usize; n];
    let mut width = 1usize;
    while width < n {
        let mut i = 0;
        while i < n {
            let mid = (i + width).min(n);
            let end = (i + 2 * width).min(n);
            let (mut l, mut r, mut k) = (i, mid, i);
            while l < mid && r < end {
                if cmp(xs[l], xs[r]) != core::cmp::Ordering::Greater {
                    buf[k] = xs[l];
                    l += 1;
                } else {
                    buf[k] = xs[r];
                    r += 1;
                }
                k += 1;
            }
            while l < mid {
                buf[k] = xs[l];
                l += 1;
                k += 1;
            }
            while r < end {
                buf[k] = xs[r];
                r += 1;
                k += 1;
            }
            i += 2 * width;
        }
        xs.copy_from_slice(&buf);
        width *= 2;
    }
}

/// Compute the stable ascending index permutation of `0..n` under `cmp`.
#[inline(never)]
pub(crate) fn sort_indices_by(
    n: usize,
    cmp: &mut dyn FnMut(usize, usize) -> core::cmp::Ordering,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    sort_usize_by(&mut order, cmp);
    order
}

fn permute_by_order<T>(xs: &mut [T], order: &mut [usize]) {
    for i in 0..xs.len() {
        let mut cur = i;
        loop {
            let src = order[cur];
            order[cur] = cur;
            if src == i {
                break;
            }
            xs.swap(cur, src);
            cur = src;
        }
    }
}

/// Stable O(n log n) slice sort routed through the single non-generic index
/// merge sort above, avoiding per-closure `core::slice::sort` code bloat.
pub(crate) fn sort_slice_by<T>(
    xs: &mut [T],
    mut cmp: impl FnMut(&T, &T) -> core::cmp::Ordering,
) {
    let n = xs.len();
    if n < 2 {
        return;
    }
    let mut order = sort_indices_by(n, &mut |a, b| cmp(&xs[a], &xs[b]));
    permute_by_order(xs, &mut order);
}

#[inline(never)]
pub(crate) fn sort_f64_asc(xs: &mut [f64]) {
    sort_slice_by(xs, f64::total_cmp);
}

#[inline(never)]
pub(crate) fn sort_f64_desc(xs: &mut [f64]) {
    sort_slice_by(xs, |a, b| b.total_cmp(a));
}

#[inline(never)]
pub(crate) fn sort_strings(xs: &mut [String]) {
    sort_slice_by(xs, String::cmp);
}

#[inline(never)]
pub(crate) fn sort_usize_asc(xs: &mut [usize]) {
    sort_usize_by(xs, &mut |a, b| a.cmp(&b));
}

/// Compact sorted-vector ordered map sharing [`bsearch_by`] instead of
/// monomorphizing `alloc::collections::btree` for every small `(K, V)` map.
/// Preserves exact `BTreeMap` ascending key order and semantics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SmallMap<K, V> {
    entries: Vec<(K, V)>,
}

impl<K, V> Default for SmallMap<K, V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

/// Entry handle matching `BTreeMap::entry` ergonomics for [`SmallMap`].
pub(crate) enum SmallEntry<'a, K, V> {
    Occupied(&'a mut V),
    Vacant {
        entries: &'a mut Vec<(K, V)>,
        index: usize,
        key: K,
    },
}

impl<'a, K, V> SmallEntry<'a, K, V> {
    pub(crate) fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Self::Occupied(v) => v,
            Self::Vacant {
                entries,
                index,
                key,
            } => {
                entries.insert(index, (key, default));
                &mut entries[index].1
            }
        }
    }

    pub(crate) fn or_insert_with<F: FnOnce() -> V>(self, default: F) -> &'a mut V {
        match self {
            Self::Occupied(v) => v,
            Self::Vacant {
                entries,
                index,
                key,
            } => {
                entries.insert(index, (key, default()));
                &mut entries[index].1
            }
        }
    }

    pub(crate) fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        self.or_insert_with(V::default)
    }

    pub(crate) fn and_modify<F: FnOnce(&mut V)>(mut self, f: F) -> Self {
        if let Self::Occupied(ref mut v) = self {
            f(v);
        }
        self
    }
}

impl<K, V> SmallMap<K, V> {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    fn pos<Q: Ord + ?Sized>(&self, key: &Q) -> Result<usize, usize>
    where
        K: core::borrow::Borrow<Q>,
    {
        bsearch_by(self.entries.len(), &mut |i| {
            self.entries[i].0.borrow().cmp(key)
        })
    }

    #[must_use]
    pub(crate) fn contains_key<Q: Ord + ?Sized>(&self, key: &Q) -> bool
    where
        K: core::borrow::Borrow<Q>,
    {
        self.pos(key).is_ok()
    }

    #[must_use]
    pub(crate) fn get<Q: Ord + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: core::borrow::Borrow<Q>,
    {
        self.pos(key).ok().map(|i| &self.entries[i].1)
    }

    #[must_use]
    pub(crate) fn get_mut<Q: Ord + ?Sized>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: core::borrow::Borrow<Q>,
    {
        self.pos(key).ok().map(|i| &mut self.entries[i].1)
    }

    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<V>
    where
        K: Ord,
    {
        match self.pos(&key) {
            Ok(i) => Some(core::mem::replace(&mut self.entries[i].1, value)),
            Err(i) => {
                self.entries.insert(i, (key, value));
                None
            }
        }
    }

    pub(crate) fn remove<Q: Ord + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: core::borrow::Borrow<Q>,
    {
        self.pos(key).ok().map(|i| self.entries.remove(i).1)
    }

    pub(crate) fn entry(&mut self, key: K) -> SmallEntry<'_, K, V>
    where
        K: Ord,
    {
        match self.pos(&key) {
            Ok(i) => SmallEntry::Occupied(&mut self.entries[i].1),
            Err(index) => SmallEntry::Vacant {
                entries: &mut self.entries,
                index,
                key,
            },
        }
    }

    pub(crate) fn retain<F: FnMut(&K, &mut V) -> bool>(&mut self, mut f: F) {
        self.entries.retain_mut(|(k, v)| f(k, v));
    }

    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = (&K, &V)> + DoubleEndedIterator + Clone {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    pub(crate) fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = (&K, &mut V)> + DoubleEndedIterator {
        self.entries.iter_mut().map(|(k, v)| (&*k, v))
    }

    pub(crate) fn keys(&self) -> impl ExactSizeIterator<Item = &K> + DoubleEndedIterator + Clone {
        self.entries.iter().map(|(k, _)| k)
    }

    pub(crate) fn values(&self) -> impl ExactSizeIterator<Item = &V> + DoubleEndedIterator + Clone {
        self.entries.iter().map(|(_, v)| v)
    }

    pub(crate) fn values_mut(&mut self) -> impl ExactSizeIterator<Item = &mut V> + DoubleEndedIterator {
        self.entries.iter_mut().map(|(_, v)| v)
    }

    pub(crate) fn into_values(self) -> impl ExactSizeIterator<Item = V> + DoubleEndedIterator {
        self.entries.into_iter().map(|(_, v)| v)
    }
}

impl<K: Ord, V> FromIterator<(K, V)> for SmallMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut out = Self::new();
        for (k, v) in iter {
            out.insert(k, v);
        }
        out
    }
}

impl<K: Ord, V> Extend<(K, V)> for SmallMap<K, V> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

impl<K: Ord, V, const N: usize> From<[(K, V); N]> for SmallMap<K, V> {
    fn from(arr: [(K, V); N]) -> Self {
        arr.into_iter().collect()
    }
}

impl<K, V, Q: Ord + ?Sized> core::ops::Index<&Q> for SmallMap<K, V>
where
    K: core::borrow::Borrow<Q>,
{
    type Output = V;

    fn index(&self, key: &Q) -> &Self::Output {
        self.get(key).expect("no entry found for key")
    }
}

impl<K, V> IntoIterator for SmallMap<K, V> {
    type Item = (K, V);
    type IntoIter = std::vec::IntoIter<(K, V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a, K, V> IntoIterator for &'a SmallMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = core::iter::Map<core::slice::Iter<'a, (K, V)>, fn(&'a (K, V)) -> (&'a K, &'a V)>;

    fn into_iter(self) -> Self::IntoIter {
        fn pair<K, V>((k, v): &(K, V)) -> (&K, &V) {
            (k, v)
        }
        self.entries.iter().map(pair)
    }
}

impl<'a, K, V> IntoIterator for &'a mut SmallMap<K, V> {
    type Item = (&'a K, &'a mut V);
    type IntoIter =
        core::iter::Map<core::slice::IterMut<'a, (K, V)>, fn(&'a mut (K, V)) -> (&'a K, &'a mut V)>;

    fn into_iter(self) -> Self::IntoIter {
        fn pair_mut<K, V>((k, v): &mut (K, V)) -> (&K, &mut V) {
            (&*k, v)
        }
        self.entries.iter_mut().map(pair_mut)
    }
}

/// Compact sorted-vector ordered set sharing [`bsearch_by`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SmallSet<K> {
    items: Vec<K>,
}

impl<K> Default for SmallSet<K> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<K> SmallSet<K> {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self { items: Vec::new() }
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn pos<Q: Ord + ?Sized>(&self, key: &Q) -> Result<usize, usize>
    where
        K: core::borrow::Borrow<Q>,
    {
        bsearch_by(self.items.len(), &mut |i| self.items[i].borrow().cmp(key))
    }

    #[must_use]
    pub(crate) fn contains<Q: Ord + ?Sized>(&self, key: &Q) -> bool
    where
        K: core::borrow::Borrow<Q>,
    {
        self.pos(key).is_ok()
    }

    pub(crate) fn insert(&mut self, value: K) -> bool
    where
        K: Ord,
    {
        match self.pos(&value) {
            Ok(_) => false,
            Err(i) => {
                self.items.insert(i, value);
                true
            }
        }
    }

    pub(crate) fn remove<Q: Ord + ?Sized>(&mut self, key: &Q) -> bool
    where
        K: core::borrow::Borrow<Q>,
    {
        match self.pos(key) {
            Ok(i) => {
                self.items.remove(i);
                true
            }
            Err(_) => false,
        }
    }

    pub(crate) fn retain<F: FnMut(&K) -> bool>(&mut self, f: F) {
        self.items.retain(f);
    }

    pub(crate) fn iter(&self) -> core::slice::Iter<'_, K> {
        self.items.iter()
    }

    pub(crate) fn difference<'a>(&'a self, other: &'a Self) -> impl Iterator<Item = &'a K>
    where
        K: Ord,
    {
        self.items.iter().filter(move |k| !other.contains(*k))
    }

    pub(crate) fn intersection<'a>(&'a self, other: &'a Self) -> impl Iterator<Item = &'a K>
    where
        K: Ord,
    {
        self.items.iter().filter(move |k| other.contains(*k))
    }
}

impl<K: Ord> FromIterator<K> for SmallSet<K> {
    fn from_iter<I: IntoIterator<Item = K>>(iter: I) -> Self {
        let mut out = Self::new();
        for k in iter {
            out.insert(k);
        }
        out
    }
}

impl<K: Ord> Extend<K> for SmallSet<K> {
    fn extend<I: IntoIterator<Item = K>>(&mut self, iter: I) {
        for k in iter {
            self.insert(k);
        }
    }
}

impl<K: Ord, const N: usize> From<[K; N]> for SmallSet<K> {
    fn from(arr: [K; N]) -> Self {
        arr.into_iter().collect()
    }
}

impl<K> IntoIterator for SmallSet<K> {
    type Item = K;
    type IntoIter = std::vec::IntoIter<K>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter()
    }
}

impl<'a, K> IntoIterator for &'a SmallSet<K> {
    type Item = &'a K;
    type IntoIter = core::slice::Iter<'a, K>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.iter()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn compact_removes_only_insignificant_whitespace() {
        let pretty = "{\n  \"a\": [1, 2],\n  \"s\": \"x y\\\" z\\n\"\n}\n";
        assert_eq!(
            super::compact(pretty),
            "{\"a\":[1,2],\"s\":\"x y\\\" z\\n\"}"
        );
        assert_eq!(
            JsonValue::parse(&super::compact(pretty)).unwrap(),
            JsonValue::parse(pretty).unwrap()
        );
    }

    use super::*;

    #[test]
    fn parses_receipt_shaped_documents_and_keeps_number_spelling() {
        let doc = r#"{"schema":"x.v1","qoi":[{"name":"temperature-max","value":312.5,"unit":"kelvin"}],"terms":[],"total":"unknown","ok":true,"none":null,"neg":-1e-3}"#;
        let value = JsonValue::parse(doc).expect("parses");
        assert_eq!(value.str_field("schema"), Some("x.v1"));
        let first = &value.get("qoi").unwrap().as_array().unwrap()[0];
        assert_eq!(first.f64_field("value"), Some(312.5));
        assert_eq!(first.get("value").unwrap().number_raw(), Some("312.5"));
        assert_eq!(value.get("neg").unwrap().number_raw(), Some("-1e-3"));
        assert_eq!(value.get("ok"), Some(&JsonValue::Bool(true)));
        assert_eq!(value.get("none"), Some(&JsonValue::Null));
        assert_eq!(value.path(&["qoi"]).unwrap().as_array().unwrap().len(), 1);
    }

    #[test]
    fn refuses_malformed_inputs() {
        for bad in [
            "",
            "{",
            "[1,]",
            "{\"a\":1,}",
            "{\"a\":1,\"a\":2}",
            "01",
            "1.",
            "NaN",
            "\"\\x\"",
            "{\"a\":1} x",
            "\"unterminated",
            "\"\\ud800\"",
        ] {
            assert!(JsonValue::parse(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn bounds_depth() {
        let deep = "[".repeat(MAX_DEPTH + 2) + &"]".repeat(MAX_DEPTH + 2);
        assert!(JsonValue::parse(&deep).is_err());
        let ok = "[".repeat(MAX_DEPTH) + &"]".repeat(MAX_DEPTH);
        assert!(JsonValue::parse(&ok).is_ok());
    }

    #[test]
    fn resolves_escapes_and_surrogates() {
        let value = JsonValue::parse(r#""a\"b\\c\n\u00e9\ud83d\ude00""#).expect("parses");
        assert_eq!(value.as_str(), Some("a\"b\\c\né😀"));
    }

    #[test]
    fn parses_multibyte_strings_control_errors_and_large_string_heavy_json_linearly() {
        let utf8 = JsonValue::parse(r#"{"k":"café Ω 😀","after":"x\nΩy","empty":""}"#)
            .expect("parses utf8");
        assert_eq!(utf8.str_field("k"), Some("café Ω 😀"));
        assert_eq!(utf8.str_field("after"), Some("x\nΩy"));
        assert_eq!(utf8.str_field("empty"), Some(""));

        let err = JsonValue::parse("\"ab\x07cd\"").unwrap_err();
        assert_eq!(err.offset, 3);

        // Regression for O(N^2) UTF-8 tail re-validation in `Parser::string`:
        // ~1.5 MiB of string-heavy JSON must parse cleanly in linear time.
        let mut big = String::with_capacity(1_600_000);
        big.push('[');
        for i in 0..25_000 {
            if i > 0 {
                big.push(',');
            }
            big.push_str("{\"probe\":\"platform.position\",\"val\":0.0018405,\"unit\":\"m\"}");
        }
        big.push(']');
        let parsed = JsonValue::parse(&big).expect("parses large string-heavy array");
        let items = parsed.as_array().expect("array");
        assert_eq!(items.len(), 25_000);
        assert_eq!(items[24_999].str_field("probe"), Some("platform.position"));
    }

    #[test]
    fn small_map_set_and_stable_sort_match_std_semantics() {
        // Stable sort preserves original order on equal keys.
        let mut pairs = vec![(2, 'a'), (1, 'b'), (2, 'c'), (0, 'd'), (1, 'e'), (2, 'f')];
        sort_slice_by(&mut pairs, |x, y| x.0.cmp(&y.0));
        assert_eq!(
            pairs,
            vec![(0, 'd'), (1, 'b'), (1, 'e'), (2, 'a'), (2, 'c'), (2, 'f')]
        );

        let mut nums = vec![3.5_f64, -1.0, 0.0, -0.0, 2.0];
        sort_f64_asc(&mut nums);
        assert_eq!(
            nums.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            vec![
                (-1.0_f64).to_bits(),
                (-0.0_f64).to_bits(),
                0.0_f64.to_bits(),
                2.0_f64.to_bits(),
                3.5_f64.to_bits()
            ]
        );
        sort_f64_desc(&mut nums);
        assert_eq!(nums[0], 3.5);
        assert_eq!(nums[4], -1.0);

        let mut map: SmallMap<String, i32> = SmallMap::new();
        assert_eq!(map.insert("b".to_owned(), 2), None);
        assert_eq!(map.insert("a".to_owned(), 1), None);
        assert_eq!(map.insert("b".to_owned(), 20), Some(2));
        *map.entry("c".to_owned()).or_insert(0) += 3;
        *map.entry("a".to_owned()).and_modify(|v| *v += 9).or_insert(0) += 1;
        assert_eq!(
            map.iter().map(|(k, &v)| (k.as_str(), v)).collect::<Vec<_>>(),
            vec![("a", 11), ("b", 20), ("c", 3)]
        );
        assert_eq!(map.get("b"), Some(&20));
        assert_eq!(map.remove("b"), Some(20));
        map.retain(|k, _| k != "c");
        assert_eq!(map.len(), 1);

        let a: SmallSet<&str> = ["b", "a", "c", "a"].into_iter().collect();
        let b: SmallSet<&str> = ["c", "d"].into_iter().collect();
        assert_eq!(a.iter().copied().collect::<Vec<_>>(), vec!["a", "b", "c"]);
        assert_eq!(a.difference(&b).copied().collect::<Vec<_>>(), vec!["a", "b"]);
        assert_eq!(a.intersection(&b).copied().collect::<Vec<_>>(), vec!["c"]);
    }
}
