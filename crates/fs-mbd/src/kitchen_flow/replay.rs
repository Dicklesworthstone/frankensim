//! Byte-free `fldt.catering.sim_replay.v1` canonical JSON codec, Pass-P9
//! congestion-contour numeric JSON export, pure-Rust FIPS 180-4 SHA-256,
//! Law V-L16 OEM denylist gate, and zero-PII / zero-video-bytes verifier.
//!
//! Zero `serde` dependencies; all object keys emit in deterministic sorted
//! order; strict depth (`<= 64`) and byte (`<= 64 MiB`) caps enforced.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::kitchen_flow::{
    ERGONOMIC_EVIDENCE_COLOR, ERGONOMIC_NO_CLAIM, KitchenFlowError, SpatialConflictEvent,
    SpatialSimReport,
};

/// Frozen canonical replay payload schema identifier.
pub const SIM_REPLAY_SCHEMA_ID: &str = "fldt.catering.sim_replay.v1";

/// Frozen Pass-P9 structured numeric congestion contour schema identifier.
pub const CONGESTION_CONTOUR_SCHEMA_ID: &str = "fldt.catering.congestion_contour.v1";

/// Maximum RFC 8259 JSON nesting depth admitted by the bounded replay parser.
pub const MAX_REPLAY_JSON_DEPTH: usize = 64;

/// Maximum UTF-8 JSON payload size (`64 MiB`) admitted by the bounded replay codec.
pub const MAX_REPLAY_JSON_BYTES: usize = 64 * 1024 * 1024;

/// Law V-L16 commercial kitchen OEM brand denylist (case-insensitive word-boundary scan).
pub const KITCHEN_OEM_DENYLIST: &[&str] = &[
    "vulcan",
    "garland",
    "pitco",
    "rational",
    "blodgett",
    "true",
    "hoshizaki",
    "manitowoc",
    "cambro",
    "alto-shaam",
    "hatco",
    "polyscience",
    "robot coupe",
    "hobart",
    "captiveaire",
    "turbochef",
    "merrychef",
    "star",
    "panasonic",
    "kolpak",
    "bally",
    "scotsman",
    "cleveland",
    "southbend",
];

/// Forbidden PII, biometric, or raw video/image byte tokens (CA Labor Code §435 /
/// `golden_cliphandle_no_bytes`).
pub const FORBIDDEN_PII_AND_BYTE_TOKENS: &[&str] = &[
    "employee_name",
    "full_name",
    "first_name",
    "last_name",
    "email",
    "phone_number",
    "ssn",
    "social_security",
    "face_embedding",
    "biometric",
    "video_bytes",
    "raw_video",
    "frame_jpeg",
    "frame_png",
    "data:image/",
    "data:video/",
    "base64,",
];

/// Forbidden raw HTML/SVG markup markers on structured congestion contour wire outputs
/// (FLDT Pass P9 zero-raw-SVG/HTML invariant).
pub const FORBIDDEN_WIRE_MARKUP_TOKENS: &[&str] = &[
    "<svg",
    "</svg>",
    "<html",
    "</html>",
    "<path",
    "<!doctype",
    "<script",
    "<div",
];

// ===========================================================================
// Pure-Rust FIPS 180-4 SHA-256 (for `org_catering_twin_scenarios.r2_replay_sha256`)
// ===========================================================================

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Compute FIPS 180-4 SHA-256 digest of arbitrary bytes in pure safe Rust.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = SHA256_H0;
    let bit_len = (data.len() as u64).wrapping_mul(8);

    let full_blocks = data.len() / 64;
    for b in 0..full_blocks {
        let block = &data[b * 64..(b + 1) * 64];
        sha256_compress(&mut h, block);
    }

    let rem = &data[full_blocks * 64..];
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let pad_len = if rem.len() + 1 + 8 <= 64 { 64 } else { 128 };
    tail[pad_len - 8..pad_len].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut h, &tail[..64]);
    if pad_len == 128 {
        sha256_compress(&mut h, &tail[64..128]);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha256_compress(h: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[i * 4],
            block[i * 4 + 1],
            block[i * 4 + 2],
            block[i * 4 + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

/// Compute 64-character lowercase hexadecimal SHA-256 digest of `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

// ===========================================================================
// Law V-L16, Zero-PII, Zero-Video-Bytes & Pass-P9 Markup Guards
// ===========================================================================

/// Scan text for any Law V-L16 commercial kitchen OEM brand token using
/// case-insensitive ASCII word-boundary matching.
#[must_use]
pub fn find_oem_brand_leak(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for &token in KITCHEN_OEM_DENYLIST {
        let mut start = 0usize;
        while let Some(rel) = lower[start..].find(token) {
            let pos = start + rel;
            let end = pos + token.len();
            let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
            let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return Some(token);
            }
            start = pos + 1;
        }
    }
    None
}

/// Scan text for forbidden PII, biometric, or raw video/image byte markers.
#[must_use]
pub fn find_pii_or_video_bytes_leak(text: &str) -> Option<&'static str> {
    let lower = text
        .to_ascii_lowercase()
        .replace("\"no_video_bytes\":true", "");
    for &token in FORBIDDEN_PII_AND_BYTE_TOKENS {
        if lower.contains(token) {
            return Some(token);
        }
    }
    None
}

/// Scan a wire payload for raw SVG/HTML markup forbidden by FLDT Pass P9.
#[must_use]
pub fn find_raw_markup_leak(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    for &token in FORBIDDEN_WIRE_MARKUP_TOKENS {
        if lower.contains(token) {
            return Some(token);
        }
    }
    None
}

/// Verify a generic vendor-agnostic archetype identifier matches `^(NSF|ARCH)-[A-Z0-9-]+$`.
#[must_use]
pub fn is_valid_generic_archetype_id(id: &str) -> bool {
    if id.len() > 96 {
        return false;
    }
    let Some(rest) = id.strip_prefix("NSF-").or_else(|| id.strip_prefix("ARCH-")) else {
        return false;
    };
    if rest.is_empty() || rest.starts_with('-') || rest.ends_with('-') || rest.contains("--") {
        return false;
    }
    rest.bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-')
}

/// Verify an arbitrary string identifier is free of Law V-L16 OEM brands and PII/video tokens.
pub fn validate_clean_wire_identifier(
    field: &'static str,
    value: &str,
) -> Result<(), KitchenFlowError> {
    if value.is_empty() || value.len() > 128 {
        return Err(KitchenFlowError::InvalidSpec {
            field,
            detail: "identifier must be non-empty and <= 128 bytes".to_string(),
        });
    }
    if let Some(token) = find_oem_brand_leak(value) {
        return Err(KitchenFlowError::OemBrandLeak { field, token });
    }
    if let Some(token) = find_pii_or_video_bytes_leak(value) {
        return Err(KitchenFlowError::PrivacyOrVideoBytesForbidden { field, token });
    }
    Ok(())
}

// ===========================================================================
// Bounded Zero-`serde` RFC 8259 Canonical JSON Codec
// ===========================================================================

/// Pure-Rust canonical JSON DOM with sorted object keys (`BTreeMap`).
#[derive(Debug, Clone, PartialEq)]
pub enum ReplayJsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Exact 64-bit signed integer.
    Int(i64),
    /// Finite IEEE-754 floating-point number.
    Float(f64),
    /// Valid UTF-8 string.
    String(String),
    /// Ordered array.
    Array(Vec<ReplayJsonValue>),
    /// Deterministic sorted-key object.
    Object(BTreeMap<String, ReplayJsonValue>),
}

/// Recursively audit every key and string value in a parsed JSON DOM for
/// Law V-L16 OEM brand tokens and PII/video-byte markers (ignoring JSON
/// boolean literals `true`/`false` so `true` never false-positives!).
pub fn assert_replay_json_clean(value: &ReplayJsonValue) -> Result<(), KitchenFlowError> {
    match value {
        ReplayJsonValue::String(s) => {
            if let Some(token) = find_oem_brand_leak(s) {
                return Err(KitchenFlowError::OemBrandLeak {
                    field: "replay_json_string",
                    token,
                });
            }
            if let Some(token) = find_pii_or_video_bytes_leak(s) {
                return Err(KitchenFlowError::PrivacyOrVideoBytesForbidden {
                    field: "replay_json_string",
                    token,
                });
            }
            Ok(())
        }
        ReplayJsonValue::Array(items) => {
            for item in items {
                assert_replay_json_clean(item)?;
            }
            Ok(())
        }
        ReplayJsonValue::Object(map) => {
            for (k, v) in map {
                if let Some(token) = find_oem_brand_leak(k) {
                    return Err(KitchenFlowError::OemBrandLeak {
                        field: "replay_json_key",
                        token,
                    });
                }
                let is_safe_no_video_attestation =
                    k == "no_video_bytes" && matches!(v, ReplayJsonValue::Bool(true));
                if !is_safe_no_video_attestation
                    && let Some(token) = find_pii_or_video_bytes_leak(k)
                {
                    return Err(KitchenFlowError::PrivacyOrVideoBytesForbidden {
                        field: "replay_json_key",
                        token,
                    });
                }
                assert_replay_json_clean(v)?;
            }
            Ok(())
        }
        ReplayJsonValue::Null
        | ReplayJsonValue::Bool(_)
        | ReplayJsonValue::Int(_)
        | ReplayJsonValue::Float(_) => Ok(()),
    }
}

/// Write a canonical compact RFC 8259 JSON string (sorted keys, zero trailing whitespace).
pub fn write_canonical_json(value: &ReplayJsonValue) -> Result<String, KitchenFlowError> {
    let mut out = String::new();
    write_value(value, &mut out, 0)?;
    if out.len() > MAX_REPLAY_JSON_BYTES {
        return Err(KitchenFlowError::ReplayCodec {
            detail: format!(
                "serialized payload {} bytes exceeds ceiling {MAX_REPLAY_JSON_BYTES}",
                out.len()
            ),
        });
    }
    Ok(out)
}

fn write_value(
    value: &ReplayJsonValue,
    out: &mut String,
    depth: usize,
) -> Result<(), KitchenFlowError> {
    if depth > MAX_REPLAY_JSON_DEPTH {
        return Err(KitchenFlowError::ReplayCodec {
            detail: format!("JSON depth exceeded {MAX_REPLAY_JSON_DEPTH}"),
        });
    }
    match value {
        ReplayJsonValue::Null => out.push_str("null"),
        ReplayJsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        ReplayJsonValue::Int(i) => {
            let _ = write!(out, "{i}");
        }
        ReplayJsonValue::Float(x) => {
            if !x.is_finite() {
                return Err(KitchenFlowError::ReplayCodec {
                    detail: "non-finite float cannot be serialized to canonical JSON".to_string(),
                });
            }
            let normalized = if *x == 0.0 { 0.0 } else { *x };
            let _ = write!(out, "{normalized}");
        }
        ReplayJsonValue::String(s) => write_json_string(out, s),
        ReplayJsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_value(item, out, depth + 1)?;
            }
            out.push(']');
        }
        ReplayJsonValue::Object(map) => {
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_string(out, k);
                out.push(':');
                write_value(v, out, depth + 1)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c <= '\u{1f}' => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parse bounded RFC 8259 JSON with strict depth (`<= 64`), byte (`<= 64 MiB`),
/// finiteness, and duplicate-key refusal.
pub fn parse_canonical_json(input: &str) -> Result<ReplayJsonValue, KitchenFlowError> {
    if input.len() > MAX_REPLAY_JSON_BYTES {
        return Err(KitchenFlowError::ReplayCodec {
            detail: format!(
                "input JSON ({} bytes) exceeds limit {MAX_REPLAY_JSON_BYTES}",
                input.len()
            ),
        });
    }
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(KitchenFlowError::ReplayCodec {
            detail: format!("trailing bytes at offset {}", parser.pos),
        });
    }
    Ok(value)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<ReplayJsonValue, KitchenFlowError> {
        if depth > MAX_REPLAY_JSON_DEPTH {
            return Err(KitchenFlowError::ReplayCodec {
                detail: format!(
                    "JSON depth limit {MAX_REPLAY_JSON_DEPTH} exceeded at {}",
                    self.pos
                ),
            });
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(KitchenFlowError::ReplayCodec {
                detail: format!("unexpected EOF at {}", self.pos),
            });
        };
        match b {
            b'n' => {
                self.expect_literal(b"null")?;
                Ok(ReplayJsonValue::Null)
            }
            b't' => {
                self.expect_literal(b"true")?;
                Ok(ReplayJsonValue::Bool(true))
            }
            b'f' => {
                self.expect_literal(b"false")?;
                Ok(ReplayJsonValue::Bool(false))
            }
            b'"' => Ok(ReplayJsonValue::String(self.parse_string()?)),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(KitchenFlowError::ReplayCodec {
                detail: format!("unexpected byte 0x{other:02x} at {}", self.pos),
            }),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), KitchenFlowError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(KitchenFlowError::ReplayCodec {
                detail: format!("invalid literal at {}", self.pos),
            })
        }
    }

    fn parse_string(&mut self) -> Result<String, KitchenFlowError> {
        if self.peek() != Some(b'"') {
            return Err(KitchenFlowError::ReplayCodec {
                detail: format!("expected '\"' at {}", self.pos),
            });
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| KitchenFlowError::ReplayCodec {
                        detail: format!("unterminated escape at {}", self.pos),
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self.bytes.get(self.pos..self.pos + 4).ok_or_else(|| {
                                KitchenFlowError::ReplayCodec {
                                    detail: format!("truncated \\u escape at {}", self.pos),
                                }
                            })?;
                            let hex_str = core::str::from_utf8(hex).map_err(|_| {
                                KitchenFlowError::ReplayCodec {
                                    detail: format!("non-utf8 \\u escape at {}", self.pos),
                                }
                            })?;
                            let code = u32::from_str_radix(hex_str, 16).map_err(|_| {
                                KitchenFlowError::ReplayCodec {
                                    detail: format!("invalid \\u hex at {}", self.pos),
                                }
                            })?;
                            let ch = char::from_u32(code).ok_or_else(|| {
                                KitchenFlowError::ReplayCodec {
                                    detail: format!("invalid unicode scalar at {}", self.pos),
                                }
                            })?;
                            self.pos += 4;
                            out.push(ch);
                        }
                        _ => {
                            return Err(KitchenFlowError::ReplayCodec {
                                detail: format!("unknown string escape at {}", self.pos),
                            });
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(KitchenFlowError::ReplayCodec {
                        detail: format!("unescaped control char at {}", self.pos),
                    });
                }
                c if c < 0x80 => {
                    out.push(c as char);
                    self.pos += 1;
                }
                lead => {
                    // Advance one full multi-byte UTF-8 scalar in O(1) without
                    // re-validating the entire remaining JSON suffix.
                    let width = if (lead & 0xE0) == 0xC0 {
                        2
                    } else if (lead & 0xF0) == 0xE0 {
                        3
                    } else if (lead & 0xF8) == 0xF0 {
                        4
                    } else {
                        return Err(KitchenFlowError::ReplayCodec {
                            detail: format!("invalid UTF-8 leading byte at {}", self.pos),
                        });
                    };
                    let slice = self.bytes.get(self.pos..self.pos + width).ok_or_else(|| {
                        KitchenFlowError::ReplayCodec {
                            detail: format!("truncated UTF-8 sequence in string at {}", self.pos),
                        }
                    })?;
                    let s =
                        core::str::from_utf8(slice).map_err(|_| KitchenFlowError::ReplayCodec {
                            detail: format!("invalid UTF-8 in string at {}", self.pos),
                        })?;
                    let ch = s
                        .chars()
                        .next()
                        .ok_or_else(|| KitchenFlowError::ReplayCodec {
                            detail: format!("unexpected EOF in string at {}", self.pos),
                        })?;
                    out.push(ch);
                    self.pos += width;
                }
            }
        }
        Err(KitchenFlowError::ReplayCodec {
            detail: format!("unterminated string at {}", self.pos),
        })
    }

    fn parse_number(&mut self) -> Result<ReplayJsonValue, KitchenFlowError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        let digits_start = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(KitchenFlowError::ReplayCodec {
                detail: format!("invalid number at {start}"),
            });
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(KitchenFlowError::ReplayCodec {
                    detail: format!("missing fractional digits at {start}"),
                });
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(KitchenFlowError::ReplayCodec {
                    detail: format!("missing exponent digits at {start}"),
                });
            }
        }
        let raw = core::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
            KitchenFlowError::ReplayCodec {
                detail: format!("invalid UTF-8 number at {start}"),
            }
        })?;
        if !is_float {
            if let Ok(i) = raw.parse::<i64>() {
                return Ok(ReplayJsonValue::Int(i));
            }
        }
        let x = raw
            .parse::<f64>()
            .map_err(|_| KitchenFlowError::ReplayCodec {
                detail: format!("unparseable float {raw:?} at {start}"),
            })?;
        if !x.is_finite() {
            return Err(KitchenFlowError::ReplayCodec {
                detail: format!("non-finite float at {start}"),
            });
        }
        Ok(ReplayJsonValue::Float(if x == 0.0 { 0.0 } else { x }))
    }

    fn parse_array(&mut self, depth: usize) -> Result<ReplayJsonValue, KitchenFlowError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(ReplayJsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(ReplayJsonValue::Array(items));
                }
                _ => {
                    return Err(KitchenFlowError::ReplayCodec {
                        detail: format!("expected ',' or ']' at {}", self.pos),
                    });
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<ReplayJsonValue, KitchenFlowError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(ReplayJsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(KitchenFlowError::ReplayCodec {
                    detail: format!("expected ':' after key {key:?} at {}", self.pos),
                });
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key.clone(), val).is_some() {
                return Err(KitchenFlowError::ReplayCodec {
                    detail: format!("duplicate JSON key {key:?} at {}", self.pos),
                });
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(ReplayJsonValue::Object(map));
                }
                _ => {
                    return Err(KitchenFlowError::ReplayCodec {
                        detail: format!("expected ',' or '}}' at {}", self.pos),
                    });
                }
            }
        }
    }
}

// ===========================================================================
// `fldt.catering.sim_replay.v1` Replay & Pass-P9 Contour Data Structures
// ===========================================================================

/// Sampled integer-millimetre cook pose in one replay frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayActorSample {
    /// Anonymous non-PII cook role identifier (e.g. `"cook-1"`).
    pub actor_id: String,
    /// X coordinate [mm].
    pub x_mm: i32,
    /// Y coordinate [mm].
    pub y_mm: i32,
    /// Heading angle [mrad].
    pub theta_mrad: i32,
    /// Currently executing task ID, or `"idle"`.
    pub active_task_id: String,
    /// Carried load mass scaled by 10 (`kg * 10`).
    pub carrying_kg_x10: i64,
    /// Estimated L5/S1 lumbar torque proxy scaled by 10 (`N*m * 10`, `Color::Estimated`).
    pub lumbar_torque_nm_x10: i64,
    /// True if currently executing an aisle yield / doorway wait.
    pub yielding: bool,
}

/// Sampled integer-millimetre rolling speed-rack pose in one replay frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayRackSample {
    /// Generic speed-rack identifier.
    pub rack_id: String,
    /// Center X coordinate [mm].
    pub x_mm: i32,
    /// Center Y coordinate [mm].
    pub y_mm: i32,
    /// Heading angle [mrad].
    pub theta_mrad: i32,
    /// Loaded sheet/hotel pan count.
    pub pan_count: u16,
}

/// Sampled appliance door state synchronized with `KM4.2` `StratifiedOpening` `u(t)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayDoorSample {
    /// Door identifier.
    pub door_id: String,
    /// Door class wire name (`"combi_door"`, `"walk_in_door"`, etc.).
    pub kind: String,
    /// Instantaneous opening fraction in milli-units (`0..=1000`).
    pub u_milli: u16,
    /// Instantaneous door azimuth angle [mrad].
    pub angle_mrad: i32,
    /// Instantaneous Gosney–Olama thermal infiltration magnitude [W].
    pub infiltration_w: i64,
}

/// Sampled thermal-zone scalar band for replay overlay (zero video bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayThermalZoneSample {
    /// Zone identifier (e.g. `"kitchen-ambient"`, `"walk-in-1"`).
    pub zone_id: String,
    /// Representative temperature in tenths of a degree Celsius (`deci-C`).
    pub temp_deci_c: i32,
    /// Discrete thermal band tag (`"nominal"`, `"warm"`, `"hot"`, `"cold_excursion"`).
    pub band: String,
}

/// One sampled frame of `fldt.catering.sim_replay.v1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayFrameV1 {
    /// Simulation timestamp [ms].
    pub t_ms: u64,
    /// Cook poses and active task IDs.
    pub actors: Vec<ReplayActorSample>,
    /// Rolling `20.5" x 26"` speed-rack poses.
    pub racks: Vec<ReplayRackSample>,
    /// Dynamic appliance door angles and infiltration power.
    pub doors: Vec<ReplayDoorSample>,
    /// Thermal zone scalar bands.
    pub thermal_zones: Vec<ReplayThermalZoneSample>,
}

/// Complete byte-free `fldt.catering.sim_replay.v1` replay payload.
#[derive(Debug, Clone, PartialEq)]
pub struct SimReplayPayloadV1 {
    /// Scenario identifier (Law V-L16 & zero-PII verified).
    pub scenario_id: String,
    /// Room shell width [mm].
    pub room_width_mm: i32,
    /// Room shell depth [mm].
    pub room_depth_mm: i32,
    /// Simulation timestep [ms].
    pub dt_ms: u64,
    /// Replay sampling interval [ms].
    pub sample_interval_ms: u64,
    /// Realized shift metrics summary.
    pub report: SpatialSimReport,
    /// Structured conflict events logged during the shift.
    pub conflict_events: Vec<SpatialConflictEvent>,
    /// Ordered sampled frames.
    pub frames: Vec<ReplayFrameV1>,
}

/// Structured numeric congestion-heatmap contour artifact (FLDT Pass P9 — strictly
/// zero raw SVG/HTML on wire).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CongestionContourGridV1 {
    /// Scenario identifier.
    pub scenario_id: String,
    /// Number of X cells.
    pub nx: usize,
    /// Number of Y cells.
    pub ny: usize,
    /// Square grid cell size [mm].
    pub cell_size_mm: u32,
    /// Grid origin X [mm].
    pub origin_x_mm: i32,
    /// Grid origin Y [mm].
    pub origin_y_mm: i32,
    /// Row-major `ny * nx` congestion flux in milli-(agent*s/m^2).
    pub flux_milli_agent_s_per_m2: Vec<u64>,
    /// Row-major `ny * nx` spatial conflict event count per cell.
    pub conflict_counts: Vec<u32>,
    /// Extracted numeric iso-contour threshold levels (`(threshold_milli, [(ix, iy), ...])`).
    pub iso_levels: Vec<(u64, Vec<(u32, u32)>)>,
}

/// Encoded canonical replay payload paired with its FIPS 180-4 SHA-256 digest
/// for `org_catering_twin_scenarios.r2_replay_sha256`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedReplayArtifactV1 {
    /// Canonical RFC 8259 JSON bytes (UTF-8, sorted keys, zero `serde`).
    pub canonical_json: String,
    /// 64-character lowercase hexadecimal SHA-256 digest of `canonical_json`.
    pub r2_replay_sha256: String,
}

impl SimReplayPayloadV1 {
    /// Serialize into canonical zero-`serde` `fldt.catering.sim_replay.v1` JSON,
    /// enforcing Law V-L16 OEM cleanliness, zero PII, zero video bytes, and
    /// computing its exact FIPS 180-4 SHA-256 digest.
    pub fn to_canonical_artifact(&self) -> Result<EncodedReplayArtifactV1, KitchenFlowError> {
        let dom = self.to_json_value();
        assert_replay_json_clean(&dom)?;
        let canonical_json = write_canonical_json(&dom)?;
        // Secondary roundtrip safety check on emitted bytes for raw video/markup markers.
        if let Some(token) = find_pii_or_video_bytes_leak(&canonical_json) {
            return Err(KitchenFlowError::PrivacyOrVideoBytesForbidden {
                field: "canonical_replay_json",
                token,
            });
        }
        let r2_replay_sha256 = sha256_hex(canonical_json.as_bytes());
        Ok(EncodedReplayArtifactV1 {
            canonical_json,
            r2_replay_sha256,
        })
    }

    /// Build the sorted-key [`ReplayJsonValue`] DOM for `fldt.catering.sim_replay.v1`.
    #[must_use]
    pub fn to_json_value(&self) -> ReplayJsonValue {
        let mut root = BTreeMap::new();
        root.insert(
            "schema".to_string(),
            ReplayJsonValue::String(SIM_REPLAY_SCHEMA_ID.to_string()),
        );
        root.insert(
            "scenario_id".to_string(),
            ReplayJsonValue::String(self.scenario_id.clone()),
        );
        root.insert("no_video_bytes".to_string(), ReplayJsonValue::Bool(true));
        root.insert("no_pii".to_string(), ReplayJsonValue::Bool(true));
        root.insert(
            "ergonomic_evidence_color".to_string(),
            ReplayJsonValue::String(ERGONOMIC_EVIDENCE_COLOR.to_string()),
        );
        root.insert(
            "ergonomic_disclaimer".to_string(),
            ReplayJsonValue::String(ERGONOMIC_NO_CLAIM.to_string()),
        );
        root.insert(
            "room_width_mm".to_string(),
            ReplayJsonValue::Int(i64::from(self.room_width_mm)),
        );
        root.insert(
            "room_depth_mm".to_string(),
            ReplayJsonValue::Int(i64::from(self.room_depth_mm)),
        );
        root.insert("dt_ms".to_string(), ReplayJsonValue::Int(self.dt_ms as i64));
        root.insert(
            "sample_interval_ms".to_string(),
            ReplayJsonValue::Int(self.sample_interval_ms as i64),
        );

        let mut metrics = BTreeMap::new();
        metrics.insert(
            "p50_dock_out_tick".to_string(),
            ReplayJsonValue::Int(self.report.p50_dock_out_tick as i64),
        );
        metrics.insert(
            "p95_dock_out_tick".to_string(),
            ReplayJsonValue::Int(self.report.p95_dock_out_tick as i64),
        );
        metrics.insert(
            "tropical_makespan_ms".to_string(),
            ReplayJsonValue::Int((self.report.critical_path.makespan_s * 1000.0).round() as i64),
        );
        metrics.insert(
            "steps_per_100_meals_x10".to_string(),
            ReplayJsonValue::Int((self.report.steps_per_100_meals * 10.0).round() as i64),
        );
        metrics.insert(
            "pivot_vs_step_ratio_milli".to_string(),
            ReplayJsonValue::Int((self.report.pivot_vs_step_ratio * 1000.0).round() as i64),
        );
        metrics.insert(
            "door_conflict_dwell_ms".to_string(),
            ReplayJsonValue::Int((self.report.door_conflict_dwell_s * 1000.0).round() as i64),
        );
        metrics.insert(
            "total_door_open_s_x100".to_string(),
            ReplayJsonValue::Int((self.report.total_door_open_integral_s * 100.0).round() as i64),
        );
        metrics.insert(
            "total_infiltration_btu_x10".to_string(),
            ReplayJsonValue::Int((self.report.total_infiltration_btu * 10.0).round() as i64),
        );
        metrics.insert(
            "aisle_yield_ms".to_string(),
            ReplayJsonValue::Int((self.report.total_aisle_yield_s * 1000.0).round() as i64),
        );
        metrics.insert(
            "max_penetration_um".to_string(),
            ReplayJsonValue::Int((self.report.max_penetration_mm * 1000.0).round() as i64),
        );
        metrics.insert(
            "peak_lumbar_torque_nm_x10".to_string(),
            ReplayJsonValue::Int((self.report.peak_lumbar_torque_nm * 10.0).round() as i64),
        );
        root.insert("metrics".to_string(), ReplayJsonValue::Object(metrics));

        let events_json = self
            .conflict_events
            .iter()
            .map(|ev| {
                let mut m = BTreeMap::new();
                m.insert("t_ms".to_string(), ReplayJsonValue::Int(ev.t_ms as i64));
                m.insert(
                    "kind".to_string(),
                    ReplayJsonValue::String(ev.kind.wire_name().to_string()),
                );
                m.insert(
                    "actor_id".to_string(),
                    ReplayJsonValue::String(ev.actor_id.clone()),
                );
                m.insert(
                    "blocker_id".to_string(),
                    ReplayJsonValue::String(ev.blocker_id.clone()),
                );
                m.insert("x_mm".to_string(), ReplayJsonValue::Int(i64::from(ev.x_mm)));
                m.insert("y_mm".to_string(), ReplayJsonValue::Int(i64::from(ev.y_mm)));
                m.insert(
                    "duration_ms".to_string(),
                    ReplayJsonValue::Int(ev.duration_ms as i64),
                );
                ReplayJsonValue::Object(m)
            })
            .collect();
        root.insert(
            "conflict_events".to_string(),
            ReplayJsonValue::Array(events_json),
        );

        let frames_json = self
            .frames
            .iter()
            .map(|fr| {
                let mut fobj = BTreeMap::new();
                fobj.insert("t_ms".to_string(), ReplayJsonValue::Int(fr.t_ms as i64));

                let actors = fr
                    .actors
                    .iter()
                    .map(|a| {
                        let mut ao = BTreeMap::new();
                        ao.insert(
                            "active_task_id".to_string(),
                            ReplayJsonValue::String(a.active_task_id.clone()),
                        );
                        ao.insert(
                            "carrying_kg_x10".to_string(),
                            ReplayJsonValue::Int(a.carrying_kg_x10),
                        );
                        ao.insert(
                            "id".to_string(),
                            ReplayJsonValue::String(a.actor_id.clone()),
                        );
                        ao.insert(
                            "lumbar_torque_nm_x10".to_string(),
                            ReplayJsonValue::Int(a.lumbar_torque_nm_x10),
                        );
                        ao.insert(
                            "theta_mrad".to_string(),
                            ReplayJsonValue::Int(i64::from(a.theta_mrad)),
                        );
                        ao.insert("x_mm".to_string(), ReplayJsonValue::Int(i64::from(a.x_mm)));
                        ao.insert("y_mm".to_string(), ReplayJsonValue::Int(i64::from(a.y_mm)));
                        ao.insert("yielding".to_string(), ReplayJsonValue::Bool(a.yielding));
                        ReplayJsonValue::Object(ao)
                    })
                    .collect();
                fobj.insert("actors".to_string(), ReplayJsonValue::Array(actors));

                let racks = fr
                    .racks
                    .iter()
                    .map(|r| {
                        let mut ro = BTreeMap::new();
                        ro.insert("id".to_string(), ReplayJsonValue::String(r.rack_id.clone()));
                        ro.insert(
                            "pan_count".to_string(),
                            ReplayJsonValue::Int(i64::from(r.pan_count)),
                        );
                        ro.insert(
                            "theta_mrad".to_string(),
                            ReplayJsonValue::Int(i64::from(r.theta_mrad)),
                        );
                        ro.insert("x_mm".to_string(), ReplayJsonValue::Int(i64::from(r.x_mm)));
                        ro.insert("y_mm".to_string(), ReplayJsonValue::Int(i64::from(r.y_mm)));
                        ReplayJsonValue::Object(ro)
                    })
                    .collect();
                fobj.insert("racks".to_string(), ReplayJsonValue::Array(racks));

                let doors = fr
                    .doors
                    .iter()
                    .map(|d| {
                        let mut dobj = BTreeMap::new();
                        dobj.insert(
                            "angle_mrad".to_string(),
                            ReplayJsonValue::Int(i64::from(d.angle_mrad)),
                        );
                        dobj.insert("id".to_string(), ReplayJsonValue::String(d.door_id.clone()));
                        dobj.insert(
                            "infiltration_w".to_string(),
                            ReplayJsonValue::Int(d.infiltration_w),
                        );
                        dobj.insert("kind".to_string(), ReplayJsonValue::String(d.kind.clone()));
                        dobj.insert(
                            "u_milli".to_string(),
                            ReplayJsonValue::Int(i64::from(d.u_milli)),
                        );
                        ReplayJsonValue::Object(dobj)
                    })
                    .collect();
                fobj.insert("doors".to_string(), ReplayJsonValue::Array(doors));

                let zones = fr
                    .thermal_zones
                    .iter()
                    .map(|z| {
                        let mut zo = BTreeMap::new();
                        zo.insert("band".to_string(), ReplayJsonValue::String(z.band.clone()));
                        zo.insert(
                            "temp_deci_c".to_string(),
                            ReplayJsonValue::Int(i64::from(z.temp_deci_c)),
                        );
                        zo.insert(
                            "zone_id".to_string(),
                            ReplayJsonValue::String(z.zone_id.clone()),
                        );
                        ReplayJsonValue::Object(zo)
                    })
                    .collect();
                fobj.insert("thermal_zones".to_string(), ReplayJsonValue::Array(zones));

                ReplayJsonValue::Object(fobj)
            })
            .collect();
        root.insert("frames".to_string(), ReplayJsonValue::Array(frames_json));

        ReplayJsonValue::Object(root)
    }
}

impl CongestionContourGridV1 {
    /// Serialize into canonical Pass-P9 structured numeric congestion contour JSON,
    /// strictly verifying zero raw SVG/HTML markup, zero OEM leaks, and zero PII.
    pub fn to_canonical_json(&self) -> Result<String, KitchenFlowError> {
        let mut root = BTreeMap::new();
        root.insert(
            "schema".to_string(),
            ReplayJsonValue::String(CONGESTION_CONTOUR_SCHEMA_ID.to_string()),
        );
        root.insert(
            "scenario_id".to_string(),
            ReplayJsonValue::String(self.scenario_id.clone()),
        );
        root.insert("nx".to_string(), ReplayJsonValue::Int(self.nx as i64));
        root.insert("ny".to_string(), ReplayJsonValue::Int(self.ny as i64));
        root.insert(
            "cell_size_mm".to_string(),
            ReplayJsonValue::Int(i64::from(self.cell_size_mm)),
        );
        root.insert(
            "origin_x_mm".to_string(),
            ReplayJsonValue::Int(i64::from(self.origin_x_mm)),
        );
        root.insert(
            "origin_y_mm".to_string(),
            ReplayJsonValue::Int(i64::from(self.origin_y_mm)),
        );
        root.insert(
            "flux_milli_agent_s_per_m2".to_string(),
            ReplayJsonValue::Array(
                self.flux_milli_agent_s_per_m2
                    .iter()
                    .map(|&v| ReplayJsonValue::Int(v as i64))
                    .collect(),
            ),
        );
        root.insert(
            "conflict_counts".to_string(),
            ReplayJsonValue::Array(
                self.conflict_counts
                    .iter()
                    .map(|&v| ReplayJsonValue::Int(i64::from(v)))
                    .collect(),
            ),
        );

        let levels = self
            .iso_levels
            .iter()
            .map(|(threshold, cells)| {
                let mut lobj = BTreeMap::new();
                lobj.insert(
                    "threshold_milli".to_string(),
                    ReplayJsonValue::Int(*threshold as i64),
                );
                let cell_arr = cells
                    .iter()
                    .map(|&(ix, iy)| {
                        ReplayJsonValue::Array(vec![
                            ReplayJsonValue::Int(i64::from(ix)),
                            ReplayJsonValue::Int(i64::from(iy)),
                        ])
                    })
                    .collect();
                lobj.insert("cells".to_string(), ReplayJsonValue::Array(cell_arr));
                ReplayJsonValue::Object(lobj)
            })
            .collect();
        root.insert("iso_levels".to_string(), ReplayJsonValue::Array(levels));

        let dom = ReplayJsonValue::Object(root);
        assert_replay_json_clean(&dom)?;
        let text = write_canonical_json(&dom)?;
        if let Some(markup) = find_raw_markup_leak(&text) {
            return Err(KitchenFlowError::RawMarkupForbidden { token: markup });
        }
        Ok(text)
    }
}
