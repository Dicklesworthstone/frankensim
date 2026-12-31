//! Pure `KitchenAssembly` and `CulinaryGesture` canonical JSON IR (KM6.3).
//!
//! Zero external serialization dependencies (`serde`-free), zero new Cargo
//! edges on `fs-scenario`, `#![forbid(unsafe_code)]`, deterministic `fs_math::det`
//! arithmetic only, and fail-closed Law V-L16 commercial kitchen OEM brand
//! sanitization.
//!
//! Provides:
//! - Bounded RFC 8259 canonical JSON parser & writer (`MAX_KITCHEN_JSON_DEPTH = 64`,
//!   `MAX_KITCHEN_JSON_BYTES = 64 MiB`, duplicate-key refusal, non-finite refusal,
//!   deterministic sorted-key emission, BLAKE3 digest stability).
//! - Domain-general `KitchenAssembly` IR: `FixedShellLayer`, ISA elevation-derived
//!   barometric pressure `barometric_pressure_pa(z)`, ambient climate, Type I/II
//!   exhaust hoods, 1-phase/3-phase NEC 210.20 continuous-load electrical circuits
//!   (`sqrt(3)` for 3-phase), NG/LPG gas headers, generic `^(NSF|ARCH)-[A-Z0-9-]+$`
//!   fixtures, `WalkInPhysicalSpec`, `CarrierTransitBatchInput`, cookware vessels,
//!   and initial food batches.
//! - `CulinaryGesture` timelines (timed & guard-triggered) lowering cleanly to
//!   `TimeSignal` control profiles and KM6.2-compatible `KitchenEpochPlan` descriptors.
//! - Physical compatibility validator emitting ranked `KitchenCompileDiagnostic`s.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

use fs_blake3::{ContentHash, hash_domain};
use fs_math::det;
use fs_qty::Dims;

use crate::signal::{Interp, TimeSignal};

/// Frozen `scenario.kitchen` wire schema version (registered in `schema-policy.json`).
pub const KITCHEN_ASSEMBLY_SCHEMA_VERSION: u32 = 1;

/// Domain-separated BLAKE3 content-hash tag for canonical kitchen assembly JSON bytes.
pub const KITCHEN_ASSEMBLY_HASH_DOMAIN: &str = "org.frankensim.fs-scenario.kitchen-assembly.v1";

/// Maximum RFC 8259 JSON nesting depth admitted by the bounded kitchen parser.
pub const MAX_KITCHEN_JSON_DEPTH: usize = 64;

/// Maximum UTF-8 JSON payload size (64 MiB) admitted by the bounded kitchen codec.
pub const MAX_KITCHEN_JSON_BYTES: usize = 64 * 1024 * 1024;

/// ISA standard sea-level atmospheric pressure [Pa].
pub const SEA_LEVEL_PRESSURE_PA: f64 = 101_325.0;

/// Maximum safe setpoint for PTFE-coated nonstick cookware (`260.0 C = 533.15 K`).
pub const PTFE_MAX_SETPOINT_K: f64 = 533.15;

/// NEC 210.20 continuous-load derating factor (80% of circuit ampacity).
pub const NEC_CONTINUOUS_LOAD_FACTOR: f64 = 0.80;

/// Standard natural-gas commercial manifold pressure (`4.0 in W.C.` in Pa).
pub const NG_STANDARD_WC_PA: f64 = 996.35;

/// Standard LPG/propane commercial manifold pressure (`10.0 in W.C.` in Pa).
pub const LPG_STANDARD_WC_PA: f64 = 2_490.89;

/// Former Law V-L16 commercial kitchen OEM brand denylist, now empty.
///
/// The owner lifted V-L16 on 2026-11-28: equipment may be named by make and
/// model so screens can use that model's own specs. Nothing is refused for
/// naming a brand; [`find_oem_brand_leak`] and the `assert_*_oem_clean` gates
/// therefore never match. (The old list also refused the plain words "true"
/// and "star".)
pub const KITCHEN_OEM_DENYLIST: &[&str] = &[];

const DIMS_TEMP: Dims = Dims([0, 0, 0, 1, 0, 0]);

// ===========================================================================
// Errors & Diagnostics
// ===========================================================================

/// Typed errors raised by the bounded RFC 8259 kitchen JSON codec, schema gates,
/// Law V-L16 OEM gate, and lowering path.
#[derive(Debug, Clone, PartialEq)]
pub enum KitchenIrError {
    /// Input or serialized JSON exceeds `MAX_KITCHEN_JSON_BYTES`.
    PayloadTooLarge {
        /// Observed byte length.
        bytes: usize,
        /// Admitted byte ceiling.
        limit: usize,
    },
    /// JSON nesting depth exceeded `MAX_KITCHEN_JSON_DEPTH`.
    DepthLimitExceeded {
        /// Byte offset where depth exceeded the limit.
        offset: usize,
        /// Admitted depth ceiling.
        limit: usize,
    },
    /// A JSON object declared the same member key more than once.
    DuplicateKey {
        /// Structural JSON path of the offending object.
        path: String,
        /// Duplicated key string.
        key: String,
    },
    /// A numeric value was NaN, infinite, or outside representable IEEE-754 bounds.
    NonFiniteNumber {
        /// Structural JSON path or field context.
        path: String,
    },
    /// Malformed RFC 8259 JSON syntax.
    JsonSyntax {
        /// Byte offset of the syntax violation.
        offset: usize,
        /// Explanation of the failure.
        detail: String,
    },
    /// Document `schema_version` does not match `KITCHEN_ASSEMBLY_SCHEMA_VERSION`.
    UnsupportedSchemaVersion {
        /// Found schema version.
        found: u32,
        /// Supported schema version.
        expected: u32,
    },
    /// Structural schema violation while decoding a `KitchenAssembly`.
    SchemaField {
        /// Structural field path.
        path: String,
        /// Diagnosis.
        detail: String,
    },
    /// Law V-L16 refusal: an OEM brand token appeared in a wire payload.
    OemBrandLeak {
        /// Matched forbidden OEM token.
        token: &'static str,
    },
    /// Elevation was non-finite or outside the valid ISA troposphere domain.
    InvalidElevation {
        /// Supplied elevation in metres.
        elevation_m: f64,
    },
    /// Physical compatibility or validation failure.
    ValidationFailed {
        /// Ordered diagnostics describing every violation.
        diagnostics: Vec<KitchenCompileDiagnostic>,
    },
}

impl fmt::Display for KitchenIrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge { bytes, limit } => {
                write!(
                    f,
                    "kitchen JSON payload ({bytes} bytes) exceeds limit {limit}"
                )
            }
            Self::DepthLimitExceeded { offset, limit } => {
                write!(
                    f,
                    "kitchen JSON depth exceeded limit {limit} at byte {offset}"
                )
            }
            Self::DuplicateKey { path, key } => {
                write!(f, "duplicate JSON key {key:?} at {path}")
            }
            Self::NonFiniteNumber { path } => {
                write!(f, "non-finite number at {path}")
            }
            Self::JsonSyntax { offset, detail } => {
                write!(f, "JSON syntax error at byte {offset}: {detail}")
            }
            Self::UnsupportedSchemaVersion { found, expected } => {
                write!(
                    f,
                    "unsupported kitchen schema_version {found} (expected {expected})"
                )
            }
            Self::SchemaField { path, detail } => {
                write!(f, "kitchen schema error at {path}: {detail}")
            }
            Self::OemBrandLeak { token } => {
                write!(
                    f,
                    "Law V-L16 refusal: forbidden OEM brand token {token:?} detected in wire payload"
                )
            }
            Self::InvalidElevation { elevation_m } => {
                write!(
                    f,
                    "elevation {elevation_m} m is outside valid ISA troposphere bounds [-500, 9000] m"
                )
            }
            Self::ValidationFailed { diagnostics } => {
                write!(
                    f,
                    "kitchen validation failed with {} diagnostic(s)",
                    diagnostics.len()
                )
            }
        }
    }
}

impl std::error::Error for KitchenIrError {}

/// Severity level for a structured kitchen compilation/validation diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiagnosticSeverity {
    /// Fail-closed physical, electrical, safety, or Law V-L16 error.
    Error,
    /// Non-blocking engineering advisory.
    Warning,
}

/// Structured, actionable diagnostic emitted by kitchen validation & compilation (Decalogue P10).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KitchenCompileDiagnostic {
    /// Stable machine-readable diagnostic code (e.g. `NEC_CONTINUOUS_LOAD_EXCEEDED`).
    pub code: String,
    /// Severity tier (`Error` blocks compilation).
    pub severity: DiagnosticSeverity,
    /// Structural field path pinpointing the offending item.
    pub field_path: String,
    /// Human-readable physical or regulatory explanation.
    pub explanation: String,
    /// Ranked concrete remediation suggestions or closest verified cards.
    pub suggestions: Vec<String>,
}

impl KitchenCompileDiagnostic {
    /// Construct a fail-closed error diagnostic.
    #[must_use]
    pub fn error(
        code: impl Into<String>,
        field_path: impl Into<String>,
        explanation: impl Into<String>,
        suggestions: Vec<String>,
    ) -> Self {
        Self {
            code: code.into(),
            severity: DiagnosticSeverity::Error,
            field_path: field_path.into(),
            explanation: explanation.into(),
            suggestions,
        }
    }
}

// ===========================================================================
// ISA Barometric Pressure & Law V-L16 Helpers
// ===========================================================================

/// Compute ISA troposphere barometric pressure `p_ref_pa(z)` [Pa] from elevation `z` [m]
/// using deterministic `fs_math::det` arithmetic (no hardcoded 101325 Pa).
pub fn barometric_pressure_pa(elevation_m: f64) -> Result<f64, KitchenIrError> {
    if !elevation_m.is_finite() || !(-500.0..=9_000.0).contains(&elevation_m) {
        return Err(KitchenIrError::InvalidElevation { elevation_m });
    }
    if elevation_m.to_bits() == 0 || elevation_m.to_bits() == (-0.0_f64).to_bits() {
        return Ok(SEA_LEVEL_PRESSURE_PA);
    }
    let t0 = 288.15_f64;
    let lapse = 0.0065_f64;
    let exponent = (9.806_65_f64 * 0.028_964_4_f64) / (8.314_462_618_153_24_f64 * lapse);
    let base = 1.0 - (lapse * elevation_m) / t0;
    let ratio = det::exp(exponent * det::ln(base));
    Ok(SEA_LEVEL_PRESSURE_PA * ratio)
}

/// Scan arbitrary wire text for any Law V-L16 commercial kitchen OEM brand token
/// using case-insensitive ASCII word-boundary matching.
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

/// Recursively scan every JSON object key and string value for Law V-L16 OEM brand
/// tokens without false-positiving on JSON boolean literals (`true`).
pub fn assert_json_value_oem_clean(value: &JsonValue) -> Result<(), KitchenIrError> {
    match value {
        JsonValue::String(s) => {
            if let Some(token) = find_oem_brand_leak(s) {
                return Err(KitchenIrError::OemBrandLeak { token });
            }
            Ok(())
        }
        JsonValue::Array(items) => {
            for item in items {
                assert_json_value_oem_clean(item)?;
            }
            Ok(())
        }
        JsonValue::Object(map) => {
            for (k, v) in map {
                if let Some(token) = find_oem_brand_leak(k) {
                    return Err(KitchenIrError::OemBrandLeak { token });
                }
                assert_json_value_oem_clean(v)?;
            }
            Ok(())
        }
        JsonValue::Null | JsonValue::Bool(_) | JsonValue::Number(_) => Ok(()),
    }
}

/// Fail closed if a serialized wire payload contains any Law V-L16 OEM brand token.
///
/// For JSON payloads, inspects every object key and string value so JSON boolean
/// literals (`true`) never false-positive while `"True"` inside any identifier or
/// string value is refused.
pub fn assert_wire_oem_clean(wire_payload: &str) -> Result<(), KitchenIrError> {
    if let Ok(value) = parse_canonical_json(wire_payload) {
        return assert_json_value_oem_clean(&value);
    }
    if let Some(token) = find_oem_brand_leak(wire_payload) {
        return Err(KitchenIrError::OemBrandLeak { token });
    }
    Ok(())
}

/// Verify that an equipment or carrier archetype identifier strictly matches
/// `^(NSF|ARCH)-[A-Z0-9-]+$` (generic, vendor-agnostic, non-empty, <= 96 bytes).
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

/// Verify a canonical 64-character lowercase hexadecimal BLAKE3 digest string.
#[must_use]
pub fn is_valid_blake3_hex(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

// ===========================================================================
// Bounded Zero-`serde` RFC 8259 Canonical JSON Codec
// ===========================================================================

/// Pure-Rust canonical JSON DOM with deterministic sorted object keys (`BTreeMap`).
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Finite IEEE-754 number (negative zero canonicalized to `+0.0`).
    Number(f64),
    /// Valid UTF-8 string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Sorted JSON object (duplicate keys refused at parse time).
    Object(BTreeMap<String, JsonValue>),
}

/// Parse bounded RFC 8259 JSON with strict depth (`<= 64`), byte (`<= 64 MiB`),
/// finiteness, and duplicate-key refusal.
pub fn parse_canonical_json(input: &str) -> Result<JsonValue, KitchenIrError> {
    if input.len() > MAX_KITCHEN_JSON_BYTES {
        return Err(KitchenIrError::PayloadTooLarge {
            bytes: input.len(),
            limit: MAX_KITCHEN_JSON_BYTES,
        });
    }
    if input.as_bytes().contains(&0) {
        return Err(KitchenIrError::JsonSyntax {
            offset: input.as_bytes().iter().position(|&b| b == 0).unwrap_or(0),
            detail: "NUL byte is forbidden in JSON payload".to_string(),
        });
    }
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let val = parser.parse_value(0, "$")?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(KitchenIrError::JsonSyntax {
            offset: parser.pos,
            detail: "trailing tokens after root JSON value".to_string(),
        });
    }
    Ok(val)
}

/// Emit deterministic, compact, sorted-key canonical RFC 8259 JSON.
pub fn write_canonical_json(value: &JsonValue) -> Result<String, KitchenIrError> {
    let mut out = String::new();
    write_json_into(value, "$", 0, &mut out)?;
    if out.len() > MAX_KITCHEN_JSON_BYTES {
        return Err(KitchenIrError::PayloadTooLarge {
            bytes: out.len(),
            limit: MAX_KITCHEN_JSON_BYTES,
        });
    }
    Ok(out)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl JsonParser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self, depth: usize, path: &str) -> Result<JsonValue, KitchenIrError> {
        if depth > MAX_KITCHEN_JSON_DEPTH {
            return Err(KitchenIrError::DepthLimitExceeded {
                offset: self.pos,
                limit: MAX_KITCHEN_JSON_DEPTH,
            });
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(KitchenIrError::JsonSyntax {
                offset: self.pos,
                detail: "unexpected end of input".to_string(),
            });
        };
        match b {
            b'n' => self.expect_lit(b"null").map(|()| JsonValue::Null),
            b't' => self.expect_lit(b"true").map(|()| JsonValue::Bool(true)),
            b'f' => self.expect_lit(b"false").map(|()| JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(depth + 1, path),
            b'{' => self.parse_object(depth + 1, path),
            b'-' | b'0'..=b'9' => self.parse_number(path).map(JsonValue::Number),
            _ => Err(KitchenIrError::JsonSyntax {
                offset: self.pos,
                detail: format!("unexpected byte 0x{b:02x}"),
            }),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), KitchenIrError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(KitchenIrError::JsonSyntax {
                offset: self.pos,
                detail: "invalid JSON literal".to_string(),
            })
        }
    }

    fn parse_array(&mut self, next_depth: usize, path: &str) -> Result<JsonValue, KitchenIrError> {
        if next_depth > MAX_KITCHEN_JSON_DEPTH {
            return Err(KitchenIrError::DepthLimitExceeded {
                offset: self.pos,
                limit: MAX_KITCHEN_JSON_DEPTH,
            });
        }
        self.pos += 1;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let item_path = format!("{path}[{}]", items.len());
            items.push(self.parse_value(next_depth, &item_path)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(KitchenIrError::JsonSyntax {
                        offset: self.pos,
                        detail: "expected ',' or ']' in array".to_string(),
                    });
                }
            }
        }
    }

    fn parse_object(&mut self, next_depth: usize, path: &str) -> Result<JsonValue, KitchenIrError> {
        if next_depth > MAX_KITCHEN_JSON_DEPTH {
            return Err(KitchenIrError::DepthLimitExceeded {
                offset: self.pos,
                limit: MAX_KITCHEN_JSON_DEPTH,
            });
        }
        self.pos += 1;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(KitchenIrError::JsonSyntax {
                    offset: self.pos,
                    detail: "expected string key in object".to_string(),
                });
            }
            let key = self.parse_string()?;
            if map.contains_key(&key) {
                return Err(KitchenIrError::DuplicateKey {
                    path: path.to_string(),
                    key,
                });
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(KitchenIrError::JsonSyntax {
                    offset: self.pos,
                    detail: "expected ':' after object key".to_string(),
                });
            }
            self.pos += 1;
            let child_path = format!("{path}.{key}");
            let val = self.parse_value(next_depth, &child_path)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(KitchenIrError::JsonSyntax {
                        offset: self.pos,
                        detail: "expected ',' or '}' in object".to_string(),
                    });
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, KitchenIrError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(KitchenIrError::JsonSyntax {
                    offset: self.pos,
                    detail: "unescaped control character in JSON string".to_string(),
                });
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| KitchenIrError::JsonSyntax {
                    offset: self.pos,
                    detail: "unterminated escape sequence".to_string(),
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => out.push(self.parse_unicode_escape()?),
                    _ => {
                        return Err(KitchenIrError::JsonSyntax {
                            offset: self.pos - 1,
                            detail: format!("invalid JSON escape '\\{}'", esc as char),
                        });
                    }
                }
            } else if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                let width = if (b & 0xE0) == 0xC0 {
                    2
                } else if (b & 0xF0) == 0xE0 {
                    3
                } else if (b & 0xF8) == 0xF0 {
                    4
                } else {
                    return Err(KitchenIrError::JsonSyntax {
                        offset: self.pos,
                        detail: "invalid UTF-8 lead byte in JSON string".to_string(),
                    });
                };
                if self.pos + width > self.bytes.len() {
                    return Err(KitchenIrError::JsonSyntax {
                        offset: self.pos,
                        detail: "truncated UTF-8 sequence in JSON string".to_string(),
                    });
                }
                let slice =
                    std::str::from_utf8(&self.bytes[self.pos..self.pos + width]).map_err(|_| {
                        KitchenIrError::JsonSyntax {
                            offset: self.pos,
                            detail: "invalid UTF-8 in JSON string".to_string(),
                        }
                    })?;
                let ch = slice
                    .chars()
                    .next()
                    .ok_or_else(|| KitchenIrError::JsonSyntax {
                        offset: self.pos,
                        detail: "empty slice".to_string(),
                    })?;
                out.push(ch);
                self.pos += width;
            }
        }
        Err(KitchenIrError::JsonSyntax {
            offset: self.pos,
            detail: "unterminated JSON string".to_string(),
        })
    }

    fn parse_hex4(&mut self) -> Result<u16, KitchenIrError> {
        let Some(hex) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err(KitchenIrError::JsonSyntax {
                offset: self.pos,
                detail: "truncated \\uXXXX escape".to_string(),
            });
        };
        let s = std::str::from_utf8(hex).map_err(|_| KitchenIrError::JsonSyntax {
            offset: self.pos,
            detail: "non-ASCII \\uXXXX escape".to_string(),
        })?;
        let code = u16::from_str_radix(s, 16).map_err(|_| KitchenIrError::JsonSyntax {
            offset: self.pos,
            detail: format!("invalid hex escape {s:?}"),
        })?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_unicode_escape(&mut self) -> Result<char, KitchenIrError> {
        let code = self.parse_hex4()?;
        if (0xD800..=0xDBFF).contains(&code) {
            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                return Err(KitchenIrError::JsonSyntax {
                    offset: self.pos,
                    detail: "unpaired high UTF-16 surrogate".to_string(),
                });
            }
            self.pos += 2;
            let low = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&low) {
                return Err(KitchenIrError::JsonSyntax {
                    offset: self.pos - 4,
                    detail: "invalid low UTF-16 surrogate".to_string(),
                });
            }
            let combined =
                0x1_0000 + ((u32::from(code) - 0xD800) << 10) + (u32::from(low) - 0xDC00);
            char::from_u32(combined).ok_or_else(|| KitchenIrError::JsonSyntax {
                offset: self.pos,
                detail: "invalid Unicode scalar".to_string(),
            })
        } else if (0xDC00..=0xDFFF).contains(&code) {
            Err(KitchenIrError::JsonSyntax {
                offset: self.pos - 4,
                detail: "unexpected low UTF-16 surrogate".to_string(),
            })
        } else {
            char::from_u32(u32::from(code)).ok_or_else(|| KitchenIrError::JsonSyntax {
                offset: self.pos - 4,
                detail: "invalid Unicode scalar".to_string(),
            })
        }
    }

    fn parse_number(&mut self, path: &str) -> Result<f64, KitchenIrError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(KitchenIrError::JsonSyntax {
                    offset: self.pos,
                    detail: "invalid JSON number integer part".to_string(),
                });
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(KitchenIrError::JsonSyntax {
                    offset: self.pos,
                    detail: "expected digit after decimal point".to_string(),
                });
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
                return Err(KitchenIrError::JsonSyntax {
                    offset: self.pos,
                    detail: "expected digit in exponent".to_string(),
                });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
            KitchenIrError::JsonSyntax {
                offset: start,
                detail: "non-UTF-8 number".to_string(),
            }
        })?;
        let val = raw.parse::<f64>().map_err(|_| KitchenIrError::JsonSyntax {
            offset: start,
            detail: format!("unparseable number {raw:?}"),
        })?;
        if !val.is_finite() {
            return Err(KitchenIrError::NonFiniteNumber {
                path: path.to_string(),
            });
        }
        Ok(if val.to_bits() == (-0.0_f64).to_bits() {
            0.0
        } else {
            val
        })
    }
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_into(
    val: &JsonValue,
    path: &str,
    depth: usize,
    out: &mut String,
) -> Result<(), KitchenIrError> {
    if depth > MAX_KITCHEN_JSON_DEPTH {
        return Err(KitchenIrError::DepthLimitExceeded {
            offset: out.len(),
            limit: MAX_KITCHEN_JSON_DEPTH,
        });
    }
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(v) => {
            if !v.is_finite() {
                return Err(KitchenIrError::NonFiniteNumber {
                    path: path.to_string(),
                });
            }
            let bits = v.to_bits();
            if bits == 0 || bits == (-0.0_f64).to_bits() {
                out.push('0');
            } else {
                let _ = write!(out, "{v}");
            }
        }
        JsonValue::String(s) => write_json_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let child = format!("{path}[{idx}]");
                write_json_into(item, &child, depth + 1, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_string(k, out);
                out.push(':');
                let child = format!("{path}.{k}");
                write_json_into(v, &child, depth + 1, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

// ===========================================================================
// Domain-General `KitchenAssembly` & `CulinaryGesture` IR Types
// ===========================================================================

/// Immutable room shell geometry & envelope thermal properties (metric mm).
#[derive(Debug, Clone, PartialEq)]
pub struct FixedShellLayer {
    /// Interior kitchen room width [mm].
    pub width_mm: f64,
    /// Interior kitchen room depth [mm].
    pub depth_mm: f64,
    /// Finished ceiling height [mm].
    pub ceiling_height_mm: f64,
    /// Envelope wall overall heat-transfer coefficient [W/(m^2 K)].
    pub wall_u_value_w_m2_k: f64,
    /// Floor slab reference temperature [K].
    pub slab_temp_k: f64,
}

/// Site elevation, barometric pressure, and ambient kitchen climate.
#[derive(Debug, Clone, PartialEq)]
pub struct AmbientClimate {
    /// Site elevation above sea level [m].
    pub elevation_m: f64,
    /// Local barometric reference pressure [Pa] (derived from elevation or measured).
    pub barometric_pressure_pa: f64,
    /// Explicit provenance tag explaining how `barometric_pressure_pa` was established.
    pub barometric_provenance: String,
    /// Ambient dry-bulb temperature [K].
    pub t_amb_k: f64,
    /// Ambient relative humidity fraction in `[0, 1]`.
    pub rh_amb: f64,
}

impl AmbientClimate {
    /// Construct an ambient climate with ISA elevation-derived barometric pressure.
    pub fn from_elevation(
        elevation_m: f64,
        t_amb_k: f64,
        rh_amb: f64,
    ) -> Result<Self, KitchenIrError> {
        let p = barometric_pressure_pa(elevation_m)?;
        let prov = if elevation_m.to_bits() == 0 || elevation_m.to_bits() == (-0.0_f64).to_bits() {
            "isa-sea-level-default-101325Pa".to_string()
        } else {
            format!("isa-troposphere-elevation-{elevation_m}m")
        };
        Ok(Self {
            elevation_m,
            barometric_pressure_pa: p,
            barometric_provenance: prov,
            t_amb_k,
            rh_amb,
        })
    }
}

/// Commercial exhaust hood classification (NFPA 96 / IMC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoodType {
    /// Grease-laden vapor & smoke exhaust hood (ranges, fryers, grills, combis).
    TypeI,
    /// Heat & condensate exhaust hood (dishmachines, steamers).
    TypeII,
}

/// Immovable commercial exhaust hood canopy footprint & airflow spec.
#[derive(Debug, Clone, PartialEq)]
pub struct ExhaustHoodSpec {
    /// Unique hood identifier.
    pub hood_id: String,
    /// Type I or Type II classification.
    pub hood_type: HoodType,
    /// Canopy footprint minimum X [mm].
    pub x_min_mm: f64,
    /// Canopy footprint minimum Y [mm].
    pub y_min_mm: f64,
    /// Canopy footprint maximum X [mm].
    pub x_max_mm: f64,
    /// Canopy footprint maximum Y [mm].
    pub y_max_mm: f64,
    /// Lower lip height above finished floor [mm].
    pub canopy_height_mm: f64,
    /// Rated exhaust volumetric flow rate [CFM].
    pub exhaust_cfm: f64,
    /// Make-up air supply fraction of exhaust flow in `[0, 1.2]`.
    pub makeup_air_fraction: f64,
}

/// Electrical circuit phase topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectricalPhase {
    /// Single-phase circuit (`phases = 1`).
    SinglePhase,
    /// Three-phase balanced circuit (`phases = 3`, line-to-line `sqrt(3)` factor).
    ThreePhase,
}

impl ElectricalPhase {
    /// Numeric phase count (`1` or `3`).
    #[must_use]
    pub const fn count(self) -> u8 {
        match self {
            Self::SinglePhase => 1,
            Self::ThreePhase => 3,
        }
    }
}

/// Commercial kitchen electrical branch circuit specification (NEC 210.20).
#[derive(Debug, Clone, PartialEq)]
pub struct ElectricalCircuitSpec {
    /// Unique panel/breaker circuit identifier.
    pub circuit_id: String,
    /// Line voltage [V] (e.g., 120, 208, 240, 480).
    pub voltage_v: f64,
    /// Overcurrent breaker rating [A].
    pub breaker_amps: f64,
    /// Phase topology (`1` or `3`).
    pub phases: ElectricalPhase,
}

impl ElectricalCircuitSpec {
    /// Maximum NEC 210.20 continuous load [W] (`0.80 * V * A` for 1-phase,
    /// `0.80 * sqrt(3) * V * A` for 3-phase via deterministic `fs_math::det::sqrt`).
    #[must_use]
    pub fn max_continuous_watts(&self) -> f64 {
        let phase_factor = match self.phases {
            ElectricalPhase::SinglePhase => 1.0,
            ElectricalPhase::ThreePhase => det::sqrt(3.0),
        };
        phase_factor * self.voltage_v * self.breaker_amps * NEC_CONTINUOUS_LOAD_FACTOR
    }
}

/// Fuel gas type on a commercial kitchen gas manifold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GasFuelKind {
    /// Natural gas (nominal `4" W.C.` = `996.35 Pa`).
    NaturalGas,
    /// Liquefied petroleum gas / propane (nominal `10" W.C.` = `2490.89 Pa`).
    LpgPropane,
}

/// Commercial kitchen fuel-gas header specification.
#[derive(Debug, Clone, PartialEq)]
pub struct GasHeaderSpec {
    /// Unique gas manifold identifier.
    pub header_id: String,
    /// Natural gas or LPG fuel species.
    pub fuel: GasFuelKind,
    /// Regulated manifold gauge pressure [Pa].
    pub manifold_pressure_pa: f64,
    /// Maximum rated thermal firing capacity [W].
    pub max_thermal_watts: f64,
}

/// Canonical commercial cooking cavity classes (aligned with FLDT `CavityClass`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CavityClass {
    /// Combination convection + steam oven.
    CombiOven,
    /// Dry forced-convection oven.
    ConvectionOven,
    /// Stone/steel hearth deck oven.
    DeckOven,
    /// Braising pan / tilting skillet.
    TiltSkillet,
    /// Open or pressure deep-fat fryer vat.
    FryerVat,
    /// Pressureless or boiler-based commercial steamer.
    Steamer,
}

/// Primary physical energy/transfer mechanism of a kitchen fixture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeatingSourceKind {
    /// Open or radiant gas burner.
    GasBurner,
    /// Resistive electric coil, ribbon, or tubular element.
    ElectricResistance,
    /// Electromagnetic induction hob (requires ferromagnetic vessel).
    InductionCoil,
    /// Direct live-steam injection boiler/generator.
    SteamInjection,
    /// Vapor-compression refrigeration evaporator/condenser.
    CompressorRefrigeration,
    /// Unpowered insulated thermal cabinet or carrier.
    PassiveInsulated,
}

/// Room-frame direction a fixture's working front faces.
///
/// A fixture's `(x_mm, y_mm)` anchor is its front-left corner as seen by a
/// person standing at the front and facing the unit; `width_mm` runs to that
/// person's right and `depth_mm` runs away from them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureFacing {
    /// Front faces `+x` (unit backs onto a wall at smaller `x`).
    PosX,
    /// Front faces `-x`.
    NegX,
    /// Front faces `+y`.
    PosY,
    /// Front faces `-y`.
    NegY,
}

impl FixtureFacing {
    /// Wire token (`"+x"`, `"-x"`, `"+y"`, `"-y"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PosX => "+x",
            Self::NegX => "-x",
            Self::PosY => "+y",
            Self::NegY => "-y",
        }
    }

    /// Parse a wire token.
    #[must_use]
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "+x" => Some(Self::PosX),
            "-x" => Some(Self::NegX),
            "+y" => Some(Self::PosY),
            "-y" => Some(Self::NegY),
            _ => None,
        }
    }
}

/// Placed equipment fixture instance using generic `^(NSF|ARCH)-[A-Z0-9-]+$` archetype IDs.
#[derive(Debug, Clone, PartialEq)]
pub struct FixtureInstance {
    /// Unique station/fixture identifier within the assembly.
    pub fixture_id: String,
    /// Vendor-agnostic archetype identifier matching `^(NSF|ARCH)-[A-Z0-9-]+$`.
    pub archetype_id: String,
    /// Optional enclosed cavity class.
    pub cavity_class: Option<CavityClass>,
    /// Primary heat/cooling source mechanism.
    pub heating_source: HeatingSourceKind,
    /// Placement X coordinate in room frame [mm].
    pub x_mm: f64,
    /// Placement Y coordinate in room frame [mm].
    pub y_mm: f64,
    /// Exterior footprint width [mm].
    pub width_mm: f64,
    /// Exterior footprint depth [mm].
    pub depth_mm: f64,
    /// Exterior height [mm].
    pub height_mm: f64,
    /// Rated electrical or thermal input power [W].
    pub rated_power_w: f64,
    /// Optional assigned electrical branch circuit ID.
    pub circuit_id: Option<String>,
    /// Optional assigned gas manifold header ID.
    pub gas_header_id: Option<String>,
    /// Optional induction/range hob active diameter [mm].
    pub hob_diameter_mm: Option<f64>,
    /// Optional vertical rack pitch spacing [mm] for multi-rack ovens/steamers.
    pub rack_pitch_mm: Option<f64>,
    /// Optional interior cavity width [mm].
    pub cavity_width_mm: Option<f64>,
    /// Optional interior cavity depth [mm].
    pub cavity_depth_mm: Option<f64>,
    /// Optional interior cavity height [mm].
    pub cavity_height_mm: Option<f64>,
    /// Named `fs-matdb` card BLAKE3 digests (64 lowercase hex chars).
    pub matdb_card_digests: BTreeMap<String, String>,
    /// Additional explicit SI numeric parameters for downstream lowering.
    pub si_parameters: BTreeMap<String, f64>,
    /// Direction the working front faces. `None` leaves the footprint
    /// orientation unstated; consumers that need a footprint must refuse it.
    /// Serialized only when set, so assemblies without it keep their bytes.
    pub front_facing: Option<FixtureFacing>,
}

impl FixtureInstance {
    /// Room-frame footprint `[x_min, y_min, x_max, y_max]` in mm, or `None`
    /// when `front_facing` is unstated.
    #[must_use]
    pub fn footprint_mm(&self) -> Option<[f64; 4]> {
        let (x, y, w, d) = (self.x_mm, self.y_mm, self.width_mm, self.depth_mm);
        Some(match self.front_facing? {
            FixtureFacing::PosX => [x - d, y, x, y + w],
            FixtureFacing::NegX => [x, y - w, x + d, y],
            FixtureFacing::PosY => [x - w, y - d, x, y],
            FixtureFacing::NegY => [x, y, x + w, y + d],
        })
    }
}

/// Explicit physical enrichment for a walk-in cooler or freezer room.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkInPhysicalSpec {
    /// Unique walk-in specification identifier.
    pub walkin_id: String,
    /// Fixture identifier of the associated refrigeration unit.
    pub fixture_id: String,
    /// Net refrigerated interior volume [m^3].
    pub internal_volume_m3: f64,
    /// Insulated panel thermal R-value [m^2 K / W].
    pub wall_r_value_m2_k_w: f64,
    /// Clear door opening area [m^2] for infiltration modeling.
    pub door_area_m2: f64,
    /// Thermostat setpoint temperature [K].
    pub setpoint_k: f64,
    /// Rated evaporator cooling capacity [W].
    pub evaporator_capacity_w: f64,
    /// BLAKE3 digest of the refrigerant `fs-matdb` pack.
    pub refrigerant_card_digest: String,
}

/// Insulated food-carrier catering transit specification.
#[derive(Debug, Clone, PartialEq)]
pub struct CarrierTransitBatchInput {
    /// Unique carrier identifier.
    pub carrier_id: String,
    /// Vendor-agnostic archetype identifier matching `^(NSF|ARCH)-[A-Z0-9-]+$`.
    pub archetype_id: String,
    /// Internal insulated cavity volume [m^3].
    pub internal_volume_m3: f64,
    /// Overall shell heat-loss conductance UA [W/K].
    pub ua_w_per_k: f64,
    /// Pre-heated or pre-chilled interior starting temperature [K].
    pub initial_interior_k: f64,
    /// Total scheduled transit duration [s].
    pub transit_duration_s: f64,
    /// Number of prior delivery/unloading door-open stops during route.
    pub prior_door_open_stops: u32,
    /// Average duration of each door-open stop [s].
    pub door_open_duration_s: f64,
}

/// Cookware metallurgy & surface coating classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VesselMaterial {
    /// Bare or seasoned cast iron (ferromagnetic).
    CastIron,
    /// Blue/black carbon steel (ferromagnetic).
    CarbonSteel,
    /// Magnetic stainless steel or tri-ply induction-clad stainless.
    StainlessCladMagnetic,
    /// Uncoated non-magnetic aluminum (refused on induction).
    AluminumNonMagnetic,
    /// Uncoated non-magnetic copper (refused on induction).
    CopperNonMagnetic,
    /// PTFE nonstick over non-magnetic aluminum (`<= 260 C`, refused on induction).
    PtfeCoatedAluminum,
    /// PTFE nonstick over magnetic stainless (`<= 260 C`, induction-safe).
    PtfeCoatedStainless,
    /// Food-grade polycarbonate cold-holding pan (not oven/burner safe).
    Polycarbonate,
}

impl VesselMaterial {
    /// True when the vessel couples efficiently to an electromagnetic induction hob.
    #[must_use]
    pub const fn is_ferromagnetic(self) -> bool {
        matches!(
            self,
            Self::CastIron
                | Self::CarbonSteel
                | Self::StainlessCladMagnetic
                | Self::PtfeCoatedStainless
        )
    }

    /// True when the cooking surface carries a PTFE fluoropolymer coating capped at 260 C.
    #[must_use]
    pub const fn is_ptfe_coated(self) -> bool {
        matches!(self, Self::PtfeCoatedAluminum | Self::PtfeCoatedStainless)
    }
}

/// Standardized commercial cookware & hotel-pan form factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotelPanSize {
    /// Full-size GN 1/1 2-inch hotel pan (530 x 325 x 65 mm).
    Full2In,
    /// Full-size GN 1/1 4-inch hotel pan (530 x 325 x 100 mm).
    Full4In,
    /// Full-size GN 1/1 6-inch hotel pan (530 x 325 x 150 mm).
    Full6In,
    /// Half-size GN 1/2 2-inch hotel pan (325 x 265 x 65 mm).
    Half2In,
    /// Half-size GN 1/2 4-inch hotel pan (325 x 265 x 100 mm).
    Half4In,
    /// Round sauté pan or skillet.
    RoundSkillet,
    /// Cylindrical stock pot / rondeau.
    StockPot,
    /// Full-size 18"x26" commercial sheet pan (660 x 457 x 25 mm).
    SheetPanFull,
    /// Half-size 13"x18" commercial sheet pan (457 x 330 x 25 mm).
    SheetPanHalf,
}

/// Physical cookware vessel specification.
#[derive(Debug, Clone, PartialEq)]
pub struct CookwareVessel {
    /// Unique vessel identifier.
    pub vessel_id: String,
    /// Metallurgy & surface coating.
    pub material: VesselMaterial,
    /// Standard form factor.
    pub form: HotelPanSize,
    /// Diameter (for round pans) or shorter footprint width [mm].
    pub diameter_or_width_mm: f64,
    /// Longer footprint length [mm] (equals diameter for round vessels).
    pub length_mm: f64,
    /// Overall exterior pan depth/height [mm].
    pub height_mm: f64,
    /// Base wall thickness [mm].
    pub wall_thickness_mm: f64,
    /// Empty tare mass [kg].
    pub empty_mass_kg: f64,
    /// Whether a fitted lid covers the vessel initially.
    pub lidded: bool,
    /// BLAKE3 digest of the vessel metallurgy/surface `fs-matdb` pack.
    pub matdb_card_digest: String,
}

/// Initial culinary food batch placed inside a vessel.
#[derive(Debug, Clone, PartialEq)]
pub struct InitialFoodBatch {
    /// Unique batch identifier.
    pub batch_id: String,
    /// `fs-matdb` food pack ID (e.g., `kitchen-food-beef-ribeye-steak`).
    pub food_pack_id: String,
    /// BLAKE3 digest of the verified `fs-matdb` food pack.
    pub matdb_card_digest: String,
    /// Initial containing cookware vessel ID.
    pub vessel_id: String,
    /// Batch wet mass [kg].
    pub mass_kg: f64,
    /// Characteristic slab/bed thickness [mm].
    pub thickness_mm: f64,
    /// Initial uniform batch temperature [K].
    pub initial_temp_k: f64,
    /// Initial surface water activity `a_w` in `[0, 1]`.
    pub initial_aw: f64,
}

/// Trigger condition scheduling a `CulinaryGesture` on the timeline or guard clock.
#[derive(Debug, Clone, PartialEq)]
pub enum GestureTrigger {
    /// Discrete wall-clock simulation timestamp [s].
    AtTime {
        /// Trigger time [s] (`>= 0`).
        time_s: f64,
    },
    /// Core/surface temperature guard threshold crossing.
    TemperatureThreshold {
        /// Target batch or vessel ID monitored by the guard.
        target_id: String,
        /// Threshold temperature [K].
        threshold_k: f64,
        /// True to trigger when rising above threshold; false when cooling below.
        rising: bool,
        /// Maximum guard wait timeout [s].
        timeout_s: f64,
    },
    /// Fixed delay after a predecessor gesture completes.
    TimerElapsed {
        /// Predecessor `gesture_id`.
        after_gesture_id: String,
        /// Delay duration [s].
        delay_s: f64,
    },
    /// Surface water-activity guard threshold crossing.
    MoistureActivityThreshold {
        /// Target batch ID monitored by the guard.
        target_id: String,
        /// Threshold water activity `a_w` in `[0, 1]`.
        threshold_aw: f64,
        /// True to trigger when drying below threshold; false when rising above.
        falling: bool,
        /// Maximum guard wait timeout [s].
        timeout_s: f64,
    },
}

/// Discrete culinary operation executed by a human chef or automated controller.
#[derive(Debug, Clone, PartialEq)]
pub enum CulinaryGestureKind {
    /// Load a cookware vessel (and optional batch) onto/into a fixture.
    LoadVessel {
        /// Vessel being loaded.
        vessel_id: String,
        /// Destination fixture.
        fixture_id: String,
        /// Optional batch ID carried in the vessel.
        batch_id: Option<String>,
    },
    /// Set burner or induction hob power fraction and optional target surface temperature.
    SetBurner {
        /// Target range/induction/skillet fixture.
        fixture_id: String,
        /// Normalized firing fraction in `[0, 1]`.
        power_fraction: f64,
        /// Optional thermostatic surface setpoint [K].
        target_surface_k: Option<f64>,
    },
    /// Set enclosed cooking cavity setpoint, steam humidity, and convection fan speed.
    SetCavity {
        /// Target oven/steamer/fryer/skillet fixture.
        fixture_id: String,
        /// Cavity class being commanded.
        cavity_class: CavityClass,
        /// Cavity air/oil setpoint temperature [K].
        setpoint_k: f64,
        /// Relative humidity / steam injection fraction in `[0, 1]`.
        rh_fraction: f64,
        /// Convection fan speed fraction in `[0, 1]`.
        fan_speed_fraction: f64,
    },
    /// Open an oven, steamer, walk-in, or carrier door.
    OpenDoor {
        /// Fixture whose door opens.
        fixture_id: String,
        /// Opening fraction in `(0, 1]`.
        open_fraction: f64,
    },
    /// Close an open fixture door.
    CloseDoor {
        /// Fixture whose door closes.
        fixture_id: String,
    },
    /// Flip a food batch inside its cooking vessel.
    Flip {
        /// Food batch being flipped.
        batch_id: String,
        /// Containing cookware vessel.
        vessel_id: String,
    },
    /// Stir or agitate contents inside a cookware vessel.
    Stir {
        /// Vessel being stirred.
        vessel_id: String,
        /// Stirring intensity fraction in `(0, 1]`.
        intensity_fraction: f64,
    },
    /// Pour liquid or semi-solid mass from one vessel into another.
    PourStream {
        /// Source vessel ID.
        source_vessel_id: String,
        /// Target vessel ID.
        target_vessel_id: String,
        /// Transferred mass [kg].
        mass_kg: f64,
        /// Pour duration [s].
        duration_s: f64,
    },
    /// Transfer a cookware vessel from one fixture station to another.
    TransferStation {
        /// Vessel being moved.
        vessel_id: String,
        /// Origin fixture ID.
        from_fixture_id: String,
        /// Destination fixture ID.
        to_fixture_id: String,
        /// Ambient exposure duration during transfer [s].
        transfer_duration_s: f64,
    },
    /// Cut, slice, dice, or comminute a food batch into smaller pieces.
    CutOrComminute {
        /// Batch being subdivided.
        batch_id: String,
        /// Post-cut characteristic piece thickness [mm].
        piece_thickness_mm: f64,
        /// Resulting piece count (`>= 2`).
        piece_count: u32,
    },
    /// Move a hot or cold vessel into an insulated catering carrier for holding/transit.
    HoldInCarrier {
        /// Vessel placed in carrier.
        vessel_id: String,
        /// Destination carrier ID.
        carrier_id: String,
        /// Hold duration [s].
        duration_s: f64,
    },
}

/// Named, triggered culinary gesture entry in a kitchen performance timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct CulinaryGesture {
    /// Unique gesture identifier.
    pub gesture_id: String,
    /// Execution time or guard trigger.
    pub trigger: GestureTrigger,
    /// Discrete culinary action.
    pub kind: CulinaryGestureKind,
}

/// Complete domain-general commercial kitchen assembly & culinary timeline IR.
#[derive(Debug, Clone, PartialEq)]
pub struct KitchenAssembly {
    /// Frozen schema version (must equal `KITCHEN_ASSEMBLY_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Unique vendor-agnostic assembly identifier.
    pub assembly_id: String,
    /// Immutable metric room shell.
    pub shell: FixedShellLayer,
    /// Site elevation, barometric pressure, and ambient climate.
    pub ambient: AmbientClimate,
    /// Type I / Type II exhaust hood footprints.
    pub hoods: Vec<ExhaustHoodSpec>,
    /// Electrical branch circuits (1-phase & 3-phase NEC 210.20).
    pub circuits: Vec<ElectricalCircuitSpec>,
    /// NG / LPG fuel-gas manifold headers.
    pub gas_headers: Vec<GasHeaderSpec>,
    /// Placed equipment fixture instances.
    pub fixtures: Vec<FixtureInstance>,
    /// Walk-in cooler/freezer physical enrichments.
    pub walk_ins: Vec<WalkInPhysicalSpec>,
    /// Catering insulated transit carrier specs.
    pub carriers: Vec<CarrierTransitBatchInput>,
    /// Cookware vessels and hotel pans.
    pub vessels: Vec<CookwareVessel>,
    /// Initial culinary food batches.
    pub batches: Vec<InitialFoodBatch>,
    /// Ordered culinary gesture timeline.
    pub gestures: Vec<CulinaryGesture>,
}

// ===========================================================================
// EpochPlan Lowering Descriptors (KM6.2 Bridge)
// ===========================================================================

/// Topology-transition classification for an epoch boundary in `KitchenEpochPlan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpochTransitionKind {
    /// Continuous boundary-condition change (power/setpoint/door).
    ContinuousControl,
    /// Vessel loading or orientation flip modifying thermal contact topology.
    BoundaryTopologyChange,
    /// Station-to-station vessel transfer or pouring stream (conservative state transfer).
    MassTransferStation,
    /// Cutting/comminution changing characteristic diffusion length & mesh topology.
    ComminutionRemesh,
    /// Transition into an insulated catering transit carrier.
    CarrierHoldEpoch,
}

/// Single lowered epoch boundary descriptor ready for KM6.2 `EpochOrchestrator`.
#[derive(Debug, Clone, PartialEq)]
pub struct EpochDescriptor {
    /// Monotonic epoch index (`0, 1, ...`).
    pub epoch_index: usize,
    /// Originating `CulinaryGesture::gesture_id`.
    pub start_gesture_id: String,
    /// Known start time [s] for timed gestures, or `None` for guard-triggered epochs.
    pub scheduled_start_s: Option<f64>,
    /// Guard trigger for event-driven epochs, or `None` for fixed-time epochs.
    pub guard_trigger: Option<GestureTrigger>,
    /// Transition category governing boundary/state projection.
    pub transition_kind: EpochTransitionKind,
    /// Vessels involved in this transition.
    pub affected_vessels: Vec<String>,
    /// Fixtures involved in this transition.
    pub affected_fixtures: Vec<String>,
}

/// Lowered T1/T2 control signals and T3 epoch descriptors for a validated `KitchenAssembly`.
#[derive(Debug, Clone, PartialEq)]
pub struct KitchenEpochPlan {
    /// BLAKE3 digest of the source canonical `KitchenAssembly` JSON.
    pub assembly_hash: ContentHash,
    /// Ordered epoch boundaries matching the gesture timeline.
    pub epochs: Vec<EpochDescriptor>,
    /// Timed T1/T2 control channels (`<fixture_id>.<channel>`) lowered to `TimeSignal::Table`.
    pub control_signals: BTreeMap<String, TimeSignal>,
}

// ===========================================================================
// KitchenAssembly Public API (Codec, Digest, Validation, Lowering)
// ===========================================================================

impl KitchenAssembly {
    /// Serialize into deterministic canonical RFC 8259 JSON after enforcing the Law V-L16 OEM gate.
    pub fn to_canonical_json(&self) -> Result<String, KitchenIrError> {
        let value = self.to_json_value();
        assert_json_value_oem_clean(&value)?;
        write_canonical_json(&value)
    }

    /// Compute the domain-separated BLAKE3 digest of the canonical JSON bytes.
    pub fn content_hash(&self) -> Result<ContentHash, KitchenIrError> {
        let json = self.to_canonical_json()?;
        Ok(hash_domain(KITCHEN_ASSEMBLY_HASH_DOMAIN, json.as_bytes()))
    }

    /// Parse bounded canonical JSON, enforce Law V-L16 OEM cleanliness, and decode `KitchenAssembly`.
    pub fn from_canonical_json(input: &str) -> Result<Self, KitchenIrError> {
        let value = parse_canonical_json(input)?;
        assert_json_value_oem_clean(&value)?;
        Self::from_json_value(&value)
    }

    /// Validate geometry, barometric/ambient bounds, NEC 210.20 electrical loads,
    /// gas headers, Law V-L16 generic archetypes, and vessel/fixture/PTFE physical compatibility.
    pub fn validate(&self) -> Result<(), Vec<KitchenCompileDiagnostic>> {
        let mut diags = Vec::new();
        self.validate_header_and_environment(&mut diags);
        let ctx = self.validate_utilities_and_inventory(&mut diags);
        self.validate_gestures_and_compatibility(&ctx, &mut diags);
        if diags
            .iter()
            .any(|d| d.severity == DiagnosticSeverity::Error)
        {
            Err(diags)
        } else {
            Ok(())
        }
    }

    /// Validate and lower the kitchen timeline to `TimeSignal` control channels and
    /// KM6.2-compatible `EpochDescriptor` boundaries.
    pub fn lower_to_epoch_plan(&self) -> Result<KitchenEpochPlan, KitchenIrError> {
        if let Err(diagnostics) = self.validate() {
            return Err(KitchenIrError::ValidationFailed { diagnostics });
        }
        let assembly_hash = self.content_hash()?;
        let mut epochs = Vec::with_capacity(self.gestures.len());
        let mut channels: BTreeMap<String, (Dims, Vec<(f64, f64)>)> = BTreeMap::new();

        for (idx, g) in self.gestures.iter().enumerate() {
            let (scheduled_start_s, guard_trigger) = match &g.trigger {
                GestureTrigger::AtTime { time_s } => (Some(*time_s), None),
                other => (None, Some(other.clone())),
            };
            let (transition_kind, affected_vessels, affected_fixtures) =
                classify_gesture_transition(&g.kind);
            if let Some(t) = scheduled_start_s {
                record_timed_signal(t, &g.kind, &mut channels);
            }
            epochs.push(EpochDescriptor {
                epoch_index: idx,
                start_gesture_id: g.gesture_id.clone(),
                scheduled_start_s,
                guard_trigger,
                transition_kind,
                affected_vessels,
                affected_fixtures,
            });
        }

        let control_signals = build_time_signals(channels);
        Ok(KitchenEpochPlan {
            assembly_hash,
            epochs,
            control_signals,
        })
    }
}

fn classify_gesture_transition(
    kind: &CulinaryGestureKind,
) -> (EpochTransitionKind, Vec<String>, Vec<String>) {
    match kind {
        CulinaryGestureKind::LoadVessel {
            vessel_id,
            fixture_id,
            ..
        } => (
            EpochTransitionKind::BoundaryTopologyChange,
            vec![vessel_id.clone()],
            vec![fixture_id.clone()],
        ),
        CulinaryGestureKind::SetBurner { fixture_id, .. }
        | CulinaryGestureKind::SetCavity { fixture_id, .. }
        | CulinaryGestureKind::OpenDoor { fixture_id, .. }
        | CulinaryGestureKind::CloseDoor { fixture_id } => (
            EpochTransitionKind::ContinuousControl,
            Vec::new(),
            vec![fixture_id.clone()],
        ),
        CulinaryGestureKind::Flip { vessel_id, .. }
        | CulinaryGestureKind::Stir { vessel_id, .. } => (
            EpochTransitionKind::BoundaryTopologyChange,
            vec![vessel_id.clone()],
            Vec::new(),
        ),
        CulinaryGestureKind::PourStream {
            source_vessel_id,
            target_vessel_id,
            ..
        } => (
            EpochTransitionKind::MassTransferStation,
            vec![source_vessel_id.clone(), target_vessel_id.clone()],
            Vec::new(),
        ),
        CulinaryGestureKind::TransferStation {
            vessel_id,
            from_fixture_id,
            to_fixture_id,
            ..
        } => (
            EpochTransitionKind::MassTransferStation,
            vec![vessel_id.clone()],
            vec![from_fixture_id.clone(), to_fixture_id.clone()],
        ),
        CulinaryGestureKind::CutOrComminute { .. } => (
            EpochTransitionKind::ComminutionRemesh,
            Vec::new(),
            Vec::new(),
        ),
        CulinaryGestureKind::HoldInCarrier { vessel_id, .. } => (
            EpochTransitionKind::CarrierHoldEpoch,
            vec![vessel_id.clone()],
            Vec::new(),
        ),
    }
}

fn push_channel_sample(
    channels: &mut BTreeMap<String, (Dims, Vec<(f64, f64)>)>,
    key: String,
    dims: Dims,
    t: f64,
    val: f64,
) {
    let entry = channels.entry(key).or_insert_with(|| (dims, Vec::new()));
    entry.1.push((t, val));
}

fn record_timed_signal(
    t: f64,
    kind: &CulinaryGestureKind,
    channels: &mut BTreeMap<String, (Dims, Vec<(f64, f64)>)>,
) {
    match kind {
        CulinaryGestureKind::SetBurner {
            fixture_id,
            power_fraction,
            target_surface_k,
        } => {
            push_channel_sample(
                channels,
                format!("{fixture_id}.power_fraction"),
                Dims::NONE,
                t,
                *power_fraction,
            );
            if let Some(tk) = target_surface_k {
                push_channel_sample(
                    channels,
                    format!("{fixture_id}.target_surface_k"),
                    DIMS_TEMP,
                    t,
                    *tk,
                );
            }
        }
        CulinaryGestureKind::SetCavity {
            fixture_id,
            setpoint_k,
            rh_fraction,
            fan_speed_fraction,
            ..
        } => {
            push_channel_sample(
                channels,
                format!("{fixture_id}.setpoint_k"),
                DIMS_TEMP,
                t,
                *setpoint_k,
            );
            push_channel_sample(
                channels,
                format!("{fixture_id}.rh_fraction"),
                Dims::NONE,
                t,
                *rh_fraction,
            );
            push_channel_sample(
                channels,
                format!("{fixture_id}.fan_speed_fraction"),
                Dims::NONE,
                t,
                *fan_speed_fraction,
            );
        }
        CulinaryGestureKind::OpenDoor {
            fixture_id,
            open_fraction,
        } => {
            push_channel_sample(
                channels,
                format!("{fixture_id}.door_open_fraction"),
                Dims::NONE,
                t,
                *open_fraction,
            );
        }
        CulinaryGestureKind::CloseDoor { fixture_id } => {
            push_channel_sample(
                channels,
                format!("{fixture_id}.door_open_fraction"),
                Dims::NONE,
                t,
                0.0,
            );
        }
        _ => {}
    }
}

fn build_time_signals(
    channels: BTreeMap<String, (Dims, Vec<(f64, f64)>)>,
) -> BTreeMap<String, TimeSignal> {
    let mut out = BTreeMap::new();
    for (name, (dims, mut pairs)) in channels {
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut times: Vec<f64> = Vec::with_capacity(pairs.len());
        let mut values: Vec<f64> = Vec::with_capacity(pairs.len());
        for (t, v) in pairs {
            if let Some(&last_t) = times.last()
                && (t - last_t).abs() <= 1e-12
            {
                if let Some(last_v) = values.last_mut() {
                    *last_v = v;
                }
                continue;
            }
            times.push(t);
            values.push(v);
        }
        out.insert(
            name,
            TimeSignal::Table {
                times,
                values,
                dims,
                interp: Interp::Hold,
            },
        );
    }
    out
}

// ===========================================================================
// Validation Implementation
// ===========================================================================

#[inline(never)]
fn bsearch_str_keys(
    len: usize,
    cmp: &mut dyn FnMut(usize) -> std::cmp::Ordering,
) -> Result<usize, usize> {
    let mut lo = 0usize;
    let mut hi = len;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match cmp(mid) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return Ok(mid),
        }
    }
    Err(lo)
}

/// Compact sorted-vector string map matching `BTreeMap<&str, V>` ascending order
/// without monomorphizing B-tree node rebalancing per validation type.
struct SmallStrMap<'a, V> {
    entries: Vec<(&'a str, V)>,
}

impl<'a, V> SmallStrMap<'a, V> {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn find(&self, key: &str) -> Result<usize, usize> {
        bsearch_str_keys(self.entries.len(), &mut |i| self.entries[i].0.cmp(key))
    }

    fn contains_key(&self, key: &str) -> bool {
        self.find(key).is_ok()
    }

    fn get(&self, key: &str) -> Option<&V> {
        self.find(key).ok().map(|i| &self.entries[i].1)
    }

    fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        self.find(key).ok().map(|i| &mut self.entries[i].1)
    }

    fn insert(&mut self, key: &'a str, val: V) -> Option<V> {
        match self.find(key) {
            Ok(i) => Some(std::mem::replace(&mut self.entries[i].1, val)),
            Err(i) => {
                self.entries.insert(i, (key, val));
                None
            }
        }
    }

    fn get_or_insert_with(&mut self, key: &'a str, f: impl FnOnce() -> V) -> &mut V {
        let idx = match self.find(key) {
            Ok(i) => i,
            Err(i) => {
                self.entries.insert(i, (key, f()));
                i
            }
        };
        &mut self.entries[idx].1
    }

    fn iter(&self) -> impl Iterator<Item = (&'a str, &V)> {
        self.entries.iter().map(|(k, v)| (*k, v))
    }
}

struct SmallStrSet<'a> {
    keys: Vec<&'a str>,
}

impl<'a> SmallStrSet<'a> {
    fn new() -> Self {
        Self { keys: Vec::new() }
    }

    fn insert(&mut self, key: &'a str) -> bool {
        match bsearch_str_keys(self.keys.len(), &mut |i| self.keys[i].cmp(key)) {
            Ok(_) => false,
            Err(i) => {
                self.keys.insert(i, key);
                true
            }
        }
    }

    fn iter(&self) -> std::slice::Iter<'_, &'a str> {
        self.keys.iter()
    }
}

struct ValidationIndex<'a> {
    circuits: SmallStrMap<'a, &'a ElectricalCircuitSpec>,
    headers: SmallStrMap<'a, &'a GasHeaderSpec>,
    fixtures: SmallStrMap<'a, &'a FixtureInstance>,
    carriers: SmallStrMap<'a, &'a CarrierTransitBatchInput>,
    vessels: SmallStrMap<'a, &'a CookwareVessel>,
    batches: SmallStrMap<'a, &'a InitialFoodBatch>,
}

impl KitchenAssembly {
    fn validate_header_and_environment(&self, diags: &mut Vec<KitchenCompileDiagnostic>) {
        if self.schema_version != KITCHEN_ASSEMBLY_SCHEMA_VERSION {
            diags.push(KitchenCompileDiagnostic::error(
                "UNSUPPORTED_SCHEMA_VERSION",
                "$.schema_version",
                format!(
                    "schema_version {} is unsupported (expected {KITCHEN_ASSEMBLY_SCHEMA_VERSION})",
                    self.schema_version
                ),
                vec![format!(
                    "set schema_version to {KITCHEN_ASSEMBLY_SCHEMA_VERSION}"
                )],
            ));
        }
        if self.assembly_id.trim().is_empty() {
            diags.push(KitchenCompileDiagnostic::error(
                "EMPTY_ASSEMBLY_ID",
                "$.assembly_id",
                "assembly_id must be non-empty",
                vec!["supply a unique kebab-case assembly_id".to_string()],
            ));
        }
        if let Some(tok) = find_oem_brand_leak(&self.assembly_id) {
            diags.push(KitchenCompileDiagnostic::error(
                "OEM_BRAND_LEAK",
                "$.assembly_id",
                format!("Law V-L16 forbids OEM brand token {tok:?} in assembly_id"),
                vec!["replace vendor name with generic facility identifier".to_string()],
            ));
        }
        if !(self.shell.width_mm.is_finite()
            && self.shell.width_mm > 0.0
            && self.shell.depth_mm.is_finite()
            && self.shell.depth_mm > 0.0
            && self.shell.ceiling_height_mm.is_finite()
            && self.shell.ceiling_height_mm > 0.0
            && self.shell.wall_u_value_w_m2_k.is_finite()
            && self.shell.wall_u_value_w_m2_k > 0.0
            && self.shell.slab_temp_k.is_finite()
            && self.shell.slab_temp_k > 200.0)
        {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_SHELL_GEOMETRY",
                "$.shell",
                "shell dimensions, wall U-value, and slab temperature must be finite and positive",
                vec!["provide metric mm dimensions > 0 and slab_temp_k > 200 K".to_string()],
            ));
        }
        if !self.ambient.elevation_m.is_finite()
            || !(-500.0..=9_000.0).contains(&self.ambient.elevation_m)
        {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_ELEVATION",
                "$.ambient.elevation_m",
                format!(
                    "elevation_m={} is outside valid ISA range [-500, 9000] m",
                    self.ambient.elevation_m
                ),
                vec!["set elevation_m within [-500, 9000] m".to_string()],
            ));
        }
        if !self.ambient.barometric_pressure_pa.is_finite()
            || !(30_000.0..=115_000.0).contains(&self.ambient.barometric_pressure_pa)
        {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_BAROMETRIC_PRESSURE",
                "$.ambient.barometric_pressure_pa",
                format!(
                    "barometric_pressure_pa={} must be finite and inside [30000, 115000] Pa",
                    self.ambient.barometric_pressure_pa
                ),
                vec![
                    "compute barometric_pressure_pa via barometric_pressure_pa(elevation_m)"
                        .to_string(),
                ],
            ));
        }
        if !self.ambient.t_amb_k.is_finite()
            || !(200.0..=360.0).contains(&self.ambient.t_amb_k)
            || !self.ambient.rh_amb.is_finite()
            || !(0.0..=1.0).contains(&self.ambient.rh_amb)
        {
            diags.push(KitchenCompileDiagnostic::error(
                "INVALID_AMBIENT_CLIMATE",
                "$.ambient",
                "ambient temperature must lie in [200, 360] K and rh_amb in [0, 1]",
                vec!["supply finite SI Kelvin temperature and fractional RH in [0, 1]".to_string()],
            ));
        }
    }

    fn validate_utilities_and_inventory(
        &self,
        diags: &mut Vec<KitchenCompileDiagnostic>,
    ) -> ValidationIndex<'_> {
        let mut circuits = SmallStrMap::new();
        for (i, c) in self.circuits.iter().enumerate() {
            let p = format!("$.circuits[{i}]");
            if !c.voltage_v.is_finite()
                || c.voltage_v <= 0.0
                || !c.breaker_amps.is_finite()
                || c.breaker_amps <= 0.0
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_CIRCUIT_SPEC",
                    &p,
                    format!(
                        "circuit {} voltage/amps must be positive finite",
                        c.circuit_id
                    ),
                    vec![
                        "specify positive voltage_v (e.g. 208) and breaker_amps (e.g. 50)"
                            .to_string(),
                    ],
                ));
            }
            if circuits.insert(c.circuit_id.as_str(), c).is_some() {
                diags.push(KitchenCompileDiagnostic::error(
                    "DUPLICATE_CIRCUIT_ID",
                    p,
                    format!("duplicate circuit_id {:?}", c.circuit_id),
                    vec!["assign unique circuit_id values".to_string()],
                ));
            }
        }
        let mut headers = SmallStrMap::new();
        for (i, h) in self.gas_headers.iter().enumerate() {
            let p = format!("$.gas_headers[{i}]");
            if !h.manifold_pressure_pa.is_finite()
                || h.manifold_pressure_pa <= 0.0
                || !h.max_thermal_watts.is_finite()
                || h.max_thermal_watts <= 0.0
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_GAS_HEADER",
                    &p,
                    format!("gas header {} must have positive manifold pressure & capacity", h.header_id),
                    vec![format!(
                        "use {NG_STANDARD_WC_PA} Pa (4 in W.C. NG) or {LPG_STANDARD_WC_PA} Pa (10 in W.C. LPG)"
                    )],
                ));
            }
            headers.insert(h.header_id.as_str(), h);
        }
        self.validate_names(diags);
        self.validate_hoods(diags);
        let fixtures = self.validate_fixtures(&circuits, &headers, diags);
        let carriers = self.validate_carriers_and_walkins(&fixtures, diags);
        let vessels = self.validate_vessels(diags);
        let batches = self.validate_batches(&vessels, diags);
        ValidationIndex {
            circuits,
            headers,
            fixtures,
            carriers,
            vessels,
            batches,
        }
    }

    /// Entries are looked up by name, so a repeated name answers for both: a range beside the hood
    /// would pass for the one under it.
    fn validate_names(&self, diags: &mut Vec<KitchenCompileDiagnostic>) {
        let lists: [(&str, &str, &str, Vec<&str>); 7] = [
            (
                "gas_headers",
                "header_id",
                "DUPLICATE_GAS_HEADER_ID",
                self.gas_headers
                    .iter()
                    .map(|h| h.header_id.as_str())
                    .collect(),
            ),
            (
                "hoods",
                "hood_id",
                "DUPLICATE_HOOD_ID",
                self.hoods.iter().map(|h| h.hood_id.as_str()).collect(),
            ),
            (
                "fixtures",
                "fixture_id",
                "DUPLICATE_FIXTURE_ID",
                self.fixtures
                    .iter()
                    .map(|f| f.fixture_id.as_str())
                    .collect(),
            ),
            (
                "carriers",
                "carrier_id",
                "DUPLICATE_CARRIER_ID",
                self.carriers
                    .iter()
                    .map(|c| c.carrier_id.as_str())
                    .collect(),
            ),
            (
                "walk_ins",
                "walkin_id",
                "DUPLICATE_WALKIN_ID",
                self.walk_ins.iter().map(|w| w.walkin_id.as_str()).collect(),
            ),
            (
                "vessels",
                "vessel_id",
                "DUPLICATE_VESSEL_ID",
                self.vessels.iter().map(|v| v.vessel_id.as_str()).collect(),
            ),
            (
                "batches",
                "batch_id",
                "DUPLICATE_BATCH_ID",
                self.batches.iter().map(|b| b.batch_id.as_str()).collect(),
            ),
        ];
        for (list, key, code, names) in lists {
            let mut seen = SmallStrSet::new();
            for (i, name) in names.into_iter().enumerate() {
                if !seen.insert(name) {
                    diags.push(KitchenCompileDiagnostic::error(
                        code,
                        format!("$.{list}[{i}].{key}"),
                        format!("{key} {name:?} already names another entry of {list}"),
                        vec![format!("give each entry of {list} its own {key}")],
                    ));
                }
            }
        }
    }

    fn validate_hoods(&self, diags: &mut Vec<KitchenCompileDiagnostic>) {
        for (i, h) in self.hoods.iter().enumerate() {
            if !(h.x_min_mm < h.x_max_mm
                && h.y_min_mm < h.y_max_mm
                && h.canopy_height_mm.is_finite()
                && h.canopy_height_mm > 0.0
                && h.exhaust_cfm.is_finite()
                && h.exhaust_cfm >= 0.0
                && (0.0..=1.2).contains(&h.makeup_air_fraction))
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_HOOD_SPEC",
                    format!("$.hoods[{i}]"),
                    format!(
                        "hood {} needs x_min_mm < x_max_mm, y_min_mm < y_max_mm, canopy_height_mm above 0, \
                         exhaust_cfm of at least 0 and makeup_air_fraction from 0 to 1.2",
                        h.hood_id
                    ),
                    vec!["give the canopy's two corners, the smaller x and y first".to_string()],
                ));
            }
        }
    }

    fn validate_fixtures<'a>(
        &'a self,
        circuits: &SmallStrMap<'a, &'a ElectricalCircuitSpec>,
        headers: &SmallStrMap<'a, &'a GasHeaderSpec>,
        diags: &mut Vec<KitchenCompileDiagnostic>,
    ) -> SmallStrMap<'a, &'a FixtureInstance> {
        let mut fixtures = SmallStrMap::new();
        let mut circuit_loads: SmallStrMap<'_, f64> = SmallStrMap::new();
        let mut header_loads: SmallStrMap<'_, f64> = SmallStrMap::new();

        for (i, fx) in self.fixtures.iter().enumerate() {
            let p = format!("$.fixtures[{i}]");
            if !is_valid_generic_archetype_id(&fx.archetype_id) {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_ARCHETYPE_ID",
                    format!("{p}.archetype_id"),
                    format!(
                        "archetype_id {:?} must match ^(NSF|ARCH)-[A-Z0-9-]+$",
                        fx.archetype_id
                    ),
                    vec![
                        "use a vendor-agnostic archetype like ARCH-COMBI-10PAN or NSF-FRYER-50LB"
                            .to_string(),
                    ],
                ));
            }
            if let Some(tok) = find_oem_brand_leak(&fx.fixture_id)
                .or_else(|| find_oem_brand_leak(&fx.archetype_id))
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "OEM_BRAND_LEAK",
                    &p,
                    format!("Law V-L16 forbids OEM brand token {tok:?} in fixture declaration"),
                    vec![
                        "strip OEM brand names and reference generic NSF-/ARCH- archetype"
                            .to_string(),
                    ],
                ));
            }
            if !fx.rated_power_w.is_finite() || fx.rated_power_w < 0.0 {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_FIXTURE_POWER",
                    format!("{p}.rated_power_w"),
                    "rated_power_w must be finite and non-negative".to_string(),
                    vec!["provide rated_power_w >= 0".to_string()],
                ));
            }
            if [fx.width_mm, fx.depth_mm, fx.height_mm]
                .iter()
                .any(|size| !size.is_finite() || *size <= 0.0)
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_FIXTURE_SIZE",
                    &p,
                    format!(
                        "fixture {} needs width_mm, depth_mm and height_mm above 0",
                        fx.fixture_id
                    ),
                    vec!["give the outside dimensions in mm".to_string()],
                ));
            }
            if let Some(cid) = &fx.circuit_id {
                if circuits.contains_key(cid.as_str()) {
                    *circuit_loads.get_or_insert_with(cid.as_str(), || 0.0) += fx.rated_power_w;
                } else {
                    diags.push(KitchenCompileDiagnostic::error(
                        "UNKNOWN_CIRCUIT_REF",
                        format!("{p}.circuit_id"),
                        format!(
                            "fixture {} references unknown circuit {cid:?}",
                            fx.fixture_id
                        ),
                        vec!["declare the circuit in $.circuits".to_string()],
                    ));
                }
            }
            if let Some(hid) = &fx.gas_header_id {
                if headers.contains_key(hid.as_str()) {
                    *header_loads.get_or_insert_with(hid.as_str(), || 0.0) += fx.rated_power_w;
                } else {
                    diags.push(KitchenCompileDiagnostic::error(
                        "UNKNOWN_GAS_HEADER_REF",
                        format!("{p}.gas_header_id"),
                        format!(
                            "fixture {} references unknown gas header {hid:?}",
                            fx.fixture_id
                        ),
                        vec!["declare the header in $.gas_headers".to_string()],
                    ));
                }
            }
            fixtures.insert(fx.fixture_id.as_str(), fx);
        }

        check_utility_load_limits(circuits, &circuit_loads, headers, &header_loads, diags);
        fixtures
    }

    fn validate_carriers_and_walkins<'a>(
        &'a self,
        fixtures: &SmallStrMap<'a, &'a FixtureInstance>,
        diags: &mut Vec<KitchenCompileDiagnostic>,
    ) -> SmallStrMap<'a, &'a CarrierTransitBatchInput> {
        let mut carriers = SmallStrMap::new();
        for (i, car) in self.carriers.iter().enumerate() {
            let p = format!("$.carriers[{i}]");
            if !is_valid_generic_archetype_id(&car.archetype_id) {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_ARCHETYPE_ID",
                    format!("{p}.archetype_id"),
                    format!(
                        "carrier archetype_id {:?} must match ^(NSF|ARCH)-[A-Z0-9-]+$",
                        car.archetype_id
                    ),
                    vec!["use ARCH-CARRIER-FRONTLOAD-11IN".to_string()],
                ));
            }
            if !car.ua_w_per_k.is_finite()
                || car.ua_w_per_k <= 0.0
                || !car.transit_duration_s.is_finite()
                || car.transit_duration_s < 0.0
                || !car.door_open_duration_s.is_finite()
                || car.door_open_duration_s < 0.0
                || !car.internal_volume_m3.is_finite()
                || car.internal_volume_m3 <= 0.0
                || !car.initial_interior_k.is_finite()
                || car.initial_interior_k <= 200.0
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_CARRIER_SPEC",
                    p,
                    "carrier UA and internal volume must be positive finite, transit_duration_s and \
                     door_open_duration_s at least 0, initial_interior_k above 200 K"
                        .to_string(),
                    vec!["specify measured insulated shell UA [W/K]".to_string()],
                ));
            }
            carriers.insert(car.carrier_id.as_str(), car);
        }
        for (i, wi) in self.walk_ins.iter().enumerate() {
            let p = format!("$.walk_ins[{i}]");
            if !fixtures.contains_key(wi.fixture_id.as_str()) {
                diags.push(KitchenCompileDiagnostic::error(
                    "UNKNOWN_FIXTURE_REF",
                    format!("{p}.fixture_id"),
                    format!(
                        "walk-in {} references unknown fixture {:?}",
                        wi.walkin_id, wi.fixture_id
                    ),
                    vec!["declare the walk-in fixture in $.fixtures".to_string()],
                ));
            }
            if !wi.internal_volume_m3.is_finite()
                || wi.internal_volume_m3 <= 0.0
                || !wi.wall_r_value_m2_k_w.is_finite()
                || wi.wall_r_value_m2_k_w <= 0.0
                || !wi.evaporator_capacity_w.is_finite()
                || wi.evaporator_capacity_w <= 0.0
                || !wi.door_area_m2.is_finite()
                || wi.door_area_m2 <= 0.0
                || !wi.setpoint_k.is_finite()
                || wi.setpoint_k <= 200.0
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_WALKIN_SPEC",
                    p,
                    "walk-in volume, wall R-value, evaporator capacity and door area must be positive \
                     finite, the setpoint above 200 K"
                        .to_string(),
                    vec!["provide measured walk-in box volume [m^3] and R-value".to_string()],
                ));
            }
        }
        carriers
    }

    fn validate_vessels<'a>(
        &'a self,
        diags: &mut Vec<KitchenCompileDiagnostic>,
    ) -> SmallStrMap<'a, &'a CookwareVessel> {
        let mut vessels = SmallStrMap::new();
        for (i, v) in self.vessels.iter().enumerate() {
            let p = format!("$.vessels[{i}]");
            if !v.diameter_or_width_mm.is_finite()
                || v.diameter_or_width_mm <= 0.0
                || !v.length_mm.is_finite()
                || v.length_mm <= 0.0
                || !v.height_mm.is_finite()
                || v.height_mm <= 0.0
                || !v.empty_mass_kg.is_finite()
                || v.empty_mass_kg <= 0.0
                || !v.wall_thickness_mm.is_finite()
                || v.wall_thickness_mm <= 0.0
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_VESSEL_GEOMETRY",
                    p,
                    format!(
                        "vessel {} dimensions and mass must be positive finite",
                        v.vessel_id
                    ),
                    vec!["provide positive mm dimensions and kg tare mass".to_string()],
                ));
            }
            vessels.insert(v.vessel_id.as_str(), v);
        }
        vessels
    }

    fn validate_batches<'a>(
        &'a self,
        vessels: &SmallStrMap<'a, &'a CookwareVessel>,
        diags: &mut Vec<KitchenCompileDiagnostic>,
    ) -> SmallStrMap<'a, &'a InitialFoodBatch> {
        let mut batches = SmallStrMap::new();
        for (i, b) in self.batches.iter().enumerate() {
            let p = format!("$.batches[{i}]");
            if !vessels.contains_key(b.vessel_id.as_str()) {
                diags.push(KitchenCompileDiagnostic::error(
                    "UNKNOWN_VESSEL_REF",
                    format!("{p}.vessel_id"),
                    format!(
                        "batch {} references unknown vessel {:?}",
                        b.batch_id, b.vessel_id
                    ),
                    vec!["declare the vessel in $.vessels".to_string()],
                ));
            }
            if !b.mass_kg.is_finite()
                || b.mass_kg <= 0.0
                || !b.thickness_mm.is_finite()
                || b.thickness_mm <= 0.0
                || !b.initial_temp_k.is_finite()
                || !(200.0..=550.0).contains(&b.initial_temp_k)
                || !b.initial_aw.is_finite()
                || !(0.0..=1.0).contains(&b.initial_aw)
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_FOOD_BATCH",
                    p,
                    format!(
                        "batch {} mass, thickness, temperature, or a_w out of physical bounds",
                        b.batch_id
                    ),
                    vec![
                        "specify positive mass_kg/thickness_mm, temp in [200,550] K, a_w in [0,1]"
                            .to_string(),
                    ],
                ));
            }
            batches.insert(b.batch_id.as_str(), b);
        }
        batches
    }

    fn validate_gestures_and_compatibility(
        &self,
        ctx: &ValidationIndex<'_>,
        diags: &mut Vec<KitchenCompileDiagnostic>,
    ) {
        let mut seen_gestures: SmallStrSet<'_> = SmallStrSet::new();
        let mut fixture_vessels: SmallStrMap<'_, SmallStrSet<'_>> = SmallStrMap::new();
        let mut fixture_max_setpoint: SmallStrMap<'_, (f64, String)> = SmallStrMap::new();

        for (i, g) in self.gestures.iter().enumerate() {
            let p = format!("$.gestures[{i}]");
            if !seen_gestures.insert(g.gesture_id.as_str()) {
                diags.push(KitchenCompileDiagnostic::error(
                    "DUPLICATE_GESTURE_ID",
                    format!("{p}.gesture_id"),
                    format!("duplicate gesture_id {:?}", g.gesture_id),
                    vec!["assign unique gesture_id values".to_string()],
                ));
            }
            validate_trigger(&g.trigger, &p, diags);
            validate_gesture_kind(
                &g.kind,
                &p,
                ctx,
                &mut fixture_vessels,
                &mut fixture_max_setpoint,
                diags,
            );
        }
        validate_ptfe_thermal_limits(&fixture_vessels, &fixture_max_setpoint, ctx, diags);
        let _ = (&ctx.circuits, &ctx.headers);
    }
}

fn check_utility_load_limits(
    circuits: &SmallStrMap<'_, &ElectricalCircuitSpec>,
    circuit_loads: &SmallStrMap<'_, f64>,
    headers: &SmallStrMap<'_, &GasHeaderSpec>,
    header_loads: &SmallStrMap<'_, f64>,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    for (cid, &total_w) in circuit_loads.iter() {
        if let Some(c) = circuits.get(cid) {
            let limit_w = c.max_continuous_watts();
            if total_w > limit_w + 1e-6 {
                diags.push(KitchenCompileDiagnostic::error(
                    "NEC_CONTINUOUS_LOAD_EXCEEDED",
                    format!("$.circuits[{cid}]"),
                    format!(
                        "assigned load {total_w:.1} W exceeds NEC 210.20 80% continuous rating \
                         {limit_w:.1} W ({} V, {} A, {}-phase)",
                        c.voltage_v,
                        c.breaker_amps,
                        c.phases.count()
                    ),
                    vec![
                        "split equipment across dedicated branch circuits".to_string(),
                        "upgrade breaker ampacity or switch from 1-phase to 3-phase supply"
                            .to_string(),
                    ],
                ));
            }
        }
    }
    for (hid, &total_w) in header_loads.iter() {
        if let Some(h) = headers.get(hid)
            && total_w > h.max_thermal_watts + 1e-6
        {
            diags.push(KitchenCompileDiagnostic::error(
                "GAS_HEADER_CAPACITY_EXCEEDED",
                format!("$.gas_headers[{hid}]"),
                format!(
                    "connected firing load {total_w:.1} W exceeds header capacity {:.1} W",
                    h.max_thermal_watts
                ),
                vec!["upsize gas manifold diameter or add secondary header".to_string()],
            ));
        }
    }
}

fn validate_gesture_kind<'a>(
    kind: &'a CulinaryGestureKind,
    p: &str,
    ctx: &ValidationIndex<'a>,
    fixture_vessels: &mut SmallStrMap<'a, SmallStrSet<'a>>,
    fixture_max_setpoint: &mut SmallStrMap<'a, (f64, String)>,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    match kind {
        CulinaryGestureKind::LoadVessel {
            vessel_id,
            fixture_id,
            batch_id,
        } => {
            if let Some(bid) = batch_id
                && !ctx.batches.contains_key(bid.as_str())
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "UNKNOWN_BATCH_REF",
                    format!("{p}.batch_id"),
                    format!("LoadVessel references unknown batch {bid:?}"),
                    vec!["declare the batch in $.batches".to_string()],
                ));
            }
            check_vessel_fixture_compat(vessel_id, fixture_id, p, ctx, fixture_vessels, diags);
        }
        CulinaryGestureKind::TransferStation {
            vessel_id,
            from_fixture_id,
            to_fixture_id,
            transfer_duration_s,
        } => {
            if !ctx.fixtures.contains_key(from_fixture_id.as_str()) {
                diags.push(KitchenCompileDiagnostic::error(
                    "UNKNOWN_FIXTURE_REF",
                    format!("{p}.from_fixture_id"),
                    format!("TransferStation references unknown origin {from_fixture_id:?}"),
                    vec!["declare the fixture in $.fixtures".to_string()],
                ));
            }
            if !transfer_duration_s.is_finite() || *transfer_duration_s < 0.0 {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_TRANSFER_DURATION",
                    format!("{p}.transfer_duration_s"),
                    "transfer_duration_s must be finite and >= 0".to_string(),
                    vec!["provide non-negative transfer time in seconds".to_string()],
                ));
            }
            check_vessel_fixture_compat(vessel_id, to_fixture_id, p, ctx, fixture_vessels, diags);
        }
        CulinaryGestureKind::SetBurner { .. } | CulinaryGestureKind::SetCavity { .. } => {
            validate_thermal_gesture(kind, p, ctx, fixture_max_setpoint, diags);
        }
        CulinaryGestureKind::HoldInCarrier {
            vessel_id,
            carrier_id,
            duration_s,
        } => {
            if !ctx.vessels.contains_key(vessel_id.as_str())
                || !ctx.carriers.contains_key(carrier_id.as_str())
                || !duration_s.is_finite()
                || *duration_s < 0.0
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_CARRIER_HOLD",
                    p,
                    "HoldInCarrier requires declared vessel_id, carrier_id, and duration_s >= 0"
                        .to_string(),
                    vec!["verify vessel_id in $.vessels and carrier_id in $.carriers".to_string()],
                ));
            }
        }
        CulinaryGestureKind::CutOrComminute {
            batch_id,
            piece_thickness_mm,
            piece_count,
        } => {
            if !ctx.batches.contains_key(batch_id.as_str())
                || !piece_thickness_mm.is_finite()
                || *piece_thickness_mm <= 0.0
                || *piece_count < 2
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_COMMINUTION",
                    p,
                    "CutOrComminute requires declared batch, thickness > 0, piece_count >= 2"
                        .to_string(),
                    vec!["set piece_count >= 2 and positive piece_thickness_mm".to_string()],
                ));
            }
        }
        _ => {}
    }
}

fn validate_thermal_gesture<'a>(
    kind: &'a CulinaryGestureKind,
    p: &str,
    ctx: &ValidationIndex<'a>,
    fixture_max_setpoint: &mut SmallStrMap<'a, (f64, String)>,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    match kind {
        CulinaryGestureKind::SetBurner {
            fixture_id,
            power_fraction,
            target_surface_k,
        } => {
            if !ctx.fixtures.contains_key(fixture_id.as_str()) {
                diags.push(KitchenCompileDiagnostic::error(
                    "UNKNOWN_FIXTURE_REF",
                    format!("{p}.fixture_id"),
                    format!("SetBurner references unknown fixture {fixture_id:?}"),
                    vec!["declare the fixture in $.fixtures".to_string()],
                ));
            }
            if !power_fraction.is_finite() || !(0.0..=1.0).contains(power_fraction) {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_POWER_FRACTION",
                    format!("{p}.power_fraction"),
                    "power_fraction must lie in [0, 1]".to_string(),
                    vec!["clamp power_fraction to [0.0, 1.0]".to_string()],
                ));
            }
            if let Some(tk) = target_surface_k {
                record_fixture_setpoint(
                    fixture_id,
                    *tk,
                    format!("{p}.target_surface_k"),
                    fixture_max_setpoint,
                );
            }
        }
        CulinaryGestureKind::SetCavity {
            fixture_id,
            cavity_class,
            setpoint_k,
            rh_fraction,
            fan_speed_fraction,
        } => {
            if let Some(fx) = ctx.fixtures.get(fixture_id.as_str()) {
                if let Some(decl) = fx.cavity_class
                    && decl != *cavity_class
                {
                    diags.push(KitchenCompileDiagnostic::error(
                        "CAVITY_CLASS_MISMATCH",
                        format!("{p}.cavity_class"),
                        format!(
                            "fixture {fixture_id} is {decl:?} but gesture commands {cavity_class:?}"
                        ),
                        vec![format!("change cavity_class to {decl:?}")],
                    ));
                }
            } else {
                diags.push(KitchenCompileDiagnostic::error(
                    "UNKNOWN_FIXTURE_REF",
                    format!("{p}.fixture_id"),
                    format!("SetCavity references unknown fixture {fixture_id:?}"),
                    vec!["declare the fixture in $.fixtures".to_string()],
                ));
            }
            if !rh_fraction.is_finite()
                || !(0.0..=1.0).contains(rh_fraction)
                || !fan_speed_fraction.is_finite()
                || !(0.0..=1.0).contains(fan_speed_fraction)
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_CAVITY_CONTROL",
                    p,
                    "rh_fraction and fan_speed_fraction must lie in [0, 1]".to_string(),
                    vec!["use fractional values in [0.0, 1.0]".to_string()],
                ));
            }
            record_fixture_setpoint(
                fixture_id,
                *setpoint_k,
                format!("{p}.setpoint_k"),
                fixture_max_setpoint,
            );
        }
        _ => {}
    }
}

fn validate_ptfe_thermal_limits(
    fixture_vessels: &SmallStrMap<'_, SmallStrSet<'_>>,
    fixture_max_setpoint: &SmallStrMap<'_, (f64, String)>,
    ctx: &ValidationIndex<'_>,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    for (fid, vids) in fixture_vessels.iter() {
        if let Some((max_k, path)) = fixture_max_setpoint.get(fid)
            && *max_k > PTFE_MAX_SETPOINT_K
        {
            for &vid in vids.iter() {
                if let Some(v) = ctx.vessels.get(vid)
                    && v.material.is_ptfe_coated()
                {
                    diags.push(KitchenCompileDiagnostic::error(
                        "PTFE_OVERHEAT_LIMIT",
                        path.clone(),
                        format!(
                            "PTFE-coated vessel {vid} on fixture {fid} exceeds 260 C \
                             ({PTFE_MAX_SETPOINT_K} K), the limit for continuous use, with setpoint {max_k:.2} K"
                        ),
                        vec![
                            format!("lower setpoint to <= {PTFE_MAX_SETPOINT_K} K (260 C)"),
                            "switch vessel material to StainlessCladMagnetic, CastIron, or CarbonSteel"
                                .to_string(),
                        ],
                    ));
                }
            }
        }
    }
}

fn record_fixture_setpoint<'a>(
    fixture_id: &'a str,
    setpoint_k: f64,
    path: String,
    map: &mut SmallStrMap<'a, (f64, String)>,
) {
    if !setpoint_k.is_finite() {
        return;
    }
    match map.get_mut(fixture_id) {
        Some((cur, cur_path)) if setpoint_k > *cur => {
            *cur = setpoint_k;
            *cur_path = path;
        }
        None => {
            map.insert(fixture_id, (setpoint_k, path));
        }
        _ => {}
    }
}

fn validate_trigger(
    trigger: &GestureTrigger,
    path: &str,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    match trigger {
        GestureTrigger::AtTime { time_s } => {
            if !time_s.is_finite() || *time_s < 0.0 {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_GESTURE_TIME",
                    format!("{path}.trigger.time_s"),
                    "AtTime trigger time_s must be finite and >= 0".to_string(),
                    vec!["supply a non-negative timestamp in seconds".to_string()],
                ));
            }
        }
        GestureTrigger::TemperatureThreshold {
            threshold_k,
            timeout_s,
            ..
        } => {
            if !threshold_k.is_finite()
                || !(200.0..=700.0).contains(threshold_k)
                || !timeout_s.is_finite()
                || *timeout_s <= 0.0
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_TEMP_TRIGGER",
                    format!("{path}.trigger"),
                    "TemperatureThreshold must be in [200, 700] K with positive timeout_s"
                        .to_string(),
                    vec!["use Kelvin threshold and positive timeout_s".to_string()],
                ));
            }
        }
        GestureTrigger::TimerElapsed { delay_s, .. } => {
            if !delay_s.is_finite() || *delay_s < 0.0 {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_TIMER_TRIGGER",
                    format!("{path}.trigger.delay_s"),
                    "TimerElapsed delay_s must be finite and >= 0".to_string(),
                    vec!["use a non-negative delay in seconds".to_string()],
                ));
            }
        }
        GestureTrigger::MoistureActivityThreshold {
            threshold_aw,
            timeout_s,
            ..
        } => {
            if !threshold_aw.is_finite()
                || !(0.0..=1.0).contains(threshold_aw)
                || !timeout_s.is_finite()
                || *timeout_s <= 0.0
            {
                diags.push(KitchenCompileDiagnostic::error(
                    "INVALID_AW_TRIGGER",
                    format!("{path}.trigger"),
                    "MoistureActivityThreshold must have threshold_aw in [0, 1] and timeout_s > 0"
                        .to_string(),
                    vec!["specify water activity in [0.0, 1.0]".to_string()],
                ));
            }
        }
    }
}

fn check_vessel_fixture_compat<'a>(
    vessel_id: &'a str,
    fixture_id: &'a str,
    path: &str,
    ctx: &ValidationIndex<'a>,
    fixture_vessels: &mut SmallStrMap<'a, SmallStrSet<'a>>,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    let Some(vessel) = ctx.vessels.get(vessel_id) else {
        diags.push(KitchenCompileDiagnostic::error(
            "UNKNOWN_VESSEL_REF",
            format!("{path}.vessel_id"),
            format!("gesture references unknown vessel {vessel_id:?}"),
            vec!["declare vessel in $.vessels".to_string()],
        ));
        return;
    };
    let Some(fx) = ctx.fixtures.get(fixture_id) else {
        diags.push(KitchenCompileDiagnostic::error(
            "UNKNOWN_FIXTURE_REF",
            format!("{path}.fixture_id"),
            format!("gesture references unknown fixture {fixture_id:?}"),
            vec!["declare fixture in $.fixtures".to_string()],
        ));
        return;
    };
    fixture_vessels
        .get_or_insert_with(fx.fixture_id.as_str(), SmallStrSet::new)
        .insert(vessel.vessel_id.as_str());

    if fx.heating_source == HeatingSourceKind::InductionCoil && !vessel.material.is_ferromagnetic()
    {
        diags.push(KitchenCompileDiagnostic::error(
            "NON_MAGNETIC_VESSEL_ON_INDUCTION",
            path,
            format!(
                "non-magnetic vessel {vessel_id} ({:?}) cannot couple to induction fixture {fixture_id}",
                vessel.material
            ),
            vec![
                "switch vessel material to StainlessCladMagnetic".to_string(),
                "switch vessel material to CastIron or CarbonSteel".to_string(),
                "move vessel to a GasBurner or ElectricResistance fixture".to_string(),
            ],
        ));
    }
    if let Some(hob_d) = fx.hob_diameter_mm
        && vessel.diameter_or_width_mm > hob_d * 1.25
    {
        diags.push(KitchenCompileDiagnostic::error(
            "PAN_EXCEEDS_HOB",
            path,
            format!(
                "vessel {vessel_id} diameter {:.1} mm exceeds 1.25x hob diameter {:.1} mm on {fixture_id}",
                vessel.diameter_or_width_mm, hob_d
            ),
            vec![format!(
                "select a vessel <= {:.1} mm or a larger burner/hob",
                hob_d * 1.25
            )],
        ));
    }
    check_vessel_cavity_fit(vessel, fx, path, diags);
}

fn check_vessel_cavity_fit(
    vessel: &CookwareVessel,
    fx: &FixtureInstance,
    path: &str,
    diags: &mut Vec<KitchenCompileDiagnostic>,
) {
    if let Some(pitch) = fx.rack_pitch_mm
        && vessel.height_mm > pitch
    {
        diags.push(KitchenCompileDiagnostic::error(
            "PAN_EXCEEDS_RACK_PITCH",
            path,
            format!(
                "vessel {} height {:.1} mm exceeds rack pitch {pitch:.1} mm in {}",
                vessel.vessel_id, vessel.height_mm, fx.fixture_id
            ),
            vec![
                "switch from 4-inch/6-inch hotel pan to Full2In (65 mm) pan".to_string(),
                "skip every second rack rail to double effective pitch".to_string(),
            ],
        ));
    }
    if let (Some(cw), Some(cd), Some(ch)) =
        (fx.cavity_width_mm, fx.cavity_depth_mm, fx.cavity_height_mm)
    {
        let fits_rot_0 = vessel.diameter_or_width_mm <= cw && vessel.length_mm <= cd;
        let fits_rot_90 = vessel.length_mm <= cw && vessel.diameter_or_width_mm <= cd;
        if !(fits_rot_0 || fits_rot_90) || vessel.height_mm > ch {
            diags.push(KitchenCompileDiagnostic::error(
                "VESSEL_EXCEEDS_CAVITY",
                path,
                format!(
                    "vessel {} ({:.0}x{:.0}x{:.0} mm) does not fit cavity of {} \
                     ({cw:.0}x{cd:.0}x{ch:.0} mm)",
                    vessel.vessel_id,
                    vessel.length_mm,
                    vessel.diameter_or_width_mm,
                    vessel.height_mm,
                    fx.fixture_id
                ),
                vec![
                    "use a half-size GN 1/2 hotel pan or half-sheet pan".to_string(),
                    "assign batch to a larger full-size cavity fixture".to_string(),
                ],
            ));
        }
    }
}

// ===========================================================================
// Canonical JSON Serialization & Deserialization
// ===========================================================================

#[inline(never)]
fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k.to_string(), v);
    }
    JsonValue::Object(map)
}

fn opt_str(v: Option<&str>) -> JsonValue {
    v.map_or(JsonValue::Null, |s| JsonValue::String(s.to_string()))
}

fn opt_f64(v: Option<f64>) -> JsonValue {
    v.map_or(JsonValue::Null, JsonValue::Number)
}

#[inline(never)]
fn as_obj<'a>(
    v: &'a JsonValue,
    path: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, KitchenIrError> {
    match v {
        JsonValue::Object(m) => Ok(m),
        _ => Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: "expected JSON object".to_string(),
        }),
    }
}

#[inline(never)]
fn req<'a>(
    m: &'a BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<&'a JsonValue, KitchenIrError> {
    m.get(key).ok_or_else(|| KitchenIrError::SchemaField {
        path: format!("{path}.{key}"),
        detail: "missing required field".to_string(),
    })
}

#[inline(never)]
fn req_str(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<String, KitchenIrError> {
    match req(m, key, path)? {
        JsonValue::String(s) => Ok(s.clone()),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected string".to_string(),
        }),
    }
}

#[inline(never)]
fn opt_str_field(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<Option<String>, KitchenIrError> {
    match m.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok(Some(s.clone())),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected string or null".to_string(),
        }),
    }
}

#[inline(never)]
fn req_f64(m: &BTreeMap<String, JsonValue>, key: &str, path: &str) -> Result<f64, KitchenIrError> {
    match req(m, key, path)? {
        JsonValue::Number(v) if v.is_finite() => Ok(*v),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected finite number".to_string(),
        }),
    }
}

#[inline(never)]
fn opt_f64_field(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<Option<f64>, KitchenIrError> {
    match m.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(v)) if v.is_finite() => Ok(Some(*v)),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected finite number or null".to_string(),
        }),
    }
}

#[inline(never)]
fn req_bool(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<bool, KitchenIrError> {
    match req(m, key, path)? {
        JsonValue::Bool(b) => Ok(*b),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected boolean".to_string(),
        }),
    }
}

#[inline(never)]
fn req_u32(m: &BTreeMap<String, JsonValue>, key: &str, path: &str) -> Result<u32, KitchenIrError> {
    let v = req_f64(m, key, path)?;
    if v < 0.0 || v > f64::from(u32::MAX) || (v - v.trunc()).abs() > 0.0 {
        return Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: format!("expected non-negative u32 integer, got {v}"),
        });
    }
    Ok(v as u32)
}

#[inline(never)]
fn req_arr<'a>(
    m: &'a BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<&'a [JsonValue], KitchenIrError> {
    match req(m, key, path)? {
        JsonValue::Array(items) => Ok(items.as_slice()),
        _ => Err(KitchenIrError::SchemaField {
            path: format!("{path}.{key}"),
            detail: "expected JSON array".to_string(),
        }),
    }
}

fn hood_type_str(h: HoodType) -> &'static str {
    match h {
        HoodType::TypeI => "TypeI",
        HoodType::TypeII => "TypeII",
    }
}

fn parse_hood_type(s: &str, path: &str) -> Result<HoodType, KitchenIrError> {
    match s {
        "TypeI" => Ok(HoodType::TypeI),
        "TypeII" => Ok(HoodType::TypeII),
        _ => Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: format!("unknown hood_type {s:?}"),
        }),
    }
}

fn gas_fuel_str(g: GasFuelKind) -> &'static str {
    match g {
        GasFuelKind::NaturalGas => "NaturalGas",
        GasFuelKind::LpgPropane => "LpgPropane",
    }
}

fn parse_gas_fuel(s: &str, path: &str) -> Result<GasFuelKind, KitchenIrError> {
    match s {
        "NaturalGas" => Ok(GasFuelKind::NaturalGas),
        "LpgPropane" => Ok(GasFuelKind::LpgPropane),
        _ => Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: format!("unknown gas fuel {s:?}"),
        }),
    }
}

fn cavity_class_str(c: CavityClass) -> &'static str {
    match c {
        CavityClass::CombiOven => "CombiOven",
        CavityClass::ConvectionOven => "ConvectionOven",
        CavityClass::DeckOven => "DeckOven",
        CavityClass::TiltSkillet => "TiltSkillet",
        CavityClass::FryerVat => "FryerVat",
        CavityClass::Steamer => "Steamer",
    }
}

fn parse_cavity_class(s: &str, path: &str) -> Result<CavityClass, KitchenIrError> {
    match s {
        "CombiOven" => Ok(CavityClass::CombiOven),
        "ConvectionOven" => Ok(CavityClass::ConvectionOven),
        "DeckOven" => Ok(CavityClass::DeckOven),
        "TiltSkillet" => Ok(CavityClass::TiltSkillet),
        "FryerVat" => Ok(CavityClass::FryerVat),
        "Steamer" => Ok(CavityClass::Steamer),
        _ => Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: format!("unknown cavity_class {s:?}"),
        }),
    }
}

fn heating_source_str(h: HeatingSourceKind) -> &'static str {
    match h {
        HeatingSourceKind::GasBurner => "GasBurner",
        HeatingSourceKind::ElectricResistance => "ElectricResistance",
        HeatingSourceKind::InductionCoil => "InductionCoil",
        HeatingSourceKind::SteamInjection => "SteamInjection",
        HeatingSourceKind::CompressorRefrigeration => "CompressorRefrigeration",
        HeatingSourceKind::PassiveInsulated => "PassiveInsulated",
    }
}

fn parse_heating_source(s: &str, path: &str) -> Result<HeatingSourceKind, KitchenIrError> {
    match s {
        "GasBurner" => Ok(HeatingSourceKind::GasBurner),
        "ElectricResistance" => Ok(HeatingSourceKind::ElectricResistance),
        "InductionCoil" => Ok(HeatingSourceKind::InductionCoil),
        "SteamInjection" => Ok(HeatingSourceKind::SteamInjection),
        "CompressorRefrigeration" => Ok(HeatingSourceKind::CompressorRefrigeration),
        "PassiveInsulated" => Ok(HeatingSourceKind::PassiveInsulated),
        _ => Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: format!("unknown heating_source {s:?}"),
        }),
    }
}

fn vessel_material_str(m: VesselMaterial) -> &'static str {
    match m {
        VesselMaterial::CastIron => "CastIron",
        VesselMaterial::CarbonSteel => "CarbonSteel",
        VesselMaterial::StainlessCladMagnetic => "StainlessCladMagnetic",
        VesselMaterial::AluminumNonMagnetic => "AluminumNonMagnetic",
        VesselMaterial::CopperNonMagnetic => "CopperNonMagnetic",
        VesselMaterial::PtfeCoatedAluminum => "PtfeCoatedAluminum",
        VesselMaterial::PtfeCoatedStainless => "PtfeCoatedStainless",
        VesselMaterial::Polycarbonate => "Polycarbonate",
    }
}

fn parse_vessel_material(s: &str, path: &str) -> Result<VesselMaterial, KitchenIrError> {
    match s {
        "CastIron" => Ok(VesselMaterial::CastIron),
        "CarbonSteel" => Ok(VesselMaterial::CarbonSteel),
        "StainlessCladMagnetic" => Ok(VesselMaterial::StainlessCladMagnetic),
        "AluminumNonMagnetic" => Ok(VesselMaterial::AluminumNonMagnetic),
        "CopperNonMagnetic" => Ok(VesselMaterial::CopperNonMagnetic),
        "PtfeCoatedAluminum" => Ok(VesselMaterial::PtfeCoatedAluminum),
        "PtfeCoatedStainless" => Ok(VesselMaterial::PtfeCoatedStainless),
        "Polycarbonate" => Ok(VesselMaterial::Polycarbonate),
        _ => Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: format!("unknown vessel material {s:?}"),
        }),
    }
}

fn hotel_pan_str(h: HotelPanSize) -> &'static str {
    match h {
        HotelPanSize::Full2In => "Full2In",
        HotelPanSize::Full4In => "Full4In",
        HotelPanSize::Full6In => "Full6In",
        HotelPanSize::Half2In => "Half2In",
        HotelPanSize::Half4In => "Half4In",
        HotelPanSize::RoundSkillet => "RoundSkillet",
        HotelPanSize::StockPot => "StockPot",
        HotelPanSize::SheetPanFull => "SheetPanFull",
        HotelPanSize::SheetPanHalf => "SheetPanHalf",
    }
}

fn parse_hotel_pan(s: &str, path: &str) -> Result<HotelPanSize, KitchenIrError> {
    match s {
        "Full2In" => Ok(HotelPanSize::Full2In),
        "Full4In" => Ok(HotelPanSize::Full4In),
        "Full6In" => Ok(HotelPanSize::Full6In),
        "Half2In" => Ok(HotelPanSize::Half2In),
        "Half4In" => Ok(HotelPanSize::Half4In),
        "RoundSkillet" => Ok(HotelPanSize::RoundSkillet),
        "StockPot" => Ok(HotelPanSize::StockPot),
        "SheetPanFull" => Ok(HotelPanSize::SheetPanFull),
        "SheetPanHalf" => Ok(HotelPanSize::SheetPanHalf),
        _ => Err(KitchenIrError::SchemaField {
            path: path.to_string(),
            detail: format!("unknown hotel pan form {s:?}"),
        }),
    }
}

impl KitchenAssembly {
    /// Convert into canonical sorted-key `JsonValue` DOM.
    #[must_use]
    pub fn to_json_value(&self) -> JsonValue {
        obj(vec![
            (
                "schema_version",
                JsonValue::Number(f64::from(self.schema_version)),
            ),
            ("assembly_id", JsonValue::String(self.assembly_id.clone())),
            ("shell", encode_shell(&self.shell)),
            ("ambient", encode_ambient(&self.ambient)),
            (
                "hoods",
                JsonValue::Array(self.hoods.iter().map(encode_hood).collect()),
            ),
            (
                "circuits",
                JsonValue::Array(self.circuits.iter().map(encode_circuit).collect()),
            ),
            (
                "gas_headers",
                JsonValue::Array(self.gas_headers.iter().map(encode_gas_header).collect()),
            ),
            (
                "fixtures",
                JsonValue::Array(self.fixtures.iter().map(encode_fixture).collect()),
            ),
            (
                "walk_ins",
                JsonValue::Array(self.walk_ins.iter().map(encode_walkin).collect()),
            ),
            (
                "carriers",
                JsonValue::Array(self.carriers.iter().map(encode_carrier).collect()),
            ),
            (
                "vessels",
                JsonValue::Array(self.vessels.iter().map(encode_vessel).collect()),
            ),
            (
                "batches",
                JsonValue::Array(self.batches.iter().map(encode_batch).collect()),
            ),
            (
                "gestures",
                JsonValue::Array(self.gestures.iter().map(encode_gesture).collect()),
            ),
        ])
    }

    /// Decode a `KitchenAssembly` from a parsed `JsonValue` DOM.
    pub fn from_json_value(value: &JsonValue) -> Result<Self, KitchenIrError> {
        let m = as_obj(value, "$")?;
        let schema_version = req_u32(m, "schema_version", "$")?;
        if schema_version != KITCHEN_ASSEMBLY_SCHEMA_VERSION {
            return Err(KitchenIrError::UnsupportedSchemaVersion {
                found: schema_version,
                expected: KITCHEN_ASSEMBLY_SCHEMA_VERSION,
            });
        }
        Ok(Self {
            schema_version,
            assembly_id: req_str(m, "assembly_id", "$")?,
            shell: decode_shell(req(m, "shell", "$")?, "$.shell")?,
            ambient: decode_ambient(req(m, "ambient", "$")?, "$.ambient")?,
            hoods: decode_list(req_arr(m, "hoods", "$")?, "$.hoods", decode_hood)?,
            circuits: decode_list(req_arr(m, "circuits", "$")?, "$.circuits", decode_circuit)?,
            gas_headers: decode_list(
                req_arr(m, "gas_headers", "$")?,
                "$.gas_headers",
                decode_gas_header,
            )?,
            fixtures: decode_list(req_arr(m, "fixtures", "$")?, "$.fixtures", decode_fixture)?,
            walk_ins: decode_list(req_arr(m, "walk_ins", "$")?, "$.walk_ins", decode_walkin)?,
            carriers: decode_list(req_arr(m, "carriers", "$")?, "$.carriers", decode_carrier)?,
            vessels: decode_list(req_arr(m, "vessels", "$")?, "$.vessels", decode_vessel)?,
            batches: decode_list(req_arr(m, "batches", "$")?, "$.batches", decode_batch)?,
            gestures: decode_list(req_arr(m, "gestures", "$")?, "$.gestures", decode_gesture)?,
        })
    }
}

fn decode_list<T>(
    arr: &[JsonValue],
    path: &str,
    f: fn(&JsonValue, &str) -> Result<T, KitchenIrError>,
) -> Result<Vec<T>, KitchenIrError> {
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(f(item, &format!("{path}[{i}]"))?);
    }
    Ok(out)
}

fn encode_shell(s: &FixedShellLayer) -> JsonValue {
    obj(vec![
        ("width_mm", JsonValue::Number(s.width_mm)),
        ("depth_mm", JsonValue::Number(s.depth_mm)),
        ("ceiling_height_mm", JsonValue::Number(s.ceiling_height_mm)),
        (
            "wall_u_value_w_m2_k",
            JsonValue::Number(s.wall_u_value_w_m2_k),
        ),
        ("slab_temp_k", JsonValue::Number(s.slab_temp_k)),
    ])
}

fn decode_shell(v: &JsonValue, p: &str) -> Result<FixedShellLayer, KitchenIrError> {
    let m = as_obj(v, p)?;
    Ok(FixedShellLayer {
        width_mm: req_f64(m, "width_mm", p)?,
        depth_mm: req_f64(m, "depth_mm", p)?,
        ceiling_height_mm: req_f64(m, "ceiling_height_mm", p)?,
        wall_u_value_w_m2_k: req_f64(m, "wall_u_value_w_m2_k", p)?,
        slab_temp_k: req_f64(m, "slab_temp_k", p)?,
    })
}

fn encode_ambient(a: &AmbientClimate) -> JsonValue {
    obj(vec![
        ("elevation_m", JsonValue::Number(a.elevation_m)),
        (
            "barometric_pressure_pa",
            JsonValue::Number(a.barometric_pressure_pa),
        ),
        (
            "barometric_provenance",
            JsonValue::String(a.barometric_provenance.clone()),
        ),
        ("t_amb_k", JsonValue::Number(a.t_amb_k)),
        ("rh_amb", JsonValue::Number(a.rh_amb)),
    ])
}

fn decode_ambient(v: &JsonValue, p: &str) -> Result<AmbientClimate, KitchenIrError> {
    let m = as_obj(v, p)?;
    Ok(AmbientClimate {
        elevation_m: req_f64(m, "elevation_m", p)?,
        barometric_pressure_pa: req_f64(m, "barometric_pressure_pa", p)?,
        barometric_provenance: req_str(m, "barometric_provenance", p)?,
        t_amb_k: req_f64(m, "t_amb_k", p)?,
        rh_amb: req_f64(m, "rh_amb", p)?,
    })
}

fn encode_hood(h: &ExhaustHoodSpec) -> JsonValue {
    obj(vec![
        ("hood_id", JsonValue::String(h.hood_id.clone())),
        (
            "hood_type",
            JsonValue::String(hood_type_str(h.hood_type).to_string()),
        ),
        ("x_min_mm", JsonValue::Number(h.x_min_mm)),
        ("y_min_mm", JsonValue::Number(h.y_min_mm)),
        ("x_max_mm", JsonValue::Number(h.x_max_mm)),
        ("y_max_mm", JsonValue::Number(h.y_max_mm)),
        ("canopy_height_mm", JsonValue::Number(h.canopy_height_mm)),
        ("exhaust_cfm", JsonValue::Number(h.exhaust_cfm)),
        (
            "makeup_air_fraction",
            JsonValue::Number(h.makeup_air_fraction),
        ),
    ])
}

fn decode_hood(v: &JsonValue, p: &str) -> Result<ExhaustHoodSpec, KitchenIrError> {
    let m = as_obj(v, p)?;
    let ht = req_str(m, "hood_type", p)?;
    Ok(ExhaustHoodSpec {
        hood_id: req_str(m, "hood_id", p)?,
        hood_type: parse_hood_type(&ht, &format!("{p}.hood_type"))?,
        x_min_mm: req_f64(m, "x_min_mm", p)?,
        y_min_mm: req_f64(m, "y_min_mm", p)?,
        x_max_mm: req_f64(m, "x_max_mm", p)?,
        y_max_mm: req_f64(m, "y_max_mm", p)?,
        canopy_height_mm: req_f64(m, "canopy_height_mm", p)?,
        exhaust_cfm: req_f64(m, "exhaust_cfm", p)?,
        makeup_air_fraction: req_f64(m, "makeup_air_fraction", p)?,
    })
}

fn encode_circuit(c: &ElectricalCircuitSpec) -> JsonValue {
    obj(vec![
        ("circuit_id", JsonValue::String(c.circuit_id.clone())),
        ("voltage_v", JsonValue::Number(c.voltage_v)),
        ("breaker_amps", JsonValue::Number(c.breaker_amps)),
        ("phases", JsonValue::Number(f64::from(c.phases.count()))),
    ])
}

fn decode_circuit(v: &JsonValue, p: &str) -> Result<ElectricalCircuitSpec, KitchenIrError> {
    let m = as_obj(v, p)?;
    let phases = match req_u32(m, "phases", p)? {
        1 => ElectricalPhase::SinglePhase,
        3 => ElectricalPhase::ThreePhase,
        other => {
            return Err(KitchenIrError::SchemaField {
                path: format!("{p}.phases"),
                detail: format!("phases must be 1 or 3, got {other}"),
            });
        }
    };
    Ok(ElectricalCircuitSpec {
        circuit_id: req_str(m, "circuit_id", p)?,
        voltage_v: req_f64(m, "voltage_v", p)?,
        breaker_amps: req_f64(m, "breaker_amps", p)?,
        phases,
    })
}

fn encode_gas_header(g: &GasHeaderSpec) -> JsonValue {
    obj(vec![
        ("header_id", JsonValue::String(g.header_id.clone())),
        ("fuel", JsonValue::String(gas_fuel_str(g.fuel).to_string())),
        (
            "manifold_pressure_pa",
            JsonValue::Number(g.manifold_pressure_pa),
        ),
        ("max_thermal_watts", JsonValue::Number(g.max_thermal_watts)),
    ])
}

fn decode_gas_header(v: &JsonValue, p: &str) -> Result<GasHeaderSpec, KitchenIrError> {
    let m = as_obj(v, p)?;
    let fuel = req_str(m, "fuel", p)?;
    Ok(GasHeaderSpec {
        header_id: req_str(m, "header_id", p)?,
        fuel: parse_gas_fuel(&fuel, &format!("{p}.fuel"))?,
        manifold_pressure_pa: req_f64(m, "manifold_pressure_pa", p)?,
        max_thermal_watts: req_f64(m, "max_thermal_watts", p)?,
    })
}

fn encode_fixture(fx: &FixtureInstance) -> JsonValue {
    let mut digests = BTreeMap::new();
    for (k, v) in &fx.matdb_card_digests {
        digests.insert(k.clone(), JsonValue::String(v.clone()));
    }
    let mut si = BTreeMap::new();
    for (k, &v) in &fx.si_parameters {
        si.insert(k.clone(), JsonValue::Number(v));
    }
    let mut pairs = vec![
        ("fixture_id", JsonValue::String(fx.fixture_id.clone())),
        ("archetype_id", JsonValue::String(fx.archetype_id.clone())),
        (
            "cavity_class",
            opt_str(fx.cavity_class.map(cavity_class_str)),
        ),
        (
            "heating_source",
            JsonValue::String(heating_source_str(fx.heating_source).to_string()),
        ),
        ("x_mm", JsonValue::Number(fx.x_mm)),
        ("y_mm", JsonValue::Number(fx.y_mm)),
        ("width_mm", JsonValue::Number(fx.width_mm)),
        ("depth_mm", JsonValue::Number(fx.depth_mm)),
        ("height_mm", JsonValue::Number(fx.height_mm)),
        ("rated_power_w", JsonValue::Number(fx.rated_power_w)),
        ("circuit_id", opt_str(fx.circuit_id.as_deref())),
        ("gas_header_id", opt_str(fx.gas_header_id.as_deref())),
        ("hob_diameter_mm", opt_f64(fx.hob_diameter_mm)),
        ("rack_pitch_mm", opt_f64(fx.rack_pitch_mm)),
        ("cavity_width_mm", opt_f64(fx.cavity_width_mm)),
        ("cavity_depth_mm", opt_f64(fx.cavity_depth_mm)),
        ("cavity_height_mm", opt_f64(fx.cavity_height_mm)),
        ("matdb_card_digests", JsonValue::Object(digests)),
        ("si_parameters", JsonValue::Object(si)),
    ];
    if let Some(facing) = fx.front_facing {
        pairs.push((
            "front_facing",
            JsonValue::String(facing.as_str().to_string()),
        ));
    }
    obj(pairs)
}

fn decode_fixture(v: &JsonValue, p: &str) -> Result<FixtureInstance, KitchenIrError> {
    let m = as_obj(v, p)?;
    let cavity_class = match opt_str_field(m, "cavity_class", p)? {
        Some(s) => Some(parse_cavity_class(&s, &format!("{p}.cavity_class"))?),
        None => None,
    };
    let hs = req_str(m, "heating_source", p)?;
    let mut matdb_card_digests = BTreeMap::new();
    for (k, val) in as_obj(
        req(m, "matdb_card_digests", p)?,
        &format!("{p}.matdb_card_digests"),
    )? {
        let JsonValue::String(s) = val else {
            return Err(KitchenIrError::SchemaField {
                path: format!("{p}.matdb_card_digests.{k}"),
                detail: "expected digest string".to_string(),
            });
        };
        matdb_card_digests.insert(k.clone(), s.clone());
    }
    let mut si_parameters = BTreeMap::new();
    for (k, val) in as_obj(req(m, "si_parameters", p)?, &format!("{p}.si_parameters"))? {
        let JsonValue::Number(n) = val else {
            return Err(KitchenIrError::SchemaField {
                path: format!("{p}.si_parameters.{k}"),
                detail: "expected finite SI number".to_string(),
            });
        };
        si_parameters.insert(k.clone(), *n);
    }
    let front_facing = match opt_str_field(m, "front_facing", p)? {
        Some(token) => {
            Some(
                FixtureFacing::parse(&token).ok_or_else(|| KitchenIrError::SchemaField {
                    path: format!("{p}.front_facing"),
                    detail: format!("unknown front_facing {token:?} (expected +x, -x, +y or -y)"),
                })?,
            )
        }
        None => None,
    };
    Ok(FixtureInstance {
        fixture_id: req_str(m, "fixture_id", p)?,
        archetype_id: req_str(m, "archetype_id", p)?,
        cavity_class,
        heating_source: parse_heating_source(&hs, &format!("{p}.heating_source"))?,
        x_mm: req_f64(m, "x_mm", p)?,
        y_mm: req_f64(m, "y_mm", p)?,
        width_mm: req_f64(m, "width_mm", p)?,
        depth_mm: req_f64(m, "depth_mm", p)?,
        height_mm: req_f64(m, "height_mm", p)?,
        rated_power_w: req_f64(m, "rated_power_w", p)?,
        circuit_id: opt_str_field(m, "circuit_id", p)?,
        gas_header_id: opt_str_field(m, "gas_header_id", p)?,
        hob_diameter_mm: opt_f64_field(m, "hob_diameter_mm", p)?,
        rack_pitch_mm: opt_f64_field(m, "rack_pitch_mm", p)?,
        cavity_width_mm: opt_f64_field(m, "cavity_width_mm", p)?,
        cavity_depth_mm: opt_f64_field(m, "cavity_depth_mm", p)?,
        cavity_height_mm: opt_f64_field(m, "cavity_height_mm", p)?,
        matdb_card_digests,
        si_parameters,
        front_facing,
    })
}

fn encode_walkin(w: &WalkInPhysicalSpec) -> JsonValue {
    obj(vec![
        ("walkin_id", JsonValue::String(w.walkin_id.clone())),
        ("fixture_id", JsonValue::String(w.fixture_id.clone())),
        (
            "internal_volume_m3",
            JsonValue::Number(w.internal_volume_m3),
        ),
        (
            "wall_r_value_m2_k_w",
            JsonValue::Number(w.wall_r_value_m2_k_w),
        ),
        ("door_area_m2", JsonValue::Number(w.door_area_m2)),
        ("setpoint_k", JsonValue::Number(w.setpoint_k)),
        (
            "evaporator_capacity_w",
            JsonValue::Number(w.evaporator_capacity_w),
        ),
        (
            "refrigerant_card_digest",
            JsonValue::String(w.refrigerant_card_digest.clone()),
        ),
    ])
}

fn decode_walkin(v: &JsonValue, p: &str) -> Result<WalkInPhysicalSpec, KitchenIrError> {
    let m = as_obj(v, p)?;
    Ok(WalkInPhysicalSpec {
        walkin_id: req_str(m, "walkin_id", p)?,
        fixture_id: req_str(m, "fixture_id", p)?,
        internal_volume_m3: req_f64(m, "internal_volume_m3", p)?,
        wall_r_value_m2_k_w: req_f64(m, "wall_r_value_m2_k_w", p)?,
        door_area_m2: req_f64(m, "door_area_m2", p)?,
        setpoint_k: req_f64(m, "setpoint_k", p)?,
        evaporator_capacity_w: req_f64(m, "evaporator_capacity_w", p)?,
        refrigerant_card_digest: req_str(m, "refrigerant_card_digest", p)?,
    })
}

fn encode_carrier(c: &CarrierTransitBatchInput) -> JsonValue {
    obj(vec![
        ("carrier_id", JsonValue::String(c.carrier_id.clone())),
        ("archetype_id", JsonValue::String(c.archetype_id.clone())),
        (
            "internal_volume_m3",
            JsonValue::Number(c.internal_volume_m3),
        ),
        ("ua_w_per_k", JsonValue::Number(c.ua_w_per_k)),
        (
            "initial_interior_k",
            JsonValue::Number(c.initial_interior_k),
        ),
        (
            "transit_duration_s",
            JsonValue::Number(c.transit_duration_s),
        ),
        (
            "prior_door_open_stops",
            JsonValue::Number(f64::from(c.prior_door_open_stops)),
        ),
        (
            "door_open_duration_s",
            JsonValue::Number(c.door_open_duration_s),
        ),
    ])
}

fn decode_carrier(v: &JsonValue, p: &str) -> Result<CarrierTransitBatchInput, KitchenIrError> {
    let m = as_obj(v, p)?;
    Ok(CarrierTransitBatchInput {
        carrier_id: req_str(m, "carrier_id", p)?,
        archetype_id: req_str(m, "archetype_id", p)?,
        internal_volume_m3: req_f64(m, "internal_volume_m3", p)?,
        ua_w_per_k: req_f64(m, "ua_w_per_k", p)?,
        initial_interior_k: req_f64(m, "initial_interior_k", p)?,
        transit_duration_s: req_f64(m, "transit_duration_s", p)?,
        prior_door_open_stops: req_u32(m, "prior_door_open_stops", p)?,
        door_open_duration_s: req_f64(m, "door_open_duration_s", p)?,
    })
}

fn encode_vessel(v: &CookwareVessel) -> JsonValue {
    obj(vec![
        ("vessel_id", JsonValue::String(v.vessel_id.clone())),
        (
            "material",
            JsonValue::String(vessel_material_str(v.material).to_string()),
        ),
        ("form", JsonValue::String(hotel_pan_str(v.form).to_string())),
        (
            "diameter_or_width_mm",
            JsonValue::Number(v.diameter_or_width_mm),
        ),
        ("length_mm", JsonValue::Number(v.length_mm)),
        ("height_mm", JsonValue::Number(v.height_mm)),
        ("wall_thickness_mm", JsonValue::Number(v.wall_thickness_mm)),
        ("empty_mass_kg", JsonValue::Number(v.empty_mass_kg)),
        ("lidded", JsonValue::Bool(v.lidded)),
        (
            "matdb_card_digest",
            JsonValue::String(v.matdb_card_digest.clone()),
        ),
    ])
}

fn decode_vessel(val: &JsonValue, p: &str) -> Result<CookwareVessel, KitchenIrError> {
    let m = as_obj(val, p)?;
    let mat = req_str(m, "material", p)?;
    let form = req_str(m, "form", p)?;
    Ok(CookwareVessel {
        vessel_id: req_str(m, "vessel_id", p)?,
        material: parse_vessel_material(&mat, &format!("{p}.material"))?,
        form: parse_hotel_pan(&form, &format!("{p}.form"))?,
        diameter_or_width_mm: req_f64(m, "diameter_or_width_mm", p)?,
        length_mm: req_f64(m, "length_mm", p)?,
        height_mm: req_f64(m, "height_mm", p)?,
        wall_thickness_mm: req_f64(m, "wall_thickness_mm", p)?,
        empty_mass_kg: req_f64(m, "empty_mass_kg", p)?,
        lidded: req_bool(m, "lidded", p)?,
        matdb_card_digest: req_str(m, "matdb_card_digest", p)?,
    })
}

fn encode_batch(b: &InitialFoodBatch) -> JsonValue {
    obj(vec![
        ("batch_id", JsonValue::String(b.batch_id.clone())),
        ("food_pack_id", JsonValue::String(b.food_pack_id.clone())),
        (
            "matdb_card_digest",
            JsonValue::String(b.matdb_card_digest.clone()),
        ),
        ("vessel_id", JsonValue::String(b.vessel_id.clone())),
        ("mass_kg", JsonValue::Number(b.mass_kg)),
        ("thickness_mm", JsonValue::Number(b.thickness_mm)),
        ("initial_temp_k", JsonValue::Number(b.initial_temp_k)),
        ("initial_aw", JsonValue::Number(b.initial_aw)),
    ])
}

fn decode_batch(v: &JsonValue, p: &str) -> Result<InitialFoodBatch, KitchenIrError> {
    let m = as_obj(v, p)?;
    Ok(InitialFoodBatch {
        batch_id: req_str(m, "batch_id", p)?,
        food_pack_id: req_str(m, "food_pack_id", p)?,
        matdb_card_digest: req_str(m, "matdb_card_digest", p)?,
        vessel_id: req_str(m, "vessel_id", p)?,
        mass_kg: req_f64(m, "mass_kg", p)?,
        thickness_mm: req_f64(m, "thickness_mm", p)?,
        initial_temp_k: req_f64(m, "initial_temp_k", p)?,
        initial_aw: req_f64(m, "initial_aw", p)?,
    })
}

fn encode_trigger(t: &GestureTrigger) -> JsonValue {
    match t {
        GestureTrigger::AtTime { time_s } => obj(vec![
            ("kind", JsonValue::String("AtTime".to_string())),
            ("time_s", JsonValue::Number(*time_s)),
        ]),
        GestureTrigger::TemperatureThreshold {
            target_id,
            threshold_k,
            rising,
            timeout_s,
        } => obj(vec![
            (
                "kind",
                JsonValue::String("TemperatureThreshold".to_string()),
            ),
            ("target_id", JsonValue::String(target_id.clone())),
            ("threshold_k", JsonValue::Number(*threshold_k)),
            ("rising", JsonValue::Bool(*rising)),
            ("timeout_s", JsonValue::Number(*timeout_s)),
        ]),
        GestureTrigger::TimerElapsed {
            after_gesture_id,
            delay_s,
        } => obj(vec![
            ("kind", JsonValue::String("TimerElapsed".to_string())),
            (
                "after_gesture_id",
                JsonValue::String(after_gesture_id.clone()),
            ),
            ("delay_s", JsonValue::Number(*delay_s)),
        ]),
        GestureTrigger::MoistureActivityThreshold {
            target_id,
            threshold_aw,
            falling,
            timeout_s,
        } => obj(vec![
            (
                "kind",
                JsonValue::String("MoistureActivityThreshold".to_string()),
            ),
            ("target_id", JsonValue::String(target_id.clone())),
            ("threshold_aw", JsonValue::Number(*threshold_aw)),
            ("falling", JsonValue::Bool(*falling)),
            ("timeout_s", JsonValue::Number(*timeout_s)),
        ]),
    }
}

fn decode_trigger(v: &JsonValue, p: &str) -> Result<GestureTrigger, KitchenIrError> {
    let m = as_obj(v, p)?;
    match req_str(m, "kind", p)?.as_str() {
        "AtTime" => Ok(GestureTrigger::AtTime {
            time_s: req_f64(m, "time_s", p)?,
        }),
        "TemperatureThreshold" => Ok(GestureTrigger::TemperatureThreshold {
            target_id: req_str(m, "target_id", p)?,
            threshold_k: req_f64(m, "threshold_k", p)?,
            rising: req_bool(m, "rising", p)?,
            timeout_s: req_f64(m, "timeout_s", p)?,
        }),
        "TimerElapsed" => Ok(GestureTrigger::TimerElapsed {
            after_gesture_id: req_str(m, "after_gesture_id", p)?,
            delay_s: req_f64(m, "delay_s", p)?,
        }),
        "MoistureActivityThreshold" => Ok(GestureTrigger::MoistureActivityThreshold {
            target_id: req_str(m, "target_id", p)?,
            threshold_aw: req_f64(m, "threshold_aw", p)?,
            falling: req_bool(m, "falling", p)?,
            timeout_s: req_f64(m, "timeout_s", p)?,
        }),
        other => Err(KitchenIrError::SchemaField {
            path: format!("{p}.kind"),
            detail: format!("unknown trigger kind {other:?}"),
        }),
    }
}

fn jstr(s: &str) -> JsonValue {
    JsonValue::String(s.to_string())
}

fn jnum(v: f64) -> JsonValue {
    JsonValue::Number(v)
}

fn encode_gesture_kind(k: &CulinaryGestureKind) -> JsonValue {
    match k {
        CulinaryGestureKind::LoadVessel {
            vessel_id,
            fixture_id,
            batch_id,
        } => obj(vec![
            ("op", jstr("LoadVessel")),
            ("vessel_id", jstr(vessel_id)),
            ("fixture_id", jstr(fixture_id)),
            ("batch_id", opt_str(batch_id.as_deref())),
        ]),
        CulinaryGestureKind::SetBurner {
            fixture_id,
            power_fraction,
            target_surface_k,
        } => obj(vec![
            ("op", jstr("SetBurner")),
            ("fixture_id", jstr(fixture_id)),
            ("power_fraction", jnum(*power_fraction)),
            ("target_surface_k", opt_f64(*target_surface_k)),
        ]),
        CulinaryGestureKind::SetCavity {
            fixture_id,
            cavity_class,
            setpoint_k,
            rh_fraction,
            fan_speed_fraction,
        } => obj(vec![
            ("op", jstr("SetCavity")),
            ("fixture_id", jstr(fixture_id)),
            ("cavity_class", jstr(cavity_class_str(*cavity_class))),
            ("setpoint_k", jnum(*setpoint_k)),
            ("rh_fraction", jnum(*rh_fraction)),
            ("fan_speed_fraction", jnum(*fan_speed_fraction)),
        ]),
        CulinaryGestureKind::OpenDoor {
            fixture_id,
            open_fraction,
        } => obj(vec![
            ("op", jstr("OpenDoor")),
            ("fixture_id", jstr(fixture_id)),
            ("open_fraction", jnum(*open_fraction)),
        ]),
        CulinaryGestureKind::CloseDoor { fixture_id } => obj(vec![
            ("op", jstr("CloseDoor")),
            ("fixture_id", jstr(fixture_id)),
        ]),
        other => encode_flow_gesture_kind(other),
    }
}

fn encode_flow_gesture_kind(k: &CulinaryGestureKind) -> JsonValue {
    match k {
        CulinaryGestureKind::Flip {
            batch_id,
            vessel_id,
        } => obj(vec![
            ("op", jstr("Flip")),
            ("batch_id", jstr(batch_id)),
            ("vessel_id", jstr(vessel_id)),
        ]),
        CulinaryGestureKind::Stir {
            vessel_id,
            intensity_fraction,
        } => obj(vec![
            ("op", jstr("Stir")),
            ("vessel_id", jstr(vessel_id)),
            ("intensity_fraction", jnum(*intensity_fraction)),
        ]),
        CulinaryGestureKind::PourStream {
            source_vessel_id,
            target_vessel_id,
            mass_kg,
            duration_s,
        } => obj(vec![
            ("op", jstr("PourStream")),
            ("source_vessel_id", jstr(source_vessel_id)),
            ("target_vessel_id", jstr(target_vessel_id)),
            ("mass_kg", jnum(*mass_kg)),
            ("duration_s", jnum(*duration_s)),
        ]),
        CulinaryGestureKind::TransferStation {
            vessel_id,
            from_fixture_id,
            to_fixture_id,
            transfer_duration_s,
        } => obj(vec![
            ("op", jstr("TransferStation")),
            ("vessel_id", jstr(vessel_id)),
            ("from_fixture_id", jstr(from_fixture_id)),
            ("to_fixture_id", jstr(to_fixture_id)),
            ("transfer_duration_s", jnum(*transfer_duration_s)),
        ]),
        CulinaryGestureKind::CutOrComminute {
            batch_id,
            piece_thickness_mm,
            piece_count,
        } => obj(vec![
            ("op", jstr("CutOrComminute")),
            ("batch_id", jstr(batch_id)),
            ("piece_thickness_mm", jnum(*piece_thickness_mm)),
            ("piece_count", jnum(f64::from(*piece_count))),
        ]),
        CulinaryGestureKind::HoldInCarrier {
            vessel_id,
            carrier_id,
            duration_s,
        } => obj(vec![
            ("op", jstr("HoldInCarrier")),
            ("vessel_id", jstr(vessel_id)),
            ("carrier_id", jstr(carrier_id)),
            ("duration_s", jnum(*duration_s)),
        ]),
        _ => JsonValue::Null,
    }
}

fn decode_gesture_kind(v: &JsonValue, p: &str) -> Result<CulinaryGestureKind, KitchenIrError> {
    let m = as_obj(v, p)?;
    match req_str(m, "op", p)?.as_str() {
        "LoadVessel" => Ok(CulinaryGestureKind::LoadVessel {
            vessel_id: req_str(m, "vessel_id", p)?,
            fixture_id: req_str(m, "fixture_id", p)?,
            batch_id: opt_str_field(m, "batch_id", p)?,
        }),
        "SetBurner" => Ok(CulinaryGestureKind::SetBurner {
            fixture_id: req_str(m, "fixture_id", p)?,
            power_fraction: req_f64(m, "power_fraction", p)?,
            target_surface_k: opt_f64_field(m, "target_surface_k", p)?,
        }),
        "SetCavity" => {
            let cc = req_str(m, "cavity_class", p)?;
            Ok(CulinaryGestureKind::SetCavity {
                fixture_id: req_str(m, "fixture_id", p)?,
                cavity_class: parse_cavity_class(&cc, &format!("{p}.cavity_class"))?,
                setpoint_k: req_f64(m, "setpoint_k", p)?,
                rh_fraction: req_f64(m, "rh_fraction", p)?,
                fan_speed_fraction: req_f64(m, "fan_speed_fraction", p)?,
            })
        }
        "OpenDoor" => Ok(CulinaryGestureKind::OpenDoor {
            fixture_id: req_str(m, "fixture_id", p)?,
            open_fraction: req_f64(m, "open_fraction", p)?,
        }),
        "CloseDoor" => Ok(CulinaryGestureKind::CloseDoor {
            fixture_id: req_str(m, "fixture_id", p)?,
        }),
        "Flip" => Ok(CulinaryGestureKind::Flip {
            batch_id: req_str(m, "batch_id", p)?,
            vessel_id: req_str(m, "vessel_id", p)?,
        }),
        "Stir" => Ok(CulinaryGestureKind::Stir {
            vessel_id: req_str(m, "vessel_id", p)?,
            intensity_fraction: req_f64(m, "intensity_fraction", p)?,
        }),
        "PourStream" => Ok(CulinaryGestureKind::PourStream {
            source_vessel_id: req_str(m, "source_vessel_id", p)?,
            target_vessel_id: req_str(m, "target_vessel_id", p)?,
            mass_kg: req_f64(m, "mass_kg", p)?,
            duration_s: req_f64(m, "duration_s", p)?,
        }),
        "TransferStation" => Ok(CulinaryGestureKind::TransferStation {
            vessel_id: req_str(m, "vessel_id", p)?,
            from_fixture_id: req_str(m, "from_fixture_id", p)?,
            to_fixture_id: req_str(m, "to_fixture_id", p)?,
            transfer_duration_s: req_f64(m, "transfer_duration_s", p)?,
        }),
        "CutOrComminute" => Ok(CulinaryGestureKind::CutOrComminute {
            batch_id: req_str(m, "batch_id", p)?,
            piece_thickness_mm: req_f64(m, "piece_thickness_mm", p)?,
            piece_count: req_u32(m, "piece_count", p)?,
        }),
        "HoldInCarrier" => Ok(CulinaryGestureKind::HoldInCarrier {
            vessel_id: req_str(m, "vessel_id", p)?,
            carrier_id: req_str(m, "carrier_id", p)?,
            duration_s: req_f64(m, "duration_s", p)?,
        }),
        other => Err(KitchenIrError::SchemaField {
            path: format!("{p}.op"),
            detail: format!("unknown gesture op {other:?}"),
        }),
    }
}

fn encode_gesture(g: &CulinaryGesture) -> JsonValue {
    obj(vec![
        ("gesture_id", JsonValue::String(g.gesture_id.clone())),
        ("trigger", encode_trigger(&g.trigger)),
        ("action", encode_gesture_kind(&g.kind)),
    ])
}

fn decode_gesture(v: &JsonValue, p: &str) -> Result<CulinaryGesture, KitchenIrError> {
    let m = as_obj(v, p)?;
    Ok(CulinaryGesture {
        gesture_id: req_str(m, "gesture_id", p)?,
        trigger: decode_trigger(req(m, "trigger", p)?, &format!("{p}.trigger"))?,
        kind: decode_gesture_kind(req(m, "action", p)?, &format!("{p}.action"))?,
    })
}
