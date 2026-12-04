//! Tracked Component oracle table and lowering-registration gate
//! (`frankensim-rc-1109-root-3gc12.14.1`).
//!
//! Every [`fs_ports::component::Component`] registered for lowering or added to
//! a [`super::LoweringGraph`] must have a validated row in
//! [`ComponentOracleTable`]. Tests that only check self-consistency
//! ([`OracleKind::SelfConsistency`]) are explicitly marked with
//! `counts_as_validation = false` and are refused by the registration gate.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::OnceLock;

use super::{LoweringError, push_json_f64, push_json_str};

/// Schema version of the tracked Component oracle table JSON document.
pub const COMPONENT_ORACLE_SCHEMA: &str = "frankensim.component_oracles.v1";

/// Embedded contents of `data/validation/component_oracles.json` so oracle
/// verification stays deterministic offline and on `wasm32`.
pub const TRACKED_COMPONENT_ORACLES_JSON: &str =
    include_str!("../../../../data/validation/component_oracles.json");

static DEFAULT_ORACLE_TABLE: OnceLock<ComponentOracleTable> = OnceLock::new();

/// Classification of the independent reference backing one oracle row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OracleKind {
    /// Analytical closed-form solution over time, space, or state.
    ClosedForm,
    /// Method of Manufactured Solutions (MMS) residual + convergence ladder.
    Manufactured,
    /// Published or measured external physical dataset.
    Measured,
    /// Exact constitutive curve / algebraic law-point check paired with a
    /// convergence order ladder.
    LawPoint,
    /// Self-consistency audit only (energy/mass balance, conformance, JVP/VJP).
    /// Explicitly excluded from validation and refused by the lowering gate.
    SelfConsistency,
}

impl OracleKind {
    /// Canonical snake-case label stored in `data/validation/component_oracles.json`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClosedForm => "closed_form",
            Self::Manufactured => "manufactured",
            Self::Measured => "measured",
            Self::LawPoint => "law_point",
            Self::SelfConsistency => "self_consistency",
        }
    }

    /// Parse a canonical `oracle_kind` tag.
    #[must_use]
    pub fn parse(tag: &str) -> Option<Self> {
        match tag {
            "closed_form" => Some(Self::ClosedForm),
            "manufactured" => Some(Self::Manufactured),
            "measured" => Some(Self::Measured),
            "law_point" => Some(Self::LawPoint),
            "self_consistency" => Some(Self::SelfConsistency),
            _ => None,
        }
    }

    /// Whether this oracle kind can count as independent validation.
    #[must_use]
    pub const fn is_validation(self) -> bool {
        !matches!(self, Self::SelfConsistency)
    }
}

impl fmt::Display for OracleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One row of the tracked Component oracle table.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentOracleRow {
    /// Canonical Rust type path of the `Component` (generic arguments stripped).
    pub component: String,
    /// Independent oracle classification.
    pub oracle_kind: OracleKind,
    /// Whether this row counts as validation. Must be `false` for
    /// [`OracleKind::SelfConsistency`].
    pub counts_as_validation: bool,
    /// Theoretical convergence order checked by `fs_mms::OrderGate`.
    pub expected_order: f64,
    /// Observed convergence order measured by the named test.
    pub observed_order: f64,
    /// Positive order tolerance (`|observed_order - expected_order| <= tolerance`).
    pub tolerance: f64,
    /// Repository-relative test file path and test function name.
    pub test_path: String,
}

impl ComponentOracleRow {
    /// Validate row metadata and numeric gate invariants.
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] if any field is empty,
    /// non-finite, marks `self_consistency` as validation, or falls outside
    /// `tolerance`.
    pub fn validate(&self) -> Result<(), LoweringError> {
        let component = self.component.trim();
        if component.is_empty() {
            return Err(LoweringError::MissingOracleRow {
                component: "<empty>".to_owned(),
                detail: "oracle row component name must be non-empty".to_owned(),
            });
        }
        if self.test_path.trim().is_empty() {
            return Err(LoweringError::MissingOracleRow {
                component: component.to_owned(),
                detail: "oracle row test_path must be non-empty".to_owned(),
            });
        }
        if !self.expected_order.is_finite()
            || !self.observed_order.is_finite()
            || !self.tolerance.is_finite()
            || self.tolerance <= 0.0
        {
            return Err(LoweringError::MissingOracleRow {
                component: component.to_owned(),
                detail: format!(
                    "oracle row requires finite orders and positive tolerance (expected={}, observed={}, tolerance={})",
                    self.expected_order, self.observed_order, self.tolerance
                ),
            });
        }
        if self.oracle_kind == OracleKind::SelfConsistency && self.counts_as_validation {
            return Err(LoweringError::MissingOracleRow {
                component: component.to_owned(),
                detail: "self_consistency rows must set counts_as_validation = false".to_owned(),
            });
        }
        if self.counts_as_validation {
            if self.expected_order <= 0.0 {
                return Err(LoweringError::MissingOracleRow {
                    component: component.to_owned(),
                    detail: format!(
                        "validated oracle row requires expected_order > 0 (got {})",
                        self.expected_order
                    ),
                });
            }
            let drift = (self.observed_order - self.expected_order).abs();
            if drift > self.tolerance {
                return Err(LoweringError::MissingOracleRow {
                    component: component.to_owned(),
                    detail: format!(
                        "observed order {:.6} differs from expected {:.6} by {:.6} > tolerance {:.6}",
                        self.observed_order, self.expected_order, drift, self.tolerance
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Canonical Component identifier for a Rust type `C`, with generic parameters
/// stripped (e.g. `fs_thermal::component::ThermalTimeline<'_>` becomes
/// `fs_thermal::component::ThermalTimeline`).
#[must_use]
pub fn canonical_component_name<C: ?Sized>() -> String {
    canonicalize_type_name(std::any::type_name::<C>())
}

/// Strip generic parameter lists (`<...>`) and surrounding whitespace from a
/// Rust type path.
#[must_use]
pub fn canonicalize_type_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut depth = 0_usize;
    for ch in raw.trim().chars() {
        match ch {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out.trim().to_owned()
}

/// Registry-enforced table mapping canonical Component names to their tracked
/// convergence-order oracle records.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ComponentOracleTable {
    rows: BTreeMap<String, ComponentOracleRow>,
}

impl ComponentOracleTable {
    /// Create an empty oracle table with zero entries.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            rows: BTreeMap::new(),
        }
    }

    /// Return the tracked default oracle table embedded from
    /// `data/validation/component_oracles.json`.
    #[must_use]
    pub fn tracked_defaults() -> Self {
        DEFAULT_ORACLE_TABLE
            .get_or_init(|| {
                Self::from_json_str(TRACKED_COMPONENT_ORACLES_JSON)
                    .expect("embedded data/validation/component_oracles.json must be valid")
            })
            .clone()
    }

    /// Parse and validate a [`ComponentOracleTable`] from canonical JSON.
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] on malformed JSON, unknown
    /// schema, duplicate component entries, or any row failing validation.
    pub fn from_json_str(json: &str) -> Result<Self, LoweringError> {
        let mut parser = JsonParser::new(json);
        let root = parser.parse_object()?;
        parser.expect_eof()?;

        let schema = root
            .get("schema")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| parse_err("missing string field 'schema'"))?;
        if schema != COMPONENT_ORACLE_SCHEMA {
            return Err(parse_err(format!(
                "unsupported oracle table schema '{schema}', expected '{COMPONENT_ORACLE_SCHEMA}'"
            )));
        }

        let rows_val = root
            .get("rows")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| parse_err("missing array field 'rows'"))?;

        let mut table = Self::empty();
        for (idx, item) in rows_val.iter().enumerate() {
            let obj = item
                .as_object()
                .ok_or_else(|| parse_err(format!("rows[{idx}] must be a JSON object")))?;
            let component = required_str(obj, "component", idx)?;
            let kind_str = required_str(obj, "oracle_kind", idx)?;
            let oracle_kind = OracleKind::parse(kind_str).ok_or_else(|| {
                parse_err(format!("rows[{idx}] unknown oracle_kind '{kind_str}'"))
            })?;
            let counts_as_validation = required_bool(obj, "counts_as_validation", idx)?;
            let expected_order = required_f64(obj, "expected_order", idx)?;
            let observed_order = required_f64(obj, "observed_order", idx)?;
            let tolerance = required_f64(obj, "tolerance", idx)?;
            let test_path = required_str(obj, "test_path", idx)?;

            let key = canonicalize_type_name(component);
            if table.rows.contains_key(&key) {
                return Err(LoweringError::MissingOracleRow {
                    component: key,
                    detail: format!("duplicate oracle row at rows[{idx}]"),
                });
            }
            table.insert(ComponentOracleRow {
                component: key,
                oracle_kind,
                counts_as_validation,
                expected_order,
                observed_order,
                tolerance,
                test_path: test_path.to_owned(),
            })?;
        }
        Ok(table)
    }

    /// Insert or replace one validated row in this table.
    ///
    /// # Errors
    /// Refuses rows violating [`ComponentOracleRow::validate`].
    pub fn insert(&mut self, mut row: ComponentOracleRow) -> Result<(), LoweringError> {
        row.component = canonicalize_type_name(&row.component);
        row.validate()?;
        self.rows.insert(row.component.clone(), row);
        Ok(())
    }

    /// Remove a component row by canonical name, returning it if present.
    pub fn remove(&mut self, component: &str) -> Option<ComponentOracleRow> {
        self.rows.remove(&canonicalize_type_name(component))
    }

    /// Look up one row by canonical Component name.
    #[must_use]
    pub fn get(&self, component: &str) -> Option<&ComponentOracleRow> {
        self.rows.get(&canonicalize_type_name(component))
    }

    /// Total number of tracked rows (both validated and `self_consistency`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether the table contains no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Iterate over all rows in deterministic component-name order.
    pub fn rows(&self) -> impl Iterator<Item = &ComponentOracleRow> {
        self.rows.values()
    }

    /// Iterate over rows that count as independent validation.
    pub fn validated_rows(&self) -> impl Iterator<Item = &ComponentOracleRow> {
        self.rows
            .values()
            .filter(|row| row.counts_as_validation && row.oracle_kind.is_validation())
    }

    /// Iterate over rows explicitly marked as self-consistency only.
    pub fn self_consistency_rows(&self) -> impl Iterator<Item = &ComponentOracleRow> {
        self.rows
            .values()
            .filter(|row| !row.counts_as_validation || !row.oracle_kind.is_validation())
    }

    /// Enforce that `component` has a validated (non-self-consistency) oracle row.
    ///
    /// # Errors
    /// Returns [`LoweringError::MissingOracleRow`] if `component` is absent,
    /// marked `self_consistency` / `counts_as_validation = false`, or fails
    /// numeric order tolerance validation.
    pub fn require_validated(&self, component: &str) -> Result<&ComponentOracleRow, LoweringError> {
        let key = canonicalize_type_name(component);
        let Some(row) = self.rows.get(&key) else {
            return Err(LoweringError::MissingOracleRow {
                component: key,
                detail: "component has no row in data/validation/component_oracles.json; add a closed-form, manufactured, measured, or law-point order test before registering for lowering".to_owned(),
            });
        };
        row.validate()?;
        if !row.counts_as_validation || !row.oracle_kind.is_validation() {
            return Err(LoweringError::MissingOracleRow {
                component: key,
                detail: format!(
                    "oracle row ({}) has counts_as_validation = false and does not count as validation",
                    row.oracle_kind
                ),
            });
        }
        Ok(row)
    }

    /// Enforce that Rust Component type `C` has a validated oracle row.
    ///
    /// # Errors
    /// Propagates [`Self::require_validated`].
    pub fn require_validated_type<C: ?Sized>(&self) -> Result<&ComponentOracleRow, LoweringError> {
        self.require_validated(&canonical_component_name::<C>())
    }

    /// Render the canonical deterministic JSON document matching
    /// `data/validation/component_oracles.json`.
    #[must_use]
    pub fn canonical_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("{\n  \"schema\": ");
        push_json_str(&mut out, COMPONENT_ORACLE_SCHEMA);
        out.push_str(",\n  \"rows\": [");
        for (idx, row) in self.rows.values().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("\n    {\n      \"component\": ");
            push_json_str(&mut out, &row.component);
            out.push_str(",\n      \"oracle_kind\": ");
            push_json_str(&mut out, row.oracle_kind.as_str());
            out.push_str(",\n      \"counts_as_validation\": ");
            out.push_str(if row.counts_as_validation {
                "true"
            } else {
                "false"
            });
            out.push_str(",\n      \"expected_order\": ");
            push_json_f64(&mut out, row.expected_order);
            out.push_str(",\n      \"observed_order\": ");
            push_json_f64(&mut out, row.observed_order);
            out.push_str(",\n      \"tolerance\": ");
            push_json_f64(&mut out, row.tolerance);
            out.push_str(",\n      \"test_path\": ");
            push_json_str(&mut out, &row.test_path);
            out.push_str("\n    }");
        }
        if !self.rows.is_empty() {
            out.push('\n');
            out.push_str("  ");
        }
        out.push_str("]\n}\n");
        out
    }
}

// ============================================================================
// Minimal Zero-Dependency Strict JSON Parser
// ============================================================================

#[derive(Debug)]
enum JsonValue {
    Object(BTreeMap<String, JsonValue>),
    Array(Vec<JsonValue>),
    Str(String),
    Number(f64),
    Bool(bool),
    Null,
}

impl JsonValue {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(v) => Some(*v),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

fn parse_err(detail: impl Into<String>) -> LoweringError {
    LoweringError::MissingOracleRow {
        component: "<oracle_table>".to_owned(),
        detail: detail.into(),
    }
}

fn required_str<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    field: &str,
    idx: usize,
) -> Result<&'a str, LoweringError> {
    obj.get(field)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| parse_err(format!("rows[{idx}] missing string field '{field}'")))
}

fn required_bool(
    obj: &BTreeMap<String, JsonValue>,
    field: &str,
    idx: usize,
) -> Result<bool, LoweringError> {
    obj.get(field)
        .and_then(JsonValue::as_bool)
        .ok_or_else(|| parse_err(format!("rows[{idx}] missing boolean field '{field}'")))
}

fn required_f64(
    obj: &BTreeMap<String, JsonValue>,
    field: &str,
    idx: usize,
) -> Result<f64, LoweringError> {
    obj.get(field)
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| parse_err(format!("rows[{idx}] missing numeric field '{field}'")))
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_eof(&mut self) -> Result<(), LoweringError> {
        self.skip_ws();
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err(parse_err(format!(
                "unexpected trailing data at byte {}",
                self.pos
            )))
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), LoweringError> {
        self.skip_ws();
        match self.bytes.get(self.pos) {
            Some(&b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(&b) => Err(parse_err(format!(
                "expected '{}' at byte {}, got '{}'",
                expected as char, self.pos, b as char
            ))),
            None => Err(parse_err(format!(
                "unexpected EOF waiting for '{}'",
                expected as char
            ))),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, LoweringError> {
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(parse_err("unexpected EOF while parsing JSON value"));
        };
        match b {
            b'{' => self.parse_object().map(JsonValue::Object),
            b'[' => self.parse_array().map(JsonValue::Array),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonValue::Number),
            other => Err(parse_err(format!(
                "unexpected byte '{}' at offset {}",
                other as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, LoweringError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(parse_err(format!(
                "invalid JSON literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_object(&mut self) -> Result<BTreeMap<String, JsonValue>, LoweringError> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            let value = self.parse_value()?;
            if map.insert(key.clone(), value).is_some() {
                return Err(parse_err(format!("duplicate JSON key '{key}'")));
            }
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                _ => {
                    return Err(parse_err(format!(
                        "expected ',' or '}}' in JSON object at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<Vec<JsonValue>, LoweringError> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => {
                    return Err(parse_err(format!(
                        "expected ',' or ']' in JSON array at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, LoweringError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                let out = self.src[start..self.pos].to_owned();
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' || b < 0x20 {
                break;
            }
            self.pos += 1;
        }
        let mut out = String::from(&self.src[start..self.pos]);
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&esc) = self.bytes.get(self.pos) else {
                        return Err(parse_err("unterminated escape sequence in JSON string"));
                    };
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
                        other => {
                            return Err(parse_err(format!(
                                "unsupported JSON string escape '\\{}'",
                                other as char
                            )));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(parse_err("unescaped control character in JSON string"));
                }
                _ => {
                    let chunk_start = self.pos - 1;
                    while let Some(&next) = self.bytes.get(self.pos) {
                        if next == b'"' || next == b'\\' || next < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    out.push_str(&self.src[chunk_start..self.pos]);
                }
            }
        }
        Err(parse_err("unterminated JSON string"))
    }

    fn parse_number(&mut self) -> Result<f64, LoweringError> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = &self.src[start..self.pos];
        let val = slice
            .parse::<f64>()
            .map_err(|_| parse_err(format!("invalid JSON number '{slice}'")))?;
        if !val.is_finite() {
            return Err(parse_err(format!("non-finite JSON number '{slice}'")));
        }
        Ok(val)
    }
}
