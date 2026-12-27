//! Version-1 scene schema (`frankensim.system.v1`) admission, unit checking,
//! explicit `matdb` / `card_hash` card-reference resolution, and SI lowering.
//!
//! `frankensim.system.v1` extends `frankensim.system.v0` (which remains
//! supported in compatibility-only mode) with four explicit contracts:
//!
//! 1. **Explicit card references**: `materials.<name>` resolves cards from a
//!    declared `card_catalog` (`packs` and/or sealed `fs-matdb-store` `stores`)
//!    by `matdb` pack ID or 64-hex `card_hash`, or pins an explicit `.fsmcdpk`
//!    `pack` path, and reports the resolved `card_hash` and `pack_hash` for
//!    every reference.
//! 2. **Explicit unit-bearing quantities**: every dimensional field requires a
//!    unit string (e.g. `"2.0 s"`, `"500 ms"`, `"1.778 g"`) or structured
//!    `{"value": 2.0, "unit": "s"}` object validated through `fs_qty::parse::parse_qty`;
//!    missing units and wrong dimensions are refused with named diagnostics.
//! 3. **Explicit element IDs**: `elements` accepts the canonical v1 array of
//!    `{"id": "...", "kind": "...", ...}` objects (as well as an ID-keyed
//!    object), refuses duplicate or malformed IDs at validation, and echoes
//!    every element ID in validation and run reports.
//! 4. **Deterministic outputs**: every catalog index uses ordered maps and all
//!    SI conversions flow through `fs_qty` and the existing `fs_system` kernel.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use fs_blake3::{ContentHash, hash_bytes};
use fs_matdb::{MaterialCard, NormalizedMaterialCardPack};
use fs_matdb_store::{CatalogPack, MaterialStore, PackKind};
use fs_qty::parse::parse_qty;
use fs_qty::{Dims, QuantitySpec};

use crate::cards::{MAX_CARD_PACK_BYTES, MAX_CARD_PACK_SOURCE_BYTES, MAX_CARD_PACKS};
use crate::material_state_input::quantity as material_quantity;

use super::materials::{self, Materials};
use super::{J, MAX_ELEMENTS, Refusal, quote};

const MAX_MATERIALS: usize = 64;
const MAX_TOTAL_PACK_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CATALOG_STORE_BYTES: u64 = MAX_TOTAL_PACK_BYTES;
const MAX_CATALOG_STORES: usize = 16;
const MAX_ELEMENT_ID_BYTES: usize = 128;

// SI base dimensions: [m, kg, s, K, A, mol].
const D_NONE: Dims = Dims([0, 0, 0, 0, 0, 0]);
const D_LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const D_AREA: Dims = Dims([2, 0, 0, 0, 0, 0]);
const D_VOLUME: Dims = Dims([3, 0, 0, 0, 0, 0]);
const D_MASS: Dims = Dims([0, 1, 0, 0, 0, 0]);
const D_DENSITY: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const D_TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const D_FREQ: Dims = Dims([0, 0, -1, 0, 0, 0]);
const D_TEMP: Dims = Dims([0, 0, 0, 1, 0, 0]);
const D_CURRENT: Dims = Dims([0, 0, 0, 0, 1, 0]);
const D_VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);
const D_FORCE: Dims = Dims([1, 1, -2, 0, 0, 0]);
const D_STIFFNESS: Dims = Dims([0, 1, -2, 0, 0, 0]);
const D_CUBIC_STIFF: Dims = Dims([-2, 1, -2, 0, 0, 0]);
const D_DAMPING: Dims = Dims([0, 1, -1, 0, 0, 0]);
const D_INERTIA: Dims = Dims([2, 1, 0, 0, 0, 0]);
const D_ENERGY: Dims = Dims([2, 1, -2, 0, 0, 0]);
const D_TORQUE: Dims = Dims([2, 1, -2, 0, 0, 0]);
const D_ROT_DAMP: Dims = Dims([2, 1, -1, 0, 0, 0]);
const D_PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const D_VOL_FLOW: Dims = Dims([3, 0, -1, 0, 0, 0]);
const D_HYD_CAP: Dims = Dims([4, -1, 2, 0, 0, 0]);
const D_HYD_RES: Dims = Dims([-4, 1, -1, 0, 0, 0]);
const D_VISCOSITY: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const D_POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const D_SPEC_ENTH: Dims = Dims([2, 0, -2, 0, 0, 0]);
const D_SPEC_HEAT: Dims = Dims([2, 0, -2, -1, 0, 0]);
const D_GAS_COND: Dims = Dims([1, 0, 1, 0, 0, 0]);
const D_MOLAR_ENERGY: Dims = Dims([2, 1, -2, 0, 0, -1]);
const D_HEAT_CAP: Dims = Dims([2, 1, -2, -1, 0, 0]);
const D_CONDUCTANCE: Dims = Dims([2, 1, -3, -1, 0, 0]);
const D_THERM_COND: Dims = Dims([1, 1, -3, -1, 0, 0]);
const D_VOL_HEAT_C: Dims = Dims([-1, 1, -2, -1, 0, 0]);
const D_CONTACT_R: Dims = Dims([0, -1, 3, 1, 0, 0]);
const D_VOLTAGE: Dims = Dims([2, 1, -3, 0, -1, 0]);
const D_CHARGE: Dims = Dims([0, 0, 1, 0, 1, 0]);
const D_FLUX: Dims = Dims([2, 1, -2, 0, -1, 0]);
const D_INDUCTANCE: Dims = Dims([2, 1, -2, 0, -2, 0]);
const D_RESISTANCE: Dims = Dims([2, 1, -3, 0, -2, 0]);
const D_RESISTANCE_RATE: Dims = Dims([2, 1, -4, 0, -2, 0]);
const D_CAPACITANCE: Dims = Dims([-2, -1, 4, 0, 2, 0]);
const D_CAP_LENGTH: Dims = Dims([-1, -1, 4, 0, 2, 0]);
const D_IND_LENGTH: Dims = Dims([3, 1, -2, 0, -2, 0]);

/// Resolved card-reference provenance record echoed in `frankensim.system.v1`
/// validation and run reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CardRefReport {
    pub material: String,
    pub ref_kind: &'static str,
    pub requested: String,
    pub pack_id: String,
    pub pack_hash: String,
    pub pack_bytes_hash: String,
    pub card_hash: String,
    pub card_state: String,
}

impl CardRefReport {
    /// Render this resolved card reference as canonical JSON.
    #[must_use]
    pub(super) fn render_json(&self) -> String {
        format!(
            "{{\"material\":{},\"ref_kind\":{},\"requested\":{},\"pack_id\":{},\"pack_hash\":{},\"pack_bytes_hash\":{},\"card_hash\":{},\"card_state\":{}}}",
            quote(&self.material),
            quote(self.ref_kind),
            quote(&self.requested),
            quote(&self.pack_id),
            quote(&self.pack_hash),
            quote(&self.pack_bytes_hash),
            quote(&self.card_hash),
            quote(&self.card_state),
        )
    }
}

/// Output of `frankensim.system.v1` validation and SI lowering.
pub(super) struct LoweredV1 {
    pub root: J,
    pub materials: Materials,
    pub card_references: Vec<CardRefReport>,
    pub element_ids: Vec<String>,
}

/// Render a slice of resolved card references as a JSON array.
#[must_use]
pub(super) fn render_card_references_json(refs: &[CardRefReport]) -> String {
    let mut out = String::from("[");
    for (index, entry) in refs.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&entry.render_json());
    }
    out.push(']');
    out
}

/// Render a slice of strings as a JSON string array.
#[must_use]
pub(super) fn render_string_array_json(items: &[String]) -> String {
    let mut out = String::from("[");
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&quote(item));
    }
    out.push(']');
    out
}

/// Append a concise text block of resolved card references to a text report.
pub(super) fn append_card_references_text(out: &mut String, refs: &[CardRefReport]) {
    if refs.is_empty() {
        return;
    }
    let _ = writeln!(out, "\nCard references:");
    for entry in refs {
        let _ = writeln!(
            out,
            "  {} ({} = {}): pack_id={} card_hash={} pack_hash={}",
            entry.material,
            entry.ref_kind,
            entry.requested,
            entry.pack_id,
            entry.card_hash,
            entry.pack_hash,
        );
    }
}

/// Validate a `frankensim.system.v1` scene and lower it into canonical SI JSON
/// plus prepared materials, card-reference receipts, and ordered element IDs.
pub(super) fn lower_scene(root: &J, scene_path: &Path) -> Result<LoweredV1, Refusal> {
    check_fields(
        root,
        &[
            "schema",
            "units",
            "duration",
            "step",
            "sample_every",
            "solver",
            "adaptive",
            "card_catalog",
            "materials",
            "elements",
            "connections",
        ],
        "scene",
        check_v0_top_level_field,
    )?;
    validate_units_header(root)?;

    let duration_s = parse_positive_quantity(
        require_field(root, "duration", "scene")?,
        D_TIME,
        "time",
        "scene.duration",
    )?;
    let step_s = parse_positive_quantity(
        require_field(root, "step", "scene")?,
        D_TIME,
        "time",
        "scene.step",
    )?;
    let sample_every_s = root
        .get("sample_every")
        .map(|val| parse_positive_quantity(val, D_TIME, "time", "scene.sample_every"))
        .transpose()?;

    let catalog = load_catalog(root, scene_path)?;
    let (materials, card_references) = load_materials(root, scene_path, &catalog)?;
    let (elements_obj, element_ids) = lower_elements(require_field(root, "elements", "scene")?)?;
    let connections = lower_connections(require_field(root, "connections", "scene")?)?;

    let mut lowered = vec![
        (
            "schema".to_owned(),
            J::Str("frankensim.system.v0".to_owned()),
        ),
        ("duration_s".to_owned(), json_num(duration_s)),
        ("step_s".to_owned(), json_num(step_s)),
    ];
    if let Some(every) = sample_every_s {
        lowered.push(("sample_every_s".to_owned(), json_num(every)));
    }
    if let Some(solver) = root.get("solver") {
        lowered.push(("solver".to_owned(), solver.clone()));
    }
    if let Some(adaptive) = root.get("adaptive") {
        lowered.push(("adaptive".to_owned(), lower_adaptive(adaptive)?));
    }
    lowered.push(("elements".to_owned(), elements_obj));
    lowered.push(("connections".to_owned(), connections));

    Ok(LoweredV1 {
        root: J::Object(lowered),
        materials,
        card_references,
        element_ids,
    })
}

fn named(code: &'static str, field: impl Into<String>, detail: impl Into<String>) -> Refusal {
    let field = field.into();
    let detail = detail.into();
    Refusal::Named(code, format!("{field}: {detail}"))
}

fn named_from_prefixed(code: &'static str, field: &str, err: String) -> Refusal {
    if let Some(rest) = err.strip_prefix(field)
        && (rest.starts_with(": ") || (rest.starts_with('.') && rest.contains(": ")))
    {
        return Refusal::Named(code, err);
    }
    named(code, field, err)
}

fn json_num(value: f64) -> J {
    J::Number {
        value,
        raw: format!("{value:?}"),
    }
}

fn require_field<'a>(object: &'a J, key: &str, what: &str) -> Result<&'a J, Refusal> {
    object.get(key).ok_or_else(|| {
        named(
            "system-schema-field",
            format!("{what}.{key}"),
            "required field is missing",
        )
    })
}

fn check_fields(
    value: &J,
    allowed: &[&str],
    what: &str,
    v0_hint: fn(&str, &J) -> Option<(&'static str, String)>,
) -> Result<(), Refusal> {
    let Some(object) = value.as_object() else {
        return Err(named("system-schema-field", what, "expected a JSON object"));
    };
    for (key, member) in object {
        if allowed.contains(&key.as_str()) {
            continue;
        }
        if let Some((code, detail)) = v0_hint(key, member) {
            return Err(named(code, format!("{what}.{key}"), detail));
        }
        return Err(named(
            "system-schema-field",
            format!("{what}.{key}"),
            format!("unsupported field {key:?}; supported fields: {allowed:?}"),
        ));
    }
    Ok(())
}

fn no_v0_hint(_key: &str, _value: &J) -> Option<(&'static str, String)> {
    None
}

fn check_v0_top_level_field(key: &str, value: &J) -> Option<(&'static str, String)> {
    let replacement = match key {
        "duration_s" => "duration",
        "step_s" => "step",
        "sample_every_s" => "sample_every",
        _ => return None,
    };
    Some(v0_field_error(key, replacement, value))
}

fn is_bare_si_value(value: &J) -> bool {
    match value {
        J::Number { .. } => true,
        J::Array(items) => !items.is_empty() && items.iter().all(is_bare_si_value),
        _ => false,
    }
}

fn v0_field_error(v0_key: &str, v1_key: &str, value: &J) -> (&'static str, String) {
    if is_bare_si_value(value) {
        (
            "system-unit-missing",
            format!(
                "bare SI v0 field {v0_key:?} is not allowed in frankensim.system.v1; \
                 use unit-bearing {v1_key:?} (e.g. \"<value> <unit>\" or {{\"value\": ..., \"unit\": \"...\"}})"
            ),
        )
    } else {
        (
            "system-v0-field-in-v1",
            format!(
                "v0 SI-suffixed field {v0_key:?} is replaced by unit-bearing {v1_key:?} \
                 in frankensim.system.v1"
            ),
        )
    }
}

fn validate_units_header(root: &J) -> Result<(), Refusal> {
    let Some(units) = root.get("units") else {
        return Ok(());
    };
    check_fields(units, &["system"], "scene.units", no_v0_hint)?;
    let system = units.str_field("system").ok_or_else(|| {
        named(
            "system-unit-invalid",
            "scene.units.system",
            "expected \"SI\"",
        )
    })?;
    if system != "SI" {
        return Err(named(
            "system-unit-invalid",
            "scene.units.system",
            format!("unsupported unit system {system:?}; only \"SI\" is admitted"),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Explicit unit-bearing quantity parsing (delegated to fs_qty::parse::parse_qty)
// ---------------------------------------------------------------------------

fn is_bare_number_text(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E'))
        && text.parse::<f64>().is_ok()
}

fn parse_quantity(
    value: &J,
    expected_dims: Dims,
    expected_label: &str,
    what: &str,
) -> Result<f64, Refusal> {
    let qty = match value {
        J::Number { .. } => {
            return Err(named(
                "system-unit-missing",
                what,
                format!(
                    "physical {expected_label} quantity requires an explicit unit \
                     (e.g. \"<value> <unit>\" or {{\"value\": ..., \"unit\": \"...\"}})"
                ),
            ));
        }
        J::Str(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(named(
                    "system-unit-invalid",
                    what,
                    "quantity string must not be empty",
                ));
            }
            if is_bare_number_text(trimmed) {
                return Err(named(
                    "system-unit-missing",
                    what,
                    format!("quantity {raw:?} is missing a unit for {expected_label}"),
                ));
            }
            parse_qty(trimmed).map_err(|err| named("system-unit-invalid", what, err.to_string()))?
        }
        J::Object(_) => parse_structured_quantity(value, expected_label, what)?,
        _ => {
            return Err(named(
                "system-unit-invalid",
                what,
                format!(
                    "expected a unit-bearing {expected_label} string or {{\"value\", \"unit\"}} object"
                ),
            ));
        }
    };
    if !qty.value.is_finite() {
        return Err(named(
            "system-unit-invalid",
            what,
            "quantity value must be finite",
        ));
    }
    if qty.dims != expected_dims {
        return Err(named(
            "system-unit-dimension",
            what,
            format!(
                "wrong unit dimensions for {expected_label}: expected {}, got {}",
                expected_dims.unit_string(),
                qty.dims.unit_string()
            ),
        ));
    }
    Ok(qty.value)
}

fn parse_structured_quantity(
    value: &J,
    expected_label: &str,
    what: &str,
) -> Result<fs_qty::QtyAny, Refusal> {
    check_fields(value, &["value", "unit"], what, no_v0_hint)?;
    let num_field = value.get("value").ok_or_else(|| {
        named(
            "system-unit-invalid",
            format!("{what}.value"),
            "structured quantity requires a finite numeric `value`",
        )
    })?;
    let Some(num_val) = num_field.as_f64().filter(|v| v.is_finite()) else {
        return Err(named(
            "system-unit-invalid",
            format!("{what}.value"),
            "structured quantity `value` must be a finite number",
        ));
    };
    let num_raw = num_field
        .number_raw()
        .map_or_else(|| format!("{num_val:?}"), str::to_owned);
    let unit_field = value.get("unit").ok_or_else(|| {
        named(
            "system-unit-missing",
            format!("{what}.unit"),
            format!("structured {expected_label} quantity is missing `unit`"),
        )
    })?;
    let Some(unit) = unit_field.as_str() else {
        return Err(named(
            "system-unit-invalid",
            format!("{what}.unit"),
            "unit must be a nonempty string",
        ));
    };
    if unit.trim().is_empty() {
        return Err(named(
            "system-unit-missing",
            format!("{what}.unit"),
            format!("unit for {expected_label} must not be empty"),
        ));
    }
    if unit != unit.trim()
        || !unit
            .chars()
            .next()
            .is_some_and(|ch| ch.is_alphabetic() || ch == 'µ' || ch == '%')
    {
        return Err(named(
            "system-unit-invalid",
            format!("{what}.unit"),
            format!("invalid unit token {unit:?}"),
        ));
    }
    parse_qty(&format!("1 {unit}")).map_err(|err| {
        named(
            "system-unit-invalid",
            format!("{what}.unit"),
            err.to_string(),
        )
    })?;
    parse_qty(&format!("{num_raw} {unit}"))
        .map_err(|err| named("system-unit-invalid", what, err.to_string()))
}

fn parse_positive_quantity(
    value: &J,
    expected_dims: Dims,
    expected_label: &str,
    what: &str,
) -> Result<f64, Refusal> {
    let si = parse_quantity(value, expected_dims, expected_label, what)?;
    if si <= 0.0 {
        return Err(named(
            "system-schema-field",
            what,
            format!("{expected_label} must be strictly positive"),
        ));
    }
    Ok(si)
}

fn parse_quantity_pair(
    value: &J,
    expected_dims: Dims,
    expected_label: &str,
    what: &str,
) -> Result<J, Refusal> {
    let Some([a, b]) = value.as_array() else {
        return Err(named(
            "system-schema-field",
            what,
            format!("expected two {expected_label} quantities"),
        ));
    };
    let a = parse_quantity(a, expected_dims, expected_label, &format!("{what}[0]"))?;
    let b = parse_quantity(b, expected_dims, expected_label, &format!("{what}[1]"))?;
    Ok(J::Array(vec![json_num(a), json_num(b)]))
}

fn parse_quantity_triple(
    value: &J,
    expected_dims: Dims,
    expected_label: &str,
    what: &str,
) -> Result<J, Refusal> {
    let Some([a, b, c]) = value.as_array() else {
        return Err(named(
            "system-schema-field",
            what,
            format!("expected three {expected_label} quantities"),
        ));
    };
    let a = parse_quantity(a, expected_dims, expected_label, &format!("{what}[0]"))?;
    let b = parse_quantity(b, expected_dims, expected_label, &format!("{what}[1]"))?;
    let c = parse_quantity(c, expected_dims, expected_label, &format!("{what}[2]"))?;
    Ok(J::Array(vec![json_num(a), json_num(b), json_num(c)]))
}

fn parse_quantity_array(
    value: &J,
    expected_dims: Dims,
    expected_label: &str,
    what: &str,
) -> Result<J, Refusal> {
    let rows = value.as_array().ok_or_else(|| {
        named(
            "system-schema-field",
            what,
            format!("expected an array of {expected_label} quantities"),
        )
    })?;
    let mut lowered = Vec::with_capacity(rows.len());
    for (index, item) in rows.iter().enumerate() {
        let si = parse_quantity(
            item,
            expected_dims,
            expected_label,
            &format!("{what}[{index}]"),
        )?;
        lowered.push(json_num(si));
    }
    Ok(J::Array(lowered))
}

/// Points `[x, y]` of a curve in SI. An `x` without a dimension is a ratio, such as a state of
/// charge, and may be a plain number; no curve of the table runs over an angle.
fn parse_quantity_curve(
    value: &J,
    x_dims: Dims,
    x_label: &str,
    y_dims: Dims,
    y_label: &str,
    what: &str,
) -> Result<J, Refusal> {
    let rows = value.as_array().ok_or_else(|| {
        named(
            "system-schema-field",
            what,
            format!("expected an array of [{x_label}, {y_label}] quantity pairs"),
        )
    })?;
    let mut lowered = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let Some([x, y]) = row.as_array() else {
            return Err(named(
                "system-schema-field",
                format!("{what}[{index}]"),
                format!("expected [{x_label}, {y_label}]"),
            ));
        };
        let x_si = match x.as_f64() {
            Some(ratio) if x_dims == D_NONE && ratio.is_finite() => ratio,
            _ => parse_quantity(x, x_dims, x_label, &format!("{what}[{index}][0]"))?,
        };
        let y_si = parse_quantity(y, y_dims, y_label, &format!("{what}[{index}][1]"))?;
        lowered.push(J::Array(vec![json_num(x_si), json_num(y_si)]));
    }
    Ok(J::Array(lowered))
}

fn lower_waveform(
    value: &J,
    expected_dims: Dims,
    expected_label: &str,
    what: &str,
) -> Result<J, Refusal> {
    if let Some([(key, inner)]) = value.as_object() {
        if key == "sine" {
            return lower_sine_waveform(
                inner,
                expected_dims,
                expected_label,
                &format!("{what}.sine"),
            );
        }
        if key == "table" || key == "held_table" {
            return lower_table_waveform(
                key,
                inner,
                expected_dims,
                expected_label,
                &format!("{what}.{key}"),
            );
        }
    }
    let si = parse_quantity(value, expected_dims, expected_label, what)?;
    Ok(json_num(si))
}

fn lower_sine_waveform(
    inner: &J,
    expected_dims: Dims,
    expected_label: &str,
    sub: &str,
) -> Result<J, Refusal> {
    check_fields(
        inner,
        &["amplitude", "frequency", "phase", "offset"],
        sub,
        |k, v| match k {
            "frequency_hz" => Some(v0_field_error(k, "frequency", v)),
            "phase_rad" => Some(v0_field_error(k, "phase", v)),
            _ => None,
        },
    )?;
    let amp = parse_quantity(
        require_field(inner, "amplitude", sub)?,
        expected_dims,
        expected_label,
        &format!("{sub}.amplitude"),
    )?;
    let freq = parse_quantity(
        require_field(inner, "frequency", sub)?,
        D_FREQ,
        "frequency",
        &format!("{sub}.frequency"),
    )?;
    let phase = inner
        .get("phase")
        .map(|v| parse_quantity(v, D_NONE, "angle", &format!("{sub}.phase")))
        .transpose()?
        .unwrap_or(0.0);
    let offset = inner
        .get("offset")
        .map(|v| parse_quantity(v, expected_dims, expected_label, &format!("{sub}.offset")))
        .transpose()?
        .unwrap_or(0.0);
    Ok(J::Object(vec![(
        "sine".to_owned(),
        J::Object(vec![
            ("amplitude".to_owned(), json_num(amp)),
            ("frequency_hz".to_owned(), json_num(freq)),
            ("phase_rad".to_owned(), json_num(phase)),
            ("offset".to_owned(), json_num(offset)),
        ]),
    )]))
}

fn lower_table_waveform(
    key: &str,
    inner: &J,
    expected_dims: Dims,
    expected_label: &str,
    sub: &str,
) -> Result<J, Refusal> {
    let rows = inner.as_array().ok_or_else(|| {
        named(
            "system-schema-field",
            sub,
            "expected an array of [time, value] quantity pairs",
        )
    })?;
    let mut lowered_rows = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let Some([t, v]) = row.as_array() else {
            return Err(named(
                "system-schema-field",
                format!("{sub}[{index}]"),
                "expected [time, value]",
            ));
        };
        let t_si = parse_quantity(t, D_TIME, "time", &format!("{sub}[{index}][0]"))?;
        let v_si = parse_quantity(
            v,
            expected_dims,
            expected_label,
            &format!("{sub}[{index}][1]"),
        )?;
        lowered_rows.push(J::Array(vec![json_num(t_si), json_num(v_si)]));
    }
    Ok(J::Object(vec![(key.to_owned(), J::Array(lowered_rows))]))
}

// ---------------------------------------------------------------------------
// Card catalog & explicit matdb / card_hash / pack resolution
// ---------------------------------------------------------------------------

struct CardCatalog {
    store: MaterialStore,
    bytes_by_pack_id: BTreeMap<String, Vec<u8>>,
    pack_id_by_card_hash: BTreeMap<ContentHash, String>,
    pack_id_by_pack_hash: BTreeMap<ContentHash, String>,
}

impl CardCatalog {
    fn empty() -> Result<Self, Refusal> {
        let store = MaterialStore::open(":memory:")
            .map_err(|err| named("system-card-catalog", "scene.card_catalog", err.to_string()))?;
        store
            .seal_corpus()
            .map_err(|err| named("system-card-catalog", "scene.card_catalog", err.to_string()))?;
        Ok(Self {
            store,
            bytes_by_pack_id: BTreeMap::new(),
            pack_id_by_card_hash: BTreeMap::new(),
            pack_id_by_pack_hash: BTreeMap::new(),
        })
    }

    fn resolve_matdb(
        &self,
        pack_id: &str,
        field: &str,
    ) -> Result<(NormalizedMaterialCardPack, Vec<u8>), Refusal> {
        let catalog_pack = self.store.load_catalog_pack(pack_id).map_err(|_| {
            named(
                "system-card-unknown-matdb",
                field,
                format!(
                    "unknown matdb card reference {pack_id:?}; declare it in scene.card_catalog"
                ),
            )
        })?;
        let CatalogPack::MaterialCard(pack) = catalog_pack else {
            return Err(named(
                "system-card-unknown-matdb",
                field,
                format!("matdb entry {pack_id:?} is not a material card pack"),
            ));
        };
        let bytes = self
            .bytes_by_pack_id
            .get(pack_id)
            .cloned()
            .unwrap_or_else(|| pack.to_bytes());
        Ok((pack, bytes))
    }

    fn resolve_card_hash(
        &self,
        expected: ContentHash,
        hex: &str,
        field: &str,
    ) -> Result<(NormalizedMaterialCardPack, Vec<u8>), Refusal> {
        let Some(pack_id) = self.pack_id_by_card_hash.get(&expected) else {
            if let Some(pack_id) = self.pack_id_by_pack_hash.get(&expected) {
                return Err(named(
                    "system-card-unknown-hash",
                    field,
                    format!(
                        "hash {hex} matches pack_hash of {pack_id:?}, not a card_hash; \
                         supply the card's card_hash or pin pack_hash separately"
                    ),
                ));
            }
            return Err(named(
                "system-card-unknown-hash",
                field,
                format!(
                    "unknown card_hash {hex}; no card in scene.card_catalog has this card_hash"
                ),
            ));
        };
        self.resolve_matdb(pack_id, field)
    }
}

fn load_catalog(root: &J, scene_path: &Path) -> Result<CardCatalog, Refusal> {
    let Some(catalog_val) = root.get("card_catalog") else {
        return CardCatalog::empty();
    };
    check_fields(
        catalog_val,
        &["packs", "stores"],
        "scene.card_catalog",
        no_v0_hint,
    )?;

    let mut collected: Vec<(NormalizedMaterialCardPack, Vec<u8>)> = Vec::new();
    let mut total_bytes: u64 = 0;

    if let Some(packs_val) = catalog_val.get("packs") {
        load_catalog_packs(packs_val, scene_path, &mut collected, &mut total_bytes)?;
    }
    if let Some(stores_val) = catalog_val.get("stores") {
        load_catalog_stores(stores_val, scene_path, &mut collected, &mut total_bytes)?;
    }

    build_sealed_catalog(collected)
}

fn load_catalog_packs(
    packs_val: &J,
    scene_path: &Path,
    collected: &mut Vec<(NormalizedMaterialCardPack, Vec<u8>)>,
    total_bytes: &mut u64,
) -> Result<(), Refusal> {
    let paths = packs_val.as_array().ok_or_else(|| {
        named(
            "system-card-catalog",
            "scene.card_catalog.packs",
            "expected an array of relative .fsmcdpk paths",
        )
    })?;
    if paths.len() > MAX_CARD_PACKS {
        return Err(named(
            "system-card-catalog",
            "scene.card_catalog.packs",
            format!("at most {MAX_CARD_PACKS} packs are allowed"),
        ));
    }
    for (index, entry) in paths.iter().enumerate() {
        let field = format!("scene.card_catalog.packs[{index}]");
        let rel = entry
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| named("system-card-catalog", &field, "expected a nonempty path"))?;
        if rel.len() > MAX_CARD_PACK_SOURCE_BYTES {
            return Err(named(
                "system-card-catalog",
                &field,
                format!("path exceeds {MAX_CARD_PACK_SOURCE_BYTES} bytes"),
            ));
        }
        let full = scene_path.parent().unwrap_or(Path::new(".")).join(rel);
        let limit = MAX_CARD_PACK_BYTES.min(MAX_TOTAL_PACK_BYTES.saturating_sub(*total_bytes));
        let bytes = materials::read_pack(&full, limit, &field)
            .map_err(|err| named_from_prefixed("system-card-catalog", &field, err))?;
        *total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        let pack = NormalizedMaterialCardPack::from_bytes(&bytes)
            .map_err(|err| named("system-card-catalog", &field, err.to_string()))?;
        collected.push((pack, bytes));
    }
    Ok(())
}

fn check_store_file_caps(
    is_file: bool,
    file_bytes: u64,
    prior_store_bytes: u64,
    max_store_bytes: u64,
    field: &str,
) -> Result<u64, Refusal> {
    if !is_file || file_bytes == 0 || file_bytes > max_store_bytes {
        return Err(named(
            "system-card-catalog",
            field,
            format!(
                "expected an existing non-empty regular sealed MaterialStore file \
                 of at most {max_store_bytes} bytes"
            ),
        ));
    }
    let next_total = prior_store_bytes.saturating_add(file_bytes);
    if next_total > max_store_bytes {
        return Err(named(
            "system-card-catalog",
            field,
            format!("total catalog store file bytes exceeded {max_store_bytes}"),
        ));
    }
    Ok(next_total)
}

fn load_catalog_stores(
    stores_val: &J,
    scene_path: &Path,
    collected: &mut Vec<(NormalizedMaterialCardPack, Vec<u8>)>,
    total_bytes: &mut u64,
) -> Result<(), Refusal> {
    let paths = stores_val.as_array().ok_or_else(|| {
        named(
            "system-card-catalog",
            "scene.card_catalog.stores",
            "expected an array of relative sealed MaterialStore paths",
        )
    })?;
    if paths.len() > MAX_CATALOG_STORES {
        return Err(named(
            "system-card-catalog",
            "scene.card_catalog.stores",
            format!("at most {MAX_CATALOG_STORES} stores are allowed"),
        ));
    }
    let mut total_store_bytes: u64 = 0;
    for (index, entry) in paths.iter().enumerate() {
        let field = format!("scene.card_catalog.stores[{index}]");
        total_store_bytes = load_one_catalog_store(
            entry,
            scene_path,
            &field,
            total_store_bytes,
            collected,
            total_bytes,
        )?;
    }
    Ok(())
}

fn load_one_catalog_store(
    entry: &J,
    scene_path: &Path,
    field: &str,
    total_store_bytes: u64,
    collected: &mut Vec<(NormalizedMaterialCardPack, Vec<u8>)>,
    total_bytes: &mut u64,
) -> Result<u64, Refusal> {
    let rel = entry
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| named("system-card-catalog", field, "expected a nonempty path"))?;
    if rel.len() > MAX_CARD_PACK_SOURCE_BYTES {
        return Err(named(
            "system-card-catalog",
            field,
            format!("path exceeds {MAX_CARD_PACK_SOURCE_BYTES} bytes"),
        ));
    }
    let full = scene_path.parent().unwrap_or(Path::new(".")).join(rel);
    let meta = std::fs::metadata(&full).map_err(|err| {
        named(
            "system-card-catalog",
            field,
            format!("{}: {err}", full.display()),
        )
    })?;
    let next_store_bytes = check_store_file_caps(
        meta.is_file(),
        meta.len(),
        total_store_bytes,
        MAX_CATALOG_STORE_BYTES,
        field,
    )?;
    let path_str = full.to_str().ok_or_else(|| {
        named(
            "system-card-catalog",
            field,
            "store path must be valid UTF-8",
        )
    })?;
    let store = MaterialStore::open(path_str)
        .map_err(|err| named("system-card-catalog", field, err.to_string()))?;
    store
        .require_sealed()
        .map_err(|err| named("system-card-catalog", field, err.to_string()))?;
    let rows = store
        .packs(Some(PackKind::MaterialCard))
        .map_err(|err| named("system-card-catalog", field, err.to_string()))?;
    if collected.len().saturating_add(rows.len()) > MAX_CARD_PACKS {
        return Err(named(
            "system-card-catalog",
            field,
            format!("total catalog packs exceeded {MAX_CARD_PACKS}"),
        ));
    }
    for row in rows {
        let CatalogPack::MaterialCard(pack) = store
            .load_catalog_pack(&row.pack_id)
            .map_err(|err| named("system-card-catalog", field, err.to_string()))?
        else {
            continue;
        };
        let bytes = pack.to_bytes();
        if bytes.len() as u64 > MAX_CARD_PACK_BYTES {
            return Err(named(
                "system-card-catalog",
                field,
                format!("pack {:?} exceeds {MAX_CARD_PACK_BYTES} bytes", row.pack_id),
            ));
        }
        *total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        if *total_bytes > MAX_TOTAL_PACK_BYTES {
            return Err(named(
                "system-card-catalog",
                field,
                format!("total catalog pack bytes exceeded {MAX_TOTAL_PACK_BYTES}"),
            ));
        }
        collected.push((pack, bytes));
    }
    Ok(next_store_bytes)
}

fn build_sealed_catalog(
    collected: Vec<(NormalizedMaterialCardPack, Vec<u8>)>,
) -> Result<CardCatalog, Refusal> {
    let mut bundle: Vec<CatalogPack> = Vec::new();
    let mut bytes_by_pack_id: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut pack_hash_by_pack_id: BTreeMap<String, ContentHash> = BTreeMap::new();
    let mut pack_id_by_card_hash: BTreeMap<ContentHash, String> = BTreeMap::new();
    let mut pack_id_by_pack_hash: BTreeMap<ContentHash, String> = BTreeMap::new();

    for (pack, bytes) in collected {
        let pack_id = pack.pack_id().to_owned();
        let pack_hash = pack.content_hash();
        let card_hash = pack.card().content_hash();

        if let Some(existing_pack_hash) = pack_hash_by_pack_id.get(&pack_id) {
            if *existing_pack_hash == pack_hash {
                continue;
            }
            return Err(named(
                "system-card-catalog-conflict",
                "scene.card_catalog",
                format!("conflicting card packs share pack_id {pack_id:?}"),
            ));
        }
        if let Some(existing_pack_id) = pack_id_by_card_hash.get(&card_hash) {
            return Err(named(
                "system-card-catalog-conflict",
                "scene.card_catalog",
                format!(
                    "conflicting packs {existing_pack_id:?} and {pack_id:?} share card_hash {}",
                    card_hash.to_hex()
                ),
            ));
        }
        pack_hash_by_pack_id.insert(pack_id.clone(), pack_hash);
        pack_id_by_card_hash.insert(card_hash, pack_id.clone());
        pack_id_by_pack_hash.insert(pack_hash, pack_id.clone());
        bytes_by_pack_id.insert(pack_id, bytes);
        bundle.push(CatalogPack::MaterialCard(pack));
    }

    let store = MaterialStore::open(":memory:")
        .map_err(|err| named("system-card-catalog", "scene.card_catalog", err.to_string()))?;
    store
        .ingest_bundle(&bundle)
        .map_err(|err| named("system-card-catalog", "scene.card_catalog", err.to_string()))?;
    store
        .seal_corpus()
        .map_err(|err| named("system-card-catalog", "scene.card_catalog", err.to_string()))?;
    Ok(CardCatalog {
        store,
        bytes_by_pack_id,
        pack_id_by_card_hash,
        pack_id_by_pack_hash,
    })
}

fn parse_lower_hex_hash(raw: &str, field: &str) -> Result<ContentHash, Refusal> {
    if raw.len() != 64 || !raw.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(named(
            "system-card-hash-invalid",
            field,
            format!("expected a 64-character lowercase hexadecimal BLAKE3 digest, got {raw:?}"),
        ));
    }
    ContentHash::from_hex(raw).ok_or_else(|| {
        named(
            "system-card-hash-invalid",
            field,
            "invalid hexadecimal digest",
        )
    })
}

fn load_materials(
    root: &J,
    scene_path: &Path,
    catalog: &CardCatalog,
) -> Result<(Materials, Vec<CardRefReport>), Refusal> {
    let Some(declarations) = root.get("materials") else {
        return Ok((Materials::new(), Vec::new()));
    };
    let declarations = declarations
        .as_object()
        .filter(|items| items.len() <= MAX_MATERIALS)
        .ok_or_else(|| {
            named(
                "system-schema-field",
                "scene.materials",
                format!("expected an object of at most {MAX_MATERIALS} entries"),
            )
        })?;

    let mut materials = Materials::new();
    let mut reports_by_name: BTreeMap<String, CardRefReport> = BTreeMap::new();
    let mut direct_pack_bytes: u64 = 0;

    for (name, declaration) in declarations {
        let what = format!("materials.{name}");
        if name.trim().is_empty() || materials.contains_key(name) {
            return Err(named(
                "system-schema-field",
                &what,
                "material names must be nonempty and unique",
            ));
        }
        check_fields(
            declaration,
            &[
                "matdb",
                "card_hash",
                "pack_hash",
                "pack",
                "phase",
                "temperature_axis",
                "temperature_kind",
                "state",
                "temperature_min",
                "temperature_max",
                "reference_specific_enthalpy",
                "heat_capacity_property",
                "density_property",
                "conductivity_property",
                "conductivity_kind",
                "resistivity_property",
                "dynamic_viscosity_property",
                "kinematic_viscosity_property",
                "selection",
            ],
            &what,
            |k, v| match k {
                "temperature_min_k" => Some(v0_field_error(k, "temperature_min", v)),
                "temperature_max_k" => Some(v0_field_error(k, "temperature_max", v)),
                "reference_specific_enthalpy_j_kg" => {
                    Some(v0_field_error(k, "reference_specific_enthalpy", v))
                }
                _ => None,
            },
        )?;

        let (pack, bytes, card_ref) = resolve_material_card(
            name,
            declaration,
            scene_path,
            catalog,
            &mut direct_pack_bytes,
            &what,
        )?;
        let normalized_decl = lower_material_declaration(declaration, pack.card(), &what)?;
        let prepared = materials::prepare_from_pack(name, &normalized_decl, &pack, &bytes, &what)
            .map_err(|err| named_from_prefixed("system-material-prepare", &what, err))?;
        materials.insert(name.clone(), prepared);
        reports_by_name.insert(name.clone(), card_ref);
    }

    Ok((materials, reports_by_name.into_values().collect()))
}

fn resolve_material_card(
    name: &str,
    declaration: &J,
    scene_path: &Path,
    catalog: &CardCatalog,
    direct_pack_bytes: &mut u64,
    what: &str,
) -> Result<(NormalizedMaterialCardPack, Vec<u8>, CardRefReport), Refusal> {
    let matdb = optional_nonempty_str(declaration, "matdb", what)?;
    let card_hash_str = optional_nonempty_str(declaration, "card_hash", what)?;
    let pack_hash_str = optional_nonempty_str(declaration, "pack_hash", what)?;
    let pack_rel = optional_nonempty_str(declaration, "pack", what)?;

    let parsed_card_hash = card_hash_str
        .map(|s| parse_lower_hex_hash(s, &format!("{what}.card_hash")))
        .transpose()?;
    let parsed_pack_hash = pack_hash_str
        .map(|s| parse_lower_hex_hash(s, &format!("{what}.pack_hash")))
        .transpose()?;

    let (pack, bytes, ref_kind, requested) = if let Some(rel) = pack_rel {
        let (pack, bytes) =
            load_direct_pack(rel, scene_path, direct_pack_bytes, &format!("{what}.pack"))?;
        (pack, bytes, "pack", rel.to_owned())
    } else if let Some(pack_id) = matdb {
        let (pack, bytes) = catalog.resolve_matdb(pack_id, &format!("{what}.matdb"))?;
        (pack, bytes, "matdb", pack_id.to_owned())
    } else if let (Some(expected), Some(hex)) = (parsed_card_hash, card_hash_str) {
        let (pack, bytes) =
            catalog.resolve_card_hash(expected, hex, &format!("{what}.card_hash"))?;
        (pack, bytes, "card_hash", hex.to_owned())
    } else {
        return Err(named(
            "system-card-ref",
            what,
            "material declaration requires at least one card reference: `matdb`, `card_hash`, or `pack`",
        ));
    };

    verify_card_pins(&pack, matdb, parsed_card_hash, parsed_pack_hash, what)?;

    let report = CardRefReport {
        material: name.to_owned(),
        ref_kind,
        requested,
        pack_id: pack.pack_id().to_owned(),
        pack_hash: pack.content_hash().to_hex(),
        pack_bytes_hash: hash_bytes(&bytes).to_hex(),
        card_hash: pack.card().content_hash().to_hex(),
        card_state: pack.card().id().to_string(),
    };
    Ok((pack, bytes, report))
}

fn load_direct_pack(
    rel: &str,
    scene_path: &Path,
    direct_pack_bytes: &mut u64,
    field: &str,
) -> Result<(NormalizedMaterialCardPack, Vec<u8>), Refusal> {
    if rel.len() > MAX_CARD_PACK_SOURCE_BYTES {
        return Err(named(
            "system-card-ref",
            field,
            format!("path exceeds {MAX_CARD_PACK_SOURCE_BYTES} bytes"),
        ));
    }
    let full = scene_path.parent().unwrap_or(Path::new(".")).join(rel);
    let limit = MAX_CARD_PACK_BYTES.min(MAX_TOTAL_PACK_BYTES.saturating_sub(*direct_pack_bytes));
    let bytes = materials::read_pack(&full, limit, field)
        .map_err(|err| named_from_prefixed("system-card-ref", field, err))?;
    *direct_pack_bytes = direct_pack_bytes.saturating_add(bytes.len() as u64);
    let pack = NormalizedMaterialCardPack::from_bytes(&bytes)
        .map_err(|err| named("system-card-ref", field, err.to_string()))?;
    Ok((pack, bytes))
}

fn verify_card_pins(
    pack: &NormalizedMaterialCardPack,
    matdb: Option<&str>,
    card_hash: Option<ContentHash>,
    pack_hash: Option<ContentHash>,
    what: &str,
) -> Result<(), Refusal> {
    if let Some(expected_id) = matdb
        && pack.pack_id() != expected_id
    {
        return Err(named(
            "system-card-ref-mismatch",
            format!("{what}.matdb"),
            format!(
                "resolved pack_id {:?} does not match requested matdb {:?}",
                pack.pack_id(),
                expected_id
            ),
        ));
    }
    if let Some(expected_card) = card_hash
        && pack.card().content_hash() != expected_card
    {
        return Err(named(
            "system-card-ref-mismatch",
            format!("{what}.card_hash"),
            format!(
                "resolved card_hash {} does not match pinned card_hash {}",
                pack.card().content_hash().to_hex(),
                expected_card.to_hex()
            ),
        ));
    }
    if let Some(expected_pack) = pack_hash
        && pack.content_hash() != expected_pack
    {
        return Err(named(
            "system-card-ref-mismatch",
            format!("{what}.pack_hash"),
            format!(
                "resolved pack_hash {} does not match pinned pack_hash {}",
                pack.content_hash().to_hex(),
                expected_pack.to_hex()
            ),
        ));
    }
    Ok(())
}

fn optional_nonempty_str<'a>(
    object: &'a J,
    key: &str,
    what: &str,
) -> Result<Option<&'a str>, Refusal> {
    let Some(value) = object.get(key) else {
        return Ok(None);
    };
    let text = value
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            named(
                "system-card-ref",
                format!("{what}.{key}"),
                "expected a nonempty string",
            )
        })?;
    Ok(Some(text))
}

fn lower_material_declaration(
    declaration: &J,
    card: &MaterialCard,
    what: &str,
) -> Result<J, Refusal> {
    let t_min = parse_positive_quantity(
        require_field(declaration, "temperature_min", what)?,
        D_TEMP,
        "temperature",
        &format!("{what}.temperature_min"),
    )?;
    let t_max = parse_positive_quantity(
        require_field(declaration, "temperature_max", what)?,
        D_TEMP,
        "temperature",
        &format!("{what}.temperature_max"),
    )?;
    let ref_h = parse_quantity(
        require_field(declaration, "reference_specific_enthalpy", what)?,
        D_SPEC_ENTH,
        "specific enthalpy",
        &format!("{what}.reference_specific_enthalpy"),
    )?;

    let mut out = Vec::new();
    for passthrough in [
        "phase",
        "temperature_axis",
        "temperature_kind",
        "heat_capacity_property",
        "density_property",
        "conductivity_property",
        "conductivity_kind",
        "resistivity_property",
        "dynamic_viscosity_property",
        "kinematic_viscosity_property",
        "selection",
    ] {
        if let Some(val) = declaration.get(passthrough) {
            out.push((passthrough.to_owned(), val.clone()));
        }
    }
    let state_val = require_field(declaration, "state", what)?;
    out.push((
        "state".to_owned(),
        lower_material_state(state_val, card, &format!("{what}.state"))?,
    ));
    out.push(("temperature_min_k".to_owned(), json_num(t_min)));
    out.push(("temperature_max_k".to_owned(), json_num(t_max)));
    out.push((
        "reference_specific_enthalpy_j_kg".to_owned(),
        json_num(ref_h),
    ));
    Ok(J::Object(out))
}

fn card_declared_dimensionless_axis(card: &MaterialCard, axis: &str) -> bool {
    let mut saw_dimensionless = false;
    for (_, claim) in card.claims().claims_ordered() {
        let mentions = claim.validity.bounds().contains_key(axis)
            || claim.validity.axis_quantities().contains_key(axis);
        if !mentions {
            continue;
        }
        if claim.validity.axis_quantities().get(axis) == Some(&QuantitySpec::dimensional(D_NONE)) {
            saw_dimensionless = true;
        } else {
            return false;
        }
    }
    saw_dimensionless
}

fn significand_is_nonzero(number: &str) -> bool {
    let exponent_at = number.find(['e', 'E']).unwrap_or(number.len());
    number[..exponent_at]
        .bytes()
        .any(|digit| matches!(digit, b'1'..=b'9'))
}

fn validate_dimensionless_state_literal(trimmed: &str, val_field: &str) -> Result<f64, Refusal> {
    let qty = parse_qty(trimmed)
        .map_err(|err| named("system-unit-invalid", val_field, err.to_string()))?;
    if !qty.value.is_finite()
        || qty.value.is_subnormal()
        || (qty.value == 0.0 && significand_is_nonzero(trimmed))
    {
        return Err(named(
            "system-unit-invalid",
            val_field,
            "state coordinate value must be finite, normal, and non-underflowing",
        ));
    }
    Ok(qty.value)
}

fn check_material_state_semantic_dims(
    kind_str: Option<&str>,
    dims: Dims,
    val_field: &str,
) -> Result<(), Refusal> {
    let Some(kind) = kind_str else {
        return Ok(());
    };
    if matches!(kind, "legacy" | "dimensional") {
        return Ok(());
    }
    if let Err(err) = material_quantity(kind, dims)
        && err.contains("dimensions disagree")
    {
        return Err(named("system-unit-dimension", val_field, err));
    }
    Ok(())
}

fn lower_material_state_value(
    value: &J,
    axis_name: Option<&str>,
    kind_str: Option<&str>,
    card: &MaterialCard,
    val_field: &str,
) -> Result<J, Refusal> {
    match value {
        J::Number { .. } => Err(named(
            "system-unit-missing",
            val_field,
            "state coordinate value must be a unit-bearing string or {\"value\", \"unit\"} object",
        )),
        J::Str(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(named(
                    "system-unit-invalid",
                    val_field,
                    "state coordinate quantity string must not be empty",
                ));
            }
            if is_bare_number_text(trimmed) {
                let allow_dimensionless = kind_str == Some("dimensional")
                    && axis_name.is_some_and(|axis| card_declared_dimensionless_axis(card, axis));
                if !allow_dimensionless {
                    return Err(named(
                        "system-unit-missing",
                        val_field,
                        format!("state coordinate {raw:?} is missing a unit"),
                    ));
                }
                let _ = validate_dimensionless_state_literal(trimmed, val_field)?;
                return Ok(J::Str(trimmed.to_owned()));
            }
            let qty = parse_qty(trimmed)
                .map_err(|err| named("system-unit-invalid", val_field, err.to_string()))?;
            if !qty.value.is_finite() || qty.value.is_subnormal() {
                return Err(named(
                    "system-unit-invalid",
                    val_field,
                    "state coordinate value must be finite and normal",
                ));
            }
            check_material_state_semantic_dims(kind_str, qty.dims, val_field)?;
            Ok(J::Str(trimmed.to_owned()))
        }
        J::Object(_) => {
            let qty = parse_structured_quantity(value, "state coordinate", val_field)?;
            if !qty.value.is_finite() || qty.value.is_subnormal() {
                return Err(named(
                    "system-unit-invalid",
                    val_field,
                    "state coordinate value must be finite and normal",
                ));
            }
            check_material_state_semantic_dims(kind_str, qty.dims, val_field)?;
            let unit = value.str_field("unit").unwrap_or("");
            let raw = value
                .get("value")
                .and_then(J::number_raw)
                .map_or_else(|| format!("{:?}", qty.value), str::to_owned);
            Ok(J::Str(format!("{raw} {unit}")))
        }
        _ => Err(named(
            "system-unit-invalid",
            val_field,
            "state coordinate value must be a unit-bearing string or {\"value\", \"unit\"} object",
        )),
    }
}

fn lower_material_state(state_val: &J, card: &MaterialCard, what: &str) -> Result<J, Refusal> {
    let entries = state_val
        .as_array()
        .ok_or_else(|| named("system-schema-field", what, "state must be an array"))?;
    let mut lowered = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let entry_path = format!("{what}[{index}]");
        let Some(members) = entry.as_object() else {
            return Err(named(
                "system-schema-field",
                &entry_path,
                "expected an object",
            ));
        };
        let axis_name = entry.str_field("name");
        let kind_str = entry.str_field("kind");
        let mut rebuilt = Vec::with_capacity(members.len());
        for (k, v) in members {
            if k == "value" {
                let lowered_val = lower_material_state_value(
                    v,
                    axis_name,
                    kind_str,
                    card,
                    &format!("{entry_path}.value"),
                )?;
                rebuilt.push((k.clone(), lowered_val));
            } else {
                rebuilt.push((k.clone(), v.clone()));
            }
        }
        lowered.push(J::Object(rebuilt));
    }
    Ok(J::Array(lowered))
}

// ---------------------------------------------------------------------------
// Elements: explicit ID validation, duplicate refusal, and SI field lowering
// ---------------------------------------------------------------------------

fn validate_element_id(id: &str, field: &str) -> Result<(), Refusal> {
    if id.is_empty()
        || id.trim() != id
        || id.len() > MAX_ELEMENT_ID_BYTES
        || id.contains('.')
        || id.chars().any(char::is_control)
    {
        return Err(named(
            "system-element-id",
            field,
            format!(
                "invalid element id {id:?}: must be a nonempty trimmed string (<= {MAX_ELEMENT_ID_BYTES} bytes) \
                 without '.' or control characters"
            ),
        ));
    }
    Ok(())
}

fn lower_elements(elements_val: &J) -> Result<(J, Vec<String>), Refusal> {
    match elements_val {
        J::Array(items) => lower_elements_array(items),
        J::Object(entries) => lower_elements_object(entries),
        _ => Err(named(
            "system-schema-field",
            "scene.elements",
            "elements must be an array of {id, kind, ...} objects or an id -> element object",
        )),
    }
}

fn lower_elements_array(items: &[J]) -> Result<(J, Vec<String>), Refusal> {
    if items.is_empty() || items.len() > MAX_ELEMENTS {
        return Err(named(
            "system-schema-field",
            "scene.elements",
            format!("from 1 to {MAX_ELEMENTS} elements are required"),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut ids = Vec::with_capacity(items.len());
    let mut lowered = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let entry_path = format!("elements[{index}]");
        let Some(members) = item.as_object() else {
            return Err(named(
                "system-schema-field",
                &entry_path,
                "expected an element object",
            ));
        };
        let id_field = format!("{entry_path}.id");
        let id = item
            .str_field("id")
            .ok_or_else(|| named("system-element-id", &id_field, "missing string `id`"))?;
        validate_element_id(id, &id_field)?;
        if !seen.insert(id.to_owned()) {
            return Err(named(
                "system-duplicate-element-id",
                &id_field,
                format!("duplicate element id {id:?}"),
            ));
        }
        let body = J::Object(members.iter().filter(|(k, _)| k != "id").cloned().collect());
        let lowered_def = lower_element_definition(&body, &format!("elements.{id}"))?;
        ids.push(id.to_owned());
        lowered.push((id.to_owned(), lowered_def));
    }
    Ok((J::Object(lowered), ids))
}

fn lower_elements_object(entries: &[(String, J)]) -> Result<(J, Vec<String>), Refusal> {
    if entries.is_empty() || entries.len() > MAX_ELEMENTS {
        return Err(named(
            "system-schema-field",
            "scene.elements",
            format!("from 1 to {MAX_ELEMENTS} elements are required"),
        ));
    }
    let mut seen = BTreeSet::new();
    let mut ids = Vec::with_capacity(entries.len());
    let mut lowered = Vec::with_capacity(entries.len());
    for (id, item) in entries {
        let entry_path = format!("elements.{id}");
        validate_element_id(id, &entry_path)?;
        if !seen.insert(id.clone()) {
            return Err(named(
                "system-duplicate-element-id",
                &entry_path,
                format!("duplicate element id {id:?}"),
            ));
        }
        let Some(members) = item.as_object() else {
            return Err(named(
                "system-schema-field",
                &entry_path,
                "expected an element object",
            ));
        };
        if let Some(explicit_id) = item.get("id") {
            let Some(text) = explicit_id.as_str() else {
                return Err(named(
                    "system-element-id",
                    format!("{entry_path}.id"),
                    "element `id` must be a string",
                ));
            };
            if text != id {
                return Err(named(
                    "system-element-id",
                    format!("{entry_path}.id"),
                    format!("element `id` {text:?} disagrees with map key {id:?}"),
                ));
            }
        }
        let body = J::Object(members.iter().filter(|(k, _)| k != "id").cloned().collect());
        let lowered_def = lower_element_definition(&body, &entry_path)?;
        ids.push(id.clone());
        lowered.push((id.clone(), lowered_def));
    }
    Ok((J::Object(lowered), ids))
}

#[derive(Clone, Copy)]
enum FieldShape {
    Scalar,
    Waveform,
    Pair,
    Triple,
    Array,
    Curve { y_dims: Dims, y_label: &'static str },
}

#[derive(Clone, Copy)]
struct FieldSpec {
    kind: &'static str,
    v1_key: &'static str,
    v0_key: &'static str,
    shape: FieldShape,
    dims: Dims,
    label: &'static str,
}

const fn scalar_field(
    kind: &'static str,
    v1_key: &'static str,
    v0_key: &'static str,
    dims: Dims,
    label: &'static str,
) -> FieldSpec {
    FieldSpec {
        kind,
        v1_key,
        v0_key,
        shape: FieldShape::Scalar,
        dims,
        label,
    }
}

const fn wave_field(
    kind: &'static str,
    v1_key: &'static str,
    v0_key: &'static str,
    dims: Dims,
    label: &'static str,
) -> FieldSpec {
    FieldSpec {
        kind,
        v1_key,
        v0_key,
        shape: FieldShape::Waveform,
        dims,
        label,
    }
}

const fn pair_field(
    kind: &'static str,
    v1_key: &'static str,
    v0_key: &'static str,
    dims: Dims,
    label: &'static str,
) -> FieldSpec {
    FieldSpec {
        kind,
        v1_key,
        v0_key,
        shape: FieldShape::Pair,
        dims,
        label,
    }
}

const fn array_field(
    kind: &'static str,
    v1_key: &'static str,
    v0_key: &'static str,
    dims: Dims,
    label: &'static str,
) -> FieldSpec {
    FieldSpec {
        kind,
        v1_key,
        v0_key,
        shape: FieldShape::Array,
        dims,
        label,
    }
}

const fn curve_field(
    kind: &'static str,
    key: &'static str,
    x_dims: Dims,
    x_label: &'static str,
    y_dims: Dims,
    y_label: &'static str,
) -> FieldSpec {
    FieldSpec {
        kind,
        v1_key: key,
        v0_key: key,
        shape: FieldShape::Curve { y_dims, y_label },
        dims: x_dims,
        label: x_label,
    }
}

const ELEMENT_FIELD_TABLE: &[FieldSpec] = &[
    scalar_field("mass", "mass", "mass_kg", D_MASS, "mass"),
    scalar_field("mass", "position", "position_m", D_LENGTH, "position"),
    scalar_field("mass", "velocity", "velocity_m_s", D_VELOCITY, "velocity"),
    scalar_field(
        "spring",
        "stiffness",
        "stiffness_n_m",
        D_STIFFNESS,
        "stiffness",
    ),
    scalar_field(
        "spring",
        "cubic",
        "cubic_n_m3",
        D_CUBIC_STIFF,
        "cubic stiffness",
    ),
    scalar_field("spring", "extension", "extension_m", D_LENGTH, "extension"),
    scalar_field("damper", "damping", "damping_n_s_m", D_DAMPING, "damping"),
    scalar_field("contact_interface", "gap", "gap_m", D_LENGTH, "gap"),
    scalar_field(
        "contact_interface",
        "closure",
        "closure_m",
        D_LENGTH,
        "closure",
    ),
    scalar_field(
        "contact_interface",
        "internal_loss",
        "internal_loss_s_per_m",
        Dims([-1, 0, 1, 0, 0, 0]),
        "inverse speed",
    ),
    scalar_field(
        "contact_interface.solve",
        "maximum_force",
        "maximum_force_n",
        D_FORCE,
        "force limit",
    ),
    scalar_field(
        "contact_interface.solve",
        "maximum_penetration",
        "maximum_penetration_m",
        D_LENGTH,
        "penetration limit",
    ),
    scalar_field(
        "contact_interface.solve",
        "force_absolute_tolerance",
        "force_absolute_tolerance_n",
        D_FORCE,
        "force tolerance",
    ),
    wave_field("force", "force", "force_n", D_FORCE, "force"),
    wave_field(
        "velocity_source",
        "velocity",
        "velocity_m_s",
        D_VELOCITY,
        "velocity",
    ),
    scalar_field("inertia", "inertia", "inertia_kg_m2", D_INERTIA, "inertia"),
    scalar_field("inertia", "angle", "angle_rad", D_NONE, "angle"),
    scalar_field(
        "inertia",
        "angular_velocity",
        "angular_velocity_rad_s",
        D_FREQ,
        "angular velocity",
    ),
    scalar_field(
        "torsion_spring",
        "stiffness",
        "stiffness_n_m_rad",
        D_TORQUE,
        "torsional stiffness",
    ),
    scalar_field(
        "torsion_spring",
        "cubic",
        "cubic_n_m_rad3",
        D_TORQUE,
        "cubic torsional stiffness",
    ),
    scalar_field(
        "torsion_spring",
        "twist",
        "twist_rad",
        D_NONE,
        "twist angle",
    ),
    scalar_field(
        "rotary_damper",
        "damping",
        "damping_n_m_s_rad",
        D_ROT_DAMP,
        "rotary damping",
    ),
    wave_field("torque", "torque", "torque_n_m", D_TORQUE, "torque"),
    scalar_field(
        "inductor",
        "inductance",
        "inductance_h",
        D_INDUCTANCE,
        "inductance",
    ),
    scalar_field("inductor", "charge", "charge_c", D_CHARGE, "charge"),
    scalar_field("inductor", "current", "current_a", D_CURRENT, "current"),
    scalar_field(
        "capacitor",
        "capacitance",
        "capacitance_f",
        D_CAPACITANCE,
        "capacitance",
    ),
    scalar_field("capacitor", "charge", "charge_c", D_CHARGE, "charge"),
    scalar_field(
        "node_capacitor",
        "capacitance",
        "capacitance_f",
        D_CAPACITANCE,
        "capacitance",
    ),
    scalar_field("node_capacitor", "charge", "charge_c", D_CHARGE, "charge"),
    scalar_field(
        "nonlinear_capacitor",
        "charge",
        "charge_c",
        D_CHARGE,
        "charge",
    ),
    curve_field(
        "nonlinear_capacitor",
        "charge_voltage_curve",
        D_CHARGE,
        "charge",
        D_VOLTAGE,
        "voltage",
    ),
    scalar_field(
        "nonlinear_inductor",
        "flux",
        "flux_wb",
        D_FLUX,
        "magnetic flux",
    ),
    curve_field(
        "nonlinear_inductor",
        "flux_current_curve",
        D_FLUX,
        "magnetic flux",
        D_CURRENT,
        "current",
    ),
    scalar_field(
        "gap_capacitor",
        "epsilon_area",
        "epsilon_area_f_m",
        D_CAP_LENGTH,
        "capacitance-length scale",
    ),
    pair_field(
        "gap_capacitor",
        "gap_limits",
        "gap_limits_m",
        D_LENGTH,
        "gap limit",
    ),
    scalar_field("gap_capacitor", "gap", "gap_m", D_LENGTH, "gap"),
    scalar_field("gap_capacitor", "charge", "charge_c", D_CHARGE, "charge"),
    scalar_field(
        "dielectric_layer",
        "epsilon_area",
        "epsilon_area_f_m",
        D_CAP_LENGTH,
        "reference capacitance-length scale",
    ),
    pair_field(
        "dielectric_layer",
        "gap_limits",
        "gap_limits_m",
        D_LENGTH,
        "gap limit",
    ),
    scalar_field("dielectric_layer", "gap", "gap_m", D_LENGTH, "gap"),
    scalar_field("dielectric_layer", "charge", "charge_c", D_CHARGE, "charge"),
    scalar_field(
        "dielectric_layer",
        "reference_gap",
        "reference_gap_m",
        D_LENGTH,
        "uncharged free thickness",
    ),
    scalar_field(
        "dielectric_layer",
        "stiffness",
        "stiffness_n_m",
        D_STIFFNESS,
        "axial stiffness at the reference gap",
    ),
    scalar_field(
        "gap_inductor",
        "mu_turns_area",
        "mu_turns_area_h_m",
        D_IND_LENGTH,
        "inductance-length scale",
    ),
    pair_field(
        "gap_inductor",
        "gap_limits",
        "gap_limits_m",
        D_LENGTH,
        "gap limit",
    ),
    scalar_field("gap_inductor", "gap", "gap_m", D_LENGTH, "gap"),
    scalar_field(
        "gap_inductor",
        "flux_linkage",
        "flux_linkage_wb",
        D_FLUX,
        "flux linkage",
    ),
    scalar_field(
        "resistor",
        "resistance",
        "resistance_ohm",
        D_RESISTANCE,
        "electrical resistance",
    ),
    scalar_field("resistor", "length", "length_m", D_LENGTH, "length"),
    scalar_field("resistor", "area", "area_m2", D_AREA, "area"),
    scalar_field(
        "resistor_branch",
        "resistance",
        "resistance_ohm",
        D_RESISTANCE,
        "electrical resistance",
    ),
    scalar_field("resistor_branch", "length", "length_m", D_LENGTH, "length"),
    scalar_field("resistor_branch", "area", "area_m2", D_AREA, "area"),
    wave_field("voltage", "voltage", "voltage_v", D_VOLTAGE, "voltage"),
    wave_field(
        "current_source",
        "current",
        "current_a",
        D_CURRENT,
        "current",
    ),
    scalar_field(
        "accumulator",
        "capacitance",
        "capacitance_m3_pa",
        D_HYD_CAP,
        "hydraulic capacitance",
    ),
    scalar_field("accumulator", "volume", "volume_m3", D_VOLUME, "volume"),
    scalar_field(
        "hydraulic_resistor",
        "resistance",
        "resistance_pa_s_m3",
        D_HYD_RES,
        "hydraulic resistance",
    ),
    scalar_field(
        "hydraulic_resistor",
        "radius",
        "radius_m",
        D_LENGTH,
        "radius",
    ),
    scalar_field(
        "hydraulic_resistor",
        "length",
        "length_m",
        D_LENGTH,
        "length",
    ),
    wave_field(
        "flow_source",
        "flow",
        "flow_m3_s",
        D_VOL_FLOW,
        "volumetric flow",
    ),
    wave_field(
        "pressure",
        "pressure",
        "pressure_pa",
        D_PRESSURE,
        "pressure",
    ),
    scalar_field(
        "carreau_pipe",
        "viscosity_zero",
        "viscosity_zero_pa_s",
        D_VISCOSITY,
        "dynamic viscosity",
    ),
    scalar_field(
        "carreau_pipe",
        "viscosity_infinite",
        "viscosity_infinite_pa_s",
        D_VISCOSITY,
        "dynamic viscosity",
    ),
    scalar_field(
        "carreau_pipe",
        "time_constant",
        "time_constant_s",
        D_TIME,
        "time constant",
    ),
    pair_field(
        "carreau_pipe",
        "rate_support",
        "rate_support_per_s",
        D_FREQ,
        "shear rate",
    ),
    scalar_field("carreau_pipe", "radius", "radius_m", D_LENGTH, "radius"),
    scalar_field("carreau_pipe", "length", "length_m", D_LENGTH, "length"),
    scalar_field(
        "carreau_pipe",
        "maximum_wall_rate",
        "maximum_wall_rate_per_s",
        D_FREQ,
        "wall shear rate",
    ),
    scalar_field("enthalpy_body", "mass", "mass_kg", D_MASS, "mass"),
    scalar_field(
        "enthalpy_body",
        "specific_enthalpy",
        "specific_enthalpy_j_kg",
        D_SPEC_ENTH,
        "specific enthalpy",
    ),
    scalar_field(
        "heat_capacity",
        "capacity",
        "capacity_j_k",
        D_HEAT_CAP,
        "heat capacity",
    ),
    scalar_field(
        "heat_capacity",
        "temperature",
        "temperature_k",
        D_TEMP,
        "temperature",
    ),
    array_field(
        "heat_node",
        "conductances",
        "conductances_w_k",
        D_CONDUCTANCE,
        "thermal conductance",
    ),
    scalar_field(
        "heat_node",
        "temperature",
        "temperature_k",
        D_TEMP,
        "temperature",
    ),
    scalar_field(
        "conduction_body",
        "temperature",
        "temperature_k",
        D_TEMP,
        "temperature",
    ),
    scalar_field(
        "conduction_body",
        "reference_temperature",
        "reference_temperature_k",
        D_TEMP,
        "reference temperature",
    ),
    scalar_field(
        "conduction_body",
        "volumetric_heat_capacity",
        "volumetric_heat_capacity_j_m3_k",
        D_VOL_HEAT_C,
        "volumetric heat capacity",
    ),
    scalar_field(
        "conduction_body",
        "conductivity",
        "conductivity_w_m_k",
        D_THERM_COND,
        "thermal conductivity",
    ),
    FieldSpec {
        kind: "conduction_body",
        v1_key: "box",
        v0_key: "box_m",
        shape: FieldShape::Triple,
        dims: D_LENGTH,
        label: "length",
    },
    scalar_field(
        "conductance",
        "conductance",
        "conductance_w_k",
        D_CONDUCTANCE,
        "thermal conductance",
    ),
    scalar_field("gray_radiation", "area", "area_m2", D_AREA, "area"),
    curve_field(
        "layer_conductor",
        "conductivity_a",
        D_TEMP,
        "temperature",
        D_THERM_COND,
        "thermal conductivity",
    ),
    curve_field(
        "layer_conductor",
        "conductivity_b",
        D_TEMP,
        "temperature",
        D_THERM_COND,
        "thermal conductivity",
    ),
    scalar_field(
        "layer_conductor",
        "contact_resistance",
        "contact_resistance_m2_k_w",
        D_CONTACT_R,
        "contact thermal resistance",
    ),
    wave_field("heater", "power", "power_w", D_POWER, "thermal power"),
    scalar_field(
        "gas_volume",
        "gas_constant",
        "gas_constant_j_kg_k",
        D_SPEC_HEAT,
        "specific gas constant",
    ),
    scalar_field("gas_volume", "volume", "volume_m3", D_VOLUME, "volume"),
    scalar_field(
        "gas_volume",
        "pressure",
        "pressure_pa",
        D_PRESSURE,
        "pressure",
    ),
    scalar_field(
        "gas_volume",
        "temperature",
        "temperature_k",
        D_TEMP,
        "temperature",
    ),
    scalar_field(
        "restriction",
        "conductance",
        "conductance_kg_s_pa",
        D_GAS_COND,
        "gas flow conductance",
    ),
    scalar_field(
        "modulated_restriction",
        "conductance",
        "conductance_kg_s_pa",
        D_GAS_COND,
        "gas flow conductance",
    ),
    scalar_field("engine_cylinder", "bore", "bore_m", D_LENGTH, "bore"),
    scalar_field("engine_cylinder", "stroke", "stroke_m", D_LENGTH, "stroke"),
    scalar_field(
        "engine_cylinder",
        "connecting_rod",
        "connecting_rod_m",
        D_LENGTH,
        "connecting rod length",
    ),
    scalar_field(
        "engine_cylinder",
        "fuel_energy_per_cycle",
        "fuel_energy_per_cycle_j",
        D_ENERGY,
        "fuel energy per cycle",
    ),
    scalar_field(
        "engine_cylinder",
        "burn_start",
        "burn_start_rad",
        D_NONE,
        "angle from top dead centre",
    ),
    scalar_field(
        "engine_cylinder",
        "burn_duration",
        "burn_duration_rad",
        D_NONE,
        "angle",
    ),
    scalar_field(
        "engine_cylinder",
        "intake_pressure",
        "intake_pressure_pa",
        D_PRESSURE,
        "pressure",
    ),
    scalar_field(
        "engine_cylinder",
        "intake_temperature",
        "intake_temperature_k",
        D_TEMP,
        "temperature",
    ),
    scalar_field(
        "engine_cylinder",
        "wall_conductance",
        "wall_conductance_w_k",
        D_CONDUCTANCE,
        "thermal conductance",
    ),
    scalar_field(
        "engine_cylinder",
        "exhaust_conductance",
        "exhaust_conductance_w_k",
        D_CONDUCTANCE,
        "thermal conductance",
    ),
    scalar_field(
        "engine_cylinder",
        "start_crank_angle",
        "start_crank_angle_rad",
        D_NONE,
        "angle",
    ),
    scalar_field("gas_cavity", "volume", "volume_m3", D_VOLUME, "volume"),
    scalar_field(
        "gas_cavity",
        "temperature_min",
        "temperature_min_k",
        D_TEMP,
        "minimum temperature",
    ),
    scalar_field(
        "gas_cavity",
        "temperature_max",
        "temperature_max_k",
        D_TEMP,
        "maximum temperature",
    ),
    scalar_field(
        "gas_cavity",
        "energy_tolerance",
        "energy_tolerance_j_kg",
        D_SPEC_ENTH,
        "specific energy tolerance",
    ),
    scalar_field(
        "gas_cavity",
        "stream_mass_tolerance",
        "stream_mass_tolerance_kg",
        D_MASS,
        "stream mass tolerance",
    ),
    scalar_field(
        "sampled_controller",
        "sample_period",
        "sample_period_s",
        D_TIME,
        "sample period",
    ),
    scalar_field(
        "speed_controller",
        "sample_period",
        "sample_period_s",
        D_TIME,
        "sample period",
    ),
    scalar_field(
        "speed_controller",
        "proportional_gain",
        "proportional_gain_nm_s_per_rad",
        D_ROT_DAMP,
        "proportional speed gain",
    ),
    scalar_field(
        "speed_controller",
        "integral_gain",
        "integral_gain_nm_per_rad",
        D_TORQUE,
        "integral speed gain",
    ),
    scalar_field(
        "speed_controller",
        "anti_windup_time",
        "anti_windup_time_s",
        D_TIME,
        "anti-windup time",
    ),
    scalar_field(
        "speed_controller",
        "positive_torque_limit",
        "positive_torque_limit_nm",
        D_TORQUE,
        "positive torque limit",
    ),
    scalar_field(
        "speed_controller",
        "negative_torque_limit",
        "negative_torque_limit_nm",
        D_TORQUE,
        "negative torque limit",
    ),
    scalar_field(
        "speed_controller",
        "motoring_power",
        "motoring_power_w",
        D_POWER,
        "motoring power",
    ),
    scalar_field(
        "speed_controller",
        "regeneration_power",
        "regeneration_power_w",
        D_POWER,
        "regeneration power",
    ),
    scalar_field(
        "speed_controller",
        "integral_torque",
        "integral_torque_nm",
        D_TORQUE,
        "integral torque",
    ),
    scalar_field(
        "synchronous_drive",
        "lead_resistance",
        "lead_resistance_ohm",
        D_RESISTANCE,
        "lead resistance",
    ),
    scalar_field(
        "synchronous_drive.battery",
        "capacity",
        "capacity_c",
        D_CHARGE,
        "battery capacity",
    ),
    scalar_field(
        "synchronous_drive.battery",
        "series_resistance",
        "series_resistance_ohm",
        D_RESISTANCE,
        "series resistance",
    ),
    scalar_field(
        "synchronous_drive.battery",
        "polarization_resistance",
        "polarization_resistance_ohm",
        D_RESISTANCE,
        "polarization resistance",
    ),
    scalar_field(
        "synchronous_drive.battery",
        "polarization_capacitance",
        "polarization_capacitance_f",
        D_CAPACITANCE,
        "polarization capacitance",
    ),
    scalar_field(
        "synchronous_drive.battery",
        "bus_capacitance",
        "bus_capacitance_f",
        D_CAPACITANCE,
        "bus capacitance",
    ),
    scalar_field(
        "synchronous_drive.inverter",
        "dc_capacitance",
        "dc_capacitance_f",
        D_CAPACITANCE,
        "bus capacitance",
    ),
    array_field(
        "synchronous_drive.inverter",
        "high_on_resistance",
        "high_on_resistance_ohm",
        D_RESISTANCE,
        "switch resistance",
    ),
    array_field(
        "synchronous_drive.inverter",
        "low_on_resistance",
        "low_on_resistance_ohm",
        D_RESISTANCE,
        "switch resistance",
    ),
    scalar_field(
        "synchronous_drive.motor",
        "d_inductance",
        "d_inductance_h",
        D_INDUCTANCE,
        "inductance",
    ),
    scalar_field(
        "synchronous_drive.motor",
        "q_inductance",
        "q_inductance_h",
        D_INDUCTANCE,
        "inductance",
    ),
    scalar_field(
        "synchronous_drive.motor",
        "winding_resistance",
        "winding_resistance_ohm",
        D_RESISTANCE,
        "winding resistance",
    ),
    scalar_field(
        "synchronous_drive.motor",
        "pm_flux_linkage",
        "pm_flux_linkage_wb",
        D_FLUX,
        "magnet flux linkage",
    ),
    scalar_field(
        "synchronous_drive.motor",
        "rotor_inertia",
        "rotor_inertia_kg_m2",
        D_INERTIA,
        "rotor inertia",
    ),
    scalar_field(
        "synchronous_drive.motor",
        "stator_inertia",
        "stator_inertia_kg_m2",
        D_INERTIA,
        "stator inertia",
    ),
    scalar_field(
        "synchronous_drive.motor",
        "bearing_drag",
        "bearing_drag_nm_s_per_rad",
        D_ROT_DAMP,
        "bearing drag",
    ),
    pair_field(
        "synchronous_drive.current",
        "proportional_gain",
        "proportional_gain_ohm",
        D_RESISTANCE,
        "proportional current gain",
    ),
    pair_field(
        "synchronous_drive.current",
        "integral_gain",
        "integral_gain_ohm_per_s",
        D_RESISTANCE_RATE,
        "integral current gain",
    ),
    pair_field(
        "synchronous_drive.current",
        "anti_windup_time",
        "anti_windup_time_s",
        D_TIME,
        "anti-windup time",
    ),
    scalar_field(
        "synchronous_drive.current",
        "current_limit",
        "current_limit_a",
        D_CURRENT,
        "current limit",
    ),
    scalar_field(
        "synchronous_drive.current",
        "d_current",
        "d_current_a",
        D_CURRENT,
        "d-axis current",
    ),
    scalar_field(
        "synchronous_drive.start",
        "polarization_voltage",
        "polarization_v",
        D_VOLTAGE,
        "polarization voltage",
    ),
    scalar_field(
        "synchronous_drive.start",
        "battery_bus_voltage",
        "battery_bus_v",
        D_VOLTAGE,
        "battery voltage",
    ),
    scalar_field(
        "synchronous_drive.start",
        "inverter_bus_voltage",
        "inverter_bus_v",
        D_VOLTAGE,
        "inverter bus voltage",
    ),
    pair_field(
        "synchronous_drive.start",
        "current_dq",
        "current_dq_a",
        D_CURRENT,
        "winding current",
    ),
    scalar_field(
        "synchronous_drive.start",
        "angle",
        "angle_rad",
        D_NONE,
        "angle",
    ),
    pair_field(
        "synchronous_drive.start",
        "shaft_speed",
        "shaft_rad_s",
        D_FREQ,
        "shaft speed",
    ),
    scalar_field(
        "synchronous_drive.energy_tolerance",
        "absolute",
        "absolute_j",
        D_ENERGY,
        "energy",
    ),
    scalar_field("gear_pair", "module", "module_m", D_LENGTH, "gear module"),
    scalar_field(
        "gear_pair",
        "pressure_angle",
        "pressure_angle_rad",
        D_NONE,
        "pressure angle",
    ),
    scalar_field(
        "gear_pair",
        "face_width",
        "face_width_m",
        D_LENGTH,
        "face width",
    ),
    scalar_field(
        "gear_pair",
        "center_distance",
        "center_distance_m",
        D_LENGTH,
        "centre distance",
    ),
    scalar_field(
        "gear_pair",
        "mesh_stiffness",
        "mesh_stiffness_n_m_rad",
        D_TORQUE,
        "torsional stiffness",
    ),
    scalar_field(
        "gear_pair",
        "mesh_damping",
        "mesh_damping_n_m_s_rad",
        D_ROT_DAMP,
        "torsional damping",
    ),
    curve_field(
        "synchronous_drive.battery",
        "soc_voltage",
        D_NONE,
        "state of charge",
        D_VOLTAGE,
        "open-circuit voltage",
    ),
    scalar_field("slider", "normal", "normal_n", D_FORCE, "normal force"),
    scalar_field("slider", "slip", "slip_m_s", D_VELOCITY, "slip velocity"),
];

const BARE_SI_SUFFIXES: &[&str] = &[
    "_m",
    "_m2",
    "_m3",
    "_kg",
    "_s",
    "_s2",
    "_k",
    "_a",
    "_v",
    "_c",
    "_f",
    "_h",
    "_j",
    "_n",
    "_w",
    "_pa",
    "_hz",
    "_wb",
    "_rad",
    "_rad3",
    "_nm",
    "_ohm",
    "_mol",
    "_m_s",
    "_m_s2",
    "_s_m",
    "_per_m",
    "_per_s",
    "_per_rad",
    "_per_k",
    "_n_m",
    "_n_m3",
    "_n_s",
    "_n_s_m",
    "_n_m_rad",
    "_n_m_rad3",
    "_n_m_s_rad",
    "_nm_s_per_rad",
    "_nm_per_rad",
    "_kg_m2",
    "_kg_s_pa",
    "_j_k",
    "_j_kg",
    "_j_kg_k",
    "_j_m3_k",
    "_j_mol",
    "_w_k",
    "_w_m_k",
    "_m2_k_w",
    "_m3_pa",
    "_m3_s",
    "_pa_s",
    "_pa_s_m3",
    "_pa_s2_m3",
    "_rad_s",
    "_f_m",
    "_h_m",
];

fn is_bare_si_key(key: &str) -> bool {
    if matches!(key, "emissivity_a" | "conductivity_a") {
        return false;
    }
    BARE_SI_SUFFIXES
        .iter()
        .any(|suffix| key.len() > suffix.len() && key.ends_with(suffix))
}

fn refuse_bare_si_keys(key: &str, value: &J, field: &str) -> Result<(), Refusal> {
    if is_bare_si_key(key) {
        let code = if is_bare_si_value(value) {
            "system-unit-missing"
        } else {
            "system-v0-field-in-v1"
        };
        return Err(named(
            code,
            field,
            format!(
                "bare SI-suffixed v0 field {key:?} is not admitted in frankensim.system.v1; \
                 use an explicit unit-bearing v1 field"
            ),
        ));
    }
    refuse_bare_si_in_value(value, field)
}

fn refuse_bare_si_in_value(value: &J, path: &str) -> Result<(), Refusal> {
    match value {
        J::Object(members) => {
            for (k, v) in members {
                refuse_bare_si_keys(k, v, &format!("{path}.{k}"))?;
            }
            Ok(())
        }
        J::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                refuse_bare_si_in_value(item, &format!("{path}[{index}]"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn lower_element_definition(definition: &J, what: &str) -> Result<J, Refusal> {
    if definition.as_object().is_none() {
        return Err(named("system-schema-field", what, "expected an object"));
    }
    let kind = definition.str_field("kind").ok_or_else(|| {
        named(
            "system-schema-field",
            format!("{what}.kind"),
            "missing kind",
        )
    })?;
    lower_members(kind, definition, what)
}

/// The fields of `definition` in SI under the rows of `kind`: an element's
/// kind, or `kind.section` for an object inside one.
fn lower_members(kind: &str, definition: &J, what: &str) -> Result<J, Refusal> {
    let Some(members) = definition.as_object() else {
        return Err(named("system-schema-field", what, "expected an object"));
    };
    let mut out = Vec::with_capacity(members.len());
    for (key, value) in members {
        let field = format!("{what}.{key}");
        if kind == "contact_interface" && key == "stiffness" {
            let coefficient = contact_stiffness(definition, value, what)?;
            out.push((key.clone(), json_num(coefficient)));
            continue;
        }
        if let Some(spec) = ELEMENT_FIELD_TABLE
            .iter()
            .find(|s| s.kind == kind && s.v0_key == key && s.v0_key != s.v1_key)
        {
            let (code, detail) = v0_field_error(key, spec.v1_key, value);
            return Err(named(code, &field, detail));
        }
        if let Some(lowered_nested) = lower_nested_element_field(kind, key, value, &field)? {
            out.push((key.clone(), lowered_nested));
            continue;
        }
        if let Some(spec) = ELEMENT_FIELD_TABLE
            .iter()
            .find(|s| s.kind == kind && s.v1_key == key)
        {
            let lowered_val = match spec.shape {
                FieldShape::Scalar => {
                    json_num(parse_quantity(value, spec.dims, spec.label, &field)?)
                }
                FieldShape::Waveform => lower_waveform(value, spec.dims, spec.label, &field)?,
                FieldShape::Pair => parse_quantity_pair(value, spec.dims, spec.label, &field)?,
                FieldShape::Triple => parse_quantity_triple(value, spec.dims, spec.label, &field)?,
                FieldShape::Array => parse_quantity_array(value, spec.dims, spec.label, &field)?,
                FieldShape::Curve { y_dims, y_label } => {
                    parse_quantity_curve(value, spec.dims, spec.label, y_dims, y_label, &field)?
                }
            };
            out.push((spec.v0_key.to_owned(), lowered_val));
        } else {
            refuse_bare_si_keys(key, value, &field)?;
            out.push((key.clone(), value.clone()));
        }
    }
    Ok(J::Object(out))
}

/// For a nonintegral exponent the coefficient's dimensions cannot be
/// represented by fs_qty. A point on the elastic curve uses ordinary SI
/// force and length for every exponent, including Hertz's 3/2.
fn contact_stiffness(definition: &J, value: &J, what: &str) -> Result<f64, Refusal> {
    let field = format!("{what}.stiffness");
    let exponent = require_field(definition, "exponent", what)?
        .as_f64()
        .filter(|p| p.is_finite() && *p >= 1.0)
        .ok_or_else(|| {
            named(
                "system-schema-field",
                format!("{what}.exponent"),
                "expected a number >= 1",
            )
        })?;
    if value.get("force").is_none() && value.get("penetration").is_none() {
        let stiffness = parse_quantity(value, D_STIFFNESS, "linear stiffness", &field)?;
        if exponent != 1.0 {
            return Err(named(
                "system-unit-dimension",
                field,
                "N/m requires exponent 1, supply force and penetration for a power law",
            ));
        }
        return Ok(stiffness);
    }
    check_fields(value, &["force", "penetration"], &field, no_v0_hint)?;
    let force = parse_quantity(
        require_field(value, "force", &field)?,
        D_FORCE,
        "force",
        &format!("{field}.force"),
    )?;
    let depth = parse_positive_quantity(
        require_field(value, "penetration", &field)?,
        D_LENGTH,
        "penetration",
        &format!("{field}.penetration"),
    )?;
    let coefficient = force / depth.powf(exponent);
    if !coefficient.is_finite() || (force != 0.0 && coefficient == 0.0) {
        return Err(named(
            "system-unit-invalid",
            field,
            "contact coefficient outside SI range",
        ));
    }
    Ok(coefficient)
}

fn lower_nested_element_field(
    kind: &str,
    key: &str,
    value: &J,
    field: &str,
) -> Result<Option<J>, Refusal> {
    match (kind, key) {
        ("contact_interface", "solve") => Ok(Some(lower_members(
            "contact_interface.solve",
            value,
            field,
        )?)),
        ("layer_conductor", "geometry") => Ok(Some(lower_layer_geometry(value, field)?)),
        ("layer_conductor", "local_solver") => Ok(Some(lower_layer_local_solver(value, field)?)),
        ("enthalpy_body", "enthalpy_curve") => Ok(Some(lower_enthalpy_curve(value, field)?)),
        ("conduction_body", "solve") => Ok(Some(lower_conduction_solve(value, field)?)),
        ("conduction_body", "newton") => Ok(Some(lower_conduction_newton(value, field)?)),
        ("carreau_pipe", "shift") => Ok(Some(lower_shift(value, field)?)),
        ("engine_cylinder", "closed_cycle") => Ok(Some(lower_closed_cycle(value, field)?)),
        ("synchronous_drive", "speed") => {
            Ok(Some(lower_members("speed_controller", value, field)?))
        }
        (
            "synchronous_drive",
            "battery" | "inverter" | "motor" | "current" | "start" | "energy_tolerance",
        ) => Ok(Some(lower_members(&format!("{kind}.{key}"), value, field)?)),
        ("damper", "dissipation_law") => Ok(Some(lower_dissipation_law(
            value, D_VELOCITY, "velocity", field,
        )?)),
        ("rotary_damper", "dissipation_law") => Ok(Some(lower_dissipation_law(
            value,
            D_FREQ,
            "angular velocity",
            field,
        )?)),
        ("resistor", "dissipation_law") => Ok(Some(lower_dissipation_law(
            value, D_CURRENT, "current", field,
        )?)),
        _ => Ok(None),
    }
}

fn lower_closed_cycle(value: &J, what: &str) -> Result<J, Refusal> {
    const UNITS: [(&str, &str, Dims, &str); 4] = [
        (
            "wall_temperature",
            "wall_temperature_k",
            D_TEMP,
            "temperature",
        ),
        (
            "pt_rh_temperature",
            "pt_rh_temperature_k",
            D_TEMP,
            "temperature",
        ),
        ("leak_area", "leak_area_m2", D_AREA, "area"),
        (
            "friction_pressure",
            "friction_pressure_pa",
            D_PRESSURE,
            "pressure",
        ),
    ];
    check_fields(
        value,
        &[
            "wall_temperature",
            "leak_area",
            "friction_pressure",
            "woschni_scale",
            "crevice_ratio",
            "pt_rh_temperature",
            "emissions",
        ],
        what,
        |key, value| {
            UNITS
                .iter()
                .find(|(_, v0_key, ..)| *v0_key == key)
                .map(|(v1_key, ..)| v0_field_error(key, v1_key, value))
        },
    )?;
    let mut out = Vec::new();
    for key in ["woschni_scale", "crevice_ratio", "emissions"] {
        if let Some(given) = value.get(key) {
            out.push((key.to_owned(), given.clone()));
        }
    }
    for (key, v0_key, dims, label) in UNITS {
        if let Some(given) = value.get(key) {
            let si = parse_quantity(given, dims, label, &format!("{what}.{key}"))?;
            out.push((v0_key.to_owned(), json_num(si)));
        }
    }
    Ok(J::Object(out))
}

fn lower_layer_local_solver(local: &J, what: &str) -> Result<J, Refusal> {
    check_fields(
        local,
        &[
            "max_iterations",
            "absolute_heat_tolerance",
            "relative_heat_tolerance",
        ],
        what,
        |k, v| match k {
            "absolute_heat_tolerance_w" => Some(v0_field_error(k, "absolute_heat_tolerance", v)),
            _ => None,
        },
    )?;
    let mut out = Vec::new();
    for key in ["max_iterations", "relative_heat_tolerance"] {
        if let Some(val) = local.get(key) {
            out.push((key.to_owned(), val.clone()));
        }
    }
    if let Some(tol) = local.get("absolute_heat_tolerance") {
        let si = parse_quantity(
            tol,
            D_POWER,
            "thermal power",
            &format!("{what}.absolute_heat_tolerance"),
        )?;
        out.push(("absolute_heat_tolerance_w".to_owned(), json_num(si)));
    }
    Ok(J::Object(out))
}

fn lower_enthalpy_curve(value: &J, what: &str) -> Result<J, Refusal> {
    let rows = value.as_array().ok_or_else(|| {
        named(
            "system-schema-field",
            what,
            "expected an array of [specific_enthalpy, temperature, liquid_mass_fraction, density] knots",
        )
    })?;
    let mut lowered = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let Some([h, t, liquid, density]) = row.as_array() else {
            return Err(named(
                "system-schema-field",
                format!("{what}[{index}]"),
                "expected [specific_enthalpy, temperature, liquid_mass_fraction, density]",
            ));
        };
        let h_si = parse_quantity(
            h,
            D_SPEC_ENTH,
            "specific enthalpy",
            &format!("{what}[{index}][0]"),
        )?;
        let t_si =
            parse_positive_quantity(t, D_TEMP, "temperature", &format!("{what}[{index}][1]"))?;
        let frac_si = if let Some(num) = liquid.as_f64().filter(|v| v.is_finite()) {
            num
        } else {
            parse_quantity(
                liquid,
                D_NONE,
                "liquid mass fraction",
                &format!("{what}[{index}][2]"),
            )?
        };
        let rho_si = parse_positive_quantity(
            density,
            D_DENSITY,
            "density",
            &format!("{what}[{index}][3]"),
        )?;
        lowered.push(J::Array(vec![
            json_num(h_si),
            json_num(t_si),
            json_num(frac_si),
            json_num(rho_si),
        ]));
    }
    Ok(J::Array(lowered))
}

fn lower_conduction_solve(solve: &J, what: &str) -> Result<J, Refusal> {
    check_fields(
        solve,
        &["energy_tolerance", "tolerance", "max_iterations", "restart"],
        what,
        |k, v| match k {
            "energy_tolerance_j" => Some(v0_field_error(k, "energy_tolerance", v)),
            _ => None,
        },
    )?;
    let mut out = Vec::new();
    for key in ["tolerance", "max_iterations", "restart"] {
        if let Some(val) = solve.get(key) {
            out.push((key.to_owned(), val.clone()));
        }
    }
    let energy_tol = parse_positive_quantity(
        require_field(solve, "energy_tolerance", what)?,
        D_ENERGY,
        "energy",
        &format!("{what}.energy_tolerance"),
    )?;
    out.push(("energy_tolerance_j".to_owned(), json_num(energy_tol)));
    Ok(J::Object(out))
}

fn lower_conduction_newton(policy: &J, what: &str) -> Result<J, Refusal> {
    check_fields(
        policy,
        &["max_iterations", "residual_rtol", "residual_atol"],
        what,
        |k, v| match k {
            "residual_atol_j" => Some(v0_field_error(k, "residual_atol", v)),
            _ => None,
        },
    )?;
    let mut out = Vec::new();
    for key in ["max_iterations", "residual_rtol"] {
        if let Some(val) = policy.get(key) {
            out.push((key.to_owned(), val.clone()));
        }
    }
    if let Some(atol) = policy.get("residual_atol") {
        let si = parse_quantity(atol, D_ENERGY, "energy", &format!("{what}.residual_atol"))?;
        out.push(("residual_atol_j".to_owned(), json_num(si)));
    }
    Ok(J::Object(out))
}

fn lower_shift(shift: &J, what: &str) -> Result<J, Refusal> {
    match shift.as_object() {
        Some([(key, body)]) if key == "arrhenius" => {
            lower_arrhenius_shift(body, &format!("{what}.arrhenius"))
        }
        Some([(key, body)]) if key == "wlf" => lower_wlf_shift(body, &format!("{what}.wlf")),
        _ => Err(named(
            "system-schema-field",
            what,
            "expected {\"arrhenius\": ...} or {\"wlf\": ...}",
        )),
    }
}

fn lower_arrhenius_shift(body: &J, sub: &str) -> Result<J, Refusal> {
    check_fields(
        body,
        &["activation_energy", "reference", "valid"],
        sub,
        |k, v| match k {
            "activation_energy_j_mol" => Some(v0_field_error(k, "activation_energy", v)),
            "reference_k" => Some(v0_field_error(k, "reference", v)),
            "valid_k" => Some(v0_field_error(k, "valid", v)),
            _ => None,
        },
    )?;
    let ea = parse_quantity(
        require_field(body, "activation_energy", sub)?,
        D_MOLAR_ENERGY,
        "molar activation energy",
        &format!("{sub}.activation_energy"),
    )?;
    let reference = parse_positive_quantity(
        require_field(body, "reference", sub)?,
        D_TEMP,
        "temperature",
        &format!("{sub}.reference"),
    )?;
    let valid = parse_quantity_pair(
        require_field(body, "valid", sub)?,
        D_TEMP,
        "temperature",
        &format!("{sub}.valid"),
    )?;
    Ok(J::Object(vec![(
        "arrhenius".to_owned(),
        J::Object(vec![
            ("activation_energy_j_mol".to_owned(), json_num(ea)),
            ("reference_k".to_owned(), json_num(reference)),
            ("valid_k".to_owned(), valid),
        ]),
    )]))
}

fn lower_wlf_shift(body: &J, sub: &str) -> Result<J, Refusal> {
    check_fields(
        body,
        &["c1", "c2", "reference", "valid"],
        sub,
        |k, v| match k {
            "c2_k" => Some(v0_field_error(k, "c2", v)),
            "reference_k" => Some(v0_field_error(k, "reference", v)),
            "valid_k" => Some(v0_field_error(k, "valid", v)),
            _ => None,
        },
    )?;
    let c1 = require_field(body, "c1", sub)?.clone();
    let c2 = parse_positive_quantity(
        require_field(body, "c2", sub)?,
        D_TEMP,
        "temperature",
        &format!("{sub}.c2"),
    )?;
    let reference = parse_positive_quantity(
        require_field(body, "reference", sub)?,
        D_TEMP,
        "temperature",
        &format!("{sub}.reference"),
    )?;
    let valid = parse_quantity_pair(
        require_field(body, "valid", sub)?,
        D_TEMP,
        "temperature",
        &format!("{sub}.valid"),
    )?;
    Ok(J::Object(vec![(
        "wlf".to_owned(),
        J::Object(vec![
            ("c1".to_owned(), c1),
            ("c2_k".to_owned(), json_num(c2)),
            ("reference_k".to_owned(), json_num(reference)),
            ("valid_k".to_owned(), valid),
        ]),
    )]))
}

fn lower_dissipation_law(
    body: &J,
    flow_dims: Dims,
    flow_label: &str,
    what: &str,
) -> Result<J, Refusal> {
    check_fields(body, &["quadratic_flow_scale", "shift"], what, no_v0_hint)?;
    let mut out = Vec::new();
    if let Some(scale) = body.get("quadratic_flow_scale") {
        let si = parse_positive_quantity(
            scale,
            flow_dims,
            flow_label,
            &format!("{what}.quadratic_flow_scale"),
        )?;
        out.push(("quadratic_flow_scale".to_owned(), json_num(si)));
    }
    if let Some(shift) = body.get("shift") {
        out.push((
            "shift".to_owned(),
            lower_shift(shift, &format!("{what}.shift"))?,
        ));
    }
    Ok(J::Object(out))
}

fn lower_layer_geometry(geometry: &J, what: &str) -> Result<J, Refusal> {
    let kind = geometry.str_field("kind").ok_or_else(|| {
        named(
            "system-schema-field",
            format!("{what}.kind"),
            "missing kind",
        )
    })?;
    match kind {
        "planar" => lower_planar_geometry(geometry, what),
        "cylindrical" => lower_cylindrical_geometry(geometry, what),
        "spherical" => lower_spherical_geometry(geometry, what),
        other => Err(named(
            "system-schema-field",
            format!("{what}.kind"),
            format!("unsupported layer geometry kind {other:?}"),
        )),
    }
}

fn lower_planar_geometry(geometry: &J, what: &str) -> Result<J, Refusal> {
    check_fields(
        geometry,
        &["kind", "distances", "area"],
        what,
        |k, v| match k {
            "distances_m" => Some(v0_field_error(k, "distances", v)),
            "area_m2" => Some(v0_field_error(k, "area", v)),
            _ => None,
        },
    )?;
    let distances = parse_quantity_pair(
        require_field(geometry, "distances", what)?,
        D_LENGTH,
        "length",
        &format!("{what}.distances"),
    )?;
    let area = parse_positive_quantity(
        require_field(geometry, "area", what)?,
        D_AREA,
        "area",
        &format!("{what}.area"),
    )?;
    Ok(J::Object(vec![
        ("kind".to_owned(), J::Str("planar".to_owned())),
        ("distances_m".to_owned(), distances),
        ("area_m2".to_owned(), json_num(area)),
    ]))
}

fn lower_cylindrical_geometry(geometry: &J, what: &str) -> Result<J, Refusal> {
    check_fields(
        geometry,
        &["kind", "radii", "contact_radius", "length"],
        what,
        |k, v| match k {
            "radii_m" => Some(v0_field_error(k, "radii", v)),
            "contact_radius_m" => Some(v0_field_error(k, "contact_radius", v)),
            "length_m" => Some(v0_field_error(k, "length", v)),
            _ => None,
        },
    )?;
    let radii = parse_quantity_pair(
        require_field(geometry, "radii", what)?,
        D_LENGTH,
        "radius",
        &format!("{what}.radii"),
    )?;
    let contact_radius = parse_positive_quantity(
        require_field(geometry, "contact_radius", what)?,
        D_LENGTH,
        "contact radius",
        &format!("{what}.contact_radius"),
    )?;
    let length = parse_positive_quantity(
        require_field(geometry, "length", what)?,
        D_LENGTH,
        "length",
        &format!("{what}.length"),
    )?;
    Ok(J::Object(vec![
        ("kind".to_owned(), J::Str("cylindrical".to_owned())),
        ("radii_m".to_owned(), radii),
        ("contact_radius_m".to_owned(), json_num(contact_radius)),
        ("length_m".to_owned(), json_num(length)),
    ]))
}

fn lower_spherical_geometry(geometry: &J, what: &str) -> Result<J, Refusal> {
    check_fields(
        geometry,
        &["kind", "radii", "contact_radius"],
        what,
        |k, v| match k {
            "radii_m" => Some(v0_field_error(k, "radii", v)),
            "contact_radius_m" => Some(v0_field_error(k, "contact_radius", v)),
            _ => None,
        },
    )?;
    let radii = parse_quantity_pair(
        require_field(geometry, "radii", what)?,
        D_LENGTH,
        "radius",
        &format!("{what}.radii"),
    )?;
    let contact_radius = parse_positive_quantity(
        require_field(geometry, "contact_radius", what)?,
        D_LENGTH,
        "contact radius",
        &format!("{what}.contact_radius"),
    )?;
    Ok(J::Object(vec![
        ("kind".to_owned(), J::Str("spherical".to_owned())),
        ("radii_m".to_owned(), radii),
        ("contact_radius_m".to_owned(), json_num(contact_radius)),
    ]))
}

// ---------------------------------------------------------------------------
// Connections & Adaptive lowering
// ---------------------------------------------------------------------------

const PRESCRIBE_FIELD_TABLE: &[(&str, &str, Dims, &str)] = &[
    ("velocity", "velocity_m_s", D_VELOCITY, "velocity"),
    ("force", "force_n", D_FORCE, "force"),
    (
        "angular_velocity",
        "angular_velocity_rad_s",
        D_FREQ,
        "angular velocity",
    ),
    ("torque", "torque_n_m", D_TORQUE, "torque"),
    ("current", "current_a", D_CURRENT, "current"),
    ("voltage", "voltage_v", D_VOLTAGE, "voltage"),
    ("flow", "flow_m3_s", D_VOL_FLOW, "volumetric flow"),
    ("pressure", "pressure_pa", D_PRESSURE, "pressure"),
    ("temperature", "temperature_k", D_TEMP, "temperature"),
    ("heat_rate", "heat_rate_w", D_POWER, "heat rate"),
    (
        "relative_speed",
        "relative_speed_rad_s",
        D_FREQ,
        "relative angular speed",
    ),
];

fn lower_connections(connections_val: &J) -> Result<J, Refusal> {
    let connections = connections_val.as_array().ok_or_else(|| {
        named(
            "system-schema-field",
            "scene.connections",
            "connections must be an array",
        )
    })?;
    let mut lowered = Vec::with_capacity(connections.len());
    for (index, connection) in connections.iter().enumerate() {
        let what = format!("connections[{index}]");
        if connection.get("route").is_some() {
            lowered.push(lower_route_connection(connection, &what)?);
            continue;
        }
        if connection.get("prescribe").is_none() {
            refuse_bare_si_in_value(connection, &what)?;
            lowered.push(connection.clone());
            continue;
        }
        let Some(members) = connection.as_object() else {
            return Err(named("system-schema-field", &what, "expected an object"));
        };
        let mut rebuilt = Vec::with_capacity(members.len());
        for (key, value) in members {
            let field = format!("{what}.{key}");
            if let Some(&(v1_key, _, _, _)) = PRESCRIBE_FIELD_TABLE
                .iter()
                .find(|&&(_, v0, _, _)| v0 == key)
            {
                let (code, detail) = v0_field_error(key, v1_key, value);
                return Err(named(code, &field, detail));
            }
            if let Some(&(_, v0_key, dims, label)) = PRESCRIBE_FIELD_TABLE
                .iter()
                .find(|&&(v1, _, _, _)| v1 == key)
            {
                let lowered_val = if let Some(items) = value.as_array() {
                    let mut waves = Vec::with_capacity(items.len());
                    for (item_idx, item) in items.iter().enumerate() {
                        waves.push(lower_waveform(
                            item,
                            dims,
                            label,
                            &format!("{field}[{item_idx}]"),
                        )?);
                    }
                    J::Array(waves)
                } else {
                    lower_waveform(value, dims, label, &field)?
                };
                rebuilt.push((v0_key.to_owned(), lowered_val));
            } else {
                refuse_bare_si_keys(key, value, &field)?;
                rebuilt.push((key.clone(), value.clone()));
            }
        }
        lowered.push(J::Object(rebuilt));
    }
    Ok(J::Array(lowered))
}

fn lower_route_connection(connection: &J, what: &str) -> Result<J, Refusal> {
    check_fields(
        connection,
        &["route", "to", "rest", "temperature"],
        what,
        no_v0_hint,
    )?;
    let mut out = Vec::new();
    for key in ["route", "to"] {
        if let Some(val) = connection.get(key) {
            out.push((key.to_owned(), val.clone()));
        }
    }
    if let Some(rest) = connection.get("rest") {
        let inner = format!("{what}.rest");
        check_fields(rest, &["sink", "temperature"], &inner, |k, v| match k {
            "temperature_k" => Some(v0_field_error(k, "temperature", v)),
            _ => None,
        })?;
        let sink = require_field(rest, "sink", &inner)?.clone();
        let temp_k = parse_positive_quantity(
            require_field(rest, "temperature", &inner)?,
            D_TEMP,
            "temperature",
            &format!("{inner}.temperature"),
        )?;
        out.push((
            "rest".to_owned(),
            J::Object(vec![
                ("sink".to_owned(), sink),
                ("temperature_k".to_owned(), json_num(temp_k)),
            ]),
        ));
    }
    if let Some(temp) = connection.get("temperature") {
        let inner = format!("{what}.temperature");
        if temp.as_str() == Some("sink-equivalent") {
            out.push(("temperature".to_owned(), temp.clone()));
        } else {
            check_fields(temp, &["fixed"], &inner, |k, v| match k {
                "fixed_k" => Some(v0_field_error(k, "fixed", v)),
                _ => None,
            })?;
            let fixed_k = parse_positive_quantity(
                require_field(temp, "fixed", &inner)?,
                D_TEMP,
                "temperature",
                &format!("{inner}.fixed"),
            )?;
            out.push((
                "temperature".to_owned(),
                J::Object(vec![("fixed_k".to_owned(), json_num(fixed_k))]),
            ));
        }
    }
    Ok(J::Object(out))
}

fn lower_adaptive(adaptive: &J) -> Result<J, Refusal> {
    check_fields(
        adaptive,
        &["order", "min_step", "max_attempts", "tolerances"],
        "scene.adaptive",
        |k, v| match k {
            "min_step_s" => Some(v0_field_error(k, "min_step", v)),
            _ => None,
        },
    )?;
    let mut out = Vec::new();
    for key in ["order", "max_attempts", "tolerances"] {
        if let Some(val) = adaptive.get(key) {
            out.push((key.to_owned(), val.clone()));
        }
    }
    if let Some(min_step) = adaptive.get("min_step") {
        let si = parse_positive_quantity(min_step, D_TIME, "time", "scene.adaptive.min_step")?;
        out.push(("min_step_s".to_owned(), json_num(si)));
    }
    Ok(J::Object(out))
}

#[cfg(test)]
mod tests {
    use fs_evidence::ValidityDomain;
    use fs_matdb::{
        ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
        PropertyValue, Provenance, UncertaintyModel,
    };
    use fs_qty::QuantitySpec;

    use super::{
        D_NONE, MAX_CATALOG_STORE_BYTES, Refusal, card_declared_dimensionless_axis,
        check_store_file_caps, is_bare_si_key, named_from_prefixed,
        validate_dimensionless_state_literal,
    };

    #[test]
    fn store_file_caps_reject_empty_non_file_and_oversized_stores() {
        assert_eq!(
            check_store_file_caps(true, 1024, 0, MAX_CATALOG_STORE_BYTES, "stores[0]").ok(),
            Some(1024)
        );
        assert!(matches!(
            check_store_file_caps(false, 1024, 0, MAX_CATALOG_STORE_BYTES, "stores[0]"),
            Err(Refusal::Named("system-card-catalog", _))
        ));
        assert!(matches!(
            check_store_file_caps(true, 0, 0, MAX_CATALOG_STORE_BYTES, "stores[0]"),
            Err(Refusal::Named("system-card-catalog", _))
        ));
        assert!(matches!(
            check_store_file_caps(
                true,
                MAX_CATALOG_STORE_BYTES + 1,
                0,
                MAX_CATALOG_STORE_BYTES,
                "stores[0]"
            ),
            Err(Refusal::Named("system-card-catalog", _))
        ));
        assert!(matches!(
            check_store_file_caps(
                true,
                1024,
                MAX_CATALOG_STORE_BYTES - 512,
                MAX_CATALOG_STORE_BYTES,
                "stores[1]"
            ),
            Err(Refusal::Named("system-card-catalog", _))
        ));
    }

    #[test]
    fn named_from_prefixed_avoids_doubled_field_prefix() {
        let exact = named_from_prefixed(
            "system-card-catalog",
            "scene.card_catalog.packs[0]",
            "scene.card_catalog.packs[0]: missing file".to_owned(),
        );
        assert!(matches!(
            &exact,
            Refusal::Named("system-card-catalog", msg)
                if msg == "scene.card_catalog.packs[0]: missing file"
        ));
        let sub = named_from_prefixed(
            "system-material-prepare",
            "materials.wire",
            "materials.wire.phase: invalid phase".to_owned(),
        );
        assert!(matches!(
            &sub,
            Refusal::Named("system-material-prepare", msg)
                if msg == "materials.wire.phase: invalid phase"
        ));
        let unprefixed = named_from_prefixed(
            "system-card-ref",
            "materials.wire.pack",
            "unexpected I/O error".to_owned(),
        );
        assert!(matches!(
            &unprefixed,
            Refusal::Named("system-card-ref", msg)
                if msg == "materials.wire.pack: unexpected I/O error"
        ));
    }

    #[test]
    fn bare_si_key_detector_flags_v0_suffixes_without_false_positives() {
        for si_key in [
            "conductance_kg_s_pa",
            "gas_constant_j_kg_k",
            "flux_wb",
            "gap_m",
            "epsilon_area_f_m",
            "conductances_w_k",
            "sample_rate_hz",
            "offset_m",
            "max_step_s",
            "normal_n",
        ] {
            assert!(is_bare_si_key(si_key), "expected SI key: {si_key}");
        }
        for non_si_key in [
            "emissivity_a",
            "conductivity_a",
            "heat_capacity_ratio",
            "carried",
            "stream_basis",
            "a",
            "b",
            "c",
            "d",
            "kind",
        ] {
            assert!(
                !is_bare_si_key(non_si_key),
                "unexpected SI key: {non_si_key}"
            );
        }
    }

    fn test_claim(name: &str, validity: ValidityDomain) -> PropertyClaim {
        PropertyClaim {
            key: PropertyKey::new(name, D_NONE),
            value: PropertyValue::Scalar {
                value: 1.0,
                dims: D_NONE,
            },
            validity,
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance: Provenance {
                source: "v1 unit test fixture".to_owned(),
                license: "MIT".to_owned(),
                artifact: None,
            },
        }
    }

    fn test_card(claims: ClaimSet) -> MaterialCard {
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "test-alloy".to_owned(),
                phase: "solid".to_owned(),
                process: "annealed".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .expect("assemble test card")
    }

    #[test]
    fn mixed_typed_and_bounds_only_card_rejects_dimensionless_bare_axis() {
        let mut pure_claims = ClaimSet::new();
        pure_claims
            .insert_claim(test_claim(
                "prop_typed",
                ValidityDomain::unconstrained().with_quantity(
                    "flag_axis",
                    QuantitySpec::dimensional(D_NONE),
                    0.0,
                    1.0,
                ),
            ))
            .expect("insert typed");
        pure_claims
            .insert_claim(test_claim(
                "prop_unrelated",
                ValidityDomain::unconstrained(),
            ))
            .expect("insert unrelated");
        let pure_card = test_card(pure_claims.clone());
        assert!(card_declared_dimensionless_axis(&pure_card, "flag_axis"));

        // Plant a legacy bounds-only claim mentioning the same axis without axis_quantities().
        let mut mixed_claims = pure_claims;
        mixed_claims
            .insert_claim(test_claim(
                "prop_legacy_bounds_only",
                ValidityDomain::unconstrained().with("flag_axis", 0.0, 1.0),
            ))
            .expect("insert legacy bounds-only");
        let mixed_card = test_card(mixed_claims);
        assert!(!card_declared_dimensionless_axis(&mixed_card, "flag_axis"));
    }

    #[test]
    fn dimensionless_state_literal_refuses_underflow_and_subnormal_values() {
        assert_eq!(
            validate_dimensionless_state_literal("0", "materials.m.state[0].value").ok(),
            Some(0.0)
        );
        assert_eq!(
            validate_dimensionless_state_literal("1", "materials.m.state[0].value").ok(),
            Some(1.0)
        );
        assert_eq!(
            validate_dimensionless_state_literal("0.0e-400", "materials.m.state[0].value").ok(),
            Some(0.0)
        );
        for bad in ["1e-400", "1e-320", "1e400", "-1e-400", "5e-324"] {
            assert!(
                matches!(
                    validate_dimensionless_state_literal(bad, "materials.m.state[0].value"),
                    Err(Refusal::Named("system-unit-invalid", _))
                ),
                "expected system-unit-invalid for {bad:?}"
            );
        }
    }
}
