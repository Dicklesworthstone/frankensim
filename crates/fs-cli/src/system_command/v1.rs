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
use fs_matdb::NormalizedMaterialCardPack;
use fs_matdb_store::{CatalogPack, MaterialStore, PackKind};
use fs_qty::Dims;
use fs_qty::parse::parse_qty;

use crate::cards::{MAX_CARD_PACK_BYTES, MAX_CARD_PACK_SOURCE_BYTES, MAX_CARD_PACKS};

use super::materials::{self, Materials};
use super::{J, MAX_ELEMENTS, Refusal, quote};

const MAX_MATERIALS: usize = 64;
const MAX_TOTAL_PACK_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CATALOG_STORES: usize = 16;
const MAX_ELEMENT_ID_BYTES: usize = 128;

// SI base dimensions: [m, kg, s, K, A, mol].
const D_NONE: Dims = Dims([0, 0, 0, 0, 0, 0]);
const D_LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const D_AREA: Dims = Dims([2, 0, 0, 0, 0, 0]);
const D_VOLUME: Dims = Dims([3, 0, 0, 0, 0, 0]);
const D_MASS: Dims = Dims([0, 1, 0, 0, 0, 0]);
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
const D_TORQUE: Dims = Dims([2, 1, -2, 0, 0, 0]);
const D_ROT_DAMP: Dims = Dims([2, 1, -1, 0, 0, 0]);
const D_PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const D_VOL_FLOW: Dims = Dims([3, 0, -1, 0, 0, 0]);
const D_HYD_CAP: Dims = Dims([4, -1, 2, 0, 0, 0]);
const D_HYD_RES: Dims = Dims([-4, 1, -1, 0, 0, 0]);
const D_VISCOSITY: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const D_POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const D_SPEC_ENTH: Dims = Dims([2, 0, -2, 0, 0, 0]);
const D_HEAT_CAP: Dims = Dims([2, 1, -2, -1, 0, 0]);
const D_CONDUCTANCE: Dims = Dims([2, 1, -3, -1, 0, 0]);
const D_THERM_COND: Dims = Dims([1, 1, -3, -1, 0, 0]);
const D_VOL_HEAT_C: Dims = Dims([-1, 1, -2, -1, 0, 0]);
const D_CONTACT_R: Dims = Dims([0, -1, 3, 1, 0, 0]);
const D_VOLTAGE: Dims = Dims([2, 1, -3, 0, -1, 0]);
const D_CHARGE: Dims = Dims([0, 0, 1, 0, 1, 0]);
const D_INDUCTANCE: Dims = Dims([2, 1, -2, 0, -2, 0]);
const D_RESISTANCE: Dims = Dims([2, 1, -3, 0, -2, 0]);
const D_CAPACITANCE: Dims = Dims([-2, -1, 4, 0, 2, 0]);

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

fn v0_field_error(v0_key: &str, v1_key: &str, value: &J) -> (&'static str, String) {
    if value.as_f64().is_some() {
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
            .map_err(|err| named("system-card-catalog", &field, err))?;
        *total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        let pack = NormalizedMaterialCardPack::from_bytes(&bytes)
            .map_err(|err| named("system-card-catalog", &field, err.to_string()))?;
        collected.push((pack, bytes));
    }
    Ok(())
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
    for (index, entry) in paths.iter().enumerate() {
        let field = format!("scene.card_catalog.stores[{index}]");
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
        let meta = std::fs::metadata(&full).map_err(|err| {
            named(
                "system-card-catalog",
                &field,
                format!("{}: {err}", full.display()),
            )
        })?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(named(
                "system-card-catalog",
                &field,
                "expected an existing non-empty sealed MaterialStore file",
            ));
        }
        let path_str = full.to_str().ok_or_else(|| {
            named(
                "system-card-catalog",
                &field,
                "store path must be valid UTF-8",
            )
        })?;
        let store = MaterialStore::open(path_str)
            .map_err(|err| named("system-card-catalog", &field, err.to_string()))?;
        store
            .require_sealed()
            .map_err(|err| named("system-card-catalog", &field, err.to_string()))?;
        let rows = store
            .packs(Some(PackKind::MaterialCard))
            .map_err(|err| named("system-card-catalog", &field, err.to_string()))?;
        for row in rows {
            let CatalogPack::MaterialCard(pack) = store
                .load_catalog_pack(&row.pack_id)
                .map_err(|err| named("system-card-catalog", &field, err.to_string()))?
            else {
                continue;
            };
            let bytes = pack.to_bytes();
            *total_bytes = total_bytes.saturating_add(bytes.len() as u64);
            if *total_bytes > MAX_TOTAL_PACK_BYTES {
                return Err(named(
                    "system-card-catalog",
                    &field,
                    format!("total catalog pack bytes exceeded {MAX_TOTAL_PACK_BYTES}"),
                ));
            }
            collected.push((pack, bytes));
        }
    }
    Ok(())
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
        let normalized_decl = lower_material_declaration(declaration, &what)?;
        let prepared = materials::prepare_from_pack(name, &normalized_decl, &pack, &bytes, &what)
            .map_err(|err| named("system-material-prepare", &what, err))?;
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
        .map_err(|err| named("system-card-ref", field, err))?;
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

fn lower_material_declaration(declaration: &J, what: &str) -> Result<J, Refusal> {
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
        lower_material_state(state_val, &format!("{what}.state"))?,
    ));
    out.push(("temperature_min_k".to_owned(), json_num(t_min)));
    out.push(("temperature_max_k".to_owned(), json_num(t_max)));
    out.push((
        "reference_specific_enthalpy_j_kg".to_owned(),
        json_num(ref_h),
    ));
    Ok(J::Object(out))
}

fn lower_material_state(state_val: &J, what: &str) -> Result<J, Refusal> {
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
        let mut rebuilt = Vec::with_capacity(members.len());
        for (k, v) in members {
            if k == "value" && v.as_f64().is_some() {
                return Err(named(
                    "system-unit-missing",
                    format!("{entry_path}.value"),
                    "state coordinate value must be a unit-bearing string or {\"value\", \"unit\"} object",
                ));
            }
            if k == "value" && v.as_object().is_some() {
                let qty = parse_structured_quantity(
                    v,
                    "state coordinate",
                    &format!("{entry_path}.value"),
                )?;
                let unit = v.str_field("unit").unwrap_or("");
                let raw = v
                    .get("value")
                    .and_then(J::number_raw)
                    .map_or_else(|| format!("{:?}", qty.value), str::to_owned);
                rebuilt.push((k.clone(), J::Str(format!("{raw} {unit}"))));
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
    scalar_field("torsion_spring", "angle", "angle_rad", D_NONE, "angle"),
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
    scalar_field("gap_capacitor", "charge", "charge_c", D_CHARGE, "charge"),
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
    FieldSpec {
        kind: "carreau_pipe",
        v1_key: "rate_support",
        v0_key: "rate_support_per_s",
        shape: FieldShape::Pair,
        dims: D_FREQ,
        label: "shear rate",
    },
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
    scalar_field(
        "layer_conductor",
        "contact_resistance",
        "contact_resistance_m2_k_w",
        D_CONTACT_R,
        "contact thermal resistance",
    ),
    wave_field("heater", "power", "power_w", D_POWER, "thermal power"),
    scalar_field("gas_volume", "volume", "volume_m3", D_VOLUME, "volume"),
    scalar_field("slider", "normal", "normal_n", D_FORCE, "normal force"),
    scalar_field("slider", "slip", "slip_m_s", D_VELOCITY, "slip velocity"),
];

fn lower_element_definition(definition: &J, what: &str) -> Result<J, Refusal> {
    let Some(members) = definition.as_object() else {
        return Err(named("system-schema-field", what, "expected an object"));
    };
    let kind = definition.str_field("kind").ok_or_else(|| {
        named(
            "system-schema-field",
            format!("{what}.kind"),
            "missing kind",
        )
    })?;
    let mut out = Vec::with_capacity(members.len());
    for (key, value) in members {
        let field = format!("{what}.{key}");
        if let Some(spec) = ELEMENT_FIELD_TABLE
            .iter()
            .find(|s| s.kind == kind && s.v0_key == key)
        {
            let (code, detail) = v0_field_error(key, spec.v1_key, value);
            return Err(named(code, &field, detail));
        }
        if kind == "layer_conductor" && key == "geometry" {
            out.push((key.clone(), lower_layer_geometry(value, &field)?));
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
            };
            out.push((spec.v0_key.to_owned(), lowered_val));
        } else {
            out.push((key.clone(), value.clone()));
        }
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
        if connection.get("prescribe").is_none() {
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
                rebuilt.push((key.clone(), value.clone()));
            }
        }
        lowered.push(J::Object(rebuilt));
    }
    Ok(J::Array(lowered))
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
