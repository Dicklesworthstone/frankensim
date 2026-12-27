//! ASHRAE 205 RS0001 v3.0.0 JSON cooling-map source compiler.
//!
//! This bounded profile extracts the five physical cooling outputs for a
//! continuous-speed, liquid-cooled chiller. It is not a full 205 container
//! validator or a chiller operating model. Discrete staging and non-NORMAL
//! source nodes refuse: interpolation must not invent an operating regime.
//! Schema cycling order, rather than JSON object order, owns grid strides.
//!
//! Source: open205/schema-205, schema-source/RS0001.schema.yaml,
//! git blob 2f678c85599c6dab9a2eb6d36f727312eff69738, Apache-2.0.
//! Parsing and licensing stay at this offline boundary; L1 loads typed cards.

use super::json::{JsonParser, JsonValue};
use super::*;
use fs_matdb::performance::{CurveAxis, CurveCard, CurveNormalization};

pub(super) const PROFILE: &str = "ashrae205-rs0001-v1";
pub(super) const COMPILER_ID: &str = "frankensim-matdb-ashrae205-rs0001-compiler-v1";
const AXES: [(&str, &str); 5] = [
    ("evaporator_liquid_volumetric_flow_rate", "m^3/s"),
    ("evaporator_liquid_leaving_temperature", "K"),
    ("condenser_liquid_volumetric_flow_rate", "m^3/s"),
    ("condenser_liquid_entering_temperature", "K"),
    ("compressor_sequence_number", "1"),
];
const OUTPUTS: [&str; 5] = [
    "input_power",
    "net_evaporator_capacity",
    "net_condenser_capacity",
    "oil_cooler_heat",
    "auxiliary_heat",
];
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);

fn error(subject: &str, detail: impl Into<String>) -> CompileError {
    CompileError::new("ashrae205_source_refused", subject, detail)
}

fn object<'a>(
    value: Option<&'a JsonValue>,
    path: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, CompileError> {
    match value {
        Some(JsonValue::Object(fields)) => Ok(fields),
        _ => Err(error(path, "required JSON object is absent or mistyped")),
    }
}

fn text<'a>(fields: &'a BTreeMap<String, JsonValue>, name: &str) -> Result<&'a str, CompileError> {
    match fields.get(name) {
        Some(JsonValue::String(value)) if !value.trim().is_empty() => Ok(value),
        _ => Err(error(name, "required nonempty text is absent or mistyped")),
    }
}

fn expect_text(
    fields: &BTreeMap<String, JsonValue>,
    name: &str,
    expected: &str,
) -> Result<(), CompileError> {
    if text(fields, name)? != expected {
        return Err(error(name, format!("this profile requires {expected:?}")));
    }
    Ok(())
}

fn quantities(
    fields: &BTreeMap<String, JsonValue>,
    name: &str,
    unit: &str,
) -> Result<Vec<ParsedQuantity>, CompileError> {
    let Some(JsonValue::Array(values)) = fields.get(name) else {
        return Err(error(name, "required numeric array is absent or mistyped"));
    };
    if values.is_empty() || values.len() > 4096 {
        return Err(error(name, "numeric array must contain 1 to 4096 entries"));
    }
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let path = format!("{name}[{index}]");
            let JsonValue::Number(number) = value else {
                return Err(error(&path, "numeric source literal required"));
            };
            parse_linear_quantity(number, unit, &path)
        })
        .collect()
}

pub(super) fn compile(
    manifest: Manifest,
    sources: &[LoadedSource],
    artifact: ContentHash,
) -> Result<CompileOutput, CompileError> {
    if sources.len() != 1 {
        return Err(error(
            "sources",
            "one equipment representation per map pack is required",
        ));
    }
    let source = &sources[0];
    let parsed = JsonParser::with_string_limit(&source.text, 32 * 1024)
        .finish()
        .map_err(|detail| {
            error(
                &source.spec.id,
                detail.replace("Cargo metadata", "ASHRAE 205"),
            )
        })?;
    let root = object(Some(&parsed), "representation")?;
    let metadata = object(root.get("metadata"), "metadata")?;
    expect_text(metadata, "data_model", "ASHRAE_205")?;
    expect_text(metadata, "schema", "RS0001")?;
    expect_text(metadata, "schema_version", "3.0.0")?;
    let identifier = text(metadata, "id")?;
    let performance = object(root.get("performance"), "performance")?;
    expect_text(performance, "condenser_type", "LIQUID")?;
    expect_text(performance, "compressor_speed_control_type", "CONTINUOUS")?;
    let cooling = object(
        performance.get("performance_map_cooling"),
        "performance_map_cooling",
    )?;
    let grid = object(cooling.get("grid_variables"), "grid_variables")?;
    let lookup = object(cooling.get("lookup_variables"), "lookup_variables")?;
    if grid.len() != AXES.len()
        || grid
            .keys()
            .any(|key| !AXES.iter().any(|(name, _)| key.as_str() == *name))
        || lookup.len() != OUTPUTS.len() + 1
        || lookup
            .keys()
            .any(|key| key != "operation_state" && !OUTPUTS.contains(&key.as_str()))
    {
        return Err(error(
            "cooling map",
            "grid or lookup names differ from the declared RS0001 variant",
        ));
    }
    let mut axes = Vec::new();
    let mut rows = Vec::new();
    let mut validity = ValidityDomain::unconstrained();
    let mut count = 1usize;
    for (index, (name, unit)) in AXES.iter().enumerate() {
        let row = quantities(grid, name, unit)?;
        if row.iter().any(|value| value.value <= 0.0)
            || row.windows(2).any(|pair| pair[0].value >= pair[1].value)
            || (index == 4 && (row[0].value != 1.0 || row.iter().any(|q| q.value.fract() != 0.0)))
        {
            return Err(error(
                name,
                "grid must increase strictly; physical coordinates are positive and sequence numbers are integers starting at one",
            ));
        }
        count = count
            .checked_mul(row.len())
            .filter(|n| *n <= 4096)
            .ok_or_else(|| error("cooling map", "grid product exceeds existing map bound"))?;
        validity = validity.with(*name, row[0].value, row[row.len() - 1].value);
        axes.push(CurveAxis {
            name: (*name).into(),
            dims: row[0].dims,
            origin: 0.0,
            scale: 1.0,
        });
        rows.push(row);
    }
    let Some(JsonValue::Array(states)) = lookup.get("operation_state") else {
        return Err(error(
            "operation_state",
            "required operation-state array is absent",
        ));
    };
    if states.len() != count
        || states
            .iter()
            .any(|s| !matches!(s, JsonValue::String(v) if v == "NORMAL"))
    {
        return Err(error(
            "operation_state",
            "every original knot must be NORMAL; this profile does not fill unavailable operating states",
        ));
    }
    let mut citation = format!(
        "{} [ASHRAE205 RS0001/3.0.0 id:{identifier}; cooling map]",
        manifest.citation
    );
    for field in ["description", "disclaimer", "notes"] {
        if metadata.contains_key(field) {
            citation.push_str(&format!(" [{field}:{}]", text(metadata, field)?));
        }
    }
    if citation
        .len()
        .saturating_add(manifest.license.len())
        .saturating_mul(OUTPUTS.len())
        > MAX_REPEATED_PROVENANCE_BYTES
    {
        return Err(error(
            "provenance",
            "repeated source text exceeds the existing aggregate cap",
        ));
    }
    let nodes: Vec<Vec<f64>> = rows
        .iter()
        .map(|row| row.iter().map(|q| q.value).collect())
        .collect();
    let mut cards = Vec::new();
    let mut receipts = Vec::new();
    for output in OUTPUTS {
        let values = quantities(lookup, output, "W")?;
        if values.len() != count || values.iter().any(|v| v.value < 0.0) {
            return Err(error(
                output,
                "lookup length must equal the grid product and powers cannot be negative",
            ));
        }
        let card = CurveCard::quantity_grid(
            nodes.clone(),
            values.iter().map(|q| q.value).collect(),
            POWER,
            axes.clone(),
            validity.clone(),
            rows.iter().map(|row| row[0].value).collect(),
            CurveNormalization::AsAuthored,
            Provenance {
                source: format!("{citation} [lookup:{output}]"),
                license: manifest.license.clone(),
                artifact: Some(artifact),
            },
        )
        .map_err(|e| error(output, e.to_string()))?;
        let mut model = card.model().clone();
        model.sources = BTreeSet::from([artifact, source.hash])
            .into_iter()
            .collect();
        CurveCard::from_model(&model).map_err(|e| error(output, e.to_string()))?;
        let hash = model.content_hash();
        for (name, parameter) in &model.parameters {
            let original = if let Some(index) = name.strip_prefix("coefficient.") {
                index.parse::<usize>().ok().and_then(|i| values.get(i))
            } else if let Some(rest) = name.strip_prefix("grid.")
                && let Some((axis, node)) = rest.split_once(".node.")
            {
                axis.parse::<usize>()
                    .ok()
                    .zip(node.parse::<usize>().ok())
                    .and_then(|(i, j)| rows.get(i).and_then(|r| r.get(j)))
            } else if let Some(rest) = name.strip_prefix("rating.")
                && let Some((axis, _)) = rest.split_once('.')
            {
                axis.parse::<usize>()
                    .ok()
                    .and_then(|i| rows.get(i).map(|r| &r[0]))
            } else {
                None
            };
            let target = ModelNormalizationTarget::Parameter {
                model: hash,
                parameter: name.clone(),
            };
            if let Some(quantity) = original {
                if name.starts_with("grid.") {
                    // The curve law stores node coordinates as ratios to each
                    // axis's one-SI-unit scale. Keep the original literal hash;
                    // this explicit division changes dimensions, not the number.
                    let coordinate = ParsedQuantity {
                        value: quantity.value,
                        dims: Dims::NONE,
                        scale: 1.0,
                        offset: 0.0,
                        literal_hash: quantity.literal_hash,
                        unit: format!("{}/(1 {})", quantity.unit, quantity.unit),
                    };
                    receipts.push(model_normalization(target, &coordinate));
                } else {
                    receipts.push(model_normalization(target, quantity));
                }
            } else {
                // These are schema-generated selectors, counts and coherent-SI
                // unit markers, not additional measurements of this equipment.
                let unit = if parameter.dims == Dims::NONE {
                    "1".into()
                } else {
                    parameter.dims.unit_string()
                };
                let generated = ParsedQuantity {
                    value: parameter.value,
                    dims: parameter.dims,
                    scale: 1.0,
                    offset: 0.0,
                    literal_hash: source_literal_hash(&parameter.value.to_string(), &unit),
                    unit,
                };
                receipts.push(model_normalization(target, &generated));
            }
        }
        for (index, (name, _)) in AXES.iter().enumerate() {
            for (side, value) in [
                (ValidityBoundSide::Lower, &rows[index][0]),
                (
                    ValidityBoundSide::Upper,
                    &rows[index][rows[index].len() - 1],
                ),
            ] {
                receipts.push(model_normalization(
                    ModelNormalizationTarget::ValidityBound {
                        model: hash,
                        axis: (*name).into(),
                        side,
                    },
                    value,
                ));
            }
        }
        cards.push(model);
    }
    let pack = NormalizedModelPack::new(
        manifest.pack_id,
        COMPILER_ID,
        artifact,
        manifest.redistribution_terms,
        cards,
        receipts,
    )
    .map_err(|e| error("pack", e.to_string()))?;
    let bytes = pack.to_bytes();
    let hash = pack.content_hash();
    let decoded = NormalizedModelPack::from_bytes_verified(hash, &bytes)
        .map_err(|e| error("pack", e.to_string()))?;
    if decoded.to_bytes() != bytes {
        return Err(error("pack", "canonical decode changed bytes"));
    }
    Ok(CompileOutput {
        pack: CompiledPack::Model(pack), bytes,
        decisions: vec![Decision {
            subject: format!("source:{}", source.spec.id), verdict: "admit",
            reason_code: "ashrae205_cooling_map_compiled",
            detail: "RS0001 3.0.0 continuous liquid-cooled NORMAL cooling channels compiled in schema cycling order; complete original representation retained by source hash; no full container or equipment-operation claim".into(),
            source_hash: Some(source.hash), pack_hash: Some(hash),
        }],
    })
}
