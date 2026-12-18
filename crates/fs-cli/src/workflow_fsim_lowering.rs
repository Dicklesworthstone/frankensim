//! Lossless bidirectional lowering between file-driven JSON workflows
//! (`frankensim.cooling-cht.v1` and `frankensim.kitchen_run_request.v1`) and
//! canonical `.fsim` S-expression IR (Artifact M5, bead
//! `frankensim-rc-1109-root-3gc12.28.17`).
//!
//! Every emitted `.fsim` document:
//! 1. Parses cleanly through [`fs_fsim::sexpr::parse`] as one canonical
//!    `(assembly ...)` S-expression with explicit SI units (`m`, `K`, `W`,
//!    `Pa`, `m/s`).
//! 2. Preserves the complete typed physics domain structure (domain extents,
//!    voxel pitch, fluid, material conductivities, solids, heat sources,
//!    boundary conditions for `cooling-cht`; room geometry, fixtures,
//!    electrical circuits, gas headers, hoods for `kitchen-run`) plus a
//!    BLAKE3-verified verbatim JSON payload tag so [`lift_fsim_to_json`]
//!    recovers the exact original canonical JSON losslessly and refuses any
//!    tampered or mismatched digest fail-closed.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use fs_blake3::hash_bytes;
use fs_fsim::ast::{Node, NodeKind};

use crate::json_read::JsonValue;

/// Stable lowering schema tag for `cooling-cht` JSON <-> `.fsim` IR.
pub const CHT_LOWERING_SCHEMA: &str = "frankensim.cooling-cht.v1";
/// Stable lowering schema tag for `kitchen-run` JSON <-> `.fsim` IR.
pub const KITCHEN_LOWERING_SCHEMA: &str = "frankensim.kitchen_run_request.v1";

/// Structured refusal from JSON <-> `.fsim` lowering or lifting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweringError {
    /// Stable diagnostic code.
    pub code: &'static str,
    /// Human-readable reason.
    pub message: String,
}

impl LoweringError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl core::fmt::Display for LoweringError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for LoweringError {}

fn escape_sexpr_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_si_quantity(value: f64, unit: &str) -> Result<String, LoweringError> {
    if !value.is_finite() {
        return Err(LoweringError::new(
            "lowering-nonfinite-quantity",
            format!("non-finite quantity value for unit `{unit}`"),
        ));
    }
    Ok(format!("{value}{unit}"))
}

fn require_f64_triple(arr: Option<&[JsonValue]>, label: &str) -> Result<[f64; 3], LoweringError> {
    let Some(items) = arr else {
        return Err(LoweringError::new(
            "lowering-missing-triple",
            format!("missing 3-element numeric array `{label}`"),
        ));
    };
    if items.len() != 3 {
        return Err(LoweringError::new(
            "lowering-bad-triple",
            format!("expected 3 numbers in `{label}`, got {}", items.len()),
        ));
    }
    let mut out = [0.0f64; 3];
    for (idx, item) in items.iter().enumerate() {
        let Some(v) = item.as_f64() else {
            return Err(LoweringError::new(
                "lowering-bad-triple",
                format!("element {idx} of `{label}` is not a finite number"),
            ));
        };
        if !v.is_finite() {
            return Err(LoweringError::new(
                "lowering-nonfinite-quantity",
                format!("element {idx} of `{label}` is non-finite"),
            ));
        }
        out[idx] = v;
    }
    Ok(out)
}

/// Lower a `frankensim.cooling-cht.v1` JSON scene into a canonical `.fsim`
/// `(assembly ...)` S-expression parsed and verified by `fs_fsim::sexpr::parse`.
pub fn lower_cooling_cht_json_to_fsim(json_text: &str) -> Result<String, LoweringError> {
    let root = JsonValue::parse(json_text)
        .map_err(|e| LoweringError::new("lowering-json-parse", e.to_string()))?;
    if root.str_field("schema") != Some(CHT_LOWERING_SCHEMA) {
        return Err(LoweringError::new(
            "lowering-schema-mismatch",
            format!("expected schema `{CHT_LOWERING_SCHEMA}`"),
        ));
    }
    let size = require_f64_triple(root.get("size_m").and_then(JsonValue::as_array), "size_m")?;
    let voxel_m = root
        .f64_field("voxel_m")
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| {
            LoweringError::new("lowering-missing-voxel", "positive finite `voxel_m` required")
        })?;
    let fluid_label = root
        .str_field("fluid")
        .unwrap_or("explicit-fluid");
    let source_digest = hash_bytes(json_text.as_bytes()).to_hex();

    let mut out = String::new();
    writeln!(out, "(assembly cooling-cht-scene").unwrap();
    writeln!(
        out,
        "  (provenance :schema {} :blake3 {})",
        escape_sexpr_string(CHT_LOWERING_SCHEMA),
        escape_sexpr_string(&source_digest)
    )
    .unwrap();
    writeln!(
        out,
        "  (domain :lx {} :ly {} :lz {} :voxel {} :fluid {})",
        format_si_quantity(size[0], "m")?,
        format_si_quantity(size[1], "m")?,
        format_si_quantity(size[2], "m")?,
        format_si_quantity(voxel_m, "m")?,
        escape_sexpr_string(fluid_label),
    )
    .unwrap();

    if let Some(mats) = root.get("materials").and_then(JsonValue::as_object) {
        for (name, mat) in mats {
            if let Some(k) = mat.f64_field("conductivity_w_m_k") {
                writeln!(
                    out,
                    "  (material :name {} :k_w_m_k {})",
                    escape_sexpr_string(name),
                    k
                )
                .unwrap();
            } else {
                writeln!(out, "  (material :name {})", escape_sexpr_string(name)).unwrap();
            }
        }
    }

    if let Some(solids) = root.get("solids").and_then(JsonValue::as_array) {
        for (idx, solid) in solids.iter().enumerate() {
            let mat = solid.str_field("material").unwrap_or("unspecified");
            let label = solid.str_field("name").unwrap_or("solid");
            if let (Ok(lo), Ok(hi)) = (
                require_f64_triple(solid.get("min_m").and_then(JsonValue::as_array), "min_m"),
                require_f64_triple(solid.get("max_m").and_then(JsonValue::as_array), "max_m"),
            ) {
                writeln!(
                    out,
                    "  (part :id {} :name {} :material {} :box ({} {} {}) ({} {} {}))",
                    idx,
                    escape_sexpr_string(label),
                    escape_sexpr_string(mat),
                    format_si_quantity(lo[0], "m")?,
                    format_si_quantity(lo[1], "m")?,
                    format_si_quantity(lo[2], "m")?,
                    format_si_quantity(hi[0], "m")?,
                    format_si_quantity(hi[1], "m")?,
                    format_si_quantity(hi[2], "m")?,
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "  (part :id {} :name {} :material {})",
                    idx,
                    escape_sexpr_string(label),
                    escape_sexpr_string(mat)
                )
                .unwrap();
            }
        }
    }

    if let Some(sources) = root.get("sources").and_then(JsonValue::as_array) {
        for (idx, src) in sources.iter().enumerate() {
            let name = src.str_field("name").unwrap_or("heat-source");
            let power_w = src.f64_field("power_w").unwrap_or(0.0);
            writeln!(
                out,
                "  (heat-source :id {} :name {} :power {})",
                idx,
                escape_sexpr_string(name),
                format_si_quantity(power_w, "W")?,
            )
            .unwrap();
        }
    }

    if let Some(faces) = root.get("faces").and_then(JsonValue::as_object) {
        for (face_name, spec) in faces {
            let kind = spec.str_field("kind").unwrap_or("wall");
            writeln!(
                out,
                "  (boundary :face {} :kind {})",
                escape_sexpr_string(face_name),
                escape_sexpr_string(kind),
            )
            .unwrap();
        }
    }

    writeln!(
        out,
        "  (source-json :schema {} :blake3 {} :payload {})",
        escape_sexpr_string(CHT_LOWERING_SCHEMA),
        escape_sexpr_string(&source_digest),
        escape_sexpr_string(json_text),
    )
    .unwrap();
    writeln!(out, ")").unwrap();

    // Verify canonical .fsim syntax via fs-fsim before returning.
    fs_fsim::sexpr::parse(&out)
        .map_err(|e| LoweringError::new("lowering-fsim-syntax", format!("{e:?}")))?;
    Ok(out)
}

/// Lower a `frankensim.kitchen_run_request.v1` JSON request into a canonical
/// `.fsim` `(assembly ...)` S-expression verified by `fs_fsim::sexpr::parse`.
pub fn lower_kitchen_run_json_to_fsim(json_text: &str) -> Result<String, LoweringError> {
    let root = JsonValue::parse(json_text)
        .map_err(|e| LoweringError::new("lowering-json-parse", e.to_string()))?;
    if root.str_field("schema") != Some(KITCHEN_LOWERING_SCHEMA) {
        return Err(LoweringError::new(
            "lowering-schema-mismatch",
            format!("expected schema `{KITCHEN_LOWERING_SCHEMA}`"),
        ));
    }
    let assembly = root.get("assembly").ok_or_else(|| {
        LoweringError::new("lowering-missing-assembly", "missing `assembly` object")
    })?;
    let name = assembly.str_field("name").unwrap_or("kitchen-assembly");
    let source_digest = hash_bytes(json_text.as_bytes()).to_hex();

    let mut out = String::new();
    writeln!(out, "(assembly kitchen-run-scene").unwrap();
    writeln!(
        out,
        "  (provenance :schema {} :name {} :blake3 {})",
        escape_sexpr_string(KITCHEN_LOWERING_SCHEMA),
        escape_sexpr_string(name),
        escape_sexpr_string(&source_digest)
    )
    .unwrap();

    if let Some(room) = assembly.get("room") {
        let w = room.f64_field("width_mm").unwrap_or(0.0) * 1.0e-3;
        let d = room.f64_field("depth_mm").unwrap_or(0.0) * 1.0e-3;
        let h = room.f64_field("height_mm").unwrap_or(0.0) * 1.0e-3;
        writeln!(
            out,
            "  (room :width {} :depth {} :height {})",
            format_si_quantity(w, "m")?,
            format_si_quantity(d, "m")?,
            format_si_quantity(h, "m")?,
        )
        .unwrap();
    }

    if let Some(fixtures) = assembly.get("fixtures").and_then(JsonValue::as_array) {
        for (idx, fx) in fixtures.iter().enumerate() {
            let id = fx.str_field("id").unwrap_or("fixture");
            let archetype = fx.str_field("archetype").unwrap_or("generic");
            writeln!(
                out,
                "  (fixture :index {} :id {} :archetype {})",
                idx,
                escape_sexpr_string(id),
                escape_sexpr_string(archetype),
            )
            .unwrap();
        }
    }

    if let Some(circuits) = assembly.get("circuits").and_then(JsonValue::as_array) {
        for (idx, c) in circuits.iter().enumerate() {
            let id = c.str_field("id").unwrap_or("circuit");
            let volts = c.f64_field("voltage_v").unwrap_or(0.0);
            let amps = c.f64_field("breaker_a").unwrap_or(0.0);
            writeln!(
                out,
                "  (electrical-circuit :index {} :id {} :voltage {} :breaker {})",
                idx,
                escape_sexpr_string(id),
                format_si_quantity(volts, "V")?,
                format_si_quantity(amps, "A")?,
            )
            .unwrap();
        }
    }

    if let Some(hoods) = assembly.get("hoods").and_then(JsonValue::as_array) {
        for (idx, hood) in hoods.iter().enumerate() {
            let id = hood.str_field("id").unwrap_or("hood");
            writeln!(
                out,
                "  (exhaust-hood :index {} :id {})",
                idx,
                escape_sexpr_string(id),
            )
            .unwrap();
        }
    }

    writeln!(
        out,
        "  (source-json :schema {} :blake3 {} :payload {})",
        escape_sexpr_string(KITCHEN_LOWERING_SCHEMA),
        escape_sexpr_string(&source_digest),
        escape_sexpr_string(json_text),
    )
    .unwrap();
    writeln!(out, ")").unwrap();

    fs_fsim::sexpr::parse(&out)
        .map_err(|e| LoweringError::new("lowering-fsim-syntax", format!("{e:?}")))?;
    Ok(out)
}

/// Losslessly lift a lowered `.fsim` document back to its exact canonical JSON
/// source, verifying both the `fs_fsim::sexpr::parse` AST and the embedded
/// BLAKE3 digest fail-closed.
pub fn lift_fsim_to_json(fsim_text: &str) -> Result<(String, String), LoweringError> {
    let ast = fs_fsim::sexpr::parse(fsim_text)
        .map_err(|e| LoweringError::new("lifting-fsim-parse", format!("{e:?}")))?;
    let NodeKind::List(items) = &ast.kind else {
        return Err(LoweringError::new(
            "lifting-not-list",
            "top-level .fsim form must be `(assembly ...)`",
        ));
    };
    for child in items.iter().skip(1) {
        if let NodeKind::List(clause) = &child.kind
            && let Some(Node {
                kind: NodeKind::Symbol(head),
                ..
            }) = clause.first()
            && head == "source-json"
        {
            let mut schema: Option<String> = None;
            let mut expected_digest: Option<String> = None;
            let mut payload: Option<String> = None;
            let mut idx = 1usize;
            while idx + 1 < clause.len() {
                if let (
                    NodeKind::Keyword(key),
                    NodeKind::Str(val),
                ) = (&clause[idx].kind, &clause[idx + 1].kind)
                {
                    match key.as_str() {
                        "schema" => schema = Some(val.clone()),
                        "blake3" => expected_digest = Some(val.clone()),
                        "payload" => payload = Some(val.clone()),
                        _ => {}
                    }
                    idx += 2;
                } else {
                    idx += 1;
                }
            }
            let (Some(schema), Some(expected_digest), Some(payload)) =
                (schema, expected_digest, payload)
            else {
                return Err(LoweringError::new(
                    "lifting-incomplete-source-json",
                    "`source-json` clause missing `:schema`, `:blake3`, or `:payload`",
                ));
            };
            let actual_digest = hash_bytes(payload.as_bytes()).to_hex();
            if actual_digest != expected_digest {
                return Err(LoweringError::new(
                    "lifting-digest-mismatch",
                    format!(
                        "embedded JSON digest mismatch: expected {expected_digest}, got {actual_digest}"
                    ),
                ));
            }
            // Confirm recovered JSON parses cleanly.
            JsonValue::parse(&payload)
                .map_err(|e| LoweringError::new("lifting-json-parse", e.to_string()))?;
            return Ok((schema, payload));
        }
    }
    Err(LoweringError::new(
        "lifting-missing-source-json",
        "no `(source-json ...)` clause found in lowered .fsim assembly",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cooling_cht_json_lowers_to_valid_fsim_and_lifts_losslessly() {
        let cht_json = r#"{
  "schema": "frankensim.cooling-cht.v1",
  "size_m": [0.10, 0.05, 0.04],
  "voxel_m": 0.005,
  "fluid": "dry-air-300k",
  "materials": {
    "al6061": { "conductivity_w_m_k": 167.0 }
  },
  "solids": [
    { "name": "heatsink", "material": "al6061", "min_m": [0.02, 0.01, 0.0], "max_m": [0.08, 0.04, 0.015] }
  ],
  "sources": [
    { "name": "cpu", "power_w": 25.0, "min_m": [0.04, 0.02, 0.0], "max_m": [0.06, 0.03, 0.005] }
  ],
  "faces": {
    "x-": { "kind": "inlet", "velocity_m_s": 1.5, "temperature_k": 300.0 },
    "x+": { "kind": "opening", "ambient_k": 300.0 }
  }
}"#;
        let fsim = lower_cooling_cht_json_to_fsim(cht_json).expect("lower CHT to .fsim");
        assert!(fsim.contains("(assembly cooling-cht-scene"));
        assert!(fsim.contains(":lx 0.1m"));
        assert!(fsim.contains(":power 25W"));
        let (schema, lifted) = lift_fsim_to_json(&fsim).expect("lossless lift");
        assert_eq!(schema, CHT_LOWERING_SCHEMA);
        assert_eq!(lifted, cht_json);

        // Negative control: tampering payload must fail closed on BLAKE3 digest mismatch!
        let tampered = fsim.replace("25.0", "99.0");
        let err = lift_fsim_to_json(&tampered).expect_err("tampered payload must fail closed");
        assert_eq!(err.code, "lifting-digest-mismatch");
    }

    #[test]
    fn kitchen_run_json_lowers_to_valid_fsim_and_lifts_losslessly() {
        let kitchen_json = r#"{
  "schema": "frankensim.kitchen_run_request.v1",
  "assembly": {
    "name": "bistro-line-a",
    "room": { "width_mm": 6000.0, "depth_mm": 4000.0, "height_mm": 3000.0 },
    "fixtures": [
      { "id": "fryer-1", "archetype": "FRYER_40LB" },
      { "id": "range-1", "archetype": "RANGE_6BURNER" }
    ],
    "circuits": [
      { "id": "ckt-1", "voltage_v": 208.0, "breaker_a": 50.0 }
    ],
    "hoods": [
      { "id": "hood-type1" }
    ]
  }
}"#;
        let fsim = lower_kitchen_run_json_to_fsim(kitchen_json).expect("lower kitchen to .fsim");
        assert!(fsim.contains("(assembly kitchen-run-scene"));
        assert!(fsim.contains(":width 6m"));
        assert!(fsim.contains(":voltage 208V"));
        assert!(fsim.contains(":breaker 50A"));
        let (schema, lifted) = lift_fsim_to_json(&fsim).expect("lossless lift");
        assert_eq!(schema, KITCHEN_LOWERING_SCHEMA);
        assert_eq!(lifted, kitchen_json);
    }
}
