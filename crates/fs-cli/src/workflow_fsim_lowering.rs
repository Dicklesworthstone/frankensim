//! Bidirectional, payload-free lowering between file-driven JSON workflows
//! (`frankensim.cooling-cht.v1` and `frankensim.kitchen_run_request.v1`) and
//! canonical `.fsim` S-expression IR (beads
//! `frankensim-rc-1109-root-3gc12.28.17` and
//! `frankensim-rc-1109-root-3gc12.29.2`).
//!
//! Every newly emitted `.fsim` document:
//! 1. Parses cleanly through [`fs_fsim::sexpr::parse`] as one canonical
//!    `(assembly ...)` S-expression with explicit SI units (`m`, `W`, `V`, `A`).
//! 2. Carries EVERY JSON field directly in visible, human-editable clauses with
//!    NO hidden `(source-json :payload ...)` blob, so editing `:k_w_m_k`,
//!    `:lx`, `:power`, `:width`, `:voltage`, `:breaker`, boundaries, solver, or
//!    transient settings directly changes the lifted JSON and solved result.
//! 3. Retains backward-compatible reading of legacy `.fsim` files that still
//!    embed `(source-json :schema ... :blake3 ... :payload ...)`, but re-lowers
//!    the payload and compares every visible clause via AST shape equality,
//!    refusing fail-closed (`lifting-clause-payload-mismatch`) with the first
//!    differing clause and both values if any visible clause was edited.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use fs_blake3::hash_bytes;
use fs_fsim::ast::{Node, NodeKind};
use fs_qty::{Current, Dims, Length, Power, Voltage};

use crate::cli_output::push_json_string;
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

/// Encode any finite JSON value into a canonical, directly editable S-expression.
fn json_to_sexpr(val: &JsonValue, field_ctx: &str) -> Result<String, LoweringError> {
    match val {
        JsonValue::Null => Ok("null".to_string()),
        JsonValue::Bool(true) => Ok("true".to_string()),
        JsonValue::Bool(false) => Ok("false".to_string()),
        JsonValue::Number { value, raw } => {
            if !value.is_finite() {
                return Err(LoweringError::new(
                    "lowering-nonfinite-quantity",
                    format!("non-finite numeric field `{field_ctx}`"),
                ));
            }
            if !raw.contains(['.', 'e', 'E']) && raw.parse::<i64>().is_ok() {
                Ok(raw.clone())
            } else {
                Ok(format!("{value:?}"))
            }
        }
        JsonValue::Str(s) => Ok(escape_sexpr_string(s)),
        JsonValue::Array(items) => {
            let mut out = String::from("(list");
            for (idx, item) in items.iter().enumerate() {
                out.push(' ');
                out.push_str(&json_to_sexpr(item, &format!("{field_ctx}[{idx}]"))?);
            }
            out.push(')');
            Ok(out)
        }
        JsonValue::Object(entries) => {
            let mut out = String::from("(map");
            for (k, v) in entries {
                out.push_str(" (");
                out.push_str(&escape_sexpr_string(k));
                out.push(' ');
                out.push_str(&json_to_sexpr(v, &format!("{field_ctx}.{k}"))?);
                out.push(')');
            }
            out.push(')');
            Ok(out)
        }
    }
}

fn emit_extra_attrs(
    out: &mut String,
    entries: &[(String, JsonValue)],
    handled_keys: &[&str],
    ctx: &str,
) -> Result<(), LoweringError> {
    for (k, v) in entries {
        if handled_keys.contains(&k.as_str()) {
            continue;
        }
        let encoded = json_to_sexpr(v, &format!("{ctx}.{k}"))?;
        let _ = write!(out, " (attr {} {})", escape_sexpr_string(k), encoded);
    }
    Ok(())
}

/// Lower a `frankensim.cooling-cht.v1` JSON scene into a complete, directly
/// editable, payload-free `.fsim` `(assembly cooling-cht-scene ...)` verified
/// by `fs_fsim::sexpr::parse`.
pub fn lower_cooling_cht_json_to_fsim(json_text: &str) -> Result<String, LoweringError> {
    let root = JsonValue::parse(json_text)
        .map_err(|e| LoweringError::new("lowering-json-parse", e.to_string()))?;
    let Some(root_entries) = root.as_object() else {
        return Err(LoweringError::new(
            "lowering-not-object",
            "cooling-cht JSON root must be an object",
        ));
    };
    if root.str_field("schema") != Some(CHT_LOWERING_SCHEMA) {
        return Err(LoweringError::new(
            "lowering-schema-mismatch",
            format!("expected schema `{CHT_LOWERING_SCHEMA}`"),
        ));
    }

    let mut out = String::new();
    writeln!(out, "(assembly cooling-cht-scene").unwrap();
    writeln!(
        out,
        "  (provenance :schema {})",
        escape_sexpr_string(CHT_LOWERING_SCHEMA),
    )
    .unwrap();

    // Domain: either uniform (`size_m` + `voxel_m`) or graded (`grid`).
    let mut handled_top: Vec<&str> = vec!["schema"];
    let fluid_str = root.str_field("fluid");
    if let (Some(size_arr), Some(voxel_m)) = (
        root.get("size_m").and_then(JsonValue::as_array),
        root.f64_field("voxel_m"),
    ) {
        let size = require_f64_triple(Some(size_arr), "size_m")?;
        if !voxel_m.is_finite() || voxel_m <= 0.0 {
            return Err(LoweringError::new(
                "lowering-missing-voxel",
                "positive finite `voxel_m` required",
            ));
        }
        write!(
            out,
            "  (domain :lx {} :ly {} :lz {} :voxel {}",
            format_si_quantity(size[0], "m")?,
            format_si_quantity(size[1], "m")?,
            format_si_quantity(size[2], "m")?,
            format_si_quantity(voxel_m, "m")?,
        )
        .unwrap();
        if let Some(fl) = fluid_str {
            write!(out, " :fluid {}", escape_sexpr_string(fl)).unwrap();
            handled_top.push("fluid");
        }
        writeln!(out, ")").unwrap();
        handled_top.push("size_m");
        handled_top.push("voxel_m");
    } else if let Some(grid) = root.get("grid").and_then(JsonValue::as_object) {
        let axis_extent = |axis: &str| -> Result<f64, LoweringError> {
            let segs = root
                .get("grid")
                .and_then(|g| g.get(axis))
                .and_then(JsonValue::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| {
                    LoweringError::new(
                        "lowering-missing-grid-axis",
                        format!("graded `grid.{axis}` requires non-empty segment array"),
                    )
                })?;
            segs.last()
                .and_then(|s| s.f64_field("to_m"))
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    LoweringError::new(
                        "lowering-bad-grid-axis",
                        format!("graded `grid.{axis}` last segment requires positive `to_m`"),
                    )
                })
        };
        let lx = axis_extent("x")?;
        let ly = axis_extent("y")?;
        let lz = axis_extent("z")?;
        write!(
            out,
            "  (grid-domain :lx {} :ly {} :lz {}",
            format_si_quantity(lx, "m")?,
            format_si_quantity(ly, "m")?,
            format_si_quantity(lz, "m")?,
        )
        .unwrap();
        if let Some(fl) = fluid_str {
            write!(out, " :fluid {}", escape_sexpr_string(fl)).unwrap();
            handled_top.push("fluid");
        }
        for (axis_name, axis_val) in grid {
            let encoded = json_to_sexpr(axis_val, &format!("grid.{axis_name}"))?;
            write!(out, " (axis {} {})", escape_sexpr_string(axis_name), encoded).unwrap();
        }
        writeln!(out, ")").unwrap();
        handled_top.push("grid");
    } else {
        return Err(LoweringError::new(
            "lowering-missing-domain",
            "cooling-cht scene requires either (`size_m` + positive `voxel_m`) or `grid`",
        ));
    }

    // Materials (array or object; exact storage layout + every property preserved).
    if let Some(mats_val) = root.get("materials") {
        handled_top.push("materials");
        if let Some(mats) = mats_val.as_array() {
            writeln!(out, "  (materials-layout \"array\")").unwrap();
            for (idx, mat) in mats.iter().enumerate() {
                let Some(entries) = mat.as_object() else {
                    return Err(LoweringError::new(
                        "lowering-bad-material",
                        format!("materials[{idx}] must be a JSON object"),
                    ));
                };
                write!(out, "  (material").unwrap();
                let mut m_handled: Vec<&str> = Vec::new();
                if let Some(name) = mat.str_field("name") {
                    write!(out, " :name {}", escape_sexpr_string(name)).unwrap();
                    m_handled.push("name");
                }
                if let Some(k) = mat.f64_field("conductivity_w_m_k") {
                    write!(out, " :k_w_m_k {}", format_num_atom(k, mat.get("conductivity_w_m_k"))?)
                        .unwrap();
                    m_handled.push("conductivity_w_m_k");
                }
                emit_extra_attrs(&mut out, entries, &m_handled, &format!("materials[{idx}]"))?;
                writeln!(out, ")").unwrap();
            }
        } else if let Some(mats) = mats_val.as_object() {
            writeln!(out, "  (materials-layout \"object\")").unwrap();
            for (name, mat) in mats {
                let Some(entries) = mat.as_object() else {
                    return Err(LoweringError::new(
                        "lowering-bad-material",
                        format!("materials.{name} must be a JSON object"),
                    ));
                };
                write!(out, "  (material :name {}", escape_sexpr_string(name)).unwrap();
                let mut m_handled: Vec<&str> = Vec::new();
                if let Some(k) = mat.f64_field("conductivity_w_m_k") {
                    write!(out, " :k_w_m_k {}", format_num_atom(k, mat.get("conductivity_w_m_k"))?)
                        .unwrap();
                    m_handled.push("conductivity_w_m_k");
                }
                emit_extra_attrs(&mut out, entries, &m_handled, &format!("materials.{name}"))?;
                writeln!(out, ")").unwrap();
            }
        } else {
            return Err(LoweringError::new(
                "lowering-bad-material",
                "`materials` must be a JSON array or object",
            ));
        }
    }

    // Solids (`part`).
    if let Some(solids) = root.get("solids").and_then(JsonValue::as_array) {
        handled_top.push("solids");
        for (idx, solid) in solids.iter().enumerate() {
            let Some(entries) = solid.as_object() else {
                return Err(LoweringError::new(
                    "lowering-bad-solid",
                    format!("solids[{idx}] must be a JSON object"),
                ));
            };
            write!(out, "  (part :id {idx}").unwrap();
            let mut s_handled: Vec<&str> = Vec::new();
            if let Some(name) = solid.str_field("name") {
                write!(out, " :name {}", escape_sexpr_string(name)).unwrap();
                s_handled.push("name");
            }
            if let Some(mat) = solid.str_field("material") {
                write!(out, " :material {}", escape_sexpr_string(mat)).unwrap();
                s_handled.push("material");
            }
            if let (Some(lo_arr), Some(hi_arr)) = (
                solid.get("min_m").and_then(JsonValue::as_array),
                solid.get("max_m").and_then(JsonValue::as_array),
            ) {
                let lo = require_f64_triple(Some(lo_arr), "min_m")?;
                let hi = require_f64_triple(Some(hi_arr), "max_m")?;
                write!(
                    out,
                    " :box ({} {} {}) ({} {} {})",
                    format_si_quantity(lo[0], "m")?,
                    format_si_quantity(lo[1], "m")?,
                    format_si_quantity(lo[2], "m")?,
                    format_si_quantity(hi[0], "m")?,
                    format_si_quantity(hi[1], "m")?,
                    format_si_quantity(hi[2], "m")?,
                )
                .unwrap();
                s_handled.push("min_m");
                s_handled.push("max_m");
            }
            emit_extra_attrs(&mut out, entries, &s_handled, &format!("solids[{idx}]"))?;
            writeln!(out, ")").unwrap();
        }
    }

    // Components (`component`).
    if let Some(components) = root.get("components").and_then(JsonValue::as_array) {
        handled_top.push("components");
        for (idx, comp) in components.iter().enumerate() {
            let Some(entries) = comp.as_object() else {
                return Err(LoweringError::new(
                    "lowering-bad-component",
                    format!("components[{idx}] must be a JSON object"),
                ));
            };
            write!(out, "  (component :id {idx}").unwrap();
            let mut c_handled: Vec<&str> = Vec::new();
            if let Some(name) = comp.str_field("name") {
                write!(out, " :name {}", escape_sexpr_string(name)).unwrap();
                c_handled.push("name");
            }
            if let (Some(lo_arr), Some(hi_arr)) = (
                comp.get("min_m").and_then(JsonValue::as_array),
                comp.get("max_m").and_then(JsonValue::as_array),
            ) {
                let lo = require_f64_triple(Some(lo_arr), "min_m")?;
                let hi = require_f64_triple(Some(hi_arr), "max_m")?;
                write!(
                    out,
                    " :box ({} {} {}) ({} {} {})",
                    format_si_quantity(lo[0], "m")?,
                    format_si_quantity(lo[1], "m")?,
                    format_si_quantity(lo[2], "m")?,
                    format_si_quantity(hi[0], "m")?,
                    format_si_quantity(hi[1], "m")?,
                    format_si_quantity(hi[2], "m")?,
                )
                .unwrap();
                c_handled.push("min_m");
                c_handled.push("max_m");
            }
            if let Some(p) = comp.f64_field("power_w") {
                write!(out, " :power {}", format_si_quantity(p, "W")?).unwrap();
                c_handled.push("power_w");
            }
            emit_extra_attrs(&mut out, entries, &c_handled, &format!("components[{idx}]"))?;
            writeln!(out, ")").unwrap();
        }
    }

    // Heat sources (`heat-source`).
    if let Some(sources) = root.get("sources").and_then(JsonValue::as_array) {
        handled_top.push("sources");
        for (idx, src) in sources.iter().enumerate() {
            let Some(entries) = src.as_object() else {
                return Err(LoweringError::new(
                    "lowering-bad-source",
                    format!("sources[{idx}] must be a JSON object"),
                ));
            };
            write!(out, "  (heat-source :id {idx}").unwrap();
            let mut s_handled: Vec<&str> = Vec::new();
            if let Some(name) = src.str_field("name") {
                write!(out, " :name {}", escape_sexpr_string(name)).unwrap();
                s_handled.push("name");
            }
            if let Some(power_w) = src.f64_field("power_w") {
                write!(out, " :power {}", format_si_quantity(power_w, "W")?).unwrap();
                s_handled.push("power_w");
            }
            if let (Some(lo_arr), Some(hi_arr)) = (
                src.get("min_m").and_then(JsonValue::as_array),
                src.get("max_m").and_then(JsonValue::as_array),
            ) {
                let lo = require_f64_triple(Some(lo_arr), "min_m")?;
                let hi = require_f64_triple(Some(hi_arr), "max_m")?;
                write!(
                    out,
                    " :box ({} {} {}) ({} {} {})",
                    format_si_quantity(lo[0], "m")?,
                    format_si_quantity(lo[1], "m")?,
                    format_si_quantity(lo[2], "m")?,
                    format_si_quantity(hi[0], "m")?,
                    format_si_quantity(hi[1], "m")?,
                    format_si_quantity(hi[2], "m")?,
                )
                .unwrap();
                s_handled.push("min_m");
                s_handled.push("max_m");
            }
            emit_extra_attrs(&mut out, entries, &s_handled, &format!("sources[{idx}]"))?;
            writeln!(out, ")").unwrap();
        }
    }

    // Faces (`boundary`).
    if let Some(faces) = root.get("faces").and_then(JsonValue::as_object) {
        handled_top.push("faces");
        for (face_name, spec) in faces {
            let Some(entries) = spec.as_object() else {
                return Err(LoweringError::new(
                    "lowering-bad-face",
                    format!("faces.{face_name} must be a JSON object"),
                ));
            };
            write!(out, "  (boundary :face {}", escape_sexpr_string(face_name)).unwrap();
            let mut f_handled: Vec<&str> = Vec::new();
            if let Some(t) = spec.str_field("type") {
                write!(out, " :type {}", escape_sexpr_string(t)).unwrap();
                f_handled.push("type");
            } else if let Some(k) = spec.str_field("kind") {
                write!(out, " :kind {}", escape_sexpr_string(k)).unwrap();
                f_handled.push("kind");
            }
            emit_extra_attrs(&mut out, entries, &f_handled, &format!("faces.{face_name}"))?;
            writeln!(out, ")").unwrap();
        }
    }

    // Every remaining top-level section (`transient`, `solver`, `limits`,
    // `output`, `probes`, `internal_fans`, `resistances`, `study`,
    // `gravity_m_s2`, object `fluid`, etc.) as editable `(section "<key>" <val>)`.
    for (k, v) in root_entries {
        if handled_top.contains(&k.as_str()) {
            continue;
        }
        let encoded = json_to_sexpr(v, k)?;
        writeln!(out, "  (section {} {})", escape_sexpr_string(k), encoded).unwrap();
    }

    writeln!(out, ")").unwrap();

    fs_fsim::sexpr::parse(&out)
        .map_err(|e| LoweringError::new("lowering-fsim-syntax", format!("{e:?}")))?;
    Ok(out)
}

fn format_num_atom(value: f64, raw_node: Option<&JsonValue>) -> Result<String, LoweringError> {
    if !value.is_finite() {
        return Err(LoweringError::new(
            "lowering-nonfinite-quantity",
            "non-finite numeric value",
        ));
    }
    if let Some(JsonValue::Number { raw, .. }) = raw_node
        && !raw.contains(['.', 'e', 'E'])
        && raw.parse::<i64>().is_ok()
    {
        return Ok(raw.clone());
    }
    Ok(format!("{value:?}"))
}

/// Lower a `frankensim.kitchen_run_request.v1` JSON request into a complete,
/// directly editable, payload-free `.fsim` `(assembly kitchen-run-scene ...)`
/// verified by `fs_fsim::sexpr::parse`.
pub fn lower_kitchen_run_json_to_fsim(json_text: &str) -> Result<String, LoweringError> {
    let root = JsonValue::parse(json_text)
        .map_err(|e| LoweringError::new("lowering-json-parse", e.to_string()))?;
    let Some(root_entries) = root.as_object() else {
        return Err(LoweringError::new(
            "lowering-not-object",
            "kitchen-run JSON root must be an object",
        ));
    };
    if root.str_field("schema") != Some(KITCHEN_LOWERING_SCHEMA) {
        return Err(LoweringError::new(
            "lowering-schema-mismatch",
            format!("expected schema `{KITCHEN_LOWERING_SCHEMA}`"),
        ));
    }
    let assembly_val = root.get("assembly").ok_or_else(|| {
        LoweringError::new("lowering-missing-assembly", "missing `assembly` object")
    })?;
    let Some(assembly_entries) = assembly_val.as_object() else {
        return Err(LoweringError::new(
            "lowering-missing-assembly",
            "`assembly` must be a JSON object",
        ));
    };

    let mut out = String::new();
    writeln!(out, "(assembly kitchen-run-scene").unwrap();
    write!(
        out,
        "  (provenance :schema {}",
        escape_sexpr_string(KITCHEN_LOWERING_SCHEMA)
    )
    .unwrap();
    let mut asm_handled: Vec<&str> = Vec::new();
    if let Some(aid) = assembly_val.str_field("assembly_id") {
        write!(
            out,
            " :name {} :name-key \"assembly_id\"",
            escape_sexpr_string(aid)
        )
        .unwrap();
        asm_handled.push("assembly_id");
    } else if let Some(aname) = assembly_val.str_field("name") {
        write!(
            out,
            " :name {} :name-key \"name\"",
            escape_sexpr_string(aname)
        )
        .unwrap();
        asm_handled.push("name");
    }
    writeln!(out, ")").unwrap();

    // Room / shell geometry (`room`).
    let room_pair = assembly_val
        .get("shell")
        .map(|v| ("shell", v))
        .or_else(|| assembly_val.get("room").map(|v| ("room", v)));
    if let Some((room_key, room_val)) = room_pair {
        let Some(r_entries) = room_val.as_object() else {
            return Err(LoweringError::new(
                "lowering-bad-room",
                format!("assembly.{room_key} must be a JSON object"),
            ));
        };
        asm_handled.push(room_key);
        let mut r_handled: Vec<&str> = Vec::new();
        write!(out, "  (room :key {}", escape_sexpr_string(room_key)).unwrap();
        if let Some(w_mm) = room_val.f64_field("width_mm") {
            write!(out, " :width {}", format_si_quantity(w_mm * 1.0e-3, "m")?).unwrap();
            r_handled.push("width_mm");
        }
        if let Some(d_mm) = room_val.f64_field("depth_mm") {
            write!(out, " :depth {}", format_si_quantity(d_mm * 1.0e-3, "m")?).unwrap();
            r_handled.push("depth_mm");
        }
        if let Some(h_mm) = room_val.f64_field("ceiling_height_mm") {
            write!(
                out,
                " :height {} :height-key \"ceiling_height_mm\"",
                format_si_quantity(h_mm * 1.0e-3, "m")?
            )
            .unwrap();
            r_handled.push("ceiling_height_mm");
        } else if let Some(h_mm) = room_val.f64_field("height_mm") {
            write!(
                out,
                " :height {} :height-key \"height_mm\"",
                format_si_quantity(h_mm * 1.0e-3, "m")?
            )
            .unwrap();
            r_handled.push("height_mm");
        }
        emit_extra_attrs(&mut out, r_entries, &r_handled, &format!("assembly.{room_key}"))?;
        writeln!(out, ")").unwrap();
    }

    // Fixtures (`fixture`).
    if let Some(fixtures) = assembly_val.get("fixtures").and_then(JsonValue::as_array) {
        asm_handled.push("fixtures");
        for (idx, fx) in fixtures.iter().enumerate() {
            let Some(f_entries) = fx.as_object() else {
                return Err(LoweringError::new(
                    "lowering-bad-fixture",
                    format!("assembly.fixtures[{idx}] must be a JSON object"),
                ));
            };
            write!(out, "  (fixture :index {idx}").unwrap();
            let mut f_handled: Vec<&str> = Vec::new();
            if let Some(id) = fx.str_field("fixture_id") {
                write!(
                    out,
                    " :id {} :id-key \"fixture_id\"",
                    escape_sexpr_string(id)
                )
                .unwrap();
                f_handled.push("fixture_id");
            } else if let Some(id) = fx.str_field("id") {
                write!(out, " :id {} :id-key \"id\"", escape_sexpr_string(id)).unwrap();
                f_handled.push("id");
            }
            if let Some(arch) = fx.str_field("archetype_id") {
                write!(
                    out,
                    " :archetype {} :archetype-key \"archetype_id\"",
                    escape_sexpr_string(arch)
                )
                .unwrap();
                f_handled.push("archetype_id");
            } else if let Some(arch) = fx.str_field("archetype") {
                write!(
                    out,
                    " :archetype {} :archetype-key \"archetype\"",
                    escape_sexpr_string(arch)
                )
                .unwrap();
                f_handled.push("archetype");
            }
            emit_extra_attrs(
                &mut out,
                f_entries,
                &f_handled,
                &format!("assembly.fixtures[{idx}]"),
            )?;
            writeln!(out, ")").unwrap();
        }
    }

    // Electrical circuits (`electrical-circuit`).
    if let Some(circuits) = assembly_val.get("circuits").and_then(JsonValue::as_array) {
        asm_handled.push("circuits");
        for (idx, c) in circuits.iter().enumerate() {
            let Some(c_entries) = c.as_object() else {
                return Err(LoweringError::new(
                    "lowering-bad-circuit",
                    format!("assembly.circuits[{idx}] must be a JSON object"),
                ));
            };
            write!(out, "  (electrical-circuit :index {idx}").unwrap();
            let mut c_handled: Vec<&str> = Vec::new();
            if let Some(id) = c.str_field("circuit_id") {
                write!(
                    out,
                    " :id {} :id-key \"circuit_id\"",
                    escape_sexpr_string(id)
                )
                .unwrap();
                c_handled.push("circuit_id");
            } else if let Some(id) = c.str_field("id") {
                write!(out, " :id {} :id-key \"id\"", escape_sexpr_string(id)).unwrap();
                c_handled.push("id");
            }
            if let Some(volts) = c.f64_field("voltage_v") {
                write!(out, " :voltage {}", format_si_quantity(volts, "V")?).unwrap();
                c_handled.push("voltage_v");
            }
            if let Some(amps) = c.f64_field("breaker_amps") {
                write!(
                    out,
                    " :breaker {} :breaker-key \"breaker_amps\"",
                    format_si_quantity(amps, "A")?
                )
                .unwrap();
                c_handled.push("breaker_amps");
            } else if let Some(amps) = c.f64_field("breaker_a") {
                write!(
                    out,
                    " :breaker {} :breaker-key \"breaker_a\"",
                    format_si_quantity(amps, "A")?
                )
                .unwrap();
                c_handled.push("breaker_a");
            }
            emit_extra_attrs(
                &mut out,
                c_entries,
                &c_handled,
                &format!("assembly.circuits[{idx}]"),
            )?;
            writeln!(out, ")").unwrap();
        }
    }

    // Exhaust hoods (`exhaust-hood`).
    if let Some(hoods) = assembly_val.get("hoods").and_then(JsonValue::as_array) {
        asm_handled.push("hoods");
        for (idx, hood) in hoods.iter().enumerate() {
            let Some(h_entries) = hood.as_object() else {
                return Err(LoweringError::new(
                    "lowering-bad-hood",
                    format!("assembly.hoods[{idx}] must be a JSON object"),
                ));
            };
            write!(out, "  (exhaust-hood :index {idx}").unwrap();
            let mut h_handled: Vec<&str> = Vec::new();
            if let Some(id) = hood.str_field("hood_id") {
                write!(out, " :id {} :id-key \"hood_id\"", escape_sexpr_string(id)).unwrap();
                h_handled.push("hood_id");
            } else if let Some(id) = hood.str_field("id") {
                write!(out, " :id {} :id-key \"id\"", escape_sexpr_string(id)).unwrap();
                h_handled.push("id");
            }
            emit_extra_attrs(
                &mut out,
                h_entries,
                &h_handled,
                &format!("assembly.hoods[{idx}]"),
            )?;
            writeln!(out, ")").unwrap();
        }
    }

    // Remaining `assembly` fields (`assembly-section`).
    for (k, v) in assembly_entries {
        if asm_handled.contains(&k.as_str()) {
            continue;
        }
        let encoded = json_to_sexpr(v, &format!("assembly.{k}"))?;
        writeln!(
            out,
            "  (assembly-section {} {})",
            escape_sexpr_string(k),
            encoded
        )
        .unwrap();
    }

    // Remaining top-level fields (`section`).
    for (k, v) in root_entries {
        if matches!(k.as_str(), "schema" | "assembly") {
            continue;
        }
        let encoded = json_to_sexpr(v, k)?;
        writeln!(out, "  (section {} {})", escape_sexpr_string(k), encoded).unwrap();
    }

    writeln!(out, ")").unwrap();

    fs_fsim::sexpr::parse(&out)
        .map_err(|e| LoweringError::new("lowering-fsim-syntax", format!("{e:?}")))?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Legacy `(source-json ...)` re-lowering & mismatch refusal (bead .29.2 Step 1)
// ---------------------------------------------------------------------------

fn lower_legacy_cooling_cht_visible_clauses(json_text: &str) -> Result<String, LoweringError> {
    let root = JsonValue::parse(json_text)
        .map_err(|e| LoweringError::new("lifting-json-parse", e.to_string()))?;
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
    let fluid_label = root.str_field("fluid").unwrap_or("explicit-fluid");
    if let (Some(size_arr), Some(voxel_m)) = (
        root.get("size_m").and_then(JsonValue::as_array),
        root.f64_field("voxel_m"),
    ) {
        let size = require_f64_triple(Some(size_arr), "size_m")?;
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
    } else if let Some(grid) = root.get("grid") {
        let axis_extent = |axis: &str| -> Result<f64, LoweringError> {
            grid.get(axis)
                .and_then(JsonValue::as_array)
                .and_then(|a| a.last())
                .and_then(|s| s.f64_field("to_m"))
                .ok_or_else(|| {
                    LoweringError::new("lifting-bad-grid-axis", format!("bad grid.{axis}"))
                })
        };
        writeln!(
            out,
            "  (domain :lx {} :ly {} :lz {} :grid \"graded\" :fluid {})",
            format_si_quantity(axis_extent("x")?, "m")?,
            format_si_quantity(axis_extent("y")?, "m")?,
            format_si_quantity(axis_extent("z")?, "m")?,
            escape_sexpr_string(fluid_label),
        )
        .unwrap();
    }
    if let Some(mats) = root.get("materials").and_then(JsonValue::as_array) {
        for mat in mats {
            let name = mat.str_field("name").unwrap_or("material");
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
    } else if let Some(mats) = root.get("materials").and_then(JsonValue::as_object) {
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
            let kind = spec
                .str_field("type")
                .or_else(|| spec.str_field("kind"))
                .unwrap_or("wall");
            writeln!(
                out,
                "  (boundary :face {} :kind {})",
                escape_sexpr_string(face_name),
                escape_sexpr_string(kind),
            )
            .unwrap();
        }
    }
    writeln!(out, ")").unwrap();
    Ok(out)
}

fn lower_legacy_kitchen_visible_clauses(json_text: &str) -> Result<String, LoweringError> {
    let root = JsonValue::parse(json_text)
        .map_err(|e| LoweringError::new("lifting-json-parse", e.to_string()))?;
    let assembly = root.get("assembly").ok_or_else(|| {
        LoweringError::new("lifting-missing-assembly", "missing `assembly` in legacy payload")
    })?;
    let name = assembly
        .str_field("assembly_id")
        .or_else(|| assembly.str_field("name"))
        .unwrap_or("kitchen-assembly");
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
    if let Some(room) = assembly.get("shell").or_else(|| assembly.get("room")) {
        let w = room.f64_field("width_mm").unwrap_or(0.0) * 1.0e-3;
        let d = room.f64_field("depth_mm").unwrap_or(0.0) * 1.0e-3;
        let h = room
            .f64_field("ceiling_height_mm")
            .or_else(|| room.f64_field("height_mm"))
            .unwrap_or(0.0)
            * 1.0e-3;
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
            let id = fx
                .str_field("fixture_id")
                .or_else(|| fx.str_field("id"))
                .unwrap_or("fixture");
            let archetype = fx
                .str_field("archetype_id")
                .or_else(|| fx.str_field("archetype"))
                .unwrap_or("generic");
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
            let id = c
                .str_field("circuit_id")
                .or_else(|| c.str_field("id"))
                .unwrap_or("circuit");
            let volts = c.f64_field("voltage_v").unwrap_or(0.0);
            let amps = c
                .f64_field("breaker_amps")
                .or_else(|| c.f64_field("breaker_a"))
                .unwrap_or(0.0);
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
            let id = hood
                .str_field("hood_id")
                .or_else(|| hood.str_field("id"))
                .unwrap_or("hood");
            writeln!(
                out,
                "  (exhaust-hood :index {} :id {})",
                idx,
                escape_sexpr_string(id),
            )
            .unwrap();
        }
    }
    writeln!(out, ")").unwrap();
    Ok(out)
}

fn render_node_snippet(node: &Node) -> String {
    match &node.kind {
        NodeKind::Int(i) => i.to_string(),
        NodeKind::Float(f) => format!("{f}"),
        NodeKind::Qty { text, .. } => text.clone(),
        NodeKind::Count { value, unit } => format!("{}{}", value.approx_f64(), unit.suffix()),
        NodeKind::Seed(s) => format!("0x{s:x}"),
        NodeKind::Str(s) => escape_sexpr_string(s),
        NodeKind::Symbol(s) => s.clone(),
        NodeKind::Keyword(k) => format!(":{k}"),
        NodeKind::List(items) => {
            let parts: Vec<String> = items.iter().map(render_node_snippet).collect();
            format!("({})", parts.join(" "))
        }
    }
}

fn verify_legacy_clauses_match_payload(
    schema: &str,
    payload: &str,
    visible_nodes: &[&Node],
) -> Result<(), LoweringError> {
    let relowered_text = match schema {
        CHT_LOWERING_SCHEMA => lower_legacy_cooling_cht_visible_clauses(payload)?,
        KITCHEN_LOWERING_SCHEMA => lower_legacy_kitchen_visible_clauses(payload)?,
        other => {
            return Err(LoweringError::new(
                "lifting-unknown-schema",
                format!("unsupported legacy schema `{other}`"),
            ));
        }
    };
    let expected_ast = fs_fsim::sexpr::parse(&relowered_text)
        .map_err(|e| LoweringError::new("lifting-relower-parse", format!("{e:?}")))?;
    let NodeKind::List(expected_items) = &expected_ast.kind else {
        return Err(LoweringError::new(
            "lifting-relower-parse",
            "re-lowered legacy AST is not a list",
        ));
    };
    let expected_clauses: Vec<&Node> = expected_items.iter().skip(2).collect();
    let max_len = visible_nodes.len().max(expected_clauses.len());
    for idx in 0..max_len {
        match (visible_nodes.get(idx), expected_clauses.get(idx)) {
            (Some(vis), Some(exp)) if vis.same_shape(exp) => continue,
            (Some(vis), Some(exp)) => {
                let clause_head = match &vis.kind {
                    NodeKind::List(xs) => xs
                        .first()
                        .and_then(|n| match &n.kind {
                            NodeKind::Symbol(s) => Some(s.as_str()),
                            _ => None,
                        })
                        .unwrap_or("clause"),
                    _ => "clause",
                };
                return Err(LoweringError::new(
                    "lifting-clause-payload-mismatch",
                    format!(
                        "legacy .fsim clause #{idx} (`{clause_head}`) differs from embedded `source-json` payload: visible=`{}` vs payload=`{}`; re-emit without `source-json` via `--emit-fsim` to edit clauses directly",
                        render_node_snippet(vis),
                        render_node_snippet(exp),
                    ),
                ));
            }
            (Some(vis), None) => {
                return Err(LoweringError::new(
                    "lifting-clause-payload-mismatch",
                    format!(
                        "legacy .fsim has extra visible clause #{idx} not present in `source-json` payload: visible=`{}`",
                        render_node_snippet(vis),
                    ),
                ));
            }
            (None, Some(exp)) => {
                return Err(LoweringError::new(
                    "lifting-clause-payload-mismatch",
                    format!(
                        "legacy .fsim is missing clause #{idx} required by `source-json` payload: payload=`{}`",
                        render_node_snippet(exp),
                    ),
                ));
            }
            (None, None) => unreachable!(),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Direct AST -> JSON lifting from visible clauses (bead .29.2 Step 2)
// ---------------------------------------------------------------------------

fn expect_symbol<'a>(node: &'a Node, ctx: &str) -> Result<&'a str, LoweringError> {
    match &node.kind {
        NodeKind::Symbol(s) => Ok(s.as_str()),
        _ => Err(LoweringError::new(
            "lifting-syntax",
            format!("{ctx}: expected symbol, got `{}`", render_node_snippet(node)),
        )),
    }
}

fn expect_str<'a>(node: &'a Node, ctx: &str) -> Result<&'a str, LoweringError> {
    match &node.kind {
        NodeKind::Str(s) => Ok(s.as_str()),
        _ => Err(LoweringError::new(
            "lifting-syntax",
            format!("{ctx}: expected string, got `{}`", render_node_snippet(node)),
        )),
    }
}

fn expect_number(node: &Node, ctx: &str) -> Result<JsonValue, LoweringError> {
    match &node.kind {
        NodeKind::Int(i) => Ok(JsonValue::Number {
            value: *i as f64,
            raw: i.to_string(),
        }),
        NodeKind::Float(f) if f.is_finite() => Ok(JsonValue::Number {
            value: *f,
            raw: format!("{f:?}"),
        }),
        _ => Err(LoweringError::new(
            "lifting-syntax",
            format!(
                "{ctx}: expected finite number, got `{}`",
                render_node_snippet(node)
            ),
        )),
    }
}

fn expect_qty_dims(node: &Node, expected: Dims, expected_unit: &str, ctx: &str) -> Result<f64, LoweringError> {
    match &node.kind {
        NodeKind::Qty { value, dims, .. } if value.is_finite() => {
            if *dims != expected {
                return Err(LoweringError::new(
                    "lifting-wrong-unit",
                    format!(
                        "{ctx}: expected `{expected_unit}` dimension, got `{}`",
                        render_node_snippet(node)
                    ),
                ));
            }
            Ok(*value)
        }
        _ => Err(LoweringError::new(
            "lifting-wrong-unit",
            format!(
                "{ctx}: expected unit-bearing `{expected_unit}` quantity, got `{}`",
                render_node_snippet(node)
            ),
        )),
    }
}

fn expect_length_triple(node: &Node, ctx: &str) -> Result<JsonValue, LoweringError> {
    let NodeKind::List(items) = &node.kind else {
        return Err(LoweringError::new(
            "lifting-syntax",
            format!("{ctx}: expected 3-length list `(x y z)`"),
        ));
    };
    if items.len() != 3 {
        return Err(LoweringError::new(
            "lifting-syntax",
            format!("{ctx}: expected 3 length elements, got {}", items.len()),
        ));
    }
    let mut vals = Vec::with_capacity(3);
    for (i, item) in items.iter().enumerate() {
        let v = expect_qty_dims(item, Length::DIMS, "m", &format!("{ctx}[{i}]"))?;
        vals.push(json_f64(v));
    }
    Ok(JsonValue::Array(vals))
}

fn json_f64(v: f64) -> JsonValue {
    JsonValue::Number {
        value: v,
        raw: format!("{v:?}"),
    }
}

fn sexpr_to_json(node: &Node, ctx: &str) -> Result<JsonValue, LoweringError> {
    match &node.kind {
        NodeKind::Symbol(s) if s == "null" => Ok(JsonValue::Null),
        NodeKind::Symbol(s) if s == "true" => Ok(JsonValue::Bool(true)),
        NodeKind::Symbol(s) if s == "false" => Ok(JsonValue::Bool(false)),
        NodeKind::Int(i) => Ok(JsonValue::Number {
            value: *i as f64,
            raw: i.to_string(),
        }),
        NodeKind::Float(f) if f.is_finite() => Ok(JsonValue::Number {
            value: *f,
            raw: format!("{f:?}"),
        }),
        NodeKind::Str(s) => Ok(JsonValue::Str(s.clone())),
        NodeKind::List(items) => {
            let Some(head_node) = items.first() else {
                return Err(LoweringError::new(
                    "lifting-syntax",
                    format!("{ctx}: empty S-expression list"),
                ));
            };
            let head = expect_symbol(head_node, ctx)?;
            match head {
                "list" => {
                    let mut out = Vec::with_capacity(items.len().saturating_sub(1));
                    for (idx, child) in items.iter().skip(1).enumerate() {
                        out.push(sexpr_to_json(child, &format!("{ctx}[{idx}]"))?);
                    }
                    Ok(JsonValue::Array(out))
                }
                "map" => {
                    let mut entries = Vec::with_capacity(items.len().saturating_sub(1));
                    for child in items.iter().skip(1) {
                        let NodeKind::List(pair) = &child.kind else {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!("{ctx}: expected `(\"key\" val)` pair inside `(map ...)`"),
                            ));
                        };
                        if pair.len() != 2 {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!("{ctx}: map entry must have 2 items, got {}", pair.len()),
                            ));
                        }
                        let k = expect_str(&pair[0], ctx)?.to_string();
                        let v = sexpr_to_json(&pair[1], &format!("{ctx}.{k}"))?;
                        entries.push((k, v));
                    }
                    Ok(JsonValue::Object(entries))
                }
                other => Err(LoweringError::new(
                    "lifting-syntax",
                    format!("{ctx}: unexpected value form `({other} ...)` (expected `list` or `map`)"),
                )),
            }
        }
        _ => Err(LoweringError::new(
            "lifting-syntax",
            format!("{ctx}: unsupported value atom `{}`", render_node_snippet(node)),
        )),
    }
}

fn parse_attr_clause(node: &Node, ctx: &str) -> Result<(String, JsonValue), LoweringError> {
    let NodeKind::List(items) = &node.kind else {
        return Err(LoweringError::new(
            "lifting-syntax",
            format!("{ctx}: expected `(attr \"key\" value)`"),
        ));
    };
    if items.len() != 3 || expect_symbol(&items[0], ctx)? != "attr" {
        return Err(LoweringError::new(
            "lifting-syntax",
            format!("{ctx}: expected `(attr \"key\" value)`, got `{}`", render_node_snippet(node)),
        ));
    }
    let k = expect_str(&items[1], ctx)?.to_string();
    let v = sexpr_to_json(&items[2], &format!("{ctx}.{k}"))?;
    Ok((k, v))
}

fn serialize_json_value(val: &JsonValue, out: &mut String) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Number { value, raw } => {
            if !raw.contains(['.', 'e', 'E']) && raw.parse::<i64>().is_ok() {
                out.push_str(raw);
            } else {
                let _ = write!(out, "{value:?}");
            }
        }
        JsonValue::Str(s) => push_json_string(out, s),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                serialize_json_value(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_string(out, k);
                out.push(':');
                serialize_json_value(v, out);
            }
            out.push('}');
        }
    }
}

fn lift_cooling_cht_from_clauses(clauses: &[Node]) -> Result<String, LoweringError> {
    let mut root_fields: Vec<(String, JsonValue)> = vec![(
        "schema".to_string(),
        JsonValue::Str(CHT_LOWERING_SCHEMA.to_string()),
    )];
    let mut materials_layout = "array".to_string();
    let mut materials_arr: Vec<JsonValue> = Vec::new();
    let mut materials_map: Vec<(String, JsonValue)> = Vec::new();
    let mut solids: Vec<JsonValue> = Vec::new();
    let mut components: Vec<JsonValue> = Vec::new();
    let mut sources: Vec<JsonValue> = Vec::new();
    let mut faces: Vec<(String, JsonValue)> = Vec::new();
    let mut extra_sections: Vec<(String, JsonValue)> = Vec::new();
    let mut saw_domain = false;

    for clause in clauses {
        let NodeKind::List(items) = &clause.kind else {
            return Err(LoweringError::new(
                "lifting-syntax",
                format!("expected clause list, got `{}`", render_node_snippet(clause)),
            ));
        };
        let Some(head_node) = items.first() else {
            return Err(LoweringError::new("lifting-syntax", "empty clause"));
        };
        let head = expect_symbol(head_node, "cooling-cht")?;
        match head {
            "provenance" => {
                let mut idx = 1usize;
                while idx < items.len() {
                    let NodeKind::Keyword(k) = &items[idx].kind else {
                        return Err(LoweringError::new(
                            "lifting-syntax",
                            format!(
                                "provenance: unexpected token `{}`",
                                render_node_snippet(&items[idx])
                            ),
                        ));
                    };
                    let val = items.get(idx + 1).ok_or_else(|| {
                        LoweringError::new(
                            "lifting-syntax",
                            format!("provenance: missing value for `:{k}`"),
                        )
                    })?;
                    match k.as_str() {
                        "schema" | "blake3" => {
                            let _ = expect_str(val, "provenance")?;
                        }
                        other => {
                            return Err(LoweringError::new(
                                "lifting-unknown-clause",
                                format!("provenance: unknown keyword `:{other}`"),
                            ));
                        }
                    }
                    idx += 2;
                }
            }
            "domain" => {
                saw_domain = true;
                let mut lx = None;
                let mut ly = None;
                let mut lz = None;
                let mut voxel = None;
                let mut fluid = None;
                let mut idx = 1usize;
                while idx < items.len() {
                    let NodeKind::Keyword(k) = &items[idx].kind else {
                        return Err(LoweringError::new(
                            "lifting-syntax",
                            format!("domain: expected keyword, got `{}`", render_node_snippet(&items[idx])),
                        ));
                    };
                    let val = items.get(idx + 1).ok_or_else(|| {
                        LoweringError::new("lifting-syntax", format!("domain: missing value for `:{k}`"))
                    })?;
                    match k.as_str() {
                        "lx" => lx = Some(expect_qty_dims(val, Length::DIMS, "m", "domain :lx")?),
                        "ly" => ly = Some(expect_qty_dims(val, Length::DIMS, "m", "domain :ly")?),
                        "lz" => lz = Some(expect_qty_dims(val, Length::DIMS, "m", "domain :lz")?),
                        "voxel" => voxel = Some(expect_qty_dims(val, Length::DIMS, "m", "domain :voxel")?),
                        "fluid" => fluid = Some(expect_str(val, "domain :fluid")?.to_string()),
                        other => {
                            return Err(LoweringError::new(
                                "lifting-unknown-clause",
                                format!("domain: unknown keyword `:{other}`"),
                            ));
                        }
                    }
                    idx += 2;
                }
                let (Some(lx), Some(ly), Some(lz), Some(voxel)) = (lx, ly, lz, voxel) else {
                    return Err(LoweringError::new(
                        "lifting-incomplete-domain",
                        "domain clause requires :lx, :ly, :lz, and :voxel",
                    ));
                };
                root_fields.push((
                    "size_m".to_string(),
                    JsonValue::Array(vec![json_f64(lx), json_f64(ly), json_f64(lz)]),
                ));
                root_fields.push(("voxel_m".to_string(), json_f64(voxel)));
                if let Some(fl) = fluid {
                    root_fields.push(("fluid".to_string(), JsonValue::Str(fl)));
                }
            }
            "grid-domain" => {
                saw_domain = true;
                let mut grid_axes: Vec<(String, JsonValue)> = Vec::new();
                let mut fluid = None;
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => {
                            let val = items.get(idx + 1).ok_or_else(|| {
                                LoweringError::new(
                                    "lifting-syntax",
                                    format!("grid-domain: missing value for `:{k}`"),
                                )
                            })?;
                            match k.as_str() {
                                "lx" | "ly" | "lz" => {
                                    let _ = expect_qty_dims(
                                        val,
                                        Length::DIMS,
                                        "m",
                                        &format!("grid-domain :{k}"),
                                    )?;
                                }
                                "fluid" => {
                                    fluid = Some(expect_str(val, "grid-domain :fluid")?.to_string())
                                }
                                other => {
                                    return Err(LoweringError::new(
                                        "lifting-unknown-clause",
                                        format!("grid-domain: unknown keyword `:{other}`"),
                                    ));
                                }
                            }
                            idx += 2;
                        }
                        NodeKind::List(ax) => {
                            if ax.len() != 3 || expect_symbol(&ax[0], "grid-domain")? != "axis" {
                                return Err(LoweringError::new(
                                    "lifting-syntax",
                                    "grid-domain: expected `(axis \"x|y|z\" (list ...))`",
                                ));
                            }
                            let axis_name = expect_str(&ax[1], "grid-domain axis")?.to_string();
                            let axis_val = sexpr_to_json(&ax[2], &format!("grid.{axis_name}"))?;
                            grid_axes.push((axis_name, axis_val));
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!(
                                    "grid-domain: unexpected token `{}`",
                                    render_node_snippet(&items[idx])
                                ),
                            ));
                        }
                    }
                }
                root_fields.push(("grid".to_string(), JsonValue::Object(grid_axes)));
                if let Some(fl) = fluid {
                    root_fields.push(("fluid".to_string(), JsonValue::Str(fl)));
                }
            }
            "materials-layout" => {
                if items.len() != 2 {
                    return Err(LoweringError::new(
                        "lifting-syntax",
                        "materials-layout expects one string argument (`\"array\"` or `\"object\"`)",
                    ));
                }
                materials_layout = expect_str(&items[1], "materials-layout")?.to_string();
            }
            "material" => {
                let mut map_key: Option<String> = None;
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => {
                            let val = items.get(idx + 1).ok_or_else(|| {
                                LoweringError::new(
                                    "lifting-syntax",
                                    format!("material: missing value for `:{k}`"),
                                )
                            })?;
                            match k.as_str() {
                                "name" => {
                                    let n = expect_str(val, "material :name")?.to_string();
                                    map_key = Some(n.clone());
                                    if materials_layout != "object" {
                                        entries.push(("name".to_string(), JsonValue::Str(n)));
                                    }
                                }
                                "k_w_m_k" => {
                                    entries.push((
                                        "conductivity_w_m_k".to_string(),
                                        expect_number(val, "material :k_w_m_k")?,
                                    ));
                                }
                                other => {
                                    return Err(LoweringError::new(
                                        "lifting-unknown-clause",
                                        format!("material: unknown keyword `:{other}`"),
                                    ));
                                }
                            }
                            idx += 2;
                        }
                        NodeKind::List(_) => {
                            entries.push(parse_attr_clause(&items[idx], "material")?);
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!(
                                    "material: unexpected token `{}`",
                                    render_node_snippet(&items[idx])
                                ),
                            ));
                        }
                    }
                }
                if materials_layout == "object" {
                    let key = map_key.ok_or_else(|| {
                        LoweringError::new(
                            "lifting-syntax",
                            "material in object layout requires `:name`",
                        )
                    })?;
                    materials_map.push((key, JsonValue::Object(entries)));
                } else {
                    materials_arr.push(JsonValue::Object(entries));
                }
            }
            "part" => {
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => match k.as_str() {
                            "id" => {
                                let _ = expect_number(
                                    items.get(idx + 1).ok_or_else(|| {
                                        LoweringError::new("lifting-syntax", "part: missing :id")
                                    })?,
                                    "part :id",
                                )?;
                                idx += 2;
                            }
                            "name" => {
                                let v = items.get(idx + 1).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "part: missing :name")
                                })?;
                                entries.push((
                                    "name".to_string(),
                                    JsonValue::Str(expect_str(v, "part :name")?.to_string()),
                                ));
                                idx += 2;
                            }
                            "material" => {
                                let v = items.get(idx + 1).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "part: missing :material")
                                })?;
                                entries.push((
                                    "material".to_string(),
                                    JsonValue::Str(expect_str(v, "part :material")?.to_string()),
                                ));
                                idx += 2;
                            }
                            "box" => {
                                let lo = items.get(idx + 1).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "part: :box needs min/max")
                                })?;
                                let hi = items.get(idx + 2).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "part: :box needs min/max")
                                })?;
                                entries.push(("min_m".to_string(), expect_length_triple(lo, "part :box min")?));
                                entries.push(("max_m".to_string(), expect_length_triple(hi, "part :box max")?));
                                idx += 3;
                            }
                            other => {
                                return Err(LoweringError::new(
                                    "lifting-unknown-clause",
                                    format!("part: unknown keyword `:{other}`"),
                                ));
                            }
                        },
                        NodeKind::List(_) => {
                            entries.push(parse_attr_clause(&items[idx], "part")?);
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!("part: unexpected token `{}`", render_node_snippet(&items[idx])),
                            ));
                        }
                    }
                }
                solids.push(JsonValue::Object(entries));
            }
            "component" => {
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => match k.as_str() {
                            "id" => {
                                let _ = expect_number(
                                    items.get(idx + 1).ok_or_else(|| {
                                        LoweringError::new("lifting-syntax", "component: missing :id")
                                    })?,
                                    "component :id",
                                )?;
                                idx += 2;
                            }
                            "name" => {
                                let v = items.get(idx + 1).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "component: missing :name")
                                })?;
                                entries.push((
                                    "name".to_string(),
                                    JsonValue::Str(expect_str(v, "component :name")?.to_string()),
                                ));
                                idx += 2;
                            }
                            "box" => {
                                let lo = items.get(idx + 1).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "component: :box needs min/max")
                                })?;
                                let hi = items.get(idx + 2).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "component: :box needs min/max")
                                })?;
                                entries.push(("min_m".to_string(), expect_length_triple(lo, "component :box min")?));
                                entries.push(("max_m".to_string(), expect_length_triple(hi, "component :box max")?));
                                idx += 3;
                            }
                            "power" => {
                                let v = items.get(idx + 1).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "component: missing :power")
                                })?;
                                let w = expect_qty_dims(v, Power::DIMS, "W", "component :power")?;
                                entries.push(("power_w".to_string(), json_f64(w)));
                                idx += 2;
                            }
                            other => {
                                return Err(LoweringError::new(
                                    "lifting-unknown-clause",
                                    format!("component: unknown keyword `:{other}`"),
                                ));
                            }
                        },
                        NodeKind::List(_) => {
                            entries.push(parse_attr_clause(&items[idx], "component")?);
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!(
                                    "component: unexpected token `{}`",
                                    render_node_snippet(&items[idx])
                                ),
                            ));
                        }
                    }
                }
                components.push(JsonValue::Object(entries));
            }
            "heat-source" => {
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => match k.as_str() {
                            "id" => {
                                let _ = expect_number(
                                    items.get(idx + 1).ok_or_else(|| {
                                        LoweringError::new("lifting-syntax", "heat-source: missing :id")
                                    })?,
                                    "heat-source :id",
                                )?;
                                idx += 2;
                            }
                            "name" => {
                                let v = items.get(idx + 1).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "heat-source: missing :name")
                                })?;
                                entries.push((
                                    "name".to_string(),
                                    JsonValue::Str(expect_str(v, "heat-source :name")?.to_string()),
                                ));
                                idx += 2;
                            }
                            "power" => {
                                let v = items.get(idx + 1).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "heat-source: missing :power")
                                })?;
                                let w = expect_qty_dims(v, Power::DIMS, "W", "heat-source :power")?;
                                entries.push(("power_w".to_string(), json_f64(w)));
                                idx += 2;
                            }
                            "box" => {
                                let lo = items.get(idx + 1).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "heat-source: :box needs min/max")
                                })?;
                                let hi = items.get(idx + 2).ok_or_else(|| {
                                    LoweringError::new("lifting-syntax", "heat-source: :box needs min/max")
                                })?;
                                entries.push(("min_m".to_string(), expect_length_triple(lo, "heat-source :box min")?));
                                entries.push(("max_m".to_string(), expect_length_triple(hi, "heat-source :box max")?));
                                idx += 3;
                            }
                            other => {
                                return Err(LoweringError::new(
                                    "lifting-unknown-clause",
                                    format!("heat-source: unknown keyword `:{other}`"),
                                ));
                            }
                        },
                        NodeKind::List(_) => {
                            entries.push(parse_attr_clause(&items[idx], "heat-source")?);
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!(
                                    "heat-source: unexpected token `{}`",
                                    render_node_snippet(&items[idx])
                                ),
                            ));
                        }
                    }
                }
                sources.push(JsonValue::Object(entries));
            }
            "boundary" => {
                let mut face_name: Option<String> = None;
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => {
                            let val = items.get(idx + 1).ok_or_else(|| {
                                LoweringError::new(
                                    "lifting-syntax",
                                    format!("boundary: missing value for `:{k}`"),
                                )
                            })?;
                            match k.as_str() {
                                "face" => {
                                    face_name = Some(expect_str(val, "boundary :face")?.to_string())
                                }
                                "type" => entries.push((
                                    "type".to_string(),
                                    JsonValue::Str(expect_str(val, "boundary :type")?.to_string()),
                                )),
                                "kind" => entries.push((
                                    "kind".to_string(),
                                    JsonValue::Str(expect_str(val, "boundary :kind")?.to_string()),
                                )),
                                other => {
                                    return Err(LoweringError::new(
                                        "lifting-unknown-clause",
                                        format!("boundary: unknown keyword `:{other}`"),
                                    ));
                                }
                            }
                            idx += 2;
                        }
                        NodeKind::List(_) => {
                            entries.push(parse_attr_clause(&items[idx], "boundary")?);
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!(
                                    "boundary: unexpected token `{}`",
                                    render_node_snippet(&items[idx])
                                ),
                            ));
                        }
                    }
                }
                let fname = face_name.ok_or_else(|| {
                    LoweringError::new("lifting-syntax", "boundary clause missing `:face`")
                })?;
                faces.push((fname, JsonValue::Object(entries)));
            }
            "section" => {
                if items.len() != 3 {
                    return Err(LoweringError::new(
                        "lifting-syntax",
                        "section clause requires `(section \"key\" value)`",
                    ));
                }
                let key = expect_str(&items[1], "section")?.to_string();
                let val = sexpr_to_json(&items[2], &format!("section.{key}"))?;
                extra_sections.push((key, val));
            }
            other => {
                return Err(LoweringError::new(
                    "lifting-unknown-clause",
                    format!("unknown cooling-cht `.fsim` clause `({other} ...)`"),
                ));
            }
        }
    }

    if !saw_domain {
        return Err(LoweringError::new(
            "lifting-incomplete-domain",
            "cooling-cht `.fsim` missing `(domain ...)` or `(grid-domain ...)` clause",
        ));
    }
    if materials_layout == "object" {
        if !materials_map.is_empty() {
            root_fields.push(("materials".to_string(), JsonValue::Object(materials_map)));
        }
    } else if !materials_arr.is_empty() {
        root_fields.push(("materials".to_string(), JsonValue::Array(materials_arr)));
    }
    if !solids.is_empty() {
        root_fields.push(("solids".to_string(), JsonValue::Array(solids)));
    }
    if !components.is_empty() {
        root_fields.push(("components".to_string(), JsonValue::Array(components)));
    }
    if !sources.is_empty() {
        root_fields.push(("sources".to_string(), JsonValue::Array(sources)));
    }
    if !faces.is_empty() {
        root_fields.push(("faces".to_string(), JsonValue::Object(faces)));
    }
    root_fields.extend(extra_sections);

    let mut out = String::new();
    serialize_json_value(&JsonValue::Object(root_fields), &mut out);
    Ok(out)
}

fn lift_kitchen_run_from_clauses(clauses: &[Node]) -> Result<String, LoweringError> {
    let mut root_fields: Vec<(String, JsonValue)> = vec![(
        "schema".to_string(),
        JsonValue::Str(KITCHEN_LOWERING_SCHEMA.to_string()),
    )];
    let mut asm_fields: Vec<(String, JsonValue)> = Vec::new();
    let mut fixtures: Vec<JsonValue> = Vec::new();
    let mut circuits: Vec<JsonValue> = Vec::new();
    let mut hoods: Vec<JsonValue> = Vec::new();
    let mut asm_sections: Vec<(String, JsonValue)> = Vec::new();
    let mut top_sections: Vec<(String, JsonValue)> = Vec::new();

    for clause in clauses {
        let NodeKind::List(items) = &clause.kind else {
            return Err(LoweringError::new(
                "lifting-syntax",
                format!("expected clause list, got `{}`", render_node_snippet(clause)),
            ));
        };
        let Some(head_node) = items.first() else {
            return Err(LoweringError::new("lifting-syntax", "empty clause"));
        };
        let head = expect_symbol(head_node, "kitchen-run")?;
        match head {
            "provenance" => {
                let mut name: Option<String> = None;
                let mut name_key = "name".to_string();
                let mut idx = 1usize;
                while idx + 1 < items.len() {
                    if let NodeKind::Keyword(k) = &items[idx].kind {
                        match k.as_str() {
                            "name" => name = Some(expect_str(&items[idx + 1], "provenance :name")?.to_string()),
                            "name-key" => name_key = expect_str(&items[idx + 1], "provenance :name-key")?.to_string(),
                            "schema" | "blake3" => {}
                            other => {
                                return Err(LoweringError::new(
                                    "lifting-unknown-clause",
                                    format!("provenance: unknown keyword `:{other}`"),
                                ));
                            }
                        }
                        idx += 2;
                    } else {
                        return Err(LoweringError::new(
                            "lifting-syntax",
                            "provenance: expected keyword-value pairs",
                        ));
                    }
                }
                if let Some(n) = name {
                    asm_fields.push((name_key, JsonValue::Str(n)));
                }
            }
            "room" => {
                let mut room_key = "room".to_string();
                let mut height_key = "height_mm".to_string();
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                let mut height_val: Option<f64> = None;
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => {
                            let val = items.get(idx + 1).ok_or_else(|| {
                                LoweringError::new(
                                    "lifting-syntax",
                                    format!("room: missing value for `:{k}`"),
                                )
                            })?;
                            match k.as_str() {
                                "key" => room_key = expect_str(val, "room :key")?.to_string(),
                                "height-key" => {
                                    height_key = expect_str(val, "room :height-key")?.to_string()
                                }
                                "width" => {
                                    let m = expect_qty_dims(val, Length::DIMS, "m", "room :width")?;
                                    entries.push(("width_mm".to_string(), json_f64(m * 1000.0)));
                                }
                                "depth" => {
                                    let m = expect_qty_dims(val, Length::DIMS, "m", "room :depth")?;
                                    entries.push(("depth_mm".to_string(), json_f64(m * 1000.0)));
                                }
                                "height" => {
                                    let m = expect_qty_dims(val, Length::DIMS, "m", "room :height")?;
                                    height_val = Some(m * 1000.0);
                                }
                                other => {
                                    return Err(LoweringError::new(
                                        "lifting-unknown-clause",
                                        format!("room: unknown keyword `:{other}`"),
                                    ));
                                }
                            }
                            idx += 2;
                        }
                        NodeKind::List(_) => {
                            entries.push(parse_attr_clause(&items[idx], "room")?);
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!("room: unexpected token `{}`", render_node_snippet(&items[idx])),
                            ));
                        }
                    }
                }
                if let Some(h) = height_val {
                    entries.push((height_key, json_f64(h)));
                }
                asm_fields.push((room_key, JsonValue::Object(entries)));
            }
            "fixture" => {
                let mut id_val: Option<String> = None;
                let mut id_key = "id".to_string();
                let mut arch_val: Option<String> = None;
                let mut arch_key = "archetype".to_string();
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => {
                            let val = items.get(idx + 1).ok_or_else(|| {
                                LoweringError::new(
                                    "lifting-syntax",
                                    format!("fixture: missing value for `:{k}`"),
                                )
                            })?;
                            match k.as_str() {
                                "index" => {
                                    let _ = expect_number(val, "fixture :index")?;
                                }
                                "id" => id_val = Some(expect_str(val, "fixture :id")?.to_string()),
                                "id-key" => id_key = expect_str(val, "fixture :id-key")?.to_string(),
                                "archetype" => {
                                    arch_val =
                                        Some(expect_str(val, "fixture :archetype")?.to_string())
                                }
                                "archetype-key" => {
                                    arch_key =
                                        expect_str(val, "fixture :archetype-key")?.to_string()
                                }
                                other => {
                                    return Err(LoweringError::new(
                                        "lifting-unknown-clause",
                                        format!("fixture: unknown keyword `:{other}`"),
                                    ));
                                }
                            }
                            idx += 2;
                        }
                        NodeKind::List(_) => {
                            entries.push(parse_attr_clause(&items[idx], "fixture")?);
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!(
                                    "fixture: unexpected token `{}`",
                                    render_node_snippet(&items[idx])
                                ),
                            ));
                        }
                    }
                }
                let mut obj = Vec::new();
                if let Some(id) = id_val {
                    obj.push((id_key, JsonValue::Str(id)));
                }
                if let Some(a) = arch_val {
                    obj.push((arch_key, JsonValue::Str(a)));
                }
                obj.extend(entries);
                fixtures.push(JsonValue::Object(obj));
            }
            "electrical-circuit" => {
                let mut id_val: Option<String> = None;
                let mut id_key = "id".to_string();
                let mut volts: Option<f64> = None;
                let mut amps: Option<f64> = None;
                let mut breaker_key = "breaker_amps".to_string();
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => {
                            let val = items.get(idx + 1).ok_or_else(|| {
                                LoweringError::new(
                                    "lifting-syntax",
                                    format!("electrical-circuit: missing value for `:{k}`"),
                                )
                            })?;
                            match k.as_str() {
                                "index" => {
                                    let _ = expect_number(val, "electrical-circuit :index")?;
                                }
                                "id" => {
                                    id_val = Some(
                                        expect_str(val, "electrical-circuit :id")?.to_string(),
                                    )
                                }
                                "id-key" => {
                                    id_key = expect_str(val, "electrical-circuit :id-key")?.to_string()
                                }
                                "voltage" => {
                                    volts = Some(expect_qty_dims(
                                        val,
                                        Voltage::DIMS,
                                        "V",
                                        "electrical-circuit :voltage",
                                    )?)
                                }
                                "breaker" => {
                                    amps = Some(expect_qty_dims(
                                        val,
                                        Current::DIMS,
                                        "A",
                                        "electrical-circuit :breaker",
                                    )?)
                                }
                                "breaker-key" => {
                                    breaker_key =
                                        expect_str(val, "electrical-circuit :breaker-key")?.to_string()
                                }
                                other => {
                                    return Err(LoweringError::new(
                                        "lifting-unknown-clause",
                                        format!("electrical-circuit: unknown keyword `:{other}`"),
                                    ));
                                }
                            }
                            idx += 2;
                        }
                        NodeKind::List(_) => {
                            entries.push(parse_attr_clause(&items[idx], "electrical-circuit")?);
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!(
                                    "electrical-circuit: unexpected token `{}`",
                                    render_node_snippet(&items[idx])
                                ),
                            ));
                        }
                    }
                }
                let mut obj = Vec::new();
                if let Some(id) = id_val {
                    obj.push((id_key, JsonValue::Str(id)));
                }
                if let Some(v) = volts {
                    obj.push(("voltage_v".to_string(), json_f64(v)));
                }
                if let Some(a) = amps {
                    obj.push((breaker_key, json_f64(a)));
                }
                obj.extend(entries);
                circuits.push(JsonValue::Object(obj));
            }
            "exhaust-hood" => {
                let mut id_val: Option<String> = None;
                let mut id_key = "id".to_string();
                let mut entries: Vec<(String, JsonValue)> = Vec::new();
                let mut idx = 1usize;
                while idx < items.len() {
                    match &items[idx].kind {
                        NodeKind::Keyword(k) => {
                            let val = items.get(idx + 1).ok_or_else(|| {
                                LoweringError::new(
                                    "lifting-syntax",
                                    format!("exhaust-hood: missing value for `:{k}`"),
                                )
                            })?;
                            match k.as_str() {
                                "index" => {
                                    let _ = expect_number(val, "exhaust-hood :index")?;
                                }
                                "id" => {
                                    id_val =
                                        Some(expect_str(val, "exhaust-hood :id")?.to_string())
                                }
                                "id-key" => {
                                    id_key =
                                        expect_str(val, "exhaust-hood :id-key")?.to_string()
                                }
                                other => {
                                    return Err(LoweringError::new(
                                        "lifting-unknown-clause",
                                        format!("exhaust-hood: unknown keyword `:{other}`"),
                                    ));
                                }
                            }
                            idx += 2;
                        }
                        NodeKind::List(_) => {
                            entries.push(parse_attr_clause(&items[idx], "exhaust-hood")?);
                            idx += 1;
                        }
                        _ => {
                            return Err(LoweringError::new(
                                "lifting-syntax",
                                format!(
                                    "exhaust-hood: unexpected token `{}`",
                                    render_node_snippet(&items[idx])
                                ),
                            ));
                        }
                    }
                }
                let mut obj = Vec::new();
                if let Some(id) = id_val {
                    obj.push((id_key, JsonValue::Str(id)));
                }
                obj.extend(entries);
                hoods.push(JsonValue::Object(obj));
            }
            "assembly-section" => {
                if items.len() != 3 {
                    return Err(LoweringError::new(
                        "lifting-syntax",
                        "assembly-section requires `(assembly-section \"key\" value)`",
                    ));
                }
                let k = expect_str(&items[1], "assembly-section")?.to_string();
                let v = sexpr_to_json(&items[2], &format!("assembly.{k}"))?;
                asm_sections.push((k, v));
            }
            "section" => {
                if items.len() != 3 {
                    return Err(LoweringError::new(
                        "lifting-syntax",
                        "section requires `(section \"key\" value)`",
                    ));
                }
                let k = expect_str(&items[1], "section")?.to_string();
                let v = sexpr_to_json(&items[2], &format!("section.{k}"))?;
                top_sections.push((k, v));
            }
            other => {
                return Err(LoweringError::new(
                    "lifting-unknown-clause",
                    format!("unknown kitchen-run `.fsim` clause `({other} ...)`"),
                ));
            }
        }
    }

    if !fixtures.is_empty() {
        asm_fields.push(("fixtures".to_string(), JsonValue::Array(fixtures)));
    }
    if !circuits.is_empty() {
        asm_fields.push(("circuits".to_string(), JsonValue::Array(circuits)));
    }
    if !hoods.is_empty() {
        asm_fields.push(("hoods".to_string(), JsonValue::Array(hoods)));
    }
    asm_fields.extend(asm_sections);
    root_fields.push(("assembly".to_string(), JsonValue::Object(asm_fields)));
    root_fields.extend(top_sections);

    let mut out = String::new();
    serialize_json_value(&JsonValue::Object(root_fields), &mut out);
    Ok(out)
}

/// Lift a lowered `.fsim` document back to its canonical JSON source.
///
/// - For newly emitted payload-free `.fsim` documents, parses EVERY visible
///   clause directly into JSON so editing any visible parameter changes the
///   solved result (bead `frankensim-rc-1109-root-3gc12.29.2`, Step 2).
/// - For legacy `.fsim` documents still carrying `(source-json :schema ...
///   :blake3 ... :payload ...)`, verifies the BLAKE3 digest AND re-lowers the
///   payload to verify every visible clause matches; any edited visible clause
///   is refused fail-closed with `lifting-clause-payload-mismatch` naming the
///   first differing clause and both values (Step 1).
pub fn lift_fsim_to_json(fsim_text: &str) -> Result<(String, String), LoweringError> {
    let ast = fs_fsim::sexpr::parse(fsim_text)
        .map_err(|e| LoweringError::new("lifting-fsim-parse", format!("{e:?}")))?;
    let NodeKind::List(items) = &ast.kind else {
        return Err(LoweringError::new(
            "lifting-not-list",
            "top-level .fsim form must be `(assembly ...)`",
        ));
    };
    if items.len() < 3
        || !matches!(&items[0].kind, NodeKind::Symbol(s) if s == "assembly")
    {
        return Err(LoweringError::new(
            "lifting-not-assembly",
            "top-level .fsim form must be `(assembly <name> <clauses>...)`",
        ));
    }

    // Check whether a legacy `(source-json ...)` clause is present.
    let mut legacy_clause: Option<&[Node]> = None;
    let mut visible_non_legacy: Vec<&Node> = Vec::new();
    let mut provenance_schema: Option<String> = None;

    for child in items.iter().skip(2) {
        if let NodeKind::List(clause) = &child.kind
            && let Some(Node {
                kind: NodeKind::Symbol(head),
                ..
            }) = clause.first()
        {
            if head == "source-json" {
                legacy_clause = Some(clause.as_slice());
                continue;
            }
            if head == "provenance" {
                let mut idx = 1usize;
                while idx + 1 < clause.len() {
                    if let (NodeKind::Keyword(k), NodeKind::Str(v)) =
                        (&clause[idx].kind, &clause[idx + 1].kind)
                        && k == "schema"
                    {
                        provenance_schema = Some(v.clone());
                    }
                    idx += 2;
                }
            }
        }
        visible_non_legacy.push(child);
    }

    if let Some(clause) = legacy_clause {
        let mut schema: Option<String> = None;
        let mut expected_digest: Option<String> = None;
        let mut payload: Option<String> = None;
        let mut idx = 1usize;
        while idx + 1 < clause.len() {
            if let (NodeKind::Keyword(key), NodeKind::Str(val)) =
                (&clause[idx].kind, &clause[idx + 1].kind)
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
        JsonValue::parse(&payload)
            .map_err(|e| LoweringError::new("lifting-json-parse", e.to_string()))?;
        verify_legacy_clauses_match_payload(&schema, &payload, &visible_non_legacy)?;
        return Ok((schema, payload));
    }

    // Step 2: payload-free direct lifting from visible clauses.
    let schema = provenance_schema.ok_or_else(|| {
        LoweringError::new(
            "lifting-missing-schema",
            "missing `(provenance :schema \"...\")` clause in `.fsim` assembly",
        )
    })?;
    let json = match schema.as_str() {
        CHT_LOWERING_SCHEMA => lift_cooling_cht_from_clauses(&items[2..])?,
        KITCHEN_LOWERING_SCHEMA => lift_kitchen_run_from_clauses(&items[2..])?,
        other => {
            return Err(LoweringError::new(
                "lifting-unknown-schema",
                format!("unsupported `.fsim` lowering schema `{other}`"),
            ));
        }
    };
    // Confirm the reconstructed JSON parses cleanly.
    JsonValue::parse(&json)
        .map_err(|e| LoweringError::new("lifting-json-parse", e.to_string()))?;
    Ok((schema, json))
}
