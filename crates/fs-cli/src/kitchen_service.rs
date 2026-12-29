//! Native CLI command `frankensim [--json] kitchen-service <request.json> <wiring.json> <out_dir>`
//! (bead `frankensim-jm0o9.4.6`).
//!
//! Reads the electrical circuits and fixtures of a `kitchen-run` request
//! (`frankensim.kitchen_run_request.v1`), combines them with the utility/feeder/neutral/branch
//! wiring impedances declared in `<wiring.json>`, solves each panel through
//! [`crate::kitchen_electrical::solve_kitchen_service`] (backed by `fs-acnet`) both with every
//! circuit energized at rated power and with each circuit energized alone, and writes:
//! - `kitchen_service.json`: per-panel voltage unbalance and bolted fault currents, plus every
//!   circuit's all-on and alone terminal RMS voltages, powers, and leg currents;
//! - `request_at_terminal_voltage.json`: the input `kitchen-run` request with each modelled
//!   appliance's `supply_v` updated to its everything-on terminal RMS voltage, ready for
//!   `frankensim kitchen-run`.
//!
//! Scope boundary (`no_claim`): steady 60 or 50 Hz sinusoidal phasors only; "everything on at
//! rated power" is the worst case, not a load schedule; compressors and induction coils are
//! modelled as constant power with no starting current.
//!
//! Native only: this file is outside `apps/kitchen-lab/engine-run`'s included browser modules,
//! so it adds zero bytes to the browser WASM bundle.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use fs_acnet::{NonlinearStage, Rotation};
use fs_blake3::hash_bytes;
use fs_math::c64::C64;
use fs_scenario::kitchen::{
    ElectricalCircuitSpec, ElectricalPhase, FixtureInstance, HeatingSourceKind, JsonValue,
    parse_canonical_json, write_canonical_json,
};

use crate::cli_output::figure;
use crate::json_read::JsonValue as Written;
use crate::kitchen_appliance::with_cx;

use crate::kitchen_electrical::{
    ELECTRICAL_SERVICE_BASIS, KitchenElectricalLoad, KitchenPhaseConnection, KitchenServiceReport,
    KitchenServiceSpec, Phase, default_nonlinear_controls, solve_kitchen_service,
};
use crate::kitchen_ops::{req, str_in};
use crate::kitchen_run::{
    KITCHEN_RUN_AUTHORITY, KITCHEN_RUN_REQUEST_SCHEMA, field, num, num_in, obj_of, object,
    opt_num_in, read_bounded_utf8, strings, text,
};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};

/// Schema of `<wiring.json>` read by `kitchen-service`.
pub const KITCHEN_SERVICE_WIRING_SCHEMA: &str = "frankensim-kitchen-service-wiring-v1";
/// Schema of `kitchen_service.json` written by `kitchen-service`.
pub const KITCHEN_SERVICE_REPORT_SCHEMA: &str = "frankensim-kitchen-service-report-v1";
/// Report filename written inside `<out_dir>`.
pub const KITCHEN_SERVICE_FILE: &str = "kitchen_service.json";
/// Updated `kitchen-run` request filename written inside `<out_dir>`.
pub const KITCHEN_SERVICE_REQUEST_FILE: &str = "request_at_terminal_voltage.json";

const KITCHEN_SERVICE_USAGE: &str =
    "frankensim [--json] kitchen-service <request.json> <wiring.json> <out_dir>";
const KITCHEN_SERVICE_NO_CLAIM: &str = "Steady 60 or 50 Hz phasors only; everything on at rated \
    power is the worst case, not a load schedule; compressors and induction coils are constant \
    power with no starting current; does not model harmonics, waveform distortion, flicker, power \
    quality, or protective-device time-current coordination";

/// The most circuits that the text output lists; the report file has all of them.
const MOST_CIRCUITS: usize = 8;

/// `sqrt(3)` in IEEE-754 binary64.
const SQRT_3: f64 = 1.732_050_807_568_877_2;
/// Relative tolerance between a circuit's declared nominal `voltage_v` and its panel's
/// line-to-line or line-to-neutral source voltage (admits 120 V on 208Y/120 V where
/// `208 / sqrt(3) = 120.089 V` and 277 V on 480Y/277 V where `480 / sqrt(3) = 277.128 V`).
const NOMINAL_VOLTAGE_MATCH_TOL: f64 = 0.02;
/// Deterministic stream seed for `fs-acnet` execution contexts.
const SERVICE_SEED: u64 = 0x5E47_1CE1;

/// Solved `kitchen-service` outputs ready for serialization or programmatic inspection.
#[derive(Debug, Clone)]
pub struct KitchenServiceCliOutput {
    /// Canonical JSON report (`kitchen_service.json`).
    pub report: JsonValue,
    /// Input `kitchen-run` request with each modelled appliance's `supply_v` updated to its
    /// everything-on terminal RMS voltage (`request_at_terminal_voltage.json`).
    pub updated_request: JsonValue,
    /// Number of modelled appliance `supply_v` entries updated.
    pub updated_count: usize,
    /// Number of electrical panels solved.
    pub panel_count: usize,
    /// Number of branch circuits solved across all panels.
    pub circuit_count: usize,
}

#[derive(Debug, Clone)]
struct CircuitWiringSpec {
    circuit_id: String,
    connection: KitchenPhaseConnection,
    connection_label: &'static str,
    branch_z_ohm: C64,
    power_factor: Option<f64>,
}

#[derive(Debug, Clone)]
struct PanelWiringSpec {
    panel_id: String,
    frequency_hz: f64,
    rotation: Rotation,
    source_v_ll_v: f64,
    source_z_ohm: C64,
    feeder_z_ohm: C64,
    neutral_z_ohm: C64,
    circuits: Vec<CircuitWiringSpec>,
}

#[derive(Debug, Clone)]
struct SolvedCircuit {
    circuit_id: String,
    panel_id: String,
    connection_label: &'static str,
    phases: u8,
    nominal_v: f64,
    source_v: f64,
    rated_w: f64,
    reactive_var: f64,
    zip_p: [f64; 3],
    fixtures: Vec<String>,
    voltage_all_on_v: f64,
    voltage_alone_v: f64,
    leg_voltages_all_on_v: Vec<f64>,
    leg_voltages_alone_v: Vec<f64>,
    real_power_all_on_w: f64,
    reactive_power_all_on_var: f64,
    max_leg_current_all_on_a: f64,
    real_power_alone_w: f64,
    max_leg_current_alone_a: f64,
}

#[derive(Debug, Clone)]
struct UpdatedModelEntry {
    fixture_id: String,
    circuit_id: String,
    path: String,
    previous_supply_v: f64,
    terminal_supply_v: f64,
}

fn only(m: &BTreeMap<String, JsonValue>, allowed: &[&str], path: &str) -> Result<(), String> {
    match m.keys().find(|k| !allowed.contains(&k.as_str())) {
        Some(k) => Err(format!(
            "{path}.{k} is not read here (allowed: {})",
            allowed.join(", ")
        )),
        None => Ok(()),
    }
}

fn parse_impedance(v: &JsonValue, path: &str, allow_zero: bool) -> Result<C64, String> {
    let m = obj_of(v, path)?;
    only(m, &["r", "x"], path)?;
    let r = num_in(m, "r", path, 0.0, 1.0e4)?;
    let x = num_in(m, "x", path, -1.0e4, 1.0e4)?;
    let z = C64::new(r, x);
    if !allow_zero && z == C64::ZERO {
        return Err(format!("{path} must be nonzero"));
    }
    Ok(z)
}

fn parse_rotation(m: &BTreeMap<String, JsonValue>, path: &str) -> Result<Rotation, String> {
    match str_in(m, "rotation", path)? {
        "abc" | "ABC" => Ok(Rotation::Abc),
        "acb" | "ACB" => Ok(Rotation::Acb),
        other => Err(format!(
            "{path}.rotation {other:?} must be \"abc\" or \"acb\""
        )),
    }
}

fn rotation_label(r: Rotation) -> &'static str {
    match r {
        Rotation::Abc => "abc",
        Rotation::Acb => "acb",
    }
}

fn parse_frequency_hz(m: &BTreeMap<String, JsonValue>, path: &str) -> Result<f64, String> {
    let f = num_in(m, "frequency_hz", path, 50.0, 60.0)?;
    if (f - 50.0).abs() <= 1.0e-9 {
        Ok(50.0)
    } else if (f - 60.0).abs() <= 1.0e-9 {
        Ok(60.0)
    } else {
        Err(format!(
            "{path}.frequency_hz must be 50 or 60 Hz (steady 50/60 Hz phasors only), got {f}"
        ))
    }
}

fn parse_connection(
    raw: &str,
    circuit_id: &str,
    path: &str,
) -> Result<(KitchenPhaseConnection, &'static str), String> {
    match raw {
        "3ph-delta" | "three-phase-delta" => {
            Ok((KitchenPhaseConnection::ThreePhaseDelta, "3ph-delta"))
        }
        "3ph-wye" | "three-phase-wye" => Ok((KitchenPhaseConnection::ThreePhaseWye, "3ph-wye")),
        "ll-ab" | "ab" => Ok((
            KitchenPhaseConnection::LineToLine {
                line_a: Phase::A,
                line_b: Phase::B,
            },
            "ll-ab",
        )),
        "ll-bc" | "bc" => Ok((
            KitchenPhaseConnection::LineToLine {
                line_a: Phase::B,
                line_b: Phase::C,
            },
            "ll-bc",
        )),
        "ll-ca" | "ca" => Ok((
            KitchenPhaseConnection::LineToLine {
                line_a: Phase::C,
                line_b: Phase::A,
            },
            "ll-ca",
        )),
        "ln-a" | "an" => Ok((
            KitchenPhaseConnection::LineToNeutral { phase: Phase::A },
            "ln-a",
        )),
        "ln-b" | "bn" => Ok((
            KitchenPhaseConnection::LineToNeutral { phase: Phase::B },
            "ln-b",
        )),
        "ln-c" | "cn" => Ok((
            KitchenPhaseConnection::LineToNeutral { phase: Phase::C },
            "ln-c",
        )),
        other => Err(format!(
            "{path}: circuit {circuit_id:?} connection {other:?} must be one of \
             3ph-delta, 3ph-wye, ll-ab, ll-bc, ll-ca, ln-a, ln-b, ln-c"
        )),
    }
}

fn parse_panel_circuits(v: &JsonValue, path: &str) -> Result<Vec<CircuitWiringSpec>, String> {
    let JsonValue::Array(items) = v else {
        return Err(format!("{path} must be an array of circuit wiring entries"));
    };
    if items.is_empty() {
        return Err(format!("{path} must declare at least one circuit"));
    }
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let cp = format!("{path}[{idx}]");
        let m = obj_of(item, &cp)?;
        only(
            m,
            &["circuit_id", "connection", "branch_z_ohm", "power_factor"],
            &cp,
        )?;
        let circuit_id = str_in(m, "circuit_id", &cp)?.trim().to_owned();
        if circuit_id.is_empty() {
            return Err(format!("{cp}.circuit_id must be non-empty"));
        }
        let conn_str = str_in(m, "connection", &cp)?;
        let (connection, connection_label) = parse_connection(conn_str, &circuit_id, &cp)?;
        let branch_z_ohm = parse_impedance(
            req(m, "branch_z_ohm", &cp)?,
            &format!("{cp}.branch_z_ohm"),
            true,
        )?;
        let power_factor = opt_num_in(m, "power_factor", &cp, 0.1, 1.0)?;
        out.push(CircuitWiringSpec {
            circuit_id,
            connection,
            connection_label,
            branch_z_ohm,
            power_factor,
        });
    }
    Ok(out)
}

fn parse_panel_object(
    m: &BTreeMap<String, JsonValue>,
    path: &str,
    default_id: Option<&str>,
) -> Result<PanelWiringSpec, String> {
    let allowed = if default_id.is_some() {
        &[
            "schema",
            "panel_id",
            "frequency_hz",
            "rotation",
            "source_v_ll_v",
            "source_z_ohm",
            "feeder_z_ohm",
            "neutral_z_ohm",
            "circuits",
        ][..]
    } else {
        &[
            "panel_id",
            "frequency_hz",
            "rotation",
            "source_v_ll_v",
            "source_z_ohm",
            "feeder_z_ohm",
            "neutral_z_ohm",
            "circuits",
        ][..]
    };
    only(m, allowed, path)?;
    let panel_id = match field(m, "panel_id") {
        Some(JsonValue::String(s)) if !s.trim().is_empty() => s.trim().to_owned(),
        Some(_) => return Err(format!("{path}.panel_id must be a non-empty string")),
        None => match default_id {
            Some(id) => id.to_owned(),
            None => return Err(format!("{path}.panel_id is required")),
        },
    };
    let frequency_hz = parse_frequency_hz(m, path)?;
    let rotation = parse_rotation(m, path)?;
    let source_v_ll_v = num_in(m, "source_v_ll_v", path, 100.0, 1_000.0)?;
    let source_z_ohm = parse_impedance(
        req(m, "source_z_ohm", path)?,
        &format!("{path}.source_z_ohm"),
        false,
    )?;
    let feeder_z_ohm = parse_impedance(
        req(m, "feeder_z_ohm", path)?,
        &format!("{path}.feeder_z_ohm"),
        true,
    )?;
    let neutral_z_ohm = parse_impedance(
        req(m, "neutral_z_ohm", path)?,
        &format!("{path}.neutral_z_ohm"),
        true,
    )?;
    let circuits = parse_panel_circuits(req(m, "circuits", path)?, &format!("{path}.circuits"))?;
    Ok(PanelWiringSpec {
        panel_id,
        frequency_hz,
        rotation,
        source_v_ll_v,
        source_z_ohm,
        feeder_z_ohm,
        neutral_z_ohm,
        circuits,
    })
}

fn parse_wiring(wiring_text: &str) -> Result<Vec<PanelWiringSpec>, String> {
    let val = parse_canonical_json(wiring_text).map_err(|e| format!("wiring JSON: {e}"))?;
    let m = obj_of(&val, "wiring")?;
    let schema = str_in(m, "schema", "wiring")?;
    if schema != KITCHEN_SERVICE_WIRING_SCHEMA {
        return Err(format!(
            "wiring.schema must be {KITCHEN_SERVICE_WIRING_SCHEMA:?}, got {schema:?}"
        ));
    }
    if let Some(panels_val) = field(m, "panels") {
        only(m, &["schema", "panels"], "wiring")?;
        let JsonValue::Array(items) = panels_val else {
            return Err("wiring.panels must be an array".to_owned());
        };
        if items.is_empty() {
            return Err("wiring.panels must declare at least one panel".to_owned());
        }
        let mut seen_panels = BTreeSet::new();
        let mut panels = Vec::with_capacity(items.len());
        for (idx, item) in items.iter().enumerate() {
            let pp = format!("wiring.panels[{idx}]");
            let pm = obj_of(item, &pp)?;
            let panel = parse_panel_object(pm, &pp, None)?;
            if !seen_panels.insert(panel.panel_id.clone()) {
                return Err(format!("duplicate panel_id {:?} in wiring", panel.panel_id));
            }
            panels.push(panel);
        }
        Ok(panels)
    } else {
        Ok(vec![parse_panel_object(m, "wiring", Some("main-panel"))?])
    }
}

/// Validate that `cw` is consistent with `req_ckt` (`phases` and `voltage_v`) on `panel`.
fn validate_circuit_consistency(
    req_ckt: &ElectricalCircuitSpec,
    cw: &CircuitWiringSpec,
    panel: &PanelWiringSpec,
) -> Result<(f64, f64), String> {
    let id = &req_ckt.circuit_id;
    let is_three_phase_conn = matches!(
        cw.connection,
        KitchenPhaseConnection::ThreePhaseDelta | KitchenPhaseConnection::ThreePhaseWye
    );
    match (req_ckt.phases, is_three_phase_conn) {
        (ElectricalPhase::ThreePhase, false) => {
            return Err(format!(
                "circuit {id:?}: request declares 3-phase but wiring connection {:?} is single-phase",
                cw.connection_label
            ));
        }
        (ElectricalPhase::SinglePhase, true) => {
            return Err(format!(
                "circuit {id:?}: request declares 1-phase but wiring connection {:?} is three-phase",
                cw.connection_label
            ));
        }
        _ => {}
    }

    let source_v = match cw.connection {
        KitchenPhaseConnection::LineToNeutral { .. } => panel.source_v_ll_v / SQRT_3,
        KitchenPhaseConnection::LineToLine { .. }
        | KitchenPhaseConnection::ThreePhaseDelta
        | KitchenPhaseConnection::ThreePhaseWye => panel.source_v_ll_v,
    };
    let rel_diff = (req_ckt.voltage_v - source_v).abs() / source_v;
    if rel_diff > NOMINAL_VOLTAGE_MATCH_TOL {
        return Err(format!(
            "circuit {id:?}: request voltage_v={} V contradicts panel {:?} {} source voltage {:.2} V \
             for connection {:?}",
            req_ckt.voltage_v,
            panel.panel_id,
            if matches!(cw.connection, KitchenPhaseConnection::LineToNeutral { .. }) {
                "line-to-neutral"
            } else {
                "line-to-line"
            },
            source_v,
            cw.connection_label
        ));
    }

    // Reference voltage of the ZIP legs inside `kitchen_electrical`:
    // L-L for LineToLine / ThreePhaseDelta, L-N for LineToNeutral / ThreePhaseWye.
    let leg_v_ref_v = match cw.connection {
        KitchenPhaseConnection::ThreePhaseWye => req_ckt.voltage_v / SQRT_3,
        KitchenPhaseConnection::ThreePhaseDelta
        | KitchenPhaseConnection::LineToLine { .. }
        | KitchenPhaseConnection::LineToNeutral { .. } => req_ckt.voltage_v,
    };
    Ok((source_v, leg_v_ref_v))
}

/// Aggregate connected fixtures on one circuit into total rated real power, reactive power,
/// and ZIP real-power shares (`[Z, I, P]`):
/// - `CompressorRefrigeration` and `InductionCoil` -> constant power (`[0, 0, 1]`);
/// - `ElectricResistance` and `SteamInjection` (and any auxiliary load) -> constant impedance
///   (`[1, 0, 0]`).
fn build_circuit_load(
    req_ckt: &ElectricalCircuitSpec,
    cw: &CircuitWiringSpec,
    fixtures: &[&FixtureInstance],
    leg_v_ref_v: f64,
) -> (KitchenElectricalLoad, f64, [f64; 3]) {
    let mut p_const_z = 0.0_f64;
    let mut p_const_p = 0.0_f64;
    for f in fixtures {
        let p = f.rated_power_w.max(0.0);
        match f.heating_source {
            HeatingSourceKind::CompressorRefrigeration | HeatingSourceKind::InductionCoil => {
                p_const_p += p;
            }
            HeatingSourceKind::ElectricResistance
            | HeatingSourceKind::SteamInjection
            | HeatingSourceKind::GasBurner
            | HeatingSourceKind::PassiveInsulated => {
                p_const_z += p;
            }
        }
    }
    let p_total = p_const_z + p_const_p;
    let zip_p = if p_total > 0.0 {
        [p_const_z / p_total, 0.0, p_const_p / p_total]
    } else {
        [1.0, 0.0, 0.0]
    };
    let q_rated_var = match cw.power_factor {
        Some(pf) if p_total > 0.0 && pf < 1.0 => p_total * (pf.acos()).tan(),
        _ => 0.0,
    };
    let load = KitchenElectricalLoad::zip(
        req_ckt.circuit_id.clone(),
        cw.connection,
        leg_v_ref_v,
        p_total,
        q_rated_var,
        zip_p,
        [1.0, 0.0, 0.0],
        cw.branch_z_ohm,
    );
    (load, p_total, zip_p)
}

/// Convert `kitchen_electrical`'s per-leg RMS voltage to the circuit's nominal voltage basis:
/// L-L for 3-phase and L-L circuits, L-N for L-N circuits.
fn circuit_basis_voltage(conn: KitchenPhaseConnection, terminal_v_rms: f64) -> f64 {
    match conn {
        KitchenPhaseConnection::ThreePhaseWye => terminal_v_rms * SQRT_3,
        KitchenPhaseConnection::ThreePhaseDelta
        | KitchenPhaseConnection::LineToLine { .. }
        | KitchenPhaseConnection::LineToNeutral { .. } => terminal_v_rms,
    }
}

fn impedance_json(z: C64) -> JsonValue {
    object(vec![("r", num(z.re)), ("x", num(z.im))])
}

fn stage_label(stage: NonlinearStage) -> &'static str {
    match stage {
        NonlinearStage::FixedPoint => "fixed_point",
        NonlinearStage::Newton => "newton",
        NonlinearStage::Continuation => "continuation",
    }
}

fn panel_report_json(panel: &PanelWiringSpec, solved: &KitchenServiceReport) -> JsonValue {
    let u = &solved.panel_unbalance;
    object(vec![
        ("panel_id", text(&panel.panel_id)),
        ("frequency_hz", num(panel.frequency_hz)),
        ("rotation", text(rotation_label(panel.rotation))),
        ("source_v_ll_v", num(panel.source_v_ll_v)),
        ("source_v_ln_v", num(panel.source_v_ll_v / SQRT_3)),
        ("source_z_ohm", impedance_json(panel.source_z_ohm)),
        ("feeder_z_ohm", impedance_json(panel.feeder_z_ohm)),
        ("neutral_z_ohm", impedance_json(panel.neutral_z_ohm)),
        (
            "unbalance",
            object(vec![
                ("max_deviation_ratio", num(u.max_deviation_ratio)),
                ("negative_sequence_ratio", num(u.negative_sequence_ratio)),
                ("average_ll_v", num(u.average_v)),
                ("v_ab_v", num(u.magnitudes_v[0])),
                ("v_bc_v", num(u.magnitudes_v[1])),
                ("v_ca_v", num(u.magnitudes_v[2])),
                ("positive_sequence_v", num(u.sequences.positive.abs())),
                ("negative_sequence_v", num(u.sequences.negative.abs())),
            ]),
        ),
        (
            "fault_currents_a",
            object(vec![
                (
                    "bolted_three_phase_a",
                    num(solved.bolted_three_phase_fault_a),
                ),
                (
                    "bolted_line_to_line_ab_a",
                    num(solved.bolted_line_to_line_fault_ab_a),
                ),
                (
                    "bolted_line_to_neutral_an_a",
                    num(solved.bolted_line_to_neutral_fault_an_a),
                ),
            ]),
        ),
        (
            "solver",
            object(vec![
                ("stage", text(stage_label(solved.stage))),
                (
                    "fixed_point_iterations",
                    num(solved.fixed_point_iterations as f64),
                ),
                ("newton_iterations", num(solved.newton_iterations as f64)),
                ("kcl_max_abs_a", num(solved.kcl_max_abs_a)),
                (
                    "achieved_power_mismatch_va",
                    num(solved.achieved_power_mismatch_va),
                ),
            ]),
        ),
        (
            "circuits",
            strings(panel.circuits.iter().map(|c| c.circuit_id.as_str())),
        ),
    ])
}

fn circuit_report_json(c: &SolvedCircuit) -> JsonValue {
    let drop_all_pct = 100.0 * (c.source_v - c.voltage_all_on_v) / c.source_v;
    let drop_alone_pct = 100.0 * (c.source_v - c.voltage_alone_v) / c.source_v;
    object(vec![
        ("circuit_id", text(&c.circuit_id)),
        ("panel_id", text(&c.panel_id)),
        ("connection", text(c.connection_label)),
        ("phases", num(f64::from(c.phases))),
        ("nominal_v", num(c.nominal_v)),
        ("source_v", num(c.source_v)),
        ("rated_w", num(c.rated_w)),
        ("reactive_var", num(c.reactive_var)),
        (
            "zip_p",
            JsonValue::Array(c.zip_p.into_iter().map(num).collect()),
        ),
        ("fixtures", strings(c.fixtures.iter().map(String::as_str))),
        ("voltage_all_on_v", num(c.voltage_all_on_v)),
        ("voltage_alone_v", num(c.voltage_alone_v)),
        ("voltage_drop_all_on_pct", num(drop_all_pct)),
        ("voltage_drop_alone_pct", num(drop_alone_pct)),
        (
            "leg_voltages_all_on_v",
            JsonValue::Array(c.leg_voltages_all_on_v.iter().copied().map(num).collect()),
        ),
        (
            "leg_voltages_alone_v",
            JsonValue::Array(c.leg_voltages_alone_v.iter().copied().map(num).collect()),
        ),
        ("real_power_all_on_w", num(c.real_power_all_on_w)),
        (
            "reactive_power_all_on_var",
            num(c.reactive_power_all_on_var),
        ),
        ("max_leg_current_all_on_a", num(c.max_leg_current_all_on_a)),
        ("real_power_alone_w", num(c.real_power_alone_w)),
        ("max_leg_current_alone_a", num(c.max_leg_current_alone_a)),
    ])
}

fn update_request_supply_voltages(
    request: &mut JsonValue,
    fixture_to_circuit: &BTreeMap<String, String>,
    circuit_voltages: &BTreeMap<String, f64>,
) -> Vec<UpdatedModelEntry> {
    let mut updated = Vec::new();
    let JsonValue::Object(top) = request else {
        return updated;
    };
    let Some(JsonValue::Object(operation)) = top.get_mut("operation") else {
        return updated;
    };
    if let Some(JsonValue::Object(schedule)) = operation.get_mut("schedule")
        && let Some(JsonValue::Object(models)) = schedule.get_mut("models")
    {
        for (fixture_id, model_val) in models.iter_mut() {
            let Some(circuit_id) = fixture_to_circuit.get(fixture_id) else {
                continue;
            };
            let Some(&terminal_v) = circuit_voltages.get(circuit_id) else {
                continue;
            };
            let JsonValue::Object(model_obj) = model_val else {
                continue;
            };
            if let Some(&JsonValue::Number(prev)) = model_obj.get("supply_v") {
                model_obj.insert("supply_v".to_owned(), JsonValue::Number(terminal_v));
                updated.push(UpdatedModelEntry {
                    fixture_id: fixture_id.clone(),
                    circuit_id: circuit_id.clone(),
                    path: format!("operation.schedule.models.{fixture_id}.supply_v"),
                    previous_supply_v: prev,
                    terminal_supply_v: terminal_v,
                });
            }
        }
    }
    if let Some(JsonValue::Object(hoods)) = operation.get_mut("hoods") {
        for (hood_id, hood_val) in hoods.iter_mut() {
            let Some(circuit_id) = fixture_to_circuit.get(hood_id) else {
                continue;
            };
            let Some(&terminal_v) = circuit_voltages.get(circuit_id) else {
                continue;
            };
            let JsonValue::Object(hood_obj) = hood_val else {
                continue;
            };
            if let Some(JsonValue::Object(fan_obj)) = hood_obj.get_mut("fan")
                && let Some(&JsonValue::Number(prev)) = fan_obj.get("supply_v")
            {
                fan_obj.insert("supply_v".to_owned(), JsonValue::Number(terminal_v));
                updated.push(UpdatedModelEntry {
                    fixture_id: hood_id.clone(),
                    circuit_id: circuit_id.clone(),
                    path: format!("operation.hoods.{hood_id}.fan.supply_v"),
                    previous_supply_v: prev,
                    terminal_supply_v: terminal_v,
                });
            }
        }
    }
    updated
}

fn panel_controls(panel: &PanelWiringSpec) -> fs_acnet::NonlinearControls {
    let mut controls = default_nonlinear_controls();
    let s_sc = (panel.source_v_ll_v * panel.source_v_ll_v) / panel.source_z_ohm.abs();
    controls.power_tol_va = controls.power_tol_va.max(1.0e-13 * s_sc);
    controls
}

/// Solve the electrical service for a `kitchen-run` request and `<wiring.json>`, returning both
/// `kitchen_service.json` and `request_at_terminal_voltage.json`.
///
/// # Errors
/// Returns an error naming the offending field or circuit if the request or wiring schema is
/// invalid, a request circuit is missing from wiring, wiring references a circuit absent from
/// the request, a wiring connection contradicts the request's phase count or nominal voltage,
/// or `fs-acnet` refuses the network solve.
pub fn solve_kitchen_service_request(
    request_text: &str,
    wiring_text: &str,
) -> Result<KitchenServiceCliOutput, String> {
    let mut request_val =
        parse_canonical_json(request_text).map_err(|e| format!("request JSON: {e}"))?;
    let top = obj_of(&request_val, "request")?;
    let schema = str_in(top, "schema", "request")?;
    if schema != KITCHEN_RUN_REQUEST_SCHEMA {
        return Err(format!(
            "request.schema must be {KITCHEN_RUN_REQUEST_SCHEMA:?}, got {schema:?}"
        ));
    }
    let assembly = crate::kitchen_run::kitchen_of(top)?;
    if assembly.circuits.is_empty() {
        return Err("request.assembly.circuits is empty: nothing to solve".to_owned());
    }

    let panels = parse_wiring(wiring_text)?;

    // Index circuits from the request and validate 1-to-1 coverage with wiring.
    let mut req_circuits: BTreeMap<&str, &ElectricalCircuitSpec> = BTreeMap::new();
    for c in &assembly.circuits {
        if req_circuits.insert(c.circuit_id.as_str(), c).is_some() {
            return Err(format!(
                "duplicate circuit_id {:?} in request.assembly.circuits",
                c.circuit_id
            ));
        }
    }

    let mut seen_wiring_circuits: BTreeSet<String> = BTreeSet::new();
    for panel in &panels {
        for cw in &panel.circuits {
            if !seen_wiring_circuits.insert(cw.circuit_id.clone()) {
                return Err(format!(
                    "circuit {:?} is listed more than once in wiring",
                    cw.circuit_id
                ));
            }
            if !req_circuits.contains_key(cw.circuit_id.as_str()) {
                return Err(format!(
                    "wiring references circuit {:?}, which is not in request.assembly.circuits",
                    cw.circuit_id
                ));
            }
        }
    }
    for c in &assembly.circuits {
        if !seen_wiring_circuits.contains(&c.circuit_id) {
            return Err(format!(
                "missing wiring for request circuit {:?}",
                c.circuit_id
            ));
        }
    }

    let mut fixtures_by_circuit: BTreeMap<&str, Vec<&FixtureInstance>> = BTreeMap::new();
    let mut fixture_to_circuit: BTreeMap<String, String> = BTreeMap::new();
    for f in &assembly.fixtures {
        if let Some(cid) = f.circuit_id.as_deref() {
            fixtures_by_circuit.entry(cid).or_default().push(f);
            fixture_to_circuit.insert(f.fixture_id.clone(), cid.to_owned());
        }
    }

    let mut panel_reports: Vec<JsonValue> = Vec::with_capacity(panels.len());
    let mut solved_by_id: BTreeMap<String, SolvedCircuit> = BTreeMap::new();

    with_cx(SERVICE_SEED, |cx| {
        for panel in &panels {
            let mut loads = Vec::with_capacity(panel.circuits.len());
            let mut meta = Vec::with_capacity(panel.circuits.len());

            for cw in &panel.circuits {
                let req_ckt = req_circuits[cw.circuit_id.as_str()];
                let (source_v, leg_v_ref_v) = validate_circuit_consistency(req_ckt, cw, panel)?;
                let on_ckt = fixtures_by_circuit
                    .get(req_ckt.circuit_id.as_str())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let (load, rated_w, zip_p) = build_circuit_load(req_ckt, cw, on_ckt, leg_v_ref_v);
                let fixture_ids: Vec<String> =
                    on_ckt.iter().map(|f| f.fixture_id.clone()).collect();
                meta.push((
                    req_ckt,
                    cw,
                    source_v,
                    rated_w,
                    load.q_rated_var,
                    zip_p,
                    fixture_ids,
                ));
                loads.push(load);
            }

            let all_on_spec = KitchenServiceSpec {
                frequency_hz: panel.frequency_hz,
                rotation: panel.rotation,
                source_v_ll_v: panel.source_v_ll_v,
                source_z_ohm: panel.source_z_ohm,
                feeder_z_ohm: panel.feeder_z_ohm,
                neutral_z_ohm: panel.neutral_z_ohm,
                loads: loads.clone(),
                controls: panel_controls(panel),
            };
            let all_on_report = solve_kitchen_service(&all_on_spec, cx)
                .map_err(|e| format!("panel {:?} everything-on solve: {e}", panel.panel_id))?;

            panel_reports.push(panel_report_json(panel, &all_on_report));

            for ((req_ckt, cw, source_v, rated_w, reactive_var, zip_p, fixtures), load) in
                meta.into_iter().zip(loads.into_iter())
            {
                let all_term = all_on_report
                    .appliance(&req_ckt.circuit_id)
                    .ok_or_else(|| {
                        format!(
                            "panel {:?} everything-on report missing circuit {:?}",
                            panel.panel_id, req_ckt.circuit_id
                        )
                    })?;
                let alone_spec = KitchenServiceSpec {
                    frequency_hz: panel.frequency_hz,
                    rotation: panel.rotation,
                    source_v_ll_v: panel.source_v_ll_v,
                    source_z_ohm: panel.source_z_ohm,
                    feeder_z_ohm: panel.feeder_z_ohm,
                    neutral_z_ohm: panel.neutral_z_ohm,
                    loads: vec![load],
                    controls: panel_controls(panel),
                };
                let alone_report = solve_kitchen_service(&alone_spec, cx).map_err(|e| {
                    format!(
                        "panel {:?} circuit {:?} alone solve: {e}",
                        panel.panel_id, req_ckt.circuit_id
                    )
                })?;
                let alone_term = alone_report.appliance(&req_ckt.circuit_id).ok_or_else(|| {
                    format!(
                        "panel {:?} alone report missing circuit {:?}",
                        panel.panel_id, req_ckt.circuit_id
                    )
                })?;

                let voltage_all_on_v =
                    circuit_basis_voltage(cw.connection, all_term.terminal_v_rms);
                let voltage_alone_v =
                    circuit_basis_voltage(cw.connection, alone_term.terminal_v_rms);
                solved_by_id.insert(
                    req_ckt.circuit_id.clone(),
                    SolvedCircuit {
                        circuit_id: req_ckt.circuit_id.clone(),
                        panel_id: panel.panel_id.clone(),
                        connection_label: cw.connection_label,
                        phases: req_ckt.phases.count(),
                        nominal_v: req_ckt.voltage_v,
                        source_v,
                        rated_w,
                        reactive_var,
                        zip_p,
                        fixtures,
                        voltage_all_on_v,
                        voltage_alone_v,
                        leg_voltages_all_on_v: all_term.leg_voltages_v.clone(),
                        leg_voltages_alone_v: alone_term.leg_voltages_v.clone(),
                        real_power_all_on_w: all_term.real_power_w,
                        reactive_power_all_on_var: all_term.reactive_power_var,
                        max_leg_current_all_on_a: all_term.max_leg_current_a,
                        real_power_alone_w: alone_term.real_power_w,
                        max_leg_current_alone_a: alone_term.max_leg_current_a,
                    },
                );
            }
        }
        Ok::<(), String>(())
    })?;

    let circuit_voltages: BTreeMap<String, f64> = solved_by_id
        .iter()
        .map(|(id, c)| (id.clone(), c.voltage_all_on_v))
        .collect();
    let updated_models =
        update_request_supply_voltages(&mut request_val, &fixture_to_circuit, &circuit_voltages);

    // Emit flat circuit list in the request's `assembly.circuits` order.
    let circuit_rows: Vec<JsonValue> = assembly
        .circuits
        .iter()
        .map(|c| circuit_report_json(&solved_by_id[&c.circuit_id]))
        .collect();
    let updated_rows: Vec<JsonValue> = updated_models
        .iter()
        .map(|u| {
            object(vec![
                ("fixture_id", text(&u.fixture_id)),
                ("circuit_id", text(&u.circuit_id)),
                ("path", text(&u.path)),
                ("previous_supply_v", num(u.previous_supply_v)),
                ("terminal_supply_v", num(u.terminal_supply_v)),
            ])
        })
        .collect();

    let report = object(vec![
        ("schema", text(KITCHEN_SERVICE_REPORT_SCHEMA)),
        ("authority", text(KITCHEN_RUN_AUTHORITY)),
        ("basis", text(ELECTRICAL_SERVICE_BASIS)),
        ("no_claim", text(KITCHEN_SERVICE_NO_CLAIM)),
        ("assembly_id", text(&assembly.assembly_id)),
        (
            "request_blake3",
            text(&hash_bytes(request_text.as_bytes()).to_string()),
        ),
        (
            "wiring_blake3",
            text(&hash_bytes(wiring_text.as_bytes()).to_string()),
        ),
        ("panels", JsonValue::Array(panel_reports)),
        ("circuits", JsonValue::Array(circuit_rows)),
        ("updated_models", JsonValue::Array(updated_rows)),
    ]);

    Ok(KitchenServiceCliOutput {
        report,
        updated_request: request_val,
        updated_count: updated_models.len(),
        panel_count: panels.len(),
        circuit_count: assembly.circuits.len(),
    })
}

/// What the written report says to the person who started the command: the voltage that arrives
/// at each circuit, the largest loss first, what a short circuit carries, and which appliance
/// supplies the written request changes.
fn said(report: &str) -> Option<String> {
    let report = Written::parse(report).ok()?;
    let rows = |key: &str| {
        report
            .get(key)
            .and_then(Written::as_array)
            .unwrap_or_default()
    };
    let lost = |percent: f64| {
        let way = if percent <= -0.05 { "more" } else { "less" };
        format!("{:.1} % {way}", percent.abs())
    };
    let mut circuits = Vec::new();
    for row in rows("circuits") {
        let percent = row.f64_field("voltage_drop_all_on_pct")?;
        let on_it = row
            .get("fixtures")
            .and_then(Written::as_array)
            .unwrap_or_default();
        let on_it = match (on_it.first().and_then(Written::as_str), on_it.len()) {
            (None, _) => String::new(),
            (Some(one), 1) => format!(" ({})", escape_text(one)),
            (Some(one), all) => format!(" ({} and {} more)", escape_text(one), all - 1),
        };
        circuits.push((
            percent,
            format!(
                "`{}`{on_it}: {} V of {} V, {}; {} W of {} W; alone {}",
                escape_text(row.str_field("circuit_id")?),
                figure(row.f64_field("voltage_all_on_v")?),
                figure(row.f64_field("source_v")?),
                lost(percent),
                figure(row.f64_field("real_power_all_on_w")?),
                figure(row.f64_field("rated_w")?),
                lost(row.f64_field("voltage_drop_alone_pct")?)
            ),
        ));
    }
    circuits.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = String::from(
        "result\n  everything on at its rated power, the circuit with the largest loss first:\n",
    );
    for (_, line) in circuits.iter().take(MOST_CIRCUITS) {
        let _ = writeln!(out, "    {line}");
    }
    if let Some(rest @ 1..) = circuits.len().checked_sub(MOST_CIRCUITS) {
        let _ = writeln!(out, "    and {rest} more, none of them with a larger loss");
    }
    for panel in rows("panels") {
        let short = |key: &str| {
            let amperes = panel.path(&["fault_currents_a", key])?.as_f64()?;
            Some(figure(amperes))
        };
        let apart = panel
            .path(&["unbalance", "max_deviation_ratio"])?
            .as_f64()?;
        let _ = writeln!(
            out,
            "  panel `{}`: a bolted short circuit carries {} A between three phases, {} A between two, {} A from phase to neutral; the phase-to-phase voltage farthest from the mean of the three is {:.1} % away",
            escape_text(panel.str_field("panel_id")?),
            short("bolted_three_phase_a")?,
            short("bolted_line_to_line_ab_a")?,
            short("bolted_line_to_neutral_an_a")?,
            100.0 * apart
        );
    }
    let changed = rows("updated_models");
    for row in changed {
        let _ = writeln!(
            out,
            "  `{}` gets {} V instead of {} V in {KITCHEN_SERVICE_REQUEST_FILE}",
            escape_text(row.str_field("fixture_id")?),
            figure(row.f64_field("terminal_supply_v")?),
            figure(row.f64_field("previous_supply_v")?)
        );
    }
    out.push_str(if changed.is_empty() {
        "  no appliance model on these circuits states its supply voltage, so the written request changes none\n"
    } else {
        "  what that does to the food and the bill: kitchen-run on that file\n"
    });
    out.push_str("  everything on at once is the worst case, not a day; starting motors and harmonics are not in it\n");
    Some(out)
}

/// Run the CLI `frankensim [--json] kitchen-service <request.json> <wiring.json> <out_dir>`
/// subcommand.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: format!(
                "Usage:\n  {KITCHEN_SERVICE_USAGE}\n\nSolves each kitchen electrical panel via fs-acnet (everything on at rated power and each circuit alone), writes {KITCHEN_SERVICE_FILE} with voltages, unbalance and fault currents, and writes {KITCHEN_SERVICE_REQUEST_FILE} with each modelled appliance's supply_v updated for kitchen-run.\n"
            ),
            stderr: String::new(),
        };
    }
    let [request_path, wiring_path, out_dir] = args else {
        let diag = Diagnostic::new(
            "kitchen-service",
            "cli-kitchen-service-usage",
            "arguments do not match `kitchen-service <request.json> <wiring.json> <out_dir>`",
            KITCHEN_SERVICE_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };
    let read = |p: &OsString| read_bounded_utf8(Path::new(p));
    let (request_text, wiring_text) = match (read(request_path), read(wiring_path)) {
        (Ok(r), Ok(w)) => (r, w),
        (Err(e), _) | (_, Err(e)) => {
            let diag = Diagnostic::new(
                "kitchen-service",
                "cli-kitchen-service-input",
                e,
                "pass readable UTF-8 request and wiring JSON files",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let outcome = match solve_kitchen_service_request(&request_text, &wiring_text) {
        Ok(o) => o,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-service",
                "kitchen-service-refused",
                e,
                "fix the named circuit, panel voltage, or wiring field",
            );
            return refusal(
                mode,
                exit::REFUSED,
                &diag,
                Some(("kitchen-service", "refused", "inputs", None, 1)),
            );
        }
    };
    let (service_payload, request_payload) = match (
        write_canonical_json(&outcome.report),
        write_canonical_json(&outcome.updated_request),
    ) {
        (Ok(s), Ok(r)) => (s, r),
        (Err(e), _) | (_, Err(e)) => {
            let diag = Diagnostic::new(
                "kitchen-service",
                "kitchen-service-encode",
                e.to_string(),
                "report a bug",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let out_dir = Path::new(out_dir);
    let service_file = out_dir.join(KITCHEN_SERVICE_FILE);
    let updated_request_file = out_dir.join(KITCHEN_SERVICE_REQUEST_FILE);
    let write_atomic = |name: &str, bytes: &[u8]| {
        let part = out_dir.join(format!("{name}.part"));
        fs::write(&part, bytes).and_then(|()| fs::rename(&part, out_dir.join(name)))
    };
    let written = fs::create_dir_all(out_dir)
        .and_then(|()| write_atomic(KITCHEN_SERVICE_REQUEST_FILE, request_payload.as_bytes()))
        .and_then(|()| write_atomic(KITCHEN_SERVICE_FILE, service_payload.as_bytes()));
    if let Err(e) = written {
        let diag = Diagnostic::new(
            "kitchen-service",
            "cli-kitchen-service-io",
            format!("cannot write into `{}`: {e}", out_dir.display()),
            "check output directory permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let service_digest = hash_bytes(service_payload.as_bytes()).to_string();
    let updated_request_digest = hash_bytes(request_payload.as_bytes()).to_string();
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(service_payload.len() + 320);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-service\",\"status\":\"ok\",\"authority\":");
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &service_file.to_string_lossy());
            s.push_str(",\"updated_request_path\":");
            push_json_string(&mut s, &updated_request_file.to_string_lossy());
            s.push_str(",\"service_blake3\":");
            push_json_string(&mut s, &service_digest);
            s.push_str(",\"updated_request_blake3\":");
            push_json_string(&mut s, &updated_request_digest);
            s.push_str(",\"updated_models_count\":");
            s.push_str(&outcome.updated_count.to_string());
            s.push_str(",\"service\":");
            s.push_str(&service_payload);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => format!(
            "status=ok\ncommand=kitchen-service\nauthority={KITCHEN_RUN_AUTHORITY}\nartifact={}\nupdated_request={}\nservice_blake3={service_digest}\nupdated_request_blake3={updated_request_digest}\npanels={}\ncircuits={}\nupdated_models={}\n{}",
            escape_text(&service_file.to_string_lossy()),
            escape_text(&updated_request_file.to_string_lossy()),
            outcome.panel_count,
            outcome.circuit_count,
            outcome.updated_count,
            said(&service_payload).unwrap_or_default(),
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
