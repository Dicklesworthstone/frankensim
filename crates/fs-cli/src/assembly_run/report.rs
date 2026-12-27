//! Probe evaluation, `EngineeringReport` synthesis, and format-9
//! `EvidencePackage` checking for the assembly pipeline (`.11.7` Stage 2).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;

use fs_blake3::{ContentHash, hash_bytes};
use fs_checker::check as check_package;
use fs_evidence::Color;
use fs_evidence::uncertainty::{EngineeringUncertaintyKind, sum_known_half_widths};
use fs_fsim::ProbeStat;
use fs_ledger::{EdgeRole, Ledger};
use fs_matdb::{ClaimId, PropertyUsageReceipt, canonical_property_name};
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_qty::Dims;
use fs_report::engineering_report::TimedReadings;
use fs_report::{
    EngineeringReport, LineageItem, MaterialReportItem, NoClaimItem, QoiReportItem,
    ReportProvenance, StageReceiptItem,
};
use fs_scenario::assembly::draft::{ProbeDecl, ProbeKind, StepPolicy, TimePlan, TimingEdge};
use fs_scenario::entity::EntityId;
use fs_system::{CardStore, LoweringReceipt, ParameterProvenance, ParameterSource};

use super::budget::{EvaluatedQoiBudget, QOI_BUDGET_SCHEMA};

use crate::cards::CardPackSet;
use crate::cli_output::amount;
use crate::import::json_string;
use crate::json_read::JsonValue;
use crate::solve::{
    CompletedRunExport, EvidenceWork, InvocationWorkLedger, SolveRefusal, SolveRunId,
};
use crate::stage_driver::{
    RetainedSideArtifact, StageDescriptor, discover_and_attest_resume, staged_refusal,
};

pub(crate) const PROBE_SERIES_KIND: &str = "assembly-probe-series";
pub(crate) const ASSEMBLY_REPORT_HTML_KIND: &str = "assembly-report-html";
pub(crate) const ASSEMBLY_REPORT_JSON_KIND: &str = "assembly-report-json";
pub(crate) const ASSEMBLY_PACKAGE_KIND: &str = "assembly-evidence-package";
pub(crate) const ASSEMBLY_PROBE_SCHEMA: &str = "frankensim.cli.assembly-probe.v1";
pub(crate) const ASSEMBLY_REPORT_SCHEMA: &str = "frankensim.cli.assembly-report.v1";

/// Export only the bytes sealed by the completed assembly. The driver owns
/// checkpoint, source, card, lowering and plan verification, as for `explain`.
pub(crate) fn load_completed_export(
    ledger: &Ledger,
    run: SolveRunId,
) -> Result<CompletedRunExport, SolveRefusal> {
    use super::{
        ASSEMBLY_SCHEMA, AssemblyResumeAttestor, AssemblyStage, read_utf8, resume_identity,
    };

    let gate = fs_exec::CancelGate::new_clock_free();
    let work = InvocationWorkLedger::default();
    let verified = discover_and_attest_resume(
        ledger,
        run,
        EvidenceWork::new(&gate, None, &work),
        &mut AssemblyResumeAttestor,
    )?;
    let stages = &verified.state.completed;
    let report = stages
        .last()
        .filter(|stage| stage.ordinal == AssemblyStage::Report.ordinal())
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-report-run-incomplete",
                format!("assembly run `{}` has no completed report", run.to_hex()),
                format!(
                    "resume with `frankensim run --resume {} <ledger>`",
                    run.to_hex()
                ),
            )
        })?;
    let source = verified.admitted.source_hash;
    if verified.state.project != *source.as_bytes()
        || super::assembly_run_id(&verified.admitted, &verified.packs, verified.analysis) != run
    {
        return Err(resume_identity("assembly source or run identity mismatch"));
    }
    let edges = ledger
        .op_artifact_edges_bounded(report.op_id, 64)
        .map_err(|e| resume_identity(format!("reading assembly report edges: {e}")))?;
    if edges.truncated {
        return Err(resume_identity("assembly report edge limit exceeded"));
    }
    let mut outputs = BTreeMap::new();
    for edge in edges.edges.iter().filter(|e| e.role == EdgeRole::Out) {
        let info = ledger
            .artifact_info(&edge.artifact)
            .map_err(|e| resume_identity(format!("assembly report artifact: {e}")))?
            .ok_or_else(|| resume_identity("missing assembly report artifact"))?;
        if outputs.insert(info.kind, edge.artifact).is_some() {
            return Err(resume_identity("duplicate assembly report output kind"));
        }
    }
    let read_output = |kind: &str| {
        let hash = outputs
            .get(kind)
            .ok_or_else(|| resume_identity(format!("missing assembly output `{kind}`")))?;
        let text = read_utf8(ledger, hash)?;
        if hash_bytes(text.as_bytes()) != *hash {
            return Err(resume_identity(format!(
                "assembly output `{kind}` hash mismatch"
            )));
        }
        Ok(text)
    };
    let report_receipt = read_output(ASSEMBLY_SCHEMA.stage_receipt_kind)?;
    let receipt = JsonValue::parse(&report_receipt)
        .map_err(|error| resume_identity(format!("invalid assembly report receipt: {error}")))?;
    let lowering = verified.ctx.lowering_hash.map(|h| h.to_hex());
    if hash_bytes(report_receipt.as_bytes()) != report.receipt
        || receipt.str_field("assembly") != Some(verified.admitted.name.as_str())
        || receipt.str_field("analysis") != Some(verified.analysis.as_str())
        || receipt.str_field("lowering_receipt") != lowering.as_deref()
        || receipt.str_field("plan_hash") != verified.ctx.plan_hash.as_deref()
    {
        return Err(resume_identity(
            "assembly report does not match its checkpoint",
        ));
    }
    Ok(CompletedRunExport {
        run: run.to_hex(),
        project_hash: source.to_hex(),
        stages: AssemblyStage::all()
            .iter()
            .zip(stages)
            .map(|(stage, done)| (stage.name(), done.op_id, done.receipt.to_hex()))
            .collect(),
        report_receipt,
        verification: "sealed-evidence",
        report_html: read_output(ASSEMBLY_REPORT_HTML_KIND)?.into_bytes(),
        report_json: read_output(ASSEMBLY_REPORT_JSON_KIND)?.into_bytes(),
        package_json: read_output(ASSEMBLY_PACKAGE_KIND)?.into_bytes(),
        field_vtu: None,
    })
}

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);
const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
const ANGULAR_VELOCITY: Dims = Dims([0, 0, -1, 0, 0, 0]);
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const VOLUME: Dims = Dims([3, 0, 0, 0, 0, 0]);
const ENERGY: Dims = Dims([2, 1, -2, 0, 0, 0]);
const FORCE: Dims = Dims([1, 1, -2, 0, 0, 0]);

pub(crate) use fs_fsim::{UNIT_DIMS, dims_to_unit};

/// Map a canonical emitted probe unit label back to its SI base dimensions.
pub(crate) fn dims_for_unit_label(u: &str) -> Option<Dims> {
    if u == "Hz" {
        return Some(ANGULAR_VELOCITY);
    }
    if u == "rad" {
        return Some(Dims::NONE);
    }
    UNIT_DIMS.iter().find(|(k, _)| *k == u).map(|(_, d)| *d)
}

/// Resolve the canonical emitted `(unit, dims)` of a declared assembly probe,
/// matching the exact lowering rules used by [`evaluate_probes`].
pub(crate) fn probe_unit_and_dims(p: &ProbeDecl) -> Option<(&'static str, Dims)> {
    match &p.kind {
        ProbeKind::Thermocouple { .. } => Some(("K", TEMPERATURE)),
        ProbeKind::Timing { threshold, .. } => {
            if threshold.dims == TEMPERATURE
                || threshold.dims == LENGTH
                || threshold.dims == VELOCITY
            {
                Some(("s", TIME))
            } else {
                None
            }
        }
        ProbeKind::Microphone { .. } => Some(("Pa", PRESSURE)),
        ProbeKind::StrainGauge { .. } => None,
        ProbeKind::FieldQuantity { quantity, .. } => {
            match (quantity.name.as_str(), quantity.dims) {
                ("position" | "displacement", d) if d == LENGTH => Some(("m", LENGTH)),
                ("velocity", d) if d == VELOCITY => Some(("m/s", VELOCITY)),
                ("angle", d) if d == Dims::NONE => Some(("rad", Dims::NONE)),
                ("angular-velocity", d) if d == ANGULAR_VELOCITY => {
                    Some(("rad/s", ANGULAR_VELOCITY))
                }
                ("temperature", d) if d == TEMPERATURE => Some(("K", TEMPERATURE)),
                ("heat_rate", d) if d == POWER => Some(("W", POWER)),
                ("pressure", d) if d == PRESSURE => Some(("Pa", PRESSURE)),
                ("volume", d) if d == VOLUME => Some(("m^3", VOLUME)),
                ("internal-energy", d) if d == ENERGY => Some(("J", ENERGY)),
                ("thrust" | "reaction", d) if d == FORCE => Some(("N", FORCE)),
                ("aerodynamic-torque", d) if d == ENERGY => Some(("N*m", ENERGY)),
                ("induced-velocity", d) if d == VELOCITY => Some(("m/s", VELOCITY)),
                (name, dims) => motion_component(name, dims).map(|(_, u)| (u, dims)),
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct EntitySample {
    pub(crate) position_m: Option<f64>,
    pub(crate) velocity_m_s: Option<f64>,
    /// A turning body's turn about its joint's axis [rad]: its `Motion` node's port
    /// `p` is rotational, and it has no `position_m` or `velocity_m_s`.
    pub(crate) turn_rad: Option<f64>,
    pub(crate) angular_velocity_rad_s: Option<f64>,
    pub(crate) temperature_k: Option<f64>,
    pub(crate) pressure_pa: Option<f64>,
    pub(crate) volume_m3: Option<f64>,
    pub(crate) internal_energy_j: Option<f64>,
    /// A body moving in 3-D: velocity (m/s), then angular velocity (rad/s).
    pub(crate) motion: Option<[f64; 6]>,
    pub(crate) heat_rate_w: Option<f64>,
    pub(crate) thrust_n: Option<f64>,
    pub(crate) torque_nm: Option<f64>,
    pub(crate) induced_velocity_m_s: Option<f64>,
    pub(crate) max_axial_stress_pa: Option<f64>,
    pub(crate) max_combined_stress_pa: Option<f64>,
    pub(crate) max_stress_ratio: Option<f64>,
    pub(crate) max_displacement_m: Option<f64>,
    pub(crate) max_drift_ratio: Option<f64>,
    pub(crate) strain_energy_j: Option<f64>,
}

#[derive(Debug, Clone)]
pub(crate) struct RunTrace {
    pub(crate) analysis: String,
    pub(crate) times_s: Vec<f64>,
    pub(crate) entities: BTreeMap<String, Vec<EntitySample>>,
    pub(crate) microphones: BTreeMap<String, Vec<f64>>,
    /// Interface reactions by probe name, on the accepted step clock.
    pub(crate) reactions_n: BTreeMap<String, Vec<f64>>,
    pub(crate) modal_modes: Vec<(f64, f64, f64)>,
    /// Verified Wilkinson eigenpair roundoff bounds `(natural_rad_s, frequency_hz, damping_ratio)`
    /// for retained simple modal eigenvalues; `None` when non-modal, defective, or `dim > 64`.
    pub(crate) modal_roundoff: Option<(f64, f64, Option<f64>)>,
    pub(crate) harmonic_points: Vec<(f64, f64, f64)>,
    pub(crate) harmonic_unit: String,
    pub(crate) stationary_norm: Option<f64>,
    pub(crate) stationary_state: Vec<(String, f64, String)>,
}

/// A trace sample's six-number `motion` list, when it has one.
fn motion_field(sample: &JsonValue) -> Option<[f64; 6]> {
    let list = sample.get("motion")?.as_array()?;
    let values: Option<Vec<f64>> = list.iter().map(JsonValue::as_f64).collect();
    values?.try_into().ok()
}

fn push_f64_list<'a>(out: &mut String, vals: impl IntoIterator<Item = &'a f64>) {
    out.push('[');
    for (i, v) in vals.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v:.17e}");
    }
    out.push(']');
}

impl RunTrace {
    pub(crate) fn to_json(&self) -> String {
        let mut out = format!(
            "{{\"schema\":\"frankensim.cli.assembly-trace.v1\",\"analysis\":{},\"times_s\":",
            json_string(&self.analysis)
        );
        push_f64_list(&mut out, &self.times_s);
        out.push_str(",\"entities\":{");
        for (ei, (name, samples)) in self.entities.iter().enumerate() {
            if ei > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}:[", json_string(name));
            for (si, s) in samples.iter().enumerate() {
                if si > 0 {
                    out.push(',');
                }
                let mut parts = Vec::new();
                if let Some(v) = s.position_m {
                    parts.push(format!("\"position_m\":{v:.17e}"));
                }
                if let Some(v) = s.velocity_m_s {
                    parts.push(format!("\"velocity_m_s\":{v:.17e}"));
                }
                if let Some(v) = s.turn_rad {
                    parts.push(format!("\"turn_rad\":{v:.17e}"));
                }
                if let Some(v) = s.temperature_k {
                    parts.push(format!("\"temperature_k\":{v:.17e}"));
                }
                for (key, value) in [
                    ("angular_velocity_rad_s", s.angular_velocity_rad_s),
                    ("pressure_pa", s.pressure_pa),
                    ("volume_m3", s.volume_m3),
                    ("internal_energy_j", s.internal_energy_j),
                ] {
                    if let Some(v) = value {
                        parts.push(format!("\"{key}\":{v:.17e}"));
                    }
                }
                if let Some(motion) = s.motion {
                    let mut list = String::new();
                    push_f64_list(&mut list, &motion);
                    parts.push(format!("\"motion\":{list}"));
                }
                if let Some(v) = s.heat_rate_w {
                    parts.push(format!("\"heat_rate_w\":{v:.17e}"));
                }
                for (key, value) in [
                    ("thrust_n", s.thrust_n),
                    ("torque_nm", s.torque_nm),
                    ("induced_velocity_m_s", s.induced_velocity_m_s),
                    ("max_axial_stress_pa", s.max_axial_stress_pa),
                    ("max_combined_stress_pa", s.max_combined_stress_pa),
                    ("max_stress_ratio", s.max_stress_ratio),
                    ("max_displacement_m", s.max_displacement_m),
                    ("max_drift_ratio", s.max_drift_ratio),
                    ("strain_energy_j", s.strain_energy_j),
                ] {
                    if let Some(v) = value {
                        parts.push(format!("\"{key}\":{v:.17e}"));
                    }
                }
                let _ = write!(out, "{{{}}}", parts.join(","));
            }
            out.push(']');
        }
        out.push_str("},\"modal_modes\":[");
        for (i, (wn, hz, z)) in self.modal_modes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "[{wn:.17e},{hz:.17e},{z:.17e}]");
        }
        out.push_str("],\"harmonic_points\":[");
        for (i, (hz, mag, ph)) in self.harmonic_points.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "[{hz:.17e},{mag:.17e},{ph:.17e}]");
        }
        out.push(']');
        if let Some((wn, hz, dz)) = self.modal_roundoff {
            let dz_s = dz.map_or_else(|| "null".to_string(), |v| format!("{v:.17e}"));
            let _ = write!(out, ",\"modal_roundoff\":[{wn:.17e},{hz:.17e},{dz_s}]");
        }
        if !self.harmonic_unit.is_empty() && self.harmonic_unit != "SI" {
            let u = json_string(&self.harmonic_unit);
            let _ = write!(out, ",\"harmonic_unit\":{u}");
        }
        if let Some(res) = self.stationary_norm {
            let _ = write!(out, ",\"stationary_residual\":{res:.17e}");
        }
        if !self.stationary_state.is_empty() {
            out.push_str(",\"stationary_state\":[");
            for (i, (label, val, unit)) in self.stationary_state.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let (jl, ju) = (json_string(label), json_string(unit));
                let _ = write!(out, "[{jl},{val:.17e},{ju}]");
            }
            out.push(']');
        }
        for (key, series) in [
            ("microphones", &self.microphones),
            ("reactions_n", &self.reactions_n),
        ] {
            if series.is_empty() {
                continue;
            }
            let _ = write!(out, ",\"{key}\":{{");
            for (i, (name, vals)) in series.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}:", json_string(name));
                push_f64_list(&mut out, vals);
            }
            out.push('}');
        }
        out.push('}');
        out
    }

    pub(crate) fn from_json(text: &str) -> Result<Self, SolveRefusal> {
        let root = JsonValue::parse(text).map_err(|e| {
            staged_refusal(
                "cli-assembly-trace-parse",
                "probe",
                format!("trace JSON invalid: {e}"),
                "re-run assembly",
            )
        })?;
        let parse_triples = |key: &str| -> Vec<(f64, f64, f64)> {
            root.get(key)
                .and_then(JsonValue::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|row| {
                            let r = row.as_array()?;
                            Some((
                                r.first()?.as_f64()?,
                                r.get(1)?.as_f64()?,
                                r.get(2)?.as_f64()?,
                            ))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let mut entities = BTreeMap::new();
        if let Some(JsonValue::Object(entries)) = root.get("entities") {
            for (k, v) in entries {
                if let Some(arr) = v.as_array() {
                    entities.insert(
                        k.clone(),
                        arr.iter()
                            .map(|o| EntitySample {
                                position_m: o.f64_field("position_m"),
                                velocity_m_s: o.f64_field("velocity_m_s"),
                                turn_rad: o.f64_field("turn_rad"),
                                angular_velocity_rad_s: o.f64_field("angular_velocity_rad_s"),
                                temperature_k: o.f64_field("temperature_k"),
                                pressure_pa: o.f64_field("pressure_pa"),
                                volume_m3: o.f64_field("volume_m3"),
                                internal_energy_j: o.f64_field("internal_energy_j"),
                                motion: motion_field(o),
                                heat_rate_w: o.f64_field("heat_rate_w"),
                                thrust_n: o.f64_field("thrust_n"),
                                torque_nm: o.f64_field("torque_nm"),
                                induced_velocity_m_s: o.f64_field("induced_velocity_m_s"),
                                max_axial_stress_pa: o.f64_field("max_axial_stress_pa"),
                                max_combined_stress_pa: o.f64_field("max_combined_stress_pa"),
                                max_stress_ratio: o.f64_field("max_stress_ratio"),
                                max_displacement_m: o.f64_field("max_displacement_m"),
                                max_drift_ratio: o.f64_field("max_drift_ratio"),
                                strain_energy_j: o.f64_field("strain_energy_j"),
                            })
                            .collect(),
                    );
                }
            }
        }
        let stationary_state = root
            .get("stationary_state")
            .and_then(JsonValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|row| {
                        let r = row.as_array()?;
                        Some((
                            r.first()?.as_str()?.to_string(),
                            r.get(1)?.as_f64()?,
                            r.get(2)
                                .and_then(JsonValue::as_str)
                                .unwrap_or("SI")
                                .to_string(),
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let read_series = |key| {
            let mut series = BTreeMap::new();
            if let Some(JsonValue::Object(entries)) = root.get(key) {
                for (name, value) in entries {
                    let values = value
                        .as_array()
                        .and_then(|a| a.iter().map(JsonValue::as_f64).collect::<Option<Vec<_>>>())
                        .ok_or_else(|| probe_refusal(name, "invalid retained probe series"))?;
                    series.insert(name.clone(), values);
                }
            }
            Ok::<_, SolveRefusal>(series)
        };
        Ok(Self {
            analysis: root
                .str_field("analysis")
                .unwrap_or("transient")
                .to_string(),
            times_s: root
                .get("times_s")
                .and_then(JsonValue::as_array)
                .map(|a| a.iter().filter_map(JsonValue::as_f64).collect())
                .unwrap_or_default(),
            entities,
            microphones: read_series("microphones")?,
            reactions_n: read_series("reactions_n")?,
            modal_modes: parse_triples("modal_modes"),
            modal_roundoff: parse_modal_roundoff(&root),
            harmonic_points: parse_triples("harmonic_points"),
            harmonic_unit: root.str_field("harmonic_unit").unwrap_or("SI").to_string(),
            stationary_norm: root.f64_field("stationary_residual"),
            stationary_state,
        })
    }
}

fn parse_modal_roundoff(root: &JsonValue) -> Option<(f64, f64, Option<f64>)> {
    let arr = root.get("modal_roundoff").and_then(JsonValue::as_array)?;
    Some((
        arr.first()?.as_f64()?,
        arr.get(1)?.as_f64()?,
        arr.get(2).and_then(JsonValue::as_f64),
    ))
}

#[derive(Debug, Clone)]
pub(crate) struct EvaluatedProbe {
    pub(crate) name: String,
    pub(crate) kind: String,
    pub(crate) unit: String,
    pub(crate) values: Vec<f64>,
    pub(crate) final_value: f64,
    pub(crate) peak_value: f64,
}

fn probe_refusal(probe: &str, why: impl Into<String>) -> SolveRefusal {
    staged_refusal(
        "cli-assembly-probe-unsupported",
        "probe",
        format!(
            "probe `{probe}` cannot be served by the lowered system: {}",
            why.into()
        ),
        "declare a lowering producing this observable or remove the probe; no synthetic values are fabricated",
    )
}

fn entity_series(
    trace: &RunTrace,
    names: &BTreeMap<EntityId, String>,
    entity: EntityId,
    probe: &str,
    get: impl Fn(&EntitySample) -> Option<f64>,
    label: &str,
) -> Result<Vec<f64>, SolveRefusal> {
    let ename = names
        .get(&entity)
        .ok_or_else(|| probe_refusal(probe, "unknown entity"))?;
    let samples = trace
        .entities
        .get(ename)
        .ok_or_else(|| probe_refusal(probe, format!("no trace for `{ename}`")))?;
    let vals: Vec<f64> = samples
        .iter()
        .map(|s| {
            get(s).ok_or_else(|| {
                let what = match (s.motion, label) {
                    (Some(_), "velocity_m_s") => {
                        "a 3-D velocity: probe `velocity-x`, `velocity-y` or `velocity-z`".into()
                    }
                    (_, "position_m" | "velocity_m_s") if s.turn_rad.is_some() => {
                        "a turn about its joint's axis: probe `angle` (dims 0) [rad]".into()
                    }
                    _ => format!("no lowered `{label}`"),
                };
                probe_refusal(probe, format!("`{ename}` has {what}"))
            })
        })
        .collect::<Result<_, _>>()?;
    if vals.is_empty() {
        return Err(probe_refusal(probe, format!("empty trace for `{ename}`")));
    }
    Ok(vals)
}

/// The index in [`EntitySample::motion`] and the unit of a body's component
/// `velocity-x|y|z` or `angular-velocity-x|y|z`, when `dims` are its own.
fn motion_component(name: &str, dims: Dims) -> Option<(usize, &'static str)> {
    let (quantity, axis) = name.rsplit_once('-')?;
    let k = ["x", "y", "z"].iter().position(|a| *a == axis)?;
    match quantity {
        "velocity" if dims == VELOCITY => Some((k, "m/s")),
        "angular-velocity" if dims == ANGULAR_VELOCITY => Some((k + 3, "rad/s")),
        _ => None,
    }
}

fn make_probe(name: impl Into<String>, kind: &str, unit: &str, values: Vec<f64>) -> EvaluatedProbe {
    let final_value = values.last().copied().unwrap_or(0.0);
    let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    EvaluatedProbe {
        name: name.into(),
        kind: kind.to_string(),
        unit: unit.to_string(),
        values,
        final_value,
        peak_value: if peak.is_finite() { peak } else { 0.0 },
    }
}

/// The time plan's fixed step [s], the grid a transient probe's `:sample-rate` is read on.
pub(crate) fn plan_step_s(plan: &TimePlan) -> Option<f64> {
    match plan.step_policy {
        StepPolicy::Fixed { dt } => Some(dt.value),
        StepPolicy::Adaptive { .. } => None,
    }
}

fn rate_refusal(probe: &str, why: impl Into<String>) -> SolveRefusal {
    staged_refusal(
        "cli-assembly-probe-rate",
        "probe",
        format!("probe `{probe}` {}", why.into()),
        "for fixed stepping declare 1/dt or 1/dt divided by a whole number; adaptive traces must retain each output tick",
    )
}

/// The same time tolerance applies when selecting observed values and
/// locating the terminal observation for a reverse sweep.
pub(crate) fn fixed_sample_tolerance(dt_s: f64) -> f64 {
    1.0e-4 * dt_s
}

/// Number of integration steps per output tick for a fixed plan.
pub(crate) fn fixed_probe_stride(p: &ProbeDecl, dt: f64) -> Result<f64, SolveRefusal> {
    let (rate, step_rate) = (p.sample_rate.value, 1.0 / dt);
    let steps = step_rate / rate;
    if (steps - 1.0).abs() <= 1.0e-9 {
        return Ok(1.0);
    }
    let whole = steps.round();
    if !(steps.is_finite() && steps > 1.0) {
        let why =
            format!("samples at {rate} Hz, faster than the time plan's step rate {step_rate} Hz");
        return Err(rate_refusal(&p.name, why));
    }
    if (steps - whole).abs() > 1.0e-9 * whole {
        let why = format!(
            "samples at {rate} Hz, a period of {steps:.6} steps of {dt} s, not a whole number"
        );
        return Err(rate_refusal(&p.name, why));
    }
    Ok(whole)
}

/// A transient series at its probe's declared `:sample-rate`, read on the time plan's step `dt`.
///
/// A rate of `1 / dt` keeps every accepted step, source knots and the horizon-capped final step
/// included. A lower rate whose period is a whole number of steps keeps the samples at
/// `t = t0 + k / rate` (a thermocouple's lag runs at every step first). A faster rate, a
/// period between whole steps, and a sample time the run did not step on (a source knot moves the
/// steps after it) refuse by name; no value is interpolated.
/// Adaptive runs land on each declared output tick and select those retained values;
/// internal error-control steps and a final endpoint off the output grid are not samples.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn at_declared_rate(
    p: &ProbeDecl,
    times_s: &[f64],
    plan_dt_s: Option<f64>,
    values: impl AsRef<[f64]> + Into<Vec<f64>>,
) -> Result<Vec<f64>, SolveRefusal> {
    if values.as_ref().len() != times_s.len() {
        return Err(rate_refusal(
            &p.name,
            "has a series whose length is not the trace's",
        ));
    }
    let Some(&origin_s) = times_s.first() else {
        return Ok(values.into());
    };
    let Some(dt) = plan_dt_s else {
        let period_s = 1.0 / p.sample_rate.value;
        let mut kept = Vec::new();
        for (&time_s, &value) in times_s.iter().zip(values.as_ref()) {
            let sample_s = origin_s + kept.len() as f64 * period_s;
            if (time_s - sample_s).abs()
                <= super::adaptive::sample_tolerance(time_s, sample_s, period_s)
            {
                kept.push(value);
            } else if time_s > sample_s {
                return Err(rate_refusal(
                    &p.name,
                    format!("adaptive trace is missing its declared sample at {sample_s} s"),
                ));
            }
        }
        return Ok(kept);
    };
    let whole = fixed_probe_stride(p, dt)?;
    if whole <= 1.0 {
        return Ok(values.into());
    }
    let (rate, step_rate) = (p.sample_rate.value, 1.0 / dt);
    let (period, tol) = (whole * dt, fixed_sample_tolerance(dt));
    let mut kept = Vec::new();
    for (&t, &v) in times_s.iter().zip(values.as_ref()) {
        let next = origin_s + kept.len() as f64 * period;
        if (t - next).abs() <= tol {
            kept.push(v);
        } else if t > next {
            let why = format!(
                "samples at {rate} Hz, and its sample time {next} s is not a step of this run \
                 (a source knot moves the steps after it); {step_rate} Hz keeps every step"
            );
            return Err(rate_refusal(&p.name, why));
        }
    }
    Ok(kept)
}

/// The probe artifact and report must use the same accepted steps, including
/// any adaptive knots or partial final step. Never infer times from a count.
fn probe_clock<'a>(
    probe: &ProbeDecl,
    times_s: &'a [f64],
    plan_dt_s: Option<f64>,
    count: usize,
) -> Result<Cow<'a, [f64]>, SolveRefusal> {
    if count == times_s.len() {
        return Ok(Cow::Borrowed(times_s));
    }
    let selected = at_declared_rate(probe, times_s, plan_dt_s, times_s)?;
    if selected.len() != count {
        return Err(rate_refusal(
            &probe.name,
            "has a different number of times and readings",
        ));
    }
    Ok(Cow::Owned(selected))
}

#[allow(clippy::too_many_lines)]
pub(crate) fn evaluate_probes(
    probes: &[ProbeDecl],
    names: &BTreeMap<EntityId, String>,
    trace: &RunTrace,
    plan_dt_s: Option<f64>,
) -> Result<(String, RetainedSideArtifact, Vec<EvaluatedProbe>), SolveRefusal> {
    let mut evaluated = Vec::new();
    let heat_rate = |e, n: &str, d| -> Result<Vec<f64>, SolveRefusal> {
        if d != POWER {
            return Err(probe_refusal(n, "heat_rate requires dims (2 1 -3 0 0 0)"));
        }
        entity_series(trace, names, e, n, |s| s.heat_rate_w, "heat_rate_w")
    };
    if trace.analysis == "transient" {
        for p in probes {
            let (kind, unit, values) = match &p.kind {
                ProbeKind::Thermocouple {
                    location,
                    time_constant,
                    ..
                } => {
                    let probe_key = format!("probe::{}", p.name);
                    let raw = if let Some(samples) = trace.entities.get(&probe_key) {
                        let vals: Vec<f64> = samples
                            .iter()
                            .map(|s| {
                                s.temperature_k.ok_or_else(|| {
                                    probe_refusal(
                                        &p.name,
                                        format!("`{probe_key}` has no lowered `temperature_k`"),
                                    )
                                })
                            })
                            .collect::<Result<_, _>>()?;
                        if vals.is_empty() {
                            return Err(probe_refusal(
                                &p.name,
                                format!("empty trace for `{probe_key}`"),
                            ));
                        }
                        vals
                    } else {
                        entity_series(
                            trace,
                            names,
                            *location,
                            &p.name,
                            |s| s.temperature_k,
                            "temperature_k",
                        )?
                    };
                    let vals = if let Some(tau) = time_constant {
                        let mut out = vec![raw[0]];
                        for (i, &sample) in raw.iter().enumerate().skip(1) {
                            let dt = (trace.times_s[i] - trace.times_s[i - 1]).max(0.0);
                            let prev = *out.last().unwrap();
                            out.push(prev + (1.0 - (-dt / tau.value).exp()) * (sample - prev));
                        }
                        out
                    } else {
                        raw
                    };
                    ("thermocouple", "K", vals)
                }
                ProbeKind::Timing {
                    target,
                    threshold,
                    edge,
                } => {
                    let s = if threshold.dims == TEMPERATURE {
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.temperature_k,
                            "temperature_k",
                        )?
                    } else if threshold.dims == LENGTH {
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.position_m,
                            "position_m",
                        )?
                    } else if threshold.dims == VELOCITY {
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.velocity_m_s,
                            "velocity_m_s",
                        )?
                    } else {
                        return Err(probe_refusal(
                            &p.name,
                            "timing threshold dimensions match no lowered state",
                        ));
                    };
                    let mut crossings = Vec::new();
                    for i in 1..s.len() {
                        let (a, b) = (s[i - 1] - threshold.value, s[i] - threshold.value);
                        let hit = match edge {
                            TimingEdge::Rising => a < 0.0 && b >= 0.0,
                            TimingEdge::Falling => a > 0.0 && b <= 0.0,
                            TimingEdge::Both => (a < 0.0 && b >= 0.0) || (a > 0.0 && b <= 0.0),
                        };
                        if hit {
                            crossings.push(
                                trace.times_s[i - 1]
                                    + (-a / (b - a)) * (trace.times_s[i] - trace.times_s[i - 1]),
                            );
                        }
                    }
                    ("timing", "s", crossings)
                }
                ProbeKind::FieldQuantity {
                    target, quantity, ..
                } => match (quantity.name.as_str(), quantity.dims) {
                    ("position" | "displacement", d) if d == LENGTH => (
                        "field-quantity",
                        "m",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.position_m,
                            "position_m",
                        )?,
                    ),
                    ("velocity", d) if d == VELOCITY => (
                        "field-quantity",
                        "m/s",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.velocity_m_s,
                            "velocity_m_s",
                        )?,
                    ),
                    ("angle", d) if d == Dims::NONE => (
                        "field-quantity",
                        "rad",
                        entity_series(trace, names, *target, &p.name, |s| s.turn_rad, "turn_rad")?,
                    ),
                    ("angular-velocity", d) if d == ANGULAR_VELOCITY => (
                        "field-quantity",
                        "rad/s",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.angular_velocity_rad_s,
                            "angular_velocity_rad_s",
                        )?,
                    ),
                    ("temperature", d) if d == TEMPERATURE => (
                        "field-quantity",
                        "K",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.temperature_k,
                            "temperature_k",
                        )?,
                    ),
                    ("heat_rate", d) => ("field-quantity", "W", heat_rate(*target, &p.name, d)?),
                    ("pressure", d) if d == PRESSURE => (
                        "field-quantity",
                        "Pa",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.pressure_pa,
                            "pressure_pa",
                        )?,
                    ),
                    ("volume", d) if d == VOLUME => (
                        "field-quantity",
                        "m^3",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.volume_m3,
                            "volume_m3",
                        )?,
                    ),
                    ("internal-energy", d) if d == ENERGY => (
                        "field-quantity",
                        "J",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.internal_energy_j,
                            "internal_energy_j",
                        )?,
                    ),
                    ("reaction", d) if d == FORCE => (
                        "field-quantity",
                        "N",
                        trace
                            .reactions_n
                            .get(&p.name)
                            .filter(|s| !s.is_empty() && s.len() == trace.times_s.len())
                            .ok_or_else(|| {
                                probe_refusal(&p.name, "missing or misaligned reaction")
                            })?
                            .clone(),
                    ),
                    ("thrust", d) if d == FORCE => (
                        "field-quantity",
                        "N",
                        entity_series(trace, names, *target, &p.name, |s| s.thrust_n, "thrust_n")?,
                    ),
                    ("aerodynamic-torque", d) if d == ENERGY => (
                        "field-quantity",
                        "N*m",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.torque_nm,
                            "torque_nm",
                        )?,
                    ),
                    ("induced-velocity", d) if d == VELOCITY => (
                        "field-quantity",
                        "m/s",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.induced_velocity_m_s,
                            "induced_velocity_m_s",
                        )?,
                    ),
                    ("max_axial_stress", d) if d == PRESSURE => (
                        "field-quantity",
                        "Pa",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.max_axial_stress_pa,
                            "max_axial_stress_pa",
                        )?,
                    ),
                    ("max_combined_stress", d) if d == PRESSURE => (
                        "field-quantity",
                        "Pa",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.max_combined_stress_pa,
                            "max_combined_stress_pa",
                        )?,
                    ),
                    ("max_stress_ratio", d) if d == Dims::NONE => (
                        "field-quantity",
                        "1",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.max_stress_ratio,
                            "max_stress_ratio",
                        )?,
                    ),
                    ("max_displacement", d) if d == LENGTH => (
                        "field-quantity",
                        "m",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.max_displacement_m,
                            "max_displacement_m",
                        )?,
                    ),
                    ("max_drift", d) if d == Dims::NONE => (
                        "field-quantity",
                        "1",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.max_drift_ratio,
                            "max_drift_ratio",
                        )?,
                    ),
                    ("strain_energy", d) if d == ENERGY => (
                        "field-quantity",
                        "J",
                        entity_series(
                            trace,
                            names,
                            *target,
                            &p.name,
                            |s| s.strain_energy_j,
                            "strain_energy_j",
                        )?,
                    ),
                    (name, dims) => {
                        let Some((k, unit)) = motion_component(name, dims) else {
                            return Err(probe_refusal(
                                &p.name,
                                format!("quantity `{}` is not lowered", quantity.name),
                            ));
                        };
                        let get = |s: &EntitySample| s.motion.map(|m| m[k]);
                        let series = entity_series(trace, names, *target, &p.name, get, name)?;
                        ("field-quantity", unit, series)
                    }
                },
                ProbeKind::Microphone { .. } => {
                    let series = trace
                        .microphones
                        .get(&p.name)
                        .cloned()
                        .ok_or_else(|| probe_refusal(&p.name, "no lowered acoustic field"))?;
                    ("microphone", "Pa", series)
                }
                ProbeKind::StrainGauge { .. } => {
                    return Err(probe_refusal(&p.name, "no lowered continuum strain field"));
                }
            };
            let values = match p.kind {
                ProbeKind::Thermocouple { .. } | ProbeKind::FieldQuantity { .. } => {
                    at_declared_rate(p, &trace.times_s, plan_dt_s, values)?
                }
                _ => values,
            };
            evaluated.push(make_probe(p.name.clone(), kind, unit, values));
        }
    } else if trace.analysis == "modal" {
        evaluated.push(make_probe(
            "modal.natural_rad_s",
            "modal-spectrum",
            "rad/s",
            trace.modal_modes.iter().map(|m| m.0).collect(),
        ));
        evaluated.push(make_probe(
            "modal.frequency_hz",
            "modal-spectrum",
            "Hz",
            trace.modal_modes.iter().map(|m| m.1).collect(),
        ));
        evaluated.push(make_probe(
            "modal.damping_ratio",
            "modal-spectrum",
            "1",
            trace.modal_modes.iter().map(|m| m.2).collect(),
        ));
    } else if trace.analysis == "harmonic" {
        let u = if trace.harmonic_unit.is_empty() {
            "SI"
        } else {
            &trace.harmonic_unit
        };
        evaluated.push(make_probe(
            "harmonic.transfer_magnitude",
            "harmonic-response",
            u,
            trace.harmonic_points.iter().map(|p| p.1).collect(),
        ));
    } else if let Some(res) = trace.stationary_norm {
        evaluated.push(make_probe(
            "stationary.residual_norm",
            "stationary-equilibrium",
            "SI",
            vec![res],
        ));
        for (label, val, unit) in &trace.stationary_state {
            evaluated.push(make_probe(
                format!("stationary.state.{label}"),
                "stationary-equilibrium",
                unit,
                vec![*val],
            ));
        }
        for p in probes {
            if let ProbeKind::FieldQuantity {
                target, quantity, ..
            } = &p.kind
                && quantity.name == "heat_rate"
            {
                let v = heat_rate(*target, &p.name, quantity.dims)?;
                evaluated.push(make_probe(p.name.clone(), "field-quantity", "W", v));
            }
        }
    }

    let mut json = format!(
        "{{\"schema\":\"frankensim.cli.assembly-probe-series.v1\",\"analysis\":{},\"probes\":[",
        json_string(&trace.analysis)
    );
    for (i, ep) in evaluated.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"name\":{},\"kind\":{},\"unit\":{},\"count\":{},\"final\":{:.17e},\"peak\":{:.17e},\"values\":",
            json_string(&ep.name),
            json_string(&ep.kind),
            json_string(&ep.unit),
            ep.values.len(),
            ep.final_value,
            ep.peak_value,
        );
        push_f64_list(&mut json, &ep.values);
        if trace.analysis == "transient" {
            // Transient evaluation emits one series per declaration, in order.
            // Select the same accepted steps as the values, including knots and
            // partial final steps. Timing probes already contain event times.
            let p = &probes[i];
            match p.kind {
                ProbeKind::Thermocouple { .. } | ProbeKind::FieldQuantity { .. } => {
                    json.push_str(",\"time_s\":");
                    let times = probe_clock(p, &trace.times_s, plan_dt_s, ep.values.len())?;
                    push_f64_list(&mut json, times.iter());
                }
                ProbeKind::Microphone { .. } if ep.values.is_empty() => {
                    json.push_str(",\"time_s\":[]");
                }
                ProbeKind::Microphone { .. } => {
                    // AcousticMicrophone emits at the last step of each complete
                    // block. The budget's step-halved run uses a finer clock
                    // than the plan. Only the final step can be shortened.
                    let mut times = trace.times_s.as_slice();
                    let [origin, first, ..] = times else {
                        return Err(rate_refusal(&p.name, "missing microphone clock"));
                    };
                    let dt = first - origin;
                    let ratio = (1.0 / (dt * p.sample_rate.value.round())).round();
                    let stride = (1_u8..=16)
                        .find(|&n| f64::from(n) == ratio)
                        .ok_or_else(|| rate_refusal(&p.name, "invalid microphone stride"))?;
                    if let [.., previous, end] = times
                        && (end - previous - dt).abs() > 1.0e-6 * dt
                    {
                        times = &times[..times.len() - 1];
                    }
                    let ends = times.iter().step_by(usize::from(stride)).skip(1);
                    if ends.len() != ep.values.len() {
                        return Err(rate_refusal(&p.name, "misaligned microphone endpoints"));
                    }
                    json.push_str(",\"time_s\":");
                    push_f64_list(&mut json, ends);
                }
                ProbeKind::Timing { .. } | ProbeKind::StrainGauge { .. } => {}
            }
        } else if ep.kind == "harmonic-response" {
            // Keep the solver's point order, including repeated frequencies.
            // These columns describe the response, not additional scalar QoIs.
            json.push_str(",\"frequency_hz\":");
            push_f64_list(&mut json, trace.harmonic_points.iter().map(|p| &p.0));
            json.push_str(",\"phase_rad\":");
            push_f64_list(&mut json, trace.harmonic_points.iter().map(|p| &p.2));
        }
        json.push('}');
    }
    json.push_str("]}");
    let bytes = json.into_bytes();
    let artifact = hash_bytes(&bytes);
    let receipt = format!(
        "{{\"schema\":{},\"analysis\":{},\"probe_count\":{},\"series_artifact\":{},\"authority\":\"Estimate\"}}",
        json_string(ASSEMBLY_PROBE_SCHEMA),
        json_string(&trace.analysis),
        evaluated.len(),
        json_string(&artifact.to_hex()),
    );
    Ok((
        receipt,
        RetainedSideArtifact {
            kind: PROBE_SERIES_KIND,
            artifact,
            bytes,
        },
        evaluated,
    ))
}

fn is_id_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | '@' | '+' | '=')
}

fn id_token(text: &str) -> String {
    let tok: String = text
        .chars()
        .map(|c| if is_id_char(c) { c } else { '_' })
        .collect();
    if tok.is_empty() {
        "undeclared".to_string()
    } else {
        tok
    }
}

fn claim_id(namespace: &str, label: &str) -> String {
    if !label.is_empty() && label.chars().all(is_id_char) {
        format!("{namespace}.{label}")
    } else {
        // A separate namespace prevents a literal label from aliasing an encoded one.
        let digest = hash_bytes(label.as_bytes()).to_hex();
        format!("{namespace}-encoded.{digest}")
    }
}

pub(crate) struct AssemblyReportInputs<'a> {
    pub(crate) answers: &'a [String],
    pub(crate) run: SolveRunId,
    pub(crate) assembly_name: &'a str,
    pub(crate) source_hash: ContentHash,
    pub(crate) constellation: &'a str,
    pub(crate) workspace: &'a str,
    pub(crate) seed: u64,
    pub(crate) wall_budget_s: f64,
    pub(crate) mem_budget_bytes: u64,
    pub(crate) analysis: &'a str,
    pub(crate) precision: &'a str,
    pub(crate) cost_context: crate::voi_settle::RunCostContext,
    pub(crate) chosen_rungs: &'a [(String, String)],
    pub(crate) lowering_notes: &'a [(String, String, String)],
    pub(crate) lowering_hash: ContentHash,
    pub(crate) plan_hash: &'a str,
    pub(crate) plan_artifact: ContentHash,
    pub(crate) ledger_artifact: Option<ContentHash>,
    pub(crate) energy_residual_j: Option<f64>,
    pub(crate) probe_series_artifact: ContentHash,
    pub(crate) probes: &'a [EvaluatedProbe],
    pub(crate) declarations: &'a [ProbeDecl],
    pub(crate) times_s: &'a [f64],
    pub(crate) plan_dt_s: Option<f64>,
    pub(crate) requirements: &'a [fs_fsim::AssemblyRequirement],
    pub(crate) qoi_budget: Option<(ContentHash, &'a EvaluatedQoiBudget)>,
    pub(crate) stage_receipts: &'a [(&'static str, u32, ContentHash, String)],
    /// Interfaces whose joint card was measured between other materials.
    pub(crate) joint_substitutes: &'a BTreeMap<String, String>,
    /// The cards the run took numbers from ([`card_rows`]).
    pub(crate) materials: Vec<MaterialReportItem>,
}

/// One row for each card a part, an interface, a gear mesh or an acoustic member took a number from.
pub(crate) fn card_rows(
    receipt: &LoweringReceipt,
    cards: &CardStore,
    packs: &CardPackSet,
) -> Vec<MaterialReportItem> {
    let mut rows = Vec::new();
    let mut add = |place: String, used: &[ParameterProvenance], reads: &[PropertyUsageReceipt]| {
        let mut seen: Vec<ContentHash> = Vec::new();
        for parameter in used {
            let (ParameterSource::MatDbClaim { card_hash, .. }
            | ParameterSource::ConstitutiveModelParam { card_hash, .. }) = &parameter.source
            else {
                continue;
            };
            if !seen.contains(card_hash) {
                seen.push(*card_hash);
                rows.push(card_row(&place, *card_hash, used, reads, (cards, packs)));
            }
        }
    };
    for c in &receipt.components {
        let place = c.part_name.clone();
        add(place, &c.parameter_sources, &c.property_receipts);
    }
    for i in &receipt.interfaces {
        let place = format!("interface {}", i.interface_name);
        add(place, &i.parameter_sources, &i.property_receipts);
    }
    for j in &receipt.joints {
        add(format!("joint {}", j.joint_name), &j.parameter_sources, &[]);
    }
    for s in &receipt.sources {
        add(
            format!("source {}", s.source_name),
            &s.parameter_sources,
            &[],
        );
    }
    for g in &receipt.gear_meshes {
        let place = format!("gear mesh {}", g.mesh_name);
        add(place, &g.parameter_sources, &g.property_receipts);
    }
    for a in &receipt.acoustic_members {
        let place = format!("acoustic member {}", a.member_name);
        add(place, &a.parameter_sources, &a.property_receipts);
    }
    rows
}

/// Units of card properties that no probe reads.
const CARD_UNITS: [(Dims, &str); 4] = [
    (Dims([2, 1, -3, -1, 0, 0]), "W/K"),
    (Dims([0, 1, -3, -1, 0, 0]), "W/(m^2 K)"),
    (Dims([0, -1, 3, 1, 0, 0]), "m^2 K/W"),
    (Dims([-1, 1, -1, 0, 0, 0]), "Pa s"),
];

/// Pair readings with their lookup temperature and the provenance of the selected claim.
fn card_row(
    place: &str,
    card: ContentHash,
    used: &[ParameterProvenance],
    reads: &[PropertyUsageReceipt],
    (cards, packs): (&CardStore, &CardPackSet),
) -> MaterialReportItem {
    // The axis the property was looked up on comes before the `T` every lookup carries.
    const TEMPERATURES: [&str; 4] = ["mean-temperature", "mean_temperature", "temperature", "T"];
    let held = match (cards.material(&card), cards.interface(&card)) {
        (Some(material), _) => Some((material.claims(), material.models())),
        (None, Some(joint)) => Some((joint.card.claims(), joint.card.models())),
        (None, None) => None,
    };
    let (mut conductivity, mut specific_heat, mut density) = (Vec::new(), Vec::new(), Vec::new());
    let mut other_values: Vec<String> = Vec::new();
    let units = |dims: Dims| {
        CARD_UNITS
            .iter()
            .find(|(d, _)| *d == dims)
            .map(|(_, unit)| *unit)
            .or_else(|| dims_to_unit(dims))
            .map_or_else(|| dims.unit_string(), str::to_owned)
    };
    let mut sources: Vec<&str> = Vec::new();
    for parameter in used {
        let provenance = match &parameter.source {
            ParameterSource::MatDbClaim {
                card_hash,
                property,
                receipt_hash,
                selected_claim,
                ..
            } if *card_hash == card => {
                let claim = held.and_then(|(claims, _)| claims.claim(ClaimId(*selected_claim)));
                let name = canonical_property_name(property);
                let text = |unit: &str| {
                    let mut text = amount(parameter.value, unit);
                    let read = reads.iter().find(|r| r.content_hash() == *receipt_hash);
                    let kelvin = read.and_then(|r| {
                        let on = |axis: &str| r.query_point.iter().find(|(key, _)| key == axis);
                        TEMPERATURES.into_iter().find_map(on)
                    });
                    if let Some((_, kelvin)) = kelvin {
                        let _ = write!(text, " at {kelvin:.2} K");
                    }
                    // The lowerer tags reference values for temperature-dependent laws.
                    if parameter.parameter.ends_with(".reference") {
                        if matches!(
                            claim.map(|c| &c.value),
                            Some(fs_matdb::PropertyValue::Curve { .. })
                        ) {
                            text.push_str(", then along the card's curve");
                        } else {
                            text.push_str(" (reference value)");
                        }
                    } else if parameter.parameter.ends_with(".held") {
                        text.push_str(" (held fixed)");
                    }
                    text
                };
                let (cell, text) = match &*name {
                    "thermal_conductivity" => (&mut conductivity, text("W/(m K)")),
                    "specific_heat_capacity" => (&mut specific_heat, text("J/(kg K)")),
                    "density" => (&mut density, text("kg/m^3")),
                    _ => {
                        let unit = match &*name {
                            "mesh_stiffness" => "N m/rad".to_owned(),
                            "mesh_damping" => "N m s/rad".to_owned(),
                            _ => units(parameter.dims),
                        };
                        let text = format!("{} {}", name.replace('_', " "), text(&unit));
                        (&mut other_values, text)
                    }
                };
                if !cell.contains(&text) {
                    cell.push(text);
                }
                claim.map(|c| &c.provenance)
            }
            ParameterSource::ConstitutiveModelParam {
                card_hash,
                model_hash,
                law,
                law_version,
                parameter: key,
            } if *card_hash == card => {
                let value = amount(parameter.value, &units(parameter.dims));
                let text = format!("{law} v{law_version} {key} {value}");
                if !other_values.contains(&text) {
                    other_values.push(text);
                }
                held.and_then(|(_, models)| models.iter().find(|m| m.content_hash() == *model_hash))
                    .map(|model| &model.provenance)
            }
            _ => continue,
        };
        if let Some(provenance) = provenance
            && !sources.contains(&provenance.source.as_str())
        {
            sources.push(&provenance.source);
        }
    }
    let pack = packs.iter().find(|pack| pack.card() == card);
    let cell = |values: Vec<String>| {
        if values.is_empty() {
            "not read from this card".to_owned()
        } else {
            values.join("; ")
        }
    };
    let hash = card.to_hex();
    let root = pack.map_or_else(|| "not retained".to_owned(), |pack| pack.root().to_hex());
    let source_pack = if sources.is_empty() {
        format!("pack {root}")
    } else {
        format!("{}; pack {root}", sources.join("; "))
    };
    MaterialReportItem {
        region_name: place.to_owned(),
        material_card_id: pack.map_or_else(
            || format!("card {hash}"),
            |pack| format!("{}; card {hash}", pack.identity()),
        ),
        thermal_conductivity: cell(conductivity),
        specific_heat: cell(specific_heat),
        density: cell(density),
        other_values,
        source_pack,
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn build_assembly_report(
    inp: &AssemblyReportInputs<'_>,
) -> Result<(String, Vec<RetainedSideArtifact>), SolveRefusal> {
    let run_hex = inp.run.to_hex();
    let mut report = EngineeringReport::new(run_hex.clone(), inp.assembly_name.to_string())
        .with_provenance(ReportProvenance {
            code_version: format!(
                "fs-cli {}; workspace {}",
                env!("CARGO_PKG_VERSION"),
                inp.workspace
            ),
            constellation_lock: inp.constellation.to_string(),
            machine_fingerprint: "assembly-stage-driver (deterministic)".to_string(),
            units_system: "coherent SI (m, kg, s, K, A, mol)".to_string(),
            rng_seed: inp.seed,
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            wall_budget_s: inp.wall_budget_s.max(0.0).floor() as u64,
            mem_budget_bytes: inp.mem_budget_bytes,
        });
    report.answers = inp.answers.to_vec();
    for (index, ep) in inp.probes.iter().enumerate() {
        if inp.analysis == "transient" {
            let p = inp
                .declarations
                .get(index)
                .filter(|p| p.name == ep.name)
                .ok_or_else(|| {
                    probe_refusal(&ep.name, "report is missing the probe declaration")
                })?;
            if matches!(
                p.kind,
                ProbeKind::Thermocouple { .. } | ProbeKind::FieldQuantity { .. }
            ) {
                let times = probe_clock(p, inp.times_s, inp.plan_dt_s, ep.values.len())?;
                let series =
                    TimedReadings::from_samples(&ep.name, &ep.kind, &ep.unit, &times, &ep.values)
                        .ok_or_else(|| {
                        probe_refusal(&ep.name, "cannot pair readings with the accepted times")
                    })?;
                report.over_time.push(series);
            }
        }
        // A peak requirement is evidence about the peak only. Keep the
        // unassessed final sample for probes without a final requirement.
        for stat in [ProbeStat::Final, ProbeStat::Max, ProbeStat::Min] {
            let quantity = format!("{}.{}", ep.name, stat.as_str());
            let budget = inp
                .qoi_budget
                .filter(|(_, qb)| qb.requirements.iter().any(|r| r.qoi == quantity));
            if budget.is_none() && stat != ProbeStat::Final {
                continue;
            }
            let nominal_value = super::budget::probe_stat(&ep.values, stat)
                .ok_or_else(|| probe_refusal(&ep.name, "no finite samples for report"))?;
            // Assessment is additive for these eight assembly terms. Count
            // identical rows shared by several limits just once.
            let width = |kind: EngineeringUncertaintyKind| {
                let (_, qb) = budget?;
                let mut rows = qb
                    .terms
                    .iter()
                    .filter(|t| t.qoi == quantity && t.kind == kind.name());
                let v = rows.next()?.value?;
                rows.all(|t| t.value == Some(v)).then_some(v)
            };
            let total = budget.and_then(|_| {
                let widths =
                    EngineeringUncertaintyKind::ALL.map(|kind| width(kind).unwrap_or(f64::NAN));
                sum_known_half_widths(widths)
            });
            report = report.with_qoi(QoiReportItem {
                description: format!(
                    "{} {} ({}) from `{}` [{}]",
                    ep.kind,
                    stat.as_str(),
                    ep.unit,
                    inp.assembly_name,
                    inp.analysis
                ),
                nominal_value,
                unit: ep.unit.clone(),
                color: Color::Estimated {
                    estimator: ASSEMBLY_PROBE_SCHEMA.to_string(),
                    dispersion: f64::NAN,
                },
                discretization_error: width(EngineeringUncertaintyKind::Discretization)
                    .unwrap_or(f64::NAN),
                parameter_uncertainty: width(EngineeringUncertaintyKind::Parameters)
                    .unwrap_or(f64::NAN),
                surrogate_error: f64::NAN,
                total_uncertainty_budget: total.unwrap_or(f64::NAN),
                source_root: budget
                    .map_or(inp.probe_series_artifact, |(hash, _)| hash)
                    .to_hex(),
                name: if budget.is_some() {
                    quantity
                } else {
                    ep.name.clone()
                },
            });
        }
    }
    for material in &inp.materials {
        report = report.with_material(material.clone());
    }
    for (name, ordinal, hash, summary) in inp.stage_receipts {
        report = report.with_stage(StageReceiptItem {
            stage: (*name).to_string(),
            ordinal: *ordinal,
            receipt_hash: hash.to_hex(),
            summary: vec![("detail".to_string(), summary.clone())],
        });
    }
    for (label, hash) in [
        ("canonical assembly source", inp.source_hash.to_hex()),
        ("lowering receipt", inp.lowering_hash.to_hex()),
        ("execution plan", inp.plan_artifact.to_hex()),
        ("probe series", inp.probe_series_artifact.to_hex()),
    ] {
        report = report.with_lineage(LineageItem {
            label: label.to_string(),
            hash,
        });
    }
    if let Some(lh) = inp.ledger_artifact {
        report = report.with_lineage(LineageItem {
            label: "window energy ledger".to_string(),
            hash: lh.to_hex(),
        });
    }
    if let Some((qh, qb)) = inp.qoi_budget {
        report = report.with_lineage(LineageItem {
            label: "QoI uncertainty budget".into(),
            hash: qh.to_hex(),
        });
        for r in &qb.requirements {
            report = report.with_requirement(r.clone());
        }
        for t in &qb.terms {
            report = report.with_budget_term(t.clone());
        }
        // A failed constraint settles the design even if a different
        // quantity is unmeasured. Read the actual statistic and direction.
        if let Some((plan, _, _, _)) = crate::voi_settle::settle_requirements(
            &run_hex,
            &qb.requirements,
            &qb.terms,
            &inp.cost_context,
            None,
            None,
            |r| {
                let Some(decl) = inp.requirements.iter().find(|d| d.id == r.id) else {
                    return (None, fs_evidence::uncertainty::RequirementRelation::AtMost);
                };
                let value = inp
                    .probes
                    .iter()
                    .find(|p| p.name == decl.probe)
                    .and_then(|p| super::budget::probe_stat(&p.values, decl.stat));
                (value, decl.relation)
            },
        ) {
            for act in plan.actions {
                let item = match act {
                    crate::voi_settle::SettlementAction::Computer(step) => {
                        fs_report::NextActionItem {
                            unknown: step.unknown.name().to_string(),
                            required_magnitude: step.required_magnitude,
                            unit: step.unit,
                            suggested_action: format!(
                                "{} ({}; ~{:.1}x base run work)",
                                step.kind.action_id(),
                                step.kind.setting_hint(),
                                step.work_multiplier,
                            ),
                            reason: step.gap_description,
                        }
                    }
                    crate::voi_settle::SettlementAction::Physical(step) => {
                        let suggested_action = format!(
                            "Physical step (unpriced): measure `{}` to within {:.4} {} via {}",
                            step.quantity,
                            step.required_magnitude,
                            step.unit,
                            step.test_description
                        );
                        fs_report::NextActionItem {
                            unknown: step.unknown.name().to_string(),
                            required_magnitude: step.required_magnitude,
                            unit: step.unit,
                            suggested_action,
                            reason: step.original_reason,
                        }
                    }
                    crate::voi_settle::SettlementAction::UnsupportedSolverGap {
                        unknown,
                        required_magnitude,
                        unit,
                        reason,
                        ..
                    } => fs_report::NextActionItem {
                        unknown: unknown.name().to_string(),
                        required_magnitude,
                        unit,
                        suggested_action: "No automated CLI refinement step available (unpriced)"
                            .to_string(),
                        reason,
                    },
                };
                report = report.with_next_action(item);
            }
        }
    }
    for (name, why) in inp.joint_substitutes {
        report = report.with_no_claim(NoClaimItem {
            component: format!("interface:{name}"),
            status: "Substitute card".to_string(),
            statement: why.clone(),
        });
    }
    let no_claim_stmt = if inp.qoi_budget.is_some() {
        "8-term QoI uncertainty budget evaluated; unmeasured terms remain NO-DATA and authority remains Estimate without external validation"
    } else {
        "projects retained stage receipts; Estimate-only authority, no 8-term QoI budget or experimental validation claimed"
    };
    let rungs_summary: Vec<String> = inp
        .chosen_rungs
        .iter()
        .map(|(p, r)| format!("{p}={r}"))
        .collect();
    let lever_stmt = format!(
        "declared precision={}; fidelity rungs=[{}]",
        inp.precision,
        rungs_summary.join(", ")
    );
    report = report
        .with_no_claim(NoClaimItem {
            component: "assembly-report".to_string(),
            status: "Estimate".to_string(),
            statement: no_claim_stmt.to_string(),
        })
        .with_no_claim(NoClaimItem {
            component: "speed-levers".to_string(),
            status: "Declared".to_string(),
            statement: lever_stmt,
        });
    for (component, status, statement) in inp.lowering_notes {
        report = report.with_no_claim(NoClaimItem {
            component: component.clone(),
            status: status.clone(),
            statement: statement.clone(),
        });
    }
    report = report
        .with_replay_command(format!(
            "frankensim run <assembly.fsim> <ledger> --analysis {} # source {} run {run_hex}",
            inp.analysis,
            inp.source_hash.to_hex()
        ));

    let (html_bytes, json_bytes, content_hash) = (
        report.render_html().into_bytes(),
        report.render_json().into_bytes(),
        report.content_hash(),
    );
    let mut package = EvidencePackage::new(Provenance::new(
        format!(
            "fs-cli@{}+workspace={}",
            env!("CARGO_PKG_VERSION"),
            id_token(inp.workspace)
        ),
        id_token(inp.constellation),
    ))
    .with_claim(Claim::estimated(
        format!("assembly.lowering.{}", id_token(inp.assembly_name)),
        format!(
            "lowering receipt {} plan hash {}",
            inp.lowering_hash.to_hex(),
            inp.plan_hash
        ),
        fs_system::LOWERING_RECEIPT_SCHEMA,
        f64::INFINITY,
    ));
    if let Some(defect) = inp.energy_residual_j {
        package = package.with_claim(Claim::estimated(
            format!("assembly.energy_ledger.{}", id_token(inp.assembly_name)),
            format!("window energy residual {defect:.3e} J"),
            "frankensim.window_ledger.v1",
            f64::INFINITY,
        ));
    }
    for ep in inp.probes {
        package = package.with_claim(Claim::estimated(
            claim_id("probe", &ep.name),
            format!(
                "{} ({}) final={:.12e} peak={:.12e}",
                ep.name, ep.unit, ep.final_value, ep.peak_value
            ),
            ASSEMBLY_PROBE_SCHEMA,
            f64::INFINITY,
        ));
    }
    if let Some((_, qb)) = inp.qoi_budget {
        for r in &qb.requirements {
            let desc = format!(
                "{} {} (margin={:.12e}, limit={:.12e} {})",
                r.qoi, r.outcome, r.nominal_margin, r.effective_limit, r.unit
            );
            package = package.with_claim(Claim::estimated(
                claim_id("requirement", &r.id),
                desc,
                QOI_BUDGET_SCHEMA,
                f64::INFINITY,
            ));
        }
    }
    let package_root = package.try_merkle_root().map_err(|e| {
        staged_refusal(
            "cli-assembly-report-package",
            "report",
            format!("package seal failed: {e}"),
            "report packaging defect",
        )
    })?;
    let package_json = package.to_json().map_err(|e| {
        staged_refusal(
            "cli-assembly-report-package",
            "report",
            format!("package serialize failed: {e}"),
            "report packaging defect",
        )
    })?;
    let parsed_pkg = EvidencePackage::from_json(&package_json).map_err(|e| {
        staged_refusal(
            "cli-assembly-report-package-check",
            "report",
            format!("package round-trip failed: {e}"),
            "report packaging defect",
        )
    })?;
    let check = check_package(&parsed_pkg);
    if !check.passed() || check.merkle_root() != package_root {
        return Err(staged_refusal(
            "cli-assembly-report-package-check",
            "report",
            "solver-free checker refused the assembly package",
            "a refused package is never retained",
        ));
    }

    let pkg_bytes = package_json.into_bytes();
    let (html_hash, json_hash, pkg_hash) = (
        hash_bytes(&html_bytes),
        hash_bytes(&json_bytes),
        hash_bytes(&pkg_bytes),
    );
    let receipt = format!(
        "{{\"schema\":{},\"run\":{},\"stage\":\"report\",\"assembly\":{},\"analysis\":{},\"source_hash\":{},\"lowering_receipt\":{},\"plan_hash\":{},\"report_html\":{},\"report_json\":{},\"report_content_hash\":{},\"package\":{},\"package_root\":{},\"checker\":{{\"passed\":true}},\"probe_count\":{},\"authority\":\"Estimate\"}}",
        json_string(ASSEMBLY_REPORT_SCHEMA),
        json_string(&run_hex),
        json_string(inp.assembly_name),
        json_string(inp.analysis),
        json_string(&inp.source_hash.to_hex()),
        json_string(&inp.lowering_hash.to_hex()),
        json_string(inp.plan_hash),
        json_string(&html_hash.to_hex()),
        json_string(&json_hash.to_hex()),
        json_string(&content_hash.to_hex()),
        json_string(&pkg_hash.to_hex()),
        json_string(&package_root.to_hex()),
        inp.probes.len(),
    );
    Ok((
        receipt,
        vec![
            RetainedSideArtifact {
                kind: ASSEMBLY_REPORT_HTML_KIND,
                artifact: html_hash,
                bytes: html_bytes,
            },
            RetainedSideArtifact {
                kind: ASSEMBLY_REPORT_JSON_KIND,
                artifact: json_hash,
                bytes: json_bytes,
            },
            RetainedSideArtifact {
                kind: ASSEMBLY_PACKAGE_KIND,
                artifact: pkg_hash,
                bytes: pkg_bytes,
            },
        ],
    ))
}

#[cfg(test)]
mod tests {
    use fs_qty::QtyAny;
    use fs_scenario::assembly::ParameterKey;
    use fs_scenario::assembly::draft::MicrophonePattern;
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId};

    use super::*;

    fn column(p: &JsonValue, key: &str) -> Vec<f64> {
        p.get(key)
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    }

    #[test]
    fn transient_clocks_follow_each_probe_and_only_completed_audio_blocks() {
        let trace = RunTrace::from_json(
            r#"{"analysis":"transient","times_s":[0,0.000025,0.00005,0.000075,0.000085],
                "microphones":{"mic":[7]},"reactions_n":{"push":[0,1,2,3,4]}}"#,
        )
        .unwrap();
        let mut catalog = EntityCatalog::new();
        let target = catalog.declare(EntityDeclaration::assembly("a")).unwrap();
        let position = [QtyAny::new(0.0, LENGTH); 3];
        let probe = |name: &str, kind| ProbeDecl {
            name: name.to_owned(),
            frame: FrameId(0),
            sample_rate: QtyAny::new(20_000.0, ANGULAR_VELOCITY),
            kind,
        };
        let field = probe(
            "push",
            ProbeKind::FieldQuantity {
                target,
                position,
                quantity: ParameterKey::new("reaction", FORCE),
            },
        );
        let mic = probe(
            "mic",
            ProbeKind::Microphone {
                target,
                position,
                aim_direction: [0.0, 0.0, 1.0],
                pattern: MicrophonePattern::Omnidirectional,
            },
        );
        let mut probes = [field, mic];
        let export = |probes: &[ProbeDecl], dt| {
            let (_, series, _) = evaluate_probes(probes, &BTreeMap::new(), &trace, dt).unwrap();
            JsonValue::parse(std::str::from_utf8(&series.bytes).unwrap()).unwrap()
        };
        let json = export(&probes, Some(0.000025));
        let rows = json.get("probes").unwrap().as_array().unwrap();
        assert_eq!(column(&rows[0], "time_s"), [0.0, 0.00005]);
        assert_eq!(column(&rows[0], "values"), [0.0, 2.0]);
        assert_eq!(column(&rows[1], "time_s"), [0.00005]);
        // A step-halved budget run still receives the original plan step.
        let json = export(&probes[1..], Some(0.00005));
        let rows = json.get("probes").unwrap().as_array().unwrap();
        assert_eq!(column(&rows[0], "time_s"), [0.00005]);
        probes[0].sample_rate.value = 40_000.0;
        let json = export(&probes, Some(0.000025));
        let rows = json.get("probes").unwrap().as_array().unwrap();
        assert_eq!(column(&rows[0], "time_s"), trace.times_s);
        let json = export(&probes[..1], None);
        let rows = json.get("probes").unwrap().as_array().unwrap();
        assert_eq!(column(&rows[0], "time_s"), trace.times_s[..4]);
    }

    #[test]
    fn harmonic_response_keeps_signed_phase_and_frequency_in_solver_order() {
        let trace = RunTrace::from_json(
            r#"{"analysis":"harmonic","harmonic_unit":"s","harmonic_points":[[5,2,-3],[1,4,2.5],[5,2,-3]]}"#,
        )
        .unwrap();
        let (_, series, probes) = evaluate_probes(&[], &BTreeMap::new(), &trace, None).unwrap();
        assert_eq!(probes.len(), 1);
        let json = JsonValue::parse(std::str::from_utf8(&series.bytes).unwrap()).unwrap();
        let p = &json.get("probes").unwrap().as_array().unwrap()[0];
        assert_eq!(column(p, "frequency_hz"), [5.0, 1.0, 5.0]);
        assert_eq!(column(p, "values"), [2.0, 4.0, 2.0]);
        assert_eq!(column(p, "phase_rad"), [-3.0, 2.5, -3.0]);
    }

    #[test]
    fn a_body_in_3d_serves_its_motion_components_and_refuses_plain_velocity() {
        let mut catalog = EntityCatalog::new();
        let root = catalog.declare(EntityDeclaration::assembly("a")).unwrap();
        let part = EntityDeclaration::part(root, "disc");
        let disc = catalog.declare(part).unwrap();
        let names = BTreeMap::from([(disc, "disc".to_owned())]);
        let sample = EntitySample {
            motion: Some([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            ..Default::default()
        };
        let trace = RunTrace {
            analysis: "transient".to_owned(),
            times_s: vec![0.0, 0.1],
            entities: BTreeMap::from([("disc".to_owned(), vec![sample; 2])]),
            modal_modes: Vec::new(),
            modal_roundoff: None,
            harmonic_points: Vec::new(),
            harmonic_unit: "SI".to_owned(),
            stationary_norm: None,
            stationary_state: Vec::new(),
            microphones: BTreeMap::new(),
            reactions_n: BTreeMap::new(),
        };
        // The motion survives the written trace.
        let trace = RunTrace::from_json(&trace.to_json()).unwrap();
        let probe = |quantity: &str, dims| {
            let kind = ProbeKind::FieldQuantity {
                target: disc,
                position: [QtyAny::new(0.0, LENGTH); 3],
                quantity: ParameterKey::new(quantity, dims),
            };
            let probe = ProbeDecl {
                name: quantity.to_owned(),
                frame: FrameId(0),
                sample_rate: QtyAny::new(10.0, Dims([0, 0, -1, 0, 0, 0])),
                kind,
            };
            let at = evaluate_probes(&[probe], &names, &trace, Some(0.1));
            at.map(|(_, _, probes)| probes[0].clone())
        };
        let spin = probe("angular-velocity-z", ANGULAR_VELOCITY).unwrap();
        assert_eq!((spin.values, spin.unit.as_str()), (vec![6.0; 2], "rad/s"));
        assert_eq!(probe("velocity-y", VELOCITY).unwrap().values, [2.0; 2]);
        let plain = probe("velocity", VELOCITY).unwrap_err().what;
        let want = "`disc` has a 3-D velocity: probe `velocity-x`, `velocity-y` or `velocity-z`";
        assert!(plain.ends_with(want), "{plain}");
        let wrong = probe("angular-velocity-z", VELOCITY).unwrap_err().what;
        let want = "quantity `angular-velocity-z` is not lowered";
        assert!(wrong.ends_with(want), "{wrong}");
    }
}
