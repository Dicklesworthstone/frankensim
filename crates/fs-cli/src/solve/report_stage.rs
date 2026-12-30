//! Seventh solve stage: project the retained stage receipts into a
//! deterministic engineering report, its JSON twin, and a checkable evidence
//! package, then retain all three as ledger artifacts.
//!
//! Authority doctrine (bead frankensim-rc-root-q61wp.12): this stage adds NO
//! physical, numerical, or validation authority. Every number in the report
//! is copied from a retained receipt that names its own producer; every claim
//! in the package carries only authority the standalone checker can admit.
//! A separately requested nominal mean enclosure is projected beside the
//! maximum-temperature decision, without filling that decision's unknown
//! engineering-uncertainty terms. A receipt that does not parse, or that lacks a
//! field the report needs, refuses the stage instead of being papered over
//! with a literal — the 2026-08-25 fabricated report is the failure this
//! module exists to make impossible.
//!
//! The same module hosts the read path the `report` / `package` export verbs
//! use: they locate a completed run through the resume loader and hand back
//! the exact retained bytes, so an export can never differ from what the
//! solve stage sealed.

use fs_blake3::{ContentHash, hash_bytes};
use fs_checker::check as check_package;
use fs_evidence::Color;
use fs_exec::CancelGate;
use fs_ledger::{EdgeRole, Ledger, OpArtifactEdge};
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_project::spec::{DefaultReceipt, ProjectSpec, audit_default_receipts};
use fs_project::{CONTACT_RESISTANCE_PROPERTY, THERMAL_CONDUCTIVITY_PROPERTY};
use fs_report::{
    BudgetAttributionItem, BudgetTermItem, ConvergenceResult, ConvergenceStatus,
    DefaultAppliedItem, EngineeringReport, JointReportItem, LineageItem, MaterialReportItem,
    MeshRung, NextActionItem, NoClaimItem, QoiReportItem, ReportProvenance, RequirementReportItem,
    StageReceiptItem,
};

use super::{
    CompletedStage, EDGE_SCAN_CAP, EvidenceWork, InvocationWorkLedger, QOI_RECEIPT_SCHEMA,
    ResumeProof, RetainedSideArtifact, SolveDriverState, SolveRefusal, SolveRunId, SolveStage,
    VerifiedResume, invocation_work_refusal, load_latest_state, require_exact_edges,
};
use crate::cli_output::figure;
use crate::import::json_string;
use crate::json_read::JsonValue;

/// Ledger artifact kind of the rendered HTML report.
pub(super) const REPORT_HTML_KIND: &str = "solve-report-html";
/// Ledger artifact kind of the JSON twin.
pub(super) const REPORT_JSON_KIND: &str = "solve-report-json";
/// Ledger artifact kind of the evidence package (format-9 JSON).
pub(super) const EVIDENCE_PACKAGE_KIND: &str = "solve-evidence-package";
/// Stage receipt schema.
pub(super) const REPORT_RECEIPT_SCHEMA: &str = "frankensim.cli.solve-report.v1";

/// Product of the report stage: the receipt plus the three retained artifacts.
#[derive(Debug)]
pub(super) struct ReportStageProduct {
    pub(super) receipt: String,
    pub(super) artifacts: Vec<RetainedSideArtifact>,
}

fn report_error(
    code: &'static str,
    what: impl Into<String>,
    fix: impl Into<String>,
) -> SolveRefusal {
    SolveRefusal::staged(code, SolveStage::Report, what, fix)
}

/// The conduction receipt's `ladder` block as the report's convergence
/// study (fs-ladder's vocabulary): one row per rung, the grid-refinement
/// estimate as observed order / extrapolated value / GCI (the half-width
/// relative to the finest value), and fs-ladder's status mapped from the
/// ladder's. `None` when fewer than two rungs ran — the receipt still says
/// why (`ladder.stop`), the report just has no study to show.
fn ladder_convergence(
    receipt: &JsonValue,
    qoi_name: &str,
    qoi_unit: &str,
    finest_value: f64,
) -> Option<ConvergenceResult> {
    let ladder = receipt.get("ladder")?;
    let rows = ladder.get("rungs").and_then(JsonValue::as_array)?;
    if rows.len() < 2 {
        return None;
    }
    let mut admitted_rungs = Vec::with_capacity(rows.len());
    for row in rows {
        let ordinal = row.f64_field("rung")? as usize;
        admitted_rungs.push(MeshRung {
            ordinal,
            mesh_id: format!("uniform-rung-{ordinal}"),
            h: row.f64_field("h_m")?,
            h_unit: "m".to_string(),
            dof: row.f64_field("vertices")? as usize,
            solver_status: "converged".to_string(),
            solver_residual: row.f64_field("final_residual").unwrap_or(f64::NAN),
            qoi_name: qoi_name.to_string(),
            qoi_value: row.f64_field("t_max_k")?,
            qoi_unit: qoi_unit.to_string(),
            budget_consumed_s: f64::NAN,
        });
    }
    let richardson = ladder.get("richardson")?;
    let ladder_status = richardson.str_field("status").unwrap_or("");
    let observed_order = richardson.f64_field("order");
    let half_width = richardson.f64_field("half_width_k");
    let status = match (ladder_status, observed_order) {
        ("observed-order", Some(order)) if order >= 1.5 => ConvergenceStatus::Asymptotic,
        ("observed-order", _) => ConvergenceStatus::PreAsymptotic,
        ("converged-exactly", _) => ConvergenceStatus::Asymptotic,
        ("data-range", _) => ConvergenceStatus::Oscillatory,
        _ => ConvergenceStatus::InsufficientRungs,
    };
    let detail = richardson.str_field("detail").unwrap_or("").to_string();
    Some(ConvergenceResult {
        qoi_name: qoi_name.to_string(),
        status,
        theoretical_order: 2.0,
        observed_order,
        fit_residual: observed_order.map(|order| (order - 2.0).abs()),
        richardson_extrapolated_qoi: richardson.f64_field("extrapolated_k"),
        discretization_error_gci: half_width
            .filter(|_| finest_value.is_finite() && finest_value != 0.0)
            .map(|half_width| half_width / finest_value.abs()),
        evidence_color: Color::Estimated {
            estimator: "uniform-h-ladder".to_string(),
            dispersion: half_width.map_or(f64::NAN, |half_width| {
                if finest_value.is_finite() && finest_value != 0.0 {
                    half_width / finest_value.abs()
                } else {
                    f64::NAN
                }
            }),
        },
        admitted_rungs,
        rejection_reason: (ladder_status != "observed-order").then_some(detail),
    })
}

fn shape_error(stage: SolveStage, what: impl Into<String>) -> SolveRefusal {
    report_error(
        "cli-solve-report-receipt-shape",
        format!(
            "the retained {} receipt does not carry what the report needs: {}",
            stage.name(),
            what.into()
        ),
        "regenerate the run with the current producers; the report never substitutes a value for a missing field",
    )
}

/// A parsed stage receipt with its ledger coordinates.
struct LoadedReceipt {
    stage: SolveStage,
    completed: CompletedStage,
    value: JsonValue,
}

fn load_receipt(
    ledger: &Ledger,
    stage: SolveStage,
    completed: &CompletedStage,
    work: &EvidenceWork<'_>,
    run: SolveRunId,
) -> Result<LoadedReceipt, SolveRefusal> {
    let bytes = ledger
        .get_artifact(&completed.receipt)
        .map_err(|error| {
            report_error(
                "cli-solve-report-ledger",
                format!("reading the {} receipt failed: {error}", stage.name()),
                "repair or restore the ledger; the report reads only retained artifacts",
            )
        })?
        .ok_or_else(|| {
            report_error(
                "cli-solve-report-receipt-missing",
                format!(
                    "the {} receipt {} is not retained in this ledger",
                    stage.name(),
                    completed.receipt.to_hex()
                ),
                "resume the run in the ledger that retained its receipts",
            )
        })?;
    let charged = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    work.charge(charged)
        .map_err(|error| invocation_work_refusal(Some(run), Some(SolveStage::Report), error))?;
    let text =
        String::from_utf8(bytes).map_err(|_| shape_error(stage, "receipt bytes are not UTF-8"))?;
    let value = JsonValue::parse(&text).map_err(|error| shape_error(stage, error.to_string()))?;
    Ok(LoadedReceipt {
        stage,
        completed: *completed,
        value,
    })
}

fn required_str<'a>(
    stage: SolveStage,
    node: &'a JsonValue,
    key: &str,
) -> Result<&'a str, SolveRefusal> {
    node.str_field(key)
        .ok_or_else(|| shape_error(stage, format!("missing string field `{key}`")))
}

fn required_f64(stage: SolveStage, node: &JsonValue, key: &str) -> Result<f64, SolveRefusal> {
    node.f64_field(key)
        .ok_or_else(|| shape_error(stage, format!("missing numeric field `{key}`")))
}

fn required_first<'a>(
    stage: SolveStage,
    node: &'a JsonValue,
    key: &str,
) -> Result<&'a JsonValue, SolveRefusal> {
    node.get(key)
        .and_then(JsonValue::as_array)
        .and_then(<[JsonValue]>::first)
        .ok_or_else(|| shape_error(stage, format!("missing non-empty array `{key}`")))
}

/// Render one scalar receipt field for a summary row without inventing it:
/// numbers keep their exact spelling, strings are copied, anything else is
/// skipped by the caller.
fn scalar_text(node: &JsonValue) -> Option<String> {
    match node {
        JsonValue::Str(s) => Some(s.clone()),
        JsonValue::Number { raw, .. } => Some(raw.clone()),
        JsonValue::Bool(b) => Some(b.to_string()),
        JsonValue::Null | JsonValue::Array(_) | JsonValue::Object(_) => None,
    }
}

fn push_summary(
    summary: &mut Vec<(String, String)>,
    receipt: &JsonValue,
    label: &str,
    path: &[&str],
) {
    if let Some(text) = receipt.path(path).and_then(scalar_text) {
        summary.push((label.to_string(), text));
    }
}

fn stage_summary(stage: SolveStage, receipt: &JsonValue) -> Vec<(String, String)> {
    let mut summary = Vec::new();
    match stage {
        SolveStage::ImportVerify => {
            if let Some(entries) = receipt.get("entries").and_then(JsonValue::as_array) {
                summary.push(("verified_imports".to_string(), entries.len().to_string()));
            }
            push_summary(&mut summary, receipt, "authority", &["authority"]);
        }
        SolveStage::Assign => {
            if let Some(regions) = receipt.get("regions").and_then(JsonValue::as_array) {
                summary.push(("regions".to_string(), regions.len().to_string()));
            }
        }
        SolveStage::MaterialResolve => {
            if let Some(bindings) = receipt.get("bindings").and_then(JsonValue::as_array) {
                summary.push(("bindings".to_string(), bindings.len().to_string()));
            }
            push_summary(&mut summary, receipt, "pack_set_root", &["pack_set_root"]);
        }
        SolveStage::FlowNetwork => {
            for (label, path) in [
                ("flow_lo", &["operating_point", "flow_lo"][..]),
                ("flow_mid", &["operating_point", "flow_mid"][..]),
                ("flow_hi", &["operating_point", "flow_hi"][..]),
                ("pressure_lo", &["operating_point", "pressure_lo"][..]),
                ("pressure_hi", &["operating_point", "pressure_hi"][..]),
                ("leakage_fraction", &["leakage_fraction"][..]),
                ("vent_count", &["vent_count"][..]),
                ("authority", &["authority"][..]),
            ] {
                push_summary(&mut summary, receipt, label, path);
                if summary
                    .last()
                    .is_none_or(|(last, _)| last.as_str() != label)
                    && path.len() > 1
                {
                    push_summary(&mut summary, receipt, label, &path[1..]);
                }
            }
        }
        SolveStage::Conduction => {
            for (label, path) in [
                ("temperature_min", &["temperature", "min"][..]),
                ("temperature_max", &["temperature", "max"][..]),
                ("temperature_unit", &["temperature_unit"][..]),
                ("iterations", &["solver", "iterations"][..]),
                ("final_residual", &["solver", "final_residual"][..]),
                ("stop_reason", &["solver", "stop_reason"][..]),
                (
                    "energy_relative_closure",
                    &["energy", "relative_closure"][..],
                ),
                ("energy_storage_w", &["energy", "storage_w"][..]),
                ("transient_final_time_s", &["transient", "final_time_s"][..]),
                ("transient_coarse_steps", &["transient", "coarse_steps"][..]),
                ("transient_fine_steps", &["transient", "fine_steps"][..]),
                ("transient_total_steps", &["transient", "total_steps"][..]),
                (
                    "transient_temporal_error_status",
                    &["transient", "temporal_error", "status"][..],
                ),
                (
                    "transient_temporal_half_width_k",
                    &["transient", "temporal_error", "estimated_half_width_k"][..],
                ),
                (
                    "transient_window_energy_residual_j",
                    &["transient", "energy", "window_residual_j"][..],
                ),
                ("elements", &["mesh", "elements"][..]),
                ("vertices", &["mesh", "vertices"][..]),
                ("interface_pairs", &["interfaces", "pair_count"][..]),
                ("adaptive_status", &["adaptive", "status"][..]),
                ("adaptive_stop", &["adaptive", "stop"][..]),
                ("adaptive_solved_meshes", &["adaptive", "solved_meshes"][..]),
                (
                    "adaptive_uniform_quality_fallbacks",
                    &["adaptive", "uniform_quality_fallbacks"][..],
                ),
                ("adaptive_tolerance_k", &["adaptive", "tolerance_k"][..]),
                (
                    "adaptive_estimated_change_k",
                    &["adaptive", "last_estimated_change_k"][..],
                ),
                ("adaptive_scope", &["adaptive", "no_claim"][..]),
                ("radiation_model", &["radiation", "model"][..]),
                (
                    "emissivity_response",
                    &["radiation", "emissivity_response"][..],
                ),
                ("radiative_out_w", &["radiation", "radiative_out_w"][..]),
                (
                    "nonlinear_radiative_out_w",
                    &["radiation", "nonlinear_radiative_out_w"][..],
                ),
                ("convective_out_w", &["radiation", "convective_out_w"][..]),
                (
                    "radiative_magnitude_share",
                    &["radiation", "radiative_magnitude_share"][..],
                ),
                ("authority", &["authority"][..]),
            ] {
                push_summary(&mut summary, receipt, label, path);
                if summary
                    .last()
                    .is_none_or(|(last, _)| last.as_str() != label)
                    && path.len() > 1
                    && path[0] != "adaptive"
                    && path[0] != "transient"
                {
                    push_summary(&mut summary, receipt, label, &path[1..]);
                }
            }
        }
        SolveStage::Qoi => {
            push_summary(&mut summary, receipt, "authority", &["authority"]);
            push_summary(
                &mut summary,
                receipt,
                "composition_identity",
                &["composition_identity"],
            );
        }
        SolveStage::Report => {}
    }
    summary
}

/// The step across every thermal joint, as the solver stored it.
fn joint_rows(conduction: &JsonValue, at_the_end: bool) -> Vec<JointReportItem> {
    conduction
        .path(&["interfaces", "fluxes"])
        .and_then(JsonValue::as_array)
        .into_iter()
        .flatten()
        .filter_map(|flux| {
            Some(JointReportItem {
                name: flux.str_field("interface")?.to_string(),
                mean_step_k: flux.f64_field("mean_jump_k")?,
                heat_w: flux.f64_field("heat_rate_a_to_b_w")?,
                area_m2: flux.f64_field("area_m2")?,
                at_the_end,
            })
        })
        .collect()
}

/// Show the readings at both ends of the binding's range, even for a steady solve.
fn material_rows(receipt: &JsonValue) -> Vec<MaterialReportItem> {
    // A transient run takes its heat capacity from the project file, so this speaks of the card only.
    const UNUSED: &str = "not read from this card";
    let Some(bindings) = receipt.get("bindings").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let missing = || "not retained in receipt".to_string();
    let pack = receipt
        .str_field("pack_set_root")
        .map_or_else(missing, str::to_string);
    bindings
        .iter()
        .map(|binding| {
            let card = match (
                binding.str_field("card_identity").or_else(|| {
                    binding
                        .path(&["card", "identity"])
                        .and_then(JsonValue::as_str)
                }),
                binding.str_field("card"),
            ) {
                (Some(name), Some(hash)) => format!("{name}; card {hash}"),
                (Some(one), None) | (None, Some(one)) => one.to_string(),
                (None, None) => missing(),
            };
            let range = binding
                .f64_field("range_lo")
                .zip(binding.f64_field("range_hi"));
            let mut conductivity = UNUSED.to_string();
            let mut specific_heat = UNUSED.to_string();
            let mut density = UNUSED.to_string();
            let mut other_values = Vec::new();
            let mut sources: Vec<&str> = Vec::new();
            for property in binding
                .get("properties")
                .or_else(|| binding.get("material_properties"))
                .and_then(JsonValue::as_array)
                .into_iter()
                .flatten()
            {
                let Some(name) = property.str_field("property") else {
                    continue;
                };
                let ends = property
                    .f64_field("value_lo")
                    .zip(property.f64_field("value_hi"));
                let reading = |unit: &str| match (ends, range) {
                    (Some((lo, hi)), _) if lo == hi => format!("{} {unit}", figure(lo)),
                    (Some((lo, hi)), Some((cold, hot))) => format!(
                        "{} at {:.1} \u{b0}C to {} at {:.1} \u{b0}C, {unit}",
                        figure(lo),
                        cold - 273.15,
                        figure(hi),
                        hot - 273.15
                    ),
                    (Some((lo, hi)), None) => format!("{} to {} {unit}", figure(lo), figure(hi)),
                    (None, _) => missing(),
                };
                // Areal heat capacity and electrical conductivity have different dimensions.
                match name {
                    CONTACT_RESISTANCE_PROPERTY => {
                        other_values.push(format!("Contact resistance {}", reading("m^2 K/W")));
                    }
                    THERMAL_CONDUCTIVITY_PROPERTY => conductivity = reading("W/(m K)"),
                    "specific-heat-capacity" => specific_heat = reading("J/(kg K)"),
                    "mass-density" => density = reading("kg/m^3"),
                    _ => continue,
                }
                if let Some(source) = property.str_field("provenance_source")
                    && !sources.contains(&source)
                {
                    sources.push(source);
                }
            }
            MaterialReportItem {
                region_name: binding
                    .str_field("target")
                    .or_else(|| {
                        binding
                            .path(&["target", "name"])
                            .and_then(JsonValue::as_str)
                    })
                    .map_or_else(missing, str::to_string),
                material_card_id: card,
                thermal_conductivity: conductivity,
                specific_heat,
                density,
                other_values,
                source_pack: if sources.is_empty() {
                    pack.clone()
                } else {
                    format!("{}; pack {pack}", sources.join("; "))
                },
            }
        })
        .collect()
}

/// Spell an arbitrary declared name as a package identity token: every byte
/// outside fs-package's identity alphabet becomes `_`, and an empty result
/// becomes `undeclared`. The original spelling stays visible in the claim
/// statement, so nothing is lost — only the machine identity is normalised.
fn identity_token(text: &str) -> String {
    let token: String = text
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric()
                || matches!(ch, '-' | '_' | '.' | '/' | ':' | '@' | '+' | '=')
            {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if token.is_empty() {
        "undeclared".to_string()
    } else {
        token
    }
}

fn provenance_from_spec(spec: &ProjectSpec) -> ReportProvenance {
    let (constellation, workspace) = spec
        .versions
        .as_ref()
        .map_or(("undeclared", "undeclared"), |v| {
            (v.constellation.as_str(), v.workspace.as_str())
        });
    let wall_budget_s = spec
        .budgets
        .as_ref()
        .map_or(0, |b| b.solve_time.value.max(0.0).floor() as u64);
    let mem_budget_bytes = spec.budgets.as_ref().map_or(0, |b| b.memory_bytes);
    ReportProvenance {
        code_version: format!(
            "fs-cli {}; project workspace {workspace}",
            env!("CARGO_PKG_VERSION")
        ),
        constellation_lock: constellation.to_string(),
        machine_fingerprint: "not retained by the solve run (roofline lanes own machine identity)"
            .to_string(),
        units_system: "coherent SI base values (m, kg, s, K); temperatures in kelvin".to_string(),
        rng_seed: spec.seeds.as_ref().map_or(0, |s| s.root),
        wall_budget_s,
        mem_budget_bytes,
    }
}

/// A numerical enclosure has authority only for its named nominal functional.
/// It does not fill any term in the separate maximum-temperature decision.
struct MeanBoundProjection {
    name: String,
    region: String,
    value_k: f64,
    lower_k: f64,
    upper_k: f64,
    error_upper_k: f64,
    producer: String,
    scope: String,
}

/// What the run proved about its hottest point: a sentence for the report's
/// reader, and the reason of the budget row that the range fills.
fn hottest_point_words(receipt: &JsonValue) -> Result<(String, String), SolveRefusal> {
    let stage = SolveStage::Conduction;
    let Some(range) = receipt.get("hottest_point") else {
        return Ok((String::new(), String::new()));
    };
    if required_str(stage, range, "schema")? != super::peak_limit::SCHEMA {
        return Err(shape_error(stage, "unsupported hottest-point range"));
    }
    if required_str(stage, range, "status")? != "bounded" {
        let sentence = format!(
            ". No guaranteed range for the hottest point: {}",
            required_str(stage, range, "reason")?
        );
        return Ok((sentence, String::new()));
    }
    let (lower, upper) = (
        required_f64(stage, range, "lower")?,
        required_f64(stage, range, "upper")?,
    );
    if !(lower.is_finite() && upper.is_finite() && lower <= upper) {
        return Err(shape_error(stage, "invalid hottest-point range"));
    }
    // Shown outward: a bound rounded to nearest could promise too much.
    let (lower, upper) = (
        (lower * 100.0).floor() / 100.0,
        (upper * 100.0).ceil() / 100.0,
    );
    let words = format!(
        "Hottest point guaranteed between {lower:.2} K and {upper:.2} K for the inputs as given"
    );
    let sentence = format!(". {words}: {}", required_str(stage, range, "scope")?);
    let reason = format!("{words}; this half-width covers that range around the reported maximum");
    Ok((sentence, reason))
}

fn mean_bound_projection(receipt: &JsonValue) -> Result<Option<MeanBoundProjection>, SolveRefusal> {
    let Some(bound) = receipt.get("volume_mean_bound") else {
        return Ok(None);
    };
    let stage = SolveStage::Conduction;
    if required_str(stage, bound, "schema")? != "frankensim.cli.volume-mean-bound.v1"
        || required_str(stage, bound, "name")? != super::mean_bound::OUTPUT
        || required_str(stage, bound, "functional")? != "region-volume-mean-temperature"
        || required_str(stage, bound, "unit")? != "K"
        || required_str(stage, bound, "authority")? != "Verified"
        || required_str(stage, bound, "producer")? != "fs-conduction::verification::region"
    {
        return Err(shape_error(
            stage,
            "unsupported regional mean-bound producer or functional",
        ));
    }
    let interval = bound
        .get("enclosure_k")
        .ok_or_else(|| shape_error(stage, "missing mean-temperature enclosure"))?;
    let result = MeanBoundProjection {
        name: required_str(stage, bound, "name")?.to_string(),
        region: required_str(stage, bound, "region")?.to_string(),
        value_k: required_f64(stage, bound, "value_k")?,
        lower_k: required_f64(stage, interval, "lower")?,
        upper_k: required_f64(stage, interval, "upper")?,
        error_upper_k: required_f64(stage, bound, "error_upper_k")?,
        producer: required_str(stage, bound, "producer")?.to_string(),
        scope: required_str(stage, bound, "scope")?.to_string(),
    };
    if ![
        result.value_k,
        result.lower_k,
        result.upper_k,
        result.error_upper_k,
    ]
    .iter()
    .all(|value| value.is_finite())
        || result.lower_k > result.upper_k
        || result.error_upper_k < 0.0
    {
        return Err(shape_error(
            stage,
            "invalid regional mean-temperature enclosure",
        ));
    }
    Ok(Some(result))
}

/// The ranges used together in the boundary solve. The half-width is for the
/// combination, so neither input gets an individual share of it.
fn boundary_inputs(spec: &ProjectSpec) -> String {
    let Some(envelope) = &spec.envelope else {
        return String::new();
    };
    let (lo, hi) = (envelope.ambient_lo.value, envelope.ambient_hi.value);
    let mut inputs = Vec::new();
    if hi > lo {
        inputs.push(format!(
            "an ambient range of {} to {} °C",
            figure(lo - 273.15),
            figure(hi - 273.15)
        ));
    }
    let tolerance = super::fan_pressure_tolerance(spec);
    if tolerance > 0.0 {
        inputs.push(format!(
            "a fan pressure tolerance of ±{}%",
            figure(100.0 * tolerance)
        ));
    }
    inputs.join(" and ")
}

/// Build the report, its JSON twin, and the evidence package from the retained
/// receipts of the completed six-stage prefix, then return them as side
/// artifacts plus the stage receipt.
#[allow(clippy::too_many_lines)]
pub(super) fn report_receipt(
    ledger: &Ledger,
    spec: &ProjectSpec,
    defaults: &[DefaultReceipt],
    state: &SolveDriverState,
    run: SolveRunId,
    project_hash: ContentHash,
    work: EvidenceWork<'_>,
) -> Result<ReportStageProduct, SolveRefusal> {
    if work.is_requested() {
        return Err(SolveRefusal::plain(
            "cli-solve-cancelled",
            "cancellation was requested before the report stage started",
            "resume the run; no report artifact was sealed",
        ));
    }
    let prefix: Vec<SolveStage> = SolveStage::ALL
        .iter()
        .copied()
        .filter(|stage| *stage != SolveStage::Report)
        .collect();
    let mut loaded = Vec::with_capacity(prefix.len());
    for stage in prefix {
        let completed = state
            .completed
            .get(stage.ordinal() as usize)
            .filter(|completed| completed.ordinal == stage.ordinal())
            .ok_or_else(|| {
                report_error(
                    "cli-solve-report-prefix",
                    format!(
                        "the report stage requires the completed {} receipt",
                        stage.name()
                    ),
                    "rerun the ordered producer prefix; report projects only completed stages",
                )
            })?;
        loaded.push(load_receipt(ledger, stage, completed, &work, run)?);
    }
    let qoi = loaded
        .iter()
        .find(|receipt| receipt.stage == SolveStage::Qoi)
        .expect("prefix includes qoi");
    let conduction = loaded
        .iter()
        .find(|receipt| receipt.stage == SolveStage::Conduction)
        .expect("prefix includes conduction");
    let materials = loaded
        .iter()
        .find(|receipt| receipt.stage == SolveStage::MaterialResolve)
        .expect("prefix includes material-resolve");
    let mean_bound = mean_bound_projection(&conduction.value)?;
    let (hottest_point, hottest_point_reason) = hottest_point_words(&conduction.value)?;
    let transient = conduction.value.get("transient");
    let time_context = if let Some(transient) = transient {
        let stage = SolveStage::Conduction;
        let final_time = required_f64(stage, transient, "final_time_s")?;
        if !matches!(
            required_str(stage, transient, "schema")?,
            "fs-cli-transient-conduction-v1" | "fs-cli-transient-enthalpy-v1"
        ) || required_str(stage, transient, "status")? != "completed"
            || required_str(stage, transient, "qoi_time")? != "final"
            || !final_time.is_finite()
            || final_time <= 0.0
        {
            return Err(shape_error(stage, "invalid transient final-time receipt"));
        }
        format!(" at final time {final_time} s")
    } else {
        String::new()
    };

    // ---- QoI receipt: the only source of every number the report states.
    let qoi_stage = SolveStage::Qoi;
    let qoi_schema = required_str(qoi_stage, &qoi.value, "schema")?;
    if qoi_schema != QOI_RECEIPT_SCHEMA {
        return Err(shape_error(
            qoi_stage,
            format!("schema `{qoi_schema}` is not `{QOI_RECEIPT_SCHEMA}`"),
        ));
    }
    let qoi_row = required_first(qoi_stage, &qoi.value, "qoi")?;
    let qoi_name = required_str(qoi_stage, qoi_row, "name")?;
    let qoi_region = required_str(qoi_stage, qoi_row, "region")?;
    let qoi_value = required_f64(qoi_stage, qoi_row, "value")?;
    let qoi_unit = required_str(qoi_stage, qoi_row, "unit")?;
    let qoi_color = required_str(qoi_stage, qoi_row, "color")?;
    let qoi_identity = required_str(qoi_stage, qoi_row, "identity")?;
    // Additional scalar rows (driver v35+: `pressure-drop`) ride beside the
    // decision QoI: rendered and packaged as Estimated, never composed into
    // the requirement.
    let mut additional = Vec::new();
    for row in qoi
        .value
        .get("qoi")
        .and_then(JsonValue::as_array)
        .map_or(&[][..], |rows| rows.get(1..).unwrap_or(&[]))
    {
        let color = required_str(qoi_stage, row, "color")?;
        if color != "estimated" {
            return Err(shape_error(
                qoi_stage,
                format!(
                    "additional QoI colour `{color}` is not the estimate-only producer's colour"
                ),
            ));
        }
        additional.push((
            required_str(qoi_stage, row, "name")?.to_string(),
            required_f64(qoi_stage, row, "value")?,
            required_str(qoi_stage, row, "unit")?.to_string(),
            required_str(qoi_stage, row, "identity")?.to_string(),
            row.get("interval")
                .and_then(JsonValue::as_array)
                .and_then(|pair| Some((pair.first()?.as_f64()?, pair.get(1)?.as_f64()?))),
            row.str_field("source").unwrap_or("").to_string(),
        ));
    }
    if qoi_color != "estimated" {
        return Err(shape_error(
            qoi_stage,
            format!("QoI colour `{qoi_color}` is not the estimate-only producer's colour"),
        ));
    }
    let requirement = required_first(qoi_stage, &qoi.value, "requirements")?;
    let requirement_id = required_str(qoi_stage, requirement, "id")?;
    let effective_limit = required_f64(qoi_stage, requirement, "effective_limit_kelvin")?;
    let required_margin = required_f64(qoi_stage, requirement, "required_margin_kelvin")?;
    let nominal_margin = required_f64(qoi_stage, requirement, "nominal_margin_kelvin")?;
    let outcome = required_str(qoi_stage, requirement, "outcome")?;
    let budget = required_first(qoi_stage, &qoi.value, "budget")?;
    let terms = budget
        .get("terms")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| shape_error(qoi_stage, "missing `budget[0].terms`"))?;
    let mut budget_items = Vec::with_capacity(terms.len());
    let mut measured_terms = 0usize;
    let mut unmeasured_terms = Vec::new();
    let mut discretization_half_width: Option<f64> = None;
    let mut parameters_half_width: Option<f64> = None;
    let radiation_sensitivity = qoi.value.path(&["model_form_sensitivity", "radiation"])
        .map(|sensitivity| -> Result<String, SolveRefusal> {
            if sensitivity.str_field("state") == Some("measured") {
                let on = required_f64(qoi_stage, sensitivity, "radiation_on_k")?;
                let off = required_f64(qoi_stage, sensitivity, "radiation_off_k")?;
                let delta = required_f64(qoi_stage, sensitivity, "delta_on_minus_off_k")?;
                Ok(format!("Radiation model-form sensitivity (Estimated): base-mesh radiation-on maximum {on} K versus radiation-off {off} K; on minus off {delta} K. This paired-model difference is not a bound on model-form error or experimental validation."))
            } else {
                Ok(format!("Radiation model-form sensitivity is unavailable: {}", required_str(qoi_stage, sensitivity, "reason")?))
            }
        }).transpose()?;
    for term in terms {
        let kind = required_str(qoi_stage, term, "kind")?;
        let term_state = required_str(qoi_stage, term, "state")?;
        // An `interval` term (QoI receipt v2) is a certified half-width: its
        // magnitude is the upper bound and its reason is the derivation the
        // producer recorded; every other state carries `value`/`reason`.
        let (value, mut reason) = if term_state == "interval" {
            let upper = term.f64_field("upper_kelvin");
            let derivation = term.get("derivation");
            let method = derivation.and_then(|d| d.str_field("method")).unwrap_or("");
            let status = derivation
                .and_then(|d| d.str_field("ladder_status"))
                .unwrap_or("");
            let rungs = derivation.and_then(|d| d.f64_field("rungs")).unwrap_or(0.0);
            let reason = if kind == "discretization" && status == "adaptive-enrichment" {
                format!(
                    "half-width in kelvin from goal-oriented adaptive refinement ({rungs} solved meshes): {method}, Richardson at an assumed order >= 1 against a uniform enrichment"
                )
            } else if kind == "discretization" && status == super::peak_limit::STATUS {
                hottest_point_reason.clone()
            } else if kind == "discretization" {
                format!(
                    "half-width in kelvin from the conduction stage's uniform h-ladder: {method} ({status}) over {rungs} rungs"
                )
            } else {
                format!("Estimated half-width in kelvin: {method}")
            };
            (upper, reason)
        } else {
            (
                term.f64_field("value"),
                term.str_field("reason").unwrap_or("").to_string(),
            )
        };
        if kind == "model-form"
            && let Some(sensitivity) = &radiation_sensitivity
        {
            reason.push_str("; ");
            reason.push_str(sensitivity);
        }
        if term_state != "no-data" && value.is_none() {
            return Err(shape_error(
                qoi_stage,
                format!("term `{kind}` is `{term_state}` but carries no magnitude"),
            ));
        }
        if value.is_some() {
            measured_terms += 1;
        } else {
            unmeasured_terms.push(kind.to_string());
        }
        if kind == "discretization" && term_state == "interval" {
            discretization_half_width = value;
        }
        if kind == "parameters" && term_state == "interval" {
            parameters_half_width = value;
        }
        budget_items.push(BudgetTermItem {
            qoi: qoi_name.to_string(),
            kind: kind.to_string(),
            state: term_state.to_string(),
            value,
            reason,
            owner: term.str_field("owner").unwrap_or("").to_string(),
        });
    }
    let mut attribution_items: Vec<BudgetAttributionItem> = Vec::new();
    let mut next_action_items: Vec<NextActionItem> = Vec::new();
    if budget_items.len() == fs_evidence::uncertainty::EngineeringUncertaintyKind::ALL.len() {
        let mut reconstructed_terms = Vec::with_capacity(budget_items.len());
        for item in &budget_items {
            if let Some(kind) = fs_evidence::uncertainty::EngineeringUncertaintyKind::ALL
                .into_iter()
                .find(|candidate| candidate.name() == item.kind)
            {
                let role = if item.owner.trim().is_empty() {
                    item.kind.as_str()
                } else {
                    item.owner.as_str()
                };
                let provenance = fs_evidence::uncertainty::UncertaintyArtifactRef::new(
                    role,
                    hash_bytes(item.kind.as_bytes()),
                )
                .expect("non-empty role");
                let reason = if item.reason.trim().is_empty() {
                    "retained-qoi-receipt"
                } else if item.reason.len() > fs_evidence::uncertainty::MAX_UNCERTAINTY_TEXT_BYTES {
                    let mut end = fs_evidence::uncertainty::MAX_UNCERTAINTY_TEXT_BYTES;
                    while !item.reason.is_char_boundary(end) {
                        end -= 1;
                    }
                    &item.reason[..end]
                } else {
                    item.reason.as_str()
                };
                let term_value = match (item.state.as_str(), item.value) {
                    ("negligible", _) => fs_evidence::uncertainty::TermValue::negligible(reason),
                    (_, Some(half_width)) => {
                        let hw = half_width.abs();
                        fs_evidence::uncertainty::TermValue::interval(0.0, hw)
                    }
                    _ => fs_evidence::uncertainty::TermValue::unknown(reason),
                };
                if let Ok(term_value) = term_value
                    && let Ok(term) = fs_evidence::uncertainty::EngineeringUncertaintyTerm::try_new(
                        kind, term_value, provenance,
                    )
                {
                    reconstructed_terms.push(term);
                }
            }
        }
        if let Ok(reconstructed_budget) =
            fs_evidence::uncertainty::EngineeringUncertaintyBudget::try_new(
                qoi_name,
                qoi_unit,
                reconstructed_terms,
            )
            && let Ok(scalar_requirement) = fs_evidence::uncertainty::ScalarRequirement::try_new(
                &hash_bytes(requirement_id.as_bytes()).to_hex(),
                qoi_name,
                qoi_unit,
                fs_evidence::uncertainty::RequirementRelation::AtMost,
                effective_limit - required_margin,
                fs_evidence::uncertainty::UncertaintyArtifactRef::new(
                    "retained-requirement",
                    hash_bytes(requirement_id.as_bytes()),
                )
                .expect("non-empty role"),
            )
            && let Ok(compliance_verdict) =
                reconstructed_budget.assess_requirement(qoi_value, &scalar_requirement, &[])
        {
            if let Ok(attribution) =
                reconstructed_budget.attribute_requirement(qoi_value, &scalar_requirement, &[])
            {
                for entry in attribution
                    .known_budget_ranked()
                    .iter()
                    .chain(attribution.unknown_budget().iter())
                {
                    match entry.contribution() {
                        fs_evidence::uncertainty::BudgetContribution::Known {
                            conservative_half_width,
                            share_of_known,
                        } => {
                            attribution_items.push(BudgetAttributionItem {
                                group: entry.group().label().to_string(),
                                state: "known".to_string(),
                                half_width: Some(*conservative_half_width),
                                share_of_known: *share_of_known,
                                reason: if entry.group().label() == "source:boundary-conditions"
                                    && *conservative_half_width > 0.0
                                {
                                    boundary_inputs(spec)
                                } else {
                                    String::new()
                                },
                            });
                        }
                        fs_evidence::uncertainty::BudgetContribution::Unknown { reason } => {
                            attribution_items.push(BudgetAttributionItem {
                                group: entry.group().label().to_string(),
                                state: "unknown".to_string(),
                                half_width: None,
                                share_of_known: None,
                                reason: reason.clone(),
                            });
                        }
                    }
                }
            }
            let cost_ctx = crate::voi_settle::cooling_context_from_json(
                Some(&conduction.value),
                Some(spec),
                None,
            );
            next_action_items.extend(crate::voi_settle::build_report_next_actions(
                &compliance_verdict,
                qoi_name,
                qoi_unit,
                &cost_ctx,
            ));
        }
    }
    let lineage = qoi
        .value
        .get("lineage")
        .ok_or_else(|| shape_error(qoi_stage, "missing `lineage`"))?;
    let lineage_project = required_str(qoi_stage, lineage, "project")?;
    if lineage_project != project_hash.to_hex() {
        return Err(shape_error(
            qoi_stage,
            format!(
                "lineage project `{lineage_project}` is not this run's project `{}`",
                project_hash.to_hex()
            ),
        ));
    }
    let lineage_conduction_receipt = required_str(qoi_stage, lineage, "conduction_receipt")?;
    if lineage_conduction_receipt != conduction.completed.receipt.to_hex() {
        return Err(shape_error(
            qoi_stage,
            "lineage conduction receipt does not match the completed conduction stage",
        ));
    }
    let lineage_solution = required_str(qoi_stage, lineage, "conduction_solution")?;
    let composition_identity = required_str(qoi_stage, &qoi.value, "composition_identity")?;

    // ---- Report structure.
    let project_name = spec
        .metadata
        .as_ref()
        .map_or("(unnamed project)", |m| m.name.as_str());
    let run_hex = run.to_hex();
    let mut report = EngineeringReport::new(run_hex.clone(), project_name)
        .with_provenance(provenance_from_spec(spec))
        .with_qoi(QoiReportItem {
            name: qoi_name.to_string(),
            description: format!(
                "region `{qoi_region}` spatial maximum temperature{time_context} from the request-selective conduction producer{hottest_point}"
            ),
            nominal_value: qoi_value,
            unit: qoi_unit.to_string(),
            color: Color::Estimated {
                estimator: QOI_RECEIPT_SCHEMA.to_string(),
                dispersion: f64::NAN,
            },
            discretization_error: discretization_half_width.unwrap_or(f64::NAN),
            parameter_uncertainty: parameters_half_width.unwrap_or(f64::NAN),
            surrogate_error: f64::NAN,
            // The QoI receipt states a number only when every term is bounded.
            total_uncertainty_budget: budget.f64_field("total").unwrap_or(f64::NAN),
            source_root: qoi_identity.to_string(),
        })
        .with_requirement(RequirementReportItem {
            id: requirement_id.to_string(),
            qoi: qoi_name.to_string(),
            region: qoi_region.to_string(),
            effective_limit,
            required_margin,
            nominal_margin,
            unit: "kelvin".to_string(),
            outcome: outcome.to_string(),
            decision_headroom: if outcome == "indeterminate" && !unmeasured_terms.is_empty() {
                fs_evidence::uncertainty::sum_known_half_widths(
                    budget_items.iter().filter_map(|term| term.value),
                )
                .map(|known| nominal_margin - required_margin - known)
            } else {
                None
            },
            unmeasured_terms,
        });
    for (name, value, unit, identity, half_width, source) in &additional {
        report = report.with_qoi(QoiReportItem {
            name: name.clone(),
            description: match half_width {
                Some((lo, hi)) => format!(
                    "{source}{time_context}; interval [{lo}, {hi}] {unit}; reported beside the decision QoI, no requirement composed"
                ),
                None => format!("{source}{time_context}; reported beside the decision QoI, no requirement composed"),
            },
            nominal_value: *value,
            unit: unit.clone(),
            color: Color::Estimated {
                estimator: QOI_RECEIPT_SCHEMA.to_string(),
                dispersion: f64::NAN,
            },
            discretization_error: f64::NAN,
            parameter_uncertainty: f64::NAN,
            surrogate_error: f64::NAN,
            total_uncertainty_budget: f64::NAN,
            source_root: identity.clone(),
        });
    }
    if let Some(bound) = &mean_bound {
        report = report.with_qoi(QoiReportItem {
            name: bound.name.clone(),
            description: format!(
                "region `{}` volume mean; numerical enclosure [{}, {}] K; combined numerical error upper {} K; {}",
                bound.region, bound.lower_k, bound.upper_k, bound.error_upper_k, bound.scope,
            ),
            nominal_value: bound.value_k,
            unit: "K".to_string(),
            // Projection of the admitted numerical producer's retained interval.
            color: Color::Verified { lo: bound.lower_k, hi: bound.upper_k },
            // The enclosure combines spatial, algebraic, and outward-arithmetic
            // effects; it is not a separately measured discretization term.
            discretization_error: f64::NAN,
            parameter_uncertainty: f64::NAN,
            surrogate_error: f64::NAN,
            total_uncertainty_budget: f64::NAN,
            source_root: conduction.completed.receipt.to_hex(),
        }).with_no_claim(NoClaimItem {
            component: bound.name.clone(),
            status: "Verified nominal numerical interval; physical uncertainty unknown".to_string(),
            statement: bound.scope.clone(),
        });
    }
    if let Some(convergence) = ladder_convergence(&conduction.value, qoi_name, qoi_unit, qoi_value)
    {
        report = report.with_convergence(convergence);
    }
    for item in budget_items {
        report = report.with_budget_term(item);
    }
    for item in attribution_items {
        report = report.with_budget_attribution(item);
    }
    for item in next_action_items {
        report = report.with_next_action(item);
    }
    if let Some(no_claim) = conduction
        .value
        .path(&["radiation", "no_claim"])
        .and_then(JsonValue::as_str)
    {
        report = report.with_no_claim(NoClaimItem {
            component: "surface radiation".to_string(),
            status: "Estimated".to_string(),
            statement: no_claim.to_string(),
        });
    }
    if let Some(transient) = transient {
        report = report.with_no_claim(NoClaimItem {
            component: "transient conduction".to_string(),
            status: "Estimated".to_string(),
            statement: required_str(SolveStage::Conduction, transient, "no_claim")?.to_string(),
        });
    }
    for receipt in &loaded {
        report = report.with_stage(StageReceiptItem {
            stage: receipt.stage.name().to_string(),
            ordinal: receipt.completed.ordinal,
            receipt_hash: receipt.completed.receipt.to_hex(),
            summary: stage_summary(receipt.stage, &receipt.value),
        });
        if let Some(no_claim) = receipt.value.str_field("no_claim") {
            report = report.with_no_claim(NoClaimItem {
                component: receipt.stage.name().to_string(),
                status: receipt
                    .value
                    .str_field("authority")
                    .unwrap_or("retained")
                    .to_string(),
                statement: no_claim.to_string(),
            });
        }
    }
    for material in material_rows(&materials.value) {
        report = report.with_material(material);
    }
    for joint in joint_rows(&conduction.value, transient.is_some()) {
        report = report.with_joint(joint);
    }
    for (label, hash) in [
        ("project canonical source", project_hash.to_hex()),
        ("conduction solution field", lineage_solution.to_string()),
        ("conduction receipt", lineage_conduction_receipt.to_string()),
        ("QoI receipt", qoi.completed.receipt.to_hex()),
        ("requirement composition", composition_identity.to_string()),
    ] {
        report = report.with_lineage(LineageItem {
            label: label.to_string(),
            hash,
        });
    }
    report = report
        .with_no_claim(NoClaimItem {
            component: "report".to_string(),
            status: "projection".to_string(),
            statement: if measured_terms == terms.len() {
                format!(
                    "this report projects retained stage receipts and adds no physical, numerical, or validation authority; the QoI is an Estimated candidate with all {measured_terms} uncertainty terms measured (Estimated), so the requirement outcome `{outcome}` is an Estimated decision from the conservative linear budget sum, not a certificate; no DWR bound, corpus validation, or L3/L4 maturity is claimed"
                )
            } else {
                format!(
                    "this report projects retained stage receipts and adds no physical, numerical, or validation authority; the QoI is an Estimated candidate with {measured_terms} of {} uncertainty terms measured (Estimated) and the rest NO-DATA; no DWR bound, corpus validation, or L3/L4 maturity is claimed, and while any term is NO-DATA no binary compliance verdict is claimed",
                    terms.len()
                )
            },
        })
        .with_replay_command(format!(
            "frankensim solve <project.fsim> <ledger> --materials <pack>   # project canonical hash {}; run {run_hex}",
            project_hash.to_hex()
        ));
    if let Err(violations) = audit_default_receipts(defaults) {
        let detail = violations
            .iter()
            .map(|v| format!("{}: {}", v.code, v.what))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(shape_error(
            SolveStage::Report,
            format!("report failed default-policy audit before sealing: {detail}"),
        ));
    }
    for receipt in defaults {
        report = report.with_default_applied(DefaultAppliedItem {
            field: receipt.field.clone(),
            value: receipt.value.clone(),
            rationale: receipt.rationale.to_string(),
        });
    }
    if let Err(violations) = report.audit_no_naked_scalars() {
        let detail = violations
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ");
        return Err(shape_error(
            SolveStage::Report,
            format!("report failed no-naked-scalar audit before sealing: {detail}"),
        ));
    }
    report.uses_surrogate = Some(false);
    let json = report.render_json();
    // Project the retained decision in the same way as `run` and `explain`.
    // In particular, do not make a second pass/fail decision from rounded cells.
    report.answers = crate::run_answer::cooling_verdicts(&json)
        .filter(|lines| lines.len() == report.requirements.len())
        .ok_or_else(|| shape_error(SolveStage::Report, "missing cooling verdict".to_owned()))?;
    let html = report.render_html();
    let content_hash = report.content_hash();

    // ---- Evidence package: one Estimated claim per retained statement.
    // Package identities admit only `[A-Za-z0-9-_./:@+=]` (fs-package's
    // identity policy), so provenance and claim ids are spelled as tokens.
    let (constellation, workspace) = spec
        .versions
        .as_ref()
        .map_or(("undeclared", "undeclared"), |v| {
            (v.constellation.as_str(), v.workspace.as_str())
        });
    let package = EvidencePackage::new(Provenance::new(
        format!(
            "fs-cli@{}+workspace={}",
            env!("CARGO_PKG_VERSION"),
            identity_token(workspace)
        ),
        identity_token(constellation),
    ))
    .with_claim(Claim::estimated(
        format!("qoi.{}.{}", identity_token(qoi_name), identity_token(qoi_region)),
        format!(
            "{qoi_name} in region `{qoi_region}`{time_context} = {qoi_value} {qoi_unit}; estimate-only candidate from {QOI_RECEIPT_SCHEMA} with {measured_terms} of {} engineering-uncertainty terms measured (Estimated){} (receipt {})",
            terms.len(),
            if measured_terms == terms.len() { "" } else { " and the rest NO-DATA" },
            qoi.completed.receipt.to_hex()
        ),
        QOI_RECEIPT_SCHEMA,
        f64::INFINITY,
    ))
    .with_claim(Claim::estimated(
        format!(
            "requirement.{}.{}",
            identity_token(qoi_name),
            identity_token(qoi_region)
        ),
        format!(
            "requirement outcome `{outcome}`{time_context}: effective limit {effective_limit} K, required margin {required_margin} K, nominal margin {nominal_margin} K (composition {composition_identity})"
        ),
        QOI_RECEIPT_SCHEMA,
        f64::INFINITY,
    ));
    let mut package = package;
    for (name, value, unit, identity, _, source) in &additional {
        package = package.with_claim(Claim::estimated(
            format!("qoi.{}", identity_token(name)),
            format!(
                "{name}{time_context} = {value} {unit}; {source}, estimate-only, no requirement composed (identity {identity}, receipt {})",
                qoi.completed.receipt.to_hex()
            ),
            QOI_RECEIPT_SCHEMA,
            f64::INFINITY,
        ));
    }
    if let Some(bound) = &mean_bound {
        // The standalone checker's deny-all policy cannot authenticate a new
        // source certificate. Retain the solver's statement and exact source
        // address without inventing an independent verification capability.
        package = package.with_claim(Claim::estimated(
            format!("qoi.{}.{}", identity_token(&bound.name), identity_token(&bound.region)),
            format!(
                "{} in region `{}`: candidate mean {} K; {} reports a nominal numerical enclosure [{}, {}] K and absolute numerical error upper {} K (conduction receipt {}). {} This package preserves that solver-reported enclosure; its standalone checker does not independently reverify the continuum bound or authenticate its source.",
                bound.name, bound.region, bound.value_k, bound.producer, bound.lower_k,
                bound.upper_k, bound.error_upper_k, conduction.completed.receipt.to_hex(), bound.scope,
            ),
            "retained-nominal-mean-enclosure",
            f64::INFINITY,
        ));
    }
    let package_root = package.try_merkle_root().map_err(|error| {
        report_error(
            "cli-solve-report-package",
            format!("the evidence package did not seal: {error}"),
            "report the packaging defect; no partial package is retained",
        )
    })?;
    let package_json = package.to_json().map_err(|error| {
        report_error(
            "cli-solve-report-package",
            format!("the evidence package did not serialize: {error}"),
            "report the packaging defect; no partial package is retained",
        )
    })?;
    let checked = EvidencePackage::from_json(&package_json).map_err(|error| {
        report_error(
            "cli-solve-report-package-check",
            format!("the sealed package does not round-trip: {error}"),
            "report the packaging defect; the checker must accept the exact retained bytes",
        )
    })?;
    let check = check_package(&checked);
    if !check.passed() || check.merkle_root() != package_root {
        return Err(report_error(
            "cli-solve-report-package-check",
            "the solver-free checker refused the package this stage sealed",
            "report the packaging defect; a package the checker refuses is never retained",
        ));
    }

    // ---- Retain.
    let html_bytes = html.into_bytes();
    let json_bytes = json.into_bytes();
    let package_bytes = package_json.into_bytes();
    let total = html_bytes.len() + json_bytes.len() + package_bytes.len();
    work.charge(u64::try_from(total).unwrap_or(u64::MAX))
        .map_err(|error| invocation_work_refusal(Some(run), Some(SolveStage::Report), error))?;
    let html_hash = hash_bytes(&html_bytes);
    let json_hash = hash_bytes(&json_bytes);
    let package_hash = hash_bytes(&package_bytes);
    let receipt = format!(
        "{{\"schema\":{},\"run\":{},\"stage\":\"report\",\"project_hash\":{},\"report_html\":{},\"report_json\":{},\"report_content_hash\":{},\"package\":{},\"package_root\":{},\"checker\":{{\"passed\":true,\"protocol\":{}}},\"qoi_count\":{},\"verdict\":{},\"budget_terms_measured\":{measured_terms},\"budget_terms_total\":{},\"sources\":{{\"qoi_receipt\":{},\"conduction_receipt\":{},\"material_receipt\":{}}},\"authority\":\"projection-of-retained-receipts\",\"no_claim\":\"the report and package project retained stage receipts and add no physical, numerical, or validation authority; every claim keeps the colour its producer recorded (Estimated, unbounded dispersion)\"}}",
        json_string(REPORT_RECEIPT_SCHEMA),
        json_string(&run_hex),
        json_string(&project_hash.to_hex()),
        json_string(&html_hash.to_hex()),
        json_string(&json_hash.to_hex()),
        json_string(&content_hash.to_hex()),
        json_string(&package_hash.to_hex()),
        json_string(&package_root.to_hex()),
        fs_checker::CHECKER_PROTOCOL_VERSION,
        1 + additional.len() + usize::from(mean_bound.is_some()),
        json_string(outcome),
        terms.len(),
        json_string(&qoi.completed.receipt.to_hex()),
        json_string(&conduction.completed.receipt.to_hex()),
        json_string(&materials.completed.receipt.to_hex()),
    );
    Ok(ReportStageProduct {
        receipt,
        artifacts: vec![
            RetainedSideArtifact {
                kind: REPORT_HTML_KIND,
                artifact: html_hash,
                bytes: html_bytes,
            },
            RetainedSideArtifact {
                kind: REPORT_JSON_KIND,
                artifact: json_hash,
                bytes: json_bytes,
            },
            RetainedSideArtifact {
                kind: EVIDENCE_PACKAGE_KIND,
                artifact: package_hash,
                bytes: package_bytes,
            },
        ],
    })
}

/// The exact retained bytes of a completed run, for the export verbs.
#[derive(Debug)]
pub(crate) struct CompletedRunExport {
    /// Run id, hex.
    pub(crate) run: String,
    /// Canonical project identity bound into the completed driver state.
    pub(crate) project_hash: String,
    /// `(stage, op id, receipt hash hex)` for every completed stage.
    pub(crate) stages: Vec<(&'static str, i64, String)>,
    /// The report stage receipt (JSON text).
    pub(crate) report_receipt: String,
    /// How the retained run was proven before export (`ResumeProof::as_str`).
    pub(crate) verification: &'static str,
    /// Retained HTML report bytes.
    pub(crate) report_html: Vec<u8>,
    /// Retained JSON twin bytes.
    pub(crate) report_json: Vec<u8>,
    /// Retained evidence package bytes (format-9 JSON).
    pub(crate) package_json: Vec<u8>,
    /// The published conduction field as VTU, named by the conduction
    /// receipt's `field_artifact` and re-hashed on read.
    pub(crate) field_vtu: Option<Vec<u8>>,
}

/// Locate a completed run through the resume loader and return the exact
/// artifacts its report stage retained.
///
/// # Errors
/// [`SolveRefusal`] when the run id is malformed, unknown, incomplete, or when
/// the report stage's retained artifacts cannot be read back byte-for-byte.
pub(crate) fn load_completed_run(
    ledger: &Ledger,
    run_id_hex: &str,
) -> Result<CompletedRunExport, SolveRefusal> {
    let run = SolveRunId::parse_hex(run_id_hex).ok_or_else(|| {
        SolveRefusal::plain(
            "cli-solve-run-id",
            format!("`{run_id_hex}` is not a 64-hex run id"),
            "pass the run id printed by `frankensim solve`",
        )
    })?;
    let gate = CancelGate::new_clock_free();
    let invocation = InvocationWorkLedger::default();
    let work = EvidenceWork::new(&gate, None, &invocation);
    let VerifiedResume {
        state,
        last_expected_edges,
        ..
    } = {
        let t_state = std::time::Instant::now();
        let loaded = load_latest_state(ledger, run, work, ResumeProof::SealedEvidence)?;
        if std::env::var_os("FS_CLI_TRACE_EXPORT").is_some() {
            eprintln!(
                "TRACE export: load_latest_state {:.3}s",
                t_state.elapsed().as_secs_f64()
            );
        }
        loaded
    };
    if state.completed.len() < SolveStage::ALL.len() {
        let next =
            SolveStage::from_ordinal(u32::try_from(state.completed.len()).unwrap_or(u32::MAX))
                .map_or("unknown", SolveStage::name);
        return Err(SolveRefusal::plain(
            "cli-report-run-incomplete",
            format!(
                "run `{run_id_hex}` completed {} of {} stages; the report stage has not executed (next stage: {next})",
                state.completed.len(),
                SolveStage::ALL.len()
            ),
            format!(
                "resume with `frankensim solve --resume {run_id_hex} <ledger>` and rerun the export"
            ),
        ));
    }
    let report_stage = state
        .completed
        .get(SolveStage::Report.ordinal() as usize)
        .filter(|completed| completed.ordinal == SolveStage::Report.ordinal())
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-report-run-incomplete",
                format!("run `{run_id_hex}` has no sealed report stage"),
                format!("resume with `frankensim solve --resume {run_id_hex} <ledger>`"),
            )
        })?;
    let ledger_refusal = |what: String| {
        SolveRefusal::plain(
            "cli-report-ledger",
            what,
            "repair or restore the ledger; exports read only retained artifacts",
        )
    };
    let receipt_bytes = ledger
        .get_artifact(&report_stage.receipt)
        .map_err(|error| ledger_refusal(format!("reading the report receipt failed: {error}")))?
        .ok_or_else(|| ledger_refusal("the report receipt is not retained".to_string()))?;
    let edges = ledger
        .op_artifact_edges_bounded(report_stage.op_id, EDGE_SCAN_CAP)
        .map_err(|error| ledger_refusal(format!("reading the report op edges failed: {error}")))?;
    if edges.truncated {
        return Err(ledger_refusal(format!(
            "the report op exceeds the {EDGE_SCAN_CAP}-edge verification cap"
        )));
    }
    require_authenticated_report_snapshot(
        run,
        report_stage.op_id,
        report_stage.receipt,
        &receipt_bytes,
        &edges.edges,
        &last_expected_edges,
        work,
        SolveStage::Report.ordinal() as usize,
    )?;
    let report_receipt = String::from_utf8(receipt_bytes)
        .map_err(|_| ledger_refusal("the report receipt is not UTF-8".to_string()))?;
    let mut report_html = None;
    let mut report_json = None;
    let mut package_json = None;
    for edge in &edges.edges {
        if edge.role != EdgeRole::Out {
            continue;
        }
        let Some(info) = ledger
            .artifact_info(&edge.artifact)
            .map_err(|error| ledger_refusal(format!("reading artifact info failed: {error}")))?
        else {
            continue;
        };
        let slot = match info.kind.as_str() {
            REPORT_HTML_KIND => &mut report_html,
            REPORT_JSON_KIND => &mut report_json,
            EVIDENCE_PACKAGE_KIND => &mut package_json,
            _ => continue,
        };
        let bytes = ledger
            .get_artifact(&edge.artifact)
            .map_err(|error| ledger_refusal(format!("reading a report artifact failed: {error}")))?
            .ok_or_else(|| ledger_refusal("a report artifact is not retained".to_string()))?;
        if hash_bytes(&bytes) != edge.artifact {
            return Err(ledger_refusal(format!(
                "retained artifact {} does not hash to its recorded identity",
                edge.artifact.to_hex()
            )));
        }
        if slot.replace(bytes).is_some() {
            return Err(ledger_refusal(format!(
                "the report op retained more than one `{}` artifact",
                info.kind
            )));
        }
    }
    let (Some(report_html), Some(report_json), Some(package_json)) =
        (report_html, report_json, package_json)
    else {
        return Err(ledger_refusal(
            "the report op did not retain all of html, json twin, and package".to_string(),
        ));
    };
    let mut field_vtu = None;
    if let Some(conduction) = state
        .completed
        .get(SolveStage::Conduction.ordinal() as usize)
        .filter(|completed| completed.ordinal == SolveStage::Conduction.ordinal())
    {
        let receipt = ledger
            .get_artifact(&conduction.receipt)
            .map_err(|error| {
                ledger_refusal(format!("reading the conduction receipt failed: {error}"))
            })?
            .ok_or_else(|| ledger_refusal("the conduction receipt is not retained".to_string()))?;
        let named = std::str::from_utf8(&receipt)
            .ok()
            .and_then(|text| text.split("\"field_artifact\":\"").nth(1))
            .and_then(|rest| rest.get(..64))
            .map(str::to_string);
        if let Some(named) = named {
            let edges = ledger
                .op_artifact_edges_bounded(conduction.op_id, EDGE_SCAN_CAP)
                .map_err(|error| {
                    ledger_refusal(format!("reading the conduction op edges failed: {error}"))
                })?;
            for edge in &edges.edges {
                if edge.role != EdgeRole::Out || edge.artifact.to_hex() != named {
                    continue;
                }
                let bytes = ledger
                    .get_artifact(&edge.artifact)
                    .map_err(|error| ledger_refusal(format!("reading the field failed: {error}")))?
                    .ok_or_else(|| {
                        ledger_refusal("the published field is not retained".to_string())
                    })?;
                if hash_bytes(&bytes) != edge.artifact {
                    return Err(ledger_refusal(
                        "the retained field does not hash to its recorded identity".to_string(),
                    ));
                }
                field_vtu = Some(bytes);
            }
            if field_vtu.is_none() {
                return Err(ledger_refusal(format!(
                    "the conduction receipt names field {named}, which its op did not retain"
                )));
            }
        }
    }
    let stages = state
        .completed
        .iter()
        .map(|completed| {
            (
                SolveStage::from_ordinal(completed.ordinal).map_or("unknown", SolveStage::name),
                completed.op_id,
                completed.receipt.to_hex(),
            )
        })
        .collect();
    Ok(CompletedRunExport {
        run: run.to_hex(),
        project_hash: ContentHash(state.project).to_hex(),
        stages,
        report_receipt,
        report_html,
        report_json,
        package_json,
        field_vtu,
        verification: ResumeProof::SealedEvidence.as_str(),
    })
}

#[allow(clippy::too_many_arguments)]
fn require_authenticated_report_snapshot(
    run: SolveRunId,
    op: i64,
    expected_receipt: ContentHash,
    receipt_bytes: &[u8],
    edges: &[OpArtifactEdge],
    expected_edges: &[(EdgeRole, ContentHash)],
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<(), SolveRefusal> {
    if hash_bytes(receipt_bytes) != expected_receipt {
        return Err(SolveRefusal::plain(
            "cli-report-ledger",
            "the reread report receipt does not hash to the identity re-attested by resume",
            "repair or restore the ledger; exports never follow a substituted report snapshot",
        ));
    }
    require_exact_edges(
        run,
        SolveStage::Report,
        op,
        edges,
        expected_edges,
        work,
        candidate_index,
    )
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;

    #[test]
    fn reread_report_snapshot_refuses_receipt_and_edge_substitution() {
        let run = SolveRunId::parse_hex(&"11".repeat(32)).expect("run id");
        let receipt = hash_bytes(b"sealed report receipt");
        let output = hash_bytes(b"sealed report output");
        let expected_edges = [(EdgeRole::Out, receipt), (EdgeRole::Out, output)];
        let edges = [
            OpArtifactEdge {
                role: EdgeRole::Out,
                artifact: receipt,
            },
            OpArtifactEdge {
                role: EdgeRole::Out,
                artifact: output,
            },
        ];
        let gate = CancelGate::new_clock_free();
        let work = EvidenceWork::unmetered(&gate, None);

        require_authenticated_report_snapshot(
            run,
            7,
            receipt,
            b"sealed report receipt",
            &edges,
            &expected_edges,
            work,
            SolveStage::Report.ordinal() as usize,
        )
        .expect("the authenticated reread is accepted");

        let receipt_error = require_authenticated_report_snapshot(
            run,
            7,
            receipt,
            b"substituted report receipt",
            &edges,
            &expected_edges,
            work,
            SolveStage::Report.ordinal() as usize,
        )
        .expect_err("a substituted receipt is refused");
        assert_eq!(receipt_error.code, "cli-report-ledger");

        let substituted_edges = [
            edges[0],
            OpArtifactEdge {
                role: EdgeRole::Out,
                artifact: hash_bytes(b"substituted report output"),
            },
        ];
        require_authenticated_report_snapshot(
            run,
            7,
            receipt,
            b"sealed report receipt",
            &substituted_edges,
            &expected_edges,
            work,
            SolveStage::Report.ordinal() as usize,
        )
        .expect_err("a substituted edge set is refused");
    }
}
