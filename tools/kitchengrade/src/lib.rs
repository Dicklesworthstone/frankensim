//! `kitchengrade` — The Kitchen Ruler (bead `frankensim-kdt-root-pgmp3.9.1`, KM8.1).
//!
//! Standalone, pure-Rust, zero-dependency deterministic grader for Commercial Kitchen Digital
//! Twins implementing:
//! - Dual repeatability rulers (`strict` repeat-trial & `loose` cross-load/day) across all 13
//!   physical kitchen metrics (`core_rmse_c`, `surface_rmse_c`, `recovery_time_s`,
//!   `yield_loss_pct`, `energy_kwh`, `sog_out_min`, `walkin_peak_f`, `hood_capture_pct`,
//!   `dock_out_p90_min`, `occupancy_iou`, an appliance cooking test's
//!   `production_capacity_kg_h` and `cooking_efficiency_pct`, and a hood test's
//!   `capture_exhaust_cfm`);
//! - Conservation residual ruler (`KQ0` relative energy/mass/elemental defect ceiling `<= 1e-9`);
//! - Three mandatory null baselines (`static-nameplate`, `lumped-const-h`, `fldt-stub-v0`) computed
//!   from scenario physical inputs — no null baseline can earn a verified grade;
//! - Explicit red grader refusals (`ProbeDetached`, `CameraOccludedBelow70Pct`,
//!   `ScaleTareDrift`, `HoldoutLeakageDetected`, `PeakNormalizedTraceDetected`);
//! - Zero peak-normalization enforcement (raw SI units only);
//! - Holdout manifest validation (`>= 25%` permanently locked held-out scenarios);
//! - Deterministic SHA-256 tamper-evident JSONL grade ledger emission & verification;
//! - Grade-request files ([`request`]) that a model run writes and `kitchengrade grade` seals.

pub mod holdout;
pub mod json;
pub mod ledger;
pub mod nulls;
pub mod request;
pub mod ruler;
pub mod sha256;

use crate::holdout::{HoldoutManifest, ScenarioPartition};
use crate::ledger::{
    GradeProvenance, GradeReceipt, GradeVerdict, NullBaselineSummary, NullMargin, QualificationTier,
};
use crate::nulls::{NullBaselineKind, NullPrediction, ScenarioPhysicalInputs, evaluate_all_nulls};
use crate::ruler::{
    ConservationAudit, GraderRefusal, MetricGrade, MetricKind, PhysicalTrace, RefusalCode,
    RepeatabilityRuler, RulerVerdict, SiUnit, TelemetryHealth, check_telemetry_health,
    composite_normalized_error, compute_rmse, validate_raw_si_trace, verify_timestamp_alignment,
};
use crate::sha256::sha256_hex;
use std::collections::BTreeMap;

/// Scalar physical observables (all raw SI or physical engineering units, never peak-normalized).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScalarObservables {
    /// Appliance recovery time `[s]`.
    pub recovery_time_s: Option<f64>,
    /// Cook/moisture yield loss `[%]`.
    pub yield_loss_pct: Option<f64>,
    /// Cumulative energy draw `[J]` (converted to kWh via `/ 3_600_000.0`).
    pub energy_j: Option<f64>,
    /// Crust sog-out time `[s]` (converted to min via `/ 60.0`).
    pub sog_out_s: Option<f64>,
    /// Walk-in peak air temperature excursion `[K]` delta (converted to degF via `* 9.0 / 5.0`).
    pub walkin_peak_delta_k: Option<f64>,
    /// Exhaust hood capture efficiency `[%]`.
    pub hood_capture_pct: Option<f64>,
    /// Commissary dock-out P90 makespan `[min]`.
    pub dock_out_p90_min: Option<f64>,
    /// 4K virtual-frustum occupancy IoU in `[0, 1]`.
    pub occupancy_iou: Option<f64>,
    /// Appliance production rate at a cooking test's end point `[kg/s]` (converted to kg/h via
    /// `* 3_600.0`).
    pub production_rate_kg_s: Option<f64>,
    /// Appliance cooking-energy efficiency, energy to food over energy in `[%]`.
    pub cooking_efficiency_pct: Option<f64>,
    /// Hood capture-and-containment exhaust `[m^3/s]` (converted to cfm via `* CFM_PER_M3_S`).
    pub capture_exhaust_m3_s: Option<f64>,
}

/// Cubic feet per minute in one cubic metre per second (`60 / 0.3048^3`).
pub const CFM_PER_M3_S: f64 = 60.0 / (0.3048 * 0.3048 * 0.3048);

/// Complete physical outputs of a candidate simulation (or reference experiment).
#[derive(Debug, Clone, PartialEq)]
pub struct ObservableBundle {
    /// Optional raw Kelvin core temperature trace.
    pub core_temp_k: Option<PhysicalTrace>,
    /// Optional raw Kelvin surface temperature trace.
    pub surface_temp_k: Option<PhysicalTrace>,
    /// Scalar physical observables.
    pub scalars: ScalarObservables,
}

/// Complete grading request passed to [`grade_scenario`].
#[derive(Debug, Clone)]
pub struct GradeRequest {
    /// Commercial kitchen family slug.
    pub family: String,
    /// Scenario ID matching `holdout_manifest`.
    pub scenario_id: String,
    /// UTC timestamp of the graded scenario `[s]`.
    pub scenario_timestamp_utc_s: i64,
    /// Target qualification tier (`KQ0`–`KQ3`).
    pub qualification_tier: QualificationTier,
    /// Locked holdout manifest governing this family (`>= 25%` holdout).
    pub holdout_manifest: HoldoutManifest,
    /// Scenario IDs touched during model calibration (checked for holdout leakage).
    pub calibration_used_ids: Vec<String>,
    /// Physical inputs of the scenario driving all 3 mandatory null baselines.
    pub physical_inputs: ScenarioPhysicalInputs,
    /// Physical reference traces & scalar observations.
    pub reference: ObservableBundle,
    /// Candidate simulation traces & scalar predictions.
    pub candidate: ObservableBundle,
    /// Candidate `KQ0` energy/mass/elemental conservation residual audit.
    pub conservation: ConservationAudit,
    /// Dual repeatability rulers keyed by metric.
    pub rulers: BTreeMap<MetricKind, RepeatabilityRuler>,
    /// Sensor & telemetry health checks (probe attachment, camera visibility, scale tare).
    pub telemetry_health: TelemetryHealth,
    /// SHA-256 hex digest of the immutable reference dataset bytes.
    pub reference_sha256: String,
    /// Git commit SHA of the candidate simulation render.
    pub render_git_sha: String,
    /// Host identifier.
    pub host: String,
    /// Exact command line recorded into the receipt.
    pub command: Vec<String>,
}

/// Construct a candidate [`ObservableBundle`] directly from a [`NullPrediction`] so tests can
/// verify that feeding ANY null baseline as the candidate cannot earn a verified grade.
#[must_use]
pub fn bundle_from_null_prediction(
    pred: &NullPrediction,
    timestamps_s: &[f64],
    include_core: bool,
    include_surface: bool,
    ref_scalars: &ScalarObservables,
) -> ObservableBundle {
    let core_temp_k = include_core.then(|| PhysicalTrace {
        label: format!("{}-core", pred.kind.as_str()),
        timestamps_s: timestamps_s.to_vec(),
        values: pred.core_temp_k.clone(),
        unit: SiUnit::Kelvin,
        peak_normalized: false,
    });
    let surface_temp_k = include_surface.then(|| PhysicalTrace {
        label: format!("{}-surface", pred.kind.as_str()),
        timestamps_s: timestamps_s.to_vec(),
        values: pred.surface_temp_k.clone(),
        unit: SiUnit::Kelvin,
        peak_normalized: false,
    });
    let scalars = ScalarObservables {
        recovery_time_s: ref_scalars.recovery_time_s.map(|_| pred.recovery_time_s),
        yield_loss_pct: ref_scalars.yield_loss_pct.map(|_| pred.yield_loss_pct),
        energy_j: ref_scalars.energy_j.map(|_| pred.energy_j),
        sog_out_s: ref_scalars.sog_out_s.map(|_| pred.sog_out_s),
        walkin_peak_delta_k: ref_scalars
            .walkin_peak_delta_k
            .map(|_| pred.walkin_peak_delta_k),
        hood_capture_pct: ref_scalars.hood_capture_pct.map(|_| pred.hood_capture_pct),
        dock_out_p90_min: ref_scalars.dock_out_p90_min.map(|_| pred.dock_out_p90_min),
        occupancy_iou: ref_scalars.occupancy_iou.map(|_| pred.occupancy_iou),
        production_rate_kg_s: ref_scalars
            .production_rate_kg_s
            .map(|_| pred.production_rate_kg_s),
        cooking_efficiency_pct: ref_scalars
            .cooking_efficiency_pct
            .map(|_| pred.cooking_efficiency_pct),
        capture_exhaust_m3_s: ref_scalars
            .capture_exhaust_m3_s
            .map(|_| pred.capture_exhaust_m3_s),
    };
    ObservableBundle {
        core_temp_k,
        surface_temp_k,
        scalars,
    }
}

fn check_scalar_pair(
    name: &str,
    cand: f64,
    reference: f64,
    scale_factor: f64,
) -> Result<f64, GraderRefusal> {
    if !cand.is_finite() || !reference.is_finite() {
        return Err(GraderRefusal::new(
            RefusalCode::NonFiniteOrInvalidInput,
            format!("non-finite scalar observable for {name} (cand={cand}, ref={reference})"),
        ));
    }
    Ok((cand - reference).abs() * scale_factor)
}

fn check_bounded_scalar_pair(
    name: &str,
    cand: f64,
    reference: f64,
    lo: f64,
    hi: f64,
    scale_factor: f64,
) -> Result<f64, GraderRefusal> {
    if !cand.is_finite()
        || !reference.is_finite()
        || cand < lo
        || cand > hi
        || reference < lo
        || reference > hi
    {
        return Err(GraderRefusal::new(
            RefusalCode::NonFiniteOrInvalidInput,
            format!(
                "scalar observable {name} out of physical bounds [{lo}, {hi}] \
                 (cand={cand}, ref={reference})"
            ),
        ));
    }
    Ok((cand - reference).abs() * scale_factor)
}

fn compute_errors_for_bundle(
    cand: &ObservableBundle,
    reference: &ObservableBundle,
) -> Result<BTreeMap<MetricKind, f64>, GraderRefusal> {
    let mut errors = BTreeMap::new();

    if let (Some(ct), Some(rt)) = (&cand.core_temp_k, &reference.core_temp_k) {
        verify_timestamp_alignment(&ct.timestamps_s, &rt.timestamps_s, "core_temp_k")?;
        errors.insert(MetricKind::CoreRmseC, compute_rmse(&ct.values, &rt.values)?);
    }
    if let (Some(ct), Some(rt)) = (&cand.surface_temp_k, &reference.surface_temp_k) {
        verify_timestamp_alignment(&ct.timestamps_s, &rt.timestamps_s, "surface_temp_k")?;
        errors.insert(
            MetricKind::SurfaceRmseC,
            compute_rmse(&ct.values, &rt.values)?,
        );
    }

    let cs = &cand.scalars;
    let rs = &reference.scalars;
    if let (Some(c), Some(r)) = (cs.recovery_time_s, rs.recovery_time_s) {
        errors.insert(
            MetricKind::RecoveryTimeS,
            check_bounded_scalar_pair("recovery_time_s", c, r, 0.0, 1e8, 1.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.yield_loss_pct, rs.yield_loss_pct) {
        errors.insert(
            MetricKind::YieldLossPct,
            check_bounded_scalar_pair("yield_loss_pct", c, r, 0.0, 100.0, 1.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.energy_j, rs.energy_j) {
        errors.insert(
            MetricKind::EnergyKwh,
            check_bounded_scalar_pair("energy_kwh", c, r, 0.0, 1e15, 1.0 / 3_600_000.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.sog_out_s, rs.sog_out_s) {
        errors.insert(
            MetricKind::SogOutMin,
            check_bounded_scalar_pair("sog_out_min", c, r, 0.0, 1e8, 1.0 / 60.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.walkin_peak_delta_k, rs.walkin_peak_delta_k) {
        errors.insert(
            MetricKind::WalkinPeakF,
            check_scalar_pair("walkin_peak_f", c, r, 9.0 / 5.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.hood_capture_pct, rs.hood_capture_pct) {
        errors.insert(
            MetricKind::HoodCapturePct,
            check_bounded_scalar_pair("hood_capture_pct", c, r, 0.0, 100.0, 1.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.dock_out_p90_min, rs.dock_out_p90_min) {
        errors.insert(
            MetricKind::DockOutP90Min,
            check_bounded_scalar_pair("dock_out_p90_min", c, r, 0.0, 1e6, 1.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.occupancy_iou, rs.occupancy_iou) {
        errors.insert(
            MetricKind::OccupancyIou,
            check_bounded_scalar_pair("occupancy_iou", c, r, 0.0, 1.0, 1.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.production_rate_kg_s, rs.production_rate_kg_s) {
        errors.insert(
            MetricKind::ProductionCapacityKgH,
            check_bounded_scalar_pair("production_capacity_kg_h", c, r, 0.0, 1e3, 3_600.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.cooking_efficiency_pct, rs.cooking_efficiency_pct) {
        errors.insert(
            MetricKind::CookingEfficiencyPct,
            check_bounded_scalar_pair("cooking_efficiency_pct", c, r, 0.0, 100.0, 1.0)?,
        );
    }
    if let (Some(c), Some(r)) = (cs.capture_exhaust_m3_s, rs.capture_exhaust_m3_s) {
        errors.insert(
            MetricKind::CaptureExhaustCfm,
            check_bounded_scalar_pair("capture_exhaust_cfm", c, r, 0.0, 100.0, CFM_PER_M3_S)?,
        );
    }

    if errors.is_empty() {
        return Err(GraderRefusal::new(
            RefusalCode::NonFiniteOrInvalidInput,
            "no aligned physical traces or scalar observables provided for grading".to_string(),
        ));
    }
    Ok(errors)
}

fn finalize_receipt(mut receipt: GradeReceipt) -> GradeReceipt {
    if let Err(err) = receipt.seal() {
        receipt.verdict = GradeVerdict::Refused;
        receipt.refusals.push(GraderRefusal::new(
            RefusalCode::NonFiniteOrInvalidInput,
            format!("canonical receipt serialization failed: {err}"),
        ));
        receipt.conservation = None;
        receipt.metrics.clear();
        receipt.null_baselines = None;
        let _ = receipt.seal();
    }
    receipt
}

fn compare_against_null(
    kind: NullBaselineKind,
    primary_metric: MetricKind,
    cand_errors: &BTreeMap<MetricKind, f64>,
    null_errors: &BTreeMap<MetricKind, f64>,
    rulers: &BTreeMap<MetricKind, RepeatabilityRuler>,
) -> NullMargin {
    let cand_primary = cand_errors
        .get(&primary_metric)
        .copied()
        .unwrap_or(f64::INFINITY);
    let null_primary = null_errors.get(&primary_metric).copied().unwrap_or(0.0);
    let primary_margin = null_primary - cand_primary;

    let cand_comp = composite_normalized_error(cand_errors, rulers);
    let null_comp = composite_normalized_error(null_errors, rulers);
    let composite_margin = null_comp - cand_comp;

    // Candidate must STRICTLY beat the null baseline on BOTH primary and composite error.
    let beaten = cand_primary.is_finite()
        && null_primary.is_finite()
        && cand_comp.is_finite()
        && null_comp.is_finite()
        && cand_primary < null_primary
        && cand_comp < null_comp;

    NullMargin {
        kind,
        null_primary_error: null_primary,
        candidate_primary_error: cand_primary,
        primary_margin,
        null_composite_error: null_comp,
        candidate_composite_error: cand_comp,
        composite_margin,
        beaten,
    }
}

/// Deterministic SHA-256 identity of this grader version and source contract.
#[must_use]
pub fn grader_identity_sha256() -> String {
    sha256_hex(
        concat!(
            "kitchengrade-1:",
            "dual-rulers+kq0-conservation+static-nameplate+lumped-const-h+fldt-stub-v0+holdout25"
        )
        .as_bytes(),
    )
}

/// Grade one commercial kitchen scenario deterministically and emit a sealed [`GradeReceipt`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn grade_scenario(req: &GradeRequest) -> GradeReceipt {
    let mut refusals = Vec::new();

    // 1. Validate holdout manifest >= 25% lock and leakage quarantine.
    if let Err(err) = req.holdout_manifest.validate_holdout_ratio() {
        refusals.push(GraderRefusal::new(
            RefusalCode::HoldoutPartitionViolation,
            err,
        ));
    }
    let partition = match req.holdout_manifest.check_leakage(
        &req.calibration_used_ids,
        &req.scenario_id,
        req.scenario_timestamp_utc_s,
        req.qualification_tier.requires_holdout(),
    ) {
        Ok(entry) => entry.partition,
        Err(err) => {
            refusals.push(GraderRefusal::new(RefusalCode::HoldoutLeakageDetected, err));
            ScenarioPartition::Calibration
        }
    };

    // 2. Validate physical scenario inputs (required for all 3 null baselines).
    if let Err(err) = req.physical_inputs.validate() {
        refusals.push(GraderRefusal::new(
            RefusalCode::NonFiniteOrInvalidInput,
            err,
        ));
    }
    if req.reference.scalars.capture_exhaust_m3_s.is_some()
        && (req.physical_inputs.hood_listed_exhaust_m3_s.is_none()
            || req.physical_inputs.hood_code_exhaust_m3_s.is_none())
    {
        refusals.push(GraderRefusal::new(
            RefusalCode::NonFiniteOrInvalidInput,
            "capture_exhaust_m3_s is graded against the hood's listed and code rates: \
             physical_inputs needs hood_listed_exhaust_m3_s and hood_code_exhaust_m3_s",
        ));
    }

    // 3. Enforce raw SI zero-peak-normalization and sensor telemetry health on all traces.
    check_telemetry_health(&req.telemetry_health, &mut refusals);
    for trace in [
        req.reference.core_temp_k.as_ref(),
        req.reference.surface_temp_k.as_ref(),
        req.candidate.core_temp_k.as_ref(),
        req.candidate.surface_temp_k.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        validate_raw_si_trace(trace, &req.telemetry_health, &mut refusals);
    }

    // 4. Evaluate KQ0 conservation residual ruler.
    let conservation = match req.conservation.evaluate() {
        Ok(c) => Some(c),
        Err(refusal) => {
            refusals.push(refusal);
            None
        }
    };

    let provenance = GradeProvenance {
        family: req.family.clone(),
        scenario_id: req.scenario_id.clone(),
        partition,
        qualification_tier: req.qualification_tier,
        grader_sha256: grader_identity_sha256(),
        reference_sha256: req.reference_sha256.clone(),
        holdout_manifest_sha256: req.holdout_manifest.manifest_sha256.clone(),
        render_git_sha: req.render_git_sha.clone(),
        host: req.host.clone(),
        command: req.command.clone(),
    };

    if !refusals.is_empty() {
        return finalize_receipt(GradeReceipt {
            provenance,
            verdict: GradeVerdict::Refused,
            refusals,
            conservation,
            metrics: Vec::new(),
            null_baselines: None,
            receipt_sha256: String::new(),
        });
    }

    // 5. Compute candidate physical observable errors.
    let cand_errors = match compute_errors_for_bundle(&req.candidate, &req.reference) {
        Ok(e) => e,
        Err(refusal) => {
            return finalize_receipt(GradeReceipt {
                provenance,
                verdict: GradeVerdict::Refused,
                refusals: vec![refusal],
                conservation,
                metrics: Vec::new(),
                null_baselines: None,
                receipt_sha256: String::new(),
            });
        }
    };

    // 6. Evaluate dual repeatability rulers across all computed metrics.
    let mut metrics = Vec::with_capacity(cand_errors.len());
    for (&metric, &err_val) in &cand_errors {
        let ruler = req
            .rulers
            .get(&metric)
            .copied()
            .unwrap_or(RepeatabilityRuler {
                strict_bound: None,
                loose_bound: None,
            });
        match ruler.evaluate(metric, err_val) {
            Ok(verdict) => metrics.push(MetricGrade {
                metric,
                candidate_error: err_val,
                ruler,
                verdict,
            }),
            Err(refusal) => refusals.push(refusal),
        }
    }

    if !refusals.is_empty() {
        return finalize_receipt(GradeReceipt {
            provenance,
            verdict: GradeVerdict::Refused,
            refusals,
            conservation,
            metrics: Vec::new(),
            null_baselines: None,
            receipt_sha256: String::new(),
        });
    }

    // 7. Evaluate all 3 mandatory null baselines on the exact same scenario inputs & time grids.
    let core_ts: Vec<f64> = req
        .reference
        .core_temp_k
        .as_ref()
        .or(req.reference.surface_temp_k.as_ref())
        .map_or_else(|| vec![0.0, 600.0], |t| t.timestamps_s.clone());
    let surface_ts: Vec<f64> = req
        .reference
        .surface_temp_k
        .as_ref()
        .map_or_else(|| core_ts.clone(), |t| t.timestamps_s.clone());

    let [n1_core, n2_core, n3_core] = evaluate_all_nulls(&req.physical_inputs, &core_ts);
    let surface_nulls = if surface_ts == core_ts {
        None
    } else {
        Some(evaluate_all_nulls(&req.physical_inputs, &surface_ts))
    };

    let include_core = req.reference.core_temp_k.is_some();
    let include_surface = req.reference.surface_temp_k.is_some();

    let build_null_bundle = |base: &NullPrediction, surf_override: Option<&NullPrediction>| {
        let mut bundle = bundle_from_null_prediction(
            base,
            &core_ts,
            include_core,
            include_surface,
            &req.reference.scalars,
        );
        if let (Some(surf), Some(override_pred)) = (&mut bundle.surface_temp_k, surf_override) {
            surf.timestamps_s.clone_from(&surface_ts);
            surf.values.clone_from(&override_pred.surface_temp_k);
        }
        bundle
    };

    let n1_bundle = build_null_bundle(&n1_core, surface_nulls.as_ref().map(|a| &a[0]));
    let n2_bundle = build_null_bundle(&n2_core, surface_nulls.as_ref().map(|a| &a[1]));
    let n3_bundle = build_null_bundle(&n3_core, surface_nulls.as_ref().map(|a| &a[2]));

    let n1_errors = match compute_errors_for_bundle(&n1_bundle, &req.reference) {
        Ok(e) => e,
        Err(refusal) => {
            return finalize_receipt(GradeReceipt {
                provenance,
                verdict: GradeVerdict::Refused,
                refusals: vec![refusal],
                conservation,
                metrics,
                null_baselines: None,
                receipt_sha256: String::new(),
            });
        }
    };
    let n2_errors = match compute_errors_for_bundle(&n2_bundle, &req.reference) {
        Ok(e) => e,
        Err(refusal) => {
            return finalize_receipt(GradeReceipt {
                provenance,
                verdict: GradeVerdict::Refused,
                refusals: vec![refusal],
                conservation,
                metrics,
                null_baselines: None,
                receipt_sha256: String::new(),
            });
        }
    };
    let n3_errors = match compute_errors_for_bundle(&n3_bundle, &req.reference) {
        Ok(e) => e,
        Err(refusal) => {
            return finalize_receipt(GradeReceipt {
                provenance,
                verdict: GradeVerdict::Refused,
                refusals: vec![refusal],
                conservation,
                metrics,
                null_baselines: None,
                receipt_sha256: String::new(),
            });
        }
    };

    // Primary metric is deterministically the lowest-ordered active metric (CoreRmseC when present).
    let Some(&primary_metric) = cand_errors.keys().next() else {
        return finalize_receipt(GradeReceipt {
            provenance,
            verdict: GradeVerdict::Refused,
            refusals: vec![GraderRefusal::new(
                RefusalCode::NonFiniteOrInvalidInput,
                "no primary metric available after observable grading".to_string(),
            )],
            conservation,
            metrics,
            null_baselines: None,
            receipt_sha256: String::new(),
        });
    };
    let m1 = compare_against_null(
        NullBaselineKind::StaticNameplate,
        primary_metric,
        &cand_errors,
        &n1_errors,
        &req.rulers,
    );
    let m2 = compare_against_null(
        NullBaselineKind::LumpedConstH,
        primary_metric,
        &cand_errors,
        &n2_errors,
        &req.rulers,
    );
    let m3 = compare_against_null(
        NullBaselineKind::FldtStubV0,
        primary_metric,
        &cand_errors,
        &n3_errors,
        &req.rulers,
    );
    let beats_all_three = m1.beaten && m2.beaten && m3.beaten;
    let null_summary = NullBaselineSummary {
        static_nameplate: m1,
        lumped_const_h: m2,
        fldt_stub_v0: m3,
        beats_all_three,
    };

    // 8. Weakest-link conservative verdict composition:
    //    Conservation failure > Outside ruler > Failed null baseline > LooseOnly > Inside / NoRuler.
    let conservation_ok = conservation.is_some_and(|c| c.passed);
    let any_outside = metrics.iter().any(|m| m.verdict == RulerVerdict::Outside);
    let any_loose = metrics.iter().any(|m| m.verdict == RulerVerdict::LooseOnly);
    let any_inside = metrics.iter().any(|m| m.verdict == RulerVerdict::Inside);
    let all_have_rulers = metrics.iter().all(|m| m.verdict != RulerVerdict::NoRuler);

    let verdict = if !conservation_ok {
        GradeVerdict::ConservationFailed
    } else if any_outside {
        GradeVerdict::Outside
    } else if !beats_all_three {
        GradeVerdict::FailedNullBaseline
    } else if any_inside && !any_loose && all_have_rulers {
        GradeVerdict::VerifiedInside
    } else if any_loose || any_inside {
        GradeVerdict::VerifiedLooseOnly
    } else {
        GradeVerdict::NoRuler
    };

    finalize_receipt(GradeReceipt {
        provenance,
        verdict,
        refusals: Vec::new(),
        conservation,
        metrics,
        null_baselines: Some(null_summary),
        receipt_sha256: String::new(),
    })
}
