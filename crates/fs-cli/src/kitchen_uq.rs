//! Native-only uncertainty propagation and calibration posteriors for commercial kitchen models
//! (bead `frankensim-jm0o9.3.3`).
//!
//! This module is intentionally excluded from `apps/kitchen-lab/engine-run` (`0` WASM bytes):
//! `fs-uq` and `fs-assimilate` live strictly on the native CLI/library path.
//!
//! # Authority and non-leakage invariants
//!
//! - **QMC bands** ([`fryer_preheat_and_recovery_uq`], [`cabinet_door_recovery_uq`]) propagate
//!   only explicitly declared input uncertainties through [`fs_uq::product_qmc::QmcExecution`]
//!   with [`KITCHEN_QMC_CONFIG`] (`4` replicates x `16` Owen-scrambled Sobol points = `64`
//!   samples).
//! - **Model-form isolation (EV-403):** a convection correlation card's `discrepancy_rel` is a
//!   bounded model-form allowance, never a Gaussian standard deviation. It enters ONLY the
//!   `ModelForm` term of [`EngineeringUncertaintyBudget`] and never enters any [`UqPlan`] or
//!   `p05 / p50 / p95` quantile band. An off-domain card (`discrepancy_rel = f64::INFINITY`)
//!   maps to [`TermValue::Unknown`] and [`BandStatus::WithheldOffDomain`], never `NaN` or `inf`.
//!   Empirical inputs without a correlation card (the fryer's oil-side coefficient, computed
//!   from the food's own steam, and oven convection `h = 27.5 W/(m^2 K)`) carry explicit
//!   `Unknown` in `ModelForm`.
//! - **Holdout non-leakage (AF-704):** locked holdout grade residuals (`GRADED.error`) live
//!   exclusively inside [`GradeResidual`], whose numeric error is private and has no numeric
//!   getter or `Into<f64>` conversion. Neither [`UqPlan`], [`EngineeringUncertaintyBudget`],
//!   [`Belief`], nor any assimilation API accepts [`GradeResidual`].
//! - **Calibration posteriors** ([`calibrate_convection_oven_posterior`],
//!   [`calibrate_griddle_posterior`], [`calibrate_cabinet_posterior`],
//!   [`calibrate_pan_cooling_air_speed_posterior`]) run [`assimilate_iterated`] on the
//!   calibration partition only with independently declared non-holdout instrument tolerances.
//! - Every output produced here carries `basis = "ungraded"` unless explicitly graded inside a
//!   declared validity envelope.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;

use fs_airflow::opening::MoistAirState;
use fs_assimilate::nonlinear::iterated::{
    IndependentMeasurements, IteratedOutcome, IteratedSettings, ModelEvaluation,
    assimilate_iterated,
};
use fs_assimilate::{AssimError, Belief};
use fs_blake3::hash_domain;
use fs_convection::HeatTransferCoefficient;
use fs_evidence::Evidence;
use fs_evidence::uncertainty::{
    BudgetTotal, DistributionTerm, EngineeringUncertaintyBudget, EngineeringUncertaintyKind,
    EngineeringUncertaintyTerm, TermValue, UncertaintyArtifactRef,
};
use fs_scenario::kitchen::JsonValue;
use fs_uq::product_plan::{CorrelationModel, ParameterUncertainty, PropagationMethod, UqPlan};
use fs_uq::product_qmc::{QmcConfig, QmcExecution, QmcReport};

use crate::kitchen_appliance::{
    CabinetCalibration, CabinetDay, CabinetSpec, DayEvent, FoodLoad, FryerRun, FryerSpec, GRADED,
    Griddle, GriddleCalibration, GriddleSpec, HoldingCabinet, LoadEnd, griddle_preheat_s,
    run_cabinet, with_cx,
};
use crate::kitchen_cooling::{Ambient, pan_trace};

/// Fixed replicated randomized-QMC layout for kitchen uncertainty bands (`4 x 16 = 64` samples).
pub const KITCHEN_QMC_CONFIG: QmcConfig = QmcConfig {
    replicates: 4,
    samples_per_replicate: 16,
};

/// Default basis label for new native UQ and calibration-posterior outputs.
pub const UNGRADED_BASIS: &str = "ungraded";

const BUDGET_PROVENANCE_DOMAIN: &str = "org.frankensim.fs-cli.kitchen-uq.v1";
const MAX_HORIZON_S: f64 = 6.0 * 3_600.0;
const SIM_SEED: u64 = 3_301;

// ---------------------------------------------------------------------------------------------
// Report-only GradeResidual compile-time barrier (AF-704)
// ---------------------------------------------------------------------------------------------

/// Report-only record of a committed holdout grade residual (`GRADED.error`).
///
/// The numeric residual is private and intentionally exposes NO numeric getter, `Into<f64>`,
/// `AsRef<f64>`, or arithmetic operation. No [`UqPlan`], [`EngineeringUncertaintyBudget`],
/// [`Belief`], covariance matrix, or assimilation routine accepts `GradeResidual`, enforcing at
/// compile time that locked holdout residuals cannot enter priors, likelihoods, covariances,
/// uncertainty budgets, intervals, or compliance decisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeResidual {
    reference: String,
    family: String,
    metric: String,
    verdict: String,
    error_bits: u64,
    error_unit: String,
}

impl GradeResidual {
    /// Build a report-only grade residual record from committed grade metadata.
    ///
    /// # Errors
    /// Non-finite error or empty metadata fields.
    pub fn from_graded_row(
        reference: impl Into<String>,
        family: impl Into<String>,
        metric: impl Into<String>,
        verdict: impl Into<String>,
        error: f64,
        error_unit: impl Into<String>,
    ) -> Result<Self, String> {
        let reference = reference.into();
        let family = family.into();
        let metric = metric.into();
        let verdict = verdict.into();
        let error_unit = error_unit.into();
        if reference.trim().is_empty()
            || family.trim().is_empty()
            || metric.trim().is_empty()
            || verdict.trim().is_empty()
            || error_unit.trim().is_empty()
        {
            return Err("grade residual metadata fields must be non-empty".to_owned());
        }
        if !error.is_finite() {
            return Err(format!("grade residual error must be finite, got {error}"));
        }
        Ok(Self {
            reference,
            family,
            metric,
            verdict,
            error_bits: error.to_bits(),
            error_unit,
        })
    }

    /// Collect all committed [`GRADED`] rows for a kitchen family and metric as report-only
    /// records.
    #[must_use]
    pub fn for_family_metric(family: &str, metric: &str) -> Vec<Self> {
        GRADED
            .iter()
            .filter(|g| g.family == family && g.metric == metric)
            .filter_map(|g| {
                Self::from_graded_row(
                    g.reference,
                    g.family,
                    g.metric,
                    g.verdict,
                    g.error,
                    g.error_unit,
                )
                .ok()
            })
            .collect()
    }

    /// Reference identifier (e.g. `"f1361-electric-fryer-17kw-50lb"`).
    #[must_use]
    pub fn reference(&self) -> &str {
        &self.reference
    }

    /// Appliance family identifier.
    #[must_use]
    pub fn family(&self) -> &str {
        &self.family
    }

    /// Graded metric name.
    #[must_use]
    pub fn metric(&self) -> &str {
        &self.metric
    }

    /// Committed grade verdict string.
    #[must_use]
    pub fn verdict(&self) -> &str {
        &self.verdict
    }

    /// Physical unit of the display-only residual.
    #[must_use]
    pub fn error_unit(&self) -> &str {
        &self.error_unit
    }

    /// Human-readable report line for audit logs and cards only.
    #[must_use]
    pub fn format_report_line(&self) -> String {
        let error = f64::from_bits(self.error_bits);
        format!(
            "grade_residual[report-only] ref={} family={} metric={} verdict={} error={:.4} {}",
            self.reference, self.family, self.metric, self.verdict, error, self.error_unit
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Quantile band, ModelForm isolation, and EngineeringUncertaintyBudget assembly
// ---------------------------------------------------------------------------------------------

/// Empirical quantile band from accepted QMC observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantileBand {
    /// 5th percentile.
    pub p05: f64,
    /// 50th percentile (median).
    pub p50: f64,
    /// 95th percentile.
    pub p95: f64,
    /// Sample minimum.
    pub min: f64,
    /// Sample maximum.
    pub max: f64,
    /// Half-width covering `[p05, p95]` around `p50`: `max(p50 - p05, p95 - p50)`.
    pub half_width_90: f64,
}

impl QuantileBand {
    /// Compute deterministic linear-interpolated empirical quantiles (`p05`, `p50`, `p95`).
    ///
    /// # Errors
    /// Empty or non-finite observations.
    pub fn from_observations(observations: &[f64]) -> Result<Self, String> {
        if observations.is_empty() {
            return Err("cannot compute quantile band from zero observations".to_owned());
        }
        if observations.iter().any(|x| !x.is_finite()) {
            return Err("cannot compute quantile band from non-finite observations".to_owned());
        }
        let mut sorted = observations.to_vec();
        sorted.sort_by(f64::total_cmp);
        let interp = |q: f64| -> f64 {
            let pos = q * (sorted.len() - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            let w = pos - lo as f64;
            sorted[lo] * (1.0 - w) + sorted[hi] * w
        };
        let p05 = interp(0.05);
        let p50 = interp(0.50);
        let p95 = interp(0.95);
        let min = sorted[0];
        let max = sorted[sorted.len() - 1];
        let half_width_90 = (p50 - p05).max(p95 - p50).max(0.0);
        Ok(Self {
            p05,
            p50,
            p95,
            min,
            max,
            half_width_90,
        })
    }
}

/// Source for the `ModelForm` term of [`EngineeringUncertaintyBudget`].
///
/// Crucially, `ModelFormSource` NEVER enters [`UqPlan`] or [`QmcExecution`]: card discrepancy
/// widths are model-form allowances, not probabilistic input standard deviations (EV-403).
#[derive(Debug, Clone, PartialEq)]
pub enum ModelFormSource {
    /// Convection correlation card carrying `discrepancy_rel`.
    /// Finite `>= 0.0` yields a bounded `ModelForm` half-width `discrepancy_rel * qoi_scale`;
    /// non-finite (e.g. `f64::INFINITY` off-domain) yields `TermValue::Unknown` and withholds the
    /// band without emitting `NaN` or `inf`.
    ConvectionCard {
        /// Identifier of the correlation card.
        card_id: String,
        /// Relative model-form discrepancy allowance (`f64::INFINITY` off-domain).
        discrepancy_rel: f64,
        /// Positive physical scale of the QoI used to convert relative allowance to QoI units.
        reference_qoi_magnitude: f64,
    },
    /// Empirical heat-transfer input that has no correlation card (e.g. the fryer's oil-side
    /// coefficient or oven convection `h = 27.5 W/(m^2 K)`). Card widths never reach
    /// these paths; `ModelForm` is recorded as explicitly `Unknown`.
    NoCardEmpiricalConstant {
        /// Named mechanism lacking a correlation card.
        mechanism: String,
    },
    /// Independently sourced bounded model-form allowance in QoI units.
    IndependentlySourcedAllowance {
        /// Non-holdout provenance description.
        source: String,
        /// Non-negative finite half-width in QoI units.
        half_width: f64,
    },
}

impl ModelFormSource {
    /// Lift an `fs-convection` card [`Evidence<HeatTransferCoefficient>`] into a
    /// [`ModelFormSource`].
    #[must_use]
    pub fn from_convection_evidence(
        card_id: impl Into<String>,
        evidence: &Evidence<HeatTransferCoefficient>,
        reference_qoi_magnitude: f64,
    ) -> Self {
        let discrepancy_rel = if evidence.model.in_domain {
            evidence.model.discrepancy_rel
        } else {
            f64::INFINITY
        };
        Self::ConvectionCard {
            card_id: card_id.into(),
            discrepancy_rel,
            reference_qoi_magnitude,
        }
    }
}

/// Publication status of a kitchen uncertainty band.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BandStatus {
    /// All input and model-form declarations are in-domain; quantile band is published.
    Published,
    /// An off-domain correlation card (`discrepancy_rel = inf`) caused the band to be withheld
    /// rather than publishing `NaN`, `inf`, or an uncertified envelope.
    WithheldOffDomain {
        /// Reason the band was withheld.
        reason: String,
    },
}

/// Operational decision against a caller-supplied upper limit (`qoi <= limit`), computed strictly
/// from the QMC band and [`EngineeringUncertaintyBudget`] total — never from [`GradeResidual`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplianceDecision {
    /// `p50 + conservative_half_width <= limit` with all budget terms bounded.
    Pass,
    /// `p50 - conservative_half_width > limit` with all budget terms bounded.
    Fail,
    /// Bounded total straddles the limit or one or more budget terms are `Unknown`.
    Undecided,
    /// Output was withheld because a correlation card was off-domain.
    Withheld,
}

/// Complete native uncertainty output for one kitchen QoI.
#[derive(Debug, Clone, PartialEq)]
pub struct KitchenUqOutput {
    /// Physical QoI identifier.
    pub qoi: String,
    /// Physical unit.
    pub unit: String,
    /// Basis label (defaults to `"ungraded"`).
    pub basis: &'static str,
    /// Publication status (`Published` or `WithheldOffDomain`).
    pub status: BandStatus,
    /// Deterministic point-estimate evaluation at nominal mean inputs.
    pub point_value: f64,
    /// Empirical QMC quantile band (`None` when withheld off-domain).
    pub band: Option<QuantileBand>,
    /// Raw accepted QMC observations (64 finite samples when published; empty when withheld).
    pub observations: Vec<f64>,
    /// Underlying `fs-uq` replicated QMC report.
    pub qmc_report: QmcReport,
    /// Eight-term `fs-evidence` uncertainty budget with isolated `ModelForm`.
    pub budget: EngineeringUncertaintyBudget,
    /// Budget total cached from `budget.total()`.
    pub budget_total: BudgetTotal,
    /// Optional operational decision against a declared upper threshold.
    pub decision: Option<ComplianceDecision>,
    /// Report-only holdout grade residuals attached solely for display; never read by any numeric
    /// calculation above.
    pub grade_residuals: Vec<GradeResidual>,
}

impl KitchenUqOutput {
    /// Attach report-only [`GradeResidual`] rows for display/audit logs.
    ///
    /// By construction this method mutates ONLY `grade_residuals` and never alters `band`,
    /// `budget`, `budget_total`, or `decision`.
    pub fn attach_report_only_grade_residuals(&mut self, residuals: Vec<GradeResidual>) {
        self.grade_residuals = residuals;
    }

    /// Canonical deterministic byte representation of all decision-bearing fields (`point_value`,
    /// `band`, `budget_total`, `decision`, `status`, and `budget.terms()`), excluding report-only
    /// `grade_residuals`.
    #[must_use]
    pub fn decision_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(self.qoi.as_bytes());
        out.push(0);
        out.extend_from_slice(self.unit.as_bytes());
        out.push(0);
        out.extend_from_slice(self.basis.as_bytes());
        out.push(0);
        out.extend_from_slice(&self.point_value.to_bits().to_le_bytes());
        match &self.status {
            BandStatus::Published => out.push(1),
            BandStatus::WithheldOffDomain { reason } => {
                out.push(2);
                out.extend_from_slice(reason.as_bytes());
            }
        }
        if let Some(b) = self.band {
            out.push(1);
            for v in [b.p05, b.p50, b.p95, b.min, b.max, b.half_width_90] {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        } else {
            out.push(0);
        }
        match &self.budget_total {
            BudgetTotal::Bounded {
                conservative_half_width,
            } => {
                out.push(1);
                out.extend_from_slice(&conservative_half_width.to_bits().to_le_bytes());
            }
            BudgetTotal::Unknown {
                known_conservative_half_width,
                unknown_terms,
            } => {
                out.push(2);
                out.extend_from_slice(&known_conservative_half_width.to_bits().to_le_bytes());
                for k in unknown_terms {
                    out.extend_from_slice(k.name().as_bytes());
                    out.push(0);
                }
            }
            BudgetTotal::Unbounded { reason } => {
                out.push(3);
                out.extend_from_slice(reason.as_bytes());
            }
        }
        out.push(match self.decision {
            None => 0,
            Some(ComplianceDecision::Pass) => 1,
            Some(ComplianceDecision::Fail) => 2,
            Some(ComplianceDecision::Undecided) => 3,
            Some(ComplianceDecision::Withheld) => 4,
        });
        out
    }
}

fn artifact_ref(role: &str, payload: &[u8]) -> Result<UncertaintyArtifactRef, String> {
    UncertaintyArtifactRef::new(role, hash_domain(BUDGET_PROVENANCE_DOMAIN, payload))
        .map_err(|e| format!("artifact ref {role}: {e}"))
}

fn build_budget_and_status(
    qoi: &str,
    unit: &str,
    band: QuantileBand,
    qmc_report: &QmcReport,
    model_form: &ModelFormSource,
    discretization_half_width: f64,
    threshold: Option<f64>,
) -> Result<
    (
        EngineeringUncertaintyBudget,
        BandStatus,
        Option<ComplianceDecision>,
    ),
    String,
> {
    let mut obs_digest_input = Vec::new();
    obs_digest_input.extend_from_slice(qoi.as_bytes());
    obs_digest_input.extend_from_slice(&band.p05.to_bits().to_le_bytes());
    obs_digest_input.extend_from_slice(&band.p50.to_bits().to_le_bytes());
    obs_digest_input.extend_from_slice(&band.p95.to_bits().to_le_bytes());
    let qmc_ref = artifact_ref("kitchen-qmc-samples", &obs_digest_input)?;
    let num_ref = artifact_ref("kitchen-step-discretization", qoi.as_bytes())?;
    let mf_ref = artifact_ref("kitchen-model-form", qoi.as_bytes())?;
    let bc_ref = artifact_ref("kitchen-boundary-conditions", qoi.as_bytes())?;
    let geom_ref = artifact_ref("kitchen-geometry", qoi.as_bytes())?;
    let meas_ref = artifact_ref("kitchen-measurement", qoi.as_bytes())?;

    let (model_form_value, status) = match model_form {
        ModelFormSource::ConvectionCard {
            card_id,
            discrepancy_rel,
            reference_qoi_magnitude,
        } => {
            if !discrepancy_rel.is_finite()
                || *discrepancy_rel < 0.0
                || !reference_qoi_magnitude.is_finite()
                || *reference_qoi_magnitude <= 0.0
            {
                let reason = format!(
                    "convection card {card_id} is off-domain (discrepancy_rel={discrepancy_rel}); \
                     uncertainty band withheld instead of emitting NaN/inf"
                );
                (
                    TermValue::unknown(reason.clone()).map_err(|e| e.to_string())?,
                    BandStatus::WithheldOffDomain { reason },
                )
            } else {
                let hw = discrepancy_rel * reference_qoi_magnitude;
                (
                    TermValue::interval(0.0, hw).map_err(|e| e.to_string())?,
                    BandStatus::Published,
                )
            }
        }
        ModelFormSource::NoCardEmpiricalConstant { mechanism } => (
            TermValue::unknown(format!(
                "{mechanism} uses an empirical constant with no convection correlation card; \
                 model-form discrepancy is uncharacterized"
            ))
            .map_err(|e| e.to_string())?,
            BandStatus::Published,
        ),
        ModelFormSource::IndependentlySourcedAllowance { source, half_width } => {
            if !half_width.is_finite() || *half_width < 0.0 || source.trim().is_empty() {
                return Err(format!(
                    "invalid model-form allowance ({source:?}, {half_width})"
                ));
            }
            (
                TermValue::interval(0.0, *half_width).map_err(|e| e.to_string())?,
                BandStatus::Published,
            )
        }
    };

    let qmc_mean = qmc_report.estimate.as_ref().map_or(band.p50, |e| e.mean);
    let qmc_se = qmc_report
        .estimate
        .as_ref()
        .and_then(|e| e.standard_error)
        .unwrap_or(0.0);
    let param_term = TermValue::Distribution(DistributionTerm {
        mean: qmc_mean,
        standard_deviation: qmc_se,
        conservative_half_width: band.half_width_90,
        level: 0.90,
        replay: qmc_ref.clone(),
    });
    let disc_hw = if discretization_half_width.is_finite() && discretization_half_width >= 0.0 {
        discretization_half_width
    } else {
        return Err(format!(
            "discretization_half_width must be finite and non-negative, got {discretization_half_width}"
        ));
    };

    let terms = vec![
        EngineeringUncertaintyTerm::try_new(
            EngineeringUncertaintyKind::Roundoff,
            TermValue::negligible("IEEE-754 f64 arithmetic roundoff is < 1e-12 of QoI")
                .map_err(|e| e.to_string())?,
            num_ref.clone(),
        )
        .map_err(|e| e.to_string())?,
        EngineeringUncertaintyTerm::try_new(
            EngineeringUncertaintyKind::SolverAlgebraic,
            TermValue::negligible("explicit time-marching appliance step has no iterative algebraic residual")
                .map_err(|e| e.to_string())?,
            num_ref.clone(),
        )
        .map_err(|e| e.to_string())?,
        EngineeringUncertaintyTerm::try_new(
            EngineeringUncertaintyKind::Discretization,
            TermValue::interval(0.0, disc_hw).map_err(|e| e.to_string())?,
            num_ref,
        )
        .map_err(|e| e.to_string())?,
        EngineeringUncertaintyTerm::try_new(
            EngineeringUncertaintyKind::Geometry,
            TermValue::negligible("as-specified vessel and cavity dimensions held fixed for operating UQ")
                .map_err(|e| e.to_string())?,
            geom_ref,
        )
        .map_err(|e| e.to_string())?,
        EngineeringUncertaintyTerm::try_new(
            EngineeringUncertaintyKind::Parameters,
            param_term,
            qmc_ref,
        )
        .map_err(|e| e.to_string())?,
        EngineeringUncertaintyTerm::try_new(
            EngineeringUncertaintyKind::BoundaryConditions,
            TermValue::negligible("operating BCs (supply voltage, load start temp, door openings) are propagated jointly in the QMC Parameters term")
                .map_err(|e| e.to_string())?,
            bc_ref,
        )
        .map_err(|e| e.to_string())?,
        EngineeringUncertaintyTerm::try_new(
            EngineeringUncertaintyKind::ModelForm,
            model_form_value,
            mf_ref,
        )
        .map_err(|e| e.to_string())?,
        EngineeringUncertaintyTerm::try_new(
            EngineeringUncertaintyKind::Measurement,
            TermValue::negligible("forward simulation QoI has no comparison-sensor measurement term")
                .map_err(|e| e.to_string())?,
            meas_ref,
        )
        .map_err(|e| e.to_string())?,
    ];

    let budget =
        EngineeringUncertaintyBudget::try_new(qoi, unit, terms).map_err(|e| e.to_string())?;
    let total = budget.total();
    let decision = threshold.map(|limit| match (&status, &total) {
        (BandStatus::WithheldOffDomain { .. }, _) => ComplianceDecision::Withheld,
        (
            BandStatus::Published,
            BudgetTotal::Bounded {
                conservative_half_width,
            },
        ) => {
            if band.p50 + conservative_half_width <= limit {
                ComplianceDecision::Pass
            } else if band.p50 - conservative_half_width > limit {
                ComplianceDecision::Fail
            } else {
                ComplianceDecision::Undecided
            }
        }
        _ => ComplianceDecision::Undecided,
    });
    Ok((budget, status, decision))
}

fn run_qmc_scalar<F>(
    qoi: &str,
    unit: &str,
    params: Vec<ParameterUncertainty>,
    seed: u64,
    model_form: &ModelFormSource,
    discretization_half_width: f64,
    threshold: Option<f64>,
    point_params: &[f64],
    mut eval: F,
) -> Result<KitchenUqOutput, String>
where
    F: FnMut(&[f64]) -> Result<f64, String>,
{
    let point_value = eval(point_params)?;
    if !point_value.is_finite() {
        return Err(format!(
            "{qoi}: point evaluation returned non-finite {point_value}"
        ));
    }
    let total_samples = KITCHEN_QMC_CONFIG.replicates * KITCHEN_QMC_CONFIG.samples_per_replicate;
    let mut plan = UqPlan::new(qoi, PropagationMethod::QuasiMonteCarlo, total_samples);
    plan.parameters = params;
    plan.correlation = CorrelationModel::Independent;
    plan.seed = seed;
    plan.compliance_threshold = threshold;

    let mut exec = QmcExecution::new(&plan, KITCHEN_QMC_CONFIG)
        .map_err(|e| format!("{qoi}: QMC plan refused: {e}"))?;
    let qmc_report = exec.advance(total_samples, || false, |x| eval(x));
    if let Some(reason) = &qmc_report.rejection_reason {
        return Err(format!("{qoi}: QMC evaluation refused: {reason}"));
    }
    let raw_observations = exec.observations().to_vec();
    let raw_band = QuantileBand::from_observations(&raw_observations)?;
    let (budget, status, decision) = build_budget_and_status(
        qoi,
        unit,
        raw_band,
        &qmc_report,
        model_form,
        discretization_half_width,
        threshold,
    )?;
    let budget_total = budget.total();
    let (band, observations) = match status {
        BandStatus::Published => (Some(raw_band), raw_observations),
        BandStatus::WithheldOffDomain { .. } => (None, Vec::new()),
    };
    Ok(KitchenUqOutput {
        qoi: qoi.to_owned(),
        unit: unit.to_owned(),
        basis: UNGRADED_BASIS,
        status,
        point_value,
        band,
        observations,
        qmc_report,
        budget,
        budget_total,
        decision,
        grade_residuals: Vec::new(),
    })
}

// ---------------------------------------------------------------------------------------------
// Fryer preheat and recovery QMC
// ---------------------------------------------------------------------------------------------

/// Declared input uncertainties for electric fryer preheat and load recovery.
#[derive(Debug, Clone, PartialEq)]
pub struct FryerUncertaintyInput {
    /// Nominal fryer specification (`supply_v` is the nominal supply voltage).
    pub spec: FryerSpec,
    /// Room air temperature [K].
    pub room_k: f64,
    /// Site pressure [Pa].
    pub p_pa: f64,
    /// Time step [s] for the fryer integrator.
    pub step_s: f64,
    /// Representative food load dropped at ready for recovery UQ.
    pub load: FoodLoad,
    /// Thermostat offset standard deviation [K] (mean 0; 0 disables perturbation).
    pub thermostat_offset_sd_k: f64,
    /// Supply voltage standard deviation [V] (enters via `(supply_v / element_rated_v)^2`).
    pub supply_v_sd: f64,
    /// Food load mass standard deviation [kg].
    pub load_mass_sd_kg: f64,
    /// Food load start temperature standard deviation [K].
    pub load_start_temp_sd_k: f64,
    /// Deterministic Owen-scramble seed.
    pub seed: u64,
    /// Source of the model-form term.
    pub model_form: ModelFormSource,
    /// Optional upper threshold for preheat time [s].
    pub preheat_limit_s: Option<f64>,
    /// Optional upper threshold for recovery time [s].
    pub recovery_limit_s: Option<f64>,
}

/// Paired fryer preheat and recovery uncertainty outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct FryerUqBundle {
    /// Preheat time to ready band [s].
    pub preheat_s: KitchenUqOutput,
    /// Equivalent recovery time to restore food heat at ready setpoint [s].
    pub recovery_s: KitchenUqOutput,
}

fn eval_fryer_preheat_s(
    base: &FryerSpec,
    room_k: f64,
    p_pa: f64,
    step_s: f64,
    thermostat_offset_k: f64,
    supply_v: f64,
) -> Result<f64, String> {
    if !(supply_v.is_finite() && supply_v > 50.0) {
        return Err(format!("invalid fryer supply voltage {supply_v} V"));
    }
    let setpoint = base.setpoint_k + thermostat_offset_k;
    let spec = FryerSpec {
        supply_v,
        setpoint_k: setpoint,
        ..base.clone()
    };
    let mut run = FryerRun::new_at(&spec, room_k, room_k, p_pa)?;
    run.switch(true);
    with_cx(SIM_SEED, |cx| {
        while run.t_s() < MAX_HORIZON_S {
            let _ = run.step(step_s, setpoint, cx)?;
            if let Some(t_ready) = run.trace().events.iter().find_map(|e| match e {
                DayEvent::Ready { preheat_s, .. } => Some(*preheat_s),
                _ => None,
            }) {
                return Ok(t_ready);
            }
        }
        Err("fryer did not reach ready temperature within six hours".to_owned())
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_fryer_recovery_s(
    base: &FryerSpec,
    room_k: f64,
    p_pa: f64,
    step_s: f64,
    base_load: &FoodLoad,
    thermostat_offset_k: f64,
    supply_v: f64,
    load_mass_kg: f64,
    load_start_temp_k: f64,
) -> Result<f64, String> {
    if !(supply_v.is_finite() && supply_v > 50.0) {
        return Err(format!("invalid fryer supply voltage {supply_v} V"));
    }
    if !(load_mass_kg.is_finite() && load_mass_kg > 0.05) {
        return Err(format!("invalid fryer load mass {load_mass_kg} kg"));
    }
    if !(load_start_temp_k.is_finite() && load_start_temp_k > 200.0 && load_start_temp_k < 370.0) {
        return Err(format!(
            "invalid fryer load start temp {load_start_temp_k} K"
        ));
    }
    let setpoint = base.setpoint_k + thermostat_offset_k;
    let spec = FryerSpec {
        supply_v,
        setpoint_k: setpoint,
        ..base.clone()
    };
    let load = FoodLoad {
        mass_kg: load_mass_kg,
        t0_k: load_start_temp_k,
        ..base_load.clone()
    };
    let mut run = FryerRun::new_at(&spec, room_k, room_k, p_pa)?;
    run.switch(true);
    let heat_j = with_cx(SIM_SEED, |cx| {
        let mut dropped: Option<f64> = None;
        while run.t_s() < MAX_HORIZON_S {
            if dropped.is_none()
                && run
                    .trace()
                    .events
                    .iter()
                    .any(|e| matches!(e, DayEvent::Ready { .. }))
            {
                run.drop_in(0, &load, LoadEnd::At(run.t_s() + load.duration_s))?;
                dropped = Some(run.trace().totals.food_kwh);
            }
            let out = run.step(step_s, setpoint, cx)?;
            if let Some(kwh0) = dropped
                && !out.is_empty()
            {
                return Ok((run.trace().totals.food_kwh - kwh0) * 3.6e6);
            }
        }
        Err("fryer recovery load did not finish within six hours".to_owned())
    })?;
    let loss_w = run.vat().loss_w(setpoint, room_k, p_pa, &mut 0usize)?;
    let net_w = spec.full_input_w() - loss_w;
    if !(net_w.is_finite() && net_w > 0.0) {
        return Err(format!(
            "fryer delivered {:.1} W cannot cover vat loss {loss_w:.1} W",
            spec.full_input_w()
        ));
    }
    Ok(heat_j / net_w)
}

/// Propagate declared fryer input uncertainties (`thermostat_offset_k`, `supply_v`, `load_mass_kg`,
/// `load_start_temp_k`) via replicated QMC (`4 x 16 = 64` samples) into preheat and recovery bands
/// and eight-term [`EngineeringUncertaintyBudget`]s.
///
/// # Errors
/// Invalid step/input uncertainties or a fryer state refused by the physics model.
pub fn fryer_preheat_and_recovery_uq(
    input: &FryerUncertaintyInput,
) -> Result<FryerUqBundle, String> {
    if !(input.step_s.is_finite() && input.step_s > 0.0) {
        return Err(format!(
            "fryer step_s must be positive, got {}",
            input.step_s
        ));
    }
    let preheat_params = vec![
        ParameterUncertainty::gaussian(
            "thermostat_offset_k",
            0.0,
            input.thermostat_offset_sd_k,
            "K",
        ),
        ParameterUncertainty::gaussian("supply_v", input.spec.supply_v, input.supply_v_sd, "V"),
    ];
    let preheat_point = [0.0, input.spec.supply_v];
    let preheat_s = run_qmc_scalar(
        "fryer-preheat-s",
        "s",
        preheat_params,
        input.seed,
        &input.model_form,
        input.step_s,
        input.preheat_limit_s,
        &preheat_point,
        |x| {
            eval_fryer_preheat_s(
                &input.spec,
                input.room_k,
                input.p_pa,
                input.step_s,
                x[0],
                x[1],
            )
        },
    )?;

    let recovery_params = vec![
        ParameterUncertainty::gaussian(
            "thermostat_offset_k",
            0.0,
            input.thermostat_offset_sd_k,
            "K",
        ),
        ParameterUncertainty::gaussian("supply_v", input.spec.supply_v, input.supply_v_sd, "V"),
        ParameterUncertainty::gaussian(
            "load_mass_kg",
            input.load.mass_kg,
            input.load_mass_sd_kg,
            "kg",
        ),
        ParameterUncertainty::gaussian(
            "load_start_temp_k",
            input.load.t0_k,
            input.load_start_temp_sd_k,
            "K",
        ),
    ];
    let recovery_point = [
        0.0,
        input.spec.supply_v,
        input.load.mass_kg,
        input.load.t0_k,
    ];
    let recovery_s = run_qmc_scalar(
        "fryer-recovery-s",
        "s",
        recovery_params,
        input.seed.wrapping_add(1),
        &input.model_form,
        input.step_s,
        input.recovery_limit_s,
        &recovery_point,
        |x| {
            eval_fryer_recovery_s(
                &input.spec,
                input.room_k,
                input.p_pa,
                input.step_s,
                &input.load,
                x[0],
                x[1],
                x[2],
                x[3],
            )
        },
    )?;

    Ok(FryerUqBundle {
        preheat_s,
        recovery_s,
    })
}

// ---------------------------------------------------------------------------------------------
// Holding cabinet preheat and door-opening recovery QMC
// ---------------------------------------------------------------------------------------------

/// Declared input uncertainties for holding cabinet preheat and door-opening recovery.
#[derive(Debug, Clone, PartialEq)]
pub struct CabinetUncertaintyInput {
    /// Nominal cabinet specification.
    pub spec: CabinetSpec,
    /// Rated element voltage [V] corresponding to `spec.element_w`.
    pub element_rated_v: f64,
    /// Nominal supply voltage [V].
    pub supply_v: f64,
    /// Operating day containing at least one door opening `(at_s, nominal_open_s)`.
    pub day: CabinetDay,
    /// Thermostat offset standard deviation [K] (mean 0).
    pub thermostat_offset_sd_k: f64,
    /// Supply voltage standard deviation [V] (scales `element_w` by `(V / Vr)^2`).
    pub supply_v_sd: f64,
    /// Door-opening duration standard deviation [s].
    pub door_open_sd_s: f64,
    /// Deterministic Owen-scramble seed.
    pub seed: u64,
    /// Model-form allowance source (enters ONLY `EngineeringUncertaintyBudget::ModelForm`).
    pub model_form: ModelFormSource,
    /// Optional upper threshold for preheat time [s].
    pub preheat_limit_s: Option<f64>,
    /// Optional upper threshold for door-opening recovery time [s].
    pub recovery_limit_s: Option<f64>,
}

/// Paired cabinet preheat and door-opening recovery uncertainty outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct CabinetUqBundle {
    /// Preheat time to setpoint [s].
    pub preheat_s: KitchenUqOutput,
    /// Recovery time after the first door opening [s].
    pub door_recovery_s: KitchenUqOutput,
}

fn eval_cabinet_run(
    input: &CabinetUncertaintyInput,
    thermostat_offset_k: f64,
    supply_v: f64,
    door_open_s: f64,
) -> Result<(f64, f64), String> {
    if !(supply_v.is_finite() && supply_v > 50.0) {
        return Err(format!("invalid cabinet supply voltage {supply_v} V"));
    }
    if !(door_open_s.is_finite() && door_open_s > 0.5) {
        return Err(format!("invalid door opening duration {door_open_s} s"));
    }
    let scale = (supply_v / input.element_rated_v).powi(2);
    let spec = CabinetSpec {
        element_w: input.spec.element_w * scale,
        ..input.spec.clone()
    };
    let mut openings = input.day.openings.clone();
    if openings.is_empty() {
        return Err("cabinet door-recovery UQ requires at least one door opening".to_owned());
    }
    openings[0].1 = door_open_s;
    let day = CabinetDay {
        setpoint_k: input.day.setpoint_k + thermostat_offset_k,
        openings,
        ..input.day.clone()
    };
    let run = run_cabinet(&spec, &day)?;
    let ready_s = run
        .ready_s
        .ok_or_else(|| "cabinet did not reach setpoint within horizon".to_owned())?;
    let rec_s = run
        .recoveries
        .first()
        .and_then(|r| r.recovery_s)
        .ok_or_else(|| "cabinet did not recover after door opening within horizon".to_owned())?;
    Ok((ready_s, rec_s))
}

/// Propagate declared cabinet input uncertainties (`thermostat_offset_k`, `supply_v`,
/// `door_open_s`) via replicated QMC (`4 x 16 = 64` samples) into preheat and door-opening
/// recovery bands and eight-term [`EngineeringUncertaintyBudget`]s.
///
/// # Errors
/// Missing door opening, invalid voltages, or a cabinet state refused by `run_cabinet`.
pub fn cabinet_door_recovery_uq(
    input: &CabinetUncertaintyInput,
) -> Result<CabinetUqBundle, String> {
    if !(input.element_rated_v.is_finite() && input.element_rated_v > 50.0) {
        return Err(format!(
            "invalid cabinet element_rated_v {}",
            input.element_rated_v
        ));
    }
    let nominal_open_s =
        input.day.openings.first().map(|o| o.1).ok_or_else(|| {
            "cabinet door-recovery UQ requires at least one door opening".to_owned()
        })?;
    let preheat_params = vec![
        ParameterUncertainty::gaussian(
            "thermostat_offset_k",
            0.0,
            input.thermostat_offset_sd_k,
            "K",
        ),
        ParameterUncertainty::gaussian("supply_v", input.supply_v, input.supply_v_sd, "V"),
    ];
    let preheat_point = [0.0, input.supply_v];
    let preheat_s = run_qmc_scalar(
        "cabinet-preheat-s",
        "s",
        preheat_params,
        input.seed,
        &input.model_form,
        input.day.step_s,
        input.preheat_limit_s,
        &preheat_point,
        |x| Ok(eval_cabinet_run(input, x[0], x[1], nominal_open_s)?.0),
    )?;

    let recovery_params = vec![
        ParameterUncertainty::gaussian(
            "thermostat_offset_k",
            0.0,
            input.thermostat_offset_sd_k,
            "K",
        ),
        ParameterUncertainty::gaussian("supply_v", input.supply_v, input.supply_v_sd, "V"),
        ParameterUncertainty::gaussian("door_open_s", nominal_open_s, input.door_open_sd_s, "s"),
    ];
    let recovery_point = [0.0, input.supply_v, nominal_open_s];
    let door_recovery_s = run_qmc_scalar(
        "cabinet-door-recovery-s",
        "s",
        recovery_params,
        input.seed.wrapping_add(1),
        &input.model_form,
        input.day.step_s,
        input.recovery_limit_s,
        &recovery_point,
        |x| Ok(eval_cabinet_run(input, x[0], x[1], x[2])?.1),
    )?;

    Ok(CabinetUqBundle {
        preheat_s,
        door_recovery_s,
    })
}

// ---------------------------------------------------------------------------------------------
// Calibration posteriors via fs_assimilate::nonlinear::iterated::assimilate_iterated
// ---------------------------------------------------------------------------------------------

/// Independently declared non-holdout measurement uncertainty for a calibration partition fit.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationNoiseDeclaration {
    /// Source citation (e.g. test-standard power-meter and thermocouple tolerances).
    pub source: String,
    /// Measurement standard deviation for each calibration observable, in observable order.
    pub obs_std_dev: Vec<f64>,
}

impl CalibrationNoiseDeclaration {
    /// Admit a non-empty provenance string and strictly positive finite standard deviations.
    ///
    /// # Errors
    /// Empty source, wrong length, or non-positive/non-finite standard deviations.
    pub fn validate(&self, expected_obs: usize) -> Result<Vec<f64>, String> {
        if self.source.trim().is_empty() {
            return Err("calibration noise source must be explicitly declared".to_owned());
        }
        if self.obs_std_dev.len() != expected_obs {
            return Err(format!(
                "expected {expected_obs} calibration noise std_devs, got {}",
                self.obs_std_dev.len()
            ));
        }
        let mut variances = Vec::with_capacity(expected_obs);
        for (i, &sd) in self.obs_std_dev.iter().enumerate() {
            if !(sd.is_finite() && sd > 0.0) {
                return Err(format!(
                    "calibration observable {i} std_dev must be finite and positive, got {sd}"
                ));
            }
            variances.push(sd * sd);
        }
        Ok(variances)
    }
}

/// Posterior returned by [`assimilate_iterated`] on a calibration partition.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationPosterior {
    /// Appliance family identifier.
    pub family: &'static str,
    /// Basis label (`"ungraded"`).
    pub basis: &'static str,
    /// Physical parameter names in state order.
    pub parameter_names: Vec<&'static str>,
    /// Declared non-holdout measurement-noise source.
    pub noise_source: String,
    /// Stopping outcome of `assimilate_iterated`.
    pub outcome: IteratedOutcome,
    /// Local Gaussian posterior belief at stationarity.
    pub posterior: Belief,
    /// Posterior mean vector.
    pub mean: Vec<f64>,
    /// Posterior marginal standard deviations.
    pub std_dev: Vec<f64>,
    /// Posterior covariance matrix.
    pub covariance: Vec<Vec<f64>>,
    /// Number of forward model + Jacobian evaluations.
    pub evaluations: usize,
    /// Content-addressed assimilation receipt identity.
    pub receipt_id: String,
}

fn default_iterated_settings() -> IteratedSettings {
    IteratedSettings {
        max_iterations: 60,
        max_model_evaluations: 1_024,
        max_backtracks: 24,
        gradient_tolerance: 1.0e-5,
        step_tolerance: 1.0e-14,
    }
}

fn extract_posterior(
    family: &'static str,
    parameter_names: Vec<&'static str>,
    noise_source: String,
    res: fs_assimilate::nonlinear::iterated::IteratedAssimilation,
) -> Result<CalibrationPosterior, String> {
    if res.outcome() != IteratedOutcome::Stationary {
        return Err(format!(
            "{family} calibration assimilation did not reach Stationary: {:?}",
            res.outcome()
        ));
    }
    let posterior = res
        .posterior()
        .ok_or_else(|| format!("{family} stationary assimilation published no posterior belief"))?
        .clone();
    let mean = posterior.mean().to_vec();
    let covariance = posterior.covariance().to_vec();
    let std_dev = (0..mean.len())
        .map(|i| {
            posterior
                .variance(i)
                .map(|v| v.max(0.0).sqrt())
                .map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(CalibrationPosterior {
        family,
        basis: UNGRADED_BASIS,
        parameter_names,
        noise_source,
        outcome: res.outcome(),
        posterior,
        mean,
        std_dev,
        covariance,
        evaluations: res.model_evaluations(),
        receipt_id: res.receipt_id().to_owned(),
    })
}

/// Calibration-partition observations for a convection oven (`idle_w` and `preheat_final_k`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OvenCalibrationObs {
    /// Measured idle power [W].
    pub idle_w: f64,
    /// Cavity temperature during idle [K].
    pub idle_cavity_k: f64,
    /// Room temperature during idle [K].
    pub idle_room_k: f64,
    /// Measured preheat energy [J].
    pub preheat_j: f64,
    /// Measured preheat duration [s].
    pub preheat_s: f64,
    /// Measured final cavity temperature at `preheat_s` [K].
    pub preheat_final_k: f64,
    /// Room temperature at preheat start [K].
    pub preheat_room_k: f64,
}

/// Estimate convection-oven `(ua_w_k, cavity_j_k)` posterior via [`assimilate_iterated`] from
/// calibration-partition idle and preheat observations and declared instrument tolerances.
///
/// # Errors
/// Invalid observations/noise/prior or assimilation failing to reach stationarity.
pub fn calibrate_convection_oven_posterior(
    obs: &OvenCalibrationObs,
    prior_mean: [f64; 2],
    prior_sd: [f64; 2],
    noise: &CalibrationNoiseDeclaration,
) -> Result<CalibrationPosterior, String> {
    let variances = noise.validate(2)?;
    let dt_idle = obs.idle_cavity_k - obs.idle_room_k;
    if !(dt_idle > 0.0 && obs.preheat_s > 0.0 && obs.preheat_j > 0.0) {
        return Err(
            "oven calibration requires positive idle rise, preheat_s, and preheat_j".to_owned(),
        );
    }
    let power_w = obs.preheat_j / obs.preheat_s;
    let measurements = IndependentMeasurements::new(
        vec![obs.idle_w, obs.preheat_final_k],
        variances,
        vec![
            "oven-calibration-idle-power-meter".to_owned(),
            "oven-calibration-preheat-thermocouple".to_owned(),
        ],
        "kitchen-oven-calibration-v1",
    )
    .map_err(|e| e.to_string())?;

    let prior_vars = [prior_sd[0] * prior_sd[0], prior_sd[1] * prior_sd[1]];
    let res = with_cx(SIM_SEED, |cx| {
        let prior =
            Belief::diagonal(prior_mean.to_vec(), &prior_vars, cx).map_err(|e| e.to_string())?;
        assimilate_iterated(
            &prior,
            &measurements,
            default_iterated_settings(),
            |state, _cx| -> Result<ModelEvaluation, AssimError> {
                let (ua, cap) = (state[0], state[1]);
                if !(ua > 1.0e-3 && ua < 5_000.0 && cap > 100.0 && cap < 1.0e8) {
                    return Ok(ModelEvaluation::OutsideDomain);
                }
                let pred_idle = ua * dt_idle;
                let alpha = ua * obs.preheat_s / cap;
                let exp_term = (-alpha).exp();
                let pred_final = obs.preheat_room_k + (power_w / ua) * (1.0 - exp_term);
                let d_final_d_ua = (power_w / (ua * ua)) * ((1.0 + alpha) * exp_term - 1.0);
                let d_final_d_cap = -(power_w * obs.preheat_s / (cap * cap)) * exp_term;
                Ok(ModelEvaluation::Value {
                    predictions: vec![pred_idle, pred_final],
                    jacobian: vec![vec![dt_idle, 0.0], vec![d_final_d_ua, d_final_d_cap]],
                })
            },
            cx,
        )
        .map_err(|e| e.to_string())
    })?;

    extract_posterior(
        "convection-and-combi-ovens",
        vec!["ua_w_k", "cavity_j_k"],
        noise.source.clone(),
        res,
    )
}

/// Estimate griddle `(chassis_w_m2_k, attached_j_k_m2)` posterior via [`assimilate_iterated`] from
/// calibration-partition idle and preheat observations and declared instrument tolerances.
///
/// # Errors
/// Invalid observations/noise/prior, refused griddle model state, or non-stationary stop.
pub fn calibrate_griddle_posterior(
    spec: &GriddleSpec,
    p_pa: f64,
    cal: &GriddleCalibration,
    step_s: f64,
    prior_mean: [f64; 2],
    prior_sd: [f64; 2],
    noise: &CalibrationNoiseDeclaration,
) -> Result<CalibrationPosterior, String> {
    let variances = noise.validate(2)?;
    let bare = GriddleSpec {
        chassis_w_m2_k: 0.0,
        attached_j_k_m2: 0.0,
        ..spec.clone()
    };
    let probe = Griddle::new(&bare, cal.idle_room_k, p_pa)?;
    let (surface_w, _) = probe.steady_loss_w(cal.idle_surface_k, cal.idle_room_k)?;
    let area = spec.plate_m[0] * spec.plate_m[1];
    let dt_idle = cal.idle_surface_k - cal.idle_room_k;
    let zone_w = cal.preheat_j / cal.preheat_s / spec.zones as f64;
    let horizon = 4.0 * cal.preheat_s;

    let eval_preheat = |chassis: f64, attached: f64| -> Option<f64> {
        let heated = GriddleSpec {
            zone_w,
            chassis_w_m2_k: chassis,
            attached_j_k_m2: attached,
            ..spec.clone()
        };
        griddle_preheat_s(
            &heated,
            cal.preheat_room_k,
            p_pa,
            cal.ready_k,
            horizon,
            step_s,
        )
        .ok()
        .and_then(|(t, _)| t)
    };

    let measurements = IndependentMeasurements::new(
        vec![cal.idle_w, cal.preheat_s],
        variances,
        vec![
            "griddle-calibration-idle-meter".to_owned(),
            "griddle-calibration-preheat-timer".to_owned(),
        ],
        "kitchen-griddle-calibration-v1",
    )
    .map_err(|e| e.to_string())?;

    let prior_vars = [prior_sd[0] * prior_sd[0], prior_sd[1] * prior_sd[1]];
    let res = with_cx(SIM_SEED + 1, |cx| {
        let prior =
            Belief::diagonal(prior_mean.to_vec(), &prior_vars, cx).map_err(|e| e.to_string())?;
        assimilate_iterated(
            &prior,
            &measurements,
            default_iterated_settings(),
            |state, _cx| -> Result<ModelEvaluation, AssimError> {
                let (chassis, attached) = (state[0], state[1]);
                if !(chassis > 1.0e-3 && chassis < 500.0 && attached > 0.0 && attached < 1.0e6) {
                    return Ok(ModelEvaluation::OutsideDomain);
                }
                let pred_idle = surface_w + area * chassis * dt_idle;
                let Some(pred_s) = eval_preheat(chassis, attached) else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                let hc = (1.0e-3 * chassis).max(1.0e-3);
                let ha = (1.0e-3 * attached).max(50.0);
                let (Some(sp_c), Some(sm_c)) = (
                    eval_preheat(chassis + hc, attached),
                    eval_preheat((chassis - hc).max(1.0e-4), attached),
                ) else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                let (Some(sp_a), Some(sm_a)) = (
                    eval_preheat(chassis, attached + ha),
                    eval_preheat(chassis, (attached - ha).max(1.0)),
                ) else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                let d_s_d_c = (sp_c - sm_c) / ((chassis + hc) - (chassis - hc).max(1.0e-4));
                let d_s_d_a = (sp_a - sm_a) / ((attached + ha) - (attached - ha).max(1.0));
                Ok(ModelEvaluation::Value {
                    predictions: vec![pred_idle, pred_s],
                    jacobian: vec![vec![area * dt_idle, 0.0], vec![d_s_d_c, d_s_d_a]],
                })
            },
            cx,
        )
        .map_err(|e| e.to_string())
    })?;

    extract_posterior(
        "griddles-charbroilers-and-salamanders",
        vec!["chassis_w_m2_k", "attached_j_k_m2"],
        noise.source.clone(),
        res,
    )
}

/// Estimate holding-cabinet `(door_edge_w_m_k, fittings_j_k_m3)` posterior via
/// [`assimilate_iterated`] from calibration-partition idle and preheat observations and declared
/// instrument tolerances.
///
/// # Errors
/// Invalid observations/noise/prior, refused cabinet model state, or non-stationary stop.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_cabinet_posterior(
    spec: &CabinetSpec,
    p_pa: f64,
    room_rh: f64,
    cal: &CabinetCalibration,
    step_s: f64,
    prior_mean: [f64; 2],
    prior_sd: [f64; 2],
    noise: &CalibrationNoiseDeclaration,
) -> Result<CalibrationPosterior, String> {
    let variances = noise.validate(2)?;
    let bare = CabinetSpec {
        door_edge_w_m_k: 0.0,
        fittings_j_k_m3: 0.0,
        ..spec.clone()
    };
    let probe = HoldingCabinet::new(&bare, MoistAirState::new(cal.idle_room_k, room_rh), p_pa)?;
    let (wall_w, _) = probe.steady_loss_w(cal.idle_k, cal.idle_room_k)?;
    let perimeter = probe.spec().door_perimeter_m();
    let dt_idle = cal.idle_k - cal.idle_room_k;
    let element_w = cal.preheat_j / cal.preheat_s;
    let day = CabinetDay {
        room: MoistAirState::new(cal.preheat_room_k, room_rh),
        p_pa,
        horizon_s: 4.0 * cal.preheat_s,
        step_s,
        setpoint_k: cal.final_k,
        openings: Vec::new(),
        rh_set: None,
    };

    let eval_preheat = |door_edge: f64, fittings: f64| -> Option<f64> {
        let heated = CabinetSpec {
            element_w,
            door_edge_w_m_k: door_edge,
            fittings_j_k_m3: fittings,
            ..spec.clone()
        };
        run_cabinet(&heated, &day).ok().and_then(|r| r.ready_s)
    };

    let measurements = IndependentMeasurements::new(
        vec![cal.idle_w, cal.preheat_s],
        variances,
        vec![
            "cabinet-calibration-idle-meter".to_owned(),
            "cabinet-calibration-preheat-timer".to_owned(),
        ],
        "kitchen-cabinet-calibration-v1",
    )
    .map_err(|e| e.to_string())?;

    let prior_vars = [prior_sd[0] * prior_sd[0], prior_sd[1] * prior_sd[1]];
    let res = with_cx(SIM_SEED + 2, |cx| {
        let prior =
            Belief::diagonal(prior_mean.to_vec(), &prior_vars, cx).map_err(|e| e.to_string())?;
        assimilate_iterated(
            &prior,
            &measurements,
            default_iterated_settings(),
            |state, _cx| -> Result<ModelEvaluation, AssimError> {
                let (edge, fittings) = (state[0], state[1]);
                if !(edge > 1.0e-4 && edge < 50.0 && fittings > 0.0 && fittings < 2.0e5) {
                    return Ok(ModelEvaluation::OutsideDomain);
                }
                let pred_idle = wall_w + perimeter * edge * dt_idle;
                let Some(pred_s) = eval_preheat(edge, fittings) else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                let he = (1.0e-3 * edge).max(1.0e-4);
                let hf = (1.0e-3 * fittings).max(10.0);
                let (Some(sp_e), Some(sm_e)) = (
                    eval_preheat(edge + he, fittings),
                    eval_preheat((edge - he).max(1.0e-5), fittings),
                ) else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                let (Some(sp_f), Some(sm_f)) = (
                    eval_preheat(edge, fittings + hf),
                    eval_preheat(edge, (fittings - hf).max(1.0)),
                ) else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                let d_s_d_e = (sp_e - sm_e) / ((edge + he) - (edge - he).max(1.0e-5));
                let d_s_d_f = (sp_f - sm_f) / ((fittings + hf) - (fittings - hf).max(1.0));
                Ok(ModelEvaluation::Value {
                    predictions: vec![pred_idle, pred_s],
                    jacobian: vec![vec![perimeter * dt_idle, 0.0], vec![d_s_d_e, d_s_d_f]],
                })
            },
            cx,
        )
        .map_err(|e| e.to_string())
    })?;

    extract_posterior(
        "hot-holding-cabinets-and-cambros",
        vec!["door_edge_w_m_k", "fittings_j_k_m3"],
        noise.source.clone(),
        res,
    )
}

/// Calibration-partition observations for pan-cooling held-air speed (`air_speed_m_s`).
#[derive(Debug, Clone, PartialEq)]
pub struct PanCoolingCalibrationObs {
    /// Cooling request JSON describing the calibration product, container, and held-air device.
    pub cooling_request: JsonValue,
    /// Product id inside `cooling_request`.
    pub product: String,
    /// Container id inside `cooling_request`.
    pub container: String,
    /// Held-air device id inside `cooling_request` whose `air_speed_m_s` is calibrated.
    pub device: String,
    /// Site ambient state around the cooling device.
    pub ambient: Ambient,
    /// Times [s] and observed core temperatures [K] from the calibration trace.
    pub samples: Vec<(f64, f64)>,
}

fn with_device_air_speed(
    cooling: &JsonValue,
    device_id: &str,
    air_speed_m_s: f64,
) -> Result<JsonValue, String> {
    let JsonValue::Object(root) = cooling else {
        return Err("cooling request must be a JSON object".to_owned());
    };
    let mut next_root: BTreeMap<String, JsonValue> = root.clone();
    let Some(JsonValue::Array(devices)) = next_root.get("devices") else {
        return Err("cooling request missing devices array".to_owned());
    };
    let mut updated = Vec::with_capacity(devices.len());
    let mut matched = false;
    for d in devices {
        if let JsonValue::Object(dm) = d
            && matches!(dm.get("id"), Some(JsonValue::String(id)) if id == device_id)
        {
            let mut dm2 = dm.clone();
            dm2.insert("air_speed_m_s".to_owned(), JsonValue::Number(air_speed_m_s));
            updated.push(JsonValue::Object(dm2));
            matched = true;
        } else {
            updated.push(d.clone());
        }
    }
    if !matched {
        return Err(format!("cooling device {device_id:?} not found"));
    }
    next_root.insert("devices".to_owned(), JsonValue::Array(updated));
    Ok(JsonValue::Object(next_root))
}

fn interpolate_trace(t_s: &[f64], vals: &[f64], query_s: f64) -> Option<f64> {
    if t_s.is_empty() || t_s.len() != vals.len() {
        return None;
    }
    if query_s <= t_s[0] {
        return Some(vals[0]);
    }
    let last = t_s.len() - 1;
    if query_s >= t_s[last] {
        return Some(vals[last]);
    }
    for i in 0..last {
        if t_s[i] <= query_s && query_s <= t_s[i + 1] {
            let span = t_s[i + 1] - t_s[i];
            let w = if span > 0.0 {
                (query_s - t_s[i]) / span
            } else {
                0.0
            };
            return Some(vals[i] * (1.0 - w) + vals[i + 1] * w);
        }
    }
    None
}

/// Estimate pan-cooling held-air `air_speed_m_s` posterior via [`assimilate_iterated`] calling
/// [`pan_trace`] on calibration-partition core-temperature readings and declared probe tolerances.
///
/// # Errors
/// Invalid observations/noise/prior, refused cooling state, or non-stationary stop.
pub fn calibrate_pan_cooling_air_speed_posterior(
    obs: &PanCoolingCalibrationObs,
    card_dir: &Path,
    prior_mean_m_s: f64,
    prior_sd_m_s: f64,
    noise: &CalibrationNoiseDeclaration,
) -> Result<CalibrationPosterior, String> {
    if obs.samples.is_empty() {
        return Err(
            "pan-cooling calibration requires at least one core-temperature sample".to_owned(),
        );
    }
    let variances = noise.validate(obs.samples.len())?;
    let readings: Vec<f64> = obs.samples.iter().map(|&(_, t_k)| t_k).collect();
    let instruments: Vec<String> = (0..obs.samples.len())
        .map(|i| format!("pan-cooling-core-probe-{i}"))
        .collect();
    let measurements = IndependentMeasurements::new(
        readings,
        variances,
        instruments,
        "kitchen-pan-cooling-air-speed-v1",
    )
    .map_err(|e| e.to_string())?;

    let eval_at = |speed: f64| -> Option<Vec<f64>> {
        let req = with_device_air_speed(&obs.cooling_request, &obs.device, speed).ok()?;
        let tr = pan_trace(
            &req,
            &obs.product,
            &obs.container,
            &obs.device,
            obs.ambient,
            card_dir,
        )
        .ok()?;
        obs.samples
            .iter()
            .map(|&(t_q, _)| interpolate_trace(&tr.t_s, &tr.core_k, t_q))
            .collect()
    };

    let res = with_cx(SIM_SEED + 3, |cx| {
        let prior = Belief::diagonal(vec![prior_mean_m_s], &[prior_sd_m_s * prior_sd_m_s], cx)
            .map_err(|e| e.to_string())?;
        assimilate_iterated(
            &prior,
            &measurements,
            default_iterated_settings(),
            |state, _cx| -> Result<ModelEvaluation, AssimError> {
                let speed = state[0];
                if !(speed.is_finite() && speed > 0.02 && speed < 15.0) {
                    return Ok(ModelEvaluation::OutsideDomain);
                }
                let Some(pred) = eval_at(speed) else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                let h = (5.0e-3 * speed).max(2.0e-3);
                let lo = (speed - h).max(0.02);
                let hi = (speed + h).min(15.0);
                let (Some(p_hi), Some(p_lo)) = (eval_at(hi), eval_at(lo)) else {
                    return Ok(ModelEvaluation::OutsideDomain);
                };
                let denom = hi - lo;
                let jacobian = p_hi
                    .iter()
                    .zip(&p_lo)
                    .map(|(a, b)| vec![(a - b) / denom])
                    .collect();
                Ok(ModelEvaluation::Value {
                    predictions: pred,
                    jacobian,
                })
            },
            cx,
        )
        .map_err(|e| e.to_string())
    })?;

    extract_posterior(
        "blast-chillers-and-pan-cooling",
        vec!["air_speed_m_s"],
        noise.source.clone(),
        res,
    )
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use fs_convection::ThermalConductivity;
    use fs_convection::developing::evaluate_rectangular_duct_section;
    use fs_multiphase::OilCardV1;
    use fs_qty::Length;
    use fs_scenario::kitchen::parse_canonical_json;

    use super::*;
    use crate::kitchen_appliance::{
        EMISSIVITY_STAINLESS_POLISHED, FRYPOT_SHEET_14GA_M, INCH_M, LB_KG, SHEET_20GA_M,
        SHEET_22GA_M, f_to_k,
    };
    use crate::kitchen_food::{
        ClosureFamily, FoodCard, FoodGeometry, FoodSpec, embedded_food_card,
    };

    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn test_fryer_spec() -> FryerSpec {
        FryerSpec {
            rated_w: 17_000.0,
            element_rated_v: 208.0,
            supply_v: 208.0,
            active_oil_kg: 17.9,
            coldzone_oil_kg: 4.78,
            vat_width_m: 14.0 * INCH_M,
            vat_depth_m: 14.0 * INCH_M,
            vat_height_m: 14.0 * INCH_M,
            setpoint_k: f_to_k(350.0),
            frypot_sheet_m: FRYPOT_SHEET_14GA_M,
            thermostat_differential_k: 4.0 / 1.8,
            sensor_tau_s: 20.0,
            oil: OilCardV1::canola_refined(),
        }
    }

    fn test_fries_load() -> FoodLoad {
        let card_id = "potato-fry-shoestring-frozen";
        let card_text = embedded_food_card(card_id).expect("embedded frozen fries food card");
        let card = FoodCard::parse(card_id, card_text).expect("parse frozen fries card");
        FoodLoad {
            at_s: 0.0,
            duration_s: 180.0,
            basket: 0,
            food: FoodSpec {
                card,
                family: ClosureFamily::PlantTissue,
                geometry: FoodGeometry::Slab {
                    thickness_m: 0.0095,
                    area_m2: 0.0095 * 0.06,
                    both_faces: true,
                },
                n_cells: 6,
            },
            mass_kg: 1.5 * LB_KG,
            t0_k: f_to_k(5.0),
        }
    }

    fn test_cabinet_spec() -> CabinetSpec {
        CabinetSpec {
            interior_m: [23.0 * INCH_M, 25.5 * INCH_M, 58.5 * INCH_M],
            wall_m: 3.0 * INCH_M,
            liner_m: SHEET_22GA_M,
            skin_m: SHEET_20GA_M,
            insulation_k_w_m_k: 0.04,
            insulation_rho_kg_m3: 105.0,
            insulation_cp_j_kg_k: 720.0,
            fittings_j_k_m3: 15_000.0,
            doors: 1,
            door_m: [23.0 * INCH_M, 58.5 * INCH_M],
            door_edge_w_m_k: 1.0,
            element_w: 1_200.0,
            differential_k: 2.0,
            skin_emissivity: EMISSIVITY_STAINLESS_POLISHED,
            pan_water_kg: 0.0,
            humidity_w: 0.0,
            seal_air_kg_s: 0.0,
            hold_k: f_to_k(150.0),
        }
    }

    fn test_cabinet_day() -> CabinetDay {
        CabinetDay {
            room: MoistAirState::new(f_to_k(75.0), 0.45),
            p_pa: 101_325.0,
            horizon_s: 7_200.0,
            step_s: 5.0,
            setpoint_k: f_to_k(150.0),
            openings: vec![(3_600.0, 20.0)],
            rh_set: None,
        }
    }

    fn test_griddle_spec() -> GriddleSpec {
        GriddleSpec {
            zones: 3,
            zone_w: 5_400.0,
            plate_m: [36.0 * INCH_M, 24.0 * INCH_M],
            thickness_m: 1.0 * INCH_M,
            plate_k_w_m_k: 45.0,
            plate_rho_kg_m3: 7_850.0,
            plate_cp_j_kg_k: 490.0,
            emissivity: 0.25,
            chassis_w_m2_k: 12.0,
            attached_j_k_m2: 38_000.0,
            differential_k: 4.0 / 1.8,
        }
    }

    #[test]
    fn zero_input_widths_reproduce_point_run_and_seeded_replay_is_byte_identical() {
        let zero_input = FryerUncertaintyInput {
            spec: test_fryer_spec(),
            room_k: f_to_k(75.0),
            p_pa: 101_325.0,
            step_s: 5.0,
            load: test_fries_load(),
            thermostat_offset_sd_k: 0.0,
            supply_v_sd: 0.0,
            load_mass_sd_kg: 0.0,
            load_start_temp_sd_k: 0.0,
            seed: 42,
            model_form: ModelFormSource::NoCardEmpiricalConstant {
                mechanism: "fryer oil-side coefficient from the food's own steam".to_owned(),
            },
            preheat_limit_s: Some(900.0),
            recovery_limit_s: Some(300.0),
        };
        let a = fryer_preheat_and_recovery_uq(&zero_input).expect("zero-width fryer UQ");
        assert_eq!(a.preheat_s.basis, "ungraded");
        assert_eq!(a.recovery_s.basis, "ungraded");
        assert_eq!(a.preheat_s.observations.len(), 64);
        assert_eq!(a.recovery_s.observations.len(), 64);
        for &obs in &a.preheat_s.observations {
            assert!(
                (obs - a.preheat_s.point_value).abs() < 1.0e-9,
                "zero-width member {obs} != point {}",
                a.preheat_s.point_value
            );
        }
        for &obs in &a.recovery_s.observations {
            assert!(
                (obs - a.recovery_s.point_value).abs() < 1.0e-9,
                "zero-width recovery member {obs} != point {}",
                a.recovery_s.point_value
            );
        }
        // The oil-side coefficient carries explicit Unknown in ModelForm (never a card width).
        assert!(matches!(
            a.preheat_s
                .budget
                .term(EngineeringUncertaintyKind::ModelForm)
                .value(),
            TermValue::Unknown { .. }
        ));

        // Seeded replay with nonzero input widths is bit-identical.
        let wide_input = FryerUncertaintyInput {
            thermostat_offset_sd_k: 1.5,
            supply_v_sd: 3.0,
            load_mass_sd_kg: 0.05,
            load_start_temp_sd_k: 2.0,
            ..zero_input
        };
        let r1 = fryer_preheat_and_recovery_uq(&wide_input).expect("wide replay 1");
        let r2 = fryer_preheat_and_recovery_uq(&wide_input).expect("wide replay 2");
        assert_eq!(r1.preheat_s.decision_bytes(), r2.preheat_s.decision_bytes());
        assert_eq!(
            r1.recovery_s.decision_bytes(),
            r2.recovery_s.decision_bytes()
        );
        assert_eq!(r1.preheat_s.observations, r2.preheat_s.observations);
        assert_eq!(r1.recovery_s.observations, r2.recovery_s.observations);
        let b_pre = r1.preheat_s.band.expect("published preheat band");
        let b_rec = r1.recovery_s.band.expect("published recovery band");
        assert!(b_pre.p05 < b_pre.p50 && b_pre.p50 < b_pre.p95);
        assert!(b_rec.p05 < b_rec.p50 && b_rec.p50 < b_rec.p95);
    }

    #[test]
    fn card_discrepancy_rel_never_moves_qmc_band_and_infinite_card_withholds_output() {
        let base = CabinetUncertaintyInput {
            spec: test_cabinet_spec(),
            element_rated_v: 120.0,
            supply_v: 120.0,
            day: test_cabinet_day(),
            thermostat_offset_sd_k: 1.0,
            supply_v_sd: 2.0,
            door_open_sd_s: 3.0,
            seed: 77,
            model_form: ModelFormSource::ConvectionCard {
                card_id: "cabinet-wall-natural-convection".to_owned(),
                discrepancy_rel: 0.10,
                reference_qoi_magnitude: 200.0,
            },
            preheat_limit_s: Some(2_400.0),
            recovery_limit_s: Some(600.0),
        };
        let r10 = cabinet_door_recovery_uq(&base).expect("cabinet UQ at discrepancy_rel=0.10");

        let widened = CabinetUncertaintyInput {
            model_form: ModelFormSource::ConvectionCard {
                card_id: "cabinet-wall-natural-convection".to_owned(),
                discrepancy_rel: 0.30,
                reference_qoi_magnitude: 200.0,
            },
            ..base.clone()
        };
        let r30 = cabinet_door_recovery_uq(&widened).expect("cabinet UQ at discrepancy_rel=0.30");

        // p05/p50/p95 must be bit-identical: discrepancy_rel enters ONLY ModelForm.
        let b10 = r10.door_recovery_s.band.expect("published at 0.10");
        let b30 = r30.door_recovery_s.band.expect("published at 0.30");
        assert_eq!(b10.p05.to_bits(), b30.p05.to_bits());
        assert_eq!(b10.p50.to_bits(), b30.p50.to_bits());
        assert_eq!(b10.p95.to_bits(), b30.p95.to_bits());
        assert_eq!(
            r10.door_recovery_s.observations,
            r30.door_recovery_s.observations
        );
        // Meanwhile the ModelForm budget term strictly increases from 0.10*200=20 to 0.30*200=60.
        let BudgetTotal::Bounded {
            conservative_half_width: hw10,
        } = r10.door_recovery_s.budget_total
        else {
            panic!("expected bounded total at finite discrepancy_rel=0.10");
        };
        let BudgetTotal::Bounded {
            conservative_half_width: hw30,
        } = r30.door_recovery_s.budget_total
        else {
            panic!("expected bounded total at finite discrepancy_rel=0.30");
        };
        assert!(
            (hw30 - hw10 - 40.0).abs() < 1.0e-9,
            "hw10={hw10} hw30={hw30}"
        );

        // Real fs-convection positive-start section yields discrepancy_rel = INFINITY.
        let section = evaluate_rectangular_duct_section(200.0, 0.72, 0.5, 1.0, 5.0)
            .expect("developing rectangular duct section");
        let h_ev = section
            .heat_transfer_coefficient(ThermalConductivity::new(0.028), Length::new(0.05))
            .expect("section h");
        assert!(h_ev.model.discrepancy_rel.is_infinite());

        let off_domain = CabinetUncertaintyInput {
            model_form: ModelFormSource::from_convection_evidence(
                "rectangular-duct-section",
                &h_ev,
                200.0,
            ),
            ..base
        };
        let r_inf = cabinet_door_recovery_uq(&off_domain).expect("off-domain returns withheld");
        assert!(matches!(
            r_inf.door_recovery_s.status,
            BandStatus::WithheldOffDomain { .. }
        ));
        assert!(r_inf.door_recovery_s.band.is_none());
        assert!(r_inf.door_recovery_s.observations.is_empty());
        assert_eq!(
            r_inf.door_recovery_s.decision,
            Some(ComplianceDecision::Withheld)
        );
        assert!(matches!(
            r_inf.door_recovery_s.budget_total,
            BudgetTotal::Unknown { .. }
        ));
        assert!(r_inf.door_recovery_s.point_value.is_finite());
    }

    #[test]
    fn perturbing_grade_residual_leaves_budget_decision_and_interval_byte_identical() {
        let input = CabinetUncertaintyInput {
            spec: test_cabinet_spec(),
            element_rated_v: 120.0,
            supply_v: 120.0,
            day: test_cabinet_day(),
            thermostat_offset_sd_k: 0.5,
            supply_v_sd: 1.5,
            door_open_sd_s: 2.0,
            seed: 99,
            model_form: ModelFormSource::IndependentlySourcedAllowance {
                source: "declared natural-convection Nusselt correlation bound".to_owned(),
                half_width: 15.0,
            },
            preheat_limit_s: Some(2_400.0),
            recovery_limit_s: Some(600.0),
        };
        let mut out_a = cabinet_door_recovery_uq(&input)
            .expect("cabinet UQ")
            .door_recovery_s;
        let mut out_b = out_a.clone();

        let res_small = GradeResidual::from_graded_row(
            "f2140-holding-cabinet-1p65kw",
            "hot-holding-cabinets-and-cambros",
            "astm-f2140-preheat",
            "outside",
            0.5,
            "K",
        )
        .expect("small grade residual");
        let res_huge = GradeResidual::from_graded_row(
            "f2140-holding-cabinet-1p65kw",
            "hot-holding-cabinets-and-cambros",
            "astm-f2140-preheat",
            "outside",
            999.0,
            "K",
        )
        .expect("huge grade residual");
        assert!(
            res_small
                .format_report_line()
                .contains("grade_residual[report-only]")
        );
        assert_ne!(
            res_small.format_report_line(),
            res_huge.format_report_line()
        );

        out_a.attach_report_only_grade_residuals(vec![res_small]);
        out_b.attach_report_only_grade_residuals(vec![res_huge]);

        assert_eq!(out_a.decision_bytes(), out_b.decision_bytes());
        assert_eq!(out_a.budget, out_b.budget);
        assert_eq!(out_a.budget_total, out_b.budget_total);
        assert_eq!(out_a.band, out_b.band);
        assert_eq!(out_a.decision, out_b.decision);
    }

    #[test]
    fn all_four_calibration_posteriors_reach_stationary_with_declared_non_holdout_noise() {
        // 1. Convection oven posterior [ua_w_k, cavity_j_k]
        let (room_k, idle_k, final_k, preheat_s, preheat_j) = (
            f_to_k(75.0),
            f_to_k(350.0),
            f_to_k(340.0),
            15.0 * 60.0,
            2.0 * 3.6e6,
        );
        let oven_obs = OvenCalibrationObs {
            idle_w: 1_500.0,
            idle_cavity_k: idle_k,
            idle_room_k: room_k,
            preheat_j,
            preheat_s,
            preheat_final_k: final_k,
            preheat_room_k: room_k,
        };
        let oven_noise = CalibrationNoiseDeclaration {
            source: "ASTM F1496 watt-hour meter ±1% & cavity thermocouple ±0.5 K".to_owned(),
            obs_std_dev: vec![15.0, 0.5],
        };
        let oven_post = calibrate_convection_oven_posterior(
            &oven_obs,
            [12.0, 45_000.0],
            [20.0, 50_000.0],
            &oven_noise,
        )
        .expect("oven calibration posterior");
        assert_eq!(oven_post.outcome, IteratedOutcome::Stationary);
        assert_eq!(oven_post.basis, "ungraded");
        assert!((oven_post.mean[0] - 1_500.0 / (idle_k - room_k)).abs() < 0.05);
        assert!(oven_post.std_dev.iter().all(|&s| s.is_finite() && s > 0.0));

        // 2. Griddle posterior [chassis_w_m2_k, attached_j_k_m2]
        let griddle_truth = test_griddle_spec();
        let p_pa = 101_325.0;
        let g = Griddle::new(&griddle_truth, room_k, p_pa).expect("griddle");
        let g_idle_k = f_to_k(373.0);
        let (surf_w, chas_w) = g.steady_loss_w(g_idle_k, room_k).expect("griddle steady");
        let g_power = 10_600.0;
        let g_heated = GriddleSpec {
            zone_w: g_power / griddle_truth.zones as f64,
            ..griddle_truth.clone()
        };
        let g_ready_k = f_to_k(350.0);
        let (g_preheat_opt, _) =
            griddle_preheat_s(&g_heated, room_k, p_pa, g_ready_k, 7_200.0, 2.0)
                .expect("griddle preheat");
        let g_preheat_s = g_preheat_opt.expect("griddle preheats");
        let griddle_cal = GriddleCalibration {
            idle_room_k: room_k,
            idle_surface_k: g_idle_k,
            idle_w: surf_w + chas_w,
            preheat_room_k: room_k,
            ready_k: g_ready_k,
            preheat_s: g_preheat_s,
            preheat_j: g_power * g_preheat_s,
        };
        let griddle_noise = CalibrationNoiseDeclaration {
            source: "ASTM F1275 watt-hour meter ±1% & preheat clock ±5 s".to_owned(),
            obs_std_dev: vec![25.0, 5.0],
        };
        let griddle_post = calibrate_griddle_posterior(
            &griddle_truth,
            p_pa,
            &griddle_cal,
            2.0,
            [15.0, 30_000.0],
            [20.0, 40_000.0],
            &griddle_noise,
        )
        .expect("griddle calibration posterior");
        assert_eq!(griddle_post.outcome, IteratedOutcome::Stationary);
        assert!(
            (griddle_post.mean[0] - griddle_truth.chassis_w_m2_k).abs() < 0.25,
            "griddle chassis posterior {}",
            griddle_post.mean[0]
        );
        assert!(
            (griddle_post.mean[1] - griddle_truth.attached_j_k_m2).abs() < 1_000.0,
            "griddle attached posterior {}",
            griddle_post.mean[1]
        );
        assert!(
            griddle_post
                .std_dev
                .iter()
                .all(|&s| s.is_finite() && s > 0.0)
        );

        // 3. Holding cabinet posterior [door_edge_w_m_k, fittings_j_k_m3]
        let cab_truth = test_cabinet_spec();
        let rh = 0.45;
        let cab_probe =
            HoldingCabinet::new(&cab_truth, MoistAirState::new(room_k, rh), p_pa).expect("cabinet");
        let cab_idle_k = f_to_k(150.0);
        let (wall_w, edge_w) = cab_probe
            .steady_loss_w(cab_idle_k, room_k)
            .expect("cabinet steady");
        let cab_day = CabinetDay {
            room: MoistAirState::new(room_k, rh),
            p_pa,
            horizon_s: 4.0 * 3_600.0,
            step_s: 2.0,
            setpoint_k: cab_idle_k,
            openings: Vec::new(),
            rh_set: None,
        };
        let cab_preheat_s = run_cabinet(&cab_truth, &cab_day)
            .expect("cabinet preheat")
            .ready_s
            .expect("cabinet ready");
        let cab_cal = CabinetCalibration {
            idle_room_k: room_k,
            idle_k: cab_idle_k,
            idle_w: wall_w + edge_w,
            preheat_room_k: room_k,
            final_k: cab_idle_k,
            preheat_s: cab_preheat_s,
            preheat_j: cab_truth.element_w * cab_preheat_s,
        };
        let cab_noise = CalibrationNoiseDeclaration {
            source: "ASTM F2140 watt-hour meter ±1% & preheat timer ±5 s".to_owned(),
            obs_std_dev: vec![5.0, 5.0],
        };
        let cab_post = calibrate_cabinet_posterior(
            &cab_truth,
            p_pa,
            rh,
            &cab_cal,
            2.0,
            [1.3, 10_000.0],
            [2.0, 30_000.0],
            &cab_noise,
        )
        .expect("cabinet calibration posterior");
        assert_eq!(cab_post.outcome, IteratedOutcome::Stationary);
        assert!(
            (cab_post.mean[0] - cab_truth.door_edge_w_m_k).abs() < 0.01,
            "cabinet door_edge posterior {}",
            cab_post.mean[0]
        );
        assert!(
            (cab_post.mean[1] - cab_truth.fittings_j_k_m3).abs() < 600.0,
            "cabinet fittings posterior {}",
            cab_post.mean[1]
        );
        assert!(cab_post.std_dev.iter().all(|&s| s.is_finite() && s > 0.0));

        // 4. Pan-cooling air speed posterior [air_speed_m_s]
        let cooling_json = parse_canonical_json(
            r#"{
                "step_s": 60.0,
                "horizon_h": 1.0,
                "start_h": 0.0,
                "food_emissivity": 0.95,
                "rule": {
                    "start_k": 330.37,
                    "stage1_k": 294.26,
                    "stage1_h": 0.5,
                    "end_k": 278.15,
                    "total_h": 1.0
                },
                "products": [{
                    "id": "marinara",
                    "card": "sauce-marinara-tomato",
                    "family": "plant-tissue",
                    "n_cells": 6,
                    "t0_k": 330.37
                }],
                "containers": [{
                    "id": "hotel-2in",
                    "footprint_m": [0.305, 0.508],
                    "pan_depth_m": 0.0635,
                    "food_depth_m": 0.0508,
                    "emissivity": 0.25
                }],
                "devices": [{
                    "id": "cal-chiller",
                    "kind": "held_air",
                    "air_k": 276.15,
                    "air_rh": 0.85,
                    "air_speed_m_s": 1.2
                }],
                "batches": []
            }"#,
        )
        .expect("parse cooling json");
        let ambient = Ambient {
            t_k: f_to_k(75.0),
            rh: 0.45,
            p_pa,
        };
        let truth_trace = pan_trace(
            &cooling_json,
            "marinara",
            "hotel-2in",
            "cal-chiller",
            ambient,
            &root(),
        )
        .expect("truth pan trace");
        let sample_times = [1_200.0, 2_400.0, 3_600.0];
        let samples: Vec<(f64, f64)> = sample_times
            .iter()
            .map(|&t| {
                (
                    t,
                    interpolate_trace(&truth_trace.t_s, &truth_trace.core_k, t)
                        .expect("sample inside trace"),
                )
            })
            .collect();
        let pan_obs = PanCoolingCalibrationObs {
            cooling_request: cooling_json,
            product: "marinara".to_owned(),
            container: "hotel-2in".to_owned(),
            device: "cal-chiller".to_owned(),
            ambient,
            samples,
        };
        let pan_noise = CalibrationNoiseDeclaration {
            source: "Food Code 3-501.14 calibrated core probe ±0.5 K".to_owned(),
            obs_std_dev: vec![0.5, 0.5, 0.5],
        };
        let pan_post =
            calibrate_pan_cooling_air_speed_posterior(&pan_obs, &root(), 0.6, 2.0, &pan_noise)
                .expect("pan-cooling air speed posterior");
        assert_eq!(pan_post.outcome, IteratedOutcome::Stationary);
        assert!(
            (pan_post.mean[0] - 1.2).abs() < 0.05,
            "pan air speed posterior {}",
            pan_post.mean[0]
        );
        assert!(pan_post.std_dev[0].is_finite() && pan_post.std_dev[0] > 0.0);
    }
}
