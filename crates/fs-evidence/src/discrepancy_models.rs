//! Multi-family auditable model-discrepancy estimation, identifiability
//! diagnostics, and held-out predictive validation
//! (bead `frankensim-extreal-program-f85xj.7.2`).
//!
//! Why multiple auditable families + identifiability checks:
//! - Model discrepancy and physical calibration parameters can trade off
//!   against one another (Kennedy–O'Hagan confounding). A tight residual fit on
//!   calibration data proves nothing if the discrepancy basis is collinear with
//!   the parameter sensitivity subspace.
//! - Every fit enforces strict `Calibration` vs `HeldOutValidation` partition
//!   isolation, requires minimum sample counts per regime/degree-of-freedom,
//!   computes explicit collinearity identifiability diagnostics, demotes
//!   confounded fits, and validates the frozen band against strictly disjoint
//!   held-out observations.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::{ColorRank, ProvenanceHash, json_string};

/// Minimum calibration observations required per regime in [`RegimeBinnedBand`].
pub const MIN_OBS_PER_REGIME: usize = 3;

/// Maximum observations admitted in one bounded discrepancy fit.
pub const MAX_DISCREPANCY_OBS: usize = 65_536;

/// Maximum pi-group features in [`LinearPiTrend`].
pub const MAX_PI_FEATURES: usize = 16;

/// Default cosine collinearity threshold above which a joint parameter +
/// discrepancy fit is flagged as weakly identified.
pub const DEFAULT_WEAK_COLLINEARITY_COS: f64 = 0.70;

/// Default cosine collinearity threshold above which a joint parameter +
/// discrepancy fit is flagged as confounded and demoted.
pub const DEFAULT_CONFOUNDED_COLLINEARITY_COS: f64 = 0.90;

/// Typed partition role for discrepancy observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiscrepancyPartition {
    /// Calibration rows permitted for fitting candidate discrepancy models.
    Calibration,
    /// Held-out validation rows strictly forbidden during fitting.
    HeldOutValidation,
}

impl DiscrepancyPartition {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::HeldOutValidation => "held-out-validation",
        }
    }
}

/// One paired model-vs-reference observation with explicit partition role,
/// regime label, pi-group coordinates, measurement noise, and optional
/// calibration-parameter sensitivity row `d(model_pred)/d(theta)`.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscrepancyObservation {
    /// Unique non-blank observation identifier.
    pub observation_id: String,
    /// Declared partition role (`Calibration` vs `HeldOutValidation`).
    pub partition: DiscrepancyPartition,
    /// Named physical regime stratum (e.g. `"laminar-channel"`).
    pub regime: String,
    /// Dimensionless or physical predictors (`pi`-groups) in consistent schema.
    pub pi_groups: BTreeMap<String, f64>,
    /// Model prediction in `unit`.
    pub model_pred: f64,
    /// Experimental or high-fidelity reference value in `unit`.
    pub reference_obs: f64,
    /// Experimental measurement standard deviation (`>= 0.0`, finite) in `unit`.
    pub obs_sigma: f64,
    /// Physical unit of `model_pred`, `reference_obs`, and `obs_sigma`.
    pub unit: String,
    /// Optional row of calibration-parameter sensitivities `d(model_pred)/d(theta_j)`.
    /// Populate when physical parameters were co-estimated with discrepancy.
    pub param_sensitivities: Vec<f64>,
}

/// Candidate discrepancy model family selected prior to held-out evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DiscrepancyFamily {
    /// Regime-binned relative discrepancy band (`|ref - pred| / max(|pred|, floor)`).
    RegimeBinnedBand,
    /// Linear-in-pi-group additive discrepancy trend with exact OLS/ridge
    /// coefficient standard errors and prediction-interval half-width.
    LinearPiTrend {
        /// Non-negative ridge stabilization (`0.0` for pure OLS).
        ridge: f64,
        /// Normal/t quantile multiplier for predictive half-width (e.g. `2.0`).
        predictive_z: f64,
    },
}

/// Configuration frozen BEFORE held-out evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscrepancyFitConfig {
    /// Whether physical calibration parameters were pinned by independent
    /// dedicated experiments (separable) rather than co-fit with discrepancy.
    pub separable_calibration: bool,
    /// Minimum held-out empirical coverage required to admit the fitted band.
    pub required_held_out_coverage: f64,
    /// Relative denominator floor preventing divide-by-zero in relative bands.
    pub relative_floor: f64,
    /// Cosine threshold for weak identifiability.
    pub weak_collinearity_cos: f64,
    /// Cosine threshold for confounding demotion.
    pub confounded_collinearity_cos: f64,
}

impl Default for DiscrepancyFitConfig {
    fn default() -> Self {
        Self {
            separable_calibration: false,
            required_held_out_coverage: 0.90,
            relative_floor: 1.0e-12,
            weak_collinearity_cos: DEFAULT_WEAK_COLLINEARITY_COS,
            confounded_collinearity_cos: DEFAULT_CONFOUNDED_COLLINEARITY_COS,
        }
    }
}

/// Typed identifiability outcome computed before accepting a discrepancy fit.
#[derive(Debug, Clone, PartialEq)]
pub enum IdentifiabilityOutcome {
    /// Discrepancy and parameters are separately identifiable (either via
    /// dedicated separable experiments or low sensitivity-basis collinearity).
    Identified {
        /// Maximum cosine similarity between parameter sensitivities and discrepancy basis.
        max_collinearity_cos: f64,
    },
    /// Moderate collinearity between calibration parameters and discrepancy basis.
    WeaklyIdentified {
        /// Maximum cosine similarity.
        max_collinearity_cos: f64,
        /// Diagnostic detail.
        detail: String,
    },
    /// Severe parameter/discrepancy confounding: fit MUST be demoted regardless
    /// of how tight calibration residuals appear.
    Confounded {
        /// Maximum cosine similarity.
        max_collinearity_cos: f64,
        /// Diagnostic detail.
        detail: String,
    },
}

impl IdentifiabilityOutcome {
    /// Stable lowercase status label.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Identified { .. } => "identified",
            Self::WeaklyIdentified { .. } => "weakly-identified",
            Self::Confounded { .. } => "confounded",
        }
    }

    /// True when parameter/discrepancy confounding forces demotion.
    #[must_use]
    pub const fn is_confounded(&self) -> bool {
        matches!(self, Self::Confounded { .. })
    }
}

/// Per-regime statistics produced by [`DiscrepancyFamily::RegimeBinnedBand`].
#[derive(Debug, Clone, PartialEq)]
pub struct RegimeBandStats {
    /// Number of calibration observations in this regime.
    pub sample_count: usize,
    /// Mean relative discrepancy across calibration observations.
    pub mean_rel: f64,
    /// Worst observed relative discrepancy in this regime.
    pub max_rel: f64,
    /// Sample standard deviation of relative discrepancy.
    pub std_rel: f64,
    /// Conservative relative band half-width (`max_rel.max(mean_rel + 2*se)`).
    pub band_half_width_rel: f64,
}

/// Fitted linear-in-pi-group discrepancy trend `delta(x) = beta_0 + sum_j beta_j x_j`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearTrendModel {
    /// Ordered feature names matching `coefficients[1..]`.
    pub feature_names: Vec<String>,
    /// Fitted coefficients `[intercept, beta_1, ..., beta_p]`.
    pub coefficients: Vec<f64>,
    /// Coefficient standard errors `[se_0, se_1, ..., se_p]`.
    pub coeff_std_errors: Vec<f64>,
    /// Estimated residual variance `s^2 = RSS / dof` (including measurement floor).
    pub residual_variance: f64,
    /// Degrees of freedom `n - k`.
    pub degrees_of_freedom: usize,
    /// Quantile multiplier for predictive intervals.
    pub predictive_z: f64,
    /// Inverse normal matrix `(X^T X + ridge * I)^{-1}` in row-major order.
    pub xtx_inv: Vec<Vec<f64>>,
    /// Observed calibration box per pi-group (queries outside refuse).
    pub domain_bounds: BTreeMap<String, (f64, f64)>,
}

/// Fitted discrepancy predictor across supported families.
#[derive(Debug, Clone, PartialEq)]
pub enum FittedDiscrepancy {
    /// Per-regime relative band table.
    RegimeBinned {
        /// Map from regime name to fitted relative statistics.
        regimes: BTreeMap<String, RegimeBandStats>,
        /// Relative denominator floor used during fitting.
        relative_floor: f64,
    },
    /// Linear-in-pi-group additive discrepancy trend.
    LinearTrend(LinearTrendModel),
}

/// Predicted discrepancy bias and conservative half-width at one query point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscrepancyPrediction {
    /// Predicted signed additive discrepancy `E[ref - pred]` (0.0 for symmetric relative band).
    pub predicted_bias: f64,
    /// Conservative non-negative half-width in the observation's physical unit.
    pub half_width: f64,
}

/// Held-out predictive check summary produced on strictly disjoint validation rows.
#[derive(Debug, Clone, PartialEq)]
pub struct HeldOutValidationReport {
    /// Number of held-out validation observations evaluated.
    pub held_out_count: usize,
    /// Number of held-out observations whose true residual fell inside the predicted band.
    pub covered_count: usize,
    /// Empirical held-out coverage `covered_count / held_out_count`.
    pub empirical_coverage: f64,
    /// Maximum observed absolute discrepancy residual on held-out rows.
    pub max_abs_residual: f64,
    /// Maximum band exceedance `max(0, |residual - bias| - half_width)` across held-out rows.
    pub max_band_exceedance: f64,
    /// True iff `empirical_coverage >= required_held_out_coverage` and no out-of-domain failure occurred.
    pub band_passed: bool,
}

/// Complete auditable record of one discrepancy fit + identifiability analysis +
/// mandatory held-out validation (`f85xj.7.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct AuditedDiscrepancyFit {
    /// Fitted model family.
    pub model: FittedDiscrepancy,
    /// Physical unit shared by all observations in this fit.
    pub unit: String,
    /// Number of calibration observations consumed.
    pub calibration_count: usize,
    /// Identifiability assessment.
    pub identifiability: IdentifiabilityOutcome,
    /// Mandatory held-out predictive check result.
    pub held_out: HeldOutValidationReport,
    /// True iff the fit passed BOTH held-out validation AND is not confounded.
    pub admitted: bool,
    /// Epistemic authority ceiling (`Some(ColorRank::Estimated)` when admitted,
    /// `None` / `NoClaim` when confounded or rejected on held-out data).
    pub authority_ceiling: Option<ColorRank>,
    /// Deterministic content digest binding calibration IDs, model, and held-out report.
    pub fit_digest: ProvenanceHash,
}

/// Fail-closed refusal for discrepancy fitting, identifiability, or prediction.
#[derive(Debug, Clone, PartialEq)]
pub enum DiscrepancyModelError {
    /// Invalid configuration parameter.
    InvalidConfig {
        /// Parameter name.
        field: &'static str,
        /// Diagnosis.
        detail: &'static str,
    },
    /// Empty or oversized observation slice.
    InvalidObservationCount {
        /// Section name (`"calibration"` or `"held_out"`).
        section: &'static str,
        /// Observed count.
        count: usize,
    },
    /// Blank identifier, regime, or unit on an observation.
    BlankField {
        /// Observation index.
        index: usize,
        /// Field name.
        field: &'static str,
    },
    /// Non-finite numeric value or negative `obs_sigma`.
    InvalidNumeric {
        /// Observation index.
        index: usize,
        /// Field name.
        field: &'static str,
    },
    /// Duplicate observation ID within a dataset.
    DuplicateObservationId {
        /// Duplicated ID.
        observation_id: String,
    },
    /// Wrong partition supplied to fitting or held-out evaluation.
    PartitionViolation {
        /// Observation ID.
        observation_id: String,
        /// Observed partition.
        found: DiscrepancyPartition,
        /// Expected partition.
        expected: DiscrepancyPartition,
    },
    /// Same observation ID appeared in BOTH calibration and held-out sets.
    HeldOutLeakage {
        /// Leaked observation ID.
        observation_id: String,
    },
    /// Inconsistent unit, pi-group schema, or parameter sensitivity width across rows.
    InconsistentSchema {
        /// Human-readable mismatch diagnosis.
        detail: String,
    },
    /// Insufficient observations in a regime or for OLS degrees of freedom.
    InsufficientObservations {
        /// Regime or model label.
        context: String,
        /// Observed count.
        count: usize,
        /// Required minimum.
        minimum: usize,
    },
    /// Singular or ill-conditioned design matrix during linear trend fitting.
    SingularDesignMatrix,
    /// Query outside fitted regime table or pi-group calibration domain.
    QueryOutOfDomain {
        /// Human-readable reason.
        detail: String,
    },
}

impl fmt::Display for DiscrepancyModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, detail } => {
                write!(f, "invalid discrepancy config `{field}`: {detail}")
            }
            Self::InvalidObservationCount { section, count } => {
                write!(f, "discrepancy `{section}` observation count {count} out of range")
            }
            Self::BlankField { index, field } => {
                write!(f, "observation[{index}] has blank `{field}`")
            }
            Self::InvalidNumeric { index, field } => {
                write!(f, "observation[{index}] has invalid numeric `{field}`")
            }
            Self::DuplicateObservationId { observation_id } => {
                write!(f, "duplicate observation_id `{observation_id}`")
            }
            Self::PartitionViolation {
                observation_id,
                found,
                expected,
            } => write!(
                f,
                "partition violation on `{observation_id}`: found `{}`, expected `{}`",
                found.as_str(),
                expected.as_str()
            ),
            Self::HeldOutLeakage { observation_id } => write!(
                f,
                "held-out leakage refused: `{observation_id}` appears in both calibration and held-out sets"
            ),
            Self::InconsistentSchema { detail } => write!(f, "inconsistent schema: {detail}"),
            Self::InsufficientObservations {
                context,
                count,
                minimum,
            } => write!(
                f,
                "insufficient observations for `{context}`: got {count}, need at least {minimum}"
            ),
            Self::SingularDesignMatrix => {
                write!(f, "singular design matrix in linear pi-group discrepancy fit")
            }
            Self::QueryOutOfDomain { detail } => {
                write!(f, "discrepancy query out of domain: {detail}")
            }
        }
    }
}

impl std::error::Error for DiscrepancyModelError {}

fn validate_config(cfg: DiscrepancyFitConfig) -> Result<(), DiscrepancyModelError> {
    if !cfg.required_held_out_coverage.is_finite()
        || cfg.required_held_out_coverage <= 0.0
        || cfg.required_held_out_coverage > 1.0
    {
        return Err(DiscrepancyModelError::InvalidConfig {
            field: "required_held_out_coverage",
            detail: "must be finite in (0, 1]",
        });
    }
    if !cfg.relative_floor.is_finite() || cfg.relative_floor <= 0.0 {
        return Err(DiscrepancyModelError::InvalidConfig {
            field: "relative_floor",
            detail: "must be finite and positive",
        });
    }
    if !cfg.weak_collinearity_cos.is_finite()
        || !cfg.confounded_collinearity_cos.is_finite()
        || cfg.weak_collinearity_cos <= 0.0
        || cfg.confounded_collinearity_cos <= cfg.weak_collinearity_cos
        || cfg.confounded_collinearity_cos > 1.0
    {
        return Err(DiscrepancyModelError::InvalidConfig {
            field: "collinearity_cos",
            detail: "must satisfy 0 < weak < confounded <= 1",
        });
    }
    Ok(())
}

fn validate_slice(
    obs: &[DiscrepancyObservation],
    section: &'static str,
    expected_partition: DiscrepancyPartition,
) -> Result<(String, Vec<String>, usize, BTreeSet<String>), DiscrepancyModelError> {
    if obs.is_empty() || obs.len() > MAX_DISCREPANCY_OBS {
        return Err(DiscrepancyModelError::InvalidObservationCount {
            section,
            count: obs.len(),
        });
    }
    let unit = obs[0].unit.trim().to_string();
    if unit.is_empty() {
        return Err(DiscrepancyModelError::BlankField {
            index: 0,
            field: "unit",
        });
    }
    let pi_keys: Vec<String> = obs[0].pi_groups.keys().cloned().collect();
    if pi_keys.len() > MAX_PI_FEATURES {
        return Err(DiscrepancyModelError::InconsistentSchema {
            detail: format!("pi_groups count {} exceeds {MAX_PI_FEATURES}", pi_keys.len()),
        });
    }
    let sens_len = obs[0].param_sensitivities.len();
    let mut ids = BTreeSet::new();
    for (idx, row) in obs.iter().enumerate() {
        if row.observation_id.trim().is_empty() {
            return Err(DiscrepancyModelError::BlankField {
                index: idx,
                field: "observation_id",
            });
        }
        if row.regime.trim().is_empty() {
            return Err(DiscrepancyModelError::BlankField {
                index: idx,
                field: "regime",
            });
        }
        if row.unit.trim() != unit {
            return Err(DiscrepancyModelError::InconsistentSchema {
                detail: format!(
                    "observation[{idx}] unit `{}` differs from `{unit}`",
                    row.unit
                ),
            });
        }
        if row.partition != expected_partition {
            return Err(DiscrepancyModelError::PartitionViolation {
                observation_id: row.observation_id.clone(),
                found: row.partition,
                expected: expected_partition,
            });
        }
        if !ids.insert(row.observation_id.clone()) {
            return Err(DiscrepancyModelError::DuplicateObservationId {
                observation_id: row.observation_id.clone(),
            });
        }
        if !row.model_pred.is_finite() {
            return Err(DiscrepancyModelError::InvalidNumeric {
                index: idx,
                field: "model_pred",
            });
        }
        if !row.reference_obs.is_finite() {
            return Err(DiscrepancyModelError::InvalidNumeric {
                index: idx,
                field: "reference_obs",
            });
        }
        if !row.obs_sigma.is_finite() || row.obs_sigma < 0.0 {
            return Err(DiscrepancyModelError::InvalidNumeric {
                index: idx,
                field: "obs_sigma",
            });
        }
        if row.pi_groups.len() != pi_keys.len()
            || !row.pi_groups.keys().eq(pi_keys.iter())
        {
            return Err(DiscrepancyModelError::InconsistentSchema {
                detail: format!("observation[{idx}] pi_groups keys differ from schema"),
            });
        }
        for v in row.pi_groups.values() {
            if !v.is_finite() {
                return Err(DiscrepancyModelError::InvalidNumeric {
                    index: idx,
                    field: "pi_groups",
                });
            }
        }
        if row.param_sensitivities.len() != sens_len {
            return Err(DiscrepancyModelError::InconsistentSchema {
                detail: format!(
                    "observation[{idx}] param_sensitivities len {} != {sens_len}",
                    row.param_sensitivities.len()
                ),
            });
        }
        if row.param_sensitivities.iter().any(|s| !s.is_finite()) {
            return Err(DiscrepancyModelError::InvalidNumeric {
                index: idx,
                field: "param_sensitivities",
            });
        }
    }
    Ok((unit, pi_keys, sens_len, ids))
}

fn max_cosine_similarity(cols_a: &[Vec<f64>], cols_b: &[Vec<f64>]) -> f64 {
    let mut best = 0.0_f64;
    for a in cols_a {
        let norm_a = a.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm_a <= 1.0e-15 {
            continue;
        }
        for b in cols_b {
            let norm_b = b.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm_b <= 1.0e-15 {
                continue;
            }
            let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            let cos = (dot.abs() / (norm_a * norm_b)).min(1.0);
            if cos > best {
                best = cos;
            }
        }
    }
    best
}

fn assess_identifiability(
    calibration: &[DiscrepancyObservation],
    family: DiscrepancyFamily,
    pi_keys: &[String],
    sens_len: usize,
    cfg: DiscrepancyFitConfig,
) -> IdentifiabilityOutcome {
    if cfg.separable_calibration || sens_len == 0 {
        return IdentifiabilityOutcome::Identified {
            max_collinearity_cos: 0.0,
        };
    }

    let n = calibration.len();
    let mut param_cols = vec![vec![0.0; n]; sens_len];
    for (row_i, obs) in calibration.iter().enumerate() {
        for (col_j, &val) in obs.param_sensitivities.iter().enumerate() {
            param_cols[col_j][row_i] = val;
        }
    }

    let mut disc_cols: Vec<Vec<f64>> = Vec::new();
    match family {
        DiscrepancyFamily::RegimeBinnedBand => {
            let mut regimes: BTreeSet<&str> = BTreeSet::new();
            for obs in calibration {
                regimes.insert(obs.regime.as_str());
            }
            for reg in regimes {
                disc_cols.push(
                    calibration
                        .iter()
                        .map(|o| if o.regime == reg { 1.0 } else { 0.0 })
                        .collect(),
                );
            }
        }
        DiscrepancyFamily::LinearPiTrend { .. } => {
            disc_cols.push(vec![1.0; n]);
            for key in pi_keys {
                disc_cols.push(calibration.iter().map(|o| o.pi_groups[key]).collect());
            }
        }
    }

    let max_cos = max_cosine_similarity(&param_cols, &disc_cols);
    if max_cos >= cfg.confounded_collinearity_cos {
        IdentifiabilityOutcome::Confounded {
            max_collinearity_cos: max_cos,
            detail: format!(
                "parameter sensitivity subspace is collinear with discrepancy basis (max |cos|={max_cos:.4} >= {:.4}); fit demoted until calibration parameters are pinned by separable experiments",
                cfg.confounded_collinearity_cos
            ),
        }
    } else if max_cos >= cfg.weak_collinearity_cos {
        IdentifiabilityOutcome::WeaklyIdentified {
            max_collinearity_cos: max_cos,
            detail: format!(
                "moderate parameter/discrepancy collinearity (max |cos|={max_cos:.4}); interpret parameter vs discrepancy attribution cautiously"
            ),
        }
    } else {
        IdentifiabilityOutcome::Identified {
            max_collinearity_cos: max_cos,
        }
    }
}

/// Invert a small symmetric positive-definite matrix `a` (`k x k`) via
/// Gauss–Jordan elimination with partial pivoting (pure Rust, zero deps).
fn invert_matrix(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let k = a.len();
    let mut aug = vec![vec![0.0; 2 * k]; k];
    for i in 0..k {
        for j in 0..k {
            aug[i][j] = a[i][j];
        }
        aug[i][k + i] = 1.0;
    }
    for col in 0..k {
        let mut pivot_row = col;
        let mut best = aug[col][col].abs();
        for r in (col + 1)..k {
            if aug[r][col].abs() > best {
                best = aug[r][col].abs();
                pivot_row = r;
            }
        }
        if !best.is_finite() || best <= 1.0e-13 {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let piv = aug[col][col];
        for c in 0..(2 * k) {
            aug[col][c] /= piv;
        }
        for r in 0..k {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor == 0.0 {
                continue;
            }
            for c in 0..(2 * k) {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }
    let mut inv = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            let v = aug[i][k + j];
            if !v.is_finite() {
                return None;
            }
            inv[i][j] = v;
        }
    }
    Some(inv)
}

impl FittedDiscrepancy {
    /// Predict discrepancy bias and conservative half-width for one query.
    ///
    /// # Errors
    /// Returns [`DiscrepancyModelError::QueryOutOfDomain`] for unseen regimes
    /// or pi-group coordinates outside the observed calibration box.
    pub fn predict(
        &self,
        regime: &str,
        pi_groups: &BTreeMap<String, f64>,
        model_pred: f64,
    ) -> Result<DiscrepancyPrediction, DiscrepancyModelError> {
        if !model_pred.is_finite() {
            return Err(DiscrepancyModelError::QueryOutOfDomain {
                detail: "query model_pred is non-finite".into(),
            });
        }
        match self {
            Self::RegimeBinned {
                regimes,
                relative_floor,
            } => {
                let Some(stats) = regimes.get(regime) else {
                    return Err(DiscrepancyModelError::QueryOutOfDomain {
                        detail: format!("regime `{regime}` was not present in calibration data"),
                    });
                };
                let scale = model_pred.abs().max(*relative_floor);
                Ok(DiscrepancyPrediction {
                    predicted_bias: 0.0,
                    half_width: stats.band_half_width_rel * scale,
                })
            }
            Self::LinearTrend(m) => {
                let mut x = Vec::with_capacity(1 + m.feature_names.len());
                x.push(1.0);
                for feat in &m.feature_names {
                    let Some(&val) = pi_groups.get(feat) else {
                        return Err(DiscrepancyModelError::QueryOutOfDomain {
                            detail: format!("missing pi-group `{feat}`"),
                        });
                    };
                    if !val.is_finite() {
                        return Err(DiscrepancyModelError::QueryOutOfDomain {
                            detail: format!("non-finite pi-group `{feat}`"),
                        });
                    }
                    let (lo, hi) = m.domain_bounds[feat];
                    if val < lo || val > hi {
                        return Err(DiscrepancyModelError::QueryOutOfDomain {
                            detail: format!(
                                "pi-group `{feat}`={val:.4e} outside calibration box [{lo:.4e}, {hi:.4e}]"
                            ),
                        });
                    }
                    x.push(val);
                }
                let bias: f64 = x
                    .iter()
                    .zip(m.coefficients.iter())
                    .map(|(&xi, &bi)| xi * bi)
                    .sum();
                let mut quad = 0.0_f64;
                for i in 0..x.len() {
                    let mut row_dot = 0.0_f64;
                    for j in 0..x.len() {
                        row_dot += m.xtx_inv[i][j] * x[j];
                    }
                    quad += x[i] * row_dot;
                }
                let pred_var = m.residual_variance * (1.0 + quad.max(0.0));
                Ok(DiscrepancyPrediction {
                    predicted_bias: bias,
                    half_width: m.predictive_z * pred_var.max(0.0).sqrt(),
                })
            }
        }
    }
}

/// Fit one candidate discrepancy family on `calibration` rows, run
/// identifiability diagnostics, and validate the frozen fit on strictly
/// disjoint `held_out` validation rows (`f85xj.7.2`).
///
/// Order of observations in `calibration` and `held_out` does not affect the
/// fitted model or canonical digest (rows are sorted internally by
/// `observation_id`).
///
/// # Errors
/// Fails closed on partition violations, held-out leakage, duplicate IDs,
/// inconsistent units/schemas, thin regimes, or singular design matrices.
pub fn fit_and_validate_discrepancy(
    calibration: &[DiscrepancyObservation],
    held_out: &[DiscrepancyObservation],
    family: DiscrepancyFamily,
    cfg: DiscrepancyFitConfig,
) -> Result<AuditedDiscrepancyFit, DiscrepancyModelError> {
    validate_config(cfg)?;
    let (cal_unit, cal_pi, cal_sens, cal_ids) =
        validate_slice(calibration, "calibration", DiscrepancyPartition::Calibration)?;
    let (val_unit, val_pi, _, val_ids) = validate_slice(
        held_out,
        "held_out",
        DiscrepancyPartition::HeldOutValidation,
    )?;

    if cal_unit != val_unit {
        return Err(DiscrepancyModelError::InconsistentSchema {
            detail: format!("calibration unit `{cal_unit}` != held-out unit `{val_unit}`"),
        });
    }
    if cal_pi != val_pi {
        return Err(DiscrepancyModelError::InconsistentSchema {
            detail: "calibration and held-out pi_groups schemas differ".into(),
        });
    }
    for vid in &val_ids {
        if cal_ids.contains(vid) {
            return Err(DiscrepancyModelError::HeldOutLeakage {
                observation_id: vid.clone(),
            });
        }
    }

    // Sort deterministically by observation_id so permutation of input rows is invariant.
    let mut cal_sorted: Vec<&DiscrepancyObservation> = calibration.iter().collect();
    cal_sorted.sort_by(|a, b| a.observation_id.cmp(&b.observation_id));
    let mut val_sorted: Vec<&DiscrepancyObservation> = held_out.iter().collect();
    val_sorted.sort_by(|a, b| a.observation_id.cmp(&b.observation_id));

    let cal_owned: Vec<DiscrepancyObservation> = cal_sorted.iter().map(|&o| o.clone()).collect();
    let identifiability = assess_identifiability(&cal_owned, family, &cal_pi, cal_sens, cfg);

    let model = match family {
        DiscrepancyFamily::RegimeBinnedBand => {
            let mut by_regime: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for row in &cal_sorted {
                let rel = (row.reference_obs - row.model_pred).abs()
                    / row.model_pred.abs().max(cfg.relative_floor);
                by_regime.entry(row.regime.clone()).or_default().push(rel);
            }
            let mut regimes = BTreeMap::new();
            for (regime, vals) in by_regime {
                if vals.len() < MIN_OBS_PER_REGIME {
                    return Err(DiscrepancyModelError::InsufficientObservations {
                        context: format!("regime `{regime}`"),
                        count: vals.len(),
                        minimum: MIN_OBS_PER_REGIME,
                    });
                }
                let n = vals.len() as f64;
                let mean = vals.iter().sum::<f64>() / n;
                let max = vals.iter().copied().fold(0.0_f64, f64::max);
                let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>()
                    / ((vals.len() - 1) as f64);
                let std = var.max(0.0).sqrt();
                let se = std / n.sqrt();
                let band_hw = max.max(mean + 2.0 * se);
                regimes.insert(
                    regime,
                    RegimeBandStats {
                        sample_count: vals.len(),
                        mean_rel: mean,
                        max_rel: max,
                        std_rel: std,
                        band_half_width_rel: band_hw,
                    },
                );
            }
            FittedDiscrepancy::RegimeBinned {
                regimes,
                relative_floor: cfg.relative_floor,
            }
        }
        DiscrepancyFamily::LinearPiTrend {
            ridge,
            predictive_z,
        } => {
            if !ridge.is_finite() || ridge < 0.0 {
                return Err(DiscrepancyModelError::InvalidConfig {
                    field: "ridge",
                    detail: "must be finite and non-negative",
                });
            }
            if !predictive_z.is_finite() || predictive_z <= 0.0 {
                return Err(DiscrepancyModelError::InvalidConfig {
                    field: "predictive_z",
                    detail: "must be finite and positive",
                });
            }
            let k = 1 + cal_pi.len();
            let n = cal_sorted.len();
            if n < k + 2 {
                return Err(DiscrepancyModelError::InsufficientObservations {
                    context: "LinearPiTrend".into(),
                    count: n,
                    minimum: k + 2,
                });
            }
            let mut domain_bounds: BTreeMap<String, (f64, f64)> = BTreeMap::new();
            for feat in &cal_pi {
                let first = cal_sorted[0].pi_groups[feat];
                domain_bounds.insert(feat.clone(), (first, first));
            }
            let mut xtx = vec![vec![0.0_f64; k]; k];
            let mut xty = vec![0.0_f64; k];
            let mut rows_x = Vec::with_capacity(n);
            let mut ys = Vec::with_capacity(n);
            let mut mean_sigma_sq = 0.0_f64;

            for obs in &cal_sorted {
                let mut x = Vec::with_capacity(k);
                x.push(1.0);
                for feat in &cal_pi {
                    let v = obs.pi_groups[feat];
                    let (lo, hi) = domain_bounds.get_mut(feat).unwrap();
                    *lo = lo.min(v);
                    *hi = hi.max(v);
                    x.push(v);
                }
                let y = obs.reference_obs - obs.model_pred;
                mean_sigma_sq += (obs.obs_sigma * obs.obs_sigma) / (n as f64);
                for i in 0..k {
                    xty[i] += x[i] * y;
                    for j in 0..k {
                        xtx[i][j] += x[i] * x[j];
                    }
                }
                rows_x.push(x);
                ys.push(y);
            }
            for diag in 1..k {
                xtx[diag][diag] += ridge;
            }
            let xtx_inv =
                invert_matrix(&xtx).ok_or(DiscrepancyModelError::SingularDesignMatrix)?;
            let mut beta = vec![0.0_f64; k];
            for i in 0..k {
                for j in 0..k {
                    beta[i] += xtx_inv[i][j] * xty[j];
                }
            }
            let mut rss = 0.0_f64;
            for (x, &y) in rows_x.iter().zip(ys.iter()) {
                let pred: f64 = x.iter().zip(beta.iter()).map(|(&xi, &bi)| xi * bi).sum();
                let r = y - pred;
                rss += r * r;
            }
            let dof = n - k;
            let residual_variance = (rss / (dof as f64)).max(mean_sigma_sq);
            let coeff_std_errors: Vec<f64> = (0..k)
                .map(|i| (residual_variance * xtx_inv[i][i].max(0.0)).sqrt())
                .collect();

            FittedDiscrepancy::LinearTrend(LinearTrendModel {
                feature_names: cal_pi,
                coefficients: beta,
                coeff_std_errors,
                residual_variance,
                degrees_of_freedom: dof,
                predictive_z,
                xtx_inv,
                domain_bounds,
            })
        }
    };

    // Mandatory held-out evaluation on strictly disjoint validation rows.
    let mut covered_count = 0usize;
    let mut max_abs_residual = 0.0_f64;
    let mut max_band_exceedance = 0.0_f64;
    let mut all_in_domain = true;

    for row in &val_sorted {
        let residual = row.reference_obs - row.model_pred;
        max_abs_residual = max_abs_residual.max(residual.abs());
        match model.predict(&row.regime, &row.pi_groups, row.model_pred) {
            Ok(pred) => {
                // Include experimental measurement noise in quadrature when checking held-out coverage.
                let eff_hw = (pred.half_width * pred.half_width + row.obs_sigma * row.obs_sigma).sqrt();
                let dev = (residual - pred.predicted_bias).abs();
                if dev <= eff_hw {
                    covered_count += 1;
                } else {
                    max_band_exceedance = max_band_exceedance.max(dev - eff_hw);
                }
            }
            Err(_) => {
                all_in_domain = false;
                max_band_exceedance = f64::INFINITY;
            }
        }
    }

    let held_out_count = val_sorted.len();
    let empirical_coverage = covered_count as f64 / held_out_count as f64;
    let band_passed = all_in_domain && empirical_coverage >= cfg.required_held_out_coverage;
    let held_out_report = HeldOutValidationReport {
        held_out_count,
        covered_count,
        empirical_coverage,
        max_abs_residual,
        max_band_exceedance,
        band_passed,
    };

    let admitted = band_passed && !identifiability.is_confounded();
    let authority_ceiling = if admitted {
        Some(ColorRank::Estimated)
    } else {
        None
    };

    let mut fit = AuditedDiscrepancyFit {
        model,
        unit: cal_unit,
        calibration_count: cal_sorted.len(),
        identifiability,
        held_out: held_out_report,
        admitted,
        authority_ceiling,
        fit_digest: ProvenanceHash(0),
    };
    let mut digest_input = fit.to_canonical_json();
    for id in &cal_ids {
        let _ = write!(digest_input, "|cal:{id}");
    }
    for id in &val_ids {
        let _ = write!(digest_input, "|val:{id}");
    }
    fit.fit_digest = ProvenanceHash::of_bytes(digest_input.as_bytes());
    Ok(fit)
}

impl AuditedDiscrepancyFit {
    /// Deterministic JSON audit summary of this discrepancy fit.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let family = match &self.model {
            FittedDiscrepancy::RegimeBinned { .. } => "regime-binned-band",
            FittedDiscrepancy::LinearTrend(_) => "linear-pi-trend",
        };
        let auth = match self.authority_ceiling {
            Some(ColorRank::Estimated) => "\"Estimated\"",
            Some(ColorRank::Validated) => "\"Validated\"",
            Some(ColorRank::Verified) => "\"Verified\"",
            None => "\"NoClaim\"",
        };
        let exc = if self.held_out.max_band_exceedance.is_finite() {
            format!("{:.17e}", self.held_out.max_band_exceedance)
        } else {
            "\"out-of-domain\"".to_string()
        };
        format!(
            "{{\"schema\":\"frankensim.evidence.discrepancy-fit.v1\",\"family\":{},\"unit\":{},\"calibration_count\":{},\"identifiability\":{},\"held_out_count\":{},\"held_out_covered\":{},\"held_out_coverage\":{:.17e},\"max_band_exceedance\":{},\"admitted\":{},\"authority_ceiling\":{auth}}}",
            json_string(family),
            json_string(&self.unit),
            self.calibration_count,
            json_string(self.identifiability.as_str()),
            self.held_out.held_out_count,
            self.held_out.covered_count,
            self.held_out.empirical_coverage,
            exc,
            self.admitted,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_obs(
        id: &str,
        partition: DiscrepancyPartition,
        regime: &str,
        re: f64,
        model_pred: f64,
        reference_obs: f64,
        sens: Vec<f64>,
    ) -> DiscrepancyObservation {
        let mut pi = BTreeMap::new();
        pi.insert("Re".into(), re);
        DiscrepancyObservation {
            observation_id: id.into(),
            partition,
            regime: regime.into(),
            pi_groups: pi,
            model_pred,
            reference_obs,
            obs_sigma: 0.05,
            unit: "K".into(),
            param_sensitivities: sens,
        }
    }

    #[test]
    fn linear_pi_trend_recovers_injected_discrepancy_and_passes_held_out() {
        // True discrepancy: delta(Re) = 1.5 + 0.02 * Re (separable calibration).
        let cal: Vec<DiscrepancyObservation> = (0..12)
            .map(|i| {
                let re = 100.0 + (i as f64) * 20.0;
                let pred = 320.0;
                let noise = if i % 2 == 0 { 0.04 } else { -0.04 };
                let truth = pred + 1.5 + 0.02 * re + noise;
                make_obs(
                    &format!("cal-{i}"),
                    DiscrepancyPartition::Calibration,
                    "laminar",
                    re,
                    pred,
                    truth,
                    vec![],
                )
            })
            .collect();
        let val: Vec<DiscrepancyObservation> = (0..6)
            .map(|i| {
                let re = 110.0 + (i as f64) * 35.0;
                let pred = 320.0;
                let truth = pred + 1.5 + 0.02 * re;
                make_obs(
                    &format!("val-{i}"),
                    DiscrepancyPartition::HeldOutValidation,
                    "laminar",
                    re,
                    pred,
                    truth,
                    vec![],
                )
            })
            .collect();

        let fit = fit_and_validate_discrepancy(
            &cal,
            &val,
            DiscrepancyFamily::LinearPiTrend {
                ridge: 0.0,
                predictive_z: 2.5,
            },
            DiscrepancyFitConfig {
                separable_calibration: true,
                ..DiscrepancyFitConfig::default()
            },
        )
        .expect("fit succeeds");

        assert!(fit.admitted);
        assert_eq!(fit.authority_ceiling, Some(ColorRank::Estimated));
        assert_eq!(fit.held_out.covered_count, 6);
        let FittedDiscrepancy::LinearTrend(ref m) = fit.model else {
            panic!("expected LinearTrend");
        };
        assert!((m.coefficients[0] - 1.5).abs() < 0.05, "intercept={}", m.coefficients[0]);
        assert!((m.coefficients[1] - 0.02).abs() < 1e-3, "slope={}", m.coefficients[1]);

        // Permutation invariance: reversing rows gives identical digest.
        let mut cal_rev = cal.clone();
        cal_rev.reverse();
        let mut val_rev = val.clone();
        val_rev.reverse();
        let fit_rev = fit_and_validate_discrepancy(
            &cal_rev,
            &val_rev,
            DiscrepancyFamily::LinearPiTrend {
                ridge: 0.0,
                predictive_z: 2.5,
            },
            DiscrepancyFitConfig {
                separable_calibration: true,
                ..DiscrepancyFitConfig::default()
            },
        )
        .expect("reversed fit");
        assert_eq!(fit.fit_digest, fit_rev.fit_digest);
    }

    #[test]
    fn confounded_parameter_discrepancy_fit_is_demoted_even_with_perfect_held_out() {
        // Parameter sensitivity d(pred)/d(theta) == 1.0 is 100% collinear with constant discrepancy!
        let cal: Vec<DiscrepancyObservation> = (0..6)
            .map(|i| {
                let re = 100.0 + (i as f64) * 10.0;
                make_obs(
                    &format!("c-{i}"),
                    DiscrepancyPartition::Calibration,
                    "turbulent",
                    re,
                    300.0,
                    306.0,
                    vec![1.0],
                )
            })
            .collect();
        let val: Vec<DiscrepancyObservation> = (0..4)
            .map(|i| {
                let re = 105.0 + (i as f64) * 10.0;
                make_obs(
                    &format!("v-{i}"),
                    DiscrepancyPartition::HeldOutValidation,
                    "turbulent",
                    re,
                    300.0,
                    306.0,
                    vec![1.0],
                )
            })
            .collect();

        let fit = fit_and_validate_discrepancy(
            &cal,
            &val,
            DiscrepancyFamily::RegimeBinnedBand,
            DiscrepancyFitConfig::default(),
        )
        .expect("confounded fit still returns audited demoted record");

        assert!(fit.held_out.band_passed, "held-out residuals are tight");
        assert!(
            fit.identifiability.is_confounded(),
            "collinear constant sensitivity MUST be flagged Confounded"
        );
        assert!(!fit.admitted, "confounded fit MUST NOT be admitted");
        assert_eq!(fit.authority_ceiling, None);
    }

    #[test]
    fn held_out_failure_leakage_wrong_partition_and_thin_regime_are_rejected() {
        // 1. Regime-binned band fails held-out when discrepancy jumps on held-out split.
        let cal: Vec<DiscrepancyObservation> = (0..4)
            .map(|i| {
                make_obs(
                    &format!("cal-{i}"),
                    DiscrepancyPartition::Calibration,
                    "steady",
                    50.0 + i as f64,
                    300.0,
                    300.3,
                    vec![],
                )
            })
            .collect();
        let val_shifted: Vec<DiscrepancyObservation> = (0..4)
            .map(|i| {
                make_obs(
                    &format!("val-{i}"),
                    DiscrepancyPartition::HeldOutValidation,
                    "steady",
                    50.0 + i as f64,
                    300.0,
                    315.0,
                    vec![],
                )
            })
            .collect();
        let rejected = fit_and_validate_discrepancy(
            &cal,
            &val_shifted,
            DiscrepancyFamily::RegimeBinnedBand,
            DiscrepancyFitConfig::default(),
        )
        .expect("returns rejected audit record");
        assert!(!rejected.held_out.band_passed);
        assert!(!rejected.admitted);
        assert_eq!(rejected.authority_ceiling, None);
        assert!(rejected.held_out.max_band_exceedance > 10.0);

        // 2. Leakage mutant: overlapping observation_id in calibration and held-out refuses.
        let mut val_leak = val_shifted.clone();
        val_leak[0].observation_id = "cal-0".into();
        assert!(matches!(
            fit_and_validate_discrepancy(
                &cal,
                &val_leak,
                DiscrepancyFamily::RegimeBinnedBand,
                DiscrepancyFitConfig::default()
            ),
            Err(DiscrepancyModelError::HeldOutLeakage { .. })
        ));

        // 3. Partition mutant: passing HeldOutValidation rows to calibration refuses.
        assert!(matches!(
            fit_and_validate_discrepancy(
                &val_shifted,
                &val_shifted,
                DiscrepancyFamily::RegimeBinnedBand,
                DiscrepancyFitConfig::default()
            ),
            Err(DiscrepancyModelError::PartitionViolation { .. })
        ));

        // 4. Thin regime (< MIN_OBS_PER_REGIME) refuses.
        assert!(matches!(
            fit_and_validate_discrepancy(
                &cal[..2],
                &val_shifted,
                DiscrepancyFamily::RegimeBinnedBand,
                DiscrepancyFitConfig::default()
            ),
            Err(DiscrepancyModelError::InsufficientObservations { .. })
        ));
    }
}
