//! Identifiability-gated joint parameter, state, and model-discrepancy
//! inference (bead `frankensim-extreal-program-f85xj.12.6`).
//!
//! Solves the augmented linear-Gaussian MAP update over
//! `z = [theta_params, x_state, delta_discrepancy]` with posterior covariance
//! `P_post = (H^T R^{-1} H + P_0^{-1})^{-1}` and enforces THREE mechanical
//! admission gates before any update may move project model state:
//! 1. **Identifiability gate** — computes noise-weighted block collinearity
//!    between `H_param` and `H_disc` (unless `separable_pinning` is declared).
//!    Collinear / confounded fits refuse admission regardless of calibration fit.
//! 2. **Held-out error-absorption gate** — evaluates prior vs posterior on
//!    strictly disjoint held-out validation rows. An update that improves
//!    calibration fit while worsening held-out RMSE is diagnosed as
//!    `error_absorption_detected = true` and refused.
//! 3. **Empirical coverage gate** — runs
//!    [`fs_evidence::coverage::verify_empirical_coverage`] on posterior
//!    predictive intervals; subgroup miscalibration refuses admission.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeSet;
use std::fmt::Write as _;

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ColorRank;
use fs_evidence::coverage::{
    CoverageConfig, CoverageObservation, CoveragePartition, CoverageReport,
    verify_empirical_coverage,
};

const JOINT_RECEIPT_DOMAIN: &str = "org.frankensim.fs-assimilate.joint-inference.v1";

/// Maximum augmented state dimension `(n_param + n_state + n_disc)`.
pub const MAX_JOINT_DIM: usize = 64;

/// Maximum observations admitted per partition in one joint update.
pub const MAX_JOINT_OBS: usize = 16_384;

/// Typed partition role for joint inference observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JointPartition {
    /// Calibration rows used to compute the MAP update.
    Calibration,
    /// Strictly disjoint held-out rows used only to adjudicate update admission.
    HeldOut,
}

impl JointPartition {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::HeldOut => "held-out",
        }
    }
}

/// One linearized observation row coupling physical parameters, state, and
/// discrepancy basis functions to an experimental measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct JointObservation {
    /// Unique non-blank observation identifier.
    pub observation_id: String,
    /// Declared partition role (`Calibration` vs `HeldOut`).
    pub partition: JointPartition,
    /// Operating-regime / subgroup stratum for coverage verification.
    pub stratum: String,
    /// Quantity-of-interest identifier.
    pub qoi_name: String,
    /// Physical unit of `prior_pred`, `observed`, and `obs_sigma`.
    pub unit: String,
    /// Prior model prediction at the nominal linearization point.
    pub prior_pred: f64,
    /// Observed measurement value.
    pub observed: f64,
    /// Strictly positive finite measurement noise standard deviation.
    pub obs_sigma: f64,
    /// Jacobian row with respect to physical parameters `theta` (`len == n_param`).
    pub h_param: Vec<f64>,
    /// Jacobian row with respect to latent state `x` (`len == n_state`).
    pub h_state: Vec<f64>,
    /// Discrepancy basis row with respect to discrepancy coefficients `delta` (`len == n_disc`).
    pub h_disc: Vec<f64>,
}

/// Prior specification and physical bounds over `z = [theta, x, delta]`.
#[derive(Debug, Clone, PartialEq)]
pub struct JointPrior {
    /// Stable lineage identifier of the prior model state.
    pub prior_id: String,
    /// Physical parameter names (`len == n_param`).
    pub param_names: Vec<String>,
    /// Latent state names (`len == n_state`).
    pub state_names: Vec<String>,
    /// Discrepancy coefficient names (`len == n_disc`).
    pub disc_names: Vec<String>,
    /// Prior mean vector `[theta_0, x_0, delta_0]` (`len == n_param + n_state + n_disc`).
    pub prior_mean: Vec<f64>,
    /// Strictly positive prior standard deviations (`len == prior_mean.len()`).
    pub prior_std: Vec<f64>,
    /// Physical admissibility bounds `[lo, hi]` for each parameter (`len == n_param`).
    pub param_bounds: Vec<(f64, f64)>,
}

/// Frozen configuration governing identifiability and admission gating.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointInferenceConfig {
    /// True only when physical parameters were pinned by dedicated independent
    /// experiments rather than co-estimated alongside discrepancy.
    pub separable_pinning: bool,
    /// Cosine collinearity threshold above which parameter/discrepancy coupling
    /// triggers [`JointIdentifiabilityVerdict::Constrained`].
    pub weak_collinearity_cos: f64,
    /// Cosine collinearity threshold above which parameter/discrepancy coupling
    /// triggers [`JointIdentifiabilityVerdict::RefusedConfounded`].
    pub confounded_collinearity_cos: f64,
    /// Normal quantile multiplier for posterior predictive coverage intervals (e.g. `1.96`).
    pub predictive_z: f64,
    /// Advertised nominal coverage level evaluated on held-out predictive bands.
    pub nominal_coverage: f64,
    /// Minimum held-out samples per stratum for coverage verification.
    pub min_stratum_samples: usize,
}

impl Default for JointInferenceConfig {
    fn default() -> Self {
        Self {
            separable_pinning: false,
            weak_collinearity_cos: 0.70,
            confounded_collinearity_cos: 0.90,
            predictive_z: 1.96,
            nominal_coverage: 0.90,
            min_stratum_samples: 3,
        }
    }
}

/// Typed identifiability gate outcome (`f85xj.12.6`).
#[derive(Debug, Clone, PartialEq)]
pub enum JointIdentifiabilityVerdict {
    /// Parameter and discrepancy blocks are separately identifiable.
    Allowed {
        /// Maximum noise-weighted cosine similarity between `H_param` and `H_disc`.
        max_collinearity_cos: f64,
    },
    /// Moderate parameter/discrepancy coupling; update remains constrained/estimated.
    Constrained {
        /// Maximum noise-weighted cosine similarity.
        max_collinearity_cos: f64,
        /// Coupled `(param_name, disc_name)` pairs.
        coupled_pairs: Vec<(String, String)>,
        /// Diagnosis.
        detail: String,
    },
    /// Severe parameter/discrepancy confounding or rank collapse; update MUST refuse.
    RefusedConfounded {
        /// Maximum noise-weighted cosine similarity.
        max_collinearity_cos: f64,
        /// Confounded `(param_name, disc_name)` pairs.
        confounded_pairs: Vec<(String, String)>,
        /// Diagnosis.
        detail: String,
    },
}

impl JointIdentifiabilityVerdict {
    /// Stable lowercase status label.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Allowed { .. } => "allowed",
            Self::Constrained { .. } => "constrained",
            Self::RefusedConfounded { .. } => "refused-confounded",
        }
    }

    /// True iff confounding blocks update admission.
    #[must_use]
    pub const fn is_refused(&self) -> bool {
        matches!(self, Self::RefusedConfounded { .. })
    }
}

/// Immutable lineage receipt produced by one identifiability-gated joint update
/// (`f85xj.12.6`).
#[derive(Debug, Clone, PartialEq)]
pub struct JointUpdateReceipt {
    /// Prior model state lineage ID.
    pub prior_id: String,
    /// Identifiability verdict.
    pub identifiability: JointIdentifiabilityVerdict,
    /// Updated posterior mean `[theta_post, x_post, delta_post]`.
    pub posterior_mean: Vec<f64>,
    /// Posterior standard deviations `sqrt(diag(P_post))`.
    pub posterior_std: Vec<f64>,
    /// Parameter names whose posterior mean violated declared `param_bounds`.
    pub out_of_bounds_params: Vec<String>,
    /// Calibration RMSE before the update.
    pub cal_rmse_before: f64,
    /// Calibration RMSE after the update.
    pub cal_rmse_after: f64,
    /// Held-out RMSE before the update.
    pub held_out_rmse_before: f64,
    /// Held-out RMSE after the update.
    pub held_out_rmse_after: f64,
    /// True when calibration improved while held-out worsened (error absorption!).
    pub error_absorption_detected: bool,
    /// Stratified empirical coverage report over held-out posterior intervals.
    pub coverage_report: CoverageReport,
    /// Final mechanical admission decision (`true` iff ALL gates passed).
    pub update_admitted: bool,
    /// Authority ceiling (`Some(ColorRank::Estimated)` when admitted, `None` when refused).
    pub authority_ceiling: Option<ColorRank>,
    /// Ordered human-readable refusal reasons (empty iff `update_admitted == true`).
    pub refusal_reasons: Vec<String>,
    /// Deterministic BLAKE3 lineage digest binding prior, observations, and verdict.
    pub receipt_digest: ContentHash,
}

/// Fail-closed structural/numerical errors during joint inference setup.
#[derive(Debug, Clone, PartialEq)]
pub enum JointInferenceError {
    /// Invalid config parameter.
    InvalidConfig {
        /// Parameter name.
        field: &'static str,
        /// Reason.
        detail: &'static str,
    },
    /// Malformed prior dimensions, blank names, non-positive prior std, or reversed bounds.
    InvalidPrior {
        /// Diagnosis.
        detail: String,
    },
    /// Empty or oversized observation list.
    InvalidObservationCount {
        /// Section (`"calibration"` or `"held_out"`).
        section: &'static str,
        /// Observed length.
        count: usize,
    },
    /// Partition mismatch on an observation row.
    PartitionViolation {
        /// Observation ID.
        observation_id: String,
        /// Observed partition.
        found: JointPartition,
        /// Expected partition.
        expected: JointPartition,
    },
    /// Calibration and held-out sets shared an observation ID.
    HeldOutLeakage {
        /// Leaked observation ID.
        observation_id: String,
    },
    /// Duplicate observation ID within one partition.
    DuplicateObservationId {
        /// Duplicated ID.
        observation_id: String,
    },
    /// Observation row had invalid numerics, blank fields, or mismatched Jacobian width.
    InvalidObservation {
        /// Index.
        index: usize,
        /// Diagnosis.
        detail: String,
    },
    /// Normal matrix `H^T R^{-1} H + P_0^{-1}` was singular or ill-conditioned.
    SingularInformationMatrix,
}

impl fmt::Display for JointInferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, detail } => {
                write!(f, "invalid joint-inference config `{field}`: {detail}")
            }
            Self::InvalidPrior { detail } => write!(f, "invalid joint prior: {detail}"),
            Self::InvalidObservationCount { section, count } => {
                write!(f, "joint `{section}` observation count {count} out of range")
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
            Self::HeldOutLeakage { observation_id } => {
                write!(f, "held-out leakage refused on `{observation_id}`")
            }
            Self::DuplicateObservationId { observation_id } => {
                write!(f, "duplicate observation_id `{observation_id}`")
            }
            Self::InvalidObservation { index, detail } => {
                write!(f, "observation[{index}] invalid: {detail}")
            }
            Self::SingularInformationMatrix => {
                write!(f, "augmented posterior information matrix is singular")
            }
        }
    }
}

impl std::error::Error for JointInferenceError {}

fn invert_spd(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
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

fn validate_obs_slice(
    obs: &[JointObservation],
    section: &'static str,
    expected: JointPartition,
    n_param: usize,
    n_state: usize,
    n_disc: usize,
) -> Result<BTreeSet<String>, JointInferenceError> {
    if obs.is_empty() || obs.len() > MAX_JOINT_OBS {
        return Err(JointInferenceError::InvalidObservationCount {
            section,
            count: obs.len(),
        });
    }
    let mut ids = BTreeSet::new();
    for (idx, row) in obs.iter().enumerate() {
        if row.observation_id.trim().is_empty() {
            return Err(JointInferenceError::InvalidObservation {
                index: idx,
                detail: "blank observation_id".into(),
            });
        }
        if row.partition != expected {
            return Err(JointInferenceError::PartitionViolation {
                observation_id: row.observation_id.clone(),
                found: row.partition,
                expected,
            });
        }
        if !ids.insert(row.observation_id.clone()) {
            return Err(JointInferenceError::DuplicateObservationId {
                observation_id: row.observation_id.clone(),
            });
        }
        if row.stratum.trim().is_empty()
            || row.qoi_name.trim().is_empty()
            || row.unit.trim().is_empty()
        {
            return Err(JointInferenceError::InvalidObservation {
                index: idx,
                detail: "blank stratum, qoi_name, or unit".into(),
            });
        }
        if !row.prior_pred.is_finite()
            || !row.observed.is_finite()
            || !row.obs_sigma.is_finite()
            || row.obs_sigma <= 0.0
        {
            return Err(JointInferenceError::InvalidObservation {
                index: idx,
                detail: "prior_pred/observed must be finite and obs_sigma > 0".into(),
            });
        }
        if row.h_param.len() != n_param
            || row.h_state.len() != n_state
            || row.h_disc.len() != n_disc
        {
            return Err(JointInferenceError::InvalidObservation {
                index: idx,
                detail: "Jacobian block lengths do not match JointPrior".into(),
            });
        }
        if row
            .h_param
            .iter()
            .chain(row.h_state.iter())
            .chain(row.h_disc.iter())
            .any(|v| !v.is_finite())
        {
            return Err(JointInferenceError::InvalidObservation {
                index: idx,
                detail: "non-finite Jacobian entry".into(),
            });
        }
    }
    Ok(ids)
}

fn concat_h(row: &JointObservation) -> Vec<f64> {
    let mut h = Vec::with_capacity(row.h_param.len() + row.h_state.len() + row.h_disc.len());
    h.extend_from_slice(&row.h_param);
    h.extend_from_slice(&row.h_state);
    h.extend_from_slice(&row.h_disc);
    h
}

/// Execute one identifiability-gated joint parameter/state/discrepancy update
/// and adjudicate admission against strictly disjoint held-out validation rows
/// (`f85xj.12.6`).
///
/// Order of `calibration` and `held_out` slices does not alter the posterior or
/// `receipt_digest` (sorted internally by `observation_id`).
///
/// # Errors
/// Fails closed on invalid config/prior, partition violations, held-out
/// leakage, duplicate IDs, malformed observations, or singular information matrix.
pub fn run_identifiability_gated_joint_update(
    prior: &JointPrior,
    calibration: &[JointObservation],
    held_out: &[JointObservation],
    cfg: JointInferenceConfig,
) -> Result<JointUpdateReceipt, JointInferenceError> {
    if !cfg.weak_collinearity_cos.is_finite()
        || !cfg.confounded_collinearity_cos.is_finite()
        || cfg.weak_collinearity_cos <= 0.0
        || cfg.confounded_collinearity_cos <= cfg.weak_collinearity_cos
        || cfg.confounded_collinearity_cos > 1.0
    {
        return Err(JointInferenceError::InvalidConfig {
            field: "collinearity_cos",
            detail: "must satisfy 0 < weak < confounded <= 1",
        });
    }
    if !cfg.predictive_z.is_finite() || cfg.predictive_z <= 0.0 {
        return Err(JointInferenceError::InvalidConfig {
            field: "predictive_z",
            detail: "must be finite and positive",
        });
    }
    if !cfg.nominal_coverage.is_finite()
        || cfg.nominal_coverage <= 0.0
        || cfg.nominal_coverage >= 1.0
    {
        return Err(JointInferenceError::InvalidConfig {
            field: "nominal_coverage",
            detail: "must be finite in (0, 1)",
        });
    }
    if cfg.min_stratum_samples == 0 {
        return Err(JointInferenceError::InvalidConfig {
            field: "min_stratum_samples",
            detail: "must be >= 1",
        });
    }

    if prior.prior_id.trim().is_empty() {
        return Err(JointInferenceError::InvalidPrior {
            detail: "prior_id must be non-blank".into(),
        });
    }
    let n_param = prior.param_names.len();
    let n_state = prior.state_names.len();
    let n_disc = prior.disc_names.len();
    let dim = n_param + n_state + n_disc;
    if dim == 0 || dim > MAX_JOINT_DIM {
        return Err(JointInferenceError::InvalidPrior {
            detail: format!("augmented dimension {dim} outside 1..={MAX_JOINT_DIM}"),
        });
    }
    if prior.prior_mean.len() != dim || prior.prior_std.len() != dim {
        return Err(JointInferenceError::InvalidPrior {
            detail: "prior_mean and prior_std lengths must equal n_param + n_state + n_disc".into(),
        });
    }
    if prior.param_bounds.len() != n_param {
        return Err(JointInferenceError::InvalidPrior {
            detail: "param_bounds length must equal n_param".into(),
        });
    }
    if prior.prior_mean.iter().any(|v| !v.is_finite())
        || prior.prior_std.iter().any(|s| !s.is_finite() || *s <= 0.0)
    {
        return Err(JointInferenceError::InvalidPrior {
            detail: "prior_mean must be finite and prior_std strictly positive".into(),
        });
    }
    for (i, &(lo, hi)) in prior.param_bounds.iter().enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(JointInferenceError::InvalidPrior {
                detail: format!("invalid param_bounds[{i}]"),
            });
        }
    }

    let cal_ids = validate_obs_slice(
        calibration,
        "calibration",
        JointPartition::Calibration,
        n_param,
        n_state,
        n_disc,
    )?;
    let val_ids = validate_obs_slice(
        held_out,
        "held_out",
        JointPartition::HeldOut,
        n_param,
        n_state,
        n_disc,
    )?;
    for vid in &val_ids {
        if cal_ids.contains(vid) {
            return Err(JointInferenceError::HeldOutLeakage {
                observation_id: vid.clone(),
            });
        }
    }

    let mut cal_sorted: Vec<&JointObservation> = calibration.iter().collect();
    cal_sorted.sort_by(|a, b| a.observation_id.cmp(&b.observation_id));
    let mut val_sorted: Vec<&JointObservation> = held_out.iter().collect();
    val_sorted.sort_by(|a, b| a.observation_id.cmp(&b.observation_id));

    // 1. Identifiability gate: noise-weighted collinearity between H_param and H_disc.
    let identifiability = if cfg.separable_pinning || n_param == 0 || n_disc == 0 {
        JointIdentifiabilityVerdict::Allowed {
            max_collinearity_cos: 0.0,
        }
    } else {
        let mut max_cos = 0.0_f64;
        let mut confounded_pairs = Vec::new();
        let mut coupled_pairs = Vec::new();
        for p in 0..n_param {
            let mut norm_p_sq = 0.0_f64;
            for row in &cal_sorted {
                let w = row.h_param[p] / row.obs_sigma;
                norm_p_sq += w * w;
            }
            let norm_p = norm_p_sq.sqrt();
            for d in 0..n_disc {
                let mut norm_d_sq = 0.0_f64;
                let mut dot = 0.0_f64;
                for row in &cal_sorted {
                    let wp = row.h_param[p] / row.obs_sigma;
                    let wd = row.h_disc[d] / row.obs_sigma;
                    norm_d_sq += wd * wd;
                    dot += wp * wd;
                }
                let norm_d = norm_d_sq.sqrt();
                if norm_p > 1.0e-15 && norm_d > 1.0e-15 {
                    let cos = (dot.abs() / (norm_p * norm_d)).min(1.0);
                    if cos > max_cos {
                        max_cos = cos;
                    }
                    if cos >= cfg.confounded_collinearity_cos {
                        confounded_pairs
                            .push((prior.param_names[p].clone(), prior.disc_names[d].clone()));
                    } else if cos >= cfg.weak_collinearity_cos {
                        coupled_pairs
                            .push((prior.param_names[p].clone(), prior.disc_names[d].clone()));
                    }
                }
            }
        }
        if !confounded_pairs.is_empty() {
            JointIdentifiabilityVerdict::RefusedConfounded {
                max_collinearity_cos: max_cos,
                confounded_pairs,
                detail: format!(
                    "parameter/discrepancy collinearity |cos|={max_cos:.4} >= {:.4}; update refused to prevent error absorption",
                    cfg.confounded_collinearity_cos
                ),
            }
        } else if !coupled_pairs.is_empty() {
            JointIdentifiabilityVerdict::Constrained {
                max_collinearity_cos: max_cos,
                coupled_pairs,
                detail: format!(
                    "moderate parameter/discrepancy coupling |cos|={max_cos:.4}; posterior remains constrained"
                ),
            }
        } else {
            JointIdentifiabilityVerdict::Allowed {
                max_collinearity_cos: max_cos,
            }
        }
    };

    // 2. Exact augmented MAP solve: (H^T R^{-1} H + P_0^{-1}) dz = H^T R^{-1} (y - y_prior).
    let mut info = vec![vec![0.0_f64; dim]; dim];
    for i in 0..dim {
        let s = prior.prior_std[i];
        info[i][i] = 1.0 / (s * s);
    }
    let mut rhs = vec![0.0_f64; dim];
    for row in &cal_sorted {
        let h = concat_h(row);
        let inv_r = 1.0 / (row.obs_sigma * row.obs_sigma);
        let innov = row.observed - row.prior_pred;
        for i in 0..dim {
            rhs[i] += h[i] * inv_r * innov;
            for j in 0..dim {
                info[i][j] += h[i] * inv_r * h[j];
            }
        }
    }
    let p_post = invert_spd(&info).ok_or(JointInferenceError::SingularInformationMatrix)?;
    let mut dz = vec![0.0_f64; dim];
    for i in 0..dim {
        for j in 0..dim {
            dz[i] += p_post[i][j] * rhs[j];
        }
    }
    let posterior_mean: Vec<f64> = prior
        .prior_mean
        .iter()
        .zip(dz.iter())
        .map(|(&m0, &d)| m0 + d)
        .collect();
    let posterior_std: Vec<f64> = (0..dim).map(|i| p_post[i][i].max(0.0).sqrt()).collect();

    let mut out_of_bounds_params = Vec::new();
    for p in 0..n_param {
        let (lo, hi) = prior.param_bounds[p];
        if posterior_mean[p] < lo || posterior_mean[p] > hi {
            out_of_bounds_params.push(prior.param_names[p].clone());
        }
    }

    // Calibration RMSE before vs after.
    let mut cal_sq_before = 0.0_f64;
    let mut cal_sq_after = 0.0_f64;
    for row in &cal_sorted {
        let h = concat_h(row);
        let shift: f64 = h.iter().zip(dz.iter()).map(|(&hi, &di)| hi * di).sum();
        let e0 = row.observed - row.prior_pred;
        let e1 = row.observed - (row.prior_pred + shift);
        cal_sq_before += e0 * e0;
        cal_sq_after += e1 * e1;
    }
    let cal_rmse_before = (cal_sq_before / (cal_sorted.len() as f64)).sqrt();
    let cal_rmse_after = (cal_sq_after / (cal_sorted.len() as f64)).sqrt();

    // 3. Strictly disjoint held-out validation + empirical coverage gate.
    let mut val_sq_before = 0.0_f64;
    let mut val_sq_after = 0.0_f64;
    let mut cov_obs = Vec::with_capacity(val_sorted.len());
    for row in &val_sorted {
        let h = concat_h(row);
        let shift: f64 = h.iter().zip(dz.iter()).map(|(&hi, &di)| hi * di).sum();
        let post_pred = row.prior_pred + shift;
        let e0 = row.observed - row.prior_pred;
        let e1 = row.observed - post_pred;
        val_sq_before += e0 * e0;
        val_sq_after += e1 * e1;

        let mut h_p_h = 0.0_f64;
        for i in 0..dim {
            let mut tmp = 0.0_f64;
            for j in 0..dim {
                tmp += p_post[i][j] * h[j];
            }
            h_p_h += h[i] * tmp;
        }
        let pred_sigma = (h_p_h.max(0.0) + row.obs_sigma * row.obs_sigma).sqrt();
        let hw = cfg.predictive_z * pred_sigma;
        cov_obs.push(CoverageObservation {
            observation_id: row.observation_id.clone(),
            partition: CoveragePartition::Validation,
            stratum: row.stratum.clone(),
            qoi_name: row.qoi_name.clone(),
            unit: row.unit.clone(),
            interval_lo: post_pred - hw,
            interval_hi: post_pred + hw,
            observed_truth: row.observed,
            weight: 1.0,
        });
    }
    let held_out_rmse_before = (val_sq_before / (val_sorted.len() as f64)).sqrt();
    let held_out_rmse_after = (val_sq_after / (val_sorted.len() as f64)).sqrt();
    let error_absorption_detected =
        cal_rmse_after < cal_rmse_before && held_out_rmse_after > held_out_rmse_before;

    let coverage_report = verify_empirical_coverage(
        &cov_obs,
        CoverageConfig {
            nominal_coverage: cfg.nominal_coverage,
            min_stratum_samples: cfg.min_stratum_samples,
            ..CoverageConfig::default()
        },
    )
    .map_err(|e| JointInferenceError::InvalidPrior {
        detail: format!("held-out coverage failed: {e}"),
    })?;

    let mut refusal_reasons = Vec::new();
    if identifiability.is_refused() {
        refusal_reasons.push(format!(
            "identifiability gate refused update ({})",
            identifiability.as_str()
        ));
    }
    if !out_of_bounds_params.is_empty() {
        refusal_reasons.push(format!(
            "posterior violated physical parameter bounds on: {}",
            out_of_bounds_params.join(", ")
        ));
    }
    if error_absorption_detected {
        refusal_reasons.push(format!(
            "error-absorption detected: calibration RMSE improved ({cal_rmse_before:.4e} -> {cal_rmse_after:.4e}) while held-out RMSE worsened ({held_out_rmse_before:.4e} -> {held_out_rmse_after:.4e})"
        ));
    } else if held_out_rmse_after > held_out_rmse_before {
        refusal_reasons.push(format!(
            "held-out RMSE degraded ({held_out_rmse_before:.4e} -> {held_out_rmse_after:.4e})"
        ));
    }
    if coverage_report.demotion_triggered {
        refusal_reasons.push(format!(
            "held-out posterior predictive coverage miscalibrated on: {}",
            coverage_report.failed_strata.join(", ")
        ));
    }

    let update_admitted = refusal_reasons.is_empty();
    let authority_ceiling = if update_admitted {
        Some(ColorRank::Estimated)
    } else {
        None
    };

    let mut buf = format!(
        "{}|{}|{}|{:016x}|{:016x}|{:016x}|{:016x}|{}|{}\n",
        prior.prior_id,
        identifiability.as_str(),
        update_admitted,
        cal_rmse_before.to_bits(),
        cal_rmse_after.to_bits(),
        held_out_rmse_before.to_bits(),
        held_out_rmse_after.to_bits(),
        error_absorption_detected,
        coverage_report.to_canonical_json(),
    );
    for m in &posterior_mean {
        let _ = write!(buf, "|{:016x}", m.to_bits());
    }
    for id in &cal_ids {
        let _ = write!(buf, "|c:{id}");
    }
    for id in &val_ids {
        let _ = write!(buf, "|v:{id}");
    }
    let receipt_digest = hash_domain(JOINT_RECEIPT_DOMAIN, buf.as_bytes());

    Ok(JointUpdateReceipt {
        prior_id: prior.prior_id.clone(),
        identifiability,
        posterior_mean,
        posterior_std,
        out_of_bounds_params,
        cal_rmse_before,
        cal_rmse_after,
        held_out_rmse_before,
        held_out_rmse_after,
        error_absorption_detected,
        coverage_report,
        update_admitted,
        authority_ceiling,
        refusal_reasons,
        receipt_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_prior() -> JointPrior {
        JointPrior {
            prior_id: "cooling-prior-v1".into(),
            param_names: vec!["contact_conductance".into()],
            state_names: vec![],
            disc_names: vec!["bias_offset".into()],
            prior_mean: vec![10.0, 0.0],
            prior_std: vec![5.0, 2.0],
            param_bounds: vec![(1.0, 50.0)],
        }
    }

    #[test]
    fn identifiable_twin_recovers_parameter_and_discrepancy_and_admits_update() {
        // True shifts: d_theta = +2.0 (sensitivity x_i varies symmetrically around 0, orthogonal to 1!),
        //              d_delta = +0.5 (constant bias sensitivity = 1.0).
        let prior = sample_prior();
        let xs_cal = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, 2.5];
        let cal: Vec<JointObservation> = xs_cal
            .iter()
            .enumerate()
            .map(|(i, &x)| JointObservation {
                observation_id: format!("cal-{i}"),
                partition: JointPartition::Calibration,
                stratum: "nominal".into(),
                qoi_name: "t_chip".into(),
                unit: "K".into(),
                prior_pred: 320.0,
                observed: 320.0 + 2.0 * x + 0.5,
                obs_sigma: 0.1,
                h_param: vec![x],
                h_state: vec![],
                h_disc: vec![1.0],
            })
            .collect();
        let xs_val = [-2.2, -0.8, 0.8, 2.2, 1.5, -1.5];
        let val: Vec<JointObservation> = xs_val
            .iter()
            .enumerate()
            .map(|(i, &x)| JointObservation {
                observation_id: format!("val-{i}"),
                partition: JointPartition::HeldOut,
                stratum: "nominal".into(),
                qoi_name: "t_chip".into(),
                unit: "K".into(),
                prior_pred: 320.0,
                observed: 320.0 + 2.0 * x + 0.5,
                obs_sigma: 0.1,
                h_param: vec![x],
                h_state: vec![],
                h_disc: vec![1.0],
            })
            .collect();

        let rec = run_identifiability_gated_joint_update(
            &prior,
            &cal,
            &val,
            JointInferenceConfig::default(),
        )
        .expect("joint update runs");

        assert!(rec.update_admitted, "refusals={:?}", rec.refusal_reasons);
        assert_eq!(rec.authority_ceiling, Some(ColorRank::Estimated));
        assert!(matches!(
            rec.identifiability,
            JointIdentifiabilityVerdict::Allowed { .. }
        ));
        assert!((rec.posterior_mean[0] - 12.0).abs() < 0.05);
        assert!((rec.posterior_mean[1] - 0.5).abs() < 0.05);
        assert!(rec.held_out_rmse_after < 0.05);
        assert!(rec.held_out_rmse_after < rec.held_out_rmse_before);

        // Permutation invariance across both slices.
        let mut cal_r = cal.clone();
        cal_r.reverse();
        let mut val_r = val.clone();
        val_r.reverse();
        let rec_r = run_identifiability_gated_joint_update(
            &prior,
            &cal_r,
            &val_r,
            JointInferenceConfig::default(),
        )
        .unwrap();
        assert_eq!(rec.receipt_digest, rec_r.receipt_digest);
    }

    #[test]
    fn confounded_parameter_discrepancy_update_refuses_even_when_fit_improves() {
        // h_param == [1.0] and h_disc == [1.0] -> exact 100% collinearity (cos = 1.0)!
        let prior = sample_prior();
        let cal: Vec<JointObservation> = (0..6)
            .map(|i| JointObservation {
                observation_id: format!("c-{i}"),
                partition: JointPartition::Calibration,
                stratum: "s1".into(),
                qoi_name: "t_chip".into(),
                unit: "K".into(),
                prior_pred: 320.0,
                observed: 324.0,
                obs_sigma: 0.2,
                h_param: vec![1.0],
                h_state: vec![],
                h_disc: vec![1.0],
            })
            .collect();
        let val: Vec<JointObservation> = (0..4)
            .map(|i| JointObservation {
                observation_id: format!("v-{i}"),
                partition: JointPartition::HeldOut,
                stratum: "s1".into(),
                qoi_name: "t_chip".into(),
                unit: "K".into(),
                prior_pred: 320.0,
                observed: 324.0,
                obs_sigma: 0.2,
                h_param: vec![1.0],
                h_state: vec![],
                h_disc: vec![1.0],
            })
            .collect();

        let rec = run_identifiability_gated_joint_update(
            &prior,
            &cal,
            &val,
            JointInferenceConfig::default(),
        )
        .expect("returns refused receipt");

        assert!(rec.identifiability.is_refused());
        assert!(!rec.update_admitted);
        assert_eq!(rec.authority_ceiling, None);
    }

    #[test]
    fn error_absorption_and_held_out_leakage_refuse_fail_closed() {
        let prior = sample_prior();
        // Calibration suggests slope +2.0, but held-out actually has slope -2.0 (regime shift / error absorption!).
        let xs = [-2.0, -1.0, 1.0, 2.0];
        let cal: Vec<JointObservation> = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| JointObservation {
                observation_id: format!("cal-{i}"),
                partition: JointPartition::Calibration,
                stratum: "s1".into(),
                qoi_name: "t_chip".into(),
                unit: "K".into(),
                prior_pred: 320.0,
                observed: 320.0 + 2.0 * x,
                obs_sigma: 0.2,
                h_param: vec![x],
                h_state: vec![],
                h_disc: vec![1.0],
            })
            .collect();
        let val_shifted: Vec<JointObservation> = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| JointObservation {
                observation_id: format!("val-{i}"),
                partition: JointPartition::HeldOut,
                stratum: "s1".into(),
                qoi_name: "t_chip".into(),
                unit: "K".into(),
                prior_pred: 320.0,
                observed: 320.0 - 2.0 * x,
                obs_sigma: 0.2,
                h_param: vec![x],
                h_state: vec![],
                h_disc: vec![1.0],
            })
            .collect();

        let rec = run_identifiability_gated_joint_update(
            &prior,
            &cal,
            &val_shifted,
            JointInferenceConfig::default(),
        )
        .expect("returns refused receipt");
        assert!(rec.error_absorption_detected);
        assert!(!rec.update_admitted);
        assert_eq!(rec.authority_ceiling, None);

        // Held-out leakage mutant refuses with typed error.
        let mut leak = val_shifted.clone();
        leak[0].observation_id = "cal-0".into();
        assert!(matches!(
            run_identifiability_gated_joint_update(&prior, &cal, &leak, JointInferenceConfig::default()),
            Err(JointInferenceError::HeldOutLeakage { .. })
        ));
    }
}
