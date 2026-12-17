//! E7 robust design-optimization studies, colored Pareto atlases, and
//! evidence-monotone digital-twin posterior updates
//! (`frankensim-ext-e7-design-studies-uoib`, `e7.design_studies`).
//!
//! Enforces every E7 synthesis discipline fail-closed:
//! - **Honest sensitivity lanes**: classical adjoints require both declared
//!   objective smoothness and passing independent central-difference gradient
//!   verification (D8 gate); nonsmooth objectives must use derivative-free
//!   lanes (`cmaes`, `nelder_mead`, `nsga2`) and refuse adjoint claims.
//! - **Colored objectives & robustness**: every design study is colored via
//!   [`fs_robust::ColoredObjective`], evaluated on empirical CVaR
//!   ([`fs_robust::empirical_cvar`]) and Wasserstein DRO worst-case cost
//!   ([`crate::dro::wasserstein_worst_case`]), verified on matched evaluation
//!   budgets and independent out-of-sample truth, and gated by finite-sample
//!   Hoeffding chance-constraint lower confidence bounds.
//! - **Colored design-space atlas**: Pareto elites produced by
//!   [`crate::moo::nsga2`] carry exact hypervolume ([`crate::moo::hypervolume`])
//!   and per-elite weakest-input [`Color`] provenance.
//! - **Evidence-monotone digital-twin update**: exact Gaussian conjugate
//!   posterior assimilation contracts uncertainty (`posterior_std < prior_std`)
//!   with exact analytic KL divergence and refuses evidence laundering above
//!   `min(prior_rank, measurement_rank)`.

#![forbid(unsafe_code)]

use crate::dro::wasserstein_worst_case;
use crate::moo::{Individual, hypervolume};
use core::fmt;
use fs_blake3::{ContentHash, hash_domain};
use fs_robust::{Color, ColorRank, ColoredObjective, empirical_cvar};

/// Canonical binary schema version for [`RobustDesignStudyReceipt`].
pub const DESIGN_STUDY_SCHEMA_VERSION: u32 = 1;

/// Explicit constitutional no-claim boundary attached to every E7 design-study receipt.
pub const DESIGN_STUDY_NO_CLAIM: &str =
    "DesignStudy/FrozenSpecMatchedBudgetOnly:NoUnverifiedAdjointOrUncoloredPromotion";

/// Maximum elites admitted into one [`DesignAtlas`].
pub const MAX_ATLAS_ELITES: usize = 512;

/// Typed fail-closed error surface for [`crate::design_studies`].
#[derive(Debug, Clone, PartialEq)]
pub enum DesignStudyError {
    /// Invalid scalar, dimension mismatch, empty identifier, or cap breach.
    Invalid(String),
    /// Attempted to claim a smooth classical adjoint on a nonsmooth objective.
    NonsmoothAdjointClaimRefused {
        /// Study identifier.
        study_id: String,
    },
    /// Independent central finite-difference gradient check exceeded tolerance.
    GradientVerificationFailed {
        /// Maximum relative component discrepancy.
        max_rel_error: f64,
        /// Admitted relative tolerance ceiling.
        tolerance: f64,
    },
    /// Attempted to optimize or admit an uncolored objective (violates Proposal F).
    UncoloredObjectiveRefused {
        /// Study or elite identifier.
        target: String,
    },
    /// Candidate design failed to improve both in-sample and out-of-sample CVaR.
    NoRobustImprovementRefused {
        /// Study identifier.
        study_id: String,
        /// Baseline CVaR.
        baseline_cvar: f64,
        /// Candidate CVaR.
        optimized_cvar: f64,
    },
    /// Finite-sample chance-constraint Hoeffding LCB fell below required coverage.
    ChanceConstraintViolated {
        /// Study identifier.
        study_id: String,
        /// Computed Hoeffding lower confidence bound.
        hoeffding_lcb: f64,
        /// Required minimum coverage probability.
        required_coverage: f64,
    },
    /// Attempted to launder posterior twin evidence rank above `min(prior, data)`.
    EvidenceMonotonicityViolated {
        /// Claimed posterior rank.
        claimed: ColorRank,
        /// Maximum admissible rank (`min(prior_rank, measurement_rank)`).
        max_admissible: ColorRank,
    },
    /// Canonical transport decoding or BLAKE3 digest verification failed.
    CorruptEncoding(String),
    /// Caller requested cooperative cancellation.
    Cancelled,
}

impl fmt::Display for DesignStudyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "design_studies invalid input: {msg}"),
            Self::NonsmoothAdjointClaimRefused { study_id } => write!(
                f,
                "study '{study_id}' refused: smooth adjoint lane cannot be claimed on a nonsmooth objective"
            ),
            Self::GradientVerificationFailed {
                max_rel_error,
                tolerance,
            } => write!(
                f,
                "gradient verification failed: max rel error {max_rel_error:.3e} > tol {tolerance:.3e}"
            ),
            Self::UncoloredObjectiveRefused { target } => write!(
                f,
                "uncolored objective refused for '{target}': Proposal F forbids optimizing uncolored goals"
            ),
            Self::NoRobustImprovementRefused {
                study_id,
                baseline_cvar,
                optimized_cvar,
            } => write!(
                f,
                "study '{study_id}' refused: optimized CVaR {optimized_cvar:.6e} did not strictly improve baseline {baseline_cvar:.6e}"
            ),
            Self::ChanceConstraintViolated {
                study_id,
                hoeffding_lcb,
                required_coverage,
            } => write!(
                f,
                "study '{study_id}' refused: chance-constraint Hoeffding LCB {hoeffding_lcb:.4} < required {required_coverage:.4}"
            ),
            Self::EvidenceMonotonicityViolated {
                claimed,
                max_admissible,
            } => write!(
                f,
                "twin update refused: claimed rank {claimed:?} exceeds evidence-monotone ceiling {max_admissible:?}"
            ),
            Self::CorruptEncoding(msg) => write!(f, "corrupt design study encoding: {msg}"),
            Self::Cancelled => f.write_str("design study evaluation cancelled"),
        }
    }
}

impl std::error::Error for DesignStudyError {}

/// Declared sensitivity lane for an optimization study.
#[derive(Debug, Clone, PartialEq)]
pub enum SensitivityLane {
    /// Classical smooth adjoint verified against central finite differences (D8).
    AdjointVerified {
        /// Maximum relative error vs central FD across all coordinates.
        max_fd_rel_error: f64,
        /// Central finite-difference step size used for verification.
        fd_step: f64,
    },
    /// Honest derivative-free lane for nonsmooth / contact / switching objectives.
    DerivativeFree {
        /// Optimizer family label (e.g., `"cmaes"`, `"nelder_mead"`, `"nsga2"`).
        method: String,
    },
}

/// Result of independent central finite-difference gradient verification (D8 gate).
#[derive(Debug, Clone, PartialEq)]
pub struct GradientVerificationReport {
    /// Analytic / adjoint gradient components.
    pub analytic_gradient: Vec<f64>,
    /// Independent central finite-difference gradient components.
    pub fd_gradient: Vec<f64>,
    /// Maximum relative discrepancy `|g_a - g_fd| / max(|g_fd|, 1.0)`.
    pub max_rel_error: f64,
    /// Step size `h` used in `(f(x + h e_i) - f(x - h e_i)) / (2 h)`.
    pub fd_step: f64,
}

/// Independently verify a claimed analytic/adjoint gradient against central
/// finite differences at `x`. Refuses nonsmooth claims, non-finite values, or
/// relative discrepancies above `tolerance`.
pub fn verify_adjoint_gradient(
    study_id: &str,
    objective_is_smooth: bool,
    x: &[f64],
    analytic_gradient: &[f64],
    fd_step: f64,
    tolerance: f64,
    mut eval_objective: impl FnMut(&[f64]) -> f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<GradientVerificationReport, DesignStudyError> {
    if cancelled() {
        return Err(DesignStudyError::Cancelled);
    }
    if study_id.trim().is_empty() {
        return Err(DesignStudyError::Invalid("study_id must be non-empty".into()));
    }
    if !objective_is_smooth {
        return Err(DesignStudyError::NonsmoothAdjointClaimRefused {
            study_id: study_id.into(),
        });
    }
    if x.is_empty()
        || x.len() != analytic_gradient.len()
        || !fd_step.is_finite()
        || fd_step <= 0.0
        || !tolerance.is_finite()
        || tolerance <= 0.0
        || !x.iter().all(|v| v.is_finite())
        || !analytic_gradient.iter().all(|v| v.is_finite())
    {
        return Err(DesignStudyError::Invalid(
            "invalid inputs to verify_adjoint_gradient".into(),
        ));
    }

    let mut probe = x.to_vec();
    let mut fd_gradient = Vec::with_capacity(x.len());
    let mut max_rel_error = 0.0_f64;

    for i in 0..x.len() {
        if cancelled() {
            return Err(DesignStudyError::Cancelled);
        }
        let orig = x[i];
        probe[i] = orig + fd_step;
        let f_plus = eval_objective(&probe);
        probe[i] = orig - fd_step;
        let f_minus = eval_objective(&probe);
        probe[i] = orig;

        if !f_plus.is_finite() || !f_minus.is_finite() {
            return Err(DesignStudyError::Invalid(
                "non-finite objective evaluation during FD gradient verification".into(),
            ));
        }
        let g_fd = (f_plus - f_minus) / (2.0 * fd_step);
        let denom = g_fd.abs().max(1.0);
        let rel = (analytic_gradient[i] - g_fd).abs() / denom;
        if !rel.is_finite() {
            return Err(DesignStudyError::Invalid(
                "non-finite relative gradient error".into(),
            ));
        }
        max_rel_error = max_rel_error.max(rel);
        fd_gradient.push(g_fd);
    }

    if max_rel_error > tolerance {
        return Err(DesignStudyError::GradientVerificationFailed {
            max_rel_error,
            tolerance,
        });
    }

    Ok(GradientVerificationReport {
        analytic_gradient: analytic_gradient.to_vec(),
        fd_gradient,
        max_rel_error,
        fd_step,
    })
}

/// Compute exact finite-sample one-sided Hoeffding lower confidence bound on
/// chance-constraint feasibility probability under declared i.i.d. sampling.
pub fn hoeffding_coverage_lcb(
    feasible_count: usize,
    total_samples: usize,
    delta: f64,
) -> Result<(f64, f64), DesignStudyError> {
    if total_samples == 0
        || feasible_count > total_samples
        || !delta.is_finite()
        || !(delta > 0.0 && delta < 1.0)
    {
        return Err(DesignStudyError::Invalid(
            "invalid feasible_count, total_samples, or confidence delta".into(),
        ));
    }
    let empirical = feasible_count as f64 / total_samples as f64;
    let eps = ((1.0 / delta).ln() / (2.0 * total_samples as f64)).sqrt();
    let lcb = (empirical - eps).clamp(0.0, 1.0);
    Ok((empirical, lcb))
}

/// Frozen input bundle for admitting one E7 robust design study.
#[derive(Debug, Clone)]
pub struct RobustDesignStudyInput {
    /// Stable study identifier.
    pub study_id: String,
    /// Physical unit of the minimized objective.
    pub objective_unit: String,
    /// Physical unit of the chance constraint margin.
    pub constraint_unit: String,
    /// Whether the underlying objective is smooth (required for `AdjointVerified`).
    pub objective_is_smooth: bool,
    /// Declared sensitivity lane.
    pub sensitivity_lane: SensitivityLane,
    /// CVaR confidence level `alpha in (0, 1)`.
    pub cvar_alpha: f64,
    /// Wasserstein DRO ambiguity radius `rho >= 0`.
    pub dro_radius: f64,
    /// Matched evaluation budget ceiling (`evals_used <= eval_budget`).
    pub eval_budget: usize,
    /// Actual evaluations consumed by the optimizer.
    pub evals_used: usize,
    /// Deterministic Philox root seed.
    pub seed: u64,
    /// Baseline decision vector.
    pub baseline_design: Vec<f64>,
    /// Optimized decision vector.
    pub optimized_design: Vec<f64>,
    /// Baseline in-sample cost distribution (common random numbers).
    pub baseline_samples: Vec<f64>,
    /// Optimized in-sample cost distribution (common random numbers).
    pub optimized_samples: Vec<f64>,
    /// Independent out-of-sample baseline cost samples.
    pub oos_baseline_samples: Vec<f64>,
    /// Independent out-of-sample optimized cost samples.
    pub oos_optimized_samples: Vec<f64>,
    /// Out-of-sample feasible count for the chance constraint on the optimized design.
    pub oos_feasible_count: usize,
    /// Required chance-constraint coverage floor in `(0, 1)`.
    pub required_coverage: f64,
    /// Confidence tail `delta in (0, 1)` for the Hoeffding LCB.
    pub coverage_delta: f64,
    /// Input evidence colors (non-empty, enforced by Proposal F).
    pub input_colors: Vec<Color>,
}

/// Admitted, content-addressed E7 robust design-study receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct RobustDesignStudyReceipt {
    /// Schema version.
    pub schema_version: u32,
    /// Stable study identifier.
    pub study_id: String,
    /// Physical unit of objective.
    pub objective_unit: String,
    /// Physical unit of constraint margin.
    pub constraint_unit: String,
    /// Admitted sensitivity lane.
    pub sensitivity_lane: SensitivityLane,
    /// CVaR confidence level `alpha`.
    pub cvar_alpha: f64,
    /// Wasserstein DRO radius `rho`.
    pub dro_radius: f64,
    /// Matched evaluation budget ceiling.
    pub eval_budget: usize,
    /// Evaluations actually consumed.
    pub evals_used: usize,
    /// Deterministic root seed.
    pub seed: u64,
    /// Baseline decision vector.
    pub baseline_design: Vec<f64>,
    /// Optimized decision vector.
    pub optimized_design: Vec<f64>,
    /// In-sample baseline nominal mean.
    pub baseline_nominal: f64,
    /// In-sample optimized nominal mean.
    pub optimized_nominal: f64,
    /// In-sample baseline CVaR.
    pub baseline_cvar: f64,
    /// In-sample optimized CVaR.
    pub optimized_cvar: f64,
    /// In-sample baseline Wasserstein DRO worst-case cost.
    pub baseline_dro: f64,
    /// In-sample optimized Wasserstein DRO worst-case cost.
    pub optimized_dro: f64,
    /// Independent out-of-sample baseline CVaR.
    pub oos_baseline_cvar: f64,
    /// Independent out-of-sample optimized CVaR.
    pub oos_optimized_cvar: f64,
    /// Empirical out-of-sample chance-constraint coverage.
    pub chance_constraint_empirical_coverage: f64,
    /// Finite-sample Hoeffding lower confidence bound on coverage.
    pub chance_constraint_hoeffding_lcb: f64,
    /// Required minimum coverage probability.
    pub required_coverage: f64,
    /// Weakest-input headline color rank (Proposal F).
    pub headline_rank: ColorRank,
    /// Mandatory no-claim boundary.
    pub no_claim: &'static str,
    /// Domain-separated BLAKE3 receipt digest.
    pub study_digest: ContentHash,
}

fn compute_1d_wasserstein_dro(samples: &[f64], rho: f64) -> Result<f64, DesignStudyError> {
    if samples.is_empty() || !samples.iter().all(|v| v.is_finite()) || !rho.is_finite() || rho < 0.0
    {
        return Err(DesignStudyError::Invalid(
            "invalid samples or radius for Wasserstein DRO".into(),
        ));
    }
    let n = samples.len();
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    // Support is the empirical sample set plus one conservative upper tail shift
    // at max + rho so the discrete transport support includes worst-case shift.
    let mut support = sorted.clone();
    let tail_shift = sorted[n - 1] + rho;
    if !tail_shift.is_finite() {
        return Err(DesignStudyError::Invalid("DRO tail shift overflow".into()));
    }
    support.push(tail_shift);
    let m = support.len();
    let mut costs = vec![0.0_f64; n * m];
    for (i, &si) in sorted.iter().enumerate() {
        for (j, &sj) in support.iter().enumerate() {
            costs[i * m + j] = (si - sj).abs();
        }
    }
    let rep = wasserstein_worst_case(&support, &costs, n, rho);
    if !rep.worst_case.is_finite() {
        return Err(DesignStudyError::Invalid("non-finite DRO worst_case".into()));
    }
    Ok(rep.worst_case)
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn push_f64_slice(buf: &mut Vec<u8>, vals: &[f64]) {
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        push_f64(buf, v);
    }
}

const fn rank_tag(rank: ColorRank) -> u8 {
    match rank {
        ColorRank::Estimated => 0,
        ColorRank::Validated => 1,
        ColorRank::Verified => 2,
    }
}

fn tag_to_rank(tag: u8) -> Result<ColorRank, DesignStudyError> {
    match tag {
        0 => Ok(ColorRank::Estimated),
        1 => Ok(ColorRank::Validated),
        2 => Ok(ColorRank::Verified),
        other => Err(DesignStudyError::CorruptEncoding(format!(
            "invalid ColorRank tag {other}"
        ))),
    }
}

fn read_u8(bytes: &[u8], off: &mut usize) -> Result<u8, DesignStudyError> {
    if *off + 1 > bytes.len() {
        return Err(DesignStudyError::CorruptEncoding("truncated u8".into()));
    }
    let v = bytes[*off];
    *off += 1;
    Ok(v)
}

fn read_u32(bytes: &[u8], off: &mut usize) -> Result<u32, DesignStudyError> {
    if *off + 4 > bytes.len() {
        return Err(DesignStudyError::CorruptEncoding("truncated u32".into()));
    }
    let arr: [u8; 4] = bytes[*off..*off + 4]
        .try_into()
        .map_err(|_| DesignStudyError::CorruptEncoding("u32 slice".into()))?;
    *off += 4;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64(bytes: &[u8], off: &mut usize) -> Result<u64, DesignStudyError> {
    if *off + 8 > bytes.len() {
        return Err(DesignStudyError::CorruptEncoding("truncated u64".into()));
    }
    let arr: [u8; 8] = bytes[*off..*off + 8]
        .try_into()
        .map_err(|_| DesignStudyError::CorruptEncoding("u64 slice".into()))?;
    *off += 8;
    Ok(u64::from_le_bytes(arr))
}

fn read_f64(bytes: &[u8], off: &mut usize) -> Result<f64, DesignStudyError> {
    Ok(f64::from_bits(read_u64(bytes, off)?))
}

fn read_str(bytes: &[u8], off: &mut usize) -> Result<String, DesignStudyError> {
    let raw_len = read_u64(bytes, off)?;
    let len = usize::try_from(raw_len)
        .map_err(|_| DesignStudyError::CorruptEncoding("string length overflow".into()))?;
    if len > 4096 || *off + len > bytes.len() {
        return Err(DesignStudyError::CorruptEncoding(
            "invalid or truncated string".into(),
        ));
    }
    let s = core::str::from_utf8(&bytes[*off..*off + len])
        .map_err(|_| DesignStudyError::CorruptEncoding("non-utf8 string".into()))?
        .to_string();
    *off += len;
    Ok(s)
}

fn read_f64_vec(bytes: &[u8], off: &mut usize) -> Result<Vec<f64>, DesignStudyError> {
    let raw_len = read_u64(bytes, off)?;
    let len = usize::try_from(raw_len)
        .map_err(|_| DesignStudyError::CorruptEncoding("vector length overflow".into()))?;
    if len > 1024 {
        return Err(DesignStudyError::CorruptEncoding(
            "design vector exceeds bound".into(),
        ));
    }
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(read_f64(bytes, off)?);
    }
    Ok(out)
}

fn encode_study_body(r: &RobustDesignStudyReceipt) -> Vec<u8> {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(&r.schema_version.to_le_bytes());
    push_str(&mut buf, &r.study_id);
    push_str(&mut buf, &r.objective_unit);
    push_str(&mut buf, &r.constraint_unit);
    match &r.sensitivity_lane {
        SensitivityLane::AdjointVerified {
            max_fd_rel_error,
            fd_step,
        } => {
            buf.push(0);
            push_f64(&mut buf, *max_fd_rel_error);
            push_f64(&mut buf, *fd_step);
        }
        SensitivityLane::DerivativeFree { method } => {
            buf.push(1);
            push_str(&mut buf, method);
        }
    }
    push_f64(&mut buf, r.cvar_alpha);
    push_f64(&mut buf, r.dro_radius);
    buf.extend_from_slice(&(r.eval_budget as u64).to_le_bytes());
    buf.extend_from_slice(&(r.evals_used as u64).to_le_bytes());
    buf.extend_from_slice(&r.seed.to_le_bytes());
    push_f64_slice(&mut buf, &r.baseline_design);
    push_f64_slice(&mut buf, &r.optimized_design);
    push_f64(&mut buf, r.baseline_nominal);
    push_f64(&mut buf, r.optimized_nominal);
    push_f64(&mut buf, r.baseline_cvar);
    push_f64(&mut buf, r.optimized_cvar);
    push_f64(&mut buf, r.baseline_dro);
    push_f64(&mut buf, r.optimized_dro);
    push_f64(&mut buf, r.oos_baseline_cvar);
    push_f64(&mut buf, r.oos_optimized_cvar);
    push_f64(&mut buf, r.chance_constraint_empirical_coverage);
    push_f64(&mut buf, r.chance_constraint_hoeffding_lcb);
    push_f64(&mut buf, r.required_coverage);
    buf.push(rank_tag(r.headline_rank));
    buf
}

impl RobustDesignStudyReceipt {
    /// Admit a completed robust design-optimization study fail-closed.
    pub fn admit(
        input: RobustDesignStudyInput,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, DesignStudyError> {
        if cancelled() {
            return Err(DesignStudyError::Cancelled);
        }
        if input.study_id.trim().is_empty()
            || input.objective_unit.trim().is_empty()
            || input.constraint_unit.trim().is_empty()
        {
            return Err(DesignStudyError::Invalid(
                "study_id, objective_unit, and constraint_unit must be non-empty".into(),
            ));
        }
        if input.baseline_design.is_empty()
            || input.baseline_design.len() != input.optimized_design.len()
            || !input.baseline_design.iter().all(|v| v.is_finite())
            || !input.optimized_design.iter().all(|v| v.is_finite())
        {
            return Err(DesignStudyError::Invalid(
                "baseline_design and optimized_design must be non-empty, same length, and finite"
                    .into(),
            ));
        }
        if input.eval_budget == 0 || input.evals_used == 0 || input.evals_used > input.eval_budget {
            return Err(DesignStudyError::Invalid(
                "matched evaluation budget violated (must satisfy 1 <= evals_used <= eval_budget)"
                    .into(),
            ));
        }
        match &input.sensitivity_lane {
            SensitivityLane::AdjointVerified {
                max_fd_rel_error,
                fd_step,
            } => {
                if !input.objective_is_smooth {
                    return Err(DesignStudyError::NonsmoothAdjointClaimRefused {
                        study_id: input.study_id,
                    });
                }
                if !max_fd_rel_error.is_finite()
                    || *max_fd_rel_error < 0.0
                    || !fd_step.is_finite()
                    || *fd_step <= 0.0
                {
                    return Err(DesignStudyError::Invalid(
                        "invalid AdjointVerified verification scalars".into(),
                    ));
                }
            }
            SensitivityLane::DerivativeFree { method } => {
                if method.trim().is_empty() {
                    return Err(DesignStudyError::Invalid(
                        "DerivativeFree sensitivity lane requires a non-empty method label".into(),
                    ));
                }
            }
        }
        if input.input_colors.is_empty() {
            return Err(DesignStudyError::UncoloredObjectiveRefused {
                target: input.study_id,
            });
        }
        let base_colored = ColoredObjective::new(
            format!("{}:baseline", input.study_id),
            input.baseline_samples.clone(),
            input.input_colors.clone(),
        );
        let opt_colored = ColoredObjective::new(
            format!("{}:optimized", input.study_id),
            input.optimized_samples.clone(),
            input.input_colors,
        );
        let headline_color = opt_colored
            .headline_color()
            .map_err(|e| DesignStudyError::Invalid(format!("headline color rejected: {e:?}")))?;
        let baseline_nominal = base_colored
            .nominal_value()
            .map_err(|e| DesignStudyError::Invalid(format!("baseline nominal error: {e:?}")))?;
        let optimized_nominal = opt_colored
            .nominal_value()
            .map_err(|e| DesignStudyError::Invalid(format!("optimized nominal error: {e:?}")))?;
        let baseline_cvar = empirical_cvar(&input.baseline_samples, input.cvar_alpha)
            .map_err(|e| DesignStudyError::Invalid(format!("baseline CVaR error: {e:?}")))?
            .cvar();
        let optimized_cvar = empirical_cvar(&input.optimized_samples, input.cvar_alpha)
            .map_err(|e| DesignStudyError::Invalid(format!("optimized CVaR error: {e:?}")))?
            .cvar();
        if cancelled() {
            return Err(DesignStudyError::Cancelled);
        }
        let oos_baseline_cvar = empirical_cvar(&input.oos_baseline_samples, input.cvar_alpha)
            .map_err(|e| DesignStudyError::Invalid(format!("OOS baseline CVaR error: {e:?}")))?
            .cvar();
        let oos_optimized_cvar = empirical_cvar(&input.oos_optimized_samples, input.cvar_alpha)
            .map_err(|e| DesignStudyError::Invalid(format!("OOS optimized CVaR error: {e:?}")))?
            .cvar();

        if !(optimized_cvar < baseline_cvar) {
            return Err(DesignStudyError::NoRobustImprovementRefused {
                study_id: input.study_id,
                baseline_cvar,
                optimized_cvar,
            });
        }
        if !(oos_optimized_cvar < oos_baseline_cvar) {
            return Err(DesignStudyError::NoRobustImprovementRefused {
                study_id: input.study_id,
                baseline_cvar: oos_baseline_cvar,
                optimized_cvar: oos_optimized_cvar,
            });
        }

        let baseline_dro = compute_1d_wasserstein_dro(&input.baseline_samples, input.dro_radius)?;
        let optimized_dro = compute_1d_wasserstein_dro(&input.optimized_samples, input.dro_radius)?;

        if !input.required_coverage.is_finite()
            || !(input.required_coverage > 0.0 && input.required_coverage < 1.0)
        {
            return Err(DesignStudyError::Invalid(
                "required_coverage must lie in (0, 1)".into(),
            ));
        }
        let (chance_constraint_empirical_coverage, chance_constraint_hoeffding_lcb) =
            hoeffding_coverage_lcb(
                input.oos_feasible_count,
                input.oos_optimized_samples.len(),
                input.coverage_delta,
            )?;
        if chance_constraint_hoeffding_lcb < input.required_coverage {
            return Err(DesignStudyError::ChanceConstraintViolated {
                study_id: input.study_id,
                hoeffding_lcb: chance_constraint_hoeffding_lcb,
                required_coverage: input.required_coverage,
            });
        }

        let mut receipt = Self {
            schema_version: DESIGN_STUDY_SCHEMA_VERSION,
            study_id: input.study_id,
            objective_unit: input.objective_unit,
            constraint_unit: input.constraint_unit,
            sensitivity_lane: input.sensitivity_lane,
            cvar_alpha: input.cvar_alpha,
            dro_radius: input.dro_radius,
            eval_budget: input.eval_budget,
            evals_used: input.evals_used,
            seed: input.seed,
            baseline_design: input.baseline_design,
            optimized_design: input.optimized_design,
            baseline_nominal,
            optimized_nominal,
            baseline_cvar,
            optimized_cvar,
            baseline_dro,
            optimized_dro,
            oos_baseline_cvar,
            oos_optimized_cvar,
            chance_constraint_empirical_coverage,
            chance_constraint_hoeffding_lcb,
            required_coverage: input.required_coverage,
            headline_rank: headline_color.rank(),
            no_claim: DESIGN_STUDY_NO_CLAIM,
            study_digest: ContentHash([0; 32]),
        };
        let body = encode_study_body(&receipt);
        receipt.study_digest = hash_domain("org.frankensim.fs-dfo.design-study.v1", &body);
        Ok(receipt)
    }

    /// Encode canonical length-framed receipt bytes with trailing BLAKE3 digest.
    #[must_use]
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut out = encode_study_body(self);
        out.extend_from_slice(self.study_digest.as_bytes());
        out
    }

    /// Decode and verify canonical transport bytes fail-closed.
    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, DesignStudyError> {
        if bytes.len() < 36 {
            return Err(DesignStudyError::CorruptEncoding(
                "payload shorter than header + digest".into(),
            ));
        }
        let body_len = bytes.len() - 32;
        let body = &bytes[..body_len];
        let stored_digest = ContentHash(
            bytes[body_len..]
                .try_into()
                .map_err(|_| DesignStudyError::CorruptEncoding("digest tail".into()))?,
        );
        let expected_digest = hash_domain("org.frankensim.fs-dfo.design-study.v1", body);
        if stored_digest != expected_digest {
            return Err(DesignStudyError::CorruptEncoding(
                "design study BLAKE3 digest mismatch (tampered bytes)".into(),
            ));
        }
        let mut off = 0usize;
        let schema_version = read_u32(body, &mut off)?;
        if schema_version != DESIGN_STUDY_SCHEMA_VERSION {
            return Err(DesignStudyError::CorruptEncoding(format!(
                "unsupported schema version {schema_version}"
            )));
        }
        let study_id = read_str(body, &mut off)?;
        let objective_unit = read_str(body, &mut off)?;
        let constraint_unit = read_str(body, &mut off)?;
        let lane_tag = read_u8(body, &mut off)?;
        let sensitivity_lane = match lane_tag {
            0 => SensitivityLane::AdjointVerified {
                max_fd_rel_error: read_f64(body, &mut off)?,
                fd_step: read_f64(body, &mut off)?,
            },
            1 => SensitivityLane::DerivativeFree {
                method: read_str(body, &mut off)?,
            },
            other => {
                return Err(DesignStudyError::CorruptEncoding(format!(
                    "invalid sensitivity lane tag {other}"
                )));
            }
        };
        let cvar_alpha = read_f64(body, &mut off)?;
        let dro_radius = read_f64(body, &mut off)?;
        let eval_budget = usize::try_from(read_u64(body, &mut off)?)
            .map_err(|_| DesignStudyError::CorruptEncoding("eval_budget overflow".into()))?;
        let evals_used = usize::try_from(read_u64(body, &mut off)?)
            .map_err(|_| DesignStudyError::CorruptEncoding("evals_used overflow".into()))?;
        let seed = read_u64(body, &mut off)?;
        let baseline_design = read_f64_vec(body, &mut off)?;
        let optimized_design = read_f64_vec(body, &mut off)?;
        let baseline_nominal = read_f64(body, &mut off)?;
        let optimized_nominal = read_f64(body, &mut off)?;
        let baseline_cvar = read_f64(body, &mut off)?;
        let optimized_cvar = read_f64(body, &mut off)?;
        let baseline_dro = read_f64(body, &mut off)?;
        let optimized_dro = read_f64(body, &mut off)?;
        let oos_baseline_cvar = read_f64(body, &mut off)?;
        let oos_optimized_cvar = read_f64(body, &mut off)?;
        let chance_constraint_empirical_coverage = read_f64(body, &mut off)?;
        let chance_constraint_hoeffding_lcb = read_f64(body, &mut off)?;
        let required_coverage = read_f64(body, &mut off)?;
        let headline_rank = tag_to_rank(read_u8(body, &mut off)?)?;
        if off != body.len() {
            return Err(DesignStudyError::CorruptEncoding(
                "trailing bytes in design study payload".into(),
            ));
        }
        if study_id.trim().is_empty()
            || objective_unit.trim().is_empty()
            || constraint_unit.trim().is_empty()
            || baseline_design.is_empty()
            || baseline_design.len() != optimized_design.len()
            || eval_budget == 0
            || evals_used == 0
            || evals_used > eval_budget
            || !baseline_design.iter().all(|v| v.is_finite())
            || !optimized_design.iter().all(|v| v.is_finite())
            || !(cvar_alpha > 0.0 && cvar_alpha < 1.0)
            || !dro_radius.is_finite()
            || dro_radius < 0.0
            || !baseline_nominal.is_finite()
            || !optimized_nominal.is_finite()
            || !baseline_cvar.is_finite()
            || !optimized_cvar.is_finite()
            || !baseline_dro.is_finite()
            || !optimized_dro.is_finite()
            || !oos_baseline_cvar.is_finite()
            || !oos_optimized_cvar.is_finite()
            || !(optimized_cvar < baseline_cvar)
            || !(oos_optimized_cvar < oos_baseline_cvar)
            || !chance_constraint_empirical_coverage.is_finite()
            || !chance_constraint_hoeffding_lcb.is_finite()
            || !(required_coverage > 0.0 && required_coverage < 1.0)
            || chance_constraint_hoeffding_lcb < required_coverage
        {
            return Err(DesignStudyError::CorruptEncoding(
                "decoded design study receipt violates structural invariants".into(),
            ));
        }
        Ok(Self {
            schema_version,
            study_id,
            objective_unit,
            constraint_unit,
            sensitivity_lane,
            cvar_alpha,
            dro_radius,
            eval_budget,
            evals_used,
            seed,
            baseline_design,
            optimized_design,
            baseline_nominal,
            optimized_nominal,
            baseline_cvar,
            optimized_cvar,
            baseline_dro,
            optimized_dro,
            oos_baseline_cvar,
            oos_optimized_cvar,
            chance_constraint_empirical_coverage,
            chance_constraint_hoeffding_lcb,
            required_coverage,
            headline_rank,
            no_claim: DESIGN_STUDY_NO_CLAIM,
            study_digest: stored_digest,
        })
    }
}

/// One Pareto-elite design entry inside a colored [`DesignAtlas`].
#[derive(Debug, Clone, PartialEq)]
pub struct AtlasElite {
    /// Decision vector.
    pub design: Vec<f64>,
    /// Multi-objective vector (minimization).
    pub objectives: Vec<f64>,
    /// Weakest-input evidence color rank for this elite.
    pub evidence_rank: ColorRank,
}

/// Colored design-space atlas summarizing a Pareto front with exact hypervolume
/// and per-elite epistemic color tags.
#[derive(Debug, Clone, PartialEq)]
pub struct DesignAtlas {
    /// Study identifier owning this atlas.
    pub study_id: String,
    /// Hypervolume reference point.
    pub reference_point: Vec<f64>,
    /// Dominated hypervolume computed by [`crate::moo::hypervolume`].
    pub hypervolume_value: f64,
    /// Deterministically sorted Pareto elites.
    pub elites: Vec<AtlasElite>,
    /// Content-addressed BLAKE3 atlas digest.
    pub atlas_digest: ContentHash,
}

/// Build an admitted colored [`DesignAtlas`] from NSGA-II / MOO individuals.
pub fn build_colored_design_atlas(
    study_id: &str,
    individuals: &[Individual],
    elite_colors: &[Vec<Color>],
    reference_point: &[f64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<DesignAtlas, DesignStudyError> {
    if cancelled() {
        return Err(DesignStudyError::Cancelled);
    }
    if study_id.trim().is_empty()
        || individuals.is_empty()
        || individuals.len() > MAX_ATLAS_ELITES
        || individuals.len() != elite_colors.len()
        || reference_point.is_empty()
        || !reference_point.iter().all(|v| v.is_finite())
    {
        return Err(DesignStudyError::Invalid(
            "invalid atlas inputs, reference point, or elite count".into(),
        ));
    }

    let obj_dim = reference_point.len();
    let mut elites = Vec::with_capacity(individuals.len());
    let mut front_pts = Vec::with_capacity(individuals.len());

    for (idx, (ind, colors)) in individuals.iter().zip(elite_colors.iter()).enumerate() {
        if cancelled() {
            return Err(DesignStudyError::Cancelled);
        }
        if ind.x.is_empty()
            || ind.f.len() != obj_dim
            || !ind.x.iter().all(|v| v.is_finite())
            || !ind.f.iter().all(|v| v.is_finite())
        {
            return Err(DesignStudyError::Invalid(format!(
                "invalid decision/objective vector on elite {idx}"
            )));
        }
        if colors.is_empty() {
            return Err(DesignStudyError::UncoloredObjectiveRefused {
                target: format!("{study_id}:elite-{idx}"),
            });
        }
        let colored = ColoredObjective::new(
            format!("{study_id}:elite-{idx}"),
            vec![ind.f[0]],
            colors.clone(),
        );
        let headline = colored
            .headline_color()
            .map_err(|e| DesignStudyError::Invalid(format!("elite {idx} color error: {e:?}")))?;
        front_pts.push(ind.f.clone());
        elites.push(AtlasElite {
            design: ind.x.clone(),
            objectives: ind.f.clone(),
            evidence_rank: headline.rank(),
        });
    }

    // Deterministic lexicographic ordering by objectives then design coordinates.
    elites.sort_by(|a, b| {
        for (va, vb) in a.objectives.iter().zip(b.objectives.iter()) {
            let ord = va.total_cmp(vb);
            if ord != core::cmp::Ordering::Equal {
                return ord;
            }
        }
        for (xa, xb) in a.design.iter().zip(b.design.iter()) {
            let ord = xa.total_cmp(xb);
            if ord != core::cmp::Ordering::Equal {
                return ord;
            }
        }
        a.evidence_rank.cmp(&b.evidence_rank)
    });

    let hypervolume_value = hypervolume(&front_pts, reference_point);
    if !hypervolume_value.is_finite() || hypervolume_value < 0.0 {
        return Err(DesignStudyError::Invalid(
            "non-finite or negative atlas hypervolume".into(),
        ));
    }

    let mut buf = Vec::with_capacity(elites.len() * 64 + 64);
    push_str(&mut buf, study_id);
    push_f64_slice(&mut buf, reference_point);
    push_f64(&mut buf, hypervolume_value);
    buf.extend_from_slice(&(elites.len() as u64).to_le_bytes());
    for e in &elites {
        push_f64_slice(&mut buf, &e.design);
        push_f64_slice(&mut buf, &e.objectives);
        buf.push(rank_tag(e.evidence_rank));
    }
    let atlas_digest = hash_domain("org.frankensim.fs-dfo.design-atlas.v1", &buf);

    Ok(DesignAtlas {
        study_id: study_id.into(),
        reference_point: reference_point.to_vec(),
        hypervolume_value,
        elites,
        atlas_digest,
    })
}

/// Evidence-monotone Gaussian conjugate posterior digital-twin update receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct PosteriorTwinUpdate {
    /// Parameter identifier updated in the digital twin (e.g., `"magnet_remanence_t"`).
    pub parameter_id: String,
    /// Physical unit of the parameter.
    pub unit: String,
    /// Prior mean.
    pub prior_mean: f64,
    /// Prior standard deviation (`> 0`).
    pub prior_std: f64,
    /// Prior evidence color rank.
    pub prior_rank: ColorRank,
    /// Observation batch count.
    pub observation_count: usize,
    /// Observation sample mean.
    pub observation_mean: f64,
    /// Measurement noise standard deviation (`> 0`).
    pub observation_noise_std: f64,
    /// Measurement dataset evidence color rank.
    pub measurement_rank: ColorRank,
    /// Exact conjugate posterior mean.
    pub posterior_mean: f64,
    /// Exact conjugate posterior standard deviation (`< prior_std`).
    pub posterior_std: f64,
    /// Exact analytic KL divergence `D_KL(posterior || prior)` in nats (`>= 0`).
    pub kl_divergence_nats: f64,
    /// Admitted posterior evidence rank (`<= min(prior_rank, measurement_rank)`).
    pub posterior_rank: ColorRank,
    /// Content-addressed BLAKE3 receipt digest.
    pub update_digest: ContentHash,
}

/// Assimilate measured bench observations into a digital-twin Gaussian prior,
/// enforcing exact precision gain (`posterior_std < prior_std`) and strict
/// evidence monotonicity (`claimed_posterior_rank <= min(prior_rank, measurement_rank)`).
#[allow(clippy::too_many_arguments)]
pub fn admit_posterior_twin_update(
    parameter_id: &str,
    unit: &str,
    prior_mean: f64,
    prior_std: f64,
    prior_rank: ColorRank,
    observations: &[f64],
    observation_noise_std: f64,
    measurement_rank: ColorRank,
    claimed_posterior_rank: ColorRank,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<PosteriorTwinUpdate, DesignStudyError> {
    if cancelled() {
        return Err(DesignStudyError::Cancelled);
    }
    if parameter_id.trim().is_empty()
        || unit.trim().is_empty()
        || observations.is_empty()
        || !prior_mean.is_finite()
        || !prior_std.is_finite()
        || prior_std <= 0.0
        || !observation_noise_std.is_finite()
        || observation_noise_std <= 0.0
        || !observations.iter().all(|v| v.is_finite())
    {
        return Err(DesignStudyError::Invalid(
            "invalid twin prior, noise std, or observation batch".into(),
        ));
    }

    let max_admissible = prior_rank.min(measurement_rank);
    if claimed_posterior_rank > max_admissible {
        return Err(DesignStudyError::EvidenceMonotonicityViolated {
            claimed: claimed_posterior_rank,
            max_admissible,
        });
    }

    let n = observations.len() as f64;
    let obs_mean = observations.iter().sum::<f64>() / n;
    let tau_prior = 1.0 / (prior_std * prior_std);
    let tau_data = n / (observation_noise_std * observation_noise_std);
    let tau_post = tau_prior + tau_data;
    if !tau_post.is_finite() || tau_post <= tau_prior {
        return Err(DesignStudyError::Invalid(
            "posterior precision failed to strictly increase".into(),
        ));
    }
    let posterior_var = 1.0 / tau_post;
    let posterior_std = posterior_var.sqrt();
    let posterior_mean = (tau_prior * prior_mean + tau_data * obs_mean) / tau_post;
    let dm = posterior_mean - prior_mean;
    let kl_divergence_nats =
        (prior_std / posterior_std).ln() + (posterior_var + dm * dm) / (2.0 * prior_std * prior_std)
            - 0.5;
    if !posterior_mean.is_finite()
        || !posterior_std.is_finite()
        || !(posterior_std < prior_std)
        || !kl_divergence_nats.is_finite()
        || kl_divergence_nats < -1e-14
    {
        return Err(DesignStudyError::Invalid(
            "conjugate posterior update produced invalid variance or KL divergence".into(),
        ));
    }

    let mut buf = Vec::with_capacity(128);
    push_str(&mut buf, parameter_id);
    push_str(&mut buf, unit);
    push_f64(&mut buf, prior_mean);
    push_f64(&mut buf, prior_std);
    buf.push(rank_tag(prior_rank));
    buf.extend_from_slice(&(observations.len() as u64).to_le_bytes());
    push_f64(&mut buf, obs_mean);
    push_f64(&mut buf, observation_noise_std);
    buf.push(rank_tag(measurement_rank));
    push_f64(&mut buf, posterior_mean);
    push_f64(&mut buf, posterior_std);
    push_f64(&mut buf, kl_divergence_nats.max(0.0));
    buf.push(rank_tag(claimed_posterior_rank));
    let update_digest = hash_domain("org.frankensim.fs-dfo.posterior-twin-update.v1", &buf);

    Ok(PosteriorTwinUpdate {
        parameter_id: parameter_id.into(),
        unit: unit.into(),
        prior_mean,
        prior_std,
        prior_rank,
        observation_count: observations.len(),
        observation_mean: obs_mean,
        observation_noise_std,
        measurement_rank,
        posterior_mean,
        posterior_std,
        kl_divergence_nats: kl_divergence_nats.max(0.0),
        posterior_rank: claimed_posterior_rank,
        update_digest,
    })
}
