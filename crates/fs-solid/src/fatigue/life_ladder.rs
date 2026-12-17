//! Dependency-aware competing failure-mode reliability (PO-24), coupon-to-machine
//! blind holdout validation ladder with binding no-claim authority, and
//! conservative internal-state remesh transfer (`frankensim-ext-solid-life-ladder-gahl`,
//! `e3.solid_life_holdout`).
//!
//! # Binding No-Claim Policy
//! - ASTM E466 / E647 or similar test-method pins establish `StandardConformanceOnly`,
//!   NEVER component-life validation (`BlindHoldoutValidated`).
//! - Code-to-code agreement verifies implementation, not service life.
//! - Competing failure modes NEVER assume statistical independence without an
//!   explicit documented evidence reference (PO-24); default distribution-free
//!   bounds report the exact Fréchet--Hoeffding interval `[max p_i, min(1, sum p_i)]`.

use core::f64::consts::{SQRT_2, TAU};
use std::collections::BTreeSet;

use fs_math::det;

/// Maximum competing failure modes admitted in one system reliability evaluation.
pub const MAX_COMPETING_MODES: usize = 32;
/// Maximum holdout observation records admitted in one ladder evaluation.
pub const MAX_HOLDOUT_RECORDS: usize = 4_096;
/// Maximum cells admitted in one conservative remesh state transfer.
pub const MAX_REMESH_CELLS: usize = 65_536;
/// Maximum parent-child overlap records admitted in one conservative remesh state transfer.
pub const MAX_REMESH_OVERLAPS: usize = 1_048_576;

/// Typed errors for life-ladder reliability, holdout promotion, and remesh transfer.
#[derive(Debug, Clone, PartialEq)]
pub enum LifeLadderError {
    /// Invalid or non-finite physical/statistical parameter.
    InvalidInput(&'static str),
    /// Declared collection exceeded its hard resource bound.
    TooManyItems {
        /// Name of the bounded resource or collection.
        what: &'static str,
        /// Caller-supplied item count.
        offered: usize,
        /// Hard upper bound enforced by this module.
        limit: usize,
    },
    /// PO-24 refusal: statistical independence cannot be assumed without evidence.
    IndependenceUnverified,
    /// Supplied Gaussian copula correlation matrix failed symmetry/unit-diag/PSD checks.
    InvalidCorrelationMatrix(&'static str),
    /// Blind holdout contains a specimen ID that also appeared in calibration data.
    HoldoutDataLeakage {
        /// Specimen identifier that leaked between calibration and holdout sets.
        specimen_id: String,
    },
    /// Binding NO-CLAIM refusal: standard test-method conformance cannot promote to validated component life.
    StandardConformanceCannotPromote,
    /// Calibration-fit-only evidence cannot promote to blind-holdout validated authority.
    CalibrationFitCannotPromote,
    /// Target claim context disagrees with calibration context on a binding scope axis.
    ScopeMismatch {
        /// Name of the mismatched scope axis.
        field: &'static str,
    },
    /// Holdout predictive factor error exceeded the caller-declared acceptance bound.
    HoldoutAccuracyFailed {
        /// Maximum observed predictive life factor error across holdout specimens.
        max_factor_error: f64,
        /// Caller-declared maximum admissible factor error (`>= 1.0`).
        allowed_factor_error: f64,
    },
    /// Conservative remesh state transfer violated volume partition-of-unity or integral conservation.
    ConservationDefectExceeded {
        /// Observed volume or integral conservation defect.
        defect: f64,
        /// Caller-declared tolerance bound.
        tolerance: f64,
    },
    /// Cooperative cancellation observed before publication.
    Cancelled,
}

impl core::fmt::Display for LifeLadderError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "solid life ladder refused: {self:?}")
    }
}

impl std::error::Error for LifeLadderError {}

// ---------------------------------------------------------------------------
// 1. Deterministic Normal Quantile & Exact Bivariate Normal CDF (Genz 2004)
// ---------------------------------------------------------------------------

/// Deterministic standard normal CDF `Phi(z) = 0.5 * erfc(-z / sqrt(2))`.
#[must_use]
pub fn standard_normal_cdf(z: f64) -> f64 {
    0.5 * det::erfc(-z / SQRT_2)
}

/// Deterministic standard normal quantile `Phi^{-1}(p)` for `p in (0, 1)`,
/// using Acklam's rational approximation refined with Halley steps to `< 1e-14`.
pub fn standard_normal_quantile(p: f64) -> Result<f64, LifeLadderError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(LifeLadderError::InvalidInput(
            "standard_normal_quantile requires p strictly in (0, 1)",
        ));
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = det::sqrt(-2.0 * det::ln(p));
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = det::sqrt(-2.0 * det::ln(1.0 - p));
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // 2 deterministic Halley polish iterations using det::erfc:
    let inv_sqrt_tau = 1.0 / det::sqrt(TAU);
    for _ in 0..2 {
        let err = standard_normal_cdf(x) - p;
        let pdf = inv_sqrt_tau * det::exp(-0.5 * x * x);
        if pdf <= 0.0 || !pdf.is_finite() {
            break;
        }
        let u = err / pdf;
        let denom = 1.0 + 0.5 * x * u;
        if denom.abs() > 1.0e-12 {
            x -= u / denom;
        }
    }
    if !x.is_finite() {
        return Err(LifeLadderError::InvalidInput(
            "non-finite normal quantile",
        ));
    }
    Ok(x)
}

// 16-point Gauss-Legendre positive nodes and weights on [-1, 1] (symmetric pairs):
const GL16_X: [f64; 8] = [
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_4,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];
const GL16_W: [f64; 8] = [
    0.189_450_610_455_068_5,
    0.182_603_415_044_923_58,
    0.169_156_519_395_002_54,
    0.149_595_988_816_576_74,
    0.124_628_971_255_533_87,
    0.095_158_511_682_492_78,
    0.062_253_523_938_647_89,
    0.027_152_459_411_754_095,
];

fn det_asin(x: f64) -> f64 {
    let clamped = x.clamp(-1.0, 1.0);
    det::atan2(clamped, det::sqrt((1.0 - clamped * clamped).max(0.0)))
}

/// Exact bivariate standard normal CDF `Phi_2(a, b; rho) = P(Z_1 <= a, Z_2 <= b)`
/// computed deterministically via Genz's (2004) trigonometric Plackett quadrature.
pub fn bivariate_normal_cdf(a: f64, b: f64, rho: f64) -> Result<f64, LifeLadderError> {
    if !a.is_finite() || !b.is_finite() || !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
        return Err(LifeLadderError::InvalidInput(
            "bivariate_normal_cdf requires finite a, b and rho in [-1, 1]",
        ));
    }
    let pa = standard_normal_cdf(a);
    let pb = standard_normal_cdf(b);
    if rho == 0.0 {
        return Ok(pa * pb);
    }
    if rho >= 1.0 - 1.0e-15 {
        return Ok(pa.min(pb));
    }
    if rho <= -1.0 + 1.0e-15 {
        return Ok((pa + pb - 1.0).max(0.0));
    }
    if rho < -0.925 {
        // Symmetry: P(Z1 <= a, Z2 <= b; rho) = Phi(a) - P(Z1 <= a, Z2 <= -b; -rho)
        let comp = bivariate_normal_cdf(a, -b, -rho)?;
        return Ok((pa - comp).clamp(0.0, pa.min(pb)));
    }
    if rho > 0.925 {
        // Integrate u = pi/2 - theta over [0, arccos(rho)] using cancellation-free
        // exponent (a - b)^2 / (2 sin^2 u) + a*b / (1 + cos u). When 0 < |a - b| < 0.25 * u_max,
        // split at u_split = min(3*|a-b|, 0.5*u_max) to resolve the steep boundary layer near u=0.
        // Cancellation-free arccos(rho) = atan2(sqrt((1 - rho)*(1 + rho)), rho) near rho -> 1^-.
        let u_max = det::atan2(det::sqrt(((1.0 - rho) * (1.0 + rho)).max(0.0)), rho);
        let diff_abs = (a - b).abs();
        let diff_sq = diff_abs * diff_abs;
        let prod = a * b;
        let integrate_panel = |u_lo: f64, u_hi: f64| -> f64 {
            let mid = 0.5 * (u_lo + u_hi);
            let half = 0.5 * (u_hi - u_lo);
            let mut acc = 0.0_f64;
            for (&xi, &wi) in GL16_X.iter().zip(&GL16_W) {
                for sgn in [-1.0_f64, 1.0_f64] {
                    let u = mid + sgn * half * xi;
                    let (su, cu) = det::sin_cos(u);
                    let denom = 2.0 * su * su;
                    let expo = if denom > 0.0 {
                        -(diff_sq / denom + prod / (1.0 + cu))
                    } else {
                        f64::NEG_INFINITY
                    };
                    if expo > -745.0 {
                        acc += wi * det::exp(expo);
                    }
                }
            }
            half * acc
        };
        let integral = if diff_abs > 1.0e-14 * u_max && diff_abs < 0.25 * u_max {
            // Geometric 5x panel refinement from 0 -> 2*d -> 10*d -> ... -> u_max
            // resolves the steep 1/u^2 boundary layer near u ~ |a - b| uniformly to < 1e-13
            // in at most 22 panels (bounded away from subnormal stagnation).
            let mut acc = 0.0_f64;
            let mut u_lo = 0.0_f64;
            let mut u_hi = (2.0 * diff_abs).min(u_max);
            while u_lo < u_max {
                acc += integrate_panel(u_lo, u_hi);
                u_lo = u_hi;
                if u_lo >= u_max {
                    break;
                }
                u_hi = (u_lo * 5.0).min(u_max);
            }
            acc
        } else {
            integrate_panel(0.0, u_max)
        };
        let val = pa.min(pb) - integral / TAU;
        return Ok(val.clamp((pa + pb - 1.0).max(0.0), pa.min(pb)));
    }
    // Smooth interior |rho| <= 0.925: integrate theta in [0, asin(rho)]:
    let theta_max = det_asin(rho);
    let half_t = 0.5 * theta_max;
    let a2_b2 = a * a + b * b;
    let two_ab = 2.0 * a * b;
    let mut integral = 0.0_f64;
    for (&xi, &wi) in GL16_X.iter().zip(&GL16_W) {
        for sgn in [-1.0_f64, 1.0_f64] {
            let th = half_t * (1.0 + sgn * xi);
            let (st, ct) = det::sin_cos(th);
            let expo = -(a2_b2 - two_ab * st) / (2.0 * ct * ct);
            if expo > -745.0 {
                integral += wi * det::exp(expo);
            }
        }
    }
    let val = pa * pb + (half_t / TAU) * integral;
    Ok(val.clamp((pa + pb - 1.0).max(0.0), pa.min(pb)))
}

// ---------------------------------------------------------------------------
// 2. PO-24 Dependency-Aware Competing Failure-Mode System Reliability
// ---------------------------------------------------------------------------

/// Marginal failure probability of one competing failure mode over the mission spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct FailureModeMarginal {
    /// Stable mode identifier (e.g. `"hcf_sn_fillet"`, `"paris_mode1_web"`, `"creep_rupture"`).
    pub mode_id: String,
    /// Marginal failure probability `p_i in [0, 1]`.
    pub failure_probability: f64,
}

/// Explicit statistical dependence model across competing failure modes (PO-24).
#[derive(Debug, Clone, PartialEq)]
pub enum DependencePolicy {
    /// Zero-assumption Fréchet--Hoeffding bounds `[max_i p_i, min(1, sum_i p_i)]`.
    DistributionFreeFrechet,
    /// Exact 2-mode Gaussian copula correlation `rho in [-1, 1]`.
    BivariateGaussianCopula {
        /// Pairwise latent Gaussian correlation `rho in [-1, 1]`.
        rho: f64,
    },
    /// General `M x M` row-major symmetric PSD unit-diagonal Gaussian copula correlation
    /// matrix yielding exact Ditlevsen second-order bimodal bounds (exact for `M = 2`).
    MultivariateGaussianCopula {
        /// Flattened `M * M` symmetric PSD unit-diagonal correlation matrix.
        correlation_row_major: Vec<f64>,
    },
    /// Independence assumption — STRICTLY REFUSED by PO-24 unless `evidence_ref` is non-empty!
    AssumedIndependent {
        /// Non-empty reference documenting why modes are statistically independent.
        evidence_ref: String,
    },
}

/// PO-24 competing failure-mode system reliability receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct CompetingFailureReliabilityReceipt {
    /// Number of competing failure modes evaluated.
    pub mode_count: usize,
    /// Exact distribution-free Fréchet--Hoeffding lower bound `max_i p_i`.
    pub frechet_lower_failure_prob: f64,
    /// Exact distribution-free Fréchet--Hoeffding upper bound `min(1, sum_i p_i)`.
    pub frechet_upper_failure_prob: f64,
    /// Tightest certified lower bound under the declared dependence policy.
    pub policy_lower_failure_prob: f64,
    /// Tightest certified upper bound under the declared dependence policy.
    pub policy_upper_failure_prob: f64,
    /// Exact point system failure probability when uniquely determined (`M=1`, exact 2-mode copula,
    /// or evidenced independence); `None` when only an interval is certified.
    pub point_failure_prob: Option<f64>,
    /// True whenever an independence point estimate lies strictly below the worst-case Fréchet bound.
    pub independence_underestimates_worst_case: bool,
    /// Explicit policy name recorded for provenance.
    pub policy_label: &'static str,
}

fn validate_psd_correlation(n: usize, r: &[f64]) -> Result<(), LifeLadderError> {
    if r.len() != n * n {
        return Err(LifeLadderError::InvalidCorrelationMatrix(
            "correlation matrix length must equal M * M",
        ));
    }
    for i in 0..n {
        let diag = r[i * n + i];
        if !diag.is_finite() || (diag - 1.0).abs() > 1.0e-12 {
            return Err(LifeLadderError::InvalidCorrelationMatrix(
                "correlation matrix diagonal entries must equal 1.0",
            ));
        }
        for j in (i + 1)..n {
            let rij = r[i * n + j];
            let rji = r[j * n + i];
            if !rij.is_finite() || !rji.is_finite() || !(-1.0..=1.0).contains(&rij) {
                return Err(LifeLadderError::InvalidCorrelationMatrix(
                    "correlation off-diagonal entries must be finite in [-1, 1]",
                ));
            }
            if (rij - rji).abs() > 1.0e-12 {
                return Err(LifeLadderError::InvalidCorrelationMatrix(
                    "correlation matrix must be symmetric",
                ));
            }
        }
    }
    // Cholesky-with-zero-pivot check for positive semidefiniteness (allows exact rank-deficient
    // comonotonic/countermonotonic boundary correlations up to -1e-12 numerical tolerance):
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = r[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum < -1.0e-10 {
                    return Err(LifeLadderError::InvalidCorrelationMatrix(
                        "correlation matrix is not positive semidefinite",
                    ));
                }
                l[i * n + i] = det::sqrt(sum.max(0.0));
            } else {
                let diag_j = l[j * n + j];
                if diag_j > 1.0e-14 {
                    l[i * n + j] = sum / diag_j;
                } else if sum.abs() > 1.0e-9 {
                    return Err(LifeLadderError::InvalidCorrelationMatrix(
                        "correlation matrix is inconsistent on singular subspace",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn joint_failure_prob_gaussian(pi: f64, pj: f64, rho: f64) -> Result<f64, LifeLadderError> {
    if pi <= 0.0 || pj <= 0.0 {
        return Ok(0.0);
    }
    if pi >= 1.0 {
        return Ok(pj);
    }
    if pj >= 1.0 {
        return Ok(pi);
    }
    let zi = standard_normal_quantile(pi)?;
    let zj = standard_normal_quantile(pj)?;
    bivariate_normal_cdf(zi, zj, rho)
}

/// Evaluate dependency-aware series system reliability across competing failure modes (PO-24).
///
/// Never assumes independence without an explicit non-empty `evidence_ref`.
pub fn evaluate_competing_failure_modes(
    modes: &[FailureModeMarginal],
    policy: &DependencePolicy,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<CompetingFailureReliabilityReceipt, LifeLadderError> {
    if cancelled() {
        return Err(LifeLadderError::Cancelled);
    }
    if modes.is_empty() {
        return Err(LifeLadderError::InvalidInput(
            "at least one competing failure mode is required",
        ));
    }
    if modes.len() > MAX_COMPETING_MODES {
        return Err(LifeLadderError::TooManyItems {
            what: "competing failure modes",
            offered: modes.len(),
            limit: MAX_COMPETING_MODES,
        });
    }
    let mut seen = BTreeSet::new();
    let mut frechet_lo = 0.0_f64;
    let mut prob_sum = 0.0_f64;
    for m in modes {
        let trimmed_id = m.mode_id.trim();
        if trimmed_id.is_empty() {
            return Err(LifeLadderError::InvalidInput("mode_id must not be empty"));
        }
        if !seen.insert(trimmed_id) {
            return Err(LifeLadderError::InvalidInput("duplicate failure mode_id"));
        }
        let p = m.failure_probability;
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(LifeLadderError::InvalidInput(
                "failure_probability must be finite in [0, 1]",
            ));
        }
        frechet_lo = frechet_lo.max(p);
        prob_sum += p;
    }
    let frechet_hi = prob_sum.min(1.0);
    let m_count = modes.len();

    if m_count == 1 {
        // Still validate the declared policy even on a single mode so corrupt policies
        // (wrong arity, non-unit diagonal, or unverified independence) cannot slip through.
        match policy {
            DependencePolicy::DistributionFreeFrechet => {}
            DependencePolicy::BivariateGaussianCopula { .. } => {
                return Err(LifeLadderError::InvalidInput(
                    "BivariateGaussianCopula requires exactly 2 failure modes",
                ));
            }
            DependencePolicy::MultivariateGaussianCopula {
                correlation_row_major,
            } => {
                validate_psd_correlation(1, correlation_row_major)?;
            }
            DependencePolicy::AssumedIndependent { evidence_ref } => {
                if evidence_ref.trim().is_empty() {
                    return Err(LifeLadderError::IndependenceUnverified);
                }
            }
        }
        let p0 = modes[0].failure_probability;
        return Ok(CompetingFailureReliabilityReceipt {
            mode_count: 1,
            frechet_lower_failure_prob: p0,
            frechet_upper_failure_prob: p0,
            policy_lower_failure_prob: p0,
            policy_upper_failure_prob: p0,
            point_failure_prob: Some(p0),
            independence_underestimates_worst_case: false,
            policy_label: "single_mode_exact",
        });
    }

    match policy {
        DependencePolicy::DistributionFreeFrechet => Ok(CompetingFailureReliabilityReceipt {
            mode_count: m_count,
            frechet_lower_failure_prob: frechet_lo,
            frechet_upper_failure_prob: frechet_hi,
            policy_lower_failure_prob: frechet_lo,
            policy_upper_failure_prob: frechet_hi,
            point_failure_prob: None,
            independence_underestimates_worst_case: false,
            policy_label: "distribution_free_frechet",
        }),
        DependencePolicy::BivariateGaussianCopula { rho } => {
            if m_count != 2 {
                return Err(LifeLadderError::InvalidInput(
                    "BivariateGaussianCopula requires exactly 2 failure modes",
                ));
            }
            if !rho.is_finite() || !(-1.0..=1.0).contains(rho) {
                return Err(LifeLadderError::InvalidCorrelationMatrix(
                    "bivariate rho must be finite in [-1, 1]",
                ));
            }
            let p1 = modes[0].failure_probability;
            let p2 = modes[1].failure_probability;
            let p12 = joint_failure_prob_gaussian(p1, p2, *rho)?;
            let p_sys = (p1 + p2 - p12).clamp(frechet_lo, frechet_hi);
            Ok(CompetingFailureReliabilityReceipt {
                mode_count: 2,
                frechet_lower_failure_prob: frechet_lo,
                frechet_upper_failure_prob: frechet_hi,
                policy_lower_failure_prob: p_sys,
                policy_upper_failure_prob: p_sys,
                point_failure_prob: Some(p_sys),
                independence_underestimates_worst_case: false,
                policy_label: "bivariate_gaussian_copula_exact",
            })
        }
        DependencePolicy::MultivariateGaussianCopula {
            correlation_row_major,
        } => {
            validate_psd_correlation(m_count, correlation_row_major)?;
            // Order modes by decreasing marginal failure probability for tightest Ditlevsen bounds:
            let mut order: Vec<usize> = (0..m_count).collect();
            order.sort_by(|&a, &b| {
                modes[b]
                    .failure_probability
                    .total_cmp(&modes[a].failure_probability)
                    .then_with(|| modes[a].mode_id.cmp(&modes[b].mode_id))
            });
            // Precompute pairwise joint failure probabilities P(F_i ∩ F_j):
            let mut pij = vec![0.0_f64; m_count * m_count];
            for ii in 0..m_count {
                if cancelled() {
                    return Err(LifeLadderError::Cancelled);
                }
                let idx_i = order[ii];
                pij[ii * m_count + ii] = modes[idx_i].failure_probability;
                for jj in 0..ii {
                    let idx_j = order[jj];
                    let rho = correlation_row_major[idx_i * m_count + idx_j];
                    let joint = joint_failure_prob_gaussian(
                        modes[idx_i].failure_probability,
                        modes[idx_j].failure_probability,
                        rho,
                    )?;
                    pij[ii * m_count + jj] = joint;
                    pij[jj * m_count + ii] = joint;
                }
            }
            // Ditlevsen (1979) second-order bimodal series bounds:
            let mut dit_lo = modes[order[0]].failure_probability;
            let mut dit_hi = modes[order[0]].failure_probability;
            for ii in 1..m_count {
                let pi = modes[order[ii]].failure_probability;
                let mut sum_prev = 0.0_f64;
                let mut max_prev = 0.0_f64;
                for jj in 0..ii {
                    let jprob = pij[ii * m_count + jj];
                    sum_prev += jprob;
                    max_prev = max_prev.max(jprob);
                }
                dit_lo += (pi - sum_prev).max(0.0);
                dit_hi += (pi - max_prev).max(0.0);
            }
            let lo = dit_lo.clamp(frechet_lo, frechet_hi);
            let hi = dit_hi.clamp(lo, frechet_hi);
            let exact_pt = if m_count == 2 || (hi - lo).abs() <= 1.0e-14 {
                Some(0.5 * (lo + hi))
            } else {
                None
            };
            Ok(CompetingFailureReliabilityReceipt {
                mode_count: m_count,
                frechet_lower_failure_prob: frechet_lo,
                frechet_upper_failure_prob: frechet_hi,
                policy_lower_failure_prob: lo,
                policy_upper_failure_prob: hi,
                point_failure_prob: exact_pt,
                independence_underestimates_worst_case: false,
                policy_label: "multivariate_gaussian_copula_ditlevsen",
            })
        }
        DependencePolicy::AssumedIndependent { evidence_ref } => {
            if evidence_ref.trim().is_empty() {
                return Err(LifeLadderError::IndependenceUnverified);
            }
            let mut survival = 1.0_f64;
            for m in modes {
                survival *= 1.0 - m.failure_probability;
            }
            let p_indep = (1.0 - survival).clamp(frechet_lo, frechet_hi);
            Ok(CompetingFailureReliabilityReceipt {
                mode_count: m_count,
                frechet_lower_failure_prob: frechet_lo,
                frechet_upper_failure_prob: frechet_hi,
                policy_lower_failure_prob: p_indep,
                policy_upper_failure_prob: p_indep,
                point_failure_prob: Some(p_indep),
                independence_underestimates_worst_case: p_indep + 1.0e-15 < frechet_hi,
                policy_label: "evidenced_independence",
            })
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Coupon -> Feature/Component -> Subsystem -> Machine Blind Holdout Ladder
// ---------------------------------------------------------------------------

/// Validation tier along the coupon-to-machine life ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LifeValidationTier {
    /// Material coupon level (uniaxial/smooth laboratory specimen).
    Coupon,
    /// Notched feature or standalone component level.
    FeatureComponent,
    /// Multi-component subsystem assembly level.
    Subsystem,
    /// Complete machine operating under field spectrum.
    Machine,
}

/// Kind of evidence backing a life claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifeEvidenceKind {
    /// Standards test-method verification (e.g. ASTM E466 / E647 pin): NEVER component-life validation.
    StandardMethodPin,
    /// In-sample calibration dataset fit only.
    CalibrationFit,
    /// Disjoint blind holdout physical/test dataset.
    BlindHoldoutExperiment,
}

/// Earned claim authority under the binding NO-CLAIM contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifeClaimAuthority {
    /// Failed blind-holdout accuracy criteria; NOT validated for component life.
    Unvalidated,
    /// Earned by ASTM E466/E647 or standards conformance pins; NOT component service-life validation.
    StandardConformanceOnly,
    /// Earned by in-sample curve calibration; NOT out-of-sample predictive validation.
    CalibrationFitOnly,
    /// Earned ONLY by disjoint blind holdout within declared context and error bounds.
    BlindHoldoutValidated,
}

/// Complete physical/process/spectrum scope required on every life claim receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct LifeClaimContext {
    /// Alloy / material specification identifier.
    pub material: String,
    /// Manufacturing & heat-treatment process route.
    pub process: String,
    /// Surface finish and geometric stress-concentration descriptor.
    pub surface_and_geometry: String,
    /// Operating chemical/ambient environment descriptor.
    pub environment: String,
    /// Named load spectrum or duty-cycle identifier.
    pub load_spectrum_id: String,
    /// Governing failure mode identifier.
    pub failure_mode: String,
    /// Reference operating temperature [K] (`> 0`).
    pub temperature_k: f64,
}

impl LifeClaimContext {
    fn validate(&self) -> Result<(), LifeLadderError> {
        if [
            &self.material,
            &self.process,
            &self.surface_and_geometry,
            &self.environment,
            &self.load_spectrum_id,
            &self.failure_mode,
        ]
        .iter()
        .any(|s| s.trim().is_empty())
            || !self.temperature_k.is_finite()
            || self.temperature_k <= 0.0
        {
            return Err(LifeLadderError::InvalidInput(
                "LifeClaimContext requires all scope fields and positive finite temperature_k",
            ));
        }
        Ok(())
    }

    /// Verify parity across binding scope axes (`surface_and_geometry` may advance across tiers
    /// from coupon to component/machine while material, process, environment, load spectrum,
    /// failure mode, and temperature must match strictly).
    fn require_matches(&self, target: &Self) -> Result<(), LifeLadderError> {
        if self.material.trim() != target.material.trim() {
            return Err(LifeLadderError::ScopeMismatch { field: "material" });
        }
        if self.process.trim() != target.process.trim() {
            return Err(LifeLadderError::ScopeMismatch { field: "process" });
        }
        if self.environment.trim() != target.environment.trim() {
            return Err(LifeLadderError::ScopeMismatch {
                field: "environment",
            });
        }
        if self.load_spectrum_id.trim() != target.load_spectrum_id.trim() {
            return Err(LifeLadderError::ScopeMismatch {
                field: "load_spectrum_id",
            });
        }
        if self.failure_mode.trim() != target.failure_mode.trim() {
            return Err(LifeLadderError::ScopeMismatch {
                field: "failure_mode",
            });
        }
        if (self.temperature_k - target.temperature_k).abs() > 1.0e-9 {
            return Err(LifeLadderError::ScopeMismatch {
                field: "temperature_k",
            });
        }
        Ok(())
    }
}

/// One observed-vs-predicted life record in a blind holdout or conformance dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct LifeObservation {
    /// Unique specimen identifier (audited for calibration/holdout disjointness).
    pub specimen_id: String,
    /// Experimentally observed cycles to failure (`> 0`).
    pub observed_cycles: f64,
    /// Point model prediction of cycles to failure (`> 0`).
    pub predicted_cycles: f64,
    /// Lower predictive interval bound (`<= predicted_cycles`).
    pub lower_pred_cycles: f64,
    /// Upper predictive interval bound (`>= predicted_cycles`).
    pub upper_pred_cycles: f64,
}

/// Honest out-of-sample predictive error & earned authority receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct LifeHoldoutReceipt {
    /// Target validation tier along the coupon-to-machine ladder.
    pub tier: LifeValidationTier,
    /// Category of evidence evaluated.
    pub evidence_kind: LifeEvidenceKind,
    /// Earned claim authority under the binding NO-CLAIM contract.
    pub earned_authority: LifeClaimAuthority,
    /// True iff `earned_authority == LifeClaimAuthority::BlindHoldoutValidated`.
    pub component_life_validated: bool,
    /// Number of blind holdout observations evaluated.
    pub holdout_count: usize,
    /// Root-mean-square error of `log10(N_pred / N_obs)`.
    pub log10_rmse: f64,
    /// Signed mean bias of `log10(N_pred / N_obs)`.
    pub log10_mean_bias: f64,
    /// Worst-case multiplicative life factor error `max(N_pred/N_obs, N_obs/N_pred)`.
    pub max_life_factor_error: f64,
    /// Empirical fraction of observations falling within `[lower_pred_cycles, upper_pred_cycles]`.
    pub interval_coverage: f64,
    /// Recorded physical/process/spectrum claim context.
    pub context: LifeClaimContext,
}

/// Evaluate a blind holdout (or standards-pin / calibration) dataset along the life ladder,
/// enforcing disjoint calibration/holdout splits, scope parity, and binding NO-CLAIM authority.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_life_holdout_ladder(
    tier: LifeValidationTier,
    evidence_kind: LifeEvidenceKind,
    calibration_ctx: &LifeClaimContext,
    target_ctx: &LifeClaimContext,
    calibration_specimen_ids: &[&str],
    holdout_records: &[LifeObservation],
    max_acceptable_factor_error: f64,
    require_validated_promotion: bool,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<LifeHoldoutReceipt, LifeLadderError> {
    if cancelled() {
        return Err(LifeLadderError::Cancelled);
    }
    calibration_ctx.validate()?;
    target_ctx.validate()?;
    calibration_ctx.require_matches(target_ctx)?;
    if !max_acceptable_factor_error.is_finite() || max_acceptable_factor_error < 1.0 {
        return Err(LifeLadderError::InvalidInput(
            "max_acceptable_factor_error must be finite and >= 1.0",
        ));
    }
    if holdout_records.is_empty() {
        return Err(LifeLadderError::InvalidInput(
            "holdout_records must not be empty",
        ));
    }
    if holdout_records.len() > MAX_HOLDOUT_RECORDS {
        return Err(LifeLadderError::TooManyItems {
            what: "holdout records",
            offered: holdout_records.len(),
            limit: MAX_HOLDOUT_RECORDS,
        });
    }
    if require_validated_promotion {
        match evidence_kind {
            LifeEvidenceKind::StandardMethodPin => {
                return Err(LifeLadderError::StandardConformanceCannotPromote);
            }
            LifeEvidenceKind::CalibrationFit => {
                return Err(LifeLadderError::CalibrationFitCannotPromote);
            }
            LifeEvidenceKind::BlindHoldoutExperiment => {}
        }
    }

    if evidence_kind == LifeEvidenceKind::BlindHoldoutExperiment
        && calibration_specimen_ids.is_empty()
    {
        return Err(LifeLadderError::InvalidInput(
            "BlindHoldoutExperiment requires non-empty calibration_specimen_ids for disjointness audit",
        ));
    }
    let mut cal_set = BTreeSet::new();
    for &cid in calibration_specimen_ids {
        let trimmed = cid.trim();
        if trimmed.is_empty() {
            return Err(LifeLadderError::InvalidInput(
                "calibration specimen_id must not be empty",
            ));
        }
        cal_set.insert(trimmed);
    }
    let mut seen_holdout = BTreeSet::new();
    let inv_ln10 = 1.0 / det::ln(10.0);
    let mut sq_err_sum = 0.0_f64;
    let mut bias_sum = 0.0_f64;
    let mut max_factor = 1.0_f64;
    let mut covered = 0usize;

    for rec in holdout_records {
        if cancelled() {
            return Err(LifeLadderError::Cancelled);
        }
        let trimmed_sid = rec.specimen_id.trim();
        if trimmed_sid.is_empty() {
            return Err(LifeLadderError::InvalidInput("specimen_id must not be empty"));
        }
        if !seen_holdout.insert(trimmed_sid) {
            return Err(LifeLadderError::InvalidInput("duplicate holdout specimen_id"));
        }
        if evidence_kind == LifeEvidenceKind::BlindHoldoutExperiment
            && cal_set.contains(trimmed_sid)
        {
            return Err(LifeLadderError::HoldoutDataLeakage {
                specimen_id: rec.specimen_id.clone(),
            });
        }
        if !rec.observed_cycles.is_finite()
            || rec.observed_cycles <= 0.0
            || !rec.predicted_cycles.is_finite()
            || rec.predicted_cycles <= 0.0
            || !rec.lower_pred_cycles.is_finite()
            || rec.lower_pred_cycles <= 0.0
            || !rec.upper_pred_cycles.is_finite()
            || rec.lower_pred_cycles > rec.predicted_cycles
            || rec.predicted_cycles > rec.upper_pred_cycles
        {
            return Err(LifeLadderError::InvalidInput(
                "life observations require positive finite cycles with lower <= predicted <= upper",
            ));
        }
        let log_diff = (det::ln(rec.predicted_cycles) - det::ln(rec.observed_cycles)) * inv_ln10;
        sq_err_sum += log_diff * log_diff;
        bias_sum += log_diff;
        let factor = (rec.predicted_cycles / rec.observed_cycles)
            .max(rec.observed_cycles / rec.predicted_cycles);
        max_factor = max_factor.max(factor);
        if rec.observed_cycles >= rec.lower_pred_cycles
            && rec.observed_cycles <= rec.upper_pred_cycles
        {
            covered += 1;
        }
    }

    let n = holdout_records.len() as f64;
    let log10_rmse = det::sqrt(sq_err_sum / n);
    let log10_mean_bias = bias_sum / n;
    let interval_coverage = (covered as f64) / n;

    if require_validated_promotion && max_factor > max_acceptable_factor_error {
        return Err(LifeLadderError::HoldoutAccuracyFailed {
            max_factor_error: max_factor,
            allowed_factor_error: max_acceptable_factor_error,
        });
    }

    let (earned_authority, component_life_validated) = match evidence_kind {
        LifeEvidenceKind::StandardMethodPin => (LifeClaimAuthority::StandardConformanceOnly, false),
        LifeEvidenceKind::CalibrationFit => (LifeClaimAuthority::CalibrationFitOnly, false),
        LifeEvidenceKind::BlindHoldoutExperiment => {
            if max_factor <= max_acceptable_factor_error {
                (LifeClaimAuthority::BlindHoldoutValidated, true)
            } else {
                (LifeClaimAuthority::Unvalidated, false)
            }
        }
    };

    Ok(LifeHoldoutReceipt {
        tier,
        evidence_kind,
        earned_authority,
        component_life_validated,
        holdout_count: holdout_records.len(),
        log10_rmse,
        log10_mean_bias,
        max_life_factor_error: max_factor,
        interval_coverage,
        context: target_ctx.clone(),
    })
}

// ---------------------------------------------------------------------------
// 4. Conservative Internal-State Transfer Across Remesh
// ---------------------------------------------------------------------------

/// Positive geometric overlap volume `V_{p,c}` between parent cell `p` and child cell `c`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemeshOverlap {
    /// Source parent mesh cell index.
    pub parent_cell: usize,
    /// Target child mesh cell index.
    pub child_cell: usize,
    /// Geometric intersection volume `V_{p,c} >= 0` [m^3].
    pub overlap_volume_m3: f64,
}

/// Receipt for conservative volume-averaged internal-state transfer across a remesh.
#[derive(Debug, Clone, PartialEq)]
pub struct RemeshStateTransferReceipt {
    /// Transferred scalar internal-state value on each child cell.
    pub child_state: Vec<f64>,
    /// Parent volume integral `sum_p V_p * f_p`.
    pub parent_integral: f64,
    /// Child volume integral `sum_c V_c * f_c`.
    pub child_integral: f64,
    /// Absolute integral conservation defect `|child_integral - parent_integral|`.
    pub conservation_defect: f64,
    /// True iff every child value remains bounded by `[min_p f_p, max_p f_p]` within floating tolerance.
    pub bounds_preserved: bool,
}

/// Transfer a cell-averaged internal-memory state (e.g. plastic strain `alpha`, creep
/// accumulation, or Miner/ductile damage) conservatively across an adaptive remesh.
pub fn transfer_internal_state_conservative(
    parent_volumes_m3: &[f64],
    parent_state: &[f64],
    child_volumes_m3: &[f64],
    overlaps: &[RemeshOverlap],
    volume_partition_tol: f64,
    conservation_tol: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<RemeshStateTransferReceipt, LifeLadderError> {
    if cancelled() {
        return Err(LifeLadderError::Cancelled);
    }
    let np = parent_volumes_m3.len();
    let nc = child_volumes_m3.len();
    if np == 0 || nc == 0 || parent_state.len() != np {
        return Err(LifeLadderError::InvalidInput(
            "non-empty matching parent/child meshes required",
        ));
    }
    if np > MAX_REMESH_CELLS || nc > MAX_REMESH_CELLS {
        return Err(LifeLadderError::TooManyItems {
            what: "remesh cells",
            offered: np.max(nc),
            limit: MAX_REMESH_CELLS,
        });
    }
    if overlaps.len() > MAX_REMESH_OVERLAPS {
        return Err(LifeLadderError::TooManyItems {
            what: "remesh overlap records",
            offered: overlaps.len(),
            limit: MAX_REMESH_OVERLAPS,
        });
    }
    if !volume_partition_tol.is_finite()
        || volume_partition_tol < 0.0
        || !conservation_tol.is_finite()
        || conservation_tol < 0.0
    {
        return Err(LifeLadderError::InvalidInput(
            "tolerances must be finite and non-negative",
        ));
    }
    let mut p_min = f64::INFINITY;
    let mut p_max = f64::NEG_INFINITY;
    let mut parent_integral = 0.0_f64;
    for (&v, &f) in parent_volumes_m3.iter().zip(parent_state) {
        if !v.is_finite() || v <= 0.0 || !f.is_finite() {
            return Err(LifeLadderError::InvalidInput(
                "parent volumes must be positive finite and state finite",
            ));
        }
        p_min = p_min.min(f);
        p_max = p_max.max(f);
        parent_integral += v * f;
    }
    for &vc in child_volumes_m3 {
        if !vc.is_finite() || vc <= 0.0 {
            return Err(LifeLadderError::InvalidInput(
                "child volumes must be positive finite",
            ));
        }
    }

    let mut parent_vol_acc = vec![0.0_f64; np];
    let mut child_vol_acc = vec![0.0_f64; nc];
    let mut child_weighted = vec![0.0_f64; nc];

    for (idx, ov) in overlaps.iter().enumerate() {
        if idx % 256 == 0 && cancelled() {
            return Err(LifeLadderError::Cancelled);
        }
        if ov.parent_cell >= np
            || ov.child_cell >= nc
            || !ov.overlap_volume_m3.is_finite()
            || ov.overlap_volume_m3 < 0.0
        {
            return Err(LifeLadderError::InvalidInput(
                "overlap cell index out of range or negative volume",
            ));
        }
        parent_vol_acc[ov.parent_cell] += ov.overlap_volume_m3;
        child_vol_acc[ov.child_cell] += ov.overlap_volume_m3;
        child_weighted[ov.child_cell] += ov.overlap_volume_m3 * parent_state[ov.parent_cell];
    }

    for p in 0..np {
        let defect = (parent_vol_acc[p] - parent_volumes_m3[p]).abs();
        if defect > volume_partition_tol {
            return Err(LifeLadderError::ConservationDefectExceeded {
                defect,
                tolerance: volume_partition_tol,
            });
        }
    }
    let mut child_state = vec![0.0_f64; nc];
    let mut child_integral = 0.0_f64;
    let mut bounds_preserved = true;
    let scale = p_min.abs().max(p_max.abs()).max(1.0);
    for c in 0..nc {
        let defect = (child_vol_acc[c] - child_volumes_m3[c]).abs();
        if defect > volume_partition_tol {
            return Err(LifeLadderError::ConservationDefectExceeded {
                defect,
                tolerance: volume_partition_tol,
            });
        }
        let fc = child_weighted[c] / child_volumes_m3[c];
        if !fc.is_finite() {
            return Err(LifeLadderError::InvalidInput(
                "non-finite transferred child state",
            ));
        }
        if fc < p_min - 1.0e-12 * scale || fc > p_max + 1.0e-12 * scale {
            bounds_preserved = false;
        }
        child_state[c] = fc;
        child_integral += child_volumes_m3[c] * fc;
    }

    let conservation_defect = (child_integral - parent_integral).abs();
    if conservation_defect > conservation_tol {
        return Err(LifeLadderError::ConservationDefectExceeded {
            defect: conservation_defect,
            tolerance: conservation_tol,
        });
    }

    Ok(RemeshStateTransferReceipt {
        child_state,
        parent_integral,
        child_integral,
        conservation_defect,
        bounds_preserved,
    })
}
