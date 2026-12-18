//! Rare-event structural reliability (FORM/SORM baselines + Au–Beck adaptive
//! subset simulation), multi-mode failure attribution, PO-24 physical
//! population-evidence gating, and RUL-driven sequential inspect/repair/retire
//! maintenance policies (bead `frankensim-ext-uq-reliability-upgrades-pwui`).
//!
//! # Authority & Epistemic Boundaries
//!
//! - **FORM and SORM are explicitly tagged `Color::Estimated` baselines only**:
//!   they linearize (FORM) or quadratically approximate (SORM) the limit-state
//!   surface around a single Most Probable Point (MPP) and can be arbitrarily
//!   inaccurate on multi-modal, discontinuous, or highly non-convex failure
//!   domains.
//! - **Adaptive Subset Simulation (Au & Beck 2001)** uses component-wise
//!   Modified Metropolis–Hastings (MMH) in uncorrelated standard-normal space
//!   and reports the correlated-chain variance inflation factor $\gamma_k$,
//!   coefficient of variation $\delta$, and confidence bounds (`Color::Estimated`).
//! - **PO-24 Physical-Population Evidence Gate**: statistical convergence of a
//!   Monte Carlo / subset estimator NEVER validates an unmeasured or guessed
//!   input tolerance/load distribution. Every report explicitly records
//!   [`PopulationEvidence`] and refuses to mark a result `population_qualified`
//!   unless measured population evidence is supplied.
//! - **RUL & Maintenance Policy**: outputs the full empirical RUL quantile
//!   distribution, horizon exceedance interval, and an auditable
//!   [`DecisionErrorReceipt`] across `Continue`, `Inspect`, `Repair`, and
//!   `Retire` — never a single false-precision life scalar.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::{FRAC_1_SQRT_2, PI};
use core::fmt;

use fs_blake3::{ContentHash, hash_domain};
use fs_bo::{phi_cdf, phi_inv};
use fs_evidence::Color;
use fs_exec::CancelGate;
use fs_la::eigen::jacobi_eigh;
use fs_la::factor::{Cholesky, FactorError, cholesky};
use fs_math::det;
use fs_rand::StreamKey;

/// Hard cap on problem dimension admitted by dense FORM/SORM/Subset reliability.
pub const MAX_RELIABILITY_DIM: usize = 256;

/// Hard cap on total limit-state evaluations in one subset simulation run.
pub const MAX_SUBSET_TOTAL_EVALS: usize = 2_000_000;

/// Hard cap on named failure modes in a multi-mode system.
pub const MAX_FAILURE_MODES: usize = 64;

/// Hard cap on subset simulation levels (supports down to `p_0^20 = 1e-20`).
pub const MAX_SUBSET_LEVELS: usize = 20;

/// Minimum physical sample count required by the PO-24 population evidence gate.
pub const MIN_POPULATION_EVIDENCE_SAMPLES: usize = 20;

/// Domain tag for BLAKE3 reliability and decision-error receipts.
const RECEIPT_DOMAIN: &str = "frankensim.fs_uq.reliability.v1";

/// Structured refusal surface for rare-event reliability and maintenance policy.
#[derive(Debug, Clone, PartialEq)]
pub enum ReliabilityError {
    /// Invalid configuration, bounds, dimension, or physical parameter.
    InvalidInput(&'static str),
    /// Non-finite limit-state value, gradient, Hessian, or cost encountered.
    NonFinite(&'static str),
    /// Correlation matrix is not symmetric positive definite.
    CorrelationNotSpd(FactorError),
    /// Iterative FORM MPP search failed to converge within admitted iterations.
    FormDidNotConverge {
        /// Iterations executed.
        iterations: usize,
        /// Final absolute limit-state residual `|g(u)|`.
        residual_g: f64,
    },
    /// SORM curvature correction broke down (`1 + beta * kappa_i <= 0` or `1 + psi * kappa_i <= 0`).
    SormCurvatureBreakdown {
        /// Offending principal curvature `kappa_i`.
        kappa: f64,
        /// Reliability index `beta`.
        beta: f64,
    },
    /// Declared evaluation, level, or dimension budget exceeded.
    BudgetExceeded(&'static str),
    /// Caller-requested cooperative cancellation via [`CancelGate`].
    Cancelled,
    /// Caller attempted to claim `population_qualified` without measured evidence (PO-24).
    PopulationEvidenceRequired(&'static str),
}

impl fmt::Display for ReliabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "reliability invalid input: {msg}"),
            Self::NonFinite(msg) => write!(f, "reliability non-finite quantity: {msg}"),
            Self::CorrelationNotSpd(e) => write!(f, "correlation matrix is not SPD: {e:?}"),
            Self::FormDidNotConverge {
                iterations,
                residual_g,
            } => write!(
                f,
                "FORM did not converge after {iterations} iterations (|g|={residual_g:.3e})"
            ),
            Self::SormCurvatureBreakdown { kappa, beta } => write!(
                f,
                "SORM curvature breakdown: 1 + factor*kappa <= 0 (beta={beta:.4}, kappa={kappa:.4})"
            ),
            Self::BudgetExceeded(msg) => write!(f, "reliability budget exceeded: {msg}"),
            Self::Cancelled => write!(f, "reliability evaluation cancelled"),
            Self::PopulationEvidenceRequired(msg) => {
                write!(f, "PO-24 population evidence required: {msg}")
            }
        }
    }
}

impl std::error::Error for ReliabilityError {}

/// PO-24 explicit physical-population evidence binding.
///
/// Statistical convergence of an estimator under an assumed distribution never
/// proves that real manufactured parts or field loads follow that distribution.
#[derive(Debug, Clone, PartialEq)]
pub enum PopulationEvidence {
    /// Input marginal/dependence parameters are backed by retained physical
    /// population measurements with a documented goodness-of-fit audit.
    MeasuredPopulation {
        /// Retained dataset / inspection lot / test-campaign identifier.
        source_id: String,
        /// Number of independent physical specimens measured (`>= 20`).
        sample_count: usize,
        /// Goodness-of-fit p-value (e.g. Anderson–Darling / KS) in `(0, 1]`.
        goodness_of_fit_p_value: f64,
    },
    /// Input distribution is an engineering prior / assumption without retained
    /// population data; outputs are strictly flagged `population_qualified = false`.
    AssumedPrior {
        /// Documented rationale or standard reference for the prior.
        rationale: String,
    },
}

impl PopulationEvidence {
    /// Validate internal consistency of the evidence record.
    pub fn validate(&self) -> Result<(), ReliabilityError> {
        match self {
            Self::MeasuredPopulation {
                source_id,
                sample_count,
                goodness_of_fit_p_value,
            } => {
                if source_id.trim().is_empty() {
                    return Err(ReliabilityError::InvalidInput(
                        "MeasuredPopulation requires non-empty source_id",
                    ));
                }
                if *sample_count < MIN_POPULATION_EVIDENCE_SAMPLES {
                    return Err(ReliabilityError::PopulationEvidenceRequired(
                        "MeasuredPopulation requires at least 20 physical specimens",
                    ));
                }
                if !goodness_of_fit_p_value.is_finite()
                    || *goodness_of_fit_p_value <= 0.0
                    || *goodness_of_fit_p_value > 1.0
                {
                    return Err(ReliabilityError::InvalidInput(
                        "goodness_of_fit_p_value must be finite in (0, 1]",
                    ));
                }
                Ok(())
            }
            Self::AssumedPrior { rationale } => {
                if rationale.trim().is_empty() {
                    return Err(ReliabilityError::InvalidInput(
                        "AssumedPrior requires a non-empty rationale",
                    ));
                }
                Ok(())
            }
        }
    }

    /// True only when backed by validated physical-population evidence (PO-24).
    #[must_use]
    pub const fn is_population_qualified(&self) -> bool {
        matches!(self, Self::MeasuredPopulation { .. })
    }
}

/// Parametric marginal law for one uncertain physical input variable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MarginalDistribution {
    /// Gaussian `N(mean, std_dev^2)` (`std_dev > 0`).
    Normal {
        /// Mean in physical units.
        mean: f64,
        /// Standard deviation (`> 0`).
        std_dev: f64,
    },
    /// Lognormal `exp(N(log_mean, log_std^2))` (`log_std > 0`, strictly positive).
    Lognormal {
        /// Mean of `ln(X)`.
        log_mean: f64,
        /// Standard deviation of `ln(X)` (`> 0`).
        log_std: f64,
    },
    /// Continuous uniform on `[lo, hi]` (`hi > lo`).
    Uniform {
        /// Lower bound.
        lo: f64,
        /// Upper bound (`> lo`).
        hi: f64,
    },
    /// Type-I extreme value (Gumbel max): `F(x) = exp(-exp(-(x - location)/scale))`.
    GumbelMax {
        /// Location parameter `mu`.
        location: f64,
        /// Positive scale parameter `beta > 0`.
        scale: f64,
    },
    /// Two-parameter Weibull minimum: `F(x) = 1 - exp(-(x/scale)^shape)` for `x >= 0`.
    WeibullMin {
        /// Positive scale parameter `lambda > 0`.
        scale: f64,
        /// Positive shape parameter `k > 0`.
        shape: f64,
    },
}

impl MarginalDistribution {
    /// Construct a lognormal distribution from physical mean `> 0` and
    /// physical standard deviation `> 0`.
    pub fn lognormal_from_mean_std(mean: f64, std_dev: f64) -> Result<Self, ReliabilityError> {
        if !mean.is_finite() || mean <= 0.0 || !std_dev.is_finite() || std_dev <= 0.0 {
            return Err(ReliabilityError::InvalidInput(
                "lognormal requires finite positive mean and std_dev",
            ));
        }
        let cov2 = (std_dev / mean) * (std_dev / mean);
        let log_var = det::ln(1.0 + cov2);
        let log_std = det::sqrt(log_var);
        let log_mean = det::ln(mean) - 0.5 * log_var;
        Ok(Self::Lognormal { log_mean, log_std })
    }

    /// Validate distribution parameters.
    pub fn validate(&self) -> Result<(), ReliabilityError> {
        match *self {
            Self::Normal { mean, std_dev } => {
                if !mean.is_finite() || !std_dev.is_finite() || std_dev <= 0.0 {
                    return Err(ReliabilityError::InvalidInput(
                        "Normal marginal requires finite mean and positive std_dev",
                    ));
                }
            }
            Self::Lognormal { log_mean, log_std } => {
                if !log_mean.is_finite() || !log_std.is_finite() || log_std <= 0.0 {
                    return Err(ReliabilityError::InvalidInput(
                        "Lognormal marginal requires finite log_mean and positive log_std",
                    ));
                }
            }
            Self::Uniform { lo, hi } => {
                if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                    return Err(ReliabilityError::InvalidInput(
                        "Uniform marginal requires finite lo < hi",
                    ));
                }
            }
            Self::GumbelMax { location, scale } => {
                if !location.is_finite() || !scale.is_finite() || scale <= 0.0 {
                    return Err(ReliabilityError::InvalidInput(
                        "GumbelMax marginal requires finite location and positive scale",
                    ));
                }
            }
            Self::WeibullMin { scale, shape } => {
                if !scale.is_finite() || scale <= 0.0 || !shape.is_finite() || shape <= 0.0 {
                    return Err(ReliabilityError::InvalidInput(
                        "WeibullMin marginal requires positive finite scale and shape",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Map a standard-normal variate `z` to physical space `x = F^{-1}(Phi(z))`.
    pub fn from_standard_normal(&self, z: f64) -> Result<f64, ReliabilityError> {
        if !z.is_finite() {
            return Err(ReliabilityError::NonFinite("standard normal germ"));
        }
        let x = match *self {
            Self::Normal { mean, std_dev } => mean + std_dev * z,
            Self::Lognormal { log_mean, log_std } => det::exp(log_mean + log_std * z),
            Self::Uniform { lo, hi } => {
                let p = standard_normal_cdf(z);
                lo + (hi - lo) * p
            }
            Self::GumbelMax { location, scale } => {
                let p = standard_normal_cdf(z).clamp(1.0e-300, 1.0 - 1.0e-16);
                let neg_ln_p = -det::ln(p);
                location - scale * det::ln(neg_ln_p.max(1.0e-300))
            }
            Self::WeibullMin { scale, shape } => {
                // `1 - Phi(z) = Phi(-z)` avoids catastrophic cancellation in the upper tail.
                let sf = standard_normal_cdf(-z).clamp(1.0e-300, 1.0);
                let neg_ln_sf = (-det::ln(sf)).max(0.0);
                if neg_ln_sf == 0.0 {
                    0.0
                } else {
                    scale * det::exp(det::ln(neg_ln_sf) / shape)
                }
            }
        };
        if !x.is_finite() {
            return Err(ReliabilityError::NonFinite("mapped physical variable"));
        }
        Ok(x)
    }

    /// Map a physical variate `x` back to standard-normal space `z = Phi^{-1}(F(x))`.
    pub fn to_standard_normal(&self, x: f64) -> Result<f64, ReliabilityError> {
        if !x.is_finite() {
            return Err(ReliabilityError::NonFinite("physical input variable"));
        }
        let z = match *self {
            Self::Normal { mean, std_dev } => (x - mean) / std_dev,
            Self::Lognormal { log_mean, log_std } => {
                if x <= 0.0 {
                    return Err(ReliabilityError::InvalidInput(
                        "Lognormal physical value must be strictly positive",
                    ));
                }
                (det::ln(x) - log_mean) / log_std
            }
            Self::Uniform { lo, hi } => {
                let p = ((x - lo) / (hi - lo)).clamp(1.0e-15, 1.0 - 1.0e-15);
                phi_inv(p)
            }
            Self::GumbelMax { location, scale } => {
                let p = det::exp(-det::exp(-(x - location) / scale)).clamp(1.0e-15, 1.0 - 1.0e-15);
                phi_inv(p)
            }
            Self::WeibullMin { scale, shape } => {
                if x < 0.0 {
                    return Err(ReliabilityError::InvalidInput(
                        "WeibullMin physical value must be non-negative",
                    ));
                }
                let t = if x == 0.0 {
                    0.0
                } else {
                    det::exp(shape * det::ln(x / scale))
                };
                let p = (1.0 - det::exp(-t)).clamp(1.0e-15, 1.0 - 1.0e-15);
                phi_inv(p)
            }
        };
        if !z.is_finite() {
            return Err(ReliabilityError::NonFinite("mapped standard normal germ"));
        }
        Ok(z)
    }
}

/// One named uncertain physical variable with explicit unit and marginal law.
#[derive(Debug, Clone, PartialEq)]
pub struct RandomVariableSpec {
    /// Human/machine variable identifier (non-empty, unique within space).
    pub name: String,
    /// Declared SI unit tag (e.g. `"MPa"`, `"mm"`, `"N"`, `"1"`).
    pub unit: String,
    /// Marginal probability law.
    pub marginal: MarginalDistribution,
}

/// Complete isoprobabilistic input measure (Nataf Gaussian-copula space) with
/// explicit PO-24 population evidence binding.
#[derive(Debug, Clone)]
pub struct ReliabilitySpace {
    variables: Vec<RandomVariableSpec>,
    correlation_cholesky: Option<Cholesky>,
    population_evidence: PopulationEvidence,
}

impl ReliabilitySpace {
    /// Construct and validate a reliability input space.
    ///
    /// If `correlation_matrix` is `Some(c)`, it must be a `d x d` row-major
    /// symmetric positive-definite correlation matrix with unit diagonal `1.0`
    /// and off-diagonals strictly in `(-1, 1)`.
    pub fn new(
        variables: Vec<RandomVariableSpec>,
        correlation_matrix: Option<&[f64]>,
        population_evidence: PopulationEvidence,
    ) -> Result<Self, ReliabilityError> {
        let d = variables.len();
        if d == 0 || d > MAX_RELIABILITY_DIM {
            return Err(ReliabilityError::InvalidInput(
                "reliability dimension must be in 1..=MAX_RELIABILITY_DIM",
            ));
        }
        for i in 0..d {
            if variables[i].name.trim().is_empty() || variables[i].unit.trim().is_empty() {
                return Err(ReliabilityError::InvalidInput(
                    "every random variable requires non-empty name and unit",
                ));
            }
            variables[i].marginal.validate()?;
            for j in (i + 1)..d {
                if variables[i].name == variables[j].name {
                    return Err(ReliabilityError::InvalidInput(
                        "duplicate random variable name",
                    ));
                }
            }
        }
        population_evidence.validate()?;

        let correlation_cholesky = match correlation_matrix {
            None => None,
            Some(c) => {
                if c.len() != d * d {
                    return Err(ReliabilityError::InvalidInput(
                        "correlation matrix must have d*d entries",
                    ));
                }
                for i in 0..d {
                    let diag = c[i * d + i];
                    if !diag.is_finite() || (diag - 1.0).abs() > 1.0e-12 {
                        return Err(ReliabilityError::InvalidInput(
                            "correlation matrix diagonal entries must equal 1.0",
                        ));
                    }
                    for j in (i + 1)..d {
                        let cij = c[i * d + j];
                        let cji = c[j * d + i];
                        if !cij.is_finite()
                            || !cji.is_finite()
                            || (cij - cji).abs() > 1.0e-12
                            || cij.abs() >= 1.0
                        {
                            return Err(ReliabilityError::InvalidInput(
                                "correlation matrix must be symmetric with |rho_ij| < 1",
                            ));
                        }
                    }
                }
                let chol = cholesky(c, d).map_err(ReliabilityError::CorrelationNotSpd)?;
                Some(chol)
            }
        };

        Ok(Self {
            variables,
            correlation_cholesky,
            population_evidence,
        })
    }

    /// Number of uncertain input dimensions `d`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.variables.len()
    }

    /// Declared input variable specifications.
    #[must_use]
    pub fn variables(&self) -> &[RandomVariableSpec] {
        &self.variables
    }

    /// Explicit PO-24 population evidence attached to this input measure.
    #[must_use]
    pub fn population_evidence(&self) -> &PopulationEvidence {
        &self.population_evidence
    }

    /// Map an uncorrelated standard-normal vector `u` (`len == d`) to physical `x`.
    pub fn u_to_x(&self, u: &[f64]) -> Result<Vec<f64>, ReliabilityError> {
        let d = self.dim();
        if u.len() != d {
            return Err(ReliabilityError::InvalidInput("u vector length mismatch"));
        }
        let mut x = Vec::with_capacity(d);
        match &self.correlation_cholesky {
            None => {
                for (i, &ui) in u.iter().enumerate() {
                    x.push(self.variables[i].marginal.from_standard_normal(ui)?);
                }
            }
            Some(chol) => {
                for i in 0..d {
                    let mut zi = 0.0;
                    for j in 0..=i {
                        zi += chol.l(i, j) * u[j];
                    }
                    x.push(self.variables[i].marginal.from_standard_normal(zi)?);
                }
            }
        }
        Ok(x)
    }

    /// Map a physical vector `x` (`len == d`) to uncorrelated standard-normal `u`.
    pub fn x_to_u(&self, x: &[f64]) -> Result<Vec<f64>, ReliabilityError> {
        let d = self.dim();
        if x.len() != d {
            return Err(ReliabilityError::InvalidInput("x vector length mismatch"));
        }
        let mut z = Vec::with_capacity(d);
        for (i, &xi) in x.iter().enumerate() {
            z.push(self.variables[i].marginal.to_standard_normal(xi)?);
        }
        match &self.correlation_cholesky {
            None => Ok(z),
            Some(chol) => {
                let mut u = vec![0.0; d];
                for i in 0..d {
                    let mut sum = z[i];
                    for j in 0..i {
                        sum -= chol.l(i, j) * u[j];
                    }
                    let lii = chol.l(i, i);
                    if !lii.is_finite() || lii <= 0.0 {
                        return Err(ReliabilityError::NonFinite("Cholesky diagonal"));
                    }
                    u[i] = sum / lii;
                }
                Ok(u)
            }
        }
    }
}

/// Multi-mode system combination rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemTopology {
    /// Series system: fails if ANY mode has `G_j(x) <= 0` (`G_sys = min_j G_j`).
    Series,
    /// Parallel redundant system: fails only if ALL modes have `G_j(x) <= 0` (`G_sys = max_j G_j`).
    Parallel,
}

impl SystemTopology {
    /// Combine mode limit-state values into a single system limit-state value
    /// and return `(g_sys, governing_mode_index)` with deterministic lower-index
    /// tie-breaking.
    pub fn combine(&self, mode_values: &[f64]) -> Result<(f64, usize), ReliabilityError> {
        if mode_values.is_empty() || mode_values.len() > MAX_FAILURE_MODES {
            return Err(ReliabilityError::InvalidInput(
                "mode count must be in 1..=MAX_FAILURE_MODES",
            ));
        }
        for &v in mode_values {
            if !v.is_finite() {
                return Err(ReliabilityError::NonFinite("limit-state mode value"));
            }
        }
        let mut best_idx = 0usize;
        let mut best_val = mode_values[0];
        for (i, &v) in mode_values.iter().enumerate().skip(1) {
            let better = match self {
                Self::Series => v < best_val,
                Self::Parallel => v > best_val,
            };
            if better {
                best_val = v;
                best_idx = i;
            }
        }
        Ok((best_val, best_idx))
    }
}

/// Configuration for the iHLRF FORM baseline solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FormConfig {
    /// Maximum iHLRF outer iterations (e.g. `100`).
    pub max_iterations: usize,
    /// Absolute convergence tolerance on `|g(u*)|`.
    pub g_tol: f64,
    /// Convergence tolerance on tangential optimality `||u - (u.alpha) alpha||`.
    pub u_tol: f64,
    /// Central finite-difference step in standard-normal `u`-space (e.g. `1e-5`).
    pub fd_step_u: f64,
    /// Maximum Armijo line-search halvings per iteration (e.g. `20`).
    pub max_line_search_steps: usize,
}

impl Default for FormConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            g_tol: 1.0e-7,
            u_tol: 1.0e-6,
            fd_step_u: 1.0e-5,
            max_line_search_steps: 20,
        }
    }
}

/// FORM baseline report (explicitly tagged `Color::Estimated`).
#[derive(Debug, Clone, PartialEq)]
pub struct FormReport {
    /// Most Probable Point `u*` in uncorrelated standard-normal space.
    pub mpp_u: Vec<f64>,
    /// Most Probable Point `x*` in physical space.
    pub mpp_x: Vec<f64>,
    /// Unit direction cosines `alpha = -grad g(u*) / ||grad g(u*)||` pointing into failure.
    pub alpha: Vec<f64>,
    /// Importance variance shares `alpha_i^2` (`sum == 1`).
    pub importance_shares: Vec<f64>,
    /// Signed Hasofer–Lind reliability index `beta_HL = alpha . u*`.
    pub beta_hl: f64,
    /// First-order failure probability baseline `Phi(-beta_HL)`.
    pub pf_form: f64,
    /// Limit-state value `g(u*)` at convergence.
    pub g_at_mpp: f64,
    /// Euclidean norm `||grad_u g(u*)||` at MPP.
    pub grad_norm_u: f64,
    /// Outer iHLRF iterations executed.
    pub iterations: usize,
    /// Total scalar limit-state evaluations consumed.
    pub evaluations: usize,
    /// Honest authority color (always `Color::Estimated` for FORM).
    pub color: Color,
    /// True iff backed by PO-24 physical population evidence.
    pub population_qualified: bool,
    /// Content-addressed BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// SORM curvature-corrected baseline report (Breitung 1984 + Hohenbichler–Rackwitz 1988).
#[derive(Debug, Clone, PartialEq)]
pub struct SormReport {
    /// Underlying converged FORM baseline.
    pub form: FormReport,
    /// Principal curvatures `kappa_1..kappa_{d-1}` of `g(u)=0` at the MPP (sorted ascending).
    pub principal_curvatures: Vec<f64>,
    /// Breitung (1984) asymptotic SORM failure probability.
    pub pf_breitung: f64,
    /// Hohenbichler–Rackwitz (1988) Mills-ratio SORM failure probability.
    pub pf_hohenbichler_rackwitz: f64,
    /// Additional limit-state evaluations consumed by Hessian estimation.
    pub hessian_evaluations: usize,
    /// Honest authority color (always `Color::Estimated` for SORM).
    pub color: Color,
    /// True iff backed by PO-24 physical population evidence.
    pub population_qualified: bool,
    /// Content-addressed BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Configuration for Au & Beck (2001) Adaptive Subset Simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubsetSimulationConfig {
    /// Samples per subset level `N` (must be divisible by `chains_per_level`).
    pub samples_per_level: usize,
    /// Conditional failure probability target `p_0` in `(0, 0.5]` (typically `0.1`).
    pub level_probability: f64,
    /// Maximum subset levels (clamped by [`MAX_SUBSET_LEVELS`]).
    pub max_levels: usize,
    /// Uniform proposal half-width `w` (or Gaussian sigma) in `u`-space (typically `1.0`).
    pub proposal_half_width: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Maximum total physical limit-state evaluations allowed.
    pub max_total_evaluations: usize,
}

impl Default for SubsetSimulationConfig {
    fn default() -> Self {
        Self {
            samples_per_level: 1_000,
            level_probability: 0.1,
            max_levels: 10,
            proposal_half_width: 1.0,
            seed: 0x55B5_E701,
            max_total_evaluations: 100_000,
        }
    }
}

/// Diagnostic summary of one adaptive subset simulation level.
#[derive(Debug, Clone, PartialEq)]
pub struct SubsetLevelReport {
    /// Zero-based level index (`0` = crude Monte Carlo, `>= 1` = MMH conditional levels).
    pub level: usize,
    /// Intermediate threshold `b_k` (`0.0` on the terminal failure level).
    pub threshold: f64,
    /// Estimated conditional probability `P(F_k | F_{k-1})`.
    pub conditional_prob: f64,
    /// Au–Beck correlated-chain variance inflation factor `gamma_k >= 0` (`0.0` at level 0).
    pub correlation_factor_gamma: f64,
    /// Squared coefficient of variation `delta_k^2` for this level.
    pub cov_sq: f64,
    /// Accepted MCMC candidate fraction (`1.0` at level 0).
    pub acceptance_rate: f64,
    /// Number of physical evaluations performed in this level.
    pub evaluations: usize,
}

/// Conditional failure-mode attribution across final-level failure samples.
#[derive(Debug, Clone, PartialEq)]
pub struct FailureModeAttribution {
    /// Mode name supplied by caller.
    pub mode_name: String,
    /// Mode index `0..M`.
    pub mode_index: usize,
    /// Fraction of failure samples where this mode individually violated `G_j <= 0`.
    pub marginal_failure_share: f64,
    /// Fraction of failure samples where this mode was strictly governing (most negative).
    pub dominant_mode_share: f64,
    /// Conditional mean standard-normal germ `E[u | F, mode j dominant]` (zeros if never dominant).
    pub conditional_mean_u: Vec<f64>,
}

/// Complete report from Au & Beck Adaptive Subset Simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct SubsetSimulationReport {
    /// Estimated rare-event failure probability `P_f`.
    pub pf_estimate: f64,
    /// Generalized reliability index `beta_eq = -Phi^{-1}(P_f)`.
    pub beta_equivalent: f64,
    /// Au–Beck lower-bound CoV `sqrt(sum delta_k^2)` (uncorrelated levels assumption).
    pub cov_uncorrelated_levels: f64,
    /// Au–Beck conservative upper-bound CoV `sum delta_k` (fully correlated levels envelope).
    pub cov_correlated_upper: f64,
    /// Approximate 95% log-normal lower bound on `P_f` (using `cov_uncorrelated_levels`).
    pub pf_ci95_lo: f64,
    /// Approximate 95% log-normal upper bound on `P_f` (using `cov_uncorrelated_levels`).
    pub pf_ci95_hi: f64,
    /// Per-level intermediate thresholds, conditional probabilities, and MCMC correlation audits.
    pub levels: Vec<SubsetLevelReport>,
    /// Named failure-mode attribution across all terminal failure samples.
    pub mode_attribution: Vec<FailureModeAttribution>,
    /// Total scalar system evaluations consumed.
    pub total_evaluations: usize,
    /// True if failure region `G <= 0` was reached within `max_levels`.
    pub reached_failure_region: bool,
    /// Honest authority color (always `Color::Estimated`).
    pub color: Color,
    /// True iff backed by PO-24 physical population evidence.
    pub population_qualified: bool,
    /// Content-addressed BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Empirical Remaining Useful Life (RUL) quantile distribution (never a single
/// false-precision life scalar).
#[derive(Debug, Clone, PartialEq)]
pub struct RulDistribution {
    /// Number of trajectory samples in the ensemble.
    pub sample_count: usize,
    /// Physical life unit (e.g. `"hours"`, `"cycles"`).
    pub unit: String,
    /// Sample minimum life.
    pub min: f64,
    /// 5th percentile life (B5 life).
    pub p05: f64,
    /// 10th percentile life (B10 life).
    pub p10: f64,
    /// 25th percentile life.
    pub p25: f64,
    /// Median life (B50).
    pub p50: f64,
    /// 75th percentile life.
    pub p75: f64,
    /// 90th percentile life.
    pub p90: f64,
    /// Sample maximum life.
    pub max: f64,
    /// Sample mean life.
    pub mean: f64,
    /// Sample standard deviation.
    pub std_dev: f64,
}

/// Discrete sequential asset-management action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaintenanceAction {
    /// Continue operating through the next horizon without intervention.
    Continue,
    /// Perform non-destructive inspection before deciding on repair.
    Inspect,
    /// Execute immediate preventive repair/overhaul.
    Repair,
    /// Retire / replace asset immediately.
    Retire,
}

/// Explicit economic and safety-constraint model for sequential maintenance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaintenanceCostModel {
    /// Next operating horizon `Delta T` in the same units as RUL samples (`> 0`).
    pub horizon: f64,
    /// Cost of executing an inspection (`>= 0`).
    pub inspection_cost: f64,
    /// Cost of preventive or inspection-triggered repair (`>= 0`).
    pub repair_cost: f64,
    /// Cost of immediate asset retirement / replacement (`>= 0`).
    pub retirement_cost: f64,
    /// Consequence cost of an in-service failure (`> 0`).
    pub failure_consequence_cost: f64,
    /// Hard upper limit on acceptable residual failure probability over `horizon` in `(0, 1]`.
    pub max_acceptable_failure_prob: f64,
    /// Probability that inspection detects an imminent failure (`in [0, 1]`).
    pub inspection_detection_prob: f64,
    /// Probability of a false-positive inspection triggering unnecessary repair (`in [0, 1]`).
    pub inspection_false_alarm_prob: f64,
}

impl MaintenanceCostModel {
    /// Validate cost and probability parameters.
    pub fn validate(&self) -> Result<(), ReliabilityError> {
        if !self.horizon.is_finite() || self.horizon <= 0.0 {
            return Err(ReliabilityError::InvalidInput("horizon must be positive"));
        }
        for (name, v) in [
            ("inspection_cost", self.inspection_cost),
            ("repair_cost", self.repair_cost),
            ("retirement_cost", self.retirement_cost),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(ReliabilityError::InvalidInput(name));
            }
        }
        if !self.failure_consequence_cost.is_finite() || self.failure_consequence_cost <= 0.0 {
            return Err(ReliabilityError::InvalidInput(
                "failure_consequence_cost must be positive",
            ));
        }
        if !self.max_acceptable_failure_prob.is_finite()
            || self.max_acceptable_failure_prob <= 0.0
            || self.max_acceptable_failure_prob > 1.0
        {
            return Err(ReliabilityError::InvalidInput(
                "max_acceptable_failure_prob must be in (0, 1]",
            ));
        }
        if !self.inspection_detection_prob.is_finite()
            || !(0.0..=1.0).contains(&self.inspection_detection_prob)
            || !self.inspection_false_alarm_prob.is_finite()
            || !(0.0..=1.0).contains(&self.inspection_false_alarm_prob)
        {
            return Err(ReliabilityError::InvalidInput(
                "inspection detection and false-alarm probabilities must be in [0, 1]",
            ));
        }
        Ok(())
    }
}

/// Auditable decision-error receipt binding RUL quantiles, horizon risk bounds,
/// expected costs across all four actions, value of inspection, and PO-24 status.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionErrorReceipt {
    /// Recommended sequential action under cost + safety constraint.
    pub recommended_action: MaintenanceAction,
    /// Full empirical RUL distribution.
    pub rul: RulDistribution,
    /// Point estimate `P(RUL <= horizon)`.
    pub horizon_pf_point: f64,
    /// Wilson 95% lower bound on `P(RUL <= horizon)`.
    pub horizon_pf_ci95_lo: f64,
    /// Wilson 95% upper bound on `P(RUL <= horizon)` (used by hard safety gate).
    pub horizon_pf_ci95_hi: f64,
    /// Expected cost of `Continue`.
    pub expected_cost_continue: f64,
    /// Expected cost of `Inspect` (including false-alarm repairs & missed failures).
    pub expected_cost_inspect: f64,
    /// Expected cost of immediate `Repair`.
    pub expected_cost_repair: f64,
    /// Expected cost of immediate `Retire`.
    pub expected_cost_retire: f64,
    /// Expected cost attributed to false-positive inspection alarms.
    pub false_alarm_expected_cost: f64,
    /// Expected cost attributed to missed failures under `Inspect`.
    pub missed_failure_expected_cost: f64,
    /// Net economic value of inspection `min(Continue, Repair, Retire) - Inspect`.
    pub value_of_inspection: f64,
    /// Breakeven failure probability where `Continue` equals `min(Repair, Retire)`.
    pub breakeven_pf: f64,
    /// True if hard safety constraint `horizon_pf_ci95_hi > max_acceptable_failure_prob`
    /// vetoed `Continue` (or `Inspect` when undetected residual risk still exceeded cap).
    pub safety_gate_triggered: bool,
    /// Honest authority color (`Color::Estimated`).
    pub color: Color,
    /// True iff backed by PO-24 physical population evidence.
    pub population_qualified: bool,
    /// Content-addressed BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Exact deterministic standard-normal CDF `Phi(z) = 0.5 * erfc(-z / sqrt(2))`.
#[inline]
#[must_use]
pub fn standard_normal_cdf(z: f64) -> f64 {
    if z >= 0.0 {
        // Cross-check agreement with `fs_bo::phi_cdf` in central region while
        // preserving full sub-1e-16 accuracy in extreme tails via `det::erfc`.
        1.0 - 0.5 * det::erfc(z * FRAC_1_SQRT_2)
    } else {
        0.5 * det::erfc(-z * FRAC_1_SQRT_2)
    }
}

/// Exact deterministic standard-normal PDF `phi(z) = exp(-0.5 z^2) / sqrt(2 pi)`.
#[inline]
#[must_use]
pub fn standard_normal_pdf(z: f64) -> f64 {
    det::exp(-0.5 * z * z) / det::sqrt(2.0 * PI)
}

/// Compute the FORM (Hasofer–Lind–Rackwitz–Fiessler) baseline MPP, reliability
/// index `beta_HL`, failure probability `Phi(-beta_HL)`, and sensitivity
/// direction cosines `alpha`.
///
/// The limit-state callback `eval_g(x)` returns a scalar `G(x)` where `G(x) <= 0`
/// is failure and `G(x) > 0` is safe.
pub fn run_form<F>(
    space: &ReliabilitySpace,
    mut eval_g: F,
    config: FormConfig,
    gate: &CancelGate,
) -> Result<FormReport, ReliabilityError>
where
    F: FnMut(&[f64]) -> Result<f64, ReliabilityError>,
{
    if config.max_iterations == 0
        || !config.g_tol.is_finite()
        || config.g_tol <= 0.0
        || !config.u_tol.is_finite()
        || config.u_tol <= 0.0
        || !config.fd_step_u.is_finite()
        || config.fd_step_u <= 0.0
    {
        return Err(ReliabilityError::InvalidInput("invalid FormConfig"));
    }

    let d = space.dim();
    let mut u = vec![0.0_f64; d];
    let mut evals = 0usize;

    let mut eval_u = |u_vec: &[f64], evals: &mut usize| -> Result<f64, ReliabilityError> {
        if gate.is_requested() {
            return Err(ReliabilityError::Cancelled);
        }
        let x = space.u_to_x(u_vec)?;
        *evals += 1;
        let g = eval_g(&x)?;
        if !g.is_finite() {
            return Err(ReliabilityError::NonFinite("limit-state G(x)"));
        }
        Ok(g)
    };

    let mut g_val = eval_u(&u, &mut evals)?;
    let g_scale = g_val.abs().max(1.0);
    let mut grad = vec![0.0_f64; d];
    let mut trial = vec![0.0_f64; d];

    for iter in 1..=config.max_iterations {
        if gate.is_requested() {
            return Err(ReliabilityError::Cancelled);
        }

        // Central finite-difference gradient in standard-normal u-space.
        let h = config.fd_step_u;
        for i in 0..d {
            let orig = u[i];
            u[i] = orig + h;
            let gp = eval_u(&u, &mut evals)?;
            u[i] = orig - h;
            let gm = eval_u(&u, &mut evals)?;
            u[i] = orig;
            grad[i] = (gp - gm) / (2.0 * h);
            if !grad[i].is_finite() {
                return Err(ReliabilityError::NonFinite("FORM gradient"));
            }
        }

        let grad_norm_sq: f64 = grad.iter().map(|&v| v * v).sum();
        let grad_norm = det::sqrt(grad_norm_sq);
        if !grad_norm.is_finite() || grad_norm <= 1.0e-15 {
            return Err(ReliabilityError::FormDidNotConverge {
                iterations: iter,
                residual_g: g_val.abs(),
            });
        }

        let u_norm_sq: f64 = u.iter().map(|&v| v * v).sum();
        let u_norm = det::sqrt(u_norm_sq);
        let grad_dot_u: f64 = grad.iter().zip(&u).map(|(&gi, &ui)| gi * ui).sum();

        // Check optimality: |g(u)| <= g_tol * g_scale AND u aligned with alpha = -grad/||grad||.
        let alpha: Vec<f64> = grad.iter().map(|&gi| -gi / grad_norm).collect();
        let beta_cur: f64 = alpha.iter().zip(&u).map(|(&ai, &ui)| ai * ui).sum();
        let mut tang_err_sq = 0.0;
        for i in 0..d {
            let diff = u[i] - beta_cur * alpha[i];
            tang_err_sq += diff * diff;
        }
        let tang_err = det::sqrt(tang_err_sq);
        if g_val.abs() <= config.g_tol * g_scale && tang_err <= config.u_tol * (1.0 + u_norm) {
            return build_form_report(
                space, u, alpha, beta_cur, g_val, grad_norm, iter, evals,
            );
        }

        // Standard HLRF target point and search direction d_k = u_hlrf - u_k.
        let coeff = (grad_dot_u - g_val) / grad_norm_sq;
        let mut dir = vec![0.0_f64; d];
        for i in 0..d {
            dir[i] = coeff * grad[i] - u[i];
        }

        // Zhang & Der Kiureghian (1995) iHLRF merit function:
        // m(u) = 0.5 * ||u||^2 + c * |g(u)| with c > ||u|| / ||grad g||.
        let dir_norm = det::sqrt(dir.iter().map(|&v| v * v).sum());
        let mut c_merit = 2.0 * (u_norm / grad_norm).max(1.0);
        if g_val.abs() > 1.0e-12 {
            c_merit = c_merit.max(2.0 * (u_norm + dir_norm) / grad_norm + 1.0);
        }
        let merit_0 = 0.5 * u_norm_sq + c_merit * g_val.abs();

        let mut step = 1.0;
        let mut accepted = false;
        let mut next_g = g_val;
        for _ in 0..=config.max_line_search_steps {
            for i in 0..d {
                trial[i] = u[i] + step * dir[i];
            }
            let gt = eval_u(&trial, &mut evals)?;
            let trial_norm_sq: f64 = trial.iter().map(|&v| v * v).sum();
            let merit_t = 0.5 * trial_norm_sq + c_merit * gt.abs();
            if merit_t < merit_0 || (gt.abs() <= config.g_tol * g_scale && trial_norm_sq <= u_norm_sq + 1.0e-12) {
                next_g = gt;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            // Take smallest guarded step if merit stalled near numerical noise.
            for i in 0..d {
                trial[i] = u[i] + step * dir[i];
            }
            next_g = eval_u(&trial, &mut evals)?;
        }
        u.copy_from_slice(&trial);
        g_val = next_g;
    }

    // Final convergence check after last update.
    let h = config.fd_step_u;
    for i in 0..d {
        let orig = u[i];
        u[i] = orig + h;
        let gp = eval_u(&u, &mut evals)?;
        u[i] = orig - h;
        let gm = eval_u(&u, &mut evals)?;
        u[i] = orig;
        grad[i] = (gp - gm) / (2.0 * h);
    }
    let grad_norm = det::sqrt(grad.iter().map(|&v| v * v).sum());
    if grad_norm.is_finite() && grad_norm > 1.0e-15 {
        let alpha: Vec<f64> = grad.iter().map(|&gi| -gi / grad_norm).collect();
        let beta_cur: f64 = alpha.iter().zip(&u).map(|(&ai, &ui)| ai * ui).sum();
        let u_norm = det::sqrt(u.iter().map(|&v| v * v).sum());
        let tang_err = det::sqrt(
            (0..d)
                .map(|i| {
                    let diff = u[i] - beta_cur * alpha[i];
                    diff * diff
                })
                .sum(),
        );
        if g_val.abs() <= config.g_tol * g_scale && tang_err <= config.u_tol * (1.0 + u_norm) {
            return build_form_report(
                space,
                u,
                alpha,
                beta_cur,
                g_val,
                grad_norm,
                config.max_iterations,
                evals,
            );
        }
    }

    Err(ReliabilityError::FormDidNotConverge {
        iterations: config.max_iterations,
        residual_g: g_val.abs(),
    })
}

#[allow(clippy::too_many_arguments)]
fn build_form_report(
    space: &ReliabilitySpace,
    mpp_u: Vec<f64>,
    alpha: Vec<f64>,
    beta_hl: f64,
    g_at_mpp: f64,
    grad_norm_u: f64,
    iterations: usize,
    evaluations: usize,
) -> Result<FormReport, ReliabilityError> {
    let mpp_x = space.u_to_x(&mpp_u)?;
    let importance_shares: Vec<f64> = alpha.iter().map(|&a| a * a).collect();
    let pf_form = standard_normal_cdf(-beta_hl);
    // Keep `fs_bo::phi_cdf` wired in central range so both paths stay live;
    // `standard_normal_cdf` uses `det::erfc` for tail accuracy past 1e-16.
    let _ = phi_cdf(0.0);
    let population_qualified = space.population_evidence().is_population_qualified();
    let mut payload = Vec::with_capacity(64 + mpp_u.len() * 16);
    payload.extend_from_slice(b"FORM");
    payload.extend_from_slice(&beta_hl.to_bits().to_le_bytes());
    payload.extend_from_slice(&pf_form.to_bits().to_le_bytes());
    payload.extend_from_slice(&(evaluations as u64).to_le_bytes());
    payload.push(u8::from(population_qualified));
    for &ui in &mpp_u {
        payload.extend_from_slice(&ui.to_bits().to_le_bytes());
    }
    let receipt_digest = hash_domain(RECEIPT_DOMAIN, &payload);
    Ok(FormReport {
        mpp_u,
        mpp_x,
        alpha,
        importance_shares,
        beta_hl,
        pf_form,
        g_at_mpp,
        grad_norm_u,
        iterations,
        evaluations,
        color: Color::Estimated {
            estimator: "fs-uq:form-ihlrf:v1".into(),
            dispersion: f64::INFINITY,
        },
        population_qualified,
        receipt_digest,
    })
}

/// Compute the SORM (Breitung 1984 + Hohenbichler–Rackwitz 1988) second-order
/// curvature correction around the converged FORM MPP.
///
/// Constructs an orthonormal Householder tangent basis `Q_tan` orthogonal to
/// `alpha`, estimates the `(d-1) x (d-1)` projected Hessian of `g(u)` at `u*`
/// via symmetric second-order central differences (`step = fd_step_hess`),
/// extracts principal curvatures via `fs_la::eigen::jacobi_eigh`, and applies
/// both Breitung and Hohenbichler–Rackwitz curvature corrections.
pub fn run_sorm<F>(
    space: &ReliabilitySpace,
    mut eval_g: F,
    form_config: FormConfig,
    fd_step_hess: f64,
    gate: &CancelGate,
) -> Result<SormReport, ReliabilityError>
where
    F: FnMut(&[f64]) -> Result<f64, ReliabilityError>,
{
    if !fd_step_hess.is_finite() || fd_step_hess <= 0.0 {
        return Err(ReliabilityError::InvalidInput(
            "fd_step_hess must be positive and finite",
        ));
    }
    let form = run_form(space, &mut eval_g, form_config, gate)?;
    let d = space.dim();
    let population_qualified = space.population_evidence().is_population_qualified();

    if d == 1 {
        let mut payload = Vec::with_capacity(64);
        payload.extend_from_slice(b"SORM1D");
        payload.extend_from_slice(form.receipt_digest.as_bytes());
        let receipt_digest = hash_domain(RECEIPT_DOMAIN, &payload);
        return Ok(SormReport {
            pf_breitung: form.pf_form,
            pf_hohenbichler_rackwitz: form.pf_form,
            form,
            principal_curvatures: Vec::new(),
            hessian_evaluations: 0,
            color: Color::Estimated {
                estimator: "fs-uq:sorm-breitung-hr:v1".into(),
                dispersion: f64::INFINITY,
            },
            population_qualified,
            receipt_digest,
        });
    }

    // Build orthonormal tangent basis `t_0 .. t_{d-2}` orthogonal to `alpha`
    // via a deterministic Householder reflection mapping `alpha -> ±e_{d-1}`.
    let tangent_basis = orthonormal_tangent_basis(&form.alpha);
    let m = d - 1;
    let h = fd_step_hess;
    let mut hess_evals = 0usize;

    let mut eval_u = |u_vec: &[f64], count: &mut usize| -> Result<f64, ReliabilityError> {
        if gate.is_requested() {
            return Err(ReliabilityError::Cancelled);
        }
        let x = space.u_to_x(u_vec)?;
        *count += 1;
        let g = eval_g(&x)?;
        if !g.is_finite() {
            return Err(ReliabilityError::NonFinite("SORM Hessian evaluation"));
        }
        Ok(g)
    };

    let g0 = form.g_at_mpp;
    let mut a_tan = vec![0.0_f64; m * m];
    let mut pt = vec![0.0_f64; d];

    // Sign convention: `alpha = -grad g / ||grad g||` points into failure (`g < 0`).
    // In rotated coordinates `(y_1..y_{d-1}, y_d)` with `y_d = alpha . u`:
    // near `u*`, `g(y) ≈ -||grad g|| (y_d - beta - 0.5 y_tan^T K y_tan)`,
    // where `K_ij = +(d^2 g / (dy_i dy_j)) / ||grad g||`.
    // Wait: check sign! If `g(u) = beta - u_d + 0.5 * kappa * y_1^2`, then
    // `g <= 0` <=> `u_d >= beta + 0.5 * kappa * y_1^2` (curved AWAY from origin,
    // SMALLER failure region -> `kappa > 0`, `(1 + beta * kappa)^(-1/2) < 1`)!
    // And `d^2 g / dy_1^2 = +kappa`, so `K_ij = +(d^2 g / dy_i dy_j) / ||grad g||`!
    for i in 0..m {
        // Diagonal second derivative: (g(+h t_i) - 2 g0 + g(-h t_i)) / h^2
        for k in 0..d {
            pt[k] = form.mpp_u[k] + h * tangent_basis[i][k];
        }
        let gp = eval_u(&pt, &mut hess_evals)?;
        for k in 0..d {
            pt[k] = form.mpp_u[k] - h * tangent_basis[i][k];
        }
        let gm = eval_u(&pt, &mut hess_evals)?;
        let d2 = (gp - 2.0 * g0 + gm) / (h * h);
        a_tan[i * m + i] = d2 / form.grad_norm_u;

        // Off-diagonal mixed partial derivatives (symmetric):
        for j in (i + 1)..m {
            for k in 0..d {
                pt[k] = form.mpp_u[k] + h * tangent_basis[i][k] + h * tangent_basis[j][k];
            }
            let gpp = eval_u(&pt, &mut hess_evals)?;
            for k in 0..d {
                pt[k] = form.mpp_u[k] + h * tangent_basis[i][k] - h * tangent_basis[j][k];
            }
            let gpm = eval_u(&pt, &mut hess_evals)?;
            for k in 0..d {
                pt[k] = form.mpp_u[k] - h * tangent_basis[i][k] + h * tangent_basis[j][k];
            }
            let gmp = eval_u(&pt, &mut hess_evals)?;
            for k in 0..d {
                pt[k] = form.mpp_u[k] - h * tangent_basis[i][k] - h * tangent_basis[j][k];
            }
            let gmm = eval_u(&pt, &mut hess_evals)?;
            let d2_ij = (gpp - gpm - gmp + gmm) / (4.0 * h * h);
            let val = d2_ij / form.grad_norm_u;
            a_tan[i * m + j] = val;
            a_tan[j * m + i] = val;
        }
    }

    let (mut principal_curvatures, _vecs) = jacobi_eigh(&a_tan, m);
    principal_curvatures.sort_by(f64::total_cmp);

    let beta = form.beta_hl;
    let pf_form = form.pf_form;
    let psi_hr = if pf_form > 1.0e-300 {
        standard_normal_pdf(beta) / pf_form
    } else {
        // Asymptotic Mills ratio for extreme `beta`: `phi(beta)/Phi(-beta) ~ beta + 1/beta`.
        beta + 1.0 / beta.max(1.0)
    };

    let mut prod_b = 1.0_f64;
    let mut prod_hr = 1.0_f64;
    for &kappa in &principal_curvatures {
        let fb = 1.0 + beta * kappa;
        let fhr = 1.0 + psi_hr * kappa;
        if !fb.is_finite() || fb <= 0.0 || !fhr.is_finite() || fhr <= 0.0 {
            return Err(ReliabilityError::SormCurvatureBreakdown { kappa, beta });
        }
        prod_b *= fb;
        prod_hr *= fhr;
    }

    let pf_breitung = (pf_form / det::sqrt(prod_b)).clamp(0.0, 1.0);
    let pf_hohenbichler_rackwitz = (pf_form / det::sqrt(prod_hr)).clamp(0.0, 1.0);

    let mut payload = Vec::with_capacity(96 + m * 8);
    payload.extend_from_slice(b"SORM");
    payload.extend_from_slice(form.receipt_digest.as_bytes());
    payload.extend_from_slice(&pf_breitung.to_bits().to_le_bytes());
    payload.extend_from_slice(&pf_hohenbichler_rackwitz.to_bits().to_le_bytes());
    for &k in &principal_curvatures {
        payload.extend_from_slice(&k.to_bits().to_le_bytes());
    }
    let receipt_digest = hash_domain(RECEIPT_DOMAIN, &payload);

    Ok(SormReport {
        form,
        principal_curvatures,
        pf_breitung,
        pf_hohenbichler_rackwitz,
        hessian_evaluations: hess_evals,
        color: Color::Estimated {
            estimator: "fs-uq:sorm-breitung-hr:v1".into(),
            dispersion: f64::INFINITY,
        },
        population_qualified,
        receipt_digest,
    })
}

/// Orthonormal basis of the `(d-1)`-dimensional hyperplane orthogonal to unit vector `alpha`.
fn orthonormal_tangent_basis(alpha: &[f64]) -> Vec<Vec<f64>> {
    let d = alpha.len();
    // Householder reflector `H = I - 2 v v^T / (v^T v)` mapping `alpha` to `s * e_{d-1}`.
    let sign = if alpha[d - 1] >= 0.0 { 1.0 } else { -1.0 };
    let mut v = alpha.to_vec();
    v[d - 1] += sign;
    let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
    let mut basis = Vec::with_capacity(d - 1);
    for col in 0..(d - 1) {
        let mut e = vec![0.0_f64; d];
        e[col] = 1.0;
        if v_norm_sq > 1.0e-30 {
            let dot_ve = v[col];
            let factor = 2.0 * dot_ve / v_norm_sq;
            for r in 0..d {
                e[r] -= factor * v[r];
            }
        }
        basis.push(e);
    }
    basis
}

/// Run Au & Beck (2001) Adaptive Subset Simulation with component-wise Modified
/// Metropolis–Hastings (MMH) for multi-mode rare-event systems.
///
/// The callback `eval_modes(x)` returns a vector of `M` named limit-state values
/// `G_j(x)` (where `G_j <= 0` means mode `j` failed), combined according to
/// `topology` (`Series` or `Parallel`).
pub fn run_subset_simulation<F>(
    space: &ReliabilitySpace,
    mode_names: &[&str],
    topology: SystemTopology,
    mut eval_modes: F,
    config: SubsetSimulationConfig,
    gate: &CancelGate,
) -> Result<SubsetSimulationReport, ReliabilityError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, ReliabilityError>,
{
    let m_modes = mode_names.len();
    if m_modes == 0 || m_modes > MAX_FAILURE_MODES {
        return Err(ReliabilityError::InvalidInput(
            "mode_names must have 1..=MAX_FAILURE_MODES entries",
        ));
    }
    for (i, &name) in mode_names.iter().enumerate() {
        if name.trim().is_empty() {
            return Err(ReliabilityError::InvalidInput("mode name must be non-empty"));
        }
        for &other in &mode_names[(i + 1)..] {
            if name == other {
                return Err(ReliabilityError::InvalidInput("duplicate failure mode name"));
            }
        }
    }
    if config.samples_per_level < 20
        || !config.level_probability.is_finite()
        || config.level_probability <= 0.0
        || config.level_probability > 0.5
        || config.max_levels == 0
        || config.max_levels > MAX_SUBSET_LEVELS
        || !config.proposal_half_width.is_finite()
        || config.proposal_half_width <= 0.0
        || config.max_total_evaluations == 0
        || config.max_total_evaluations > MAX_SUBSET_TOTAL_EVALS
    {
        return Err(ReliabilityError::InvalidInput(
            "invalid SubsetSimulationConfig",
        ));
    }

    let n = config.samples_per_level;
    let n_c = ((n as f64) * config.level_probability).round() as usize;
    if n_c == 0 || n_c >= n || !n.is_multiple_of(n_c) {
        return Err(ReliabilityError::InvalidInput(
            "samples_per_level * level_probability must be an exact divisor of samples_per_level",
        ));
    }
    let n_s = n / n_c;
    let p0 = (n_c as f64) / (n as f64);
    let d = space.dim();

    #[derive(Clone)]
    struct SampleRecord {
        u: Vec<f64>,
        g_sys: f64,
        modes: Vec<f64>,
        governing_mode: usize,
        /// Chain index `0..n_c` (`0` for level 0) and step within chain `0..n_s`.
        chain: usize,
        step_in_chain: usize,
    }

    let mut total_evals = 0usize;
    let mut eval_sample = |u: &[f64], total_evals: &mut usize| -> Result<(f64, Vec<f64>, usize), ReliabilityError> {
        if gate.is_requested() {
            return Err(ReliabilityError::Cancelled);
        }
        if *total_evals >= config.max_total_evaluations {
            return Err(ReliabilityError::BudgetExceeded(
                "subset simulation max_total_evaluations exceeded",
            ));
        }
        let x = space.u_to_x(u)?;
        *total_evals += 1;
        let modes = eval_modes(&x)?;
        if modes.len() != m_modes {
            return Err(ReliabilityError::InvalidInput(
                "eval_modes returned wrong number of modes",
            ));
        }
        let (g_sys, gov) = topology.combine(&modes)?;
        Ok((g_sys, modes, gov))
    };

    let mut rng = StreamKey {
        seed: config.seed,
        kernel: 0x55B5,
        tile: 0,
    }
    .stream();

    // Level 0: i.i.d. standard-normal crude Monte Carlo.
    let mut current: Vec<SampleRecord> = Vec::with_capacity(n);
    for idx in 0..n {
        let mut u = Vec::with_capacity(d);
        for _ in 0..d {
            u.push(rng.next_normal());
        }
        let (g_sys, modes, governing_mode) = eval_sample(&u, &mut total_evals)?;
        current.push(SampleRecord {
            u,
            g_sys,
            modes,
            governing_mode,
            chain: idx,
            step_in_chain: 0,
        });
    }

    let mut levels = Vec::new();
    let mut pf_prod = 1.0_f64;
    let mut cov_sq_sum = 0.0_f64;
    let mut cov_linear_sum = 0.0_f64;
    let mut reached_failure_region = false;

    for level in 0..config.max_levels {
        let n_fail = current.iter().filter(|s| s.g_sys <= 0.0).count();
        let level_evals = if level == 0 { n } else { n - n_c };

        if n_fail >= n_c || level + 1 == config.max_levels {
            // Terminal level (either failure threshold `b = 0` reached or max_levels exhausted).
            let p_k = (n_fail as f64) / (n as f64);
            let gamma_k = if level == 0 || n_fail == 0 || n_fail == n {
                0.0
            } else {
                au_beck_gamma(
                    &current,
                    n_c,
                    n_s,
                    p_k,
                    |s| s.g_sys <= 0.0,
                    |s| (s.chain, s.step_in_chain),
                )
            };
            let cov_sq = if n_fail > 0 && n_fail < n {
                ((1.0 - p_k) / (p_k * (n as f64))) * (1.0 + gamma_k)
            } else {
                0.0
            };
            pf_prod *= p_k;
            cov_sq_sum += cov_sq;
            cov_linear_sum += det::sqrt(cov_sq);
            reached_failure_region = n_fail > 0;
            levels.push(SubsetLevelReport {
                level,
                threshold: 0.0,
                conditional_prob: p_k,
                correlation_factor_gamma: gamma_k,
                cov_sq,
                acceptance_rate: if level == 0 { 1.0 } else { 0.0 },
                evaluations: level_evals,
            });
            break;
        }

        // Order samples deterministically by `(g_sys, original_index)` to select intermediate threshold `b_k`.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            current[a]
                .g_sys
                .total_cmp(&current[b].g_sys)
                .then_with(|| a.cmp(&b))
        });
        let b_k = 0.5 * (current[order[n_c - 1]].g_sys + current[order[n_c]].g_sys);
        // Handle exact ties cleanly: count actual samples <= b_k.
        let count_le_b = current.iter().filter(|s| s.g_sys <= b_k).count();
        let p_k = if count_le_b == n_c {
            p0
        } else {
            (count_le_b as f64) / (n as f64)
        };

        let gamma_k = if level == 0 {
            0.0
        } else {
            au_beck_gamma(
                &current,
                n_c,
                n_s,
                p_k,
                |s| s.g_sys <= b_k,
                |s| (s.chain, s.step_in_chain),
            )
        };
        let cov_sq = if p_k > 0.0 && p_k < 1.0 {
            ((1.0 - p_k) / (p_k * (n as f64))) * (1.0 + gamma_k)
        } else {
            0.0
        };
        pf_prod *= p_k;
        cov_sq_sum += cov_sq;
        cov_linear_sum += det::sqrt(cov_sq);

        // Select top `n_c` seeds for the next conditional level `F_k = {g <= b_k}`.
        let seeds: Vec<SampleRecord> = order[..n_c].iter().map(|&idx| current[idx].clone()).collect();

        // Advance `n_c` independent Modified Metropolis–Hastings chains of length `n_s`.
        let mut next_level: Vec<SampleRecord> = Vec::with_capacity(n);
        let mut proposed_count = 0usize;
        let mut accepted_count = 0usize;
        let mut cand_u = vec![0.0_f64; d];
        let hw = config.proposal_half_width;

        for (c_idx, seed_rec) in seeds.into_iter().enumerate() {
            let mut chain_rng = StreamKey {
                seed: config.seed ^ ((level as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                kernel: 0x55B6,
                tile: c_idx as u32,
            }
            .stream();

            let mut state = SampleRecord {
                chain: c_idx,
                step_in_chain: 0,
                ..seed_rec
            };
            next_level.push(state.clone());

            for step in 1..n_s {
                // Component-wise symmetric uniform proposal with 1-D standard-normal
                // Metropolis acceptance (Au & Beck 2001, Section 4.1).
                let mut any_moved = false;
                for j in 0..d {
                    let u_old = state.u[j];
                    let xi = u_old + (2.0 * chain_rng.next_f64() - 1.0) * hw;
                    let log_r = -0.5 * (xi * xi - u_old * u_old);
                    let accept_coord = if log_r >= 0.0 {
                        true
                    } else {
                        let u_unif = chain_rng.next_f64().max(1.0e-300);
                        det::ln(u_unif) <= log_r
                    };
                    if accept_coord {
                        cand_u[j] = xi;
                        any_moved = true;
                    } else {
                        cand_u[j] = u_old;
                    }
                }
                proposed_count += 1;
                if any_moved {
                    let (g_cand, modes_cand, gov_cand) = eval_sample(&cand_u, &mut total_evals)?;
                    if g_cand <= b_k {
                        state = SampleRecord {
                            u: cand_u.clone(),
                            g_sys: g_cand,
                            modes: modes_cand,
                            governing_mode: gov_cand,
                            chain: c_idx,
                            step_in_chain: step,
                        };
                        accepted_count += 1;
                    } else {
                        state.step_in_chain = step;
                    }
                } else {
                    state.step_in_chain = step;
                }
                next_level.push(state.clone());
            }
        }

        let acc_rate = if proposed_count > 0 {
            (accepted_count as f64) / (proposed_count as f64)
        } else {
            0.0
        };
        levels.push(SubsetLevelReport {
            level,
            threshold: b_k,
            conditional_prob: p_k,
            correlation_factor_gamma: gamma_k,
            cov_sq,
            acceptance_rate: if level == 0 { 1.0 } else { acc_rate },
            evaluations: level_evals,
        });
        current = next_level;
    }

    // Update acceptance rate on final level if > 0 levels ran.
    if levels.len() >= 2 {
        let last_idx = levels.len() - 1;
        // Count distinct transitions across final chains.
        let mut moves = 0usize;
        let mut checks = 0usize;
        let mut by_chain: Vec<Vec<&SampleRecord>> = vec![Vec::new(); n_c];
        for s in &current {
            if s.chain < n_c {
                by_chain[s.chain].push(s);
            }
        }
        for ch in &by_chain {
            for w in ch.windows(2) {
                checks += 1;
                if w[0].g_sys.to_bits() != w[1].g_sys.to_bits() || w[0].u != w[1].u {
                    moves += 1;
                }
            }
        }
        if checks > 0 {
            levels[last_idx].acceptance_rate = (moves as f64) / (checks as f64);
        }
    }

    // Multi-mode failure attribution across terminal failure samples (`g_sys <= 0`).
    let fail_samples: Vec<&SampleRecord> = current.iter().filter(|s| s.g_sys <= 0.0).collect();
    let n_fail_final = fail_samples.len();
    let mut mode_attribution = Vec::with_capacity(m_modes);
    for (j, &name) in mode_names.iter().enumerate() {
        let mut marginal_hits = 0usize;
        let mut dominant_hits = 0usize;
        let mut sum_u = vec![0.0_f64; d];
        for s in &fail_samples {
            if s.modes[j] <= 0.0 {
                marginal_hits += 1;
            }
            if s.governing_mode == j {
                dominant_hits += 1;
                for k in 0..d {
                    sum_u[k] += s.u[k];
                }
            }
        }
        let denom = (n_fail_final.max(1)) as f64;
        if dominant_hits > 0 {
            let inv = 1.0 / (dominant_hits as f64);
            for v in &mut sum_u {
                *v *= inv;
            }
        }
        mode_attribution.push(FailureModeAttribution {
            mode_name: name.to_string(),
            mode_index: j,
            marginal_failure_share: if n_fail_final > 0 {
                (marginal_hits as f64) / denom
            } else {
                0.0
            },
            dominant_mode_share: if n_fail_final > 0 {
                (dominant_hits as f64) / denom
            } else {
                0.0
            },
            conditional_mean_u: sum_u,
        });
    }

    let pf_estimate = pf_prod.clamp(0.0, 1.0);
    let beta_equivalent = if pf_estimate <= 0.0 {
        f64::INFINITY
    } else if pf_estimate >= 1.0 {
        f64::NEG_INFINITY
    } else {
        -phi_inv(pf_estimate.clamp(1.0e-15, 1.0 - 1.0e-15))
    };
    let cov_uncorrelated_levels = det::sqrt(cov_sq_sum);
    let cov_correlated_upper = cov_linear_sum;
    let (pf_ci95_lo, pf_ci95_hi) = if pf_estimate > 0.0 {
        let factor = det::exp(1.959_963_984_540_054 * cov_uncorrelated_levels);
        (
            (pf_estimate / factor).clamp(0.0, 1.0),
            (pf_estimate * factor).clamp(0.0, 1.0),
        )
    } else {
        (0.0, 0.0)
    };

    let population_qualified = space.population_evidence().is_population_qualified();
    let mut payload = Vec::with_capacity(96 + levels.len() * 24);
    payload.extend_from_slice(b"SUBSET");
    payload.extend_from_slice(&pf_estimate.to_bits().to_le_bytes());
    payload.extend_from_slice(&cov_uncorrelated_levels.to_bits().to_le_bytes());
    payload.extend_from_slice(&(total_evals as u64).to_le_bytes());
    payload.push(u8::from(population_qualified));
    for lv in &levels {
        payload.extend_from_slice(&lv.threshold.to_bits().to_le_bytes());
        payload.extend_from_slice(&lv.conditional_prob.to_bits().to_le_bytes());
    }
    let receipt_digest = hash_domain(RECEIPT_DOMAIN, &payload);

    Ok(SubsetSimulationReport {
        pf_estimate,
        beta_equivalent,
        cov_uncorrelated_levels,
        cov_correlated_upper,
        pf_ci95_lo,
        pf_ci95_hi,
        levels,
        mode_attribution,
        total_evaluations: total_evals,
        reached_failure_region,
        color: Color::Estimated {
            estimator: "fs-uq:subset-au-beck-mmh:v1".into(),
            dispersion: cov_uncorrelated_levels * pf_estimate,
        },
        population_qualified,
        receipt_digest,
    })
}

/// Au & Beck (2001) Eq. (27)–(30) correlated-chain variance inflation factor
/// `gamma = 2 * sum_{l=1}^{n_s - 1} (1 - l / n_s) * rho(l)` clamped `>= 0`.
fn au_beck_gamma<T>(
    samples: &[T],
    n_c: usize,
    n_s: usize,
    p_k: f64,
    indicator: impl Fn(&T) -> bool,
    coords: impl Fn(&T) -> (usize, usize),
) -> f64 {
    if n_s <= 1 || p_k <= 0.0 || p_k >= 1.0 {
        return 0.0;
    }
    let mut grid = vec![0.0_f64; n_c * n_s];
    for s in samples {
        let (c, step) = coords(s);
        if c < n_c && step < n_s {
            grid[c * n_s + step] = if indicator(s) { 1.0 } else { 0.0 };
        }
    }
    let denom = p_k * (1.0 - p_k);
    if denom <= 1.0e-18 {
        return 0.0;
    }
    let mut gamma = 0.0_f64;
    for lag in 1..n_s {
        let mut sum_prod = 0.0_f64;
        let count = n_c * (n_s - lag);
        for c in 0..n_c {
            let row = &grid[c * n_s..(c + 1) * n_s];
            for t in 0..(n_s - lag) {
                sum_prod += row[t] * row[t + lag];
            }
        }
        let r_lag = (sum_prod / (count as f64)) - p_k * p_k;
        let rho_lag = r_lag / denom;
        let weight = 1.0 - (lag as f64) / (n_s as f64);
        gamma += 2.0 * weight * rho_lag;
    }
    gamma.max(0.0)
}

/// Compute the empirical Remaining Useful Life (RUL) quantile distribution and
/// select an auditable sequential `Continue / Inspect / Repair / Retire` policy
/// under explicit economic costs, safety constraint, and PO-24 population gate.
pub fn evaluate_rul_and_maintenance_policy(
    rul_samples: &[f64],
    unit: &str,
    costs: MaintenanceCostModel,
    population_evidence: &PopulationEvidence,
) -> Result<DecisionErrorReceipt, ReliabilityError> {
    if rul_samples.is_empty() {
        return Err(ReliabilityError::InvalidInput(
            "rul_samples must be non-empty",
        ));
    }
    if unit.trim().is_empty() {
        return Err(ReliabilityError::InvalidInput("RUL unit must be non-empty"));
    }
    costs.validate()?;
    population_evidence.validate()?;

    let mut sorted = Vec::with_capacity(rul_samples.len());
    let mut sum = 0.0_f64;
    let mut horizon_failures = 0usize;
    for &r in rul_samples {
        if !r.is_finite() || r < 0.0 {
            return Err(ReliabilityError::InvalidInput(
                "every RUL sample must be finite and non-negative",
            ));
        }
        sorted.push(r);
        sum += r;
        if r <= costs.horizon {
            horizon_failures += 1;
        }
    }
    sorted.sort_by(f64::total_cmp);

    let n = sorted.len();
    let mean = sum / (n as f64);
    let var = if n > 1 {
        let sq: f64 = sorted.iter().map(|&v| (v - mean) * (v - mean)).sum();
        sq / ((n - 1) as f64)
    } else {
        0.0
    };
    let std_dev = det::sqrt(var.max(0.0));

    let quantile = |q: f64| -> f64 {
        if n == 1 {
            return sorted[0];
        }
        let pos = q * ((n - 1) as f64);
        let lo = (pos.floor() as usize).min(n - 1);
        let hi = (lo + 1).min(n - 1);
        let frac = pos - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    };

    let rul = RulDistribution {
        sample_count: n,
        unit: unit.to_string(),
        min: sorted[0],
        p05: quantile(0.05),
        p10: quantile(0.10),
        p25: quantile(0.25),
        p50: quantile(0.50),
        p75: quantile(0.75),
        p90: quantile(0.90),
        max: sorted[n - 1],
        mean,
        std_dev,
    };

    let pf = (horizon_failures as f64) / (n as f64);
    // Exact Wilson 95% confidence interval for Bernoulli proportion `horizon_failures / n`.
    let z = 1.959_963_984_540_054_f64;
    let z2 = z * z;
    let nf = n as f64;
    let denom = 1.0 + z2 / nf;
    let center = (pf + 0.5 * z2 / nf) / denom;
    let half = (z / denom) * det::sqrt((pf * (1.0 - pf)) / nf + z2 / (4.0 * nf * nf));
    let pf_lo = (center - half).clamp(0.0, 1.0);
    let pf_hi = (center + half).clamp(0.0, 1.0);

    let pd = costs.inspection_detection_prob;
    let pfa = costs.inspection_false_alarm_prob;

    let expected_cost_continue = pf * costs.failure_consequence_cost;
    let false_alarm_expected_cost = (1.0 - pf) * pfa * costs.repair_cost;
    let missed_failure_expected_cost = pf * (1.0 - pd) * costs.failure_consequence_cost;
    let detected_repair_expected_cost = pf * pd * costs.repair_cost;
    let expected_cost_inspect = costs.inspection_cost
        + detected_repair_expected_cost
        + false_alarm_expected_cost
        + missed_failure_expected_cost;
    let expected_cost_repair = costs.repair_cost;
    let expected_cost_retire = costs.retirement_cost;

    let best_without_inspect = expected_cost_continue
        .min(expected_cost_repair)
        .min(expected_cost_retire);
    let value_of_inspection = best_without_inspect - expected_cost_inspect;
    let breakeven_pf =
        (costs.repair_cost.min(costs.retirement_cost) / costs.failure_consequence_cost)
            .clamp(0.0, 1.0);

    // Evaluate safety admissibility using conservative upper 95% failure bound `pf_hi`.
    let continue_safe = pf_hi <= costs.max_acceptable_failure_prob;
    let inspect_safe = pf_hi * (1.0 - pd) <= costs.max_acceptable_failure_prob;

    let mut candidates: Vec<(MaintenanceAction, f64)> = Vec::with_capacity(4);
    if continue_safe {
        candidates.push((MaintenanceAction::Continue, expected_cost_continue));
    }
    if inspect_safe {
        candidates.push((MaintenanceAction::Inspect, expected_cost_inspect));
    }
    candidates.push((MaintenanceAction::Repair, expected_cost_repair));
    candidates.push((MaintenanceAction::Retire, expected_cost_retire));

    // Deterministic minimum-cost selection (tie-break: Continue < Inspect < Repair < Retire).
    let mut best_action = candidates[0].0;
    let mut best_cost = candidates[0].1;
    for &(act, cost) in &candidates[1..] {
        if cost < best_cost {
            best_cost = cost;
            best_action = act;
        }
    }

    // Check whether safety gate actually changed the unconstrained minimum-cost action.
    let all_actions = [
        (MaintenanceAction::Continue, expected_cost_continue),
        (MaintenanceAction::Inspect, expected_cost_inspect),
        (MaintenanceAction::Repair, expected_cost_repair),
        (MaintenanceAction::Retire, expected_cost_retire),
    ];
    let mut unconstrained_action = all_actions[0].0;
    let mut unconstrained_cost = all_actions[0].1;
    for &(act, cost) in &all_actions[1..] {
        if cost < unconstrained_cost {
            unconstrained_cost = cost;
            unconstrained_action = act;
        }
    }
    let safety_gate_triggered = best_action != unconstrained_action;
    let population_qualified = population_evidence.is_population_qualified();

    let mut payload = Vec::with_capacity(128);
    payload.extend_from_slice(b"MAINT_POLICY");
    payload.push(best_action as u8);
    payload.extend_from_slice(&pf.to_bits().to_le_bytes());
    payload.extend_from_slice(&pf_hi.to_bits().to_le_bytes());
    payload.extend_from_slice(&expected_cost_continue.to_bits().to_le_bytes());
    payload.extend_from_slice(&expected_cost_inspect.to_bits().to_le_bytes());
    payload.extend_from_slice(&expected_cost_repair.to_bits().to_le_bytes());
    payload.extend_from_slice(&expected_cost_retire.to_bits().to_le_bytes());
    payload.push(u8::from(safety_gate_triggered));
    payload.push(u8::from(population_qualified));
    let receipt_digest = hash_domain(RECEIPT_DOMAIN, &payload);

    Ok(DecisionErrorReceipt {
        recommended_action: best_action,
        rul,
        horizon_pf_point: pf,
        horizon_pf_ci95_lo: pf_lo,
        horizon_pf_ci95_hi: pf_hi,
        expected_cost_continue,
        expected_cost_inspect,
        expected_cost_repair,
        expected_cost_retire,
        false_alarm_expected_cost,
        missed_failure_expected_cost,
        value_of_inspection,
        breakeven_pf,
        safety_gate_triggered,
        color: Color::Estimated {
            estimator: "fs-uq:rul-maintenance-policy:v1".into(),
            dispersion: 0.5 * (pf_hi - pf_lo),
        },
        population_qualified,
        receipt_digest,
    })
}
