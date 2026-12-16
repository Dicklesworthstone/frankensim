//! Tail-risk, 1-Wasserstein DRO duality, Optimal Transport (1D exact + log-domain
//! Sinkhorn–Knopp), and Peaks-Over-Threshold GPD tail-risk engine for `fs-uq`
//! (bead `frankensim-alien-w2-root-wbmsu.8`).
//!
//! Composes directly with `fs_robust` (`empirical_cvar`, `weakest_color`,
//! `Color`):
//! - [`weighted_cvar_with_adjoints`] extends canonical Rockafellar–Uryasev CVaR
//!   to arbitrary normalized discrete probability weights `p_i` and emits exact
//!   Clarke subdifferential / adjoint sensitivity weights `w_i` (`sum w_i == 1`,
//!   `0 <= w_i <= p_i / (1 - alpha)`, `sum w_i * z_i == CVaR_alpha`), agreeing
//!   with [`fs_robust::empirical_cvar`] on uniform weights.
//! - [`wasserstein_dro_cvar`] implements the Mohajerin Esfahani–Kuhn (2018)
//!   exact tractable 1-Wasserstein DRO worst-case CVaR dual
//!   `CVaR_alpha(P_hat) + (eps * L_Z) / (1 - alpha)` plus exact bounded
//!   piecewise-linear dual evaluation, enforcing `fs_robust::weakest_color`
//!   headline propagation (zero authority laundering).
//! - [`wasserstein_1d_exact`] and [`sinkhorn_entropic_ot`] compute exact 1D
//!   `W_1`/`W_2` quantile-coupling distances and log-domain stabilized
//!   Sinkhorn–Knopp entropic transport plans without `exp(-C/eps)` underflow.
//! - [`gpd_tail_certificate`] fits a Peaks-Over-Threshold Generalized Pareto
//!   Distribution by Probability-Weighted Moments (PWM), strictly tagged
//!   `Color::Estimated` and failing closed when exceedances `N_u < 20` or shape
//!   `xi >= 0.5`.

use fs_evidence::Color;
use fs_math::det;
use fs_robust::weakest_color;

/// Maximum admitted sample count for single-shot tail-risk aggregation.
pub const MAX_TAIL_RISK_SAMPLES: usize = 1_000_000;

/// Minimum tail exceedances required before fitting a GPD tail model.
pub const MIN_GPD_EXCEEDANCES: usize = 20;

/// Hard iteration ceiling for log-domain Sinkhorn–Knopp.
pub const MAX_SINKHORN_ITERS: usize = 2_000;

/// Structured refusal for tail-risk, DRO, OT, and EVT computations.
#[derive(Clone, Debug, PartialEq)]
pub enum TailRiskError {
    /// Input slices were empty, mismatched, or exceeded bounds.
    InvalidInput(&'static str),
    /// A sample, weight, cost, or parameter was non-finite or out of domain.
    NonFiniteOrOutOfDomain(&'static str),
    /// Probability weights did not sum to 1 within tolerance or contained negatives.
    InvalidProbabilityWeights,
    /// Declared objective/input colors were empty (violates `fs-robust` coloring contract).
    UncoloredInputs,
    /// Explicit memory or iteration budget exceeded before allocation.
    BudgetExceeded {
        /// Conservative required bytes.
        required_bytes: usize,
        /// Caller-supplied byte cap.
        max_bytes: usize,
    },
}

/// Exact Rockafellar–Uryasev CVaR evaluation with canonical Clarke adjoint
/// sensitivity weights `w_i` in original sample order.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedCvarReport {
    /// Confidence level `alpha in (0, 1)`.
    pub alpha: f64,
    /// Lower deterministic empirical Value-at-Risk `VaR_alpha`.
    pub var: f64,
    /// Exact Rockafellar–Uryasev Conditional Value-at-Risk `CVaR_alpha`.
    pub cvar: f64,
    /// Exact per-sample adjoint weights `w_i` aligned with the input sample slice
    /// (`sum w_i == 1`, `0 <= w_i <= p_i / (1 - alpha)`, `sum w_i * z_i == cvar`).
    pub adjoint_weights: Vec<f64>,
    /// Number of samples carrying strictly positive adjoint weight (`w_i > 0`).
    pub active_tail_count: usize,
}

/// Compiled 1-Wasserstein Distributionally Robust CVaR dual certificate
/// (Mohajerin Esfahani & Kuhn, 2018).
#[derive(Clone, Debug, PartialEq)]
pub struct WassersteinDroCertificate {
    /// Confidence level `alpha in (0, 1)`.
    pub alpha: f64,
    /// Empirical lower VaR under `P_hat_N`.
    pub empirical_var: f64,
    /// Empirical CVaR under `P_hat_N`.
    pub empirical_cvar: f64,
    /// 1-Wasserstein ambiguity ball radius `eps >= 0`.
    pub wasserstein_radius: f64,
    /// Declared Lipschitz constant `L_Z >= 0` of the loss w.r.t. uncertain inputs.
    pub lipschitz_bound: f64,
    /// Worst-case CVaR upper bound `CVaR_alpha(P_hat_N) + (eps * L_Z) / (1 - alpha)`.
    pub dro_cvar_upper_bound: f64,
    /// Sample count `N`.
    pub sample_count: usize,
    /// Weakest-input epistemic color across `(samples, lipschitz_bound, wasserstein_radius)`.
    pub headline_color: Color,
}

/// Exact 1D Wasserstein-1 and Wasserstein-2 distances between two discrete
/// probability distributions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wasserstein1dReport {
    /// Exact 1-Wasserstein (Earth Mover's) distance `W_1(P, Q)`.
    pub w1: f64,
    /// Exact 2-Wasserstein distance `W_2(P, Q)`.
    pub w2: f64,
}

/// Explicit budget for log-domain stabilized Sinkhorn–Knopp entropic OT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SinkhornBudget {
    /// Entropic regularization parameter `reg_eps > 0`.
    pub reg_eps: f64,
    /// Maximum Sinkhorn alternating dual updates (`1..=2000`).
    pub max_iters: usize,
    /// Convergence tolerance on primal marginal L1 violation.
    pub tol: f64,
    /// Maximum workspace bytes allowed for `m x n` cost/plan storage.
    pub max_bytes: usize,
}

impl Default for SinkhornBudget {
    fn default() -> Self {
        Self {
            reg_eps: 0.05,
            max_iters: 1_000,
            tol: 1e-10,
            max_bytes: 32 * 1024 * 1024,
        }
    }
}

/// Compiled certificate emitted by [`sinkhorn_entropic_ot`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransportPlanCertificate {
    /// Primal expected transport cost `<P, C>` under the computed coupling `P`.
    pub transport_cost: f64,
    /// Regularized Sinkhorn objective `<P, C> + reg_eps * sum P_ij (ln P_ij - 1)`.
    pub regularized_objective: f64,
    /// Maximum L1 marginal violation `max(||P 1 - a||_1, ||P^T 1 - b||_1)`.
    pub marginal_l1_error: f64,
    /// Number of Sinkhorn iterations executed.
    pub iterations: usize,
    /// True iff `marginal_l1_error <= budget.tol` within `budget.max_iters`.
    pub converged: bool,
    /// Row-major `m x n` primal transport coupling `P`.
    pub plan: Vec<f64>,
}

/// Fail-closed fallback disposition when GPD tail extrapolation is inadmissible.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GpdTailDisposition {
    /// Admissible PWM fit (`N_u >= 20`, `sigma > 0`, `xi < 0.5`).
    Fitted {
        /// Threshold `u`.
        threshold: f64,
        /// Scale parameter `sigma > 0`.
        scale_sigma: f64,
        /// Shape parameter `xi < 0.5`.
        shape_xi: f64,
        /// Number of exceedances above `threshold`.
        exceedances: usize,
        /// Estimated return quantile at requested extreme level `q_tail`.
        estimated_quantile: f64,
        /// Estimated CVaR at requested extreme level `q_tail`.
        estimated_cvar: f64,
    },
    /// Fail-closed conservative fallback when tail data are insufficient or
    /// heavy-tailed (`N_u < 20` or `xi >= 0.5`).
    EmpiricalMaxPlusWasserstein {
        /// Reason GPD extrapolation was refused.
        reason: &'static str,
        /// Observed empirical maximum sample.
        empirical_max: f64,
        /// Conservative upper fallback `empirical_max + (eps * L) / (1 - q_tail)`.
        conservative_upper: f64,
    },
}

/// Peaks-Over-Threshold GPD tail-risk report — ALWAYS tagged `Color::Estimated`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpdTailCertificate {
    /// Requested extreme tail confidence level `q_tail in (0, 1)`.
    pub tail_confidence: f64,
    /// Fitted GPD parameters or fail-closed conservative fallback.
    pub disposition: GpdTailDisposition,
    /// Always `Color::Estimated`: extrapolated tail models are never certified.
    pub color: Color,
}

fn validate_weights(n: usize, weights: Option<&[f64]>) -> Result<Vec<f64>, TailRiskError> {
    if n == 0 || n > MAX_TAIL_RISK_SAMPLES {
        return Err(TailRiskError::InvalidInput(
            "sample count must be in 1..=MAX_TAIL_RISK_SAMPLES",
        ));
    }
    match weights {
        None => Ok(vec![1.0 / (n as f64); n]),
        Some(w) => {
            if w.len() != n {
                return Err(TailRiskError::InvalidInput(
                    "weights length must equal samples length",
                ));
            }
            let mut sum = 0.0;
            for &p in w {
                if !p.is_finite() || p < 0.0 {
                    return Err(TailRiskError::InvalidProbabilityWeights);
                }
                sum += p;
            }
            if !sum.is_finite() || (sum - 1.0).abs() > 1e-9 {
                return Err(TailRiskError::InvalidProbabilityWeights);
            }
            // Normalize residual ~1e-15 drift so total probability is exact 1.0.
            Ok(w.iter().map(|&p| p / sum).collect())
        }
    }
}

/// Exact Rockafellar–Uryasev weighted CVaR with canonical Clarke subgradient
/// adjoint weights `w_i` in original sample order.
///
/// When `weights` is `None` (uniform `1/N`), the resulting `cvar` and `var`
/// match [`fs_robust::empirical_cvar`] identically while additionally supplying
/// exact tie-split adjoint weights `w_i` satisfying:
/// - `0.0 <= w_i <= p_i / (1.0 - alpha)`
/// - `sum_i w_i == 1.0`
/// - `sum_i w_i * samples[i] == cvar`
pub fn weighted_cvar_with_adjoints(
    samples: &[f64],
    weights: Option<&[f64]>,
    alpha: f64,
) -> Result<WeightedCvarReport, TailRiskError> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(TailRiskError::NonFiniteOrOutOfDomain(
            "alpha must be finite and strictly inside (0, 1)",
        ));
    }
    let probs = validate_weights(samples.len(), weights)?;
    if samples.iter().any(|x| !x.is_finite()) {
        return Err(TailRiskError::NonFiniteOrOutOfDomain(
            "all loss samples must be finite",
        ));
    }
    let n = samples.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| samples[a].total_cmp(&samples[b]).then_with(|| a.cmp(&b)));

    // Lower empirical VaR: first order statistic whose cumulative probability >= alpha
    // (skipping zero-weight points so zero-mass points cannot trap VaR).
    let mut cum = 0.0;
    let mut var_val = samples[*order.last().expect("nonempty")];
    for &idx in &order {
        let p = probs[idx];
        if p == 0.0 {
            continue;
        }
        cum += p;
        if cum >= alpha - 1e-15 {
            var_val = samples[idx];
            break;
        }
    }

    let tail_prob = 1.0 - alpha;
    let mut adjoint_weights = vec![0.0; n];
    let mut strict_tail_weight_sum = 0.0;
    let mut tie_indices = Vec::new();
    let mut tie_prob_sum = 0.0;

    for &idx in &order {
        let z = samples[idx];
        let p = probs[idx];
        if z > var_val {
            let w = p / tail_prob;
            adjoint_weights[idx] = w;
            strict_tail_weight_sum += w;
        } else if z.to_bits() == var_val.to_bits() {
            tie_indices.push(idx);
            tie_prob_sum += p;
        }
    }

    // Distribute remaining tail probability mass `1 - strict_tail_weight_sum`
    // proportionally across all samples tied at `z_i == VaR_alpha`.
    let rem_mass = (1.0 - strict_tail_weight_sum).max(0.0);
    if rem_mass > 0.0 && tie_prob_sum > 0.0 {
        for &idx in &tie_indices {
            adjoint_weights[idx] = rem_mass * (probs[idx] / tie_prob_sum);
        }
    } else if rem_mass > 0.0 && !tie_indices.is_empty() {
        let share = rem_mass / (tie_indices.len() as f64);
        for &idx in &tie_indices {
            adjoint_weights[idx] = share;
        }
    }

    // Exact Rockafellar–Uryasev evaluation (numerically identical to `sum w_i z_i`).
    let mut excess = 0.0;
    for &idx in &order {
        let diff = samples[idx] - var_val;
        if diff > 0.0 {
            excess = probs[idx].mul_add(diff, excess);
        }
    }
    let cvar = var_val + excess / tail_prob;
    if !cvar.is_finite() {
        return Err(TailRiskError::NonFiniteOrOutOfDomain("CVaR overflowed"));
    }
    let active_tail_count = adjoint_weights.iter().filter(|&&w| w > 0.0).count();

    Ok(WeightedCvarReport {
        alpha,
        var: var_val,
        cvar,
        adjoint_weights,
        active_tail_count,
    })
}

/// Exact empirical quantile `VaR_q` (lower deterministic quantile) for weighted
/// or uniform discrete samples (`q in (0, 1)`).
pub fn weighted_quantile(
    samples: &[f64],
    weights: Option<&[f64]>,
    q: f64,
) -> Result<f64, TailRiskError> {
    Ok(weighted_cvar_with_adjoints(samples, weights, q)?.var)
}

/// Mohajerin Esfahani–Kuhn (2018) exact 1-Wasserstein DRO worst-case CVaR dual
/// with `fs_robust::weakest_color` authority propagation.
///
/// Guarantees: for EVERY distribution `Q` satisfying `W_1(Q, P_hat_N) <= eps`
/// and every loss `Z = f(xi)` that is `L_Z`-Lipschitz in `xi`:
/// `CVaR_alpha^Q(Z) <= CVaR_alpha^{P_hat_N}(Z) + (eps * L_Z) / (1 - alpha)`.
pub fn wasserstein_dro_cvar(
    samples: &[f64],
    weights: Option<&[f64]>,
    alpha: f64,
    wasserstein_radius: f64,
    lipschitz_bound: f64,
    input_colors: &[Color],
) -> Result<(WassersteinDroCertificate, WeightedCvarReport), TailRiskError> {
    if !wasserstein_radius.is_finite() || wasserstein_radius < 0.0 {
        return Err(TailRiskError::NonFiniteOrOutOfDomain(
            "wasserstein_radius must be finite and >= 0",
        ));
    }
    if !lipschitz_bound.is_finite() || lipschitz_bound < 0.0 {
        return Err(TailRiskError::NonFiniteOrOutOfDomain(
            "lipschitz_bound must be finite and >= 0",
        ));
    }
    let headline_color = weakest_color(input_colors).ok_or(TailRiskError::UncoloredInputs)?;
    let report = weighted_cvar_with_adjoints(samples, weights, alpha)?;
    let inflation = (wasserstein_radius * lipschitz_bound) / (1.0 - alpha);
    let dro_upper = report.cvar + inflation;
    if !dro_upper.is_finite() {
        return Err(TailRiskError::NonFiniteOrOutOfDomain(
            "Wasserstein DRO CVaR bound overflowed",
        ));
    }
    let cert = WassersteinDroCertificate {
        alpha,
        empirical_var: report.var,
        empirical_cvar: report.cvar,
        wasserstein_radius,
        lipschitz_bound,
        dro_cvar_upper_bound: dro_upper,
        sample_count: samples.len(),
        headline_color,
    };
    Ok((cert, report))
}

/// Exact 1D `W_1` and `W_2` Wasserstein distances between two discrete
/// probability distributions via monotone quantile coupling (`O((N+M) log(N+M))`).
pub fn wasserstein_1d_exact(
    x: &[f64],
    wx: Option<&[f64]>,
    y: &[f64],
    wy: Option<&[f64]>,
) -> Result<Wasserstein1dReport, TailRiskError> {
    let px = validate_weights(x.len(), wx)?;
    let py = validate_weights(y.len(), wy)?;
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(TailRiskError::NonFiniteOrOutOfDomain(
            "1D Wasserstein samples must be finite",
        ));
    }
    let mut sx: Vec<(f64, f64)> = x
        .iter()
        .copied()
        .zip(px)
        .filter(|&(_, p)| p > 0.0)
        .collect();
    let mut sy: Vec<(f64, f64)> = y
        .iter()
        .copied()
        .zip(py)
        .filter(|&(_, p)| p > 0.0)
        .collect();
    sx.sort_by(|a, b| a.0.total_cmp(&b.0));
    sy.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut i = 0usize;
    let mut j = 0usize;
    let mut rem_x = sx[0].1;
    let mut rem_y = sy[0].1;
    let mut w1 = 0.0f64;
    let mut w2_sq = 0.0f64;

    while i < sx.len() && j < sy.len() {
        let mass = rem_x.min(rem_y);
        let diff = (sx[i].0 - sy[j].0).abs();
        w1 = mass.mul_add(diff, w1);
        w2_sq = mass.mul_add(diff * diff, w2_sq);
        rem_x -= mass;
        rem_y -= mass;
        if rem_x <= 1e-15 {
            i += 1;
            if i < sx.len() {
                rem_x = sx[i].1;
            }
        }
        if rem_y <= 1e-15 {
            j += 1;
            if j < sy.len() {
                rem_y = sy[j].1;
            }
        }
    }

    Ok(Wasserstein1dReport {
        w1,
        w2: det::sqrt(w2_sq.max(0.0)),
    })
}

fn log_sum_exp(vals: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &v in vals {
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut s = 0.0;
    for &v in vals {
        s += det::exp(v - m);
    }
    m + det::ln(s)
}

/// Stabilized log-domain Sinkhorn–Knopp entropic Optimal Transport solver over
/// an `m x n` non-negative finite cost matrix `cost` (row-major).
///
/// Updates dual log-potentials `(f, g)` strictly in log-space using log-sum-exp
/// stabilization so sharp regularizations `reg_eps << max(cost)` never underflow.
pub fn sinkhorn_entropic_ot(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    budget: SinkhornBudget,
) -> Result<TransportPlanCertificate, TailRiskError> {
    if !budget.reg_eps.is_finite()
        || budget.reg_eps <= 0.0
        || budget.max_iters == 0
        || budget.max_iters > MAX_SINKHORN_ITERS
        || !budget.tol.is_finite()
        || budget.tol <= 0.0
    {
        return Err(TailRiskError::InvalidInput("invalid SinkhornBudget"));
    }
    let m = a.len();
    let n = b.len();
    let pa = validate_weights(m, Some(a))?;
    let pb = validate_weights(n, Some(b))?;
    if cost.len() != m.saturating_mul(n) || cost.iter().any(|&c| !c.is_finite() || c < 0.0) {
        return Err(TailRiskError::NonFiniteOrOutOfDomain(
            "cost matrix must be finite, non-negative, and length m*n",
        ));
    }
    let required_bytes = m
        .saturating_mul(n)
        .saturating_mul(core::mem::size_of::<f64>())
        .saturating_mul(2);
    if required_bytes > budget.max_bytes {
        return Err(TailRiskError::BudgetExceeded {
            required_bytes,
            max_bytes: budget.max_bytes,
        });
    }

    // Strictly positive support check (zero-weight entries take log = -inf).
    let log_a: Vec<f64> = pa
        .iter()
        .map(|&p| if p > 0.0 { det::ln(p) } else { f64::NEG_INFINITY })
        .collect();
    let log_b: Vec<f64> = pb
        .iter()
        .map(|&p| if p > 0.0 { det::ln(p) } else { f64::NEG_INFINITY })
        .collect();

    let eps = budget.reg_eps;
    let mut f = vec![0.0f64; m];
    let mut g = vec![0.0f64; n];
    let mut buf_n = vec![0.0f64; n];
    let mut buf_m = vec![0.0f64; m];
    let mut plan = vec![0.0f64; m * n];

    let mut converged = false;
    let mut iters = 0usize;
    let mut marginal_l1_error = f64::INFINITY;

    for iter in 1..=budget.max_iters {
        iters = iter;
        // Row dual update: f_i = eps * log(a_i) - eps * logsumexp_j((g_j - C_ij) / eps)
        for i in 0..m {
            if pa[i] == 0.0 {
                f[i] = f64::NEG_INFINITY;
                continue;
            }
            for j in 0..n {
                buf_n[j] = if pb[j] == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    (g[j] - cost[i * n + j]) / eps
                };
            }
            f[i] = eps * (log_a[i] - log_sum_exp(&buf_n));
        }

        // Column dual update: g_j = eps * log(b_j) - eps * logsumexp_i((f_i - C_ij) / eps)
        for j in 0..n {
            if pb[j] == 0.0 {
                g[j] = f64::NEG_INFINITY;
                continue;
            }
            for i in 0..m {
                buf_m[i] = if pa[i] == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    (f[i] - cost[i * n + j]) / eps
                };
            }
            g[j] = eps * (log_b[j] - log_sum_exp(&buf_m));
        }

        // Check primal marginal error every 10 iterations (and on final iter).
        if iter % 10 == 0 || iter == budget.max_iters {
            let mut row_err = 0.0;
            let mut col_sums = vec![0.0f64; n];
            for i in 0..m {
                let mut r_sum = 0.0;
                for j in 0..n {
                    let p_ij = if pa[i] == 0.0 || pb[j] == 0.0 {
                        0.0
                    } else {
                        det::exp((f[i] + g[j] - cost[i * n + j]) / eps)
                    };
                    plan[i * n + j] = p_ij;
                    r_sum += p_ij;
                    col_sums[j] += p_ij;
                }
                row_err += (r_sum - pa[i]).abs();
            }
            let col_err: f64 = col_sums
                .iter()
                .zip(&pb)
                .map(|(&s, &target)| (s - target).abs())
                .sum();
            marginal_l1_error = row_err.max(col_err);
            if marginal_l1_error <= budget.tol {
                converged = true;
                break;
            }
        }
    }

    // Recompute final primal plan & objectives cleanly.
    let mut transport_cost = 0.0;
    let mut entropic_term = 0.0;
    for i in 0..m {
        for j in 0..n {
            let p_ij = if pa[i] == 0.0 || pb[j] == 0.0 {
                0.0
            } else {
                det::exp((f[i] + g[j] - cost[i * n + j]) / eps)
            };
            plan[i * n + j] = p_ij;
            transport_cost = p_ij.mul_add(cost[i * n + j], transport_cost);
            if p_ij > 0.0 {
                entropic_term += p_ij * (det::ln(p_ij) - 1.0);
            }
        }
    }

    Ok(TransportPlanCertificate {
        transport_cost,
        regularized_objective: transport_cost + eps * entropic_term,
        marginal_l1_error,
        iterations: iters,
        converged,
        plan,
    })
}

/// Pickands–Balkema–de Haan Peaks-Over-Threshold Generalized Pareto Distribution
/// (GPD) tail fit using deterministic Probability-Weighted Moments (PWM).
///
/// Strictly tagged `Color::Estimated`; fails closed to
/// [`GpdTailDisposition::EmpiricalMaxPlusWasserstein`] whenever exceedances
/// `N_u < MIN_GPD_EXCEEDANCES`, `sigma <= 0`, or estimated shape `xi >= 0.5`.
pub fn gpd_tail_certificate(
    samples: &[f64],
    threshold: f64,
    tail_confidence: f64,
    fallback_wasserstein_radius: f64,
    fallback_lipschitz_bound: f64,
) -> Result<GpdTailCertificate, TailRiskError> {
    if samples.is_empty() || samples.len() > MAX_TAIL_RISK_SAMPLES {
        return Err(TailRiskError::InvalidInput("invalid sample count"));
    }
    if samples.iter().any(|x| !x.is_finite())
        || !threshold.is_finite()
        || !tail_confidence.is_finite()
        || tail_confidence <= 0.0
        || tail_confidence >= 1.0
        || !fallback_wasserstein_radius.is_finite()
        || fallback_wasserstein_radius < 0.0
        || !fallback_lipschitz_bound.is_finite()
        || fallback_lipschitz_bound < 0.0
    {
        return Err(TailRiskError::NonFiniteOrOutOfDomain(
            "non-finite or out-of-domain GPD inputs",
        ));
    }

    let emp_max = samples
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let conservative_upper =
        emp_max + (fallback_wasserstein_radius * fallback_lipschitz_bound) / (1.0 - tail_confidence);

    let mut exceedances: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|&z| z > threshold)
        .map(|z| z - threshold)
        .collect();
    let n_u = exceedances.len();
    let p_u = (n_u as f64) / (samples.len() as f64);

    let est_color = Color::Estimated {
        estimator: "fs-uq:pot-gpd-pwm:v1".into(),
        dispersion: f64::INFINITY,
    };

    if n_u < MIN_GPD_EXCEEDANCES || p_u <= 0.0 {
        return Ok(GpdTailCertificate {
            tail_confidence,
            disposition: GpdTailDisposition::EmpiricalMaxPlusWasserstein {
                reason: "fewer than 20 threshold exceedances; GPD tail fit refused",
                empirical_max: emp_max,
                conservative_upper,
            },
            color: est_color,
        });
    }

    // Hosking & Wallis (1987) Probability-Weighted Moments (PWM):
    // a0 = mean(Y), a1 = (1 / N_u) * sum_{j=1}^{N_u} (1 - p_j) * Y_{(j)}
    // where p_j = (j - 0.35) / N_u (unbiased plotting position).
    exceedances.sort_by(f64::total_cmp);
    let a0 = exceedances.iter().sum::<f64>() / (n_u as f64);
    let mut a1 = 0.0;
    for (idx, &y) in exceedances.iter().enumerate() {
        let p_j = ((idx as f64) + 0.65) / (n_u as f64);
        a1 += (1.0 - p_j) * y;
    }
    a1 /= n_u as f64;

    if a0 <= 0.0 || a1 <= 0.0 || (a0 - a1).abs() <= 1e-15 {
        return Ok(GpdTailCertificate {
            tail_confidence,
            disposition: GpdTailDisposition::EmpiricalMaxPlusWasserstein {
                reason: "degenerate exceedance spread; GPD PWM fit refused",
                empirical_max: emp_max,
                conservative_upper,
            },
            color: est_color,
        });
    }

    // In Hosking-Wallis convention k = -xi = a0 / (a0 - 2 a1) - 2 => xi = 2 - a0 / (a0 - 2 a1).
    let denom = a0 - 2.0 * a1;
    if denom.abs() <= 1e-12 {
        return Ok(GpdTailCertificate {
            tail_confidence,
            disposition: GpdTailDisposition::EmpiricalMaxPlusWasserstein {
                reason: "singular PWM denominator; GPD tail fit refused",
                empirical_max: emp_max,
                conservative_upper,
            },
            color: est_color,
        });
    }
    let shape_xi = 2.0 - a0 / denom;
    let scale_sigma = (2.0 * a0 * a1) / denom;

    if !shape_xi.is_finite() || !scale_sigma.is_finite() || scale_sigma <= 0.0 || shape_xi >= 0.5 {
        return Ok(GpdTailCertificate {
            tail_confidence,
            disposition: GpdTailDisposition::EmpiricalMaxPlusWasserstein {
                reason: "estimated GPD shape xi >= 0.5 (infinite variance) or non-positive scale; refused",
                empirical_max: emp_max,
                conservative_upper,
            },
            color: est_color,
        });
    }

    // Return level at `tail_confidence` (valid for `1 - tail_confidence <= p_u`).
    let ratio = p_u / (1.0 - tail_confidence);
    if ratio < 1.0 {
        return Ok(GpdTailCertificate {
            tail_confidence,
            disposition: GpdTailDisposition::EmpiricalMaxPlusWasserstein {
                reason: "requested tail_confidence lies below empirical threshold exceedance probability",
                empirical_max: emp_max,
                conservative_upper,
            },
            color: est_color,
        });
    }

    let estimated_quantile = if shape_xi.abs() < 1e-8 {
        threshold + scale_sigma * det::ln(ratio)
    } else {
        let pow_term = det::exp(shape_xi * det::ln(ratio));
        threshold + (scale_sigma / shape_xi) * (pow_term - 1.0)
    };
    let estimated_cvar = (estimated_quantile + scale_sigma - shape_xi * threshold) / (1.0 - shape_xi);

    if !estimated_quantile.is_finite() || !estimated_cvar.is_finite() {
        return Ok(GpdTailCertificate {
            tail_confidence,
            disposition: GpdTailDisposition::EmpiricalMaxPlusWasserstein {
                reason: "GPD quantile/CVaR overflowed",
                empirical_max: emp_max,
                conservative_upper,
            },
            color: est_color,
        });
    }

    Ok(GpdTailCertificate {
        tail_confidence,
        disposition: GpdTailDisposition::Fitted {
            threshold,
            scale_sigma,
            shape_xi,
            exceedances: n_u,
            estimated_quantile,
            estimated_cvar,
        },
        color: est_color,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_robust::empirical_cvar;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn uniform(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    #[test]
    fn cvar_matches_fs_robust_and_tie_splitting() {
        let samples = vec![1.0, 2.0, 2.0, 2.0, 5.0, 9.0, 12.0];
        for &alpha in &[0.25, 0.5, 0.75, 0.9] {
            let ref_cvar = empirical_cvar(&samples, alpha).expect("fs_robust");
            let rep = weighted_cvar_with_adjoints(&samples, None, alpha).expect("weighted");
            assert!(
                (rep.cvar - ref_cvar.cvar()).abs() < 1e-13,
                "alpha={alpha} mine={} fs_robust={}",
                rep.cvar,
                ref_cvar.cvar()
            );
            assert!(rep.var <= rep.cvar + 1e-14);
            let w_sum: f64 = rep.adjoint_weights.iter().sum();
            assert!((w_sum - 1.0).abs() < 1e-13);
            let dot: f64 = rep
                .adjoint_weights
                .iter()
                .zip(&samples)
                .map(|(w, z)| w * z)
                .sum();
            assert!((dot - rep.cvar).abs() < 1e-12);
        }
    }

    #[test]
    fn cvar_adjoint_weights_finite_difference_check() {
        // Smooth parameterized loss z_i(x) = (x - c_i)^2 + 0.3 * i for distinct values at x = 1.7.
        let n = 15usize;
        let eval_z = |x: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let c = (i as f64) * 0.23;
                    (x - c) * (x - c) + 0.31 * (i as f64)
                })
                .collect()
        };
        let eval_dz = |x: f64| -> Vec<f64> {
            (0..n).map(|i| 2.0 * (x - (i as f64) * 0.23)).collect()
        };
        let x0 = 1.73;
        let h = 1e-6;
        let alpha = 0.8;
        let rep0 = weighted_cvar_with_adjoints(&eval_z(x0), None, alpha).expect("rep0");
        let rep_p = weighted_cvar_with_adjoints(&eval_z(x0 + h), None, alpha).expect("rep+");
        let rep_m = weighted_cvar_with_adjoints(&eval_z(x0 - h), None, alpha).expect("rep-");
        let fd = (rep_p.cvar - rep_m.cvar) / (2.0 * h);
        let adj: f64 = rep0
            .adjoint_weights
            .iter()
            .zip(eval_dz(x0))
            .map(|(w, g)| w * g)
            .sum();
        assert!((adj - fd).abs() < 1e-9, "adj={adj} vs fd={fd}");
    }

    #[test]
    fn wasserstein_dro_cvar_bounds_adversarial_shift_and_propagates_color() {
        let mut rng = SplitMix64::new(0xD00D_F00D_1234u64);
        let n = 64usize;
        let xi: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
        let lip = 2.5; // f(xi) = 2.5 * xi is exact 2.5-Lipschitz!
        let losses: Vec<f64> = xi.iter().map(|&u| lip * u).collect();
        let alpha = 0.9;
        let eps = 0.08;

        let colors = vec![
            Color::Verified { lo: 0.0, hi: 1.0 },
            Color::Estimated {
                estimator: "fs-uq:empirical-input-samples:v1".into(),
                dispersion: 0.1,
            },
        ];
        let (cert, _rep) =
            wasserstein_dro_cvar(&losses, None, alpha, eps, lip, &colors).expect("dro");
        // Weakest-input color must downgrade to Estimated (zero authority laundering!).
        assert!(matches!(cert.headline_color, Color::Estimated { .. }));

        // Construct 200 adversarial shifted distributions Q with W_1(Q, P_hat) <= eps.
        for _ in 0..200 {
            let mut delta: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
            let mean_abs = delta.iter().sum::<f64>() / (n as f64);
            let scale = (eps * 0.99) / mean_abs.max(1e-12);
            for d in &mut delta {
                *d *= scale;
            }
            let xi_shifted: Vec<f64> = xi.iter().zip(&delta).map(|(u, d)| u + d).collect();
            let w1 = wasserstein_1d_exact(&xi, None, &xi_shifted, None)
                .expect("w1")
                .w1;
            assert!(w1 <= eps + 1e-12);
            let shifted_losses: Vec<f64> = xi_shifted.iter().map(|&u| lip * u).collect();
            let shifted_cvar = weighted_cvar_with_adjoints(&shifted_losses, None, alpha)
                .expect("shifted")
                .cvar;
            assert!(
                shifted_cvar <= cert.dro_cvar_upper_bound + 1e-11,
                "DRO VIOLATION: shifted_cvar={shifted_cvar} > bound={}",
                cert.dro_cvar_upper_bound
            );
        }
    }

    #[test]
    fn sinkhorn_log_domain_stability_and_1d_exact_ot() {
        let a = vec![0.2, 0.5, 0.3];
        let b = vec![0.1, 0.4, 0.3, 0.2];
        let xs: [f64; 3] = [0.0, 1.0, 2.5];
        let ys: [f64; 4] = [0.2, 0.8, 2.0, 3.0];
        let mut cost = vec![0.0; 12];
        for i in 0..3 {
            for j in 0..4 {
                cost[i * 4 + j] = (xs[i] - ys[j]).abs();
            }
        }
        // Sharp regularization (0.005 vs max cost 3.0 -> exp(-600) would underflow naive Sinkhorn!).
        let budget = SinkhornBudget {
            reg_eps: 0.005,
            max_iters: 1500,
            tol: 1e-10,
            max_bytes: 1024 * 1024,
        };
        let cert = sinkhorn_entropic_ot(&a, &b, &cost, budget).expect("sinkhorn");
        assert!(cert.converged, "marginal_l1={}", cert.marginal_l1_error);
        assert!(cert.marginal_l1_error <= 1e-10);
        let exact = wasserstein_1d_exact(&xs, Some(&a), &ys, Some(&b)).expect("1d ot");
        // Entropic transport cost upper-bounds exact W_1 closely at small eps.
        assert!(cert.transport_cost >= exact.w1 - 1e-6);
        assert!((cert.transport_cost - exact.w1).abs() < 0.03);

        // Zero self-distance check.
        let self_ot = wasserstein_1d_exact(&xs, Some(&a), &xs, Some(&a)).expect("self");
        assert!(self_ot.w1 < 1e-14 && self_ot.w2 < 1e-14);
    }

    #[test]
    fn gpd_tail_fit_and_small_sample_fail_closed() {
        // Small exceedance count must fail closed.
        let small = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let rep = gpd_tail_certificate(&small, 3.0, 0.99, 0.1, 1.0).expect("gpd small");
        assert!(matches!(rep.color, Color::Estimated { .. }));
        assert!(matches!(
            rep.disposition,
            GpdTailDisposition::EmpiricalMaxPlusWasserstein { .. }
        ));

        // Synthetic exponential (xi = 0, sigma = 2.0) exceedances above threshold u = 0.0.
        let mut rng = SplitMix64::new(0xE17E_0001u64);
        let mut samples = Vec::with_capacity(600);
        for _ in 0..600 {
            let u = rng.uniform().clamp(1e-9, 1.0 - 1e-9);
            samples.push(-2.0 * det::ln(1.0 - u));
        }
        let fit = gpd_tail_certificate(&samples, 1.0, 0.99, 0.05, 1.0).expect("gpd fit");
        match fit.disposition {
            GpdTailDisposition::Fitted {
                scale_sigma,
                shape_xi,
                exceedances,
                estimated_quantile,
                estimated_cvar,
                ..
            } => {
                assert!(exceedances >= 200);
                assert!((scale_sigma - 2.0).abs() < 0.5, "sigma={scale_sigma}");
                assert!(shape_xi.abs() < 0.25, "xi={shape_xi}");
                assert!(estimated_cvar >= estimated_quantile);
            }
            other => panic!("expected Fitted GPD, got {other:?}"),
        }
    }

    #[test]
    fn tail_risk_dro_shift_audit_e2e() {
        let mut rng = SplitMix64::new(0x7A11_51F7u64);
        let n = 256usize;
        let xi_nom: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
        // Shifted environment (+0.04 drift on top half of inputs).
        let xi_shift: Vec<f64> = xi_nom
            .iter()
            .enumerate()
            .map(|(i, &u)| if i % 2 == 0 { u + 0.04 } else { u })
            .collect();
        let w1_shift = wasserstein_1d_exact(&xi_nom, None, &xi_shift, None)
            .expect("w1")
            .w1;
        // Nonlinear stress model f(u) = u + 0.5 u^2 on [0, 1.1] -> Lipschitz <= 2.1.
        let stress = |u: f64| u + 0.5 * u * u;
        let nom_losses: Vec<f64> = xi_nom.iter().map(|&u| stress(u)).collect();
        let shift_losses: Vec<f64> = xi_shift.iter().map(|&u| stress(u)).collect();

        let colors = [Color::Estimated {
            estimator: "fs-uq:256-sample-ensemble:v1".into(),
            dispersion: 0.05,
        }];
        let (dro, _) = wasserstein_dro_cvar(&nom_losses, None, 0.95, w1_shift * 1.05, 2.1, &colors)
            .expect("dro");
        let true_shifted_cvar = weighted_cvar_with_adjoints(&shift_losses, None, 0.95)
            .expect("shifted")
            .cvar;

        eprintln!(
            "TAIL_RISK_DRO_E2E alpha=0.95 emp_cvar={:.4} w1_shift={:.4} dro_bound={:.4} shifted_cvar={:.4} bound_held={}",
            dro.empirical_cvar,
            w1_shift,
            dro.dro_cvar_upper_bound,
            true_shifted_cvar,
            true_shifted_cvar <= dro.dro_cvar_upper_bound + 1e-12,
        );
        assert!(true_shifted_cvar <= dro.dro_cvar_upper_bound + 1e-12);
    }
}
