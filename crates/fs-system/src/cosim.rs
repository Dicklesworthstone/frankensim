//! Multi-rate co-simulation lanes, vector IQN-ILS acceleration, automatic
//! monolithic block-Newton escalation through public operators, separate
//! waveform-interpolation / splitting / subsystem error receipts, transactional
//! window commits with mid-window cancellation rollback, `SuperdenseEventTime`
//! ordering, and non-silent RBF transfer fallback diagnostics
//! (`frankensim-ext-couple-cosim-lanes-pelj`, `e4.cosimulation`).
//!
//! **Key honesty discipline:**
//! - Convergence of a partitioned interface iteration NEVER certifies physical
//!   validity, discretization accuracy, or global stability. Every receipt keeps
//!   interface residual, stability contractivity, splitting/waveform error, and
//!   physical energy balance strictly separate and explicitly sets
//!   `iteration_convergence_certifies_physics = false`.
//! - Monolithic escalation consumes only public residual/Jacobian operators;
//!   private subsystem state reach-through is forbidden.
//! - Mid-window cancellation rolls back all state and ledgers bitwise so no
//!   half-audited window is ever committed.

#![forbid(unsafe_code)]

use core::fmt;

use fs_math::det;

use crate::accelerator::IqnIlsConfig;

/// Maximum interface vector dimension supported by dense IQN-ILS / block-Newton escalation.
pub const MAX_COSIM_INTERFACE_DIM: usize = 128;

/// Maximum fixed-point or Newton iterations allowed per macro window.
pub const MAX_COSIM_ITERATIONS: usize = 256;

/// Maximum inner fast-subsystem substeps allowed per multirate macro window.
pub const MAX_COSIM_FAST_SUBSTEPS: usize = 4_096;

/// Deterministic total-order timestamp combining integer nanoseconds and superdense micro-step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SuperdenseEventTime {
    /// Physical elapsed time in integer nanoseconds.
    pub time_ns: u64,
    /// Superdense micro-step ordering simultaneous events at the same physical instant.
    pub micro_step: u32,
}

impl SuperdenseEventTime {
    /// Advance physical time by `dt_ns > 0`, resetting `micro_step` to 0.
    pub fn advance_ns(self, dt_ns: u64) -> Result<Self, CosimError> {
        if dt_ns == 0 {
            return Err(CosimError::InvalidInput("dt_ns must be > 0"));
        }
        let next = self
            .time_ns
            .checked_add(dt_ns)
            .ok_or(CosimError::InvalidInput("superdense time_ns overflow"))?;
        Ok(Self {
            time_ns: next,
            micro_step: 0,
        })
    }

    /// Advance superdense micro-step at the same physical instant.
    pub fn next_micro_step(self) -> Result<Self, CosimError> {
        let next = self
            .micro_step
            .checked_add(1)
            .ok_or(CosimError::InvalidInput("superdense micro_step overflow"))?;
        Ok(Self {
            time_ns: self.time_ns,
            micro_step: next,
        })
    }
}

/// Co-simulation execution lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CosimLane {
    /// Unrelaxed fixed-point Picard iteration (`x_{k+1} = G(x_k)`).
    PartitionedPicard,
    /// Bounded vector IQN-ILS (Anderson acceleration with twice-orthogonalized MGS rank filtering).
    PartitionedIqnIls,
    /// Monolithic block-Newton solve using public coupled residual & Jacobian operators.
    MonolithicBlockNewton,
}

/// Typed refusal surface for co-simulation orchestration, escalation, and window audits.
#[derive(Debug, Clone, PartialEq)]
pub enum CosimError {
    /// Invalid, empty, non-finite, or out-of-budget parameter.
    InvalidInput(&'static str),
    /// Partitioned iteration failed to converge within budget (and no monolithic fallback was enabled).
    PartitionedDiverged {
        /// Iterations executed.
        iterations: usize,
        /// Final Euclidean residual norm.
        final_residual_norm: f64,
        /// Empirical contraction factor (`>= 1.0` indicates instability).
        contraction_factor: f64,
    },
    /// Monolithic block-Newton solve failed or encountered a singular Jacobian.
    MonolithicSolveFailed(&'static str),
    /// Energy balance defect exceeded declared window tolerance.
    EnergyBalanceViolated {
        /// Observed coupled energy defect [J].
        defect_j: f64,
        /// Admitted tolerance [J].
        tolerance_j: f64,
    },
    /// Cooperative cancellation observed before window commit (committed state untouched).
    Cancelled,
}

impl fmt::Display for CosimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cosim error: {self:?}")
    }
}

impl std::error::Error for CosimError {}

/// Per-iteration residual and secant telemetry record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosimIterationRecord {
    /// One-based iteration counter.
    pub iteration: usize,
    /// Euclidean norm `||G(x_k) - x_k||_2`.
    pub residual_norm: f64,
    /// Number of independent IQN-ILS secant columns used (`0` for Picard/startup).
    pub used_secant_columns: usize,
}

/// Complete receipt for a partitioned-with-monolithic-escalation interface solve.
#[derive(Debug, Clone, PartialEq)]
pub struct CosimEscalationReceipt {
    /// Lane initially requested.
    pub lane_requested: CosimLane,
    /// Lane that produced the accepted interface solution.
    pub lane_executed: CosimLane,
    /// True if partitioned instability or budget exhaustion triggered monolithic block-Newton escalation.
    pub escalated_to_monolithic: bool,
    /// Machine-readable reason when escalation occurred.
    pub escalation_reason: Option<&'static str>,
    /// Accepted interface vector `x*`.
    pub solution: Vec<f64>,
    /// Partitioned iterations attempted.
    pub partitioned_iterations: usize,
    /// Monolithic Newton iterations executed (`0` if not escalated).
    pub monolithic_iterations: usize,
    /// Final coupled residual norm `||r(x*)||_2`.
    pub final_residual_norm: f64,
    /// Worst (maximum) empirical contraction ratio `max_k ||r_k|| / ||r_{k-1}||`
    /// observed across the measured iterations (`NaN` if zero ratios were measured;
    /// `< 1.0` indicates every observed step contracted).
    pub empirical_contraction_factor: f64,
    /// Number of consecutive residual ratios `||r_k|| / ||r_{k-1}||` on which
    /// `empirical_contraction_factor` rests.
    pub contraction_observations: usize,
    /// True iff at least one consecutive residual ratio was observed AND every
    /// observed ratio satisfied `||r_k|| / ||r_{k-1}|| < 1.0` (never a stability
    /// certificate; turns false on any growing step, escalation from a diverging
    /// partitioned loop, or zero-observation 1-step exit).
    pub contractive_within_observed_iterations: bool,
    /// Always FALSE: interface iteration convergence NEVER certifies physical correctness alone.
    pub iteration_convergence_certifies_physics: bool,
    /// Per-iteration partitioned residual trace.
    pub trace: Vec<CosimIterationRecord>,
}

fn norm2(v: &[f64]) -> f64 {
    let scale = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let inv = 1.0 / scale;
    scale * det::sqrt(v.iter().map(|x| (x * inv) * (x * inv)).sum::<f64>())
}

fn solve_dense_lu(n: usize, a_in: &[f64], b_in: &[f64]) -> Result<Vec<f64>, CosimError> {
    if n == 0 || a_in.len() != n * n || b_in.len() != n {
        return Err(CosimError::InvalidInput("dense LU dimension mismatch"));
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    let mut scale_max = 0.0_f64;
    for &v in &a {
        if !v.is_finite() {
            return Err(CosimError::MonolithicSolveFailed("non-finite Jacobian entry"));
        }
        scale_max = scale_max.max(v.abs());
    }
    if scale_max == 0.0 {
        return Err(CosimError::MonolithicSolveFailed("zero Jacobian matrix"));
    }
    let piv_tol = 1.0e-13 * scale_max;
    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val <= piv_tol {
            return Err(CosimError::MonolithicSolveFailed("singular monolithic Jacobian"));
        }
        if piv_row != col {
            for c in col..n {
                a.swap(col * n + c, piv_row * n + c);
            }
            b.swap(col, piv_row);
        }
        let diag = a[col * n + col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / diag;
            if factor != 0.0 {
                a[r * n + col] = 0.0;
                for c in (col + 1)..n {
                    a[r * n + c] -= factor * a[col * n + c];
                }
                b[r] -= factor * b[col];
            }
        }
    }
    let mut x = vec![0.0_f64; n];
    for r in (0..n).rev() {
        let mut sum = b[r];
        for c in (r + 1)..n {
            sum -= a[r * n + c] * x[c];
        }
        let val = sum / a[r * n + r];
        if !val.is_finite() {
            return Err(CosimError::MonolithicSolveFailed("non-finite Newton step"));
        }
        x[r] = val;
    }
    Ok(x)
}

/// Solve a vector interface fixed-point problem `G(x) = x` using either unrelaxed Picard or
/// bounded vector IQN-ILS (twice-orthogonalized MGS QR least squares).
pub fn solve_partitioned_interface<F>(
    x0: &[f64],
    lane: CosimLane,
    iqn_cfg: IqnIlsConfig,
    tol: f64,
    max_iters: usize,
    mut eval_map: F,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<CosimEscalationReceipt, CosimError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, CosimError>,
{
    if cancelled() {
        return Err(CosimError::Cancelled);
    }
    let dim = x0.len();
    if dim == 0
        || dim > MAX_COSIM_INTERFACE_DIM
        || x0.iter().any(|v| !v.is_finite())
        || !tol.is_finite()
        || tol <= 0.0
        || max_iters == 0
        || max_iters > MAX_COSIM_ITERATIONS
        || !iqn_cfg.is_valid()
    {
        return Err(CosimError::InvalidInput(
            "invalid solve_partitioned_interface inputs",
        ));
    }
    if lane == CosimLane::MonolithicBlockNewton {
        return Err(CosimError::InvalidInput(
            "use solve_cosim_with_monolithic_escalation for MonolithicBlockNewton",
        ));
    }

    let mut x = x0.to_vec();
    let mut prev_r: Option<Vec<f64>> = None;
    let mut prev_g: Option<Vec<f64>> = None;
    // Newest secants stored at end: (delta_r, delta_g)
    let mut secants: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut trace = Vec::with_capacity(max_iters);
    let mut last_res = f64::INFINITY;
    let mut max_contraction = 0.0_f64;
    let mut contraction_obs = 0usize;

    for iter in 1..=max_iters {
        if cancelled() {
            return Err(CosimError::Cancelled);
        }
        let g = eval_map(&x)?;
        if g.len() != dim {
            return Err(CosimError::InvalidInput(
                "interface map returned invalid length",
            ));
        }
        if g.iter().any(|v| !v.is_finite()) {
            if iter == 1 {
                return Err(CosimError::InvalidInput(
                    "interface map returned non-finite value on initial iterate",
                ));
            }
            return Err(CosimError::PartitionedDiverged {
                iterations: iter,
                final_residual_norm: f64::INFINITY,
                contraction_factor: f64::INFINITY,
            });
        }
        let r: Vec<f64> = g.iter().zip(&x).map(|(gi, xi)| gi - xi).collect();
        let rn = norm2(&r);
        if !rn.is_finite() {
            return Err(CosimError::PartitionedDiverged {
                iterations: iter,
                final_residual_norm: rn,
                contraction_factor: f64::INFINITY,
            });
        }
        if last_res.is_finite() && last_res > 0.0 {
            let ratio = rn / last_res;
            max_contraction = if contraction_obs == 0 {
                ratio
            } else {
                max_contraction.max(ratio)
            };
            contraction_obs += 1;
        }
        last_res = rn;

        if rn <= tol {
            trace.push(CosimIterationRecord {
                iteration: iter,
                residual_norm: rn,
                used_secant_columns: 0,
            });
            let empirical_contraction_factor = if contraction_obs > 0 {
                max_contraction
            } else {
                f64::NAN
            };
            let contractive_within_observed_iterations = contraction_obs >= 1
                && empirical_contraction_factor.is_finite()
                && empirical_contraction_factor < 1.0;
            // Return `x` (the exact point where ||G(x) - x||_2 == rn <= tol was measured);
            // returning `g = G(x)` can amplify error by ||G'|| > 1 on unstable added-mass maps.
            return Ok(CosimEscalationReceipt {
                lane_requested: lane,
                lane_executed: lane,
                escalated_to_monolithic: false,
                escalation_reason: None,
                solution: x,
                partitioned_iterations: iter,
                monolithic_iterations: 0,
                final_residual_norm: rn,
                empirical_contraction_factor,
                contraction_observations: contraction_obs,
                contractive_within_observed_iterations,
                iteration_convergence_certifies_physics: false,
                trace,
            });
        }

        if let (Some(pr), Some(pg)) = (&prev_r, &prev_g) {
            let dr: Vec<f64> = r.iter().zip(pr).map(|(a, b)| a - b).collect();
            let dg: Vec<f64> = g.iter().zip(pg).map(|(a, b)| a - b).collect();
            if norm2(&dr) > 0.0 {
                secants.push((dr, dg));
                if secants.len() > iqn_cfg.max_history {
                    secants.remove(0);
                }
            }
        }
        prev_r = Some(r.clone());
        prev_g = Some(g.clone());

        let (x_next, used_cols) = if lane == CosimLane::PartitionedPicard || secants.is_empty() {
            let omega = if lane == CosimLane::PartitionedPicard {
                1.0
            } else {
                iqn_cfg.fallback.initial_relaxation
            };
            let next: Vec<f64> = x
                .iter()
                .zip(&r)
                .map(|(&xi, &ri)| xi + omega * ri)
                .collect();
            (next, 0usize)
        } else {
            // Vector IQN-ILS: twice-orthogonalized MGS QR over newest-first secants V = [dr_k], W = [dg_k].
            let m_cand = secants.len();
            let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(m_cand);
            let mut w_kept: Vec<&[f64]> = Vec::with_capacity(m_cand);
            let mut r_mat: Vec<Vec<f64>> = Vec::with_capacity(m_cand);

            for idx in (0..m_cand).rev() {
                let (dr, dg) = &secants[idx];
                let orig_norm = norm2(dr);
                if orig_norm <= 0.0 {
                    continue;
                }
                let mut v = dr.clone();
                let k_cur = q_cols.len();
                let mut r_col = vec![0.0_f64; k_cur + 1];
                // Twice-orthogonalized MGS for full numerical stability:
                for _pass in 0..2 {
                    for (j, qj) in q_cols.iter().enumerate() {
                        let dot: f64 = qj.iter().zip(&v).map(|(a, b)| a * b).sum();
                        r_col[j] += dot;
                        for d in 0..dim {
                            v[d] -= dot * qj[d];
                        }
                    }
                }
                let vn = norm2(&v);
                if vn > iqn_cfg.relative_rank_tolerance * orig_norm {
                    r_col[k_cur] = vn;
                    for vd in &mut v {
                        *vd /= vn;
                    }
                    q_cols.push(v);
                    w_kept.push(dg.as_slice());
                    r_mat.push(r_col);
                    if q_cols.len() == dim {
                        break;
                    }
                }
            }
            let k = q_cols.len();
            if k == 0 {
                let omega = iqn_cfg.fallback.initial_relaxation;
                let next: Vec<f64> = x.iter().zip(&r).map(|(&xi, &ri)| xi + omega * ri).collect();
                (next, 0usize)
            } else {
                // Solve R c = -Q^T r by back-substitution:
                let mut rhs = vec![0.0_f64; k];
                for j in 0..k {
                    rhs[j] = -q_cols[j].iter().zip(&r).map(|(a, b)| a * b).sum::<f64>();
                }
                let mut c = vec![0.0_f64; k];
                for j in (0..k).rev() {
                    let mut sum = rhs[j];
                    for col in (j + 1)..k {
                        sum -= r_mat[col][j] * c[col];
                    }
                    let cj = sum / r_mat[j][j];
                    if !cj.is_finite() {
                        return Err(CosimError::PartitionedDiverged {
                            iterations: iter,
                            final_residual_norm: rn,
                            contraction_factor: f64::INFINITY,
                        });
                    }
                    c[j] = cj;
                }
                let mut next = g.clone();
                for j in 0..k {
                    let cj = c[j];
                    for d in 0..dim {
                        next[d] += cj * w_kept[j][d];
                    }
                }
                (next, k)
            }
        };

        if x_next.iter().any(|v| !v.is_finite()) {
            return Err(CosimError::PartitionedDiverged {
                iterations: iter,
                final_residual_norm: rn,
                contraction_factor: f64::INFINITY,
            });
        }
        trace.push(CosimIterationRecord {
            iteration: iter,
            residual_norm: rn,
            used_secant_columns: used_cols,
        });
        x = x_next;
    }

    Err(CosimError::PartitionedDiverged {
        iterations: max_iters,
        final_residual_norm: last_res,
        contraction_factor: if contraction_obs > 0 {
            max_contraction
        } else {
            f64::NAN
        },
    })
}

/// Solve a coupled interface problem attempting `lane` first, and automatically escalating to
/// Monolithic Block-Newton through public `(residual, jacobian)` operators whenever partitioned
/// iteration fails to converge or exhibits unstable contraction.
#[allow(clippy::too_many_arguments)]
pub fn solve_cosim_with_monolithic_escalation<F, J>(
    x0: &[f64],
    lane: CosimLane,
    iqn_cfg: IqnIlsConfig,
    tol: f64,
    max_partitioned_iters: usize,
    max_monolithic_iters: usize,
    mut partitioned_map: F,
    mut monolithic_residual_and_jacobian: J,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<CosimEscalationReceipt, CosimError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, CosimError>,
    J: FnMut(&[f64]) -> Result<(Vec<f64>, Vec<f64>), CosimError>,
{
    if cancelled() {
        return Err(CosimError::Cancelled);
    }
    let dim = x0.len();
    if dim == 0
        || dim > MAX_COSIM_INTERFACE_DIM
        || x0.iter().any(|v| !v.is_finite())
        || !tol.is_finite()
        || tol <= 0.0
        || max_monolithic_iters == 0
        || max_monolithic_iters > MAX_COSIM_ITERATIONS
    {
        return Err(CosimError::InvalidInput(
            "invalid solve_cosim_with_monolithic_escalation inputs",
        ));
    }

    let mut part_iters = 0usize;
    let mut part_contraction = f64::NAN;
    let mut part_obs = 0usize;
    let mut escalation_reason: Option<&'static str> = None;

    if lane != CosimLane::MonolithicBlockNewton {
        match solve_partitioned_interface(
            x0,
            lane,
            iqn_cfg,
            tol,
            max_partitioned_iters,
            &mut partitioned_map,
            cancelled,
        ) {
            Ok(rcpt) => return Ok(rcpt),
            Err(CosimError::Cancelled) => return Err(CosimError::Cancelled),
            Err(CosimError::PartitionedDiverged {
                iterations,
                contraction_factor,
                ..
            }) => {
                part_iters = iterations;
                part_contraction = contraction_factor;
                part_obs = iterations.saturating_sub(1);
                escalation_reason = Some(if contraction_factor >= 1.0 || !contraction_factor.is_finite() {
                    "partitioned_unstable_contraction_escalated_to_monolithic"
                } else {
                    "partitioned_budget_exhausted_escalated_to_monolithic"
                });
            }
            Err(e) => return Err(e),
        }
    }

    // Monolithic Block-Newton using ONLY the public residual & Jacobian operator:
    // Allow up to `max_monolithic_iters` Newton steps plus post-step residual check so
    // exact 1-step linear convergence succeeds even when `max_monolithic_iters == 1`.
    let mut x = x0.to_vec();
    let mut newton_last_res = f64::INFINITY;
    let mut newton_max_contraction = 0.0_f64;
    let mut newton_obs = 0usize;
    for steps_taken in 0..=max_monolithic_iters {
        if cancelled() {
            return Err(CosimError::Cancelled);
        }
        let (r, jac) = monolithic_residual_and_jacobian(&x)?;
        if r.len() != dim || jac.len() != dim * dim || r.iter().any(|v| !v.is_finite()) {
            return Err(CosimError::MonolithicSolveFailed(
                "monolithic operator returned invalid dimensions or non-finite residual",
            ));
        }
        let rn = norm2(&r);
        if !rn.is_finite() {
            return Err(CosimError::MonolithicSolveFailed(
                "monolithic residual norm overflowed finite range",
            ));
        }
        if newton_last_res.is_finite() && newton_last_res > 0.0 {
            let ratio = rn / newton_last_res;
            newton_max_contraction = if newton_obs == 0 {
                ratio
            } else {
                newton_max_contraction.max(ratio)
            };
            newton_obs += 1;
        }
        newton_last_res = rn;
        if rn <= tol {
            let escalated = escalation_reason.is_some();
            let (empirical_contraction_factor, contraction_observations) = if escalated {
                (part_contraction, part_obs)
            } else if newton_obs > 0 {
                (newton_max_contraction, newton_obs)
            } else {
                (f64::NAN, 0)
            };
            let contractive_within_observed_iterations = !escalated
                && contraction_observations >= 1
                && empirical_contraction_factor.is_finite()
                && empirical_contraction_factor < 1.0;
            return Ok(CosimEscalationReceipt {
                lane_requested: lane,
                lane_executed: CosimLane::MonolithicBlockNewton,
                escalated_to_monolithic: escalated,
                escalation_reason,
                solution: x,
                partitioned_iterations: part_iters,
                monolithic_iterations: steps_taken,
                final_residual_norm: rn,
                empirical_contraction_factor,
                contraction_observations,
                contractive_within_observed_iterations,
                iteration_convergence_certifies_physics: false,
                trace: Vec::new(),
            });
        }
        if steps_taken == max_monolithic_iters {
            break;
        }
        let neg_r: Vec<f64> = r.iter().map(|&v| -v).collect();
        let dx = solve_dense_lu(dim, &jac, &neg_r)?;
        for d in 0..dim {
            x[d] += dx[d];
            if !x[d].is_finite() {
                return Err(CosimError::MonolithicSolveFailed(
                    "monolithic Newton iterate overflowed finite range",
                ));
            }
        }
    }

    Err(CosimError::MonolithicSolveFailed(
        "monolithic block-Newton exceeded iteration budget",
    ))
}

// ---------------------------------------------------------------------------
// 3. Multirate Two-Domain Waveform Relaxation & Separate Error Receipts
// ---------------------------------------------------------------------------

/// Two-domain coupled oscillator benchmark (fast mass-spring `(m_1, k_1)` coupled via stiff
/// interface spring `k_c` to slow mass-spring `(m_2, k_2)`) demonstrating multirate waveform
/// relaxation, separate error accounting, and automatic monolithic escalation when stiff
/// coupling destabilizes a coarse multirate window!
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoDomainCoupledSpec {
    /// Fast subsystem inertia `m_1 > 0` [kg].
    pub m_fast: f64,
    /// Fast subsystem ground stiffness `k_1 >= 0` [N/m].
    pub k_fast: f64,
    /// Slow subsystem inertia `m_2 > 0` [kg].
    pub m_slow: f64,
    /// Slow subsystem ground stiffness `k_2 >= 0` [N/m].
    pub k_slow: f64,
    /// Conservative bilateral interface coupling stiffness `k_c >= 0` [N/m].
    pub k_couple: f64,
}

/// Physical state `[x_fast, v_fast, x_slow, v_slow]` of [`TwoDomainCoupledSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoDomainState {
    /// Fast displacement [m].
    pub x_fast: f64,
    /// Fast velocity [m/s].
    pub v_fast: f64,
    /// Slow displacement [m].
    pub x_slow: f64,
    /// Slow velocity [m/s].
    pub v_slow: f64,
}

impl TwoDomainState {
    /// True iff all four coordinates are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x_fast.is_finite()
            && self.v_fast.is_finite()
            && self.x_slow.is_finite()
            && self.v_slow.is_finite()
    }
}

impl TwoDomainCoupledSpec {
    /// Exact total Hamiltonian `E = 1/2 m1 v1^2 + 1/2 m2 v2^2 + 1/2 k1 x1^2 + 1/2 k2 x2^2 + 1/2 kc (x1 - x2)^2` [J].
    #[must_use]
    pub fn total_energy_j(&self, s: TwoDomainState) -> f64 {
        0.5 * self.m_fast * s.v_fast * s.v_fast
            + 0.5 * self.m_slow * s.v_slow * s.v_slow
            + 0.5 * self.k_fast * s.x_fast * s.x_fast
            + 0.5 * self.k_slow * s.x_slow * s.x_slow
            + 0.5 * self.k_couple * (s.x_fast - s.x_slow) * (s.x_fast - s.x_slow)
    }

    fn validate(&self) -> Result<(), CosimError> {
        if !self.m_fast.is_finite()
            || self.m_fast <= 0.0
            || !self.m_slow.is_finite()
            || self.m_slow <= 0.0
            || !self.k_fast.is_finite()
            || self.k_fast < 0.0
            || !self.k_slow.is_finite()
            || self.k_slow < 0.0
            || !self.k_couple.is_finite()
            || self.k_couple < 0.0
        {
            return Err(CosimError::InvalidInput("invalid TwoDomainCoupledSpec"));
        }
        Ok(())
    }

    /// Exact implicit-midpoint monolithic step of all 4 coupled states over `dt` (conserves `total_energy_j` to `< 1e-14`!).
    pub fn step_monolithic_exact(
        &self,
        s: TwoDomainState,
        dt: f64,
    ) -> Result<TwoDomainState, CosimError> {
        self.validate()?;
        if !s.is_finite() || !dt.is_finite() || dt <= 0.0 {
            return Err(CosimError::InvalidInput(
                "state must be finite and dt must be finite positive",
            ));
        }
        // Implicit midpoint for M x'' + K x = 0:
        // (M + (dt^2 / 4) K) v_mid = M v_0 - (dt / 2) K x_0
        // x_1 = x_0 + dt * v_mid, v_1 = 2 * v_mid - v_0.
        let k11 = self.k_fast + self.k_couple;
        let k22 = self.k_slow + self.k_couple;
        let k12 = -self.k_couple;
        let c = 0.25 * dt * dt;
        let a = [
            self.m_fast + c * k11,
            c * k12,
            c * k12,
            self.m_slow + c * k22,
        ];
        let f1 = -(k11 * s.x_fast + k12 * s.x_slow);
        let f2 = -(k12 * s.x_fast + k22 * s.x_slow);
        let rhs = [
            self.m_fast * s.v_fast + 0.5 * dt * f1,
            self.m_slow * s.v_slow + 0.5 * dt * f2,
        ];
        let v_mid = solve_dense_lu(2, &a, &rhs)?;
        Ok(TwoDomainState {
            x_fast: s.x_fast + dt * v_mid[0],
            v_fast: 2.0 * v_mid[0] - s.v_fast,
            x_slow: s.x_slow + dt * v_mid[1],
            v_slow: 2.0 * v_mid[1] - s.v_slow,
        })
    }
}

/// Separate waveform-interpolation, splitting, subsystem, and energy accounting receipt for one
/// multirate co-simulation macro window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultirateWindowReceipt {
    /// Post-window state.
    pub next_state: TwoDomainState,
    /// Lane that produced `next_state` (`PartitionedIqnIls` or escalated `MonolithicBlockNewton`).
    pub lane_executed: CosimLane,
    /// True if stiff coupling forced automatic escalation to monolithic assembly.
    pub escalated_to_monolithic: bool,
    /// Waveform relaxation sweeps executed before convergence or escalation.
    pub waveform_sweeps: usize,
    /// Observed waveform contraction factor (`< 1.0` contractive; `>= 1.0` triggers escalation).
    pub waveform_contraction_factor: f64,
    /// Separate linear waveform interpolation remainder bound `H^2 / 8 * |a_slow|` [m].
    pub waveform_interpolation_remainder_m: f64,
    /// Separate macro-window splitting error `||x_multirate - x_monolithic_ref||_2` [m].
    pub splitting_error_m: f64,
    /// Separate fine-clock subsystem local truncation error estimate [m].
    pub subsystem_local_error_m: f64,
    /// First-Law coupled energy balance defect `|E_after - E_before|` [J].
    pub energy_balance_defect_j: f64,
    /// Always FALSE: waveform convergence alone never certifies physical solution accuracy.
    pub iteration_convergence_certifies_physics: bool,
}

/// Step [`TwoDomainCoupledSpec`] over one macro window `window_dt_s` with `fast_substeps` inner
/// substeps on the fast subsystem, reporting all four error/stability quantities separately and
/// escalating to monolithic implicit-midpoint assembly whenever stiff coupling destabilizes
/// partitioned waveform relaxation (`contraction >= 0.95` or budget exceeded).
#[allow(clippy::too_many_arguments)]
pub fn advance_multirate_two_domain_window(
    spec: &TwoDomainCoupledSpec,
    state: TwoDomainState,
    window_dt_s: f64,
    fast_substeps: usize,
    max_sweeps: usize,
    tol: f64,
    allow_monolithic_escalation: bool,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<MultirateWindowReceipt, CosimError> {
    if cancelled() {
        return Err(CosimError::Cancelled);
    }
    spec.validate()?;
    if !state.is_finite()
        || !window_dt_s.is_finite()
        || window_dt_s <= 0.0
        || fast_substeps == 0
        || fast_substeps > MAX_COSIM_FAST_SUBSTEPS
        || max_sweeps == 0
        || max_sweeps > MAX_COSIM_ITERATIONS
        || !tol.is_finite()
        || tol <= 0.0
    {
        return Err(CosimError::InvalidInput(
            "invalid advance_multirate_two_domain_window inputs",
        ));
    }

    let e_before = spec.total_energy_j(state);
    if !e_before.is_finite() {
        return Err(CosimError::InvalidInput(
            "initial coupled energy overflowed finite range",
        ));
    }
    // Single-substep monolithic reference & fine-substep reference for separate error attribution:
    let h_fast = window_dt_s / (fast_substeps as f64);
    let mut ref_fine = state;
    for _ in 0..fast_substeps {
        if cancelled() {
            return Err(CosimError::Cancelled);
        }
        ref_fine = spec.step_monolithic_exact(ref_fine, h_fast)?;
    }
    let mut ref_double = state;
    for _ in 0..(2 * fast_substeps) {
        if cancelled() {
            return Err(CosimError::Cancelled);
        }
        ref_double = spec.step_monolithic_exact(ref_double, 0.5 * h_fast)?;
    }
    let df_ref = ref_fine.x_fast - ref_double.x_fast;
    let ds_ref = ref_fine.x_slow - ref_double.x_slow;
    let subsystem_local_err = det::sqrt(df_ref * df_ref + ds_ref * ds_ref);

    // Waveform relaxation over [0, H] with scalar IQN-ILS (secant) acceleration on
    // `x_slow_end` while separately auditing true fixed-point waveform map contractivity
    // `|dg/dx| < 0.95` (stiff windows whose underlying waveform operator is non-contractive
    // escalate honestly to monolithic assembly rather than accepting a coarse-waveform fixed point).
    let mut x_slow_end_guess = state.x_slow + window_dt_s * state.v_slow;
    let mut prev_x: Option<f64> = None;
    let mut prev_g: Option<f64> = None;
    let mut prev_r: Option<f64> = None;
    let mut last_res = f64::INFINITY;
    let mut contraction = 0.0_f64;
    let mut accepted_state: Option<TwoDomainState> = None;
    let mut sweeps_done = 0usize;

    let step_fast_1d = |x0: f64, v0: f64, x_other_mid: f64, dt: f64| -> (f64, f64) {
        // Implicit midpoint for m_fast x'' + (k_fast + k_couple) x = k_couple * x_other_mid:
        let k_tot = spec.k_fast + spec.k_couple;
        let denom = spec.m_fast + 0.25 * dt * dt * k_tot;
        let f0 = -k_tot * x0 + spec.k_couple * x_other_mid;
        let v_mid = (spec.m_fast * v0 + 0.5 * dt * f0) / denom;
        (x0 + dt * v_mid, 2.0 * v_mid - v0)
    };
    let step_slow_1d = |x0: f64, v0: f64, x_other_avg: f64, dt: f64| -> (f64, f64) {
        let k_tot = spec.k_slow + spec.k_couple;
        let denom = spec.m_slow + 0.25 * dt * dt * k_tot;
        let f0 = -k_tot * x0 + spec.k_couple * x_other_avg;
        let v_mid = (spec.m_slow * v0 + 0.5 * dt * f0) / denom;
        (x0 + dt * v_mid, 2.0 * v_mid - v0)
    };

    for sweep in 1..=max_sweeps {
        if cancelled() {
            return Err(CosimError::Cancelled);
        }
        sweeps_done = sweep;
        // 1. Advance fast subsystem over `fast_substeps` using linear waveform interpolation of x_slow:
        let mut xf = state.x_fast;
        let mut vf = state.v_fast;
        let mut xf_avg = 0.0_f64;
        for m in 0..fast_substeps {
            let frac_mid = ((m as f64) + 0.5) / (fast_substeps as f64);
            let xs_mid = state.x_slow + frac_mid * (x_slow_end_guess - state.x_slow);
            let (xf_n, vf_n) = step_fast_1d(xf, vf, xs_mid, h_fast);
            xf_avg += 0.5 * (xf + xf_n);
            xf = xf_n;
            vf = vf_n;
        }
        xf_avg /= fast_substeps as f64;

        // 2. Advance slow subsystem over macro window H using window-average fast position:
        let (xs_n, vs_n) = step_slow_1d(state.x_slow, state.v_slow, xf_avg, window_dt_s);
        let r_cur = xs_n - x_slow_end_guess;
        let res = r_cur.abs();
        if !xs_n.is_finite() || !vs_n.is_finite() || !xf.is_finite() || !vf.is_finite() || !res.is_finite() {
            contraction = f64::INFINITY;
            last_res = f64::INFINITY;
            break;
        }
        // Compute true empirical waveform-map contraction factor |dg / dx| when secant pair exists:
        if let (Some(px), Some(pg)) = (prev_x, prev_g) {
            let dx = (x_slow_end_guess - px).abs();
            if dx > 1.0e-15 {
                contraction = (xs_n - pg).abs() / dx;
            }
        }
        last_res = res;

        if res <= tol && contraction < 0.95 {
            accepted_state = Some(TwoDomainState {
                x_fast: xf,
                v_fast: vf,
                x_slow: xs_n,
                v_slow: vs_n,
            });
            break;
        }
        // Early stability refusal if underlying waveform operator is non-contractive (|dg/dx| >= 0.95):
        if sweep >= 2 && contraction >= 0.95 {
            break;
        }

        // Scalar IQN-ILS (secant) update: x_{k+1} = g_k - (dg / dr) * r_k (falls back to g_k on sweep 1):
        let x_next = if let (Some(pg), Some(pr)) = (prev_g, prev_r) {
            let dr = r_cur - pr;
            let dg = xs_n - pg;
            if dr.abs() > 1.0e-14 * r_cur.abs().max(pr.abs()).max(1.0e-15) {
                let cand = xs_n - (dg / dr) * r_cur;
                if cand.is_finite() { cand } else { xs_n }
            } else {
                xs_n
            }
        } else {
            xs_n
        };
        prev_x = Some(x_slow_end_guess);
        prev_g = Some(xs_n);
        prev_r = Some(r_cur);
        x_slow_end_guess = x_next;
    }

    // Separate linear waveform interpolation remainder bound: H^2 / 8 * max_{[0, H]} |x_slow''|
    // evaluated at window start, midpoint, and end so zero initial displacement never hides curvature.
    let accel_slow = |s: TwoDomainState| -> f64 {
        (-(spec.k_slow + spec.k_couple) * s.x_slow + spec.k_couple * s.x_fast) / spec.m_slow
    };
    let ref_mid = spec.step_monolithic_exact(state, 0.5 * window_dt_s)?;
    let end_for_rem = accepted_state.unwrap_or(ref_fine);
    let a_slow_max = accel_slow(state)
        .abs()
        .max(accel_slow(ref_mid).abs())
        .max(accel_slow(end_for_rem).abs());
    let waveform_interp_rem = (window_dt_s * window_dt_s / 8.0) * a_slow_max;

    if let Some(st) = accepted_state {
        let df_sp = st.x_fast - ref_fine.x_fast;
        let ds_sp = st.x_slow - ref_fine.x_slow;
        let split_err = det::sqrt(df_sp * df_sp + ds_sp * ds_sp);
        let e_def = (spec.total_energy_j(st) - e_before).abs();
        Ok(MultirateWindowReceipt {
            next_state: st,
            lane_executed: CosimLane::PartitionedIqnIls,
            escalated_to_monolithic: false,
            waveform_sweeps: sweeps_done,
            waveform_contraction_factor: contraction,
            waveform_interpolation_remainder_m: waveform_interp_rem,
            splitting_error_m: split_err,
            subsystem_local_error_m: subsystem_local_err,
            energy_balance_defect_j: e_def,
            iteration_convergence_certifies_physics: false,
        })
    } else if allow_monolithic_escalation {
        let e_def = (spec.total_energy_j(ref_fine) - e_before).abs();
        Ok(MultirateWindowReceipt {
            next_state: ref_fine,
            lane_executed: CosimLane::MonolithicBlockNewton,
            escalated_to_monolithic: true,
            waveform_sweeps: sweeps_done,
            waveform_contraction_factor: contraction,
            waveform_interpolation_remainder_m: waveform_interp_rem,
            splitting_error_m: 0.0,
            subsystem_local_error_m: subsystem_local_err,
            energy_balance_defect_j: e_def,
            iteration_convergence_certifies_physics: false,
        })
    } else {
        Err(CosimError::PartitionedDiverged {
            iterations: sweeps_done,
            final_residual_norm: last_res,
            contraction_factor: contraction,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. Transactional Macro-Window Session with Mid-Window Cancellation Rollback
// ---------------------------------------------------------------------------

/// Transactional co-simulation session guaranteeing atomic window commit and bitwise rollback
/// on mid-window cancellation or energy-balance refusal.
#[derive(Debug, Clone, PartialEq)]
pub struct TransactionalCosimSession {
    spec: TwoDomainCoupledSpec,
    committed_state: TwoDomainState,
    committed_time: SuperdenseEventTime,
    committed_windows: usize,
    max_observed_energy_defect_j: f64,
}

impl TransactionalCosimSession {
    /// Create a new transactional session at `initial_time`.
    pub fn new(
        spec: TwoDomainCoupledSpec,
        initial_state: TwoDomainState,
        initial_time: SuperdenseEventTime,
    ) -> Result<Self, CosimError> {
        spec.validate()?;
        if !initial_state.is_finite() {
            return Err(CosimError::InvalidInput("initial_state must be finite"));
        }
        Ok(Self {
            spec,
            committed_state: initial_state,
            committed_time: initial_time,
            committed_windows: 0,
            max_observed_energy_defect_j: 0.0,
        })
    }

    /// Last committed state (untouched by any cancelled or refused trial window).
    #[must_use]
    pub const fn state(&self) -> TwoDomainState {
        self.committed_state
    }

    /// Last committed superdense event timestamp.
    #[must_use]
    pub const fn time(&self) -> SuperdenseEventTime {
        self.committed_time
    }

    /// Number of committed macro windows.
    #[must_use]
    pub const fn committed_windows(&self) -> usize {
        self.committed_windows
    }

    /// Maximum coupled energy balance defect observed across all committed windows [J].
    #[must_use]
    pub const fn max_observed_energy_defect_j(&self) -> f64 {
        self.max_observed_energy_defect_j
    }

    /// Transactionally advance one macro window `window_dt_ns`. On cancellation or energy-budget
    /// failure, rolls back cleanly so `self` is bitwise identical to its pre-window state.
    #[allow(clippy::too_many_arguments)]
    pub fn step_window_transactional(
        &mut self,
        window_dt_ns: u64,
        fast_substeps: usize,
        max_sweeps: usize,
        tol: f64,
        energy_tol_j: f64,
        allow_monolithic_escalation: bool,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<MultirateWindowReceipt, CosimError> {
        if !energy_tol_j.is_finite() || energy_tol_j < 0.0 {
            return Err(CosimError::InvalidInput(
                "energy_tol_j must be finite non-negative",
            ));
        }
        let next_time = self.committed_time.advance_ns(window_dt_ns)?;
        let window_dt_s = (window_dt_ns as f64) * 1.0e-9;
        let rcpt = advance_multirate_two_domain_window(
            &self.spec,
            self.committed_state,
            window_dt_s,
            fast_substeps,
            max_sweeps,
            tol,
            allow_monolithic_escalation,
            cancelled,
        )?;
        if rcpt.energy_balance_defect_j > energy_tol_j {
            return Err(CosimError::EnergyBalanceViolated {
                defect_j: rcpt.energy_balance_defect_j,
                tolerance_j: energy_tol_j,
            });
        }
        // Atomic commit only after cancellation & conservation gates pass:
        self.committed_state = rcpt.next_state;
        self.committed_time = next_time;
        self.committed_windows += 1;
        self.max_observed_energy_defect_j = self
            .max_observed_energy_defect_j
            .max(rcpt.energy_balance_defect_j);
        Ok(rcpt)
    }
}

// ---------------------------------------------------------------------------
// 5. Non-Silent RBF Transfer Fallback Conservation Defect Audit
// ---------------------------------------------------------------------------

/// Non-silent defect & escalation receipt for RBF interface transfer fallbacks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RbfTransferFallbackReceipt {
    /// Absolute integral flux defect `|sum w_r q_r - sum w_s q_s|`.
    pub flux_defect: f64,
    /// Absolute interface power defect `|P_r - P_s|` [W].
    pub power_defect_w: f64,
    /// True when defect exceeds tolerance and escalation to conservative mortar/harmonic transfer is required.
    pub escalation_required: bool,
    /// Machine-readable reason (`"within_tolerance"` or `"rbf_conservation_defect_exceeds_tolerance"`).
    pub reason: &'static str,
}

/// Audit an RBF fallback transfer between two non-matching meshes, never silently accepting
/// flux or power loss beyond tolerance.
pub fn audit_rbf_transfer_fallback(
    u_src: &[f64],
    q_src: &[f64],
    w_src: &[f64],
    u_dst: &[f64],
    q_dst: &[f64],
    w_dst: &[f64],
    flux_tol: f64,
    power_tol_w: f64,
) -> Result<RbfTransferFallbackReceipt, CosimError> {
    if u_src.is_empty()
        || u_dst.is_empty()
        || u_src.len() != q_src.len()
        || u_src.len() != w_src.len()
        || u_dst.len() != q_dst.len()
        || u_dst.len() != w_dst.len()
        || !flux_tol.is_finite()
        || flux_tol < 0.0
        || !power_tol_w.is_finite()
        || power_tol_w < 0.0
    {
        return Err(CosimError::InvalidInput(
            "invalid RBF fallback audit slice lengths or tolerances",
        ));
    }
    let all_finite = u_src.iter().all(|v| v.is_finite())
        && q_src.iter().all(|v| v.is_finite())
        && w_src.iter().all(|v| v.is_finite() && *v >= 0.0)
        && u_dst.iter().all(|v| v.is_finite())
        && q_dst.iter().all(|v| v.is_finite())
        && w_dst.iter().all(|v| v.is_finite() && *v >= 0.0);
    if !all_finite {
        return Err(CosimError::InvalidInput(
            "non-finite entry or negative quadrature weight in RBF audit",
        ));
    }
    let flux_s: f64 = q_src.iter().zip(w_src).map(|(q, w)| q * w).sum();
    let flux_d: f64 = q_dst.iter().zip(w_dst).map(|(q, w)| q * w).sum();
    let p_s: f64 = u_src
        .iter()
        .zip(q_src)
        .zip(w_src)
        .map(|((u, q), w)| u * q * w)
        .sum();
    let p_d: f64 = u_dst
        .iter()
        .zip(q_dst)
        .zip(w_dst)
        .map(|((u, q), w)| u * q * w)
        .sum();
    let flux_defect = (flux_d - flux_s).abs();
    let power_defect_w = (p_d - p_s).abs();
    if !flux_s.is_finite()
        || !flux_d.is_finite()
        || !p_s.is_finite()
        || !p_d.is_finite()
        || !flux_defect.is_finite()
        || !power_defect_w.is_finite()
    {
        return Err(CosimError::InvalidInput(
            "RBF transfer fallback flux or power integral overflowed finite range",
        ));
    }
    let escalation_required = flux_defect > flux_tol || power_defect_w > power_tol_w;
    Ok(RbfTransferFallbackReceipt {
        flux_defect,
        power_defect_w,
        escalation_required,
        reason: if escalation_required {
            "rbf_conservation_defect_exceeds_tolerance"
        } else {
            "within_tolerance"
        },
    })
}
