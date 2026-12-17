//! Weak-constraint nonlinear variational assimilation (4D-Var) over transient
//! dynamics, driven by `fs-ascent::LbfgsState` behind a mandatory central
//! finite-difference gradient-verification gate (bead
//! `frankensim-extreal-program-f85xj.12.5`).
//!
//! ## Formulation
//!
//! Optimizes the joint control vector `z = [x_0; eta_1; ...; eta_K]` where
//! `x_k = M_k(x_{k-1}) + eta_k` for `k = 1..=K`, minimizing the weak-constraint
//! cost functional:
//!
//! ```text
//! J(x_0, eta) = 0.5 * ||(x_0 - x_b) / sigma_b||_2^2
//!             + 0.5 * sum_{k=1..K} ||eta_k / sigma_q||_2^2
//!             + 0.5 * sum_{j} ((h_j(x_{k_j}) - y_j) / sigma_{r,j})^2
//! ```
//!
//! ## Safety & honesty invariants
//!
//! - **Mandatory gradient-verification gate:** Before L-BFGS takes a single
//!   step, central finite differences independently verify the supplied reverse
//!   adjoint gradient along deterministic coordinate and coupled directions.
//!   Any mismatch above `grad_check_rel_tol` refuses the assimilation with
//!   [`VariationalError::GradientCheckFailed`] — no unverified adjoint drives
//!   an update.
//! - **Non-convergence refusal:** Under `require_convergence = true`,
//!   exhausting iteration/eval budgets before meeting `grad_tol` returns
//!   [`VariationalError::NotConverged`] instead of emitting a false posterior.
//! - **Resumable checkpoints:** Callers may run bounded chunks via
//!   [`run_weak_constraint_4dvar_chunk`], retaining a content-addressed
//!   [`VariationalCheckpoint`] whose digest guards against checkpoint
//!   corruption on resume.
//! - **No-claim boundary:** Every posterior carries [`Color::Estimated`] —
//!   synthetic recovery or optimization convergence does not certify real-world
//!   calibration or identifiability.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fs_ascent::{LbfgsError, LbfgsState, StopReason, StopRule};
use fs_blake3::hash_domain;
use fs_evidence::Color;
use fs_exec::Cx;

use super::ensemble::{Ensemble, EnsembleControl, EnsembleError};

const VAR_RECEIPT_DOMAIN: &str = "frankensim.fs_assimilate.variational_4dvar.receipt.v1";
const VAR_CHECKPOINT_DOMAIN: &str = "frankensim.fs_assimilate.variational_4dvar.checkpoint.v1";
const CROSS_METHOD_DOMAIN: &str = "frankensim.fs_assimilate.enkf_4dvar_agreement.v1";

/// Canonical no-claim boundary attached to every 4D-Var receipt.
pub const VARIATIONAL_NO_CLAIM: &str = "Weak-constraint 4D-Var MAP estimate under declared background, model-error, and observation covariances; convergence does not certify real-system calibration or identifiability.";

/// Typed error surface for weak-constraint 4D-Var assimilation.
#[derive(Debug, Clone, PartialEq)]
pub enum VariationalError {
    /// Invalid problem shape, parameter, or duplicate observation ID.
    InvalidInput(String),
    /// Supplied dynamics or observation callback failed.
    ModelFailure {
        /// Execution stage that returned the callback error.
        stage: &'static str,
        /// Callback error message.
        detail: String,
    },
    /// Non-finite objective, state, or gradient encountered.
    NonFinite {
        /// Execution stage where non-finite arithmetic occurred.
        stage: &'static str,
    },
    /// Mandatory pre-trust finite-difference gradient check failed.
    GradientCheckFailed {
        /// Worst observed relative discrepancy.
        max_rel_err: f64,
        /// Configured relative tolerance.
        tol: f64,
        /// Probe label (coordinate index or dense directional probe).
        worst_probe: String,
        /// Supplied adjoint directional derivative.
        analytic: f64,
        /// Independent central finite-difference directional derivative.
        finite_diff: f64,
    },
    /// L-BFGS failed or returned a numerical/line-search error.
    OptimizerFailure(String),
    /// Budget or iteration cap reached before meeting convergence tolerance.
    NotConverged {
        /// Terminal L-BFGS stop reason.
        reason: StopReason,
        /// Final infinity-norm gradient `||g||_inf`.
        grad_norm_inf: f64,
        /// Configured gradient tolerance.
        grad_tol: f64,
        /// Total L-BFGS iterations completed.
        iters: usize,
        /// Total objective evaluations consumed.
        evals: usize,
    },
    /// Checkpoint content digest did not match its payload (corrupted checkpoint).
    CorruptCheckpoint {
        /// Digest recorded inside the supplied checkpoint.
        expected: String,
        /// Digest recomputed from the checkpoint payload.
        actual: String,
    },
    /// Cooperative cancellation requested via `fs_exec::Cx`.
    Cancelled,
}

impl core::fmt::Display for VariationalError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid 4D-Var input: {msg}"),
            Self::ModelFailure { stage, detail } => {
                write!(f, "4D-Var model failure at {stage}: {detail}")
            }
            Self::NonFinite { stage } => write!(f, "non-finite value at {stage}"),
            Self::GradientCheckFailed {
                max_rel_err,
                tol,
                worst_probe,
                analytic,
                finite_diff,
            } => write!(
                f,
                "4D-Var gradient-verification gate refused update: probe {worst_probe} rel_err={max_rel_err:.3e} > tol={tol:.3e} (analytic={analytic:.6e}, fd={finite_diff:.6e})"
            ),
            Self::OptimizerFailure(msg) => write!(f, "4D-Var L-BFGS failure: {msg}"),
            Self::NotConverged {
                reason,
                grad_norm_inf,
                grad_tol,
                iters,
                evals,
            } => write!(
                f,
                "4D-Var did not converge (reason={reason:?}, ||g||_inf={grad_norm_inf:.3e} > tol={grad_tol:.3e}, iters={iters}, evals={evals})"
            ),
            Self::CorruptCheckpoint { expected, actual } => write!(
                f,
                "corrupt 4D-Var checkpoint digest: expected {expected}, computed {actual}"
            ),
            Self::Cancelled => write!(f, "4D-Var assimilation cancelled"),
        }
    }
}

impl std::error::Error for VariationalError {}

/// Forward transient model plus its reverse-mode vector-Jacobian product (VJP).
pub trait TransientDynamics {
    /// Advance state from `step - 1` to `step` (`step` in `1..=num_steps`):
    /// computes `next = M_step(state)`.
    fn step_forward(&self, step: usize, state: &[f64], next: &mut [f64]) -> Result<(), String>;

    /// Reverse-mode adjoint VJP at `step` (`1..=num_steps`), evaluated at
    /// primal `state` (`x_{step-1}`): computes `adj_prev = (dM_step/dx)^T adj_next`.
    fn step_adjoint_vjp(
        &self,
        step: usize,
        state: &[f64],
        adj_next: &[f64],
        adj_prev: &mut [f64],
    ) -> Result<(), String>;
}

/// Scalar observation operator plus its exact gradient wrt state `x`.
pub trait VariationalObsOperator {
    /// Predict scalar reading `h(obs_id, step, state)`.
    fn predict(&self, obs_id: u64, step: usize, state: &[f64]) -> Result<f64, String>;

    /// Compute exact gradient `dh/dx` into `out_grad` (same length as `state`).
    fn adjoint_grad(
        &self,
        obs_id: u64,
        step: usize,
        state: &[f64],
        out_grad: &mut [f64],
    ) -> Result<(), String>;
}

/// One scalar observation in the assimilation window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VariationalObservation {
    /// Unique observation ID (duplicate IDs are strictly refused to prevent observation reuse).
    pub id: u64,
    /// Discrete time index in `0..=num_steps`.
    pub step: usize,
    /// Measured value `y_j`.
    pub value: f64,
    /// Strictly positive observation noise standard deviation `sigma_{r,j}`.
    pub sigma: f64,
}

/// Weak-constraint 4D-Var problem specification.
#[derive(Debug, Clone, PartialEq)]
pub struct WeakConstraint4dVarSpec {
    /// State dimension `n` (governed by `max_control_dim`, not hardcoded to 256).
    pub state_dim: usize,
    /// Number of forward dynamics steps `K >= 1`.
    pub num_steps: usize,
    /// Prior background initial state `x_b` (length `n`).
    pub background: Vec<f64>,
    /// Strictly positive marginal background std `sigma_b` (length `n`).
    pub background_std: Vec<f64>,
    /// Strictly positive weak-constraint model-error std `sigma_q` per step (length `n`).
    pub model_error_std: Vec<f64>,
    /// Observations across `0..=num_steps` (may be empty — yields zero-update background!).
    pub observations: Vec<VariationalObservation>,
}

/// Resource, gradient-gate, and convergence settings for 4D-Var.
#[derive(Debug, Clone, PartialEq)]
pub struct VariationalConfig {
    /// Hard cap on total control dimension `(num_steps + 1) * state_dim`.
    pub max_control_dim: usize,
    /// L-BFGS history length (`m`).
    pub lbfgs_memory: usize,
    /// Maximum L-BFGS iterations in this run/chunk.
    pub max_iters: usize,
    /// Maximum objective+gradient evaluations in this run/chunk.
    pub max_evals: usize,
    /// Infinity-norm gradient convergence tolerance `||g||_inf <= grad_tol`.
    pub grad_tol: f64,
    /// Central finite-difference perturbation step for mandatory pre-trust gradcheck.
    pub grad_check_step: f64,
    /// Maximum admitted relative discrepancy between adjoint and central FD gradient.
    pub grad_check_rel_tol: f64,
    /// Number of deterministic coordinate probes when `control_dim > max_full_grad_probes`.
    pub max_grad_probes: usize,
    /// When `true`, non-convergence returns `Err(VariationalError::NotConverged)` instead of
    /// accepting a non-converged state.
    pub require_convergence: bool,
}

impl Default for VariationalConfig {
    fn default() -> Self {
        Self {
            max_control_dim: 16_384,
            lbfgs_memory: 10,
            max_iters: 120,
            max_evals: 400,
            grad_tol: 1e-6,
            grad_check_step: 1e-6,
            grad_check_rel_tol: 1e-5,
            max_grad_probes: 32,
            require_convergence: true,
        }
    }
}

/// Receipt from the mandatory pre-trust central finite-difference gradient gate.
#[derive(Debug, Clone, PartialEq)]
pub struct GradCheckReceipt {
    /// Number of independent probes verified (coordinate + coupled directional probes).
    pub probes_checked: usize,
    /// Worst observed relative error across all probes.
    pub max_rel_err: f64,
    /// Admitted relative tolerance.
    pub tol: f64,
    /// Whether the gate passed.
    pub passed: bool,
}

/// Content-addressed checkpoint enabling pause/resume with corruption detection.
#[derive(Debug, Clone, PartialEq)]
pub struct VariationalCheckpoint {
    /// State dimension `n`.
    pub state_dim: usize,
    /// Number of dynamics steps `K`.
    pub num_steps: usize,
    /// Current control vector `z = [x_0; eta_1; ...; eta_K]`.
    pub control_vector: Vec<f64>,
    /// Cumulative L-BFGS iterations completed before pause.
    pub cumulative_iters: usize,
    /// Cumulative objective evaluations consumed before pause.
    pub cumulative_evals: usize,
    /// Objective value at pause.
    pub cost: f64,
    /// Infinity-norm gradient at pause.
    pub grad_norm_inf: f64,
    /// Domain-separated BLAKE3 integrity digest over all checkpoint fields.
    pub digest_hex: String,
}

impl VariationalCheckpoint {
    /// Compute canonical integrity digest for this checkpoint's fields.
    #[must_use]
    pub fn compute_digest(&self) -> String {
        let mut buf = Vec::with_capacity(self.control_vector.len() * 8 + 64);
        buf.extend_from_slice(&(self.state_dim as u64).to_le_bytes());
        buf.extend_from_slice(&(self.num_steps as u64).to_le_bytes());
        buf.extend_from_slice(&(self.cumulative_iters as u64).to_le_bytes());
        buf.extend_from_slice(&(self.cumulative_evals as u64).to_le_bytes());
        buf.extend_from_slice(&canonical_zero(self.cost).to_bits().to_le_bytes());
        buf.extend_from_slice(&canonical_zero(self.grad_norm_inf).to_bits().to_le_bytes());
        for &v in &self.control_vector {
            buf.extend_from_slice(&canonical_zero(v).to_bits().to_le_bytes());
        }
        hash_domain(VAR_CHECKPOINT_DOMAIN, &buf).to_hex()
    }

    /// Validate that the stored digest matches the checkpoint payload.
    pub fn verify(&self) -> Result<(), VariationalError> {
        let actual = self.compute_digest();
        if actual != self.digest_hex {
            return Err(VariationalError::CorruptCheckpoint {
                expected: self.digest_hex.clone(),
                actual,
            });
        }
        Ok(())
    }
}

/// Decomposed cost-function components at any control point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostBreakdown {
    /// Background penalty `0.5 * ||(x_0 - x_b) / sigma_b||^2`.
    pub background_cost: f64,
    /// Weak-constraint model-error penalty `0.5 * sum_k ||eta_k / sigma_q||^2`.
    pub model_error_cost: f64,
    /// Observation misfit `0.5 * sum_j ((h_j(x) - y_j) / sigma_{r,j})^2`.
    pub observation_cost: f64,
    /// Total cost `background + model_error + observation`.
    pub total_cost: f64,
}

/// Completed weak-constraint 4D-Var assimilation receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct VariationalReceipt {
    /// Always `Color::Estimated`.
    pub authority_color: Color,
    /// Explicit no-claim notice.
    pub no_claim_notice: &'static str,
    /// Initial cost breakdown before optimization.
    pub initial_cost: CostBreakdown,
    /// Final cost breakdown after optimization.
    pub final_cost: CostBreakdown,
    /// Mandatory pre-trust gradient-verification receipt.
    pub grad_check: GradCheckReceipt,
    /// Assimilated trajectory `[x_0, x_1, ..., x_K]` (length `num_steps + 1`, each length `state_dim`).
    pub trajectory: Vec<Vec<f64>>,
    /// Recovered weak-constraint model-error increments `[eta_1, ..., eta_K]`.
    pub model_errors: Vec<Vec<f64>>,
    /// Final infinity-norm gradient `||g||_inf`.
    pub final_grad_norm_inf: f64,
    /// Terminal L-BFGS stop reason.
    pub stop_reason: StopReason,
    /// Total L-BFGS iterations across all chunks.
    pub total_iters: usize,
    /// Total objective/gradient evaluations across all chunks.
    pub total_evals: usize,
    /// Domain-separated BLAKE3 receipt digest.
    pub receipt_digest_hex: String,
}

/// Result of a bounded chunk call (either converged receipt or resumable checkpoint).
#[derive(Debug, Clone, PartialEq)]
pub enum VariationalChunkOutcome {
    /// Converged to tolerance; posterior receipt emitted.
    Converged(VariationalReceipt),
    /// Chunk iteration cap reached cleanly; caller may resume from checkpoint.
    Paused(VariationalCheckpoint),
}

/// Cross-method agreement comparison between EnSRF and Weak-Constraint 4D-Var
/// on the same transient twin fixture (model-form evidence).
#[derive(Debug, Clone, PartialEq)]
pub struct CrossMethodAgreementReceipt {
    /// Always `Color::Estimated`.
    pub authority_color: Color,
    /// State dimension compared.
    pub dimension: usize,
    /// RMS discrepancy `||x_4dvar - x_enkf_mean||_2 / sqrt(n)`.
    pub rms_discrepancy: f64,
    /// Maximum component discrepancy `||x_4dvar - x_enkf_mean||_inf`.
    pub max_abs_discrepancy: f64,
    /// RMS ensemble posterior spread at the comparison time.
    pub enkf_rms_spread: f64,
    /// Ratio `rms_discrepancy / enkf_rms_spread` (<= 1.5 indicates consistent posteriors).
    pub discrepancy_to_spread_ratio: f64,
    /// Fraction of components where `|x_4dvar - x_enkf_mean| <= 2 * sigma_enkf`.
    pub agreement_within_2sigma: f64,
    /// Explicit model-form evidence note.
    pub note: &'static str,
    /// Domain-separated BLAKE3 digest.
    pub digest_hex: String,
}

/// Solve weak-constraint nonlinear 4D-Var from background initial guess
/// `(x_0 = x_b, eta = 0)` to convergence, enforcing the mandatory pre-trust
/// central-FD gradient gate.
pub fn solve_weak_constraint_4dvar<D, O>(
    spec: &WeakConstraint4dVarSpec,
    dynamics: &D,
    obs_op: &O,
    cfg: &VariationalConfig,
    cx: &Cx<'_>,
) -> Result<VariationalReceipt, VariationalError>
where
    D: TransientDynamics,
    O: VariationalObsOperator,
{
    match run_weak_constraint_4dvar_chunk(spec, dynamics, obs_op, cfg, None, cx)? {
        VariationalChunkOutcome::Converged(receipt) => Ok(receipt),
        VariationalChunkOutcome::Paused(cp) => Err(VariationalError::NotConverged {
            reason: StopReason::IterationCap,
            grad_norm_inf: cp.grad_norm_inf,
            grad_tol: cfg.grad_tol,
            iters: cp.cumulative_iters,
            evals: cp.cumulative_evals,
        }),
    }
}

/// Run one bounded chunk of weak-constraint 4D-Var (either starting fresh when
/// `resume == None` or resuming from a verified [`VariationalCheckpoint`]).
pub fn run_weak_constraint_4dvar_chunk<D, O>(
    spec: &WeakConstraint4dVarSpec,
    dynamics: &D,
    obs_op: &O,
    cfg: &VariationalConfig,
    resume: Option<&VariationalCheckpoint>,
    cx: &Cx<'_>,
) -> Result<VariationalChunkOutcome, VariationalError>
where
    D: TransientDynamics,
    O: VariationalObsOperator,
{
    validate_spec_and_config(spec, cfg)?;
    cx.checkpoint().map_err(|_| VariationalError::Cancelled)?;

    let n = spec.state_dim;
    let k_steps = spec.num_steps;
    let ctrl_dim = (k_steps + 1) * n;

    // Group observations by step (canonical order by obs.id within each step so
    // observation ordering permutations produce bit-identical cost & gradients!).
    let mut obs_by_step: Vec<Vec<VariationalObservation>> = vec![Vec::new(); k_steps + 1];
    for &obs in &spec.observations {
        obs_by_step[obs.step].push(obs);
    }
    for bucket in &mut obs_by_step {
        bucket.sort_by_key(|o| o.id);
    }

    let (initial_z, prior_iters, prior_evals) = match resume {
        Some(cp) => {
            cp.verify()?;
            if cp.state_dim != n || cp.num_steps != k_steps || cp.control_vector.len() != ctrl_dim {
                return Err(VariationalError::InvalidInput(
                    "checkpoint dimensions do not match 4D-Var spec".to_owned(),
                ));
            }
            if cp.control_vector.iter().any(|v| !v.is_finite()) {
                return Err(VariationalError::NonFinite {
                    stage: "checkpoint_control_vector",
                });
            }
            (
                cp.control_vector.clone(),
                cp.cumulative_iters,
                cp.cumulative_evals,
            )
        }
        None => {
            let mut z0 = vec![0.0; ctrl_dim];
            z0[..n].copy_from_slice(&spec.background);
            (z0, 0, 0)
        }
    };

    // MANDATORY pre-trust gradient-verification gate BEFORE L-BFGS takes a single step!
    let grad_check = verify_adjoint_gradient(spec, &obs_by_step, dynamics, obs_op, &initial_z, cfg, cx)?;

    let (initial_cost, _, _) =
        eval_forward_and_adjoint(spec, &obs_by_step, dynamics, obs_op, &initial_z, cx)?;

    let stop_rule = StopRule::Any(vec![
        StopRule::GradNorm(cfg.grad_tol),
        StopRule::Budget(cfg.max_evals),
    ]);

    let mut eval_fg = |z: &[f64]| -> Result<(f64, Vec<f64>), VariationalError> {
        cx.checkpoint().map_err(|_| VariationalError::Cancelled)?;
        let (breakdown, grad, _) =
            eval_forward_and_adjoint(spec, &obs_by_step, dynamics, obs_op, z, cx)?;
        Ok((breakdown.total_cost, grad))
    };

    let mut state = LbfgsState::try_new(&initial_z, cfg.lbfgs_memory, &mut eval_fg)
        .map_err(map_lbfgs_error)?;

    // Check if already at stationary point (e.g. zero observations -> background is exact optimum).
    let init_grad_inf = inf_norm(&state.g);
    let terminal_reason = if init_grad_inf <= cfg.grad_tol {
        StopReason::GradNorm
    } else {
        let report = state
            .try_run(&mut eval_fg, &stop_rule, cfg.max_iters, cfg.max_evals)
            .map_err(map_lbfgs_error)?;
        report.reason
    };

    let final_grad_inf = inf_norm(&state.g);
    let total_iters = prior_iters + state.iters;
    let total_evals = prior_evals + state.evals;

    let converged = final_grad_inf <= cfg.grad_tol;
    if !converged {
        if !cfg.require_convergence && terminal_reason == StopReason::IterationCap {
            let mut cp = VariationalCheckpoint {
                state_dim: n,
                num_steps: k_steps,
                control_vector: state.x.iter().map(|&v| canonical_zero(v)).collect(),
                cumulative_iters: total_iters,
                cumulative_evals: total_evals,
                cost: canonical_zero(state.f),
                grad_norm_inf: canonical_zero(final_grad_inf),
                digest_hex: String::new(),
            };
            cp.digest_hex = cp.compute_digest();
            return Ok(VariationalChunkOutcome::Paused(cp));
        }
        return Err(VariationalError::NotConverged {
            reason: terminal_reason,
            grad_norm_inf: canonical_zero(final_grad_inf),
            grad_tol: cfg.grad_tol,
            iters: total_iters,
            evals: total_evals,
        });
    }

    let (final_cost, _, trajectory) =
        eval_forward_and_adjoint(spec, &obs_by_step, dynamics, obs_op, &state.x, cx)?;

    let mut model_errors = Vec::with_capacity(k_steps);
    for k in 1..=k_steps {
        model_errors.push(
            state.x[k * n..(k + 1) * n]
                .iter()
                .map(|&v| canonical_zero(v))
                .collect(),
        );
    }

    let mut hash_buf = Vec::with_capacity(state.x.len() * 8 + 128);
    hash_buf.extend_from_slice(&(n as u64).to_le_bytes());
    hash_buf.extend_from_slice(&(k_steps as u64).to_le_bytes());
    hash_buf.extend_from_slice(&final_cost.total_cost.to_bits().to_le_bytes());
    hash_buf.extend_from_slice(&canonical_zero(final_grad_inf).to_bits().to_le_bytes());
    hash_buf.extend_from_slice(&(total_iters as u64).to_le_bytes());
    hash_buf.extend_from_slice(&(total_evals as u64).to_le_bytes());
    for frame in &trajectory {
        for &v in frame {
            hash_buf.extend_from_slice(&canonical_zero(v).to_bits().to_le_bytes());
        }
    }
    let receipt_digest_hex = hash_domain(VAR_RECEIPT_DOMAIN, &hash_buf).to_hex();

    Ok(VariationalChunkOutcome::Converged(VariationalReceipt {
        authority_color: Color::Estimated {
            estimator: "fs-assimilate::variational::weak_4dvar_lbfgs".to_owned(),
            dispersion: f64::INFINITY,
        },
        no_claim_notice: VARIATIONAL_NO_CLAIM,
        initial_cost,
        final_cost,
        grad_check,
        trajectory,
        model_errors,
        final_grad_norm_inf: canonical_zero(final_grad_inf),
        stop_reason: terminal_reason,
        total_iters,
        total_evals,
        receipt_digest_hex,
    }))
}

/// Compare an EnSRF [`Ensemble`] posterior against a weak-constraint 4D-Var
/// final-step state `x_K` on the same twin experiment as model-form evidence.
pub fn compare_enkf_and_4dvar<C: FnMut() -> bool>(
    ensemble: &Ensemble,
    variational: &VariationalReceipt,
    control: &EnsembleControl,
    cancelled: &mut C,
) -> Result<CrossMethodAgreementReceipt, EnsembleError> {
    let Some(var_final) = variational.trajectory.last() else {
        return Err(EnsembleError::Invalid("variational trajectory is empty"));
    };
    if var_final.len() != ensemble.dimension() {
        return Err(EnsembleError::Invalid(
            "4D-Var state dimension does not match EnSRF ensemble dimension",
        ));
    }
    let moments = ensemble.moments(control, cancelled)?;
    let n = ensemble.dimension();

    let mut sq_diff = 0.0_f64;
    let mut sq_spread = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut within_2s = 0usize;

    for i in 0..n {
        let diff = (var_final[i] - moments.mean[i]).abs();
        let sd = moments.std[i];
        sq_diff += diff * diff;
        sq_spread += sd * sd;
        max_abs = max_abs.max(diff);
        if diff <= 2.0 * sd {
            within_2s += 1;
        }
    }

    let rms_discrepancy = canonical_zero((sq_diff / (n as f64)).sqrt());
    let enkf_rms_spread = canonical_zero((sq_spread / (n as f64)).sqrt());
    let discrepancy_to_spread_ratio = if enkf_rms_spread == 0.0 {
        if rms_discrepancy == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        canonical_zero(rms_discrepancy / enkf_rms_spread)
    };
    let agreement_within_2sigma = canonical_zero((within_2s as f64) / (n as f64));

    let payload = format!(
        "v1|n={n}|rms={:.16e}|max={:.16e}|spread={:.16e}|ratio={:.16e}|a2={:.16e}",
        rms_discrepancy, max_abs, enkf_rms_spread, discrepancy_to_spread_ratio, agreement_within_2sigma
    );
    Ok(CrossMethodAgreementReceipt {
        authority_color: Color::Estimated {
            estimator: "fs-assimilate::variational::enkf_vs_4dvar".to_owned(),
            dispersion: rms_discrepancy,
        },
        dimension: n,
        rms_discrepancy,
        max_abs_discrepancy: canonical_zero(max_abs),
        enkf_rms_spread,
        discrepancy_to_spread_ratio,
        agreement_within_2sigma,
        note: "Cross-method comparison between serial EnSRF and weak-constraint 4D-Var; agreement is model-form evidence, not real-world calibration proof.",
        digest_hex: hash_domain(CROSS_METHOD_DOMAIN, payload.as_bytes()).to_hex(),
    })
}

// ---------------------------------------------------------------------------
// Internal validation, forward/adjoint rollout, & mandatory FD gate
// ---------------------------------------------------------------------------

fn validate_spec_and_config(
    spec: &WeakConstraint4dVarSpec,
    cfg: &VariationalConfig,
) -> Result<(), VariationalError> {
    if spec.state_dim == 0 {
        return Err(VariationalError::InvalidInput("state_dim must be >= 1".into()));
    }
    if spec.num_steps == 0 {
        return Err(VariationalError::InvalidInput("num_steps must be >= 1".into()));
    }
    let ctrl_dim = spec
        .num_steps
        .checked_add(1)
        .and_then(|s| s.checked_mul(spec.state_dim))
        .ok_or_else(|| VariationalError::InvalidInput("control dimension overflow".into()))?;
    if ctrl_dim > cfg.max_control_dim {
        return Err(VariationalError::InvalidInput(format!(
            "control dimension {ctrl_dim} exceeds configured cap {}",
            cfg.max_control_dim
        )));
    }
    if spec.background.len() != spec.state_dim
        || spec.background_std.len() != spec.state_dim
        || spec.model_error_std.len() != spec.state_dim
    {
        return Err(VariationalError::InvalidInput(
            "background, background_std, and model_error_std must match state_dim".into(),
        ));
    }
    if spec.background.iter().any(|v| !v.is_finite()) {
        return Err(VariationalError::NonFinite {
            stage: "background",
        });
    }
    if spec
        .background_std
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(VariationalError::InvalidInput(
            "background_std entries must be finite and strictly positive".into(),
        ));
    }
    if spec
        .model_error_std
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(VariationalError::InvalidInput(
            "model_error_std entries must be finite and strictly positive (weak constraint)".into(),
        ));
    }
    let mut seen_obs_ids = BTreeSet::new();
    for obs in &spec.observations {
        if !seen_obs_ids.insert(obs.id) {
            return Err(VariationalError::InvalidInput(format!(
                "duplicate observation id {} refused (observation reuse prohibited)",
                obs.id
            )));
        }
        if obs.step > spec.num_steps {
            return Err(VariationalError::InvalidInput(format!(
                "observation {} step {} exceeds num_steps {}",
                obs.id, obs.step, spec.num_steps
            )));
        }
        if !obs.value.is_finite() || !obs.sigma.is_finite() || obs.sigma <= 0.0 {
            return Err(VariationalError::InvalidInput(format!(
                "observation {} has non-finite value or non-positive sigma",
                obs.id
            )));
        }
    }
    if cfg.lbfgs_memory == 0 || cfg.max_evals == 0 || cfg.max_grad_probes == 0 {
        return Err(VariationalError::InvalidInput(
            "lbfgs_memory, max_evals, and max_grad_probes must be >= 1".into(),
        ));
    }
    if !cfg.grad_tol.is_finite()
        || cfg.grad_tol <= 0.0
        || !cfg.grad_check_step.is_finite()
        || cfg.grad_check_step <= 0.0
        || !cfg.grad_check_rel_tol.is_finite()
        || cfg.grad_check_rel_tol <= 0.0
    {
        return Err(VariationalError::InvalidInput(
            "grad_tol, grad_check_step, and grad_check_rel_tol must be finite and positive".into(),
        ));
    }
    Ok(())
}

fn eval_forward_cost_only<D, O>(
    spec: &WeakConstraint4dVarSpec,
    obs_by_step: &[Vec<VariationalObservation>],
    dynamics: &D,
    obs_op: &O,
    z: &[f64],
    cx: &Cx<'_>,
) -> Result<CostBreakdown, VariationalError>
where
    D: TransientDynamics,
    O: VariationalObsOperator,
{
    let n = spec.state_dim;
    let k_steps = spec.num_steps;
    if z.iter().any(|v| !v.is_finite()) {
        return Err(VariationalError::NonFinite {
            stage: "control_vector",
        });
    }

    let mut bg_cost = 0.0;
    for i in 0..n {
        let r = (z[i] - spec.background[i]) / spec.background_std[i];
        bg_cost += 0.5 * r * r;
    }

    let mut mod_cost = 0.0;
    let mut obs_cost = 0.0;
    let mut curr = z[..n].to_vec();
    let mut next = vec![0.0; n];

    for obs in &obs_by_step[0] {
        let pred = obs_op
            .predict(obs.id, 0, &curr)
            .map_err(|detail| VariationalError::ModelFailure {
                stage: "obs_predict_0",
                detail,
            })?;
        if !pred.is_finite() {
            return Err(VariationalError::NonFinite {
                stage: "obs_predict_0",
            });
        }
        let r = (pred - obs.value) / obs.sigma;
        obs_cost += 0.5 * r * r;
    }

    for step in 1..=k_steps {
        cx.checkpoint().map_err(|_| VariationalError::Cancelled)?;
        dynamics
            .step_forward(step, &curr, &mut next)
            .map_err(|detail| VariationalError::ModelFailure {
                stage: "step_forward",
                detail,
            })?;
        let eta = &z[step * n..(step + 1) * n];
        for i in 0..n {
            let v = next[i] + eta[i];
            if !v.is_finite() {
                return Err(VariationalError::NonFinite {
                    stage: "forward_state",
                });
            }
            next[i] = v;
            let rq = eta[i] / spec.model_error_std[i];
            mod_cost += 0.5 * rq * rq;
        }
        std::mem::swap(&mut curr, &mut next);
        for obs in &obs_by_step[step] {
            let pred = obs_op
                .predict(obs.id, step, &curr)
                .map_err(|detail| VariationalError::ModelFailure {
                    stage: "obs_predict",
                    detail,
                })?;
            if !pred.is_finite() {
                return Err(VariationalError::NonFinite {
                    stage: "obs_predict",
                });
            }
            let r = (pred - obs.value) / obs.sigma;
            obs_cost += 0.5 * r * r;
        }
    }

    let total_cost = bg_cost + mod_cost + obs_cost;
    if !total_cost.is_finite() {
        return Err(VariationalError::NonFinite {
            stage: "total_cost",
        });
    }
    Ok(CostBreakdown {
        background_cost: canonical_zero(bg_cost),
        model_error_cost: canonical_zero(mod_cost),
        observation_cost: canonical_zero(obs_cost),
        total_cost: canonical_zero(total_cost),
    })
}

fn eval_forward_and_adjoint<D, O>(
    spec: &WeakConstraint4dVarSpec,
    obs_by_step: &[Vec<VariationalObservation>],
    dynamics: &D,
    obs_op: &O,
    z: &[f64],
    cx: &Cx<'_>,
) -> Result<(CostBreakdown, Vec<f64>, Vec<Vec<f64>>), VariationalError>
where
    D: TransientDynamics,
    O: VariationalObsOperator,
{
    let n = spec.state_dim;
    let k_steps = spec.num_steps;
    if z.iter().any(|v| !v.is_finite()) {
        return Err(VariationalError::NonFinite {
            stage: "control_vector",
        });
    }

    let mut bg_cost = 0.0;
    for i in 0..n {
        let r = (z[i] - spec.background[i]) / spec.background_std[i];
        bg_cost += 0.5 * r * r;
    }

    let mut trajectory: Vec<Vec<f64>> = Vec::with_capacity(k_steps + 1);
    trajectory.push(z[..n].to_vec());

    let mut mod_cost = 0.0;
    for step in 1..=k_steps {
        cx.checkpoint().map_err(|_| VariationalError::Cancelled)?;
        let mut next = vec![0.0; n];
        dynamics
            .step_forward(step, &trajectory[step - 1], &mut next)
            .map_err(|detail| VariationalError::ModelFailure {
                stage: "step_forward",
                detail,
            })?;
        let eta = &z[step * n..(step + 1) * n];
        for i in 0..n {
            let v = next[i] + eta[i];
            if !v.is_finite() {
                return Err(VariationalError::NonFinite {
                    stage: "forward_state",
                });
            }
            next[i] = v;
            let rq = eta[i] / spec.model_error_std[i];
            mod_cost += 0.5 * rq * rq;
        }
        trajectory.push(next);
    }

    let mut obs_cost = 0.0;
    let mut grad = vec![0.0; (k_steps + 1) * n];
    let mut adj_x = vec![0.0; n];
    let mut adj_prev = vec![0.0; n];
    let mut obs_grad_buf = vec![0.0; n];

    // Reverse sweep from step K down to 1.
    for step in (1..=k_steps).rev() {
        cx.checkpoint().map_err(|_| VariationalError::Cancelled)?;
        for obs in &obs_by_step[step] {
            let pred = obs_op
                .predict(obs.id, step, &trajectory[step])
                .map_err(|detail| VariationalError::ModelFailure {
                    stage: "obs_predict",
                    detail,
                })?;
            if !pred.is_finite() {
                return Err(VariationalError::NonFinite {
                    stage: "obs_predict",
                });
            }
            let diff = pred - obs.value;
            let inv_var = 1.0 / (obs.sigma * obs.sigma);
            obs_cost += 0.5 * diff * diff * inv_var;

            obs_grad_buf.fill(0.0);
            obs_op
                .adjoint_grad(obs.id, step, &trajectory[step], &mut obs_grad_buf)
                .map_err(|detail| VariationalError::ModelFailure {
                    stage: "obs_adjoint_grad",
                    detail,
                })?;
            let coeff = diff * inv_var;
            for i in 0..n {
                adj_x[i] += coeff * obs_grad_buf[i];
            }
        }

        // Gradient wrt weak-constraint model error eta_step:
        // dJ/d(eta_step) = eta_step / sigma_q^2 + adj_x.
        let eta = &z[step * n..(step + 1) * n];
        for i in 0..n {
            let sq = spec.model_error_std[i];
            let g_val = eta[i] / (sq * sq) + adj_x[i];
            if !g_val.is_finite() {
                return Err(VariationalError::NonFinite {
                    stage: "grad_eta",
                });
            }
            grad[step * n + i] = canonical_zero(g_val);
        }

        adj_prev.fill(0.0);
        dynamics
            .step_adjoint_vjp(step, &trajectory[step - 1], &adj_x, &mut adj_prev)
            .map_err(|detail| VariationalError::ModelFailure {
                stage: "step_adjoint_vjp",
                detail,
            })?;
        std::mem::swap(&mut adj_x, &mut adj_prev);
    }

    // Step 0 observations + background penalty gradient.
    for obs in &obs_by_step[0] {
        let pred = obs_op
            .predict(obs.id, 0, &trajectory[0])
            .map_err(|detail| VariationalError::ModelFailure {
                stage: "obs_predict_0",
                detail,
            })?;
        if !pred.is_finite() {
            return Err(VariationalError::NonFinite {
                stage: "obs_predict_0",
            });
        }
        let diff = pred - obs.value;
        let inv_var = 1.0 / (obs.sigma * obs.sigma);
        obs_cost += 0.5 * diff * diff * inv_var;

        obs_grad_buf.fill(0.0);
        obs_op
            .adjoint_grad(obs.id, 0, &trajectory[0], &mut obs_grad_buf)
            .map_err(|detail| VariationalError::ModelFailure {
                stage: "obs_adjoint_grad_0",
                detail,
            })?;
        let coeff = diff * inv_var;
        for i in 0..n {
            adj_x[i] += coeff * obs_grad_buf[i];
        }
    }

    for i in 0..n {
        let sb = spec.background_std[i];
        let g_val = (z[i] - spec.background[i]) / (sb * sb) + adj_x[i];
        if !g_val.is_finite() {
            return Err(VariationalError::NonFinite { stage: "grad_x0" });
        }
        grad[i] = canonical_zero(g_val);
    }

    let total_cost = bg_cost + mod_cost + obs_cost;
    if !total_cost.is_finite() {
        return Err(VariationalError::NonFinite {
            stage: "total_cost",
        });
    }

    Ok((
        CostBreakdown {
            background_cost: canonical_zero(bg_cost),
            model_error_cost: canonical_zero(mod_cost),
            observation_cost: canonical_zero(obs_cost),
            total_cost: canonical_zero(total_cost),
        },
        grad,
        trajectory,
    ))
}

fn verify_adjoint_gradient<D, O>(
    spec: &WeakConstraint4dVarSpec,
    obs_by_step: &[Vec<VariationalObservation>],
    dynamics: &D,
    obs_op: &O,
    z: &[f64],
    cfg: &VariationalConfig,
    cx: &Cx<'_>,
) -> Result<GradCheckReceipt, VariationalError>
where
    D: TransientDynamics,
    O: VariationalObsOperator,
{
    let ctrl_dim = z.len();
    let (_, grad, _) = eval_forward_and_adjoint(spec, obs_by_step, dynamics, obs_op, z, cx)?;
    let eps = cfg.grad_check_step;

    let mut zp = z.to_vec();
    let mut zm = z.to_vec();
    let mut max_rel_err = 0.0_f64;
    let mut probes_checked = 0usize;

    // 1. Coordinate probes: every coordinate if ctrl_dim <= max_grad_probes, else strided
    //    deterministic subset covering both x_0 and eta blocks.
    let stride = if ctrl_dim <= cfg.max_grad_probes {
        1
    } else {
        (ctrl_dim / cfg.max_grad_probes).max(1)
    };
    let mut idx = 0usize;
    while idx < ctrl_dim {
        cx.checkpoint().map_err(|_| VariationalError::Cancelled)?;
        let h = eps * z[idx].abs().max(1.0);
        zp[idx] = z[idx] + h;
        zm[idx] = z[idx] - h;
        let jp = eval_forward_cost_only(spec, obs_by_step, dynamics, obs_op, &zp, cx)?.total_cost;
        let jm = eval_forward_cost_only(spec, obs_by_step, dynamics, obs_op, &zm, cx)?.total_cost;
        zp[idx] = z[idx];
        zm[idx] = z[idx];

        let fd = (jp - jm) / (2.0 * h);
        let an = grad[idx];
        let rel = (an - fd).abs() / an.abs().max(fd.abs()).max(1e-6);
        probes_checked += 1;
        if rel > max_rel_err {
            max_rel_err = rel;
        }
        if !rel.is_finite() || rel > cfg.grad_check_rel_tol {
            return Err(VariationalError::GradientCheckFailed {
                max_rel_err: rel,
                tol: cfg.grad_check_rel_tol,
                worst_probe: format!("coord[{idx}]"),
                analytic: an,
                finite_diff: fd,
            });
        }
        idx += stride;
    }

    // 2. Two deterministic coupled dense directional probes across ALL control components
    //    so a wrong gradient in ANY un-sampled coordinate is still caught with probability ~1.
    for probe_id in 0..2u64 {
        cx.checkpoint().map_err(|_| VariationalError::Cancelled)?;
        let mut dir = vec![0.0; ctrl_dim];
        let mut norm_sq = 0.0;
        let mut s = 0x517C_C1B7_2722_0A95_u64 ^ (probe_id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for d in &mut dir {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = s;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            let u = ((x >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0;
            *d = u;
            norm_sq += u * u;
        }
        let inv_norm = 1.0 / norm_sq.sqrt().max(1e-30);
        let mut an_dir = 0.0;
        for i in 0..ctrl_dim {
            let di = dir[i] * inv_norm;
            zp[i] = z[i] + eps * di;
            zm[i] = z[i] - eps * di;
            an_dir += grad[i] * di;
        }
        let jp = eval_forward_cost_only(spec, obs_by_step, dynamics, obs_op, &zp, cx)?.total_cost;
        let jm = eval_forward_cost_only(spec, obs_by_step, dynamics, obs_op, &zm, cx)?.total_cost;
        let fd_dir = (jp - jm) / (2.0 * eps);
        let rel = (an_dir - fd_dir).abs() / an_dir.abs().max(fd_dir.abs()).max(1e-6);
        probes_checked += 1;
        if rel > max_rel_err {
            max_rel_err = rel;
        }
        if !rel.is_finite() || rel > cfg.grad_check_rel_tol {
            return Err(VariationalError::GradientCheckFailed {
                max_rel_err: rel,
                tol: cfg.grad_check_rel_tol,
                worst_probe: format!("dense_dir[{probe_id}]"),
                analytic: an_dir,
                finite_diff: fd_dir,
            });
        }
    }

    Ok(GradCheckReceipt {
        probes_checked,
        max_rel_err: canonical_zero(max_rel_err),
        tol: cfg.grad_check_rel_tol,
        passed: true,
    })
}

fn map_lbfgs_error(err: LbfgsError<VariationalError>) -> VariationalError {
    match err {
        LbfgsError::Evaluation(inner) => inner,
        other => VariationalError::OptimizerFailure(other.to_string()),
    }
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
}

fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}
