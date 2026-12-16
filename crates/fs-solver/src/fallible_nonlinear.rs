//! Fallible matrix-free Newton--Krylov solver that carries `Result` end-to-end.
//!
//! Unlike [`crate::NonlinearProblem`], whose callbacks are infallible and forced
//! callers to smuggle component refusals through `NaN` and side latches,
//! [`FallibleNonlinearProblem`] propagates the owner's concrete error `E`
//! directly through residual evaluation, Jacobian-vector actions, and
//! preconditioning without ever encoding a refusal as `NaN`.
//!
//! Inner products and Givens rotations use the crate's deterministic reductions
//! (`crate::dot`, `crate::norm2`, `fs_math::det::hypot`), and cooperative
//! cancellation is polled through [`fs_exec::Cx`] at every residual, Jacobian,
//! preconditioner, Arnoldi-column, and line-search boundary.

#![forbid(unsafe_code)]

use core::convert::Infallible;
use core::fmt;

use fs_exec::Cx;

use crate::gcro_dr::{
    GcroDrConfig, GcroDrError, GcroDrFallibleError, GcroDrState, RecycledSubspace,
};
use crate::krylov::StallDiagnosis;
use crate::nonlinear::{
    Globalization, GlobalizationDecision, NewtonIteration, NewtonKrylovConfig, NewtonReport,
    NewtonStallDiagnosis, NonlinearProblem,
};
use crate::{dot, norm2};

/// Fallible nonlinear residual and Jacobian-vector action at an exact state.
pub trait FallibleNonlinearProblem {
    /// Owner refusal type carried verbatim without `NaN` encoding.
    type Error;

    /// State and residual vector dimension.
    fn dimension(&self) -> usize;

    /// Overwrite `residual` with `F(x)`.
    ///
    /// # Errors
    /// Propagates any owner or domain refusal directly.
    fn residual(&self, x: &[f64], residual: &mut [f64], cx: &Cx<'_>) -> Result<(), Self::Error>;

    /// Overwrite `output` with `J(x) * direction`.
    ///
    /// # Errors
    /// Propagates any owner or tangent refusal directly.
    fn jacobian_apply(
        &self,
        x: &[f64],
        direction: &[f64],
        output: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error>;

    /// Optional right preconditioner action at `(x, outer_iteration, inner_iteration)`.
    /// Defaults to identity.
    ///
    /// # Errors
    /// Propagates any preconditioner refusal directly.
    fn preconditioner_apply(
        &self,
        _x: &[f64],
        _outer_iteration: usize,
        _inner_iteration: usize,
        residual: &[f64],
        output: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        output.copy_from_slice(residual);
        Ok(())
    }
}

/// Blanket adapter presenting any infallible [`NonlinearProblem`] as a
/// [`FallibleNonlinearProblem`] whose error type is [`Infallible`].
///
/// Cooperative [`Cx`] cancellation continues to be enforced by
/// [`solve_fallible_newton_krylov`] at every residual, Jacobian, preconditioner,
/// Arnoldi, and line-search boundary.
#[derive(Debug, Clone, Copy)]
pub struct InfallibleNonlinear<P>(pub P);

impl<P> InfallibleNonlinear<P> {
    /// Wrap an infallible nonlinear problem.
    #[must_use]
    pub const fn new(inner: P) -> Self {
        Self(inner)
    }

    /// Borrow the wrapped nonlinear problem.
    #[must_use]
    pub const fn inner(&self) -> &P {
        &self.0
    }

    /// Unwrap the inner nonlinear problem.
    #[must_use]
    pub fn into_inner(self) -> P {
        self.0
    }
}

impl<P: NonlinearProblem> FallibleNonlinearProblem for InfallibleNonlinear<P> {
    type Error = Infallible;

    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    fn residual(&self, x: &[f64], residual: &mut [f64], _cx: &Cx<'_>) -> Result<(), Self::Error> {
        self.0.residual(x, residual);
        Ok(())
    }

    fn jacobian_apply(
        &self,
        x: &[f64],
        direction: &[f64],
        output: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        self.0.jacobian_apply(x, direction, output);
        Ok(())
    }

    fn preconditioner_apply(
        &self,
        x: &[f64],
        outer_iteration: usize,
        inner_iteration: usize,
        residual: &[f64],
        output: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        self.0
            .preconditioner_apply(x, outer_iteration, inner_iteration, residual, output);
        Ok(())
    }
}

/// Failure returned by [`solve_fallible_newton_krylov`].
#[derive(Debug)]
pub enum FallibleNewtonError<E> {
    /// Invalid solver configuration.
    InvalidConfig(&'static str),
    /// State length did not match `problem.dimension()`.
    Dimension {
        /// Dimension declared by the problem.
        problem: usize,
        /// Length of the supplied state vector.
        state: usize,
    },
    /// Cooperative cancellation was requested through `Cx`.
    Cancelled,
    /// The problem refused a residual, Jacobian, or preconditioner evaluation.
    Problem(E),
    /// A state coordinate was non-finite.
    NonFiniteState {
        /// Outer Newton iteration index.
        iteration: usize,
        /// First non-finite coordinate.
        index: usize,
        /// IEEE-754 bit pattern.
        bits: u64,
    },
    /// A problem callback returned a non-finite residual coordinate despite `Ok(())`.
    NonFiniteResidual {
        /// Outer Newton iteration index.
        iteration: usize,
        /// First non-finite coordinate.
        index: usize,
        /// IEEE-754 bit pattern.
        bits: u64,
    },
    /// A Jacobian or preconditioner callback returned non-finite output despite `Ok(())`.
    NonFiniteOperator {
        /// Outer Newton iteration index.
        iteration: usize,
        /// Stage where non-finiteness was observed.
        stage: &'static str,
    },
}

impl<E: fmt::Display> fmt::Display for FallibleNewtonError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid Newton-Krylov configuration: {msg}"),
            Self::Dimension { problem, state } => {
                write!(
                    f,
                    "dimension mismatch: problem has {problem}, state has {state}"
                )
            }
            Self::Cancelled => write!(f, "fallible Newton-Krylov cancelled"),
            Self::Problem(err) => write!(f, "nonlinear problem refused: {err}"),
            Self::NonFiniteState {
                iteration,
                index,
                bits,
            } => write!(
                f,
                "non-finite state at iteration {iteration}, index {index} (bits {bits:#018x})"
            ),
            Self::NonFiniteResidual {
                iteration,
                index,
                bits,
            } => write!(
                f,
                "non-finite residual at iteration {iteration}, index {index} (bits {bits:#018x})"
            ),
            Self::NonFiniteOperator { iteration, stage } => {
                write!(f, "non-finite {stage} output at iteration {iteration}")
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for FallibleNewtonError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Problem(err) => Some(err),
            _ => None,
        }
    }
}

/// Completed fallible Newton--Krylov solve (either converged or diagnosed stall).
#[derive(Debug, Clone, PartialEq)]
pub struct FallibleNewtonSolution {
    /// Final state iterate.
    pub x: Vec<f64>,
    /// Residual vector at `x`.
    pub residual: Vec<f64>,
    /// Iteration history, final residual norm, and convergence/stall verdict.
    pub report: NewtonReport,
    /// Total residual evaluations performed.
    pub residual_evaluations: u64,
    /// Total Jacobian-vector evaluations performed.
    pub jacobian_evaluations: u64,
}

/// Reusable state, Krylov basis and trial buffers for repeated solves.
///
/// A solve sizes every buffer for its dimension, restart and iteration budget,
/// including buffers a converged initial guess does not use. Subsequent solves
/// within those sizes allocate nothing in the solver; callbacks retain their
/// own allocation contract. Arithmetic and reports match the owned-solution API.
#[derive(Debug)]
pub struct FallibleNewtonWorkspace {
    solution: FallibleNewtonSolution,
    rhs: Vec<f64>,
    trial_x: Vec<f64>,
    trial_residual: Vec<f64>,
    step_vec: Vec<f64>,
    j_step: Vec<f64>,
    model: Vec<f64>,
    linear: LinearWorkspace,
}

impl Default for FallibleNewtonWorkspace {
    fn default() -> Self {
        Self {
            solution: FallibleNewtonSolution {
                x: Vec::new(),
                residual: Vec::new(),
                report: NewtonReport {
                    iterations: 0,
                    residual_norm: 0.0,
                    converged: false,
                    history: Vec::new(),
                    diagnosis: None,
                },
                residual_evaluations: 0,
                jacobian_evaluations: 0,
            },
            rhs: Vec::new(),
            trial_x: Vec::new(),
            trial_residual: Vec::new(),
            step_vec: Vec::new(),
            j_step: Vec::new(),
            model: Vec::new(),
            linear: LinearWorkspace::default(),
        }
    }
}

#[derive(Debug, Default)]
struct LinearWorkspace {
    direction: Vec<f64>,
    applied: Vec<f64>,
    residual: Vec<f64>,
    basis: Vec<Vec<f64>>,
    preconditioned_basis: Vec<Vec<f64>>,
    h: Vec<f64>,
    cs: Vec<f64>,
    sn: Vec<f64>,
    g: Vec<f64>,
    z: Vec<f64>,
    w: Vec<f64>,
    coeffs: Vec<f64>,
}

impl LinearWorkspace {
    fn prepare(&mut self, n: usize, restart: usize) {
        let m = restart.min(n.max(1));
        for buffer in [
            &mut self.direction,
            &mut self.applied,
            &mut self.residual,
            &mut self.z,
            &mut self.w,
        ] {
            buffer.resize(n, 0.0);
        }
        if self.basis.len() < m + 1 {
            self.basis.resize_with(m + 1, Vec::new);
        }
        if self.preconditioned_basis.len() < m {
            self.preconditioned_basis.resize_with(m, Vec::new);
        }
        for vector in self.basis.iter_mut().chain(&mut self.preconditioned_basis) {
            vector.resize(n, 0.0);
        }
        self.h.resize((m + 1) * m, 0.0);
        self.cs.resize(m, 0.0);
        self.sn.resize(m, 0.0);
        self.g.resize(m + 1, 0.0);
        self.coeffs.resize(m, 0.0);
    }
}

fn check_cancel<E>(cx: &Cx<'_>) -> Result<(), FallibleNewtonError<E>> {
    cx.checkpoint().map_err(|_| FallibleNewtonError::Cancelled)
}

#[allow(clippy::too_many_lines)]
fn validate_config<E>(config: NewtonKrylovConfig) -> Result<(), FallibleNewtonError<E>> {
    if !config.absolute_tolerance.is_finite() || config.absolute_tolerance < 0.0 {
        return Err(FallibleNewtonError::InvalidConfig(
            "absolute_tolerance must be finite and nonnegative",
        ));
    }
    if !config.relative_tolerance.is_finite()
        || config.relative_tolerance < 0.0
        || config.relative_tolerance > 1.0
    {
        return Err(FallibleNewtonError::InvalidConfig(
            "relative_tolerance must be in [0, 1]",
        ));
    }
    if config.linear_restart == 0 || config.max_linear_cycles == 0 {
        return Err(FallibleNewtonError::InvalidConfig(
            "linear_restart and max_linear_cycles must be positive",
        ));
    }
    if !config.forcing_minimum.is_finite()
        || !config.forcing_maximum.is_finite()
        || config.forcing_minimum <= 0.0
        || config.forcing_maximum < config.forcing_minimum
        || config.forcing_maximum >= 1.0
    {
        return Err(FallibleNewtonError::InvalidConfig(
            "forcing bounds must satisfy 0 < minimum <= maximum < 1",
        ));
    }
    if !config.forcing_gamma.is_finite()
        || config.forcing_gamma <= 0.0
        || config.forcing_gamma > 1.0
    {
        return Err(FallibleNewtonError::InvalidConfig(
            "forcing_gamma must be in (0, 1]",
        ));
    }
    if !config.forcing_exponent.is_finite()
        || config.forcing_exponent < 1.0
        || config.forcing_exponent > 2.0
    {
        return Err(FallibleNewtonError::InvalidConfig(
            "forcing_exponent must be in [1, 2]",
        ));
    }
    match config.globalization {
        Globalization::LineSearch(line) => {
            if !line.armijo.is_finite() || line.armijo <= 0.0 || line.armijo >= 1.0 {
                return Err(FallibleNewtonError::InvalidConfig(
                    "armijo must be in (0, 1)",
                ));
            }
            if !line.contraction.is_finite() || line.contraction <= 0.0 || line.contraction >= 1.0 {
                return Err(FallibleNewtonError::InvalidConfig(
                    "contraction must be in (0, 1)",
                ));
            }
            if !line.minimum_step.is_finite() || line.minimum_step <= 0.0 || line.minimum_step > 1.0
            {
                return Err(FallibleNewtonError::InvalidConfig(
                    "minimum_step must be in (0, 1]",
                ));
            }
        }
        Globalization::TrustRegion(trust) => {
            if !trust.initial_radius.is_finite()
                || !trust.minimum_radius.is_finite()
                || !trust.maximum_radius.is_finite()
                || trust.minimum_radius <= 0.0
                || trust.initial_radius < trust.minimum_radius
                || trust.maximum_radius < trust.initial_radius
            {
                return Err(FallibleNewtonError::InvalidConfig(
                    "trust radii must satisfy 0 < min <= initial <= max",
                ));
            }
            if !trust.acceptance_ratio.is_finite()
                || !trust.expansion_ratio.is_finite()
                || trust.acceptance_ratio <= 0.0
                || trust.expansion_ratio <= trust.acceptance_ratio
                || trust.expansion_ratio >= 1.0
            {
                return Err(FallibleNewtonError::InvalidConfig(
                    "trust ratios must satisfy 0 < acceptance < expansion < 1",
                ));
            }
            if !trust.shrink.is_finite()
                || trust.shrink <= 0.0
                || trust.shrink >= 1.0
                || !trust.expansion.is_finite()
                || trust.expansion <= 1.0
            {
                return Err(FallibleNewtonError::InvalidConfig(
                    "trust shrink must be in (0, 1) and expansion > 1",
                ));
            }
        }
    }
    Ok(())
}

fn eval_residual<P: FallibleNonlinearProblem>(
    problem: &P,
    x: &[f64],
    residual: &mut [f64],
    iteration: usize,
    cx: &Cx<'_>,
    res_evals: &mut u64,
) -> Result<f64, FallibleNewtonError<P::Error>> {
    check_cancel(cx)?;
    for (index, &val) in x.iter().enumerate() {
        if !val.is_finite() {
            return Err(FallibleNewtonError::NonFiniteState {
                iteration,
                index,
                bits: val.to_bits(),
            });
        }
    }
    residual.fill(0.0);
    *res_evals = res_evals.saturating_add(1);
    problem
        .residual(x, residual, cx)
        .map_err(FallibleNewtonError::Problem)?;
    check_cancel(cx)?;
    for (index, &val) in residual.iter().enumerate() {
        if !val.is_finite() {
            return Err(FallibleNewtonError::NonFiniteResidual {
                iteration,
                index,
                bits: val.to_bits(),
            });
        }
    }
    let norm = norm2(residual);
    if !norm.is_finite() {
        return Err(FallibleNewtonError::NonFiniteResidual {
            iteration,
            index: 0,
            bits: norm.to_bits(),
        });
    }
    Ok(norm)
}

struct LinearOutcome {
    iters: usize,
    rel_residual: f64,
    converged: bool,
    diagnosis: Option<StallDiagnosis>,
}

/// Deterministic right-preconditioned FGMRES directly over [`FallibleNonlinearProblem`].
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn solve_linear_fgmres<P: FallibleNonlinearProblem>(
    problem: &P,
    x_point: &[f64],
    rhs: &[f64],
    outer_iteration: usize,
    restart: usize,
    max_cycles: usize,
    tolerance: f64,
    cx: &Cx<'_>,
    jac_evals: &mut u64,
    scratch: &mut LinearWorkspace,
) -> Result<LinearOutcome, FallibleNewtonError<P::Error>> {
    let n = problem.dimension();
    let m = restart.min(n.max(1));
    let LinearWorkspace {
        direction: x,
        applied,
        residual,
        basis,
        preconditioned_basis,
        h,
        cs,
        sn,
        g,
        z,
        w,
        coeffs,
    } = scratch;
    x.fill(0.0);
    let bnorm = norm2(rhs);
    if !bnorm.is_finite() {
        return Err(FallibleNewtonError::NonFiniteOperator {
            iteration: outer_iteration,
            stage: "rhs norm",
        });
    }
    if bnorm == 0.0 {
        return Ok(LinearOutcome {
            iters: 0,
            rel_residual: 0.0,
            converged: true,
            diagnosis: None,
        });
    }
    let mut iters = 0usize;
    let mut rel = 1.0_f64;
    let mut broken = false;

    for _cycle in 0..max_cycles {
        check_cancel(cx)?;
        if iters == 0 {
            applied.fill(0.0);
        } else {
            applied.fill(0.0);
            *jac_evals = jac_evals.saturating_add(1);
            problem
                .jacobian_apply(x_point, x, applied, cx)
                .map_err(FallibleNewtonError::Problem)?;
            check_cancel(cx)?;
            if applied.iter().any(|v| !v.is_finite()) {
                return Err(FallibleNewtonError::NonFiniteOperator {
                    iteration: outer_iteration,
                    stage: "jacobian_apply",
                });
            }
        }
        for (value, (r, a)) in residual.iter_mut().zip(rhs.iter().zip(applied.iter())) {
            *value = r - a;
        }
        let beta = norm2(residual);
        rel = beta / bnorm;
        if rel <= tolerance {
            break;
        }
        if !beta.is_finite() || beta == 0.0 {
            broken = true;
            break;
        }
        for value in residual.iter_mut() {
            *value /= beta;
        }

        basis[0].copy_from_slice(residual);
        h.fill(0.0);
        cs.fill(0.0);
        sn.fill(0.0);
        g.fill(0.0);
        g[0] = beta;
        let mut columns = 0usize;

        for column in 0..m {
            check_cancel(cx)?;
            z.fill(0.0);
            problem
                .preconditioner_apply(x_point, outer_iteration, iters, &basis[column], z, cx)
                .map_err(FallibleNewtonError::Problem)?;
            check_cancel(cx)?;
            if z.iter().any(|v| !v.is_finite()) {
                return Err(FallibleNewtonError::NonFiniteOperator {
                    iteration: outer_iteration,
                    stage: "preconditioner_apply",
                });
            }

            w.fill(0.0);
            *jac_evals = jac_evals.saturating_add(1);
            problem
                .jacobian_apply(x_point, z, w, cx)
                .map_err(FallibleNewtonError::Problem)?;
            check_cancel(cx)?;
            if w.iter().any(|v| !v.is_finite()) {
                return Err(FallibleNewtonError::NonFiniteOperator {
                    iteration: outer_iteration,
                    stage: "jacobian_apply",
                });
            }

            // Twice-orthogonalized Modified Gram-Schmidt for numerical stability.
            for _reorth in 0..2 {
                for (row, vector) in basis[..=column].iter().enumerate() {
                    check_cancel(cx)?;
                    let coeff = dot(vector, w);
                    h[row * m + column] += coeff;
                    for (val, b_val) in w.iter_mut().zip(vector) {
                        *val = coeff.mul_add(-b_val, *val);
                    }
                }
            }
            let next_norm = norm2(w);
            h[(column + 1) * m + column] = next_norm;
            for row in 0..column {
                let upper = h[row * m + column];
                let lower = h[(row + 1) * m + column];
                h[row * m + column] = cs[row].mul_add(upper, sn[row] * lower);
                h[(row + 1) * m + column] = (-sn[row]).mul_add(upper, cs[row] * lower);
            }
            let diagonal = h[column * m + column];
            let denom = fs_math::det::hypot(diagonal, next_norm);
            if !denom.is_finite() || denom == 0.0 {
                broken = true;
                break;
            }
            cs[column] = diagonal / denom;
            sn[column] = next_norm / denom;
            h[column * m + column] = denom;
            h[(column + 1) * m + column] = 0.0;
            g[column + 1] = -sn[column] * g[column];
            g[column] *= cs[column];
            preconditioned_basis[column].copy_from_slice(z);
            columns = column + 1;
            iters += 1;
            if next_norm == 0.0 || g[column + 1].abs() / bnorm <= tolerance {
                break;
            }
            for val in w.iter_mut() {
                *val /= next_norm;
            }
            basis[column + 1].copy_from_slice(w);
        }
        if broken || columns == 0 {
            break;
        }
        coeffs.fill(0.0);
        for row in (0..columns).rev() {
            let mut val = g[row];
            for col in (row + 1)..columns {
                val = h[row * m + col].mul_add(-coeffs[col], val);
            }
            let diag = h[row * m + row];
            if !diag.is_finite() || diag == 0.0 {
                broken = true;
                break;
            }
            coeffs[row] = val / diag;
        }
        if broken {
            break;
        }
        for (coeff, vec_z) in coeffs[..columns].iter().zip(preconditioned_basis.iter()) {
            for (xi, zi) in x.iter_mut().zip(vec_z) {
                *xi = coeff.mul_add(*zi, *xi);
            }
        }
        applied.fill(0.0);
        *jac_evals = jac_evals.saturating_add(1);
        problem
            .jacobian_apply(x_point, x, applied, cx)
            .map_err(FallibleNewtonError::Problem)?;
        check_cancel(cx)?;
        if applied.iter().any(|v| !v.is_finite()) {
            return Err(FallibleNewtonError::NonFiniteOperator {
                iteration: outer_iteration,
                stage: "jacobian_apply",
            });
        }
        for (value, (r, a)) in residual.iter_mut().zip(rhs.iter().zip(applied.iter())) {
            *value = r - a;
        }
        rel = norm2(residual) / bnorm;
        if rel <= tolerance {
            break;
        }
    }

    let converged = !broken && rel.is_finite() && rel <= tolerance;
    let diagnosis = if converged {
        None
    } else if broken || !rel.is_finite() {
        Some(StallDiagnosis::Breakdown)
    } else {
        Some(StallDiagnosis::BudgetExhausted)
    };
    Ok(LinearOutcome {
        iters,
        rel_residual: rel,
        converged,
        diagnosis,
    })
}

/// Deterministic right-preconditioned GCRO-DR directly over
/// [`FallibleNonlinearProblem`], recycling smallest-singular-value modes across
/// outer Newton iterations and caller continuation steps.
///
/// The right preconditioner is queried at `inner_iteration = 0` so the recycled
/// operator `J(x_k) M(x_k)^{-1}` stays strictly linear within each Newton step.
#[allow(clippy::too_many_arguments)]
fn solve_linear_gcro_dr<P: FallibleNonlinearProblem>(
    problem: &P,
    x_point: &[f64],
    rhs: &[f64],
    outer_iteration: usize,
    gcro_config: GcroDrConfig,
    subspace: &mut RecycledSubspace,
    max_cycles: usize,
    tolerance: f64,
    cx: &Cx<'_>,
    jac_evals: &mut u64,
    scratch: &mut LinearWorkspace,
) -> Result<LinearOutcome, FallibleNewtonError<P::Error>> {
    let n = problem.dimension();
    scratch.direction.fill(0.0);
    let bnorm = norm2(rhs);
    if !bnorm.is_finite() {
        return Err(FallibleNewtonError::NonFiniteOperator {
            iteration: outer_iteration,
            stage: "rhs norm",
        });
    }
    if bnorm == 0.0 {
        return Ok(LinearOutcome {
            iters: 0,
            rel_residual: 0.0,
            converged: true,
            diagnosis: None,
        });
    }
    let mut gcro = GcroDrState::new(rhs, gcro_config).map_err(|err| match err {
        GcroDrError::MemoryBudgetExceeded { .. } => {
            FallibleNewtonError::InvalidConfig("GCRO-DR memory budget exceeded")
        }
        GcroDrError::InvalidDimensions | GcroDrError::InvalidTolerance => {
            FallibleNewtonError::InvalidConfig("invalid GCRO-DR configuration")
        }
        GcroDrError::DimensionMismatch => FallibleNewtonError::Dimension {
            problem: n,
            state: rhs.len(),
        },
    })?;
    let z = &mut scratch.z;
    let report = match gcro.run_fallible_fn(
        n,
        rhs,
        subspace,
        tolerance,
        max_cycles,
        cx,
        |v, w, cx| {
            z.fill(0.0);
            problem
                .preconditioner_apply(x_point, outer_iteration, 0, v, z, cx)
                .map_err(FallibleNewtonError::Problem)?;
            check_cancel(cx)?;
            if z.iter().any(|val| !val.is_finite()) {
                return Err(FallibleNewtonError::NonFiniteOperator {
                    iteration: outer_iteration,
                    stage: "preconditioner_apply",
                });
            }
            w.fill(0.0);
            *jac_evals = jac_evals.saturating_add(1);
            problem
                .jacobian_apply(x_point, z, w, cx)
                .map_err(FallibleNewtonError::Problem)?;
            check_cancel(cx)?;
            if w.iter().any(|val| !val.is_finite()) {
                return Err(FallibleNewtonError::NonFiniteOperator {
                    iteration: outer_iteration,
                    stage: "jacobian_apply",
                });
            }
            Ok(())
        },
    ) {
        Ok(report) => report,
        Err(GcroDrFallibleError::Cancelled) => return Err(FallibleNewtonError::Cancelled),
        Err(GcroDrFallibleError::Operator(err)) => return Err(err),
        Err(GcroDrFallibleError::NonFiniteOperator) => {
            return Err(FallibleNewtonError::NonFiniteOperator {
                iteration: outer_iteration,
                stage: "jacobian_apply",
            });
        }
        Err(GcroDrFallibleError::GcroDr(_)) => {
            return Err(FallibleNewtonError::InvalidConfig(
                "invalid GCRO-DR solve parameters",
            ));
        }
    };
    scratch.direction.fill(0.0);
    problem
        .preconditioner_apply(
            x_point,
            outer_iteration,
            0,
            &gcro.x,
            &mut scratch.direction,
            cx,
        )
        .map_err(FallibleNewtonError::Problem)?;
    check_cancel(cx)?;
    if scratch.direction.iter().any(|val| !val.is_finite()) {
        return Err(FallibleNewtonError::NonFiniteOperator {
            iteration: outer_iteration,
            stage: "preconditioner_apply",
        });
    }
    Ok(LinearOutcome {
        iters: report.iters,
        rel_residual: report.rel_residual,
        converged: report.converged,
        diagnosis: report.diagnosis,
    })
}

/// Solve `F(x) = 0` with matrix-free Newton--Krylov and direct typed error propagation.
///
/// The Eisenstat--Walker forcing of each step after the first is never below
/// `0.5 target / |F|` (Kelley 1995, eq. 6.20): a linear solve that tight already
/// carries the step to the target, and a tighter one is unreachable for a Jacobian
/// action with rounding or finite-difference error in it.
///
/// # Errors
/// Returns [`FallibleNewtonError::Problem`] with the owner's exact refusal (never encoded
/// as `NaN`), [`FallibleNewtonError::Cancelled`] on cooperative `Cx` cancellation, or a
/// configuration/dimension/non-finiteness error.
#[allow(clippy::too_many_lines)]
pub fn solve_fallible_newton_krylov<P: FallibleNonlinearProblem>(
    problem: &P,
    x: Vec<f64>,
    config: NewtonKrylovConfig,
    max_iterations: usize,
    cx: &Cx<'_>,
) -> Result<FallibleNewtonSolution, FallibleNewtonError<P::Error>> {
    let mut workspace = FallibleNewtonWorkspace::default();
    workspace.solution.x = x;
    solve_prepared(problem, config, max_iterations, &mut workspace, None, cx)?;
    Ok(workspace.solution)
}

/// Solve using retained buffers, borrowing the solution until the next solve.
///
/// The supplied initial state is copied into the workspace. The solver performs
/// no allocation after a call with at least these dimensions and budgets.
///
/// # Errors
/// The same typed configuration, callback and cancellation refusals as
/// [`solve_fallible_newton_krylov`]. Workspace contents after refusal are scratch,
/// not a completed solution; the workspace can be used for the next call.
pub fn solve_fallible_newton_krylov_reuse<'w, P: FallibleNonlinearProblem>(
    problem: &P,
    x: &[f64],
    config: NewtonKrylovConfig,
    max_iterations: usize,
    workspace: &'w mut FallibleNewtonWorkspace,
    cx: &Cx<'_>,
) -> Result<&'w mut FallibleNewtonSolution, FallibleNewtonError<P::Error>> {
    workspace.solution.x.clear();
    workspace.solution.x.extend_from_slice(x);
    solve_prepared(problem, config, max_iterations, workspace, None, cx)?;
    Ok(&mut workspace.solution)
}

/// Solve `F(x) = 0` using matrix-free Newton--GCRO-DR, recycling smallest
/// singular-value search modes across outer Newton steps and caller-owned
/// parameter continuation sequences.
///
/// Reuses the exact same Eisenstat--Walker forcing, globalization, and typed
/// refusal/cancellation semantics as [`solve_fallible_newton_krylov`], while
/// updating `subspace` across solves so consecutive slowly varying Jacobians
/// skip re-discovering small spectral modes.
///
/// # Errors
/// Returns [`FallibleNewtonError`] on invalid Newton or GCRO-DR config,
/// memory budget refusal, dimension mismatch, cooperative cancellation, or
/// problem callback refusal.
pub fn solve_fallible_newton_krylov_recycled<P: FallibleNonlinearProblem>(
    problem: &P,
    x: Vec<f64>,
    config: NewtonKrylovConfig,
    gcro_config: GcroDrConfig,
    subspace: &mut RecycledSubspace,
    max_iterations: usize,
    cx: &Cx<'_>,
) -> Result<FallibleNewtonSolution, FallibleNewtonError<P::Error>> {
    let mut workspace = FallibleNewtonWorkspace::default();
    workspace.solution.x = x;
    solve_prepared(
        problem,
        config,
        max_iterations,
        &mut workspace,
        Some((gcro_config, subspace)),
        cx,
    )?;
    Ok(workspace.solution)
}

/// Workspace-reusing variant of [`solve_fallible_newton_krylov_recycled`].
///
/// # Errors
/// Same typed configuration, callback, and cancellation refusals as
/// [`solve_fallible_newton_krylov_recycled`].
#[allow(clippy::too_many_arguments)]
pub fn solve_fallible_newton_krylov_recycled_reuse<'w, P: FallibleNonlinearProblem>(
    problem: &P,
    x: &[f64],
    config: NewtonKrylovConfig,
    gcro_config: GcroDrConfig,
    subspace: &mut RecycledSubspace,
    max_iterations: usize,
    workspace: &'w mut FallibleNewtonWorkspace,
    cx: &Cx<'_>,
) -> Result<&'w mut FallibleNewtonSolution, FallibleNewtonError<P::Error>> {
    workspace.solution.x.clear();
    workspace.solution.x.extend_from_slice(x);
    solve_prepared(
        problem,
        config,
        max_iterations,
        workspace,
        Some((gcro_config, subspace)),
        cx,
    )?;
    Ok(&mut workspace.solution)
}

#[allow(clippy::too_many_lines)]
fn solve_prepared<P: FallibleNonlinearProblem>(
    problem: &P,
    config: NewtonKrylovConfig,
    max_iterations: usize,
    workspace: &mut FallibleNewtonWorkspace,
    mut recycle: Option<(GcroDrConfig, &mut RecycledSubspace)>,
    cx: &Cx<'_>,
) -> Result<(), FallibleNewtonError<P::Error>> {
    validate_config(config)?;
    if let Some((gcro_cfg, _)) = recycle {
        gcro_cfg
            .validate()
            .map_err(|_| FallibleNewtonError::InvalidConfig("invalid GCRO-DR configuration"))?;
    }
    let n = problem.dimension();
    let FallibleNewtonWorkspace {
        solution,
        rhs,
        trial_x,
        trial_residual,
        step_vec,
        j_step,
        model,
        linear: linear_work,
    } = workspace;
    let FallibleNewtonSolution {
        x,
        residual,
        report,
        residual_evaluations,
        jacobian_evaluations,
    } = solution;
    if x.len() != n {
        return Err(FallibleNewtonError::Dimension {
            problem: n,
            state: x.len(),
        });
    }
    check_cancel(cx)?;
    for buffer in [
        &mut *residual,
        &mut *rhs,
        &mut *trial_x,
        &mut *trial_residual,
        &mut *step_vec,
        &mut *j_step,
        &mut *model,
    ] {
        buffer.resize(n, 0.0);
    }
    linear_work.prepare(n, config.linear_restart);
    report.history.clear();
    report.history.reserve(max_iterations);
    *residual_evaluations = 0;
    *jacobian_evaluations = 0;
    let mut residual_norm = eval_residual(problem, x, residual, 0, cx, residual_evaluations)?;
    let initial_norm = residual_norm.max(f64::MIN_POSITIVE);
    let target = config
        .absolute_tolerance
        .max(config.relative_tolerance * initial_norm);
    let mut previous_norm = residual_norm;
    let mut trust_radius = match config.globalization {
        Globalization::LineSearch(_) => 0.0,
        Globalization::TrustRegion(trust) => trust.initial_radius,
    };
    let history = &mut report.history;
    let mut iterations = 0usize;
    let mut terminal: Option<NewtonStallDiagnosis> = None;

    for _ in 0..max_iterations {
        check_cancel(cx)?;
        if residual_norm <= target || terminal.is_some() {
            break;
        }
        let residual_before = residual_norm;
        let forcing = if iterations == 0 {
            config.forcing_maximum
        } else {
            let ratio = residual_before / previous_norm.max(f64::MIN_POSITIVE);
            // After a first step that took a gear mesh's monolithic block from 1.07 to
            // 3.1e-12, the bare forcing asked FGMRES for 1e-13 of a finite-difference
            // action, which it cannot reach, where the stop at 1e-14 needed 1.6e-3.
            (config.forcing_gamma * fs_math::det::pow(ratio, config.forcing_exponent))
                .max(0.5 * target / residual_before)
                .clamp(config.forcing_minimum, config.forcing_maximum)
        };
        for (value, r) in rhs.iter_mut().zip(residual.iter()) {
            *value = -*r;
        }
        let linear = if let Some((gcro_cfg, ref mut subspace)) = recycle {
            solve_linear_gcro_dr(
                problem,
                x,
                rhs,
                iterations,
                gcro_cfg,
                subspace,
                config.max_linear_cycles,
                forcing,
                cx,
                jacobian_evaluations,
                linear_work,
            )?
        } else {
            solve_linear_fgmres(
                problem,
                x,
                rhs,
                iterations,
                config.linear_restart,
                config.max_linear_cycles,
                forcing,
                cx,
                jacobian_evaluations,
                linear_work,
            )?
        };
        if !linear.converged {
            terminal = Some(NewtonStallDiagnosis::LinearSolveFailed(
                linear.diagnosis.unwrap_or(StallDiagnosis::BudgetExhausted),
            ));
            break;
        }
        let direction = &linear_work.direction;
        let direction_norm = norm2(direction);
        if !direction_norm.is_finite() {
            terminal = Some(NewtonStallDiagnosis::NonFinite);
            break;
        }

        let iteration = iterations;
        let accepted = match config.globalization {
            Globalization::LineSearch(line) => {
                let mut alpha = 1.0_f64;
                let mut last_alpha = alpha;
                let mut found = None;
                while alpha >= line.minimum_step {
                    check_cancel(cx)?;
                    last_alpha = alpha;
                    for (value, (&xi, &di)) in trial_x.iter_mut().zip(x.iter().zip(direction)) {
                        *value = alpha.mul_add(di, xi);
                    }
                    let trial_norm = eval_residual(
                        problem,
                        trial_x,
                        trial_residual,
                        iteration + 1,
                        cx,
                        residual_evaluations,
                    )?;
                    if trial_norm <= (1.0 - line.armijo * alpha) * residual_before
                        || trial_norm <= target
                    {
                        found = Some((
                            trial_norm,
                            alpha,
                            None,
                            GlobalizationDecision::LineSearchAccepted,
                        ));
                        break;
                    }
                    alpha *= line.contraction;
                }
                if found.is_none() {
                    history.push(NewtonIteration {
                        iteration,
                        residual_before,
                        residual_after: residual_before,
                        forcing,
                        linear_relative_residual: linear.rel_residual,
                        linear_iterations: linear.iters,
                        newton_step_norm: direction_norm,
                        step_length: last_alpha,
                        reduction_ratio: None,
                        decision: GlobalizationDecision::LineSearchRejected,
                    });
                    iterations += 1;
                    terminal = Some(NewtonStallDiagnosis::LineSearchRejected);
                }
                found
            }
            Globalization::TrustRegion(trust) => {
                let alpha = if direction_norm > trust_radius {
                    trust_radius / direction_norm
                } else {
                    1.0
                };
                for (value, (&xi, &di)) in trial_x.iter_mut().zip(x.iter().zip(direction)) {
                    *value = alpha.mul_add(di, xi);
                }
                let trial_norm = eval_residual(
                    problem,
                    trial_x,
                    trial_residual,
                    iteration + 1,
                    cx,
                    residual_evaluations,
                )?;
                j_step.fill(0.0);
                for (value, &d) in step_vec.iter_mut().zip(direction) {
                    *value = alpha * d;
                }
                *jacobian_evaluations = jacobian_evaluations.saturating_add(1);
                problem
                    .jacobian_apply(x, step_vec, j_step, cx)
                    .map_err(FallibleNewtonError::Problem)?;
                check_cancel(cx)?;
                if j_step.iter().any(|v| !v.is_finite()) {
                    return Err(FallibleNewtonError::NonFiniteOperator {
                        iteration,
                        stage: "jacobian_apply",
                    });
                }
                for (value, (r, js)) in model.iter_mut().zip(residual.iter().zip(j_step.iter())) {
                    *value = r + js;
                }
                let predicted = residual_before - norm2(model);
                let actual = residual_before - trial_norm;
                let ratio = (predicted > 0.0 && predicted.is_finite() && actual.is_finite())
                    .then_some(actual / predicted);
                if trial_norm <= target
                    || (actual > 0.0 && ratio.is_some_and(|r| r >= trust.acceptance_ratio))
                {
                    if ratio.is_some_and(|r| r >= trust.expansion_ratio) && alpha < 1.0 {
                        trust_radius = (trust_radius * trust.expansion).min(trust.maximum_radius);
                    }
                    Some((
                        trial_norm,
                        alpha,
                        ratio,
                        GlobalizationDecision::TrustRegionAccepted,
                    ))
                } else {
                    trust_radius *= trust.shrink;
                    history.push(NewtonIteration {
                        iteration,
                        residual_before,
                        residual_after: residual_before,
                        forcing,
                        linear_relative_residual: linear.rel_residual,
                        linear_iterations: linear.iters,
                        newton_step_norm: direction_norm,
                        step_length: alpha,
                        reduction_ratio: ratio,
                        decision: GlobalizationDecision::TrustRegionRejected,
                    });
                    iterations += 1;
                    if trust_radius < trust.minimum_radius {
                        terminal = Some(NewtonStallDiagnosis::TrustRegionRadiusExhausted);
                    }
                    None
                }
            }
        };

        if let Some((trial_norm, step_length, ratio, decision)) = accepted {
            previous_norm = residual_before;
            core::mem::swap(x, trial_x);
            core::mem::swap(residual, trial_residual);
            residual_norm = trial_norm;
            history.push(NewtonIteration {
                iteration,
                residual_before,
                residual_after: trial_norm,
                forcing,
                linear_relative_residual: linear.rel_residual,
                linear_iterations: linear.iters,
                newton_step_norm: direction_norm,
                step_length,
                reduction_ratio: ratio,
                decision,
            });
            iterations += 1;
        }
    }

    let converged = residual_norm <= target;
    let diagnosis = if converged {
        None
    } else {
        Some(terminal.unwrap_or(NewtonStallDiagnosis::BudgetExhausted))
    };
    report.iterations = iterations;
    report.residual_norm = residual_norm;
    report.converged = converged;
    report.diagnosis = diagnosis;
    Ok(())
}

#[cfg(test)]
mod tests {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

    use super::*;

    fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                gate,
                arena,
                StreamKey {
                    seed: 1,
                    kernel_id: 2,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            f(&cx)
        })
    }

    #[derive(Debug, PartialEq, Eq)]
    struct DomainRefusal(&'static str);

    struct CoupledQuadratic {
        refuse_negative_x0: bool,
    }

    impl FallibleNonlinearProblem for CoupledQuadratic {
        type Error = DomainRefusal;

        fn dimension(&self) -> usize {
            2
        }

        fn residual(
            &self,
            x: &[f64],
            residual: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<(), Self::Error> {
            let _ = cx;
            if self.refuse_negative_x0 && x[0] < 0.0 {
                return Err(DomainRefusal("negative temperature"));
            }
            residual[0] = x[0] * x[0] + x[1] - 3.0;
            residual[1] = x[0] + x[1] * x[1] - 3.0;
            Ok(())
        }

        fn jacobian_apply(
            &self,
            x: &[f64],
            direction: &[f64],
            output: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<(), Self::Error> {
            let _ = cx;
            output[0] = 2.0 * x[0] * direction[0] + direction[1];
            output[1] = direction[0] + 2.0 * x[1] * direction[1];
            Ok(())
        }
    }

    /// A linear residual whose Jacobian action carries an erratic relative error of
    /// up to 1e-10, as a finite-difference action does: each component is scaled by
    /// `1 + 1e-10 h`, with `h` in `[-1, 1)` drawn from the bits of the direction.
    struct JitteredJacobianLinear;

    fn jitter(direction: &[f64], component: u64) -> f64 {
        let bits = direction
            .iter()
            .fold(0x9e37_79b9_7f4a_7c15 ^ component, |h, v| {
                (h ^ v.to_bits()).wrapping_mul(0x0000_0100_0000_01b3)
            });
        let h = f64::from(u32::try_from(bits >> 32).unwrap()) / 2_147_483_648.0 - 1.0;
        1.0 + 1.0e-10 * h
    }

    impl FallibleNonlinearProblem for JitteredJacobianLinear {
        type Error = DomainRefusal;

        fn dimension(&self) -> usize {
            2
        }

        fn residual(
            &self,
            x: &[f64],
            residual: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<(), Self::Error> {
            let _ = cx;
            residual[0] = 4.0 * x[0] + x[1] - 1.0;
            residual[1] = x[0] + 3.0 * x[1] - 2.0;
            Ok(())
        }

        fn jacobian_apply(
            &self,
            x: &[f64],
            direction: &[f64],
            output: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<(), Self::Error> {
            let _ = (x, cx);
            output[0] = (4.0 * direction[0] + direction[1]) * jitter(direction, 0);
            output[1] = (direction[0] + 3.0 * direction[1]) * jitter(direction, 1);
            Ok(())
        }
    }

    #[test]
    fn fallible_newton_krylov_asks_the_linear_solve_only_for_what_the_target_needs() {
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| {
            let cfg = NewtonKrylovConfig {
                absolute_tolerance: 1.0e-14,
                relative_tolerance: 0.0,
                linear_restart: 2,
                max_linear_cycles: 4,
                forcing_minimum: 1.0e-13,
                forcing_maximum: 1.0e-6,
                ..NewtonKrylovConfig::default()
            };
            let sol =
                solve_fallible_newton_krylov(&JitteredJacobianLinear, vec![0.0, 0.0], cfg, 25, cx)
                    .unwrap();
            assert!(sol.report.converged, "report: {:?}", sol.report);
            let steps = &sol.report.history;
            assert!(steps.len() >= 2, "report: {:?}", sol.report);
            for step in &steps[1..] {
                let floor = (0.5 * cfg.absolute_tolerance / step.residual_before).min(1.0e-6);
                assert!(step.forcing >= floor, "report: {:?}", sol.report);
            }
            // x = (1 / 11, 7 / 11)
            assert!((sol.x[0] - 1.0 / 11.0).abs() <= 1.0e-14, "{:?}", sol.x);
            assert!((sol.x[1] - 7.0 / 11.0).abs() <= 1.0e-14, "{:?}", sol.x);
        });
    }

    #[test]
    fn reusable_newton_workspace_matches_fresh_solves_after_owner_refusal() {
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| {
            let problem = CoupledQuadratic {
                refuse_negative_x0: true,
            };
            let mut workspace = FallibleNewtonWorkspace::default();
            for globalization in [
                Globalization::LineSearch(crate::LineSearchConfig::default()),
                Globalization::TrustRegion(crate::TrustRegionConfig::default()),
            ] {
                let cfg = NewtonKrylovConfig {
                    globalization,
                    absolute_tolerance: 1.0e-13,
                    relative_tolerance: 0.0,
                    ..NewtonKrylovConfig::default()
                };
                let fresh =
                    solve_fallible_newton_krylov(&problem, vec![2.5, 0.5], cfg, 25, cx).unwrap();
                assert!(fresh.report.converged);
                // Warm a solve that needs no Krylov action, then refuse a
                // different initial state before reusing every trial buffer.
                let root = solve_fallible_newton_krylov_reuse(
                    &problem,
                    &fresh.x,
                    cfg,
                    25,
                    &mut workspace,
                    cx,
                )
                .unwrap();
                assert_eq!(root.report.iterations, 0);
                let error = solve_fallible_newton_krylov_reuse(
                    &problem,
                    &[-0.5, 1.0],
                    cfg,
                    25,
                    &mut workspace,
                    cx,
                )
                .unwrap_err();
                assert!(matches!(
                    error,
                    FallibleNewtonError::Problem(DomainRefusal("negative temperature"))
                ));
                for initial in [[2.5, 0.5], [2.0, 2.0]] {
                    let fresh =
                        solve_fallible_newton_krylov(&problem, initial.to_vec(), cfg, 25, cx)
                            .unwrap();
                    let reused = solve_fallible_newton_krylov_reuse(
                        &problem,
                        &initial,
                        cfg,
                        25,
                        &mut workspace,
                        cx,
                    )
                    .unwrap();
                    assert_eq!(&*reused, &fresh);
                }
            }
        });
    }

    #[test]
    fn fallible_newton_krylov_converges_and_propagates_owner_errors_without_nan() {
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| {
            let problem = CoupledQuadratic {
                refuse_negative_x0: true,
            };
            let cfg = NewtonKrylovConfig {
                absolute_tolerance: 1e-13,
                relative_tolerance: 1e-13,
                linear_restart: 4,
                max_linear_cycles: 4,
                ..NewtonKrylovConfig::default()
            };
            let sol = solve_fallible_newton_krylov(&problem, vec![2.5, 0.5], cfg, 25, cx).unwrap();
            assert!(sol.report.converged, "report: {:?}", sol.report);
            // Positive root: x0 = x1 = (-1 + sqrt(13)) / 2
            let expected = (-1.0 + 13.0_f64.sqrt()) * 0.5;
            assert!((sol.x[0] - expected).abs() < 1e-12);
            assert!((sol.x[1] - expected).abs() < 1e-12);

            // Owner refusal travels directly as Err(Problem(DomainRefusal)), never NaN!
            let err = solve_fallible_newton_krylov(&problem, vec![-0.5, 1.0], cfg, 25, cx)
                .expect_err("domain refusal must propagate");
            assert!(matches!(
                err,
                FallibleNewtonError::Problem(DomainRefusal("negative temperature"))
            ));
        });

        // Pre-cancelled Cx immediately returns Cancelled without evaluating problem.
        gate.request();
        with_cx(&gate, |cx| {
            let problem = CoupledQuadratic {
                refuse_negative_x0: false,
            };
            let err = solve_fallible_newton_krylov(
                &problem,
                vec![2.0, 2.0],
                NewtonKrylovConfig::default(),
                25,
                cx,
            )
            .expect_err("cancelled context must abort");
            assert!(matches!(err, FallibleNewtonError::Cancelled));
        });
    }

    #[test]
    fn infallible_nonlinear_blanket_adapter_solves_and_cancels() {
        struct PlainQuadratic;
        impl NonlinearProblem for PlainQuadratic {
            fn dimension(&self) -> usize {
                2
            }
            fn residual(&self, x: &[f64], r: &mut [f64]) {
                r[0] = x[0] * x[0] + x[1] - 3.0;
                r[1] = x[0] - x[1];
            }
            fn jacobian_apply(&self, x: &[f64], d: &[f64], out: &mut [f64]) {
                out[0] = 2.0 * x[0] * d[0] + d[1];
                out[1] = d[0] - d[1];
            }
        }

        let gate = CancelGate::new_clock_free();
        let cfg = NewtonKrylovConfig {
            absolute_tolerance: 1e-13,
            relative_tolerance: 1e-13,
            linear_restart: 4,
            max_linear_cycles: 4,
            ..NewtonKrylovConfig::default()
        };
        with_cx(&gate, |cx| {
            let p = PlainQuadratic;
            let sol =
                solve_fallible_newton_krylov(&InfallibleNonlinear(&p), vec![2.5, 0.5], cfg, 25, cx)
                    .expect("blanket adapter converges");
            assert!(sol.report.converged);
            let expected = (-1.0 + 13.0_f64.sqrt()) * 0.5;
            assert!((sol.x[0] - expected).abs() < 1e-12);
            assert!((sol.x[1] - expected).abs() < 1e-12);
        });

        gate.request();
        with_cx(&gate, |cx| {
            let err = solve_fallible_newton_krylov(
                &InfallibleNonlinear(PlainQuadratic),
                vec![2.5, 0.5],
                cfg,
                25,
                cx,
            )
            .expect_err("cancelled context aborts blanket adapter");
            assert!(matches!(err, FallibleNewtonError::Cancelled));
        });
    }

    #[test]
    fn fallible_newton_krylov_recycled_cuts_jacobian_work_across_continuation_and_matches_root() {
        /// Ill-conditioned nonlinear continuation problem with clustered small
        /// eigenvalues and mild nonsymmetric coupling, mirroring structural
        /// tangent continuation where GCRO-DR deflates persistent low modes.
        struct ShiftedNonlinearSweep {
            n: usize,
            load_scale: f64,
        }

        impl ShiftedNonlinearSweep {
            fn diag(&self, i: usize) -> f64 {
                if i < 6 {
                    // Six persistent small modes that stall short-restart GMRES.
                    0.02 + 0.008 * (i as f64)
                } else {
                    1.0 + 0.15 * ((i - 6) as f64)
                }
            }
        }

        impl FallibleNonlinearProblem for ShiftedNonlinearSweep {
            type Error = DomainRefusal;

            fn dimension(&self) -> usize {
                self.n
            }

            fn residual(
                &self,
                x: &[f64],
                r: &mut [f64],
                _cx: &Cx<'_>,
            ) -> Result<(), Self::Error> {
                for i in 0..self.n {
                    let prev = if i > 0 { 0.04 * x[i - 1] } else { 0.0 };
                    let next = if i + 1 < self.n { -0.04 * x[i + 1] } else { 0.0 };
                    let rhs_i = self.load_scale * (1.0 + 0.25 * ((i % 5) as f64));
                    r[i] = self.diag(i) * x[i] + prev + next + 0.015 * x[i] * x[i] * x[i] - rhs_i;
                }
                Ok(())
            }

            fn jacobian_apply(
                &self,
                x: &[f64],
                d: &[f64],
                out: &mut [f64],
                _cx: &Cx<'_>,
            ) -> Result<(), Self::Error> {
                for i in 0..self.n {
                    let prev = if i > 0 { 0.04 * d[i - 1] } else { 0.0 };
                    let next = if i + 1 < self.n { -0.04 * d[i + 1] } else { 0.0 };
                    out[i] = (self.diag(i) + 0.045 * x[i] * x[i]) * d[i] + prev + next;
                }
                Ok(())
            }
        }

        let n = 48usize;
        let gate = CancelGate::new_clock_free();
        let nk_cfg = NewtonKrylovConfig {
            absolute_tolerance: 1e-10,
            relative_tolerance: 1e-10,
            linear_restart: 8,
            max_linear_cycles: 40,
            forcing_minimum: 1e-6,
            forcing_maximum: 1e-3,
            ..NewtonKrylovConfig::default()
        };
        let gcro_cfg = GcroDrConfig {
            restart: 8,
            recycle_dim: 6,
            ..GcroDrConfig::default()
        };

        let loads = [0.25_f64, 0.50, 0.75, 1.00];
        with_cx(&gate, |cx| {
            let mut x_plain = vec![0.0_f64; n];
            let mut x_gcro = vec![0.0_f64; n];
            let mut plain_jac = 0u64;
            let mut gcro_jac = 0u64;
            let mut subspace = RecycledSubspace::new(n);

            for &load_scale in &loads {
                let problem = ShiftedNonlinearSweep { n, load_scale };
                let sol_plain = solve_fallible_newton_krylov(&problem, x_plain, nk_cfg, 25, cx)
                    .expect("plain Newton-Krylov converges");
                assert!(sol_plain.report.converged);
                plain_jac += sol_plain.jacobian_evaluations;
                x_plain = sol_plain.x;

                let sol_gcro = solve_fallible_newton_krylov_recycled(
                    &problem,
                    x_gcro,
                    nk_cfg,
                    gcro_cfg,
                    &mut subspace,
                    25,
                    cx,
                )
                .expect("recycled Newton-GCRO-DR converges");
                assert!(sol_gcro.report.converged);
                gcro_jac += sol_gcro.jacobian_evaluations;
                x_gcro = sol_gcro.x;

                let max_diff = x_plain
                    .iter()
                    .zip(&x_gcro)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_diff < 1e-8,
                    "load={load_scale}: recycled root diverged from plain FGMRES by {max_diff:.3e}"
                );
            }

            assert!(!subspace.is_empty(), "GCRO-DR must populate recycled subspace");
            assert!(
                gcro_jac < plain_jac,
                "recycled Newton-GCRO-DR ({gcro_jac} Jv) should beat plain restarted FGMRES ({plain_jac} Jv)"
            );
        });
    }

    #[test]
    fn fallible_newton_krylov_recycled_propagates_owner_error_cancellation_and_bad_config() {
        struct RefusingTangent;
        impl FallibleNonlinearProblem for RefusingTangent {
            type Error = DomainRefusal;
            fn dimension(&self) -> usize {
                3
            }
            fn residual(
                &self,
                x: &[f64],
                r: &mut [f64],
                _cx: &Cx<'_>,
            ) -> Result<(), Self::Error> {
                for i in 0..3 {
                    r[i] = x[i] - 1.0;
                }
                Ok(())
            }
            fn jacobian_apply(
                &self,
                _x: &[f64],
                _d: &[f64],
                _out: &mut [f64],
                _cx: &Cx<'_>,
            ) -> Result<(), Self::Error> {
                Err(DomainRefusal("tangent refused"))
            }
        }

        let gate = CancelGate::new_clock_free();
        let cfg = NewtonKrylovConfig::default();
        let mut subspace = RecycledSubspace::new(3);

        with_cx(&gate, |cx| {
            // Invalid GCRO-DR config fails closed before evaluating problem.
            let bad = solve_fallible_newton_krylov_recycled(
                &RefusingTangent,
                vec![0.0; 3],
                cfg,
                GcroDrConfig {
                    restart: 0,
                    ..GcroDrConfig::default()
                },
                &mut subspace,
                5,
                cx,
            )
            .expect_err("zero restart refused");
            assert!(matches!(bad, FallibleNewtonError::InvalidConfig(_)));

            // Tight memory cap fails closed.
            let mem = solve_fallible_newton_krylov_recycled(
                &RefusingTangent,
                vec![0.0; 3],
                cfg,
                GcroDrConfig {
                    max_bytes: 8,
                    ..GcroDrConfig::default()
                },
                &mut subspace,
                5,
                cx,
            )
            .expect_err("tight memory cap refused");
            assert!(matches!(mem, FallibleNewtonError::InvalidConfig(_)));

            // Owner tangent refusal propagates verbatim without NaN encoding.
            let err = solve_fallible_newton_krylov_recycled(
                &RefusingTangent,
                vec![0.0; 3],
                cfg,
                GcroDrConfig::default(),
                &mut subspace,
                5,
                cx,
            )
            .expect_err("owner refusal must propagate");
            assert!(matches!(
                err,
                FallibleNewtonError::Problem(DomainRefusal("tangent refused"))
            ));
        });

        // Pre-cancelled Cx immediately returns Cancelled.
        gate.request();
        with_cx(&gate, |cx| {
            let err = solve_fallible_newton_krylov_recycled(
                &RefusingTangent,
                vec![0.0; 3],
                cfg,
                GcroDrConfig::default(),
                &mut subspace,
                5,
                cx,
            )
            .expect_err("cancelled context must abort");
            assert!(matches!(err, FallibleNewtonError::Cancelled));
        });
    }
}
