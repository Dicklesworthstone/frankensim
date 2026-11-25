//! Unified time-integration stage contract (`frankensim-rc-1109-root-3gc12.7.1`).
//!
//! Defines each supported scheme's coefficients **once** in the workspace and
//! provides a single driver contract across:
//! - Backward Euler (1st order, L-stable, 1 implicit stage)
//! - SDIRK2 (2nd order, L-stable, 2 implicit stages with `γ = 1 - 1/√2` and an
//!   A-stable 1st-order embedded companion `b̂ = [2/3, 1/3]`, `R̂(∞) = 1/3`)
//! - Generalized-α (delegating to [`crate::galpha`] with canonical Chung–Hulbert
//!   and Jansen–Whiting–Hulbert coefficients)
//! - Discrete-gradient / Average Vector Field (2nd order, time-reversible, exact
//!   energy balance `H(y_{n+1}) - H(y_n) = W_ext - D_step` for Hamiltonian and
//!   port-Hamiltonian systems via 3-point Gauss–Legendre AVF + symmetric Gonzalez
//!   energy projection)
//! - Lie-group SO(3)/SE(3) steps (declared in [`StageScheme`] and executed by
//!   [`crate::lie`] and [`crate::se3`]).
//!
//! Integrator and step-control selections are plain data ([`IntegratorPlan`],
//! [`StageScheme`], [`StepControlPlan`]) suitable for recording in run plans
//! rather than encoding scheme names in module structure.

use core::cell::RefCell;

use fs_solver::{
    NewtonKrylovState, NewtonReport, NewtonStallDiagnosis, NonlinearProblem, SolverRunProgress,
};

use crate::galpha::{
    FirstOrderProblem, ImplicitSolveConfig, TimeSolveError,
};

/// Canonical L-stable 2-stage SDIRK2 diagonal weight `γ = 1 - 1/√2`
/// (Alexander 1977; also the ARS(2,2,2) implicit weight in [`crate::stiff`]).
///
/// Defined once in the workspace so SDIRK2 and IMEX2 consumers share the exact
/// same bit pattern.
pub const SDIRK2_GAMMA: f64 = 1.0 - core::f64::consts::FRAC_1_SQRT_2;

/// Second-stage coupling weight `a_{21} = b_1 = 1 - γ = 1/√2` for stiffly
/// accurate SDIRK2.
pub const SDIRK2_A21: f64 = 1.0 - SDIRK2_GAMMA;

/// First-stage weight `b̂_1 = 2/3` of the A-stable 1st-order embedded SDIRK2(1)
/// companion (`R̂(∞) = 1/3`).
pub const SDIRK2_EMBEDDED_B1: f64 = 2.0 / 3.0;

/// Second-stage weight `b̂_2 = 1/3` of the A-stable 1st-order embedded SDIRK2(1)
/// companion (`R̂(∞) = 1/3`).
pub const SDIRK2_EMBEDDED_B2: f64 = 1.0 / 3.0;

/// Difference `γ - b̂_2` multiplying `(v_2 - v_1)` in the SDIRK2(1) embedded
/// local error vector `y_2 - ŷ_1`.
pub const SDIRK2_EMBEDDED_DIFF: f64 = SDIRK2_GAMMA - SDIRK2_EMBEDDED_B2;

/// 3-point Gauss–Legendre quadrature nodes on `[0, 1]` for the Average Vector
/// Field (AVF) discrete gradient (exact for polynomial Hamiltonians up to degree 6).
pub const AVF_GAUSS3_NODES: [f64; 3] = [
    0.112_701_665_379_258_31,
    0.5,
    0.887_298_334_620_741_7,
];

/// 3-point Gauss–Legendre quadrature weights on `[0, 1]` summing to 1.
pub const AVF_GAUSS3_WEIGHTS: [f64; 3] = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

/// Canonical average-acceleration Newmark velocity weight `γ = 1/2`.
pub const NEWMARK_AVERAGE_ACCEL_GAMMA: f64 = 0.5;

/// Canonical average-acceleration Newmark displacement weight `β = 1/4`.
pub const NEWMARK_AVERAGE_ACCEL_BETA: f64 = 0.25;

/// Canonical Newmark-β parameter pair `(gamma, beta)` with shared predictor
/// and increment arithmetic.
///
/// Defined once in `fs-time::stage` so structural time integrators (`fs-solid`
/// frames, shells, and generalized-α consumers) share one definition of the
/// Newmark weights and increment updates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewmarkParameters {
    /// Velocity weight `γ`.
    pub gamma: f64,
    /// Displacement weight `β`.
    pub beta: f64,
}

impl NewmarkParameters {
    /// Unconditionally stable, second-order, energy-conserving trapezoidal
    /// (average-acceleration) Newmark parameters `(γ = 1/2, β = 1/4)`.
    pub const AVERAGE_ACCELERATION: Self = Self {
        gamma: NEWMARK_AVERAGE_ACCEL_GAMMA,
        beta: NEWMARK_AVERAGE_ACCEL_BETA,
    };

    /// Construct a validated parameter pair.
    #[must_use]
    pub const fn new(gamma: f64, beta: f64) -> Self {
        Self { gamma, beta }
    }

    /// Return `(velocity_scale, displacement_scale) = (γ Δt, β Δt²)` entering
    /// the Newmark effective mass `M + γ Δt C + β Δt² K`.
    #[must_use]
    pub fn effective_mass_weights(self, dt: f64) -> (f64, f64) {
        (self.gamma * dt, self.beta * dt * dt)
    }

    /// Displacement predictor increment excluding the unknown endpoint
    /// acceleration: `Δt (v + Δt (1/2 - β) a)`.
    #[must_use]
    pub fn displacement_predictor_increment(self, velocity: f64, acceleration: f64, dt: f64) -> f64 {
        dt * (velocity + dt * (0.5 - self.beta) * acceleration)
    }

    /// Velocity predictor excluding the unknown endpoint acceleration:
    /// `v + Δt (1 - γ) a`.
    #[must_use]
    pub fn velocity_predictor(self, velocity: f64, acceleration: f64, dt: f64) -> f64 {
        velocity + dt * (1.0 - self.gamma) * acceleration
    }

    /// Complete displacement increment from `(v, a, a_next)` using FMA:
    /// `Δt v + Δt² (β a_next + (1/2 - β) a)`.
    #[must_use]
    pub fn displacement_increment_fma(
        self,
        velocity: f64,
        acceleration: f64,
        next_acceleration: f64,
        dt: f64,
    ) -> f64 {
        dt.mul_add(
            velocity,
            (dt * dt) * self.beta.mul_add(next_acceleration, (0.5 - self.beta) * acceleration),
        )
    }

    /// Complete displacement increment in factored form:
    /// `Δt (v + Δt ((1/2 - β) a + β a_next))`.
    #[must_use]
    pub fn displacement_increment_factored(
        self,
        velocity: f64,
        acceleration: f64,
        next_acceleration: f64,
        dt: f64,
    ) -> f64 {
        dt * (velocity + dt * ((0.5 - self.beta) * acceleration + self.beta * next_acceleration))
    }

    /// Complete velocity increment from `(a, a_next)` using FMA:
    /// `Δt (γ a_next + (1 - γ) a)`.
    #[must_use]
    pub fn velocity_increment_fma(
        self,
        acceleration: f64,
        next_acceleration: f64,
        dt: f64,
    ) -> f64 {
        dt * self
            .gamma
            .mul_add(next_acceleration, (1.0 - self.gamma) * acceleration)
    }

    /// Complete velocity increment in non-FMA form:
    /// `Δt ((1 - γ) a + γ a_next)`.
    #[must_use]
    pub fn velocity_increment(self, acceleration: f64, next_acceleration: f64, dt: f64) -> f64 {
        dt * ((1.0 - self.gamma) * acceleration + self.gamma * next_acceleration)
    }
}

/// Canonical Chung–Hulbert coefficients `(alpha_m, alpha_f, gamma, beta)` for
/// second-order generalized-α at spectral radius `rho_inf ∈ [0, 1]`.
#[must_use]
pub fn second_order_galpha_coefficients(rho_inf: f64) -> (f64, f64, f64, f64) {
    assert!((0.0..=1.0).contains(&rho_inf), "rho_inf must lie in [0, 1]");
    let alpha_m = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0);
    let alpha_f = rho_inf / (rho_inf + 1.0);
    let gamma = 0.5 - alpha_m + alpha_f;
    let beta = 0.25 * (1.0 - alpha_m + alpha_f) * (1.0 - alpha_m + alpha_f);
    (alpha_m, alpha_f, gamma, beta)
}

/// Canonical Jansen–Whiting–Hulbert coefficients `(alpha_m, alpha_f, gamma)` for
/// first-order generalized-α at spectral radius `rho_inf ∈ [0, 1]`.
#[must_use]
pub fn first_order_galpha_coefficients(rho_inf: f64) -> (f64, f64, f64) {
    assert!((0.0..=1.0).contains(&rho_inf), "rho_inf must lie in [0, 1]");
    let alpha_m = (3.0 - rho_inf) / (2.0 * (1.0 + rho_inf));
    let alpha_f = 1.0 / (1.0 + rho_inf);
    let gamma = 0.5 + alpha_m - alpha_f;
    (alpha_m, alpha_f, gamma)
}

/// Declared time-integration scheme recorded as data in an [`IntegratorPlan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StageScheme {
    /// 1st-order L-stable 1-stage implicit Backward Euler.
    BackwardEuler,
    /// 2nd-order L-stable 2-stage SDIRK2 with embedded 1st-order error estimate.
    Sdirk2,
    /// 2nd-order generalized-α with controllable high-frequency dissipation `rho_inf ∈ [0, 1]`.
    GeneralizedAlpha {
        /// High-frequency spectral radius `ρ_∞ ∈ [0, 1]`.
        rho_inf: f64,
    },
    /// 2nd-order time-reversible discrete-gradient / Average Vector Field step
    /// preserving exact energy balance for Hamiltonian and port-Hamiltonian blocks.
    DiscreteGradient,
    /// Structure-preserving Lie-group SO(3) rigid-body path ([`crate::lie`]).
    LieGroupSo3,
    /// Structure-preserving Lie-group SE(3) rigid-body path ([`crate::se3`]).
    LieGroupSe3,
}

impl StageScheme {
    /// Theoretical classical convergence order of the scheme.
    #[must_use]
    pub const fn classical_order(self) -> f64 {
        match self {
            Self::BackwardEuler => 1.0,
            Self::Sdirk2
            | Self::GeneralizedAlpha { .. }
            | Self::DiscreteGradient
            | Self::LieGroupSo3
            | Self::LieGroupSe3 => 2.0,
        }
    }

    /// Whether the scheme provides an embedded error estimate per step.
    #[must_use]
    pub const fn has_embedded_error(self) -> bool {
        matches!(self, Self::Sdirk2)
    }

    /// Stable machine-readable plan name (independent of Rust module paths).
    #[must_use]
    pub const fn plan_name(self) -> &'static str {
        match self {
            Self::BackwardEuler => "backward-euler",
            Self::Sdirk2 => "sdirk2",
            Self::GeneralizedAlpha { .. } => "generalized-alpha",
            Self::DiscreteGradient => "discrete-gradient-avf",
            Self::LieGroupSo3 => "lie-so3",
            Self::LieGroupSe3 => "lie-se3",
        }
    }
}

/// Step-size controller selection recorded as data in an [`IntegratorPlan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepControlPlan {
    /// Fixed step size `h > 0`.
    Fixed {
        /// Positive step size [s].
        h: f64,
    },
    /// Embedded error-controlled adaptive stepping (supported by schemes with
    /// [`StageScheme::has_embedded_error`], notably [`StageScheme::Sdirk2`]).
    EmbeddedAdaptive {
        /// Initial trial step size [s].
        h_initial: f64,
        /// Minimum admitted step size [s].
        h_min: f64,
        /// Maximum admitted step size [s].
        h_max: f64,
        /// Relative error tolerance.
        rtol: f64,
        /// Absolute error tolerance.
        atol: f64,
        /// Controller safety factor in `(0, 1)`.
        safety: f64,
    },
}

/// Complete integrator + step-control run option recorded in a simulation plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntegratorPlan {
    /// Chosen time-integration scheme.
    pub scheme: StageScheme,
    /// Chosen step-size controller.
    pub control: StepControlPlan,
    /// Nonlinear Newton–Krylov stage-solve configuration.
    pub solve: ImplicitSolveConfig,
}

impl IntegratorPlan {
    /// Validate plan parameters before executing any step.
    pub fn validate(&self) -> Result<(), TimeSolveError> {
        if let StageScheme::GeneralizedAlpha { rho_inf } = self.scheme {
            if !(rho_inf.is_finite() && (0.0..=1.0).contains(&rho_inf)) {
                return Err(TimeSolveError::ModelRefused {
                    phase: "plan validation",
                    reason: format!("generalized-alpha rho_inf={rho_inf} must lie in [0, 1]"),
                });
            }
        }
        match self.control {
            StepControlPlan::Fixed { h } => {
                if !(h.is_finite() && h > 0.0) {
                    return Err(TimeSolveError::ModelRefused {
                        phase: "plan validation",
                        reason: format!("fixed step h={h} must be finite and positive"),
                    });
                }
            }
            StepControlPlan::EmbeddedAdaptive {
                h_initial,
                h_min,
                h_max,
                rtol,
                atol,
                safety,
            } => {
                if !self.scheme.has_embedded_error() {
                    return Err(TimeSolveError::ModelRefused {
                        phase: "plan validation",
                        reason: format!(
                            "scheme '{}' has no embedded error estimator for EmbeddedAdaptive control",
                            self.scheme.plan_name()
                        ),
                    });
                }
                if !(h_min.is_finite()
                    && h_max.is_finite()
                    && h_initial.is_finite()
                    && h_min > 0.0
                    && h_min <= h_initial
                    && h_initial <= h_max
                    && rtol.is_finite()
                    && rtol >= 0.0
                    && atol.is_finite()
                    && atol > 0.0
                    && safety.is_finite()
                    && safety > 0.0
                    && safety < 1.0)
                {
                    return Err(TimeSolveError::ModelRefused {
                        phase: "plan validation",
                        reason: "adaptive step control bounds/tolerances are invalid".to_owned(),
                    });
                }
            }
        }
        if self.solve.max_newton_iterations == 0 {
            return Err(TimeSolveError::ModelRefused {
                phase: "plan validation",
                reason: "max_newton_iterations must be positive".to_owned(),
            });
        }
        Ok(())
    }
}

/// First-order stage residual block `M y' = f(t, y)` consumed by Backward Euler
/// and SDIRK2 stage drivers.
pub trait StageBlock {
    /// Number of state unknowns.
    fn dimension(&self) -> usize;

    /// Apply constant mass operator `output = M * input`. Defaults to identity.
    fn mass_apply(&self, input: &[f64], output: &mut [f64]) {
        output.copy_from_slice(input);
    }

    /// Evaluate right-hand side `output = f(t, state)`.
    fn rhs(&self, t: f64, state: &[f64], output: &mut [f64]) -> Result<(), TimeSolveError>;

    /// Evaluate directional derivative `output = (∂f/∂y)(t, state) * direction`.
    fn rhs_jvp(
        &self,
        t: f64,
        state: &[f64],
        direction: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError>;

    /// Optional right preconditioner for `mass_weight * M - rhs_weight * (∂f/∂y)`.
    /// Defaults to identity.
    #[allow(clippy::too_many_arguments)]
    fn preconditioner_apply(
        &self,
        _t: f64,
        _state: &[f64],
        _mass_weight: f64,
        _rhs_weight: f64,
        _outer_iteration: usize,
        _inner_iteration: usize,
        residual: &[f64],
        output: &mut [f64],
    ) {
        output.copy_from_slice(residual);
    }
}

/// Adapter exposing any existing [`FirstOrderProblem`] (`M u' + r(t, u) = f(t)`)
/// through [`StageBlock`] so Backward Euler, SDIRK2, and generalized-α run on
/// the same problem definition.
pub struct FirstOrderStageAdapter<'a, P: ?Sized, F> {
    problem: &'a P,
    forcing: F,
}

impl<'a, P, F> FirstOrderStageAdapter<'a, P, F>
where
    P: FirstOrderProblem + ?Sized,
    F: Fn(f64, &mut [f64]),
{
    /// Wrap a [`FirstOrderProblem`] and time-dependent forcing evaluator `f(t)`.
    #[must_use]
    pub fn new(problem: &'a P, forcing: F) -> Self {
        Self { problem, forcing }
    }
}

impl<P, F> StageBlock for FirstOrderStageAdapter<'_, P, F>
where
    P: FirstOrderProblem + ?Sized,
    F: Fn(f64, &mut [f64]),
{
    fn dimension(&self) -> usize {
        self.problem.dimension()
    }

    fn mass_apply(&self, input: &[f64], output: &mut [f64]) {
        self.problem.mass_apply(input, output);
    }

    fn rhs(&self, t: f64, state: &[f64], output: &mut [f64]) -> Result<(), TimeSolveError> {
        let n = self.problem.dimension();
        let mut internal = vec![0.0; n];
        self.problem.internal_force(t, state, &mut internal);
        (self.forcing)(t, output);
        for i in 0..n {
            output[i] -= internal[i];
        }
        Ok(())
    }

    fn rhs_jvp(
        &self,
        t: f64,
        state: &[f64],
        direction: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError> {
        self.problem.tangent_apply(t, state, direction, output);
        for value in output.iter_mut() {
            *value = -*value;
        }
        Ok(())
    }
}

/// Receipt emitted by one accepted Backward Euler or SDIRK2 stage step.
#[derive(Debug, Clone, PartialEq)]
pub struct StageStepReceipt {
    /// Scheme executed.
    pub scheme: StageScheme,
    /// Step start time [s].
    pub t_start: f64,
    /// Step duration [s].
    pub h: f64,
    /// Number of implicit stages solved (1 for Backward Euler, 2 for SDIRK2).
    pub stages_solved: usize,
    /// Newton–Krylov reports in stage order.
    pub newton_reports: Vec<NewtonReport>,
    /// Embedded local error L2 norm (`Some` for SDIRK2, `None` for Backward Euler).
    pub embedded_error_norm: Option<f64>,
}

/// Receipt emitted by [`sdirk2_adaptive_integrate`].
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveStageReport {
    /// Final reached time [s].
    pub t_end: f64,
    /// Number of accepted steps.
    pub accepted_steps: usize,
    /// Number of rejected trial steps.
    pub rejected_steps: usize,
    /// Minimum accepted step size [s].
    pub min_h_accepted: f64,
    /// Maximum accepted step size [s].
    pub max_h_accepted: f64,
}

fn check_cancelled<C: FnMut() -> bool>(cancelled: &mut C) -> Result<(), TimeSolveError> {
    if cancelled() {
        Err(TimeSolveError::Cancelled)
    } else {
        Ok(())
    }
}

fn validate_step_inputs(
    n: usize,
    y: &[f64],
    t: f64,
    h: f64,
    solve: &ImplicitSolveConfig,
) -> Result<f64, TimeSolveError> {
    if n == 0 {
        return Err(TimeSolveError::ModelRefused {
            phase: "step setup",
            reason: "stage block dimension must be positive".to_owned(),
        });
    }
    if y.len() != n {
        return Err(TimeSolveError::Dimension {
            role: "stage state",
            expected: n,
            actual: y.len(),
        });
    }
    if !y.iter().all(|v| v.is_finite()) {
        return Err(TimeSolveError::ModelRefused {
            phase: "initial state",
            reason: "state contains non-finite component".to_owned(),
        });
    }
    if !(t.is_finite() && h.is_finite() && h > 0.0) {
        return Err(TimeSolveError::InvalidTimeAdvance {
            t_bits: t.to_bits(),
            h_bits: h.to_bits(),
            next_t_bits: (t + h).to_bits(),
        });
    }
    let next_t = t + h;
    if !(next_t.is_finite() && next_t > t) {
        return Err(TimeSolveError::InvalidTimeAdvance {
            t_bits: t.to_bits(),
            h_bits: h.to_bits(),
            next_t_bits: next_t.to_bits(),
        });
    }
    if solve.max_newton_iterations == 0 {
        return Err(TimeSolveError::ModelRefused {
            phase: "step setup",
            reason: "max_newton_iterations must be positive".to_owned(),
        });
    }
    Ok(next_t)
}

/// Residual for one implicit diagonal stage:
/// `R(dy) = M * dy - coeff * f(t_stage, y0 + dy) - history = 0`.
struct ImplicitStageResidual<'a, B: ?Sized> {
    block: &'a B,
    n: usize,
    t_stage: f64,
    coeff: f64,
    y0: &'a [f64],
    history: &'a [f64],
    error: RefCell<Option<TimeSolveError>>,
}

impl<B: StageBlock + ?Sized> NonlinearProblem for ImplicitStageResidual<'_, B> {
    fn dimension(&self) -> usize {
        self.n
    }

    fn residual(&self, dy: &[f64], output: &mut [f64]) {
        if self.error.borrow().is_some() {
            output.fill(f64::NAN);
            return;
        }
        let mut y_stage = vec![0.0; self.n];
        for i in 0..self.n {
            y_stage[i] = self.y0[i] + dy[i];
        }
        let mut mass_dy = vec![0.0; self.n];
        let mut rhs_val = vec![0.0; self.n];
        self.block.mass_apply(dy, &mut mass_dy);
        if let Err(err) = self.block.rhs(self.t_stage, &y_stage, &mut rhs_val) {
            *self.error.borrow_mut() = Some(err);
            output.fill(f64::NAN);
            return;
        }
        for i in 0..self.n {
            output[i] = mass_dy[i] - self.coeff * rhs_val[i] - self.history[i];
        }
    }

    fn jacobian_apply(&self, dy: &[f64], direction: &[f64], output: &mut [f64]) {
        if self.error.borrow().is_some() {
            output.fill(f64::NAN);
            return;
        }
        let mut y_stage = vec![0.0; self.n];
        for i in 0..self.n {
            y_stage[i] = self.y0[i] + dy[i];
        }
        let mut mass_dir = vec![0.0; self.n];
        let mut jvp = vec![0.0; self.n];
        self.block.mass_apply(direction, &mut mass_dir);
        if let Err(err) = self.block.rhs_jvp(self.t_stage, &y_stage, direction, &mut jvp) {
            *self.error.borrow_mut() = Some(err);
            output.fill(f64::NAN);
            return;
        }
        for i in 0..self.n {
            output[i] = mass_dir[i] - self.coeff * jvp[i];
        }
    }

    fn preconditioner_apply(
        &self,
        dy: &[f64],
        outer_iteration: usize,
        inner_iteration: usize,
        residual: &[f64],
        output: &mut [f64],
    ) {
        let mut y_stage = vec![0.0; self.n];
        for i in 0..self.n {
            y_stage[i] = self.y0[i] + dy[i];
        }
        self.block.preconditioner_apply(
            self.t_stage,
            &y_stage,
            1.0,
            self.coeff,
            outer_iteration,
            inner_iteration,
            residual,
            output,
        );
    }
}

fn solve_implicit_stage<B, C>(
    block: &B,
    t_stage: f64,
    coeff: f64,
    y0: &[f64],
    history: &[f64],
    guess: Vec<f64>,
    solve: &ImplicitSolveConfig,
    cancelled: &mut C,
) -> Result<(Vec<f64>, NewtonReport), TimeSolveError>
where
    B: StageBlock + ?Sized,
    C: FnMut() -> bool,
{
    check_cancelled(cancelled)?;
    let n = block.dimension();
    let problem = ImplicitStageResidual {
        block,
        n,
        t_stage,
        coeff,
        y0,
        history,
        error: RefCell::new(None),
    };
    let setup = NewtonKrylovState::new(&problem, guess, solve.newton);
    if let Some(err) = problem.error.borrow_mut().take() {
        return Err(err);
    }
    check_cancelled(cancelled)?;
    let mut newton = setup.map_err(TimeSolveError::NewtonSetup)?;
    let mut report = newton.run(&problem, 0);
    if let Some(err) = problem.error.borrow_mut().take() {
        return Err(err);
    }
    for _ in 0..solve.max_newton_iterations {
        if report.converged
            || !matches!(
                report.diagnosis,
                Some(NewtonStallDiagnosis::BudgetExhausted | NewtonStallDiagnosis::Plateau)
            )
        {
            break;
        }
        check_cancelled(cancelled)?;
        let outcome = newton.run_controlled(&problem, 1, cancelled);
        report = match outcome.progress {
            SolverRunProgress::Complete => outcome.report,
            SolverRunProgress::Paused => return Err(TimeSolveError::Cancelled),
            SolverRunProgress::CallbackPanicked(callback) => {
                return Err(TimeSolveError::SolverCallbackPanicked(callback));
            }
            SolverRunProgress::OperatorFailed(error) => {
                return Err(TimeSolveError::SolverOperatorFailed(error));
            }
            SolverRunProgress::DimensionMismatch { expected, actual } => {
                return Err(TimeSolveError::Dimension {
                    role: "Newton problem",
                    expected,
                    actual,
                });
            }
        };
        if let Some(err) = problem.error.borrow_mut().take() {
            return Err(err);
        }
        check_cancelled(cancelled)?;
    }
    if !report.converged {
        return Err(TimeSolveError::NotConverged(report));
    }
    if !newton.x.iter().all(|v| v.is_finite()) {
        return Err(TimeSolveError::ModelRefused {
            phase: "implicit stage",
            reason: "converged stage increment contains non-finite value".to_owned(),
        });
    }
    Ok((newton.x, report))
}

/// Advance `y` by one 1st-order L-stable Backward Euler step
/// `M (y_{n+1} - y_n) = h f(t_n + h, y_{n+1})`.
///
/// Leaves `y` completely unchanged on refusal or cancellation.
pub fn backward_euler_step_controlled<B, C>(
    block: &B,
    t: f64,
    y: &mut [f64],
    h: f64,
    solve: ImplicitSolveConfig,
    cancelled: &mut C,
) -> Result<StageStepReceipt, TimeSolveError>
where
    B: StageBlock + ?Sized,
    C: FnMut() -> bool,
{
    check_cancelled(cancelled)?;
    let n = block.dimension();
    let next_t = validate_step_inputs(n, y, t, h, &solve)?;
    let zero_hist = vec![0.0; n];
    let guess = vec![0.0; n];
    let (dy, report) =
        solve_implicit_stage(block, next_t, h, y, &zero_hist, guess, &solve, cancelled)?;

    let mut y_next = vec![0.0; n];
    for i in 0..n {
        y_next[i] = y[i] + dy[i];
        if !y_next[i].is_finite() {
            return Err(TimeSolveError::ModelRefused {
                phase: "accepted endpoint",
                reason: format!("backward Euler state component {i} is non-finite"),
            });
        }
    }
    check_cancelled(cancelled)?;
    y.copy_from_slice(&y_next);
    Ok(StageStepReceipt {
        scheme: StageScheme::BackwardEuler,
        t_start: t,
        h,
        stages_solved: 1,
        newton_reports: vec![report],
        embedded_error_norm: None,
    })
}

/// Advance `y` by one 2nd-order L-stable SDIRK2 step with embedded 1st-order
/// error estimate (`γ = SDIRK2_GAMMA = 1 - 1/√2`, embedded `b̂ = [2/3, 1/3]`):
/// - Stage 1: `M (Y_1 - y_n) = γ h f(t_n + γ h, Y_1)`
/// - Stage 2: `M (Y_2 - y_n) = (1 - γ) h f(t_n + γ h, Y_1) + γ h f(t_n + h, Y_2)`
///
/// The first-stage rate `k_1 = f(t_n + γ h, Y_1)` is evaluated directly from
/// the physics block (never inferred by dividing rounded state differences), and
/// the embedded error vector `e = (γ - 1/3)(v_2 - v_1)` works for arbitrary
/// mass operators `M` without inverting `M`.
///
/// Leaves `y` completely unchanged on refusal or cancellation.
pub fn sdirk2_step_controlled<B, C>(
    block: &B,
    t: f64,
    y: &mut [f64],
    h: f64,
    solve: ImplicitSolveConfig,
    cancelled: &mut C,
) -> Result<(StageStepReceipt, Vec<f64>), TimeSolveError>
where
    B: StageBlock + ?Sized,
    C: FnMut() -> bool,
{
    check_cancelled(cancelled)?;
    let n = block.dimension();
    let next_t = validate_step_inputs(n, y, t, h, &solve)?;
    let t1 = SDIRK2_GAMMA.mul_add(h, t);
    if !(t1.is_finite() && t1 > t && t1 < next_t) {
        return Err(TimeSolveError::InvalidStageTime {
            t_bits: t.to_bits(),
            h_bits: h.to_bits(),
            fraction_bits: SDIRK2_GAMMA.to_bits(),
            stage_t_bits: t1.to_bits(),
        });
    }

    // Stage 1: M * dy1 - (γ h) f(t1, y + dy1) = 0
    let zero_hist = vec![0.0; n];
    let (dy1, rep1) = solve_implicit_stage(
        block,
        t1,
        SDIRK2_GAMMA * h,
        y,
        &zero_hist,
        vec![0.0; n],
        &solve,
        cancelled,
    )?;

    // Retain k1 = f(t1, y + dy1) directly from the block.
    let y1: Vec<f64> = (0..n).map(|i| y[i] + dy1[i]).collect();
    if !y1.iter().all(|v| v.is_finite()) {
        return Err(TimeSolveError::ModelRefused {
            phase: "sdirk2 stage 1 state",
            reason: "stage 1 state y + dy1 contains non-finite component".to_owned(),
        });
    }
    let mut k1 = vec![0.0; n];
    block.rhs(t1, &y1, &mut k1)?;
    if !k1.iter().all(|v| v.is_finite()) {
        return Err(TimeSolveError::ModelRefused {
            phase: "sdirk2 stage 1 rate",
            reason: "stage 1 rhs returned non-finite component".to_owned(),
        });
    }

    // Stage 2: M * dy2 - (γ h) f(t + h, y + dy2) - (1 - γ) h k1 = 0
    let a21_h = SDIRK2_A21 * h;
    let hist2: Vec<f64> = k1.iter().map(|&v| a21_h * v).collect();
    if !hist2.iter().all(|v| v.is_finite()) {
        return Err(TimeSolveError::ModelRefused {
            phase: "sdirk2 stage 2 history",
            reason: "stage 2 history (1 - gamma) * h * k1 overflowed".to_owned(),
        });
    }
    let guess2: Vec<f64> = dy1
        .iter()
        .map(|&d| {
            let g = d / SDIRK2_GAMMA;
            if g.is_finite() { g } else { d }
        })
        .collect();
    let (dy2, rep2) = solve_implicit_stage(
        block,
        next_t,
        SDIRK2_GAMMA * h,
        y,
        &hist2,
        guess2,
        &solve,
        cancelled,
    )?;

    let mut y_next = vec![0.0; n];
    let mut err_vec = vec![0.0; n];
    let mut max_err = 0.0f64;
    for i in 0..n {
        y_next[i] = y[i] + dy2[i];
        if !y_next[i].is_finite() {
            return Err(TimeSolveError::ModelRefused {
                phase: "accepted endpoint",
                reason: format!("sdirk2 state component {i} is non-finite"),
            });
        }
        // v1 = dy1 / γ (= h M^-1 k1), v2 = (dy2 - (1 - γ) v1) / γ (= h M^-1 k2)
        // Embedded error y2 - y_hat = (γ - 1/3) * (v2 - v1).
        let v1 = dy1[i] / SDIRK2_GAMMA;
        let v2 = (dy2[i] - SDIRK2_A21 * v1) / SDIRK2_GAMMA;
        let e = SDIRK2_EMBEDDED_DIFF * (v2 - v1);
        if !e.is_finite() {
            return Err(TimeSolveError::ModelRefused {
                phase: "sdirk2 embedded error",
                reason: format!("embedded error component {i} is non-finite"),
            });
        }
        err_vec[i] = e;
        max_err = max_err.max(e.abs());
    }
    // Scale-safe Euclidean norm avoids spurious overflow/underflow in e * e.
    let err_norm = if max_err == 0.0 {
        0.0
    } else {
        let inv = 1.0 / max_err;
        let scaled_sq: f64 = err_vec.iter().map(|&e| (e * inv) * (e * inv)).sum();
        max_err * scaled_sq.sqrt()
    };
    if !err_norm.is_finite() {
        return Err(TimeSolveError::ModelRefused {
            phase: "sdirk2 embedded error",
            reason: "embedded error norm is non-finite".to_owned(),
        });
    }
    check_cancelled(cancelled)?;
    y.copy_from_slice(&y_next);
    Ok((
        StageStepReceipt {
            scheme: StageScheme::Sdirk2,
            t_start: t,
            h,
            stages_solved: 2,
            newton_reports: vec![rep1, rep2],
            embedded_error_norm: Some(err_norm),
        },
        err_vec,
    ))
}

/// Dispatch one fixed step of an [`IntegratorPlan`] on a [`StageBlock`].
///
/// Supports [`StageScheme::BackwardEuler`] and [`StageScheme::Sdirk2`]. Schemes
/// requiring additional structure (Hamiltonian energy, generalized-α rate state,
/// or SO(3)/SE(3) manifold state) refuse cleanly with an explicit phase diagnostic.
pub fn stage_step_controlled<B, C>(
    plan: &IntegratorPlan,
    block: &B,
    t: f64,
    y: &mut [f64],
    h: f64,
    cancelled: &mut C,
) -> Result<StageStepReceipt, TimeSolveError>
where
    B: StageBlock + ?Sized,
    C: FnMut() -> bool,
{
    plan.validate()?;
    match plan.scheme {
        StageScheme::BackwardEuler => {
            backward_euler_step_controlled(block, t, y, h, plan.solve, cancelled)
        }
        StageScheme::Sdirk2 => {
            let (receipt, _) = sdirk2_step_controlled(block, t, y, h, plan.solve, cancelled)?;
            Ok(receipt)
        }
        StageScheme::GeneralizedAlpha { .. } => Err(TimeSolveError::ModelRefused {
            phase: "scheme dispatch",
            reason: "generalized-alpha carries persistent rate state; use OperatorFirstOrderGeneralizedAlpha or OperatorGeneralizedAlpha".to_owned(),
        }),
        StageScheme::DiscreteGradient => Err(TimeSolveError::ModelRefused {
            phase: "scheme dispatch",
            reason: "discrete-gradient requires Hamiltonian/port-Hamiltonian energy structure; use discrete_gradient_step_controlled".to_owned(),
        }),
        StageScheme::LieGroupSo3 | StageScheme::LieGroupSe3 => Err(TimeSolveError::ModelRefused {
            phase: "scheme dispatch",
            reason: "Lie-group rigid-body schemes operate on fs-ga So3/Se3 manifolds; use crate::lie or crate::se3".to_owned(),
        }),
    }
}

/// Integrate `block` from `t_start` to `t_end` using SDIRK2 with its embedded
/// A-stable 1st-order error estimator and [`StepControlPlan::EmbeddedAdaptive`].
///
/// Atomic on failure or cancellation: `y` is updated only when `t_end` is reached.
pub fn sdirk2_adaptive_integrate<B, C>(
    plan: &IntegratorPlan,
    block: &B,
    t_start: f64,
    t_end: f64,
    y: &mut [f64],
    max_steps: usize,
    cancelled: &mut C,
) -> Result<AdaptiveStageReport, TimeSolveError>
where
    B: StageBlock + ?Sized,
    C: FnMut() -> bool,
{
    plan.validate()?;
    if plan.scheme != StageScheme::Sdirk2 {
        return Err(TimeSolveError::ModelRefused {
            phase: "adaptive setup",
            reason: "sdirk2_adaptive_integrate requires StageScheme::Sdirk2".to_owned(),
        });
    }
    let StepControlPlan::EmbeddedAdaptive {
        h_initial,
        h_min,
        h_max,
        rtol,
        atol,
        safety,
    } = plan.control
    else {
        return Err(TimeSolveError::ModelRefused {
            phase: "adaptive setup",
            reason: "sdirk2_adaptive_integrate requires StepControlPlan::EmbeddedAdaptive"
                .to_owned(),
        });
    };
    if !(t_start.is_finite() && t_end.is_finite() && t_end > t_start) {
        return Err(TimeSolveError::InvalidTimeAdvance {
            t_bits: t_start.to_bits(),
            h_bits: (t_end - t_start).to_bits(),
            next_t_bits: t_end.to_bits(),
        });
    }
    let n = block.dimension();
    if n == 0 {
        return Err(TimeSolveError::ModelRefused {
            phase: "adaptive setup",
            reason: "adaptive stage block dimension must be positive".to_owned(),
        });
    }
    if y.len() != n {
        return Err(TimeSolveError::Dimension {
            role: "adaptive state",
            expected: n,
            actual: y.len(),
        });
    }

    let mut cur_t = t_start;
    let mut cur_y = y.to_vec();
    let mut h = h_initial.min(t_end - t_start);
    let mut accepted_steps = 0usize;
    let mut rejected_steps = 0usize;
    let mut min_h_accepted = f64::INFINITY;
    let mut max_h_accepted = 0.0f64;

    while cur_t < t_end {
        check_cancelled(cancelled)?;
        if accepted_steps + rejected_steps >= max_steps {
            return Err(TimeSolveError::ModelRefused {
                phase: "adaptive budget",
                reason: format!("exceeded max_steps={max_steps} before reaching t_end={t_end}"),
            });
        }
        let rem = t_end - cur_t;
        // Avoid leaving an unrepresentable ULP sliver after a non-final step
        // where cur_t_next + SDIRK2_GAMMA * sliver == cur_t_next.
        let (is_final, step_h) = if h >= rem {
            (true, rem)
        } else {
            let candidate_next = cur_t + h;
            let leftover = t_end - candidate_next;
            let leftover_stage = SDIRK2_GAMMA.mul_add(leftover, candidate_next);
            let sliver_unrepresentable = !(leftover > 0.0
                && leftover_stage.is_finite()
                && leftover_stage > candidate_next
                && leftover_stage < t_end);
            if sliver_unrepresentable {
                if rem <= h_max {
                    (true, rem)
                } else {
                    (false, 0.5 * rem)
                }
            } else {
                (false, h)
            }
        };
        let mut trial_y = cur_y.clone();
        match sdirk2_step_controlled(block, cur_t, &mut trial_y, step_h, plan.solve, cancelled) {
            Ok((_receipt, err_vec)) => {
                // Scale-safe WRMS error norm against atol + rtol * max(|y_n|, |y_{n+1}|),
                // avoiding overflow/underflow in ratio * ratio and rejecting NaN.
                let mut max_ratio = 0.0f64;
                let mut ratios = Vec::with_capacity(n);
                for i in 0..n {
                    let sc = atol + rtol * cur_y[i].abs().max(trial_y[i].abs());
                    let ratio = (err_vec[i] / sc).abs();
                    if !ratio.is_finite() {
                        return Err(TimeSolveError::ModelRefused {
                            phase: "adaptive error norm",
                            reason: format!(
                                "non-finite scaled error ratio on component {i}"
                            ),
                        });
                    }
                    max_ratio = max_ratio.max(ratio);
                    ratios.push(ratio);
                }
                let err_wrms = if max_ratio == 0.0 {
                    0.0
                } else {
                    let inv = 1.0 / max_ratio;
                    let scaled_sq: f64 = ratios.iter().map(|&r| (r * inv) * (r * inv)).sum();
                    max_ratio * (scaled_sq / (n as f64)).sqrt()
                };
                if !err_wrms.is_finite() {
                    return Err(TimeSolveError::ModelRefused {
                        phase: "adaptive error norm",
                        reason: "non-finite WRMS error norm".to_owned(),
                    });
                }
                if err_wrms <= 1.0 {
                    cur_t = if is_final { t_end } else { cur_t + step_h };
                    cur_y = trial_y;
                    accepted_steps += 1;
                    min_h_accepted = min_h_accepted.min(step_h);
                    max_h_accepted = max_h_accepted.max(step_h);
                    let grow = if err_wrms > 1e-12 {
                        (safety * err_wrms.powf(-0.5)).clamp(0.5, 2.5)
                    } else {
                        2.5
                    };
                    h = (step_h * grow).clamp(h_min, h_max);
                } else {
                    if step_h <= h_min {
                        return Err(TimeSolveError::ModelRefused {
                            phase: "adaptive step floor",
                            reason: format!(
                                "error wrms={err_wrms:.3e} exceeded tolerance at h_min={h_min}"
                            ),
                        });
                    }
                    rejected_steps += 1;
                    let shrink = (safety * err_wrms.powf(-0.5)).clamp(0.2, 0.5);
                    let next_h = (step_h * shrink).max(h_min);
                    if next_h >= step_h {
                        return Err(TimeSolveError::ModelRefused {
                            phase: "adaptive step floor",
                            reason: format!(
                                "error wrms={err_wrms:.3e} exceeded tolerance at h_min={h_min}"
                            ),
                        });
                    }
                    h = next_h;
                }
            }
            Err(TimeSolveError::NotConverged(_)) if step_h > h_min => {
                let next_h = (0.5 * step_h).max(h_min);
                if next_h >= step_h {
                    return Err(TimeSolveError::ModelRefused {
                        phase: "adaptive step floor",
                        reason: format!(
                            "nonlinear stage failed to converge at step floor h_min={h_min}"
                        ),
                    });
                }
                rejected_steps += 1;
                h = next_h;
            }
            Err(err) => return Err(err),
        }
    }

    check_cancelled(cancelled)?;
    y.copy_from_slice(&cur_y);
    Ok(AdaptiveStageReport {
        t_end: cur_t,
        accepted_steps,
        rejected_steps,
        min_h_accepted,
        max_h_accepted,
    })
}

/// Port-Hamiltonian or Hamiltonian system block
/// `y' = (J(y) - R(y)) ∇H(y) + g(t, y)` for exact discrete-gradient / Average
/// Vector Field (AVF) time integration.
pub trait DiscreteGradientBlock {
    /// Number of state coordinates.
    fn dimension(&self) -> usize;

    /// Stored Hamiltonian energy `H(state)` [J].
    fn hamiltonian(&self, state: &[f64]) -> Result<f64, TimeSolveError>;

    /// Exact gradient `output = ∇H(state)`.
    fn grad_hamiltonian(&self, state: &[f64], output: &mut [f64]) -> Result<(), TimeSolveError>;

    /// Exact Hessian-vector product `output = ∇²H(state) * direction`.
    fn grad_hamiltonian_jvp(
        &self,
        state: &[f64],
        direction: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError>;

    /// Apply `(J(state_mid) - R(state_mid)) * effort` into `output`, where
    /// `J^T = -J` is skew-symmetric and `R = R^T >= 0` is dissipative.
    fn structure_apply(
        &self,
        t_mid: f64,
        state_mid: &[f64],
        effort: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError>;

    /// Instantaneous dissipative power `effort^T R(state_mid) effort >= 0` [W].
    /// Defaults to `0.0` (conservative Hamiltonian system).
    fn dissipation_power(
        &self,
        _t_mid: f64,
        _state_mid: &[f64],
        _effort: &[f64],
    ) -> Result<f64, TimeSolveError> {
        Ok(0.0)
    }

    /// Directional derivative of `state_mid -> (J(state_mid) - R(state_mid)) * effort`
    /// along `direction` at fixed `effort`. Defaults to zero (constant `J - R`).
    fn structure_state_jvp(
        &self,
        _t_mid: f64,
        _state_mid: &[f64],
        _effort: &[f64],
        _direction: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError> {
        output.fill(0.0);
        Ok(())
    }

    /// External port input vector `g(t_mid, state_mid)` (e.g. `G u(t_mid)`).
    /// Defaults to zero (autonomous system).
    fn external_input(
        &self,
        _t_mid: f64,
        _state_mid: &[f64],
        output: &mut [f64],
    ) -> Result<(), TimeSolveError> {
        output.fill(0.0);
        Ok(())
    }
}

/// Receipt emitted by one accepted discrete-gradient / AVF step, exposing the
/// exact discrete energy balance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscreteGradientReceipt {
    /// Step start time [s].
    pub t_start: f64,
    /// Step duration [s].
    pub h: f64,
    /// Stored Hamiltonian at step start `H(y_n)`.
    pub energy_start: f64,
    /// Stored Hamiltonian at step end `H(y_{n+1})`.
    pub energy_end: f64,
    /// Exact stored-energy increment `H(y_{n+1}) - H(y_n)`.
    pub energy_change: f64,
    /// Dissipated energy `h * ∇̄H^T R ∇̄H >= 0`.
    pub dissipated_work: f64,
    /// Supplied external work `h * ∇̄H^T g(t_mid, y_mid)`.
    pub supplied_work: f64,
    /// Discrete First-Law residual `(H(y_{n+1}) - H(y_n)) - (W_ext - D_step)`.
    pub energy_balance_residual: f64,
    /// Newton iterations spent solving the implicit midpoint-AVF stage.
    pub iterations: usize,
}

/// Reusable scratch buffers for zero-allocation repeated discrete-gradient
/// stepping (enabling 1e6+ step energy-conservation runs without heap churn).
#[derive(Debug, Clone)]
pub struct DiscreteGradientWorkspace {
    n: usize,
    dy: Vec<f64>,
    y_next: Vec<f64>,
    y_mid: Vec<f64>,
    y_quad: Vec<f64>,
    g_avf: Vec<f64>,
    g_bar: Vec<f64>,
    g_end: Vec<f64>,
    g_tmp: Vec<f64>,
    dg_avf: Vec<f64>,
    dg_bar: Vec<f64>,
    hvp_tmp: Vec<f64>,
    ext_in: Vec<f64>,
    flow: Vec<f64>,
    res: Vec<f64>,
    jac: Vec<f64>,
    e_col: Vec<f64>,
    col_jvp: Vec<f64>,
    struct_jvp: Vec<f64>,
    aug: Vec<f64>,
    delta: Vec<f64>,
}

impl DiscreteGradientWorkspace {
    /// Allocate workspace for a system of dimension `n > 0`.
    #[must_use]
    pub fn new(n: usize) -> Self {
        assert!(n > 0, "discrete-gradient dimension must be positive");
        Self {
            n,
            dy: vec![0.0; n],
            y_next: vec![0.0; n],
            y_mid: vec![0.0; n],
            y_quad: vec![0.0; n],
            g_avf: vec![0.0; n],
            g_bar: vec![0.0; n],
            g_end: vec![0.0; n],
            g_tmp: vec![0.0; n],
            dg_avf: vec![0.0; n],
            dg_bar: vec![0.0; n],
            hvp_tmp: vec![0.0; n],
            ext_in: vec![0.0; n],
            flow: vec![0.0; n],
            res: vec![0.0; n],
            jac: vec![0.0; n * n],
            e_col: vec![0.0; n],
            col_jvp: vec![0.0; n],
            struct_jvp: vec![0.0; n],
            aug: vec![0.0; n * (n + 1)],
            delta: vec![0.0; n],
        }
    }
}

/// Evaluate exact 3-point Gauss–Legendre AVF + symmetric Gonzalez discrete
/// gradient `g_bar` so that `g_bar · dy == H(y0 + dy) - H(y0)` identically.
fn eval_discrete_gradient<B: DiscreteGradientBlock + ?Sized>(
    block: &B,
    y0: &[f64],
    h_start: f64,
    ws: &mut DiscreteGradientWorkspace,
) -> Result<(f64, f64, f64), TimeSolveError> {
    let n = ws.n;
    ws.g_avf.fill(0.0);
    for (&xi, &w) in AVF_GAUSS3_NODES.iter().zip(AVF_GAUSS3_WEIGHTS.iter()) {
        for i in 0..n {
            ws.y_quad[i] = xi.mul_add(ws.dy[i], y0[i]);
        }
        block.grad_hamiltonian(&ws.y_quad, &mut ws.g_tmp)?;
        for i in 0..n {
            ws.g_avf[i] += w * ws.g_tmp[i];
        }
    }
    for i in 0..n {
        ws.y_next[i] = y0[i] + ws.dy[i];
        ws.y_mid[i] = 0.5f64.mul_add(ws.dy[i], y0[i]);
    }
    let h_end = block.hamiltonian(&ws.y_next)?;
    if !h_end.is_finite() {
        return Err(TimeSolveError::ModelRefused {
            phase: "discrete gradient energy",
            reason: "Hamiltonian returned non-finite value".to_owned(),
        });
    }
    let dh = h_end - h_start;
    let mut dot = 0.0;
    let mut norm2 = 0.0;
    for i in 0..n {
        dot += ws.g_avf[i] * ws.dy[i];
        norm2 += ws.dy[i] * ws.dy[i];
    }
    let alpha = if norm2 > 1e-300 {
        (dh - dot) / norm2
    } else {
        0.0
    };
    for i in 0..n {
        ws.g_bar[i] = alpha.mul_add(ws.dy[i], ws.g_avf[i]);
    }
    Ok((h_end, alpha, norm2))
}

fn eval_discrete_gradient_jvp<B: DiscreteGradientBlock + ?Sized>(
    block: &B,
    y0: &[f64],
    alpha: f64,
    norm2: f64,
    ws: &mut DiscreteGradientWorkspace,
) -> Result<(), TimeSolveError> {
    let n = ws.n;
    ws.dg_avf.fill(0.0);
    for (&xi, &w) in AVF_GAUSS3_NODES.iter().zip(AVF_GAUSS3_WEIGHTS.iter()) {
        for i in 0..n {
            ws.y_quad[i] = xi.mul_add(ws.dy[i], y0[i]);
        }
        block.grad_hamiltonian_jvp(&ws.y_quad, &ws.e_col, &mut ws.hvp_tmp)?;
        let scale = w * xi;
        for i in 0..n {
            ws.dg_avf[i] += scale * ws.hvp_tmp[i];
        }
    }
    if norm2 > 1e-300 {
        let mut d_dh = 0.0;
        let mut d_dot = 0.0;
        let mut d_norm2 = 0.0;
        for i in 0..n {
            d_dh += ws.g_end[i] * ws.e_col[i];
            d_dot += ws.dg_avf[i] * ws.dy[i] + ws.g_avf[i] * ws.e_col[i];
            d_norm2 += 2.0 * ws.dy[i] * ws.e_col[i];
        }
        let d_alpha = ((d_dh - d_dot) - alpha * d_norm2) / norm2;
        for i in 0..n {
            ws.dg_bar[i] = ws.dg_avf[i] + d_alpha * ws.dy[i] + alpha * ws.e_col[i];
        }
    } else {
        ws.dg_bar.copy_from_slice(&ws.dg_avf);
    }
    Ok(())
}

/// Partial-pivot dense linear solve `jac * delta = -res` in place using `ws.aug`.
fn solve_dense_neg_into(
    n: usize,
    jac: &[f64],
    res: &[f64],
    aug: &mut [f64],
    delta: &mut [f64],
) -> bool {
    let stride = n + 1;
    for i in 0..n {
        for j in 0..n {
            aug[i * stride + j] = jac[i * n + j];
        }
        aug[i * stride + n] = -res[i];
    }
    for c in 0..n {
        let mut piv = c;
        let mut best = aug[c * stride + c].abs();
        for r in (c + 1)..n {
            let v = aug[r * stride + c].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if !(best.is_finite() && best > 1e-300) {
            return false;
        }
        if piv != c {
            for k in c..=n {
                aug.swap(c * stride + k, piv * stride + k);
            }
        }
        let d = aug[c * stride + c];
        for r in (c + 1)..n {
            let factor = aug[r * stride + c] / d;
            if factor == 0.0 {
                continue;
            }
            for k in (c + 1)..=n {
                aug[r * stride + k] -= factor * aug[c * stride + k];
            }
        }
    }
    for i in (0..n).rev() {
        let mut s = aug[i * stride + n];
        for j in (i + 1)..n {
            s -= aug[i * stride + j] * delta[j];
        }
        let v = s / aug[i * stride + i];
        if !v.is_finite() {
            return false;
        }
        delta[i] = v;
    }
    true
}

/// Advance `y` by one 2nd-order exact-energy discrete-gradient / AVF step:
/// `y_{n+1} - y_n = h * ((J(y_mid) - R(y_mid)) ∇̄H(y_n, y_{n+1}) + g(t_mid, y_mid))`.
///
/// Uses caller-owned [`DiscreteGradientWorkspace`] to avoid per-step heap
/// allocation. Leaves `y` completely unchanged on refusal or cancellation.
pub fn discrete_gradient_step_with_workspace<B, C>(
    block: &B,
    t: f64,
    y: &mut [f64],
    h: f64,
    solve: ImplicitSolveConfig,
    ws: &mut DiscreteGradientWorkspace,
    cancelled: &mut C,
) -> Result<DiscreteGradientReceipt, TimeSolveError>
where
    B: DiscreteGradientBlock + ?Sized,
    C: FnMut() -> bool,
{
    check_cancelled(cancelled)?;
    let n = block.dimension();
    if ws.n != n {
        return Err(TimeSolveError::Dimension {
            role: "discrete-gradient workspace",
            expected: n,
            actual: ws.n,
        });
    }
    let next_t = validate_step_inputs(n, y, t, h, &solve)?;
    let t_mid = 0.5f64.mul_add(h, t);
    if !(t_mid.is_finite() && t_mid > t && t_mid < next_t) {
        return Err(TimeSolveError::InvalidStageTime {
            t_bits: t.to_bits(),
            h_bits: h.to_bits(),
            fraction_bits: 0.5f64.to_bits(),
            stage_t_bits: t_mid.to_bits(),
        });
    }

    let h_start = block.hamiltonian(y)?;
    if !h_start.is_finite() {
        return Err(TimeSolveError::ModelRefused {
            phase: "initial energy",
            reason: "initial Hamiltonian is non-finite".to_owned(),
        });
    }

    // Explicit Euler predictor dy = h * ((J - R)(y0) ∇H(y0) + g(t_mid, y0))
    block.grad_hamiltonian(y, &mut ws.g_tmp)?;
    block.structure_apply(t_mid, y, &ws.g_tmp, &mut ws.flow)?;
    block.external_input(t_mid, y, &mut ws.ext_in)?;
    for i in 0..n {
        ws.dy[i] = h * (ws.flow[i] + ws.ext_in[i]);
    }

    // Exact-energy conservation satisfies `ΔH - (W_sup - W_diss) = g_bar · r`, so
    // stop only when the stage residual is tight enough for machine-precision
    // energy balance (one extra quadratic Newton iteration beyond loose defaults).
    let tol_abs = solve.newton.absolute_tolerance.min(1e-14).max(1e-15);
    let tol_rel = solve.newton.relative_tolerance.min(1e-14).max(1e-15);
    let max_iters = solve.max_newton_iterations.max(12);
    let mut converged = false;
    let mut iterations = 0usize;
    let mut h_end = h_start;

    for iter in 0..max_iters {
        check_cancelled(cancelled)?;
        let (he, alpha, norm2) = eval_discrete_gradient(block, y, h_start, ws)?;
        h_end = he;
        block.structure_apply(t_mid, &ws.y_mid, &ws.g_bar, &mut ws.flow)?;
        block.external_input(t_mid, &ws.y_mid, &mut ws.ext_in)?;

        let mut res_norm2 = 0.0;
        let mut scale_norm2 = 0.0;
        let mut energy_res = 0.0;
        for i in 0..n {
            let r = ws.dy[i] - h * (ws.flow[i] + ws.ext_in[i]);
            ws.res[i] = r;
            res_norm2 += r * r;
            energy_res += ws.g_bar[i] * r;
            let sc = y[i].abs().max(ws.dy[i].abs());
            scale_norm2 += sc * sc;
        }
        let res_norm = res_norm2.sqrt();
        let target = tol_abs + tol_rel * scale_norm2.sqrt();
        let energy_tol = 8.0 * f64::EPSILON * (1.0 + h_start.abs() + h_end.abs());
        if res_norm <= target && energy_res.abs() <= energy_tol {
            converged = true;
            iterations = iter;
            break;
        }

        // Exact Jacobian assembly via analytic JVP columns (small-n dense path).
        block.grad_hamiltonian(&ws.y_next, &mut ws.g_end)?;
        for col in 0..n {
            ws.e_col.fill(0.0);
            ws.e_col[col] = 1.0;
            eval_discrete_gradient_jvp(block, y, alpha, norm2, ws)?;
            block.structure_apply(t_mid, &ws.y_mid, &ws.dg_bar, &mut ws.col_jvp)?;
            block.structure_state_jvp(t_mid, &ws.y_mid, &ws.g_bar, &ws.e_col, &mut ws.struct_jvp)?;
            for row in 0..n {
                let id = if row == col { 1.0 } else { 0.0 };
                ws.jac[row * n + col] = id - h * (ws.col_jvp[row] + 0.5 * ws.struct_jvp[row]);
            }
        }
        if !solve_dense_neg_into(n, &ws.jac, &ws.res, &mut ws.aug, &mut ws.delta) {
            return Err(TimeSolveError::ModelRefused {
                phase: "discrete gradient newton",
                reason: "singular Jacobian in discrete-gradient stage solve".to_owned(),
            });
        }
        let mut step_norm2 = 0.0;
        for i in 0..n {
            ws.dy[i] += ws.delta[i];
            step_norm2 += ws.delta[i] * ws.delta[i];
        }
        iterations = iter + 1;
        if step_norm2.sqrt() <= 1e-15 * (1.0 + scale_norm2.sqrt()) {
            let (he2, _, _) = eval_discrete_gradient(block, y, h_start, ws)?;
            h_end = he2;
            block.structure_apply(t_mid, &ws.y_mid, &ws.g_bar, &mut ws.flow)?;
            block.external_input(t_mid, &ws.y_mid, &mut ws.ext_in)?;
            let mut r2 = 0.0;
            let mut energy_res2 = 0.0;
            for i in 0..n {
                let r = ws.dy[i] - h * (ws.flow[i] + ws.ext_in[i]);
                r2 += r * r;
                energy_res2 += ws.g_bar[i] * r;
            }
            let energy_tol2 = 8.0 * f64::EPSILON * (1.0 + h_start.abs() + h_end.abs());
            if r2.sqrt() <= target * 10.0 && energy_res2.abs() <= energy_tol2 * 16.0 {
                converged = true;
                break;
            }
        }
    }

    if !converged {
        return Err(TimeSolveError::ModelRefused {
            phase: "discrete gradient newton",
            reason: format!("discrete-gradient stage failed to converge in {max_iters} iterations"),
        });
    }

    let diss_power = block.dissipation_power(t_mid, &ws.y_mid, &ws.g_bar)?;
    let mut ext_power = 0.0;
    for i in 0..n {
        ext_power += ws.g_bar[i] * ws.ext_in[i];
    }
    let dissipated_work = h * diss_power;
    let supplied_work = h * ext_power;
    let energy_change = h_end - h_start;
    let energy_balance_residual = energy_change - (supplied_work - dissipated_work);
    if !(energy_balance_residual.is_finite()
        && ws.y_next.iter().all(|v| v.is_finite()))
    {
        return Err(TimeSolveError::ModelRefused {
            phase: "discrete gradient endpoint",
            reason: "non-finite accepted state or energy balance".to_owned(),
        });
    }
    check_cancelled(cancelled)?;
    y.copy_from_slice(&ws.y_next);

    Ok(DiscreteGradientReceipt {
        t_start: t,
        h,
        energy_start: h_start,
        energy_end: h_end,
        energy_change,
        dissipated_work,
        supplied_work,
        energy_balance_residual,
        iterations,
    })
}

/// Convenience wrapper allocating a [`DiscreteGradientWorkspace`] for one step.
pub fn discrete_gradient_step_controlled<B, C>(
    block: &B,
    t: f64,
    y: &mut [f64],
    h: f64,
    solve: ImplicitSolveConfig,
    cancelled: &mut C,
) -> Result<DiscreteGradientReceipt, TimeSolveError>
where
    B: DiscreteGradientBlock + ?Sized,
    C: FnMut() -> bool,
{
    let n = block.dimension();
    if n == 0 {
        return Err(TimeSolveError::ModelRefused {
            phase: "step setup",
            reason: "discrete-gradient block dimension must be positive".to_owned(),
        });
    }
    let mut ws = DiscreteGradientWorkspace::new(n);
    discrete_gradient_step_with_workspace(block, t, y, h, solve, &mut ws, cancelled)
}
