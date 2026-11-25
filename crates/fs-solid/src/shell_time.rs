//! Passive transient shell time integration and exact checkpointing (bead `frankensim-b8bxd.9.2`).
//!
//! Solves $M \ddot{u} + C \dot{u} + K u = f(t)$ using Newmark-beta.
//! The default average acceleration parameters ($\beta = 0.25, \gamma = 0.5$)
//! are second-order and unconditionally stable for passive linear systems.
//!
//! Invariants for those default parameters and initially equilibrated acceleration:
//! - Passive damping dissipation: for $f = 0$ and $C \succeq 0$, $E(t_{n+1}) \le E(t_n)$ (monotonically non-increasing energy).
//! - Conservation of energy for undamped free vibration ($C = 0, f = 0$).
//! - Exact checkpoint / resume equivalence: resuming from a checkpoint produces bit-identical trajectories.
//! - Bounded step budgets and cancellation checking.

use fs_blake3::{ContentHash, hash_domain};
use fs_la::{LuWorkspace, LuWorkspaceError};
use fs_time::{NEWMARK_AVERAGE_ACCEL_BETA, NEWMARK_AVERAGE_ACCEL_GAMMA, NewmarkParameters};
use std::fmt;

/// Schema identifier for shell transient time integration receipts.
pub const SHELL_TIME_INTEGRATOR_SCHEMA_V1: &str = "org.frankensim.solid.shell-time.v1";

/// Error states during transient shell time integration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShellTimeError {
    /// Dimension mismatch between mass/stiffness matrix and state vector.
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Found dimension.
        found: usize,
    },
    /// Non-positive or non-finite timestep dt.
    InvalidTimeStep {
        /// Invalid timestep value string.
        dt: String,
    },
    /// Step budget exceeded before completing simulation interval.
    BudgetExceeded {
        /// Maximum allowed steps.
        max_steps: usize,
    },
    /// Cancellation requested during time advancement.
    Cancelled {
        /// Step at which cancellation occurred.
        step: usize,
    },
    /// Non-finite value detected in state or excitation.
    NonFiniteValue {
        /// Field containing non-finite value.
        field: &'static str,
    },
    /// A Newmark parameter is nonfinite or outside its mathematical domain.
    InvalidParameter {
        /// Parameter that must be corrected.
        parameter: &'static str,
    },
    /// The original dense linear algebra owner refused the effective mass solve.
    LinearSolve {
        /// Original factorization or substitution error.
        source: LuWorkspaceError,
    },
    /// Checkpoint hash or schema mismatch on resume.
    CorruptCheckpoint {
        /// Detail of checkpoint corruption.
        detail: String,
    },
}

impl fmt::Display for ShellTimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, found } => {
                write!(f, "dimension mismatch: expected {expected}, found {found}")
            }
            Self::InvalidTimeStep { dt } => write!(f, "invalid timestep dt: {dt}"),
            Self::BudgetExceeded { max_steps } => {
                write!(f, "step budget exceeded ({max_steps} steps)")
            }
            Self::Cancelled { step } => write!(f, "computation cancelled at step {step}"),
            Self::NonFiniteValue { field } => write!(f, "non-finite value in field {field}"),
            Self::InvalidParameter { parameter } => {
                write!(f, "invalid Newmark parameter {parameter}")
            }
            Self::LinearSolve { source } => {
                write!(f, "shell effective mass solve failed: {source}")
            }
            Self::CorruptCheckpoint { detail } => write!(f, "corrupt checkpoint: {detail}"),
        }
    }
}

impl std::error::Error for ShellTimeError {}

/// Configuration for transient shell integration.
#[derive(Clone, Debug, PartialEq)]
pub struct ShellTimeConfig {
    /// Timestep size [s].
    pub dt_s: f64,
    /// Total duration [s].
    pub duration_s: f64,
    /// Maximum allowed steps.
    pub max_steps: usize,
    /// Newmark beta parameter (default 0.25).
    pub beta: f64,
    /// Newmark gamma parameter (default 0.50).
    pub gamma: f64,
}

impl Default for ShellTimeConfig {
    fn default() -> Self {
        Self {
            dt_s: 1.0e-4,
            duration_s: 1.0e-2,
            max_steps: 10_000,
            beta: NEWMARK_AVERAGE_ACCEL_BETA,
            gamma: NEWMARK_AVERAGE_ACCEL_GAMMA,
        }
    }
}

/// Instantaneous dynamic state of the plate/shell.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicState {
    /// Current simulation time [s].
    pub time_s: f64,
    /// Step index.
    pub step: usize,
    /// Nodal displacement vector $u$ [m / rad].
    pub displacement: Vec<f64>,
    /// Nodal velocity vector $\dot{u}$ [m/s / rad/s].
    pub velocity: Vec<f64>,
    /// Nodal acceleration vector $\ddot{u}$ [m/s² / rad/s²].
    pub acceleration: Vec<f64>,
    /// Kinetic energy $T = \frac{1}{2} \dot{u}^T M \dot{u}$ [J].
    pub kinetic_energy_j: f64,
    /// Strain energy $U = \frac{1}{2} u^T K u$ [J].
    pub strain_energy_j: f64,
    /// Total mechanical energy $E = T + U$ [J].
    pub total_energy_j: f64,
}

/// Work and mechanical energy change during one accepted Newmark interval.
///
/// These are per-step quantities, not accumulated history or checkpoint state.
/// Work is evaluated independently of energy change. For average acceleration
/// and initially equilibrated acceleration, symmetric mass/stiffness give
/// `mechanical_energy_change_j + damping_work_j = applied_work_j` up to roundoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewmarkStepWork {
    /// Midpoint power quadrature `dt * mean(f)^T * mean(v)` [J]. For average
    /// acceleration this also equals `mean(f)^T * (u_next - u_current)` in exact
    /// arithmetic. It is not an exact continuous-time forcing integral.
    pub applied_work_j: f64,
    /// Signed work removed by the complete viscous operator,
    /// `dt * mean(v)^T * C * mean(v)` [J]. For positive-semidefinite symmetric
    /// `C` this is nonnegative discrete viscous heat. Preparation does not
    /// certify passivity: an active operator can return negative work, which is
    /// never clipped or silently interpreted as heat.
    ///
    /// This midpoint power quadrature is not the exact continuous-time integral
    /// of `v^T C v`, for general Newmark parameters or even average acceleration.
    /// Timestep refinement is needed to resolve the physical heat history.
    pub damping_work_j: f64,
    /// Change in the full quadratic kinetic and strain energies [J], evaluated
    /// from endpoint vector differences instead of subtracting large energies.
    /// Input state's cached energy fields are not used.
    pub mechanical_energy_change_j: f64,
    /// Signed `mechanical_energy_change_j + damping_work_j - applied_work_j` [J].
    /// Negative values denote energy loss outside the supplied viscous law;
    /// positive values denote energy gain. This includes algorithmic change,
    /// solve/roundoff error and any inconsistent initial acceleration. It must
    /// not be deposited as material heat.
    pub algorithmic_energy_defect_j: f64,
}

/// An accepted Newmark endpoint and its independently evaluated interval work.
#[derive(Clone, Debug, PartialEq)]
pub struct NewmarkStep {
    /// Accepted displacement, velocity, acceleration and endpoint energies.
    pub state: DynamicState,
    /// Work over the interval ending at `state.time_s`.
    pub work: NewmarkStepWork,
}

/// Exact serializable checkpoint for pause, resume, and fork.
#[derive(Clone, Debug, PartialEq)]
pub struct ShellTimeCheckpoint {
    /// Schema string.
    pub schema_version: &'static str,
    /// Step index.
    pub step: usize,
    /// Current time [s].
    pub time_s: f64,
    /// Displacements.
    pub u: Vec<f64>,
    /// Velocities.
    pub v: Vec<f64>,
    /// Accelerations.
    pub a: Vec<f64>,
    /// Cryptographic digest of this checkpoint.
    pub digest: ContentHash,
}

impl ShellTimeCheckpoint {
    /// Construct and hash a checkpoint from state.
    #[must_use]
    pub fn new(state: &DynamicState) -> Self {
        let mut bytes = Vec::with_capacity(32 + state.displacement.len() * 24);
        bytes.extend_from_slice(SHELL_TIME_INTEGRATOR_SCHEMA_V1.as_bytes());
        bytes.extend_from_slice(&state.step.to_le_bytes());
        bytes.extend_from_slice(&state.time_s.to_bits().to_le_bytes());
        for &val in &state.displacement {
            bytes.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        for &val in &state.velocity {
            bytes.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        for &val in &state.acceleration {
            bytes.extend_from_slice(&val.to_bits().to_le_bytes());
        }

        let digest = hash_domain("org.frankensim.solid.shell-checkpoint.v1", &bytes);

        Self {
            schema_version: SHELL_TIME_INTEGRATOR_SCHEMA_V1,
            step: state.step,
            time_s: state.time_s,
            u: state.displacement.clone(),
            v: state.velocity.clone(),
            a: state.acceleration.clone(),
            digest,
        }
    }

    /// Validate checkpoint integrity against its digest.
    ///
    /// # Errors
    /// [`ShellTimeError::CorruptCheckpoint`] if hash does not match preimage.
    pub fn verify(&self) -> Result<(), ShellTimeError> {
        let mut bytes = Vec::with_capacity(32 + self.u.len() * 24);
        bytes.extend_from_slice(self.schema_version.as_bytes());
        bytes.extend_from_slice(&self.step.to_le_bytes());
        bytes.extend_from_slice(&self.time_s.to_bits().to_le_bytes());
        for &val in &self.u {
            bytes.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        for &val in &self.v {
            bytes.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        for &val in &self.a {
            bytes.extend_from_slice(&val.to_bits().to_le_bytes());
        }

        let expected_digest = hash_domain("org.frankensim.solid.shell-checkpoint.v1", &bytes);
        if expected_digest != self.digest {
            return Err(ShellTimeError::CorruptCheckpoint {
                detail: format!(
                    "digest mismatch: expected {}, found {}",
                    expected_digest.to_hex(),
                    self.digest.to_hex()
                ),
            });
        }
        Ok(())
    }
}

/// Helper for dense matrix-vector product $y = A x$.
fn mat_vec(n: usize, a: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for (i, y_elem) in y.iter_mut().enumerate() {
        let mut sum = 0.0;
        let row_offset = i * n;
        for j in 0..n {
            sum += a[row_offset + j] * x[j];
        }
        *y_elem = sum;
    }
    y
}

fn quadratic_energy(n: usize, a: &[f64], x: &[f64]) -> f64 {
    let ax = mat_vec(n, a, x);
    (0..n).map(|i| 0.5 * x[i] * ax[i]).sum()
}

fn quadratic_energy_and_change(
    n: usize,
    a: &[f64],
    current: &[f64],
    next: &[f64],
    mut inertial_force: Option<(&[f64], &mut [f64])>,
) -> (f64, f64) {
    let mut energy = 0.0;
    let mut change = 0.0;
    for i in 0..n {
        let mut ax = 0.0;
        let mut adx = 0.0;
        let mut inertia = 0.0;
        for j in 0..n {
            let entry = a[i * n + j];
            ax += entry * next[j];
            adx += entry * (next[j] - current[j]);
            if let Some((acceleration, _)) = &inertial_force {
                inertia += entry * acceleration[j];
            }
        }
        if let Some((_, force)) = &mut inertial_force {
            force[i] += inertia;
        }
        energy += 0.5 * next[i] * ax;
        // This polarization identity also holds for nonsymmetric input. It
        // avoids cancellation between two large quadratic energies, while
        // retaining any loss of a state increment to endpoint rounding.
        change += 0.5 * ((next[i] - current[i]) * ax + current[i] * adx);
    }
    (energy, change)
}

fn check_values(n: usize, values: &[f64]) -> Result<(), ShellTimeError> {
    if values.len() != n {
        return Err(ShellTimeError::DimensionMismatch {
            expected: n,
            found: values.len(),
        });
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(ShellTimeError::NonFiniteValue {
            field: "state_or_force",
        });
    }
    Ok(())
}

fn next_time(current: &DynamicState, config: &ShellTimeConfig) -> Result<f64, ShellTimeError> {
    let dt = config.dt_s;
    let next_time = current.time_s + dt;
    if !dt.is_finite() || dt <= 0.0 || !next_time.is_finite() || next_time <= current.time_s {
        return Err(ShellTimeError::InvalidTimeStep {
            dt: format!("{dt}"),
        });
    }
    Ok(next_time)
}

fn check_system(
    n: usize,
    mass: &[f64],
    damping: Option<&[f64]>,
    stiffness: &[f64],
    config: &ShellTimeConfig,
) -> Result<(), ShellTimeError> {
    let beta = config.beta;
    let gamma = config.gamma;
    if !beta.is_finite() || beta <= 0.0 {
        return Err(ShellTimeError::InvalidParameter { parameter: "beta" });
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return Err(ShellTimeError::InvalidParameter { parameter: "gamma" });
    }
    let entries = n.checked_mul(n).ok_or(ShellTimeError::InvalidParameter {
        parameter: "matrix dimension",
    })?;
    for matrix in [Some(mass), damping, Some(stiffness)].into_iter().flatten() {
        if matrix.len() != entries {
            return Err(ShellTimeError::DimensionMismatch {
                expected: entries,
                found: matrix.len(),
            });
        }
        if matrix.iter().any(|v| !v.is_finite()) {
            return Err(ShellTimeError::NonFiniteValue { field: "operator" });
        }
    }
    Ok(())
}

fn check_state(n: usize, current: &DynamicState, f_next: &[f64]) -> Result<usize, ShellTimeError> {
    for values in [
        &current.displacement[..],
        &current.velocity,
        &current.acceleration,
        f_next,
    ] {
        check_values(n, values)?;
    }
    current
        .step
        .checked_add(1)
        .ok_or(ShellTimeError::InvalidParameter {
            parameter: "step index",
        })
}

/// A fixed linear shell system with reusable Newmark factors.
///
/// Preparation borrows the row-major `n × n` operators and factors
/// $M + \gamma \Delta t C + \beta \Delta t^2 K$ once through the same
/// [`LuWorkspace`] owner as [`step_newmark`]. Each subsequent [`Self::step`]
/// performs quadratic-cost matrix-vector products and triangular solves,
/// without repeating the cubic-cost factorization. Prepare again when any
/// operator, timestep, or Newmark parameter changes.
///
/// The complete-increment advancement and its floating-point operation order
/// are shared with the one-shot API. Initial acceleration must satisfy
/// $M a_0 = f_0 - C v_0 - K u_0$ for the documented energy/impulse identities.
/// Preparation checks finite values and dimensions; it does not certify matrix
/// symmetry, definiteness, or the validity of the spatial shell model.
#[derive(Debug)]
pub struct PreparedNewmark<'a> {
    n: usize,
    mass: &'a [f64],
    damping: Option<&'a [f64]>,
    stiffness: &'a [f64],
    config: ShellTimeConfig,
    solver: LuWorkspace,
    last_step_work: Option<NewmarkStepWork>,
}

impl<'a> PreparedNewmark<'a> {
    /// Prepare fixed operators and timestep for repeated time advancement.
    ///
    /// # Errors
    /// Returns [`ShellTimeError`] for invalid parameters, malformed or non-finite
    /// operators, or a refused effective mass factorization.
    pub fn new(
        n: usize,
        mass: &'a [f64],
        damping: Option<&'a [f64]>,
        stiffness: &'a [f64],
        config: &ShellTimeConfig,
    ) -> Result<Self, ShellTimeError> {
        let dt = config.dt_s;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(ShellTimeError::InvalidTimeStep {
                dt: format!("{dt}"),
            });
        }
        check_system(n, mass, damping, stiffness, config)?;
        Self::from_admitted(n, mass, damping, stiffness, config)
    }

    fn from_admitted(
        n: usize,
        mass: &'a [f64],
        damping: Option<&'a [f64]>,
        stiffness: &'a [f64],
        config: &ShellTimeConfig,
    ) -> Result<Self, ShellTimeError> {
        let dt = config.dt_s;
        let newmark = NewmarkParameters::new(config.gamma, config.beta);
        let (velocity_scale, displacement_scale) = newmark.effective_mass_weights(dt);
        let mut effective_mass = mass.to_vec();
        for i in 0..mass.len() {
            effective_mass[i] += displacement_scale * stiffness[i];
            if let Some(c) = damping {
                effective_mass[i] += velocity_scale * c[i];
            }
        }
        let mut solver =
            LuWorkspace::new(n).map_err(|source| ShellTimeError::LinearSolve { source })?;
        solver
            .factor(&effective_mass)
            .map_err(|source| ShellTimeError::LinearSolve { source })?;
        Ok(Self {
            n,
            mass,
            damping,
            stiffness,
            config: config.clone(),
            solver,
            last_step_work: None,
        })
    }

    /// Initialize a trajectory with `M a = f - C v - K u`, using the complete
    /// mass and damping matrices. This removes the unphysical first-step
    /// impulse/energy error caused by guessing zero acceleration.
    ///
    /// The original LU owner factors mass for this initialization only; the
    /// prepared time-step factors remain available for subsequent advancement.
    /// Successful initialization clears [`Self::last_step_work`].
    ///
    /// # Errors
    /// Returns [`ShellTimeError`] for malformed/non-finite state or forcing,
    /// non-finite time/energies, or a refused mass solve. A refusal preserves the
    /// last accepted work result and the prepared time-step factors.
    pub fn initialize(
        &mut self,
        time_s: f64,
        displacement: &[f64],
        velocity: &[f64],
        force: &[f64],
    ) -> Result<DynamicState, ShellTimeError> {
        if !time_s.is_finite() {
            return Err(ShellTimeError::NonFiniteValue { field: "time" });
        }
        for values in [displacement, velocity, force] {
            check_values(self.n, values)?;
        }
        let elastic = mat_vec(self.n, self.stiffness, displacement);
        let mut rhs: Vec<f64> = force.iter().zip(elastic).map(|(f, ku)| f - ku).collect();
        if let Some(c) = self.damping {
            for (r, cv) in rhs.iter_mut().zip(mat_vec(self.n, c, velocity)) {
                *r -= cv;
            }
        }
        let mut mass_solver =
            LuWorkspace::new(self.n).map_err(|source| ShellTimeError::LinearSolve { source })?;
        mass_solver
            .factor(self.mass)
            .map_err(|source| ShellTimeError::LinearSolve { source })?;
        let mut acceleration = vec![0.0; self.n];
        mass_solver
            .solve_factored_into(&rhs, &mut acceleration)
            .map_err(|source| ShellTimeError::LinearSolve { source })?;
        check_values(self.n, &acceleration)?;
        let kinetic_energy_j = quadratic_energy(self.n, self.mass, velocity);
        let strain_energy_j = quadratic_energy(self.n, self.stiffness, displacement);
        let total_energy_j = kinetic_energy_j + strain_energy_j;
        if ![kinetic_energy_j, strain_energy_j, total_energy_j]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(ShellTimeError::NonFiniteValue { field: "energy" });
        }
        self.last_step_work = None;
        Ok(DynamicState {
            time_s,
            step: 0,
            displacement: displacement.to_vec(),
            velocity: velocity.to_vec(),
            acceleration,
            kinetic_energy_j,
            strain_energy_j,
            total_energy_j,
        })
    }

    /// Work from the last accepted step, including ordinary [`Self::step`]
    /// calls. A refused step preserves this value. A newly prepared system or
    /// successful [`Self::initialize`] has no interval work yet.
    ///
    /// This is not accumulated trajectory state. Continuing any checkpoint
    /// replaces it with the work of that next interval; no work needs to be
    /// carried through [`ShellTimeCheckpoint`].
    #[must_use]
    pub const fn last_step_work(&self) -> Option<&NewmarkStepWork> {
        self.last_step_work.as_ref()
    }

    /// Advance with forcing evaluated at `current.time_s + dt_s`.
    ///
    /// The receiver is mutable only for the original LU owner's substitution
    /// workspace. Operators and factors stay fixed, so independent trajectories
    /// and restored checkpoints can reuse the same prepared system. Returned
    /// energies are recomputed; the input state's energy fields are not used.
    /// [`Self::last_step_work`] receives the interval's work. Because this API
    /// accepts only the new load, its old load is inferred from
    /// `M a_current + C v_current + K u_current`. Use [`Self::initialize`] for
    /// consistent startup or [`Self::step_with_work`] to supply the actual old
    /// load and expose any initial-equilibrium error in the energy defect.
    ///
    /// # Errors
    /// Returns [`ShellTimeError`] for invalid time/state/force data or non-finite
    /// arithmetic. A refusal publishes no new state and preserves the factors.
    pub fn step(
        &mut self,
        current: &DynamicState,
        f_next: &[f64],
    ) -> Result<DynamicState, ShellTimeError> {
        let next_time = next_time(current, &self.config)?;
        let next_step = check_state(self.n, current, f_next)?;
        self.advance(current, None, f_next, next_time, next_step)
            .map(|result| result.state)
    }

    /// Advance with both endpoint forces and return motion plus interval work.
    ///
    /// The trajectory is identical to [`Self::step`]. The supplied old force is
    /// used only for independently evaluating external work, so an inconsistent
    /// initial acceleration cannot silently masquerade as an applied load.
    /// Full viscous loss and signed algorithmic energy change remain separate.
    /// The accepted work is also available through [`Self::last_step_work`].
    ///
    /// # Errors
    /// Returns [`ShellTimeError`] for the same refusals as [`Self::step`], an
    /// invalid old force, or non-finite work. Refusals preserve the last result.
    pub fn step_with_work(
        &mut self,
        current: &DynamicState,
        f_current: &[f64],
        f_next: &[f64],
    ) -> Result<NewmarkStep, ShellTimeError> {
        let next_time = next_time(current, &self.config)?;
        let next_step = check_state(self.n, current, f_next)?;
        check_values(self.n, f_current)?;
        self.advance(current, Some(f_current), f_next, next_time, next_step)
    }

    fn advance(
        &mut self,
        current: &DynamicState,
        f_current: Option<&[f64]>,
        f_next: &[f64],
        next_time: f64,
        next_step: usize,
    ) -> Result<NewmarkStep, ShellTimeError> {
        let n = self.n;
        let dt = self.config.dt_s;
        let newmark = NewmarkParameters::new(self.config.gamma, self.config.beta);
        // Reconstruct a missing old load in the row passes already needed for
        // predictors, energy and viscous work. This single O(n) workspace avoids
        // separate old-state products/traversals of all three dense operators.
        let mut inferred_force = f_current.is_none().then(|| vec![0.0; n]);

        // The predictors exclude the unknown acceleration. Off-diagonal inertia,
        // viscous coupling and elastic forces remain in the original operators.
        // Keep the displacement predictor as an increment. Adding it to a
        // preloaded absolute displacement first can erase its restoring force
        // before the mass solve, and thus corrupt the measured damping decay.
        let mut du_predict = vec![0.0; n];
        let mut v_predict = vec![0.0; n];
        for i in 0..n {
            du_predict[i] = newmark.displacement_predictor_increment(
                current.velocity[i],
                current.acceleration[i],
                dt,
            );
            v_predict[i] =
                newmark.velocity_predictor(current.velocity[i], current.acceleration[i], dt);
        }
        let mut rhs = f_next.to_vec();
        for i in 0..n {
            let mut static_force = 0.0;
            let mut increment_force = 0.0;
            for j in 0..n {
                let entry = self.stiffness[i * n + j];
                static_force += entry * current.displacement[j];
                increment_force += entry * du_predict[j];
            }
            // Subtract the static preload before adding the small force. The
            // two stiffness actions share a row pass and need no extra vector.
            rhs[i] = (rhs[i] - static_force) - increment_force;
            if let Some(force) = &mut inferred_force {
                force[i] = static_force;
            }
        }
        if let Some(c) = self.damping {
            let viscous = mat_vec(n, c, &v_predict);
            for i in 0..n {
                rhs[i] -= viscous[i];
            }
        }
        let mut a_next = vec![0.0; n];
        self.solver
            .solve_factored_into(&rhs, &mut a_next)
            .map_err(|source| ShellTimeError::LinearSolve { source })?;

        let mut u_next = vec![0.0; n];
        let mut v_next = vec![0.0; n];
        for i in 0..n {
            // Add each complete increment once. Rounded absolute positions never
            // enter the velocity or acceleration update.
            u_next[i] = current.displacement[i]
                + newmark.displacement_increment_factored(
                    current.velocity[i],
                    current.acceleration[i],
                    a_next[i],
                    dt,
                );
            v_next[i] = current.velocity[i]
                + newmark.velocity_increment(current.acceleration[i], a_next[i], dt);
        }
        for (field, values) in [("displacement", &u_next), ("velocity", &v_next)] {
            if values.iter().any(|v| !v.is_finite()) {
                return Err(ShellTimeError::NonFiniteValue { field });
            }
        }

        let (kinetic_energy, kinetic_change) = quadratic_energy_and_change(
            n,
            self.mass,
            &current.velocity,
            &v_next,
            inferred_force
                .as_mut()
                .map(|force| (&current.acceleration[..], &mut force[..])),
        );
        let (strain_energy, strain_change) =
            quadratic_energy_and_change(n, self.stiffness, &current.displacement, &u_next, None);
        let total_energy = kinetic_energy + strain_energy;
        if ![kinetic_energy, strain_energy, total_energy]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(ShellTimeError::NonFiniteValue { field: "energy" });
        }

        let mut applied_work_j = 0.0;
        let mut damping_work_j = 0.0;
        for i in 0..n {
            let mut damping_force = 0.0;
            let mut old_damping = 0.0;
            if let Some(c) = self.damping {
                for j in 0..n {
                    let entry = i * n + j;
                    damping_force += c[entry] * (0.5 * current.velocity[j] + 0.5 * v_next[j]);
                    if inferred_force.is_some() {
                        old_damping += c[entry] * current.velocity[j];
                    }
                }
            }
            let old_force = match (&inferred_force, f_current) {
                (Some(force), _) => force[i] + old_damping,
                (_, Some(force)) => force[i],
                _ => unreachable!("old load is either supplied or reconstructed"),
            };
            let velocity_interval = dt * (0.5 * current.velocity[i] + 0.5 * v_next[i]);
            applied_work_j += velocity_interval * (0.5 * old_force + 0.5 * f_next[i]);
            damping_work_j += velocity_interval * damping_force;
        }
        let mechanical_energy_change_j = kinetic_change + strain_change;
        let algorithmic_energy_defect_j =
            mechanical_energy_change_j + damping_work_j - applied_work_j;
        if ![
            applied_work_j,
            damping_work_j,
            mechanical_energy_change_j,
            algorithmic_energy_defect_j,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(ShellTimeError::NonFiniteValue { field: "work" });
        }
        let work = NewmarkStepWork {
            applied_work_j,
            damping_work_j,
            mechanical_energy_change_j,
            algorithmic_energy_defect_j,
        };
        let state = DynamicState {
            time_s: next_time,
            step: next_step,
            displacement: u_next,
            velocity: v_next,
            acceleration: a_next,
            kinetic_energy_j: kinetic_energy,
            strain_energy_j: strain_energy,
            total_energy_j: total_energy,
        };
        self.last_step_work = Some(work);
        Ok(NewmarkStep { state, work })
    }
}

/// Step the dynamic system forward by one timestep using Newmark-beta.
///
/// System: $M \ddot{u}_{n+1} + C \dot{u}_{n+1} + K u_{n+1} = f_{n+1}$
///
/// The effective MASS is solved for acceleration directly. Recovering
/// acceleration from the difference of absolute displacements loses momentum
/// when rigid drift or the coordinate datum is large compared with dt*v.
/// The acceleration form also avoids scaling the matrix by 1/dt².
///
/// With beta=1/4, gamma=1/2, and an initially equilibrated acceleration,
/// the update integrates endpoint force impulses by the trapezoid rule and
/// obeys the corresponding discrete force-work/energy identity. Other admitted
/// Newmark parameters do not inherit these conservation or stability claims.
///
/// This convenience API prepares the operators for each call. Use
/// [`PreparedNewmark`] to reuse the same factorization over a trajectory.
///
/// # Errors
/// Returns [`ShellTimeError`] on dimension mismatch, invalid parameters,
/// singular effective mass, or non-finite input or output.
pub fn step_newmark(
    n: usize,
    mass: &[f64],
    damping: Option<&[f64]>,
    stiffness: &[f64],
    current: &DynamicState,
    f_next: &[f64],
    config: &ShellTimeConfig,
) -> Result<DynamicState, ShellTimeError> {
    // Preserve the one-shot admission order before allocating or factoring.
    let next_time = next_time(current, config)?;
    check_system(n, mass, damping, stiffness, config)?;
    let next_step = check_state(n, current, f_next)?;
    PreparedNewmark::from_admitted(n, mass, damping, stiffness, config)?
        .advance(current, None, f_next, next_time, next_step)
        .map(|result| result.state)
}
