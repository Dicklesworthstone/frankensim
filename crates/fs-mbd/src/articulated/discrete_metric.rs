//! MuJoCo 4.1.1-style discrete effective-metric integrator (`M + h D + h² K`),
//! standalone 6×6 unsymmetric free-body gyroscopic patch, `refsafe` unilateral
//! anti-rebound clamping, `ImplicitFast`, `ExplicitLieMidpoint`, and `Rkmk4`
//! delegation to `fs-time` (bead `frankensim-mujoco-robotics-k6d9k.18`).
//!
//! # Formulation
//!
//! Under [`ArticulatedIntegrator::DiscreteMetric`] (matching MuJoCo `mjINT_DISCRETE`),
//! both velocity- and position-dependent linear forces are folded into a single
//! symmetric positive-definite (SPD) **effective metric** evaluated *inside* the
//! constraint solve:
//!
//! ```text
//! (M + h D₊ + h² K₊) qacc = qfrc_smooth - h K_passive₊ qvel - h K_act₊ qvel + Jᵀ f(qacc)
//! v_{t+1} = v_t + h qacc,   q_{t+1} = integrate_pos(q_t, v_{t+1}, h)
//! ```
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]` across the entire module.
//! - Zero `.mul_add` / fused multiply-add instructions.
//! - Zero `HashMap` / `HashSet` / `RefCell`; all hot-path scratch lives in the
//!   caller-owned [`DiscreteMetricWorkspace`].
//! - Negative stiffness, damping, and actuator gains are clamped to zero inside
//!   `Mtilde` while their full signed forces remain explicit on the right-hand side,
//!   preserving strict SPD factorizability without altering equilibrium.
//! - Decoupled standalone `Free` rigid subtrees keep their global `qH` block
//!   symmetric (`M`) and have their 6 acceleration rows overwritten by an exact
//!   local 6×6 partial-pivot LU solve against `M + diag(efm_diag) + h ∂bias/∂v`.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;
use core::mem::size_of;
use std::sync::{Arc, Mutex};

use fs_exec::Cx;
use fs_ga::{Mat3, Quat, Se3, So3, So3Tangent, Vec3, Wrench};
use fs_math::det;
use fs_ports::component::Receipt;
pub use fs_contact::primal_proximal::{PgsNesterovConfig, PgsNesterovReceipt};
use fs_contact::primal_proximal::{
    PrimalProximalWorkspace, PrimalSolution, solve_primal_proximal_into,
};
use fs_solver::box_qp::{
    BoxQpError, BoxQpOptions, BoxQpReport, BoxQpStatus, BoxQpWorkspace, solve_box_qp,
};
use fs_time::lie::{LieStepError, rkmk4_rigid_body_step, so3_dexp_inv};

use super::com_frame::{ComFrameWorkspace, com_pos_into, com_vel_into};
use super::derivatives::{
    SmoothVelInputs, SmoothVelWorkspace, SparseVelDerivRow, SparseVelocityJacobian,
    VelocityJacobianPattern, smooth_vel_jacobian_from_com_into,
};
use super::islands::{
    ConstraintCoupling, CouplingKind, IslandWorkspace, NO_ISLAND, TreeDofRange,
};
use super::parallel_islands::{
    ParallelIslandConfig, ParallelIslandError, ParallelIslandScratch, dispatch_islands_parallel,
};
use super::tree_sparse::{
    TreeBoundary, TreeSparseFactor, TreeSparseLuFactor, TreeSparseMatrix, TreeSparsityPattern,
    TreeUnsymMatrix, TreeUnsymSparsityPattern, crba_into_masked,
};
use super::workspace::{ArticulatedWorkspace, inverse_dynamics_into};
use super::{
    ArticulatedError, ArticulatedModel, BaseState, JointKind, differentiate_pos_into,
    integrate_pos_into,
};

/// Maximum constraint impedance matching MuJoCo `mjMAXIMP`.
pub const MAX_IMPEDANCE: f64 = 0.9999;

/// Minimum denominator floor matching MuJoCo `mjMINVAL`.
pub const MIN_DENOMINATOR: f64 = 1.0e-15;

/// Absolute pivot floor for the dense Cholesky cross-branch fallback.
pub const MIN_CHOLESKY_PIVOT: f64 = 1.0e-15;

/// Absolute pivot floor for the local 6×6 partial-pivot gyroscopic LU solver.
pub const MIN_LU6_PIVOT: f64 = 1.0e-15;

/// Default maximum `nv` for which [`DiscreteMetricWorkspace::new`] pre-allocates
/// the dense Cholesky fallback buffer (`256² × 8 B = 512 KiB`).
pub const DEFAULT_DENSE_FALLBACK_MAX_DOF: usize = 256;

/// Recommended WASM-safe constraint-row ceiling (`2 × 2048² × 8 B = 64 MiB`).
pub const DEFAULT_MAX_CONSTRAINT_ROWS: usize = 2048;

/// Default hard byte limit on the two dense `max_constraints × max_constraints`
/// dual scratch matrices in [`DiscreteMetricWorkspace::with_options`]
/// (`2 × 4096² × 8 B = 256 MiB`).
///
/// Prevents catastrophic unchecked allocations such as `24_576² × 16 B ≈ 9.66 GiB`
/// aborting `wasm32` hosts; pass an explicit budget via
/// [`DiscreteMetricWorkspace::with_budget`] to tighten (e.g. `64 MiB` on WASM)
/// or raise it intentionally.
pub const DEFAULT_MAX_DUAL_MATRIX_BYTES: usize = 2 * 4096 * 4096 * core::mem::size_of::<f64>();

/// Default KKT residual tolerance for the compliant constraint dual solver.
pub const DEFAULT_CONSTRAINT_TOL: f64 = 1.0e-12;

/// Articulated time-integration lane selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArticulatedIntegrator {
    /// Two-stage explicit midpoint integrator on `R^n × SO(3)^k × SE(3)^m`.
    ExplicitLieMidpoint,
    /// Implicit velocity damping (`M + h D₊`) plus decoupled 6×6 free-body gyro.
    ImplicitFast,
    /// Full unsymmetric velocity-implicit integrator (`(M - h qDeriv) a = f`,
    /// MuJoCo `mjINT_IMPLICIT`) using zero-fill-in reverse-tree-order LU
    /// ([`TreeSparseLuFactor`]) over `M - h * ∂(qfrc_act + qfrc_passive - qfrc_bias)/∂qvel`,
    /// capturing full asymmetric Coriolis, centrifugal, and gyroscopic velocity couplings.
    ImplicitFull,
    /// Full discrete effective metric (`M + h D₊ + h² K₊`) inside constraints plus
    /// decoupled 6×6 free-body gyro and `refsafe` unilateral anti-rebound.
    DiscreteMetric,
    /// Fixed-step 4th-order Runge–Kutta–Munthe-Kaas integrator delegating the
    /// Bortz `SO(3)` chart correction directly to `fs-time`.
    Rkmk4,
}

impl ArticulatedIntegrator {
    /// Returns `true` when the integrator solves against a symmetric implicit effective metric.
    #[must_use]
    pub const fn uses_effective_metric(self) -> bool {
        matches!(self, Self::ImplicitFast | Self::DiscreteMetric)
    }

    /// Returns `true` when the integrator solves the full unsymmetric velocity-implicit
    /// tree-sparse LU system `(M - h qDeriv) a = f` (MuJoCo `mjINT_IMPLICIT`).
    #[must_use]
    pub const fn uses_unsymmetric_lu(self) -> bool {
        matches!(self, Self::ImplicitFull)
    }

    /// Returns `true` when positive stiffness terms enter `Mtilde` as `h² K₊`.
    #[must_use]
    pub const fn includes_stiffness_metric(self) -> bool {
        matches!(self, Self::DiscreteMetric)
    }

    /// Returns `true` when exact single-step contact-consistent discrete inverse
    /// dynamics (`inverse_discrete_step`) is defined for this integrator.
    #[must_use]
    pub const fn supports_discrete_inverse(self) -> bool {
        matches!(
            self,
            Self::ImplicitFast | Self::ImplicitFull | Self::DiscreteMetric
        )
    }
}

/// Current stage of the three-stage allocation-free metric lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricStage {
    /// No stage assembled yet (or cleared after an error).
    Idle,
    /// Position stage completed (`efm_ck = h max(0, k)` assembled).
    Position,
    /// Velocity stage completed (`efm_diag` passive part and `efm_c` assembled).
    Velocity,
    /// Actuation stage completed without factoring `Mtilde` (inverse dynamics path).
    ActuationUnfactored,
    /// Actuation stage completed and symmetric `Mtilde` factored (forward path).
    ActuationFactored,
}

/// Symmetric factorization backend selected for the active step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactorBackend {
    /// No factorization has been performed for the current state.
    None,
    /// Zero-fill-in backward tree-sparse `Lᵀ D L` via [`TreeSparseFactor`].
    TreeSparseLdlt,
    /// Lower-triangular dense Cholesky `L Lᵀ` used only when cross-branch
    /// couplings introduce off-pattern fill-in.
    DenseCholesky,
}

/// Errors refused by the discrete effective-metric integrator and helpers.
#[derive(Clone, Debug, PartialEq)]
pub enum DiscreteMetricError {
    /// Propagated articulated-body model or workspace error.
    Articulated(ArticulatedError),
    /// Propagated `fs-time` Lie-group stepper error.
    LieStep(LieStepError),
    /// Time step must be finite and strictly positive.
    InvalidTimeStep {
        /// Rejected time step [s].
        dt: f64,
    },
    /// A scalar input or derived value was NaN or infinite.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Offending element index.
        index: usize,
    },
    /// Input slice length did not match the model or partner slice.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Sparse DoF index exceeded `nv`.
    IndexOutOfRange {
        /// Diagnostic field name.
        field: &'static str,
        /// Offending index.
        index: usize,
        /// Exclusive upper bound.
        limit: usize,
    },
    /// Three-stage lifecycle method was invoked out of order.
    InvalidStageOrder {
        /// Stage expected by the called method.
        expected: &'static str,
        /// Actual workspace stage.
        actual: MetricStage,
    },
    /// Pre-allocated workspace buffer could not hold the supplied problem size.
    CapacityExceeded {
        /// Buffer name.
        field: &'static str,
        /// Required capacity.
        required: usize,
        /// Pre-allocated capacity.
        capacity: usize,
    },
    /// Dense Cholesky fallback or dual solver encountered a non-positive pivot.
    NotPositiveDefinite {
        /// Zero-based coordinate or constraint index.
        index: usize,
        /// Rejected pivot value.
        pivot: f64,
    },
    /// Local 6×6 unsymmetric free-body gyroscopic matrix was singular.
    SingularGyroBlock {
        /// Root link index of the standalone free subtree.
        link: usize,
        /// Starting generalized-velocity index (`dof_adr`).
        dof_start: usize,
        /// Elimination row where the pivot fell below [`MIN_LU6_PIVOT`].
        row: usize,
    },
    /// A compliant constraint row failed validation.
    InvalidConstraint {
        /// Zero-based constraint row index.
        row: usize,
        /// Human-readable validation reason.
        reason: &'static str,
    },
    /// An `refsafe` input parameter was outside its valid physical range.
    InvalidRefsafeParameter {
        /// Parameter name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// The compliant box-QP constraint solver failed to reach tolerance.
    ConstraintSolverDidNotConverge {
        /// Final `l_inf` KKT force discrepancy.
        residual: f64,
        /// Target tolerance.
        tolerance: f64,
        /// Total solver iterations executed.
        iterations: usize,
    },
    /// Requested integrator lane is unsupported for the invoked entry point.
    UnsupportedIntegrator {
        /// Supplied integrator variant.
        integrator: ArticulatedIntegrator,
    },
    /// An RKMK4 rotation-vector stage reached or exceeded `π` radians where
    /// principal chart wrapping would break stage continuity.
    Rkmk4ChartRadiusExceeded {
        /// Offending link index.
        link: usize,
        /// Rotation-vector norm [rad].
        angle_rad: f64,
        /// Strict upper limit (`π` rad).
        limit_rad: f64,
    },
    /// Coupled primal proximal solver (`fs-contact::primal_proximal`) refused input.
    PrimalSolver(fs_contact::primal_proximal::PrimalProximalError),
    /// Parallel island dispatch was cancelled via [`fs_exec::Cx`].
    Cancelled,
}

impl fmt::Display for DiscreteMetricError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Articulated(err) => write!(f, "articulated error: {err}"),
            Self::LieStep(err) => write!(f, "fs-time Lie step error: {err}"),
            Self::InvalidTimeStep { dt } => {
                write!(f, "invalid time step {dt}: must be finite and > 0")
            }
            Self::NonFinite { field, index } => {
                write!(f, "non-finite value in {field} at index {index}")
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "length mismatch for {field}: expected {expected}, got {actual}"
            ),
            Self::IndexOutOfRange {
                field,
                index,
                limit,
            } => write!(f, "index {index} out of range for {field} (limit {limit})"),
            Self::InvalidStageOrder { expected, actual } => {
                write!(
                    f,
                    "invalid metric stage order: expected {expected}, got {actual:?}"
                )
            }
            Self::CapacityExceeded {
                field,
                required,
                capacity,
            } => write!(
                f,
                "workspace capacity exceeded for {field}: required {required}, capacity {capacity}"
            ),
            Self::NotPositiveDefinite { index, pivot } => {
                write!(
                    f,
                    "matrix is not positive definite at index {index} (pivot {pivot})"
                )
            }
            Self::SingularGyroBlock {
                link,
                dof_start,
                row,
            } => write!(
                f,
                "singular 6x6 free-body gyro block at link {link} (dof {dof_start}, row {row})"
            ),
            Self::InvalidConstraint { row, reason } => {
                write!(f, "invalid constraint row {row}: {reason}")
            }
            Self::InvalidRefsafeParameter { field, value } => {
                write!(f, "invalid refsafe parameter {field}={value}")
            }
            Self::ConstraintSolverDidNotConverge {
                residual,
                tolerance,
                iterations,
            } => write!(
                f,
                "constraint solver did not converge after {iterations} iterations (residual {residual:.3e} > tol {tolerance:.3e})"
            ),
            Self::UnsupportedIntegrator { integrator } => {
                write!(
                    f,
                    "unsupported integrator {integrator:?} for this operation"
                )
            }
            Self::Rkmk4ChartRadiusExceeded {
                link,
                angle_rad,
                limit_rad,
            } => write!(
                f,
                "RKMK4 chart radius exceeded at link {link}: {angle_rad:.4} rad >= {limit_rad:.4} rad"
            ),
            Self::PrimalSolver(err) => write!(f, "primal proximal contact solver error: {err}"),
            Self::Cancelled => write!(f, "discrete metric step cancelled"),
        }
    }
}

impl std::error::Error for DiscreteMetricError {}

impl From<ArticulatedError> for DiscreteMetricError {
    fn from(value: ArticulatedError) -> Self {
        Self::Articulated(value)
    }
}

impl From<LieStepError> for DiscreteMetricError {
    fn from(value: LieStepError) -> Self {
        Self::LieStep(value)
    }
}

/// Inputs for MuJoCo's `refsafe` discrete unilateral anti-rebound calculation
/// (`engine_core_constraint.c:3127-3145`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefsafeInput {
    /// Integration time step `h` [s]. Must be strictly positive.
    pub timestep: f64,
    /// Constraint reference stiffness `K₀` [1/s²]. Must be finite and `>= 0`.
    pub stiffness_k: f64,
    /// Constraint reference damping `B₀` [1/s]. Must be finite and `>= 0`.
    pub damping_b: f64,
    /// Constraint impedance `I ∈ (0, MAX_IMPEDANCE]`.
    pub impedance: f64,
    /// MuJoCo `solref[0]` time constant. Clamping activates only when `> 0`.
    pub timeconst: f64,
    /// Unscaled constraint regularizer `R₀`. Must be finite and `>= 0`.
    pub resistance_r: f64,
    /// Lower floor `R_min` applied after scaling `R₀ / f`.
    pub min_resistance: f64,
    /// `true` for unilateral contacts and joint limits; `false` for bilateral rows.
    pub is_unilateral: bool,
    /// Whether the `refsafe` anti-rebound clamp is enabled.
    pub refsafe_enabled: bool,
}

/// Output of [`compute_refsafe_factor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefsafeResult {
    /// Effective stiffness `K_eff` after optional clamping (`h² K_eff I <= 1`).
    pub stiffness_eff: f64,
    /// Effective damping `B_eff` after optional scaling and `fmax` cap.
    pub damping_eff: f64,
    /// Effective scaling factor `f = 1 + h B_eff + h² K_eff I`.
    pub factor: f64,
    /// Unclamped scaling factor `f₀ = 1 + h B₀ + h² K₀ I`.
    pub factor_unclamped: f64,
    /// Effective scaled constraint regularizer `max(R₀ / f, R_min)`.
    pub resistance_eff: f64,
    /// `true` if the unilateral anti-rebound clamp fired (`h² K₀ I > 1`).
    pub clamped: bool,
    /// Predicted discrete spurious restitution `(h² K₀ I - 1) / f₀` before clamping.
    pub unclamped_restitution: f64,
    /// Effective discrete restitution `(h² K_eff I - 1)₊ / f` after clamping.
    pub effective_restitution: f64,
}

/// Compute MuJoCo's discrete constraint scaling factor `f = 1 + h B + h² K I`
/// and clamp `h² K I <= 1` on unilateral rows when `refsafe` is enabled so stiff
/// contacts cannot exhibit spurious discrete restitution `(h² K I - 1) / f`.
///
/// # Errors
/// Refuses non-positive `timestep`, non-finite parameters, negative `stiffness_k`,
/// `damping_b`, `resistance_r`, or `min_resistance`, and impedance outside
/// `(0, MAX_IMPEDANCE]`.
pub fn compute_refsafe_factor(input: RefsafeInput) -> Result<RefsafeResult, DiscreteMetricError> {
    let h = input.timestep;
    if !h.is_finite() || h <= 0.0 {
        return Err(DiscreteMetricError::InvalidTimeStep { dt: h });
    }
    if !input.stiffness_k.is_finite() || input.stiffness_k < 0.0 {
        return Err(DiscreteMetricError::InvalidRefsafeParameter {
            field: "stiffness_k",
            value: input.stiffness_k,
        });
    }
    if !input.damping_b.is_finite() || input.damping_b < 0.0 {
        return Err(DiscreteMetricError::InvalidRefsafeParameter {
            field: "damping_b",
            value: input.damping_b,
        });
    }
    if !input.impedance.is_finite() || input.impedance <= 0.0 || input.impedance > MAX_IMPEDANCE {
        return Err(DiscreteMetricError::InvalidRefsafeParameter {
            field: "impedance",
            value: input.impedance,
        });
    }
    if !input.timeconst.is_finite() {
        return Err(DiscreteMetricError::InvalidRefsafeParameter {
            field: "timeconst",
            value: input.timeconst,
        });
    }
    if !input.resistance_r.is_finite() || input.resistance_r < 0.0 {
        return Err(DiscreteMetricError::InvalidRefsafeParameter {
            field: "resistance_r",
            value: input.resistance_r,
        });
    }
    if !input.min_resistance.is_finite() || input.min_resistance < 0.0 {
        return Err(DiscreteMetricError::InvalidRefsafeParameter {
            field: "min_resistance",
            value: input.min_resistance,
        });
    }

    let hh = h * h;
    let hh_imp = hh * input.impedance;
    let excess = hh_imp * input.stiffness_k;
    let factor_unclamped = 1.0 + h * input.damping_b + excess;
    let unclamped_restitution = if excess > 1.0 {
        (excess - 1.0) / factor_unclamped
    } else {
        0.0
    };

    let mut k_eff = input.stiffness_k;
    let mut b_eff = input.damping_b;
    let mut factor = factor_unclamped;
    let mut clamped = false;

    if input.refsafe_enabled
        && input.timeconst > 0.0
        && input.stiffness_k > 0.0
        && input.is_unilateral
        && excess > 1.0
    {
        let denom = (input.impedance * (1.0 - MAX_IMPEDANCE)).max(MIN_DENOMINATOR);
        let fmax = MAX_IMPEDANCE * (1.0 - input.impedance) / denom;
        k_eff = 1.0 / hh_imp;
        // Guard against a 1-ULP IEEE-754 rounding upward above 1.0.
        if hh_imp * k_eff > 1.0 && k_eff > 0.0 {
            k_eff = f64::from_bits(k_eff.to_bits() - 1);
        }
        let b_scaled = input.damping_b / det::sqrt(excess);
        let b_cap = (fmax - 2.0).max(0.0) / h;
        b_eff = b_scaled.min(b_cap);
        factor = 1.0 + h * b_eff + hh_imp * k_eff;
        clamped = true;
    }

    let excess_eff = hh_imp * k_eff;
    let effective_restitution = if excess_eff > 1.0 {
        (excess_eff - 1.0) / factor
    } else {
        0.0
    };
    let resistance_eff = (input.resistance_r / factor).max(input.min_resistance);

    Ok(RefsafeResult {
        stiffness_eff: k_eff,
        damping_eff: b_eff,
        factor,
        factor_unclamped,
        resistance_eff,
        clamped,
        unclamped_restitution,
        effective_restitution,
    })
}

/// Sparse rank-1 cross-branch linear spring-damper coupling `Jᵀ (h d₊ + h² k₊) J`,
/// representing a fixed/spatial tendon or coupled multi-DoF actuator.
///
/// Negative `stiffness` or `damping` values are clamped to `0` inside `Mtilde`
/// while the full signed force `-stiffness * displacement - damping * (J · v)`
/// is still applied explicitly on the right-hand side.
#[derive(Clone, Copy, Debug)]
pub struct CrossBranchCoupling<'a> {
    /// Generalized velocity indices (`0..nv`) touched by this coupling.
    pub dof_indices: &'a [usize],
    /// Jacobian weights aligned one-for-one with `dof_indices`.
    pub jacobian: &'a [f64],
    /// Current signed spring displacement `l(q) - l_ref`.
    pub displacement: f64,
    /// Non-negative reflected scalar inertia `a >= 0` (e.g. tendon armature)
    /// adding `a * Jᵀ J` directly into `M` and `Mtilde`.
    pub armature: f64,
    /// Signed spring stiffness `k`. Clamped to `max(0, k)` inside `Mtilde`.
    pub stiffness: f64,
    /// Signed viscous damping `d`. Clamped to `max(0, d)` inside `Mtilde`.
    pub damping: f64,
    /// `false` for passive tendon couplings (accumulates into `efm_c`);
    /// `true` for actuation couplings (accumulates into `efm_ca`).
    pub is_actuation: bool,
}

/// Compliant constraint row solved *inside* the effective metric `Mtilde`.
///
/// Optimality condition:
/// `f_i = clamp(-(J_i · qacc - reference_accel) / R_eff_i, force_lower, force_upper)`.
#[derive(Clone, Copy, Debug)]
pub struct CompliantConstraintRow<'a> {
    /// Generalized velocity indices (`0..nv`) where the row Jacobian is nonzero.
    pub dof_indices: &'a [usize],
    /// Jacobian entries aligned one-for-one with `dof_indices`.
    pub jacobian: &'a [f64],
    /// Constraint reference acceleration `aref_i`.
    pub reference_accel: f64,
    /// Base regularizer `R₀` before `refsafe` scaling (`R_eff = max(R₀ / f, min_resistance)`).
    pub resistance: f64,
    /// Reference stiffness `K₀` used by `refsafe` scaling (`0.0` disables scaling from `K`).
    pub stiffness: f64,
    /// Reference damping `B₀` used by `refsafe` scaling (`0.0` disables scaling from `B`).
    pub damping: f64,
    /// Impedance `I ∈ (0, MAX_IMPEDANCE]`.
    pub impedance: f64,
    /// MuJoCo `solref[0]` time constant (`> 0` enables unilateral `refsafe` clamping).
    pub timeconst: f64,
    /// Strict positive floor applied to `R_eff` after dividing by `f`.
    pub min_resistance: f64,
    /// `true` for unilateral contacts / limits; `false` for bilateral equalities.
    pub is_unilateral: bool,
    /// Lower dual force bound (`0.0` for unilateral normal, `-inf` for bilateral).
    pub force_lower: f64,
    /// Upper dual force bound (`+inf` for unilateral normal / bilateral).
    pub force_upper: f64,
}

/// Count of destabilizing negative terms clamped to zero inside `Mtilde` during
/// the three-stage metric assembly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpdClampCounts {
    /// Number of negative passive joint stiffness entries clamped.
    pub passive_stiffness: usize,
    /// Number of negative passive joint damping entries clamped.
    pub passive_damping: usize,
    /// Number of negative actuator position gains (`kp = -∂τ/∂q`) clamped.
    pub actuation_stiffness: usize,
    /// Number of negative actuator velocity gains (`kd = -∂τ/∂v`) clamped.
    pub actuation_damping: usize,
    /// Number of negative cross-branch coupling stiffness entries clamped.
    pub coupling_stiffness: usize,
    /// Number of negative cross-branch coupling damping entries clamped.
    pub coupling_damping: usize,
}

impl SpdClampCounts {
    /// Total number of negative terms clamped across all categories.
    #[must_use]
    pub const fn total(self) -> usize {
        self.passive_stiffness
            + self.passive_damping
            + self.actuation_stiffness
            + self.actuation_damping
            + self.coupling_stiffness
            + self.coupling_damping
    }
}

/// Precomputed composite rigid-body properties of a standalone `JointKind::Free`
/// kinematic subtree (single `Free` root with zero or more `Fixed` descendants).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandaloneFreeSubtree {
    /// Link index of the root `JointKind::Free` body.
    pub root_link: usize,
    /// Kinematic tree index owning this subtree.
    pub tree_id: usize,
    /// Starting `qpos` index (`[px, py, pz, qw, qx, qy, qz]`).
    pub qpos_adr: usize,
    /// Starting `qvel` / `qacc` index (`[vx_parent, vy_parent, vz_parent, wx_body, wy_body, wz_body]`).
    pub dof_adr: usize,
    /// Total composite mass across `root_link` and all fixed descendants [kg].
    pub total_mass: f64,
    /// Composite center of mass expressed in `root_link` body coordinates [m].
    pub com_in_root: Vec3,
    /// Composite rotational inertia about `com_in_root` in `root_link` axes [kg·m²].
    pub inertia_com_in_root: Mat3,
}

/// Discover every standalone `JointKind::Free` rigid subtree (total tree DoFs == 6)
/// and accumulate its composite mass, center of mass, and CoM inertia in the root
/// link's body frame.
///
/// # Errors
/// Returns an error if composing any fixed-descendant transform fails or yields
/// non-finite entries.
pub fn discover_standalone_free_subtrees(
    model: &ArticulatedModel,
    out: &mut Vec<StandaloneFreeSubtree>,
) -> Result<(), DiscreteMetricError> {
    out.clear();
    let link_count = model.link_count();
    let tree_count = model.tree_count();
    let mut tree_dofs = vec![0usize; tree_count];
    for (link_idx, link) in model.links().iter().enumerate() {
        if let Some(tid) = model.tree_id(link_idx) {
            tree_dofs[tid] += link.joint().dof_count();
        }
    }

    let mut root_from_link = vec![Se3::identity(); link_count];
    let mut root_slot = vec![None::<usize>; link_count];

    for (link_idx, link) in model.links().iter().enumerate() {
        let Some(tid) = model.tree_id(link_idx) else {
            continue;
        };
        if link.parent().is_none() && link.joint().kind() == JointKind::Free && tree_dofs[tid] == 6
        {
            let (Some(qa), Some(va)) = (model.qpos_adr(link_idx), model.dof_index(link_idx)) else {
                continue;
            };
            let slot = out.len();
            out.push(StandaloneFreeSubtree {
                root_link: link_idx,
                tree_id: tid,
                qpos_adr: qa,
                dof_adr: va,
                total_mass: 0.0,
                com_in_root: Vec3::new(0.0, 0.0, 0.0),
                inertia_com_in_root: Mat3::zero(),
            });
            root_from_link[link_idx] = Se3::identity();
            root_slot[link_idx] = Some(slot);
        } else if let Some(parent) = link.parent() {
            if let Some(slot) = root_slot[parent] {
                let composed = root_from_link[parent]
                    .compose(link.parent_from_child_zero())
                    .map_err(|_| DiscreteMetricError::NonFinite {
                        field: "standalone_free.transform",
                        index: link_idx,
                    })?;
                root_from_link[link_idx] = composed;
                root_slot[link_idx] = Some(slot);
            }
        }
    }

    // Pass 1: total mass and first mass moment in root coordinates.
    let mut weighted_com = vec![Vec3::new(0.0, 0.0, 0.0); out.len()];
    for (link_idx, link) in model.links().iter().enumerate() {
        let Some(slot) = root_slot[link_idx] else {
            continue;
        };
        let inertia = link.inertia();
        let m = inertia.mass();
        let tf = root_from_link[link_idx];
        let com_r = tf.rotation().matrix().apply(inertia.center_of_mass()) + tf.translation();
        out[slot].total_mass += m;
        weighted_com[slot] = weighted_com[slot] + com_r.scale(m);
    }
    for (slot, subtree) in out.iter_mut().enumerate() {
        if subtree.total_mass > 0.0 {
            subtree.com_in_root = weighted_com[slot].scale(1.0 / subtree.total_mass);
        }
    }

    // Pass 2: composite rotational inertia about `com_in_root` via parallel-axis theorem.
    for (link_idx, link) in model.links().iter().enumerate() {
        let Some(slot) = root_slot[link_idx] else {
            continue;
        };
        let inertia = link.inertia();
        let m = inertia.mass();
        let tf = root_from_link[link_idx];
        let r = tf.rotation().matrix();
        let com_r = r.apply(inertia.center_of_mass()) + tf.translation();
        let c0 = out[slot].com_in_root;
        let d = Vec3::new(com_r.x - c0.x, com_r.y - c0.y, com_r.z - c0.z);
        let d_sq = d.dot(d);
        let rot_i = r.compose(inertia.inertia_com()).compose(r.transpose());
        let acc = &mut out[slot].inertia_com_in_root.m;
        let d_arr = [d.x, d.y, d.z];
        for row in 0..3 {
            for col in 0..3 {
                let shift = if row == col {
                    m * (d_sq - d_arr[row] * d_arr[col])
                } else {
                    -m * d_arr[row] * d_arr[col]
                };
                acc[3 * row + col] += rot_i.m[3 * row + col] + shift;
            }
        }
    }

    Ok(())
}

/// Skew-symmetric cross-product matrix `[v]×` such that `[v]× u = v × u`.
#[must_use]
pub fn skew3(v: Vec3) -> Mat3 {
    Mat3 {
        m: [0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0],
    }
}

/// Exact analytical gyroscopic torque derivative in body axes:
/// `∂(ω × (I ω)) / ∂ω = [ω]× I - [I ω]×`.
#[must_use]
pub fn gyro_torque_jacobian_3x3(inertia_body: Mat3, omega_body: Vec3) -> Mat3 {
    let w_x_i = skew3(omega_body).compose(inertia_body);
    let iw_x = skew3(inertia_body.apply(omega_body));
    let mut out = [0.0; 9];
    for idx in 0..9 {
        out[idx] = w_x_i.m[idx] - iw_x.m[idx];
    }
    Mat3 { m: out }
}

/// Exact analytical 6×6 velocity Jacobian `B = ∂(qfrc_bias) / ∂(qvel)` for a
/// standalone `JointKind::Free` rigid subtree, ordered `[linear_parent(3), angular_body(3)]`
/// (matching MuJoCo `mjd_freeBias_vel` and `fs-mbd`'s `free_subspace`).
///
/// Linear velocity columns `0..3` are identically zero under a stationary root.
#[must_use]
pub fn free_bias_vel_jacobian_6x6(
    subtree: &StandaloneFreeSubtree,
    rotation_parent_from_body: Mat3,
    omega_body: Vec3,
) -> [f64; 36] {
    let m = subtree.total_mass;
    let c = subtree.com_in_root;
    let w = omega_body;
    let w_x_c = w.cross(c);
    let w_dot_c = w.dot(c);

    // K_body = [w x c]_x + [w]_x [c]_x = c w^T - (w . c) I + [w x c]_x
    let k_body = Mat3 {
        m: [
            c.x * w.x - w_dot_c,
            c.x * w.y - w_x_c.z,
            c.x * w.z + w_x_c.y,
            c.y * w.x + w_x_c.z,
            c.y * w.y - w_dot_c,
            c.y * w.z - w_x_c.x,
            c.z * w.x - w_x_c.y,
            c.z * w.y + w_x_c.x,
            c.z * w.z - w_dot_c,
        ],
    };

    let rk = rotation_parent_from_body.compose(k_body);
    let c_x_k = skew3(c).compose(k_body);
    let gyro = gyro_torque_jacobian_3x3(subtree.inertia_com_in_root, w);

    let mut b = [0.0; 36];
    for row in 0..3 {
        for col in 0..3 {
            let idx = 3 * row + col;
            b[6 * row + (3 + col)] = -m * rk.m[idx];
            b[6 * (3 + row) + (3 + col)] = -m * c_x_k.m[idx] + gyro.m[idx];
        }
    }
    b
}

/// Assemble the local 6×6 unsymmetric effective metric
/// `Mhat = M_6 + diag(diag_metric) + h * B` for a decoupled standalone `Free`
/// subtree (matching MuJoCo `mjd_freeMhat`).
#[must_use]
pub fn free_body_mhat_6x6(
    mass_block: &[f64; 36],
    diag_metric: &[f64; 6],
    bias_vel: &[f64; 36],
    h: f64,
) -> [f64; 36] {
    let mut a = [0.0; 36];
    for idx in 0..36 {
        a[idx] = mass_block[idx] + h * bias_vel[idx];
    }
    for row in 0..6 {
        a[6 * row + row] += diag_metric[row];
    }
    a
}

/// Deterministic in-place Doolittle LU factorization with partial row pivoting
/// for a row-major 6×6 matrix.
///
/// # Errors
/// Returns `Err(row)` if the largest absolute pivot in column `row` is non-finite
/// or smaller than [`MIN_LU6_PIVOT`].
pub fn factor_lu_6x6(a: &mut [f64; 36], pivot: &mut [usize; 6]) -> Result<(), usize> {
    for (idx, slot) in pivot.iter_mut().enumerate() {
        *slot = idx;
    }
    for k in 0..6 {
        let mut best_row = k;
        let mut best_abs = a[6 * k + k].abs();
        for row in (k + 1)..6 {
            let candidate = a[6 * row + k].abs();
            if candidate > best_abs {
                best_abs = candidate;
                best_row = row;
            }
        }
        if !best_abs.is_finite() || best_abs < MIN_LU6_PIVOT {
            return Err(k);
        }
        if best_row != k {
            pivot.swap(k, best_row);
            for col in 0..6 {
                a.swap(6 * k + col, 6 * best_row + col);
            }
        }
        let inv_diag = 1.0 / a[6 * k + k];
        for row in (k + 1)..6 {
            let factor = a[6 * row + k] * inv_diag;
            a[6 * row + k] = factor;
            for col in (k + 1)..6 {
                a[6 * row + col] -= factor * a[6 * k + col];
            }
        }
    }
    Ok(())
}

/// Solve `A x = rhs` using the LU factor and row permutation written by [`factor_lu_6x6`].
#[must_use]
pub fn solve_lu_6x6(lu: &[f64; 36], pivot: &[usize; 6], rhs: &[f64; 6]) -> [f64; 6] {
    let mut y = [0.0; 6];
    for row in 0..6 {
        let mut sum = rhs[pivot[row]];
        for col in 0..row {
            sum -= lu[6 * row + col] * y[col];
        }
        y[row] = sum;
    }
    let mut x = [0.0; 6];
    for row in (0..6).rev() {
        let mut sum = y[row];
        for col in (row + 1)..6 {
            sum -= lu[6 * row + col] * x[col];
        }
        x[row] = sum / lu[6 * row + row];
    }
    x
}

/// Multiply a row-major 6×6 matrix by a 6-element vector.
#[must_use]
pub fn mul_6x6_vec(a: &[f64; 36], x: &[f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for row in 0..6 {
        let base = 6 * row;
        out[row] = a[base] * x[0]
            + a[base + 1] * x[1]
            + a[base + 2] * x[2]
            + a[base + 3] * x[3]
            + a[base + 4] * x[4]
            + a[base + 5] * x[5];
    }
    out
}

/// Safe pointer-and-capacity fingerprint of all heap buffers owned by a
/// [`DiscreteMetricWorkspace`]. Equality across warm steps proves zero heap
/// reallocations occurred inside the workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceAllocationSnapshot {
    /// Total allocated byte capacity summed over every owned `Vec`.
    pub total_capacity_bytes: usize,
    /// Deterministic FNV-1a digest of `(ptr, capacity)` pairs for every owned `Vec`.
    pub fingerprint: u64,
}

/// Borrowed inputs for one discrete effective-metric forward (or inverse) step.
#[derive(Clone, Copy, Debug)]
pub struct DiscreteMetricInputs<'a> {
    /// Integration time step `h > 0` [s].
    pub timestep: f64,
    /// Integrator mode (`DiscreteMetric` or `ImplicitFast`).
    pub integrator: ArticulatedIntegrator,
    /// External applied generalized forces `τ_applied` (length `nv`).
    /// Ignored by inverse dynamics and compared against `qfrc_inverse` in `fwdinv`.
    pub qfrc_applied: &'a [f64],
    /// Bias forces `C(q, v) v + g(q)` (length `nv`, e.g. RNEA at `qacc = 0`).
    pub qfrc_bias: &'a [f64],
    /// Additional non-linear/explicit passive forces beyond linear `k`, `d` (length `nv`).
    pub qfrc_passive_other: &'a [f64],
    /// Additional feedforward/explicit actuation forces beyond linear `kp`, `kd` (length `nv`).
    pub qfrc_act_other: &'a [f64],
    /// Signed passive joint stiffness `k` (length `nv`; clamped to `max(0, k)` in `Mtilde`).
    pub passive_stiffness: &'a [f64],
    /// Passive spring displacement `q ⊖ q_ref` in tangent space (length `nv`).
    pub passive_displacement: &'a [f64],
    /// Signed passive joint viscous damping `d` (length `nv`; clamped to `max(0, d)` in `Mtilde`).
    pub passive_damping: &'a [f64],
    /// Signed actuator position gain `kp = -∂τ/∂q` (length `nv`; clamped to `max(0, kp)` in `Mtilde`).
    pub act_stiffness: &'a [f64],
    /// Actuator servo error `q ⊖ q_des` in tangent space (length `nv`, so force is `-kp * act_displacement`).
    pub act_displacement: &'a [f64],
    /// Signed actuator velocity gain `kd = -∂τ/∂v` (length `nv`; clamped to `max(0, kd)` in `Mtilde`).
    pub act_damping: &'a [f64],
    /// Optional sparse rank-1 cross-branch tendon / coupled actuator terms.
    pub cross_couplings: &'a [CrossBranchCoupling<'a>],
    /// Optional compliant bilateral/unilateral constraint rows solved inside `Mtilde`.
    pub constraints: &'a [CompliantConstraintRow<'a>],
    /// Optional per-tree awake flags (length `model.tree_count()`); `None` treats all trees awake.
    pub tree_awake: Option<&'a [bool]>,
    /// Enable MuJoCo `refsafe` unilateral anti-rebound clamping (`h² K I <= 1`).
    pub refsafe_enabled: bool,
    /// KKT force residual tolerance for the compliant constraint solver.
    pub constraint_tolerance: f64,
}

/// Exact step-level first-law energy ledger for the discrete effective-metric step.
///
/// Satisfies the algebraic identity
/// `stored_change_j == external_work_j - physical_dissipation_j - numerical_loss_j + energy_residual_j`
/// with `|energy_residual_j| <= 1e-12 J` on well-scaled mechanical systems.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscreteEnergyLedger {
    /// Kinetic energy `0.5 v_tᵀ M(q_t) v_t` before the velocity kick [J].
    pub kinetic_before_j: f64,
    /// Kinetic energy `0.5 v_{t+1}ᵀ M(q_t) v_{t+1}` after the velocity kick [J].
    pub kinetic_after_j: f64,
    /// Cancellation-free kinetic energy increment `0.5 h (v_t + v_{t+1})ᵀ M qacc` [J].
    pub kinetic_change_j: f64,
    /// Potential energy increment of positive passive & passive-coupling springs [J].
    pub spring_passive_change_j: f64,
    /// Potential energy increment of positive actuator & actuation-coupling virtual springs [J].
    pub spring_act_change_j: f64,
    /// Total stored energy change `kinetic_change_j + spring_passive_change_j + spring_act_change_j` [J].
    pub stored_change_j: f64,
    /// Work `h v_{t+1}ᵀ f_ext` from applied, other passive/act, clamped negative gains,
    /// constraints, and `-qfrc_bias` [J].
    pub external_work_j: f64,
    /// Subset of `external_work_j` performed by constraint forces `h v_{t+1}ᵀ qfrc_constraint` [J].
    pub constraint_work_j: f64,
    /// Subset of `external_work_j` from `-h v_{t+1}ᵀ qfrc_bias` [J].
    pub bias_work_j: f64,
    /// Physical viscous damping dissipation `h v_{t+1}ᵀ D₊ v_{t+1} >= 0` [J].
    pub physical_dissipation_j: f64,
    /// Implicit gyroscopic numerical dissipation `h² v_{t+1}ᵀ B_gyro qacc` on standalone free bodies [J].
    pub gyro_numerical_loss_j: f64,
    /// Total discrete numerical dissipation booked into [`Receipt::numerical_loss_j`] [J].
    ///
    /// Positive for energy lost by the integrator; strictly `>= 0` under
    /// [`ArticulatedIntegrator::DiscreteMetric`] on symmetric (non-gyro) steps and
    /// `O(h²)` per step (`O(h)` accumulated over a fixed time horizon).
    pub numerical_loss_j: f64,
    /// First-law closure residual `stored_change_j - (external_work_j - physical_dissipation_j - numerical_loss_j)` [J].
    pub energy_residual_j: f64,
    /// Honest roundoff tolerance for the energy balance [J].
    pub energy_tolerance_j: f64,
}

impl DiscreteEnergyLedger {
    /// Convert this step ledger into a frozen Component v1 [`Receipt`], booking
    /// `numerical_loss_j` honestly without hiding it in `dissipated_j`.
    #[must_use]
    pub fn to_port_receipt(&self, residual: f64, tolerance: f64) -> Receipt {
        Receipt {
            stored_change_j: self.stored_change_j,
            dissipated_j: self.physical_dissipation_j,
            numerical_loss_j: self.numerical_loss_j,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: self.energy_tolerance_j,
            residual,
            tolerance,
        }
    }
}

/// Summary receipt produced by a forward discrete effective-metric step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscreteStepReceipt {
    /// Active integrator lane.
    pub integrator: ArticulatedIntegrator,
    /// Factorization backend used for the symmetric metric solve.
    pub backend: FactorBackend,
    /// Counts of negative stiffness/damping/gain terms clamped to zero in `Mtilde`.
    pub spd_clamps: SpdClampCounts,
    /// Number of decoupled standalone `Free` subtrees solved via local 6×6 unsymmetric LU.
    pub gyro_patches_applied: usize,
    /// Number of unilateral constraint rows clamped by `refsafe` (`h² K I <= 1`).
    pub refsafe_clamped_rows: usize,
    /// Number of constraint rows with nonzero dual force (`|f_i| > 0`).
    pub active_constraints: usize,
    /// Total iterations spent in the compliant constraint solver (`0` when unconstrained).
    pub constraint_iterations: usize,
    /// Final `l_inf` KKT force residual of the constraint solve.
    pub constraint_residual: f64,
    /// Exact step-level first-law energy ledger.
    pub energy: DiscreteEnergyLedger,
    /// Frozen Component v1 port receipt with honest `numerical_loss_j`.
    pub port_receipt: Receipt,
}

/// Caller-owned, zero-warm-allocation workspace for the three-stage discrete
/// effective-metric lifecycle, compliant constraint solve, standalone 6×6 gyro
/// patch, inverse dynamics, `ExplicitLieMidpoint`, and `Rkmk4`.
pub struct DiscreteMetricWorkspace {
    nv: usize,
    nq: usize,
    tree_count: usize,
    max_constraints: usize,
    max_dual_bytes: usize,
    enable_dense_fallback: bool,
    pattern: Arc<TreeSparsityPattern>,
    stage: MetricStage,
    backend: FactorBackend,
    active_integrator: ArticulatedIntegrator,
    active_timestep: f64,
    clamp_counts: SpdClampCounts,
    // Precomputed per-DoF tree ownership & effective awake masks for O(nv_awake) sleep skip.
    dof_tree: Vec<usize>,
    tree_dof_ranges: Option<Vec<TreeDofRange>>,
    island_ws: IslandWorkspace,
    parallel_island_scratch: ParallelIslandScratch,
    tree_eff_awake: Vec<bool>,
    dof_awake: Vec<bool>,
    any_sleeping: bool,
    last_dual_nc: usize,
    // Precomputed standalone Free rigid subtrees & per-step decoupled flags.
    free_subtrees: Vec<StandaloneFreeSubtree>,
    free_decoupled: Vec<bool>,
    free_dof_decoupled: Vec<bool>,
    // Raw symmetric CRBA mass M and modified symmetric tree-sparse metric qH.
    raw_mass: TreeSparseMatrix,
    metric_sparse: TreeSparseMatrix,
    metric_factor: TreeSparseFactor,
    // Optional dense lower-triangular fallback for cross-branch couplings.
    dense_metric: Vec<f64>,
    dense_chol: Vec<f64>,
    // Three-stage effective metric vectors (MuJoCo efm_*).
    efm_ck: Vec<f64>,
    efm_diag: Vec<f64>,
    efm_c: Vec<f64>,
    efm_ca: Vec<f64>,
    // Force & acceleration scratch vectors.
    qfrc_passive: Vec<f64>,
    qfrc_act: Vec<f64>,
    qfrc_smooth: Vec<f64>,
    rhs_eff: Vec<f64>,
    total_rhs: Vec<f64>,
    qacc_smooth: Vec<f64>,
    qacc: Vec<f64>,
    qfrc_constraint: Vec<f64>,
    tmp_vec_a: Vec<f64>,
    tmp_vec_b: Vec<f64>,
    // Active standalone free-body 6x6 blocks (parallel to free_subtrees).
    free_bias_jac: Vec<[f64; 36]>,
    free_mhat: Vec<[f64; 36]>,
    // Compliant constraint dual solver scratch (incremental-Cholesky projected-Newton `fs-solver::box_qp`).
    dual_a: Vec<f64>,
    dual_b: Vec<f64>,
    dual_g: Vec<f64>,
    dual_lo: Vec<f64>,
    dual_hi: Vec<f64>,
    box_qp_ws: BoxQpWorkspace,
    last_box_qp_report: Option<BoxQpReport>,
    dual_w_cols: Vec<f64>,
    dual_force: Vec<f64>,
    dual_r_eff: Vec<f64>,
    dual_refsafe: Vec<RefsafeResult>,
    dual_rhs_col: Vec<f64>,
    // ExplicitLieMidpoint / RKMK4 stage buffers (zero warm heap allocations).
    rk_q_stage: Vec<f64>,
    rk_u_stage: Vec<f64>,
    rk_v_stage: Vec<f64>,
    rk_du: [Vec<f64>; 4],
    rk_dv: [Vec<f64>; 4],
    rk_zero_acc: Vec<f64>,
    rk_zero_wrench: Vec<Wrench>,
    rk_disp_passive: Vec<f64>,
    rk_disp_act: Vec<f64>,
    // Lazily allocated zero-warm-alloc unsymmetric tree-sparse LU scratch (`ImplicitFull`).
    unsym_ws: Option<UnsymImplicitWorkspace>,
    // Reusable zero-warm-alloc primal proximal solver workspace (monolithic + per-island pool).
    primal_ws: PrimalProximalWorkspace,
    primal_sol_tmp: PrimalSolution,
    island_primal_ws: Vec<Mutex<PrimalProximalWorkspace>>,
}

impl DiscreteMetricWorkspace {
    /// Allocate a reusable workspace sized for `model` and up to `max_constraints`
    /// simultaneous compliant constraint rows.
    ///
    /// Dense cross-branch Cholesky buffers are enabled automatically when
    /// `model.dof_count() <= DEFAULT_DENSE_FALLBACK_MAX_DOF`.
    ///
    /// # Errors
    /// Propagates tree-sparsity compilation or standalone-subtree errors.
    pub fn new(
        model: &ArticulatedModel,
        max_constraints: usize,
    ) -> Result<Self, DiscreteMetricError> {
        let enable_dense = model.dof_count() <= DEFAULT_DENSE_FALLBACK_MAX_DOF;
        Self::with_options(model, max_constraints, enable_dense)
    }

    /// Allocate a reusable workspace with explicit control over whether dense
    /// cross-branch Cholesky scratch (`2 * nv²` floats) is pre-allocated.
    ///
    /// # Errors
    /// Propagates tree-sparsity compilation or standalone-subtree errors.
    pub fn with_options(
        model: &ArticulatedModel,
        max_constraints: usize,
        enable_dense_fallback: bool,
    ) -> Result<Self, DiscreteMetricError> {
        Self::with_budget(
            model,
            max_constraints,
            DEFAULT_MAX_DUAL_MATRIX_BYTES,
            enable_dense_fallback,
        )
    }

    /// Allocate a reusable workspace with an explicit byte budget on the two
    /// dense `max_constraints × max_constraints` dual scratch matrices
    /// (`2 * max_constraints² * sizeof(f64) <= max_dual_bytes`), using checked
    /// arithmetic so oversized row requests fail closed with
    /// [`DiscreteMetricError::CapacityExceeded`] before allocating.
    ///
    /// # Errors
    /// Returns [`DiscreteMetricError::CapacityExceeded`] when `max_constraints`
    /// or `nv` overflows `usize` or exceeds `max_dual_bytes`, or propagates
    /// tree-sparsity compilation errors.
    pub fn with_budget(
        model: &ArticulatedModel,
        max_constraints: usize,
        max_dual_bytes: usize,
        enable_dense_fallback: bool,
    ) -> Result<Self, DiscreteMetricError> {
        let nv = model.dof_count();
        let nq = model.qpos_count();
        let tree_count = model.tree_count();
        let max_entries = nv.checked_mul(nv).map_or(usize::MAX, |v| v.max(1));
        let pattern = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;

        let mut free_subtrees = Vec::new();
        discover_standalone_free_subtrees(model, &mut free_subtrees)?;
        let nfree = free_subtrees.len();

        let dense_len = if enable_dense_fallback {
            nv.checked_mul(nv)
                .ok_or(DiscreteMetricError::CapacityExceeded {
                    field: "dense_metric",
                    required: usize::MAX,
                    capacity: usize::MAX,
                })?
        } else {
            0
        };
        let dual_cap_rows = max_dual_rows_for_bytes(max_dual_bytes);
        let dual_mat_len = checked_dual_matrix_len(max_constraints, max_dual_bytes, dual_cap_rows)?;
        let dual_w_len =
            max_constraints
                .checked_mul(nv)
                .ok_or(DiscreteMetricError::CapacityExceeded {
                    field: "dual_w_cols",
                    required: max_constraints,
                    capacity: dual_cap_rows,
                })?;

        let mut dof_tree = vec![0usize; nv];
        let mut per_tree_dofs: Vec<Vec<usize>> = vec![Vec::new(); tree_count];
        for (link_idx, link) in model.links().iter().enumerate() {
            if let (Some(va), Some(tid)) = (model.dof_index(link_idx), model.tree_id(link_idx)) {
                for slot in va..va + link.joint().dof_count() {
                    dof_tree[slot] = tid;
                    per_tree_dofs[tid].push(slot);
                }
            }
        }
        let mut ranges = Vec::with_capacity(tree_count);
        let mut contiguous = true;
        for dofs in &per_tree_dofs {
            if dofs.is_empty() {
                ranges.push(TreeDofRange::new(0, 0));
            } else {
                let first = dofs[0];
                let expected_end = first + dofs.len();
                if dofs.iter().enumerate().all(|(k, &d)| d == first + k) && expected_end <= nv {
                    ranges.push(TreeDofRange::new(first, dofs.len()));
                } else {
                    contiguous = false;
                    break;
                }
            }
        }
        let tree_dof_ranges = contiguous.then_some(ranges);
        let island_ws = IslandWorkspace::with_capacity(tree_count, nv, max_constraints);
        let parallel_island_scratch = ParallelIslandScratch::new();

        let default_refsafe = RefsafeResult {
            stiffness_eff: 0.0,
            damping_eff: 0.0,
            factor: 1.0,
            factor_unclamped: 1.0,
            resistance_eff: 0.0,
            clamped: false,
            unclamped_restitution: 0.0,
            effective_restitution: 0.0,
        };
        let zero_wrench = Wrench::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0));

        Ok(Self {
            nv,
            nq,
            tree_count,
            max_constraints,
            max_dual_bytes,
            enable_dense_fallback,
            raw_mass: TreeSparseMatrix::new(&pattern),
            metric_sparse: TreeSparseMatrix::new(&pattern),
            metric_factor: TreeSparseFactor::new(&pattern),
            pattern,
            stage: MetricStage::Idle,
            backend: FactorBackend::None,
            active_integrator: ArticulatedIntegrator::DiscreteMetric,
            active_timestep: 0.0,
            clamp_counts: SpdClampCounts::default(),
            dof_tree,
            tree_dof_ranges,
            island_ws,
            parallel_island_scratch,
            tree_eff_awake: vec![true; tree_count],
            dof_awake: vec![true; nv],
            any_sleeping: false,
            last_dual_nc: 0,
            free_subtrees,
            free_decoupled: vec![false; nfree],
            free_dof_decoupled: vec![false; nv],
            dense_metric: vec![0.0; dense_len],
            dense_chol: vec![0.0; dense_len],
            efm_ck: vec![0.0; nv],
            efm_diag: vec![0.0; nv],
            efm_c: vec![0.0; nv],
            efm_ca: vec![0.0; nv],
            qfrc_passive: vec![0.0; nv],
            qfrc_act: vec![0.0; nv],
            qfrc_smooth: vec![0.0; nv],
            rhs_eff: vec![0.0; nv],
            total_rhs: vec![0.0; nv],
            qacc_smooth: vec![0.0; nv],
            qacc: vec![0.0; nv],
            qfrc_constraint: vec![0.0; nv],
            tmp_vec_a: vec![0.0; nv],
            tmp_vec_b: vec![0.0; nv],
            free_bias_jac: vec![[0.0; 36]; nfree],
            free_mhat: vec![[0.0; 36]; nfree],
            dual_a: vec![0.0; dual_mat_len],
            dual_b: vec![0.0; max_constraints],
            dual_g: vec![0.0; max_constraints],
            dual_lo: vec![0.0; max_constraints],
            dual_hi: vec![0.0; max_constraints],
            box_qp_ws: BoxQpWorkspace::new(max_constraints),
            last_box_qp_report: None,
            dual_w_cols: vec![0.0; dual_w_len],
            dual_force: vec![0.0; max_constraints],
            dual_r_eff: vec![0.0; max_constraints],
            dual_refsafe: vec![default_refsafe; max_constraints],
            dual_rhs_col: vec![0.0; nv],
            rk_q_stage: vec![0.0; nq],
            rk_u_stage: vec![0.0; nv],
            rk_v_stage: vec![0.0; nv],
            rk_du: [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]],
            rk_dv: [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]],
            rk_zero_acc: vec![0.0; nv],
            rk_zero_wrench: vec![zero_wrench; model.link_count()],
            rk_disp_passive: vec![0.0; nv],
            rk_disp_act: vec![0.0; nv],
            unsym_ws: None,
            primal_ws: PrimalProximalWorkspace::with_capacity(nv, max_constraints.min(256)),
            primal_sol_tmp: PrimalSolution::default(),
            island_primal_ws: Vec::new(),
        })
    }

    /// Zero cached velocity-dependent / warmstart accelerations (`qacc`, `qacc_smooth`,
    /// `qfrc_constraint`, `rhs_eff`) for DoFs belonging to a tree that just transitioned
    /// into the sleeping state (MuJoCo `b97209e` post-sleep zeroing).
    pub fn zero_sleeping_dof_caches(&mut self, dofs: &[usize]) {
        for &d in dofs {
            if d < self.nv {
                self.qacc[d] = 0.0;
                self.qacc_smooth[d] = 0.0;
                self.qfrc_constraint[d] = 0.0;
                self.rhs_eff[d] = 0.0;
            }
        }
    }

    /// Recompute cached composite standalone-`Free` subtree inertias after runtime
    /// body mass or inertia mutations (`set_const(FIXED)`).
    pub fn refresh_inertial_caches(
        &mut self,
        model: &ArticulatedModel,
    ) -> Result<(), DiscreteMetricError> {
        if model.dof_count() != self.nv || model.qpos_count() != self.nq {
            return Err(DiscreteMetricError::LengthMismatch {
                field: "model.dof_count",
                expected: self.nv,
                actual: model.dof_count(),
            });
        }
        discover_standalone_free_subtrees(model, &mut self.free_subtrees)?;
        let nfree = self.free_subtrees.len();
        self.free_decoupled.resize(nfree, false);
        self.free_bias_jac.resize(nfree, [0.0; 36]);
        self.free_mhat.resize(nfree, [0.0; 36]);
        Ok(())
    }

    /// Number of velocity DoFs (`nv`) this workspace was built for.
    #[must_use]
    pub const fn dof_count(&self) -> usize {
        self.nv
    }

    /// Clear cached warmstart multipliers so the next box-QP constraint
    /// solve starts cold from zero.
    pub fn reset_constraint_warmstart(&mut self) {
        self.last_dual_nc = 0;
        self.dual_force.fill(0.0);
        self.last_box_qp_report = None;
    }

    /// Active box-QP multipliers for a checkpoint after a successful step.
    /// The slice length matters: the next solve reuses the multipliers only
    /// when its constraint count matches. An empty slice means a cold start.
    #[must_use]
    pub fn constraint_warmstart(&self) -> &[f64] {
        &self.dual_force[..self.last_dual_nc]
    }

    /// Restore [`Self::constraint_warmstart`] between steps of the same model
    /// with the same row ordering. The next solve applies its own force bounds.
    /// This restores the iterate, without fabricating a solve report.
    ///
    /// # Errors
    /// Oversized or non-finite input leaves the previous iterate and report intact.
    pub fn restore_constraint_warmstart(
        &mut self,
        forces: &[f64],
    ) -> Result<(), DiscreteMetricError> {
        if forces.len() > self.max_constraints {
            return Err(DiscreteMetricError::CapacityExceeded {
                field: "constraint_warmstart",
                required: forces.len(),
                capacity: self.max_constraints,
            });
        }
        check_slice_finite("constraint_warmstart", forces)?;
        self.reset_constraint_warmstart();
        self.dual_force[..forces.len()].copy_from_slice(forces);
        self.last_dual_nc = forces.len();
        Ok(())
    }

    /// Diagnostic report from the most recent `fs_solver::box_qp::solve_box_qp`
    /// compliant constraint solve (`None` if the last step was unconstrained,
    /// used the coupled primal lane, or had its warmstart reset).
    #[must_use]
    pub const fn last_box_qp_report(&self) -> Option<BoxQpReport> {
        self.last_box_qp_report
    }

    /// Seed the box-QP warmstart iterate (`dual_force`) from serialized
    /// constraint multiplier values for `rows`, clamping into `[force_lower, force_upper]`
    /// and never clamping infinite bounds so `propose` stays retry-pure.
    pub(crate) fn seed_constraint_warmstart_from_slice(
        &mut self,
        values: &[f64],
        rows: &[CompliantConstraintRow<'_>],
    ) {
        let nc = rows.len();
        if nc == 0 || nc > self.max_constraints || values.len() < nc {
            self.reset_constraint_warmstart();
            return;
        }
        self.dual_force.fill(0.0);
        for ((dst, &val), row) in self.dual_force[..nc]
            .iter_mut()
            .zip(&values[..nc])
            .zip(rows)
        {
            let clamped = if val.is_finite() {
                val.clamp(row.force_lower, row.force_upper)
            } else {
                0.0_f64.clamp(row.force_lower, row.force_upper)
            };
            *dst = if clamped == 0.0 { 0.0 } else { clamped };
        }
        self.last_dual_nc = nc;
    }

    /// Export solved constraint multipliers (`dual_force`) from the most recent
    /// box-QP constraint solve into `out`, canonicalizing `-0.0` to `0.0`.
    pub(crate) fn export_constraint_warmstart_to_slice(&self, out: &mut [f64]) {
        out.fill(0.0);
        for (dst, &src) in out.iter_mut().zip(self.constraint_warmstart()) {
            *dst = if src == 0.0 { 0.0 } else { src };
        }
    }

    /// Grow dual constraint scratch buffers by doubling when `required` exceeds
    /// the current capacity, up to `max_rows` and this workspace's byte budget.
    ///
    /// Returns `Ok(false)` without allocating when `required <= max_constraints`,
    /// keeping steady-state steps strictly zero-allocation.
    ///
    /// # Errors
    /// Returns [`DiscreteMetricError::CapacityExceeded`] when `required` exceeds
    /// `max_rows` or the workspace `max_dual_bytes` budget.
    pub fn ensure_constraint_capacity(
        &mut self,
        required: usize,
        max_rows: usize,
    ) -> Result<bool, DiscreteMetricError> {
        if required <= self.max_constraints {
            return Ok(false);
        }
        let budget_rows = max_dual_rows_for_bytes(self.max_dual_bytes);
        let hard_cap = max_rows.min(budget_rows);
        if required > hard_cap {
            return Err(DiscreteMetricError::CapacityExceeded {
                field: "constraints",
                required,
                capacity: hard_cap,
            });
        }
        let mut new_cap = self.max_constraints.max(64).min(hard_cap);
        while new_cap < required {
            new_cap = new_cap.saturating_mul(2).min(hard_cap);
        }
        let dual_mat_len = checked_dual_matrix_len(new_cap, self.max_dual_bytes, budget_rows)?;
        let dual_w_len =
            new_cap
                .checked_mul(self.nv)
                .ok_or(DiscreteMetricError::CapacityExceeded {
                    field: "dual_w_cols",
                    required: new_cap,
                    capacity: hard_cap,
                })?;
        let default_refsafe = RefsafeResult {
            stiffness_eff: 0.0,
            damping_eff: 0.0,
            factor: 1.0,
            factor_unclamped: 1.0,
            resistance_eff: 0.0,
            clamped: false,
            unclamped_restitution: 0.0,
            effective_restitution: 0.0,
        };
        self.dual_a.resize(dual_mat_len, 0.0);
        self.dual_b.resize(new_cap, 0.0);
        self.dual_g.resize(new_cap, 0.0);
        self.dual_lo.resize(new_cap, 0.0);
        self.dual_hi.resize(new_cap, 0.0);
        self.box_qp_ws.ensure_capacity(new_cap);
        self.dual_w_cols.resize(dual_w_len, 0.0);
        self.dual_force.resize(new_cap, 0.0);
        self.dual_r_eff.resize(new_cap, 0.0);
        self.dual_refsafe.resize(new_cap, default_refsafe);
        self.max_constraints = new_cap;
        self.last_dual_nc = 0;
        self.last_box_qp_report = None;
        Ok(true)
    }

    /// Compute effective per-tree and per-DoF awake masks, automatically keeping
    /// any tree awake if a nonzero `cross_coupling` or `constraint` row touches it.
    fn refresh_awake_masks(
        &mut self,
        tree_awake: Option<&[bool]>,
        cross_couplings: &[CrossBranchCoupling<'_>],
        constraints: &[CompliantConstraintRow<'_>],
    ) {
        let Some(flags) = tree_awake else {
            self.tree_eff_awake.fill(true);
            self.dof_awake.fill(true);
            self.any_sleeping = false;
            return;
        };
        if flags.iter().all(|&a| a) {
            self.tree_eff_awake.fill(true);
            self.dof_awake.fill(true);
            self.any_sleeping = false;
            return;
        }
        self.tree_eff_awake.copy_from_slice(flags);
        for coupling in cross_couplings {
            for (&dof, &jac) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                if jac != 0.0 && dof < self.nv {
                    self.tree_eff_awake[self.dof_tree[dof]] = true;
                }
            }
        }
        for row in constraints {
            for (&dof, &jac) in row.dof_indices.iter().zip(row.jacobian) {
                if jac != 0.0 && dof < self.nv {
                    self.tree_eff_awake[self.dof_tree[dof]] = true;
                }
            }
        }
        let mut any_sleep = false;
        for d in 0..self.nv {
            let awake = self.tree_eff_awake[self.dof_tree[d]];
            self.dof_awake[d] = awake;
            if !awake {
                any_sleep = true;
            }
        }
        self.any_sleeping = any_sleep;
    }

    /// Number of position coordinates (`nq`) this workspace was built for.
    #[must_use]
    pub const fn qpos_count(&self) -> usize {
        self.nq
    }

    /// Maximum supported compliant constraint rows without reallocation.
    #[must_use]
    pub const fn max_constraints(&self) -> usize {
        self.max_constraints
    }

    /// Current stage in the three-stage metric lifecycle.
    #[must_use]
    pub const fn stage(&self) -> MetricStage {
        self.stage
    }

    /// Active symmetric factorization backend.
    #[must_use]
    pub const fn backend(&self) -> FactorBackend {
        self.backend
    }

    /// Active integrator lane from the most recent [`Self::stage_position`].
    #[must_use]
    pub const fn active_integrator(&self) -> ArticulatedIntegrator {
        self.active_integrator
    }

    /// Active time step from the most recent [`Self::stage_position`].
    #[must_use]
    pub const fn active_timestep(&self) -> f64 {
        self.active_timestep
    }

    /// Borrow the compiled immutable lower CSR tree sparsity pattern.
    #[must_use]
    pub fn pattern(&self) -> &Arc<TreeSparsityPattern> {
        &self.pattern
    }

    /// Borrow the precomputed standalone `Free` rigid subtrees.
    #[must_use]
    pub fn standalone_free_subtrees(&self) -> &[StandaloneFreeSubtree] {
        &self.free_subtrees
    }

    /// Borrow per-subtree decoupled gyro flags from the most recent actuation stage.
    #[must_use]
    pub fn free_decoupled_flags(&self) -> &[bool] {
        &self.free_decoupled
    }

    /// Borrow per-DoF awake flags from the most recent actuation stage (`false` = sleeping).
    #[must_use]
    pub fn dof_awake_flags(&self) -> &[bool] {
        &self.dof_awake
    }

    /// Borrow the local 6×6 unsymmetric `Mhat` blocks aligned with [`Self::standalone_free_subtrees`].
    #[must_use]
    pub fn free_mhat_blocks(&self) -> &[[f64; 36]] {
        &self.free_mhat
    }

    /// Borrow the local 6×6 bias velocity Jacobian blocks `∂bias/∂v`.
    #[must_use]
    pub fn free_bias_jacobians(&self) -> &[[f64; 36]] {
        &self.free_bias_jac
    }

    /// Borrow the raw symmetric CRBA mass matrix `M` (populated before actuation stage).
    #[must_use]
    pub fn raw_mass(&self) -> &TreeSparseMatrix {
        &self.raw_mass
    }

    /// Mutably borrow the raw symmetric CRBA mass matrix `M` for `crba_into`.
    pub fn raw_mass_mut(&mut self) -> &mut TreeSparseMatrix {
        &mut self.raw_mass
    }

    /// Borrow the modified symmetric tree-sparse metric `qH`.
    ///
    /// For decoupled standalone `Free` subtrees, `qH` holds the unperturbed raw
    /// symmetric `M` block while the local 6×6 unsymmetric solve uses `free_mhat`.
    #[must_use]
    pub fn metric_sparse(&self) -> &TreeSparseMatrix {
        &self.metric_sparse
    }

    /// Borrow the position-stage diagonal `efm_ck = h max(0, k)`.
    #[must_use]
    pub fn efm_ck(&self) -> &[f64] {
        &self.efm_ck
    }

    /// Borrow the assembled per-DoF diagonal effective metric addition `efm_diag`.
    #[must_use]
    pub fn efm_diag(&self) -> &[f64] {
        &self.efm_diag
    }

    /// Borrow the passive stiffness velocity shift `efm_c = -h K_passive₊ v`.
    #[must_use]
    pub fn efm_c(&self) -> &[f64] {
        &self.efm_c
    }

    /// Borrow the actuation stiffness velocity shift `efm_ca = -h K_act₊ v`.
    #[must_use]
    pub fn efm_ca(&self) -> &[f64] {
        &self.efm_ca
    }

    /// Borrow the last assembled passive force vector `qfrc_passive`.
    #[must_use]
    pub fn qfrc_passive(&self) -> &[f64] {
        &self.qfrc_passive
    }

    /// Borrow the last assembled actuation force vector `qfrc_act`.
    #[must_use]
    pub fn qfrc_act(&self) -> &[f64] {
        &self.qfrc_act
    }

    /// Borrow the last solved discrete generalized acceleration `qacc`.
    #[must_use]
    pub fn qacc(&self) -> &[f64] {
        &self.qacc
    }

    /// Borrow the last unconstrained discrete acceleration `qacc_smooth`.
    #[must_use]
    pub fn qacc_smooth(&self) -> &[f64] {
        &self.qacc_smooth
    }

    /// Borrow the last constraint generalized force `Jᵀ f`.
    #[must_use]
    pub fn qfrc_constraint(&self) -> &[f64] {
        &self.qfrc_constraint
    }

    /// Borrow the first `count` solved compliant dual forces `f`.
    #[must_use]
    pub fn constraint_forces(&self, count: usize) -> &[f64] {
        &self.dual_force[..count.min(self.max_constraints)]
    }

    /// Borrow the first `count` computed `refsafe` descriptors.
    #[must_use]
    pub fn constraint_refsafe(&self, count: usize) -> &[RefsafeResult] {
        &self.dual_refsafe[..count.min(self.max_constraints)]
    }

    /// Negative stiffness/damping/gain clamp counts from the active step.
    #[must_use]
    pub const fn clamp_counts(&self) -> SpdClampCounts {
        self.clamp_counts
    }

    /// Take a safe pointer-and-capacity snapshot of every heap buffer inside
    /// this workspace.
    #[must_use]
    pub fn allocation_snapshot(&self) -> WorkspaceAllocationSnapshot {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut bytes: usize = 0;

        let mix = |acc: &mut u64, total: &mut usize, ptr: usize, cap: usize, elem_size: usize| {
            *total = total.saturating_add(cap.saturating_mul(elem_size));
            for word in [ptr as u64, cap as u64] {
                for byte in word.to_le_bytes() {
                    *acc ^= u64::from(byte);
                    *acc = acc.wrapping_mul(0x0100_0000_01b3);
                }
            }
        };

        mix(
            &mut h,
            &mut bytes,
            self.raw_mass.values().as_ptr() as usize,
            self.raw_mass.values().len(),
            size_of::<f64>(),
        );
        mix(
            &mut h,
            &mut bytes,
            self.metric_sparse.values().as_ptr() as usize,
            self.metric_sparse.values().len(),
            size_of::<f64>(),
        );
        mix(
            &mut h,
            &mut bytes,
            self.free_subtrees.as_ptr() as usize,
            self.free_subtrees.capacity(),
            size_of::<StandaloneFreeSubtree>(),
        );
        mix(
            &mut h,
            &mut bytes,
            self.free_decoupled.as_ptr() as usize,
            self.free_decoupled.capacity(),
            size_of::<bool>(),
        );
        mix(
            &mut h,
            &mut bytes,
            self.free_dof_decoupled.as_ptr() as usize,
            self.free_dof_decoupled.capacity(),
            size_of::<bool>(),
        );
        for vec in [
            &self.dense_metric,
            &self.dense_chol,
            &self.efm_ck,
            &self.efm_diag,
            &self.efm_c,
            &self.efm_ca,
            &self.qfrc_passive,
            &self.qfrc_act,
            &self.qfrc_smooth,
            &self.rhs_eff,
            &self.total_rhs,
            &self.qacc_smooth,
            &self.qacc,
            &self.qfrc_constraint,
            &self.tmp_vec_a,
            &self.tmp_vec_b,
            &self.dual_a,
            &self.dual_b,
            &self.dual_g,
            &self.dual_lo,
            &self.dual_hi,
            &self.dual_w_cols,
            &self.dual_force,
            &self.dual_r_eff,
            &self.dual_rhs_col,
            &self.rk_q_stage,
            &self.rk_u_stage,
            &self.rk_v_stage,
            &self.rk_du[0],
            &self.rk_du[1],
            &self.rk_du[2],
            &self.rk_du[3],
            &self.rk_dv[0],
            &self.rk_dv[1],
            &self.rk_dv[2],
            &self.rk_dv[3],
            &self.rk_zero_acc,
            &self.rk_disp_passive,
            &self.rk_disp_act,
        ] {
            mix(
                &mut h,
                &mut bytes,
                vec.as_ptr() as usize,
                vec.capacity(),
                size_of::<f64>(),
            );
        }
        mix(
            &mut h,
            &mut bytes,
            self.free_bias_jac.as_ptr() as usize,
            self.free_bias_jac.capacity(),
            size_of::<[f64; 36]>(),
        );
        mix(
            &mut h,
            &mut bytes,
            self.free_mhat.as_ptr() as usize,
            self.free_mhat.capacity(),
            size_of::<[f64; 36]>(),
        );
        let bqp_fp = self.box_qp_ws.allocation_fingerprint();
        for pair_idx in 0..8 {
            let elem_size = match pair_idx {
                0..=4 => size_of::<f64>(),
                5 | 6 => size_of::<bool>(),
                _ => size_of::<usize>(),
            };
            mix(
                &mut h,
                &mut bytes,
                bqp_fp[2 * pair_idx],
                bqp_fp[2 * pair_idx + 1],
                elem_size,
            );
        }
        mix(
            &mut h,
            &mut bytes,
            self.dual_refsafe.as_ptr() as usize,
            self.dual_refsafe.capacity(),
            size_of::<RefsafeResult>(),
        );
        mix(
            &mut h,
            &mut bytes,
            self.rk_zero_wrench.as_ptr() as usize,
            self.rk_zero_wrench.capacity(),
            size_of::<Wrench>(),
        );

        WorkspaceAllocationSnapshot {
            total_capacity_bytes: bytes,
            fingerprint: h,
        }
    }

    /// **Stage 1 (Position):** assemble `efm_ck = h * max(0, k)` for passive joint
    /// stiffness (zero under [`ArticulatedIntegrator::ImplicitFast`]) and reset
    /// per-step clamp counters. Zero heap allocations.
    ///
    /// # Errors
    /// Refuses unsupported integrator lanes, non-positive `timestep`, mismatched
    /// lengths, or non-finite stiffness values.
    pub fn stage_position(
        &mut self,
        timestep: f64,
        integrator: ArticulatedIntegrator,
        passive_stiffness: &[f64],
    ) -> Result<(), DiscreteMetricError> {
        self.stage = MetricStage::Idle;
        self.backend = FactorBackend::None;
        if !integrator.uses_effective_metric() {
            return Err(DiscreteMetricError::UnsupportedIntegrator { integrator });
        }
        check_positive_dt(timestep)?;
        check_len_finite("passive_stiffness", passive_stiffness, self.nv)?;

        self.active_timestep = timestep;
        self.active_integrator = integrator;
        self.clamp_counts = SpdClampCounts::default();

        let include_k = integrator.includes_stiffness_metric();
        for i in 0..self.nv {
            let k = passive_stiffness[i];
            if k < 0.0 {
                self.clamp_counts.passive_stiffness += 1;
                self.efm_ck[i] = 0.0;
            } else if include_k {
                self.efm_ck[i] = timestep * k;
            } else {
                self.efm_ck[i] = 0.0;
            }
        }
        self.stage = MetricStage::Position;
        Ok(())
    }

    /// **Stage 2 (Velocity):** assemble passive diagonal `efm_diag = h max(0, d) + h efm_ck`,
    /// compute passive shift `efm_c = -h K_passive₊ v` (including passive cross-branch
    /// couplings), and populate `qfrc_passive` with the full signed linear + explicit forces.
    /// Zero heap allocations.
    ///
    /// # Errors
    /// Refuses out-of-order calls (must follow [`Self::stage_position`]), mismatched
    /// lengths, non-finite inputs, or out-of-range sparse coupling indices.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_velocity(
        &mut self,
        qvel: &[f64],
        passive_stiffness: &[f64],
        passive_displacement: &[f64],
        passive_damping: &[f64],
        qfrc_passive_other: &[f64],
        cross_couplings: &[CrossBranchCoupling<'_>],
    ) -> Result<(), DiscreteMetricError> {
        if self.stage != MetricStage::Position {
            return Err(DiscreteMetricError::InvalidStageOrder {
                expected: "Position",
                actual: self.stage,
            });
        }
        check_len_finite("qvel", qvel, self.nv)?;
        check_len_finite("passive_stiffness", passive_stiffness, self.nv)?;
        check_len_finite("passive_displacement", passive_displacement, self.nv)?;
        check_len_finite("passive_damping", passive_damping, self.nv)?;
        check_len_finite("qfrc_passive_other", qfrc_passive_other, self.nv)?;

        let h = self.active_timestep;
        let include_k = self.active_integrator.includes_stiffness_metric();

        for i in 0..self.nv {
            let d = passive_damping[i];
            let d_pos = if d < 0.0 {
                self.clamp_counts.passive_damping += 1;
                0.0
            } else {
                d
            };
            let ck = self.efm_ck[i];
            self.efm_diag[i] = h * d_pos + h * ck;
            self.efm_c[i] = -ck * qvel[i];
            // Full signed linear spring + damper force on explicit RHS.
            self.qfrc_passive[i] = qfrc_passive_other[i]
                - passive_stiffness[i] * passive_displacement[i]
                - d * qvel[i];
        }

        for coupling in cross_couplings {
            validate_coupling(coupling, self.nv)?;
            if coupling.is_actuation {
                continue;
            }
            let jv = sparse_dot(coupling.dof_indices, coupling.jacobian, qvel);
            let f_scalar = -coupling.stiffness * coupling.displacement - coupling.damping * jv;
            let k_pos = if coupling.stiffness < 0.0 {
                self.clamp_counts.coupling_stiffness += 1;
                0.0
            } else if include_k {
                coupling.stiffness
            } else {
                0.0
            };
            if coupling.damping < 0.0 {
                self.clamp_counts.coupling_damping += 1;
            }
            let shift_scalar = -h * k_pos * jv;
            for (&dof, &jac) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                self.qfrc_passive[dof] += jac * f_scalar;
                self.efm_c[dof] += jac * shift_scalar;
            }
        }

        self.stage = MetricStage::Velocity;
        Ok(())
    }

    /// **Stage 3 (Actuation & optional Factorization):** add clamped positive actuator
    /// gains `gv = max(0, kd)`, `gp = max(0, kp)` (omitting `gp` in `ImplicitFast`),
    /// assemble `efm_ca = -h K_act₊ v`, identify decoupled standalone `Free` subtrees
    /// (resetting their global `qH` block back to raw symmetric `M`), build their local
    /// 6×6 unsymmetric `Mhat = M_6 + diag(efm_diag_6) + h ∂bias/∂v`, and—when `factor`
    /// is `true`—factor the global symmetric metric via [`TreeSparseFactor::factor_into`]
    /// or the dense lower-triangular Cholesky fallback if cross-branch couplings create
    /// fill-in. Zero heap allocations.
    ///
    /// # Errors
    /// Refuses out-of-order calls (must follow [`Self::stage_velocity`]), missing
    /// dense fallback capacity when cross-branch fill-in occurs, invalid quaternions
    /// on standalone free subtrees, or non-positive-definite pivots.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn stage_actuation(
        &mut self,
        qpos: &[f64],
        qvel: &[f64],
        act_stiffness: &[f64],
        act_displacement: &[f64],
        act_damping: &[f64],
        qfrc_act_other: &[f64],
        cross_couplings: &[CrossBranchCoupling<'_>],
        constraints: &[CompliantConstraintRow<'_>],
        tree_awake: Option<&[bool]>,
        tree_count: usize,
        factor: bool,
    ) -> Result<FactorBackend, DiscreteMetricError> {
        if self.stage != MetricStage::Velocity {
            return Err(DiscreteMetricError::InvalidStageOrder {
                expected: "Velocity",
                actual: self.stage,
            });
        }
        check_len_finite("qpos", qpos, self.nq)?;
        check_len_finite("qvel", qvel, self.nv)?;
        check_len_finite("act_stiffness", act_stiffness, self.nv)?;
        check_len_finite("act_displacement", act_displacement, self.nv)?;
        check_len_finite("act_damping", act_damping, self.nv)?;
        check_len_finite("qfrc_act_other", qfrc_act_other, self.nv)?;
        if let Some(awake) = tree_awake {
            if awake.len() != tree_count {
                return Err(DiscreteMetricError::LengthMismatch {
                    field: "tree_awake",
                    expected: tree_count,
                    actual: awake.len(),
                });
            }
            if tree_count != self.tree_count {
                return Err(DiscreteMetricError::LengthMismatch {
                    field: "tree_awake",
                    expected: self.tree_count,
                    actual: tree_count,
                });
            }
        }
        if constraints.len() > self.max_constraints {
            return Err(DiscreteMetricError::CapacityExceeded {
                field: "constraints",
                required: constraints.len(),
                capacity: self.max_constraints,
            });
        }
        for (row_idx, row) in constraints.iter().enumerate() {
            validate_constraint_row(row_idx, row, self.nv)?;
        }
        self.refresh_awake_masks(tree_awake, cross_couplings, constraints);

        let h = self.active_timestep;
        let hh = h * h;
        let include_k = self.active_integrator.includes_stiffness_metric();

        for i in 0..self.nv {
            if !self.dof_awake[i] {
                self.efm_ca[i] = 0.0;
                self.qfrc_act[i] = 0.0;
                continue;
            }
            let kp = act_stiffness[i];
            let kd = act_damping[i];
            let kp_pos = if kp < 0.0 {
                self.clamp_counts.actuation_stiffness += 1;
                0.0
            } else if include_k {
                kp
            } else {
                0.0
            };
            let kd_pos = if kd < 0.0 {
                self.clamp_counts.actuation_damping += 1;
                0.0
            } else {
                kd
            };
            self.efm_diag[i] += h * kd_pos + hh * kp_pos;
            self.efm_ca[i] = -h * kp_pos * qvel[i];
            self.qfrc_act[i] = qfrc_act_other[i] - kp * act_displacement[i] - kd * qvel[i];
        }

        for coupling in cross_couplings {
            validate_coupling(coupling, self.nv)?;
            if !coupling.is_actuation {
                continue;
            }
            let jv = sparse_dot(coupling.dof_indices, coupling.jacobian, qvel);
            let f_scalar = -coupling.stiffness * coupling.displacement - coupling.damping * jv;
            let k_pos = if coupling.stiffness < 0.0 {
                self.clamp_counts.coupling_stiffness += 1;
                0.0
            } else if include_k {
                coupling.stiffness
            } else {
                0.0
            };
            if coupling.damping < 0.0 {
                self.clamp_counts.coupling_damping += 1;
            }
            let shift_scalar = -h * k_pos * jv;
            for (&dof, &jac) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                self.qfrc_act[dof] += jac * f_scalar;
                self.efm_ca[dof] += jac * shift_scalar;
            }
        }

        // Determine decoupled standalone Free subtrees (mirroring mjd_freeGyroJoints):
        // awake, no active cross-branch coupling on its 6 DoFs, and no nonzero constraint entry.
        self.free_dof_decoupled.fill(false);
        for (slot, subtree) in self.free_subtrees.iter().enumerate() {
            let awake = self.tree_eff_awake[subtree.tree_id];
            let adr = subtree.dof_adr;
            let end = adr + 6;
            let mut decoupled = awake;
            if decoupled {
                for coupling in cross_couplings {
                    let w = coupling_metric_weight(coupling, h, include_k);
                    if w == 0.0 {
                        continue;
                    }
                    for (&dof, &jac) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                        if dof >= adr && dof < end && jac != 0.0 {
                            decoupled = false;
                            break;
                        }
                    }
                    if !decoupled {
                        break;
                    }
                }
            }
            if decoupled {
                for row in constraints {
                    for (&dof, &jac) in row.dof_indices.iter().zip(row.jacobian) {
                        if dof >= adr && dof < end && jac != 0.0 {
                            decoupled = false;
                            break;
                        }
                    }
                    if !decoupled {
                        break;
                    }
                }
            }
            self.free_decoupled[slot] = decoupled;
            if decoupled {
                for dof in adr..end {
                    self.free_dof_decoupled[dof] = true;
                }
                let q_slice = &qpos[subtree.qpos_adr + 3..subtree.qpos_adr + 7];
                let rot = So3::try_from_quat(Quat {
                    w: q_slice[0],
                    x: q_slice[1],
                    y: q_slice[2],
                    z: q_slice[3],
                })
                .map_err(|_| {
                    DiscreteMetricError::Articulated(ArticulatedError::InvalidQuaternion {
                        link: subtree.root_link,
                        norm_squared: q_slice[0] * q_slice[0]
                            + q_slice[1] * q_slice[1]
                            + q_slice[2] * q_slice[2]
                            + q_slice[3] * q_slice[3],
                    })
                })?;
                let omega_body = Vec3::new(qvel[adr + 3], qvel[adr + 4], qvel[adr + 5]);
                let bias_jac = free_bias_vel_jacobian_6x6(subtree, rot.matrix(), omega_body);
                let mut m_block = [0.0; 36];
                for r in 0..6 {
                    for c in 0..6 {
                        m_block[6 * r + c] = self.raw_mass.entry(adr + r, adr + c);
                    }
                }
                let d_block: [f64; 6] = core::array::from_fn(|r| self.efm_diag[adr + r]);
                self.free_bias_jac[slot] = bias_jac;
                self.free_mhat[slot] = free_body_mhat_6x6(&m_block, &d_block, &bias_jac, h);
            }
        }

        // Check whether any active coupling introduces fill-in outside the tree CSR pattern.
        let mut needs_dense = false;
        'outer: for coupling in cross_couplings {
            let w = coupling_metric_weight(coupling, h, include_k);
            if w == 0.0 {
                continue;
            }
            let idxs = coupling.dof_indices;
            let vals = coupling.jacobian;
            for a in 0..idxs.len() {
                if vals[a] == 0.0 {
                    continue;
                }
                for b in 0..=a {
                    if vals[b] == 0.0 {
                        continue;
                    }
                    let row = idxs[a].max(idxs[b]);
                    let col = idxs[a].min(idxs[b]);
                    if find_csr_slot(&self.pattern, row, col).is_none() {
                        needs_dense = true;
                        break 'outer;
                    }
                }
            }
        }

        // Always keep `metric_sparse` refreshed when tree-sparse; reset decoupled free
        // blocks back to raw symmetric `M` so global `qH` stays clean and symmetric.
        if !needs_dense {
            let row_adr = self.pattern.row_adr();
            let row_nnz = self.pattern.row_nnz();
            if !self.any_sleeping {
                self.metric_sparse
                    .values_mut()
                    .copy_from_slice(self.raw_mass.values());
            } else {
                let raw_vals = self.raw_mass.values();
                let vals_mut = self.metric_sparse.values_mut();
                for i in 0..self.nv {
                    if self.dof_awake[i] {
                        let start = row_adr[i];
                        let end = start + row_nnz[i];
                        vals_mut[start..end].copy_from_slice(&raw_vals[start..end]);
                    }
                }
            }
            let vals_mut = self.metric_sparse.values_mut();
            for i in 0..self.nv {
                if self.dof_awake[i] && !self.free_dof_decoupled[i] {
                    let diag_slot = row_adr[i] + row_nnz[i] - 1;
                    vals_mut[diag_slot] += self.efm_diag[i];
                }
            }
            for coupling in cross_couplings {
                let w = coupling_metric_weight(coupling, h, include_k);
                if w == 0.0 {
                    continue;
                }
                let idxs = coupling.dof_indices;
                let jvals = coupling.jacobian;
                for a in 0..idxs.len() {
                    let ja = jvals[a];
                    if ja == 0.0 {
                        continue;
                    }
                    for b in 0..idxs.len() {
                        let jb = jvals[b];
                        if jb == 0.0 || idxs[b] > idxs[a] {
                            continue;
                        }
                        if let Some(slot) = find_csr_slot(&self.pattern, idxs[a], idxs[b]) {
                            vals_mut[slot] += w * ja * jb;
                        }
                    }
                }
            }
            if factor {
                if self.any_sleeping {
                    self.metric_factor
                        .factor_into_masked(&self.metric_sparse, &self.dof_awake)?;
                } else {
                    self.metric_factor.factor_into(&self.metric_sparse)?;
                }
                self.backend = FactorBackend::TreeSparseLdlt;
                self.stage = MetricStage::ActuationFactored;
            } else {
                self.backend = FactorBackend::TreeSparseLdlt;
                self.stage = MetricStage::ActuationUnfactored;
            }
        } else {
            if !self.enable_dense_fallback || self.dense_metric.len() < self.nv * self.nv {
                return Err(DiscreteMetricError::CapacityExceeded {
                    field: "dense_metric",
                    required: self.nv * self.nv,
                    capacity: self.dense_metric.len(),
                });
            }
            let nv = self.nv;
            self.dense_metric.fill(0.0);
            let row_adr = self.pattern.row_adr();
            let row_nnz = self.pattern.row_nnz();
            let col_ind = self.pattern.col_ind();
            let raw_vals = self.raw_mass.values();
            for row in 0..nv {
                if self.any_sleeping && !self.dof_awake[row] {
                    self.dense_metric[row * nv + row] = 1.0;
                    continue;
                }
                let start = row_adr[row];
                let end = start + row_nnz[row];
                for slot in start..end {
                    let col = col_ind[slot];
                    let v = raw_vals[slot];
                    self.dense_metric[row * nv + col] = v;
                    self.dense_metric[col * nv + row] = v;
                }
                if !self.free_dof_decoupled[row] {
                    self.dense_metric[row * nv + row] += self.efm_diag[row];
                }
            }
            for coupling in cross_couplings {
                let w = coupling_metric_weight(coupling, h, include_k);
                if w == 0.0 {
                    continue;
                }
                let idxs = coupling.dof_indices;
                let jvals = coupling.jacobian;
                for a in 0..idxs.len() {
                    let ja = jvals[a];
                    if ja == 0.0 {
                        continue;
                    }
                    let ra = idxs[a];
                    for b in 0..idxs.len() {
                        let jb = jvals[b];
                        if jb == 0.0 {
                            continue;
                        }
                        self.dense_metric[ra * nv + idxs[b]] += w * ja * jb;
                    }
                }
            }
            // Keep `metric_sparse` storing raw `M` with symmetric diagonal (decoupled free reset).
            self.metric_sparse
                .values_mut()
                .copy_from_slice(self.raw_mass.values());
            if factor {
                factor_cholesky_dense(nv, &self.dense_metric, &mut self.dense_chol)?;
                self.backend = FactorBackend::DenseCholesky;
                self.stage = MetricStage::ActuationFactored;
            } else {
                self.backend = FactorBackend::DenseCholesky;
                self.stage = MetricStage::ActuationUnfactored;
            }
        }

        Ok(self.backend)
    }

    /// Solve the symmetric effective metric system `Mtilde x = rhs` using the
    /// factor computed during [`Self::stage_actuation`]. Zero heap allocations.
    ///
    /// Note: decoupled standalone `Free` subtrees are solved against their raw
    /// symmetric `M` block here; call [`Self::apply_standalone_free_gyro_into`]
    /// to overwrite those rows with the exact 6×6 unsymmetric gyro solve.
    ///
    /// # Errors
    /// Refuses calls before `stage_actuation(..., factor = true)` or mismatched lengths.
    pub fn solve_symmetric_into(
        &self,
        rhs: &[f64],
        out: &mut [f64],
    ) -> Result<(), DiscreteMetricError> {
        if self.stage != MetricStage::ActuationFactored {
            return Err(DiscreteMetricError::InvalidStageOrder {
                expected: "ActuationFactored",
                actual: self.stage,
            });
        }
        check_len_finite("solve.rhs", rhs, self.nv)?;
        check_len("solve.out", out.len(), self.nv)?;
        match self.backend {
            FactorBackend::TreeSparseLdlt => {
                self.metric_factor.solve_into(rhs, out)?;
                Ok(())
            }
            FactorBackend::DenseCholesky => {
                solve_cholesky_dense(self.nv, &self.dense_chol, rhs, out);
                check_slice_finite("solve.out", out)
            }
            FactorBackend::None => Err(DiscreteMetricError::InvalidStageOrder {
                expected: "ActuationFactored",
                actual: self.stage,
            }),
        }
    }

    /// Multiply the full effective metric (including the exact 6×6 unsymmetric
    /// `Mhat` overwrite on every decoupled standalone `Free` subtree) by `input`
    /// into `output`. Used directly by `inverse_discrete_step`. Zero heap allocations.
    ///
    /// # Errors
    /// Refuses calls before [`Self::stage_actuation`] or mismatched/non-finite slices.
    pub fn mul_effective_metric_into(
        &self,
        input: &[f64],
        output: &mut [f64],
    ) -> Result<(), DiscreteMetricError> {
        if !matches!(
            self.stage,
            MetricStage::ActuationFactored | MetricStage::ActuationUnfactored
        ) {
            return Err(DiscreteMetricError::InvalidStageOrder {
                expected: "ActuationFactored or ActuationUnfactored",
                actual: self.stage,
            });
        }
        check_len_finite("mul_metric.input", input, self.nv)?;
        check_len("mul_metric.output", output.len(), self.nv)?;

        match self.backend {
            FactorBackend::TreeSparseLdlt => {
                self.metric_sparse.mul_vec_into(input, output)?;
            }
            FactorBackend::DenseCholesky => {
                let nv = self.nv;
                for row in 0..nv {
                    let base = row * nv;
                    let mut sum = 0.0;
                    for col in 0..nv {
                        sum += self.dense_metric[base + col] * input[col];
                    }
                    output[row] = sum;
                }
            }
            FactorBackend::None => {
                return Err(DiscreteMetricError::InvalidStageOrder {
                    expected: "ActuationFactored or ActuationUnfactored",
                    actual: self.stage,
                });
            }
        }

        // Overwrite decoupled standalone Free body rows with exact unsymmetric Mhat * qacc_6.
        for (slot, subtree) in self.free_subtrees.iter().enumerate() {
            if !self.free_decoupled[slot] {
                continue;
            }
            let adr = subtree.dof_adr;
            let x6: [f64; 6] = core::array::from_fn(|r| input[adr + r]);
            let y6 = mul_6x6_vec(&self.free_mhat[slot], &x6);
            output[adr..adr + 6].copy_from_slice(&y6);
        }
        check_slice_finite("mul_metric.output", output)
    }

    /// Overwrite the 6 acceleration rows of every decoupled standalone `Free`
    /// subtree via exact partial-pivot 6×6 LU against `Mhat` (MuJoCo `mj_discreteGyro`).
    ///
    /// Returns the number of standalone subtrees patched. Zero heap allocations.
    ///
    /// # Errors
    /// Returns [`DiscreteMetricError::SingularGyroBlock`] if a local 6×6 block
    /// fails partial-pivot LU factorization.
    pub fn apply_standalone_free_gyro_into(
        &self,
        rhs_eff: &[f64],
        qacc: &mut [f64],
    ) -> Result<usize, DiscreteMetricError> {
        check_len_finite("gyro.rhs_eff", rhs_eff, self.nv)?;
        check_len("gyro.qacc", qacc.len(), self.nv)?;
        apply_gyro_patches_raw(
            &self.free_subtrees,
            &self.free_decoupled,
            &self.free_mhat,
            rhs_eff,
            qacc,
        )
    }
}

/// Evaluate compliant constraint dual forces `f_i(qacc)` and accumulated
/// generalized force `qfrc_constraint = Jᵀ f(qacc)` for a supplied acceleration.
///
/// Shared between forward optimality verification and `inverse_discrete_step` so
/// forward and inverse enforce the exact same `refsafe` and box-clamping formulas.
///
/// # Errors
/// Refuses invalid constraint rows, non-positive `R_eff`, or mismatched lengths.
pub fn eval_compliant_constraint_forces_into(
    timestep: f64,
    refsafe_enabled: bool,
    constraints: &[CompliantConstraintRow<'_>],
    qacc: &[f64],
    forces_out: &mut [f64],
    qfrc_constraint_out: &mut [f64],
) -> Result<usize, DiscreteMetricError> {
    check_positive_dt(timestep)?;
    check_slice_finite("eval_constraints.qacc", qacc)?;
    check_len(
        "eval_constraints.forces_out",
        forces_out.len(),
        constraints.len(),
    )?;
    let nv = qfrc_constraint_out.len();
    check_len("eval_constraints.qacc", qacc.len(), nv)?;
    qfrc_constraint_out.fill(0.0);

    let mut active = 0usize;
    for (row_idx, row) in constraints.iter().enumerate() {
        validate_constraint_row(row_idx, row, nv)?;
        let rs = compute_refsafe_factor(RefsafeInput {
            timestep,
            stiffness_k: row.stiffness,
            damping_b: row.damping,
            impedance: row.impedance,
            timeconst: row.timeconst,
            resistance_r: row.resistance,
            min_resistance: row.min_resistance,
            is_unilateral: row.is_unilateral,
            refsafe_enabled,
        })?;
        if !rs.resistance_eff.is_finite() || rs.resistance_eff <= 0.0 {
            return Err(DiscreteMetricError::InvalidConstraint {
                row: row_idx,
                reason: "effective resistance must be strictly positive",
            });
        }
        let jar = sparse_dot(row.dof_indices, row.jacobian, qacc) - row.reference_accel;
        let f_i = (-jar / rs.resistance_eff).clamp(row.force_lower, row.force_upper);
        forces_out[row_idx] = f_i;
        if f_i != 0.0 {
            active += 1;
            for (&dof, &jac) in row.dof_indices.iter().zip(row.jacobian) {
                qfrc_constraint_out[dof] += jac * f_i;
            }
        }
    }
    Ok(active)
}

/// Run the full three-stage discrete effective-metric acceleration solve,
/// compliant constraint dual solve *inside* `Mtilde`, standalone 6×6 free-body
/// gyro overwrite, semi-implicit velocity + Lie-group position update, and exact
/// first-law energy ledger without warm heap allocations.
///
/// Caller must first populate `ws.raw_mass_mut()` using `crba_into(model, qpos, ...)`
/// (or use [`step_discrete_metric_model_into`] to run CRBA automatically).
///
/// # Errors
/// Propagates validation, factorization, gyro LU, constraint convergence, or
/// Lie-group integration errors.
#[allow(clippy::too_many_lines)]
pub fn step_discrete_metric_from_mass_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
) -> Result<DiscreteStepReceipt, DiscreteMetricError> {
    let nv = model.dof_count();
    let nq = model.qpos_count();
    if ws.nv != nv || ws.nq != nq {
        return Err(DiscreteMetricError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    check_len_finite("qpos", qpos, nq)?;
    check_len_finite("qvel", qvel, nv)?;
    check_len_finite("qfrc_applied", inputs.qfrc_applied, nv)?;
    check_len_finite("qfrc_bias", inputs.qfrc_bias, nv)?;
    check_len("qpos_next", qpos_next.len(), nq)?;
    check_len("qvel_next", qvel_next.len(), nv)?;
    if !inputs.constraint_tolerance.is_finite() || inputs.constraint_tolerance <= 0.0 {
        return Err(DiscreteMetricError::InvalidConstraint {
            row: 0,
            reason: "constraint_tolerance must be finite and > 0",
        });
    }

    let h = inputs.timestep;

    // Stage 1: Position.
    ws.stage_position(h, inputs.integrator, inputs.passive_stiffness)?;

    // Stage 2: Velocity.
    ws.stage_velocity(
        qvel,
        inputs.passive_stiffness,
        inputs.passive_displacement,
        inputs.passive_damping,
        inputs.qfrc_passive_other,
        inputs.cross_couplings,
    )?;

    // Stage 3: Actuation + symmetric factorization (decoupled Free blocks held at M).
    let backend = ws.stage_actuation(
        qpos,
        qvel,
        inputs.act_stiffness,
        inputs.act_displacement,
        inputs.act_damping,
        inputs.qfrc_act_other,
        inputs.cross_couplings,
        inputs.constraints,
        inputs.tree_awake,
        model.tree_count(),
        true,
    )?;

    // Assemble smooth generalized force and shifted RHS (sleeping DoFs held at zero).
    for i in 0..nv {
        if !ws.dof_awake[i] {
            ws.qfrc_smooth[i] = 0.0;
            ws.rhs_eff[i] = 0.0;
            continue;
        }
        let smooth =
            inputs.qfrc_applied[i] + ws.qfrc_passive[i] + ws.qfrc_act[i] - inputs.qfrc_bias[i];
        ws.qfrc_smooth[i] = smooth;
        ws.rhs_eff[i] = smooth + ws.efm_c[i] + ws.efm_ca[i];
    }

    // Unconstrained acceleration under symmetric Mtilde (O(nv_awake) when masked).
    let awake_mask = ws.any_sleeping.then_some(ws.dof_awake.as_slice());
    solve_symmetric_borrowed_masked(
        nv,
        ws.backend,
        &ws.metric_factor,
        &ws.dense_chol,
        &ws.rhs_eff,
        awake_mask,
        &mut ws.qacc_smooth,
    )?;

    // Solve compliant constraints inside the effective metric Mtilde.
    let nc = inputs.constraints.len();
    let mut refsafe_clamped_rows = 0usize;
    let mut constraint_iterations = 0usize;
    let mut active_constraints = 0usize;
    let mut constraint_residual = 0.0_f64;

    ws.qfrc_constraint.fill(0.0);
    if nc == 0 {
        ws.last_dual_nc = 0;
        ws.last_box_qp_report = None;
        ws.qacc.copy_from_slice(&ws.qacc_smooth);
    } else {
        for (row_idx, row) in inputs.constraints.iter().enumerate() {
            let rs = compute_refsafe_factor(RefsafeInput {
                timestep: h,
                stiffness_k: row.stiffness,
                damping_b: row.damping,
                impedance: row.impedance,
                timeconst: row.timeconst,
                resistance_r: row.resistance,
                min_resistance: row.min_resistance,
                is_unilateral: row.is_unilateral,
                refsafe_enabled: inputs.refsafe_enabled,
            })?;
            if !rs.resistance_eff.is_finite() || rs.resistance_eff <= 0.0 {
                return Err(DiscreteMetricError::InvalidConstraint {
                    row: row_idx,
                    reason: "effective resistance must be strictly positive",
                });
            }
            if rs.clamped {
                refsafe_clamped_rows += 1;
            }
            ws.dual_refsafe[row_idx] = rs;
            ws.dual_r_eff[row_idx] = rs.resistance_eff;

            // Compute column w_col = Mtilde^{-1} J_row^T.
            ws.dual_rhs_col.fill(0.0);
            for (&dof, &jac) in row.dof_indices.iter().zip(row.jacobian) {
                ws.dual_rhs_col[dof] += jac;
            }
            let col_slice = &mut ws.dual_w_cols[row_idx * nv..(row_idx + 1) * nv];
            solve_symmetric_borrowed_masked(
                nv,
                ws.backend,
                &ws.metric_factor,
                &ws.dense_chol,
                &ws.dual_rhs_col,
                awake_mask,
                col_slice,
            )?;
        }

        // Assemble strictly SPD dual matrix A = J Mtilde^{-1} J^T + diag(R_eff) and b = -(J a0 - aref).
        for i in 0..nc {
            let row_i = &inputs.constraints[i];
            ws.dual_b[i] = -(sparse_dot(row_i.dof_indices, row_i.jacobian, &ws.qacc_smooth)
                - row_i.reference_accel);
            for j in 0..=i {
                let w_j = &ws.dual_w_cols[j * nv..(j + 1) * nv];
                let entry = sparse_dot(row_i.dof_indices, row_i.jacobian, w_j);
                ws.dual_a[i * nc + j] = entry;
                ws.dual_a[j * nc + i] = entry;
            }
            ws.dual_a[i * nc + i] += ws.dual_r_eff[i];
        }

        let warm = nc == ws.last_dual_nc;
        let (iters, rep) = solve_box_qp_spd_bounds(
            nc,
            &ws.dual_a[..nc * nc],
            &ws.dual_b[..nc],
            |i| (inputs.constraints[i].force_lower, inputs.constraints[i].force_upper),
            inputs.constraint_tolerance,
            warm,
            &mut ws.dual_force[..nc],
            &mut ws.dual_g[..nc],
            &mut ws.dual_lo[..nc],
            &mut ws.dual_hi[..nc],
            &mut ws.box_qp_ws,
        )?;
        constraint_iterations = iters;
        ws.last_box_qp_report = Some(rep);
        ws.last_dual_nc = nc;

        for i in 0..nc {
            let f_i = ws.dual_force[i];
            if f_i != 0.0 {
                active_constraints += 1;
                let row_i = &inputs.constraints[i];
                for (&dof, &jac) in row_i.dof_indices.iter().zip(row_i.jacobian) {
                    ws.qfrc_constraint[dof] += jac * f_i;
                }
            }
        }

        // Direct single solve Mtilde * qacc = rhs_eff + J^T f minimizes column-sum roundoff.
        for i in 0..nv {
            ws.total_rhs[i] = if ws.dof_awake[i] {
                ws.rhs_eff[i] + ws.qfrc_constraint[i]
            } else {
                0.0
            };
        }
        solve_symmetric_borrowed_masked(
            nv,
            ws.backend,
            &ws.metric_factor,
            &ws.dense_chol,
            &ws.total_rhs,
            awake_mask,
            &mut ws.qacc,
        )?;

        // Measure exact primal-dual KKT force residual against solved qacc.
        let mut force_scale = 1.0_f64;
        for i in 0..nc {
            let row_i = &inputs.constraints[i];
            let jar =
                sparse_dot(row_i.dof_indices, row_i.jacobian, &ws.qacc) - row_i.reference_accel;
            let f_eval = (-jar / ws.dual_r_eff[i]).clamp(row_i.force_lower, row_i.force_upper);
            force_scale = force_scale.max(ws.dual_force[i].abs()).max(f_eval.abs());
            constraint_residual = constraint_residual.max((ws.dual_force[i] - f_eval).abs());
        }
        let eff_tol = inputs.constraint_tolerance * force_scale;
        if !constraint_residual.is_finite() || constraint_residual > eff_tol {
            return Err(DiscreteMetricError::ConstraintSolverDidNotConverge {
                residual: constraint_residual,
                tolerance: eff_tol,
                iterations: constraint_iterations,
            });
        }
    }

    // Overwrite decoupled standalone Free subtrees with exact 6x6 unsymmetric gyro solve.
    let gyro_patches_applied = apply_gyro_patches_raw(
        &ws.free_subtrees,
        &ws.free_decoupled,
        &ws.free_mhat,
        &ws.rhs_eff,
        &mut ws.qacc,
    )?;

    // Semi-implicit velocity kick and Lie-group configuration update (skip sleeping trees).
    if ws.any_sleeping {
        for i in 0..nv {
            qvel_next[i] = if ws.dof_awake[i] {
                qvel[i] + h * ws.qacc[i]
            } else {
                qvel[i]
            };
        }
        check_slice_finite("qvel_next", qvel_next)?;
        super::integrate_pos_masked_into(model, qpos, qvel_next, h, &ws.tree_eff_awake, qpos_next)?;
    } else {
        for i in 0..nv {
            qvel_next[i] = qvel[i] + h * ws.qacc[i];
        }
        check_slice_finite("qvel_next", qvel_next)?;
        integrate_pos_into(model, qpos, qvel_next, h, qpos_next)?;
    }

    // Exact cancellation-free first-law energy ledger.
    let energy = compute_discrete_energy_ledger(qvel, qvel_next, inputs, ws)?;
    let port_receipt = energy.to_port_receipt(constraint_residual, inputs.constraint_tolerance);

    Ok(DiscreteStepReceipt {
        integrator: inputs.integrator,
        backend,
        spd_clamps: ws.clamp_counts,
        gyro_patches_applied,
        refsafe_clamped_rows,
        active_constraints,
        constraint_iterations,
        constraint_residual,
        energy,
        port_receipt,
    })
}

/// Convenience entry point that populates `ws.raw_mass_mut()` via `crba_into`
/// before calling [`step_discrete_metric_from_mass_into`]. Zero warm heap allocations.
///
/// # Errors
/// Propagates CRBA or discrete-metric errors.
#[allow(clippy::too_many_arguments)]
pub fn step_discrete_metric_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    articulated_ws: &mut ArticulatedWorkspace,
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
) -> Result<DiscreteStepReceipt, DiscreteMetricError> {
    if let Some(flags) = inputs.tree_awake {
        check_len("tree_awake", flags.len(), model.tree_count())?;
        if ws.tree_count != model.tree_count() {
            return Err(DiscreteMetricError::Articulated(
                ArticulatedError::WorkspaceModelMismatch,
            ));
        }
        ws.refresh_awake_masks(Some(flags), inputs.cross_couplings, inputs.constraints);
        super::tree_sparse::crba_into_masked(
            model,
            qpos,
            Some(&ws.tree_eff_awake),
            articulated_ws,
            &mut ws.raw_mass,
        )?;
    } else {
        super::tree_sparse::crba_into(model, qpos, articulated_ws, ws.raw_mass_mut())?;
    }
    step_discrete_metric_from_mass_into(model, qpos, qvel, inputs, ws, qpos_next, qvel_next)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_coupled_cone_metric_unfactored(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    equalities: &[fs_contact::primal_proximal::EqualityRow],
    friction_loss: &[fs_contact::primal_proximal::FrictionLossRow],
    contacts: &[fs_contact::primal_proximal::PrimalContact],
    articulated_ws: &mut ArticulatedWorkspace,
    ws: &mut DiscreteMetricWorkspace,
) -> Result<FactorBackend, DiscreteMetricError> {
    let nv = model.dof_count();
    let nq = model.qpos_count();
    if ws.nv != nv || ws.nq != nq || ws.tree_count != model.tree_count() {
        return Err(DiscreteMetricError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    check_len_finite("qpos", qpos, nq)?;
    check_len_finite("qvel", qvel, nv)?;
    check_len_finite("qfrc_bias", inputs.qfrc_bias, nv)?;
    if let Some(flags) = inputs.tree_awake {
        check_len("tree_awake", flags.len(), model.tree_count())?;
    }

    // Wake any tree touched by a coupled-cone equality, frictionloss, or contact row.
    let effective_tree_awake: Option<Vec<bool>> = inputs.tree_awake.map(|flags| {
        let mut eff = flags.to_vec();
        for coupling in inputs.cross_couplings {
            for (&dof, &jac) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                if jac != 0.0 && dof < nv {
                    eff[ws.dof_tree[dof]] = true;
                }
            }
        }
        let mut wake_row = |row: &[f64]| {
            for (d, &val) in row.iter().enumerate().take(nv) {
                if val != 0.0 {
                    eff[ws.dof_tree[d]] = true;
                }
            }
        };
        for eq in equalities {
            wake_row(&eq.jacobian);
        }
        for fl in friction_loss {
            wake_row(&fl.jacobian);
        }
        for c in contacts {
            let dim = c.dim as usize;
            for r in 0..dim {
                let start = r * nv;
                if start + nv <= c.jacobian.len() {
                    wake_row(&c.jacobian[start..start + nv]);
                }
            }
        }
        eff
    });

    super::tree_sparse::crba_into_masked(
        model,
        qpos,
        effective_tree_awake.as_deref(),
        articulated_ws,
        &mut ws.raw_mass,
    )?;

    let h = inputs.timestep;
    ws.stage_position(h, inputs.integrator, inputs.passive_stiffness)?;
    ws.stage_velocity(
        qvel,
        inputs.passive_stiffness,
        inputs.passive_displacement,
        inputs.passive_damping,
        inputs.qfrc_passive_other,
        inputs.cross_couplings,
    )?;
    let backend = ws.stage_actuation(
        qpos,
        qvel,
        inputs.act_stiffness,
        inputs.act_displacement,
        inputs.act_damping,
        inputs.qfrc_act_other,
        inputs.cross_couplings,
        &[],
        effective_tree_awake.as_deref(),
        model.tree_count(),
        false,
    )?;

    // Disable decoupled standalone Free 6x6 overwrite for any body touched by a constraint row
    // and restore its implicit diagonal addition `efm_diag` into the unfactored metric storage.
    let row_adr = ws.pattern.row_adr();
    let row_nnz = ws.pattern.row_nnz();
    for (slot, subtree) in ws.free_subtrees.iter().enumerate() {
        if !ws.free_decoupled[slot] {
            continue;
        }
        let adr = subtree.dof_adr;
        let end = adr + 6;
        let touched_row =
            |row: &[f64]| row.len() >= end && row[adr..end].iter().any(|&v| v != 0.0);
        let mut touched = equalities.iter().any(|e| touched_row(&e.jacobian))
            || friction_loss.iter().any(|f| touched_row(&f.jacobian));
        if !touched {
            'contact_scan: for c in contacts {
                let dim = c.dim as usize;
                for r in 0..dim {
                    let start = r * nv;
                    if start + nv <= c.jacobian.len()
                        && touched_row(&c.jacobian[start..start + nv])
                    {
                        touched = true;
                        break 'contact_scan;
                    }
                }
            }
        }
        if touched {
            ws.free_decoupled[slot] = false;
            for d in adr..end {
                ws.free_dof_decoupled[d] = false;
                if ws.dof_awake[d] {
                    match backend {
                        FactorBackend::TreeSparseLdlt => {
                            let diag_slot = row_adr[d] + row_nnz[d] - 1;
                            ws.metric_sparse.values_mut()[diag_slot] += ws.efm_diag[d];
                        }
                        FactorBackend::DenseCholesky => {
                            ws.dense_metric[d * nv + d] += ws.efm_diag[d];
                        }
                        FactorBackend::None => {}
                    }
                }
            }
        }
    }

    Ok(backend)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn prepare_coupled_cone_step(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    equalities: &[fs_contact::primal_proximal::EqualityRow],
    friction_loss: &[fs_contact::primal_proximal::FrictionLossRow],
    contacts: &[fs_contact::primal_proximal::PrimalContact],
    articulated_ws: &mut ArticulatedWorkspace,
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
) -> Result<(FactorBackend, Vec<f64>, Vec<f64>), DiscreteMetricError> {
    let nv = model.dof_count();
    let nq = model.qpos_count();
    check_len_finite("qfrc_applied", inputs.qfrc_applied, nv)?;
    check_len("qpos_next", qpos_next.len(), nq)?;
    check_len("qvel_next", qvel_next.len(), nv)?;

    let backend = prepare_coupled_cone_metric_unfactored(
        model,
        qpos,
        qvel,
        inputs,
        equalities,
        friction_loss,
        contacts,
        articulated_ws,
        ws,
    )?;
    let h = inputs.timestep;
    let include_k = inputs.integrator.includes_stiffness_metric();

    for i in 0..nv {
        if !ws.dof_awake[i] {
            ws.qfrc_smooth[i] = 0.0;
            ws.rhs_eff[i] = 0.0;
            continue;
        }
        let smooth =
            inputs.qfrc_applied[i] + ws.qfrc_passive[i] + ws.qfrc_act[i] - inputs.qfrc_bias[i];
        ws.qfrc_smooth[i] = smooth;
        ws.rhs_eff[i] = smooth + ws.efm_c[i] + ws.efm_ca[i];
    }

    // Materialize symmetric M and metric addition S = h*D+ + h^2*K+ (sleeping diagonal = 1).
    let nn = nv
        .checked_mul(nv)
        .ok_or(DiscreteMetricError::CapacityExceeded {
            field: "primal_mass",
            required: usize::MAX,
            capacity: usize::MAX,
        })?;
    let mut mass_dense = vec![0.0_f64; nn];
    let mut add_dense = vec![0.0_f64; nn];
    let row_adr = ws.pattern.row_adr();
    let row_nnz = ws.pattern.row_nnz();
    let col_ind = ws.pattern.col_ind();
    let raw_vals = ws.raw_mass.values();
    for r in 0..nv {
        if !ws.dof_awake[r] {
            mass_dense[r * nv + r] = 1.0;
            continue;
        }
        let start = row_adr[r];
        let end = start + row_nnz[r];
        for slot in start..end {
            let c = col_ind[slot];
            let v = raw_vals[slot];
            mass_dense[r * nv + c] = v;
            mass_dense[c * nv + r] = v;
        }
        if !ws.free_dof_decoupled[r] {
            add_dense[r * nv + r] += ws.efm_diag[r];
        }
    }
    for coupling in inputs.cross_couplings {
        let a_c = coupling.armature.max(0.0);
        let d_pos = coupling.damping.max(0.0);
        let k_pos = if include_k {
            coupling.stiffness.max(0.0)
        } else {
            0.0
        };
        let w_add = h * d_pos + h * h * k_pos;
        if a_c == 0.0 && w_add == 0.0 {
            continue;
        }
        for (&ra, &ja) in coupling.dof_indices.iter().zip(coupling.jacobian) {
            if ja == 0.0 {
                continue;
            }
            for (&rb, &jb) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                if jb != 0.0 {
                    let prod = ja * jb;
                    if a_c != 0.0 {
                        mass_dense[ra * nv + rb] += a_c * prod;
                    }
                    if w_add != 0.0 {
                        add_dense[ra * nv + rb] += w_add * prod;
                    }
                }
            }
        }
    }

    ws.last_dual_nc = 0;
    ws.last_box_qp_report = None;
    Ok((backend, mass_dense, add_dense))
}

#[allow(clippy::too_many_arguments)]
fn finalize_coupled_cone_step(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    backend: FactorBackend,
    sol: &fs_contact::primal_proximal::PrimalSolution,
    constraint_residual: f64,
    constraint_tolerance: f64,
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
) -> Result<DiscreteStepReceipt, DiscreteMetricError> {
    let nv = model.dof_count();
    let h = inputs.timestep;
    for i in 0..nv {
        if ws.dof_awake[i] {
            ws.qacc[i] = sol.qacc[i];
            ws.qfrc_constraint[i] = sol.qfrc_constraint[i];
        } else {
            ws.qacc[i] = 0.0;
            ws.qfrc_constraint[i] = 0.0;
        }
    }
    let gyro_patches_applied = apply_gyro_patches_raw(
        &ws.free_subtrees,
        &ws.free_decoupled,
        &ws.free_mhat,
        &ws.rhs_eff,
        &mut ws.qacc,
    )?;

    if ws.any_sleeping {
        for i in 0..nv {
            qvel_next[i] = if ws.dof_awake[i] {
                qvel[i] + h * ws.qacc[i]
            } else {
                qvel[i]
            };
        }
        check_slice_finite("qvel_next", qvel_next)?;
        super::integrate_pos_masked_into(model, qpos, qvel_next, h, &ws.tree_eff_awake, qpos_next)?;
    } else {
        for i in 0..nv {
            qvel_next[i] = qvel[i] + h * ws.qacc[i];
        }
        check_slice_finite("qvel_next", qvel_next)?;
        integrate_pos_into(model, qpos, qvel_next, h, qpos_next)?;
    }

    let active_constraints = sol
        .efc_state
        .iter()
        .filter(|&&st| st != fs_contact::primal_proximal::ConstraintState::Satisfied)
        .count();
    let energy = compute_discrete_energy_ledger(qvel, qvel_next, inputs, ws)?;
    let port_receipt = energy.to_port_receipt(constraint_residual, constraint_tolerance);
    Ok(DiscreteStepReceipt {
        integrator: inputs.integrator,
        backend,
        spd_clamps: ws.clamp_counts,
        gyro_patches_applied,
        refsafe_clamped_rows: 0,
        active_constraints,
        constraint_iterations: sol.receipt.inner_iterations,
        constraint_residual,
        energy,
        port_receipt,
    })
}

/// Coupled `condim in {1, 3, 4, 6}` discrete effective-metric step backed by
/// [`fs_contact::primal_proximal::solve_primal_proximal`] (`Estimate` authority,
/// associated elliptic or pyramidal friction cones with optional `primalnoslip`).
///
/// Unlike the scalar box-constrained dual path in [`step_discrete_metric_into`],
/// this avoids forming any dense `nc × nc` Delassus matrix and solves normal +
/// tangential/spin/rolling friction cones simultaneously in one pass (no two-pass
/// scalar box-friction approximation).
///
/// # Errors
/// Propagates CRBA, discrete-metric stage validation, or primal-proximal errors.
#[allow(clippy::too_many_arguments)]
pub fn step_discrete_metric_primal_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    equalities: &[fs_contact::primal_proximal::EqualityRow],
    friction_loss: &[fs_contact::primal_proximal::FrictionLossRow],
    contacts: &[fs_contact::primal_proximal::PrimalContact],
    primal_cfg: fs_contact::primal_proximal::PrimalSolverConfig,
    initial_qacc: Option<&[f64]>,
    articulated_ws: &mut ArticulatedWorkspace,
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
) -> Result<(DiscreteStepReceipt, fs_contact::primal_proximal::PrimalSolution), DiscreteMetricError>
{
    let nv = model.dof_count();
    let (backend, mass_dense, add_dense) = prepare_coupled_cone_step(
        model,
        qpos,
        qvel,
        inputs,
        equalities,
        friction_loss,
        contacts,
        articulated_ws,
        ws,
        qpos_next,
        qvel_next,
    )?;
    let problem = fs_contact::primal_proximal::PrimalProblem {
        nv,
        mass_matrix: &mass_dense,
        metric_addition: Some(&add_dense),
        qfrc_smooth: &ws.rhs_eff,
        initial_qacc,
        equalities,
        friction_loss,
        contacts,
    };
    let mut sol = PrimalSolution::default();
    solve_primal_proximal_into(&problem, primal_cfg, &mut ws.primal_ws, &mut sol)
        .map_err(DiscreteMetricError::PrimalSolver)?;
    let constraint_residual = sol
        .receipt
        .final_scaled_gradient
        .max(sol.receipt.max_cone_violation);
    let receipt = finalize_coupled_cone_step(
        model,
        qpos,
        qvel,
        inputs,
        backend,
        &sol,
        constraint_residual,
        primal_cfg.tolerance,
        ws,
        qpos_next,
        qvel_next,
    )?;
    Ok((receipt, sol))
}

/// Coupled `condim in {1, 3, 4, 6}` discrete effective-metric step backed by
/// [`fs_contact::primal_proximal::solve_dual_pgs_nesterov`] (`Estimate` authority,
/// Nesterov-accelerated shuffled dual PGS with O'Donoghue–Candès adaptive gradient
/// restart — non-associated Coulomb friction with zero sliding normal dilation).
///
/// Shares the exact effective metric (`M + h D₊ + h² K₊`), sleep masking, standalone
/// gyroscopic patching, Lie-group integration, and discrete energy ledger with
/// [`step_discrete_metric_primal_into`].
///
/// # Errors
/// Propagates CRBA, discrete-metric stage validation, or dual-PGS errors.
#[allow(clippy::too_many_arguments)]
pub fn step_discrete_metric_dual_pgs_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    equalities: &[fs_contact::primal_proximal::EqualityRow],
    friction_loss: &[fs_contact::primal_proximal::FrictionLossRow],
    contacts: &[fs_contact::primal_proximal::PrimalContact],
    pgs_cfg: PgsNesterovConfig,
    initial_qacc: Option<&[f64]>,
    articulated_ws: &mut ArticulatedWorkspace,
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
) -> Result<
    (
        DiscreteStepReceipt,
        fs_contact::primal_proximal::PrimalSolution,
        PgsNesterovReceipt,
    ),
    DiscreteMetricError,
> {
    step_discrete_metric_dual_pgs_seeded_into(
        model,
        qpos,
        qvel,
        inputs,
        equalities,
        friction_loss,
        contacts,
        pgs_cfg,
        initial_qacc,
        None,
        articulated_ws,
        ws,
        qpos_next,
        qvel_next,
    )
}

/// Coupled `condim in {1, 3, 4, 6}` discrete effective-metric step backed by
/// [`fs_contact::primal_proximal::solve_dual_pgs_nesterov_seeded`] with optional
/// parallel-transported per-contact physical force warmstart seeds (`[f_n, f_t1, f_t2]`
/// in `[N]`).
///
/// # Errors
/// Propagates CRBA, discrete-metric stage validation, or dual-PGS errors.
#[allow(clippy::too_many_arguments)]
pub fn step_discrete_metric_dual_pgs_seeded_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    equalities: &[fs_contact::primal_proximal::EqualityRow],
    friction_loss: &[fs_contact::primal_proximal::FrictionLossRow],
    contacts: &[fs_contact::primal_proximal::PrimalContact],
    pgs_cfg: PgsNesterovConfig,
    initial_qacc: Option<&[f64]>,
    initial_contact_forces: Option<&[Option<[f64; 3]>]>,
    articulated_ws: &mut ArticulatedWorkspace,
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
) -> Result<
    (
        DiscreteStepReceipt,
        fs_contact::primal_proximal::PrimalSolution,
        PgsNesterovReceipt,
    ),
    DiscreteMetricError,
> {
    let nv = model.dof_count();
    let (backend, mass_dense, add_dense) = prepare_coupled_cone_step(
        model,
        qpos,
        qvel,
        inputs,
        equalities,
        friction_loss,
        contacts,
        articulated_ws,
        ws,
        qpos_next,
        qvel_next,
    )?;
    let problem = fs_contact::primal_proximal::PrimalProblem {
        nv,
        mass_matrix: &mass_dense,
        metric_addition: Some(&add_dense),
        qfrc_smooth: &ws.rhs_eff,
        initial_qacc,
        equalities,
        friction_loss,
        contacts,
    };
    let (sol, pgs_receipt) = fs_contact::primal_proximal::solve_dual_pgs_nesterov_seeded(
        &problem,
        pgs_cfg,
        initial_contact_forces,
    )
    .map_err(DiscreteMetricError::PrimalSolver)?;
    let constraint_residual = pgs_receipt
        .final_improvement
        .max(sol.receipt.final_scaled_gradient)
        .max(sol.receipt.max_cone_violation);
    let receipt = finalize_coupled_cone_step(
        model,
        qpos,
        qvel,
        inputs,
        backend,
        &sol,
        constraint_residual,
        pgs_cfg.tolerance,
        ws,
        qpos_next,
        qvel_next,
    )?;
    Ok((receipt, sol, pgs_receipt))
}

/// Solver lane selector for [`step_discrete_metric_coupled_islands_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoupledConeIslandSolver {
    /// Coupled primal proximal Newton / CG solver (`fs_contact::primal_proximal::solve_primal_proximal`).
    Primal(fs_contact::primal_proximal::PrimalSolverConfig),
    /// Coupled non-associated Nesterov-shuffled dual PGS (`solve_dual_pgs_nesterov_seeded`).
    DualPgs(PgsNesterovConfig),
}

/// Telemetry receipt returned by [`step_discrete_metric_coupled_islands_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoupledIslandStepReceipt {
    /// Number of discovered constrained/coupled islands dispatched (`0` when fully unconstrained).
    pub island_count: usize,
    /// Worker threads used by [`dispatch_islands_parallel`] (`1` for sequential/monolithic).
    pub threads_used: usize,
    /// Number of unconstrained awake trees solved directly without entering the constraint solver.
    pub unconstrained_awake_trees: usize,
    /// Number of constrained islands where MuJoCo H3 `can_skip_qacc_smooth` fired.
    pub qacc_smooth_skipped_islands: usize,
    /// Representative `can_skip_qacc_smooth` audit verdict for the step.
    pub skip_reason: QaccSmoothSkipReason,
    /// Active 3-mode `mj_effSkipQaccSmooth` (`64e3f33`) execution mode for the step.
    pub skip_mode: QaccSmoothSkipMode,
}

impl Default for CoupledIslandStepReceipt {
    fn default() -> Self {
        Self {
            island_count: 0,
            threads_used: 1,
            unconstrained_awake_trees: 0,
            qacc_smooth_skipped_islands: 0,
            skip_reason: QaccSmoothSkipReason::WarmstartUnavailable,
            skip_mode: QaccSmoothSkipMode::Full,
        }
    }
}

fn collect_row_awake_trees(
    row: &[f64],
    dof_tree: &[usize],
    dof_awake: &[bool],
    out: &mut Vec<i32>,
) {
    out.clear();
    for (col, &val) in row.iter().enumerate() {
        if val != 0.0 && dof_awake[col] {
            let t = dof_tree[col] as i32;
            if let Err(pos) = out.binary_search(&t) {
                out.insert(pos, t);
            }
        }
    }
}

/// Coupled `condim in {1, 3, 4, 6}` discrete effective-metric step with automatic
/// canonical-root DSU constraint-island decomposition ([`IslandWorkspace`]),
/// deterministic parallel per-island dispatch ([`dispatch_islands_parallel`],
/// 0-ULP bit-identical across `1..=8` threads), direct unconstrained-tree solves,
/// and MuJoCo H3 `can_skip_qacc_smooth` gating.
///
/// When `enable_island_decomposition` is `false`, when all awake trees fall into
/// a single covering island, or when trees have interleaved DOF ranges, executes
/// cleanly on the zero-overhead monolithic path.
///
/// # Errors
/// Propagates CRBA, discrete-metric stage validation, cancellation, or constraint-solver errors.
#[allow(clippy::too_many_arguments)]
pub fn step_discrete_metric_coupled_islands_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    equalities: &[fs_contact::primal_proximal::EqualityRow],
    friction_loss: &[fs_contact::primal_proximal::FrictionLossRow],
    contacts: &[fs_contact::primal_proximal::PrimalContact],
    solver: CoupledConeIslandSolver,
    initial_qacc: Option<&[f64]>,
    initial_contact_forces: Option<&[Option<[f64; 3]>]>,
    enable_island_decomposition: bool,
    island_cfg: ParallelIslandConfig,
    enable_skip_qacc_smooth: bool,
    cx: &Cx<'_>,
    articulated_ws: &mut ArticulatedWorkspace,
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
) -> Result<
    (
        DiscreteStepReceipt,
        fs_contact::primal_proximal::PrimalSolution,
        Option<PgsNesterovReceipt>,
        CoupledIslandStepReceipt,
    ),
    DiscreteMetricError,
> {
    use fs_contact::primal_proximal::{
        ConstraintState, EqualityRow, FrictionLossRow, PrimalContact, PrimalProblem,
        PrimalProximalError, PrimalProximalReceipt, PrimalSolution, PrimalSolverConfig,
        PrimalSolverMode, solve_dual_pgs_nesterov_seeded,
    };

    let nv = model.dof_count();
    let (backend, mass_dense, add_dense) = prepare_coupled_cone_step(
        model,
        qpos,
        qvel,
        inputs,
        equalities,
        friction_loss,
        contacts,
        articulated_ws,
        ws,
        qpos_next,
        qvel_next,
    )?;

    if let Some(q0) = initial_qacc {
        if q0.len() != nv {
            return Err(DiscreteMetricError::LengthMismatch {
                field: "initial_qacc",
                expected: nv,
                actual: q0.len(),
            });
        }
        check_slice_finite("initial_qacc", q0)?;
    }
    if let Some(seeds) = initial_contact_forces {
        if seeds.len() > contacts.len() {
            return Err(DiscreteMetricError::LengthMismatch {
                field: "initial_contact_forces",
                expected: contacts.len(),
                actual: seeds.len(),
            });
        }
    }

    let ne = equalities.len();
    let nf = friction_loss.len();
    let nc = contacts.len();
    let total_items = ne + nf + nc;
    let include_k = inputs.integrator.includes_stiffness_metric();
    let h = inputs.timestep;
    let nv_awake_global = ws.dof_awake.iter().filter(|&&a| a).count();

    let solver_flavor = match solver {
        CoupledConeIslandSolver::Primal(cfg) => match cfg.mode {
            PrimalSolverMode::Newton => PrimalSolveFlavor::Newton,
            PrimalSolverMode::ConjugateGradient => PrimalSolveFlavor::ConjugateGradient,
        },
        CoupledConeIslandSolver::DualPgs(_) => PrimalSolveFlavor::Dual,
    };
    let solver_max_iter = match solver {
        CoupledConeIslandSolver::Primal(cfg) => cfg.max_iterations,
        CoupledConeIslandSolver::DualPgs(cfg) => cfg.max_iterations,
    };
    let solver_tol = match solver {
        CoupledConeIslandSolver::Primal(cfg) => cfg.tolerance,
        CoupledConeIslandSolver::DualPgs(cfg) => cfg.tolerance,
    };

    // Helper: run monolithic global solve with H3 skip-qacc-smooth check.
    let run_monolithic = |ws: &mut DiscreteMetricWorkspace,
                          qpos_next: &mut [f64],
                          qvel_next: &mut [f64],
                          island_count_hint: usize|
     -> Result<
        (
            DiscreteStepReceipt,
            PrimalSolution,
            Option<PgsNesterovReceipt>,
            CoupledIslandStepReceipt,
        ),
        DiscreteMetricError,
    > {
        let skip_reason = can_skip_qacc_smooth(&QaccSmoothSkipQuery {
            effective_metric_active: include_k,
            solver: solver_flavor,
            warmstart_enabled: enable_skip_qacc_smooth,
            has_warmstart_vector: initial_qacc.is_some(),
            ipc_enabled: false,
            max_iterations: solver_max_iter,
            num_constraints: total_items,
            dual_noslip_enabled: matches!(
                solver,
                CoupledConeIslandSolver::DualPgs(c) if c.noslip_iterations > 0
            ),
            flex_bodies: &[],
            nv_total: nv,
            nv_awake: nv_awake_global,
            sleep_enabled: ws.any_sleeping,
            island_dof_count: nv_awake_global,
            island_constraint_counts: &[],
            cg_monolithic: true,
        });
        let problem = PrimalProblem {
            nv,
            mass_matrix: &mass_dense,
            metric_addition: Some(&add_dense),
            qfrc_smooth: &ws.rhs_eff,
            initial_qacc,
            equalities,
            friction_loss,
            contacts,
        };
        let (sol, pgs_opt, constraint_residual) = match solver {
            CoupledConeIslandSolver::Primal(mut cfg) => {
                cfg.skip_qacc_smooth = cfg.skip_qacc_smooth || skip_reason.is_eligible();
                let mut sol = PrimalSolution::default();
                solve_primal_proximal_into(&problem, cfg, &mut ws.primal_ws, &mut sol)
                    .map_err(DiscreteMetricError::PrimalSolver)?;
                let res = sol
                    .receipt
                    .final_scaled_gradient
                    .max(sol.receipt.max_cone_violation);
                (sol, None, res)
            }
            CoupledConeIslandSolver::DualPgs(cfg) => {
                let (sol, pgs_rec) =
                    solve_dual_pgs_nesterov_seeded(&problem, cfg, initial_contact_forces)
                        .map_err(DiscreteMetricError::PrimalSolver)?;
                let res = pgs_rec
                    .final_improvement
                    .max(sol.receipt.final_scaled_gradient)
                    .max(sol.receipt.max_cone_violation);
                (sol, Some(pgs_rec), res)
            }
        };
        let island_rec = CoupledIslandStepReceipt {
            island_count: island_count_hint,
            threads_used: 1,
            unconstrained_awake_trees: 0,
            qacc_smooth_skipped_islands: usize::from(sol.receipt.qacc_smooth_skipped),
            skip_reason,
            skip_mode: if sol.receipt.qacc_smooth_skipped {
                QaccSmoothSkipMode::SkipAll
            } else {
                QaccSmoothSkipMode::Full
            },
        };
        let receipt = finalize_coupled_cone_step(
            model,
            qpos,
            qvel,
            inputs,
            backend,
            &sol,
            constraint_residual,
            solver_tol,
            ws,
            qpos_next,
            qvel_next,
        )?;
        Ok((receipt, sol, pgs_opt, island_rec))
    };

    let Some(ranges) = ws.tree_dof_ranges.clone() else {
        return run_monolithic(ws, qpos_next, qvel_next, usize::from(total_items > 0));
    };
    if !enable_island_decomposition || total_items == 0 || ws.tree_count <= 1 {
        return run_monolithic(ws, qpos_next, qvel_next, usize::from(total_items > 0));
    }

    // Build canonical DSU couplings across equalities, friction-loss, contacts, and cross-tree tendons.
    let mut tree_lists: Vec<Vec<i32>> = Vec::with_capacity(total_items + inputs.cross_couplings.len());
    let mut coupling_meta: Vec<(CouplingKind, usize, usize)> =
        Vec::with_capacity(total_items + inputs.cross_couplings.len());
    let mut scratch_trees: Vec<i32> = Vec::new();

    for (ei, eq) in equalities.iter().enumerate() {
        collect_row_awake_trees(&eq.jacobian, &ws.dof_tree, &ws.dof_awake, &mut scratch_trees);
        if !scratch_trees.is_empty() {
            tree_lists.push(scratch_trees.clone());
            coupling_meta.push((CouplingKind::Equality, ei, 1));
        }
    }
    for (fi, fl) in friction_loss.iter().enumerate() {
        collect_row_awake_trees(&fl.jacobian, &ws.dof_tree, &ws.dof_awake, &mut scratch_trees);
        if !scratch_trees.is_empty() {
            tree_lists.push(scratch_trees.clone());
            coupling_meta.push((CouplingKind::Equality, ne + fi, 1));
        }
    }
    for (ci, con) in contacts.iter().enumerate() {
        scratch_trees.clear();
        let d = con.dim.dim();
        for r in 0..d {
            let row = &con.jacobian[r * nv..(r + 1) * nv];
            for (col, &val) in row.iter().enumerate() {
                if val != 0.0 && ws.dof_awake[col] {
                    let t = ws.dof_tree[col] as i32;
                    if let Err(pos) = scratch_trees.binary_search(&t) {
                        scratch_trees.insert(pos, t);
                    }
                }
            }
        }
        if !scratch_trees.is_empty() {
            tree_lists.push(scratch_trees.clone());
            coupling_meta.push((CouplingKind::Contact, ne + nf + ci, 1));
        }
    }
    for cc in inputs.cross_couplings {
        let a_c = cc.armature.max(0.0);
        let d_pos = cc.damping.max(0.0);
        let k_pos = if include_k {
            cc.stiffness.max(0.0)
        } else {
            0.0
        };
        if a_c == 0.0 && (h * d_pos + h * h * k_pos) == 0.0 {
            continue;
        }
        scratch_trees.clear();
        for (&col, &val) in cc.dof_indices.iter().zip(cc.jacobian) {
            if val != 0.0 && ws.dof_awake[col] {
                let t = ws.dof_tree[col] as i32;
                if let Err(pos) = scratch_trees.binary_search(&t) {
                    scratch_trees.insert(pos, t);
                }
            }
        }
        if scratch_trees.len() >= 2 {
            tree_lists.push(scratch_trees.clone());
            coupling_meta.push((CouplingKind::Tendon, 0, 0));
        }
    }

    let couplings: Vec<ConstraintCoupling<'_>> = tree_lists
        .iter()
        .zip(coupling_meta.iter())
        .map(|(trees, &(kind, start, count))| {
            ConstraintCoupling::multi(kind, trees.as_slice(), true, start, count)
        })
        .collect();

    let summary = match ws
        .island_ws
        .discover(&ranges, nv, total_items, &couplings)
    {
        Ok(s) => s,
        Err(_) => {
            return run_monolithic(ws, qpos_next, qvel_next, usize::from(total_items > 0));
        }
    };

    let nisland = summary.nisland;
    let mut unconstrained_trees: Vec<usize> = Vec::new();
    for (tid, range) in ranges.iter().enumerate() {
        if range.dof_count > 0
            && ws.tree_eff_awake[tid]
            && ws.island_ws.tree_island()[tid] == NO_ISLAND
        {
            unconstrained_trees.push(tid);
        }
    }

    // Zero-overhead fast path when no constrained islands exist or a single island covers the whole world.
    if nisland == 0
        || (nisland == 1
            && unconstrained_trees.is_empty()
            && ws.island_ws.island_dofs(0).len() == nv)
    {
        return run_monolithic(ws, qpos_next, qvel_next, nisland);
    }

    // Decoupled multi-island + unconstrained-tree solve!
    let mut global_qacc = vec![0.0_f64; nv];
    let mut global_qfrc_constraint = vec![0.0_f64; nv];
    let mut global_efc_force = vec![0.0_f64; ne];
    let mut global_efc_state: Vec<ConstraintState> = Vec::new();
    let mut global_contact_forces = vec![[0.0_f64; 6]; nc];
    let mut global_contact_states = vec![ConstraintState::Satisfied; nc];

    // 1. Directly solve unconstrained awake trees.
    //    MuJoCo 64e3f33 Mode 2 (`mj_effSolveUnconstrained`): when the tree-sparse
    //    effective-metric backbone covers every unconstrained awake tree, factor and
    //    solve them in one O(nnz) masked qLD pass instead of O(nv_t^3) dense Cholesky.
    let mut unconstrained_solved_via_backbone = false;
    if !unconstrained_trees.is_empty() {
        if backend == FactorBackend::TreeSparseLdlt {
            let mut uncon_mask = vec![false; nv];
            for &tid in &unconstrained_trees {
                let range = ranges[tid];
                for slot in &mut uncon_mask[range.dof_start..(range.dof_start + range.dof_count)] {
                    *slot = true;
                }
            }
            ws.metric_factor
                .factor_into_masked(&ws.metric_sparse, &uncon_mask)?;
            ws.metric_factor
                .solve_into_masked(&ws.rhs_eff, &uncon_mask, &mut global_qacc)?;
            unconstrained_solved_via_backbone = true;
        } else {
            for &tid in &unconstrained_trees {
                let range = ranges[tid];
                let nv_t = range.dof_count;
                let d0 = range.dof_start;
                let mut m_t = vec![0.0_f64; nv_t * nv_t];
                let mut a_t = vec![0.0_f64; nv_t * nv_t];
                for r in 0..nv_t {
                    let gr = d0 + r;
                    for c in 0..nv_t {
                        let gc = d0 + c;
                        m_t[r * nv_t + c] = mass_dense[gr * nv + gc];
                        a_t[r * nv_t + c] = add_dense[gr * nv + gc];
                    }
                }
                let prob_t = PrimalProblem {
                    nv: nv_t,
                    mass_matrix: &m_t,
                    metric_addition: Some(&a_t),
                    qfrc_smooth: &ws.rhs_eff[d0..d0 + nv_t],
                    initial_qacc: None,
                    equalities: &[],
                    friction_loss: &[],
                    contacts: &[],
                };
                solve_primal_proximal_into(
                    &prob_t,
                    PrimalSolverConfig::default(),
                    &mut ws.primal_ws,
                    &mut ws.primal_sol_tmp,
                )
                .map_err(DiscreteMetricError::PrimalSolver)?;
                global_qacc[d0..d0 + nv_t].copy_from_slice(&ws.primal_sol_tmp.qacc);
            }
        }
    }

    struct IslandOut {
        sol: PrimalSolution,
        pgs: Option<PgsNesterovReceipt>,
        eq_global_idx: Vec<usize>,
        con_global_idx: Vec<usize>,
        skip_reason: QaccSmoothSkipReason,
    }

    let mut threads_used = 1usize;
    let mut island_outputs: Vec<Mutex<Option<IslandOut>>> =
        (0..nisland).map(|_| Mutex::new(None)).collect();

    if nisland > 0 {
        while ws.island_primal_ws.len() < nisland {
            ws.island_primal_ws
                .push(Mutex::new(PrimalProximalWorkspace::new()));
        }
        let mut dummy_efc = vec![0.0_f64; total_items];
        let dof_awake_ref = ws.dof_awake.as_slice();
        let rhs_eff_ref = ws.rhs_eff.as_slice();
        let mass_ref = mass_dense.as_slice();
        let add_ref = add_dense.as_slice();
        let island_outputs_ref = island_outputs.as_slice();
        let island_primal_ws_ref = ws.island_primal_ws.as_slice();

        let par_report = dispatch_islands_parallel::<PrimalProximalError, _>(
            &ws.island_ws,
            island_cfg,
            &mut ws.parallel_island_scratch,
            cx,
            &mut global_qacc,
            &mut dummy_efc,
            |view, local_qacc_out, _local_efc_out| {
                let nv_k = view.dofs.len();
                let mut mass_k = vec![0.0_f64; nv_k * nv_k];
                let mut add_k = vec![0.0_f64; nv_k * nv_k];
                let mut rhs_k = vec![0.0_f64; nv_k];
                let mut init_qacc_k: Option<Vec<f64>> =
                    initial_qacc.map(|_| Vec::with_capacity(nv_k));
                let mut awake_k = 0usize;
                for (lr, &gr) in view.dofs.iter().enumerate() {
                    rhs_k[lr] = rhs_eff_ref[gr];
                    if dof_awake_ref[gr] {
                        awake_k += 1;
                    }
                    if let (Some(q0), Some(dst)) = (initial_qacc, init_qacc_k.as_mut()) {
                        dst.push(q0[gr]);
                    }
                    for (lc, &gc) in view.dofs.iter().enumerate() {
                        mass_k[lr * nv_k + lc] = mass_ref[gr * nv + gc];
                        add_k[lr * nv_k + lc] = add_ref[gr * nv + gc];
                    }
                }

                let mut local_eqs = Vec::new();
                let mut eq_global_idx = Vec::new();
                let mut local_fls = Vec::new();
                let mut local_cons = Vec::new();
                let mut con_global_idx = Vec::new();
                let mut local_seeds: Vec<Option<[f64; 3]>> = Vec::new();

                for &item in view.efc_rows {
                    if item < ne {
                        let eq = &equalities[item];
                        let mut j_loc = vec![0.0_f64; nv_k];
                        for (lc, &gc) in view.dofs.iter().enumerate() {
                            j_loc[lc] = eq.jacobian[gc];
                        }
                        local_eqs.push(EqualityRow {
                            jacobian: j_loc,
                            aref: eq.aref,
                            compliance: eq.compliance,
                        });
                        eq_global_idx.push(item);
                    } else if item < ne + nf {
                        let fl = &friction_loss[item - ne];
                        let mut j_loc = vec![0.0_f64; nv_k];
                        for (lc, &gc) in view.dofs.iter().enumerate() {
                            j_loc[lc] = fl.jacobian[gc];
                        }
                        local_fls.push(FrictionLossRow {
                            jacobian: j_loc,
                            aref: fl.aref,
                            compliance: fl.compliance,
                            limit: fl.limit,
                        });
                    } else {
                        let ci = item - (ne + nf);
                        let con = &contacts[ci];
                        let d = con.dim.dim();
                        let mut j_loc = vec![0.0_f64; d * nv_k];
                        for r in 0..d {
                            for (lc, &gc) in view.dofs.iter().enumerate() {
                                j_loc[r * nv_k + lc] = con.jacobian[r * nv + gc];
                            }
                        }
                        local_cons.push(PrimalContact {
                            dim: con.dim,
                            encoding: con.encoding,
                            friction: con.friction,
                            normal_compliance: con.normal_compliance,
                            impratio: con.impratio,
                            jacobian: j_loc,
                            aref: con.aref,
                            adhesion: con.adhesion,
                        });
                        con_global_idx.push(ci);
                        let seed = initial_contact_forces
                            .and_then(|s| s.get(ci).copied())
                            .flatten();
                        local_seeds.push(seed);
                    }
                }

                let isl_items = local_eqs.len() + local_fls.len() + local_cons.len();
                let isl_counts = [isl_items];
                let skip_reason = can_skip_qacc_smooth(&QaccSmoothSkipQuery {
                    effective_metric_active: include_k,
                    solver: solver_flavor,
                    warmstart_enabled: enable_skip_qacc_smooth,
                    has_warmstart_vector: init_qacc_k.is_some(),
                    ipc_enabled: false,
                    max_iterations: solver_max_iter,
                    num_constraints: isl_items,
                    dual_noslip_enabled: matches!(
                solver,
                CoupledConeIslandSolver::DualPgs(c) if c.noslip_iterations > 0
            ),
                    flex_bodies: &[],
                    nv_total: nv_k,
                    nv_awake: awake_k,
                    sleep_enabled: awake_k < nv_k,
                    island_dof_count: awake_k,
                    island_constraint_counts: &isl_counts,
                    cg_monolithic: false,
                });

                let prob_k = PrimalProblem {
                    nv: nv_k,
                    mass_matrix: &mass_k,
                    metric_addition: Some(&add_k),
                    qfrc_smooth: &rhs_k,
                    initial_qacc: init_qacc_k.as_deref(),
                    equalities: &local_eqs,
                    friction_loss: &local_fls,
                    contacts: &local_cons,
                };

                let (sol_k, pgs_k) = match solver {
                    CoupledConeIslandSolver::Primal(mut cfg) => {
                        cfg.skip_qacc_smooth = cfg.skip_qacc_smooth || skip_reason.is_eligible();
                        let mut pws = island_primal_ws_ref[view.island]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let mut sol_k = PrimalSolution::default();
                        solve_primal_proximal_into(&prob_k, cfg, &mut pws, &mut sol_k)?;
                        (sol_k, None)
                    }
                    CoupledConeIslandSolver::DualPgs(cfg) => {
                        let seed_slice = (initial_contact_forces.is_some()
                            && local_seeds.iter().any(Option::is_some))
                        .then_some(local_seeds.as_slice());
                        let (sol_k, pgs_k) =
                            solve_dual_pgs_nesterov_seeded(&prob_k, cfg, seed_slice)?;
                        (sol_k, Some(pgs_k))
                    }
                };
                local_qacc_out.copy_from_slice(&sol_k.qacc);
                let mut slot = island_outputs_ref[view.island]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *slot = Some(IslandOut {
                    sol: sol_k,
                    pgs: pgs_k,
                    eq_global_idx,
                    con_global_idx,
                    skip_reason,
                });
                Ok(())
            },
        )
        .map_err(|err| match err {
            ParallelIslandError::Cancelled => DiscreteMetricError::Cancelled,
            ParallelIslandError::IslandFailed { error, .. } => {
                DiscreteMetricError::PrimalSolver(error)
            }
            ParallelIslandError::BufferLengthMismatch {
                buffer,
                expected,
                actual,
            } => DiscreteMetricError::LengthMismatch {
                field: buffer,
                expected,
                actual,
            },
        })?;
        threads_used = par_report.threads_used;
    }

    // 2. Deterministically merge island solutions in canonical ascending island order 0..nisland.
    let mut merged_receipt: Option<PrimalProximalReceipt> = None;
    let mut merged_pgs: Option<PgsNesterovReceipt> = None;
    let mut qacc_smooth_skipped_islands = 0usize;
    let mut rep_skip_reason = QaccSmoothSkipReason::NoActiveConstraints;

    for (island, slot_mu) in island_outputs.iter_mut().enumerate() {
        let Some(out) = slot_mu
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
            continue;
        };
        let dofs = ws.island_ws.island_dofs(island);
        for (&g_dof, &fc) in dofs.iter().zip(out.sol.qfrc_constraint.iter()) {
            global_qfrc_constraint[g_dof] = fc;
        }
        for (local_e, &g_e) in out.eq_global_idx.iter().enumerate() {
            if let Some(&f_eq) = out.sol.efc_force.get(local_e) {
                global_efc_force[g_e] = f_eq;
            }
        }
        for (local_c, &g_c) in out.con_global_idx.iter().enumerate() {
            if let Some(&cf) = out.sol.contact_forces.get(local_c) {
                global_contact_forces[g_c] = cf;
            }
            if let Some(&cs) = out.sol.contact_states.get(local_c) {
                global_contact_states[g_c] = cs;
            }
        }
        global_efc_state.extend_from_slice(&out.sol.efc_state);
        if out.sol.receipt.qacc_smooth_skipped {
            qacc_smooth_skipped_islands += 1;
        }
        if island == 0 || out.skip_reason.is_eligible() {
            rep_skip_reason = out.skip_reason;
        }
        match merged_receipt.as_mut() {
            None => merged_receipt = Some(out.sol.receipt),
            Some(acc) => {
                acc.inner_iterations = acc.inner_iterations.max(out.sol.receipt.inner_iterations);
                acc.outer_iterations = acc.outer_iterations.max(out.sol.receipt.outer_iterations);
                acc.linesearch_evaluations += out.sol.receipt.linesearch_evaluations;
                acc.rank1_updates += out.sol.receipt.rank1_updates;
                acc.refactorizations += out.sol.receipt.refactorizations;
                acc.predictor_steps_accepted += out.sol.receipt.predictor_steps_accepted;
                acc.final_gradient_norm =
                    acc.final_gradient_norm.max(out.sol.receipt.final_gradient_norm);
                acc.final_scaled_gradient = acc
                    .final_scaled_gradient
                    .max(out.sol.receipt.final_scaled_gradient);
                acc.final_newton_decrement = acc
                    .final_newton_decrement
                    .max(out.sol.receipt.final_newton_decrement);
                acc.final_prox_improvement = acc
                    .final_prox_improvement
                    .max(out.sol.receipt.final_prox_improvement);
                acc.final_max_shift_delta = acc
                    .final_max_shift_delta
                    .max(out.sol.receipt.final_max_shift_delta);
                acc.max_cone_violation =
                    acc.max_cone_violation.max(out.sol.receipt.max_cone_violation);
                acc.total_adhesion_pull += out.sol.receipt.total_adhesion_pull;
                acc.fell_back_to_cg |= out.sol.receipt.fell_back_to_cg;
                acc.cone_fold_used |= out.sol.receipt.cone_fold_used;
                acc.warmstart_accepted |= out.sol.receipt.warmstart_accepted;
                acc.qacc_smooth_skipped |= out.sol.receipt.qacc_smooth_skipped;
                acc.converged &= out.sol.receipt.converged;
            }
        }
        if let Some(pgs_k) = out.pgs {
            match merged_pgs.as_mut() {
                None => merged_pgs = Some(pgs_k),
                Some(acc) => {
                    acc.iterations = acc.iterations.max(pgs_k.iterations);
                    acc.nesterov_restarts += pgs_k.nesterov_restarts;
                    acc.converged &= pgs_k.converged;
                    acc.final_improvement = acc.final_improvement.max(pgs_k.final_improvement);
                    acc.final_dual_cost += pgs_k.final_dual_cost;
                    acc.noslip_iterations = acc.noslip_iterations.max(pgs_k.noslip_iterations);
                }
            }
        }
    }

    let final_receipt = merged_receipt
        .expect("nisland >= 1 guarantees at least one island receipt");
    let sol = PrimalSolution {
        qacc: global_qacc,
        qfrc_constraint: global_qfrc_constraint,
        efc_force: global_efc_force,
        efc_jar_unshifted: Vec::new(),
        efc_prox_shift: Vec::new(),
        efc_state: global_efc_state,
        contact_forces: global_contact_forces,
        contact_states: global_contact_states,
        receipt: final_receipt,
    };

    let constraint_residual = merged_pgs
        .map_or(0.0, |p| p.final_improvement)
        .max(sol.receipt.final_scaled_gradient)
        .max(sol.receipt.max_cone_violation);
    let receipt = finalize_coupled_cone_step(
        model,
        qpos,
        qvel,
        inputs,
        backend,
        &sol,
        constraint_residual,
        solver_tol,
        ws,
        qpos_next,
        qvel_next,
    )?;
    let skip_mode = if qacc_smooth_skipped_islands == 0 {
        QaccSmoothSkipMode::Full
    } else if unconstrained_trees.is_empty() && qacc_smooth_skipped_islands == nisland {
        QaccSmoothSkipMode::SkipAll
    } else if unconstrained_solved_via_backbone || !unconstrained_trees.is_empty() {
        QaccSmoothSkipMode::SkipConstrainedSolveUnconstrained
    } else {
        QaccSmoothSkipMode::SkipAll
    };
    let island_rec = CoupledIslandStepReceipt {
        island_count: nisland,
        threads_used,
        unconstrained_awake_trees: unconstrained_trees.len(),
        qacc_smooth_skipped_islands,
        skip_reason: rep_skip_reason,
        skip_mode,
    };
    Ok((receipt, sol, merged_pgs, island_rec))
}

/// Direct delegation to `fs-time`'s Bortz-corrected 4th-order RKMK rigid-body
/// rotation stepper for diagonal principal inertia.
///
/// # Errors
/// Propagates [`LieStepError`] wrapped in [`DiscreteMetricError::LieStep`].
pub fn rkmk4_free_rigid_body_step(
    rotation: So3,
    omega_body: Vec3,
    inertia_diag: Vec3,
    h: f64,
) -> Result<(So3, Vec3), DiscreteMetricError> {
    Ok(rkmk4_rigid_body_step(
        rotation,
        omega_body,
        inertia_diag,
        h,
    )?)
}

/// Advance a general articulated system on `R^n × SO(3)^k × SE(3)^m` by one
/// fixed-step 4th-order RKMK step, delegating the Bortz `SO(3)` chart derivative
/// `r' = dexp_{-r}^{-1}(ω_body)` directly to `fs_time::lie::so3_dexp_inv`.
///
/// Uses pre-allocated stage buffers inside `ws` for zero warm heap allocations.
///
/// # Errors
/// Refuses non-positive `h`, mismatched lengths, stage rotation vectors reaching
/// `π` rad, or errors returned by `eval_accel`.
#[allow(clippy::too_many_arguments)]
pub fn step_rkmk4_into(
    model: &ArticulatedModel,
    time: f64,
    h: f64,
    qpos: &[f64],
    qvel: &[f64],
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
    mut eval_accel: impl FnMut(f64, &[f64], &[f64], &mut [f64]) -> Result<(), DiscreteMetricError>,
) -> Result<(), DiscreteMetricError> {
    let nv = model.dof_count();
    let nq = model.qpos_count();
    if ws.nv != nv || ws.nq != nq {
        return Err(DiscreteMetricError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    check_positive_dt(h)?;
    if !time.is_finite() || !(time + 0.5 * h).is_finite() || !(time + h).is_finite() {
        return Err(DiscreteMetricError::NonFinite {
            field: "rkmk4.time",
            index: 0,
        });
    }
    check_len_finite("rkmk4.qpos", qpos, nq)?;
    check_len_finite("rkmk4.qvel", qvel, nv)?;
    check_len("rkmk4.qpos_next", qpos_next.len(), nq)?;
    check_len("rkmk4.qvel_next", qvel_next.len(), nv)?;

    let half = 0.5 * h;

    // Stage 1: u = 0, so dexp_0^{-1}(omega) == omega.
    ws.rk_du[0].copy_from_slice(qvel);
    eval_accel(time, qpos, qvel, &mut ws.rk_dv[0])?;
    check_slice_finite("rkmk4.dv1", &ws.rk_dv[0])?;

    // Stage 2: midpoint using stage 1.
    for i in 0..nv {
        ws.rk_u_stage[i] = half * ws.rk_du[0][i];
        ws.rk_v_stage[i] = qvel[i] + half * ws.rk_dv[0][i];
    }
    compose_rkmk4_chart(model, qpos, &ws.rk_u_stage, &mut ws.rk_q_stage)?;
    eval_rkmk4_chart_rate(model, &ws.rk_u_stage, &ws.rk_v_stage, &mut ws.rk_du[1])?;
    eval_accel(
        time + half,
        &ws.rk_q_stage,
        &ws.rk_v_stage,
        &mut ws.rk_dv[1],
    )?;
    check_slice_finite("rkmk4.dv2", &ws.rk_dv[1])?;

    // Stage 3: midpoint using stage 2.
    for i in 0..nv {
        ws.rk_u_stage[i] = half * ws.rk_du[1][i];
        ws.rk_v_stage[i] = qvel[i] + half * ws.rk_dv[1][i];
    }
    compose_rkmk4_chart(model, qpos, &ws.rk_u_stage, &mut ws.rk_q_stage)?;
    eval_rkmk4_chart_rate(model, &ws.rk_u_stage, &ws.rk_v_stage, &mut ws.rk_du[2])?;
    eval_accel(
        time + half,
        &ws.rk_q_stage,
        &ws.rk_v_stage,
        &mut ws.rk_dv[2],
    )?;
    check_slice_finite("rkmk4.dv3", &ws.rk_dv[2])?;

    // Stage 4: endpoint using stage 3.
    for i in 0..nv {
        ws.rk_u_stage[i] = h * ws.rk_du[2][i];
        ws.rk_v_stage[i] = qvel[i] + h * ws.rk_dv[2][i];
    }
    compose_rkmk4_chart(model, qpos, &ws.rk_u_stage, &mut ws.rk_q_stage)?;
    eval_rkmk4_chart_rate(model, &ws.rk_u_stage, &ws.rk_v_stage, &mut ws.rk_du[3])?;
    eval_accel(time + h, &ws.rk_q_stage, &ws.rk_v_stage, &mut ws.rk_dv[3])?;
    check_slice_finite("rkmk4.dv4", &ws.rk_dv[3])?;

    // Combine classical RK4 weights.
    let w1 = h / 6.0;
    let w2 = h / 3.0;
    for i in 0..nv {
        ws.rk_u_stage[i] =
            w1 * ws.rk_du[0][i] + w2 * ws.rk_du[1][i] + w2 * ws.rk_du[2][i] + w1 * ws.rk_du[3][i];
        qvel_next[i] = qvel[i]
            + w1 * ws.rk_dv[0][i]
            + w2 * ws.rk_dv[1][i]
            + w2 * ws.rk_dv[2][i]
            + w1 * ws.rk_dv[3][i];
    }
    check_slice_finite("rkmk4.qvel_next", qvel_next)?;
    compose_rkmk4_chart(model, qpos, &ws.rk_u_stage, qpos_next)?;
    Ok(())
}

/// Advance an articulated system by one two-stage explicit Lie midpoint step on
/// `R^n × SO(3)^k × SE(3)^m` with zero warm heap allocations.
///
/// # Errors
/// Refuses non-positive `h`, mismatched lengths, non-finite coordinates, or
/// errors returned by `eval_accel`.
#[allow(clippy::too_many_arguments)]
pub fn step_explicit_lie_midpoint_into(
    model: &ArticulatedModel,
    time: f64,
    h: f64,
    qpos: &[f64],
    qvel: &[f64],
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
    mut eval_accel: impl FnMut(f64, &[f64], &[f64], &mut [f64]) -> Result<(), DiscreteMetricError>,
) -> Result<(), DiscreteMetricError> {
    let nv = model.dof_count();
    let nq = model.qpos_count();
    if ws.nv != nv || ws.nq != nq {
        return Err(DiscreteMetricError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    check_positive_dt(h)?;
    if !time.is_finite() || !(time + 0.5 * h).is_finite() || !(time + h).is_finite() {
        return Err(DiscreteMetricError::NonFinite {
            field: "explicit_midpoint.time",
            index: 0,
        });
    }
    check_len_finite("explicit_midpoint.qpos", qpos, nq)?;
    check_len_finite("explicit_midpoint.qvel", qvel, nv)?;
    check_len("explicit_midpoint.qpos_next", qpos_next.len(), nq)?;
    check_len("explicit_midpoint.qvel_next", qvel_next.len(), nv)?;

    let half = 0.5 * h;
    eval_accel(time, qpos, qvel, &mut ws.rk_dv[0])?;
    check_slice_finite("explicit_midpoint.a1", &ws.rk_dv[0])?;

    for i in 0..nv {
        ws.rk_v_stage[i] = qvel[i] + half * ws.rk_dv[0][i];
    }
    integrate_pos_into(model, qpos, qvel, half, &mut ws.rk_q_stage)?;

    eval_accel(
        time + half,
        &ws.rk_q_stage,
        &ws.rk_v_stage,
        &mut ws.rk_dv[1],
    )?;
    check_slice_finite("explicit_midpoint.a_mid", &ws.rk_dv[1])?;

    for i in 0..nv {
        qvel_next[i] = qvel[i] + h * ws.rk_dv[1][i];
    }
    check_slice_finite("explicit_midpoint.qvel_next", qvel_next)?;
    integrate_pos_into(model, qpos, &ws.rk_v_stage, h, qpos_next)?;
    Ok(())
}

/// Parameters for the unified [`step_integrator_into`] dispatcher across all
/// four [`ArticulatedIntegrator`] variants.
#[derive(Clone, Copy, Debug)]
pub struct UnifiedStepParams<'a> {
    /// Selected integrator lane.
    pub integrator: ArticulatedIntegrator,
    /// Current simulation time `t` [s].
    pub time: f64,
    /// Fixed time step `h > 0` [s].
    pub timestep: f64,
    /// Prescribed base boundary state.
    pub base: BaseState,
    /// World gravity vector [m/s²].
    pub gravity_world: Vec3,
    /// Reference spring configuration `q_ref` (length `nq`).
    pub qpos_ref: &'a [f64],
    /// Desired PD servo target configuration `q_des` (length `nq`).
    pub qpos_des: &'a [f64],
    /// Constant applied generalized force `τ_applied` (length `nv`).
    pub qfrc_applied: &'a [f64],
    /// Passive joint stiffness `k` (length `nv`).
    pub passive_stiffness: &'a [f64],
    /// Passive joint damping `d` (length `nv`).
    pub passive_damping: &'a [f64],
    /// Actuator PD position gain `kp` (length `nv`).
    pub act_stiffness: &'a [f64],
    /// Actuator PD velocity gain `kd` (length `nv`).
    pub act_damping: &'a [f64],
    /// Optional compliant constraints (used directly by `DiscreteMetric` and `ImplicitFast`).
    pub constraints: &'a [CompliantConstraintRow<'a>],
    /// Whether `refsafe` unilateral anti-rebound clamping is enabled.
    pub refsafe_enabled: bool,
}

/// Step `model` forward by one step using any variant of [`ArticulatedIntegrator`]
/// with zero warm heap allocations.
///
/// For `DiscreteMetric` and `ImplicitFast`, runs RNEA bias + CRBA + the 3-stage
/// effective metric + compliant constraints + 6×6 standalone free-body gyro.
/// For `ExplicitLieMidpoint` and `Rkmk4`, evaluates smooth multi-stage dynamics
/// (refusing nonzero compliant constraints on explicit lanes with an explicit error).
///
/// # Errors
/// Propagates model, dynamics, solver, or Lie-group integration errors.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn step_integrator_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    params: &UnifiedStepParams<'_>,
    articulated_ws: &mut ArticulatedWorkspace,
    ws: &mut DiscreteMetricWorkspace,
    qpos_next: &mut [f64],
    qvel_next: &mut [f64],
) -> Result<Receipt, DiscreteMetricError> {
    let nv = model.dof_count();
    let nq = model.qpos_count();
    if ws.nv != nv || ws.nq != nq {
        return Err(DiscreteMetricError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    check_positive_dt(params.timestep)?;
    check_len_finite("qpos_ref", params.qpos_ref, nq)?;
    check_len_finite("qpos_des", params.qpos_des, nq)?;
    check_len_finite("qfrc_applied", params.qfrc_applied, nv)?;
    check_len_finite("passive_stiffness", params.passive_stiffness, nv)?;
    check_len_finite("passive_damping", params.passive_damping, nv)?;
    check_len_finite("act_stiffness", params.act_stiffness, nv)?;
    check_len_finite("act_damping", params.act_damping, nv)?;

    match params.integrator {
        ArticulatedIntegrator::DiscreteMetric | ArticulatedIntegrator::ImplicitFast => {
            ws.rk_zero_acc.fill(0.0);
            let inv = inverse_dynamics_into(
                model,
                params.base,
                qpos,
                qvel,
                &ws.rk_zero_acc,
                params.gravity_world,
                &ws.rk_zero_wrench,
                articulated_ws,
            )?;
            // Copy bias into rk_dv[0] so articulated_ws is free for crba_into.
            ws.rk_dv[0].copy_from_slice(inv.generalized_force);
            super::tree_sparse::crba_into(model, qpos, articulated_ws, &mut ws.raw_mass)?;
            differentiate_pos_into(model, params.qpos_ref, qpos, 1.0, &mut ws.rk_disp_passive)?;
            differentiate_pos_into(model, params.qpos_des, qpos, 1.0, &mut ws.rk_disp_act)?;
            ws.rk_du[0].fill(0.0);

            // Split borrows through local stack slices? No, avoid aliasing `&mut ws` by
            // invoking the inner assembly cleanly using a small scratch copy on stack?
            // Even better: call stage_* directly with raw copies inside ws!
            let h = params.timestep;
            let nc = params.constraints.len();
            if nc > ws.max_constraints {
                return Err(DiscreteMetricError::CapacityExceeded {
                    field: "constraints",
                    required: nc,
                    capacity: ws.max_constraints,
                });
            }
            ws.stage_position(h, params.integrator, params.passive_stiffness)?;
            // Compute Stage 2 directly using ws.rk_disp_passive.
            for i in 0..nv {
                let d = params.passive_damping[i];
                let d_pos = if d < 0.0 {
                    ws.clamp_counts.passive_damping += 1;
                    0.0
                } else {
                    d
                };
                let ck = ws.efm_ck[i];
                ws.efm_diag[i] = h * d_pos + h * ck;
                ws.efm_c[i] = -ck * qvel[i];
                ws.qfrc_passive[i] =
                    -params.passive_stiffness[i] * ws.rk_disp_passive[i] - d * qvel[i];
            }
            ws.stage = MetricStage::Velocity;
            // Compute Stage 3 using ws.rk_disp_act.
            let hh = h * h;
            let include_k = params.integrator.includes_stiffness_metric();
            for i in 0..nv {
                let kp = params.act_stiffness[i];
                let kd = params.act_damping[i];
                let kp_pos = if kp < 0.0 {
                    ws.clamp_counts.actuation_stiffness += 1;
                    0.0
                } else if include_k {
                    kp
                } else {
                    0.0
                };
                let kd_pos = if kd < 0.0 {
                    ws.clamp_counts.actuation_damping += 1;
                    0.0
                } else {
                    kd
                };
                ws.efm_diag[i] += h * kd_pos + hh * kp_pos;
                ws.efm_ca[i] = -h * kp_pos * qvel[i];
                ws.qfrc_act[i] = -kp * ws.rk_disp_act[i] - kd * qvel[i];
            }

            // Re-run stage_actuation factoring with zero extra copy by factoring inline:
            ws.free_dof_decoupled.fill(false);
            for (slot, subtree) in ws.free_subtrees.iter().enumerate() {
                let adr = subtree.dof_adr;
                let end = adr + 6;
                let mut decoupled = true;
                for row in params.constraints {
                    for (&dof, &jac) in row.dof_indices.iter().zip(row.jacobian) {
                        if dof >= adr && dof < end && jac != 0.0 {
                            decoupled = false;
                            break;
                        }
                    }
                    if !decoupled {
                        break;
                    }
                }
                ws.free_decoupled[slot] = decoupled;
                if decoupled {
                    for dof in adr..end {
                        ws.free_dof_decoupled[dof] = true;
                    }
                    let q_slice = &qpos[subtree.qpos_adr + 3..subtree.qpos_adr + 7];
                    let rot = So3::try_from_quat(Quat {
                        w: q_slice[0],
                        x: q_slice[1],
                        y: q_slice[2],
                        z: q_slice[3],
                    })
                    .map_err(|_| {
                        DiscreteMetricError::Articulated(ArticulatedError::InvalidQuaternion {
                            link: subtree.root_link,
                            norm_squared: q_slice[0] * q_slice[0]
                                + q_slice[1] * q_slice[1]
                                + q_slice[2] * q_slice[2]
                                + q_slice[3] * q_slice[3],
                        })
                    })?;
                    let omega_body = Vec3::new(qvel[adr + 3], qvel[adr + 4], qvel[adr + 5]);
                    let bias_jac = free_bias_vel_jacobian_6x6(subtree, rot.matrix(), omega_body);
                    let mut m_block = [0.0; 36];
                    for r in 0..6 {
                        for c in 0..6 {
                            m_block[6 * r + c] = ws.raw_mass.entry(adr + r, adr + c);
                        }
                    }
                    let d_block: [f64; 6] = core::array::from_fn(|r| ws.efm_diag[adr + r]);
                    ws.free_bias_jac[slot] = bias_jac;
                    ws.free_mhat[slot] = free_body_mhat_6x6(&m_block, &d_block, &bias_jac, h);
                }
            }
            ws.metric_sparse
                .values_mut()
                .copy_from_slice(ws.raw_mass.values());
            let row_adr = ws.pattern.row_adr();
            let row_nnz = ws.pattern.row_nnz();
            let vals_mut = ws.metric_sparse.values_mut();
            for i in 0..nv {
                if !ws.free_dof_decoupled[i] {
                    vals_mut[row_adr[i] + row_nnz[i] - 1] += ws.efm_diag[i];
                }
            }
            ws.metric_factor.factor_into(&ws.metric_sparse)?;
            ws.backend = FactorBackend::TreeSparseLdlt;
            ws.stage = MetricStage::ActuationFactored;

            for i in 0..nv {
                let smooth =
                    params.qfrc_applied[i] + ws.qfrc_passive[i] + ws.qfrc_act[i] - ws.rk_dv[0][i];
                ws.qfrc_smooth[i] = smooth;
                ws.rhs_eff[i] = smooth + ws.efm_c[i] + ws.efm_ca[i];
            }
            ws.metric_factor
                .solve_into(&ws.rhs_eff, &mut ws.qacc_smooth)?;

            ws.qfrc_constraint.fill(0.0);
            let mut constraint_residual = 0.0_f64;
            if nc == 0 {
                ws.last_dual_nc = 0;
                ws.last_box_qp_report = None;
                ws.qacc.copy_from_slice(&ws.qacc_smooth);
            } else {
                for (row_idx, row) in params.constraints.iter().enumerate() {
                    validate_constraint_row(row_idx, row, nv)?;
                    let rs = compute_refsafe_factor(RefsafeInput {
                        timestep: h,
                        stiffness_k: row.stiffness,
                        damping_b: row.damping,
                        impedance: row.impedance,
                        timeconst: row.timeconst,
                        resistance_r: row.resistance,
                        min_resistance: row.min_resistance,
                        is_unilateral: row.is_unilateral,
                        refsafe_enabled: params.refsafe_enabled,
                    })?;
                    if !rs.resistance_eff.is_finite() || rs.resistance_eff <= 0.0 {
                        return Err(DiscreteMetricError::InvalidConstraint {
                            row: row_idx,
                            reason: "effective resistance must be strictly positive",
                        });
                    }
                    ws.dual_refsafe[row_idx] = rs;
                    ws.dual_r_eff[row_idx] = rs.resistance_eff;
                    ws.dual_rhs_col.fill(0.0);
                    for (&dof, &jac) in row.dof_indices.iter().zip(row.jacobian) {
                        ws.dual_rhs_col[dof] += jac;
                    }
                    ws.metric_factor.solve_into(
                        &ws.dual_rhs_col,
                        &mut ws.dual_w_cols[row_idx * nv..(row_idx + 1) * nv],
                    )?;
                }
                for i in 0..nc {
                    let row_i = &params.constraints[i];
                    ws.dual_b[i] =
                        -(sparse_dot(row_i.dof_indices, row_i.jacobian, &ws.qacc_smooth)
                            - row_i.reference_accel);
                    for j in 0..=i {
                        let w_j = &ws.dual_w_cols[j * nv..(j + 1) * nv];
                        let entry = sparse_dot(row_i.dof_indices, row_i.jacobian, w_j);
                        ws.dual_a[i * nc + j] = entry;
                        ws.dual_a[j * nc + i] = entry;
                    }
                    ws.dual_a[i * nc + i] += ws.dual_r_eff[i];
                }
                ws.last_dual_nc = 0;
                let (iters, rep) = solve_box_qp_spd_bounds(
                    nc,
                    &ws.dual_a[..nc * nc],
                    &ws.dual_b[..nc],
                    |i| {
                        (
                            params.constraints[i].force_lower,
                            params.constraints[i].force_upper,
                        )
                    },
                    DEFAULT_CONSTRAINT_TOL,
                    false,
                    &mut ws.dual_force[..nc],
                    &mut ws.dual_g[..nc],
                    &mut ws.dual_lo[..nc],
                    &mut ws.dual_hi[..nc],
                    &mut ws.box_qp_ws,
                )?;
                ws.last_box_qp_report = Some(rep);
                for i in 0..nc {
                    let f_i = ws.dual_force[i];
                    if f_i != 0.0 {
                        let row_i = &params.constraints[i];
                        for (&dof, &jac) in row_i.dof_indices.iter().zip(row_i.jacobian) {
                            ws.qfrc_constraint[dof] += jac * f_i;
                        }
                    }
                }
                for i in 0..nv {
                    ws.total_rhs[i] = ws.rhs_eff[i] + ws.qfrc_constraint[i];
                }
                ws.metric_factor.solve_into(&ws.total_rhs, &mut ws.qacc)?;
                let mut force_scale = 1.0_f64;
                for i in 0..nc {
                    let row_i = &params.constraints[i];
                    let jar = sparse_dot(row_i.dof_indices, row_i.jacobian, &ws.qacc)
                        - row_i.reference_accel;
                    let f_eval =
                        (-jar / ws.dual_r_eff[i]).clamp(row_i.force_lower, row_i.force_upper);
                    force_scale = force_scale.max(ws.dual_force[i].abs()).max(f_eval.abs());
                    constraint_residual =
                        constraint_residual.max((ws.dual_force[i] - f_eval).abs());
                }
                let eff_tol = DEFAULT_CONSTRAINT_TOL * force_scale;
                if !constraint_residual.is_finite() || constraint_residual > eff_tol {
                    return Err(DiscreteMetricError::ConstraintSolverDidNotConverge {
                        residual: constraint_residual,
                        tolerance: eff_tol,
                        iterations: iters,
                    });
                }
            }

            // Overwrite decoupled free subtrees with exact 6x6 LU + 1 refinement pass.
            apply_gyro_patches_raw(
                &ws.free_subtrees,
                &ws.free_decoupled,
                &ws.free_mhat,
                &ws.rhs_eff,
                &mut ws.qacc,
            )?;

            for i in 0..nv {
                qvel_next[i] = qvel[i] + h * ws.qacc[i];
            }
            check_slice_finite("qvel_next", qvel_next)?;
            integrate_pos_into(model, qpos, qvel_next, h, qpos_next)?;

            // Reuse exact ledger computation using scratch copies.
            let sign_k = if include_k { 1.0 } else { -1.0 };
            ws.raw_mass.mul_vec_into(&ws.qacc, &mut ws.tmp_vec_a)?;
            let mut kinetic_change_j = 0.0;
            let mut num_m = 0.0;
            for i in 0..nv {
                let ma_i = ws.tmp_vec_a[i];
                kinetic_change_j += 0.5 * h * (qvel[i] + qvel_next[i]) * ma_i;
                num_m += 0.5 * hh * ws.qacc[i] * ma_i;
            }
            let mut spring_p = 0.0;
            let mut spring_a = 0.0;
            let mut phys_diss = 0.0;
            let mut num_k = 0.0;
            for i in 0..nv {
                let v1 = qvel_next[i];
                let kp = params.passive_stiffness[i].max(0.0);
                let ka = params.act_stiffness[i].max(0.0);
                let dp = params.passive_damping[i].max(0.0);
                let da = params.act_damping[i].max(0.0);
                spring_p += 0.5 * h * (2.0 * ws.rk_disp_passive[i] + h * v1) * kp * v1;
                spring_a += 0.5 * h * (2.0 * ws.rk_disp_act[i] + h * v1) * ka * v1;
                phys_diss += h * (dp + da) * v1 * v1;
                num_k += sign_k * 0.5 * hh * (kp + ka) * v1 * v1;
            }
            let mut gyro_loss = 0.0;
            for (slot, subtree) in ws.free_subtrees.iter().enumerate() {
                if !ws.free_decoupled[slot] {
                    continue;
                }
                let adr = subtree.dof_adr;
                let a6: [f64; 6] = core::array::from_fn(|r| ws.qacc[adr + r]);
                let ba6 = mul_6x6_vec(&ws.free_bias_jac[slot], &a6);
                for r in 0..6 {
                    gyro_loss += hh * qvel_next[adr + r] * ba6[r];
                }
            }
            let stored_change_j = kinetic_change_j + spring_p + spring_a;
            let numerical_loss_j = num_m + num_k + gyro_loss;
            let scale = (kinetic_change_j.abs()
                + spring_p.abs()
                + spring_a.abs()
                + phys_diss.abs()
                + numerical_loss_j.abs())
            .max(1.0);
            Ok(Receipt {
                stored_change_j,
                dissipated_j: phys_diss,
                numerical_loss_j,
                entropy_generated_j_per_k: 0.0,
                energy_tolerance_j: 16.0 * f64::EPSILON * scale,
                residual: constraint_residual,
                tolerance: DEFAULT_CONSTRAINT_TOL,
            })
        }
        ArticulatedIntegrator::ImplicitFull => {
            if !params.constraints.is_empty() {
                return Err(DiscreteMetricError::UnsupportedIntegrator {
                    integrator: params.integrator,
                });
            }
            let h = params.timestep;
            ws.rk_zero_acc.fill(0.0);
            let inv = inverse_dynamics_into(
                model,
                params.base,
                qpos,
                qvel,
                &ws.rk_zero_acc,
                params.gravity_world,
                &ws.rk_zero_wrench,
                articulated_ws,
            )?;
            ws.rk_dv[0].copy_from_slice(inv.generalized_force);
            differentiate_pos_into(model, params.qpos_ref, qpos, 1.0, &mut ws.rk_disp_passive)?;
            differentiate_pos_into(model, params.qpos_des, qpos, 1.0, &mut ws.rk_disp_act)?;
            for i in 0..nv {
                let qp = -params.passive_stiffness[i] * ws.rk_disp_passive[i]
                    - params.passive_damping[i] * qvel[i];
                let qa = -params.act_stiffness[i] * ws.rk_disp_act[i]
                    - params.act_damping[i] * qvel[i];
                ws.rhs_eff[i] = params.qfrc_applied[i] + qp + qa - ws.rk_dv[0][i];
                ws.tmp_vec_b[i] = params.passive_damping[i] + params.act_damping[i];
            }
            let DiscreteMetricWorkspace {
                pattern,
                rhs_eff,
                tmp_vec_a,
                tmp_vec_b,
                qacc,
                unsym_ws,
                ..
            } = ws;
            let uws = unsym_ws
                .get_or_insert_with(|| UnsymImplicitWorkspace::from_pattern(model, pattern));
            solve_unsymmetric_implicit_acc_into(
                model,
                params.base,
                qpos,
                qvel,
                h,
                rhs_eff,
                tmp_vec_b,
                false,
                &[],
                &[],
                None,
                articulated_ws,
                uws,
                qacc,
            )?;
            for i in 0..nv {
                qvel_next[i] = qvel[i] + h * qacc[i];
            }
            check_slice_finite("qvel_next", qvel_next)?;
            integrate_pos_into(model, qpos, qvel_next, h, qpos_next)?;
            let mut kinetic_change_j = 0.0;
            uws.mass.mul_vec_into(qacc, tmp_vec_a)?;
            for i in 0..nv {
                kinetic_change_j += 0.5 * h * (qvel[i] + qvel_next[i]) * tmp_vec_a[i];
            }
            let mut phys_diss = 0.0;
            for i in 0..nv {
                let v1 = qvel_next[i];
                phys_diss += h * (params.passive_damping[i].max(0.0) + params.act_damping[i].max(0.0)) * v1 * v1;
            }
            let scale = (kinetic_change_j.abs() + phys_diss.abs()).max(1.0);
            Ok(Receipt {
                stored_change_j: kinetic_change_j,
                dissipated_j: phys_diss,
                numerical_loss_j: 0.0,
                entropy_generated_j_per_k: 0.0,
                energy_tolerance_j: 16.0 * f64::EPSILON * scale,
                residual: 0.0,
                tolerance: DEFAULT_CONSTRAINT_TOL,
            })
        }
        ArticulatedIntegrator::ExplicitLieMidpoint | ArticulatedIntegrator::Rkmk4 => {
            if !params.constraints.is_empty() {
                return Err(DiscreteMetricError::UnsupportedIntegrator {
                    integrator: params.integrator,
                });
            }
            // Capture initial kinetic + linear spring energy (zero allocations).
            super::tree_sparse::crba_into(model, qpos, articulated_ws, &mut ws.raw_mass)?;
            ws.raw_mass.mul_vec_into(qvel, &mut ws.tmp_vec_a)?;
            let mut ke0 = 0.0;
            for i in 0..nv {
                ke0 += 0.5 * qvel[i] * ws.tmp_vec_a[i];
            }
            differentiate_pos_into(model, params.qpos_ref, qpos, 1.0, &mut ws.rk_disp_passive)?;
            differentiate_pos_into(model, params.qpos_des, qpos, 1.0, &mut ws.rk_disp_act)?;
            let mut pe0 = 0.0;
            for i in 0..nv {
                let up = ws.rk_disp_passive[i];
                let ua = ws.rk_disp_act[i];
                pe0 += 0.5 * params.passive_stiffness[i].max(0.0) * up * up
                    + 0.5 * params.act_stiffness[i].max(0.0) * ua * ua;
            }

            // Split disjoint scratch borrows on `ws` so explicit lanes allocate ZERO heap memory.
            let DiscreteMetricWorkspace {
                raw_mass,
                metric_factor,
                rhs_eff,
                rk_q_stage,
                rk_u_stage,
                rk_v_stage,
                rk_du,
                rk_dv,
                rk_zero_acc,
                rk_zero_wrench,
                rk_disp_passive,
                rk_disp_act,
                ..
            } = ws;

            let base = params.base;
            let gravity = params.gravity_world;
            let qref = params.qpos_ref;
            let qdes = params.qpos_des;
            let tau_app = params.qfrc_applied;
            let kp_s = params.passive_stiffness;
            let dp_s = params.passive_damping;
            let ka_s = params.act_stiffness;
            let da_s = params.act_damping;

            let mut eval =
                |q: &[f64], v: &[f64], a_out: &mut [f64]| -> Result<(), DiscreteMetricError> {
                    rk_zero_acc.fill(0.0);
                    let inv = inverse_dynamics_into(
                        model,
                        base,
                        q,
                        v,
                        rk_zero_acc,
                        gravity,
                        rk_zero_wrench,
                        articulated_ws,
                    )?;
                    differentiate_pos_into(model, qref, q, 1.0, rk_disp_passive)?;
                    differentiate_pos_into(model, qdes, q, 1.0, rk_disp_act)?;
                    for i in 0..nv {
                        rhs_eff[i] = tau_app[i]
                            - kp_s[i] * rk_disp_passive[i]
                            - dp_s[i] * v[i]
                            - ka_s[i] * rk_disp_act[i]
                            - da_s[i] * v[i]
                            - inv.generalized_force[i];
                    }
                    super::tree_sparse::crba_into(model, q, articulated_ws, raw_mass)?;
                    metric_factor.factor_into(raw_mass)?;
                    metric_factor.solve_into(rhs_eff, a_out)?;
                    Ok(())
                };

            let h = params.timestep;
            let half = 0.5 * h;
            if params.integrator == ArticulatedIntegrator::ExplicitLieMidpoint {
                eval(qpos, qvel, &mut rk_dv[0])?;
                check_slice_finite("explicit_midpoint.a1", &rk_dv[0])?;
                for i in 0..nv {
                    rk_v_stage[i] = qvel[i] + half * rk_dv[0][i];
                }
                integrate_pos_into(model, qpos, qvel, half, rk_q_stage)?;
                eval(rk_q_stage, rk_v_stage, &mut rk_dv[1])?;
                check_slice_finite("explicit_midpoint.a_mid", &rk_dv[1])?;
                for i in 0..nv {
                    qvel_next[i] = qvel[i] + h * rk_dv[1][i];
                }
                check_slice_finite("explicit_midpoint.qvel_next", qvel_next)?;
                integrate_pos_into(model, qpos, rk_v_stage, h, qpos_next)?;
            } else {
                rk_du[0].copy_from_slice(qvel);
                eval(qpos, qvel, &mut rk_dv[0])?;
                check_slice_finite("rkmk4.dv1", &rk_dv[0])?;

                for i in 0..nv {
                    rk_u_stage[i] = half * rk_du[0][i];
                    rk_v_stage[i] = qvel[i] + half * rk_dv[0][i];
                }
                compose_rkmk4_chart(model, qpos, rk_u_stage, rk_q_stage)?;
                eval_rkmk4_chart_rate(model, rk_u_stage, rk_v_stage, &mut rk_du[1])?;
                eval(rk_q_stage, rk_v_stage, &mut rk_dv[1])?;
                check_slice_finite("rkmk4.dv2", &rk_dv[1])?;

                for i in 0..nv {
                    rk_u_stage[i] = half * rk_du[1][i];
                    rk_v_stage[i] = qvel[i] + half * rk_dv[1][i];
                }
                compose_rkmk4_chart(model, qpos, rk_u_stage, rk_q_stage)?;
                eval_rkmk4_chart_rate(model, rk_u_stage, rk_v_stage, &mut rk_du[2])?;
                eval(rk_q_stage, rk_v_stage, &mut rk_dv[2])?;
                check_slice_finite("rkmk4.dv3", &rk_dv[2])?;

                for i in 0..nv {
                    rk_u_stage[i] = h * rk_du[2][i];
                    rk_v_stage[i] = qvel[i] + h * rk_dv[2][i];
                }
                compose_rkmk4_chart(model, qpos, rk_u_stage, rk_q_stage)?;
                eval_rkmk4_chart_rate(model, rk_u_stage, rk_v_stage, &mut rk_du[3])?;
                eval(rk_q_stage, rk_v_stage, &mut rk_dv[3])?;
                check_slice_finite("rkmk4.dv4", &rk_dv[3])?;

                let w1 = h / 6.0;
                let w2 = h / 3.0;
                for i in 0..nv {
                    rk_u_stage[i] =
                        w1 * rk_du[0][i] + w2 * rk_du[1][i] + w2 * rk_du[2][i] + w1 * rk_du[3][i];
                    qvel_next[i] = qvel[i]
                        + w1 * rk_dv[0][i]
                        + w2 * rk_dv[1][i]
                        + w2 * rk_dv[2][i]
                        + w1 * rk_dv[3][i];
                }
                check_slice_finite("rkmk4.qvel_next", qvel_next)?;
                compose_rkmk4_chart(model, qpos, rk_u_stage, qpos_next)?;
            }

            ws.stage = MetricStage::Idle;
            ws.backend = FactorBackend::None;
            // Compute post-step kinetic + linear spring energy change.
            super::tree_sparse::crba_into(model, qpos_next, articulated_ws, &mut ws.raw_mass)?;
            ws.raw_mass.mul_vec_into(qvel_next, &mut ws.tmp_vec_a)?;
            let mut ke1 = 0.0;
            for i in 0..nv {
                ke1 += 0.5 * qvel_next[i] * ws.tmp_vec_a[i];
            }
            differentiate_pos_into(
                model,
                params.qpos_ref,
                qpos_next,
                1.0,
                &mut ws.rk_disp_passive,
            )?;
            differentiate_pos_into(model, params.qpos_des, qpos_next, 1.0, &mut ws.rk_disp_act)?;
            let mut pe1 = 0.0;
            for i in 0..nv {
                let up = ws.rk_disp_passive[i];
                let ua = ws.rk_disp_act[i];
                pe1 += 0.5 * params.passive_stiffness[i].max(0.0) * up * up
                    + 0.5 * params.act_stiffness[i].max(0.0) * ua * ua;
            }
            let stored_change_j = (ke1 - ke0) + (pe1 - pe0);
            let mut work_est = 0.0;
            let mut diss_est = 0.0;
            for i in 0..nv {
                let vm = 0.5 * (qvel[i] + qvel_next[i]);
                work_est += params.timestep * vm * params.qfrc_applied[i];
                diss_est += params.timestep
                    * (params.passive_damping[i].max(0.0) + params.act_damping[i].max(0.0))
                    * vm
                    * vm;
            }
            let numerical_loss_j = (work_est - diss_est) - stored_change_j;
            let scale = (ke0.abs() + ke1.abs() + pe0.abs() + pe1.abs()).max(1.0);
            Ok(Receipt {
                stored_change_j,
                dissipated_j: diss_est,
                numerical_loss_j,
                entropy_generated_j_per_k: 0.0,
                energy_tolerance_j: 16.0 * f64::EPSILON * scale,
                residual: 0.0,
                tolerance: 0.0,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Internal deterministic math & validation helpers
// ---------------------------------------------------------------------------

fn apply_gyro_patches_raw(
    free_subtrees: &[StandaloneFreeSubtree],
    free_decoupled: &[bool],
    free_mhat: &[[f64; 36]],
    rhs_eff: &[f64],
    qacc: &mut [f64],
) -> Result<usize, DiscreteMetricError> {
    let mut patched = 0usize;
    for (slot, subtree) in free_subtrees.iter().enumerate() {
        if !free_decoupled[slot] {
            continue;
        }
        let adr = subtree.dof_adr;
        let mhat = free_mhat[slot];
        let mut lu = mhat;
        let mut pivot = [0usize; 6];
        factor_lu_6x6(&mut lu, &mut pivot).map_err(|row| {
            DiscreteMetricError::SingularGyroBlock {
                link: subtree.root_link,
                dof_start: adr,
                row,
            }
        })?;
        let b6: [f64; 6] = core::array::from_fn(|r| rhs_eff[adr + r]);
        let mut x6 = solve_lu_6x6(&lu, &pivot, &b6);
        let ax6 = mul_6x6_vec(&mhat, &x6);
        let res6: [f64; 6] = core::array::from_fn(|r| b6[r] - ax6[r]);
        let dx6 = solve_lu_6x6(&lu, &pivot, &res6);
        for r in 0..6 {
            let refined = x6[r] + dx6[r];
            if refined.is_finite() {
                x6[r] = refined;
            }
        }
        qacc[adr..adr + 6].copy_from_slice(&x6);
        patched += 1;
    }
    Ok(patched)
}

#[allow(clippy::too_many_lines)]
fn compute_discrete_energy_ledger(
    qvel: &[f64],
    qvel_next: &[f64],
    inputs: &DiscreteMetricInputs<'_>,
    ws: &mut DiscreteMetricWorkspace,
) -> Result<DiscreteEnergyLedger, DiscreteMetricError> {
    let nv = ws.nv;
    let h = inputs.timestep;
    let hh = h * h;
    let sign_k = if inputs.integrator.includes_stiffness_metric() {
        1.0
    } else {
        -1.0
    };

    ws.raw_mass.mul_vec_into(qvel, &mut ws.tmp_vec_a)?;
    ws.raw_mass.mul_vec_into(qvel_next, &mut ws.tmp_vec_b)?;
    let mut kinetic_before_j = 0.0;
    let mut kinetic_after_j = 0.0;
    for i in 0..nv {
        kinetic_before_j += 0.5 * qvel[i] * ws.tmp_vec_a[i];
        kinetic_after_j += 0.5 * qvel_next[i] * ws.tmp_vec_b[i];
    }

    ws.raw_mass.mul_vec_into(&ws.qacc, &mut ws.tmp_vec_a)?;
    let mut kinetic_change_j = 0.0;
    let mut num_loss_m = 0.0;
    for i in 0..nv {
        let ma_i = ws.tmp_vec_a[i];
        kinetic_change_j += 0.5 * h * (qvel[i] + qvel_next[i]) * ma_i;
        num_loss_m += 0.5 * hh * ws.qacc[i] * ma_i;
    }

    let mut spring_passive_change_j = 0.0;
    let mut spring_act_change_j = 0.0;
    let mut physical_dissipation_j = 0.0;
    let mut num_loss_k = 0.0;
    let mut external_work_j = 0.0;
    let mut constraint_work_j = 0.0;
    let mut bias_work_j = 0.0;

    for i in 0..nv {
        if !ws.dof_awake[i] {
            continue;
        }
        let v0 = qvel[i];
        let v1 = qvel_next[i];

        let mut f_explicit = inputs.qfrc_applied[i]
            + inputs.qfrc_passive_other[i]
            + inputs.qfrc_act_other[i]
            + ws.qfrc_constraint[i]
            - inputs.qfrc_bias[i];
        constraint_work_j += h * v1 * ws.qfrc_constraint[i];
        bias_work_j -= h * v1 * inputs.qfrc_bias[i];

        let kp = inputs.passive_stiffness[i];
        if kp > 0.0 {
            let u0 = inputs.passive_displacement[i];
            spring_passive_change_j += 0.5 * h * (2.0 * u0 + h * v1) * kp * v1;
            num_loss_k += sign_k * 0.5 * hh * kp * v1 * v1;
        } else if kp < 0.0 {
            f_explicit -= kp * inputs.passive_displacement[i];
        }

        let dp = inputs.passive_damping[i];
        if dp > 0.0 {
            physical_dissipation_j += h * dp * v1 * v1;
        } else if dp < 0.0 {
            f_explicit -= dp * v0;
        }

        let ka = inputs.act_stiffness[i];
        if ka > 0.0 {
            let u0 = inputs.act_displacement[i];
            spring_act_change_j += 0.5 * h * (2.0 * u0 + h * v1) * ka * v1;
            num_loss_k += sign_k * 0.5 * hh * ka * v1 * v1;
        } else if ka < 0.0 {
            f_explicit -= ka * inputs.act_displacement[i];
        }

        let da = inputs.act_damping[i];
        if da > 0.0 {
            physical_dissipation_j += h * da * v1 * v1;
        } else if da < 0.0 {
            f_explicit -= da * v0;
        }

        external_work_j += h * v1 * f_explicit;
    }

    for coupling in inputs.cross_couplings {
        let jv0 = sparse_dot(coupling.dof_indices, coupling.jacobian, qvel);
        let jv1 = sparse_dot(coupling.dof_indices, coupling.jacobian, qvel_next);
        let a = coupling.armature;
        if a > 0.0 {
            let ja = sparse_dot(coupling.dof_indices, coupling.jacobian, &ws.qacc);
            kinetic_before_j += 0.5 * a * jv0 * jv0;
            kinetic_after_j += 0.5 * a * jv1 * jv1;
            kinetic_change_j += 0.5 * h * (jv0 + jv1) * (a * ja);
            num_loss_m += 0.5 * hh * a * ja * ja;
        }
        let k = coupling.stiffness;
        if k > 0.0 {
            let du = 0.5 * h * (2.0 * coupling.displacement + h * jv1) * k * jv1;
            if coupling.is_actuation {
                spring_act_change_j += du;
            } else {
                spring_passive_change_j += du;
            }
            num_loss_k += sign_k * 0.5 * hh * k * jv1 * jv1;
        } else if k < 0.0 {
            external_work_j += h * jv1 * (-k * coupling.displacement);
        }

        let d = coupling.damping;
        if d > 0.0 {
            physical_dissipation_j += h * d * jv1 * jv1;
        } else if d < 0.0 {
            external_work_j += h * jv1 * (-d * jv0);
        }
    }

    let mut gyro_numerical_loss_j = 0.0;
    for (slot, subtree) in ws.free_subtrees.iter().enumerate() {
        if !ws.free_decoupled[slot] {
            continue;
        }
        let adr = subtree.dof_adr;
        let a6: [f64; 6] = core::array::from_fn(|r| ws.qacc[adr + r]);
        let ba6 = mul_6x6_vec(&ws.free_bias_jac[slot], &a6);
        for r in 0..6 {
            gyro_numerical_loss_j += hh * qvel_next[adr + r] * ba6[r];
        }
    }

    let stored_change_j = kinetic_change_j + spring_passive_change_j + spring_act_change_j;
    let numerical_loss_j = num_loss_m + num_loss_k + gyro_numerical_loss_j;
    let energy_residual_j =
        stored_change_j - (external_work_j - physical_dissipation_j - numerical_loss_j);
    let scale = (kinetic_before_j.abs()
        + kinetic_after_j.abs()
        + spring_passive_change_j.abs()
        + spring_act_change_j.abs()
        + external_work_j.abs()
        + physical_dissipation_j.abs()
        + numerical_loss_j.abs())
    .max(1.0);
    let energy_tolerance_j = 16.0 * f64::EPSILON * scale;

    Ok(DiscreteEnergyLedger {
        kinetic_before_j,
        kinetic_after_j,
        kinetic_change_j,
        spring_passive_change_j,
        spring_act_change_j,
        stored_change_j,
        external_work_j,
        constraint_work_j,
        bias_work_j,
        physical_dissipation_j,
        gyro_numerical_loss_j,
        numerical_loss_j,
        energy_residual_j,
        energy_tolerance_j,
    })
}

fn coupling_metric_weight(coupling: &CrossBranchCoupling<'_>, h: f64, include_k: bool) -> f64 {
    let a_pos = coupling.armature.max(0.0);
    let k_pos = if include_k {
        coupling.stiffness.max(0.0)
    } else {
        0.0
    };
    let d_pos = coupling.damping.max(0.0);
    a_pos + h * d_pos + h * h * k_pos
}

fn find_csr_slot(pattern: &TreeSparsityPattern, row: usize, col: usize) -> Option<usize> {
    let start = pattern.row_adr()[row];
    let end = start + pattern.row_nnz()[row];
    pattern.col_ind()[start..end]
        .binary_search(&col)
        .ok()
        .map(|offset| start + offset)
}

fn sparse_dot(indices: &[usize], values: &[f64], vec: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&idx, &val) in indices.iter().zip(values) {
        sum += val * vec[idx];
    }
    sum
}

fn factor_cholesky_dense(
    n: usize,
    matrix: &[f64],
    chol: &mut [f64],
) -> Result<(), DiscreteMetricError> {
    for i in 0..n {
        let row_i = i * n;
        for j in 0..=i {
            let row_j = j * n;
            let mut sum = matrix[row_i + j];
            for k in 0..j {
                sum -= chol[row_i + k] * chol[row_j + k];
            }
            if i == j {
                if !sum.is_finite() || sum < MIN_CHOLESKY_PIVOT {
                    return Err(DiscreteMetricError::NotPositiveDefinite {
                        index: i,
                        pivot: sum,
                    });
                }
                chol[row_i + j] = det::sqrt(sum);
            } else {
                chol[row_i + j] = sum / chol[row_j + j];
            }
        }
    }
    Ok(())
}

fn solve_cholesky_dense(n: usize, chol: &[f64], rhs: &[f64], out: &mut [f64]) {
    for i in 0..n {
        let row_i = i * n;
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= chol[row_i + k] * out[k];
        }
        out[i] = sum / chol[row_i + i];
    }
    for i in (0..n).rev() {
        let mut sum = out[i];
        for k in (i + 1)..n {
            sum -= chol[k * n + i] * out[k];
        }
        out[i] = sum / chol[i * n + i];
    }
}

fn solve_symmetric_borrowed_masked(
    nv: usize,
    backend: FactorBackend,
    tree_factor: &TreeSparseFactor,
    dense_chol: &[f64],
    rhs: &[f64],
    dof_awake: Option<&[bool]>,
    out: &mut [f64],
) -> Result<(), DiscreteMetricError> {
    match backend {
        FactorBackend::TreeSparseLdlt => {
            if let Some(mask) = dof_awake {
                tree_factor.solve_into_masked(rhs, mask, out)?;
            } else {
                tree_factor.solve_into(rhs, out)?;
            }
            Ok(())
        }
        FactorBackend::DenseCholesky => {
            solve_cholesky_dense(nv, dense_chol, rhs, out);
            if let Some(mask) = dof_awake {
                for (i, &awake) in mask.iter().enumerate() {
                    if !awake {
                        out[i] = 0.0;
                    }
                }
            }
            check_slice_finite("solve.out", out)
        }
        FactorBackend::None => Err(DiscreteMetricError::InvalidStageOrder {
            expected: "ActuationFactored",
            actual: MetricStage::Idle,
        }),
    }
}

fn max_dual_rows_for_bytes(max_dual_bytes: usize) -> usize {
    let pair_bytes = 2 * core::mem::size_of::<f64>();
    let max_entries = max_dual_bytes / pair_bytes;
    // Exact integer floor(sqrt(max_entries)) avoiding float precision loss above 2^53.
    let mut lo = 0usize;
    let mut hi = (max_entries.min(usize::MAX)).min(1usize << (usize::BITS / 2 - 1));
    while hi.checked_mul(hi).is_some_and(|sq| sq < max_entries) {
        lo = hi;
        match hi.checked_mul(2) {
            Some(next) => hi = next,
            None => {
                hi = usize::MAX;
                break;
            }
        }
    }
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if mid.checked_mul(mid).is_some_and(|sq| sq <= max_entries) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn checked_dual_matrix_len(
    max_constraints: usize,
    max_dual_bytes: usize,
    dual_cap_rows: usize,
) -> Result<usize, DiscreteMetricError> {
    let entries =
        max_constraints
            .checked_mul(max_constraints)
            .ok_or(DiscreteMetricError::CapacityExceeded {
                field: "dual_a",
                required: max_constraints,
                capacity: dual_cap_rows,
            })?;
    let bytes = entries
        .checked_mul(2 * core::mem::size_of::<f64>())
        .ok_or(DiscreteMetricError::CapacityExceeded {
            field: "dual_a",
            required: max_constraints,
            capacity: dual_cap_rows,
        })?;
    if bytes > max_dual_bytes {
        return Err(DiscreteMetricError::CapacityExceeded {
            field: "dual_a",
            required: max_constraints,
            capacity: dual_cap_rows,
        });
    }
    Ok(entries)
}

/// Strictly-SPD box-constrained QP solver shared across `discrete_metric` and
/// `derivatives`: `min_{lo <= f <= hi} 0.5 fᵀ A f - bᵀ f`.
///
/// Delegates to `fs_solver::box_qp::solve_box_qp` (MuJoCo projected-Newton with
/// incremental rank-1 Cholesky updates, warmstartable from `force`, zero warm heap
/// allocations), followed by an exact projected KKT check and automatic PGS polish
/// fallback only if the KKT residual still exceeds `0.1 * tol * f_scale`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_box_qp_spd_bounds(
    nc: usize,
    a: &[f64],
    b: &[f64],
    bounds: impl Fn(usize) -> (f64, f64),
    tol: f64,
    warm_start: bool,
    force: &mut [f64],
    g_buf: &mut [f64],
    lo_buf: &mut [f64],
    hi_buf: &mut [f64],
    box_qp_ws: &mut BoxQpWorkspace,
) -> Result<(usize, BoxQpReport), DiscreteMetricError> {
    let mut min_diag = 1.0_f64;
    for i in 0..nc {
        let (lo, hi) = bounds(i);
        g_buf[i] = -b[i];
        lo_buf[i] = lo;
        hi_buf[i] = hi;
        if !warm_start {
            force[i] = 0.0_f64.clamp(lo, hi);
        } else if !force[i].is_finite() {
            force[i] = 0.0_f64.clamp(lo, hi);
        } else {
            force[i] = force[i].clamp(lo, hi);
        }
        let d = a[i * nc + i];
        if d > 0.0 && d < min_diag {
            min_diag = d;
        }
    }

    // Scale gradient tolerance with min_diag so |grad_i| / R_eff_i stays strictly below `tol`.
    let grad_tol = (0.01 * tol * min_diag).clamp(1.0e-18, 1.0e-10);
    let opts = BoxQpOptions {
        max_iter: (4 * nc).clamp(64, 512),
        min_grad_sq: grad_tol * grad_tol,
        min_pivot: MIN_CHOLESKY_PIVOT,
        ..BoxQpOptions::default()
    };

    let rep = solve_box_qp(
        &a[..nc * nc],
        &g_buf[..nc],
        Some(&lo_buf[..nc]),
        Some(&hi_buf[..nc]),
        opts,
        &mut force[..nc],
        box_qp_ws,
    )
    .map_err(|err| match err {
        BoxQpError::NonFiniteInput { field } => DiscreteMetricError::NonFinite { field, index: 0 },
        _ => DiscreteMetricError::NotPositiveDefinite {
            index: 0,
            pivot: 0.0,
        },
    })?;

    if rep.status == BoxQpStatus::NotSpd {
        return Err(DiscreteMetricError::NotPositiveDefinite {
            index: 0,
            pivot: 0.0,
        });
    }

    let mut total_iters = rep.iterations;

    // Verify projected KKT residual directly so stiff/ill-scaled rows never escape
    // tolerance, while skipping PGS polish completely whenever projected-Newton
    // already hit the KKT target.
    let mut f_scale = 1.0_f64;
    for &v in &force[..nc] {
        f_scale = f_scale.max(v.abs());
    }
    let mut max_kkt = 0.0_f64;
    for i in 0..nc {
        let mut sum = b[i];
        for j in 0..nc {
            if j != i {
                sum -= a[i * nc + j] * force[j];
            }
        }
        let updated = (sum / a[i * nc + i]).clamp(lo_buf[i], hi_buf[i]);
        max_kkt = max_kkt.max((updated - force[i]).abs());
    }
    let needs_polish = max_kkt > 0.1 * tol * f_scale;

    if needs_polish {
        let max_pgs = (200 * nc).clamp(256, 4096);
        for _ in 0..max_pgs {
            total_iters += 1;
            let mut max_delta = 0.0_f64;
            let mut f_scale = 1.0_f64;
            for i in 0..nc {
                let diag = a[i * nc + i];
                let mut sum = b[i];
                for j in 0..nc {
                    if j != i {
                        sum -= a[i * nc + j] * force[j];
                    }
                }
                let updated = (sum / diag).clamp(lo_buf[i], hi_buf[i]);
                max_delta = max_delta.max((updated - force[i]).abs());
                force[i] = updated;
                f_scale = f_scale.max(updated.abs());
            }
            if max_delta <= 0.01 * tol * f_scale {
                break;
            }
        }
    }

    Ok((total_iters, rep))
}

fn compose_rkmk4_chart(
    model: &ArticulatedModel,
    q0: &[f64],
    u: &[f64],
    out: &mut [f64],
) -> Result<(), DiscreteMetricError> {
    for (link_idx, link) in model.links().iter().enumerate() {
        let (Some(qa), Some(va)) = (model.qpos_adr(link_idx), model.dof_index(link_idx)) else {
            continue;
        };
        match link.joint().kind() {
            JointKind::Fixed => {}
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                out[qa] = q0[qa] + u[va];
            }
            JointKind::Ball => {
                let r = Vec3::new(u[va], u[va + 1], u[va + 2]);
                check_rkmk4_radius(link_idx, r)?;
                let q_next = compose_quat_body_exp(link_idx, &q0[qa..qa + 4], r)?;
                out[qa..qa + 4].copy_from_slice(&q_next);
            }
            JointKind::Free => {
                out[qa] = q0[qa] + u[va];
                out[qa + 1] = q0[qa + 1] + u[va + 1];
                out[qa + 2] = q0[qa + 2] + u[va + 2];
                let r = Vec3::new(u[va + 3], u[va + 4], u[va + 5]);
                check_rkmk4_radius(link_idx, r)?;
                let q_next = compose_quat_body_exp(link_idx, &q0[qa + 3..qa + 7], r)?;
                out[qa + 3..qa + 7].copy_from_slice(&q_next);
            }
        }
    }
    check_slice_finite("rkmk4.q_stage", out)
}

fn eval_rkmk4_chart_rate(
    model: &ArticulatedModel,
    u: &[f64],
    v: &[f64],
    du_out: &mut [f64],
) -> Result<(), DiscreteMetricError> {
    for (link_idx, link) in model.links().iter().enumerate() {
        let Some(va) = model.dof_index(link_idx) else {
            continue;
        };
        match link.joint().kind() {
            JointKind::Fixed => {}
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                du_out[va] = v[va];
            }
            JointKind::Ball => {
                let r = Vec3::new(u[va], u[va + 1], u[va + 2]);
                check_rkmk4_radius(link_idx, r)?;
                let omega = Vec3::new(v[va], v[va + 1], v[va + 2]);
                let rate = so3_dexp_inv(r, omega)?;
                du_out[va] = rate.x;
                du_out[va + 1] = rate.y;
                du_out[va + 2] = rate.z;
            }
            JointKind::Free => {
                du_out[va] = v[va];
                du_out[va + 1] = v[va + 1];
                du_out[va + 2] = v[va + 2];
                let r = Vec3::new(u[va + 3], u[va + 4], u[va + 5]);
                check_rkmk4_radius(link_idx, r)?;
                let omega = Vec3::new(v[va + 3], v[va + 4], v[va + 5]);
                let rate = so3_dexp_inv(r, omega)?;
                du_out[va + 3] = rate.x;
                du_out[va + 4] = rate.y;
                du_out[va + 5] = rate.z;
            }
        }
    }
    check_slice_finite("rkmk4.du", du_out)
}

fn check_rkmk4_radius(link: usize, r: Vec3) -> Result<(), DiscreteMetricError> {
    let sq = r.dot(r);
    if !sq.is_finite() {
        return Err(DiscreteMetricError::NonFinite {
            field: "rkmk4.rotation_vector",
            index: link,
        });
    }
    if sq >= PI * PI {
        return Err(DiscreteMetricError::Rkmk4ChartRadiusExceeded {
            link,
            angle_rad: det::sqrt(sq),
            limit_rad: PI,
        });
    }
    Ok(())
}

fn compose_quat_body_exp(
    link: usize,
    q_slice: &[f64],
    increment: Vec3,
) -> Result<[f64; 4], DiscreteMetricError> {
    let base = So3::try_from_quat(Quat {
        w: q_slice[0],
        x: q_slice[1],
        y: q_slice[2],
        z: q_slice[3],
    })
    .map_err(|_| {
        DiscreteMetricError::Articulated(ArticulatedError::InvalidQuaternion {
            link,
            norm_squared: q_slice[0] * q_slice[0]
                + q_slice[1] * q_slice[1]
                + q_slice[2] * q_slice[2]
                + q_slice[3] * q_slice[3],
        })
    })?;
    let next = base
        .body_plus(So3Tangent::new(increment))
        .map_err(LieStepError::from)?;
    let Quat { w, x, y, z } = *next.as_quat();
    let norm = det::sqrt(w * w + x * x + y * y + z * z);
    if !norm.is_finite() || norm <= 0.0 {
        return Err(DiscreteMetricError::NonFinite {
            field: "rkmk4.quat_norm",
            index: link,
        });
    }
    let inv = 1.0 / norm;
    let mut arr = [w * inv, x * inv, y * inv, z * inv];
    let flip = arr[0] < 0.0
        || (arr[0] == 0.0
            && (arr[1] < 0.0
                || (arr[1] == 0.0 && (arr[2] < 0.0 || (arr[2] == 0.0 && arr[3] < 0.0)))));
    if flip {
        for c in &mut arr {
            *c = -*c;
        }
    }
    Ok(arr)
}

fn validate_coupling(
    coupling: &CrossBranchCoupling<'_>,
    nv: usize,
) -> Result<(), DiscreteMetricError> {
    if coupling.dof_indices.len() != coupling.jacobian.len() {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "cross_coupling.jacobian",
            expected: coupling.dof_indices.len(),
            actual: coupling.jacobian.len(),
        });
    }
    if !coupling.displacement.is_finite() {
        return Err(DiscreteMetricError::NonFinite {
            field: "cross_coupling.displacement",
            index: 0,
        });
    }
    if !coupling.armature.is_finite() {
        return Err(DiscreteMetricError::NonFinite {
            field: "cross_coupling.armature",
            index: 0,
        });
    }
    if coupling.armature < 0.0 {
        return Err(DiscreteMetricError::InvalidConstraint {
            row: 0,
            reason: "cross_coupling.armature must be >= 0",
        });
    }
    if !coupling.stiffness.is_finite() {
        return Err(DiscreteMetricError::NonFinite {
            field: "cross_coupling.stiffness",
            index: 0,
        });
    }
    if !coupling.damping.is_finite() {
        return Err(DiscreteMetricError::NonFinite {
            field: "cross_coupling.damping",
            index: 0,
        });
    }
    for (k, (&dof, &jac)) in coupling
        .dof_indices
        .iter()
        .zip(coupling.jacobian)
        .enumerate()
    {
        if dof >= nv {
            return Err(DiscreteMetricError::IndexOutOfRange {
                field: "cross_coupling.dof_indices",
                index: dof,
                limit: nv,
            });
        }
        if !jac.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "cross_coupling.jacobian",
                index: k,
            });
        }
    }
    Ok(())
}

fn validate_constraint_row(
    row_idx: usize,
    row: &CompliantConstraintRow<'_>,
    nv: usize,
) -> Result<(), DiscreteMetricError> {
    if row.dof_indices.len() != row.jacobian.len() {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "constraint.jacobian",
            expected: row.dof_indices.len(),
            actual: row.jacobian.len(),
        });
    }
    if !row.reference_accel.is_finite() {
        return Err(DiscreteMetricError::InvalidConstraint {
            row: row_idx,
            reason: "reference_accel must be finite",
        });
    }
    if row.force_lower.is_nan() || row.force_upper.is_nan() || row.force_lower > row.force_upper {
        return Err(DiscreteMetricError::InvalidConstraint {
            row: row_idx,
            reason: "force bounds must satisfy force_lower <= force_upper without NaN",
        });
    }
    for (k, (&dof, &jac)) in row.dof_indices.iter().zip(row.jacobian).enumerate() {
        if dof >= nv {
            return Err(DiscreteMetricError::IndexOutOfRange {
                field: "constraint.dof_indices",
                index: dof,
                limit: nv,
            });
        }
        if !jac.is_finite() {
            return Err(DiscreteMetricError::NonFinite {
                field: "constraint.jacobian",
                index: k,
            });
        }
    }
    Ok(())
}

fn check_positive_dt(dt: f64) -> Result<(), DiscreteMetricError> {
    if dt.is_finite() && dt > 0.0 {
        Ok(())
    } else {
        Err(DiscreteMetricError::InvalidTimeStep { dt })
    }
}

fn check_len(
    field: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), DiscreteMetricError> {
    if actual == expected {
        Ok(())
    } else {
        Err(DiscreteMetricError::LengthMismatch {
            field,
            expected,
            actual,
        })
    }
}

fn check_slice_finite(field: &'static str, slice: &[f64]) -> Result<(), DiscreteMetricError> {
    for (index, &val) in slice.iter().enumerate() {
        if !val.is_finite() {
            return Err(DiscreteMetricError::NonFinite { field, index });
        }
    }
    Ok(())
}

fn check_len_finite(
    field: &'static str,
    slice: &[f64],
    expected: usize,
) -> Result<(), DiscreteMetricError> {
    check_len(field, slice.len(), expected)?;
    check_slice_finite(field, slice)
}

// ---------------------------------------------------------------------------
// Warmstarted `qacc_smooth` skip eligibility guard (MuJoCo `mj_effSkipQaccSmooth`, H3)
// ---------------------------------------------------------------------------

/// Constraint solver flavor evaluated by [`can_skip_qacc_smooth`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimalSolveFlavor {
    /// Primal Newton solver.
    Newton,
    /// Primal Conjugate Gradient solver.
    ConjugateGradient,
    /// Dual PGS or Box-QP solver (always requires `qacc_smooth` for `b = -(J a0 - aref)`).
    Dual,
}

/// Minimal flex-body descriptor needed for the 1D DER bending-rod CG guard in
/// [`can_skip_qacc_smooth`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlexRodDescriptor {
    /// Topological flex dimension (`1` = rod/cable, `2` = cloth/shell, `3` = solid).
    pub flex_dim: u8,
    /// Whether this flex carries active bending stiffness (e.g. 1D DER curvature energy).
    pub has_bending: bool,
    /// Whether all vertices of this flex are rigidly constrained to a single body.
    pub rigid: bool,
}

/// Decision inputs for [`can_skip_qacc_smooth`] (MuJoCo `engine_metric.c:4228-4259`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QaccSmoothSkipQuery<'a> {
    /// Whether the discrete effective metric (`M + h D+ + h² K+`) is active.
    pub effective_metric_active: bool,
    /// Active constraint solver flavor.
    pub solver: PrimalSolveFlavor,
    /// Whether solver warmstarting is enabled in configuration.
    pub warmstart_enabled: bool,
    /// Whether a finite warmstart vector `initial_qacc` is actually available for this step.
    pub has_warmstart_vector: bool,
    /// Whether barrier-free AL IPC is active (always requires `qacc_smooth`).
    pub ipc_enabled: bool,
    /// Solver inner iteration cap (`must be > 0`).
    pub max_iterations: usize,
    /// Total scalar constraint rows (`must be > 0`).
    pub num_constraints: usize,
    /// Whether *dual* (non-primal) NoSlip post-processing is active (`noslip_iterations > 0 && !primal_noslip`).
    pub dual_noslip_enabled: bool,
    /// Deformable flex descriptors present in the scene (for the 1D DER bending rod CG guard).
    pub flex_bodies: &'a [FlexRodDescriptor],
    /// Total generalized DoF count `nv`.
    pub nv_total: usize,
    /// Awake generalized DoF count `nv_awake`.
    pub nv_awake: usize,
    /// Whether island sleeping is enabled.
    pub sleep_enabled: bool,
    /// Number of DoFs covered by decomposed constraint islands (`d->nidof`).
    pub island_dof_count: usize,
    /// Constraint-row count for each decomposed island (`d->island_nefc`).
    pub island_constraint_counts: &'a [usize],
    /// Whether CG is running monolithically rather than per-island.
    pub cg_monolithic: bool,
}

/// Auditable decision outcome returned by [`can_skip_qacc_smooth`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QaccSmoothSkipReason {
    /// Safe to skip the unconstrained `qacc_smooth = Mtilde^{-1} qfrc_smooth` pre-solve.
    Eligible,
    /// Refused: discrete effective metric is not active.
    EffectiveMetricInactive,
    /// Refused: dual solvers always require `qacc_smooth` to build `b = -(J a0 - aref)`.
    UnsupportedSolver,
    /// Refused: warmstarting disabled or no warmstart acceleration vector supplied.
    WarmstartUnavailable,
    /// Refused: AL IPC requires `qacc_smooth`.
    IpcEnabled,
    /// Refused: zero solver iteration budget (`max_iterations == 0`).
    ZeroIterationBudget,
    /// Refused: unconstrained step (`num_constraints == 0`).
    NoActiveConstraints,
    /// Refused: dual NoSlip post-processing requires `qacc_smooth`.
    DualNoSlipEnabled,
    /// Refused: 1D non-rigid DER bending rod under CG has `O(N^4)` diagonal-preconditioner
    /// conditioning and stalls without the cheap `O(N)` Cholesky `qacc_smooth` initialization.
    CgWithNonRigid1dBendingRod {
        /// Zero-based index into `query.flex_bodies`.
        flex_index: usize,
    },
    /// Refused: decomposed island partition leaves some awake DoFs unconstrained or uncovered.
    UnconstrainedOrUncoveredIslandDofs,
    /// Refused: monolithic solve with sleeping DoFs (`nv_awake < nv_total`).
    PartialSleepInMonolithicSolve,
}

impl QaccSmoothSkipReason {
    /// Returns `true` iff every guard passed and `qacc_smooth` may be skipped.
    #[must_use]
    pub const fn is_eligible(self) -> bool {
        matches!(self, Self::Eligible)
    }
}

/// Evaluate MuJoCo `mj_effSkipQaccSmooth` (`engine_metric.c:4228-4259`, H3) eligibility.
///
/// Skipping `qacc_smooth` avoids an entire `Mtilde^{-1} qfrc_smooth` solve on warmstarted
/// constrained Newton/CG steps while guarding against:
/// - `O(N^4)` CG stagnation on non-rigid 1D Discrete Elastic Rods with bending stiffness,
/// - unconstrained/sleeping DoFs that rely on `qacc_smooth` for their free acceleration, and
/// - dual/IPC/dual-NoSlip paths that consume `qacc_smooth` directly.
#[must_use]
pub fn can_skip_qacc_smooth(query: &QaccSmoothSkipQuery<'_>) -> QaccSmoothSkipReason {
    if !query.effective_metric_active {
        return QaccSmoothSkipReason::EffectiveMetricInactive;
    }
    if !matches!(
        query.solver,
        PrimalSolveFlavor::Newton | PrimalSolveFlavor::ConjugateGradient
    ) {
        return QaccSmoothSkipReason::UnsupportedSolver;
    }
    if !query.warmstart_enabled || !query.has_warmstart_vector {
        return QaccSmoothSkipReason::WarmstartUnavailable;
    }
    if query.ipc_enabled {
        return QaccSmoothSkipReason::IpcEnabled;
    }
    if query.max_iterations == 0 {
        return QaccSmoothSkipReason::ZeroIterationBudget;
    }
    if query.num_constraints == 0 {
        return QaccSmoothSkipReason::NoActiveConstraints;
    }
    if query.dual_noslip_enabled {
        return QaccSmoothSkipReason::DualNoSlipEnabled;
    }
    if query.solver == PrimalSolveFlavor::ConjugateGradient {
        for (flex_index, flex) in query.flex_bodies.iter().enumerate() {
            if flex.flex_dim == 1 && flex.has_bending && !flex.rigid {
                return QaccSmoothSkipReason::CgWithNonRigid1dBendingRod { flex_index };
            }
        }
    }
    if !query.island_constraint_counts.is_empty() && !query.cg_monolithic {
        let nv_expected = if query.sleep_enabled {
            query.nv_awake
        } else {
            query.nv_total
        };
        if query.island_dof_count != nv_expected {
            return QaccSmoothSkipReason::UnconstrainedOrUncoveredIslandDofs;
        }
        if query.island_constraint_counts.iter().any(|&c| c == 0) {
            return QaccSmoothSkipReason::UnconstrainedOrUncoveredIslandDofs;
        }
    } else if query.sleep_enabled && query.nv_awake < query.nv_total {
        return QaccSmoothSkipReason::PartialSleepInMonolithicSolve;
    }
    QaccSmoothSkipReason::Eligible
}

/// Three-mode smooth-solve skip policy matching MuJoCo commit `64e3f33`
/// (`mj_effSkipQaccSmooth`, `engine_metric.c:4677-4712`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QaccSmoothSkipMode {
    /// Mode `0`: compute full `qacc_smooth` and `efc_b` (normal cost-guarded warmstart).
    Full,
    /// Mode `1`: skip `qacc_smooth` across all awake DoFs (every awake DoF is inside
    /// a constrained island, or monolithic warmstarted solve).
    SkipAll,
    /// Mode `2`: skip `qacc_smooth` on constrained islands (`island_nefc > 0`) while
    /// solving remaining awake unconstrained rigid-tree DoFs directly via the
    /// tree-sparse `qLD` backbone (`mj_effSolveUnconstrained`).
    SkipConstrainedSolveUnconstrained,
}

impl QaccSmoothSkipMode {
    /// Returns `true` if constrained islands may skip `qacc_smooth` (Mode 1 or Mode 2).
    #[must_use]
    pub const fn skips_constrained_islands(self) -> bool {
        matches!(self, Self::SkipAll | Self::SkipConstrainedSolveUnconstrained)
    }
}

/// Evaluate MuJoCo commit `64e3f33`'s 3-mode `mj_effSkipQaccSmooth` policy.
///
/// When `can_skip_qacc_smooth(query)` returns [`QaccSmoothSkipReason::Eligible`],
/// selects [`QaccSmoothSkipMode::SkipAll`]. When the only refusal is
/// [`QaccSmoothSkipReason::UnconstrainedOrUncoveredIslandDofs`] and every awake
/// unconstrained DoF is strictly governed by the tree-sparse `qLD` backbone
/// (`unconstrained_backbone_only == true`, matching `effSkipUnconstrainedOK`),
/// upgrades to [`QaccSmoothSkipMode::SkipConstrainedSolveUnconstrained`].
#[must_use]
pub fn select_qacc_smooth_skip_mode(
    query: &QaccSmoothSkipQuery<'_>,
    unconstrained_backbone_only: bool,
) -> (QaccSmoothSkipMode, QaccSmoothSkipReason) {
    let reason = can_skip_qacc_smooth(query);
    match reason {
        QaccSmoothSkipReason::Eligible => (QaccSmoothSkipMode::SkipAll, reason),
        QaccSmoothSkipReason::UnconstrainedOrUncoveredIslandDofs if unconstrained_backbone_only => {
            (QaccSmoothSkipMode::SkipConstrainedSolveUnconstrained, reason)
        }
        other => (QaccSmoothSkipMode::Full, other),
    }
}

/// Maximum single rigid-tree DoF count eligible for dense folded block Cholesky
/// in [`EffectiveFoldedPrecond`] (matching MuJoCo `effPrecFoldTreeBlocks` cap).
pub const MAX_FOLDED_TREE_BLOCK_DOFS: usize = 64;

/// Dense lower-triangular Cholesky block for a single touched uncovered rigid tree
/// folded with `diag(J^T D J)` curvature (`mj_effPrecFold`, `engine_metric.c:4475-4575`).
#[derive(Clone, Debug, PartialEq)]
pub struct FoldedTreeBlock {
    /// Kinematic tree identifier in `ArticulatedModel`.
    pub tree_id: usize,
    /// Starting generalized DoF index of this contiguous tree.
    pub dof_start: usize,
    /// Number of DoFs in this tree (`<= MAX_FOLDED_TREE_BLOCK_DOFS`).
    pub dof_count: usize,
    /// Dense lower-triangular Cholesky factor `L` (`dof_count * dof_count`, row-major).
    l_factor: Vec<f64>,
}

/// Hybrid folded CG preconditioner (`mj_effPrecFold` / `mj_effPrecBlocks`,
/// MuJoCo `engine_metric.c:4475-4585`).
///
/// Folds passive-contact and constraint row curvature `diag(J^T D J)` (for every row
/// with `D > 0`) into:
/// 1. Inverted per-DoF diagonals `1 / (M_ii + efm_diag_i + K_ii + J'DJ_ii)` on
///    `covered_dofs` (deformable flex triples / diagonal-covered DoFs), and
/// 2. Compact per-tree Cholesky blocks `(M_tree + diag(efm_diag + J'DJ)) = L L^T`
///    on touched uncovered awake rigid trees (`dof_count <= MAX_FOLDED_TREE_BLOCK_DOFS`),
///    while leaving untouched rigid trees on the `O(nnz)` `qLD` [`TreeSparseFactor`]
///    backbone.
#[derive(Clone, Debug, PartialEq)]
pub struct EffectiveFoldedPrecond {
    nv: usize,
    /// `true` for DoFs using the inverted folded diagonal (flex triples / diagonal-covered).
    covered_mask: Vec<bool>,
    /// `true` for DoFs belonging to a folded dense rigid-tree Cholesky block.
    tree_block_mask: Vec<bool>,
    /// `true` for DoFs solved via the pre-factored `qLD` tree-sparse backbone.
    backbone_mask: Vec<bool>,
    /// Inverted folded total diagonal `1 / diag` on `covered_mask` DoFs (`0.0` elsewhere).
    folded_inv_diag: Vec<f64>,
    /// Raw accumulated `diag(J^T D J) + passive_diag` curvature per DoF (diagnostic/twist reuse).
    folded_curvature: Vec<f64>,
    /// Factored dense Cholesky blocks for touched uncovered awake rigid trees.
    tree_blocks: Vec<FoldedTreeBlock>,
}

impl EffectiveFoldedPrecond {
    /// Total DoF dimension `nv`.
    #[must_use]
    pub const fn dof_count(&self) -> usize {
        self.nv
    }

    /// Number of touched uncovered rigid trees folded into exact dense Cholesky blocks.
    #[must_use]
    pub fn folded_tree_block_count(&self) -> usize {
        self.tree_blocks.len()
    }

    /// Per-DoF folded curvature `diag(J^T D J) + passive_contact_diag`.
    #[must_use]
    pub fn folded_curvature(&self) -> &[f64] {
        &self.folded_curvature
    }

    /// Returns `true` if `dof` is preconditioned by a folded dense rigid-tree block.
    #[must_use]
    pub fn is_tree_block_dof(&self, dof: usize) -> bool {
        self.tree_block_mask.get(dof).copied().unwrap_or(false)
    }

    /// Returns `true` if `dof` is preconditioned by the `qLD` tree-sparse backbone.
    #[must_use]
    pub fn is_backbone_dof(&self, dof: usize) -> bool {
        self.backbone_mask.get(dof).copied().unwrap_or(false)
    }

    /// Apply the hybrid folded preconditioner `out = P^{-1} * rhs` without heap allocation.
    ///
    /// - Untouched rigid trees are solved via `ws.metric_factor.solve_into_masked` (`O(nnz)`).
    /// - Touched uncovered rigid trees are solved via their exact folded Cholesky block `L L^T`.
    /// - Covered flex/diagonal DoFs are scaled by `folded_inv_diag[i]`.
    /// - Sleeping DoFs are zeroed.
    ///
    /// # Errors
    /// Returns [`DiscreteMetricError::LengthMismatch`] on mismatched slices or
    /// [`DiscreteMetricError::Articulated`] if `ws` has no factored tree backbone when needed.
    pub fn apply_into(
        &self,
        ws: &DiscreteMetricWorkspace,
        rhs: &[f64],
        out: &mut [f64],
    ) -> Result<(), DiscreteMetricError> {
        check_len_finite("folded_precond.rhs", rhs, self.nv)?;
        check_len("folded_precond.out", out.len(), self.nv)?;

        if self.backbone_mask.iter().any(|&b| b) {
            ws.metric_factor
                .solve_into_masked(rhs, &self.backbone_mask, out)?;
        } else {
            out.fill(0.0);
        }

        for i in 0..self.nv {
            if self.covered_mask[i] {
                out[i] = self.folded_inv_diag[i] * rhs[i];
            }
        }

        for blk in &self.tree_blocks {
            let n = blk.dof_count;
            let d0 = blk.dof_start;
            solve_cholesky_dense(n, &blk.l_factor, &rhs[d0..(d0 + n)], &mut out[d0..(d0 + n)]);
        }

        check_slice_finite("folded_precond.out", out)
    }
}

/// Build an [`EffectiveFoldedPrecond`] (`mj_effPrecFold`, `engine_metric.c:4475-4575`)
/// from a staged [`DiscreteMetricWorkspace`], optional passive-contact/stiffness
/// diagonal `extra_diag`, `covered_dofs` mask, and sparse constraint rows
/// `(efc_d, j_rows)`.
///
/// # Errors
/// Returns [`DiscreteMetricError::LengthMismatch`] / [`DiscreteMetricError::NonFinite`]
/// on invalid inputs or [`DiscreteMetricError::NotPositiveDefinite`] if a folded
/// diagonal or tree block is not SPD.
pub fn fold_effective_tree_precond(
    model: &ArticulatedModel,
    ws: &DiscreteMetricWorkspace,
    covered_dofs: &[bool],
    extra_diag: Option<&[f64]>,
    efc_d: &[f64],
    j_rows: &[(&[usize], &[f64])],
) -> Result<EffectiveFoldedPrecond, DiscreteMetricError> {
    let nv = model.dof_count();
    check_len("covered_dofs", covered_dofs.len(), nv)?;
    check_len("j_rows", j_rows.len(), efc_d.len())?;
    if let Some(ed) = extra_diag {
        check_len_finite("extra_diag", ed, nv)?;
    }

    let mut folded_curvature = vec![0.0_f64; nv];
    if let Some(ed) = extra_diag {
        for (dst, &v) in folded_curvature.iter_mut().zip(ed.iter()) {
            if v > 0.0 {
                *dst += v;
            }
        }
    }

    for (&d_val, &(cols, vals)) in efc_d.iter().zip(j_rows.iter()) {
        if !(d_val.is_finite() && d_val >= 0.0) {
            return Err(DiscreteMetricError::NonFinite {
                field: "efc_d",
                index: 0,
            });
        }
        if d_val == 0.0 {
            continue;
        }
        if cols.len() != vals.len() {
            return Err(DiscreteMetricError::LengthMismatch {
                field: "j_row",
                expected: cols.len(),
                actual: vals.len(),
            });
        }
        for (&col, &jv) in cols.iter().zip(vals.iter()) {
            if col >= nv {
                return Err(DiscreteMetricError::IndexOutOfRange {
                    field: "j_row.col",
                    index: col,
                    limit: nv,
                });
            }
            if jv != 0.0 {
                folded_curvature[col] += d_val * jv * jv;
            }
        }
    }

    let mut covered_mask = vec![false; nv];
    let mut folded_inv_diag = vec![0.0_f64; nv];
    let row_adr = ws.pattern.row_adr();
    let row_nnz = ws.pattern.row_nnz();
    let col_ind = ws.pattern.col_ind();
    let metric_vals = ws.metric_sparse.values();

    for i in 0..nv {
        if covered_dofs[i] && ws.dof_awake[i] {
            let diag_slot = row_adr[i] + row_nnz[i] - 1;
            let total_diag = metric_vals[diag_slot] + folded_curvature[i];
            if !(total_diag.is_finite() && total_diag > 1.0e-15) {
                return Err(DiscreteMetricError::NotPositiveDefinite {
                    index: i,
                    pivot: total_diag,
                });
            }
            covered_mask[i] = true;
            folded_inv_diag[i] = 1.0 / total_diag;
        }
    }

    let ranges: &[TreeDofRange] = ws.tree_dof_ranges.as_deref().unwrap_or(&[]);
    let mut tree_block_mask = vec![false; nv];
    let mut backbone_mask = vec![false; nv];
    let mut tree_blocks = Vec::new();
    let mut dense_buf = Vec::new();

    if ranges.is_empty() {
        for i in 0..nv {
            if !covered_mask[i] && ws.dof_awake[i] {
                if folded_curvature[i] > 0.0 {
                    let diag_slot = row_adr[i] + row_nnz[i] - 1;
                    let total_diag = metric_vals[diag_slot] + folded_curvature[i];
                    if !(total_diag.is_finite() && total_diag > 1.0e-15) {
                        return Err(DiscreteMetricError::NotPositiveDefinite {
                            index: i,
                            pivot: total_diag,
                        });
                    }
                    covered_mask[i] = true;
                    folded_inv_diag[i] = 1.0 / total_diag;
                } else {
                    backbone_mask[i] = true;
                }
            }
        }
    }

    for (tid, range) in ranges.iter().enumerate() {
        let d0 = range.dof_start;
        let n = range.dof_count;
        if n == 0 || !ws.tree_eff_awake[tid] {
            continue;
        }
        let any_covered = (d0..(d0 + n)).any(|i| covered_mask[i]);
        let any_touched = (d0..(d0 + n)).any(|i| folded_curvature[i] > 0.0);
        if !any_covered && any_touched && n <= MAX_FOLDED_TREE_BLOCK_DOFS {
            dense_buf.clear();
            dense_buf.resize(n * n, 0.0);
            for lr in 0..n {
                let gr = d0 + lr;
                let start = row_adr[gr];
                let end = start + row_nnz[gr];
                for slot in start..end {
                    let gc = col_ind[slot];
                    if gc >= d0 && gc < d0 + n {
                        let lc = gc - d0;
                        let v = metric_vals[slot];
                        dense_buf[lr * n + lc] = v;
                        dense_buf[lc * n + lr] = v;
                    }
                }
                dense_buf[lr * n + lr] += folded_curvature[gr];
            }
            let mut l_factor = vec![0.0_f64; n * n];
            factor_cholesky_dense(n, &dense_buf, &mut l_factor)?;
            for i in d0..(d0 + n) {
                tree_block_mask[i] = true;
            }
            tree_blocks.push(FoldedTreeBlock {
                tree_id: tid,
                dof_start: d0,
                dof_count: n,
                l_factor,
            });
        } else if !any_covered {
            for i in d0..(d0 + n) {
                backbone_mask[i] = true;
            }
        } else {
            // Mixed tree: uncovered DoFs fall back to inverted folded diagonal.
            for i in d0..(d0 + n) {
                if !covered_mask[i] {
                    let diag_slot = row_adr[i] + row_nnz[i] - 1;
                    let total_diag = metric_vals[diag_slot] + folded_curvature[i];
                    if !(total_diag.is_finite() && total_diag > 1.0e-15) {
                        return Err(DiscreteMetricError::NotPositiveDefinite {
                            index: i,
                            pivot: total_diag,
                        });
                    }
                    covered_mask[i] = true;
                    folded_inv_diag[i] = 1.0 / total_diag;
                }
            }
        }
    }

    Ok(EffectiveFoldedPrecond {
        nv,
        covered_mask,
        tree_block_mask,
        backbone_mask,
        folded_inv_diag,
        folded_curvature,
        tree_blocks,
    })
}

/// Reusable zero-allocation scratch for full unsymmetric velocity-implicit
/// tree-sparse LU acceleration solves `(M - h * qDeriv) a = f`
/// (MuJoCo `mj_implicitSkip`, `mju_factorLUSparse` / `mju_solveLUSparse`).
///
/// Pre-allocates the kinematic-tree unsymmetric CSR matrix [`TreeUnsymMatrix`],
/// zero-fill-in reverse-order LU factor [`TreeSparseLuFactor`], CoM kinematics
/// cache [`ComFrameWorkspace`], and analytical RNEA velocity Jacobian scratch
/// [`SmoothVelWorkspace`] once at construction so repeated warm steps perform
/// zero heap allocations.
pub struct UnsymImplicitWorkspace {
    nv: usize,
    dof_tree: Vec<usize>,
    mass: TreeSparseMatrix,
    unsym_mat: TreeUnsymMatrix,
    lu_factor: TreeSparseLuFactor,
    com_ws: ComFrameWorkspace,
    vel_ws: SmoothVelWorkspace,
    qderiv: SparseVelocityJacobian,
    rhs_buf: Vec<f64>,
}

impl UnsymImplicitWorkspace {
    /// Allocate reusable unsymmetric tree-sparse LU scratch sized for `model`
    /// reusing an already-compiled lower sparsity pattern (e.g.
    /// [`DiscreteMetricWorkspace::pattern`]).
    #[must_use]
    pub fn from_pattern(
        model: &ArticulatedModel,
        lower_pattern: &Arc<TreeSparsityPattern>,
    ) -> Self {
        let unsym_pat = TreeUnsymSparsityPattern::from_lower(lower_pattern);
        let vel_pat = VelocityJacobianPattern::from_model(model);
        let nv = model.dof_count();
        let mut dof_tree = vec![0usize; nv];
        for (li, link) in model.links().iter().enumerate() {
            if let (Some(va), Some(tid)) = (model.dof_index(li), model.tree_id(li)) {
                for c in 0..link.joint().dof_count() {
                    dof_tree[va + c] = tid;
                }
            }
        }
        Self {
            nv,
            dof_tree,
            mass: TreeSparseMatrix::new(lower_pattern),
            unsym_mat: TreeUnsymMatrix::new(&unsym_pat),
            lu_factor: TreeSparseLuFactor::new(&unsym_pat),
            com_ws: ComFrameWorkspace::new(model),
            vel_ws: SmoothVelWorkspace::new(&vel_pat),
            qderiv: SparseVelocityJacobian::new(&vel_pat),
            rhs_buf: vec![0.0; nv],
        }
    }

    /// Allocate reusable unsymmetric tree-sparse LU scratch sized for `model`
    /// within an explicit lower-triangle entry budget.
    ///
    /// # Errors
    /// Returns [`ArticulatedError::SparseEntryBudget`] if the lower pattern
    /// exceeds `max_entries`.
    pub fn try_new(
        model: &ArticulatedModel,
        max_entries: usize,
    ) -> Result<Self, ArticulatedError> {
        let lower_pat = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;
        Ok(Self::from_pattern(model, &lower_pat))
    }

    /// Allocate reusable unsymmetric tree-sparse LU scratch sized for `model`.
    ///
    /// # Errors
    /// Propagates tree-sparsity pattern compilation errors.
    pub fn new(model: &ArticulatedModel) -> Result<Self, ArticulatedError> {
        Self::try_new(model, usize::MAX)
    }

    /// Borrow the assembled unsymmetric system matrix `A = M - h * qDeriv`
    /// from the most recent call.
    #[must_use]
    pub const fn system_matrix(&self) -> &TreeUnsymMatrix {
        &self.unsym_mat
    }

    /// Borrow the analytical sparse smooth velocity Jacobian `qDeriv` from the
    /// most recent call.
    #[must_use]
    pub const fn qderiv(&self) -> &SparseVelocityJacobian {
        &self.qderiv
    }
}

/// Assemble the unsymmetric tree-sparse implicit velocity matrix
/// `A = M + M_extra_armature - h * qDeriv` into `ws.unsym_mat`, where `qDeriv`
/// includes analytical `-∂qfrc_bias/∂qvel` (full Coriolis/centrifugal/gyroscopic
/// cross-joint couplings), optional model joint polynomial damping, extra
/// diagonal damping (`act_damping + fluid_drag`), and intra-tree passive
/// damping rows (tendons). Sleeping trees receive exact identity rows so their
/// block never produces singular pivots.
///
/// Zero heap allocations on warm calls.
///
/// # Errors
/// Refuses non-positive `timestep`, mismatched dimensions, non-finite inputs,
/// or out-of-tree coupling entries.
#[allow(clippy::too_many_arguments)]
pub fn assemble_unsymmetric_implicit_matrix_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    timestep: f64,
    extra_dof_damping: &[f64],
    include_model_joint_damping: bool,
    passive_rows: &[SparseVelDerivRow<'_>],
    extra_mass_couplings: &[CrossBranchCoupling<'_>],
    tree_awake: Option<&[bool]>,
    art_ws: &mut ArticulatedWorkspace,
    ws: &mut UnsymImplicitWorkspace,
) -> Result<(), DiscreteMetricError> {
    check_positive_dt(timestep)?;
    let nv = model.dof_count();
    if ws.nv != nv {
        return Err(DiscreteMetricError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    check_len_finite("unsym.qpos", qpos, model.qpos_count())?;
    check_len_finite("unsym.qvel", qvel, nv)?;
    if !extra_dof_damping.is_empty() {
        check_len_finite("unsym.extra_dof_damping", extra_dof_damping, nv)?;
    }
    if nv == 0 {
        return Ok(());
    }

    // 1. Assemble symmetric tree mass matrix M (including joint armatures).
    crba_into_masked(model, qpos, tree_awake, art_ws, &mut ws.mass)?;

    // 2. Assemble analytical sparse qDeriv = ∂(qfrc_act + qfrc_passive - qfrc_bias)/∂qvel.
    com_pos_into(model, base, qpos, &mut ws.com_ws)
        .map_err(|_| DiscreteMetricError::Articulated(ArticulatedError::WorkspaceModelMismatch))?;
    com_vel_into(model, base, qvel, &mut ws.com_ws)
        .map_err(|_| DiscreteMetricError::Articulated(ArticulatedError::WorkspaceModelMismatch))?;
    let vel_inputs = SmoothVelInputs {
        base,
        include_model_joint_damping,
        extra_dof_damping,
        extra_dof_damping_poly: &[],
        passive_rows,
        actuator_rows: &[],
        include_bias: true,
        tree_awake,
    };
    smooth_vel_jacobian_from_com_into(
        model,
        qvel,
        &vel_inputs,
        &ws.com_ws,
        &mut ws.vel_ws,
        &mut ws.qderiv,
    )
    .map_err(|_| DiscreteMetricError::Articulated(ArticulatedError::WorkspaceModelMismatch))?;

    // 3. Populate unsymmetric A = M - h * qDeriv in O(nnz) without allocating.
    ws.unsym_mat.set_from_symmetric(&ws.mass)?;
    let qpat = ws.qderiv.pattern();
    ws.unsym_mat.add_scaled_csr(
        -timestep,
        qpat.row_adr(),
        qpat.row_nnz(),
        qpat.col_ind(),
        ws.qderiv.values(),
    )?;

    // 4. Fold any explicit tendon/cross-branch armature `a * J^T J` within tree sparsity
    //    (all `(r, c)` pairs must lie in the ancestor-descendant tree pattern; cross-branch
    //    or cross-tree couplings use SPD diagonal lumping so zero-fill-in LU holds cleanly).
    for coupling in extra_mass_couplings {
        let a_c = coupling.armature.max(0.0);
        if a_c == 0.0 {
            continue;
        }
        let all_in_pattern = coupling.dof_indices.iter().all(|&r| {
            r < nv
                && coupling
                    .dof_indices
                    .iter()
                    .all(|&c| c < nv && ws.unsym_mat.pattern().find_slot(r, c).is_some())
        });
        if all_in_pattern {
            for (&r, &jr) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                if jr == 0.0 {
                    continue;
                }
                for (&c, &jc) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                    if jc == 0.0 {
                        continue;
                    }
                    ws.unsym_mat.add_entry(r, c, a_c * jr * jc)?;
                }
            }
        } else {
            for (&d, &j) in coupling.dof_indices.iter().zip(coupling.jacobian) {
                if d < nv && j != 0.0 {
                    ws.unsym_mat.add_entry(d, d, a_c * j * j)?;
                }
            }
        }
    }

    // 5. Pin sleeping tree rows to exact identity (unit diagonal, zero off-diagonal)
    //    so TreeSparseLuFactor never encounters zero pivots on dormant trees.
    if let Some(awake) = tree_awake {
        let pat = Arc::clone(ws.unsym_mat.pattern());
        let row_adr = pat.row_adr();
        let row_nnz = pat.row_nnz();
        let diag_pos = pat.diag_pos();
        let vals = ws.unsym_mat.values_mut();
        for d in 0..nv {
            let tid = ws.dof_tree[d];
            if tid < awake.len() && !awake[tid] {
                let start = row_adr[d];
                let end = start + row_nnz[d];
                for v in &mut vals[start..end] {
                    *v = 0.0;
                }
                vals[diag_pos[d]] = 1.0;
            }
        }
    }
    Ok(())
}

/// Factor and solve the full unsymmetric velocity-implicit tree-sparse linear
/// system `(M - h * qDeriv) qacc_out = qfrc_total` (MuJoCo `mjINT_IMPLICIT` /
/// `mju_factorLUSparse` + `mju_solveLUSparse`) in `O(nnz)` with zero warm heap
/// allocations.
///
/// # Errors
/// Propagates validation, matrix assembly, or singular-pivot LU errors.
#[allow(clippy::too_many_arguments)]
pub fn solve_unsymmetric_implicit_acc_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    timestep: f64,
    qfrc_total: &[f64],
    extra_dof_damping: &[f64],
    include_model_joint_damping: bool,
    passive_rows: &[SparseVelDerivRow<'_>],
    extra_mass_couplings: &[CrossBranchCoupling<'_>],
    tree_awake: Option<&[bool]>,
    art_ws: &mut ArticulatedWorkspace,
    ws: &mut UnsymImplicitWorkspace,
    qacc_out: &mut [f64],
) -> Result<(), DiscreteMetricError> {
    let nv = model.dof_count();
    check_len_finite("unsym.qfrc_total", qfrc_total, nv)?;
    if qacc_out.len() != nv {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "qacc_out",
            expected: nv,
            actual: qacc_out.len(),
        });
    }
    if nv == 0 {
        return Ok(());
    }

    assemble_unsymmetric_implicit_matrix_into(
        model,
        base,
        qpos,
        qvel,
        timestep,
        extra_dof_damping,
        include_model_joint_damping,
        passive_rows,
        extra_mass_couplings,
        tree_awake,
        art_ws,
        ws,
    )?;

    for d in 0..nv {
        let tid = ws.dof_tree[d];
        let awake = tree_awake.is_none_or(|flags| tid < flags.len() && flags[tid]);
        ws.rhs_buf[d] = if awake { qfrc_total[d] } else { 0.0 };
    }
    ws.lu_factor.factor_into(&ws.unsym_mat)?;
    ws.lu_factor.solve_into(&ws.rhs_buf, qacc_out)?;
    Ok(())
}

/// Evaluate the exact unsymmetric implicit left-hand side
/// `out = (M - h * qDeriv) * qacc` (for algebraic `fwdinv` verification under
/// [`ArticulatedIntegrator::ImplicitFull`]).
///
/// # Errors
/// Propagates assembly or length-mismatch errors.
#[allow(clippy::too_many_arguments)]
pub fn unsymmetric_implicit_mul_vec_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    timestep: f64,
    qacc: &[f64],
    extra_dof_damping: &[f64],
    include_model_joint_damping: bool,
    passive_rows: &[SparseVelDerivRow<'_>],
    extra_mass_couplings: &[CrossBranchCoupling<'_>],
    tree_awake: Option<&[bool]>,
    art_ws: &mut ArticulatedWorkspace,
    ws: &mut UnsymImplicitWorkspace,
    out: &mut [f64],
) -> Result<(), DiscreteMetricError> {
    let nv = model.dof_count();
    check_len_finite("unsym.qacc", qacc, nv)?;
    if out.len() != nv {
        return Err(DiscreteMetricError::LengthMismatch {
            field: "out",
            expected: nv,
            actual: out.len(),
        });
    }
    if nv == 0 {
        return Ok(());
    }
    assemble_unsymmetric_implicit_matrix_into(
        model,
        base,
        qpos,
        qvel,
        timestep,
        extra_dof_damping,
        include_model_joint_damping,
        passive_rows,
        extra_mass_couplings,
        tree_awake,
        art_ws,
        ws,
    )?;
    ws.unsym_mat.mul_vec_into(qacc, out)?;
    Ok(())
}
