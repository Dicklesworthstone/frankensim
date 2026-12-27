//! Stage-skipping finite-difference derivatives (`step_skip`, `step_fd`,
//! `transition_fd`) and analytical sparse velocity Jacobians
//! (`smooth_vel_jacobian` / `rne_vel_jacobian_into`) following MuJoCo 4.1.1
//! (`engine_derivative.c`, `engine_derivative_fd.c:69-116, 360-681`; bead
//! `frankensim-mujoco-robotics-k6d9k.34`).
//!
//! # Capabilities
//!
//! 1. **3-stage [`step_skip`] (`StepStage::{None, Position, Velocity}`):**
//!    - [`StepStage::None`]: executes `Position -> Velocity -> Actuation/Constraint -> Integrate`.
//!    - [`StepStage::Position`]: reuses position-stage kinematics (`subtree_com`,
//!      `cinert`, `cdof`, link poses), CRBA mass `M`, symmetric metric factor `qLD`,
//!      Delassus matrix `J Mtilde⁻¹ Jᵀ + R_eff`, gravity compensation, spring
//!      displacements, contact detection & `efc_J`, `refsafe` factors, transmission
//!      lengths/Jacobians, and `Pos`-stage sensors. Used for every `qvel` FD column.
//!    - [`StepStage::Velocity`]: additionally reuses `cvel`, `cdof_dot`, body twists,
//!      Coriolis/gyroscopic bias `qfrc_bias`, passive damping forces, `efm_c`,
//!      constraint `aref`, standalone 6×6 free-body gyro `Mhat` LU factors,
//!      transmission velocities, and `Vel`-stage sensors. Used for every `ctrl`
//!      and `act` FD column.
//! 2. **Lie-manifold & boundary-clamped [`step_fd`] / [`transition_fd`]:**
//!    - Perturbs `qpos` on `R^n × SO(3)^k × SE(3)^m` via [`integrate_pos_into`]
//!      and differences outputs via [`differentiate_pos_into`] in `2*nv + na`
//!      tangent coordinates (`Ball` and `Free` quaternions handled natively).
//!    - [`clamped_state_diff_into`] and [`clamped_diff_into`] switch centered
//!      stencils automatically to exact one-sided forward or backward stencils
//!      whenever `ctrl` or `act` lies within `eps` of its clamping boundary
//!      (`ctrl_range` / `act_range`), avoiding biased `0.5 * deriv` saturation artifacts.
//!    - Optional `skip_sensors` flag and optional `DsDq`, `DsDv`, `DsDa`, `DsDu`
//!      (`C`, `D`) sensor Jacobians for Kalman/EKF state assimilation.
//!    - Exact [`StateMask::INTEGRATION`] save/restore between every FD probe column
//!      (zero cross-column drift, restored even on error).
//! 3. **Analytical sparse velocity Jacobian [`smooth_vel_jacobian`] (`mjd_smooth_vel`):**
//!    - Computes exact unsymmetric sparse CSR
//!      `qDeriv = ∂(qfrc_actuator + qfrc_passive - [qfrc_bias]) / ∂qvel`,
//!      combining analytical actuator velocity derivatives ([`ActuatorVelModel`] /
//!      [`SparseVelDerivRow`]), odd-polynomial joint & tendon damping derivatives
//!      ([`odd_poly_damping_derivative`]), and recursive shared-frame RNEA velocity
//!      derivatives (`mjd_rne_vel`) controlled by `include_bias: bool` (`implicit`
//!      vs `implicitfast`).
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]`.
//! - Zero `.mul_add` / FMA instructions.
//! - Zero `HashMap` / `HashSet` / `RefCell`; all hot-path scratch lives in
//!   caller-owned workspaces ([`SmoothVelWorkspace`], [`StepSkipWorkspace`]).
//! - Uses `fs_math::det` for transcendental/square-root operations.

#![forbid(unsafe_code)]

use core::fmt;
use core::mem::size_of;
use std::sync::Arc;

use fs_contact::primal_proximal::{
    ConeEncoding, ConstraintState, ContactDim, EqualityRow, FrictionLossRow, PrimalContact,
    PrimalProblem, PrimalProximalError, PrimalProximalWorkspace, PrimalSolution,
    PrimalSolverConfig, evaluate_primal_inverse_forces_into, solve_primal_proximal_into,
};
use fs_ga::{
    Mat3, Quat, Se3, So3, So3Tangent, Twist, Vec3, Wrench, so3_left_jacobian_inverse,
    so3_right_jacobian, so3_right_jacobian_inverse,
};
use fs_math::det;
use fs_solver::box_qp::BoxQpWorkspace;

use crate::model_data::ArticulatedData;
use crate::sensors::{
    SensorBinding, SensorContact, SensorError, SensorEvalCache, SensorInputs, SensorScene,
    SensorStage, evaluate_stage, total_sensor_dim,
};
use crate::state_mask::{StateLayout, StateMask, StateMaskError};

use super::com_frame::{
    ComFrameError, ComFrameWorkspace, SpatialVec6, add_vec6_in_place,
    com_contact_direction_row_into, com_crba_into, com_pos_into, com_rne_into, com_vel_into,
    cross_force, cross_motion, default_tree_sparsity, dot6, mul_inert_vec, shift_wrench_world,
};
use super::discrete_metric::{
    ArticulatedIntegrator, DEFAULT_CONSTRAINT_TOL, DEFAULT_DENSE_FALLBACK_MAX_DOF,
    DiscreteMetricError, FactorBackend, MIN_CHOLESKY_PIVOT, MIN_DENOMINATOR, RefsafeInput,
    StandaloneFreeSubtree, WorkspaceAllocationSnapshot, compute_refsafe_factor,
    discover_standalone_free_subtrees, factor_lu_6x6, free_bias_vel_jacobian_6x6,
    free_body_mhat_6x6, mul_6x6_vec, solve_lu_6x6,
};
use super::joint_dynamics::{odd_poly_damping_coeff, odd_poly_damping_derivative};
use super::transmission::{
    Transmission, TransmissionContext, TransmissionError, TransmissionEval, TransmissionKinematics,
    evaluate_transmission_into,
};
use super::tree_sparse::{
    TreeSparseFactor, TreeSparseLuFactor, TreeSparseMatrix, TreeSparsityPattern, TreeUnsymMatrix,
    TreeUnsymSparsityPattern,
};
use super::{
    ArticulatedError, ArticulatedModel, BaseState, JointKind, Kinematics, differentiate_pos_into,
    integrate_pos_into,
};

/// Default finite-difference step size `eps` for [`TransitionFdOptions`] (matches MuJoCo `1e-6`).
pub const DEFAULT_FD_EPS: f64 = 1.0e-6;

/// Errors refused by stage-skipping steps, FD linearization, and analytical velocity derivatives.
#[derive(Clone, Debug, PartialEq)]
pub enum DerivativeError {
    /// Propagated articulated-body model or Lie-group integration error.
    Articulated(ArticulatedError),
    /// Propagated shared-frame `subtree_com` error.
    ComFrame(ComFrameError),
    /// Propagated discrete effective-metric error.
    DiscreteMetric(DiscreteMetricError),
    /// Propagated actuator transmission error.
    Transmission(TransmissionError),
    /// Propagated robotics sensor evaluation error.
    Sensor(SensorError),
    /// Propagated canonical `StateMask` pack/unpack error.
    StateMask(StateMaskError),
    /// Invalid scalar parameter (non-finite, non-positive, or inverted range).
    InvalidParameter {
        /// Diagnostic field name.
        field: &'static str,
        /// Rejected parameter value.
        value: f64,
    },
    /// Slice length mismatch against model, layout, or partner slice.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Index out of valid bounds or absent from a compiled sparse pattern.
    IndexOutOfRange {
        /// Diagnostic field name.
        field: &'static str,
        /// Offending index.
        index: usize,
        /// Exclusive upper bound.
        limit: usize,
    },
    /// Non-finite (`NaN` or `±inf`) entry encountered.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Element index.
        index: usize,
    },
    /// Pre-allocated workspace buffer was too small for the supplied problem.
    CapacityExceeded {
        /// Buffer name.
        field: &'static str,
        /// Required count.
        required: usize,
        /// Available capacity.
        capacity: usize,
    },
    /// Sparse entry `(row, col)` does not exist in the compiled [`VelocityJacobianPattern`].
    EntryOutsideSparsityPattern {
        /// Row DoF index.
        row: usize,
        /// Column DoF index.
        col: usize,
    },
    /// [`step_skip`] was invoked with `Position` or `Velocity` before priming the required stage.
    StagePrerequisiteMissing {
        /// Requested skip stage.
        skip_stage: StepStage,
        /// Required prior stage or option.
        required: &'static str,
    },
    /// Integrator lane is unsupported by [`step_skip`] / [`transition_fd`].
    UnsupportedIntegrator {
        /// Rejected integrator variant.
        integrator: ArticulatedIntegrator,
    },
    /// Delayed history buffers (`nhistory > 0`) are refused by [`step_fd`] / [`transition_fd`].
    DelaysUnsupported {
        /// Supplied history length.
        nhistory: usize,
    },
    /// Sleeping trees are refused by full-state [`step_fd`] / [`transition_fd`].
    SleepUnsupported {
        /// First sleeping tree index.
        tree: usize,
    },
    /// Matrix factorization encountered a non-positive pivot.
    NotPositiveDefinite {
        /// Coordinate index.
        index: usize,
        /// Rejected pivot value.
        pivot: f64,
    },
    /// Compliant box-QP constraint solver failed to reach target KKT residual.
    ConstraintSolverDidNotConverge {
        /// Achieved `l_inf` KKT force discrepancy.
        residual: f64,
        /// Effective tolerance.
        tolerance: f64,
        /// Total iterations executed.
        iterations: usize,
    },
    /// Propagated coupled frictional-cone primal solver error.
    PrimalSolver(PrimalProximalError),
}

impl fmt::Display for DerivativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Articulated(err) => write!(f, "articulated error: {err}"),
            Self::ComFrame(err) => write!(f, "com-frame error: {err}"),
            Self::DiscreteMetric(err) => write!(f, "discrete metric error: {err}"),
            Self::Transmission(err) => write!(f, "transmission error: {err}"),
            Self::Sensor(err) => write!(f, "sensor error: {err}"),
            Self::StateMask(err) => write!(f, "state mask error: {err}"),
            Self::PrimalSolver(err) => write!(f, "primal solver error: {err}"),
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid parameter {field}={value}")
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
            Self::NonFinite { field, index } => {
                write!(f, "non-finite value in {field} at index {index}")
            }
            Self::CapacityExceeded {
                field,
                required,
                capacity,
            } => write!(
                f,
                "workspace capacity exceeded for {field}: required {required}, capacity {capacity}"
            ),
            Self::EntryOutsideSparsityPattern { row, col } => {
                write!(
                    f,
                    "entry ({row}, {col}) is outside compiled VelocityJacobianPattern"
                )
            }
            Self::StagePrerequisiteMissing {
                skip_stage,
                required,
            } => write!(
                f,
                "step_skip({skip_stage:?}) requires prior execution of {required}"
            ),
            Self::UnsupportedIntegrator { integrator } => {
                write!(
                    f,
                    "unsupported integrator {integrator:?} for stage-skipping derivatives"
                )
            }
            Self::DelaysUnsupported { nhistory } => {
                write!(
                    f,
                    "delayed history states (nhistory={nhistory}) are not supported by transition_fd"
                )
            }
            Self::SleepUnsupported { tree } => {
                write!(
                    f,
                    "sleeping tree {tree} is not supported by full-state transition_fd"
                )
            }
            Self::NotPositiveDefinite { index, pivot } => {
                write!(
                    f,
                    "matrix is not positive definite at index {index} (pivot {pivot})"
                )
            }
            Self::ConstraintSolverDidNotConverge {
                residual,
                tolerance,
                iterations,
            } => write!(
                f,
                "box-QP solver did not converge in {iterations} iterations (residual {residual:.3e} > tol {tolerance:.3e})"
            ),
        }
    }
}

impl std::error::Error for DerivativeError {}

impl From<ArticulatedError> for DerivativeError {
    fn from(value: ArticulatedError) -> Self {
        Self::Articulated(value)
    }
}

impl From<ComFrameError> for DerivativeError {
    fn from(value: ComFrameError) -> Self {
        Self::ComFrame(value)
    }
}

impl From<DiscreteMetricError> for DerivativeError {
    fn from(value: DiscreteMetricError) -> Self {
        Self::DiscreteMetric(value)
    }
}

impl From<TransmissionError> for DerivativeError {
    fn from(value: TransmissionError) -> Self {
        Self::Transmission(value)
    }
}

impl From<SensorError> for DerivativeError {
    fn from(value: SensorError) -> Self {
        Self::Sensor(value)
    }
}

impl From<StateMaskError> for DerivativeError {
    fn from(value: StateMaskError) -> Self {
        Self::StateMask(value)
    }
}

impl From<PrimalProximalError> for DerivativeError {
    fn from(value: PrimalProximalError) -> Self {
        Self::PrimalSolver(value)
    }
}

// ---------------------------------------------------------------------------
// Small deterministic scalar/vector helpers (zero FMA / zero HashMap)
// ---------------------------------------------------------------------------

#[inline]
fn zero_vec3() -> Vec3 {
    Vec3::new(0.0, 0.0, 0.0)
}

#[inline]
fn sub_vec3(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x - b.x, a.y - b.y, a.z - b.z)
}

#[inline]
fn check_len(field: &'static str, actual: usize, expected: usize) -> Result<(), DerivativeError> {
    if actual != expected {
        return Err(DerivativeError::LengthMismatch {
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

#[inline]
fn check_slice_finite(field: &'static str, values: &[f64]) -> Result<(), DerivativeError> {
    for (index, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(DerivativeError::NonFinite { field, index });
        }
    }
    Ok(())
}

#[inline]
fn check_len_finite(
    field: &'static str,
    values: &[f64],
    expected: usize,
) -> Result<(), DerivativeError> {
    check_len(field, values.len(), expected)?;
    check_slice_finite(field, values)
}

#[inline]
fn check_vec3_finite(field: &'static str, v: Vec3) -> Result<(), DerivativeError> {
    if !v.x.is_finite() {
        return Err(DerivativeError::NonFinite { field, index: 0 });
    }
    if !v.y.is_finite() {
        return Err(DerivativeError::NonFinite { field, index: 1 });
    }
    if !v.z.is_finite() {
        return Err(DerivativeError::NonFinite { field, index: 2 });
    }
    Ok(())
}

#[inline]
fn check_range(field: &'static str, range: [f64; 2]) -> Result<(), DerivativeError> {
    if !range[0].is_finite() {
        return Err(DerivativeError::InvalidParameter {
            field,
            value: range[0],
        });
    }
    if !range[1].is_finite() || range[1] < range[0] {
        return Err(DerivativeError::InvalidParameter {
            field,
            value: range[1],
        });
    }
    Ok(())
}

#[inline]
fn sparse_dot(indices: &[usize], values: &[f64], vec: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&idx, &val) in indices.iter().zip(values) {
        sum += val * vec[idx];
    }
    sum
}

#[inline]
fn find_lower_csr_slot(pattern: &TreeSparsityPattern, row: usize, col: usize) -> Option<usize> {
    let start = pattern.row_adr()[row];
    let end = start + pattern.row_nnz()[row];
    pattern.col_ind()[start..end]
        .binary_search(&col)
        .ok()
        .map(|off| start + off)
}

#[inline]
#[allow(clippy::ptr_arg)]
fn mix_slice<T>(acc: &mut u64, total_bytes: &mut usize, vec: &Vec<T>) {
    let cap = vec.capacity();
    let ptr = vec.as_ptr() as usize;
    *total_bytes = total_bytes.saturating_add(cap.saturating_mul(size_of::<T>()));
    for word in [ptr as u64, cap as u64] {
        for byte in word.to_le_bytes() {
            *acc ^= u64::from(byte);
            *acc = acc.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn ortho_unit_tangent(n: Vec3) -> Vec3 {
    let ref_axis = if n.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let t = n.cross(ref_axis);
    let len = det::sqrt(t.dot(t));
    if len > MIN_DENOMINATOR {
        t.scale(1.0 / len)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    }
}

fn factor_dense_cholesky(n: usize, mat: &[f64], chol: &mut [f64]) -> Result<(), DerivativeError> {
    chol[..n * n].fill(0.0);
    for i in 0..n {
        let row_i = i * n;
        for j in 0..=i {
            let row_j = j * n;
            let mut sum = mat[row_i + j];
            for k in 0..j {
                sum -= chol[row_i + k] * chol[row_j + k];
            }
            if i == j {
                if !sum.is_finite() || sum < MIN_CHOLESKY_PIVOT {
                    return Err(DerivativeError::NotPositiveDefinite {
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

fn solve_dense_cholesky(n: usize, chol: &[f64], rhs: &[f64], out: &mut [f64]) {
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

fn factor_dense_lu_n(
    n: usize,
    mat: &[f64],
    lu: &mut [f64],
    piv: &mut [usize],
) -> Result<(), DerivativeError> {
    lu[..n * n].copy_from_slice(&mat[..n * n]);
    for (i, slot) in piv.iter_mut().enumerate().take(n) {
        *slot = i;
    }
    for k in 0..n {
        let mut best_row = k;
        let mut best_abs = lu[k * n + k].abs();
        for r in (k + 1)..n {
            let v = lu[r * n + k].abs();
            if v > best_abs {
                best_abs = v;
                best_row = r;
            }
        }
        if !best_abs.is_finite() || best_abs < MIN_CHOLESKY_PIVOT {
            return Err(DerivativeError::NotPositiveDefinite {
                index: k,
                pivot: lu[best_row * n + k],
            });
        }
        if best_row != k {
            piv.swap(k, best_row);
            for c in 0..n {
                lu.swap(k * n + c, best_row * n + c);
            }
        }
        let inv_diag = 1.0 / lu[k * n + k];
        for r in (k + 1)..n {
            let factor = lu[r * n + k] * inv_diag;
            lu[r * n + k] = factor;
            for c in (k + 1)..n {
                lu[r * n + c] -= factor * lu[k * n + c];
            }
        }
    }
    Ok(())
}

fn solve_dense_lu_n(n: usize, lu: &[f64], piv: &[usize], rhs: &[f64], out: &mut [f64]) {
    for i in 0..n {
        out[i] = rhs[piv[i]];
    }
    for i in 0..n {
        let row_i = i * n;
        let mut sum = out[i];
        for k in 0..i {
            sum -= lu[row_i + k] * out[k];
        }
        out[i] = sum;
    }
    for i in (0..n).rev() {
        let row_i = i * n;
        let mut sum = out[i];
        for k in (i + 1)..n {
            sum -= lu[row_i + k] * out[k];
        }
        out[i] = sum / lu[row_i + i];
    }
}

// ---------------------------------------------------------------------------
// Analytical sparse velocity Jacobian (`mjd_smooth_vel` & `mjd_rne_vel`)
// ---------------------------------------------------------------------------

/// Analytical velocity derivative model for a single actuator output row
/// (MuJoCo `mjd_actuatorVelDeriv`, `engine_derivative.c:4367-4463`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActuatorVelModel {
    /// General affine force law `f = (g0 + g_len * len + g_vel * vel) * input + (b0 + b_len * len + b_vel * vel)`.
    Affine {
        /// Velocity bias coefficient `b_vel` (`biasprm[2]`).
        bias_kv: f64,
        /// Velocity gain coefficient `g_vel` (`gainprm[2]`).
        gain_kv: f64,
        /// Active input scalar (`ctrl` or `act`, or `act_next` when `act_early`).
        input: f64,
    },
    /// Linear PD position servo `f = kp * (target - len) - kv * vel`.
    PositionServo {
        /// Damping gain `kv` (`∂f/∂vel = -kv`).
        kv: f64,
    },
    /// Controlled viscous damper `f = -kv * max(0, ctrl) * vel`.
    ControlledDamper {
        /// Damping gain coefficient `kv`.
        kv: f64,
        /// Clamped control command (`<= 0` produces zero derivative).
        ctrl: f64,
    },
    /// Odd-polynomial passive/actuator damper `f = -vel * (d0 + d1*|vel| + d2*vel²)`.
    PolynomialDamper {
        /// Linear damping coefficient `d0`.
        linear: f64,
        /// Quadratic and cubic odd-polynomial coefficients `[d1, d2]`.
        poly: [f64; 2],
        /// Current transmission velocity `vel`.
        velocity: f64,
    },
    /// Stateless DC motor (`tau_e == 0`) with optional voltage/torque saturation,
    /// back-EMF `-K²/R`, controller damping `-kd * R0 / R`, and LuGre viscous micro-damping `-σ₁`.
    DcMotorStateless {
        /// Effective winding resistance `R(T) > 0` [Ω].
        resistance_ohm: f64,
        /// Torque/back-EMF motor constant `K > 0` [N·m/A].
        motor_const_nm_per_a: f64,
        /// Torque-space controller velocity damping `kd` (zero if voltage-commanded without controller).
        controller_kd: f64,
        /// Nameplate winding resistance `R0 > 0` [Ω] used in the `tau -> V` controller map.
        nominal_resistance_ohm: f64,
        /// `true` when the motor controller is active (`POS | VEL | FF` input mode).
        has_controller: bool,
        /// `true` when bus voltage clamping `V_max` is active (zeroes controller `dV/dω`).
        voltage_saturated: bool,
        /// `true` when electromagnetic torque/current ceiling is active (zeroes electrical `∂τ/∂ω`).
        torque_saturated: bool,
        /// LuGre bristle micro-damping `σ₁ >= 0`.
        lugre_sigma1: f64,
    },
    /// Stateful DC motor (`tau_e > 0`) with `act_early = true` (`d(K * next_act)/dω - σ₁`).
    DcMotorActEarly {
        /// Effective winding resistance `R(T) > 0` [Ω].
        resistance_ohm: f64,
        /// Torque/back-EMF motor constant `K > 0` [N·m/A].
        motor_const_nm_per_a: f64,
        /// Torque-space controller velocity damping `kd`.
        controller_kd: f64,
        /// Nameplate winding resistance `R0 > 0` [Ω].
        nominal_resistance_ohm: f64,
        /// Integration time step `h > 0` [s].
        timestep_s: f64,
        /// Electrical time constant `τ_e = L / R > 0` [s].
        electrical_tau_s: f64,
        /// `true` when the motor controller is active.
        has_controller: bool,
        /// `true` when bus voltage clamping `V_max` is active.
        voltage_saturated: bool,
        /// `true` when current activation clamping `I_max` is active.
        current_saturated: bool,
        /// `true` when outer torque limit is active.
        torque_saturated: bool,
        /// LuGre bristle micro-damping `σ₁ >= 0`.
        lugre_sigma1: f64,
    },
    /// Pre-evaluated analytical derivative `∂f / ∂vel` (e.g. Hill muscle or external `fs-control` law).
    Custom {
        /// Exact scalar derivative `∂f / ∂vel`.
        df_dvel: f64,
    },
}

impl ActuatorVelModel {
    /// Evaluate the analytical scalar velocity derivative `∂f / ∂vel`.
    ///
    /// Returns `0.0` immediately when `force_saturated` is `true` (actuator
    /// output force is clamped against `force_range`).
    ///
    /// # Errors
    /// Refuses non-finite inputs or non-positive resistance/time-constant denominators.
    #[allow(clippy::too_many_lines)]
    pub fn evaluate(self, force_saturated: bool) -> Result<f64, DerivativeError> {
        if force_saturated {
            return Ok(0.0);
        }
        let val = match self {
            Self::Affine {
                bias_kv,
                gain_kv,
                input,
            } => bias_kv + gain_kv * input,
            Self::PositionServo { kv } => -kv,
            Self::ControlledDamper { kv, ctrl } => {
                if ctrl > 0.0 {
                    -kv * ctrl
                } else {
                    0.0
                }
            }
            Self::PolynomialDamper {
                linear,
                poly,
                velocity,
            } => -odd_poly_damping_derivative(linear, poly, velocity),
            Self::DcMotorStateless {
                resistance_ohm,
                motor_const_nm_per_a,
                controller_kd,
                nominal_resistance_ohm,
                has_controller,
                voltage_saturated,
                torque_saturated,
                lugre_sigma1,
            } => {
                if !resistance_ohm.is_finite() || resistance_ohm <= 0.0 {
                    return Err(DerivativeError::InvalidParameter {
                        field: "dcmotor.resistance_ohm",
                        value: resistance_ohm,
                    });
                }
                if !motor_const_nm_per_a.is_finite() || motor_const_nm_per_a <= 0.0 {
                    return Err(DerivativeError::InvalidParameter {
                        field: "dcmotor.motor_const_nm_per_a",
                        value: motor_const_nm_per_a,
                    });
                }
                let mut deriv = 0.0_f64;
                if !torque_saturated {
                    let k = motor_const_nm_per_a;
                    // Back-EMF bias derivative: -K^2 / R.
                    deriv -= (k * k) / resistance_ohm;
                    if has_controller && !voltage_saturated {
                        let r0 = nominal_resistance_ohm.max(MIN_DENOMINATOR);
                        let dv_dw = -controller_kd * r0 / k + k;
                        deriv += k * dv_dw / resistance_ohm;
                    }
                }
                if lugre_sigma1 > 0.0 {
                    deriv -= lugre_sigma1;
                }
                deriv
            }
            Self::DcMotorActEarly {
                resistance_ohm,
                motor_const_nm_per_a,
                controller_kd,
                nominal_resistance_ohm,
                timestep_s,
                electrical_tau_s,
                has_controller,
                voltage_saturated,
                current_saturated,
                torque_saturated,
                lugre_sigma1,
            } => {
                if !resistance_ohm.is_finite() || resistance_ohm <= 0.0 {
                    return Err(DerivativeError::InvalidParameter {
                        field: "dcmotor.resistance_ohm",
                        value: resistance_ohm,
                    });
                }
                if !motor_const_nm_per_a.is_finite() || motor_const_nm_per_a <= 0.0 {
                    return Err(DerivativeError::InvalidParameter {
                        field: "dcmotor.motor_const_nm_per_a",
                        value: motor_const_nm_per_a,
                    });
                }
                if !timestep_s.is_finite() || timestep_s <= 0.0 {
                    return Err(DerivativeError::InvalidParameter {
                        field: "dcmotor.timestep_s",
                        value: timestep_s,
                    });
                }
                if !electrical_tau_s.is_finite() || electrical_tau_s <= 0.0 {
                    return Err(DerivativeError::InvalidParameter {
                        field: "dcmotor.electrical_tau_s",
                        value: electrical_tau_s,
                    });
                }
                let mut deriv = 0.0_f64;
                if !torque_saturated && !current_saturated {
                    let k = motor_const_nm_per_a;
                    let dv_dw = if has_controller && !voltage_saturated {
                        let r0 = nominal_resistance_ohm.max(MIN_DENOMINATOR);
                        -controller_kd * r0 / k + k
                    } else {
                        0.0
                    };
                    let s = 1.0 - det::exp(-timestep_s / electrical_tau_s);
                    deriv += k * (dv_dw - k) * s / resistance_ohm;
                }
                if lugre_sigma1 > 0.0 {
                    deriv -= lugre_sigma1;
                }
                deriv
            }
            Self::Custom { df_dvel } => df_dvel,
        };
        if !val.is_finite() {
            return Err(DerivativeError::InvalidParameter {
                field: "actuator_vel.df_dvel",
                value: val,
            });
        }
        Ok(val)
    }
}

/// Saturation bitflags for DC motor length/velocity derivatives (MuJoCo `DCMOTOR_SAT_*`,
/// `engine_derivative.c:4635-4686`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DcMotorSatFlags {
    /// Electrical force clamped by `forcerange` or tendon `actfrcrange` (`DCMOTOR_SAT_FORCE`).
    pub force_clamped: bool,
    /// Terminal voltage saturated at `±V_max` (`DCMOTOR_SAT_VOLT`).
    pub voltage_clamped: bool,
    /// Inductive current slew rate saturated at `±di_max` (`DCMOTOR_SAT_DIMAX`).
    pub dimax_clamped: bool,
}

/// Analytical length derivative model `∂f / ∂length` for one actuator output row
/// (MuJoCo `mjd_actuatorLenDeriv`, `engine_derivative.c:4787-4871`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActuatorLenModel {
    /// General affine force law `f = (g0 + g_len * len + g_vel * vel) * input + (b0 + b_len * len + b_vel * vel)`.
    Affine {
        /// Position bias coefficient `b_len` (`biasprm[1]`).
        bias_kl: f64,
        /// Position gain coefficient `g_len` (`gainprm[1]`).
        gain_kl: f64,
        /// Active input scalar (`ctrl` or `act`, or `act_next` when `act_early`).
        input: f64,
    },
    /// Linear PD position servo `f = kp * (target - len) - kv * vel` (`∂f/∂len = -kp`).
    PositionServo {
        /// Proportional stiffness gain `kp`.
        kp: f64,
    },
    /// Hill-type muscle `f = f_gain(len, vel) * act + f_bias(len)` with exact
    /// active/passive length slopes `df_gain_dlen` and `df_bias_dlen`.
    Muscle {
        /// Active force-length slope `∂f_gain/∂length` (negative for flexor convention).
        df_gain_dlen: f64,
        /// Passive force-length slope `∂f_bias/∂length`.
        df_bias_dlen: f64,
        /// Active muscle activation scalar (`act` or `act_next` when `act_early`).
        activation: f64,
    },
    /// DC motor with optional on-board controller position loop (`kp`), post-clamp
    /// cogging torque `A * sin(N_p * l + phi)` (bypasses `DCMOTOR_SAT_FORCE`), and
    /// `DCMOTOR_SAT_*` saturation flags.
    DcMotor {
        /// Effective winding resistance `R(T) > 0` [Ω].
        resistance_ohm: f64,
        /// Nameplate winding resistance `R0 > 0` [Ω] used in the `tau -> V` controller map.
        nominal_resistance_ohm: f64,
        /// Torque/back-EMF motor constant `K > 0` [N·m/A].
        motor_const_nm_per_a: f64,
        /// Torque-space controller proportional stiffness `kp`.
        controller_kp: f64,
        /// `true` when the controller position loop is active (`POS | VEL | FF` input mode).
        has_controller_pos: bool,
        /// Electrical time constant `τ_e = L / R` [s] (`0.0` for stateless DC motor).
        electrical_tau_s: f64,
        /// Whether stateful current evaluates `act_next` (`act_early = true`).
        act_early: bool,
        /// Integration time step `h > 0` [s] (required when `electrical_tau_s > 0 && act_early`).
        timestep_s: f64,
        /// Cogging torque amplitude `A` [N·m] (mechanical, applied after electrical force clamp).
        cogging_amp: f64,
        /// Cogging pole-pair harmonic count `N_p`.
        cogging_poles: f64,
        /// Cogging phase offset `phi` [rad].
        cogging_phase: f64,
        /// Current actuator length / rotor angle `l` [rad or m].
        length: f64,
        /// Electrical saturation bitflags (`DCMOTOR_SAT_*`).
        sat: DcMotorSatFlags,
    },
    /// Pre-evaluated analytical scalar `∂f / ∂length`.
    Custom {
        /// Exact scalar derivative `∂f / ∂length`.
        df_dlen: f64,
    },
}

impl ActuatorLenModel {
    /// Evaluate analytical `∂f / ∂length` honoring MuJoCo `mjd_actuatorDerivSkip` and
    /// `mjd_actuatorLenDeriv` (`engine_derivative.c:4697-4871`):
    /// - `joint_actfrc_clamped` zeroes every joint-transmitted actuator derivative;
    /// - for non-DC-motor actuators, `force_clamped || tendon_actfrc_clamped` returns `0.0`;
    /// - for `DcMotor`, mechanical cogging torque `A * N_p * cos(N_p * l + phi)` bypasses
    ///   electrical force clamping, while electrical controller `dV/dl` is zeroed under
    ///   `sat.force_clamped || force_clamped || tendon_actfrc_clamped || sat.voltage_clamped`.
    ///
    /// # Errors
    /// Refuses non-finite inputs or non-positive resistance / motor constant / timestep.
    #[allow(clippy::too_many_lines)]
    pub fn evaluate(
        self,
        force_clamped: bool,
        tendon_actfrc_clamped: bool,
        joint_actfrc_clamped: bool,
    ) -> Result<f64, DerivativeError> {
        if joint_actfrc_clamped {
            return Ok(0.0);
        }
        let val = match self {
            Self::Affine {
                bias_kl,
                gain_kl,
                input,
            } => {
                if force_clamped || tendon_actfrc_clamped {
                    0.0
                } else {
                    bias_kl + gain_kl * input
                }
            }
            Self::PositionServo { kp } => {
                if force_clamped || tendon_actfrc_clamped {
                    0.0
                } else {
                    -kp
                }
            }
            Self::Muscle {
                df_gain_dlen,
                df_bias_dlen,
                activation,
            } => {
                if force_clamped || tendon_actfrc_clamped {
                    0.0
                } else {
                    df_bias_dlen + df_gain_dlen * activation
                }
            }
            Self::DcMotor {
                resistance_ohm,
                nominal_resistance_ohm,
                motor_const_nm_per_a,
                controller_kp,
                has_controller_pos,
                electrical_tau_s,
                act_early,
                timestep_s,
                cogging_amp,
                cogging_poles,
                cogging_phase,
                length,
                sat,
            } => {
                if !resistance_ohm.is_finite() || resistance_ohm <= 0.0 {
                    return Err(DerivativeError::InvalidParameter {
                        field: "dcmotor.resistance_ohm",
                        value: resistance_ohm,
                    });
                }
                if !motor_const_nm_per_a.is_finite() || motor_const_nm_per_a <= 0.0 {
                    return Err(DerivativeError::InvalidParameter {
                        field: "dcmotor.motor_const_nm_per_a",
                        value: motor_const_nm_per_a,
                    });
                }
                if !electrical_tau_s.is_finite() || electrical_tau_s < 0.0 {
                    return Err(DerivativeError::InvalidParameter {
                        field: "dcmotor.electrical_tau_s",
                        value: electrical_tau_s,
                    });
                }
                let mut df_dl = 0.0_f64;
                // Mechanical cogging is added post-clamp, so it survives DCMOTOR_SAT_FORCE.
                if cogging_amp != 0.0 {
                    df_dl += cogging_amp
                        * cogging_poles
                        * det::cos(cogging_poles * length + cogging_phase);
                }
                let elec_clamped = sat.force_clamped || force_clamped || tendon_actfrc_clamped;
                if !elec_clamped
                    && !sat.voltage_clamped
                    && has_controller_pos
                    && controller_kp != 0.0
                {
                    let r0 = nominal_resistance_ohm.max(MIN_DENOMINATOR);
                    let k = motor_const_nm_per_a;
                    let dv_dl = -controller_kp * r0 / k;
                    if electrical_tau_s > 0.0 {
                        if act_early && !sat.dimax_clamped {
                            if !timestep_s.is_finite() || timestep_s <= 0.0 {
                                return Err(DerivativeError::InvalidParameter {
                                    field: "dcmotor.timestep_s",
                                    value: timestep_s,
                                });
                            }
                            let ratio = timestep_s / electrical_tau_s;
                            let s = if ratio < EXACT_FILTER_SPLIT {
                                -det::expm1(-ratio)
                            } else {
                                1.0 - det::exp(-ratio)
                            };
                            df_dl += k * dv_dl * s / resistance_ohm;
                        }
                    } else {
                        df_dl += k * dv_dl / resistance_ohm;
                    }
                }
                df_dl
            }
            Self::Custom { df_dlen } => {
                if force_clamped || tendon_actfrc_clamped {
                    0.0
                } else {
                    df_dlen
                }
            }
        };
        if !val.is_finite() {
            return Err(DerivativeError::InvalidParameter {
                field: "actuator_len.df_dlen",
                value: val,
            });
        }
        Ok(val)
    }
}

/// One actuator row entry for analytical `∂qfrc_act / ∂qpos` assembly ([`actuator_len_deriv_into`]).
#[derive(Clone, Copy, Debug)]
pub struct ActuatorLenEntry<'a> {
    /// Generalized velocity DoF indices (`0..nv`) where the transmission Jacobian is nonzero.
    pub dof_indices: &'a [usize],
    /// Transmission Jacobian entries `J_i` aligned with `dof_indices`.
    pub jacobian: &'a [f64],
    /// Constitutive `∂f / ∂length` law.
    pub model: ActuatorLenModel,
    /// Skip when the actuator is disabled (`mj_actuatorDisabled`).
    pub disabled: bool,
    /// Skip when the actuator belongs to a sleeping tree (`mjS_ASLEEP`).
    pub asleep: bool,
    /// `true` when `actuator_force` is clamped against `forcerange`.
    pub force_clamped: bool,
    /// `true` when the driving tendon's total actuator force is clamped by `tendon_actfrcrange`.
    pub tendon_actfrc_clamped: bool,
    /// `true` when the target joint's total actuator force is clamped by `jnt_actfrcrange`.
    pub joint_actfrc_clamped: bool,
}

/// Assemble the analytical actuator length-derivative contribution
/// `out_dense = sum_i J_iᵀ (∂f_i / ∂l_i) J_i` (`nv × nv`, row-major, zero heap allocations),
/// matching MuJoCo `mjd_actuatorLenDeriv` + `mjd_actuatorDerivSkip`
/// (`engine_derivative.c:4697-4871`).
///
/// # Errors
/// Refuses dimension mismatches, out-of-range DoF indices, non-finite inputs, or
/// invalid actuator derivative parameters.
pub fn actuator_len_deriv_into(
    nv: usize,
    entries: &[ActuatorLenEntry<'_>],
    out_dense: &mut [f64],
) -> Result<(), DerivativeError> {
    let nn = nv.checked_mul(nv).ok_or(DerivativeError::LengthMismatch {
        field: "actuator_len_deriv.out_dense",
        expected: usize::MAX,
        actual: out_dense.len(),
    })?;
    check_len("actuator_len_deriv.out_dense", out_dense.len(), nn)?;
    out_dense.fill(0.0);
    for entry in entries {
        if entry.disabled || entry.asleep {
            continue;
        }
        check_len(
            "actuator_len_deriv.jacobian",
            entry.jacobian.len(),
            entry.dof_indices.len(),
        )?;
        check_slice_finite("actuator_len_deriv.jacobian", entry.jacobian)?;
        for &d in entry.dof_indices {
            if d >= nv {
                return Err(DerivativeError::IndexOutOfRange {
                    field: "actuator_len_deriv.dof_indices",
                    index: d,
                    limit: nv,
                });
            }
        }
        let df_dl = entry.model.evaluate(
            entry.force_clamped,
            entry.tendon_actfrc_clamped,
            entry.joint_actfrc_clamped,
        )?;
        if df_dl == 0.0 {
            continue;
        }
        for (&r, &jr) in entry.dof_indices.iter().zip(entry.jacobian.iter()) {
            let s = df_dl * jr;
            let row_off = r * nv;
            for (&c, &jc) in entry.dof_indices.iter().zip(entry.jacobian.iter()) {
                out_dense[row_off + c] += s * jc;
            }
        }
    }
    Ok(())
}

/// Sparse rank-1 velocity derivative row contributing `df_dvel * Jᵀ J` to `qDeriv`
/// (MuJoCo `addJTBJSparse`).
#[derive(Clone, Copy, Debug)]
pub struct SparseVelDerivRow<'a> {
    /// Generalized velocity DoF indices (`0..nv`) where the row Jacobian is nonzero.
    pub dof_indices: &'a [usize],
    /// Jacobian entries aligned one-for-one with `dof_indices`.
    pub jacobian: &'a [f64],
    /// Analytical scalar derivative `∂f_row / ∂(J_row · qvel)`.
    pub df_dvel: f64,
}

/// Compiled immutable unsymmetric CSR sparsity pattern for `qDeriv` (`D`),
/// body ancestor sets (`Anc`), and body ancestor+descendant sets (`B`).
///
/// Matches MuJoCo's `m->D_*` and `m->B_*` sparsity tables, optionally unioned
/// with extra cross-branch actuator or tendon coupling patterns so no nonzero
/// entry of `qDeriv` is dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VelocityJacobianPattern {
    nlink: usize,
    nv: usize,
    ntree: usize,
    // Link ancestor DoFs `Anc(i)` (exact prefix of child's `Anc`).
    anc_adr: Vec<usize>,
    anc_len: Vec<usize>,
    anc_col: Vec<usize>,
    // Link ancestor ∪ descendant DoFs `B(i)` (sorted ascending).
    b_adr: Vec<usize>,
    b_len: Vec<usize>,
    b_col: Vec<usize>,
    // Precomputed index maps eliminating column merging on the hot path.
    anc_to_b: Vec<usize>,
    child_to_parent_b: Vec<usize>,
    // Link/DoF topology maps.
    link_parent: Vec<Option<usize>>,
    link_tree: Vec<usize>,
    dof_link: Vec<usize>,
    dof_tree: Vec<usize>,
    // Full unsymmetric row-major CSR pattern `D` for `qDeriv` (nv × nv).
    row_adr: Vec<usize>,
    row_nnz: Vec<usize>,
    col_ind: Vec<usize>,
    diag_pos: Vec<usize>,
    // Direct map from `B(dof_link[d])` slot to `D` value slot for `qDeriv -= cdof[d] · Dcfrc`.
    dof_b_to_d: Vec<usize>,
}

impl VelocityJacobianPattern {
    /// Compile the pure tree-structured unsymmetric `D` pattern for `model`
    /// (`row d` holds `Anc(link(d)) ∪ Desc(link(d))`).
    #[must_use]
    pub fn from_model(model: &ArticulatedModel) -> Arc<Self> {
        // Pure tree pattern has no external indices to validate, so unwrap is unreachable.
        Self::from_model_with_couplings(model, &[]).unwrap_or_else(|_| unreachable!())
    }

    /// Compile the unsymmetric `D` pattern for `model`, unioning the outer
    /// products `idx × idx` of every supplied sparse coupling DoF-index slice
    /// (for cross-branch actuators or tendons).
    ///
    /// # Errors
    /// Refuses any DoF index `>= model.dof_count()`.
    #[allow(clippy::too_many_lines)]
    pub fn from_model_with_couplings(
        model: &ArticulatedModel,
        extra_coupling_dofs: &[&[usize]],
    ) -> Result<Arc<Self>, DerivativeError> {
        let nlink = model.link_count();
        let nv = model.dof_count();
        let ntree = model.tree_count();

        let mut link_parent = Vec::with_capacity(nlink);
        let mut link_tree = Vec::with_capacity(nlink);
        let mut dof_link = vec![0usize; nv];
        let mut dof_tree = vec![0usize; nv];
        let mut anc_vecs: Vec<Vec<usize>> = Vec::with_capacity(nlink);

        for (i, link) in model.links().iter().enumerate() {
            let parent = link.parent();
            let tree = model.tree_id(i).unwrap_or(0);
            link_parent.push(parent);
            link_tree.push(tree);

            let mut anc = match parent {
                Some(p) => anc_vecs[p].clone(),
                None => Vec::new(),
            };
            if let Some(va) = model.dof_index(i) {
                let dnum = link.joint().dof_count();
                for c in 0..dnum {
                    let d = va + c;
                    dof_link[d] = i;
                    dof_tree[d] = tree;
                    anc.push(d);
                }
            }
            anc_vecs.push(anc);
        }

        // B(i) = Anc(i) U Desc(i) via reverse-order sorted merge.
        let mut b_vecs: Vec<Vec<usize>> = anc_vecs.clone();
        for i in (0..nlink).rev() {
            if let Some(p) = link_parent[i]
                && !b_vecs[i].is_empty()
            {
                let child = b_vecs[i].clone();
                merge_sorted_unique(&mut b_vecs[p], &child);
            }
        }

        // Flatten Anc and B tables.
        let mut anc_adr = Vec::with_capacity(nlink);
        let mut anc_len = Vec::with_capacity(nlink);
        let mut anc_col = Vec::new();
        for v in &anc_vecs {
            anc_adr.push(anc_col.len());
            anc_len.push(v.len());
            anc_col.extend_from_slice(v);
        }

        let mut b_adr = Vec::with_capacity(nlink);
        let mut b_len = Vec::with_capacity(nlink);
        let mut b_col = Vec::new();
        for v in &b_vecs {
            b_adr.push(b_col.len());
            b_len.push(v.len());
            b_col.extend_from_slice(v);
        }

        // Precompute Anc(i) -> B(i) slot map and B(i) -> B(parent(i)) slot map.
        let mut anc_to_b = Vec::with_capacity(anc_col.len());
        for i in 0..nlink {
            let b_slice = &b_vecs[i];
            for &d in &anc_vecs[i] {
                let pos = b_slice.binary_search(&d).unwrap_or_else(|_| unreachable!());
                anc_to_b.push(b_adr[i] + pos);
            }
        }

        let mut child_to_parent_b = vec![0usize; b_col.len()];
        for i in 0..nlink {
            if let Some(p) = link_parent[i] {
                let pb_slice = &b_vecs[p];
                let pb_base = b_adr[p];
                let cb_base = b_adr[i];
                for (slot, &d) in b_vecs[i].iter().enumerate() {
                    let pos = pb_slice
                        .binary_search(&d)
                        .unwrap_or_else(|_| unreachable!());
                    child_to_parent_b[cb_base + slot] = pb_base + pos;
                }
            }
        }

        // Build full unsymmetric CSR D = B(dof_link[d]) union extra coupling outer products.
        let mut d_rows: Vec<Vec<usize>> = (0..nv).map(|d| b_vecs[dof_link[d]].clone()).collect();
        for &idxs in extra_coupling_dofs {
            for &d in idxs {
                if d >= nv {
                    return Err(DerivativeError::IndexOutOfRange {
                        field: "extra_coupling_dofs",
                        index: d,
                        limit: nv,
                    });
                }
            }
            let mut sorted = idxs.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            for &r in &sorted {
                merge_sorted_unique(&mut d_rows[r], &sorted);
            }
        }

        let mut row_adr = Vec::with_capacity(nv);
        let mut row_nnz = Vec::with_capacity(nv);
        let mut col_ind = Vec::new();
        let mut diag_pos = Vec::with_capacity(nv);
        for (r, row) in d_rows.iter().enumerate() {
            let start = col_ind.len();
            row_adr.push(start);
            row_nnz.push(row.len());
            col_ind.extend_from_slice(row);
            let diag_off = row.binary_search(&r).unwrap_or_else(|_| unreachable!());
            diag_pos.push(start + diag_off);
        }

        let mut dof_b_to_d = Vec::new();
        for d in 0..nv {
            let body = dof_link[d];
            let d_row = &d_rows[d];
            let d_base = row_adr[d];
            for &col in &b_vecs[body] {
                let off = d_row.binary_search(&col).unwrap_or_else(|_| unreachable!());
                dof_b_to_d.push(d_base + off);
            }
        }

        Ok(Arc::new(Self {
            nlink,
            nv,
            ntree,
            anc_adr,
            anc_len,
            anc_col,
            b_adr,
            b_len,
            b_col,
            anc_to_b,
            child_to_parent_b,
            link_parent,
            link_tree,
            dof_link,
            dof_tree,
            row_adr,
            row_nnz,
            col_ind,
            diag_pos,
            dof_b_to_d,
        }))
    }

    /// Number of links in the compiled model.
    #[must_use]
    pub const fn link_count(&self) -> usize {
        self.nlink
    }

    /// Number of generalized velocity DoFs (`nv`).
    #[must_use]
    pub const fn dof_count(&self) -> usize {
        self.nv
    }

    /// Number of structural nonzero entries (`nD`) in the unsymmetric CSR matrix.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_ind.len()
    }

    /// Number of body-to-dof sparsity slots (`nB`).
    #[must_use]
    pub fn body_dof_nnz(&self) -> usize {
        self.b_col.len()
    }

    /// CSR row start addresses (length `nv`).
    #[must_use]
    pub fn row_adr(&self) -> &[usize] {
        &self.row_adr
    }

    /// CSR row nonzero counts (length `nv`).
    #[must_use]
    pub fn row_nnz(&self) -> &[usize] {
        &self.row_nnz
    }

    /// Sorted column indices across all rows (length `nnz`).
    #[must_use]
    pub fn col_ind(&self) -> &[usize] {
        &self.col_ind
    }

    /// Flat index of the diagonal entry `(d, d)` for every row `d` in `0..nv`.
    #[must_use]
    pub fn diag_pos(&self) -> &[usize] {
        &self.diag_pos
    }

    /// Locate the flat CSR value slot for `(row, col)`, or `None` if absent.
    #[must_use]
    pub fn find_slot(&self, row: usize, col: usize) -> Option<usize> {
        if row >= self.nv || col >= self.nv {
            return None;
        }
        let start = self.row_adr[row];
        let end = start + self.row_nnz[row];
        self.col_ind[start..end]
            .binary_search(&col)
            .ok()
            .map(|off| start + off)
    }

    fn check_model(&self, model: &ArticulatedModel) -> Result<(), DerivativeError> {
        if self.nlink != model.link_count()
            || self.nv != model.dof_count()
            || self.ntree != model.tree_count()
        {
            return Err(DerivativeError::Articulated(
                ArticulatedError::WorkspaceModelMismatch,
            ));
        }
        Ok(())
    }
}

fn merge_sorted_unique(dst: &mut Vec<usize>, src: &[usize]) {
    if src.is_empty() {
        return;
    }
    let mut merged = Vec::with_capacity(dst.len() + src.len());
    let mut i = 0usize;
    let mut j = 0usize;
    while i < dst.len() && j < src.len() {
        if dst[i] < src[j] {
            merged.push(dst[i]);
            i += 1;
        } else if src[j] < dst[i] {
            merged.push(src[j]);
            j += 1;
        } else {
            merged.push(dst[i]);
            i += 1;
            j += 1;
        }
    }
    merged.extend_from_slice(&dst[i..]);
    merged.extend_from_slice(&src[j..]);
    *dst = merged;
}

/// Unsymmetric sparse row-major CSR matrix storing `qDeriv` (or `∂qfrc_bias/∂qvel`).
#[derive(Clone, Debug)]
pub struct SparseVelocityJacobian {
    pattern: Arc<VelocityJacobianPattern>,
    values: Vec<f64>,
}

impl SparseVelocityJacobian {
    /// Allocate a zero-initialized sparse Jacobian over `pattern`.
    #[must_use]
    pub fn new(pattern: &Arc<VelocityJacobianPattern>) -> Self {
        Self {
            pattern: Arc::clone(pattern),
            values: vec![0.0_f64; pattern.nnz()],
        }
    }

    /// Zero all numeric entries without releasing capacity.
    pub fn clear(&mut self) {
        self.values.fill(0.0);
    }

    /// Borrow the immutable sparsity pattern.
    #[must_use]
    pub fn pattern(&self) -> &Arc<VelocityJacobianPattern> {
        &self.pattern
    }

    /// Generalized velocity dimension `nv`.
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.pattern.dof_count()
    }

    /// Number of stored structural nonzeros.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Borrow flat CSR numeric entries.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Mutably borrow flat CSR numeric entries.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Borrow `(col_indices, values)` for `row`.
    #[must_use]
    pub fn row(&self, row: usize) -> (&[usize], &[f64]) {
        let start = self.pattern.row_adr[row];
        let end = start + self.pattern.row_nnz[row];
        (&self.pattern.col_ind[start..end], &self.values[start..end])
    }

    /// Read entry `(row, col)`, returning `0.0` when structurally absent.
    #[must_use]
    pub fn entry(&self, row: usize, col: usize) -> f64 {
        self.pattern
            .find_slot(row, col)
            .map_or(0.0, |slot| self.values[slot])
    }

    /// Accumulate `delta` into structural entry `(row, col)`.
    ///
    /// # Errors
    /// Returns [`DerivativeError::EntryOutsideSparsityPattern`] if `(row, col)` is absent.
    pub fn add_entry(&mut self, row: usize, col: usize, delta: f64) -> Result<(), DerivativeError> {
        let slot = self
            .pattern
            .find_slot(row, col)
            .ok_or(DerivativeError::EntryOutsideSparsityPattern { row, col })?;
        self.values[slot] += delta;
        Ok(())
    }

    /// Compute matrix-vector product `y = J * x` without allocating.
    ///
    /// # Errors
    /// Refuses mismatched lengths or non-finite inputs.
    pub fn mul_vec_into(&self, x: &[f64], y: &mut [f64]) -> Result<(), DerivativeError> {
        let nv = self.pattern.nv;
        check_len_finite("sparse_vel_jac.x", x, nv)?;
        check_len("sparse_vel_jac.y", y.len(), nv)?;
        for (r, yr) in y.iter_mut().enumerate() {
            let (cols, vals) = self.row(r);
            let mut sum = 0.0_f64;
            for (&c, &v) in cols.iter().zip(vals) {
                sum += v * x[c];
            }
            *yr = sum;
        }
        Ok(())
    }

    /// Materialize a dense row-major `nv × nv` copy for diagnostics or verification.
    #[must_use]
    pub fn to_dense(&self) -> Vec<f64> {
        let nv = self.pattern.nv;
        let mut dense = vec![0.0_f64; nv * nv];
        for r in 0..nv {
            let (cols, vals) = self.row(r);
            let row_base = r * nv;
            for (&c, &v) in cols.iter().zip(vals) {
                dense[row_base + c] = v;
            }
        }
        dense
    }
}

/// Caller-owned, zero-warm-allocation scratch workspace for analytical sparse
/// `mjd_rne_vel` and [`smooth_vel_jacobian_into`].
pub struct SmoothVelWorkspace {
    pattern: Arc<VelocityJacobianPattern>,
    dcvel: Vec<SpatialVec6>,
    dcacc: Vec<SpatialVec6>,
    dcfrc: Vec<SpatialVec6>,
}

impl SmoothVelWorkspace {
    /// Allocate scratch sized for `pattern`.
    #[must_use]
    pub fn new(pattern: &Arc<VelocityJacobianPattern>) -> Self {
        let n_anc = pattern.anc_col.len();
        let n_b = pattern.b_col.len();
        Self {
            pattern: Arc::clone(pattern),
            dcvel: vec![[0.0_f64; 6]; n_anc],
            dcacc: vec![[0.0_f64; 6]; n_anc],
            dcfrc: vec![[0.0_f64; 6]; n_b],
        }
    }

    /// Borrow the bound [`VelocityJacobianPattern`].
    #[must_use]
    pub fn pattern(&self) -> &Arc<VelocityJacobianPattern> {
        &self.pattern
    }

    /// Safe pointer-and-capacity fingerprint proving zero warm heap allocations.
    #[must_use]
    pub fn allocation_snapshot(&self) -> WorkspaceAllocationSnapshot {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut bytes: usize = 0;
        mix_slice(&mut h, &mut bytes, &self.dcvel);
        mix_slice(&mut h, &mut bytes, &self.dcacc);
        mix_slice(&mut h, &mut bytes, &self.dcfrc);
        WorkspaceAllocationSnapshot {
            total_capacity_bytes: bytes,
            fingerprint: h,
        }
    }
}

/// Inputs for analytical sparse [`smooth_vel_jacobian`] (`mjd_smooth_vel`).
#[derive(Clone, Copy, Debug)]
pub struct SmoothVelInputs<'a> {
    /// Prescribed base boundary state (only `world_from_base` and `twist_body` affect `∂bias/∂v`).
    pub base: BaseState,
    /// When `true`, include `-odd_poly_damping_derivative(d0, dpoly, qvel[d])`
    /// from each link's declared `JointDynamicsParams`.
    pub include_model_joint_damping: bool,
    /// Optional extra per-DoF linear damping coefficients (empty or length `nv`).
    pub extra_dof_damping: &'a [f64],
    /// Optional extra per-DoF odd-polynomial damping coefficients `[d1, d2]` (empty or length `nv`).
    pub extra_dof_damping_poly: &'a [[f64; 2]],
    /// Optional passive sparse damping rows (e.g. tendon polynomial damping `df_dvel * Jᵀ J`).
    pub passive_rows: &'a [SparseVelDerivRow<'a>],
    /// Optional actuator velocity derivative rows (`df_dvel * Jᵀ J`).
    pub actuator_rows: &'a [SparseVelDerivRow<'a>],
    /// When `true`, subtract analytical `mjd_rne_vel` (`∂qfrc_bias / ∂qvel`, matching MuJoCo `implicit`);
    /// when `false`, omit bias velocity derivative (matching MuJoCo `implicitfast`).
    pub include_bias: bool,
    /// Optional per-tree awake flags (length `model.tree_count()`); `None` treats all trees awake.
    pub tree_awake: Option<&'a [bool]>,
}

impl SmoothVelInputs<'_> {
    /// Construct default inputs for a stationary base with model joint damping enabled.
    #[must_use]
    pub fn stationary(include_bias: bool) -> Self {
        Self {
            base: BaseState::stationary(Se3::identity()),
            include_model_joint_damping: true,
            extra_dof_damping: &[],
            extra_dof_damping_poly: &[],
            passive_rows: &[],
            actuator_rows: &[],
            include_bias,
            tree_awake: None,
        }
    }
}

/// Core recursive shared-frame `mjd_rne_vel` accumulator operating on already-populated
/// `com_ws` (`com_pos_into` + `com_vel_into`). Accumulates `sign * (∂qfrc_bias / ∂qvel)`
/// directly into `out` with zero heap allocations.
///
/// Pass `sign = -1.0` for `mjd_smooth_vel` (`qDeriv -= ∂qfrc_bias/∂qvel`) or
/// `sign = +1.0` for standalone `+∂qfrc_bias/∂qvel`.
#[allow(clippy::too_many_lines)]
fn accumulate_rne_vel_from_com(
    model: &ArticulatedModel,
    qvel: &[f64],
    tree_awake: Option<&[bool]>,
    sign: f64,
    com_ws: &ComFrameWorkspace,
    ws: &mut SmoothVelWorkspace,
    out: &mut SparseVelocityJacobian,
) -> Result<(), DerivativeError> {
    let pat = &ws.pattern;
    pat.check_model(model)?;
    if !Arc::ptr_eq(pat, &out.pattern) {
        return Err(DerivativeError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    if com_ws.link_count() != pat.nlink || com_ws.dof_count() != pat.nv {
        return Err(DerivativeError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    check_len_finite("rne_vel.qvel", qvel, pat.nv)?;
    if let Some(awake) = tree_awake {
        check_len("rne_vel.tree_awake", awake.len(), pat.ntree)?;
    }

    let cdof = com_ws.cdof();
    let cdof_dot = com_ws.cdof_dot();
    let cvel = com_ws.cvel();
    let cinert = com_ws.cinert();

    // Forward pass over links: compute Dcvel[i], Dcacc[i] over Anc(i),
    // and scatter local inertial + Coriolis wrench derivatives into Dcfrc[i] over B(i).
    for (i, link) in model.links().iter().enumerate() {
        let tree = pat.link_tree[i];
        if let Some(awake) = tree_awake
            && !awake[tree]
        {
            continue;
        }
        let a_start = pat.anc_adr[i];
        let a_len = pat.anc_len[i];
        let b_start = pat.b_adr[i];
        let b_len = pat.b_len[i];

        ws.dcfrc[b_start..b_start + b_len].fill([0.0_f64; 6]);

        let p_len = match pat.link_parent[i] {
            Some(p) => {
                let pa_start = pat.anc_adr[p];
                let len = pat.anc_len[p];
                for s in 0..len {
                    ws.dcvel[a_start + s] = ws.dcvel[pa_start + s];
                    ws.dcacc[a_start + s] = ws.dcacc[pa_start + s];
                }
                len
            }
            None => 0,
        };
        ws.dcvel[a_start + p_len..a_start + a_len].fill([0.0_f64; 6]);
        ws.dcacc[a_start + p_len..a_start + a_len].fill([0.0_f64; 6]);

        if let Some(va) = model.dof_index(i) {
            match link.joint().kind() {
                JointKind::Fixed => {}
                JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                    let axis = cdof[va];
                    let qv = qvel[va];
                    for s in 0..p_len {
                        let dm = cross_motion(&ws.dcvel[a_start + s], &axis);
                        let acc_slot = &mut ws.dcacc[a_start + s];
                        for k in 0..6 {
                            acc_slot[k] += qv * dm[k];
                        }
                    }
                    add_vec6_in_place(&mut ws.dcacc[a_start + p_len], &cdof_dot[va]);
                    ws.dcvel[a_start + p_len] = axis;
                }
                JointKind::Ball => {
                    // By bilinearity of `cross_motion`, sum_c qv_c * (dv x cdof_c) = dv x v_joint.
                    let mut v_joint = [0.0_f64; 6];
                    for c in 0..3 {
                        let ax = cdof[va + c];
                        let qv = qvel[va + c];
                        for k in 0..6 {
                            v_joint[k] += qv * ax[k];
                        }
                    }
                    for s in 0..p_len {
                        let dm = cross_motion(&ws.dcvel[a_start + s], &v_joint);
                        add_vec6_in_place(&mut ws.dcacc[a_start + s], &dm);
                    }
                    for c in 0..3 {
                        add_vec6_in_place(&mut ws.dcacc[a_start + p_len + c], &cdof_dot[va + c]);
                        ws.dcvel[a_start + p_len + c] = cdof[va + c];
                    }
                }
                JointKind::Free => {
                    // Linear axes (parent frame) come first; rotational axes (body frame)
                    // differentiate `cross_motion(cvel_after_lin, cdof_rot)`.
                    for c in 0..3 {
                        add_vec6_in_place(&mut ws.dcacc[a_start + p_len + c], &cdof_dot[va + c]);
                        ws.dcvel[a_start + p_len + c] = cdof[va + c];
                    }
                    let mut v_rot = [0.0_f64; 6];
                    for c in 3..6 {
                        let ax = cdof[va + c];
                        let qv = qvel[va + c];
                        for k in 0..6 {
                            v_rot[k] += qv * ax[k];
                        }
                    }
                    for s in 0..(p_len + 3) {
                        let dm = cross_motion(&ws.dcvel[a_start + s], &v_rot);
                        add_vec6_in_place(&mut ws.dcacc[a_start + s], &dm);
                    }
                    for c in 3..6 {
                        add_vec6_in_place(&mut ws.dcacc[a_start + p_len + c], &cdof_dot[va + c]);
                        ws.dcvel[a_start + p_len + c] = cdof[va + c];
                    }
                }
            }
        }

        let ci = &cinert[i];
        let vi = &cvel[i];
        let hi = mul_inert_vec(ci, vi);
        for s in 0..a_len {
            let dv = &ws.dcvel[a_start + s];
            let da = &ws.dcacc[a_start + s];
            let ida = mul_inert_vec(ci, da);
            let idv = mul_inert_vec(ci, dv);
            let cf_vel = cross_force(dv, &hi);
            let cf_frc = cross_force(vi, &idv);
            let b_slot = pat.anc_to_b[a_start + s];
            ws.dcfrc[b_slot] = [
                ida[0] + cf_vel[0] + cf_frc[0],
                ida[1] + cf_vel[1] + cf_frc[1],
                ida[2] + cf_vel[2] + cf_frc[2],
                ida[3] + cf_vel[3] + cf_frc[3],
                ida[4] + cf_vel[4] + cf_frc[4],
                ida[5] + cf_vel[5] + cf_frc[5],
            ];
        }
    }

    // Backward pass over links: accumulate Dcfrc[parent] += Dcfrc[child] along B(i) ⊆ B(parent).
    for i in (0..pat.nlink).rev() {
        if pat.link_parent[i].is_none() {
            continue;
        }
        if let Some(awake) = tree_awake
            && !awake[pat.link_tree[i]]
        {
            continue;
        }
        let b_start = pat.b_adr[i];
        let b_end = b_start + pat.b_len[i];
        for c_slot in b_start..b_end {
            let p_slot = pat.child_to_parent_b[c_slot];
            let child_vec = ws.dcfrc[c_slot];
            add_vec6_in_place(&mut ws.dcfrc[p_slot], &child_vec);
        }
    }

    // Project onto each DoF's motion axis `cdof[d]`.
    let mut map_cursor = 0usize;
    for d in 0..pat.nv {
        let body = pat.dof_link[d];
        let b_start = pat.b_adr[body];
        let b_len = pat.b_len[body];
        let is_awake = tree_awake.is_none_or(|flags| flags[pat.dof_tree[d]]);
        if is_awake {
            let axis = &cdof[d];
            for off in 0..b_len {
                let d_slot = pat.dof_b_to_d[map_cursor + off];
                out.values[d_slot] += sign * dot6(axis, &ws.dcfrc[b_start + off]);
            }
        }
        map_cursor += b_len;
    }

    Ok(())
}

/// Compute the analytical sparse RNEA bias velocity Jacobian `+∂qfrc_bias / ∂qvel`
/// (MuJoCo `mjd_rne_vel` with positive sign) from an already-populated `com_ws`
/// (`com_pos_into` + `com_vel_into`). Zero heap allocations.
///
/// # Errors
/// Refuses model/workspace/pattern mismatches, non-finite velocities, or invalid `tree_awake`.
pub fn rne_vel_jacobian_from_com_into(
    model: &ArticulatedModel,
    qvel: &[f64],
    tree_awake: Option<&[bool]>,
    com_ws: &ComFrameWorkspace,
    ws: &mut SmoothVelWorkspace,
    out: &mut SparseVelocityJacobian,
) -> Result<(), DerivativeError> {
    out.clear();
    accumulate_rne_vel_from_com(model, qvel, tree_awake, 1.0, com_ws, ws, out)
}

/// Compute the analytical sparse RNEA bias velocity Jacobian `+∂qfrc_bias / ∂qvel`
/// into `out`, running `com_pos_into` and `com_vel_into` first. Zero warm allocations.
///
/// # Errors
/// Propagates kinematics, validation, or workspace mismatch errors.
pub fn rne_vel_jacobian_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    tree_awake: Option<&[bool]>,
    com_ws: &mut ComFrameWorkspace,
    ws: &mut SmoothVelWorkspace,
    out: &mut SparseVelocityJacobian,
) -> Result<(), DerivativeError> {
    com_pos_into(model, base, qpos, com_ws)?;
    com_vel_into(model, base, qvel, com_ws)?;
    rne_vel_jacobian_from_com_into(model, qvel, tree_awake, com_ws, ws, out)
}

fn add_jtbj_sparse(
    rows: &[SparseVelDerivRow<'_>],
    field: &'static str,
    tree_awake: Option<&[bool]>,
    out: &mut SparseVelocityJacobian,
) -> Result<(), DerivativeError> {
    let nv = out.pattern.nv;
    for row in rows {
        check_len(field, row.jacobian.len(), row.dof_indices.len())?;
        if !row.df_dvel.is_finite() {
            return Err(DerivativeError::InvalidParameter {
                field,
                value: row.df_dvel,
            });
        }
        check_slice_finite(field, row.jacobian)?;
        let mut any_awake = tree_awake.is_none();
        for &d in row.dof_indices {
            if d >= nv {
                return Err(DerivativeError::IndexOutOfRange {
                    field,
                    index: d,
                    limit: nv,
                });
            }
            if let Some(flags) = tree_awake
                && flags[out.pattern.dof_tree[d]]
            {
                any_awake = true;
            }
        }
        if !any_awake || row.df_dvel == 0.0 {
            continue;
        }
        let scale = row.df_dvel;
        for (&r, &jr) in row.dof_indices.iter().zip(row.jacobian) {
            if jr == 0.0 {
                continue;
            }
            if let Some(flags) = tree_awake
                && !flags[out.pattern.dof_tree[r]]
            {
                continue;
            }
            let sjr = scale * jr;
            for (&c, &jc) in row.dof_indices.iter().zip(row.jacobian) {
                if jc == 0.0 {
                    continue;
                }
                out.add_entry(r, c, sjr * jc)?;
            }
        }
    }
    Ok(())
}

/// Assemble exact analytical sparse
/// `qDeriv = ∂(qfrc_actuator + qfrc_passive - [qfrc_bias]) / ∂qvel`
/// (MuJoCo `mjd_smooth_vel`) using precomputed `com_ws` (`com_pos_into` + `com_vel_into`
/// must already have been executed whenever `inputs.include_bias == true`).
/// Zero heap allocations.
///
/// # Errors
/// Refuses mismatched dimensions, non-finite inputs, model/workspace mismatch, or
/// coupling entries outside `out.pattern()`.
#[allow(clippy::too_many_lines)]
pub fn smooth_vel_jacobian_from_com_into(
    model: &ArticulatedModel,
    qvel: &[f64],
    inputs: &SmoothVelInputs<'_>,
    com_ws: &ComFrameWorkspace,
    ws: &mut SmoothVelWorkspace,
    out: &mut SparseVelocityJacobian,
) -> Result<(), DerivativeError> {
    ws.pattern.check_model(model)?;
    if !Arc::ptr_eq(&ws.pattern, &out.pattern) {
        return Err(DerivativeError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    let nv = ws.pattern.nv;
    check_len_finite("smooth_vel.qvel", qvel, nv)?;
    if !inputs.extra_dof_damping.is_empty() {
        check_len_finite("smooth_vel.extra_dof_damping", inputs.extra_dof_damping, nv)?;
    }
    if !inputs.extra_dof_damping_poly.is_empty() {
        check_len(
            "smooth_vel.extra_dof_damping_poly",
            inputs.extra_dof_damping_poly.len(),
            nv,
        )?;
        for (i, poly) in inputs.extra_dof_damping_poly.iter().enumerate() {
            if !poly[0].is_finite() || !poly[1].is_finite() {
                return Err(DerivativeError::NonFinite {
                    field: "smooth_vel.extra_dof_damping_poly",
                    index: i,
                });
            }
        }
    }
    if let Some(awake) = inputs.tree_awake {
        check_len("smooth_vel.tree_awake", awake.len(), ws.pattern.ntree)?;
    }

    out.clear();

    // 1. Actuator velocity derivatives: qDeriv += ∂qfrc_actuator / ∂qvel.
    add_jtbj_sparse(
        inputs.actuator_rows,
        "smooth_vel.actuator_rows",
        inputs.tree_awake,
        out,
    )?;

    // 2. Passive diagonal odd-polynomial joint damping: qDeriv -= d/dv(v * coeff(v)).
    if inputs.include_model_joint_damping {
        for (i, link) in model.links().iter().enumerate() {
            let Some(va) = model.dof_index(i) else {
                continue;
            };
            if let Some(flags) = inputs.tree_awake
                && !flags[out.pattern.link_tree[i]]
            {
                continue;
            }
            let dyn_p = link.joint().dynamics();
            let d0 = dyn_p.damping();
            let dpoly = dyn_p.damping_poly();
            if d0 != 0.0 || dpoly[0] != 0.0 || dpoly[1] != 0.0 {
                for c in 0..link.joint().dof_count() {
                    let d = va + c;
                    let slot = out.pattern.diag_pos[d];
                    out.values[slot] -= odd_poly_damping_derivative(d0, dpoly, qvel[d]);
                }
            }
        }
    }

    if !inputs.extra_dof_damping.is_empty() || !inputs.extra_dof_damping_poly.is_empty() {
        for (d, &v) in qvel.iter().enumerate() {
            if let Some(flags) = inputs.tree_awake
                && !flags[out.pattern.dof_tree[d]]
            {
                continue;
            }
            let d0 = if inputs.extra_dof_damping.is_empty() {
                0.0
            } else {
                inputs.extra_dof_damping[d]
            };
            let dp = if inputs.extra_dof_damping_poly.is_empty() {
                [0.0_f64; 2]
            } else {
                inputs.extra_dof_damping_poly[d]
            };
            if d0 != 0.0 || dp[0] != 0.0 || dp[1] != 0.0 {
                let slot = out.pattern.diag_pos[d];
                out.values[slot] -= odd_poly_damping_derivative(d0, dp, v);
            }
        }
    }

    // 3. Passive sparse damping rows (tendons, fluid couplings): qDeriv += Jᵀ (∂f/∂v) J.
    add_jtbj_sparse(
        inputs.passive_rows,
        "smooth_vel.passive_rows",
        inputs.tree_awake,
        out,
    )?;

    // 4. Optional analytical RNEA bias velocity derivative: qDeriv -= ∂qfrc_bias / ∂qvel.
    if inputs.include_bias {
        accumulate_rne_vel_from_com(model, qvel, inputs.tree_awake, -1.0, com_ws, ws, out)?;
    }

    Ok(())
}

/// Assemble exact analytical sparse `qDeriv` (MuJoCo `mjd_smooth_vel`) into `out`,
/// running `com_pos_into` and `com_vel_into` first whenever `inputs.include_bias` is `true`.
/// Zero warm heap allocations.
///
/// # Errors
/// Propagates kinematics, validation, pattern, or workspace mismatch errors.
pub fn smooth_vel_jacobian_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &SmoothVelInputs<'_>,
    com_ws: &mut ComFrameWorkspace,
    ws: &mut SmoothVelWorkspace,
    out: &mut SparseVelocityJacobian,
) -> Result<(), DerivativeError> {
    check_len_finite("smooth_vel.qpos", qpos, model.qpos_count())?;
    if inputs.include_bias {
        com_pos_into(model, inputs.base, qpos, com_ws)?;
        com_vel_into(model, inputs.base, qvel, com_ws)?;
    }
    smooth_vel_jacobian_from_com_into(model, qvel, inputs, com_ws, ws, out)
}

/// Convenience allocating wrapper for [`smooth_vel_jacobian_into`] that automatically
/// compiles a [`VelocityJacobianPattern`] covering the tree plus all supplied
/// `passive_rows` and `actuator_rows`.
///
/// # Errors
/// Propagates validation, pattern, or kinematics errors.
pub fn smooth_vel_jacobian(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    inputs: &SmoothVelInputs<'_>,
) -> Result<SparseVelocityJacobian, DerivativeError> {
    let mut extras: Vec<&[usize]> =
        Vec::with_capacity(inputs.passive_rows.len() + inputs.actuator_rows.len());
    for row in inputs.passive_rows {
        extras.push(row.dof_indices);
    }
    for row in inputs.actuator_rows {
        extras.push(row.dof_indices);
    }
    let pattern = VelocityJacobianPattern::from_model_with_couplings(model, &extras)?;
    let mut com_ws = ComFrameWorkspace::new(model);
    let mut ws = SmoothVelWorkspace::new(&pattern);
    let mut out = SparseVelocityJacobian::new(&pattern);
    smooth_vel_jacobian_into(model, qpos, qvel, inputs, &mut com_ws, &mut ws, &mut out)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Manifold & boundary-clamped finite-difference helpers (engine_derivative_fd.c)
// ---------------------------------------------------------------------------

/// Return `true` when both `x1` and `x2` lie inside the closed interval `[range[0], range[1]]`
/// (MuJoCo `inRange`, `engine_derivative_fd.c:120-123`).
#[inline]
#[must_use]
pub fn in_range(x1: f64, x2: f64, range: [f64; 2]) -> bool {
    x1 >= range[0] && x1 <= range[1] && x2 >= range[0] && x2 <= range[1]
}

fn scale_mat3(m: Mat3, s: f64) -> Mat3 {
    Mat3 {
        m: [
            m.m[0] * s,
            m.m[1] * s,
            m.m[2] * s,
            m.m[3] * s,
            m.m[4] * s,
            m.m[5] * s,
            m.m[6] * s,
            m.m[7] * s,
            m.m[8] * s,
        ],
    }
}

/// Result of [`d_sub_quat`]: relative rotation vector `diff = log(qb⁻¹ · qa)` and its
/// exact `3 × 3` body-tangent Jacobians `(∂diff/∂qa, ∂diff/∂qb)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubQuatDerivatives {
    /// Canonical relative rotation tangent `diff = log(qb⁻¹ · qa)` (`||diff|| <= π`) [rad].
    pub diff: Vec3,
    /// `3 × 3` Jacobian `∂diff / ∂qa = J_r⁻¹(diff)` for right perturbation `qa · exp(δa)`.
    pub d_qa: Mat3,
    /// `3 × 3` Jacobian `∂diff / ∂qb = -J_l⁻¹(diff)` for right perturbation `qb · exp(δb)`.
    pub d_qb: Mat3,
}

/// Analytical Lie-group derivatives of quaternion subtraction `diff = log(qb⁻¹ · qa)`
/// matching MuJoCo `mjd_subQuat` (`engine_derivative.c:21-98`).
///
/// Both inputs are validated as finite unit quaternions and canonicalized on the
/// double cover (`w >= 0`), so `diff`, `d_qa`, and `d_qb` are invariant under
/// antipodal flips `qa -> -qa` or `qb -> -qb` and nonsingular across `||diff|| <= π`.
///
/// # Errors
/// Refuses non-finite or zero-norm quaternions.
pub fn d_sub_quat(qa: Quat, qb: Quat) -> Result<SubQuatDerivatives, DerivativeError> {
    let ra = So3::try_from_quat(qa).map_err(ArticulatedError::from)?;
    let rb = So3::try_from_quat(qb).map_err(ArticulatedError::from)?;
    let rel = rb.inverse().compose(ra).map_err(ArticulatedError::from)?;
    let diff_tangent = rel.log();
    let d_qa = so3_right_jacobian_inverse(diff_tangent).map_err(ArticulatedError::from)?;
    let d_qb_pos = so3_left_jacobian_inverse(diff_tangent).map_err(ArticulatedError::from)?;
    Ok(SubQuatDerivatives {
        diff: diff_tangent.angular,
        d_qa,
        d_qb: scale_mat3(d_qb_pos, -1.0),
    })
}

/// Result of [`d_quat_integrate`]: exact body-tangent Jacobians of
/// `q_next = q · exp(scale · vel)` measured in `q_next`'s body frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuatIntegrateDerivatives {
    /// `3 × 3` Jacobian `∂q_next / ∂q = R(scale · vel)ᵀ = exp(-scale · vel)`
    /// for right perturbation `q · exp(δq)`.
    pub d_quat: Mat3,
    /// `3 × 3` Jacobian `∂q_next / ∂vel = scale · J_r(scale · vel)`.
    pub d_vel: Mat3,
    /// `3 × 1` Jacobian `∂q_next / ∂scale = vel` (exact 1-parameter subgroup identity).
    pub d_scale: Vec3,
}

/// Analytical Lie-group derivatives of quaternion integration
/// `q_next = q · exp(scale · vel)` matching MuJoCo `mjd_quatIntegrate`
/// (`engine_derivative.c:102-151`).
///
/// Derivatives are expressed in `q_next`'s right body-tangent frame:
/// `log(q_next⁻¹ · q_next') ≈ d_quat · δq + d_vel · δvel + d_scale · δscale`.
///
/// # Errors
/// Refuses non-finite `vel`, non-finite `scale`, or non-finite `scale · vel`.
pub fn d_quat_integrate(
    vel: Vec3,
    scale: f64,
) -> Result<QuatIntegrateDerivatives, DerivativeError> {
    if !scale.is_finite() {
        return Err(DerivativeError::InvalidParameter {
            field: "d_quat_integrate.scale",
            value: scale,
        });
    }
    if !(vel.x.is_finite() && vel.y.is_finite() && vel.z.is_finite()) {
        return Err(DerivativeError::InvalidParameter {
            field: "d_quat_integrate.vel",
            value: f64::NAN,
        });
    }
    let phi = vel.scale(scale);
    if !(phi.x.is_finite() && phi.y.is_finite() && phi.z.is_finite()) {
        return Err(DerivativeError::InvalidParameter {
            field: "d_quat_integrate.scale_vel",
            value: f64::INFINITY,
        });
    }
    let neg_phi = So3Tangent::new(phi.scale(-1.0));
    let d_quat = So3::exp(neg_phi)
        .map_err(ArticulatedError::from)?
        .matrix();
    let jr = so3_right_jacobian(So3Tangent::new(phi)).map_err(ArticulatedError::from)?;
    Ok(QuatIntegrateDerivatives {
        d_quat,
        d_vel: scale_mat3(jr, scale),
        d_scale: vel,
    })
}

/// Finite-difference two packed dynamic states `s1, s2 = [qpos(nq), qvel(nv), act(na)]`
/// into tangent coordinates `out_ds = [dq(nv), dv(nv), da(na)] = (s2 ⊖ s1) / h`
/// (MuJoCo `stateDiff`, `engine_derivative_fd.c:69-78`).
///
/// Uses [`differentiate_pos_into`] when `nq != nv` (`Ball` / `Free` unit quaternions).
///
/// # Errors
/// Refuses non-finite or zero `h`, mismatched slice lengths, or non-unit quaternions.
pub fn state_diff_into(
    model: &ArticulatedModel,
    s1: &[f64],
    s2: &[f64],
    h: f64,
    na: usize,
    out_ds: &mut [f64],
) -> Result<(), DerivativeError> {
    if !h.is_finite() || h == 0.0 {
        return Err(DerivativeError::InvalidParameter {
            field: "state_diff.h",
            value: h,
        });
    }
    let nq = model.qpos_count();
    let nv = model.dof_count();
    let ns = nq + nv + na;
    let ndx = 2 * nv + na;
    check_len("state_diff.s1", s1.len(), ns)?;
    check_len("state_diff.s2", s2.len(), ns)?;
    check_len("state_diff.out_ds", out_ds.len(), ndx)?;

    let inv_h = 1.0 / h;
    if nq == nv {
        for i in 0..ns {
            out_ds[i] = (s2[i] - s1[i]) * inv_h;
        }
    } else {
        differentiate_pos_into(model, &s1[..nq], &s2[..nq], h, &mut out_ds[..nv])?;
        for i in 0..(nv + na) {
            out_ds[nv + i] = (s2[nq + i] - s1[nq + i]) * inv_h;
        }
    }
    Ok(())
}

/// Forward, backward, centered, or zero finite difference for Euclidean vectors
/// (e.g. `sensordata`; MuJoCo `clampedDiff`, `engine_derivative_fd.c:82-97`).
///
/// # Errors
/// Refuses non-finite or non-positive `h` or mismatched slice lengths.
pub fn clamped_diff_into(
    x: &[f64],
    x_plus: Option<&[f64]>,
    x_minus: Option<&[f64]>,
    h: f64,
    out_dx: &mut [f64],
) -> Result<(), DerivativeError> {
    if !h.is_finite() || h <= 0.0 {
        return Err(DerivativeError::InvalidParameter {
            field: "clamped_diff.h",
            value: h,
        });
    }
    let n = x.len();
    check_len("clamped_diff.out_dx", out_dx.len(), n)?;
    match (x_plus, x_minus) {
        (Some(xp), None) => {
            check_len("clamped_diff.x_plus", xp.len(), n)?;
            let inv_h = 1.0 / h;
            for i in 0..n {
                out_dx[i] = (xp[i] - x[i]) * inv_h;
            }
        }
        (None, Some(xm)) => {
            check_len("clamped_diff.x_minus", xm.len(), n)?;
            let inv_h = 1.0 / h;
            for i in 0..n {
                out_dx[i] = (x[i] - xm[i]) * inv_h;
            }
        }
        (Some(xp), Some(xm)) => {
            check_len("clamped_diff.x_plus", xp.len(), n)?;
            check_len("clamped_diff.x_minus", xm.len(), n)?;
            let inv_2h = 0.5 / h;
            for i in 0..n {
                out_dx[i] = (xp[i] - xm[i]) * inv_2h;
            }
        }
        (None, None) => {
            out_dx.fill(0.0);
        }
    }
    Ok(())
}

/// Forward, backward, centered, or zero Lie-manifold finite difference for packed
/// dynamic states `[qpos(nq), qvel(nv), act(na)]`
/// (MuJoCo `clampedStateDiff`, `engine_derivative_fd.c:101-116`).
///
/// # Errors
/// Refuses non-finite or non-positive `h`, mismatched lengths, or non-unit quaternions.
pub fn clamped_state_diff_into(
    model: &ArticulatedModel,
    s: &[f64],
    s_plus: Option<&[f64]>,
    s_minus: Option<&[f64]>,
    h: f64,
    na: usize,
    out_ds: &mut [f64],
) -> Result<(), DerivativeError> {
    if !h.is_finite() || h <= 0.0 {
        return Err(DerivativeError::InvalidParameter {
            field: "clamped_state_diff.h",
            value: h,
        });
    }
    match (s_plus, s_minus) {
        (Some(sp), None) => state_diff_into(model, s, sp, h, na, out_ds),
        (None, Some(sm)) => state_diff_into(model, sm, s, h, na, out_ds),
        (Some(sp), Some(sm)) => state_diff_into(model, sm, sp, 2.0 * h, na, out_ds),
        (None, None) => {
            let ndx = 2 * model.dof_count() + na;
            check_len("clamped_state_diff.out_ds", out_ds.len(), ndx)?;
            out_ds.fill(0.0);
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// 3-stage `step_skip` & canonical `StateMask::INTEGRATION` state container
// ---------------------------------------------------------------------------

/// Pipeline stages skipped by [`step_skip`] (MuJoCo `mjtStage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepStage {
    /// Execute full `Position -> Velocity -> Actuation/Constraint -> Integrate`.
    None,
    /// Reuse position-stage kinematics, `M`, `qLD`, Delassus `A`, contacts, `efc_J`,
    /// `refsafe`, passive springs, gravity compensation, transmission lengths/Jacobians,
    /// and `Pos`-stage sensors. Used for `qvel` FD perturbation columns.
    Position,
    /// Additionally reuse `cvel`, `cdof_dot`, body twists, Coriolis bias `qfrc_bias`,
    /// passive forces, `efm_c`, constraint `aref`, standalone 6×6 gyro `Mhat` LU,
    /// transmission velocities, and `Vel`-stage sensors. Used for `ctrl` and `act` FD columns.
    Velocity,
}

/// Complete mutable 15-bit `StateMask` integration state for [`step_skip`] and
/// [`transition_fd`], supporting arbitrary multi-DoF (`Ball` / `Free`, `nq >= nv`)
/// articulated models and bit-exact [`StateMask::INTEGRATION`] save/restore.
#[derive(Clone, Debug, PartialEq)]
pub struct StepSkipState {
    layout: StateLayout,
    /// Bit 0 (`TIME`): simulation clock [s].
    pub time: f64,
    /// Bit 1 (`QPOS`): generalized positions (`nq = model.qpos_count()`).
    pub qpos: Vec<f64>,
    /// Bit 2 (`QVEL`): generalized velocities (`nv = model.dof_count()`).
    pub qvel: Vec<f64>,
    /// Bit 3 (`ACT`): actuator activations (`na`).
    pub act: Vec<f64>,
    /// Bit 4 (`HISTORY`): delayed control/sensor history scalars (`nhistory`).
    pub history: Vec<f64>,
    /// Bit 5 (`WARMSTART`): solver acceleration warmstart (`nv`).
    pub qacc_warmstart: Vec<f64>,
    /// Bit 6 (`CTRL`): actuator controls (`nu`).
    pub ctrl: Vec<f64>,
    /// Bit 7 (`QFRC_APPLIED`): applied generalized forces (`nv`).
    pub qfrc_applied: Vec<f64>,
    /// Bit 8 (`XFRC_APPLIED`): applied per-link body wrenches (`6 * nbody`, `[tx, ty, tz, fx, fy, fz]`).
    pub xfrc_applied: Vec<f64>,
    /// Bit 9 (`EQ_ACTIVE`): equality constraint enable flags (`neq`).
    pub eq_active: Vec<bool>,
    /// Bit 10 (`MOCAP_POS`): mocap body world positions (`3 * nmocap`).
    pub mocap_pos: Vec<f64>,
    /// Bit 11 (`MOCAP_QUAT`): mocap body unit quaternions (`4 * nmocap`, `[w, x, y, z]`).
    pub mocap_quat: Vec<f64>,
    /// Bit 12 (`USERDATA`): auxiliary user state (`nuserdata`).
    pub userdata: Vec<f64>,
    /// Bit 13 (`PLASTIC`): internal plastic / hysteretic state (`nplastic`).
    pub plastic: Vec<f64>,
    /// Bit 14 (`SLEEP`): per-tree sleep state words (`nsleep`).
    pub sleep: Vec<f64>,
}

impl StepSkipState {
    /// Allocate a neutral state for `model` with `nu` controls and `na` activations.
    ///
    /// Initializes `qpos` to [`ArticulatedModel::neutral_qpos`] (unit quaternions
    /// `[1, 0, 0, 0]` on every `Ball` and `Free` joint).
    #[must_use]
    pub fn new(model: &ArticulatedModel, nu: usize, na: usize) -> Self {
        let layout = StateLayout {
            nq: model.qpos_count(),
            nv: model.dof_count(),
            na,
            nhistory: 0,
            nu,
            nbody: model.link_count(),
            neq: 0,
            nmocap: 0,
            nuserdata: 0,
            nplastic: 0,
            nsleep: model.tree_count(),
        };
        Self::allocate(model, layout)
    }

    /// Allocate a neutral state using an explicit [`StateLayout`].
    ///
    /// # Errors
    /// Refuses layouts whose `nq`, `nv`, or `nbody` do not match `model`, or on size overflow.
    pub fn from_layout(
        model: &ArticulatedModel,
        layout: StateLayout,
    ) -> Result<Self, DerivativeError> {
        if layout.nq != model.qpos_count()
            || layout.nv != model.dof_count()
            || layout.nbody != model.link_count()
        {
            return Err(DerivativeError::StateMask(StateMaskError::LayoutMismatch));
        }
        let _ = layout.checked_state_size(StateMask::INTEGRATION)?;
        Ok(Self::allocate(model, layout))
    }

    fn allocate(model: &ArticulatedModel, layout: StateLayout) -> Self {
        let mut mocap_quat = vec![0.0_f64; 4 * layout.nmocap];
        for slot in mocap_quat.chunks_exact_mut(4) {
            slot[0] = 1.0;
        }
        Self {
            layout,
            time: 0.0,
            qpos: model.neutral_qpos(),
            qvel: vec![0.0_f64; layout.nv],
            act: vec![0.0_f64; layout.na],
            history: vec![0.0_f64; layout.nhistory],
            qacc_warmstart: vec![0.0_f64; layout.nv],
            ctrl: vec![0.0_f64; layout.nu],
            qfrc_applied: vec![0.0_f64; layout.nv],
            xfrc_applied: vec![0.0_f64; 6 * layout.nbody],
            eq_active: vec![false; layout.neq],
            mocap_pos: vec![0.0_f64; 3 * layout.nmocap],
            mocap_quat,
            userdata: vec![0.0_f64; layout.nuserdata],
            plastic: vec![0.0_f64; layout.nplastic],
            sleep: vec![0.0_f64; layout.nsleep],
        }
    }

    /// Construct from a prescribed-base [`ArticulatedData`] via exact
    /// [`StateMask::INTEGRATION`] round-trip (valid whenever `data.qpos.len() == model.qpos_count()`).
    ///
    /// # Errors
    /// Refuses free-floating wrappers or layouts whose `nq`/`nv` differ from `model`.
    pub fn from_articulated_data(data: &ArticulatedData) -> Result<Self, DerivativeError> {
        if data.is_free_floating() {
            return Err(DerivativeError::StateMask(StateMaskError::LayoutMismatch));
        }
        let mut state = Self::from_layout(data.model(), *data.layout())?;
        let packed = data.get_state_vec(StateMask::INTEGRATION);
        state.set_state(StateMask::INTEGRATION, &packed)?;
        Ok(state)
    }

    /// Write this state back into an [`ArticulatedData`] using exact [`StateMask::INTEGRATION`].
    ///
    /// # Errors
    /// Refuses layout mismatches.
    pub fn sync_to_articulated_data(
        &self,
        data: &mut ArticulatedData,
    ) -> Result<(), DerivativeError> {
        if *data.layout() != self.layout {
            return Err(DerivativeError::StateMask(StateMaskError::LayoutMismatch));
        }
        let mut packed = vec![0.0_f64; self.state_size(StateMask::INTEGRATION)];
        let _ = self.get_state(StateMask::INTEGRATION, &mut packed)?;
        data.set_state(StateMask::INTEGRATION, &packed)?;
        Ok(())
    }

    /// Canonical [`StateLayout`] of this state container.
    #[must_use]
    pub const fn layout(&self) -> &StateLayout {
        &self.layout
    }

    /// Number of `f64` words required to pack `mask`.
    #[must_use]
    pub const fn state_size(&self, mask: StateMask) -> usize {
        self.layout.state_size(mask)
    }

    /// Pack segments selected by `mask` into `out` in canonical ascending bit order (`0..15`),
    /// without heap allocation.
    ///
    /// # Errors
    /// Propagates [`StateMaskError`] on buffer-length or overflow errors.
    #[allow(clippy::too_many_lines)]
    pub fn get_state(&self, mask: StateMask, out: &mut [f64]) -> Result<usize, StateMaskError> {
        let expected = self.layout.checked_state_size(mask)?;
        if out.len() != expected {
            return Err(StateMaskError::BufferLength {
                expected,
                actual: out.len(),
            });
        }
        let mut off = 0usize;
        for bit in mask.iter_single_bits() {
            match bit {
                StateMask::TIME => {
                    out[off] = self.time;
                    off += 1;
                }
                StateMask::QPOS => {
                    let n = self.qpos.len();
                    out[off..off + n].copy_from_slice(&self.qpos);
                    off += n;
                }
                StateMask::QVEL => {
                    let n = self.qvel.len();
                    out[off..off + n].copy_from_slice(&self.qvel);
                    off += n;
                }
                StateMask::ACT => {
                    let n = self.act.len();
                    out[off..off + n].copy_from_slice(&self.act);
                    off += n;
                }
                StateMask::HISTORY => {
                    let n = self.history.len();
                    out[off..off + n].copy_from_slice(&self.history);
                    off += n;
                }
                StateMask::WARMSTART => {
                    let n = self.qacc_warmstart.len();
                    out[off..off + n].copy_from_slice(&self.qacc_warmstart);
                    off += n;
                }
                StateMask::CTRL => {
                    let n = self.ctrl.len();
                    out[off..off + n].copy_from_slice(&self.ctrl);
                    off += n;
                }
                StateMask::QFRC_APPLIED => {
                    let n = self.qfrc_applied.len();
                    out[off..off + n].copy_from_slice(&self.qfrc_applied);
                    off += n;
                }
                StateMask::XFRC_APPLIED => {
                    let n = self.xfrc_applied.len();
                    out[off..off + n].copy_from_slice(&self.xfrc_applied);
                    off += n;
                }
                StateMask::EQ_ACTIVE => {
                    for &active in &self.eq_active {
                        out[off] = if active { 1.0 } else { 0.0 };
                        off += 1;
                    }
                }
                StateMask::MOCAP_POS => {
                    let n = self.mocap_pos.len();
                    out[off..off + n].copy_from_slice(&self.mocap_pos);
                    off += n;
                }
                StateMask::MOCAP_QUAT => {
                    let n = self.mocap_quat.len();
                    out[off..off + n].copy_from_slice(&self.mocap_quat);
                    off += n;
                }
                StateMask::USERDATA => {
                    let n = self.userdata.len();
                    out[off..off + n].copy_from_slice(&self.userdata);
                    off += n;
                }
                StateMask::PLASTIC => {
                    let n = self.plastic.len();
                    out[off..off + n].copy_from_slice(&self.plastic);
                    off += n;
                }
                StateMask::SLEEP => {
                    let n = self.sleep.len();
                    out[off..off + n].copy_from_slice(&self.sleep);
                    off += n;
                }
                _ => return Err(StateMaskError::InvalidMask { bits: bit.bits() }),
            }
        }
        debug_assert_eq!(off, expected);
        Ok(off)
    }

    /// Atomically unpack segments selected by `mask` from `src` in canonical ascending
    /// bit order (`0..15`), without heap allocation.
    ///
    /// # Errors
    /// Propagates [`StateMaskError`] on length mismatch or `NaN` in `EQ_ACTIVE`.
    #[allow(clippy::too_many_lines)]
    pub fn set_state(&mut self, mask: StateMask, src: &[f64]) -> Result<(), StateMaskError> {
        let expected = self.layout.checked_state_size(mask)?;
        if src.len() != expected {
            return Err(StateMaskError::BufferLength {
                expected,
                actual: src.len(),
            });
        }
        if mask.contains(StateMask::EQ_ACTIVE) {
            let mut scan = 0usize;
            for bit in mask.iter_single_bits() {
                let len = self
                    .layout
                    .elem_size(bit)
                    .ok_or(StateMaskError::SizeOverflow)?;
                if bit == StateMask::EQ_ACTIVE {
                    for (idx, &word) in src[scan..scan + len].iter().enumerate() {
                        if word.is_nan() {
                            return Err(StateMaskError::NonFiniteFlag { index: idx });
                        }
                    }
                    break;
                }
                scan += len;
            }
        }
        let mut off = 0usize;
        for bit in mask.iter_single_bits() {
            match bit {
                StateMask::TIME => {
                    self.time = src[off];
                    off += 1;
                }
                StateMask::QPOS => {
                    let n = self.qpos.len();
                    self.qpos.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::QVEL => {
                    let n = self.qvel.len();
                    self.qvel.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::ACT => {
                    let n = self.act.len();
                    self.act.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::HISTORY => {
                    let n = self.history.len();
                    self.history.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::WARMSTART => {
                    let n = self.qacc_warmstart.len();
                    self.qacc_warmstart.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::CTRL => {
                    let n = self.ctrl.len();
                    self.ctrl.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::QFRC_APPLIED => {
                    let n = self.qfrc_applied.len();
                    self.qfrc_applied.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::XFRC_APPLIED => {
                    let n = self.xfrc_applied.len();
                    self.xfrc_applied.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::EQ_ACTIVE => {
                    for slot in &mut self.eq_active {
                        *slot = src[off] != 0.0;
                        off += 1;
                    }
                }
                StateMask::MOCAP_POS => {
                    let n = self.mocap_pos.len();
                    self.mocap_pos.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::MOCAP_QUAT => {
                    let n = self.mocap_quat.len();
                    self.mocap_quat.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::USERDATA => {
                    let n = self.userdata.len();
                    self.userdata.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::PLASTIC => {
                    let n = self.plastic.len();
                    self.plastic.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                StateMask::SLEEP => {
                    let n = self.sleep.len();
                    self.sleep.copy_from_slice(&src[off..off + n]);
                    off += n;
                }
                _ => return Err(StateMaskError::InvalidMask { bits: bit.bits() }),
            }
        }
        debug_assert_eq!(off, expected);
        Ok(())
    }

    /// Compare exact IEEE-754 bit patterns of every segment selected by `mask`.
    #[must_use]
    pub fn state_bits_eq(&self, other: &Self, mask: StateMask) -> bool {
        if self.layout != other.layout {
            return false;
        }
        let f64_eq = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        for bit in mask.iter_single_bits() {
            let eq = match bit {
                StateMask::TIME => self.time.to_bits() == other.time.to_bits(),
                StateMask::QPOS => f64_eq(&self.qpos, &other.qpos),
                StateMask::QVEL => f64_eq(&self.qvel, &other.qvel),
                StateMask::ACT => f64_eq(&self.act, &other.act),
                StateMask::HISTORY => f64_eq(&self.history, &other.history),
                StateMask::WARMSTART => f64_eq(&self.qacc_warmstart, &other.qacc_warmstart),
                StateMask::CTRL => f64_eq(&self.ctrl, &other.ctrl),
                StateMask::QFRC_APPLIED => f64_eq(&self.qfrc_applied, &other.qfrc_applied),
                StateMask::XFRC_APPLIED => f64_eq(&self.xfrc_applied, &other.xfrc_applied),
                StateMask::EQ_ACTIVE => self.eq_active == other.eq_active,
                StateMask::MOCAP_POS => f64_eq(&self.mocap_pos, &other.mocap_pos),
                StateMask::MOCAP_QUAT => f64_eq(&self.mocap_quat, &other.mocap_quat),
                StateMask::USERDATA => f64_eq(&self.userdata, &other.userdata),
                StateMask::PLASTIC => f64_eq(&self.plastic, &other.plastic),
                StateMask::SLEEP => f64_eq(&self.sleep, &other.sleep),
                _ => false,
            };
            if !eq {
                return false;
            }
        }
        true
    }

    fn validate_internal_lengths(&self, model: &ArticulatedModel) -> Result<(), DerivativeError> {
        check_len("state.qpos", self.qpos.len(), model.qpos_count())?;
        check_len("state.qvel", self.qvel.len(), model.dof_count())?;
        check_len("state.act", self.act.len(), self.layout.na)?;
        check_len("state.history", self.history.len(), self.layout.nhistory)?;
        check_len(
            "state.qacc_warmstart",
            self.qacc_warmstart.len(),
            model.dof_count(),
        )?;
        check_len("state.ctrl", self.ctrl.len(), self.layout.nu)?;
        check_len(
            "state.qfrc_applied",
            self.qfrc_applied.len(),
            model.dof_count(),
        )?;
        check_len(
            "state.xfrc_applied",
            self.xfrc_applied.len(),
            6 * model.link_count(),
        )?;
        check_len("state.eq_active", self.eq_active.len(), self.layout.neq)?;
        check_len(
            "state.mocap_pos",
            self.mocap_pos.len(),
            3 * self.layout.nmocap,
        )?;
        check_len(
            "state.mocap_quat",
            self.mocap_quat.len(),
            4 * self.layout.nmocap,
        )?;
        check_len("state.userdata", self.userdata.len(), self.layout.nuserdata)?;
        check_len("state.plastic", self.plastic.len(), self.layout.nplastic)?;
        check_len("state.sleep", self.sleep.len(), self.layout.nsleep)?;
        Ok(())
    }

    fn pack_dynamic(&self, out: &mut [f64]) {
        let nq = self.qpos.len();
        let nv = self.qvel.len();
        let na = self.act.len();
        out[..nq].copy_from_slice(&self.qpos);
        out[nq..nq + nv].copy_from_slice(&self.qvel);
        out[nq + nv..nq + nv + na].copy_from_slice(&self.act);
    }
}

/// Threshold switching `FilterExact` between `-expm1(-r)` and `1 - exp(-r)`
/// (`0.5 * ln(2)` avoids cancellation for small `h / tau` and overflow for large `h / tau`).
const EXACT_FILTER_SPLIT: f64 = 0.5 * core::f64::consts::LN_2;

/// Activation dynamics integration law for [`StepActuator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepActuatorDyn {
    /// Forward-Euler first-order filter when `act_tau_s > 0`
    /// (`act_next = act + (h / act_tau_s) * (u - act)`), or pure integrator
    /// (`act_next = act + h * u`) when `act_tau_s == 0`.
    #[default]
    EulerOrFilter,
    /// Unconditionally stable exact exponential filter matching MuJoCo `mjDYN_FILTEREXACT`:
    /// `act_next = act + (1 - exp(-h / act_tau_s)) * (u - act)` (requires `act_tau_s > 0`).
    FilterExact,
}

/// Scalar actuator descriptor for [`step_skip`] and [`transition_fd`].
#[derive(Clone, Debug, PartialEq)]
pub struct StepActuator {
    /// Optional scalar [`Transmission`] (`out_dim() == 1`) re-evaluated at [`StepStage::None`]
    /// and cached across `Position`/`Velocity` skips. When `None`, uses static `dof_indices`
    /// and `jacobian` with Lie tangent displacement from neutral configuration.
    pub transmission: Option<Transmission>,
    /// Static generalized-velocity DoF indices (`0..nv`) when `transmission` is `None`.
    pub dof_indices: Vec<usize>,
    /// Static Jacobian weights aligned with `dof_indices`.
    pub jacobian: Vec<f64>,
    /// Index into `state.ctrl` (`0..nu`).
    pub ctrl_index: usize,
    /// Optional index into `state.act` (`0..na`).
    pub act_index: Option<usize>,
    /// First-order filter time constant `τ > 0` [s], or `0.0` for pure Euler integration
    /// under [`StepActuatorDyn::EulerOrFilter`]. Must be `> 0` under [`StepActuatorDyn::FilterExact`].
    pub act_tau_s: f64,
    /// Activation dynamics integration law (`EulerOrFilter` default, or `FilterExact`).
    pub act_dyn: StepActuatorDyn,
    /// When `true` and `act_index.is_some()`, feed `act_next` into the force law (`mjACT_EARLY`).
    pub act_early: bool,
    /// Affine gain parameters `[g0, g_len, g_vel]`: `gain = g0 + g_len * len + g_vel * vel`.
    pub gain_prm: [f64; 3],
    /// Affine bias parameters `[b0, b_len, b_vel]`: `bias = b0 + b_len * len + b_vel * vel`.
    pub bias_prm: [f64; 3],
    /// Optional control clamping range `[ctrl_min, ctrl_max]`.
    pub ctrl_range: Option<[f64; 2]>,
    /// Optional activation clamping range `[act_min, act_max]`.
    pub act_range: Option<[f64; 2]>,
    /// Optional output force clamping range `[force_min, force_max]`.
    pub force_range: Option<[f64; 2]>,
    /// Optional implicit position stiffness gain `kp` folded into `Mtilde` (`DiscreteMetric`).
    pub implicit_kp: f64,
    /// Optional implicit velocity damping gain `kd` folded into `Mtilde` (`ImplicitFast`/`DiscreteMetric`).
    pub implicit_kd: f64,
}

impl StepActuator {
    /// Direct torque/force motor on velocity coordinate `dof`: `τ = gear * clamp(u, ctrl_range)`.
    #[must_use]
    pub fn joint_motor(
        dof: usize,
        gear: f64,
        ctrl_index: usize,
        ctrl_range: Option<[f64; 2]>,
    ) -> Self {
        Self {
            transmission: None,
            dof_indices: vec![dof],
            jacobian: vec![gear],
            ctrl_index,
            act_index: None,
            act_tau_s: 0.0,
            act_dyn: StepActuatorDyn::EulerOrFilter,
            act_early: false,
            gain_prm: [1.0_f64, 0.0_f64, 0.0_f64],
            bias_prm: [0.0_f64, 0.0_f64, 0.0_f64],
            ctrl_range,
            act_range: None,
            force_range: None,
            implicit_kp: 0.0,
            implicit_kd: 0.0,
        }
    }

    /// Linear PD position servo on velocity coordinate `dof`:
    /// `f = kp * (clamp(u, ctrl_range) - len) - kv * vel` with matching implicit metric gains.
    #[must_use]
    pub fn position_servo(
        dof: usize,
        gear: f64,
        ctrl_index: usize,
        kp: f64,
        kv: f64,
        ctrl_range: Option<[f64; 2]>,
    ) -> Self {
        Self {
            transmission: None,
            dof_indices: vec![dof],
            jacobian: vec![gear],
            ctrl_index,
            act_index: None,
            act_tau_s: 0.0,
            act_dyn: StepActuatorDyn::EulerOrFilter,
            act_early: false,
            gain_prm: [kp, 0.0_f64, 0.0_f64],
            bias_prm: [0.0_f64, -kp, -kv],
            ctrl_range,
            act_range: None,
            force_range: None,
            implicit_kp: kp.max(0.0),
            implicit_kd: kv.max(0.0),
        }
    }

    /// First-order filtered PD position servo (`act_dot = (u - act) / act_tau_s`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn filtered_servo(
        dof: usize,
        gear: f64,
        ctrl_index: usize,
        act_index: usize,
        act_tau_s: f64,
        kp: f64,
        kv: f64,
        ctrl_range: Option<[f64; 2]>,
        act_range: Option<[f64; 2]>,
    ) -> Self {
        Self {
            transmission: None,
            dof_indices: vec![dof],
            jacobian: vec![gear],
            ctrl_index,
            act_index: Some(act_index),
            act_tau_s,
            act_dyn: StepActuatorDyn::EulerOrFilter,
            act_early: false,
            gain_prm: [kp, 0.0_f64, 0.0_f64],
            bias_prm: [0.0_f64, -kp, -kv],
            ctrl_range,
            act_range,
            force_range: None,
            implicit_kp: kp.max(0.0),
            implicit_kd: kv.max(0.0),
        }
    }

    /// Exact exponential first-order filtered PD position servo (`mjDYN_FILTEREXACT`):
    /// `act_next = act + (1 - exp(-dt / act_tau_s)) * (u - act)`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn exact_filtered_servo(
        dof: usize,
        gear: f64,
        ctrl_index: usize,
        act_index: usize,
        act_tau_s: f64,
        kp: f64,
        kv: f64,
        ctrl_range: Option<[f64; 2]>,
        act_range: Option<[f64; 2]>,
    ) -> Self {
        let mut s = Self::filtered_servo(
            dof, gear, ctrl_index, act_index, act_tau_s, kp, kv, ctrl_range, act_range,
        );
        s.act_dyn = StepActuatorDyn::FilterExact;
        s
    }

    /// Construct a scalar actuator backed by an orthogonal [`Transmission`] (`out_dim() == 1`).
    #[must_use]
    pub fn from_transmission(
        transmission: Transmission,
        ctrl_index: usize,
        gain_prm: [f64; 3],
        bias_prm: [f64; 3],
    ) -> Self {
        Self {
            transmission: Some(transmission),
            dof_indices: Vec::new(),
            jacobian: Vec::new(),
            ctrl_index,
            act_index: None,
            act_tau_s: 0.0,
            act_dyn: StepActuatorDyn::EulerOrFilter,
            act_early: false,
            gain_prm,
            bias_prm,
            ctrl_range: None,
            act_range: None,
            force_range: None,
            implicit_kp: 0.0,
            implicit_kd: 0.0,
        }
    }

    /// Analytical scalar velocity derivative `∂f / ∂vel` for this affine actuator law.
    #[must_use]
    pub fn vel_deriv(&self, input: f64, force_saturated: bool) -> f64 {
        if force_saturated {
            0.0
        } else {
            self.bias_prm[2] + self.gain_prm[2] * input
        }
    }
}

/// Analytical unilateral point-on-plane compliant normal contact evaluated in
/// [`StepStage::None`] (gap, normal Jacobian `J_n`, `refsafe`) and reused across
/// [`StepStage::Position`] and [`StepStage::Velocity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPlaneConstraint {
    /// Stable identifier forwarded to [`SensorContact::contact_id`].
    pub contact_id: u64,
    /// Link index carrying the contact point.
    pub link: usize,
    /// Contact point in `link` body coordinates [m].
    pub point_local: Vec3,
    /// Outward plane normal in world coordinates (pointing from plane into free space).
    pub normal_world: Vec3,
    /// Plane offset `d` such that signed gap is `dist = normal_hat · p_world - d` [m].
    pub plane_offset: f64,
    /// Activation margin (`dist < margin` engages the unilateral normal row) [m].
    pub margin: f64,
    /// Compliant normal stiffness `K_0 >= 0`.
    pub stiffness: f64,
    /// Compliant normal damping `B_0 >= 0`.
    pub damping: f64,
    /// Impedance `I ∈ (0, MAX_IMPEDANCE]`.
    pub impedance: f64,
    /// MuJoCo `solref[0]` time constant (`> 0` enables unilateral `refsafe` clamping).
    pub timeconst: f64,
    /// Base normal regularizer `R_0 > 0`.
    pub resistance: f64,
    /// Positive lower floor on effective resistance `R_eff`.
    pub min_resistance: f64,
}

/// Owned static bilateral or unilateral compliant constraint row whose Jacobian `J`
/// and `refsafe` scaling are cached in [`StepStage::None`].
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedConstraintRow {
    /// Generalized-velocity DoF indices (`0..nv`).
    pub dof_indices: Vec<usize>,
    /// Jacobian entries aligned with `dof_indices`.
    pub jacobian: Vec<f64>,
    /// Position/constant reference acceleration `aref_0`.
    pub base_reference_accel: f64,
    /// Velocity damping coefficient subtracted in `Velocity` stage (`aref = aref_0 - vel_damping_gain * (J · v)`).
    pub vel_damping_gain: f64,
    /// Base regularizer `R_0 > 0`.
    pub resistance: f64,
    /// Reference stiffness `K_0 >= 0` for `refsafe`.
    pub stiffness: f64,
    /// Reference damping `B_0 >= 0` for `refsafe`.
    pub damping: f64,
    /// Impedance `I ∈ (0, MAX_IMPEDANCE]`.
    pub impedance: f64,
    /// MuJoCo `solref[0]` time constant.
    pub timeconst: f64,
    /// Positive lower floor on `R_eff`.
    pub min_resistance: f64,
    /// `true` for unilateral contacts/limits; `false` for bilateral equalities.
    pub is_unilateral: bool,
    /// Lower dual force bound (`0.0` for unilateral normal, `-inf` for bilateral).
    pub force_lower: f64,
    /// Upper dual force bound (`+inf` for unilateral normal/bilateral).
    pub force_upper: f64,
}

/// Analytical unilateral frictional point-on-plane contact (`condim ∈ {1, 3, 4, 6}`,
/// elliptic or pyramidal cone, optional adhesion) evaluated in [`StepStage::None`] and
/// solved via `fs-contact::primal_proximal` inside [`step_skip`], [`transition_fd`],
/// and closed-form [`inverse_skip`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrictionalContactPlane {
    /// Stable identifier forwarded to [`SensorContact::contact_id`].
    pub contact_id: u64,
    /// Link index carrying the contact point.
    pub link: usize,
    /// Contact point in `link` body coordinates [m].
    pub point_local: Vec3,
    /// Outward plane normal in world coordinates (pointing from plane into free space).
    pub normal_world: Vec3,
    /// Plane offset `d` such that signed gap is `dist = normal_hat · p_world - d` [m].
    pub plane_offset: f64,
    /// Activation margin (`dist < margin` engages the contact) [m].
    pub margin: f64,
    /// Contact dimensionality (`Normal1`, `Slide3`, `Torsion4`, `Roll6`).
    pub dim: ContactDim,
    /// Cone encoding (`Elliptic` or `Pyramidal`).
    pub encoding: ConeEncoding,
    /// Friction 5-tuple `[slide1, slide2, torsion, roll1, roll2]`.
    pub friction: [f64; 5],
    /// Ratio of normal-to-tangential compliance (`impratio > 0`, MuJoCo default `1.0`).
    pub impratio: f64,
    /// Compliant normal stiffness `K_0 >= 0`.
    pub stiffness: f64,
    /// Compliant normal/tangential damping `B_0 >= 0`.
    pub damping: f64,
    /// Impedance `I ∈ (0, MAX_IMPEDANCE]`.
    pub impedance: f64,
    /// MuJoCo `solref[0]` time constant (`> 0` enables unilateral `refsafe` clamping).
    pub timeconst: f64,
    /// Base normal regularizer `R_0 > 0`.
    pub resistance: f64,
    /// Positive lower floor on effective resistance `R_eff`.
    pub min_resistance: f64,
    /// Nonnegative normal adhesion pull `[N]` (`0.0` for non-adhesive contact).
    pub adhesion: f64,
}

/// Return `true` iff the MuJoCo `Euler` implicit damping matrix `M + h diag(B(v))`
/// depends on `qvel` (MuJoCo `2c88b56` `eulerDampDependsOnVel`, `engine_step.c:212-236`).
///
/// When `false` (all joints have linear-only damping), [`step_skip`] under
/// [`ArticulatedIntegrator::ExplicitLieMidpoint`] reuses the `Position`-stage
/// `TreeSparseFactor` across every `StepStage::Position` velocity FD column (`skipfactor`),
/// eliminating redundant factorizations with `0`-ULP parity.
#[must_use]
pub fn euler_damp_depends_on_vel(model: &ArticulatedModel, _actuators: &[StepActuator]) -> bool {
    for link in model.links() {
        let dp = link.joint().dynamics().damping_poly();
        if dp[0] != 0.0 || dp[1] != 0.0 {
            return true;
        }
    }
    false
}

#[inline]
fn is_step_skip_integrator_supported(integrator: ArticulatedIntegrator) -> bool {
    matches!(
        integrator,
        ArticulatedIntegrator::DiscreteMetric
            | ArticulatedIntegrator::ImplicitFast
            | ArticulatedIntegrator::ExplicitLieMidpoint
            | ArticulatedIntegrator::ImplicitFull
    )
}

#[inline]
fn has_ctrl_dependent_act_vel_deriv(actuators: &[StepActuator]) -> bool {
    actuators
        .iter()
        .any(|a| a.gain_prm[2] != 0.0 || a.force_range.is_some())
}

/// Optional robotics sensor suite evaluated incrementally across `Pos`, `Vel`, and `Acc` stages.
#[derive(Clone, Copy, Debug)]
pub struct StepSensorSuite<'a> {
    /// Static sites, geoms, and cameras attached to the model.
    pub scene: &'a SensorScene,
    /// Authored sensor bindings in flat `sensordata` order.
    pub bindings: &'a [SensorBinding],
    /// World uniform magnetic flux density `B_world` [T].
    pub magnetic_world: [f64; 3],
}

/// Physics configuration shared across [`step_skip`], [`step_fd`], and [`transition_fd`].
#[derive(Clone, Debug)]
pub struct StepSkipConfig<'a> {
    /// Integration time step `h > 0` [s].
    pub timestep: f64,
    /// Supported integrator (`DiscreteMetric`, `ImplicitFast`, `ExplicitLieMidpoint` [Euler], or `ImplicitFull`).
    pub integrator: ArticulatedIntegrator,
    /// Prescribed base boundary state.
    pub base: BaseState,
    /// World gravity acceleration vector [m/s²].
    pub gravity_world: Vec3,
    /// Scalar actuators driving the tree.
    pub actuators: &'a [StepActuator],
    /// Optional external context for `Transmission::Tendon` / `Transmission::BodyAdhesion`.
    pub transmission_context: TransmissionContext<'a>,
    /// Analytical unilateral point-on-plane frictionless contacts discovered in `Position` stage.
    pub contact_planes: &'a [ContactPlaneConstraint],
    /// Analytical unilateral frictional point-on-plane contacts (`condim 1/3/4/6`,
    /// elliptic or pyramidal) solved via `fs-contact::primal_proximal`.
    pub frictional_contacts: &'a [FrictionalContactPlane],
    /// Solver configuration used whenever one or more `frictional_contacts` are active.
    pub primal_solver_config: PrimalSolverConfig,
    /// Optional static compliant constraints (bilateral equalities, limits).
    pub static_constraints: &'a [OwnedConstraintRow],
    /// Enable MuJoCo `refsafe` unilateral anti-rebound clamping (`h² K I <= 1`).
    pub refsafe_enabled: bool,
    /// Enable MuJoCo `mjDSBL_EULERDAMP` implicit diagonal damping under
    /// [`ArticulatedIntegrator::ExplicitLieMidpoint`] (default `true`).
    pub enable_euler_damp: bool,
    /// KKT force residual tolerance for the compliant box-QP constraint solver.
    pub constraint_tolerance: f64,
    /// Optional per-tree awake flags (length `model.tree_count()`).
    pub tree_awake: Option<&'a [bool]>,
    /// Optional 3-stage robotics sensor suite (`Pos` / `Vel` / `Acc`).
    pub sensors: Option<StepSensorSuite<'a>>,
}

impl<'a> StepSkipConfig<'a> {
    /// Construct a minimal stationary-base configuration with [`ArticulatedIntegrator::DiscreteMetric`].
    #[must_use]
    pub fn minimal(timestep: f64, gravity_world: Vec3, actuators: &'a [StepActuator]) -> Self {
        Self {
            timestep,
            integrator: ArticulatedIntegrator::DiscreteMetric,
            base: BaseState::stationary(Se3::identity()),
            gravity_world,
            actuators,
            transmission_context: TransmissionContext::default(),
            contact_planes: &[],
            frictional_contacts: &[],
            primal_solver_config: PrimalSolverConfig {
                tolerance: 1.0e-12,
                ..PrimalSolverConfig::default()
            },
            static_constraints: &[],
            refsafe_enabled: true,
            enable_euler_damp: true,
            constraint_tolerance: DEFAULT_CONSTRAINT_TOL,
            tree_awake: None,
            sensors: None,
        }
    }

    /// Maximum possible number of simultaneous constraint rows in this configuration.
    #[must_use]
    pub fn max_constraint_rows(&self) -> usize {
        self.contact_planes.len()
            + self.static_constraints.len()
            + self.frictional_contacts.len().saturating_mul(6)
    }
}

/// Summary receipt returned by [`step_skip`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepSkipReceipt {
    /// Pipeline stage skip actually executed.
    pub skip_stage: StepStage,
    /// Whether sensor evaluation was skipped.
    pub sensors_skipped: bool,
    /// Active symmetric metric factorization backend.
    pub backend: FactorBackend,
    /// Number of active constraint rows (plane contacts + static rows).
    pub constraint_rows: usize,
    /// Number of constraint rows with nonzero solved force (`|f_i| > 0`).
    pub active_constraints: usize,
    /// Box-QP iterations executed (`0` when unconstrained).
    pub constraint_iterations: usize,
    /// Achieved `l_inf` KKT force residual.
    pub constraint_residual: f64,
    /// Number of standalone `Free` subtrees overwritten with exact 6×6 unsymmetric gyro LU.
    pub gyro_patches_applied: usize,
}

#[derive(Clone, Copy, Debug)]
struct CachedConstraintMeta {
    row_start: usize,
    row_len: usize,
    /// `Some(contact_slot)` for a plane contact, `None` for a static constraint row.
    contact_slot: Option<usize>,
    base_aref: f64,
    vel_damping: f64,
    force_lower: f64,
    force_upper: f64,
    r_eff: f64,
}

#[derive(Clone, Debug)]
struct CachedFrictionalContact {
    dim: ContactDim,
    encoding: ConeEncoding,
    friction: [f64; 5],
    normal_compliance: f64,
    impratio: f64,
    adhesion: f64,
    base_aref_normal: f64,
    vel_damping: f64,
    jacobian: Vec<f64>,
    contact_slot: usize,
}

/// Caller-owned, reusable stage-caching workspace for [`step_skip`], [`step_fd`],
/// and [`transition_fd`].
pub struct StepSkipWorkspace {
    nlink: usize,
    nv: usize,
    nq: usize,
    ntree: usize,
    max_constraints: usize,
    max_actuators: usize,
    enable_dense_fallback: bool,

    // Stage cache validity guards.
    pos_ready: bool,
    pos_factored: bool,
    vel_ready: bool,
    vel_factored: bool,
    cached_timestep: f64,
    cached_integrator: ArticulatedIntegrator,
    cached_enable_euler_damp: bool,
    cached_has_sensors: bool,
    cached_sensor_dim: usize,
    cached_num_actuators: usize,
    cached_num_constraints: usize,
    cached_backend: FactorBackend,
    euler_damp_cached_pos: bool,
    implicit_full_factored_vel: bool,
    unsym_uses_dense: bool,
    last_step_factorizations: usize,
    total_factorizations: usize,

    // Static compiled model metadata.
    pattern: Arc<TreeSparsityPattern>,
    unsym_pattern: Arc<TreeUnsymSparsityPattern>,
    vel_jac_pattern: Arc<VelocityJacobianPattern>,
    qpos_neutral: Vec<f64>,
    qpos_spring: Vec<f64>,
    dof_k: Vec<f64>,
    dof_d0: Vec<f64>,
    dof_dpoly: Vec<[f64; 2]>,
    dof_act_gravcomp: Vec<bool>,
    link_root: Vec<usize>,
    link_parent: Vec<Option<usize>>,
    free_subtrees: Vec<StandaloneFreeSubtree>,
    free_decoupled: Vec<bool>,
    free_dof_decoupled: Vec<bool>,

    // Position-stage caches (reused when skip_stage is Position or Velocity).
    com_ws: ComFrameWorkspace,
    kinematics: Kinematics,
    raw_mass: TreeSparseMatrix,
    raw_mass_factor: TreeSparseFactor,
    metric_sparse: TreeSparseMatrix,
    metric_factor: TreeSparseFactor,
    unsym_metric: TreeUnsymMatrix,
    unsym_factor: TreeSparseLuFactor,
    smooth_vel_ws: SmoothVelWorkspace,
    qderiv_sparse: SparseVelocityJacobian,
    dense_metric: Vec<f64>,
    dense_chol: Vec<f64>,
    dense_unsym: Vec<f64>,
    dense_unsym_lu: Vec<f64>,
    dense_unsym_piv: Vec<usize>,
    q_disp_neutral: Vec<f64>,
    passive_disp: Vec<f64>,
    efm_ck: Vec<f64>,
    efm_diag_passive: Vec<f64>,
    efm_diag_total: Vec<f64>,
    qfrc_spring: Vec<f64>,
    qfrc_gravcomp_passive: Vec<f64>,
    qfrc_gravcomp_act: Vec<f64>,
    qfrc_xfrc: Vec<f64>,
    wrench_accum: Vec<SpatialVec6>,
    zero_vel: Vec<f64>,
    trn_eval: TransmissionEval,
    act_row_start: Vec<usize>,
    act_row_len: Vec<usize>,
    act_dof_indices: Vec<usize>,
    act_jacobian: Vec<f64>,
    act_pos: Vec<f64>,
    act_implicit_kp_pos: Vec<f64>,
    con_meta: Vec<CachedConstraintMeta>,
    con_dof_indices: Vec<usize>,
    con_jacobian: Vec<f64>,
    con_tmp_dofs: Vec<usize>,
    con_tmp_vals: Vec<f64>,
    sensor_contacts: Vec<SensorContact>,
    dual_w_cols: Vec<f64>,
    dual_a: Vec<f64>,
    dual_rhs_col: Vec<f64>,

    // Velocity-stage caches (reused when skip_stage is Velocity).
    qfrc_bias: Vec<f64>,
    qfrc_damper: Vec<f64>,
    qfrc_passive: Vec<f64>,
    efm_c: Vec<f64>,
    efm_ca: Vec<f64>,
    act_vel: Vec<f64>,
    con_aref: Vec<f64>,
    free_mhat_raw: Vec<[f64; 36]>,
    free_mhat_lu: Vec<[f64; 36]>,
    free_mhat_piv: Vec<[usize; 6]>,

    // Actuation / constraint / integrate scratch.
    act_frc: Vec<f64>,
    act_next: Vec<f64>,
    qfrc_act: Vec<f64>,
    rhs_eff: Vec<f64>,
    total_rhs: Vec<f64>,
    qacc_smooth: Vec<f64>,
    qacc: Vec<f64>,
    qfrc_constraint: Vec<f64>,
    qvel_next: Vec<f64>,
    qpos_next: Vec<f64>,
    dual_b: Vec<f64>,
    dual_g: Vec<f64>,
    dual_lo: Vec<f64>,
    dual_hi: Vec<f64>,
    dual_force: Vec<f64>,
    box_qp_ws: BoxQpWorkspace,
    // Frictional contact (`condim 1/3/4/6`) primal solver & closed-form inverse scratch.
    fric_meta: Vec<CachedFrictionalContact>,
    fric_primal_contacts: Vec<PrimalContact>,
    fric_primal_eqs: Vec<EqualityRow>,
    fric_primal_fls: Vec<FrictionLossRow>,
    fric_metric_dense: Vec<f64>,
    primal_ws: PrimalProximalWorkspace,
    primal_sol: PrimalSolution,
    primal_inv_forces: Vec<[f64; 6]>,
    primal_inv_states: Vec<ConstraintState>,
    qacc_cont_scratch: Vec<f64>,
    act_vel_deriv_scratch: Vec<f64>,

    // 3-stage sensor cache and flat output vector.
    sensor_cache: SensorEvalCache,
    sensordata: Vec<f64>,
    xfrc_body_scratch: Vec<Wrench>,
}

impl StepSkipWorkspace {
    /// Allocate a reusable stage-caching workspace sized for `model`, up to
    /// `max_actuators` scalar actuators, `max_constraints` simultaneous constraint
    /// rows, and `sensor_dim` flat sensor scalars.
    ///
    /// # Errors
    /// Propagates tree-sparsity compilation or standalone free-subtree errors.
    #[allow(clippy::too_many_lines)]
    pub fn new(
        model: &ArticulatedModel,
        max_actuators: usize,
        max_constraints: usize,
        sensor_dim: usize,
    ) -> Result<Self, DerivativeError> {
        let nlink = model.link_count();
        let nv = model.dof_count();
        let nq = model.qpos_count();
        let ntree = model.tree_count();
        let pattern = default_tree_sparsity(model)?;
        let unsym_pattern = TreeUnsymSparsityPattern::from_lower(&pattern);
        let vel_jac_pattern = VelocityJacobianPattern::from_model(model);
        let enable_dense = nv <= DEFAULT_DENSE_FALLBACK_MAX_DOF;
        let dense_len = if enable_dense { nv * nv } else { 0 };

        let mut free_subtrees = Vec::new();
        discover_standalone_free_subtrees(model, &mut free_subtrees)?;
        let nfree = free_subtrees.len();

        let mut dof_k = vec![0.0_f64; nv];
        let mut dof_d0 = vec![0.0_f64; nv];
        let mut dof_dpoly = vec![[0.0_f64; 2]; nv];
        let mut dof_act_gravcomp = vec![false; nv];
        let mut link_root = Vec::with_capacity(nlink);
        let mut link_parent = Vec::with_capacity(nlink);
        for (i, link) in model.links().iter().enumerate() {
            link_root.push(model.root_id(i).unwrap_or(0));
            link_parent.push(link.parent());
            if let Some(va) = model.dof_index(i) {
                let joint = link.joint();
                let dyn_p = joint.dynamics();
                for c in 0..joint.dof_count() {
                    dof_k[va + c] = dyn_p.stiffness();
                    dof_d0[va + c] = dyn_p.damping();
                    dof_dpoly[va + c] = dyn_p.damping_poly();
                    dof_act_gravcomp[va + c] = joint.act_gravcomp();
                }
            }
        }

        let mut sensor_cache = SensorEvalCache::new(model);
        sensor_cache.reserve_contacts(max_constraints);

        Ok(Self {
            nlink,
            nv,
            nq,
            ntree,
            max_constraints,
            max_actuators,
            enable_dense_fallback: enable_dense,
            pos_ready: false,
            pos_factored: false,
            vel_ready: false,
            vel_factored: false,
            cached_timestep: 0.0,
            cached_integrator: ArticulatedIntegrator::DiscreteMetric,
            cached_enable_euler_damp: true,
            cached_has_sensors: false,
            cached_sensor_dim: sensor_dim,
            cached_num_actuators: 0,
            cached_num_constraints: 0,
            cached_backend: FactorBackend::None,
            euler_damp_cached_pos: false,
            implicit_full_factored_vel: false,
            unsym_uses_dense: false,
            last_step_factorizations: 0,
            total_factorizations: 0,
            raw_mass: TreeSparseMatrix::new(&pattern),
            raw_mass_factor: TreeSparseFactor::new(&pattern),
            metric_sparse: TreeSparseMatrix::new(&pattern),
            metric_factor: TreeSparseFactor::new(&pattern),
            unsym_metric: TreeUnsymMatrix::new(&unsym_pattern),
            unsym_factor: TreeSparseLuFactor::new(&unsym_pattern),
            smooth_vel_ws: SmoothVelWorkspace::new(&vel_jac_pattern),
            qderiv_sparse: SparseVelocityJacobian::new(&vel_jac_pattern),
            pattern,
            unsym_pattern,
            vel_jac_pattern,
            qpos_neutral: model.neutral_qpos(),
            qpos_spring: model.qpos_spring(),
            dof_k,
            dof_d0,
            dof_dpoly,
            dof_act_gravcomp,
            link_root,
            link_parent,
            free_subtrees,
            free_decoupled: vec![false; nfree],
            free_dof_decoupled: vec![false; nv],
            com_ws: ComFrameWorkspace::new(model),
            kinematics: Kinematics {
                world_from_link: vec![Se3::identity(); nlink],
                body_twist: vec![Twist::zero(); nlink],
            },
            dense_metric: vec![0.0_f64; dense_len],
            dense_chol: vec![0.0_f64; dense_len],
            dense_unsym: vec![0.0_f64; dense_len],
            dense_unsym_lu: vec![0.0_f64; dense_len],
            dense_unsym_piv: vec![0usize; nv],
            q_disp_neutral: vec![0.0_f64; nv],
            passive_disp: vec![0.0_f64; nv],
            efm_ck: vec![0.0_f64; nv],
            efm_diag_passive: vec![0.0_f64; nv],
            efm_diag_total: vec![0.0_f64; nv],
            qfrc_spring: vec![0.0_f64; nv],
            qfrc_gravcomp_passive: vec![0.0_f64; nv],
            qfrc_gravcomp_act: vec![0.0_f64; nv],
            qfrc_xfrc: vec![0.0_f64; nv],
            wrench_accum: vec![[0.0_f64; 6]; nlink],
            zero_vel: vec![0.0_f64; nv],
            trn_eval: TransmissionEval::new(1, nv),
            act_row_start: vec![0usize; max_actuators],
            act_row_len: vec![0usize; max_actuators],
            act_dof_indices: Vec::with_capacity(max_actuators.saturating_mul(nv.min(6))),
            act_jacobian: Vec::with_capacity(max_actuators.saturating_mul(nv.min(6))),
            act_pos: vec![0.0_f64; max_actuators],
            act_implicit_kp_pos: vec![0.0_f64; max_actuators],
            con_meta: Vec::with_capacity(max_constraints),
            con_dof_indices: Vec::with_capacity(max_constraints.saturating_mul(nv)),
            con_jacobian: Vec::with_capacity(max_constraints.saturating_mul(nv)),
            con_tmp_dofs: vec![0usize; nv],
            con_tmp_vals: vec![0.0_f64; nv],
            sensor_contacts: Vec::with_capacity(max_constraints),
            dual_w_cols: vec![0.0_f64; max_constraints.saturating_mul(nv)],
            dual_a: vec![0.0_f64; max_constraints.saturating_mul(max_constraints)],
            dual_rhs_col: vec![0.0_f64; nv],
            qfrc_bias: vec![0.0_f64; nv],
            qfrc_damper: vec![0.0_f64; nv],
            qfrc_passive: vec![0.0_f64; nv],
            efm_c: vec![0.0_f64; nv],
            efm_ca: vec![0.0_f64; nv],
            act_vel: vec![0.0_f64; max_actuators],
            con_aref: vec![0.0_f64; max_constraints],
            free_mhat_raw: vec![[0.0_f64; 36]; nfree],
            free_mhat_lu: vec![[0.0_f64; 36]; nfree],
            free_mhat_piv: vec![[0usize; 6]; nfree],
            act_frc: vec![0.0_f64; max_actuators],
            act_next: Vec::with_capacity(max_actuators),
            qfrc_act: vec![0.0_f64; nv],
            rhs_eff: vec![0.0_f64; nv],
            total_rhs: vec![0.0_f64; nv],
            qacc_smooth: vec![0.0_f64; nv],
            qacc: vec![0.0_f64; nv],
            qfrc_constraint: vec![0.0_f64; nv],
            qvel_next: vec![0.0_f64; nv],
            qpos_next: vec![0.0_f64; nq],
            dual_b: vec![0.0_f64; max_constraints],
            dual_g: vec![0.0_f64; max_constraints],
            dual_lo: vec![0.0_f64; max_constraints],
            dual_hi: vec![0.0_f64; max_constraints],
            dual_force: vec![0.0_f64; max_constraints],
            box_qp_ws: BoxQpWorkspace::new(max_constraints),
            fric_meta: Vec::with_capacity(max_constraints),
            fric_primal_contacts: Vec::with_capacity(max_constraints),
            fric_primal_eqs: Vec::with_capacity(max_constraints),
            fric_primal_fls: Vec::with_capacity(max_constraints),
            fric_metric_dense: vec![0.0_f64; dense_len],
            primal_ws: PrimalProximalWorkspace::default(),
            primal_sol: PrimalSolution::default(),
            primal_inv_forces: Vec::with_capacity(max_constraints),
            primal_inv_states: Vec::with_capacity(max_constraints),
            qacc_cont_scratch: vec![0.0_f64; nv],
            act_vel_deriv_scratch: vec![0.0_f64; max_actuators],
            sensor_cache,
            sensordata: vec![0.0_f64; sensor_dim],
            xfrc_body_scratch: vec![Wrench::default(); nlink],
        })
    }

    /// Borrow the underlying shared-frame [`ComFrameWorkspace`].
    #[must_use]
    pub const fn com_workspace(&self) -> &ComFrameWorkspace {
        &self.com_ws
    }

    /// Borrow the cached raw CRBA mass matrix `M`.
    #[must_use]
    pub const fn raw_mass(&self) -> &TreeSparseMatrix {
        &self.raw_mass
    }

    /// Borrow the last computed RNEA bias vector `qfrc_bias`.
    #[must_use]
    pub fn qfrc_bias(&self) -> &[f64] {
        &self.qfrc_bias
    }

    /// Borrow the last computed passive generalized force `qfrc_passive`.
    #[must_use]
    pub fn qfrc_passive(&self) -> &[f64] {
        &self.qfrc_passive
    }

    /// Borrow the last computed actuation generalized force `qfrc_act`.
    #[must_use]
    pub fn qfrc_act(&self) -> &[f64] {
        &self.qfrc_act
    }

    /// Borrow the last solved generalized acceleration `qacc`.
    #[must_use]
    pub fn qacc(&self) -> &[f64] {
        &self.qacc
    }

    /// Number of metric/LU factorizations performed by the most recent [`step_skip`] call
    /// (`0` on `StepStage::Position` velocity columns when `skipfactor` reuses cached factors).
    #[must_use]
    pub const fn last_step_factorizations(&self) -> usize {
        self.last_step_factorizations
    }

    /// Cumulative metric/LU factorizations performed across calls on this workspace.
    #[must_use]
    pub const fn total_factorizations(&self) -> usize {
        self.total_factorizations
    }

    /// Reset [`Self::total_factorizations`] to zero.
    pub const fn reset_factorization_counter(&mut self) {
        self.total_factorizations = 0;
    }

    /// Allocation fingerprint across core step-skip buffers (including the
    /// `fs_solver::box_qp` dual QP workspace) for `#![forbid(unsafe_code)]`
    /// zero-warm-allocation assertions.
    #[must_use]
    pub fn allocation_fingerprint(&self) -> [usize; 4] {
        let qp_fp = self.box_qp_ws.allocation_fingerprint();
        let mut qp_mix = 0usize;
        for (i, &w) in qp_fp.iter().enumerate() {
            qp_mix ^= w.rotate_left(((i * 7) % 32) as u32);
        }
        let cap = self.act_next.capacity()
            + self.act_dof_indices.capacity()
            + self.con_dof_indices.capacity()
            + self.qacc.capacity()
            + self.qpos_next.capacity()
            + self.qvel_next.capacity()
            + self.sensordata.capacity()
            + self.dual_g.capacity()
            + self.dual_lo.capacity()
            + self.dual_hi.capacity();
        let ptr_a = (self.act_next.as_ptr() as usize)
            ^ (self.act_dof_indices.as_ptr() as usize).rotate_left(5)
            ^ (self.con_dof_indices.as_ptr() as usize).rotate_left(11)
            ^ (self.dual_g.as_ptr() as usize).rotate_left(17);
        let ptr_b = (self.qacc.as_ptr() as usize)
            ^ (self.qpos_next.as_ptr() as usize).rotate_left(5)
            ^ (self.qvel_next.as_ptr() as usize).rotate_left(11)
            ^ (self.dual_lo.as_ptr() as usize).rotate_left(17)
            ^ (self.dual_hi.as_ptr() as usize).rotate_left(23);
        [
            cap,
            ptr_a,
            ptr_b,
            (self.sensordata.as_ptr() as usize) ^ qp_mix,
        ]
    }

    /// Borrow the last solved constraint generalized force `Jᵀ f`.
    #[must_use]
    pub fn qfrc_constraint(&self) -> &[f64] {
        &self.qfrc_constraint
    }

    /// Borrow the active solved dual constraint forces `f`.
    #[must_use]
    pub fn dual_forces(&self) -> &[f64] {
        &self.dual_force[..self.cached_num_constraints]
    }

    /// Borrow the last evaluated flat sensor vector `sensordata`.
    #[must_use]
    pub fn sensordata(&self) -> &[f64] {
        &self.sensordata[..self.cached_sensor_dim]
    }

    /// Borrow the last computed link poses and body twists.
    #[must_use]
    pub const fn kinematics(&self) -> &Kinematics {
        &self.kinematics
    }

    /// Invalidate cached position and velocity stages.
    pub fn invalidate(&mut self) {
        self.pos_ready = false;
        self.vel_ready = false;
        self.cached_has_sensors = false;
    }

    fn check_model(&self, model: &ArticulatedModel) -> Result<(), DerivativeError> {
        if self.nlink != model.link_count()
            || self.nv != model.dof_count()
            || self.nq != model.qpos_count()
            || self.ntree != model.tree_count()
        {
            return Err(DerivativeError::Articulated(
                ArticulatedError::WorkspaceModelMismatch,
            ));
        }
        Ok(())
    }

    fn solve_symmetric(&self, rhs: &[f64], out: &mut [f64]) -> Result<(), DerivativeError> {
        match self.cached_backend {
            FactorBackend::TreeSparseLdlt => {
                self.metric_factor.solve_into(rhs, out)?;
                Ok(())
            }
            FactorBackend::DenseCholesky => {
                solve_dense_cholesky(self.nv, &self.dense_chol, rhs, out);
                Ok(())
            }
            FactorBackend::None => Err(DerivativeError::StagePrerequisiteMissing {
                skip_stage: StepStage::Position,
                required: "factored symmetric metric",
            }),
        }
    }
}

fn compute_world_poses_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    poses: &mut [Se3],
) -> Result<(), DerivativeError> {
    for (i, link) in model.links().iter().enumerate() {
        let joint = link.joint();
        let joint_motion = match joint.kind() {
            JointKind::Fixed => Se3::identity(),
            JointKind::Revolute => {
                let qa = model.qpos_adr(i).unwrap_or(0);
                let axis = joint.motion_subspace().angular;
                let rot = So3::exp(So3Tangent::new(axis.scale(qpos[qa])))
                    .map_err(ArticulatedError::from)?;
                Se3::from_parts(rot, zero_vec3()).map_err(ArticulatedError::from)?
            }
            JointKind::Prismatic => {
                let qa = model.qpos_adr(i).unwrap_or(0);
                let axis = joint.motion_subspace().linear;
                Se3::from_parts(So3::identity(), axis.scale(qpos[qa]))
                    .map_err(ArticulatedError::from)?
            }
            JointKind::Helical => {
                let qa = model.qpos_adr(i).unwrap_or(0);
                let sub = joint.motion_subspace();
                let rot = So3::exp(So3Tangent::new(sub.angular.scale(qpos[qa])))
                    .map_err(ArticulatedError::from)?;
                Se3::from_parts(rot, sub.linear.scale(qpos[qa])).map_err(ArticulatedError::from)?
            }
            JointKind::Ball => {
                let qa = model.qpos_adr(i).unwrap_or(0);
                let rot = So3::try_from_quat(Quat {
                    w: qpos[qa],
                    x: qpos[qa + 1],
                    y: qpos[qa + 2],
                    z: qpos[qa + 3],
                })
                .map_err(ArticulatedError::from)?;
                Se3::from_parts(rot, zero_vec3()).map_err(ArticulatedError::from)?
            }
            JointKind::Free => {
                let qa = model.qpos_adr(i).unwrap_or(0);
                let pos = Vec3::new(qpos[qa], qpos[qa + 1], qpos[qa + 2]);
                let rot = So3::try_from_quat(Quat {
                    w: qpos[qa + 3],
                    x: qpos[qa + 4],
                    y: qpos[qa + 5],
                    z: qpos[qa + 6],
                })
                .map_err(ArticulatedError::from)?;
                Se3::from_parts(rot, pos).map_err(ArticulatedError::from)?
            }
        };
        let parent_from_child = link
            .parent_from_child_zero()
            .compose(joint_motion)
            .map_err(ArticulatedError::from)?;
        let world_from_parent = match link.parent() {
            Some(p) => poses[p],
            None => base.world_from_base,
        };
        poses[i] = world_from_parent
            .compose(parent_from_child)
            .map_err(ArticulatedError::from)?;
    }
    Ok(())
}

fn sync_body_twist_from_com(
    link_root: &[usize],
    com_ws: &ComFrameWorkspace,
    body_twist: &mut [Twist],
) {
    let cvel = com_ws.cvel();
    let rel_pos = com_ws.rel_pos();
    let rel_sub_com = com_ws.rel_subtree_com();
    let world_rot = com_ws.world_rot();
    for (i, tw) in body_twist.iter_mut().enumerate() {
        let cv = cvel[i];
        let w_world = Vec3::new(cv[0], cv[1], cv[2]);
        let v_root_com = Vec3::new(cv[3], cv[4], cv[5]);
        let root = link_root[i];
        let offset = sub_vec3(rel_pos[i], rel_sub_com[root]);
        let v_origin_world = v_root_com + w_world.cross(offset);
        let rt = world_rot[i].transpose();
        *tw = Twist::new(rt.apply(w_world), rt.apply(v_origin_world));
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_box_qp_spd(
    nc: usize,
    a: &[f64],
    b: &[f64],
    meta: &[CachedConstraintMeta],
    tol: f64,
    force: &mut [f64],
    g_buf: &mut [f64],
    lo_buf: &mut [f64],
    hi_buf: &mut [f64],
    box_qp_ws: &mut BoxQpWorkspace,
) -> Result<usize, DerivativeError> {
    let (iters, _) = super::discrete_metric::solve_box_qp_spd_bounds(
        nc,
        a,
        b,
        |i| (meta[i].force_lower, meta[i].force_upper),
        tol,
        false,
        force,
        g_buf,
        lo_buf,
        hi_buf,
        box_qp_ws,
    )
    .map_err(|err| match err {
        super::discrete_metric::DiscreteMetricError::NotPositiveDefinite { index, pivot } => {
            DerivativeError::NotPositiveDefinite { index, pivot }
        }
        other => DerivativeError::DiscreteMetric(other),
    })?;
    Ok(iters)
}

#[allow(clippy::too_many_lines)]
fn validate_config_and_state(
    model: &ArticulatedModel,
    state: &StepSkipState,
    config: &StepSkipConfig<'_>,
    ws: &StepSkipWorkspace,
    skip_stage: StepStage,
    skip_sensors: bool,
    require_factored: bool,
) -> Result<usize, DerivativeError> {
    ws.check_model(model)?;
    state.validate_internal_lengths(model)?;
    if !is_step_skip_integrator_supported(config.integrator) {
        return Err(DerivativeError::UnsupportedIntegrator {
            integrator: config.integrator,
        });
    }
    if !config.timestep.is_finite() || config.timestep <= 0.0 {
        return Err(DerivativeError::InvalidParameter {
            field: "config.timestep",
            value: config.timestep,
        });
    }
    if !config.constraint_tolerance.is_finite() || config.constraint_tolerance <= 0.0 {
        return Err(DerivativeError::InvalidParameter {
            field: "config.constraint_tolerance",
            value: config.constraint_tolerance,
        });
    }
    if !state.time.is_finite() {
        return Err(DerivativeError::NonFinite {
            field: "state.time",
            index: 0,
        });
    }
    check_slice_finite("state.qpos", &state.qpos)?;
    check_slice_finite("state.qvel", &state.qvel)?;
    check_slice_finite("state.act", &state.act)?;
    check_slice_finite("state.ctrl", &state.ctrl)?;
    check_slice_finite("state.qfrc_applied", &state.qfrc_applied)?;
    check_slice_finite("state.xfrc_applied", &state.xfrc_applied)?;
    check_vec3_finite("config.gravity_world", config.gravity_world)?;
    if let Some(awake) = config.tree_awake {
        check_len("config.tree_awake", awake.len(), model.tree_count())?;
    }
    if config.actuators.len() > ws.max_actuators {
        return Err(DerivativeError::CapacityExceeded {
            field: "actuators",
            required: config.actuators.len(),
            capacity: ws.max_actuators,
        });
    }
    let max_con = config.max_constraint_rows();
    if max_con > ws.max_constraints {
        return Err(DerivativeError::CapacityExceeded {
            field: "constraints",
            required: max_con,
            capacity: ws.max_constraints,
        });
    }
    let sensor_dim = match config.sensors {
        Some(suite) => total_sensor_dim(suite.bindings),
        None => 0,
    };
    if !skip_sensors && sensor_dim > ws.sensordata.len() {
        return Err(DerivativeError::CapacityExceeded {
            field: "sensordata",
            required: sensor_dim,
            capacity: ws.sensordata.len(),
        });
    }

    // Check stage prerequisite guards.
    match skip_stage {
        StepStage::None => {}
        StepStage::Position => {
            if !ws.pos_ready
                || (require_factored && !ws.pos_factored)
                || ws.cached_timestep.to_bits() != config.timestep.to_bits()
                || ws.cached_integrator != config.integrator
                || ws.cached_enable_euler_damp != config.enable_euler_damp
                || ws.cached_num_actuators != config.actuators.len()
            {
                return Err(DerivativeError::StagePrerequisiteMissing {
                    skip_stage,
                    required: "StepStage::None with matching timestep/integrator/actuators",
                });
            }
            if !skip_sensors
                && sensor_dim > 0
                && (!ws.cached_has_sensors || ws.cached_sensor_dim != sensor_dim)
            {
                return Err(DerivativeError::StagePrerequisiteMissing {
                    skip_stage,
                    required: "StepStage::None with skip_sensors=false",
                });
            }
        }
        StepStage::Velocity => {
            if !ws.pos_ready
                || !ws.vel_ready
                || (require_factored && (!ws.pos_factored || !ws.vel_factored))
                || ws.cached_timestep.to_bits() != config.timestep.to_bits()
                || ws.cached_integrator != config.integrator
                || ws.cached_enable_euler_damp != config.enable_euler_damp
                || ws.cached_num_actuators != config.actuators.len()
            {
                return Err(DerivativeError::StagePrerequisiteMissing {
                    skip_stage,
                    required: "StepStage::None or StepStage::Position with matching timestep/integrator/actuators",
                });
            }
            if !skip_sensors
                && sensor_dim > 0
                && (!ws.cached_has_sensors || ws.cached_sensor_dim != sensor_dim)
            {
                return Err(DerivativeError::StagePrerequisiteMissing {
                    skip_stage,
                    required: "StepStage::None with skip_sensors=false",
                });
            }
        }
    }
    Ok(sensor_dim)
}

#[allow(clippy::too_many_lines)]
fn run_position_stage(
    model: &ArticulatedModel,
    state: &StepSkipState,
    config: &StepSkipConfig<'_>,
    skip_sensors: bool,
    sensor_dim: usize,
    for_forward: bool,
    ws: &mut StepSkipWorkspace,
) -> Result<(), DerivativeError> {
    let nv = ws.nv;
    let nlink = ws.nlink;
    let h = config.timestep;
    let hh = h * h;
    let include_k = config.integrator.includes_stiffness_metric();

    // 1. Shared-frame kinematics & CRBA mass matrix M(q).
    com_pos_into(model, config.base, &state.qpos, &mut ws.com_ws)?;
    com_crba_into(model, &ws.pattern, &mut ws.com_ws, &mut ws.raw_mass)?;

    let need_poses = !skip_sensors && config.sensors.is_some();
    if need_poses {
        compute_world_poses_into(
            model,
            config.base,
            &state.qpos,
            &mut ws.kinematics.world_from_link,
        )?;
    }

    // 2. Passive springs & efm_ck = h * max(0, k).
    let uses_eff_metric = config.integrator.uses_effective_metric();
    differentiate_pos_into(
        model,
        &ws.qpos_spring,
        &state.qpos,
        1.0,
        &mut ws.passive_disp,
    )?;
    for i in 0..nv {
        let k = ws.dof_k[i];
        let d0 = ws.dof_d0[i];
        let ck = if uses_eff_metric && include_k && k > 0.0 {
            h * k
        } else {
            0.0
        };
        let d0_pos = if d0 > 0.0 { d0 } else { 0.0 };
        ws.efm_ck[i] = ck;
        ws.efm_diag_passive[i] = if uses_eff_metric {
            h * d0_pos + h * ck
        } else if config.integrator == ArticulatedIntegrator::ExplicitLieMidpoint
            && config.enable_euler_damp
        {
            h * d0_pos
        } else {
            0.0
        };
        ws.qfrc_spring[i] = if k != 0.0 {
            -k * ws.passive_disp[i]
        } else {
            0.0
        };
    }

    // 3. Gravity compensation projected in shared subtree_com frame (zero Plücker transforms).
    ws.qfrc_gravcomp_passive.fill(0.0);
    ws.qfrc_gravcomp_act.fill(0.0);
    let has_gravcomp = model.links().iter().any(|l| l.body_gravcomp() != 0.0)
        && config.gravity_world.dot(config.gravity_world) > 0.0;
    if has_gravcomp {
        for w in &mut ws.wrench_accum {
            *w = [0.0_f64; 6];
        }
        let rel_ipos = ws.com_ws.rel_ipos();
        let rel_sub_com = ws.com_ws.rel_subtree_com();
        for (i, link) in model.links().iter().enumerate() {
            let gc = link.body_gravcomp();
            if gc != 0.0 {
                let f_w = config.gravity_world.scale(-(link.inertia().mass() * gc));
                let root = ws.link_root[i];
                let lever = sub_vec3(rel_ipos[i], rel_sub_com[root]);
                ws.wrench_accum[i] = shift_wrench_world(zero_vec3(), f_w, lever);
            }
        }
        for i in (0..nlink).rev() {
            if let Some(p) = ws.link_parent[i] {
                let child = ws.wrench_accum[i];
                add_vec6_in_place(&mut ws.wrench_accum[p], &child);
            }
        }
        let cdof = ws.com_ws.cdof();
        for (i, link) in model.links().iter().enumerate() {
            let Some(va) = model.dof_index(i) else {
                continue;
            };
            for c in 0..link.joint().dof_count() {
                let d = va + c;
                let proj = dot6(&cdof[d], &ws.wrench_accum[i]);
                if ws.dof_act_gravcomp[d] {
                    ws.qfrc_gravcomp_act[d] = proj;
                } else {
                    ws.qfrc_gravcomp_passive[d] = proj;
                }
            }
        }
    }

    // 4. External body wrenches `xfrc_applied` projected in shared subtree_com frame.
    ws.qfrc_xfrc.fill(0.0);
    let any_xfrc = state.xfrc_applied.iter().any(|&v| v != 0.0);
    if any_xfrc {
        for w in &mut ws.wrench_accum {
            *w = [0.0_f64; 6];
        }
        let world_rot = ws.com_ws.world_rot();
        let rel_pos = ws.com_ws.rel_pos();
        let rel_sub_com = ws.com_ws.rel_subtree_com();
        for i in 0..nlink {
            let b = 6 * i;
            let tb = Vec3::new(
                state.xfrc_applied[b],
                state.xfrc_applied[b + 1],
                state.xfrc_applied[b + 2],
            );
            let fb = Vec3::new(
                state.xfrc_applied[b + 3],
                state.xfrc_applied[b + 4],
                state.xfrc_applied[b + 5],
            );
            ws.xfrc_body_scratch[i] = Wrench::new(tb, fb);
            if tb.x != 0.0
                || tb.y != 0.0
                || tb.z != 0.0
                || fb.x != 0.0
                || fb.y != 0.0
                || fb.z != 0.0
            {
                let rw = world_rot[i];
                let tw = rw.apply(tb);
                let fw = rw.apply(fb);
                let root = ws.link_root[i];
                let lever = sub_vec3(rel_pos[i], rel_sub_com[root]);
                ws.wrench_accum[i] = shift_wrench_world(tw, fw, lever);
            }
        }
        for i in (0..nlink).rev() {
            if let Some(p) = ws.link_parent[i] {
                let child = ws.wrench_accum[i];
                add_vec6_in_place(&mut ws.wrench_accum[p], &child);
            }
        }
        let cdof = ws.com_ws.cdof();
        for (i, link) in model.links().iter().enumerate() {
            let Some(va) = model.dof_index(i) else {
                continue;
            };
            for c in 0..link.joint().dof_count() {
                let d = va + c;
                ws.qfrc_xfrc[d] = dot6(&cdof[d], &ws.wrench_accum[i]);
            }
        }
    } else if need_poses {
        ws.xfrc_body_scratch.fill(Wrench::default());
    }

    // 5. Evaluate actuator transmissions (lengths & Jacobians) once per position stage.
    let nu = state.ctrl.len();
    let na = state.act.len();
    let any_trn = config.actuators.iter().any(|a| a.transmission.is_some());
    let any_static_act = config.actuators.iter().any(|a| a.transmission.is_none());
    if any_static_act {
        differentiate_pos_into(
            model,
            &ws.qpos_neutral,
            &state.qpos,
            1.0,
            &mut ws.q_disp_neutral,
        )?;
    }
    let prepared_trn = if any_trn {
        Some(TransmissionKinematics::prepare(
            model,
            config.base,
            &state.qpos,
            &ws.zero_vel,
        )?)
    } else {
        None
    };

    ws.act_dof_indices.clear();
    ws.act_jacobian.clear();
    for (idx, act) in config.actuators.iter().enumerate() {
        if act.ctrl_index >= nu {
            return Err(DerivativeError::IndexOutOfRange {
                field: "actuator.ctrl_index",
                index: act.ctrl_index,
                limit: nu,
            });
        }
        if let Some(ai) = act.act_index {
            if ai >= na {
                return Err(DerivativeError::IndexOutOfRange {
                    field: "actuator.act_index",
                    index: ai,
                    limit: na,
                });
            }
            let invalid_tau = !act.act_tau_s.is_finite()
                || act.act_tau_s < 0.0
                || (act.act_dyn == StepActuatorDyn::FilterExact && !(act.act_tau_s > 0.0));
            if invalid_tau {
                return Err(DerivativeError::InvalidParameter {
                    field: "actuator.act_tau_s",
                    value: act.act_tau_s,
                });
            }
        }
        check_slice_finite("actuator.gain_prm", &act.gain_prm)?;
        check_slice_finite("actuator.bias_prm", &act.bias_prm)?;
        if let Some(r) = act.ctrl_range {
            check_range("actuator.ctrl_range", r)?;
        }
        if let Some(r) = act.act_range {
            check_range("actuator.act_range", r)?;
        }
        if let Some(r) = act.force_range {
            check_range("actuator.force_range", r)?;
        }
        if !act.implicit_kp.is_finite() {
            return Err(DerivativeError::InvalidParameter {
                field: "actuator.implicit_kp",
                value: act.implicit_kp,
            });
        }
        if !act.implicit_kd.is_finite() {
            return Err(DerivativeError::InvalidParameter {
                field: "actuator.implicit_kd",
                value: act.implicit_kd,
            });
        }

        let start = ws.act_dof_indices.len();
        if let Some(trn) = &act.transmission {
            if trn.out_dim() != 1 {
                return Err(DerivativeError::InvalidParameter {
                    field: "actuator.transmission.out_dim",
                    value: trn.out_dim() as f64,
                });
            }
            let prep = prepared_trn.as_ref().unwrap_or_else(|| unreachable!());
            evaluate_transmission_into(
                model,
                prep,
                &state.qpos,
                &ws.zero_vel,
                trn,
                &config.transmission_context,
                &mut ws.trn_eval,
            )?;
            ws.act_pos[idx] = ws.trn_eval.length[0];
            for (d, &jv) in ws.trn_eval.jacobian[..nv].iter().enumerate() {
                if jv != 0.0 {
                    ws.act_dof_indices.push(d);
                    ws.act_jacobian.push(jv);
                }
            }
        } else {
            check_len(
                "actuator.jacobian",
                act.jacobian.len(),
                act.dof_indices.len(),
            )?;
            check_slice_finite("actuator.jacobian", &act.jacobian)?;
            for (&d, &jv) in act.dof_indices.iter().zip(&act.jacobian) {
                if d >= nv {
                    return Err(DerivativeError::IndexOutOfRange {
                        field: "actuator.dof_indices",
                        index: d,
                        limit: nv,
                    });
                }
                if jv != 0.0 {
                    ws.act_dof_indices.push(d);
                    ws.act_jacobian.push(jv);
                }
            }
            let idxs = &ws.act_dof_indices[start..];
            let vals = &ws.act_jacobian[start..];
            ws.act_pos[idx] = sparse_dot(idxs, vals, &ws.q_disp_neutral);
        }
        ws.act_row_start[idx] = start;
        ws.act_row_len[idx] = ws.act_dof_indices.len() - start;
        ws.act_implicit_kp_pos[idx] = if include_k && act.implicit_kp > 0.0 {
            act.implicit_kp
        } else {
            0.0
        };
    }

    // 6. Narrowphase contact planes, frictional contacts & static constraint rows (`efc_J` + `refsafe`).
    ws.con_meta.clear();
    ws.con_dof_indices.clear();
    ws.con_jacobian.clear();
    ws.fric_meta.clear();
    ws.sensor_contacts.clear();

    for plane in config.contact_planes {
        if plane.link >= nlink {
            return Err(DerivativeError::IndexOutOfRange {
                field: "contact_plane.link",
                index: plane.link,
                limit: nlink,
            });
        }
        check_vec3_finite("contact_plane.point_local", plane.point_local)?;
        check_vec3_finite("contact_plane.normal_world", plane.normal_world)?;
        if !plane.plane_offset.is_finite() {
            return Err(DerivativeError::InvalidParameter {
                field: "contact_plane.plane_offset",
                value: plane.plane_offset,
            });
        }
        if !plane.margin.is_finite() || plane.margin < 0.0 {
            return Err(DerivativeError::InvalidParameter {
                field: "contact_plane.margin",
                value: plane.margin,
            });
        }
        let n_len = det::sqrt(plane.normal_world.dot(plane.normal_world));
        if !n_len.is_finite() || n_len <= MIN_DENOMINATOR {
            return Err(DerivativeError::InvalidParameter {
                field: "contact_plane.normal_world.norm",
                value: n_len,
            });
        }
        let n_hat = plane.normal_world.scale(1.0 / n_len);
        let p_world = ws.com_ws.xpos()[plane.link]
            + ws.com_ws.world_rot()[plane.link].apply(plane.point_local);
        let dist = n_hat.dot(p_world) - plane.plane_offset;
        if dist >= plane.margin {
            continue;
        }
        let rs = compute_refsafe_factor(RefsafeInput {
            timestep: h,
            stiffness_k: plane.stiffness,
            damping_b: plane.damping,
            impedance: plane.impedance,
            timeconst: plane.timeconst,
            resistance_r: plane.resistance,
            min_resistance: plane.min_resistance,
            is_unilateral: true,
            refsafe_enabled: config.refsafe_enabled,
        })?;
        if !rs.resistance_eff.is_finite() || rs.resistance_eff <= 0.0 {
            return Err(DerivativeError::InvalidParameter {
                field: "contact_plane.resistance_eff",
                value: rs.resistance_eff,
            });
        }
        let nnz = com_contact_direction_row_into(
            &ws.com_ws,
            plane.link,
            plane.point_local,
            n_hat,
            &mut ws.con_tmp_dofs,
            &mut ws.con_tmp_vals,
        )?;
        let row_start = ws.con_dof_indices.len();
        ws.con_dof_indices
            .extend_from_slice(&ws.con_tmp_dofs[..nnz]);
        ws.con_jacobian.extend_from_slice(&ws.con_tmp_vals[..nnz]);

        let t1 = ortho_unit_tangent(n_hat);
        let contact_slot = ws.sensor_contacts.len();
        ws.sensor_contacts.push(SensorContact {
            contact_id: plane.contact_id,
            geom_a: None,
            geom_b: None,
            body_a: None,
            body_b: Some(plane.link),
            pos_world: [p_world.x, p_world.y, p_world.z],
            normal_world: [n_hat.x, n_hat.y, n_hat.z],
            tangent1_world: [t1.x, t1.y, t1.z],
            dist,
            force_local: [0.0_f64; 3],
            torque_local: [0.0_f64; 3],
            linvel_world: None,
            angvel_world: None,
            active: true,
        });

        ws.con_meta.push(CachedConstraintMeta {
            row_start,
            row_len: nnz,
            contact_slot: Some(contact_slot),
            base_aref: -rs.stiffness_eff * (dist - plane.margin),
            vel_damping: rs.damping_eff,
            force_lower: 0.0,
            force_upper: f64::INFINITY,
            r_eff: rs.resistance_eff,
        });
    }

    for row in config.static_constraints {
        check_len(
            "static_constraint.jacobian",
            row.jacobian.len(),
            row.dof_indices.len(),
        )?;
        check_slice_finite("static_constraint.jacobian", &row.jacobian)?;
        if !row.base_reference_accel.is_finite() {
            return Err(DerivativeError::InvalidParameter {
                field: "static_constraint.base_reference_accel",
                value: row.base_reference_accel,
            });
        }
        if !row.vel_damping_gain.is_finite() {
            return Err(DerivativeError::InvalidParameter {
                field: "static_constraint.vel_damping_gain",
                value: row.vel_damping_gain,
            });
        }
        if row.force_lower.is_nan() || row.force_upper.is_nan() || row.force_lower > row.force_upper
        {
            return Err(DerivativeError::InvalidParameter {
                field: "static_constraint.force_bounds",
                value: row.force_lower,
            });
        }
        for &d in &row.dof_indices {
            if d >= nv {
                return Err(DerivativeError::IndexOutOfRange {
                    field: "static_constraint.dof_indices",
                    index: d,
                    limit: nv,
                });
            }
        }
        let rs = compute_refsafe_factor(RefsafeInput {
            timestep: h,
            stiffness_k: row.stiffness,
            damping_b: row.damping,
            impedance: row.impedance,
            timeconst: row.timeconst,
            resistance_r: row.resistance,
            min_resistance: row.min_resistance,
            is_unilateral: row.is_unilateral,
            refsafe_enabled: config.refsafe_enabled,
        })?;
        if !rs.resistance_eff.is_finite() || rs.resistance_eff <= 0.0 {
            return Err(DerivativeError::InvalidParameter {
                field: "static_constraint.resistance_eff",
                value: rs.resistance_eff,
            });
        }
        let row_start = ws.con_dof_indices.len();
        ws.con_dof_indices.extend_from_slice(&row.dof_indices);
        ws.con_jacobian.extend_from_slice(&row.jacobian);
        ws.con_meta.push(CachedConstraintMeta {
            row_start,
            row_len: row.dof_indices.len(),
            contact_slot: None,
            base_aref: row.base_reference_accel,
            vel_damping: row.vel_damping_gain,
            force_lower: row.force_lower,
            force_upper: row.force_upper,
            r_eff: rs.resistance_eff,
        });
    }
    for fc in config.frictional_contacts {
        if fc.link >= nlink {
            return Err(DerivativeError::IndexOutOfRange {
                field: "frictional_contact.link",
                index: fc.link,
                limit: nlink,
            });
        }
        check_vec3_finite("frictional_contact.point_local", fc.point_local)?;
        check_vec3_finite("frictional_contact.normal_world", fc.normal_world)?;
        if !fc.plane_offset.is_finite() {
            return Err(DerivativeError::InvalidParameter {
                field: "frictional_contact.plane_offset",
                value: fc.plane_offset,
            });
        }
        if !fc.margin.is_finite() || fc.margin < 0.0 {
            return Err(DerivativeError::InvalidParameter {
                field: "frictional_contact.margin",
                value: fc.margin,
            });
        }
        if !fc.impratio.is_finite() || fc.impratio <= 0.0 {
            return Err(DerivativeError::InvalidParameter {
                field: "frictional_contact.impratio",
                value: fc.impratio,
            });
        }
        if !fc.adhesion.is_finite() || fc.adhesion < 0.0 {
            return Err(DerivativeError::InvalidParameter {
                field: "frictional_contact.adhesion",
                value: fc.adhesion,
            });
        }
        check_slice_finite("frictional_contact.friction", &fc.friction)?;
        let n_len = det::sqrt(fc.normal_world.dot(fc.normal_world));
        if !n_len.is_finite() || n_len <= MIN_DENOMINATOR {
            return Err(DerivativeError::InvalidParameter {
                field: "frictional_contact.normal_world.norm",
                value: n_len,
            });
        }
        let n_hat = fc.normal_world.scale(1.0 / n_len);
        let p_world = ws.com_ws.xpos()[fc.link]
            + ws.com_ws.world_rot()[fc.link].apply(fc.point_local);
        let dist = n_hat.dot(p_world) - fc.plane_offset;
        if dist >= fc.margin {
            continue;
        }
        let rs = compute_refsafe_factor(RefsafeInput {
            timestep: h,
            stiffness_k: fc.stiffness,
            damping_b: fc.damping,
            impedance: fc.impedance,
            timeconst: fc.timeconst,
            resistance_r: fc.resistance,
            min_resistance: fc.min_resistance,
            is_unilateral: true,
            refsafe_enabled: config.refsafe_enabled,
        })?;
        if !rs.resistance_eff.is_finite() || rs.resistance_eff <= 0.0 {
            return Err(DerivativeError::InvalidParameter {
                field: "frictional_contact.resistance_eff",
                value: rs.resistance_eff,
            });
        }
        let t1 = ortho_unit_tangent(n_hat);
        let t2 = n_hat.cross(t1);
        let d_dim = fc.dim.dim();
        let mut jac = vec![0.0_f64; d_dim * nv];
        let lin_dirs = [n_hat, t1, t2];
        let lin_rows = d_dim.min(3);
        let mut last_nnz = 0usize;
        for row_k in 0..lin_rows {
            last_nnz = com_contact_direction_row_into(
                &ws.com_ws,
                fc.link,
                fc.point_local,
                lin_dirs[row_k],
                &mut ws.con_tmp_dofs,
                &mut ws.con_tmp_vals,
            )?;
            let row_off = row_k * nv;
            for (&dof, &val) in ws.con_tmp_dofs[..last_nnz]
                .iter()
                .zip(ws.con_tmp_vals[..last_nnz].iter())
            {
                jac[row_off + dof] = val;
            }
        }
        if d_dim >= 4 {
            let ang_dirs = [n_hat, t1, t2];
            let cdof = ws.com_ws.cdof();
            for row_k in 3..d_dim {
                let dir = ang_dirs[row_k - 3];
                let row_off = row_k * nv;
                for &dof in &ws.con_tmp_dofs[..last_nnz] {
                    let axis = cdof[dof];
                    jac[row_off + dof] = axis[0] * dir.x + axis[1] * dir.y + axis[2] * dir.z;
                }
            }
        }
        let contact_slot = ws.sensor_contacts.len();
        ws.sensor_contacts.push(SensorContact {
            contact_id: fc.contact_id,
            geom_a: None,
            geom_b: None,
            body_a: None,
            body_b: Some(fc.link),
            pos_world: [p_world.x, p_world.y, p_world.z],
            normal_world: [n_hat.x, n_hat.y, n_hat.z],
            tangent1_world: [t1.x, t1.y, t1.z],
            dist,
            force_local: [0.0_f64; 3],
            torque_local: [0.0_f64; 3],
            linvel_world: None,
            angvel_world: None,
            active: true,
        });
        ws.fric_meta.push(CachedFrictionalContact {
            dim: fc.dim,
            encoding: fc.encoding,
            friction: fc.friction,
            normal_compliance: rs.resistance_eff,
            impratio: fc.impratio,
            adhesion: fc.adhesion,
            base_aref_normal: -rs.stiffness_eff * (dist - fc.margin),
            vel_damping: rs.damping_eff,
            jacobian: jac,
            contact_slot,
        });
    }

    let nc = ws.con_meta.len();
    ws.cached_num_constraints = nc;

    // 7. Identify decoupled standalone Free subtrees (effective-metric integrators only:
    //    awake, unconstrained, no multi-DoF implicit actuator coupling).
    ws.efm_diag_total.copy_from_slice(&ws.efm_diag_passive);
    ws.free_dof_decoupled.fill(false);
    for (slot, subtree) in ws.free_subtrees.iter().enumerate() {
        let awake = config.tree_awake.is_none_or(|flags| flags[subtree.tree_id]);
        let adr = subtree.dof_adr;
        let end = adr + 6;
        let mut decoupled = uses_eff_metric && awake;
        if decoupled {
            for (idx, act) in config.actuators.iter().enumerate() {
                let w = h * act.implicit_kd.max(0.0) + hh * ws.act_implicit_kp_pos[idx];
                if w == 0.0 || ws.act_row_len[idx] <= 1 {
                    continue;
                }
                let s = ws.act_row_start[idx];
                let e = s + ws.act_row_len[idx];
                for &d in &ws.act_dof_indices[s..e] {
                    if d >= adr && d < end {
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
            for meta in &ws.con_meta {
                let s = meta.row_start;
                let e = s + meta.row_len;
                for (&d, &jv) in ws.con_dof_indices[s..e].iter().zip(&ws.con_jacobian[s..e]) {
                    if d >= adr && d < end && jv != 0.0 {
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
            for fc in &ws.fric_meta {
                let d_dim = fc.dim.dim();
                'fc_chk: for row_k in 0..d_dim {
                    let row_off = row_k * nv;
                    for d in adr..end {
                        if fc.jacobian[row_off + d] != 0.0 {
                            decoupled = false;
                            break 'fc_chk;
                        }
                    }
                }
                if !decoupled {
                    break;
                }
            }
        }
        ws.free_decoupled[slot] = decoupled;
        if decoupled {
            for d in adr..end {
                ws.free_dof_decoupled[d] = true;
            }
        }
    }

    // 8. Assemble & factor metric ONCE per position stage.
    ws.euler_damp_cached_pos = false;
    ws.implicit_full_factored_vel = false;
    ws.unsym_uses_dense = false;
    if !uses_eff_metric {
        // ExplicitLieMidpoint (Euler) and ImplicitFull solve constraints in raw M and
        // need M^{-1} in INVDISCRETE; factor raw_mass ONCE in Position stage.
        ws.raw_mass_factor.factor_into(&ws.raw_mass)?;
        ws.cached_backend = FactorBackend::TreeSparseLdlt;
        if config.integrator == ArticulatedIntegrator::ExplicitLieMidpoint {
            ws.metric_sparse
                .values_mut()
                .copy_from_slice(ws.raw_mass.values());
            if config.enable_euler_damp {
                let row_adr = ws.pattern.row_adr();
                let row_nnz = ws.pattern.row_nnz();
                let vals = ws.metric_sparse.values_mut();
                for i in 0..nv {
                    let diag = row_adr[i] + row_nnz[i] - 1;
                    vals[diag] += ws.efm_diag_passive[i];
                }
            }
            if !config.enable_euler_damp || !euler_damp_depends_on_vel(model, config.actuators) {
                if for_forward {
                    ws.metric_factor.factor_into(&ws.metric_sparse)?;
                    ws.last_step_factorizations += 1;
                    ws.total_factorizations += 1;
                }
                ws.euler_damp_cached_pos = true;
            }
        }
    } else {
        let mut needs_dense = false;
        for (idx, act) in config.actuators.iter().enumerate() {
            let w = h * act.implicit_kd.max(0.0) + hh * ws.act_implicit_kp_pos[idx];
            if w == 0.0 {
                continue;
            }
            let s = ws.act_row_start[idx];
            let len = ws.act_row_len[idx];
            if len == 1 {
                let d = ws.act_dof_indices[s];
                let g = ws.act_jacobian[s];
                ws.efm_diag_total[d] += w * g * g;
                continue;
            }
            let idxs = &ws.act_dof_indices[s..s + len];
            for a in 0..len {
                for b in 0..=a {
                    let r = idxs[a].max(idxs[b]);
                    let c = idxs[a].min(idxs[b]);
                    if find_lower_csr_slot(&ws.pattern, r, c).is_none() {
                        needs_dense = true;
                    }
                }
            }
        }

        if !needs_dense {
            ws.metric_sparse
                .values_mut()
                .copy_from_slice(ws.raw_mass.values());
            let row_adr = ws.pattern.row_adr();
            let row_nnz = ws.pattern.row_nnz();
            let vals = ws.metric_sparse.values_mut();
            for i in 0..nv {
                if !ws.free_dof_decoupled[i] {
                    let diag = row_adr[i] + row_nnz[i] - 1;
                    vals[diag] += ws.efm_diag_total[i];
                }
            }
            for (idx, act) in config.actuators.iter().enumerate() {
                let len = ws.act_row_len[idx];
                if len <= 1 {
                    continue;
                }
                let w = h * act.implicit_kd.max(0.0) + hh * ws.act_implicit_kp_pos[idx];
                if w == 0.0 {
                    continue;
                }
                let s = ws.act_row_start[idx];
                let idxs = &ws.act_dof_indices[s..s + len];
                let jvals = &ws.act_jacobian[s..s + len];
                for a in 0..len {
                    for b in 0..=a {
                        let r = idxs[a].max(idxs[b]);
                        let c = idxs[a].min(idxs[b]);
                        let slot = find_lower_csr_slot(&ws.pattern, r, c)
                            .unwrap_or_else(|| unreachable!());
                        let contrib = if r == c && a != b {
                            2.0 * w * jvals[a] * jvals[b]
                        } else {
                            w * jvals[a] * jvals[b]
                        };
                        vals[slot] += contrib;
                    }
                }
            }
            if for_forward {
                ws.metric_factor.factor_into(&ws.metric_sparse)?;
                ws.last_step_factorizations += 1;
                ws.total_factorizations += 1;
            }
            ws.cached_backend = FactorBackend::TreeSparseLdlt;
        } else {
            if !ws.enable_dense_fallback {
                return Err(DerivativeError::CapacityExceeded {
                    field: "dense_metric",
                    required: nv * nv,
                    capacity: 0,
                });
            }
            ws.dense_metric.fill(0.0);
            let row_adr = ws.pattern.row_adr();
            let row_nnz = ws.pattern.row_nnz();
            let col_ind = ws.pattern.col_ind();
            let m_vals = ws.raw_mass.values();
            for r in 0..nv {
                let start = row_adr[r];
                let end = start + row_nnz[r];
                for slot in start..end {
                    let c = col_ind[slot];
                    let v = m_vals[slot];
                    ws.dense_metric[r * nv + c] = v;
                    ws.dense_metric[c * nv + r] = v;
                }
                if !ws.free_dof_decoupled[r] {
                    ws.dense_metric[r * nv + r] += ws.efm_diag_total[r];
                }
            }
            for (idx, act) in config.actuators.iter().enumerate() {
                let len = ws.act_row_len[idx];
                if len <= 1 {
                    continue;
                }
                let w = h * act.implicit_kd.max(0.0) + hh * ws.act_implicit_kp_pos[idx];
                if w == 0.0 {
                    continue;
                }
                let s = ws.act_row_start[idx];
                let idxs = &ws.act_dof_indices[s..s + len];
                let jvals = &ws.act_jacobian[s..s + len];
                for a in 0..len {
                    for b in 0..len {
                        ws.dense_metric[idxs[a] * nv + idxs[b]] += w * jvals[a] * jvals[b];
                    }
                }
            }
            if for_forward {
                factor_dense_cholesky(nv, &ws.dense_metric, &mut ws.dense_chol)?;
                ws.last_step_factorizations += 1;
                ws.total_factorizations += 1;
            }
            ws.cached_backend = FactorBackend::DenseCholesky;
        }
    }

    // 9. Precompute Delassus matrix A = J M_con^{-1} J^T + diag(R_eff) ONCE per position stage (scalar box-QP path only).
    if for_forward && nc > 0 && ws.fric_meta.is_empty() {
        for r in 0..nc {
            let meta = ws.con_meta[r];
            let s = meta.row_start;
            let e = s + meta.row_len;
            ws.dual_rhs_col.fill(0.0);
            for (&d, &jv) in ws.con_dof_indices[s..e].iter().zip(&ws.con_jacobian[s..e]) {
                ws.dual_rhs_col[d] += jv;
            }
            let mut col_out = core::mem::take(&mut ws.dual_w_cols);
            let res = if uses_eff_metric {
                ws.solve_symmetric(&ws.dual_rhs_col, &mut col_out[r * nv..(r + 1) * nv])
            } else {
                ws.raw_mass_factor
                    .solve_into(&ws.dual_rhs_col, &mut col_out[r * nv..(r + 1) * nv])
                    .map_err(DerivativeError::from)
            };
            ws.dual_w_cols = col_out;
            res?;
        }
        for i in 0..nc {
            let mi = ws.con_meta[i];
            let si = mi.row_start;
            let ei = si + mi.row_len;
            let idxs_i = &ws.con_dof_indices[si..ei];
            let vals_i = &ws.con_jacobian[si..ei];
            for j in 0..=i {
                let w_j = &ws.dual_w_cols[j * nv..(j + 1) * nv];
                let entry = sparse_dot(idxs_i, vals_i, w_j);
                ws.dual_a[i * nc + j] = entry;
                ws.dual_a[j * nc + i] = entry;
            }
            ws.dual_a[i * nc + i] += mi.r_eff;
        }
    }

    // 10. Evaluate Position-stage robotics sensors (`SensorStage::Pos`).
    ws.sensor_cache.begin_step();
    if !skip_sensors && let Some(suite) = config.sensors {
        let mut s_in = SensorInputs::minimal(
            state.time,
            config.base,
            &state.qpos,
            &state.qvel,
            &ws.qacc,
            config.gravity_world,
            &ws.kinematics,
        );
        s_in.magnetic_world = suite.magnetic_world;
        s_in.xfrc_applied_body = &ws.xfrc_body_scratch;
        s_in.contacts = &ws.sensor_contacts;
        s_in.actuator_pos = &ws.act_pos[..config.actuators.len()];
        let _ = evaluate_stage(
            model,
            suite.scene,
            &s_in,
            suite.bindings,
            SensorStage::Pos,
            &mut ws.sensor_cache,
            &mut ws.sensordata[..sensor_dim],
        )?;
    }

    ws.pos_ready = true;
    ws.pos_factored = for_forward;
    ws.cached_timestep = h;
    ws.cached_integrator = config.integrator;
    ws.cached_enable_euler_damp = config.enable_euler_damp;
    ws.cached_num_actuators = config.actuators.len();
    ws.cached_has_sensors = !skip_sensors;
    ws.cached_sensor_dim = sensor_dim;
    Ok(())
}

fn fill_dense_from_lower_sparse(
    nv: usize,
    pattern: &TreeSparsityPattern,
    mat: &TreeSparseMatrix,
    out_dense: &mut Vec<f64>,
) {
    out_dense.resize(nv * nv, 0.0);
    out_dense.fill(0.0);
    let row_adr = pattern.row_adr();
    let row_nnz = pattern.row_nnz();
    let col_ind = pattern.col_ind();
    let vals = mat.values();
    for r in 0..nv {
        let s = row_adr[r];
        let e = s + row_nnz[r];
        for slot in s..e {
            let c = col_ind[slot];
            let v = vals[slot];
            out_dense[r * nv + c] = v;
            out_dense[c * nv + r] = v;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn assemble_implicit_full_metric(
    model: &ArticulatedModel,
    qvel: &[f64],
    actuators: &[StepActuator],
    act_vel_derivs: &[f64],
    h: f64,
    tree_awake: Option<&[bool]>,
    for_forward: bool,
    ws: &mut StepSkipWorkspace,
) -> Result<(), DerivativeError> {
    let nv = ws.nv;
    ws.qderiv_sparse.clear();
    accumulate_rne_vel_from_com(
        model,
        qvel,
        tree_awake,
        -1.0,
        &ws.com_ws,
        &mut ws.smooth_vel_ws,
        &mut ws.qderiv_sparse,
    )?;
    // Subtract odd-polynomial joint damping derivative on the diagonal.
    for d in 0..nv {
        if let Some(flags) = tree_awake
            && !flags[ws.vel_jac_pattern.dof_tree[d]]
        {
            continue;
        }
        let d0 = ws.dof_d0[d];
        let dp = ws.dof_dpoly[d];
        if d0 != 0.0 || dp[0] != 0.0 || dp[1] != 0.0 {
            let slot = ws.vel_jac_pattern.diag_pos[d];
            ws.qderiv_sparse.values[slot] -= odd_poly_damping_derivative(d0, dp, qvel[d]);
        }
    }

    // Determine whether all nonzero actuator velocity-derivative outer products fit in tree-sparse LU.
    let mut needs_dense = false;
    for (idx, &df_dv) in act_vel_derivs.iter().enumerate().take(actuators.len()) {
        if df_dv == 0.0 {
            continue;
        }
        let s = ws.act_row_start[idx];
        let len = ws.act_row_len[idx];
        let idxs = &ws.act_dof_indices[s..s + len];
        for &r in idxs {
            for &c in idxs {
                if ws.unsym_pattern.find_slot(r, c).is_none() {
                    needs_dense = true;
                }
            }
        }
    }

    if !needs_dense {
        ws.unsym_metric.set_from_symmetric(&ws.raw_mass)?;
        ws.unsym_metric.add_scaled_csr(
            -h,
            ws.vel_jac_pattern.row_adr(),
            ws.vel_jac_pattern.row_nnz(),
            ws.vel_jac_pattern.col_ind(),
            ws.qderiv_sparse.values(),
        )?;
        for (idx, &df_dv) in act_vel_derivs.iter().enumerate().take(actuators.len()) {
            if df_dv == 0.0 {
                continue;
            }
            let s = ws.act_row_start[idx];
            let len = ws.act_row_len[idx];
            let idxs = &ws.act_dof_indices[s..s + len];
            let jvals = &ws.act_jacobian[s..s + len];
            let scale = -h * df_dv;
            for a in 0..len {
                for b in 0..len {
                    ws.unsym_metric
                        .add_entry(idxs[a], idxs[b], scale * jvals[a] * jvals[b])?;
                }
            }
        }
        if for_forward {
            ws.unsym_factor.factor_into(&ws.unsym_metric)?;
            ws.last_step_factorizations += 1;
            ws.total_factorizations += 1;
        }
        ws.unsym_uses_dense = false;
    } else {
        if !ws.enable_dense_fallback {
            return Err(DerivativeError::CapacityExceeded {
                field: "dense_unsym",
                required: nv * nv,
                capacity: 0,
            });
        }
        fill_dense_from_lower_sparse(nv, &ws.pattern, &ws.raw_mass, &mut ws.dense_unsym);
        let qd_adr = ws.vel_jac_pattern.row_adr();
        let qd_nnz = ws.vel_jac_pattern.row_nnz();
        let qd_col = ws.vel_jac_pattern.col_ind();
        let qd_val = ws.qderiv_sparse.values();
        for r in 0..nv {
            let s = qd_adr[r];
            let e = s + qd_nnz[r];
            for slot in s..e {
                ws.dense_unsym[r * nv + qd_col[slot]] -= h * qd_val[slot];
            }
        }
        for (idx, &df_dv) in act_vel_derivs.iter().enumerate().take(actuators.len()) {
            if df_dv == 0.0 {
                continue;
            }
            let s = ws.act_row_start[idx];
            let len = ws.act_row_len[idx];
            let idxs = &ws.act_dof_indices[s..s + len];
            let jvals = &ws.act_jacobian[s..s + len];
            let scale = -h * df_dv;
            for a in 0..len {
                for b in 0..len {
                    ws.dense_unsym[idxs[a] * nv + idxs[b]] += scale * jvals[a] * jvals[b];
                }
            }
        }
        if for_forward {
            ws.dense_unsym_lu.resize(nv * nv, 0.0);
            ws.dense_unsym_piv.resize(nv, 0);
            factor_dense_lu_n(nv, &ws.dense_unsym, &mut ws.dense_unsym_lu, &mut ws.dense_unsym_piv)?;
            ws.last_step_factorizations += 1;
            ws.total_factorizations += 1;
        }
        ws.unsym_uses_dense = true;
    }
    Ok(())
}

fn rebuild_frictional_primal_rows(nv: usize, qvel: &[f64], ws: &mut StepSkipWorkspace) {
    ws.fric_primal_eqs.clear();
    ws.fric_primal_fls.clear();
    ws.fric_primal_contacts.clear();
    if ws.fric_meta.is_empty() {
        return;
    }
    // Convert active scalar constraints (`contact_planes` + `static_constraints`) into primal rows.
    let nc = ws.cached_num_constraints;
    for i in 0..nc {
        let meta = ws.con_meta[i];
        let s = meta.row_start;
        let e = s + meta.row_len;
        let mut dense_j = vec![0.0_f64; nv];
        for (&d, &jv) in ws.con_dof_indices[s..e].iter().zip(&ws.con_jacobian[s..e]) {
            dense_j[d] += jv;
        }
        let aref = ws.con_aref[i];
        if meta.force_lower.is_infinite()
            && meta.force_lower.is_sign_negative()
            && meta.force_upper.is_infinite()
            && meta.force_upper.is_sign_positive()
        {
            ws.fric_primal_eqs.push(EqualityRow {
                jacobian: dense_j,
                aref,
                compliance: meta.r_eff,
            });
        } else if meta.force_lower == 0.0
            && meta.force_upper.is_infinite()
            && meta.force_upper.is_sign_positive()
        {
            ws.fric_primal_contacts.push(PrimalContact {
                dim: ContactDim::Normal1,
                encoding: ConeEncoding::Elliptic,
                friction: [0.0; 5],
                normal_compliance: meta.r_eff,
                impratio: 1.0,
                jacobian: dense_j,
                aref: [aref, 0.0, 0.0, 0.0, 0.0, 0.0],
                adhesion: 0.0,
            });
        } else if meta.force_lower.is_finite()
            && meta.force_upper.is_finite()
            && (meta.force_lower + meta.force_upper).abs() <= 1.0e-12 * meta.force_upper.abs().max(1.0)
            && meta.force_upper >= 0.0
        {
            ws.fric_primal_fls.push(FrictionLossRow {
                jacobian: dense_j,
                aref,
                compliance: meta.r_eff,
                limit: meta.force_upper,
            });
        } else {
            ws.fric_primal_contacts.push(PrimalContact {
                dim: ContactDim::Normal1,
                encoding: ConeEncoding::Elliptic,
                friction: [0.0; 5],
                normal_compliance: meta.r_eff,
                impratio: 1.0,
                jacobian: dense_j,
                aref: [aref, 0.0, 0.0, 0.0, 0.0, 0.0],
                adhesion: 0.0,
            });
        }
    }
    // Append every active frictional contact with velocity-damped aref[0..d].
    for fc in &ws.fric_meta {
        let d_dim = fc.dim.dim();
        let mut aref = [0.0_f64; 6];
        for row_k in 0..d_dim {
            let row_slice = &fc.jacobian[(row_k * nv)..((row_k + 1) * nv)];
            let mut jv = 0.0_f64;
            for c in 0..nv {
                jv += row_slice[c] * qvel[c];
            }
            aref[row_k] = if row_k == 0 {
                fc.base_aref_normal - fc.vel_damping * jv
            } else {
                -fc.vel_damping * jv
            };
        }
        ws.fric_primal_contacts.push(PrimalContact {
            dim: fc.dim,
            encoding: fc.encoding,
            friction: fc.friction,
            normal_compliance: fc.normal_compliance,
            impratio: fc.impratio,
            jacobian: fc.jacobian.clone(),
            aref,
            adhesion: fc.adhesion,
        });
    }
}

#[allow(clippy::too_many_lines)]
fn run_velocity_stage(
    model: &ArticulatedModel,
    state: &StepSkipState,
    config: &StepSkipConfig<'_>,
    skip_sensors: bool,
    sensor_dim: usize,
    for_forward: bool,
    ws: &mut StepSkipWorkspace,
) -> Result<(), DerivativeError> {
    let nv = ws.nv;
    let h = config.timestep;

    // 1. Shared-frame spatial velocities & RNEA Coriolis/gravity bias.
    com_vel_into(model, config.base, &state.qvel, &mut ws.com_ws)?;
    let _ = com_rne_into(
        model,
        config.base,
        &state.qvel,
        None,
        config.gravity_world,
        None,
        &mut ws.com_ws,
        &mut ws.qfrc_bias,
    )?;

    if !skip_sensors && config.sensors.is_some() {
        sync_body_twist_from_com(&ws.link_root, &ws.com_ws, &mut ws.kinematics.body_twist);
    }

    // 2. Odd-polynomial passive joint damping & stiffness shift `efm_c = -h K_passive+ v`.
    for i in 0..nv {
        let v = state.qvel[i];
        let d0 = ws.dof_d0[i];
        let dp = ws.dof_dpoly[i];
        let damp = if d0 != 0.0 || dp[0] != 0.0 || dp[1] != 0.0 {
            -v * odd_poly_damping_coeff(d0, dp, v)
        } else {
            0.0
        };
        ws.qfrc_damper[i] = damp;
        ws.qfrc_passive[i] = ws.qfrc_spring[i] + damp + ws.qfrc_gravcomp_passive[i];
        ws.efm_c[i] = -ws.efm_ck[i] * v;
    }

    // 3. Actuator transmission velocities & implicit actuation stiffness shift `efm_ca = -h K_act+ v`.
    ws.efm_ca.fill(0.0);
    let nact = config.actuators.len();
    for idx in 0..nact {
        let s = ws.act_row_start[idx];
        let e = s + ws.act_row_len[idx];
        let idxs = &ws.act_dof_indices[s..e];
        let vals = &ws.act_jacobian[s..e];
        let vel = sparse_dot(idxs, vals, &state.qvel);
        ws.act_vel[idx] = vel;
        let kp_pos = ws.act_implicit_kp_pos[idx];
        if kp_pos > 0.0 {
            let shift = -h * kp_pos * vel;
            for (&d, &jv) in idxs.iter().zip(vals) {
                ws.efm_ca[d] += jv * shift;
            }
        }
    }

    // 4. Velocity-dependent constraint reference acceleration `aref = base_aref - b * (J · v)`.
    let nc = ws.cached_num_constraints;
    for i in 0..nc {
        let meta = ws.con_meta[i];
        let aref = if meta.vel_damping != 0.0 {
            let s = meta.row_start;
            let e = s + meta.row_len;
            let jv = sparse_dot(
                &ws.con_dof_indices[s..e],
                &ws.con_jacobian[s..e],
                &state.qvel,
            );
            meta.base_aref - meta.vel_damping * jv
        } else {
            meta.base_aref
        };
        ws.con_aref[i] = aref;
    }
    rebuild_frictional_primal_rows(nv, &state.qvel, ws);

    // 4b. Integrator-specific velocity-stage metric updates (`Euler` polynomial damping
    //     with MuJoCo 2c88b56 `skipfactor`, and `ImplicitFull` unsymmetric `qLU = M - h qDeriv`).
    match config.integrator {
        ArticulatedIntegrator::ExplicitLieMidpoint => {
            if config.enable_euler_damp && !ws.euler_damp_cached_pos {
                ws.metric_sparse
                    .values_mut()
                    .copy_from_slice(ws.raw_mass.values());
                let row_adr = ws.pattern.row_adr();
                let row_nnz = ws.pattern.row_nnz();
                let vals = ws.metric_sparse.values_mut();
                for i in 0..nv {
                    let b_deriv =
                        odd_poly_damping_derivative(ws.dof_d0[i], ws.dof_dpoly[i], state.qvel[i])
                            .max(0.0);
                    let diag = row_adr[i] + row_nnz[i] - 1;
                    vals[diag] += h * b_deriv;
                }
                if for_forward {
                    ws.metric_factor.factor_into(&ws.metric_sparse)?;
                    ws.last_step_factorizations += 1;
                    ws.total_factorizations += 1;
                }
            }
        }
        ArticulatedIntegrator::ImplicitFull => {
            if !has_ctrl_dependent_act_vel_deriv(config.actuators) {
                let mut act_vd = core::mem::take(&mut ws.act_vel_deriv_scratch);
                act_vd.resize(nact, 0.0);
                for (idx, act) in config.actuators.iter().enumerate() {
                    act_vd[idx] = act.bias_prm[2];
                }
                let res = assemble_implicit_full_metric(
                    model,
                    &state.qvel,
                    config.actuators,
                    &act_vd,
                    h,
                    config.tree_awake,
                    for_forward,
                    ws,
                );
                ws.act_vel_deriv_scratch = act_vd;
                res?;
                ws.implicit_full_factored_vel = true;
            } else {
                ws.implicit_full_factored_vel = false;
            }
        }
        ArticulatedIntegrator::DiscreteMetric
        | ArticulatedIntegrator::ImplicitFast
        | ArticulatedIntegrator::Rkmk4 => {}
    }

    // 5. Factor local 6×6 unsymmetric gyroscopic `Mhat` for decoupled standalone Free subtrees.
    for (slot, subtree) in ws.free_subtrees.iter().enumerate() {
        if !ws.free_decoupled[slot] {
            continue;
        }
        let qa = subtree.qpos_adr;
        let va = subtree.dof_adr;
        let rot = So3::try_from_quat(Quat {
            w: state.qpos[qa + 3],
            x: state.qpos[qa + 4],
            y: state.qpos[qa + 5],
            z: state.qpos[qa + 6],
        })
        .map_err(ArticulatedError::from)?;
        let omega_body = Vec3::new(state.qvel[va + 3], state.qvel[va + 4], state.qvel[va + 5]);
        let bias_jac = free_bias_vel_jacobian_6x6(subtree, rot.matrix(), omega_body);
        let mut m_block = [0.0_f64; 36];
        for r in 0..6 {
            for c in 0..6 {
                m_block[6 * r + c] = ws.raw_mass.entry(va + r, va + c);
            }
        }
        let d_block: [f64; 6] = core::array::from_fn(|r| ws.efm_diag_total[va + r]);
        let mut mhat = free_body_mhat_6x6(&m_block, &d_block, &bias_jac, h);
        ws.free_mhat_raw[slot] = mhat;
        if for_forward {
            let mut piv = [0usize; 6];
            if let Err(row) = factor_lu_6x6(&mut mhat, &mut piv) {
                return Err(DerivativeError::DiscreteMetric(
                    DiscreteMetricError::SingularGyroBlock {
                        link: subtree.root_link,
                        dof_start: va,
                        row,
                    },
                ));
            }
            ws.free_mhat_lu[slot] = mhat;
            ws.free_mhat_piv[slot] = piv;
        }
    }

    // 6. Evaluate Velocity-stage robotics sensors (`SensorStage::Vel`), keeping `flg_subtree_com` warm.
    ws.sensor_cache.flg_subtree_vel = false;
    ws.sensor_cache.flg_rnepost = false;
    if !skip_sensors && let Some(suite) = config.sensors {
        let mut s_in = SensorInputs::minimal(
            state.time,
            config.base,
            &state.qpos,
            &state.qvel,
            &ws.qacc,
            config.gravity_world,
            &ws.kinematics,
        );
        s_in.magnetic_world = suite.magnetic_world;
        s_in.xfrc_applied_body = &ws.xfrc_body_scratch;
        s_in.contacts = &ws.sensor_contacts;
        s_in.actuator_pos = &ws.act_pos[..nact];
        s_in.actuator_vel = &ws.act_vel[..nact];
        let _ = evaluate_stage(
            model,
            suite.scene,
            &s_in,
            suite.bindings,
            SensorStage::Vel,
            &mut ws.sensor_cache,
            &mut ws.sensordata[..sensor_dim],
        )?;
    }

    ws.vel_ready = true;
    ws.vel_factored = for_forward;
    Ok(())
}

/// Advance `state` by one step of size `config.timestep`, skipping stages specified
/// by `skip_stage` (matching MuJoCo `mj_stepSkip`).
///
/// Reuses cached position-stage outputs on [`StepStage::Position`] and additionally
/// reuses cached velocity-stage outputs on [`StepStage::Velocity`]. When `skip_sensors`
/// is `true`, no sensor stage is evaluated.
///
/// # Errors
/// Refuses invalid inputs, missing prerequisite stages on `Position`/`Velocity` skips,
/// singular mass/metric/gyro blocks, or non-convergent box-QP constraints.
#[allow(clippy::too_many_lines)]
pub fn step_skip(
    model: &ArticulatedModel,
    state: &mut StepSkipState,
    config: &StepSkipConfig<'_>,
    skip_stage: StepStage,
    skip_sensors: bool,
    ws: &mut StepSkipWorkspace,
) -> Result<StepSkipReceipt, DerivativeError> {
    let sensor_dim =
        validate_config_and_state(model, state, config, ws, skip_stage, skip_sensors, true)?;
    ws.last_step_factorizations = 0;

    match skip_stage {
        StepStage::None => {
            ws.pos_ready = false;
            ws.pos_factored = false;
            ws.vel_ready = false;
            ws.vel_factored = false;
            run_position_stage(model, state, config, skip_sensors, sensor_dim, true, ws)?;
            run_velocity_stage(model, state, config, skip_sensors, sensor_dim, true, ws)?;
        }
        StepStage::Position => {
            ws.vel_ready = false;
            ws.vel_factored = false;
            run_velocity_stage(model, state, config, skip_sensors, sensor_dim, true, ws)?;
        }
        StepStage::Velocity => {}
    }

    // --- Stage 3: Actuation, compliant constraint solve, Acc sensors, Integrate ---
    let nv = ws.nv;
    let h = config.timestep;
    let na = state.act.len();
    let nact = config.actuators.len();

    ws.act_next.resize(na, 0.0);
    ws.act_next.copy_from_slice(&state.act);
    ws.qfrc_act.copy_from_slice(&ws.qfrc_gravcomp_act);

    for (idx, act) in config.actuators.iter().enumerate() {
        let mut u = state.ctrl[act.ctrl_index];
        if let Some([lo, hi]) = act.ctrl_range {
            u = u.clamp(lo, hi);
        }
        let input = if let Some(ai) = act.act_index {
            let a_cur = match act.act_range {
                Some([lo, hi]) => state.act[ai].clamp(lo, hi),
                None => state.act[ai],
            };
            let a_raw = match act.act_dyn {
                StepActuatorDyn::EulerOrFilter => {
                    if act.act_tau_s > 0.0 {
                        a_cur + (h / act.act_tau_s) * (u - a_cur)
                    } else {
                        a_cur + h * u
                    }
                }
                StepActuatorDyn::FilterExact => {
                    let r = h / act.act_tau_s;
                    let alpha = if r < EXACT_FILTER_SPLIT {
                        -det::expm1(-r)
                    } else {
                        1.0 - det::exp(-r)
                    };
                    a_cur + alpha * (u - a_cur)
                }
            };
            let a_upd = match act.act_range {
                Some([lo, hi]) => a_raw.clamp(lo, hi),
                None => a_raw,
            };
            ws.act_next[ai] = a_upd;
            if act.act_early { a_upd } else { a_cur }
        } else {
            u
        };

        let len = ws.act_pos[idx];
        let vel = ws.act_vel[idx];
        let gain = act.gain_prm[0] + act.gain_prm[1] * len + act.gain_prm[2] * vel;
        let bias = act.bias_prm[0] + act.bias_prm[1] * len + act.bias_prm[2] * vel;
        let raw_f_act = gain * input + bias;
        let (f_act, force_saturated) = if let Some([lo, hi]) = act.force_range {
            if raw_f_act <= lo {
                (lo, true)
            } else if raw_f_act >= hi {
                (hi, true)
            } else {
                (raw_f_act, false)
            }
        } else {
            (raw_f_act, false)
        };
        ws.act_frc[idx] = f_act;
        if idx < ws.act_vel_deriv_scratch.len() {
            ws.act_vel_deriv_scratch[idx] = act.vel_deriv(input, force_saturated);
        }

        let s = ws.act_row_start[idx];
        let e = s + ws.act_row_len[idx];
        for (&d, &jv) in ws.act_dof_indices[s..e].iter().zip(&ws.act_jacobian[s..e]) {
            ws.qfrc_act[d] += jv * f_act;
        }
    }

    if config.integrator == ArticulatedIntegrator::ImplicitFull && !ws.implicit_full_factored_vel {
        let act_vd = core::mem::take(&mut ws.act_vel_deriv_scratch);
        let res = assemble_implicit_full_metric(
            model,
            &state.qvel,
            config.actuators,
            &act_vd,
            h,
            config.tree_awake,
            true,
            ws,
        );
        ws.act_vel_deriv_scratch = act_vd;
        res?;
    }

    for i in 0..nv {
        let smooth = state.qfrc_applied[i] + ws.qfrc_xfrc[i] + ws.qfrc_passive[i] + ws.qfrc_act[i]
            - ws.qfrc_bias[i];
        ws.rhs_eff[i] = smooth + ws.efm_c[i] + ws.efm_ca[i];
    }

    let uses_eff_metric = config.integrator.uses_effective_metric();
    let nc = ws.cached_num_constraints;
    let nfric = ws.fric_meta.len();
    let mut constraint_iterations = 0usize;
    let mut active_constraints = 0usize;
    let mut constraint_residual = 0.0_f64;

    ws.qfrc_constraint.fill(0.0);
    if nfric > 0 {
        // Full frictional cone solve (`condim 1/3/4/6`, elliptic or pyramidal) via `primal_proximal`.
        if uses_eff_metric {
            match ws.cached_backend {
                FactorBackend::TreeSparseLdlt => {
                    fill_dense_from_lower_sparse(
                        nv,
                        &ws.pattern,
                        &ws.metric_sparse,
                        &mut ws.fric_metric_dense,
                    );
                }
                FactorBackend::DenseCholesky => {
                    ws.fric_metric_dense.resize(nv * nv, 0.0);
                    ws.fric_metric_dense.copy_from_slice(&ws.dense_metric[..nv * nv]);
                }
                FactorBackend::None => {
                    return Err(DerivativeError::StagePrerequisiteMissing {
                        skip_stage,
                        required: "assembled effective metric",
                    });
                }
            }
        } else {
            fill_dense_from_lower_sparse(nv, &ws.pattern, &ws.raw_mass, &mut ws.fric_metric_dense);
        }
        let problem = PrimalProblem {
            nv,
            mass_matrix: &ws.fric_metric_dense[..nv * nv],
            metric_addition: None,
            qfrc_smooth: &ws.rhs_eff,
            initial_qacc: None,
            equalities: &ws.fric_primal_eqs,
            friction_loss: &ws.fric_primal_fls,
            contacts: &ws.fric_primal_contacts,
        };
        solve_primal_proximal_into(
            &problem,
            config.primal_solver_config,
            &mut ws.primal_ws,
            &mut ws.primal_sol,
        )?;
        constraint_iterations = ws.primal_sol.receipt.inner_iterations;
        constraint_residual = ws.primal_sol.receipt.final_scaled_gradient;
        active_constraints = ws
            .primal_sol
            .efc_state
            .iter()
            .filter(|&&st| st != ConstraintState::Satisfied)
            .count();
        ws.qfrc_constraint.copy_from_slice(&ws.primal_sol.qfrc_constraint);
        // Propagate solved 6D forces to `sensor_contacts`.
        let scalar_con_count = ws.fric_primal_contacts.len().saturating_sub(nfric);
        for (k, fc) in ws.fric_meta.iter().enumerate() {
            if let Some(cf) = ws.primal_sol.contact_forces.get(scalar_con_count + k) {
                ws.sensor_contacts[fc.contact_slot].force_local = [cf[0], cf[1], cf[2]];
                ws.sensor_contacts[fc.contact_slot].torque_local = [cf[3], cf[4], cf[5]];
            }
        }
        let mut scalar_idx = 0usize;
        for i in 0..nc {
            let meta = ws.con_meta[i];
            if let Some(c_slot) = meta.contact_slot {
                if let Some(cf) = ws.primal_sol.contact_forces.get(scalar_idx) {
                    ws.sensor_contacts[c_slot].force_local = [cf[0], 0.0, 0.0];
                }
                scalar_idx += 1;
            } else if !(meta.force_lower.is_infinite() && meta.force_upper.is_infinite())
                && !(meta.force_lower.is_finite()
                    && meta.force_upper.is_finite()
                    && (meta.force_lower + meta.force_upper).abs()
                        <= 1.0e-12 * meta.force_upper.abs().max(1.0)
                    && meta.force_upper >= 0.0)
            {
                scalar_idx += 1;
            }
        }
        if uses_eff_metric {
            ws.qacc.copy_from_slice(&ws.primal_sol.qacc);
        }
    } else if nc == 0 {
        if uses_eff_metric {
            let mut qacc_smooth = core::mem::take(&mut ws.qacc_smooth);
            let solve_res = ws.solve_symmetric(&ws.rhs_eff, &mut qacc_smooth);
            ws.qacc_smooth = qacc_smooth;
            solve_res?;
            ws.qacc.copy_from_slice(&ws.qacc_smooth);
        }
    } else {
        let mut qacc_smooth = core::mem::take(&mut ws.qacc_smooth);
        let solve_res = if uses_eff_metric {
            ws.solve_symmetric(&ws.rhs_eff, &mut qacc_smooth)
        } else {
            ws.raw_mass_factor
                .solve_into(&ws.rhs_eff, &mut qacc_smooth)
                .map_err(DerivativeError::from)
        };
        ws.qacc_smooth = qacc_smooth;
        solve_res?;

        for i in 0..nc {
            let meta = ws.con_meta[i];
            let s = meta.row_start;
            let e = s + meta.row_len;
            let ja0 = sparse_dot(
                &ws.con_dof_indices[s..e],
                &ws.con_jacobian[s..e],
                &ws.qacc_smooth,
            );
            ws.dual_b[i] = -(ja0 - ws.con_aref[i]);
        }
        constraint_iterations = solve_box_qp_spd(
            nc,
            &ws.dual_a[..nc * nc],
            &ws.dual_b[..nc],
            &ws.con_meta,
            config.constraint_tolerance,
            &mut ws.dual_force[..nc],
            &mut ws.dual_g[..nc],
            &mut ws.dual_lo[..nc],
            &mut ws.dual_hi[..nc],
            &mut ws.box_qp_ws,
        )?;

        for i in 0..nc {
            let f_i = ws.dual_force[i];
            let meta = ws.con_meta[i];
            if let Some(c_slot) = meta.contact_slot {
                ws.sensor_contacts[c_slot].force_local = [f_i, 0.0_f64, 0.0_f64];
            }
            if f_i != 0.0 {
                active_constraints += 1;
                let s = meta.row_start;
                let e = s + meta.row_len;
                for (&d, &jv) in ws.con_dof_indices[s..e].iter().zip(&ws.con_jacobian[s..e]) {
                    ws.qfrc_constraint[d] += jv * f_i;
                }
            }
        }

        for i in 0..nv {
            ws.total_rhs[i] = ws.rhs_eff[i] + ws.qfrc_constraint[i];
        }
        let mut qacc_con = core::mem::take(&mut ws.qacc_cont_scratch);
        let qacc_res = if uses_eff_metric {
            ws.solve_symmetric(&ws.total_rhs, &mut qacc_con)
        } else {
            ws.raw_mass_factor
                .solve_into(&ws.total_rhs, &mut qacc_con)
                .map_err(DerivativeError::from)
        };
        ws.qacc_cont_scratch = qacc_con;
        qacc_res?;

        let mut force_scale = 1.0_f64;
        for i in 0..nc {
            let meta = ws.con_meta[i];
            let s = meta.row_start;
            let e = s + meta.row_len;
            let jar = sparse_dot(
                &ws.con_dof_indices[s..e],
                &ws.con_jacobian[s..e],
                &ws.qacc_cont_scratch,
            ) - ws.con_aref[i];
            let f_eval = (-jar / meta.r_eff).clamp(meta.force_lower, meta.force_upper);
            force_scale = force_scale.max(ws.dual_force[i].abs()).max(f_eval.abs());
            constraint_residual = constraint_residual.max((ws.dual_force[i] - f_eval).abs());
        }
        let eff_tol = config.constraint_tolerance * force_scale;
        if !constraint_residual.is_finite() || constraint_residual > eff_tol {
            return Err(DerivativeError::ConstraintSolverDidNotConverge {
                residual: constraint_residual,
                tolerance: eff_tol,
                iterations: constraint_iterations,
            });
        }
        if uses_eff_metric {
            ws.qacc.copy_from_slice(&ws.qacc_cont_scratch);
        }
    }

    // Final discrete acceleration solve for `ExplicitLieMidpoint` (Euler) and `ImplicitFull`.
    if !uses_eff_metric {
        for i in 0..nv {
            ws.total_rhs[i] = ws.rhs_eff[i] + ws.qfrc_constraint[i];
        }
        let mut qacc = core::mem::take(&mut ws.qacc);
        let solve_res = match config.integrator {
            ArticulatedIntegrator::ExplicitLieMidpoint => {
                if config.enable_euler_damp {
                    ws.metric_factor
                        .solve_into(&ws.total_rhs, &mut qacc)
                        .map_err(DerivativeError::from)
                } else {
                    ws.raw_mass_factor
                        .solve_into(&ws.total_rhs, &mut qacc)
                        .map_err(DerivativeError::from)
                }
            }
            ArticulatedIntegrator::ImplicitFull => {
                if ws.unsym_uses_dense {
                    solve_dense_lu_n(
                        nv,
                        &ws.dense_unsym_lu,
                        &ws.dense_unsym_piv,
                        &ws.total_rhs,
                        &mut qacc,
                    );
                    Ok(())
                } else {
                    ws.unsym_factor
                        .solve_into(&ws.total_rhs, &mut qacc)
                        .map_err(DerivativeError::from)
                }
            }
            _ => unreachable!(),
        };
        ws.qacc = qacc;
        solve_res?;
    }

    // Overwrite decoupled standalone Free subtrees using cached local 6×6 LU factors.
    let mut gyro_patches_applied = 0usize;
    for (slot, subtree) in ws.free_subtrees.iter().enumerate() {
        if !ws.free_decoupled[slot] {
            continue;
        }
        let va = subtree.dof_adr;
        let rhs6: [f64; 6] = core::array::from_fn(|r| ws.rhs_eff[va + r]);
        let a6 = solve_lu_6x6(&ws.free_mhat_lu[slot], &ws.free_mhat_piv[slot], &rhs6);
        ws.qacc[va..va + 6].copy_from_slice(&a6);
        gyro_patches_applied += 1;
    }

    // Evaluate Acceleration-stage robotics sensors (`SensorStage::Acc`) at pre-integration state.
    ws.sensor_cache.flg_rnepost = false;
    if !skip_sensors && let Some(suite) = config.sensors {
        let mut s_in = SensorInputs::minimal(
            state.time,
            config.base,
            &state.qpos,
            &state.qvel,
            &ws.qacc,
            config.gravity_world,
            &ws.kinematics,
        );
        s_in.magnetic_world = suite.magnetic_world;
        s_in.xfrc_applied_body = &ws.xfrc_body_scratch;
        s_in.contacts = &ws.sensor_contacts;
        s_in.actuator_pos = &ws.act_pos[..nact];
        s_in.actuator_vel = &ws.act_vel[..nact];
        s_in.actuator_frc = &ws.act_frc[..nact];
        s_in.qfrc_actuator = &ws.qfrc_act;
        let _ = evaluate_stage(
            model,
            suite.scene,
            &s_in,
            suite.bindings,
            SensorStage::Acc,
            &mut ws.sensor_cache,
            &mut ws.sensordata[..sensor_dim],
        )?;
    }

    // Semi-implicit velocity kick and Lie-manifold configuration integration.
    for i in 0..nv {
        ws.qvel_next[i] = state.qvel[i] + h * ws.qacc[i];
    }
    check_slice_finite("step_skip.qvel_next", &ws.qvel_next)?;
    integrate_pos_into(model, &state.qpos, &ws.qvel_next, h, &mut ws.qpos_next)?;

    state.time += h;
    state.qvel.copy_from_slice(&ws.qvel_next);
    state.qpos.copy_from_slice(&ws.qpos_next);
    state.act.copy_from_slice(&ws.act_next);
    state.qacc_warmstart.copy_from_slice(&ws.qacc);

    Ok(StepSkipReceipt {
        skip_stage,
        sensors_skipped: skip_sensors,
        backend: ws.cached_backend,
        constraint_rows: nc + ws.fric_meta.iter().map(|f| f.dim.dim()).sum::<usize>(),
        active_constraints,
        constraint_iterations,
        constraint_residual,
        gyro_patches_applied,
    })
}

// ---------------------------------------------------------------------------
// `step_fd` & `transition_fd` (MuJoCo `mjd_stepFD` & `mjd_transitionFD`)
// ---------------------------------------------------------------------------

/// Stage-execution and boundary-clamp stencil counters collected during [`step_fd`] / [`transition_fd`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepFdTelemetry {
    /// Count of [`StepStage::None`] calls executed (base step + `qpos` columns, or all columns when unskipped).
    pub stage_none_calls: usize,
    /// Count of [`StepStage::Position`] calls executed (`qvel` columns when skipping).
    pub stage_pos_calls: usize,
    /// Count of [`StepStage::Velocity`] calls executed (`ctrl` and `act` columns when skipping).
    pub stage_vel_calls: usize,
    /// Control columns evaluated with centered differences.
    pub ctrl_centered: usize,
    /// Control columns switched to one-sided forward difference at `ctrl_min`.
    pub ctrl_forward_only: usize,
    /// Control columns switched to one-sided backward difference at `ctrl_max`.
    pub ctrl_backward_only: usize,
    /// Control columns zeroed because neither `u + eps` nor `u - eps` fit in `ctrl_range`.
    pub ctrl_clamped_zero: usize,
    /// Activation columns evaluated with centered differences.
    pub act_centered: usize,
    /// Activation columns switched to one-sided forward difference at `act_min`.
    pub act_forward_only: usize,
    /// Activation columns switched to one-sided backward difference at `act_max`.
    pub act_backward_only: usize,
    /// Activation columns zeroed because neither `a + eps` nor `a - eps` fit in `act_range`.
    pub act_clamped_zero: usize,
}

/// Output selection and numerical controls for [`step_fd`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct StepFdOptions {
    /// Perturbation step size `eps > 0` (default [`DEFAULT_FD_EPS`]).
    pub eps: f64,
    /// Use centered differences away from clamping boundaries (`true` default).
    pub centered: bool,
    /// Enable MuJoCo 3-stage skipping (`true` default; set `false` for unskipped oracle FD).
    pub skip_stages: bool,
    /// Skip all robotics sensor evaluations even if sensor Jacobians were requested.
    pub skip_sensors: bool,
    /// Compute `DyDq` (`nv × ndx`).
    pub dy_dq: bool,
    /// Compute `DyDv` (`nv × ndx`).
    pub dy_dv: bool,
    /// Compute `DyDa` (`na × ndx`).
    pub dy_da: bool,
    /// Compute `DyDu` (`nu × ndx`).
    pub dy_du: bool,
    /// Compute `DsDq` (`nv × ns`).
    pub ds_dq: bool,
    /// Compute `DsDv` (`nv × ns`).
    pub ds_dv: bool,
    /// Compute `DsDa` (`na × ns`).
    pub ds_da: bool,
    /// Compute `DsDu` (`nu × ns`).
    pub ds_du: bool,
    /// Optional explicit per-control clamping ranges (length `0` auto-intersects from `config.actuators`).
    pub ctrl_ranges: Vec<Option<[f64; 2]>>,
    /// Optional explicit per-activation clamping ranges (length `0` auto-intersects from `config.actuators`).
    pub act_ranges: Vec<Option<[f64; 2]>>,
}

impl Default for StepFdOptions {
    fn default() -> Self {
        Self {
            eps: DEFAULT_FD_EPS,
            centered: true,
            skip_stages: true,
            skip_sensors: false,
            dy_dq: true,
            dy_dv: true,
            dy_da: true,
            dy_du: true,
            ds_dq: false,
            ds_dv: false,
            ds_da: false,
            ds_du: false,
            ctrl_ranges: Vec::new(),
            act_ranges: Vec::new(),
        }
    }
}

/// Finite-differenced Jacobians returned by [`step_fd`] in MuJoCo's transposed
/// column-contiguous layout (`input_dim × output_dim`).
#[derive(Clone, Debug, PartialEq)]
pub struct StepFdResult {
    /// Tangent state dimension `ndx = 2 * nv + na`.
    pub ndx: usize,
    /// Velocity DoF count `nv`.
    pub nv: usize,
    /// Activation count `na`.
    pub na: usize,
    /// Control count `nu`.
    pub nu: usize,
    /// Flat sensor dimension `ns`.
    pub ns: usize,
    /// `∂x_next / ∂q` (`nv × ndx`, row `i` is column `i` of `A`).
    pub dy_dq: Option<Vec<f64>>,
    /// `∂x_next / ∂v` (`nv × ndx`, row `i` is column `nv + i` of `A`).
    pub dy_dv: Option<Vec<f64>>,
    /// `∂x_next / ∂a` (`na × ndx`, row `i` is column `2*nv + i` of `A`).
    pub dy_da: Option<Vec<f64>>,
    /// `∂x_next / ∂u` (`nu × ndx`, row `i` is column `i` of `B`).
    pub dy_du: Option<Vec<f64>>,
    /// `∂sensor / ∂q` (`nv × ns`, `DsDq`).
    pub ds_dq: Option<Vec<f64>>,
    /// `∂sensor / ∂v` (`nv × ns`, `DsDv`).
    pub ds_dv: Option<Vec<f64>>,
    /// `∂sensor / ∂a` (`na × ns`, `DsDa`).
    pub ds_da: Option<Vec<f64>>,
    /// `∂sensor / ∂u` (`nu × ns`, `DsDu`).
    pub ds_du: Option<Vec<f64>>,
    /// Stage-skip and boundary-clamp counters.
    pub telemetry: StepFdTelemetry,
}

/// Options for control-theory transition linearization [`transition_fd`]
/// (`dx_next = A dx + B du`, `ds = C dx + D du`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct TransitionFdOptions {
    /// Perturbation step size `eps > 0` (default [`DEFAULT_FD_EPS`]).
    pub eps: f64,
    /// Use centered differences away from clamping boundaries (`true` default).
    pub centered: bool,
    /// Enable MuJoCo 3-stage skipping (`true` default; set `false` for unskipped full-step FD).
    pub skip_stages: bool,
    /// Force skipping all robotics sensor evaluations (`false` default).
    pub skip_sensors: bool,
    /// Compute state-transition matrix `A` (`ndx × ndx`).
    pub compute_a: bool,
    /// Compute control-transition matrix `B` (`ndx × nu`).
    pub compute_b: bool,
    /// Compute state-observation sensor Jacobian `C = [DsDq | DsDv | DsDa]` (`ns × ndx`).
    pub compute_c: bool,
    /// Compute control-observation sensor Jacobian `D = DsDu` (`ns × nu`).
    pub compute_d: bool,
    /// Optional explicit per-control clamping ranges (empty auto-intersects from `config.actuators`).
    pub ctrl_ranges: Vec<Option<[f64; 2]>>,
    /// Optional explicit per-activation clamping ranges (empty auto-intersects from `config.actuators`).
    pub act_ranges: Vec<Option<[f64; 2]>>,
}

impl Default for TransitionFdOptions {
    fn default() -> Self {
        Self {
            eps: DEFAULT_FD_EPS,
            centered: true,
            skip_stages: true,
            skip_sensors: false,
            compute_a: true,
            compute_b: true,
            compute_c: false,
            compute_d: false,
            ctrl_ranges: Vec::new(),
            act_ranges: Vec::new(),
        }
    }
}

/// Row-major control-theory transition and sensor Jacobians returned by [`transition_fd`]:
/// `d(x_next) = A * dx + B * du`, `d(sensor) = C * dx + D * du`.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitionFdResult {
    /// Tangent state dimension `ndx = 2 * nv + na`.
    pub ndx: usize,
    /// Velocity DoF count `nv`.
    pub nv: usize,
    /// Activation count `na`.
    pub na: usize,
    /// Control count `nu`.
    pub nu: usize,
    /// Flat sensor dimension `ns`.
    pub ns: usize,
    /// State-transition Jacobian `A` (`ndx × ndx`, row-major).
    pub a: Option<Vec<f64>>,
    /// Control-transition Jacobian `B` (`ndx × nu`, row-major).
    pub b: Option<Vec<f64>>,
    /// State-observation Jacobian `C = [DsDq | DsDv | DsDa]` (`ns × ndx`, row-major).
    pub c: Option<Vec<f64>>,
    /// Control-observation Jacobian `D = DsDu` (`ns × nu`, row-major).
    pub d: Option<Vec<f64>>,
    /// Stage-skip and boundary-clamp counters.
    pub telemetry: StepFdTelemetry,
}

impl TransitionFdResult {
    /// Read `A[row, col] = ∂x_next[row] / ∂x[col]`.
    #[must_use]
    pub fn a_entry(&self, row: usize, col: usize) -> Option<f64> {
        self.a.as_ref().map(|m| m[row * self.ndx + col])
    }

    /// Read `B[row, col] = ∂x_next[row] / ∂u[col]`.
    #[must_use]
    pub fn b_entry(&self, row: usize, col: usize) -> Option<f64> {
        self.b.as_ref().map(|m| m[row * self.nu + col])
    }

    /// Read `DsDq[sensor, q_dof] = ∂sensor[sensor] / ∂q[q_dof]`.
    #[must_use]
    pub fn ds_dq_entry(&self, sensor: usize, q_dof: usize) -> Option<f64> {
        self.c.as_ref().map(|m| m[sensor * self.ndx + q_dof])
    }

    /// Read `DsDv[sensor, v_dof] = ∂sensor[sensor] / ∂v[v_dof]`.
    #[must_use]
    pub fn ds_dv_entry(&self, sensor: usize, v_dof: usize) -> Option<f64> {
        self.c
            .as_ref()
            .map(|m| m[sensor * self.ndx + self.nv + v_dof])
    }

    /// Read `DsDa[sensor, a_idx] = ∂sensor[sensor] / ∂a[a_idx]`.
    #[must_use]
    pub fn ds_da_entry(&self, sensor: usize, a_idx: usize) -> Option<f64> {
        self.c
            .as_ref()
            .map(|m| m[sensor * self.ndx + 2 * self.nv + a_idx])
    }

    /// Read `DsDu[sensor, u_idx] = ∂sensor[sensor] / ∂u[u_idx]`.
    #[must_use]
    pub fn ds_du_entry(&self, sensor: usize, u_idx: usize) -> Option<f64> {
        self.d.as_ref().map(|m| m[sensor * self.nu + u_idx])
    }
}

fn intersect_range(dst: &mut Option<[f64; 2]>, r: [f64; 2]) {
    *dst = match *dst {
        None => Some(r),
        Some([lo, hi]) => Some([lo.max(r[0]), hi.min(r[1])]),
    };
}

fn resolve_ctrl_ranges_into(
    nu: usize,
    explicit: &[Option<[f64; 2]>],
    actuators: &[StepActuator],
    out: &mut Vec<Option<[f64; 2]>>,
) -> Result<(), DerivativeError> {
    out.clear();
    if !explicit.is_empty() {
        check_len("options.ctrl_ranges", explicit.len(), nu)?;
        for r in explicit.iter().flatten() {
            check_range("options.ctrl_ranges", *r)?;
        }
        out.extend_from_slice(explicit);
        return Ok(());
    }
    out.resize(nu, None);
    for act in actuators {
        if let Some(r) = act.ctrl_range {
            check_range("actuator.ctrl_range", r)?;
            if act.ctrl_index < nu {
                intersect_range(&mut out[act.ctrl_index], r);
            }
        }
    }
    Ok(())
}

fn resolve_act_ranges_into(
    na: usize,
    explicit: &[Option<[f64; 2]>],
    actuators: &[StepActuator],
    out: &mut Vec<Option<[f64; 2]>>,
) -> Result<(), DerivativeError> {
    out.clear();
    if !explicit.is_empty() {
        check_len("options.act_ranges", explicit.len(), na)?;
        for r in explicit.iter().flatten() {
            check_range("options.act_ranges", *r)?;
        }
        out.extend_from_slice(explicit);
        return Ok(());
    }
    out.resize(na, None);
    for act in actuators {
        if let (Some(ai), Some(r)) = (act.act_index, act.act_range) {
            check_range("actuator.act_range", r)?;
            if ai < na {
                intersect_range(&mut out[ai], r);
            }
        }
    }
    Ok(())
}

fn record_stage_call(telemetry: &mut StepFdTelemetry, stage: StepStage) {
    match stage {
        StepStage::None => telemetry.stage_none_calls += 1,
        StepStage::Position => telemetry.stage_pos_calls += 1,
        StepStage::Velocity => telemetry.stage_vel_calls += 1,
    }
}

/// Caller-owned reusable workspace for zero-warm-allocation [`step_fd_into`] and
/// [`transition_fd_into`] linearizations.
///
/// Pre-allocates every snapshot, perturbation, sensor-scratch, range, and Jacobian
/// matrix buffer once so repeated linearization calls in MPC / iLQR / EKF loops
/// perform zero heap allocations.
#[derive(Clone, Debug, Default)]
pub struct StepFdWorkspace {
    ndx: usize,
    nv: usize,
    na: usize,
    nu: usize,
    ns: usize,
    // Reusable scratch vectors.
    saved_snapshot: Vec<f64>,
    base_qpos: Vec<f64>,
    base_ctrl: Vec<f64>,
    base_act: Vec<f64>,
    next: Vec<f64>,
    next_plus: Vec<f64>,
    next_minus: Vec<f64>,
    sensor_base: Vec<f64>,
    sensor_plus: Vec<f64>,
    sensor_minus: Vec<f64>,
    dpos: Vec<f64>,
    ctrl_ranges: Vec<Option<[f64; 2]>>,
    act_ranges: Vec<Option<[f64; 2]>>,
    // Reusable StepFd output buffers.
    dy_dq: Vec<f64>,
    dy_dv: Vec<f64>,
    dy_da: Vec<f64>,
    dy_du: Vec<f64>,
    ds_dq: Vec<f64>,
    ds_dv: Vec<f64>,
    ds_da: Vec<f64>,
    ds_du: Vec<f64>,
    has_dy_dq: bool,
    has_dy_dv: bool,
    has_dy_da: bool,
    has_dy_du: bool,
    has_ds_dq: bool,
    has_ds_dv: bool,
    has_ds_da: bool,
    has_ds_du: bool,
    // Reusable TransitionFd output buffers.
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
    has_a: bool,
    has_b: bool,
    has_c: bool,
    has_d: bool,
    telemetry: StepFdTelemetry,
}

impl StepFdWorkspace {
    /// Pre-allocate all scratch and Jacobian buffers for `(model, na, nu, ns)`.
    ///
    /// Sized for standard `StepSkipState::new(model, na, nu)` (zero custom
    /// mocap/userdata/plastic/eq_active entries). Use [`Self::for_state`] when
    /// `state` carries custom non-empty `StateMask::INTEGRATION` fields.
    #[must_use]
    pub fn new(model: &ArticulatedModel, na: usize, nu: usize, ns: usize) -> Self {
        let nq = model.qpos_count();
        let nv = model.dof_count();
        let default_integration =
            1 + nq + 3 * nv + na + nu + 6 * model.link_count() + model.tree_count();
        Self::with_sizes(nq, nv, na, nu, ns, default_integration)
    }

    /// Pre-allocate all scratch and Jacobian buffers sized to exact `state` and `ns`
    /// so even the very first [`step_fd_into`] / [`transition_fd_into`] call allocates zero bytes.
    #[must_use]
    pub fn for_state(model: &ArticulatedModel, state: &StepSkipState, ns: usize) -> Self {
        let nq = model.qpos_count();
        let nv = model.dof_count();
        let na = state.act.len();
        let nu = state.ctrl.len();
        let integration_len = state.state_size(StateMask::INTEGRATION);
        Self::with_sizes(nq, nv, na, nu, ns, integration_len)
    }

    fn with_sizes(
        nq: usize,
        nv: usize,
        na: usize,
        nu: usize,
        ns: usize,
        integration_len: usize,
    ) -> Self {
        let ndx = 2 * nv + na;
        let ns_dyn = nq + nv + na;
        Self {
            ndx,
            nv,
            na,
            nu,
            ns,
            saved_snapshot: Vec::with_capacity(integration_len),
            base_qpos: Vec::with_capacity(nq),
            base_ctrl: Vec::with_capacity(nu),
            base_act: Vec::with_capacity(na),
            next: Vec::with_capacity(ns_dyn),
            next_plus: Vec::with_capacity(ns_dyn),
            next_minus: Vec::with_capacity(ns_dyn),
            sensor_base: Vec::with_capacity(ns),
            sensor_plus: Vec::with_capacity(ns),
            sensor_minus: Vec::with_capacity(ns),
            dpos: Vec::with_capacity(nv),
            ctrl_ranges: Vec::with_capacity(nu),
            act_ranges: Vec::with_capacity(na),
            dy_dq: Vec::with_capacity(nv * ndx),
            dy_dv: Vec::with_capacity(nv * ndx),
            dy_da: Vec::with_capacity(na * ndx),
            dy_du: Vec::with_capacity(nu * ndx),
            ds_dq: Vec::with_capacity(nv * ns),
            ds_dv: Vec::with_capacity(nv * ns),
            ds_da: Vec::with_capacity(na * ns),
            ds_du: Vec::with_capacity(nu * ns),
            has_dy_dq: false,
            has_dy_dv: false,
            has_dy_da: false,
            has_dy_du: false,
            has_ds_dq: false,
            has_ds_dv: false,
            has_ds_da: false,
            has_ds_du: false,
            a: Vec::with_capacity(ndx * ndx),
            b: Vec::with_capacity(ndx * nu),
            c: Vec::with_capacity(ns * ndx),
            d: Vec::with_capacity(ns * nu),
            has_a: false,
            has_b: false,
            has_c: false,
            has_d: false,
            telemetry: StepFdTelemetry::default(),
        }
    }

    /// Dimensions `(ndx, nv, na, nu, ns)` populated by the latest call.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize, usize, usize, usize) {
        (self.ndx, self.nv, self.na, self.nu, self.ns)
    }

    /// Stage-skip and boundary-clamp telemetry from the latest call.
    #[must_use]
    pub const fn telemetry(&self) -> StepFdTelemetry {
        self.telemetry
    }

    /// Borrow `∂x_next / ∂q` (`nv × ndx`), if computed.
    #[must_use]
    pub fn dy_dq(&self) -> Option<&[f64]> {
        self.has_dy_dq.then_some(self.dy_dq.as_slice())
    }

    /// Borrow `∂x_next / ∂v` (`nv × ndx`), if computed.
    #[must_use]
    pub fn dy_dv(&self) -> Option<&[f64]> {
        self.has_dy_dv.then_some(self.dy_dv.as_slice())
    }

    /// Borrow `∂x_next / ∂a` (`na × ndx`), if computed.
    #[must_use]
    pub fn dy_da(&self) -> Option<&[f64]> {
        self.has_dy_da.then_some(self.dy_da.as_slice())
    }

    /// Borrow `∂x_next / ∂u` (`nu × ndx`), if computed.
    #[must_use]
    pub fn dy_du(&self) -> Option<&[f64]> {
        self.has_dy_du.then_some(self.dy_du.as_slice())
    }

    /// Borrow `∂sensor / ∂q` (`nv × ns`), if computed.
    #[must_use]
    pub fn ds_dq(&self) -> Option<&[f64]> {
        self.has_ds_dq.then_some(self.ds_dq.as_slice())
    }

    /// Borrow `∂sensor / ∂v` (`nv × ns`), if computed.
    #[must_use]
    pub fn ds_dv(&self) -> Option<&[f64]> {
        self.has_ds_dv.then_some(self.ds_dv.as_slice())
    }

    /// Borrow `∂sensor / ∂a` (`na × ns`), if computed.
    #[must_use]
    pub fn ds_da(&self) -> Option<&[f64]> {
        self.has_ds_da.then_some(self.ds_da.as_slice())
    }

    /// Borrow `∂sensor / ∂u` (`nu × ns`), if computed.
    #[must_use]
    pub fn ds_du(&self) -> Option<&[f64]> {
        self.has_ds_du.then_some(self.ds_du.as_slice())
    }

    /// Borrow row-major transition matrix `A` (`ndx × ndx`), if computed by [`transition_fd_into`].
    #[must_use]
    pub fn a(&self) -> Option<&[f64]> {
        self.has_a.then_some(self.a.as_slice())
    }

    /// Borrow row-major control matrix `B` (`ndx × nu`), if computed by [`transition_fd_into`].
    #[must_use]
    pub fn b(&self) -> Option<&[f64]> {
        self.has_b.then_some(self.b.as_slice())
    }

    /// Borrow row-major observation matrix `C` (`ns × ndx`), if computed by [`transition_fd_into`].
    #[must_use]
    pub fn c(&self) -> Option<&[f64]> {
        self.has_c.then_some(self.c.as_slice())
    }

    /// Borrow row-major feedthrough matrix `D` (`ns × nu`), if computed by [`transition_fd_into`].
    #[must_use]
    pub fn d(&self) -> Option<&[f64]> {
        self.has_d.then_some(self.d.as_slice())
    }

    /// Clone the currently populated step-FD buffers into an owned [`StepFdResult`].
    #[must_use]
    pub fn to_step_fd_result(&self) -> StepFdResult {
        StepFdResult {
            ndx: self.ndx,
            nv: self.nv,
            na: self.na,
            nu: self.nu,
            ns: self.ns,
            dy_dq: self.has_dy_dq.then(|| self.dy_dq.clone()),
            dy_dv: self.has_dy_dv.then(|| self.dy_dv.clone()),
            dy_da: self.has_dy_da.then(|| self.dy_da.clone()),
            dy_du: self.has_dy_du.then(|| self.dy_du.clone()),
            ds_dq: self.has_ds_dq.then(|| self.ds_dq.clone()),
            ds_dv: self.has_ds_dv.then(|| self.ds_dv.clone()),
            ds_da: self.has_ds_da.then(|| self.ds_da.clone()),
            ds_du: self.has_ds_du.then(|| self.ds_du.clone()),
            telemetry: self.telemetry,
        }
    }

    /// Clone the currently populated transition-FD buffers into an owned [`TransitionFdResult`].
    #[must_use]
    pub fn to_transition_fd_result(&self) -> TransitionFdResult {
        TransitionFdResult {
            ndx: self.ndx,
            nv: self.nv,
            na: self.na,
            nu: self.nu,
            ns: self.ns,
            a: self.has_a.then(|| self.a.clone()),
            b: self.has_b.then(|| self.b.clone()),
            c: self.has_c.then(|| self.c.clone()),
            d: self.has_d.then(|| self.d.clone()),
            telemetry: self.telemetry,
        }
    }

    /// Allocation fingerprint `(total_capacity, pointer_mix)` across all owned scratch
    /// and output vectors for `#![forbid(unsafe_code)]` zero-warm-allocation assertions.
    #[must_use]
    pub fn allocation_fingerprint(&self) -> [usize; 8] {
        let scratch_cap = self.saved_snapshot.capacity()
            + self.base_qpos.capacity()
            + self.base_ctrl.capacity()
            + self.base_act.capacity()
            + self.next.capacity()
            + self.next_plus.capacity()
            + self.next_minus.capacity()
            + self.sensor_base.capacity()
            + self.sensor_plus.capacity()
            + self.sensor_minus.capacity()
            + self.dpos.capacity()
            + self.ctrl_ranges.capacity()
            + self.act_ranges.capacity();
        let scratch_ptr = (self.saved_snapshot.as_ptr() as usize)
            ^ (self.base_qpos.as_ptr() as usize).rotate_left(3)
            ^ (self.next.as_ptr() as usize).rotate_left(7)
            ^ (self.next_plus.as_ptr() as usize).rotate_left(11)
            ^ (self.next_minus.as_ptr() as usize).rotate_left(15)
            ^ (self.sensor_base.as_ptr() as usize).rotate_left(19)
            ^ (self.dpos.as_ptr() as usize).rotate_left(23)
            ^ (self.ctrl_ranges.as_ptr() as usize).rotate_left(27);
        let dy_cap = self.dy_dq.capacity()
            + self.dy_dv.capacity()
            + self.dy_da.capacity()
            + self.dy_du.capacity();
        let dy_ptr = (self.dy_dq.as_ptr() as usize)
            ^ (self.dy_dv.as_ptr() as usize).rotate_left(5)
            ^ (self.dy_da.as_ptr() as usize).rotate_left(11)
            ^ (self.dy_du.as_ptr() as usize).rotate_left(17);
        let ds_cap = self.ds_dq.capacity()
            + self.ds_dv.capacity()
            + self.ds_da.capacity()
            + self.ds_du.capacity();
        let ds_ptr = (self.ds_dq.as_ptr() as usize)
            ^ (self.ds_dv.as_ptr() as usize).rotate_left(5)
            ^ (self.ds_da.as_ptr() as usize).rotate_left(11)
            ^ (self.ds_du.as_ptr() as usize).rotate_left(17);
        let abcd_cap =
            self.a.capacity() + self.b.capacity() + self.c.capacity() + self.d.capacity();
        let abcd_ptr = (self.a.as_ptr() as usize)
            ^ (self.b.as_ptr() as usize).rotate_left(5)
            ^ (self.c.as_ptr() as usize).rotate_left(11)
            ^ (self.d.as_ptr() as usize).rotate_left(17);
        [
            scratch_cap,
            scratch_ptr,
            dy_cap,
            dy_ptr,
            ds_cap,
            ds_ptr,
            abcd_cap,
            abcd_ptr,
        ]
    }
}

#[allow(clippy::struct_excessive_bools)]
struct StepFdFlags<'a> {
    eps: f64,
    centered: bool,
    skip_stages: bool,
    skip_sensors: bool,
    dy_dq: bool,
    dy_dv: bool,
    dy_da: bool,
    dy_du: bool,
    ds_dq: bool,
    ds_dv: bool,
    ds_da: bool,
    ds_du: bool,
    ctrl_ranges: &'a [Option<[f64; 2]>],
    act_ranges: &'a [Option<[f64; 2]>],
}

#[allow(clippy::too_many_lines)]
fn step_fd_core(
    model: &ArticulatedModel,
    state: &mut StepSkipState,
    config: &StepSkipConfig<'_>,
    flags: &StepFdFlags<'_>,
    ws: &mut StepSkipWorkspace,
    fd_ws: &mut StepFdWorkspace,
) -> Result<StepFdTelemetry, DerivativeError> {
    if !flags.eps.is_finite() || flags.eps <= 0.0 {
        return Err(DerivativeError::InvalidParameter {
            field: "options.eps",
            value: flags.eps,
        });
    }
    if !state.history.is_empty() {
        return Err(DerivativeError::DelaysUnsupported {
            nhistory: state.history.len(),
        });
    }
    if let Some(awake) = config.tree_awake {
        check_len("config.tree_awake", awake.len(), model.tree_count())?;
        for (tree, &is_awake) in awake.iter().enumerate() {
            if !is_awake {
                return Err(DerivativeError::SleepUnsupported { tree });
            }
        }
    }

    let nq = model.qpos_count();
    let nv = model.dof_count();
    let na = state.act.len();
    let nu = state.ctrl.len();
    let ns_dyn = nq + nv + na;
    let ndx = 2 * nv + na;
    let ns = match config.sensors {
        Some(suite) => total_sensor_dim(suite.bindings),
        None => 0,
    };

    let want_ds_dq = !flags.skip_sensors && flags.ds_dq;
    let want_ds_dv = !flags.skip_sensors && flags.ds_dv;
    let want_ds_da = !flags.skip_sensors && flags.ds_da;
    let want_ds_du = !flags.skip_sensors && flags.ds_du;
    let skip_sensors = !(want_ds_dq || want_ds_dv || want_ds_da || want_ds_du);

    resolve_ctrl_ranges_into(nu, flags.ctrl_ranges, config.actuators, &mut fd_ws.ctrl_ranges)?;
    resolve_act_ranges_into(na, flags.act_ranges, config.actuators, &mut fd_ws.act_ranges)?;

    // Save exact StateMask::INTEGRATION snapshot so every column and error path restores bit-for-bit.
    state.validate_internal_lengths(model)?;
    let snap_len = state.state_size(StateMask::INTEGRATION);
    fd_ws.saved_snapshot.resize(snap_len, 0.0);
    let _ = state.get_state(StateMask::INTEGRATION, &mut fd_ws.saved_snapshot)?;

    let body = (|| -> Result<StepFdTelemetry, DerivativeError> {
        let eps = flags.eps;
        let centered = flags.centered;
        let vel_skip = if flags.skip_stages {
            StepStage::Velocity
        } else {
            StepStage::None
        };
        let pos_skip = if flags.skip_stages {
            StepStage::Position
        } else {
            StepStage::None
        };

        fd_ws.ndx = ndx;
        fd_ws.nv = nv;
        fd_ws.na = na;
        fd_ws.nu = nu;
        fd_ws.ns = ns;

        fd_ws.base_qpos.resize(nq, 0.0);
        fd_ws.base_qpos.copy_from_slice(&state.qpos);
        fd_ws.base_ctrl.resize(nu, 0.0);
        fd_ws.base_ctrl.copy_from_slice(&state.ctrl);
        fd_ws.base_act.resize(na, 0.0);
        fd_ws.base_act.copy_from_slice(&state.act);

        fd_ws.next.resize(ns_dyn, 0.0);
        fd_ws.next_plus.resize(ns_dyn, 0.0);
        fd_ws.next_minus.resize(ns_dyn, 0.0);
        if !skip_sensors {
            fd_ws.sensor_base.resize(ns, 0.0);
            fd_ws.sensor_plus.resize(ns, 0.0);
            fd_ws.sensor_minus.resize(ns, 0.0);
        }

        fd_ws.has_dy_dq = flags.dy_dq;
        fd_ws.has_dy_dv = flags.dy_dv;
        fd_ws.has_dy_da = flags.dy_da;
        fd_ws.has_dy_du = flags.dy_du;
        fd_ws.has_ds_dq = want_ds_dq;
        fd_ws.has_ds_dv = want_ds_dv;
        fd_ws.has_ds_da = want_ds_da;
        fd_ws.has_ds_du = want_ds_du;
        fd_ws.has_a = false;
        fd_ws.has_b = false;
        fd_ws.has_c = false;
        fd_ws.has_d = false;

        if flags.dy_dq {
            fd_ws.dy_dq.resize(nv * ndx, 0.0);
            fd_ws.dy_dq.fill(0.0);
        }
        if flags.dy_dv {
            fd_ws.dy_dv.resize(nv * ndx, 0.0);
            fd_ws.dy_dv.fill(0.0);
        }
        if flags.dy_da {
            fd_ws.dy_da.resize(na * ndx, 0.0);
            fd_ws.dy_da.fill(0.0);
        }
        if flags.dy_du {
            fd_ws.dy_du.resize(nu * ndx, 0.0);
            fd_ws.dy_du.fill(0.0);
        }
        if want_ds_dq {
            fd_ws.ds_dq.resize(nv * ns, 0.0);
            fd_ws.ds_dq.fill(0.0);
        }
        if want_ds_dv {
            fd_ws.ds_dv.resize(nv * ns, 0.0);
            fd_ws.ds_dv.fill(0.0);
        }
        if want_ds_da {
            fd_ws.ds_da.resize(na * ns, 0.0);
            fd_ws.ds_da.fill(0.0);
        }
        if want_ds_du {
            fd_ws.ds_du.resize(nu * ns, 0.0);
            fd_ws.ds_du.fill(0.0);
        }

        let mut telemetry = StepFdTelemetry::default();

        // 0. Base unperturbed step: warms BOTH Position and Velocity caches.
        let _ = step_skip(model, state, config, StepStage::None, skip_sensors, ws)?;
        record_stage_call(&mut telemetry, StepStage::None);
        state.pack_dynamic(&mut fd_ws.next);
        if !skip_sensors {
            fd_ws.sensor_base[..ns].copy_from_slice(&ws.sensordata[..ns]);
        }
        state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot)?;

        // 1. Control columns (StepStage::Velocity) with automatic boundary clamping.
        if fd_ws.has_dy_du || fd_ws.has_ds_du {
            for i in 0..nu {
                let u0 = fd_ws.base_ctrl[i];
                let range_opt = fd_ws.ctrl_ranges[i];
                let nudge_fwd = range_opt.is_none_or(|r| in_range(u0, u0 + eps, r));
                if nudge_fwd {
                    state.ctrl[i] = u0 + eps;
                    let _ = step_skip(model, state, config, vel_skip, skip_sensors, ws)?;
                    record_stage_call(&mut telemetry, vel_skip);
                    state.pack_dynamic(&mut fd_ws.next_plus);
                    if !skip_sensors {
                        fd_ws.sensor_plus[..ns].copy_from_slice(&ws.sensordata[..ns]);
                    }
                    state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot)?;
                }

                let nudge_back =
                    (centered || !nudge_fwd) && range_opt.is_none_or(|r| in_range(u0 - eps, u0, r));
                if nudge_back {
                    state.ctrl[i] = u0 - eps;
                    let _ = step_skip(model, state, config, vel_skip, skip_sensors, ws)?;
                    record_stage_call(&mut telemetry, vel_skip);
                    state.pack_dynamic(&mut fd_ws.next_minus);
                    if !skip_sensors {
                        fd_ws.sensor_minus[..ns].copy_from_slice(&ws.sensordata[..ns]);
                    }
                    state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot)?;
                }

                match (nudge_fwd, nudge_back) {
                    (true, true) => telemetry.ctrl_centered += 1,
                    (true, false) => telemetry.ctrl_forward_only += 1,
                    (false, true) => telemetry.ctrl_backward_only += 1,
                    (false, false) => telemetry.ctrl_clamped_zero += 1,
                }

                if fd_ws.has_dy_du {
                    clamped_state_diff_into(
                        model,
                        &fd_ws.next[..ns_dyn],
                        nudge_fwd.then_some(&fd_ws.next_plus[..ns_dyn]),
                        nudge_back.then_some(&fd_ws.next_minus[..ns_dyn]),
                        eps,
                        na,
                        &mut fd_ws.dy_du[i * ndx..(i + 1) * ndx],
                    )?;
                }
                if fd_ws.has_ds_du {
                    clamped_diff_into(
                        &fd_ws.sensor_base[..ns],
                        nudge_fwd.then_some(&fd_ws.sensor_plus[..ns]),
                        nudge_back.then_some(&fd_ws.sensor_minus[..ns]),
                        eps,
                        &mut fd_ws.ds_du[i * ns..(i + 1) * ns],
                    )?;
                }
            }
        }

        // 2. Activation columns (StepStage::Velocity) with automatic boundary clamping.
        if fd_ws.has_dy_da || fd_ws.has_ds_da {
            for i in 0..na {
                let a0 = fd_ws.base_act[i];
                let range_opt = fd_ws.act_ranges[i];
                let nudge_fwd = range_opt.is_none_or(|r| in_range(a0, a0 + eps, r));
                if nudge_fwd {
                    state.act[i] = a0 + eps;
                    let _ = step_skip(model, state, config, vel_skip, skip_sensors, ws)?;
                    record_stage_call(&mut telemetry, vel_skip);
                    state.pack_dynamic(&mut fd_ws.next_plus);
                    if !skip_sensors {
                        fd_ws.sensor_plus[..ns].copy_from_slice(&ws.sensordata[..ns]);
                    }
                    state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot)?;
                }

                let nudge_back =
                    (centered || !nudge_fwd) && range_opt.is_none_or(|r| in_range(a0 - eps, a0, r));
                if nudge_back {
                    state.act[i] = a0 - eps;
                    let _ = step_skip(model, state, config, vel_skip, skip_sensors, ws)?;
                    record_stage_call(&mut telemetry, vel_skip);
                    state.pack_dynamic(&mut fd_ws.next_minus);
                    if !skip_sensors {
                        fd_ws.sensor_minus[..ns].copy_from_slice(&ws.sensordata[..ns]);
                    }
                    state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot)?;
                }

                match (nudge_fwd, nudge_back) {
                    (true, true) => telemetry.act_centered += 1,
                    (true, false) => telemetry.act_forward_only += 1,
                    (false, true) => telemetry.act_backward_only += 1,
                    (false, false) => telemetry.act_clamped_zero += 1,
                }

                if fd_ws.has_dy_da {
                    clamped_state_diff_into(
                        model,
                        &fd_ws.next[..ns_dyn],
                        nudge_fwd.then_some(&fd_ws.next_plus[..ns_dyn]),
                        nudge_back.then_some(&fd_ws.next_minus[..ns_dyn]),
                        eps,
                        na,
                        &mut fd_ws.dy_da[i * ndx..(i + 1) * ndx],
                    )?;
                }
                if fd_ws.has_ds_da {
                    clamped_diff_into(
                        &fd_ws.sensor_base[..ns],
                        nudge_fwd.then_some(&fd_ws.sensor_plus[..ns]),
                        nudge_back.then_some(&fd_ws.sensor_minus[..ns]),
                        eps,
                        &mut fd_ws.ds_da[i * ns..(i + 1) * ns],
                    )?;
                }
            }
        }

        // 3. Velocity columns (StepStage::Position): reuses M, qLD, contacts, efc_J, Pos sensors.
        if fd_ws.has_dy_dv || fd_ws.has_ds_dv {
            for i in 0..nv {
                state.qvel[i] += eps;
                let _ = step_skip(model, state, config, pos_skip, skip_sensors, ws)?;
                record_stage_call(&mut telemetry, pos_skip);
                state.pack_dynamic(&mut fd_ws.next_plus);
                if !skip_sensors {
                    fd_ws.sensor_plus[..ns].copy_from_slice(&ws.sensordata[..ns]);
                }
                state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot)?;

                if centered {
                    state.qvel[i] -= eps;
                    let _ = step_skip(model, state, config, pos_skip, skip_sensors, ws)?;
                    record_stage_call(&mut telemetry, pos_skip);
                    state.pack_dynamic(&mut fd_ws.next_minus);
                    if !skip_sensors {
                        fd_ws.sensor_minus[..ns].copy_from_slice(&ws.sensordata[..ns]);
                    }
                    state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot)?;
                }

                if fd_ws.has_dy_dv {
                    clamped_state_diff_into(
                        model,
                        &fd_ws.next[..ns_dyn],
                        Some(&fd_ws.next_plus[..ns_dyn]),
                        centered.then_some(&fd_ws.next_minus[..ns_dyn]),
                        eps,
                        na,
                        &mut fd_ws.dy_dv[i * ndx..(i + 1) * ndx],
                    )?;
                }
                if fd_ws.has_ds_dv {
                    clamped_diff_into(
                        &fd_ws.sensor_base[..ns],
                        Some(&fd_ws.sensor_plus[..ns]),
                        centered.then_some(&fd_ws.sensor_minus[..ns]),
                        eps,
                        &mut fd_ws.ds_dv[i * ns..(i + 1) * ns],
                    )?;
                }
            }
        }

        // 4. Position columns (StepStage::None): Lie-manifold perturbation via integrate_pos_into.
        if fd_ws.has_dy_dq || fd_ws.has_ds_dq {
            fd_ws.dpos.resize(nv, 0.0);
            fd_ws.dpos.fill(0.0);
            for i in 0..nv {
                fd_ws.dpos[i] = 1.0;
                integrate_pos_into(model, &fd_ws.base_qpos, &fd_ws.dpos, eps, &mut state.qpos)?;
                let _ = step_skip(model, state, config, StepStage::None, skip_sensors, ws)?;
                record_stage_call(&mut telemetry, StepStage::None);
                state.pack_dynamic(&mut fd_ws.next_plus);
                if !skip_sensors {
                    fd_ws.sensor_plus[..ns].copy_from_slice(&ws.sensordata[..ns]);
                }
                state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot)?;

                if centered {
                    integrate_pos_into(
                        model,
                        &fd_ws.base_qpos,
                        &fd_ws.dpos,
                        -eps,
                        &mut state.qpos,
                    )?;
                    let _ = step_skip(model, state, config, StepStage::None, skip_sensors, ws)?;
                    record_stage_call(&mut telemetry, StepStage::None);
                    state.pack_dynamic(&mut fd_ws.next_minus);
                    if !skip_sensors {
                        fd_ws.sensor_minus[..ns].copy_from_slice(&ws.sensordata[..ns]);
                    }
                    state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot)?;
                }
                fd_ws.dpos[i] = 0.0;

                if fd_ws.has_dy_dq {
                    clamped_state_diff_into(
                        model,
                        &fd_ws.next[..ns_dyn],
                        Some(&fd_ws.next_plus[..ns_dyn]),
                        centered.then_some(&fd_ws.next_minus[..ns_dyn]),
                        eps,
                        na,
                        &mut fd_ws.dy_dq[i * ndx..(i + 1) * ndx],
                    )?;
                }
                if fd_ws.has_ds_dq {
                    clamped_diff_into(
                        &fd_ws.sensor_base[..ns],
                        Some(&fd_ws.sensor_plus[..ns]),
                        centered.then_some(&fd_ws.sensor_minus[..ns]),
                        eps,
                        &mut fd_ws.ds_dq[i * ns..(i + 1) * ns],
                    )?;
                }
            }
        }

        fd_ws.telemetry = telemetry;
        Ok(telemetry)
    })();

    // Always restore exact StateMask::INTEGRATION before returning (even on Err).
    let _ = state.set_state(StateMask::INTEGRATION, &fd_ws.saved_snapshot);
    body
}

/// Zero-warm-allocation variant of [`step_fd`] writing all requested Jacobians into
/// caller-owned [`StepFdWorkspace`].
///
/// Produces bit-for-bit identical output to [`step_fd`] while reusing all snapshot,
/// perturbation, sensor-scratch, range, and Jacobian buffers across calls.
///
/// # Errors
/// Propagates all validation and execution errors from [`step_fd`], restoring exact
/// [`StateMask::INTEGRATION`] on every return path.
pub fn step_fd_into(
    model: &ArticulatedModel,
    state: &mut StepSkipState,
    config: &StepSkipConfig<'_>,
    options: &StepFdOptions,
    ws: &mut StepSkipWorkspace,
    fd_ws: &mut StepFdWorkspace,
) -> Result<StepFdTelemetry, DerivativeError> {
    let flags = StepFdFlags {
        eps: options.eps,
        centered: options.centered,
        skip_stages: options.skip_stages,
        skip_sensors: options.skip_sensors,
        dy_dq: options.dy_dq,
        dy_dv: options.dy_dv,
        dy_da: options.dy_da,
        dy_du: options.dy_du,
        ds_dq: options.ds_dq,
        ds_dv: options.ds_dv,
        ds_da: options.ds_da,
        ds_du: options.ds_du,
        ctrl_ranges: &options.ctrl_ranges,
        act_ranges: &options.act_ranges,
    };
    step_fd_core(model, state, config, &flags, ws, fd_ws)
}

/// Finite-differenced step Jacobians in column-contiguous layout matching MuJoCo
/// `mjd_stepFD` (`engine_derivative_fd.c:374-619`).
///
/// Executes the base step at [`StepStage::None`], then evaluates:
/// 1. `ctrl` columns at [`StepStage::Velocity`] with `ctrl_range` boundary clamping,
/// 2. `act` columns at [`StepStage::Velocity`] with `act_range` boundary clamping,
/// 3. `qvel` columns at [`StepStage::Position`],
/// 4. `qpos` columns at [`StepStage::None`] via [`integrate_pos_into`],
/// restoring exact [`StateMask::INTEGRATION`] after every single probe column (and
/// before returning on error).
///
/// # Errors
/// Refuses non-positive/non-finite `eps`, delayed history (`nhistory > 0`), sleeping
/// trees, invalid ranges, or any propagated [`step_skip`] error.
pub fn step_fd(
    model: &ArticulatedModel,
    state: &mut StepSkipState,
    config: &StepSkipConfig<'_>,
    options: &StepFdOptions,
    ws: &mut StepSkipWorkspace,
) -> Result<StepFdResult, DerivativeError> {
    let ns = config.sensors.map_or(0, |suite| total_sensor_dim(suite.bindings));
    let mut fd_ws = StepFdWorkspace::for_state(model, state, ns);
    let _ = step_fd_into(model, state, config, options, ws, &mut fd_ws)?;
    Ok(fd_ws.to_step_fd_result())
}

/// Zero-warm-allocation variant of [`transition_fd`] writing row-major control-theory
/// matrices `(A, B, C, D)` into caller-owned [`StepFdWorkspace`].
///
/// Produces bit-for-bit identical output to [`transition_fd`] with zero heap
/// allocations once `ws` and `fd_ws` are sized for `(model, state, ns)`.
///
/// # Errors
/// Propagates all validation and execution errors from [`step_fd_into`].
pub fn transition_fd_into(
    model: &ArticulatedModel,
    state: &mut StepSkipState,
    config: &StepSkipConfig<'_>,
    options: &TransitionFdOptions,
    ws: &mut StepSkipWorkspace,
    fd_ws: &mut StepFdWorkspace,
) -> Result<StepFdTelemetry, DerivativeError> {
    let want_c = !options.skip_sensors && options.compute_c;
    let want_d = !options.skip_sensors && options.compute_d;
    let flags = StepFdFlags {
        eps: options.eps,
        centered: options.centered,
        skip_stages: options.skip_stages,
        skip_sensors: options.skip_sensors || !(want_c || want_d),
        dy_dq: options.compute_a,
        dy_dv: options.compute_a,
        dy_da: options.compute_a,
        dy_du: options.compute_b,
        ds_dq: want_c,
        ds_dv: want_c,
        ds_da: want_c,
        ds_du: want_d,
        ctrl_ranges: &options.ctrl_ranges,
        act_ranges: &options.act_ranges,
    };
    let telemetry = step_fd_core(model, state, config, &flags, ws, fd_ws)?;
    let ndx = fd_ws.ndx;
    let nv = fd_ws.nv;
    let na = fd_ws.na;
    let nu = fd_ws.nu;
    let ns = fd_ws.ns;

    fd_ws.has_a = options.compute_a;
    if options.compute_a {
        fd_ws.a.resize(ndx * ndx, 0.0);
        fd_ws.a.fill(0.0);
        if fd_ws.has_dy_dq {
            for col in 0..nv {
                for row in 0..ndx {
                    fd_ws.a[row * ndx + col] = fd_ws.dy_dq[col * ndx + row];
                }
            }
        }
        if fd_ws.has_dy_dv {
            for col in 0..nv {
                for row in 0..ndx {
                    fd_ws.a[row * ndx + nv + col] = fd_ws.dy_dv[col * ndx + row];
                }
            }
        }
        if fd_ws.has_dy_da {
            for col in 0..na {
                for row in 0..ndx {
                    fd_ws.a[row * ndx + 2 * nv + col] = fd_ws.dy_da[col * ndx + row];
                }
            }
        }
    }

    fd_ws.has_b = options.compute_b && fd_ws.has_dy_du;
    if fd_ws.has_b {
        fd_ws.b.resize(ndx * nu, 0.0);
        for col in 0..nu {
            for row in 0..ndx {
                fd_ws.b[row * nu + col] = fd_ws.dy_du[col * ndx + row];
            }
        }
    }

    fd_ws.has_c = want_c;
    if want_c {
        fd_ws.c.resize(ns * ndx, 0.0);
        fd_ws.c.fill(0.0);
        if fd_ws.has_ds_dq {
            for col in 0..nv {
                for row in 0..ns {
                    fd_ws.c[row * ndx + col] = fd_ws.ds_dq[col * ns + row];
                }
            }
        }
        if fd_ws.has_ds_dv {
            for col in 0..nv {
                for row in 0..ns {
                    fd_ws.c[row * ndx + nv + col] = fd_ws.ds_dv[col * ns + row];
                }
            }
        }
        if fd_ws.has_ds_da {
            for col in 0..na {
                for row in 0..ns {
                    fd_ws.c[row * ndx + 2 * nv + col] = fd_ws.ds_da[col * ns + row];
                }
            }
        }
    }

    fd_ws.has_d = want_d && fd_ws.has_ds_du;
    if fd_ws.has_d {
        fd_ws.d.resize(ns * nu, 0.0);
        for col in 0..nu {
            for row in 0..ns {
                fd_ws.d[row * nu + col] = fd_ws.ds_du[col * ns + row];
            }
        }
    }

    Ok(telemetry)
}

/// Finite-differenced discrete-time transition and observation matrices in standard
/// control-theory row-major layout (`dx_next = A dx + B du`, `ds = C dx + D du`),
/// matching MuJoCo `mjd_transitionFD` (`engine_derivative_fd.c:630-681`).
///
/// Restores exact [`StateMask::INTEGRATION`] before returning (including on error).
///
/// # Errors
/// Propagates all validation and execution errors from [`step_fd`].
pub fn transition_fd(
    model: &ArticulatedModel,
    state: &mut StepSkipState,
    config: &StepSkipConfig<'_>,
    options: &TransitionFdOptions,
    ws: &mut StepSkipWorkspace,
) -> Result<TransitionFdResult, DerivativeError> {
    let ns = config.sensors.map_or(0, |suite| total_sensor_dim(suite.bindings));
    let mut fd_ws = StepFdWorkspace::for_state(model, state, ns);
    let _ = transition_fd_into(model, state, config, options, ws, &mut fd_ws)?;
    Ok(fd_ws.to_transition_fd_result())
}

// ---------------------------------------------------------------------------
// Closed-form `inverse_skip` & `inverse_fd` (MuJoCo `mj_inverseSkip` / `mjd_inverseFD`, I6)
// ---------------------------------------------------------------------------

/// Receipt returned by closed-form [`inverse_skip`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InverseSkipReceipt {
    /// Stage-skipping mode executed.
    pub skip_stage: StepStage,
    /// Whether sensor evaluation was skipped.
    pub sensors_skipped: bool,
    /// Whether `qfrc_actuator` was subtracted from `qfrc_inverse` (`flg_actuation`).
    pub actuation_subtracted: bool,
    /// Effective-metric representation used for `Mtilde * qacc` (unfactored).
    pub backend: FactorBackend,
    /// Number of compliant constraint rows evaluated in closed form.
    pub constraint_rows: usize,
    /// Number of active constraint rows (`f_i != 0`).
    pub active_constraints: usize,
    /// Number of decoupled standalone `Free` subtrees evaluated with exact 6×6 `Mhat * a`.
    pub gyro_patches_applied: usize,
}

/// Closed-form stage-skipping discrete inverse dynamics matching MuJoCo
/// `mj_inverseSkip` / `inverseSkip` (`engine_derivative_fd.c:196-226`).
///
/// Computes the generalized force required to realize `qacc` at `(state.qpos, state.qvel)`
/// **without running any iterative constraint solver, Cholesky factorization, or Delassus build**:
///
/// ```text
/// f_i          = clamp(-(J_i · qacc - aref_i) / R_eff_i, f_lo_i, f_hi_i)
/// qfrc_inverse = Mtilde · qacc - efm_c - efm_ca + qfrc_bias - qfrc_passive - Jᵀ f
///                [- qfrc_actuator  (when subtract_actuation == true)]
/// ```
///
/// Decoupled standalone `Free` subtrees replace `Mtilde · qacc` with exact local
/// 6×6 unsymmetric `Mhat · qacc`, giving exact forward-inverse consistency with
/// [`step_skip`] to floating-point roundoff.
///
/// # Errors
/// Refuses invalid lengths/non-finite inputs, missing prerequisite stages on
/// [`StepStage::Position`] / [`StepStage::Velocity`], or unsupported integrators.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn inverse_skip(
    model: &ArticulatedModel,
    state: &StepSkipState,
    qacc: &[f64],
    config: &StepSkipConfig<'_>,
    skip_stage: StepStage,
    skip_sensors: bool,
    subtract_actuation: bool,
    ws: &mut StepSkipWorkspace,
    qfrc_inverse_out: &mut [f64],
) -> Result<InverseSkipReceipt, DerivativeError> {
    let sensor_dim =
        validate_config_and_state(model, state, config, ws, skip_stage, skip_sensors, false)?;
    let nv = ws.nv;
    check_len("inverse_skip.qacc", qacc.len(), nv)?;
    check_slice_finite("inverse_skip.qacc", qacc)?;
    check_len("inverse_skip.qfrc_inverse_out", qfrc_inverse_out.len(), nv)?;

    match skip_stage {
        StepStage::None => {
            ws.pos_ready = false;
            ws.pos_factored = false;
            ws.vel_ready = false;
            ws.vel_factored = false;
            run_position_stage(model, state, config, skip_sensors, sensor_dim, false, ws)?;
            run_velocity_stage(model, state, config, skip_sensors, sensor_dim, false, ws)?;
        }
        StepStage::Position => {
            ws.vel_ready = false;
            ws.vel_factored = false;
            run_velocity_stage(model, state, config, skip_sensors, sensor_dim, false, ws)?;
        }
        StepStage::Velocity => {}
    }

    // 1. Actuator forces when subtracting actuation, evaluating Acc-stage sensors, or
    //    when ImplicitFull needs ctrl-dependent actuator velocity derivatives for qLU.
    let nact = config.actuators.len();
    let need_act_for_q_lu = config.integrator == ArticulatedIntegrator::ImplicitFull
        && !ws.implicit_full_factored_vel;
    let need_act =
        subtract_actuation || need_act_for_q_lu || (!skip_sensors && config.sensors.is_some());
    if need_act {
        let h = config.timestep;
        ws.qfrc_act.copy_from_slice(&ws.qfrc_gravcomp_act);
        for (idx, act) in config.actuators.iter().enumerate() {
            let mut u = state.ctrl[act.ctrl_index];
            if let Some([lo, hi]) = act.ctrl_range {
                u = u.clamp(lo, hi);
            }
            let input = if let Some(ai) = act.act_index {
                let a_cur = match act.act_range {
                    Some([lo, hi]) => state.act[ai].clamp(lo, hi),
                    None => state.act[ai],
                };
                if act.act_early {
                    let a_raw = match act.act_dyn {
                        StepActuatorDyn::EulerOrFilter => {
                            if act.act_tau_s > 0.0 {
                                a_cur + (h / act.act_tau_s) * (u - a_cur)
                            } else {
                                a_cur + h * u
                            }
                        }
                        StepActuatorDyn::FilterExact => {
                            let r = h / act.act_tau_s;
                            let alpha = if r < EXACT_FILTER_SPLIT {
                                -det::expm1(-r)
                            } else {
                                1.0 - det::exp(-r)
                            };
                            a_cur + alpha * (u - a_cur)
                        }
                    };
                    match act.act_range {
                        Some([lo, hi]) => a_raw.clamp(lo, hi),
                        None => a_raw,
                    }
                } else {
                    a_cur
                }
            } else {
                u
            };
            let len = ws.act_pos[idx];
            let vel = ws.act_vel[idx];
            let gain = act.gain_prm[0] + act.gain_prm[1] * len + act.gain_prm[2] * vel;
            let bias = act.bias_prm[0] + act.bias_prm[1] * len + act.bias_prm[2] * vel;
            let raw_f_act = gain * input + bias;
            let (f_act, force_saturated) = if let Some([lo, hi]) = act.force_range {
                if raw_f_act <= lo {
                    (lo, true)
                } else if raw_f_act >= hi {
                    (hi, true)
                } else {
                    (raw_f_act, false)
                }
            } else {
                (raw_f_act, false)
            };
            ws.act_frc[idx] = f_act;
            if idx < ws.act_vel_deriv_scratch.len() {
                ws.act_vel_deriv_scratch[idx] = act.vel_deriv(input, force_saturated);
            }
            let s = ws.act_row_start[idx];
            let e = s + ws.act_row_len[idx];
            for (&d, &jv) in ws.act_dof_indices[s..e].iter().zip(&ws.act_jacobian[s..e]) {
                ws.qfrc_act[d] += jv * f_act;
            }
        }
    }

    if need_act_for_q_lu {
        let act_vd = core::mem::take(&mut ws.act_vel_deriv_scratch);
        let res = assemble_implicit_full_metric(
            model,
            &state.qvel,
            config.actuators,
            &act_vd,
            config.timestep,
            config.tree_awake,
            false,
            ws,
        );
        ws.act_vel_deriv_scratch = act_vd;
        res?;
    }

    // 2. Unfactored integrator metric-vector product `ma = M_int * qacc` (INVDISCRETE).
    let uses_eff_metric = config.integrator.uses_effective_metric();
    let mut gyro_patches_applied = 0usize;
    match config.integrator {
        ArticulatedIntegrator::DiscreteMetric | ArticulatedIntegrator::ImplicitFast => {
            match ws.cached_backend {
                FactorBackend::TreeSparseLdlt => {
                    ws.metric_sparse.mul_vec_into(qacc, &mut ws.total_rhs)?;
                }
                FactorBackend::DenseCholesky => {
                    for r in 0..nv {
                        let row_off = r * nv;
                        let mut acc = 0.0_f64;
                        for c in 0..nv {
                            acc += ws.dense_metric[row_off + c] * qacc[c];
                        }
                        ws.total_rhs[r] = acc;
                    }
                }
                FactorBackend::None => {
                    return Err(DerivativeError::StagePrerequisiteMissing {
                        skip_stage,
                        required: "assembled effective metric (StepStage::None)",
                    });
                }
            }
            // Overwrite decoupled standalone Free subtrees with exact 6×6 unsymmetric `Mhat * qacc6`.
            for (slot, subtree) in ws.free_subtrees.iter().enumerate() {
                if !ws.free_decoupled[slot] {
                    continue;
                }
                let va = subtree.dof_adr;
                let a6: [f64; 6] = core::array::from_fn(|r| qacc[va + r]);
                let ma6 = mul_6x6_vec(&ws.free_mhat_raw[slot], &a6);
                ws.total_rhs[va..va + 6].copy_from_slice(&ma6);
                gyro_patches_applied += 1;
            }
        }
        ArticulatedIntegrator::ExplicitLieMidpoint => {
            if config.enable_euler_damp {
                ws.metric_sparse.mul_vec_into(qacc, &mut ws.total_rhs)?;
            } else {
                ws.raw_mass.mul_vec_into(qacc, &mut ws.total_rhs)?;
            }
        }
        ArticulatedIntegrator::ImplicitFull => {
            if ws.unsym_uses_dense {
                for r in 0..nv {
                    let row_off = r * nv;
                    let mut acc = 0.0_f64;
                    for c in 0..nv {
                        acc += ws.dense_unsym[row_off + c] * qacc[c];
                    }
                    ws.total_rhs[r] = acc;
                }
            } else {
                ws.unsym_metric.mul_vec_into(qacc, &mut ws.total_rhs)?;
            }
        }
        ArticulatedIntegrator::Rkmk4 => {
            return Err(DerivativeError::UnsupportedIntegrator {
                integrator: config.integrator,
            });
        }
    }

    // 3. Closed-form compliant constraint forces (zero iterative solver).
    //    For ExplicitLieMidpoint (Euler) and ImplicitFull, convert discrete `qacc` back to
    //    continuous `qacc_cont = M^{-1} * (M_int * qacc)` per MuJoCo `discreteAcc` (`INVDISCRETE`).
    let nc = ws.cached_num_constraints;
    let nfric = ws.fric_meta.len();
    let mut active_constraints = 0usize;
    ws.qfrc_constraint.fill(0.0);
    if nc > 0 || nfric > 0 {
        if uses_eff_metric {
            ws.qacc_cont_scratch.copy_from_slice(qacc);
        } else {
            ws.raw_mass_factor
                .solve_into(&ws.total_rhs, &mut ws.qacc_cont_scratch)?;
        }
        if nfric > 0 {
            active_constraints = evaluate_primal_inverse_forces_into(
                nv,
                &ws.fric_primal_eqs,
                &ws.fric_primal_fls,
                &ws.fric_primal_contacts,
                &ws.qacc_cont_scratch,
                false,
                &mut ws.primal_ws,
                &mut ws.qfrc_constraint,
                &mut ws.primal_inv_forces,
                &mut ws.primal_inv_states,
            )?;
            let scalar_con_count = ws.fric_primal_contacts.len().saturating_sub(nfric);
            for (k, fc) in ws.fric_meta.iter().enumerate() {
                if let Some(cf) = ws.primal_inv_forces.get(scalar_con_count + k) {
                    ws.sensor_contacts[fc.contact_slot].force_local = [cf[0], cf[1], cf[2]];
                    ws.sensor_contacts[fc.contact_slot].torque_local = [cf[3], cf[4], cf[5]];
                }
            }
        } else {
            for i in 0..nc {
                let meta = ws.con_meta[i];
                let s = meta.row_start;
                let e = s + meta.row_len;
                let jar = sparse_dot(
                    &ws.con_dof_indices[s..e],
                    &ws.con_jacobian[s..e],
                    &ws.qacc_cont_scratch,
                ) - ws.con_aref[i];
                let f_i = (-jar / meta.r_eff).clamp(meta.force_lower, meta.force_upper);
                ws.dual_force[i] = f_i;
                if let Some(c_slot) = meta.contact_slot {
                    ws.sensor_contacts[c_slot].force_local = [f_i, 0.0_f64, 0.0_f64];
                }
                if f_i != 0.0 {
                    active_constraints += 1;
                    for (&d, &jv) in ws.con_dof_indices[s..e].iter().zip(&ws.con_jacobian[s..e]) {
                        ws.qfrc_constraint[d] += jv * f_i;
                    }
                }
            }
        }
    }

    // 4. Assemble qfrc_inverse (optionally subtracting qfrc_actuator).
    ws.qacc.copy_from_slice(qacc);
    for i in 0..nv {
        let mut val = ws.total_rhs[i] - ws.efm_c[i] - ws.efm_ca[i] + ws.qfrc_bias[i]
            - ws.qfrc_passive[i]
            - ws.qfrc_constraint[i];
        if subtract_actuation {
            val -= ws.qfrc_act[i];
        }
        if !val.is_finite() {
            return Err(DerivativeError::NonFinite {
                field: "inverse_skip.qfrc_inverse_out",
                index: i,
            });
        }
        qfrc_inverse_out[i] = val;
    }

    // 5. Optional Acceleration-stage sensors.
    ws.sensor_cache.flg_rnepost = false;
    if !skip_sensors && let Some(suite) = config.sensors {
        let mut s_in = SensorInputs::minimal(
            state.time,
            config.base,
            &state.qpos,
            &state.qvel,
            qacc,
            config.gravity_world,
            &ws.kinematics,
        );
        s_in.magnetic_world = suite.magnetic_world;
        s_in.xfrc_applied_body = &ws.xfrc_body_scratch;
        s_in.contacts = &ws.sensor_contacts;
        s_in.actuator_pos = &ws.act_pos[..nact];
        s_in.actuator_vel = &ws.act_vel[..nact];
        s_in.actuator_frc = &ws.act_frc[..nact];
        s_in.qfrc_actuator = &ws.qfrc_act;
        let _ = evaluate_stage(
            model,
            suite.scene,
            &s_in,
            suite.bindings,
            SensorStage::Acc,
            &mut ws.sensor_cache,
            &mut ws.sensordata[..sensor_dim],
        )?;
    }

    Ok(InverseSkipReceipt {
        skip_stage,
        sensors_skipped: skip_sensors,
        actuation_subtracted: subtract_actuation,
        backend: ws.cached_backend,
        constraint_rows: nc + ws.fric_meta.iter().map(|f| f.dim.dim()).sum::<usize>(),
        active_constraints,
        gyro_patches_applied,
    })
}

/// Configuration for closed-form inverse-dynamics finite-difference Jacobians [`inverse_fd`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InverseFdOptions {
    /// Finite-difference perturbation step `eps > 0` (default [`DEFAULT_FD_EPS`] = `1e-6`).
    pub eps: f64,
    /// When `false` (default, matching MuJoCo `mjd_inverseFD`), uses one-sided forward FD;
    /// when `true`, uses two-sided centered FD (`O(eps^2)` accuracy).
    pub centered: bool,
    /// When `true` (MuJoCo `flg_actuation`), differentiates `qfrc_inverse - qfrc_actuator`.
    pub subtract_actuation: bool,
    /// When `true` (default), skips `Velocity` for `qacc` probes and `Position` for `qvel` probes.
    pub skip_stages: bool,
    /// Force sensor evaluation off even when `config.sensors` is `Some`.
    pub skip_sensors: bool,
    /// Compute `DfDq` (`nv × nv`, row `i` = `∂f / ∂q_i`).
    pub df_dq: bool,
    /// Compute `DfDv` (`nv × nv`, row `i` = `∂f / ∂v_i`).
    pub df_dv: bool,
    /// Compute `DfDa` (`nv × nv`, row `i` = `∂f / ∂a_i`).
    pub df_da: bool,
    /// Compute `DsDq` (`nv × ns`, row `i` = `∂s / ∂q_i`).
    pub ds_dq: bool,
    /// Compute `DsDv` (`nv × ns`, row `i` = `∂s / ∂v_i`).
    pub ds_dv: bool,
    /// Compute `DsDa` (`nv × ns`, row `i` = `∂s / ∂a_i`).
    pub ds_da: bool,
    /// Compute `DmDq` (`nv × mass_nnz`, row `i` = `∂M_sparse / ∂q_i` in `TreeSparsityPattern` order).
    pub dm_dq: bool,
}

impl Default for InverseFdOptions {
    fn default() -> Self {
        Self {
            eps: DEFAULT_FD_EPS,
            centered: false,
            subtract_actuation: false,
            skip_stages: true,
            skip_sensors: false,
            df_dq: true,
            df_dv: true,
            df_da: true,
            ds_dq: false,
            ds_dv: false,
            ds_da: false,
            dm_dq: false,
        }
    }
}

/// Stage-skipping call counts collected during [`inverse_fd`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InverseFdTelemetry {
    /// Count of [`StepStage::None`] calls executed (base + `qpos` probes, or all when unskipped).
    pub stage_none_calls: usize,
    /// Count of [`StepStage::Position`] calls executed (`qvel` probes when `skip_stages == true`).
    pub stage_pos_calls: usize,
    /// Count of [`StepStage::Velocity`] calls executed (`qacc` probes when `skip_stages == true`).
    pub stage_vel_calls: usize,
}

/// Result of [`inverse_fd`] matching MuJoCo `mjd_inverseFD` layout (`nv × output_dim`,
/// where row `i` holds the derivative with respect to perturbation `i`).
#[derive(Clone, Debug, PartialEq)]
pub struct InverseFdResult {
    /// Generalized velocity / tangent dimension `nv`.
    pub nv: usize,
    /// Flattened sensor vector dimension `ns`.
    pub ns: usize,
    /// Number of stored nonzeros in the tree-sparse mass matrix `M` (`pattern.nnz()`).
    pub mass_nnz: usize,
    /// `∂qfrc_inv / ∂qpos` in row-major `nv × nv` (`row i` = derivative w.r.t. tangent coord `i`).
    pub df_dq: Option<Vec<f64>>,
    /// `∂qfrc_inv / ∂qvel` in row-major `nv × nv`.
    pub df_dv: Option<Vec<f64>>,
    /// `∂qfrc_inv / ∂qacc` in row-major `nv × nv` (equals `Mtilde + J_activeᵀ R_eff⁻¹ J_active`!).
    pub df_da: Option<Vec<f64>>,
    /// `∂sensordata / ∂qpos` in row-major `nv × ns`.
    pub ds_dq: Option<Vec<f64>>,
    /// `∂sensordata / ∂qvel` in row-major `nv × ns`.
    pub ds_dv: Option<Vec<f64>>,
    /// `∂sensordata / ∂qacc` in row-major `nv × ns`.
    pub ds_da: Option<Vec<f64>>,
    /// `∂M_tree_sparse / ∂qpos` in row-major `nv × mass_nnz`.
    pub dm_dq: Option<Vec<f64>>,
    /// Stage-skipping execution telemetry.
    pub telemetry: InverseFdTelemetry,
}

/// Closed-form finite-differenced inverse-dynamics Jacobians matching MuJoCo
/// `mjd_inverseFD` (`engine_derivative_fd.c:697-831`), executing **zero iterative
/// constraint solves** and exploiting stage-skipping across `qacc` (`Velocity`),
/// `qvel` (`Position`), and `qpos` (`None`).
///
/// Restores `state.qpos` and `state.qvel` bit-identically before returning (including on error).
///
/// # Errors
/// Refuses non-positive/non-finite `eps`, delayed history (`nhistory > 0`), sleeping
/// trees, invalid `qacc`, or any propagated [`inverse_skip`] error.
#[allow(clippy::too_many_lines)]
pub fn inverse_fd(
    model: &ArticulatedModel,
    state: &mut StepSkipState,
    qacc: &[f64],
    config: &StepSkipConfig<'_>,
    options: &InverseFdOptions,
    ws: &mut StepSkipWorkspace,
) -> Result<InverseFdResult, DerivativeError> {
    if !options.eps.is_finite() || options.eps <= 0.0 {
        return Err(DerivativeError::InvalidParameter {
            field: "inverse_fd.eps",
            value: options.eps,
        });
    }
    if !state.history.is_empty() {
        return Err(DerivativeError::DelaysUnsupported {
            nhistory: state.history.len(),
        });
    }
    if let Some(awake) = config.tree_awake
        && let Some(tree) = awake.iter().position(|&a| !a)
    {
        return Err(DerivativeError::SleepUnsupported { tree });
    }

    let nv = model.dof_count();
    let ns = config.sensors.map_or(0, |suite| total_sensor_dim(suite.bindings));
    let mass_nnz = ws.raw_mass.values().len();
    check_len("inverse_fd.qacc", qacc.len(), nv)?;
    check_slice_finite("inverse_fd.qacc", qacc)?;

    let want_ds_dq = !options.skip_sensors && options.ds_dq && ns > 0;
    let want_ds_dv = !options.skip_sensors && options.ds_dv && ns > 0;
    let want_ds_da = !options.skip_sensors && options.ds_da && ns > 0;
    let skip_sensors = !(want_ds_dq || want_ds_dv || want_ds_da);

    let saved_qpos = state.qpos.clone();
    let saved_qvel = state.qvel.clone();
    let eps = options.eps;
    let centered = options.centered;
    let sub_act = options.subtract_actuation;

    let mut telemetry = InverseFdTelemetry::default();
    let mut force_base = vec![0.0_f64; nv];
    let mut force_plus = vec![0.0_f64; nv];
    let mut force_minus = vec![0.0_f64; nv];
    let mut sensor_base = if skip_sensors { Vec::new() } else { vec![0.0_f64; ns] };
    let mut sensor_plus = if skip_sensors { Vec::new() } else { vec![0.0_f64; ns] };
    let mut sensor_minus = if skip_sensors { Vec::new() } else { vec![0.0_f64; ns] };
    let mut mass_base = if options.dm_dq {
        vec![0.0_f64; mass_nnz]
    } else {
        Vec::new()
    };
    let mut mass_plus = if options.dm_dq {
        vec![0.0_f64; mass_nnz]
    } else {
        Vec::new()
    };
    let mut mass_minus = if options.dm_dq && centered {
        vec![0.0_f64; mass_nnz]
    } else {
        Vec::new()
    };

    let mut df_dq = options.df_dq.then(|| vec![0.0_f64; nv * nv]);
    let mut df_dv = options.df_dv.then(|| vec![0.0_f64; nv * nv]);
    let mut df_da = options.df_da.then(|| vec![0.0_f64; nv * nv]);
    let mut ds_dq = want_ds_dq.then(|| vec![0.0_f64; nv * ns]);
    let mut ds_dv = want_ds_dv.then(|| vec![0.0_f64; nv * ns]);
    let mut ds_da = want_ds_da.then(|| vec![0.0_f64; nv * ns]);
    let mut dm_dq = options.dm_dq.then(|| vec![0.0_f64; nv * mass_nnz]);

    let body: Result<(), DerivativeError> = (|| {
        // 0. Center evaluation at StepStage::None (primes Position & Velocity caches).
        let _ = inverse_skip(
            model,
            state,
            qacc,
            config,
            StepStage::None,
            skip_sensors,
            sub_act,
            ws,
            &mut force_base,
        )?;
        telemetry.stage_none_calls += 1;
        if !skip_sensors {
            sensor_base.copy_from_slice(&ws.sensordata[..ns]);
        }
        if options.dm_dq {
            mass_base.copy_from_slice(ws.raw_mass.values());
        }

        // 1. Acceleration derivatives (skip = StepStage::Velocity).
        if options.df_da || want_ds_da {
            let stage = if options.skip_stages {
                StepStage::Velocity
            } else {
                StepStage::None
            };
            let mut qacc_buf = qacc.to_vec();
            for i in 0..nv {
                let orig = qacc_buf[i];
                qacc_buf[i] = orig + eps;
                let _ = inverse_skip(
                    model,
                    state,
                    &qacc_buf,
                    config,
                    stage,
                    skip_sensors,
                    sub_act,
                    ws,
                    &mut force_plus,
                )?;
                if stage == StepStage::Velocity {
                    telemetry.stage_vel_calls += 1;
                } else {
                    telemetry.stage_none_calls += 1;
                }
                if want_ds_da {
                    sensor_plus.copy_from_slice(&ws.sensordata[..ns]);
                }

                if centered {
                    qacc_buf[i] = orig - eps;
                    let _ = inverse_skip(
                        model,
                        state,
                        &qacc_buf,
                        config,
                        stage,
                        skip_sensors,
                        sub_act,
                        ws,
                        &mut force_minus,
                    )?;
                    if stage == StepStage::Velocity {
                        telemetry.stage_vel_calls += 1;
                    } else {
                        telemetry.stage_none_calls += 1;
                    }
                    if want_ds_da {
                        sensor_minus.copy_from_slice(&ws.sensordata[..ns]);
                    }
                }
                qacc_buf[i] = orig;

                if let Some(ref mut out) = df_da {
                    let row = &mut out[i * nv..(i + 1) * nv];
                    if centered {
                        let inv_2eps = 0.5 / eps;
                        for k in 0..nv {
                            row[k] = (force_plus[k] - force_minus[k]) * inv_2eps;
                        }
                    } else {
                        let inv_eps = 1.0 / eps;
                        for k in 0..nv {
                            row[k] = (force_plus[k] - force_base[k]) * inv_eps;
                        }
                    }
                }
                if let Some(ref mut out) = ds_da {
                    let row = &mut out[i * ns..(i + 1) * ns];
                    if centered {
                        let inv_2eps = 0.5 / eps;
                        for k in 0..ns {
                            row[k] = (sensor_plus[k] - sensor_minus[k]) * inv_2eps;
                        }
                    } else {
                        let inv_eps = 1.0 / eps;
                        for k in 0..ns {
                            row[k] = (sensor_plus[k] - sensor_base[k]) * inv_eps;
                        }
                    }
                }
            }
        }

        // 2. Velocity derivatives (skip = StepStage::Position).
        if options.df_dv || want_ds_dv {
            let stage = if options.skip_stages {
                StepStage::Position
            } else {
                StepStage::None
            };
            for i in 0..nv {
                let orig = state.qvel[i];
                state.qvel[i] = orig + eps;
                let _ = inverse_skip(
                    model,
                    state,
                    qacc,
                    config,
                    stage,
                    skip_sensors,
                    sub_act,
                    ws,
                    &mut force_plus,
                )?;
                if stage == StepStage::Position {
                    telemetry.stage_pos_calls += 1;
                } else {
                    telemetry.stage_none_calls += 1;
                }
                if want_ds_dv {
                    sensor_plus.copy_from_slice(&ws.sensordata[..ns]);
                }

                if centered {
                    state.qvel[i] = orig - eps;
                    let _ = inverse_skip(
                        model,
                        state,
                        qacc,
                        config,
                        stage,
                        skip_sensors,
                        sub_act,
                        ws,
                        &mut force_minus,
                    )?;
                    if stage == StepStage::Position {
                        telemetry.stage_pos_calls += 1;
                    } else {
                        telemetry.stage_none_calls += 1;
                    }
                    if want_ds_dv {
                        sensor_minus.copy_from_slice(&ws.sensordata[..ns]);
                    }
                }
                state.qvel[i] = orig;

                if let Some(ref mut out) = df_dv {
                    let row = &mut out[i * nv..(i + 1) * nv];
                    if centered {
                        let inv_2eps = 0.5 / eps;
                        for k in 0..nv {
                            row[k] = (force_plus[k] - force_minus[k]) * inv_2eps;
                        }
                    } else {
                        let inv_eps = 1.0 / eps;
                        for k in 0..nv {
                            row[k] = (force_plus[k] - force_base[k]) * inv_eps;
                        }
                    }
                }
                if let Some(ref mut out) = ds_dv {
                    let row = &mut out[i * ns..(i + 1) * ns];
                    if centered {
                        let inv_2eps = 0.5 / eps;
                        for k in 0..ns {
                            row[k] = (sensor_plus[k] - sensor_minus[k]) * inv_2eps;
                        }
                    } else {
                        let inv_eps = 1.0 / eps;
                        for k in 0..ns {
                            row[k] = (sensor_plus[k] - sensor_base[k]) * inv_eps;
                        }
                    }
                }
            }
        }

        // 3. Position derivatives (skip = StepStage::None, Lie-manifold qpos nudge).
        if options.df_dq || want_ds_dq || options.dm_dq {
            let mut dpos = vec![0.0_f64; nv];
            for i in 0..nv {
                dpos[i] = 1.0;
                integrate_pos_into(model, &saved_qpos, &dpos, eps, &mut state.qpos)?;
                let _ = inverse_skip(
                    model,
                    state,
                    qacc,
                    config,
                    StepStage::None,
                    skip_sensors,
                    sub_act,
                    ws,
                    &mut force_plus,
                )?;
                telemetry.stage_none_calls += 1;
                if want_ds_dq {
                    sensor_plus.copy_from_slice(&ws.sensordata[..ns]);
                }
                if options.dm_dq {
                    mass_plus.copy_from_slice(ws.raw_mass.values());
                }

                if centered {
                    integrate_pos_into(model, &saved_qpos, &dpos, -eps, &mut state.qpos)?;
                    let _ = inverse_skip(
                        model,
                        state,
                        qacc,
                        config,
                        StepStage::None,
                        skip_sensors,
                        sub_act,
                        ws,
                        &mut force_minus,
                    )?;
                    telemetry.stage_none_calls += 1;
                    if want_ds_dq {
                        sensor_minus.copy_from_slice(&ws.sensordata[..ns]);
                    }
                    if options.dm_dq {
                        mass_minus.copy_from_slice(ws.raw_mass.values());
                    }
                }
                dpos[i] = 0.0;
                state.qpos.copy_from_slice(&saved_qpos);

                if let Some(ref mut out) = df_dq {
                    let row = &mut out[i * nv..(i + 1) * nv];
                    if centered {
                        let inv_2eps = 0.5 / eps;
                        for k in 0..nv {
                            row[k] = (force_plus[k] - force_minus[k]) * inv_2eps;
                        }
                    } else {
                        let inv_eps = 1.0 / eps;
                        for k in 0..nv {
                            row[k] = (force_plus[k] - force_base[k]) * inv_eps;
                        }
                    }
                }
                if let Some(ref mut out) = ds_dq {
                    let row = &mut out[i * ns..(i + 1) * ns];
                    if centered {
                        let inv_2eps = 0.5 / eps;
                        for k in 0..ns {
                            row[k] = (sensor_plus[k] - sensor_minus[k]) * inv_2eps;
                        }
                    } else {
                        let inv_eps = 1.0 / eps;
                        for k in 0..ns {
                            row[k] = (sensor_plus[k] - sensor_base[k]) * inv_eps;
                        }
                    }
                }
                if let Some(ref mut out) = dm_dq {
                    let row = &mut out[i * mass_nnz..(i + 1) * mass_nnz];
                    if centered {
                        let inv_2eps = 0.5 / eps;
                        for k in 0..mass_nnz {
                            row[k] = (mass_plus[k] - mass_minus[k]) * inv_2eps;
                        }
                    } else {
                        let inv_eps = 1.0 / eps;
                        for k in 0..mass_nnz {
                            row[k] = (mass_plus[k] - mass_base[k]) * inv_eps;
                        }
                    }
                }
            }
        }

        Ok(())
    })();

    state.qpos.copy_from_slice(&saved_qpos);
    state.qvel.copy_from_slice(&saved_qvel);
    body?;

    Ok(InverseFdResult {
        nv,
        ns,
        mass_nnz,
        df_dq,
        df_dv,
        df_da,
        ds_dq,
        ds_dv,
        ds_da,
        dm_dq,
        telemetry,
    })
}
