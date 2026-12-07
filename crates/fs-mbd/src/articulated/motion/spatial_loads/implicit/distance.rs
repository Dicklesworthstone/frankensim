//! Rigid distance and material-point coincidence loops on the original tree.
//!
//! An objective initial constraint impulse and the original implicit midpoint are
//! solved together for endpoint position closure. A second constraint impulse at
//! that endpoint enforces tangency with the original free-floating mass action.
//! Both impulses retain their actual quadratic work; no position is snapped and
//! no finite-step constraint work is labelled heat or silently discarded.
//!
//! This uses the SHAKE/RATTLE position/hidden-constraint construction described
//! by McLachlan et al., <https://arxiv.org/abs/1207.3367>. The underlying native
//! Lie midpoint is not asserted symplectic, so this composition makes no such
//! claim. Only regular independent constraint rows are admitted. Point closure
//! uses `g = R_A^T (x_B-x_A)`, not three zero-length distance constraints. Its
//! exact differential supplies the A-side geometric couple away from closure.

/// Mixed material/joint impulse events with a fixed or driven support.
#[path = "distance/prescribed.rs"]
pub mod prescribed;

use super::super::MaterialPoint;
use super::super::bushing::coupled::CoupledSpatialBushing;
use super::super::bushing::{self, BushingLaw, SpatialBushing};
use super::{
    ArticulatedModel, Cell, EffortLaw, FallibleFiniteDifference, FiniteDifferenceError, ForcingLaw,
    FreeFloatingBaseState, FreeFloatingMotionError, FreeFloatingMotionState, ImplicitSpatialConfig,
    ImplicitSpatialError, MAX_FREE_FLOATING_STEP_LINKS, MidpointEquations, MidpointInitial,
    MomentumMap, NewtonKrylovConfig, NewtonKrylovState, NewtonReport, RefCell, SpatialMotionLoads,
    SpatialMotionStep, Vec3, advance, finish_midpoint, poll, validate_config,
    validate_external_wrenches, validate_forward_dynamics_header, validate_slice,
};
use crate::articulated::motion::reconfigure::constraints::{
    ConstraintError, JointConstraint, admit_constraints, apply_rows,
};
use crate::articulated::motion::sum_products;
use crate::articulated::{
    ArticulatedError, BaseState, FreeFloatingImpulseResponse, JointKind, Kinematics,
    apply_free_floating_impulses, forward_kinematics, free_floating_impulse_delta,
    solve_floating_base_system,
};
use fs_ga::{GaError, Se3, Twist, Wrench};
use fs_la::factor::{Cholesky, cholesky};
use fs_math::dd::Dd;

/// Bound on simultaneous independent scalar rows: a point closure consumes three
/// (`Vec`-backed; no row-sized stack arrays).
pub const MAX_BILATERAL_ROWS: usize = 256;

/// Bound on simultaneous independently reacting distance loops.
pub const MAX_DISTANCE_LOOPS: usize = MAX_BILATERAL_ROWS;

/// A positive rigid separation between two distinct original link material points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceLoop {
    /// First endpoint, unchanged in its link frame.
    pub a: MaterialPoint,
    /// Second endpoint on a different link.
    pub b: MaterialPoint,
    /// Required finite positive distance in metres.
    pub length_m: f64,
}

/// Coincidence of two material points, with all relative rotations unrestricted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointCoincidenceLoop {
    /// First endpoint and the material frame in which the three rows are expressed.
    pub a: MaterialPoint,
    /// Second endpoint on a different original link.
    pub b: MaterialPoint,
}

/// One rigid loop, in caller order, participating in the same simultaneous solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BilateralLoop {
    /// One positive scalar separation constraint.
    Distance(DistanceLoop),
    /// Three objective material-frame components of a spherical/ball closure.
    PointCoincidence(PointCoincidenceLoop),
}

impl BilateralLoop {
    fn rows(self) -> usize {
        match self {
            Self::Distance(_) => 1,
            Self::PointCoincidence(_) => 3,
        }
    }

    fn endpoints(self) -> [MaterialPoint; 2] {
        match self {
            Self::Distance(c) => [c.a, c.b],
            Self::PointCoincidence(c) => [c.a, c.b],
        }
    }
}

/// Interpretation of one flattened residual and reaction-impulse coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BilateralRow {
    /// Original caller loop index.
    pub constraint: usize,
    /// `None` for distance; `Some(0..=2)` for the A-material-frame x/y/z axis.
    pub component: Option<usize>,
}

/// Both objective coordinates and actual physical endpoint observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointClosureResidual {
    /// Original caller loop index.
    pub constraint: usize,
    /// `R_A^T (x_B-x_A)`, in metres.
    pub separation_a_m: Vec3,
    /// `R_A^T (v_B-v_A-omega_A cross (x_B-x_A))`, in m/s.
    pub separation_rate_a_mps: Vec3,
    /// Actual `x_B-x_A` in world coordinates, computed without common translation.
    pub separation_world_m: Vec3,
    /// Actual `v_B-v_A` in world coordinates, including common angular motion.
    pub relative_velocity_world_mps: Vec3,
}

/// Nonlinear work, physical constraint tolerances and regularity admission.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BilateralLoopConfig {
    /// Existing scaled-rate solve policy. Its evaluation cap includes the
    /// coupled solve's stencils and its actual initial-impulse verification.
    pub nonlinear: ImplicitSpatialConfig,
    /// Maximum initial/final distance error or point separation norm, in metres.
    pub position_tolerance_m: f64,
    /// Maximum distance rate, point-coordinate rate norm AND actual point
    /// relative-velocity norm at the initial/final configuration, in m/s.
    pub velocity_tolerance_mps: f64,
    /// Minimum mobility/free-body ratio and squared Cholesky pivot of the
    /// unit-diagonal mobility, in [4096*EPSILON,1).
    /// This is a floating regularity admission, not a certified condition bound.
    pub minimum_scaled_pivot: f64,
}

impl Default for BilateralLoopConfig {
    fn default() -> Self {
        Self {
            nonlinear: ImplicitSpatialConfig::default(),
            position_tolerance_m: 1.0e-9,
            velocity_tolerance_mps: 1.0e-9,
            minimum_scaled_pivot: 1.0e-10,
        }
    }
}

/// Controls for the distance-only specialization of the common loop engine.
pub type DistanceLoopConfig = BilateralLoopConfig;

/// Geometry and regularity admission for one fixed-configuration impulse event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BilateralImpulseConfig {
    /// Maximum distance error or point separation norm, in metres.
    pub position_tolerance_m: f64,
    /// Maximum objective and physical point-relative speed, in m/s.
    pub velocity_tolerance_mps: f64,
    /// Original unit-diagonal mobility pivot and free-endpoint response floor.
    /// Must be in [4096*EPSILON, 1); this is a numerical regularity admission.
    pub minimum_scaled_pivot: f64,
}

impl Default for BilateralImpulseConfig {
    fn default() -> Self {
        let config = BilateralLoopConfig::default();
        Self {
            position_tolerance_m: config.position_tolerance_m,
            velocity_tolerance_mps: config.velocity_tolerance_mps,
            minimum_scaled_pivot: config.minimum_scaled_pivot,
        }
    }
}

/// One actual summed source/reaction event on an already assembled mechanism.
///
/// Positions are unchanged. Constraint-only wrenches and joint impulses retain
/// the original native coordinates; their work is already included in the
/// original impulse receipt, not an additional source or inferred heat.
#[derive(Debug, Clone, PartialEq)]
pub struct BilateralImpulseResponse<I = FreeFloatingImpulseResponse> {
    pub impulse: I,
    /// Flattened body-loop row interpretation; joint rows remain separate.
    pub rows: Vec<BilateralRow>,
    /// Body-loop impulses in N s, in the fixed event's material coordinates.
    pub loop_multipliers_ns: Vec<f64>,
    /// Joint-row impulses: N m s for Angle, N s for Length.
    pub joint_multipliers: Vec<f64>,
    /// Constraint-only spatial impulses about native link origins/axes.
    pub constraint_body_impulses: Vec<Wrench>,
    /// Constraint-only A^T lambda in native compact joint coordinates.
    pub constraint_joint_impulses: Vec<f64>,
    /// Actual fixed-configuration body-row gaps in metres.
    pub position_residual_m: Vec<f64>,
    pub velocity_residual_before_mps: Vec<f64>,
    pub velocity_residual_after_mps: Vec<f64>,
    pub point_residual_before: Vec<PointClosureResidual>,
    pub point_residual_after: Vec<PointClosureResidual>,
    /// Joint-row observations retain their original Angle/Length units.
    pub joint_position_residuals: Vec<f64>,
    pub joint_velocity_residuals_before: Vec<f64>,
    pub joint_velocity_residuals_after: Vec<f64>,
    /// Minimum resolved normalized Cholesky pivot; one for no constraints.
    pub minimum_scaled_pivot: f64,
    /// Numerical reciprocal infinity-norm condition of the normalized mobility.
    /// Estimated with the original retained Cholesky unit-RHS solves.
    pub reciprocal_condition: f64,
    /// Actual source impulses paired with mean native pre/post velocities, J.
    pub source_work_j: f64,
    /// Actual summed constraint wrenches/joint impulses at those same means, J.
    pub constraint_work_j: f64,
    /// Objective lambda dot mean row rates, J. This separately observes rounding
    /// in the spatial wrench lift; it is not substituted for actual wrench work.
    pub row_constraint_work_j: f64,
    /// Original applied body/joint work minus the two actual component works, J.
    /// Prescribed support work remains in its native receipt, outside this
    /// partition. Retains rounding in summed impulses and public work receipts.
    pub work_partition_residual_j: f64,
}

/// One position/velocity-admitted constrained step, including both impulse events.
#[derive(Debug, Clone, PartialEq)]
pub struct BilateralLoopStep {
    /// Canonical final constrained state; use this for the next step.
    pub state_after: FreeFloatingMotionState,
    /// Native smooth part between the initial and final constraint impulses.
    /// Its state is the intermediate endpoint BEFORE final tangent correction.
    pub midpoint: SpatialMotionStep,
    /// Actual native initial constraint impulse response, with quadratic work.
    pub initial_reaction: FreeFloatingImpulseResponse,
    /// Actual native final tangent impulse response, with quadratic work.
    pub final_reaction: FreeFloatingImpulseResponse,
    /// Flattened row interpretation for all residual and scalar impulse vectors.
    pub rows: Vec<BilateralRow>,
    /// Initial impulse per row, N s. Positive distance impulse pushes apart;
    /// point components give the impulse on B in A's initial material frame.
    pub initial_impulse_ns: Vec<f64>,
    /// Endpoint impulse per row, N s, using A's ENDPOINT material frame.
    pub final_impulse_ns: Vec<f64>,
    /// Actual initial signed length or A-frame point-component residuals, metres.
    pub position_residual_before_m: Vec<f64>,
    /// Actual final row residuals, metres; positions are never projected.
    pub position_residual_after_m: Vec<f64>,
    /// Actual initial objective row rates, m/s.
    pub velocity_residual_before_mps: Vec<f64>,
    /// Actual final objective row rates, m/s.
    pub velocity_residual_after_mps: Vec<f64>,
    /// Initial objective and physical observations, in point-loop caller order.
    pub point_residual_before: Vec<PointClosureResidual>,
    /// Corresponding endpoint observations; both physical and objective rates pass.
    pub point_residual_after: Vec<PointClosureResidual>,
    /// Initial A-side `-(x_B-x_A) cross impulse_on_B`, in world N m s,
    /// in point-loop caller order. This is part of the constraint impulse.
    pub initial_geometric_couple_impulse_world: Vec<Vec3>,
    /// Corresponding endpoint geometric couples in the endpoint configuration.
    pub final_geometric_couple_impulse_world: Vec<Vec3>,
    /// Initial geometric-couple work at actual midpoint event angular velocities,
    /// J; already included in `constraint_impulse_work`, not additional work.
    pub initial_geometric_couple_work: f64,
    /// Corresponding endpoint geometric-couple work, J.
    pub final_geometric_couple_work: f64,
    /// Minimum admitted unit-diagonal mobility pivot at the initial configuration.
    pub initial_scaled_pivot: f64,
    /// The corresponding endpoint admission; no constraint may silently disappear.
    pub final_scaled_pivot: f64,
    /// Coupled position/midpoint solve report, with the actual impulse rechecked.
    pub nonlinear: NewtonReport,
    /// All nonlinear stage evaluations including directional-difference probes.
    pub residual_evaluations: usize,
    /// Sum of the actual initial/final impulse work, J. Ideal continuous
    /// constraints do zero work, but this finite-step defect is not assumed zero.
    pub constraint_impulse_work: f64,
    /// Actual change of kinetic+finite-spring storage plus damping loss minus
    /// actuator/external work, J. Includes constraint-work and integration defects.
    pub mechanical_work_residual: f64,
    /// Actual net linear momentum change minus the external smooth impulse, N s.
    pub linear_momentum_residual_world: Vec3,
    /// Actual orbital-plus-spin change minus the external smooth impulse, N m s.
    pub angular_momentum_residual_world: Vec3,
    /// Actual native summed reaction linear impulse, including floating defects.
    pub reaction_linear_impulse_world: Vec3,
    /// Actual native summed reaction angular impulse about the world origin.
    /// Objective constraints give zero in exact arithmetic, also off manifold.
    pub reaction_angular_impulse_world: Vec3,
    /// Linear momentum defect after also subtracting the actual reaction impulse.
    pub linear_momentum_balance_residual_world: Vec3,
    /// Angular momentum defect after also subtracting the actual reaction impulse.
    pub angular_momentum_balance_residual_world: Vec3,
}

/// One simultaneous body-loop/constant-joint step.
///
/// Body-loop vectors retain their original metre/N s coordinates. These extra
/// vectors follow the supplied joint-row order and its declared Angle/Length
/// units. Both native impulse receipts and their total work in `bilateral`
/// already include the joint reactions and every body/joint cross term.
#[derive(Debug, Clone, PartialEq)]
pub struct MixedBilateralLoopStep {
    pub bilateral: BilateralLoopStep,
    /// Initial A^T multiplier coordinates: N m s for Angle, N s for Length.
    pub initial_joint_multipliers: Vec<f64>,
    /// Corresponding final multipliers at the actual endpoint configuration.
    pub final_joint_multipliers: Vec<f64>,
    /// Actual summed initial A^T lambda in compact native joint order.
    pub initial_joint_impulse: Vec<f64>,
    /// Actual summed final A^T lambda in compact native joint order.
    pub final_joint_impulse: Vec<f64>,
    /// Actual A q - b at the two independently admitted configurations.
    pub joint_position_residuals_before: Vec<f64>,
    pub joint_position_residuals_after: Vec<f64>,
    /// Actual A qdot at the two independently admitted physical states.
    pub joint_velocity_residuals_before: Vec<f64>,
    pub joint_velocity_residuals_after: Vec<f64>,
    /// Joint impulse paired with the actual mean pre/post event rates, J.
    /// This is INCLUDED in bilateral.constraint_impulse_work, not extra work.
    pub initial_joint_reaction_work_j: f64,
    /// Corresponding endpoint joint work, also included in the total.
    pub final_joint_reaction_work_j: f64,
}

/// Closed-mechanism motion driven by an actual implicit environmental law.
#[derive(Debug, Clone, PartialEq)]
pub struct ForcedBilateralLoopStep<S = BilateralLoopStep> {
    /// Original loop state, native impulse responses and physical accounts.
    pub step: S,
    /// Accepted complete midpoint after independently reapplying the actual
    /// summed initial constraint impulse. The forcing law was last sampled here.
    pub midpoint_state: FreeFloatingMotionState,
    /// Trial minus momentum-derived midpoint COM velocity, in world m/s.
    /// Its angular-origin contribution remains in the native smooth finalizer.
    pub com_velocity_residual_world: Vec3,
}

impl ForcedBilateralLoopStep<MixedBilateralLoopStep> {
    fn without_joint_rows(self) -> ForcedBilateralLoopStep {
        ForcedBilateralLoopStep {
            step: self.step.bilateral,
            midpoint_state: self.midpoint_state,
            com_velocity_residual_world: self.com_velocity_residual_world,
        }
    }
}

/// Result of the distance-only specialization; point-specific vectors are empty.
pub type DistanceLoopStep = BilateralLoopStep;

/// Atomic refusal: no state, arbitrary dependent reaction or clipped pose is returned.
#[derive(Debug, Clone, PartialEq)]
pub enum BilateralLoopError {
    /// Malformed loop, controls, count or nonfinite arithmetic.
    Invalid(&'static str),
    /// Original force/dynamics/nonlinear/budget/cancellation refusal.
    Motion(ImplicitSpatialError),
    /// Original prescribed-base dynamics, path, forcing or midpoint refusal.
    SupportedMotion(super::super::prescribed::implicit::ImplicitPrescribedSpatialError),
    /// Input or endpoint is outside the admitted constraint position tolerance.
    Position {
        /// `initial` or `endpoint`.
        stage: &'static str,
        /// Flattened row index; a point norm reports its first row.
        constraint: usize,
        /// Actual signed distance/component error or point separation norm, m.
        residual_m: f64,
    },
    /// Initial or final velocity is not tangent within the requested tolerance.
    Velocity {
        /// `initial` or `endpoint`.
        stage: &'static str,
        /// Flattened row index; a point norm reports its first row.
        constraint: usize,
        /// Actual objective rate component or point-coordinate rate norm, m/s.
        residual_mps: f64,
    },
    /// Objective tangency alone does not hide a physical finite-gap spin velocity.
    PointVelocity {
        /// `initial` or `endpoint`.
        stage: &'static str,
        /// Original caller loop index.
        constraint: usize,
        /// Actual world-space relative velocity, m/s.
        relative_velocity_world_mps: Vec3,
    },
    /// Dependent, singular, insufficiently regular or nonreciprocal mobility.
    /// This lane refuses instead of assigning an arbitrary redundant reaction.
    Mobility {
        /// `initial` or `endpoint`.
        stage: &'static str,
        /// First refused flattened row/pivot in the supplied order.
        constraint: usize,
        /// Concrete floating admission that failed.
        reason: &'static str,
    },
}

/// Refusals shared with the distance-only specialization.
pub type DistanceLoopError = BilateralLoopError;

impl core::fmt::Display for DistanceLoopError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "articulated bilateral loop: {self:?}")
    }
}
impl std::error::Error for DistanceLoopError {}
impl From<ImplicitSpatialError> for DistanceLoopError {
    fn from(value: ImplicitSpatialError) -> Self {
        Self::Motion(value)
    }
}
impl From<FreeFloatingMotionError> for DistanceLoopError {
    fn from(value: FreeFloatingMotionError) -> Self {
        Self::Motion(value.into())
    }
}
impl From<ArticulatedError> for DistanceLoopError {
    fn from(value: ArticulatedError) -> Self {
        Self::Motion(value.into())
    }
}
impl From<ConstraintError> for DistanceLoopError {
    fn from(value: ConstraintError) -> Self {
        match value {
            ConstraintError::Cancelled => FreeFloatingMotionError::Cancelled.into(),
            other => Self::Motion(other.into()),
        }
    }
}
impl From<GaError> for DistanceLoopError {
    fn from(value: GaError) -> Self {
        Self::Motion(value.into())
    }
}

/// Advance a closed tree with regular internal rigid distance loops.
///
/// Initial positions AND velocities must satisfy the declared constraints. The
/// first central impulses and native midpoint rates are simultaneous unknowns;
/// the endpoint tangent solve uses the full free-floating mobility, including
/// base recoil, all joints, off-centre arms and complete inertia tensors. Both
/// impulse applications use the original owner. No mass is clamped or replaced
/// by a penalty spring. Forces, finite springs and dampers retain their separate
/// storage/work account from the unconstrained lane.
///
/// At most [`MAX_DISTANCE_LOOPS`] (256) independent distance loops and 4096 links are admitted. Cached
/// initial inverse-mass columns cost O(loops*links), with O(loops*joints) storage;
/// each coupled residual adds one original FK pass to the native midpoint work.
/// The endpoint solves only a loops-by-loops SPD mobility. No dense generalized
/// mass/Jacobian matrix or nested nonlinear integration is introduced.
///
/// Returned endpoint residuals are floating observations, not a state enclosure.
/// Intermediate drift states need not lie on the manifold. There is no collision
/// detection, general nonlinear joint/gear loops, nonholonomic rolling, automatic assembly,
/// redundancy resolution, branch certificate or adjoint. Numerical constraint
/// work remains visible; no general symplecticity or energy-exactness is claimed.
pub fn step_free_floating_distance_loops(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[DistanceLoop],
    duration: f64,
    config: DistanceLoopConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<DistanceLoopStep, DistanceLoopError> {
    step_free_floating_distance_loops_with_bushings(
        model,
        state,
        loads,
        loops,
        &[],
        duration,
        config,
        cancelled,
    )
}

/// Advance the same rigid loops together with finite spatial bushings.
///
/// Both finite bushing strains/rates and rigid loop reactions use the original
/// tree at the simultaneous stage. All bushing storage, loss and internal work
/// is included in `midpoint` and the complete mechanical-work residual. A rigid
/// distance does not turn the bushing into a penalty constraint or erase its
/// tangential/rotational mechanics. An empty bushing slice is exactly the plain
/// distance-loop operation. All of that operation's limits and refusals apply.
pub fn step_free_floating_distance_loops_with_bushings(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[DistanceLoop],
    bushings: &[SpatialBushing],
    duration: f64,
    config: DistanceLoopConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<DistanceLoopStep, DistanceLoopError> {
    if loops.len() > MAX_DISTANCE_LOOPS {
        return Err(DistanceLoopError::Invalid(
            "distance loop count exceeds MAX_DISTANCE_LOOPS (256)",
        ));
    }
    let constraints: Vec<_> = loops.iter().copied().map(BilateralLoop::Distance).collect();
    step_free_floating_bilateral_loops_with_bushings(
        model,
        state,
        loads,
        &constraints,
        bushings,
        duration,
        config,
        cancelled,
    )
}

/// Advance a simultaneous mixture of rigid distance and spherical/ball loops.
///
/// Point closure constrains translation only. Its objective rows are
/// `g = R_A^T (x_B-x_A)`, with derivative
/// `gdot = R_A^T (v_B-v_A-omega_A cross (x_B-x_A))`. For an impulse `lambda`
/// conjugate to `gdot`, B receives `F = R_A lambda`, A receives `-F`, and A also
/// receives `-(x_B-x_A) cross F`. This geometric couple is the exact derivative
/// of the material frame, not an angular-momentum repair after the solve. The
/// same complete wrench enters mobility, both native impulses, and work.
///
/// The initial and endpoint point separation norm, objective rate norm, AND
/// actual world relative-velocity norm must pass the physical tolerances. The
/// last check matters for a small admitted gap spinning quickly. There is no
/// coordinate snapping, frozen base, zero-length distance normalization, large
/// penalty stiffness, or sequential independent-loop projection.
///
/// Up to [`MAX_BILATERAL_ROWS`] (256) independent scalar rows are admitted; each point closure consumes
/// three. The original bounded midpoint/Krylov solve, full native impulse map,
/// regularity tests, explicit work defects and cancellation semantics apply.
/// Point reactions have three components in A's material frame at EACH event;
/// initial and final components generally use different world directions.
pub fn step_free_floating_bilateral_loops(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[BilateralLoop],
    duration: f64,
    config: BilateralLoopConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<BilateralLoopStep, BilateralLoopError> {
    step_free_floating_bilateral_loops_with_bushings(
        model,
        state,
        loads,
        loops,
        &[],
        duration,
        config,
        cancelled,
    )
}

/// The same simultaneous rigid loops composed with finite spatial bushings.
///
/// All finite forces are reevaluated at the simultaneous native stage, and their
/// storage/loss remains in the complete work account. An empty bushing slice is
/// exactly [`step_free_floating_bilateral_loops`].
pub fn step_free_floating_bilateral_loops_with_bushings(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[BilateralLoop],
    bushings: &[SpatialBushing],
    duration: f64,
    config: BilateralLoopConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<BilateralLoopStep, BilateralLoopError> {
    step_bilateral_evaluated(
        model,
        state,
        loads,
        loops,
        &[],
        bushings,
        duration,
        config,
        None,
        cancelled,
    )
    .map(|step| step.bilateral)
}

/// Advance rigid bilateral loops, finite bushings and state-dependent internal
/// joint effort in the same simultaneous native solve.
///
/// The callback receives elapsed time `duration / 2`, the complete reconstructed
/// trial midpoint, and an output slice reset to `loads.held.generalized_force`.
/// It may add to or replace those efforts. The trial includes the current
/// initial constraint impulse; it need not yet satisfy closure. Joint forces,
/// rigid reactions and bushing strains/rates therefore participate in one
/// residual and its numerical Jacobian, including the independent verification
/// with the actual summed native initial impulse.
///
/// Native ABA supplies the carrier reaction. The accepted midpoint effort
/// supplies actuator work; neither joint effort nor objective loop reaction is
/// an external momentum source. Both native constraint impulses retain their
/// actual work, and endpoint position, hidden-velocity and mobility admissions
/// are unchanged. The final `state_after`, including the endpoint reaction,
/// remains the canonical state for the next step.
///
/// The effort units, repeatability and trial-history requirements of
/// [`super::step_free_floating_spatial_implicit_with_effort`] apply. In
/// particular, callbacks must not advance accepted physical/controller history
/// during probes. Their side effects cannot be rolled back. General effort
/// laws need not be passive; actuator storage/loss remains caller-owned.
/// One O(joints) output buffer is reused throughout the bounded solve.
///
/// The existing midpoint stability, nonlinear geometry and refinement limits
/// remain. This does not add coupled electrical/controller state, eliminate
/// finite-step constraint work or identify a unique nonlinear branch.
///
/// # Errors
/// All original loop/motion/regularity/budget refusals, invalid or over-limit
/// trial effort, cancellation, or a callback error. No accepted native state
/// is published on refusal; no effort, constraint or position is clipped.
pub fn step_free_floating_bilateral_loops_with_effort(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[BilateralLoop],
    bushings: &[SpatialBushing],
    duration: f64,
    config: BilateralLoopConfig,
    mut effort: impl FnMut(
        f64,
        &FreeFloatingMotionState,
        &mut [f64],
    ) -> Result<(), FreeFloatingMotionError>,
    cancelled: impl FnMut() -> bool,
) -> Result<BilateralLoopStep, BilateralLoopError> {
    step_bilateral_evaluated(
        model,
        state,
        loads,
        loops,
        &[],
        bushings,
        duration,
        config,
        Some(&mut effort),
        cancelled,
    )
    .map(|step| step.bilateral)
}

/// Resolve environmental wrenches, internal effort and rigid material closures
/// in one simultaneous native midpoint/initial-impulse solve.
///
/// The callback receives elapsed time h/2 and the actual complete trial state,
/// including the current initial constraint impulse, carrier pose, COM velocity
/// and joint rates. Link-body wrenches about their original origins and internal
/// effort slices are reset from held loads before every call. Spatial loads and
/// finite diagonal bushings use the same stage. Numerical probes may leave the
/// constraint manifold; the callback must be smooth and repeatable there.
///
/// The existing solve gains three COM-velocity unknowns. It uses the original
/// forcing evaluator both during trials and during independent verification
/// with the actual summed native initial impulse. That last sample owns smooth
/// momentum and work; the callback is not repeated during finalization. Both
/// native constraint events retain their actual quadratic work and complete
/// recoil. Final position, physical tangency and mobility checks are unchanged.
///
/// The canonical next state is `step.state_after`, after the final tangent
/// impulse. Its velocity can differ from the returned smooth midpoint. This
/// adds no position projection, force freeze, constraint heat, branch enclosure
/// or symplecticity claim. Resolve nonlinear motion and split discontinuities;
/// callback-owned history must remain staged until the complete step succeeds.
/// All original physical limits, bounded work and atomic refusals still apply.
#[allow(clippy::too_many_arguments)]
pub fn step_free_floating_bilateral_loops_with_forcing(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[BilateralLoop],
    bushings: &[SpatialBushing],
    duration: f64,
    config: BilateralLoopConfig,
    mut forcing: impl FnMut(
        f64,
        &FreeFloatingMotionState,
        &mut [Wrench],
        &mut [f64],
    ) -> Result<(), FreeFloatingMotionError>,
    cancelled: impl FnMut() -> bool,
) -> Result<ForcedBilateralLoopStep, BilateralLoopError> {
    step_bilateral_forcing_evaluated(
        model,
        state,
        loads,
        loops,
        &[],
        bushings,
        duration,
        config,
        None,
        Some(&mut forcing),
        cancelled,
    )
    .map(ForcedBilateralLoopStep::without_joint_rows)
}

/// Advance rigid loops with the original full passive stiffness and damping laws.
///
/// Every entry of the prepared six-coordinate matrices acts at the same trial
/// midpoint as the rigid closures. Translation/rotation and cross-axis forces
/// use the existing reciprocal material-frame wrench lift; they cannot inject
/// external momentum. The original loop impulse work, bushing storage and
/// damping loss remain separate in the returned mechanics account.
///
/// An empty slice gives the original bilateral-loop motion. Diagonal matrices
/// have the same physical meaning as the diagonal-bushing entry point.
pub fn step_free_floating_bilateral_loops_with_coupled_bushings(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[BilateralLoop],
    bushings: &[CoupledSpatialBushing],
    duration: f64,
    config: BilateralLoopConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<BilateralLoopStep, BilateralLoopError> {
    step_bilateral_evaluated(
        model,
        state,
        loads,
        loops,
        &[],
        bushings,
        duration,
        config,
        None,
        cancelled,
    )
    .map(|step| step.bilateral)
}

/// Simultaneously solve rigid closures, full passive bushings and joint feedback.
///
/// The callback has the same repeatable-trial contract as
/// [`step_free_floating_bilateral_loops_with_effort`]. Its actual midpoint
/// effort is the actuator-work source; passive bushing reactions and the two
/// rigid-loop impulse events remain in their existing storage/loss/work owners.
/// Neither the matrix law nor the rigid constraints waive native effort,
/// speed, geometry, regularity, cancellation or nonlinear-budget admission.
#[allow(clippy::too_many_arguments)]
pub fn step_free_floating_bilateral_loops_with_coupled_bushings_and_effort(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[BilateralLoop],
    bushings: &[CoupledSpatialBushing],
    duration: f64,
    config: BilateralLoopConfig,
    mut effort: impl FnMut(
        f64,
        &FreeFloatingMotionState,
        &mut [f64],
    ) -> Result<(), FreeFloatingMotionError>,
    cancelled: impl FnMut() -> bool,
) -> Result<BilateralLoopStep, BilateralLoopError> {
    step_bilateral_evaluated(
        model,
        state,
        loads,
        loops,
        &[],
        bushings,
        duration,
        config,
        Some(&mut effort),
        cancelled,
    )
    .map(|step| step.bilateral)
}

/// Resolve the same environmental law and rigid closures with the original
/// full passive six-coordinate bushing stiffness/damping matrices.
///
/// All cross-axis and translation/rotation constitutive terms participate in
/// the simultaneous trial. See [`step_free_floating_bilateral_loops_with_forcing`]
/// for the actual-stage callback, work, residual and refusal contracts.
#[allow(clippy::too_many_arguments)]
pub fn step_free_floating_bilateral_loops_with_coupled_bushings_and_forcing(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[BilateralLoop],
    bushings: &[CoupledSpatialBushing],
    duration: f64,
    config: BilateralLoopConfig,
    mut forcing: impl FnMut(
        f64,
        &FreeFloatingMotionState,
        &mut [Wrench],
        &mut [f64],
    ) -> Result<(), FreeFloatingMotionError>,
    cancelled: impl FnMut() -> bool,
) -> Result<ForcedBilateralLoopStep, BilateralLoopError> {
    step_bilateral_forcing_evaluated(
        model,
        state,
        loads,
        loops,
        &[],
        bushings,
        duration,
        config,
        None,
        Some(&mut forcing),
        cancelled,
    )
    .map(ForcedBilateralLoopStep::without_joint_rows)
}

/// Constant ideal gears/locks combined with distance and spherical closures.
///
/// All rows participate in one native free-floating impulse mobility, including
/// their cross responses. The initial impulses and midpoint are solved
/// simultaneously; the endpoint tangent impulse enforces all rows together.
/// Each joint row retains its own units and absolute tolerances. Trial probes
/// may leave the manifold; accepted positions and rates are independently
/// admitted. No gear is enforced by a sequential velocity projection.
///
/// The combined system admits at most [`MAX_BILATERAL_ROWS`] (256) scalar rows; each spherical closure
/// consumes three. Mobility refusal indices list the flattened body-loop rows
/// first, then the joint rows in caller order. Body-specific metre/N s receipt
/// vectors remain separate from the original-unit joint vectors.
///
/// Both impulse events retain their actual work, including cross terms. This
/// RATTLE-style composition is distinct from the continuous affine-reaction
/// midpoint lane: intermediate kicked rates need not be tangent, and finite
/// impulse work is not presumed zero. Activation, changing ratios, backlash,
/// nonholonomic relations and arbitrary redundant reactions are not modeled.
pub mod joint {
    use super::*;

    /// Apply supplied impulses while existing body and joint constraints react.
    ///
    /// The same native mobility solves every body/joint cross response before
    /// one summed native impulse application. The source probe is not a physical
    /// endpoint and cannot be rejected by joint-speed or actuator-force limits.
    /// Only the completed event receives the original physical state admission.
    ///
    /// Initial positions and rates must already meet their declared tolerances.
    /// Zero source impulses still admit geometry and combined rank, but preserve
    /// the input motion with zero reactions, including finite admitted defects.
    /// With a nonzero source, actual reactions restore tangent rates and retain
    /// any finite correction work. Empty constraints reproduce the native event.
    ///
    /// At most [`MAX_BILATERAL_ROWS`] (256) scalar rows and 4096 links are admitted. This advances no time,
    /// selects no contact law, and performs no constraint activation or position
    /// repair. Caller-owned physical work budgets can inspect the separate work
    /// receipts before accepting the returned state.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_impulses(
        model: &ArticulatedModel,
        state: &FreeFloatingMotionState,
        joint_impulses: &[f64],
        body_impulses: &[Wrench],
        loops: &[BilateralLoop],
        rows: &[JointConstraint],
        config: BilateralImpulseConfig,
        cancelled: impl FnMut() -> bool,
    ) -> Result<BilateralImpulseResponse, BilateralLoopError> {
        apply_bilateral_impulses(
            model, state, joint_impulses, body_impulses, loops, rows, config, cancelled,
        )
    }

    /// Advance body loops and ideal joint rows with diagonal passive bushings.
    /// An empty bushing slice gives the plain mixed-constraint operation.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_bushings(
        model: &ArticulatedModel,
        state: &FreeFloatingMotionState,
        loads: SpatialMotionLoads<'_>,
        loops: &[BilateralLoop],
        rows: &[JointConstraint],
        bushings: &[SpatialBushing],
        duration: f64,
        config: BilateralLoopConfig,
        cancelled: impl FnMut() -> bool,
    ) -> Result<MixedBilateralLoopStep, BilateralLoopError> {
        step_bilateral_evaluated(
            model, state, loads, loops, rows, bushings, duration, config, None, cancelled,
        )
    }

    /// The same solve with smooth, repeatable trial actuator feedback.
    /// The parent bilateral callback contract and physical effort limits apply.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_bushings_and_effort(
        model: &ArticulatedModel,
        state: &FreeFloatingMotionState,
        loads: SpatialMotionLoads<'_>,
        loops: &[BilateralLoop],
        rows: &[JointConstraint],
        bushings: &[SpatialBushing],
        duration: f64,
        config: BilateralLoopConfig,
        mut effort: impl FnMut(
            f64,
            &FreeFloatingMotionState,
            &mut [f64],
        ) -> Result<(), FreeFloatingMotionError>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<MixedBilateralLoopStep, BilateralLoopError> {
        step_bilateral_evaluated(
            model,
            state,
            loads,
            loops,
            rows,
            bushings,
            duration,
            config,
            Some(&mut effort),
            cancelled,
        )
    }

    /// Resolve environmental wrenches and internal effort together with all
    /// original material and affine-joint rows, including their cross mobility.
    /// Diagonal bushings use the same stage. The parent forcing contract applies.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_bushings_and_forcing(
        model: &ArticulatedModel,
        state: &FreeFloatingMotionState,
        loads: SpatialMotionLoads<'_>,
        loops: &[BilateralLoop],
        rows: &[JointConstraint],
        bushings: &[SpatialBushing],
        duration: f64,
        config: BilateralLoopConfig,
        mut forcing: impl FnMut(
            f64,
            &FreeFloatingMotionState,
            &mut [Wrench],
            &mut [f64],
        ) -> Result<(), FreeFloatingMotionError>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<ForcedBilateralLoopStep<MixedBilateralLoopStep>, BilateralLoopError> {
        step_bilateral_forcing_evaluated(
            model,
            state,
            loads,
            loops,
            rows,
            bushings,
            duration,
            config,
            None,
            Some(&mut forcing),
            cancelled,
        )
    }

    /// The same simultaneous rows with complete passive six-coordinate matrices.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_coupled_bushings(
        model: &ArticulatedModel,
        state: &FreeFloatingMotionState,
        loads: SpatialMotionLoads<'_>,
        loops: &[BilateralLoop],
        rows: &[JointConstraint],
        bushings: &[CoupledSpatialBushing],
        duration: f64,
        config: BilateralLoopConfig,
        cancelled: impl FnMut() -> bool,
    ) -> Result<MixedBilateralLoopStep, BilateralLoopError> {
        step_bilateral_evaluated(
            model, state, loads, loops, rows, bushings, duration, config, None, cancelled,
        )
    }

    /// Jointly solve all rigid rows, full passive matrices and actuator feedback.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_coupled_bushings_and_effort(
        model: &ArticulatedModel,
        state: &FreeFloatingMotionState,
        loads: SpatialMotionLoads<'_>,
        loops: &[BilateralLoop],
        rows: &[JointConstraint],
        bushings: &[CoupledSpatialBushing],
        duration: f64,
        config: BilateralLoopConfig,
        mut effort: impl FnMut(
            f64,
            &FreeFloatingMotionState,
            &mut [f64],
        ) -> Result<(), FreeFloatingMotionError>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<MixedBilateralLoopStep, BilateralLoopError> {
        step_bilateral_evaluated(
            model,
            state,
            loads,
            loops,
            rows,
            bushings,
            duration,
            config,
            Some(&mut effort),
            cancelled,
        )
    }

    /// The same simultaneous environmental/actuator law and mixed rigid rows,
    /// with full passive six-coordinate bushing matrices and native recoil.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_coupled_bushings_and_forcing(
        model: &ArticulatedModel,
        state: &FreeFloatingMotionState,
        loads: SpatialMotionLoads<'_>,
        loops: &[BilateralLoop],
        rows: &[JointConstraint],
        bushings: &[CoupledSpatialBushing],
        duration: f64,
        config: BilateralLoopConfig,
        mut forcing: impl FnMut(
            f64,
            &FreeFloatingMotionState,
            &mut [Wrench],
            &mut [f64],
        ) -> Result<(), FreeFloatingMotionError>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<ForcedBilateralLoopStep<MixedBilateralLoopStep>, BilateralLoopError> {
        step_bilateral_forcing_evaluated(
            model,
            state,
            loads,
            loops,
            rows,
            bushings,
            duration,
            config,
            None,
            Some(&mut forcing),
            cancelled,
        )
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn apply_bilateral_impulses(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    joint_impulses: &[f64],
    body_impulses: &[Wrench],
    loops: &[BilateralLoop],
    joint_rows: &[JointConstraint],
    controls: BilateralImpulseConfig,
    mut cancelled: impl FnMut() -> bool,
) -> Result<BilateralImpulseResponse, BilateralLoopError> {
    poll(&mut cancelled)?;
    let config = BilateralLoopConfig {
        position_tolerance_m: controls.position_tolerance_m,
        velocity_tolerance_mps: controls.velocity_tolerance_mps,
        minimum_scaled_pivot: controls.minimum_scaled_pivot,
        ..Default::default()
    };
    validate_bilateral_controls(config)?;
    if loops.len() > MAX_BILATERAL_ROWS
        || joint_rows.len() > MAX_BILATERAL_ROWS
        || loops.iter().map(|c| c.rows()).sum::<usize>() + joint_rows.len() > MAX_BILATERAL_ROWS
    {
        return Err(BilateralLoopError::Invalid(
            "at most 256 independent bilateral rows",
        ));
    }
    if model.link_count() > MAX_FREE_FLOATING_STEP_LINKS {
        return Err(FreeFloatingMotionError::TooManyLinks {
            got: model.link_count(),
            maximum: MAX_FREE_FLOATING_STEP_LINKS,
        }.into());
    }
    model.free_floating_complexity()?;
    if loops.is_empty() && joint_rows.is_empty() {
        let impulse = apply_free_floating_impulses(
            model, state.base, &state.joint_position, &state.joint_velocity,
            joint_impulses, body_impulses,
        )?;
        poll(&mut cancelled)?;
        return Ok(BilateralImpulseResponse {
            source_work_j: impulse.impulse_work,
            impulse,
            rows: Vec::new(),
            loop_multipliers_ns: Vec::new(),
            joint_multipliers: Vec::new(),
            constraint_body_impulses: vec![Wrench::default(); model.link_count()],
            constraint_joint_impulses: vec![0.; model.dof_count()],
            position_residual_m: Vec::new(),
            velocity_residual_before_mps: Vec::new(),
            velocity_residual_after_mps: Vec::new(),
            point_residual_before: Vec::new(),
            point_residual_after: Vec::new(),
            joint_position_residuals: Vec::new(),
            joint_velocity_residuals_before: Vec::new(),
            joint_velocity_residuals_after: Vec::new(),
            minimum_scaled_pivot: 1.,
            reciprocal_condition: 1.,
            constraint_work_j: 0.,
            row_constraint_work_j: 0.,
            work_partition_residual_j: 0.,
        });
    }
    model.validate_generalized("joint_impulses", joint_impulses)?;
    crate::articulated::require_len("body_impulses", body_impulses.len(), model.link_count())?;
    crate::articulated::validate_twist(state.base.twist_body, "base.twist_body")?;
    for (index, impulse) in body_impulses.iter().enumerate() {
        if index % 64 == 0 { poll(&mut cancelled)?; }
        crate::articulated::validate_wrench(*impulse, "body_impulses")?;
    }
    admit_loops(model, loops)?;
    let joint_before = admit_constraints(
        joint_rows, &state.joint_position, &state.joint_velocity, &mut cancelled,
    )?;
    let map = MomentumMap::new(model, state, &mut cancelled)?;
    let before = geometry(&map.shape, state.base, loops)?;
    check_position(&before, config, "initial")?;
    check_velocity(&before, config, "initial")?;
    let mobility = Mobility::new(
        model, state, &map, &before, joint_rows, config, "initial", false, &mut cancelled,
    )?;
    let reciprocal_condition = mobility.reciprocal_condition(&mut cancelled)?;
    let nonzero_source = joint_impulses.iter().any(|j| *j != 0.)
        || body_impulses.iter().any(|j| j.to_array().into_iter().any(|x| x != 0.));
    let loop_count = before.rates.len();
    let mut multipliers = vec![0.; loop_count + joint_rows.len()];
    if nonzero_source {
        poll(&mut cancelled)?;
        let source = free_floating_impulse_delta(
            model, &state.joint_position, joint_impulses, body_impulses,
        )?;
        let mut rates = before.rates.clone();
        for (rate, terms) in rates.iter_mut().zip(&before.terms) {
            poll(&mut cancelled)?;
            *rate = (Dd::from_f64(*rate) + sum_products(
                terms.iter().flat_map(|(_, wrench)| wrench.to_array()),
                terms.iter().flat_map(|(link, _)| source.body[*link].to_array()),
            )).to_f64();
        }
        let joint_change = apply_rows(joint_rows, &source.joint, &mut cancelled)?;
        rates.extend(joint_before.velocity.iter().zip(joint_change)
            .map(|(v, dv)| (Dd::from_f64(*v) + Dd::from_f64(dv)).to_f64()));
        validate_slice(&rates, "bilateral_impulse.source_rates")?;
        multipliers = mobility.cancel_rates(&rates)?;
    }
    let (constraint_body_impulses, constraint_joint_impulses) =
        assemble_impulses(model, &before, joint_rows, &multipliers, &mut cancelled)?;
    let total_joint: Vec<_> = joint_impulses.iter().zip(&constraint_joint_impulses)
        .map(|(source, reaction)| source + reaction).collect();
    let mut total_body = Vec::with_capacity(model.link_count());
    for (index, (source, reaction)) in body_impulses.iter().zip(&constraint_body_impulses).enumerate() {
        if index % 64 == 0 { poll(&mut cancelled)?; }
        total_body.push(Wrench::new(source.torque + reaction.torque, source.force + reaction.force));
    }
    poll(&mut cancelled)?;
    let impulse = apply_free_floating_impulses(
        model, state.base, &state.joint_position, &state.joint_velocity, &total_joint, &total_body,
    )?;
    poll(&mut cancelled)?;
    let after_shape = forward_kinematics(
        model, BaseState::stationary(Se3::identity()), &state.joint_position,
        &impulse.joint_velocity_after,
    )?;
    let after = geometry(&after_shape, impulse.base_after, loops)?;
    check_position(&after, config, "endpoint")?;
    check_velocity(&after, config, "endpoint")?;
    let joint_after = admit_constraints(
        joint_rows, &state.joint_position, &impulse.joint_velocity_after, &mut cancelled,
    )?;
    // Reconstruct the exact native pre/post kinematics used by the authoritative
    // event. Row-rate work remains a separate, boost-conditioned observation.
    let before_kin = forward_kinematics(
        model, BaseState::prescribed(state.base.world_from_base, state.base.twist_body, Twist::zero()),
        &state.joint_position, &state.joint_velocity,
    )?;
    let after_kin = forward_kinematics(
        model, BaseState::prescribed(impulse.base_after.world_from_base,
            impulse.base_after.twist_body, Twist::zero()),
        &state.joint_position, &impulse.joint_velocity_after,
    )?;
    let source_work = event_work(
        joint_impulses, body_impulses, &state.joint_velocity, &impulse.joint_velocity_after,
        &before_kin, &after_kin, &mut cancelled,
    )?;
    let constraint_work = event_work(
        &constraint_joint_impulses, &constraint_body_impulses,
        &state.joint_velocity, &impulse.joint_velocity_after,
        &before_kin, &after_kin, &mut cancelled,
    )?;
    let row_before = before.rates.iter().chain(&joint_before.velocity).copied();
    let row_after = after.rates.iter().chain(&joint_after.velocity).copied();
    let row_constraint_work_j = multipliers.iter().zip(row_before.zip(row_after))
        .fold(Dd::ZERO, |sum, (lambda, (old, new))| sum + Dd::from_f64(*lambda)
            * (Dd::from_f64(0.5 * old) + Dd::from_f64(0.5 * new))).to_f64();
    let work_partition_residual_j =
        (Dd::from_f64(impulse.impulse_work) - source_work - constraint_work).to_f64();
    let source_work_j = source_work.to_f64();
    let constraint_work_j = constraint_work.to_f64();
    validate_slice(&[source_work_j, constraint_work_j, row_constraint_work_j,
        work_partition_residual_j], "bilateral_impulse.work")?;
    let joint_multipliers = multipliers.split_off(loop_count);
    poll(&mut cancelled)?;
    Ok(BilateralImpulseResponse {
        impulse,
        rows: before.rows,
        loop_multipliers_ns: multipliers,
        joint_multipliers,
        constraint_body_impulses,
        constraint_joint_impulses,
        position_residual_m: before.gaps,
        velocity_residual_before_mps: before.rates,
        velocity_residual_after_mps: after.rates,
        point_residual_before: before.points.iter().map(|p| p.residual).collect(),
        point_residual_after: after.points.iter().map(|p| p.residual).collect(),
        joint_position_residuals: joint_before.position,
        joint_velocity_residuals_before: joint_before.velocity,
        joint_velocity_residuals_after: joint_after.velocity,
        minimum_scaled_pivot: mobility.minimum_pivot,
        reciprocal_condition,
        source_work_j,
        constraint_work_j,
        row_constraint_work_j,
        work_partition_residual_j,
    })
}

#[allow(clippy::too_many_arguments)]
fn event_work(
    joint: &[f64],
    body: &[Wrench],
    before_joint: &[f64],
    after_joint: &[f64],
    before: &Kinematics,
    after: &Kinematics,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Dd, BilateralLoopError> {
    let mut work = Dd::ZERO;
    for (index, impulse) in body.iter().enumerate() {
        if index % 64 == 0 { poll(cancelled)?; }
        for ((old, new), applied) in before.body_twist[index].to_array().into_iter()
            .zip(after.body_twist[index].to_array()).zip(impulse.to_array())
        {
            work = work + (Dd::from_f64(0.5 * old) + Dd::from_f64(0.5 * new))
                * Dd::from_f64(applied);
        }
    }
    for (index, ((old, new), impulse)) in before_joint.iter().zip(after_joint).zip(joint).enumerate() {
        if index % 64 == 0 { poll(cancelled)?; }
        work = work + Dd::from_f64(*impulse)
            * (Dd::from_f64(0.5 * old) + Dd::from_f64(0.5 * new));
    }
    validate_slice(&[work.to_f64()], "bilateral_impulse.component_work")?;
    Ok(work)
}

fn validate_bilateral_controls(config: BilateralLoopConfig) -> Result<(), BilateralLoopError> {
    if [
        config.position_tolerance_m,
        config.velocity_tolerance_mps,
        config.minimum_scaled_pivot,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x <= 0.0)
        || config.minimum_scaled_pivot >= 1.0
        || config.minimum_scaled_pivot < 4096. * f64::EPSILON
    {
        return Err(DistanceLoopError::Invalid(
            "finite positive constraint tolerances and resolved mobility pivot required",
        ));
    }
    Ok(())
}

fn step_bilateral_evaluated<B: BushingLaw>(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[BilateralLoop],
    joint_rows: &[JointConstraint],
    bushings: &[B],
    duration: f64,
    config: BilateralLoopConfig,
    effort: Option<&mut EffortLaw<'_>>,
    cancelled: impl FnMut() -> bool,
) -> Result<MixedBilateralLoopStep, BilateralLoopError> {
    step_bilateral_forcing_evaluated(
        model, state, loads, loops, joint_rows, bushings, duration, config, effort, None, cancelled,
    )
    .map(|result| result.step)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn step_bilateral_forcing_evaluated<B: BushingLaw>(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    loads: SpatialMotionLoads<'_>,
    loops: &[BilateralLoop],
    joint_rows: &[JointConstraint],
    bushings: &[B],
    duration: f64,
    config: BilateralLoopConfig,
    effort: Option<&mut EffortLaw<'_>>,
    forcing: Option<&mut ForcingLaw<'_>>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<ForcedBilateralLoopStep<MixedBilateralLoopStep>, BilateralLoopError> {
    poll(&mut cancelled)?;
    validate_config(config.nonlinear)?;
    if !duration.is_finite() || duration <= 0.0 {
        return Err(FreeFloatingMotionError::InvalidDuration.into());
    }
    if loops.is_empty() && joint_rows.is_empty()
        || loops.len() > MAX_BILATERAL_ROWS
        || joint_rows.len() > MAX_BILATERAL_ROWS
        || loops.iter().map(|c| c.rows()).sum::<usize>() + joint_rows.len() > MAX_BILATERAL_ROWS
    {
        return Err(DistanceLoopError::Invalid(
            "independent bilateral row count must be in 1..=256",
        ));
    }
    validate_bilateral_controls(config)?;
    if model.link_count() > MAX_FREE_FLOATING_STEP_LINKS {
        return Err(FreeFloatingMotionError::TooManyLinks {
            got: model.link_count(),
            maximum: MAX_FREE_FLOATING_STEP_LINKS,
        }
        .into());
    }
    model.free_floating_complexity()?;
    validate_forward_dynamics_header(
        model,
        state.base.twist_body,
        &state.joint_position,
        &state.joint_velocity,
        loads.held.generalized_force,
        loads.held.gravity_world,
        loads.held.external_body_wrench,
    )?;
    validate_external_wrenches(loads.held.external_body_wrench)?;
    bushing::admit(model, loads, bushings, &mut cancelled)?;
    admit_loops(model, loops)?;
    let joint_before = admit_constraints(
        joint_rows,
        &state.joint_position,
        &state.joint_velocity,
        &mut cancelled,
    )?;
    let initial_map = MomentumMap::new(model, state, &mut cancelled)?;
    let initial_coordinates = initial_map.coordinates(state.base)?;
    let initial_load =
        bushing::evaluate(&initial_map, state.base, loads, bushings, &mut cancelled)?.load;
    let before = geometry(&initial_map.shape, state.base, loops)?;
    check_position(&before, config, "initial")?;
    check_velocity(&before, config, "initial")?;
    let initial_mobility = Mobility::new(
        model,
        state,
        &initial_map,
        &before,
        joint_rows,
        config,
        "initial",
        true,
        &mut cancelled,
    )?;
    let n = model.dof_count();
    let loop_count = before.gaps.len();
    let count = loop_count + joint_rows.len();
    let mut scales = vec![config.nonlinear.angular_velocity_scale; n + 3];
    for (link, part) in model.links().iter().enumerate() {
        if part.joint.kind() == JointKind::Prismatic
            && let Some(dof) = model.dof_index(link)
        {
            scales[dof] = config.nonlinear.linear_velocity_scale;
        }
    }
    let (impulse_scales, gap_scales, target) = constraint_scales(
        loop_count, joint_rows, &scales, &initial_mobility, duration, config,
    )?;
    let gravity_only_external = loads.world_points.is_empty()
        && loads
            .held
            .external_body_wrench
            .iter()
            .all(|w| w.force == Vec3::default() && w.torque == Vec3::default());
    let mut guess = state.joint_velocity.clone();
    let w = state.base.twist_body.angular;
    guess.extend([w.x, w.y, w.z]);
    if forcing.is_some() {
        scales.extend([config.nonlinear.linear_velocity_scale; 3]);
        let velocity = initial_coordinates
            .linear_world
            .scale(1.0 / initial_map.mass());
        guess.extend([velocity.x, velocity.y, velocity.z]);
    }
    let stage_dimension = scales.len();
    for (x, s) in guess.iter_mut().zip(&scales) {
        *x /= s;
    }
    guess.resize(stage_dimension + count, 0.0);
    let evaluations = Cell::new(0usize);
    let cancelled = RefCell::new(cancelled);
    let effort_values = if effort.is_some() {
        loads.held.generalized_force.to_vec()
    } else {
        Vec::new()
    };
    let effort = RefCell::new((effort, effort_values));
    let forcing_values = if forcing.is_some() {
        (
            loads.held.external_body_wrench.to_vec(),
            loads.held.generalized_force.to_vec(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let forcing = RefCell::new((forcing, forcing_values));
    let charge = || -> Result<(), DistanceLoopError> {
        let used = evaluations.get();
        if used >= config.nonlinear.maximum_evaluations {
            return Err(ImplicitSpatialError::EvaluationBudget {
                used,
                maximum: config.nonlinear.maximum_evaluations,
            }
            .into());
        }
        evaluations.set(used + 1);
        Ok(())
    };
    let residual = |x: &[f64]| -> Result<Vec<f64>, DistanceLoopError> {
        let mut cancel = cancelled.borrow_mut();
        poll(&mut *cancel)?;
        charge()?;
        let mut kicked = state.clone();
        let mut coordinates = initial_coordinates;
        for (j, column) in initial_mobility.columns.iter().enumerate() {
            let magnitude = x[stage_dimension + j] * impulse_scales[j];
            for (v, dv) in kicked.joint_velocity.iter_mut().zip(&column.joint) {
                *v += magnitude * dv;
            }
            kicked.base.twist_body = kicked.base.twist_body.plus(column.base.scale(magnitude));
            // Objective rows have zero resultants in exact arithmetic. Retain
            // the actual rounded wrench resultants instead of assuming that.
            coordinates.linear_world =
                coordinates.linear_world + column.linear_world.scale(magnitude);
            coordinates.angular_com_world =
                coordinates.angular_com_world + column.angular_com_world.scale(magnitude);
        }
        let equations = MidpointEquations {
            model,
            state: &kicked,
            loads,
            duration,
            initial: coordinates,
            mass: initial_map.mass(),
            scales: &scales,
            gravity_only_external,
            bushings,
        };
        let midpoint = {
            let mut forcing = forcing.borrow_mut();
            let mut effort = effort.borrow_mut();
            let (law, values) = &mut *effort;
            if let (Some(law), (wrenches, efforts)) = &mut *forcing {
                equations.evaluate_with_forcing(
                    &x[..stage_dimension],
                    &mut **law,
                    wrenches,
                    efforts,
                    None,
                    &mut *cancel,
                )?
            } else if let Some(law) = law.as_deref_mut() {
                equations.evaluate_with_effort(
                    &x[..stage_dimension],
                    Some((law, values.as_mut_slice())),
                    &mut *cancel,
                )?
            } else {
                equations.evaluate(&x[..stage_dimension], &mut *cancel)?
            }
        };
        let q = advance(
            &state.joint_position,
            &midpoint.state.joint_velocity,
            duration,
        );
        poll(&mut *cancel)?;
        let shape = forward_kinematics(
            model,
            BaseState::stationary(Se3::identity()),
            &q,
            &vec![0.; n],
        )?;
        let end = geometry(&shape, state.base, loops)?;
        let mut residual = midpoint.residual;
        let mut gaps = end.gaps;
        gaps.extend(joint_gaps(joint_rows, &q, &mut *cancel)?);
        residual.extend(gaps.iter().zip(&gap_scales).map(|(g, s)| g / s));
        validate_slice(&residual, "distance_loop.equations")?;
        poll(&mut *cancel)?;
        Ok(residual)
    };
    let (solution, mut report) = solve_loop_equations(
        guess, target, config.nonlinear, residual, &cancelled,
    )?;
    let initial_impulse: Vec<_> = solution[stage_dimension..]
        .iter()
        .zip(&impulse_scales)
        .map(|(x, s)| x * s)
        .collect();
    let mut cancel = cancelled.borrow_mut();
    poll(&mut *cancel)?;
    let (initial_reaction, initial_joint_impulse) = apply(
        model,
        state,
        &before,
        joint_rows,
        &initial_impulse,
        &mut *cancel,
    )?;
    let kicked = FreeFloatingMotionState {
        base: initial_reaction.base_after,
        joint_position: state.joint_position.clone(),
        joint_velocity: initial_reaction.joint_velocity_after.clone(),
    };
    // Re-evaluate with the ACTUAL native summed impulse, not cached unit-column
    // superposition or assumed zero floating momentum defect.
    charge()?;
    let kicked_map = MomentumMap::new(model, &kicked, &mut *cancel)?;
    let kicked_coordinates = kicked_map.coordinates(kicked.base)?;
    let equations = MidpointEquations {
        model,
        state: &kicked,
        loads,
        duration,
        initial: kicked_coordinates,
        mass: kicked_map.mass(),
        scales: &scales,
        gravity_only_external,
        bushings,
    };
    let actual_midpoint = {
        let mut forcing = forcing.borrow_mut();
        let mut effort = effort.borrow_mut();
        let (law, values) = &mut *effort;
        if let (Some(law), (wrenches, efforts)) = &mut *forcing {
            equations.evaluate_with_forcing(
                &solution[..stage_dimension],
                &mut **law,
                wrenches,
                efforts,
                None,
                &mut *cancel,
            )?
        } else if let Some(law) = law.as_deref_mut() {
            equations.evaluate_with_effort(
                &solution[..stage_dimension],
                Some((law, values.as_mut_slice())),
                &mut *cancel,
            )?
        } else {
            equations.evaluate(&solution[..stage_dimension], &mut *cancel)?
        }
    };
    let final_q = advance(
        &kicked.joint_position,
        &actual_midpoint.state.joint_velocity,
        duration,
    );
    let shape = forward_kinematics(
        model,
        BaseState::stationary(Se3::identity()),
        &final_q,
        &vec![0.; n],
    )?;
    let final_geometry = geometry(&shape, state.base, loops)?;
    let mut actual_residual = actual_midpoint.residual.clone();
    let mut final_gaps = final_geometry.gaps;
    final_gaps.extend(joint_gaps(joint_rows, &final_q, &mut *cancel)?);
    actual_residual.extend(final_gaps.iter().zip(&gap_scales).map(|(g, s)| g / s));
    report.residual_norm = fs_solver::norm2(&actual_residual);
    if !report.residual_norm.is_finite() || report.residual_norm > target {
        report.converged = false;
        return Err(ImplicitSpatialError::Unresolved(report).into());
    }
    let (initial_geometric_couple_impulse_world, initial_geometric_couple_work) =
        geometric_work(&before, &kicked_map.shape, kicked.base, &initial_impulse)?;
    let midpoint_state = actual_midpoint.state.clone();
    let com_velocity_residual_world = actual_midpoint
        .com_velocity_residual_world
        .unwrap_or_default();
    let midpoint = finish_midpoint(
        model,
        &kicked,
        loads,
        duration,
        MidpointInitial {
            map: kicked_map,
            coordinates: kicked_coordinates,
            load: initial_load,
            momentum: initial_reaction.momentum_after,
        },
        actual_midpoint,
        bushings,
        &mut *cancel,
    )?;
    let endpoint = &midpoint.motion.state_after;
    let final_map = MomentumMap::new(model, endpoint, &mut *cancel)?;
    let end = geometry(&final_map.shape, endpoint.base, loops)?;
    check_position(&end, config, "endpoint")?;
    let final_mobility = Mobility::new(
        model,
        endpoint,
        &final_map,
        &end,
        joint_rows,
        config,
        "endpoint",
        false,
        &mut *cancel,
    )?;
    let mut end_rates = end.rates.clone();
    end_rates.extend(apply_rows(
        joint_rows,
        &endpoint.joint_velocity,
        &mut *cancel,
    )?);
    let final_impulse = final_mobility.cancel_rates(&end_rates)?;
    poll(&mut *cancel)?;
    let (final_reaction, final_joint_impulse) = apply(
        model,
        endpoint,
        &end,
        joint_rows,
        &final_impulse,
        &mut *cancel,
    )?;
    let state_after = FreeFloatingMotionState {
        base: final_reaction.base_after,
        joint_position: endpoint.joint_position.clone(),
        joint_velocity: final_reaction.joint_velocity_after.clone(),
    };
    let final_shape = forward_kinematics(
        model,
        BaseState::stationary(Se3::identity()),
        &state_after.joint_position,
        &state_after.joint_velocity,
    )?;
    let actual = geometry(&final_shape, state_after.base, loops)?;
    check_position(&actual, config, "endpoint")?;
    check_velocity(&actual, config, "endpoint")?;
    let joint_after = admit_constraints(
        joint_rows,
        &state_after.joint_position,
        &state_after.joint_velocity,
        &mut *cancel,
    )?;
    let initial_joint_reaction_work_j = joint_work(
        &initial_joint_impulse,
        &state.joint_velocity,
        &kicked.joint_velocity,
    )?;
    let final_joint_reaction_work_j = joint_work(
        &final_joint_impulse,
        &endpoint.joint_velocity,
        &state_after.joint_velocity,
    )?;
    let (final_geometric_couple_impulse_world, final_geometric_couple_work) =
        geometric_work(&end, &final_shape, state_after.base, &final_impulse)?;
    let initial_momentum = initial_reaction.momentum_before;
    let final_momentum = final_reaction.momentum_after;
    let constraint_impulse_work = initial_reaction.impulse_work + final_reaction.impulse_work;
    let mechanical_work_residual = final_momentum.kinetic_energy - initial_momentum.kinetic_energy
        + midpoint.stored_energy_after
        - midpoint.stored_energy_before
        + midpoint.dissipated_energy
        - midpoint.motion.external_work
        - midpoint.motion.actuator_work;
    let linear_momentum_residual_world = final_momentum.linear_momentum_world
        - initial_momentum.linear_momentum_world
        - midpoint.motion.external_linear_impulse_world;
    let angular_momentum_residual_world = final_momentum.angular_momentum_world
        - initial_momentum.angular_momentum_world
        - midpoint.motion.external_angular_impulse_world;
    let reaction_linear_impulse_world = initial_reaction.external_linear_impulse_world
        + final_reaction.external_linear_impulse_world;
    let reaction_angular_impulse_world = initial_reaction.external_angular_impulse_world
        + final_reaction.external_angular_impulse_world;
    let linear_momentum_balance_residual_world =
        linear_momentum_residual_world - reaction_linear_impulse_world;
    let angular_momentum_balance_residual_world =
        angular_momentum_residual_world - reaction_angular_impulse_world;
    validate_slice(
        &[
            constraint_impulse_work,
            mechanical_work_residual,
            initial_geometric_couple_work,
            final_geometric_couple_work,
        ],
        "distance_loop.work",
    )?;
    super::validate_vec3(
        linear_momentum_residual_world,
        "distance_loop.linear_momentum",
    )?;
    super::validate_vec3(
        angular_momentum_residual_world,
        "distance_loop.angular_momentum",
    )?;
    for value in [
        reaction_linear_impulse_world,
        reaction_angular_impulse_world,
        linear_momentum_balance_residual_world,
        angular_momentum_balance_residual_world,
    ] {
        super::validate_vec3(value, "bilateral_loop.reaction_momentum")?;
    }
    poll(&mut *cancel)?;
    let step = MixedBilateralLoopStep {
        initial_joint_multipliers: initial_impulse[loop_count..].to_vec(),
        final_joint_multipliers: final_impulse[loop_count..].to_vec(),
        initial_joint_impulse,
        final_joint_impulse,
        joint_position_residuals_before: joint_before.position,
        joint_position_residuals_after: joint_after.position,
        joint_velocity_residuals_before: joint_before.velocity,
        joint_velocity_residuals_after: joint_after.velocity,
        initial_joint_reaction_work_j,
        final_joint_reaction_work_j,
        bilateral: DistanceLoopStep {
            state_after,
            midpoint,
            initial_reaction,
            final_reaction,
            rows: before.rows,
            initial_impulse_ns: initial_impulse[..loop_count].to_vec(),
            final_impulse_ns: final_impulse[..loop_count].to_vec(),
            position_residual_before_m: before.gaps,
            position_residual_after_m: actual.gaps,
            velocity_residual_before_mps: before.rates,
            velocity_residual_after_mps: actual.rates,
            point_residual_before: before.points.iter().map(|p| p.residual).collect(),
            point_residual_after: actual.points.iter().map(|p| p.residual).collect(),
            initial_geometric_couple_impulse_world,
            final_geometric_couple_impulse_world,
            initial_geometric_couple_work,
            final_geometric_couple_work,
            initial_scaled_pivot: initial_mobility.minimum_pivot,
            final_scaled_pivot: final_mobility.minimum_pivot,
            nonlinear: report,
            residual_evaluations: evaluations.get(),
            constraint_impulse_work,
            mechanical_work_residual,
            linear_momentum_residual_world,
            angular_momentum_residual_world,
            reaction_linear_impulse_world,
            reaction_angular_impulse_world,
            linear_momentum_balance_residual_world,
            angular_momentum_balance_residual_world,
        },
    };
    Ok(ForcedBilateralLoopStep {
        step,
        midpoint_state,
        com_velocity_residual_world,
    })
}

// Original physical scaling and nonlinear driver shared by both base boundaries.
// The boundary-specific midpoint, mass actions and support accounting stay native.
fn constraint_scales(
    loop_count: usize,
    joint_rows: &[JointConstraint],
    velocity_scales: &[f64],
    mobility: &Mobility,
    duration: f64,
    config: BilateralLoopConfig,
) -> Result<(Vec<f64>, Vec<f64>, f64), BilateralLoopError> {
    // A coefficient carries row-units / joint-units. Scaling by the native
    // coordinate rates preserves these units and row-rescaling covariance.
    let mut row_scales = vec![config.nonlinear.linear_velocity_scale; loop_count];
    for row in joint_rows {
        let mut scale = 0.0_f64;
        for (&a, &v) in row.coefficients.iter().zip(velocity_scales) {
            let term = a.abs() * v;
            if !term.is_finite() {
                return Err(DistanceLoopError::Invalid("unrepresentable joint row scaling"));
            }
            scale = scale.max(term);
        }
        row_scales.push(scale);
    }
    let impulse_scales: Vec<_> = mobility.diagonal.iter().zip(&row_scales)
        .map(|(d, scale)| scale / (d * d)).collect();
    let gap_scales: Vec<_> = row_scales.iter().map(|v| duration * v).collect();
    let mut tolerances = vec![config.position_tolerance_m; loop_count];
    tolerances.extend(joint_rows.iter().map(|row| row.position_tolerance));
    let target = tolerances.iter().zip(&gap_scales).fold(
        config.nonlinear.residual_tolerance,
        |target, (tolerance, scale)| target.min(tolerance / scale),
    );
    if gap_scales.iter().any(|s| !s.is_finite() || *s <= 0.0)
        || !target.is_finite() || target <= 0.0
        || impulse_scales.iter().any(|s| !s.is_finite() || *s <= 0.0)
    {
        return Err(DistanceLoopError::Invalid("unrepresentable constraint scaling"));
    }
    Ok((impulse_scales, gap_scales, target))
}

fn solve_loop_equations(
    guess: Vec<f64>,
    target: f64,
    config: ImplicitSpatialConfig,
    residual: impl Fn(&[f64]) -> Result<Vec<f64>, BilateralLoopError>,
    cancelled: &RefCell<impl FnMut() -> bool>,
) -> Result<(Vec<f64>, NewtonReport), BilateralLoopError> {
    let dimension = guess.len();
    let problem = FallibleFiniteDifference::new(dimension, config.difference_step, residual)
        .map_err(difference_error)?;
    let solver_config = NewtonKrylovConfig {
        absolute_tolerance: target,
        relative_tolerance: 0.,
        linear_restart: config.krylov_restart.min(dimension),
        max_linear_cycles: 8,
        forcing_minimum: 1e-3,
        forcing_maximum: 0.1,
        ..Default::default()
    };
    let created = NewtonKrylovState::new(&problem, guess, solver_config);
    if let Some(error) = problem.take_failure() {
        return Err(difference_error(error));
    }
    let mut solver = created.map_err(ImplicitSpatialError::Solver)?;
    let run = solver.run_controlled(&problem, config.maximum_iterations, &mut || {
        problem.has_failed() || (*cancelled.borrow_mut())()
    });
    if let Some(error) = problem.take_failure() {
        return Err(difference_error(error));
    }
    match run.progress {
        fs_solver::nonlinear::SolverRunProgress::Complete => {}
        fs_solver::nonlinear::SolverRunProgress::Paused => {
            return Err(FreeFloatingMotionError::Cancelled.into());
        }
        other => return Err(ImplicitSpatialError::SolverProgress(other).into()),
    }
    if !run.report.converged {
        return Err(ImplicitSpatialError::Unresolved(run.report).into());
    }
    Ok((solver.x, run.report))
}

fn joint_gaps(
    rows: &[JointConstraint],
    position: &[f64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<f64>, BilateralLoopError> {
    let mut gaps = apply_rows(rows, position, cancelled)?;
    for (gap, row) in gaps.iter_mut().zip(rows) {
        *gap -= row.position;
    }
    validate_slice(&gaps, "bilateral_loop.joint_gaps")?;
    Ok(gaps)
}

fn joint_work(impulse: &[f64], before: &[f64], after: &[f64]) -> Result<f64, BilateralLoopError> {
    let work = ((sum_products(impulse.iter().copied(), before.iter().copied())
        + sum_products(impulse.iter().copied(), after.iter().copied()))
        * Dd::from_f64(0.5))
    .to_f64();
    validate_slice(&[work], "bilateral_loop.joint_work")?;
    Ok(work)
}

struct Geometry {
    gaps: Vec<f64>,
    rates: Vec<f64>,
    terms: Vec<[(usize, Wrench); 2]>,
    rows: Vec<BilateralRow>,
    points: Vec<PointGeometry>,
}

struct PointGeometry {
    residual: PointClosureResidual,
    link_a: usize,
    row_start: usize,
    angular_a_world: Vec3,
    couple_world: [Vec3; 3],
}

fn admit_loops(model: &ArticulatedModel, loops: &[BilateralLoop]) -> Result<(), DistanceLoopError> {
    for c in loops {
        let [a, b] = c.endpoints();
        if a.link >= model.link_count() || b.link >= model.link_count() || a.link == b.link {
            return Err(DistanceLoopError::Invalid("bilateral material endpoints"));
        }
        if let BilateralLoop::Distance(d) = c
            && (!d.length_m.is_finite() || d.length_m <= 0.)
        {
            return Err(DistanceLoopError::Invalid(
                "finite positive distance required",
            ));
        }
        for p in [a, b] {
            super::validate_vec3(p.point_body, "bilateral_loop.material_point")?;
        }
    }
    Ok(())
}

fn geometry(
    shape: &Kinematics,
    base: FreeFloatingBaseState,
    loops: &[BilateralLoop],
) -> Result<Geometry, DistanceLoopError> {
    let count: usize = loops.iter().map(|c| c.rows()).sum();
    let mut gaps = Vec::with_capacity(count);
    let mut rates = Vec::with_capacity(count);
    let mut terms = Vec::with_capacity(count);
    let mut rows = Vec::with_capacity(count);
    let mut points = Vec::new();
    let rotation = base.world_from_base.rotation();
    for (constraint, c) in loops.iter().enumerate() {
        let [pa, pb] = c.endpoints();
        let a = shape.world_from_link[pa.link];
        let b = shape.world_from_link[pb.link];
        let delta = b.transform_point(pb.point_body)? - a.transform_point(pa.point_body)?;
        let va = shape.body_twist[pa.link];
        let vb = shape.body_twist[pb.link];
        // The shape has a stationary identity base. Common translation is never
        // subtracted, and common angular motion cancels in objective row rates.
        let relative = b
            .rotation()
            .rotate(vb.linear + vb.angular.cross(pb.point_body))?
            - a.rotation()
                .rotate(va.linear + va.angular.cross(pa.point_body))?;
        match c {
            BilateralLoop::Distance(c) => {
                let length = delta.norm();
                if !length.is_finite() || length <= 0. {
                    return Err(DistanceLoopError::Invalid(
                        "coincident/nonfinite distance endpoints",
                    ));
                }
                let normal = delta.scale(1. / length);
                let fa = a.rotation().inverse().rotate(normal.scale(-1.))?;
                let fb = b.rotation().inverse().rotate(normal)?;
                gaps.push(length - c.length_m);
                rates.push(normal.dot(relative));
                terms.push([
                    (pa.link, Wrench::new(pa.point_body.cross(fa), fa)),
                    (pb.link, Wrench::new(pb.point_body.cross(fb), fb)),
                ]);
                rows.push(BilateralRow {
                    constraint,
                    component: None,
                });
            }
            BilateralLoop::PointCoincidence(_) => {
                let gap = a.rotation().inverse().rotate(delta)?;
                let rate = a.rotation().inverse().rotate(relative)? - va.angular.cross(gap);
                let separation_world_m = rotation.rotate(delta)?;
                let relative_velocity_world_mps =
                    rotation.rotate(relative + base.twist_body.angular.cross(delta))?;
                let angular_a_world =
                    rotation.rotate(base.twist_body.angular + a.rotation().rotate(va.angular)?)?;
                for (value, field) in [
                    (gap, "point_loop.gap"),
                    (rate, "point_loop.objective_rate"),
                    (separation_world_m, "point_loop.world_gap"),
                    (relative_velocity_world_mps, "point_loop.world_rate"),
                    (angular_a_world, "point_loop.angular_rate"),
                ] {
                    super::validate_vec3(value, field)?;
                }
                let row_start = gaps.len();
                gaps.extend([gap.x, gap.y, gap.z]);
                rates.extend([rate.x, rate.y, rate.z]);
                let mut couple_world = [Vec3::default(); 3];
                for (component, direction) in [
                    Vec3::new(1., 0., 0.),
                    Vec3::new(0., 1., 0.),
                    Vec3::new(0., 0., 1.),
                ]
                .into_iter()
                .enumerate()
                {
                    let fa = direction.scale(-1.);
                    let fb = b
                        .rotation()
                        .inverse()
                        .rotate(a.rotation().rotate(direction)?)?;
                    // lambda dot gdot = F dot (vB-vA) - (d cross F) dot omegaA.
                    // Include this exact geometric couple in the same native
                    // wrench used by the mobility, application and work audit.
                    let couple_a = gap.cross(direction).scale(-1.);
                    couple_world[component] = rotation.rotate(a.rotation().rotate(couple_a)?)?;
                    terms.push([
                        (pa.link, Wrench::new(pa.point_body.cross(fa) + couple_a, fa)),
                        (pb.link, Wrench::new(pb.point_body.cross(fb), fb)),
                    ]);
                    rows.push(BilateralRow {
                        constraint,
                        component: Some(component),
                    });
                }
                points.push(PointGeometry {
                    residual: PointClosureResidual {
                        constraint,
                        separation_a_m: gap,
                        separation_rate_a_mps: rate,
                        separation_world_m,
                        relative_velocity_world_mps,
                    },
                    link_a: pa.link,
                    row_start,
                    angular_a_world,
                    couple_world,
                });
            }
        }
    }
    validate_slice(&gaps, "bilateral_loop.gaps")?;
    validate_slice(&rates, "bilateral_loop.rates")?;
    Ok(Geometry {
        gaps,
        rates,
        terms,
        rows,
        points,
    })
}

fn geometric_work(
    before: &Geometry,
    after_shape: &Kinematics,
    after_base: FreeFloatingBaseState,
    magnitude: &[f64],
) -> Result<(Vec<Vec3>, f64), DistanceLoopError> {
    let mut couples = Vec::with_capacity(before.points.len());
    let mut work = 0.;
    for p in &before.points {
        let mut couple = Vec3::default();
        for (axis, direction) in p.couple_world.iter().enumerate() {
            couple = couple + direction.scale(magnitude[p.row_start + axis]);
        }
        let angular_after = after_base.world_from_base.rotation().rotate(
            after_base.twist_body.angular
                + after_shape.world_from_link[p.link_a]
                    .rotation()
                    .rotate(after_shape.body_twist[p.link_a].angular)?,
        )?;
        work += couple.dot((p.angular_a_world + angular_after).scale(0.5));
        super::validate_vec3(couple, "point_loop.geometric_couple")?;
        couples.push(couple);
    }
    validate_slice(&[work], "point_loop.geometric_work")?;
    Ok((couples, work))
}

struct ImpulseColumn {
    joint: Vec<f64>,
    base: Twist,
    linear_world: Vec3,
    angular_com_world: Vec3,
}

struct Mobility {
    diagonal: Vec<f64>,
    factor: Cholesky,
    minimum_pivot: f64,
    columns: Vec<ImpulseColumn>,
    matrix_infinity_norm: f64,
}
impl Mobility {
    fn new(
        model: &ArticulatedModel,
        state: &FreeFloatingMotionState,
        map: &MomentumMap,
        geometry: &Geometry,
        joint_rows: &[JointConstraint],
        config: DistanceLoopConfig,
        stage: &'static str,
        retain_columns: bool,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, DistanceLoopError> {
        let loop_count = geometry.terms.len();
        let k = loop_count + joint_rows.len();
        let mut matrix = vec![0.; k * k];
        let mut columns = Vec::with_capacity(if retain_columns { k } else { 0 });
        let mut joints = vec![0.; model.dof_count()];
        let mut body = vec![Wrench::default(); model.link_count()];
        for column in 0..k {
            poll(cancelled)?;
            let terms = geometry.terms.get(column);
            if let Some(terms) = terms {
                for (link, wrench) in terms {
                    body[*link] = *wrench;
                }
            } else {
                joints.copy_from_slice(&joint_rows[column - loop_count].coefficients);
            }
            let response =
                free_floating_impulse_delta(model, &state.joint_position, &joints, &body)?;
            for (row, row_terms) in geometry.terms.iter().enumerate() {
                matrix[row * k + column] = row_terms
                    .iter()
                    .map(|(link, w)| w.pairing(response.body[*link]))
                    .sum();
            }
            for (row, value) in apply_rows(joint_rows, &response.joint, cancelled)?
                .into_iter()
                .enumerate()
            {
                matrix[(loop_count + row) * k + column] = value;
            }
            if retain_columns {
                let mut force_base = Vec3::default();
                let mut torque_com_base = Vec3::default();
                if let Some(terms) = terms {
                    for (link, wrench) in terms {
                        let pose = map.shape.world_from_link[*link];
                        let force = pose.rotation().rotate(wrench.force)?;
                        force_base = force_base + force;
                        torque_com_base = torque_com_base
                            + pose.rotation().rotate(wrench.torque)?
                            + (pose.translation() - map.center_base).cross(force);
                    }
                }
                // Joint covectors are internal and have no external resultant.
                let rotation = state.base.world_from_base.rotation();
                let linear_world = rotation.rotate(force_base)?;
                let angular_com_world = rotation.rotate(torque_com_base)?;
                super::validate_vec3(linear_world, "bilateral_loop.column_linear")?;
                super::validate_vec3(angular_com_world, "bilateral_loop.column_angular")?;
                columns.push(ImpulseColumn {
                    joint: response.joint,
                    base: response.base,
                    linear_world,
                    angular_com_world,
                });
            }
            if let Some(terms) = terms {
                for (link, _) in terms {
                    body[*link] = Wrench::default();
                }
            } else {
                joints.fill(0.0);
            }
        }
        Self::from_matrix(model, geometry, config, stage, matrix, k, columns, cancelled)
    }

    // Both boundary conditions use this original normalization, reciprocity,
    // rank admission and retained factor; only their native mass probes differ.
    #[allow(clippy::too_many_arguments)]
    fn from_matrix(
        model: &ArticulatedModel,
        geometry: &Geometry,
        config: DistanceLoopConfig,
        stage: &'static str,
        mut matrix: Vec<f64>,
        k: usize,
        columns: Vec<ImpulseColumn>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, DistanceLoopError> {
        validate_slice(&matrix, "distance_loop.mobility")?;
        let mut diagonal = Vec::with_capacity(k);
        for i in 0..k {
            let d = matrix[i * k + i];
            if d <= 0. || !d.is_finite() {
                return Err(DistanceLoopError::Mobility {
                    stage,
                    constraint: i,
                    reason: "constraint mobility is not finite and positive",
                });
            }
            if let Some(terms) = geometry.terms.get(i) {
                let mut free_mobility = 0.;
                for &(link, wrench) in terms {
                    let response =
                        solve_floating_base_system(&model.links()[link].inertia.matrix()?, wrench)?;
                    free_mobility += wrench.pairing(response);
                }
                if !free_mobility.is_finite()
                    || free_mobility <= 0.
                    || d / free_mobility < config.minimum_scaled_pivot
                {
                    return Err(DistanceLoopError::Mobility {
                        stage,
                        constraint: i,
                        reason: "constraint mobility vanishes relative to free endpoint bodies",
                    });
                }
            }
            diagonal.push(d.sqrt());
        }
        for i in 0..k {
            matrix[i * k + i] = 1.;
            for j in 0..i {
                let a = (matrix[i * k + j] / diagonal[i]) / diagonal[j];
                let b = (matrix[j * k + i] / diagonal[j]) / diagonal[i];
                if !a.is_finite() || !b.is_finite() || (a - b).abs() > 1e-10 {
                    return Err(DistanceLoopError::Mobility {
                        stage,
                        constraint: i,
                        reason: "constraint mobility reciprocity unresolved",
                    });
                }
                matrix[i * k + j] = 0.5 * (a + b);
                matrix[j * k + i] = matrix[i * k + j];
            }
        }
        poll(cancelled)?;
        let matrix_infinity_norm = (0..k).map(|i| {
            matrix[i*k..(i+1)*k].iter().fold(0.0, |sum, x| sum + x.abs())
        }).fold(0.0_f64, f64::max);
        let factor = cholesky(&matrix, k).map_err(|error| DistanceLoopError::Mobility {
            stage,
            constraint: match error {
                fs_la::factor::FactorError::NotSpd { index }
                | fs_la::factor::FactorError::Singular { index } => index,
            },
            reason: "dependent or indefinite constraint mobility",
        })?;
        let mut minimum_pivot = 1.0_f64;
        for i in 0..k {
            let pivot = factor.l(i, i) * factor.l(i, i);
            if !pivot.is_finite() || pivot < config.minimum_scaled_pivot {
                return Err(DistanceLoopError::Mobility {
                    stage,
                    constraint: i,
                    reason: "constraint mobility is insufficiently regular",
                });
            }
            minimum_pivot = minimum_pivot.min(pivot);
        }
        poll(cancelled)?;
        Ok(Self {
            diagonal,
            factor,
            minimum_pivot,
            columns,
            matrix_infinity_norm,
        })
    }
    // Event consumers retain their existing condition-floor policy. Continuous
    // midpoint/RATTLE stepping does not pay for these retained-factor solves.
    fn reciprocal_condition(
        &self,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<f64, BilateralLoopError> {
        let k = self.diagonal.len();
        let mut sums = vec![Dd::ZERO; k];
        let mut rhs = vec![0.; k];
        for column in 0..k {
            poll(cancelled)?;
            rhs.fill(0.);
            rhs[column] = 1.;
            self.factor.solve(&mut rhs);
            validate_slice(&rhs, "bilateral_impulse.condition_column")?;
            for (sum, value) in sums.iter_mut().zip(&rhs) {
                *sum = *sum + Dd::from_f64(value.abs());
            }
        }
        let row_sums: Vec<_> = sums.into_iter().map(Dd::to_f64).collect();
        validate_slice(&row_sums, "bilateral_impulse.inverse_row_norms")?;
        let inverse_norm = row_sums.into_iter().fold(0.0_f64, f64::max);
        let value = (1. / self.matrix_infinity_norm) / inverse_norm;
        validate_slice(&[self.matrix_infinity_norm, inverse_norm, value],
            "bilateral_impulse.reciprocal_condition")?;
        poll(cancelled)?;
        Ok(value)
    }
    fn cancel_rates(&self, rates: &[f64]) -> Result<Vec<f64>, DistanceLoopError> {
        let mut impulse: Vec<_> = rates
            .iter()
            .zip(&self.diagonal)
            .map(|(v, d)| -v / d)
            .collect();
        self.factor.solve(&mut impulse);
        for (j, d) in impulse.iter_mut().zip(&self.diagonal) {
            *j /= d;
        }
        validate_slice(&impulse, "distance_loop.endpoint_impulse")?;
        Ok(impulse)
    }
}

fn assemble_impulses(
    model: &ArticulatedModel,
    geometry: &Geometry,
    joint_rows: &[JointConstraint],
    magnitude: &[f64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Vec<Wrench>, Vec<f64>), DistanceLoopError> {
    let mut body = vec![Wrench::default(); model.link_count()];
    for (terms, scale) in geometry.terms.iter().zip(magnitude) {
        for (link, w) in terms {
            body[*link] = Wrench::new(
                body[*link].torque + w.torque.scale(*scale),
                body[*link].force + w.force.scale(*scale),
            );
        }
    }
    let mut joint_impulse = vec![0.0; model.dof_count()];
    let multipliers = &magnitude[geometry.terms.len()..];
    for (joint, impulse) in joint_impulse.iter_mut().enumerate() {
        if joint % 64 == 0 {
            poll(cancelled)?;
        }
        *impulse = sum_products(
            joint_rows.iter().map(|row| row.coefficients[joint]),
            multipliers.iter().copied(),
        )
        .to_f64();
    }
    validate_slice(&joint_impulse, "bilateral_loop.joint_impulse")?;
    Ok((body, joint_impulse))
}

fn apply(
    model: &ArticulatedModel,
    state: &FreeFloatingMotionState,
    geometry: &Geometry,
    joint_rows: &[JointConstraint],
    magnitude: &[f64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(FreeFloatingImpulseResponse, Vec<f64>), DistanceLoopError> {
    let (body, joint_impulse) =
        assemble_impulses(model, geometry, joint_rows, magnitude, cancelled)?;
    let response = apply_free_floating_impulses(
        model,
        state.base,
        &state.joint_position,
        &state.joint_velocity,
        &joint_impulse,
        &body,
    )?;
    Ok((response, joint_impulse))
}
fn check_position(
    geometry: &Geometry,
    config: DistanceLoopConfig,
    stage: &'static str,
) -> Result<(), DistanceLoopError> {
    for (constraint, &residual_m) in geometry.gaps.iter().enumerate() {
        if residual_m.abs() > config.position_tolerance_m {
            return Err(DistanceLoopError::Position {
                stage,
                constraint,
                residual_m,
            });
        }
    }
    for point in &geometry.points {
        let residual_m = point
            .residual
            .separation_a_m
            .norm()
            .max(point.residual.separation_world_m.norm());
        if residual_m > config.position_tolerance_m {
            return Err(DistanceLoopError::Position {
                stage,
                constraint: point.row_start,
                residual_m,
            });
        }
    }
    Ok(())
}
fn check_velocity(
    geometry: &Geometry,
    config: DistanceLoopConfig,
    stage: &'static str,
) -> Result<(), DistanceLoopError> {
    for (constraint, &residual_mps) in geometry.rates.iter().enumerate() {
        if residual_mps.abs() > config.velocity_tolerance_mps {
            return Err(DistanceLoopError::Velocity {
                stage,
                constraint,
                residual_mps,
            });
        }
    }
    for point in &geometry.points {
        let residual_mps = point.residual.separation_rate_a_mps.norm();
        if residual_mps > config.velocity_tolerance_mps {
            return Err(DistanceLoopError::Velocity {
                stage,
                constraint: point.row_start,
                residual_mps,
            });
        }
        let relative_velocity_world_mps = point.residual.relative_velocity_world_mps;
        if relative_velocity_world_mps.norm() > config.velocity_tolerance_mps {
            return Err(DistanceLoopError::PointVelocity {
                stage,
                constraint: point.residual.constraint,
                relative_velocity_world_mps,
            });
        }
    }
    Ok(())
}
fn difference_error(error: FiniteDifferenceError<DistanceLoopError>) -> DistanceLoopError {
    match error {
        FiniteDifferenceError::Source(error) => error,
        FiniteDifferenceError::Invalid(reason) => ImplicitSpatialError::Difference(reason).into(),
    }
}

#[cfg(test)]
mod point_row_tests {
    use super::*;
    use fs_ga::{So3, So3Tangent};

    #[test]
    fn objective_point_rows_match_pose_differentials_and_internal_spatial_work() {
        let a = Se3::from_parts(
            So3::exp(So3Tangent::new(Vec3::new(0.4, -0.3, 0.2))).unwrap(),
            Vec3::new(0.2, 0.3, -0.1),
        )
        .unwrap();
        let b = Se3::from_parts(
            So3::exp(So3Tangent::new(Vec3::new(-0.2, 0.6, -0.1))).unwrap(),
            Vec3::new(0.6, -0.2, 0.4),
        )
        .unwrap();
        let constraint = BilateralLoop::PointCoincidence(PointCoincidenceLoop {
            a: MaterialPoint {
                link: 0,
                point_body: Vec3::new(0.2, -0.1, 0.3),
            },
            b: MaterialPoint {
                link: 1,
                point_body: Vec3::new(-0.3, 0.1, 0.2),
            },
        });
        let base = FreeFloatingBaseState::stationary(Se3::identity());
        let mut maximum_difference = 0.0_f64;
        let mut geometric_signal = 0.0_f64;
        for coordinate in 0..12 {
            let mut velocities = vec![Twist::zero(); 2];
            let mut axis = [0.; 6];
            axis[coordinate % 6] = 1.;
            velocities[coordinate / 6] = Twist::new(
                Vec3::new(axis[0], axis[1], axis[2]),
                Vec3::new(axis[3], axis[4], axis[5]),
            );
            let shape = Kinematics {
                world_from_link: vec![a, b],
                body_twist: velocities.clone(),
            };
            let rows = geometry(&shape, base, &[constraint]).unwrap();
            let perturbed = |h| {
                let poses = [a, b]
                    .into_iter()
                    .zip(&velocities)
                    .map(|(p, v)| p.compose(Se3::exp(v.scale(h)).unwrap()).unwrap())
                    .collect();
                geometry(
                    &Kinematics {
                        world_from_link: poses,
                        body_twist: velocities.clone(),
                    },
                    base,
                    &[constraint],
                )
                .unwrap()
            };
            let epsilon = 2e-6;
            let plus = perturbed(epsilon);
            let minus = perturbed(-epsilon);
            for row in 0..3 {
                let derivative = (plus.gaps[row] - minus.gaps[row]) / (2. * epsilon);
                let work: f64 = rows.terms[row]
                    .iter()
                    .map(|(link, w)| w.pairing(velocities[*link]))
                    .sum();
                maximum_difference = maximum_difference.max((derivative - work).abs());
                assert!(
                    (derivative - work).abs() < 2e-10,
                    "row={row}, coordinate={coordinate}: {derivative} != {work}"
                );
                assert!((rows.rates[row] - work).abs() < 5e-16);
                let mut force = Vec3::default();
                let mut torque = Vec3::default();
                for (link, w) in &rows.terms[row] {
                    let world = w.transform_by(&shape.world_from_link[*link]);
                    force = force + world.force;
                    torque = torque + world.torque;
                }
                assert!(force.norm() < 5e-16);
                assert!(torque.norm() < 8e-16);
                geometric_signal = geometric_signal.max(rows.points[0].couple_world[row].norm());
            }
            let moving_base = FreeFloatingBaseState::new(
                Se3::from_parts(a.rotation(), Vec3::new(1e3, -3e2, 2e2)).unwrap(),
                Twist::new(Vec3::new(100., -200., 300.), Vec3::new(1e12, -2e12, 3e12)),
            );
            let transformed = geometry(&shape, moving_base, &[constraint]).unwrap();
            assert_eq!(rows.gaps, transformed.gaps);
            assert_eq!(rows.rates, transformed.rates);
            assert_eq!(rows.terms, transformed.terms);
        }
        assert!(geometric_signal > 0.1);
        eprintln!(
            "objective point-row finite-difference maximum defect={maximum_difference:e}; required geometric-couple signal={geometric_signal:e}"
        );
    }
}
