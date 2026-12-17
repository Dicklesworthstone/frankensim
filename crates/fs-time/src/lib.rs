//! fs-time — structure-preserving time integration (plan §8.5). Layer:
//! L3 FLUX.
//!
//! Integrators that preserve what the physics preserves: symplectic
//! (Störmer–Verlet, with its discrete-Lagrangian equivalence documented
//! and tested), Lie-group updates over canonical `fs-ga` `So3`/`Se3` states,
//! generalized-α with CONTROLLABLE dissipation, operator-
//! backed first/second-order implicit lanes, IMEX and exponential integrators
//! for stiffness, and embedded-pair adaptivity with a PI controller.
//!
//! The two universal obligations (P7 + §8.7): RESUMABLE state machines
//! (checkpoint = clone; split runs bitwise-equal to straight runs) and
//! DISCRETE ADJOINTS of the stepper (Verlet's ships here, checkpointed
//! through fs-ad's revolve; it is the template for the rest).
//! Hybrid-time/event-order/Zeno object semantics are isolated in [`hybrid`];
//! their validated receipts prove schema consistency, never a Zeno theorem.

pub mod adaptive;
pub mod galpha;
pub mod hybrid;
pub mod hybrid_sensitivity;
pub mod lie;
/// Exact 128-bit reduced rational simulation clock and 0-ULP IEEE-754 conversion.
pub mod rational_clock;
pub mod se3;
#[cfg(feature = "time-slabs")]
pub mod slabs;
/// Unified time-integration stage contract (Backward Euler, SDIRK2, generalized-α,
/// discrete-gradient/AVF, and Lie-group plan descriptors).
pub mod stage;
pub mod stiff;
pub mod symplectic;
/// Conditional true-flow enclosures for smooth explicit ODEs.
pub mod validated;

pub use adaptive::events::{
    DenseAdvance, DenseStep, EventAdvance, EventDirection, EventError, EventOccurrence,
    EventOptions, InitialEvent, rk45_dense_step, rk45_until_event,
};
pub use adaptive::{
    AdaptiveError, AdaptiveReport, AdaptiveState, AdaptiveStatus, PiController, rk45_adaptive,
    rk45_adaptive_checked, rk45_adaptive_controlled,
};
pub use fs_ga::{Se3, So3, Twist, Vec3};
pub use galpha::{
    FirstOrderGeneralizedAlpha, FirstOrderProblem, FirstOrderState, GeneralizedAlpha,
    ImplicitSolveConfig, ImplicitStepTelemetry, LinearFirstOrderSystem, LinearSecondOrderSystem,
    OperatorFirstOrderGeneralizedAlpha, OperatorGeneralizedAlpha, SecondOrderProblem,
    SecondOrderState, TimeSolveError, first_order_galpha_step, galpha_step,
};
pub use lie::{
    LieStepError, rigid_body_momentum_step, rigid_body_spatial_torque_step, rigid_body_step,
    rigid_body_torque_function_step, rigid_body_torque_step, so3_body_exp_step, so3_space_exp_step,
};
pub use rational_clock::{
    ClockSpan, ClockTick, MultirateAlignment, RationalClock, RationalClockError, RationalTime,
};
pub use se3::{
    BalanceReceipt, DepSolveParams, DepStepReceipt, RattleProjection, RenormPolicy, RenormReceipt,
    Se3ClaimClass, Se3Error, Se3FixtureDeclaration, Unconstrained, claim_for, dep_free_step,
    dep_momentum_adjoint, run_dep_free, se3_exp_step, se3_exp_step_renorm, se3_rigid_body_step,
    se3_space_exp_step,
};
pub use stage::{
    AVF_GAUSS3_NODES, AVF_GAUSS3_WEIGHTS, AdaptiveStageReport, DiscreteGradientBlock,
    DiscreteGradientReceipt, DiscreteGradientWorkspace, FirstOrderStageAdapter, IntegratorPlan,
    NEWMARK_AVERAGE_ACCEL_BETA, NEWMARK_AVERAGE_ACCEL_GAMMA, NewmarkParameters, SDIRK2_A21,
    SDIRK2_EMBEDDED_B1, SDIRK2_EMBEDDED_B2, SDIRK2_EMBEDDED_DIFF, SDIRK2_GAMMA, StageBlock,
    StageScheme, StageStepReceipt, StepControlPlan, backward_euler_step_controlled,
    discrete_gradient_step_controlled, discrete_gradient_step_with_workspace,
    first_order_galpha_coefficients, sdirk2_adaptive_integrate, sdirk2_step_controlled,
    second_order_galpha_coefficients, stage_step_controlled,
};
pub use stiff::{
    ExpEuler, IdentityPreconditioner, Imex2, ImexSolveConfig, ImexSolveError, ImexStage, ImexState,
    ImexStepTelemetry, OperatorImex2, imex2_step,
};
pub use symplectic::{
    MomentumVerletError, MomentumVerletGradient, MomentumVerletParameterVjp, verlet_adjoint,
    verlet_momentum_adjoint, verlet_momentum_parameter_adjoint, verlet_momentum_step,
    verlet_momentum_step_with_displacement, verlet_step,
};
pub use validated::certified::{
    CertifiedEventError, CertifiedGuard, ClassifiedEventWindow, DefectLipschitzTube,
    DynamicsSmoothnessClass, EnclosureMethod, EventCaptureAuthority, EventCaptureCertificate,
    IsolatedEventDerivatives, MultiGuardReport, Rk45FallbackConfig, StepAuthorityClass,
    ValidatedStepLogRow, build_hybrid_adjoint_schedule, defect_lipschitz_step,
    ensure_smooth_ode_admissible, integrate_certified_with_fallback, scan_guards_certified,
};
pub use validated::dae::{
    ConsistentInitReceipt, DaeIndex, DaeRegularityAssumptions, DaeValidatedError,
    ValidatedDaeStep, ValidatedDaeTrajectory, certify_dae_consistent_init, validated_dae_step,
};
pub use validated::events::{
    CrossingDirection, GuardBounds, GuardError, GuardOptions, GuardScan, GuardWindow,
    GuardWindowKind, scan_guard,
};
pub use validated::trajectory::{
    TrajectoryFailure, TrajectoryOptions, TrajectoryStats, TrajectoryStop, TrajectoryTube,
    validated_trajectory,
};
pub use validated::{ValidatedError, ValidatedOptions, ValidatedStep, validated_step};

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
