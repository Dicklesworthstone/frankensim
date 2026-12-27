//! Owner-composed KUKA LBR iiwa household-manipulation objective.
//!
//! This L6 experiment declares a benchmark and composes existing owners. The
//! pinned iiwa topology, inertias, hard limits, Lie-group kinematics, inverse
//! dynamics, and articulated-body forward dynamics come from `fs-mbd` and
//! `fs-ga`; `fs-query` supplies certified convex separation for parametric
//! link/object/scene envelopes; `fs-contact` supplies the compliant finger-pad
//! normal response; and `fs-tribo` supplies the dry-friction capacity. This
//! module uses the mass metric and `fs-solver` box QP for joint stops and an
//! ideal rate governor. It owns task presets, a disclosed 128-coordinate joint/gripper knot
//! trajectory, envelope declarations, integration, scoring, and receipts.
//!
//! The reduced grasp is intentionally narrower than a general rigid-contact
//! solve. The horizontal table reacts at the oriented box corners. Sliding
//! and spin are separate lumped friction modes. Two opposing compliant pads
//! carry the object when their owner-reported static friction is sufficient.
//! Collision scoring uses oriented convex envelopes driven by owner poses. They
//! cover the articulated links, declared keep-out volume, and manipulated
//! object, including non-adjacent self pairs; they are not triangle meshes.
//! There is no general mesh manifold, object impact impulse, grasp-planning, or
//! hardware-transfer claim.

#![allow(missing_docs)]

use core::{cell::Cell, fmt};
use std::rc::Rc;

use super::joint_stops::JointStops;
use crate::elements::{AffineSignal, SignalLimiter};
use crate::{PortRef, System, SystemBuilder};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::normal_patch::{
    ApplicabilityInput, ApplicabilityLimits, InputUncertainty, NormalPatchGeometry,
    NormalPatchIdentity, NormalPatchLaw, NormalPatchReceipt, NormalPatchRequest,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Se3, So3Tangent, Twist, Vec3, Wrench};
use fs_geom::{Aabb, Point3, Vec3 as GeomVec3};
use fs_mbd::articulated::tree_sparse::TreeBoundary;
use fs_mbd::articulated::{
    ArticulatedWorkspace, BaseState, forward_dynamics_into, forward_kinematics,
    forward_kinematics_into, inverse_dynamics_into,
};
use fs_mbd::articulated_contacts::compliant::CompliantPointContact;
use fs_mbd::robot_models::{CatalogRobotModel, kuka_lbr_iiwa7_r800};
use fs_ports::component::{Component, Proposal};
use fs_query::primitives::{
    BOX_BOX_MAX_CONTACTS, ColliderPose, ContactPoint, ContactQuery, box_box,
};
use fs_query::{
    ConvexBox, ConvexOrientedBox, ConvexSupportMap, convex_overlap_witness,
    convex_penetration_depth, convex_separation,
};
use fs_scene::BodyRole;
use fs_solver::box_qp::{BoxQpOptions, BoxQpWorkspace, solve_box_qp_with_cx};
use fs_tribo::{
    ContactFrame, FrictionLaw, InputAuthority, InterfaceMedium, InterfaceSystemRef, TangentialSlip,
};

/// Stable identity of the reduced owner-composed manipulation experiment.
pub const MANIPULATION_MODEL_ID: &str = "fs-cmaes/iiwa-household-manipulation-v4";
/// Source-bound joints in the KUKA LBR iiwa 7 R800 catalog.
pub const ARM_JOINT_COUNT: usize = 7;
/// Source-bound links, including fixed `iiwa_link_0`.
pub const ARM_LINK_COUNT: usize = 8;
/// Uniform trajectory knots per joint and for the reduced gripper actuator.
pub const ARM_POLICY_KNOTS: usize = 16;
/// Seven joint rows plus one gripper-width row, each with sixteen knots.
pub const ARM_POLICY_DIMENSION: usize = (ARM_JOINT_COUNT + 1) * ARM_POLICY_KNOTS;
/// Translation xyz followed by quaternion wxyz.
pub const ARM_LINK_POSE_WORDS: usize = 7;

const END_EFFECTOR_LINK: usize = ARM_LINK_COUNT - 1;
const GRAVITY_WORLD_M_PER_S2: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: -9.806_65,
};
/// Maximum/open finger separation admitted by the reduced gripper [m].
pub const OPEN_GRIPPER_WIDTH_M: f64 = 0.105;
/// Minimum finger separation admitted by the reduced gripper [m].
pub const MIN_GRIPPER_WIDTH_M: f64 = 0.020;
const MAX_GRIPPER_SPEED_M_PER_S: f64 = 0.18;
const MAX_PAD_INDENTATION_M: f64 = 0.004;
const PAD_EFFECTIVE_RADIUS_M: f64 = 0.012;
const PAD_FACE_HALF_WIDTH_M: f64 = 0.030;
const PAD_FACE_HALF_HEIGHT_M: f64 = 0.025;
const PAD_REDUCED_MODULUS_PA: f64 = 3.2e5;
const PAD_TANGENTIAL_STIFFNESS_N_PER_M: f64 = 240.0;
const PAD_TANGENTIAL_DAMPING_RATIO: f64 = 0.75;
const PAD_ROTATIONAL_STIFFNESS_NM_PER_RAD: f64 = 0.45;
const PAD_ROTATIONAL_DAMPING_RATIO: f64 = 0.75;
const PAD_STICK_SPEED_M_PER_S: f64 = 0.035;
const OBJECT_CONTACT_SUBSTEPS: usize = 4;
/// Minimum certified separation required throughout a successful placement [m].
pub const PLACEMENT_CLEARANCE_M: f64 = 0.045;
const COLLISION_QUERY_ITERATIONS: u32 = 24;
const COLLISION_PENETRATION_ITERATIONS: u32 = 24;
const COLLISION_EXECUTION_SEED: u64 = 0xC011_1510;
const ARM_CONTACT: CompliantPointContact = CompliantPointContact {
    stiffness_n_per_m: 2_800.0,
    damping_n_s_per_m: 75.0,
    friction: 0.35,
    slip_speed_m_per_s: 0.02,
};
const LINK_ENVELOPE_RADII_M: [f64; ARM_JOINT_COUNT] =
    [0.082, 0.072, 0.068, 0.064, 0.058, 0.052, 0.046];
/// Maximum terminal object-centre error for a successful placement [m].
pub const PLACEMENT_TOLERANCE_M: f64 = 0.085;
/// Required maximum object-centre rise for successful transport [m].
pub const LIFT_TARGET_M: f64 = 0.09;
const MAX_POLICY_POPULATION: usize = 64;

/// The three household settings share one dynamics and policy contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ManipulationTask {
    /// Move a benchmark stoneware mug between kitchen counter stations.
    KitchenMug = 0,
    /// Move a benchmark television remote into a living-room organizer.
    LivingRoomRemote = 1,
    /// Move a benchmark hand trowel into a backyard tool caddy.
    BackyardTrowel = 2,
}

/// One caller-declared body, yawed about the world +Z axis.
///
/// The task presets each carry one box the scene has always owned. Callers
/// may declare additional boxes (for example the browser's counter
/// backsplash, wall cabinet, and nearby furniture) so the owner's hard
/// link and object clearance checks see the same room the renderer draws instead of
/// leaving that fidelity to a display-side guard.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstacleBox {
    /// Box centre in world coordinates [m].
    pub center_m: Vec3,
    /// Half extents along the box's own axes before yaw [m].
    pub half_extents_m: Vec3,
    /// Rotation about the world +Z axis [rad].
    pub yaw_rad: f64,
    /// What the body means: a volume to stay out of, or a surface to work on.
    pub role: BodyRole,
}

impl ObstacleBox {
    fn body(self) -> fs_scene::SceneBody {
        let c = self.center_m;
        let h = self.half_extents_m;
        fs_scene::SceneBody::Box {
            center_m: [c.x, c.y, c.z],
            half_extents_m: [h.x, h.y, h.z],
            yaw_rad: self.yaw_rad,
        }
    }
}

/// Largest caller-declared keep-out roster the owner admits.
pub const MAX_DECLARED_OBSTACLES: usize = 32;

/// Link envelopes exempt from declared support surfaces.
///
/// The wrist-to-flange envelope is a conservative proxy for a slim gripper, so
/// picking an object up OFF a surface necessarily puts it where the surface is:
/// a 120 mm pad under the object's start station alone is enough to refuse the
/// whole task, at any skin thin enough to leave the slab guarding anything.
/// This is the arm's version of the exemption the walking owner already grants
/// its feet -- the parts that are supposed to touch the surface are scored
/// against keep-out volumes but not against the surface they work on. Every
/// other link stays guarded, so an elbow driven through the counter is still
/// refused.
const SURFACE_CONTACT_ENVELOPES: [usize; 1] = [6];

/// How far a link envelope may reach below a declared support surface [m].
///
/// Measured, not assumed. The flange envelope is a 46 mm sphere standing in
/// for a slim gripper, so closing on an object that rests ON the surface puts
/// that sphere's centre within a few centimetres of the top face: the
/// curriculum policies reach 40 mm into the counter slab for the remote, 28 mm
/// for the trowel, and 0 mm for the mug. Fifty millimetres admits every one of
/// those with a centimetre to spare while still refusing a link that drives
/// through the table.
pub const ARM_SUPPORT_SURFACE_SKIN_M: f64 = 0.05;

/// Owner default static Coulomb coefficient for the pad/object interface.
pub const DEFAULT_STATIC_MU: f64 = 0.82;
/// Owner default kinetic Coulomb coefficient for the pad/object interface.
pub const DEFAULT_KINETIC_MU: f64 = 0.68;

/// Fixed workload controls for one evaluator.
///
/// `object_mass_kg`, `static_mu`, and `kinetic_mu` are optional overrides of
/// the task preset and the owner's declared interface. `obstacles` extends
/// the preset keep-out box.
#[derive(Debug, Clone, PartialEq)]
pub struct ManipulationConfig {
    /// Household scene/object preset.
    pub task: ManipulationTask,
    /// Fixed semi-implicit joint/object step [s].
    pub step_s: f64,
    /// Fixed horizon [s].
    pub duration_s: f64,
    /// Whole steps between retained render samples.
    pub trace_stride: usize,
    /// Caller override of the preset object mass [kg].
    pub object_mass_kg: Option<f64>,
    /// Caller override of the static Coulomb coefficient.
    pub static_mu: Option<f64>,
    /// Caller override of the kinetic Coulomb coefficient.
    pub kinetic_mu: Option<f64>,
    /// Keep-out boxes declared in addition to the task preset box.
    pub obstacles: Vec<ObstacleBox>,
}

impl Default for ManipulationConfig {
    fn default() -> Self {
        Self {
            task: ManipulationTask::KitchenMug,
            step_s: 1.0 / 90.0,
            duration_s: 6.0,
            trace_stride: 3,
            object_mass_kg: None,
            static_mu: None,
            kinetic_mu: None,
            obstacles: Vec::new(),
        }
    }
}

/// Object and scene dimensions consumed by the renderer without inference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManipulationScene {
    /// Benchmark object mass [kg]. These are declared demo estimates.
    pub object_mass_kg: f64,
    /// Full visual/support envelope along the object's own axes [m].
    pub object_dimensions_m: Vec3,
    /// Object half-width opposed by the two finger pads [m].
    pub grasp_half_width_m: f64,
    /// Initial object centre in world coordinates [m].
    pub initial_object_position_m: Vec3,
    /// Desired released object centre in world coordinates [m].
    pub goal_object_position_m: Vec3,
    /// Horizontal support height [m].
    pub support_height_m: f64,
    /// Centre of one declared keep-out box [m].
    pub obstacle_center_m: Vec3,
    /// Half extents of the keep-out box [m].
    pub obstacle_half_extents_m: Vec3,
    /// Effective static Coulomb coefficient the rollout ran with.
    pub static_friction_mu: f64,
    /// Effective kinetic Coulomb coefficient the rollout ran with.
    pub kinetic_friction_mu: f64,
    /// Caller-declared keep-out boxes beyond the preset box.
    pub extra_obstacle_count: usize,
}

/// One decimated owner trajectory sample.
#[derive(Debug, Clone, PartialEq)]
pub struct ManipulationTraceSample {
    /// Simulation time [s].
    pub time_s: f64,
    /// Rate-limited finger separation [m].
    pub gripper_width_m: f64,
    /// Sum of the two compliant-pad normal forces [N].
    pub grip_normal_force_n: f64,
    /// Whether the reduced bilateral grasp constraint is active.
    pub grasped: bool,
    /// World object pose: translation xyz, quaternion wxyz.
    pub object_pose: [f64; ARM_LINK_POSE_WORDS],
    /// World-from-link poses in source catalog order.
    pub link_pose: [[f64; ARM_LINK_POSE_WORDS]; ARM_LINK_COUNT],
}

/// Decomposed objective receipt plus an optional render trace.
#[derive(Debug, Clone, PartialEq)]
pub struct ManipulationReceipt {
    /// Scalar minimized by CMA-ES.
    pub objective: f64,
    /// Final object-centre distance to the goal [m].
    pub final_object_error_m: f64,
    /// Closest pre-grasp flange-to-object distance [m].
    pub minimum_reach_error_m: f64,
    /// Maximum object-centre rise from its supported start [m].
    pub maximum_lift_m: f64,
    /// Absolute actuator work integral [J].
    pub actuator_work_j: f64,
    /// Integrated conservative convex-envelope collision risk [m s].
    pub collision_risk_integral: f64,
    /// Smallest certified lower separation bound across checked pairs [m].
    pub minimum_certified_clearance_m: f64,
    /// Time during which a checked pair could not prove separation [s].
    pub possible_collision_time_s: f64,
    /// Total bounded Frank-Wolfe iterations used by convex owner queries.
    pub collision_query_iterations: u64,
    /// Integrated proposed joint/gripper limit excess.
    pub control_limit_integral: f64,
    /// Kinetic energy removed by joint stops and the ideal rate governor [J].
    pub joint_stop_dissipation_j: f64,
    /// Largest absolute generalized stop impulse on any joint [N m s].
    pub peak_joint_stop_impulse_n_m_s: f64,
    /// First successful bilateral grasp time, or horizon if never grasped [s].
    pub first_grasp_time_s: f64,
    /// Total time under the bilateral grasp constraint [s].
    pub grasp_duration_s: f64,
    /// Peak owner-reported summed finger normal force [N].
    pub peak_grip_force_n: f64,
    /// Whether a grasp was established at least once.
    pub ever_grasped: bool,
    /// Whether the object was released after being transported.
    pub released_after_transport: bool,
    /// Whether the terminal placement met all declared criteria.
    pub placed: bool,
    /// Whole completed fixed steps.
    pub completed_steps: usize,
    /// Trace samples; empty for objective-only evaluation.
    pub trace: Vec<ManipulationTraceSample>,
}

/// Typed refusal surface for configuration, owners, and numeric results.
#[derive(Debug)]
pub enum ManipulationError {
    /// A fixed workload control lies outside the browser envelope.
    InvalidConfig { field: &'static str },
    /// A policy has the wrong flat length.
    ParameterCount { expected: usize, actual: usize },
    /// A policy coordinate is not finite.
    NonFiniteParameter { index: usize },
    /// The source-bound articulated owner refused an input or derived value.
    Robot(fs_mbd::articulated::ArticulatedError),
    /// The signal graph or a constrained rollout step was refused.
    Controller(String),
    /// A canonical Lie-group operation refused.
    Geometry(fs_ga::GaError),
    /// The compliant normal owner refused a pad state.
    Contact(fs_contact::normal_patch::NormalPatchError),
    /// The dry-friction owner refused a pad state.
    Friction(fs_tribo::TriboError),
    /// The certified convex-query owner refused an envelope or query.
    Query(fs_query::QueryError),
    /// A point-contact request returned an impossible line receipt.
    UnexpectedContactReceipt,
    /// The completed rollout produced a non-finite score or receipt.
    NonFiniteObjective,
}

impl fmt::Display for ManipulationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field } => {
                write!(formatter, "invalid manipulation config: {field}")
            }
            Self::ParameterCount { expected, actual } => {
                write!(
                    formatter,
                    "manipulation policy needs {expected} coordinates, received {actual}"
                )
            }
            Self::NonFiniteParameter { index } => {
                write!(
                    formatter,
                    "manipulation policy coordinate {index} is not finite"
                )
            }
            Self::Robot(error) => write!(formatter, "iiwa articulated owner refused: {error}"),
            Self::Controller(error) => {
                write!(formatter, "iiwa control or constraint refused: {error}")
            }
            Self::Geometry(error) => write!(formatter, "iiwa Lie owner refused: {error}"),
            Self::Contact(error) => write!(formatter, "finger contact owner refused: {error}"),
            Self::Friction(error) => write!(formatter, "finger friction owner refused: {error}"),
            Self::Query(error) => {
                write!(formatter, "manipulation collision owner refused: {error}")
            }
            Self::UnexpectedContactReceipt => {
                formatter.write_str("finger sphere/plane request returned a line receipt")
            }
            Self::NonFiniteObjective => {
                formatter.write_str("manipulation rollout produced a non-finite receipt")
            }
        }
    }
}

impl std::error::Error for ManipulationError {}

impl From<fs_mbd::articulated::ArticulatedError> for ManipulationError {
    fn from(value: fs_mbd::articulated::ArticulatedError) -> Self {
        Self::Robot(value)
    }
}

impl From<fs_ga::GaError> for ManipulationError {
    fn from(value: fs_ga::GaError) -> Self {
        Self::Geometry(value)
    }
}

impl From<fs_contact::normal_patch::NormalPatchError> for ManipulationError {
    fn from(value: fs_contact::normal_patch::NormalPatchError) -> Self {
        Self::Contact(value)
    }
}

impl From<fs_tribo::TriboError> for ManipulationError {
    fn from(value: fs_tribo::TriboError) -> Self {
        Self::Friction(value)
    }
}

impl From<fs_query::QueryError> for ManipulationError {
    fn from(value: fs_query::QueryError) -> Self {
        Self::Query(value)
    }
}

#[derive(Debug, Clone, Copy)]
struct TaskDefinition {
    initial_yaw: f64,
    goal_yaw: f64,
    mass_kg: f64,
    dimensions_m: Vec3,
    grasp_half_width_m: f64,
    obstacle_center_m: Vec3,
    obstacle_half_extents_m: Vec3,
}

impl TaskDefinition {
    fn for_task(task: ManipulationTask) -> Self {
        match task {
            ManipulationTask::KitchenMug => Self {
                initial_yaw: -0.40,
                goal_yaw: 0.50,
                mass_kg: 0.34,
                dimensions_m: Vec3::new(0.092, 0.122, 0.104),
                grasp_half_width_m: 0.046,
                obstacle_center_m: Vec3::new(0.28, 0.02, 0.66),
                obstacle_half_extents_m: Vec3::new(0.10, 0.14, 0.20),
            },
            ManipulationTask::LivingRoomRemote => Self {
                initial_yaw: 0.29,
                goal_yaw: -0.59,
                mass_kg: 0.18,
                dimensions_m: Vec3::new(0.058, 0.188, 0.024),
                grasp_half_width_m: 0.029,
                obstacle_center_m: Vec3::new(0.22, -0.20, 0.62),
                obstacle_half_extents_m: Vec3::new(0.16, 0.09, 0.16),
            },
            ManipulationTask::BackyardTrowel => Self {
                initial_yaw: -0.52,
                goal_yaw: 0.58,
                mass_kg: 0.24,
                dimensions_m: Vec3::new(0.086, 0.302, 0.048),
                grasp_half_width_m: 0.021,
                obstacle_center_m: Vec3::new(-0.08, 0.24, 0.64),
                obstacle_half_extents_m: Vec3::new(0.13, 0.10, 0.18),
            },
        }
    }
}

// One signal graph per rollout. The seven error pairs are in rad and rad/s.
// The final channel passes finger travel [m] through to the per-tick limiter.
const SERVO_INPUTS: usize = 2 * ARM_JOINT_COUNT + 1;
const SERVO_OUTPUTS: usize = ARM_JOINT_COUNT + 1;

struct ArmDrive {
    system: System,
    errors: Rc<[Cell<f64>; SERVO_INPUTS]>,
    command: PortRef,
    effort: SignalLimiter,
    step_s: f64,
}

fn controller_refusal(error: impl fmt::Display) -> ManipulationError {
    ManipulationError::Controller(error.to_string())
}

impl ArmDrive {
    fn new(catalog: &CatalogRobotModel, step_s: f64) -> Result<Self, ManipulationError> {
        let mut gains = vec![0.0; SERVO_INPUTS * SERVO_OUTPUTS];
        for joint in 0..ARM_JOINT_COUNT {
            let start = joint * SERVO_INPUTS + 2 * joint;
            gains[start] = 72.0; // s^-2
            gains[start + 1] = 17.0; // s^-1
        }
        gains[SERVO_INPUTS * SERVO_OUTPUTS - 1] = 1.0;
        let feedback =
            AffineSignal::new(SERVO_INPUTS, SERVO_OUTPUTS, gains, vec![0.0; SERVO_OUTPUTS])
                .map_err(controller_refusal)?;
        let symmetric = |upper: Vec<f64>| {
            SignalLimiter::new(upper.iter().map(|x| -x).collect(), upper)
                .map_err(controller_refusal)
        };
        let mut bounds = vec![24.0; ARM_JOINT_COUNT]; // rad/s²
        bounds.push(MAX_GRIPPER_SPEED_M_PER_S * step_s);
        let mut builder = SystemBuilder::new();
        let pd = builder
            .add("tracking", feedback, ())
            .map_err(controller_refusal)?;
        let limits = builder
            .add("motion_limits", symmetric(bounds)?, ())
            .map_err(controller_refusal)?;
        let errors = Rc::new([const { Cell::new(0.0) }; SERVO_INPUTS]);
        for index in 0..SERVO_INPUTS {
            let input = builder
                .port(pd, &format!("input{index}"))
                .map_err(controller_refusal)?;
            let sample = Rc::clone(&errors);
            builder
                .boundary(
                    input,
                    Box::new(move |_, _, out| out[0] = sample[index].get()),
                )
                .map_err(controller_refusal)?;
        }
        let output = builder.port(pd, "output").map_err(controller_refusal)?;
        let input = builder.port(limits, "input").map_err(controller_refusal)?;
        builder.signal(output, input).map_err(controller_refusal)?;
        Ok(Self {
            command: builder.port(limits, "output").map_err(controller_refusal)?,
            system: builder.seal().map_err(controller_refusal)?,
            errors,
            effort: symmetric(
                catalog
                    .joints()
                    .iter()
                    .map(|j| j.effort_newton_metres)
                    .collect(),
            )?,
            step_s,
        })
    }

    fn track(
        &mut self,
        position_error: [f64; ARM_JOINT_COUNT],
        velocity_error: [f64; ARM_JOINT_COUNT],
        travel_m: f64,
        cx: &Cx<'_>,
    ) -> Result<([f64; ARM_JOINT_COUNT], f64), ManipulationError> {
        for joint in 0..ARM_JOINT_COUNT {
            self.errors[2 * joint].set(position_error[joint]);
            self.errors[2 * joint + 1].set(velocity_error[joint]);
        }
        self.errors[SERVO_INPUTS - 1].set(travel_m);
        self.system
            .step(self.step_s, cx)
            .map_err(controller_refusal)?;
        let command = self.system.last_output(self.command);
        Ok((
            core::array::from_fn(|i| command[i]),
            command[ARM_JOINT_COUNT],
        ))
    }

    // Inverse dynamics needs the current finger reaction. Apply the stateless
    // effort component afterwards, without advancing the servo clock twice.
    fn motor_torque(
        &self,
        request: &[f64],
        cx: &Cx<'_>,
    ) -> Result<[f64; ARM_JOINT_COUNT], ManipulationError> {
        let mut torque = [0.0; ARM_JOINT_COUNT];
        match self
            .effort
            .propose(&(), self.step_s, request, &mut (), &mut torque, cx)
            .map_err(controller_refusal)?
        {
            Proposal::Step(_) => Ok(torque),
            _ => Err(controller_refusal(
                "effort limiter did not accept the sample",
            )),
        }
    }
}

/// Reusable evaluator that constructs the source model and constitutive owners once.
#[derive(Debug, Clone)]
pub struct ManipulationEvaluator {
    config: ManipulationConfig,
    catalog: CatalogRobotModel,
    scene: ManipulationScene,
    initial_object_pose: Se3,
    object_boxes: Vec<(ColliderPose, [f64; 3])>,
    interface: InterfaceSystemRef,
    friction: FrictionLaw,
    contact_frame: ContactFrame,
    step_count: usize,
}

impl ManipulationEvaluator {
    /// Admit a complete fixed benchmark configuration.
    pub fn new(config: ManipulationConfig) -> Result<Self, ManipulationError> {
        validate_config(&config)?;
        let catalog = kuka_lbr_iiwa7_r800()?;
        let definition = TaskDefinition::for_task(config.task);
        let initial_configuration = grasp_configuration(definition.initial_yaw);
        let goal_configuration = grasp_configuration(definition.goal_yaw);
        let initial_object_position_m =
            end_effector_pose(&catalog, &initial_configuration)?.translation();
        let goal_object_position_m =
            end_effector_pose(&catalog, &goal_configuration)?.translation();
        // The pickup flange is pitched. Keep its station and heading, but
        // start the free object resting on a face with its tool-frame +Z down.
        let heading =
            fs_ga::So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, definition.initial_yaw)))?;
        let level =
            heading.body_plus(So3Tangent::new(Vec3::new(0.0, core::f64::consts::PI, 0.0)))?;
        let initial_object_pose = Se3::from_parts(level, initial_object_position_m)?;
        let support_height_m = initial_object_position_m.z - 0.5 * definition.dimensions_m.z;
        if !support_height_m.is_finite() || support_height_m <= 0.0 {
            return Err(ManipulationError::InvalidConfig {
                field: "derived support height",
            });
        }
        if (goal_object_position_m.z - initial_object_position_m.z).abs() > 1.0e-9 {
            return Err(ManipulationError::InvalidConfig {
                field: "source-derived grasp/place support heights",
            });
        }
        let static_mu = config.static_mu.unwrap_or(DEFAULT_STATIC_MU);
        let kinetic_mu = config.kinetic_mu.unwrap_or(DEFAULT_KINETIC_MU);
        let scene = ManipulationScene {
            object_mass_kg: config.object_mass_kg.unwrap_or(definition.mass_kg),
            object_dimensions_m: definition.dimensions_m,
            grasp_half_width_m: definition.grasp_half_width_m,
            initial_object_position_m,
            goal_object_position_m,
            support_height_m,
            obstacle_center_m: definition.obstacle_center_m,
            obstacle_half_extents_m: definition.obstacle_half_extents_m,
            static_friction_mu: static_mu,
            kinetic_friction_mu: kinetic_mu,
            extra_obstacle_count: config.obstacles.len(),
        };
        // The provenance string names the coefficients actually in force, so a
        // caller-overridden interface can never be read back as the owner's
        // declared dry-pad default.
        let provenance = if config.static_mu.is_some() || config.kinetic_mu.is_some() {
            "caller-declared-browser-demo-interface--caller-friction"
        } else {
            "caller-declared-browser-demo-interface"
        };
        let interface = InterfaceSystemRef::new(
            "iiwa-polyurethane-pad--household-object",
            "iiwa-manipulation-rollout-v1",
            provenance,
            InputAuthority::Estimated,
            InterfaceMedium::Dry,
        )?;
        let friction = FrictionLaw::Coulomb {
            static_mu,
            kinetic_mu,
        };
        let contact_frame = ContactFrame::new([1.0, 0.0, 0.0])?;
        let step_count = rounded_step_count(&config)?;
        let preset = ObstacleBox {
            center_m: scene.obstacle_center_m,
            half_extents_m: scene.obstacle_half_extents_m,
            yaw_rad: 0.0,
            role: BodyRole::KeepOut,
        };
        let object_boxes = core::iter::once(preset)
            .chain(config.obstacles.iter().copied())
            .filter(|body| {
                // A shelf above the table can carry the object without
                // counting as a keep-out. The table already owns a flush slab.
                body.role == BodyRole::KeepOut
                    || body.center_m.z > scene.support_height_m - body.half_extents_m.z
            })
            .map(|wall| {
                let h = wall.half_extents_m;
                (wall.body().collider().1, [h.x, h.y, h.z])
            })
            .collect();
        Ok(Self {
            config,
            catalog,
            scene,
            initial_object_pose,
            object_boxes,
            interface,
            friction,
            contact_frame,
            step_count,
        })
    }

    /// Fixed admitted controls.
    #[must_use]
    pub fn config(&self) -> ManipulationConfig {
        self.config.clone()
    }

    /// Source-derived scene geometry and declared object estimates.
    #[must_use]
    pub const fn scene(&self) -> ManipulationScene {
        self.scene
    }

    /// Evaluate one policy without retaining render poses.
    pub fn evaluate(&self, parameters: &[f64]) -> Result<ManipulationReceipt, ManipulationError> {
        self.rollout(parameters, false)
    }

    /// Evaluate one policy and retain decimated owner poses.
    pub fn trace(&self, parameters: &[f64]) -> Result<ManipulationReceipt, ManipulationError> {
        self.rollout(parameters, true)
    }

    fn rollout(
        &self,
        parameters: &[f64],
        retain_trace: bool,
    ) -> Result<ManipulationReceipt, ManipulationError> {
        validate_policy(parameters)?;
        // This evaluator has no wall-clock deadline. A clock-free gate keeps
        // the same deterministic cancellation contract and is safe on
        // wasm32-unknown-unknown, where std::time::Instant::now() traps.
        let collision_gate = CancelGate::new_clock_free();
        let collision_pool = ArenaPool::new(ArenaConfig::default());
        let mut drive = ArmDrive::new(&self.catalog, self.config.step_s)?;
        collision_pool.scope(|arena| {
            let base = BaseState::stationary(Se3::identity());
            let mut joint_position = policy_joint_knots(parameters, 0);
            let mut joint_velocity = [0.0; ARM_JOINT_COUNT];
            project_initial_configuration(&self.catalog, &mut joint_position);
            let mut gripper_width_m = OPEN_GRIPPER_WIDTH_M;
            let mut object_pose = self.initial_object_pose;
            let mut object_velocity_world = Vec3::new(0.0, 0.0, 0.0);
            let mut object_angular_velocity_body = Vec3::new(0.0, 0.0, 0.0);
            let mut grasped = false;
            let mut ever_grasped = false;
            let mut released_after_transport = false;
            let mut first_grasp_time_s = self.config.duration_s;
            let mut grasp_duration_s = 0.0;
            let mut peak_grip_force_n = 0.0_f64;
            let mut minimum_reach_error_m = f64::INFINITY;
            let mut maximum_lift_m = 0.0_f64;
            let mut actuator_work_j = 0.0_f64;
            let mut collision_risk_integral = 0.0_f64;
            let mut possible_collision_time_s = 0.0_f64;
            let mut control_limit_integral = 0.0_f64;
            let trace_capacity = if retain_trace {
                self.step_count / self.config.trace_stride + 2
            } else {
                0
            };
            let mut trace = Vec::with_capacity(trace_capacity);
            let model = self.catalog.model();
            let mut workspace = ArticulatedWorkspace::new(model);
            let mut stops = JointStops::new(&self.catalog, TreeBoundary::Prescribed)?;
            let mut table = TableSupport::new(
                &self.scene,
                self.config.step_s / OBJECT_CONTACT_SUBSTEPS as f64,
            );
            // Each query owns a short-lived arena. Only the accepted endpoint
            // contacts survive to supply the next step's reaction wrenches.
            let query = |poses: &[Se3], object, kernel_id, iteration| {
                arena.scope(|collision_arena| {
                    let collision_cx = Cx::new(
                        &collision_gate,
                        collision_arena,
                        StreamKey {
                            seed: COLLISION_EXECUTION_SEED,
                            kernel_id,
                            tile: 0,
                            iteration,
                        },
                        Budget::INFINITE,
                        ExecMode::Deterministic,
                    );
                    collision_state(
                        poses,
                        object,
                        self.scene,
                        &self.config.obstacles,
                        &collision_cx,
                    )
                })
            };
            let mut kinematics = forward_kinematics_into(
                model,
                base,
                &joint_position,
                &joint_velocity,
                &mut workspace,
            )?;
            let mut collision = query(kinematics.world_from_link, object_pose, 2, 0)?;
            // The initial pose contributes to the clearance gate and query
            // work, but has no elapsed interval to charge to risk or time.
            let mut minimum_certified_clearance_m = collision.minimum_clearance_m;
            let mut collision_query_iterations = u64::from(collision.query_iterations);
            for step in 0..self.step_count {
                let time_s = step as f64 * self.config.step_s;
                let progress = time_s / self.config.duration_s;
                let tool_pose = kinematics.world_from_link[END_EFFECTOR_LINK];
                let tool_position = tool_pose.translation();
                let reach_error = vec_norm(object_pose.translation() - tool_position);
                if !ever_grasped {
                    minimum_reach_error_m = minimum_reach_error_m.min(reach_error);
                }

                let (desired_position, desired_velocity, desired_gripper_width, proposed_excess) =
                    desired_controls(
                        &self.catalog,
                        parameters,
                        progress,
                        self.config.step_s / self.config.duration_s,
                        self.config.step_s,
                    );
                control_limit_integral += proposed_excess * self.config.step_s;
                let control_cx = Cx::new(
                    &collision_gate,
                    arena,
                    StreamKey {
                        seed: COLLISION_EXECUTION_SEED,
                        kernel_id: 0x4152,
                        tile: 0,
                        iteration: step as u64,
                    },
                    Budget::INFINITE,
                    ExecMode::Deterministic,
                );
                let (desired_acceleration, width_delta) = drive.track(
                    core::array::from_fn(|i| desired_position[i] - joint_position[i]),
                    core::array::from_fn(|i| desired_velocity[i] - joint_velocity[i]),
                    desired_gripper_width - gripper_width_m,
                    &control_cx,
                )?;
                gripper_width_m += width_delta;

                let grip = self.pad_contact_state(
                    tool_pose,
                    kinematics.body_twist[END_EFFECTOR_LINK],
                    object_pose,
                    object_velocity_world,
                    object_angular_velocity_body,
                    gripper_width_m,
                    width_delta / self.config.step_s,
                    self.config.step_s,
                )?;
                let mut grip_external = [Wrench::default(); ARM_LINK_COUNT];
                grip_external[END_EFFECTOR_LINK] = grip.wrench_on_tool_body;
                // Use the articulated owner's inverse dynamics as a computed-torque
                // tracker. Feeding a bounded desired acceleration through the exact
                // source inertia/coriolis/gravity model avoids the joint-dependent
                // instability of applying one set of raw torque-space PD gains to
                // links whose reflected inertias differ by orders of magnitude.
                // Note: obstacle contact wrenches are NOT fed into inverse_dynamics
                // so the controller never cancels wall reaction forces.
                let contact_wrenches = link_contact_wrenches(
                    kinematics.world_from_link,
                    kinematics.body_twist,
                    &collision.contacts,
                    ObjectContact {
                        pose: object_pose,
                        linear_world: &mut object_velocity_world,
                        angular_body: &mut object_angular_velocity_body,
                        scene: &self.scene,
                        step_s: self.config.step_s,
                    },
                )?;
                let tracking_force = inverse_dynamics_into(
                    model,
                    base,
                    &joint_position,
                    &joint_velocity,
                    &desired_acceleration,
                    GRAVITY_WORLD_M_PER_S2,
                    &grip_external,
                    &mut workspace,
                )?;
                let generalized_force =
                    drive.motor_torque(tracking_force.generalized_force, &control_cx)?;
                for joint in 0..ARM_JOINT_COUNT {
                    actuator_work_j += (generalized_force[joint] * joint_velocity[joint]).abs()
                        * self.config.step_s;
                }
                let mut forward_external = grip_external;
                for link in 0..ARM_LINK_COUNT {
                    forward_external[link] = Wrench::new(
                        forward_external[link].torque + contact_wrenches[link].torque,
                        forward_external[link].force + contact_wrenches[link].force,
                    );
                }
                let dynamics = forward_dynamics_into(
                    model,
                    base,
                    &joint_position,
                    &joint_velocity,
                    &generalized_force,
                    GRAVITY_WORLD_M_PER_S2,
                    &forward_external,
                    &mut workspace,
                )?;
                for (v, a) in joint_velocity
                    .iter_mut()
                    .zip(dynamics.generalized_acceleration)
                {
                    *v += a * self.config.step_s;
                }
                control_limit_integral += stops
                    .resolve(
                        &joint_position,
                        &mut joint_velocity,
                        Some(self.config.step_s),
                        &mut workspace,
                        &control_cx,
                    )
                    .map_err(controller_refusal)?;
                for joint in 0..ARM_JOINT_COUNT {
                    joint_position[joint] += joint_velocity[joint] * self.config.step_s;
                }

                kinematics = forward_kinematics_into(
                    model,
                    base,
                    &joint_position,
                    &joint_velocity,
                    &mut workspace,
                )?;
                let next_tool_pose = kinematics.world_from_link[END_EFFECTOR_LINK];
                let mut settled_grip = grip;
                for _ in 0..OBJECT_CONTACT_SUBSTEPS {
                    settled_grip = self.pad_contact_state(
                        next_tool_pose,
                        kinematics.body_twist[END_EFFECTOR_LINK],
                        object_pose,
                        object_velocity_world,
                        object_angular_velocity_body,
                        gripper_width_m,
                        width_delta / self.config.step_s,
                        table.step_s,
                    )?;
                    peak_grip_force_n = peak_grip_force_n.max(settled_grip.normal_force_n);
                    self.integrate_object_state(
                        &mut object_pose,
                        &mut object_velocity_world,
                        &mut object_angular_velocity_body,
                        &settled_grip,
                        &mut table,
                        &control_cx,
                    )?;
                }
                let was_grasped = grasped;
                grasped = settled_grip.can_support;
                if !was_grasped && grasped {
                    ever_grasped = true;
                    first_grasp_time_s = first_grasp_time_s.min(time_s + self.config.step_s);
                } else if was_grasped && !grasped {
                    released_after_transport |= maximum_lift_m >= 0.5 * LIFT_TARGET_M;
                }
                if grasped {
                    grasp_duration_s += self.config.step_s;
                }
                maximum_lift_m = maximum_lift_m
                    .max(object_pose.translation().z - self.scene.initial_object_position_m.z);
                collision = query(kinematics.world_from_link, object_pose, 1, step as u64)?;
                collision_risk_integral += collision.risk_m * self.config.step_s;
                minimum_certified_clearance_m =
                    minimum_certified_clearance_m.min(collision.minimum_clearance_m);
                if collision.possible_collision {
                    possible_collision_time_s += self.config.step_s;
                }
                collision_query_iterations = collision_query_iterations
                    .saturating_add(u64::from(collision.query_iterations));

                let final_step = step + 1 == self.step_count;
                if retain_trace && (final_step || step.is_multiple_of(self.config.trace_stride)) {
                    trace.push(trace_sample(
                        if final_step {
                            self.step_count as f64 * self.config.step_s
                        } else {
                            time_s + self.config.step_s
                        },
                        kinematics.world_from_link,
                        object_pose,
                        gripper_width_m,
                        settled_grip.normal_force_n,
                        grasped,
                    ));
                }
            }

            let final_object_error_m =
                vec_norm(object_pose.translation() - self.scene.goal_object_position_m);
            let placed = ever_grasped
                && released_after_transport
                && maximum_lift_m >= LIFT_TARGET_M
                && final_object_error_m <= PLACEMENT_TOLERANCE_M
                && collision_risk_integral == 0.0
                && minimum_certified_clearance_m >= PLACEMENT_CLEARANCE_M
                && possible_collision_time_s == 0.0
                && !grasped;
            let grasp_penalty = if ever_grasped { 0.0 } else { 220.0 };
            let release_penalty = if released_after_transport { 0.0 } else { 100.0 };
            let lift_penalty = 160.0 * (1.0 - maximum_lift_m / LIFT_TARGET_M).clamp(0.0, 1.0);
            let placement_bonus = if placed { 180.0 } else { 0.0 };
            let objective = 320.0 * final_object_error_m.min(2.0)
                + 80.0 * minimum_reach_error_m.min(1.0)
                + lift_penalty
                + grasp_penalty
                + release_penalty
                + 45.0 * collision_risk_integral
                + 18.0 * control_limit_integral
                + 0.0015 * actuator_work_j
                - placement_bonus;
            let receipt = ManipulationReceipt {
                objective,
                final_object_error_m,
                minimum_reach_error_m,
                maximum_lift_m,
                actuator_work_j,
                collision_risk_integral,
                minimum_certified_clearance_m,
                possible_collision_time_s,
                collision_query_iterations,
                control_limit_integral,
                joint_stop_dissipation_j: stops.dissipated_j,
                peak_joint_stop_impulse_n_m_s: stops.peak_impulse_n_m_s,
                first_grasp_time_s,
                grasp_duration_s,
                peak_grip_force_n,
                ever_grasped,
                released_after_transport,
                placed,
                completed_steps: self.step_count,
                trace,
            };
            validate_receipt(&receipt)?;
            Ok(receipt)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn pad_contact_state(
        &self,
        tool_pose: Se3,
        tool_twist_body: Twist,
        object_pose: Se3,
        object_velocity_world: Vec3,
        object_angular_velocity_body: Vec3,
        gripper_width_m: f64,
        gripper_speed_m_per_s: f64,
        contact_step_s: f64,
    ) -> Result<PadContactState, ManipulationError> {
        let tool_from_object = tool_pose.inverse()?.compose(object_pose)?;
        let relative = tool_from_object.translation();
        let angular_error_tool = tool_from_object.log().angular;
        let angular_error = vec_norm(angular_error_tool);
        let object_half_extents = Vec3::new(
            self.scene.grasp_half_width_m,
            0.5 * self.scene.object_dimensions_m.y,
            0.5 * self.scene.object_dimensions_m.z,
        );
        let object_axes_tool = [
            tool_from_object
                .rotation()
                .rotate(Vec3::new(1.0, 0.0, 0.0))?,
            tool_from_object
                .rotation()
                .rotate(Vec3::new(0.0, 1.0, 0.0))?,
            tool_from_object
                .rotation()
                .rotate(Vec3::new(0.0, 0.0, 1.0))?,
        ];
        let projected_x = projected_half_extent(object_axes_tool, object_half_extents, 0);
        let projected_y = projected_half_extent(object_axes_tool, object_half_extents, 1);
        let projected_z = projected_half_extent(object_axes_tool, object_half_extents, 2);
        // The certified envelope pass owns approach collision. This reduced
        // constitutive solve owns only an actuated parallel-jaw grasp, so an
        // entirely open jaw must not behave like an undeclared broad collision
        // manifold and kick an object before the squeeze command begins.
        // The inward-facing pressure law only applies while the object
        // overlaps the jaw opening. Beyond either finger it would pull a
        // dropped object back across the gap at maximum indentation.
        let pads_overlap_object = gripper_width_m < OPEN_GRIPPER_WIDTH_M - 1.0e-6
            && relative.x.abs() < projected_x + 0.5 * gripper_width_m
            && relative.y.abs() <= projected_y + PAD_FACE_HALF_WIDTH_M
            && relative.z.abs() <= projected_z + PAD_FACE_HALF_HEIGHT_M;
        if !pads_overlap_object {
            return Ok(PadContactState::default());
        }

        let tool_rotation = tool_pose.rotation();
        let tool_velocity_world = tool_rotation.rotate(tool_twist_body.linear)?;
        let tool_angular_velocity_world = tool_rotation.rotate(tool_twist_body.angular)?;
        let object_angular_velocity_world = object_pose
            .rotation()
            .rotate(object_angular_velocity_body)?;
        let relative_angular_velocity_tool = tool_rotation
            .inverse()
            .rotate(object_angular_velocity_world - tool_angular_velocity_world)?;
        let relative_center_velocity_tool = tool_rotation.inverse().rotate(
            object_velocity_world
                - tool_velocity_world
                - tool_angular_velocity_world
                    .cross(object_pose.translation() - tool_pose.translation()),
        )?;
        let gravity_tool = tool_rotation
            .inverse()
            .rotate(GRAVITY_WORLD_M_PER_S2.scale(self.scene.object_mass_kg))?;
        let tangential_damping_n_s_per_m = 2.0
            * PAD_TANGENTIAL_DAMPING_RATIO
            * (PAD_TANGENTIAL_STIFFNESS_N_PER_M * self.scene.object_mass_kg).sqrt();
        let desired_total_tangent_tool = Vec3::new(
            0.0,
            -gravity_tool.y
                - PAD_TANGENTIAL_STIFFNESS_N_PER_M * relative.y
                - tangential_damping_n_s_per_m * relative_center_velocity_tool.y,
            -gravity_tool.z
                - PAD_TANGENTIAL_STIFFNESS_N_PER_M * relative.z
                - tangential_damping_n_s_per_m * relative_center_velocity_tool.z,
        );
        let desired_pad_tangent_tool = desired_total_tangent_tool.scale(0.5);
        let object_inertia_body =
            box_inertia_diagonal(self.scene.object_mass_kg, self.scene.object_dimensions_m);
        let rotational_damping_tool = Vec3::new(
            critical_rotational_damping(object_axes_tool, object_inertia_body, 0),
            critical_rotational_damping(object_axes_tool, object_inertia_body, 1),
            critical_rotational_damping(object_axes_tool, object_inertia_body, 2),
        );
        let desired_total_torque_tool = Vec3::new(
            -PAD_ROTATIONAL_STIFFNESS_NM_PER_RAD * angular_error_tool.x
                - rotational_damping_tool.x * relative_angular_velocity_tool.x,
            -PAD_ROTATIONAL_STIFFNESS_NM_PER_RAD * angular_error_tool.y
                - rotational_damping_tool.y * relative_angular_velocity_tool.y,
            -PAD_ROTATIONAL_STIFFNESS_NM_PER_RAD * angular_error_tool.z
                - rotational_damping_tool.z * relative_angular_velocity_tool.z,
        );
        // The opposing face centres are at +/- r. The best-aligned box
        // axis has positive projection of magnitude at least 1/sqrt(3).
        let r = box_face_center_offset(
            object_axes_tool,
            object_half_extents,
            Vec3::new(1.0, 0.0, 0.0),
        );
        let mut pads = [(-1.0, 0.0, Vec3::default()), (1.0, 0.0, Vec3::default())];
        for (side, load, velocity) in &mut pads {
            let indentation_m = r.x + *side * relative.x - 0.5 * gripper_width_m;
            if indentation_m <= 0.0 {
                continue;
            }
            // Compare both velocities at the same point. Rigid co-rotation
            // of an off-centre grasp must not look like sliding on the pad.
            *velocity = relative_center_velocity_tool
                + relative_angular_velocity_tool.cross(r.scale(*side))
                - Vec3::new(*side * 0.5 * gripper_speed_m_per_s, 0.0, 0.0);
            *load = self.pad_force(
                indentation_m.min(MAX_PAD_INDENTATION_M),
                *side * velocity.x,
                contact_step_s,
            )?;
        }
        let bilateral_geometry = pads.iter().all(|(_, load, _)| *load > 0.0);
        let normal_force_n = pads[0].1 + pads[1].1;
        // The two normal forces already produce a moment when r is tilted.
        // Split the remaining torque between opposing shear and pad torsion.
        let remaining = desired_total_torque_tool - r.cross(Vec3::new(-normal_force_n, 0.0, 0.0));
        let shear = Vec3::new(0.0, remaining.z, -remaining.y).scale(0.5 / r.x);
        let desired_torsion_nm = 0.5 * remaining.x - r.cross(shear).x;
        let mut force_on_object_tool = Vec3::default();
        let mut torque_on_object_tool = Vec3::default();
        let mut static_capacity_n = 0.0;
        let mut commanded_wrench_within_capacity = true;
        for (side, pad_normal_force_n, contact_velocity_tool) in pads {
            if pad_normal_force_n == 0.0 {
                continue;
            }
            let tangential_velocity_tool =
                Vec3::new(0.0, contact_velocity_tool.y, contact_velocity_tool.z);
            let slip = TangentialSlip::new(
                &self.contact_frame,
                [
                    tangential_velocity_tool.x,
                    tangential_velocity_tool.y,
                    tangential_velocity_tool.z,
                ],
            )?;
            let friction = self
                .friction
                .evaluate(&self.interface, pad_normal_force_n, slip)?;
            let slip_speed_m_per_s = vec_norm(tangential_velocity_tool);
            // Equal tangential components generate the commanded centre force;
            // opposing components generate the y/z restoring moments of a
            // parallel-jaw grasp. The owner-provided Coulomb limit bounds the
            // combined request at each pad.
            let desired_pad_wrench_tangent_tool = desired_pad_tangent_tool + shear.scale(side);
            let desired_tangent_magnitude_n = vec_norm(desired_pad_wrench_tangent_tool);
            commanded_wrench_within_capacity &=
                desired_tangent_magnitude_n <= friction.static_limit;
            let tangent_force_tool = if !bilateral_geometry {
                let traction = friction.traction_n();
                Vec3::new(traction[0], traction[1], traction[2])
            } else if desired_tangent_magnitude_n <= friction.static_limit
                && slip_speed_m_per_s <= PAD_STICK_SPEED_M_PER_S
            {
                desired_pad_wrench_tangent_tool
            } else if slip_speed_m_per_s > 1.0e-12 {
                let traction = friction.traction_n();
                Vec3::new(traction[0], traction[1], traction[2])
            } else {
                clamp_vector_norm(desired_pad_wrench_tangent_tool, friction.static_limit)
            };
            let torsion_limit_nm = friction.static_limit * PAD_EFFECTIVE_RADIUS_M;
            commanded_wrench_within_capacity &= desired_torsion_nm.abs() <= torsion_limit_nm;
            let torsional_velocity_rad_per_s = relative_angular_velocity_tool.x;
            let torsional_surface_speed_m_per_s =
                torsional_velocity_rad_per_s.abs() * PAD_EFFECTIVE_RADIUS_M;
            let torsional_slip = TangentialSlip::new(
                &self.contact_frame,
                [
                    0.0,
                    0.0,
                    torsional_velocity_rad_per_s * PAD_EFFECTIVE_RADIUS_M,
                ],
            )?;
            let torsional_friction =
                self.friction
                    .evaluate(&self.interface, pad_normal_force_n, torsional_slip)?;
            let sliding_torsion_nm = if torsional_velocity_rad_per_s.abs() > 1.0e-12 {
                -torsional_velocity_rad_per_s.signum()
                    * vec_norm(Vec3::new(
                        torsional_friction.traction_n()[0],
                        torsional_friction.traction_n()[1],
                        torsional_friction.traction_n()[2],
                    ))
                    * PAD_EFFECTIVE_RADIUS_M
            } else {
                0.0
            };
            let torsion_on_object_nm = if !bilateral_geometry {
                sliding_torsion_nm
            } else if desired_torsion_nm.abs() <= torsion_limit_nm
                && torsional_surface_speed_m_per_s <= PAD_STICK_SPEED_M_PER_S
            {
                desired_torsion_nm
            } else if torsional_velocity_rad_per_s.abs() > 1.0e-12 {
                sliding_torsion_nm
            } else {
                desired_torsion_nm.clamp(-torsion_limit_nm, torsion_limit_nm)
            };
            let pad_force_on_object_tool = Vec3::new(
                -side * pad_normal_force_n,
                tangent_force_tool.y,
                tangent_force_tool.z,
            );
            force_on_object_tool = force_on_object_tool + pad_force_on_object_tool;
            torque_on_object_tool = torque_on_object_tool
                + r.scale(side).cross(pad_force_on_object_tool)
                + Vec3::new(torsion_on_object_nm, 0.0, 0.0);
            static_capacity_n += friction.static_limit;
        }

        Ok(PadContactState {
            normal_force_n,
            can_support: bilateral_geometry
                && angular_error <= 0.55
                && vec_norm(desired_total_tangent_tool) <= static_capacity_n
                && commanded_wrench_within_capacity,
            force_on_object_world: tool_rotation.rotate(force_on_object_tool)?,
            torque_on_object_world: tool_rotation.rotate(torque_on_object_tool)?,
            wrench_on_tool_body: Wrench::new(
                (torque_on_object_tool + relative.cross(force_on_object_tool)).scale(-1.0),
                force_on_object_tool.scale(-1.0),
            ),
        })
    }

    fn pad_force(
        &self,
        indentation_m: f64,
        indentation_rate_m_per_s: f64,
        step_s: f64,
    ) -> Result<f64, ManipulationError> {
        let mut request = pad_request(self.interface.clone(), step_s);
        request.indentation_m = indentation_m;
        request.indentation_rate_m_per_s = indentation_rate_m_per_s;
        match request.evaluate()? {
            NormalPatchReceipt::Point(receipt) => Ok(receipt.normal_force_n),
            NormalPatchReceipt::Line(_) => Err(ManipulationError::UnexpectedContactReceipt),
        }
    }

    // Each wall supplies one compliant patch. Average the penetrating
    // depths and take their centre of pressure so clipping a face into
    // more vertices does not multiply the interface stiffness.
    fn apply_object_contacts(
        &self,
        pose: Se3,
        linear_world: &mut Vec3,
        angular_body: &mut Vec3,
        inertia: Vec3,
        step_s: f64,
    ) -> Result<(), ManipulationError> {
        let [x, y, z, w, i, j, k] = pose_words(pose);
        let object = ColliderPose::from_quaternion([x, y, z], [w, i, j, k]).map_err(|_| {
            fs_query::QueryError::InvalidSeparationArithmetic {
                reason: "invalid moving object pose",
            }
        })?;
        let half = self.scene.object_dimensions_m.scale(0.5);
        let mut contacts = [ContactPoint::ZERO; BOX_BOX_MAX_CONTACTS];
        for (wall, extents) in &self.object_boxes {
            let count = box_box(
                &mut contacts,
                &ContactQuery::EXACT,
                &object,
                [half.x, half.y, half.z],
                wall,
                *extents,
            )
            .map_err(|_| fs_query::QueryError::InvalidSeparationArithmetic {
                reason: "object-wall manifold query refused",
            })?;
            let mut weight = 0.0;
            let mut active = 0;
            let mut moment = Vec3::new(0.0, 0.0, 0.0);
            for point in &contacts[..count] {
                if point.depth() > 0.0 {
                    let [x, y, z] = object.inverse_transform_point(point.position);
                    moment = moment + Vec3::new(x, y, z).scale(point.depth());
                    weight += point.depth();
                    active += 1;
                }
            }
            if active == 0 {
                continue;
            }
            // box_box returns a common normal from the object to the wall.
            let [nx, ny, nz] = object.inverse_transform_vector(contacts[0].normal);
            let velocity = Twist::new(
                *angular_body,
                pose.rotation().inverse().rotate(*linear_world)?,
            );
            let delta = ARM_CONTACT.free_body_velocity_change(
                weight / f64::from(active),
                Vec3::new(-nx, -ny, -nz),
                moment.scale(1.0 / weight),
                velocity,
                self.scene.object_mass_kg,
                inertia,
                step_s,
            )?;
            *linear_world = *linear_world + pose.rotation().rotate(delta.linear)?;
            *angular_body = *angular_body + delta.angular;
        }
        Ok(())
    }

    fn integrate_object_state(
        &self,
        object_pose: &mut Se3,
        object_velocity_world: &mut Vec3,
        object_angular_velocity_body: &mut Vec3,
        grip: &PadContactState,
        table: &mut TableSupport<'_>,
        cx: &Cx<'_>,
    ) -> Result<(), ManipulationError> {
        let step_s = table.step_s;
        let inertia = table.inertia;
        self.apply_object_contacts(
            *object_pose,
            object_velocity_world,
            object_angular_velocity_body,
            inertia,
            step_s,
        )?;

        let rot = object_pose.rotation();
        let mass = self.scene.object_mass_kg;
        let initial_velocity = *object_velocity_world;
        let acceleration = GRAVITY_WORLD_M_PER_S2 + grip.force_on_object_world.scale(1.0 / mass);
        *object_velocity_world = initial_velocity + acceleration.scale(step_s);
        let omega = *object_angular_velocity_body;
        let momentum = Vec3::new(
            inertia.x * omega.x,
            inertia.y * omega.y,
            inertia.z * omega.z,
        );
        let torque = rot.inverse().rotate(grip.torque_on_object_world)? - omega.cross(momentum);
        *object_angular_velocity_body = omega + table.inverse_inertia(torque).scale(step_s);

        let displacement = table.resolve(
            *object_pose,
            initial_velocity,
            object_velocity_world,
            object_angular_velocity_body,
            cx,
        )?;
        let rotation =
            rot.body_plus(So3Tangent::new(object_angular_velocity_body.scale(step_s)))?;
        *object_pose = Se3::from_parts(rotation, object_pose.translation() + displacement)?;
        Ok(())
    }
}

/// One unilateral spring and dashpot per corner. Four loaded corners recover
/// the level table's stiffness and damping. The eight impulses share the same
/// rigid body, so solving them together avoids an order-dependent rocking bias.
struct TableSupport<'a> {
    scene: &'a ManipulationScene,
    step_s: f64,
    inertia: Vec3,
    corners: [Vec3; 8],
    qp: BoxQpWorkspace,
}

impl<'a> TableSupport<'a> {
    fn new(scene: &'a ManipulationScene, step_s: f64) -> Self {
        let half = scene.object_dimensions_m.scale(0.5);
        Self {
            scene,
            step_s,
            inertia: box_inertia_diagonal(scene.object_mass_kg, scene.object_dimensions_m),
            corners: core::array::from_fn(|i| {
                Vec3::new(
                    if i & 1 == 0 { -half.x } else { half.x },
                    if i & 2 == 0 { -half.y } else { half.y },
                    if i & 4 == 0 { -half.z } else { half.z },
                )
            }),
            qp: BoxQpWorkspace::new(8),
        }
    }

    fn inverse_inertia(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            v.x / self.inertia.x,
            v.y / self.inertia.y,
            v.z / self.inertia.z,
        )
    }

    /// Apply the table impulse to the free velocities and return the integrated
    /// world displacement, including any stop partway through the substep.
    fn resolve(
        &mut self,
        pose: Se3,
        initial: Vec3,
        velocity: &mut Vec3,
        omega: &mut Vec3,
        cx: &Cx<'_>,
    ) -> Result<Vec3, ManipulationError> {
        let h = self.step_s;
        let mass = self.scene.object_mass_kg;
        let n = pose.rotation().inverse().rotate(Vec3::new(0.0, 0.0, 1.0))?;
        let height = pose.translation().z - self.scene.support_height_m;
        let k = 80_000.0 * mass / 4.0;
        let c = 2.0 * 0.95 * (mass * k / 4.0).sqrt();
        let drag = c + h * k;
        let arms = self.corners.map(|r| r.cross(n));
        let gradient: [f64; 8] = core::array::from_fn(|i| {
            let gap = height + self.corners[i].dot(n);
            // Backward Euler on compression max(0, -gap). For an open
            // corner the dashpot only sees motion after the gap closes.
            let bias = if gap > 0.0 { gap / h } else { k * gap / drag };
            velocity.z + arms[i].dot(*omega) + bias
        });
        if gradient.iter().all(|&g| g >= 0.0) {
            return Ok(velocity.scale(h));
        }

        // H_ij = J_i M^-1 J_j^T + delta_ij / (h (c + h k)).
        // Complementarity gives either a compressive impulse or zero load.
        let response = arms.map(|arm| self.inverse_inertia(arm));
        let mut matrix = [0.0; 64];
        for i in 0..8 {
            for j in 0..8 {
                matrix[i * 8 + j] = 1.0 / mass + arms[i].dot(response[j]);
            }
            matrix[i * 8 + i] += 1.0 / (h * drag);
        }
        let mut impulses = [0.0; 8];
        let report = solve_box_qp_with_cx(
            &matrix,
            &gradient,
            Some(&[0.0; 8]),
            None,
            BoxQpOptions {
                min_grad_sq: 1.0e-22,
                ..BoxQpOptions::default()
            },
            &mut impulses,
            &mut self.qp,
            cx,
        )
        .map_err(|e| controller_refusal(format!("table contact: {e}")))?;
        if !report.status.is_converged() {
            return Err(controller_refusal(format!(
                "table contact: {:?}",
                report.status
            )));
        }
        let normal_impulse = impulses.iter().sum::<f64>();
        velocity.z += normal_impulse / mass;
        for (dw, impulse) in response.into_iter().zip(impulses) {
            *omega = *omega + dw.scale(impulse);
        }

        // Reduced friction model: dry sliding at the centre and a separate
        // torsional resistance about the world normal in body coordinates.
        let capacity = self.scene.kinetic_friction_mu * normal_impulse;
        let half = self.scene.object_dimensions_m.scale(0.5);
        let spin_limit = capacity * 0.35 * half.x.hypot(half.y);
        let spin_response = self.inverse_inertia(n);
        let spin_impulse = (omega.dot(n) / n.dot(spin_response)).clamp(-spin_limit, spin_limit);
        *omega = *omega - spin_response.scale(spin_impulse);

        let speed = velocity.x.hypot(velocity.y);
        let dv = capacity / mass;
        let mut moving_s = h;
        if speed > dv {
            let remaining = 1.0 - dv / speed;
            velocity.x *= remaining;
            velocity.y *= remaining;
        } else {
            // The deceleration along the initial slide includes both the
            // applied load and friction. Only integrate until motion stops.
            let start_speed = initial.x.hypot(initial.y);
            if start_speed > 0.0 {
                let along = (initial.x * velocity.x + initial.y * velocity.y) / start_speed;
                moving_s *= start_speed / (start_speed + (dv - along).max(0.0));
            }
            velocity.x = 0.0;
            velocity.y = 0.0;
        }
        Ok(Vec3::new(
            0.5 * moving_s * (initial.x + velocity.x),
            0.5 * moving_s * (initial.y + velocity.y),
            h * velocity.z,
        ))
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PadContactState {
    normal_force_n: f64,
    can_support: bool,
    force_on_object_world: Vec3,
    torque_on_object_world: Vec3,
    wrench_on_tool_body: Wrench,
}

fn projected_half_extent(axes: [Vec3; 3], half_extents: Vec3, component: usize) -> f64 {
    let extents = [half_extents.x, half_extents.y, half_extents.z];
    axes.into_iter()
        .zip(extents)
        .map(|(axis, extent)| {
            let coordinate = match component {
                0 => axis.x,
                1 => axis.y,
                _ => axis.z,
            };
            coordinate.abs() * extent
        })
        .sum()
}

fn critical_rotational_damping(axes: [Vec3; 3], inertia_body: Vec3, component: usize) -> f64 {
    let inertias = [inertia_body.x, inertia_body.y, inertia_body.z];
    let effective_inertia = axes
        .into_iter()
        .zip(inertias)
        .map(|(axis, inertia)| {
            let coordinate = match component {
                0 => axis.x,
                1 => axis.y,
                _ => axis.z,
            };
            coordinate * coordinate * inertia
        })
        .sum::<f64>();
    2.0 * PAD_ROTATIONAL_DAMPING_RATIO
        * (PAD_ROTATIONAL_STIFFNESS_NM_PER_RAD * effective_inertia).sqrt()
}

fn box_face_center_offset(axes: [Vec3; 3], half_extents: Vec3, direction: Vec3) -> Vec3 {
    let extents = [half_extents.x, half_extents.y, half_extents.z];
    let (axis, extent, alignment) = axes
        .into_iter()
        .zip(extents)
        .map(|(axis, extent)| (axis, extent, direction.dot(axis)))
        .max_by(|left, right| left.2.abs().total_cmp(&right.2.abs()))
        .expect("an oriented box always declares three axes");
    axis.scale(if alignment < 0.0 { -extent } else { extent })
}

fn clamp_vector_norm(vector: Vec3, maximum: f64) -> Vec3 {
    let norm = vec_norm(vector);
    if norm > maximum && norm > 0.0 {
        vector.scale(maximum / norm)
    } else {
        vector
    }
}

fn box_inertia_diagonal(mass_kg: f64, dimensions_m: Vec3) -> Vec3 {
    Vec3::new(
        mass_kg * (dimensions_m.y * dimensions_m.y + dimensions_m.z * dimensions_m.z) / 12.0,
        mass_kg * (dimensions_m.x * dimensions_m.x + dimensions_m.z * dimensions_m.z) / 12.0,
        mass_kg * (dimensions_m.x * dimensions_m.x + dimensions_m.y * dimensions_m.y) / 12.0,
    )
}

/// Disclosed source-feasible curriculum mean in the exact 128-coordinate layout.
#[must_use]
pub fn manipulation_curriculum_mean(task: ManipulationTask) -> [f64; ARM_POLICY_DIMENSION] {
    let mut mean = planar_curriculum_mean(task);
    if task == ManipulationTask::BackyardTrowel {
        // Keep the base at zero yaw during pickup so the upper arm stays
        // on the near side of the box. Swivel every knot by the same amount
        // to avoid unwinding the elbow while carrying the tool.
        let swivel = -TaskDefinition::for_task(task).initial_yaw;
        for knot in 0..ARM_POLICY_KNOTS {
            let q = swivel_configuration(policy_joint_knots(&mean, knot), swivel);
            for (joint, angle) in q.into_iter().enumerate() {
                mean[joint * ARM_POLICY_KNOTS + knot] = angle;
            }
        }
    }
    mean
}

// The iiwa's two equal 0.4 m spans put the wrist centre on the elbow
// bisector. Its distance from the shoulder is fixed by joint 4. Match its
// transverse and in-plane projections in the new base frame to solve joints
// 3 and 2 on the near-elbow branch. Only used for the fixed planar knots.
fn swivel_configuration(q: [f64; ARM_JOINT_COUNT], swivel: f64) -> [f64; ARM_JOINT_COUNT] {
    use fs_ga::Quat;
    use fs_math::det::{asin, atan2, cos, hypot, sin_cos};

    let half_elbow = 0.5 * q[3];
    let (sa, ca) = sin_cos(half_elbow);
    let (st, ct) = sin_cos(half_elbow - q[1]);
    let (ss, cs) = sin_cos(swivel);
    let roll = -asin(st * ss / sa);
    let shoulder = atan2(sa * cos(roll), ca) - atan2(st * cs, ct);

    // Remove the new upper-arm rotation from the original flange target.
    // Extract the wrist Z-Y-Z angles on the negative middle-angle branch.
    let z = Vec3::new(0.0, 0.0, 1.0);
    let rz = |angle| Quat::from_axis_angle(z, angle);
    let ry = |angle| Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), angle);
    let upper = rz(swivel) * ry(shoulder) * rz(roll) * ry(-q[3]);
    let wrist = upper.conjugate() * ry(q[1] - q[3] + q[5]);
    let col = wrist.rotate(z);
    let row = wrist.conjugate().rotate(z);
    [
        q[0] + swivel,
        shoulder,
        roll,
        q[3],
        atan2(-col.y, -col.x),
        -atan2(hypot(col.x, col.y), col.z),
        atan2(-row.y, row.x),
    ]
}

/// The curriculum mean before the base swivel: the arm stays in one vertical plane.
/// For `BackyardTrowel` it places the tool but fails clearance, which is why
/// [`manipulation_curriculum_mean`] swivels it. Kept as the known-bad case.
#[must_use]
pub fn planar_curriculum_mean(task: ManipulationTask) -> [f64; ARM_POLICY_DIMENSION] {
    let definition = TaskDefinition::for_task(task);
    let mut mean = [0.0; ARM_POLICY_DIMENSION];
    for knot in 0..ARM_POLICY_KNOTS {
        let progress = knot as f64 / (ARM_POLICY_KNOTS - 1) as f64;
        let configuration = reference_configuration(definition, progress);
        for joint in 0..ARM_JOINT_COUNT {
            mean[joint * ARM_POLICY_KNOTS + knot] = configuration[joint];
        }
        mean[ARM_JOINT_COUNT * ARM_POLICY_KNOTS + knot] =
            reference_gripper_width(definition, progress);
    }
    mean
}

fn validate_config(config: &ManipulationConfig) -> Result<(), ManipulationError> {
    if !config.step_s.is_finite() || !(1.0 / 240.0..=1.0 / 45.0).contains(&config.step_s) {
        return Err(ManipulationError::InvalidConfig { field: "step_s" });
    }
    if let Some(mass_kg) = config.object_mass_kg
        && (!mass_kg.is_finite() || !(0.02..=20.0).contains(&mass_kg))
    {
        return Err(ManipulationError::InvalidConfig {
            field: "object_mass_kg",
        });
    }
    for (field, mu) in [
        ("static_mu", config.static_mu),
        ("kinetic_mu", config.kinetic_mu),
    ] {
        if let Some(mu) = mu
            && (!mu.is_finite() || mu <= 0.05 || mu > 2.5)
        {
            return Err(ManipulationError::InvalidConfig { field });
        }
    }
    let static_mu = config.static_mu.unwrap_or(DEFAULT_STATIC_MU);
    let kinetic_mu = config.kinetic_mu.unwrap_or(DEFAULT_KINETIC_MU);
    if kinetic_mu > static_mu {
        return Err(ManipulationError::InvalidConfig {
            field: "kinetic_mu exceeds static_mu",
        });
    }
    if config.obstacles.len() > MAX_DECLARED_OBSTACLES {
        return Err(ManipulationError::InvalidConfig {
            field: "declared obstacle count",
        });
    }
    for obstacle in &config.obstacles {
        let center = [
            obstacle.center_m.x,
            obstacle.center_m.y,
            obstacle.center_m.z,
        ];
        let half = [
            obstacle.half_extents_m.x,
            obstacle.half_extents_m.y,
            obstacle.half_extents_m.z,
        ];
        if !obstacle.yaw_rad.is_finite()
            || center
                .iter()
                .any(|value| !value.is_finite() || value.abs() > 10.0)
            || (obstacle.role == BodyRole::Support
                && (2.0 * half[2] <= ARM_SUPPORT_SURFACE_SKIN_M
                    || support_sink_limit_body(*obstacle).half_extents_m.z <= 0.0))
            || half
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.001 || *value > 5.0)
        {
            return Err(ManipulationError::InvalidConfig {
                field: "declared obstacle geometry",
            });
        }
    }
    if !config.duration_s.is_finite()
        || !(3.0..=6.0).contains(&config.duration_s)
        || config.duration_s < config.step_s
    {
        return Err(ManipulationError::InvalidConfig {
            field: "duration_s",
        });
    }
    if !(1..=1_000).contains(&config.trace_stride) {
        return Err(ManipulationError::InvalidConfig {
            field: "trace_stride",
        });
    }
    Ok(())
}

fn rounded_step_count(config: &ManipulationConfig) -> Result<usize, ManipulationError> {
    let steps = (config.duration_s / config.step_s).round();
    if !steps.is_finite() || !(1.0..=1_440.0).contains(&steps) {
        return Err(ManipulationError::InvalidConfig {
            field: "rounded step count",
        });
    }
    Ok(steps as usize)
}

fn validate_policy(parameters: &[f64]) -> Result<(), ManipulationError> {
    if parameters.len() != ARM_POLICY_DIMENSION {
        return Err(ManipulationError::ParameterCount {
            expected: ARM_POLICY_DIMENSION,
            actual: parameters.len(),
        });
    }
    for (index, value) in parameters.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(ManipulationError::NonFiniteParameter { index });
        }
    }
    Ok(())
}

fn project_initial_configuration(
    catalog: &CatalogRobotModel,
    position: &mut [f64; ARM_JOINT_COUNT],
) {
    for (value, metadata) in position.iter_mut().zip(catalog.joints()) {
        *value = value.clamp(metadata.lower_position_rad, metadata.upper_position_rad);
    }
}

fn policy_joint_knots(parameters: &[f64], knot: usize) -> [f64; ARM_JOINT_COUNT] {
    core::array::from_fn(|joint| parameters[joint * ARM_POLICY_KNOTS + knot])
}

fn desired_controls(
    catalog: &CatalogRobotModel,
    parameters: &[f64],
    progress: f64,
    progress_step: f64,
    step_s: f64,
) -> ([f64; ARM_JOINT_COUNT], [f64; ARM_JOINT_COUNT], f64, f64) {
    let (raw_position, raw_width) = interpolate_policy(parameters, progress);
    let (next_position, _) = interpolate_policy(parameters, (progress + progress_step).min(1.0));
    let mut desired_position = [0.0; ARM_JOINT_COUNT];
    let mut desired_velocity = [0.0; ARM_JOINT_COUNT];
    let mut excess = 0.0;
    for joint in 0..ARM_JOINT_COUNT {
        let metadata = catalog.joints()[joint];
        desired_position[joint] =
            raw_position[joint].clamp(metadata.lower_position_rad, metadata.upper_position_rad);
        let next =
            next_position[joint].clamp(metadata.lower_position_rad, metadata.upper_position_rad);
        desired_velocity[joint] = ((next - desired_position[joint]) / step_s).clamp(
            -metadata.velocity_rad_per_second,
            metadata.velocity_rad_per_second,
        );
        excess += (raw_position[joint] - desired_position[joint]).abs();
    }
    let desired_width = raw_width.clamp(MIN_GRIPPER_WIDTH_M, OPEN_GRIPPER_WIDTH_M);
    excess += 20.0 * (raw_width - desired_width).abs();
    (desired_position, desired_velocity, desired_width, excess)
}

fn interpolate_policy(parameters: &[f64], progress: f64) -> ([f64; ARM_JOINT_COUNT], f64) {
    let coordinate = progress.clamp(0.0, 1.0) * (ARM_POLICY_KNOTS - 1) as f64;
    let left = (coordinate.floor() as usize).min(ARM_POLICY_KNOTS - 1);
    let right = (left + 1).min(ARM_POLICY_KNOTS - 1);
    let blend = smoothstep(coordinate - left as f64);
    let mut joints = [0.0; ARM_JOINT_COUNT];
    for (joint, value) in joints.iter_mut().enumerate() {
        let offset = joint * ARM_POLICY_KNOTS;
        *value = lerp(parameters[offset + left], parameters[offset + right], blend);
    }
    let offset = ARM_JOINT_COUNT * ARM_POLICY_KNOTS;
    let width = lerp(parameters[offset + left], parameters[offset + right], blend);
    (joints, width)
}

fn reference_configuration(definition: TaskDefinition, progress: f64) -> [f64; ARM_JOINT_COUNT] {
    let home = home_configuration(0.5 * (definition.initial_yaw + definition.goal_yaw));
    let pregrasp = pregrasp_configuration(definition.initial_yaw);
    let grasp = grasp_configuration(definition.initial_yaw);
    let lift_initial = lift_configuration(definition.initial_yaw);
    let lift_goal = lift_configuration(definition.goal_yaw);
    let place = grasp_configuration(definition.goal_yaw);
    if progress < 0.18 {
        blend_configuration(home, pregrasp, progress / 0.18)
    } else if progress < 0.32 {
        blend_configuration(pregrasp, grasp, (progress - 0.18) / 0.14)
    } else if progress < 0.52 {
        grasp
    } else if progress < 0.72 {
        blend_configuration(grasp, lift_initial, (progress - 0.52) / 0.20)
    } else if progress < 0.74 {
        lift_initial
    } else if progress < 0.88 {
        blend_configuration(lift_initial, lift_goal, (progress - 0.74) / 0.14)
    } else if progress < 0.94 {
        blend_configuration(lift_goal, place, (progress - 0.88) / 0.06)
    } else {
        place
    }
}

fn reference_gripper_width(definition: TaskDefinition, progress: f64) -> f64 {
    let closed = (2.0 * definition.grasp_half_width_m - 0.008)
        .clamp(MIN_GRIPPER_WIDTH_M, OPEN_GRIPPER_WIDTH_M);
    if progress < 0.34 {
        OPEN_GRIPPER_WIDTH_M
    } else if progress < 0.46 {
        lerp(
            OPEN_GRIPPER_WIDTH_M,
            closed,
            smoothstep((progress - 0.34) / 0.12),
        )
    } else if progress < 0.94 {
        closed
    } else if progress < 0.98 {
        lerp(
            closed,
            OPEN_GRIPPER_WIDTH_M,
            smoothstep((progress - 0.94) / 0.04),
        )
    } else {
        OPEN_GRIPPER_WIDTH_M
    }
}

const fn home_configuration(yaw: f64) -> [f64; ARM_JOINT_COUNT] {
    [yaw, -0.42, 0.0, 0.82, 0.0, -0.40, 0.0]
}

const fn pregrasp_configuration(yaw: f64) -> [f64; ARM_JOINT_COUNT] {
    [yaw, -0.64, 0.0, 1.28, 0.0, -0.64, 0.0]
}

const fn grasp_configuration(yaw: f64) -> [f64; ARM_JOINT_COUNT] {
    [yaw, -0.76, 0.0, 1.52, 0.0, -0.76, 0.0]
}

const fn lift_configuration(yaw: f64) -> [f64; ARM_JOINT_COUNT] {
    [yaw, -0.662, 0.0, 1.324, 0.0, -0.662, 0.0]
}

fn blend_configuration(
    start: [f64; ARM_JOINT_COUNT],
    end: [f64; ARM_JOINT_COUNT],
    amount: f64,
) -> [f64; ARM_JOINT_COUNT] {
    let amount = smoothstep(amount.clamp(0.0, 1.0));
    core::array::from_fn(|joint| lerp(start[joint], end[joint], amount))
}

fn end_effector_pose(
    catalog: &CatalogRobotModel,
    position: &[f64; ARM_JOINT_COUNT],
) -> Result<Se3, ManipulationError> {
    let kinematics = forward_kinematics(
        catalog.model(),
        BaseState::stationary(Se3::identity()),
        position,
        &[0.0; ARM_JOINT_COUNT],
    )?;
    Ok(kinematics.world_from_link[END_EFFECTOR_LINK])
}

fn pad_request(interface: InterfaceSystemRef, step_s: f64) -> NormalPatchRequest {
    NormalPatchRequest {
        identity: NormalPatchIdentity {
            model_id: MANIPULATION_MODEL_ID.to_owned(),
            source_id: "estimated-polyurethane-finger-pad-sphere".to_owned(),
            state_id: "iiwa-household-grasp-state".to_owned(),
        },
        interface,
        law: NormalPatchLaw::HuntCrossleySphere {
            effective_radius_m: PAD_EFFECTIVE_RADIUS_M,
            reduced_modulus_pa: PAD_REDUCED_MODULUS_PA,
            dissipation_s_per_m: 0.20,
        },
        geometry: NormalPatchGeometry::SpherePlane,
        indentation_m: 0.0,
        indentation_rate_m_per_s: 0.0,
        step_s,
        line_load_n_per_m: 0.0,
        applicability: ApplicabilityInput {
            half_space_depth_m: 0.05,
            layer_thickness_m: 0.025,
            yield_strength_pa: 18.0e6,
            characteristic_rate_m_per_s: 5.0,
            temperature_k: 293.15,
            adhesion_energy_j_per_m2: 0.0,
        },
        limits: ApplicabilityLimits {
            max_patch_to_radius: 1.1,
            max_strain: 1.1,
            max_patch_to_depth: 1.0,
            max_patch_to_layer: 1.0,
            max_pressure_to_yield: 1.0,
            max_rate_ratio: 1.0,
            min_temperature_k: 250.0,
            max_temperature_k: 330.0,
        },
        uncertainty: InputUncertainty {
            radius_relative: 0.25,
            modulus_relative: 0.50,
            load_relative: 0.0,
        },
    }
}

#[derive(Debug, Clone, Copy)]
struct CollisionEnvelope {
    shape: ConvexOrientedBox,
    center_world: Vec3,
    bounding_radius_m: f64,
}

#[derive(Debug, Clone, Copy)]
enum ContactTarget {
    Fixed,
    Link(usize),
    Object,
}

#[derive(Debug, Clone, Copy)]
struct LinkContact {
    link_a: usize,
    target: ContactTarget,
    contact_point_world: Vec3,
    normal_on_a_world: Vec3,
    penetration_m: f64,
}

#[derive(Debug, Clone)]
struct CollisionState {
    risk_m: f64,
    hard_penetration_m: f64,
    minimum_clearance_m: f64,
    possible_collision: bool,
    query_iterations: u32,
    contacts: Vec<LinkContact>,
}

impl CollisionState {
    const fn new() -> Self {
        Self {
            risk_m: 0.0,
            hard_penetration_m: 0.0,
            minimum_clearance_m: f64::INFINITY,
            possible_collision: false,
            query_iterations: 0,
            contacts: Vec::new(),
        }
    }
}

struct ObjectContact<'a> {
    pose: Se3,
    linear_world: &'a mut Vec3,
    angular_body: &'a mut Vec3,
    scene: &'a ManipulationScene,
    step_s: f64,
}

impl ObjectContact<'_> {
    // In the frame translating at the link's contact velocity the surface
    // is instantaneously fixed. Resolve the light object's response there,
    // then return the opposite impulse divided by the arm's step duration.
    fn reaction(
        &mut self,
        contact: &LinkContact,
        link_velocity_world: Vec3,
    ) -> Result<Vec3, ManipulationError> {
        let rot = self.pose.rotation();
        let local = rot.inverse();
        let mass = self.scene.object_mass_kg;
        let delta = ARM_CONTACT.free_body_velocity_change(
            contact.penetration_m,
            local.rotate(contact.normal_on_a_world.scale(-1.0))?,
            local.rotate(contact.contact_point_world - self.pose.translation())?,
            Twist::new(
                *self.angular_body,
                local.rotate(*self.linear_world - link_velocity_world)?,
            ),
            mass,
            box_inertia_diagonal(mass, self.scene.object_dimensions_m),
            self.step_s,
        )?;
        let dv = rot.rotate(delta.linear)?;
        *self.linear_world = *self.linear_world + dv;
        *self.angular_body = *self.angular_body + delta.angular;
        Ok(dv.scale(-mass / self.step_s))
    }
}

fn link_contact_wrenches(
    poses: &[Se3],
    body_twists: &[Twist],
    contacts: &[LinkContact],
    mut object: ObjectContact<'_>,
) -> Result<[Wrench; ARM_LINK_COUNT], ManipulationError> {
    let mut wrenches = [Wrench::default(); ARM_LINK_COUNT];
    for contact in contacts {
        if contact.link_a >= ARM_LINK_COUNT {
            continue;
        }
        let pose_a = poses[contact.link_a];
        let rot_a = pose_a.rotation();
        let twist_a = body_twists[contact.link_a];
        let r_a_world = contact.contact_point_world - pose_a.translation();
        let v_a_world =
            rot_a.rotate(twist_a.linear)? + rot_a.rotate(twist_a.angular)?.cross(r_a_world);

        let force = |relative| {
            ARM_CONTACT.force_on_a(contact.penetration_m, contact.normal_on_a_world, relative)
        };
        let load = match contact.target {
            ContactTarget::Fixed => force(v_a_world)?,
            ContactTarget::Link(lb) => {
                let pose_b = poses[lb];
                let rot_b = pose_b.rotation();
                let twist_b = body_twists[lb];
                let r_b_world = contact.contact_point_world - pose_b.translation();
                let v_b_world =
                    rot_b.rotate(twist_b.linear)? + rot_b.rotate(twist_b.angular)?.cross(r_b_world);
                force(v_a_world - v_b_world)?
            }
            ContactTarget::Object => Some(object.reaction(contact, v_a_world)?),
        };
        let Some(f_world) = load else { continue };

        let f_body_a = rot_a.inverse().rotate(f_world)?;
        let r_body_a = rot_a.inverse().rotate(r_a_world)?;
        let tau_body_a = r_body_a.cross(f_body_a);
        wrenches[contact.link_a] = Wrench::new(
            wrenches[contact.link_a].torque + tau_body_a,
            wrenches[contact.link_a].force + f_body_a,
        );

        if let ContactTarget::Link(lb) = contact.target {
            let pose_b = poses[lb];
            let rot_b = pose_b.rotation();
            let r_b_world = contact.contact_point_world - pose_b.translation();
            let f_body_b = rot_b.inverse().rotate(f_world.scale(-1.0))?;
            let r_body_b = rot_b.inverse().rotate(r_b_world)?;
            let tau_body_b = r_body_b.cross(f_body_b);
            wrenches[lb] = Wrench::new(
                wrenches[lb].torque + tau_body_b,
                wrenches[lb].force + f_body_b,
            );
        }
    }
    Ok(wrenches)
}

fn collision_state(
    poses: &[Se3],
    object_pose: Se3,
    scene: ManipulationScene,
    declared_obstacles: &[ObstacleBox],
    cx: &Cx<'_>,
) -> Result<CollisionState, ManipulationError> {
    if poses.len() != ARM_LINK_COUNT {
        return Err(ManipulationError::InvalidConfig {
            field: "articulated collision pose count",
        });
    }
    let links = [
        link_envelope(poses[0], poses[1], LINK_ENVELOPE_RADII_M[0])?,
        link_envelope(poses[1], poses[2], LINK_ENVELOPE_RADII_M[1])?,
        link_envelope(poses[2], poses[3], LINK_ENVELOPE_RADII_M[2])?,
        link_envelope(poses[3], poses[4], LINK_ENVELOPE_RADII_M[3])?,
        link_envelope(poses[4], poses[5], LINK_ENVELOPE_RADII_M[4])?,
        link_envelope(poses[5], poses[6], LINK_ENVELOPE_RADII_M[5])?,
        link_envelope(poses[6], poses[7], LINK_ENVELOPE_RADII_M[6])?,
    ];
    let obstacle_min = scene.obstacle_center_m - scene.obstacle_half_extents_m;
    let obstacle_max = scene.obstacle_center_m + scene.obstacle_half_extents_m;
    let obstacle = ConvexBox::new(Aabb::new(point3(obstacle_min), point3(obstacle_max)))?;
    let obstacle_radius_m = vec_norm(scene.obstacle_half_extents_m);
    let object = pose_envelope(object_pose, scene.object_dimensions_m.scale(0.5))?;
    let mut state = CollisionState::new();

    let mut check_box = |shape: &dyn ConvexSupportMap, center, radius, role| {
        for (index, link) in links.iter().enumerate() {
            if role == BodyRole::Support && SURFACE_CONTACT_ENVELOPES.contains(&index) {
                continue;
            }
            consider_collision_pair(
                &link.shape,
                link.center_world,
                link.bounding_radius_m,
                shape,
                center,
                radius,
                Some((index + 1, ContactTarget::Fixed)),
                &mut state,
                cx,
            )?;
        }
        // The object can rest on a support. A keep-out, however, must
        // clear the whole carried envelope even when the wrist is clear.
        if role == BodyRole::KeepOut {
            consider_collision_pair(
                &object.shape,
                object.center_world,
                object.bounding_radius_m,
                shape,
                center,
                radius,
                None,
                &mut state,
                cx,
            )?;
        }
        Ok::<_, ManipulationError>(())
    };
    check_box(
        &obstacle,
        scene.obstacle_center_m,
        obstacle_radius_m,
        BodyRole::KeepOut,
    )?;
    for declared in declared_obstacles {
        let envelope = yawed_box_envelope(match declared.role {
            BodyRole::KeepOut => *declared,
            BodyRole::Support => support_sink_limit_body(*declared),
        })?;
        check_box(
            &envelope.shape,
            envelope.center_world,
            envelope.bounding_radius_m,
            declared.role,
        )?;
    }

    // The last two link envelopes intentionally meet the object at the
    // gripper, where pad forces already account for the reaction.
    for (index, link) in links.iter().take(ARM_JOINT_COUNT - 2).enumerate() {
        consider_collision_pair(
            &link.shape,
            link.center_world,
            link.bounding_radius_m,
            &object.shape,
            object.center_world,
            object.bounding_radius_m,
            Some((index + 1, ContactTarget::Object)),
            &mut state,
            cx,
        )?;
    }

    // Parent/child and next-nearest envelopes deliberately overlap around
    // source joints; only topologically separated pairs are self-collision
    // candidates.
    for first in 0..ARM_JOINT_COUNT {
        for second in (first + 3)..ARM_JOINT_COUNT {
            consider_collision_pair(
                &links[first].shape,
                links[first].center_world,
                links[first].bounding_radius_m,
                &links[second].shape,
                links[second].center_world,
                links[second].bounding_radius_m,
                Some((first + 1, ContactTarget::Link(second + 1))),
                &mut state,
                cx,
            )?;
        }
    }
    Ok(state)
}

#[allow(clippy::too_many_arguments)]
fn consider_collision_pair(
    first: &dyn ConvexSupportMap,
    first_center: Vec3,
    first_radius_m: f64,
    second: &dyn ConvexSupportMap,
    second_center: Vec3,
    second_radius_m: f64,
    hard_contact_links: Option<(usize, ContactTarget)>,
    state: &mut CollisionState,
    cx: &Cx<'_>,
) -> Result<(), ManipulationError> {
    // Bounding spheres contain both convex envelopes, so a positive sphere
    // gap is itself a certified lower separation bound and a cheap broad reject.
    let broad_clearance_m =
        (vec_norm(first_center - second_center) - first_radius_m - second_radius_m).max(0.0);
    if broad_clearance_m >= PLACEMENT_CLEARANCE_M {
        state.minimum_clearance_m = state.minimum_clearance_m.min(broad_clearance_m);
        return Ok(());
    }
    let separation = convex_separation(first, second, COLLISION_QUERY_ITERATIONS, cx)?;
    state.minimum_clearance_m = state.minimum_clearance_m.min(separation.lo);
    let risk_m = (PLACEMENT_CLEARANCE_M - separation.lo).max(0.0);
    state.risk_m += risk_m;
    if let Some((link_a, target)) = hard_contact_links
        && !separation.separation_proven
    {
        let midpoint = Vec3::new(
            0.5 * (separation.witness_a[0] + separation.witness_b[0]),
            0.5 * (separation.witness_a[1] + separation.witness_b[1]),
            0.5 * (separation.witness_a[2] + separation.witness_b[2]),
        );
        // Try Frank-Wolfe witness midpoint first; if it sits right on a boundary
        // face (contained_ball_radius == 0), probe deterministic interior points.
        // Every candidate is strictly certified by `convex_overlap_witness`.
        let candidates = [
            midpoint,
            midpoint + (first_center - midpoint).scale(1.0e-4),
            midpoint + (second_center - midpoint).scale(1.0e-4),
            midpoint + (first_center - midpoint).scale(1.0e-3),
            midpoint + (second_center - midpoint).scale(1.0e-3),
            midpoint + (first_center - midpoint).scale(1.0e-2),
            midpoint + (second_center - midpoint).scale(1.0e-2),
            midpoint + (first_center - midpoint).scale(0.05),
            midpoint + (second_center - midpoint).scale(0.05),
            (first_center + second_center).scale(0.5),
            first_center,
            second_center,
        ];
        let found = candidates.into_iter().find_map(|pt| {
            let p = Point3::new(pt.x, pt.y, pt.z);
            convex_overlap_witness(first, second, p)
                .ok()
                .map(|w| (pt, w))
        });
        if let Some((contact_pt, witness)) = found {
            state.hard_penetration_m += witness.inradius_lower();
            let (penetration_m, raw_normal) = match convex_penetration_depth(
                first,
                second,
                &witness,
                COLLISION_PENETRATION_ITERATIONS,
                cx,
            ) {
                Ok(pen) => (
                    pen.lo.max(witness.inradius_lower()),
                    // EPA operates on Minkowski difference A - B: outward face normal
                    // points from A toward B, so -normal pushes link A away from B.
                    Vec3::new(-pen.normal[0], -pen.normal[1], -pen.normal[2]),
                ),
                Err(_) => {
                    let dw = Vec3::new(
                        separation.witness_a[0] - separation.witness_b[0],
                        separation.witness_a[1] - separation.witness_b[1],
                        separation.witness_a[2] - separation.witness_b[2],
                    );
                    let dir = if vec_norm(dw) > 1.0e-12 {
                        dw
                    } else {
                        first_center - second_center
                    };
                    (witness.inradius_lower(), dir)
                }
            };
            let n_norm = vec_norm(raw_normal);
            if n_norm > 1.0e-12 {
                state.contacts.push(LinkContact {
                    link_a,
                    target,
                    contact_point_world: contact_pt,
                    normal_on_a_world: raw_normal.scale(1.0 / n_norm),
                    penetration_m,
                });
            }
        }
    }
    state.possible_collision |= !separation.separation_proven;
    state.query_iterations = state.query_iterations.saturating_add(separation.iterations);
    Ok(())
}

fn link_envelope(
    parent_pose: Se3,
    child_pose: Se3,
    radius_m: f64,
) -> Result<CollisionEnvelope, ManipulationError> {
    let parent = parent_pose.translation();
    let child = child_pose.translation();
    let segment = child - parent;
    let length_m = vec_norm(segment);
    if !length_m.is_finite() || length_m <= 1.0e-9 {
        return Err(ManipulationError::InvalidConfig {
            field: "degenerate articulated collision segment",
        });
    }
    let axis_z = segment.scale(1.0 / length_m);
    let reference = if axis_z.z.abs() < 0.8 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let raw_axis_x = reference.cross(axis_z);
    let axis_x = raw_axis_x.scale(1.0 / vec_norm(raw_axis_x));
    let axis_y = axis_z.cross(axis_x);
    let half_length_m = 0.5 * length_m + radius_m;
    let center_world = (parent + child).scale(0.5);
    let half_extents = Vec3::new(radius_m, radius_m, half_length_m);
    let shape = ConvexOrientedBox::new(
        point3(center_world),
        [geom_vec(axis_x), geom_vec(axis_y), geom_vec(axis_z)],
        geom_vec(half_extents),
    )?;
    Ok(CollisionEnvelope {
        shape,
        center_world,
        bounding_radius_m: vec_norm(half_extents),
    })
}

/// The volume a declared support surface actually forbids.
///
/// The solid part of a work surface is the slab itself, so the guarded body is
/// that slab with only its TOP face lowered by `ARM_SUPPORT_SURFACE_SKIN_M`.
/// Its footprint, yaw and underside are untouched.
///
/// Guarding the whole column beneath the surface instead is tempting and
/// wrong: the air under a counter is exactly the space an arm's own links
/// sweep through to reach across it, so a column refuses every task that
/// works on the surface it is meant to model. What is solid is the slab.
fn support_sink_limit_body(surface: ObstacleBox) -> ObstacleBox {
    let top_m = surface.center_m.z + surface.half_extents_m.z;
    let bottom_m = surface.center_m.z - surface.half_extents_m.z;
    // validate_config refuses a support surface thinner than the skin, so the
    // lowered top face always stays above the underside.
    let limit_top_m = (top_m - ARM_SUPPORT_SURFACE_SKIN_M).max(bottom_m);
    ObstacleBox {
        center_m: Vec3::new(
            surface.center_m.x,
            surface.center_m.y,
            0.5 * (limit_top_m + bottom_m),
        ),
        half_extents_m: Vec3::new(
            surface.half_extents_m.x,
            surface.half_extents_m.y,
            0.5 * (limit_top_m - bottom_m),
        ),
        yaw_rad: surface.yaw_rad,
        role: BodyRole::KeepOut,
    }
}

fn yawed_box_envelope(obstacle: ObstacleBox) -> Result<CollisionEnvelope, ManipulationError> {
    let body = obstacle.body();
    let shape = body
        .convex_support_map()
        .ok_or(ManipulationError::InvalidConfig {
            field: "declared obstacle geometry",
        })?;
    Ok(CollisionEnvelope {
        shape,
        center_world: obstacle.center_m,
        bounding_radius_m: body.bounding_radius_m().unwrap_or(0.0),
    })
}

fn pose_envelope(pose: Se3, half_extents: Vec3) -> Result<CollisionEnvelope, ManipulationError> {
    let rotation = pose.rotation();
    let axes = [
        rotation.rotate(Vec3::new(1.0, 0.0, 0.0))?,
        rotation.rotate(Vec3::new(0.0, 1.0, 0.0))?,
        rotation.rotate(Vec3::new(0.0, 0.0, 1.0))?,
    ];
    let center_world = pose.translation();
    let shape = ConvexOrientedBox::new(
        point3(center_world),
        [geom_vec(axes[0]), geom_vec(axes[1]), geom_vec(axes[2])],
        geom_vec(half_extents),
    )?;
    Ok(CollisionEnvelope {
        shape,
        center_world,
        bounding_radius_m: vec_norm(half_extents),
    })
}

const fn point3(value: Vec3) -> Point3 {
    Point3::new(value.x, value.y, value.z)
}

const fn geom_vec(value: Vec3) -> GeomVec3 {
    GeomVec3::new(value.x, value.y, value.z)
}

fn trace_sample(
    time_s: f64,
    poses: &[Se3],
    object_pose: Se3,
    gripper_width_m: f64,
    grip_normal_force_n: f64,
    grasped: bool,
) -> ManipulationTraceSample {
    let mut link_pose = [[0.0; ARM_LINK_POSE_WORDS]; ARM_LINK_COUNT];
    for (output, pose) in link_pose.iter_mut().zip(poses) {
        *output = pose_words(*pose);
    }
    ManipulationTraceSample {
        time_s,
        gripper_width_m,
        grip_normal_force_n,
        grasped,
        object_pose: pose_words(object_pose),
        link_pose,
    }
}

fn pose_words(pose: Se3) -> [f64; ARM_LINK_POSE_WORDS] {
    let translation = pose.translation();
    let rotation = pose.rotation();
    let quaternion = rotation.as_quat();
    [
        translation.x,
        translation.y,
        translation.z,
        quaternion.w,
        quaternion.x,
        quaternion.y,
        quaternion.z,
    ]
}

fn validate_receipt(receipt: &ManipulationReceipt) -> Result<(), ManipulationError> {
    let scalars = [
        receipt.objective,
        receipt.final_object_error_m,
        receipt.minimum_reach_error_m,
        receipt.maximum_lift_m,
        receipt.actuator_work_j,
        receipt.collision_risk_integral,
        receipt.minimum_certified_clearance_m,
        receipt.possible_collision_time_s,
        receipt.collision_query_iterations as f64,
        receipt.control_limit_integral,
        receipt.joint_stop_dissipation_j,
        receipt.peak_joint_stop_impulse_n_m_s,
        receipt.first_grasp_time_s,
        receipt.grasp_duration_s,
        receipt.peak_grip_force_n,
    ];
    if scalars.iter().any(|value| !value.is_finite())
        || receipt.final_object_error_m < 0.0
        || receipt.minimum_reach_error_m < 0.0
        || receipt.maximum_lift_m < 0.0
        || receipt.actuator_work_j < 0.0
        || receipt.collision_risk_integral < 0.0
        || receipt.minimum_certified_clearance_m < 0.0
        || receipt.possible_collision_time_s < 0.0
        || receipt.control_limit_integral < 0.0
        || receipt.joint_stop_dissipation_j < 0.0
        || receipt.peak_joint_stop_impulse_n_m_s < 0.0
        || receipt.first_grasp_time_s < 0.0
        || receipt.grasp_duration_s < 0.0
        || receipt.peak_grip_force_n < 0.0
    {
        return Err(ManipulationError::NonFiniteObjective);
    }
    Ok(())
}

fn vec_norm(vector: Vec3) -> f64 {
    vector.dot(vector).sqrt()
}

fn smoothstep(value: f64) -> f64 {
    let value = value.clamp(0.0, 1.0);
    value * value * (3.0 - 2.0 * value)
}

fn lerp(start: f64, end: f64, amount: f64) -> f64 {
    start + amount * (end - start)
}

/// Maximum population accepted by the packed batch boundary.
pub const fn manipulation_max_population() -> usize {
    MAX_POLICY_POPULATION
}

#[cfg(test)]
mod tests {
    use super::*;

    /// G0/G3. Only joint one touches the stop. Free coordinates must conserve
    /// generalized momentum even though the links' velocities change.
    #[test]
    fn joint_stop_transmits_impulse_and_releases_on_reversal() -> Result<(), ManipulationError> {
        let catalog = kuka_lbr_iiwa7_r800()?;
        let model = catalog.model();
        let mut workspace = ArticulatedWorkspace::new(model);
        let mut stops = JointStops::new(&catalog, TreeBoundary::Prescribed)?;
        let gate = CancelGate::new_clock_free();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 0,
                    kernel_id: 0x4152,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let dt = 0.01;
            let upper = catalog.joints()[0].upper_position_rad;
            let mut q = [0.0; ARM_JOINT_COUNT];
            q[0] = upper - 0.001;
            let mut free = [0.0; ARM_JOINT_COUNT];
            free[0] = 0.2;
            let mut v = free;
            let excess = stops
                .resolve(&q, &mut v, Some(dt), &mut workspace, &cx)
                .map_err(controller_refusal)?;
            assert!((excess - 0.001).abs() < 1e-14);
            assert_eq!(q[0] + dt * v[0], upper);
            assert!(v[1..].iter().any(|x| x.abs() > 1e-6));
            // Independent impulse from recursive inverse dynamics at rest.
            let delta: [f64; ARM_JOINT_COUNT] = core::array::from_fn(|i| v[i] - free[i]);
            let p = inverse_dynamics_into(
                model,
                BaseState::stationary(Se3::identity()),
                &q,
                &[0.0; ARM_JOINT_COUNT],
                &delta,
                Vec3::new(0.0, 0.0, 0.0),
                &[Wrench::default(); ARM_LINK_COUNT],
                &mut workspace,
            )?
            .generalized_force;
            assert!(p[0] < 0.0 && p[1..].iter().all(|x| x.abs() < 1e-10));
            assert!((stops.peak_impulse_n_m_s + p[0]).abs() < 1e-10);
            let lost = -0.5 * p[0] * (v[0] + free[0]);
            assert!(lost > 0.0 && (stops.dissipated_j - lost).abs() < 1e-10);

            q[0] = upper;
            let mut reverse = free.map(|x| -x);
            let before = stops.dissipated_j;
            assert_eq!(
                stops
                    .resolve(&q, &mut reverse, Some(dt), &mut workspace, &cx)
                    .map_err(controller_refusal)?,
                0.0
            );
            assert_eq!(reverse, free.map(|x| -x));
            assert_eq!(stops.dissipated_j, before);

            q[0] = 0.0;
            let speed = catalog.joints()[0].velocity_rad_per_second;
            reverse[0] = -2.0 * upper / dt;
            let excess = stops
                .resolve(&q, &mut reverse, Some(dt), &mut workspace, &cx)
                .map_err(controller_refusal)?;
            assert_eq!(excess, 0.0, "the rate cap alone prevents travel excess");
            assert_eq!(reverse[0], -speed);
            assert!(stops.dissipated_j > before);
            Ok(())
        })
    }

    /// G0/G4. Distinct channels catch swapped joints and stale boundary samples.
    #[test]
    fn arm_drive_tracks_then_limits_each_command() -> Result<(), ManipulationError> {
        let catalog = kuka_lbr_iiwa7_r800()?;
        let mut drive = ArmDrive::new(&catalog, 0.01)?;
        let gate = CancelGate::new_clock_free();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 0,
                    kernel_id: 0,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let q = [0.125, 0.0, 0.125, 0.5, -0.5, 0.0, -0.25];
            let v = [0.0, -1.0, 0.5, 0.0, 0.0, 0.25, 0.25];
            for sign in [1.0, -1.0] {
                let (accel, travel) =
                    drive.track(q.map(|x| sign * x), v.map(|x| sign * x), sign * 0.01, &cx)?;
                let expected = [9.0, -17.0, 17.5, 24.0, -24.0, 4.25, -13.75];
                assert_eq!(accel, expected.map(|x| sign * x));
                assert_eq!(travel, sign * MAX_GRIPPER_SPEED_M_PER_S * 0.01);
                let torque = drive.motor_torque(&[sign * 1e4; ARM_JOINT_COUNT], &cx)?;
                for (actual, joint) in torque.iter().zip(catalog.joints()) {
                    assert_eq!(*actual, sign * joint.effort_newton_metres);
                }
            }
            assert!(matches!(
                drive.motor_torque(&[f64::NAN; ARM_JOINT_COUNT], &cx),
                Err(ManipulationError::Controller(_))
            ));
            gate.request();
            assert!(matches!(
                drive.track(q, v, 0.0, &cx),
                Err(ManipulationError::Controller(_))
            ));
            Ok(())
        })
    }

    /// G0. The two links see opposite loads at the same point, including
    /// the moment of the normal force and the work of sliding friction.
    #[test]
    fn arm_link_contact_transmits_the_full_load() -> Result<(), ManipulationError> {
        let poses = [Se3::identity(); ARM_LINK_COUNT];
        let mut twists = [Twist::zero(); ARM_LINK_COUNT];
        twists[1].linear = Vec3::new(-6.0, 0.02, 0.0);
        let contact = LinkContact {
            link_a: 1,
            target: ContactTarget::Link(3),
            contact_point_world: Vec3::new(0.0, 0.05, 0.0),
            normal_on_a_world: Vec3::new(1.0, 0.0, 0.0),
            penetration_m: 0.02,
        };
        let evaluator = ManipulationEvaluator::new(ManipulationConfig::default())?;
        let loads = link_contact_wrenches(
            &poses,
            &twists,
            &[contact],
            ObjectContact {
                pose: Se3::identity(),
                linear_world: &mut Vec3::default(),
                angular_body: &mut Vec3::default(),
                scene: &evaluator.scene,
                step_s: evaluator.config.step_s,
            },
        )?;
        let a = loads[1];
        let b = loads[3];
        // k * 0.02 + c * 6 = 506 N. Slip at v_reg gives half the Coulomb limit.
        assert_eq!(a.force.x, 506.0);
        assert!((a.force.y + 0.35 * 506.0 / 2.0).abs() < 1e-12);
        assert!((a.torque.z + 0.05 * 506.0).abs() < 1e-12);
        assert_eq!(a.force + b.force, Vec3::default());
        assert_eq!(a.torque + b.torque, Vec3::default());
        Ok(())
    }

    #[test]
    fn g0_proximal_strike_balances_object_and_link_impulses() -> Result<(), ManipulationError> {
        let evaluator = ManipulationEvaluator::new(ManipulationConfig::default())?;
        let scene = evaluator.scene;
        let dt = evaluator.config.step_s;
        let mut poses = [Se3::identity(); ARM_LINK_COUNT];
        for (i, pose) in poses.iter_mut().enumerate() {
            *pose = Se3::from_parts(pose.rotation(), Vec3::new(0.0, 0.0, 0.3 * i as f64))?;
        }
        // Offset, rotated mug intersects only the first vertical segment.
        let rot = evaluator.initial_object_pose.rotation();
        let pose = Se3::from_parts(rot, Vec3::new(0.104, 0.04, 0.15))?;
        let gate = CancelGate::new_clock_free();
        let state = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let key = StreamKey {
                seed: 0,
                kernel_id: 0,
                tile: 0,
                iteration: 0,
            };
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            collision_state(&poses, pose, scene, &[], &cx)
        })?;
        assert_eq!(state.contacts.len(), 1);
        let hit = state.contacts[0];
        assert!(matches!(hit.target, ContactTarget::Object));
        assert_eq!(hit.link_a, 1);
        let mut twists = [Twist::zero(); ARM_LINK_COUNT];
        let mut v = Vec3::default();
        let mut omega = Vec3::default();
        for speed in [-4.0, 1.0] {
            twists[1].linear = Vec3::new(speed, 0.25, 0.0);
            let loads = link_contact_wrenches(
                &poses,
                &twists,
                &state.contacts,
                ObjectContact {
                    pose,
                    linear_world: &mut v,
                    angular_body: &mut omega,
                    scene: &scene,
                    step_s: dt,
                },
            )?;
            let link = loads[1];
            if speed < 0.0 {
                assert_eq!(v, Vec3::default());
                assert_eq!(omega, Vec3::default());
                assert_eq!(link.force, Vec3::default());
                continue;
            }
            assert!(v.x > 0.0 && omega.norm() > 0.0);
            let mass = scene.object_mass_kg;
            let p = v.scale(mass);
            assert!((p + link.force.scale(dt)).norm() < 1e-12);
            let i = box_inertia_diagonal(mass, scene.object_dimensions_m);
            let spin = rot.rotate(Vec3::new(i.x * omega.x, i.y * omega.y, i.z * omega.z))?;
            let orbital = (pose.translation() - poses[1].translation()).cross(p);
            assert!((spin + orbital + link.torque.scale(dt)).norm() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn source_feasible_waypoints_define_level_pick_and_place_stations()
    -> Result<(), ManipulationError> {
        for task in [
            ManipulationTask::KitchenMug,
            ManipulationTask::LivingRoomRemote,
            ManipulationTask::BackyardTrowel,
        ] {
            let evaluator = ManipulationEvaluator::new(ManipulationConfig {
                task,
                ..ManipulationConfig::default()
            })?;
            assert_eq!(evaluator.catalog.model().dof_count(), ARM_JOINT_COUNT);
            assert_eq!(evaluator.catalog.model().link_count(), ARM_LINK_COUNT);
            let half = evaluator.scene.object_dimensions_m.scale(0.5);
            for x in [-half.x, half.x] {
                for y in [-half.y, half.y] {
                    let bottom = evaluator
                        .initial_object_pose
                        .transform_point(Vec3::new(x, y, half.z))?;
                    assert!((bottom.z - evaluator.scene.support_height_m).abs() < 1.0e-12);
                }
            }
            assert!(
                (evaluator.scene.initial_object_position_m.z
                    - evaluator.scene.goal_object_position_m.z)
                    .abs()
                    < 1.0e-10
            );
            let definition = TaskDefinition::for_task(task);
            let lifted = end_effector_pose(
                &evaluator.catalog,
                &lift_configuration(definition.initial_yaw),
            )?
            .translation();
            assert!(
                lifted.z - evaluator.scene.initial_object_position_m.z > LIFT_TARGET_M,
                "task={task:?}, initial={:?}, lifted={lifted:?}",
                evaluator.scene.initial_object_position_m
            );
        }
        Ok(())
    }

    #[test]
    fn raised_shelf_carries_the_object_without_duplicating_the_table()
    -> Result<(), ManipulationError> {
        let scene = ManipulationEvaluator::new(ManipulationConfig::default())?.scene();
        let response = |rise, offset| -> Result<Twist, ManipulationError> {
            let top = scene.support_height_m + rise;
            let arm = ManipulationEvaluator::new(ManipulationConfig {
                obstacles: vec![ObstacleBox {
                    center_m: Vec3::new(-1.0 + offset, 0.0, top - 0.05),
                    half_extents_m: Vec3::new(0.15, 0.15, 0.05),
                    yaw_rad: 0.4,
                    role: BodyRole::Support,
                }],
                ..ManipulationConfig::default()
            })?;
            let z = top + 0.5 * scene.object_dimensions_m.z - 0.001;
            let mut v = Twist::zero();
            arm.apply_object_contacts(
                Se3::from_parts(fs_ga::So3::identity(), Vec3::new(-1.0, 0.0, z))?,
                &mut v.linear,
                &mut v.angular,
                box_inertia_diagonal(scene.object_mass_kg, scene.object_dimensions_m),
                arm.config.step_s / OBJECT_CONTACT_SUBSTEPS as f64,
            )?;
            Ok(v)
        };
        assert!(response(0.03, 0.0)?.linear.z > 0.0);
        assert_eq!(response(0.03, 0.5)?, Twist::zero());
        assert_eq!(response(0.0, 0.0)?, Twist::zero());
        Ok(())
    }

    #[test]
    fn closing_jaws_exert_no_force_beyond_either_pad() -> Result<(), ManipulationError> {
        let arm = ManipulationEvaluator::new(ManipulationConfig::default())?;
        let tool = arm.initial_object_pose;
        let width = 0.086;
        for side in [-1.0, 1.0] {
            let x = side * (0.5 * width + arm.scene.grasp_half_width_m + 0.001);
            let centre = tool.transform_point(Vec3::new(x, 0.0, 0.0))?;
            let grip = arm.pad_contact_state(
                tool,
                Twist::zero(),
                Se3::from_parts(tool.rotation(), centre)?,
                Vec3::default(),
                Vec3::default(),
                width,
                -MAX_GRIPPER_SPEED_M_PER_S,
                arm.config.step_s / OBJECT_CONTACT_SUBSTEPS as f64,
            )?;
            assert_eq!(grip.normal_force_n, 0.0);
            assert_eq!(grip.wrench_on_tool_body, Wrench::default());
            assert!(!grip.can_support);
        }
        Ok(())
    }

    #[test]
    fn tilted_pad_contact_balances_both_wrenches() -> Result<(), ManipulationError> {
        let arm = ManipulationEvaluator::new(ManipulationConfig::default())?;
        let tool = arm.initial_object_pose;
        let tilt = Vec3::new(0.0, 0.08, 0.1);
        let relative = Se3::from_parts(
            fs_ga::So3::identity().body_plus(So3Tangent::new(tilt))?,
            Vec3::new(0.001, 0.002, -0.003),
        )?;
        let object = tool.compose(relative)?;
        // The object and both fingers rotate as one about the tool origin.
        let spin = Vec3::new(0.0, 0.0, 8.0);
        let grip = arm.pad_contact_state(
            tool,
            Twist::new(spin, Vec3::default()),
            object,
            tool.rotation().rotate(spin.cross(relative.translation()))?,
            relative.rotation().inverse().rotate(spin)?,
            0.086,
            0.0,
            arm.config.step_s / OBJECT_CONTACT_SUBSTEPS as f64,
        )?;
        assert!(grip.can_support && grip.normal_force_n > 0.0);
        let restoring = tool
            .rotation()
            .rotate(tilt.scale(-PAD_ROTATIONAL_STIFFNESS_NM_PER_RAD))?;
        assert!((grip.torque_on_object_world - restoring).norm() < 1.0e-11);
        let reaction = grip.wrench_on_tool_body;
        let force = grip.force_on_object_world;
        let moment =
            grip.torque_on_object_world + (object.translation() - tool.translation()).cross(force);
        assert!((force + tool.rotation().rotate(reaction.force)?).norm() < 1.0e-11);
        assert!((moment + tool.rotation().rotate(reaction.torque)?).norm() < 1.0e-11);
        Ok(())
    }

    #[test]
    fn table_reacts_to_tilt_and_releases_in_free_flight() -> Result<(), ManipulationError> {
        let arm = ManipulationEvaluator::new(ManipulationConfig::default())?;
        let scene = arm.scene();
        let h = arm.config.step_s / OBJECT_CONTACT_SUBSTEPS as f64;
        let mut table = TableSupport::new(&scene, h);
        let gate = CancelGate::new_clock_free();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 0,
                    kernel_id: 0x4152,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let mut trial = |angle, clearance, spin| -> Result<Twist, ManipulationError> {
                let rot = Se3::identity()
                    .rotation()
                    .body_plus(So3Tangent::new(Vec3::new(angle, 0.0, 0.0)))?;
                let z = scene.support_height_m + 0.5 * scene.object_dimensions_m.z + clearance;
                let mut pose = Se3::from_parts(rot, Vec3::new(-1.0, 0.0, z))?;
                let mut v = Twist::new(Vec3::new(spin, 0.0, 0.0), Vec3::new(0.1, 0.0, 0.0));
                arm.integrate_object_state(
                    &mut pose,
                    &mut v.linear,
                    &mut v.angular,
                    &PadContactState::default(),
                    &mut table,
                    &cx,
                )?;
                Ok(v)
            };
            // The centre clears the level support, but one edge crosses the table.
            let left = trial(0.08, 0.002, 0.0)?;
            let right = trial(-0.08, 0.002, 0.0)?;
            assert!(left.angular.x < 0.0 && left.linear.z > 0.0);
            assert!((left.angular.x + right.angular.x).abs() < 1.0e-12);
            assert!((left.linear.z - right.linear.z).abs() < 1.0e-12);
            let airborne = trial(0.08, 0.02, 1.0)?;
            assert_eq!(airborne.angular, Vec3::new(1.0, 0.0, 0.0));
            assert_eq!(
                airborne.linear,
                Vec3::new(0.1, 0.0, h * GRAVITY_WORLD_M_PER_S2.z)
            );
            Ok(())
        })
    }

    #[test]
    fn table_sliding_work_equals_release_energy() -> Result<(), ManipulationError> {
        let gate = CancelGate::new_clock_free();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 0,
                    kernel_id: 0x4152,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            for (step_s, mu) in [(1.0 / 45.0, 0.32), (1.0 / 240.0, DEFAULT_KINETIC_MU)] {
                let arm = ManipulationEvaluator::new(ManipulationConfig {
                    step_s,
                    kinetic_mu: Some(mu),
                    ..ManipulationConfig::default()
                })?;
                let scene = arm.scene();
                let mut table = TableSupport::new(&scene, step_s / OBJECT_CONTACT_SUBSTEPS as f64);
                let g = -GRAVITY_WORLD_M_PER_S2.z;
                // Press one jaw against the level mug at static compression,
                // first below breakaway and then hard enough to start sliding.
                let z = scene.support_height_m + 0.5 * scene.object_dimensions_m.z - g / 80_000.0;
                let start = Vec3::new(-1.0, 0.0, z);
                let yaw = -4.0_f64.atan2(3.0);
                let rot =
                    fs_ga::So3::identity().body_plus(So3Tangent::new(Vec3::new(0.0, 0.0, yaw)))?;
                let mut press = |offset| -> Result<_, ManipulationError> {
                    let mut pose = Se3::from_parts(rot, start)?;
                    let mut v = Vec3::default();
                    let mut omega = Vec3::default();
                    let tool =
                        Se3::from_parts(rot, pose.transform_point(Vec3::new(offset, 0.0, 0.0))?)?;
                    let push = arm.pad_contact_state(
                        tool,
                        Twist::zero(),
                        pose,
                        v,
                        omega,
                        0.096,
                        0.0,
                        table.step_s,
                    )?;
                    assert!(push.normal_force_n > 0.0 && !push.can_support);
                    arm.integrate_object_state(
                        &mut pose, &mut v, &mut omega, &push, &mut table, &cx,
                    )?;
                    Ok((pose, v, omega))
                };
                let (stuck, held, _) = press(0.0021)?;
                assert_eq!((held.x, held.y), (0.0, 0.0));
                let drift = stuck.translation() - start;
                assert!(drift.x.hypot(drift.y) < 8.0 * f64::EPSILON);
                let (mut pose, mut v, mut omega) = press(0.005)?;
                assert!(v.x > 0.0 && v.y < 0.0);
                let release = pose.translation();
                let energy = 0.5 * scene.object_mass_kg * v.dot(v);
                for _ in 0..200 {
                    arm.integrate_object_state(
                        &mut pose,
                        &mut v,
                        &mut omega,
                        &PadContactState::default(),
                        &mut table,
                        &cx,
                    )?;
                }
                let d = pose.translation() - release;
                let work = mu * scene.object_mass_kg * g * d.x.hypot(d.y);
                assert!(v.norm() < 1.0e-11 && omega.norm() < 1.0e-11);
                assert!(d.z.abs() < 1.0e-12 && (4.0 * d.x + 3.0 * d.y).abs() < 1.0e-12);
                assert!(
                    (work - energy).abs() < 1.0e-11,
                    "mu={mu}, {work} != {energy}"
                );
            }
            Ok(())
        })
    }

    #[test]
    fn g3_mirrored_wall_contacts_reverse_the_object_moment() -> Result<(), ManipulationError> {
        let strike = |y| -> Result<Twist, ManipulationError> {
            let evaluator = ManipulationEvaluator::new(ManipulationConfig {
                object_mass_kg: Some(0.02),
                obstacles: vec![ObstacleBox {
                    center_m: Vec3::new(0.072, y, 0.0),
                    half_extents_m: Vec3::new(0.03, 0.01, 0.10),
                    yaw_rad: 0.0,
                    role: BodyRole::KeepOut,
                }],
                ..ManipulationConfig::default()
            })?;
            let mut v = Twist::zero();
            let scene = evaluator.scene();
            evaluator.apply_object_contacts(
                Se3::identity(),
                &mut v.linear,
                &mut v.angular,
                box_inertia_diagonal(scene.object_mass_kg, scene.object_dimensions_m),
                1.0 / 180.0,
            )?;
            Ok(v)
        };
        let centre = strike(0.0)?;
        assert!(centre.linear.x < 0.0);
        assert!(centre.angular.norm() < 1.0e-12);
        let left = strike(0.03)?;
        let right = strike(-0.03)?;
        assert!(left.linear.x < 0.0 && left.angular.z > 0.0);
        assert!((left.linear.x - right.linear.x).abs() < 1.0e-12);
        assert!((left.angular.z + right.angular.z).abs() < 1.0e-12);
        assert_eq!(strike(0.2)?, Twist::zero());
        Ok(())
    }

    /// G3. Decimation must preserve the last loaded sample, including its force.
    #[test]
    fn arm_grasp_at_horizon_is_independent_of_trace_stride() -> Result<(), ManipulationError> {
        let task = ManipulationTask::KitchenMug;
        let mut policy = manipulation_curriculum_mean(task);
        // Hold the grasp waypoint through the horizon instead of releasing.
        for row in policy.chunks_exact_mut(ARM_POLICY_KNOTS) {
            let hold = row[7];
            row[8..].fill(hold);
        }
        let run = |trace_stride| {
            ManipulationEvaluator::new(ManipulationConfig {
                task,
                trace_stride,
                ..ManipulationConfig::default()
            })?
            .trace(&policy)
        };
        let dense = run(1)?;
        let sparse = run(3)?;
        let last = dense.trace.last().unwrap();
        assert!(last.grasped && last.grip_normal_force_n > 0.0);
        assert_eq!(sparse.trace.last().unwrap(), last);
        assert_eq!(sparse.objective, dense.objective);
        Ok(())
    }

    #[test]
    fn g3_object_recoils_from_a_yawed_keep_out_before_the_arm_reaches_it()
    -> Result<(), ManipulationError> {
        let config = ManipulationConfig {
            task: ManipulationTask::LivingRoomRemote,
            ..ManipulationConfig::default()
        };
        let evaluator = ManipulationEvaluator::new(config.clone())?;
        let scene = evaluator.scene();
        let outward = evaluator
            .initial_object_pose
            .rotation()
            .rotate(Vec3::new(0.0, 1.0, 0.0))?;
        let obstacle = ObstacleBox {
            // Four millimetres of overlap at the far end, before grasp.
            center_m: scene.initial_object_position_m
                + outward.scale(0.5 * scene.object_dimensions_m.y + 0.016),
            half_extents_m: Vec3::new(0.08, 0.02, 0.06),
            yaw_rad: TaskDefinition::for_task(config.task).initial_yaw,
            role: BodyRole::KeepOut,
        };
        let policy = manipulation_curriculum_mean(config.task);
        let free = evaluator.trace(&policy)?;
        let hit = ManipulationEvaluator::new(ManipulationConfig {
            obstacles: vec![obstacle],
            ..config
        })?
        .trace(&policy)?;
        let a = &free.trace[0];
        let b = &hit.trace[0];
        assert_eq!(a.link_pose, b.link_pose);
        assert_eq!(b.grip_normal_force_n, 0.0);
        let delta = Vec3::new(
            b.object_pose[0] - a.object_pose[0],
            b.object_pose[1] - a.object_pose[1],
            b.object_pose[2] - a.object_pose[2],
        );
        assert!(delta.dot(outward) < 0.0, "object displacement {delta:?}");
        assert_eq!(hit.minimum_certified_clearance_m, 0.0);
        assert!(!hit.placed);
        Ok(())
    }

    #[test]
    fn g3_object_clearance_distinguishes_keep_out_from_support() -> Result<(), ManipulationError> {
        let config = ManipulationConfig {
            task: ManipulationTask::LivingRoomRemote,
            ..ManipulationConfig::default()
        };
        let policy = manipulation_curriculum_mean(config.task);
        let evaluator = ManipulationEvaluator::new(config.clone())?;
        let scene = evaluator.scene();
        // Beside the outer end of the remote, within its required clearance
        // but clear of the much narrower wrist.
        let end = evaluator.initial_object_pose.transform_point(Vec3::new(
            0.0,
            0.5 * scene.object_dimensions_m.y + 0.045,
            0.0,
        ))?;
        let evaluate = |role| {
            let obstacle = ObstacleBox {
                center_m: Vec3::new(end.x, end.y, scene.support_height_m - 0.05),
                half_extents_m: Vec3::new(0.01, 0.01, 0.05),
                yaw_rad: 0.3,
                role,
            };
            ManipulationEvaluator::new(ManipulationConfig {
                obstacles: vec![obstacle],
                ..config.clone()
            })?
            .evaluate(&policy)
        };
        let support = evaluate(BodyRole::Support)?;
        assert!(support.placed);
        let blocked = evaluate(BodyRole::KeepOut)?;
        assert!(!blocked.placed, "{blocked:?}");
        assert!(blocked.collision_risk_integral > 0.0);
        assert!(blocked.minimum_certified_clearance_m < PLACEMENT_CLEARANCE_M);
        Ok(())
    }

    #[test]
    fn support_must_have_volume_after_applying_the_skin() {
        let mut config = ManipulationConfig::default();
        config.obstacles.push(ObstacleBox {
            center_m: Vec3::new(0.3, 0.0, 0.6),
            half_extents_m: Vec3::new(0.5, 0.5, 0.5 * ARM_SUPPORT_SURFACE_SKIN_M),
            yaw_rad: 0.0,
            role: BodyRole::Support,
        });
        assert!(matches!(
            ManipulationEvaluator::new(config.clone()),
            Err(ManipulationError::InvalidConfig { .. })
        ));
        config.obstacles[0].role = BodyRole::KeepOut;
        assert!(ManipulationEvaluator::new(config).is_ok());
    }

    #[test]
    fn g3_trowel_swivel_preserves_every_flange_target() -> Result<(), ManipulationError> {
        let task = ManipulationTask::BackyardTrowel;
        let catalog = kuka_lbr_iiwa7_r800()?;
        let original = planar_curriculum_mean(task);
        let routed = manipulation_curriculum_mean(task);
        assert_eq!(
            &original[ARM_JOINT_COUNT * ARM_POLICY_KNOTS..],
            &routed[ARM_JOINT_COUNT * ARM_POLICY_KNOTS..]
        );
        for knot in 0..ARM_POLICY_KNOTS {
            let q = policy_joint_knots(&routed, knot);
            for (angle, joint) in q.iter().zip(catalog.joints()) {
                assert!((joint.lower_position_rad..=joint.upper_position_rad).contains(angle));
            }
            let a = end_effector_pose(&catalog, &policy_joint_knots(&original, knot))?;
            let b = end_effector_pose(&catalog, &q)?;
            let error_m = (a.translation() - b.translation()).norm();
            assert!(error_m < 1e-12, "knot {knot}: {error_m} m");
            // Two independent axes fix orientation without a quaternion sign convention.
            for axis in [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)] {
                let delta = a.rotation().rotate(axis)? - b.rotation().rotate(axis)?;
                assert!(delta.norm() < 1e-12, "knot {knot}: {delta:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn curriculum_rollouts_are_deterministic_and_do_not_hide_collision_failures()
    -> Result<(), ManipulationError> {
        use ManipulationTask::{BackyardTrowel, KitchenMug, LivingRoomRemote};
        for (task, should_place) in [
            (KitchenMug, true),
            (LivingRoomRemote, true),
            (BackyardTrowel, true),
            (BackyardTrowel, false),
        ] {
            let evaluator = ManipulationEvaluator::new(ManipulationConfig {
                task,
                ..ManipulationConfig::default()
            })?;
            let mean = if should_place {
                manipulation_curriculum_mean(task)
            } else {
                planar_curriculum_mean(task)
            };
            let first = evaluator.trace(&mean)?;
            let second = evaluator.trace(&mean)?;
            assert_eq!(first, second);
            assert_eq!(first.completed_steps, evaluator.step_count);
            assert!(first.trace.len() >= 50);
            let closest = first
                .trace
                .iter()
                .min_by(|left, right| {
                    let distance = |sample: &ManipulationTraceSample| {
                        let object = Vec3::new(
                            sample.object_pose[0],
                            sample.object_pose[1],
                            sample.object_pose[2],
                        );
                        let tool = Vec3::new(
                            sample.link_pose[END_EFFECTOR_LINK][0],
                            sample.link_pose[END_EFFECTOR_LINK][1],
                            sample.link_pose[END_EFFECTOR_LINK][2],
                        );
                        vec_norm(object - tool)
                    };
                    distance(left).total_cmp(&distance(right))
                })
                .expect("retained trace is non-empty");
            let snapshots = first
                .trace
                .iter()
                .step_by((first.trace.len() / 6).max(1))
                .map(|sample| {
                    (
                        sample.time_s,
                        &sample.link_pose[END_EFFECTOR_LINK][0..3],
                        &sample.object_pose[0..7],
                        sample.gripper_width_m,
                        sample.grip_normal_force_n,
                        sample.grasped,
                    )
                })
                .collect::<Vec<_>>();
            let release_neighborhood = first
                .trace
                .windows(2)
                .position(|samples| samples[0].grasped && !samples[1].grasped)
                .map(|index| {
                    first.trace[index.saturating_sub(2)..(index + 4).min(first.trace.len())]
                        .iter()
                        .map(|sample| {
                            (
                                sample.time_s,
                                sample.link_pose[END_EFFECTOR_LINK],
                                sample.object_pose,
                                sample.gripper_width_m,
                                sample.grip_normal_force_n,
                                sample.grasped,
                            )
                        })
                        .collect::<Vec<_>>()
                });
            let summary = format!(
                "task={task:?}, objective={:.6}, final_error={:.6}, min_reach={:.6}, \
                 max_lift={:.6}, collision_risk={:.6}, minimum_clearance={:.6}, \
                 possible_collision_time={:.6}, first_grasp={:.6}, grasp_duration={:.6}, peak_force={:.6}, \
                 ever_grasped={}, released={}, placed={}, closest_time={:.6}, \
                 closest_tool={:?}, closest_object={:?}, snapshots={snapshots:?}, \
                 release_neighborhood={release_neighborhood:?}",
                first.objective,
                first.final_object_error_m,
                first.minimum_reach_error_m,
                first.maximum_lift_m,
                first.collision_risk_integral,
                first.minimum_certified_clearance_m,
                first.possible_collision_time_s,
                first.first_grasp_time_s,
                first.grasp_duration_s,
                first.peak_grip_force_n,
                first.ever_grasped,
                first.released_after_transport,
                first.placed,
                closest.time_s,
                &closest.link_pose[END_EFFECTOR_LINK][0..3],
                &closest.object_pose[0..3],
            );
            assert!(first.ever_grasped, "{summary}");
            assert!(first.maximum_lift_m >= LIFT_TARGET_M, "{summary}");
            assert!(first.released_after_transport, "{summary}");
            if should_place {
                assert_eq!(first.collision_risk_integral, 0.0, "{summary}");
                assert!(
                    first.minimum_certified_clearance_m >= PLACEMENT_CLEARANCE_M,
                    "{summary}"
                );
                assert_eq!(first.possible_collision_time_s, 0.0, "{summary}");
                assert!(first.placed, "{summary}");
            } else {
                assert!(first.collision_risk_integral > 0.0, "{summary}");
                assert!(
                    first.minimum_certified_clearance_m < PLACEMENT_CLEARANCE_M,
                    "{summary}"
                );
                assert!(first.possible_collision_time_s > 0.0, "{summary}");
                assert!(!first.placed, "{summary}");
            }
        }
        Ok(())
    }

    #[test]
    fn policy_validation_and_objective_are_candidate_sensitive() -> Result<(), ManipulationError> {
        let evaluator = ManipulationEvaluator::new(ManipulationConfig::default())?;
        let mean = manipulation_curriculum_mean(ManipulationTask::KitchenMug);
        let baseline = evaluator.evaluate(&mean)?;
        let mut changed = mean;
        changed[2 * ARM_POLICY_KNOTS + 5] += 0.18;
        let perturbed = evaluator.evaluate(&changed)?;
        assert_ne!(baseline.objective, perturbed.objective);
        let mut invalid = mean;
        invalid[17] = f64::NAN;
        assert!(matches!(
            evaluator.evaluate(&invalid),
            Err(ManipulationError::NonFiniteParameter { index: 17 })
        ));
        assert!(matches!(
            evaluator.evaluate(&mean[..ARM_POLICY_DIMENSION - 1]),
            Err(ManipulationError::ParameterCount { .. })
        ));
        Ok(())
    }

    #[test]
    fn arm_obstacle_contact_exerts_real_repulsion_force_without_backtracking()
    -> Result<(), ManipulationError> {
        // Place a declared keep-out wall directly across the KitchenMug sweep path
        // and verify that obstacle contact generates strictly non-zero repulsion
        // wrenches in articulated forward_dynamics that physically deflect the arm
        // relative to the unobstructed rollout (zero step-halving backtrack!).
        let mean = manipulation_curriculum_mean(ManipulationTask::KitchenMug);
        let clear_eval = ManipulationEvaluator::new(ManipulationConfig {
            task: ManipulationTask::KitchenMug,
            ..ManipulationConfig::default()
        })?;
        let clear = clear_eval.trace(&mean)?;
        assert!(clear.placed);
        // Grab a mid-sweep end-effector position from the unobstructed trajectory
        // and place a keep-out obstacle box right across it.
        let mid_sample = &clear.trace[clear.trace.len() / 2];
        let hit_pos = Vec3::new(
            mid_sample.link_pose[END_EFFECTOR_LINK][0],
            mid_sample.link_pose[END_EFFECTOR_LINK][1],
            mid_sample.link_pose[END_EFFECTOR_LINK][2],
        );
        let wall = ObstacleBox {
            center_m: hit_pos,
            half_extents_m: Vec3::new(0.08, 0.08, 0.12),
            yaw_rad: 0.0,
            role: BodyRole::KeepOut,
        };
        let blocked_eval = ManipulationEvaluator::new(ManipulationConfig {
            task: ManipulationTask::KitchenMug,
            obstacles: vec![wall],
            ..ManipulationConfig::default()
        })?;
        let blocked = blocked_eval.trace(&mean)?;
        assert_eq!(blocked.completed_steps, blocked_eval.step_count);
        assert!(blocked.collision_risk_integral > 0.0);
        assert!(blocked.possible_collision_time_s > 0.0);
        assert!(!blocked.placed);

        // Compute max tool deflection between unobstructed and wall-contact trajectories:
        // must be strictly positive because contact wrenches act through forward_dynamics.
        let max_deflection_m = clear
            .trace
            .iter()
            .zip(blocked.trace.iter())
            .map(|(a, b)| {
                let pa = Vec3::new(
                    a.link_pose[END_EFFECTOR_LINK][0],
                    a.link_pose[END_EFFECTOR_LINK][1],
                    a.link_pose[END_EFFECTOR_LINK][2],
                );
                let pb = Vec3::new(
                    b.link_pose[END_EFFECTOR_LINK][0],
                    b.link_pose[END_EFFECTOR_LINK][1],
                    b.link_pose[END_EFFECTOR_LINK][2],
                );
                vec_norm(pa - pb)
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_deflection_m > 0.005,
            "obstacle contact wrenches must physically deflect the arm (>5 mm), got {max_deflection_m:.4} m"
        );
        // Verify deterministic replay under contact forces
        let blocked_repeat = blocked_eval.trace(&mean)?;
        assert_eq!(blocked, blocked_repeat);
        Ok(())
    }
}
