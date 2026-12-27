//! End-to-end MJCF/URDF bridge into a live [`RoboticsWorld`].
//!
//! Lowers an [`ImportedRobotModel`] (or directly parses MJCF/URDF XML strings
//! via `fs_mbd_material::robot_import`) into a ready-to-step
//! [`LoadedRoboticsScene`] containing:
//! - a configured [`RoboticsWorld`] with all colliding primitive/mesh/heightfield
//!   geoms, explicit `<contact><pair>` overrides, `<contact><exclude>` link
//!   pairs, bilateral `<equality>` constraints (honoring initial `active`
//!   flags), fixed and spatial `<tendon>`s, and `<option>` physics settings
//!   (`gravity`, `magnetic`, `impratio`, `cone`, `solver`, `integrator`,
//!   `refsafe`, `sleep`);
//! - lowered `fs-mbd` [`LoweredSensorBank`] (`SensorScene` + contiguous
//!   [`fs_mbd::sensors::SensorBinding`]s) ready for [`LoadedRoboticsScene::evaluate_sensors`];
//! - lowered [`LoweredActuator`] transmissions compiled into live `fs-control`
//!   [`fs_control::actuators::ActuatorSpec`] / [`fs_control::dcmotor::DcMotorSpec`]
//!   controllers covering stateless (`Motor`, `Position`, `Velocity`, `Damper`,
//!   stateless `General`) and stateful (`Position` with `timeconst`/`dampratio`,
//!   `IntVelocity`, `Cylinder`, `Muscle` with `qpos0` `acc0` scaling, `DcMotor`,
//!   and stateful `General`) presets across `Joint`, `JointInParent`, `Tendon`,
//!   `Site`, and `SliderCrank` transmissions;
//! - validated [`LoweredKeyframe`] snapshots (`time_s`, `qpos`, `qvel`, `act`)
//!   selectable at load time via [`RoboticsImportOptions::initial_keyframe`] and
//!   re-applied via [`LoadedRoboticsScene::reset_to_keyframe`].
//!
//! # Honest authority & refusal boundaries
//! - Inherits `Estimate` authority from `RoboticsWorld`.
//! - Visual-only geoms (`contype == 0 && conaffinity == 0`) are excluded from
//!   collision registration and counted in [`RoboticsSceneLoadReceipt::skipped_visual_geoms`].
//! - Colliding `Mesh` / `Hfield` geoms without matching caller-supplied assets
//!   in [`RoboticsImportOptions::mesh_geoms`] / [`RoboticsImportOptions::heightfields`]
//!   refuse fail-closed unless [`RoboticsImportOptions::skip_unsupported_shapes`]
//!   is explicitly enabled.
//! - Stateless [`LoadedRoboticsScene::command_from_ctrl`] refuses stateful
//!   actuators (`act_dim > 0` or `DcMotor`); callers with stateful actuators
//!   use [`LoadedRoboticsScene::step_ctrl`] / [`LoadedRoboticsScene::step_ctrl_default`]
//!   and [`LoadedRoboticsScene::checkpoint_full`] / [`LoadedRoboticsScene::restore_full`].
//! - `BodyAdhesion` (`<adhesion body="..." gain="..."/>`) actuators drive live
//!   translated-cone normal adhesion on all geoms attached to the target link
//!   during [`LoadedRoboticsScene::step_ctrl`] (atomic rollback on step failure);
//!   full `<dcmotor>` datasheet `nominal`, `motorconst`, `inductance`, `thermal`,
//!   `saturation`, `cogging`, `lugre`, `controller`, `damping`, and single-channel
//!   `input` (`voltage`/`pos`/`vel`/`ff`) lower directly onto
//!   [`fs_control::dcmotor::DcMotorSpec`], while `"user"` custom callbacks and
//!   multi-input / zero-input `dcmotor` signatures refuse explicitly rather than
//!   silently dropping dynamics.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;
use std::collections::BTreeMap;
use std::sync::Arc;

use fs_contact::impedance::{ContactPairOverride, SolverImp, SolverRef};
use fs_contact::interface_binding::pair_mixing::{ComplianceParam, ContactImpedance};
use fs_contact::primal_proximal::{ConeEncoding, ContactDim, PrimalSolverConfig, PrimalSolverMode};
use fs_control::ControlError;
use fs_control::actuators::muscle::{MuscleDynParams, MuscleForceParams};
use fs_control::actuators::presets::pid as pid_actuator_preset;
use fs_control::actuators::{
    ActivationDyn, ActuatorSpec, ActuatorState, BiasLaw, ForceLaw, GainLaw, PidInputSpec,
};
pub use fs_fsim::recompile::ReloadStatus;
pub use fs_control::dcmotor::DcMotorCtrlSpec;
use fs_control::dcmotor::{
    CoggingParams, ControllerParams, DcMotorCommand, DcMotorControlMode, DcMotorSpec, DcMotorState,
    LugreParams, SaturationParams, ThermalParams, motor_constant_geometric_mean,
    solve_datasheet_ke_from_resistance,
};
pub use fs_control::drivetrain::{
    FourQuadEfficiencyCard, FourQuadEfficiencyEval, GearBacklashCard, GearBacklashEval,
    ThermalDeratingCard,
};
use fs_control::drivetrain::{
    DifferentialDrivetrainCommand, DifferentialDrivetrainPair, DifferentialDrivetrainReceipt,
    DifferentialDrivetrainState, DrivetrainCommand, DrivetrainSpec, DrivetrainState,
    DrivetrainStepReceipt, SharedDcBusReceipt, SharedDcBusSpec, SharedDcBusState,
    TransmissionKind,
};
use fs_control::history::{HistoryBuffer, HistoryChannelSpec, HistoryInterp};
use fs_exec::Cx;
use fs_ga::{Quat, Se3, So3, Vec3};
use fs_geom::heightfield::{HeightFieldChart, HeightFieldExtent};
use fs_math::det;
pub use fs_io::asset_cache::{
    CompiledAssetCache, MjzBundleAsset, MjzPackReceipt, ZipReadLimits,
};
use fs_io::asset_cache::{
    CompiledMeshCacheKey, hash_asset_bytes, hash_mesh_vertices, pack_mjz_bundle,
    resolve_mjz_entry_xml, unpack_stored_zip, validate_relative_asset_path,
};
use fs_io::mjcf::{
    MjcfActuator, MjcfActuatorKind, MjcfBody, MjcfCameraProjection, MjcfCustomText, MjcfDocument,
    MjcfGeom, MjcfGeomType, MjcfInertial, MjcfKeyframe, MjcfLightType, MjcfMaterialAsset,
    MjcfOption, MjcfParseOptions, MjcfPluginInstance, MjcfPose, MjcfSensor, MjcfSkinBone,
    MjcfSolRef, MjcfTextureAsset, generate_builtin_mesh, parse_mjcf_str_with_options,
};
pub use fs_io::skin::SkinAsset;
use fs_io::skin::parse_skn_bytes;
pub use fs_io::mjcf::SpecEditSession;
pub use fs_io::mjcf_writer::MjcfWriteOptions;
use fs_io::mjcf_writer::{write_mjcf_str, write_mjcf_with_options};
use fs_io::{obj, ply, stl};
use fs_io::urdf::{InertiaFromGeom, RobotImportReceipt, UrdfParseOptions};
use fs_mbd::articulated::discrete_metric::ArticulatedIntegrator;
use fs_mbd::articulated::tendon::{
    CompiledTendon, SpatialPathItem, TendonError, TendonKind, TendonWorkspace, evaluate_tendon_into,
};
use fs_mbd::articulated::transmission::{
    JointGear, TendonSnapshot, Transmission, TransmissionContext, TransmissionError,
    TransmissionEval, TransmissionKinematics, actuator_acc0_from_factor, dampratio_kv,
    evaluate_transmission_into, reflected_mass_from_factor,
};
use fs_mbd::articulated::tree_sparse::{
    TreeBoundary, TreeSparseFactor, TreeSparseMatrix, crba_into,
};
use fs_mbd::articulated::{
    ArticulatedError, ArticulatedModel, ArticulatedWorkspace, BaseState, KinematicsRef,
    SpatialInertia, differentiate_pos_into, forward_kinematics, forward_kinematics_into,
    integrate_pos_into,
};
use fs_mbd::sensors::{
    CollisionTarget as MbdCollisionTarget, ContactMatchTarget as MbdContactMatchTarget,
    ContactReduction as MbdContactReduction, ContactSensorConfig as MbdContactSensorConfig,
    FrameAxis as MbdFrameAxis, FrameRef as MbdFrameRef, RoboticsSensorKind as MbdSensorKind,
    SensorError as MbdSensorError, SensorInputs as MbdSensorInputs, SensorPlugin,
    SensorScene as MbdSensorScene, SensorStage, SiteMeshRef, UserSensorCallback,
};
use fs_mbd_material::robot_import::{
    ImportError, ImportedRobotModel, LoweredActuator, LoweredKeyframe, LoweredLight,
    LoweredSensorBank, LoweredShape, RobotImportOptions, import_urdf_str, lower_mjcf,
    mjcf_mesh_transform, transform_mjcf_mesh_vertices,
};
use fs_query::hull::{ConvexHull, DEFAULT_COPLANAR_ANGLE_TOL_RAD};
use fs_query::primitives::{ColliderPose, ColliderShape};
use fs_query::ray_batch::{
    CameraSpec as RayCameraSpec, MultiRayOptions, MultiRayOutput, MultiRayWorkspace,
    RayDataFieldMask, RayOpticalPolicy, generate_camera_directions_into, generate_camera_rays_into,
    project_point_velocity_camera, unproject_camera_pixel,
};
use fs_query::sdf::ParametricSdf;
use fs_query::sdf::octree_sdf::{OctreeSdf, OctreeSdfConfig, TriangleBvh};
use fs_scenario::sensor::robotics::{
    CollisionTargetRef as ScenCollisionTargetRef, FrameAxis as ScenFrameAxis,
    FrameTargetRef as ScenFrameTargetRef,
};
use fs_scenario::sensor::{
    ContactFieldMask as ScenContactFieldMask, ContactMatchTarget as ScenContactMatchTarget,
    ContactReduction as ScenContactReduction, ContactSensorSpec as ScenContactSensorSpec,
    RoboticsSensorKind as ScenSensorKind, RoboticsSensorSpec, SensorNoiseModel,
};
pub use fs_scenario::sensor::SensorSamplingSpec;
pub use fs_scenario::sensor::robotics::SensorHistoryInterp;

use crate::descriptor::RuntimeRefusal;
use crate::robotics_sensors::RoboticsSensorBank;
use crate::tactile::{SlipReduction, TactileTaxelDescriptor};
use crate::robotics_world::{
    ConstraintImpedance, DebugOverlayOptions, DebugScene, EllipsoidFluidCoeffs, EllipsoidFluidGeom,
    ExternalContact, FluidMedium, GeomDistanceOutcome, GeomSurfaceVelocity, InteractiveFrameReport,
    InverseDynamicsJacobians, InverseFdConfig, ObjectDistanceOutcome, OuControlNoise,
    PerturbConfig, PerturbState, PgsNesterovConfig, PreparedSubstep, ProfilerClock,
    RoboticsSolverLane, RoboticsWorld, RoboticsWorldCheckpoint, RoboticsWorldConfig,
    RoboticsWorldError, SensorExtraEval, SimControlError, SimHistory, SimProfiler,
    SmoothVelJacobianConfig, SparseVelDerivRow, SpatialJacobian, StepControl, SubtreeKinematics,
    TactileEvalConfig, TactileEvalReceipt, TactileScratch, TactileTaxelSensor, TouchGridReceipt,
    TouchGridSensor, TouchGridTarget, TransitionFdConfig, TransitionLinearization, WorldCommand,
    WorldFwdInvAudit, WorldGeom, WorldParitySnapshot, WorldRayHit, WorldShape,
    WorldSmoothVelJacobian, WorldStepReport,
};

/// Errors produced when loading an MJCF/URDF model into [`LoadedRoboticsScene`]
/// or translating actuator controls into a [`WorldCommand`].
#[derive(Debug)]
pub enum RoboticsImportError {
    /// Upstream MJCF/URDF parsing or kinematic lowering failed.
    Import(ImportError),
    /// Underlying [`RoboticsWorld`] validation or registration failed.
    World(RoboticsWorldError),
    /// Articulated kinematics evaluation failed.
    Articulated(ArticulatedError),
    /// Fixed or spatial tendon compilation/evaluation failed.
    Tendon(TendonError),
    /// Actuator transmission evaluation failed.
    Transmission(TransmissionError),
    /// `fs-control` actuator specification or state step failed.
    Control(ControlError),
    /// Interactive timeline / pacer / OU noise refusal.
    SimControl(SimControlError),
    /// Delayed/multi-rate [`RoboticsSensorBank`] construction failed.
    SensorBank(RuntimeRefusal),
    /// A requested named keyframe was not found in the imported model.
    UnknownKeyframe(String),
    /// A colliding geom referenced a `Mesh` or `Hfield` asset not supplied by the caller.
    MissingCollisionAsset {
        /// Geom name or synthetic index label.
        geom: String,
        /// Missing asset kind (`"mesh"` or `"hfield"`).
        kind: &'static str,
        /// Referenced asset name.
        asset: String,
    },
    /// A `<contact><pair>` or `<contact><exclude>` referenced an unknown or skipped entity.
    UnresolvedContactReference {
        /// Context (`"pair"` or `"exclude"`).
        context: &'static str,
        /// Unresolved name.
        name: String,
    },
    /// An MJCF contact/solver parameter was outside `RoboticsWorld`'s admissible domain.
    InvalidParameter {
        /// Machine-stable parameter context.
        field: &'static str,
        /// Human-readable reason.
        detail: String,
    },
    /// An actuator cannot be evaluated by the stateless [`LoadedRoboticsScene::command_from_ctrl`] helper.
    UnsupportedActuator {
        /// Actuator index.
        index: usize,
        /// Actuator name if present.
        name: Option<String>,
        /// Reason the actuator requires an explicit stateful controller.
        reason: &'static str,
    },
    /// `.mjz` archive unpacking, entry XML resolution, or embedded STL/OBJ/PLY mesh decoding failed.
    Archive(String),
    /// Canonical MJCF / `.mjz` copy-back export failed (e.g. missing source MJCF, non-finite parameter, or zip packing error).
    Export(String),
}

impl fmt::Display for RoboticsImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Import(e) => write!(f, "robot import error: {e}"),
            Self::World(e) => write!(f, "robotics world error: {e}"),
            Self::Articulated(e) => write!(f, "articulated error: {e}"),
            Self::Tendon(e) => write!(f, "tendon error: {e}"),
            Self::Transmission(e) => write!(f, "transmission error: {e}"),
            Self::Control(e) => write!(f, "control actuator error: {e}"),
            Self::SimControl(e) => write!(f, "sim control error: {e}"),
            Self::SensorBank(e) => write!(f, "sensor bank refusal: {e:?}"),
            Self::UnknownKeyframe(name) => write!(f, "unknown keyframe {name:?}"),
            Self::MissingCollisionAsset { geom, kind, asset } => write!(
                f,
                "colliding geom {geom:?} requires caller-supplied {kind} asset {asset:?}"
            ),
            Self::UnresolvedContactReference { context, name } => {
                write!(f, "unresolved {context} reference {name:?}")
            }
            Self::InvalidParameter { field, detail } => {
                write!(f, "invalid {field}: {detail}")
            }
            Self::UnsupportedActuator {
                index,
                name,
                reason,
            } => write!(
                f,
                "actuator #{index} ({name:?}) unsupported in stateless command_from_ctrl: {reason}"
            ),
            Self::Archive(detail) => write!(f, "archive/asset load error: {detail}"),
            Self::Export(detail) => write!(f, "MJCF/MJZ export error: {detail}"),
        }
    }
}

impl std::error::Error for RoboticsImportError {}

impl From<ImportError> for RoboticsImportError {
    fn from(value: ImportError) -> Self {
        Self::Import(value)
    }
}

impl From<RoboticsWorldError> for RoboticsImportError {
    fn from(value: RoboticsWorldError) -> Self {
        Self::World(value)
    }
}

impl From<ArticulatedError> for RoboticsImportError {
    fn from(value: ArticulatedError) -> Self {
        Self::Articulated(value)
    }
}

impl From<TendonError> for RoboticsImportError {
    fn from(value: TendonError) -> Self {
        Self::Tendon(value)
    }
}

impl From<TransmissionError> for RoboticsImportError {
    fn from(value: TransmissionError) -> Self {
        Self::Transmission(value)
    }
}

impl From<ControlError> for RoboticsImportError {
    fn from(value: ControlError) -> Self {
        Self::Control(value)
    }
}

impl From<RuntimeRefusal> for RoboticsImportError {
    fn from(value: RuntimeRefusal) -> Self {
        Self::SensorBank(value)
    }
}

/// Options controlling how an [`ImportedRobotModel`] is materialized into a
/// [`LoadedRoboticsScene`].
#[derive(Clone, Debug)]
pub struct RoboticsImportOptions {
    /// Base [`RoboticsWorldConfig`] before applying MJCF `<option>` overrides.
    pub base_config: RoboticsWorldConfig,
    /// When `true` (default), apply `<option>` fields (`gravity`, `magnetic`,
    /// `impratio`, `cone`, `solver`, `integrator`, `iterations`, `ls_iterations`,
    /// `tolerance`, `refsafe`/`sleep` flags) on top of `base_config`.
    pub apply_mjcf_options: bool,
    /// Optional named keyframe selecting the initial `(qpos, qvel)` state.
    pub initial_keyframe: Option<String>,
    /// Caller-supplied triangle mesh BVHs keyed by MJCF mesh asset name (for Mesh-vs-SDF).
    pub mesh_geoms: BTreeMap<String, Arc<TriangleBvh>>,
    /// Caller-supplied or auto-built convex hulls keyed by MJCF mesh asset name
    /// (collides against planes, primitives, hulls, heightfields, and SDFs via GJK/EPA + MultiCCD).
    pub hull_geoms: BTreeMap<String, Arc<ConvexHull>>,
    /// Caller-supplied heightfield charts keyed by MJCF hfield asset name.
    pub heightfields: BTreeMap<String, Arc<HeightFieldChart>>,
    /// Caller-supplied [`ParametricSdf`] overrides for `<geom type="sdf"/>`,
    /// keyed by geom name, `<plugin instance="..."/>`, or `mesh="..."` asset name.
    pub parametric_sdfs: BTreeMap<String, ParametricSdf>,
    /// Caller-supplied [`OctreeSdf`] assets for `<geom type="sdf"/>`,
    /// keyed by geom name, `<plugin instance="..."/>`, or `mesh="..."` asset name.
    pub octree_sdfs: BTreeMap<String, Arc<OctreeSdf>>,
    /// When `false` (default), colliding `Mesh`/`Hfield`/`Sdf` geoms without a
    /// matching asset or built-in `mujoco.sdf.*` plugin refuse fail-closed.
    /// When `true`, they are skipped and counted in [`RoboticsSceneLoadReceipt::skipped_non_primitive_geoms`].
    pub skip_unsupported_shapes: bool,
    /// When `true` (default), enable non-associated Signorini–Coulomb normal
    /// complementarity on `PrimalCoupledCones` (`Newton`/`CG`) elliptic contacts so
    /// sliding contacts have zero artificial normal dilation.
    pub non_associated_primal_normal: bool,
    /// When `true` (default), enforce each scalar joint's rated `limits.velocity()`
    /// at velocity-commanded actuators and prevent actuators from accelerating a joint
    /// past its rated speed (while still allowing passive/external back-driving).
    pub enforce_actuator_velocity_limits: bool,
}

impl Default for RoboticsImportOptions {
    fn default() -> Self {
        Self {
            base_config: RoboticsWorldConfig::default(),
            apply_mjcf_options: true,
            initial_keyframe: None,
            mesh_geoms: BTreeMap::new(),
            hull_geoms: BTreeMap::new(),
            heightfields: BTreeMap::new(),
            parametric_sdfs: BTreeMap::new(),
            octree_sdfs: BTreeMap::new(),
            skip_unsupported_shapes: false,
            non_associated_primal_normal: true,
            enforce_actuator_velocity_limits: true,
        }
    }
}

/// MuJoCo camera tracking mode (`mjtCamLight`, `<camera mode="..."/>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CameraTrackingMode {
    /// Fixed rigidly in its owning body's local frame (or world frame).
    #[default]
    Fixed,
    /// Fixed world orientation (`cam_mat0`), translating with its owning body's world position.
    Track,
    /// Fixed world orientation (`cam_mat0`), translating with its owning body's subtree CoM.
    TrackCom,
    /// Attached to its owning body's position while actively aiming `-Z` at `target` body origin.
    TargetBody,
    /// Attached to its owning body's position while actively aiming `-Z` at `target` body's subtree CoM.
    TargetBodyCom,
}

impl CameraTrackingMode {
    fn from_mjcf_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "track" => Self::Track,
            "trackcom" => Self::TrackCom,
            "targetbody" => Self::TargetBody,
            "targetbodycom" => Self::TargetBodyCom,
            _ => Self::Fixed,
        }
    }
}

/// Bitmask selecting output buffers populated by [`LoadedRoboticsScene::render_camera_channels`]
/// and [`LoadedRoboticsScene::render_stereo_camera`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CameraOutputMask(u32);

impl CameraOutputMask {
    /// Empty mask (0 channels requested).
    pub const EMPTY: Self = Self(0);
    /// Optical-axis `-Z` depth `[m]` (`-1.0` on miss).
    pub const DEPTH: Self = Self(1 << 0);
    /// Euclidean ray hit distance `[m]` (`-1.0` on miss).
    pub const DISTANCE: Self = Self(1 << 1);
    /// World outward unit surface normals (`3 * width * height` `f64`, `[0, 0, 0]` on miss).
    pub const NORMAL: Self = Self(1 << 2);
    /// Per-pixel hit `geom_ids` and MuJoCo `body_ids` (`-1` on miss, `0` = world, `1..=nlinks` = link, `1+nlinks+mid` = mocap).
    pub const SEGMENTATION: Self = Self(1 << 3);
    /// Deterministic shaded RGB (`3 * width * height` `u8`, honoring parsed `<light>`s,
    /// hard shadows, procedural textures, PBR metallic/roughness, and skybox gradient).
    pub const RGB: Self = Self(1 << 4);
    /// Analytical per-pixel optical flow `[du, dv]` `[px/s]` (`2 * width * height` `f64`,
    /// `[0.0, 0.0]` on miss; exact differentiation of calibrated optics + rigid-body twists).
    pub const OPTICAL_FLOW: Self = Self(1 << 5);
    /// All six output channels enabled (`DEPTH | DISTANCE | NORMAL | SEGMENTATION | RGB | OPTICAL_FLOW`).
    pub const ALL: Self = Self((1 << 6) - 1);

    /// Raw bit representation.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// True if all bits of `other` are set in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Bitwise union of two masks.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl core::ops::BitOr for CameraOutputMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Static metadata describing a named MJCF `<camera>` loaded into [`LoadedRoboticsScene`].
#[derive(Clone, Debug, PartialEq)]
pub struct SceneCameraInfo {
    /// Optional camera name.
    pub name: Option<String>,
    /// Tracking mode (`Fixed`, `Track`, `TrackCom`, `TargetBody`, `TargetBodyCom`).
    pub mode: CameraTrackingMode,
    /// Optional target body name (for `TargetBody` / `TargetBodyCom`).
    pub target_body: Option<String>,
    /// Vertical FOV `[rad]` (perspective) or vertical viewport extent `[m]` (`orthographic == true`).
    pub fovy_rad: f64,
    /// Stereo inter-pupillary baseline `[m]` (`>= 0`).
    pub ipd_m: f64,
    /// Whether this camera uses parallel orthographic projection.
    pub orthographic: bool,
    /// Optical projection family (`Perspective`, `Orthographic`, or `Fisheye`, `R2`).
    pub projection: MjcfCameraProjection,
    /// Optional 8-coefficient lens distortion (`Brown–Conrady` pinhole or `Kannala–Brandt` fisheye).
    pub distortion: Option<[f64; 8]>,
    /// Optional authored sensor resolution `[width, height]`.
    pub resolution: Option<[u32; 2]>,
    /// Optional space-separated VLA output modality hint (`<camera output="..."/>`).
    pub output: Option<String>,
}

/// Rendering and outer-only synthetic sensor-noise options for
/// [`LoadedRoboticsScene::render_camera_channels_with_options`] (`R2`).
///
/// All noise and optical-dropout perturbations are applied strictly in the outer
/// observation layer via counter-based Philox4x32-10 (`philox4x32_10`), leaving
/// physics state 0-ULP untouched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraRenderOptions {
    /// Cast deterministic hard shadow rays for active lights with `castshadow == true` (default `true`).
    pub enable_shadows: bool,
    /// Optical-hazard surface policy (`RayOpticalPolicy::Geometric` default; set
    /// `RayOpticalPolicy::SensorPhysical(...)` for ToF/LiDAR glass/mirror/dark dropout).
    pub optical_policy: RayOpticalPolicy,
    /// Additive Gaussian RGB noise standard deviation in `[0..255]` units (`0.0` = clean).
    pub rgb_noise_std: f64,
    /// Constant additive Gaussian depth noise standard deviation `[m]` (`0.0` = clean).
    pub depth_noise_std_m: f64,
    /// Quadratic range-dependent depth noise coefficient (`sigma_z = depth_noise_std_m + depth_noise_quad_m * z^2`).
    pub depth_noise_quad_m: f64,
    /// Deterministic Philox4x32-10 noise seed.
    pub noise_seed: u64,
    /// Deterministic Philox4x32-10 frame counter (increment per rendered frame).
    pub frame_index: u64,
}

impl Default for CameraRenderOptions {
    fn default() -> Self {
        Self {
            enable_shadows: true,
            optical_policy: RayOpticalPolicy::Geometric,
            rgb_noise_std: 0.0,
            depth_noise_std_m: 0.0,
            depth_noise_quad_m: 0.0,
            noise_seed: 0,
            frame_index: 0,
        }
    }
}

/// Multi-channel synthetic vision frame rendered in one deterministic pass from a
/// live [`LoadedRoboticsScene`] camera.
///
/// Unrequested channels are returned as empty `Vec`s so callers pay zero memory
/// bandwidth for unused modalities.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraFrame {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major optical-axis `-Z` depth `[m]` (`-1.0` on miss; populated iff `DEPTH`).
    pub depth_m: Vec<f64>,
    /// Row-major Euclidean ray distance `[m]` (`-1.0` on miss; populated iff `DISTANCE`).
    pub distance_m: Vec<f64>,
    /// Row-major world outward unit normals `[nx, ny, nz, ...]` (`[0,0,0]` on miss; populated iff `NORMAL`).
    pub normals_flat: Vec<f64>,
    /// Row-major hit `RoboticsWorld` geom IDs (`-1` on miss; populated iff `SEGMENTATION`).
    pub geom_ids: Vec<i32>,
    /// Row-major hit MuJoCo body IDs (`-1` on miss, `0` = world, `1..=nlinks` = link, `1+nlinks+mid` = mocap; populated iff `SEGMENTATION`).
    pub body_ids: Vec<i32>,
    /// Row-major shaded RGB `[r, g, b, ...]` (`u8`; populated iff `RGB`).
    pub rgb_u8: Vec<u8>,
    /// Row-major analytical optical flow `[du, dv, ...]` `[px/s]` (`[0.0, 0.0]` on miss; populated iff `OPTICAL_FLOW`).
    pub optical_flow_px_s: Vec<f64>,
}

/// Rectified stereo camera pair (`left` at `-0.5 * ipd_m` and `right` at `+0.5 * ipd_m`
/// along the camera's live `+X` right axis, sharing identical orientation).
#[derive(Clone, Debug, PartialEq)]
pub struct StereoCameraPair {
    /// Left eye multi-channel frame.
    pub left: CameraFrame,
    /// Right eye multi-channel frame.
    pub right: CameraFrame,
    /// Stereo inter-pupillary baseline `[m]` used to offset the two eyes.
    pub ipd_m: f64,
}

/// Result of casting a 3D selection ray through one pixel `(col, row)` of a named
/// MJCF `<camera>` (MuJoCo `mjv_select` bridge).
#[derive(Clone, Debug, PartialEq)]
pub struct CameraPickHit {
    /// Colliding geom index hit by the selection ray.
    pub geom_id: usize,
    /// Optional declared MJCF `<geom name="..."/>`.
    pub geom_name: Option<String>,
    /// Segmentation body ID matching [`CameraFrame::body_ids`]
    /// (`0` = static world, `1..=nlinks` = articulated link `body_id - 1`,
    /// `1 + nlinks..` = mocap body `body_id - 1 - nlinks`).
    pub body_id: usize,
    /// Owning articulated link index (`0..nlinks`), if the hit geom belongs to a dynamic link.
    pub link_index: Option<usize>,
    /// Optional declared MJCF `<body name="..."/>` of `link_index`.
    pub link_name: Option<String>,
    /// Owning kinematic mocap body index (`0..nmocap`), if the hit geom belongs to a mocap body.
    pub mocap_body: Option<usize>,
    /// Optional declared MJCF `<body mocap="true" name="..."/>` of `mocap_body`.
    pub mocap_name: Option<String>,
    /// Euclidean ray travel distance from ray origin to hit point `[m]`.
    pub distance_m: f64,
    /// Hit point in world coordinates `[m]`.
    pub point_world: [f64; 3],
    /// Outward unit surface normal at hit point in world coordinates.
    pub normal_world: [f64; 3],
    /// Hit point expressed in the owning link or mocap body's local frame `[m]`
    /// (world coordinates for static world geoms), ready to pass directly into
    /// [`RoboticsWorld::init_perturb`].
    pub local_grab_point: [f64; 3],
}

#[derive(Clone, Debug)]
struct SceneCameraMeta {
    name: Option<String>,
    mode: CameraTrackingMode,
    target_body: Option<String>,
    fovy_rad: f64,
    ipd_m: f64,
    orthographic: bool,
    projection: MjcfCameraProjection,
    distortion: Option<[f64; 8]>,
    output: Option<String>,
    resolution: Option<[u32; 2]>,
    sensor_size: Option<[f64; 2]>,
    focal: Option<[f64; 2]>,
    focal_pixel: Option<[f64; 2]>,
    principal: Option<[f64; 2]>,
    principal_pixel: Option<[f64; 2]>,
    mocap_body: Option<usize>,
    local_pose_in_body: Se3,
    init_world_rot: So3,
    init_body_offset_world: Vec3,
    init_com_offset_world: Vec3,
}

impl SceneCameraMeta {
    fn to_ray_camera_spec(
        &self,
        width: u32,
        height: u32,
    ) -> Result<RayCameraSpec, RoboticsImportError> {
        let w = f64::from(width);
        let h = f64::from(height);
        let (sx_scale, sy_scale) = match self.resolution {
            Some([aw, ah]) if aw > 0 && ah > 0 => (w / f64::from(aw), h / f64::from(ah)),
            _ => (1.0, 1.0),
        };
        let (cx, cy) = match (self.principal, self.sensor_size, self.principal_pixel) {
            (Some([px, py]), Some([sx, sy]), _) if sx > 0.0 && sy > 0.0 => {
                (0.5 * w - (px / sx) * w, 0.5 * h + (py / sy) * h)
            }
            (_, _, Some([px, py])) => (0.5 * w - px * sx_scale, 0.5 * h + py * sy_scale),
            (Some([px, py]), None, None) => (0.5 * w + px * sx_scale, 0.5 * h + py * sy_scale),
            _ => (0.5 * w, 0.5 * h),
        };
        let dist = self.distortion.unwrap_or([0.0; 8]);
        let eff_proj = if self.orthographic {
            MjcfCameraProjection::Orthographic
        } else {
            self.projection
        };
        let spec = match eff_proj {
            MjcfCameraProjection::Orthographic => {
                let mut s = RayCameraSpec::orthographic(width, height, self.fovy_rad)
                    .map_err(|e| RoboticsImportError::World(RoboticsWorldError::RayBatch(e)))?;
                s.cx = cx;
                s.cy = cy;
                s.validate()
                    .map_err(|e| RoboticsImportError::World(RoboticsWorldError::RayBatch(e)))?;
                s
            }
            MjcfCameraProjection::Fisheye => {
                let explicit_f = match (self.focal, self.sensor_size, self.focal_pixel) {
                    (Some([fx, fy]), Some([sx, sy]), _) if sx > 0.0 && sy > 0.0 => {
                        Some((fx / sx * w, fy / sy * h))
                    }
                    (_, _, Some([fx, fy])) => Some((fx * sx_scale, fy * sy_scale)),
                    _ => None,
                };
                if let Some((fx, fy)) = explicit_f {
                    RayCameraSpec::fisheye_from_intrinsics(width, height, fx, fy, cx, cy, dist)
                        .map_err(|e| RoboticsImportError::World(RoboticsWorldError::RayBatch(e)))?
                } else {
                    let mut s = RayCameraSpec::fisheye_from_fov(width, height, self.fovy_rad, dist)
                        .map_err(|e| RoboticsImportError::World(RoboticsWorldError::RayBatch(e)))?;
                    s.cx = cx;
                    s.cy = cy;
                    s.validate()
                        .map_err(|e| RoboticsImportError::World(RoboticsWorldError::RayBatch(e)))?;
                    s
                }
            }
            MjcfCameraProjection::Perspective => {
                let (fx, fy) = match (self.focal, self.sensor_size, self.focal_pixel) {
                    (Some([fx, fy]), Some([sx, sy]), _) if sx > 0.0 && sy > 0.0 => {
                        (fx / sx * w, fy / sy * h)
                    }
                    (_, _, Some([fx, fy])) => (fx * sx_scale, fy * sy_scale),
                    _ => {
                        let f = 0.5 * h / det::tan(0.5 * self.fovy_rad);
                        (f, f)
                    }
                };
                RayCameraSpec::pinhole_from_intrinsics(width, height, fx, fy, cx, cy, dist)
                    .map_err(|e| RoboticsImportError::World(RoboticsWorldError::RayBatch(e)))?
            }
        };
        Ok(spec)
    }
}

#[derive(Clone, Debug)]
struct SceneLightMeta {
    light: LoweredLight,
    mode: CameraTrackingMode,
    init_world_dir: [f64; 3],
    init_body_offset_world: [f64; 3],
    init_com_offset_world: [f64; 3],
}

/// Honest accounting receipt describing what [`LoadedRoboticsScene::from_imported`]
/// registered and skipped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoboticsSceneLoadReceipt {
    /// Colliding geoms registered into [`RoboticsWorld`].
    pub registered_geoms: usize,
    /// Kinematic `<body mocap="true">` bodies registered into [`RoboticsWorld`].
    pub registered_mocap_bodies: usize,
    /// Visual-only geoms (`contype == 0 && conaffinity == 0`) omitted from collision.
    pub skipped_visual_geoms: usize,
    /// Non-primitive colliding geoms skipped under `skip_unsupported_shapes = true`.
    pub skipped_non_primitive_geoms: usize,
    /// Explicit `<contact><pair>` overrides registered.
    pub registered_pairs: usize,
    /// Explicit `<contact><exclude>` link pairs registered.
    pub registered_excludes: usize,
    /// Bilateral `<equality>` constraints registered.
    pub registered_equalities: usize,
    /// Fixed and spatial `<tendon>`s registered.
    pub registered_tendons: usize,
    /// Lowered actuators available for [`LoadedRoboticsScene::command_from_ctrl`].
    pub lowered_actuators: usize,
    /// Lowered sensors in [`LoadedRoboticsScene::sensor_bank`].
    pub lowered_sensors: usize,
    /// Lowered keyframes retained in [`LoadedRoboticsScene::keyframes`].
    pub lowered_keyframes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DcMotorInputChannel {
    None,
    Voltage,
    Position,
    Velocity,
    Feedforward,
}

#[derive(Clone, Debug)]
enum CompiledSceneActuator {
    Control(ActuatorSpec),
    DcMotor {
        spec: DcMotorSpec,
        input_channel: DcMotorInputChannel,
        damping_poly: [f64; 3],
        ctrl_range: Option<[f64; 2]>,
        force_range: Option<[f64; 2]>,
    },
    BodyAdhesion {
        link: usize,
        gain: f64,
        ctrl_range: Option<[f64; 2]>,
        force_range: Option<[f64; 2]>,
    },
    Unsupported(&'static str),
}

impl CompiledSceneActuator {
    fn act_dim(&self) -> usize {
        match self {
            Self::Control(spec) => spec.act_dim(),
            Self::DcMotor { spec, .. } => spec.slots().num_slots,
            Self::BodyAdhesion { .. } | Self::Unsupported(_) => 0,
        }
    }

    fn initial_state_at(
        &self,
        start_s: f64,
        default_dt_s: f64,
    ) -> Result<SceneActuatorState, RoboticsImportError> {
        match self {
            Self::Control(spec) => {
                if let Some(ch) = spec.delay() {
                    let act = default_control_act_vec(spec);
                    let pre_t = start_s - default_dt_s.max(1.0e-6);
                    let hist = HistoryBuffer::new(*ch, pre_t, &[0.0])?;
                    Ok(SceneActuatorState::Control(
                        spec.initial_state_with_history(start_s, &act, hist)?,
                    ))
                } else {
                    Ok(SceneActuatorState::Control(spec.initial_state()?))
                }
            }
            Self::DcMotor { spec, .. } => Ok(SceneActuatorState::DcMotor(spec.initial_state()?)),
            Self::BodyAdhesion { .. } | Self::Unsupported(_) => Ok(SceneActuatorState::None),
        }
    }

    fn state_from_act_at(
        &self,
        act: &[f64],
        start_s: f64,
        default_dt_s: f64,
    ) -> Result<SceneActuatorState, RoboticsImportError> {
        match self {
            Self::Control(spec) => {
                if let Some(ch) = spec.delay() {
                    let pre_t = start_s - default_dt_s.max(1.0e-6);
                    let hist = HistoryBuffer::new(*ch, pre_t, &[0.0])?;
                    let init_act: Vec<f64> = if spec.act_dim() == 0 {
                        Vec::new()
                    } else {
                        act.to_vec()
                    };
                    Ok(SceneActuatorState::Control(
                        spec.initial_state_with_history(start_s, &init_act, hist)?,
                    ))
                } else if spec.act_dim() == 0 {
                    Ok(SceneActuatorState::Control(spec.initial_state()?))
                } else {
                    Ok(SceneActuatorState::Control(
                        spec.initial_state_with_act(act)?,
                    ))
                }
            }
            Self::DcMotor { spec, .. } => Ok(SceneActuatorState::DcMotor(
                DcMotorState::from_active_slice(spec, act)?,
            )),
            Self::BodyAdhesion { .. } | Self::Unsupported(_) => Ok(SceneActuatorState::None),
        }
    }
}

#[derive(Clone, Debug)]
enum SceneActuatorState {
    Control(ActuatorState),
    DcMotor(DcMotorState),
    None,
}

impl SceneActuatorState {
    fn append_activations(&self, compiled: &CompiledSceneActuator, out: &mut Vec<f64>) {
        match (self, compiled) {
            (Self::Control(st), CompiledSceneActuator::Control(spec)) => {
                out.extend_from_slice(st.act(spec.act_dim()));
            }
            (Self::DcMotor(st), CompiledSceneActuator::DcMotor { .. }) => {
                out.extend_from_slice(st.as_slice());
            }
            _ => {}
        }
    }
}

/// Complete rollback snapshot of a [`LoadedRoboticsScene`], capturing both the
/// underlying [`RoboticsWorldCheckpoint`] and every stateful actuator activation
/// (`Filter`, `FilterExact`, `Integrator`, `Muscle`, `DcMotor`).
#[derive(Clone, Debug)]
pub struct RoboticsSceneCheckpoint {
    world: RoboticsWorldCheckpoint,
    actuator_states: Vec<SceneActuatorState>,
    act_dims: Vec<usize>,
    compiled_actuators: Vec<CompiledSceneActuator>,
    actuator_specs: Vec<MjcfActuator>,
}

impl RoboticsSceneCheckpoint {
    /// Captured physics world checkpoint.
    #[must_use]
    pub const fn world(&self) -> &RoboticsWorldCheckpoint {
        &self.world
    }

    /// Captured simulation clock `[s]`.
    #[must_use]
    pub const fn time_s(&self) -> f64 {
        self.world.time_s()
    }

    /// Packed actuator activation vector captured at this checkpoint.
    #[must_use]
    pub fn activations(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for (st, &dim) in self.actuator_states.iter().zip(self.act_dims.iter()) {
            match st {
                SceneActuatorState::Control(s) => out.extend_from_slice(s.act(dim)),
                SceneActuatorState::DcMotor(s) => out.extend_from_slice(s.as_slice()),
                SceneActuatorState::None => {}
            }
        }
        out
    }
}

pub(crate) struct CompiledSceneTactile {
    pub(crate) offset: usize,
    pub(crate) kind: MbdSensorKind,
    pub(crate) cutoff: Option<f64>,
    pub(crate) owner_link: Option<usize>,
    pub(crate) mocap_body: Option<usize>,
    pub(crate) pose_in_link: Se3,
    pub(crate) sensor: TactileTaxelSensor,
}

struct CompiledTouchGridPlugin {
    plugin_id: usize,
    site_index: usize,
    sensor: TouchGridSensor,
}

struct PrecomputedPluginAdapter<'a> {
    precomputed: &'a [(usize, Vec<f64>)],
    fallback: Option<&'a dyn SensorPlugin>,
}

impl SensorPlugin for PrecomputedPluginAdapter<'_> {
    fn evaluate(
        &self,
        plugin_id: usize,
        model: &ArticulatedModel,
        scene: &MbdSensorScene,
        inputs: &MbdSensorInputs<'_>,
        out: &mut [f64],
    ) -> Result<(), MbdSensorError> {
        if let Some((_, vals)) = self.precomputed.iter().find(|(id, _)| *id == plugin_id) {
            if out.len() != vals.len() {
                return Err(MbdSensorError::LengthMismatch {
                    field: "plugin_sensor",
                    expected: vals.len(),
                    got: out.len(),
                });
            }
            out.copy_from_slice(vals);
            return Ok(());
        }
        match self.fallback {
            Some(cb) => cb.evaluate(plugin_id, model, scene, inputs, out),
            None => Err(MbdSensorError::InvalidParameter {
                what: "missing SensorPlugin evaluator for plugin sensor",
            }),
        }
    }
}

/// Selection mode for automatic actuator `lengthrange` computation (MuJoCo `mjtLRMode`,
/// `engine_lengthrange.c:85-93`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LengthRangeMode {
    /// Do not compute any actuator length ranges.
    None,
    /// Compute length ranges for muscle actuators only (MuJoCo default).
    #[default]
    Muscle,
    /// Compute length ranges for muscle and `General` user actuators.
    MuscleUser,
    /// Compute length ranges for all actuators.
    All,
}

/// Configuration options for [`LoadedRoboticsScene::compute_actuator_lengthrange`]
/// matching MuJoCo `mjLROpt` (`engine_lengthrange.c:1-201`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LengthRangeOptions {
    /// Which actuator classes to process.
    pub mode: LengthRangeMode,
    /// Preserve explicitly authored `lengthrange` (`min < max`) without recomputing.
    pub use_existing: bool,
    /// Copy joint or tendon limits directly when available instead of simulating.
    pub use_limit: bool,
    /// Target norm of generalized acceleration `||M^{-1} qfrc_applied||` `[1/s^2]` (default `20.0`).
    pub accel: f64,
    /// Optional upper norm clamp on `||qfrc_applied||` (`0.0` = unlimited, default `0.0`).
    pub max_force: f64,
    /// Exponential velocity-damping time constant `[s]` (`max(0.01, timeconst)`, default `1.0`).
    pub timeconst: f64,
    /// Scratch simulation time step `[s]` (default `0.01`).
    pub timestep: f64,
    /// Total integration duration per direction `[s]` (default `10.0`).
    pub int_total: f64,
    /// Final stabilization observation window `[s]` at the end of `int_total` (default `2.0`).
    pub interval: f64,
    /// Relative stabilization tolerance `lmax - lmin <= tol_range * (max - min)` (default `0.05`).
    pub tol_range: f64,
}

impl Default for LengthRangeOptions {
    fn default() -> Self {
        Self {
            mode: LengthRangeMode::Muscle,
            use_existing: true,
            use_limit: false,
            accel: 20.0,
            max_force: 0.0,
            timeconst: 1.0,
            timestep: 0.01,
            int_total: 10.0,
            interval: 2.0,
            tol_range: 0.05,
        }
    }
}

/// Origin of the length range returned by [`LoadedRoboticsScene::compute_actuator_lengthrange`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LengthRangeSource {
    /// Actuator was skipped according to [`LengthRangeOptions::mode`].
    SkippedByMode,
    /// Kept explicitly authored `lengthrange` (`use_existing = true`).
    Existing,
    /// Copied directly from bounded joint limits (`use_limit = true`).
    JointLimit,
    /// Copied directly from bounded tendon limits (`use_limit = true`).
    TendonLimit,
    /// Determined via contact-free, gravity-free damped simulation (`evalAct`).
    Simulated,
}

/// Receipt returned by [`LoadedRoboticsScene::compute_actuator_lengthrange`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LengthRangeReceipt {
    /// Actuator index in `0..scene.actuators.len()`.
    pub actuator_index: usize,
    /// How the range was obtained.
    pub source: LengthRangeSource,
    /// Resulting `[min, max]` actuator length range.
    pub range: [f64; 2],
    /// Observed `[lmin, lmax]` window on the negative (`side = 0`) sweep.
    pub eval_min_window: [f64; 2],
    /// Observed `[lmin, lmax]` window on the positive (`side = 1`) sweep.
    pub eval_max_window: [f64; 2],
    /// `true` iff the range is valid (`max > min`) and both sweeps stabilized within `tol_range`.
    pub converged: bool,
}

/// Summary receipt returned by [`LoadedRoboticsScene::recompile_from_mjcf_str`] and
/// [`LoadedRoboticsScene::recompile_from_mjcf_doc`] (`R1` live transactional hot-reload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneRecompileReceipt {
    /// Structured reload outcome (`Ok`, `Failed`, or `RestartRequired`).
    pub status: ReloadStatus,
    /// True when the MuJoCo `f52d614` untouched-at-`t == 0` guard adopted the new document's
    /// initial `qpos0` rather than preserving stale zeros.
    pub untouched_t0_adopted: bool,
    /// Number of surviving named joints whose `(qpos, qvel)` migrated cleanly.
    pub joints_migrated: usize,
    /// Number of joints reset to their new `qpos0` (newly added or changed joint kind).
    pub joints_reset: usize,
    /// Number of surviving named actuators whose `(ctrl, act)` migrated cleanly.
    pub actuators_migrated: usize,
    /// Number of surviving named mocap bodies whose poses migrated cleanly.
    pub mocaps_migrated: usize,
    /// Number of surviving named equality constraints whose `active` flag migrated cleanly.
    pub equalities_migrated: usize,
    /// Number of surviving named tendons whose plastic offsets migrated cleanly.
    pub tendons_migrated: usize,
}

/// Live robotics simulation scene loaded directly from MJCF or URDF.
pub struct LoadedRoboticsScene {
    /// Live multi-body physics world with collision geoms, equalities, and tendons.
    pub world: RoboticsWorld,
    /// Default substep duration `[s]` from MJCF `<option timestep=.../>` (default `0.002`).
    pub default_dt_s: f64,
    /// Lowered `fs-mbd` sensor bindings and companion [`fs_mbd::sensors::SensorScene`].
    pub sensor_bank: LoweredSensorBank,
    /// Raw parsed MJCF sensor specifications aligned 1:1 with [`Self::sensor_bank`].
    pub sensor_specs: Vec<MjcfSensor>,
    /// Lowered actuator transmissions and validated clamp ranges.
    pub actuators: Vec<LoweredActuator>,
    /// Raw parsed MJCF actuator specifications aligned 1:1 with [`Self::actuators`].
    pub actuator_specs: Vec<MjcfActuator>,
    /// Validated keyframes lowered from MJCF `<keyframe>`.
    pub keyframes: Vec<LoweredKeyframe>,
    /// Parsed `<custom>` numeric, text, and tuple metadata from MJCF.
    pub custom: fs_io::mjcf::MjcfCustom,
    /// Lookup from MJCF geom name -> `RoboticsWorld` geom ID (colliding geoms only).
    pub geom_id_by_name: BTreeMap<String, usize>,
    /// Lookup from MJCF/URDF site name -> `sensor_bank.scene.sites` index.
    pub site_index_by_name: BTreeMap<String, usize>,
    /// Lookup from MJCF camera name -> `sensor_bank.scene.cameras` index.
    pub camera_index_by_name: BTreeMap<String, usize>,
    /// Lookup from surviving link name -> `ArticulatedModel` link index.
    pub link_index_by_name: BTreeMap<String, usize>,
    /// Lookup from welded child body name -> surviving `ArticulatedModel` link index.
    pub welded_link_by_name: BTreeMap<String, usize>,
    /// Lookup from source joint name -> `ArticulatedModel` link index.
    pub joint_link_by_name: BTreeMap<String, usize>,
    /// Lookup from MJCF `<body mocap="true">` name -> `RoboticsWorld` mocap body index.
    pub mocap_index_by_name: BTreeMap<String, usize>,
    /// Upstream MJCF/URDF import and quarantine receipt.
    pub import_receipt: RobotImportReceipt,
    /// Scene materialization receipt.
    pub load_receipt: RoboticsSceneLoadReceipt,
    compiled_tendons: Vec<CompiledTendon>,
    tendon_ws: Vec<TendonWorkspace>,
    art_ws: ArticulatedWorkspace,
    compiled_actuators: Vec<CompiledSceneActuator>,
    actuator_states: Vec<SceneActuatorState>,
    actuator_length_ranges: Vec<[f64; 2]>,
    last_ctrl: Vec<f64>,
    initial_qpos: Vec<f64>,
    tendon_names: Vec<Option<String>>,
    equality_names: Vec<Option<String>>,
    compiled_touch_grids: Vec<CompiledTouchGridPlugin>,
    mocap_sensor_sites: Vec<(usize, usize, Se3)>,
    mocap_sensor_geoms: Vec<(usize, usize, Se3)>,
    mocap_sensor_cameras: Vec<(usize, usize, Se3)>,
    sensor_geom_to_world_geom: Vec<Option<usize>>,
    site_to_mocap_body: Vec<Option<usize>>,
    welded_frame_by_name: BTreeMap<String, (usize, Se3)>,
    aligned_free_body_iframes: BTreeMap<String, Se3>,
    source_mjcf: Option<MjcfDocument>,
    bundled_assets: Vec<MjzBundleAsset>,
    initial_link_inertias: Vec<SpatialInertia>,
    camera_meta: Vec<SceneCameraMeta>,
    light_meta: Vec<SceneLightMeta>,
    materials: BTreeMap<String, MjcfMaterialAsset>,
    textures: BTreeMap<String, MjcfTextureAsset>,
    geom_rgba: Vec<[f64; 4]>,
    geom_material: Vec<Option<String>>,
    skins: Vec<SkinAsset>,
    compiled_tactile_sensors: Vec<CompiledSceneTactile>,
    tactile_scratch: TactileScratch,
    tactile_arena: Option<fs_alloc::ArenaPool>,
    drivetrain_export_meta: Vec<Option<DrivetrainExportMeta>>,
    differential_drivetrain_export_meta: Vec<Option<DifferentialDrivetrainExportMeta>>,
    shared_dc_bus_export_preset: Option<String>,
}

#[derive(Clone, Debug)]
struct DrivetrainExportMeta {
    custom_name: String,
    preset_name: String,
    base_spec: DrivetrainSpec,
}

#[derive(Clone, Debug)]
struct DifferentialDrivetrainExportMeta {
    custom_name: String,
    preset_name: String,
}

fn sample_procedural_texture(
    tex: &MjcfTextureAsset,
    local_p: [f64; 3],
    normal_w: [f64; 3],
    texrepeat: [f64; 2],
) -> [f64; 3] {
    let c1 = tex.rgb1.unwrap_or([0.8, 0.8, 0.8]);
    let c2 = tex.rgb2.unwrap_or([0.2, 0.2, 0.2]);
    let ax = normal_w[0].abs();
    let ay = normal_w[1].abs();
    let az = normal_w[2].abs();
    let (u_raw, v_raw) = if az >= ax && az >= ay {
        (local_p[0], local_p[1])
    } else if ay >= ax {
        (local_p[0], local_p[2])
    } else {
        (local_p[1], local_p[2])
    };
    let rx = if texrepeat[0].is_finite() && texrepeat[0] > 0.0 {
        texrepeat[0]
    } else {
        1.0
    };
    let ry = if texrepeat[1].is_finite() && texrepeat[1] > 0.0 {
        texrepeat[1]
    } else {
        1.0
    };
    let u = u_raw * rx;
    let v = v_raw * ry;
    match tex.builtin.as_deref() {
        Some("checker") => {
            let parity = (u.floor() as i64).wrapping_add(v.floor() as i64) & 1;
            if parity == 0 { c1 } else { c2 }
        }
        Some("gradient") => {
            let t = (v - v.floor()).clamp(0.0, 1.0);
            [
                c1[0] + (c2[0] - c1[0]) * t,
                c1[1] + (c2[1] - c1[1]) * t,
                c1[2] + (c2[2] - c1[2]) * t,
            ]
        }
        Some("flat") => c1,
        _ => [1.0, 1.0, 1.0],
    }
}

fn philox_gaussian_pair(seed: u64, frame: u64, pixel: u32, channel_tag: u32) -> (f64, f64) {
    let key = [seed as u32, (seed >> 32) as u32];
    let ctr = [pixel, channel_tag, frame as u32, (frame >> 32) as u32];
    let words = crate::batch::rng::philox4x32_10(ctr, key);
    // Map two 32-bit uniform words into open interval (0, 1) for Box–Muller.
    let u1 = ((f64::from(words[0]) + 0.5) / 4_294_967_296.0).clamp(1.0e-12, 1.0 - 1.0e-12);
    let u2 = (f64::from(words[1]) + 0.5) / 4_294_967_296.0;
    let r = (-2.0 * det::ln(u1)).sqrt();
    let theta = 2.0 * core::f64::consts::PI * u2;
    (r * det::cos(theta), r * det::sin(theta))
}

fn transmission_base_stiffness(t: &TransmissionKind) -> f64 {
    match t {
        TransmissionKind::HarmonicDrive { compliance, .. }
        | TransmissionKind::PlanetaryQdd { compliance, .. }
        | TransmissionKind::CycloidalDrive { compliance, .. } => compliance.base_stiffness(),
        TransmissionKind::RollerOrBallScrew {
            axial_stiffness_n_per_m,
            ..
        } => *axial_stiffness_n_per_m,
        TransmissionKind::SeriesElasticTendon {
            spring_stiffness, ..
        } => *spring_stiffness,
    }
}

fn format_drivetrain_custom_data(meta: &DrivetrainExportMeta, live: &DrivetrainSpec) -> String {
    let mut out = meta.preset_name.clone();
    let base = &meta.base_spec;
    if base.friction.coulomb_nm > 0.0 {
        let f_ratio = live.friction.coulomb_nm / base.friction.coulomb_nm;
        if (f_ratio - 1.0).abs() > 1.0e-12 {
            out.push_str(&format!(" fric={f_ratio}"));
        }
    }
    let s_base = transmission_base_stiffness(&base.transmission);
    if s_base > 0.0 {
        let s_ratio = transmission_base_stiffness(&live.transmission) / s_base;
        if (s_ratio - 1.0).abs() > 1.0e-12 {
            out.push_str(&format!(" stiff={s_ratio}"));
        }
    }
    if (live.motor.bus_voltage_v - base.motor.bus_voltage_v).abs() > 1.0e-12 {
        out.push_str(&format!(" vbus={}", live.motor.bus_voltage_v));
    }
    if (live.motor.torque_constant_nm_per_a - base.motor.torque_constant_nm_per_a).abs() > 1.0e-12 {
        out.push_str(&format!(" kt={}", live.motor.torque_constant_nm_per_a));
    }
    if (live.motor.max_field_weakening_current_a - base.motor.max_field_weakening_current_a).abs()
        > 1.0e-12
    {
        out.push_str(&format!(" fw={}", live.motor.max_field_weakening_current_a));
    }
    if (live.motor.d_inductance_h - base.motor.d_inductance_h).abs() > 1.0e-15 {
        out.push_str(&format!(" ld={}", live.motor.d_inductance_h));
    }
    if (live.holding_brake_torque_nm - base.holding_brake_torque_nm).abs() > 1.0e-12 {
        out.push_str(&format!(" brake={}", live.holding_brake_torque_nm));
    }
    if (live.motor.magnet_alpha_per_k - base.motor.magnet_alpha_per_k).abs() > 1.0e-12 {
        out.push_str(&format!(" mag={}", live.motor.magnet_alpha_per_k));
    }
    if live.motor_encoder_bits != base.motor_encoder_bits
        || live.output_encoder_bits != base.output_encoder_bits
    {
        if live.motor_encoder_bits == live.output_encoder_bits {
            out.push_str(&format!(" enc={}", live.motor_encoder_bits));
        } else {
            out.push_str(&format!(
                " enc={},{}",
                live.motor_encoder_bits, live.output_encoder_bits
            ));
        }
    }
    out
}

fn se3_to_flat7(pose: Se3) -> [f64; 7] {
    let t = pose.translation();
    let q = *pose.rotation().as_quat();
    [t.x, t.y, t.z, q.w, q.x, q.y, q.z]
}

fn flat7_to_se3(pose: [f64; 7]) -> Result<Se3, RoboticsImportError> {
    if !pose.iter().all(|v| v.is_finite()) {
        return Err(RoboticsImportError::InvalidParameter {
            field: "pose",
            detail: "pose translation and quaternion components must be finite".to_owned(),
        });
    }
    let [px, py, pz, qw, qx, qy, qz] = pose;
    let peak = qw.abs().max(qx.abs()).max(qy.abs()).max(qz.abs());
    if peak <= 1.0e-15 {
        return Err(RoboticsImportError::InvalidParameter {
            field: "pose",
            detail: "pose quaternion must have positive norm".to_owned(),
        });
    }
    let sw = qw / peak;
    let sx = qx / peak;
    let sy = qy / peak;
    let sz = qz / peak;
    let inv = 1.0 / det::sqrt(sw * sw + sx * sx + sy * sy + sz * sz);
    let rot = So3::try_from_quat(Quat {
        w: sw * inv,
        x: sx * inv,
        y: sy * inv,
        z: sz * inv,
    })
    .map_err(|e| RoboticsImportError::InvalidParameter {
        field: "pose",
        detail: e.to_string(),
    })?;
    Se3::from_parts(rot, Vec3::new(px, py, pz)).map_err(|e| RoboticsImportError::InvalidParameter {
        field: "pose",
        detail: e.to_string(),
    })
}

impl LoadedRoboticsScene {
    /// Parse and load an MJCF XML string with default import and runtime options.
    pub fn from_mjcf_default(xml: &str) -> Result<Self, RoboticsImportError> {
        Self::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
    }

    /// Parse and load a URDF XML string with default import and runtime options.
    pub fn from_urdf_default(xml: &str) -> Result<Self, RoboticsImportError> {
        Self::from_urdf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
    }

    /// Unpack and load a pure-Rust `STORED` `.mjz` robotics bundle with default limits and options.
    pub fn from_mjz_bytes_default(
        archive_bytes: &[u8],
        archive_stem: Option<&str>,
    ) -> Result<Self, RoboticsImportError> {
        Self::from_mjz_bytes(
            archive_bytes,
            archive_stem,
            ZipReadLimits::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
    }

    /// Parse and load an MJCF XML string directly into a live [`LoadedRoboticsScene`].
    ///
    /// Inline `<mesh name="..." vertex="..." face="..."/>` assets automatically construct
    /// MuJoCo-aligned [`ConvexHull`] colliders (honoring `scale`, `refpos`, `refquat`, and
    /// `maxhullvert`) when not overridden by `load_opts.mesh_geoms` / `load_opts.hull_geoms`.
    pub fn from_mjcf_str(
        xml: &str,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        Self::from_mjcf_with_assets(
            xml,
            "",
            &BTreeMap::new(),
            &BTreeMap::new(),
            &MjcfParseOptions::default(),
            import_opts,
            load_opts,
        )
    }

    /// Parse and load an MJCF XML string together with deterministic in-memory `<include>`
    /// XML files (`virtual_xml_files`) and binary `.stl`/`.obj`/`.ply` mesh assets
    /// (`binary_assets`), with zero hidden filesystem reads.
    ///
    /// Every referenced `<mesh file="..."/>` found in `binary_assets` is decoded into raw
    /// vertices/triangles before lowering (so `inertiafromgeom` computes exact mesh mass
    /// and inertia) and compiled into a MuJoCo-aligned [`ConvexHull`] collider in
    /// `RoboticsImportOptions::hull_geoms` (honoring `scale`, `refpos`, `refquat`, and
    /// `maxhullvert`).
    pub fn from_mjcf_with_assets(
        xml: &str,
        entry_dir: &str,
        virtual_xml_files: &BTreeMap<String, String>,
        binary_assets: &BTreeMap<String, Vec<u8>>,
        parse_opts: &MjcfParseOptions,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let (imported, eff_load, source_doc, bundled_assets) = parse_and_lower_mjcf_with_source(
            xml,
            entry_dir,
            virtual_xml_files,
            binary_assets,
            parse_opts,
            import_opts,
            load_opts,
        )?;
        let mut scene = Self::from_imported(&imported, &eff_load)?;
        if source_doc.equalities.len() == scene.world.equality_count() {
            scene.equality_names = source_doc
                .equalities
                .iter()
                .map(|eq| eq.name.clone())
                .collect();
        }
        scene.source_mjcf = Some(source_doc);
        scene.bundled_assets = bundled_assets;
        Ok(scene)
    }

    /// Parse and load an MJCF XML string with virtual/binary assets backed by a persistent
    /// [`CompiledAssetCache`] (`Q4`: MuJoCo `4421b70` / `8563410`), skipping convex-hull builds
    /// for visual-only meshes (`need_hull = false`) and reusing compiled aligned/hull geometry
    /// across hot-reloads and batched scene spawns.
    pub fn from_mjcf_with_compiled_cache(
        xml: &str,
        entry_dir: &str,
        virtual_xml_files: &BTreeMap<String, String>,
        binary_assets: &BTreeMap<String, Vec<u8>>,
        parse_opts: &MjcfParseOptions,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
        compiled_cache: &mut CompiledAssetCache,
    ) -> Result<Self, RoboticsImportError> {
        let (imported, eff_load, source_doc, bundled_assets) =
            parse_and_lower_mjcf_with_source_and_cache(
                xml,
                entry_dir,
                virtual_xml_files,
                binary_assets,
                parse_opts,
                import_opts,
                load_opts,
                Some(compiled_cache),
            )?;
        let mut scene = Self::from_imported(&imported, &eff_load)?;
        if source_doc.equalities.len() == scene.world.equality_count() {
            scene.equality_names = source_doc
                .equalities
                .iter()
                .map(|eq| eq.name.clone())
                .collect();
        }
        scene.source_mjcf = Some(source_doc);
        scene.bundled_assets = bundled_assets;
        Ok(scene)
    }

    /// Convenience wrapper around [`Self::from_mjcf_with_assets`] using default parse,
    /// import, and load options (used by `fs-runtime-wasm` `WasmAssetStore`, `R4`).
    pub fn from_mjcf_with_virtual_assets(
        xml: &str,
        entry_dir: &str,
        virtual_xml_files: &BTreeMap<String, String>,
        binary_assets: &BTreeMap<String, Vec<u8>>,
    ) -> Result<Self, RoboticsImportError> {
        Self::from_mjcf_with_assets(
            xml,
            entry_dir,
            virtual_xml_files,
            binary_assets,
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
    }

    /// Lower and load a pre-parsed / programmatically edited [`MjcfDocument`] (e.g. from
    /// [`SpecEditSession`]) into a live [`LoadedRoboticsScene`] (`R1`).
    pub fn from_mjcf_doc(
        doc: &MjcfDocument,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let (imported, eff_load, source_doc, bundled_assets) = lower_mjcf_doc_with_source(
            doc.clone(),
            "",
            &BTreeMap::new(),
            import_opts,
            load_opts,
        )?;
        let mut scene = Self::from_imported(&imported, &eff_load)?;
        if source_doc.equalities.len() == scene.world.equality_count() {
            scene.equality_names = source_doc
                .equalities
                .iter()
                .map(|eq| eq.name.clone())
                .collect();
        }
        scene.source_mjcf = Some(source_doc);
        scene.bundled_assets = bundled_assets;
        Ok(scene)
    }

    #[cfg(feature = "robotics-flex")]
    pub(crate) fn attach_source_mjcf(
        &mut self,
        source_doc: MjcfDocument,
        bundled_assets: Vec<MjzBundleAsset>,
    ) {
        self.source_mjcf = Some(source_doc);
        self.bundled_assets = bundled_assets;
    }

    /// Unpack a pure-Rust `STORED` `.mjz` robotics bundle directly into a live
    /// [`LoadedRoboticsScene`] with zero filesystem I/O.
    ///
    /// Uses [`fs_io::asset_cache::unpack_stored_zip`] (zip-slip, duplicate, CRC-32, and
    /// size/count hardened) + MuJoCo's 4-candidate [`fs_io::asset_cache::resolve_mjz_entry_xml`]
    /// probe, automatically wires all UTF-8 `.xml` archive members into `<include>` virtual
    /// files, and decodes referenced `.stl`/`.obj`/`.ply` meshes for both exact mesh inertia
    /// inference and GJK/EPA + MultiCCD convex-hull collision.
    pub fn from_mjz_bytes(
        archive_bytes: &[u8],
        archive_stem: Option<&str>,
        zip_limits: ZipReadLimits,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let (imported, eff_load, source_doc, bundled_assets) = parse_and_lower_mjz_with_source(
            archive_bytes,
            archive_stem,
            zip_limits,
            import_opts,
            load_opts,
        )?;
        let mut scene = Self::from_imported(&imported, &eff_load)?;
        if source_doc.equalities.len() == scene.world.equality_count() {
            scene.equality_names = source_doc
                .equalities
                .iter()
                .map(|eq| eq.name.clone())
                .collect();
        }
        scene.source_mjcf = Some(source_doc);
        scene.bundled_assets = bundled_assets;
        Ok(scene)
    }

    /// Parse and load a URDF XML string directly into a live [`LoadedRoboticsScene`].
    pub fn from_urdf_str(
        xml: &str,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let imported = import_urdf_str(xml, &UrdfParseOptions::default(), import_opts)?;
        Self::from_imported(&imported, load_opts)
    }

    /// Materialize an [`ImportedRobotModel`] into a live [`LoadedRoboticsScene`].
    #[allow(clippy::too_many_lines)]
    pub fn from_imported(
        imported: &ImportedRobotModel,
        opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let mut config = if opts.apply_mjcf_options {
            apply_mjcf_option_to_config(
                &imported.option,
                opts.base_config,
                opts.non_associated_primal_normal,
            )?
        } else {
            opts.base_config
        };
        config.enforce_actuator_velocity_limits = opts.enforce_actuator_velocity_limits;
        let default_dt_s = if imported.option.timestep_s.is_finite()
            && imported.option.timestep_s > 0.0
        {
            imported.option.timestep_s
        } else {
            return Err(RoboticsImportError::InvalidParameter {
                field: "option.timestep",
                detail: format!("must be finite and > 0, got {}", imported.option.timestep_s),
            });
        };

        let keyframes = imported.lower_keyframes()?;
        let initial_kf = if let Some(ref kf_name) = opts.initial_keyframe {
            let kf = keyframes
                .iter()
                .find(|k| k.name.as_deref() == Some(kf_name.as_str()))
                .ok_or_else(|| RoboticsImportError::UnknownKeyframe(kf_name.clone()))?;
            Some(kf.clone())
        } else {
            None
        };
        let (qpos0, qvel0) = if let Some(ref kf) = initial_kf {
            (kf.qpos.clone(), kf.qvel.clone())
        } else {
            (
                admissible_neutral_qpos(&imported.model),
                vec![0.0_f64; imported.model.dof_count()],
            )
        };

        let active_mjcf_opt = if opts.apply_mjcf_options {
            Some(&imported.option)
        } else {
            None
        };
        let override_contacts = active_mjcf_opt.is_some_and(|o| {
            o.flags
                .get("override")
                .is_some_and(|f| f.eq_ignore_ascii_case("enable"))
        });
        let disable_constraints = active_mjcf_opt.is_some_and(|o| {
            o.flags
                .get("constraint")
                .is_some_and(|f| f.eq_ignore_ascii_case("disable"))
        });
        let disable_contacts = disable_constraints
            || active_mjcf_opt.is_some_and(|o| {
                o.flags
                    .get("contact")
                    .is_some_and(|f| f.eq_ignore_ascii_case("disable"))
            });
        let disable_clampctrl = active_mjcf_opt.is_some_and(|o| {
            o.flags
                .get("clampctrl")
                .is_some_and(|f| f.eq_ignore_ascii_case("disable"))
        });
        let ov_margin = if override_contacts {
            if let Some(m) = active_mjcf_opt.and_then(|o| o.o_margin) {
                if !(m.is_finite() && m >= 0.0) {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "option.o_margin",
                        detail: format!("must be finite and >= 0, got {m}"),
                    });
                }
                Some(m)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(m) = ov_margin {
            config.contact_margin_override_m = Some(m);
        }

        let model = Arc::new(imported.model.clone());
        let mut world = RoboticsWorld::new(Arc::clone(&model), qpos0, qvel0, config)?;
        let mut load_receipt = RoboticsSceneLoadReceipt::default();
        let mut geom_id_by_name = BTreeMap::new();
        let mut geom_rgba = Vec::new();
        let mut geom_material: Vec<Option<String>> = Vec::new();
        let mut mocap_index_by_name = BTreeMap::new();
        for mb in &imported.mocap_bodies {
            let mid = world.add_mocap_body(mb.initial_pose)?;
            mocap_index_by_name.insert(mb.name.clone(), mid);
            load_receipt.registered_mocap_bodies += 1;
        }
        let ov_friction = if override_contacts {
            active_mjcf_opt.and_then(|o| o.o_friction)
        } else {
            None
        };
        let ov_solref = if override_contacts {
            active_mjcf_opt.and_then(|o| o.o_solref).map(|o_sr| match o_sr {
                MjcfSolRef::TimeConstDampRatio {
                    timeconst_s,
                    dampratio,
                } => SolverRef::Standard {
                    timeconst_s,
                    dampratio,
                },
                MjcfSolRef::DirectStiffnessDamping { stiffness, damping } => SolverRef::Direct {
                    stiffness,
                    damping,
                },
            })
        } else {
            None
        };
        let ov_solimp = if override_contacts {
            active_mjcf_opt
                .and_then(|o| o.o_solimp)
                .map(|o_si| {
                    SolverImp::from_mj_array(o_si).map_err(|e| {
                        RoboticsImportError::InvalidParameter {
                            field: "option.o_solimp",
                            detail: format!("{e}"),
                        }
                    })
                })
                .transpose()?
        } else {
            None
        };

        // MuJoCo geoms with `contype="0" conaffinity="0"` are marked `is_visual`, yet may
        // still participate in explicit `<contact><pair>` overrides (which bypass bitmasks).
        let pair_referenced_geoms: std::collections::BTreeSet<&str> = if disable_contacts {
            std::collections::BTreeSet::new()
        } else {
            imported
                .contact_pairs
                .iter()
                .flat_map(|p| [p.geom1.as_str(), p.geom2.as_str()])
                .collect()
        };

        let mut world_gid_by_imported_idx: Vec<Option<usize>> = vec![None; imported.geoms.len()];
        for (idx, g) in imported.geoms.iter().enumerate() {
            if g.fluid_shape_ellipsoid
                && let Some(link_idx) = g.link_index
                && let Some(semiaxes_m) = lowered_shape_fluid_semiaxes(&g.shape, opts)
            {
                let fg = EllipsoidFluidGeom::new(
                    link_idx,
                    g.pose_in_link,
                    semiaxes_m,
                    EllipsoidFluidCoeffs::from_mujoco_array(g.fluid_coef),
                )
                .map_err(RoboticsWorldError::Fluid)?;
                world.add_ellipsoid_fluid_geom(fg)?;
            }
            let referenced_by_pair = g
                .name
                .as_deref()
                .is_some_and(|n| pair_referenced_geoms.contains(n));
            if g.is_visual && !referenced_by_pair {
                load_receipt.skipped_visual_geoms += 1;
                continue;
            }
            let label = g
                .name
                .clone()
                .unwrap_or_else(|| format!("geom_{idx}"));
            let Some(shape) = convert_shape(&label, &g.shape, opts)? else {
                load_receipt.skipped_non_primitive_geoms += 1;
                continue;
            };
            let condim = convert_condim(g.condim)?;
            let fric = ov_friction.unwrap_or_else(|| g.friction.to_si());
            let solref = ov_solref.unwrap_or(convert_compliance(g.compliance)?);
            let solimp = ov_solimp.unwrap_or(convert_impedance(g.impedance)?);
            let margin_m = g.margin_m;

            let mut wg = WorldGeom::new(g.link_index, g.pose_in_link, shape, fric[0])
                .with_condim(condim)
                .with_friction_tuple(fric)
                .with_priority(g.priority)
                .with_solmix(g.solmix)
                .with_margin_m(margin_m)
                .with_gap_m(g.gap_m)
                .with_adhesion_n(g.adhesion_n)
                .with_solref(solref)
                .with_solimp(solimp)
                .with_surface_velocity(GeomSurfaceVelocity {
                    linear_local: [g.surface_vel[0], g.surface_vel[1], g.surface_vel[2]],
                    angular_local: [g.surface_vel[3], g.surface_vel[4], g.surface_vel[5]],
                });
            if let Some(mid) = g.mocap_body {
                wg = wg.with_mocap_body(mid);
            }
            if disable_contacts {
                wg.contype = 0;
                wg.conaffinity = 0;
            } else {
                wg.contype = g.contype;
                wg.conaffinity = g.conaffinity;
            }

            let gid = world.add_geom(wg)?;
            world_gid_by_imported_idx[idx] = Some(gid);
            let rgba = g
                .rgba
                .or_else(|| {
                    g.material
                        .as_deref()
                        .and_then(|m| imported.materials.get(m).map(|mat| mat.rgba))
                })
                .unwrap_or([0.7, 0.7, 0.7, 1.0]);
            if geom_rgba.len() <= gid {
                geom_rgba.resize(gid + 1, [0.7, 0.7, 0.7, 1.0]);
            }
            geom_rgba[gid] = rgba;
            if geom_material.len() <= gid {
                geom_material.resize(gid + 1, None);
            }
            geom_material[gid] = g.material.clone();
            load_receipt.registered_geoms += 1;
            if let Some(ref name) = g.name {
                geom_id_by_name.insert(name.clone(), gid);
            }
        }

        if !disable_contacts {
            for pair in &imported.contact_pairs {
                let Some(&gid1) = geom_id_by_name.get(&pair.geom1) else {
                    return Err(RoboticsImportError::UnresolvedContactReference {
                        context: "pair",
                        name: pair.geom1.clone(),
                    });
                };
                let Some(&gid2) = geom_id_by_name.get(&pair.geom2) else {
                    return Err(RoboticsImportError::UnresolvedContactReference {
                        context: "pair",
                        name: pair.geom2.clone(),
                    });
                };
                let ov = ContactPairOverride {
                    condim: convert_condim(pair.condim)?,
                    friction: ov_friction.unwrap_or_else(|| pair.friction.to_si()),
                    solref: ov_solref.unwrap_or(convert_compliance(pair.compliance)?),
                    solref_friction: pair
                        .friction_compliance
                        .map(convert_compliance)
                        .transpose()?,
                    solimp: ov_solimp.unwrap_or(convert_impedance(pair.impedance)?),
                    margin_m: pair.margin_m,
                    gap_m: pair.gap_m,
                    adhesion_n: pair.adhesion_n,
                };
                world.add_pair_override(gid1, gid2, ov)?;
                load_receipt.registered_pairs += 1;
            }
        }

        for (b1, b2) in &imported.contact_excludes {
            enum ExcludeBody {
                World,
                Link(usize),
                Mocap(usize),
            }
            let resolve_body = |name: &str| -> Result<ExcludeBody, RoboticsImportError> {
                if name == "world" {
                    return Ok(ExcludeBody::World);
                }
                if let Some(&li) = imported.link_index_by_name.get(name) {
                    return Ok(ExcludeBody::Link(li));
                }
                if let Some(&(li, _)) = imported.welded_frame_map.get(name) {
                    return Ok(ExcludeBody::Link(li));
                }
                if let Some(&mid) = mocap_index_by_name.get(name) {
                    return Ok(ExcludeBody::Mocap(mid));
                }
                Err(RoboticsImportError::UnresolvedContactReference {
                    context: "exclude",
                    name: name.to_owned(),
                })
            };
            match (resolve_body(b1)?, resolve_body(b2)?) {
                (ExcludeBody::Link(l1), ExcludeBody::Link(l2)) => {
                    world.exclude_link_pair(l1, l2);
                    load_receipt.registered_excludes += 1;
                }
                (ExcludeBody::Mocap(mid), ExcludeBody::Link(li))
                | (ExcludeBody::Link(li), ExcludeBody::Mocap(mid)) => {
                    world.exclude_mocap_link_pair(mid, li);
                    load_receipt.registered_excludes += 1;
                }
                _ => {}
            }
        }

        for (li, jcp) in imported.joint_constraint_params.iter().enumerate() {
            if jcp.limit_compliance.is_some() || jcp.limit_impedance.is_some() {
                world.set_joint_limit_impedance(
                    li,
                    ConstraintImpedance {
                        solref: jcp.limit_compliance.map(convert_compliance).transpose()?,
                        solimp: jcp.limit_impedance.map(convert_impedance).transpose()?,
                    },
                )?;
            }
            if jcp.friction_compliance.is_some() || jcp.friction_impedance.is_some() {
                world.set_joint_friction_impedance(
                    li,
                    ConstraintImpedance {
                        solref: jcp
                            .friction_compliance
                            .map(convert_compliance)
                            .transpose()?,
                        solimp: jcp.friction_impedance.map(convert_impedance).transpose()?,
                    },
                )?;
            }
            if let Some(range) = jcp.actuator_frc_range {
                world.set_joint_actuator_frc_range(li, Some(range))?;
            }
        }

        for (eq_idx, (eq, &active)) in imported
            .equalities
            .constraints()
            .iter()
            .zip(imported.equalities.eq_active().iter())
            .enumerate()
        {
            let idx = world.add_equality(eq.clone())?;
            if let Some(ep) = imported.equality_params.get(eq_idx) {
                world.set_equality_impedance(
                    idx,
                    ConstraintImpedance {
                        solref: Some(convert_compliance(ep.compliance)?),
                        solimp: Some(convert_impedance(ep.impedance)?),
                    },
                )?;
            }
            if !active {
                world.set_equality_active(idx, false)?;
            }
            load_receipt.registered_equalities += 1;
        }
        for binding in &imported.mocap_equality_bindings {
            world.bind_equality_to_mocap(
                binding.equality_index,
                binding.mocap_index,
                binding.local_anchor,
                binding.local_rel_rot,
            )?;
        }

        let tendon_specs = imported.lower_tendons()?;
        let mut compiled_tendons = Vec::with_capacity(tendon_specs.len());
        let mut tendon_ws = Vec::with_capacity(tendon_specs.len());
        for (ti, spec) in tendon_specs.into_iter().enumerate() {
            let wrap_count = match &spec.kind {
                TendonKind::Fixed { .. } => 0,
                TendonKind::Spatial { path } => path
                    .iter()
                    .filter(|item| matches!(item, SpatialPathItem::Geom { .. }))
                    .count(),
            };
            let compiled = CompiledTendon::compile(&model, spec.clone())?;
            tendon_ws.push(TendonWorkspace::for_model(&model, wrap_count.max(8)));
            compiled_tendons.push(compiled);
            let tidx = world.add_tendon(spec)?;
            if let Some(raw_t) = imported.tendons.get(ti) {
                if raw_t.solref_limit.is_some()
                    || raw_t.solimp_limit.is_some()
                    || raw_t.margin > 0.0
                {
                    world.set_tendon_limit_params(
                        tidx,
                        ConstraintImpedance {
                            solref: raw_t
                                .solref_limit
                                .map(|sr| convert_mjcf_solref("tendon.solreflimit", sr))
                                .transpose()?,
                            solimp: raw_t
                                .solimp_limit
                                .map(|si| convert_mjcf_solimp("tendon.solimplimit", si))
                                .transpose()?,
                        },
                        raw_t.margin,
                    )?;
                }
                if raw_t.solref_friction.is_some() || raw_t.solimp_friction.is_some() {
                    world.set_tendon_friction_impedance(
                        tidx,
                        ConstraintImpedance {
                            solref: raw_t
                                .solref_friction
                                .map(|sr| convert_mjcf_solref("tendon.solreffriction", sr))
                                .transpose()?,
                            solimp: raw_t
                                .solimp_friction
                                .map(|si| convert_mjcf_solimp("tendon.solimpfriction", si))
                                .transpose()?,
                        },
                    )?;
                }
            }
            load_receipt.registered_tendons += 1;
        }

        let mut actuators = imported.lower_actuators()?;
        if disable_clampctrl {
            for act in &mut actuators {
                act.ctrl_range = None;
            }
        }
        let mut sensor_bank = imported.lower_sensors()?;
        for binding in &mut sensor_bank.bindings {
            if let MbdSensorKind::Contact(ref mut cfg) = binding.kind {
                for side in [&mut cfg.obj1, &mut cfg.obj2] {
                    if let MbdContactMatchTarget::Geom(raw_idx) = *side {
                        let world_gid = world_gid_by_imported_idx
                            .get(raw_idx)
                            .copied()
                            .flatten()
                            .ok_or_else(|| RoboticsImportError::UnresolvedContactReference {
                                context: "contact sensor geom",
                                name: imported
                                    .geoms
                                    .get(raw_idx)
                                    .and_then(|g| g.name.clone())
                                    .unwrap_or_else(|| format!("geom_{raw_idx}")),
                            })?;
                        *side = MbdContactMatchTarget::Geom(world_gid);
                    }
                }
            } else if let MbdSensorKind::Tactile { ref mut geom, .. } = binding.kind {
                *geom = world_gid_by_imported_idx
                    .get(*geom)
                    .copied()
                    .flatten()
                    .unwrap_or(usize::MAX);
            }
        }
        let mut compiled_tactile_sensors = Vec::with_capacity(sensor_bank.tactile_sensors.len());
        for lowered_tactile in &sensor_bank.tactile_sensors {
            let binding = sensor_bank.bindings[lowered_tactile.binding_index];
            let sensor_geom_id = world_gid_by_imported_idx
                .get(lowered_tactile.raw_geom_index)
                .copied()
                .flatten()
                .map_or(u32::MAX, |gid| gid as u32);
            let sensor_body_id = RoboticsWorld::tactile_body_id(lowered_tactile.link_index);
            let desc = TactileTaxelDescriptor::from_triangle_mesh(
                lowered_tactile.name.clone(),
                sensor_geom_id,
                sensor_body_id,
                lowered_tactile.vertices.clone(),
                &lowered_tactile.triangles,
                true,
                SlipReduction::SignedDeepest,
            )
            .map_err(|e| RoboticsImportError::World(RoboticsWorldError::Tactile(e)))?;
            let sensor = TactileTaxelSensor::new(desc)
                .map_err(|e| RoboticsImportError::World(RoboticsWorldError::Tactile(e)))?;
            compiled_tactile_sensors.push(CompiledSceneTactile {
                offset: binding.offset,
                kind: binding.kind,
                cutoff: binding.cutoff,
                owner_link: lowered_tactile.link_index,
                mocap_body: lowered_tactile.mocap_body,
                pose_in_link: lowered_tactile.pose_in_link,
                sensor,
            });
        }
        let tactile_scratch = if compiled_tactile_sensors.is_empty() {
            TactileScratch::new()
        } else {
            TactileScratch::with_capacity(world.geom_count().max(4))
        };
        let tactile_arena = (!compiled_tactile_sensors.is_empty())
            .then(|| fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default()));
        load_receipt.lowered_actuators = actuators.len();
        load_receipt.lowered_sensors = sensor_bank.bindings.len();
        load_receipt.lowered_keyframes = keyframes.len();
        let mut art_ws = ArticulatedWorkspace::new(&model);

        let compiled_actuators = compile_scene_actuators(
            &model,
            &actuators,
            &imported.actuators,
            &imported.plugin_instances,
            &compiled_tendons,
            &mut tendon_ws,
            &mut art_ws,
            disable_clampctrl,
            opts.enforce_actuator_velocity_limits,
            default_dt_s,
        )?;
        let mut last_ctrl = vec![0.0_f64; actuators.len()];
        let actuator_states = if let Some(ref kf) = initial_kf {
            let kf_mocap = extract_keyframe_mocap_poses(&world, kf)?;
            if kf.time_s != 0.0 {
                world.reset_state(kf.time_s, &kf.qpos, &kf.qvel)?;
            }
            for (mid, pose) in kf_mocap.into_iter().enumerate() {
                world.reset_mocap_pose(mid, pose)?;
            }
            if kf.ctrl.len() == actuators.len() {
                last_ctrl.copy_from_slice(&kf.ctrl);
            }
            build_actuator_states_from_act(&compiled_actuators, &kf.act, kf.time_s, default_dt_s)?
        } else {
            build_initial_actuator_states(&compiled_actuators, 0.0, default_dt_s)?
        };
        let initial_qpos = world.qpos().to_vec();
        let tendon_names: Vec<Option<String>> =
            imported.tendons.iter().map(|t| t.name.clone()).collect();
        let equality_names = vec![None; world.equality_count()];

        // Compile any built-in `mujoco.sensor.touch_grid` plugin sensors (`N6`).
        let mut compiled_touch_grids = Vec::new();
        for ps in &sensor_bank.plugin_sensors {
            if ps.plugin.eq_ignore_ascii_case("mujoco.sensor.touch_grid")
                && let Some(site_idx) = ps.site_index
            {
                let size_vals = ps
                    .config
                    .get("size")
                    .map(|s| {
                        s.split_whitespace()
                            .filter_map(|t| t.parse::<usize>().ok())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let n_az = size_vals.first().copied().unwrap_or(1).max(1);
                let n_el = size_vals.get(1).copied().unwrap_or(1).max(1);
                let fov_vals = ps
                    .config
                    .get("fov")
                    .map(|s| {
                        s.split_whitespace()
                            .filter_map(|t| t.parse::<f64>().ok())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let fov_half_deg = [
                    fov_vals.first().copied().unwrap_or(45.0),
                    fov_vals.get(1).copied().unwrap_or(45.0),
                ];
                let gamma = ps
                    .config
                    .get("gamma")
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .unwrap_or(0.0);
                let nchannel = ps
                    .config
                    .get("nchannel")
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .unwrap_or(3)
                    .clamp(1, 6);
                let site_body = sensor_bank
                    .scene
                    .sites
                    .get(site_idx)
                    .and_then(|s| s.body);
                let target = TouchGridTarget::Body(RoboticsWorld::tactile_body_id(site_body));
                let sensor = TouchGridSensor::from_mujoco_plugin_params(
                    ps.name.clone(),
                    target,
                    n_az,
                    n_el,
                    fov_half_deg,
                    gamma,
                    nchannel,
                )
                .map_err(|e| RoboticsImportError::World(RoboticsWorldError::Tactile(e)))?;
                compiled_touch_grids.push(CompiledTouchGridPlugin {
                    plugin_id: ps.plugin_id,
                    site_index: site_idx,
                    sensor,
                });
            }
        }

        let mut mocap_sensor_sites = Vec::new();
        let mut site_index_by_name = BTreeMap::new();
        let mut site_to_mocap_body = vec![None; imported.sites.len()];
        for (idx, site) in imported.sites.iter().enumerate() {
            if let Some(ref name) = site.name {
                site_index_by_name.insert(name.clone(), idx);
            }
            if let Some(mid) = site.mocap_body {
                mocap_sensor_sites.push((idx, mid, site.pose_in_link));
                site_to_mocap_body[idx] = Some(mid);
            }
        }
        let mut mocap_sensor_geoms = Vec::new();
        for (sensor_geom_idx, g) in imported.geoms.iter().enumerate() {
            if let Some(mid) = g.mocap_body {
                mocap_sensor_geoms.push((sensor_geom_idx, mid, g.pose_in_link));
            }
        }
        let mut mocap_sensor_cameras = Vec::new();
        let mut camera_index_by_name = BTreeMap::new();
        // Compute neutral `qpos0` kinematics & subtree CoMs once (MuJoCo `mj_setConst`)
        // to freeze `cam_mat0`, `cam_pos0`, and `cam_poscom0` for `Track`/`TrackCom` modes.
        let q0_neutral = admissible_neutral_qpos(&model);
        let v0_neutral = vec![0.0_f64; model.dof_count()];
        let fk0 = forward_kinematics_into(
            &model,
            BaseState::stationary(Se3::identity()),
            &q0_neutral,
            &v0_neutral,
            &mut art_ws,
        )?;
        let world_from_link0 = fk0.world_from_link.to_vec();
        let (sub_com0, world_com0) = subtree_coms_from_fk(&model, &world_from_link0)?;
        let mut camera_meta = Vec::with_capacity(imported.cameras.len());
        for (idx, cam) in imported.cameras.iter().enumerate() {
            if let Some(ref name) = cam.name {
                camera_index_by_name.insert(name.clone(), idx);
            }
            if let Some(mid) = cam.mocap_body {
                mocap_sensor_cameras.push((idx, mid, cam.pose_in_link));
            }
            let (world_pose0, body_pos0, body_com0) = match (cam.link_index, cam.mocap_body) {
                (Some(li), _) => {
                    let wp = world_from_link0[li].compose(cam.pose_in_link).map_err(|_| {
                        RoboticsImportError::InvalidParameter {
                            field: "camera.pose",
                            detail: format!("non-finite initial world pose for camera #{idx}"),
                        }
                    })?;
                    let c = sub_com0[li];
                    (wp, world_from_link0[li].translation(), Vec3::new(c[0], c[1], c[2]))
                }
                (None, Some(mid)) => {
                    let mp = imported.mocap_bodies[mid].initial_pose;
                    let wp = mp.compose(cam.pose_in_link).map_err(|_| {
                        RoboticsImportError::InvalidParameter {
                            field: "camera.pose",
                            detail: format!("non-finite initial mocap pose for camera #{idx}"),
                        }
                    })?;
                    (wp, mp.translation(), mp.translation())
                }
                (None, None) => (
                    cam.pose_in_link,
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(world_com0[0], world_com0[1], world_com0[2]),
                ),
            };
            let wt = world_pose0.translation();
            camera_meta.push(SceneCameraMeta {
                name: cam.name.clone(),
                mode: CameraTrackingMode::from_mjcf_str(&cam.mode),
                target_body: cam.target.clone(),
                fovy_rad: cam.fovy_rad,
                ipd_m: cam.ipd_m,
                orthographic: cam.orthographic,
                projection: cam.projection,
                distortion: cam.distortion,
                output: cam.output.clone(),
                resolution: cam.resolution,
                sensor_size: cam.sensor_size,
                focal: cam.focal,
                focal_pixel: cam.focal_pixel,
                principal: cam.principal,
                principal_pixel: cam.principal_pixel,
                mocap_body: cam.mocap_body,
                local_pose_in_body: cam.pose_in_link,
                init_world_rot: world_pose0.rotation(),
                init_body_offset_world: Vec3::new(
                    wt.x - body_pos0.x,
                    wt.y - body_pos0.y,
                    wt.z - body_pos0.z,
                ),
                init_com_offset_world: Vec3::new(
                    wt.x - body_com0.x,
                    wt.y - body_com0.y,
                    wt.z - body_com0.z,
                ),
            });
        }
        let mut light_meta = Vec::with_capacity(imported.lights.len());
        for light in &imported.lights {
            let (world_pos0, world_dir0, body_pos0, body_com0) =
                match (light.link_index, light.mocap_body) {
                    (Some(li), _) => {
                        let wp = world_from_link0[li]
                            .transform_point(Vec3::new(
                                light.pos_in_link[0],
                                light.pos_in_link[1],
                                light.pos_in_link[2],
                            ))
                            .unwrap_or(Vec3::new(0.0, 0.0, 0.0));
                        let wd = world_from_link0[li]
                            .rotation()
                            .rotate(Vec3::new(
                                light.dir_in_link[0],
                                light.dir_in_link[1],
                                light.dir_in_link[2],
                            ))
                            .unwrap_or(Vec3::new(0.0, 0.0, -1.0));
                        let bp = world_from_link0[li].translation();
                        (
                            [wp.x, wp.y, wp.z],
                            [wd.x, wd.y, wd.z],
                            [bp.x, bp.y, bp.z],
                            sub_com0[li],
                        )
                    }
                    (None, Some(mid)) => {
                        let mp = imported.mocap_bodies[mid].initial_pose;
                        let wp = mp
                            .transform_point(Vec3::new(
                                light.pos_in_link[0],
                                light.pos_in_link[1],
                                light.pos_in_link[2],
                            ))
                            .unwrap_or(Vec3::new(0.0, 0.0, 0.0));
                        let wd = mp
                            .rotation()
                            .rotate(Vec3::new(
                                light.dir_in_link[0],
                                light.dir_in_link[1],
                                light.dir_in_link[2],
                            ))
                            .unwrap_or(Vec3::new(0.0, 0.0, -1.0));
                        let bp = mp.translation();
                        (
                            [wp.x, wp.y, wp.z],
                            [wd.x, wd.y, wd.z],
                            [bp.x, bp.y, bp.z],
                            [bp.x, bp.y, bp.z],
                        )
                    }
                    (None, None) => (
                        light.pos_in_link,
                        light.dir_in_link,
                        [0.0, 0.0, 0.0],
                        world_com0,
                    ),
                };
            light_meta.push(SceneLightMeta {
                light: light.clone(),
                mode: CameraTrackingMode::from_mjcf_str(&light.mode),
                init_world_dir: world_dir0,
                init_body_offset_world: [
                    world_pos0[0] - body_pos0[0],
                    world_pos0[1] - body_pos0[1],
                    world_pos0[2] - body_pos0[2],
                ],
                init_com_offset_world: [
                    world_pos0[0] - body_com0[0],
                    world_pos0[1] - body_com0[1],
                    world_pos0[2] - body_com0[2],
                ],
            });
        }

        let zeros = vec![0.0_f64; actuators.len()];
        world.set_actuator_readbacks(&zeros, &zeros, &zeros)?;

        // Register multi-tree actuator transmission edges (Site+refsite, SliderCrank,
        // and multi-tree Tendon transmissions) so island discovery and tree-sleep
        // wake propagation keep coupled trees synchronized (`N5`).
        for act in &actuators {
            match &act.transmission {
                Transmission::Site {
                    site,
                    ref_site: Some(rs),
                    ..
                } => {
                    if let (Some(la), Some(lb)) = (site.link, rs.link)
                        && let (Some(ta), Some(tb)) = (model.tree_id(la), model.tree_id(lb))
                        && ta != tb
                    {
                        world.add_actuator_tree_coupling(ta, tb)?;
                    }
                }
                Transmission::SliderCrank {
                    crank_site,
                    slider_site,
                    ..
                } => {
                    if let (Some(la), Some(lb)) = (crank_site.link, slider_site.link)
                        && let (Some(ta), Some(tb)) = (model.tree_id(la), model.tree_id(lb))
                        && ta != tb
                    {
                        world.add_actuator_tree_coupling(ta, tb)?;
                    }
                }
                Transmission::Tendon { tendon_index, .. } => {
                    if let Some(ten) = compiled_tendons.get(*tendon_index) {
                        let mut ts: Vec<usize> = ten
                            .spec()
                            .touched_links()
                            .into_iter()
                            .filter_map(|li| model.tree_id(li))
                            .collect();
                        ts.sort_unstable();
                        ts.dedup();
                        if ts.len() >= 2 {
                            for &t in &ts[1..] {
                                world.add_actuator_tree_coupling(ts[0], t)?;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let welded_link_by_name: BTreeMap<String, usize> = imported
            .welded_frame_map
            .iter()
            .map(|(k, &(li, _))| (k.clone(), li))
            .collect();

        let initial_link_inertias: Vec<SpatialInertia> =
            model.links().iter().map(|l| l.inertia()).collect();

        let actuator_length_ranges: Vec<[f64; 2]> = imported
            .actuators
            .iter()
            .map(|spec| {
                if let Some(lr) = spec.extra_params.get("lengthrange")
                    && lr.len() >= 2
                    && lr[0].is_finite()
                    && lr[1].is_finite()
                    && lr[0] < lr[1]
                {
                    [lr[0], lr[1]]
                } else {
                    [0.0, 0.0]
                }
            })
            .collect();

        let mut skins = Vec::with_capacity(imported.skins.len());
        for raw_skin in &imported.skins {
            let compiled_skin = SkinAsset::from_mjcf_skin(raw_skin).map_err(|e| {
                RoboticsImportError::InvalidParameter {
                    field: "skin",
                    detail: e.to_string(),
                }
            })?;
            skins.push(compiled_skin);
        }

        let mut scene = Self {
            world,
            default_dt_s,
            sensor_bank,
            sensor_specs: imported.sensors.clone(),
            actuators,
            actuator_specs: imported.actuators.clone(),
            keyframes,
            custom: imported.custom.clone(),
            geom_id_by_name,
            site_index_by_name,
            camera_index_by_name,
            link_index_by_name: imported.link_index_by_name.clone(),
            welded_link_by_name,
            joint_link_by_name: imported.joint_link_by_name.clone(),
            mocap_index_by_name,
            import_receipt: imported.receipt.clone(),
            load_receipt,
            compiled_tendons,
            tendon_ws,
            art_ws,
            compiled_actuators,
            actuator_states,
            actuator_length_ranges,
            last_ctrl,
            initial_qpos,
            tendon_names,
            equality_names,
            compiled_touch_grids,
            mocap_sensor_sites,
            mocap_sensor_geoms,
            mocap_sensor_cameras,
            sensor_geom_to_world_geom: world_gid_by_imported_idx,
            site_to_mocap_body,
            welded_frame_by_name: imported.welded_frame_map.clone(),
            aligned_free_body_iframes: imported.aligned_free_body_iframes.clone(),
            source_mjcf: None,
            bundled_assets: Vec::new(),
            initial_link_inertias,
            camera_meta,
            light_meta,
            materials: imported.materials.clone(),
            textures: imported.textures.clone(),
            geom_rgba,
            geom_material,
            skins,
            compiled_tactile_sensors,
            tactile_scratch,
            tactile_arena,
            drivetrain_export_meta: Vec::new(),
            differential_drivetrain_export_meta: Vec::new(),
            shared_dc_bus_export_preset: None,
        };
        scene.sync_mocap_sensor_scene()?;
        scene.apply_custom_drivetrain_declarations()?;
        Ok(scene)
    }

    fn apply_custom_drivetrain_declarations(&mut self) -> Result<(), RoboticsImportError> {
        let texts = self.custom.text.clone();
        let mut saw_shared_bus = false;
        for entry in &texts {
            if let Some(rest) = entry.name.strip_prefix("fs_drivetrain:") {
                let joint_or_body = rest.split('#').next().unwrap_or("").trim();
                if joint_or_body.is_empty() {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "custom.text",
                        detail: format!(
                            "fs_drivetrain custom declaration {:?} missing joint or body name",
                            entry.name
                        ),
                    });
                }
                let mut tokens = entry.data.split_whitespace();
                let Some(preset_name) = tokens.next() else {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "custom.text",
                        detail: format!(
                            "fs_drivetrain declaration {:?} has empty preset data",
                            entry.name
                        ),
                    });
                };
                let base_spec = DrivetrainSpec::from_preset_name(preset_name).ok_or_else(|| {
                    RoboticsImportError::InvalidParameter {
                        field: "custom.text",
                        detail: format!(
                            "unknown drivetrain preset {preset_name:?} in custom text {:?}",
                            entry.name
                        ),
                    }
                })?;
                let mut spec = base_spec;
                for tok in tokens {
                    if let Some(fw_str) = tok.strip_prefix("fw=") {
                        let fw_a: f64 = fw_str.parse().map_err(|_| {
                            RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!(
                                    "invalid field-weakening current {tok:?} in {:?}",
                                    entry.name
                                ),
                            }
                        })?;
                        spec = spec.with_field_weakening_current_a(fw_a);
                    } else if let Some(fric_str) = tok.strip_prefix("fric=") {
                        let scale: f64 = fric_str.parse().map_err(|_| {
                            RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!(
                                    "invalid friction scale {tok:?} in {:?}",
                                    entry.name
                                ),
                            }
                        })?;
                        spec = spec
                            .with_scaled_friction(scale)
                            .map_err(RoboticsWorldError::Drivetrain)?;
                    } else if let Some(stiff_str) = tok.strip_prefix("stiff=") {
                        let scale: f64 = stiff_str.parse().map_err(|_| {
                            RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!(
                                    "invalid stiffness scale {tok:?} in {:?}",
                                    entry.name
                                ),
                            }
                        })?;
                        spec = spec
                            .with_scaled_stiffness(scale)
                            .map_err(RoboticsWorldError::Drivetrain)?;
                    } else if let Some(vbus_str) = tok.strip_prefix("vbus=") {
                        let v_bus: f64 = vbus_str.parse().map_err(|_| {
                            RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!("invalid bus voltage {tok:?} in {:?}", entry.name),
                            }
                        })?;
                        spec.motor.bus_voltage_v = v_bus;
                    } else if let Some(kt_str) = tok.strip_prefix("kt=") {
                        let kt: f64 = kt_str.parse().map_err(|_| {
                            RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!("invalid torque constant {tok:?} in {:?}", entry.name),
                            }
                        })?;
                        let ke_ratio =
                            spec.motor.back_emf_v_s_per_rad / spec.motor.torque_constant_nm_per_a;
                        spec.motor.torque_constant_nm_per_a = kt;
                        spec.motor.back_emf_v_s_per_rad = kt * ke_ratio;
                    } else if let Some(ld_str) = tok.strip_prefix("ld=") {
                        let l_d: f64 = ld_str.parse().map_err(|_| {
                            RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!("invalid d-axis inductance {tok:?} in {:?}", entry.name),
                            }
                        })?;
                        spec = spec.with_d_inductance_h(l_d);
                    } else if let Some(brake_str) = tok.strip_prefix("brake=") {
                        let brake_nm: f64 = brake_str.parse().map_err(|_| {
                            RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!(
                                    "invalid holding brake torque {tok:?} in {:?}",
                                    entry.name
                                ),
                            }
                        })?;
                        spec = spec.with_holding_brake_torque_nm(brake_nm);
                    } else if let Some(mag_str) = tok.strip_prefix("mag=") {
                        let mag_alpha: f64 = mag_str.parse().map_err(|_| {
                            RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!(
                                    "invalid magnet thermal coefficient {tok:?} in {:?}",
                                    entry.name
                                ),
                            }
                        })?;
                        spec = spec.with_magnet_temp_coeff(mag_alpha);
                    } else if let Some(enc_str) = tok.strip_prefix("enc=") {
                        let mut parts = enc_str.split(',');
                        let m_bits: u8 = parts
                            .next()
                            .and_then(|s| s.parse().ok())
                            .ok_or_else(|| RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!("invalid encoder bits {tok:?} in {:?}", entry.name),
                            })?;
                        let o_bits: u8 = match parts.next() {
                            Some(s) => s.parse().map_err(|_| RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!("invalid encoder bits {tok:?} in {:?}", entry.name),
                            })?,
                            None => m_bits,
                        };
                        if parts.next().is_some() {
                            return Err(RoboticsImportError::InvalidParameter {
                                field: "custom.text",
                                detail: format!("too many encoder fields in {tok:?}"),
                            });
                        }
                        spec = spec.with_encoder_bits(m_bits, o_bits);
                    } else {
                        return Err(RoboticsImportError::InvalidParameter {
                            field: "custom.text",
                            detail: format!(
                                "unknown drivetrain modifier {tok:?} in {:?} (expected fw, enc, fric, stiff, vbus, kt, ld, brake, or mag)",
                                entry.name
                            ),
                        });
                    }
                }
                let dt_idx = self.add_joint_drivetrain_by_name(joint_or_body, spec)?;
                if let Some(slot) = self.drivetrain_export_meta.get_mut(dt_idx) {
                    *slot = Some(DrivetrainExportMeta {
                        custom_name: entry.name.clone(),
                        preset_name: preset_name.to_owned(),
                        base_spec,
                    });
                }
            } else if let Some(rest) = entry.name.strip_prefix("fs_differential_drivetrain:") {
                let pair_names = rest.split('#').next().unwrap_or("").trim();
                let mut parts = pair_names.split(',');
                let joint_a = parts.next().unwrap_or("").trim();
                let joint_b = parts.next().unwrap_or("").trim();
                if joint_a.is_empty() || joint_b.is_empty() || parts.next().is_some() {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "custom.text",
                        detail: format!(
                            "fs_differential_drivetrain declaration {:?} must name two comma-separated joints",
                            entry.name
                        ),
                    });
                }
                let mut tokens = entry.data.split_whitespace();
                let Some(preset_name) = tokens.next() else {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "custom.text",
                        detail: format!(
                            "fs_differential_drivetrain declaration {:?} has empty preset data",
                            entry.name
                        ),
                    });
                };
                if tokens.next().is_some() {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "custom.text",
                        detail: format!(
                            "unexpected trailing tokens in fs_differential_drivetrain data {:?}",
                            entry.data
                        ),
                    });
                }
                let diff_idx =
                    self.add_differential_drivetrain_preset_by_names(joint_a, joint_b, preset_name)?;
                if let Some(slot) = self.differential_drivetrain_export_meta.get_mut(diff_idx) {
                    *slot = Some(DifferentialDrivetrainExportMeta {
                        custom_name: entry.name.clone(),
                        preset_name: preset_name.trim().to_ascii_lowercase(),
                    });
                }
            } else if entry.name == "fs_shared_dc_bus" {
                if saw_shared_bus {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "custom.text",
                        detail: "duplicate fs_shared_dc_bus custom declaration".to_owned(),
                    });
                }
                saw_shared_bus = true;
                let mut tokens = entry.data.split_whitespace();
                let Some(pack_name) = tokens.next() else {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "custom.text",
                        detail: "fs_shared_dc_bus custom declaration has empty data".to_owned(),
                    });
                };
                let init_soc: f64 = match tokens.next() {
                    Some(soc_str) => soc_str.parse().map_err(|_| {
                        RoboticsImportError::InvalidParameter {
                            field: "custom.text",
                            detail: format!("invalid fs_shared_dc_bus SoC {soc_str:?}"),
                        }
                    })?,
                    None => 1.0,
                };
                if tokens.next().is_some() {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "custom.text",
                        detail: format!(
                            "unexpected trailing tokens in fs_shared_dc_bus data {:?}",
                            entry.data
                        ),
                    });
                }
                self.set_shared_dc_bus_preset(pack_name, init_soc)?;
            }
        }
        Ok(())
    }

    /// Whether this scene retained its parsed source [`MjcfDocument`] for
    /// [`Self::sync_mjcf_from_live_model`], [`Self::export_mjcf_str`], and
    /// [`Self::export_mjz_bytes`]. (`true` when loaded from MJCF or `.mjz`;
    /// `false` for URDF or direct [`Self::from_imported`].)
    #[must_use]
    pub const fn has_source_mjcf(&self) -> bool {
        self.source_mjcf.is_some()
    }

    /// Borrow the retained [`MjcfDocument`], including explicitly saved named keyframes.
    #[must_use]
    pub const fn source_mjcf(&self) -> Option<&MjcfDocument> {
        self.source_mjcf.as_ref()
    }

    #[cfg(feature = "robotics-flex")]
    pub(crate) fn welded_frame_by_name(&self) -> &BTreeMap<String, (usize, Se3)> {
        &self.welded_frame_by_name
    }

    /// Referenced external binary assets (meshes, heightfields, textures) retained
    /// for self-contained `.mjz` re-bundling via [`Self::export_mjz_bytes`].
    #[must_use]
    pub fn bundled_assets(&self) -> &[MjzBundleAsset] {
        &self.bundled_assets
    }

    /// Synchronize a fresh copy of the retained [`MjcfDocument`] with live
    /// articulated model parameters, world options, geom adhesion/surface velocity,
    /// equality activations, and optional live state keyframe (MuJoCo `mj_copyBack`
    /// equivalent).
    ///
    /// Copies back:
    /// - `<option>` (`timestep`, `gravity`, `impratio`, `density`, `viscosity`, `wind`);
    /// - per-link `gravcomp` and, whenever any surviving link's live [`SpatialInertia`]
    ///   differs from load time (e.g. after system identification or
    ///   [`Self::replace_model_preserving_topology`]), full 10-DoF `<inertial>` tensors
    ///   (restoring any joint anchor `pos` offset and suppressing duplicate mass on
    ///   `fusestatic`-welded child bodies under `inertiafromgeom="false"`);
    /// - per-joint dynamics (`damping`, `dampingpoly`, `stiffness`, `stiffnesspoly`,
    ///   joint-local `armature`, `frictionloss`, scalar `springref`, `springyield`);
    /// - live colliding geom `adhesion` and `surfacevel`;
    /// - live `<equality>` `active` flags when equality counts match;
    /// - when `include_live_keyframe` is `true`, inserts/replaces `<key name="live_state"/>`
    ///   carrying current `(time, qpos, qvel, act, mpos, mquat)`.
    ///
    /// # Errors
    /// Refuses fail-closed with [`RoboticsImportError::Export`] if this scene was
    /// not loaded from MJCF / `.mjz`.
    pub fn sync_mjcf_from_live_model(
        &self,
        include_live_keyframe: bool,
    ) -> Result<MjcfDocument, RoboticsImportError> {
        let mut doc = self.source_mjcf.clone().ok_or_else(|| {
            RoboticsImportError::Export(
                "scene has no retained source MjcfDocument (loaded from URDF or from_imported)"
                    .to_string(),
            )
        })?;

        // 1. World <option> settings.
        let cfg = self.world.config();
        doc.option.timestep_s = self.default_dt_s;
        doc.option.gravity_m_s2 = cfg.gravity_world;
        doc.option.impratio = cfg.impratio;
        doc.option.density_kg_m3 = cfg.fluid_medium.density_kg_m3;
        doc.option.viscosity_pa_s = cfg.fluid_medium.viscosity_pa_s;
        doc.option.wind_m_s = [
            cfg.fluid_medium.wind_world_m_s.x,
            cfg.fluid_medium.wind_world_m_s.y,
            cfg.fluid_medium.wind_world_m_s.z,
        ];

        // 2. Determine whether any surviving link's live inertia diverged from load time.
        let model = self.world.model();
        let any_inertia_changed = model
            .links()
            .iter()
            .zip(self.initial_link_inertias.iter())
            .any(|(link, init)| link.inertia() != *init);
        if any_inertia_changed {
            // Explicit <inertial> tags are emitted on every surviving link and cleared
            // on fusestatic-welded children so reload reproduces live SpatialInertia verbatim.
            doc.compiler.inertia_from_geom = InertiaFromGeom::False;
        }

        // 3. Copy live geom adhesion / surfacevel on worldbody geoms.
        for g in &mut doc.world_geoms {
            self.copyback_geom_attrs(g);
        }

        // 4. Recursively synchronize articulated bodies, joints, and geoms.
        for body in &mut doc.bodies {
            self.copyback_body_recursive(body, any_inertia_changed);
        }

        // 5. Synchronize runtime equality activation flags when declaration count matches.
        if doc.equalities.len() == self.world.equality_count() {
            for (idx, eq) in doc.equalities.iter_mut().enumerate() {
                if let Some(active) = self.world.equality_active(idx) {
                    eq.active = active;
                }
            }
        }

        // 5b. Synchronize live actuator specifications (e.g. SysID-identified kp/kv/gain).
        if doc.actuators.len() == self.actuator_specs.len() {
            for (dst, src) in doc.actuators.iter_mut().zip(self.actuator_specs.iter()) {
                dst.kp = src.kp;
                dst.kv = src.kv;
                dst.dampratio = src.dampratio;
                dst.gain_prm = src.gain_prm.clone();
                dst.bias_prm = src.bias_prm.clone();
                dst.nsample = src.nsample;
                dst.interp = src.interp.clone();
                dst.delay_s = src.delay_s;
                dst.extra_params = src.extra_params.clone();
            }
        }

        // 5c. Synchronize live preset-backed drivetrains & shared DC battery bus into `<custom><text>`.
        if self.drivetrain_export_meta.iter().any(Option::is_some) {
            doc.custom
                .text
                .retain(|t| !t.name.starts_with("fs_drivetrain:"));
            for (idx, meta_opt) in self.drivetrain_export_meta.iter().enumerate() {
                if let (Some(meta), Some(live)) = (meta_opt, self.world.drivetrain_spec(idx)) {
                    doc.custom.text.push(MjcfCustomText {
                        name: meta.custom_name.clone(),
                        data: format_drivetrain_custom_data(meta, live),
                    });
                }
            }
        }
        if self.differential_drivetrain_export_meta.iter().any(Option::is_some) {
            doc.custom
                .text
                .retain(|t| !t.name.starts_with("fs_differential_drivetrain:"));
            for meta in self.differential_drivetrain_export_meta.iter().flatten() {
                doc.custom.text.push(MjcfCustomText {
                    name: meta.custom_name.clone(),
                    data: meta.preset_name.clone(),
                });
            }
        }
        if self.world.shared_dc_bus_state().is_none() {
            doc.custom.text.retain(|t| t.name != "fs_shared_dc_bus");
        } else if let (Some(preset), Some(st)) = (
            &self.shared_dc_bus_export_preset,
            self.world.shared_dc_bus_state(),
        ) {
            let payload = format!("{preset} {}", st.soc_fraction);
            if let Some(existing) = doc
                .custom
                .text
                .iter_mut()
                .find(|t| t.name == "fs_shared_dc_bus")
            {
                existing.data = payload;
            } else {
                doc.custom.text.push(MjcfCustomText {
                    name: "fs_shared_dc_bus".to_owned(),
                    data: payload,
                });
            }
        }

        // 6. Optional live state keyframe (time, qpos, qvel, act, mpos, mquat).
        if include_live_keyframe {
            let live = self.live_keyframe("live_state")?.to_mjcf(model)?;
            Self::store_mjcf_keyframe(&mut doc, live);
        }

        Ok(doc)
    }

    fn copyback_geom_attrs(&self, g: &mut MjcfGeom) {
        if let Some(ref name) = g.name
            && let Some(&gid) = self.geom_id_by_name.get(name)
        {
            if let Some(fric) = self.world.geom_friction(gid) {
                g.friction = [fric[0], fric[2], fric[3]];
                if (fric[0] - fric[1]).abs() > 1.0e-15 || (fric[3] - fric[4]).abs() > 1.0e-15 {
                    g.friction_5tuple = Some(fric);
                } else {
                    g.friction_5tuple = None;
                }
            }
            if let Some(adh) = self.world.geom_adhesion(gid) {
                g.adhesion = adh;
            }
            if let Some(svel) = self.world.geom_surface_velocity(gid) {
                g.surface_vel = [
                    svel.linear_local[0],
                    svel.linear_local[1],
                    svel.linear_local[2],
                    svel.angular_local[0],
                    svel.angular_local[1],
                    svel.angular_local[2],
                ];
            }
        }
    }

    fn copyback_body_recursive(&self, body: &mut MjcfBody, emit_explicit_inertias: bool) {
        let model = self.world.model();
        let link_opt = self.link_index_by_name.get(&body.name).copied();
        let is_welded_child = link_opt.is_none() && self.welded_link_by_name.contains_key(&body.name);

        if let Some(li) = link_opt {
            let link = &model.links()[li];
            body.gravcomp = link.body_gravcomp();
            if emit_explicit_inertias {
                let anchor_shift = body.joints.first().map_or([0.0; 3], |j| j.pos);
                let authored_inertia =
                    if let Some(&iframe) = self.aligned_free_body_iframes.get(&body.name) {
                        // Un-align from principal link frame back into the authored MJCF body frame
                        // (`authored_from_aligned = iframe`) so exported `<inertial>` preserves the
                        // exact off-center CoM and inertia tensor orientation.
                        let si = link.inertia();
                        let r = iframe.rotation().matrix();
                        let com_authored = r.apply(si.center_of_mass()) + iframe.translation();
                        let ic_rot = r.compose(si.inertia_com()).compose(r.transpose());
                        let ic_sym = fs_ga::Mat3 {
                            m: [
                                ic_rot.m[0],
                                0.5 * (ic_rot.m[1] + ic_rot.m[3]),
                                0.5 * (ic_rot.m[2] + ic_rot.m[6]),
                                0.5 * (ic_rot.m[1] + ic_rot.m[3]),
                                ic_rot.m[4],
                                0.5 * (ic_rot.m[5] + ic_rot.m[7]),
                                0.5 * (ic_rot.m[2] + ic_rot.m[6]),
                                0.5 * (ic_rot.m[5] + ic_rot.m[7]),
                                ic_rot.m[8],
                            ],
                        };
                        SpatialInertia::new(si.mass(), com_authored, ic_sym).unwrap_or(si)
                    } else {
                        link.inertia()
                    };
                body.inertial = Some(spatial_inertia_to_mjcf(authored_inertia, anchor_shift));
            }
        } else if is_welded_child && emit_explicit_inertias {
            // Welded child mass/inertia is already absorbed into its surviving ancestor link.
            body.inertial = None;
        }

        // Copy live joint dynamics back onto each declared MJCF joint.
        let single_unnamed = body.joints.len() == 1;
        for j in &mut body.joints {
            let j_link = j
                .name
                .as_deref()
                .and_then(|n| self.joint_link_by_name.get(n).copied())
                .or(if single_unnamed { link_opt } else { None });
            if let Some(jli) = j_link {
                let jm = model.links()[jli].joint();
                let dp = jm.dynamics();
                j.damping = dp.damping();
                j.damping_poly = dp.damping_poly();
                j.stiffness = dp.stiffness();
                j.stiffness_poly = dp.stiffness_poly();
                j.armature = dp.armature();
                j.frictionloss = dp.frictionloss();
                if jm.is_scalar() {
                    j.spring_ref = dp.spring_ref();
                }
                j.spring_yield = dp.spring_yield();
            }
        }

        for g in &mut body.geoms {
            self.copyback_geom_attrs(g);
        }
        for child in &mut body.children {
            self.copyback_body_recursive(child, emit_explicit_inertias);
        }
    }

    /// Export this live scene (including any SysID/runtime model updates and
    /// optional `"live_state"` keyframe) to canonical radian MJCF XML via
    /// [`fs_io::mjcf_writer::write_mjcf_str`].
    pub fn export_mjcf_str(
        &self,
        include_live_keyframe: bool,
    ) -> Result<String, RoboticsImportError> {
        self.export_mjcf_with_options(include_live_keyframe, MjcfWriteOptions::canonical())
    }

    /// Export this live scene to MJCF XML using explicit [`MjcfWriteOptions`].
    pub fn export_mjcf_with_options(
        &self,
        include_live_keyframe: bool,
        options: MjcfWriteOptions,
    ) -> Result<String, RoboticsImportError> {
        let doc = self.sync_mjcf_from_live_model(include_live_keyframe)?;
        write_mjcf_with_options(&doc, options)
            .map_err(|e| RoboticsImportError::Export(e.to_string()))
    }

    /// Export this live scene and all retained binary assets into a self-contained,
    /// byte-deterministic `STORED` `.mjz` archive via
    /// [`fs_io::asset_cache::pack_mjz_bundle`].
    ///
    /// When external assets are bundled, `<compiler meshdir/texturedir/assetdir/strippath>`
    /// are normalized out of the exported XML so the rewritten `assets/<basename>` paths
    /// reload identically through [`Self::from_mjz_bytes`] and MuJoCo C++.
    pub fn export_mjz_bytes(
        &self,
        entry_xml_name: &str,
        include_live_keyframe: bool,
        zip_limits: ZipReadLimits,
    ) -> Result<(Vec<u8>, MjzPackReceipt), RoboticsImportError> {
        let mut doc = self.sync_mjcf_from_live_model(include_live_keyframe)?;
        if !self.bundled_assets.is_empty() {
            doc.compiler.mesh_dir = None;
            doc.compiler.texture_dir = None;
            doc.compiler.asset_dir = None;
            doc.compiler.strip_path = false;
        }
        let xml = write_mjcf_str(&doc).map_err(|e| RoboticsImportError::Export(e.to_string()))?;
        pack_mjz_bundle(entry_xml_name, &xml, &self.bundled_assets, zip_limits)
            .map_err(|e| RoboticsImportError::Export(e.to_string()))
    }

    /// Borrow the most recently applied actuator control vector (`len == actuators.len()`).
    #[must_use]
    pub fn last_ctrl(&self) -> &[f64] {
        &self.last_ctrl
    }

    /// Transactional live hot-reload from an edited MJCF XML string (`R1`).
    ///
    /// - Compiles the candidate scene completely before mutating `self` (atomic rollback on
    ///   any parse/validation/import error).
    /// - Honors the MuJoCo `f52d614` untouched-at-`t == 0` guard: if live state is still at
    ///   `t == 0`, `qpos == initial_qpos`, and `qvel == 0`, adopts the new document's initial
    ///   `qpos0` directly.
    /// - Otherwise migrates surviving named joints (`qpos`, `qvel`, `joint_plastic`),
    ///   actuators (`last_ctrl`, matching-dim `actuator_states`), mocap poses, equality
    ///   `active` flags, and tendon `tendon_plastic` offsets while resetting added or
    ///   kind-changed elements to their new defaults.
    pub fn recompile_from_mjcf_str(
        &mut self,
        xml: &str,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<SceneRecompileReceipt, RoboticsImportError> {
        let mut binary_assets = BTreeMap::new();
        for asset in &self.bundled_assets {
            binary_assets.insert(asset.original_ref.clone(), asset.bytes.clone());
        }
        let candidate = Self::from_mjcf_with_assets(
            xml,
            "",
            &BTreeMap::new(),
            &binary_assets,
            &MjcfParseOptions::default(),
            import_opts,
            load_opts,
        )?;
        self.commit_recompiled_candidate(candidate)
    }

    /// Convenience wrapper around [`Self::recompile_from_mjcf_str`] using default import
    /// and load options (`R1`).
    pub fn recompile_from_mjcf_str_default(
        &mut self,
        xml: &str,
    ) -> Result<SceneRecompileReceipt, RoboticsImportError> {
        self.recompile_from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
    }

    /// Transactional live hot-reload from a programmatically edited [`MjcfDocument`]
    /// (e.g. from [`SpecEditSession::current`], `R1`).
    pub fn recompile_from_mjcf_doc(
        &mut self,
        doc: &MjcfDocument,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<SceneRecompileReceipt, RoboticsImportError> {
        let candidate = Self::from_mjcf_doc(doc, import_opts, load_opts)?;
        self.commit_recompiled_candidate(candidate)
    }

    fn commit_recompiled_candidate(
        &mut self,
        mut candidate: Self,
    ) -> Result<SceneRecompileReceipt, RoboticsImportError> {
        let receipt = self.migrate_runtime_state_into(&mut candidate)?;
        *self = candidate;
        Ok(receipt)
    }

    pub(crate) fn migrate_runtime_state_into(
        &self,
        candidate: &mut Self,
    ) -> Result<SceneRecompileReceipt, RoboticsImportError> {
        let untouched_t0 = self.world.time_s() == 0.0
            && self.world.qpos() == self.initial_qpos.as_slice()
            && self.world.qvel().iter().all(|&v| v == 0.0);

        let mut receipt = SceneRecompileReceipt {
            status: ReloadStatus::Ok,
            untouched_t0_adopted: untouched_t0,
            joints_migrated: 0,
            joints_reset: 0,
            actuators_migrated: 0,
            mocaps_migrated: 0,
            equalities_migrated: 0,
            tendons_migrated: 0,
        };

        if !untouched_t0 {
            let old_model = self.world.model();
            let new_model = candidate.world.model();
            let mut new_qpos = candidate.world.qpos().to_vec();
            let mut new_qvel = candidate.world.qvel().to_vec();
            let old_qpos = self.world.qpos();
            let old_qvel = self.world.qvel();
            let old_jplastic = self.world.joint_plastic().as_slice();
            let mut new_jplastic = candidate.world.joint_plastic().as_slice().to_vec();

            // Build lookup from stable joint name -> old link index, falling back to link name.
            let mut new_joint_by_link: Vec<Option<String>> = vec![None; new_model.link_count()];
            for (jname, &li) in &candidate.joint_link_by_name {
                if li < new_joint_by_link.len() {
                    new_joint_by_link[li] = Some(jname.clone());
                }
            }
            let mut new_link_name: Vec<Option<String>> = vec![None; new_model.link_count()];
            for (lname, &li) in &candidate.link_index_by_name {
                if li < new_link_name.len() {
                    new_link_name[li] = Some(lname.clone());
                }
            }

            for new_li in 0..new_model.link_count() {
                let new_link = &new_model.links()[new_li];
                let new_nq = new_link.joint().qpos_count();
                let new_nv = new_link.joint().dof_count();
                if new_nq == 0 && new_nv == 0 {
                    continue;
                }
                let old_li_opt = new_joint_by_link[new_li]
                    .as_deref()
                    .and_then(|jn| self.joint_link_by_name.get(jn).copied())
                    .or_else(|| {
                        new_link_name[new_li]
                            .as_deref()
                            .and_then(|ln| self.link_index_by_name.get(ln).copied())
                    });
                let mut migrated = false;
                if let Some(old_li) = old_li_opt {
                    let old_link = &old_model.links()[old_li];
                    if old_link.joint().kind() == new_link.joint().kind()
                        && old_link.joint().qpos_count() == new_nq
                        && old_link.joint().dof_count() == new_nv
                        && let (Some(oqa), Some(nqa), Some(ova), Some(nva)) = (
                            old_model.qpos_adr(old_li),
                            new_model.qpos_adr(new_li),
                            old_model.dof_index(old_li),
                            new_model.dof_index(new_li),
                        )
                    {
                        new_qpos[nqa..nqa + new_nq]
                            .copy_from_slice(&old_qpos[oqa..oqa + new_nq]);
                        new_qvel[nva..nva + new_nv]
                            .copy_from_slice(&old_qvel[ova..ova + new_nv]);
                        if old_jplastic.len() == old_qpos.len()
                            && new_jplastic.len() == new_qpos.len()
                        {
                            new_jplastic[nqa..nqa + new_nq]
                                .copy_from_slice(&old_jplastic[oqa..oqa + new_nq]);
                        }
                        migrated = true;
                    }
                }
                if migrated {
                    receipt.joints_migrated += 1;
                } else {
                    receipt.joints_reset += 1;
                }
            }

            candidate
                .world
                .reset_state(self.world.time_s(), &new_qpos, &new_qvel)?;
            if !new_jplastic.is_empty() && new_jplastic.len() == candidate.world.joint_plastic().as_slice().len() {
                let _ = candidate.world.set_joint_plastic_slice(&new_jplastic);
            }

            // Migrate surviving named mocap body poses.
            for (mname, &new_mid) in &candidate.mocap_index_by_name {
                if let Some(&old_mid) = self.mocap_index_by_name.get(mname)
                    && let Ok(pose) = self.world.mocap_pose(old_mid)
                {
                    candidate.world.reset_mocap_pose(new_mid, pose)?;
                    receipt.mocaps_migrated += 1;
                }
            }

            // Migrate surviving named actuator controls & matching-dim activations.
            let mut old_act_by_name: BTreeMap<&str, usize> = BTreeMap::new();
            for (idx, sp) in self.actuator_specs.iter().enumerate() {
                if let Some(ref name) = sp.name {
                    old_act_by_name.insert(name.as_str(), idx);
                }
            }
            for (new_idx, sp) in candidate.actuator_specs.iter().enumerate() {
                if let Some(ref name) = sp.name
                    && let Some(&old_idx) = old_act_by_name.get(name.as_str())
                {
                    if let (Some(&u), Some(dst_u)) = (
                        self.last_ctrl.get(old_idx),
                        candidate.last_ctrl.get_mut(new_idx),
                    ) {
                        *dst_u = u;
                    }
                    if self.compiled_actuators[old_idx].act_dim()
                        == candidate.compiled_actuators[new_idx].act_dim()
                        && matches!(
                            (&self.actuator_states[old_idx], &candidate.actuator_states[new_idx]),
                            (SceneActuatorState::Control(_), SceneActuatorState::Control(_))
                                | (SceneActuatorState::DcMotor(_), SceneActuatorState::DcMotor(_))
                                | (SceneActuatorState::None, SceneActuatorState::None)
                        )
                    {
                        candidate.actuator_states[new_idx] = self.actuator_states[old_idx].clone();
                    }
                    receipt.actuators_migrated += 1;
                }
            }

            // Migrate surviving named equality active flags.
            let mut old_eq_by_name: BTreeMap<&str, bool> = BTreeMap::new();
            for (idx, name_opt) in self.equality_names.iter().enumerate() {
                if let Some(name) = name_opt
                    && let Some(active) = self.world.equality_active(idx)
                {
                    old_eq_by_name.insert(name.as_str(), active);
                }
            }
            for (new_idx, name_opt) in candidate.equality_names.iter().enumerate() {
                if let Some(name) = name_opt
                    && let Some(&active) = old_eq_by_name.get(name.as_str())
                {
                    candidate.world.set_equality_active(new_idx, active)?;
                    receipt.equalities_migrated += 1;
                }
            }

            // Migrate surviving named tendon plastic shifts.
            let old_tp = self.world.tendon_plastic();
            let mut new_tp = candidate.world.tendon_plastic().to_vec();
            let mut old_ten_by_name: BTreeMap<&str, f64> = BTreeMap::new();
            for (idx, name_opt) in self.tendon_names.iter().enumerate() {
                if let Some(name) = name_opt
                    && let Some(&val) = old_tp.get(idx)
                {
                    old_ten_by_name.insert(name.as_str(), val);
                }
            }
            let mut any_tp = false;
            for (new_idx, name_opt) in candidate.tendon_names.iter().enumerate() {
                if let Some(name) = name_opt
                    && let Some(&val) = old_ten_by_name.get(name.as_str())
                    && new_idx < new_tp.len()
                {
                    new_tp[new_idx] = val;
                    any_tp = true;
                    receipt.tendons_migrated += 1;
                }
            }
            if any_tp {
                candidate.world.set_tendon_plastic(&new_tp)?;
            }

            candidate.sync_mocap_sensor_scene()?;
        }

        if let Some(prof) = self.world.profiler() {
            candidate.world.enable_profiler(prof.capacity());
        }
        Ok(receipt)
    }

    /// Write every articulated link's world pose `[px, py, pz, qw, qx, qy, qz]` into `out`
    /// (`len == 7 * link_count`) with zero heap allocations (`R4`).
    pub fn write_link_poses_flat_into(&mut self, out: &mut [f64]) -> Result<(), RoboticsWorldError> {
        self.world.write_link_poses_flat_into(out)
    }

    /// Enable the opt-in [`SimProfiler`] on [`Self::world`] (`R5`).
    pub fn enable_profiler(&mut self, capacity: usize) {
        self.world.enable_profiler(capacity);
    }

    /// Disable the opt-in [`SimProfiler`] on [`Self::world`] (`R5`).
    pub fn disable_profiler(&mut self) {
        self.world.disable_profiler();
    }

    /// Borrow the active [`SimProfiler`], if enabled (`R5`).
    #[must_use]
    pub fn profiler(&self) -> Option<&SimProfiler> {
        self.world.profiler()
    }

    /// Serialize the active [`SimProfiler`] ring to JSON (`{"enabled":false}` when disabled, `R5`).
    #[must_use]
    pub fn profiler_json(&self) -> String {
        match self.world.profiler() {
            Some(p) => p.to_json_string(),
            None => "{\"enabled\":false}".to_owned(),
        }
    }

    /// Advance actuators and world by `dt_s` under `ctrl`, timing stages via `clock` when
    /// profiling is enabled (`R5`).
    pub fn step_ctrl_with_clock(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
        clock: &dyn ProfilerClock,
    ) -> Result<WorldStepReport, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("step_ctrl_with_clock timestep must be finite and > 0, got {dt_s}"),
            });
        }
        let eval = self.evaluate_actuators_inner(Some(dt_s), ctrl)?;
        let cmd = eval.command;
        let next_states = eval.next_states;
        let link_adhesions = eval.link_adhesions;
        let mut saved_geom_adhesions: Vec<(usize, f64)> = Vec::new();
        if !link_adhesions.is_empty() {
            let mut gid = 0usize;
            while let Some(a) = self.world.geom_adhesion(gid) {
                saved_geom_adhesions.push((gid, a));
                gid += 1;
            }
        }
        for (&link, &pull_n) in &link_adhesions {
            if let Err(err) = self.world.set_link_adhesion(link, pull_n) {
                for &(gid, prev) in &saved_geom_adhesions {
                    let _ = self.world.set_geom_adhesion(gid, prev);
                }
                return Err(err.into());
            }
        }
        match self.world.step_with_clock(dt_s, &cmd, clock) {
            Ok(report) => {
                self.actuator_states = next_states;
                if ctrl.len() == self.last_ctrl.len() {
                    self.last_ctrl.copy_from_slice(ctrl);
                }
                self.world.set_actuator_readbacks(
                    &eval.actuator_lengths,
                    &eval.actuator_velocities,
                    &eval.actuator_forces,
                )?;
                Ok(report)
            }
            Err(err) => {
                for &(gid, prev) in &saved_geom_adhesions {
                    let _ = self.world.set_geom_adhesion(gid, prev);
                }
                Err(err.into())
            }
        }
    }

    fn live_keyframe(&self, name: &str) -> Result<LoweredKeyframe, RoboticsImportError> {
        let nmocap = self.world.mocap_count();
        let mut mpos = Vec::with_capacity(nmocap * 3);
        let mut mquat = Vec::with_capacity(nmocap * 4);
        for mid in 0..nmocap {
            let pose = self.world.mocap_pose(mid)?;
            let t = pose.translation();
            let q = *pose.rotation().as_quat();
            mpos.extend_from_slice(&[t.x, t.y, t.z]);
            mquat.extend_from_slice(&[q.w, q.x, q.y, q.z]);
        }
        Ok(LoweredKeyframe {
            name: Some(name.to_owned()),
            time_s: self.world.time_s(),
            qpos: self.world.qpos().to_vec(),
            qvel: self.world.qvel().to_vec(),
            act: self.actuator_activations(),
            ctrl: self.last_ctrl.clone(),
            mpos,
            mquat,
        })
    }

    fn store_mjcf_keyframe(doc: &mut MjcfDocument, key: MjcfKeyframe) {
        if let Some(existing) = doc.keyframes.iter_mut().find(|k| k.name == key.name) {
            *existing = key;
        } else {
            doc.keyframes.push(key);
        }
    }

    /// Save a named snapshot for reset and, if present, the retained MJCF document.
    /// Reset uses solver coordinates. The document stores world poses and linear
    /// velocities so that saving and reloading does not apply the start pose twice.
    pub fn save_live_keyframe(&mut self, name: &str) -> Result<(), RoboticsImportError> {
        if name.trim().is_empty() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "keyframe.name",
                detail: "keyframe name must be non-empty".to_owned(),
            });
        }
        let kf = self.live_keyframe(name)?;
        if let Some(doc) = &mut self.source_mjcf {
            Self::store_mjcf_keyframe(doc, kf.to_mjcf(self.world.model())?);
        }
        if let Some(existing) = self
            .keyframes
            .iter_mut()
            .find(|k| k.name.as_deref() == Some(name))
        {
            *existing = kf;
        } else {
            self.keyframes.push(kf);
        }
        Ok(())
    }

    /// Format named keyframe `name` as a copyable MJCF `<key .../>` XML element (`R5`,
    /// MuJoCo `CopyKey`). When `full_precision` is `true`, emits lossless IEEE-754 decimal
    /// representation (`0-ULP` round-trip); when `false`, emits compact `%.6g` formatting.
    pub fn format_keyframe_xml(
        &self,
        name: &str,
        full_precision: bool,
    ) -> Result<String, RoboticsImportError> {
        let kf = self
            .keyframes
            .iter()
            .find(|k| k.name.as_deref() == Some(name))
            .ok_or_else(|| RoboticsImportError::UnknownKeyframe(name.to_owned()))?
            .to_mjcf(self.world.model())?;
        let fmt_num = |v: f64| -> String {
            if full_precision {
                format!("{v}")
            } else {
                format!("{v:.6}")
            }
        };
        let fmt_slice = |xs: &[f64]| -> String {
            xs.iter().map(|&v| fmt_num(v)).collect::<Vec<_>>().join(" ")
        };
        let mut out = format!("<key name=\"{name}\" time=\"{}\"", fmt_num(kf.time_s));
        if !kf.qpos.is_empty() {
            out.push_str(&format!(" qpos=\"{}\"", fmt_slice(&kf.qpos)));
        }
        if !kf.qvel.is_empty() {
            out.push_str(&format!(" qvel=\"{}\"", fmt_slice(&kf.qvel)));
        }
        if !kf.act.is_empty() {
            out.push_str(&format!(" act=\"{}\"", fmt_slice(&kf.act)));
        }
        if !kf.ctrl.is_empty() {
            out.push_str(&format!(" ctrl=\"{}\"", fmt_slice(&kf.ctrl)));
        }
        if !kf.mpos.is_empty() {
            out.push_str(&format!(" mpos=\"{}\"", fmt_slice(&kf.mpos)));
        }
        if !kf.mquat.is_empty() {
            out.push_str(&format!(" mquat=\"{}\"", fmt_slice(&kf.mquat)));
        }
        out.push_str("/>");
        Ok(out)
    }

    /// Return structured JSON telemetry for every joint in [`Self::world`] (`R5` inspector).
    #[must_use]
    pub fn inspect_joints_json(&self) -> String {
        let model = self.world.model();
        let qpos = self.world.qpos();
        let qvel = self.world.qvel();
        let mut joint_by_link: Vec<Option<&str>> = vec![None; model.link_count()];
        for (jn, &li) in &self.joint_link_by_name {
            if li < joint_by_link.len() {
                joint_by_link[li] = Some(jn.as_str());
            }
        }
        let mut out = String::from("[");
        let mut first = true;
        for (li, link) in model.links().iter().enumerate() {
            let nq = link.joint().qpos_count();
            let nv = link.joint().dof_count();
            if nq == 0 && nv == 0 {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            let name = joint_by_link[li].unwrap_or("");
            let qa = model.qpos_adr(li).unwrap_or(0);
            let va = model.dof_index(li).unwrap_or(0);
            let q = qpos.get(qa).copied().unwrap_or(0.0);
            let v = qvel.get(va).copied().unwrap_or(0.0);
            let lim = link.joint().limits();
            let lim_str = match lim {
                Some(l) => format!("[{},{}]", l.lower(), l.upper()),
                None => "null".to_owned(),
            };
            out.push_str(&format!(
                "{{\"link\":{li},\"name\":\"{name}\",\"kind\":\"{:?}\",\"nq\":{nq},\"nv\":{nv},\"qpos0\":{q},\"qvel0\":{v},\"limits\":{lim_str}}}",
                link.joint().kind()
            ));
        }
        out.push(']');
        out
    }

    /// Return structured JSON telemetry for every actuator (`R5` inspector).
    #[must_use]
    pub fn inspect_actuators_json(&self) -> String {
        let pos = self.world.last_actuator_pos();
        let vel = self.world.last_actuator_vel();
        let frc = self.world.last_actuator_frc();
        let mut out = String::from("[");
        for (idx, (a, sp)) in self
            .actuators
            .iter()
            .zip(self.actuator_specs.iter())
            .enumerate()
        {
            if idx > 0 {
                out.push(',');
            }
            let name = sp.name.as_deref().unwrap_or("");
            let ctrl = self.last_ctrl.get(idx).copied().unwrap_or(0.0);
            let ap = pos.get(idx).copied().unwrap_or(0.0);
            let av = vel.get(idx).copied().unwrap_or(0.0);
            let af = frc.get(idx).copied().unwrap_or(0.0);
            let cr = match a.ctrl_range {
                Some([lo, hi]) => format!("[{lo},{hi}]"),
                None => "null".to_owned(),
            };
            out.push_str(&format!(
                "{{\"index\":{idx},\"name\":\"{name}\",\"kind\":\"{:?}\",\"ctrl\":{ctrl},\"ctrl_range\":{cr},\"pos\":{ap},\"vel\":{av},\"frc\":{af}}}",
                sp.kind
            ));
        }
        out.push(']');
        out
    }

    /// Return structured JSON telemetry for every equality constraint (`R5` inspector).
    #[must_use]
    pub fn inspect_equalities_json(&self) -> String {
        let mut out = String::from("[");
        let neq = self.world.equality_count();
        for idx in 0..neq {
            if idx > 0 {
                out.push(',');
            }
            let name = self
                .equality_names
                .get(idx)
                .and_then(|o| o.as_deref())
                .unwrap_or("");
            let active = self.world.equality_active(idx).unwrap_or(false);
            out.push_str(&format!(
                "{{\"index\":{idx},\"name\":\"{name}\",\"active\":{active}}}"
            ));
        }
        out.push(']');
        out
    }

    /// Return structured JSON telemetry for every tendon (`R5` inspector).
    #[must_use]
    pub fn inspect_tendons_json(&self) -> String {
        let lens = self.world.last_tendon_lengths();
        let vels = self.world.last_tendon_velocities();
        let frcs = self.world.last_tendon_scalar_forces();
        let mut out = String::from("[");
        for idx in 0..self.compiled_tendons.len() {
            if idx > 0 {
                out.push(',');
            }
            let name = self
                .tendon_names
                .get(idx)
                .and_then(|o| o.as_deref())
                .unwrap_or("");
            let l = lens.get(idx).copied().unwrap_or(0.0);
            let v = vels.get(idx).copied().unwrap_or(0.0);
            let f = frcs.get(idx).copied().unwrap_or(0.0);
            out.push_str(&format!(
                "{{\"index\":{idx},\"name\":\"{name}\",\"length\":{l},\"velocity\":{v},\"force\":{f}}}"
            ));
        }
        out.push(']');
        out
    }

    fn sync_mocap_sensor_scene(&mut self) -> Result<(), RoboticsImportError> {
        for &(sidx, mid, local_pose) in &self.mocap_sensor_sites {
            let mpose = self.world.mocap_pose(mid)?;
            self.sensor_bank.scene.sites[sidx].local_pose =
                mpose.compose(local_pose).map_err(|_| {
                    RoboticsImportError::InvalidParameter {
                        field: "mocap.site.pose",
                        detail: format!("non-finite composed pose for mocap site {sidx}"),
                    }
                })?;
        }
        for &(gidx, mid, local_pose) in &self.mocap_sensor_geoms {
            let mpose = self.world.mocap_pose(mid)?;
            self.sensor_bank.scene.geoms[gidx].local_pose =
                mpose.compose(local_pose).map_err(|_| {
                    RoboticsImportError::InvalidParameter {
                        field: "mocap.geom.pose",
                        detail: format!("non-finite composed pose for mocap geom {gidx}"),
                    }
                })?;
        }
        for &(cidx, mid, local_pose) in &self.mocap_sensor_cameras {
            let mpose = self.world.mocap_pose(mid)?;
            self.sensor_bank.scene.cameras[cidx].local_pose =
                mpose.compose(local_pose).map_err(|_| {
                    RoboticsImportError::InvalidParameter {
                        field: "mocap.camera.pose",
                        detail: format!("non-finite composed pose for mocap camera {cidx}"),
                    }
                })?;
        }
        Ok(())
    }

    /// Number of kinematic `<body mocap="true">` bodies loaded in this scene.
    #[must_use]
    pub fn mocap_count(&self) -> usize {
        self.world.mocap_count()
    }

    /// Look up the mocap body index for a named `<body mocap="true">`.
    #[must_use]
    pub fn mocap_index_by_name(&self, name: &str) -> Option<usize> {
        self.mocap_index_by_name.get(name).copied()
    }

    /// Number of surviving articulated links in the underlying model.
    #[must_use]
    pub fn link_count(&self) -> usize {
        self.world.model().link_count()
    }

    /// Compute current world-frame poses for every articulated link as a flat
    /// `7 * link_count()` vector `[px, py, pz, qw, qx, qy, qz, ...]`.
    pub fn link_poses_flat(&self) -> Result<Vec<f64>, RoboticsImportError> {
        let fk = forward_kinematics(
            self.world.model(),
            BaseState::stationary(Se3::identity()),
            self.world.qpos(),
            self.world.qvel(),
        )?;
        let mut out = Vec::with_capacity(fk.world_from_link.len() * 7);
        for &pose in &fk.world_from_link {
            out.extend_from_slice(&se3_to_flat7(pose));
        }
        Ok(out)
    }

    /// Compute the current world-frame unit quaternion `[qw, qx, qy, qz]` of articulated
    /// link `link_idx`.
    pub fn link_quat_wxyz(&self, link_idx: usize) -> Result<[f64; 4], RoboticsImportError> {
        let nlinks = self.world.model().link_count();
        if link_idx >= nlinks {
            return Err(RoboticsImportError::InvalidParameter {
                field: "link_idx",
                detail: format!("link index {link_idx} out of range (nlinks={nlinks})"),
            });
        }
        let fk = forward_kinematics(
            self.world.model(),
            BaseState::stationary(Se3::identity()),
            self.world.qpos(),
            self.world.qvel(),
        )?;
        let q = *fk.world_from_link[link_idx].rotation().as_quat();
        Ok([q.w, q.x, q.y, q.z])
    }

    /// Read current world-frame poses of all kinematic `<body mocap="true">` bodies as a
    /// flat `7 * mocap_count()` vector `[px, py, pz, qw, qx, qy, qz, ...]`.
    pub fn mocap_poses_flat(&self) -> Result<Vec<f64>, RoboticsImportError> {
        let nm = self.mocap_count();
        let mut out = Vec::with_capacity(nm * 7);
        for mid in 0..nm {
            out.extend_from_slice(&se3_to_flat7(self.world.mocap_pose(mid)?));
        }
        Ok(out)
    }

    /// Read the current world pose `[px, py, pz, qw, qx, qy, qz]` of a named `<body mocap="true">`.
    pub fn mocap_pose_flat_by_name(&self, name: &str) -> Result<[f64; 7], RoboticsImportError> {
        Ok(se3_to_flat7(self.mocap_pose_by_name(name)?))
    }

    /// Update the live world pose of a named `<body mocap="true">` from flat
    /// `[px, py, pz, qw, qx, qy, qz]`, normalizing finite nonzero quaternions.
    pub fn set_mocap_pose_flat_by_name(
        &mut self,
        name: &str,
        pose_wxyz: [f64; 7],
    ) -> Result<(), RoboticsImportError> {
        let pose = flat7_to_se3(pose_wxyz)?;
        self.set_mocap_pose_by_name(name, pose)
    }

    /// Teleport a named `<body mocap="true">` from flat `[px, py, pz, qw, qx, qy, qz]`
    /// and snap its previous pose for episode resets.
    pub fn reset_mocap_pose_flat_by_name(
        &mut self,
        name: &str,
        pose_wxyz: [f64; 7],
    ) -> Result<(), RoboticsImportError> {
        let pose = flat7_to_se3(pose_wxyz)?;
        self.reset_mocap_pose_by_name(name, pose)
    }

    /// Compute the current world pose `[px, py, pz, qw, qx, qy, qz]` of a named body.
    pub fn body_pose_flat_by_name(
        &mut self,
        body_name: &str,
    ) -> Result<[f64; 7], RoboticsImportError> {
        Ok(se3_to_flat7(self.body_pose_by_name(body_name)?))
    }

    /// Compute the current world pose `[px, py, pz, qw, qx, qy, qz]` of a named colliding geom.
    pub fn geom_pose_flat_by_name(
        &mut self,
        geom_name: &str,
    ) -> Result<[f64; 7], RoboticsImportError> {
        Ok(se3_to_flat7(self.geom_pose_by_name(geom_name)?))
    }

    /// Compute the current world pose `[px, py, pz, qw, qx, qy, qz]` of a named `<site>`.
    pub fn site_pose_flat_by_name(
        &mut self,
        site_name: &str,
    ) -> Result<[f64; 7], RoboticsImportError> {
        Ok(se3_to_flat7(self.site_pose_by_name(site_name)?))
    }

    /// Compute the current world pose `[px, py, pz, qw, qx, qy, qz]` of a named `<camera>`.
    pub fn camera_pose_flat_by_name(
        &mut self,
        camera_name: &str,
    ) -> Result<[f64; 7], RoboticsImportError> {
        Ok(se3_to_flat7(self.camera_pose_by_name(camera_name)?))
    }

    /// Update the ambient aerodynamic/hydrodynamic fluid medium from scalar parameters
    /// `(density_kg_m3, viscosity_pa_s, wind_world_m_s)`.
    pub fn set_fluid_medium_params(
        &mut self,
        density_kg_m3: f64,
        viscosity_pa_s: f64,
        wind_world_m_s: [f64; 3],
    ) -> Result<(), RoboticsImportError> {
        let medium = FluidMedium {
            density_kg_m3,
            viscosity_pa_s,
            wind_world_m_s: Vec3::new(wind_world_m_s[0], wind_world_m_s[1], wind_world_m_s[2]),
        };
        Ok(self.world.set_fluid_medium(medium)?)
    }

    /// Inspect the active ambient fluid medium as `(density_kg_m3, viscosity_pa_s, wind_world_m_s)`.
    #[must_use]
    pub fn fluid_medium_params(&self) -> (f64, f64, [f64; 3]) {
        let m = self.world.fluid_medium();
        (
            m.density_kg_m3,
            m.viscosity_pa_s,
            [m.wind_world_m_s.x, m.wind_world_m_s.y, m.wind_world_m_s.z],
        )
    }

    /// Read the current world pose of a named `<body mocap="true">`.
    pub fn mocap_pose_by_name(&self, name: &str) -> Result<Se3, RoboticsImportError> {
        let &mid = self.mocap_index_by_name.get(name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "mocap_body",
                name: name.to_owned(),
            }
        })?;
        Ok(self.world.mocap_pose(mid)?)
    }

    /// Update the live world pose of a named `<body mocap="true">` (`d->mocap_pos` /
    /// `d->mocap_quat`), updating all bound equalities, collision poses, and sensor scene mounts.
    pub fn set_mocap_pose_by_name(
        &mut self,
        name: &str,
        pose: Se3,
    ) -> Result<(), RoboticsImportError> {
        let &mid = self.mocap_index_by_name.get(name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "mocap_body",
                name: name.to_owned(),
            }
        })?;
        self.world.set_mocap_pose(mid, pose)?;
        self.sync_mocap_sensor_scene()
    }

    /// Teleport a named `<body mocap="true">` and snap its previous pose for episode resets.
    pub fn reset_mocap_pose_by_name(
        &mut self,
        name: &str,
        pose: Se3,
    ) -> Result<(), RoboticsImportError> {
        let &mid = self.mocap_index_by_name.get(name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "mocap_body",
                name: name.to_owned(),
            }
        })?;
        self.world.reset_mocap_pose(mid, pose)?;
        self.sync_mocap_sensor_scene()
    }

    /// Compute the current world pose of a named body (`"world"`, surviving articulated link,
    /// `fusestatic`-welded child body with its exact welded frame offset, or kinematic mocap body).
    pub fn body_pose_by_name(&mut self, body_name: &str) -> Result<Se3, RoboticsImportError> {
        if body_name == "world" {
            return Ok(Se3::identity());
        }
        if let Some(&li) = self.link_index_by_name.get(body_name) {
            return Ok(self.world.body_pose(li)?);
        }
        if let Some(&(li, local_frame)) = self.welded_frame_by_name.get(body_name) {
            let parent_pose = self.world.body_pose(li)?;
            return parent_pose.compose(local_frame).map_err(|_| {
                RoboticsImportError::InvalidParameter {
                    field: "body.pose",
                    detail: format!("non-finite composed pose for welded body {body_name:?}"),
                }
            });
        }
        if let Some(&mid) = self.mocap_index_by_name.get(body_name) {
            return Ok(self.world.mocap_pose(mid)?);
        }
        Err(RoboticsImportError::UnresolvedContactReference {
            context: "body_pose",
            name: body_name.to_owned(),
        })
    }

    /// Compute the current world pose of a named colliding geom (articulated, mocap, or world).
    pub fn geom_pose_by_name(&mut self, geom_name: &str) -> Result<Se3, RoboticsImportError> {
        let &gid = self.geom_id_by_name.get(geom_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "geom_pose",
                name: geom_name.to_owned(),
            }
        })?;
        Ok(self.world.geom_pose(gid)?)
    }

    /// Compute the current world pose of a named `<site>` (articulated, live mocap, or world).
    pub fn site_pose_by_name(&mut self, site_name: &str) -> Result<Se3, RoboticsImportError> {
        let &sidx = self.site_index_by_name.get(site_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "site_pose",
                name: site_name.to_owned(),
            }
        })?;
        let site = self.sensor_bank.scene.sites[sidx];
        match site.body {
            None => Ok(site.local_pose),
            Some(li) => {
                let link_pose = self.world.body_pose(li)?;
                link_pose.compose(site.local_pose).map_err(|_| {
                    RoboticsImportError::InvalidParameter {
                        field: "site.pose",
                        detail: format!("non-finite composed pose for site {site_name:?}"),
                    }
                })
            }
        }
    }

    /// Assemble the world-frame 6D spatial Jacobian (`3×nv` linear + `3×nv` angular) at the
    /// origin of named `body_name` (exact for welded child bodies; all-zero for `"world"` or
    /// kinematic mocap bodies; MuJoCo `mj_jacBody`).
    pub fn body_jacobian_by_name(
        &mut self,
        body_name: &str,
    ) -> Result<SpatialJacobian, RoboticsImportError> {
        if body_name == "world" || self.mocap_index_by_name.contains_key(body_name) {
            return Ok(SpatialJacobian::zeros(self.world.model().dof_count()));
        }
        if let Some(&li) = self.link_index_by_name.get(body_name) {
            return Ok(self.world.body_jacobian(li)?);
        }
        if let Some(&(li, local_frame)) = self.welded_frame_by_name.get(body_name) {
            return Ok(self
                .world
                .point_jacobian_local(li, local_frame.translation())?);
        }
        Err(RoboticsImportError::UnresolvedContactReference {
            context: "body_jacobian",
            name: body_name.to_owned(),
        })
    }

    /// Assemble the world-frame 6D spatial Jacobian at named `<site>` (MuJoCo `mj_jacSite`).
    pub fn site_jacobian_by_name(
        &mut self,
        site_name: &str,
    ) -> Result<SpatialJacobian, RoboticsImportError> {
        let &sidx = self.site_index_by_name.get(site_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "site_jacobian",
                name: site_name.to_owned(),
            }
        })?;
        let site = self.sensor_bank.scene.sites[sidx];
        match site.body {
            None => Ok(SpatialJacobian::zeros(self.world.model().dof_count())),
            Some(li) => Ok(self
                .world
                .point_jacobian_local(li, site.local_pose.translation())?),
        }
    }

    /// Assemble the exact time derivative `dJ/dt` of the 6D spatial Jacobian at named `<site>`
    /// (MuJoCo `mj_jacDot`, for operational-space WBC `x_ddot = J * qacc + J_dot * qvel`).
    pub fn site_jacobian_dot_by_name(
        &mut self,
        site_name: &str,
    ) -> Result<SpatialJacobian, RoboticsImportError> {
        let &sidx = self.site_index_by_name.get(site_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "site_jacobian_dot",
                name: site_name.to_owned(),
            }
        })?;
        let site = self.sensor_bank.scene.sites[sidx];
        match site.body {
            None => Ok(SpatialJacobian::zeros(self.world.model().dof_count())),
            Some(li) => Ok(self
                .world
                .point_jacobian_dot_local(li, site.local_pose.translation())?),
        }
    }

    /// Assemble the world-frame 6D spatial Jacobian at named colliding `<geom>` (MuJoCo `mj_jacGeom`).
    pub fn geom_jacobian_by_name(
        &mut self,
        geom_name: &str,
    ) -> Result<SpatialJacobian, RoboticsImportError> {
        let &gid = self.geom_id_by_name.get(geom_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "geom_jacobian",
                name: geom_name.to_owned(),
            }
        })?;
        Ok(self.world.geom_jacobian(gid)?)
    }

    /// Assemble the `3 × nv` world-frame subtree center-of-mass Jacobian for named articulated body
    /// (MuJoCo `mj_jacSubtreeCom`).
    pub fn subtree_com_jacobian_by_name(
        &mut self,
        body_name: &str,
    ) -> Result<Vec<[f64; 3]>, RoboticsImportError> {
        let &li = self.link_index_by_name.get(body_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "subtree_com_jacobian",
                name: body_name.to_owned(),
            }
        })?;
        Ok(self.world.subtree_com_jacobian(li)?)
    }

    /// Assemble the `3 × nv` centroidal angular momentum matrix `H_G` about `subtree_com[body]`
    /// for named articulated body (MuJoCo `mj_angmomMat`).
    pub fn subtree_angmom_matrix_by_name(
        &mut self,
        body_name: &str,
    ) -> Result<Vec<[f64; 3]>, RoboticsImportError> {
        let &li = self.link_index_by_name.get(body_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "subtree_angmom_matrix",
                name: body_name.to_owned(),
            }
        })?;
        Ok(self.world.subtree_angmom_matrix(li)?)
    }

    /// Evaluate subtree masses, centers of mass, linear velocities, and centroidal angular
    /// momenta across all links (MuJoCo `mj_subtreeVel`).
    pub fn subtree_kinematics(&mut self) -> Result<SubtreeKinematics, RoboticsImportError> {
        Ok(self.world.subtree_kinematics()?)
    }

    /// Assemble the full row-major `nv × nv` symmetric positive-definite mass matrix `M(q)`
    /// including link inertias, joint armature, and reflected tendon armature (MuJoCo `mj_fullM`).
    pub fn full_mass_matrix(&mut self) -> Result<Vec<f64>, RoboticsImportError> {
        Ok(self.world.full_mass_matrix()?)
    }

    /// Solve `M(q) x = rhs` for `x = M(q)⁻¹ rhs` (MuJoCo `mj_solveM`).
    pub fn solve_mass_matrix(&mut self, rhs: &[f64]) -> Result<Vec<f64>, RoboticsImportError> {
        Ok(self.world.solve_mass_matrix(rhs)?)
    }

    /// Evaluate generalized bias forces `qfrc_bias = C(q, v) v + g(q)` including reflected
    /// spatial tendon Coriolis bias (MuJoCo `qfrc_bias`).
    pub fn bias_forces(&mut self) -> Result<Vec<f64>, RoboticsImportError> {
        Ok(self.world.bias_forces()?)
    }

    /// Evaluate smooth inverse dynamics `τ = M(q) qacc + C(q, v) v + g(q)` (MuJoCo `mj_rne`).
    pub fn inverse_dynamics_rne(&mut self, qacc: &[f64]) -> Result<Vec<f64>, RoboticsImportError> {
        Ok(self.world.inverse_dynamics_rne(qacc)?)
    }

    /// Advance the loaded world by `dt_s` under `cmd`.
    pub fn step(
        &mut self,
        dt_s: f64,
        cmd: &WorldCommand,
    ) -> Result<WorldStepReport, RoboticsWorldError> {
        self.world.step(dt_s, cmd)
    }

    /// Attach an electromechanical [`DrivetrainSpec`] (harmonic drive, QDD planetary gearbox,
    /// planetary roller/ball screw with optional triangle-law crank-slider linkage, cycloidal
    /// reducer, or Capstan-wrap tendon) onto a named joint or surviving link body.
    ///
    /// Once attached, [`Self::step_ctrl`], [`Self::step_ctrl_default`],
    /// [`Self::step_ctrl_with_perturb`], and [`Self::step_interactive_frame_ctrl`]
    /// automatically step all attached drivetrains with exact 2x2 Schur-complement implicit
    /// folding, and [`Self::checkpoint_full`] / [`Self::restore_full`] preserve all drivetrain
    /// states 0-ULP bit-identically.
    pub fn add_joint_drivetrain_by_name(
        &mut self,
        joint_or_body_name: &str,
        spec: DrivetrainSpec,
    ) -> Result<usize, RoboticsImportError> {
        let link_index = self
            .joint_link_by_name
            .get(joint_or_body_name)
            .or_else(|| self.link_index_by_name.get(joint_or_body_name))
            .copied()
            .ok_or_else(|| RoboticsImportError::UnresolvedContactReference {
                context: "add_joint_drivetrain",
                name: joint_or_body_name.to_owned(),
            })?;
        let idx = self.world.add_joint_drivetrain(link_index, spec)?;
        self.drivetrain_export_meta.push(None);
        Ok(idx)
    }

    /// Attach a canonical representative real-world actuator preset by name
    /// (see [`DrivetrainSpec::from_preset_name`]) onto a named joint or surviving link body.
    pub fn add_joint_drivetrain_preset_by_name(
        &mut self,
        joint_or_body_name: &str,
        preset_name: &str,
    ) -> Result<usize, RoboticsImportError> {
        let spec = DrivetrainSpec::from_preset_name(preset_name).ok_or_else(|| {
            RoboticsImportError::InvalidParameter {
                field: "preset_name",
                detail: format!(
                    "unknown drivetrain preset {preset_name:?}; expected one of {}",
                    DrivetrainSpec::PRESET_NAMES.join(", ")
                ),
            }
        })?;
        let idx = self.add_joint_drivetrain_by_name(joint_or_body_name, spec)?;
        let base_name = format!("fs_drivetrain:{joint_or_body_name}");
        let mut custom_name = base_name.clone();
        let mut suffix = 2usize;
        while self
            .drivetrain_export_meta
            .iter()
            .flatten()
            .any(|m| m.custom_name == custom_name)
        {
            custom_name = format!("{base_name}#{suffix}");
            suffix += 1;
        }
        if let Some(slot) = self.drivetrain_export_meta.get_mut(idx) {
            *slot = Some(DrivetrainExportMeta {
                custom_name,
                preset_name: preset_name.trim().to_ascii_lowercase(),
                base_spec: spec,
            });
        }
        Ok(idx)
    }

    /// Number of electromechanical joint drivetrains attached to [`Self::world`].
    #[must_use]
    pub fn drivetrain_count(&self) -> usize {
        self.world.drivetrain_count()
    }

    /// Inspect an attached [`DrivetrainSpec`] by index.
    #[must_use]
    pub fn drivetrain_spec(&self, idx: usize) -> Option<&DrivetrainSpec> {
        self.world.drivetrain_spec(idx)
    }

    /// Inspect the live [`DrivetrainState`] for drivetrain `idx`.
    #[must_use]
    pub fn drivetrain_state(&self, idx: usize) -> Option<DrivetrainState> {
        self.world.drivetrain_state(idx)
    }

    /// Inspect the last committed [`DrivetrainStepReceipt`] for drivetrain `idx`.
    #[must_use]
    pub fn last_drivetrain_receipt(&self, idx: usize) -> Option<DrivetrainStepReceipt> {
        self.world.last_drivetrain_receipt(idx)
    }

    /// Atomically replace the [`DrivetrainSpec`] for drivetrain `idx` (for sim-to-real
    /// actuator domain randomization or online parameter identification).
    pub fn set_drivetrain_spec(
        &mut self,
        idx: usize,
        spec: DrivetrainSpec,
    ) -> Result<(), RoboticsWorldError> {
        self.world.set_drivetrain_spec(idx, spec)
    }

    /// Store a persistent [`DrivetrainCommand`] for drivetrain `idx` (applied automatically
    /// on every [`Self::step_ctrl`], [`Self::step2_ctrl`], and interactive frame).
    pub fn set_drivetrain_command(
        &mut self,
        idx: usize,
        command: DrivetrainCommand,
    ) -> Result<(), RoboticsWorldError> {
        self.world.set_drivetrain_command(idx, command)
    }

    /// Overwrite the live [`DrivetrainState`] for drivetrain `idx`.
    pub fn set_drivetrain_state(
        &mut self,
        idx: usize,
        state: DrivetrainState,
    ) -> Result<(), RoboticsWorldError> {
        self.world.set_drivetrain_state(idx, state)
    }

    /// Attach a coupled 2-DoF parallel/differential [`DifferentialDrivetrainPair`] onto two
    /// named revolute joints (or surviving link bodies).
    pub fn add_differential_drivetrain_pair_by_names(
        &mut self,
        joint_or_body_a: &str,
        joint_or_body_b: &str,
        pair: DifferentialDrivetrainPair,
    ) -> Result<usize, RoboticsImportError> {
        let link_a = self
            .joint_link_by_name
            .get(joint_or_body_a)
            .or_else(|| self.link_index_by_name.get(joint_or_body_a))
            .copied()
            .ok_or_else(|| RoboticsImportError::UnresolvedContactReference {
                context: "add_differential_drivetrain_pair",
                name: joint_or_body_a.to_owned(),
            })?;
        let link_b = self
            .joint_link_by_name
            .get(joint_or_body_b)
            .or_else(|| self.link_index_by_name.get(joint_or_body_b))
            .copied()
            .ok_or_else(|| RoboticsImportError::UnresolvedContactReference {
                context: "add_differential_drivetrain_pair",
                name: joint_or_body_b.to_owned(),
            })?;
        let idx = self
            .world
            .add_differential_drivetrain_pair(link_a, link_b, pair)?;
        self.differential_drivetrain_export_meta.push(None);
        Ok(idx)
    }

    /// Attach a canonical coupled 2-DoF differential actuator preset by name
    /// (see [`DifferentialDrivetrainPair::PRESET_NAMES`]) onto two named revolute joints.
    pub fn add_differential_drivetrain_preset_by_names(
        &mut self,
        joint_or_body_a: &str,
        joint_or_body_b: &str,
        preset_name: &str,
    ) -> Result<usize, RoboticsImportError> {
        let pair = DifferentialDrivetrainPair::from_preset_name(preset_name).ok_or_else(|| {
            RoboticsImportError::InvalidParameter {
                field: "preset_name",
                detail: format!(
                    "unknown differential drivetrain preset {preset_name:?}; expected one of {}",
                    DifferentialDrivetrainPair::PRESET_NAMES.join(", ")
                ),
            }
        })?;
        let idx = self.add_differential_drivetrain_pair_by_names(joint_or_body_a, joint_or_body_b, pair)?;
        let base_name = format!("fs_differential_drivetrain:{joint_or_body_a},{joint_or_body_b}");
        let mut custom_name = base_name.clone();
        let mut suffix = 2usize;
        while self
            .differential_drivetrain_export_meta
            .iter()
            .flatten()
            .any(|m| m.custom_name == custom_name)
        {
            custom_name = format!("{base_name}#{suffix}");
            suffix += 1;
        }
        if let Some(slot) = self.differential_drivetrain_export_meta.get_mut(idx) {
            *slot = Some(DifferentialDrivetrainExportMeta {
                custom_name,
                preset_name: preset_name.trim().to_ascii_lowercase(),
            });
        }
        Ok(idx)
    }

    /// Number of coupled 2-DoF differential drivetrain pairs attached to [`Self::world`].
    #[must_use]
    pub fn differential_drivetrain_count(&self) -> usize {
        self.world.differential_drivetrain_count()
    }

    /// Inspect an attached [`DifferentialDrivetrainPair`] by pair index.
    #[must_use]
    pub fn differential_drivetrain_pair(&self, idx: usize) -> Option<&DifferentialDrivetrainPair> {
        self.world.differential_drivetrain_pair(idx)
    }

    /// Inspect the live [`DifferentialDrivetrainState`] for pair `idx`.
    #[must_use]
    pub fn differential_drivetrain_state(&self, idx: usize) -> Option<DifferentialDrivetrainState> {
        self.world.differential_drivetrain_state(idx)
    }

    /// Inspect the last committed [`DifferentialDrivetrainReceipt`] for pair `idx`.
    #[must_use]
    pub fn last_differential_drivetrain_receipt(
        &self,
        idx: usize,
    ) -> Option<DifferentialDrivetrainReceipt> {
        self.world.last_differential_drivetrain_receipt(idx)
    }

    /// Store a persistent [`DifferentialDrivetrainCommand`] for pair `idx`.
    pub fn set_differential_drivetrain_command(
        &mut self,
        idx: usize,
        command: DifferentialDrivetrainCommand,
    ) -> Result<(), RoboticsWorldError> {
        self.world
            .set_differential_drivetrain_command(idx, command)
    }

    /// Attach or replace a shared battery pack / regenerative DC bus ([`SharedDcBusSpec`])
    /// initialized at `initial_soc_fraction` in `[0, 1]`.
    pub fn set_shared_dc_bus(
        &mut self,
        spec: SharedDcBusSpec,
        initial_soc_fraction: f64,
    ) -> Result<(), RoboticsWorldError> {
        self.world.set_shared_dc_bus(spec, initial_soc_fraction)?;
        self.shared_dc_bus_export_preset = None;
        Ok(())
    }

    /// Attach a canonical humanoid battery pack preset by name (`"optimus_52v_pack"`,
    /// `"unitree_g1_48v_pack"`) initialized at `initial_soc_fraction` in `[0, 1]`.
    pub fn set_shared_dc_bus_preset(
        &mut self,
        preset_name: &str,
        initial_soc_fraction: f64,
    ) -> Result<(), RoboticsImportError> {
        let spec = SharedDcBusSpec::from_preset_name(preset_name).ok_or_else(|| {
            RoboticsImportError::InvalidParameter {
                field: "preset_name",
                detail: format!(
                    "unknown shared DC bus preset {preset_name:?}; expected one of \
                     optimus_52v_pack, unitree_g1_48v_pack"
                ),
            }
        })?;
        self.world.set_shared_dc_bus(spec, initial_soc_fraction)?;
        self.shared_dc_bus_export_preset = Some(preset_name.trim().to_ascii_lowercase());
        Ok(())
    }

    /// Overwrite the live [`SharedDcBusState`] on the attached shared DC bus.
    pub fn set_shared_dc_bus_state(
        &mut self,
        state: SharedDcBusState,
    ) -> Result<(), RoboticsWorldError> {
        self.world.set_shared_dc_bus_state(state)
    }

    /// Detach any shared DC battery bus from [`Self::world`].
    pub fn clear_shared_dc_bus(&mut self) {
        self.world.clear_shared_dc_bus();
        self.shared_dc_bus_export_preset = None;
    }

    /// Inspect the attached [`SharedDcBusSpec`], if any.
    #[must_use]
    pub fn shared_dc_bus_spec(&self) -> Option<&SharedDcBusSpec> {
        self.world.shared_dc_bus_spec()
    }

    /// Inspect the live [`SharedDcBusState`], if attached.
    #[must_use]
    pub fn shared_dc_bus_state(&self) -> Option<SharedDcBusState> {
        self.world.shared_dc_bus_state()
    }

    /// Inspect the last committed [`SharedDcBusReceipt`], if attached and stepped.
    #[must_use]
    pub fn last_shared_dc_bus_receipt(&self) -> Option<SharedDcBusReceipt> {
        self.world.last_shared_dc_bus_receipt()
    }

    /// Compute the exact signed geometric surface distance and closest-point witness pair
    /// `fromto[6]` between two named colliding geoms up to cutoff `distmax >= 0`
    /// (MuJoCo `mj_geomDistance`, non-mutating).
    pub fn geom_distance_by_name(
        &mut self,
        geom_a: &str,
        geom_b: &str,
        distmax: f64,
    ) -> Result<GeomDistanceOutcome, RoboticsImportError> {
        let &ga = self.geom_id_by_name.get(geom_a).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "geom_distance",
                name: geom_a.to_owned(),
            }
        })?;
        let &gb = self.geom_id_by_name.get(geom_b).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "geom_distance",
                name: geom_b.to_owned(),
            }
        })?;
        Ok(self.world.geom_distance(ga, gb, distmax)?)
    }

    /// Compute the minimum signed geometric surface distance and closest-point witness pair
    /// between two named bodies (`"world"`, surviving body name, or welded child body name)
    /// up to cutoff `distmax >= 0` (MuJoCo `mj_objectDistance`, non-mutating).
    pub fn body_distance(
        &mut self,
        body_a: &str,
        body_b: &str,
        distmax: f64,
    ) -> Result<ObjectDistanceOutcome, RoboticsImportError> {
        let resolve = |name: &str| -> Result<Option<usize>, RoboticsImportError> {
            if name == "world" {
                return Ok(None);
            }
            if let Some(&li) = self.link_index_by_name.get(name) {
                return Ok(Some(li));
            }
            if let Some(&li) = self.welded_link_by_name.get(name) {
                return Ok(Some(li));
            }
            Err(RoboticsImportError::UnresolvedContactReference {
                context: "body_distance",
                name: name.to_owned(),
            })
        };
        let la = resolve(body_a)?;
        let lb = resolve(body_b)?;
        Ok(self.world.link_distance(la, lb, distmax)?)
    }

    /// Cast a single rangefinder ray from named `<site>` along its local `+Z` axis
    /// (MuJoCo rangefinder convention, non-mutating), optionally excluding geoms attached
    /// to the site's owning body.
    pub fn raycast_from_site(
        &mut self,
        site_name: &str,
        cutoff_m: f64,
        exclude_site_body: bool,
    ) -> Result<Option<WorldRayHit>, RoboticsImportError> {
        let &sidx = self.site_index_by_name.get(site_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "raycast_from_site",
                name: site_name.to_owned(),
            }
        })?;
        let site = self.sensor_bank.scene.sites[sidx];
        let model = Arc::clone(self.world.model());
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &model,
            base,
            self.world.qpos(),
            self.world.qvel(),
            &mut self.art_ws,
        )?;
        let world_pose = match site.body {
            None => site.local_pose,
            Some(li) => fk.world_from_link[li]
                .compose(site.local_pose)
                .map_err(|_| RoboticsImportError::InvalidParameter {
                    field: "site.pose",
                    detail: format!("failed to compose world pose for site {site_name:?}"),
                })?,
        };
        let t = world_pose.translation();
        let z_world = world_pose
            .rotation()
            .rotate(Vec3::new(0.0, 0.0, 1.0))
            .map_err(|_| RoboticsImportError::InvalidParameter {
                field: "site.rotation",
                detail: format!("failed to rotate +Z axis for site {site_name:?}"),
            })?;
        let mocap_owner = self
            .mocap_sensor_sites
            .iter()
            .find_map(|&(idx, mid, _)| (idx == sidx).then_some(mid));
        if exclude_site_body && let Some(mid) = mocap_owner {
            let nlink = self.world.model().link_count();
            let mask = RayDataFieldMask::DIST | RayDataFieldMask::POINT | RayDataFieldMask::NORMAL;
            let opts = MultiRayOptions {
                include_static: true,
                exclude_body: Some((1 + nlink + mid) as u32),
                cutoff: cutoff_m,
                field_mask: mask,
                ..MultiRayOptions::DEFAULT
            };
            let mut ws = MultiRayWorkspace::with_capacity(self.world.geom_count());
            let mut out = MultiRayOutput::with_capacity(1, mask);
            self.world.multi_raycast(
                [t.x, t.y, t.z],
                &[[z_world.x, z_world.y, z_world.z]],
                &opts,
                &mut ws,
                &mut out,
            )?;
            let gid_i32 = *out.geom_ids().first().unwrap_or(&-1);
            if gid_i32 < 0 {
                return Ok(None);
            }
            let distance_m = out.distance(0).unwrap_or(-1.0);
            if !(distance_m.is_finite() && distance_m >= 0.0) {
                return Ok(None);
            }
            return Ok(Some(WorldRayHit {
                geom_id: gid_i32 as usize,
                link_index: self.world.geom_link(gid_i32 as usize),
                distance_m,
                point_world: out.point(0).unwrap_or([0.0; 3]),
                normal_world: out.normal(0).unwrap_or([0.0; 3]),
            }));
        }
        let exclude = if exclude_site_body { site.body } else { None };
        Ok(self.world.raycast(
            [t.x, t.y, t.z],
            [z_world.x, z_world.y, z_world.z],
            cutoff_m,
            exclude,
            true,
        )?)
    }

    /// Look up a named `<custom><numeric name="..." data="..."/>` array.
    #[must_use]
    pub fn custom_numeric(&self, name: &str) -> Option<&[f64]> {
        self.custom
            .numeric
            .iter()
            .find(|n| n.name == name)
            .map(|n| n.data.as_slice())
    }

    /// Look up a named `<custom><text name="..." data="..."/>` string.
    #[must_use]
    pub fn custom_text(&self, name: &str) -> Option<&str> {
        self.custom
            .text
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.data.as_str())
    }

    /// Look up a named `<custom><tuple name="...">...</tuple>` element slice.
    #[must_use]
    pub fn custom_tuple(&self, name: &str) -> Option<&[fs_io::mjcf::MjcfCustomTupleElement]> {
        self.custom
            .tuple
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.elements.as_slice())
    }

    /// Inspect static metadata (tracking mode, target body, `fovy`, stereo `ipd_m`,
    /// `orthographic`, authored `resolution`) of named MJCF `<camera>`.
    pub fn camera_info_by_name(
        &self,
        camera_name: &str,
    ) -> Result<SceneCameraInfo, RoboticsImportError> {
        let &cidx = self.camera_index_by_name.get(camera_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "camera_info_by_name",
                name: camera_name.to_owned(),
            }
        })?;
        let meta = &self.camera_meta[cidx];
        Ok(SceneCameraInfo {
            name: meta.name.clone(),
            mode: meta.mode,
            target_body: meta.target_body.clone(),
            fovy_rad: meta.fovy_rad,
            ipd_m: meta.ipd_m,
            orthographic: meta.orthographic,
            projection: meta.projection,
            distortion: meta.distortion,
            resolution: meta.resolution,
            output: meta.output.clone(),
        })
    }

    /// Resolve the current world pose `T_world_from_camera` of named MJCF `<camera>`,
    /// honoring all five MuJoCo tracking modes (`Fixed`, `Track`, `TrackCom`,
    /// `TargetBody`, `TargetBodyCom`, cf. MuJoCo `mj_camlight`).
    pub fn camera_pose_by_name(&mut self, camera_name: &str) -> Result<Se3, RoboticsImportError> {
        let &cidx = self.camera_index_by_name.get(camera_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "camera_pose_by_name",
                name: camera_name.to_owned(),
            }
        })?;
        self.resolve_camera_pose_by_index(cidx, camera_name)
    }

    fn resolve_camera_pose_by_index(
        &mut self,
        cidx: usize,
        camera_name: &str,
    ) -> Result<Se3, RoboticsImportError> {
        let cam = self.sensor_bank.scene.cameras[cidx];
        let meta = self.camera_meta[cidx].clone();
        let model = Arc::clone(self.world.model());
        let base = BaseState::stationary(Se3::identity());
        let fk = forward_kinematics_into(
            &model,
            base,
            self.world.qpos(),
            self.world.qvel(),
            &mut self.art_ws,
        )?;
        let world_from_link = fk.world_from_link.to_vec();

        // Fixed-mode base pose: compose live mocap world pose directly so even callers
        // mutating `self.world.set_mocap_pose(...)` directly observe exact live camera poses.
        let base_world_pose = match (cam.body, meta.mocap_body) {
            (Some(li), _) => world_from_link[li].compose(cam.local_pose).map_err(|_| {
                RoboticsImportError::InvalidParameter {
                    field: "camera.pose",
                    detail: format!("failed to compose world pose for camera {camera_name:?}"),
                }
            })?,
            (None, Some(mid)) => self
                .world
                .mocap_pose(mid)?
                .compose(meta.local_pose_in_body)
                .map_err(|_| RoboticsImportError::InvalidParameter {
                    field: "camera.pose",
                    detail: format!("failed to compose mocap world pose for camera {camera_name:?}"),
                })?,
            (None, None) => cam.local_pose,
        };

        match meta.mode {
            CameraTrackingMode::Fixed => Ok(base_world_pose),
            CameraTrackingMode::Track => {
                let body_pos = match (cam.body, meta.mocap_body) {
                    (Some(li), _) => world_from_link[li].translation(),
                    (None, Some(mid)) => self.world.mocap_pose(mid)?.translation(),
                    (None, None) => Vec3::new(0.0, 0.0, 0.0),
                };
                let off = meta.init_body_offset_world;
                Se3::from_parts(
                    meta.init_world_rot,
                    Vec3::new(body_pos.x + off.x, body_pos.y + off.y, body_pos.z + off.z),
                )
                .map_err(|_| RoboticsImportError::InvalidParameter {
                    field: "camera.pose",
                    detail: format!("non-finite tracked pose for camera {camera_name:?}"),
                })
            }
            CameraTrackingMode::TrackCom => {
                let (sub_coms, world_com) = subtree_coms_from_fk(&model, &world_from_link)?;
                let com = match (cam.body, meta.mocap_body) {
                    (Some(li), _) => sub_coms[li],
                    (None, Some(mid)) => {
                        let t = self.world.mocap_pose(mid)?.translation();
                        [t.x, t.y, t.z]
                    }
                    (None, None) => world_com,
                };
                let off = meta.init_com_offset_world;
                Se3::from_parts(
                    meta.init_world_rot,
                    Vec3::new(com[0] + off.x, com[1] + off.y, com[2] + off.z),
                )
                .map_err(|_| RoboticsImportError::InvalidParameter {
                    field: "camera.pose",
                    detail: format!("non-finite trackcom pose for camera {camera_name:?}"),
                })
            }
            CameraTrackingMode::TargetBody | CameraTrackingMode::TargetBodyCom => {
                let Some(ref target_name) = meta.target_body else {
                    return Ok(base_world_pose);
                };
                let target_pos = if meta.mode == CameraTrackingMode::TargetBody {
                    let tp = self.body_pose_by_name(target_name)?.translation();
                    [tp.x, tp.y, tp.z]
                } else {
                    let (sub_coms, world_com) = subtree_coms_from_fk(&model, &world_from_link)?;
                    if target_name == "world" {
                        world_com
                    } else if let Some(&li) = self
                        .link_index_by_name
                        .get(target_name)
                        .or_else(|| self.welded_link_by_name.get(target_name))
                    {
                        sub_coms[li]
                    } else if let Some(&mid) = self.mocap_index_by_name.get(target_name) {
                        let tp = self.world.mocap_pose(mid)?.translation();
                        [tp.x, tp.y, tp.z]
                    } else {
                        return Err(RoboticsImportError::UnresolvedContactReference {
                            context: "camera.target",
                            name: target_name.clone(),
                        });
                    }
                };
                let cam_pos = base_world_pose.translation();
                let rot = look_at_camera_rotation(
                    [cam_pos.x, cam_pos.y, cam_pos.z],
                    target_pos,
                    base_world_pose.rotation(),
                )?;
                Se3::from_parts(rot, cam_pos).map_err(|_| RoboticsImportError::InvalidParameter {
                    field: "camera.pose",
                    detail: format!("non-finite target-tracking pose for camera {camera_name:?}"),
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_camera_at_pose(
        &mut self,
        cidx: usize,
        camera_name: &str,
        world_pose: Se3,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<CameraFrame, RoboticsImportError> {
        let (frame, _) = self.render_camera_at_pose_internal(
            cidx,
            camera_name,
            world_pose,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            CameraRenderOptions::default(),
            false,
        )?;
        Ok(frame)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity, clippy::too_many_lines)]
    fn render_camera_at_pose_internal(
        &mut self,
        cidx: usize,
        camera_name: &str,
        world_pose: Se3,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
        render_opts: CameraRenderOptions,
        return_rays: bool,
    ) -> Result<
        (
            CameraFrame,
            Option<([f64; 3], [f64; 3], Option<u32>, Vec<[f64; 3]>, Vec<[f64; 3]>)>,
        ),
        RoboticsImportError,
    > {
        let cam = self.sensor_bank.scene.cameras[cidx];
        let meta = self.camera_meta[cidx].clone();
        let t = world_pose.translation();
        let q = *world_pose.rotation().as_quat();
        let cpose = ColliderPose::from_quaternion([t.x, t.y, t.z], [q.w, q.x, q.y, q.z])
            .map_err(|_| RoboticsImportError::InvalidParameter {
                field: "camera.pose",
                detail: format!("non-finite or degenerate pose for camera {camera_name:?}"),
            })?;
        let cam_z_vec = world_pose
            .rotation()
            .rotate(Vec3::new(0.0, 0.0, 1.0))
            .map_err(|_| RoboticsImportError::InvalidParameter {
                field: "camera.rotation",
                detail: format!("failed to rotate camera Z axis for {camera_name:?}"),
            })?;
        let ray_cam = meta.to_ray_camera_spec(width, height)?;
        let is_ortho = meta.orthographic || meta.projection == MjcfCameraProjection::Orthographic;

        let want_depth = mask.contains(CameraOutputMask::DEPTH);
        let want_dist = mask.contains(CameraOutputMask::DISTANCE);
        let want_norm = mask.contains(CameraOutputMask::NORMAL);
        let want_seg = mask.contains(CameraOutputMask::SEGMENTATION);
        let want_rgb = mask.contains(CameraOutputMask::RGB);
        let want_flow = mask.contains(CameraOutputMask::OPTICAL_FLOW);

        let has_scene_lights = self.light_meta.iter().any(|lm| lm.light.active);
        let need_hit_pos = want_flow || (want_rgb && (has_scene_lights || !self.textures.is_empty()));

        let npix = (width as usize).saturating_mul(height as usize);
        let mut ray_mask = RayDataFieldMask::EMPTY;
        if want_depth {
            ray_mask = ray_mask | RayDataFieldMask::DEPTH;
        }
        if want_dist || need_hit_pos {
            ray_mask = ray_mask | RayDataFieldMask::DIST;
        }
        if want_norm || want_rgb {
            ray_mask = ray_mask | RayDataFieldMask::NORMAL;
        }

        let nlinks = self.world.model().link_count();
        let exclude_body = if exclude_camera_body {
            match (cam.body, meta.mocap_body) {
                (Some(li), _) => Some((li + 1) as u32),
                (None, Some(mid)) => Some((1 + nlinks + mid) as u32),
                (None, None) => None,
            }
        } else {
            None
        };
        let opts = MultiRayOptions {
            include_static: true,
            exclude_body,
            cutoff: cutoff_m,
            field_mask: ray_mask,
            camera_depth_axis: Some(([t.x, t.y, t.z], [cam_z_vec.x, cam_z_vec.y, cam_z_vec.z])),
            optical_policy: render_opts.optical_policy,
            ..MultiRayOptions::DEFAULT
        };
        let mut ws = MultiRayWorkspace::with_capacity(self.world.geom_count());
        let mut out = MultiRayOutput::with_capacity(npix, ray_mask);
        let mut origins = Vec::new();
        let mut dirs = Vec::with_capacity(npix);
        if is_ortho {
            origins.reserve(npix);
            generate_camera_rays_into(&ray_cam, &cpose, &mut origins, &mut dirs)
                .map_err(|e| RoboticsImportError::World(RoboticsWorldError::RayBatch(e)))?;
            self.world
                .multi_raycast_per_origin(&origins, &dirs, &opts, &mut ws, &mut out)?;
        } else {
            generate_camera_directions_into(&ray_cam, &cpose, &mut dirs)
                .map_err(|e| RoboticsImportError::World(RoboticsWorldError::RayBatch(e)))?;
            self.world
                .multi_raycast([t.x, t.y, t.z], &dirs, &opts, &mut ws, &mut out)?;
        }

        let need_fk = want_flow || (want_rgb && has_scene_lights);
        let (world_from_link, link_lin_vel_w, link_ang_vel_w) = if need_fk {
            let model = Arc::clone(self.world.model());
            let fk = forward_kinematics_into(
                &model,
                BaseState::stationary(Se3::identity()),
                self.world.qpos(),
                self.world.qvel(),
                &mut self.art_ws,
            )?;
            let wfl = fk.world_from_link.to_vec();
            let mut lin_w = Vec::with_capacity(nlinks);
            let mut ang_w = Vec::with_capacity(nlinks);
            for li in 0..nlinks {
                let rot = wfl[li].rotation();
                let tw = fk.body_twist[li];
                let vw = rot.rotate(tw.linear).unwrap_or(Vec3::new(0.0, 0.0, 0.0));
                let ww = rot.rotate(tw.angular).unwrap_or(Vec3::new(0.0, 0.0, 0.0));
                lin_w.push([vw.x, vw.y, vw.z]);
                ang_w.push([ww.x, ww.y, ww.z]);
            }
            (wfl, lin_w, ang_w)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let (cam_lin_vel_w, cam_ang_vel_w) = if want_flow {
            if let Some(li) = cam.body {
                let bp = world_from_link[li].translation();
                let r_bc = [t.x - bp.x, t.y - bp.y, t.z - bp.z];
                let w = link_ang_vel_w[li];
                let v0 = link_lin_vel_w[li];
                match meta.mode {
                    CameraTrackingMode::Fixed => (
                        [
                            v0[0] + (w[1] * r_bc[2] - w[2] * r_bc[1]),
                            v0[1] + (w[2] * r_bc[0] - w[0] * r_bc[2]),
                            v0[2] + (w[0] * r_bc[1] - w[1] * r_bc[0]),
                        ],
                        w,
                    ),
                    CameraTrackingMode::Track => (v0, [0.0; 3]),
                    _ => (
                        [
                            v0[0] + (w[1] * r_bc[2] - w[2] * r_bc[1]),
                            v0[1] + (w[2] * r_bc[0] - w[0] * r_bc[2]),
                            v0[2] + (w[0] * r_bc[1] - w[1] * r_bc[0]),
                        ],
                        [0.0; 3],
                    ),
                }
            } else {
                ([0.0; 3], [0.0; 3])
            }
        } else {
            ([0.0; 3], [0.0; 3])
        };

        struct ResolvedLight {
            light_type: MjcfLightType,
            pos_w: [f64; 3],
            dir_w: [f64; 3],
            castshadow: bool,
            diffuse: [f64; 3],
            ambient: [f64; 3],
            specular: [f64; 3],
            attenuation: [f64; 3],
            cos_cutoff: f64,
            exponent: f64,
            intensity: f64,
            range: f64,
        }
        let mut resolved_lights: Vec<ResolvedLight> = Vec::new();
        if want_rgb && has_scene_lights {
            let model = Arc::clone(self.world.model());
            let (sub_coms, world_com) = subtree_coms_from_fk(&model, &world_from_link)?;
            let light_meta = self.light_meta.clone();
            for lm in &light_meta {
                let l = &lm.light;
                if !l.active {
                    continue;
                }
                let (base_pos, base_dir) = match (l.link_index, l.mocap_body) {
                    (Some(li), _) => {
                        let wp = world_from_link[li]
                            .transform_point(Vec3::new(
                                l.pos_in_link[0],
                                l.pos_in_link[1],
                                l.pos_in_link[2],
                            ))
                            .unwrap_or(Vec3::new(0.0, 0.0, 0.0));
                        let wd = world_from_link[li]
                            .rotation()
                            .rotate(Vec3::new(
                                l.dir_in_link[0],
                                l.dir_in_link[1],
                                l.dir_in_link[2],
                            ))
                            .unwrap_or(Vec3::new(0.0, 0.0, -1.0));
                        ([wp.x, wp.y, wp.z], [wd.x, wd.y, wd.z])
                    }
                    (None, Some(mid)) => {
                        let mp = self.world.mocap_pose(mid)?;
                        let wp = mp
                            .transform_point(Vec3::new(
                                l.pos_in_link[0],
                                l.pos_in_link[1],
                                l.pos_in_link[2],
                            ))
                            .unwrap_or(Vec3::new(0.0, 0.0, 0.0));
                        let wd = mp
                            .rotation()
                            .rotate(Vec3::new(
                                l.dir_in_link[0],
                                l.dir_in_link[1],
                                l.dir_in_link[2],
                            ))
                            .unwrap_or(Vec3::new(0.0, 0.0, -1.0));
                        ([wp.x, wp.y, wp.z], [wd.x, wd.y, wd.z])
                    }
                    (None, None) => (l.pos_in_link, l.dir_in_link),
                };
                let (pos_w, raw_dir_w) = match lm.mode {
                    CameraTrackingMode::Fixed => (base_pos, base_dir),
                    CameraTrackingMode::Track => {
                        let bp = match (l.link_index, l.mocap_body) {
                            (Some(li), _) => {
                                let p = world_from_link[li].translation();
                                [p.x, p.y, p.z]
                            }
                            (None, Some(mid)) => {
                                let p = self.world.mocap_pose(mid)?.translation();
                                [p.x, p.y, p.z]
                            }
                            (None, None) => [0.0; 3],
                        };
                        (
                            [
                                bp[0] + lm.init_body_offset_world[0],
                                bp[1] + lm.init_body_offset_world[1],
                                bp[2] + lm.init_body_offset_world[2],
                            ],
                            lm.init_world_dir,
                        )
                    }
                    CameraTrackingMode::TrackCom => {
                        let c = match (l.link_index, l.mocap_body) {
                            (Some(li), _) => sub_coms[li],
                            (None, Some(mid)) => {
                                let p = self.world.mocap_pose(mid)?.translation();
                                [p.x, p.y, p.z]
                            }
                            (None, None) => world_com,
                        };
                        (
                            [
                                c[0] + lm.init_com_offset_world[0],
                                c[1] + lm.init_com_offset_world[1],
                                c[2] + lm.init_com_offset_world[2],
                            ],
                            lm.init_world_dir,
                        )
                    }
                    CameraTrackingMode::TargetBody | CameraTrackingMode::TargetBodyCom => {
                        let target_pos = l.target.as_deref().and_then(|tn| {
                            if lm.mode == CameraTrackingMode::TargetBody {
                                self.body_pose_by_name(tn)
                                    .ok()
                                    .map(|p| [p.translation().x, p.translation().y, p.translation().z])
                            } else if tn == "world" {
                                Some(world_com)
                            } else if let Some(&li) = self
                                .link_index_by_name
                                .get(tn)
                                .or_else(|| self.welded_link_by_name.get(tn))
                            {
                                Some(sub_coms[li])
                            } else {
                                self.mocap_index_by_name.get(tn).and_then(|&mid| {
                                    self.world.mocap_pose(mid).ok().map(|p| {
                                        [p.translation().x, p.translation().y, p.translation().z]
                                    })
                                })
                            }
                        });
                        if let Some(tp) = target_pos {
                            (
                                base_pos,
                                [tp[0] - base_pos[0], tp[1] - base_pos[1], tp[2] - base_pos[2]],
                            )
                        } else {
                            (base_pos, base_dir)
                        }
                    }
                };
                let dlen = (raw_dir_w[0] * raw_dir_w[0]
                    + raw_dir_w[1] * raw_dir_w[1]
                    + raw_dir_w[2] * raw_dir_w[2])
                    .sqrt();
                let dir_w = if dlen > 1.0e-12 {
                    [raw_dir_w[0] / dlen, raw_dir_w[1] / dlen, raw_dir_w[2] / dlen]
                } else {
                    [0.0, 0.0, -1.0]
                };
                resolved_lights.push(ResolvedLight {
                    light_type: l.light_type,
                    pos_w,
                    dir_w,
                    castshadow: l.castshadow,
                    diffuse: l.diffuse,
                    ambient: l.ambient,
                    specular: l.specular,
                    attenuation: l.attenuation,
                    cos_cutoff: det::cos(l.cutoff_deg.clamp(0.0, 180.0).to_radians()),
                    exponent: l.exponent.max(0.0),
                    intensity: l.intensity.max(0.0),
                    range: l.range.max(0.0),
                });
            }
        }

        let geom_inv_pose: Vec<Option<Se3>> = if want_rgb && !self.textures.is_empty() {
            let ng = self.world.geom_count();
            let mut invs = Vec::with_capacity(ng);
            for gid in 0..ng {
                invs.push(self.world.geom_pose(gid).ok().and_then(|p| p.inverse().ok()));
            }
            invs
        } else {
            Vec::new()
        };

        let skybox_tex = if want_rgb {
            self.textures.values().find(|tx| tx.tex_type == "skybox").cloned()
        } else {
            None
        };

        let mut depth_m = if want_depth {
            Vec::with_capacity(npix)
        } else {
            Vec::new()
        };
        let mut distance_m = if want_dist {
            Vec::with_capacity(npix)
        } else {
            Vec::new()
        };
        let mut normals_flat = if want_norm {
            Vec::with_capacity(npix * 3)
        } else {
            Vec::new()
        };
        let mut geom_ids = if want_seg {
            Vec::with_capacity(npix)
        } else {
            Vec::new()
        };
        let mut body_ids = if want_seg {
            Vec::with_capacity(npix)
        } else {
            Vec::new()
        };
        let mut rgb_u8 = if want_rgb {
            Vec::with_capacity(npix * 3)
        } else {
            Vec::new()
        };
        let mut optical_flow_px_s = if want_flow {
            Vec::with_capacity(npix * 2)
        } else {
            Vec::new()
        };

        let sky_len = (0.35_f64 * 0.35 + 0.45 * 0.45 + 0.82 * 0.82).sqrt();
        let l_sky = [0.35 / sky_len, 0.45 / sky_len, 0.82 / sky_len];
        let bg_rgb = [24_u8, 28_u8, 36_u8];

        let mut shadow_ws = MultiRayWorkspace::with_capacity(self.world.geom_count());
        let mut shadow_out = MultiRayOutput::with_capacity(1, RayDataFieldMask::DIST);
        let hit_gids = out.geom_ids().to_vec();

        for i in 0..npix {
            let gid_i32 = hit_gids[i];
            let hit = gid_i32 >= 0;
            let raw_dist = if hit {
                out.distance(i).unwrap_or(-1.0)
            } else {
                -1.0
            };
            let ray_orig = if is_ortho {
                origins[i]
            } else {
                [t.x, t.y, t.z]
            };
            let d = dirs[i];
            let hit_p = if hit && raw_dist >= 0.0 {
                [
                    ray_orig[0] + raw_dist * d[0],
                    ray_orig[1] + raw_dist * d[1],
                    ray_orig[2] + raw_dist * d[2],
                ]
            } else {
                [0.0; 3]
            };

            if want_depth {
                let mut z = if hit {
                    out.depth(i).unwrap_or(-1.0)
                } else {
                    -1.0
                };
                if hit
                    && z > 0.0
                    && (render_opts.depth_noise_std_m > 0.0 || render_opts.depth_noise_quad_m > 0.0)
                {
                    let sigma = render_opts.depth_noise_std_m + render_opts.depth_noise_quad_m * z * z;
                    let (g0, _) = philox_gaussian_pair(
                        render_opts.noise_seed,
                        render_opts.frame_index,
                        i as u32,
                        0,
                    );
                    z = (z + sigma * g0).max(1.0e-6);
                }
                depth_m.push(z);
            }
            if want_dist {
                distance_m.push(raw_dist);
            }
            let normal = if hit {
                out.normal(i).unwrap_or([0.0; 3])
            } else {
                [0.0; 3]
            };
            if want_norm {
                normals_flat.extend_from_slice(&normal);
            }
            let bid = if hit {
                self.world
                    .geom_body_id(gid_i32 as usize)
                    .map_or(-1, |b| b as i32)
            } else {
                -1
            };
            if want_seg {
                geom_ids.push(gid_i32);
                body_ids.push(bid);
            }
            if want_flow {
                if hit && raw_dist >= 0.0 {
                    let point_vel_w = if bid > 0 && (bid as usize) <= nlinks {
                        let li = (bid as usize) - 1;
                        let bp = world_from_link[li].translation();
                        let r = [hit_p[0] - bp.x, hit_p[1] - bp.y, hit_p[2] - bp.z];
                        let w = link_ang_vel_w[li];
                        let v0 = link_lin_vel_w[li];
                        [
                            v0[0] + (w[1] * r[2] - w[2] * r[1]),
                            v0[1] + (w[2] * r[0] - w[0] * r[2]),
                            v0[2] + (w[0] * r[1] - w[1] * r[0]),
                        ]
                    } else {
                        [0.0; 3]
                    };
                    let flow = project_point_velocity_camera(
                        &ray_cam,
                        &cpose,
                        hit_p,
                        point_vel_w,
                        cam_lin_vel_w,
                        cam_ang_vel_w,
                    )
                    .ok()
                    .flatten()
                    .unwrap_or([0.0, 0.0]);
                    optical_flow_px_s.extend_from_slice(&flow);
                } else {
                    optical_flow_px_s.extend_from_slice(&[0.0, 0.0]);
                }
            }
            if want_rgb {
                let mut rgb_f = if hit {
                    let gid = gid_i32 as usize;
                    let mut albedo = [
                        self.geom_rgba.get(gid).map_or(0.7, |c| c[0]).clamp(0.0, 1.0),
                        self.geom_rgba.get(gid).map_or(0.7, |c| c[1]).clamp(0.0, 1.0),
                        self.geom_rgba.get(gid).map_or(0.7, |c| c[2]).clamp(0.0, 1.0),
                    ];
                    let mat_opt = self
                        .geom_material
                        .get(gid)
                        .and_then(|m| m.as_deref())
                        .and_then(|name| self.materials.get(name));
                    let mut metallic = 0.0_f64;
                    let mut roughness = 0.55_f64;
                    let mut emission = 0.0_f64;
                    let mut has_pbr_params = false;
                    if let Some(mat) = mat_opt {
                        if let Some(m) = mat.metallic {
                            metallic = m.clamp(0.0, 1.0);
                            has_pbr_params = true;
                        }
                        if let Some(r) = mat.roughness {
                            roughness = r.clamp(0.04, 1.0);
                            has_pbr_params = true;
                        } else if let Some(s) = mat.shininess {
                            roughness = (1.0 - s.clamp(0.0, 1.0)).clamp(0.08, 1.0);
                            has_pbr_params = true;
                        }
                        if let Some(e) = mat.emission {
                            emission = e.max(0.0);
                        }
                        if let Some(tex_name) = mat.texture.as_deref()
                            && let Some(tex) = self.textures.get(tex_name)
                        {
                            let local_p = geom_inv_pose
                                .get(gid)
                                .and_then(|inv| *inv)
                                .and_then(|inv| {
                                    inv.transform_point(Vec3::new(hit_p[0], hit_p[1], hit_p[2])).ok()
                                })
                                .map_or(hit_p, |p| [p.x, p.y, p.z]);
                            let tex_rgb = sample_procedural_texture(
                                tex,
                                local_p,
                                normal,
                                mat.texrepeat.unwrap_or([1.0, 1.0]),
                            );
                            albedo[0] *= tex_rgb[0];
                            albedo[1] *= tex_rgb[1];
                            albedo[2] *= tex_rgb[2];
                        }
                    }

                    if !resolved_lights.is_empty() {
                        let v_dir = [-d[0], -d[1], -d[2]];
                        let n_dot_v_raw =
                            normal[0] * v_dir[0] + normal[1] * v_dir[1] + normal[2] * v_dir[2];
                        let n = if n_dot_v_raw >= 0.0 {
                            normal
                        } else {
                            [-normal[0], -normal[1], -normal[2]]
                        };
                        let n_dot_v = n_dot_v_raw.abs().max(1.0e-4);
                        let mut accum = [
                            albedo[0] * emission,
                            albedo[1] * emission,
                            albedo[2] * emission,
                        ];
                        let f0 = [
                            0.04 * (1.0 - metallic) + albedo[0] * metallic,
                            0.04 * (1.0 - metallic) + albedo[1] * metallic,
                            0.04 * (1.0 - metallic) + albedo[2] * metallic,
                        ];
                        let alpha = roughness * roughness;
                        let a2 = alpha * alpha;
                        let k_g = (roughness + 1.0) * (roughness + 1.0) * 0.125;
                        let g_v = n_dot_v / (n_dot_v * (1.0 - k_g) + k_g);

                        for rl in &resolved_lights {
                            for c in 0..3 {
                                accum[c] += albedo[c] * rl.ambient[c] * rl.intensity;
                            }
                            let (l_dir, atten, shadow_cutoff) = match rl.light_type {
                                MjcfLightType::Directional => {
                                    ([-rl.dir_w[0], -rl.dir_w[1], -rl.dir_w[2]], 1.0, cutoff_m)
                                }
                                MjcfLightType::Point | MjcfLightType::Spot => {
                                    let to_l = [
                                        rl.pos_w[0] - hit_p[0],
                                        rl.pos_w[1] - hit_p[1],
                                        rl.pos_w[2] - hit_p[2],
                                    ];
                                    let dist = (to_l[0] * to_l[0]
                                        + to_l[1] * to_l[1]
                                        + to_l[2] * to_l[2])
                                        .sqrt();
                                    if dist <= 1.0e-12 || (rl.range > 0.0 && dist > rl.range) {
                                        continue;
                                    }
                                    let l_u = [to_l[0] / dist, to_l[1] / dist, to_l[2] / dist];
                                    let denom = rl.attenuation[0]
                                        + rl.attenuation[1] * dist
                                        + rl.attenuation[2] * dist * dist;
                                    let mut att = if denom > 1.0e-12 { 1.0 / denom } else { 1.0 };
                                    if rl.light_type == MjcfLightType::Spot {
                                        let cos_spot = -(l_u[0] * rl.dir_w[0]
                                            + l_u[1] * rl.dir_w[1]
                                            + l_u[2] * rl.dir_w[2]);
                                        if cos_spot < rl.cos_cutoff {
                                            continue;
                                        }
                                        if rl.exponent > 0.0 {
                                            att *= det::pow(cos_spot.clamp(0.0, 1.0), rl.exponent);
                                        }
                                    }
                                    (l_u, att, (dist - 1.0e-4).max(0.0))
                                }
                            };
                            let n_dot_l = n[0] * l_dir[0] + n[1] * l_dir[1] + n[2] * l_dir[2];
                            if n_dot_l <= 0.0 {
                                continue;
                            }
                            if render_opts.enable_shadows && rl.castshadow && shadow_cutoff > 1.0e-5
                            {
                                let shadow_origin = [
                                    hit_p[0] + 1.0e-4 * n[0],
                                    hit_p[1] + 1.0e-4 * n[1],
                                    hit_p[2] + 1.0e-4 * n[2],
                                ];
                                let s_opts = MultiRayOptions {
                                    include_static: true,
                                    exclude_body: None,
                                    cutoff: shadow_cutoff,
                                    field_mask: RayDataFieldMask::DIST,
                                    ..MultiRayOptions::DEFAULT
                                };
                                let _ = self.world.multi_raycast(
                                    shadow_origin,
                                    &[l_dir],
                                    &s_opts,
                                    &mut shadow_ws,
                                    &mut shadow_out,
                                );
                                if shadow_out.geom_ids().first().copied().unwrap_or(-1) >= 0 {
                                    continue;
                                }
                            }
                            let h_raw = [v_dir[0] + l_dir[0], v_dir[1] + l_dir[1], v_dir[2] + l_dir[2]];
                            let h_len = (h_raw[0] * h_raw[0]
                                + h_raw[1] * h_raw[1]
                                + h_raw[2] * h_raw[2])
                                .sqrt();
                            let h_dir = if h_len > 1.0e-12 {
                                [h_raw[0] / h_len, h_raw[1] / h_len, h_raw[2] / h_len]
                            } else {
                                n
                            };
                            let n_dot_h =
                                (n[0] * h_dir[0] + n[1] * h_dir[1] + n[2] * h_dir[2]).max(0.0);
                            let v_dot_h =
                                (v_dir[0] * h_dir[0] + v_dir[1] * h_dir[1] + v_dir[2] * h_dir[2])
                                    .clamp(0.0, 1.0);
                            let fresnel_pow = (1.0 - v_dot_h).powi(5);
                            let d_denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
                            let d_ggx =
                                a2 / (core::f64::consts::PI * d_denom * d_denom).max(1.0e-12);
                            let g_l = n_dot_l / (n_dot_l * (1.0 - k_g) + k_g);
                            let spec_geom =
                                (d_ggx * g_v * g_l / (4.0 * n_dot_v * n_dot_l + 1.0e-6)).min(8.0);
                            let scale = atten * rl.intensity * n_dot_l;
                            for c in 0..3 {
                                let fresnel = f0[c] + (1.0 - f0[c]) * fresnel_pow;
                                let kd = (1.0 - fresnel) * (1.0 - metallic);
                                let diff_term = kd * albedo[c] * rl.diffuse[c];
                                let spec_term = if has_pbr_params || rl.specular[c] > 0.0 {
                                    fresnel * spec_geom * rl.specular[c]
                                } else {
                                    0.0
                                };
                                accum[c] += (diff_term + spec_term) * scale;
                            }
                        }
                        [
                            accum[0].clamp(0.0, 1.0) * 255.0,
                            accum[1].clamp(0.0, 1.0) * 255.0,
                            accum[2].clamp(0.0, 1.0) * 255.0,
                        ]
                    } else {
                        let ndotl_head = (-(normal[0] * d[0] + normal[1] * d[1] + normal[2] * d[2]))
                            .abs()
                            .clamp(0.0, 1.0);
                        let ndotl_sky =
                            (normal[0] * l_sky[0] + normal[1] * l_sky[1] + normal[2] * l_sky[2])
                                .max(0.0);
                        let shade = (0.20 + 0.55 * ndotl_head + 0.25 * ndotl_sky).clamp(0.0, 1.0);
                        [
                            (albedo[0] * shade + albedo[0] * emission).clamp(0.0, 1.0) * 255.0,
                            (albedo[1] * shade + albedo[1] * emission).clamp(0.0, 1.0) * 255.0,
                            (albedo[2] * shade + albedo[2] * emission).clamp(0.0, 1.0) * 255.0,
                        ]
                    }
                } else if let Some(ref sky) = skybox_tex {
                    let c1 = sky.rgb1.unwrap_or([0.3, 0.5, 0.7]);
                    let c2 = sky.rgb2.unwrap_or([0.05, 0.08, 0.12]);
                    let t_sky = if sky.builtin.as_deref() == Some("flat") {
                        1.0
                    } else {
                        (0.5 * (d[2] + 1.0)).clamp(0.0, 1.0)
                    };
                    [
                        (c2[0] + (c1[0] - c2[0]) * t_sky).clamp(0.0, 1.0) * 255.0,
                        (c2[1] + (c1[1] - c2[1]) * t_sky).clamp(0.0, 1.0) * 255.0,
                        (c2[2] + (c1[2] - c2[2]) * t_sky).clamp(0.0, 1.0) * 255.0,
                    ]
                } else {
                    [
                        f64::from(bg_rgb[0]),
                        f64::from(bg_rgb[1]),
                        f64::from(bg_rgb[2]),
                    ]
                };

                if render_opts.rgb_noise_std > 0.0 {
                    let (g0, g1) = philox_gaussian_pair(
                        render_opts.noise_seed,
                        render_opts.frame_index,
                        i as u32,
                        1,
                    );
                    let (g2, _) = philox_gaussian_pair(
                        render_opts.noise_seed,
                        render_opts.frame_index,
                        i as u32,
                        2,
                    );
                    rgb_f[0] += render_opts.rgb_noise_std * g0;
                    rgb_f[1] += render_opts.rgb_noise_std * g1;
                    rgb_f[2] += render_opts.rgb_noise_std * g2;
                }
                for ch in rgb_f {
                    rgb_u8.push(ch.round().clamp(0.0, 255.0) as u8);
                }
            }
        }

        let frame = CameraFrame {
            width,
            height,
            depth_m,
            distance_m,
            normals_flat,
            geom_ids,
            body_ids,
            rgb_u8,
            optical_flow_px_s,
        };
        let ray_bundle = if return_rays {
            let cz_len = (cam_z_vec.x * cam_z_vec.x
                + cam_z_vec.y * cam_z_vec.y
                + cam_z_vec.z * cam_z_vec.z)
                .sqrt();
            let cam_z_unit = if cz_len > 1.0e-15 {
                [
                    cam_z_vec.x / cz_len,
                    cam_z_vec.y / cz_len,
                    cam_z_vec.z / cz_len,
                ]
            } else {
                [0.0, 0.0, 1.0]
            };
            Some(([t.x, t.y, t.z], cam_z_unit, exclude_body, origins, dirs))
        } else {
            None
        };
        Ok((frame, ray_bundle))
    }

    #[cfg(feature = "robotics-flex")]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn render_camera_with_rays(
        &mut self,
        camera_name: &str,
        pose_override: Option<Se3>,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<
        (
            CameraFrame,
            [f64; 3],
            [f64; 3],
            Option<u32>,
            Vec<[f64; 3]>,
            Vec<[f64; 3]>,
        ),
        RoboticsImportError,
    > {
        let &cidx = self.camera_index_by_name.get(camera_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "render_camera_channels",
                name: camera_name.to_owned(),
            }
        })?;
        let world_pose = match pose_override {
            Some(p) => p,
            None => self.resolve_camera_pose_by_index(cidx, camera_name)?,
        };
        let (frame, rays) = self.render_camera_at_pose_internal(
            cidx,
            camera_name,
            world_pose,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            CameraRenderOptions::default(),
            true,
        )?;
        let (cam_origin, cam_z_unit, exclude_body, origins, dirs) =
            rays.expect("return_rays=true always produces camera ray bundle");
        Ok((frame, cam_origin, cam_z_unit, exclude_body, origins, dirs))
    }

    #[cfg(feature = "robotics-flex")]
    pub(crate) fn resolve_stereo_camera_poses(
        &mut self,
        camera_name: &str,
    ) -> Result<(Se3, Se3, f64), RoboticsImportError> {
        let &cidx = self.camera_index_by_name.get(camera_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "render_stereo_camera",
                name: camera_name.to_owned(),
            }
        })?;
        let ipd_m = self.camera_meta[cidx].ipd_m;
        let center_pose = self.resolve_camera_pose_by_index(cidx, camera_name)?;
        let rot = center_pose.rotation();
        let t = center_pose.translation();
        let half_right = rot
            .rotate(Vec3::new(0.5 * ipd_m, 0.0, 0.0))
            .map_err(|_| RoboticsImportError::InvalidParameter {
                field: "camera.ipd",
                detail: format!("failed to offset stereo baseline for camera {camera_name:?}"),
            })?;
        let left_pose = Se3::from_parts(
            rot,
            Vec3::new(t.x - half_right.x, t.y - half_right.y, t.z - half_right.z),
        )
        .map_err(|_| RoboticsImportError::InvalidParameter {
            field: "camera.pose",
            detail: format!("non-finite left stereo pose for camera {camera_name:?}"),
        })?;
        let right_pose = Se3::from_parts(
            rot,
            Vec3::new(t.x + half_right.x, t.y + half_right.y, t.z + half_right.z),
        )
        .map_err(|_| RoboticsImportError::InvalidParameter {
            field: "camera.pose",
            detail: format!("non-finite right stereo pose for camera {camera_name:?}"),
        })?;
        Ok((left_pose, right_pose, ipd_m))
    }

    /// Render selected multi-channel vision buffers (`DEPTH`, `DISTANCE`, `NORMAL`,
    /// `SEGMENTATION`, `RGB`) in a single deterministic pass from named MJCF `<camera>`,
    /// supporting all five MuJoCo tracking modes (`Fixed`, `Track`, `TrackCom`,
    /// `TargetBody`, `TargetBodyCom`), perspective spherical-grid raycasting, and
    /// orthographic parallel raycasting (`orthographic="true"`).
    pub fn render_camera_channels(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<CameraFrame, RoboticsImportError> {
        self.render_camera_channels_with_options(
            camera_name,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            CameraRenderOptions::default(),
        )
    }

    /// Render selected multi-channel vision buffers (`DEPTH`, `DISTANCE`, `NORMAL`,
    /// `SEGMENTATION`, `RGB`, `OPTICAL_FLOW`) with explicit [`CameraRenderOptions`]
    /// (shadow rays, optical-hazard dropout, and outer-only deterministic Philox RGB-D noise).
    #[allow(clippy::too_many_arguments)]
    pub fn render_camera_channels_with_options(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
        options: CameraRenderOptions,
    ) -> Result<CameraFrame, RoboticsImportError> {
        let &cidx = self.camera_index_by_name.get(camera_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "render_camera_channels",
                name: camera_name.to_owned(),
            }
        })?;
        let world_pose = self.resolve_camera_pose_by_index(cidx, camera_name)?;
        let (frame, _) = self.render_camera_at_pose_internal(
            cidx,
            camera_name,
            world_pose,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            options,
            false,
        )?;
        Ok(frame)
    }

    /// Render a rectified stereo camera pair (`±0.5 * ipd_m` along the camera's live
    /// `+X` right axis with shared orientation) from named MJCF `<camera>`.
    pub fn render_stereo_camera(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<StereoCameraPair, RoboticsImportError> {
        let &cidx = self.camera_index_by_name.get(camera_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "render_stereo_camera",
                name: camera_name.to_owned(),
            }
        })?;
        let ipd_m = self.camera_meta[cidx].ipd_m;
        let center_pose = self.resolve_camera_pose_by_index(cidx, camera_name)?;
        let rot = center_pose.rotation();
        let t = center_pose.translation();
        let half_right = rot
            .rotate(Vec3::new(0.5 * ipd_m, 0.0, 0.0))
            .map_err(|_| RoboticsImportError::InvalidParameter {
                field: "camera.ipd",
                detail: format!("failed to offset stereo baseline for camera {camera_name:?}"),
            })?;
        let left_pose = Se3::from_parts(
            rot,
            Vec3::new(t.x - half_right.x, t.y - half_right.y, t.z - half_right.z),
        )
        .map_err(|_| RoboticsImportError::InvalidParameter {
            field: "camera.pose",
            detail: format!("non-finite left stereo pose for camera {camera_name:?}"),
        })?;
        let right_pose = Se3::from_parts(
            rot,
            Vec3::new(t.x + half_right.x, t.y + half_right.y, t.z + half_right.z),
        )
        .map_err(|_| RoboticsImportError::InvalidParameter {
            field: "camera.pose",
            detail: format!("non-finite right stereo pose for camera {camera_name:?}"),
        })?;
        let left = self.render_camera_at_pose(
            cidx,
            camera_name,
            left_pose,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
        )?;
        let right = self.render_camera_at_pose(
            cidx,
            camera_name,
            right_pose,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
        )?;
        Ok(StereoCameraPair { left, right, ipd_m })
    }

    /// Render a deterministic row-major `width × height` optical-axis depth image `[m]`
    /// from named MJCF `<camera>` (OpenGL `-Z` optical axis, `-1.0` on miss, non-mutating),
    /// honoring camera tracking mode, perspective spherical-grid raycasting, and
    /// orthographic parallel raycasting.
    pub fn render_depth_camera(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<Vec<f64>, RoboticsImportError> {
        let frame = self.render_camera_channels(
            camera_name,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            CameraOutputMask::DEPTH,
        )?;
        Ok(frame.depth_m)
    }

    /// Cast a single 3D selection ray through pixel center `(col + 0.5, row + 0.5)` of
    /// named MJCF `<camera>` at resolution `(width, height)` (MuJoCo `mjv_select` bridge).
    ///
    /// Uses [`fs_query::ray_batch::unproject_camera_pixel`] so the ray matches pixel
    /// `row * width + col` of [`Self::render_camera_channels`] across all 5 tracking modes
    /// Unproject pixel `(col, row)` of named MJCF `<camera>` at resolution `width × height`
    /// into a live world-frame `(origin, unit_dir)` ray, honoring all 5 camera tracking modes
    /// and both perspective and orthographic projections.
    pub fn camera_pixel_ray(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        col: u32,
        row: u32,
    ) -> Result<([f64; 3], [f64; 3]), RoboticsImportError> {
        if width == 0 || height == 0 || col >= width || row >= height {
            return Err(RoboticsImportError::InvalidParameter {
                field: "pick_pixel",
                detail: format!(
                    "pixel ({col}, {row}) out of bounds for resolution {width}x{height}"
                ),
            });
        }
        let &cidx = self.camera_index_by_name.get(camera_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "camera_pixel_ray",
                name: camera_name.to_owned(),
            }
        })?;
        let world_pose = self.resolve_camera_pose_by_index(cidx, camera_name)?;
        let meta = self.camera_meta[cidx].clone();
        let t = world_pose.translation();
        let q = *world_pose.rotation().as_quat();
        let cpose = ColliderPose::from_quaternion([t.x, t.y, t.z], [q.w, q.x, q.y, q.z])
            .map_err(|_| RoboticsImportError::InvalidParameter {
                field: "camera.pose",
                detail: format!("non-finite or degenerate pose for camera {camera_name:?}"),
            })?;
        let ray_cam = meta.to_ray_camera_spec(width, height)?;
        unproject_camera_pixel(&ray_cam, &cpose, col, row)
            .map_err(|e| RoboticsImportError::World(RoboticsWorldError::RayBatch(e)))
    }

    /// Cast a single picking ray through pixel `(col, row)` of named MJCF `<camera>`
    /// at resolution `width × height` (MuJoCo `mjv_select` bridge), honoring all 5
    /// tracking modes (`Fixed`, `Track`, `TrackCom`, `TargetBody`, `TargetBodyCom`)
    /// and both perspective and orthographic projections, and transforms the world hit
    /// point into `local_grab_point` ready for [`RoboticsWorld::init_perturb`].
    #[allow(clippy::too_many_arguments)]
    pub fn pick_camera_pixel(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        col: u32,
        row: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
    ) -> Result<Option<CameraPickHit>, RoboticsImportError> {
        if !(cutoff_m.is_finite() && cutoff_m > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "cutoff_m",
                detail: format!("cutoff_m must be finite and > 0, got {cutoff_m}"),
            });
        }
        let (origin, dir) = self.camera_pixel_ray(camera_name, width, height, col, row)?;
        let &cidx = self.camera_index_by_name.get(camera_name).ok_or_else(|| {
            RoboticsImportError::UnresolvedContactReference {
                context: "pick_camera_pixel",
                name: camera_name.to_owned(),
            }
        })?;
        let cam = self.sensor_bank.scene.cameras[cidx];
        let meta = self.camera_meta[cidx].clone();

        let nlinks = self.world.model().link_count();
        let exclude_body = if exclude_camera_body {
            match (cam.body, meta.mocap_body) {
                (Some(li), _) => Some((li + 1) as u32),
                (None, Some(mid)) => Some((1 + nlinks + mid) as u32),
                (None, None) => None,
            }
        } else {
            None
        };
        let ray_mask = RayDataFieldMask::DIST | RayDataFieldMask::NORMAL;
        let opts = MultiRayOptions {
            include_static: true,
            exclude_body,
            cutoff: cutoff_m,
            field_mask: ray_mask,
            ..MultiRayOptions::DEFAULT
        };
        let mut ws = MultiRayWorkspace::with_capacity(self.world.geom_count());
        let mut out = MultiRayOutput::with_capacity(1, ray_mask);
        self.world
            .multi_raycast_per_origin(&[origin], &[dir], &opts, &mut ws, &mut out)?;
        let gid_i32 = out.geom_ids()[0];
        if gid_i32 < 0 {
            return Ok(None);
        }
        let geom_id = gid_i32 as usize;
        let distance_m = out.distance(0).unwrap_or(0.0);
        let normal_world = out.normal(0).unwrap_or([0.0; 3]);
        let point_world = [
            origin[0] + distance_m * dir[0],
            origin[1] + distance_m * dir[1],
            origin[2] + distance_m * dir[2],
        ];
        let body_id = self.world.geom_body_id(geom_id).unwrap_or(0) as usize;
        let geom_name = self
            .geom_id_by_name
            .iter()
            .find_map(|(name, &id)| (id == geom_id).then(|| name.clone()));
        let (link_index, link_name, mocap_body, mocap_name, local_grab_point) = if body_id == 0 {
            (None, None, None, None, point_world)
        } else if body_id <= nlinks {
            let li = body_id - 1;
            let lname = self
                .link_index_by_name
                .iter()
                .find_map(|(name, &idx)| (idx == li).then(|| name.clone()));
            let mut art_ws = ArticulatedWorkspace::new(self.world.model());
            let fk = forward_kinematics_into(
                self.world.model(),
                BaseState::stationary(Se3::identity()),
                self.world.qpos(),
                self.world.qvel(),
                &mut art_ws,
            )
            .map_err(RoboticsWorldError::Articulated)?;
            let lpose = fk.world_from_link[li];
            let lt = lpose.translation();
            let rel = Vec3::new(
                point_world[0] - lt.x,
                point_world[1] - lt.y,
                point_world[2] - lt.z,
            );
            let loc = lpose
                .rotation()
                .inverse()
                .rotate(rel)
                .map_err(|_| RoboticsImportError::InvalidParameter {
                    field: "pick_camera_pixel",
                    detail: "non-finite link inverse transform for local_grab_point".to_owned(),
                })?;
            (Some(li), lname, None, None, [loc.x, loc.y, loc.z])
        } else {
            let mid = body_id - 1 - nlinks;
            let mname = self
                .mocap_index_by_name
                .iter()
                .find_map(|(name, &idx)| (idx == mid).then(|| name.clone()));
            let mpose = self.world.mocap_pose(mid)?;
            let mt = mpose.translation();
            let rel = Vec3::new(
                point_world[0] - mt.x,
                point_world[1] - mt.y,
                point_world[2] - mt.z,
            );
            let loc = mpose
                .rotation()
                .inverse()
                .rotate(rel)
                .map_err(|_| RoboticsImportError::InvalidParameter {
                    field: "pick_camera_pixel",
                    detail: "non-finite mocap inverse transform for local_grab_point".to_owned(),
                })?;
            (None, None, Some(mid), mname, [loc.x, loc.y, loc.z])
        };

        Ok(Some(CameraPickHit {
            geom_id,
            geom_name,
            body_id,
            link_index,
            link_name,
            mocap_body,
            mocap_name,
            distance_m,
            point_world,
            normal_world,
            local_grab_point,
        }))
    }

    /// Advance the loaded world by one default MJCF `<option timestep=.../>` step.
    pub fn step_default(&mut self, cmd: &WorldCommand) -> Result<WorldStepReport, RoboticsWorldError> {
        self.world.step(self.default_dt_s, cmd)
    }

    /// Evaluate all three sensor stages (`Pos`, `Vel`, `Acc`) of [`Self::sensor_bank`]
    /// — including native MJCF `<sensor><tactile>`, built-in `mujoco.sensor.touch_grid`
    /// plugins, mesh-bounded `InsideSite` zones, and camera rangefinders — into contiguous
    /// slice `out` (must have length `>= self.sensor_bank.total_dim`).
    pub fn evaluate_sensors(&mut self, out: &mut [f64]) -> Result<(), RoboticsWorldError> {
        self.evaluate_sensors_inner(out, true)
    }

    /// Evaluate all three sensor stages with optional scoped `SensorPlugin` /
    /// `UserSensorCallback` evaluators and optional extra elastic potential energy `[J]`
    /// (e.g. deformable flex strain energy for `PotentialEnergy`, `R3`).
    pub fn evaluate_sensors_with_callbacks(
        &mut self,
        out: &mut [f64],
        plugin_evaluator: Option<&dyn SensorPlugin>,
        user_evaluator: Option<&dyn UserSensorCallback>,
        extra_potential_energy_j: f64,
    ) -> Result<(), RoboticsWorldError> {
        self.evaluate_sensors_inner_with_callbacks(
            out,
            true,
            plugin_evaluator,
            user_evaluator,
            extra_potential_energy_j,
        )
    }

    pub(crate) fn evaluate_sensors_inner(
        &mut self,
        out: &mut [f64],
        apply_tactile_cutoff: bool,
    ) -> Result<(), RoboticsWorldError> {
        self.evaluate_sensors_inner_with_callbacks(out, apply_tactile_cutoff, None, None, 0.0)
    }

    pub(crate) fn evaluate_sensors_inner_with_callbacks(
        &mut self,
        out: &mut [f64],
        apply_tactile_cutoff: bool,
        plugin_evaluator: Option<&dyn SensorPlugin>,
        user_evaluator: Option<&dyn UserSensorCallback>,
        extra_potential_energy_j: f64,
    ) -> Result<(), RoboticsWorldError> {
        let mut precomputed_plugins: Vec<(usize, Vec<f64>)> = Vec::new();
        for tg in &self.compiled_touch_grids {
            if let Some(site) = self.sensor_bank.scene.sites.get(tg.site_index) {
                let mut buf = vec![0.0_f64; tg.sensor.output_len()];
                let _ = self.world.evaluate_touch_grid(
                    &tg.sensor,
                    site.body,
                    site.local_pose,
                    &mut buf,
                )?;
                precomputed_plugins.push((tg.plugin_id, buf));
            }
        }
        let adapter = PrecomputedPluginAdapter {
            precomputed: &precomputed_plugins,
            fallback: plugin_evaluator,
        };
        let eff_plugin: Option<&dyn SensorPlugin> =
            if !precomputed_plugins.is_empty() || plugin_evaluator.is_some() {
                Some(&adapter)
            } else {
                None
            };
        let site_mesh_refs: Vec<SiteMeshRef<'_>> = self
            .sensor_bank
            .site_meshes
            .iter()
            .map(|m| SiteMeshRef {
                vertices: &m.vertices,
                faces: &m.triangles,
            })
            .collect();
        let extra = SensorExtraEval {
            site_meshes: &site_mesh_refs,
            extra_potential_energy_j,
            plugin_evaluator: eff_plugin,
            user_evaluator,
        };
        for stage in [SensorStage::Pos, SensorStage::Vel, SensorStage::Acc] {
            self.world.evaluate_sensors_extended(
                &self.sensor_bank.scene,
                &self.sensor_bank.bindings,
                stage,
                Some(&self.sensor_geom_to_world_geom),
                Some(&self.site_to_mocap_body),
                &extra,
                out,
            )?;
        }
        self.evaluate_compiled_tactile_sensors(out, apply_tactile_cutoff)
    }

    fn evaluate_compiled_tactile_sensors(
        &mut self,
        out: &mut [f64],
        apply_cutoff: bool,
    ) -> Result<(), RoboticsWorldError> {
        if self.compiled_tactile_sensors.is_empty() {
            return Ok(());
        }
        let Some(ref pool) = self.tactile_arena else {
            return Ok(());
        };
        let gate = fs_exec::CancelGate::new_clock_free();
        let seed = self.world.time_s().to_bits();
        for (idx, compiled) in self.compiled_tactile_sensors.iter().enumerate() {
            let dim = compiled.sensor.output_len();
            let dst = &mut out[compiled.offset..compiled.offset + dim];
            pool.scope(|arena| {
                let cx = Cx::new(
                    &gate,
                    arena,
                    fs_exec::StreamKey {
                        seed,
                        kernel_id: 37,
                        tile: idx as u64,
                        iteration: 0,
                    },
                    fs_exec::Budget::INFINITE,
                    fs_exec::ExecMode::Deterministic,
                );
                self.world.evaluate_tactile_taxels_for_owner(
                    &compiled.sensor,
                    compiled.owner_link,
                    compiled.mocap_body,
                    compiled.pose_in_link,
                    TactileEvalConfig::default(),
                    &mut self.tactile_scratch,
                    &cx,
                    dst,
                )
            })?;
            if apply_cutoff {
                fs_mbd::sensors::apply_cutoff(dst, compiled.kind, compiled.cutoff);
            }
        }
        Ok(())
    }

    /// Returns `true` when any declared MJCF `<sensor>` specifies a non-zero
    /// transport delay, history ring (`nsample > 0`), sampling `interval`,
    /// interpolation mode, or positive Gaussian `noise`.
    #[must_use]
    pub fn has_mjcf_sensor_history_or_noise(&self) -> bool {
        self.sensor_specs.iter().any(|s| {
            let has_noise = s.noise.is_some_and(|sd| sd > 0.0);
            let has_sampling = matches!(
                parse_mjcf_sensor_sampling(s, self.default_dt_s),
                Ok(XmlSensorSampling::Configured(_))
            );
            has_noise || has_sampling
        })
    }

    /// Build [`RoboticsSensorSpec`] descriptors mirroring every lowered sensor in
    /// [`Self::sensor_bank`], preserving per-sensor MJCF `cutoff`, `nsample`/`delay`/
    /// `interval`/`interp` (falling back to `default_sampling` unless `nsample="0"`),
    /// and outer-only Gaussian `noise` metadata.
    pub(crate) fn build_delayed_sensor_specs(
        &self,
        default_sampling: Option<SensorSamplingSpec>,
        noise_provenance: &str,
    ) -> Result<Vec<RoboticsSensorSpec>, RoboticsImportError> {
        let mut specs = Vec::with_capacity(self.sensor_bank.bindings.len());
        for (idx, binding) in self.sensor_bank.bindings.iter().enumerate() {
            let name = self
                .sensor_bank
                .names
                .get(idx)
                .and_then(|n| n.clone())
                .unwrap_or_else(|| format!("sensor_{idx}"));
            let mut spec = RoboticsSensorSpec::new(
                (idx + 1) as u64,
                name,
                mbd_to_scenario_sensor_kind(binding.kind),
            );
            if let Some(cutoff) = binding.cutoff {
                spec = spec.with_cutoff(cutoff);
            }
            let effective_sampling = match self
                .sensor_specs
                .get(idx)
                .map(|s| parse_mjcf_sensor_sampling(s, self.default_dt_s))
                .transpose()?
                .unwrap_or(XmlSensorSampling::InheritDefault)
            {
                XmlSensorSampling::Configured(s) => Some(s),
                XmlSensorSampling::Disabled => None,
                XmlSensorSampling::InheritDefault => default_sampling,
            };
            if let Some(sampling) = effective_sampling {
                spec = spec.with_sampling(sampling);
            }
            if let Some(noise_sd) = self.sensor_specs.get(idx).and_then(|s| s.noise)
                && noise_sd > 0.0
            {
                spec = spec.with_noise(
                    SensorNoiseModel::Gaussian {
                        std_dev: noise_sd,
                        bias: 0.0,
                    },
                    noise_provenance,
                );
            }
            specs.push(spec);
        }
        Ok(specs)
    }

    /// Build a delayed/multi-rate [`RoboticsSensorBank`] mirroring every lowered
    /// sensor in [`Self::sensor_bank`] (preserving MJCF `cutoff` and outer-only
    /// Gaussian `noise` metadata under caller-supplied `noise_provenance`) seeded
    /// with the world's current sensor readouts at `self.world.time_s()`.
    ///
    /// When `default_sampling` is `Some(sampling)`, every channel receives that
    /// history ring, delay, cadence, and interpolation configuration unless the
    /// sensor explicitly declares its own MJCF sampling attributes or `nsample="0"`.
    pub fn build_delayed_sensor_bank(
        &mut self,
        default_sampling: Option<SensorSamplingSpec>,
        noise_provenance: &str,
    ) -> Result<RoboticsSensorBank, RoboticsImportError> {
        let mut initial = vec![0.0_f64; self.sensor_bank.total_dim];
        self.evaluate_sensors(&mut initial)?;
        let specs = self.build_delayed_sensor_specs(default_sampling, noise_provenance)?;
        Ok(RoboticsSensorBank::new(
            specs,
            self.world.time_s(),
            &initial,
        )?)
    }

    /// Evaluate all three sensor stages of [`Self::sensor_bank`] and record the
    /// noiseless readouts into `bank` at `self.world.time_s()`.
    pub fn record_sensor_bank(
        &mut self,
        bank: &mut RoboticsSensorBank,
    ) -> Result<usize, RoboticsWorldError> {
        if self.compiled_tactile_sensors.is_empty()
            && self.compiled_touch_grids.is_empty()
            && self.sensor_bank.site_meshes.is_empty()
        {
            return self.world.record_sensor_bank_with_geom_and_mocap_map(
                &self.sensor_bank.scene,
                &self.sensor_bank.bindings,
                Some(&self.sensor_geom_to_world_geom),
                Some(&self.site_to_mocap_body),
                bank,
            );
        }
        let width = self.sensor_bank.total_dim;
        if bank.total_dim() != width {
            return Err(RoboticsWorldError::SensorBank(
                crate::RuntimeRefusal::new(
                    "sensor-dim-mismatch",
                    "sensors",
                    format!(
                        "sensor bank total_dim {} does not match scene sensor_bank total_dim {width}",
                        bank.total_dim()
                    ),
                ),
            ));
        }
        let mut raw = vec![0.0_f64; width];
        self.evaluate_sensors(&mut raw)?;
        bank.record_all(self.world.time_s(), &raw)
            .map_err(RoboticsWorldError::SensorBank)
    }

    #[cfg(feature = "robotics-flex")]
    pub(crate) fn compiled_tactile_sensors(&self) -> &[CompiledSceneTactile] {
        &self.compiled_tactile_sensors
    }

    #[cfg(feature = "robotics-flex")]
    pub(crate) fn site_mocap_body(&self, site_idx: usize) -> Option<usize> {
        self.mocap_sensor_sites
            .iter()
            .find(|&&(s, _, _)| s == site_idx)
            .map(|&(_, mid, _)| mid)
    }

    pub(crate) fn resolve_site_owner_pose(
        &self,
        site_name: &str,
    ) -> Result<(usize, Option<usize>, Option<usize>, Se3), RoboticsImportError> {
        let Some(&site_idx) = self.site_index_by_name.get(site_name) else {
            return Err(RoboticsImportError::InvalidParameter {
                field: "site_name",
                detail: format!("unknown site {site_name:?}"),
            });
        };
        if let Some(&(_, mid, rel_pose)) = self
            .mocap_sensor_sites
            .iter()
            .find(|&&(s, _, _)| s == site_idx)
        {
            Ok((site_idx, None, Some(mid), rel_pose))
        } else {
            let site = self.sensor_bank.scene.sites[site_idx];
            Ok((site_idx, site.body, None, site.local_pose))
        }
    }

    /// Evaluate a vertex-based [`TactileTaxelSensor`] anchored at named MJCF/URDF
    /// `<site name="site_name"/>` against all colliding primitives, `ParametricSdf`,
    /// `ConvexHull`, `HeightField`, and `OctreeSdf` geoms in [`Self::world`].
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_tactile_taxels_at_site(
        &mut self,
        site_name: &str,
        sensor: &TactileTaxelSensor,
        config: TactileEvalConfig,
        scratch: &mut TactileScratch,
        cx: &Cx<'_>,
        out: &mut [f64],
    ) -> Result<TactileEvalReceipt, RoboticsImportError> {
        let (_site_idx, owner_link, owner_mocap, local_pose) =
            self.resolve_site_owner_pose(site_name)?;
        Ok(self.world.evaluate_tactile_taxels_for_owner(
            sensor,
            owner_link,
            owner_mocap,
            local_pose,
            config,
            scratch,
            cx,
            out,
        )?)
    }

    /// Evaluate a flat rectangular taxel grid (`nx × ny` taxels on local `z = plane_z`
    /// over `[-half_x, +half_x] × [-half_y, +half_y]`) anchored at named MJCF/URDF
    /// `<site name="site_name"/>`, reusing this scene's warm scratch and arena pool.
    ///
    /// Returns planar `[depth[0..n]]` (`with_slip == false`) or
    /// `[depth[0..n], slip_t1[0..n], slip_t2[0..n]]` (`with_slip == true`).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_flat_tactile_patch_at_site(
        &mut self,
        site_name: &str,
        nx: usize,
        ny: usize,
        half_x: f64,
        half_y: f64,
        plane_z: f64,
        with_slip: bool,
    ) -> Result<Vec<f64>, RoboticsImportError> {
        let (site_idx, owner_link, owner_mocap, local_pose) =
            self.resolve_site_owner_pose(site_name)?;
        let sensor_body_id = RoboticsWorld::tactile_body_id(owner_link);
        let desc = TactileTaxelDescriptor::flat_grid_patch(
            site_name,
            u32::MAX,
            sensor_body_id,
            nx,
            ny,
            half_x,
            half_y,
            plane_z,
            with_slip,
        )
        .map_err(|e| RoboticsImportError::World(RoboticsWorldError::Tactile(e)))?;
        let sensor = TactileTaxelSensor::new(desc)
            .map_err(|e| RoboticsImportError::World(RoboticsWorldError::Tactile(e)))?;
        let mut out = vec![0.0_f64; sensor.output_len()];
        let pool = self
            .tactile_arena
            .get_or_insert_with(|| fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default()));
        let gate = fs_exec::CancelGate::new_clock_free();
        let seed = self.world.time_s().to_bits();
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                fs_exec::StreamKey {
                    seed,
                    kernel_id: 38,
                    tile: site_idx as u64,
                    iteration: 0,
                },
                fs_exec::Budget::INFINITE,
                fs_exec::ExecMode::Deterministic,
            );
            self.world.evaluate_tactile_taxels_for_owner(
                &sensor,
                owner_link,
                owner_mocap,
                local_pose,
                TactileEvalConfig::default(),
                &mut self.tactile_scratch,
                &cx,
                &mut out,
            )
        })?;
        Ok(out)
    }

    /// Evaluate a spherical foveal [`TouchGridSensor`] anchored at named MJCF/URDF
    /// `<site name="site_name"/>` against all active contacts in [`Self::world`].
    pub fn evaluate_touch_grid_at_site(
        &mut self,
        site_name: &str,
        sensor: &TouchGridSensor,
        out: &mut [f64],
    ) -> Result<TouchGridReceipt, RoboticsImportError> {
        let Some(&site_idx) = self.site_index_by_name.get(site_name) else {
            return Err(RoboticsImportError::InvalidParameter {
                field: "site_name",
                detail: format!("unknown site {site_name:?}"),
            });
        };
        let site = self.sensor_bank.scene.sites[site_idx];
        Ok(self
            .world
            .evaluate_touch_grid(sensor, site.body, site.local_pose, out)?)
    }

    /// Reset [`Self::world`] and internal actuator activation states to the named
    /// MJCF `<keyframe>` (`time_s`, `qpos`, `qvel`, `act`) without reallocating
    /// workspaces or re-registering geometry/constraints, returning a reference
    /// to the matched [`LoweredKeyframe`].
    pub fn reset_to_keyframe(
        &mut self,
        name: &str,
    ) -> Result<&LoweredKeyframe, RoboticsImportError> {
        let idx = self
            .keyframes
            .iter()
            .position(|k| k.name.as_deref() == Some(name))
            .ok_or_else(|| RoboticsImportError::UnknownKeyframe(name.to_owned()))?;
        let kf = &self.keyframes[idx];
        let next_act_states = build_actuator_states_from_act(
            &self.compiled_actuators,
            &kf.act,
            kf.time_s,
            self.default_dt_s,
        )?;
        let kf_mocap = extract_keyframe_mocap_poses(&self.world, kf)?;
        self.world.reset_state(kf.time_s, &kf.qpos, &kf.qvel)?;
        for (mid, pose) in kf_mocap.into_iter().enumerate() {
            self.world.reset_mocap_pose(mid, pose)?;
        }
        self.actuator_states = next_act_states;
        if kf.ctrl.len() == self.last_ctrl.len() {
            self.last_ctrl.copy_from_slice(&kf.ctrl);
        } else {
            self.last_ctrl.fill(0.0);
        }
        self.sync_mocap_sensor_scene()?;
        Ok(&self.keyframes[idx])
    }

    /// Reset [`Self::world`] and all actuator activation states to their
    /// admissible neutral `(time_s = 0, qpos0, qvel = 0, act = 0)` state.
    pub fn reset_to_neutral(&mut self) -> Result<(), RoboticsImportError> {
        let q0 = admissible_neutral_qpos(self.world.model());
        let v0 = vec![0.0_f64; self.world.model().dof_count()];
        let next_act_states =
            build_initial_actuator_states(&self.compiled_actuators, 0.0, self.default_dt_s)?;
        self.world.reset_state(0.0, &q0, &v0)?;
        self.actuator_states = next_act_states;
        self.last_ctrl.fill(0.0);
        self.sync_mocap_sensor_scene()?;
        Ok(())
    }

    /// Capture a [`RoboticsWorldCheckpoint`] of the underlying live world.
    #[must_use]
    pub fn checkpoint(&self) -> RoboticsWorldCheckpoint {
        self.world.checkpoint()
    }

    /// Atomically replace the underlying [`ArticulatedModel`] with a parameter-updated
    /// model preserving exact link count, parent topology, and per-link joint kinds,
    /// refreshing both world and scene-level kinematics workspaces.
    pub fn replace_model_preserving_topology(
        &mut self,
        new_model: Arc<ArticulatedModel>,
    ) -> Result<(), RoboticsImportError> {
        self.world
            .replace_model_preserving_topology(Arc::clone(&new_model))?;
        self.art_ws = ArticulatedWorkspace::new(&new_model);
        Ok(())
    }

    /// Restore the underlying live world from a [`RoboticsWorldCheckpoint`].
    pub fn restore(&mut self, cp: &RoboticsWorldCheckpoint) -> Result<(), RoboticsWorldError> {
        self.world.restore(cp)?;
        let _ = self.sync_mocap_sensor_scene();
        Ok(())
    }

    /// Capture a complete [`RoboticsSceneCheckpoint`] covering both the live
    /// [`RoboticsWorld`] and every stateful actuator activation (`Filter`,
    /// `FilterExact`, `Integrator`, `Muscle`, `DcMotor`).
    #[must_use]
    pub fn checkpoint_full(&self) -> RoboticsSceneCheckpoint {
        RoboticsSceneCheckpoint {
            world: self.world.checkpoint(),
            actuator_states: self.actuator_states.clone(),
            act_dims: self
                .compiled_actuators
                .iter()
                .map(CompiledSceneActuator::act_dim)
                .collect(),
            compiled_actuators: self.compiled_actuators.clone(),
            actuator_specs: self.actuator_specs.clone(),
        }
    }

    /// Atomically restore both the live [`RoboticsWorld`] and all stateful
    /// actuator activations from a [`RoboticsSceneCheckpoint`].
    pub fn restore_full(
        &mut self,
        cp: &RoboticsSceneCheckpoint,
    ) -> Result<(), RoboticsImportError> {
        let expected_dims: Vec<usize> = self
            .compiled_actuators
            .iter()
            .map(CompiledSceneActuator::act_dim)
            .collect();
        if cp.actuator_states.len() != self.compiled_actuators.len()
            || cp.compiled_actuators.len() != self.compiled_actuators.len()
            || cp.actuator_specs.len() != self.actuator_specs.len()
            || cp.act_dims != expected_dims
        {
            return Err(RoboticsImportError::InvalidParameter {
                field: "checkpoint.actuator_states",
                detail: "actuator state layout mismatch with LoadedRoboticsScene".to_owned(),
            });
        }
        for (st, compiled) in cp.actuator_states.iter().zip(cp.compiled_actuators.iter()) {
            match (st, compiled) {
                (SceneActuatorState::Control(s), CompiledSceneActuator::Control(spec)) => {
                    spec.validate_state(s)?;
                }
                (SceneActuatorState::DcMotor(s), CompiledSceneActuator::DcMotor { spec, .. }) => {
                    spec.validate_state(s)?;
                }
                (
                    SceneActuatorState::None,
                    CompiledSceneActuator::BodyAdhesion { .. }
                    | CompiledSceneActuator::Unsupported(_),
                ) => {}
                _ => {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "checkpoint.actuator_states",
                        detail: "actuator state variant mismatch with LoadedRoboticsScene"
                            .to_owned(),
                    });
                }
            }
        }
        self.world.restore(&cp.world)?;
        self.compiled_actuators = cp.compiled_actuators.clone();
        self.actuator_specs = cp.actuator_specs.clone();
        self.actuator_states = cp.actuator_states.clone();
        self.sync_mocap_sensor_scene()?;
        Ok(())
    }

    /// Resolve an MJCF actuator name to its declaration index in [`Self::actuators`].
    #[must_use]
    pub fn actuator_index_by_name(&self, name: &str) -> Option<usize> {
        self.actuators
            .iter()
            .zip(self.actuator_specs.iter())
            .position(|(lo, sp)| {
                lo.name.as_deref() == Some(name) || sp.name.as_deref() == Some(name)
            })
    }

    /// Read the effective primary gain of actuator `actuator_idx`:
    /// `kp` for `Position`/`IntVelocity`, `gain` for `Motor`/`BodyAdhesion`/`General(Fixed)`,
    /// or `kv` for `Velocity`/`Damper`.
    #[must_use]
    pub fn actuator_gain(&self, actuator_idx: usize) -> Option<f64> {
        let compiled = self.compiled_actuators.get(actuator_idx)?;
        match compiled {
            CompiledSceneActuator::Control(spec) => match spec.force_law().gain {
                GainLaw::Fixed(g) => Some(g),
                GainLaw::Affine { kv, .. }
                    if self
                        .actuator_specs
                        .get(actuator_idx)
                        .is_some_and(|s| s.kind == MjcfActuatorKind::Damper) =>
                {
                    Some(-kv)
                }
                _ => None,
            },
            CompiledSceneActuator::BodyAdhesion { gain, .. } => Some(*gain),
            CompiledSceneActuator::DcMotor { .. } | CompiledSceneActuator::Unsupported(_) => None,
        }
    }

    /// Read the effective velocity damping gain `kv >= 0` of actuator `actuator_idx`
    /// (`Position`, `IntVelocity`, `Velocity`, `Damper`, or `General` with affine bias).
    #[must_use]
    pub fn actuator_kv(&self, actuator_idx: usize) -> Option<f64> {
        let compiled = self.compiled_actuators.get(actuator_idx)?;
        match compiled {
            CompiledSceneActuator::Control(spec) => match spec.force_law().bias {
                BiasLaw::Affine { kv, .. } => Some(-kv),
                BiasLaw::None => match spec.force_law().gain {
                    GainLaw::Affine { kv, .. }
                        if self
                            .actuator_specs
                            .get(actuator_idx)
                            .is_some_and(|s| s.kind == MjcfActuatorKind::Damper) =>
                    {
                        Some(-kv)
                    }
                    _ => None,
                },
                _ => None,
            },
            CompiledSceneActuator::DcMotor { .. }
            | CompiledSceneActuator::BodyAdhesion { .. }
            | CompiledSceneActuator::Unsupported(_) => None,
        }
    }

    /// Update the live primary gain of actuator `actuator_idx` (`kp` for `Position`/`IntVelocity`,
    /// `gain` for `Motor`/`BodyAdhesion`/`General(Fixed)`, or `kv` for `Velocity`/`Damper`)
    /// while preserving activation dynamics, delay buffers, clamp ranges, and live state layout.
    pub fn set_actuator_gain(
        &mut self,
        actuator_idx: usize,
        gain: f64,
    ) -> Result<(), RoboticsImportError> {
        if !gain.is_finite() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "actuator_gain",
                detail: format!("actuator gain must be finite, got {gain}"),
            });
        }
        let kind = self
            .actuator_specs
            .get(actuator_idx)
            .ok_or_else(|| RoboticsImportError::InvalidParameter {
                field: "actuator_idx",
                detail: format!("actuator index {actuator_idx} out of range"),
            })?
            .kind;
        match &mut self.compiled_actuators[actuator_idx] {
            CompiledSceneActuator::BodyAdhesion { gain: g, .. } => {
                if gain < 0.0 {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "actuator_gain",
                        detail: format!("adhesion actuator gain must be >= 0, got {gain}"),
                    });
                }
                *g = gain;
                let sp = &mut self.actuator_specs[actuator_idx];
                sp.extra_params.insert("gain".to_owned(), vec![gain]);
                if sp.gain_prm.is_empty() {
                    sp.gain_prm.push(gain);
                } else {
                    sp.gain_prm[0] = gain;
                }
                Ok(())
            }
            CompiledSceneActuator::Control(spec) => {
                let mut fl = spec.force_law().clone();
                let mut preserved_pos_kv: Option<f64> = None;
                match kind {
                    MjcfActuatorKind::Motor => {
                        fl.gain = GainLaw::Fixed(gain);
                    }
                    MjcfActuatorKind::Position | MjcfActuatorKind::IntVelocity => {
                        if gain < 0.0 {
                            return Err(RoboticsImportError::InvalidParameter {
                                field: "actuator_gain",
                                detail: format!("position/intvelocity kp gain must be >= 0, got {gain}"),
                            });
                        }
                        let existing_kv = match fl.bias {
                            BiasLaw::Affine { kv, .. } => kv,
                            _ => 0.0,
                        };
                        let existing_c = match fl.bias {
                            BiasLaw::Affine { constant, .. } => constant,
                            _ => 0.0,
                        };
                        preserved_pos_kv = Some(-existing_kv);
                        fl.gain = GainLaw::Fixed(gain);
                        fl.bias = BiasLaw::Affine {
                            constant: existing_c,
                            kp: -gain,
                            kv: existing_kv,
                        };
                    }
                    MjcfActuatorKind::Velocity => {
                        if gain < 0.0 {
                            return Err(RoboticsImportError::InvalidParameter {
                                field: "actuator_gain",
                                detail: format!("velocity kv gain must be >= 0, got {gain}"),
                            });
                        }
                        let existing_c = match fl.bias {
                            BiasLaw::Affine { constant, .. } => constant,
                            _ => 0.0,
                        };
                        fl.gain = GainLaw::Fixed(gain);
                        fl.bias = BiasLaw::Affine {
                            constant: existing_c,
                            kp: 0.0,
                            kv: -gain,
                        };
                    }
                    MjcfActuatorKind::Damper => {
                        if gain < 0.0 {
                            return Err(RoboticsImportError::InvalidParameter {
                                field: "actuator_gain",
                                detail: format!("damper kv gain must be >= 0, got {gain}"),
                            });
                        }
                        let (constant, kp) = match fl.gain {
                            GainLaw::Affine { constant, kp, .. } => (constant, kp),
                            _ => (0.0, 0.0),
                        };
                        fl.gain = GainLaw::Affine {
                            constant,
                            kp,
                            kv: -gain,
                        };
                    }
                    MjcfActuatorKind::General => match fl.gain {
                        GainLaw::Fixed(_) => fl.gain = GainLaw::Fixed(gain),
                        _ => {
                            return Err(RoboticsImportError::InvalidParameter {
                                field: "actuator_gain",
                                detail: "general actuator does not use GainLaw::Fixed".to_owned(),
                            });
                        }
                    },
                    _ => {
                        return Err(RoboticsImportError::InvalidParameter {
                            field: "actuator_gain",
                            detail: format!("actuator kind {kind:?} does not support scalar gain update"),
                        });
                    }
                }
                *spec = rebuild_actuator_spec_with_force_law(spec, fl)?;
                let sp = &mut self.actuator_specs[actuator_idx];
                match kind {
                    MjcfActuatorKind::Position | MjcfActuatorKind::IntVelocity => {
                        sp.kp = Some(gain);
                        if sp.dampratio.is_some() {
                            // Materialize the live kv explicitly before clearing dampratio so
                            // export -> reload preserves exact (kp, kv) without recomputing kv.
                            if let Some(kv_live) = preserved_pos_kv {
                                sp.kv = Some(kv_live);
                            }
                            sp.dampratio = None;
                        }
                        if !sp.gain_prm.is_empty() {
                            sp.gain_prm[0] = gain;
                        }
                        if sp.bias_prm.len() >= 2 {
                            sp.bias_prm[1] = -gain;
                        }
                    }
                    MjcfActuatorKind::Velocity => {
                        sp.kv = Some(gain);
                        if !sp.gain_prm.is_empty() {
                            sp.gain_prm[0] = gain;
                        }
                        if sp.bias_prm.len() >= 3 {
                            sp.bias_prm[2] = -gain;
                        }
                    }
                    MjcfActuatorKind::Damper => {
                        sp.kv = Some(gain);
                        if sp.gain_prm.len() >= 3 {
                            sp.gain_prm[2] = -gain;
                        }
                    }
                    MjcfActuatorKind::Motor | MjcfActuatorKind::General => {
                        if sp.gain_prm.is_empty() {
                            sp.gain_prm.push(gain);
                        } else {
                            sp.gain_prm[0] = gain;
                        }
                    }
                    _ => {}
                }
                Ok(())
            }
            CompiledSceneActuator::DcMotor { .. } | CompiledSceneActuator::Unsupported(_) => {
                Err(RoboticsImportError::InvalidParameter {
                    field: "actuator_gain",
                    detail: format!("actuator kind {kind:?} does not support scalar gain update"),
                })
            }
        }
    }

    /// Update the live velocity damping gain `kv >= 0` of actuator `actuator_idx`
    /// (`Position`, `IntVelocity`, `Velocity`, `Damper`, or `General` with affine bias)
    /// while preserving proportional gain `kp`, activation dynamics, delay, and clamps.
    pub fn set_actuator_kv(
        &mut self,
        actuator_idx: usize,
        kv: f64,
    ) -> Result<(), RoboticsImportError> {
        if !(kv.is_finite() && kv >= 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "actuator_kv",
                detail: format!("actuator kv must be finite and >= 0, got {kv}"),
            });
        }
        let kind = self
            .actuator_specs
            .get(actuator_idx)
            .ok_or_else(|| RoboticsImportError::InvalidParameter {
                field: "actuator_idx",
                detail: format!("actuator index {actuator_idx} out of range"),
            })?
            .kind;
        match &mut self.compiled_actuators[actuator_idx] {
            CompiledSceneActuator::Control(spec) => {
                let mut fl = spec.force_law().clone();
                match kind {
                    MjcfActuatorKind::Position | MjcfActuatorKind::IntVelocity => {
                        let (constant, kp) = match fl.bias {
                            BiasLaw::Affine { constant, kp, .. } => (constant, kp),
                            _ => match fl.gain {
                                GainLaw::Fixed(g) => (0.0, -g),
                                _ => (0.0, 0.0),
                            },
                        };
                        fl.bias = BiasLaw::Affine {
                            constant,
                            kp,
                            kv: -kv,
                        };
                    }
                    MjcfActuatorKind::Velocity => {
                        let constant = match fl.bias {
                            BiasLaw::Affine { constant, .. } => constant,
                            _ => 0.0,
                        };
                        fl.gain = GainLaw::Fixed(kv);
                        fl.bias = BiasLaw::Affine {
                            constant,
                            kp: 0.0,
                            kv: -kv,
                        };
                    }
                    MjcfActuatorKind::Damper => {
                        let (constant, kp) = match fl.gain {
                            GainLaw::Affine { constant, kp, .. } => (constant, kp),
                            _ => (0.0, 0.0),
                        };
                        fl.gain = GainLaw::Affine {
                            constant,
                            kp,
                            kv: -kv,
                        };
                    }
                    MjcfActuatorKind::General => match fl.bias {
                        BiasLaw::Affine { constant, kp, .. } => {
                            fl.bias = BiasLaw::Affine {
                                constant,
                                kp,
                                kv: -kv,
                            };
                        }
                        _ => {
                            return Err(RoboticsImportError::InvalidParameter {
                                field: "actuator_kv",
                                detail: "general actuator does not use BiasLaw::Affine".to_owned(),
                            });
                        }
                    },
                    _ => {
                        return Err(RoboticsImportError::InvalidParameter {
                            field: "actuator_kv",
                            detail: format!("actuator kind {kind:?} does not support kv update"),
                        });
                    }
                }
                *spec = rebuild_actuator_spec_with_force_law(spec, fl)?;
                let sp = &mut self.actuator_specs[actuator_idx];
                match kind {
                    MjcfActuatorKind::Position
                    | MjcfActuatorKind::IntVelocity
                    | MjcfActuatorKind::Velocity
                    | MjcfActuatorKind::Damper => {
                        sp.kv = Some(kv);
                        sp.dampratio = None;
                        if kind == MjcfActuatorKind::Velocity && !sp.gain_prm.is_empty() {
                            sp.gain_prm[0] = kv;
                        }
                        if kind == MjcfActuatorKind::Damper && sp.gain_prm.len() >= 3 {
                            sp.gain_prm[2] = -kv;
                        }
                        if sp.bias_prm.len() >= 3 {
                            sp.bias_prm[2] = -kv;
                        }
                    }
                    MjcfActuatorKind::General => {
                        if sp.bias_prm.len() < 3 {
                            sp.bias_prm.resize(3, 0.0);
                        }
                        sp.bias_prm[2] = -kv;
                    }
                    _ => {}
                }
                Ok(())
            }
            _ => Err(RoboticsImportError::InvalidParameter {
                field: "actuator_kv",
                detail: format!("actuator kind {kind:?} does not support kv update"),
            }),
        }
    }

    /// Total scalar activation dimension across all compiled actuators (MuJoCo `na`).
    #[must_use]
    pub fn act_dim(&self) -> usize {
        self.compiled_actuators
            .iter()
            .map(CompiledSceneActuator::act_dim)
            .sum()
    }

    /// Packed contiguous actuator activation vector (aligned with MJCF `<keyframe act=.../>`).
    #[must_use]
    pub fn actuator_activations(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.act_dim());
        for (st, compiled) in self
            .actuator_states
            .iter()
            .zip(self.compiled_actuators.iter())
        {
            st.append_activations(compiled, &mut out);
        }
        out
    }

    /// Advance all compiled actuators (stateless and stateful: `Motor`, `Position`
    /// including `timeconst`/`dampratio`, `Velocity`, `Damper`, `IntVelocity`,
    /// `Cylinder`, `Muscle`, `DcMotor`, `Adhesion`, and `General`) and the live
    /// [`RoboticsWorld`] by `dt_s` under `ctrl`.
    ///
    /// Atomic on error: neither world state, geom adhesion values, nor actuator
    /// activation states are mutated if validation, actuator stepping, or physics
    /// stepping fails.
    pub fn step_ctrl(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
    ) -> Result<WorldStepReport, RoboticsImportError> {
        self.step_ctrl_with_external_qfrc(dt_s, ctrl, &[])
    }

    /// Advance all compiled actuators and [`Self::world`] by `dt_s` under `ctrl`,
    /// superposing optional additional generalized external forces `extra_qfrc`
    /// (empty slice for none, or length `nv` — e.g. two-way deformable contact reactions).
    pub fn step_ctrl_with_external_qfrc(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
        extra_qfrc: &[f64],
    ) -> Result<WorldStepReport, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("step_ctrl timestep must be finite and > 0, got {dt_s}"),
            });
        }
        let nv = self.world.model().dof_count();
        if !extra_qfrc.is_empty() && extra_qfrc.len() != nv {
            return Err(RoboticsImportError::InvalidParameter {
                field: "extra_qfrc",
                detail: format!("expected empty or length {nv}, got {}", extra_qfrc.len()),
            });
        }
        for (i, &f) in extra_qfrc.iter().enumerate() {
            if !f.is_finite() {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "extra_qfrc",
                    detail: format!("non-finite extra_qfrc[{i}] = {f}"),
                });
            }
        }
        let eval = self.evaluate_actuators_inner(Some(dt_s), ctrl)?;
        let mut cmd = eval.command;
        if !extra_qfrc.is_empty() {
            for (dst, &src) in cmd.qfrc_applied.iter_mut().zip(extra_qfrc.iter()) {
                *dst += src;
            }
        }
        let next_states = eval.next_states;
        let link_adhesions = eval.link_adhesions;
        let mut saved_geom_adhesions: Vec<(usize, f64)> = Vec::new();
        if !link_adhesions.is_empty() {
            let mut gid = 0usize;
            while let Some(a) = self.world.geom_adhesion(gid) {
                saved_geom_adhesions.push((gid, a));
                gid += 1;
            }
        }
        for (&link, &pull_n) in &link_adhesions {
            if let Err(err) = self.world.set_link_adhesion(link, pull_n) {
                for &(gid, prev) in &saved_geom_adhesions {
                    let _ = self.world.set_geom_adhesion(gid, prev);
                }
                return Err(err.into());
            }
        }
        let step_result = if self.world.drivetrain_count() > 0
            || self.world.differential_drivetrain_count() > 0
        {
            self.world.step_drivetrains(dt_s, &cmd)
        } else {
            self.world.step(dt_s, &cmd)
        };
        match step_result {
            Ok(report) => {
                self.actuator_states = next_states;
                if ctrl.len() == self.last_ctrl.len() {
                    self.last_ctrl.copy_from_slice(ctrl);
                }
                self.world.set_actuator_readbacks(
                    &eval.actuator_lengths,
                    &eval.actuator_velocities,
                    &eval.actuator_forces,
                )?;
                Ok(report)
            }
            Err(err) => {
                for &(gid, prev) in &saved_geom_adhesions {
                    let _ = self.world.set_geom_adhesion(gid, prev);
                }
                Err(err.into())
            }
        }
    }

    /// Advance all compiled actuators and [`Self::world`] by one default MJCF
    /// `<option timestep=.../>` substep under `ctrl`.
    pub fn step_ctrl_default(
        &mut self,
        ctrl: &[f64],
    ) -> Result<WorldStepReport, RoboticsImportError> {
        self.step_ctrl(self.default_dt_s, ctrl)
    }

    /// Advance all compiled actuators and [`Self::world`] by `dt_s` under `ctrl`,
    /// folding an optional live inertia-normalized 3D interactive drag perturbation
    /// `(link, perturb, cfg)` (MuJoCo `mjv_applyPerturbForce`) into `qfrc_applied`.
    pub fn step_ctrl_with_perturb(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
        perturb: Option<(usize, &PerturbState, &PerturbConfig)>,
    ) -> Result<WorldStepReport, RoboticsImportError> {
        let Some((link, state, cfg)) = perturb else {
            return self.step_ctrl(dt_s, ctrl);
        };
        let mut extra_qfrc = vec![0.0_f64; self.world.model().dof_count()];
        let _ = self
            .world
            .accumulate_perturb_qfrc(link, state, cfg, &mut extra_qfrc)?;
        self.step_ctrl_with_external_qfrc(dt_s, ctrl, &extra_qfrc)
    }

    /// Command-free Phase 1 of a MuJoCo-style split step (`mj_step1`): compute FK
    /// and collision detection on [`Self::world`] before evaluating actuator
    /// commands in [`Self::step2_ctrl`].
    pub fn step1(&mut self, dt_s: f64) -> Result<&PreparedSubstep, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("step1 timestep must be finite and > 0, got {dt_s}"),
            });
        }
        self.world.step1(dt_s).map_err(Into::into)
    }

    /// Returns `true` when any compiled actuator maintains hidden internal state
    /// (first-order/filter/muscle/DC-motor activations, delay rings, or live
    /// `BodyAdhesion` mutations) beyond [`Self::flat_state_len`].
    #[must_use]
    pub fn has_stateful_actuators(&self) -> bool {
        self.actuator_states
            .iter()
            .zip(self.compiled_actuators.iter())
            .any(|(state, compiled)| match (state, compiled) {
                (SceneActuatorState::Control(st), CompiledSceneActuator::Control(spec)) => {
                    spec.act_dim() > 0 || spec.delay().is_some() || st.history().is_some()
                }
                (SceneActuatorState::DcMotor(st), CompiledSceneActuator::DcMotor { .. }) => {
                    !st.as_slice().is_empty()
                }
                _ => false,
            })
            || self
                .actuators
                .iter()
                .any(|a| matches!(a.transmission, Transmission::BodyAdhesion { .. }))
    }

    /// Length of the contiguous flat state vector `[time_s | world_state_vector]`
    /// packed by [`Self::pack_flat_state_into`] and restored by [`Self::restore_flat_state`].
    #[must_use]
    pub fn flat_state_len(&self) -> usize {
        1 + self.world.state_vector_len()
    }

    /// Pack `[time_s | qpos | qvel | joint_plastic | tendon_plastic | drivetrain_states | shared_dc_bus]`
    /// into `out` (`len == self.flat_state_len()`) with zero heap allocations.
    pub fn pack_flat_state_into(&self, out: &mut [f64]) -> Result<(), RoboticsImportError> {
        let expected = self.flat_state_len();
        if out.len() != expected {
            return Err(RoboticsImportError::InvalidParameter {
                field: "flat_state",
                detail: format!("expected flat state length {expected}, got {}", out.len()),
            });
        }
        out[0] = self.world.time_s();
        self.world.pack_state_vector_into(&mut out[1..])?;
        Ok(())
    }

    /// Atomically restore `[time_s | world_state_vector]` from a contiguous flat slice
    /// packed by [`Self::pack_flat_state_into`].
    pub fn restore_flat_state(&mut self, state: &[f64]) -> Result<(), RoboticsImportError> {
        let expected = self.flat_state_len();
        if state.len() != expected {
            return Err(RoboticsImportError::InvalidParameter {
                field: "flat_state",
                detail: format!("expected flat state length {expected}, got {}", state.len()),
            });
        }
        self.world.restore_state_vector(state[0], &state[1..])?;
        Ok(())
    }

    /// Phase 2 of a MuJoCo-style split step (`mj_step2`) with optional superposed
    /// external generalized forces `extra_qfrc` (empty or length `nv`; wakes sleeping
    /// trees receiving nonzero external forces per MuJoCo `batch.cc:870-871`).
    pub fn step2_ctrl_with_external_qfrc(
        &mut self,
        ctrl: &[f64],
        extra_qfrc: &[f64],
        extra_contacts: &[ExternalContact],
    ) -> Result<WorldStepReport, RoboticsImportError> {
        let dt_s = self
            .world
            .prepared_substep()
            .ok_or_else(|| RoboticsImportError::World(RoboticsWorldError::NoPreparedSubstep))?
            .dt_s;
        let nv = self.world.model().dof_count();
        if !extra_qfrc.is_empty() && extra_qfrc.len() != nv {
            return Err(RoboticsImportError::InvalidParameter {
                field: "extra_qfrc",
                detail: format!("expected empty or length {nv}, got {}", extra_qfrc.len()),
            });
        }
        for (i, &f) in extra_qfrc.iter().enumerate() {
            if !f.is_finite() {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "extra_qfrc",
                    detail: format!("non-finite extra_qfrc[{i}] = {f}"),
                });
            }
        }
        let eval = self.evaluate_actuators_inner(Some(dt_s), ctrl)?;
        let mut cmd = eval.command;
        if !extra_qfrc.is_empty() {
            for (dst, &src) in cmd.qfrc_applied.iter_mut().zip(extra_qfrc.iter()) {
                *dst += src;
            }
        }
        let next_states = eval.next_states;
        let link_adhesions = eval.link_adhesions;
        let mut saved_geom_adhesions: Vec<(usize, f64)> = Vec::new();
        if !link_adhesions.is_empty() {
            let mut gid = 0usize;
            while let Some(a) = self.world.geom_adhesion(gid) {
                saved_geom_adhesions.push((gid, a));
                gid += 1;
            }
        }
        for (&link, &pull_n) in &link_adhesions {
            if let Err(err) = self.world.set_link_adhesion(link, pull_n) {
                for &(gid, prev) in &saved_geom_adhesions {
                    let _ = self.world.set_geom_adhesion(gid, prev);
                }
                return Err(err.into());
            }
        }
        let step_result = if self.world.drivetrain_count() > 0
            || self.world.differential_drivetrain_count() > 0
        {
            self.world.step2_drivetrains(&cmd, extra_contacts)
        } else {
            self.world.step2(&cmd, extra_contacts)
        };
        match step_result {
            Ok(report) => {
                self.actuator_states = next_states;
                if ctrl.len() == self.last_ctrl.len() {
                    self.last_ctrl.copy_from_slice(ctrl);
                }
                self.world.set_actuator_readbacks(
                    &eval.actuator_lengths,
                    &eval.actuator_velocities,
                    &eval.actuator_forces,
                )?;
                Ok(report)
            }
            Err(err) => {
                for &(gid, prev) in &saved_geom_adhesions {
                    let _ = self.world.set_geom_adhesion(gid, prev);
                }
                Err(err.into())
            }
        }
    }

    /// Phase 2 of a MuJoCo-style split step (`mj_step2`): evaluate compiled
    /// actuators at the cached [`Self::step1`] timestep under `ctrl`, apply
    /// optional `extra_contacts`, and commit both world physics and stateful
    /// actuator activations atomically.
    pub fn step2_ctrl(
        &mut self,
        ctrl: &[f64],
        extra_contacts: &[ExternalContact],
    ) -> Result<WorldStepReport, RoboticsImportError> {
        self.step2_ctrl_with_external_qfrc(ctrl, &[], extra_contacts)
    }

    /// Execute one closed-loop substep using a scoped control callback invoked
    /// between [`Self::step1`] (post-FK/collision) and [`Self::step2_ctrl`]
    /// (actuators + constrained dynamics + integration).
    pub fn step_with_ctrl_hook<F>(
        &mut self,
        dt_s: f64,
        mut on_ctrl: F,
    ) -> Result<WorldStepReport, RoboticsImportError>
    where
        F: FnMut(&RoboticsWorld, &PreparedSubstep) -> Result<Vec<f64>, RoboticsImportError>,
    {
        let _ = self.step1(dt_s)?;
        let ctrl = {
            let prep = self
                .world
                .prepared_substep()
                .expect("step1 just populated prepared");
            match on_ctrl(&self.world, prep) {
                Ok(c) => c,
                Err(err) => {
                    self.world.clear_prepared_substep();
                    return Err(err);
                }
            }
        };
        match self.step2_ctrl(&ctrl, &[]) {
            Ok(rep) => Ok(rep),
            Err(err) => {
                self.world.clear_prepared_substep();
                Err(err)
            }
        }
    }

    /// Packed scalar length `[world_state | actuator_activations]` stored in a
    /// [`SimHistory`] scrub frame for this loaded scene.
    #[must_use]
    pub fn scene_state_vector_len(&self) -> usize {
        self.world.state_vector_len() + self.act_dim()
    }

    /// Pack `[world_state | actuator_activations]` into `out` (length
    /// [`Self::scene_state_vector_len`]) for [`SimHistory::push`].
    pub fn pack_scene_state_vector_into(&self, out: &mut [f64]) -> Result<(), RoboticsImportError> {
        let expected = self.scene_state_vector_len();
        if out.len() != expected {
            return Err(RoboticsImportError::SimControl(
                SimControlError::LengthMismatch {
                    field: "scene_state_vector",
                    expected,
                    actual: out.len(),
                },
            ));
        }
        let wlen = self.world.state_vector_len();
        self.world.pack_state_vector_into(&mut out[..wlen])?;
        let mut off = wlen;
        for (st, compiled) in self
            .actuator_states
            .iter()
            .zip(self.compiled_actuators.iter())
        {
            match (st, compiled) {
                (SceneActuatorState::Control(s), CompiledSceneActuator::Control(spec)) => {
                    let sl = s.act(spec.act_dim());
                    out[off..off + sl.len()].copy_from_slice(sl);
                    off += sl.len();
                }
                (SceneActuatorState::DcMotor(s), CompiledSceneActuator::DcMotor { .. }) => {
                    let sl = s.as_slice();
                    out[off..off + sl.len()].copy_from_slice(sl);
                    off += sl.len();
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Atomically restore `[world_state | actuator_activations]` at `time_s`, leaving
    /// both `self.world` and `self.actuator_states` untouched on any validation failure.
    pub fn restore_scene_state_vector(
        &mut self,
        time_s: f64,
        state: &[f64],
    ) -> Result<(), RoboticsImportError> {
        let expected = self.scene_state_vector_len();
        if state.len() != expected {
            return Err(RoboticsImportError::SimControl(
                SimControlError::LengthMismatch {
                    field: "scene_state_vector",
                    expected,
                    actual: state.len(),
                },
            ));
        }
        let wlen = self.world.state_vector_len();
        let act_slice = &state[wlen..];
        let mut next_states = Vec::with_capacity(self.compiled_actuators.len());
        let mut off = 0usize;
        for compiled in &self.compiled_actuators {
            let d = compiled.act_dim();
            let st = if d == 0 {
                compiled.initial_state_at(time_s, self.default_dt_s)?
            } else {
                compiled.state_from_act_at(&act_slice[off..off + d], time_s, self.default_dt_s)?
            };
            off += d;
            next_states.push(st);
        }
        self.world.restore_state_vector(time_s, &state[..wlen])?;
        self.actuator_states = next_states;
        Ok(())
    }

    /// Advance all compiled actuators and [`Self::world`] by `dt_s` under
    /// `base_ctrl + ou_sample` where `ou_sample` is drawn deterministically from
    /// [`OuControlNoise`] (`dt_s`).
    pub fn step_ctrl_with_ou_noise(
        &mut self,
        dt_s: f64,
        base_ctrl: &[f64],
        noise: &mut OuControlNoise,
    ) -> Result<WorldStepReport, RoboticsImportError> {
        let nu = self.actuators.len();
        if base_ctrl.len() != nu {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrl",
                detail: format!("expected length {nu}, got {}", base_ctrl.len()),
            });
        }
        if base_ctrl.iter().any(|v| !v.is_finite()) {
            return Err(RoboticsImportError::SimControl(SimControlError::NonFinite {
                field: "base_ctrl",
            }));
        }
        if nu == 0 {
            return self.step_ctrl(dt_s, base_ctrl);
        }
        let mut noisy = vec![0.0_f64; nu];
        noise
            .sample_into(dt_s, &mut noisy)
            .map_err(RoboticsImportError::SimControl)?;
        for (dst, &b) in noisy.iter_mut().zip(base_ctrl.iter()) {
            *dst += b;
        }
        self.step_ctrl(dt_s, &noisy)
    }

    /// Execute one wall-clock paced interactive frame tick driven by [`StepControl`]
    /// with optional deterministic [`OuControlNoise`] excitation and [`SimHistory`]
    /// recording (capturing both world state and stateful actuator activations).
    pub fn step_interactive_frame_ctrl(
        &mut self,
        wall_dt_s: f64,
        pacer: &mut StepControl,
        base_ctrl: &[f64],
        noise: Option<&mut OuControlNoise>,
        history: Option<&mut SimHistory>,
    ) -> Result<InteractiveFrameReport, RoboticsImportError> {
        self.step_interactive_frame_ctrl_with_perturb(
            wall_dt_s, pacer, base_ctrl, noise, history, None,
        )
    }

    /// Execute one wall-clock paced interactive frame tick driven by [`StepControl`],
    /// recomputing and applying an optional live 3D interactive drag perturbation
    /// `(link, perturb, cfg)` on every physics substep within the frame.
    pub fn step_interactive_frame_ctrl_with_perturb(
        &mut self,
        wall_dt_s: f64,
        pacer: &mut StepControl,
        base_ctrl: &[f64],
        noise: Option<&mut OuControlNoise>,
        history: Option<&mut SimHistory>,
        perturb: Option<(usize, &PerturbState, &PerturbConfig)>,
    ) -> Result<InteractiveFrameReport, RoboticsImportError> {
        self.step_interactive_frame_ctrl_full(
            wall_dt_s, pacer, base_ctrl, noise, history, perturb, None,
        )
    }

    /// Execute one wall-clock paced interactive frame tick driven by [`StepControl`],
    /// recomputing and applying an optional live 3D interactive drag perturbation on
    /// every physics substep and recording every accepted substep into `history` and
    /// `sensor_bank` at exact substep timestamps.
    #[allow(clippy::too_many_arguments)]
    pub fn step_interactive_frame_ctrl_full(
        &mut self,
        wall_dt_s: f64,
        pacer: &mut StepControl,
        base_ctrl: &[f64],
        mut noise: Option<&mut OuControlNoise>,
        mut history: Option<&mut SimHistory>,
        perturb: Option<(usize, &PerturbState, &PerturbConfig)>,
        mut sensor_bank: Option<&mut RoboticsSensorBank>,
    ) -> Result<InteractiveFrameReport, RoboticsImportError> {
        let nu = self.actuators.len();
        if base_ctrl.len() != nu {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrl",
                detail: format!("expected length {nu}, got {}", base_ctrl.len()),
            });
        }
        if base_ctrl.iter().any(|v| !v.is_finite()) {
            return Err(RoboticsImportError::SimControl(SimControlError::NonFinite {
                field: "base_ctrl",
            }));
        }
        if let Some(ref ou) = noise
            && nu > 0
            && ou.state().len() != nu
        {
            return Err(RoboticsImportError::SimControl(
                SimControlError::LengthMismatch {
                    field: "ou_noise",
                    expected: nu,
                    actual: ou.state().len(),
                },
            ));
        }
        let slen = self.scene_state_vector_len();
        if let Some(ref hist) = history
            && hist.state_len() != slen
        {
            return Err(RoboticsImportError::SimControl(
                SimControlError::LengthMismatch {
                    field: "history.state_len",
                    expected: slen,
                    actual: hist.state_len(),
                },
            ));
        }
        if let Some(ref bank) = sensor_bank
            && bank.total_dim() != self.sensor_bank.total_dim
        {
            return Err(RoboticsImportError::InvalidParameter {
                field: "sensor_bank",
                detail: format!(
                    "expected total_dim {}, got {}",
                    self.sensor_bank.total_dim,
                    bank.total_dim()
                ),
            });
        }

        let steps_requested = pacer.steps_for_frame(wall_dt_s);
        let dt_s = pacer.sim_dt_s();
        let mut steps_executed = 0usize;
        let mut last_report = None;
        let mut divergence = pacer.divergence();
        let mut noisy_buf = vec![0.0_f64; nu];
        let mut snap_buf = if history.is_some() {
            vec![0.0_f64; slen]
        } else {
            Vec::new()
        };

        for _ in 0..steps_requested {
            let rep = if let Some(ref mut ou) = noise
                && nu > 0
            {
                ou.sample_into(dt_s, &mut noisy_buf)
                    .map_err(RoboticsImportError::SimControl)?;
                for (dst, &b) in noisy_buf.iter_mut().zip(base_ctrl.iter()) {
                    *dst += b;
                }
                self.step_ctrl_with_perturb(dt_s, &noisy_buf, perturb)?
            } else {
                self.step_ctrl_with_perturb(dt_s, base_ctrl, perturb)?
            };
            steps_executed += 1;
            last_report = Some(rep);
            if let Some(div) = pacer
                .check_state(self.world.qpos())
                .or_else(|| pacer.check_state(self.world.qvel()))
            {
                divergence = Some(div);
                break;
            }
            if let Some(ref mut bank) = sensor_bank {
                self.record_sensor_bank(bank)?;
            }
            if let Some(ref mut hist) = history {
                self.pack_scene_state_vector_into(&mut snap_buf)?;
                hist.push(self.world.time_s(), &snap_buf)
                    .map_err(RoboticsImportError::SimControl)?;
            }
        }

        let (history_len, history_cursor) = history
            .as_deref()
            .map_or((0, 0), |h| (h.len(), h.cursor()));
        Ok(InteractiveFrameReport {
            steps_executed,
            last_report,
            divergence,
            paused: pacer.is_paused(),
            history_len,
            history_cursor,
        })
    }

    /// Scrub `history` to `logical_idx`, atomically restoring both [`Self::world`] and
    /// all stateful actuator activations, and pause `pacer` if supplied.
    pub fn scrub_history_to(
        &mut self,
        history: &mut SimHistory,
        logical_idx: usize,
        pacer: Option<&mut StepControl>,
    ) -> Result<bool, RoboticsImportError> {
        let slen = self.scene_state_vector_len();
        if history.state_len() != slen {
            return Err(RoboticsImportError::SimControl(
                SimControlError::LengthMismatch {
                    field: "history.state_len",
                    expected: slen,
                    actual: history.state_len(),
                },
            ));
        }
        let old_cursor = history.cursor();
        let Some((t, snap)) = history.scrub_to(logical_idx) else {
            return Ok(false);
        };
        let snap_owned = snap.to_vec();
        if let Err(err) = self.restore_scene_state_vector(t, &snap_owned) {
            let _ = history.scrub_to(old_cursor);
            return Err(err);
        }
        if let Some(p) = pacer {
            p.pause();
        }
        Ok(true)
    }

    /// Scrub `history` by signed `delta` frames, atomically restoring both [`Self::world`]
    /// and all stateful actuator activations, and pause `pacer` if supplied.
    pub fn scrub_history_by(
        &mut self,
        history: &mut SimHistory,
        delta: isize,
        pacer: Option<&mut StepControl>,
    ) -> Result<bool, RoboticsImportError> {
        let slen = self.scene_state_vector_len();
        if history.state_len() != slen {
            return Err(RoboticsImportError::SimControl(
                SimControlError::LengthMismatch {
                    field: "history.state_len",
                    expected: slen,
                    actual: history.state_len(),
                },
            ));
        }
        let old_cursor = history.cursor();
        let Some((t, snap)) = history.scrub_by(delta) else {
            return Ok(false);
        };
        let snap_owned = snap.to_vec();
        if let Err(err) = self.restore_scene_state_vector(t, &snap_owned) {
            let _ = history.scrub_to(old_cursor);
            return Err(err);
        }
        if let Some(p) = pacer {
            p.pause();
        }
        Ok(true)
    }

    /// Populate a backend-neutral [`DebugScene`] with all live world overlays plus
    /// frustum wireframes for every MJCF `<camera>` loaded in [`Self::sensor_bank`].
    pub fn populate_debug_scene(
        &mut self,
        scene: &mut DebugScene,
        opts: &DebugOverlayOptions,
    ) -> Result<(), RoboticsImportError> {
        self.world
            .populate_debug_scene_with_cameras(scene, opts, &self.sensor_bank.scene.cameras)?;
        Ok(())
    }

    /// Extract a complete six-stage Level-1 GPU (`f32`) ↔ CPU (`f64`) parity
    /// snapshot ([`WorldParitySnapshot`]) for this loaded scene under `ctrl`
    /// without advancing committed world state, actuator activations, or geom
    /// adhesion settings.
    ///
    /// Populates all 15 fields of `ForwardSnapshot`, including named `<site>`
    /// world positions (`site_xpos`), tendon lengths (`ten_length`), scalar
    /// transmission lengths (`actuator_length`), and scalar actuator outputs
    /// (`actuator_force`).
    pub fn extract_forward_snapshot(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
    ) -> Result<WorldParitySnapshot, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("extract_forward_snapshot dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        let eval = self.evaluate_actuators_inner(Some(dt_s), ctrl)?;
        let mut saved_geom_adhesions: Vec<(usize, f64)> = Vec::new();
        if !eval.link_adhesions.is_empty() {
            let mut gid = 0usize;
            while let Some(a) = self.world.geom_adhesion(gid) {
                saved_geom_adhesions.push((gid, a));
                gid += 1;
            }
            for (&link, &pull_n) in &eval.link_adhesions {
                if let Err(err) = self.world.set_link_adhesion(link, pull_n) {
                    for &(gid, prev) in &saved_geom_adhesions {
                        let _ = self.world.set_geom_adhesion(gid, prev);
                    }
                    return Err(err.into());
                }
            }
        }
        let folded_cmd = if self.world.drivetrain_count() > 0
            || self.world.differential_drivetrain_count() > 0
        {
            match self.world.fold_drivetrains_command(dt_s, &eval.command) {
                Ok(cmd) => cmd,
                Err(err) => {
                    for &(gid, prev) in &saved_geom_adhesions {
                        let _ = self.world.set_geom_adhesion(gid, prev);
                    }
                    return Err(err.into());
                }
            }
        } else {
            eval.command
        };
        let res = self.world.extract_forward_snapshot(
            dt_s,
            &folded_cmd,
            &self.sensor_bank.scene.sites,
            &eval.actuator_lengths,
            &eval.actuator_forces,
        );
        for &(gid, prev) in &saved_geom_adhesions {
            let _ = self.world.set_geom_adhesion(gid, prev);
        }
        Ok(res?)
    }

    /// Run a non-mutating forward-vs-inverse algebraic self-check ([`WorldFwdInvAudit`])
    /// for this loaded MJCF/URDF scene under `ctrl` within `tolerance`, without advancing
    /// committed world state, actuator activations, or geom adhesion values.
    pub fn check_fwdinv(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
        tolerance: f64,
    ) -> Result<WorldFwdInvAudit, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("check_fwdinv dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        let eval = self.evaluate_actuators_inner(Some(dt_s), ctrl)?;
        let mut saved_geom_adhesions: Vec<(usize, f64)> = Vec::new();
        if !eval.link_adhesions.is_empty() {
            let mut gid = 0usize;
            while let Some(a) = self.world.geom_adhesion(gid) {
                saved_geom_adhesions.push((gid, a));
                gid += 1;
            }
            for (&link, &pull_n) in &eval.link_adhesions {
                if let Err(err) = self.world.set_link_adhesion(link, pull_n) {
                    for &(gid, prev) in &saved_geom_adhesions {
                        let _ = self.world.set_geom_adhesion(gid, prev);
                    }
                    return Err(err.into());
                }
            }
        }
        let folded_cmd = if self.world.drivetrain_count() > 0
            || self.world.differential_drivetrain_count() > 0
        {
            match self.world.fold_drivetrains_command(dt_s, &eval.command) {
                Ok(cmd) => cmd,
                Err(err) => {
                    for &(gid, prev) in &saved_geom_adhesions {
                        let _ = self.world.set_geom_adhesion(gid, prev);
                    }
                    return Err(err.into());
                }
            }
        } else {
            eval.command
        };
        let res = self.world.check_fwdinv(dt_s, &folded_cmd, tolerance);
        for &(gid, prev) in &saved_geom_adhesions {
            let _ = self.world.set_geom_adhesion(gid, prev);
        }
        Ok(res?)
    }

    /// Assemble the exact analytical smooth velocity Jacobian
    /// `qDeriv = ∂(qfrc_actuator + qfrc_passive - [qfrc_bias]) / ∂qvel`
    /// (MuJoCo `mjd_smooth_vel`) for this loaded MJCF/URDF scene at the current
    /// `(qpos, qvel, act)` and control vector `ctrl`, without mutating committed
    /// world or actuator state.
    ///
    /// Includes exact analytical velocity derivatives from every compiled
    /// `fs-control` actuator (`ActuatorSpec::eval_derivatives` across `Motor`,
    /// `Position`, `Velocity`, `Damper`, `IntVelocity`, `Cylinder`, `Muscle`,
    /// `General`, plus `DcMotorSpec::derivatives` back-EMF / controller / LuGre /
    /// polynomial actuator damping), passive joint & tendon damping, aerodynamic /
    /// hydrodynamic fluid drag & lift, and analytical RNEA bias (`mjd_rne_vel`).
    pub fn smooth_vel_jacobian(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
        cfg: SmoothVelJacobianConfig,
    ) -> Result<WorldSmoothVelJacobian, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("smooth_vel_jacobian dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        let nu = self.actuators.len();
        if ctrl.len() != nu {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrl",
                detail: format!("expected length {nu}, got {}", ctrl.len()),
            });
        }
        for (i, &v) in ctrl.iter().enumerate() {
            if !v.is_finite() {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "ctrl",
                    detail: format!("non-finite ctrl[{i}] = {v}"),
                });
            }
        }
        let model = Arc::clone(self.world.model());
        let nv = model.dof_count();
        let mut act_dofs: Vec<Vec<usize>> = Vec::new();
        let mut act_jacs: Vec<Vec<f64>> = Vec::new();
        let mut act_df: Vec<f64> = Vec::new();

        if cfg.include_actuation && self.world.config().enable_actuation && nu > 0 {
            let base = BaseState::stationary(Se3::identity());
            let qpos = self.world.qpos();
            let qvel = self.world.qvel();
            let prepared = TransmissionKinematics::prepare(&model, base, qpos, qvel)?;

            let needs_tendons = self
                .actuators
                .iter()
                .any(|a| matches!(a.transmission, Transmission::Tendon { .. }));
            let mut tendon_len = Vec::new();
            let mut tendon_jac = Vec::new();
            if needs_tendons {
                let fk = forward_kinematics_into(&model, base, qpos, qvel, &mut self.art_ws)?;
                let kin_ref = KinematicsRef {
                    world_from_link: fk.world_from_link,
                    body_twist: fk.body_twist,
                };
                for (ti, tendon) in self.compiled_tendons.iter().enumerate() {
                    let ev = evaluate_tendon_into(
                        &model,
                        base,
                        &kin_ref,
                        qpos,
                        qvel,
                        tendon,
                        0.0,
                        &mut self.tendon_ws[ti],
                        None,
                    )?;
                    let mut dense = vec![0.0_f64; nv];
                    for (&c, &v) in self.tendon_ws[ti]
                        .sparse_colind()
                        .iter()
                        .zip(self.tendon_ws[ti].sparse_values().iter())
                    {
                        dense[c] = v;
                    }
                    tendon_len.push(ev.length);
                    tendon_jac.push(dense);
                }
            }
            let snapshots: Vec<TendonSnapshot<'_>> = (0..tendon_len.len())
                .map(|ti| TendonSnapshot {
                    length: tendon_len[ti],
                    jacobian: &tendon_jac[ti],
                    act_force_range: self.compiled_tendons[ti].spec().act_force_range,
                })
                .collect();
            let ctx = TransmissionContext {
                tendons: &snapshots,
                contacts: &[],
            };
            let mut eval = TransmissionEval::new(1, nv);
            for (idx, (lowered, compiled)) in self
                .actuators
                .iter()
                .zip(self.compiled_actuators.iter())
                .enumerate()
            {
                match compiled {
                    CompiledSceneActuator::Unsupported(reason) => {
                        return Err(RoboticsImportError::UnsupportedActuator {
                            index: idx,
                            name: lowered.name.clone(),
                            reason,
                        });
                    }
                    CompiledSceneActuator::BodyAdhesion { .. } => {}
                    CompiledSceneActuator::Control(spec) => {
                        evaluate_transmission_into(
                            &model,
                            &prepared,
                            qpos,
                            qvel,
                            &lowered.transmission,
                            &ctx,
                            &mut eval,
                        )?;
                        let len = eval.lengths()[0];
                        let vel = eval.velocities()[0];
                        let SceneActuatorState::Control(ref old_state) = self.actuator_states[idx]
                        else {
                            return Err(RoboticsImportError::InvalidParameter {
                                field: "actuator_states",
                                detail: format!("internal control state mismatch at actuator #{idx}"),
                            });
                        };
                        let derivs =
                            spec.eval_derivatives(old_state, dt_s, &[ctrl[idx]], &[len], &[vel])?;
                        let df_dvel = derivs.d_force_d_vel[0][0];
                        if df_dvel != 0.0 {
                            let row = eval.row(0);
                            let mut cols = Vec::new();
                            let mut vals = Vec::new();
                            for (d, &j) in row.iter().enumerate() {
                                if j != 0.0 {
                                    cols.push(d);
                                    vals.push(j);
                                }
                            }
                            if !cols.is_empty() {
                                act_dofs.push(cols);
                                act_jacs.push(vals);
                                act_df.push(df_dvel);
                            }
                        }
                    }
                    CompiledSceneActuator::DcMotor {
                        spec,
                        input_channel,
                        damping_poly,
                        ctrl_range,
                        force_range,
                    } => {
                        evaluate_transmission_into(
                            &model,
                            &prepared,
                            qpos,
                            qvel,
                            &lowered.transmission,
                            &ctx,
                            &mut eval,
                        )?;
                        let len = eval.lengths()[0];
                        let vel = eval.velocities()[0];
                        let SceneActuatorState::DcMotor(old_state) = self.actuator_states[idx]
                        else {
                            return Err(RoboticsImportError::InvalidParameter {
                                field: "actuator_states",
                                detail: format!("internal dcmotor state mismatch at actuator #{idx}"),
                            });
                        };
                        let mut u = ctrl[idx];
                        if let Some([lo, hi]) = *ctrl_range {
                            u = u.clamp(lo, hi);
                        }
                        let dc_cmd = match input_channel {
                            DcMotorInputChannel::None => DcMotorCommand::voltage(0.0),
                            DcMotorInputChannel::Voltage => DcMotorCommand::voltage(u),
                            DcMotorInputChannel::Position => DcMotorCommand::pid(u, 0.0, 0.0),
                            DcMotorInputChannel::Velocity => DcMotorCommand::pid(0.0, u, 0.0),
                            DcMotorInputChannel::Feedforward => DcMotorCommand::pid(0.0, 0.0, u),
                        };
                        let derivs = spec.derivatives(
                            &old_state,
                            dt_s,
                            dc_cmd,
                            len,
                            vel,
                            spec.thermal.t_amb_k,
                        )?;
                        let raw_tau = derivs.output.torque_total_nm;
                        let clamped_out =
                            force_range.is_some_and(|[lo, hi]| raw_tau <= lo || raw_tau >= hi);
                        let d_elec = if clamped_out {
                            0.0
                        } else {
                            derivs.d_torque_total[5]
                        };
                        let [b0, b1, b2] = *damping_poly;
                        let d_damp = -(b0 + 2.0 * b1 * vel.abs() + 3.0 * b2 * (vel * vel));
                        let df_dvel = d_elec + d_damp;
                        if df_dvel != 0.0 {
                            let row = eval.row(0);
                            let mut cols = Vec::new();
                            let mut vals = Vec::new();
                            for (d, &j) in row.iter().enumerate() {
                                if j != 0.0 {
                                    cols.push(d);
                                    vals.push(j);
                                }
                            }
                            if !cols.is_empty() {
                                act_dofs.push(cols);
                                act_jacs.push(vals);
                                act_df.push(df_dvel);
                            }
                        }
                    }
                }
            }
        }

        let act_rows: Vec<SparseVelDerivRow<'_>> = (0..act_dofs.len())
            .map(|i| SparseVelDerivRow {
                dof_indices: &act_dofs[i],
                jacobian: &act_jacs[i],
                df_dvel: act_df[i],
            })
            .collect();
        let has_jnt_frc_limits = (0..model.link_count())
            .any(|li| self.world.joint_actuator_frc_range(li).is_some());
        let mut world_cmd = WorldCommand::zero(nv);
        if cfg.include_actuation
            && self.world.config().enable_actuation
            && has_jnt_frc_limits
            && nu > 0
        {
            let eval_act = self.evaluate_actuators_inner(Some(dt_s), ctrl)?;
            let qvel = self.world.qvel();
            for d in 0..nv {
                world_cmd.qfrc_act_other[d] = eval_act.command.qfrc_act_other[d]
                    - eval_act.command.act_stiffness[d] * eval_act.command.act_displacement[d]
                    - eval_act.command.act_damping[d] * qvel[d];
            }
        }
        Ok(self.world.smooth_vel_jacobian(&world_cmd, &act_rows, cfg)?)
    }

    /// Compute discrete-time finite-difference state-transition Jacobians `(A, B)`
    /// (and optional sensor Jacobians `(C, D)` when `config.include_sensors == true`)
    /// on the full MuJoCo state tangent `[dq (nv) | dv (nv) | da (na)]` with respect
    /// to actuator control vector `ctrl` (`nu = self.actuators.len()`), matching
    /// MuJoCo `mjd_transitionFD`.
    ///
    /// - Perturbs `qpos` and differences outputs on `R^n × SO(3)^k × SE(3)^m` via
    ///   [`integrate_pos_into`] / [`differentiate_pos_into`].
    /// - Automatically switches centered stencils to exact one-sided forward or
    ///   backward stencils whenever `ctrl[i]` or `act[k]` lies within `config.eps`
    ///   of its clamping boundary (`ctrlrange` / `actrange`), avoiding biased
    ///   `0.5 * deriv` saturation artifacts.
    /// - Strictly non-mutating: always restores the scene to its exact pre-call
    ///   [`RoboticsSceneCheckpoint`], even on error.
    #[allow(clippy::too_many_lines)]
    pub fn transition_fd(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
        config: TransitionFdConfig,
    ) -> Result<TransitionLinearization, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("transition_fd dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if !(config.eps.is_finite() && config.eps > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "eps",
                detail: format!("transition_fd eps must be finite and > 0, got {}", config.eps),
            });
        }
        let nu = self.actuators.len();
        if ctrl.len() != nu {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrl",
                detail: format!("expected length {nu}, got {}", ctrl.len()),
            });
        }
        for (i, &u) in ctrl.iter().enumerate() {
            if !u.is_finite() {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "ctrl",
                    detail: format!("non-finite ctrl[{i}] = {u}"),
                });
            }
        }

        let cp = self.checkpoint_full();
        let model = Arc::clone(self.world.model());
        let nv = model.dof_count();
        let na = self.act_dim();
        let nx = 2 * nv + na;
        let ns = if config.include_sensors {
            self.sensor_bank.total_dim
        } else {
            0
        };
        let eps = config.eps;
        let q0 = self.world.qpos().to_vec();
        let v0 = self.world.qvel().to_vec();
        let act0 = self.actuator_activations();

        // Collect per-activation-slot optional clamp ranges aligned with `act0`.
        let mut act_ranges: Vec<Option<[f64; 2]>> = Vec::with_capacity(na);
        for (lowered, compiled) in self.actuators.iter().zip(self.compiled_actuators.iter()) {
            let dim = compiled.act_dim();
            match compiled {
                CompiledSceneActuator::Control(_) => {
                    for _ in 0..dim {
                        act_ranges.push(lowered.act_range);
                    }
                }
                CompiledSceneActuator::DcMotor { spec, .. } => {
                    let slots = spec.slots();
                    for slot_i in 0..slots.num_slots {
                        let r = if slots.integral == Some(slot_i)
                            && spec.controller.integral_max > 0.0
                        {
                            Some([-spec.controller.integral_max, spec.controller.integral_max])
                        } else {
                            None
                        };
                        act_ranges.push(r);
                    }
                }
                CompiledSceneActuator::BodyAdhesion { .. } | CompiledSceneActuator::Unsupported(_) => {}
            }
        }
        let ctrl_ranges: Vec<Option<[f64; 2]>> = self.actuators.iter().map(|a| a.ctrl_range).collect();

        let res = (|| -> Result<TransitionLinearization, RoboticsImportError> {
            let mut eval_probe = |q_in: &[f64],
                                  v_in: &[f64],
                                  act_in: &[f64],
                                  ctrl_in: &[f64]|
             -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), RoboticsImportError> {
                self.restore_full(&cp)?;
                self.world.set_qpos_qvel_in_place_for_fd(q_in, v_in);
                if na > 0 {
                    update_actuator_states_preserving_history(
                        &mut self.actuator_states,
                        &self.compiled_actuators,
                        act_in,
                    )?;
                }
                self.step_ctrl(dt_s, ctrl_in)?;
                let qn = self.world.qpos().to_vec();
                let vn = self.world.qvel().to_vec();
                let an = self.actuator_activations();
                let mut sn = vec![0.0_f64; ns];
                if config.include_sensors && ns > 0 {
                    self.evaluate_sensors(&mut sn)?;
                }
                Ok((qn, vn, an, sn))
            };

            // Nominal probe is always evaluated when `!centered` or any boundary stencil falls back to 1-sided.
            let mut nom_cache: Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = None;
            if !config.centered {
                nom_cache = Some(eval_probe(&q0, &v0, &act0, ctrl)?);
            }

            let mut a = vec![0.0_f64; nx * nx];
            let mut b = vec![0.0_f64; nx * nu];
            let mut c = config.include_sensors.then(|| vec![0.0_f64; ns * nx]);
            let mut d = config.include_sensors.then(|| vec![0.0_f64; ns * nu]);

            let mut dir = vec![0.0_f64; nv];
            let mut q_pert = vec![0.0_f64; q0.len()];
            let mut dq_col = vec![0.0_f64; nv];

            // Position tangent columns 0..nv.
            for col in 0..nv {
                dir.fill(0.0);
                dir[col] = 1.0;
                integrate_pos_into(&model, &q0, &dir, eps, &mut q_pert)?;
                let (qp, vp, ap, sp) = eval_probe(&q_pert, &v0, &act0, ctrl)?;
                let (qm, vm, am, sm, denom) = if config.centered {
                    integrate_pos_into(&model, &q0, &dir, -eps, &mut q_pert)?;
                    let (qm, vm, am, sm) = eval_probe(&q_pert, &v0, &act0, ctrl)?;
                    (qm, vm, am, sm, 2.0 * eps)
                } else {
                    let (qm, vm, am, sm) = nom_cache.as_ref().expect("nom").clone();
                    (qm, vm, am, sm, eps)
                };
                differentiate_pos_into(&model, &qm, &qp, denom, &mut dq_col)?;
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    a[row * nx + col] = dq_col[row];
                    a[(nv + row) * nx + col] = (vp[row] - vm[row]) * inv_d;
                }
                for row in 0..na {
                    a[(2 * nv + row) * nx + col] = (ap[row] - am[row]) * inv_d;
                }
                if let Some(ref mut c_mat) = c {
                    for row in 0..ns {
                        c_mat[row * nx + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            // Velocity columns nv..2*nv.
            let mut v_pert = v0.clone();
            for col in 0..nv {
                v_pert.copy_from_slice(&v0);
                v_pert[col] += eps;
                let (qp, vp, ap, sp) = eval_probe(&q0, &v_pert, &act0, ctrl)?;
                let (qm, vm, am, sm, denom) = if config.centered {
                    v_pert.copy_from_slice(&v0);
                    v_pert[col] -= eps;
                    let (qm, vm, am, sm) = eval_probe(&q0, &v_pert, &act0, ctrl)?;
                    (qm, vm, am, sm, 2.0 * eps)
                } else {
                    let (qm, vm, am, sm) = nom_cache.as_ref().expect("nom").clone();
                    (qm, vm, am, sm, eps)
                };
                differentiate_pos_into(&model, &qm, &qp, denom, &mut dq_col)?;
                let inv_d = 1.0 / denom;
                let xcol = nv + col;
                for row in 0..nv {
                    a[row * nx + xcol] = dq_col[row];
                    a[(nv + row) * nx + xcol] = (vp[row] - vm[row]) * inv_d;
                }
                for row in 0..na {
                    a[(2 * nv + row) * nx + xcol] = (ap[row] - am[row]) * inv_d;
                }
                if let Some(ref mut c_mat) = c {
                    for row in 0..ns {
                        c_mat[row * nx + xcol] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            // Activation columns 2*nv..2*nv+na (boundary-clamped against `act_range`).
            let mut act_pert = act0.clone();
            for col in 0..na {
                let Some(stencil) = clamped_fd_stencil(act0[col], eps, act_ranges[col], config.centered) else {
                    continue;
                };
                let (qp, vp, ap, sp, qm, vm, am, sm, denom) = match stencil {
                    FdStencil::TwoSided { hi, lo, denom } => {
                        act_pert.copy_from_slice(&act0);
                        act_pert[col] = hi;
                        let (qp, vp, ap, sp) = eval_probe(&q0, &v0, &act_pert, ctrl)?;
                        act_pert.copy_from_slice(&act0);
                        act_pert[col] = lo;
                        let (qm, vm, am, sm) = eval_probe(&q0, &v0, &act_pert, ctrl)?;
                        (qp, vp, ap, sp, qm, vm, am, sm, denom)
                    }
                    FdStencil::Forward { hi, denom } => {
                        if nom_cache.is_none() {
                            nom_cache = Some(eval_probe(&q0, &v0, &act0, ctrl)?);
                        }
                        let (qm, vm, am, sm) = nom_cache.as_ref().expect("nom").clone();
                        act_pert.copy_from_slice(&act0);
                        act_pert[col] = hi;
                        let (qp, vp, ap, sp) = eval_probe(&q0, &v0, &act_pert, ctrl)?;
                        (qp, vp, ap, sp, qm, vm, am, sm, denom)
                    }
                    FdStencil::Backward { lo, denom } => {
                        if nom_cache.is_none() {
                            nom_cache = Some(eval_probe(&q0, &v0, &act0, ctrl)?);
                        }
                        let (qp, vp, ap, sp) = nom_cache.as_ref().expect("nom").clone();
                        act_pert.copy_from_slice(&act0);
                        act_pert[col] = lo;
                        let (qm, vm, am, sm) = eval_probe(&q0, &v0, &act_pert, ctrl)?;
                        (qp, vp, ap, sp, qm, vm, am, sm, denom)
                    }
                };
                differentiate_pos_into(&model, &qm, &qp, denom, &mut dq_col)?;
                let inv_d = 1.0 / denom;
                let xcol = 2 * nv + col;
                for row in 0..nv {
                    a[row * nx + xcol] = dq_col[row];
                    a[(nv + row) * nx + xcol] = (vp[row] - vm[row]) * inv_d;
                }
                for row in 0..na {
                    a[(2 * nv + row) * nx + xcol] = (ap[row] - am[row]) * inv_d;
                }
                if let Some(ref mut c_mat) = c {
                    for row in 0..ns {
                        c_mat[row * nx + xcol] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            // Control columns 0..nu (boundary-clamped against `ctrl_range`).
            let mut ctrl_pert = ctrl.to_vec();
            for col in 0..nu {
                let Some(stencil) = clamped_fd_stencil(ctrl[col], eps, ctrl_ranges[col], config.centered) else {
                    continue;
                };
                let (qp, vp, ap, sp, qm, vm, am, sm, denom) = match stencil {
                    FdStencil::TwoSided { hi, lo, denom } => {
                        ctrl_pert.copy_from_slice(ctrl);
                        ctrl_pert[col] = hi;
                        let (qp, vp, ap, sp) = eval_probe(&q0, &v0, &act0, &ctrl_pert)?;
                        ctrl_pert.copy_from_slice(ctrl);
                        ctrl_pert[col] = lo;
                        let (qm, vm, am, sm) = eval_probe(&q0, &v0, &act0, &ctrl_pert)?;
                        (qp, vp, ap, sp, qm, vm, am, sm, denom)
                    }
                    FdStencil::Forward { hi, denom } => {
                        if nom_cache.is_none() {
                            nom_cache = Some(eval_probe(&q0, &v0, &act0, ctrl)?);
                        }
                        let (qm, vm, am, sm) = nom_cache.as_ref().expect("nom").clone();
                        ctrl_pert.copy_from_slice(ctrl);
                        ctrl_pert[col] = hi;
                        let (qp, vp, ap, sp) = eval_probe(&q0, &v0, &act0, &ctrl_pert)?;
                        (qp, vp, ap, sp, qm, vm, am, sm, denom)
                    }
                    FdStencil::Backward { lo, denom } => {
                        if nom_cache.is_none() {
                            nom_cache = Some(eval_probe(&q0, &v0, &act0, ctrl)?);
                        }
                        let (qp, vp, ap, sp) = nom_cache.as_ref().expect("nom").clone();
                        ctrl_pert.copy_from_slice(ctrl);
                        ctrl_pert[col] = lo;
                        let (qm, vm, am, sm) = eval_probe(&q0, &v0, &act0, &ctrl_pert)?;
                        (qp, vp, ap, sp, qm, vm, am, sm, denom)
                    }
                };
                differentiate_pos_into(&model, &qm, &qp, denom, &mut dq_col)?;
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    b[row * nu + col] = dq_col[row];
                    b[(nv + row) * nu + col] = (vp[row] - vm[row]) * inv_d;
                }
                for row in 0..na {
                    b[(2 * nv + row) * nu + col] = (ap[row] - am[row]) * inv_d;
                }
                if let Some(ref mut d_mat) = d {
                    for row in 0..ns {
                        d_mat[row * nu + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            Ok(TransitionLinearization {
                nx,
                nv,
                na,
                nu,
                ns,
                a,
                b,
                c,
                d,
                centered: config.centered,
                eps,
            })
        })();

        // Always restore full scene state (world + actuator activations), even on error.
        let _ = self.restore_full(&cp);
        res
    }

    /// Compute finite-difference Jacobians `(DfDq, DfDv, DfDa)` of contact-consistent
    /// discrete inverse dynamics `qfrc_inverse(q, v, a)` (and optional sensor Jacobians
    /// `(DsDq, DsDv, DsDa)` when `config.include_sensors == true`) for this loaded
    /// MJCF/URDF scene under `ctrl` on the articulated Lie tangent manifold
    /// `R^n × SO(3)^k × SE(3)^m` without mutating committed world state, actuator
    /// activations, or geom adhesion settings (matching MuJoCo `mjd_inverseFD`).
    #[allow(clippy::too_many_lines)]
    pub fn inverse_fd(
        &mut self,
        dt_s: f64,
        ctrl: &[f64],
        qacc_discrete: &[f64],
        config: InverseFdConfig,
    ) -> Result<InverseDynamicsJacobians, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("inverse_fd dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if !(config.eps.is_finite() && config.eps > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "eps",
                detail: format!("inverse_fd eps must be finite and > 0, got {}", config.eps),
            });
        }
        let nu = self.actuators.len();
        if ctrl.len() != nu {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrl",
                detail: format!("expected length {nu}, got {}", ctrl.len()),
            });
        }
        for (i, &u) in ctrl.iter().enumerate() {
            if !u.is_finite() {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "ctrl",
                    detail: format!("non-finite ctrl[{i}] = {u}"),
                });
            }
        }
        let nv = self.world.model().dof_count();
        if qacc_discrete.len() != nv {
            return Err(RoboticsImportError::InvalidParameter {
                field: "qacc_discrete",
                detail: format!("expected length {nv}, got {}", qacc_discrete.len()),
            });
        }
        for (i, &a) in qacc_discrete.iter().enumerate() {
            if !a.is_finite() {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "qacc_discrete",
                    detail: format!("non-finite qacc_discrete[{i}] = {a}"),
                });
            }
        }

        let cp = self.checkpoint_full();
        let model = Arc::clone(self.world.model());
        let q0 = self.world.qpos().to_vec();
        let v0 = self.world.qvel().to_vec();
        let a0 = qacc_discrete.to_vec();
        let ns = if config.include_sensors {
            self.sensor_bank.total_dim
        } else {
            0
        };
        let eps = config.eps;

        let res = (|| -> Result<InverseDynamicsJacobians, RoboticsImportError> {
            let mut eval_probe = |q_in: &[f64],
                                  v_in: &[f64],
                                  a_in: &[f64]|
             -> Result<(Vec<f64>, Vec<f64>), RoboticsImportError> {
                self.world.set_qpos_qvel_qacc_in_place_for_fd(q_in, v_in, a_in);
                let eval = self.evaluate_actuators_inner(Some(dt_s), ctrl)?;
                let mut saved_adh: Vec<(usize, f64)> = Vec::new();
                if !eval.link_adhesions.is_empty() {
                    let mut gid = 0usize;
                    while let Some(adh) = self.world.geom_adhesion(gid) {
                        saved_adh.push((gid, adh));
                        gid += 1;
                    }
                    for (&link, &pull_n) in &eval.link_adhesions {
                        if let Err(err) = self.world.set_link_adhesion(link, pull_n) {
                            for &(gid, prev) in &saved_adh {
                                let _ = self.world.set_geom_adhesion(gid, prev);
                            }
                            return Err(err.into());
                        }
                    }
                }
                let folded_cmd = if self.world.drivetrain_count() > 0
                    || self.world.differential_drivetrain_count() > 0
                {
                    match self.world.fold_drivetrains_command(dt_s, &eval.command) {
                        Ok(cmd) => cmd,
                        Err(err) => {
                            for &(gid, prev) in &saved_adh {
                                let _ = self.world.set_geom_adhesion(gid, prev);
                            }
                            return Err(err.into());
                        }
                    }
                } else {
                    eval.command
                };
                let inv_res = self.world.inverse_discrete(dt_s, &folded_cmd, a_in);
                for &(gid, prev) in &saved_adh {
                    let _ = self.world.set_geom_adhesion(gid, prev);
                }
                let inv = inv_res?;
                let mut s_out = vec![0.0_f64; ns];
                if config.include_sensors && ns > 0 {
                    self.evaluate_sensors(&mut s_out)?;
                }
                Ok((inv.qfrc_inverse, s_out))
            };

            let (f_nom, s_nom) = if config.centered {
                (Vec::new(), Vec::new())
            } else {
                eval_probe(&q0, &v0, &a0)?
            };

            let mut df_dq = vec![0.0_f64; nv * nv];
            let mut df_dv = vec![0.0_f64; nv * nv];
            let mut df_da = vec![0.0_f64; nv * nv];
            let mut ds_dq = config.include_sensors.then(|| vec![0.0_f64; ns * nv]);
            let mut ds_dv = config.include_sensors.then(|| vec![0.0_f64; ns * nv]);
            let mut ds_da = config.include_sensors.then(|| vec![0.0_f64; ns * nv]);

            let mut dir = vec![0.0_f64; nv];
            let mut q_pert = vec![0.0_f64; q0.len()];
            let mut v_pert = v0.clone();
            let mut a_pert = a0.clone();

            for col in 0..nv {
                dir.fill(0.0);
                dir[col] = 1.0;
                integrate_pos_into(&model, &q0, &dir, eps, &mut q_pert)?;
                let (fp, sp) = eval_probe(&q_pert, &v0, &a0)?;
                let (fm, sm, denom) = if config.centered {
                    integrate_pos_into(&model, &q0, &dir, -eps, &mut q_pert)?;
                    let (fm, sm) = eval_probe(&q_pert, &v0, &a0)?;
                    (fm, sm, 2.0 * eps)
                } else {
                    (f_nom.clone(), s_nom.clone(), eps)
                };
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    df_dq[row * nv + col] = (fp[row] - fm[row]) * inv_d;
                }
                if let Some(ref mut smat) = ds_dq {
                    for row in 0..ns {
                        smat[row * nv + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            for col in 0..nv {
                v_pert.copy_from_slice(&v0);
                v_pert[col] += eps;
                let (fp, sp) = eval_probe(&q0, &v_pert, &a0)?;
                let (fm, sm, denom) = if config.centered {
                    v_pert.copy_from_slice(&v0);
                    v_pert[col] -= eps;
                    let (fm, sm) = eval_probe(&q0, &v_pert, &a0)?;
                    (fm, sm, 2.0 * eps)
                } else {
                    (f_nom.clone(), s_nom.clone(), eps)
                };
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    df_dv[row * nv + col] = (fp[row] - fm[row]) * inv_d;
                }
                if let Some(ref mut smat) = ds_dv {
                    for row in 0..ns {
                        smat[row * nv + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            for col in 0..nv {
                a_pert.copy_from_slice(&a0);
                a_pert[col] += eps;
                let (fp, sp) = eval_probe(&q0, &v0, &a_pert)?;
                let (fm, sm, denom) = if config.centered {
                    a_pert.copy_from_slice(&a0);
                    a_pert[col] -= eps;
                    let (fm, sm) = eval_probe(&q0, &v0, &a_pert)?;
                    (fm, sm, 2.0 * eps)
                } else {
                    (f_nom.clone(), s_nom.clone(), eps)
                };
                let inv_d = 1.0 / denom;
                for row in 0..nv {
                    df_da[row * nv + col] = (fp[row] - fm[row]) * inv_d;
                }
                if let Some(ref mut smat) = ds_da {
                    for row in 0..ns {
                        smat[row * nv + col] = (sp[row] - sm[row]) * inv_d;
                    }
                }
            }

            Ok(InverseDynamicsJacobians {
                nv,
                ns,
                df_dq,
                df_dv,
                df_da,
                ds_dq,
                ds_dv,
                ds_da,
                centered: config.centered,
                eps,
            })
        })();

        let _ = self.restore_full(&cp);
        res
    }

    /// Borrow the underlying [`fs_mbd::articulated::tendon::TendonSpec`] of registered tendon `index`.
    #[must_use]
    pub fn tendon_spec(
        &self,
        index: usize,
    ) -> Option<&fs_mbd::articulated::tendon::TendonSpec> {
        self.compiled_tendons.get(index).map(CompiledTendon::spec)
    }

    /// Number of compiled tendons in this scene.
    #[must_use]
    pub fn tendon_count(&self) -> usize {
        self.compiled_tendons.len()
    }

    /// Replace the [`fs_mbd::articulated::tendon::TendonSpec`] of registered tendon `index`
    /// in both the scene transmission cache and the live [`RoboticsWorld`].
    ///
    /// # Errors
    /// Refuses out-of-range `index` or invalid tendon specs without mutating state.
    pub fn set_tendon_spec(
        &mut self,
        index: usize,
        spec: fs_mbd::articulated::tendon::TendonSpec,
    ) -> Result<(), RoboticsImportError> {
        if index >= self.compiled_tendons.len() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "tendon_index",
                detail: format!(
                    "tendon index {index} out of range (len={})",
                    self.compiled_tendons.len()
                ),
            });
        }
        let model = Arc::clone(self.world.model());
        let compiled = CompiledTendon::compile(&model, spec.clone())
            .map_err(|e| RoboticsImportError::World(RoboticsWorldError::Tendon(e)))?;
        self.world.set_tendon_spec(index, spec)?;
        self.compiled_tendons[index] = compiled;
        Ok(())
    }

    /// Number of pure-visual Linear Blend Skinning assets loaded (`Q4`, 0 physics DOFs).
    #[must_use]
    pub fn skin_count(&self) -> usize {
        self.skins.len()
    }

    /// Borrow a loaded [`SkinAsset`] by index (`Q4`).
    #[must_use]
    pub fn skin(&self, index: usize) -> Option<&SkinAsset> {
        self.skins.get(index)
    }

    /// Evaluate Linear Blend Skinning deformed vertices and smooth unit normals for skin
    /// `index` at the current world pose (`Q4`, 0 physics DOFs).
    ///
    /// # Errors
    /// Refuses out-of-range skin indices, unresolved bone body names, or mismatched
    /// output slice lengths.
    pub fn evaluate_skin_mesh(
        &mut self,
        index: usize,
        out_verts: &mut [[f64; 3]],
        out_normals: &mut [[f64; 3]],
    ) -> Result<(), RoboticsImportError> {
        let bone_names: Vec<String> = {
            let skin = self.skins.get(index).ok_or_else(|| {
                RoboticsImportError::InvalidParameter {
                    field: "skin_index",
                    detail: format!("skin index {index} out of range 0..{}", self.skins.len()),
                }
            })?;
            skin.bones.iter().map(|b| b.body_name.clone()).collect()
        };
        let mut bone_poses = Vec::with_capacity(bone_names.len());
        for body_name in &bone_names {
            let pose = if body_name == "world" {
                Se3::identity()
            } else {
                self.body_pose_by_name(body_name)?
            };
            let t = pose.translation();
            let q = *pose.rotation().as_quat();
            bone_poses.push(([t.x, t.y, t.z], [q.w, q.x, q.y, q.z]));
        }
        let skin = &self.skins[index];
        skin.evaluate_skin_into(&bone_poses, out_verts, out_normals)
            .map_err(|e| RoboticsImportError::InvalidParameter {
                field: "skin",
                detail: e.to_string(),
            })
    }

    /// Clone this scene into an independent worker instance for parallel deterministic
    /// rollouts (preserving live model, geom frictions, actuator specs, tendons,
    /// drivetrains, and full checkpoint state). Returns `Ok(None)` if the scene was not
    /// loaded from an MJCF document.
    #[cfg(feature = "robotics-sysid")]
    pub(crate) fn clone_for_parallel_rollout(&self) -> Result<Option<Self>, RoboticsImportError> {
        let Some(ref doc) = self.source_mjcf else {
            return Ok(None);
        };
        let mut load_opts = RoboticsImportOptions::default();
        load_opts.base_config = self.world.config().clone();
        load_opts.apply_mjcf_options = false;
        let mut cloned = Self::from_mjcf_doc(doc, &RobotImportOptions::default(), &load_opts)?;
        cloned.replace_model_preserving_topology(Arc::clone(self.world.model()))?;
        for &gid in self.geom_id_by_name.values() {
            if let Some(fric) = self.world.geom_friction(gid) {
                cloned.world.set_geom_friction_tuple(gid, fric)?;
            }
        }
        for ti in 0..self.compiled_tendons.len() {
            cloned.set_tendon_spec(ti, self.compiled_tendons[ti].spec().clone())?;
        }
        for act_idx in 0..self.actuators.len() {
            if let Some(g) = self.actuator_gain(act_idx) {
                let _ = cloned.set_actuator_gain(act_idx, g);
            }
            if let Some(kv) = self.actuator_kv(act_idx) {
                let _ = cloned.set_actuator_kv(act_idx, kv);
            }
        }
        for dt_idx in 0..self.drivetrain_count() {
            if let Some(spec) = self.drivetrain_spec(dt_idx) {
                if dt_idx < cloned.drivetrain_count() {
                    cloned.set_drivetrain_spec(dt_idx, *spec)?;
                } else if let Some(link_idx) = self.world.drivetrain_link(dt_idx) {
                    cloned.world.add_joint_drivetrain(link_idx, *spec)?;
                    cloned.drivetrain_export_meta.push(None);
                }
            }
        }
        for diff_idx in cloned.differential_drivetrain_count()..self.differential_drivetrain_count() {
            if let (Some((la, lb)), Some(pair)) = (
                self.world.differential_drivetrain_links(diff_idx),
                self.differential_drivetrain_pair(diff_idx),
            ) {
                cloned.world.add_differential_drivetrain_pair(la, lb, *pair)?;
                cloned.differential_drivetrain_export_meta.push(None);
            }
        }
        let cp = self.checkpoint_full();
        cloned.restore_full(&cp)?;
        Ok(Some(cloned))
    }

    /// Current `[min, max]` length range for actuator `actuator_index` (`[0.0, 0.0]` if unset).
    #[must_use]
    pub fn actuator_length_range(&self, actuator_index: usize) -> Option<[f64; 2]> {
        self.actuator_length_ranges.get(actuator_index).copied()
    }

    fn apply_actuator_lengthrange(
        &mut self,
        actuator_index: usize,
        range: [f64; 2],
    ) -> Result<(), RoboticsImportError> {
        self.actuator_length_ranges[actuator_index] = range;
        if let CompiledSceneActuator::Control(old_spec) = &self.compiled_actuators[actuator_index] {
            let mut fl = *old_spec.force_law();
            let mut changed = false;
            if let GainLaw::Muscle(ref mut p) = fl.gain {
                p.length_range = range;
                changed = true;
            }
            if let BiasLaw::Muscle(ref mut p) = fl.bias {
                p.length_range = range;
                changed = true;
            }
            if changed {
                let mut rebuilt = ActuatorSpec::new(*old_spec.dyn_law(), fl)?
                    .with_act_early(old_spec.act_early());
                if let Some(cr) = old_spec.ctrl_range() {
                    rebuilt = rebuilt.with_ctrl_range(cr)?;
                }
                if let Some(fr) = old_spec.force_range() {
                    rebuilt = rebuilt.with_force_range(fr)?;
                }
                if let Some(wp) = old_spec.wrap_period() {
                    rebuilt = rebuilt.with_wrap_period(wp)?;
                }
                if let Some(ch) = old_spec.delay().copied() {
                    rebuilt = rebuilt.with_delay(ch)?;
                }
                self.compiled_actuators[actuator_index] = CompiledSceneActuator::Control(rebuilt);
            }
        }
        Ok(())
    }

    /// Compute and apply the automatic `[min, max]` length range for one actuator,
    /// matching MuJoCo `mj_setLengthRange` (`engine_lengthrange.c:1-201`) and
    /// `mjCModel::LengthRange` (`user_model.cc:2586-2595`).
    ///
    /// Runs in a non-destructive scratch world with gravity, contacts, passive springs,
    /// passive dampers, joint frictionloss, and actuation disabled while keeping joint
    /// limits, tendon limits, and bilateral equalities active; never mutates `self.world`.
    /// When the actuator is a muscle, automatically updates its compiled `ForceLaw::Muscle`
    /// `length_range` in place.
    #[allow(clippy::too_many_lines)]
    pub fn compute_actuator_lengthrange(
        &mut self,
        actuator_index: usize,
        opts: LengthRangeOptions,
    ) -> Result<LengthRangeReceipt, RoboticsImportError> {
        let nu = self.actuators.len();
        if actuator_index >= nu {
            return Err(RoboticsImportError::InvalidParameter {
                field: "actuator_index",
                detail: format!("actuator index {actuator_index} out of range (len={nu})"),
            });
        }
        if !(opts.accel.is_finite() && opts.accel > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "lengthrange.accel",
                detail: format!("accel must be finite and > 0, got {}", opts.accel),
            });
        }
        if !(opts.max_force.is_finite() && opts.max_force >= 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "lengthrange.max_force",
                detail: format!("max_force must be finite and >= 0, got {}", opts.max_force),
            });
        }
        if !(opts.timeconst.is_finite() && opts.timeconst >= 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "lengthrange.timeconst",
                detail: format!("timeconst must be finite and >= 0, got {}", opts.timeconst),
            });
        }
        if !(opts.timestep.is_finite() && opts.timestep > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "lengthrange.timestep",
                detail: format!("timestep must be finite and > 0, got {}", opts.timestep),
            });
        }
        if !(opts.int_total.is_finite() && opts.int_total > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "lengthrange.int_total",
                detail: format!("int_total must be finite and > 0, got {}", opts.int_total),
            });
        }
        if !(opts.interval.is_finite() && opts.interval > 0.0 && opts.interval <= opts.int_total) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "lengthrange.interval",
                detail: format!(
                    "interval must satisfy 0 < interval <= int_total, got {} (int_total={})",
                    opts.interval, opts.int_total
                ),
            });
        }
        if !(opts.tol_range.is_finite() && opts.tol_range >= 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "lengthrange.tol_range",
                detail: format!("tol_range must be finite and >= 0, got {}", opts.tol_range),
            });
        }

        let cur = self.actuator_length_ranges[actuator_index];
        let is_muscle = matches!(
            &self.compiled_actuators[actuator_index],
            CompiledSceneActuator::Control(s)
                if matches!(s.force_law().gain, GainLaw::Muscle(_))
                    || matches!(s.force_law().bias, BiasLaw::Muscle(_))
        );
        let is_user = matches!(
            self.actuator_specs[actuator_index].kind,
            MjcfActuatorKind::General
        );
        let skip = match opts.mode {
            LengthRangeMode::None => true,
            LengthRangeMode::Muscle => !is_muscle,
            LengthRangeMode::MuscleUser => !is_muscle && !is_user,
            LengthRangeMode::All => false,
        };
        if skip {
            return Ok(LengthRangeReceipt {
                actuator_index,
                source: LengthRangeSource::SkippedByMode,
                range: cur,
                eval_min_window: [cur[0], cur[0]],
                eval_max_window: [cur[1], cur[1]],
                converged: true,
            });
        }

        if opts.use_existing && cur[0] < cur[1] {
            return Ok(LengthRangeReceipt {
                actuator_index,
                source: LengthRangeSource::Existing,
                range: cur,
                eval_min_window: [cur[0], cur[0]],
                eval_max_window: [cur[1], cur[1]],
                converged: true,
            });
        }

        let model = Arc::clone(self.world.model());
        let trn = self.actuators[actuator_index].transmission.clone();
        if opts.use_limit {
            match trn {
                Transmission::Joint {
                    link,
                    gear: JointGear::Scalar(g),
                }
                | Transmission::JointInParent {
                    link,
                    gear: JointGear::Scalar(g),
                } => {
                    if let Some(lim) = model.links().get(link).and_then(|l| l.joint().limits())
                        && g.is_finite()
                        && g != 0.0
                    {
                        let a = g * lim.lower();
                        let b = g * lim.upper();
                        let range = if a <= b { [a, b] } else { [b, a] };
                        if range[0].is_finite() && range[1].is_finite() && range[0] < range[1] {
                            self.apply_actuator_lengthrange(actuator_index, range)?;
                            return Ok(LengthRangeReceipt {
                                actuator_index,
                                source: LengthRangeSource::JointLimit,
                                range,
                                eval_min_window: [range[0], range[0]],
                                eval_max_window: [range[1], range[1]],
                                converged: true,
                            });
                        }
                    }
                }
                Transmission::Tendon { tendon_index, gear } => {
                    if let Some(t) = self.compiled_tendons.get(tendon_index)
                        && let Some(lim) = t.spec().limits
                        && gear.is_finite()
                        && gear != 0.0
                    {
                        let [lo, hi] = lim.range;
                        let a = gear * lo;
                        let b = gear * hi;
                        let range = if a <= b { [a, b] } else { [b, a] };
                        if range[0].is_finite() && range[1].is_finite() && range[0] < range[1] {
                            self.apply_actuator_lengthrange(actuator_index, range)?;
                            return Ok(LengthRangeReceipt {
                                actuator_index,
                                source: LengthRangeSource::TendonLimit,
                                range,
                                eval_min_window: [range[0], range[0]],
                                eval_max_window: [range[1], range[1]],
                                converged: true,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        // Build a lightweight scratch world: no contacts, no gravity, no springs/dampers/
        // frictionloss/actuation; joint/tendon limits & equalities stay active (MuJoCo parity).
        let nv = model.dof_count();
        if nv == 0 {
            return Err(RoboticsImportError::InvalidParameter {
                field: "lengthrange.model",
                detail: "cannot simulate actuator lengthrange on a 0-DoF model".to_owned(),
            });
        }
        let q0 = self.initial_qpos.clone();
        let v0 = vec![0.0_f64; nv];
        let scratch_cfg = RoboticsWorldConfig {
            gravity_world: [0.0, 0.0, 0.0],
            integrator: ArticulatedIntegrator::DiscreteMetric,
            enable_sleep: false,
            enable_joint_frictionloss: false,
            enable_limits: true,
            enable_equalities: true,
            enable_passive_springs: false,
            enable_passive_dampers: false,
            enable_passive_fluid: false,
            enable_actuation: false,
            fluid_medium: FluidMedium::vacuum(),
            ..self.world.config().clone()
        };
        let mut scratch = RoboticsWorld::new(Arc::clone(&model), q0.clone(), v0.clone(), scratch_cfg)?;
        scratch.replace_equality_set(self.world.equality_set().clone());
        for t in &self.compiled_tendons {
            let _ = scratch.add_tendon(t.spec().clone())?;
        }

        let max_entries = nv.saturating_mul(nv.saturating_add(1)) / 2;
        let pattern = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;
        let mut mass = TreeSparseMatrix::new(&pattern);
        let mut factor = TreeSparseFactor::new(&pattern);
        let mut art_ws = ArticulatedWorkspace::new(&model);
        let mut t_ws: Vec<TendonWorkspace> = self
            .compiled_tendons
            .iter()
            .map(|t| {
                let wrap_count = match &t.spec().kind {
                    TendonKind::Fixed { .. } => 0,
                    TendonKind::Spatial { path } => path
                        .iter()
                        .filter(|item| matches!(item, SpatialPathItem::Geom { .. }))
                        .count(),
                };
                TendonWorkspace::for_model(&model, wrap_count.max(8))
            })
            .collect();
        let needs_tendons = matches!(trn, Transmission::Tendon { .. });
        let mut eval = TransmissionEval::new(1, nv);
        let mut solve_buf = vec![0.0_f64; nv];
        let mut cmd = WorldCommand::zero(nv);
        let base = BaseState::stationary(Se3::identity());
        let dt = opts.timestep;
        let vel_damp = det::exp(-dt / opts.timeconst.max(0.01));
        let window_start = opts.int_total - opts.interval;

        let eval_trn = |q: &[f64],
                        v: &[f64],
                        art_ws: &mut ArticulatedWorkspace,
                        t_ws: &mut [TendonWorkspace],
                        eval: &mut TransmissionEval|
         -> Result<f64, RoboticsImportError> {
            let prepared = TransmissionKinematics::prepare(&model, base, q, v)?;
            let mut t_len = Vec::new();
            let mut t_jac = Vec::new();
            if needs_tendons {
                let fk = forward_kinematics_into(&model, base, q, v, art_ws)?;
                let kin_ref = KinematicsRef {
                    world_from_link: fk.world_from_link,
                    body_twist: fk.body_twist,
                };
                for (ti, tendon) in self.compiled_tendons.iter().enumerate() {
                    let ev = evaluate_tendon_into(
                        &model,
                        base,
                        &kin_ref,
                        q,
                        v,
                        tendon,
                        0.0,
                        &mut t_ws[ti],
                        None,
                    )?;
                    let mut dense = vec![0.0_f64; nv];
                    for (&c, &val) in t_ws[ti]
                        .sparse_colind()
                        .iter()
                        .zip(t_ws[ti].sparse_values().iter())
                    {
                        dense[c] = val;
                    }
                    t_len.push(ev.length);
                    t_jac.push(dense);
                }
            }
            let snaps: Vec<TendonSnapshot<'_>> = (0..t_len.len())
                .map(|ti| TendonSnapshot {
                    length: t_len[ti],
                    jacobian: &t_jac[ti],
                    act_force_range: self.compiled_tendons[ti].spec().act_force_range,
                })
                .collect();
            let ctx = TransmissionContext {
                tendons: &snaps,
                contacts: &[],
            };
            evaluate_transmission_into(&model, &prepared, q, v, &trn, &ctx, eval)?;
            Ok(eval.lengths()[0])
        };

        let mut lmin = [0.0_f64; 2];
        let mut lmax = [0.0_f64; 2];
        for side in 0..2 {
            scratch.reset_state(0.0, &q0, &v0)?;
            let mut updated = false;
            let mut t_sim = 0.0_f64;
            let sign = if side == 0 { -1.0 } else { 1.0 };
            while t_sim < opts.int_total {
                // Exponential velocity reduction matching `evalAct` (`engine_lengthrange.c:41`).
                scratch.scale_qvel_in_place(vel_damp);

                let _ = eval_trn(scratch.qpos(), scratch.qvel(), &mut art_ws, &mut t_ws, &mut eval)?;
                let moment = eval.row(0);
                crba_into(&model, scratch.qpos(), &mut art_ws, &mut mass)?;
                factor.factor_into(&mass)?;
                factor.solve_into(moment, &mut solve_buf)?;
                let mut nrm_sq = 0.0_f64;
                for &x in &solve_buf {
                    nrm_sq += x * x;
                }
                let acc_nrm = det::sqrt(nrm_sq).max(1.0e-15);
                let gain = sign * opts.accel / acc_nrm;
                let mut f_sq = 0.0_f64;
                for i in 0..nv {
                    let f_i = moment[i] * gain;
                    cmd.qfrc_applied[i] = f_i;
                    f_sq += f_i * f_i;
                }
                let f_nrm = det::sqrt(f_sq);
                if opts.max_force > 0.0 && f_nrm > opts.max_force {
                    let clamp_scale = opts.max_force / f_nrm.max(1.0e-15);
                    for f_i in &mut cmd.qfrc_applied {
                        *f_i *= clamp_scale;
                    }
                }

                let _ = scratch.step(dt, &cmd)?;
                t_sim += dt;
                let len = eval_trn(scratch.qpos(), scratch.qvel(), &mut art_ws, &mut t_ws, &mut eval)?;
                if !len.is_finite() {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "lengthrange.simulation",
                        detail: format!(
                            "unstable non-finite lengthrange simulation in actuator {actuator_index}"
                        ),
                    });
                }
                if t_sim > window_start {
                    if !updated || len < lmin[side] {
                        lmin[side] = len;
                    }
                    if !updated || len > lmax[side] {
                        lmax[side] = len;
                    }
                    updated = true;
                }
            }
        }

        let range = [lmin[0], lmax[1]];
        let dif = range[1] - range[0];
        let converged = dif > 0.0
            && (lmax[0] - lmin[0]) <= opts.tol_range * dif
            && (lmax[1] - lmin[1]) <= opts.tol_range * dif;
        if converged {
            self.apply_actuator_lengthrange(actuator_index, range)?;
        }
        Ok(LengthRangeReceipt {
            actuator_index,
            source: LengthRangeSource::Simulated,
            range,
            eval_min_window: [lmin[0], lmax[0]],
            eval_max_window: [lmin[1], lmax[1]],
            converged,
        })
    }

    /// Compute automatic actuator length ranges across all actuators in canonical order
    /// (`0..self.actuators.len()`).
    pub fn compute_all_actuator_lengthranges(
        &mut self,
        opts: LengthRangeOptions,
    ) -> Result<Vec<LengthRangeReceipt>, RoboticsImportError> {
        let mut receipts = Vec::with_capacity(self.actuators.len());
        for idx in 0..self.actuators.len() {
            receipts.push(self.compute_actuator_lengthrange(idx, opts)?);
        }
        Ok(receipts)
    }

    /// Convert an actuator control vector `ctrl` (length `self.actuators.len()`)
    /// into a [`WorldCommand`] at the world's current `(qpos, qvel)` by evaluating
    /// every lowered [`Transmission`] (`Joint`, `JointInParent`, `Tendon`, `Site`,
    /// `SliderCrank`), clamping `ctrl_range` and `force_range`, and projecting
    /// `J^T * force` into `qfrc_act_other`.
    ///
    /// Supports stateless MuJoCo presets: `Motor`, `Position` (without `timeconst`
    /// activation filter, including `dampratio`), `Velocity`, `Damper`, and
    /// stateless `General`. Stateful presets (`act_dim > 0` or `DcMotor`) refuse
    /// explicitly with [`RoboticsImportError::UnsupportedActuator`]; use
    /// [`Self::step_ctrl`] / [`Self::step_ctrl_default`] for stateful actuation.
    pub fn command_from_ctrl(
        &mut self,
        ctrl: &[f64],
    ) -> Result<WorldCommand, RoboticsImportError> {
        let eval = self.evaluate_actuators_inner(None, ctrl)?;
        Ok(eval.command)
    }

    fn evaluate_actuators_inner(
        &mut self,
        dt_opt: Option<f64>,
        ctrl: &[f64],
    ) -> Result<EvaluatedSceneActuators, RoboticsImportError> {
        let nu = self.actuators.len();
        if ctrl.len() != nu {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrl",
                detail: format!("expected length {nu}, got {}", ctrl.len()),
            });
        }
        for (i, &u) in ctrl.iter().enumerate() {
            if !u.is_finite() {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "ctrl",
                    detail: format!("non-finite ctrl[{i}] = {u}"),
                });
            }
        }
        let model = Arc::clone(self.world.model());
        let nv = model.dof_count();
        let mut cmd = WorldCommand::zero(nv);
        let mut next_states = self.actuator_states.clone();
        let mut link_adhesions: BTreeMap<usize, f64> = BTreeMap::new();
        let mut actuator_lengths = vec![0.0_f64; nu];
        let mut actuator_velocities = vec![0.0_f64; nu];
        let mut actuator_forces = vec![0.0_f64; nu];
        if nu == 0 {
            return Ok(EvaluatedSceneActuators {
                command: cmd,
                next_states,
                link_adhesions,
                actuator_lengths,
                actuator_velocities,
                actuator_forces,
            });
        }

        let base = BaseState::stationary(Se3::identity());
        let qpos = self.world.qpos();
        let qvel = self.world.qvel();
        let prepared = TransmissionKinematics::prepare(&model, base, qpos, qvel)?;

        // Evaluate live tendon snapshots whenever any actuator drives a Tendon transmission.
        let needs_tendons = self
            .actuators
            .iter()
            .any(|a| matches!(a.transmission, Transmission::Tendon { .. }));
        let mut tendon_len = Vec::new();
        let mut tendon_jac = Vec::new();
        if needs_tendons {
            let fk = forward_kinematics_into(&model, base, qpos, qvel, &mut self.art_ws)?;
            let kin_ref = KinematicsRef {
                world_from_link: fk.world_from_link,
                body_twist: fk.body_twist,
            };
            tendon_len.reserve(self.compiled_tendons.len());
            tendon_jac.reserve(self.compiled_tendons.len());
            for (ti, tendon) in self.compiled_tendons.iter().enumerate() {
                let ev = evaluate_tendon_into(
                    &model,
                    base,
                    &kin_ref,
                    qpos,
                    qvel,
                    tendon,
                    0.0,
                    &mut self.tendon_ws[ti],
                    None,
                )?;
                let mut dense = vec![0.0_f64; nv];
                for (&c, &v) in self.tendon_ws[ti]
                    .sparse_colind()
                    .iter()
                    .zip(self.tendon_ws[ti].sparse_values().iter())
                {
                    dense[c] = v;
                }
                tendon_len.push(ev.length);
                tendon_jac.push(dense);
            }
        }
        let snapshots: Vec<TendonSnapshot<'_>> = (0..tendon_len.len())
            .map(|ti| TendonSnapshot {
                length: tendon_len[ti],
                jacobian: &tendon_jac[ti],
                act_force_range: self.compiled_tendons[ti].spec().act_force_range,
            })
            .collect();
        let ctx = TransmissionContext {
            tendons: &snapshots,
            contacts: &[],
        };

        let mut eval = TransmissionEval::new(1, nv);
        let eval_dt = dt_opt.unwrap_or(self.default_dt_s.max(1.0e-6));
        for (idx, ((lowered, compiled), state_slot)) in self
            .actuators
            .iter()
            .zip(self.compiled_actuators.iter())
            .zip(next_states.iter_mut())
            .enumerate()
        {
            match compiled {
                CompiledSceneActuator::Unsupported(reason) => {
                    return Err(RoboticsImportError::UnsupportedActuator {
                        index: idx,
                        name: lowered.name.clone(),
                        reason,
                    });
                }
                CompiledSceneActuator::Control(spec) => {
                    if dt_opt.is_none() && (spec.act_dim() > 0 || spec.delay().is_some()) {
                        return Err(RoboticsImportError::UnsupportedActuator {
                            index: idx,
                            name: lowered.name.clone(),
                            reason: "stateful or delayed actuator requires step_ctrl / step_ctrl_default",
                        });
                    }
                    evaluate_transmission_into(
                        &model,
                        &prepared,
                        qpos,
                        qvel,
                        &lowered.transmission,
                        &ctx,
                        &mut eval,
                    )?;
                    let len = eval.lengths()[0];
                    let vel = eval.velocities()[0];
                    let SceneActuatorState::Control(old_state) = &self.actuator_states[idx] else {
                        return Err(RoboticsImportError::InvalidParameter {
                            field: "actuator_states",
                            detail: format!("internal state mismatch at actuator #{idx}"),
                        });
                    };
                    let mut next_st = old_state.clone();
                    let mut force = [0.0_f64; 1];
                    let _ = spec.eval_step(
                        old_state,
                        eval_dt,
                        &[ctrl[idx]],
                        &[len],
                        &[vel],
                        &mut next_st,
                        &mut force,
                    )?;
                    *state_slot = SceneActuatorState::Control(next_st);
                    actuator_lengths[idx] = len;
                    actuator_velocities[idx] = vel;
                    actuator_forces[idx] = force[0];
                    // Fold exact analytical actuator velocity damping (`-∂f/∂v >= 0`) and
                    // restoring stiffness (`-∂f/∂l >= 0`) into `WorldCommand::{act_damping,
                    // act_stiffness}` for single-DOF transmissions with exact linearization
                    // offset so `qfrc_act` is unchanged at `(q_t, v_t)` while `DiscreteMetric` /
                    // `ImplicitFast` unconditionally stabilize high-gain servos & dampers.
                    let mut folded_single_dof = false;
                    if dt_opt.is_some() && self.world.config().enable_actuation {
                        let row = eval.row(0);
                        let mut single: Option<(usize, f64)> = None;
                        let mut multi = false;
                        for (d, &g) in row.iter().enumerate() {
                            if g != 0.0 {
                                if single.is_none() {
                                    single = Some((d, g));
                                } else {
                                    multi = true;
                                    break;
                                }
                            }
                        }
                        if !multi {
                            if let Some((d, g)) = single {
                                let derivs = spec.eval_derivatives(
                                    old_state,
                                    eval_dt,
                                    &[ctrl[idx]],
                                    &[len],
                                    &[vel],
                                )?;
                                let kd_dof = g * g * (-derivs.d_force_d_vel[0][0]).max(0.0);
                                let kp_dof = g * g * (-derivs.d_force_d_len[0][0]).max(0.0);
                                cmd.act_damping[d] += kd_dof;
                                cmd.act_stiffness[d] += kp_dof;
                                cmd.qfrc_act_other[d] += g * force[0] + kd_dof * qvel[d];
                                folded_single_dof = true;
                            }
                        }
                    }
                    if !folded_single_dof {
                        eval.accumulate_transpose_into(&force, &mut cmd.qfrc_act_other)?;
                    }
                }
                CompiledSceneActuator::DcMotor {
                    spec,
                    input_channel,
                    damping_poly,
                    ctrl_range,
                    force_range,
                } => {
                    let Some(dt_s) = dt_opt else {
                        return Err(RoboticsImportError::UnsupportedActuator {
                            index: idx,
                            name: lowered.name.clone(),
                            reason: "dcmotor actuator requires step_ctrl / step_ctrl_default",
                        });
                    };
                    evaluate_transmission_into(
                        &model,
                        &prepared,
                        qpos,
                        qvel,
                        &lowered.transmission,
                        &ctx,
                        &mut eval,
                    )?;
                    let len = eval.lengths()[0];
                    let vel = eval.velocities()[0];
                    let SceneActuatorState::DcMotor(old_state) = self.actuator_states[idx] else {
                        return Err(RoboticsImportError::InvalidParameter {
                            field: "actuator_states",
                            detail: format!("internal dcmotor state mismatch at actuator #{idx}"),
                        });
                    };
                    let mut u = ctrl[idx];
                    if let Some([lo, hi]) = *ctrl_range {
                        u = u.clamp(lo, hi);
                    }
                    let dc_cmd = match input_channel {
                        DcMotorInputChannel::None => DcMotorCommand::voltage(0.0),
                        DcMotorInputChannel::Voltage => DcMotorCommand::voltage(u),
                        DcMotorInputChannel::Position => DcMotorCommand::pid(u, 0.0, 0.0),
                        DcMotorInputChannel::Velocity => DcMotorCommand::pid(0.0, u, 0.0),
                        DcMotorInputChannel::Feedforward => DcMotorCommand::pid(0.0, 0.0, u),
                    };
                    let mut next_st = old_state;
                    let out = spec.step(
                        &old_state,
                        dt_s,
                        dc_cmd,
                        len,
                        vel,
                        spec.thermal.t_amb_k,
                        &mut next_st,
                    )?;
                    let raw_tau = out.torque_total_nm;
                    let mut torque = raw_tau;
                    if let Some([lo, hi]) = *force_range {
                        torque = torque.clamp(lo, hi);
                    }
                    let [b0, b1, b2] = *damping_poly;
                    if b0 != 0.0 || b1 != 0.0 || b2 != 0.0 {
                        torque -= vel * (b0 + b1 * vel.abs() + b2 * (vel * vel));
                    }
                    *state_slot = SceneActuatorState::DcMotor(next_st);
                    actuator_lengths[idx] = len;
                    actuator_velocities[idx] = vel;
                    actuator_forces[idx] = torque;
                    let mut folded_single_dof = false;
                    if self.world.config().enable_actuation {
                        let row = eval.row(0);
                        let mut single: Option<(usize, f64)> = None;
                        let mut multi = false;
                        for (d, &g) in row.iter().enumerate() {
                            if g != 0.0 {
                                if single.is_none() {
                                    single = Some((d, g));
                                } else {
                                    multi = true;
                                    break;
                                }
                            }
                        }
                        if !multi {
                            if let Some((d, g)) = single {
                                let derivs = spec.derivatives(
                                    &old_state,
                                    dt_s,
                                    dc_cmd,
                                    len,
                                    vel,
                                    spec.thermal.t_amb_k,
                                )?;
                                let clamped_out = force_range
                                    .is_some_and(|[lo, hi]| raw_tau <= lo || raw_tau >= hi);
                                let d_elec_l = if clamped_out {
                                    0.0
                                } else {
                                    derivs.d_torque_total[4]
                                };
                                let d_elec_v = if clamped_out {
                                    0.0
                                } else {
                                    derivs.d_torque_total[5]
                                };
                                let d_damp_v =
                                    -(b0 + 2.0 * b1 * vel.abs() + 3.0 * b2 * (vel * vel));
                                let kd_dof = g * g * (-(d_elec_v + d_damp_v)).max(0.0);
                                let kp_dof = g * g * (-d_elec_l).max(0.0);
                                cmd.act_damping[d] += kd_dof;
                                cmd.act_stiffness[d] += kp_dof;
                                cmd.qfrc_act_other[d] += g * torque + kd_dof * qvel[d];
                                folded_single_dof = true;
                            }
                        }
                    }
                    if !folded_single_dof {
                        eval.accumulate_transpose_into(&[torque], &mut cmd.qfrc_act_other)?;
                    }
                }
                CompiledSceneActuator::BodyAdhesion {
                    link,
                    gain,
                    ctrl_range,
                    force_range,
                } => {
                    if dt_opt.is_none() {
                        return Err(RoboticsImportError::UnsupportedActuator {
                            index: idx,
                            name: lowered.name.clone(),
                            reason: "BodyAdhesion actuator updates live contact adhesion via step_ctrl",
                        });
                    }
                    let mut u = ctrl[idx];
                    if let Some([lo, hi]) = *ctrl_range {
                        u = u.clamp(lo, hi);
                    }
                    let mut pull = gain * u;
                    if let Some([lo, hi]) = *force_range {
                        pull = pull.clamp(lo, hi);
                    }
                    let entry = link_adhesions.entry(*link).or_insert(0.0);
                    *entry += pull.max(0.0);
                    actuator_forces[idx] = pull.max(0.0);
                }
            }
        }
        if !self.world.config().enable_actuation {
            cmd.qfrc_act_other.fill(0.0);
            cmd.act_stiffness.fill(0.0);
            cmd.act_displacement.fill(0.0);
            cmd.act_damping.fill(0.0);
            link_adhesions.clear();
            actuator_forces.fill(0.0);
        }
        Ok(EvaluatedSceneActuators {
            command: cmd,
            next_states,
            link_adhesions,
            actuator_lengths,
            actuator_velocities,
            actuator_forces,
        })
    }
}

struct EvaluatedSceneActuators {
    command: WorldCommand,
    next_states: Vec<SceneActuatorState>,
    link_adhesions: BTreeMap<usize, f64>,
    actuator_lengths: Vec<f64>,
    actuator_velocities: Vec<f64>,
    actuator_forces: Vec<f64>,
}

enum FdStencil {
    TwoSided { hi: f64, lo: f64, denom: f64 },
    Forward { hi: f64, denom: f64 },
    Backward { lo: f64, denom: f64 },
}

fn clamped_fd_stencil(
    val: f64,
    eps: f64,
    range: Option<[f64; 2]>,
    centered: bool,
) -> Option<FdStencil> {
    let Some([lo_b, hi_b]) = range else {
        return Some(if centered {
            FdStencil::TwoSided {
                hi: val + eps,
                lo: val - eps,
                denom: 2.0 * eps,
            }
        } else {
            FdStencil::Forward {
                hi: val + eps,
                denom: eps,
            }
        });
    };
    if hi_b <= lo_b || val < lo_b || val > hi_b {
        return None;
    }
    let can_plus = val + eps <= hi_b;
    let can_minus = val - eps >= lo_b;
    if centered && can_plus && can_minus {
        Some(FdStencil::TwoSided {
            hi: val + eps,
            lo: val - eps,
            denom: 2.0 * eps,
        })
    } else if can_plus {
        Some(FdStencil::Forward {
            hi: val + eps,
            denom: eps,
        })
    } else if can_minus {
        Some(FdStencil::Backward {
            lo: val - eps,
            denom: eps,
        })
    } else {
        let hi = (val + eps).min(hi_b);
        let lo = (val - eps).max(lo_b);
        let denom = hi - lo;
        (denom > 0.0).then_some(FdStencil::TwoSided { hi, lo, denom })
    }
}

fn default_control_act_vec(spec: &ActuatorSpec) -> Vec<f64> {
    let ad = spec.act_dim();
    if ad == 0 {
        return Vec::new();
    }
    let mut act = vec![0.0_f64; ad];
    match *spec.dyn_law() {
        ActivationDyn::Integrator { act_range }
        | ActivationDyn::Filter { act_range, .. }
        | ActivationDyn::FilterExact { act_range, .. } => {
            if let Some([lo, hi]) = act_range {
                for slot in &mut act {
                    *slot = 0.0_f64.clamp(lo, hi);
                }
            }
        }
        ActivationDyn::Muscle(p) => {
            act[0] = 0.0_f64.clamp(p.act_range[0], p.act_range[1]);
        }
        ActivationDyn::None | ActivationDyn::Pid { .. } => {}
    }
    act
}

fn build_initial_actuator_states(
    compiled: &[CompiledSceneActuator],
    start_s: f64,
    default_dt_s: f64,
) -> Result<Vec<SceneActuatorState>, RoboticsImportError> {
    compiled
        .iter()
        .map(|c| c.initial_state_at(start_s, default_dt_s))
        .collect()
}

fn build_actuator_states_from_act(
    compiled: &[CompiledSceneActuator],
    act: &[f64],
    start_s: f64,
    default_dt_s: f64,
) -> Result<Vec<SceneActuatorState>, RoboticsImportError> {
    if act.is_empty() {
        return build_initial_actuator_states(compiled, start_s, default_dt_s);
    }
    let total_dim: usize = compiled.iter().map(CompiledSceneActuator::act_dim).sum();
    if act.len() != total_dim {
        return Err(RoboticsImportError::InvalidParameter {
            field: "keyframe.act",
            detail: format!("expected length {total_dim}, got {}", act.len()),
        });
    }
    let mut out = Vec::with_capacity(compiled.len());
    let mut offset = 0usize;
    for c in compiled {
        let dim = c.act_dim();
        out.push(c.state_from_act_at(&act[offset..offset + dim], start_s, default_dt_s)?);
        offset += dim;
    }
    Ok(out)
}

fn update_actuator_states_preserving_history(
    states: &mut [SceneActuatorState],
    compiled: &[CompiledSceneActuator],
    act: &[f64],
) -> Result<(), RoboticsImportError> {
    let mut offset = 0usize;
    for (st, comp) in states.iter_mut().zip(compiled.iter()) {
        let dim = comp.act_dim();
        let slice = &act[offset..offset + dim];
        offset += dim;
        if dim == 0 {
            continue;
        }
        match (st, comp) {
            (SceneActuatorState::Control(cur), CompiledSceneActuator::Control(spec)) => {
                if let Some(hist) = cur.history() {
                    *cur = spec.initial_state_with_history(cur.time_s(), slice, hist.clone())?;
                } else {
                    *cur = spec.initial_state_with_act(slice)?;
                }
            }
            (SceneActuatorState::DcMotor(cur), CompiledSceneActuator::DcMotor { spec, .. }) => {
                *cur = DcMotorState::from_active_slice(spec, slice)?;
            }
            _ => {}
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum XmlSensorSampling {
    InheritDefault,
    Disabled,
    Configured(SensorSamplingSpec),
}

fn parse_mjcf_sensor_sampling(
    sensor: &MjcfSensor,
    default_dt_s: f64,
) -> Result<XmlSensorSampling, RoboticsImportError> {
    let has_nsample = sensor.extra_attrs.contains_key("nsample");
    let has_delay = sensor.extra_attrs.contains_key("delay");
    let has_interval = sensor.extra_attrs.contains_key("interval");
    let has_interp = sensor.extra_attrs.contains_key("interp");
    if !(has_nsample || has_delay || has_interval || has_interp) {
        return Ok(XmlSensorSampling::InheritDefault);
    }
    let delay_s = match sensor.extra_attrs.get("delay") {
        Some(s) => s.trim().parse::<f64>().map_err(|_| {
            RoboticsImportError::InvalidParameter {
                field: "sensor.delay",
                detail: format!("invalid delay {s:?}"),
            }
        })?,
        None => 0.0,
    };
    let (interval_s, phase_s) = match sensor.extra_attrs.get("interval") {
        Some(s) => {
            let vals: Vec<f64> = s
                .split_ascii_whitespace()
                .map(|tok| {
                    tok.parse::<f64>().map_err(|_| RoboticsImportError::InvalidParameter {
                        field: "sensor.interval",
                        detail: format!("invalid interval token {tok:?}"),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            if vals.is_empty() || vals.len() > 2 || !vals[0].is_finite() || vals[0] < 0.0 {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "sensor.interval",
                    detail: format!("invalid interval {s:?}"),
                });
            }
            let ph = vals.get(1).copied().unwrap_or(0.0);
            if !ph.is_finite() {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "sensor.interval",
                    detail: format!("non-finite interval phase {ph}"),
                });
            }
            (vals[0], ph)
        }
        None => (0.0, 0.0),
    };
    let interp = match sensor.extra_attrs.get("interp").map(|s| s.trim().to_ascii_lowercase()) {
        None => SensorHistoryInterp::ZeroOrderHold,
        Some(ref s) if s == "zoh" => SensorHistoryInterp::ZeroOrderHold,
        Some(ref s) if s == "linear" => SensorHistoryInterp::Linear,
        Some(ref s) if s == "cubic" => SensorHistoryInterp::CubicHermite,
        Some(other) => {
            return Err(RoboticsImportError::InvalidParameter {
                field: "sensor.interp",
                detail: format!("unsupported sensor interp {other:?}"),
            });
        }
    };
    let capacity = match sensor.extra_attrs.get("nsample") {
        Some(s) => {
            let n = s.trim().parse::<usize>().map_err(|_| {
                RoboticsImportError::InvalidParameter {
                    field: "sensor.nsample",
                    detail: format!("invalid nsample {s:?}"),
                }
            })?;
            if n == 0 {
                return Ok(XmlSensorSampling::Disabled);
            }
            n
        }
        None => {
            if delay_s == 0.0 && interval_s == 0.0 {
                return Ok(XmlSensorSampling::InheritDefault);
            }
            let tick_dt = if interval_s > 0.0 {
                interval_s
            } else {
                default_dt_s.max(1.0e-6)
            };
            (((delay_s / tick_dt).ceil() as usize).saturating_add(4)).max(2)
        }
    };
    Ok(XmlSensorSampling::Configured(SensorSamplingSpec {
        capacity,
        delay_s,
        interval_s,
        phase_s,
        interp,
    }))
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn compile_scene_actuators(
    model: &ArticulatedModel,
    actuators: &[LoweredActuator],
    specs: &[MjcfActuator],
    plugin_instances: &[MjcfPluginInstance],
    compiled_tendons: &[CompiledTendon],
    tendon_ws: &mut [TendonWorkspace],
    art_ws: &mut ArticulatedWorkspace,
    disable_clampctrl: bool,
    enforce_actuator_velocity_limits: bool,
    default_dt_s: f64,
) -> Result<Vec<CompiledSceneActuator>, RoboticsImportError> {
    let mut out = Vec::with_capacity(actuators.len());
    if actuators.is_empty() {
        return Ok(out);
    }
    let nv = model.dof_count();
    let q0 = admissible_neutral_qpos(model);
    let v0 = vec![0.0_f64; nv];
    let base = BaseState::stationary(Se3::identity());

    // Pre-factor M(qpos0) once for exact reflected mass (dampratio) and actuator_acc0 (muscle).
    let m0_factor = if nv > 0 {
        let max_entries = nv.saturating_mul(nv.saturating_add(1)) / 2;
        let pattern = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;
        let mut mass = TreeSparseMatrix::new(&pattern);
        crba_into(model, &q0, art_ws, &mut mass)?;
        let mut factor = TreeSparseFactor::new(&pattern);
        factor.factor_into(&mass)?;
        Some(factor)
    } else {
        None
    };

    let prepared0 = TransmissionKinematics::prepare(model, base, &q0, &v0)?;
    let needs_tendons = actuators
        .iter()
        .any(|a| matches!(a.transmission, Transmission::Tendon { .. }));
    let mut t_len = Vec::new();
    let mut t_jac = Vec::new();
    if needs_tendons {
        let fk = forward_kinematics_into(model, base, &q0, &v0, art_ws)?;
        let kin_ref = KinematicsRef {
            world_from_link: fk.world_from_link,
            body_twist: fk.body_twist,
        };
        for (ti, tendon) in compiled_tendons.iter().enumerate() {
            let ev = evaluate_tendon_into(
                model,
                base,
                &kin_ref,
                &q0,
                &v0,
                tendon,
                0.0,
                &mut tendon_ws[ti],
                None,
            )?;
            let mut dense = vec![0.0_f64; nv];
            for (&c, &v) in tendon_ws[ti]
                .sparse_colind()
                .iter()
                .zip(tendon_ws[ti].sparse_values().iter())
            {
                dense[c] = v;
            }
            t_len.push(ev.length);
            t_jac.push(dense);
        }
    }
    let snapshots: Vec<TendonSnapshot<'_>> = (0..t_len.len())
        .map(|ti| TendonSnapshot {
            length: t_len[ti],
            jacobian: &t_jac[ti],
            act_force_range: compiled_tendons[ti].spec().act_force_range,
        })
        .collect();
    let ctx0 = TransmissionContext {
        tendons: &snapshots,
        contacts: &[],
    };

    let mut eval0 = TransmissionEval::new(1, nv);
    let mut solve_scratch = vec![0.0_f64; nv];

    for (lowered, spec) in actuators.iter().zip(specs.iter()) {
        if let Transmission::BodyAdhesion { link } = lowered.transmission {
            let gain = spec
                .extra_params
                .get("gain")
                .and_then(|v| v.first().copied())
                .or_else(|| spec.gain_prm.first().copied())
                .unwrap_or(1.0);
            if !(gain.is_finite() && gain >= 0.0) {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "actuator.adhesion.gain",
                    detail: format!("adhesion gain must be finite and >= 0, got {gain}"),
                });
            }
            out.push(CompiledSceneActuator::BodyAdhesion {
                link,
                gain,
                ctrl_range: lowered.ctrl_range,
                force_range: lowered.force_range,
            });
            continue;
        }
        if lowered.transmission.out_dim() != 1 {
            out.push(CompiledSceneActuator::Unsupported(
                "multi-output SO(3) transmission requires vector control",
            ));
            continue;
        }

        let (reflected_mass, acc0) = if let Some(ref factor) = m0_factor {
            evaluate_transmission_into(
                model,
                &prepared0,
                &q0,
                &v0,
                &lowered.transmission,
                &ctx0,
                &mut eval0,
            )?;
            let m_ref = reflected_mass_from_factor(factor, &eval0).ok();
            let mut acc_buf = [0.0_f64; 1];
            let acc = actuator_acc0_from_factor(
                factor,
                &eval0,
                &mut solve_scratch,
                &mut acc_buf,
            )
            .ok()
            .map(|()| acc_buf[0])
            .filter(|&a| a.is_finite() && a > 1.0e-12)
            .unwrap_or(1.0);
            (m_ref, acc)
        } else {
            (None, 1.0)
        };

        let mut compiled = compile_single_actuator(
            model,
            lowered,
            spec,
            plugin_instances,
            reflected_mass,
            acc0,
            disable_clampctrl,
            enforce_actuator_velocity_limits,
        )?;
        let wants_delay = spec.delay_s.is_some_and(|d| d > 0.0)
            || spec.nsample.is_some_and(|n| n > 0);
        if wants_delay {
            let delay_s = spec.delay_s.unwrap_or(0.0);
            let capacity = spec.nsample.unwrap_or_else(|| {
                let dt = default_dt_s.max(1.0e-6);
                (((delay_s / dt).ceil() as usize).saturating_add(4)).max(2)
            });
            let interp = match spec.interp.as_deref() {
                None | Some("zoh") => HistoryInterp::ZeroOrderHold,
                Some("linear") => HistoryInterp::Linear,
                Some("cubic") => HistoryInterp::CubicHermite,
                Some(other) => {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "actuator.interp",
                        detail: format!("unsupported actuator interp {other:?}"),
                    });
                }
            };
            let ch = HistoryChannelSpec::new(1, capacity, delay_s, 0.0, 0.0, interp)?;
            match compiled {
                CompiledSceneActuator::Control(act_spec) => {
                    compiled = CompiledSceneActuator::Control(act_spec.with_delay(ch)?);
                }
                _ => {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "actuator.delay",
                        detail: format!(
                            "actuator kind {:?} does not support native HistoryBuffer delay",
                            spec.kind
                        ),
                    });
                }
            }
        }
        out.push(compiled);
    }
    Ok(out)
}

fn compile_dcmotor_actuator(
    lowered: &LoweredActuator,
    spec: &MjcfActuator,
) -> Result<CompiledSceneActuator, RoboticsImportError> {
    // 1. Parse optional polynomial viscous drag `damping="b0 [b1 [b2]]"`.
    let mut damping_poly = [0.0_f64; 3];
    if let Some(v) = spec.extra_params.get("damping") {
        if v.is_empty() || v.len() > 3 || v.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dcmotor.damping",
                detail: "expected 1..=3 finite non-negative damping coefficients".to_owned(),
            });
        }
        for (dst, &src) in damping_poly.iter_mut().zip(v.iter()) {
            *dst = src;
        }
    }

    // 2. Derive `(R0, K)` from `resistance`, `motorconst="Kt [Ke]"`, and `nominal="V_nom tau_stall omega_noload"`.
    let mut r0 = spec.resistance.unwrap_or(0.0);
    let kt = spec.motor_const.unwrap_or(0.0);
    let mut ke = spec.motor_const_ke.unwrap_or(0.0);
    let mut nom = [0.0_f64; 3];
    if let Some(v) = spec.extra_params.get("nominal") {
        if v.is_empty() || v.len() > 3 || v.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dcmotor.nominal",
                detail: "expected 1..=3 finite non-negative values [voltage stall_torque no_load_speed]"
                    .to_owned(),
            });
        }
        for (dst, &src) in nom.iter_mut().zip(v.iter()) {
            *dst = src;
        }
    }
    let [vn, tau0, omega0] = nom;
    if vn > 0.0 && ke == 0.0 && omega0 > 0.0 {
        let b0 = damping_poly[0];
        if b0 > 0.0 && r0 > 0.0 {
            ke = solve_datasheet_ke_from_resistance(vn, r0, omega0, b0)?;
        } else if b0 > 0.0 && tau0 > 0.0 {
            let ke_exact = vn / omega0 - vn * b0 / tau0;
            if !ke_exact.is_finite() || ke_exact <= 0.0 {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "dcmotor.nominal",
                    detail: "datasheet viscous torque damping[0] * no_load_speed >= stall_torque"
                        .to_owned(),
                });
            }
            ke = ke_exact;
        } else {
            ke = vn / omega0;
        }
    }
    let k = if kt > 0.0 && ke > 0.0 {
        motor_constant_geometric_mean(kt, ke)?
    } else if kt > 0.0 {
        kt
    } else {
        ke
    };
    if r0 == 0.0 && vn > 0.0 && tau0 > 0.0 && k > 0.0 {
        r0 = k * vn / tau0;
    }
    if !(r0.is_finite() && r0 > 0.0 && k.is_finite() && k > 0.0) {
        return Ok(CompiledSceneActuator::Unsupported(
            "dcmotor requires positive resistance and motorconst (explicitly or via nominal)",
        ));
    }

    let mut dm = DcMotorSpec::new(r0, k)?;
    dm.act_early = spec.act_early;

    // 3. Electrical dynamics `inductance="L [te]"` (`L` takes precedence over `te`).
    let l_h = spec.inductance.unwrap_or(0.0);
    let te_s = spec.inductance_timeconst.unwrap_or(0.0);
    if l_h > 0.0 {
        dm = dm.with_inductance(l_h)?;
    } else if te_s > 0.0 {
        dm = dm.with_electrical_time_constant(te_s)?;
    }

    // 4. Lumped thermal model `thermal="RT C tth alpha T0_c Ta_c"` (T0, Ta in °C per MJCF).
    if let Some(v) = spec.extra_params.get("thermal") {
        if v.is_empty() || v.len() > 6 || v.iter().any(|x| !x.is_finite()) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dcmotor.thermal",
                detail: "expected 1..=6 finite values [RT C tth alpha T0_c Ta_c]".to_owned(),
            });
        }
        let mut rt = v[0];
        let mut c_th = v.get(1).copied().unwrap_or(0.0);
        let tth = v.get(2).copied().unwrap_or(0.0);
        let alpha = v.get(3).copied().unwrap_or(0.0);
        let t0_c = v.get(4).copied().unwrap_or(0.0);
        let ta_c = v.get(5).copied().unwrap_or(0.0);
        if rt < 0.0 || c_th < 0.0 || tth < 0.0 {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dcmotor.thermal",
                detail: "RT, C, and tth must be >= 0".to_owned(),
            });
        }
        let t_ref_k = 273.15 + t0_c;
        let t_amb_k = 273.15 + ta_c;
        if t_ref_k <= 0.0 || t_amb_k <= 0.0 {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dcmotor.thermal",
                detail: "thermal reference/ambient temperatures must exceed -273.15 C".to_owned(),
            });
        }
        if rt > 0.0 || c_th > 0.0 || tth > 0.0 {
            if tth > 0.0 && rt > 0.0 {
                c_th = tth / rt;
            } else if tth > 0.0 && c_th > 0.0 && rt == 0.0 {
                rt = tth / c_th;
            }
            if rt <= 0.0 || c_th <= 0.0 {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "dcmotor.thermal",
                    detail: "thermal model requires at least two positive values among (RT, C, tth)"
                        .to_owned(),
                });
            }
        }
        dm = dm.with_thermal(ThermalParams {
            alpha_per_k: alpha,
            t_ref_k,
            r_th_k_per_w: rt,
            c_th_j_per_k: c_th,
            t_amb_k,
        })?;
        // Verify ambient temperature produces strictly positive winding resistance.
        let _ = dm.resistance_at(t_amb_k)?;
    }

    // 5. Saturation `saturation="tau_max i_max di_dt_max"` (authored saturation supersedes inherited force_range).
    let mut effective_force_range = lowered.force_range;
    if let Some(v) = spec.extra_params.get("saturation") {
        if v.is_empty() || v.len() > 3 || v.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dcmotor.saturation",
                detail: "expected 1..=3 finite non-negative values [tau_max i_max di_dt_max]"
                    .to_owned(),
            });
        }
        let tau_max_raw = v[0];
        let i_max_raw = v.get(1).copied().unwrap_or(0.0);
        let di_dt_raw = v.get(2).copied().unwrap_or(0.0);
        let tau_max = if tau_max_raw > 0.0 {
            Some(tau_max_raw)
        } else if i_max_raw > 0.0 {
            Some(k * i_max_raw)
        } else {
            None
        };
        let di_dt_max = (di_dt_raw > 0.0).then_some(di_dt_raw);
        if tau_max.is_some() {
            // MuJoCo: authored saturation bounds electromagnetic torque before post-clamp cogging/LuGre.
            effective_force_range = None;
        }
        dm = dm.with_saturation(SaturationParams { tau_max, di_dt_max })?;
    }

    // 6. Post-clamp cogging `cogging="amplitude poles phase"`.
    if let Some(v) = spec.extra_params.get("cogging") {
        if v.is_empty() || v.len() > 3 || v.iter().any(|x| !x.is_finite()) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dcmotor.cogging",
                detail: "expected 1..=3 finite values [amplitude poles phase]".to_owned(),
            });
        }
        dm = dm.with_cogging(CoggingParams {
            amplitude_nm: v[0],
            pole_pairs: v.get(1).copied().unwrap_or(0.0),
            phase_rad: v.get(2).copied().unwrap_or(0.0),
        })?;
    }

    // 7. Post-clamp LuGre friction `lugre="sigma0 sigma1 f_coulomb f_static v_stribeck"`.
    if let Some(v) = spec.extra_params.get("lugre") {
        if v.is_empty() || v.len() > 5 || v.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dcmotor.lugre",
                detail: "expected 1..=5 finite non-negative values [sigma0 sigma1 f_coulomb f_static v_stribeck]"
                    .to_owned(),
            });
        }
        if v[0] > 0.0 {
            if v.len() < 5 {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "dcmotor.lugre",
                    detail: "active lugre (sigma0 > 0) requires all 5 parameters [sigma0 sigma1 f_coulomb f_static v_stribeck]"
                        .to_owned(),
                });
            }
            dm = dm.with_lugre(LugreParams {
                sigma0: v[0],
                sigma1: v[1],
                f_coulomb: v[2],
                f_static: v[3],
                v_stribeck: v[4],
            })?;
        }
    }

    // 8. Input signature `input="none"|"voltage"|"pos"|"vel"|"ff"` and on-board `controller="kp ki kd slewmax Imax Vmax"`.
    let (input_channel, ctrl_spec) = match spec.input.as_deref() {
        Some("none") => (DcMotorInputChannel::None, DcMotorCtrlSpec::NONE),
        None | Some("") | Some("voltage") => (DcMotorInputChannel::Voltage, DcMotorCtrlSpec::VOLTAGE),
        Some("pos") => (DcMotorInputChannel::Position, DcMotorCtrlSpec::POS),
        Some("vel") => (DcMotorInputChannel::Velocity, DcMotorCtrlSpec::VEL),
        Some("ff") => (DcMotorInputChannel::Feedforward, DcMotorCtrlSpec::FF),
        Some(_) => {
            return Ok(CompiledSceneActuator::Unsupported(
                "dcmotor input must be none, voltage, pos, vel, or ff",
            ));
        }
    };
    let control_mode = match input_channel {
        DcMotorInputChannel::None | DcMotorInputChannel::Voltage => {
            DcMotorControlMode::DirectVoltage
        }
        DcMotorInputChannel::Position
        | DcMotorInputChannel::Velocity
        | DcMotorInputChannel::Feedforward => DcMotorControlMode::TorquePid,
    };
    let mut ctrl_params = ControllerParams {
        mode: control_mode,
        ..ControllerParams::DIRECT
    };
    if let Some(v) = spec.extra_params.get("controller") {
        if v.is_empty() || v.len() > 6 || v.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dcmotor.controller",
                detail: "expected 1..=6 finite non-negative values [kp ki kd slewmax Imax Vmax]"
                    .to_owned(),
            });
        }
        ctrl_params.kp = v[0];
        ctrl_params.ki = v.get(1).copied().unwrap_or(0.0);
        ctrl_params.kd = v.get(2).copied().unwrap_or(0.0);
        ctrl_params.slew_max = v.get(3).copied().unwrap_or(0.0);
        ctrl_params.integral_max = v.get(4).copied().unwrap_or(0.0);
        let vmax = v.get(5).copied().unwrap_or(0.0);
        ctrl_params.v_max = (vmax > 0.0).then_some(vmax);
    }
    if matches!(
        input_channel,
        DcMotorInputChannel::None | DcMotorInputChannel::Voltage
    ) && (ctrl_params.kp > 0.0 || ctrl_params.ki > 0.0 || ctrl_params.kd > 0.0)
    {
        return Err(RoboticsImportError::InvalidParameter {
            field: "dcmotor.controller",
            detail: "PID gains (kp, ki, kd) require input=\"pos\", \"vel\", or \"ff\"".to_owned(),
        });
    }
    if ctrl_params.ki > 0.0 && input_channel != DcMotorInputChannel::Position {
        return Err(RoboticsImportError::InvalidParameter {
            field: "dcmotor.controller",
            detail: "integral gain ki > 0 requires input=\"pos\"".to_owned(),
        });
    }
    dm = dm.with_controller(ctrl_params)?.with_ctrl_spec(ctrl_spec)?;
    dm.validate()?;

    Ok(CompiledSceneActuator::DcMotor {
        spec: dm,
        input_channel,
        damping_poly,
        ctrl_range: lowered.ctrl_range,
        force_range: effective_force_range,
    })
}

fn derive_muscle_dyn(lowered: &LoweredActuator, spec: &MjcfActuator) -> Result<MuscleDynParams, RoboticsImportError> {
    let mut dyn_p = MuscleDynParams::default();
    if let Some(&ta) = spec.dyn_prm.first() {
        dyn_p.tau_act_s = ta;
    } else if let Some(tc) = spec.timeconst {
        dyn_p.tau_act_s = tc;
    }
    if let Some(&td) = spec.dyn_prm.get(1) {
        dyn_p.tau_deact_s = td;
    }
    if let Some(&ts) = spec.dyn_prm.get(2) {
        dyn_p.tau_smooth = ts;
    }
    if let Some(ar) = lowered.act_range {
        dyn_p.act_range = ar;
    }
    dyn_p.validate()?;
    Ok(dyn_p)
}

fn derive_muscle_force(
    model: &ArticulatedModel,
    lowered: &LoweredActuator,
    spec: &MjcfActuator,
    acc0: f64,
) -> Result<MuscleForceParams, RoboticsImportError> {
    let mut fp = MuscleForceParams {
        acc0,
        ..MuscleForceParams::default()
    };
    if let Some(r) = spec.extra_params.get("range")
        && r.len() >= 2
    {
        fp.range = [r[0], r[1]];
    } else if spec.gain_prm.len() >= 2 && spec.gain_prm[0] > 0.0 && spec.gain_prm[0] < spec.gain_prm[1] {
        fp.range = [spec.gain_prm[0], spec.gain_prm[1]];
    }
    if let Some(lr) = spec.extra_params.get("lengthrange")
        && lr.len() >= 2
    {
        fp.length_range = [lr[0], lr[1]];
    } else if let Transmission::Joint {
        link,
        gear: JointGear::Scalar(g),
    }
    | Transmission::JointInParent {
        link,
        gear: JointGear::Scalar(g),
    } = lowered.transmission
        && let Some(lim) = model.links().get(link).and_then(|l| l.joint().limits())
        && g.is_finite()
        && g != 0.0
    {
        let a = g * lim.lower();
        let b = g * lim.upper();
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        if lo.is_finite() && hi.is_finite() && lo < hi {
            fp.length_range = [lo, hi];
        } else {
            fp.length_range = fp.range;
        }
    } else {
        fp.length_range = fp.range;
    }
    if let Some(f) = spec.extra_params.get("force").and_then(|v| v.first().copied()) {
        if f >= 0.0 {
            fp.peak_force_n = Some(f);
        }
    } else if let Some(&f) = spec.gain_prm.get(2)
        && f >= 0.0
    {
        fp.peak_force_n = Some(f);
    }
    if let Some(s) = spec.extra_params.get("scale").and_then(|v| v.first().copied()) {
        fp.scale = s;
    } else if let Some(&s) = spec.gain_prm.get(3) {
        fp.scale = s;
    }
    if let Some(v) = spec.extra_params.get("lmin").and_then(|v| v.first().copied()) {
        fp.lmin = v;
    } else if let Some(&v) = spec.gain_prm.get(4) {
        fp.lmin = v;
    }
    if let Some(v) = spec.extra_params.get("lmax").and_then(|v| v.first().copied()) {
        fp.lmax = v;
    } else if let Some(&v) = spec.gain_prm.get(5) {
        fp.lmax = v;
    }
    if let Some(v) = spec.extra_params.get("vmax").and_then(|v| v.first().copied()) {
        fp.vmax = v;
    } else if let Some(&v) = spec.gain_prm.get(6) {
        fp.vmax = v;
    }
    if let Some(v) = spec.extra_params.get("fpmax").and_then(|v| v.first().copied()) {
        fp.fpmax = v;
    } else if let Some(&v) = spec.gain_prm.get(7) {
        fp.fpmax = v;
    }
    if let Some(v) = spec.extra_params.get("fvmax").and_then(|v| v.first().copied()) {
        fp.fvmax = v;
    } else if let Some(&v) = spec.gain_prm.get(8) {
        fp.fvmax = v;
    }
    fp.validate()?;
    Ok(fp)
}

fn attach_ranges(
    mut spec: ActuatorSpec,
    ctrl_range: Option<[f64; 2]>,
    force_range: Option<[f64; 2]>,
    act_early: bool,
) -> Result<ActuatorSpec, RoboticsImportError> {
    if let Some(r) = ctrl_range {
        spec = spec.with_ctrl_range(r)?;
    }
    if let Some(r) = force_range {
        spec = spec.with_force_range(r)?;
    }
    if act_early {
        spec = spec.with_act_early(true);
    }
    Ok(spec)
}

fn rebuild_actuator_spec_with_force_law(
    old: &ActuatorSpec,
    force_law: ForceLaw,
) -> Result<ActuatorSpec, RoboticsImportError> {
    let mut rebuilt = ActuatorSpec::new(*old.dyn_law(), force_law)?;
    rebuilt = attach_ranges(rebuilt, old.ctrl_range(), old.force_range(), old.act_early())?;
    if let Some(period) = old.wrap_period() {
        rebuilt = rebuilt.with_wrap_period(period)?;
    }
    if let Some(delay) = old.delay() {
        rebuilt = rebuilt.with_delay(*delay)?;
    }
    Ok(rebuilt)
}

fn rated_velocity_ctrl_range(
    model: &ArticulatedModel,
    lowered: &LoweredActuator,
    existing: Option<[f64; 2]>,
    enforce: bool,
    disable_clampctrl: bool,
) -> Option<[f64; 2]> {
    if !enforce || disable_clampctrl {
        return existing;
    }
    let (link, gear) = match lowered.transmission {
        Transmission::Joint {
            link,
            gear: JointGear::Scalar(g),
        }
        | Transmission::JointInParent {
            link,
            gear: JointGear::Scalar(g),
        } => (link, g.abs()),
        _ => return existing,
    };
    if !(gear.is_finite() && gear > 0.0) {
        return existing;
    }
    let vmax = model.links().get(link)?.joint().limits()?.velocity();
    if !(vmax.is_finite() && vmax > 0.0) {
        return existing;
    }
    let rated = vmax * gear;
    if !rated.is_finite() {
        return existing;
    }
    Some(match existing {
        Some([lo, hi]) => {
            let c_lo = lo.max(-rated).min(rated);
            let c_hi = hi.min(rated).max(c_lo);
            [c_lo, c_hi]
        }
        None => [-rated, rated],
    })
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn compile_single_actuator(
    model: &ArticulatedModel,
    lowered: &LoweredActuator,
    spec: &MjcfActuator,
    plugin_instances: &[MjcfPluginInstance],
    reflected_mass: Option<f64>,
    acc0: f64,
    disable_clampctrl: bool,
    enforce_actuator_velocity_limits: bool,
) -> Result<CompiledSceneActuator, RoboticsImportError> {
    let resolve_kv = |kp: f64| -> Result<f64, RoboticsImportError> {
        if let Some(kv) = spec.kv {
            Ok(kv)
        } else if let Some(dr) = spec.dampratio {
            let Some(m_ref) = reflected_mass else {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "actuator.dampratio",
                    detail: "zero reflected mobility prevents dampratio kv derivation".to_owned(),
                });
            };
            Ok(dampratio_kv(kp, dr, m_ref)?)
        } else {
            Ok(spec.bias_prm.get(2).copied().map_or(0.0, |b2| -b2))
        }
    };

    match spec.kind {
        MjcfActuatorKind::Motor => {
            let g0 = spec.gain_prm.first().copied().unwrap_or(1.0);
            let act = ActuatorSpec::new(
                ActivationDyn::None,
                ForceLaw {
                    gain: GainLaw::Fixed(g0),
                    bias: BiasLaw::None,
                },
            )?;
            Ok(CompiledSceneActuator::Control(attach_ranges(
                act,
                lowered.ctrl_range,
                lowered.force_range,
                spec.act_early,
            )?))
        }
        MjcfActuatorKind::Position => {
            let kp = spec
                .kp
                .unwrap_or_else(|| spec.gain_prm.first().copied().unwrap_or(1.0));
            let kv = resolve_kv(kp)?;
            let dyn_law = if let Some(tc) = spec.timeconst
                && tc > 0.0
            {
                ActivationDyn::FilterExact {
                    time_const_s: tc,
                    act_range: lowered.act_range,
                }
            } else {
                ActivationDyn::None
            };
            let act = ActuatorSpec::new(
                dyn_law,
                ForceLaw {
                    gain: GainLaw::Fixed(kp),
                    bias: BiasLaw::Affine {
                        constant: 0.0,
                        kp: -kp,
                        kv: -kv,
                    },
                },
            )?;
            Ok(CompiledSceneActuator::Control(attach_ranges(
                act,
                lowered.ctrl_range,
                lowered.force_range,
                spec.act_early,
            )?))
        }
        MjcfActuatorKind::Velocity => {
            let kv = spec
                .kv
                .unwrap_or_else(|| spec.gain_prm.first().copied().unwrap_or(1.0));
            let act = ActuatorSpec::new(
                ActivationDyn::None,
                ForceLaw {
                    gain: GainLaw::Fixed(kv),
                    bias: BiasLaw::Affine {
                        constant: 0.0,
                        kp: 0.0,
                        kv: -kv,
                    },
                },
            )?;
            let ctrl_range = rated_velocity_ctrl_range(
                model,
                lowered,
                lowered.ctrl_range,
                enforce_actuator_velocity_limits,
                disable_clampctrl,
            );
            Ok(CompiledSceneActuator::Control(attach_ranges(
                act,
                ctrl_range,
                lowered.force_range,
                spec.act_early,
            )?))
        }
        MjcfActuatorKind::Damper => {
            let kv = spec
                .kv
                .unwrap_or_else(|| spec.gain_prm.get(2).copied().map_or(0.0, |g2| -g2));
            let act = ActuatorSpec::new(
                ActivationDyn::None,
                ForceLaw {
                    gain: GainLaw::Affine {
                        constant: 0.0,
                        kp: 0.0,
                        kv: -kv,
                    },
                    bias: BiasLaw::None,
                },
            )?;
            Ok(CompiledSceneActuator::Control(attach_ranges(
                act,
                lowered.ctrl_range,
                lowered.force_range,
                spec.act_early,
            )?))
        }
        MjcfActuatorKind::IntVelocity => {
            let kp = spec
                .kp
                .unwrap_or_else(|| spec.gain_prm.first().copied().unwrap_or(1.0));
            let kv = resolve_kv(kp)?;
            let act = ActuatorSpec::new(
                ActivationDyn::Integrator {
                    act_range: lowered.act_range,
                },
                ForceLaw {
                    gain: GainLaw::Fixed(kp),
                    bias: BiasLaw::Affine {
                        constant: 0.0,
                        kp: -kp,
                        kv: -kv,
                    },
                },
            )?;
            let ctrl_range = rated_velocity_ctrl_range(
                model,
                lowered,
                lowered.ctrl_range,
                enforce_actuator_velocity_limits,
                disable_clampctrl,
            );
            Ok(CompiledSceneActuator::Control(attach_ranges(
                act,
                ctrl_range,
                lowered.force_range,
                spec.act_early,
            )?))
        }
        MjcfActuatorKind::Cylinder => {
            let area = if let Some(a) = spec.extra_params.get("area").and_then(|v| v.first().copied()) {
                a
            } else if let Some(d) = spec
                .extra_params
                .get("diameter")
                .and_then(|v| v.first().copied())
            {
                0.25 * PI * d * d
            } else {
                spec.gain_prm.first().copied().unwrap_or(1.0)
            };
            let bias_vec = spec
                .extra_params
                .get("bias")
                .map(Vec::as_slice)
                .unwrap_or(spec.bias_prm.as_slice());
            let b0 = bias_vec.first().copied().unwrap_or(0.0);
            let b1 = bias_vec.get(1).copied().unwrap_or(0.0);
            let b2 = bias_vec.get(2).copied().unwrap_or(0.0);
            let tc = spec
                .timeconst
                .or_else(|| spec.dyn_prm.first().copied())
                .unwrap_or(1.0);
            let dyn_law = if tc > 0.0 {
                ActivationDyn::Filter {
                    time_const_s: tc,
                    act_range: lowered.act_range,
                }
            } else {
                ActivationDyn::None
            };
            let act = ActuatorSpec::new(
                dyn_law,
                ForceLaw {
                    gain: GainLaw::Fixed(area),
                    bias: BiasLaw::Affine {
                        constant: b0,
                        kp: b1,
                        kv: b2,
                    },
                },
            )?;
            Ok(CompiledSceneActuator::Control(attach_ranges(
                act,
                lowered.ctrl_range,
                lowered.force_range,
                spec.act_early,
            )?))
        }
        MjcfActuatorKind::Muscle => {
            let dyn_p = derive_muscle_dyn(lowered, spec)?;
            let force_p = derive_muscle_force(model, lowered, spec, acc0)?;
            let act = ActuatorSpec::new(
                ActivationDyn::Muscle(dyn_p),
                ForceLaw {
                    gain: GainLaw::Muscle(force_p),
                    bias: BiasLaw::Muscle(force_p),
                },
            )?;
            Ok(CompiledSceneActuator::Control(attach_ranges(
                act,
                if disable_clampctrl {
                    None
                } else {
                    lowered.ctrl_range.or(Some([0.0, 1.0]))
                },
                lowered.force_range,
                spec.act_early,
            )?))
        }
        MjcfActuatorKind::DcMotor => {
            let mut compiled = compile_dcmotor_actuator(lowered, spec)?;
            if let CompiledSceneActuator::DcMotor {
                input_channel: DcMotorInputChannel::Velocity,
                ref mut ctrl_range,
                ..
            } = compiled
            {
                *ctrl_range = rated_velocity_ctrl_range(
                    model,
                    lowered,
                    *ctrl_range,
                    enforce_actuator_velocity_limits,
                    disable_clampctrl,
                );
            }
            Ok(compiled)
        }
        MjcfActuatorKind::General => {
            let dyn_law = match spec.dyn_type.as_deref() {
                None => ActivationDyn::None,
                Some(dt) if dt.eq_ignore_ascii_case("none") => ActivationDyn::None,
                Some(dt) if dt.eq_ignore_ascii_case("integrator") => ActivationDyn::Integrator {
                    act_range: lowered.act_range,
                },
                Some(dt) if dt.eq_ignore_ascii_case("filter") => {
                    let tc = spec
                        .dyn_prm
                        .first()
                        .copied()
                        .or(spec.timeconst)
                        .unwrap_or(1.0);
                    ActivationDyn::Filter {
                        time_const_s: tc,
                        act_range: lowered.act_range,
                    }
                }
                Some(dt) if dt.eq_ignore_ascii_case("filterexact") => {
                    let tc = spec
                        .dyn_prm
                        .first()
                        .copied()
                        .or(spec.timeconst)
                        .unwrap_or(1.0);
                    ActivationDyn::FilterExact {
                        time_const_s: tc,
                        act_range: lowered.act_range,
                    }
                }
                Some(dt) if dt.eq_ignore_ascii_case("muscle") => {
                    ActivationDyn::Muscle(derive_muscle_dyn(lowered, spec)?)
                }
                Some(_) => {
                    return Ok(CompiledSceneActuator::Unsupported(
                        "general actuator dyntype must be none, integrator, filter, filterexact, or muscle",
                    ));
                }
            };
            let gain = match spec.gain_type.as_deref() {
                None => GainLaw::Fixed(spec.gain_prm.first().copied().unwrap_or(1.0)),
                Some(gt) if gt.eq_ignore_ascii_case("fixed") => {
                    GainLaw::Fixed(spec.gain_prm.first().copied().unwrap_or(1.0))
                }
                Some(gt) if gt.eq_ignore_ascii_case("affine") => GainLaw::Affine {
                    constant: spec.gain_prm.first().copied().unwrap_or(0.0),
                    kp: spec.gain_prm.get(1).copied().unwrap_or(0.0),
                    kv: spec.gain_prm.get(2).copied().unwrap_or(0.0),
                },
                Some(gt) if gt.eq_ignore_ascii_case("muscle") => {
                    GainLaw::Muscle(derive_muscle_force(model, lowered, spec, acc0)?)
                }
                Some(_) => {
                    return Ok(CompiledSceneActuator::Unsupported(
                        "general actuator gaintype must be fixed, affine, or muscle",
                    ));
                }
            };
            let bias = match spec.bias_type.as_deref() {
                None => BiasLaw::None,
                Some(bt) if bt.eq_ignore_ascii_case("none") => BiasLaw::None,
                Some(bt) if bt.eq_ignore_ascii_case("affine") => BiasLaw::Affine {
                    constant: spec.bias_prm.first().copied().unwrap_or(0.0),
                    kp: spec.bias_prm.get(1).copied().unwrap_or(0.0),
                    kv: spec.bias_prm.get(2).copied().unwrap_or(0.0),
                },
                Some(bt) if bt.eq_ignore_ascii_case("muscle") => {
                    BiasLaw::Muscle(derive_muscle_force(model, lowered, spec, acc0)?)
                }
                Some(_) => {
                    return Ok(CompiledSceneActuator::Unsupported(
                        "general actuator biastype must be none, affine, or muscle",
                    ));
                }
            };
            let act = ActuatorSpec::new(dyn_law, ForceLaw { gain, bias })?;
            Ok(CompiledSceneActuator::Control(attach_ranges(
                act,
                lowered.ctrl_range,
                lowered.force_range,
                spec.act_early,
            )?))
        }
        MjcfActuatorKind::Adhesion => Ok(CompiledSceneActuator::Unsupported(
            "adhesion requires live contact-normal context",
        )),
        MjcfActuatorKind::Plugin => {
            let inst_opt = spec.plugin_instance.as_deref().and_then(|iname| {
                plugin_instances
                    .iter()
                    .find(|inst| inst.name == iname)
            });
            let plugin_name = spec
                .plugin
                .as_deref()
                .or_else(|| inst_opt.map(|i| i.plugin.as_str()))
                .unwrap_or("");
            let mut merged_cfg: BTreeMap<String, String> = inst_opt
                .map(|i| i.config.clone())
                .unwrap_or_default();
            for (k, v) in &spec.plugin_config {
                merged_cfg.insert(k.clone(), v.clone());
            }
            if plugin_name.eq_ignore_ascii_case("mujoco.pid") {
                let parse_opt_f64 = |key: &str| -> Result<Option<f64>, RoboticsImportError> {
                    let Some(raw) = merged_cfg.get(key) else {
                        return Ok(None);
                    };
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return Ok(None);
                    }
                    let v = trimmed.parse::<f64>().map_err(|_| {
                        RoboticsImportError::InvalidParameter {
                            field: "actuator.plugin.config",
                            detail: format!("invalid float for mujoco.pid {key:?}: {raw:?}"),
                        }
                    })?;
                    if !v.is_finite() {
                        return Err(RoboticsImportError::InvalidParameter {
                            field: "actuator.plugin.config",
                            detail: format!("non-finite float for mujoco.pid {key:?}"),
                        });
                    }
                    Ok(Some(v))
                };
                let kp = parse_opt_f64("kp")?.unwrap_or(0.0);
                let ki = parse_opt_f64("ki")?.unwrap_or(0.0);
                let kd = parse_opt_f64("kd")?.unwrap_or(0.0);
                let imax_force = parse_opt_f64("imax")?;
                let slew_max = parse_opt_f64("slewmax")?;
                if imax_force.is_some_and(|v| v < 0.0) {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "actuator.plugin.imax",
                        detail: "mujoco.pid imax must be >= 0".to_owned(),
                    });
                }
                if slew_max.is_some_and(|v| v < 0.0) {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "actuator.plugin.slewmax",
                        detail: "mujoco.pid slewmax must be >= 0".to_owned(),
                    });
                }
                // Matches MuJoCo `plugin/actuator/pid.cc:88-90`: XML `imax` is max integral
                // force; scale by `1 / ki` to obtain the clamp on the error integral state.
                let integral_max = match (imax_force, ki > 0.0) {
                    (Some(f_max), true) => Some(f_max / ki),
                    _ => None,
                };
                let slew_opt = slew_max.filter(|&v| v > 0.0);
                let act = pid_actuator_preset(
                    kp,
                    kd,
                    ki,
                    integral_max,
                    slew_opt,
                    PidInputSpec::Pos,
                )?;
                Ok(CompiledSceneActuator::Control(attach_ranges(
                    act,
                    lowered.ctrl_range,
                    lowered.force_range,
                    spec.act_early,
                )?))
            } else {
                Ok(CompiledSceneActuator::Unsupported(
                    "unsupported actuator plugin (only mujoco.pid is built in)",
                ))
            }
        }
    }
}

fn extract_keyframe_mocap_poses(
    world: &RoboticsWorld,
    kf: &LoweredKeyframe,
) -> Result<Vec<Se3>, RoboticsImportError> {
    let nm = world.mocap_count();
    if nm == 0 || (kf.mpos.is_empty() && kf.mquat.is_empty()) {
        return Ok(Vec::new());
    }
    if !kf.mpos.is_empty() && kf.mpos.len() != 3 * nm {
        return Err(RoboticsImportError::InvalidParameter {
            field: "keyframe.mpos",
            detail: format!(
                "keyframe mpos length {} does not match 3 * mocap_count ({})",
                kf.mpos.len(),
                3 * nm
            ),
        });
    }
    if !kf.mquat.is_empty() && kf.mquat.len() != 4 * nm {
        return Err(RoboticsImportError::InvalidParameter {
            field: "keyframe.mquat",
            detail: format!(
                "keyframe mquat length {} does not match 4 * mocap_count ({})",
                kf.mquat.len(),
                4 * nm
            ),
        });
    }
    let mut poses = Vec::with_capacity(nm);
    for mid in 0..nm {
        let base = world.mocap_pose(mid)?;
        let pos = if kf.mpos.is_empty() {
            base.translation()
        } else {
            Vec3::new(kf.mpos[3 * mid], kf.mpos[3 * mid + 1], kf.mpos[3 * mid + 2])
        };
        let rot = if kf.mquat.is_empty() {
            base.rotation()
        } else {
            So3::try_from_quat(Quat {
                w: kf.mquat[4 * mid],
                x: kf.mquat[4 * mid + 1],
                y: kf.mquat[4 * mid + 2],
                z: kf.mquat[4 * mid + 3],
            })
            .map_err(|_| RoboticsImportError::InvalidParameter {
                field: "keyframe.mquat",
                detail: format!("invalid unit quaternion for mocap body {mid}"),
            })?
        };
        let pose = Se3::from_parts(rot, pos).map_err(|_| RoboticsImportError::InvalidParameter {
            field: "keyframe.mocap",
            detail: format!("non-finite pose for mocap body {mid}"),
        })?;
        poses.push(pose);
    }
    Ok(poses)
}

fn admissible_neutral_qpos(model: &fs_mbd::articulated::ArticulatedModel) -> Vec<f64> {
    let mut q0 = model.neutral_qpos();
    for (li, link) in model.links().iter().enumerate() {
        if link.joint().is_scalar()
            && let (Some(qa), Some(lim)) = (model.qpos_adr(li), link.joint().limits())
        {
            q0[qa] = q0[qa].clamp(lim.lower(), lim.upper());
        }
    }
    q0
}

fn apply_mjcf_option_to_config(
    opt: &MjcfOption,
    mut cfg: RoboticsWorldConfig,
    non_associated_primal_normal: bool,
) -> Result<RoboticsWorldConfig, RoboticsImportError> {
    cfg.gravity_world = opt.gravity_m_s2;
    cfg.magnetic_world = opt.magnetic_t;
    cfg.fluid_medium = FluidMedium {
        density_kg_m3: opt.density_kg_m3,
        viscosity_pa_s: opt.viscosity_pa_s,
        wind_world_m_s: Vec3::new(opt.wind_m_s[0], opt.wind_m_s[1], opt.wind_m_s[2]),
    };
    cfg.fluid_medium
        .validate()
        .map_err(RoboticsWorldError::Fluid)?;
    if !(opt.impratio.is_finite() && opt.impratio > 0.0) {
        return Err(RoboticsImportError::InvalidParameter {
            field: "option.impratio",
            detail: format!("must be finite and > 0, got {}", opt.impratio),
        });
    }
    cfg.impratio = opt.impratio;
    if let Some(flag) = opt.flags.get("refsafe") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.refsafe_enabled = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.refsafe_enabled = true;
        }
    }
    if let Some(flag) = opt.flags.get("gravity")
        && flag.eq_ignore_ascii_case("disable")
    {
        cfg.gravity_world = [0.0, 0.0, 0.0];
    }
    if let Some(flag) = opt.flags.get("warmstart") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_primal_warmstart = false;
            cfg.enable_manifold_warmstart = false;
            cfg.enable_narrowphase_warmstart = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_primal_warmstart = true;
            cfg.enable_manifold_warmstart = true;
            cfg.enable_narrowphase_warmstart = true;
        }
    }
    if let Some(flag) = opt.flags.get("island") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_island_decomposition = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_island_decomposition = true;
        }
    }
    if let Some(flag) = opt.flags.get("sleep") {
        if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_sleep = true;
        } else if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_sleep = false;
        }
    }
    if let Some(flag) = opt.flags.get("limit") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_limits = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_limits = true;
        }
    }
    if let Some(flag) = opt.flags.get("equality") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_equalities = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_equalities = true;
        }
    }
    if let Some(flag) = opt.flags.get("frictionloss") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_joint_frictionloss = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_joint_frictionloss = true;
        }
    }
    if let Some(flag) = opt.flags.get("actuation") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_actuation = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_actuation = true;
        }
    }
    if let Some(flag) = opt.flags.get("passive") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_passive_springs = false;
            cfg.enable_passive_dampers = false;
            cfg.enable_passive_fluid = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_passive_springs = true;
            cfg.enable_passive_dampers = true;
            cfg.enable_passive_fluid = true;
        }
    }
    if let Some(flag) = opt.flags.get("spring") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_passive_springs = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_passive_springs = true;
        }
    }
    if let Some(flag) = opt.flags.get("damper") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.enable_passive_dampers = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.enable_passive_dampers = true;
        }
    }
    if let Some(flag) = opt.flags.get("multiccd") {
        if flag.eq_ignore_ascii_case("disable") {
            cfg.dispatch.convex.enable_multiccd = false;
        } else if flag.eq_ignore_ascii_case("enable") {
            cfg.dispatch.convex.enable_multiccd = true;
        }
    }
    if let Some(flag) = opt.flags.get("constraint")
        && flag.eq_ignore_ascii_case("disable")
    {
        // MuJoCo `mjDSBL_CONSTRAINT` overrides all constraint families at once
        // (contacts are additionally disabled at geom/pair registration time).
        cfg.enable_limits = false;
        cfg.enable_equalities = false;
        cfg.enable_joint_frictionloss = false;
    }
    if opt.integrator.eq_ignore_ascii_case("Euler") {
        // MuJoCo `Euler` folds velocity damping implicitly (`M + h D`, `ImplicitFast`)
        // unless `<flag eulerdamp="disable"/>` requests explicit velocity damping.
        cfg.integrator = ArticulatedIntegrator::ImplicitFast;
        if let Some(flag) = opt.flags.get("eulerdamp") {
            if flag.eq_ignore_ascii_case("disable") {
                cfg.enable_euler_damp = false;
            } else if flag.eq_ignore_ascii_case("enable") {
                cfg.enable_euler_damp = true;
            }
        }
    } else if opt.integrator.eq_ignore_ascii_case("implicitfast") {
        cfg.integrator = ArticulatedIntegrator::ImplicitFast;
        cfg.enable_euler_damp = true;
    } else if opt.integrator.eq_ignore_ascii_case("implicit") {
        cfg.integrator = ArticulatedIntegrator::DiscreteMetric;
    } else if opt.integrator.eq_ignore_ascii_case("implicitfull") {
        cfg.integrator = ArticulatedIntegrator::ImplicitFull;
    } else if opt.integrator.eq_ignore_ascii_case("RK4") {
        return Err(RoboticsImportError::InvalidParameter {
            field: "option.integrator",
            detail: "MJCF RK4 integrator is unsupported by constrained RoboticsWorld; select Euler, implicitfast, implicit, or implicitfull (or set apply_mjcf_options = false)".to_owned(),
        });
    }

    let encoding = if opt.cone.eq_ignore_ascii_case("elliptic") {
        ConeEncoding::Elliptic
    } else {
        ConeEncoding::Pyramidal
    };
    if opt.solver.eq_ignore_ascii_case("PGS") {
        let base_pgs = match cfg.solver_lane {
            RoboticsSolverLane::DualCoupledCones { solver, .. } => solver,
            RoboticsSolverLane::PrimalCoupledCones { .. } | RoboticsSolverLane::DualScalarBox => {
                PgsNesterovConfig::default()
            }
        };
        let solver = PgsNesterovConfig {
            max_iterations: opt.iterations.max(1),
            tolerance: if opt.tolerance.is_finite() && opt.tolerance >= 0.0 {
                opt.tolerance
            } else {
                base_pgs.tolerance
            },
            noslip_iterations: opt.noslip_iterations,
            noslip_tolerance: if opt.noslip_tolerance.is_finite() && opt.noslip_tolerance >= 0.0 {
                opt.noslip_tolerance
            } else {
                base_pgs.noslip_tolerance
            },
            ..base_pgs
        };
        cfg.solver_lane = RoboticsSolverLane::DualCoupledCones { encoding, solver };
    } else {
        let mode = if opt.solver.eq_ignore_ascii_case("CG") {
            PrimalSolverMode::ConjugateGradient
        } else {
            PrimalSolverMode::Newton
        };
        let base_solver = match cfg.solver_lane {
            RoboticsSolverLane::PrimalCoupledCones { solver, .. } => solver,
            RoboticsSolverLane::DualCoupledCones { .. } | RoboticsSolverLane::DualScalarBox => {
                PrimalSolverConfig::default()
            }
        };
        let mut solver = PrimalSolverConfig {
            mode,
            tolerance: if opt.tolerance.is_finite() && opt.tolerance >= 0.0 {
                opt.tolerance
            } else {
                base_solver.tolerance
            },
            ls_tolerance: if opt.ls_tolerance.is_finite() && opt.ls_tolerance > 0.0 {
                opt.ls_tolerance
            } else {
                base_solver.ls_tolerance
            },
            max_iterations: opt.iterations.max(1),
            ls_iterations: opt.ls_iterations.max(2),
            enable_non_associated_normal: non_associated_primal_normal,
            ..base_solver
        };
        if opt.noslip_iterations > 0 {
            solver.enable_primal_noslip = true;
            solver.noslip_iterations = opt.noslip_iterations;
            solver.noslip_tolerance = if opt.noslip_tolerance.is_finite()
                && opt.noslip_tolerance >= 0.0
            {
                opt.noslip_tolerance
            } else {
                base_solver.noslip_tolerance
            };
            solver.max_iterations = solver
                .max_iterations
                .max(opt.noslip_iterations.saturating_mul(6));
        }
        cfg.solver_lane = RoboticsSolverLane::PrimalCoupledCones { encoding, solver };
    }

    // Note: MuJoCo's `o_solref` and `o_solimp` override ONLY contacts and ONLY when
    // `<flag override="enable"/>` is active (handled per geom/pair during scene load);
    // they must NOT leak globally onto joints, tendons, or equalities.
    Ok(cfg)
}

fn convert_mjcf_solref(
    field: &'static str,
    sr: MjcfSolRef,
) -> Result<SolverRef, RoboticsImportError> {
    let out = match sr {
        MjcfSolRef::TimeConstDampRatio {
            timeconst_s,
            dampratio,
        } => SolverRef::Standard {
            timeconst_s,
            dampratio,
        },
        MjcfSolRef::DirectStiffnessDamping { stiffness, damping } => {
            SolverRef::Direct { stiffness, damping }
        }
    };
    out.validate()
        .map_err(|e| RoboticsImportError::InvalidParameter {
            field,
            detail: format!("{e}"),
        })?;
    Ok(out)
}

fn convert_mjcf_solimp(
    field: &'static str,
    si: [f64; 5],
) -> Result<SolverImp, RoboticsImportError> {
    SolverImp::from_mj_array(si).map_err(|e| RoboticsImportError::InvalidParameter {
        field,
        detail: format!("{e}"),
    })
}

fn lowered_shape_fluid_semiaxes(
    shape: &LoweredShape,
    opts: &RoboticsImportOptions,
) -> Option<[f64; 3]> {
    match shape {
        LoweredShape::Sphere { radius_m } => Some([*radius_m, *radius_m, *radius_m]),
        LoweredShape::Box { half_extents_m } => Some(*half_extents_m),
        LoweredShape::Ellipsoid { semiaxes_m } => Some(*semiaxes_m),
        LoweredShape::Capsule {
            radius_m,
            half_length_m,
        } => Some([*radius_m, *radius_m, *half_length_m + *radius_m]),
        LoweredShape::Cylinder {
            radius_m,
            half_length_m,
        } => Some([*radius_m, *radius_m, *half_length_m]),
        LoweredShape::Mesh { name, .. } => opts.mesh_geoms.get(name).and_then(|mesh| {
            let (lo, hi) = mesh.root_aabb();
            let sx = lo[0].abs().max(hi[0].abs());
            let sy = lo[1].abs().max(hi[1].abs());
            let sz = lo[2].abs().max(hi[2].abs());
            (sx > 0.0 && sy > 0.0 && sz > 0.0).then_some([sx, sy, sz])
        }),
        LoweredShape::Sdf {
            name,
            plugin_instance,
            plugin_name,
            config,
        } => {
            let aabb = opts
                .octree_sdfs
                .get(name)
                .or_else(|| {
                    plugin_instance
                        .as_deref()
                        .and_then(|inst| opts.octree_sdfs.get(inst))
                })
                .map(|oct| oct.mesh_aabb())
                .or_else(|| {
                    opts.parametric_sdfs
                        .get(name)
                        .or_else(|| {
                            plugin_instance
                                .as_deref()
                                .and_then(|inst| opts.parametric_sdfs.get(inst))
                        })
                        .copied()
                        .or_else(|| {
                            plugin_name
                                .as_deref()
                                .and_then(|p| build_builtin_parametric_sdf(p, config).ok().flatten())
                        })
                        .map(|sdf| sdf.local_aabb())
                });
            aabb.and_then(|(lo, hi)| {
                let sx = 0.5 * (hi[0] - lo[0]);
                let sy = 0.5 * (hi[1] - lo[1]);
                let sz = 0.5 * (hi[2] - lo[2]);
                (sx > 0.0 && sy > 0.0 && sz > 0.0).then_some([sx, sy, sz])
            })
        }
        LoweredShape::Plane | LoweredShape::Hfield { .. } => None,
    }
}

fn convert_shape(
    geom_label: &str,
    shape: &LoweredShape,
    opts: &RoboticsImportOptions,
) -> Result<Option<WorldShape>, RoboticsImportError> {
    let ws = match shape {
        LoweredShape::Plane => WorldShape::Primitive(ColliderShape::Plane),
        LoweredShape::Sphere { radius_m } => {
            WorldShape::Primitive(ColliderShape::Sphere { radius: *radius_m })
        }
        LoweredShape::Box { half_extents_m } => WorldShape::Primitive(ColliderShape::Box {
            half_extents: *half_extents_m,
        }),
        LoweredShape::Cylinder {
            radius_m,
            half_length_m,
        } => WorldShape::Primitive(ColliderShape::Cylinder {
            radius: *radius_m,
            half_length: *half_length_m,
        }),
        LoweredShape::Capsule {
            radius_m,
            half_length_m,
        } => WorldShape::Primitive(ColliderShape::Capsule {
            radius: *radius_m,
            half_length: *half_length_m,
        }),
        LoweredShape::Ellipsoid { semiaxes_m } => {
            WorldShape::Primitive(ColliderShape::Ellipsoid { radii: *semiaxes_m })
        }
        LoweredShape::Mesh { name, .. } => {
            if let Some(mesh) = opts.mesh_geoms.get(name) {
                WorldShape::TriangleMesh(Arc::clone(mesh))
            } else if let Some(hull) = opts.hull_geoms.get(name) {
                WorldShape::Hull(Arc::clone(hull))
            } else if opts.skip_unsupported_shapes {
                return Ok(None);
            } else {
                return Err(RoboticsImportError::MissingCollisionAsset {
                    geom: geom_label.to_owned(),
                    kind: "mesh",
                    asset: name.clone(),
                });
            }
        }
        LoweredShape::Hfield { name } => {
            if let Some(hf) = opts.heightfields.get(name) {
                WorldShape::HeightField(Arc::clone(hf))
            } else if opts.skip_unsupported_shapes {
                return Ok(None);
            } else {
                return Err(RoboticsImportError::MissingCollisionAsset {
                    geom: geom_label.to_owned(),
                    kind: "hfield",
                    asset: name.clone(),
                });
            }
        }
        LoweredShape::Sdf {
            name,
            plugin_instance,
            plugin_name,
            config,
        } => {
            if let Some(oct) = opts
                .octree_sdfs
                .get(geom_label)
                .or_else(|| {
                    plugin_instance
                        .as_deref()
                        .and_then(|inst| opts.octree_sdfs.get(inst))
                })
                .or_else(|| opts.octree_sdfs.get(name))
            {
                WorldShape::OctreeSdf(Arc::clone(oct))
            } else if let Some(&sdf) = opts
                .parametric_sdfs
                .get(geom_label)
                .or_else(|| {
                    plugin_instance
                        .as_deref()
                        .and_then(|inst| opts.parametric_sdfs.get(inst))
                })
                .or_else(|| opts.parametric_sdfs.get(name))
            {
                sdf.validate()
                    .map_err(|e| RoboticsImportError::InvalidParameter {
                        field: "sdf.parametric",
                        detail: format!("geom {geom_label:?}: {e}"),
                    })?;
                WorldShape::ParametricSdf(sdf)
            } else if let Some(plugin) = plugin_name.as_deref() {
                if let Some(sdf) = build_builtin_parametric_sdf(plugin, config)? {
                    sdf.validate()
                        .map_err(|e| RoboticsImportError::InvalidParameter {
                            field: "sdf.plugin",
                            detail: format!("geom {geom_label:?} ({plugin}): {e}"),
                        })?;
                    WorldShape::ParametricSdf(sdf)
                } else if opts.skip_unsupported_shapes {
                    return Ok(None);
                } else {
                    return Err(RoboticsImportError::MissingCollisionAsset {
                        geom: geom_label.to_owned(),
                        kind: "sdf",
                        asset: plugin.to_owned(),
                    });
                }
            } else if opts.skip_unsupported_shapes {
                return Ok(None);
            } else {
                let asset = plugin_instance
                    .clone()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| name.clone());
                return Err(RoboticsImportError::MissingCollisionAsset {
                    geom: geom_label.to_owned(),
                    kind: "sdf",
                    asset,
                });
            }
        }
    };
    Ok(Some(ws))
}

fn parse_sdf_f64(
    config: &BTreeMap<String, String>,
    keys: &[&str],
    default: f64,
    field: &'static str,
) -> Result<f64, RoboticsImportError> {
    for &k in keys {
        if let Some(raw) = config.get(k) {
            let v = raw
                .trim()
                .parse::<f64>()
                .map_err(|_| RoboticsImportError::InvalidParameter {
                    field,
                    detail: format!("invalid f64 value {raw:?} for SDF config key {k:?}"),
                })?;
            if !v.is_finite() {
                return Err(RoboticsImportError::InvalidParameter {
                    field,
                    detail: format!("non-finite f64 value {raw:?} for SDF config key {k:?}"),
                });
            }
            return Ok(v);
        }
    }
    Ok(default)
}

fn parse_sdf_u32(
    config: &BTreeMap<String, String>,
    keys: &[&str],
    default: u32,
    field: &'static str,
) -> Result<u32, RoboticsImportError> {
    for &k in keys {
        if let Some(raw) = config.get(k) {
            let trimmed = raw.trim();
            if let Ok(v) = trimmed.parse::<u32>() {
                return Ok(v);
            }
            if let Ok(vf) = trimmed.parse::<f64>()
                && vf.is_finite()
                && vf >= 0.0
                && (vf - vf.round()).abs() <= 1.0e-9
                && vf <= f64::from(u32::MAX)
            {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                return Ok(vf.round() as u32);
            }
            return Err(RoboticsImportError::InvalidParameter {
                field,
                detail: format!("invalid u32 value {raw:?} for SDF config key {k:?}"),
            });
        }
    }
    Ok(default)
}

fn parse_sdf_bool(
    config: &BTreeMap<String, String>,
    keys: &[&str],
    default: bool,
    field: &'static str,
) -> Result<bool, RoboticsImportError> {
    for &k in keys {
        if let Some(raw) = config.get(k) {
            match raw.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => return Ok(true),
                "false" | "0" | "no" => return Ok(false),
                _ => {
                    return Err(RoboticsImportError::InvalidParameter {
                        field,
                        detail: format!("invalid bool value {raw:?} for SDF config key {k:?}"),
                    });
                }
            }
        }
    }
    Ok(default)
}

fn build_builtin_parametric_sdf(
    plugin: &str,
    config: &BTreeMap<String, String>,
) -> Result<Option<ParametricSdf>, RoboticsImportError> {
    match plugin {
        "mujoco.sdf.torus" => {
            let major_radius_m = parse_sdf_f64(
                config,
                &["major_radius_m", "radius1"],
                0.35,
                "sdf.torus.radius1",
            )?;
            let minor_radius_m = parse_sdf_f64(
                config,
                &["minor_radius_m", "radius2"],
                0.15,
                "sdf.torus.radius2",
            )?;
            Ok(Some(ParametricSdf::Torus {
                major_radius_m,
                minor_radius_m,
            }))
        }
        "mujoco.sdf.bowl" => {
            let radius_m = parse_sdf_f64(config, &["radius_m", "radius"], 1.0, "sdf.bowl.radius")?;
            let rim_height_m =
                parse_sdf_f64(config, &["rim_height_m", "height"], 0.4, "sdf.bowl.height")?;
            let wall_half_thickness_m = parse_sdf_f64(
                config,
                &["wall_half_thickness_m", "thickness"],
                0.02,
                "sdf.bowl.thickness",
            )?;
            Ok(Some(ParametricSdf::Bowl {
                radius_m,
                rim_height_m,
                wall_half_thickness_m,
            }))
        }
        "mujoco.sdf.bolt" => {
            let pitch_radius_m =
                parse_sdf_f64(config, &["pitch_radius_m", "radius"], 0.26, "sdf.bolt.radius")?;
            let thread_pitch_m = parse_sdf_f64(
                config,
                &["thread_pitch_m"],
                0.35 * pitch_radius_m,
                "sdf.bolt.thread_pitch_m",
            )?;
            let thread_depth_m = parse_sdf_f64(
                config,
                &["thread_depth_m"],
                0.18 * pitch_radius_m,
                "sdf.bolt.thread_depth_m",
            )?;
            let shank_length_m = parse_sdf_f64(
                config,
                &["shank_length_m"],
                4.0 * pitch_radius_m,
                "sdf.bolt.shank_length_m",
            )?;
            let head_apothem_m = parse_sdf_f64(
                config,
                &["head_apothem_m"],
                1.65 * pitch_radius_m,
                "sdf.bolt.head_apothem_m",
            )?;
            let head_height_m = parse_sdf_f64(
                config,
                &["head_height_m"],
                1.3 * pitch_radius_m,
                "sdf.bolt.head_height_m",
            )?;
            let chamfer_m = parse_sdf_f64(
                config,
                &["chamfer_m"],
                0.1 * pitch_radius_m,
                "sdf.bolt.chamfer_m",
            )?;
            let right_handed =
                parse_sdf_bool(config, &["right_handed"], true, "sdf.bolt.right_handed")?;
            Ok(Some(ParametricSdf::Bolt {
                pitch_radius_m,
                thread_pitch_m,
                thread_depth_m,
                shank_length_m,
                head_apothem_m,
                head_height_m,
                chamfer_m,
                right_handed,
            }))
        }
        "mujoco.sdf.nut" => {
            let pitch_radius_m =
                parse_sdf_f64(config, &["pitch_radius_m", "radius"], 0.26, "sdf.nut.radius")?;
            let thread_pitch_m = parse_sdf_f64(
                config,
                &["thread_pitch_m"],
                0.35 * pitch_radius_m,
                "sdf.nut.thread_pitch_m",
            )?;
            let thread_depth_m = parse_sdf_f64(
                config,
                &["thread_depth_m"],
                0.18 * pitch_radius_m,
                "sdf.nut.thread_depth_m",
            )?;
            let clearance_m = parse_sdf_f64(
                config,
                &["clearance_m"],
                0.04 * pitch_radius_m,
                "sdf.nut.clearance_m",
            )?;
            let outer_apothem_m = parse_sdf_f64(
                config,
                &["outer_apothem_m"],
                1.65 * pitch_radius_m,
                "sdf.nut.outer_apothem_m",
            )?;
            let height_m = parse_sdf_f64(
                config,
                &["height_m"],
                1.6 * pitch_radius_m,
                "sdf.nut.height_m",
            )?;
            let chamfer_m = parse_sdf_f64(
                config,
                &["chamfer_m"],
                0.1 * pitch_radius_m,
                "sdf.nut.chamfer_m",
            )?;
            let right_handed =
                parse_sdf_bool(config, &["right_handed"], true, "sdf.nut.right_handed")?;
            Ok(Some(ParametricSdf::Nut {
                pitch_radius_m,
                thread_pitch_m,
                thread_depth_m,
                outer_apothem_m,
                height_m,
                clearance_m,
                chamfer_m,
                right_handed,
            }))
        }
        "mujoco.sdf.gear" => {
            let pitch_diameter_m = parse_sdf_f64(
                config,
                &["pitch_diameter_m", "diameter"],
                2.8,
                "sdf.gear.diameter",
            )?;
            let teeth = parse_sdf_u32(config, &["teeth"], 25, "sdf.gear.teeth")?;
            let thickness_m = parse_sdf_f64(
                config,
                &["thickness_m", "thickness"],
                0.2,
                "sdf.gear.thickness",
            )?;
            let raw_inner = parse_sdf_f64(
                config,
                &["bore_diameter_m", "innerdiameter"],
                -1.0,
                "sdf.gear.innerdiameter",
            )?;
            let bore_diameter_m = if raw_inner < 0.0 { 0.0 } else { raw_inner };
            let pressure_angle_rad = parse_sdf_f64(
                config,
                &["pressure_angle_rad"],
                20.0_f64.to_radians(),
                "sdf.gear.pressure_angle_rad",
            )?;
            let phase_angle_rad = if config.contains_key("phase_angle_rad") {
                parse_sdf_f64(config, &["phase_angle_rad"], 0.0, "sdf.gear.phase_angle_rad")?
            } else {
                parse_sdf_f64(config, &["alpha"], 0.0, "sdf.gear.alpha")?.to_radians()
            };
            let tip_fillet_m = parse_sdf_f64(
                config,
                &["tip_fillet_m"],
                0.0035 * pitch_diameter_m,
                "sdf.gear.tip_fillet_m",
            )?;
            Ok(Some(ParametricSdf::InvoluteGear {
                pitch_diameter_m,
                teeth,
                thickness_m,
                bore_diameter_m,
                pressure_angle_rad,
                phase_angle_rad,
                tip_fillet_m,
            }))
        }
        _ => Ok(None),
    }
}

fn convert_condim(condim: u8) -> Result<ContactDim, RoboticsImportError> {
    match condim {
        1 => Ok(ContactDim::Normal1),
        3 => Ok(ContactDim::Slide3),
        4 => Ok(ContactDim::Spin4),
        6 => Ok(ContactDim::Roll6),
        other => Err(RoboticsImportError::InvalidParameter {
            field: "condim",
            detail: format!("expected one of {{1, 3, 4, 6}}, got {other}"),
        }),
    }
}

fn convert_compliance(param: ComplianceParam) -> Result<SolverRef, RoboticsImportError> {
    let sr = match param {
        ComplianceParam::TimeConstDampRatio { tau_s, zeta } => SolverRef::Standard {
            timeconst_s: tau_s.value(),
            dampratio: zeta.value(),
        },
        ComplianceParam::DirectStiffnessDamping { k, c } => SolverRef::Direct {
            stiffness: k.value(),
            damping: c.value(),
        },
    };
    sr.validate()
        .map_err(|e| RoboticsImportError::InvalidParameter {
            field: "solref",
            detail: format!("{e}"),
        })?;
    Ok(sr)
}

fn convert_impedance(imp: ContactImpedance) -> Result<SolverImp, RoboticsImportError> {
    let si = SolverImp {
        dmin: imp.d0.value(),
        dmax: imp.dwidth.value(),
        width_m: imp.width_m.value(),
        midpoint: imp.midpoint.value(),
        power: imp.power.value(),
    };
    si.validate()
        .map_err(|e| RoboticsImportError::InvalidParameter {
            field: "solimp",
            detail: format!("{e}"),
        })?;
    Ok(si)
}

const fn map_frame_ref(r: MbdFrameRef) -> ScenFrameTargetRef {
    match r {
        MbdFrameRef::World => ScenFrameTargetRef::World,
        MbdFrameRef::BodyCom(i) => ScenFrameTargetRef::BodyCom(i),
        MbdFrameRef::XBody(i) => ScenFrameTargetRef::XBody(i),
        MbdFrameRef::Site(i) => ScenFrameTargetRef::Site(i),
        MbdFrameRef::Geom(i) => ScenFrameTargetRef::Geom(i),
        MbdFrameRef::Camera(i) => ScenFrameTargetRef::Camera(i),
    }
}

const fn map_opt_frame_ref(r: Option<MbdFrameRef>) -> Option<ScenFrameTargetRef> {
    match r {
        Some(f) => Some(map_frame_ref(f)),
        None => None,
    }
}

const fn map_frame_axis(a: MbdFrameAxis) -> ScenFrameAxis {
    match a {
        MbdFrameAxis::X => ScenFrameAxis::X,
        MbdFrameAxis::Y => ScenFrameAxis::Y,
        MbdFrameAxis::Z => ScenFrameAxis::Z,
    }
}

const fn map_collision_target(t: MbdCollisionTarget) -> ScenCollisionTargetRef {
    match t {
        MbdCollisionTarget::Geom(i) => ScenCollisionTargetRef::Geom(i),
        MbdCollisionTarget::Site(i) => ScenCollisionTargetRef::Site(i),
        MbdCollisionTarget::Body(i) => ScenCollisionTargetRef::Body(i),
        MbdCollisionTarget::XBody(i) => ScenCollisionTargetRef::XBody(i),
        MbdCollisionTarget::WorldGeoms => ScenCollisionTargetRef::WorldGeoms,
    }
}

const fn map_contact_match(t: MbdContactMatchTarget) -> ScenContactMatchTarget {
    match t {
        MbdContactMatchTarget::Wildcard => ScenContactMatchTarget::Wildcard,
        MbdContactMatchTarget::World => ScenContactMatchTarget::World,
        MbdContactMatchTarget::Site(i) => ScenContactMatchTarget::Site(i),
        MbdContactMatchTarget::Geom(i) => ScenContactMatchTarget::Geom(i),
        MbdContactMatchTarget::Body(i) => ScenContactMatchTarget::Body(i),
        MbdContactMatchTarget::XBody(i) => ScenContactMatchTarget::XBody(i),
    }
}

const fn map_contact_reduction(r: MbdContactReduction) -> ScenContactReduction {
    match r {
        MbdContactReduction::None => ScenContactReduction::None,
        MbdContactReduction::MinDist => ScenContactReduction::MinDist,
        MbdContactReduction::MaxForce => ScenContactReduction::MaxForce,
        MbdContactReduction::NetForce => ScenContactReduction::NetForce,
    }
}

const fn map_contact_config(c: MbdContactSensorConfig) -> ScenContactSensorSpec {
    let fields = match ScenContactFieldMask::from_bits_checked(c.fields.bits()) {
        Some(mask) => mask,
        None => ScenContactFieldMask::FOUND,
    };
    ScenContactSensorSpec {
        obj1: map_contact_match(c.obj1),
        obj2: map_contact_match(c.obj2),
        fields,
        reduction: map_contact_reduction(c.reduction),
        max_slots: c.max_slots,
    }
}

/// Lossless 1:1 conversion from `fs-mbd`'s 45-variant [`MbdSensorKind`] into
/// `fs-scenario`'s [`ScenSensorKind`].
#[must_use]
pub const fn mbd_to_scenario_sensor_kind(kind: MbdSensorKind) -> ScenSensorKind {
    match kind {
        MbdSensorKind::Accelerometer { site } => ScenSensorKind::Accelerometer { site },
        MbdSensorKind::Gyro { site } => ScenSensorKind::Gyro { site },
        MbdSensorKind::Velocimeter { site } => ScenSensorKind::Velocimeter { site },
        MbdSensorKind::Force { site } => ScenSensorKind::Force { site },
        MbdSensorKind::Torque { site } => ScenSensorKind::Torque { site },
        MbdSensorKind::Magnetometer { site } => ScenSensorKind::Magnetometer { site },
        MbdSensorKind::Touch { site } => ScenSensorKind::Touch { site },
        MbdSensorKind::JointPos { link } => ScenSensorKind::JointPos { link },
        MbdSensorKind::JointVel { link } => ScenSensorKind::JointVel { link },
        MbdSensorKind::BallQuat { link } => ScenSensorKind::BallQuat { link },
        MbdSensorKind::BallAngVel { link } => ScenSensorKind::BallAngVel { link },
        MbdSensorKind::ActuatorPos { actuator } => ScenSensorKind::ActuatorPos { actuator },
        MbdSensorKind::ActuatorVel { actuator } => ScenSensorKind::ActuatorVel { actuator },
        MbdSensorKind::ActuatorFrc { actuator } => ScenSensorKind::ActuatorFrc { actuator },
        MbdSensorKind::JointActFrc { link } => ScenSensorKind::JointActFrc { link },
        MbdSensorKind::JointLimitPos { link } => ScenSensorKind::JointLimitPos { link },
        MbdSensorKind::JointLimitVel { link } => ScenSensorKind::JointLimitVel { link },
        MbdSensorKind::JointLimitFrc { link } => ScenSensorKind::JointLimitFrc { link },
        MbdSensorKind::TendonPos { tendon } => ScenSensorKind::TendonPos { tendon },
        MbdSensorKind::TendonVel { tendon } => ScenSensorKind::TendonVel { tendon },
        MbdSensorKind::TendonActFrc { tendon } => ScenSensorKind::TendonActFrc { tendon },
        MbdSensorKind::TendonLimitPos { tendon } => ScenSensorKind::TendonLimitPos { tendon },
        MbdSensorKind::TendonLimitVel { tendon } => ScenSensorKind::TendonLimitVel { tendon },
        MbdSensorKind::TendonLimitFrc { tendon } => ScenSensorKind::TendonLimitFrc { tendon },
        MbdSensorKind::FramePos { target, ref_frame } => ScenSensorKind::FramePos {
            target: map_frame_ref(target),
            ref_frame: map_opt_frame_ref(ref_frame),
        },
        MbdSensorKind::FrameQuat { target, ref_frame } => ScenSensorKind::FrameQuat {
            target: map_frame_ref(target),
            ref_frame: map_opt_frame_ref(ref_frame),
        },
        MbdSensorKind::FrameAxis {
            target,
            axis,
            ref_frame,
        } => ScenSensorKind::FrameAxis {
            target: map_frame_ref(target),
            axis: map_frame_axis(axis),
            ref_frame: map_opt_frame_ref(ref_frame),
        },
        MbdSensorKind::FrameLinVel { target, ref_frame } => ScenSensorKind::FrameLinVel {
            target: map_frame_ref(target),
            ref_frame: map_opt_frame_ref(ref_frame),
        },
        MbdSensorKind::FrameAngVel { target, ref_frame } => ScenSensorKind::FrameAngVel {
            target: map_frame_ref(target),
            ref_frame: map_opt_frame_ref(ref_frame),
        },
        MbdSensorKind::FrameLinAcc { target, ref_frame } => ScenSensorKind::FrameLinAcc {
            target: map_frame_ref(target),
            ref_frame: map_opt_frame_ref(ref_frame),
        },
        MbdSensorKind::FrameAngAcc { target, ref_frame } => ScenSensorKind::FrameAngAcc {
            target: map_frame_ref(target),
            ref_frame: map_opt_frame_ref(ref_frame),
        },
        MbdSensorKind::SubtreeCom { root_link } => ScenSensorKind::SubtreeCom { root_link },
        MbdSensorKind::SubtreeLinVel { root_link } => ScenSensorKind::SubtreeLinVel { root_link },
        MbdSensorKind::SubtreeAngMom { root_link } => ScenSensorKind::SubtreeAngMom { root_link },
        MbdSensorKind::GeomDist { target1, target2 } => ScenSensorKind::GeomDist {
            target1: map_collision_target(target1),
            target2: map_collision_target(target2),
        },
        MbdSensorKind::GeomNormal { target1, target2 } => ScenSensorKind::GeomNormal {
            target1: map_collision_target(target1),
            target2: map_collision_target(target2),
        },
        MbdSensorKind::GeomFromTo { target1, target2 } => ScenSensorKind::GeomFromTo {
            target1: map_collision_target(target1),
            target2: map_collision_target(target2),
        },
        MbdSensorKind::Contact(cfg) => ScenSensorKind::Contact(map_contact_config(cfg)),
        MbdSensorKind::PotentialEnergy => ScenSensorKind::PotentialEnergy,
        MbdSensorKind::KineticEnergy => ScenSensorKind::KineticEnergy,
        MbdSensorKind::Clock => ScenSensorKind::Clock,
        MbdSensorKind::CamProjection { site, camera } => {
            ScenSensorKind::CamProjection { site, camera }
        }
        MbdSensorKind::InsideSite { target, site } => ScenSensorKind::InsideSite {
            target: map_frame_ref(target),
            site,
        },
        MbdSensorKind::InsideSiteEnclosed { target, site } => ScenSensorKind::InsideSiteEnclosed {
            target: map_frame_ref(target),
            site,
        },
        MbdSensorKind::Rangefinder { site } => ScenSensorKind::Rangefinder { site },
        MbdSensorKind::Tactile {
            geom,
            taxel_count,
            channels,
        } => ScenSensorKind::Tactile {
            geom,
            taxel_count,
            channels,
        },
        MbdSensorKind::RangefinderFields { site, data_mask } => ScenSensorKind::RangefinderFields {
            site,
            data_mask: data_mask.0,
            scalar_dim: data_mask.scalar_dim(),
        },
        MbdSensorKind::CameraRangefinder {
            camera,
            data_mask,
            width,
            height,
        } => ScenSensorKind::CameraRangefinder {
            camera,
            data_mask: data_mask.0,
            width,
            height,
            scalar_dim: data_mask.scalar_dim(),
        },
        MbdSensorKind::ActuatorPosMulti { actuator, dim, .. } => {
            ScenSensorKind::ActuatorPosMulti { actuator, dim }
        }
        MbdSensorKind::ActuatorVelMulti { actuator, dim, .. } => {
            ScenSensorKind::ActuatorVelMulti { actuator, dim }
        }
        MbdSensorKind::ActuatorFrcMulti { actuator, dim, .. } => {
            ScenSensorKind::ActuatorFrcMulti { actuator, dim }
        }
        MbdSensorKind::Plugin {
            plugin_id,
            dim,
            stage,
        } => ScenSensorKind::Plugin {
            plugin_id,
            dim,
            stage: map_sensor_stage(stage),
        },
        MbdSensorKind::User {
            user_id,
            dim,
            stage,
        } => ScenSensorKind::User {
            user_id,
            dim,
            stage: map_sensor_stage(stage),
        },
    }
}

const fn map_sensor_stage(s: SensorStage) -> fs_scenario::sensor::SensorStage {
    match s {
        SensorStage::Pos => fs_scenario::sensor::SensorStage::Pos,
        SensorStage::Vel => fs_scenario::sensor::SensorStage::Vel,
        SensorStage::Acc => fs_scenario::sensor::SensorStage::Acc,
    }
}

fn subtree_coms_from_fk(
    model: &ArticulatedModel,
    world_from_link: &[Se3],
) -> Result<(Vec<[f64; 3]>, [f64; 3]), RoboticsImportError> {
    let n = model.link_count();
    let mut m_sub = vec![0.0_f64; n];
    let mut mc_sub = vec![[0.0_f64; 3]; n];
    for i in (0..n).rev() {
        let ine = model.links()[i].inertia();
        let m = ine.mass();
        let p = world_from_link[i]
            .transform_point(ine.center_of_mass())
            .map_err(|_| RoboticsImportError::InvalidParameter {
                field: "camera.subtree_com",
                detail: format!("non-finite CoM transform for link {i}"),
            })?;
        m_sub[i] += m;
        mc_sub[i][0] += m * p.x;
        mc_sub[i][1] += m * p.y;
        mc_sub[i][2] += m * p.z;
        if let Some(parent) = model.links()[i].parent() {
            m_sub[parent] += m_sub[i];
            for k in 0..3 {
                mc_sub[parent][k] += mc_sub[i][k];
            }
        }
    }
    let mut coms = vec![[0.0_f64; 3]; n];
    let mut total_m = 0.0_f64;
    let mut total_mc = [0.0_f64; 3];
    for i in 0..n {
        if m_sub[i] > 0.0 {
            for k in 0..3 {
                coms[i][k] = mc_sub[i][k] / m_sub[i];
            }
        }
        if model.links()[i].parent().is_none() {
            total_m += m_sub[i];
            for k in 0..3 {
                total_mc[k] += mc_sub[i][k];
            }
        }
    }
    let world_com = if total_m > 0.0 {
        [
            total_mc[0] / total_m,
            total_mc[1] / total_m,
            total_mc[2] / total_m,
        ]
    } else {
        [0.0; 3]
    };
    Ok((coms, world_com))
}

fn norm3(v: [f64; 3]) -> f64 {
    let m = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let sx = v[0] / m;
    let sy = v[1] / m;
    let sz = v[2] / m;
    m * (sx * sx + sy * sy + sz * sz).sqrt()
}

fn unit3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm3(v);
    if !(n.is_finite() && n > 1.0e-12) {
        return None;
    }
    Some([v[0] / n, v[1] / n, v[2] / n])
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Construct an exact `So3` from orthonormal right-handed world columns `(xaxis, yaxis, zaxis)`
/// via Shepperd's branch-selected rotation-matrix-to-quaternion conversion.
fn so3_from_basis(
    xaxis: [f64; 3],
    yaxis: [f64; 3],
    zaxis: [f64; 3],
) -> Result<So3, RoboticsImportError> {
    let r00 = xaxis[0];
    let r10 = xaxis[1];
    let r20 = xaxis[2];
    let r01 = yaxis[0];
    let r11 = yaxis[1];
    let r21 = yaxis[2];
    let r02 = zaxis[0];
    let r12 = zaxis[1];
    let r22 = zaxis[2];
    let tr = r00 + r11 + r22;
    let (mut w, mut x, mut y, mut z) = if tr > 0.0 {
        let s = 2.0 * (tr + 1.0).sqrt();
        (0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s)
    } else if r00 >= r11 && r00 >= r22 {
        let s = 2.0 * (1.0 + r00 - r11 - r22).max(0.0).sqrt();
        ((r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s)
    } else if r11 >= r22 {
        let s = 2.0 * (1.0 + r11 - r00 - r22).max(0.0).sqrt();
        ((r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s)
    } else {
        let s = 2.0 * (1.0 + r22 - r00 - r11).max(0.0).sqrt();
        ((r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s)
    };
    let peak = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
    if !(peak.is_finite() && peak > 0.0) {
        return Err(RoboticsImportError::InvalidParameter {
            field: "camera.rotation",
            detail: "degenerate look-at basis".to_string(),
        });
    }
    w /= peak;
    x /= peak;
    y /= peak;
    z /= peak;
    let inv_n = 1.0 / (w * w + x * x + y * y + z * z).sqrt();
    let sign = if w < 0.0 { -1.0 } else { 1.0 };
    So3::try_from_quat(Quat {
        w: sign * w * inv_n,
        x: sign * x * inv_n,
        y: sign * y * inv_n,
        z: sign * z * inv_n,
    })
    .map_err(|_| RoboticsImportError::InvalidParameter {
        field: "camera.rotation",
        detail: "non-unit look-at quaternion".to_string(),
    })
}

/// MuJoCo `mj_camlight` look-at frame: camera `-Z` points from `cam_pos` toward `target_pos`,
/// `+X` is orthogonal to world `+Z` (falling back to world `+Y` when viewing straight along `±Z`),
/// and `+Y = +Z_cam × +X_cam`.
fn look_at_camera_rotation(
    cam_pos: [f64; 3],
    target_pos: [f64; 3],
    fallback: So3,
) -> Result<So3, RoboticsImportError> {
    let Some(zaxis) = unit3([
        cam_pos[0] - target_pos[0],
        cam_pos[1] - target_pos[1],
        cam_pos[2] - target_pos[2],
    ]) else {
        return Ok(fallback);
    };
    let up = if zaxis[2].abs() < 0.9999 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let Some(xaxis) = unit3(cross3(up, zaxis)) else {
        return Ok(fallback);
    };
    let Some(yaxis) = unit3(cross3(zaxis, xaxis)) else {
        return Ok(fallback);
    };
    so3_from_basis(xaxis, yaxis, zaxis)
}

fn spatial_inertia_to_mjcf(inertia: SpatialInertia, anchor_shift: [f64; 3]) -> MjcfInertial {
    let com = inertia.center_of_mass();
    let ic = inertia.inertia_com();
    let ixx = ic.m[0];
    let ixy = 0.5 * (ic.m[1] + ic.m[3]);
    let ixz = 0.5 * (ic.m[2] + ic.m[6]);
    let iyy = ic.m[4];
    let iyz = 0.5 * (ic.m[5] + ic.m[7]);
    let izz = ic.m[8];
    let diag_scale = ixx.abs().max(iyy.abs()).max(izz.abs()).max(1.0);
    let off_diag = ixy.abs().max(ixz.abs()).max(iyz.abs());
    let (diag_inertia, full_inertia_upper) = if off_diag <= 1.0e-14 * diag_scale {
        (Some([ixx, iyy, izz]), None)
    } else {
        (None, Some([ixx, ixy, ixz, iyy, iyz, izz]))
    };
    MjcfInertial {
        pose: MjcfPose {
            pos: [
                com.x + anchor_shift[0],
                com.y + anchor_shift[1],
                com.z + anchor_shift[2],
            ],
            quat: [1.0, 0.0, 0.0, 0.0],
        },
        mass_kg: inertia.mass(),
        diag_inertia,
        full_inertia_upper,
    }
}

pub(crate) fn parse_and_lower_mjcf_with_assets(
    xml: &str,
    entry_dir: &str,
    virtual_xml_files: &BTreeMap<String, String>,
    binary_assets: &BTreeMap<String, Vec<u8>>,
    parse_opts: &MjcfParseOptions,
    import_opts: &RobotImportOptions,
    load_opts: &RoboticsImportOptions,
) -> Result<(ImportedRobotModel, RoboticsImportOptions), RoboticsImportError> {
    let (imported, eff_load, _, _) = parse_and_lower_mjcf_with_source(
        xml,
        entry_dir,
        virtual_xml_files,
        binary_assets,
        parse_opts,
        import_opts,
        load_opts,
    )?;
    Ok((imported, eff_load))
}

pub(crate) fn parse_and_lower_mjcf_with_source(
    xml: &str,
    entry_dir: &str,
    virtual_xml_files: &BTreeMap<String, String>,
    binary_assets: &BTreeMap<String, Vec<u8>>,
    parse_opts: &MjcfParseOptions,
    import_opts: &RobotImportOptions,
    load_opts: &RoboticsImportOptions,
) -> Result<
    (
        ImportedRobotModel,
        RoboticsImportOptions,
        MjcfDocument,
        Vec<MjzBundleAsset>,
    ),
    RoboticsImportError,
> {
    parse_and_lower_mjcf_with_source_and_cache(
        xml,
        entry_dir,
        virtual_xml_files,
        binary_assets,
        parse_opts,
        import_opts,
        load_opts,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_and_lower_mjcf_with_source_and_cache(
    xml: &str,
    entry_dir: &str,
    virtual_xml_files: &BTreeMap<String, String>,
    binary_assets: &BTreeMap<String, Vec<u8>>,
    parse_opts: &MjcfParseOptions,
    import_opts: &RobotImportOptions,
    load_opts: &RoboticsImportOptions,
    compiled_cache: Option<&mut CompiledAssetCache>,
) -> Result<
    (
        ImportedRobotModel,
        RoboticsImportOptions,
        MjcfDocument,
        Vec<MjzBundleAsset>,
    ),
    RoboticsImportError,
> {
    let mut eff_parse = parse_opts.clone();
    for (k, v) in virtual_xml_files {
        eff_parse
            .virtual_files
            .entry(k.clone())
            .or_insert_with(|| v.clone());
    }
    let doc = parse_mjcf_str_with_options(xml, &eff_parse)
        .map_err(|e| RoboticsImportError::Import(ImportError::Mjcf(e)))?;
    lower_mjcf_doc_with_source_and_cache(
        doc,
        entry_dir,
        binary_assets,
        import_opts,
        load_opts,
        compiled_cache,
    )
}

pub(crate) fn lower_mjcf_doc_with_source(
    doc: MjcfDocument,
    entry_dir: &str,
    binary_assets: &BTreeMap<String, Vec<u8>>,
    import_opts: &RobotImportOptions,
    load_opts: &RoboticsImportOptions,
) -> Result<
    (
        ImportedRobotModel,
        RoboticsImportOptions,
        MjcfDocument,
        Vec<MjzBundleAsset>,
    ),
    RoboticsImportError,
> {
    lower_mjcf_doc_with_source_and_cache(
        doc,
        entry_dir,
        binary_assets,
        import_opts,
        load_opts,
        None,
    )
}

pub(crate) fn lower_mjcf_doc_with_source_and_cache(
    mut doc: MjcfDocument,
    entry_dir: &str,
    binary_assets: &BTreeMap<String, Vec<u8>>,
    import_opts: &RobotImportOptions,
    load_opts: &RoboticsImportOptions,
    mut compiled_cache: Option<&mut CompiledAssetCache>,
) -> Result<
    (
        ImportedRobotModel,
        RoboticsImportOptions,
        MjcfDocument,
        Vec<MjzBundleAsset>,
    ),
    RoboticsImportError,
> {
    // Preserve the pre-decoded AST so external binary mesh `file="..."` references remain
    // intact for canonical MJCF / `.mjz` re-export instead of bloating into inline vertex arrays.
    let source_doc = doc.clone();

    let mut eff_load = load_opts.clone();
    let mesh_subdir = doc
        .compiler
        .mesh_dir
        .as_deref()
        .or(doc.compiler.asset_dir.as_deref());
    let tex_subdir = doc
        .compiler
        .texture_dir
        .as_deref()
        .or(doc.compiler.asset_dir.as_deref());
    let strip_path = doc.compiler.strip_path;

    // MuJoCo `8563410`: scan geoms once so visual-only meshes (`contype == 0 && conaffinity == 0`
    // and not referenced by `<contact><pair>` or fluid ellipsoid bounds) skip expensive convex-hull
    // construction (`need_hull = false`) while keeping full visual vertices intact in `doc`.
    let pair_geom_names: std::collections::BTreeSet<String> = doc
        .contact_pairs
        .iter()
        .flat_map(|p| [p.geom1.clone(), p.geom2.clone()])
        .collect();
    let mut meshes_needing_hull: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    let mut meshes_needing_sdf: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    fn collect_mesh_usage(
        geoms: &[MjcfGeom],
        pair_geom_names: &std::collections::BTreeSet<String>,
        need_hull: &mut std::collections::BTreeSet<String>,
        need_sdf: &mut std::collections::BTreeSet<String>,
    ) {
        for g in geoms {
            let Some(ref mname) = g.mesh else {
                continue;
            };
            let colliding = !(g.contype == 0 && g.conaffinity == 0)
                || g.name
                    .as_deref()
                    .is_some_and(|n| pair_geom_names.contains(n));
            if g.geom_type == MjcfGeomType::Sdf {
                if colliding {
                    need_sdf.insert(mname.clone());
                }
            } else if colliding || g.fluid_shape_ellipsoid {
                need_hull.insert(mname.clone());
            }
        }
    }
    fn collect_body_mesh_usage(
        body: &MjcfBody,
        pair_geom_names: &std::collections::BTreeSet<String>,
        need_hull: &mut std::collections::BTreeSet<String>,
        need_sdf: &mut std::collections::BTreeSet<String>,
    ) {
        collect_mesh_usage(&body.geoms, pair_geom_names, need_hull, need_sdf);
        for child in &body.children {
            collect_body_mesh_usage(child, pair_geom_names, need_hull, need_sdf);
        }
    }
    collect_mesh_usage(
        &doc.world_geoms,
        &pair_geom_names,
        &mut meshes_needing_hull,
        &mut meshes_needing_sdf,
    );
    for body in &doc.bodies {
        collect_body_mesh_usage(
            body,
            &pair_geom_names,
            &mut meshes_needing_hull,
            &mut meshes_needing_sdf,
        );
    }

    let mut bundled_by_ref: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for mesh in &mut doc.assets.meshes {
        let mut raw_source_bytes: Option<&[u8]> = None;
        if let Some(ref raw_file) = mesh.file
            && let Some((matched_path, bytes)) =
                lookup_binary_asset(binary_assets, entry_dir, mesh_subdir, strip_path, raw_file)
        {
            raw_source_bytes = Some(bytes);
            bundled_by_ref
                .entry(raw_file.clone())
                .or_insert_with(|| bytes.to_vec());
            if mesh.vertices.is_empty() {
                let (verts, faces) = decode_mesh_asset_bytes(matched_path, bytes)?;
                mesh.vertices = verts;
                mesh.faces = faces;
            }
        }
        if mesh.vertices.is_empty()
            && let Some(ref builtin) = mesh.builtin
        {
            let (verts, faces) = generate_builtin_mesh(builtin, &mesh.params)
                .map_err(|e| RoboticsImportError::Import(ImportError::Mjcf(e)))?;
            mesh.vertices = verts;
            mesh.faces = faces;
        }
        if !mesh.vertices.is_empty()
            && !eff_load.mesh_geoms.contains_key(&mesh.name)
            && !eff_load.hull_geoms.contains_key(&mesh.name)
        {
            let need_hull = meshes_needing_hull.contains(&mesh.name);
            let need_sdf = meshes_needing_sdf.contains(&mesh.name);
            if let Some(cache) = compiled_cache.as_deref_mut() {
                let xform = mjcf_mesh_transform(mesh);
                // Validate transform & vertex finiteness fail-closed before touching `cache`
                // so malformed mesh transforms can never poison `CompiledAssetCache`.
                let qn2 = xform.refquat[0] * xform.refquat[0]
                    + xform.refquat[1] * xform.refquat[1]
                    + xform.refquat[2] * xform.refquat[2]
                    + xform.refquat[3] * xform.refquat[3];
                if !xform.refpos.iter().all(|c| c.is_finite())
                    || !xform.scale.iter().all(|c| c.is_finite() && *c != 0.0)
                    || !xform.refquat.iter().all(|c| c.is_finite())
                    || qn2 <= 0.0
                    || !mesh.vertices.iter().all(|v| v.iter().all(|c| c.is_finite()))
                {
                    let _ = transform_mjcf_mesh_vertices(&mesh.vertices, &xform)?;
                }
                let src_hash = raw_source_bytes
                    .map(hash_asset_bytes)
                    .unwrap_or_else(|| hash_mesh_vertices(&mesh.vertices));
                let key = CompiledMeshCacheKey::new(
                    src_hash,
                    xform.scale,
                    xform.refpos,
                    xform.refquat,
                    xform.max_hull_vert,
                    need_hull,
                    need_sdf,
                );
                let mut built_hull: Option<Arc<ConvexHull>> = None;
                let entry = cache.get_or_compile_mesh(
                    &key,
                    || transform_mjcf_mesh_vertices(&mesh.vertices, &xform).unwrap_or_default(),
                    || {
                        let aligned = transform_mjcf_mesh_vertices(&mesh.vertices, &xform)
                            .unwrap_or_default();
                        if let Ok(hull) = ConvexHull::from_points_capped(
                            &aligned,
                            xform.max_hull_vert,
                            DEFAULT_COPLANAR_ANGLE_TOL_RAD,
                        ) {
                            let verts = hull.vertices().to_vec();
                            built_hull = Some(Arc::new(hull));
                            verts
                        } else {
                            Vec::new()
                        }
                    },
                );
                if need_hull {
                    if let Some(hull) = built_hull {
                        eff_load.hull_geoms.insert(mesh.name.clone(), hull);
                    } else if let Some(ref hull_verts) = entry.hull_vertices
                        && !hull_verts.is_empty()
                        && let Ok(hull) = ConvexHull::from_points_capped(
                            hull_verts,
                            None,
                            DEFAULT_COPLANAR_ANGLE_TOL_RAD,
                        )
                    {
                        eff_load.hull_geoms.insert(mesh.name.clone(), Arc::new(hull));
                    } else if !mesh.faces.is_empty() {
                        let flip_winding = xform.scale[0] * xform.scale[1] * xform.scale[2] < 0.0;
                        let tris: Vec<[usize; 3]> = mesh
                            .faces
                            .iter()
                            .map(|&[a, b, c]| {
                                if flip_winding {
                                    [a as usize, c as usize, b as usize]
                                } else {
                                    [a as usize, b as usize, c as usize]
                                }
                            })
                            .collect();
                        if let Ok(bvh) = TriangleBvh::from_mesh(&entry.vertices, &tris) {
                            eff_load.mesh_geoms.insert(mesh.name.clone(), Arc::new(bvh));
                        }
                    }
                }
            } else if need_hull {
                let xform = mjcf_mesh_transform(mesh);
                let aligned = transform_mjcf_mesh_vertices(&mesh.vertices, &xform)?;
                if let Ok(hull) = ConvexHull::from_points_capped(
                    &aligned,
                    xform.max_hull_vert,
                    DEFAULT_COPLANAR_ANGLE_TOL_RAD,
                ) {
                    eff_load.hull_geoms.insert(mesh.name.clone(), Arc::new(hull));
                } else if !mesh.faces.is_empty() {
                    // Zero-volume / flat 2D floor, wall, or ramp meshes cannot form a 3D convex
                    // hull; automatically fall back to an indexed TriangleBvh (collidable against
                    // primitives, convex hulls, and SDFs via fs-contact dispatch).
                    let flip_winding = xform.scale[0] * xform.scale[1] * xform.scale[2] < 0.0;
                    let tris: Vec<[usize; 3]> = mesh
                        .faces
                        .iter()
                        .map(|&[a, b, c]| {
                            if flip_winding {
                                [a as usize, c as usize, b as usize]
                            } else {
                                [a as usize, b as usize, c as usize]
                            }
                        })
                        .collect();
                    if let Ok(bvh) = TriangleBvh::from_mesh(&aligned, &tris) {
                        eff_load.mesh_geoms.insert(mesh.name.clone(), Arc::new(bvh));
                    }
                }
            }
        }
    }
    for hf in &doc.assets.hfields {
        let mut matched_bytes: Option<(&str, &[u8])> = None;
        if let Some(ref raw_file) = hf.file
            && let Some((matched_path, bytes)) =
                lookup_binary_asset(binary_assets, entry_dir, mesh_subdir, strip_path, raw_file)
                    .or_else(|| {
                        lookup_binary_asset(
                            binary_assets,
                            entry_dir,
                            tex_subdir,
                            strip_path,
                            raw_file,
                        )
                    })
        {
            bundled_by_ref
                .entry(raw_file.clone())
                .or_insert_with(|| bytes.to_vec());
            matched_bytes = Some((matched_path, bytes));
        }
        if !eff_load.heightfields.contains_key(&hf.name) {
            let extent =
                HeightFieldExtent::new(hf.size[0], hf.size[1], hf.size[2], hf.size[3]);
            if let (Some(nrow), Some(ncol)) = (hf.nrow, hf.ncol)
                && !hf.elevation.is_empty()
            {
                let chart = HeightFieldChart::new(nrow, ncol, extent, hf.elevation.clone())
                    .map_err(|e| RoboticsImportError::InvalidParameter {
                        field: "hfield.elevation",
                        detail: format!("hfield {:?}: {e}", hf.name),
                    })?;
                eff_load
                    .heightfields
                    .insert(hf.name.clone(), Arc::new(chart));
            } else if let Some((matched_path, bytes)) = matched_bytes {
                // MuJoCo custom binary heightfield format: LE i32 nrow, LE i32 ncol,
                // followed by nrow * ncol LE f32 elevation samples. Skip PNG images so
                // caller-decoded overrides or MissingCollisionAsset refusals remain intact.
                if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                    let chart = decode_binary_hfield_bytes(
                        &hf.name,
                        matched_path,
                        bytes,
                        hf.nrow,
                        hf.ncol,
                        extent,
                    )?;
                    eff_load
                        .heightfields
                        .insert(hf.name.clone(), Arc::new(chart));
                }
            } else if hf.file.is_none()
                && let (Some(nrow), Some(ncol)) = (hf.nrow, hf.ncol)
            {
                // MuJoCo allows `<hfield nrow="R" ncol="C" size="..."/>` without file or
                // elevation to declare a zero-elevation grid.
                const MAX_INLINE_HFIELD_SAMPLES: usize = 4_194_304;
                let count = nrow.checked_mul(ncol).ok_or_else(|| {
                    RoboticsImportError::InvalidParameter {
                        field: "hfield.size",
                        detail: format!("hfield {:?} dimensions {nrow}x{ncol} overflow", hf.name),
                    }
                })?;
                if count > MAX_INLINE_HFIELD_SAMPLES {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "hfield.size",
                        detail: format!(
                            "hfield {:?} sample count {count} exceeds safety cap {MAX_INLINE_HFIELD_SAMPLES}",
                            hf.name
                        ),
                    });
                }
                let chart = HeightFieldChart::new(nrow, ncol, extent, vec![0.0; count])
                    .map_err(|e| RoboticsImportError::InvalidParameter {
                        field: "hfield",
                        detail: format!("hfield {:?}: {e}", hf.name),
                    })?;
                eff_load
                    .heightfields
                    .insert(hf.name.clone(), Arc::new(chart));
            }
        }
    }
    for tex in &doc.assets.textures {
        if let Some(ref raw_file) = tex.file
            && let Some((_, bytes)) =
                lookup_binary_asset(binary_assets, entry_dir, tex_subdir, strip_path, raw_file)
        {
            bundled_by_ref
                .entry(raw_file.clone())
                .or_insert_with(|| bytes.to_vec());
        }
    }
    for skin in &mut doc.skins {
        if let Some(ref raw_file) = skin.file
            && let Some((_, bytes)) =
                lookup_binary_asset(binary_assets, entry_dir, mesh_subdir, strip_path, raw_file)
        {
            bundled_by_ref
                .entry(raw_file.clone())
                .or_insert_with(|| bytes.to_vec());
            if skin.vertex.is_empty() {
                let parsed = parse_skn_bytes(&skin.name, bytes).map_err(|e| {
                    RoboticsImportError::Archive(format!(
                        "skin {:?} binary file {:?}: {e}",
                        skin.name, raw_file
                    ))
                })?;
                skin.vertex = parsed.vertices.into_iter().flatten().collect();
                skin.texcoord = parsed.texcoords.into_iter().flatten().collect();
                skin.face = parsed.faces.into_iter().flatten().collect();
                skin.bones = parsed
                    .bones
                    .into_iter()
                    .map(|b| MjcfSkinBone {
                        body: b.body_name,
                        bindpos: b.bind_pos,
                        bindquat: b.bind_quat,
                        vertid: b.vert_ids,
                        vertweight: b.vert_weights,
                    })
                    .collect();
            }
        }
    }
    fn collect_flexcomp_file_assets(
        flexcomps: &[fs_io::mjcf::MjcfFlexComp],
        binary_assets: &BTreeMap<String, Vec<u8>>,
        entry_dir: &str,
        mesh_subdir: Option<&str>,
        strip_path: bool,
        bundled_by_ref: &mut BTreeMap<String, Vec<u8>>,
    ) {
        for fc in flexcomps {
            if let Some(ref raw_file) = fc.file
                && let Some((_, bytes)) =
                    lookup_binary_asset(binary_assets, entry_dir, mesh_subdir, strip_path, raw_file)
            {
                bundled_by_ref
                    .entry(raw_file.clone())
                    .or_insert_with(|| bytes.to_vec());
            }
        }
    }
    fn collect_body_flexcomp_file_assets(
        body: &MjcfBody,
        binary_assets: &BTreeMap<String, Vec<u8>>,
        entry_dir: &str,
        mesh_subdir: Option<&str>,
        strip_path: bool,
        bundled_by_ref: &mut BTreeMap<String, Vec<u8>>,
    ) {
        collect_flexcomp_file_assets(
            &body.flexcomps,
            binary_assets,
            entry_dir,
            mesh_subdir,
            strip_path,
            bundled_by_ref,
        );
        for child in &body.children {
            collect_body_flexcomp_file_assets(
                child,
                binary_assets,
                entry_dir,
                mesh_subdir,
                strip_path,
                bundled_by_ref,
            );
        }
    }
    collect_flexcomp_file_assets(
        &doc.world_flexcomps,
        binary_assets,
        entry_dir,
        mesh_subdir,
        strip_path,
        &mut bundled_by_ref,
    );
    for body in &doc.bodies {
        collect_body_flexcomp_file_assets(
            body,
            binary_assets,
            entry_dir,
            mesh_subdir,
            strip_path,
            &mut bundled_by_ref,
        );
    }
    let bundled_assets: Vec<MjzBundleAsset> = bundled_by_ref
        .into_iter()
        .map(|(original_ref, bytes)| MjzBundleAsset {
            original_ref,
            bytes,
        })
        .collect();

    let imported = lower_mjcf(&doc, import_opts)?;

    // Automatically compile `<geom type="sdf" mesh="..."/>` (mesh-backed concave SDFs
    // without a plugin override, including `contype=0 conaffinity=0` geoms activated by
    // explicit `<contact><pair>` entries) into crack-free `C^0` OctreeSdf charts using the
    // transformed, winding-corrected mesh catalog from `lower_mjcf`.
    let pair_referenced_sdf_geoms: std::collections::BTreeSet<&str> = imported
        .contact_pairs
        .iter()
        .flat_map(|p| [p.geom1.as_str(), p.geom2.as_str()])
        .collect();
    for geom in &imported.geoms {
        let referenced_by_pair = geom
            .name
            .as_deref()
            .is_some_and(|n| pair_referenced_sdf_geoms.contains(n));
        if geom.is_visual && !referenced_by_pair {
            continue;
        }
        if let LoweredShape::Sdf {
            name,
            plugin_instance: None,
            plugin_name: None,
            ..
        } = &geom.shape
        {
            let geom_label = geom.name.as_deref().unwrap_or("");
            if name.is_empty()
                || eff_load.octree_sdfs.contains_key(geom_label)
                || eff_load.octree_sdfs.contains_key(name)
                || eff_load.parametric_sdfs.contains_key(geom_label)
                || eff_load.parametric_sdfs.contains_key(name)
            {
                continue;
            }
            if let Some(mesh_data) = imported.meshes.get(name)
                && !mesh_data.vertices.is_empty()
                && !mesh_data.triangles.is_empty()
            {
                let tris: Vec<[usize; 3]> = mesh_data
                    .triangles
                    .iter()
                    .map(|&[a, b, c]| [a as usize, b as usize, c as usize])
                    .collect();
                let oct = OctreeSdf::from_triangle_mesh(
                    &mesh_data.vertices,
                    &tris,
                    OctreeSdfConfig::default(),
                )
                .map_err(|e| RoboticsImportError::InvalidParameter {
                    field: "sdf.mesh",
                    detail: format!("failed to build OctreeSdf for mesh {name:?}: {e}"),
                })?;
                eff_load.octree_sdfs.insert(name.clone(), Arc::new(oct));
            }
        }
    }

    Ok((imported, eff_load, source_doc, bundled_assets))
}

fn decode_binary_hfield_bytes(
    hfield_name: &str,
    path: &str,
    bytes: &[u8],
    expected_nrow: Option<usize>,
    expected_ncol: Option<usize>,
    extent: HeightFieldExtent,
) -> Result<HeightFieldChart, RoboticsImportError> {
    const MAX_BINARY_HFIELD_SAMPLES: usize = 4_194_304;
    if bytes.len() < 8 {
        return Err(RoboticsImportError::InvalidParameter {
            field: "hfield.file",
            detail: format!(
                "binary hfield {hfield_name:?} ({path:?}) shorter than 8-byte header ({} bytes)",
                bytes.len()
            ),
        });
    }
    let nrow_i32 = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let ncol_i32 = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if nrow_i32 < 2 || ncol_i32 < 2 {
        return Err(RoboticsImportError::InvalidParameter {
            field: "hfield.file",
            detail: format!(
                "binary hfield {hfield_name:?} ({path:?}) header dimensions {nrow_i32}x{ncol_i32} must be >= 2"
            ),
        });
    }
    let nrow = nrow_i32 as usize;
    let ncol = ncol_i32 as usize;
    if let Some(exp_r) = expected_nrow
        && exp_r != nrow
    {
        return Err(RoboticsImportError::InvalidParameter {
            field: "hfield.nrow",
            detail: format!(
                "binary hfield {hfield_name:?} ({path:?}) header nrow={nrow} disagrees with XML nrow={exp_r}"
            ),
        });
    }
    if let Some(exp_c) = expected_ncol
        && exp_c != ncol
    {
        return Err(RoboticsImportError::InvalidParameter {
            field: "hfield.ncol",
            detail: format!(
                "binary hfield {hfield_name:?} ({path:?}) header ncol={ncol} disagrees with XML ncol={exp_c}"
            ),
        });
    }
    let count = nrow
        .checked_mul(ncol)
        .ok_or_else(|| RoboticsImportError::InvalidParameter {
            field: "hfield.file",
            detail: format!("binary hfield {hfield_name:?} ({path:?}) grid size overflows usize"),
        })?;
    if count > MAX_BINARY_HFIELD_SAMPLES {
        return Err(RoboticsImportError::InvalidParameter {
            field: "hfield.file",
            detail: format!(
                "binary hfield {hfield_name:?} ({path:?}) sample count {count} exceeds safety cap {MAX_BINARY_HFIELD_SAMPLES}"
            ),
        });
    }
    let expected_bytes = 8_usize
        .checked_add(count.saturating_mul(4))
        .unwrap_or(usize::MAX);
    if bytes.len() != expected_bytes {
        return Err(RoboticsImportError::InvalidParameter {
            field: "hfield.file",
            detail: format!(
                "binary hfield {hfield_name:?} ({path:?}) expected {expected_bytes} bytes for {nrow}x{ncol} f32 grid, got {}",
                bytes.len()
            ),
        });
    }
    let mut samples = Vec::with_capacity(count);
    for chunk in bytes[8..].chunks_exact(4) {
        samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    HeightFieldChart::from_f32(nrow, ncol, extent, &samples).map_err(|e| {
        RoboticsImportError::InvalidParameter {
            field: "hfield.file",
            detail: format!("binary hfield {hfield_name:?} ({path:?}): {e}"),
        }
    })
}

pub(crate) fn parse_and_lower_mjz(
    archive_bytes: &[u8],
    archive_stem: Option<&str>,
    zip_limits: ZipReadLimits,
    import_opts: &RobotImportOptions,
    load_opts: &RoboticsImportOptions,
) -> Result<(ImportedRobotModel, RoboticsImportOptions), RoboticsImportError> {
    let (imported, eff_load, _, _) = parse_and_lower_mjz_with_source(
        archive_bytes,
        archive_stem,
        zip_limits,
        import_opts,
        load_opts,
    )?;
    Ok((imported, eff_load))
}

pub(crate) fn parse_and_lower_mjz_with_source(
    archive_bytes: &[u8],
    archive_stem: Option<&str>,
    zip_limits: ZipReadLimits,
    import_opts: &RobotImportOptions,
    load_opts: &RoboticsImportOptions,
) -> Result<
    (
        ImportedRobotModel,
        RoboticsImportOptions,
        MjcfDocument,
        Vec<MjzBundleAsset>,
    ),
    RoboticsImportError,
> {
    let entries = unpack_stored_zip(archive_bytes, zip_limits)
        .map_err(|e| RoboticsImportError::Archive(e.to_string()))?;
    let (entry_path, entry_bytes) = resolve_mjz_entry_xml(&entries, archive_stem)
        .map_err(|e| RoboticsImportError::Archive(e.to_string()))?;
    let entry_xml = std::str::from_utf8(entry_bytes).map_err(|e| {
        RoboticsImportError::Archive(format!("entry XML {entry_path:?} is not valid UTF-8: {e}"))
    })?;
    let entry_dir = entry_path.rsplit_once('/').map_or("", |(dir, _)| dir);
    let dir_prefix = if entry_dir.is_empty() {
        String::new()
    } else {
        format!("{entry_dir}/")
    };

    let mut virtual_xml = BTreeMap::new();
    for (path, bytes) in &entries {
        if path.to_ascii_lowercase().ends_with(".xml")
            && let Ok(text) = std::str::from_utf8(bytes)
        {
            virtual_xml.insert(path.clone(), text.to_owned());
            if !dir_prefix.is_empty()
                && let Some(rel) = path.strip_prefix(&dir_prefix)
            {
                virtual_xml
                    .entry(rel.to_owned())
                    .or_insert_with(|| text.to_owned());
            }
        }
    }
    parse_and_lower_mjcf_with_source(
        entry_xml,
        entry_dir,
        &virtual_xml,
        &entries,
        &MjcfParseOptions::default(),
        import_opts,
        load_opts,
    )
}

fn lookup_binary_asset<'a>(
    binary_assets: &'a BTreeMap<String, Vec<u8>>,
    entry_dir: &str,
    mesh_subdir: Option<&str>,
    strip_path: bool,
    raw_file: &str,
) -> Option<(&'a str, &'a [u8])> {
    let trimmed = raw_file.trim();
    if trimmed.is_empty() {
        return None;
    }
    let effective = if strip_path {
        trimmed
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(trimmed)
    } else {
        trimmed
    };
    let mut candidates = Vec::with_capacity(4);
    if !entry_dir.is_empty()
        && let Some(sub) = mesh_subdir
    {
        candidates.push(format!("{entry_dir}/{sub}/{effective}"));
    }
    if let Some(sub) = mesh_subdir {
        candidates.push(format!("{sub}/{effective}"));
    }
    if !entry_dir.is_empty() {
        candidates.push(format!("{entry_dir}/{effective}"));
    }
    candidates.push(effective.to_owned());

    for cand in candidates {
        if let Ok(norm) = validate_relative_asset_path(&cand)
            && let Some((k, v)) = binary_assets.get_key_value(&norm)
        {
            return Some((k.as_str(), v.as_slice()));
        }
    }
    None
}

fn decode_mesh_asset_bytes(
    path: &str,
    bytes: &[u8],
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>), RoboticsImportError> {
    let lower = path.to_ascii_lowercase();
    let soup = if lower.ends_with(".stl") {
        stl::read_stl(bytes)
            .map_err(|e| RoboticsImportError::Archive(format!("STL {path:?}: {e}")))?
    } else if lower.ends_with(".obj") {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| RoboticsImportError::Archive(format!("OBJ {path:?} UTF-8: {e}")))?;
        obj::read_obj(text)
            .map_err(|e| RoboticsImportError::Archive(format!("OBJ {path:?}: {e}")))?
    } else if lower.ends_with(".ply") {
        ply::read_ply(bytes)
            .map_err(|e| RoboticsImportError::Archive(format!("PLY {path:?}: {e}")))?
    } else {
        return Err(RoboticsImportError::Archive(format!(
            "unsupported mesh extension for {path:?} (expected .stl, .obj, or .ply)"
        )));
    };
    let verts: Vec<[f64; 3]> = soup
        .positions
        .into_iter()
        .map(|p| [p.x, p.y, p.z])
        .collect();
    Ok((verts, soup.triangles))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RICH_MJCF: &str = r#"
<mujoco model="bridge_arm_and_box">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 -9.81" magnetic="0 2e-5 -4e-5" cone="elliptic" solver="Newton" impratio="1.5"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <geom name="decor" type="box" pos="2 0 0.5" size="0.1 0.1 0.1" contype="0" conaffinity="0"/>
    <body name="box_a" pos="0 0 0.25">
      <freejoint name="box_free"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="box_geom" type="box" size="0.1 0.1 0.1" friction="0.8 0.005 0.0001"/>
      <site name="box_site" pos="0 0 0" size="0.02"/>
    </body>
    <body name="slider" pos="1.0 0 0.5">
      <joint name="slide_j" type="slide" axis="1 0 0" range="-0.5 0.5" limited="true" damping="0.5"/>
      <inertial pos="0 0 0" mass="1.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="slider_geom" type="sphere" size="0.05"/>
      <site name="slider_site" pos="0 0 0" size="0.01"/>
    </body>
    <body name="follower" pos="1.0 0.5 0.5">
      <joint name="follow_j" type="slide" axis="1 0 0" range="-0.5 0.5" limited="true" damping="0.5"/>
      <inertial pos="0 0 0" mass="1.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="follower_geom" type="sphere" size="0.05"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="box_geom" condim="3" friction="0.9 0.9 0.005 0.0001 0.0001"/>
    <exclude body1="slider" body2="follower"/>
  </contact>
  <equality>
    <joint name="sync" joint1="follow_j" joint2="slide_j" polycoef="0 1 0 0 0"/>
  </equality>
  <tendon>
    <fixed name="t_slide" stiffness="5.0" damping="0.2" springlength="0 0">
      <joint joint="slide_j" coef="1.0"/>
    </fixed>
  </tendon>
  <actuator>
    <position name="pos_slide" joint="slide_j" kp="80" kv="8" ctrlrange="-0.4 0.4" forcerange="-30 30"/>
    <motor name="mot_tendon" tendon="t_slide" gear="1.0"/>
  </actuator>
  <sensor>
    <jointpos name="s_q" joint="slide_j"/>
    <jointvel name="s_v" joint="slide_j"/>
    <jointactuatorfrc name="s_act" joint="slide_j"/>
    <tendonpos name="s_tlen" tendon="t_slide"/>
    <magnetometer name="s_mag" site="box_site"/>
    <framepos name="s_box_pos" objtype="site" objname="box_site"/>
  </sensor>
  <keyframe>
    <key name="settled" time="0.0" qpos="0 0 0.102 1 0 0 0 0.1 0.1" qvel="0 0 0 0 0 0 0 0"/>
  </keyframe>
</mujoco>
"#;

    #[test]
    fn mjcf_loads_end_to_end_into_live_robotics_world_with_actuators_equalities_tendons_and_sensors()
    {
        let load_opts = RoboticsImportOptions {
            initial_keyframe: Some("settled".to_owned()),
            ..RoboticsImportOptions::default()
        };
        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            RICH_MJCF,
            &RobotImportOptions::default(),
            &load_opts,
        )
        .expect("load MJCF into live RoboticsWorld");

        // Receipt accounting: 4 colliding geoms (floor, box, slider, follower), 1 skipped visual.
        assert_eq!(scene.load_receipt.registered_geoms, 4);
        assert_eq!(scene.load_receipt.skipped_visual_geoms, 1);
        assert_eq!(scene.load_receipt.registered_pairs, 1);
        assert_eq!(scene.load_receipt.registered_excludes, 1);
        assert_eq!(scene.load_receipt.registered_equalities, 1);
        assert_eq!(scene.load_receipt.registered_tendons, 1);
        assert_eq!(scene.load_receipt.lowered_actuators, 2);
        assert_eq!(scene.load_receipt.lowered_sensors, 6);
        assert_eq!(scene.load_receipt.lowered_keyframes, 1);
        assert!((scene.default_dt_s - 0.004).abs() < 1.0e-15);

        // MJCF world z = 0.102 m yields the same -0.148 m displacement from z = 0.25 m.
        assert!((scene.world.qpos()[2] - (-0.148)).abs() < 1.0e-12);
        assert!((scene.world.qpos()[7] - 0.1).abs() < 1.0e-12);

        // Drive position servo toward +0.30 m plus small tendon pull; step 120 ticks (0.48 s).
        for _ in 0..120 {
            let cmd = scene
                .command_from_ctrl(&[0.30, 1.5])
                .expect("command_from_ctrl");
            scene.step_default(&cmd).expect("step");
        }

        // Box must rest stably on the z=0 floor (half-extent 0.10 m) without tunneling.
        // World z = body_pos.z (0.25) + qpos[2].
        let z_world = 0.25 + scene.world.qpos()[2];
        assert!(
            (z_world - 0.10).abs() < 0.01,
            "box should rest on floor at world z ~ 0.10, got {z_world}"
        );
        assert!(
            !scene.world.last_contacts().is_empty(),
            "floor-box contact must be active"
        );

        // Position servo + tendon pull drove slide_j toward target; equality kept follow_j synchronized.
        let q_slide = scene.world.qpos()[7];
        let q_follow = scene.world.qpos()[8];
        assert!(
            q_slide > 0.20,
            "position servo should advance slide_j past 0.20 m, got {q_slide}"
        );
        assert!(
            (q_slide - q_follow).abs() < 0.02,
            "JointPoly equality must keep follow_j ({q_follow}) tracking slide_j ({q_slide})"
        );

        // Evaluate all 6 MJCF sensors (dim = 1 + 1 + 1 + 1 + 3 + 3 = 10) directly from live state.
        assert_eq!(scene.sensor_bank.total_dim, 10);
        let mut sdata = vec![0.0_f64; scene.sensor_bank.total_dim];
        scene.evaluate_sensors(&mut sdata).expect("eval sensors");
        assert!((sdata[0] - q_slide).abs() < 1.0e-12, "jointpos mismatch");
        assert!(sdata[2].is_finite(), "jointactuatorfrc must be finite");
        assert!(
            (sdata[3] - q_slide).abs() < 1.0e-12,
            "fixed tendon length must equal slide_j"
        );
        // Upright resting box reads world magnetic field [0, 2e-5, -4e-5].
        assert!((sdata[4] - 0.0).abs() < 1.0e-6);
        assert!((sdata[5] - 2.0e-5).abs() < 1.0e-6);
        assert!((sdata[6] - (-4.0e-5)).abs() < 1.0e-6);
        // FramePos sensor on box_site reads world z ~ 0.10 m directly.
        assert!(
            (sdata[9] - z_world).abs() < 1.0e-9,
            "framepos z ({}) must match world z ({z_world})",
            sdata[9]
        );

        // Reset back to the named MJCF keyframe and verify checkpoint/restore 0-ULP replay.
        let kf = scene.reset_to_keyframe("settled").expect("reset to keyframe");
        assert_eq!(kf.time_s, 0.0);
        assert!((scene.world.qpos()[2] - (-0.148)).abs() < 1.0e-12);
        let cp = scene.checkpoint();
        for _ in 0..15 {
            let cmd = scene.command_from_ctrl(&[0.25, 0.5]).expect("ctrl");
            scene.step_default(&cmd).expect("step a");
        }
        let q_ref: Vec<u64> = scene.world.qpos().iter().copied().map(f64::to_bits).collect();
        scene.restore(&cp).expect("restore");
        for _ in 0..15 {
            let cmd = scene.command_from_ctrl(&[0.25, 0.5]).expect("ctrl");
            scene.step_default(&cmd).expect("step b");
        }
        let q_got: Vec<u64> = scene.world.qpos().iter().copied().map(f64::to_bits).collect();
        assert_eq!(q_got, q_ref, "LoadedRoboticsScene checkpoint replay must be 0-ULP identical");
    }

    #[test]
    fn urdf_loads_end_to_end_with_mimic_equality_and_steps_cleanly() {
        let urdf = r#"
<robot name="mimic_gripper">
  <link name="base_link">
    <inertial><mass value="1.0"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
  </link>
  <link name="left_finger">
    <inertial><mass value="0.5"/><inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/></inertial>
    <collision><geometry><box size="0.04 0.04 0.08"/></geometry></collision>
  </link>
  <link name="right_finger">
    <inertial><mass value="0.5"/><inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/></inertial>
    <collision><geometry><box size="0.04 0.04 0.08"/></geometry></collision>
  </link>
  <joint name="left_slide" type="prismatic">
    <parent link="base_link"/>
    <child link="left_finger"/>
    <origin xyz="0 0.05 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.05" upper="0.05" effort="50" velocity="2"/>
  </joint>
  <joint name="right_slide" type="prismatic">
    <parent link="base_link"/>
    <child link="right_finger"/>
    <origin xyz="0 -0.05 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.05" upper="0.05" effort="50" velocity="2"/>
    <mimic joint="left_slide" multiplier="-1.0" offset="0.0"/>
  </joint>
</robot>
"#;
        let mut scene = LoadedRoboticsScene::from_urdf_str(
            urdf,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load URDF");
        assert_eq!(scene.load_receipt.registered_geoms, 2);
        assert_eq!(scene.load_receipt.registered_equalities, 1);

        let left_link = scene.joint_link_by_name["left_slide"];
        let right_link = scene.joint_link_by_name["right_slide"];
        let left_dof = scene.world.model().dof_index(left_link).expect("left dof");
        let right_dof = scene.world.model().dof_index(right_link).expect("right dof");
        let mut cmd = WorldCommand::zero(scene.world.model().dof_count());
        cmd.qfrc_applied[left_dof] = 8.0;
        for _ in 0..40 {
            scene.step(0.004, &cmd).expect("step urdf");
        }
        let q_left = scene.world.qpos()[left_dof];
        let q_right = scene.world.qpos()[right_dof];
        assert!(q_left > 0.01, "left finger should move, got {q_left}");
        assert!(
            (q_right + q_left).abs() < 0.005,
            "URDF mimic equality must keep right_slide ({q_right}) == -left_slide ({q_left})"
        );
    }

    /// G2/G3: check the physical state independently of the inverse used by export.
    #[test]
    fn free_joint_keyframes_use_world_pose_and_velocity_through_save_and_reload() {
        const BODY: &str = r#"<worldbody>
          <body name="box" pos="0.3 -0.2 0.5" quat="0.8 0 0.6 0">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.05" mass="2"/>
            <body name="ball" pos="0 0 0.3">
              <joint type="ball"/>
              <geom type="sphere" size="0.05" mass="1"/>
            </body>
          </body>
        </worldbody>"#;
        let xml = format!(
            r#"<mujoco>{BODY}<keyframe>
              <key name="start" qvel="0.1 0.2 0.3 0 0 0 0 0 0"/>
              <key name="stated" time="0.25" qpos="1 2 3 0.5 0.5 0.5 0.5 0.6 0 0 0.8"
                   qvel="0.1 0.2 0.3 4 5 6 7 8 9"/>
            </keyframe></mujoco>"#
        );
        let load = |xml: &str, name: &str| {
            let options = RoboticsImportOptions {
                initial_keyframe: Some(name.to_owned()),
                ..RoboticsImportOptions::default()
            };
            LoadedRoboticsScene::from_mjcf_str(xml, &RobotImportOptions::default(), &options)
                .expect("load named keyframe")
        };
        let near = |actual: &[f64], expected: &[f64]| {
            assert_eq!(actual.len(), expected.len());
            for (x, y) in actual.iter().zip(expected) {
                assert!((x - y).abs() < 1e-12, "{actual:?} vs {expected:?}");
            }
        };
        let check = |scene: &mut LoadedRoboticsScene| {
            let (pose, v, w) = scene.world.body_pose_and_twist(0).expect("world motion");
            near(&se3_to_flat7(pose), &[1.0, 2.0, 3.0, 0.5, 0.5, 0.5, 0.5]);
            near(&[v.x, v.y, v.z], &[0.1, 0.2, 0.3]);
            // The stated orientation cycles x -> y -> z -> x.
            near(&[w.x, w.y, w.z], &[6.0, 4.0, 5.0]);
            near(&scene.world.qpos()[7..], &[0.6, 0.0, 0.0, 0.8]);
            near(&scene.world.qvel()[3..], &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
            assert_eq!(scene.world.time_s(), 0.25);
        };
        let mut scene = load(&xml, "start");
        let (pose, v, _) = scene.world.body_pose_and_twist(0).expect("start");
        near(&se3_to_flat7(pose), &[0.3, -0.2, 0.5, 0.8, 0.0, 0.6, 0.0]);
        near(&[v.x, v.y, v.z], &[0.1, 0.2, 0.3]);
        scene.save_live_keyframe("saved").expect("save start");
        scene.reset_to_keyframe("stated").expect("restore stated");
        check(&mut scene);
        scene.save_live_keyframe("saved").expect("replace saved");
        scene.reset_to_neutral().expect("neutral");
        scene.reset_to_keyframe("saved").expect("reset saved");
        check(&mut scene);

        let key = scene.format_keyframe_xml("saved", true).expect("copy");
        let copied = format!("<mujoco>{BODY}<keyframe>{key}</keyframe></mujoco>");
        check(&mut load(&copied, "saved"));
        let exported = scene.export_mjcf_str(true).expect("export live state");
        check(&mut load(&exported, "live_state"));
        scene.reset_to_neutral().expect("neutral");
        let saved = scene.export_mjcf_str(false).expect("export saved state");
        check(&mut load(&saved, "saved"));
    }

    #[test]
    fn missing_keyframe_and_stateful_actuator_refuse_fail_closed() {
        let bad_kf = RoboticsImportOptions {
            initial_keyframe: Some("nonexistent".to_owned()),
            ..RoboticsImportOptions::default()
        };
        assert!(matches!(
            LoadedRoboticsScene::from_mjcf_str(RICH_MJCF, &RobotImportOptions::default(), &bad_kf),
            Err(RoboticsImportError::UnknownKeyframe(_))
        ));

        let muscle_xml = r#"
<mujoco model="muscle_refusal">
  <worldbody>
    <body name="arm" pos="0 0 0">
      <joint name="j0" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 -0.1" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="g0" type="sphere" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <muscle name="m0" joint="j0"/>
  </actuator>
</mujoco>
"#;
        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            muscle_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("muscle scene loads cleanly");
        assert!(matches!(
            scene.command_from_ctrl(&[0.5]),
            Err(RoboticsImportError::UnsupportedActuator { index: 0, .. })
        ));

        let rk4_xml = r#"
<mujoco model="rk4_refusal">
  <option integrator="RK4"/>
  <worldbody>
    <body name="b0" pos="0 0 0">
      <joint name="j0" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 -0.1" mass="1.0" diaginertia="0.01 0.01 0.01"/>
    </body>
  </worldbody>
</mujoco>
"#;
        assert!(matches!(
            LoadedRoboticsScene::from_mjcf_str(
                rk4_xml,
                &RobotImportOptions::default(),
                &RoboticsImportOptions::default()
            ),
            Err(RoboticsImportError::InvalidParameter {
                field: "option.integrator",
                ..
            })
        ));
    }

    #[test]
    fn delayed_sensor_bank_builder_supports_rangefinder_insidesite_and_outer_only_mjcf_noise() {
        use fs_scenario::sensor::robotics::SensorHistoryInterp;

        let xml = r#"
<mujoco model="rangefinder_insidesite_bank">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <site name="zone" type="box" pos="0 0 0.5" size="0.2 0.2 0.2"/>
    <body name="probe" pos="0 0 0.5">
      <joint name="z_slide" type="slide" axis="0 0 1" damping="1.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <site name="rf_site" pos="0 0 0" euler="3.141592653589793 0 0" size="0.01"/>
    </body>
  </worldbody>
  <sensor>
    <rangefinder name="rf" site="rf_site" cutoff="5.0"/>
    <insidesite name="in_box" objtype="site" objname="rf_site" site="zone"/>
    <jointpos name="z_noisy" joint="z_slide" noise="0.02"/>
  </sensor>
</mujoco>
"#;
        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load rangefinder+insidesite scene");

        let sampling = SensorSamplingSpec {
            capacity: 32,
            delay_s: 0.010,
            interval_s: 0.005,
            phase_s: 0.0,
            interp: SensorHistoryInterp::ZeroOrderHold,
        };
        let mut bank = scene
            .build_delayed_sensor_bank(Some(sampling), "synthetic-mjcf-test")
            .expect("build delayed bank");
        assert_eq!(bank.total_dim(), 3);
        let mut init_read = [0.0_f64; 3];
        bank.read_delayed(0.0, &mut init_read).expect("init read");
        assert!((init_read[0] - 0.5).abs() < 1.0e-9, "initial rf == 0.5 m");
        assert_eq!(init_read[1], 1.0, "probe starts inside box zone");

        // Push probe upward out of the z in [0.3, 0.7] box zone (16 N for 0.20 s -> dz ~ 0.30 m).
        let mut cmd = WorldCommand::zero(1);
        cmd.qfrc_applied[0] = 16.0;
        for _ in 0..40 {
            scene.step_default(&cmd).expect("step");
            scene.record_sensor_bank(&mut bank).expect("record bank");
        }
        let t_now = scene.world.time_s();
        let mut delayed = [0.0_f64; 3];
        bank.read_delayed(t_now, &mut delayed).expect("read delayed");
        // Live probe moved past z = 0.7 m (out of zone); delayed readout tracks height > 0.5 m.
        assert!(delayed[0] > 0.55, "delayed rangefinder should increase: {}", delayed[0]);
        assert!(delayed[1] == 0.0 || delayed[1] == 1.0);
        // Live instantaneous state is strictly outside the zone (z > 0.7 m).
        let mut live = [0.0_f64; 3];
        scene.evaluate_sensors(&mut live).expect("live eval");
        assert!(live[0] > 0.75, "live rangefinder should exceed 0.75 m: {}", live[0]);
        assert_eq!(live[1], 0.0, "probe exited box zone so insidesite == 0.0");

        // Outer-only Gaussian noise perturbs z_noisy deterministically while leaving noiseless rf & insidesite bitwise intact.
        let mut n1 = [0.0_f64; 3];
        let mut n2 = [0.0_f64; 3];
        bank.read_delayed_noisy(t_now, 42, 7, &mut n1)
            .expect("noisy 1");
        bank.read_delayed_noisy(t_now, 42, 7, &mut n2)
            .expect("noisy 2");
        assert_eq!(n1[0].to_bits(), delayed[0].to_bits());
        assert_eq!(n1[1].to_bits(), delayed[1].to_bits());
        assert_ne!(n1[2].to_bits(), delayed[2].to_bits());
        assert_eq!(n1[2].to_bits(), n2[2].to_bits());
    }

    #[test]
    fn stateful_actuators_position_filter_intvelocity_cylinder_muscle_and_dcmotor_step_and_replay_bit_exact() {
        let xml = r#"
<mujoco model="stateful_actuators">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 0"/>
  <worldbody>
    <body name="b_pos" pos="0 0 0">
      <joint name="j_pos" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
    </body>
    <body name="b_intv" pos="1 0 0">
      <joint name="j_intv" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
    </body>
    <body name="b_cyl" pos="2 0 0">
      <joint name="j_cyl" type="slide" axis="0 0 1" damping="0.5"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
    </body>
    <body name="b_mus" pos="3 0 0">
      <joint name="j_mus" type="slide" axis="0 0 1" range="0.6 1.2" damping="1.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
    </body>
    <body name="b_dc" pos="4 0 0">
      <joint name="j_dc" type="hinge" axis="0 0 1" damping="0.05"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
    </body>
  </worldbody>
  <actuator>
    <position name="pos_f" joint="j_pos" kp="20" dampratio="1.0" timeconst="0.05"/>
    <intvelocity name="intv_a" joint="j_intv" kp="25" kv="2.0" actrange="-1 1"/>
    <cylinder name="cyl_a" joint="j_cyl" area="4.0" timeconst="0.04"/>
    <muscle name="mus_a" joint="j_mus" scale="80.0"/>
    <dcmotor name="dc_a" joint="j_dc" resistance="2.0" motorconst="0.6" inductance="0.02"/>
  </actuator>
  <keyframe>
    <key name="seeded" time="0.0" qpos="0 0 0 0.9 0" qvel="0 0 0 0 0" act="0 0 0 0.25 0"/>
  </keyframe>
</mujoco>
"#;
        let opts = RoboticsImportOptions {
            initial_keyframe: Some("seeded".to_owned()),
            ..RoboticsImportOptions::default()
        };
        let mut scene =
            LoadedRoboticsScene::from_mjcf_str(xml, &RobotImportOptions::default(), &opts)
                .expect("load stateful actuator scene");
        assert_eq!(scene.act_dim(), 5, "5 scalar activation slots across 5 actuators");
        assert!((scene.actuator_activations()[3] - 0.25).abs() < 1.0e-15);

        // Stateless helper must still refuse stateful actuators honestly.
        assert!(matches!(
            scene.command_from_ctrl(&[0.5, 1.0, 2.0, 0.8, 12.0]),
            Err(RoboticsImportError::UnsupportedActuator { .. })
        ));

        // Invalid step_ctrl (NaN) must be atomic across world and actuator activations.
        let act_before = scene.actuator_activations();
        let t_before = scene.world.time_s();
        assert!(scene.step_ctrl_default(&[0.5, f64::NAN, 2.0, 0.8, 12.0]).is_err());
        assert_eq!(scene.actuator_activations(), act_before);
        assert_eq!(scene.world.time_s().to_bits(), t_before.to_bits());

        // Step 25 times under active commands; verify every actuator evolves physics physically.
        let ctrl = [0.6, 1.5, 2.0, 0.9, 10.0];
        for _ in 0..25 {
            scene.step_ctrl_default(&ctrl).expect("step_ctrl_default");
        }
        let acts = scene.actuator_activations();
        let q = scene.world.qpos();
        // 0: FilterExact position activation moved smoothly toward 0.6 and rotated j_pos > 0.
        assert!(acts[0] > 0.3 && acts[0] < 0.6, "filtered pos act = {}", acts[0]);
        assert!(q[0] > 0.05, "j_pos should rotate toward target: {}", q[0]);
        // 1: IntVelocity integrated 1.5 * 0.1 s = 0.15 rad and pulled j_intv > 0.
        assert!((acts[1] - 0.15).abs() < 1.0e-12, "intvelocity act = {}", acts[1]);
        assert!(q[1] > 0.01, "j_intv should track integrated target: {}", q[1]);
        // 2: Cylinder filtered pressure rose toward 2.0 and pushed j_cyl > 0.
        assert!(acts[2] > 1.0 && acts[2] < 2.0, "cylinder act = {}", acts[2]);
        assert!(q[2] > 0.01, "j_cyl should slide under pneumatic force: {}", q[2]);
        // 3: Muscle activation rose from 0.25 toward 0.9 and contracted j_mus below 0.9.
        assert!(acts[3] > 0.7 && acts[3] <= 0.95, "muscle act = {}", acts[3]);
        assert!(q[3] < 0.89, "muscle must contract (pull negative): q = {}", q[3]);
        // 4: DC motor inductive winding current built up (> 0 A) and spun j_dc > 0.
        assert!(acts[4] > 0.1, "dcmotor current = {}", acts[4]);
        assert!(q[4] > 0.05, "j_dc should spin under DC motor torque: {}", q[4]);

        // Full checkpoint/restore must replay both world state and all 5 actuator states 0-ULP identically.
        let cp = scene.checkpoint_full();
        for _ in 0..15 {
            scene.step_ctrl_default(&ctrl).expect("roll a");
        }
        let ref_q: Vec<u64> = scene.world.qpos().iter().copied().map(f64::to_bits).collect();
        let ref_a: Vec<u64> = scene
            .actuator_activations()
            .into_iter()
            .map(f64::to_bits)
            .collect();

        scene.restore_full(&cp).expect("restore_full");
        for _ in 0..15 {
            scene.step_ctrl_default(&ctrl).expect("roll b");
        }
        let got_q: Vec<u64> = scene.world.qpos().iter().copied().map(f64::to_bits).collect();
        let got_a: Vec<u64> = scene
            .actuator_activations()
            .into_iter()
            .map(f64::to_bits)
            .collect();
        assert_eq!(got_q, ref_q, "checkpoint_full replay qpos must be 0-ULP identical");
        assert_eq!(got_a, ref_a, "checkpoint_full replay activations must be 0-ULP identical");

        // reset_to_keyframe restores both pose and keyframe act = 0.25 on muscle.
        scene.reset_to_keyframe("seeded").expect("reset_to_keyframe");
        assert!((scene.world.qpos()[3] - 0.9).abs() < 1.0e-12);
        assert!((scene.actuator_activations()[3] - 0.25).abs() < 1.0e-15);
        assert_eq!(scene.actuator_activations()[0], 0.0);
    }

    #[test]
    fn mjcf_adhesion_actuator_holds_hanging_body_and_releases_when_ctrl_drops_to_zero() {
        let xml = r#"
<mujoco model="suction_gripper">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 9.81"/>
  <worldbody>
    <geom name="ceiling" type="plane" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="suction_block" pos="0 0 0">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="pad" type="box" size="0.1 0.1 0.1" margin="0.005" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <adhesion name="suction" body="suction_block" gain="30" ctrlrange="0 1"/>
  </actuator>
  <keyframe>
    <key name="engaged" time="0.0" qpos="0 0 0.0995 1 0 0 0" qvel="0 0 0 0 0 0"/>
  </keyframe>
</mujoco>
"#;
        let opts = RoboticsImportOptions {
            initial_keyframe: Some("engaged".to_owned()),
            ..RoboticsImportOptions::default()
        };
        let mut scene =
            LoadedRoboticsScene::from_mjcf_str(xml, &RobotImportOptions::default(), &opts)
                .expect("load adhesion scene");
        // Stateless helper refuses BodyAdhesion honestly.
        assert!(matches!(
            scene.command_from_ctrl(&[1.0]),
            Err(RoboticsImportError::UnsupportedActuator { index: 0, .. })
        ));
        // Engage suction via ctrl = [1.0] -> holds 1 kg block against +9.81 m/s^2 gravity.
        for _ in 0..30 {
            scene.step_ctrl_default(&[1.0]).expect("suction on");
        }
        assert!(
            scene.world.last_total_adhesion_pull_n() > 8.0,
            "suction actuator must exert tensile hold force, got {}",
            scene.world.last_total_adhesion_pull_n()
        );
        assert!(
            scene.world.qpos()[2] < 0.105,
            "block should stay suspended against ceiling: z = {}",
            scene.world.qpos()[2]
        );
        // Release suction via ctrl = [0.0] -> block detaches and accelerates in +z.
        for _ in 0..40 {
            scene.step_ctrl_default(&[0.0]).expect("suction off");
        }
        assert_eq!(scene.world.last_total_adhesion_pull_n(), 0.0);
        assert!(
            scene.world.qpos()[2] > 0.15,
            "block must detach and fall away once ctrl = 0, got z = {}",
            scene.world.qpos()[2]
        );
    }

    #[test]
    fn mjcf_option_solver_pgs_routes_to_dual_coupled_cones_and_steps_elliptic_sliding() {
        let xml = r#"
<mujoco model="pgs_slider">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 -9.81" solver="PGS" cone="elliptic" iterations="150" tolerance="1e-11"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.5 0.005 0.0001"/>
    <body name="block" pos="0 0 0">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="box" type="box" size="0.1 0.1 0.1" friction="0.5 0.005 0.0001"/>
    </body>
  </worldbody>
  <keyframe>
    <key name="slide" time="0.0" qpos="0 0 0.1 1 0 0 0" qvel="3.5 0 0 0 0 0"/>
  </keyframe>
</mujoco>
"#;
        let opts = RoboticsImportOptions {
            initial_keyframe: Some("slide".to_owned()),
            ..RoboticsImportOptions::default()
        };
        let mut scene =
            LoadedRoboticsScene::from_mjcf_str(xml, &RobotImportOptions::default(), &opts)
                .expect("load PGS scene");
        match scene.world.config().solver_lane {
            RoboticsSolverLane::DualCoupledCones { encoding, solver } => {
                assert_eq!(encoding, ConeEncoding::Elliptic);
                assert_eq!(solver.max_iterations, 150);
                assert!((solver.tolerance - 1.0e-11).abs() < 1.0e-18);
            }
            other => panic!("expected DualCoupledCones for solver=\"PGS\", got {other:?}"),
        }
        let mut last_rep = None;
        for _ in 0..30 {
            last_rep = Some(scene.step_ctrl_default(&[]).expect("step PGS"));
        }
        let rep = last_rep.expect("rep");
        let pgs = rep.pgs_receipt.expect("PGS receipt populated");
        assert!(pgs.converged);
        assert_eq!(scene.world.last_pgs_receipt(), Some(pgs));
        assert!(
            scene.world.qvel()[0] < 3.1 && scene.world.qvel()[0] > 2.6,
            "sliding block should decelerate cleanly under PGS friction: vx = {}",
            scene.world.qvel()[0]
        );
        assert!(
            (scene.world.qpos()[2] - 0.1).abs() < 0.01,
            "block should stay seated on floor: z = {}",
            scene.world.qpos()[2]
        );
    }

    #[test]
    fn loaded_scene_interactive_ou_noise_history_scrub_and_camera_debug_scene() {
        use crate::robotics_world::{DebugCategory, DebugOverlayOptions, DebugScene};

        let xml = r#"
<mujoco model="interactive_arm">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <camera name="eye" pos="0 -1.5 0.6" fovy="1.0"/>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="arm" pos="0 0 0.5">
      <joint name="shoulder" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
      <inertial pos="0.2 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="link" type="capsule" fromto="0 0 0 0.4 0 0" size="0.04"/>
    </body>
  </worldbody>
  <actuator>
    <position name="pos_act" joint="shoulder" kp="40" kv="4" timeconst="0.05" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"#;
        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load interactive scene");

        let slen = scene.scene_state_vector_len();
        assert_eq!(slen, scene.world.state_vector_len() + 1);
        let mut hist = SimHistory::with_capacity(slen, 32).expect("hist");
        let mut pacer = StepControl::new(scene.default_dt_s).expect("pacer");
        let mut ou = OuControlNoise::new(1, 0.1, 0.25, 42).expect("ou");

        // Run 4 interactive frames (4 * 3 = 12 steps) with deterministic OU exploration noise.
        for _ in 0..4 {
            let f = scene
                .step_interactive_frame_ctrl(
                    0.012,
                    &mut pacer,
                    &[0.4],
                    Some(&mut ou),
                    Some(&mut hist),
                )
                .expect("interactive ctrl frame");
            assert_eq!(f.steps_executed, 3);
        }
        assert_eq!(hist.len(), 12);
        let act_tip = scene.actuator_activations()[0];
        assert!(act_tip.abs() > 1.0e-3, "OU + filtered pos activation must be nonzero");

        // Scrub back to frame 3 -> restores BOTH joint pose AND exact activation at frame 3!
        let snap3 = hist.get(3).expect("frame 3");
        let q3_expected = snap3.1[0];
        let act3_expected = snap3.1[slen - 1];
        assert!(
            scene
                .scrub_history_to(&mut hist, 3, Some(&mut pacer))
                .expect("scrub to 3")
        );
        assert!(pacer.is_paused());
        assert!((scene.world.qpos()[0] - q3_expected).abs() < 1.0e-15);
        assert!((scene.actuator_activations()[0] - act3_expected).abs() < 1.0e-15);

        // Resume with single-step branches history cleanly from cursor 3 -> len = 5.
        pacer.request_single_steps(1);
        let f_br = scene
            .step_interactive_frame_ctrl(0.012, &mut pacer, &[0.0], None, Some(&mut hist))
            .expect("branch step");
        assert_eq!(f_br.steps_executed, 1);
        assert_eq!(f_br.history_len, 5);

        // Populate headless DebugScene: inertia box + joint limit + MJCF <camera> frustum (12 lines).
        let mut dbg = DebugScene::default();
        scene
            .populate_debug_scene(&mut dbg, &DebugOverlayOptions::default())
            .expect("populate debug scene");
        assert_eq!(dbg.count_by_category(DebugCategory::Inertia), 1);
        assert_eq!(dbg.count_by_category(DebugCategory::JointLimit), 1);
        assert_eq!(dbg.count_by_category(DebugCategory::CameraFrustum), 12);
    }

    #[test]
    fn mjcf_geom_surfacevel_and_actuator_actearly_wire_end_to_end() {
        // 1. MJCF <geom surfacevel="1.2 0 0"/> accelerates a resting box to belt speed 1.2 m/s,
        //    and 6-component <geom condim="4" surfacevel="0 0 0 0 0 2.0"/> spins a sphere!
        let conveyor_xml = r#"
<mujoco model="conveyor_mjcf">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="belt" type="plane" size="5 5 0.1" friction="0.6 0.005 0.0001" surfacevel="1.2 0 0"/>
    <body name="crate" pos="0 0 0.1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1.0" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc_belt = LoadedRoboticsScene::from_mjcf_str(
            conveyor_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load conveyor mjcf");
        for _ in 0..120 {
            sc_belt.step_ctrl_default(&[]).expect("step conveyor");
        }
        assert!(
            (sc_belt.world.qvel()[0] - 1.2).abs() < 0.05,
            "MJCF surfacevel conveyor must accelerate crate to 1.2 m/s, got vx={}",
            sc_belt.world.qvel()[0]
        );

        let turntable_xml = r#"
<mujoco model="turntable_mjcf">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" size="5 5 0.1" condim="4" friction="0.8 0.02 0.0001" surfacevel="0 0 0 0 0 2.0"/>
    <body name="ball" pos="0 0 0.1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1.0" condim="4" friction="0.8 0.02 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc_turn = LoadedRoboticsScene::from_mjcf_str(
            turntable_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load turntable mjcf");
        for _ in 0..80 {
            sc_turn.step_ctrl_default(&[]).expect("step turntable");
        }
        assert!(
            sc_turn.world.qvel()[5] > 0.1,
            "MJCF 6D surfacevel turntable must spin sphere about +z, got wz={}",
            sc_turn.world.qvel()[5]
        );

        // Invalid surfacevel arity fails closed at MJCF parse time.
        let bad_sv_xml = r#"
<mujoco model="bad_sv">
  <worldbody>
    <geom type="plane" size="1 1 0.1" surfacevel="1.0 2.0"/>
  </worldbody>
</mujoco>"#;
        assert!(
            LoadedRoboticsScene::from_mjcf_str(
                bad_sv_xml,
                &RobotImportOptions::default(),
                &RoboticsImportOptions::default(),
            )
            .is_err()
        );

        // 2. MJCF actearly="true" removes the 1-step phase delay on both filtered <position> and <dcmotor>!
        let mk_pos_xml = |early: &str| {
            format!(
                r#"
<mujoco model="actearly_pos">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <body name="arm" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
      <geom type="sphere" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <position name="servo" joint="hinge" kp="50" kv="0" timeconst="0.05" actearly="{early}"/>
  </actuator>
</mujoco>"#
            )
        };
        let mut sc_lag = LoadedRoboticsScene::from_mjcf_str(
            &mk_pos_xml("false"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("lag scene");
        let mut sc_early = LoadedRoboticsScene::from_mjcf_str(
            &mk_pos_xml("true"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("early scene");
        sc_lag.step_ctrl(0.01, &[1.0]).expect("step lag");
        sc_early.step_ctrl(0.01, &[1.0]).expect("step early");
        assert!(
            sc_lag.world.last_qfrc_actuator()[0].abs() < 1.0e-12,
            "actearly=false must evaluate initial act=0 on step 1, got tau={}",
            sc_lag.world.last_qfrc_actuator()[0]
        );
        assert!(
            sc_early.world.last_qfrc_actuator()[0] > 5.0,
            "actearly=true must evaluate updated a_1 on step 1, got tau={}",
            sc_early.world.last_qfrc_actuator()[0]
        );

        let mk_dc_xml = |early: &str| {
            format!(
                r#"
<mujoco model="actearly_dc">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <body name="rotor" pos="0 0 0">
      <joint name="shaft" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
      <geom type="sphere" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <dcmotor name="dc" joint="shaft" resistance="2.0" inductance="0.05" motorconst="0.5" actearly="{early}"/>
  </actuator>
</mujoco>"#
            )
        };
        let mut dc_lag = LoadedRoboticsScene::from_mjcf_str(
            &mk_dc_xml("false"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("dc lag");
        let mut dc_early = LoadedRoboticsScene::from_mjcf_str(
            &mk_dc_xml("true"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("dc early");
        dc_lag.step_ctrl(0.01, &[12.0]).expect("dc step lag");
        dc_early.step_ctrl(0.01, &[12.0]).expect("dc step early");
        assert!(
            dc_lag.world.last_qfrc_actuator()[0].abs() < 1.0e-12,
            "dcmotor actearly=false must output 0 torque on step 1 from i=0, got {}",
            dc_lag.world.last_qfrc_actuator()[0]
        );
        assert!(
            dc_early.world.last_qfrc_actuator()[0] > 0.5,
            "dcmotor actearly=true must output immediate nonzero torque on step 1, got {}",
            dc_early.world.last_qfrc_actuator()[0]
        );
    }

    #[test]
    fn loaded_scene_evaluates_tactile_taxels_and_touch_grid_at_named_mjcf_site() {
        use fs_alloc::{ArenaConfig, ArenaPool};
        use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
        use crate::robotics_world::{
            TactileTaxelDescriptor, TouchGridDeposition, TouchGridDescriptor, TouchGridTarget,
            TouchGridWrenchFrame,
        };

        let xml = r#"
<mujoco model="tactile_site_scene">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="belt" type="plane" size="5 5 0.1" friction="0.6 0.005 0.0001" surfacevel="0.8 0 0"/>
    <body name="tip" pos="0 0 0.098">
      <freejoint/>
      <geom name="pad" type="box" size="0.1 0.1 0.1" mass="1.0" friction="0.6 0.005 0.0001"/>
      <site name="fingertip" pos="0 0 0" size="0.01"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load tactile scene");
        let pad_gid = *scene.geom_id_by_name.get("pad").expect("pad geom");
        let tip_link = *scene.link_index_by_name.get("tip").expect("tip link");
        let taxel = TactileTaxelSensor::new(
            TactileTaxelDescriptor::flat_grid_patch(
                "tip_skin",
                pad_gid as u32,
                RoboticsWorld::tactile_body_id(Some(tip_link)),
                2,
                2,
                0.05,
                0.05,
                -0.1,
                true,
            )
            .expect("desc"),
        )
        .expect("sensor");
        let mut scratch = TactileScratch::new();
        let mut out = vec![0.0_f64; taxel.output_len()];
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let rec = pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 1,
                    kernel_id: 2,
                    tile: 0,
                    iteration: 0,
                },
                Budget::unlimited(),
                ExecMode::Deterministic,
            );
            scene
                .evaluate_tactile_taxels_at_site(
                    "fingertip",
                    &taxel,
                    TactileEvalConfig::default(),
                    &mut scratch,
                    &cx,
                    &mut out,
                )
                .expect("eval at site")
        });
        assert_eq!(rec.active_taxel_count, 4);
        assert!((taxel.depth_channel(&out)[0] - 0.002).abs() < 1.0e-9);
        assert!((taxel.slip_t1_channel(&out).expect("s1")[0] - 0.8).abs() < 1.0e-9);

        // Step contact and read TouchGrid at named MJCF site.
        for _ in 0..30 {
            scene.step_ctrl_default(&[]).expect("step");
        }
        let tg = TouchGridSensor::new(TouchGridDescriptor {
            name: "tip_grid".to_owned(),
            target: TouchGridTarget::Geom(pad_gid as u32),
            n_az: 4,
            n_el: 4,
            fov_az_rad: core::f64::consts::PI,
            fov_el_rad: core::f64::consts::PI * 0.9,
            gamma: 1.0,
            channels: 3,
            deposition: TouchGridDeposition::NearestBin,
            wrench_frame: TouchGridWrenchFrame::SiteFrame,
        })
        .expect("tg");
        let mut tg_out = vec![0.0_f64; tg.output_len()];
        let tg_rec = scene
            .evaluate_touch_grid_at_site("fingertip", &tg, &mut tg_out)
            .expect("tg at site");
        assert!(tg_rec.matched_contact_count >= 1);
        assert!(tg.channel_slice(&tg_out, 0).expect("ch0").iter().sum::<f64>() > 5.0);

        // Unknown site fails closed.
        assert!(
            scene
                .evaluate_touch_grid_at_site("missing_site", &tg, &mut tg_out)
                .is_err()
        );
    }

    #[test]
    fn loaded_scene_extract_forward_snapshot_and_f32_shadow_rollout_parity() {
        use crate::parity::{
            DEFAULT_CONTACT_DIST_TOLERANCE_M, ForwardTolerances, ParityRng, RolloutParityVerdict,
            classify_rollout_parity, compare_forward_stages, float32_shadow_perturbation,
            has_grazing_contact, round_slice_f32,
        };

        let xml = r#"
<mujoco model="parity_arm">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link1" pos="0 0 1.0">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0.2"/>
      <inertial pos="0 0 -0.25" mass="1.5" diaginertia="0.04 0.04 0.04"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03"/>
      <site name="ee" pos="0 0 -0.5" size="0.01"/>
    </body>
  </worldbody>
  <actuator>
    <position name="servo1" joint="j1" kp="40" kv="2" timeconst="0.02" actearly="true"/>
  </actuator>
</mujoco>"#;
        let mut ref_scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("ref scene");
        let mut shadow_scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("shadow scene");

        // Level-1 6-stage snapshot check: non-mutating on both world and actuator activations!
        let act_before = ref_scene.actuator_activations();
        let snap = ref_scene
            .extract_forward_snapshot(0.005, &[0.5])
            .expect("scene parity snapshot");
        assert_eq!(ref_scene.actuator_activations(), act_before);
        assert_eq!(snap.snapshot.site_xpos.len(), 3);
        assert_eq!(snap.snapshot.actuator_length.len(), 1);
        assert_eq!(snap.snapshot.actuator_force.len(), 1);
        assert!(snap.snapshot.actuator_force[0].abs() > 1.0);
        // Comparing against f32-quantized snapshot passes all 6 stages.
        let mut cand = snap.snapshot.clone();
        round_slice_f32(&mut cand.xpos);
        round_slice_f32(&mut cand.site_xpos);
        round_slice_f32(&mut cand.mass);
        round_slice_f32(&mut cand.actuator_force);
        round_slice_f32(&mut cand.qfrc_actuator);
        round_slice_f32(&mut cand.qacc_smooth);
        round_slice_f32(&mut cand.qacc);
        let l1 = compare_forward_stages(
            &snap.snapshot,
            &cand,
            &ForwardTolerances::default(),
            &snap.mass_rounding_bounds,
        );
        assert!(l1.all_passed(), "Level-1 failed at {:?}", l1.first_failing_stage);

        // Level-3 f32 shadow rollout verdict on 10 open-loop steps: shadow baseline vs tiny perturbation!
        let mut rng = ParityRng::new(7);
        let mut qvel_err = Vec::new();
        let mut baseline = Vec::new();
        let mut ambiguous = Vec::new();
        for _ in 0..10 {
            let s = ref_scene
                .extract_forward_snapshot(0.005, &[0.3])
                .expect("step snap");
            let dqfrc = float32_shadow_perturbation(
                1,
                &s.snapshot.mass,
                &s.mass_rounding_bounds.qacc,
                &[],
                &mut rng,
            );
            ambiguous.push(has_grazing_contact(
                &s.contacts,
                DEFAULT_CONTACT_DIST_TOLERANCE_M,
            ));
            ref_scene.step_ctrl(0.005, &[0.3]).expect("ref step");
            let mut shadow_cmd = shadow_scene
                .evaluate_actuators_inner(Some(0.005), &[0.3])
                .expect("shadow act");
            shadow_cmd.command.qfrc_applied[0] += dqfrc[0];
            shadow_scene
                .world
                .step(0.005, &shadow_cmd.command)
                .expect("shadow step");
            shadow_scene.actuator_states = shadow_cmd.next_states;
            let diff = (ref_scene.world.qvel()[0] - shadow_scene.world.qvel()[0]).abs();
            baseline.push(diff);
            // A clean candidate with half the shadow noise classifies as WithinF32Noise.
            qvel_err.push(0.5 * diff);
        }
        assert!(matches!(
            classify_rollout_parity(&qvel_err, &baseline, &ambiguous, 5.0, 1.0e-5),
            RolloutParityVerdict::WithinF32Noise { .. }
        ));
    }

    #[test]
    fn loaded_scene_transition_fd_computes_exact_abcd_and_clamped_boundary_stencils() {
        let xml = r#"
<mujoco model="fd_servo_arm">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <body name="arm" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.5 0.5 0.5"/>
      <geom type="sphere" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <position name="servo" joint="hinge" kp="40" kv="2" timeconst="0.05"
              ctrllimited="true" ctrlrange="-1 1" actlimited="true" actrange="-1 1"
              actearly="true"/>
  </actuator>
  <sensor>
    <jointpos name="s_pos" joint="hinge"/>
    <jointvel name="s_vel" joint="hinge"/>
    <actuatorfrc name="s_frc" actuator="servo"/>
  </sensor>
</mujoco>"#;
        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load fd scene");
        let dt = 0.01_f64;
        let tc = 0.05_f64;
        let kp = 40.0_f64;
        let alpha = (-dt / tc).exp();

        let fd_cfg = TransitionFdConfig {
            eps: 1.0e-6,
            centered: true,
            include_sensors: true,
        };
        let q0 = scene.world.qpos().to_vec();
        let v0 = scene.world.qvel().to_vec();
        let act0 = scene.actuator_activations();

        // 1. Interior point ctrl = 0.0: exact FilterExact activation Jacobian + sensor (C, D)!
        let lin_int = scene.transition_fd(dt, &[0.0], fd_cfg).expect("lin_int");
        assert_eq!(scene.world.qpos(), q0.as_slice());
        assert_eq!(scene.world.qvel(), v0.as_slice());
        assert_eq!(scene.actuator_activations(), act0);
        assert_eq!((lin_int.nx, lin_int.nv, lin_int.na, lin_int.nu, lin_int.ns), (3, 1, 1, 1, 3));
        // da_{k+1}/da_k = exp(-dt/tc), da_{k+1}/du = 1 - exp(-dt/tc)
        assert!(
            (lin_int.a_at(2, 2) - alpha).abs() < 1.0e-7,
            "da/da={} vs {}",
            lin_int.a_at(2, 2),
            alpha
        );
        assert!(
            (lin_int.b_at(2, 0) - (1.0 - alpha)).abs() < 1.0e-7,
            "da/du={} vs {}",
            lin_int.b_at(2, 0),
            1.0 - alpha
        );
        // Sensor D[2, 0] = d(actuatorfrc)/du = kp * (1 - exp(-dt/tc)) because actearly=true!
        let d_frc_du = lin_int.d_at(2, 0).expect("D[2,0]");
        assert!(
            (d_frc_du - kp * (1.0 - alpha)).abs() < 1.0e-5,
            "D[actuatorfrc, u]={d_frc_du} vs {}",
            kp * (1.0 - alpha)
        );
        // Sensor C[0, 0] = d(q_{k+1})/dq_k, C[1, 1] = d(v_{k+1})/dv_k match A!
        assert!((lin_int.c_at(0, 0).expect("C00") - lin_int.a_at(0, 0)).abs() < 1.0e-9);
        assert!((lin_int.c_at(1, 1).expect("C11") - lin_int.a_at(1, 1)).abs() < 1.0e-9);

        // 2. Upper clamping boundary ctrl = 1.0 (ctrlrange=[-1, 1]): automatic 1-sided backward
        //    stencil matches exact interior slope (NOT 0.5 * slope from naive clamped centered FD!).
        let lin_bnd = scene.transition_fd(dt, &[1.0], fd_cfg).expect("lin_bnd");
        assert!(
            (lin_bnd.b_at(2, 0) - (1.0 - alpha)).abs() < 1.0e-6,
            "boundary da/du must stay exact (not halved): got {} vs {}",
            lin_bnd.b_at(2, 0),
            1.0 - alpha
        );
        assert!(
            (lin_bnd.d_at(2, 0).expect("bnd D20") - kp * (1.0 - alpha)).abs() < 1.0e-4,
            "boundary d(actuatorfrc)/du must stay exact, got {}",
            lin_bnd.d_at(2, 0).expect("bnd D20")
        );
    }

    #[test]
    fn mjcf_option_noslip_flags_and_global_contact_override_wire_end_to_end() {
        // 1. <option noslip_iterations="25" noslip_tolerance="1e-10" ls_tolerance="0.02">
        //    plus <flag warmstart="disable"/> activates primalnoslip static stick straight from XML!
        let noslip_xml = r#"
<mujoco model="noslip_opt">
  <option timestep="0.004" gravity="0 0 -9.81" solver="Newton" cone="elliptic"
          noslip_iterations="25" noslip_tolerance="1e-10" ls_tolerance="0.02">
    <flag warmstart="disable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <body name="block" pos="0 0 0.1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1.0" friction="0.8 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc_ns = LoadedRoboticsScene::from_mjcf_str(
            noslip_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("noslip scene");
        assert!(!sc_ns.world.config().enable_primal_warmstart);
        match sc_ns.world.config().solver_lane {
            RoboticsSolverLane::PrimalCoupledCones { solver, .. } => {
                assert!(solver.enable_primal_noslip);
                assert_eq!(solver.noslip_iterations, 25);
                assert!((solver.noslip_tolerance - 1.0e-10).abs() < 1.0e-18);
                assert!((solver.ls_tolerance - 0.02).abs() < 1.0e-15);
            }
            other => panic!("expected PrimalCoupledCones, got {other:?}"),
        }
        // Apply sub-threshold tangential pull (3.0 N < mu*mg = 7.85 N): primalnoslip holds zero drift!
        let mut cmd = WorldCommand::zero(6);
        cmd.qfrc_applied[0] = 3.0;
        for _ in 0..40 {
            sc_ns.world.step(0.004, &cmd).expect("noslip step");
        }
        assert!(
            sc_ns.world.qpos()[0].abs() < 1.0e-4,
            "MJCF noslip_iterations must hold static stick, got x={}",
            sc_ns.world.qpos()[0]
        );

        // 2. <option o_margin="0.02" o_friction="0.05 0.05 0.001 0.0001 0.0001"><flag override="enable"/></option>
        //    overrides per-geom friction="0.9" down to 0.05 (so 3.0 N slides!) and engages contact at z=0.115!
        let ov_xml = r#"
<mujoco model="override_opt">
  <option timestep="0.004" gravity="0 0 -9.81"
          o_margin="0.02" o_friction="0.05 0.05 0.001 0.0001 0.0001">
    <flag override="enable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.9 0.005 0.0001"/>
    <body name="block" pos="0 0 0.115">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1.0" friction="0.9 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc_ov = LoadedRoboticsScene::from_mjcf_str(
            ov_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("override scene");
        for _ in 0..50 {
            sc_ov.world.step(0.004, &cmd).expect("override step");
        }
        assert!(
            !sc_ov.world.last_contacts().is_empty(),
            "o_margin=0.02 override must engage contact on hovering box"
        );
        assert!(
            sc_ov.world.qvel()[0] > 0.3,
            "o_friction=0.05 override must allow 3 N pull to slide, got vx={}",
            sc_ov.world.qvel()[0]
        );

        // 3. <flag gravity="disable" contact="disable"/> disables gravity & collision cleanly!
        let nograv_xml = r#"
<mujoco model="nograv_nocontact">
  <option timestep="0.004" gravity="0 0 -9.81">
    <flag gravity="disable" contact="disable"/>
  </option>
  <worldbody>
    <geom type="plane" size="5 5 0.1"/>
    <body name="block" pos="0 0 0.05">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc_ng = LoadedRoboticsScene::from_mjcf_str(
            nograv_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("nograv scene");
        assert_eq!(sc_ng.world.config().gravity_world, [0.0, 0.0, 0.0]);
        let z0 = sc_ng.world.qpos()[2];
        let rep = sc_ng.step_ctrl_default(&[]).expect("step nograv");
        assert_eq!(rep.contact_count, 0);
        assert!((sc_ng.world.qpos()[2] - z0).abs() < 1.0e-12);
        assert!(sc_ng.world.qvel()[2].abs() < 1.0e-12);
    }

    #[test]
    fn mjcf_actuatorgravcomp_routes_gravcomp_between_qfrc_actuator_and_qfrc_passive() {
        let make_xml = |act_gc: &str| {
            format!(
                r#"
<mujoco model="gravcomp_routing">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="arm" pos="0 0 0" gravcomp="1.0">
      <joint name="shoulder" type="hinge" axis="0 1 0" actuatorgravcomp="{act_gc}"/>
      <inertial pos="0.5 0 0" mass="2.0" diaginertia="0.05 0.05 0.05"/>
    </body>
  </worldbody>
  <sensor>
    <jointactuatorfrc name="jaf" joint="shoulder"/>
  </sensor>
</mujoco>"#
            )
        };
        let expected_tau = -2.0 * 9.81 * 0.5;

        // 1. actuatorgravcomp="true": torque routes into qfrc_actuator & <jointactuatorfrc>, NOT qfrc_passive!
        let mut sc_act = LoadedRoboticsScene::from_mjcf_str(
            &make_xml("true"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load act_gravcomp=true");
        let snap_act = sc_act
            .extract_forward_snapshot(0.004, &[])
            .expect("snapshot act_gravcomp=true");
        assert!(
            (snap_act.snapshot.qfrc_actuator[0] - expected_tau).abs() < 1.0e-9,
            "qfrc_actuator[0] must carry gravcomp {expected_tau}, got {}",
            snap_act.snapshot.qfrc_actuator[0]
        );
        assert!(
            snap_act.snapshot.qfrc_passive[0].abs() < 1.0e-12,
            "qfrc_passive[0] must be 0 when actuatorgravcomp=true, got {}",
            snap_act.snapshot.qfrc_passive[0]
        );
        for _ in 0..10 {
            sc_act.step_ctrl_default(&[]).expect("step act_gravcomp=true");
        }
        assert!(sc_act.world.qpos()[0].abs() < 1.0e-11);
        assert!(sc_act.world.qvel()[0].abs() < 1.0e-11);
        let mut s_act = [0.0_f64; 1];
        sc_act.evaluate_sensors(&mut s_act).expect("eval sensor act");
        assert!(
            (s_act[0] - expected_tau).abs() < 1.0e-9,
            "<jointactuatorfrc> must report gravcomp torque {expected_tau}, got {}",
            s_act[0]
        );

        // 2. actuatorgravcomp="false": torque routes into qfrc_passive, NOT qfrc_actuator!
        let mut sc_pas = LoadedRoboticsScene::from_mjcf_str(
            &make_xml("false"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load act_gravcomp=false");
        let snap_pas = sc_pas
            .extract_forward_snapshot(0.004, &[])
            .expect("snapshot act_gravcomp=false");
        assert!(
            snap_pas.snapshot.qfrc_actuator[0].abs() < 1.0e-12,
            "qfrc_actuator[0] must be 0 when actuatorgravcomp=false, got {}",
            snap_pas.snapshot.qfrc_actuator[0]
        );
        assert!(
            (snap_pas.snapshot.qfrc_passive[0] - expected_tau).abs() < 1.0e-9,
            "qfrc_passive[0] must carry gravcomp {expected_tau}, got {}",
            snap_pas.snapshot.qfrc_passive[0]
        );
        for _ in 0..10 {
            sc_pas
                .step_ctrl_default(&[])
                .expect("step act_gravcomp=false");
        }
        assert!(sc_pas.world.qpos()[0].abs() < 1.0e-11);
        let mut s_pas = [0.0_f64; 1];
        sc_pas.evaluate_sensors(&mut s_pas).expect("eval sensor pas");
        assert!(
            s_pas[0].abs() < 1.0e-12,
            "<jointactuatorfrc> must be 0 when actuatorgravcomp=false, got {}",
            s_pas[0]
        );
    }

    #[test]
    fn mjcf_full_dcmotor_nominal_thermal_saturation_cogging_lugre_pid_and_damping_end_to_end() {
        // Motor 0: datasheet `nominal="24 6 120"` + `inductance="0 0.01"` + `thermal="2.0 5.0 0 0.004 20 25"`
        //          + `saturation="0 2.0 500"` + `cogging="0.35 4 1.5707963267948966"` + `lugre="40 0.5 0.1 0.15 0.05"`
        //          + `damping="0.02"` (direct voltage mode).
        //   Verify:
        //   - nominal derives K and R0 cleanly (with B=0.02 viscous correction);
        //   - electromagnetic torque saturates at K*i_max while cogging (+0.35 N*m at q=0) survives post-clamp!
        //   - Joule heating raises winding temperature T > t_amb_k (298.15 K) and boosts R(T)!
        // Motor 1: `motorconst="0.4 0.9"` (K = sqrt(0.36) = 0.6) + `input="pos"`
        //          + `controller="12 4 1.5 5.0 0.5 24"` + `inductance="0.006"` + `actearly="true"`.
        //   Verify:
        //   - on-board TorquePid + slewmax + integral tracks target angle `0.4 rad` accurately!
        //   - 0-ULP checkpoint/restore and `transition_fd` work cleanly across all 6 activation slots!
        let xml = r#"
<mujoco model="full_dcmotor_suite">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 0"/>
  <worldbody>
    <body name="rotor0" pos="0 0 0">
      <joint name="j0" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
    </body>
    <body name="rotor1" pos="1 0 0">
      <joint name="j1" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
    </body>
  </worldbody>
  <actuator>
    <dcmotor name="dc_full" joint="j0"
             nominal="24 6 120"
             inductance="0 0.01"
             thermal="2.0 5.0 0 0.004 20 25"
             saturation="0 2.0 500"
             cogging="0.35 4 1.5707963267948966"
             lugre="40 0.5 0.1 0.15 0.05"
             damping="0.02"
             actearly="true"/>
    <dcmotor name="dc_pid" joint="j1"
             resistance="1.2"
             motorconst="0.4 0.9"
             inductance="0.006"
             input="pos"
             controller="12 4 1.5 5.0 0.5 24"
             actearly="true"/>
  </actuator>
  <sensor>
    <actuatorfrc name="f0" actuator="dc_full"/>
    <actuatorfrc name="f1" actuator="dc_pid"/>
  </sensor>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load full dcmotor scene");
        // dc_full slots: [temperature, bristle, current] (3)
        // dc_pid  slots: [slew, integral, current] (3) -> total act_dim = 6.
        assert_eq!(scene.act_dim(), 6);
        let init_acts = scene.actuator_activations();
        assert!(
            (init_acts[0] - 298.15).abs() < 1.0e-12,
            "initial winding temp must be 25 C = 298.15 K, got {}",
            init_acts[0]
        );

        // Step 1 with V=0 on dc_full: electromagnetic torque is 0, yet post-clamp cogging (+0.35 N*m at q=0, phase=pi/2) acts!
        scene.step_ctrl_default(&[0.0, 0.0]).expect("step 0V");
        let mut s_frc = [0.0_f64; 2];
        scene.evaluate_sensors(&mut s_frc).expect("eval sensors 0V");
        assert!(
            (s_frc[0] - 0.35).abs() < 0.02,
            "post-clamp cogging torque must act at 0 V, got {}",
            s_frc[0]
        );

        // Reset and drive dc_full at high voltage (24 V -> hits current/torque saturation + heats winding)
        // and command dc_pid to position setpoint 0.4 rad.
        scene.reset_to_neutral().expect("reset");
        let cp0 = scene.checkpoint_full();
        for _ in 0..120 {
            scene.step_ctrl_default(&[24.0, 0.4]).expect("step driven");
        }
        let acts_end = scene.actuator_activations();
        // Thermal self-heating must raise winding temperature strictly above 298.15 K.
        assert!(
            acts_end[0] > 298.16,
            "Joule heating must warm winding above 298.15 K, got {}",
            acts_end[0]
        );
        // LuGre bristle slot must be nonzero and bounded.
        assert!(acts_end[1].abs() > 1.0e-5, "LuGre bristle must deflect: {}", acts_end[1]);
        // PID motor must converge close to target 0.4 rad.
        let q1 = scene.world.qpos()[1];
        assert!(
            (q1 - 0.4).abs() < 0.06,
            "on-board TorquePid dcmotor must track 0.4 rad, got q1={q1}"
        );
        // Slew limiter converged to 0.4 rad.
        assert!((acts_end[3] - 0.4).abs() < 1.0e-9, "slew slot={}", acts_end[3]);

        // 0-ULP checkpoint/restore replay.
        let q_snap = scene.world.qpos().to_vec();
        let act_snap = scene.actuator_activations();
        scene.restore_full(&cp0).expect("restore");
        for _ in 0..120 {
            scene.step_ctrl_default(&[24.0, 0.4]).expect("replay");
        }
        for (a, b) in scene.world.qpos().iter().zip(q_snap.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in scene.actuator_activations().iter().zip(act_snap.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // transition_fd works cleanly across the 6-slot stateful dcmotor scene (nx = 2*2 + 6 = 10, ns = 2).
        // At 12 V right after 24 V steady-state, delta_i hits -di_dt_max * dt so d(i_next)/dV == 0;
        // from rest at unsaturated 1.0 V, both d(i_next)/dV and d(actuatorfrc)/dV are strictly positive!
        let lin_sat = scene
            .transition_fd(
                0.004,
                &[12.0, 0.4],
                TransitionFdConfig {
                    include_sensors: true,
                    ..TransitionFdConfig::default()
                },
            )
            .expect("transition_fd saturated on 6-slot dcmotor scene");
        assert_eq!((lin_sat.nx, lin_sat.nu, lin_sat.ns), (10, 2, 2));
        assert!(lin_sat.a.iter().chain(&lin_sat.b).all(|v| v.is_finite()));
        assert!(lin_sat.c.as_ref().expect("C").iter().all(|v| v.is_finite()));
        assert!(lin_sat.d.as_ref().expect("D").iter().all(|v| v.is_finite()));
        assert!(
            lin_sat.b_at(4 + 2, 0).abs() < 1.0e-12,
            "di_dt_max clamp at 24->12 V step must zero d(i_next)/dV, got {}",
            lin_sat.b_at(6, 0)
        );

        scene.reset_to_neutral().expect("reset for unsaturated FD");
        let lin = scene
            .transition_fd(
                0.004,
                &[1.0, 0.2],
                TransitionFdConfig {
                    include_sensors: true,
                    ..TransitionFdConfig::default()
                },
            )
            .expect("transition_fd unsaturated on 6-slot dcmotor scene");
        assert_eq!((lin.nx, lin.nu, lin.ns), (10, 2, 2));
        assert!(lin.a.iter().chain(&lin.b).all(|v| v.is_finite()));
        assert!(
            lin.b_at(4 + 2, 0) > 0.0,
            "unsaturated d(i_next)/d(V) must be positive, got {}",
            lin.b_at(6, 0)
        );
        assert!(
            lin.d_at(0, 0).expect("D[0,0]") > 0.0,
            "unsaturated actearly d(actuatorfrc)/d(V) must be positive, got {}",
            lin.d_at(0, 0).expect("D[0,0]")
        );
    }

    #[test]
    fn loaded_robotics_scene_check_fwdinv_closes_algebraically_and_is_non_mutating() {
        let xml = r#"
<mujoco model="fwdinv_scene">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 -9.81" tolerance="1e-13"/>
  <worldbody>
    <geom name="belt" type="plane" size="5 5 0.1" surfacevel="0.4 0 0"/>
    <body name="crate" pos="0 0 0.096">
      <freejoint/>
      <geom name="crate_box" type="box" size="0.1 0.1 0.1" mass="1.2" friction="0.7 0.005 0.0001"/>
    </body>
    <body name="arm" pos="1 0 0.5" gravcomp="1.0">
      <joint name="j0" type="hinge" axis="0 1 0" stiffness="8" damping="0.6" frictionloss="0.3" actuatorgravcomp="true"/>
      <inertial pos="0.3 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03"/>
    </body>
  </worldbody>
  <actuator>
    <position name="p0" joint="j0" kp="15" kv="1.0" timeconst="0.05"/>
    <adhesion name="adh" body="crate" gain="5.0" ctrlrange="0 1"/>
  </actuator>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load fwdinv scene");
        // Advance a few steps so crate is in dynamic contact with adhesion and actuator is active.
        for _ in 0..5 {
            scene.step_ctrl_default(&[0.5, 0.4]).expect("step");
        }
        let q_before = scene.world.qpos().to_vec();
        let v_before = scene.world.qvel().to_vec();
        let act_before = scene.actuator_activations();
        let adh_before = scene.world.geom_adhesion(1);

        let audit = scene
            .check_fwdinv(0.004, &[0.5, 0.8], 1.0e-9)
            .expect("scene check_fwdinv");
        assert!(
            audit.receipt.passed,
            "scene fwdinv failed: linf_abs_err={} max_dof={}",
            audit.receipt.linf_abs_err,
            audit.receipt.max_dof_index
        );
        assert!(audit.inverse.active_constraints >= 2);
        // Strictly non-mutating across world state, actuator states, and geom adhesion!
        assert_eq!(scene.world.qpos(), q_before.as_slice());
        assert_eq!(scene.world.qvel(), v_before.as_slice());
        assert_eq!(scene.actuator_activations(), act_before);
        assert_eq!(scene.world.geom_adhesion(1), adh_before);
    }

    #[test]
    fn mjcf_option_fluid_and_visual_ellipsoid_wing_wire_end_to_end() {
        // Glider wing pitched at 15 deg flying into +x wind (density=1.225, wind="12 0 0"):
        // - Visual-only aerodynamic wing (`contype="0" conaffinity="0" fluidshape="ellipsoid"`)
        //   still registers as an EllipsoidFluidGeom without adding spurious collision shapes!
        // - Kutta-Joukowski lift generates vertical aerodynamic force (`qfrc_fluid[2] != 0`)
        //   and drag slows/pushes the glider downwind, closing `check_fwdinv` to <= 1e-11!
        let xml = r#"
<mujoco model="aerodynamic_glider">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 0" density="1.225" viscosity="1.81e-5" wind="-12 0 0"/>
  <worldbody>
    <body name="wing" pos="0 0 2">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.02 0.02 0.02"/>
      <geom name="airfoil" type="box" size="0.15 0.60 0.01" euler="0 -0.26 0"
            contype="0" conaffinity="0" fluidshape="ellipsoid" fluidcoef="0.5 0.25 1.5 1.0 1.0"/>
    </body>
    <body name="probe" pos="3 0 2">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="hull" type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load aerodynamic glider");
        assert_eq!(scene.world.fluid_medium().density_kg_m3, 1.225);
        assert_eq!(scene.world.fluid_medium().wind_world_m_s.x, -12.0);
        assert_eq!(
            scene.world.ellipsoid_fluid_geoms().len(),
            1,
            "visual-only fluidshape=ellipsoid wing must register cleanly"
        );
        assert_eq!(scene.load_receipt.skipped_visual_geoms, 1);
        assert_eq!(scene.load_receipt.registered_geoms, 1);

        for _ in 0..10 {
            scene.step_ctrl_default(&[]).expect("step glider");
        }
        let rec = scene.world.last_fluid_receipt();
        assert_eq!(rec.ellipsoid_geoms_evaluated, 1);
        assert_eq!(rec.inertia_box_links_evaluated, 1);
        // Wind along -x pushes both bodies toward -x; pitched airfoil generates positive +z lift!
        assert!(
            scene.world.qvel()[0] < -0.1,
            "airfoil drag must accelerate downwind (-x), got vx={}",
            scene.world.qvel()[0]
        );
        assert!(
            scene.world.qvel()[2] > 0.1,
            "pitched airfoil must generate upward (+z) Kutta-Joukowski lift, got vz={}",
            scene.world.qvel()[2]
        );
        assert!(
            scene.world.qvel()[6] < -0.1,
            "inertia-box fallback sphere must experience wind drag along -x, got vx={}",
            scene.world.qvel()[6]
        );

        let audit = scene
            .check_fwdinv(0.004, &[], 1.0e-11)
            .expect("glider check_fwdinv");
        assert!(
            audit.receipt.passed,
            "aerodynamic scene fwdinv failed: err={}",
            audit.receipt.linf_abs_err
        );
    }

    #[test]
    fn i5_loaded_scene_step1_step2_ctrl_and_hook_match_step_ctrl_bit_for_bit() {
        let xml = r#"
<mujoco model="split_ctrl_arm">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="arm" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.2"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="1.0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="pos_act" joint="hinge" kp="30.0" kv="3.0"/>
  </actuator>
</mujoco>"#;
        let mut s_mono = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("mono scene");
        let mut s_split = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("split scene");
        let mut s_hook = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("hook scene");

        for step in 0..12 {
            let target = 0.35 * ((step as f64) * 0.2).sin();
            let _ = s_mono.step_ctrl_default(&[target]).expect("mono");
            let prep = s_split.step1(0.004).expect("split step1");
            assert_eq!(prep.link_poses.len(), 1);
            let _ = s_split.step2_ctrl(&[target], &[]).expect("split step2");
            let _ = s_hook
                .step_with_ctrl_hook(0.004, |_world, p| {
                    assert_eq!(p.link_poses.len(), 1);
                    Ok(vec![target])
                })
                .expect("hook step");

            assert_eq!(
                s_mono.world.qpos()[0].to_bits(),
                s_split.world.qpos()[0].to_bits()
            );
            assert_eq!(
                s_mono.world.qvel()[0].to_bits(),
                s_split.world.qvel()[0].to_bits()
            );
            assert_eq!(
                s_mono.world.qpos()[0].to_bits(),
                s_hook.world.qpos()[0].to_bits()
            );
            assert_eq!(
                s_mono.world.qvel()[0].to_bits(),
                s_hook.world.qvel()[0].to_bits()
            );
        }
    }

    #[test]
    fn mjcf_per_constraint_solref_solimp_margin_and_disable_flags_wire_end_to_end() {
        // 1. Per-equality `solref` on `<weld>` produces measurably different sag under gravity
        //    (soft timeconst=0.15s sags far more than stiff timeconst=0.008s), and `o_solref`
        //    without `<flag override="enable"/>` must NOT leak into equalities or joints!
        let make_weld_xml = |solref: &str| {
            format!(
                r#"
<mujoco model="weld_imp">
  <option timestep="0.004" gravity="0 0 -9.81" o_solref="0.5 1.0"/>
  <worldbody>
    <body name="box" pos="0 0 1">
      <freejoint/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <equality>
    <weld body1="box" solref="{solref}" solimp="0.9 0.95 0.001 0.5 2"/>
  </equality>
</mujoco>"#
            )
        };
        let mut s_stiff = LoadedRoboticsScene::from_mjcf_str(
            &make_weld_xml("0.008 1.0"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("stiff weld");
        let mut s_soft = LoadedRoboticsScene::from_mjcf_str(
            &make_weld_xml("0.15 1.0"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("soft weld");
        for _ in 0..80 {
            s_stiff.step_ctrl_default(&[]).expect("stiff step");
            s_soft.step_ctrl_default(&[]).expect("soft step");
        }
        let sag_stiff = s_stiff.world.qpos()[2].abs();
        let sag_soft = s_soft.world.qpos()[2].abs();
        assert!(
            sag_soft > sag_stiff * 5.0 && sag_stiff < 0.005,
            "per-equality solref must differentiate soft ({sag_soft}) vs stiff ({sag_stiff}) weld sag"
        );
        assert!(
            s_soft
                .check_fwdinv(0.004, &[], 1.0e-11)
                .expect("soft weld fwdinv")
                .receipt
                .passed
        );

        // 2. Per-joint `margin` + `solreflimit` + per-tendon `margin` + `solreflimit` + `solreffriction`:
        //    a slider with range="0 1" and margin="0.2" engages its upper limit early at q > 0.8
        //    and pushes smoothly toward 0.8 without waiting for q = 1.0!
        let jlim_xml = r#"
<mujoco model="joint_tendon_imp">
  <option timestep="0.004" gravity="0 0 0"/>
  <worldbody>
    <body name="slider" pos="0 0 0">
      <joint name="s" type="slide" axis="1 0 0" limited="true" range="0 1"
             margin="0.2" solreflimit="0.02 1.0" solimplimit="0.9 0.95 0.01 0.5 2"
             frictionloss="0.5" solreffriction="0.01 1.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t" limited="true" range="0 0.9" margin="0.15"
           solreflimit="0.02 1.0" solimplimit="0.9 0.95 0.01 0.5 2"
           frictionloss="0.2" solreffriction="0.01 1.0" solimpfriction="0.9 0.95 0.001 0.5 2">
      <joint joint="s" coef="1.0"/>
    </fixed>
  </tendon>
  <keyframe>
    <key name="init" qpos="0.88" qvel="0.0"/>
  </keyframe>
</mujoco>"#;
        let mut s_lim = LoadedRoboticsScene::from_mjcf_str(
            jlim_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions {
                initial_keyframe: Some("init".to_owned()),
                ..RoboticsImportOptions::default()
            },
        )
        .expect("joint/tendon margin scene");
        for _ in 0..30 {
            s_lim.step_ctrl_default(&[]).expect("margin step");
        }
        assert!(
            s_lim.world.qpos()[0] < 0.84,
            "joint (margin=0.2 -> 0.8) & tendon (margin=0.15 -> 0.75) limits must push slider back from 0.88, got {}",
            s_lim.world.qpos()[0]
        );
        assert!(
            s_lim
                .check_fwdinv(0.004, &[], 1.0e-11)
                .expect("margin fwdinv")
                .receipt
                .passed
        );

        // 3. `<flag limit="disable" equality="disable" frictionloss="disable"
        //           spring="disable" damper="disable" actuation="disable"/>` cleanly disables
        //    every subsystem while keeping `check_fwdinv` exact!
        let disabled_xml = r#"
<mujoco model="all_flags_disabled">
  <option timestep="0.004" gravity="0 0 0">
    <flag limit="disable" equality="disable" frictionloss="disable"
          spring="disable" damper="disable" actuation="disable"/>
  </option>
  <worldbody>
    <body name="b" pos="0 0 0">
      <joint name="j" type="slide" axis="1 0 0" limited="true" range="-0.1 0.1"
             stiffness="50.0" damping="10.0" frictionloss="20.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <equality>
    <joint joint1="j" polycoef="0 0 0 0 0"/>
  </equality>
  <actuator>
    <motor name="m" joint="j" gear="50"/>
  </actuator>
  <keyframe>
    <key name="init" qpos="0.05" qvel="1.0"/>
  </keyframe>
</mujoco>"#;
        let mut s_dis = LoadedRoboticsScene::from_mjcf_str(
            disabled_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions {
                initial_keyframe: Some("init".to_owned()),
                ..RoboticsImportOptions::default()
            },
        )
        .expect("disabled flags scene");
        for _ in 0..50 {
            s_dis.step_ctrl_default(&[1.0]).expect("free coast step");
        }
        // With all flags disabled and gravity=0, velocity must remain constant 1.0 m/s
        // and position must freely pass the disabled range upper limit 0.1 to 0.05 + 0.2 = 0.25!
        assert!(
            (s_dis.world.qvel()[0] - 1.0).abs() < 1.0e-12,
            "disabled flags must allow unperturbed coasting v=1.0, got {}",
            s_dis.world.qvel()[0]
        );
        assert!(
            (s_dis.world.qpos()[0] - 0.25).abs() < 1.0e-12,
            "disabled limit must let slider cross 0.1 to 0.25, got {}",
            s_dis.world.qpos()[0]
        );
        assert!(
            s_dis
                .check_fwdinv(0.004, &[1.0], 1.0e-11)
                .expect("disabled fwdinv")
                .receipt
                .passed
        );
    }

    #[test]
    fn mjcf_smooth_vel_jacobian_matches_fd_for_position_damper_dcmotor_and_wing() {
        let xml = r#"
<mujoco model="smooth_vel_scene">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.004" gravity="0 0 -9.81" density="1.225" viscosity="1.81e-5" wind="4 -2 0"/>
  <worldbody>
    <body name="link1" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0.3" dampingpoly="0.1 0.02"/>
      <inertial pos="0 0 -0.2" mass="1.2" diaginertia="0.04 0.04 0.01"/>
      <geom type="box" size="0.04 0.25 0.01" contype="0" conaffinity="0"
            fluidshape="ellipsoid" fluidcoef="0.5 0.25 1.5 1.0 1.0"/>
      <body name="link2" pos="0 0 -0.4">
        <joint name="j2" type="hinge" axis="0 1 0" damping="0.2"/>
        <inertial pos="0 0 -0.15" mass="0.8" diaginertia="0.02 0.02 0.01"/>
        <geom type="sphere" size="0.04" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t1" damping="1.4">
      <joint joint="j1" coef="1.0"/>
      <joint joint="j2" coef="-0.5"/>
    </fixed>
  </tendon>
  <actuator>
    <position name="a_pos" joint="j1" kp="25" kv="2.5"/>
    <damper name="a_damp" joint="j2" kv="4.0" ctrlrange="0 2"/>
    <dcmotor name="a_dc" joint="j2" nominal="24 5 40" damping="0.05 0.02 0.01"
             input="voltage"/>
  </actuator>
  <keyframe>
    <key name="moving" qpos="0.35 -0.45" qvel="1.4 -0.8"/>
  </keyframe>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions {
                initial_keyframe: Some("moving".to_owned()),
                ..RoboticsImportOptions::default()
            },
        )
        .expect("load smooth_vel_scene");
        let ctrl = [0.5, 0.75, 6.0];
        let q_before = scene.world.qpos().to_vec();
        let v_before = scene.world.qvel().to_vec();
        let act_before = scene.actuator_activations();

        let jac = scene
            .smooth_vel_jacobian(0.004, &ctrl, SmoothVelJacobianConfig::default())
            .expect("scene smooth_vel_jacobian");
        assert_eq!(jac.nv, 2);
        assert_eq!(scene.world.qpos(), q_before.as_slice());
        assert_eq!(scene.world.qvel(), v_before.as_slice());
        assert_eq!(scene.actuator_activations(), act_before);

        // Verify all 2 x 2 analytical entries match central FD of `qfrc_smooth` wrt `qvel`!
        let eps = 1.0e-6;
        let cp = scene.checkpoint_full();
        let mut max_err = 0.0_f64;
        for col in 0..2 {
            let mut vp = v_before.clone();
            vp[col] += eps;
            scene.world.set_qpos_qvel_in_place_for_fd(&q_before, &vp);
            let sp = scene
                .extract_forward_snapshot(0.004, &ctrl)
                .expect("snap +")
                .snapshot
                .qfrc_smooth;

            let mut vm = v_before.clone();
            vm[col] -= eps;
            scene.world.set_qpos_qvel_in_place_for_fd(&q_before, &vm);
            let sm = scene
                .extract_forward_snapshot(0.004, &ctrl)
                .expect("snap -")
                .snapshot
                .qfrc_smooth;

            for row in 0..2 {
                let fd = (sp[row] - sm[row]) / (2.0 * eps);
                let ana = jac.at(row, col).expect("in bounds");
                let err = (ana - fd).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        scene.restore_full(&cp).expect("restore_full");
        assert!(
            max_err < 1.0e-5,
            "scene analytical smooth_vel_jacobian must match central FD (position + damper + dcmotor + tendon + wing + bias), max_err={max_err}"
        );
    }

    #[test]
    fn mjcf_tendon_and_actuator_armature_wire_inertia_coriolis_mass_snapshot_and_fwdinv() {
        // Two independent slide bodies (cross-tree!) coupled by:
        // 1) a fixed tendon with direct `armature="1.0"` AND a tendon motor with
        //    `gear="2"` and `armature="0.5"` -> total tendon armature = 1.0 + 0.5 * 4 = 3.0!
        //    J_fixed = [1.0, -0.5] -> adds 3.0 * [[1.0, -0.5], [-0.5, 0.25]] to M!
        // 2) a spatial tendon from world site (0, 1, 0) to a moving hinge body site,
        //    with `armature="0.8"` -> nonzero Jdot_t * qvel Coriolis bias in `qfrc_bias`!
        let xml = r#"<mujoco model="tendon_armature_e2e">
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <site name="w_anchor" pos="0 1 0"/>
    <body name="b0" pos="0 0 0">
      <joint name="s0" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.1 0.1 0.1"/>
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
    <body name="b1" pos="0 0 0">
      <joint name="s1" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="3.0" diaginertia="0.1 0.1 0.1"/>
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
    <body name="arm" pos="0 0 0">
      <joint name="h0" type="hinge" axis="0 0 1"/>
      <inertial pos="0.5 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <site name="arm_tip" pos="1 0 0"/>
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t_cross" armature="1.0">
      <joint joint="s0" coef="1.0"/>
      <joint joint="s1" coef="-0.5"/>
    </fixed>
    <spatial name="t_spatial" armature="0.8">
      <site site="w_anchor"/>
      <site site="arm_tip"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="m_cross" tendon="t_cross" gear="2.0" armature="0.5"/>
  </actuator>
  <keyframe>
    <key name="spin" qpos="0 0 0.25" qvel="0 0 1.5"/>
  </keyframe>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions {
                initial_keyframe: Some("spin".to_owned()),
                ..RoboticsImportOptions::default()
            },
        )
        .expect("load tendon armature scene");

        // ctrl = [3.0] on gear=2.0 tendon actuator -> tendon force = 6.0 ->
        // qfrc_act = [6.0 * 1.0, 6.0 * (-0.5), 0.0] = [6.0, -3.0, 0.0].
        // Total cross-tree M[0..2, 0..2] = [[2 + 3*1, 3*(-0.5)], [3*(-0.5), 3 + 3*0.25]]
        //                                = [[5.0, -1.5], [-1.5, 3.75]].
        let ctrl = [3.0];
        let snap = scene
            .extract_forward_snapshot(0.01, &ctrl)
            .expect("snapshot with tendon armature");
        let nv = 3usize;
        let m = &snap.snapshot.mass;
        assert!((m[0 * nv + 0] - 5.0).abs() <= 1.0e-12, "M[0,0]={}", m[0]);
        assert!((m[0 * nv + 1] - (-1.5)).abs() <= 1.0e-12, "M[0,1]={}", m[1]);
        assert!((m[1 * nv + 0] - (-1.5)).abs() <= 1.0e-12, "M[1,0]={}", m[nv]);
        assert!(
            (m[1 * nv + 1] - 3.75).abs() <= 1.0e-12,
            "M[1,1]={}",
            m[nv + 1]
        );
        // Spatial tendon on moving hinge link has nonzero Coriolis bias in qfrc_bias[2]!
        assert!(
            snap.snapshot.qfrc_bias[2].abs() > 1.0e-3,
            "spatial tendon armature must contribute nonzero Coriolis bias, got {}",
            snap.snapshot.qfrc_bias[2]
        );
        // Verify M * qacc_smooth == qfrc_smooth to machine precision!
        for r in 0..nv {
            let mut ma = 0.0;
            for c in 0..nv {
                ma += m[r * nv + c] * snap.snapshot.qacc_smooth[c];
            }
            assert!(
                (ma - snap.snapshot.qfrc_smooth[r]).abs() <= 1.0e-12,
                "M*qacc_smooth[{r}] = {ma} != qfrc_smooth = {}",
                snap.snapshot.qfrc_smooth[r]
            );
        }
        // Check analytic acceleration on the 2x2 cross-tree block:
        // [[5.0, -1.5], [-1.5, 3.75]] * [a0, a1] = [6.0, -3.0]
        // det = 18.75 - 2.25 = 16.5; a0 = (3.75*6 + 1.5*(-3))/16.5 = 18/16.5;
        // a1 = (1.5*6 + 5*(-3))/16.5 = -6/16.5.
        let exp_a0 = 18.0 / 16.5;
        let exp_a1 = -6.0 / 16.5;
        assert!(
            (snap.snapshot.qacc[0] - exp_a0).abs() <= 1.0e-12,
            "qacc[0]={} != {exp_a0}",
            snap.snapshot.qacc[0]
        );
        assert!(
            (snap.snapshot.qacc[1] - exp_a1).abs() <= 1.0e-12,
            "qacc[1]={} != {exp_a1}",
            snap.snapshot.qacc[1]
        );
        // Exact fwdinv round-trip!
        let audit = scene
            .check_fwdinv(0.01, &ctrl, 1.0e-11)
            .expect("check_fwdinv with cross-tree + spatial tendon armature");
        assert!(
            audit.receipt.passed,
            "fwdinv failed: linf_abs={}",
            audit.receipt.linf_abs_err
        );
    }

    #[test]
    fn mjcf_high_gain_position_damper_and_dcmotor_stabilized_implicitly_and_close_fwdinv() {
        // Light wrist link (I = 0.005 kg*m^2) with very stiff PD position servo
        // (kp = 2000, kv = 100) stepped at large dt = 0.02 s:
        // explicit stability ratios h*kv/I = 400 >> 2 and h^2*kp/I = 160 >> 4 would blow up
        // catastrophically under explicit actuation, whereas folding `ActuatorSpec::eval_derivatives`
        // into `WorldCommand::{act_stiffness, act_damping}` converges smoothly to q_des = 0.5 rad
        // and closes `check_fwdinv` to machine precision!
        let xml = r#"
<mujoco model="stiff_implicit_servo">
  <compiler angle="radian"/>
  <option timestep="0.02" gravity="0 0 0"/>
  <worldbody>
    <body name="wrist" pos="0 0 0">
      <joint name="j0" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="0.2" diaginertia="0.005 0.005 0.005"/>
      <geom type="sphere" size="0.03"/>
    </body>
    <body name="wheel" pos="0.5 0 0">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="0.2" diaginertia="0.005 0.005 0.005"/>
      <geom type="sphere" size="0.03"/>
    </body>
  </worldbody>
  <actuator>
    <position name="stiff_servo" joint="j0" kp="2000" kv="100" forcelimited="true" forcerange="-5000 5000"/>
    <damper name="stiff_damper" joint="j1" kv="80"/>
  </actuator>
</mujoco>
"#;
        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load");
        scene
            .world
            .set_qpos_qvel_in_place_for_fd(&[0.0, 0.0], &[0.0, 10.0]);

        // Verify evaluated command populates exact implicit gains with zero force double-counting.
        let ev = scene
            .evaluate_actuators_inner(Some(0.02), &[0.5, 1.0])
            .expect("eval");
        assert!((ev.command.act_stiffness[0] - 2000.0).abs() < 1.0e-9);
        assert!((ev.command.act_damping[0] - 100.0).abs() < 1.0e-9);
        assert!((ev.command.act_damping[1] - 80.0).abs() < 1.0e-9);
        let qfrc_act_1 = ev.command.qfrc_act_other[1] - ev.command.act_damping[1] * 10.0;
        assert!(
            (qfrc_act_1 - (-800.0)).abs() < 1.0e-9,
            "damper force at v=10 must equal exact -800 N*m with zero double-counting, got {qfrc_act_1}"
        );

        // Step 50 times at huge dt = 0.02 s -> smooth unconditional convergence!
        for _ in 0..50 {
            scene.step_ctrl(0.02, &[0.5, 1.0]).expect("stiff implicit step");
            assert!(
                scene.world.qpos()[0].is_finite() && scene.world.qvel()[0].is_finite(),
                "stiff servo must remain finite"
            );
            assert!(
                scene.world.qvel()[1].is_finite() && scene.world.qvel()[1].abs() <= 10.0,
                "stiff damper must decay monotonically without overshoot, got v={}",
                scene.world.qvel()[1]
            );
        }
        assert!(
            (scene.world.qpos()[0] - 0.5).abs() < 0.01,
            "stiff servo must converge to q_des=0.5 rad, got {}",
            scene.world.qpos()[0]
        );
        assert!(
            scene.world.qvel()[1].abs() < 1.0e-3,
            "stiff damper must damp wheel velocity to ~0, got {}",
            scene.world.qvel()[1]
        );

        // Algebraic forward-vs-inverse self-check closes cleanly with implicit actuator gains!
        let audit = scene
            .check_fwdinv(0.02, &[0.5, 1.0], 1.0e-10)
            .expect("fwdinv stiff servo");
        assert!(
            audit.receipt.passed,
            "stiff implicit actuator fwdinv must pass, err={}",
            audit.receipt.linf_abs_err
        );

        // Force-saturated servo drops implicit derivatives cleanly to 0!
        let ev_sat = scene
            .evaluate_actuators_inner(Some(0.02), &[100.0, 1.0])
            .expect("sat eval");
        assert_eq!(ev_sat.command.act_stiffness[0], 0.0);
        assert_eq!(ev_sat.command.act_damping[0], 0.0);
    }

    #[test]
    fn mjz_bundle_with_include_stl_mesh_collides_on_floor_and_reports_exact_body_distance() {
        use fs_io::asset_cache::{MjzBundleAsset, pack_mjz_bundle};

        // 2x2x2 cube centered at origin in ASCII STL -> scaled by 0.1 -> 0.2 m cube (half-extent 0.1 m).
        let cube_stl = r#"solid unit_cube
facet normal 0 0 -1
  outer loop
    vertex -1 -1 -1
    vertex -1 1 -1
    vertex 1 1 -1
  endloop
endfacet
facet normal 0 0 -1
  outer loop
    vertex -1 -1 -1
    vertex 1 1 -1
    vertex 1 -1 -1
  endloop
endfacet
facet normal 0 0 1
  outer loop
    vertex -1 -1 1
    vertex 1 1 1
    vertex -1 1 1
  endloop
endfacet
facet normal 0 0 1
  outer loop
    vertex -1 -1 1
    vertex 1 -1 1
    vertex 1 1 1
  endloop
endfacet
facet normal -1 0 0
  outer loop
    vertex -1 -1 -1
    vertex -1 -1 1
    vertex -1 1 1
  endloop
endfacet
facet normal -1 0 0
  outer loop
    vertex -1 -1 -1
    vertex -1 1 1
    vertex -1 1 -1
  endloop
endfacet
facet normal 1 0 0
  outer loop
    vertex 1 -1 -1
    vertex 1 1 1
    vertex 1 -1 1
  endloop
endfacet
facet normal 1 0 0
  outer loop
    vertex 1 -1 -1
    vertex 1 1 -1
    vertex 1 1 1
  endloop
endfacet
facet normal 0 -1 0
  outer loop
    vertex -1 -1 -1
    vertex 1 -1 -1
    vertex 1 -1 1
  endloop
endfacet
facet normal 0 -1 0
  outer loop
    vertex -1 -1 -1
    vertex 1 -1 1
    vertex -1 -1 1
  endloop
endfacet
facet normal 0 1 0
  outer loop
    vertex -1 1 -1
    vertex 1 1 1
    vertex 1 1 -1
  endloop
endfacet
facet normal 0 1 0
  outer loop
    vertex -1 1 -1
    vertex -1 1 1
    vertex 1 1 1
  endloop
endfacet
endsolid unit_cube
"#;
        let include_xml = r#"<mujocoinclude>
  <geom name="floor" type="plane" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
</mujocoinclude>"#;

        let main_xml = r#"<mujoco model="mjz_mesh_drop">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="cube_mesh" file="meshes/cube.stl" scale="0.1 0.1 0.1"/>
  </asset>
  <worldbody>
    <include file="parts/floor.xml"/>
    <body name="cube_body" pos="0 0 0.35">
      <freejoint name="root"/>
      <geom name="cube_geom" type="mesh" mesh="cube_mesh" density="1000"/>
    </body>
  </worldbody>
</mujoco>"#;

        let assets = vec![
            MjzBundleAsset {
                original_ref: "meshes/cube.stl".to_owned(),
                bytes: cube_stl.as_bytes().to_vec(),
            },
            MjzBundleAsset {
                original_ref: "parts/floor.xml".to_owned(),
                bytes: include_xml.as_bytes().to_vec(),
            },
        ];
        let (mjz_bytes, pack_rec) =
            pack_mjz_bundle("model.xml", main_xml, &assets, ZipReadLimits::default())
                .expect("pack .mjz bundle");
        assert_eq!(pack_rec.entry_xml_path, "model.xml");

        let mut scene = LoadedRoboticsScene::from_mjz_bytes(
            &mjz_bytes,
            Some("mjz_mesh_drop"),
            ZipReadLimits::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load .mjz bundle end-to-end");

        // 1. Exact STL mesh inertia inferred automatically: 0.2^3 m^3 * 1000 kg/m^3 = 8.0 kg!
        let cube_mass = scene.world.model().links()[0].inertia().mass();
        assert!(
            (cube_mass - 8.0).abs() <= 1.0e-6,
            "expected STL cube mass 8.0 kg, got {cube_mass}"
        );

        // 2. Exact initial geometric clearance via body_distance & geom_distance_by_name:
        //    cube center at z = 0.35, half-extent 0.10 -> bottom at z = 0.25 -> clearance 0.25 m!
        let d_body = scene
            .body_distance("cube_body", "world", 2.0)
            .expect("body_distance");
        assert!(d_body.within_cutoff);
        assert!(
            (d_body.distance_m - 0.25).abs() <= 1.0e-6,
            "expected initial clearance 0.25 m, got {}",
            d_body.distance_m
        );
        let d_geom = scene
            .geom_distance_by_name("cube_geom", "floor", 2.0)
            .expect("geom_distance_by_name");
        assert!((d_geom.distance_m - d_body.distance_m).abs() <= 1.0e-12);

        // 3. Drop the STL convex hull onto the included floor: real MultiCCD contact arrests it near z = 0.10!
        let mut saw_contact = false;
        for _ in 0..140 {
            let rep = scene.step_ctrl(0.004, &[]).expect("drop step");
            if rep.contact_count > 0 {
                saw_contact = true;
            }
        }
        assert!(saw_contact, "STL hull must collide with included floor plane");
        // Free-joint qpos is relative to body `pos="0 0 0.35"`, so check world xpos[2] AND live body_distance!
        let snap = scene
            .extract_forward_snapshot(0.004, &[])
            .expect("resting snapshot");
        let z_world = snap.snapshot.xpos[2];
        assert!(
            z_world > 0.09 && z_world < 0.115,
            "STL cube (half-extent 0.10) must rest on floor at world z ~ 0.10, got z_world={z_world}"
        );
        let d_rest = scene
            .body_distance("cube_body", "world", 1.0)
            .expect("resting body_distance");
        assert!(
            d_rest.within_cutoff && d_rest.distance_m.abs() < 0.01,
            "resting STL cube surface must sit flush on floor (|d| < 1 cm), got {}",
            d_rest.distance_m
        );
        let audit = scene
            .check_fwdinv(0.004, &[], 1.0e-9)
            .expect("fwdinv resting STL cube");
        assert!(
            audit.receipt.passed,
            "fwdinv failed on resting STL cube: linf_abs={}",
            audit.receipt.linf_abs_err
        );
    }

    #[test]
    fn mjcf_raycast_from_site_and_render_depth_camera_measure_exact_geometry() {
        // Robot body at z = 1.2 with a downward-pointing rangefinder site (local +Z -> world -Z)
        // and a world-fixed overhead camera at (0, 0, 2.0) looking straight down (-Z) onto
        // the floor (z = 0) and a pedestal centered at (0, 0, 0.25) with top face at z = 0.50.
        let xml = r#"<mujoco model="ray_and_depth">
  <compiler angle="degree"/>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <geom name="pedestal" type="box" pos="0 0 0.25" size="0.3 0.3 0.25"/>
    <camera name="overhead" pos="0 0 2.0" fovy="60"/>
    <body name="drone" pos="0 0 1.2">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="drone_shell" type="sphere" size="0.1"/>
      <site name="lidar_down" pos="0 0 0" euler="180 0 0"/>
    </body>
  </worldbody>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load ray scene");

        // 1. Site rangefinder on drone (z=1.2, +Z rotated 180 deg -> world -Z) excluding drone_shell
        //    hits top of pedestal at z = 0.50 -> exact distance = 0.70 m!
        let hit = scene
            .raycast_from_site("lidar_down", 5.0, true)
            .expect("site raycast")
            .expect("must hit pedestal");
        assert_eq!(hit.geom_id, scene.geom_id_by_name["pedestal"]);
        assert!(
            (hit.distance_m - 0.70).abs() <= 1.0e-9,
            "expected 0.70 m to pedestal top, got {}",
            hit.distance_m
        );

        // 2. Overhead 5x5 depth camera at z = 2.0 looking down (-Z):
        //    center pixel (row=2, col=2) hits top of drone sphere at z = 1.30 -> depth = 0.70 m;
        //    corner pixels hit floor at z = 0.00 -> depth = 2.00 m (planar camera-Z depth!).
        let depths = scene
            .render_depth_camera("overhead", 5, 5, 10.0, false)
            .expect("depth camera");
        assert_eq!(depths.len(), 25);
        let center_depth = depths[2 * 5 + 2];
        assert!(
            (center_depth - 0.70).abs() <= 1.0e-6,
            "center pixel must hit drone top at depth 0.70 m, got {center_depth}"
        );
        let corner_depth = depths[0];
        assert!(
            (corner_depth - 2.00).abs() <= 1.0e-6,
            "corner pixel must hit floor at planar optical-axis depth 2.00 m, got {corner_depth}"
        );
    }

    #[test]
    fn mjcf_inverse_fd_matches_analytical_stiffness_damping_and_accelerometer_sensor() {
        // 1-DoF prismatic slider (m = 2.0 kg, joint damping = 1.5) with a <position kp=40 kv=3>
        // actuator and a site <accelerometer> aligned with the +X slide axis!
        let xml = r#"<mujoco model="inverse_fd_scene">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 0" integrator="implicit"/>
  <worldbody>
    <body name="cart" pos="0 0 0">
      <joint name="slide_x" type="slide" axis="1 0 0" damping="1.5"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.05 0.05 0.05"/>
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
      <site name="imu" pos="0 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="servo" joint="slide_x" kp="40" kv="3"/>
  </actuator>
  <sensor>
    <jointpos name="sp" joint="slide_x"/>
    <jointvel name="sv" joint="slide_x"/>
    <accelerometer name="acc" site="imu"/>
  </sensor>
  <keyframe>
    <key name="state" qpos="0.2" qvel="0.5"/>
  </keyframe>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions {
                initial_keyframe: Some("state".to_owned()),
                ..RoboticsImportOptions::default()
            },
        )
        .expect("load inverse_fd scene");

        let h = 0.01;
        let ctrl = [0.6];
        let qacc = [1.5];
        let q_before = scene.world.qpos().to_vec();
        let v_before = scene.world.qvel().to_vec();

        let jac = scene
            .inverse_fd(
                h,
                &ctrl,
                &qacc,
                InverseFdConfig {
                    include_sensors: true,
                    ..InverseFdConfig::default()
                },
            )
            .expect("scene inverse_fd");
        assert_eq!(scene.world.qpos(), q_before.as_slice());
        assert_eq!(scene.world.qvel(), v_before.as_slice());

        // Exact analytical DiscreteMetric inverse dynamics with implicit position servo (kp=40, kv=3):
        // M = 2.0, D = 1.5 + 3.0 = 4.5, K = 40.0
        // DfDa = M + h*D + h^2*K = 2.0 + 0.045 + 0.004 = 2.049
        // DfDv = D + h*K         = 4.5 + 0.4           = 4.9
        // DfDq = K               = 40.0
        assert!(
            (jac.df_da_at(0, 0) - 2.049).abs() < 1.0e-7,
            "DfDa={} != 2.049",
            jac.df_da_at(0, 0)
        );
        assert!(
            (jac.df_dv_at(0, 0) - 4.9).abs() < 1.0e-6,
            "DfDv={} != 4.9",
            jac.df_dv_at(0, 0)
        );
        assert!(
            (jac.df_dq_at(0, 0) - 40.0).abs() < 1.0e-5,
            "DfDq={} != 40.0",
            jac.df_dq_at(0, 0)
        );
        // Sensor Jacobians: sp = q[0], sv = v[0], acc_x = a[0]!
        assert!((jac.ds_dq_at(0, 0).unwrap() - 1.0).abs() < 1.0e-7);
        assert!((jac.ds_dv_at(1, 0).unwrap() - 1.0).abs() < 1.0e-7);
        assert!((jac.ds_da_at(2, 0).unwrap() - 1.0).abs() < 1.0e-7);
        assert!(jac.ds_da_at(3, 0).unwrap().abs() < 1.0e-7);
        assert!(jac.ds_da_at(4, 0).unwrap().abs() < 1.0e-7);
    }

    #[test]
    fn mjcf_mocap_weld_tracks_moved_target_pose_and_resets_via_keyframe_mpos_mquat() {
        use fs_ga::So3Tangent;

        let xml = r#"
<mujoco model="mocap_weld_tracking">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="ee_target" mocap="true" pos="0.0 0.0 0.5">
      <site name="target_site" pos="0.05 0 0" size="0.01"/>
    </body>
    <body name="gripper" pos="0.0 0.0 0.5">
      <joint name="j_free" type="free" damping="2.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="grip_box" type="box" size="0.05 0.05 0.05"/>
    </body>
  </worldbody>
  <equality>
    <weld name="w_ee" body1="ee_target" body2="gripper" solref="0.02 1.0"/>
  </equality>
  <sensor>
    <framepos name="s_target_site" objtype="site" objname="target_site"/>
  </sensor>
  <keyframe>
    <key name="k_pose" time="0.25" mpos="0.35 -0.20 0.90" mquat="0.7071067811865476 0 0 0.7071067811865476"/>
  </keyframe>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load mocap weld scene");

        assert_eq!(scene.load_receipt.registered_mocap_bodies, 1);
        assert_eq!(scene.mocap_count(), 1);
        assert_eq!(scene.mocap_index_by_name("ee_target"), Some(0));

        // Move ee_target to (0.40, -0.25, 0.85) rotated by +50 deg about Z.
        let target_angle = 50.0_f64.to_radians();
        let target_rot = So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, target_angle))).unwrap();
        let target_pos = Vec3::new(0.40, -0.25, 0.85);
        let target_pose = Se3::from_parts(target_rot, target_pos).unwrap();
        scene
            .set_mocap_pose_by_name("ee_target", target_pose)
            .expect("move ee_target");

        // Sensor readback reflects live moved mocap site immediately!
        let mut sdata = vec![0.0; scene.sensor_bank.total_dim];
        scene.evaluate_sensors(&mut sdata).expect("eval sensors");
        let expected_site = target_pose
            .transform_point(Vec3::new(0.05, 0.0, 0.0))
            .unwrap();
        assert!(
            (Vec3::new(sdata[0], sdata[1], sdata[2]) - expected_site).norm() < 1.0e-12,
            "mocap site sensor mismatch: got {:?}, expected {:?}",
            &sdata[..3],
            expected_site
        );

        // Step 80 steps and capture mid-flight checkpoint at step 20 for 0-ULP replay check.
        let cmd = WorldCommand::zero(scene.world.model().dof_count());
        let mut cp_mid = None;
        for step in 0..80 {
            if step == 20 {
                cp_mid = Some(scene.checkpoint_full());
            }
            scene.step(0.005, &cmd).expect("step");
        }
        let q_after_80 = scene.world.qpos().to_vec();
        let v_after_80 = scene.world.qvel().to_vec();

        // Gripper world pose = T_parent_from_self * T_free_joint:
        let model = Arc::clone(scene.world.model());
        let mut ws = ArticulatedWorkspace::new(&model);
        let fk = forward_kinematics_into(
            &model,
            BaseState::stationary(Se3::identity()),
            &q_after_80,
            &v_after_80,
            &mut ws,
        )
        .unwrap();
        let grip_pose = fk.world_from_link[0];
        let pos_err = (grip_pose.translation() - target_pos).norm();
        let rot_err = grip_pose
            .rotation()
            .inverse()
            .compose(target_rot)
            .unwrap()
            .log()
            .angular
            .norm();
        assert!(
            pos_err < 1.0e-2,
            "gripper failed to track mocap position: pos_err={pos_err:e}, grip={:?}",
            grip_pose.translation()
        );
        assert!(
            rot_err < 0.02,
            "gripper failed to track mocap orientation: rot_err={rot_err:e}"
        );

        // 0-ULP bit-identical replay from mid-flight checkpoint after perturbing mocap!
        let cp = cp_mid.unwrap();
        scene
            .set_mocap_pose_by_name(
                "ee_target",
                Se3::from_parts(So3::identity(), Vec3::new(-1.0, 2.0, 3.0)).unwrap(),
            )
            .unwrap();
        scene.restore_full(&cp).expect("restore_full");
        for _ in 20..80 {
            scene.step(0.005, &cmd).expect("replay step");
        }
        assert_eq!(
            scene.world.qpos().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            q_after_80.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            scene.world.qvel().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            v_after_80.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        // Keyframe mpos/mquat reset updates mocap pose + sensor scene; reset_to_neutral restores initial pose.
        scene.reset_to_keyframe("k_pose").expect("reset k_pose");
        let kf_pose = scene.mocap_pose_by_name("ee_target").unwrap();
        assert!((kf_pose.translation() - Vec3::new(0.35, -0.20, 0.90)).norm() < 1.0e-12);
        let kf_rot_err = kf_pose
            .rotation()
            .inverse()
            .compose(
                So3::exp(So3Tangent::new(Vec3::new(
                    0.0,
                    0.0,
                    std::f64::consts::FRAC_PI_2,
                )))
                .unwrap(),
            )
            .unwrap()
            .log()
            .angular
            .norm();
        assert!(kf_rot_err < 1.0e-12, "keyframe mquat rot_err={kf_rot_err:e}");

        scene.reset_to_neutral().expect("reset neutral");
        let neutral_pose = scene.mocap_pose_by_name("ee_target").unwrap();
        assert!((neutral_pose.translation() - Vec3::new(0.0, 0.0, 0.5)).norm() < 1.0e-12);
    }

    #[test]
    fn mjcf_mocap_kinematic_pusher_pushes_box_with_friction_zero_passthrough_and_live_queries() {
        let xml = r#"
<mujoco model="mocap_pusher">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.35 0.005 0.0001"/>
    <body name="pusher" mocap="true" pos="-0.35 0.0 0.10">
      <geom name="pusher_box" type="box" size="0.10 0.15 0.10" friction="0.35 0.005 0.0001" solref="0.008 1.0"/>
      <site name="pusher_lidar" pos="0.10 0 0" zaxis="1 0 0" size="0.005"/>
    </body>
    <body name="crate" pos="0.0 0.0 0.10">
      <joint name="j_crate" type="free"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.00667 0.00667 0.00667"/>
      <geom name="crate_box" type="box" size="0.10 0.10 0.10" friction="0.35 0.005 0.0001" solref="0.008 1.0"/>
    </body>
  </worldbody>
</mujoco>"#;

        let mut base_cfg = RoboticsWorldConfig::default();
        base_cfg.enable_sleep = true;
        base_cfg.sleep_steps_required = 5;
        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions {
                base_config: base_cfg,
                ..RoboticsImportOptions::default()
            },
        )
        .expect("load mocap pusher scene");

        // Initial non-mutating surface distance & mocap-mounted raycast match exact geometry (0.15 m).
        let d0 = scene
            .geom_distance_by_name("pusher_box", "crate_box", 5.0)
            .expect("d0");
        assert!((d0.distance_m - 0.15).abs() < 1.0e-9, "d0={}", d0.distance_m);
        let hit0 = scene
            .raycast_from_site("pusher_lidar", 5.0, true)
            .expect("raycast0")
            .expect("should hit crate_box");
        assert_eq!(hit0.link_index, Some(0));
        assert!(
            (hit0.distance_m - 0.15).abs() < 1.0e-6,
            "hit0={}",
            hit0.distance_m
        );

        // Let crate settle and sleep on the floor before pushing.
        let cmd = WorldCommand::zero(scene.world.model().dof_count());
        for _ in 0..25 {
            scene.step(0.004, &cmd).expect("settle step");
        }
        assert!(
            !scene.world.tree_awake()[0],
            "crate should sleep before pusher arrives"
        );

        // Drive kinematic pusher smoothly in +X from -0.35 m to +0.25 m (300 steps @ 0.002 m/step = 0.5 m/s).
        let mut cp_mid = None;
        let mut saw_contact = false;
        let mut min_center_gap = f64::INFINITY;
        for step in 1..=300 {
            let px = -0.35 + 0.002 * (step as f64);
            scene
                .set_mocap_pose_by_name(
                    "pusher",
                    Se3::from_parts(So3::identity(), Vec3::new(px, 0.0, 0.10)).unwrap(),
                )
                .expect("advance pusher");
            if step == 150 {
                cp_mid = Some(scene.checkpoint_full());
            }
            scene.step(0.004, &cmd).expect("push step");
            let crate_x = scene.world.qpos()[0];
            let crate_z = scene.world.qpos()[2] + 0.10; // parent_from_self z=0.10 + qpos z
            min_center_gap = min_center_gap.min(crate_x - px);
            assert!(
                crate_x - px >= 0.185,
                "ZERO PASS-THROUGH violated at step {step}: crate_x={crate_x}, pusher_x={px}, gap={}",
                crate_x - px
            );
            assert!(
                crate_z > 0.05 && crate_z < 0.25,
                "crate flew off floor at step {step}: z={crate_z}"
            );
            if scene
                .world
                .last_contacts()
                .iter()
                .any(|c| c.normal_force_n > 0.1 && (c.geom_a == Some(1) || c.geom_b == Some(1)))
            {
                saw_contact = true;
            }
        }
        assert!(saw_contact, "expected real normal contact force from pusher_box");
        let crate_x_after_push = scene.world.qpos()[0];
        assert!(
            crate_x_after_push > 0.435,
            "crate must be pushed ahead of pusher (+0.25 + 0.20 = 0.45): got {crate_x_after_push}"
        );
        let q_after_push = scene.world.qpos().to_vec();

        // Stop pusher and let floor friction decelerate crate to rest.
        for _ in 0..80 {
            scene.step(0.004, &cmd).expect("coast step");
        }
        assert!(
            scene.world.qvel()[0].abs() < 0.05,
            "floor friction should brake crate to near rest, got vx={}",
            scene.world.qvel()[0]
        );
        let crate_x_final = scene.world.qpos()[0];
        let d_final = scene
            .geom_distance_by_name("pusher_box", "crate_box", 5.0)
            .expect("d_final");
        let hit_final = scene
            .raycast_from_site("pusher_lidar", 5.0, true)
            .expect("raycast_final")
            .expect("should still hit crate ahead of pusher");
        assert!(
            (d_final.distance_m - hit_final.distance_m).abs() < 5.0e-3,
            "live distance {} vs raycast {} disagree at moved mocap pose (crate_x={crate_x_final})",
            d_final.distance_m,
            hit_final.distance_m
        );

        // 0-ULP bit-identical replay across checkpoint_full / restore_full during active mocap push!
        scene.restore_full(&cp_mid.unwrap()).expect("restore_full");
        for step in 150..=300 {
            if step > 150 {
                let px = -0.35 + 0.002 * (step as f64);
                scene
                    .set_mocap_pose_by_name(
                        "pusher",
                        Se3::from_parts(So3::identity(), Vec3::new(px, 0.0, 0.10)).unwrap(),
                    )
                    .unwrap();
            }
            scene.step(0.004, &cmd).expect("replay push step");
        }
        assert_eq!(
            scene.world.qpos().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            q_after_push.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn mjcf_geom_and_pair_adhesion_holds_sphere_against_inverted_gravity() {
        let make_xml = |geom_adh: f64, pair_xml: &str| {
            format!(
                r#"
<mujoco model="adhesion_ceiling_oracle">
  <option timestep="0.002" gravity="0 0 9.81"/>
  <worldbody>
    <geom name="ceiling" type="plane" size="2 2 0.1"/>
    <body name="puck" pos="0 0 0.099">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.004 0.004 0.004"/>
      <geom name="ball" type="sphere" size="0.1" margin="0.02" gap="0.02" adhesion="{geom_adh}"/>
    </body>
  </worldbody>
  {pair_xml}
</mujoco>
"#
            )
        };
        let imp_opts = RobotImportOptions::default();
        let load_opts = RoboticsImportOptions::default();
        let cmd = WorldCommand::zero(6);

        // 1. Control case (adhesion = 0): inverted gravity (+9.81 m/s^2) launches the ball upward
        //    by exact semi-implicit Euler free-fall displacement 0.5 * g * T * (T + dt) ~= 0.19816 m.
        let mut free_scene =
            LoadedRoboticsScene::from_mjcf_str(&make_xml(0.0, ""), &imp_opts, &load_opts)
                .expect("load free scene");
        for _ in 0..100 {
            free_scene.step(0.002, &cmd).expect("step free");
        }
        let dz_free = free_scene.world.qpos()[2];
        assert!(
            dz_free > 0.18,
            "zero-adhesion sphere must detach under +9.81 m/s^2 gravity, got dz={dz_free}"
        );

        // 2. <geom adhesion="25.0"/>: 25 N tensile capacity exceeds 9.81 N weight and holds contact.
        let mut geom_adh_scene =
            LoadedRoboticsScene::from_mjcf_str(&make_xml(25.0, ""), &imp_opts, &load_opts)
                .expect("load geom adhesion");
        let mut max_pull_geom = 0.0_f64;
        for _ in 0..100 {
            geom_adh_scene.step(0.002, &cmd).expect("step geom adh");
            max_pull_geom = max_pull_geom.max(geom_adh_scene.world.last_total_adhesion_pull_n());
        }
        let dz_geom = geom_adh_scene.world.qpos()[2];
        assert!(
            dz_geom.abs() < 0.01,
            "geom adhesion=25 N must hold 1 kg sphere near contact (dz~=0), got dz={dz_geom}"
        );
        assert!(
            max_pull_geom > 5.0,
            "expected active tensile adhesion pull > 5 N, got {max_pull_geom}"
        );

        // 3. Explicit <contact><pair adhesion="25.0"/> overrides zero geom adhesion.
        let pair_xml = r#"<contact><pair geom1="ceiling" geom2="ball" margin="0.02" gap="0.02" adhesion="25.0"/></contact>"#;
        let mut pair_adh_scene =
            LoadedRoboticsScene::from_mjcf_str(&make_xml(0.0, pair_xml), &imp_opts, &load_opts)
                .expect("load pair adhesion");
        let mut max_pull_pair = 0.0_f64;
        for _ in 0..100 {
            pair_adh_scene.step(0.002, &cmd).expect("step pair adh");
            max_pull_pair = max_pull_pair.max(pair_adh_scene.world.last_total_adhesion_pull_n());
        }
        let dz_pair = pair_adh_scene.world.qpos()[2];
        assert!(
            dz_pair.abs() < 0.01,
            "pair adhesion=25 N must hold 1 kg sphere near contact (dz~=0), got dz={dz_pair}"
        );
        assert!(
            max_pull_pair > 5.0,
            "expected active pair tensile adhesion pull > 5 N, got {max_pull_pair}"
        );
    }

    #[test]
    fn mjcf_solmix_weighting_biases_equal_priority_contact_compliance() {
        // Three identical 2 kg spheres (default mu=1.0, pyramidal cone -> R_eff = 0.5 * R0,
        // solimp=[0.9, 0.95, 0.001, 0.5, 2]) resting on a stiff floor (solref=0.004, solmix=1.0):
        //   - ball_stiff: solref=0.06, solmix=0.0  -> 100% floor -> effective tc = 0.004 s
        //   - ball_even:  solref=0.06, solmix=1.0  -> 50/50 blend -> effective tc = 0.032 s
        //   - ball_soft:  solref=0.06, solmix=99.0 -> 99:1 blend  -> effective tc = 0.05944 s
        // Exact analytical static equilibrium under pyramidal cone (mu=1.0, g=9.81):
        //   pen = 0.5 * ((1 - d(pen)) / d(pen)^2) * dmax^2 * tc^2 * g.
        let xml = r#"
<mujoco model="solmix_oracle">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" solref="0.004 1.0" solmix="1.0"/>
    <body name="ball_stiff" pos="-1.0 0 0.1">
      <joint name="j_stiff" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="g_stiff" type="sphere" size="0.1" solref="0.06 1.0" solmix="0.0"/>
    </body>
    <body name="ball_even" pos="0.0 0 0.1">
      <joint name="j_even" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="g_even" type="sphere" size="0.1" solref="0.06 1.0" solmix="1.0"/>
    </body>
    <body name="ball_soft" pos="1.0 0 0.1">
      <joint name="j_soft" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="g_soft" type="sphere" size="0.1" solref="0.06 1.0" solmix="99.0"/>
    </body>
  </worldbody>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load solmix scene");

        let cmd = WorldCommand::zero(3);
        for _ in 0..300 {
            scene.step(0.002, &cmd).expect("step solmix");
        }
        let pen_stiff = -scene.world.qpos()[0];
        let pen_even = -scene.world.qpos()[1];
        let pen_soft = -scene.world.qpos()[2];
        assert!(
            pen_stiff > 0.0 && pen_even > 40.0 * pen_stiff && pen_soft > 2.0 * pen_even,
            "solmix must monotonically bias blended timeconst: stiff={pen_stiff:e}, even={pen_even:e}, soft={pen_soft:e}"
        );

        let default_imp = SolverImp::default();
        let dmax = default_imp.dmax_clamped();
        for (label, pen, tc) in [
            ("stiff(solmix=0)", pen_stiff, 0.004_f64),
            ("even(solmix=1)", pen_even, 0.032_f64),
            ("soft(solmix=99)", pen_soft, (0.004 + 99.0 * 0.06) / 100.0),
        ] {
            let d = default_imp.impedance_at(pen);
            let expected = 0.5 * ((1.0 - d) / (d * d)) * (dmax * dmax) * (tc * tc) * 9.81;
            let rel_err = (pen - expected).abs() / expected;
            assert!(
                rel_err < 0.02,
                "{label}: observed pen={pen:e} vs exact pyramidal impedance oracle {expected:e} (rel_err={rel_err:.4})"
            );
        }
    }

    #[test]
    fn osc_wbc_jacobians_jdot_mass_solve_rne_and_centroidal_momentum_match_exact_oracles() {
        let xml = r#"
<mujoco model="osc_wbc_oracle">
  <compiler angle="radian" fusestatic="true"/>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <site name="w_anchor" pos="0.0 0.0 1.2"/>
    <body name="torso" pos="0 0 0.6">
      <joint name="j_root" type="free"/>
      <inertial pos="0.02 -0.01 0.03" mass="3.0" diaginertia="0.08 0.09 0.07"/>
      <geom name="torso_box" type="box" size="0.12 0.10 0.15"/>
      <body name="upper_arm" pos="0.15 0 0.05">
        <joint name="j_shoulder" type="hinge" axis="0 1 0" armature="0.05"/>
        <inertial pos="0.15 0 0" mass="1.2" diaginertia="0.01 0.02 0.02"/>
        <geom name="upper_cap" type="capsule" fromto="0 0 0 0.30 0 0" size="0.03"/>
        <body name="forearm" pos="0.30 0 0">
          <joint name="j_elbow" type="hinge" axis="0 0 1" armature="0.03"/>
          <inertial pos="0.12 0 0" mass="0.8" diaginertia="0.008 0.012 0.012"/>
          <geom name="fore_cap" type="capsule" fromto="0 0 0 0.25 0 0" size="0.025"/>
          <body name="ee_tip" pos="0.25 0.02 -0.01">
            <site name="ee_site" pos="0.03 0 0" size="0.01"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_cable" armature="0.25">
      <site site="w_anchor"/>
      <site site="ee_site"/>
    </spatial>
  </tendon>
  <keyframe>
    <key name="k0" qpos="0.1 -0.2 0.65 0.96 0.12 -0.18 0.18 0.45 -0.60"
         qvel="0.3 -0.2 0.1 0.4 -0.5 0.2 0.8 -0.7"/>
  </keyframe>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions {
                initial_keyframe: Some("k0".to_owned()),
                ..RoboticsImportOptions::default()
            },
        )
        .expect("load osc scene");

        let nv = scene.world.model().dof_count();
        assert_eq!(nv, 8);
        // ee_tip was welded into forearm by fusestatic="true"!
        assert!(scene.welded_link_by_name.contains_key("ee_tip"));

        // 1. Site Jacobian J * qvel matches central Lie-manifold FD of site_pose_by_name!
        let q0 = scene.world.qpos().to_vec();
        let v0 = scene.world.qvel().to_vec();
        let j_site = scene.site_jacobian_by_name("ee_site").expect("j_site");
        let (v_lin_jac, v_ang_jac) = j_site.multiply_qvel(&v0).expect("j*v");
        let model = Arc::clone(scene.world.model());
        let eps = 1.0e-6;
        let mut qp = q0.clone();
        let mut qm = q0.clone();
        integrate_pos_into(&model, &q0, &v0, eps, &mut qp).unwrap();
        integrate_pos_into(&model, &q0, &v0, -eps, &mut qm).unwrap();
        let cp_orig = scene.checkpoint_full();
        scene.world.reset_state(0.0, &qp, &v0).unwrap();
        let p_plus = scene.site_pose_by_name("ee_site").unwrap();
        let j_plus = scene.site_jacobian_by_name("ee_site").unwrap();
        scene.world.reset_state(0.0, &qm, &v0).unwrap();
        let p_minus = scene.site_pose_by_name("ee_site").unwrap();
        let j_minus = scene.site_jacobian_by_name("ee_site").unwrap();
        scene.restore_full(&cp_orig).unwrap();

        let dp_fd = (p_plus.translation() - p_minus.translation()).scale(1.0 / (2.0 * eps));
        let dr_fd = p_plus
            .rotation()
            .compose(p_minus.rotation().inverse())
            .unwrap()
            .log()
            .angular
            .scale(1.0 / (2.0 * eps));
        assert!(
            (Vec3::new(v_lin_jac[0], v_lin_jac[1], v_lin_jac[2]) - dp_fd).norm() < 1.0e-7,
            "site J_lin * v mismatch vs FD"
        );
        assert!(
            (Vec3::new(v_ang_jac[0], v_ang_jac[1], v_ang_jac[2]) - dr_fd).norm() < 1.0e-7,
            "site J_ang * v mismatch vs FD"
        );

        // 2. Site Jdot matches central FD (J(q+hv) - J(q-hv)) / (2h) to < 1e-6!
        let jdot_site = scene
            .site_jacobian_dot_by_name("ee_site")
            .expect("jdot_site");
        for d in 0..nv {
            for k in 0..3 {
                let fd_l = (j_plus.jac_lin[d][k] - j_minus.jac_lin[d][k]) / (2.0 * eps);
                let fd_a = (j_plus.jac_ang[d][k] - j_minus.jac_ang[d][k]) / (2.0 * eps);
                assert!(
                    (jdot_site.jac_lin[d][k] - fd_l).abs() < 1.0e-6,
                    "Jdot_lin[{d}][{k}]: an={} vs fd={fd_l}",
                    jdot_site.jac_lin[d][k]
                );
                assert!(
                    (jdot_site.jac_ang[d][k] - fd_a).abs() < 1.0e-6,
                    "Jdot_ang[{d}][{k}]: an={} vs fd={fd_a}",
                    jdot_site.jac_ang[d][k]
                );
            }
        }

        // 3. Welded child body pose & Jacobian + apply_cartesian_wrench == J^T * [f; tau]!
        let p_ee = scene.body_pose_by_name("ee_tip").expect("p_ee");
        let j_ee = scene.body_jacobian_by_name("ee_tip").expect("j_ee");
        let f_w = [12.0, -7.5, 4.0];
        let t_w = [-2.0, 3.5, 1.5];
        let qfrc_jac = j_ee.transpose_multiply_wrench(f_w, t_w);
        let mut qfrc_ft = vec![0.0; nv];
        let forearm_idx = scene.welded_link_by_name["ee_tip"];
        scene
            .world
            .apply_cartesian_wrench(
                forearm_idx,
                Vec3::new(f_w[0], f_w[1], f_w[2]),
                Vec3::new(t_w[0], t_w[1], t_w[2]),
                p_ee.translation(),
                &mut qfrc_ft,
            )
            .expect("apply_ft");
        for d in 0..nv {
            assert!(
                (qfrc_jac[d] - qfrc_ft[d]).abs() < 1.0e-12,
                "apply_ft[{d}] {} vs J^T*w {}",
                qfrc_ft[d],
                qfrc_jac[d]
            );
        }

        // 4. full_mass_matrix (incl. spatial tendon armature), solve_mass_matrix, bias_forces,
        //    and inverse_dynamics_rne satisfy M*qacc + bias == RNE(qacc) and M^{-1}(M*x) == x!
        let mass = scene.full_mass_matrix().expect("mass");
        let bias = scene.bias_forces().expect("bias");
        let qacc = [0.5, -0.3, 0.8, -0.4, 0.6, -0.2, 1.1, -0.9];
        let tau_rne = scene.inverse_dynamics_rne(&qacc).expect("rne");
        let mut m_qacc = vec![0.0; nv];
        for r in 0..nv {
            for c in 0..nv {
                assert!(
                    (mass[r * nv + c] - mass[c * nv + r]).abs() < 1.0e-13,
                    "M not symmetric at ({r},{c})"
                );
                m_qacc[r] += mass[r * nv + c] * qacc[c];
            }
            let rhs_sum = m_qacc[r] + bias[r];
            assert!(
                (tau_rne[r] - rhs_sum).abs() < 1.0e-11,
                "RNE[{r}]={} != (M*a + bias)={rhs_sum}",
                tau_rne[r]
            );
        }
        let solved = scene.solve_mass_matrix(&m_qacc).expect("solve_M");
        for d in 0..nv {
            assert!(
                (solved[d] - qacc[d]).abs() < 1.0e-11,
                "solve_mass_matrix[{d}]={} != qacc={}",
                solved[d],
                qacc[d]
            );
        }

        // 5. Subtree kinematics match subtree_com_jacobian * qvel and subtree_angmom_matrix * qvel
        //    to < 1e-12 on BOTH root torso AND child upper_arm/forearm links!
        let sub = scene.subtree_kinematics().expect("subtree_kinematics");
        for (li, name) in ["torso", "upper_arm", "forearm"].iter().enumerate() {
            let j_com = scene.subtree_com_jacobian_by_name(name).expect("j_com");
            let h_g = scene.subtree_angmom_matrix_by_name(name).expect("h_g");
            let mut v_com_j = [0.0; 3];
            let mut l_sub_h = [0.0; 3];
            for d in 0..nv {
                for k in 0..3 {
                    v_com_j[k] += j_com[d][k] * v0[d];
                    l_sub_h[k] += h_g[d][k] * v0[d];
                }
            }
            for k in 0..3 {
                assert!(
                    (sub.linvel_world[li][k] - v_com_j[k]).abs() < 1.0e-12,
                    "link {name} linvel[{k}] mismatch: {} vs {}",
                    sub.linvel_world[li][k],
                    v_com_j[k]
                );
                assert!(
                    (sub.angmom_world[li][k] - l_sub_h[k]).abs() < 1.0e-12,
                    "link {name} angmom[{k}] mismatch: {} vs {}",
                    sub.angmom_world[li][k],
                    l_sub_h[k]
                );
            }
        }
    }

    #[test]
    fn mjcf_copyback_and_mjz_export_roundtrips_binary_mesh_params_adhesion_mocap_and_live_keyframe()
    {
        // Build a minimal ASCII OBJ tetrahedron mesh stored under `meshes/tip.obj` so the
        // scene exercises binary asset preservation + compiler meshdir normalization in `.mjz`.
        let tip_obj = b"v 0 0 0\nv 0.08 0 0\nv 0 0.08 0\nv 0 0 0.08\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
        let xml = r#"
<mujoco model="copyback_roundtrip">
  <compiler angle="degree" meshdir="meshes" inertiafromgeom="auto"/>
  <option timestep="0.002" gravity="0 0 -9.81" impratio="1.5"/>
  <asset>
    <mesh name="tip_mesh" file="tip.obj"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0"/>
    <body name="ee_target" mocap="true" pos="0.3 0 0.6">
      <geom name="target_vis" type="sphere" size="0.02" contype="0" conaffinity="0"/>
    </body>
    <body name="arm" pos="0 0 0.8">
      <joint name="j_arm" type="hinge" pos="0 0 0.1" axis="0 1 0"
             damping="0.2" stiffness="1.0" armature="0.01" frictionloss="0.05" springref="0"/>
      <inertial pos="0 0 -0.15" mass="1.0" diaginertia="0.02 0.03 0.01"/>
      <geom name="arm_hull" type="mesh" mesh="tip_mesh" pos="0 0 -0.25" adhesion="2.0"/>
      <body name="welded_cap" pos="0 0 -0.35">
        <inertial pos="0 0 0" mass="0.2" diaginertia="0.002 0.002 0.002"/>
        <geom name="cap_box" type="box" size="0.02 0.02 0.02"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <weld name="w_arm" body1="ee_target" body2="arm" active="true" solref="0.02 1.0"/>
  </equality>
  <actuator>
    <motor name="m_arm" joint="j_arm" gear="2.0" armature="0.03"/>
  </actuator>
</mujoco>"#;

        let mut bin_assets = BTreeMap::new();
        bin_assets.insert("meshes/tip.obj".to_string(), tip_obj.to_vec());
        let mut scene = LoadedRoboticsScene::from_mjcf_with_assets(
            xml,
            "",
            &BTreeMap::new(),
            &bin_assets,
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load MJCF with binary OBJ mesh");
        assert!(scene.has_source_mjcf());
        assert_eq!(scene.bundled_assets().len(), 1);

        // 1. Mutate live articulated parameters (10-DoF full inertia with off-diagonals +
        //    joint damping/stiffness/armature/frictionloss/springref + gravcomp),
        //    preserving inherited actuator armature separation!
        let mut links = scene.world.model().links().to_vec();
        let arm_idx = scene.link_index_by_name["arm"];
        let base_link = &links[arm_idx];
        let new_inertia = SpatialInertia::new(
            2.35,
            Vec3::new(0.015, -0.008, -0.22),
            fs_ga::Mat3 {
                m: [
                    0.065, 0.004, -0.003,
                    0.004, 0.082, 0.002,
                    -0.003, 0.002, 0.031,
                ],
            },
        )
        .expect("valid full 10-DoF inertia");
        let new_joint = base_link
            .joint()
            .with_damping(0.47)
            .unwrap()
            .with_stiffness(3.25)
            .unwrap()
            .with_armature(0.055)
            .unwrap()
            .with_frictionloss(0.18)
            .unwrap()
            .with_spring_ref(0.12)
            .unwrap();
        links[arm_idx] = fs_mbd::articulated::Link::new(
            base_link.name().to_string(),
            base_link.parent(),
            base_link.parent_from_child_zero(),
            new_joint,
            new_inertia,
        )
        .with_gravcomp(0.35)
        .unwrap();
        let updated_model = Arc::new(ArticulatedModel::new(links).expect("rebuild model"));
        scene
            .replace_model_preserving_topology(updated_model)
            .expect("replace model");

        // 2. Mutate runtime adhesion, conveyor surface velocity, equality active, and mocap pose,
        //    then step forward under motor torque to reach a nontrivial dynamic state.
        let hull_gid = scene.geom_id_by_name["arm_hull"];
        scene.world.set_geom_adhesion(hull_gid, 14.5).unwrap();
        scene
            .world
            .set_geom_surface_velocity(
                hull_gid,
                GeomSurfaceVelocity {
                    linear_local: [0.3, -0.1, 0.0],
                    angular_local: [0.0, 0.0, 0.5],
                },
            )
            .unwrap();
        scene.world.set_equality_active(0, false).unwrap();
        let new_mocap_pose = Se3::from_parts(
            So3::try_from_quat(Quat {
                w: (0.225_f64).cos(),
                x: 0.0,
                y: 0.0,
                z: (0.225_f64).sin(),
            })
            .unwrap(),
            Vec3::new(0.42, -0.18, 0.77),
        )
        .unwrap();
        scene
            .set_mocap_pose_by_name("ee_target", new_mocap_pose)
            .unwrap();
        for _ in 0..25 {
            scene.step_ctrl_default(&[1.8]).expect("step original");
        }

        // 3. Export self-contained `.mjz` archive with live_state keyframe & reload!
        let (mjz_bytes, pack_rcpt) = scene
            .export_mjz_bytes("model.xml", true, ZipReadLimits::default())
            .expect("export mjz");
        assert_eq!(pack_rcpt.entry_xml_path, "model.xml");
        assert_eq!(pack_rcpt.unique_assets, 1);

        let mut reloaded = LoadedRoboticsScene::from_mjz_bytes(
            &mjz_bytes,
            Some("copyback_roundtrip"),
            ZipReadLimits::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported mjz");
        reloaded
            .reset_to_keyframe("live_state")
            .expect("reset to live_state keyframe");

        // 4. Assert exact parameter + state parity on the reloaded scene.
        let r_link = &reloaded.world.model().links()[arm_idx];
        assert!((r_link.inertia().mass() - 2.35).abs() < 1.0e-12);
        let r_com = r_link.inertia().center_of_mass();
        assert!((r_com.x - 0.015).abs() < 1.0e-12);
        assert!((r_com.y - (-0.008)).abs() < 1.0e-12);
        assert!((r_com.z - (-0.22)).abs() < 1.0e-12);
        for k in 0..9 {
            assert!(
                (r_link.inertia().inertia_com().m[k] - new_inertia.inertia_com().m[k]).abs()
                    < 1.0e-12,
                "inertia_com[{k}] mismatch"
            );
        }
        assert!((r_link.body_gravcomp() - 0.35).abs() < 1.0e-12);
        let r_dp = r_link.joint().dynamics();
        assert!((r_dp.damping() - 0.47).abs() < 1.0e-12);
        assert!((r_dp.stiffness() - 3.25).abs() < 1.0e-12);
        assert!((r_dp.armature() - 0.055).abs() < 1.0e-12);
        // Inherited actuator armature (gear=2.0, armature=0.03 => 0.12) preserved without double-counting!
        assert!((r_dp.inherited_armature() - 0.12).abs() < 1.0e-12);
        assert!((r_dp.frictionloss() - 0.18).abs() < 1.0e-12);
        assert!((r_dp.spring_ref() - 0.12).abs() < 1.0e-12);

        let r_hull_gid = reloaded.geom_id_by_name["arm_hull"];
        assert!((reloaded.world.geom_adhesion(r_hull_gid).unwrap() - 14.5).abs() < 1.0e-12);
        let r_svel = reloaded.world.geom_surface_velocity(r_hull_gid).unwrap();
        assert!((r_svel.linear_local[0] - 0.3).abs() < 1.0e-12);
        assert!((r_svel.angular_local[2] - 0.5).abs() < 1.0e-12);
        assert_eq!(reloaded.world.equality_active(0), Some(false));
        let r_mp = reloaded.mocap_pose_by_name("ee_target").unwrap();
        assert!((r_mp.translation().x - 0.42).abs() < 1.0e-12);
        assert!((r_mp.translation().y - (-0.18)).abs() < 1.0e-12);
        assert!((r_mp.translation().z - 0.77).abs() < 1.0e-12);
        assert!((reloaded.world.time_s() - scene.world.time_s()).abs() < 1.0e-12);

        // 5. Continue stepping BOTH scenes identically for 25 steps and verify rollout parity!
        for step_i in 0..25 {
            let u = 1.2 * ((step_i as f64) * 0.2).sin();
            scene.step_ctrl_default(&[u]).expect("step orig cont");
            reloaded.step_ctrl_default(&[u]).expect("step reload cont");
            assert!(
                (scene.world.qpos()[0] - reloaded.world.qpos()[0]).abs() < 1.0e-12,
                "qpos drift at step {step_i}: {} vs {}",
                scene.world.qpos()[0],
                reloaded.world.qpos()[0]
            );
            assert!(
                (scene.world.qvel()[0] - reloaded.world.qvel()[0]).abs() < 1.0e-12,
                "qvel drift at step {step_i}: {} vs {}",
                scene.world.qvel()[0],
                reloaded.world.qvel()[0]
            );
        }

        // 6. URDF-loaded scene refuses export_mjcf_str fail-closed with Export error.
        let urdf = r#"<robot name="u"><link name="base"><inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial></link></robot>"#;
        let urdf_scene = LoadedRoboticsScene::from_urdf_str(
            urdf,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load urdf");
        assert!(!urdf_scene.has_source_mjcf());
        assert!(matches!(
            urdf_scene.export_mjcf_str(false),
            Err(RoboticsImportError::Export(_))
        ));
    }

    #[test]
    fn mjcf_pair_solreffriction_controls_tangential_braking_independently_of_normal_solref() {
        // Two identical sliding pucks on a floor with identical soft normal `solref="0.06 1.0"`
        // and high friction `mu=2.0` (sticking regime under gravity):
        //   - puck_inherit: inherits slow tangential damping `b = 2/(0.95*0.06) ~= 35.1 s^-1`
        //   - puck_crisp:   overrides `solreffriction="0.004 1.0"` -> `b_f = 2/(0.95*0.004) ~= 526 s^-1`
        // Both must settle to the EXACT same normal penetration while `puck_crisp` brakes
        // tangential sliding far faster, and `check_fwdinv` closes algebraically!
        let make_xml = |pair_extra: &str| {
            format!(
                r#"
<mujoco model="solreffriction_oracle">
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" solver="Newton"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" contype="0" conaffinity="0"/>
    <body name="puck" pos="0 0 0.05">
      <joint name="jx" type="slide" axis="1 0 0"/>
      <joint name="jz" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.002 0.002 0.002"/>
      <geom name="g_puck" type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="g_puck" condim="3" friction="2.0 2.0 0.005 0.0001 0.0001"
          solref="0.06 1.0" {pair_extra}/>
  </contact>
</mujoco>"#
            )
        };

        let mut sc_inherit = LoadedRoboticsScene::from_mjcf_str(
            &make_xml(""),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load inherit");
        let mut sc_crisp = LoadedRoboticsScene::from_mjcf_str(
            &make_xml(r#"solreffriction="0.004 1.0""#),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load crisp");

        let cmd = WorldCommand::zero(2);
        // First settle vertically for 200 steps so normal contact is in exact steady state.
        for _ in 0..200 {
            sc_inherit.step(0.002, &cmd).expect("settle inherit");
            sc_crisp.step(0.002, &cmd).expect("settle crisp");
        }
        let z_inherit = sc_inherit.world.qpos()[1];
        let z_crisp = sc_crisp.world.qpos()[1];
        assert!(
            (z_inherit - z_crisp).abs() < 1.0e-12,
            "solreffriction must not alter normal equilibrium: {z_inherit:e} vs {z_crisp:e}"
        );

        // Give both pucks an identical gentle tangential velocity (0.04 m/s, well inside sticking cone).
        let q_i = sc_inherit.world.qpos().to_vec();
        let q_c = sc_crisp.world.qpos().to_vec();
        sc_inherit.world.reset_state(0.0, &q_i, &[0.04, 0.0]).unwrap();
        sc_crisp.world.reset_state(0.0, &q_c, &[0.04, 0.0]).unwrap();

        // Check algebraic fwdinv closure on the crisp solreffriction pair!
        let audit = sc_crisp
            .world
            .check_fwdinv(0.002, &cmd, 1.0e-9)
            .expect("fwdinv");
        assert!(
            audit.receipt.passed,
            "fwdinv failed with solreffriction: max_err={:e}",
            audit.receipt.linf_abs_err
        );

        for _ in 0..10 {
            sc_inherit.step(0.002, &cmd).expect("slide inherit");
            sc_crisp.step(0.002, &cmd).expect("slide crisp");
        }
        let vx_inherit = sc_inherit.world.qvel()[0];
        let vx_crisp = sc_crisp.world.qvel()[0];
        assert!(
            vx_inherit > 0.015 && vx_crisp < 0.005 && vx_crisp < 0.25 * vx_inherit,
            "solreffriction=0.004 must brake tangential slip far faster than inherited 0.06: vx_inherit={vx_inherit:e}, vx_crisp={vx_crisp:e}"
        );
    }

    #[test]
    fn mjcf_option_flags_eulerdamp_constraint_clampctrl_and_multiccd_take_physical_effect() {
        // 1. `<flag eulerdamp="disable"/>` switches Euler from ImplicitFast to SemiImplicitEuler
        //    and `<flag multiccd="disable"/>` disables MultiCCD patch generation.
        let xml_euler = |eulerdamp_flag: &str| {
            format!(
                r#"
<mujoco model="eulerdamp_flag">
  <option timestep="0.02" integrator="Euler" gravity="0 0 0">
    <flag eulerdamp="{eulerdamp_flag}" multiccd="disable"/>
  </option>
  <worldbody>
    <body name="rotor" pos="0 0 0">
      <joint name="j" type="hinge" axis="0 0 1" damping="40.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="1.0 1.0 1.0"/>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>"#
            )
        };
        let mut sc_imp = LoadedRoboticsScene::from_mjcf_str(
            &xml_euler("enable"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load eulerdamp=enable");
        let mut sc_exp = LoadedRoboticsScene::from_mjcf_str(
            &xml_euler("disable"),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load eulerdamp=disable");
        assert_eq!(sc_imp.world.config().integrator, ArticulatedIntegrator::ImplicitFast);
        assert!(sc_imp.world.config().enable_euler_damp);
        assert_eq!(sc_exp.world.config().integrator, ArticulatedIntegrator::ImplicitFast);
        assert!(!sc_exp.world.config().enable_euler_damp);
        assert!(!sc_imp.world.config().dispatch.convex.enable_multiccd);
        sc_imp.world.reset_state(0.0, &[0.0], &[1.0]).unwrap();
        sc_exp.world.reset_state(0.0, &[0.0], &[1.0]).unwrap();
        let zcmd = WorldCommand::zero(1);
        sc_imp.step(0.02, &zcmd).unwrap();
        sc_exp.step(0.02, &zcmd).unwrap();
        // Implicit damping: v1 = 1 / (1 + 0.02*40) = 1/1.8 = 0.5556 rad/s.
        // Explicit damping: v1 = 1 - 0.02*40 = 0.2000 rad/s.
        assert!((sc_imp.world.qvel()[0] - (1.0 / 1.8)).abs() < 1.0e-12);
        assert!((sc_exp.world.qvel()[0] - 0.2).abs() < 1.0e-12);

        // 2. `<flag constraint="disable" clampctrl="disable"/>` disables contacts, limits,
        //    equalities, frictionloss, AND actuator ctrlrange clamping!
        let xml_flags = r#"
<mujoco model="flags_disable">
  <option timestep="0.002" gravity="0 0 -9.81">
    <flag constraint="disable" clampctrl="disable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1"/>
    <body name="box" pos="0 0 0.05">
      <joint name="jz" type="slide" axis="0 0 1" limited="true" range="0.0 1.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="gbox" type="box" size="0.05 0.05 0.05"/>
    </body>
  </worldbody>
  <equality>
    <weld body1="box"/>
  </equality>
  <actuator>
    <motor name="m" joint="jz" gear="1.0" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>"#;
        let mut sc_dis = LoadedRoboticsScene::from_mjcf_str(
            xml_flags,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load disabled flags");
        assert!(!sc_dis.world.config().enable_limits);
        assert!(!sc_dis.world.config().enable_equalities);
        assert!(!sc_dis.world.config().enable_joint_frictionloss);
        assert!(sc_dis.actuators[0].ctrl_range.is_none());

        // With ctrl = +100.0 (unclamped because clampctrl="disable") and no weld/contact/limit,
        // 1 kg box accelerates upward at (100 - 9.81) = 90.19 m/s^2!
        sc_dis.step_ctrl_default(&[100.0]).expect("step unclamped");
        let expected_vz = (100.0 - 9.81) * 0.002;
        assert!(
            (sc_dis.world.qvel()[0] - expected_vz).abs() < 1.0e-9,
            "expected unclamped unconstrained vz={expected_vz}, got {}",
            sc_dis.world.qvel()[0]
        );
        // Now drop with ctrl = 0: box falls straight through floor & lower limit z=0!
        sc_dis.world.reset_state(0.0, &[0.0], &[0.0]).unwrap();
        for _ in 0..50 {
            sc_dis.step_ctrl_default(&[0.0]).expect("fall through");
        }
        assert!(
            sc_dis.world.qpos()[0] < -0.04,
            "constraint=disable must bypass floor contact, weld, and joint limit: z={}",
            sc_dis.world.qpos()[0]
        );
    }

    #[test]
    fn vla_camera_tracking_orthographic_stereo_and_multichannel_match_exact_geometry() {
        let xml = r#"
<mujoco model="vla_vision_rig">
  <compiler angle="degree"/>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0" rgba="0.2 0.2 0.8 1"/>
    <!-- Fixed pinhole stereo camera at z=2.0 looking straight down (-Z) onto red target box -->
    <camera name="stereo_top" pos="0 0 2.0" fovy="60" ipd="0.20" resolution="80 60"/>
    <!-- Orthographic top-down camera with 1.0 m vertical extent at z=2.0 -->
    <camera name="ortho_top" pos="0 0 2.0" orthographic="true" fovy="1.0"/>
    <!-- TargetBody world camera tracking moving red_box -->
    <camera name="look_at_box" mode="targetbody" target="mover" pos="0 -2.0 0.5" fovy="50"/>
    <!-- Moving articulated body carrying a Track-mode follow camera -->
    <body name="mover" pos="0 0 0.5">
      <joint name="jx" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="red_box" type="box" size="0.15 0.15 0.15" rgba="0.95 0.1 0.1 1"/>
      <camera name="follow_mover" mode="track" pos="0 -1.5 0.0" xyaxes="1 0 0 0 0 1" fovy="50"/>
    </body>
    <body name="cam_rig" mocap="true" pos="3.0 0 1.5">
      <geom name="rig_body" type="sphere" size="0.04"/>
      <camera name="rig_cam" pos="0 0 -0.05" fovy="60"/>
    </body>
  </worldbody>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load vision rig");

        let info_stereo = scene.camera_info_by_name("stereo_top").expect("stereo info");
        assert!(!info_stereo.orthographic);
        assert!((info_stereo.ipd_m - 0.20).abs() < 1e-12);
        assert_eq!(info_stereo.resolution, Some([80, 60]));
        let info_ortho = scene.camera_info_by_name("ortho_top").expect("ortho info");
        assert!(info_ortho.orthographic);
        assert!((info_ortho.fovy_rad - 1.0).abs() < 1e-12);

        // 1. Multi-channel pinhole render: center pixel hits top face of red_box at z = 0.65 m,
        //    so optical-axis depth = 2.0 - 0.65 = 1.35 m, normal = [0, 0, +1], red RGB > blue RGB,
        //    and segmentation matches exact geom_id and body_id = 1 (link 0 + 1).
        let w = 64u32;
        let h = 48u32;
        let frame = scene
            .render_camera_channels("stereo_top", w, h, 10.0, false, CameraOutputMask::ALL)
            .expect("render multichannel");
        let mid = ((h / 2) * w + (w / 2)) as usize;
        let corner = 0usize;
        let red_gid = scene.geom_id_by_name["red_box"] as i32;
        let floor_gid = scene.geom_id_by_name["floor"] as i32;
        assert!((frame.depth_m[mid] - 1.35).abs() < 1.0e-5, "center depth={}", frame.depth_m[mid]);
        assert!((frame.depth_m[corner] - 2.0).abs() < 1.0e-5, "floor depth={}", frame.depth_m[corner]);
        assert!(frame.distance_m[corner] > frame.depth_m[corner] + 0.1, "corner Euclidean distance > Z depth");
        assert!((frame.normals_flat[mid * 3 + 2] - 1.0).abs() < 1.0e-6);
        assert_eq!(frame.geom_ids[mid], red_gid);
        assert_eq!(frame.body_ids[mid], 1);
        assert_eq!(frame.geom_ids[corner], floor_gid);
        assert_eq!(frame.body_ids[corner], 0);
        // Red box center pixel is strongly red; blue floor corner pixel is strongly blue!
        assert!(frame.rgb_u8[mid * 3] > 180 && frame.rgb_u8[mid * 3 + 2] < 40);
        assert!(frame.rgb_u8[corner * 3 + 2] > 100 && frame.rgb_u8[corner * 3] < 60);

        // 2. Orthographic camera: parallel rays hit flat floor at EXACT depth == distance == 2.0 m
        //    at every floor pixel (including far corners!), and red_box spans exact 0.30 m / 1.0 m = 30% of height!
        let oframe = scene
            .render_camera_channels("ortho_top", w, h, 10.0, false, CameraOutputMask::ALL)
            .expect("render ortho");
        assert!((oframe.depth_m[mid] - 1.35).abs() < 1.0e-6);
        assert!((oframe.distance_m[mid] - 1.35).abs() < 1.0e-6);
        assert!((oframe.depth_m[corner] - 2.0).abs() < 1.0e-6);
        assert!(
            (oframe.distance_m[corner] - 2.0).abs() < 1.0e-6,
            "orthographic corner ray must be parallel to -Z: dist={}",
            oframe.distance_m[corner]
        );
        let box_rows = (0..h)
            .filter(|&r| oframe.geom_ids[(r * w + w / 2) as usize] == red_gid)
            .count();
        let expected_rows = (0.30 * (h as f64)).round() as usize;
        assert!(
            box_rows.abs_diff(expected_rows) <= 1,
            "orthographic vertical span rows={box_rows}, expected ~{expected_rows}"
        );

        // 3. Stereo pinhole pair: exact analytic horizontal disparity Δx = fx * ipd / Z!
        let stereo = scene
            .render_stereo_camera(
                "stereo_top",
                96,
                64,
                10.0,
                false,
                CameraOutputMask::DEPTH | CameraOutputMask::SEGMENTATION,
            )
            .expect("render stereo");
        assert!((stereo.ipd_m - 0.20).abs() < 1e-12);
        let centroid_x = |f: &CameraFrame| -> f64 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for r in 0..f.height {
                for c in 0..f.width {
                    if f.geom_ids[(r * f.width + c) as usize] == red_gid {
                        sum += (c as f64) + 0.5;
                        cnt += 1;
                    }
                }
            }
            assert!(cnt > 20, "box must be visible in stereo eye");
            sum / (cnt as f64)
        };
        let cx_l = centroid_x(&stereo.left);
        let cx_r = centroid_x(&stereo.right);
        let fx = 0.5 * 64.0 / (0.5 * 60.0_f64.to_radians()).tan();
        let expected_disp = fx * 0.20 / 1.35;
        let measured_disp = cx_l - cx_r;
        assert!(
            (measured_disp - expected_disp).abs() < 0.75,
            "stereo disparity mismatch: measured={measured_disp:.3} px vs analytic={expected_disp:.3} px"
        );

        // 4. Move the body to x = +0.8 m and verify BOTH `Track` and `TargetBody` cameras follow it!
        scene.world.reset_state(0.0, &[0.8], &[0.0]).unwrap();
        let p_follow = scene.camera_pose_by_name("follow_mover").expect("follow pose");
        assert!((p_follow.translation().x - 0.8).abs() < 1e-12);
        assert!((p_follow.translation().y - (-1.5)).abs() < 1e-12);
        let f_follow = scene
            .render_camera_channels("follow_mover", 32, 24, 10.0, false, CameraOutputMask::SEGMENTATION)
            .expect("render follow");
        assert_eq!(f_follow.geom_ids[(12 * 32 + 16) as usize], red_gid);

        let p_target = scene.camera_pose_by_name("look_at_box").expect("target pose");
        // Camera stays at (0, -2.0, 0.5) while rotating -Z straight toward (0.8, 0.0, 0.5)!
        assert!((p_target.translation().x - 0.0).abs() < 1e-12);
        let optical = p_target.rotation().rotate(Vec3::new(0.0, 0.0, -1.0)).unwrap();
        let to_box = unit3([0.8, 2.0, 0.0]).unwrap();
        assert!(
            (optical.x - to_box[0]).abs() < 1e-12 && (optical.y - to_box[1]).abs() < 1e-12,
            "targetbody optical axis {optical:?} must point straight at mover {to_box:?}"
        );
        let f_target = scene
            .render_camera_channels("look_at_box", 32, 24, 10.0, false, CameraOutputMask::SEGMENTATION)
            .expect("render targetbody");
        assert_eq!(f_target.geom_ids[(12 * 32 + 16) as usize], red_gid);

        // 5. Direct `world.set_mocap_pose` moves mocap-mounted camera live & self-excludes rig_body!
        let rig_mid = scene.mocap_index_by_name["cam_rig"];
        scene
            .world
            .set_mocap_pose(
                rig_mid,
                Se3::from_parts(So3::identity(), Vec3::new(0.8, 0.0, 1.8)).unwrap(),
            )
            .unwrap();
        let p_rig = scene.camera_pose_by_name("rig_cam").expect("rig cam pose");
        assert!((p_rig.translation().x - 0.8).abs() < 1e-12);
        assert!((p_rig.translation().z - 1.75).abs() < 1e-12);
        let f_rig = scene
            .render_camera_channels("rig_cam", 16, 16, 10.0, true, CameraOutputMask::DEPTH | CameraOutputMask::SEGMENTATION)
            .expect("render mocap rig cam");
        let mid16 = (8 * 16 + 8) as usize;
        // Camera at z=1.75 looking down at red_box top (z=0.65) -> exact depth 1.10 m!
        assert_eq!(f_rig.geom_ids[mid16], red_gid);
        assert!((f_rig.depth_m[mid16] - 1.10).abs() < 1e-5);

        // 6. Live 3D picking (`pick_camera_pixel`) on both perspective and orthographic cameras!
        let pick_persp = scene
            .pick_camera_pixel("rig_cam", 16, 16, 8, 8, 10.0, true)
            .expect("pick persp")
            .expect("must hit red_box");
        assert_eq!(pick_persp.geom_id, red_gid as usize);
        assert_eq!(pick_persp.geom_name.as_deref(), Some("red_box"));
        assert_eq!(pick_persp.link_index, Some(0));
        assert_eq!(pick_persp.link_name.as_deref(), Some("mover"));
        assert!((pick_persp.point_world[2] - 0.65).abs() < 1e-5);
        assert!((pick_persp.local_grab_point[2] - 0.15).abs() < 1e-5);
        assert!((pick_persp.normal_world[2] - 1.0).abs() < 1e-5);

        // Orthographic pick at box center (at x=0.8 m, look_at_box or ortho_top at origin hits floor).
        let pick_floor = scene
            .pick_camera_pixel("ortho_top", 20, 20, 0, 0, 10.0, false)
            .expect("pick ortho")
            .expect("must hit floor");
        assert_eq!(pick_floor.geom_name.as_deref(), Some("floor"));
        assert_eq!(pick_floor.body_id, 0);
        assert!(pick_floor.link_index.is_none());

        // 7. Live running spring-damper 3D drag (`step_ctrl_with_perturb`) pulls mover along +X!
        let mut pstate = scene
            .world
            .init_perturb(0, pick_persp.local_grab_point, crate::robotics_world::PerturbMode::TRANSLATE)
            .expect("init perturb");
        pstate.move_translation([0.5, 0.0, 0.0]);
        let pcfg = PerturbConfig::default();
        let x_before = scene.world.qpos()[0];
        for _ in 0..40 {
            scene
                .step_ctrl_with_perturb(0.005, &[], Some((0, &pstate, &pcfg)))
                .expect("step with perturb");
        }
        let x_after = scene.world.qpos()[0];
        assert!(
            x_after > x_before + 0.10,
            "live spring-damper drag must pull mover toward +X target (before={x_before}, after={x_after})"
        );
    }

    #[test]
    fn mjcf_sdf_plugins_bowl_and_torus_contact_render_and_pick() {
        // Real MuJoCo <extension><plugin plugin="mujoco.sdf.{bowl,torus,gear}"/> XML
        // loaded directly through LoadedRoboticsScene::from_mjcf_str with ZERO manual
        // Rust shape boilerplate!
        let xml = r#"
<mujoco model="sdf_bowl_and_torus">
  <compiler angle="degree"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <extension>
    <plugin plugin="mujoco.sdf.bowl">
      <instance name="bowl_inst">
        <config key="radius" value="0.50"/>
        <config key="height" value="0.0"/>
        <config key="thickness" value="0.02"/>
      </instance>
    </plugin>
    <plugin plugin="mujoco.sdf.torus">
      <instance name="torus_inst">
        <config key="radius1" value="0.16"/>
        <config key="radius2" value="0.04"/>
      </instance>
    </plugin>
    <plugin plugin="mujoco.sdf.gear">
      <instance name="gear_inst">
        <config key="diameter" value="0.30"/>
        <config key="teeth" value="18"/>
        <config key="thickness" value="0.04"/>
        <config key="innerdiameter" value="0.06"/>
      </instance>
    </plugin>
  </extension>
  <asset>
    <mesh name="bowl_mesh">
      <plugin instance="bowl_inst"/>
    </mesh>
  </asset>
  <worldbody>
    <camera name="top_cam" pos="0 0 1.2" fovy="55"/>
    <geom name="bowl_geom" type="sdf" mesh="bowl_mesh" pos="0 0 0.60" rgba="0.2 0.7 0.9 1"/>
    <geom name="gear_geom" type="sdf" pos="1.5 0 0.20" rgba="0.8 0.6 0.2 1">
      <plugin instance="gear_inst"/>
    </geom>
    <body name="ball" pos="0.05 0.0 0.45">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
      <geom name="ball_geom" type="sphere" size="0.08" rgba="0.9 0.2 0.2 1"/>
    </body>
    <body name="ring" pos="-1.2 0.0 0.50">
      <freejoint/>
      <geom name="ring_geom" type="sdf" density="500" rgba="0.2 0.8 0.3 1">
        <plugin instance="torus_inst"/>
      </geom>
    </body>
  </worldbody>
</mujoco>"#;

        let mut scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load MJCF with mujoco.sdf.{bowl,torus,gear} plugins");

        // 1. Dynamic torus body without explicit <inertial> got exact analytical torus mass!
        //    V = 2 * pi^2 * 0.16 * 0.04^2 = 0.00505323 m^3, m = 500 * V = 2.5266 kg.
        let expected_torus_mass =
            500.0 * 2.0 * core::f64::consts::PI * core::f64::consts::PI * 0.16 * 0.04 * 0.04;
        let ring_mass = scene.world.model().links()[1].inertia().mass();
        assert!(
            (ring_mass - expected_torus_mass).abs() < 1.0e-9,
            "ring_mass={ring_mass} != expected analytical torus mass {expected_torus_mass}"
        );

        // 2. Sphere drops into the hollow hemispherical bowl cavity (inner bottom at z = 0.60 - 0.50 + 0.02 = 0.12 m,
        //    so ball center settles near z = 0.12 + 0.08 = 0.20 m) and does NOT fall through!
        let mut saw_bowl_contact = false;
        for _ in 0..140 {
            let rep = scene.step_ctrl(0.005, &[]).expect("step bowl contact");
            if rep.contact_count > 0 {
                saw_bowl_contact = true;
            }
        }
        let ball_z = scene
            .body_pose_by_name("ball")
            .expect("ball pose")
            .translation()
            .z;
        assert!(saw_bowl_contact, "sphere must generate real SDF contact with hollow bowl");
        assert!(
            ball_z > 0.16 && ball_z < 0.26,
            "sphere must settle inside the hollow bowl bottom (~0.20 m), got z={ball_z}"
        );
        // Meanwhile the un-supported dynamic ring falls freely under gravity.
        let ring_z = scene
            .body_pose_by_name("ring")
            .expect("ring pose")
            .translation()
            .z;
        assert!(ring_z < 0.0, "free torus must fall under gravity, got z={ring_z}");

        // 3. Multi-channel VLA camera renders depth/normals/segmentation of the SDF bowl & ball!
        let frame = scene
            .render_camera_channels(
                "top_cam",
                16,
                16,
                10.0,
                false,
                CameraOutputMask::ALL,
            )
            .expect("render top_cam over SDF bowl");
        let valid_pixels = frame.depth_m.iter().filter(|&&d| d > 0.0 && d.is_finite()).count();
        assert!(
            valid_pixels > 40,
            "camera looking down into SDF bowl must hit bowl & ball (valid={valid_pixels})"
        );

        // 4. Live 3D camera picking resolves the SDF bowl geom by name!
        let mut picked_bowl = false;
        for py in 0..16 {
            for px in 0..16 {
                if let Some(hit) = scene
                    .pick_camera_pixel("top_cam", 16, 16, px, py, 10.0, false)
                    .expect("pick sdf pixel")
                    && hit.geom_name.as_deref() == Some("bowl_geom")
                {
                    picked_bowl = true;
                    break;
                }
            }
            if picked_bowl {
                break;
            }
        }
        assert!(picked_bowl, "3D camera picking must hit the MJCF SDF bowl_geom");

        // 5. Caller-supplied ParametricSdf override works for an un-plugged <geom type="sdf"/>!
        let override_xml = r#"
<mujoco model="sdf_override">
  <worldbody>
    <geom name="custom_torus" type="sdf" pos="0 0 0"/>
    <body name="ball" pos="0.3 0 0.3">
      <freejoint/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <geom type="sphere" size="0.05"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut opts = RoboticsImportOptions::default();
        opts.parametric_sdfs.insert(
            "custom_torus".to_owned(),
            ParametricSdf::Torus {
                major_radius_m: 0.30,
                minor_radius_m: 0.06,
            },
        );
        let mut sc_ov = LoadedRoboticsScene::from_mjcf_str(
            override_xml,
            &RobotImportOptions::default(),
            &opts,
        )
        .expect("load SDF override");
        let _ = sc_ov.step_ctrl(0.005, &[]).expect("step override");
    }

    #[test]
    fn mjcf_custom_section_and_freejoint_align_principal_diagonal_mass_matrix() {
        // Off-center CoM & rotated full inertia tensor under <freejoint align="true"/>
        // plus Menagerie-style <custom> numeric/text/tuple metadata!
        let xml = r#"
<mujoco model="custom_and_align">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <body name="block" pos="0.4 -0.2 1.0">
      <freejoint name="root_free" align="true"/>
      <inertial pos="0.12 -0.05 0.08" mass="2.5" fullinertia="0.09 0.07 0.05 0.015 -0.01 0.008"/>
      <geom name="block_geom" type="box" size="0.1 0.1 0.1" pos="0.02 0.03 -0.01"/>
      <site name="tip_site" pos="0.20 0.0 0.0"/>
    </body>
  </worldbody>
  <custom>
    <numeric name="task.weights" size="4" data="1.5 2.5"/>
    <text name="scene.tag" data="manipulation_bench"/>
    <tuple name="targets">
      <element objtype="body" objname="block" prm="0.75"/>
      <element objtype="site" objname="tip_site"/>
    </tuple>
  </custom>
</mujoco>"#;

        let xml_unaligned = xml.replace("align=\"true\"", "align=\"false\"");
        let mut sc_aligned = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load aligned");
        let mut sc_unaligned = LoadedRoboticsScene::from_mjcf_str(
            &xml_unaligned,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load unaligned");

        // 1. `<custom>` numeric (zero-padded to size=4), text, and tuple preserved!
        assert_eq!(
            sc_aligned.custom_numeric("task.weights"),
            Some([1.5, 2.5, 0.0, 0.0].as_slice())
        );
        assert_eq!(
            sc_aligned.custom_text("scene.tag"),
            Some("manipulation_bench")
        );
        let tup = sc_aligned.custom_tuple("targets").expect("tuple targets");
        assert_eq!(tup.len(), 2);
        assert_eq!(tup[0].objtype, "body");
        assert_eq!(tup[0].objname, "block");
        assert!((tup[0].prm - 0.75).abs() < 1e-15);
        assert_eq!(tup[1].objname, "tip_site");
        assert_eq!(tup[1].prm, 0.0);

        // 2. `<freejoint align="true"/>` diagonalizes the 6x6 free-body mass matrix identically!
        let m_al = sc_aligned.world.full_mass_matrix().expect("mass aligned");
        assert_eq!(m_al.len(), 36);
        for r in 0..6 {
            for c in 0..6 {
                if r != c {
                    assert!(
                        m_al[r * 6 + c].abs() < 1.0e-12,
                        "aligned free-body mass matrix must be diagonal: M[{r},{c}] = {}",
                        m_al[r * 6 + c]
                    );
                }
            }
        }
        // Translational mass diagonal == 2.5 kg!
        for i in 0..3 {
            assert!((m_al[i * 6 + i] - 2.5).abs() < 1.0e-12);
        }

        // 3. Exact physical equivalence: world poses of geom & site match unaligned scene before AND after stepping!
        let p_site_al0 = sc_aligned.site_pose_by_name("tip_site").unwrap();
        let p_site_un0 = sc_unaligned.site_pose_by_name("tip_site").unwrap();
        let p_geom_al0 = sc_aligned.geom_pose_by_name("block_geom").unwrap();
        let p_geom_un0 = sc_unaligned.geom_pose_by_name("block_geom").unwrap();
        assert!((p_site_al0.translation().x - p_site_un0.translation().x).abs() < 1e-12);
        assert!((p_site_al0.translation().y - p_site_un0.translation().y).abs() < 1e-12);
        assert!((p_site_al0.translation().z - p_site_un0.translation().z).abs() < 1e-12);
        assert!((p_geom_al0.translation().x - p_geom_un0.translation().x).abs() < 1e-12);
        assert!((p_geom_al0.translation().y - p_geom_un0.translation().y).abs() < 1e-12);
        assert!((p_geom_al0.translation().z - p_geom_un0.translation().z).abs() < 1e-12);

        for _ in 0..20 {
            sc_aligned.step_ctrl(0.005, &[]).unwrap();
            sc_unaligned.step_ctrl(0.005, &[]).unwrap();
        }
        let p_site_al1 = sc_aligned.site_pose_by_name("tip_site").unwrap();
        let p_site_un1 = sc_unaligned.site_pose_by_name("tip_site").unwrap();
        assert!((p_site_al1.translation().x - p_site_un1.translation().x).abs() < 1e-10);
        assert!((p_site_al1.translation().y - p_site_un1.translation().y).abs() < 1e-10);
        assert!((p_site_al1.translation().z - p_site_un1.translation().z).abs() < 1e-10);

        // 4. `export_mjcf_str` on an aligned free-body scene preserves the exact authored
        //    off-center CoM & rotated inertia tensor (round-trip reload stays physically identical!).
        let exported_xml = sc_aligned
            .export_mjcf_str(false)
            .expect("export aligned scene");
        let mut sc_reloaded = LoadedRoboticsScene::from_mjcf_str(
            &exported_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported aligned scene");
        let m_re = sc_reloaded.world.full_mass_matrix().expect("mass reloaded");
        for i in 0..36 {
            assert!(
                (m_re[i] - m_al[i]).abs() < 1.0e-9,
                "reloaded aligned mass matrix M[{i}]={} != original {}",
                m_re[i],
                m_al[i]
            );
        }
        let p_site_re0 = sc_reloaded.site_pose_by_name("tip_site").unwrap();
        assert!((p_site_re0.translation().x - p_site_al0.translation().x).abs() < 1e-9);
        assert!((p_site_re0.translation().y - p_site_al0.translation().y).abs() < 1e-9);
        assert!((p_site_re0.translation().z - p_site_al0.translation().z).abs() < 1e-9);
    }

    #[test]
    fn mjcf_contact_sensor_inheritrange_and_joint_actuatorfrcrange_end_to_end() {
        // 1. Rich <sensor><contact> with a skipped visual-only geom BEFORE the colliding geoms
        //    proves exact world_gid remapping for ContactMatchTarget::Geom plus netforce/maxforce/site!
        let contact_xml = r#"
<mujoco model="rich_contact_sensor">
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" solver="Newton"/>
  <worldbody>
    <geom name="visual_banner" type="box" pos="0 0 2" size="0.1 0.1 0.1" contype="0" conaffinity="0"/>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.8 0.005 0.0001"/>
    <site name="pad_zone" type="box" pos="0 0 0" size="0.5 0.5 0.05"/>
    <body name="block" pos="0 0 0.05">
      <joint name="j_z" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="block_geom" type="box" size="0.05 0.05 0.05" friction="0.8 0.005 0.0001"/>
    </body>
  </worldbody>
  <sensor>
    <contact name="c_geom_net" geom1="floor" geom2="block_geom" data="found force pos" reduce="netforce" num="1"/>
    <contact name="c_body_max" body1="world" body2="block" data="found force dist" reduce="maxforce" num="2"/>
    <contact name="c_site" site="pad_zone" data="found" reduce="none" num="1"/>
  </sensor>
</mujoco>"#;

        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            contact_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load rich <sensor><contact> scene");
        assert_eq!(sc.sensor_bank.bindings.len(), 3);
        for _ in 0..120 {
            sc.step_ctrl_default(&[]).expect("step resting block");
        }
        let mut sdata = vec![0.0_f64; sc.sensor_bank.total_dim];
        sc.evaluate_sensors(&mut sdata).expect("evaluate contact sensors");
        // Sensor 0: c_geom_net (found[1] + force[3] + pos[3] = 7 scalars)
        let o0 = sc.sensor_bank.bindings[0].offset;
        assert!(sdata[o0] >= 1.0, "c_geom_net must detect floor-block contacts, got found={}", sdata[o0]);
        let expected_weight = 2.0 * 9.81;
        // NetForce emits world-frame net force [fx, fy, fz] acting from obj1 (floor) onto obj2 (block).
        let fz_net = sdata[o0 + 3];
        assert!(
            (fz_net - expected_weight).abs() < 0.25,
            "c_geom_net world net fz ({fz_net}) must match block weight {expected_weight}"
        );
        // Sensor 1: c_body_max (found[1] + force[3] + dist[1] = 5 scalars * 2 slots)
        let o1 = sc.sensor_bank.bindings[1].offset;
        assert!(sdata[o1] >= 1.0, "c_body_max must match world-block contacts");
        assert!(sdata[o1 + 1] > 1.0, "c_body_max slot 0 normal force must be > 0");
        // Sensor 2: c_site (found[1])
        let o2 = sc.sensor_bank.bindings[2].offset;
        assert!(sdata[o2] >= 1.0, "c_site must detect contacts inside pad_zone");
        // Also verify RoboticsSensorBank accepts rich ContactSensor cleanly!
        let mut bank = sc
            .build_delayed_sensor_bank(None, "contact-test")
            .expect("build sensor bank with ContactSensor");
        sc.record_sensor_bank(&mut bank).expect("record ContactSensor");

        // 2. <actuator inheritrange="..."/> on <position> (pos & neg gear), <intvelocity>, and <tendon>
        //    + asymmetric <joint actuatorfrcrange="-12 25" actuatorfrclimited="true"/> clamping,
        //    verified against check_fwdinv AND smooth_vel_jacobian vs transition_fd!
        let act_xml = r#"
<mujoco model="inheritrange_and_jnt_actfrcrange">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <body name="arm1" pos="0 0 1">
      <joint name="j1" type="hinge" axis="0 1 0" limited="true" range="-1.0 2.0"
             damping="0.5" actuatorfrclimited="true" actuatorfrcrange="-12.0 25.0"/>
      <inertial pos="0.2 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <geom name="g1" type="capsule" fromto="0 0 0 0.4 0 0" size="0.02"/>
    </body>
    <body name="arm2" pos="0 1 1">
      <joint name="j2" type="hinge" axis="0 1 0" limited="true" range="-0.5 1.5" damping="0.3"/>
      <inertial pos="0.2 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <geom name="g2" type="capsule" fromto="0 0 0 0.4 0 0" size="0.02"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="t1" limited="true" range="-0.4 0.8">
      <joint joint="j2" coef="1.0"/>
    </fixed>
  </tendon>
  <actuator>
    <position name="pos_j1" joint="j1" kp="100.0" kv="5.0" gear="2.0" inheritrange="0.5"/>
    <intvelocity name="ivel_j2" joint="j2" kp="40.0" kv="2.0" gear="-1.0" inheritrange="1.0"/>
    <position name="pos_t1" tendon="t1" kp="10.0" kv="1.0" inheritrange="1.0"/>
  </actuator>
</mujoco>"#;

        let mut sc2 = LoadedRoboticsScene::from_mjcf_str(
            act_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load inheritrange + actuatorfrcrange scene");
        // j1 range [-1, 2] * gear 2 = [-2, 4] (mid=1, half=3); inheritrange=0.5 -> [1 - 1.5, 1 + 1.5] = [-0.5, 2.5].
        assert_eq!(sc2.actuators[0].ctrl_range, Some([-0.5, 2.5]));
        // j2 range [-0.5, 1.5] * gear -1 = [-1.5, 0.5]; intvelocity inheritrange=1.0 -> act_range = [-1.5, 0.5].
        assert_eq!(sc2.actuators[1].act_range, Some([-1.5, 0.5]));
        assert_eq!(sc2.actuators[1].ctrl_range, None);
        // t1 range [-0.4, 0.8] * gear 1, inheritrange=1.0 -> ctrl_range = [-0.4, 0.8].
        assert_eq!(sc2.actuators[2].ctrl_range, Some([-0.4, 0.8]));
        // Asymmetric joint actuatorfrcrange preserved on world link 0!
        assert_eq!(sc2.world.joint_actuator_frc_range(0), Some([-12.0, 25.0]));

        // Drive pos_j1 hard positive (ctrl = 10.0 clamped to 2.5 -> raw torque = 2 * 100 * 2.5 = 500 Nm -> clamped to +25 Nm!).
        sc2.step_ctrl_default(&[10.0, 0.0, 0.0]).expect("step positive sat");
        assert!(
            (sc2.world.last_qfrc_actuator()[0] - 25.0).abs() < 1.0e-12,
            "positive joint actuatorfrcrange must clamp to +25.0, got {}",
            sc2.world.last_qfrc_actuator()[0]
        );
        // Check exact fwdinv closure under saturated joint actuatorfrcrange!
        let fwdinv = sc2
            .check_fwdinv(0.005, &[10.0, 0.0, 0.0], 1.0e-10)
            .expect("check_fwdinv under joint actuatorfrcrange saturation");
        assert!(
            fwdinv.receipt.l2_abs_err < 1.0e-11,
            "fwdinv must close to machine precision under joint actuatorfrcrange saturation, got {}",
            fwdinv.receipt.l2_abs_err
        );
        // Drive pos_j1 hard negative (ctrl = -10.0 clamped to -0.5 -> raw torque = -100 Nm -> clamped to -12 Nm!).
        sc2.reset_to_neutral().unwrap();
        sc2.step_ctrl_default(&[-10.0, 0.0, 0.0]).expect("step negative sat");
        assert!(
            (sc2.world.last_qfrc_actuator()[0] - (-12.0)).abs() < 1.0e-12,
            "negative joint actuatorfrcrange must clamp to -12.0, got {}",
            sc2.world.last_qfrc_actuator()[0]
        );
        // When saturated at -12 Nm, smooth_vel_jacobian must drop out pos_j1's -g^2*kv = -20.0 slope,
        // leaving ONLY passive joint damping -0.5!
        let svj = sc2
            .smooth_vel_jacobian(
                0.005,
                &[-10.0, 0.0, 0.0],
                SmoothVelJacobianConfig {
                    include_bias: false,
                    ..SmoothVelJacobianConfig::default()
                },
            )
            .expect("smooth_vel_jacobian under saturated actuatorfrcrange");
        assert!(
            (svj.dense[0] - (-0.5)).abs() < 1.0e-12,
            "saturated joint actuatorfrcrange must drop out actuator velocity slope (expected -0.5, got {})",
            svj.dense[0]
        );

        // 3. Fail-closed refusal when both ctrlrange and inheritrange are specified.
        let bad_xml = r#"
<mujoco model="bad_inheritrange">
  <worldbody>
    <body name="b" pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0" limited="true" range="-1 1"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
    </body>
  </worldbody>
  <actuator>
    <position name="p" joint="j" ctrlrange="-1 1" inheritrange="1.0"/>
  </actuator>
</mujoco>"#;
        let err = LoadedRoboticsScene::from_mjcf_str(
            bad_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        );
        assert!(err.is_err(), "specifying both ctrlrange and inheritrange must refuse fail-closed");
    }

    #[test]
    fn mjcf_actuator_dampratio_adhesion_and_checkpoint_gain_friction_rollback() {
        let xml = r#"
<mujoco model="fresh_eyes_mutator_roundtrip">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="arm" pos="0 0 1.0">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 -0.2" mass="1.0" diaginertia="0.04 0.04 0.02"/>
      <geom name="hand" type="box" pos="0 0 -0.2" size="0.04 0.04 0.04" friction="0.7 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="pos_dr" joint="j1" kp="20.0" dampratio="1.0"/>
    <velocity name="vel_a" joint="j1" kv="3.0"/>
    <adhesion name="suction" body="arm" gain="10.0" ctrlrange="0 1"/>
  </actuator>
</mujoco>"#;

        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load fresh_eyes_mutator_roundtrip");

        let kv0 = sc.actuator_kv(0).expect("initial dampratio kv");
        assert!(kv0 > 0.5, "expected positive dampratio kv, got {kv0}");
        let hand_gid = sc.geom_id_by_name["hand"];
        let cp = sc.checkpoint_full();

        // 1. Reject negative gains on Position / Velocity / Adhesion.
        assert!(sc.set_actuator_gain(0, -1.0).is_err());
        assert!(sc.set_actuator_gain(1, -1.0).is_err());
        assert!(sc.set_actuator_gain(2, -1.0).is_err());

        // 2. Updating kp on a dampratio-authored <position> must preserve kv0 across export->reload!
        sc.set_actuator_gain(0, 50.0).expect("set pos kp");
        sc.set_actuator_gain(2, 25.0).expect("set adhesion gain");
        sc.world
            .set_geom_sliding_friction(hand_gid, 0.22)
            .expect("set hand friction");
        assert!((sc.actuator_kv(0).unwrap() - kv0).abs() < 1.0e-12);
        let exported = sc.export_mjcf_str(false).expect("export mutated mjcf");
        let reloaded = LoadedRoboticsScene::from_mjcf_str(
            &exported,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload mutated mjcf");
        assert!((reloaded.actuator_gain(0).unwrap() - 50.0).abs() < 1.0e-9);
        assert!(
            (reloaded.actuator_kv(0).unwrap() - kv0).abs() < 1.0e-9,
            "dampratio-derived kv must survive kp mutation + MJCF reload: expected {kv0}, got {}",
            reloaded.actuator_kv(0).unwrap()
        );
        assert!(
            (reloaded.actuator_gain(2).unwrap() - 25.0).abs() < 1.0e-9,
            "adhesion extra_params gain must survive MJCF reload, got {}",
            reloaded.actuator_gain(2).unwrap()
        );
        let r_gid = reloaded.geom_id_by_name["hand"];
        assert!((reloaded.world.geom_friction(r_gid).unwrap()[0] - 0.22).abs() < 1.0e-9);

        // 3. checkpoint_full / restore_full must roll back BOTH geom friction AND actuator gains!
        sc.restore_full(&cp).expect("restore checkpoint_full");
        assert!((sc.actuator_gain(0).unwrap() - 20.0).abs() < 1.0e-12);
        assert!((sc.actuator_kv(0).unwrap() - kv0).abs() < 1.0e-12);
        assert!((sc.actuator_gain(2).unwrap() - 10.0).abs() < 1.0e-12);
        assert!((sc.world.geom_friction(hand_gid).unwrap()[0] - 0.7).abs() < 1.0e-12);
    }

    #[test]
    fn mjcf_native_actuator_and_sensor_transport_delay_history_and_replay() {
        let xml = r#"
<mujoco model="native_delay_history">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="arm1" pos="0 0 1.0">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
    </body>
    <body name="arm2" pos="1 0 1.0">
      <joint name="j2" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_zoh" joint="j1" gear="1.0" nsample="12" delay="0.020" interp="zoh"/>
    <position name="p_lin" joint="j2" kp="10.0" kv="0.5" nsample="16" delay="0.010" interp="linear"/>
  </actuator>
  <sensor>
    <jointpos name="s_j1_del" joint="j1" nsample="16" delay="0.015" interval="0.005" interp="linear"/>
    <jointvel name="s_j2_live" joint="j2" nsample="0" delay="0"/>
  </sensor>
</mujoco>"#;

        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load native delay history scene");

        // Stateless command_from_ctrl must refuse delayed actuators fail-closed.
        assert!(sc.command_from_ctrl(&[1.0, 0.0]).is_err());

        // Per-sensor MJCF delay/interval/nsample/interp wired automatically with default_sampling=None!
        let mut bank = sc
            .build_delayed_sensor_bank(None, "mjcf-delay-test")
            .expect("build delayed sensor bank from MJCF attrs");

        // During t = 0.000, 0.005, 0.010, 0.015 (< delay 0.020 s), m_zoh must output EXACT 0.0 torque!
        for step_k in 0..4 {
            sc.step_ctrl_default(&[5.0, 1.0]).expect("step delayed");
            sc.record_sensor_bank(&mut bank).expect("record bank");
            assert_eq!(
                sc.world.last_actuator_frc()[0],
                0.0,
                "ZOH 20ms-delayed motor must stay at 0.0 N*m at step {step_k} (t={})",
                sc.world.time_s()
            );
            assert!(
                sc.world.qpos()[0].abs() < 1.0e-15,
                "zero-gravity arm1 must not move before 20ms delay elapses"
            );
        }
        // Step 4 runs at t = 0.020 -> query = 0.000 -> delayed 5.0 N*m command arrives!
        let cp_mid = sc.checkpoint_full();
        sc.step_ctrl_default(&[5.0, 1.0]).expect("step arrival");
        sc.record_sensor_bank(&mut bank).expect("record bank arrival");
        assert!(
            (sc.world.last_actuator_frc()[0] - 5.0).abs() < 1.0e-12,
            "at t=0.020s, ZOH 20ms-delayed motor must deliver 5.0 N*m, got {}",
            sc.world.last_actuator_frc()[0]
        );
        // Steps 5..10 -> arm1 accelerates under 5.0 N*m while linear-delayed p_lin moves arm2!
        for _ in 0..6 {
            sc.step_ctrl_default(&[5.0, 1.0]).expect("step post-delay");
            sc.record_sensor_bank(&mut bank).expect("record bank post");
        }
        let q_final = sc.world.qpos().to_vec();
        assert!(q_final[0] > 0.01, "arm1 must accelerate after delay: {}", q_final[0]);
        assert!(q_final[1] > 0.01, "arm2 must move under linear-delayed servo: {}", q_final[1]);

        // Delayed sensor s_j1_del lags behind live qpos[0] by 15ms!
        let mut delayed_read = [0.0_f64; 2];
        bank.read_delayed(sc.world.time_s(), &mut delayed_read)
            .expect("read delayed sensor bank");
        assert!(
            delayed_read[0] < q_final[0] - 0.005,
            "15ms delayed jointpos ({}) must lag live qpos[0] ({})",
            delayed_read[0],
            q_final[0]
        );

        // 0-ULP bit-exact checkpoint_full / restore_full replay across live HistoryBuffer!
        sc.restore_full(&cp_mid).expect("restore mid delay cp");
        for _ in 0..7 {
            sc.step_ctrl_default(&[5.0, 1.0]).expect("replay post-delay");
        }
        assert_eq!(sc.world.qpos(), q_final.as_slice());

        // Explicit `nsample="0"` on s_j2_live opts out of `default_sampling`!
        let mut opt_out_bank = sc
            .build_delayed_sensor_bank(
                Some(SensorSamplingSpec {
                    capacity: 16,
                    delay_s: 0.025,
                    interval_s: 0.0,
                    phase_s: 0.0,
                    interp: SensorHistoryInterp::ZeroOrderHold,
                }),
                "mjcf-delay-optout",
            )
            .expect("build delayed bank with default_sampling");
        let qvel1_before = sc.world.qvel()[1];
        sc.step_ctrl_default(&[5.0, 1.0]).expect("step opt-out");
        sc.record_sensor_bank(&mut opt_out_bank)
            .expect("record opt-out bank");
        let qvel1_after = sc.world.qvel()[1];
        assert!(
            (qvel1_after - qvel1_before).abs() > 1.0e-4,
            "joint 2 velocity must change across opt-out step"
        );
        let mut opt_out_read = [0.0_f64; 2];
        opt_out_bank
            .read_delayed(sc.world.time_s(), &mut opt_out_read)
            .expect("read opt-out bank");
        assert!(
            (opt_out_read[1] - qvel1_after).abs() < 1.0e-12,
            "s_j2_live with nsample=0 must track live qvel ({qvel1_after}), not delayed ({qvel1_before}), got {}",
            opt_out_read[1]
        );

        // Live gain mutation preserves native HistoryBuffer delay and fwdinv remains exact!
        sc.set_actuator_gain(1, 15.0).expect("set delayed pos kp");
        sc.set_actuator_kv(1, 0.75).expect("set delayed pos kv");
        let fwdinv = sc
            .check_fwdinv(sc.default_dt_s, &[5.0, 1.0], 1.0e-9)
            .expect("check_fwdinv on delayed scene");
        assert!(
            fwdinv.receipt.passed,
            "fwdinv must pass on delayed actuators: {fwdinv:?}"
        );

        // MJCF copyback export -> fresh reload preserves actuator delay and updated gains!
        let exported = sc.export_mjcf_str(false).expect("export delayed mjcf");
        let mut reloaded = LoadedRoboticsScene::from_mjcf_str(
            &exported,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported delayed mjcf");
        assert!((reloaded.actuator_gain(1).unwrap() - 15.0).abs() < 1.0e-12);
        assert!((reloaded.actuator_kv(1).unwrap() - 0.75).abs() < 1.0e-12);
        reloaded.step_ctrl_default(&[5.0, 1.0]).expect("step reloaded");
        assert_eq!(reloaded.world.last_actuator_frc()[0], 0.0);

        // Explicit zero delay="0" interval="0" without nsample must NOT falsely trigger
        // `has_mjcf_sensor_history_or_noise()`.
        let zero_delay_xml = r#"
<mujoco model="zero_delay_sensor">
  <worldbody>
    <body name="b" pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <sensor>
    <jointpos name="s_zero" joint="j" delay="0" interval="0"/>
  </sensor>
</mujoco>"#;
        let sc_zero = LoadedRoboticsScene::from_mjcf_str(
            zero_delay_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load zero-delay sensor scene");
        assert!(
            !sc_zero.has_mjcf_sensor_history_or_noise(),
            "delay=0 interval=0 without nsample must not falsely enable sensor history"
        );
    }

    #[test]
    fn mjcf_native_tactile_sensor_evaluates_depth_slip_parametric_sdf_delay_and_export() {
        let xml = r#"
<mujoco model="native_tactile_skin">
  <compiler angle="radian" discardvisual="true"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <extension>
    <plugin plugin="mujoco.sdf.bowl">
      <instance name="bowl_sdf">
        <config key="radius" value="0.10"/>
        <config key="height" value="0.0"/>
        <config key="thickness" value="0.01"/>
      </instance>
    </plugin>
  </extension>
  <asset>
    <mesh name="finger_pad_mesh"
          vertex="0 0 -0.02  0 0 0.03  0.01 0 -0.02  0 0.01 -0.02"
          face="0 2 3"/>
  </asset>
  <worldbody>
    <geom name="bowl_geom" type="sdf" pos="0 0 0.10" friction="0.6 0.005 0.0001">
      <plugin instance="bowl_sdf"/>
    </geom>
    <body name="probe" pos="0 0 0.02">
      <joint name="j_probe_x" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="pad_skin" type="sphere" size="0.01" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <sensor>
    <tactile name="finger_tactile" geom="pad_skin" mesh="finger_pad_mesh"
             cutoff="0.5" nsample="8" delay="0.01" interp="zoh"/>
  </sensor>
</mujoco>"#;

        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load native MJCF tactile sensor scene");

        // 4 mesh vertices * 3 channels [depth, slip_t1, slip_t2] = 12 scalars.
        // Visual-only tactile skin geom (`contype="0" conaffinity="0"`) maps to `usize::MAX`
        // so it never aliases a colliding `WorldGeom` index.
        assert_eq!(sc.sensor_bank.total_dim, 12);
        assert_eq!(
            sc.sensor_bank.bindings[0].kind,
            MbdSensorKind::Tactile {
                geom: usize::MAX,
                taxel_count: 4,
                channels: 3,
            }
        );
        assert!(sc.has_mjcf_sensor_history_or_noise());

        // Set horizontal probe velocity vx = 0.25 m/s so bottom 3 vertices inside the
        // bowl wall (z_world = 0.02 - 0.02 = 0.00 = centerline of wall_half_thickness=0.01)
        // register exact penetration depth = 0.01 m and tangential slip speed 0.25 m/s,
        // while vertex 1 (z_world = 0.05 inside the open hollow cavity) reads exact zero!
        let q0 = sc.world.qpos().to_vec();
        sc.world.reset_state(0.0, &q0, &[0.25]).expect("set vx");

        let mut raw = vec![0.0_f64; 12];
        sc.evaluate_sensors(&mut raw).expect("evaluate native tactile");
        assert!(
            (raw[0] - 0.01).abs() < 1.0e-12,
            "vertex 0 at bowl bottom wall centerline must read 0.01 m depth, got {}",
            raw[0]
        );
        assert_eq!(raw[1], 0.0, "vertex 1 in open hollow bowl cavity must read 0 depth");
        assert!(raw[2] > 0.009 && raw[3] > 0.009);
        let slip_mag_0 = (raw[4] * raw[4] + raw[8] * raw[8]).sqrt();
        assert!(
            (slip_mag_0 - 0.25).abs() < 1.0e-10,
            "vertex 0 tangential slip magnitude expected 0.25 m/s, got {slip_mag_0}"
        );
        assert_eq!(raw[5], 0.0);
        assert_eq!(raw[9], 0.0);

        // Delayed sensor bank records and serves the native MJCF <tactile> sensor cleanly!
        let mut bank = sc
            .build_delayed_sensor_bank(None, "native-tactile-test")
            .expect("build delayed tactile sensor bank");
        assert_eq!(bank.total_dim(), 12);
        sc.record_sensor_bank(&mut bank).expect("record tactile t=0");
        let mut delayed = vec![0.0_f64; 12];
        bank.read_delayed(0.01, &mut delayed).expect("read delayed tactile");
        assert!((delayed[0] - 0.01).abs() < 1.0e-12);
        assert_eq!(delayed[1], 0.0);

        // Canonical MJCF export preserves `<tactile geom="pad_skin" mesh="finger_pad_mesh" .../>`!
        let exported = sc.export_mjcf_str(false).expect("export tactile mjcf");
        assert!(exported.contains("mesh=\"finger_pad_mesh\""));
        let reloaded = LoadedRoboticsScene::from_mjcf_str(
            &exported,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported tactile mjcf");
        assert_eq!(reloaded.sensor_bank.total_dim, 12);

        // Moving kinematic mocap tactile probe: finite-difference mocap twist drives exact slip!
        let mocap_xml = r#"
<mujoco model="mocap_tactile_slip">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="anchor" pos="2 0 0.5">
      <joint name="j_a" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
    </body>
    <body name="hand" mocap="true" pos="0 0 -0.005">
      <geom name="hand_backing" type="sphere" size="0.02"/>
      <site name="hand_pad" pos="0 0 0"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut mc = LoadedRoboticsScene::from_mjcf_str(
            mocap_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load mocap tactile scene");
        // Translate mocap body +0.005 m in +X over dt = 0.01 s => vx = +0.50 m/s!
        let moved = Se3::from_parts(So3::identity(), Vec3::new(0.005, 0.0, -0.005)).unwrap();
        mc.set_mocap_pose_by_name("hand", moved).expect("move mocap");
        mc.step_ctrl_default(&[]).expect("step mocap");
        let patch = mc
            .evaluate_flat_tactile_patch_at_site("hand_pad", 1, 1, 0.0, 0.0, 0.0, true)
            .expect("eval mocap tactile patch");
        assert!((patch[0] - 0.005).abs() < 1.0e-12, "depth = {}", patch[0]);
        assert!(
            (patch[1] + 0.50).abs() < 1.0e-9,
            "v_rel_x = v_floor - v_mocap expected -0.50 m/s, got {}",
            patch[1]
        );
        assert!(patch[2].abs() < 1.0e-12);

        // Resetting mocap pose snaps previous pose and zeroes mocap slip cleanly!
        mc.reset_mocap_pose_by_name("hand", moved).expect("reset mocap");
        let patch_reset = mc
            .evaluate_flat_tactile_patch_at_site("hand_pad", 1, 1, 0.0, 0.0, 0.0, true)
            .expect("eval post-reset mocap tactile patch");
        assert!(patch_reset[1].abs() < 1.0e-12);
    }

    #[test]
    fn mjcf_auto_hfield_flat_triangle_mesh_and_concave_mesh_sdf_end_to_end() {
        // 1. Inline <hfield> (2.0 m plateau) + flat 2-triangle <mesh> floor (zero-volume
        //    TriangleBvh fallback) + concave watertight cube-frame <geom type="sdf" mesh="..."/>
        //    auto-compiled to OctreeSdf — all loaded purely from MJCF XML with ZERO manual assets!
        let xml_hfield_and_flat_mesh = r#"<mujoco model="auto_hfield_flat_mesh">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <asset>
    <hfield name="plateau" nrow="3" ncol="3" size="1.5 1.5 1.0 0.5"
            elevation="2.0 2.0 2.0  2.0 2.0 2.0  2.0 2.0 2.0"/>
    <mesh name="flat_sheet"
          vertex="-1.5 -1.5 0  1.5 -1.5 0  1.5 1.5 0  -1.5 1.5 0"
          face="0 1 2  0 2 3"/>
    <mesh name="cube_hull"
          vertex="-0.1 -0.1 -0.1  0.1 -0.1 -0.1  0.1 0.1 -0.1  -0.1 0.1 -0.1
                  -0.1 -0.1  0.1  0.1 -0.1  0.1  0.1 0.1  0.1  -0.1 0.1  0.1"
          face="0 2 1  0 3 2  4 5 6  4 6 7  0 1 5  0 5 4  2 3 7  2 7 6  1 2 6  1 6 5  3 0 4  3 4 7"/>
  </asset>
  <worldbody>
    <geom name="terrain" type="hfield" hfield="plateau" pos="4.0 0 0" friction="0.7 0.005 0.0001"/>
    <geom name="floor" type="mesh" mesh="flat_sheet" pos="0 0 0" friction="0.7 0.005 0.0001"/>
    <body name="box_on_sheet" pos="0 0 0.22">
      <freejoint name="j_sheet"/>
      <geom name="g_sheet" type="mesh" mesh="cube_hull" mass="1.0" friction="0.7 0.005 0.0001"/>
    </body>
    <body name="ball_on_hf" pos="4.0 0 2.20">
      <freejoint name="j_hf"/>
      <geom name="g_hf" type="sphere" size="0.10" mass="1.0" friction="0.7 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"#;

        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml_hfield_and_flat_mesh,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load inline hfield + flat TriangleMesh + hull MJCF");
        assert!(matches!(
            sc.world.geom(0).expect("terrain").shape,
            WorldShape::HeightField(_)
        ));
        assert!(matches!(
            sc.world.geom(1).expect("floor").shape,
            WorldShape::TriangleMesh(_)
        ));
        assert!(matches!(
            sc.world.geom(2).expect("cube").shape,
            WorldShape::Hull(_)
        ));

        for _ in 0..160 {
            sc.step_ctrl_default(&[]).expect("step auto hfield+mesh");
        }
        let z_box = sc.body_pose_by_name("box_on_sheet").expect("box pose").translation().z;
        let z_ball = sc.body_pose_by_name("ball_on_hf").expect("ball pose").translation().z;
        assert!(
            z_box > 0.085 && z_box < 0.125,
            "Hull cube must rest on auto-built flat TriangleMesh floor at z~=0.10, got {z_box}"
        );
        assert!(
            z_ball > 2.085 && z_ball < 2.13,
            "Sphere must rest on auto-built 2.0m inline hfield at z~=2.10, got {z_ball}"
        );

        // 2. Binary custom `.bin` heightfield packed inside a `.mjz` archive!
        let mut hfield_bin = Vec::new();
        hfield_bin.extend_from_slice(&3_i32.to_le_bytes());
        hfield_bin.extend_from_slice(&3_i32.to_le_bytes());
        for _ in 0..9 {
            hfield_bin.extend_from_slice(&1.5_f32.to_le_bytes());
        }
        let bin_xml = r#"<mujoco model="bin_hfield_mjz">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <asset>
    <hfield name="bin_hills" file="hills.bin" size="2 2 1.0 0.5"/>
  </asset>
  <worldbody>
    <geom name="terrain" type="hfield" hfield="bin_hills"/>
    <body name="ball" pos="0 0 1.70">
      <freejoint/>
      <geom name="b" type="sphere" size="0.10" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut bin_assets = BTreeMap::new();
        bin_assets.insert("hills.bin".to_owned(), hfield_bin);
        let mut sc_bin = LoadedRoboticsScene::from_mjcf_with_assets(
            bin_xml,
            "",
            &BTreeMap::new(),
            &bin_assets,
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load binary .bin hfield");
        for _ in 0..160 {
            sc_bin.step_ctrl_default(&[]).expect("step bin hfield");
        }
        let z_bin = sc_bin.body_pose_by_name("ball").expect("ball").translation().z;
        assert!(
            z_bin > 1.585 && z_bin < 1.63,
            "Sphere must rest on binary .bin hfield at z~=1.60, got {z_bin}"
        );

        // Round-trip through .mjz preserves the binary hfield asset cleanly!
        let (mjz_bytes, _) = sc_bin
            .export_mjz_bytes("bin_hfield.xml", false, ZipReadLimits::default())
            .expect("export bin hfield mjz");
        let sc_reloaded = LoadedRoboticsScene::from_mjz_bytes(
            &mjz_bytes,
            None,
            ZipReadLimits::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload bin hfield mjz");
        assert!(matches!(
            sc_reloaded.world.geom(0).expect("terrain").shape,
            WorldShape::HeightField(_)
        ));

        // Corrupt binary hfield header fails closed cleanly!
        let mut bad_assets = BTreeMap::new();
        bad_assets.insert("hills.bin".to_owned(), vec![1, 0, 0, 0, 3, 0, 0, 0]);
        assert!(
            LoadedRoboticsScene::from_mjcf_with_assets(
                bin_xml,
                "",
                &BTreeMap::new(),
                &bad_assets,
                &MjcfParseOptions::default(),
                &RobotImportOptions::default(),
                &RoboticsImportOptions::default(),
            )
            .is_err()
        );

        // 3. Concave watertight mesh referenced via `<geom type="sdf" mesh="..."/>`
        //    automatically builds an OctreeSdf (allowing a ball inside the concave U-slot
        //    to move freely without convex-hull blocking, while colliding against the floor!).
        let u_sdf_xml = r#"<mujoco model="auto_mesh_octree_sdf">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="box_sdf_mesh"
          vertex="-0.4 -0.4 -0.1  0.4 -0.4 -0.1  0.4 0.4 -0.1  -0.4 0.4 -0.1
                  -0.4 -0.4  0.1  0.4 -0.4  0.1  0.4 0.4  0.1  -0.4 0.4  0.1"
          face="0 2 1  0 3 2  4 5 6  4 6 7  0 1 5  0 5 4  2 3 7  2 7 6  1 2 6  1 6 5  3 0 4  3 4 7"/>
  </asset>
  <worldbody>
    <geom name="slab_sdf" type="sdf" mesh="box_sdf_mesh" pos="0 0 0"/>
    <body name="peg" pos="0 0 0.25">
      <freejoint/>
      <geom name="peg_ball" type="sphere" size="0.08" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc_sdf = LoadedRoboticsScene::from_mjcf_str(
            u_sdf_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load auto-compiled mesh OctreeSdf");
        assert!(matches!(
            sc_sdf.world.geom(0).expect("slab_sdf").shape,
            WorldShape::OctreeSdf(_)
        ));
        for _ in 0..160 {
            sc_sdf.step_ctrl_default(&[]).expect("step auto octree sdf");
        }
        let z_peg = sc_sdf.body_pose_by_name("peg").expect("peg").translation().z;
        // Slab top is at z = +0.10, sphere radius = 0.08 -> resting center z ~= 0.18 m.
        assert!(
            z_peg > 0.16 && z_peg < 0.21,
            "Sphere must rest on auto-built OctreeSdf slab at z~=0.18, got {z_peg}"
        );
    }

    #[test]
    fn mjcf_wave108_non_primitive_frame_rangefinder_and_distance_sensors() {
        // End-to-end MJCF scene mixing:
        // - visual-only decorative sphere (proving sensor_geom_to_world_geom handles non-identity index offsets!)
        // - inline <hfield> terrain plateau at z = 0.50 m
        // - inline <mesh> cube on static world & moving mocap body
        // - Box-Box <distance> + <normal>, Box-Hull <distance>, Rangefinder->Hfield, Rangefinder->Hull,
        //   FramePos on static & mocap mesh geoms, and delayed RoboticsSensorBank readback!
        let xml = r#"<mujoco model="wave108_full_scene_sensors">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <asset>
    <hfield name="plateau" nrow="3" ncol="3" size="1.0 1.0 1.0 0.5"
            elevation="0.50 0.50 0.50  0.50 0.50 0.50  0.50 0.50 0.50"/>
    <mesh name="cube_mesh"
          vertex="-0.15 -0.15 -0.15  0.15 -0.15 -0.15  0.15 0.15 -0.15  -0.15 0.15 -0.15
                  -0.15 -0.15  0.15  0.15 -0.15  0.15  0.15 0.15  0.15  -0.15 0.15  0.15"
          face="0 2 1  0 3 2  4 5 6  4 6 7  0 1 5  0 5 4  2 3 7  2 7 6  1 2 6  1 6 5  3 0 4  3 4 7"/>
  </asset>
  <worldbody>
    <!-- Visual-only primitive & mesh geoms first to shift sensor_geom_idx != world_geom_idx
         and prove body-vs-world sweeps gracefully skip visual-only FrameOnly meshes -->
    <geom name="decor" type="sphere" size="0.02" pos="10 10 10" contype="0" conaffinity="0"/>
    <geom name="decor_mesh" type="mesh" mesh="cube_mesh" pos="-10 0 0" contype="0" conaffinity="0"/>
    <geom name="stat_box" type="box" size="0.2 0.2 0.1" pos="0 0 0"/>
    <geom name="hf_geom" type="hfield" hfield="plateau" pos="6 0 0"/>
    <geom name="mesh_static" type="mesh" mesh="cube_mesh" pos="3 0 0"/>
    <body name="mocap_carrier" mocap="true" pos="0 3 1">
      <geom name="mesh_mocap" type="mesh" mesh="cube_mesh" pos="0 0 0.2"/>
      <!-- Mocap-mounted downward lidar at (6, 0, 1.0) local offset -> world (6, 3, 1.0) initially;
           moved over the heightfield plateau at (6, 0, 1.25) below to verify mocap self-exclusion
           + static terrain ray hit! -->
      <site name="mocap_rf" pos="0 0 0" axisangle="1 0 0 180"/>
    </body>
    <body name="slider" pos="0 0 1.0">
      <joint name="zslide" type="slide" axis="0 0 1"/>
      <geom name="dyn_box" type="box" size="0.1 0.1 0.1" mass="1.0"/>
      <site name="rf_hf" pos="6 0 0" axisangle="1 0 0 180"/>
      <site name="rf_hull" pos="3 0 0" axisangle="1 0 0 180"/>
    </body>
  </worldbody>
  <sensor>
    <distance name="d_box_box" geom1="dyn_box" geom2="stat_box" cutoff="5.0"/>
    <normal name="n_box_box" geom1="dyn_box" geom2="stat_box" cutoff="5.0"/>
    <distance name="d_box_hull" geom1="dyn_box" geom2="mesh_static" cutoff="10.0"/>
    <rangefinder name="s_rf_hf" site="rf_hf" cutoff="5.0"/>
    <rangefinder name="s_rf_hull" site="rf_hull" cutoff="5.0"/>
    <framepos name="p_mesh_mocap" objtype="geom" objname="mesh_mocap"/>
    <framepos name="p_hf" objtype="geom" objname="hf_geom"/>
    <distance name="d_body_world" body1="slider" body2="world" cutoff="5.0"/>
    <rangefinder name="s_rf_mocap" site="mocap_rf" cutoff="5.0"/>
  </sensor>
</mujoco>"#;

        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load wave108 MJCF");

        // Layout: d_box_box(1) + n_box_box(3) + d_box_hull(1) + s_rf_hf(1) + s_rf_hull(1) + p_mesh_mocap(3) + p_hf(3) + d_body_world(1) + s_rf_mocap(1) = 15.
        assert_eq!(sc.sensor_bank.total_dim, 15);
        let mut sdata = vec![0.0; 15];
        sc.evaluate_sensors(&mut sdata).expect("eval wave108 sensors");

        // 1. Box-Box distance = (1.0 - 0.1) - 0.1 = 0.80 m; normal = [0, 0, -1].
        assert!(
            (sdata[0] - 0.80).abs() < 1.0e-9,
            "d_box_box expected 0.80, got {}",
            sdata[0]
        );
        assert!(
            sdata[1].abs() < 1.0e-9 && sdata[2].abs() < 1.0e-9 && (sdata[3] + 1.0).abs() < 1.0e-9,
            "n_box_box expected [0, 0, -1], got {:?}",
            &sdata[1..4]
        );
        // 2. Box-Hull distance: dyn_box [x in -0.1..0.1, z in 0.9..1.1] to mesh_static [x in 2.85..3.15, z in -0.15..0.15]:
        //    dx = 2.85 - 0.10 = 2.75, dz = 0.90 - 0.15 = 0.75 => sqrt(2.75^2 + 0.75^2) = sqrt(8.125) ~= 2.850438562747845.
        let expected_box_hull = (2.75_f64 * 2.75 + 0.75 * 0.75).sqrt();
        assert!(
            (sdata[4] - expected_box_hull).abs() < 1.0e-6,
            "d_box_hull expected {expected_box_hull}, got {}",
            sdata[4]
        );
        // 3. Rangefinder -> HeightField (1.0 - 0.50 = 0.50) and Rangefinder -> ConvexHull (1.0 - 0.15 = 0.85).
        assert!(
            (sdata[5] - 0.50).abs() < 1.0e-9,
            "s_rf_hf expected 0.50, got {}",
            sdata[5]
        );
        assert!(
            (sdata[6] - 0.85).abs() < 1.0e-9,
            "s_rf_hull expected 0.85, got {}",
            sdata[6]
        );
        // 4. FramePos of mocap mesh geom (0, 3, 1 + 0.2 = 1.2) and hfield geom (6, 0, 0).
        assert!(
            sdata[7].abs() < 1.0e-12
                && (sdata[8] - 3.0).abs() < 1.0e-12
                && (sdata[9] - 1.2).abs() < 1.0e-12,
            "p_mesh_mocap initial expected [0, 3, 1.2], got {:?}",
            &sdata[7..10]
        );
        assert!(
            (sdata[10] - 6.0).abs() < 1.0e-12 && sdata[11].abs() < 1.0e-12 && sdata[12].abs() < 1.0e-12,
            "p_hf expected [6, 0, 0], got {:?}",
            &sdata[10..13]
        );
        // 4b. Body-vs-World sweep skips visual-only decor_mesh cleanly and finds min clearance 0.80 m to stat_box.
        assert!(
            (sdata[13] - 0.80).abs() < 1.0e-9,
            "d_body_world expected 0.80 m, got {}",
            sdata[13]
        );

        // 5. Moving mocap body updates live mesh_mocap FramePos, mocap-mounted Rangefinder hits
        //    static HeightField (excluding its own mocap mesh chassis), AND record_sensor_bank matches!
        sc.set_mocap_pose_by_name(
            "mocap_carrier",
            Se3::from_parts(So3::identity(), Vec3::new(6.0, 0.0, 1.25)).expect("mocap move"),
        )
        .expect("set_mocap_pose");
        let mut bank = sc
            .build_delayed_sensor_bank(None, "wave108")
            .expect("build sensor bank");
        sc.record_sensor_bank(&mut bank)
            .expect("record wave108 sensor bank");
        let mut banked = vec![0.0_f64; 15];
        bank.read_delayed(sc.world.time_s(), &mut banked)
            .expect("read wave108 bank");
        assert!(
            (banked[7] - 6.0).abs() < 1.0e-12
                && banked[8].abs() < 1.0e-12
                && (banked[9] - 1.45).abs() < 1.0e-12,
            "moved mocap mesh FramePos expected [6.0, 0.0, 1.45], got {:?}",
            &banked[7..10]
        );
        assert!(
            (banked[5] - 0.50).abs() < 1.0e-9 && (banked[6] - 0.85).abs() < 1.0e-9,
            "banked rangefinder values must match live non-primitive hits: {:?}",
            &banked[5..7]
        );
        // Mocap rangefinder at (6.0, 0.0, 1.25) pointing -Z hits static HeightField at z = 0.50 => 0.75 m!
        assert!(
            (banked[14] - 0.75).abs() < 1.0e-9,
            "mocap-mounted rangefinder must exclude own chassis and hit static hfield at 0.75 m, got {}",
            banked[14]
        );

        // 6. Explicit `<contact><pair>` activating a `contype="0" conaffinity="0"` mesh SDF must
        //    still auto-compile its OctreeSdf rather than failing with MissingCollisionAsset.
        let pair_sdf_xml = r#"<mujoco model="pair_activated_visual_sdf">
  <asset>
    <mesh name="slab"
          vertex="-0.2 -0.2 -0.1  0.2 -0.2 -0.1  0.2 0.2 -0.1  -0.2 0.2 -0.1
                  -0.2 -0.2  0.1  0.2 -0.2  0.1  0.2 0.2  0.1  -0.2 0.2  0.1"
          face="0 2 1  0 3 2  4 5 6  4 6 7  0 1 5  0 5 4  2 3 7  2 7 6  1 2 6  1 6 5  3 0 4  3 4 7"/>
  </asset>
  <worldbody>
    <geom name="slab_sdf" type="sdf" mesh="slab" contype="0" conaffinity="0"/>
    <body name="ball" pos="0 0 0.3">
      <freejoint/>
      <geom name="ball_g" type="sphere" size="0.05" mass="1.0" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="slab_sdf" geom2="ball_g"/>
  </contact>
</mujoco>"#;
        let sc_pair_sdf = LoadedRoboticsScene::from_mjcf_str(
            pair_sdf_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("pair-activated visual SDF must auto-compile OctreeSdf");
        assert!(matches!(
            sc_pair_sdf.world.geom(0).expect("slab_sdf").shape,
            WorldShape::OctreeSdf(_)
        ));
    }

    #[test]
    fn mjcf_wave110_scene_drivetrain_presets_step_ctrl_and_history_scrub_0_ulp() {
        let xml = r#"<mujoco model="optimus_arm_drivetrain_scene">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="shoulder_link" pos="0 0 1.2">
      <joint name="shoulder_pitch" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.04" mass="2.5"/>
      <body name="elbow_link" pos="0.35 0 0">
        <joint name="elbow_pitch" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.30 0 0" size="0.035" mass="1.8"/>
      </body>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load arm scene");
        let id_sh = sc
            .add_joint_drivetrain_preset_by_name("shoulder_pitch", "optimus_rotary_shoulder")
            .expect("attach shoulder harmonic");
        let id_el = sc
            .add_joint_drivetrain_preset_by_name("elbow_pitch", "unitree_g1_qdd_knee")
            .expect("attach elbow qdd");
        assert_eq!((id_sh, id_el), (0, 1));
        assert_eq!(sc.drivetrain_count(), 2);

        sc.set_drivetrain_command(
            id_sh,
            DrivetrainCommand::MotorEncoderPd {
                target_q: -0.35,
                target_qd: 0.0,
                kp_joint: 220.0,
                kd_joint: 22.0,
                ff_torque: 0.0,
            },
        )
        .unwrap();
        sc.set_drivetrain_command(
            id_el,
            DrivetrainCommand::JointPd {
                target_q: -0.25,
                target_qd: 0.0,
                kp: 120.0,
                kd: 12.0,
                ff_torque: 0.0,
            },
        )
        .unwrap();

        for _ in 0..40 {
            sc.step_ctrl_default(&[]).expect("pre-snap step");
        }
        let mut snap = vec![0.0_f64; sc.scene_state_vector_len()];
        sc.pack_scene_state_vector_into(&mut snap).expect("pack");
        let t_snap = sc.world.time_s();

        for _ in 0..60 {
            sc.step_ctrl_default(&[]).expect("run 1");
        }
        let q1 = sc.world.qpos().to_vec();
        let st_sh_1 = sc.drivetrain_state(id_sh).unwrap();
        let st_el_1 = sc.drivetrain_state(id_el).unwrap();
        assert!(
            q1[0] < -0.15 && q1[1] < -0.10,
            "attached harmonic shoulder & QDD elbow must lift arm under step_ctrl: q={q1:?}"
        );
        assert!(sc.last_drivetrain_receipt(id_sh).unwrap().total_dissipated_j() > 0.0);

        // Restore via packed scene_state_vector (the exact path used by SimHistory scrubbing!)
        // and verify 0-ULP bit-identical replay of BOTH joint qpos AND drivetrain states!
        sc.restore_scene_state_vector(t_snap, &snap).expect("restore state vec");
        for _ in 0..60 {
            sc.step_ctrl_default(&[]).expect("run 2");
        }
        assert_eq!(sc.world.qpos()[0].to_bits(), q1[0].to_bits());
        assert_eq!(sc.world.qpos()[1].to_bits(), q1[1].to_bits());
        assert_eq!(sc.drivetrain_state(id_sh).unwrap(), st_sh_1);
        assert_eq!(sc.drivetrain_state(id_el).unwrap(), st_el_1);

        // Restore again and step via split-step `step1` + `step2_ctrl`: must match `step_ctrl` 0-ULP!
        sc.restore_scene_state_vector(t_snap, &snap).expect("restore for step1/step2");
        let dt = sc.default_dt_s;
        for _ in 0..60 {
            sc.step1(dt).expect("step1");
            sc.step2_ctrl(&[], &[]).expect("step2_ctrl");
        }
        assert_eq!(sc.world.qpos()[0].to_bits(), q1[0].to_bits());
        assert_eq!(sc.world.qpos()[1].to_bits(), q1[1].to_bits());
        assert_eq!(sc.drivetrain_state(id_sh).unwrap(), st_sh_1);
        assert_eq!(sc.drivetrain_state(id_el).unwrap(), st_el_1);
    }

    #[test]
    fn mjcf_wave113_custom_drivetrains_shared_bus_and_fwdinv_closure() {
        // Declarative MJCF `<custom><text>` auto-wiring of antagonistic Optimus finger tendons,
        // field-weakened Unitree G1 QDD elbow, 14-bit encoder harmonic shoulder, AND shared 52 V pack!
        let xml = r#"<mujoco model="declarative_drivetrain_robot">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <custom>
    <text name="fs_drivetrain:shoulder" data="optimus_rotary_shoulder enc=14,14"/>
    <text name="fs_drivetrain:elbow" data="unitree_g1_qdd_knee fw=18.0"/>
    <text name="fs_drivetrain:finger#flexor" data="optimus_hand_tendon_flexor"/>
    <text name="fs_drivetrain:finger#extensor" data="optimus_hand_tendon_extensor"/>
    <text name="fs_shared_dc_bus" data="optimus_52v_pack 0.75"/>
  </custom>
  <worldbody>
    <body name="upper" pos="0 0 1.2">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.30 0 0" size="0.03" mass="1.8"/>
      <body name="forearm" pos="0.30 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="1.1"/>
        <body name="finger_link" pos="0.25 0 0">
          <joint name="finger" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0.08 0 0" size="0.01" mass="0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("declarative custom drivetrains load");
        assert_eq!(sc.drivetrain_count(), 4);
        assert_eq!(sc.drivetrain_spec(0).unwrap().motor_encoder_bits, 14);
        assert_eq!(sc.drivetrain_spec(0).unwrap().output_encoder_bits, 14);
        assert_eq!(sc.drivetrain_spec(1).unwrap().motor.max_field_weakening_current_a, 18.0);
        assert!(sc.shared_dc_bus_spec().is_some());
        assert!((sc.shared_dc_bus_state().unwrap().soc_fraction - 0.75).abs() < 1.0e-12);

        sc.set_drivetrain_command(
            0,
            DrivetrainCommand::MotorEncoderPd {
                target_q: -0.30,
                target_qd: 0.0,
                kp_joint: 220.0,
                kd_joint: 20.0,
                ff_torque: 0.0,
            },
        )
        .unwrap();
        sc.set_drivetrain_command(2, DrivetrainCommand::MotorCurrentA(1.2))
            .unwrap();
        for _ in 0..25 {
            sc.step_ctrl_default(&[]).expect("step declarative");
        }
        assert!(sc.last_shared_dc_bus_receipt().is_some());
        assert!(sc.shared_dc_bus_state().unwrap().soc_fraction < 0.75);

        // Scene-level `check_fwdinv` & `extract_forward_snapshot` must include attached drivetrains!
        let audit = sc.check_fwdinv(sc.default_dt_s, &[], 1.0e-8).expect("scene fwdinv");
        assert!(
            audit.receipt.passed,
            "LoadedRoboticsScene::check_fwdinv with drivetrains must close: linf_err={:.3e}",
            audit.receipt.linf_abs_err
        );
        let snap = sc
            .extract_forward_snapshot(sc.default_dt_s, &[])
            .expect("scene parity snap");
        assert!(
            snap.snapshot.qfrc_actuator[0].abs() > 1.0,
            "extract_forward_snapshot must reflect folded drivetrain actuator torque, got {}",
            snap.snapshot.qfrc_actuator[0]
        );

        // Export -> reload round-trip preserves all 4 drivetrains and shared DC bus automatically!
        let exported = sc.export_mjcf_str(false).expect("export declarative");
        let reloaded = LoadedRoboticsScene::from_mjcf_str(
            &exported,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported declarative");
        assert_eq!(reloaded.drivetrain_count(), 4);
        assert!(reloaded.shared_dc_bus_spec().is_some());

        // Invalid custom declaration must fail closed!
        let bad_xml = xml.replace("optimus_52v_pack 0.75", "optimus_52v_pack 1.5");
        assert!(
            LoadedRoboticsScene::from_mjcf_str(
                &bad_xml,
                &RobotImportOptions::default(),
                &RoboticsImportOptions::default(),
            )
            .is_err()
        );
    }

    #[test]
    fn mjcf_wave114_lossless_drivetrain_bus_export_roundtrip_brake_hold_and_fd_jacobians() {
        let xml = r#"<mujoco model="wave114_roundtrip">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="upper" pos="0 0 1.2">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.04" mass="2.2"/>
      <body name="forearm" pos="0.35 0 0">
        <joint name="knee" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.30 0 0" size="0.035" mass="1.8"/>
      </body>
    </body>
  </worldbody>
</mujoco>"#;

        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load base arm");

        // 1. Runtime-attach Optimus rotary shoulder + Unitree H1 M107 IPM knee + shared 52V pack,
        //    mutate SysID-style parameters (`fric`, `stiff`, `vbus`, `kt`, `fw`, `ld`, `brake`, `enc`),
        //    step to draw battery SoC, and prove LOSSLESS MJCF export -> reload round-trip!
        let d0 = sc
            .add_joint_drivetrain_preset_by_name("shoulder", "optimus_rotary_shoulder")
            .unwrap();
        let d1 = sc
            .add_joint_drivetrain_preset_by_name("knee", "unitree_h1_m107_ipm_knee")
            .unwrap();
        let mut s0 = sc
            .drivetrain_spec(d0)
            .unwrap()
            .with_scaled_friction(1.65)
            .unwrap()
            .with_scaled_stiffness(0.72)
            .unwrap()
            .with_field_weakening_current_a(12.0)
            .with_d_inductance_h(1.8e-4)
            .with_holding_brake_torque_nm(1.15)
            .with_magnet_temp_coeff(0.0018)
            .with_encoder_bits(14, 19);
        s0.motor.bus_voltage_v = 50.5;
        s0.motor.torque_constant_nm_per_a = 0.125;
        s0.motor.back_emf_v_s_per_rad = 0.125;
        sc.set_drivetrain_spec(d0, s0).unwrap();
        sc.set_shared_dc_bus_preset("optimus_52v_pack", 0.80)
            .unwrap();
        sc.set_drivetrain_command(
            d0,
            DrivetrainCommand::MotorEncoderPd {
                target_q: -0.35,
                target_qd: 0.0,
                kp_joint: 200.0,
                kd_joint: 18.0,
                ff_torque: 0.0,
            },
        )
        .unwrap();
        sc.set_drivetrain_command(d1, DrivetrainCommand::JointTorque(35.0))
            .unwrap();
        for _ in 0..20 {
            sc.step_ctrl_default(&[]).expect("step before export");
        }
        let soc_before = sc.shared_dc_bus_state().unwrap().soc_fraction;
        assert!(soc_before < 0.80);

        let exported = sc.export_mjcf_str(false).expect("export runtime drivetrains");
        let reloaded = LoadedRoboticsScene::from_mjcf_str(
            &exported,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported runtime drivetrains");
        assert_eq!(reloaded.drivetrain_count(), 2);
        let rs0 = reloaded.drivetrain_spec(0).unwrap();
        assert!((rs0.friction.coulomb_nm - s0.friction.coulomb_nm).abs() < 1.0e-10);
        assert!(
            (transmission_base_stiffness(&rs0.transmission)
                - transmission_base_stiffness(&s0.transmission))
            .abs()
                < 1.0e-6
        );
        assert!((rs0.motor.bus_voltage_v - 50.5).abs() < 1.0e-10);
        assert!((rs0.motor.torque_constant_nm_per_a - 0.125).abs() < 1.0e-10);
        assert!((rs0.motor.back_emf_v_s_per_rad - 0.125).abs() < 1.0e-10);
        assert!((rs0.motor.max_field_weakening_current_a - 12.0).abs() < 1.0e-10);
        assert!((rs0.motor.d_inductance_h - 1.8e-4).abs() < 1.0e-12);
        assert!((rs0.holding_brake_torque_nm - 1.15).abs() < 1.0e-10);
        assert!((rs0.motor.magnet_alpha_per_k - 0.0018).abs() < 1.0e-12);
        assert_eq!(rs0.motor_encoder_bits, 14);
        assert_eq!(rs0.output_encoder_bits, 19);
        assert_eq!(
            *reloaded.drivetrain_spec(1).unwrap(),
            DrivetrainSpec::unitree_h1_m107_ipm_knee_class()
        );
        assert!(
            (reloaded.shared_dc_bus_state().unwrap().soc_fraction - soc_before).abs() < 1.0e-10,
            "exported MJCF must preserve live battery SoC across reload"
        );

        // Detaching shared DC bus must remove `fs_shared_dc_bus` on export!
        sc.clear_shared_dc_bus();
        let exported_nobus = sc.export_mjcf_str(false).expect("export without bus");
        let reloaded_nobus = LoadedRoboticsScene::from_mjcf_str(
            &exported_nobus,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload without bus");
        assert!(reloaded_nobus.shared_dc_bus_spec().is_none());

        // 2. Fresh-eyes Bug A4 regression: `RoboticsWorld::transition_fd`, `RoboticsWorld::inverse_fd`,
        //    and `LoadedRoboticsScene::inverse_fd` must faithfully include attached drivetrains!
        let zero_cmd = WorldCommand::zero(2);
        let lin_w = sc
            .world
            .transition_fd(sc.default_dt_s, &zero_cmd, TransitionFdConfig::default())
            .expect("world transition_fd with drivetrains");
        let lin_sc = sc
            .transition_fd(sc.default_dt_s, &[], TransitionFdConfig::default())
            .expect("scene transition_fd with drivetrains");
        for (a, b) in lin_w.a.iter().zip(lin_sc.a.iter()) {
            assert!(
                (a - b).abs() < 1.0e-9,
                "world and scene transition_fd with drivetrains must match: {a} vs {b}"
            );
        }
        let inv_w = sc
            .world
            .inverse_fd(sc.default_dt_s, &zero_cmd, &[0.0, 0.0], InverseFdConfig::default())
            .expect("world inverse_fd with drivetrains");
        let inv_sc = sc
            .inverse_fd(sc.default_dt_s, &[], &[0.0, 0.0], InverseFdConfig::default())
            .expect("scene inverse_fd with drivetrains");
        for (a, b) in inv_w.df_dv.iter().zip(inv_sc.df_dv.iter()) {
            assert!(
                (a - b).abs() < 1.0e-9,
                "world and scene inverse_fd df_dv must match: {a} vs {b}"
            );
        }
        assert!(
            inv_sc.df_dv[0].abs() > 1.0e-2,
            "folded drivetrain tangent damping must appear in inverse_fd df_dv[0,0], got {}",
            inv_sc.df_dv[0]
        );

        // 3. Power-off failsafe mechanical holding brake (`DrivetrainCommand::BrakeHold`) holds
        //    the heavy arm statically against gravity at ZERO electrical energy!
        sc.reset_to_neutral().expect("reset neutral");
        sc.set_drivetrain_command(d0, DrivetrainCommand::BrakeHold)
            .unwrap();
        sc.set_drivetrain_command(d1, DrivetrainCommand::BrakeHold)
            .unwrap();
        for _ in 0..40 {
            sc.step_ctrl_default(&[]).expect("step brake hold");
            assert_eq!(sc.last_drivetrain_receipt(d0).unwrap().electrical_input_j, 0.0);
            assert_eq!(sc.last_drivetrain_receipt(d1).unwrap().electrical_input_j, 0.0);
        }
        assert!(
            sc.world.qpos()[0].abs() < 0.01 && sc.last_drivetrain_receipt(d0).unwrap().is_sticking,
            "BrakeHold must hold shoulder statically against gravity at 0 W: q={}",
            sc.world.qpos()[0]
        );

        // 4. Declarative MJCF presets `kuka_iiwa_harmonic_j1` & `optimus_linear_ankle` +
        //    closed-loop `DrivetrainCommand::TorqueFeedbackPd` end-to-end inside `LoadedRoboticsScene`!
        let xml_w115 = r#"<mujoco model="iiwa_and_optimus_ankle">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <custom>
    <text name="fs_drivetrain:j1" data="kuka_iiwa_harmonic_j1 mag=0.0012"/>
    <text name="fs_drivetrain:ankle" data="optimus_linear_ankle"/>
  </custom>
  <worldbody>
    <body name="link1" pos="0 0 1.2">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="2.5"/>
      <body name="foot" pos="0.4 0 0">
        <joint name="ankle" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.03" mass="1.0"/>
      </body>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc_w115 = LoadedRoboticsScene::from_mjcf_str(
            xml_w115,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load iiwa_j1 + optimus_linear_ankle MJCF");
        assert_eq!(sc_w115.drivetrain_count(), 2);
        assert!((sc_w115.drivetrain_spec(0).unwrap().motor.magnet_alpha_per_k - 0.0012).abs() < 1.0e-12);
        assert_eq!(sc_w115.drivetrain_spec(0).unwrap().motor_encoder_bits, 19);
        assert_eq!(
            *sc_w115.drivetrain_spec(1).unwrap(),
            DrivetrainSpec::optimus_linear_ankle_roller_screw_class()
        );
        sc_w115
            .set_drivetrain_command(
                0,
                DrivetrainCommand::TorqueFeedbackPd {
                    target_q: -0.30,
                    target_qd: 0.0,
                    kp: 280.0,
                    kd: 24.0,
                    ff_torque: 0.0,
                    torque_fb_gain: 1.5,
                    torque_damp_s: 0.005,
                },
            )
            .unwrap();
        sc_w115
            .set_drivetrain_command(
                1,
                DrivetrainCommand::JointPd {
                    target_q: 0.20,
                    target_qd: 0.0,
                    kp: 120.0,
                    kd: 10.0,
                    ff_torque: 0.0,
                },
            )
            .unwrap();
        for _ in 0..50 {
            sc_w115.step_ctrl_default(&[]).expect("step TorqueFeedbackPd + ankle");
        }
        assert!(
            sc_w115.world.qpos()[0] < -0.10,
            "KUKA iiwa J1 under TorqueFeedbackPd must lift 3.5 kg arm against gravity: q={}",
            sc_w115.world.qpos()[0]
        );

        // 5. Declarative MJCF `fs_differential_drivetrain:<j0>,<j1>` import, `check_fwdinv`
        //    closure, and programmatic attach -> `export_mjcf_xml` -> reload round-trip.
        let xml_diff = r#"<mujoco model="diff_ankle_roundtrip">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="pitch_link" pos="0 0 0.5">
      <joint name="ankle_pitch" type="hinge" axis="0 1 0"/>
      <geom type="sphere" size="0.03" mass="0.2"/>
      <body name="foot" pos="0 0 0">
        <joint name="ankle_roll" type="hinge" axis="1 0 0"/>
        <geom type="box" size="0.09 0.04 0.02" mass="0.7"/>
      </body>
    </body>
  </worldbody>
</mujoco>"#;
        let mut sc_diff = LoadedRoboticsScene::from_mjcf_str(
            xml_diff,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load diff ankle base");
        sc_diff
            .add_differential_drivetrain_preset_by_names(
                "ankle_pitch",
                "ankle_roll",
                "optimus_linear_ankle_pair",
            )
            .expect("attach optimus ankle pair");
        let exported_diff_xml = sc_diff
            .export_mjcf_str(false)
            .expect("export diff ankle MJCF");
        assert!(
            exported_diff_xml.contains("fs_differential_drivetrain:ankle_pitch,ankle_roll")
                && exported_diff_xml.contains("optimus_linear_ankle_pair"),
            "MJCF export must preserve programmatic differential drivetrain preset:\n{exported_diff_xml}"
        );
        let mut reloaded_diff = LoadedRoboticsScene::from_mjcf_str(
            &exported_diff_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported differential ankle MJCF");
        assert_eq!(reloaded_diff.differential_drivetrain_count(), 1);
        assert_eq!(
            *reloaded_diff.differential_drivetrain_pair(0).unwrap(),
            DifferentialDrivetrainPair::optimus_linear_ankle_pair()
        );
        reloaded_diff
            .set_differential_drivetrain_command(
                0,
                DifferentialDrivetrainCommand::JointTorques([35.0, -18.0]),
            )
            .unwrap();
        let fwdinv = reloaded_diff
            .check_fwdinv(0.002, &[], 1.0e-8)
            .expect("diff fwdinv");
        assert!(
            fwdinv.receipt.passed,
            "check_fwdinv must close through differential drivetrain folding: err={:.3e}",
            fwdinv.receipt.linf_abs_err
        );
        assert!(
            (reloaded_diff.default_dt_s - 0.002).abs() < 1.0e-12,
            "reloaded default_dt_s={}",
            reloaded_diff.default_dt_s
        );
        for _ in 0..40 {
            reloaded_diff.step_ctrl_default(&[]).expect("step diff");
        }
        assert!(
            reloaded_diff.world.qpos()[0] > 0.03 && reloaded_diff.world.qpos()[1] < -0.03,
            "reloaded Optimus differential ankle must drive pitch (+) and roll (-): q={:?}",
            reloaded_diff.world.qpos(),
        );
    }

    #[test]
    fn p2_runtime_dcmotor_none_passive_braking_and_vel_ff_slewmax() {
        let xml = r#"
        <mujoco model="p2_dcmotor_channels">
          <option timestep="0.002" gravity="0 0 0"/>
          <worldbody>
            <body name="r0"><joint name="j0" type="hinge" axis="0 0 1"/><geom type="sphere" size="0.1" mass="1"/></body>
            <body name="r1"><joint name="j1" type="hinge" axis="0 0 1"/><geom type="sphere" size="0.1" mass="1"/></body>
            <body name="r2"><joint name="j2" type="hinge" axis="0 0 1"/><geom type="sphere" size="0.1" mass="1"/></body>
          </worldbody>
          <actuator>
            <dcmotor name="brake" joint="j0" resistance="1.0" motorconst="0.5" input="none"/>
            <dcmotor name="vel_slew" joint="j1" resistance="1.0" motorconst="0.5" input="vel" controller="0 0 1.5 8.0"/>
            <dcmotor name="ff_slew" joint="j2" resistance="1.0" motorconst="0.5" input="ff" controller="0 0 0 5.0"/>
          </actuator>
        </mujoco>
        "#;
        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load p2 dcmotor scene");
        sc.world
            .reset_state(0.0, &[0.0, 0.0, 0.0], &[5.0, 0.0, 0.0])
            .expect("set initial spin");

        // Even with non-zero ctrl[0], input="none" applies V = 0 passive back-EMF braking!
        for _ in 0..100 {
            sc.step_ctrl_default(&[99.0, 4.0, 2.0]).expect("step p2");
        }
        assert!(
            sc.world.qvel()[0] < 3.0 && sc.world.qvel()[0] > 0.0,
            "passive back-EMF brake should decelerate rotor 0 smoothly: qvel0={}",
            sc.world.qvel()[0]
        );
        assert!(
            sc.world.qvel()[1] > 0.5 && sc.world.qvel()[2] > 0.5,
            "slew-limited vel & ff actuators should accelerate rotors 1 & 2: {:?}",
            sc.world.qvel()
        );
    }

    #[test]
    fn p3_automatic_actuator_lengthrange_joint_limit_and_spatial_tendon_arm() {
        // 1-link limited joint + spatial tendon spanning world anchor (0, 0, 0.3) to link site (0.4, 0, 0)
        // on a hinge limited to [-pi/4, +pi/4].
        // Analytic tendon length L(theta) = sqrt((0.4 cos(theta))^2 + (0.4 sin(theta) - 0.3)^2)
        // = sqrt(0.25 - 0.24 sin(theta)):
        //   min at theta = +pi/4 => sqrt(0.25 - 0.24 * sqrt(2)/2) ≈ 0.283361
        //   max at theta = -pi/4 => sqrt(0.25 + 0.24 * sqrt(2)/2) ≈ 0.647847
        let xml = r#"
        <mujoco model="p3_arm_muscle">
          <compiler angle="radian"/>
          <option timestep="0.005" gravity="0 0 -9.81"/>
          <worldbody>
            <site name="s_world" pos="0 0 0.3"/>
            <body name="arm" pos="0 0 0">
              <joint name="shoulder" type="hinge" axis="0 -1 0" limited="true" range="-0.7853981633974483 0.7853981633974483"/>
              <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="1.0"/>
              <site name="s_arm" pos="0.4 0 0"/>
            </body>
          </worldbody>
          <tendon>
            <spatial name="biceps">
              <site site="s_world"/>
              <site site="s_arm"/>
            </spatial>
          </tendon>
          <actuator>
            <muscle name="biceps_mus" tendon="biceps" force="100"/>
            <motor name="shoulder_mot" joint="shoulder" gear="2.0"/>
          </actuator>
        </mujoco>
        "#;
        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load p3 arm muscle");

        // Record world state before lengthrange to prove non-destructive execution!
        sc.world
            .reset_state(0.123, &[0.21], &[-0.37])
            .expect("seed state");
        let cp_before = sc.checkpoint_full();

        // 1. Bounded joint motor with use_limit = true copies 2 * [-pi/4, +pi/4] directly.
        let r_mot = sc
            .compute_actuator_lengthrange(
                1,
                LengthRangeOptions {
                    mode: LengthRangeMode::All,
                    use_limit: true,
                    ..LengthRangeOptions::default()
                },
            )
            .expect("motor lengthrange");
        assert_eq!(r_mot.source, LengthRangeSource::JointLimit);
        assert!(r_mot.converged);
        assert!((r_mot.range[0] + core::f64::consts::FRAC_PI_2).abs() < 1.0e-12);
        assert!((r_mot.range[1] - core::f64::consts::FRAC_PI_2).abs() < 1.0e-12);

        // 2. Spatial-tendon muscle via automatic damped simulation (`evalAct`).
        let r_mus = sc
            .compute_actuator_lengthrange(
                0,
                LengthRangeOptions {
                    mode: LengthRangeMode::Muscle,
                    use_existing: true,
                    use_limit: false,
                    accel: 20.0,
                    timeconst: 0.5,
                    timestep: 0.01,
                    int_total: 6.0,
                    interval: 1.5,
                    tol_range: 0.05,
                    ..LengthRangeOptions::default()
                },
            )
            .expect("muscle lengthrange");
        assert_eq!(r_mus.source, LengthRangeSource::Simulated);
        assert!(r_mus.converged, "muscle lengthrange failed to converge: {r_mus:?}");
        let s45 = core::f64::consts::FRAC_1_SQRT_2;
        let expected_min = (0.25_f64 - 0.24 * s45).sqrt();
        let expected_max = (0.25_f64 + 0.24 * s45).sqrt();
        assert!(
            (r_mus.range[0] - expected_min).abs() < 2.0e-3,
            "min len {} != analytic {expected_min}",
            r_mus.range[0]
        );
        assert!(
            (r_mus.range[1] - expected_max).abs() < 2.0e-3,
            "max len {} != analytic {expected_max}",
            r_mus.range[1]
        );
        assert_eq!(sc.actuator_length_range(0), Some(r_mus.range));

        // Live world state MUST remain bit-for-bit identical!
        let cp_after = sc.checkpoint_full();
        assert_eq!(cp_after.time_s().to_bits(), cp_before.time_s().to_bits());
        assert_eq!(cp_after.activations(), cp_before.activations());
        assert_eq!(sc.world.qpos(), cp_before.world().qpos());
        assert_eq!(sc.world.qvel(), cp_before.world().qvel());
    }

    #[test]
    fn r2_calibrated_brown_conrady_pinhole_and_fisheye_reprojection() {
        let xml = r#"
        <mujoco model="r2_optics">
          <compiler angle="radian"/>
          <worldbody>
            <camera name="calib_pinhole" pos="0 0 0"
                    resolution="64 48"
                    focalpixel="52 50"
                    principalpixel="3.5 -2.25"
                    distortion="-0.12 0.03 0.002 -0.0015 -0.005 0 0 0"
                    output="rgb depth flow"/>
            <camera name="wide_fisheye" pos="0 0 0"
                    projection="fisheye"
                    fovy="200"
                    resolution="32 32"
                    distortion="0.02 -0.004 0 0 0 0 0 0"/>
            <geom name="front_wall" type="box" pos="0 0 -2.0" size="5 5 0.05" rgba="0.8 0.3 0.2 1"/>
            <geom name="behind_ring" type="sphere" pos="0 1.0 0.15" size="0.35" rgba="0.2 0.9 0.3 1"/>
            <body name="marker" pos="0.35 -0.20 -1.6">
              <joint type="slide" axis="1 0 0"/>
              <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
              <site name="marker_site" pos="0 0 0" size="0.02"/>
              <geom name="marker_ball" type="sphere" size="0.05"/>
            </body>
          </worldbody>
          <sensor>
            <camprojection name="proj_pinhole" site="marker_site" camera="calib_pinhole"/>
            <camprojection name="proj_fisheye" site="marker_site" camera="wide_fisheye"/>
          </sensor>
        </mujoco>
        "#;
        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load r2_optics");

        // Verify metadata preservation.
        let p_info = sc.camera_info_by_name("calib_pinhole").expect("p_info");
        assert_eq!(p_info.projection, MjcfCameraProjection::Perspective);
        assert_eq!(p_info.output.as_deref(), Some("rgb depth flow"));
        assert!(p_info.distortion.is_some());
        let f_info = sc.camera_info_by_name("wide_fisheye").expect("f_info");
        assert_eq!(f_info.projection, MjcfCameraProjection::Fisheye);

        // Verify CamProjection sensor matches forward/inverse ray unprojection to < 1e-9 px!
        let mut sens = vec![0.0_f64; sc.sensor_bank.total_dim];
        sc.evaluate_sensors(&mut sens).expect("sensors");
        let uv_pinhole = [sens[0], sens[1]];
        let uv_fisheye = [sens[2], sens[3]];
        let ray_cam_p = sc.camera_meta[sc.camera_index_by_name["calib_pinhole"]]
            .to_ray_camera_spec(64, 48)
            .expect("ray_cam_p");
        let ray_cam_f = sc.camera_meta[sc.camera_index_by_name["wide_fisheye"]]
            .to_ray_camera_spec(32, 32)
            .expect("ray_cam_f");
        let uv_p_direct = fs_query::ray_batch::project_camera_point(
            &ray_cam_p,
            &ColliderPose::IDENTITY,
            [0.35, -0.20, -1.6],
        )
        .expect("proj_p")
        .expect("vis_p");
        let uv_f_direct = fs_query::ray_batch::project_camera_point(
            &ray_cam_f,
            &ColliderPose::IDENTITY,
            [0.35, -0.20, -1.6],
        )
        .expect("proj_f")
        .expect("vis_f");
        assert!(
            (uv_pinhole[0] - uv_p_direct[0]).abs().max((uv_pinhole[1] - uv_p_direct[1]).abs())
                < 1.0e-9,
            "pinhole CamProjection {uv_pinhole:?} != calibrated {uv_p_direct:?}"
        );
        assert!(
            (uv_fisheye[0] - uv_f_direct[0]).abs().max((uv_fisheye[1] - uv_f_direct[1]).abs())
                < 1.0e-9,
            "fisheye CamProjection {uv_fisheye:?} != calibrated {uv_f_direct:?}"
        );
        // Verify off-center distortion actually moved pixel away from naive undistorted center.
        assert!((uv_pinhole[0] - (32.0 + 52.0 * (0.35 / 1.6))).abs() > 1.0);

        // Verify 200-deg fisheye top-edge ray looks BEHIND z_cam == 0 (z_w > 0) and hits `behind_ring`!
        let (_, top_dir) = sc.camera_pixel_ray("wide_fisheye", 32, 32, 16, 0).expect("ray");
        assert!(
            top_dir[2] > 0.0,
            "200-deg fisheye edge ray must point behind camera z=0 plane, got {top_dir:?}"
        );
        let fish_frame = sc
            .render_camera_channels("wide_fisheye", 32, 32, 10.0, false, CameraOutputMask::SEGMENTATION)
            .expect("fish render");
        let behind_gid = sc.geom_id_by_name["behind_ring"] as i32;
        assert!(
            fish_frame.geom_ids.contains(&behind_gid),
            "200-deg fisheye must observe sphere located behind z=0 plane"
        );
    }

    #[test]
    fn r2_lights_hard_shadows_procedural_checker_pbr_and_skybox() {
        let xml = r#"
        <mujoco model="r2_lighting">
          <asset>
            <texture name="sky" type="skybox" builtin="gradient" rgb1="0.2 0.5 0.9" rgb2="0.9 0.7 0.4"/>
            <texture name="grid" type="2d" builtin="checker" rgb1="0.9 0.9 0.9" rgb2="0.1 0.1 0.1"/>
            <material name="floor_mat" texture="grid" texrepeat="2 2" rgba="1 1 1 1" roughness="0.8"/>
            <material name="chrome_mat" rgba="0.9 0.9 0.95 1" metallic="0.95" roughness="0.12"/>
          </asset>
          <worldbody>
            <light name="sun" type="directional" pos="0 0 10" dir="0 0 -1"
                   castshadow="true" diffuse="0.85 0.85 0.85" ambient="0.08 0.08 0.08" specular="0.6 0.6 0.6"/>
            <camera name="view" pos="0 -3.2 1.8" xyaxes="1 0 0 0 0.48 0.88" fovy="55"/>
            <geom name="floor" type="plane" size="5 5 0.1" material="floor_mat"/>
            <geom name="occluder" type="box" pos="0 0 0.9" size="0.35 0.35 0.08" material="chrome_mat"/>
            <body name="dummy" pos="5 5 1">
              <joint type="slide" axis="0 0 1"/>
              <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
              <geom type="sphere" size="0.05"/>
            </body>
          </worldbody>
        </mujoco>
        "#;
        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load r2_lighting");

        let mask = CameraOutputMask::RGB | CameraOutputMask::SEGMENTATION;
        let with_shadows = sc
            .render_camera_channels_with_options(
                "view",
                48,
                36,
                20.0,
                false,
                mask,
                CameraRenderOptions {
                    enable_shadows: true,
                    ..CameraRenderOptions::default()
                },
            )
            .expect("render with shadows");
        let without_shadows = sc
            .render_camera_channels_with_options(
                "view",
                48,
                36,
                20.0,
                false,
                mask,
                CameraRenderOptions {
                    enable_shadows: false,
                    ..CameraRenderOptions::default()
                },
            )
            .expect("render without shadows");

        let floor_gid = sc.geom_id_by_name["floor"] as i32;
        let mut shadowed_floor_pixels = 0usize;
        let mut min_unshadowed_floor_luma = 255u16;
        let mut max_unshadowed_floor_luma = 0u16;
        let mut sky_pixels = 0usize;
        let mut sky_differs_from_legacy_bg = 0usize;
        for i in 0..(48 * 36) {
            let r_s = u16::from(with_shadows.rgb_u8[3 * i]);
            let g_s = u16::from(with_shadows.rgb_u8[3 * i + 1]);
            let b_s = u16::from(with_shadows.rgb_u8[3 * i + 2]);
            let luma_s = (r_s + g_s + b_s) / 3;
            let r_u = u16::from(without_shadows.rgb_u8[3 * i]);
            let g_u = u16::from(without_shadows.rgb_u8[3 * i + 1]);
            let b_u = u16::from(without_shadows.rgb_u8[3 * i + 2]);
            let luma_u = (r_u + g_u + b_u) / 3;
            if with_shadows.geom_ids[i] == floor_gid {
                if luma_u > luma_s + 20 {
                    shadowed_floor_pixels += 1;
                }
                min_unshadowed_floor_luma = min_unshadowed_floor_luma.min(luma_u);
                max_unshadowed_floor_luma = max_unshadowed_floor_luma.max(luma_u);
            } else if with_shadows.geom_ids[i] < 0 {
                sky_pixels += 1;
                if [
                    with_shadows.rgb_u8[3 * i],
                    with_shadows.rgb_u8[3 * i + 1],
                    with_shadows.rgb_u8[3 * i + 2],
                ] != [24, 28, 36]
                {
                    sky_differs_from_legacy_bg += 1;
                }
            }
        }
        assert!(
            shadowed_floor_pixels >= 8,
            "overhead occluder must cast deterministic hard shadow onto floor (got {shadowed_floor_pixels} pixels)"
        );
        assert!(
            max_unshadowed_floor_luma > min_unshadowed_floor_luma + 80,
            "procedural checker texture must produce dark and light tiles on floor (min={min_unshadowed_floor_luma}, max={max_unshadowed_floor_luma})"
        );
        assert!(
            sky_pixels > 0 && sky_differs_from_legacy_bg == sky_pixels,
            "gradient skybox must shade all sky pixels (sky={sky_pixels}, non_legacy={sky_differs_from_legacy_bg})"
        );
    }

    #[test]
    fn r2_analytical_optical_flow_and_outer_only_philox_noise_invariance() {
        let xml = r#"
        <mujoco model="r2_flow">
          <option gravity="0 0 0" timestep="0.002"/>
          <worldbody>
            <camera name="eye" pos="0 0 0" resolution="32 24"
                    focalpixel="28 28" principalpixel="1.5 -1.0"
                    distortion="-0.08 0.02 0.001 -0.001 0 0 0 0"/>
            <body name="mover" pos="0.15 -0.10 -1.8">
              <freejoint name="fj"/>
              <inertial pos="0 0 0" mass="1.0" diaginertia="0.04 0.04 0.04"/>
              <geom name="ball" type="sphere" size="0.45" rgba="0.2 0.6 0.9 1"/>
            </body>
          </worldbody>
        </mujoco>
        "#;
        let mut sc = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load r2_flow");

        let qpos = sc.world.qpos().to_vec();
        let mut qvel = sc.world.qvel().to_vec();
        qvel[0] = 0.6;
        qvel[1] = -0.8;
        qvel[2] = 0.4;
        qvel[3] = 0.7;
        qvel[4] = -0.5;
        qvel[5] = 0.35;
        sc.world.reset_state(0.0, &qpos, &qvel).expect("reset_state");

        let cp_before = sc.checkpoint_full();
        let frame = sc
            .render_camera_channels(
                "eye",
                32,
                24,
                10.0,
                false,
                CameraOutputMask::ALL,
            )
            .expect("render flow");
        assert_eq!(frame.optical_flow_px_s.len(), 32 * 24 * 2);

        // Pick a central hit pixel on the sphere and verify analytical flow vs central FD!
        let ball_gid = sc.geom_id_by_name["ball"] as i32;
        let (col, row) = (16u32, 12u32);
        let idx = (row * 32 + col) as usize;
        assert_eq!(frame.geom_ids[idx], ball_gid);
        let du = frame.optical_flow_px_s[2 * idx];
        let dv = frame.optical_flow_px_s[2 * idx + 1];
        assert!(du.hypot(dv) > 1.0, "moving sphere must produce nonzero flow, got ({du}, {dv})");

        // Reconstruct the hit point in body frame and compare projection at t ± eps.
        let (orig, dir) = sc.camera_pixel_ray("eye", 32, 24, col, row).expect("ray");
        let dist = frame.distance_m[idx];
        let p_hit0 = [
            orig[0] + dist * dir[0],
            orig[1] + dist * dir[1],
            orig[2] + dist * dir[2],
        ];
        let model = Arc::clone(sc.world.model());
        let fk0 = forward_kinematics_into(
            &model,
            BaseState::stationary(Se3::identity()),
            sc.world.qpos(),
            sc.world.qvel(),
            &mut sc.art_ws,
        )
        .expect("fk0");
        let tw0 = fk0.body_twist[0];
        let r0 = fk0.world_from_link[0].rotation();
        let p0 = fk0.world_from_link[0].translation();
        let vw = r0.rotate(tw0.linear).expect("vw");
        let ww = r0.rotate(tw0.angular).expect("ww");
        let r_rel = [p_hit0[0] - p0.x, p_hit0[1] - p0.y, p_hit0[2] - p0.z];
        let pt_vel = [
            vw.x + (ww.y * r_rel[2] - ww.z * r_rel[1]),
            vw.y + (ww.z * r_rel[0] - ww.x * r_rel[2]),
            vw.z + (ww.x * r_rel[1] - ww.y * r_rel[0]),
        ];
        let ray_cam = sc.camera_meta[sc.camera_index_by_name["eye"]]
            .to_ray_camera_spec(32, 24)
            .expect("ray_cam");
        let eps = 1.0e-7;
        let uv_p = fs_query::ray_batch::project_camera_point(
            &ray_cam,
            &ColliderPose::IDENTITY,
            [
                p_hit0[0] + eps * pt_vel[0],
                p_hit0[1] + eps * pt_vel[1],
                p_hit0[2] + eps * pt_vel[2],
            ],
        )
        .expect("uv+")
        .expect("vis+");
        let uv_m = fs_query::ray_batch::project_camera_point(
            &ray_cam,
            &ColliderPose::IDENTITY,
            [
                p_hit0[0] - eps * pt_vel[0],
                p_hit0[1] - eps * pt_vel[1],
                p_hit0[2] - eps * pt_vel[2],
            ],
        )
        .expect("uv-")
        .expect("vis-");
        let fd_u = (uv_p[0] - uv_m[0]) / (2.0 * eps);
        let fd_v = (uv_p[1] - uv_m[1]) / (2.0 * eps);
        let err = (du - fd_u).abs().max((dv - fd_v).abs());
        assert!(
            err < 1.0e-5,
            "rendered optical flow ({du}, {dv}) != central FD ({fd_u}, {fd_v}), err={err:e}"
        );

        // Outer-only deterministic Philox RGB-D noise: bit-identical across repeats, differs across frames,
        // and leaves physics checkpoint 0-ULP unchanged!
        let noisy_opts = CameraRenderOptions {
            rgb_noise_std: 8.0,
            depth_noise_std_m: 0.01,
            depth_noise_quad_m: 0.005,
            noise_seed: 0xDEAD_BEEF_1234_5678,
            frame_index: 7,
            ..CameraRenderOptions::default()
        };
        let n1 = sc
            .render_camera_channels_with_options(
                "eye",
                32,
                24,
                10.0,
                false,
                CameraOutputMask::RGB | CameraOutputMask::DEPTH,
                noisy_opts,
            )
            .expect("noisy1");
        let n2 = sc
            .render_camera_channels_with_options(
                "eye",
                32,
                24,
                10.0,
                false,
                CameraOutputMask::RGB | CameraOutputMask::DEPTH,
                noisy_opts,
            )
            .expect("noisy2");
        let n3 = sc
            .render_camera_channels_with_options(
                "eye",
                32,
                24,
                10.0,
                false,
                CameraOutputMask::RGB | CameraOutputMask::DEPTH,
                CameraRenderOptions {
                    frame_index: 8,
                    ..noisy_opts
                },
            )
            .expect("noisy3");
        assert_eq!(n1.rgb_u8, n2.rgb_u8, "Philox RGB noise must be deterministic");
        assert_eq!(n1.depth_m, n2.depth_m, "Philox depth noise must be deterministic");
        assert_ne!(n1.rgb_u8, frame.rgb_u8, "RGB noise must perturb clean frame");
        assert_ne!(n1.depth_m, frame.depth_m, "Depth noise must perturb clean frame");
        assert_ne!(n1.rgb_u8, n3.rgb_u8, "Frame counter must produce independent noise stream");

        let cp_after = sc.checkpoint_full();
        assert_eq!(cp_after.time_s().to_bits(), cp_before.time_s().to_bits());
        assert_eq!(sc.world.qpos(), cp_before.world().qpos());
        assert_eq!(sc.world.qvel(), cp_before.world().qvel());
    }

    #[test]
    fn q4_mjcf_skin_zero_dof_and_se3_eval() {
        let skn_asset = fs_io::SkinAsset {
            name: "arm_sleeve".to_owned(),
            material: None,
            rgba: [0.3, 0.6, 0.9, 1.0],
            inflate: 0.005,
            group: 0,
            vertices: vec![
                [0.0, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.0, 0.2, 0.0],
            ],
            texcoords: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            faces: vec![[0, 1, 2]],
            bones: vec![fs_io::SkinBone {
                body_name: "arm".to_owned(),
                bind_pos: [0.0, 0.0, 0.0],
                bind_quat: [1.0, 0.0, 0.0, 0.0],
                vert_ids: vec![0, 1, 2],
                vert_weights: vec![1.0, 1.0, 1.0],
            }],
        };
        let skn_bytes = fs_io::write_skn_bytes(&skn_asset);

        let xml = r#"
<mujoco model="q4_skin_arm">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="arm" pos="0 0 0">
      <joint name="elbow" type="hinge" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="1.0"/>
    </body>
  </worldbody>
  <skin name="arm_sleeve" file="sleeve.skn" inflate="0.005" rgba="0.3 0.6 0.9 1"/>
</mujoco>
"#;
        let mut bins = BTreeMap::new();
        bins.insert("sleeve.skn".to_owned(), skn_bytes);
        let mut scene = LoadedRoboticsScene::from_mjcf_with_virtual_assets(
            xml,
            "",
            &BTreeMap::new(),
            &bins,
        )
        .expect("load skinned scene");

        // Zero physics DOFs added by <skin>.
        assert_eq!(scene.world.model().qpos_count(), 1);
        assert_eq!(scene.world.model().dof_count(), 1);
        assert_eq!(scene.skin_count(), 1);
        assert_eq!(scene.skin(0).expect("skin").vertices.len(), 3);

        // Rotate hinge by +pi/2 about +Z: [0.2, 0, 0] -> [0, 0.2, 0], normal stays +Z, inflate adds +0.005 to Z.
        let half_pi = core::f64::consts::FRAC_PI_2;
        scene
            .world
            .reset_state(0.0, &[half_pi], &[0.0])
            .expect("reset_state");
        let mut verts = vec![[0.0; 3]; 3];
        let mut normals = vec![[0.0; 3]; 3];
        scene
            .evaluate_skin_mesh(0, &mut verts, &mut normals)
            .expect("eval skin");
        assert!(verts[0][0].abs() < 1.0e-6);
        assert!(verts[0][1].abs() < 1.0e-6);
        assert!((verts[0][2] - 0.005).abs() < 1.0e-6);
        assert!(verts[1][0].abs() < 1.0e-6);
        assert!((verts[1][1] - 0.2).abs() < 1.0e-6);
        assert!((verts[1][2] - 0.005).abs() < 1.0e-6);
        assert!((normals[1][2] - 1.0).abs() < 1.0e-6);

        // .mjz round-trip preserves bundled .skn and evaluates identically.
        let (mjz_bytes, _) = scene
            .export_mjz_bytes("model.xml", false, ZipReadLimits::default())
            .expect("pack mjz");
        let mut reloaded = LoadedRoboticsScene::from_mjz_bytes(
            &mjz_bytes,
            Some("model"),
            ZipReadLimits::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload mjz");
        reloaded
            .world
            .reset_state(0.0, &[half_pi], &[0.0])
            .expect("reset_state reloaded");
        let mut verts2 = vec![[0.0; 3]; 3];
        let mut normals2 = vec![[0.0; 3]; 3];
        reloaded
            .evaluate_skin_mesh(0, &mut verts2, &mut normals2)
            .expect("eval reloaded skin");
        assert_eq!(verts, verts2, ".mjz round-trip skin evaluation must be bit-identical");
        assert_eq!(normals, normals2);
    }

    #[test]
    fn q4_needhull_skips_visual_only_meshes_and_reuses_compiled_cache() {
        let xml = r#"
<mujoco model="q4_needhull_cache">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="col_box" vertex="-0.05 -0.05 -0.05  0.05 -0.05 -0.05  0.05 0.05 -0.05  -0.05 0.05 -0.05  -0.05 -0.05 0.05  0.05 -0.05 0.05  0.05 0.05 0.05  -0.05 0.05 0.05"/>
    <mesh name="vis_facade" vertex="-0.1 -0.1 0  0.1 -0.1 0  0.1 0.1 0  -0.1 0.1 0  0 0 0.08"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="2 2 0.1"/>
    <body name="block" pos="0 0 0.2">
      <freejoint name="fj"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.002 0.002 0.002"/>
      <geom name="g_col" type="mesh" mesh="col_box" contype="1" conaffinity="1"/>
      <geom name="g_vis" type="mesh" mesh="vis_facade" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"#;
        let mut cache = CompiledAssetCache::new(1024 * 1024);
        let mut s1 = LoadedRoboticsScene::from_mjcf_with_compiled_cache(
            xml,
            "",
            &BTreeMap::new(),
            &BTreeMap::new(),
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
            &mut cache,
        )
        .expect("first cached load");
        assert_eq!(s1.load_receipt.skipped_visual_geoms, 1);
        assert_eq!(cache.mesh_count(), 2);
        assert_eq!(cache.mesh_hits(), 0);

        // Second load must hit CompiledAssetCache for BOTH meshes with zero rebuild
        // and simulate bit-identically!
        let mut s2 = LoadedRoboticsScene::from_mjcf_with_compiled_cache(
            xml,
            "",
            &BTreeMap::new(),
            &BTreeMap::new(),
            &MjcfParseOptions::default(),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
            &mut cache,
        )
        .expect("second cached load");
        assert_eq!(cache.mesh_hits(), 2, "second load must hit cache for both meshes");

        for _ in 0..10 {
            let _ = s1.step_ctrl_default(&[]).expect("step s1");
            let _ = s2.step_ctrl_default(&[]).expect("step s2");
        }
        assert_eq!(s1.world.qpos(), s2.world.qpos(), "0-ULP parity across cached reloads");
        assert_eq!(s1.world.qvel(), s2.world.qvel());
    }
}
