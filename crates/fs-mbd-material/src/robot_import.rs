#![forbid(unsafe_code)]
//! Lower quarantined [`fs_io::UrdfDocument`] and [`fs_io::MjcfDocument`] ASTs
//! into validated [`fs_mbd::articulated::ArticulatedModel`] instances plus
//! equalities, typed contact compliance ([`ComplianceParam`]), geoms, sites,
//! cameras, actuators, sensors, tendons, keyframes, and auditable
//! [`RobotImportReceipt`] records.
//!
//! Layer: L3 (`FLUX`).
//!
//! Key safety & physics guarantees:
//! - **Default-on `fusestatic` parallel-axis welding**: folds non-referenced
//!   fixed-joint child links bottom-up into their surviving parent using the
//!   exact centroidal parallel-axis formula (`I = I_a + R I_b R^T + mu (|d|² 1 - d d^T)`
//!   with `mu = m_a m_b / (m_a + m_b)`), preserving 100% of total mass, CoM, and
//!   world-origin spatial inertia while emitting a mandatory [`WeldedLinkRecord`]
//!   for every welded link. Set `fuse_static: Some(false)` to keep explicit fixed links.
//! - **`inertiafromgeom` (`Auto` / `True` / `False`)**: computes exact analytic
//!   primitive inertias (`Sphere`, `Box`, `Cylinder`, `Capsule`, `Ellipsoid`)
//!   and `C = 20` / `C = 12` / `Convex` mesh inertias via [`crate::mesh_inertia`],
//!   recording every inferred body in [`RobotImportReceipt::inferred_inertias`].
//! - **Fail-closed anti-silent-repair inertia policy**: invalid triangle-inequality
//!   inertias (`I_0 + I_1 < I_2`) are **refused by default** (`ImportError::InvalidInertiaTriangle`),
//!   ignoring untrusted XML `<compiler balanceinertia="true"/>` hints. Only an
//!   explicit caller-supplied [`InertiaRepairPolicy::BalanceToMean`] replaces
//!   principal moments with `(I_0 + I_1 + I_2) / 3`, logs a [`RepairedInertiaRecord`],
//!   and monotonically downgrades [`RobotImportReceipt::authority`] to `Estimated`.

use crate::mesh_inertia::{
    DEFAULT_TRIANGLE_RTOL, MeshInertiaError, MeshInertiaMode, balance_inertia_to_mean,
    check_inertia_triangle_inequality, compute_mesh_inertia_capped, jacobi_symmetric_3x3,
};
use core::fmt;
use fs_contact::interface_binding::pair_mixing::{
    ComplianceParam, ContactDamping, ContactFriction, ContactImpedance, ContactStiffness,
};
use fs_ga::{GaError, Mat3, Quat, Se3, So3, Vec3};
use fs_io::mjcf::{
    MjcfActuator, MjcfActuatorKind, MjcfActuatorTarget, MjcfBody, MjcfCameraProjection,
    MjcfDocument, MjcfEquality, MjcfEqualityKind, MjcfError, MjcfGeom, MjcfGeomType, MjcfJoint,
    MjcfJointType, MjcfKeyframe, MjcfLightType, MjcfMaterialAsset, MjcfMeshInertia, MjcfOption,
    MjcfParseOptions, MjcfPluginInstance, MjcfPose, MjcfSensor, MjcfSensorKind, MjcfSkin,
    MjcfSolRef, MjcfSpatialTendonNode, MjcfTendon, MjcfTendonKind, MjcfTextureAsset,
    generate_builtin_mesh, parse_mjcf_str_with_options,
};
use fs_io::urdf::{
    InertiaFromGeom, InferredInertiaRecord, RepairedInertiaRecord, RobotImportReceipt,
    UrdfDocument, UrdfError, UrdfGeom, UrdfGeomRole, UrdfGeometry, UrdfJoint, UrdfJointType,
    UrdfOrigin, UrdfParseOptions, WeldedLinkRecord, parse_urdf_str_with_options,
};
use fs_mbd::articulated::equality::{
    DEFAULT_MAX_EQUALITY_ROWS, EqualityConstraint, EqualitySet,
};
use fs_mbd::articulated::tendon::{
    CompiledTendon, CrossTreeArmaturePolicy, SiteAttachment, SpatialPathItem, TendonError,
    TendonKind, TendonLimits, TendonSpec, TendonSpringLaw, TendonWorkspace, WrapGeomAttachment,
    evaluate_tendon_into,
};
use fs_mbd::articulated::transmission::{
    BrokenRodPolicy, JointGear, SiteSpec as TransmissionSiteSpec, SpatialGear, Transmission,
};
use fs_mbd::articulated::{
    ArticulatedError, ArticulatedModel, ArticulatedWorkspace, BaseState, JointKind,
    JointLimitPolicy, JointLimits, JointModel, Link, SpatialInertia, append_planar_joint,
    forward_kinematics_into,
};
use fs_mbd::sensors::{
    CameraSpec, CollisionTarget, ContactFieldMask, ContactMatchTarget, ContactReduction,
    ContactSensorConfig, FrameAxis, FrameRef, GeomShape, GeomSpec, RayDataFieldMask,
    RoboticsSensorKind, SensorBinding, SensorCameraProjection, SensorError, SensorScene,
    SensorStage, SiteShape, SiteSpec as SensorSiteSpec,
};
use fs_qty::{Dimensionless, Length, Time};
use std::collections::{BTreeMap, BTreeSet};

/// Alias of [`fs_io::urdf::RobotImportReceipt`] inside the robotics import layer.
pub type ImportReceipt = RobotImportReceipt;

const SYMMETRY_RTOL: f64 = 64.0 * f64::EPSILON;
const DEFAULT_CARRIER_MASS_KG: f64 = 1.0e-9;
const DEFAULT_CARRIER_INERTIA: f64 = 1.0e-12;

/// Caller-owned policy for physically inconsistent rotational inertia tensors.
///
/// Untrusted XML `<compiler balanceinertia="true"/>` attributes NEVER override
/// [`Self::Refuse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InertiaRepairPolicy {
    /// Fail closed with [`ImportError::InvalidInertiaTriangle`] or [`ImportError::NonPositiveInertia`].
    #[default]
    Refuse,
    /// Explicit caller opt-in: replace principal moments with `(I_0 + I_1 + I_2) / 3`,
    /// emit a [`RepairedInertiaRecord`], and downgrade [`RobotImportReceipt::authority`]
    /// to `Estimated`. Still refuses tensors whose trace mean is `<= 0`.
    BalanceToMean,
}

/// Caller-supplied triangle mesh payload for `inertiafromgeom` without hidden disk I/O.
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleMeshData {
    /// Vertex positions `[x, y, z]`.
    pub vertices: Vec<[f64; 3]>,
    /// Zero-based triangle vertex indices `[i0, i1, i2]`.
    pub triangles: Vec<[u32; 3]>,
}

/// Configuration controlling lowering of a [`UrdfDocument`] or [`MjcfDocument`].
#[derive(Debug, Clone, PartialEq)]
pub struct RobotImportOptions {
    /// Override `fusestatic` welding (`None` honors document compiler setting, which defaults to `true`).
    pub fuse_static: Option<bool>,
    /// Override `inertiafromgeom` (`None` honors document compiler setting, which defaults to `Auto`).
    pub inertia_from_geom: Option<InertiaFromGeom>,
    /// Fail-closed inertia validation / opt-in repair policy (default [`InertiaRepairPolicy::Refuse`]).
    pub inertia_repair: InertiaRepairPolicy,
    /// Fallback material density `[kg/m³]` when a collision geom omits density (default `1000.0`).
    pub default_density_kg_m3: f64,
    /// Uniform shell thickness `[m]` used when a mesh/geom specifies `shellinertia="true"` (default `0.001`).
    pub default_shell_thickness_m: f64,
    /// Fixed link names that MUST NOT be welded away even when `fuse_static` is `true`.
    pub keep_links: BTreeSet<String>,
    /// Keep fixed links directly referenced by body-level equality constraints (default `true`).
    pub preserve_equality_links: bool,
    /// Optional explicit carrier inertia for intermediate links of URDF `planar` or multi-joint MJCF bodies.
    pub carrier_inertia: Option<SpatialInertia>,
    /// Fallback positive velocity limit when position bounds lack explicit speed (`1e6`).
    pub default_velocity_limit: f64,
    /// Fallback positive effort limit when position bounds lack explicit effort (`1e6`).
    pub default_effort_limit: f64,
    /// Caller-supplied decoded triangle meshes keyed by mesh asset name (file stem for URDF, `name` for MJCF).
    pub meshes: BTreeMap<String, TriangleMeshData>,
    /// Default mesh inertia mode when inferring inertia from URDF meshes (default [`MeshInertiaMode::Exact`]).
    pub mesh_inertia_mode: MeshInertiaMode,
    /// Attach a 6-DoF `Free` joint to root links in URDF when not already connected by `floating` (default `false`).
    pub floating_root: bool,
    /// When `true`, configure limited scalar joints with [`JointLimitPolicy::UnilateralConstraint`] using joint margin.
    pub unilateral_joint_limits: bool,
    /// Active equality constraint row budget (default [`DEFAULT_MAX_EQUALITY_ROWS`]).
    pub max_equality_rows: usize,
    /// Caller-supplied sub-documents keyed by model name for resolving MJCF `<attach model="..."/>` (`N6`).
    pub attached_models: BTreeMap<String, MjcfDocument>,
}

impl Default for RobotImportOptions {
    fn default() -> Self {
        Self {
            fuse_static: None,
            inertia_from_geom: None,
            inertia_repair: InertiaRepairPolicy::Refuse,
            default_density_kg_m3: 1000.0,
            default_shell_thickness_m: 0.001,
            keep_links: BTreeSet::new(),
            preserve_equality_links: true,
            carrier_inertia: None,
            default_velocity_limit: 1.0e6,
            default_effort_limit: 1.0e6,
            meshes: BTreeMap::new(),
            mesh_inertia_mode: MeshInertiaMode::Exact,
            floating_root: false,
            unilateral_joint_limits: false,
            max_equality_rows: DEFAULT_MAX_EQUALITY_ROWS,
            attached_models: BTreeMap::new(),
        }
    }
}

/// Structured refusal from URDF/MJCF lowering into `fs-mbd`.
#[derive(Debug, Clone, PartialEq)]
pub enum ImportError {
    /// Upstream URDF parser error.
    Urdf(UrdfError),
    /// Upstream MJCF parser error.
    Mjcf(MjcfError),
    /// Principal moments violated `I_0 + I_1 >= I_2` under [`InertiaRepairPolicy::Refuse`].
    InvalidInertiaTriangle {
        /// Offending link name.
        link: String,
        /// Sorted principal moments `[I0, I1, I2]` `[kg·m²]`.
        moments: [f64; 3],
        /// Positive violation `I_2 - (I_0 + I_1)`.
        deficit: f64,
    },
    /// One or more principal moments were `<= 0` or non-finite (or mean `<= 0` under `BalanceToMean`).
    NonPositiveInertia {
        /// Offending link name.
        link: String,
        /// Principal moments `[I0, I1, I2]`.
        moments: [f64; 3],
    },
    /// Supplied inertia matrix was non-symmetric beyond tolerance.
    NonSymmetricInertia {
        /// Offending link name.
        link: String,
        /// Largest symmetry defect.
        defect: f64,
    },
    /// Mass was non-finite or `<= 0` on a retained rigid body.
    InvalidMass {
        /// Offending link name.
        link: String,
        /// Observed mass `[kg]`.
        mass_kg: f64,
    },
    /// Retained rigid body lacked `<inertial>` and could not infer one from geoms.
    MissingInertial {
        /// Offending link name.
        link: String,
    },
    /// `inertiafromgeom` required a triangle mesh not present in `options.meshes` or inline MJCF vertices.
    MissingMeshAsset {
        /// Owning link name.
        link: String,
        /// Mesh identifier or URI.
        mesh: String,
    },
    /// Mesh inertia integration failed.
    MeshInertia {
        /// Owning link name.
        link: String,
        /// Underlying mesh inertia refusal.
        source: MeshInertiaError,
    },
    /// Constraint or actuator referenced an unknown link, joint, or site.
    UnknownReference {
        /// Reference category.
        context: &'static str,
        /// Missing identifier.
        name: String,
    },
    /// URDF `<mimic>` targeted a non-scalar joint (e.g. `fixed`, `floating`, `spherical`, `planar`).
    UnsupportedMimicJoint {
        /// Dependent joint name.
        follower: String,
        /// Independent joint name.
        driver: String,
        /// Explanation.
        reason: &'static str,
    },
    /// `solref` could not be mapped into [`ComplianceParam`].
    InvalidSolRef {
        /// Context string.
        context: String,
        /// Raw `[a, b]`.
        raw: [f64; 2],
    },
    /// No dynamic or fixed links remained after excluding empty `world`.
    EmptyModel,
    /// Invalid [`RobotImportOptions`] field.
    InvalidOption(&'static str),
    /// `fs-mbd` articulated model admission refused.
    Articulated(ArticulatedError),
    /// `fs-mbd` tendon compilation or evaluation refused.
    Tendon(TendonError),
    /// `fs-mbd` sensor scene validation refused.
    Sensor(SensorError),
    /// Auxiliary actuator, sensor, tendon, or keyframe could not be lowered cleanly.
    UnsupportedAuxiliary {
        /// Category (`"actuator"`, `"sensor"`, `"tendon"`, `"keyframe"`).
        context: &'static str,
        /// Element name (or synthetic index label).
        name: String,
        /// Concrete refusal detail.
        reason: String,
    },
    /// `fs-ga` pose/rotation admission refused.
    Geometry(GaError),
}

impl From<UrdfError> for ImportError {
    fn from(e: UrdfError) -> Self {
        Self::Urdf(e)
    }
}

impl From<MjcfError> for ImportError {
    fn from(e: MjcfError) -> Self {
        Self::Mjcf(e)
    }
}

impl From<ArticulatedError> for ImportError {
    fn from(e: ArticulatedError) -> Self {
        Self::Articulated(e)
    }
}

impl From<TendonError> for ImportError {
    fn from(e: TendonError) -> Self {
        Self::Tendon(e)
    }
}

impl From<SensorError> for ImportError {
    fn from(e: SensorError) -> Self {
        Self::Sensor(e)
    }
}

impl From<GaError> for ImportError {
    fn from(e: GaError) -> Self {
        Self::Geometry(e)
    }
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Urdf(e) => write!(f, "URDF parse error: {e}"),
            Self::Mjcf(e) => write!(f, "MJCF parse error: {e}"),
            Self::InvalidInertiaTriangle {
                link,
                moments,
                deficit,
            } => write!(
                f,
                "link {link:?} inertia {moments:?} violates triangle inequality I_0 + I_1 >= I_2 (deficit {deficit}); opt into InertiaRepairPolicy::BalanceToMean to repair with Estimated authority"
            ),
            Self::NonPositiveInertia { link, moments } => {
                write!(f, "link {link:?} inertia moments must be strictly positive: {moments:?}")
            }
            Self::NonSymmetricInertia { link, defect } => {
                write!(f, "link {link:?} inertia is non-symmetric (defect {defect})")
            }
            Self::InvalidMass { link, mass_kg } => {
                write!(f, "link {link:?} mass must be finite and positive, got {mass_kg}")
            }
            Self::MissingInertial { link } => {
                write!(f, "link {link:?} has no valid inertial specification")
            }
            Self::MissingMeshAsset { link, mesh } => {
                write!(
                    f,
                    "link {link:?} needs decoded mesh {mesh:?} in RobotImportOptions::meshes for inertiafromgeom"
                )
            }
            Self::MeshInertia { link, source } => {
                write!(f, "link {link:?} mesh inertia failed: {source}")
            }
            Self::UnknownReference { context, name } => {
                write!(f, "unknown {context} reference {name:?}")
            }
            Self::UnsupportedMimicJoint {
                follower,
                driver,
                reason,
            } => write!(
                f,
                "unsupported URDF <mimic> from {follower:?} to {driver:?}: {reason}"
            ),
            Self::InvalidSolRef { context, raw } => {
                write!(f, "invalid solref {raw:?} in {context}")
            }
            Self::EmptyModel => f.write_str("imported model contains zero articulated links"),
            Self::InvalidOption(msg) => write!(f, "invalid RobotImportOptions: {msg}"),
            Self::Articulated(e) => write!(f, "articulated model admission refused: {e}"),
            Self::Tendon(e) => write!(f, "tendon lowering refused: {e}"),
            Self::Sensor(e) => write!(f, "sensor scene validation refused: {e}"),
            Self::UnsupportedAuxiliary {
                context,
                name,
                reason,
            } => write!(f, "cannot lower {context} {name:?}: {reason}"),
            Self::Geometry(e) => write!(f, "Lie-group pose admission refused: {e}"),
        }
    }
}

impl std::error::Error for ImportError {}

/// Lowered collision/visual shape geometry in coherent SI units (half-sizes!).
#[derive(Debug, Clone, PartialEq)]
pub enum LoweredShape {
    /// Infinite half-space plane (`+z` normal).
    Plane,
    /// Heightfield asset reference.
    Hfield {
        /// Asset name.
        name: String,
    },
    /// Sphere of given radius `[m]`.
    Sphere {
        /// Radius `[m]`.
        radius_m: f64,
    },
    /// Axis-aligned box with half-extents `[hx, hy, hz]` `[m]`.
    Box {
        /// Half-extents `[m]`.
        half_extents_m: [f64; 3],
    },
    /// Right circular cylinder along local `z`.
    Cylinder {
        /// Radius `[m]`.
        radius_m: f64,
        /// Half-length `[m]`.
        half_length_m: f64,
    },
    /// Capsule along local `z`.
    Capsule {
        /// Radius `[m]`.
        radius_m: f64,
        /// Cylindrical half-length `[m]`.
        half_length_m: f64,
    },
    /// Ellipsoid with semi-axes `[a, b, c]` `[m]`.
    Ellipsoid {
        /// Semi-axes `[m]`.
        semiaxes_m: [f64; 3],
    },
    /// Mesh asset reference.
    Mesh {
        /// Mesh identifier or URI.
        name: String,
        /// Nonzero scale `[sx, sy, sz]`.
        scale: [f64; 3],
        /// Requested mesh inertia mode.
        inertia_mode: MeshInertiaMode,
    },
    /// Signed distance field geom (MuJoCo `<geom type="sdf"/>` backed by a
    /// `<extension><plugin>` instance or caller-supplied `ParametricSdf`/`OctreeSdf`).
    Sdf {
        /// Optional mesh/SDF asset identifier from `mesh="..."` (empty if omitted).
        name: String,
        /// Resolved `<plugin instance="..."/>` name (from the geom or referenced mesh asset).
        plugin_instance: Option<String>,
        /// Resolved `<plugin plugin="..."/>` identifier (e.g. `"mujoco.sdf.bowl"`).
        plugin_name: Option<String>,
        /// Resolved `<config key="..." value="..."/>` parameters from the plugin instance.
        config: BTreeMap<String, String>,
    },
}

/// Geom anchored to its surviving `ArticulatedModel` link (or world / mocap body if `link_index == None`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredGeom {
    /// Optional geom name.
    pub name: Option<String>,
    /// Surviving link index (`None` for static world geoms and kinematic mocap geoms).
    pub link_index: Option<usize>,
    /// Owning mocap body index when anchored to a `<body mocap="true">` (`link_index == None`).
    pub mocap_body: Option<usize>,
    /// Surviving link name (`"world"` for static world geoms, or the mocap body name).
    pub link_name: String,
    /// Pose expressed in the surviving link's body frame (post-`fusestatic`!), or in the owning mocap body's local frame when `mocap_body.is_some()`.
    pub pose_in_link: Se3,
    /// Shape with half-size convention.
    pub shape: LoweredShape,
    /// `true` for visual-only geoms (`contype == 0 && conaffinity == 0`).
    pub is_visual: bool,
    /// Collision type bitmask.
    pub contype: u32,
    /// Collision affinity bitmask.
    pub conaffinity: u32,
    /// Contact dimension (`1 | 3 | 4 | 6`).
    pub condim: u8,
    /// Five-component friction `[slide1, slide2, spin, roll1, roll2]`.
    pub friction: ContactFriction,
    /// Typed normal contact compliance (`solref`).
    pub compliance: ComplianceParam,
    /// Contact impedance (`solimp`).
    pub impedance: ContactImpedance,
    /// Activation margin `[m]`.
    pub margin_m: f64,
    /// Detection gap `[m]`.
    pub gap_m: f64,
    /// Nonnegative translated-cone contact adhesion pull `[N]` (MuJoCo `geom/adhesion`).
    pub adhesion_n: f64,
    /// Contact parameter blending weight for equal-priority pairs (MuJoCo `geom/solmix`, default `1.0`).
    pub solmix: f64,
    /// Contact priority.
    pub priority: i32,
    /// Display/collision group.
    pub group: i32,
    /// Optional `<asset><material>` reference name (`R2`).
    pub material: Option<String>,
    /// Optional RGBA color.
    pub rgba: Option<[f64; 4]>,
    /// Local-frame 6D moving surface velocity `[vx, vy, vz, wx, wy, wz]` (`[m/s, rad/s]`).
    pub surface_vel: [f64; 6],
    /// Whether this geom uses MuJoCo's ellipsoid fluid interaction model (`fluidshape="ellipsoid"`).
    pub fluid_shape_ellipsoid: bool,
    /// Ellipsoid fluid coefficients `[blunt_drag, slender_drag, angular_drag, kutta_lift, magnus_lift]`.
    pub fluid_coef: [f64; 5],
}

/// Site anchored to its surviving `ArticulatedModel` link (or world / mocap body if `None`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredSite {
    /// Optional site name.
    pub name: Option<String>,
    /// Surviving link index (`None` for world or mocap body).
    pub link_index: Option<usize>,
    /// Owning mocap body index when anchored to a `<body mocap="true">` (`link_index == None`).
    pub mocap_body: Option<usize>,
    /// Surviving link name (`"world"` for world sites, or the mocap body name).
    pub link_name: String,
    /// Pose in surviving link frame (post-`fusestatic`!), or in the owning mocap body's local frame when `mocap_body.is_some()`.
    pub pose_in_link: Se3,
    /// Site geometric shape type (default `Sphere` in MJCF).
    pub site_type: MjcfGeomType,
    /// Site half-sizes `[m]`.
    pub size: [f64; 3],
    /// Group ID.
    pub group: i32,
    /// Optional mesh asset name for `SiteShape::Mesh` (`<site type="mesh" mesh="..."/>`).
    pub mesh: Option<String>,
}

/// Camera anchored to its surviving `ArticulatedModel` link (or world / mocap body if `None`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredCamera {
    /// Optional camera name.
    pub name: Option<String>,
    /// Surviving link index (`None` for world or mocap body).
    pub link_index: Option<usize>,
    /// Owning mocap body index when anchored to a `<body mocap="true">` (`link_index == None`).
    pub mocap_body: Option<usize>,
    /// Surviving link name.
    pub link_name: String,
    /// Pose in surviving link frame (post-`fusestatic`!), or in the owning mocap body's local frame when `mocap_body.is_some()`.
    pub pose_in_link: Se3,
    /// Vertical field of view `[rad]` for perspective cameras, or full vertical viewport
    /// extent `[m]` when `orthographic == true` (matching MuJoCo `cam_fovy`).
    pub fovy_rad: f64,
    /// Inter-pupillary stereo baseline `[m]` (`>= 0`, MuJoCo `cam_ipd`, default `0.068`).
    pub ipd_m: f64,
    /// Orthographic projection toggle (`true` => parallel rays with vertical extent `fovy_rad` `[m]`).
    pub orthographic: bool,
    /// Camera projection family (`perspective` | `orthographic` | `fisheye`, `R2`).
    pub projection: MjcfCameraProjection,
    /// Optional 8-coefficient lens distortion (`Brown–Conrady` or `Kannala–Brandt`, `R2`).
    pub distortion: Option<[f64; 8]>,
    /// Optional space-separated VLA output modality hint (e.g. `"rgb depth flow"`, `R2`).
    pub output: Option<String>,
    /// Optional authored sensor resolution `[width, height]` (`<camera resolution="..."/>`).
    pub resolution: Option<[u32; 2]>,
    /// Optional physical sensor size `[sx, sy]` `[m]` (`sensorsize`).
    pub sensor_size: Option<[f64; 2]>,
    /// Optional physical focal length `[fx, fy]` `[m]` (`focal`).
    pub focal: Option<[f64; 2]>,
    /// Optional pixel focal length `[fx, fy]` `[px]` (`focalpixel`).
    pub focal_pixel: Option<[f64; 2]>,
    /// Optional physical principal point offset `[cx, cy]` `[m]` (`principal`).
    pub principal: Option<[f64; 2]>,
    /// Optional pixel principal point offset `[cx, cy]` `[px]` (`principalpixel`).
    pub principal_pixel: Option<[f64; 2]>,
    /// Tracking mode.
    pub mode: String,
    /// Optional target body name.
    pub target: Option<String>,
}

/// Scene light lowered from MJCF `<light>` in `<worldbody>` or `<body>` (`R2`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredLight {
    /// Optional light name.
    pub name: Option<String>,
    /// Surviving link index (`None` for world or mocap body).
    pub link_index: Option<usize>,
    /// Owning mocap body index when anchored to a `<body mocap="true">` (`link_index == None`).
    pub mocap_body: Option<usize>,
    /// Surviving link name (`"world"` for world lights, or the mocap body name).
    pub link_name: String,
    /// Local position `[x, y, z]` `[m]` in the surviving link/mocap/world frame (post-`fusestatic`).
    pub pos_in_link: [f64; 3],
    /// Local emission direction `[dx, dy, dz]` in the surviving link/mocap/world frame.
    pub dir_in_link: [f64; 3],
    /// Tracking mode (`"fixed"`, `"track"`, `"trackcom"`, `"targetbody"`, `"targetbodycom"`).
    pub mode: String,
    /// Optional target body name for tracking modes.
    pub target: Option<String>,
    /// Light emission family (`Spot`, `Directional`, `Point`).
    pub light_type: MjcfLightType,
    /// Active toggle.
    pub active: bool,
    /// Cast hard shadows toggle.
    pub castshadow: bool,
    /// Diffuse RGB color `[0..1]`.
    pub diffuse: [f64; 3],
    /// Ambient RGB color `[0..1]`.
    pub ambient: [f64; 3],
    /// Specular RGB color `[0..1]`.
    pub specular: [f64; 3],
    /// Distance attenuation `[const, linear, quad]`.
    pub attenuation: [f64; 3],
    /// Spotlight half-angle cutoff `[deg]`.
    pub cutoff_deg: f64,
    /// Spotlight angular exponent.
    pub exponent: f64,
    /// Photometric intensity scale.
    pub intensity: f64,
    /// Soft-shadow bulb radius `[m]`.
    pub bulbradius: f64,
    /// Finite light range `[m]` (`0.0` = unbounded).
    pub range: f64,
}

/// Kinematic mocap body lowered from MJCF `<body mocap="true">`.
///
/// Mocap bodies are direct children of `worldbody` with zero joints and
/// caller-controlled world poses (`d->mocap_pos` / `d->mocap_quat` in MuJoCo).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredMocapBody {
    /// Unique body name from MJCF.
    pub name: String,
    /// Initial world pose `T_world_from_mocap` at load time.
    pub initial_pose: Se3,
}

/// Binding linking a world-anchored spatial [`EqualityConstraint`] (`Connect`, `Weld`, or `Distance`)
/// to a [`LoweredMocapBody`], so updating the mocap body's pose at runtime moves the constraint target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoweredMocapEqualityBinding {
    /// Final index in [`ImportedRobotModel::equalities`].
    pub equality_index: usize,
    /// Index in [`ImportedRobotModel::mocap_bodies`].
    pub mocap_index: usize,
    /// Target anchor point expressed in the mocap body's local frame `[m]`.
    pub local_anchor: Vec3,
    /// Constant relative orientation `R_a0^{-1} * R_m0` for [`EqualityConstraint::Weld`]
    /// (so at runtime `relpose = local_rel_rot * R_mocap^{-1}`), or `None` for `Connect`/`Distance`.
    pub local_rel_rot: Option<So3>,
}

/// Explicit `<contact><pair/>` override lowered with typed [`ComplianceParam`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredContactPair {
    /// Optional pair name.
    pub name: Option<String>,
    /// First geom name.
    pub geom1: String,
    /// Second geom name.
    pub geom2: String,
    /// Contact dimension (`1 | 3 | 4 | 6`).
    pub condim: u8,
    /// Typed 5-component friction.
    pub friction: ContactFriction,
    /// Typed normal compliance converted from sign-dependent `solref`.
    pub compliance: ComplianceParam,
    /// Optional typed tangential/spin/roll friction compliance (`solreffriction`).
    pub friction_compliance: Option<ComplianceParam>,
    /// Typed contact impedance.
    pub impedance: ContactImpedance,
    /// Margin `[m]`.
    pub margin_m: f64,
    /// Gap `[m]`.
    pub gap_m: f64,
    /// Nonnegative translated-cone contact adhesion pull `[N]` (MuJoCo `pair/adhesion`).
    pub adhesion_n: f64,
}

/// Per-joint constraint impedance and actuator force clamp parameters lowered from MJCF
/// `solreflimit`/`solimplimit`, `solreffriction`/`solimpfriction`, and `actuatorfrcrange`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LoweredJointConstraintParams {
    /// Optional unilateral joint-limit compliance (`solreflimit`).
    pub limit_compliance: Option<ComplianceParam>,
    /// Optional unilateral joint-limit impedance (`solimplimit`).
    pub limit_impedance: Option<ContactImpedance>,
    /// Optional dry joint-friction compliance (`solreffriction`).
    pub friction_compliance: Option<ComplianceParam>,
    /// Optional dry joint-friction impedance (`solimpfriction`).
    pub friction_impedance: Option<ContactImpedance>,
    /// Optional asymmetric scalar-joint actuator generalized-force clamp `[lo, hi]`
    /// (`actuatorfrclimited="true"` + `actuatorfrcrange="lo hi"`, MuJoCo `jnt_actfrcrange`).
    pub actuator_frc_range: Option<[f64; 2]>,
}

/// Per-equality constraint impedance parameters lowered from MJCF `solref`/`solimp`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoweredEqualityParams {
    /// Typed constraint compliance converted from sign-dependent `solref`.
    pub compliance: ComplianceParam,
    /// Typed constraint impedance (`solimp`).
    pub impedance: ContactImpedance,
}

/// Complete lowered robotics model ready for `fs-mbd` stepping and downstream adapters.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedRobotModel {
    /// Validated `fs-mbd` articulated tree or multi-tree kinematic forest.
    pub model: ArticulatedModel,
    /// Lookup from surviving link name -> `model.links()` index.
    pub link_index_by_name: BTreeMap<String, usize>,
    /// Lookup from welded fixed link name -> `(surviving_link_index, surviving_from_welded)`.
    pub welded_frame_map: BTreeMap<String, (usize, Se3)>,
    /// Lookup from source joint name -> `model.links()` index carrying that joint.
    pub joint_link_by_name: BTreeMap<String, usize>,
    /// Joint name per link index (if any).
    pub joint_names_by_link: Vec<Option<String>>,
    /// Per-link joint limit/friction impedance overrides (aligned 1-to-1 with `model.links()`).
    pub joint_constraint_params: Vec<LoweredJointConstraintParams>,
    /// Lowered passive bilateral equalities (`Connect`, `Weld`, `Distance`, `JointPoly` incl. URDF `<mimic>`, and `TendonPoly`).
    pub equalities: EqualitySet,
    /// Per-equality `solref`/`solimp` parameters (aligned 1-to-1 with `equalities.constraints()`).
    pub equality_params: Vec<LoweredEqualityParams>,
    /// Raw MJCF tendon polynomial equalities retained alongside lowered [`EqualityConstraint::TendonPoly`] rows in `equalities`.
    pub tendon_equalities: Vec<MjcfEquality>,
    /// Raw MJCF deformable flex equalities (`<flex>`, `<flexstrain>`) retained for `robotics_flex` lowering (`Q2`).
    pub flex_equalities: Vec<MjcfEquality>,
    /// Explicit contact pair overrides with typed [`ComplianceParam`].
    pub contact_pairs: Vec<LoweredContactPair>,
    /// Excluded body-name contact pairs `(body1, body2)`.
    pub contact_excludes: Vec<(String, String)>,
    /// All retained geoms anchored in surviving link frames.
    pub geoms: Vec<LoweredGeom>,
    /// All sites anchored in surviving link frames.
    pub sites: Vec<LoweredSite>,
    /// All cameras anchored in surviving link frames.
    pub cameras: Vec<LoweredCamera>,
    /// All scene lights anchored in surviving link, mocap, or world frames (`R2`).
    pub lights: Vec<LoweredLight>,
    /// Parsed `<asset><material>` definitions keyed by name (`R2`).
    pub materials: BTreeMap<String, MjcfMaterialAsset>,
    /// Parsed `<asset><texture>` definitions keyed by name (`R2`).
    pub textures: BTreeMap<String, MjcfTextureAsset>,
    /// Parsed visual Linear Blend Skinning `<skin>` definitions (`Q4`).
    pub skins: Vec<MjcfSkin>,
    /// Kinematic mocap bodies lowered from top-level MJCF `<body mocap="true">`.
    pub mocap_bodies: Vec<LoweredMocapBody>,
    /// Runtime bindings from spatial equality constraints (`Connect`, `Weld`, `Distance`) to mocap bodies.
    pub mocap_equality_bindings: Vec<LoweredMocapEqualityBinding>,
    /// Parsed actuator specifications retained for actuator adapters.
    pub actuators: Vec<MjcfActuator>,
    /// Parsed sensor specifications retained for sensor adapters.
    pub sensors: Vec<MjcfSensor>,
    /// Parsed tendon specifications retained for tendon adapters.
    pub tendons: Vec<MjcfTendon>,
    /// Parsed keyframes.
    pub keyframes: Vec<MjcfKeyframe>,
    /// Parsed `<custom>` numeric, text, and tuple metadata (`MjcfCustom::default()` for URDF).
    pub custom: fs_io::mjcf::MjcfCustom,
    /// Parsed `<extension><plugin><instance>` declarations retained for plugin actuators/sensors (`N6`/`R3`).
    pub plugin_instances: Vec<MjcfPluginInstance>,
    /// Transformed triangle/point-cloud mesh assets keyed by declared mesh name
    /// (with MJCF `scale`, `refpos`, and `refquat` already applied; used by `<sensor><tactile>`).
    pub meshes: BTreeMap<String, TriangleMeshData>,
    /// Principal-inertia frame shift `iframe = authored_from_aligned` applied to
    /// single-body floating roots aligned via `<freejoint align="true"/>` or
    /// `<compiler alignfree="true"/>` (needed to map aligned inertias back into
    /// the authored MJCF body frame during `export_mjcf_str` copyback).
    pub aligned_free_body_iframes: BTreeMap<String, Se3>,
    /// Parsed simulation options (`MjcfOption::default()` for URDF).
    pub option: MjcfOption,
    /// Total mass added by synthetic intermediate carrier links (`planar` / multi-joint MJCF bodies) `[kg]`.
    pub carrier_mass_kg: f64,
    /// Complete quarantine, welding, inference, and repair receipt.
    pub receipt: RobotImportReceipt,
}

/// Typed actuator transmission and validated clamp parameters lowered from [`MjcfActuator`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredActuator {
    /// Optional actuator name from source XML.
    pub name: Option<String>,
    /// Source actuator preset tag (`Motor`, `Position`, `Velocity`, `DcMotor`, etc.).
    pub kind: MjcfActuatorKind,
    /// Resolved `fs-mbd` transmission anchored in post-`fusestatic` link/site/tendon indices.
    pub transmission: Transmission,
    /// Active control clamp `[lo, hi]` when `ctrl_limited` is set.
    pub ctrl_range: Option<[f64; 2]>,
    /// Active output force/torque clamp `[lo, hi]` when `force_limited` is set.
    pub force_range: Option<[f64; 2]>,
    /// Active internal activation clamp `[lo, hi]` when `act_limited` is set.
    pub act_range: Option<[f64; 2]>,
    /// Look-ahead activation flag (`actearly="true"`): force evaluates `a_{k+1}` instead of `a_k`.
    pub act_early: bool,
    /// Validated actuator-side armature (already reflected onto joint DOFs during import).
    pub armature: f64,
}

/// Lowered MJCF `<sensor><tactile geom="..." mesh="..."/>` descriptor ready for
/// runtime `TactileTaxelSensor` compilation (`fs-runtime`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredTactileSensor {
    /// Index into [`LoweredSensorBank::bindings`].
    pub binding_index: usize,
    /// Sensor name (or synthetic fallback `"tactile_{idx}"`).
    pub name: String,
    /// Raw index into [`ImportedRobotModel::geoms`] of the sensorized geom.
    pub raw_geom_index: usize,
    /// Surviving articulated link index (`None` for world or mocap geom).
    pub link_index: Option<usize>,
    /// Owning mocap body index when mounted on a `<body mocap="true">`.
    pub mocap_body: Option<usize>,
    /// Pose of the sensorized geom in its owning link (or mocap body) frame.
    pub pose_in_link: Se3,
    /// Mesh asset name supplying the taxel vertices and outward normals.
    pub mesh_name: String,
    /// Taxel vertex positions in geom local coordinates `[m]` (with mesh `scale`/`refpos`/`refquat` applied).
    pub vertices: Vec<[f64; 3]>,
    /// Optional triangle face indices `[i0, i1, i2]` for exact area-weighted outward normals.
    pub triangles: Vec<[u32; 3]>,
}

/// Lowered `<sensor><plugin .../>` descriptor (`N6`/`R3`, e.g. `mujoco.sensor.touch_grid`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredPluginSensor {
    /// Index into [`LoweredSensorBank::bindings`].
    pub binding_index: usize,
    /// Zero-based plugin sensor slot passed to [`fs_mbd::sensors::SensorPlugin`].
    pub plugin_id: usize,
    /// Sensor name.
    pub name: String,
    /// Resolved plugin identifier (e.g. `"mujoco.sensor.touch_grid"`).
    pub plugin: String,
    /// Optional `<extension><plugin><instance name="..."/>` name.
    pub instance: Option<String>,
    /// Optional resolved mounting site index in [`SensorScene::sites`].
    pub site_index: Option<usize>,
    /// Merged `<config key="..." value="..."/>` attributes.
    pub config: BTreeMap<String, String>,
    /// Evaluation stage.
    pub stage: SensorStage,
    /// Scalar output dimension.
    pub dim: usize,
}

/// Lowered `<sensor><user .../>` descriptor (`R3`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredUserSensor {
    /// Index into [`LoweredSensorBank::bindings`].
    pub binding_index: usize,
    /// Zero-based user sensor slot passed to [`fs_mbd::sensors::UserSensorCallback`].
    pub user_id: usize,
    /// Sensor name.
    pub name: String,
    /// Evaluation stage.
    pub stage: SensorStage,
    /// Scalar output dimension.
    pub dim: usize,
}

/// Contiguous `fs-mbd` sensor bank and companion [`SensorScene`] lowered from [`ImportedRobotModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredSensorBank {
    /// Ordered sensor bindings with tightly packed contiguous `offset`s.
    pub bindings: Vec<SensorBinding>,
    /// Optional source sensor names aligned 1:1 with [`Self::bindings`].
    pub names: Vec<Option<String>>,
    /// Total contiguous `f64` scalar count required in `sensordata`.
    pub total_dim: usize,
    /// Validated attachment tables (sites, primitive geoms, cameras) indexed by [`Self::bindings`].
    pub scene: SensorScene,
    /// Transformed triangle meshes backing [`SiteShape::Mesh`] entries (`R3`).
    pub site_meshes: Vec<TriangleMeshData>,
    /// Lowered MJCF `<sensor><tactile>` descriptors aligned by [`LoweredTactileSensor::binding_index`].
    pub tactile_sensors: Vec<LoweredTactileSensor>,
    /// Lowered MJCF `<sensor><plugin>` descriptors (`N6`/`R3`).
    pub plugin_sensors: Vec<LoweredPluginSensor>,
    /// Lowered MJCF `<sensor><user>` descriptors (`R3`).
    pub user_sensors: Vec<LoweredUserSensor>,
}

/// Validated simulation keyframe snapshot lowered from [`MjcfKeyframe`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredKeyframe {
    /// Optional keyframe name.
    pub name: Option<String>,
    /// Finite simulation timestamp `[s]`.
    pub time_s: f64,
    /// Generalized positions (`len == model.qpos_count()`), with `Ball`/`Free` quaternions unit-normalized.
    pub qpos: Vec<f64>,
    /// Generalized velocities (`len == model.dof_count()`), all finite.
    pub qvel: Vec<f64>,
    /// Actuator activation vector (all finite).
    pub act: Vec<f64>,
    /// Actuator control vector (`len == actuators.len()`), all finite.
    pub ctrl: Vec<f64>,
    /// Mocap body positions (`len % 3 == 0`, all finite).
    pub mpos: Vec<f64>,
    /// Mocap body unit quaternions `[w, x, y, z]` (`len % 4 == 0`, peak-scaled normalized).
    pub mquat: Vec<f64>,
}

impl LoweredKeyframe {
    /// Express a solver snapshot in MJCF coordinates. A free joint stores
    /// displacement from its initial frame internally, but MJCF stores its
    /// world pose. Angular velocity stays in body axes in both conventions.
    pub fn to_mjcf(&self, model: &ArticulatedModel) -> Result<MjcfKeyframe, ImportError> {
        let mut key = MjcfKeyframe {
            name: self.name.clone(),
            time_s: self.time_s,
            qpos: self.qpos.clone(),
            qvel: self.qvel.clone(),
            act: self.act.clone(),
            ctrl: self.ctrl.clone(),
            mpos: self.mpos.clone(),
            mquat: self.mquat.clone(),
        };
        map_free_joint_frames(model, Some(&mut key.qpos), &mut key.qvel, Ok)?;
        Ok(key)
    }
}

/// Change only the free-joint components. An omitted MJCF position already
/// defaults to the solver's neutral position, even if a velocity was given.
fn map_free_joint_frames(
    model: &ArticulatedModel,
    mut qpos: Option<&mut [f64]>,
    qvel: &mut [f64],
    frame_map: impl Fn(Se3) -> Result<Se3, GaError>,
) -> Result<(), ImportError> {
    if qpos.as_ref().is_some_and(|q| q.len() != model.qpos_count())
        || qvel.len() != model.dof_count()
    {
        return Err(aux_err(
            "keyframe",
            "state",
            "state dimensions do not match model",
        ));
    }
    for (index, link) in model.links().iter().enumerate() {
        if link.joint().kind() != JointKind::Free {
            continue;
        }
        let frame = frame_map(link.parent_from_child_zero())?;
        if let Some(positions) = qpos.as_deref_mut() {
            let q = model.qpos_adr(index).ok_or_else(|| {
                aux_err("keyframe", "qpos", "missing free-joint position address")
            })?;
            let p = &mut positions[q..q + 7];
            let rotation = So3::try_from_quat(Quat {
                w: p[3],
                x: p[4],
                y: p[5],
                z: p[6],
            })?;
            let pose = Se3::from_parts(rotation, Vec3::new(p[0], p[1], p[2]))?;
            let mapped = frame.compose(pose)?;
            let t = mapped.translation();
            let r = *mapped.rotation().as_quat();
            p.copy_from_slice(&[t.x, t.y, t.z, r.w, r.x, r.y, r.z]);
        }
        let v = model
            .dof_adr(index)
            .ok_or_else(|| aux_err("keyframe", "qvel", "missing free-joint velocity address"))?;
        let linear = &mut qvel[v..v + 3];
        let u = frame.transform_vector(Vec3::new(linear[0], linear[1], linear[2]))?;
        linear.copy_from_slice(&[u.x, u.y, u.z]);
    }
    Ok(())
}

/// Default pinhole pixel dimensions used when lowering MJCF cameras that omit resolution.
const DEFAULT_SENSOR_CAMERA_RESOLUTION: [u32; 2] = [640, 480];

impl ImportedRobotModel {
    fn admissible_neutral_qpos(&self) -> Vec<f64> {
        let mut q0 = self.model.neutral_qpos();
        for (li, link) in self.model.links().iter().enumerate() {
            if link.joint().is_scalar()
                && let (Some(qa), Some(lim)) =
                    (self.model.qpos_adr(li), link.joint().limits())
            {
                q0[qa] = q0[qa].clamp(lim.lower(), lim.upper());
            }
        }
        q0
    }

    /// Lower every parsed [`MjcfTendon`] into a validated `fs-mbd` [`TendonSpec`].
    ///
    /// Resolves joint, site, and wrapping-geom names against post-`fusestatic`
    /// indices. MuJoCo's `springlength = [-1, -1]` auto rest-length sentinel is
    /// evaluated at [`ArticulatedModel::neutral_qpos`] (clamping scalar joints
    /// whose declared limits exclude `0.0` into `[lower, upper]`) with a
    /// stationary base. Finite `[lo, hi]` ranges emit [`TendonSpringLaw::TwoSided`];
    /// callers wanting MuJoCo 4.1.0 smooth cable slackening can swap `spring` to
    /// [`TendonSpringLaw::PullOnlyDampedCable`].
    pub fn lower_tendons(&self) -> Result<Vec<TendonSpec>, ImportError> {
        let mut site_by_name: BTreeMap<&str, &LoweredSite> = BTreeMap::new();
        for site in &self.sites {
            if let Some(name) = site.name.as_deref() {
                site_by_name.insert(name, site);
            }
        }
        let mut geom_by_name: BTreeMap<&str, &LoweredGeom> = BTreeMap::new();
        for geom in &self.geoms {
            if let Some(name) = geom.name.as_deref() {
                geom_by_name.insert(name, geom);
            }
        }

        let needs_neutral = self.tendons.iter().any(|t| {
            (t.stiffness != 0.0 || t.damping != 0.0)
                && t.springlength == Some([-1.0_f64, -1.0_f64])
        });
        let neutral_state = if needs_neutral {
            let q0 = self.admissible_neutral_qpos();
            let v0 = vec![0.0_f64; self.model.dof_count()];
            let base = BaseState::stationary(Se3::identity());
            let mut art_ws = ArticulatedWorkspace::new(&self.model);
            let max_geom_nodes = self
                .tendons
                .iter()
                .map(|t| match &t.kind {
                    MjcfTendonKind::Fixed { .. } => 0,
                    MjcfTendonKind::Spatial { nodes, .. } => nodes
                        .iter()
                        .filter(|n| matches!(n, MjcfSpatialTendonNode::Geom { .. }))
                        .count(),
                })
                .max()
                .unwrap_or(0);
            let tendon_ws = TendonWorkspace::for_model(&self.model, max_geom_nodes);
            // Validate neutral FK eagerly before entering the loop.
            let _ = forward_kinematics_into(&self.model, base, &q0, &v0, &mut art_ws)?;
            Some((base, q0, v0, art_ws, tendon_ws))
        } else {
            None
        };
        let mut neutral_state = neutral_state;

        let mut out = Vec::with_capacity(self.tendons.len());
        for (idx, t) in self.tendons.iter().enumerate() {
            let label = t
                .name
                .clone()
                .unwrap_or_else(|| format!("tendon_{idx}"));
            if !t.armature.is_finite() || t.armature < 0.0 {
                return Err(aux_err("tendon", &label, "armature must be finite and >= 0"));
            }
            if !t.frictionloss.is_finite() || t.frictionloss < 0.0 {
                return Err(aux_err(
                    "tendon",
                    &label,
                    "frictionloss must be finite and >= 0",
                ));
            }
            let kind = match &t.kind {
                MjcfTendonKind::Fixed { joints } => {
                    let mut terms = Vec::with_capacity(joints.len());
                    for term in joints {
                        let &link =
                            self.joint_link_by_name
                                .get(&term.joint)
                                .ok_or_else(|| ImportError::UnknownReference {
                                    context: "tendon fixed joint",
                                    name: term.joint.clone(),
                                })?;
                        if !self.model.links()[link].joint().is_scalar() {
                            return Err(aux_err(
                                "tendon",
                                &label,
                                format!("joint {:?} is not a scalar joint", term.joint),
                            ));
                        }
                        if !term.coef.is_finite() {
                            return Err(aux_err(
                                "tendon",
                                &label,
                                format!("joint {:?} coefficient must be finite", term.joint),
                            ));
                        }
                        terms.push((link, term.coef));
                    }
                    TendonKind::Fixed { terms }
                }
                MjcfTendonKind::Spatial { nodes, .. } => {
                    let mut path = Vec::with_capacity(nodes.len());
                    for node in nodes {
                        match node {
                            MjcfSpatialTendonNode::Site { site } => {
                                let s = site_by_name.get(site.as_str()).ok_or_else(|| {
                                    ImportError::UnknownReference {
                                        context: "tendon spatial site",
                                        name: site.clone(),
                                    }
                                })?;
                                let site_pose = if let Some(mid) = s.mocap_body {
                                    self.mocap_bodies[mid].initial_pose.compose(s.pose_in_link)?
                                } else {
                                    s.pose_in_link
                                };
                                let p = site_pose.translation();
                                path.push(SpatialPathItem::Site(SiteAttachment {
                                    link: s.link_index,
                                    local_pos: [p.x, p.y, p.z],
                                }));
                            }
                            MjcfSpatialTendonNode::Geom { geom, sidesite } => {
                                let g = geom_by_name.get(geom.as_str()).ok_or_else(|| {
                                    ImportError::UnknownReference {
                                        context: "tendon wrap geom",
                                        name: geom.clone(),
                                    }
                                })?;
                                let geom_pose = if let Some(mid) = g.mocap_body {
                                    self.mocap_bodies[mid].initial_pose.compose(g.pose_in_link)?
                                } else {
                                    g.pose_in_link
                                };
                                let p = geom_pose.translation();
                                let local_pos = [p.x, p.y, p.z];
                                let wrap_geom = match g.shape {
                                    LoweredShape::Sphere { radius_m } => {
                                        WrapGeomAttachment::sphere(g.link_index, local_pos, radius_m)
                                    }
                                    LoweredShape::Cylinder { radius_m, .. } => {
                                        let rot = mat3_to_rows(geom_pose.rotation().matrix());
                                        WrapGeomAttachment::cylinder(
                                            g.link_index,
                                            local_pos,
                                            rot,
                                            radius_m,
                                        )
                                    }
                                    _ => {
                                        return Err(aux_err(
                                            "tendon",
                                            &label,
                                            format!(
                                                "wrap geom {:?} must be a sphere or cylinder",
                                                geom
                                            ),
                                        ));
                                    }
                                };
                                let side_site = match sidesite {
                                    Some(sn) => {
                                        let s =
                                            site_by_name.get(sn.as_str()).ok_or_else(|| {
                                                ImportError::UnknownReference {
                                                    context: "tendon wrap sidesite",
                                                    name: sn.clone(),
                                                }
                                            })?;
                                        let side_pose = if let Some(mid) = s.mocap_body {
                                            self.mocap_bodies[mid]
                                                .initial_pose
                                                .compose(s.pose_in_link)?
                                        } else {
                                            s.pose_in_link
                                        };
                                        let sp = side_pose.translation();
                                        Some(SiteAttachment {
                                            link: s.link_index,
                                            local_pos: [sp.x, sp.y, sp.z],
                                        })
                                    }
                                    None => None,
                                };
                                path.push(SpatialPathItem::Geom {
                                    geom: wrap_geom,
                                    side_site,
                                });
                            }
                            MjcfSpatialTendonNode::Pulley { divisor } => {
                                if !divisor.is_finite() || *divisor <= 0.0 {
                                    return Err(aux_err(
                                        "tendon",
                                        &label,
                                        "pulley divisor must be finite and > 0",
                                    ));
                                }
                                path.push(SpatialPathItem::Pulley { divisor: *divisor });
                            }
                        }
                    }
                    TendonKind::Spatial { path }
                }
            };

            let spring = if t.stiffness == 0.0 && t.damping == 0.0 {
                TendonSpringLaw::None
            } else {
                if !t.stiffness.is_finite()
                    || t.stiffness < 0.0
                    || !t.damping.is_finite()
                    || t.damping < 0.0
                {
                    return Err(aux_err(
                        "tendon",
                        &label,
                        "stiffness and damping must be finite and >= 0",
                    ));
                }
                let rest_range = match t.springlength {
                    None => [0.0, 0.0],
                    Some([lo, hi]) if lo == -1.0 && hi == -1.0 => {
                        let (base, q0, v0, art_ws, tendon_ws) = neutral_state
                            .as_mut()
                            .expect("neutral state initialized when auto springlength present");
                        let kin = forward_kinematics_into(&self.model, *base, q0, v0, art_ws)?;
                        let probe = CompiledTendon::compile(
                            &self.model,
                            TendonSpec {
                                name: label.clone(),
                                kind: kind.clone(),
                                spring: TendonSpringLaw::None,
                                armature: 0.0,
                                frictionloss: 0.0,
                                limits: None,
                                plastic: None,
                                act_force_range: None,
                                cross_tree_armature_policy: CrossTreeArmaturePolicy::Refuse,
                            },
                        )?;
                        let ev = evaluate_tendon_into(
                            &self.model,
                            *base,
                            &kin,
                            q0,
                            v0,
                            &probe,
                            0.0,
                            tendon_ws,
                            None,
                        )?;
                        [ev.length, ev.length]
                    }
                    Some(range) => validate_range("tendon", &label, "springlength", range)?,
                };
                TendonSpringLaw::TwoSided {
                    rest_range,
                    stiffness: t.stiffness,
                    damping: t.damping,
                }
            };

            let limits = if t.limited {
                let raw = t
                    .range
                    .ok_or_else(|| aux_err("tendon", &label, "limited tendon requires range"))?;
                Some(TendonLimits {
                    range: validate_range("tendon", &label, "range", raw)?,
                })
            } else {
                None
            };

            let mut reflected_act_armature = 0.0_f64;
            if let Some(ref tname) = t.name {
                for act in &self.actuators {
                    if act.armature.is_finite()
                        && act.armature > 0.0
                        && matches!(&act.target, MjcfActuatorTarget::Tendon(target) if target == tname)
                    {
                        let g = act.gear[0];
                        reflected_act_armature += act.armature * (g * g);
                    }
                }
            }

            out.push(TendonSpec {
                name: label,
                kind,
                spring,
                armature: t.armature + reflected_act_armature,
                frictionloss: t.frictionloss,
                limits,
                plastic: None,
                act_force_range: None,
                cross_tree_armature_policy: CrossTreeArmaturePolicy::AllowAndFlag,
            });
        }
        Ok(out)
    }

    /// Lower and compile every parsed [`MjcfTendon`] into [`CompiledTendon`]s.
    pub fn compile_tendons(&self) -> Result<Vec<CompiledTendon>, ImportError> {
        let specs = self.lower_tendons()?;
        let mut compiled = Vec::with_capacity(specs.len());
        for spec in specs {
            compiled.push(CompiledTendon::compile(&self.model, spec)?);
        }
        Ok(compiled)
    }

    /// Lower every parsed [`MjcfEqualityKind::Tendon`] in `self.tendon_equalities`
    /// into a validated [`EqualityConstraint::TendonPoly`] paired with its initial
    /// `active` flag.
    ///
    /// Reference lengths (`ref0`, `ref1`) are evaluated at [`Self::admissible_neutral_qpos`]
    /// with a stationary base, matching MuJoCo `model->tendon_length0`.
    pub fn lower_tendon_equalities(&self) -> Result<Vec<(EqualityConstraint, bool)>, ImportError> {
        if self.tendon_equalities.is_empty() {
            return Ok(Vec::new());
        }
        let specs = self.lower_tendons()?;
        let mut tendon_idx_by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for (i, spec) in specs.iter().enumerate() {
            tendon_idx_by_name.insert(spec.name.as_str(), i);
        }
        let q0 = self.admissible_neutral_qpos();
        let v0 = vec![0.0_f64; self.model.dof_count()];
        let base = BaseState::stationary(Se3::identity());
        let mut art_ws = ArticulatedWorkspace::new(&self.model);
        let kin = forward_kinematics_into(&self.model, base, &q0, &v0, &mut art_ws)?;
        let max_geom_nodes = self
            .tendons
            .iter()
            .map(|t| match &t.kind {
                MjcfTendonKind::Fixed { .. } => 0,
                MjcfTendonKind::Spatial { nodes, .. } => nodes
                    .iter()
                    .filter(|n| matches!(n, MjcfSpatialTendonNode::Geom { .. }))
                    .count(),
            })
            .max()
            .unwrap_or(0);
        let mut tendon_ws = TendonWorkspace::for_model(&self.model, max_geom_nodes);
        let mut length0 = Vec::with_capacity(specs.len());
        for spec in &specs {
            let compiled = CompiledTendon::compile(&self.model, spec.kinematic_only())?;
            let ev = evaluate_tendon_into(
                &self.model,
                base,
                &kin,
                &q0,
                &v0,
                &compiled,
                0.0,
                &mut tendon_ws,
                None,
            )?;
            length0.push(ev.length);
        }

        let mut out = Vec::with_capacity(self.tendon_equalities.len());
        for (eq_idx, eq) in self.tendon_equalities.iter().enumerate() {
            let MjcfEqualityKind::Tendon {
                tendon1,
                tendon2,
                polycoef,
            } = &eq.kind
            else {
                continue;
            };
            let label = eq
                .name
                .clone()
                .unwrap_or_else(|| format!("tendon_equality_{eq_idx}"));
            if polycoef.iter().any(|c| !c.is_finite()) {
                return Err(aux_err(
                    "tendon equality",
                    &label,
                    "polycoef entries must be finite",
                ));
            }
            let &idx_a = tendon_idx_by_name.get(tendon1.as_str()).ok_or_else(|| {
                ImportError::UnknownReference {
                    context: "tendon equality",
                    name: tendon1.clone(),
                }
            })?;
            let (tendon_b, ref1) = match tendon2 {
                Some(t2) => {
                    let &idx_b = tendon_idx_by_name.get(t2.as_str()).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "tendon equality",
                            name: t2.clone(),
                        }
                    })?;
                    if idx_a == idx_b {
                        return Err(aux_err(
                            "tendon equality",
                            &label,
                            format!("tendon1 and tendon2 must be distinct (both {tendon1:?})"),
                        ));
                    }
                    (Some(Box::new(specs[idx_b].kinematic_only())), length0[idx_b])
                }
                None => (None, 0.0),
            };
            out.push((
                EqualityConstraint::TendonPoly {
                    tendon_a: Box::new(specs[idx_a].kinematic_only()),
                    tendon_b,
                    coeffs: *polycoef,
                    ref0: length0[idx_a],
                    ref1,
                },
                eq.active,
            ));
        }
        Ok(out)
    }

    /// Lower every parsed [`MjcfActuator`] into a typed [`LoweredActuator`]
    /// with a resolved `fs-mbd` [`Transmission`] and validated clamp bounds.
    pub fn lower_actuators(&self) -> Result<Vec<LoweredActuator>, ImportError> {
        let mut site_by_name: BTreeMap<&str, &LoweredSite> = BTreeMap::new();
        for site in &self.sites {
            if let Some(name) = site.name.as_deref() {
                site_by_name.insert(name, site);
            }
        }
        let mut tendon_idx_by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for (idx, tendon) in self.tendons.iter().enumerate() {
            if let Some(name) = tendon.name.as_deref() {
                tendon_idx_by_name.insert(name, idx);
            }
        }

        let mut out = Vec::with_capacity(self.actuators.len());
        for (idx, act) in self.actuators.iter().enumerate() {
            let label = act
                .name
                .clone()
                .unwrap_or_else(|| format!("actuator_{idx}"));
            if !act.armature.is_finite() || act.armature < 0.0 {
                return Err(aux_err(
                    "actuator",
                    &label,
                    "armature must be finite and >= 0",
                ));
            }
            let transmission = match &act.target {
                MjcfActuatorTarget::Joint(jname) | MjcfActuatorTarget::JointInParent(jname) => {
                    let &link =
                        self.joint_link_by_name
                            .get(jname)
                            .ok_or_else(|| ImportError::UnknownReference {
                                context: "actuator joint",
                                name: jname.clone(),
                            })?;
                    let gear = match self.model.links()[link].joint().kind() {
                        JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                            if !act.gear[0].is_finite() {
                                return Err(aux_err("actuator", &label, "gear[0] must be finite"));
                            }
                            JointGear::Scalar(act.gear[0])
                        }
                        JointKind::Ball => {
                            if !act.gear[..3].iter().all(|g| g.is_finite()) {
                                return Err(aux_err(
                                    "actuator",
                                    &label,
                                    "ball gear[0..3] must be finite",
                                ));
                            }
                            JointGear::Ball(Vec3::new(act.gear[0], act.gear[1], act.gear[2]))
                        }
                        JointKind::Free => {
                            if !act.gear.iter().all(|g| g.is_finite()) {
                                return Err(aux_err(
                                    "actuator",
                                    &label,
                                    "free gear[0..6] must be finite",
                                ));
                            }
                            JointGear::Free(SpatialGear::new(
                                Vec3::new(act.gear[0], act.gear[1], act.gear[2]),
                                Vec3::new(act.gear[3], act.gear[4], act.gear[5]),
                            ))
                        }
                        JointKind::Fixed => {
                            return Err(aux_err(
                                "actuator",
                                &label,
                                format!("cannot actuate fixed joint {jname:?}"),
                            ));
                        }
                    };
                    if matches!(act.target, MjcfActuatorTarget::JointInParent(_)) {
                        Transmission::JointInParent { link, gear }
                    } else {
                        Transmission::Joint { link, gear }
                    }
                }
                MjcfActuatorTarget::Tendon(tname) => {
                    let &tendon_index = tendon_idx_by_name.get(tname.as_str()).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "actuator tendon",
                            name: tname.clone(),
                        }
                    })?;
                    if !act.gear[0].is_finite() {
                        return Err(aux_err("actuator", &label, "tendon gear[0] must be finite"));
                    }
                    Transmission::Tendon {
                        tendon_index,
                        gear: act.gear[0],
                    }
                }
                MjcfActuatorTarget::Site { site, refsite } => {
                    let s = site_by_name.get(site.as_str()).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "actuator site",
                            name: site.clone(),
                        }
                    })?;
                    let ref_site = match refsite {
                        Some(rname) => {
                            let rs = site_by_name.get(rname.as_str()).ok_or_else(|| {
                                ImportError::UnknownReference {
                                    context: "actuator refsite",
                                    name: rname.clone(),
                                }
                            })?;
                            Some(TransmissionSiteSpec {
                                link: rs.link_index,
                                link_from_site: rs.pose_in_link,
                            })
                        }
                        None => None,
                    };
                    if !act.gear.iter().all(|g| g.is_finite()) {
                        return Err(aux_err(
                            "actuator",
                            &label,
                            "site gear[0..6] must be finite",
                        ));
                    }
                    Transmission::Site {
                        site: TransmissionSiteSpec {
                            link: s.link_index,
                            link_from_site: s.pose_in_link,
                        },
                        ref_site,
                        gear: SpatialGear::new(
                            Vec3::new(act.gear[0], act.gear[1], act.gear[2]),
                            Vec3::new(act.gear[3], act.gear[4], act.gear[5]),
                        ),
                    }
                }
                MjcfActuatorTarget::Body(bname) => {
                    let link = if let Some(&idx) = self.link_index_by_name.get(bname) {
                        idx
                    } else if let Some(&(idx, _)) = self.welded_frame_map.get(bname) {
                        idx
                    } else {
                        return Err(ImportError::UnknownReference {
                            context: "actuator body",
                            name: bname.clone(),
                        });
                    };
                    Transmission::BodyAdhesion { link }
                }
                MjcfActuatorTarget::SliderCrank {
                    cranksite,
                    slidersite,
                } => {
                    let cs = site_by_name.get(cranksite.as_str()).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "actuator cranksite",
                            name: cranksite.clone(),
                        }
                    })?;
                    let ss = site_by_name.get(slidersite.as_str()).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "actuator slidersite",
                            name: slidersite.clone(),
                        }
                    })?;
                    let crank_length_m = act.crank_length.ok_or_else(|| {
                        aux_err("actuator", &label, "slidercrank requires cranklength")
                    })?;
                    if !crank_length_m.is_finite() || crank_length_m <= 0.0 {
                        return Err(aux_err(
                            "actuator",
                            &label,
                            "slidercrank cranklength must be finite and > 0",
                        ));
                    }
                    if !act.gear[0].is_finite() {
                        return Err(aux_err(
                            "actuator",
                            &label,
                            "slidercrank gear[0] must be finite",
                        ));
                    }
                    Transmission::SliderCrank {
                        crank_site: TransmissionSiteSpec {
                            link: cs.link_index,
                            link_from_site: cs.pose_in_link,
                        },
                        slider_site: TransmissionSiteSpec {
                            link: ss.link_index,
                            link_from_site: ss.pose_in_link,
                        },
                        crank_length_m,
                        gear: act.gear[0],
                        broken_rod: BrokenRodPolicy::Clamp,
                    }
                }
            };

            let mut ctrl_range = lower_opt_range(
                "actuator",
                &label,
                "ctrlrange",
                act.ctrl_limited,
                act.ctrl_range,
            )?;
            let force_range = lower_opt_range(
                "actuator",
                &label,
                "forcerange",
                act.force_limited,
                act.force_range,
            )?;
            let mut act_range = lower_opt_range(
                "actuator",
                &label,
                "actrange",
                act.act_limited,
                act.act_range,
            )?;

            if let Some(scale) = act.inherit_range {
                if !scale.is_finite() || scale < 0.0 {
                    return Err(aux_err(
                        "actuator",
                        &label,
                        "inheritrange must be finite and >= 0",
                    ));
                }
                if scale > 0.0 {
                    let (lo, hi, g) = match &transmission {
                        Transmission::Joint { link, gear }
                        | Transmission::JointInParent { link, gear } => {
                            let JointGear::Scalar(g) = *gear else {
                                return Err(aux_err(
                                    "actuator",
                                    &label,
                                    "inheritrange requires a 1-DoF scalar joint target",
                                ));
                            };
                            if g == 0.0 {
                                return Err(aux_err(
                                    "actuator",
                                    &label,
                                    "inheritrange requires nonzero gear[0]",
                                ));
                            }
                            let Some(lim) = self.model.links()[*link].joint().limits() else {
                                return Err(aux_err(
                                    "actuator",
                                    &label,
                                    "inheritrange target joint must be limited with a finite range",
                                ));
                            };
                            (lim.lower(), lim.upper(), g)
                        }
                        Transmission::Tendon { tendon_index, gear } => {
                            if *gear == 0.0 {
                                return Err(aux_err(
                                    "actuator",
                                    &label,
                                    "inheritrange requires nonzero tendon gear[0]",
                                ));
                            }
                            let t = &self.tendons[*tendon_index];
                            let Some([lo, hi]) = (if t.limited { t.range } else { None }) else {
                                return Err(aux_err(
                                    "actuator",
                                    &label,
                                    "inheritrange target tendon must be limited with a finite range",
                                ));
                            };
                            (lo, hi, *gear)
                        }
                        _ => {
                            return Err(aux_err(
                                "actuator",
                                &label,
                                "inheritrange is only supported on scalar joint or tendon actuators",
                            ));
                        }
                    };
                    let r0 = lo * g;
                    let r1 = hi * g;
                    let (a, b) = if r0 <= r1 { (r0, r1) } else { (r1, r0) };
                    let inherited = if scale == 1.0 {
                        [a, b]
                    } else {
                        let mid = 0.5 * (a + b);
                        let half = 0.5 * (b - a) * scale;
                        [mid - half, mid + half]
                    };
                    if !inherited[0].is_finite() || !inherited[1].is_finite() {
                        return Err(aux_err(
                            "actuator",
                            &label,
                            "inheritrange scaled bounds overflowed f64",
                        ));
                    }
                    if act.kind == MjcfActuatorKind::IntVelocity {
                        if act.act_range.is_some() {
                            return Err(aux_err(
                                "actuator",
                                &label,
                                "intvelocity actuator cannot specify both actrange and inheritrange",
                            ));
                        }
                        act_range = Some(inherited);
                    } else {
                        if act.ctrl_range.is_some() {
                            return Err(aux_err(
                                "actuator",
                                &label,
                                "actuator cannot specify both ctrlrange and inheritrange",
                            ));
                        }
                        ctrl_range = Some(inherited);
                    }
                }
            }

            out.push(LoweredActuator {
                name: act.name.clone(),
                kind: act.kind,
                transmission,
                ctrl_range,
                force_range,
                act_range,
                act_early: act.act_early,
                armature: act.armature,
            });
        }
        Ok(out)
    }

    /// Lower every parsed [`MjcfSensor`] into contiguous `fs-mbd` [`SensorBinding`]s
    /// together with a validated [`SensorScene`].
    ///
    /// Primitive geoms (`Sphere`, `Box`, `Capsule`, `Cylinder`, `Ellipsoid`, `Plane`)
    /// are inserted into [`SensorScene::geoms`] with exact remapped indices; rich
    /// `<contact>` sensors (`RoboticsSensorKind::Contact`) support all geom shapes
    /// (indexed into `self.geoms` and remapped to world geom IDs by `LoadedRoboticsScene`),
    /// sites, bodies, subtrees, and wildcards; `<tactile>` sensors (`RoboticsSensorKind::Tactile`)
    /// lower into [`LoweredTactileSensor`] vertex arrays backed by transformed mesh assets;
    /// sensors targeting `Mesh`/`Hfield` geoms on geometric distance/frame kinds, welded
    /// bodies, or opaque `User` sensors fail closed with [`ImportError::UnsupportedAuxiliary`].
    /// `InsideSite` supports both point-in-site (`enclosed="false"`) and full convex
    /// Hausdorff enclosure (`enclosed="true"` -> `RoboticsSensorKind::InsideSiteEnclosed`).
    #[allow(clippy::too_many_lines)]
    pub fn lower_sensors(&self) -> Result<LoweredSensorBank, ImportError> {
        let mut site_idx_by_name: BTreeMap<&str, usize> = BTreeMap::new();
        let mut scene_sites = Vec::with_capacity(self.sites.len());
        let mut site_meshes: Vec<TriangleMeshData> = Vec::new();
        for (idx, s) in self.sites.iter().enumerate() {
            if let Some(name) = s.name.as_deref() {
                site_idx_by_name.insert(name, idx);
            }
            let site_label = s.name.as_deref().unwrap_or("site");
            let shape = match s.site_type {
                MjcfGeomType::Sphere => {
                    let r = s.size[0];
                    if r.is_finite() && r > 0.0 {
                        SiteShape::Sphere { radius: r }
                    } else if r == 0.0 {
                        SiteShape::Point
                    } else {
                        return Err(aux_err(
                            "sensor",
                            site_label,
                            "site radius size[0] must be finite and >= 0",
                        ));
                    }
                }
                MjcfGeomType::Box => {
                    if s.size.iter().all(|v| v.is_finite() && *v >= 0.0) {
                        SiteShape::Box {
                            half_extents: s.size,
                        }
                    } else {
                        return Err(aux_err(
                            "sensor",
                            site_label,
                            "box site half-extents must be finite and >= 0",
                        ));
                    }
                }
                MjcfGeomType::Capsule => {
                    if s.size[0].is_finite()
                        && s.size[0] >= 0.0
                        && s.size[1].is_finite()
                        && s.size[1] >= 0.0
                    {
                        SiteShape::Capsule {
                            radius: s.size[0],
                            half_length: s.size[1],
                        }
                    } else {
                        return Err(aux_err(
                            "sensor",
                            site_label,
                            "capsule site radius and half_length must be finite and >= 0",
                        ));
                    }
                }
                MjcfGeomType::Cylinder => {
                    if s.size[0].is_finite()
                        && s.size[0] >= 0.0
                        && s.size[1].is_finite()
                        && s.size[1] >= 0.0
                    {
                        SiteShape::Cylinder {
                            radius: s.size[0],
                            half_length: s.size[1],
                        }
                    } else {
                        return Err(aux_err(
                            "sensor",
                            site_label,
                            "cylinder site radius and half_length must be finite and >= 0",
                        ));
                    }
                }
                MjcfGeomType::Ellipsoid => {
                    if s.size.iter().all(|v| v.is_finite() && *v > 0.0) {
                        SiteShape::Ellipsoid { radii: s.size }
                    } else {
                        return Err(aux_err(
                            "sensor",
                            site_label,
                            "ellipsoid site radii must be finite and > 0",
                        ));
                    }
                }
                MjcfGeomType::Mesh => {
                    let mesh_name = s.mesh.as_deref().ok_or_else(|| {
                        aux_err(
                            "sensor",
                            site_label,
                            "mesh site requires mesh=\"...\" attribute",
                        )
                    })?;
                    let mesh_data = self.meshes.get(mesh_name).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "site mesh",
                            name: mesh_name.to_string(),
                        }
                    })?;
                    let mesh_index = site_meshes.len();
                    site_meshes.push(mesh_data.clone());
                    SiteShape::Mesh { mesh_index }
                }
                other => {
                    return Err(aux_err(
                        "sensor",
                        site_label,
                        format!("unsupported site shape type {other:?}"),
                    ));
                }
            };
            let local_pose = if let Some(mid) = s.mocap_body {
                self.mocap_bodies[mid].initial_pose.compose(s.pose_in_link)?
            } else {
                s.pose_in_link
            };
            scene_sites.push(SensorSiteSpec {
                body: s.link_index,
                local_pose,
                shape,
            });
        }

        let mut geom_idx_by_name: BTreeMap<&str, usize> = BTreeMap::new();
        let mut scene_geoms = Vec::with_capacity(self.geoms.len());
        for (idx, g) in self.geoms.iter().enumerate() {
            let shape = match g.shape {
                LoweredShape::Sphere { radius_m } => GeomShape::Sphere { radius: radius_m },
                LoweredShape::Box { half_extents_m } => GeomShape::Box {
                    half_extents: half_extents_m,
                },
                LoweredShape::Capsule {
                    radius_m,
                    half_length_m,
                } => GeomShape::Capsule {
                    radius: radius_m,
                    half_length: half_length_m,
                },
                LoweredShape::Cylinder {
                    radius_m,
                    half_length_m,
                } => GeomShape::Cylinder {
                    radius: radius_m,
                    half_length: half_length_m,
                },
                LoweredShape::Ellipsoid { semiaxes_m } => GeomShape::Ellipsoid {
                    radii: semiaxes_m,
                },
                LoweredShape::Plane => GeomShape::Plane,
                LoweredShape::Mesh { .. }
                | LoweredShape::Hfield { .. }
                | LoweredShape::Sdf { .. } => GeomShape::FrameOnly,
            };
            if let Some(name) = g.name.as_deref() {
                geom_idx_by_name.insert(name, idx);
            }
            let local_pose = if let Some(mid) = g.mocap_body {
                self.mocap_bodies[mid].initial_pose.compose(g.pose_in_link)?
            } else {
                g.pose_in_link
            };
            scene_geoms.push(GeomSpec {
                body: g.link_index,
                local_pose,
                shape,
            });
        }

        let mut cam_idx_by_name: BTreeMap<&str, usize> = BTreeMap::new();
        let mut scene_cameras = Vec::with_capacity(self.cameras.len());
        for (idx, c) in self.cameras.iter().enumerate() {
            if let Some(name) = c.name.as_deref() {
                cam_idx_by_name.insert(name, idx);
            }
            let local_pose = if let Some(mid) = c.mocap_body {
                self.mocap_bodies[mid].initial_pose.compose(c.pose_in_link)?
            } else {
                c.pose_in_link
            };
            let res = c.resolution.unwrap_or(DEFAULT_SENSOR_CAMERA_RESOLUTION);
            let sensor_size = c.sensor_size;
            let intrinsic = match (c.focal, c.focal_pixel, sensor_size) {
                (Some(f), _, _) => Some(f),
                (None, Some([fx_px, fy_px]), Some([sx, sy])) => {
                    Some([fx_px / f64::from(res[0]) * sx, fy_px / f64::from(res[1]) * sy])
                }
                (None, Some(fp), None) => Some(fp),
                (None, None, _) => None,
            };
            let eff_sensor_size = if sensor_size.is_some() {
                sensor_size
            } else if c.focal_pixel.is_some() {
                Some([f64::from(res[0]), f64::from(res[1])])
            } else {
                None
            };
            let principal = match (c.principal, c.principal_pixel, eff_sensor_size) {
                (Some(p), _, _) => Some(p),
                (None, Some([px, py]), Some([sx, sy])) => {
                    Some([px / f64::from(res[0]) * sx, py / f64::from(res[1]) * sy])
                }
                (None, Some(pp), None) => Some(pp),
                (None, None, _) => None,
            };
            let projection = match c.projection {
                MjcfCameraProjection::Perspective => SensorCameraProjection::Pinhole,
                MjcfCameraProjection::Orthographic => SensorCameraProjection::Orthographic,
                MjcfCameraProjection::Fisheye => SensorCameraProjection::Fisheye,
            };
            scene_cameras.push(CameraSpec {
                body: c.link_index,
                local_pose,
                resolution: res,
                fovy_deg: if c.orthographic || c.projection == MjcfCameraProjection::Orthographic {
                    c.fovy_rad
                } else {
                    c.fovy_rad.to_degrees()
                },
                intrinsic,
                sensor_size: eff_sensor_size,
                principal,
                orthographic: c.orthographic || c.projection == MjcfCameraProjection::Orthographic,
                projection,
                distortion: c.distortion.unwrap_or([0.0; 8]),
            });
        }

        let scene = SensorScene {
            sites: scene_sites,
            geoms: scene_geoms,
            cameras: scene_cameras,
        };
        scene.validate(&self.model)?;

        let mut tendon_idx_by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for (idx, t) in self.tendons.iter().enumerate() {
            if let Some(name) = t.name.as_deref() {
                tendon_idx_by_name.insert(name, idx);
            }
        }
        let mut actuator_idx_by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for (idx, a) in self.actuators.iter().enumerate() {
            if let Some(name) = a.name.as_deref() {
                actuator_idx_by_name.insert(name, idx);
            }
        }

        fn req_target<'a>(
            s: &'a MjcfSensor,
            label: &str,
            what: &'static str,
        ) -> Result<&'a str, ImportError> {
            s.target
                .as_deref()
                .ok_or_else(|| aux_err("sensor", label, format!("missing required {what} target")))
        }
        let lookup_site = |name: &str| -> Result<usize, ImportError> {
            site_idx_by_name
                .get(name)
                .copied()
                .ok_or_else(|| ImportError::UnknownReference {
                    context: "sensor site",
                    name: name.to_string(),
                })
        };
        let lookup_geom = |name: &str, _label: &str| -> Result<usize, ImportError> {
            geom_idx_by_name
                .get(name)
                .copied()
                .ok_or_else(|| ImportError::UnknownReference {
                    context: "sensor geom",
                    name: name.to_string(),
                })
        };
        let lookup_body = |name: &str, label: &str| -> Result<usize, ImportError> {
            if let Some(&idx) = self.link_index_by_name.get(name) {
                Ok(idx)
            } else if self.welded_frame_map.contains_key(name) {
                Err(aux_err(
                    "sensor",
                    label,
                    format!(
                        "body {name:?} was fused by fusestatic; preserve via RobotImportOptions::keep_links or attach a site"
                    ),
                ))
            } else {
                Err(ImportError::UnknownReference {
                    context: "sensor body",
                    name: name.to_string(),
                })
            }
        };
        let lookup_joint =
            |name: &str, label: &str, expect_ball: bool| -> Result<usize, ImportError> {
                let &link = self.joint_link_by_name.get(name).ok_or_else(|| {
                    ImportError::UnknownReference {
                        context: "sensor joint",
                        name: name.to_string(),
                    }
                })?;
                let j = self.model.links()[link].joint();
                if expect_ball {
                    if j.kind() != JointKind::Ball {
                        return Err(aux_err(
                            "sensor",
                            label,
                            format!("joint {name:?} must be a Ball joint"),
                        ));
                    }
                } else if !j.is_scalar() {
                    return Err(aux_err(
                        "sensor",
                        label,
                        format!("joint {name:?} must be a scalar joint"),
                    ));
                }
                Ok(link)
            };
        let lookup_frame = |objtype: &str, name: &str, label: &str| -> Result<FrameRef, ImportError> {
            match objtype {
                "world" => {
                    if name == "world" {
                        Ok(FrameRef::World)
                    } else {
                        Err(ImportError::UnknownReference {
                            context: "sensor world frame",
                            name: name.to_string(),
                        })
                    }
                }
                "body" => {
                    if name == "world" {
                        Ok(FrameRef::World)
                    } else {
                        Ok(FrameRef::BodyCom(lookup_body(name, label)?))
                    }
                }
                "xbody" => {
                    if name == "world" {
                        Ok(FrameRef::World)
                    } else {
                        Ok(FrameRef::XBody(lookup_body(name, label)?))
                    }
                }
                "site" => Ok(FrameRef::Site(lookup_site(name)?)),
                "geom" => Ok(FrameRef::Geom(lookup_geom(name, label)?)),
                "camera" => cam_idx_by_name
                    .get(name)
                    .copied()
                    .map(FrameRef::Camera)
                    .ok_or_else(|| ImportError::UnknownReference {
                        context: "sensor camera",
                        name: name.to_string(),
                    }),
                other => Err(aux_err(
                    "sensor",
                    label,
                    format!("unsupported frame objtype/reftype {other:?}"),
                )),
            }
        };
        let resolve_frame_pair =
            |s: &MjcfSensor, label: &str| -> Result<(FrameRef, Option<FrameRef>), ImportError> {
                let ot = s.objtype.as_deref().unwrap_or("body");
                let target = if ot == "world" && s.target.is_none() {
                    FrameRef::World
                } else {
                    let tname = req_target(s, label, "objname")?;
                    lookup_frame(ot, tname, label)?
                };
                let ref_frame = match (s.reftype.as_deref(), s.refname.as_deref()) {
                    (None, None) => None,
                    (Some("world"), None | Some("world")) => Some(FrameRef::World),
                    (rt, Some(rname)) => Some(lookup_frame(rt.unwrap_or("body"), rname, label)?),
                    (Some(rt), None) => {
                        return Err(aux_err(
                            "sensor",
                            label,
                            format!("reftype {rt:?} requires refname"),
                        ));
                    }
                };
                Ok((target, ref_frame))
            };
        let lookup_collision_target =
            |ty: Option<&str>, name: &str, label: &str| -> Result<CollisionTarget, ImportError> {
                match ty {
                    Some("geom") => Ok(CollisionTarget::Geom(lookup_geom(name, label)?)),
                    Some("site") => Ok(CollisionTarget::Site(lookup_site(name)?)),
                    Some("body") => {
                        if name == "world" {
                            Ok(CollisionTarget::WorldGeoms)
                        } else {
                            Ok(CollisionTarget::Body(lookup_body(name, label)?))
                        }
                    }
                    Some("xbody") => {
                        if name == "world" {
                            Ok(CollisionTarget::WorldGeoms)
                        } else {
                            Ok(CollisionTarget::XBody(lookup_body(name, label)?))
                        }
                    }
                    Some("world") => {
                        if name == "world" {
                            Ok(CollisionTarget::WorldGeoms)
                        } else {
                            Err(ImportError::UnknownReference {
                                context: "sensor proximity world target",
                                name: name.to_string(),
                            })
                        }
                    }
                    Some(other) => Err(aux_err(
                        "sensor",
                        label,
                        format!("unsupported proximity target type {other:?}"),
                    )),
                    None => {
                        if let Some(&idx) = geom_idx_by_name.get(name) {
                            Ok(CollisionTarget::Geom(idx))
                        } else if let Some(&idx) = site_idx_by_name.get(name) {
                            Ok(CollisionTarget::Site(idx))
                        } else if name == "world" {
                            Ok(CollisionTarget::WorldGeoms)
                        } else if let Some(&idx) = self.link_index_by_name.get(name) {
                            Ok(CollisionTarget::Body(idx))
                        } else if self.welded_frame_map.contains_key(name) {
                            Err(aux_err(
                                "sensor",
                                label,
                                format!(
                                    "body {name:?} was fused by fusestatic; preserve via RobotImportOptions::keep_links"
                                ),
                            ))
                        } else {
                            Err(ImportError::UnknownReference {
                                context: "sensor proximity target",
                                name: name.to_string(),
                            })
                        }
                    }
                }
            };

        let mut bindings = Vec::with_capacity(self.sensors.len());
        let mut names = Vec::with_capacity(self.sensors.len());
        let mut tactile_sensors = Vec::new();
        let mut plugin_sensors = Vec::new();
        let mut user_sensors = Vec::new();
        let mut offset = 0usize;
        let plugin_inst_map: BTreeMap<&str, &MjcfPluginInstance> = self
            .plugin_instances
            .iter()
            .map(|inst| (inst.name.as_str(), inst))
            .collect();

        for (idx, s) in self.sensors.iter().enumerate() {
            let label = s
                .name
                .clone()
                .unwrap_or_else(|| format!("sensor_{idx}"));
            if let Some(c) = s.cutoff
                && (!c.is_finite() || c < 0.0)
            {
                return Err(aux_err("sensor", &label, "cutoff must be finite and >= 0"));
            }
            let kind = match s.kind {
                MjcfSensorKind::Touch => RoboticsSensorKind::Touch {
                    site: lookup_site(req_target(s, &label, "site")?)?,
                },
                MjcfSensorKind::Accelerometer => RoboticsSensorKind::Accelerometer {
                    site: lookup_site(req_target(s, &label, "site")?)?,
                },
                MjcfSensorKind::Velocimeter => RoboticsSensorKind::Velocimeter {
                    site: lookup_site(req_target(s, &label, "site")?)?,
                },
                MjcfSensorKind::Gyro => RoboticsSensorKind::Gyro {
                    site: lookup_site(req_target(s, &label, "site")?)?,
                },
                MjcfSensorKind::Force => RoboticsSensorKind::Force {
                    site: lookup_site(req_target(s, &label, "site")?)?,
                },
                MjcfSensorKind::Torque => RoboticsSensorKind::Torque {
                    site: lookup_site(req_target(s, &label, "site")?)?,
                },
                MjcfSensorKind::Magnetometer => RoboticsSensorKind::Magnetometer {
                    site: lookup_site(req_target(s, &label, "site")?)?,
                },
                MjcfSensorKind::CamProjection => {
                    let site = lookup_site(req_target(s, &label, "site")?)?;
                    let cam_name = s
                        .refname
                        .as_deref()
                        .ok_or_else(|| aux_err("sensor", &label, "missing camera attribute"))?;
                    let camera = cam_idx_by_name.get(cam_name).copied().ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "sensor camera",
                            name: cam_name.to_string(),
                        }
                    })?;
                    RoboticsSensorKind::CamProjection { site, camera }
                }
                MjcfSensorKind::JointPos => RoboticsSensorKind::JointPos {
                    link: lookup_joint(req_target(s, &label, "joint")?, &label, false)?,
                },
                MjcfSensorKind::JointVel => RoboticsSensorKind::JointVel {
                    link: lookup_joint(req_target(s, &label, "joint")?, &label, false)?,
                },
                MjcfSensorKind::JointActuatorFrc => RoboticsSensorKind::JointActFrc {
                    link: lookup_joint(req_target(s, &label, "joint")?, &label, false)?,
                },
                MjcfSensorKind::BallQuat => RoboticsSensorKind::BallQuat {
                    link: lookup_joint(req_target(s, &label, "joint")?, &label, true)?,
                },
                MjcfSensorKind::BallAngVel => RoboticsSensorKind::BallAngVel {
                    link: lookup_joint(req_target(s, &label, "joint")?, &label, true)?,
                },
                MjcfSensorKind::JointLimitPos => RoboticsSensorKind::JointLimitPos {
                    link: lookup_joint(req_target(s, &label, "joint")?, &label, false)?,
                },
                MjcfSensorKind::JointLimitVel => RoboticsSensorKind::JointLimitVel {
                    link: lookup_joint(req_target(s, &label, "joint")?, &label, false)?,
                },
                MjcfSensorKind::JointLimitFrc => RoboticsSensorKind::JointLimitFrc {
                    link: lookup_joint(req_target(s, &label, "joint")?, &label, false)?,
                },
                MjcfSensorKind::TendonPos
                | MjcfSensorKind::TendonVel
                | MjcfSensorKind::TendonActuatorFrc
                | MjcfSensorKind::TendonLimitPos
                | MjcfSensorKind::TendonLimitVel
                | MjcfSensorKind::TendonLimitFrc => {
                    let tname = req_target(s, &label, "tendon")?;
                    let tendon = tendon_idx_by_name.get(tname).copied().ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "sensor tendon",
                            name: tname.to_string(),
                        }
                    })?;
                    match s.kind {
                        MjcfSensorKind::TendonPos => RoboticsSensorKind::TendonPos { tendon },
                        MjcfSensorKind::TendonVel => RoboticsSensorKind::TendonVel { tendon },
                        MjcfSensorKind::TendonActuatorFrc => {
                            RoboticsSensorKind::TendonActFrc { tendon }
                        }
                        MjcfSensorKind::TendonLimitPos => {
                            RoboticsSensorKind::TendonLimitPos { tendon }
                        }
                        MjcfSensorKind::TendonLimitVel => {
                            RoboticsSensorKind::TendonLimitVel { tendon }
                        }
                        MjcfSensorKind::TendonLimitFrc => {
                            RoboticsSensorKind::TendonLimitFrc { tendon }
                        }
                        _ => unreachable!(),
                    }
                }
                MjcfSensorKind::ActuatorPos
                | MjcfSensorKind::ActuatorVel
                | MjcfSensorKind::ActuatorFrc => {
                    let aname = req_target(s, &label, "actuator")?;
                    let actuator = actuator_idx_by_name.get(aname).copied().ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "sensor actuator",
                            name: aname.to_string(),
                        }
                    })?;
                    match s.kind {
                        MjcfSensorKind::ActuatorPos => {
                            RoboticsSensorKind::ActuatorPos { actuator }
                        }
                        MjcfSensorKind::ActuatorVel => {
                            RoboticsSensorKind::ActuatorVel { actuator }
                        }
                        MjcfSensorKind::ActuatorFrc => {
                            RoboticsSensorKind::ActuatorFrc { actuator }
                        }
                        _ => unreachable!(),
                    }
                }
                MjcfSensorKind::FramePos => {
                    let (target, ref_frame) = resolve_frame_pair(s, &label)?;
                    RoboticsSensorKind::FramePos { target, ref_frame }
                }
                MjcfSensorKind::FrameQuat => {
                    let (target, ref_frame) = resolve_frame_pair(s, &label)?;
                    RoboticsSensorKind::FrameQuat { target, ref_frame }
                }
                MjcfSensorKind::FrameXAxis => {
                    let (target, ref_frame) = resolve_frame_pair(s, &label)?;
                    RoboticsSensorKind::FrameAxis {
                        target,
                        axis: FrameAxis::X,
                        ref_frame,
                    }
                }
                MjcfSensorKind::FrameYAxis => {
                    let (target, ref_frame) = resolve_frame_pair(s, &label)?;
                    RoboticsSensorKind::FrameAxis {
                        target,
                        axis: FrameAxis::Y,
                        ref_frame,
                    }
                }
                MjcfSensorKind::FrameZAxis => {
                    let (target, ref_frame) = resolve_frame_pair(s, &label)?;
                    RoboticsSensorKind::FrameAxis {
                        target,
                        axis: FrameAxis::Z,
                        ref_frame,
                    }
                }
                MjcfSensorKind::FrameLinVel => {
                    let (target, ref_frame) = resolve_frame_pair(s, &label)?;
                    RoboticsSensorKind::FrameLinVel { target, ref_frame }
                }
                MjcfSensorKind::FrameAngVel => {
                    let (target, ref_frame) = resolve_frame_pair(s, &label)?;
                    RoboticsSensorKind::FrameAngVel { target, ref_frame }
                }
                MjcfSensorKind::FrameLinAcc => {
                    let (target, ref_frame) = resolve_frame_pair(s, &label)?;
                    RoboticsSensorKind::FrameLinAcc { target, ref_frame }
                }
                MjcfSensorKind::FrameAngAcc => {
                    let (target, ref_frame) = resolve_frame_pair(s, &label)?;
                    RoboticsSensorKind::FrameAngAcc { target, ref_frame }
                }
                MjcfSensorKind::SubtreeCom => RoboticsSensorKind::SubtreeCom {
                    root_link: lookup_body(req_target(s, &label, "body")?, &label)?,
                },
                MjcfSensorKind::SubtreeLinVel => RoboticsSensorKind::SubtreeLinVel {
                    root_link: lookup_body(req_target(s, &label, "body")?, &label)?,
                },
                MjcfSensorKind::SubtreeAngMom => RoboticsSensorKind::SubtreeAngMom {
                    root_link: lookup_body(req_target(s, &label, "body")?, &label)?,
                },
                MjcfSensorKind::Distance | MjcfSensorKind::Normal | MjcfSensorKind::FromTo => {
                    let t1_name = req_target(s, &label, "geom1/body1")?;
                    let t2_name = s.refname.as_deref().ok_or_else(|| {
                        aux_err("sensor", &label, "missing second geom2/body2 target")
                    })?;
                    let target1 =
                        lookup_collision_target(s.objtype.as_deref(), t1_name, &label)?;
                    let target2 =
                        lookup_collision_target(s.reftype.as_deref(), t2_name, &label)?;
                    match s.kind {
                        MjcfSensorKind::Distance => {
                            RoboticsSensorKind::GeomDist { target1, target2 }
                        }
                        MjcfSensorKind::Normal => {
                            RoboticsSensorKind::GeomNormal { target1, target2 }
                        }
                        MjcfSensorKind::FromTo => {
                            RoboticsSensorKind::GeomFromTo { target1, target2 }
                        }
                        _ => unreachable!(),
                    }
                }
                MjcfSensorKind::EPotential => RoboticsSensorKind::PotentialEnergy,
                MjcfSensorKind::EKinetic => RoboticsSensorKind::KineticEnergy,
                MjcfSensorKind::Clock => RoboticsSensorKind::Clock,
                MjcfSensorKind::Rangefinder => {
                    let data_attr = s.extra_attrs.get("data").map(String::as_str);
                    let data_mask = match data_attr {
                        Some(raw) => RayDataFieldMask::from_mjcf_data_str(raw)?,
                        None => RayDataFieldMask::DIST,
                    };
                    if s.objtype.as_deref() == Some("camera") {
                        let cname = req_target(s, &label, "camera")?;
                        let &camera = cam_idx_by_name.get(cname).ok_or_else(|| {
                            ImportError::UnknownReference {
                                context: "rangefinder camera",
                                name: cname.to_string(),
                            }
                        })?;
                        let res = scene.cameras[camera].resolution;
                        RoboticsSensorKind::CameraRangefinder {
                            camera,
                            width: res[0] as usize,
                            height: res[1] as usize,
                            data_mask,
                        }
                    } else {
                        let site = lookup_site(req_target(s, &label, "site")?)?;
                        if data_attr.is_some() {
                            RoboticsSensorKind::RangefinderFields { site, data_mask }
                        } else {
                            RoboticsSensorKind::Rangefinder { site }
                        }
                    }
                }
                MjcfSensorKind::InsideSite => {
                    let enclosed = s
                        .extra_attrs
                        .get("enclosed")
                        .is_some_and(|v| v.eq_ignore_ascii_case("true"));
                    let site_name = s.refname.as_deref().ok_or_else(|| {
                        aux_err("sensor", &label, "missing containing site attribute for insidesite")
                    })?;
                    if let Some(rt) = s.reftype.as_deref()
                        && rt != "site"
                    {
                        return Err(aux_err(
                            "sensor",
                            &label,
                            format!("insidesite reftype must be \"site\", got {rt:?}"),
                        ));
                    }
                    let site = lookup_site(site_name)?;
                    let ot = s.objtype.as_deref().unwrap_or("body");
                    let target = if ot == "world" && s.target.is_none() {
                        FrameRef::World
                    } else {
                        let tname = req_target(s, &label, "objname")?;
                        lookup_frame(ot, tname, &label)?
                    };
                    if enclosed {
                        RoboticsSensorKind::InsideSiteEnclosed { target, site }
                    } else {
                        RoboticsSensorKind::InsideSite { target, site }
                    }
                }
                MjcfSensorKind::Contact => {
                    let lookup_contact_side = |kind_opt: Option<&str>,
                                               name_opt: Option<&str>|
                     -> Result<ContactMatchTarget, ImportError> {
                        match (kind_opt, name_opt) {
                            (None, None) => Ok(ContactMatchTarget::Wildcard),
                            (Some("world"), _) => Ok(ContactMatchTarget::World),
                            (Some("site"), Some(name)) => {
                                Ok(ContactMatchTarget::Site(lookup_site(name)?))
                            }
                            (Some("geom"), Some(name)) => {
                                let &raw_idx =
                                    geom_idx_by_name.get(name).ok_or_else(|| {
                                        ImportError::UnknownReference {
                                            context: "contact sensor geom",
                                            name: name.to_string(),
                                        }
                                    })?;
                                Ok(ContactMatchTarget::Geom(raw_idx))
                            }
                            (Some("body"), Some(name)) => {
                                if name == "world" {
                                    Ok(ContactMatchTarget::World)
                                } else {
                                    Ok(ContactMatchTarget::Body(lookup_body(name, &label)?))
                                }
                            }
                            (Some("xbody") | Some("subtree"), Some(name)) => {
                                if name == "world" {
                                    Ok(ContactMatchTarget::World)
                                } else {
                                    Ok(ContactMatchTarget::XBody(lookup_body(name, &label)?))
                                }
                            }
                            (Some(other), _) => Err(aux_err(
                                "sensor",
                                &label,
                                format!("unsupported contact sensor target type {other:?}"),
                            )),
                            (None, Some(name)) => Err(aux_err(
                                "sensor",
                                &label,
                                format!("contact sensor target {name:?} is missing its type"),
                            )),
                        }
                    };
                    let obj1 = lookup_contact_side(s.objtype.as_deref(), s.target.as_deref())?;
                    let obj2 = lookup_contact_side(s.reftype.as_deref(), s.refname.as_deref())?;
                    let fields = match s.extra_attrs.get("data") {
                        None => ContactFieldMask::FOUND,
                        Some(raw) => {
                            let mut bits = 0u16;
                            for tok in raw.split_ascii_whitespace() {
                                let flag = match tok.to_ascii_lowercase().as_str() {
                                    "found" => ContactFieldMask::FOUND,
                                    "force" => ContactFieldMask::FORCE,
                                    "torque" => ContactFieldMask::TORQUE,
                                    "dist" => ContactFieldMask::DIST,
                                    "pos" => ContactFieldMask::POS,
                                    "normal" => ContactFieldMask::NORMAL,
                                    "tangent" => ContactFieldMask::TANGENT,
                                    "linvel" => ContactFieldMask::LINVEL,
                                    "angvel" => ContactFieldMask::ANGVEL,
                                    other => {
                                        return Err(aux_err(
                                            "sensor",
                                            &label,
                                            format!("unknown contact sensor data field {other:?}"),
                                        ));
                                    }
                                };
                                bits |= flag.bits();
                            }
                            ContactFieldMask::from_bits_checked(bits).ok_or_else(|| {
                                aux_err(
                                    "sensor",
                                    &label,
                                    "contact sensor data attribute must name at least one field",
                                )
                            })?
                        }
                    };
                    let reduction = match s.extra_attrs.get("reduce").map(String::as_str) {
                        None => ContactReduction::None,
                        Some(r) if r.eq_ignore_ascii_case("none") => ContactReduction::None,
                        Some(r) if r.eq_ignore_ascii_case("mindist") => ContactReduction::MinDist,
                        Some(r) if r.eq_ignore_ascii_case("maxforce") => ContactReduction::MaxForce,
                        Some(r) if r.eq_ignore_ascii_case("netforce") => ContactReduction::NetForce,
                        Some(other) => {
                            return Err(aux_err(
                                "sensor",
                                &label,
                                format!("unsupported contact sensor reduce mode {other:?}"),
                            ));
                        }
                    };
                    let max_slots = match s.extra_attrs.get("num") {
                        None => 1usize,
                        Some(raw) => {
                            let parsed: usize = raw.trim().parse().map_err(|_| {
                                aux_err(
                                    "sensor",
                                    &label,
                                    format!("invalid contact sensor num={raw:?}; expected integer >= 1"),
                                )
                            })?;
                            if parsed == 0 {
                                return Err(aux_err(
                                    "sensor",
                                    &label,
                                    "contact sensor num must be >= 1",
                                ));
                            }
                            parsed
                        }
                    };
                    RoboticsSensorKind::Contact(ContactSensorConfig {
                        obj1,
                        obj2,
                        fields,
                        reduction,
                        max_slots,
                    })
                }
                MjcfSensorKind::Tactile => {
                    let geom_name = req_target(s, &label, "geom")?;
                    let &raw_geom_idx = geom_idx_by_name.get(geom_name).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "tactile sensor geom",
                            name: geom_name.to_string(),
                        }
                    })?;
                    let g = &self.geoms[raw_geom_idx];
                    let mesh_name = match s.extra_attrs.get("mesh") {
                        Some(m) if !m.trim().is_empty() => m.clone(),
                        _ => match &g.shape {
                            LoweredShape::Mesh { name, .. } => name.clone(),
                            _ => {
                                return Err(aux_err(
                                    "sensor",
                                    &label,
                                    "tactile sensor requires a mesh attribute",
                                ));
                            }
                        },
                    };
                    let mesh_data = self.meshes.get(&mesh_name).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "tactile sensor mesh",
                            name: mesh_name.clone(),
                        }
                    })?;
                    if mesh_data.vertices.is_empty() {
                        return Err(aux_err(
                            "sensor",
                            &label,
                            format!("tactile sensor mesh {mesh_name:?} has zero vertices"),
                        ));
                    }
                    let taxel_count = mesh_data.vertices.len();
                    let binding_index = bindings.len();
                    tactile_sensors.push(LoweredTactileSensor {
                        binding_index,
                        name: s.name.clone().unwrap_or_else(|| format!("tactile_{idx}")),
                        raw_geom_index: raw_geom_idx,
                        link_index: g.link_index,
                        mocap_body: g.mocap_body,
                        pose_in_link: g.pose_in_link,
                        mesh_name,
                        vertices: mesh_data.vertices.clone(),
                        triangles: mesh_data.triangles.clone(),
                    });
                    RoboticsSensorKind::Tactile {
                        geom: raw_geom_idx,
                        taxel_count,
                        channels: 3,
                    }
                }
                MjcfSensorKind::Plugin => {
                    let mut config = BTreeMap::new();
                    let mut resolved_plugin = s.plugin.clone();
                    if let Some(ref inst_name) = s.plugin_instance {
                        let inst = plugin_inst_map.get(inst_name.as_str()).ok_or_else(|| {
                            ImportError::UnknownReference {
                                context: "sensor plugin instance",
                                name: inst_name.clone(),
                            }
                        })?;
                        if resolved_plugin.is_none() {
                            resolved_plugin = Some(inst.plugin.clone());
                        }
                        for (k, v) in &inst.config {
                            config.insert(k.clone(), v.clone());
                        }
                    }
                    for (k, v) in &s.plugin_config {
                        config.insert(k.clone(), v.clone());
                    }
                    let plugin_name = resolved_plugin.ok_or_else(|| {
                        aux_err("sensor", &label, "plugin sensor missing plugin identifier")
                    })?;
                    let site_index = match s.target.as_deref() {
                        Some(sname)
                            if matches!(s.objtype.as_deref(), None | Some("site")) =>
                        {
                            Some(lookup_site(sname)?)
                        }
                        _ => None,
                    };
                    let stage = match s.extra_attrs.get("needstage").map(|v| v.to_ascii_lowercase()) {
                        Some(ref st) if st == "pos" => SensorStage::Pos,
                        Some(ref st) if st == "vel" => SensorStage::Vel,
                        Some(ref st) if st == "acc" => SensorStage::Acc,
                        _ if plugin_name == "mujoco.sensor.touch_grid" => SensorStage::Acc,
                        _ => SensorStage::Pos,
                    };
                    let dim = if let Some(raw_dim) = s.extra_attrs.get("dim") {
                        raw_dim.trim().parse::<usize>().map_err(|_| {
                            aux_err("sensor", &label, format!("invalid plugin sensor dim={raw_dim:?}"))
                        })?
                    } else if plugin_name == "mujoco.sensor.touch_grid" {
                        let nch: usize = config
                            .get("nchannel")
                            .map(|v| v.trim().parse::<usize>().unwrap_or(1))
                            .unwrap_or(1);
                        let sz: Vec<usize> = config
                            .get("size")
                            .map(|v| {
                                v.split_whitespace()
                                    .filter_map(|t| t.parse::<usize>().ok())
                                    .collect()
                            })
                            .unwrap_or_default();
                        if sz.len() != 2 || sz[0] == 0 || sz[1] == 0 || !(1..=6).contains(&nch) {
                            return Err(aux_err(
                                "sensor",
                                &label,
                                "mujoco.sensor.touch_grid requires size=\"n_az n_el\" (>=1) and nchannel in 1..=6",
                            ));
                        }
                        sz[0].checked_mul(sz[1])
                            .and_then(|c| c.checked_mul(nch))
                            .ok_or_else(|| aux_err("sensor", &label, "touch_grid dim overflow"))?
                    } else {
                        1usize
                    };
                    let plugin_id = plugin_sensors.len();
                    let binding_index = bindings.len();
                    plugin_sensors.push(LoweredPluginSensor {
                        binding_index,
                        plugin_id,
                        name: label.clone(),
                        plugin: plugin_name,
                        instance: s.plugin_instance.clone(),
                        site_index,
                        config,
                        stage,
                        dim,
                    });
                    RoboticsSensorKind::Plugin {
                        plugin_id,
                        stage,
                        dim,
                    }
                }
                MjcfSensorKind::User => {
                    let stage = match s.extra_attrs.get("needstage").map(|v| v.to_ascii_lowercase()) {
                        Some(ref st) if st == "pos" => SensorStage::Pos,
                        Some(ref st) if st == "vel" => SensorStage::Vel,
                        _ => SensorStage::Acc,
                    };
                    let dim = match s.extra_attrs.get("dim") {
                        Some(raw_dim) => raw_dim.trim().parse::<usize>().map_err(|_| {
                            aux_err("sensor", &label, format!("invalid user sensor dim={raw_dim:?}"))
                        })?,
                        None => 1usize,
                    };
                    let user_id = user_sensors.len();
                    let binding_index = bindings.len();
                    user_sensors.push(LoweredUserSensor {
                        binding_index,
                        user_id,
                        name: label.clone(),
                        stage,
                        dim,
                    });
                    RoboticsSensorKind::User {
                        user_id,
                        stage,
                        dim,
                    }
                }
            };

            let dim = kind.dim();
            bindings.push(SensorBinding::new(kind, s.cutoff, offset));
            names.push(s.name.clone());
            offset = offset
                .checked_add(dim)
                .ok_or_else(|| aux_err("sensor", &label, "sensordata offset overflow"))?;
        }

        Ok(LoweredSensorBank {
            bindings,
            names,
            total_dim: offset,
            scene,
            site_meshes,
            tactile_sensors,
            plugin_sensors,
            user_sensors,
        })
    }

    /// Lower and validate every parsed [`MjcfKeyframe`] against the model dimensions.
    ///
    /// Omitted (empty) `qpos`, `qvel`, and `ctrl` arrays default to an admissible
    /// neutral configuration ([`ArticulatedModel::neutral_qpos`], clamping scalar
    /// joints whose limits exclude `0.0` into `[lower, upper]`), zeros of
    /// `dof_count()`, and zeros of `actuators.len()`, respectively. `Ball`/`Free`
    /// and `mquat` quaternions are peak-scaled normalized to unit length;
    /// non-finite entries, zero quaternions, and mismatched lengths fail closed
    /// with [`ImportError::UnsupportedAuxiliary`].
    /// Free-joint world poses and linear velocities are expressed relative to
    /// each body's initial frame. Ball joints and angular velocities are local.
    pub fn lower_keyframes(&self) -> Result<Vec<LoweredKeyframe>, ImportError> {
        let nq = self.model.qpos_count();
        let nv = self.model.dof_count();
        let nu = self.actuators.len();
        let mut out = Vec::with_capacity(self.keyframes.len());

        for (idx, kf) in self.keyframes.iter().enumerate() {
            let label = kf
                .name
                .clone()
                .unwrap_or_else(|| format!("keyframe_{idx}"));
            if !kf.time_s.is_finite() {
                return Err(aux_err("keyframe", &label, "time must be finite"));
            }
            let mut qpos = if kf.qpos.is_empty() {
                self.admissible_neutral_qpos()
            } else if kf.qpos.len() == nq {
                if !kf.qpos.iter().all(|v| v.is_finite()) {
                    return Err(aux_err("keyframe", &label, "qpos entries must be finite"));
                }
                kf.qpos.clone()
            } else {
                return Err(aux_err(
                    "keyframe",
                    &label,
                    format!("qpos length {} does not match model qpos_count {}", kf.qpos.len(), nq),
                ));
            };
            for (li, link) in self.model.links().iter().enumerate() {
                let Some(qa) = self.model.qpos_adr(li) else {
                    continue;
                };
                let q_off = match link.joint().kind() {
                    JointKind::Ball => Some(qa),
                    JointKind::Free => Some(qa + 3),
                    JointKind::Fixed
                    | JointKind::Revolute
                    | JointKind::Prismatic
                    | JointKind::Helical => None,
                };
                if let Some(off) = q_off {
                    let raw = [qpos[off], qpos[off + 1], qpos[off + 2], qpos[off + 3]];
                    let unit = normalize_quat_wxyz(raw).ok_or_else(|| {
                        aux_err(
                            "keyframe",
                            &label,
                            format!("link {li} quaternion must be finite and nonzero"),
                        )
                    })?;
                    qpos[off..off + 4].copy_from_slice(&unit);
                }
            }

            let mut qvel = if kf.qvel.is_empty() {
                vec![0.0_f64; nv]
            } else if kf.qvel.len() == nv {
                if !kf.qvel.iter().all(|v| v.is_finite()) {
                    return Err(aux_err("keyframe", &label, "qvel entries must be finite"));
                }
                kf.qvel.clone()
            } else {
                return Err(aux_err(
                    "keyframe",
                    &label,
                    format!("qvel length {} does not match model dof_count {}", kf.qvel.len(), nv),
                ));
            };

            map_free_joint_frames(
                &self.model,
                (!kf.qpos.is_empty()).then_some(qpos.as_mut_slice()),
                &mut qvel,
                |start| start.inverse(),
            )?;

            if !kf.act.iter().all(|v| v.is_finite()) {
                return Err(aux_err("keyframe", &label, "act entries must be finite"));
            }
            let ctrl = if kf.ctrl.is_empty() {
                vec![0.0_f64; nu]
            } else if kf.ctrl.len() == nu {
                if !kf.ctrl.iter().all(|v| v.is_finite()) {
                    return Err(aux_err("keyframe", &label, "ctrl entries must be finite"));
                }
                kf.ctrl.clone()
            } else {
                return Err(aux_err(
                    "keyframe",
                    &label,
                    format!("ctrl length {} does not match actuator count {}", kf.ctrl.len(), nu),
                ));
            };

            if !kf.mpos.len().is_multiple_of(3) || !kf.mpos.iter().all(|v| v.is_finite()) {
                return Err(aux_err(
                    "keyframe",
                    &label,
                    "mpos must be finite with length divisible by 3",
                ));
            }
            if !kf.mquat.len().is_multiple_of(4) {
                return Err(aux_err(
                    "keyframe",
                    &label,
                    "mquat length must be divisible by 4",
                ));
            }
            if !kf.mpos.is_empty()
                && !kf.mquat.is_empty()
                && kf.mpos.len() / 3 != kf.mquat.len() / 4
            {
                return Err(aux_err(
                    "keyframe",
                    &label,
                    format!(
                        "mpos body count {} does not match mquat body count {}",
                        kf.mpos.len() / 3,
                        kf.mquat.len() / 4
                    ),
                ));
            }
            let mut mquat = Vec::with_capacity(kf.mquat.len());
            for chunk in kf.mquat.chunks_exact(4) {
                let unit = normalize_quat_wxyz([chunk[0], chunk[1], chunk[2], chunk[3]])
                    .ok_or_else(|| {
                        aux_err("keyframe", &label, "mquat entries must be finite and nonzero")
                    })?;
                mquat.extend_from_slice(&unit);
            }

            out.push(LoweredKeyframe {
                name: kf.name.clone(),
                time_s: kf.time_s,
                qpos,
                qvel,
                act: kf.act.clone(),
                ctrl,
                mpos: kf.mpos.clone(),
                mquat,
            });
        }
        Ok(out)
    }
}

fn aux_err(context: &'static str, name: &str, reason: impl Into<String>) -> ImportError {
    ImportError::UnsupportedAuxiliary {
        context,
        name: name.to_string(),
        reason: reason.into(),
    }
}

fn validate_range(
    context: &'static str,
    name: &str,
    field: &'static str,
    range: [f64; 2],
) -> Result<[f64; 2], ImportError> {
    if !range[0].is_finite() || !range[1].is_finite() || range[0] > range[1] {
        return Err(aux_err(
            context,
            name,
            format!("{field} must be finite with lo <= hi"),
        ));
    }
    Ok(range)
}

fn lower_opt_range(
    context: &'static str,
    name: &str,
    field: &'static str,
    limited: bool,
    raw: Option<[f64; 2]>,
) -> Result<Option<[f64; 2]>, ImportError> {
    if !limited {
        return Ok(None);
    }
    let range = raw.ok_or_else(|| aux_err(context, name, format!("limited requires {field}")))?;
    Ok(Some(validate_range(context, name, field, range)?))
}

fn normalize_quat_wxyz(raw: [f64; 4]) -> Option<[f64; 4]> {
    if !raw.iter().all(|c| c.is_finite()) {
        return None;
    }
    let q_max = raw.iter().fold(0.0_f64, |acc, c| acc.max(c.abs()));
    if q_max == 0.0 {
        return None;
    }
    let qs = raw.map(|c| c / q_max);
    let q_inv_len = 1.0 / (qs[0] * qs[0] + qs[1] * qs[1] + qs[2] * qs[2] + qs[3] * qs[3]).sqrt();
    let unit = qs.map(|c| c * q_inv_len);
    unit.iter().all(|c| c.is_finite()).then_some(unit)
}

const fn mat3_to_rows(m: Mat3) -> [[f64; 3]; 3] {
    [
        [m.m[0], m.m[1], m.m[2]],
        [m.m[3], m.m[4], m.m[5]],
        [m.m[6], m.m[7], m.m[8]],
    ]
}

/// Convert a sign-dependent [`MjcfSolRef`] into `fs-contact`'s typed [`ComplianceParam`].
pub fn solref_to_compliance(
    context: &str,
    solref: MjcfSolRef,
) -> Result<ComplianceParam, ImportError> {
    match solref {
        MjcfSolRef::TimeConstDampRatio {
            timeconst_s,
            dampratio,
        } => {
            if !timeconst_s.is_finite()
                || timeconst_s <= 0.0
                || !dampratio.is_finite()
                || dampratio < 0.0
            {
                return Err(ImportError::InvalidSolRef {
                    context: context.to_string(),
                    raw: solref.to_raw(),
                });
            }
            Ok(ComplianceParam::TimeConstDampRatio {
                tau_s: Time::new(timeconst_s),
                zeta: Dimensionless::new(dampratio),
            })
        }
        MjcfSolRef::DirectStiffnessDamping { stiffness, damping } => {
            if !stiffness.is_finite()
                || stiffness < 0.0
                || !damping.is_finite()
                || damping < 0.0
                || (stiffness == 0.0 && damping == 0.0)
            {
                return Err(ImportError::InvalidSolRef {
                    context: context.to_string(),
                    raw: solref.to_raw(),
                });
            }
            Ok(ComplianceParam::DirectStiffnessDamping {
                k: ContactStiffness::new(stiffness),
                c: ContactDamping::new(damping),
            })
        }
    }
}

/// Exact parallel-axis theorem welding of a child body's [`SpatialInertia`] into
/// a parent body across rigid transform `parent_from_child = (R, p)`.
///
/// Uses the cancellation-free centroidal formulation:
/// - `c2_p = R * c2_c + p`
/// - `I2_p = R * I2_c * R^T`
/// - `m_tot = m1 + m2`
/// - `d = c2_p - c1`
/// - `c_tot = c1 + d * (m2 / m_tot)`
/// - `mu = min(m1, m2) * (max(m1, m2) / m_tot)`
/// - `I_tot = I1 + I2_p + mu * (||d||² I_3 - d d^T)`
pub fn weld_spatial_inertia(
    parent: SpatialInertia,
    parent_from_child: Se3,
    child: SpatialInertia,
) -> Result<SpatialInertia, ImportError> {
    let shifted_child = transform_spatial_inertia(parent_from_child, child)?;
    merge_two_spatial_inertias(parent, shifted_child)
}

/// Express `child`'s spatial inertia in a parent frame related by `parent_from_child`.
pub fn transform_spatial_inertia(
    parent_from_child: Se3,
    child: SpatialInertia,
) -> Result<SpatialInertia, ImportError> {
    let r = parent_from_child.rotation().matrix();
    let com_in_parent = r.apply(child.center_of_mass()) + parent_from_child.translation();
    let rotated = symmetrize_mat3(r.compose(child.inertia_com()).compose(r.transpose()));
    Ok(SpatialInertia::new(child.mass(), com_in_parent, rotated)?)
}

fn merge_two_spatial_inertias(
    a: SpatialInertia,
    b: SpatialInertia,
) -> Result<SpatialInertia, ImportError> {
    let m1 = a.mass();
    let m2 = b.mass();
    let mass = m1 + m2;
    if !mass.is_finite() || mass <= 0.0 {
        return Err(ImportError::Articulated(ArticulatedError::InvalidMass));
    }
    let weight = m2 / mass;
    let reduced = m1.min(m2) * (m1.max(m2) / mass);
    let d = b.center_of_mass() - a.center_of_mass();
    let center = a.center_of_mass() + d.scale(weight);
    let d2 = d.dot(d);
    let parallel = [
        d2 - d.x * d.x,
        -d.x * d.y,
        -d.x * d.z,
        -d.x * d.y,
        d2 - d.y * d.y,
        -d.y * d.z,
        -d.x * d.z,
        -d.y * d.z,
        d2 - d.z * d.z,
    ];
    let mut tensor = Mat3::zero();
    for i in 0..9 {
        tensor.m[i] = a.inertia_com().m[i] + b.inertia_com().m[i] + reduced * parallel[i];
    }
    Ok(SpatialInertia::new(mass, center, symmetrize_mat3(tensor))?)
}

/// Parse and lower a URDF XML string in one convenience call.
pub fn import_urdf_str(
    xml: &str,
    parse_options: &UrdfParseOptions,
    import_options: &RobotImportOptions,
) -> Result<ImportedRobotModel, ImportError> {
    let doc = parse_urdf_str_with_options(xml, parse_options)?;
    lower_urdf(&doc, import_options)
}

/// Parse and lower an MJCF XML string in one convenience call.
pub fn import_mjcf_str(
    xml: &str,
    parse_options: &MjcfParseOptions,
    import_options: &RobotImportOptions,
) -> Result<ImportedRobotModel, ImportError> {
    let doc = parse_mjcf_str_with_options(xml, parse_options)?;
    lower_mjcf(&doc, import_options)
}

// ---------------------------------------------------------------------------
// Internal intermediate tree for uniform welding + emission
// ---------------------------------------------------------------------------

/// Reference-frame alignment, anisotropic scaling, and optional convex-hull
/// vertex budget parsed from an MJCF `<mesh>` asset (`user_mesh.cc:1340-1423`).
///
/// Vertices transform in MuJoCo's exact order:
/// `v' = scale ⊙ (refquat⁻¹ * (v - refpos))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MjcfMeshTransform {
    /// Nonzero anisotropic scale `[sx, sy, sz]`.
    pub scale: [f64; 3],
    /// Reference origin subtracted before rotation `[m]`.
    pub refpos: [f64; 3],
    /// Reference unit quaternion `[w, x, y, z]` whose inverse rotates `v - refpos`.
    pub refquat: [f64; 4],
    /// Optional `maxhullvert` vertex budget (`>= 4`).
    pub max_hull_vert: Option<usize>,
}

impl Default for MjcfMeshTransform {
    fn default() -> Self {
        Self {
            scale: [1.0, 1.0, 1.0],
            refpos: [0.0, 0.0, 0.0],
            refquat: [1.0, 0.0, 0.0, 0.0],
            max_hull_vert: None,
        }
    }
}

/// Extract [`MjcfMeshTransform`] from a parsed [`fs_io::mjcf::MjcfMeshAsset`].
#[must_use]
pub const fn mjcf_mesh_transform(asset: &fs_io::mjcf::MjcfMeshAsset) -> MjcfMeshTransform {
    MjcfMeshTransform {
        scale: asset.scale,
        refpos: asset.refpos,
        refquat: asset.refquat,
        max_hull_vert: asset.max_hull_vert,
    }
}

/// Apply MuJoCo's exact `<mesh>` vertex alignment (`user_mesh.cc:1340-1423`):
/// `v' = scale ⊙ (refquat⁻¹ * (v - refpos))`, normalizing nonzero `refquat`
/// before rotation.
pub fn transform_mjcf_mesh_vertices(
    vertices: &[[f64; 3]],
    xform: &MjcfMeshTransform,
) -> Result<Vec<[f64; 3]>, ImportError> {
    if !xform.refpos.iter().all(|c| c.is_finite()) {
        return Err(ImportError::InvalidOption(
            "mesh refpos coordinates must be finite",
        ));
    }
    if !xform.scale.iter().all(|c| c.is_finite() && *c != 0.0) {
        return Err(ImportError::InvalidOption(
            "mesh scale components must be finite and nonzero",
        ));
    }
    let unit_q = normalize_quat_wxyz(xform.refquat).ok_or_else(|| {
        if !xform.refquat.iter().all(|c| c.is_finite()) {
            ImportError::InvalidOption("mesh refquat components must be finite")
        } else {
            ImportError::InvalidOption("mesh refquat must have nonzero norm")
        }
    })?;
    let q = Quat {
        w: unit_q[0],
        x: unit_q[1],
        y: unit_q[2],
        z: unit_q[3],
    };
    let inv_rot = So3::try_from_quat(q)?.inverse();
    let mut out = Vec::with_capacity(vertices.len());
    for &v in vertices {
        if !v.iter().all(|c| c.is_finite()) {
            return Err(ImportError::InvalidOption(
                "mesh vertex coordinates must be finite",
            ));
        }
        let shifted = Vec3::new(
            v[0] - xform.refpos[0],
            v[1] - xform.refpos[1],
            v[2] - xform.refpos[2],
        );
        let rotated = inv_rot.rotate(shifted)?;
        let scaled = [
            rotated.x * xform.scale[0],
            rotated.y * xform.scale[1],
            rotated.z * xform.scale[2],
        ];
        if !scaled.iter().all(|c| c.is_finite()) {
            return Err(ImportError::InvalidOption(
                "transformed mesh vertex overflowed f64",
            ));
        }
        out.push(scaled);
    }
    Ok(out)
}

#[derive(Clone)]
struct PendingGeom {
    name: Option<String>,
    pose: Se3,
    shape: LoweredShape,
    is_visual: bool,
    contype: u32,
    conaffinity: u32,
    condim: u8,
    friction: ContactFriction,
    compliance: ComplianceParam,
    impedance: ContactImpedance,
    margin_m: f64,
    gap_m: f64,
    adhesion_n: f64,
    solmix: f64,
    priority: i32,
    group: i32,
    material: Option<String>,
    rgba: Option<[f64; 4]>,
    surface_vel: [f64; 6],
    fluid_shape_ellipsoid: bool,
    fluid_coef: [f64; 5],
    explicit_mass: Option<f64>,
    density: f64,
    shell_inertia: bool,
    mesh_refpos: [f64; 3],
    mesh_refquat: [f64; 4],
    mesh_max_hull_vert: Option<usize>,
}

#[derive(Clone)]
struct PendingSite {
    name: Option<String>,
    pose: Se3,
    site_type: MjcfGeomType,
    size: [f64; 3],
    group: i32,
    mesh: Option<String>,
}

#[derive(Clone)]
struct PendingCamera {
    name: Option<String>,
    pose: Se3,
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
    mode: String,
    target: Option<String>,
}

#[derive(Clone)]
struct PendingLight {
    name: Option<String>,
    pos: [f64; 3],
    dir: [f64; 3],
    mode: String,
    target: Option<String>,
    light_type: MjcfLightType,
    active: bool,
    castshadow: bool,
    diffuse: [f64; 3],
    ambient: [f64; 3],
    specular: [f64; 3],
    attenuation: [f64; 3],
    cutoff_deg: f64,
    exponent: f64,
    intensity: f64,
    bulbradius: f64,
    range: f64,
}

#[derive(Clone)]
enum PendingJointSpec {
    Fixed {
        name: Option<String>,
    },
    Single {
        name: Option<String>,
        model: JointModel,
        reference: f64,
        constraint_params: LoweredJointConstraintParams,
    },
    Planar {
        name: Option<String>,
        limits: [Option<JointLimits>; 3],
    },
    Composite {
        joints: Vec<(Option<String>, JointModel, f64, LoweredJointConstraintParams)>,
    },
}

impl PendingJointSpec {
    const fn is_fixed(&self) -> bool {
        matches!(self, Self::Fixed { .. })
    }

    fn fixed_name(&self) -> &str {
        match self {
            Self::Fixed { name } => name.as_deref().unwrap_or("<implicit_fixed>"),
            _ => "",
        }
    }
}

#[derive(Clone)]
struct PendingNode {
    name: String,
    parent_from_self: Se3,
    joint: PendingJointSpec,
    gravcomp: f64,
    inertia: Option<SpatialInertia>,
    own_inertia: Option<SpatialInertia>,
    geoms: Vec<PendingGeom>,
    sites: Vec<PendingSite>,
    cameras: Vec<PendingCamera>,
    lights: Vec<PendingLight>,
    children: Vec<PendingNode>,
    /// Descendants already welded into this node (`(link_name, joint_name, self_from_desc, own_inertia)`).
    welded_descendants: Vec<(String, String, Se3, Option<SpatialInertia>)>,
}

fn validate_options(options: &RobotImportOptions) -> Result<SpatialInertia, ImportError> {
    if !options.default_density_kg_m3.is_finite() || options.default_density_kg_m3 <= 0.0 {
        return Err(ImportError::InvalidOption(
            "default_density_kg_m3 must be finite and positive",
        ));
    }
    if !options.default_shell_thickness_m.is_finite() || options.default_shell_thickness_m <= 0.0 {
        return Err(ImportError::InvalidOption(
            "default_shell_thickness_m must be finite and positive",
        ));
    }
    if !options.default_velocity_limit.is_finite() || options.default_velocity_limit <= 0.0 {
        return Err(ImportError::InvalidOption(
            "default_velocity_limit must be finite and positive",
        ));
    }
    if !options.default_effort_limit.is_finite() || options.default_effort_limit <= 0.0 {
        return Err(ImportError::InvalidOption(
            "default_effort_limit must be finite and positive",
        ));
    }
    if let Some(carrier) = options.carrier_inertia {
        return Ok(carrier);
    }
    Ok(SpatialInertia::new(
        DEFAULT_CARRIER_MASS_KG,
        Vec3::new(0.0, 0.0, 0.0),
        Mat3 {
            m: [
                DEFAULT_CARRIER_INERTIA,
                0.0,
                0.0,
                0.0,
                DEFAULT_CARRIER_INERTIA,
                0.0,
                0.0,
                0.0,
                DEFAULT_CARRIER_INERTIA,
            ],
        },
    )?)
}

/// Bottom-up exact parallel-axis fixed-joint welding.
fn weld_fixed_children_recursive(
    node: &mut PendingNode,
    keep_links: &BTreeSet<String>,
) -> Result<(), ImportError> {
    let mut old_children = core::mem::take(&mut node.children);
    let mut kept_children = Vec::with_capacity(old_children.len());

    for mut child in old_children.drain(..) {
        weld_fixed_children_recursive(&mut child, keep_links)?;
        if child.joint.is_fixed() && !keep_links.contains(&child.name) {
            let t_pc = child.parent_from_self;
            let joint_name = child.joint.fixed_name().to_string();
            // Fold composite inertia into parent.
            node.inertia = merge_optional_inertia(node.inertia, t_pc, child.inertia)?;
            // Record direct child's own un-welded mass/inertia in parent's frame.
            node.welded_descendants.push((
                child.name.clone(),
                joint_name,
                t_pc,
                child.own_inertia,
            ));
            // Propagate any descendants previously welded into `child`, transforming into `node`.
            for (dname, djname, t_cd, dine) in child.welded_descendants {
                let t_pd = t_pc.compose(t_cd)?;
                node.welded_descendants.push((dname, djname, t_pd, dine));
            }
            // Shift geoms, sites, cameras into parent frame.
            for mut g in child.geoms {
                g.pose = t_pc.compose(g.pose)?;
                node.geoms.push(g);
            }
            for mut s in child.sites {
                s.pose = t_pc.compose(s.pose)?;
                node.sites.push(s);
            }
            for mut c in child.cameras {
                c.pose = t_pc.compose(c.pose)?;
                node.cameras.push(c);
            }
            for mut l in child.lights {
                let p = t_pc.transform_point(Vec3::new(l.pos[0], l.pos[1], l.pos[2]))?;
                let d = t_pc.rotation().rotate(Vec3::new(l.dir[0], l.dir[1], l.dir[2]))?;
                l.pos = [p.x, p.y, p.z];
                l.dir = [d.x, d.y, d.z];
                node.lights.push(l);
            }
            // Re-parent any surviving (non-fixed or pinned) grandchildren to `node`.
            for mut grand in child.children {
                grand.parent_from_self = t_pc.compose(grand.parent_from_self)?;
                kept_children.push(grand);
            }
        } else {
            kept_children.push(child);
        }
    }
    node.children = kept_children;
    Ok(())
}

fn merge_optional_inertia(
    parent: Option<SpatialInertia>,
    parent_from_child: Se3,
    child: Option<SpatialInertia>,
) -> Result<Option<SpatialInertia>, ImportError> {
    match (parent, child) {
        (Some(p), Some(c)) => Ok(Some(weld_spatial_inertia(p, parent_from_child, c)?)),
        (Some(p), None) => Ok(Some(p)),
        (None, Some(c)) => Ok(Some(transform_spatial_inertia(parent_from_child, c)?)),
        (None, None) => Ok(None),
    }
}

struct EmitState {
    links: Vec<Link>,
    link_index_by_name: BTreeMap<String, usize>,
    welded_frame_map: BTreeMap<String, (usize, Se3)>,
    joint_link_by_name: BTreeMap<String, usize>,
    joint_ref_by_name: BTreeMap<String, f64>,
    joint_names_by_link: Vec<Option<String>>,
    joint_constraint_params: Vec<LoweredJointConstraintParams>,
    geoms: Vec<LoweredGeom>,
    sites: Vec<LoweredSite>,
    cameras: Vec<LoweredCamera>,
    lights: Vec<LoweredLight>,
    carrier_mass_kg: f64,
    carrier_inertia: SpatialInertia,
}

fn emit_node_recursive(
    node: PendingNode,
    parent_index: Option<usize>,
    state: &mut EmitState,
    receipt: &mut RobotImportReceipt,
) -> Result<(), ImportError> {
    let body_inertia = node.inertia.ok_or_else(|| ImportError::MissingInertial {
        link: node.name.clone(),
    })?;
    let body_idx = match node.joint {
        PendingJointSpec::Fixed { name } => {
            let idx = state.links.len();
            let link = Link::new(
                node.name.clone(),
                parent_index,
                node.parent_from_self,
                JointModel::FIXED,
                body_inertia,
            )
            .with_gravcomp(node.gravcomp)?;
            state.links.push(link);
            if let Some(ref jn) = name {
                state.joint_link_by_name.insert(jn.clone(), idx);
                state.joint_ref_by_name.insert(jn.clone(), 0.0);
            }
            state.joint_names_by_link.push(name);
            state
                .joint_constraint_params
                .push(LoweredJointConstraintParams::default());
            idx
        }
        PendingJointSpec::Single {
            name,
            model,
            reference,
            constraint_params,
        } => {
            let idx = state.links.len();
            let link = Link::new(
                node.name.clone(),
                parent_index,
                node.parent_from_self,
                model,
                body_inertia,
            )
            .with_gravcomp(node.gravcomp)?;
            state.links.push(link);
            if let Some(ref jn) = name {
                state.joint_link_by_name.insert(jn.clone(), idx);
                state.joint_ref_by_name.insert(jn.clone(), reference);
            }
            state.joint_names_by_link.push(name);
            state.joint_constraint_params.push(constraint_params);
            idx
        }
        PendingJointSpec::Planar { name, limits } => {
            let start = state.links.len();
            let idx = append_planar_joint(
                &mut state.links,
                &node.name,
                parent_index,
                node.parent_from_self,
                limits,
                state.carrier_inertia,
                body_inertia,
            )?;
            if node.gravcomp != 0.0 {
                let updated = state.links[idx].clone().with_gravcomp(node.gravcomp)?;
                state.links[idx] = updated;
            }
            state.carrier_mass_kg += 2.0 * state.carrier_inertia.mass();
            let base_jname = name.as_deref().unwrap_or(&node.name);
            let jx = format!("{base_jname}_tx");
            let jy = format!("{base_jname}_ty");
            let jz = format!("{base_jname}_rz");
            state.joint_link_by_name.insert(jx.clone(), start);
            state.joint_link_by_name.insert(jy.clone(), start + 1);
            state.joint_link_by_name.insert(jz.clone(), idx);
            if let Some(ref jn) = name {
                state.joint_link_by_name.insert(jn.clone(), idx);
                state.joint_ref_by_name.insert(jn.clone(), 0.0);
            }
            state.link_index_by_name.insert(format!("{}_px", node.name), start);
            state
                .link_index_by_name
                .insert(format!("{}_py", node.name), start + 1);
            state.joint_names_by_link.push(Some(jx));
            state.joint_names_by_link.push(Some(jy));
            state.joint_names_by_link.push(Some(jz));
            state
                .joint_constraint_params
                .push(LoweredJointConstraintParams::default());
            state
                .joint_constraint_params
                .push(LoweredJointConstraintParams::default());
            state
                .joint_constraint_params
                .push(LoweredJointConstraintParams::default());
            idx
        }
        PendingJointSpec::Composite { joints } => {
            let total = joints.len();
            let mut cur_parent = parent_index;
            let mut cur_pose = node.parent_from_self;
            let mut last_idx = 0usize;
            for (k, (jname, jmodel, jref, jparams)) in joints.into_iter().enumerate() {
                let is_last = k + 1 == total;
                let lname = if is_last {
                    node.name.clone()
                } else {
                    format!("{}_j{k}", node.name)
                };
                let link_ine = if is_last {
                    body_inertia
                } else {
                    state.carrier_mass_kg += state.carrier_inertia.mass();
                    state.carrier_inertia
                };
                let idx = state.links.len();
                let mut link = Link::new(lname.clone(), cur_parent, cur_pose, jmodel, link_ine);
                if is_last && node.gravcomp != 0.0 {
                    link = link.with_gravcomp(node.gravcomp)?;
                }
                state.links.push(link);
                if !is_last {
                    state.link_index_by_name.insert(lname, idx);
                }
                if let Some(ref jn) = jname {
                    state.joint_link_by_name.insert(jn.clone(), idx);
                    state.joint_ref_by_name.insert(jn.clone(), jref);
                }
                state.joint_names_by_link.push(jname);
                state.joint_constraint_params.push(jparams);
                cur_parent = Some(idx);
                cur_pose = Se3::identity();
                last_idx = idx;
            }
            last_idx
        }
    };

    state.link_index_by_name.insert(node.name.clone(), body_idx);

    // Emit welded link receipt records anchored to the surviving ancestor `node.name`.
    for (wname, wjoint, t_parent_welded, own_ine) in node.welded_descendants {
        state
            .welded_frame_map
            .insert(wname.clone(), (body_idx, t_parent_welded));
        let (mass_kg, com_in_parent_m, inertia_com_in_parent) = match own_ine {
            Some(si) => {
                let shifted = transform_spatial_inertia(t_parent_welded, si)?;
                let c = shifted.center_of_mass();
                let m = shifted.inertia_com().m;
                (
                    shifted.mass(),
                    [c.x, c.y, c.z],
                    [m[0], m[1], m[2], m[4], m[5], m[8]],
                )
            }
            None => {
                let p = t_parent_welded.translation();
                (0.0, [p.x, p.y, p.z], [0.0; 6])
            }
        };
        receipt.welded_mass_kg += mass_kg;
        receipt.welded_links.push(WeldedLinkRecord {
            link_name: wname,
            parent_name: node.name.clone(),
            joint_name: wjoint,
            mass_kg,
            com_in_parent_m,
            inertia_com_in_parent,
        });
    }

    for g in node.geoms {
        state.geoms.push(LoweredGeom {
            name: g.name,
            link_index: Some(body_idx),
            mocap_body: None,
            link_name: node.name.clone(),
            pose_in_link: g.pose,
            shape: g.shape,
            is_visual: g.is_visual,
            contype: g.contype,
            conaffinity: g.conaffinity,
            condim: g.condim,
            friction: g.friction,
            compliance: g.compliance,
            impedance: g.impedance,
            margin_m: g.margin_m,
            gap_m: g.gap_m,
            adhesion_n: g.adhesion_n,
            solmix: g.solmix,
            priority: g.priority,
            group: g.group,
            material: g.material,
            rgba: g.rgba,
            surface_vel: g.surface_vel,
            fluid_shape_ellipsoid: g.fluid_shape_ellipsoid,
            fluid_coef: g.fluid_coef,
        });
    }
    for s in node.sites {
        state.sites.push(LoweredSite {
            name: s.name,
            link_index: Some(body_idx),
            mocap_body: None,
            link_name: node.name.clone(),
            pose_in_link: s.pose,
            site_type: s.site_type,
            size: s.size,
            group: s.group,
            mesh: s.mesh,
        });
    }
    for c in node.cameras {
        state.cameras.push(LoweredCamera {
            name: c.name,
            link_index: Some(body_idx),
            mocap_body: None,
            link_name: node.name.clone(),
            pose_in_link: c.pose,
            fovy_rad: c.fovy_rad,
            ipd_m: c.ipd_m,
            orthographic: c.orthographic,
            projection: c.projection,
            distortion: c.distortion,
            output: c.output,
            resolution: c.resolution,
            sensor_size: c.sensor_size,
            focal: c.focal,
            focal_pixel: c.focal_pixel,
            principal: c.principal,
            principal_pixel: c.principal_pixel,
            mode: c.mode,
            target: c.target,
        });
    }
    for l in node.lights {
        state.lights.push(LoweredLight {
            name: l.name,
            link_index: Some(body_idx),
            mocap_body: None,
            link_name: node.name.clone(),
            pos_in_link: l.pos,
            dir_in_link: l.dir,
            mode: l.mode,
            target: l.target,
            light_type: l.light_type,
            active: l.active,
            castshadow: l.castshadow,
            diffuse: l.diffuse,
            ambient: l.ambient,
            specular: l.specular,
            attenuation: l.attenuation,
            cutoff_deg: l.cutoff_deg,
            exponent: l.exponent,
            intensity: l.intensity,
            bulbradius: l.bulbradius,
            range: l.range,
        });
    }

    for child in node.children {
        emit_node_recursive(child, Some(body_idx), state, receipt)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// URDF lowering
// ---------------------------------------------------------------------------

/// Lower a quarantined [`UrdfDocument`] into an [`ImportedRobotModel`].
#[allow(clippy::too_many_lines)]
pub fn lower_urdf(
    doc: &UrdfDocument,
    options: &RobotImportOptions,
) -> Result<ImportedRobotModel, ImportError> {
    let carrier_inertia = validate_options(options)?;
    let fuse_static = options.fuse_static.unwrap_or(doc.fuse_static);
    let ifg = options.inertia_from_geom.unwrap_or(doc.inertia_from_geom);
    let mut receipt = doc.receipt.clone();
    receipt.welded_links.clear();
    receipt.inferred_inertias.clear();
    receipt.repaired_inertias.clear();
    receipt.welded_mass_kg = 0.0;

    let link_map: BTreeMap<&str, &fs_io::urdf::UrdfLink> =
        doc.links.iter().map(|l| (l.name.as_str(), l)).collect();
    let mut child_joints: BTreeMap<&str, Vec<&UrdfJoint>> = BTreeMap::new();
    for j in &doc.joints {
        child_joints.entry(j.parent.as_str()).or_default().push(j);
    }

    let mut world_geoms = Vec::new();
    let mut roots: Vec<PendingNode> = Vec::new();

    for root_name in &doc.root_links {
        let link = link_map[root_name.as_str()];
        let is_empty_world = link.name == "world"
            && link
                .inertial
                .is_none_or(|ine| ine.mass_kg == 0.0);
        if is_empty_world {
            for ug in link.visuals.iter().chain(link.collisions.iter()) {
                let pg = lower_urdf_geom(ug, doc, options)?;
                world_geoms.push(LoweredGeom {
                    name: pg.name,
                    link_index: None,
                    mocap_body: None,
                    link_name: "world".to_string(),
                    pose_in_link: pg.pose,
                    shape: pg.shape,
                    is_visual: pg.is_visual,
                    contype: pg.contype,
                    conaffinity: pg.conaffinity,
                    condim: pg.condim,
                    friction: pg.friction,
                    compliance: pg.compliance,
                    impedance: pg.impedance,
                    margin_m: pg.margin_m,
                    gap_m: pg.gap_m,
                    adhesion_n: pg.adhesion_n,
                    solmix: pg.solmix,
                    priority: pg.priority,
                    group: pg.group,
                    material: pg.material,
                    rgba: pg.rgba,
                    surface_vel: pg.surface_vel,
                    fluid_shape_ellipsoid: pg.fluid_shape_ellipsoid,
                    fluid_coef: pg.fluid_coef,
                });
            }
            if let Some(kids) = child_joints.get("world") {
                for &joint in kids {
                    roots.push(build_urdf_node(
                        joint.child.as_str(),
                        Some(joint),
                        true,
                        &link_map,
                        &child_joints,
                        doc,
                        ifg,
                        options,
                        &mut receipt,
                    )?);
                }
            }
        } else {
            roots.push(build_urdf_node(
                root_name.as_str(),
                None,
                true,
                &link_map,
                &child_joints,
                doc,
                ifg,
                options,
                &mut receipt,
            )?);
        }
    }

    if roots.is_empty() {
        return Err(ImportError::EmptyModel);
    }

    if fuse_static {
        for root in &mut roots {
            weld_fixed_children_recursive(root, &options.keep_links)?;
        }
    }

    let mut state = EmitState {
        links: Vec::new(),
        link_index_by_name: BTreeMap::new(),
        welded_frame_map: BTreeMap::new(),
        joint_link_by_name: BTreeMap::new(),
        joint_ref_by_name: BTreeMap::new(),
        joint_names_by_link: Vec::new(),
        joint_constraint_params: Vec::new(),
        geoms: world_geoms,
        sites: Vec::new(),
        cameras: Vec::new(),
        lights: Vec::new(),
        carrier_mass_kg: 0.0,
        carrier_inertia,
    };

    for root in roots {
        emit_node_recursive(root, None, &mut state, &mut receipt)?;
    }

    let model = ArticulatedModel::new(state.links)?;

    // Lower URDF <mimic> declarations -> EqualityConstraint::JointPoly.
    let mut eq_constraints = Vec::new();
    for j in &doc.joints {
        let Some(ref mimic) = j.mimic else {
            continue;
        };
        let Some(&link_a) = state.joint_link_by_name.get(&j.name) else {
            return Err(ImportError::UnsupportedMimicJoint {
                follower: j.name.clone(),
                driver: mimic.joint.clone(),
                reason: "follower joint was welded or omitted",
            });
        };
        let Some(&link_b) = state.joint_link_by_name.get(&mimic.joint) else {
            return Err(ImportError::UnsupportedMimicJoint {
                follower: j.name.clone(),
                driver: mimic.joint.clone(),
                reason: "driver joint was welded or omitted",
            });
        };
        if !model.links()[link_a].joint().is_scalar()
            || !model.links()[link_b].joint().is_scalar()
            || j.joint_type == UrdfJointType::Planar
        {
            return Err(ImportError::UnsupportedMimicJoint {
                follower: j.name.clone(),
                driver: mimic.joint.clone(),
                reason: "mimic requires 1-DoF revolute, continuous, or prismatic joints",
            });
        }
        eq_constraints.push(EqualityConstraint::JointPoly {
            link_a,
            link_b: Some(link_b),
            coeffs: [mimic.offset, mimic.multiplier, 0.0, 0.0, 0.0],
            ref0: 0.0,
            ref1: 0.0,
        });
    }
    let active = vec![true; eq_constraints.len()];
    let default_eq_param = LoweredEqualityParams {
        compliance: solref_to_compliance("urdf.mimic", MjcfSolRef::default())?,
        impedance: default_impedance(),
    };
    let equality_params = vec![default_eq_param; eq_constraints.len()];
    let equalities =
        EqualitySet::with_active(eq_constraints, active, options.max_equality_rows)?;

    let total_mass: f64 = model.links().iter().map(|l| l.inertia().mass()).sum();
    receipt.total_mass_kg = Some(total_mass);

    Ok(ImportedRobotModel {
        model,
        link_index_by_name: state.link_index_by_name,
        welded_frame_map: state.welded_frame_map,
        joint_link_by_name: state.joint_link_by_name,
        joint_names_by_link: state.joint_names_by_link,
        joint_constraint_params: state.joint_constraint_params,
        equalities,
        equality_params,
        tendon_equalities: Vec::new(),
        flex_equalities: Vec::new(),
        contact_pairs: Vec::new(),
        contact_excludes: Vec::new(),
        geoms: state.geoms,
        sites: state.sites,
        cameras: state.cameras,
        lights: state.lights,
        materials: BTreeMap::new(),
        textures: BTreeMap::new(),
        skins: Vec::new(),
        mocap_bodies: Vec::new(),
        mocap_equality_bindings: Vec::new(),
        actuators: Vec::new(),
        sensors: Vec::new(),
        tendons: Vec::new(),
        keyframes: Vec::new(),
        custom: fs_io::mjcf::MjcfCustom::default(),
        plugin_instances: Vec::new(),
        meshes: options.meshes.clone(),
        aligned_free_body_iframes: BTreeMap::new(),
        option: MjcfOption::default(),
        carrier_mass_kg: state.carrier_mass_kg,
        receipt,
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_urdf_node(
    link_name: &str,
    incoming_joint: Option<&UrdfJoint>,
    is_root: bool,
    link_map: &BTreeMap<&str, &fs_io::urdf::UrdfLink>,
    child_joints: &BTreeMap<&str, Vec<&UrdfJoint>>,
    doc: &UrdfDocument,
    ifg: InertiaFromGeom,
    options: &RobotImportOptions,
    receipt: &mut RobotImportReceipt,
) -> Result<PendingNode, ImportError> {
    let link = link_map[link_name];
    let mut geoms = Vec::with_capacity(link.visuals.len() + link.collisions.len());
    for ug in link.visuals.iter().chain(link.collisions.iter()) {
        geoms.push(lower_urdf_geom(ug, doc, options)?);
    }

    let is_fixed_child = incoming_joint.is_some_and(|j| j.joint_type == UrdfJointType::Fixed);
    let explicit_defined = link
        .inertial
        .filter(|ine| ine.mass_kg > 0.0 && !ine.is_all_zero_inertia);

    let inertia = match ifg {
        InertiaFromGeom::True => infer_inertia_from_geoms(
            &link.name,
            &geoms,
            None,
            &BTreeMap::new(),
            false,
            options,
            receipt,
        )?,
        InertiaFromGeom::Auto => {
            if let Some(ine) = explicit_defined {
                Some(admit_urdf_inertial(&link.name, ine, options, receipt)?)
            } else if let Some(ine) = link.inertial {
                // Mass > 0 with all-zero inertia or mass == 0: try collision geoms if present.
                let inferred = infer_inertia_from_geoms(
                    &link.name,
                    &geoms,
                    None,
                    &BTreeMap::new(),
                    false,
                    options,
                    receipt,
                )?;
                if inferred.is_some() {
                    inferred
                } else if ine.mass_kg == 0.0 && is_fixed_child {
                    None
                } else if ine.mass_kg > 0.0 {
                    // All-zero inertia with no collision geoms -> fail closed via admit_urdf_inertial!
                    Some(admit_urdf_inertial(&link.name, ine, options, receipt)?)
                } else {
                    None
                }
            } else {
                infer_inertia_from_geoms(
                    &link.name,
                    &geoms,
                    None,
                    &BTreeMap::new(),
                    false,
                    options,
                    receipt,
                )?
            }
        }
        InertiaFromGeom::False => match link.inertial {
            Some(ine) if ine.mass_kg > 0.0 => {
                Some(admit_urdf_inertial(&link.name, ine, options, receipt)?)
            }
            Some(_) | None if is_fixed_child => None,
            Some(ine) => {
                return Err(ImportError::InvalidMass {
                    link: link.name.clone(),
                    mass_kg: ine.mass_kg,
                });
            }
            None => {
                return Err(ImportError::MissingInertial {
                    link: link.name.clone(),
                });
            }
        },
    };

    let (parent_from_self, joint_spec) = match incoming_joint {
        None => {
            let spec = if is_root && options.floating_root {
                PendingJointSpec::Single {
                    name: Some(format!("{link_name}_free_joint")),
                    model: JointModel::FREE,
                    reference: 0.0,
                    constraint_params: LoweredJointConstraintParams::default(),
                }
            } else {
                PendingJointSpec::Fixed { name: None }
            };
            (Se3::identity(), spec)
        }
        Some(j) => {
            let pose = urdf_origin_to_se3(j.origin)?;
            let spec = lower_urdf_joint(j, options)?;
            (pose, spec)
        }
    };

    let mut children = Vec::new();
    if let Some(kids) = child_joints.get(link_name) {
        for &kj in kids {
            children.push(build_urdf_node(
                kj.child.as_str(),
                Some(kj),
                false,
                link_map,
                child_joints,
                doc,
                ifg,
                options,
                receipt,
            )?);
        }
    }

    Ok(PendingNode {
        name: link.name.clone(),
        parent_from_self,
        joint: joint_spec,
        gravcomp: 0.0,
        inertia,
        own_inertia: inertia,
        geoms,
        sites: Vec::new(),
        cameras: Vec::new(),
        lights: Vec::new(),
        children,
        welded_descendants: Vec::new(),
    })
}

fn lower_urdf_joint(
    j: &UrdfJoint,
    options: &RobotImportOptions,
) -> Result<PendingJointSpec, ImportError> {
    let axis = Vec3::new(j.axis[0], j.axis[1], j.axis[2]);
    let limits = urdf_joint_limits(j, options)?;
    let apply_dyn = |mut jm: JointModel| -> Result<JointModel, ImportError> {
        if j.dynamics.damping > 0.0 {
            jm = jm.with_damping(j.dynamics.damping)?;
        }
        if j.dynamics.friction > 0.0 {
            jm = jm.with_frictionloss(j.dynamics.friction)?;
        }
        if options.unilateral_joint_limits && jm.limits().is_some() {
            jm = jm.with_limit_policy(JointLimitPolicy::unilateral(0.0, 0.0, 0.0)?)?;
        }
        Ok(jm)
    };
    let spec = match j.joint_type {
        UrdfJointType::Fixed => PendingJointSpec::Fixed {
            name: Some(j.name.clone()),
        },
        UrdfJointType::Revolute => PendingJointSpec::Single {
            name: Some(j.name.clone()),
            model: apply_dyn(JointModel::revolute(axis, limits)?)?,
            reference: 0.0,
            constraint_params: LoweredJointConstraintParams::default(),
        },
        UrdfJointType::Continuous => PendingJointSpec::Single {
            name: Some(j.name.clone()),
            model: apply_dyn(JointModel::revolute(axis, None)?)?,
            reference: 0.0,
            constraint_params: LoweredJointConstraintParams::default(),
        },
        UrdfJointType::Prismatic => PendingJointSpec::Single {
            name: Some(j.name.clone()),
            model: apply_dyn(JointModel::prismatic(axis, limits)?)?,
            reference: 0.0,
            constraint_params: LoweredJointConstraintParams::default(),
        },
        UrdfJointType::Floating => PendingJointSpec::Single {
            name: Some(j.name.clone()),
            model: apply_dyn(JointModel::FREE)?,
            reference: 0.0,
            constraint_params: LoweredJointConstraintParams::default(),
        },
        UrdfJointType::Spherical => {
            let mut jm = JointModel::BALL;
            if let Some(lim) = limits {
                let cone = lim.lower().abs().max(lim.upper().abs());
                jm = jm.with_ball_cone_limit(cone)?;
            }
            PendingJointSpec::Single {
                name: Some(j.name.clone()),
                model: apply_dyn(jm)?,
                reference: 0.0,
                constraint_params: LoweredJointConstraintParams::default(),
            }
        }
        UrdfJointType::Planar => PendingJointSpec::Planar {
            name: Some(j.name.clone()),
            limits: [limits, limits, None],
        },
    };
    Ok(spec)
}

fn urdf_joint_limits(
    j: &UrdfJoint,
    options: &RobotImportOptions,
) -> Result<Option<JointLimits>, ImportError> {
    let Some(lim) = j.limit else {
        return Ok(None);
    };
    let (Some(lo), Some(hi)) = (lim.lower, lim.upper) else {
        return Ok(None);
    };
    let vel = lim
        .velocity
        .filter(|&v| v > 0.0)
        .unwrap_or(options.default_velocity_limit);
    let eff = lim
        .effort
        .filter(|&e| e > 0.0)
        .unwrap_or(options.default_effort_limit);
    Ok(Some(JointLimits::new(lo, hi, vel, eff)?))
}

fn lower_urdf_geom(
    ug: &UrdfGeom,
    doc: &UrdfDocument,
    options: &RobotImportOptions,
) -> Result<PendingGeom, ImportError> {
    let shape = match &ug.geometry {
        UrdfGeometry::Box { half_size_m, .. } => LoweredShape::Box {
            half_extents_m: *half_size_m,
        },
        UrdfGeometry::Cylinder {
            radius_m,
            half_length_m,
            ..
        } => LoweredShape::Cylinder {
            radius_m: *radius_m,
            half_length_m: *half_length_m,
        },
        UrdfGeometry::Capsule {
            radius_m,
            half_length_m,
            ..
        } => LoweredShape::Capsule {
            radius_m: *radius_m,
            half_length_m: *half_length_m,
        },
        UrdfGeometry::Sphere { radius_m } => LoweredShape::Sphere {
            radius_m: *radius_m,
        },
        UrdfGeometry::Mesh {
            mesh_id,
            raw_filename,
            scale,
            ..
        } => {
            let name = doc
                .meshes
                .get(*mesh_id)
                .map_or_else(|| raw_filename.clone(), |m| m.name.clone());
            LoweredShape::Mesh {
                name,
                scale: *scale,
                inertia_mode: options.mesh_inertia_mode,
            }
        }
    };
    let is_visual = ug.role == UrdfGeomRole::Visual;
    let density = ug.density_kg_m3.unwrap_or(options.default_density_kg_m3);
    Ok(PendingGeom {
        name: ug.name.clone(),
        pose: urdf_origin_to_se3(ug.origin)?,
        shape,
        is_visual,
        contype: ug.contype,
        conaffinity: ug.conaffinity,
        condim: 3,
        friction: ContactFriction::from_si([1.0, 1.0, 0.005, 0.0001, 0.0001]),
        compliance: solref_to_compliance("urdf.geom", MjcfSolRef::default())?,
        impedance: default_impedance(),
        margin_m: 0.0,
        gap_m: 0.0,
        adhesion_n: 0.0,
        solmix: 1.0,
        priority: 0,
        group: 0,
        material: None,
        rgba: ug.rgba,
        surface_vel: [0.0; 6],
        fluid_shape_ellipsoid: false,
        fluid_coef: [0.5, 0.25, 1.5, 1.0, 1.0],
        explicit_mass: None,
        density,
        shell_inertia: false,
        mesh_refpos: [0.0, 0.0, 0.0],
        mesh_refquat: [1.0, 0.0, 0.0, 0.0],
        mesh_max_hull_vert: None,
    })
}

fn admit_urdf_inertial(
    link_name: &str,
    ine: fs_io::urdf::UrdfInertial,
    options: &RobotImportOptions,
    receipt: &mut RobotImportReceipt,
) -> Result<SpatialInertia, ImportError> {
    let [ixx, ixy, ixz, iyy, iyz, izz] = ine.inertia_upper;
    let local_i = Mat3 {
        m: [ixx, ixy, ixz, ixy, iyy, iyz, ixz, iyz, izz],
    };
    let r = urdf_origin_to_se3(ine.origin)?.rotation().matrix();
    let rotated = symmetrize_mat3(r.compose(local_i).compose(r.transpose()));
    let com = Vec3::new(ine.origin.xyz[0], ine.origin.xyz[1], ine.origin.xyz[2]);
    admit_or_repair_inertia(link_name, ine.mass_kg, com, rotated, options.inertia_repair, receipt)
}

// ---------------------------------------------------------------------------
// MJCF lowering
// ---------------------------------------------------------------------------

/// Lower a quarantined [`MjcfDocument`] into an [`ImportedRobotModel`].
#[allow(clippy::too_many_lines)]
pub fn lower_mjcf(
    doc: &MjcfDocument,
    options: &RobotImportOptions,
) -> Result<ImportedRobotModel, ImportError> {
    // Resolve any `<attach model="..."/>` directives up front (fail-closed, zero silent drops — `N6`).
    let resolved_owned;
    let doc = if doc_has_attaches(doc) {
        let mut expanded = doc.clone();
        resolve_mjcf_attaches_recursive(&mut expanded, &options.attached_models, 0)?;
        resolved_owned = expanded;
        &resolved_owned
    } else {
        doc
    };
    let carrier_inertia = validate_options(options)?;
    let fuse_static = options.fuse_static.unwrap_or(doc.compiler.fuse_static);
    let ifg = options
        .inertia_from_geom
        .unwrap_or(doc.compiler.inertia_from_geom);
    let mut receipt = doc.receipt.clone();
    receipt.welded_links.clear();
    receipt.inferred_inertias.clear();
    receipt.repaired_inertias.clear();
    receipt.welded_mass_kg = 0.0;

    // Collect reflected actuator armatures per joint name (`armature * gear[0]^2`).
    let mut actuator_armature_by_joint: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();
    for act in &doc.actuators {
        if act.armature > 0.0 {
            match &act.target {
                MjcfActuatorTarget::Joint(j) | MjcfActuatorTarget::JointInParent(j) => {
                    actuator_armature_by_joint
                        .entry(j.as_str())
                        .or_default()
                        .push((act.armature, act.gear[0]));
                }
                _ => {}
            }
        }
    }

    // Collect inline mesh payloads + asset lookup (and transformed mesh catalog for `<sensor><tactile>`).
    let mut inline_meshes: BTreeMap<String, TriangleMeshData> = BTreeMap::new();
    let mut transformed_meshes: BTreeMap<String, TriangleMeshData> = options.meshes.clone();
    let mut mesh_asset_map: BTreeMap<&str, &fs_io::mjcf::MjcfMeshAsset> = BTreeMap::new();
    for m in &doc.assets.meshes {
        mesh_asset_map.insert(m.name.as_str(), m);
        let generated = if m.vertices.is_empty()
            && let Some(ref builtin) = m.builtin
        {
            Some(generate_builtin_mesh(builtin, &m.params)?)
        } else {
            None
        };
        if !m.vertices.is_empty() && !m.faces.is_empty() {
            inline_meshes.insert(
                m.name.clone(),
                TriangleMeshData {
                    vertices: m.vertices.clone(),
                    triangles: m.faces.clone(),
                },
            );
        } else if let Some((ref gv, ref gf)) = generated {
            inline_meshes.insert(
                m.name.clone(),
                TriangleMeshData {
                    vertices: gv.clone(),
                    triangles: gf.clone(),
                },
            );
        }
        let raw_mesh = if !m.vertices.is_empty() {
            Some((m.vertices.as_slice(), m.faces.as_slice()))
        } else if let Some((ref gv, ref gf)) = generated {
            Some((gv.as_slice(), gf.as_slice()))
        } else {
            options
                .meshes
                .get(&m.name)
                .or_else(|| m.file.as_ref().and_then(|f| options.meshes.get(f)))
                .map(|tm| (tm.vertices.as_slice(), tm.triangles.as_slice()))
        };
        if let Some((raw_verts, raw_tris)) = raw_mesh {
            let xform = mjcf_mesh_transform(m);
            let verts = transform_mjcf_mesh_vertices(raw_verts, &xform)?;
            let flip_winding = xform.scale[0] * xform.scale[1] * xform.scale[2] < 0.0;
            let triangles = if flip_winding {
                raw_tris.iter().map(|&[a, b, c]| [a, c, b]).collect()
            } else {
                raw_tris.to_vec()
            };
            transformed_meshes.insert(
                m.name.clone(),
                TriangleMeshData {
                    vertices: verts,
                    triangles,
                },
            );
        }
    }

    let mut keep_links = options.keep_links.clone();
    if options.preserve_equality_links {
        for eq in &doc.equalities {
            match &eq.kind {
                MjcfEqualityKind::Connect { body1, body2, .. }
                | MjcfEqualityKind::Weld { body1, body2, .. } => {
                    if let Some(b) = body1 {
                        keep_links.insert(b.clone());
                    }
                    if let Some(b) = body2 {
                        keep_links.insert(b.clone());
                    }
                }
                _ => {}
            }
        }
    }

    let plugin_map: BTreeMap<&str, &fs_io::mjcf::MjcfPluginInstance> = doc
        .plugin_instances
        .iter()
        .map(|inst| (inst.name.as_str(), inst))
        .collect();

    let mut world_geoms = Vec::with_capacity(doc.world_geoms.len());
    for g in &doc.world_geoms {
        let pg = lower_mjcf_geom(g, &mesh_asset_map, &plugin_map, options)?;
        world_geoms.push(LoweredGeom {
            name: pg.name,
            link_index: None,
            mocap_body: None,
            link_name: "world".to_string(),
            pose_in_link: pg.pose,
            shape: pg.shape,
            is_visual: pg.is_visual,
            contype: pg.contype,
            conaffinity: pg.conaffinity,
            condim: pg.condim,
            friction: pg.friction,
            compliance: pg.compliance,
            impedance: pg.impedance,
            margin_m: pg.margin_m,
            gap_m: pg.gap_m,
            adhesion_n: pg.adhesion_n,
            solmix: pg.solmix,
            priority: pg.priority,
            group: pg.group,
            material: pg.material,
            rgba: pg.rgba,
            surface_vel: pg.surface_vel,
            fluid_shape_ellipsoid: pg.fluid_shape_ellipsoid,
            fluid_coef: pg.fluid_coef,
        });
    }
    let mut world_sites = Vec::with_capacity(doc.world_sites.len());
    for s in &doc.world_sites {
        world_sites.push(LoweredSite {
            name: s.name.clone(),
            link_index: None,
            mocap_body: None,
            link_name: "world".to_string(),
            pose_in_link: mjcf_pose_to_se3(s.pose)?,
            site_type: s.site_type,
            size: s.size,
            group: s.group,
            mesh: s.mesh.clone(),
        });
    }
    let mut world_cameras = Vec::with_capacity(doc.world_cameras.len());
    for c in &doc.world_cameras {
        world_cameras.push(LoweredCamera {
            name: c.name.clone(),
            link_index: None,
            mocap_body: None,
            link_name: "world".to_string(),
            pose_in_link: mjcf_pose_to_se3(c.pose)?,
            fovy_rad: c.fovy_rad,
            ipd_m: c.ipd_m,
            orthographic: c.orthographic,
            projection: c.projection,
            distortion: c.distortion,
            output: c.output.clone(),
            resolution: c.resolution,
            sensor_size: c.sensor_size,
            focal: c.focal,
            focal_pixel: c.focal_pixel,
            principal: c.principal,
            principal_pixel: c.principal_pixel,
            mode: c.mode.clone(),
            target: c.target.clone(),
        });
    }
    let mut world_lights = Vec::with_capacity(doc.world_lights.len());
    for l in &doc.world_lights {
        world_lights.push(LoweredLight {
            name: l.name.clone(),
            link_index: None,
            mocap_body: None,
            link_name: "world".to_string(),
            pos_in_link: l.pos,
            dir_in_link: l.dir,
            mode: l.mode.clone(),
            target: l.target.clone(),
            light_type: l.light_type,
            active: l.active,
            castshadow: l.castshadow,
            diffuse: l.diffuse,
            ambient: l.ambient,
            specular: l.specular,
            attenuation: l.attenuation,
            cutoff_deg: l.cutoff_deg,
            exponent: l.exponent,
            intensity: l.intensity,
            bulbradius: l.bulbradius,
            range: l.range,
        });
    }

    let mut effective_options = options.clone();
    if doc
        .option
        .flags
        .get("limit")
        .is_some_and(|f| f.eq_ignore_ascii_case("disable"))
        || doc
            .option
            .flags
            .get("constraint")
            .is_some_and(|f| f.eq_ignore_ascii_case("disable"))
    {
        // Under `<flag limit="disable"/>` or `<flag constraint="disable"/>`, joints must
        // not carry HardReject FK range checks so the runtime solver can freely integrate
        // past declared joint bounds.
        effective_options.unilateral_joint_limits = true;
    }

    let mut mocap_bodies: Vec<LoweredMocapBody> = Vec::new();
    let mut mocap_map: BTreeMap<&str, (usize, Se3)> = BTreeMap::new();
    let mut roots = Vec::with_capacity(doc.bodies.len());
    let mut aligned_free_body_iframes: BTreeMap<String, Se3> = BTreeMap::new();
    for body in &doc.bodies {
        if body.mocap {
            if body.name == "world" {
                return Err(aux_err(
                    "mocap",
                    &body.name,
                    "mocap body cannot be named 'world'",
                ));
            }
            let initial_pose = mjcf_pose_to_se3(body.pose)?;
            let mid = mocap_bodies.len();
            mocap_bodies.push(LoweredMocapBody {
                name: body.name.clone(),
                initial_pose,
            });
            collect_mjcf_mocap_subtree(
                body,
                mid,
                Se3::identity(),
                true,
                &mesh_asset_map,
                &plugin_map,
                &effective_options,
                &mut mocap_map,
                &mut world_geoms,
                &mut world_sites,
                &mut world_cameras,
                &mut world_lights,
            )?;
        } else {
            roots.push(build_mjcf_node(
                body,
                true,
                ifg,
                doc.compiler.inertia_group_range,
                doc.compiler.align_free,
                &mut aligned_free_body_iframes,
                &mesh_asset_map,
                &plugin_map,
                &inline_meshes,
                &actuator_armature_by_joint,
                &effective_options,
                &mut receipt,
            )?);
        }
    }

    if roots.is_empty() {
        return Err(ImportError::EmptyModel);
    }

    if fuse_static {
        for root in &mut roots {
            weld_fixed_children_recursive(root, &keep_links)?;
        }
    }

    let mut state = EmitState {
        links: Vec::new(),
        link_index_by_name: BTreeMap::new(),
        welded_frame_map: BTreeMap::new(),
        joint_link_by_name: BTreeMap::new(),
        joint_ref_by_name: BTreeMap::new(),
        joint_names_by_link: Vec::new(),
        joint_constraint_params: Vec::new(),
        geoms: world_geoms,
        sites: world_sites,
        cameras: world_cameras,
        lights: world_lights,
        carrier_mass_kg: 0.0,
        carrier_inertia,
    };

    for root in roots {
        emit_node_recursive(root, None, &mut state, &mut receipt)?;
    }

    // Enforce `<compiler boundmass="..." boundinertia="..." settotalmass="..."/>` (`N6`).
    apply_compiler_mass_inertia_overrides(
        &mut state.links,
        doc.compiler.bound_mass,
        doc.compiler.bound_inertia,
        doc.compiler.set_total_mass,
        &mut receipt,
    )?;

    for &mocap_name in mocap_map.keys() {
        if state.link_index_by_name.contains_key(mocap_name)
            || state.welded_frame_map.contains_key(mocap_name)
        {
            return Err(aux_err(
                "mocap",
                mocap_name,
                "mocap body name collides with articulated body",
            ));
        }
    }

    let model = ArticulatedModel::new(state.links)?;

    #[derive(Debug, Clone, Copy)]
    enum ResolvedAnchor {
        World(Se3),
        Link(usize, Se3),
        Mocap(usize, Se3),
    }
    impl ResolvedAnchor {
        const fn frame(self) -> Se3 {
            match self {
                Self::World(f) | Self::Link(_, f) | Self::Mocap(_, f) => f,
            }
        }
    }

    // Build site & geom lookup maps (post-fusestatic) for equality lowering.
    let mut site_map: BTreeMap<&str, ResolvedAnchor> = BTreeMap::new();
    for s in &state.sites {
        if let Some(ref sn) = s.name {
            let anchor = match (s.link_index, s.mocap_body) {
                (Some(li), _) => ResolvedAnchor::Link(li, s.pose_in_link),
                (None, Some(mid)) => ResolvedAnchor::Mocap(mid, s.pose_in_link),
                (None, None) => ResolvedAnchor::World(s.pose_in_link),
            };
            site_map.insert(sn.as_str(), anchor);
        }
    }
    let mut geom_map: BTreeMap<&str, ResolvedAnchor> = BTreeMap::new();
    for g in &state.geoms {
        if let Some(ref gn) = g.name {
            let anchor = match (g.link_index, g.mocap_body) {
                (Some(li), _) => ResolvedAnchor::Link(li, g.pose_in_link),
                (None, Some(mid)) => ResolvedAnchor::Mocap(mid, g.pose_in_link),
                (None, None) => ResolvedAnchor::World(g.pose_in_link),
            };
            geom_map.insert(gn.as_str(), anchor);
        }
    }

    let resolve_body = |bname: &str| -> Result<ResolvedAnchor, ImportError> {
        if bname == "world" {
            return Ok(ResolvedAnchor::World(Se3::identity()));
        }
        if let Some(&idx) = state.link_index_by_name.get(bname) {
            return Ok(ResolvedAnchor::Link(idx, Se3::identity()));
        }
        if let Some(&(idx, frame)) = state.welded_frame_map.get(bname) {
            return Ok(ResolvedAnchor::Link(idx, frame));
        }
        if let Some(&(mid, frame)) = mocap_map.get(bname) {
            return Ok(ResolvedAnchor::Mocap(mid, frame));
        }
        Err(ImportError::UnknownReference {
            context: "body",
            name: bname.to_string(),
        })
    };

    // Compute reference FK at admissible neutral qpos0 once for MuJoCo-exact
    // default `<connect>`, `<weld>`, and `<distance>` anchor/relpose initialization.
    let fk0_poses: Vec<Se3> = if doc.equalities.is_empty() {
        Vec::new()
    } else {
        let mut q0 = model.neutral_qpos();
        for (li, link) in model.links().iter().enumerate() {
            if link.joint().is_scalar()
                && let (Some(qa), Some(lim)) = (model.qpos_adr(li), link.joint().limits())
            {
                q0[qa] = q0[qa].clamp(lim.lower(), lim.upper());
            }
        }
        let v0 = vec![0.0_f64; model.dof_count()];
        let mut art_ws = ArticulatedWorkspace::new(&model);
        let fk0 = forward_kinematics_into(
            &model,
            BaseState::stationary(Se3::identity()),
            &q0,
            &v0,
            &mut art_ws,
        )?;
        fk0.world_from_link.to_vec()
    };
    let owner_world_pose_0 = |ep: ResolvedAnchor| -> Se3 {
        match ep {
            ResolvedAnchor::World(_) => Se3::identity(),
            ResolvedAnchor::Link(idx, _) => fk0_poses[idx],
            ResolvedAnchor::Mocap(mid, _) => mocap_bodies[mid].initial_pose,
        }
    };
    let anchor_world_pose_0 = |ep: ResolvedAnchor| -> Result<Se3, ImportError> {
        owner_world_pose_0(ep)
            .compose(ep.frame())
            .map_err(ImportError::Geometry)
    };

    let mut eq_constraints = Vec::new();
    let mut eq_active = Vec::new();
    let mut eq_params = Vec::new();
    let mut mocap_equality_bindings: Vec<LoweredMocapEqualityBinding> = Vec::new();
    let mut tendon_equalities = Vec::new();
    let mut flex_equalities = Vec::new();
    let mut tendon_eq_params = Vec::new();
    let mut tendon_eq_positions = Vec::new();

    for eq in &doc.equalities {
        let eq_ctx = eq.name.as_deref().unwrap_or("equality");
        let lowered_eq_param = LoweredEqualityParams {
            compliance: solref_to_compliance(eq_ctx, eq.solref)?,
            impedance: solimp_to_impedance(eq.solimp),
        };
        let final_eq_idx = eq_constraints.len() + tendon_eq_positions.len();
        match &eq.kind {
            MjcfEqualityKind::Connect {
                body1,
                body2,
                site1,
                site2,
                anchor,
            } => {
                let (ep1, p1_local, ep2, p2_local) = if let Some(s1) = site1 {
                    let &ep1 = site_map.get(s1.as_str()).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "site",
                            name: s1.clone(),
                        }
                    })?;
                    let ep2 = if let Some(s2) = site2 {
                        *site_map.get(s2.as_str()).ok_or_else(|| {
                            ImportError::UnknownReference {
                                context: "site",
                                name: s2.clone(),
                            }
                        })?
                    } else {
                        ResolvedAnchor::World(anchor_world_pose_0(ep1)?)
                    };
                    (ep1, ep1.frame().translation(), ep2, ep2.frame().translation())
                } else {
                    let b1 = body1.as_deref().unwrap_or("world");
                    let ep1 = resolve_body(b1)?;
                    let ep2 = if let Some(b2) = body2 {
                        resolve_body(b2)?
                    } else {
                        ResolvedAnchor::World(Se3::identity())
                    };
                    let a_raw = anchor.unwrap_or([0.0, 0.0, 0.0]);
                    let p1 = ep1
                        .frame()
                        .transform_point(Vec3::new(a_raw[0], a_raw[1], a_raw[2]))?;
                    let p_w = owner_world_pose_0(ep1).transform_point(p1)?;
                    let p2 = owner_world_pose_0(ep2).inverse()?.transform_point(p_w)?;
                    (ep1, p1, ep2, p2)
                };
                let (link_a, anchor_a, link_b, anchor_b) = match (ep1, ep2) {
                    (ResolvedAnchor::Link(la, _), ResolvedAnchor::Link(lb, _)) => {
                        (la, p1_local, Some(lb), p2_local)
                    }
                    (ResolvedAnchor::Link(la, _), ResolvedAnchor::World(_)) => {
                        (la, p1_local, None, p2_local)
                    }
                    (ResolvedAnchor::World(_), ResolvedAnchor::Link(lb, _)) => {
                        (lb, p2_local, None, p1_local)
                    }
                    (ResolvedAnchor::Link(la, _), ResolvedAnchor::Mocap(mid, _)) => {
                        let ab_w = mocap_bodies[mid].initial_pose.transform_point(p2_local)?;
                        mocap_equality_bindings.push(LoweredMocapEqualityBinding {
                            equality_index: final_eq_idx,
                            mocap_index: mid,
                            local_anchor: p2_local,
                            local_rel_rot: None,
                        });
                        (la, p1_local, None, ab_w)
                    }
                    (ResolvedAnchor::Mocap(mid, _), ResolvedAnchor::Link(lb, _)) => {
                        let ab_w = mocap_bodies[mid].initial_pose.transform_point(p1_local)?;
                        mocap_equality_bindings.push(LoweredMocapEqualityBinding {
                            equality_index: final_eq_idx,
                            mocap_index: mid,
                            local_anchor: p1_local,
                            local_rel_rot: None,
                        });
                        (lb, p2_local, None, ab_w)
                    }
                    _ => {
                        return Err(ImportError::UnknownReference {
                            context: "non-world body1",
                            name: "world".to_string(),
                        });
                    }
                };
                eq_constraints.push(EqualityConstraint::Connect {
                    link_a,
                    anchor_a,
                    link_b,
                    anchor_b,
                });
                eq_active.push(eq.active);
                eq_params.push(lowered_eq_param);
            }
            MjcfEqualityKind::Weld {
                body1,
                body2,
                site1,
                site2,
                anchor,
                relpose,
                torquescale,
            } => {
                let (ep1, p1_local, ep2, p2_local, r12) = if let Some(s1) = site1 {
                    let &ep1 = site_map.get(s1.as_str()).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "site",
                            name: s1.clone(),
                        }
                    })?;
                    let ep2 = if let Some(s2) = site2 {
                        *site_map.get(s2.as_str()).ok_or_else(|| {
                            ImportError::UnknownReference {
                                context: "site",
                                name: s2.clone(),
                            }
                        })?
                    } else {
                        ResolvedAnchor::World(anchor_world_pose_0(ep1)?)
                    };
                    let rr = ep1
                        .frame()
                        .rotation()
                        .compose(ep2.frame().rotation().inverse())?;
                    (
                        ep1,
                        ep1.frame().translation(),
                        ep2,
                        ep2.frame().translation(),
                        rr,
                    )
                } else {
                    let b1 = body1.as_deref().unwrap_or("world");
                    let ep1 = resolve_body(b1)?;
                    let ep2 = if let Some(b2) = body2 {
                        resolve_body(b2)?
                    } else {
                        ResolvedAnchor::World(Se3::identity())
                    };
                    let a_raw = anchor.unwrap_or([0.0, 0.0, 0.0]);
                    let p2 = ep2
                        .frame()
                        .transform_point(Vec3::new(a_raw[0], a_raw[1], a_raw[2]))?;
                    let explicit_rel = relpose.filter(|rp| {
                        rp[3] != 0.0 || rp[4] != 0.0 || rp[5] != 0.0 || rp[6] != 0.0
                    });
                    if let Some(rp) = explicit_rel {
                        let p1 = ep1
                            .frame()
                            .transform_point(Vec3::new(rp[0], rp[1], rp[2]))?;
                        let q_rel = So3::try_from_quat(Quat {
                            w: rp[3],
                            x: rp[4],
                            y: rp[5],
                            z: rp[6],
                        })?;
                        let rr = ep1
                            .frame()
                            .rotation()
                            .compose(q_rel)?
                            .compose(ep2.frame().rotation().inverse())?;
                        (ep1, p1, ep2, p2, rr)
                    } else {
                        let t10 = owner_world_pose_0(ep1);
                        let t20 = owner_world_pose_0(ep2);
                        let p_w = t20.transform_point(p2)?;
                        let p1 = t10.inverse()?.transform_point(p_w)?;
                        let rr = t10.rotation().inverse().compose(t20.rotation())?;
                        (ep1, p1, ep2, p2, rr)
                    }
                };
                let (link_a, anchor_a, link_b, anchor_b, rel_rot) = match (ep1, ep2) {
                    (ResolvedAnchor::Link(la, _), ResolvedAnchor::Link(lb, _)) => {
                        (la, p1_local, Some(lb), p2_local, r12)
                    }
                    (ResolvedAnchor::Link(la, _), ResolvedAnchor::World(_)) => {
                        (la, p1_local, None, p2_local, r12)
                    }
                    (ResolvedAnchor::World(_), ResolvedAnchor::Link(lb, _)) => {
                        (lb, p2_local, None, p1_local, r12.inverse())
                    }
                    (ResolvedAnchor::Link(la, _), ResolvedAnchor::Mocap(mid, _)) => {
                        let m0 = mocap_bodies[mid].initial_pose;
                        let ab_w = m0.transform_point(p2_local)?;
                        let rel0 = r12.compose(m0.rotation().inverse())?;
                        mocap_equality_bindings.push(LoweredMocapEqualityBinding {
                            equality_index: final_eq_idx,
                            mocap_index: mid,
                            local_anchor: p2_local,
                            local_rel_rot: Some(r12),
                        });
                        (la, p1_local, None, ab_w, rel0)
                    }
                    (ResolvedAnchor::Mocap(mid, _), ResolvedAnchor::Link(lb, _)) => {
                        let m0 = mocap_bodies[mid].initial_pose;
                        let ab_w = m0.transform_point(p1_local)?;
                        let local_rel = r12.inverse();
                        let rel0 = local_rel.compose(m0.rotation().inverse())?;
                        mocap_equality_bindings.push(LoweredMocapEqualityBinding {
                            equality_index: final_eq_idx,
                            mocap_index: mid,
                            local_anchor: p1_local,
                            local_rel_rot: Some(local_rel),
                        });
                        (lb, p2_local, None, ab_w, rel0)
                    }
                    _ => {
                        return Err(ImportError::UnknownReference {
                            context: "non-world body1",
                            name: "world".to_string(),
                        });
                    }
                };
                eq_constraints.push(EqualityConstraint::Weld {
                    link_a,
                    anchor_a,
                    link_b,
                    anchor_b,
                    relpose: rel_rot,
                    torquescale: *torquescale,
                });
                eq_active.push(eq.active);
                eq_params.push(lowered_eq_param);
            }
            MjcfEqualityKind::Distance {
                geom1,
                geom2,
                distance,
            } => {
                let g1 = geom1.as_deref().ok_or_else(|| ImportError::UnknownReference {
                    context: "distance geom1",
                    name: String::new(),
                })?;
                let &ep1 = geom_map.get(g1).ok_or_else(|| ImportError::UnknownReference {
                    context: "geom",
                    name: g1.to_string(),
                })?;
                let ep2 = match geom2 {
                    Some(g2) => *geom_map.get(g2.as_str()).ok_or_else(|| {
                        ImportError::UnknownReference {
                            context: "geom",
                            name: g2.clone(),
                        }
                    })?,
                    None => ResolvedAnchor::World(Se3::identity()),
                };
                let length = match distance {
                    Some(d) => *d,
                    None => {
                        let p1 = anchor_world_pose_0(ep1)?.translation();
                        let p2 = anchor_world_pose_0(ep2)?.translation();
                        let d = p1 - p2;
                        fs_math::det::sqrt(d.dot(d))
                    }
                };
                let p1_local = ep1.frame().translation();
                let p2_local = ep2.frame().translation();
                let (link_a, anchor_a, link_b, anchor_b) = match (ep1, ep2) {
                    (ResolvedAnchor::Link(la, _), ResolvedAnchor::Link(lb, _)) => {
                        (la, p1_local, Some(lb), p2_local)
                    }
                    (ResolvedAnchor::Link(la, _), ResolvedAnchor::World(_)) => {
                        (la, p1_local, None, p2_local)
                    }
                    (ResolvedAnchor::World(_), ResolvedAnchor::Link(lb, _)) => {
                        (lb, p2_local, None, p1_local)
                    }
                    (ResolvedAnchor::Link(la, _), ResolvedAnchor::Mocap(mid, _)) => {
                        let ab_w = mocap_bodies[mid].initial_pose.transform_point(p2_local)?;
                        mocap_equality_bindings.push(LoweredMocapEqualityBinding {
                            equality_index: final_eq_idx,
                            mocap_index: mid,
                            local_anchor: p2_local,
                            local_rel_rot: None,
                        });
                        (la, p1_local, None, ab_w)
                    }
                    (ResolvedAnchor::Mocap(mid, _), ResolvedAnchor::Link(lb, _)) => {
                        let ab_w = mocap_bodies[mid].initial_pose.transform_point(p1_local)?;
                        mocap_equality_bindings.push(LoweredMocapEqualityBinding {
                            equality_index: final_eq_idx,
                            mocap_index: mid,
                            local_anchor: p1_local,
                            local_rel_rot: None,
                        });
                        (lb, p2_local, None, ab_w)
                    }
                    _ => {
                        return Err(ImportError::UnknownReference {
                            context: "non-world geom1",
                            name: g1.to_string(),
                        });
                    }
                };
                eq_constraints.push(EqualityConstraint::Distance {
                    link_a,
                    anchor_a,
                    link_b,
                    anchor_b,
                    length,
                });
                eq_active.push(eq.active);
                eq_params.push(lowered_eq_param);
            }
            MjcfEqualityKind::Joint {
                joint1,
                joint2,
                polycoef,
            } => {
                let &link_a = state.joint_link_by_name.get(joint1).ok_or_else(|| {
                    ImportError::UnknownReference {
                        context: "joint",
                        name: joint1.clone(),
                    }
                })?;
                let ref0 = state.joint_ref_by_name.get(joint1).copied().unwrap_or(0.0);
                let (link_b, ref1) = match joint2 {
                    Some(j2) => {
                        let &lb = state.joint_link_by_name.get(j2).ok_or_else(|| {
                            ImportError::UnknownReference {
                                context: "joint",
                                name: j2.clone(),
                            }
                        })?;
                        let r1 = state.joint_ref_by_name.get(j2).copied().unwrap_or(0.0);
                        (Some(lb), r1)
                    }
                    None => (None, 0.0),
                };
                eq_constraints.push(EqualityConstraint::JointPoly {
                    link_a,
                    link_b,
                    coeffs: *polycoef,
                    ref0,
                    ref1,
                });
                eq_active.push(eq.active);
                eq_params.push(lowered_eq_param);
            }
            MjcfEqualityKind::Tendon { .. } => {
                tendon_eq_positions.push(eq_constraints.len() + tendon_eq_positions.len());
                tendon_equalities.push(eq.clone());
                tendon_eq_params.push(lowered_eq_param);
            }
            MjcfEqualityKind::Flex { .. } | MjcfEqualityKind::FlexStrain { .. } => {
                flex_equalities.push(eq.clone());
            }
        }
    }
    let (equalities, equality_params, pending_other) = if tendon_equalities.is_empty() {
        (
            EqualitySet::with_active(eq_constraints, eq_active, options.max_equality_rows)?,
            eq_params,
            None,
        )
    } else {
        (
            EqualitySet::with_max_rows(Vec::new(), options.max_equality_rows),
            Vec::new(),
            Some((eq_constraints, eq_active, eq_params)),
        )
    };

    // Lower contact pairs with typed ComplianceParam.
    let mut contact_pairs = Vec::with_capacity(doc.contact_pairs.len());
    for pair in &doc.contact_pairs {
        let ctx_label = pair
            .name
            .as_deref()
            .unwrap_or("contact.pair");
        contact_pairs.push(LoweredContactPair {
            name: pair.name.clone(),
            geom1: pair.geom1.clone(),
            geom2: pair.geom2.clone(),
            condim: pair.condim,
            friction: ContactFriction::from_si(pair.friction),
            compliance: solref_to_compliance(ctx_label, pair.solref)?,
            friction_compliance: pair
                .solref_friction
                .map(|sr| solref_to_compliance(ctx_label, sr))
                .transpose()?,
            impedance: solimp_to_impedance(pair.solimp),
            margin_m: pair.margin,
            gap_m: pair.gap,
            adhesion_n: pair.adhesion,
        });
    }
    let contact_excludes = doc
        .contact_excludes
        .iter()
        .map(|ex| (ex.body1.clone(), ex.body2.clone()))
        .collect();

    let total_mass: f64 = model.links().iter().map(|l| l.inertia().mass()).sum();
    receipt.total_mass_kg = Some(total_mass);

    // Prune any remaining unreferenced visual-only geoms now that inferred body
    // inertias have been baked (`user_model.cc:5600-5645`).
    if doc.compiler.discard_visual {
        let referenced = fs_io::mjcf::referenced_geom_names(doc);
        let before = state.geoms.len();
        state.geoms.retain(|g| {
            !(g.is_visual
                && g.name
                    .as_deref()
                    .is_none_or(|name| !referenced.contains(name)))
        });
        let dropped = before - state.geoms.len();
        receipt.discarded_visual_geoms += dropped;
        receipt.geom_count = receipt.geom_count.saturating_sub(dropped);
    }

    let mut materials = BTreeMap::new();
    for mat in &doc.assets.materials {
        materials.insert(mat.name.clone(), mat.clone());
    }
    let mut textures = BTreeMap::new();
    for tex in &doc.assets.textures {
        textures.insert(tex.name.clone(), tex.clone());
    }

    let mut imported = ImportedRobotModel {
        model,
        link_index_by_name: state.link_index_by_name,
        welded_frame_map: state.welded_frame_map,
        joint_link_by_name: state.joint_link_by_name,
        joint_names_by_link: state.joint_names_by_link,
        joint_constraint_params: state.joint_constraint_params,
        equalities,
        equality_params,
        tendon_equalities,
        flex_equalities,
        contact_pairs,
        contact_excludes,
        geoms: state.geoms,
        sites: state.sites,
        cameras: state.cameras,
        lights: state.lights,
        materials,
        textures,
        skins: doc.skins.clone(),
        mocap_bodies,
        mocap_equality_bindings,
        actuators: doc.actuators.clone(),
        sensors: doc.sensors.clone(),
        tendons: doc.tendons.clone(),
        keyframes: doc.keyframes.clone(),
        custom: doc.custom.clone(),
        plugin_instances: doc.plugin_instances.clone(),
        meshes: transformed_meshes,
        aligned_free_body_iframes,
        option: doc.option.clone(),
        carrier_mass_kg: state.carrier_mass_kg,
        receipt,
    };
    if let Some((other_c, other_a, other_p)) = pending_other {
        let lowered_tendon_eqs = imported.lower_tendon_equalities()?;
        let total = other_c.len() + lowered_tendon_eqs.len();
        let mut merged_c = Vec::with_capacity(total);
        let mut merged_a = Vec::with_capacity(total);
        let mut merged_p = Vec::with_capacity(total);
        let mut other_iter = other_c.into_iter().zip(other_a).zip(other_p);
        let mut tend_iter = lowered_tendon_eqs.into_iter().zip(tendon_eq_params);
        let mut tend_pos_idx = 0usize;
        for out_idx in 0..total {
            if tend_pos_idx < tendon_eq_positions.len()
                && tendon_eq_positions[tend_pos_idx] == out_idx
            {
                let ((c, a), p) = tend_iter.next().expect("lowered tendon equality count");
                merged_c.push(c);
                merged_a.push(a);
                merged_p.push(p);
                tend_pos_idx += 1;
            } else {
                let ((c, a), p) = other_iter.next().expect("non-tendon equality count");
                merged_c.push(c);
                merged_a.push(a);
                merged_p.push(p);
            }
        }
        let merged = EqualitySet::with_active(merged_c, merged_a, options.max_equality_rows)?;
        merged.validate(&imported.model)?;
        imported.equalities = merged;
        imported.equality_params = merged_p;
    }
    Ok(imported)
}

#[allow(clippy::too_many_arguments)]
fn collect_mjcf_mocap_subtree<'a>(
    body: &'a MjcfBody,
    mocap_id: usize,
    mocap_from_self: Se3,
    is_mocap_root: bool,
    mesh_asset_map: &BTreeMap<&str, &fs_io::mjcf::MjcfMeshAsset>,
    plugin_map: &BTreeMap<&str, &fs_io::mjcf::MjcfPluginInstance>,
    options: &RobotImportOptions,
    mocap_map: &mut BTreeMap<&'a str, (usize, Se3)>,
    world_geoms: &mut Vec<LoweredGeom>,
    world_sites: &mut Vec<LoweredSite>,
    world_cameras: &mut Vec<LoweredCamera>,
    world_lights: &mut Vec<LoweredLight>,
) -> Result<(), ImportError> {
    if !is_mocap_root && body.mocap {
        return Err(aux_err(
            "mocap",
            &body.name,
            "nested mocap bodies are not allowed",
        ));
    }
    if !body.joints.is_empty() {
        return Err(aux_err(
            "mocap",
            &body.name,
            "mocap bodies cannot have joints",
        ));
    }
    if mocap_map
        .insert(body.name.as_str(), (mocap_id, mocap_from_self))
        .is_some()
    {
        return Err(aux_err(
            "mocap",
            &body.name,
            "duplicate mocap body name",
        ));
    }
    for g in &body.geoms {
        let pg = lower_mjcf_geom(g, mesh_asset_map, plugin_map, options)?;
        world_geoms.push(LoweredGeom {
            name: pg.name,
            link_index: None,
            mocap_body: Some(mocap_id),
            link_name: body.name.clone(),
            pose_in_link: mocap_from_self.compose(pg.pose)?,
            shape: pg.shape,
            is_visual: pg.is_visual,
            contype: pg.contype,
            conaffinity: pg.conaffinity,
            condim: pg.condim,
            friction: pg.friction,
            compliance: pg.compliance,
            impedance: pg.impedance,
            margin_m: pg.margin_m,
            gap_m: pg.gap_m,
            adhesion_n: pg.adhesion_n,
            solmix: pg.solmix,
            priority: pg.priority,
            group: pg.group,
            material: pg.material,
            rgba: pg.rgba,
            surface_vel: pg.surface_vel,
            fluid_shape_ellipsoid: pg.fluid_shape_ellipsoid,
            fluid_coef: pg.fluid_coef,
        });
    }
    for s in &body.sites {
        world_sites.push(LoweredSite {
            name: s.name.clone(),
            link_index: None,
            mocap_body: Some(mocap_id),
            link_name: body.name.clone(),
            pose_in_link: mocap_from_self.compose(mjcf_pose_to_se3(s.pose)?)?,
            site_type: s.site_type,
            size: s.size,
            group: s.group,
            mesh: s.mesh.clone(),
        });
    }
    for c in &body.cameras {
        world_cameras.push(LoweredCamera {
            name: c.name.clone(),
            link_index: None,
            mocap_body: Some(mocap_id),
            link_name: body.name.clone(),
            pose_in_link: mocap_from_self.compose(mjcf_pose_to_se3(c.pose)?)?,
            fovy_rad: c.fovy_rad,
            ipd_m: c.ipd_m,
            orthographic: c.orthographic,
            projection: c.projection,
            distortion: c.distortion,
            output: c.output.clone(),
            resolution: c.resolution,
            sensor_size: c.sensor_size,
            focal: c.focal,
            focal_pixel: c.focal_pixel,
            principal: c.principal,
            principal_pixel: c.principal_pixel,
            mode: c.mode.clone(),
            target: c.target.clone(),
        });
    }
    for l in &body.lights {
        let p = mocap_from_self.transform_point(Vec3::new(l.pos[0], l.pos[1], l.pos[2]))?;
        let d = mocap_from_self
            .rotation()
            .rotate(Vec3::new(l.dir[0], l.dir[1], l.dir[2]))?;
        world_lights.push(LoweredLight {
            name: l.name.clone(),
            link_index: None,
            mocap_body: Some(mocap_id),
            link_name: body.name.clone(),
            pos_in_link: [p.x, p.y, p.z],
            dir_in_link: [d.x, d.y, d.z],
            mode: l.mode.clone(),
            target: l.target.clone(),
            light_type: l.light_type,
            active: l.active,
            castshadow: l.castshadow,
            diffuse: l.diffuse,
            ambient: l.ambient,
            specular: l.specular,
            attenuation: l.attenuation,
            cutoff_deg: l.cutoff_deg,
            exponent: l.exponent,
            intensity: l.intensity,
            bulbradius: l.bulbradius,
            range: l.range,
        });
    }
    for child in &body.children {
        let child_pose = mjcf_pose_to_se3(child.pose)?;
        collect_mjcf_mocap_subtree(
            child,
            mocap_id,
            mocap_from_self.compose(child_pose)?,
            false,
            mesh_asset_map,
            plugin_map,
            options,
            mocap_map,
            world_geoms,
            world_sites,
            world_cameras,
            world_lights,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_mjcf_node(
    body: &MjcfBody,
    is_root: bool,
    ifg: InertiaFromGeom,
    group_range: Option<[i32; 2]>,
    align_free_compiler: bool,
    aligned_free_body_iframes: &mut BTreeMap<String, Se3>,
    mesh_asset_map: &BTreeMap<&str, &fs_io::mjcf::MjcfMeshAsset>,
    plugin_map: &BTreeMap<&str, &fs_io::mjcf::MjcfPluginInstance>,
    inline_meshes: &BTreeMap<String, TriangleMeshData>,
    actuator_armature_by_joint: &BTreeMap<&str, Vec<(f64, f64)>>,
    options: &RobotImportOptions,
    receipt: &mut RobotImportReceipt,
) -> Result<PendingNode, ImportError> {
    if body.mocap {
        return Err(aux_err(
            "mocap",
            &body.name,
            "mocap bodies must be direct children of worldbody",
        ));
    }
    let mut geoms = Vec::with_capacity(body.geoms.len());
    for g in &body.geoms {
        geoms.push(lower_mjcf_geom(g, mesh_asset_map, plugin_map, options)?);
    }
    let mut sites = Vec::with_capacity(body.sites.len());
    for s in &body.sites {
        sites.push(PendingSite {
            name: s.name.clone(),
            pose: mjcf_pose_to_se3(s.pose)?,
            site_type: s.site_type,
            size: s.size,
            group: s.group,
            mesh: s.mesh.clone(),
        });
    }
    let mut cameras = Vec::with_capacity(body.cameras.len());
    for c in &body.cameras {
        cameras.push(PendingCamera {
            name: c.name.clone(),
            pose: mjcf_pose_to_se3(c.pose)?,
            fovy_rad: c.fovy_rad,
            ipd_m: c.ipd_m,
            orthographic: c.orthographic,
            projection: c.projection,
            distortion: c.distortion,
            output: c.output.clone(),
            resolution: c.resolution,
            sensor_size: c.sensor_size,
            focal: c.focal,
            focal_pixel: c.focal_pixel,
            principal: c.principal,
            principal_pixel: c.principal_pixel,
            mode: c.mode.clone(),
            target: c.target.clone(),
        });
    }
    let mut lights = Vec::with_capacity(body.lights.len());
    for l in &body.lights {
        lights.push(PendingLight {
            name: l.name.clone(),
            pos: l.pos,
            dir: l.dir,
            mode: l.mode.clone(),
            target: l.target.clone(),
            light_type: l.light_type,
            active: l.active,
            castshadow: l.castshadow,
            diffuse: l.diffuse,
            ambient: l.ambient,
            specular: l.specular,
            attenuation: l.attenuation,
            cutoff_deg: l.cutoff_deg,
            exponent: l.exponent,
            intensity: l.intensity,
            bulbradius: l.bulbradius,
            range: l.range,
        });
    }

    let is_fixed_child = !is_root && body.joints.is_empty();
    let explicit_defined = body.inertial.filter(|ine| {
        ine.mass_kg > 0.0
            && (ine.diag_inertia.is_some_and(|d| d.iter().any(|&v| v != 0.0))
                || ine
                    .full_inertia_upper
                    .is_some_and(|f| f.iter().any(|&v| v != 0.0)))
    });

    let mut inertia = match ifg {
        InertiaFromGeom::True => infer_inertia_from_geoms(
            &body.name,
            &geoms,
            group_range,
            inline_meshes,
            true,
            options,
            receipt,
        )?,
        InertiaFromGeom::Auto => {
            if let Some(ine) = explicit_defined {
                Some(admit_mjcf_inertial(&body.name, ine, options, receipt)?)
            } else if let Some(ine) = body.inertial {
                let inferred = infer_inertia_from_geoms(
                    &body.name,
                    &geoms,
                    group_range,
                    inline_meshes,
                    true,
                    options,
                    receipt,
                )?;
                if inferred.is_some() {
                    inferred
                } else if ine.mass_kg == 0.0 && is_fixed_child {
                    None
                } else if ine.mass_kg > 0.0 {
                    Some(admit_mjcf_inertial(&body.name, ine, options, receipt)?)
                } else {
                    None
                }
            } else {
                infer_inertia_from_geoms(
                    &body.name,
                    &geoms,
                    group_range,
                    inline_meshes,
                    true,
                    options,
                    receipt,
                )?
            }
        }
        InertiaFromGeom::False => match body.inertial {
            Some(ine) if ine.mass_kg > 0.0 => {
                Some(admit_mjcf_inertial(&body.name, ine, options, receipt)?)
            }
            Some(_) | None if is_fixed_child => None,
            Some(ine) => {
                return Err(ImportError::InvalidMass {
                    link: body.name.clone(),
                    mass_kg: ine.mass_kg,
                });
            }
            None => {
                return Err(ImportError::MissingInertial {
                    link: body.name.clone(),
                });
            }
        },
    };

    let mut parent_from_self = mjcf_pose_to_se3(body.pose)?;
    let mut anchor_shift = Vec3::new(0.0, 0.0, 0.0);

    let joint_spec = match body.joints.as_slice() {
        [] => PendingJointSpec::Fixed { name: None },
        [j] => {
            anchor_shift = Vec3::new(j.pos[0], j.pos[1], j.pos[2]);
            let jm = lower_mjcf_joint(j, actuator_armature_by_joint, options)?;
            let constraint_params = lower_mjcf_joint_constraint_params(j)?;
            PendingJointSpec::Single {
                name: j.name.clone(),
                model: jm,
                reference: j.reference,
                constraint_params,
            }
        }
        many => {
            anchor_shift = Vec3::new(many[0].pos[0], many[0].pos[1], many[0].pos[2]);
            let mut list = Vec::with_capacity(many.len());
            for j in many {
                let jm = lower_mjcf_joint(j, actuator_armature_by_joint, options)?;
                let constraint_params = lower_mjcf_joint_constraint_params(j)?;
                list.push((j.name.clone(), jm, j.reference, constraint_params));
            }
            PendingJointSpec::Composite { joints: list }
        }
    };

    // If a joint specifies a nonzero local anchor `pos`, shift the body origin to
    // that joint anchor so rotation/translation occurs about the exact pivot.
    let has_shift = anchor_shift.x != 0.0 || anchor_shift.y != 0.0 || anchor_shift.z != 0.0;
    let inv_shift = if has_shift {
        let t_bj = Se3::from_parts(So3::identity(), anchor_shift)?;
        parent_from_self = parent_from_self.compose(t_bj)?;
        let inv = Se3::from_parts(So3::identity(), anchor_shift.scale(-1.0))?;
        if let Some(si) = inertia {
            inertia = Some(transform_spatial_inertia(inv, si)?);
        }
        for g in &mut geoms {
            g.pose = inv.compose(g.pose)?;
        }
        for s in &mut sites {
            s.pose = inv.compose(s.pose)?;
        }
        for c in &mut cameras {
            c.pose = inv.compose(c.pose)?;
        }
        Some(inv)
    } else {
        None
    };

    let mut children = Vec::with_capacity(body.children.len());
    for ch in &body.children {
        let mut child_node = build_mjcf_node(
            ch,
            false,
            ifg,
            group_range,
            align_free_compiler,
            aligned_free_body_iframes,
            mesh_asset_map,
            plugin_map,
            inline_meshes,
            actuator_armature_by_joint,
            options,
            receipt,
        )?;
        if let Some(inv) = inv_shift {
            child_node.parent_from_self = inv.compose(child_node.parent_from_self)?;
        }
        children.push(child_node);
    }

    // MuJoCo `<freejoint align="true"/>` (or `<compiler alignfree="true"/>` with default
    // `align="auto"`): align single-body floating roots to their principal inertial frame
    // so the 6x6 free-body mass matrix is diagonal `[m, m, m, I0, I1, I2]` while preserving
    // exact world-frame geom/site/camera poses!
    let align_free = body.joints.len() == 1
        && body.joints[0].joint_type == MjcfJointType::Free
        && children.is_empty()
        && body.joints[0].align_free.unwrap_or(align_free_compiler);
    if align_free
        && let Some(si) = inertia
    {
        let eig = jacobi_symmetric_3x3(si.inertia_com()).map_err(|source| {
            ImportError::MeshInertia {
                link: body.name.clone(),
                source,
            }
        })?;
        let iframe = Se3::from_parts(eig.rotation, si.center_of_mass())?;
        let inv_iframe = iframe.inverse()?;
        aligned_free_body_iframes.insert(body.name.clone(), iframe);
        parent_from_self = parent_from_self.compose(iframe)?;
        inertia = Some(SpatialInertia::new(
            si.mass(),
            Vec3::new(0.0, 0.0, 0.0),
            Mat3 {
                m: [
                    eig.moments[0],
                    0.0,
                    0.0,
                    0.0,
                    eig.moments[1],
                    0.0,
                    0.0,
                    0.0,
                    eig.moments[2],
                ],
            },
        )?);
        for g in &mut geoms {
            g.pose = inv_iframe.compose(g.pose)?;
        }
        for s in &mut sites {
            s.pose = inv_iframe.compose(s.pose)?;
        }
        for c in &mut cameras {
            c.pose = inv_iframe.compose(c.pose)?;
        }
        for l in &mut lights {
            let p = inv_iframe.transform_point(Vec3::new(l.pos[0], l.pos[1], l.pos[2]))?;
            let d = inv_iframe
                .rotation()
                .rotate(Vec3::new(l.dir[0], l.dir[1], l.dir[2]))?;
            l.pos = [p.x, p.y, p.z];
            l.dir = [d.x, d.y, d.z];
        }
    }

    Ok(PendingNode {
        name: body.name.clone(),
        parent_from_self,
        joint: joint_spec,
        gravcomp: body.gravcomp,
        inertia,
        own_inertia: inertia,
        geoms,
        sites,
        cameras,
        lights,
        children,
        welded_descendants: Vec::new(),
    })
}

fn lower_mjcf_joint_constraint_params(
    j: &MjcfJoint,
) -> Result<LoweredJointConstraintParams, ImportError> {
    let ctx = j.name.as_deref().unwrap_or("joint");
    let limit_compliance = j
        .solref_limit
        .map(|sr| solref_to_compliance(ctx, sr))
        .transpose()?;
    let limit_impedance = j.solimp_limit.map(solimp_to_impedance);
    let friction_compliance = j
        .solref_friction
        .map(|sr| solref_to_compliance(ctx, sr))
        .transpose()?;
    let friction_impedance = j.solimp_friction.map(solimp_to_impedance);
    let actuator_frc_range = if j.actuator_frc_limited {
        if let Some([lo, hi]) = j.actuator_frc_range {
            if !matches!(j.joint_type, MjcfJointType::Hinge | MjcfJointType::Slide) {
                return Err(aux_err(
                    "joint",
                    ctx,
                    "actuatorfrcrange is only supported on 1-DoF Hinge and Slide joints",
                ));
            }
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(aux_err(
                    "joint",
                    ctx,
                    "actuatorfrcrange must have finite bounds with lo <= hi",
                ));
            }
            Some([lo, hi])
        } else {
            None
        }
    } else {
        None
    };
    Ok(LoweredJointConstraintParams {
        limit_compliance,
        limit_impedance,
        friction_compliance,
        friction_impedance,
        actuator_frc_range,
    })
}

fn lower_mjcf_joint(
    j: &MjcfJoint,
    actuator_armature_by_joint: &BTreeMap<&str, Vec<(f64, f64)>>,
    options: &RobotImportOptions,
) -> Result<JointModel, ImportError> {
    let axis = Vec3::new(j.axis[0], j.axis[1], j.axis[2]);
    let effort_lim = if j.actuator_frc_limited {
        j.actuator_frc_range
            .map(|r| r[0].abs().max(r[1].abs()))
            .filter(|&e| e > 0.0)
            .unwrap_or(options.default_effort_limit)
    } else {
        options.default_effort_limit
    };
    let scalar_limits = if j.limited {
        match j.range {
            Some([lo, hi]) => Some(JointLimits::new(
                lo,
                hi,
                options.default_velocity_limit,
                effort_lim,
            )?),
            None => None,
        }
    } else {
        None
    };

    let mut jm = match j.joint_type {
        MjcfJointType::Hinge => JointModel::revolute(axis, scalar_limits)?,
        MjcfJointType::Slide => JointModel::prismatic(axis, scalar_limits)?,
        MjcfJointType::Ball => {
            let mut b = JointModel::BALL;
            if j.limited
                && let Some([lo, hi]) = j.range
            {
                let max_angle = lo.abs().max(hi.abs());
                b = b.with_ball_cone_limit(max_angle)?;
            }
            b
        }
        MjcfJointType::Free => JointModel::FREE,
    };

    if jm.kind() != JointKind::Fixed {
        if j.armature > 0.0 {
            jm = jm.with_armature(j.armature)?;
        }
        if let Some(ref jname) = j.name
            && let Some(entries) = actuator_armature_by_joint.get(jname.as_str())
        {
            for &(act_arm, gear) in entries {
                jm = jm.add_actuator_armature(act_arm, gear)?;
            }
        }
        if j.damping > 0.0 {
            jm = jm.with_damping(j.damping)?;
        }
        if j.damping_poly != [0.0, 0.0] {
            jm = jm.with_damping_poly(j.damping_poly)?;
        }
        if j.stiffness > 0.0 {
            jm = jm.with_stiffness(j.stiffness)?;
        }
        if j.stiffness_poly != [0.0, 0.0] {
            jm = jm.with_stiffness_poly(j.stiffness_poly)?;
        }
        if let Some(sy) = j.spring_yield {
            jm = jm.with_spring_yield(sy)?;
        }
        if j.spring_ref != 0.0 && jm.is_scalar() {
            jm = jm.with_spring_ref(j.spring_ref)?;
        }
        if j.frictionloss > 0.0 {
            jm = jm.with_frictionloss(j.frictionloss)?;
        }
        if options.unilateral_joint_limits
            && (jm.limits().is_some() || (j.joint_type == MjcfJointType::Ball && j.limited))
        {
            jm = jm.with_limit_policy(JointLimitPolicy::unilateral(j.margin, 0.0, 0.0)?)?;
        }
        jm = jm.with_act_gravcomp(j.actuator_gravcomp);
    }
    Ok(jm)
}

fn lower_mjcf_geom(
    g: &MjcfGeom,
    mesh_asset_map: &BTreeMap<&str, &fs_io::mjcf::MjcfMeshAsset>,
    plugin_map: &BTreeMap<&str, &fs_io::mjcf::MjcfPluginInstance>,
    options: &RobotImportOptions,
) -> Result<PendingGeom, ImportError> {
    let mut mesh_refpos = [0.0, 0.0, 0.0];
    let mut mesh_refquat = [1.0, 0.0, 0.0, 0.0];
    let mut mesh_max_hull_vert = None;
    let shape = match g.geom_type {
        MjcfGeomType::Plane => LoweredShape::Plane,
        MjcfGeomType::Hfield => LoweredShape::Hfield {
            name: g.hfield.clone().unwrap_or_default(),
        },
        MjcfGeomType::Sphere => LoweredShape::Sphere {
            radius_m: g.size[0],
        },
        MjcfGeomType::Box => LoweredShape::Box {
            half_extents_m: g.size,
        },
        MjcfGeomType::Cylinder => LoweredShape::Cylinder {
            radius_m: g.size[0],
            half_length_m: g.size[1],
        },
        MjcfGeomType::Capsule => LoweredShape::Capsule {
            radius_m: g.size[0],
            half_length_m: g.size[1],
        },
        MjcfGeomType::Ellipsoid => LoweredShape::Ellipsoid {
            semiaxes_m: g.size,
        },
        MjcfGeomType::Mesh => {
            let mname = g.mesh.clone().unwrap_or_default();
            let (scale, mode) = match mesh_asset_map.get(mname.as_str()) {
                Some(asset) => {
                    mesh_refpos = asset.refpos;
                    mesh_refquat = asset.refquat;
                    mesh_max_hull_vert = asset.max_hull_vert;
                    let m = if g.shell_inertia || asset.inertia == MjcfMeshInertia::Shell {
                        MeshInertiaMode::Shell {
                            thickness_m: options.default_shell_thickness_m,
                        }
                    } else if asset.inertia == MjcfMeshInertia::Exact {
                        MeshInertiaMode::Exact
                    } else {
                        MeshInertiaMode::Convex
                    };
                    (asset.scale, m)
                }
                None => ([1.0, 1.0, 1.0], options.mesh_inertia_mode),
            };
            LoweredShape::Mesh {
                name: mname,
                scale,
                inertia_mode: mode,
            }
        }
        MjcfGeomType::Sdf => {
            let mname = g.mesh.clone().unwrap_or_default();
            let mesh_inst = mesh_asset_map
                .get(mname.as_str())
                .and_then(|asset| asset.plugin_instance.clone());
            let plugin_instance = g.plugin_instance.clone().or(mesh_inst);
            let (plugin_name, config) = match plugin_instance
                .as_deref()
                .and_then(|inst| plugin_map.get(inst))
            {
                Some(entry) => (Some(entry.plugin.clone()), entry.config.clone()),
                None => (None, BTreeMap::new()),
            };
            LoweredShape::Sdf {
                name: mname,
                plugin_instance,
                plugin_name,
                config,
            }
        }
    };
    let is_visual = g.contype == 0 && g.conaffinity == 0;
    let friction = if let Some(f5) = g.friction_5tuple {
        ContactFriction::from_si(f5)
    } else {
        ContactFriction::from_si([
            g.friction[0],
            g.friction[0],
            g.friction[1],
            g.friction[2],
            g.friction[2],
        ])
    };
    let ctx_label = g.name.as_deref().unwrap_or("geom");
    Ok(PendingGeom {
        name: g.name.clone(),
        pose: mjcf_pose_to_se3(g.pose)?,
        shape,
        is_visual,
        contype: g.contype,
        conaffinity: g.conaffinity,
        condim: g.condim,
        friction,
        compliance: solref_to_compliance(ctx_label, g.solref)?,
        impedance: solimp_to_impedance(g.solimp),
        margin_m: g.margin,
        gap_m: g.gap,
        adhesion_n: g.adhesion,
        solmix: g.solmix,
        priority: g.priority,
        group: g.group,
        material: g.material.clone(),
        rgba: g.rgba,
        surface_vel: g.surface_vel,
        fluid_shape_ellipsoid: g.fluid_shape_ellipsoid,
        fluid_coef: g.fluid_coef,
        explicit_mass: g.mass,
        density: g.density,
        shell_inertia: g.shell_inertia,
        mesh_refpos,
        mesh_refquat,
        mesh_max_hull_vert,
    })
}

fn admit_mjcf_inertial(
    link_name: &str,
    ine: fs_io::mjcf::MjcfInertial,
    options: &RobotImportOptions,
    receipt: &mut RobotImportReceipt,
) -> Result<SpatialInertia, ImportError> {
    let local_i = if let Some([ix, iy, iz]) = ine.diag_inertia {
        Mat3 {
            m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
        }
    } else if let Some([ixx, ixy, ixz, iyy, iyz, izz]) = ine.full_inertia_upper {
        Mat3 {
            m: [ixx, ixy, ixz, ixy, iyy, iyz, ixz, iyz, izz],
        }
    } else {
        return Err(ImportError::NonPositiveInertia {
            link: link_name.to_string(),
            moments: [0.0, 0.0, 0.0],
        });
    };
    let r = mjcf_pose_to_se3(ine.pose)?.rotation().matrix();
    let rotated = symmetrize_mat3(r.compose(local_i).compose(r.transpose()));
    let com = Vec3::new(ine.pose.pos[0], ine.pose.pos[1], ine.pose.pos[2]);
    admit_or_repair_inertia(link_name, ine.mass_kg, com, rotated, options.inertia_repair, receipt)
}

// ---------------------------------------------------------------------------
// Fail-closed inertia admission & geometric inertia inference
// ---------------------------------------------------------------------------

fn admit_or_repair_inertia(
    link_name: &str,
    mass_kg: f64,
    com: Vec3,
    tensor: Mat3,
    policy: InertiaRepairPolicy,
    receipt: &mut RobotImportReceipt,
) -> Result<SpatialInertia, ImportError> {
    if !mass_kg.is_finite() || mass_kg <= 0.0 {
        return Err(ImportError::InvalidMass {
            link: link_name.to_string(),
            mass_kg,
        });
    }
    let scale = tensor.max_abs();
    if !scale.is_finite() {
        return Err(ImportError::NonPositiveInertia {
            link: link_name.to_string(),
            moments: [f64::NAN; 3],
        });
    }
    if scale == 0.0 {
        return Err(ImportError::NonPositiveInertia {
            link: link_name.to_string(),
            moments: [0.0, 0.0, 0.0],
        });
    }
    let defect = (tensor.m[1] - tensor.m[3])
        .abs()
        .max((tensor.m[2] - tensor.m[6]).abs())
        .max((tensor.m[5] - tensor.m[7]).abs());
    if defect > SYMMETRY_RTOL * scale {
        return Err(ImportError::NonSymmetricInertia {
            link: link_name.to_string(),
            defect,
        });
    }
    let sym = symmetrize_mat3(tensor);
    let eig = jacobi_symmetric_3x3(sym).map_err(|source| ImportError::MeshInertia {
        link: link_name.to_string(),
        source,
    })?;
    match check_inertia_triangle_inequality(eig.moments, DEFAULT_TRIANGLE_RTOL) {
        Ok(()) => Ok(SpatialInertia::new(mass_kg, com, sym)?),
        Err(MeshInertiaError::TriangleInequalityViolation { moments, deficit }) => match policy {
            InertiaRepairPolicy::Refuse => Err(ImportError::InvalidInertiaTriangle {
                link: link_name.to_string(),
                moments,
                deficit,
            }),
            InertiaRepairPolicy::BalanceToMean => {
                let (repaired, orig, rep) = balance_inertia_to_mean(sym).map_err(|_| {
                    ImportError::NonPositiveInertia {
                        link: link_name.to_string(),
                        moments,
                    }
                })?;
                receipt.repaired_inertias.push(RepairedInertiaRecord {
                    link_name: link_name.to_string(),
                    original_principal: orig,
                    repaired_principal: rep,
                    policy: "BalanceToMean",
                });
                receipt.authority.downgrade_to_estimated(format!(
                    "inertia repaired via BalanceToMean on link '{link_name}'"
                ));
                Ok(SpatialInertia::new(mass_kg, com, repaired)?)
            }
        },
        Err(MeshInertiaError::NonPositivePrincipalInertia { moments }) => match policy {
            InertiaRepairPolicy::Refuse => Err(ImportError::NonPositiveInertia {
                link: link_name.to_string(),
                moments,
            }),
            InertiaRepairPolicy::BalanceToMean => {
                let (repaired, orig, rep) = balance_inertia_to_mean(sym).map_err(|_| {
                    ImportError::NonPositiveInertia {
                        link: link_name.to_string(),
                        moments,
                    }
                })?;
                receipt.repaired_inertias.push(RepairedInertiaRecord {
                    link_name: link_name.to_string(),
                    original_principal: orig,
                    repaired_principal: rep,
                    policy: "BalanceToMean",
                });
                receipt.authority.downgrade_to_estimated(format!(
                    "non-positive inertia repaired via BalanceToMean on link '{link_name}'"
                ));
                Ok(SpatialInertia::new(mass_kg, com, repaired)?)
            }
        },
        Err(source) => Err(ImportError::MeshInertia {
            link: link_name.to_string(),
            source,
        }),
    }
}

fn infer_inertia_from_geoms(
    link_name: &str,
    geoms: &[PendingGeom],
    group_range: Option<[i32; 2]>,
    inline_meshes: &BTreeMap<String, TriangleMeshData>,
    allow_visual_fallback: bool,
    options: &RobotImportOptions,
    receipt: &mut RobotImportReceipt,
) -> Result<Option<SpatialInertia>, ImportError> {
    let in_group = |g: &PendingGeom| -> bool {
        group_range.is_none_or(|[lo, hi]| g.group >= lo && g.group <= hi)
    };
    let has_mass = |g: &PendingGeom| -> bool {
        g.explicit_mass != Some(0.0) && (g.explicit_mass.is_some() || g.density > 0.0)
    };
    let has_colliding = geoms
        .iter()
        .any(|g| !g.is_visual && in_group(g) && has_mass(g));
    let use_visual = allow_visual_fallback && !has_colliding;

    let mut combined: Option<SpatialInertia> = None;
    let mut used_count = 0usize;
    for g in geoms {
        if g.is_visual && !use_visual {
            continue;
        }
        if !in_group(g) || !has_mass(g) {
            continue;
        }
        let Some(local_si) = geom_spatial_inertia(link_name, g, inline_meshes, options)? else {
            continue;
        };
        let shifted = transform_spatial_inertia(g.pose, local_si)?;
        combined = Some(match combined {
            None => shifted,
            Some(prev) => merge_two_spatial_inertias(prev, shifted)?,
        });
        used_count += 1;
    }
    if let Some(si) = combined {
        let c = si.center_of_mass();
        receipt.inferred_inertias.push(InferredInertiaRecord {
            link_name: link_name.to_string(),
            geom_count: used_count,
            mass_kg: si.mass(),
            com_m: [c.x, c.y, c.z],
        });
    }
    Ok(combined)
}

#[allow(clippy::too_many_lines)]
fn geom_spatial_inertia(
    link_name: &str,
    g: &PendingGeom,
    inline_meshes: &BTreeMap<String, TriangleMeshData>,
    options: &RobotImportOptions,
) -> Result<Option<SpatialInertia>, ImportError> {
    let pi = core::f64::consts::PI;
    let zero = Vec3::new(0.0, 0.0, 0.0);
    let diag = |ix: f64, iy: f64, iz: f64| Mat3 {
        m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
    };
    let resolve_mass = |vol: f64| -> f64 {
        g.explicit_mass.unwrap_or_else(|| g.density * vol)
    };

    match &g.shape {
        LoweredShape::Plane | LoweredShape::Hfield { .. } => Ok(None),
        LoweredShape::Sdf {
            plugin_name,
            config,
            ..
        } => {
            let parse_cfg = |keys: &[&str], default: f64| -> f64 {
                for &k in keys {
                    if let Some(raw) = config.get(k)
                        && let Ok(v) = raw.trim().parse::<f64>()
                        && v.is_finite()
                    {
                        return v;
                    }
                }
                default
            };
            match plugin_name.as_deref() {
                Some("mujoco.sdf.torus") => {
                    let big_r = parse_cfg(&["major_radius_m", "radius1"], 0.35);
                    let small_r = parse_cfg(&["minor_radius_m", "radius2"], 0.15);
                    if !(big_r > 0.0 && small_r > 0.0) {
                        return Ok(None);
                    }
                    let vol = 2.0 * pi * pi * big_r * small_r * small_r;
                    let m = resolve_mass(vol);
                    let ixy = m * (0.5 * big_r * big_r + 0.625 * small_r * small_r);
                    let iz = m * (big_r * big_r + 0.75 * small_r * small_r);
                    Ok(Some(SpatialInertia::new(m, zero, diag(ixy, ixy, iz))?))
                }
                Some("mujoco.sdf.bowl") => {
                    let r = parse_cfg(&["radius_m", "radius"], 1.0);
                    let h = parse_cfg(&["rim_height_m", "height"], 0.4);
                    let t = parse_cfg(&["wall_half_thickness_m", "thickness"], 0.02);
                    if !(r > 0.0 && h.abs() <= r && t > 0.0) {
                        return Ok(None);
                    }
                    let span = (h + r).max(t);
                    let vol = 4.0 * pi * r * t * span;
                    let m = resolve_mass(vol);
                    let z_com = 0.5 * (h - r);
                    let mean_z2 = (h * h - h * r + r * r) / 3.0;
                    let mean_r2 = (r * r - mean_z2).max(0.0);
                    let t_term = (m * t * t) / 3.0;
                    let iz = m * mean_r2 + t_term;
                    let ixy = (m * (0.5 * mean_r2 + mean_z2 - z_com * z_com)).max(0.0) + t_term;
                    Ok(Some(SpatialInertia::new(
                        m,
                        Vec3::new(0.0, 0.0, z_com),
                        diag(ixy, ixy, iz),
                    )?))
                }
                Some("mujoco.sdf.gear") => {
                    let d = parse_cfg(&["pitch_diameter_m", "diameter"], 2.8);
                    let l = parse_cfg(&["thickness_m", "thickness"], 0.2);
                    let inner = parse_cfg(&["bore_diameter_m", "innerdiameter"], -1.0).max(0.0);
                    if !(d > 0.0 && l > 0.0 && inner < d) {
                        return Ok(None);
                    }
                    let r_out = 0.5 * d;
                    let r_in = 0.5 * inner;
                    let vol = pi * (r_out * r_out - r_in * r_in) * l;
                    let m = resolve_mass(vol);
                    let iz = 0.5 * m * (r_out * r_out + r_in * r_in);
                    let ixy = m * (3.0 * (r_out * r_out + r_in * r_in) + l * l) / 12.0;
                    Ok(Some(SpatialInertia::new(m, zero, diag(ixy, ixy, iz))?))
                }
                Some("mujoco.sdf.bolt") => {
                    let r = parse_cfg(&["pitch_radius_m", "radius"], 0.26);
                    let shank = parse_cfg(&["shank_length_m"], 4.0 * r);
                    let head_h = parse_cfg(&["head_height_m"], 1.3 * r);
                    let total_l = shank + head_h;
                    if !(r > 0.0 && total_l > 0.0) {
                        return Ok(None);
                    }
                    let vol = pi * r * r * total_l;
                    let m = resolve_mass(vol);
                    let iz = 0.5 * m * r * r;
                    let ixy = m * (3.0 * r * r + total_l * total_l) / 12.0;
                    let z_com = 0.5 * (head_h - shank);
                    Ok(Some(SpatialInertia::new(
                        m,
                        Vec3::new(0.0, 0.0, z_com),
                        diag(ixy, ixy, iz),
                    )?))
                }
                Some("mujoco.sdf.nut") => {
                    let r_in = parse_cfg(&["pitch_radius_m", "radius"], 0.26);
                    let r_out = parse_cfg(&["outer_apothem_m"], 1.65 * r_in);
                    let l = parse_cfg(&["height_m"], 1.6 * r_in);
                    if !(r_in > 0.0 && r_out > r_in && l > 0.0) {
                        return Ok(None);
                    }
                    let vol = pi * (r_out * r_out - r_in * r_in) * l;
                    let m = resolve_mass(vol);
                    let iz = 0.5 * m * (r_out * r_out + r_in * r_in);
                    let ixy = m * (3.0 * (r_out * r_out + r_in * r_in) + l * l) / 12.0;
                    Ok(Some(SpatialInertia::new(m, zero, diag(ixy, ixy, iz))?))
                }
                _ => Ok(None),
            }
        }
        LoweredShape::Sphere { radius_m: r } => {
            if !(*r > 0.0 && r.is_finite()) {
                return Ok(None);
            }
            if g.shell_inertia {
                let area = 4.0 * pi * r * r;
                let m = g
                    .explicit_mass
                    .unwrap_or_else(|| g.density * options.default_shell_thickness_m * area);
                let i = (2.0 / 3.0) * m * r * r;
                Ok(Some(SpatialInertia::new(m, zero, diag(i, i, i))?))
            } else {
                let vol = (4.0 * pi / 3.0) * r * r * r;
                let m = resolve_mass(vol);
                let i = (2.0 / 5.0) * m * r * r;
                Ok(Some(SpatialInertia::new(m, zero, diag(i, i, i))?))
            }
        }
        LoweredShape::Box {
            half_extents_m: [hx, hy, hz],
        } => {
            if !(*hx > 0.0 && *hy > 0.0 && *hz > 0.0) {
                return Ok(None);
            }
            let vol = 8.0 * hx * hy * hz;
            let m = resolve_mass(vol);
            let ix = m * (hy * hy + hz * hz) / 3.0;
            let iy = m * (hx * hx + hz * hz) / 3.0;
            let iz = m * (hx * hx + hy * hy) / 3.0;
            Ok(Some(SpatialInertia::new(m, zero, diag(ix, iy, iz))?))
        }
        LoweredShape::Cylinder {
            radius_m: r,
            half_length_m: h,
        } => {
            if !(*r > 0.0 && *h > 0.0) {
                return Ok(None);
            }
            let l = 2.0 * h;
            let vol = pi * r * r * l;
            let m = resolve_mass(vol);
            let it = m * (3.0 * r * r + l * l) / 12.0;
            let iz = 0.5 * m * r * r;
            Ok(Some(SpatialInertia::new(m, zero, diag(it, it, iz))?))
        }
        LoweredShape::Capsule {
            radius_m: r,
            half_length_m: h,
        } => {
            if !(*r > 0.0 && *h >= 0.0) {
                return Ok(None);
            }
            let l = 2.0 * h;
            let v_cyl = pi * r * r * l;
            let v_sph = (4.0 * pi / 3.0) * r * r * r;
            let v_tot = v_cyl + v_sph;
            let rho = match g.explicit_mass {
                Some(m) => m / v_tot,
                None => g.density,
            };
            let m_cyl = rho * v_cyl;
            let m_sph = rho * v_sph;
            let m = m_cyl + m_sph;
            let iz = 0.5 * m_cyl * r * r + 0.4 * m_sph * r * r;
            // Two hemispheres (total mass m_sph), each CoM shifted by h + 3r/8 from origin:
            // I_xx_both = m_sph * ((83/320) r^2 + (h + 3r/8)^2) = m_sph * (2/5 r^2 + 3/4 r h + h^2).
            let it = m_cyl * (0.25 * r * r + l * l / 12.0)
                + m_sph * (0.4 * r * r + 0.75 * r * h + h * h);
            Ok(Some(SpatialInertia::new(m, zero, diag(it, it, iz))?))
        }
        LoweredShape::Ellipsoid {
            semiaxes_m: [a, b, c],
        } => {
            if !(*a > 0.0 && *b > 0.0 && *c > 0.0) {
                return Ok(None);
            }
            let vol = (4.0 * pi / 3.0) * a * b * c;
            let m = resolve_mass(vol);
            let ix = 0.2 * m * (b * b + c * c);
            let iy = 0.2 * m * (a * a + c * c);
            let iz = 0.2 * m * (a * a + b * b);
            Ok(Some(SpatialInertia::new(m, zero, diag(ix, iy, iz))?))
        }
        LoweredShape::Mesh {
            name,
            scale,
            inertia_mode,
        } => {
            let data = options
                .meshes
                .get(name)
                .or_else(|| inline_meshes.get(name))
                .ok_or_else(|| ImportError::MissingMeshAsset {
                    link: link_name.to_string(),
                    mesh: name.clone(),
                })?;
            let density_probe = if g.explicit_mass.is_some() {
                1.0
            } else {
                g.density
            };
            let has_ref_xform = g.mesh_refpos != [0.0, 0.0, 0.0]
                || g.mesh_refquat != [1.0, 0.0, 0.0, 0.0];
            let aligned_verts;
            let verts_for_inertia: &[[f64; 3]] = if has_ref_xform {
                let xform = MjcfMeshTransform {
                    scale: [1.0, 1.0, 1.0],
                    refpos: g.mesh_refpos,
                    refquat: g.mesh_refquat,
                    max_hull_vert: g.mesh_max_hull_vert,
                };
                aligned_verts = transform_mjcf_mesh_vertices(&data.vertices, &xform)?;
                &aligned_verts
            } else {
                &data.vertices
            };
            let res = compute_mesh_inertia_capped(
                verts_for_inertia,
                &data.triangles,
                *scale,
                density_probe,
                *inertia_mode,
                g.mesh_max_hull_vert,
            )
            .map_err(|source| ImportError::MeshInertia {
                link: link_name.to_string(),
                source,
            })?;
            if let Some(target_mass) = g.explicit_mass {
                let factor = target_mass / res.mass_kg;
                let mut scaled_i = res.inertia_com;
                for v in &mut scaled_i.m {
                    *v *= factor;
                }
                Ok(Some(SpatialInertia::new(
                    target_mass,
                    res.center_of_mass_m,
                    scaled_i,
                )?))
            } else {
                Ok(Some(res.spatial_inertia))
            }
        }
    }
}

fn urdf_origin_to_se3(origin: UrdfOrigin) -> Result<Se3, ImportError> {
    let q = origin.quaternion_wxyz();
    let rot = So3::try_from_quat(Quat {
        w: q[0],
        x: q[1],
        y: q[2],
        z: q[3],
    })?;
    Ok(Se3::from_parts(
        rot,
        Vec3::new(origin.xyz[0], origin.xyz[1], origin.xyz[2]),
    )?)
}

fn mjcf_pose_to_se3(pose: MjcfPose) -> Result<Se3, ImportError> {
    let rot = So3::try_from_quat(Quat {
        w: pose.quat[0],
        x: pose.quat[1],
        y: pose.quat[2],
        z: pose.quat[3],
    })?;
    Ok(Se3::from_parts(
        rot,
        Vec3::new(pose.pos[0], pose.pos[1], pose.pos[2]),
    )?)
}

fn symmetrize_mat3(m: Mat3) -> Mat3 {
    let s01 = 0.5 * (m.m[1] + m.m[3]);
    let s02 = 0.5 * (m.m[2] + m.m[6]);
    let s12 = 0.5 * (m.m[5] + m.m[7]);
    Mat3 {
        m: [m.m[0], s01, s02, s01, m.m[4], s12, s02, s12, m.m[8]],
    }
}

const fn solimp_to_impedance(solimp: [f64; 5]) -> ContactImpedance {
    ContactImpedance {
        d0: Dimensionless::new(solimp[0]),
        dwidth: Dimensionless::new(solimp[1]),
        width_m: Length::new(solimp[2]),
        midpoint: Dimensionless::new(solimp[3]),
        power: Dimensionless::new(solimp[4]),
    }
}

const fn default_impedance() -> ContactImpedance {
    solimp_to_impedance([0.9, 0.95, 0.001, 0.5, 2.0])
}

fn body_has_attaches(body: &MjcfBody) -> bool {
    !body.attaches.is_empty() || body.children.iter().any(body_has_attaches)
}

fn doc_has_attaches(doc: &MjcfDocument) -> bool {
    !doc.world_attaches.is_empty() || doc.bodies.iter().any(body_has_attaches)
}

fn resolve_mjcf_attaches_recursive(
    doc: &mut MjcfDocument,
    attached_models: &BTreeMap<String, MjcfDocument>,
    depth: usize,
) -> Result<(), ImportError> {
    const MAX_ATTACH_DEPTH: usize = 16;
    if depth > MAX_ATTACH_DEPTH {
        return Err(ImportError::InvalidOption(
            "MJCF <attach> nesting depth exceeded 16 (possible cycle)",
        ));
    }
    let world_attaches = core::mem::take(&mut doc.world_attaches);
    for att in world_attaches {
        let mut sub = attached_models
            .get(&att.model)
            .ok_or_else(|| ImportError::UnknownReference {
                context: "attach model",
                name: att.model.clone(),
            })?
            .clone();
        if doc_has_attaches(&sub) {
            resolve_mjcf_attaches_recursive(&mut sub, attached_models, depth + 1)?;
        }
        doc.attach_subdocument(
            None,
            &sub,
            att.body.as_deref(),
            att.pose,
            att.prefix.as_deref(),
            att.suffix.as_deref(),
        )?;
    }
    // Collect all `(parent_body_name, attaches)` across the body tree before mutating `doc`.
    fn drain_body_attaches(
        bodies: &mut [MjcfBody],
        out: &mut Vec<(String, Vec<fs_io::mjcf::MjcfAttach>)>,
    ) {
        for b in bodies {
            if !b.attaches.is_empty() {
                out.push((b.name.clone(), core::mem::take(&mut b.attaches)));
            }
            drain_body_attaches(&mut b.children, out);
        }
    }
    let mut pending = Vec::new();
    drain_body_attaches(&mut doc.bodies, &mut pending);
    for (parent_name, attaches) in pending {
        for att in attaches {
            let mut sub = attached_models
                .get(&att.model)
                .ok_or_else(|| ImportError::UnknownReference {
                    context: "attach model",
                    name: att.model.clone(),
                })?
                .clone();
            if doc_has_attaches(&sub) {
                resolve_mjcf_attaches_recursive(&mut sub, attached_models, depth + 1)?;
            }
            doc.attach_subdocument(
                Some(&parent_name),
                &sub,
                att.body.as_deref(),
                att.pose,
                att.prefix.as_deref(),
                att.suffix.as_deref(),
            )?;
        }
    }
    Ok(())
}

/// Enforce MJCF `<compiler boundmass="..." boundinertia="..." settotalmass="..."/>` (`N6`).
///
/// Any `boundmass` or `boundinertia` clamp emits an explicit [`RepairedInertiaRecord`]
/// and monotonically downgrades [`RobotImportReceipt::authority`] to `Estimated`.
fn apply_compiler_mass_inertia_overrides(
    links: &mut [Link],
    bound_mass: f64,
    bound_inertia: f64,
    set_total_mass: Option<f64>,
    receipt: &mut RobotImportReceipt,
) -> Result<(), ImportError> {
    if bound_mass > 0.0 || bound_inertia > 0.0 {
        for link in links.iter_mut() {
            let si = link.inertia();
            let orig_m = si.mass();
            let new_m = if bound_mass > 0.0 && orig_m < bound_mass {
                bound_mass
            } else {
                orig_m
            };
            let eig = jacobi_symmetric_3x3(si.inertia_com()).map_err(|source| {
                ImportError::MeshInertia {
                    link: link.name().to_string(),
                    source,
                }
            })?;
            let orig_p = eig.moments;
            let mut new_p = orig_p;
            let mut inertia_clamped = false;
            if bound_inertia > 0.0 {
                for p in &mut new_p {
                    if *p < bound_inertia {
                        *p = bound_inertia;
                        inertia_clamped = true;
                    }
                }
            }
            let mass_clamped = new_m != orig_m;
            if mass_clamped || inertia_clamped {
                let new_tensor = if inertia_clamped {
                    // Reconstruct `R * diag(new_p) * R^T` from Jacobi eigenvectors `eig.axes`.
                    let v = eig.axes.m;
                    let mut m = [0.0_f64; 9];
                    for r in 0..3 {
                        for c in 0..3 {
                            m[r * 3 + c] = v[r * 3] * new_p[0] * v[c * 3]
                                + v[r * 3 + 1] * new_p[1] * v[c * 3 + 1]
                                + v[r * 3 + 2] * new_p[2] * v[c * 3 + 2];
                        }
                    }
                    symmetrize_mat3(Mat3 { m })
                } else {
                    si.inertia_com()
                };
                let repaired_si = SpatialInertia::new(new_m, si.center_of_mass(), new_tensor)?;
                link.set_inertia(repaired_si);
                receipt.repaired_inertias.push(RepairedInertiaRecord {
                    link_name: link.name().to_string(),
                    original_principal: orig_p,
                    repaired_principal: new_p,
                    policy: "BoundMassInertia",
                });
                receipt.authority.downgrade_to_estimated(format!(
                    "compiler boundmass/boundinertia clamped link '{}' (mass {orig_m} -> {new_m})",
                    link.name()
                ));
            }
        }
    }
    if let Some(target_total) = set_total_mass {
        if !(target_total.is_finite() && target_total > 0.0) {
            return Err(ImportError::InvalidOption(
                "compiler settotalmass must be finite and strictly positive",
            ));
        }
        let current_total: f64 = links.iter().map(|l| l.inertia().mass()).sum();
        if current_total > 0.0 {
            let scale = target_total / current_total;
            for link in links.iter_mut() {
                let si = link.inertia();
                let mut m = si.inertia_com().m;
                for v in &mut m {
                    *v *= scale;
                }
                let scaled_si =
                    SpatialInertia::new(si.mass() * scale, si.center_of_mass(), Mat3 { m })?;
                link.set_inertia(scaled_si);
            }
        }
    }
    Ok(())
}
