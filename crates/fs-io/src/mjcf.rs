#![forbid(unsafe_code)]
//! Quarantined pure-Rust MJCF subset importer targeting MuJoCo Menagerie robot
//! and scene descriptions.
//!
//! Layer: L2 (`MORPH`). Emits neutral pure-data AST structs ([`MjcfDocument`])
//! plus an auditable [`RobotImportReceipt`] with explicit `fs-qty` SI dimension
//! bindings (matching `/tmp/mujoco/src/xml/mjcf.schema`'s `Q`/`F` transmission-
//! conjugate duality and sign-dependent `solref`).
//!
//! Zero external crates, zero `HashMap`/`HashSet`, zero `.mul_add` / FMA, and
//! zero hidden filesystem traversal (`<include>` resolves only against
//! caller-provided `virtual_files`).

use crate::asset_cache::{
    AssetPathError, resolve_asset_uri, strip_asset_path_validated, validate_asset_subdir,
    validate_relative_asset_path,
};
use crate::urdf::{
    AttributeDimensionRecord, ImportFormat, InertiaFromGeom, ParseMode, ResolvedAssetRecord,
    RobotImportReceipt, canonical_quat_wxyz,
};
use crate::xml::{XmlElement, XmlError, XmlLimits, XmlSpan, parse_xml_bytes_with_limits};
use core::fmt;
use fs_math::det;
use fs_qty::{
    Acceleration, Density, Dimensionless, Dims, Energy, Force, Length, Mass, Time, Velocity,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

/// Default upper bound on `<replicate count="..."/>` expansion.
pub const DEFAULT_MAX_REPLICATE_COUNT: usize = 4096;
/// Default upper bound on `<include>` nesting depth.
pub const DEFAULT_MAX_INCLUDE_DEPTH: usize = 16;

const DEG_TO_RAD: f64 = core::f64::consts::PI / 180.0;

// ---------------------------------------------------------------------------
// fs-qty SI dimension mapping (Q/F transmission-conjugate duality)
// ---------------------------------------------------------------------------

/// Generalized-coordinate family distinguishing angular (`Q = 1 [rad]`) from
/// translational (`Q = L [m]`) joints and transmissions (`mjcf.schema:86-88`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransmissionKind {
    /// Angular coordinate (`Q = 1 [rad]`, conjugate `F = M L² T⁻² [N·m]`).
    Rotational,
    /// Linear coordinate (`Q = L [m]`, conjugate `F = M L T⁻² [N]`).
    Translational,
}

impl TransmissionKind {
    /// Stable lowercase descriptor for receipts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rotational => "rotational",
            Self::Translational => "translational",
        }
    }

    /// Coordinate dimension `Q` (`1` for rotational, `L` for translational).
    #[must_use]
    pub const fn q_dims(self) -> Dims {
        match self {
            Self::Rotational => Dimensionless::DIMS,
            Self::Translational => Length::DIMS,
        }
    }

    /// Conjugate generalized force dimension `F = M L² T⁻² Q⁻¹` (`N·m` vs `N`).
    #[must_use]
    pub const fn f_dims(self) -> Dims {
        match self {
            Self::Rotational => Energy::DIMS,
            Self::Translational => Force::DIMS,
        }
    }

    /// Generalized velocity dimension `Q T⁻¹` (`rad/s` vs `m/s`).
    #[must_use]
    pub const fn vel_dims(self) -> Dims {
        match self.q_dims().checked_minus(Time::DIMS) {
            Some(d) => d,
            None => Dims::NONE,
        }
    }

    /// Stiffness dimension `F Q⁻¹` (`N·m/rad` vs `N/m`).
    #[must_use]
    pub const fn stiffness_dims(self) -> Dims {
        match self.f_dims().checked_minus(self.q_dims()) {
            Some(d) => d,
            None => Dims::NONE,
        }
    }

    /// Linear viscous damping dimension `F Q⁻¹ T` (`N·m·s/rad` vs `N·s/m`).
    #[must_use]
    pub const fn damping_dims(self) -> Dims {
        match self.stiffness_dims().checked_plus(Time::DIMS) {
            Some(d) => d,
            None => Dims::NONE,
        }
    }

    /// Reflected inertia / armature dimension `F Q⁻¹ T²` (`kg·m²` vs `kg`).
    #[must_use]
    pub const fn armature_dims(self) -> Dims {
        match self.damping_dims().checked_plus(Time::DIMS) {
            Some(d) => d,
            None => Dims::NONE,
        }
    }

    /// Higher-order polynomial stiffness dimensions `[F Q⁻², F Q⁻³]` for `stiffnesspoly = [k1, k2]`.
    #[must_use]
    pub const fn stiffness_poly_dims(self) -> [Dims; 2] {
        let k1 = match self.stiffness_dims().checked_minus(self.q_dims()) {
            Some(d) => d,
            None => Dims::NONE,
        };
        let k2 = match k1.checked_minus(self.q_dims()) {
            Some(d) => d,
            None => Dims::NONE,
        };
        [k1, k2]
    }

    /// Higher-order odd-polynomial damping dimensions `[F (Q T⁻¹)⁻², F (Q T⁻¹)⁻³]` for `dampingpoly = [b1, b2]`.
    #[must_use]
    pub const fn damping_poly_dims(self) -> [Dims; 2] {
        let v = self.vel_dims();
        let b1 = match self.damping_dims().checked_minus(v) {
            Some(d) => d,
            None => Dims::NONE,
        };
        let b2 = match b1.checked_minus(v) {
            Some(d) => d,
            None => Dims::NONE,
        };
        [b1, b2]
    }
}

/// Rotational inertia SI dimension `M L²` `[kg·m²]`.
pub const INERTIA_DIMS: Dims = Dims([2, 1, 0, 0, 0, 0]);
/// Linear stiffness SI dimension `M T⁻²` `[N/m]`.
pub const LINEAR_STIFFNESS_DIMS: Dims = Dims([0, 1, -2, 0, 0, 0]);
/// Linear damping SI dimension `M T⁻¹` `[N·s/m]`.
pub const LINEAR_DAMPING_DIMS: Dims = Dims([0, 1, -1, 0, 0, 0]);
/// Angular acceleration SI dimension `T⁻²` `[rad/s²]`.
pub const ANGULAR_ACCEL_DIMS: Dims = Dims([0, 0, -2, 0, 0, 0]);
/// Angular velocity SI dimension `T⁻¹` `[rad/s]`.
pub const ANGULAR_VEL_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);
/// Angular momentum SI dimension `M L² T⁻¹` `[kg·m²/s]`.
pub const ANGULAR_MOMENTUM_DIMS: Dims = Dims([2, 1, -1, 0, 0, 0]);
/// Dynamic viscosity SI dimension `M L⁻¹ T⁻¹` `[Pa·s]`.
pub const VISCOSITY_DIMS: Dims = Dims([-1, 1, -1, 0, 0, 0]);
/// Magnetic flux density SI dimension `M T⁻² A⁻¹` `[T]`.
pub const MAGNETIC_DIMS: Dims = Dims([0, 1, -2, 0, -1, 0]);

/// Sign-dependent MuJoCo `solref` constraint reference parameter (`mjcf.schema:97`).
///
/// - Positive pair `(timeconst, dampratio)` -> standard damping-ratio parameterization `(T, 1)`.
/// - Non-positive pair `(-stiffness, -damping)` (not both zero) -> direct spring-damper form.
/// - Mixed signs `(+, -)` / `(-, +)` and `(0, 0)` are refused fail-closed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MjcfSolRef {
    /// Positive standard convention: `solref = [timeconst, dampratio]`.
    TimeConstDampRatio {
        /// Time constant `[s]` (`> 0`).
        timeconst_s: f64,
        /// Damping ratio `[1]` (`>= 0`).
        dampratio: f64,
    },
    /// Direct negative convention: XML `solref = [-stiffness, -damping]`.
    DirectStiffnessDamping {
        /// Non-negative stiffness magnitude (`-solref[0]`).
        stiffness: f64,
        /// Non-negative damping magnitude (`-solref[1]`).
        damping: f64,
    },
}

impl Default for MjcfSolRef {
    fn default() -> Self {
        Self::TimeConstDampRatio {
            timeconst_s: 0.02,
            dampratio: 1.0,
        }
    }
}

impl MjcfSolRef {
    /// Parse and validate a two-component MuJoCo `solref` pair.
    ///
    /// Returns `None` on non-finite values, `(0, 0)`, or mixed signs.
    #[must_use]
    pub fn from_raw(raw: [f64; 2]) -> Option<Self> {
        let [a, b] = raw;
        if !(a.is_finite() && b.is_finite()) {
            return None;
        }
        if a > 0.0 && b >= 0.0 {
            Some(Self::TimeConstDampRatio {
                timeconst_s: a,
                dampratio: b,
            })
        } else if a <= 0.0 && b <= 0.0 && (a < 0.0 || b < 0.0) {
            Some(Self::DirectStiffnessDamping {
                stiffness: if a == 0.0 { 0.0 } else { -a },
                damping: if b == 0.0 { 0.0 } else { -b },
            })
        } else {
            None
        }
    }

    /// Raw MJCF `[solref0, solref1]` pair preserving sign convention.
    #[must_use]
    pub const fn to_raw(self) -> [f64; 2] {
        match self {
            Self::TimeConstDampRatio {
                timeconst_s,
                dampratio,
            } => [timeconst_s, dampratio],
            Self::DirectStiffnessDamping { stiffness, damping } => [-stiffness, -damping],
        }
    }

    /// Per-component `mjcf.schema` SI dimensions: `(T, 1)` for standard mode,
    /// `(T⁻², T⁻¹)` (mass-normalized) for direct negative mode.
    #[must_use]
    pub const fn schema_dims(self) -> [Dims; 2] {
        match self {
            Self::TimeConstDampRatio { .. } => [Time::DIMS, Dimensionless::DIMS],
            Self::DirectStiffnessDamping { .. } => [ANGULAR_ACCEL_DIMS, ANGULAR_VEL_DIMS],
        }
    }

    /// Per-component physical contact SI dimensions (`(T, 1)` or `(N/m, N·s/m)`).
    #[must_use]
    pub const fn contact_dims(self) -> [Dims; 2] {
        match self {
            Self::TimeConstDampRatio { .. } => [Time::DIMS, Dimensionless::DIMS],
            Self::DirectStiffnessDamping { .. } => [LINEAR_STIFFNESS_DIMS, LINEAR_DAMPING_DIMS],
        }
    }
}

/// Look up exact `fs-qty` SI dimensions for a numeric MJCF attribute using
/// `mjcf.schema`'s `Q`/`F` transmission-conjugate duality.
#[must_use]
pub fn lookup_mjcf_attribute_dims(
    element: &str,
    attribute: &str,
    transmission: TransmissionKind,
) -> Option<Vec<Dims>> {
    let d = match (element, attribute) {
        ("option", "timestep") => vec![Time::DIMS],
        ("option", "gravity") => vec![Acceleration::DIMS; 3],
        ("option", "wind") => vec![Velocity::DIMS; 3],
        ("option", "density") => vec![Density::DIMS],
        ("option", "viscosity") => vec![VISCOSITY_DIMS],
        ("option", "magnetic") => vec![MAGNETIC_DIMS; 3],
        ("option", "impratio" | "tolerance" | "noslip_tolerance") => vec![Dimensionless::DIMS],
        ("option", "o_margin") => vec![Length::DIMS],
        ("body" | "geom" | "site" | "camera" | "frame" | "inertial", "pos") => {
            vec![Length::DIMS; 3]
        }
        ("body", "gravcomp") => vec![Dimensionless::DIMS],
        ("inertial", "mass") | ("geom", "mass") => vec![Mass::DIMS],
        ("inertial", "diaginertia") => vec![INERTIA_DIMS; 3],
        ("inertial", "fullinertia") => vec![INERTIA_DIMS; 6],
        ("joint", "pos") => vec![Length::DIMS; 3],
        ("joint", "axis") => vec![Dimensionless::DIMS; 3],
        ("joint", "range") => vec![transmission.q_dims(); 2],
        ("joint", "ref" | "springref" | "margin" | "springyield") => vec![transmission.q_dims()],
        ("joint", "stiffness") => vec![transmission.stiffness_dims()],
        ("joint", "stiffnesspoly") => transmission.stiffness_poly_dims().to_vec(),
        ("joint", "damping") => vec![transmission.damping_dims()],
        ("joint", "dampingpoly") => transmission.damping_poly_dims().to_vec(),
        ("joint", "armature") => vec![transmission.armature_dims()],
        ("joint", "frictionloss") => vec![transmission.f_dims()],
        ("joint", "actuatorfrcrange") => vec![transmission.f_dims(); 2],
        ("geom", "density") => vec![Density::DIMS],
        ("geom", "margin" | "gap") | ("pair", "margin" | "gap") => vec![Length::DIMS],
        ("geom", "friction") => vec![Dimensionless::DIMS, Length::DIMS, Length::DIMS],
        ("pair", "friction") => vec![
            Dimensionless::DIMS,
            Dimensionless::DIMS,
            Length::DIMS,
            Length::DIMS,
            Length::DIMS,
        ],
        ("geom", "fromto") | ("site", "fromto") => vec![Length::DIMS; 6],
        ("mesh", "scale") => vec![Length::DIMS; 3],
        ("camera", "fovy") => vec![Dimensionless::DIMS],
        ("camera", "ipd") => vec![Length::DIMS],
        ("actuator", "forcerange") => vec![transmission.f_dims(); 2],
        ("actuator", "lengthrange") => vec![transmission.q_dims(); 2],
        ("actuator", "armature") => vec![transmission.armature_dims()],
        ("actuator", "kp") => vec![transmission.stiffness_dims()],
        ("actuator", "kv") => vec![transmission.damping_dims()],
        ("actuator", "dampratio") => vec![Dimensionless::DIMS],
        ("actuator", "timeconst") => vec![Time::DIMS],
        ("tendon", "range" | "margin") => vec![transmission.q_dims()],
        ("tendon", "stiffness") => vec![transmission.stiffness_dims()],
        ("tendon", "damping") => vec![transmission.damping_dims()],
        ("tendon", "frictionloss") => vec![transmission.f_dims()],
        ("tendon", "armature") => vec![transmission.armature_dims()],
        ("equality", "distance") => vec![Length::DIMS],
        ("equality", "anchor") => vec![Length::DIMS; 3],
        ("equality", "torquescale") => vec![Length::DIMS],
        _ => return None,
    };
    Some(d)
}

/// Exact `fs-qty` SI output dimension for every MJCF robotics sensor type.
#[must_use]
pub fn sensor_output_dims(kind: MjcfSensorKind, transmission: TransmissionKind) -> Option<Dims> {
    Some(match kind {
        MjcfSensorKind::Touch | MjcfSensorKind::Force => Force::DIMS,
        MjcfSensorKind::Torque => Energy::DIMS,
        MjcfSensorKind::Accelerometer | MjcfSensorKind::FrameLinAcc => Acceleration::DIMS,
        MjcfSensorKind::Velocimeter
        | MjcfSensorKind::FrameLinVel
        | MjcfSensorKind::SubtreeLinVel => Velocity::DIMS,
        MjcfSensorKind::Gyro | MjcfSensorKind::BallAngVel | MjcfSensorKind::FrameAngVel => {
            ANGULAR_VEL_DIMS
        }
        MjcfSensorKind::FrameAngAcc => ANGULAR_ACCEL_DIMS,
        MjcfSensorKind::Magnetometer => MAGNETIC_DIMS,
        MjcfSensorKind::Rangefinder
        | MjcfSensorKind::FramePos
        | MjcfSensorKind::SubtreeCom
        | MjcfSensorKind::Distance
        | MjcfSensorKind::FromTo => Length::DIMS,
        MjcfSensorKind::CamProjection
        | MjcfSensorKind::BallQuat
        | MjcfSensorKind::FrameQuat
        | MjcfSensorKind::FrameXAxis
        | MjcfSensorKind::FrameYAxis
        | MjcfSensorKind::FrameZAxis
        | MjcfSensorKind::InsideSite
        | MjcfSensorKind::Normal => Dimensionless::DIMS,
        MjcfSensorKind::JointPos
        | MjcfSensorKind::TendonPos
        | MjcfSensorKind::ActuatorPos
        | MjcfSensorKind::JointLimitPos
        | MjcfSensorKind::TendonLimitPos => transmission.q_dims(),
        MjcfSensorKind::JointVel
        | MjcfSensorKind::TendonVel
        | MjcfSensorKind::ActuatorVel
        | MjcfSensorKind::JointLimitVel
        | MjcfSensorKind::TendonLimitVel => transmission.vel_dims(),
        MjcfSensorKind::ActuatorFrc
        | MjcfSensorKind::JointActuatorFrc
        | MjcfSensorKind::TendonActuatorFrc
        | MjcfSensorKind::JointLimitFrc
        | MjcfSensorKind::TendonLimitFrc => transmission.f_dims(),
        MjcfSensorKind::SubtreeAngMom => ANGULAR_MOMENTUM_DIMS,
        MjcfSensorKind::EPotential | MjcfSensorKind::EKinetic => Energy::DIMS,
        MjcfSensorKind::Clock => Time::DIMS,
        MjcfSensorKind::Contact
        | MjcfSensorKind::Tactile
        | MjcfSensorKind::User
        | MjcfSensorKind::Plugin => return None,
    })
}

// ---------------------------------------------------------------------------
// Options & Errors
// ---------------------------------------------------------------------------

/// Quarantine and parsing configuration for MJCF files.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfParseOptions {
    /// Hardened XML parser resource limits.
    pub xml_limits: XmlLimits,
    /// Strict (default) vs lenient preview handling of unrecognized tags/attributes.
    pub parse_mode: ParseMode,
    /// Optional base directory prepended to relative asset paths.
    pub base_dir: Option<PathBuf>,
    /// Caller-supplied ROS `package://<pkg>/...` roots (no hidden global env walk).
    pub package_roots: BTreeMap<String, PathBuf>,
    /// Allow missing ROS packages without failing (path traversal is STILL refused!).
    pub allow_unresolved_packages: bool,
    /// Optional virtual file map used to resolve `<include file="..."/>` deterministically.
    pub virtual_files: BTreeMap<String, String>,
    /// Maximum allowed `<replicate count="..."/>`.
    pub max_replicate_count: usize,
    /// Maximum `<include>` nesting depth.
    pub max_include_depth: usize,
}

impl Default for MjcfParseOptions {
    fn default() -> Self {
        Self {
            xml_limits: XmlLimits::default(),
            parse_mode: ParseMode::Strict,
            base_dir: None,
            package_roots: BTreeMap::new(),
            allow_unresolved_packages: false,
            virtual_files: BTreeMap::new(),
            max_replicate_count: DEFAULT_MAX_REPLICATE_COUNT,
            max_include_depth: DEFAULT_MAX_INCLUDE_DEPTH,
        }
    }
}

/// Structured refusal from quarantined MJCF parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MjcfError {
    /// Underlying XML parsing or XXE/limit refusal.
    Xml(XmlError),
    /// Root element was not `<mujoco>`.
    InvalidRoot {
        /// Found root tag.
        found: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Required attribute missing.
    MissingAttribute {
        /// Element tag.
        element: String,
        /// Missing attribute name.
        attribute: &'static str,
        /// Source span.
        at: XmlSpan,
    },
    /// Unrecognized element under [`ParseMode::Strict`].
    UnknownElement {
        /// Parent tag.
        parent: String,
        /// Offending child tag.
        element: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Unrecognized attribute under [`ParseMode::Strict`].
    UnknownAttribute {
        /// Element tag.
        element: String,
        /// Offending attribute name.
        attribute: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Invalid scalar, vector, enum, orientation, or mutually exclusive attributes.
    InvalidValue {
        /// Element tag.
        element: String,
        /// Attribute name.
        attribute: String,
        /// Diagnosis.
        detail: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Mixed-sign, zero, or non-finite `solref`.
    InvalidSolRef {
        /// Element tag.
        element: String,
        /// Attribute name (`solref`, `solreflimit`, etc.).
        attribute: String,
        /// Raw attribute string.
        raw: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Referenced `<default class="...">` does not exist or duplicate class declared.
    DefaultClass {
        /// Diagnosis.
        detail: String,
        /// Source span.
        at: XmlSpan,
    },
    /// Asset path or `package://` URI failed quarantine checks.
    AssetPath {
        /// Element tag.
        element: String,
        /// Source span.
        at: XmlSpan,
        /// Underlying path refusal.
        source: AssetPathError,
    },
    /// Resource cap exceeded (e.g. `<replicate count>` or `<include>` depth).
    ResourceBound {
        /// Bound name.
        what: &'static str,
        /// Configured ceiling.
        limit: usize,
        /// Source span.
        at: XmlSpan,
    },
}

impl From<XmlError> for MjcfError {
    fn from(err: XmlError) -> Self {
        Self::Xml(err)
    }
}

impl fmt::Display for MjcfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Xml(e) => write!(f, "MJCF XML error: {e}"),
            Self::InvalidRoot { found, at } => {
                write!(f, "MJCF root must be <mujoco>, found <{found}> at {at}")
            }
            Self::MissingAttribute {
                element,
                attribute,
                at,
            } => write!(
                f,
                "MJCF <{element}> missing required attribute {attribute:?} at {at}"
            ),
            Self::UnknownElement {
                parent,
                element,
                at,
            } => write!(
                f,
                "MJCF unknown element <{element}> inside <{parent}> at {at}"
            ),
            Self::UnknownAttribute {
                element,
                attribute,
                at,
            } => write!(
                f,
                "MJCF unknown attribute {attribute:?} on <{element}> at {at}"
            ),
            Self::InvalidValue {
                element,
                attribute,
                detail,
                at,
            } => write!(
                f,
                "MJCF invalid {attribute:?} on <{element}> at {at}: {detail}"
            ),
            Self::InvalidSolRef {
                element,
                attribute,
                raw,
                at,
            } => write!(
                f,
                "MJCF invalid sign-dependent {attribute}={raw:?} on <{element}> at {at} (must be both >0 or both <=0 and not (0,0))"
            ),
            Self::DefaultClass { detail, at } => {
                write!(f, "MJCF default class error at {at}: {detail}")
            }
            Self::AssetPath {
                element,
                at,
                source,
            } => write!(f, "MJCF unsafe asset path on <{element}> at {at}: {source}"),
            Self::ResourceBound { what, limit, at } => {
                write!(f, "MJCF resource bound exceeded ({what} > {limit}) at {at}")
            }
        }
    }
}

impl std::error::Error for MjcfError {}

// ---------------------------------------------------------------------------
// MJCF neutral pure-data AST
// ---------------------------------------------------------------------------

/// Angle unit declared by `<compiler angle="..."/>` (MuJoCo default = `Degree`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfAngleUnit {
    /// Degrees (MuJoCo default!).
    #[default]
    Degree,
    /// Radians.
    Radian,
}

impl MjcfAngleUnit {
    /// Convert an angle from compiler units into radians.
    #[must_use]
    pub fn to_radians(self, v: f64) -> f64 {
        match self {
            Self::Degree => v * DEG_TO_RAD,
            Self::Radian => v,
        }
    }
}

/// Tri-state `false | true | auto` flag (`mjcf.schema` `FalseTrueAuto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfLimited {
    /// Infer from `compiler.autolimits` and presence of `range`.
    #[default]
    Auto,
    /// Explicitly enabled.
    True,
    /// Explicitly disabled.
    False,
}

impl MjcfLimited {
    /// Resolve effective limited flag given `compiler.autolimits` and whether `range` was supplied.
    #[must_use]
    pub const fn resolve(self, auto_limits: bool, has_range: bool) -> bool {
        match self {
            Self::True => true,
            Self::False => false,
            Self::Auto => auto_limits && has_range,
        }
    }
}

/// Mesh inertia computation mode declared on `<asset><mesh inertia="..."/>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfMeshInertia {
    /// Convex hull (`C = 20`).
    Convex,
    /// Closed exact triangle mesh (`C = 20`).
    #[default]
    Exact,
    /// Thin surface shell (`C = 12`).
    Shell,
    /// Legacy unsigned tetrahedra (recorded explicitly; not defaulted).
    Legacy,
}

/// `<compiler>` settings with MuJoCo defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfCompiler {
    /// Angle unit (`Degree` by default in MuJoCo!).
    pub angle: MjcfAngleUnit,
    /// Coordinate convention (`"local"` or `"global"`).
    pub coordinate: String,
    /// Three-letter Euler sequence (default `"xyz"`).
    pub euler_seq: String,
    /// Validated `meshdir` relative subdirectory.
    pub mesh_dir: Option<String>,
    /// Validated `texturedir` relative subdirectory.
    pub texture_dir: Option<String>,
    /// Validated `assetdir` fallback relative subdirectory.
    pub asset_dir: Option<String>,
    /// Strip path prefix from mesh/texture files (`false` default in MJCF).
    pub strip_path: bool,
    /// Auto-enable limits whenever `range` is declared (`true` default in MuJoCo 3+/4+).
    pub auto_limits: bool,
    /// Geometric inertia inference policy (`Auto` default).
    pub inertia_from_geom: InertiaFromGeom,
    /// Optional inclusive geom group range `[lo, hi]` used for `inertiafromgeom`.
    pub inertia_group_range: Option<[i32; 2]>,
    /// Hint flag from XML (lowering STILL enforces fail-closed caller `InertiaRepairPolicy`!).
    pub balance_inertia: bool,
    /// Lower mass bound hint `[kg]`.
    pub bound_mass: f64,
    /// Lower inertia bound hint `[kg·m²]`.
    pub bound_inertia: f64,
    /// Fixed-body welding toggle (`true` default matching bead contract).
    pub fuse_static: bool,
    /// Discard non-colliding visual geoms (`false` default).
    pub discard_visual: bool,
    /// Optional `settotalmass` scale target `[kg]`.
    pub set_total_mass: Option<f64>,
    /// Optional `exactmeshinertia` legacy alias.
    pub exact_mesh_inertia: Option<bool>,
    /// Align free-joint root bodies to their principal inertial frames (`alignfree="true"`, default `false`).
    pub align_free: bool,
}

impl Default for MjcfCompiler {
    fn default() -> Self {
        Self {
            angle: MjcfAngleUnit::Degree,
            coordinate: "local".to_string(),
            euler_seq: "xyz".to_string(),
            mesh_dir: None,
            texture_dir: None,
            asset_dir: None,
            strip_path: false,
            auto_limits: true,
            inertia_from_geom: InertiaFromGeom::Auto,
            inertia_group_range: None,
            balance_inertia: false,
            bound_mass: 0.0,
            bound_inertia: 0.0,
            fuse_static: true,
            discard_visual: false,
            set_total_mass: None,
            exact_mesh_inertia: None,
            align_free: false,
        }
    }
}

/// `<option>` simulation parameters in coherent SI units.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfOption {
    /// Time step `[s]` (default `0.002`).
    pub timestep_s: f64,
    /// Gravity vector `[m/s²]` (default `[0, 0, -9.81]`).
    pub gravity_m_s2: [f64; 3],
    /// Wind velocity `[m/s]`.
    pub wind_m_s: [f64; 3],
    /// Magnetic field `[T]`.
    pub magnetic_t: [f64; 3],
    /// Medium density `[kg/m³]`.
    pub density_kg_m3: f64,
    /// Medium dynamic viscosity `[Pa·s]`.
    pub viscosity_pa_s: f64,
    /// Integrator keyword (`"Euler"`, `"RK4"`, `"implicit"`, `"implicitfast"`, `"implicitfull"`).
    pub integrator: String,
    /// Friction cone (`"pyramidal"` or `"elliptic"`).
    pub cone: String,
    /// Constraint solver (`"PGS"`, `"CG"`, `"Newton"`).
    pub solver: String,
    /// Solver iterations (default `100`).
    pub iterations: usize,
    /// Line-search iterations (default `50`).
    pub ls_iterations: usize,
    /// Relative solver tolerance (default `1e-8`).
    pub tolerance: f64,
    /// Line-search slope tolerance (default `0.01`).
    pub ls_tolerance: f64,
    /// Normal-to-friction impedance ratio (default `1.0`).
    pub impratio: f64,
    /// No-slip outer post-solver / proximal iteration budget (default `0`, disabled).
    pub noslip_iterations: usize,
    /// No-slip stopping tolerance (default `1e-6`).
    pub noslip_tolerance: f64,
    /// Optional override contact margin `[m]`.
    pub o_margin: Option<f64>,
    /// Optional override `solref`.
    pub o_solref: Option<MjcfSolRef>,
    /// Optional override `solimp`.
    pub o_solimp: Option<[f64; 5]>,
    /// Optional override 5-component contact friction `[slide1, slide2, spin, roll1, roll2]`.
    pub o_friction: Option<[f64; 5]>,
    /// Optional `<flag .../>` boolean switches.
    pub flags: BTreeMap<String, String>,
}

impl MjcfOption {
    /// Returns `true` when `<option><flag ipc="enable"/></option>` is explicitly set (`Q1`).
    #[must_use]
    pub fn ipc_enabled(&self) -> bool {
        self.flags.get("ipc").is_some_and(|v| v == "enable")
    }
}

impl Default for MjcfOption {
    fn default() -> Self {
        Self {
            timestep_s: 0.002,
            gravity_m_s2: [0.0, 0.0, -9.81],
            wind_m_s: [0.0, 0.0, 0.0],
            magnetic_t: [0.0, -0.5, 0.0],
            density_kg_m3: 0.0,
            viscosity_pa_s: 0.0,
            integrator: "Euler".to_string(),
            cone: "pyramidal".to_string(),
            solver: "Newton".to_string(),
            iterations: 100,
            ls_iterations: 50,
            tolerance: 1.0e-8,
            ls_tolerance: 0.01,
            impratio: 1.0,
            noslip_iterations: 0,
            noslip_tolerance: 1.0e-6,
            o_margin: None,
            o_solref: None,
            o_solimp: None,
            o_friction: None,
            flags: BTreeMap::new(),
        }
    }
}

/// One parsed `<default>` class node in the inheritance hierarchy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MjcfDefaultClass {
    /// Class identifier (`"main"` for the unnamed root `<default>`).
    pub name: String,
    /// Parent class name (`None` for `"main"`).
    pub parent: Option<String>,
    /// Raw attribute defaults grouped by element tag (`tag -> (attr -> value)`).
    pub defaults: BTreeMap<String, BTreeMap<String, String>>,
}

/// `<extension><plugin plugin="..."><instance name="..."><config .../></instance></plugin></extension>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MjcfPluginInstance {
    /// Registered plugin identifier (e.g. `"mujoco.sdf.bowl"`, `"mujoco.sdf.torus"`).
    pub plugin: String,
    /// Instance name referenced by `<plugin instance="..."/>` on `<geom>` or `<mesh>`.
    pub name: String,
    /// Ordered key-value `<config key="..." value="..."/>` parameters.
    pub config: BTreeMap<String, String>,
}

/// `<asset><mesh .../></asset>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfMeshAsset {
    /// Asset name (explicit or derived from file stem).
    pub name: String,
    /// Optional raw `file` attribute.
    pub file: Option<String>,
    /// Optional validated resolved path.
    pub resolved_path: Option<PathBuf>,
    /// Mesh scaling `[sx, sy, sz]` (default `[1, 1, 1]`).
    pub scale: [f64; 3],
    /// Reference origin offset before scaling.
    pub refpos: [f64; 3],
    /// Reference quaternion `[w, x, y, z]`.
    pub refquat: [f64; 4],
    /// Mesh inertia mode (`exact`, `shell`, `convex`, `legacy`).
    pub inertia: MjcfMeshInertia,
    /// Inline vertex coordinates `[x, y, z]` (if declared via `vertex="..."`).
    pub vertices: Vec<[f64; 3]>,
    /// Inline triangle indices `[i0, i1, i2]` (if declared via `face="..."`).
    pub faces: Vec<[u32; 3]>,
    /// Optional `maxhullvert`.
    pub max_hull_vert: Option<usize>,
    /// Optional `<plugin instance="..."/>` reference (e.g. MuJoCo SDF plugins).
    pub plugin_instance: Option<String>,
    /// Optional procedural mesh builtin name (e.g. `"plate"`, `"wedge"`, `"hemisphere"`,
    /// `"sphere"`, `"supersphere"`, `"supertorus"`, `"cone"`, `"grid"`, `"box"`,
    /// `"cylinder"`, `"ellipsoid"`, `"square"`, `"disc"`).
    pub builtin: Option<String>,
    /// Optional numeric parameter list for `builtin`.
    pub params: Vec<f64>,
    /// Whether this mesh is referenced by any colliding geom, convex-inertia geom, or
    /// deformable contact surface (MuJoCo `8563410` `needhull` optimization; visual-only
    /// meshes leave `need_hull == false` so expensive convex-hull compilation is skipped).
    pub need_hull: bool,
    /// Whether this mesh is referenced by an SDF geom or carries an SDF plugin instance.
    pub need_sdf: bool,
}

/// `<asset><hfield .../></asset>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfHfieldAsset {
    /// Asset name.
    pub name: String,
    /// Optional raw `file` attribute.
    pub file: Option<String>,
    /// Optional validated resolved path.
    pub resolved_path: Option<PathBuf>,
    /// Grid row count.
    pub nrow: Option<usize>,
    /// Grid column count.
    pub ncol: Option<usize>,
    /// `[radius_x, radius_y, elevation_z, base_z]` `[m]`.
    pub size: [f64; 4],
    /// Optional inline elevation samples.
    pub elevation: Vec<f64>,
}

/// `<asset><material .../></asset>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfMaterialAsset {
    /// Material name.
    pub name: String,
    /// RGBA color (default `[1, 1, 1, 1]`).
    pub rgba: [f64; 4],
    /// Optional texture asset reference.
    pub texture: Option<String>,
    /// Specular reflectance.
    pub specular: Option<f64>,
    /// Shininess.
    pub shininess: Option<f64>,
    /// Reflectance.
    pub reflectance: Option<f64>,
    /// Emission.
    pub emission: Option<f64>,
    /// Metallic factor.
    pub metallic: Option<f64>,
    /// Roughness factor.
    pub roughness: Option<f64>,
    /// Optional 2D texture repeat `[rx, ry]` (`texrepeat`).
    pub texrepeat: Option<[f64; 2]>,
}

/// `<asset><texture .../></asset>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfTextureAsset {
    /// Texture name.
    pub name: String,
    /// Texture type (`"2d"`, `"cube"`, `"skybox"`).
    pub tex_type: String,
    /// Optional raw file path.
    pub file: Option<String>,
    /// Optional validated resolved path.
    pub resolved_path: Option<PathBuf>,
    /// Optional procedural builtin (`"checker"`, `"gradient"`, `"flat"`).
    pub builtin: Option<String>,
    /// Optional `rgb1`.
    pub rgb1: Option<[f64; 3]>,
    /// Optional `rgb2`.
    pub rgb2: Option<[f64; 3]>,
    /// Optional dimensions.
    pub width: Option<usize>,
    /// Optional height.
    pub height: Option<usize>,
}

/// Collected `<asset>` library.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MjcfAssets {
    /// Mesh assets in declaration order.
    pub meshes: Vec<MjcfMeshAsset>,
    /// Heightfield assets.
    pub hfields: Vec<MjcfHfieldAsset>,
    /// Material assets.
    pub materials: Vec<MjcfMaterialAsset>,
    /// Texture assets.
    pub textures: Vec<MjcfTextureAsset>,
}

/// Rigid pose `(pos [m], unit quat [w, x, y, z])`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MjcfPose {
    /// Position `[x, y, z]` `[m]`.
    pub pos: [f64; 3],
    /// Canonical unit quaternion `[w, x, y, z]` (`w >= 0`).
    pub quat: [f64; 4],
}

impl Default for MjcfPose {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

impl MjcfPose {
    /// Compose `self * rhs` (applying `rhs` first).
    #[must_use]
    pub fn compose(self, rhs: Self) -> Self {
        let rotated = quat_rotate_vec3(self.quat, rhs.pos);
        Self {
            pos: [
                self.pos[0] + rotated[0],
                self.pos[1] + rotated[1],
                self.pos[2] + rotated[2],
            ],
            quat: canonical_quat_wxyz(quat_mul(self.quat, rhs.quat)),
        }
    }
}

/// Parsed `<inertial>` inside an MJCF `<body>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MjcfInertial {
    /// Inertial frame pose relative to owning body (`pos` `[m]`, unit `quat`).
    pub pose: MjcfPose,
    /// Mass `[kg]` (`>= 0`).
    pub mass_kg: f64,
    /// Optional diagonal inertia in inertial frame `[Ixx, Iyy, Izz]` `[kg·m²]`.
    pub diag_inertia: Option<[f64; 3]>,
    /// Optional full inertia in canonical upper-triangle order `[ixx, ixy, ixz, iyy, iyz, izz]`
    /// (converted from MuJoCo's XML `[ixx, iyy, izz, ixy, ixz, iyz]` order!).
    pub full_inertia_upper: Option<[f64; 6]>,
}

/// MJCF `<joint type="..."/>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfJointType {
    /// 1-DoF rotational hinge (MuJoCo default!).
    #[default]
    Hinge,
    /// 1-DoF translational slide.
    Slide,
    /// 3-DoF spherical ball joint.
    Ball,
    /// 6-DoF root floating joint.
    Free,
}

impl MjcfJointType {
    /// Associated transmission-conjugate family (`Slide` -> `Translational`, else `Rotational`).
    #[must_use]
    pub const fn transmission_kind(self) -> TransmissionKind {
        match self {
            Self::Slide => TransmissionKind::Translational,
            Self::Hinge | Self::Ball | Self::Free => TransmissionKind::Rotational,
        }
    }
}

/// Parsed `<joint>` or `<freejoint>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfJoint {
    /// Optional joint name.
    pub name: Option<String>,
    /// Joint kind (`Hinge` default).
    pub joint_type: MjcfJointType,
    /// Active default class name if any.
    pub class_name: Option<String>,
    /// Joint anchor in body frame `[m]`.
    pub pos: [f64; 3],
    /// Joint axis in body frame (default `[0, 0, 1]`).
    pub axis: [f64; 3],
    /// Effective boolean limit enable after resolving `limited` and `compiler.autolimits`.
    pub limited: bool,
    /// Raw tri-state `limited`.
    pub limited_raw: MjcfLimited,
    /// Optional range converted to SI (`[rad]` for `Hinge`/`Ball`, `[m]` for `Slide`).
    pub range: Option<[f64; 2]>,
    /// Reference position `qpos0` in SI (`[rad]` or `[m]`).
    pub reference: f64,
    /// Spring rest position in SI (`[rad]` or `[m]`).
    pub spring_ref: f64,
    /// Passive stiffness `F Q⁻¹`.
    pub stiffness: f64,
    /// Higher-order polynomial spring stiffness `[k1, k2]` (`F Q⁻²`, `F Q⁻³`, `jnt_stiffnesspoly`).
    pub stiffness_poly: [f64; 2],
    /// Linear viscous damping `F Q⁻¹ T`.
    pub damping: f64,
    /// Odd-polynomial viscous damping `[b1, b2]` (`F (Q T⁻¹)⁻²`, `F (Q T⁻¹)⁻³`, `jnt_dampingpoly`).
    pub damping_poly: [f64; 2],
    /// Optional elastic-plastic spring yield threshold in SI `Q` (`[rad]` or `[m]`, `jnt_springyield`).
    pub spring_yield: Option<f64>,
    /// Reflected rotor inertia `F Q⁻¹ T²`.
    pub armature: f64,
    /// Dry Coulomb friction loss `F`.
    pub frictionloss: f64,
    /// Unilateral limit activation margin `Q`.
    pub margin: f64,
    /// Optional sign-dependent limit `solref`.
    pub solref_limit: Option<MjcfSolRef>,
    /// Optional limit `solimp`.
    pub solimp_limit: Option<[f64; 5]>,
    /// Optional sign-dependent friction `solref`.
    pub solref_friction: Option<MjcfSolRef>,
    /// Optional friction `solimp`.
    pub solimp_friction: Option<[f64; 5]>,
    /// Optional joint actuator force clamping range `F`.
    pub actuator_frc_range: Option<[f64; 2]>,
    /// Whether `actuatorfrclimited` is effectively active.
    pub actuator_frc_limited: bool,
    /// Route gravity compensation through actuator forces (`actuatorgravcomp`).
    pub actuator_gravcomp: bool,
    /// Optional `<freejoint align="true|false|auto"/>` (`None` = `"auto"`).
    pub align_free: Option<bool>,
    /// Group ID.
    pub group: i32,
    /// Explicit SI coordinate dimension `Q`.
    pub q_dims: Dims,
    /// Explicit SI conjugate force dimension `F`.
    pub f_dims: Dims,
}

/// MJCF `<geom type="..."/>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfGeomType {
    /// Infinite plane.
    Plane,
    /// Heightfield terrain.
    Hfield,
    /// Sphere (MuJoCo default!).
    #[default]
    Sphere,
    /// Capsule along local `z`.
    Capsule,
    /// Ellipsoid.
    Ellipsoid,
    /// Cylinder along local `z`.
    Cylinder,
    /// Axis-aligned box (half-extents!).
    Box,
    /// Triangle mesh asset.
    Mesh,
    /// Signed distance field plugin/asset.
    Sdf,
}

/// Parsed `<geom>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfGeom {
    /// Optional geom name.
    pub name: Option<String>,
    /// Geometry type.
    pub geom_type: MjcfGeomType,
    /// Active default class name if any.
    pub class_name: Option<String>,
    /// Pose relative to owning body (already incorporates `fromto` and `<frame>` if used).
    pub pose: MjcfPose,
    /// Half-size parameters `[s0, s1, s2]` `[m]` (meaning follows MuJoCo per `geom_type`).
    pub size: [f64; 3],
    /// Number of size parameters supplied.
    pub size_len: usize,
    /// Original `fromto` endpoints if authored.
    pub fromto: Option<[f64; 6]>,
    /// Collision bitmask (default `1`).
    pub contype: u32,
    /// Collision affinity bitmask (default `1`).
    pub conaffinity: u32,
    /// Contact dimension `1 | 3 | 4 | 6` (default `3`).
    pub condim: u8,
    /// Display/collision group (default `0`).
    pub group: i32,
    /// Contact priority (default `0`).
    pub priority: i32,
    /// Friction `[slide, spin, roll]` (`[1, m, m]`, default `[1.0, 0.005, 0.0001]`).
    pub friction: [f64; 3],
    /// Optional full 5-tuple anisotropic friction `[slide1, slide2, spin, roll1, roll2]`
    /// preserved for lossless live-model copyback and pair overrides.
    pub friction_5tuple: Option<[f64; 5]>,
    /// Contact mixing weight.
    pub solmix: f64,
    /// Sign-dependent `solref`.
    pub solref: MjcfSolRef,
    /// Contact impedance `[d0, dwidth, width, midpoint, power]`.
    pub solimp: [f64; 5],
    /// Activation margin `[m]`.
    pub margin: f64,
    /// Detection gap `[m]`.
    pub gap: f64,
    /// Nonnegative translated-cone contact adhesion pull `[N]` (MuJoCo `geom/adhesion`, default `0.0`).
    pub adhesion: f64,
    /// Explicit mass override `[kg]` (takes precedence over `density` when `Some`).
    pub mass: Option<f64>,
    /// Density `[kg/m³]` (default `1000.0`).
    pub density: f64,
    /// Thin-shell inertia flag (`shellinertia="true"`).
    pub shell_inertia: bool,
    /// Optional material reference name.
    pub material: Option<String>,
    /// Optional RGBA override.
    pub rgba: Option<[f64; 4]>,
    /// Optional mesh asset name (for `MjcfGeomType::Mesh`).
    pub mesh: Option<String>,
    /// Optional heightfield asset name (for `MjcfGeomType::Hfield`).
    pub hfield: Option<String>,
    /// Optional `<plugin instance="..."/>` reference (for `MjcfGeomType::Sdf`).
    pub plugin_instance: Option<String>,
    /// Local-frame 6D moving surface velocity `[vx, vy, vz, wx, wy, wz]` (`[m/s, rad/s]`)
    /// for conveyor belts, powered rollers, and spinning turntables (MuJoCo `geom_surfacevel`).
    pub surface_vel: [f64; 6],
    /// Whether this geom uses MuJoCo's ellipsoid fluid interaction model (`fluidshape="ellipsoid"`).
    pub fluid_shape_ellipsoid: bool,
    /// Ellipsoid fluid coefficients `[blunt_drag, slender_drag, angular_drag, kutta_lift, magnus_lift]`
    /// (MuJoCo default `[0.5, 0.25, 1.5, 1.0, 1.0]`).
    pub fluid_coef: [f64; 5],
}

/// Parsed `<site>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfSite {
    /// Optional site name.
    pub name: Option<String>,
    /// Shape type (default `Sphere`).
    pub site_type: MjcfGeomType,
    /// Pose relative to owning body.
    pub pose: MjcfPose,
    /// Half-sizes `[m]`.
    pub size: [f64; 3],
    /// Optional `fromto`.
    pub fromto: Option<[f64; 6]>,
    /// Group ID.
    pub group: i32,
    /// Optional material reference.
    pub material: Option<String>,
    /// Optional RGBA.
    pub rgba: Option<[f64; 4]>,
    /// Optional mesh asset name (for `SiteShape::Mesh` / `<site type="mesh" mesh="..."/>`).
    pub mesh: Option<String>,
}

/// Camera projection family matching MuJoCo `<camera projection="..."/>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfCameraProjection {
    /// Standard perspective pinhole projection (optional Brown–Conrady distortion).
    #[default]
    Perspective,
    /// Parallel orthographic projection (`fovy_rad` carries vertical extent `[m]`).
    Orthographic,
    /// Kannala–Brandt equidistant fisheye projection (`projection="fisheye"`).
    Fisheye,
}

impl MjcfCameraProjection {
    /// Canonical lowercase MJCF attribute token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Perspective => "perspective",
            Self::Orthographic => "orthographic",
            Self::Fisheye => "fisheye",
        }
    }
}

/// Parsed `<camera>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfCamera {
    /// Optional camera name.
    pub name: Option<String>,
    /// Tracking mode (`"fixed"`, `"track"`, `"trackcom"`, `"targetbody"`, `"targetbodycom"`).
    pub mode: String,
    /// Pose relative to owning body.
    pub pose: MjcfPose,
    /// Vertical field of view `[rad]` for perspective/fisheye cameras (converted via
    /// `compiler.angle`, default `45°`), or vertical extent `[m]` when `orthographic == true`
    /// (unscaled, matching MuJoCo `cam_fovy`).
    pub fovy_rad: f64,
    /// Inter-pupilary distance `[m]`.
    pub ipd_m: f64,
    /// Optional target body name.
    pub target: Option<String>,
    /// Optional resolution `[width, height]`.
    pub resolution: Option<[u32; 2]>,
    /// Orthographic camera toggle (`projection == MjcfCameraProjection::Orthographic`).
    pub orthographic: bool,
    /// Projection model (`perspective` | `orthographic` | `fisheye`).
    pub projection: MjcfCameraProjection,
    /// Optional 8-coefficient lens distortion (`[k1, k2, p1, p2, k3, k4, k5, k6]` for
    /// Brown–Conrady pinhole or `[k1..k8]` for Kannala–Brandt fisheye).
    pub distortion: Option<[f64; 8]>,
    /// Optional space-separated VLA output modality hint (e.g. `"rgb depth flow"`).
    pub output: Option<String>,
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
}

/// Light emission family matching MuJoCo `<light type="..."/>` / `directional="..."`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfLightType {
    /// Focused cone spotlight (`type="spot"`, MuJoCo default when `directional="false"`).
    #[default]
    Spot,
    /// Infinite parallel directional light (`type="directional"` or `directional="true"`).
    Directional,
    /// Omnidirectional point light (`type="point"`).
    Point,
}

impl MjcfLightType {
    /// Canonical lowercase MJCF attribute token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Spot => "spot",
            Self::Directional => "directional",
            Self::Point => "point",
        }
    }
}

/// Parsed `<light>` inside `<worldbody>` or `<body>` (`R2`).
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfLight {
    /// Optional light name.
    pub name: Option<String>,
    /// Tracking mode (`"fixed"`, `"track"`, `"trackcom"`, `"targetbody"`, `"targetbodycom"`).
    pub mode: String,
    /// Optional target body name for tracking modes.
    pub target: Option<String>,
    /// Light emission family (`Spot`, `Directional`, `Point`).
    pub light_type: MjcfLightType,
    /// Local position `[x, y, z]` `[m]` relative to owning body (or world).
    pub pos: [f64; 3],
    /// Local emission direction `[dx, dy, dz]` (from light toward scene; default `[0, 0, -1]`).
    pub dir: [f64; 3],
    /// Active toggle (default `true`).
    pub active: bool,
    /// Cast hard shadows toggle (default `true`).
    pub castshadow: bool,
    /// Diffuse RGB color `[0..1]` (default `[0.7, 0.7, 0.7]`).
    pub diffuse: [f64; 3],
    /// Ambient RGB contribution `[0..1]` (default `[0.0, 0.0, 0.0]`).
    pub ambient: [f64; 3],
    /// Specular RGB color `[0..1]` (default `[0.3, 0.3, 0.3]`).
    pub specular: [f64; 3],
    /// Quadratic distance attenuation `[const, linear, quad]` (default `[1.0, 0.0, 0.0]`).
    pub attenuation: [f64; 3],
    /// Spotlight half-angle cutoff `[deg]` (default `45.0`).
    pub cutoff_deg: f64,
    /// Spotlight angular falloff exponent (default `10.0`).
    pub exponent: f64,
    /// Optional photometric intensity scale (default `1.0`).
    pub intensity: f64,
    /// Optional soft-shadow bulb radius `[m]` (default `0.02`).
    pub bulbradius: f64,
    /// Optional finite light range `[m]` (`0.0` = unbounded).
    pub range: f64,
}

impl Default for MjcfLight {
    fn default() -> Self {
        Self {
            name: None,
            mode: "fixed".to_string(),
            target: None,
            light_type: MjcfLightType::Spot,
            pos: [0.0, 0.0, 0.0],
            dir: [0.0, 0.0, -1.0],
            active: true,
            castshadow: true,
            diffuse: [0.7, 0.7, 0.7],
            ambient: [0.0, 0.0, 0.0],
            specular: [0.3, 0.3, 0.3],
            attenuation: [1.0, 0.0, 0.0],
            cutoff_deg: 45.0,
            exponent: 10.0,
            intensity: 1.0,
            bulbradius: 0.02,
            range: 0.0,
        }
    }
}

/// One bone binding inside `<skin><bone .../></skin>` (`Q4`).
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfSkinBone {
    /// Bound MJCF body name.
    pub body: String,
    /// Bind-pose world position `[m]`.
    pub bindpos: [f64; 3],
    /// Bind-pose world unit quaternion `[w, x, y, z]`.
    pub bindquat: [f64; 4],
    /// Bound skin vertex indices.
    pub vertid: Vec<u32>,
    /// Linear blend skinning weights aligned with `vertid`.
    pub vertweight: Vec<f64>,
}

/// Parsed visual Linear Blend Skinning `<skin>` declaration (`Q4`, zero physics DOFs).
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfSkin {
    /// Skin asset name.
    pub name: String,
    /// Optional binary `.skn` file reference.
    pub file: Option<String>,
    /// Optional resolved asset path.
    pub resolved_path: Option<PathBuf>,
    /// Optional `<asset><material>` name.
    pub material: Option<String>,
    /// Display RGBA tint (default `[0.5, 0.5, 0.5, 1.0]`).
    pub rgba: [f64; 4],
    /// Outward vertex-normal inflation offset `[m]` (default `0.0`).
    pub inflate: f64,
    /// Visual group index (default `0`).
    pub group: i32,
    /// Inline rest vertices `[x0, y0, z0, ...]`.
    pub vertex: Vec<f64>,
    /// Inline UV texture coordinates `[u0, v0, ...]`.
    pub texcoord: Vec<f64>,
    /// Inline triangle vertex indices `[i0, i1, i2, ...]`.
    pub face: Vec<u32>,
    /// Bone bindings.
    pub bones: Vec<MjcfSkinBone>,
}

/// Pure-data `<attach>` descriptor for modular MJCF composition.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfAttach {
    /// Referenced attached model name.
    pub model: String,
    /// Optional referenced body name inside `model`.
    pub body: Option<String>,
    /// Optional name prefix.
    pub prefix: Option<String>,
    /// Optional name suffix.
    pub suffix: Option<String>,
    /// Composed pose from enclosing `<frame>`/`<replicate>`.
    pub pose: MjcfPose,
}

/// Procedural or mesh geometry generator type for MJCF `<flexcomp type="...">`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfFlexCompType {
    /// Regular 1D/2D/3D lattice grid (`type="grid"`, default).
    #[default]
    Grid,
    /// Volumetric or shell box (`type="box"`).
    Box,
    /// Volumetric or shell cylinder (`type="cylinder"`).
    Cylinder,
    /// Volumetric or shell ellipsoid (`type="ellipsoid"`).
    Ellipsoid,
    /// 2D square patch (`type="square"`).
    Square,
    /// 2D circular disc (`type="disc"`).
    Disc,
    /// 1D closed loop (`type="circle"`).
    Circle,
    /// External or asset mesh (`type="mesh"`).
    Mesh,
    /// Gmsh `.msh` mesh (`type="gmsh"`).
    Gmsh,
    /// Explicit inline `point` + `element` arrays (`type="direct"`).
    Direct,
}

impl MjcfFlexCompType {
    /// Canonical MuJoCo XML attribute value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Grid => "grid",
            Self::Box => "box",
            Self::Cylinder => "cylinder",
            Self::Ellipsoid => "ellipsoid",
            Self::Square => "square",
            Self::Disc => "disc",
            Self::Circle => "circle",
            Self::Mesh => "mesh",
            Self::Gmsh => "gmsh",
            Self::Direct => "direct",
        }
    }
}

/// Degree-of-freedom parameterization for MJCF `<flexcomp dof="...">`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfFlexDof {
    /// Every vertex carries independent 3-DOF translation (`dof="full"`, default).
    #[default]
    Full,
    /// Radial shell DOFs around a pinned center (`dof="radial"`).
    Radial,
    /// Coarse trilinear hex-cage interpolation (`dof="trilinear"`, K5 `FlexInterpCage`).
    Trilinear,
    /// Coarse triquadratic 27-node hex-cage interpolation (`dof="quadratic"`).
    Quadratic,
    /// 2D planar interpolation (`dof="2d"`).
    TwoD,
}

impl MjcfFlexDof {
    /// Canonical MuJoCo XML attribute value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Radial => "radial",
            Self::Trilinear => "trilinear",
            Self::Quadratic => "quadratic",
            Self::TwoD => "2d",
        }
    }
}

/// 2D shell elasticity mode for `<flexcomp><elasticity elastic2d="..."/></flexcomp>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfFlexElastic2d {
    /// No 2D shell elasticity (`"none"`, default).
    #[default]
    None,
    /// Bending only (`"bend"`).
    Bend,
    /// Membrane stretching only (`"stretch"`).
    Stretch,
    /// Both membrane stretching and bending (`"both"`).
    Both,
}

impl MjcfFlexElastic2d {
    /// Canonical MuJoCo XML attribute value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Bend => "bend",
            Self::Stretch => "stretch",
            Self::Both => "both",
        }
    }
}

/// Self-collision acceleration mode for `<flexcomp><contact selfcollide="..."/></flexcomp>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfFlexSelfCollide {
    /// No self-collision (`"none"`).
    None,
    /// Brute-force narrowphase (`"narrow"`).
    Narrow,
    /// Midphase BVH (`"bvh"`).
    Bvh,
    /// Sweep-and-prune (`"sap"`).
    Sap,
    /// Automatic selection (`"auto"`, default).
    #[default]
    Auto,
}

impl MjcfFlexSelfCollide {
    /// Canonical MuJoCo XML attribute value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Narrow => "narrow",
            Self::Bvh => "bvh",
            Self::Sap => "sap",
            Self::Auto => "auto",
        }
    }
}

/// Edge-constraint mode for `<flexcomp><edge equality="..."/></flexcomp>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfFlexEdgeEquality {
    /// No edge equality constraints (`"false"`, default).
    #[default]
    False,
    /// Edge-length equality constraints (`"true"`).
    True,
    /// Volumetric / strain equality constraints (`"strain"`).
    Strain,
}

impl MjcfFlexEdgeEquality {
    /// Canonical MuJoCo XML attribute value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::False => "false",
            Self::True => "true",
            Self::Strain => "strain",
        }
    }
}

/// Continuum elasticity parameters inside `<flexcomp><elasticity .../></flexcomp>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MjcfFlexElasticity {
    /// Young's modulus `E` `[Pa]` (`>= 0`).
    pub young: f64,
    /// Poisson's ratio `nu` (`-1 < nu < 0.5`).
    pub poisson: f64,
    /// Optional explicit shear modulus `[Pa]` (`>= 0`, `0` = derive from `young`/`poisson`).
    pub shear: f64,
    /// Rayleigh / Kelvin-Voigt material damping `[s]` (`>= 0`).
    pub damping: f64,
    /// Optional 2D shell thickness `[m]` (`> 0` when set).
    pub thickness: Option<f64>,
    /// 2D shell elasticity mode.
    pub elastic2d: MjcfFlexElastic2d,
    /// Optional elastic-plastic yield strain `[stretch_yield, bend_yield]` (dimensionless,
    /// each `>= 0`; `0` disables plasticity on that channel; MuJoCo `<elasticity yield="..."/>`).
    pub stress_yield: Option<[f64; 2]>,
}

impl Default for MjcfFlexElasticity {
    fn default() -> Self {
        Self {
            young: 0.0,
            poisson: 0.0,
            shear: 0.0,
            damping: 0.0,
            thickness: None,
            elastic2d: MjcfFlexElastic2d::None,
            stress_yield: None,
        }
    }
}

/// One-sided or double-sided adhesion gating for AL-IPC deformable flexes (`20a2a58`, `Q1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MjcfAdhesionSide {
    /// Both faces of a 2D shell are sticky (`adhesionside="both"`, default).
    #[default]
    Both,
    /// Only the positive-normal face is sticky (`adhesionside="pos"`).
    Pos,
    /// Only the negative-normal face is sticky (`adhesionside="neg"`).
    Neg,
}

impl MjcfAdhesionSide {
    /// Canonical lowercase MJCF attribute token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::Pos => "pos",
            Self::Neg => "neg",
        }
    }
}

/// Contact parameters inside `<flexcomp><contact .../></flexcomp>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MjcfFlexContact {
    /// Contact bitmask `contype` (default `1`).
    pub contype: u32,
    /// Contact affinity bitmask `conaffinity` (default `1`).
    pub conaffinity: u32,
    /// Contact dimensionality (`1 | 3 | 4 | 6`, default `3`).
    pub condim: u8,
    /// Contact priority (default `0`).
    pub priority: i32,
    /// Friction triple `[slide, spin, roll]` (default `[1.0, 0.005, 0.0001]`).
    pub friction: [f64; 3],
    /// Contact solver reference `solref`.
    pub solref: MjcfSolRef,
    /// Contact solver impedance `solimp`.
    pub solimp: [f64; 5],
    /// Contact activation margin `[m]` (default `0.0`).
    pub margin: f64,
    /// Contact detection gap `[m]` (default `0.0`).
    pub gap: f64,
    /// Self-collision mode (default `Auto`).
    pub selfcollide: MjcfFlexSelfCollide,
    /// Passive penalty contact mode (MuJoCo 4.x `passive="true"`, K6 `flex_passive_contact`).
    pub passive: bool,
    /// Internal-element contact flag (default `true`).
    pub internal: bool,
    /// Number of active outer layers for 3D flex contact (default `1`).
    pub activelayers: i32,
    /// Cohesive peak normal adhesion stress `sigma` `[Pa]` (`adhesion >= 0`, `20a2a58`, `Q1`).
    pub adhesion: f64,
    /// One-sided or double-sided adhesion gating for 2D shells (`adhesionside`, `20a2a58`, `Q1`).
    pub adhesionside: MjcfAdhesionSide,
}

impl Default for MjcfFlexContact {
    fn default() -> Self {
        Self {
            contype: 1,
            conaffinity: 1,
            condim: 3,
            priority: 0,
            friction: [1.0, 0.005, 0.0001],
            solref: MjcfSolRef::default(),
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            margin: 0.0,
            gap: 0.0,
            selfcollide: MjcfFlexSelfCollide::Auto,
            passive: false,
            internal: true,
            activelayers: 1,
            adhesion: 0.0,
            adhesionside: MjcfAdhesionSide::Both,
        }
    }
}

/// Edge-constraint and spring parameters inside `<flexcomp><edge .../></flexcomp>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MjcfFlexEdge {
    /// Edge equality mode (`false | true | strain`).
    pub equality: MjcfFlexEdgeEquality,
    /// Edge spring stiffness `[N/m]` (`>= 0`).
    pub stiffness: f64,
    /// Edge spring damping `[N·s/m]` (`>= 0`).
    pub damping: f64,
    /// Edge equality solver reference `solref`.
    pub solref: MjcfSolRef,
    /// Edge equality solver impedance `solimp`.
    pub solimp: [f64; 5],
}

impl Default for MjcfFlexEdge {
    fn default() -> Self {
        Self {
            equality: MjcfFlexEdgeEquality::False,
            stiffness: 0.0,
            damping: 0.0,
            solref: MjcfSolRef::default(),
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
        }
    }
}

/// One `<pin .../>` child of `<flexcomp>`, fixing vertices/nodes to the parent body.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MjcfFlexPin {
    /// Explicit vertex/node indices.
    pub id: Vec<u32>,
    /// Inclusive `[start, end]` index ranges (flattened pairs).
    pub range: Vec<u32>,
    /// Explicit grid coordinates (`dim`-tuples `[ix, iy]` or `[ix, iy, iz]`).
    pub grid: Vec<u32>,
    /// Inclusive grid box ranges (`2*dim`-tuples `[ix0, iy0, iz0, ix1, iy1, iz1]`).
    pub gridrange: Vec<u32>,
}

/// Parsed MJCF `<flexcomp>` deformable body specification (MuJoCo 3.x / 4.x).
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfFlexComp {
    /// Required flexcomp name (suffixed if expanded inside `<replicate>`).
    pub name: String,
    /// Geometry generator / source type.
    pub comp_type: MjcfFlexCompType,
    /// Pose relative to parent body (or world), composed with enclosing `<frame>`/`<replicate>`.
    pub pose: MjcfPose,
    /// Procedural vertex counts `[nx, ny, nz]` (default `[10, 10, 10]`).
    pub count: [usize; 3],
    /// Optional coarse interpolation cell counts `[cx, cy, cz]` for `trilinear`/`quadratic` DOFs.
    pub cellcount: Option<[usize; 3]>,
    /// Procedural grid spacing `[dx, dy, dz]` `[m]` (default `[0.02, 0.02, 0.02]`).
    pub spacing: [f64; 3],
    /// Mesh/direct geometry scale `[sx, sy, sz]` (default `[1, 1, 1]`).
    pub scale: [f64; 3],
    /// Optional origin point `[m]` (required by MuJoCo for 3D surface `type="mesh"` from `file`).
    pub origin: Option<[f64; 3]>,
    /// Total deformable mass `[kg]` (`> 0`, default `1.0`).
    pub mass: f64,
    /// Vertex inertia box half-size `[m]` (`> 0`, default `0.005`).
    pub inertiabox: f64,
    /// Element topological dimensionality (`1` = cable, `2` = shell, `3` = tet solid; default `2`).
    pub dim: u8,
    /// Element collision capsule/tet radius `[m]` (`>= 0`, default `0.005`).
    pub radius: f64,
    /// Kinematic DOF parameterization (`full | radial | trilinear | quadratic | 2d`).
    pub dof: MjcfFlexDof,
    /// Whether all vertices are welded rigidly (`rigid="true"`).
    pub rigid: bool,
    /// Flat-skin visual flag.
    pub flatskin: bool,
    /// Visual/collision group index (default `0`).
    pub group: i32,
    /// Display RGBA color (default `[0.5, 0.5, 0.5, 1.0]`).
    pub rgba: [f64; 4],
    /// Optional `<asset><material>` name.
    pub material: Option<String>,
    /// Optional external mesh/gmsh asset path (`file="..."`).
    pub file: Option<String>,
    /// Optional `<asset><mesh>` name (`mesh="..."`).
    pub mesh: Option<String>,
    /// Inline vertex positions `[x0, y0, z0, ...]` (`type="direct"`).
    pub point: Vec<f64>,
    /// Inline element vertex indices (`dim + 1` per element).
    pub element: Vec<u32>,
    /// Inline UV texture coordinates (`2` per vertex).
    pub texcoord: Vec<f64>,
    /// Optional `<elasticity .../>` child.
    pub elasticity: Option<MjcfFlexElasticity>,
    /// Optional `<contact .../>` child.
    pub contact: Option<MjcfFlexContact>,
    /// Optional `<edge .../>` child.
    pub edge: Option<MjcfFlexEdge>,
    /// Zero or more `<pin .../>` children.
    pub pins: Vec<MjcfFlexPin>,
}

/// One recursive `<body>` node in the MJCF kinematic tree.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfBody {
    /// Body name (explicit or deterministic synthetic name if unnamed).
    pub name: String,
    /// Pose relative to parent body (or world).
    pub pose: MjcfPose,
    /// Optional `childclass`.
    pub childclass: Option<String>,
    /// Mocap body flag.
    pub mocap: bool,
    /// Per-body gravity compensation fraction.
    pub gravcomp: f64,
    /// Optional explicit `<inertial>`.
    pub inertial: Option<MjcfInertial>,
    /// Joints declared directly on this body (`0` = fixed, `1` = standard, `>=2` = composite).
    pub joints: Vec<MjcfJoint>,
    /// Geoms attached to this body.
    pub geoms: Vec<MjcfGeom>,
    /// Sites attached to this body.
    pub sites: Vec<MjcfSite>,
    /// Cameras attached to this body.
    pub cameras: Vec<MjcfCamera>,
    /// Lights attached to this body (`R2`).
    pub lights: Vec<MjcfLight>,
    /// Pure-data `<attach>` references inside this body.
    pub attaches: Vec<MjcfAttach>,
    /// Deformable `<flexcomp>` specifications attached to this body.
    pub flexcomps: Vec<MjcfFlexComp>,
    /// Direct child bodies (already expanded from `<frame>` and `<replicate>`).
    pub children: Vec<MjcfBody>,
}

/// `<contact><pair .../></contact>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfContactPair {
    /// Optional pair name.
    pub name: Option<String>,
    /// First geom name.
    pub geom1: String,
    /// Second geom name.
    pub geom2: String,
    /// Contact dimension (`1 | 3 | 4 | 6`, default `3`).
    pub condim: u8,
    /// Five-component friction `[slide1, slide2, spin, roll1, roll2]`.
    pub friction: [f64; 5],
    /// Sign-dependent normal `solref`.
    pub solref: MjcfSolRef,
    /// Optional tangential friction `solref`.
    pub solref_friction: Option<MjcfSolRef>,
    /// Contact impedance `[d0, dwidth, width, midpoint, power]`.
    pub solimp: [f64; 5],
    /// Activation margin `[m]`.
    pub margin: f64,
    /// Detection gap `[m]`.
    pub gap: f64,
    /// Nonnegative translated-cone contact adhesion pull `[N]` (MuJoCo `pair/adhesion`, default `0.0`).
    pub adhesion: f64,
}

/// `<contact><exclude .../></contact>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MjcfContactExclude {
    /// Optional exclude rule name.
    pub name: Option<String>,
    /// First body name.
    pub body1: String,
    /// Second body name.
    pub body2: String,
}

/// `<equality>` constraint variants.
#[derive(Debug, Clone, PartialEq)]
pub enum MjcfEqualityKind {
    /// Spherical point coincidence (`<connect>`).
    Connect {
        /// First body name (optional if `site1` given).
        body1: Option<String>,
        /// Second body name (`None` = world).
        body2: Option<String>,
        /// Optional first site name.
        site1: Option<String>,
        /// Optional second site name.
        site2: Option<String>,
        /// Anchor point `[m]`.
        anchor: Option<[f64; 3]>,
    },
    /// Six-row rigid frame weld (`<weld>`).
    Weld {
        /// First body name.
        body1: Option<String>,
        /// Second body name (`None` = world).
        body2: Option<String>,
        /// Optional first site name.
        site1: Option<String>,
        /// Optional second site name.
        site2: Option<String>,
        /// Anchor point `[m]`.
        anchor: Option<[f64; 3]>,
        /// Optional relative pose `[px, py, pz, qw, qx, qy, qz]`.
        relpose: Option<[f64; 7]>,
        /// Rotational weight `torquescale` (default `1.0`).
        torquescale: f64,
    },
    /// Euclidean distance constraint (`<distance>`).
    Distance {
        /// First geom or body name.
        geom1: Option<String>,
        /// Second geom or body name.
        geom2: Option<String>,
        /// Optional target distance `[m]`.
        distance: Option<f64>,
    },
    /// Quartic scalar-joint polynomial coupling (`<joint>`).
    Joint {
        /// Dependent joint name.
        joint1: String,
        /// Optional independent joint name (`None` locks `joint1`).
        joint2: Option<String>,
        /// Polynomial coefficients `[c0, c1, c2, c3, c4]` (default `[0, 1, 0, 0, 0]`).
        polycoef: [f64; 5],
    },
    /// Quartic tendon polynomial coupling (`<tendon>`).
    Tendon {
        /// Dependent tendon name.
        tendon1: String,
        /// Optional independent tendon name.
        tendon2: Option<String>,
        /// Polynomial coefficients `[c0, c1, c2, c3, c4]`.
        polycoef: [f64; 5],
    },
    /// Flex edge-length preservation equality (`<flex flex="..."/>`, MuJoCo `mjEQ_FLEX`, `Q2`).
    Flex {
        /// Referenced `<flexcomp name="..."/>`.
        flex: String,
    },
    /// Interpolated flex corotational strain equality (`<flexstrain flex="..."/>`, MuJoCo `mjEQ_FLEXSTRAIN`, `Q2`).
    FlexStrain {
        /// Referenced `<flexcomp name="..."/>`.
        flex: String,
    },
}

/// One parsed `<equality>` constraint.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfEquality {
    /// Optional constraint name.
    pub name: Option<String>,
    /// Initial activation flag (default `true`).
    pub active: bool,
    /// Sign-dependent `solref`.
    pub solref: MjcfSolRef,
    /// Impedance parameters.
    pub solimp: [f64; 5],
    /// Constraint family and targets.
    pub kind: MjcfEqualityKind,
}

/// One term inside `<tendon><fixed>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfFixedTendonJoint {
    /// Referenced joint name.
    pub joint: String,
    /// Linear coupling coefficient.
    pub coef: f64,
}

/// One routing entry inside `<tendon><spatial>`.
#[derive(Debug, Clone, PartialEq)]
pub enum MjcfSpatialTendonNode {
    /// Via-point `<site site="..."/>`.
    Site {
        /// Site name.
        site: String,
    },
    /// Wrapping `<geom geom="..." sidesite="..."/>`.
    Geom {
        /// Geom name.
        geom: String,
        /// Optional side site disambiguator.
        sidesite: Option<String>,
    },
    /// Branch `<pulley divisor="..."/>`.
    Pulley {
        /// Positive divisor.
        divisor: f64,
    },
}

/// Fixed vs spatial tendon path.
#[derive(Debug, Clone, PartialEq)]
pub enum MjcfTendonKind {
    /// Linear joint combination `<fixed>`.
    Fixed {
        /// Joint terms.
        joints: Vec<MjcfFixedTendonJoint>,
    },
    /// Routed 3D path `<spatial>`.
    Spatial {
        /// Visual rope radius `[m]`.
        width: f64,
        /// Ordered routing nodes.
        nodes: Vec<MjcfSpatialTendonNode>,
    },
}

/// Parsed `<tendon>` entry.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfTendon {
    /// Optional tendon name.
    pub name: Option<String>,
    /// Whether length limit is active.
    pub limited: bool,
    /// Optional `[lo, hi]` length range.
    pub range: Option<[f64; 2]>,
    /// Passive stiffness.
    pub stiffness: f64,
    /// Passive linear damping.
    pub damping: f64,
    /// Dry friction loss.
    pub frictionloss: f64,
    /// Reflected inertia.
    pub armature: f64,
    /// Optional spring rest length `[lo, hi]` (`[-1, -1]` in MuJoCo means auto).
    pub springlength: Option<[f64; 2]>,
    /// Limit margin.
    pub margin: f64,
    /// Optional limit `solref`.
    pub solref_limit: Option<MjcfSolRef>,
    /// Optional limit `solimp`.
    pub solimp_limit: Option<[f64; 5]>,
    /// Optional friction `solref`.
    pub solref_friction: Option<MjcfSolRef>,
    /// Optional friction `solimp`.
    pub solimp_friction: Option<[f64; 5]>,
    /// Group ID.
    pub group: i32,
    /// Tendon topology.
    pub kind: MjcfTendonKind,
}

/// All D1 actuator presets plus `dcmotor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MjcfActuatorKind {
    /// `<general>`
    General,
    /// `<motor>`
    Motor,
    /// `<position>`
    Position,
    /// `<velocity>`
    Velocity,
    /// `<intvelocity>`
    IntVelocity,
    /// `<damper>`
    Damper,
    /// `<cylinder>`
    Cylinder,
    /// `<muscle>`
    Muscle,
    /// `<adhesion>`
    Adhesion,
    /// `<dcmotor>`
    DcMotor,
    /// `<plugin>` (e.g. `mujoco.pid`)
    Plugin,
}

/// Transmission target of an actuator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MjcfActuatorTarget {
    /// `<... joint="name"/>`
    Joint(String),
    /// `<... jointinparent="name"/>`
    JointInParent(String),
    /// `<... tendon="name"/>`
    Tendon(String),
    /// `<... site="name"/>` (with optional `refsite`)
    Site {
        /// Actuated site.
        site: String,
        /// Optional reference frame site.
        refsite: Option<String>,
    },
    /// `<... body="name"/>` (e.g. adhesion)
    Body(String),
    /// `<... cranksite="name" slidersite="name"/>`
    SliderCrank {
        /// Crank site name.
        cranksite: String,
        /// Slider site name.
        slidersite: String,
    },
}

/// Parsed `<actuator>` entry retaining full raw/typed parameters for downstream adapters.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfActuator {
    /// Preset tag kind.
    pub kind: MjcfActuatorKind,
    /// Optional actuator name.
    pub name: Option<String>,
    /// Active default class name if any.
    pub class_name: Option<String>,
    /// Transmission target.
    pub target: MjcfActuatorTarget,
    /// Gear vector (up to 6 entries, default `[1, 0, 0, 0, 0, 0]`).
    pub gear: [f64; 6],
    /// Effective `ctrllimited`.
    pub ctrl_limited: bool,
    /// Optional control clamp `[lo, hi]`.
    pub ctrl_range: Option<[f64; 2]>,
    /// Effective `forcelimited`.
    pub force_limited: bool,
    /// Optional force clamp `[lo, hi]`.
    pub force_range: Option<[f64; 2]>,
    /// Effective `actlimited`.
    pub act_limited: bool,
    /// Activation clamp `[lo, hi]`.
    pub act_range: Option<[f64; 2]>,
    /// Look-ahead activation flag (`actearly="true"`): force evaluates `a_{k+1}` instead of `a_k`.
    pub act_early: bool,
    /// Optional actuator-side armature (reflected via `armature * gear[0]^2`).
    pub armature: f64,
    /// Dynamics type (`"none"`, `"integrator"`, `"filter"`, `"filterexact"`, `"muscle"`, `"dcmotor"`, `"user"`).
    pub dyn_type: Option<String>,
    /// Gain type (`"fixed"`, `"affine"`, `"muscle"`, `"user"`).
    pub gain_type: Option<String>,
    /// Bias type (`"none"`, `"affine"`, `"muscle"`, `"user"`).
    pub bias_type: Option<String>,
    /// Raw `dynprm`.
    pub dyn_prm: Vec<f64>,
    /// Raw `gainprm`.
    pub gain_prm: Vec<f64>,
    /// Raw `biasprm`.
    pub bias_prm: Vec<f64>,
    /// Shortcut `kp` (`position` / `intvelocity`).
    pub kp: Option<f64>,
    /// Shortcut `kv` (`position` / `velocity` / `damper`).
    pub kv: Option<f64>,
    /// Shortcut `dampratio`.
    pub dampratio: Option<f64>,
    /// Shortcut `timeconst`.
    pub timeconst: Option<f64>,
    /// Optional `inheritrange`.
    pub inherit_range: Option<f64>,
    /// Optional `cranklength` `[m]`.
    pub crank_length: Option<f64>,
    /// Optional `dcmotor` motor constant `K_t` `[N·m/A]` / `[V·s/rad]`.
    pub motor_const: Option<f64>,
    /// Optional second `dcmotor` motor constant `K_e` `[V·s/rad]` when `motorconst="Kt Ke"` has 2 values.
    pub motor_const_ke: Option<f64>,
    /// Optional `dcmotor` armature resistance `[Ω]`.
    pub resistance: Option<f64>,
    /// Optional `dcmotor` armature inductance `[H]`.
    pub inductance: Option<f64>,
    /// Optional `dcmotor` electrical time constant `t_e = L/R` `[s]` when `inductance="L te"` has 2 values.
    pub inductance_timeconst: Option<f64>,
    /// Optional actuator input signature string (e.g. `dcmotor` `input="voltage"|"pos"|"vel"|"ff"|"none"`).
    pub input: Option<String>,
    /// Optional MuJoCo 3.3+ control history ring capacity (`nsample`).
    pub nsample: Option<usize>,
    /// Optional MuJoCo 3.3+ control history interpolation (`"zoh"`, `"linear"`, `"cubic"`).
    pub interp: Option<String>,
    /// Optional MuJoCo 3.3+ control transport delay `[s]` (`>= 0`).
    pub delay_s: Option<f64>,
    /// Remaining validated preset numeric attributes (e.g. muscle/cylinder/dcmotor thermal/cogging/lugre).
    pub extra_params: BTreeMap<String, Vec<f64>>,
    /// Inferred transmission kind (`Rotational` or `Translational`) for `fs-qty` dims.
    pub transmission_kind: TransmissionKind,
    /// Conjugate force dimension `F`.
    pub force_dims: Dims,
    /// Group ID.
    pub group: i32,
    /// Optional inline plugin identifier (`<plugin plugin="mujoco.pid" .../>`).
    pub plugin: Option<String>,
    /// Optional `<extension><plugin><instance name="..."/>` reference (`instance="..."`).
    pub plugin_instance: Option<String>,
    /// Inline `<config key="..." value="..."/>` entries inside `<actuator><plugin>`.
    pub plugin_config: BTreeMap<String, String>,
}

/// All F1 robotics sensor types matching `mjcf.schema:1713-1760`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MjcfSensorKind {
    /// `<touch>`
    Touch,
    /// `<accelerometer>`
    Accelerometer,
    /// `<velocimeter>`
    Velocimeter,
    /// `<gyro>`
    Gyro,
    /// `<force>`
    Force,
    /// `<torque>`
    Torque,
    /// `<magnetometer>`
    Magnetometer,
    /// `<camprojection>`
    CamProjection,
    /// `<rangefinder>`
    Rangefinder,
    /// `<jointpos>`
    JointPos,
    /// `<jointvel>`
    JointVel,
    /// `<tendonpos>`
    TendonPos,
    /// `<tendonvel>`
    TendonVel,
    /// `<actuatorpos>`
    ActuatorPos,
    /// `<actuatorvel>`
    ActuatorVel,
    /// `<actuatorfrc>`
    ActuatorFrc,
    /// `<jointactuatorfrc>`
    JointActuatorFrc,
    /// `<tendonactuatorfrc>`
    TendonActuatorFrc,
    /// `<ballquat>`
    BallQuat,
    /// `<ballangvel>`
    BallAngVel,
    /// `<jointlimitpos>`
    JointLimitPos,
    /// `<jointlimitvel>`
    JointLimitVel,
    /// `<jointlimitfrc>`
    JointLimitFrc,
    /// `<tendonlimitpos>`
    TendonLimitPos,
    /// `<tendonlimitvel>`
    TendonLimitVel,
    /// `<tendonlimitfrc>`
    TendonLimitFrc,
    /// `<framepos>`
    FramePos,
    /// `<framequat>`
    FrameQuat,
    /// `<framexaxis>`
    FrameXAxis,
    /// `<frameyaxis>`
    FrameYAxis,
    /// `<framezaxis>`
    FrameZAxis,
    /// `<framelinvel>`
    FrameLinVel,
    /// `<frameangvel>`
    FrameAngVel,
    /// `<framelinacc>`
    FrameLinAcc,
    /// `<frameangacc>`
    FrameAngAcc,
    /// `<subtreecom>`
    SubtreeCom,
    /// `<subtreelinvel>`
    SubtreeLinVel,
    /// `<subtreeangmom>`
    SubtreeAngMom,
    /// `<insidesite>`
    InsideSite,
    /// `<distance>`
    Distance,
    /// `<normal>`
    Normal,
    /// `<fromto>`
    FromTo,
    /// `<contact>`
    Contact,
    /// `<e_potential>`
    EPotential,
    /// `<e_kinetic>`
    EKinetic,
    /// `<clock>`
    Clock,
    /// `<tactile>`
    Tactile,
    /// `<user>`
    User,
    /// `<plugin>` (e.g. `mujoco.sensor.touch_grid`)
    Plugin,
}

/// Parsed `<sensor>` entry with explicit `fs-qty` SI output dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfSensor {
    /// Sensor category.
    pub kind: MjcfSensorKind,
    /// Optional sensor name.
    pub name: Option<String>,
    /// Target object attribute (`site`, `joint`, `tendon`, `actuator`, `objname`, `body`, `geom1`, `camera`).
    pub target: Option<String>,
    /// Optional primary object type (`objtype`).
    pub objtype: Option<String>,
    /// Optional reference frame type (`reftype`).
    pub reftype: Option<String>,
    /// Optional reference frame name (`refname`, `camera`, `geom2`, `body2`, `subtree2`).
    pub refname: Option<String>,
    /// Optional output clamp `cutoff` (`>= 0`).
    pub cutoff: Option<f64>,
    /// Optional stochastic noise std metadata (kept outside physics stepping!).
    pub noise: Option<f64>,
    /// Optional contact/user sensor extra attributes in deterministic order.
    pub extra_attrs: BTreeMap<String, String>,
    /// Explicit `fs-qty` SI output dimension (`None` for custom/opaque sensors).
    pub output_dims: Option<Dims>,
    /// Optional inline plugin identifier (`<plugin plugin="mujoco.sensor.touch_grid" .../>`).
    pub plugin: Option<String>,
    /// Optional `<extension><plugin><instance name="..."/>` reference (`instance="..."`).
    pub plugin_instance: Option<String>,
    /// Inline `<config key="..." value="..."/>` entries inside `<sensor><plugin>`.
    pub plugin_config: BTreeMap<String, String>,
}

/// Parsed `<keyframe><key .../></keyframe>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfKeyframe {
    /// Optional keyframe name.
    pub name: Option<String>,
    /// Simulation time `[s]` (default `0.0`).
    pub time_s: f64,
    /// Generalized position vector `qpos`.
    pub qpos: Vec<f64>,
    /// Generalized velocity vector `qvel`.
    pub qvel: Vec<f64>,
    /// Actuator activation vector `act`.
    pub act: Vec<f64>,
    /// Control vector `ctrl`.
    pub ctrl: Vec<f64>,
    /// Mocap body positions.
    pub mpos: Vec<f64>,
    /// Mocap body quaternions.
    pub mquat: Vec<f64>,
}

/// `<custom><numeric name="..." size="..." data="..."/></custom>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfCustomNumeric {
    /// Entry name.
    pub name: String,
    /// Finite `f64` payload values (zero-padded to `size` if authored shorter).
    pub data: Vec<f64>,
}

/// `<custom><text name="..." data="..."/></custom>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MjcfCustomText {
    /// Entry name.
    pub name: String,
    /// String payload.
    pub data: String,
}

/// `<custom><tuple><element objtype="..." objname="..." prm="..."/></tuple></custom>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfCustomTupleElement {
    /// Referenced MuJoCo object type (e.g. `"body"`, `"joint"`, `"geom"`, `"site"`).
    pub objtype: String,
    /// Referenced object name.
    pub objname: String,
    /// Optional scalar real parameter (default `0.0`).
    pub prm: f64,
}

/// `<custom><tuple name="...">...</tuple></custom>`.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfCustomTuple {
    /// Tuple name.
    pub name: String,
    /// Ordered tuple elements.
    pub elements: Vec<MjcfCustomTupleElement>,
}

/// Parsed `<custom>` section (`<numeric>`, `<text>`, `<tuple>`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MjcfCustom {
    /// `<numeric>` entries in declaration order.
    pub numeric: Vec<MjcfCustomNumeric>,
    /// `<text>` entries in declaration order.
    pub text: Vec<MjcfCustomText>,
    /// `<tuple>` entries in declaration order.
    pub tuple: Vec<MjcfCustomTuple>,
}

impl MjcfCustom {
    /// Returns `true` when no `<numeric>`, `<text>`, or `<tuple>` entries exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.numeric.is_empty() && self.text.is_empty() && self.tuple.is_empty()
    }
}

/// Neutral pure-data MJCF AST emitted by `fs-io` with its provenance receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct MjcfDocument {
    /// Model name from `<mujoco model="...">`.
    pub model_name: String,
    /// Compiler configuration.
    pub compiler: MjcfCompiler,
    /// Simulation option block.
    pub option: MjcfOption,
    /// Parsed `<default>` class hierarchy (`class_name -> MjcfDefaultClass`).
    pub defaults: BTreeMap<String, MjcfDefaultClass>,
    /// Parsed `<extension><plugin><instance>` declarations (e.g. `mujoco.sdf.*`).
    pub plugin_instances: Vec<MjcfPluginInstance>,
    /// Assets library.
    pub assets: MjcfAssets,
    /// Static geoms declared directly inside `<worldbody>`.
    pub world_geoms: Vec<MjcfGeom>,
    /// Sites declared directly inside `<worldbody>`.
    pub world_sites: Vec<MjcfSite>,
    /// Cameras declared directly inside `<worldbody>`.
    pub world_cameras: Vec<MjcfCamera>,
    /// Lights declared directly inside `<worldbody>` (`R2`).
    pub world_lights: Vec<MjcfLight>,
    /// Top-level `<attach>` directives in `<worldbody>`.
    pub world_attaches: Vec<MjcfAttach>,
    /// Top-level deformable `<flexcomp>` specifications in `<worldbody>`.
    pub world_flexcomps: Vec<MjcfFlexComp>,
    /// Top-level kinematic bodies inside `<worldbody>`.
    pub bodies: Vec<MjcfBody>,
    /// Explicit `<contact><pair/>` overrides.
    pub contact_pairs: Vec<MjcfContactPair>,
    /// `<contact><exclude/>` pairs.
    pub contact_excludes: Vec<MjcfContactExclude>,
    /// `<equality>` constraints.
    pub equalities: Vec<MjcfEquality>,
    /// `<tendon>` specifications.
    pub tendons: Vec<MjcfTendon>,
    /// `<actuator>` specifications.
    pub actuators: Vec<MjcfActuator>,
    /// `<sensor>` specifications.
    pub sensors: Vec<MjcfSensor>,
    /// `<keyframe>` entries.
    pub keyframes: Vec<MjcfKeyframe>,
    /// `<custom>` numeric, text, and tuple metadata.
    pub custom: MjcfCustom,
    /// Visual Linear Blend Skinning `<skin>` declarations (`Q4`).
    pub skins: Vec<MjcfSkin>,
    /// Quarantine & provenance receipt including `fs-qty` dimension records.
    pub receipt: RobotImportReceipt,
}

/// Parse an MJCF XML string with [`MjcfParseOptions::default`].
pub fn parse_mjcf_str(xml: &str) -> Result<MjcfDocument, MjcfError> {
    parse_mjcf_bytes(xml.as_bytes(), &MjcfParseOptions::default())
}

/// Parse an MJCF XML string with explicit [`MjcfParseOptions`].
pub fn parse_mjcf_str_with_options(
    xml: &str,
    options: &MjcfParseOptions,
) -> Result<MjcfDocument, MjcfError> {
    parse_mjcf_bytes(xml.as_bytes(), options)
}

/// Parse raw MJCF XML bytes under quarantine with explicit [`MjcfParseOptions`].
#[allow(clippy::too_many_lines)]
pub fn parse_mjcf_bytes(
    bytes: &[u8],
    options: &MjcfParseOptions,
) -> Result<MjcfDocument, MjcfError> {
    let xml_doc = parse_xml_bytes_with_limits(bytes, options.xml_limits)?;
    let root = &xml_doc.root;
    if root.name != "mujoco" {
        return Err(MjcfError::InvalidRoot {
            found: root.name.clone(),
            at: root.span,
        });
    }
    let model_name = root.attr("model").unwrap_or("unnamed").to_string();
    let mut receipt = RobotImportReceipt::new(
        ImportFormat::Mjcf,
        bytes,
        model_name.clone(),
        options.parse_mode,
    );
    check_allowed_attrs_raw(root, &["model"], options.parse_mode, &mut receipt)?;

    // Expand <include file="..."/> recursively across all XML elements strictly
    // through caller virtual_files, rejecting cyclic include chains.
    let mut include_stack: BTreeSet<String> = BTreeSet::new();
    let top_children = expand_includes(&root.children, options, 0, "", &mut include_stack)?;

    // Pass 1: <compiler> and <option> and <default>.
    let mut compiler = MjcfCompiler::default();
    let mut option = MjcfOption::default();
    let mut defaults: BTreeMap<String, MjcfDefaultClass> = BTreeMap::new();
    defaults.insert(
        "main".to_string(),
        MjcfDefaultClass {
            name: "main".to_string(),
            parent: None,
            defaults: BTreeMap::new(),
        },
    );
    let mut recorded_dims: BTreeSet<(String, String, String)> = BTreeSet::new();

    for child in &top_children {
        match child.name.as_str() {
            "compiler" => {
                parse_compiler(child, &mut compiler, options.parse_mode, &mut receipt)?;
            }
            "option" => {
                parse_option(
                    child,
                    &mut option,
                    options.parse_mode,
                    &mut receipt,
                    &mut recorded_dims,
                )?;
            }
            "default" => {
                parse_default_block(child, None, &mut defaults, options.parse_mode, &mut receipt)?;
            }
            _ => {}
        }
    }

    // Pass 1b: <extension>.
    let mut plugin_instances = Vec::new();
    for child in &top_children {
        if child.name == "extension" {
            parse_extension_section(
                child,
                options.parse_mode,
                &mut plugin_instances,
                &mut receipt,
            )?;
        }
    }

    // Pass 2: <asset>.
    let mut assets = MjcfAssets::default();
    let mut skins = Vec::new();
    for child in &top_children {
        if child.name == "asset" {
            parse_asset_section(
                child,
                &compiler,
                &defaults,
                options,
                &mut assets,
                &mut skins,
                &mut receipt,
                &mut recorded_dims,
            )?;
        }
    }

    // Pass 3: <worldbody>.
    let mut world_geoms = Vec::new();
    let mut world_sites = Vec::new();
    let mut world_cameras = Vec::new();
    let mut world_lights = Vec::new();
    let mut world_attaches = Vec::new();
    let mut world_flexcomps = Vec::new();
    let mut bodies = Vec::new();
    let mut unnamed_body_counter = 0usize;
    let mut joint_tx_map: BTreeMap<String, TransmissionKind> = BTreeMap::new();
    let mut total_bodies = 0usize;
    let mut total_joints = 0usize;
    let mut total_geoms = 0usize;

    for child in &top_children {
        if child.name == "worldbody" {
            check_allowed_attrs_raw(child, &["childclass"], options.parse_mode, &mut receipt)?;
            let inherited = child.attr("childclass");
            if let Some(c) = inherited
                && !defaults.contains_key(c)
            {
                return Err(MjcfError::DefaultClass {
                    detail: format!("unknown childclass {c:?} on <worldbody>"),
                    at: child.span,
                });
            }
            let mut ctx = BodyParseCtx {
                compiler: &compiler,
                defaults: &defaults,
                options,
                receipt: &mut receipt,
                recorded_dims: &mut recorded_dims,
                unnamed_body_counter: &mut unnamed_body_counter,
                joint_tx_map: &mut joint_tx_map,
                total_bodies: &mut total_bodies,
                total_joints: &mut total_joints,
                total_geoms: &mut total_geoms,
            };
            parse_body_children(
                &child.children,
                MjcfPose::default(),
                inherited,
                "",
                &mut bodies,
                &mut world_geoms,
                &mut world_sites,
                &mut world_cameras,
                &mut world_lights,
                &mut world_attaches,
                &mut world_flexcomps,
                None,
                None,
                &mut ctx,
            )?;
        }
    }

    // Pass 4: <contact>, <equality>, <tendon>, <actuator>, <sensor>, <keyframe>.
    let mut contact_pairs = Vec::new();
    let mut contact_excludes = Vec::new();
    let mut equalities = Vec::new();
    let mut tendons = Vec::new();
    let mut tendon_tx_map: BTreeMap<String, TransmissionKind> = BTreeMap::new();
    let mut actuators = Vec::new();
    let mut actuator_tx_map: BTreeMap<String, TransmissionKind> = BTreeMap::new();
    let mut sensors = Vec::new();
    let mut keyframes = Vec::new();
    let mut custom = MjcfCustom::default();

    // Parse tendons before actuators/sensors so transmission kind propagates accurately.
    for child in &top_children {
        if child.name == "tendon" {
            parse_tendon_section(
                child,
                &compiler,
                &defaults,
                &joint_tx_map,
                options.parse_mode,
                &mut tendons,
                &mut tendon_tx_map,
                &mut receipt,
                &mut recorded_dims,
            )?;
        }
    }

    for child in &top_children {
        if child.name == "actuator" {
            parse_actuator_section(
                child,
                &compiler,
                &defaults,
                &joint_tx_map,
                &tendon_tx_map,
                options.parse_mode,
                &mut actuators,
                &mut actuator_tx_map,
                &mut receipt,
                &mut recorded_dims,
            )?;
        }
    }

    for child in &top_children {
        match child.name.as_str() {
            "compiler" | "option" | "default" | "extension" | "asset" | "worldbody" | "tendon"
            | "actuator" => {}
            "size" => {
                check_allowed_attrs_raw(
                    child,
                    &[
                        "memory",
                        "njmax",
                        "nconmax",
                        "nstack",
                        "nuserdata",
                        "nkey",
                        "nuser_body",
                        "nuser_jnt",
                        "nuser_geom",
                        "nuser_site",
                        "nuser_cam",
                        "nuser_tendon",
                        "nuser_actuator",
                        "nuser_sensor",
                    ],
                    options.parse_mode,
                    &mut receipt,
                )?;
            }
            "statistic" => {
                check_allowed_attrs_raw(
                    child,
                    &[
                        "meaninertia",
                        "meanmass",
                        "meansize",
                        "extent",
                        "center",
                    ],
                    options.parse_mode,
                    &mut receipt,
                )?;
            }
            "visual" => {
                // Visual styling hints (Menagerie scenes frequently include <visual>).
                check_allowed_attrs_raw(child, &[], options.parse_mode, &mut receipt)?;
                for sub in &child.children {
                    if !matches!(
                        sub.name.as_str(),
                        "global" | "quality" | "headlight" | "map" | "scale" | "rgba"
                    ) {
                        handle_unknown_element(
                            "visual",
                            sub,
                            options.parse_mode,
                            &mut receipt,
                            "unsupported child inside <visual>",
                        )?;
                    }
                }
            }
            "contact" => {
                parse_contact_section(
                    child,
                    &defaults,
                    options.parse_mode,
                    &mut contact_pairs,
                    &mut contact_excludes,
                    &mut receipt,
                    &mut recorded_dims,
                )?;
            }
            "equality" => {
                parse_equality_section(
                    child,
                    &defaults,
                    options.parse_mode,
                    &mut equalities,
                    &mut receipt,
                    &mut recorded_dims,
                )?;
            }
            "sensor" => {
                parse_sensor_section(
                    child,
                    &joint_tx_map,
                    &tendon_tx_map,
                    &actuator_tx_map,
                    options.parse_mode,
                    &mut sensors,
                    &mut receipt,
                    &mut recorded_dims,
                )?;
            }
            "keyframe" => {
                parse_keyframe_section(child, options.parse_mode, &mut keyframes, &mut receipt)?;
            }
            "custom" => {
                parse_custom_section(child, options.parse_mode, &mut custom, &mut receipt)?;
            }
            "skin" => {
                let skin = parse_mjcf_skin(child, &compiler, options, &mut receipt)?;
                skins.push(skin);
            }
            _ => handle_unknown_element(
                "mujoco",
                child,
                options.parse_mode,
                &mut receipt,
                "unsupported top-level MJCF element",
            )?,
        }
    }

    if compiler.discard_visual {
        let referenced = collect_referenced_geom_names(&contact_pairs, &tendons, &sensors);
        let retain_unreferenced_for_inertia = compiler.inertia_from_geom != InertiaFromGeom::False;
        let mut kept_world = Vec::with_capacity(world_geoms.len());
        for g in world_geoms {
            if is_discardable_visual_geom(&g, &referenced) {
                receipt.discarded_visual_geoms += 1;
                total_geoms = total_geoms.saturating_sub(1);
            } else {
                kept_world.push(g);
            }
        }
        world_geoms = kept_world;
        prune_body_visual_geoms(
            &mut bodies,
            &referenced,
            retain_unreferenced_for_inertia,
            compiler.inertia_from_geom == InertiaFromGeom::True,
            &mut total_geoms,
            &mut receipt.discarded_visual_geoms,
        );
    }

    // Populate MuJoCo 8563410 `need_hull` / `need_sdf` on each `<asset><mesh>` asset
    // based on actual geom/flexcomp references so visual-only meshes skip convex-hull build.
    {
        let mut hull_meshes: BTreeSet<String> = BTreeSet::new();
        let mut sdf_meshes: BTreeSet<String> = BTreeSet::new();
        let mut record_geom_mesh = |g: &MjcfGeom| {
            let Some(ref mname) = g.mesh else { return };
            match g.geom_type {
                MjcfGeomType::Sdf => {
                    sdf_meshes.insert(mname.clone());
                }
                MjcfGeomType::Mesh => {
                    if g.contype != 0 || g.conaffinity != 0 {
                        hull_meshes.insert(mname.clone());
                    }
                }
                _ => {}
            }
        };
        for g in &world_geoms {
            record_geom_mesh(g);
        }
        fn walk_body_meshes(
            bodies: &[MjcfBody],
            hull_meshes: &mut BTreeSet<String>,
            sdf_meshes: &mut BTreeSet<String>,
            auto_inertia: bool,
        ) {
            for b in bodies {
                let body_uses_geom_inertia = auto_inertia && b.inertial.is_none();
                for g in &b.geoms {
                    let Some(ref mname) = g.mesh else { continue };
                    match g.geom_type {
                        MjcfGeomType::Sdf => {
                            sdf_meshes.insert(mname.clone());
                        }
                        MjcfGeomType::Mesh => {
                            if g.contype != 0 || g.conaffinity != 0 || body_uses_geom_inertia {
                                hull_meshes.insert(mname.clone());
                            }
                        }
                        _ => {}
                    }
                }
                walk_body_meshes(&b.children, hull_meshes, sdf_meshes, auto_inertia);
            }
        }
        let auto_inertia = compiler.inertia_from_geom != InertiaFromGeom::False;
        walk_body_meshes(&bodies, &mut hull_meshes, &mut sdf_meshes, auto_inertia);
        for pair in &contact_pairs {
            // Any mesh geom explicitly referenced in <contact><pair> also needs a hull.
            for g in &world_geoms {
                if g.name.as_deref() == Some(pair.geom1.as_str())
                    || g.name.as_deref() == Some(pair.geom2.as_str())
                {
                    if let Some(ref mname) = g.mesh {
                        hull_meshes.insert(mname.clone());
                    }
                }
            }
        }
        for mesh in &mut assets.meshes {
            mesh.need_sdf = mesh.plugin_instance.is_some() || sdf_meshes.contains(&mesh.name);
            mesh.need_hull = mesh.inertia == MjcfMeshInertia::Convex
                || hull_meshes.contains(&mesh.name);
        }
    }

    receipt.link_count = total_bodies;
    receipt.joint_count = total_joints;
    receipt.geom_count = total_geoms;
    receipt.mesh_asset_count = assets.meshes.len();

    Ok(MjcfDocument {
        model_name,
        compiler,
        option,
        defaults,
        plugin_instances,
        assets,
        world_geoms,
        world_sites,
        world_cameras,
        world_lights,
        world_attaches,
        world_flexcomps,
        bodies,
        contact_pairs,
        contact_excludes,
        equalities,
        tendons,
        actuators,
        sensors,
        keyframes,
        custom,
        skins,
        receipt,
    })
}

fn is_discardable_visual_geom(geom: &MjcfGeom, referenced: &BTreeSet<String>) -> bool {
    geom.contype == 0
        && geom.conaffinity == 0
        && geom
            .name
            .as_deref()
            .is_none_or(|name| !referenced.contains(name))
}

fn collect_referenced_geom_names(
    contact_pairs: &[MjcfContactPair],
    tendons: &[MjcfTendon],
    sensors: &[MjcfSensor],
) -> BTreeSet<String> {
    let mut refs = BTreeSet::new();
    for pair in contact_pairs {
        refs.insert(pair.geom1.clone());
        refs.insert(pair.geom2.clone());
    }
    for tendon in tendons {
        if let MjcfTendonKind::Spatial { nodes, .. } = &tendon.kind {
            for node in nodes {
                if let MjcfSpatialTendonNode::Geom { geom, .. } = node {
                    refs.insert(geom.clone());
                }
            }
        }
    }
    for sensor in sensors {
        let is_geom_obj = sensor.objtype.as_deref() == Some("geom");
        let is_geom_ref = sensor.reftype.as_deref() == Some("geom");
        let is_geom_pair_sensor = matches!(
            sensor.kind,
            MjcfSensorKind::Distance
                | MjcfSensorKind::Normal
                | MjcfSensorKind::FromTo
                | MjcfSensorKind::Contact
                | MjcfSensorKind::InsideSite
                | MjcfSensorKind::Tactile
        );
        if (is_geom_obj || is_geom_pair_sensor)
            && let Some(t) = &sensor.target
        {
            refs.insert(t.clone());
        }
        if (is_geom_ref || is_geom_pair_sensor)
            && let Some(r) = &sensor.refname
        {
            refs.insert(r.clone());
        }
        for key in ["geom", "geom1", "geom2"] {
            if let Some(val) = sensor.extra_attrs.get(key) {
                refs.insert(val.clone());
            }
        }
    }
    refs
}

fn prune_body_visual_geoms(
    bodies: &mut [MjcfBody],
    referenced: &BTreeSet<String>,
    retain_for_auto_inertia: bool,
    force_inertia_from_geom: bool,
    total_geoms: &mut usize,
    discarded: &mut usize,
) {
    for body in bodies {
        // Keep unreferenced visual geoms whenever downstream lowering still needs
        // them to infer this body's inertial properties (`user_model.cc:5600-5645`);
        // lowering prunes them after inertia is baked.
        let needs_geom_inertia =
            force_inertia_from_geom || (retain_for_auto_inertia && body.inertial.is_none());
        if !needs_geom_inertia {
            let mut kept = Vec::with_capacity(body.geoms.len());
            for g in core::mem::take(&mut body.geoms) {
                if is_discardable_visual_geom(&g, referenced) {
                    *discarded += 1;
                    *total_geoms = total_geoms.saturating_sub(1);
                } else {
                    kept.push(g);
                }
            }
            body.geoms = kept;
        }
        prune_body_visual_geoms(
            &mut body.children,
            referenced,
            retain_for_auto_inertia,
            force_inertia_from_geom,
            total_geoms,
            discarded,
        );
    }
}

/// Return the set of geom names referenced by `<contact><pair>`, spatial tendon
/// wrapping `<geom>`, or `<sensor>` tags so downstream lowering preserves them
/// when applying `compiler.discard_visual` after baking inferred inertia.
#[must_use]
pub fn referenced_geom_names(doc: &MjcfDocument) -> BTreeSet<String> {
    collect_referenced_geom_names(&doc.contact_pairs, &doc.tendons, &doc.sensors)
}

fn expand_includes(
    elements: &[XmlElement],
    options: &MjcfParseOptions,
    depth: usize,
    base_dir: &str,
    active_stack: &mut BTreeSet<String>,
) -> Result<Vec<XmlElement>, MjcfError> {
    if depth > options.max_include_depth {
        return Err(MjcfError::ResourceBound {
            what: "max_include_depth",
            limit: options.max_include_depth,
            at: elements.first().map_or(XmlSpan::START, |e| e.span),
        });
    }
    let mut out = Vec::with_capacity(elements.len());
    for el in elements {
        if el.name == "include" {
            let raw = el.attr("file").ok_or(MjcfError::MissingAttribute {
                element: "include".to_string(),
                attribute: "file",
                at: el.span,
            })?;
            let normalized = validate_relative_asset_path(raw).map_err(|source| {
                MjcfError::AssetPath {
                    element: "include".to_string(),
                    at: el.attr_span("file").unwrap_or(el.span),
                    source,
                }
            })?;
            let rel_candidate = if base_dir.is_empty() {
                None
            } else {
                Some(
                    validate_relative_asset_path(&format!("{base_dir}/{normalized}")).map_err(
                        |source| MjcfError::AssetPath {
                            element: "include".to_string(),
                            at: el.attr_span("file").unwrap_or(el.span),
                            source,
                        },
                    )?,
                )
            };
            let (resolved_key, content) = if let Some(ref rel) = rel_candidate
                && let Some(c) = options.virtual_files.get(rel)
            {
                (rel.clone(), c)
            } else if let Some(c) = options
                .virtual_files
                .get(&normalized)
                .or_else(|| options.virtual_files.get(raw))
            {
                (normalized.clone(), c)
            } else {
                let missing = rel_candidate.as_deref().unwrap_or(&normalized);
                return Err(MjcfError::InvalidValue {
                    element: "include".to_string(),
                    attribute: "file".to_string(),
                    detail: format!(
                        "included file {missing:?} not present in caller virtual_files (implicit filesystem reads refused)"
                    ),
                    at: el.attr_span("file").unwrap_or(el.span),
                });
            };
            if !active_stack.insert(resolved_key.clone()) {
                return Err(MjcfError::InvalidValue {
                    element: "include".to_string(),
                    attribute: "file".to_string(),
                    detail: format!("cyclic <include> detected for {resolved_key:?}"),
                    at: el.attr_span("file").unwrap_or(el.span),
                });
            }
            let sub_doc = match parse_xml_bytes_with_limits(content.as_bytes(), options.xml_limits)
            {
                Ok(doc) => doc,
                Err(e) => {
                    active_stack.remove(&resolved_key);
                    return Err(e.into());
                }
            };
            if sub_doc.root.name != "mujocoinclude" && sub_doc.root.name != "mujoco" {
                active_stack.remove(&resolved_key);
                return Err(MjcfError::InvalidRoot {
                    found: sub_doc.root.name,
                    at: sub_doc.root.span,
                });
            }
            let child_base = resolved_key.rsplit_once('/').map_or("", |(dir, _)| dir);
            let expanded = expand_includes(
                &sub_doc.root.children,
                options,
                depth + 1,
                child_base,
                active_stack,
            );
            active_stack.remove(&resolved_key);
            out.extend(expanded?);
        } else {
            let mut cloned = el.clone();
            if !cloned.children.is_empty() {
                cloned.children =
                    expand_includes(&el.children, options, depth, base_dir, active_stack)?;
            }
            out.push(cloned);
        }
    }
    Ok(out)
}

fn record_dim(
    receipt: &mut RobotImportReceipt,
    seen: &mut BTreeSet<(String, String, String)>,
    element: &str,
    attribute: &str,
    context: &str,
    dims: Vec<Dims>,
) {
    let key = (
        element.to_string(),
        attribute.to_string(),
        context.to_string(),
    );
    if seen.insert(key) {
        let unit_strings = dims.iter().map(|d| d.unit_string()).collect();
        receipt.fs_qty_dimensions.push(AttributeDimensionRecord {
            element: element.to_string(),
            attribute: attribute.to_string(),
            context: context.to_string(),
            dims,
            unit_strings,
        });
    }
}

#[allow(clippy::too_many_lines)]
fn parse_compiler(
    el: &XmlElement,
    compiler: &mut MjcfCompiler,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<(), MjcfError> {
    const ALLOWED: &[&str] = &[
        "angle",
        "coordinate",
        "eulerseq",
        "meshdir",
        "texturedir",
        "assetdir",
        "strippath",
        "autolimits",
        "inertiafromgeom",
        "inertiagrouprange",
        "balanceinertia",
        "boundmass",
        "boundinertia",
        "fusestatic",
        "discardvisual",
        "settotalmass",
        "usethread",
        "exactmeshinertia",
        "convexhull",
        "fitaabb",
        "alignfree",
        "saveinertial",
    ];
    check_allowed_attrs_raw(el, ALLOWED, mode, receipt)?;
    if let Some(v) = el.attr("angle") {
        compiler.angle = match v.trim() {
            "degree" => MjcfAngleUnit::Degree,
            "radian" => MjcfAngleUnit::Radian,
            other => {
                return Err(MjcfError::InvalidValue {
                    element: "compiler".to_string(),
                    attribute: "angle".to_string(),
                    detail: format!("expected degree|radian, got {other:?}"),
                    at: el.attr_span("angle").unwrap_or(el.span),
                });
            }
        };
    }
    if let Some(v) = el.attr("coordinate") {
        let t = v.trim();
        if t != "local" && t != "global" {
            return Err(MjcfError::InvalidValue {
                element: "compiler".to_string(),
                attribute: "coordinate".to_string(),
                detail: format!("expected local|global, got {t:?}"),
                at: el.attr_span("coordinate").unwrap_or(el.span),
            });
        }
        compiler.coordinate = t.to_string();
    }
    if let Some(v) = el.attr("eulerseq") {
        let seq = v.trim();
        if !is_valid_eulerseq(seq) {
            return Err(MjcfError::InvalidValue {
                element: "compiler".to_string(),
                attribute: "eulerseq".to_string(),
                detail: format!("invalid Euler sequence {seq:?} (must be 3 chars from xyz or XYZ)"),
                at: el.attr_span("eulerseq").unwrap_or(el.span),
            });
        }
        compiler.euler_seq = seq.to_string();
    }
    if let Some(v) = el.attr("meshdir") {
        compiler.mesh_dir = validate_asset_subdir(v).map_err(|source| MjcfError::AssetPath {
            element: "compiler".to_string(),
            at: el.attr_span("meshdir").unwrap_or(el.span),
            source,
        })?;
    }
    if let Some(v) = el.attr("texturedir") {
        compiler.texture_dir =
            validate_asset_subdir(v).map_err(|source| MjcfError::AssetPath {
                element: "compiler".to_string(),
                at: el.attr_span("texturedir").unwrap_or(el.span),
                source,
            })?;
    }
    if let Some(v) = el.attr("assetdir") {
        compiler.asset_dir = validate_asset_subdir(v).map_err(|source| MjcfError::AssetPath {
            element: "compiler".to_string(),
            at: el.attr_span("assetdir").unwrap_or(el.span),
            source,
        })?;
    }
    if let Some(v) = el.attr("strippath") {
        compiler.strip_path = parse_bool("compiler", "strippath", v, el.span)?;
    }
    if let Some(v) = el.attr("autolimits") {
        compiler.auto_limits = parse_bool("compiler", "autolimits", v, el.span)?;
    }
    if let Some(v) = el.attr("inertiafromgeom") {
        compiler.inertia_from_geom = match v.trim() {
            "auto" => InertiaFromGeom::Auto,
            "true" => InertiaFromGeom::True,
            "false" => InertiaFromGeom::False,
            other => {
                return Err(MjcfError::InvalidValue {
                    element: "compiler".to_string(),
                    attribute: "inertiafromgeom".to_string(),
                    detail: format!("expected auto|true|false, got {other:?}"),
                    at: el.attr_span("inertiafromgeom").unwrap_or(el.span),
                });
            }
        };
    }
    if let Some(v) = el.attr("inertiagrouprange") {
        let vals = parse_i32_exact::<2>("compiler", "inertiagrouprange", v, el.span)?;
        compiler.inertia_group_range = Some(vals);
    }
    if let Some(v) = el.attr("balanceinertia") {
        compiler.balance_inertia = parse_bool("compiler", "balanceinertia", v, el.span)?;
    }
    if let Some(v) = el.attr("boundmass") {
        compiler.bound_mass = parse_nonneg_f64("compiler", "boundmass", v, el.span)?;
    }
    if let Some(v) = el.attr("boundinertia") {
        compiler.bound_inertia = parse_nonneg_f64("compiler", "boundinertia", v, el.span)?;
    }
    if let Some(v) = el.attr("fusestatic") {
        compiler.fuse_static = parse_bool("compiler", "fusestatic", v, el.span)?;
    }
    if let Some(v) = el.attr("discardvisual") {
        compiler.discard_visual = parse_bool("compiler", "discardvisual", v, el.span)?;
    }
    if let Some(v) = el.attr("settotalmass") {
        let m = parse_f64_scalar("compiler", "settotalmass", v, el.span)?;
        if m <= 0.0 {
            return Err(MjcfError::InvalidValue {
                element: "compiler".to_string(),
                attribute: "settotalmass".to_string(),
                detail: "settotalmass must be strictly positive".to_string(),
                at: el.span,
            });
        }
        compiler.set_total_mass = Some(m);
    }
    if let Some(v) = el.attr("exactmeshinertia") {
        compiler.exact_mesh_inertia = Some(parse_bool("compiler", "exactmeshinertia", v, el.span)?);
    }
    if let Some(v) = el.attr("alignfree") {
        compiler.align_free = parse_bool("compiler", "alignfree", v, el.span)?;
    }
    Ok(())
}

fn parse_option(
    el: &XmlElement,
    option: &mut MjcfOption,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<(), MjcfError> {
    const ALLOWED: &[&str] = &[
        "timestep",
        "gravity",
        "wind",
        "magnetic",
        "density",
        "viscosity",
        "integrator",
        "cone",
        "solver",
        "iterations",
        "ls_iterations",
        "tolerance",
        "ls_tolerance",
        "impratio",
        "noslip_iterations",
        "noslip_tolerance",
        "ccd_iterations",
        "ccd_tolerance",
        "sdf_iterations",
        "sdf_initpoints",
        "jacobian",
        "o_margin",
        "o_solref",
        "o_solimp",
        "o_friction",
        "apirate",
    ];
    check_allowed_attrs_raw(el, ALLOWED, mode, receipt)?;
    if let Some(v) = el.attr("timestep") {
        let dt = parse_f64_scalar("option", "timestep", v, el.span)?;
        if dt <= 0.0 {
            return Err(MjcfError::InvalidValue {
                element: "option".to_string(),
                attribute: "timestep".to_string(),
                detail: "timestep must be > 0".to_string(),
                at: el.span,
            });
        }
        option.timestep_s = dt;
        record_dim(receipt, recorded_dims, "option", "timestep", "global", vec![Time::DIMS]);
    }
    if let Some(v) = el.attr("gravity") {
        option.gravity_m_s2 = parse_f64_exact::<3>("option", "gravity", v, el.span)?;
        record_dim(
            receipt,
            recorded_dims,
            "option",
            "gravity",
            "global",
            vec![Acceleration::DIMS; 3],
        );
    }
    if let Some(v) = el.attr("wind") {
        option.wind_m_s = parse_f64_exact::<3>("option", "wind", v, el.span)?;
        record_dim(
            receipt,
            recorded_dims,
            "option",
            "wind",
            "global",
            vec![Velocity::DIMS; 3],
        );
    }
    if let Some(v) = el.attr("magnetic") {
        option.magnetic_t = parse_f64_exact::<3>("option", "magnetic", v, el.span)?;
    }
    if let Some(v) = el.attr("density") {
        option.density_kg_m3 = parse_nonneg_f64("option", "density", v, el.span)?;
        record_dim(receipt, recorded_dims, "option", "density", "global", vec![Density::DIMS]);
    }
    if let Some(v) = el.attr("viscosity") {
        option.viscosity_pa_s = parse_nonneg_f64("option", "viscosity", v, el.span)?;
        record_dim(
            receipt,
            recorded_dims,
            "option",
            "viscosity",
            "global",
            vec![VISCOSITY_DIMS],
        );
    }
    if let Some(v) = el.attr("integrator") {
        let t = v.trim();
        if !matches!(
            t,
            "Euler" | "RK4" | "implicit" | "implicitfast" | "implicitfull"
        ) {
            return Err(MjcfError::InvalidValue {
                element: "option".to_string(),
                attribute: "integrator".to_string(),
                detail: format!("unknown integrator {t:?}"),
                at: el.span,
            });
        }
        option.integrator = t.to_string();
    }
    if let Some(v) = el.attr("cone") {
        let t = v.trim();
        if !matches!(t, "pyramidal" | "elliptic") {
            return Err(MjcfError::InvalidValue {
                element: "option".to_string(),
                attribute: "cone".to_string(),
                detail: format!("expected pyramidal|elliptic, got {t:?}"),
                at: el.span,
            });
        }
        option.cone = t.to_string();
    }
    if let Some(v) = el.attr("solver") {
        let t = v.trim();
        if !matches!(t, "PGS" | "CG" | "Newton") {
            return Err(MjcfError::InvalidValue {
                element: "option".to_string(),
                attribute: "solver".to_string(),
                detail: format!("expected PGS|CG|Newton, got {t:?}"),
                at: el.span,
            });
        }
        option.solver = t.to_string();
    }
    if let Some(v) = el.attr("iterations") {
        option.iterations = parse_usize_scalar("option", "iterations", v, el.span)?;
    }
    if let Some(v) = el.attr("ls_iterations") {
        option.ls_iterations = parse_usize_scalar("option", "ls_iterations", v, el.span)?;
    }
    if let Some(v) = el.attr("tolerance") {
        option.tolerance = parse_nonneg_f64("option", "tolerance", v, el.span)?;
    }
    if let Some(v) = el.attr("ls_tolerance") {
        option.ls_tolerance = parse_nonneg_f64("option", "ls_tolerance", v, el.span)?;
    }
    if let Some(v) = el.attr("noslip_iterations") {
        option.noslip_iterations = parse_usize_scalar("option", "noslip_iterations", v, el.span)?;
    }
    if let Some(v) = el.attr("noslip_tolerance") {
        option.noslip_tolerance = parse_nonneg_f64("option", "noslip_tolerance", v, el.span)?;
    }
    if let Some(v) = el.attr("impratio") {
        let r = parse_f64_scalar("option", "impratio", v, el.span)?;
        if r <= 0.0 {
            return Err(MjcfError::InvalidValue {
                element: "option".to_string(),
                attribute: "impratio".to_string(),
                detail: "impratio must be > 0".to_string(),
                at: el.span,
            });
        }
        option.impratio = r;
    }
    if let Some(v) = el.attr("o_margin") {
        option.o_margin = Some(parse_f64_scalar("option", "o_margin", v, el.span)?);
    }
    if let Some(v) = el.attr("o_solref") {
        let sr = parse_solref("option", "o_solref", v, el.span)?;
        record_dim(
            receipt,
            recorded_dims,
            "option",
            "o_solref",
            "global",
            sr.schema_dims().to_vec(),
        );
        option.o_solref = Some(sr);
    }
    if let Some(v) = el.attr("o_solimp") {
        option.o_solimp = Some(parse_solimp("option", "o_solimp", v, el.span)?);
    }
    if let Some(v) = el.attr("o_friction") {
        let vals = parse_f64_vec("option", "o_friction", v, el.span)?;
        if vals.is_empty() || vals.len() > 5 || vals.iter().any(|&x| x < 0.0) {
            return Err(MjcfError::InvalidValue {
                element: "option".to_string(),
                attribute: "o_friction".to_string(),
                detail: "o_friction expects 1..=5 non-negative floats".to_string(),
                at: el.span,
            });
        }
        let mut fr = [1.0, 1.0, 0.005, 0.0001, 0.0001];
        for (i, &val) in vals.iter().enumerate() {
            fr[i] = val;
        }
        option.o_friction = Some(fr);
    }
    for sub in &el.children {
        if sub.name == "flag" {
            for attr in &sub.attributes {
                let val = attr.value.trim();
                if val != "enable" && val != "disable" {
                    return Err(MjcfError::InvalidValue {
                        element: "flag".to_string(),
                        attribute: attr.name.clone(),
                        detail: format!("expected enable|disable, got {val:?}"),
                        at: attr.span,
                    });
                }
                option.flags.insert(attr.name.clone(), val.to_string());
            }
        } else {
            handle_unknown_element(
                "option",
                sub,
                mode,
                receipt,
                "unsupported child inside <option>",
            )?;
        }
    }
    Ok(())
}

fn parse_default_block(
    el: &XmlElement,
    parent_class: Option<&str>,
    defaults: &mut BTreeMap<String, MjcfDefaultClass>,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<(), MjcfError> {
    check_allowed_attrs_raw(el, &["class"], mode, receipt)?;
    let class_name = match (el.attr("class"), parent_class) {
        (Some(name), _) => {
            if name.trim().is_empty() {
                return Err(MjcfError::DefaultClass {
                    detail: "default class name must not be empty".to_string(),
                    at: el.span,
                });
            }
            name.to_string()
        }
        (None, None) => "main".to_string(),
        (None, Some(parent)) => {
            return Err(MjcfError::DefaultClass {
                detail: format!("nested <default> inside {parent:?} requires a class attribute"),
                at: el.span,
            });
        }
    };

    if class_name != "main" && defaults.contains_key(&class_name) {
        return Err(MjcfError::DefaultClass {
            detail: format!("duplicate <default class={class_name:?}>"),
            at: el.span,
        });
    }
    let parent_link = if class_name == "main" {
        None
    } else {
        Some(parent_class.unwrap_or("main").to_string())
    };
    let entry = defaults
        .entry(class_name.clone())
        .or_insert_with(|| MjcfDefaultClass {
            name: class_name.clone(),
            parent: parent_link,
            defaults: BTreeMap::new(),
        });

    let mut nested = Vec::new();
    for child in &el.children {
        if child.name == "default" {
            nested.push(child);
            continue;
        }
        if !matches!(
            child.name.as_str(),
            "joint"
                | "geom"
                | "site"
                | "camera"
                | "light"
                | "mesh"
                | "material"
                | "texture"
                | "pair"
                | "equality"
                | "tendon"
                | "general"
                | "motor"
                | "position"
                | "velocity"
                | "intvelocity"
                | "damper"
                | "cylinder"
                | "muscle"
                | "adhesion"
                | "dcmotor"
        ) {
            handle_unknown_element(
                "default",
                child,
                mode,
                receipt,
                "unsupported child inside <default>",
            )?;
            continue;
        }
        let tag_map = entry.defaults.entry(child.name.clone()).or_default();
        for attr in &child.attributes {
            tag_map.insert(attr.name.clone(), attr.value.clone());
        }
    }

    for sub in nested {
        parse_default_block(sub, Some(&class_name), defaults, mode, receipt)?;
    }
    Ok(())
}

/// Resolve effective attributes for an element by cascading:
/// `main -> ancestors -> active_class -> explicit element attrs`.
fn resolve_default_attrs(
    el: &XmlElement,
    default_tags: &[&str],
    inherited_class: Option<&str>,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
) -> Result<(Option<String>, BTreeMap<String, String>), MjcfError> {
    let active_class = el.attr("class").or(inherited_class);
    if let Some(cls) = active_class
        && !defaults.contains_key(cls)
    {
        return Err(MjcfError::DefaultClass {
            detail: format!("unknown default class {cls:?} referenced by <{}>", el.name),
            at: el.span,
        });
    }
    // Build ancestor chain from root ("main") to active_class.
    let mut chain: Vec<&str> = Vec::new();
    if let Some(mut cur) = active_class {
        let mut hops = 0usize;
        loop {
            chain.push(cur);
            hops += 1;
            if hops > 128 {
                return Err(MjcfError::DefaultClass {
                    detail: "default class inheritance cycle detected".to_string(),
                    at: el.span,
                });
            }
            match defaults.get(cur).and_then(|c| c.parent.as_deref()) {
                Some(p) => cur = p,
                None => break,
            }
        }
        if !chain.contains(&"main") {
            chain.push("main");
        }
        chain.reverse();
    } else {
        chain.push("main");
    }

    let mut merged: BTreeMap<String, String> = BTreeMap::new();
    for cls in chain {
        if let Some(def) = defaults.get(cls) {
            for &tag in default_tags {
                if let Some(attrs) = def.defaults.get(tag) {
                    for (k, v) in attrs {
                        merged.insert(k.clone(), v.clone());
                    }
                }
            }
        }
    }
    for attr in &el.attributes {
        if attr.name != "class" {
            merged.insert(attr.name.clone(), attr.value.clone());
        }
    }
    Ok((active_class.map(str::to_string), merged))
}

fn check_allowed_merged(
    element: &str,
    span: XmlSpan,
    merged: &BTreeMap<String, String>,
    allowed: &[&str],
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<(), MjcfError> {
    for key in merged.keys() {
        if !allowed.contains(&key.as_str()) {
            match mode {
                ParseMode::Strict => {
                    return Err(MjcfError::UnknownAttribute {
                        element: element.to_string(),
                        attribute: key.clone(),
                        at: span,
                    });
                }
                ParseMode::LenientPreview => {
                    receipt.record_unsupported(
                        element,
                        Some(key.clone()),
                        span,
                        "unrecognized MJCF attribute",
                    );
                }
            }
        }
    }
    Ok(())
}

fn check_allowed_attrs_raw(
    el: &XmlElement,
    allowed: &[&str],
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<(), MjcfError> {
    for attr in &el.attributes {
        if !allowed.contains(&attr.name.as_str()) {
            match mode {
                ParseMode::Strict => {
                    return Err(MjcfError::UnknownAttribute {
                        element: el.name.clone(),
                        attribute: attr.name.clone(),
                        at: attr.span,
                    });
                }
                ParseMode::LenientPreview => {
                    receipt.record_unsupported(
                        el.name.clone(),
                        Some(attr.name.clone()),
                        attr.span,
                        "unrecognized MJCF attribute",
                    );
                }
            }
        }
    }
    Ok(())
}

fn handle_unknown_element(
    parent: &str,
    el: &XmlElement,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
    reason: &str,
) -> Result<(), MjcfError> {
    match mode {
        ParseMode::Strict => Err(MjcfError::UnknownElement {
            parent: parent.to_string(),
            element: el.name.clone(),
            at: el.span,
        }),
        ParseMode::LenientPreview => {
            receipt.record_unsupported(el.name.clone(), None, el.span, reason);
            Ok(())
        }
    }
}

fn parse_custom_section(
    el: &XmlElement,
    mode: ParseMode,
    custom: &mut MjcfCustom,
    receipt: &mut RobotImportReceipt,
) -> Result<(), MjcfError> {
    check_allowed_attrs_raw(el, &[], mode, receipt)?;
    for child in &el.children {
        match child.name.as_str() {
            "numeric" => {
                check_allowed_attrs_raw(child, &["name", "size", "data"], mode, receipt)?;
                let name = child
                    .attr("name")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MjcfError::InvalidValue {
                        element: "numeric".to_string(),
                        attribute: "name".to_string(),
                        detail: "<custom><numeric> requires non-empty name".to_string(),
                        at: child.span,
                    })?
                    .to_string();
                let mut data = match child.attr("data") {
                    Some(raw) if !raw.trim().is_empty() => {
                        parse_f64_vec("numeric", "data", raw, child.span)?
                    }
                    _ => Vec::new(),
                };
                if let Some(raw_size) = child.attr("size") {
                    let size = parse_usize_scalar("numeric", "size", raw_size, child.span)?;
                    if data.len() > size {
                        return Err(MjcfError::InvalidValue {
                            element: "numeric".to_string(),
                            attribute: "data".to_string(),
                            detail: format!(
                                "numeric {name:?} has {} values exceeding size={size}",
                                data.len()
                            ),
                            at: child.span,
                        });
                    }
                    data.resize(size, 0.0);
                }
                custom.numeric.push(MjcfCustomNumeric { name, data });
            }
            "text" => {
                check_allowed_attrs_raw(child, &["name", "data"], mode, receipt)?;
                let name = child
                    .attr("name")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MjcfError::InvalidValue {
                        element: "text".to_string(),
                        attribute: "name".to_string(),
                        detail: "<custom><text> requires non-empty name".to_string(),
                        at: child.span,
                    })?
                    .to_string();
                let data = child.attr("data").unwrap_or("").to_string();
                custom.text.push(MjcfCustomText { name, data });
            }
            "tuple" => {
                check_allowed_attrs_raw(child, &["name"], mode, receipt)?;
                let name = child
                    .attr("name")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MjcfError::InvalidValue {
                        element: "tuple".to_string(),
                        attribute: "name".to_string(),
                        detail: "<custom><tuple> requires non-empty name".to_string(),
                        at: child.span,
                    })?
                    .to_string();
                let mut elements = Vec::with_capacity(child.children.len());
                for elem in &child.children {
                    if elem.name == "element" {
                        check_allowed_attrs_raw(
                            elem,
                            &["objtype", "objname", "prm"],
                            mode,
                            receipt,
                        )?;
                        let objtype = elem
                            .attr("objtype")
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| MjcfError::InvalidValue {
                                element: "element".to_string(),
                                attribute: "objtype".to_string(),
                                detail: "<tuple><element> requires non-empty objtype".to_string(),
                                at: elem.span,
                            })?
                            .to_string();
                        let objname = elem
                            .attr("objname")
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| MjcfError::InvalidValue {
                                element: "element".to_string(),
                                attribute: "objname".to_string(),
                                detail: "<tuple><element> requires non-empty objname".to_string(),
                                at: elem.span,
                            })?
                            .to_string();
                        let prm = match elem.attr("prm") {
                            Some(raw) => parse_f64_scalar("element", "prm", raw, elem.span)?,
                            None => 0.0,
                        };
                        elements.push(MjcfCustomTupleElement {
                            objtype,
                            objname,
                            prm,
                        });
                    } else {
                        handle_unknown_element(
                            "tuple",
                            elem,
                            mode,
                            receipt,
                            "unsupported child inside <custom><tuple>",
                        )?;
                    }
                }
                custom.tuple.push(MjcfCustomTuple { name, elements });
            }
            _ => handle_unknown_element(
                "custom",
                child,
                mode,
                receipt,
                "unsupported child inside <custom>",
            )?,
        }
    }
    Ok(())
}

fn parse_extension_section(
    el: &XmlElement,
    mode: ParseMode,
    plugin_instances: &mut Vec<MjcfPluginInstance>,
    receipt: &mut RobotImportReceipt,
) -> Result<(), MjcfError> {
    check_allowed_attrs_raw(el, &[], mode, receipt)?;
    for child in &el.children {
        if child.name == "plugin" {
            check_allowed_attrs_raw(child, &["plugin"], mode, receipt)?;
            let plugin = child
                .attr("plugin")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| MjcfError::InvalidValue {
                    element: "plugin".to_string(),
                    attribute: "plugin".to_string(),
                    detail: "<extension><plugin> requires non-empty plugin attribute".to_string(),
                    at: child.span,
                })?
                .to_string();
            for inst_el in &child.children {
                if inst_el.name == "instance" {
                    check_allowed_attrs_raw(inst_el, &["name"], mode, receipt)?;
                    let name = inst_el
                        .attr("name")
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| MjcfError::InvalidValue {
                            element: "instance".to_string(),
                            attribute: "name".to_string(),
                            detail: "<extension><plugin><instance> requires non-empty name attribute"
                                .to_string(),
                            at: inst_el.span,
                        })?
                        .to_string();
                    let mut config = BTreeMap::new();
                    for cfg_el in &inst_el.children {
                        if cfg_el.name == "config" {
                            check_allowed_attrs_raw(cfg_el, &["key", "value"], mode, receipt)?;
                            let key = cfg_el
                                .attr("key")
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .ok_or_else(|| MjcfError::InvalidValue {
                                    element: "config".to_string(),
                                    attribute: "key".to_string(),
                                    detail: "<config> requires non-empty key attribute".to_string(),
                                    at: cfg_el.span,
                                })?
                                .to_string();
                            let value = cfg_el
                                .attr("value")
                                .ok_or_else(|| MjcfError::InvalidValue {
                                    element: "config".to_string(),
                                    attribute: "value".to_string(),
                                    detail: "<config> requires value attribute".to_string(),
                                    at: cfg_el.span,
                                })?
                                .trim()
                                .to_string();
                            config.insert(key, value);
                        } else {
                            handle_unknown_element(
                                "instance",
                                cfg_el,
                                mode,
                                receipt,
                                "unsupported child inside <instance>",
                            )?;
                        }
                    }
                    plugin_instances.push(MjcfPluginInstance {
                        plugin: plugin.clone(),
                        name,
                        config,
                    });
                } else {
                    handle_unknown_element(
                        "plugin",
                        inst_el,
                        mode,
                        receipt,
                        "unsupported child inside <extension><plugin>",
                    )?;
                }
            }
        } else {
            handle_unknown_element(
                "extension",
                child,
                mode,
                receipt,
                "unsupported child inside <extension>",
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn parse_asset_section(
    el: &XmlElement,
    compiler: &MjcfCompiler,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    options: &MjcfParseOptions,
    assets: &mut MjcfAssets,
    skins: &mut Vec<MjcfSkin>,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<(), MjcfError> {
    let mesh_sub = compiler
        .mesh_dir
        .as_deref()
        .or(compiler.asset_dir.as_deref());
    let tex_sub = compiler
        .texture_dir
        .as_deref()
        .or(compiler.asset_dir.as_deref());

    for child in &el.children {
        match child.name.as_str() {
            "mesh" => {
                let (_, merged) = resolve_default_attrs(child, &["mesh"], None, defaults)?;
                check_allowed_merged(
                    "mesh",
                    child.span,
                    &merged,
                    &[
                        "name",
                        "file",
                        "scale",
                        "refpos",
                        "refquat",
                        "inertia",
                        "vertex",
                        "face",
                        "normal",
                        "texcoord",
                        "content_type",
                        "smoothnormal",
                        "maxhullvert",
                        "builtin",
                        "params",
                    ],
                    options.parse_mode,
                    receipt,
                )?;
                let raw_file = merged.get("file").cloned();
                let mut resolved_path = None;
                let mut derived_name = None;
                if let Some(ref rf) = raw_file {
                    let eff = if compiler.strip_path {
                        strip_asset_path_validated(rf).map_err(|source| MjcfError::AssetPath {
                            element: "mesh".to_string(),
                            at: child.span,
                            source,
                        })?
                    } else {
                        rf.clone()
                    };
                    let res = resolve_asset_uri(
                        &eff,
                        options.base_dir.as_deref(),
                        mesh_sub,
                        &options.package_roots,
                        options.allow_unresolved_packages,
                    )
                    .map_err(|source| MjcfError::AssetPath {
                        element: "mesh".to_string(),
                        at: child.span,
                        source,
                    })?;
                    derived_name = Some(file_stem(&res.normalized_relative));
                    receipt.resolved_assets.push(ResolvedAssetRecord {
                        raw_uri: rf.clone(),
                        normalized_relative: res.normalized_relative,
                        package: res.package,
                        resolved_path: res.resolved.clone(),
                        unresolved_package: res.unresolved_package,
                    });
                    resolved_path = Some(res.resolved);
                }
                let name = merged
                    .get("name")
                    .cloned()
                    .or(derived_name)
                    .ok_or(MjcfError::MissingAttribute {
                        element: "mesh".to_string(),
                        attribute: "name",
                        at: child.span,
                    })?;
                let scale = match merged.get("scale") {
                    Some(s) => {
                        let sc = parse_f64_exact::<3>("mesh", "scale", s, child.span)?;
                        if sc.iter().any(|&v| v == 0.0) {
                            return Err(MjcfError::InvalidValue {
                                element: "mesh".to_string(),
                                attribute: "scale".to_string(),
                                detail: "mesh scale must be nonzero".to_string(),
                                at: child.span,
                            });
                        }
                        record_dim(
                            receipt,
                            recorded_dims,
                            "mesh",
                            "scale",
                            &name,
                            vec![Length::DIMS; 3],
                        );
                        sc
                    }
                    None => [1.0, 1.0, 1.0],
                };
                let refpos = match merged.get("refpos") {
                    Some(s) => parse_f64_exact::<3>("mesh", "refpos", s, child.span)?,
                    None => [0.0, 0.0, 0.0],
                };
                let refquat = match merged.get("refquat") {
                    Some(s) => parse_unit_quat_attr("mesh", "refquat", s, child.span)?,
                    None => [1.0, 0.0, 0.0, 0.0],
                };
                let inertia = match merged.get("inertia").map(String::as_str) {
                    None => {
                        if compiler.exact_mesh_inertia == Some(true) {
                            MjcfMeshInertia::Exact
                        } else {
                            MjcfMeshInertia::Convex
                        }
                    }
                    Some("exact") => MjcfMeshInertia::Exact,
                    Some("shell") => MjcfMeshInertia::Shell,
                    Some("convex") => MjcfMeshInertia::Convex,
                    Some("legacy") => MjcfMeshInertia::Legacy,
                    Some(other) => {
                        return Err(MjcfError::InvalidValue {
                            element: "mesh".to_string(),
                            attribute: "inertia".to_string(),
                            detail: format!("expected exact|shell|convex|legacy, got {other:?}"),
                            at: child.span,
                        });
                    }
                };
                let vertices = match merged.get("vertex") {
                    Some(raw) => {
                        let flat = parse_f64_vec("mesh", "vertex", raw, child.span)?;
                        if flat.len() % 3 != 0 {
                            return Err(MjcfError::InvalidValue {
                                element: "mesh".to_string(),
                                attribute: "vertex".to_string(),
                                detail: "vertex count must be a multiple of 3".to_string(),
                                at: child.span,
                            });
                        }
                        flat.chunks_exact(3)
                            .map(|c| [c[0], c[1], c[2]])
                            .collect::<Vec<_>>()
                    }
                    None => Vec::new(),
                };
                let faces = match merged.get("face") {
                    Some(raw) => {
                        let flat = parse_u32_vec("mesh", "face", raw, child.span)?;
                        if flat.len() % 3 != 0 {
                            return Err(MjcfError::InvalidValue {
                                element: "mesh".to_string(),
                                attribute: "face".to_string(),
                                detail: "face index count must be a multiple of 3".to_string(),
                                at: child.span,
                            });
                        }
                        flat.chunks_exact(3)
                            .map(|c| [c[0], c[1], c[2]])
                            .collect::<Vec<_>>()
                    }
                    None => Vec::new(),
                };
                let max_hull_vert = merged
                    .get("maxhullvert")
                    .map(|s| parse_usize_scalar("mesh", "maxhullvert", s, child.span))
                    .transpose()?;
                let mut plugin_instance = None;
                for sub in &child.children {
                    if sub.name == "plugin" {
                        check_allowed_attrs_raw(sub, &["instance"], options.parse_mode, receipt)?;
                        let inst = sub.attr("instance").map(str::trim).filter(|s| !s.is_empty());
                        match inst {
                            Some(name) => plugin_instance = Some(name.to_string()),
                            None => {
                                return Err(MjcfError::InvalidValue {
                                    element: "plugin".to_string(),
                                    attribute: "instance".to_string(),
                                    detail: "<mesh><plugin> requires non-empty instance attribute"
                                        .to_string(),
                                    at: sub.span,
                                });
                            }
                        }
                    } else {
                        handle_unknown_element(
                            "mesh",
                            sub,
                            options.parse_mode,
                            receipt,
                            "unsupported child inside <mesh>",
                        )?;
                    }
                }
                let builtin = merged
                    .get("builtin")
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty());
                let params = match merged.get("params") {
                    Some(raw) => parse_f64_vec("mesh", "params", raw, child.span)?,
                    None => Vec::new(),
                };
                assets.meshes.push(MjcfMeshAsset {
                    name,
                    file: raw_file,
                    resolved_path,
                    scale,
                    refpos,
                    refquat,
                    inertia,
                    vertices,
                    faces,
                    max_hull_vert,
                    plugin_instance,
                    builtin,
                    params,
                    need_hull: false,
                    need_sdf: false,
                });
            }
            "hfield" => {
                check_allowed_attrs_raw(
                    child,
                    &[
                        "name",
                        "file",
                        "content_type",
                        "nrow",
                        "ncol",
                        "size",
                        "elevation",
                    ],
                    options.parse_mode,
                    receipt,
                )?;
                let raw_file = child.attr("file").map(str::to_string);
                let mut resolved_path = None;
                let mut derived = None;
                if let Some(ref rf) = raw_file {
                    let res = resolve_asset_uri(
                        rf,
                        options.base_dir.as_deref(),
                        mesh_sub,
                        &options.package_roots,
                        options.allow_unresolved_packages,
                    )
                    .map_err(|source| MjcfError::AssetPath {
                        element: "hfield".to_string(),
                        at: child.span,
                        source,
                    })?;
                    derived = Some(file_stem(&res.normalized_relative));
                    receipt.resolved_assets.push(ResolvedAssetRecord {
                        raw_uri: rf.clone(),
                        normalized_relative: res.normalized_relative,
                        package: res.package,
                        resolved_path: res.resolved.clone(),
                        unresolved_package: res.unresolved_package,
                    });
                    resolved_path = Some(res.resolved);
                }
                let name = child
                    .attr("name")
                    .map(str::to_string)
                    .or(derived)
                    .ok_or(MjcfError::MissingAttribute {
                        element: "hfield".to_string(),
                        attribute: "name",
                        at: child.span,
                    })?;
                let size_raw = child.attr("size").ok_or(MjcfError::MissingAttribute {
                    element: "hfield".to_string(),
                    attribute: "size",
                    at: child.span,
                })?;
                let size = parse_f64_exact::<4>("hfield", "size", size_raw, child.span)?;
                if !size.iter().all(|&s| s > 0.0) {
                    return Err(MjcfError::InvalidValue {
                        element: "hfield".to_string(),
                        attribute: "size".to_string(),
                        detail: "hfield size entries must be strictly positive".to_string(),
                        at: child.span,
                    });
                }
                let nrow = child
                    .attr("nrow")
                    .map(|s| parse_usize_scalar("hfield", "nrow", s, child.span))
                    .transpose()?;
                let ncol = child
                    .attr("ncol")
                    .map(|s| parse_usize_scalar("hfield", "ncol", s, child.span))
                    .transpose()?;
                let elevation = match child.attr("elevation") {
                    Some(raw) => parse_f64_vec("hfield", "elevation", raw, child.span)?,
                    None => Vec::new(),
                };
                assets.hfields.push(MjcfHfieldAsset {
                    name,
                    file: raw_file,
                    resolved_path,
                    nrow,
                    ncol,
                    size,
                    elevation,
                });
            }
            "material" => {
                let (_, merged) = resolve_default_attrs(child, &["material"], None, defaults)?;
                check_allowed_merged(
                    "material",
                    child.span,
                    &merged,
                    &[
                        "name",
                        "rgba",
                        "texture",
                        "texrepeat",
                        "texuniform",
                        "reflectance",
                        "shininess",
                        "specular",
                        "emission",
                        "metallic",
                        "roughness",
                    ],
                    options.parse_mode,
                    receipt,
                )?;
                let name = merged
                    .get("name")
                    .cloned()
                    .ok_or(MjcfError::MissingAttribute {
                        element: "material".to_string(),
                        attribute: "name",
                        at: child.span,
                    })?;
                let rgba = match merged.get("rgba") {
                    Some(s) => parse_f64_exact::<4>("material", "rgba", s, child.span)?,
                    None => [1.0, 1.0, 1.0, 1.0],
                };
                assets.materials.push(MjcfMaterialAsset {
                    name,
                    rgba,
                    texture: merged.get("texture").cloned(),
                    specular: merged
                        .get("specular")
                        .map(|s| parse_f64_scalar("material", "specular", s, child.span))
                        .transpose()?,
                    shininess: merged
                        .get("shininess")
                        .map(|s| parse_f64_scalar("material", "shininess", s, child.span))
                        .transpose()?,
                    reflectance: merged
                        .get("reflectance")
                        .map(|s| parse_f64_scalar("material", "reflectance", s, child.span))
                        .transpose()?,
                    emission: merged
                        .get("emission")
                        .map(|s| parse_f64_scalar("material", "emission", s, child.span))
                        .transpose()?,
                    metallic: merged
                        .get("metallic")
                        .map(|s| parse_f64_scalar("material", "metallic", s, child.span))
                        .transpose()?,
                    roughness: merged
                        .get("roughness")
                        .map(|s| parse_f64_scalar("material", "roughness", s, child.span))
                        .transpose()?,
                    texrepeat: merged
                        .get("texrepeat")
                        .map(|s| parse_f64_exact::<2>("material", "texrepeat", s, child.span))
                        .transpose()?,
                });
            }
            "texture" => {
                let (_, merged) = resolve_default_attrs(child, &["texture"], None, defaults)?;
                check_allowed_merged(
                    "texture",
                    child.span,
                    &merged,
                    &[
                        "name",
                        "type",
                        "file",
                        "builtin",
                        "rgb1",
                        "rgb2",
                        "mark",
                        "markrgb",
                        "width",
                        "height",
                        "gridsize",
                        "gridlayout",
                        "content_type",
                        "random",
                        "nchannel",
                        "colorspace",
                        "hflip",
                        "vflip",
                    ],
                    options.parse_mode,
                    receipt,
                )?;
                let raw_file = merged.get("file").cloned();
                let mut resolved_path = None;
                let mut derived = None;
                if let Some(ref rf) = raw_file {
                    let eff = if compiler.strip_path {
                        strip_asset_path_validated(rf).map_err(|source| MjcfError::AssetPath {
                            element: "texture".to_string(),
                            at: child.span,
                            source,
                        })?
                    } else {
                        rf.clone()
                    };
                    let res = resolve_asset_uri(
                        &eff,
                        options.base_dir.as_deref(),
                        tex_sub,
                        &options.package_roots,
                        options.allow_unresolved_packages,
                    )
                    .map_err(|source| MjcfError::AssetPath {
                        element: "texture".to_string(),
                        at: child.span,
                        source,
                    })?;
                    derived = Some(file_stem(&res.normalized_relative));
                    receipt.resolved_assets.push(ResolvedAssetRecord {
                        raw_uri: rf.clone(),
                        normalized_relative: res.normalized_relative,
                        package: res.package,
                        resolved_path: res.resolved.clone(),
                        unresolved_package: res.unresolved_package,
                    });
                    resolved_path = Some(res.resolved);
                }
                let name = merged
                    .get("name")
                    .cloned()
                    .or(derived)
                    .unwrap_or_else(|| format!("texture_{}", assets.textures.len()));
                let tex_type = merged
                    .get("type")
                    .cloned()
                    .unwrap_or_else(|| "cube".to_string());
                assets.textures.push(MjcfTextureAsset {
                    name,
                    tex_type,
                    file: raw_file,
                    resolved_path,
                    builtin: merged.get("builtin").cloned(),
                    rgb1: merged
                        .get("rgb1")
                        .map(|s| parse_f64_exact::<3>("texture", "rgb1", s, child.span))
                        .transpose()?,
                    rgb2: merged
                        .get("rgb2")
                        .map(|s| parse_f64_exact::<3>("texture", "rgb2", s, child.span))
                        .transpose()?,
                    width: merged
                        .get("width")
                        .map(|s| parse_usize_scalar("texture", "width", s, child.span))
                        .transpose()?,
                    height: merged
                        .get("height")
                        .map(|s| parse_usize_scalar("texture", "height", s, child.span))
                        .transpose()?,
                });
            }
            "skin" => {
                // MuJoCo accepts <skin> both inside <asset> (canonical writer
                // output, `xml_native_reader.cc:1808`) and at top-level `<mujoco>`.
                skins.push(parse_mjcf_skin(child, compiler, options, receipt)?);
            }
            _ => handle_unknown_element(
                "asset",
                child,
                options.parse_mode,
                receipt,
                "unsupported child inside <asset>",
            )?,
        }
    }
    Ok(())
}

struct BodyParseCtx<'a> {
    compiler: &'a MjcfCompiler,
    defaults: &'a BTreeMap<String, MjcfDefaultClass>,
    options: &'a MjcfParseOptions,
    receipt: &'a mut RobotImportReceipt,
    recorded_dims: &'a mut BTreeSet<(String, String, String)>,
    unnamed_body_counter: &'a mut usize,
    joint_tx_map: &'a mut BTreeMap<String, TransmissionKind>,
    total_bodies: &'a mut usize,
    total_joints: &'a mut usize,
    total_geoms: &'a mut usize,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn parse_body_children(
    children: &[XmlElement],
    frame_pose: MjcfPose,
    inherited_class: Option<&str>,
    name_suffix: &str,
    out_bodies: &mut Vec<MjcfBody>,
    out_geoms: &mut Vec<MjcfGeom>,
    out_sites: &mut Vec<MjcfSite>,
    out_cameras: &mut Vec<MjcfCamera>,
    out_lights: &mut Vec<MjcfLight>,
    out_attaches: &mut Vec<MjcfAttach>,
    out_flexcomps: &mut Vec<MjcfFlexComp>,
    mut out_joints: Option<&mut Vec<MjcfJoint>>,
    mut out_inertial: Option<&mut Option<MjcfInertial>>,
    ctx: &mut BodyParseCtx<'_>,
) -> Result<(), MjcfError> {
    for child in children {
        match child.name.as_str() {
            "body" => {
                let body = parse_body(child, frame_pose, inherited_class, name_suffix, ctx)?;
                out_bodies.push(body);
            }
            "frame" => {
                check_allowed_attrs_raw(
                    child,
                    &[
                        "name",
                        "childclass",
                        "pos",
                        "quat",
                        "axisangle",
                        "euler",
                        "xyaxes",
                        "zaxis",
                    ],
                    ctx.options.parse_mode,
                    ctx.receipt,
                )?;
                let mut map = BTreeMap::new();
                for attr in &child.attributes {
                    map.insert(attr.name.clone(), attr.value.clone());
                }
                let local = parse_pose_from_map("frame", child.span, &map, ctx.compiler)?;
                let composed = frame_pose.compose(local);
                let next_class = child.attr("childclass").or(inherited_class);
                if let Some(cls) = next_class
                    && !ctx.defaults.contains_key(cls)
                {
                    return Err(MjcfError::DefaultClass {
                        detail: format!("unknown childclass {cls:?} on <frame>"),
                        at: child.span,
                    });
                }
                parse_body_children(
                    &child.children,
                    composed,
                    next_class,
                    name_suffix,
                    out_bodies,
                    out_geoms,
                    out_sites,
                    out_cameras,
                    out_lights,
                    out_attaches,
                    out_flexcomps,
                    out_joints.as_deref_mut(),
                    out_inertial.as_deref_mut(),
                    ctx,
                )?;
            }
            "replicate" => {
                check_allowed_attrs_raw(
                    child,
                    &[
                        "count",
                        "sep",
                        "offset",
                        "euler",
                        "axisangle",
                        "xyaxes",
                        "zaxis",
                        "quat",
                    ],
                    ctx.options.parse_mode,
                    ctx.receipt,
                )?;
                // MuJoCo `xml_native_reader.cc:1919-2270`: direct `<joint>` / `<freejoint>`
                // children inside `<replicate>` are forbidden (wrap them inside a `<body>`).
                for rchild in &child.children {
                    if matches!(rchild.name.as_str(), "joint" | "freejoint") {
                        return Err(MjcfError::InvalidValue {
                            element: "replicate".to_string(),
                            attribute: rchild.name.clone(),
                            detail: format!(
                                "<{}> cannot be a direct child of <replicate>; wrap it inside a child <body>",
                                rchild.name
                            ),
                            at: rchild.span,
                        });
                    }
                }
                let count_raw = child.attr("count").ok_or(MjcfError::MissingAttribute {
                    element: "replicate".to_string(),
                    attribute: "count",
                    at: child.span,
                })?;
                let count = parse_usize_scalar("replicate", "count", count_raw, child.span)?;
                if count > ctx.options.max_replicate_count {
                    return Err(MjcfError::ResourceBound {
                        what: "max_replicate_count",
                        limit: ctx.options.max_replicate_count,
                        at: child.span,
                    });
                }
                let sep = child.attr("sep").unwrap_or("");
                let mut step_map = BTreeMap::new();
                if let Some(s) = child.attr("offset") {
                    step_map.insert("pos".to_string(), s.to_string());
                }
                for key in ["quat", "axisangle", "euler", "xyaxes", "zaxis"] {
                    if let Some(s) = child.attr(key) {
                        step_map.insert(key.to_string(), s.to_string());
                    }
                }
                let step = parse_pose_from_map("replicate", child.span, &step_map, ctx.compiler)?;
                let width = if count <= 10 {
                    1
                } else {
                    (count - 1).to_string().len()
                };
                let mut running = MjcfPose::default();
                for i in 0..count {
                    let composed = frame_pose.compose(running);
                    let suffix = format!("{name_suffix}{sep}{i:0width$}");
                    parse_body_children(
                        &child.children,
                        composed,
                        inherited_class,
                        &suffix,
                        out_bodies,
                        out_geoms,
                        out_sites,
                        out_cameras,
                        out_lights,
                        out_attaches,
                        out_flexcomps,
                        out_joints.as_deref_mut(),
                        out_inertial.as_deref_mut(),
                        ctx,
                    )?;
                    running = running.compose(step);
                }
            }
            "attach" => {
                check_allowed_attrs_raw(
                    child,
                    &["model", "body", "prefix", "suffix"],
                    ctx.options.parse_mode,
                    ctx.receipt,
                )?;
                let model = child
                    .attr("model")
                    .ok_or(MjcfError::MissingAttribute {
                        element: "attach".to_string(),
                        attribute: "model",
                        at: child.span,
                    })?
                    .to_string();
                out_attaches.push(MjcfAttach {
                    model,
                    body: child.attr("body").map(str::to_string),
                    prefix: child.attr("prefix").map(str::to_string),
                    suffix: child.attr("suffix").map(str::to_string),
                    pose: frame_pose,
                });
            }
            "geom" => {
                let mut geom = parse_mjcf_geom(
                    child,
                    inherited_class,
                    ctx.compiler,
                    ctx.defaults,
                    ctx.options.parse_mode,
                    ctx.receipt,
                    ctx.recorded_dims,
                )?;
                geom.pose = frame_pose.compose(geom.pose);
                if !name_suffix.is_empty()
                    && let Some(ref mut n) = geom.name
                {
                    n.push_str(name_suffix);
                }
                // Defer `discard_visual` pruning until after `<contact>`, `<tendon>`, and
                // `<sensor>` sections are parsed so referenced geoms and inferred body
                // inertias are preserved (`user_model.cc:5600-5645`).
                *ctx.total_geoms += 1;
                out_geoms.push(geom);
            }
            "site" => {
                let mut site = parse_mjcf_site(
                    child,
                    inherited_class,
                    ctx.compiler,
                    ctx.defaults,
                    ctx.options.parse_mode,
                    ctx.receipt,
                )?;
                site.pose = frame_pose.compose(site.pose);
                if !name_suffix.is_empty()
                    && let Some(ref mut n) = site.name
                {
                    n.push_str(name_suffix);
                }
                out_sites.push(site);
            }
            "camera" => {
                let mut cam = parse_mjcf_camera(
                    child,
                    inherited_class,
                    ctx.compiler,
                    ctx.defaults,
                    ctx.options.parse_mode,
                    ctx.receipt,
                )?;
                cam.pose = frame_pose.compose(cam.pose);
                if !name_suffix.is_empty()
                    && let Some(ref mut n) = cam.name
                {
                    n.push_str(name_suffix);
                }
                out_cameras.push(cam);
            }
            "flexcomp" => {
                let mut fc = parse_mjcf_flexcomp(
                    child,
                    ctx.compiler,
                    ctx.options.parse_mode,
                    ctx.receipt,
                )?;
                fc.pose = frame_pose.compose(fc.pose);
                if !name_suffix.is_empty() {
                    fc.name.push_str(name_suffix);
                }
                out_flexcomps.push(fc);
            }
            "light" => {
                let mut light = parse_mjcf_light(
                    child,
                    inherited_class,
                    ctx.defaults,
                    ctx.options.parse_mode,
                    ctx.receipt,
                )?;
                let local_p = MjcfPose {
                    pos: light.pos,
                    quat: [1.0, 0.0, 0.0, 0.0],
                };
                light.pos = frame_pose.compose(local_p).pos;
                light.dir = quat_rotate_vec3(frame_pose.quat, light.dir);
                if !name_suffix.is_empty()
                    && let Some(ref mut n) = light.name
                {
                    n.push_str(name_suffix);
                }
                out_lights.push(light);
            }
            "inertial" => {
                let Some(ref mut slot) = out_inertial else {
                    return Err(MjcfError::UnknownElement {
                        parent: "worldbody".to_string(),
                        element: "inertial".to_string(),
                        at: child.span,
                    });
                };
                if slot.is_some() {
                    return Err(MjcfError::InvalidValue {
                        element: "inertial".to_string(),
                        attribute: "body".to_string(),
                        detail: "body declares multiple <inertial> elements".to_string(),
                        at: child.span,
                    });
                }
                let mut ine = parse_mjcf_inertial(
                    child,
                    ctx.compiler,
                    ctx.options.parse_mode,
                    ctx.receipt,
                    ctx.recorded_dims,
                )?;
                ine.pose = frame_pose.compose(ine.pose);
                **slot = Some(ine);
            }
            "joint" => {
                let Some(ref mut jvec) = out_joints else {
                    return Err(MjcfError::UnknownElement {
                        parent: "worldbody".to_string(),
                        element: "joint".to_string(),
                        at: child.span,
                    });
                };
                let mut jnt = parse_mjcf_joint(
                    child,
                    inherited_class,
                    ctx.compiler,
                    ctx.defaults,
                    ctx.options.parse_mode,
                    ctx.receipt,
                    ctx.recorded_dims,
                )?;
                // Transform joint anchor & axis through any enclosing <frame>.
                let anchor_offset = quat_rotate_vec3(frame_pose.quat, jnt.pos);
                jnt.pos = [
                    frame_pose.pos[0] + anchor_offset[0],
                    frame_pose.pos[1] + anchor_offset[1],
                    frame_pose.pos[2] + anchor_offset[2],
                ];
                jnt.axis = quat_rotate_vec3(frame_pose.quat, jnt.axis);
                if !name_suffix.is_empty()
                    && let Some(ref mut n) = jnt.name
                {
                    n.push_str(name_suffix);
                }
                if let Some(ref jname) = jnt.name {
                    ctx.joint_tx_map
                        .insert(jname.clone(), jnt.joint_type.transmission_kind());
                }
                *ctx.total_joints += 1;
                jvec.push(jnt);
            }
            "freejoint" => {
                let Some(ref mut jvec) = out_joints else {
                    return Err(MjcfError::UnknownElement {
                        parent: "worldbody".to_string(),
                        element: "freejoint".to_string(),
                        at: child.span,
                    });
                };
                check_allowed_attrs_raw(
                    child,
                    &["name", "group", "align"],
                    ctx.options.parse_mode,
                    ctx.receipt,
                )?;
                let mut name = child.attr("name").map(str::to_string);
                if !name_suffix.is_empty()
                    && let Some(ref mut n) = name
                {
                    n.push_str(name_suffix);
                }
                let group = match child.attr("group") {
                    Some(s) => parse_i32_scalar("freejoint", "group", s, child.span)?,
                    None => 0,
                };
                let align_free = match child.attr("align").map(str::trim) {
                    None | Some("auto") => None,
                    Some("true") => Some(true),
                    Some("false") => Some(false),
                    Some(other) => {
                        return Err(MjcfError::InvalidValue {
                            element: "freejoint".to_string(),
                            attribute: "align".to_string(),
                            detail: format!("expected auto|true|false, got {other:?}"),
                            at: child.attr_span("align").unwrap_or(child.span),
                        });
                    }
                };
                if let Some(ref jname) = name {
                    ctx.joint_tx_map
                        .insert(jname.clone(), TransmissionKind::Rotational);
                }
                *ctx.total_joints += 1;
                jvec.push(MjcfJoint {
                    name,
                    joint_type: MjcfJointType::Free,
                    class_name: None,
                    pos: [0.0, 0.0, 0.0],
                    axis: [0.0, 0.0, 1.0],
                    limited: false,
                    limited_raw: MjcfLimited::False,
                    range: None,
                    reference: 0.0,
                    spring_ref: 0.0,
                    stiffness: 0.0,
                    stiffness_poly: [0.0, 0.0],
                    damping: 0.0,
                    damping_poly: [0.0, 0.0],
                    spring_yield: None,
                    armature: 0.0,
                    frictionloss: 0.0,
                    margin: 0.0,
                    solref_limit: None,
                    solimp_limit: None,
                    solref_friction: None,
                    solimp_friction: None,
                    actuator_frc_range: None,
                    actuator_frc_limited: false,
                    actuator_gravcomp: false,
                    align_free,
                    group,
                    q_dims: Dimensionless::DIMS,
                    f_dims: Energy::DIMS,
                });
            }
            _ => {
                let parent_name = if out_joints.is_some() {
                    "body"
                } else {
                    "worldbody"
                };
                handle_unknown_element(
                    parent_name,
                    child,
                    ctx.options.parse_mode,
                    ctx.receipt,
                    "unsupported child inside MJCF body/worldbody",
                )?;
            }
        }
    }
    Ok(())
}

fn parse_body(
    el: &XmlElement,
    frame_pose: MjcfPose,
    inherited_class: Option<&str>,
    name_suffix: &str,
    ctx: &mut BodyParseCtx<'_>,
) -> Result<MjcfBody, MjcfError> {
    check_allowed_attrs_raw(
        el,
        &[
            "name",
            "childclass",
            "pos",
            "quat",
            "axisangle",
            "euler",
            "xyaxes",
            "zaxis",
            "mocap",
            "gravcomp",
            "sleep",
            "simple",
            "fuse",
            "user",
        ],
        ctx.options.parse_mode,
        ctx.receipt,
    )?;
    let mut map = BTreeMap::new();
    for attr in &el.attributes {
        map.insert(attr.name.clone(), attr.value.clone());
    }
    let local_pose = parse_pose_from_map("body", el.span, &map, ctx.compiler)?;
    let pose = frame_pose.compose(local_pose);
    let name = match el.attr("name") {
        Some(n) => format!("{n}{name_suffix}"),
        None => {
            let idx = *ctx.unnamed_body_counter;
            *ctx.unnamed_body_counter += 1;
            format!("__body_{idx}{name_suffix}")
        }
    };
    let next_class = el.attr("childclass").or(inherited_class);
    if let Some(cls) = next_class
        && !ctx.defaults.contains_key(cls)
    {
        return Err(MjcfError::DefaultClass {
            detail: format!("unknown childclass {cls:?} on <body name={name:?}>"),
            at: el.span,
        });
    }
    let mocap = match el.attr("mocap") {
        Some(s) => parse_bool("body", "mocap", s, el.span)?,
        None => false,
    };
    let gravcomp = match el.attr("gravcomp") {
        Some(s) => parse_f64_scalar("body", "gravcomp", s, el.span)?,
        None => 0.0,
    };
    *ctx.total_bodies += 1;
    let mut inertial = None;
    let mut joints = Vec::new();
    let mut geoms = Vec::new();
    let mut sites = Vec::new();
    let mut cameras = Vec::new();
    let mut lights = Vec::new();
    let mut attaches = Vec::new();
    let mut flexcomps = Vec::new();
    let mut children = Vec::new();

    parse_body_children(
        &el.children,
        MjcfPose::default(),
        next_class,
        name_suffix,
        &mut children,
        &mut geoms,
        &mut sites,
        &mut cameras,
        &mut lights,
        &mut attaches,
        &mut flexcomps,
        Some(&mut joints),
        Some(&mut inertial),
        ctx,
    )?;

    Ok(MjcfBody {
        name,
        pose,
        childclass: el.attr("childclass").map(str::to_string),
        mocap,
        gravcomp,
        inertial,
        joints,
        geoms,
        sites,
        cameras,
        lights,
        attaches,
        flexcomps,
        children,
    })
}

fn parse_mjcf_inertial(
    el: &XmlElement,
    compiler: &MjcfCompiler,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<MjcfInertial, MjcfError> {
    check_allowed_attrs_raw(
        el,
        &[
            "pos",
            "quat",
            "axisangle",
            "euler",
            "xyaxes",
            "zaxis",
            "mass",
            "diaginertia",
            "fullinertia",
        ],
        mode,
        receipt,
    )?;
    let mut map = BTreeMap::new();
    for attr in &el.attributes {
        map.insert(attr.name.clone(), attr.value.clone());
    }
    if !map.contains_key("pos") {
        return Err(MjcfError::MissingAttribute {
            element: "inertial".to_string(),
            attribute: "pos",
            at: el.span,
        });
    }
    let mass_raw = map.get("mass").ok_or(MjcfError::MissingAttribute {
        element: "inertial".to_string(),
        attribute: "mass",
        at: el.span,
    })?;
    let mass_kg = parse_nonneg_f64("inertial", "mass", mass_raw, el.span)?;
    let has_full = map.contains_key("fullinertia");
    let has_diag = map.contains_key("diaginertia");
    if has_full && has_diag {
        return Err(MjcfError::InvalidValue {
            element: "inertial".to_string(),
            attribute: "fullinertia".to_string(),
            detail: "fullinertia and diaginertia are mutually exclusive".to_string(),
            at: el.span,
        });
    }
    if has_full
        && ["quat", "axisangle", "euler", "xyaxes", "zaxis"]
            .iter()
            .any(|k| map.contains_key(*k))
    {
        return Err(MjcfError::InvalidValue {
            element: "inertial".to_string(),
            attribute: "fullinertia".to_string(),
            detail: "fullinertia is mutually exclusive with orientation attributes".to_string(),
            at: el.span,
        });
    }
    let pose = parse_pose_from_map("inertial", el.span, &map, compiler)?;
    let diag_inertia = map
        .get("diaginertia")
        .map(|s| parse_f64_exact::<3>("inertial", "diaginertia", s, el.span))
        .transpose()?;
    // MuJoCo XML fullinertia order is [Ixx, Iyy, Izz, Ixy, Ixz, Iyz].
    // Convert to canonical upper-triangle order [Ixx, Ixy, Ixz, Iyy, Iyz, Izz].
    let full_inertia_upper = match map.get("fullinertia") {
        Some(s) => {
            let [ixx, iyy, izz, ixy, ixz, iyz] =
                parse_f64_exact::<6>("inertial", "fullinertia", s, el.span)?;
            record_dim(
                receipt,
                recorded_dims,
                "inertial",
                "fullinertia",
                "body",
                vec![INERTIA_DIMS; 6],
            );
            Some([ixx, ixy, ixz, iyy, iyz, izz])
        }
        None => None,
    };
    record_dim(
        receipt,
        recorded_dims,
        "inertial",
        "mass",
        "body",
        vec![Mass::DIMS],
    );
    if diag_inertia.is_some() {
        record_dim(
            receipt,
            recorded_dims,
            "inertial",
            "diaginertia",
            "body",
            vec![INERTIA_DIMS; 3],
        );
    }
    Ok(MjcfInertial {
        pose,
        mass_kg,
        diag_inertia,
        full_inertia_upper,
    })
}

#[allow(clippy::too_many_lines)]
fn parse_mjcf_joint(
    el: &XmlElement,
    inherited_class: Option<&str>,
    compiler: &MjcfCompiler,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<MjcfJoint, MjcfError> {
    let (class_name, merged) = resolve_default_attrs(el, &["joint"], inherited_class, defaults)?;
    check_allowed_merged(
        "joint",
        el.span,
        &merged,
        &[
            "name",
            "type",
            "group",
            "pos",
            "axis",
            "springdamper",
            "limited",
            "actuatorfrclimited",
            "range",
            "actuatorfrcrange",
            "actuatorgravcomp",
            "solreflimit",
            "solimplimit",
            "solreffriction",
            "solimpfriction",
            "stiffness",
            "stiffnesspoly",
            "ref",
            "springref",
            "springyield",
            "armature",
            "damping",
            "dampingpoly",
            "frictionloss",
            "margin",
            "align",
            "user",
        ],
        mode,
        receipt,
    )?;
    let name = merged.get("name").cloned();
    let joint_type = match merged.get("type").map(|s| s.trim()) {
        None | Some("hinge") => MjcfJointType::Hinge,
        Some("slide") => MjcfJointType::Slide,
        Some("ball") => MjcfJointType::Ball,
        Some("free") => MjcfJointType::Free,
        Some(other) => {
            return Err(MjcfError::InvalidValue {
                element: "joint".to_string(),
                attribute: "type".to_string(),
                detail: format!("expected hinge|slide|ball|free, got {other:?}"),
                at: el.span,
            });
        }
    };
    let tx = joint_type.transmission_kind();
    let is_angular = matches!(joint_type, MjcfJointType::Hinge | MjcfJointType::Ball);
    let conv_q = |v: f64| -> f64 {
        if is_angular {
            compiler.angle.to_radians(v)
        } else {
            v
        }
    };
    let pos = match merged.get("pos") {
        Some(s) => parse_f64_exact::<3>("joint", "pos", s, el.span)?,
        None => [0.0, 0.0, 0.0],
    };
    let axis = match merged.get("axis") {
        Some(s) => {
            let a = parse_f64_exact::<3>("joint", "axis", s, el.span)?;
            let n2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
            if !n2.is_finite() || n2 <= 0.0 {
                return Err(MjcfError::InvalidValue {
                    element: "joint".to_string(),
                    attribute: "axis".to_string(),
                    detail: "joint axis must be nonzero".to_string(),
                    at: el.span,
                });
            }
            a
        }
        None => [0.0, 0.0, 1.0],
    };
    let limited_raw = match merged.get("limited") {
        Some(s) => parse_limited("joint", "limited", s, el.span)?,
        None => MjcfLimited::Auto,
    };
    let range = match merged.get("range") {
        Some(s) => {
            let r = parse_f64_exact::<2>("joint", "range", s, el.span)?;
            let r_si = [conv_q(r[0]), conv_q(r[1])];
            if r_si[0] > r_si[1] {
                return Err(MjcfError::InvalidValue {
                    element: "joint".to_string(),
                    attribute: "range".to_string(),
                    detail: format!("lower ({}) exceeds upper ({})", r_si[0], r_si[1]),
                    at: el.span,
                });
            }
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "range",
                tx.as_str(),
                vec![tx.q_dims(); 2],
            );
            Some(r_si)
        }
        None => None,
    };
    let limited = limited_raw.resolve(compiler.auto_limits, range.is_some());
    let reference = match merged.get("ref") {
        Some(s) => conv_q(parse_f64_scalar("joint", "ref", s, el.span)?),
        None => 0.0,
    };
    let spring_ref = match merged.get("springref") {
        Some(s) => conv_q(parse_f64_scalar("joint", "springref", s, el.span)?),
        None => 0.0,
    };
    let stiffness = match merged.get("stiffness") {
        Some(s) => {
            let v = parse_nonneg_f64("joint", "stiffness", s, el.span)?;
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "stiffness",
                tx.as_str(),
                vec![tx.stiffness_dims()],
            );
            v
        }
        None => 0.0,
    };
    let stiffness_poly = match merged.get("stiffnesspoly") {
        Some(s) => {
            let v = parse_f64_exact::<2>("joint", "stiffnesspoly", s, el.span)?;
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "stiffnesspoly",
                tx.as_str(),
                tx.stiffness_poly_dims().to_vec(),
            );
            v
        }
        None => [0.0, 0.0],
    };
    let damping = match merged.get("damping") {
        Some(s) => {
            let v = parse_nonneg_f64("joint", "damping", s, el.span)?;
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "damping",
                tx.as_str(),
                vec![tx.damping_dims()],
            );
            v
        }
        None => 0.0,
    };
    let damping_poly = match merged.get("dampingpoly") {
        Some(s) => {
            let v = parse_f64_exact::<2>("joint", "dampingpoly", s, el.span)?;
            if v[0] < 0.0 || v[1] < 0.0 {
                return Err(MjcfError::InvalidValue {
                    element: "joint".to_string(),
                    attribute: "dampingpoly".to_string(),
                    detail: format!(
                        "expected non-negative polynomial damping coefficients, got [{}, {}]",
                        v[0], v[1]
                    ),
                    at: el.span,
                });
            }
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "dampingpoly",
                tx.as_str(),
                tx.damping_poly_dims().to_vec(),
            );
            v
        }
        None => [0.0, 0.0],
    };
    let spring_yield = match merged.get("springyield") {
        Some(s) => {
            let v = conv_q(parse_nonneg_f64("joint", "springyield", s, el.span)?);
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "springyield",
                tx.as_str(),
                vec![tx.q_dims()],
            );
            Some(v)
        }
        None => None,
    };
    let armature = match merged.get("armature") {
        Some(s) => {
            let v = parse_nonneg_f64("joint", "armature", s, el.span)?;
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "armature",
                tx.as_str(),
                vec![tx.armature_dims()],
            );
            v
        }
        None => 0.0,
    };
    let frictionloss = match merged.get("frictionloss") {
        Some(s) => {
            let v = parse_nonneg_f64("joint", "frictionloss", s, el.span)?;
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "frictionloss",
                tx.as_str(),
                vec![tx.f_dims()],
            );
            v
        }
        None => 0.0,
    };
    let margin = match merged.get("margin") {
        Some(s) => conv_q(parse_nonneg_f64("joint", "margin", s, el.span)?),
        None => 0.0,
    };
    let solref_limit = match merged.get("solreflimit") {
        Some(s) => {
            let sr = parse_solref("joint", "solreflimit", s, el.span)?;
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "solreflimit",
                tx.as_str(),
                sr.schema_dims().to_vec(),
            );
            Some(sr)
        }
        None => None,
    };
    let solimp_limit = merged
        .get("solimplimit")
        .map(|s| parse_solimp("joint", "solimplimit", s, el.span))
        .transpose()?;
    let solref_friction = merged
        .get("solreffriction")
        .map(|s| parse_solref("joint", "solreffriction", s, el.span))
        .transpose()?;
    let solimp_friction = merged
        .get("solimpfriction")
        .map(|s| parse_solimp("joint", "solimpfriction", s, el.span))
        .transpose()?;
    let actuator_frc_range = match merged.get("actuatorfrcrange") {
        Some(s) => {
            let r = parse_f64_exact::<2>("joint", "actuatorfrcrange", s, el.span)?;
            if r[0] > r[1] {
                return Err(MjcfError::InvalidValue {
                    element: "joint".to_string(),
                    attribute: "actuatorfrcrange".to_string(),
                    detail: "lower exceeds upper".to_string(),
                    at: el.span,
                });
            }
            record_dim(
                receipt,
                recorded_dims,
                "joint",
                "actuatorfrcrange",
                tx.as_str(),
                vec![tx.f_dims(); 2],
            );
            Some(r)
        }
        None => None,
    };
    let actuator_frc_limited = match merged.get("actuatorfrclimited") {
        Some(s) => parse_limited("joint", "actuatorfrclimited", s, el.span)?,
        None => MjcfLimited::Auto,
    }
    .resolve(compiler.auto_limits, actuator_frc_range.is_some());
    let actuator_gravcomp = match merged.get("actuatorgravcomp") {
        Some(s) => parse_bool("joint", "actuatorgravcomp", s, el.span)?,
        None => false,
    };
    let align_free = match merged.get("align").map(|s| s.trim()) {
        None | Some("auto") => None,
        Some("true") => Some(true),
        Some("false") => Some(false),
        Some(other) => {
            return Err(MjcfError::InvalidValue {
                element: "joint".to_string(),
                attribute: "align".to_string(),
                detail: format!("expected auto|true|false, got {other:?}"),
                at: el.span,
            });
        }
    };
    let group = match merged.get("group") {
        Some(s) => parse_i32_scalar("joint", "group", s, el.span)?,
        None => 0,
    };
    Ok(MjcfJoint {
        name,
        joint_type,
        class_name,
        pos,
        axis,
        limited,
        limited_raw,
        range,
        reference,
        spring_ref,
        stiffness,
        stiffness_poly,
        damping,
        damping_poly,
        spring_yield,
        armature,
        frictionloss,
        margin,
        solref_limit,
        solimp_limit,
        solref_friction,
        solimp_friction,
        actuator_frc_range,
        actuator_frc_limited,
        actuator_gravcomp,
        align_free,
        group,
        q_dims: tx.q_dims(),
        f_dims: tx.f_dims(),
    })
}

#[allow(clippy::too_many_lines)]
fn parse_mjcf_geom(
    el: &XmlElement,
    inherited_class: Option<&str>,
    compiler: &MjcfCompiler,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<MjcfGeom, MjcfError> {
    let (class_name, merged) = resolve_default_attrs(el, &["geom"], inherited_class, defaults)?;
    check_allowed_merged(
        "geom",
        el.span,
        &merged,
        &[
            "name",
            "type",
            "contype",
            "conaffinity",
            "condim",
            "group",
            "priority",
            "size",
            "material",
            "rgba",
            "friction",
            "mass",
            "density",
            "shellinertia",
            "solmix",
            "solref",
            "solimp",
            "margin",
            "gap",
            "adhesion",
            "fromto",
            "pos",
            "quat",
            "axisangle",
            "euler",
            "xyaxes",
            "zaxis",
            "mesh",
            "hfield",
            "fluidshape",
            "fluidcoef",
            "fitscale",
            "surfacevel",
            "user",
        ],
        mode,
        receipt,
    )?;
    let geom_type = match merged.get("type").map(|s| s.trim()) {
        None => {
            if merged.contains_key("mesh") {
                MjcfGeomType::Mesh
            } else if merged.contains_key("hfield") {
                MjcfGeomType::Hfield
            } else {
                MjcfGeomType::Sphere
            }
        }
        Some(t) => parse_geom_type("geom", t, el.span)?,
    };
    let mut size = [0.0_f64; 3];
    let mut size_len = 0usize;
    if let Some(s) = merged.get("size") {
        let vals = parse_f64_vec("geom", "size", s, el.span)?;
        if vals.is_empty() || vals.len() > 3 {
            return Err(MjcfError::InvalidValue {
                element: "geom".to_string(),
                attribute: "size".to_string(),
                detail: format!("expected 1..=3 size values, got {}", vals.len()),
                at: el.span,
            });
        }
        for (i, &v) in vals.iter().enumerate() {
            if v < 0.0 {
                return Err(MjcfError::InvalidValue {
                    element: "geom".to_string(),
                    attribute: "size".to_string(),
                    detail: "geom size must be non-negative".to_string(),
                    at: el.span,
                });
            }
            size[i] = v;
        }
        size_len = vals.len();
    }
    let fromto = match merged.get("fromto") {
        Some(s) => Some(parse_f64_exact::<6>("geom", "fromto", s, el.span)?),
        None => None,
    };
    let pose = if let Some(ft) = fromto {
        let (p, half_len) = fromto_to_pose("geom", ft, el.span)?;
        match geom_type {
            MjcfGeomType::Capsule | MjcfGeomType::Cylinder => {
                size[1] = half_len;
                size_len = size_len.max(2);
            }
            MjcfGeomType::Box | MjcfGeomType::Ellipsoid => {
                if size_len == 1 {
                    size[1] = size[0];
                }
                size[2] = half_len;
                size_len = 3;
            }
            _ => {}
        }
        p
    } else {
        parse_pose_from_map("geom", el.span, &merged, compiler)?
    };
    let contype = match merged.get("contype") {
        Some(s) => parse_u32_scalar("geom", "contype", s, el.span)?,
        None => 1,
    };
    let conaffinity = match merged.get("conaffinity") {
        Some(s) => parse_u32_scalar("geom", "conaffinity", s, el.span)?,
        None => 1,
    };
    let condim = match merged.get("condim") {
        Some(s) => parse_condim("geom", s, el.span)?,
        None => 3,
    };
    let group = match merged.get("group") {
        Some(s) => parse_i32_scalar("geom", "group", s, el.span)?,
        None => 0,
    };
    let priority = match merged.get("priority") {
        Some(s) => parse_i32_scalar("geom", "priority", s, el.span)?,
        None => 0,
    };
    let (friction, friction_5tuple) = match merged.get("friction") {
        Some(s) => {
            let vals = parse_f64_vec("geom", "friction", s, el.span)?;
            if vals.is_empty()
                || (vals.len() > 3 && vals.len() != 5)
                || vals.iter().any(|&x| x < 0.0)
            {
                return Err(MjcfError::InvalidValue {
                    element: "geom".to_string(),
                    attribute: "friction".to_string(),
                    detail: "friction expects 1..=3 or 5 non-negative floats".to_string(),
                    at: el.span,
                });
            }
            record_dim(
                receipt,
                recorded_dims,
                "geom",
                "friction",
                "contact",
                vec![Dimensionless::DIMS, Length::DIMS, Length::DIMS],
            );
            if vals.len() == 5 {
                let f5 = [vals[0], vals[1], vals[2], vals[3], vals[4]];
                ([f5[0], f5[2], f5[3]], Some(f5))
            } else {
                let mut fr = [1.0, 0.005, 0.0001];
                for (i, &v) in vals.iter().enumerate() {
                    fr[i] = v;
                }
                (fr, None)
            }
        }
        None => ([1.0, 0.005, 0.0001], None),
    };
    let solmix = match merged.get("solmix") {
        Some(s) => parse_nonneg_f64("geom", "solmix", s, el.span)?,
        None => 1.0,
    };
    let solref = match merged.get("solref") {
        Some(s) => {
            let sr = parse_solref("geom", "solref", s, el.span)?;
            record_dim(
                receipt,
                recorded_dims,
                "geom",
                "solref",
                if matches!(sr, MjcfSolRef::TimeConstDampRatio { .. }) {
                    "standard"
                } else {
                    "direct"
                },
                sr.contact_dims().to_vec(),
            );
            sr
        }
        None => MjcfSolRef::default(),
    };
    let solimp = match merged.get("solimp") {
        Some(s) => parse_solimp("geom", "solimp", s, el.span)?,
        None => [0.9, 0.95, 0.001, 0.5, 2.0],
    };
    let margin = match merged.get("margin") {
        Some(s) => parse_nonneg_f64("geom", "margin", s, el.span)?,
        None => 0.0,
    };
    let gap = match merged.get("gap") {
        Some(s) => parse_nonneg_f64("geom", "gap", s, el.span)?,
        None => 0.0,
    };
    let adhesion = match merged.get("adhesion") {
        Some(s) => parse_nonneg_f64("geom", "adhesion", s, el.span)?,
        None => 0.0,
    };
    let mass = merged
        .get("mass")
        .map(|s| parse_nonneg_f64("geom", "mass", s, el.span))
        .transpose()?;
    let density = match merged.get("density") {
        Some(s) => parse_nonneg_f64("geom", "density", s, el.span)?,
        None => 1000.0,
    };
    let shell_inertia = match merged.get("shellinertia") {
        Some(s) => parse_bool("geom", "shellinertia", s, el.span)?,
        None => false,
    };
    let rgba = merged
        .get("rgba")
        .map(|s| parse_f64_exact::<4>("geom", "rgba", s, el.span))
        .transpose()?;
    let surface_vel = match merged.get("surfacevel") {
        Some(s) => {
            let vals = parse_f64_vec("geom", "surfacevel", s, el.span)?;
            if vals.len() != 3 && vals.len() != 6 {
                return Err(MjcfError::InvalidValue {
                    element: "geom".to_string(),
                    attribute: "surfacevel".to_string(),
                    detail: format!("surfacevel expects 3 or 6 finite floats, got {}", vals.len()),
                    at: el.span,
                });
            }
            let mut out = [0.0_f64; 6];
            for (i, &v) in vals.iter().enumerate() {
                out[i] = v;
            }
            out
        }
        None => [0.0; 6],
    };
    let fluid_shape_ellipsoid = match merged.get("fluidshape").map(String::as_str) {
        None => false,
        Some(s) if s.eq_ignore_ascii_case("none") => false,
        Some(s) if s.eq_ignore_ascii_case("ellipsoid") => true,
        Some(other) => {
            return Err(MjcfError::InvalidValue {
                element: "geom".to_string(),
                attribute: "fluidshape".to_string(),
                detail: format!("fluidshape must be 'none' or 'ellipsoid', got '{other}'"),
                at: el.span,
            });
        }
    };
    let fluid_coef = match merged.get("fluidcoef") {
        Some(s) => {
            let vals = parse_f64_vec("geom", "fluidcoef", s, el.span)?;
            if vals.is_empty() || vals.len() > 5 || vals.iter().any(|v| !v.is_finite() || *v < 0.0)
            {
                return Err(MjcfError::InvalidValue {
                    element: "geom".to_string(),
                    attribute: "fluidcoef".to_string(),
                    detail: format!(
                        "fluidcoef expects 1..=5 finite non-negative floats, got {}",
                        vals.len()
                    ),
                    at: el.span,
                });
            }
            let mut out = [0.5_f64, 0.25, 1.5, 1.0, 1.0];
            for (i, &v) in vals.iter().enumerate() {
                out[i] = v;
            }
            out
        }
        None => [0.5, 0.25, 1.5, 1.0, 1.0],
    };

    let mut plugin_instance = None;
    for sub in &el.children {
        if sub.name == "plugin" {
            check_allowed_attrs_raw(sub, &["instance"], mode, receipt)?;
            let inst = sub.attr("instance").map(str::trim).filter(|s| !s.is_empty());
            match inst {
                Some(name) => plugin_instance = Some(name.to_string()),
                None => {
                    return Err(MjcfError::InvalidValue {
                        element: "plugin".to_string(),
                        attribute: "instance".to_string(),
                        detail: "<geom><plugin> requires non-empty instance attribute".to_string(),
                        at: sub.span,
                    });
                }
            }
        } else {
            handle_unknown_element(
                "geom",
                sub,
                mode,
                receipt,
                "unsupported child inside <geom>",
            )?;
        }
    }

    Ok(MjcfGeom {
        name: merged.get("name").cloned(),
        geom_type,
        class_name,
        pose,
        size,
        size_len,
        fromto,
        contype,
        conaffinity,
        condim,
        group,
        priority,
        friction,
        friction_5tuple,
        solmix,
        solref,
        solimp,
        margin,
        gap,
        adhesion,
        mass,
        density,
        shell_inertia,
        material: merged.get("material").cloned(),
        rgba,
        mesh: merged.get("mesh").cloned(),
        hfield: merged.get("hfield").cloned(),
        plugin_instance,
        surface_vel,
        fluid_shape_ellipsoid,
        fluid_coef,
    })
}

fn parse_mjcf_site(
    el: &XmlElement,
    inherited_class: Option<&str>,
    compiler: &MjcfCompiler,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<MjcfSite, MjcfError> {
    let (_, merged) = resolve_default_attrs(el, &["site"], inherited_class, defaults)?;
    check_allowed_merged(
        "site",
        el.span,
        &merged,
        &[
            "name",
            "type",
            "size",
            "fromto",
            "pos",
            "quat",
            "axisangle",
            "euler",
            "xyaxes",
            "zaxis",
            "group",
            "material",
            "rgba",
            "mesh",
            "user",
        ],
        mode,
        receipt,
    )?;
    let site_type = match merged.get("type").map(|s| s.trim()) {
        None => MjcfGeomType::Sphere,
        Some(t) => parse_geom_type("site", t, el.span)?,
    };
    let mut size = [0.005, 0.005, 0.005];
    if let Some(s) = merged.get("size") {
        let vals = parse_f64_vec("site", "size", s, el.span)?;
        if vals.is_empty() || vals.len() > 3 {
            return Err(MjcfError::InvalidValue {
                element: "site".to_string(),
                attribute: "size".to_string(),
                detail: "site size expects 1..=3 floats".to_string(),
                at: el.span,
            });
        }
        for (i, &v) in vals.iter().enumerate() {
            size[i] = v;
        }
    }
    let fromto = merged
        .get("fromto")
        .map(|s| parse_f64_exact::<6>("site", "fromto", s, el.span))
        .transpose()?;
    let pose = if let Some(ft) = fromto {
        let (p, half_len) = fromto_to_pose("site", ft, el.span)?;
        size[1] = half_len;
        p
    } else {
        parse_pose_from_map("site", el.span, &merged, compiler)?
    };
    let group = match merged.get("group") {
        Some(s) => parse_i32_scalar("site", "group", s, el.span)?,
        None => 0,
    };
    let rgba = merged
        .get("rgba")
        .map(|s| parse_f64_exact::<4>("site", "rgba", s, el.span))
        .transpose()?;
    Ok(MjcfSite {
        name: merged.get("name").cloned(),
        site_type,
        pose,
        size,
        fromto,
        group,
        material: merged.get("material").cloned(),
        rgba,
        mesh: merged.get("mesh").cloned(),
    })
}

fn parse_mjcf_camera(
    el: &XmlElement,
    inherited_class: Option<&str>,
    compiler: &MjcfCompiler,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<MjcfCamera, MjcfError> {
    let (_, merged) = resolve_default_attrs(el, &["camera"], inherited_class, defaults)?;
    check_allowed_merged(
        "camera",
        el.span,
        &merged,
        &[
            "name",
            "mode",
            "pos",
            "quat",
            "axisangle",
            "euler",
            "xyaxes",
            "zaxis",
            "fovy",
            "ipd",
            "resolution",
            "sensorsize",
            "focal",
            "focalpixel",
            "principal",
            "principalpixel",
            "target",
            "orthographic",
            "projection",
            "distortion",
            "output",
            "user",
        ],
        mode,
        receipt,
    )?;
    let pose = parse_pose_from_map("camera", el.span, &merged, compiler)?;
    let mode_str = merged
        .get("mode")
        .cloned()
        .unwrap_or_else(|| "fixed".to_string());
    let mut projection = match merged.get("orthographic") {
        Some(s) if parse_bool("camera", "orthographic", s, el.span)? => {
            MjcfCameraProjection::Orthographic
        }
        _ => MjcfCameraProjection::Perspective,
    };
    if let Some(proj) = merged.get("projection") {
        projection = match proj.trim().to_ascii_lowercase().as_str() {
            "perspective" => MjcfCameraProjection::Perspective,
            "orthographic" => MjcfCameraProjection::Orthographic,
            "fisheye" => MjcfCameraProjection::Fisheye,
            other => {
                return Err(MjcfError::InvalidValue {
                    element: "camera".to_string(),
                    attribute: "projection".to_string(),
                    detail: format!(
                        "unsupported projection {other:?} (expected 'perspective', 'orthographic', or 'fisheye')"
                    ),
                    at: el.span,
                });
            }
        };
    }
    let orthographic = projection == MjcfCameraProjection::Orthographic;
    let distortion = match merged.get("distortion") {
        Some(s) => {
            let vals = parse_f64_vec("camera", "distortion", s, el.span)?;
            if vals.is_empty() || vals.len() > 8 {
                return Err(MjcfError::InvalidValue {
                    element: "camera".to_string(),
                    attribute: "distortion".to_string(),
                    detail: format!("distortion expects 1..=8 floats, got {}", vals.len()),
                    at: el.span,
                });
            }
            let mut arr = [0.0_f64; 8];
            for (i, &v) in vals.iter().enumerate() {
                arr[i] = v;
            }
            Some(arr)
        }
        None => None,
    };
    let output = merged.get("output").cloned();
    let fovy_rad = match merged.get("fovy") {
        Some(s) => {
            let v = parse_f64_scalar("camera", "fovy", s, el.span)?;
            if v <= 0.0 {
                return Err(MjcfError::InvalidValue {
                    element: "camera".to_string(),
                    attribute: "fovy".to_string(),
                    detail: "fovy must be > 0".to_string(),
                    at: el.span,
                });
            }
            if orthographic {
                // In MuJoCo, orthographic `fovy` is vertical viewport extent [m], NOT an angle.
                v
            } else {
                // MuJoCo XML reference (`body/camera/@fovy`): perspective vertical FOV is
                // ALWAYS expressed in degrees, regardless of `<compiler angle="..."/>`.
                v * DEG_TO_RAD
            }
        }
        None => {
            if orthographic {
                2.0
            } else {
                45.0 * DEG_TO_RAD
            }
        }
    };
    let ipd_m = match merged.get("ipd") {
        Some(s) => parse_nonneg_f64("camera", "ipd", s, el.span)?,
        None => 0.068,
    };
    let resolution = match merged.get("resolution") {
        Some(s) => {
            let v = parse_u32_vec("camera", "resolution", s, el.span)?;
            if v.len() != 2 {
                return Err(MjcfError::InvalidValue {
                    element: "camera".to_string(),
                    attribute: "resolution".to_string(),
                    detail: "expected 2 integers".to_string(),
                    at: el.span,
                });
            }
            Some([v[0], v[1]])
        }
        None => None,
    };
    let sensor_size = merged
        .get("sensorsize")
        .map(|s| parse_f64_exact::<2>("camera", "sensorsize", s, el.span))
        .transpose()?;
    let focal = merged
        .get("focal")
        .map(|s| parse_f64_exact::<2>("camera", "focal", s, el.span))
        .transpose()?;
    let focal_pixel = merged
        .get("focalpixel")
        .map(|s| parse_f64_exact::<2>("camera", "focalpixel", s, el.span))
        .transpose()?;
    let principal = merged
        .get("principal")
        .map(|s| parse_f64_exact::<2>("camera", "principal", s, el.span))
        .transpose()?;
    let principal_pixel = merged
        .get("principalpixel")
        .map(|s| parse_f64_exact::<2>("camera", "principalpixel", s, el.span))
        .transpose()?;
    Ok(MjcfCamera {
        name: merged.get("name").cloned(),
        mode: mode_str,
        pose,
        fovy_rad,
        ipd_m,
        target: merged.get("target").cloned(),
        resolution,
        orthographic,
        projection,
        distortion,
        output,
        sensor_size,
        focal,
        focal_pixel,
        principal,
        principal_pixel,
    })
}

fn parse_mjcf_light(
    el: &XmlElement,
    inherited_class: Option<&str>,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<MjcfLight, MjcfError> {
    let (_, merged) = resolve_default_attrs(el, &["light"], inherited_class, defaults)?;
    check_allowed_merged(
        "light",
        el.span,
        &merged,
        &[
            "name",
            "class",
            "mode",
            "pos",
            "dir",
            "directional",
            "castshadow",
            "active",
            "diffuse",
            "ambient",
            "specular",
            "attenuation",
            "cutoff",
            "exponent",
            "target",
            "bulbradius",
            "type",
            "intensity",
            "range",
        ],
        mode,
        receipt,
    )?;
    let mut l = MjcfLight::default();
    l.name = merged.get("name").cloned();
    if let Some(m) = merged.get("mode") {
        l.mode = m.clone();
    }
    l.target = merged.get("target").cloned();
    if let Some(s) = merged.get("directional")
        && parse_bool("light", "directional", s, el.span)?
    {
        l.light_type = MjcfLightType::Directional;
    }
    if let Some(t) = merged.get("type") {
        l.light_type = match t.trim().to_ascii_lowercase().as_str() {
            "spot" => MjcfLightType::Spot,
            "directional" => MjcfLightType::Directional,
            "point" => MjcfLightType::Point,
            other => {
                return Err(MjcfError::InvalidValue {
                    element: "light".to_string(),
                    attribute: "type".to_string(),
                    detail: format!("unsupported light type {other:?} (expected spot|directional|point)"),
                    at: el.span,
                });
            }
        };
    }
    if let Some(s) = merged.get("pos") {
        l.pos = parse_f64_exact::<3>("light", "pos", s, el.span)?;
    }
    if let Some(s) = merged.get("dir") {
        l.dir = parse_f64_exact::<3>("light", "dir", s, el.span)?;
    }
    if let Some(s) = merged.get("active") {
        l.active = parse_bool("light", "active", s, el.span)?;
    }
    if let Some(s) = merged.get("castshadow") {
        l.castshadow = parse_bool("light", "castshadow", s, el.span)?;
    }
    if let Some(s) = merged.get("diffuse") {
        l.diffuse = parse_f64_exact::<3>("light", "diffuse", s, el.span)?;
    }
    if let Some(s) = merged.get("ambient") {
        l.ambient = parse_f64_exact::<3>("light", "ambient", s, el.span)?;
    }
    if let Some(s) = merged.get("specular") {
        l.specular = parse_f64_exact::<3>("light", "specular", s, el.span)?;
    }
    if let Some(s) = merged.get("attenuation") {
        l.attenuation = parse_f64_exact::<3>("light", "attenuation", s, el.span)?;
    }
    if let Some(s) = merged.get("cutoff") {
        l.cutoff_deg = parse_nonneg_f64("light", "cutoff", s, el.span)?;
    }
    if let Some(s) = merged.get("exponent") {
        l.exponent = parse_nonneg_f64("light", "exponent", s, el.span)?;
    }
    if let Some(s) = merged.get("intensity") {
        l.intensity = parse_nonneg_f64("light", "intensity", s, el.span)?;
    }
    if let Some(s) = merged.get("bulbradius") {
        l.bulbradius = parse_nonneg_f64("light", "bulbradius", s, el.span)?;
    }
    if let Some(s) = merged.get("range") {
        l.range = parse_nonneg_f64("light", "range", s, el.span)?;
    }
    Ok(l)
}

fn parse_mjcf_skin(
    el: &XmlElement,
    compiler: &MjcfCompiler,
    options: &MjcfParseOptions,
    receipt: &mut RobotImportReceipt,
) -> Result<MjcfSkin, MjcfError> {
    check_allowed_attrs_raw(
        el,
        &[
            "name", "file", "material", "rgba", "inflate", "vertex", "texcoord", "face", "group",
        ],
        options.parse_mode,
        receipt,
    )?;
    let raw_file = el.attr("file").map(str::to_string);
    let mut resolved_path = None;
    let mut derived_name = None;
    if let Some(ref rf) = raw_file {
        let sub = compiler.mesh_dir.as_deref().or(compiler.asset_dir.as_deref());
        let res = resolve_asset_uri(
            rf,
            options.base_dir.as_deref(),
            sub,
            &options.package_roots,
            options.allow_unresolved_packages,
        )
        .map_err(|source| MjcfError::AssetPath {
            element: "skin".to_string(),
            source,
            at: el.span,
        })?;
        derived_name = std::path::Path::new(&res.normalized_relative)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::to_string);
        resolved_path = Some(res.resolved);
    }
    let name = el
        .attr("name")
        .map(str::to_string)
        .or(derived_name)
        .ok_or(MjcfError::MissingAttribute {
            element: "skin".to_string(),
            attribute: "name",
            at: el.span,
        })?;
    let rgba = match el.attr("rgba") {
        Some(s) => parse_f64_exact::<4>("skin", "rgba", s, el.span)?,
        None => [0.5, 0.5, 0.5, 1.0],
    };
    let inflate = match el.attr("inflate") {
        Some(s) => parse_f64_scalar("skin", "inflate", s, el.span)?,
        None => 0.0,
    };
    let group = match el.attr("group") {
        Some(s) => parse_i32_scalar("skin", "group", s, el.span)?,
        None => 0,
    };
    let vertex = match el.attr("vertex") {
        Some(s) => parse_f64_vec("skin", "vertex", s, el.span)?,
        None => Vec::new(),
    };
    let texcoord = match el.attr("texcoord") {
        Some(s) => parse_f64_vec("skin", "texcoord", s, el.span)?,
        None => Vec::new(),
    };
    let face = match el.attr("face") {
        Some(s) => parse_u32_vec("skin", "face", s, el.span)?,
        None => Vec::new(),
    };
    if vertex.len() % 3 != 0 {
        return Err(MjcfError::InvalidValue {
            element: "skin".to_string(),
            attribute: "vertex".to_string(),
            detail: "vertex coordinate count must be a multiple of 3".to_string(),
            at: el.span,
        });
    }
    if face.len() % 3 != 0 {
        return Err(MjcfError::InvalidValue {
            element: "skin".to_string(),
            attribute: "face".to_string(),
            detail: "face index count must be a multiple of 3".to_string(),
            at: el.span,
        });
    }
    let mut bones = Vec::new();
    for child in &el.children {
        if child.name == "bone" {
            check_allowed_attrs_raw(
                child,
                &["body", "bindpos", "bindquat", "vertid", "vertweight"],
                options.parse_mode,
                receipt,
            )?;
            let body = child
                .attr("body")
                .ok_or(MjcfError::MissingAttribute {
                    element: "bone".to_string(),
                    attribute: "body",
                    at: child.span,
                })?
                .to_string();
            let bindpos = match child.attr("bindpos") {
                Some(s) => parse_f64_exact::<3>("bone", "bindpos", s, child.span)?,
                None => [0.0, 0.0, 0.0],
            };
            let bindquat = match child.attr("bindquat") {
                Some(s) => parse_unit_quat_attr("bone", "bindquat", s, child.span)?,
                None => [1.0, 0.0, 0.0, 0.0],
            };
            let vertid = match child.attr("vertid") {
                Some(s) => parse_u32_vec("bone", "vertid", s, child.span)?,
                None => Vec::new(),
            };
            let vertweight = match child.attr("vertweight") {
                Some(s) => parse_f64_vec("bone", "vertweight", s, child.span)?,
                None => Vec::new(),
            };
            if vertid.len() != vertweight.len() {
                return Err(MjcfError::InvalidValue {
                    element: "bone".to_string(),
                    attribute: "vertweight".to_string(),
                    detail: format!(
                        "vertweight len {} != vertid len {}",
                        vertweight.len(),
                        vertid.len()
                    ),
                    at: child.span,
                });
            }
            bones.push(MjcfSkinBone {
                body,
                bindpos,
                bindquat,
                vertid,
                vertweight,
            });
        } else {
            handle_unknown_element(
                "skin",
                child,
                options.parse_mode,
                receipt,
                "unsupported child inside <skin>",
            )?;
        }
    }
    Ok(MjcfSkin {
        name,
        file: raw_file,
        resolved_path,
        material: el.attr("material").map(str::to_string),
        rgba,
        inflate,
        group,
        vertex,
        texcoord,
        face,
        bones,
    })
}

#[allow(clippy::too_many_lines)]
fn parse_mjcf_flexcomp(
    el: &XmlElement,
    compiler: &MjcfCompiler,
    mode: ParseMode,
    receipt: &mut RobotImportReceipt,
) -> Result<MjcfFlexComp, MjcfError> {
    check_allowed_attrs_raw(
        el,
        &[
            "name",
            "type",
            "count",
            "cellcount",
            "spacing",
            "scale",
            "mass",
            "inertiabox",
            "file",
            "mesh",
            "material",
            "rgba",
            "flatskin",
            "dim",
            "radius",
            "group",
            "origin",
            "pos",
            "quat",
            "axisangle",
            "euler",
            "xyaxes",
            "zaxis",
            "rigid",
            "point",
            "element",
            "texcoord",
            "dof",
        ],
        mode,
        receipt,
    )?;

    let name = el
        .attr("name")
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| MjcfError::MissingAttribute {
            element: "flexcomp".to_string(),
            attribute: "name",
            at: el.span,
        })?
        .to_string();

    let file = el
        .attr("file")
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let mesh = el
        .attr("mesh")
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if file.is_some() && mesh.is_some() {
        return Err(MjcfError::InvalidValue {
            element: "flexcomp".to_string(),
            attribute: "file".to_string(),
            detail: "cannot specify both 'file' and 'mesh' on <flexcomp>".to_string(),
            at: el.span,
        });
    }

    let comp_type = match el.attr("type") {
        Some("grid") => MjcfFlexCompType::Grid,
        Some("box") => MjcfFlexCompType::Box,
        Some("cylinder") => MjcfFlexCompType::Cylinder,
        Some("ellipsoid") => MjcfFlexCompType::Ellipsoid,
        Some("square") => MjcfFlexCompType::Square,
        Some("disc") => MjcfFlexCompType::Disc,
        Some("circle") => MjcfFlexCompType::Circle,
        Some("mesh") => MjcfFlexCompType::Mesh,
        Some("gmsh") => MjcfFlexCompType::Gmsh,
        Some("direct") => MjcfFlexCompType::Direct,
        Some(other) => {
            return Err(MjcfError::InvalidValue {
                element: "flexcomp".to_string(),
                attribute: "type".to_string(),
                detail: format!("unknown flexcomp type {other:?}"),
                at: el.span,
            });
        }
        None => {
            if mesh.is_some() {
                MjcfFlexCompType::Mesh
            } else {
                MjcfFlexCompType::Grid
            }
        }
    };

    let parse_pos_triple_usize = |attr: &str, raw: &str| -> Result<[usize; 3], MjcfError> {
        let vals = parse_i32_exact::<3>("flexcomp", attr, raw, el.span)?;
        let mut out = [0usize; 3];
        for (i, &v) in vals.iter().enumerate() {
            if v <= 0 {
                return Err(MjcfError::InvalidValue {
                    element: "flexcomp".to_string(),
                    attribute: attr.to_string(),
                    detail: format!("{attr} components must be positive, got {v}"),
                    at: el.span,
                });
            }
            out[i] = v as usize;
        }
        Ok(out)
    };

    let count = match el.attr("count") {
        Some(s) => parse_pos_triple_usize("count", s)?,
        None => [10, 10, 10],
    };
    let cellcount = match el.attr("cellcount") {
        Some(s) => Some(parse_pos_triple_usize("cellcount", s)?),
        None => None,
    };

    let spacing = match el.attr("spacing") {
        Some(s) => {
            let v = parse_f64_exact::<3>("flexcomp", "spacing", s, el.span)?;
            if v.iter().any(|&x| x <= 0.0) {
                return Err(MjcfError::InvalidValue {
                    element: "flexcomp".to_string(),
                    attribute: "spacing".to_string(),
                    detail: format!("spacing components must be > 0, got {v:?}"),
                    at: el.span,
                });
            }
            v
        }
        None => [0.02, 0.02, 0.02],
    };

    let scale = match el.attr("scale") {
        Some(s) => {
            let v = parse_f64_exact::<3>("flexcomp", "scale", s, el.span)?;
            if v.iter().any(|&x| x <= 0.0) {
                return Err(MjcfError::InvalidValue {
                    element: "flexcomp".to_string(),
                    attribute: "scale".to_string(),
                    detail: format!("scale components must be > 0, got {v:?}"),
                    at: el.span,
                });
            }
            v
        }
        None => [1.0, 1.0, 1.0],
    };

    let mass = match el.attr("mass") {
        Some(s) => {
            let v = parse_f64_scalar("flexcomp", "mass", s, el.span)?;
            if v <= 0.0 {
                return Err(MjcfError::InvalidValue {
                    element: "flexcomp".to_string(),
                    attribute: "mass".to_string(),
                    detail: format!("mass must be > 0, got {v}"),
                    at: el.span,
                });
            }
            v
        }
        None => 1.0,
    };

    let inertiabox = match el.attr("inertiabox") {
        Some(s) => {
            let v = parse_f64_scalar("flexcomp", "inertiabox", s, el.span)?;
            if v <= 0.0 {
                return Err(MjcfError::InvalidValue {
                    element: "flexcomp".to_string(),
                    attribute: "inertiabox".to_string(),
                    detail: format!("inertiabox must be > 0, got {v}"),
                    at: el.span,
                });
            }
            v
        }
        None => 0.005,
    };

    let dim = match el.attr("dim") {
        Some(s) => {
            let d = parse_i32_scalar("flexcomp", "dim", s, el.span)?;
            if !(1..=3).contains(&d) {
                return Err(MjcfError::InvalidValue {
                    element: "flexcomp".to_string(),
                    attribute: "dim".to_string(),
                    detail: format!("flexcomp dim must be 1, 2, or 3, got {d}"),
                    at: el.span,
                });
            }
            d as u8
        }
        None => match comp_type {
            MjcfFlexCompType::Box | MjcfFlexCompType::Cylinder | MjcfFlexCompType::Ellipsoid => 3,
            MjcfFlexCompType::Circle => 1,
            _ => 2,
        },
    };

    let radius = match el.attr("radius") {
        Some(s) => parse_nonneg_f64("flexcomp", "radius", s, el.span)?,
        None => 0.005,
    };

    let group = match el.attr("group") {
        Some(s) => parse_i32_scalar("flexcomp", "group", s, el.span)?,
        None => 0,
    };

    let origin = match el.attr("origin") {
        Some(s) => Some(parse_f64_exact::<3>("flexcomp", "origin", s, el.span)?),
        None => None,
    };
    if origin.is_none() && comp_type == MjcfFlexCompType::Mesh && mesh.is_none() && dim == 3 {
        return Err(MjcfError::MissingAttribute {
            element: "flexcomp".to_string(),
            attribute: "origin",
            at: el.span,
        });
    }

    let rgba = match el.attr("rgba") {
        Some(s) => parse_f64_exact::<4>("flexcomp", "rgba", s, el.span)?,
        None => [0.5, 0.5, 0.5, 1.0],
    };

    let flatskin = match el.attr("flatskin") {
        Some(s) => parse_bool("flexcomp", "flatskin", s, el.span)?,
        None => false,
    };
    let rigid = match el.attr("rigid") {
        Some(s) => parse_bool("flexcomp", "rigid", s, el.span)?,
        None => false,
    };

    let dof = match el.attr("dof") {
        Some("full") | None => MjcfFlexDof::Full,
        Some("radial") => MjcfFlexDof::Radial,
        Some("trilinear") => MjcfFlexDof::Trilinear,
        Some("quadratic") => MjcfFlexDof::Quadratic,
        Some("2d") => MjcfFlexDof::TwoD,
        Some(other) => {
            return Err(MjcfError::InvalidValue {
                element: "flexcomp".to_string(),
                attribute: "dof".to_string(),
                detail: format!("unknown flexcomp dof {other:?}"),
                at: el.span,
            });
        }
    };

    let mut pose_map = BTreeMap::new();
    for attr in &el.attributes {
        pose_map.insert(attr.name.clone(), attr.value.clone());
    }
    let pose = parse_pose_from_map("flexcomp", el.span, &pose_map, compiler)?;

    let point = match el.attr("point") {
        Some(s) => {
            let pts = parse_f64_vec("flexcomp", "point", s, el.span)?;
            if pts.len() % 3 != 0 {
                return Err(MjcfError::InvalidValue {
                    element: "flexcomp".to_string(),
                    attribute: "point".to_string(),
                    detail: format!("point length must be a multiple of 3, got {}", pts.len()),
                    at: el.span,
                });
            }
            pts
        }
        None => Vec::new(),
    };

    let element = match el.attr("element") {
        Some(s) => {
            let elems = parse_u32_vec("flexcomp", "element", s, el.span)?;
            let stride = usize::from(dim) + 1;
            if elems.len() % stride != 0 {
                return Err(MjcfError::InvalidValue {
                    element: "flexcomp".to_string(),
                    attribute: "element".to_string(),
                    detail: format!(
                        "element length must be a multiple of dim+1 ({stride}), got {}",
                        elems.len()
                    ),
                    at: el.span,
                });
            }
            if !point.is_empty() {
                let nvert = point.len() / 3;
                for &idx in &elems {
                    if (idx as usize) >= nvert {
                        return Err(MjcfError::InvalidValue {
                            element: "flexcomp".to_string(),
                            attribute: "element".to_string(),
                            detail: format!(
                                "element vertex index {idx} out of range for {nvert} points"
                            ),
                            at: el.span,
                        });
                    }
                }
            }
            elems
        }
        None => Vec::new(),
    };

    let texcoord = match el.attr("texcoord") {
        Some(s) => {
            let uvs = parse_f64_vec("flexcomp", "texcoord", s, el.span)?;
            if uvs.len() % 2 != 0 {
                return Err(MjcfError::InvalidValue {
                    element: "flexcomp".to_string(),
                    attribute: "texcoord".to_string(),
                    detail: format!("texcoord length must be a multiple of 2, got {}", uvs.len()),
                    at: el.span,
                });
            }
            uvs
        }
        None => Vec::new(),
    };

    let mut elasticity = None;
    let mut contact = None;
    let mut edge = None;
    let mut pins = Vec::new();

    for child in &el.children {
        match child.name.as_str() {
            "elasticity" => {
                check_allowed_attrs_raw(
                    child,
                    &[
                        "young",
                        "poisson",
                        "shear",
                        "damping",
                        "thickness",
                        "elastic2d",
                        "yield",
                        "section",
                        "sectionsize",
                    ],
                    mode,
                    receipt,
                )?;
                let young = match child.attr("young") {
                    Some(s) => parse_nonneg_f64("elasticity", "young", s, child.span)?,
                    None => 0.0,
                };
                let poisson = match child.attr("poisson") {
                    Some(s) => {
                        let nu = parse_f64_scalar("elasticity", "poisson", s, child.span)?;
                        if !(nu > -1.0 && nu < 0.5) {
                            return Err(MjcfError::InvalidValue {
                                element: "elasticity".to_string(),
                                attribute: "poisson".to_string(),
                                detail: format!("poisson ratio must satisfy -1 < nu < 0.5, got {nu}"),
                                at: child.span,
                            });
                        }
                        nu
                    }
                    None => 0.0,
                };
                let shear = match child.attr("shear") {
                    Some(s) => parse_nonneg_f64("elasticity", "shear", s, child.span)?,
                    None => 0.0,
                };
                let damping = match child.attr("damping") {
                    Some(s) => parse_nonneg_f64("elasticity", "damping", s, child.span)?,
                    None => 0.0,
                };
                let thickness = match child.attr("thickness") {
                    Some(s) => {
                        let t = parse_f64_scalar("elasticity", "thickness", s, child.span)?;
                        if t <= 0.0 {
                            return Err(MjcfError::InvalidValue {
                                element: "elasticity".to_string(),
                                attribute: "thickness".to_string(),
                                detail: format!("thickness must be > 0, got {t}"),
                                at: child.span,
                            });
                        }
                        Some(t)
                    }
                    None => None,
                };
                let elastic2d = match child.attr("elastic2d") {
                    Some("none") | None => MjcfFlexElastic2d::None,
                    Some("bend") => MjcfFlexElastic2d::Bend,
                    Some("stretch") => MjcfFlexElastic2d::Stretch,
                    Some("both") => MjcfFlexElastic2d::Both,
                    Some(other) => {
                        return Err(MjcfError::InvalidValue {
                            element: "elasticity".to_string(),
                            attribute: "elastic2d".to_string(),
                            detail: format!("unknown elastic2d mode {other:?}"),
                            at: child.span,
                        });
                    }
                };
                let stress_yield = match child.attr("yield") {
                    Some(s) => {
                        let vals = parse_f64_vec("elasticity", "yield", s, child.span)?;
                        if vals.is_empty() || vals.len() > 2 {
                            return Err(MjcfError::InvalidValue {
                                element: "elasticity".to_string(),
                                attribute: "yield".to_string(),
                                detail: format!(
                                    "yield expects 1 or 2 nonnegative scalars, got {}",
                                    vals.len()
                                ),
                                at: child.span,
                            });
                        }
                        for &v in &vals {
                            if !(v.is_finite() && v >= 0.0) {
                                return Err(MjcfError::InvalidValue {
                                    element: "elasticity".to_string(),
                                    attribute: "yield".to_string(),
                                    detail: format!(
                                        "yield strain must be finite and >= 0, got {v}"
                                    ),
                                    at: child.span,
                                });
                            }
                        }
                        // MuJoCo 4.x (`xml_native_reader.cc:623,1484`, `user_flexcomp.cc:591`):
                        // a single yield strain sets both stretch and bend yield on 2D shells,
                        // and stretch yield only (`[s, 0]`) on 3D/1D flexcomps.
                        let pair = if vals.len() == 1 {
                            if dim == 2 {
                                [vals[0], vals[0]]
                            } else {
                                [vals[0], 0.0]
                            }
                        } else {
                            [vals[0], vals[1]]
                        };
                        Some(pair)
                    }
                    None => None,
                };
                elasticity = Some(MjcfFlexElasticity {
                    young,
                    poisson,
                    shear,
                    damping,
                    thickness,
                    elastic2d,
                    stress_yield,
                });
            }
            "contact" => {
                check_allowed_attrs_raw(
                    child,
                    &[
                        "contype",
                        "conaffinity",
                        "condim",
                        "priority",
                        "friction",
                        "solref",
                        "solimp",
                        "margin",
                        "gap",
                        "selfcollide",
                        "passive",
                        "internal",
                        "activelayers",
                        "adhesion",
                        "adhesionside",
                    ],
                    mode,
                    receipt,
                )?;
                let mut c = MjcfFlexContact::default();
                if let Some(s) = child.attr("contype") {
                    c.contype = parse_u32_scalar("contact", "contype", s, child.span)?;
                }
                if let Some(s) = child.attr("conaffinity") {
                    c.conaffinity = parse_u32_scalar("contact", "conaffinity", s, child.span)?;
                }
                if let Some(s) = child.attr("condim") {
                    c.condim = parse_condim("contact", s, child.span)?;
                }
                if let Some(s) = child.attr("priority") {
                    c.priority = parse_i32_scalar("contact", "priority", s, child.span)?;
                }
                if let Some(s) = child.attr("friction") {
                    let vals = parse_f64_vec("contact", "friction", s, child.span)?;
                    if vals.is_empty() || vals.len() > 3 || vals.iter().any(|&v| v < 0.0) {
                        return Err(MjcfError::InvalidValue {
                            element: "contact".to_string(),
                            attribute: "friction".to_string(),
                            detail: format!("friction expects 1..=3 non-negative floats, got {s:?}"),
                            at: child.span,
                        });
                    }
                    for (i, &v) in vals.iter().enumerate() {
                        c.friction[i] = v;
                    }
                }
                if let Some(s) = child.attr("solref") {
                    c.solref = parse_solref("contact", "solref", s, child.span)?;
                }
                if let Some(s) = child.attr("solimp") {
                    c.solimp = parse_solimp("contact", "solimp", s, child.span)?;
                }
                if let Some(s) = child.attr("margin") {
                    c.margin = parse_f64_scalar("contact", "margin", s, child.span)?;
                }
                if let Some(s) = child.attr("gap") {
                    c.gap = parse_f64_scalar("contact", "gap", s, child.span)?;
                }
                if let Some(s) = child.attr("selfcollide") {
                    c.selfcollide = match s {
                        "none" => MjcfFlexSelfCollide::None,
                        "narrow" => MjcfFlexSelfCollide::Narrow,
                        "bvh" => MjcfFlexSelfCollide::Bvh,
                        "sap" => MjcfFlexSelfCollide::Sap,
                        "auto" => MjcfFlexSelfCollide::Auto,
                        other => {
                            return Err(MjcfError::InvalidValue {
                                element: "contact".to_string(),
                                attribute: "selfcollide".to_string(),
                                detail: format!("unknown selfcollide mode {other:?}"),
                                at: child.span,
                            });
                        }
                    };
                }
                if let Some(s) = child.attr("passive") {
                    c.passive = parse_bool("contact", "passive", s, child.span)?;
                }
                if let Some(s) = child.attr("internal") {
                    c.internal = parse_bool("contact", "internal", s, child.span)?;
                }
                if let Some(s) = child.attr("activelayers") {
                    c.activelayers = parse_i32_scalar("contact", "activelayers", s, child.span)?;
                }
                if let Some(s) = child.attr("adhesion") {
                    c.adhesion = parse_nonneg_f64("contact", "adhesion", s, child.span)?;
                }
                if let Some(s) = child.attr("adhesionside") {
                    c.adhesionside = match s.trim().to_ascii_lowercase().as_str() {
                        "both" => MjcfAdhesionSide::Both,
                        "pos" => MjcfAdhesionSide::Pos,
                        "neg" => MjcfAdhesionSide::Neg,
                        other => {
                            return Err(MjcfError::InvalidValue {
                                element: "contact".to_string(),
                                attribute: "adhesionside".to_string(),
                                detail: format!(
                                    "unknown adhesionside {other:?} (expected both|pos|neg)"
                                ),
                                at: child.span,
                            });
                        }
                    };
                }
                contact = Some(c);
            }
            "edge" => {
                check_allowed_attrs_raw(
                    child,
                    &["equality", "stiffness", "damping", "solref", "solimp"],
                    mode,
                    receipt,
                )?;
                let mut e = MjcfFlexEdge::default();
                if let Some(s) = child.attr("equality") {
                    e.equality = match s {
                        "false" => MjcfFlexEdgeEquality::False,
                        "true" => MjcfFlexEdgeEquality::True,
                        "strain" => MjcfFlexEdgeEquality::Strain,
                        other => {
                            return Err(MjcfError::InvalidValue {
                                element: "edge".to_string(),
                                attribute: "equality".to_string(),
                                detail: format!("unknown edge equality mode {other:?}"),
                                at: child.span,
                            });
                        }
                    };
                }
                if let Some(s) = child.attr("stiffness") {
                    e.stiffness = parse_nonneg_f64("edge", "stiffness", s, child.span)?;
                }
                if let Some(s) = child.attr("damping") {
                    e.damping = parse_nonneg_f64("edge", "damping", s, child.span)?;
                }
                if let Some(s) = child.attr("solref") {
                    e.solref = parse_solref("edge", "solref", s, child.span)?;
                }
                if let Some(s) = child.attr("solimp") {
                    e.solimp = parse_solimp("edge", "solimp", s, child.span)?;
                }
                edge = Some(e);
            }
            "pin" => {
                check_allowed_attrs_raw(
                    child,
                    &["id", "range", "grid", "gridrange"],
                    mode,
                    receipt,
                )?;
                let id = match child.attr("id") {
                    Some(s) => parse_u32_vec("pin", "id", s, child.span)?,
                    None => Vec::new(),
                };
                let range = match child.attr("range") {
                    Some(s) => {
                        let r = parse_u32_vec("pin", "range", s, child.span)?;
                        if r.len() % 2 != 0 {
                            return Err(MjcfError::InvalidValue {
                                element: "pin".to_string(),
                                attribute: "range".to_string(),
                                detail: format!("pin range length must be even, got {}", r.len()),
                                at: child.span,
                            });
                        }
                        for pair in r.chunks_exact(2) {
                            if pair[0] > pair[1] {
                                return Err(MjcfError::InvalidValue {
                                    element: "pin".to_string(),
                                    attribute: "range".to_string(),
                                    detail: format!(
                                        "pin range start {} exceeds end {}",
                                        pair[0], pair[1]
                                    ),
                                    at: child.span,
                                });
                            }
                        }
                        r
                    }
                    None => Vec::new(),
                };
                let grid = match child.attr("grid") {
                    Some(s) => {
                        let g = parse_u32_vec("pin", "grid", s, child.span)?;
                        if !g.is_empty() && dim == 1 {
                            return Err(MjcfError::InvalidValue {
                                element: "pin".to_string(),
                                attribute: "grid".to_string(),
                                detail: "pin grid cannot be used with dim=1".to_string(),
                                at: child.span,
                            });
                        }
                        let stride = usize::from(dim);
                        if g.len() % stride != 0 {
                            return Err(MjcfError::InvalidValue {
                                element: "pin".to_string(),
                                attribute: "grid".to_string(),
                                detail: format!(
                                    "pin grid length must be a multiple of dim ({stride}), got {}",
                                    g.len()
                                ),
                                at: child.span,
                            });
                        }
                        g
                    }
                    None => Vec::new(),
                };
                let gridrange = match child.attr("gridrange") {
                    Some(s) => {
                        let gr = parse_u32_vec("pin", "gridrange", s, child.span)?;
                        if !gr.is_empty() && dim == 1 {
                            return Err(MjcfError::InvalidValue {
                                element: "pin".to_string(),
                                attribute: "gridrange".to_string(),
                                detail: "pin gridrange cannot be used with dim=1".to_string(),
                                at: child.span,
                            });
                        }
                        let stride = 2 * usize::from(dim);
                        if gr.len() % stride != 0 {
                            return Err(MjcfError::InvalidValue {
                                element: "pin".to_string(),
                                attribute: "gridrange".to_string(),
                                detail: format!(
                                    "pin gridrange length must be a multiple of 2*dim ({stride}), got {}",
                                    gr.len()
                                ),
                                at: child.span,
                            });
                        }
                        for chunk in gr.chunks_exact(stride) {
                            let d = usize::from(dim);
                            for k in 0..d {
                                if chunk[k] > chunk[k + d] {
                                    return Err(MjcfError::InvalidValue {
                                        element: "pin".to_string(),
                                        attribute: "gridrange".to_string(),
                                        detail: format!(
                                            "pin gridrange axis {k} start {} exceeds end {}",
                                            chunk[k],
                                            chunk[k + d]
                                        ),
                                        at: child.span,
                                    });
                                }
                            }
                        }
                        gr
                    }
                    None => Vec::new(),
                };
                pins.push(MjcfFlexPin {
                    id,
                    range,
                    grid,
                    gridrange,
                });
            }
            _ => {
                handle_unknown_element(
                    "flexcomp",
                    child,
                    mode,
                    receipt,
                    "unsupported child inside MJCF <flexcomp>",
                )?;
            }
        }
    }

    Ok(MjcfFlexComp {
        name,
        comp_type,
        pose,
        count,
        cellcount,
        spacing,
        scale,
        origin,
        mass,
        inertiabox,
        dim,
        radius,
        dof,
        rigid,
        flatskin,
        group,
        rgba,
        material: el.attr("material").map(str::to_string),
        file,
        mesh,
        point,
        element,
        texcoord,
        elasticity,
        contact,
        edge,
        pins,
    })
}

fn parse_contact_section(
    el: &XmlElement,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    mode: ParseMode,
    pairs: &mut Vec<MjcfContactPair>,
    excludes: &mut Vec<MjcfContactExclude>,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<(), MjcfError> {
    for child in &el.children {
        match child.name.as_str() {
            "pair" => {
                let (_, merged) = resolve_default_attrs(child, &["pair"], None, defaults)?;
                check_allowed_merged(
                    "pair",
                    child.span,
                    &merged,
                    &[
                        "name",
                        "geom1",
                        "geom2",
                        "condim",
                        "friction",
                        "solref",
                        "solreffriction",
                        "solimp",
                        "margin",
                        "gap",
                        "adhesion",
                    ],
                    mode,
                    receipt,
                )?;
                let geom1 = merged
                    .get("geom1")
                    .cloned()
                    .ok_or(MjcfError::MissingAttribute {
                        element: "pair".to_string(),
                        attribute: "geom1",
                        at: child.span,
                    })?;
                let geom2 = merged
                    .get("geom2")
                    .cloned()
                    .ok_or(MjcfError::MissingAttribute {
                        element: "pair".to_string(),
                        attribute: "geom2",
                        at: child.span,
                    })?;
                let condim = match merged.get("condim") {
                    Some(s) => parse_condim("pair", s, child.span)?,
                    None => 3,
                };
                let mut friction = [1.0, 1.0, 0.005, 0.0001, 0.0001];
                if let Some(s) = merged.get("friction") {
                    let vals = parse_f64_vec("pair", "friction", s, child.span)?;
                    if vals.is_empty() || vals.len() > 5 || vals.iter().any(|&x| x < 0.0) {
                        return Err(MjcfError::InvalidValue {
                            element: "pair".to_string(),
                            attribute: "friction".to_string(),
                            detail: "pair friction expects 1..=5 non-negative floats".to_string(),
                            at: child.span,
                        });
                    }
                    for (i, &v) in vals.iter().enumerate() {
                        friction[i] = v;
                    }
                    if vals.len() == 1 {
                        friction[1] = vals[0];
                    }
                    record_dim(
                        receipt,
                        recorded_dims,
                        "pair",
                        "friction",
                        "contact",
                        vec![
                            Dimensionless::DIMS,
                            Dimensionless::DIMS,
                            Length::DIMS,
                            Length::DIMS,
                            Length::DIMS,
                        ],
                    );
                }
                let solref = match merged.get("solref") {
                    Some(s) => {
                        let sr = parse_solref("pair", "solref", s, child.span)?;
                        record_dim(
                            receipt,
                            recorded_dims,
                            "pair",
                            "solref",
                            if matches!(sr, MjcfSolRef::TimeConstDampRatio { .. }) {
                                "standard"
                            } else {
                                "direct"
                            },
                            sr.contact_dims().to_vec(),
                        );
                        sr
                    }
                    None => MjcfSolRef::default(),
                };
                let solref_friction = merged
                    .get("solreffriction")
                    .map(|s| parse_solref("pair", "solreffriction", s, child.span))
                    .transpose()?;
                let solimp = match merged.get("solimp") {
                    Some(s) => parse_solimp("pair", "solimp", s, child.span)?,
                    None => [0.9, 0.95, 0.001, 0.5, 2.0],
                };
                let margin = match merged.get("margin") {
                    Some(s) => parse_nonneg_f64("pair", "margin", s, child.span)?,
                    None => 0.0,
                };
                let gap = match merged.get("gap") {
                    Some(s) => parse_nonneg_f64("pair", "gap", s, child.span)?,
                    None => 0.0,
                };
                let adhesion = match merged.get("adhesion") {
                    Some(s) => parse_nonneg_f64("pair", "adhesion", s, child.span)?,
                    None => 0.0,
                };
                pairs.push(MjcfContactPair {
                    name: merged.get("name").cloned(),
                    geom1,
                    geom2,
                    condim,
                    friction,
                    solref,
                    solref_friction,
                    solimp,
                    margin,
                    gap,
                    adhesion,
                });
            }
            "exclude" => {
                check_allowed_attrs_raw(child, &["name", "body1", "body2"], mode, receipt)?;
                let body1 = child
                    .attr("body1")
                    .ok_or(MjcfError::MissingAttribute {
                        element: "exclude".to_string(),
                        attribute: "body1",
                        at: child.span,
                    })?
                    .to_string();
                let body2 = child
                    .attr("body2")
                    .ok_or(MjcfError::MissingAttribute {
                        element: "exclude".to_string(),
                        attribute: "body2",
                        at: child.span,
                    })?
                    .to_string();
                excludes.push(MjcfContactExclude {
                    name: child.attr("name").map(str::to_string),
                    body1,
                    body2,
                });
            }
            _ => handle_unknown_element(
                "contact",
                child,
                mode,
                receipt,
                "unsupported child inside <contact>",
            )?,
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn parse_equality_section(
    el: &XmlElement,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    mode: ParseMode,
    equalities: &mut Vec<MjcfEquality>,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<(), MjcfError> {
    for child in &el.children {
        let (_, merged) = resolve_default_attrs(child, &["equality"], None, defaults)?;
        let active = match merged.get("active") {
            Some(s) => parse_bool(&child.name, "active", s, child.span)?,
            None => true,
        };
        let solref = match merged.get("solref") {
            Some(s) => {
                let sr = parse_solref(&child.name, "solref", s, child.span)?;
                record_dim(
                    receipt,
                    recorded_dims,
                    "equality",
                    "solref",
                    &child.name,
                    sr.schema_dims().to_vec(),
                );
                sr
            }
            None => MjcfSolRef::default(),
        };
        let solimp = match merged.get("solimp") {
            Some(s) => parse_solimp(&child.name, "solimp", s, child.span)?,
            None => [0.9, 0.95, 0.001, 0.5, 2.0],
        };
        let name = merged.get("name").cloned();

        let kind = match child.name.as_str() {
            "connect" => {
                check_allowed_merged(
                    "connect",
                    child.span,
                    &merged,
                    &[
                        "name", "active", "solref", "solimp", "body1", "body2", "site1", "site2",
                        "anchor",
                    ],
                    mode,
                    receipt,
                )?;
                let anchor = merged
                    .get("anchor")
                    .map(|s| parse_f64_exact::<3>("connect", "anchor", s, child.span))
                    .transpose()?;
                if merged.get("body1").is_none() && merged.get("site1").is_none() {
                    return Err(MjcfError::MissingAttribute {
                        element: "connect".to_string(),
                        attribute: "body1",
                        at: child.span,
                    });
                }
                MjcfEqualityKind::Connect {
                    body1: merged.get("body1").cloned(),
                    body2: merged.get("body2").cloned(),
                    site1: merged.get("site1").cloned(),
                    site2: merged.get("site2").cloned(),
                    anchor,
                }
            }
            "weld" => {
                check_allowed_merged(
                    "weld",
                    child.span,
                    &merged,
                    &[
                        "name",
                        "active",
                        "solref",
                        "solimp",
                        "body1",
                        "body2",
                        "site1",
                        "site2",
                        "anchor",
                        "relpose",
                        "torquescale",
                    ],
                    mode,
                    receipt,
                )?;
                let anchor = merged
                    .get("anchor")
                    .map(|s| parse_f64_exact::<3>("weld", "anchor", s, child.span))
                    .transpose()?;
                let relpose = merged
                    .get("relpose")
                    .map(|s| parse_f64_exact::<7>("weld", "relpose", s, child.span))
                    .transpose()?;
                let torquescale = match merged.get("torquescale") {
                    Some(s) => {
                        let ts = parse_f64_scalar("weld", "torquescale", s, child.span)?;
                        if ts <= 0.0 {
                            return Err(MjcfError::InvalidValue {
                                element: "weld".to_string(),
                                attribute: "torquescale".to_string(),
                                detail: "torquescale must be > 0".to_string(),
                                at: child.span,
                            });
                        }
                        ts
                    }
                    None => 1.0,
                };
                if merged.get("body1").is_none() && merged.get("site1").is_none() {
                    return Err(MjcfError::MissingAttribute {
                        element: "weld".to_string(),
                        attribute: "body1",
                        at: child.span,
                    });
                }
                MjcfEqualityKind::Weld {
                    body1: merged.get("body1").cloned(),
                    body2: merged.get("body2").cloned(),
                    site1: merged.get("site1").cloned(),
                    site2: merged.get("site2").cloned(),
                    anchor,
                    relpose,
                    torquescale,
                }
            }
            "distance" => {
                check_allowed_merged(
                    "distance",
                    child.span,
                    &merged,
                    &[
                        "name", "active", "solref", "solimp", "geom1", "geom2", "distance",
                    ],
                    mode,
                    receipt,
                )?;
                let distance = merged
                    .get("distance")
                    .map(|s| parse_nonneg_f64("distance", "distance", s, child.span))
                    .transpose()?;
                MjcfEqualityKind::Distance {
                    geom1: merged.get("geom1").cloned(),
                    geom2: merged.get("geom2").cloned(),
                    distance,
                }
            }
            "joint" => {
                check_allowed_merged(
                    "joint",
                    child.span,
                    &merged,
                    &[
                        "name", "active", "solref", "solimp", "joint1", "joint2", "polycoef",
                    ],
                    mode,
                    receipt,
                )?;
                let joint1 = merged
                    .get("joint1")
                    .cloned()
                    .ok_or(MjcfError::MissingAttribute {
                        element: "joint".to_string(),
                        attribute: "joint1",
                        at: child.span,
                    })?;
                let polycoef = parse_polycoef("joint", merged.get("polycoef"), child.span)?;
                MjcfEqualityKind::Joint {
                    joint1,
                    joint2: merged.get("joint2").cloned(),
                    polycoef,
                }
            }
            "tendon" => {
                check_allowed_merged(
                    "tendon",
                    child.span,
                    &merged,
                    &[
                        "name", "active", "solref", "solimp", "tendon1", "tendon2", "polycoef",
                    ],
                    mode,
                    receipt,
                )?;
                let tendon1 = merged
                    .get("tendon1")
                    .cloned()
                    .ok_or(MjcfError::MissingAttribute {
                        element: "tendon".to_string(),
                        attribute: "tendon1",
                        at: child.span,
                    })?;
                let polycoef = parse_polycoef("tendon", merged.get("polycoef"), child.span)?;
                MjcfEqualityKind::Tendon {
                    tendon1,
                    tendon2: merged.get("tendon2").cloned(),
                    polycoef,
                }
            }
            "flex" => {
                check_allowed_merged(
                    "flex",
                    child.span,
                    &merged,
                    &["name", "active", "solref", "solimp", "flex"],
                    mode,
                    receipt,
                )?;
                let flex = merged
                    .get("flex")
                    .cloned()
                    .ok_or(MjcfError::MissingAttribute {
                        element: "flex".to_string(),
                        attribute: "flex",
                        at: child.span,
                    })?;
                MjcfEqualityKind::Flex { flex }
            }
            "flexstrain" => {
                check_allowed_merged(
                    "flexstrain",
                    child.span,
                    &merged,
                    &["name", "active", "solref", "solimp", "flex"],
                    mode,
                    receipt,
                )?;
                let flex = merged
                    .get("flex")
                    .cloned()
                    .ok_or(MjcfError::MissingAttribute {
                        element: "flexstrain".to_string(),
                        attribute: "flex",
                        at: child.span,
                    })?;
                MjcfEqualityKind::FlexStrain { flex }
            }
            _ => {
                handle_unknown_element(
                    "equality",
                    child,
                    mode,
                    receipt,
                    "unsupported child inside <equality>",
                )?;
                continue;
            }
        };
        equalities.push(MjcfEquality {
            name,
            active,
            solref,
            solimp,
            kind,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn parse_tendon_section(
    el: &XmlElement,
    compiler: &MjcfCompiler,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    joint_tx_map: &BTreeMap<String, TransmissionKind>,
    mode: ParseMode,
    tendons: &mut Vec<MjcfTendon>,
    tendon_tx_map: &mut BTreeMap<String, TransmissionKind>,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<(), MjcfError> {
    for child in &el.children {
        let (_, merged) =
            resolve_default_attrs(child, &["tendon", child.name.as_str()], None, defaults)?;
        let is_fixed = match child.name.as_str() {
            "fixed" => true,
            "spatial" => false,
            _ => {
                handle_unknown_element(
                    "tendon",
                    child,
                    mode,
                    receipt,
                    "unsupported child inside <tendon>",
                )?;
                continue;
            }
        };
        check_allowed_merged(
            &child.name,
            child.span,
            &merged,
            &[
                "name",
                "group",
                "limited",
                "actuatorfrclimited",
                "range",
                "actuatorfrcrange",
                "solreflimit",
                "solimplimit",
                "solreffriction",
                "solimpfriction",
                "stiffness",
                "damping",
                "frictionloss",
                "armature",
                "springlength",
                "margin",
                "width",
                "rgba",
                "material",
                "user",
            ],
            mode,
            receipt,
        )?;
        let name = merged.get("name").cloned();
        let range = merged
            .get("range")
            .map(|s| parse_f64_exact::<2>(&child.name, "range", s, child.span))
            .transpose()?;
        let limited = match merged.get("limited") {
            Some(s) => parse_limited(&child.name, "limited", s, child.span)?,
            None => MjcfLimited::Auto,
        }
        .resolve(compiler.auto_limits, range.is_some());
        let stiffness = match merged.get("stiffness") {
            Some(s) => parse_nonneg_f64(&child.name, "stiffness", s, child.span)?,
            None => 0.0,
        };
        let damping = match merged.get("damping") {
            Some(s) => parse_nonneg_f64(&child.name, "damping", s, child.span)?,
            None => 0.0,
        };
        let frictionloss = match merged.get("frictionloss") {
            Some(s) => parse_nonneg_f64(&child.name, "frictionloss", s, child.span)?,
            None => 0.0,
        };
        let armature = match merged.get("armature") {
            Some(s) => parse_nonneg_f64(&child.name, "armature", s, child.span)?,
            None => 0.0,
        };
        let springlength = match merged.get("springlength") {
            Some(s) => {
                let v = parse_f64_vec(&child.name, "springlength", s, child.span)?;
                match v.as_slice() {
                    &[a] => Some([a, a]),
                    &[a, b] => Some([a, b]),
                    _ => {
                        return Err(MjcfError::InvalidValue {
                            element: child.name.clone(),
                            attribute: "springlength".to_string(),
                            detail: "expected 1 or 2 floats".to_string(),
                            at: child.span,
                        });
                    }
                }
            }
            None => None,
        };
        let margin = match merged.get("margin") {
            Some(s) => parse_nonneg_f64(&child.name, "margin", s, child.span)?,
            None => 0.0,
        };
        let solref_limit = merged
            .get("solreflimit")
            .map(|s| parse_solref(&child.name, "solreflimit", s, child.span))
            .transpose()?;
        let solimp_limit = merged
            .get("solimplimit")
            .map(|s| parse_solimp(&child.name, "solimplimit", s, child.span))
            .transpose()?;
        let solref_friction = merged
            .get("solreffriction")
            .map(|s| parse_solref(&child.name, "solreffriction", s, child.span))
            .transpose()?;
        let solimp_friction = merged
            .get("solimpfriction")
            .map(|s| parse_solimp(&child.name, "solimpfriction", s, child.span))
            .transpose()?;
        let group = match merged.get("group") {
            Some(s) => parse_i32_scalar(&child.name, "group", s, child.span)?,
            None => 0,
        };

        let (kind, tx) = if is_fixed {
            let mut joints = Vec::new();
            let mut inferred = TransmissionKind::Rotational;
            for sub in &child.children {
                if sub.name == "joint" {
                    check_allowed_attrs_raw(sub, &["joint", "coef"], mode, receipt)?;
                    let jname = sub
                        .attr("joint")
                        .ok_or(MjcfError::MissingAttribute {
                            element: "joint".to_string(),
                            attribute: "joint",
                            at: sub.span,
                        })?
                        .to_string();
                    let coef_raw = sub.attr("coef").ok_or(MjcfError::MissingAttribute {
                        element: "joint".to_string(),
                        attribute: "coef",
                        at: sub.span,
                    })?;
                    let coef = parse_f64_scalar("joint", "coef", coef_raw, sub.span)?;
                    if joints.is_empty()
                        && let Some(&k) = joint_tx_map.get(&jname)
                    {
                        inferred = k;
                    }
                    joints.push(MjcfFixedTendonJoint { joint: jname, coef });
                } else {
                    handle_unknown_element(
                        "fixed",
                        sub,
                        mode,
                        receipt,
                        "unsupported child inside <tendon><fixed>",
                    )?;
                }
            }
            (MjcfTendonKind::Fixed { joints }, inferred)
        } else {
            let width = match merged.get("width") {
                Some(s) => parse_nonneg_f64("spatial", "width", s, child.span)?,
                None => 0.003,
            };
            let mut nodes = Vec::new();
            for sub in &child.children {
                match sub.name.as_str() {
                    "site" => {
                        check_allowed_attrs_raw(sub, &["site"], mode, receipt)?;
                        let sname = sub
                            .attr("site")
                            .ok_or(MjcfError::MissingAttribute {
                                element: "site".to_string(),
                                attribute: "site",
                                at: sub.span,
                            })?
                            .to_string();
                        nodes.push(MjcfSpatialTendonNode::Site { site: sname });
                    }
                    "geom" => {
                        check_allowed_attrs_raw(sub, &["geom", "sidesite"], mode, receipt)?;
                        let gname = sub
                            .attr("geom")
                            .ok_or(MjcfError::MissingAttribute {
                                element: "geom".to_string(),
                                attribute: "geom",
                                at: sub.span,
                            })?
                            .to_string();
                        nodes.push(MjcfSpatialTendonNode::Geom {
                            geom: gname,
                            sidesite: sub.attr("sidesite").map(str::to_string),
                        });
                    }
                    "pulley" => {
                        check_allowed_attrs_raw(sub, &["divisor"], mode, receipt)?;
                        let div_raw = sub.attr("divisor").ok_or(MjcfError::MissingAttribute {
                            element: "pulley".to_string(),
                            attribute: "divisor",
                            at: sub.span,
                        })?;
                        let divisor = parse_f64_scalar("pulley", "divisor", div_raw, sub.span)?;
                        if divisor <= 0.0 {
                            return Err(MjcfError::InvalidValue {
                                element: "pulley".to_string(),
                                attribute: "divisor".to_string(),
                                detail: "pulley divisor must be > 0".to_string(),
                                at: sub.span,
                            });
                        }
                        nodes.push(MjcfSpatialTendonNode::Pulley { divisor });
                    }
                    _ => handle_unknown_element(
                        "spatial",
                        sub,
                        mode,
                        receipt,
                        "unsupported child inside <tendon><spatial>",
                    )?,
                }
            }
            (
                MjcfTendonKind::Spatial { width, nodes },
                TransmissionKind::Translational,
            )
        };
        if let Some(ref tname) = name {
            tendon_tx_map.insert(tname.clone(), tx);
        }
        if stiffness > 0.0 {
            record_dim(
                receipt,
                recorded_dims,
                "tendon",
                "stiffness",
                tx.as_str(),
                vec![tx.stiffness_dims()],
            );
        }
        tendons.push(MjcfTendon {
            name,
            limited,
            range,
            stiffness,
            damping,
            frictionloss,
            armature,
            springlength,
            margin,
            solref_limit,
            solimp_limit,
            solref_friction,
            solimp_friction,
            group,
            kind,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn parse_actuator_section(
    el: &XmlElement,
    compiler: &MjcfCompiler,
    defaults: &BTreeMap<String, MjcfDefaultClass>,
    joint_tx_map: &BTreeMap<String, TransmissionKind>,
    tendon_tx_map: &BTreeMap<String, TransmissionKind>,
    mode: ParseMode,
    actuators: &mut Vec<MjcfActuator>,
    actuator_tx_map: &mut BTreeMap<String, TransmissionKind>,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<(), MjcfError> {
    const ALLOWED: &[&str] = &[
        "name",
        "group",
        "ctrllimited",
        "forcelimited",
        "actlimited",
        "ctrlrange",
        "forcerange",
        "actrange",
        "lengthrange",
        "gear",
        "cranklength",
        "joint",
        "jointinparent",
        "tendon",
        "cranksite",
        "slidersite",
        "site",
        "refsite",
        "body",
        "dyntype",
        "gaintype",
        "biastype",
        "dynprm",
        "gainprm",
        "biasprm",
        "actdim",
        "actearly",
        "kp",
        "kv",
        "dampratio",
        "timeconst",
        "inheritrange",
        "armature",
        "motorconst",
        "resistance",
        "inductance",
        "nominal",
        "saturation",
        "thermal",
        "cogging",
        "lugre",
        "controller",
        "damping",
        "input",
        "area",
        "diameter",
        "bias",
        "scale",
        "force",
        "range",
        "lmin",
        "lmax",
        "vmax",
        "fpmax",
        "fvmax",
        "gain",
        "nsample",
        "interp",
        "delay",
        "plugin",
        "instance",
        "user",
    ];
    for child in &el.children {
        let kind = match child.name.as_str() {
            "general" => MjcfActuatorKind::General,
            "motor" => MjcfActuatorKind::Motor,
            "position" => MjcfActuatorKind::Position,
            "velocity" => MjcfActuatorKind::Velocity,
            "intvelocity" => MjcfActuatorKind::IntVelocity,
            "damper" => MjcfActuatorKind::Damper,
            "cylinder" => MjcfActuatorKind::Cylinder,
            "muscle" => MjcfActuatorKind::Muscle,
            "adhesion" => MjcfActuatorKind::Adhesion,
            "dcmotor" => MjcfActuatorKind::DcMotor,
            "plugin" => MjcfActuatorKind::Plugin,
            _ => {
                handle_unknown_element(
                    "actuator",
                    child,
                    mode,
                    receipt,
                    "unsupported child inside <actuator>",
                )?;
                continue;
            }
        };
        let tags: &[&str] = if child.name == "general" {
            &["general"]
        } else {
            &["general", child.name.as_str()]
        };
        let (class_name, merged) = resolve_default_attrs(child, tags, None, defaults)?;
        check_allowed_merged(&child.name, child.span, &merged, ALLOWED, mode, receipt)?;

        let (target, tx) = if let Some(j) = merged.get("joint") {
            let k = joint_tx_map
                .get(j)
                .copied()
                .unwrap_or(TransmissionKind::Rotational);
            (MjcfActuatorTarget::Joint(j.clone()), k)
        } else if let Some(j) = merged.get("jointinparent") {
            let k = joint_tx_map
                .get(j)
                .copied()
                .unwrap_or(TransmissionKind::Rotational);
            (MjcfActuatorTarget::JointInParent(j.clone()), k)
        } else if let Some(t) = merged.get("tendon") {
            let k = tendon_tx_map
                .get(t)
                .copied()
                .unwrap_or(TransmissionKind::Translational);
            (MjcfActuatorTarget::Tendon(t.clone()), k)
        } else if let Some(cs) = merged.get("cranksite") {
            let ss = merged
                .get("slidersite")
                .cloned()
                .ok_or(MjcfError::MissingAttribute {
                    element: child.name.clone(),
                    attribute: "slidersite",
                    at: child.span,
                })?;
            (
                MjcfActuatorTarget::SliderCrank {
                    cranksite: cs.clone(),
                    slidersite: ss,
                },
                TransmissionKind::Translational,
            )
        } else if let Some(s) = merged.get("site") {
            (
                MjcfActuatorTarget::Site {
                    site: s.clone(),
                    refsite: merged.get("refsite").cloned(),
                },
                TransmissionKind::Translational,
            )
        } else if let Some(b) = merged.get("body") {
            (
                MjcfActuatorTarget::Body(b.clone()),
                TransmissionKind::Translational,
            )
        } else {
            return Err(MjcfError::MissingAttribute {
                element: child.name.clone(),
                attribute: "joint",
                at: child.span,
            });
        };

        let mut gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        if let Some(s) = merged.get("gear") {
            let vals = parse_f64_vec(&child.name, "gear", s, child.span)?;
            if vals.is_empty() || vals.len() > 6 {
                return Err(MjcfError::InvalidValue {
                    element: child.name.clone(),
                    attribute: "gear".to_string(),
                    detail: "gear expects 1..=6 floats".to_string(),
                    at: child.span,
                });
            }
            gear = [0.0; 6];
            for (i, &v) in vals.iter().enumerate() {
                gear[i] = v;
            }
        }
        let ctrl_range = merged
            .get("ctrlrange")
            .map(|s| parse_f64_exact::<2>(&child.name, "ctrlrange", s, child.span))
            .transpose()?;
        let ctrl_limited = match merged.get("ctrllimited") {
            Some(s) => parse_limited(&child.name, "ctrllimited", s, child.span)?,
            None => MjcfLimited::Auto,
        }
        .resolve(compiler.auto_limits, ctrl_range.is_some());
        let force_range = merged
            .get("forcerange")
            .map(|s| parse_f64_exact::<2>(&child.name, "forcerange", s, child.span))
            .transpose()?;
        if force_range.is_some() {
            record_dim(
                receipt,
                recorded_dims,
                "actuator",
                "forcerange",
                tx.as_str(),
                vec![tx.f_dims(); 2],
            );
        }
        let force_limited = match merged.get("forcelimited") {
            Some(s) => parse_limited(&child.name, "forcelimited", s, child.span)?,
            None => MjcfLimited::Auto,
        }
        .resolve(compiler.auto_limits, force_range.is_some());
        let act_range = merged
            .get("actrange")
            .map(|s| parse_f64_exact::<2>(&child.name, "actrange", s, child.span))
            .transpose()?;
        let act_limited = match merged.get("actlimited") {
            Some(s) => parse_limited(&child.name, "actlimited", s, child.span)?,
            None => MjcfLimited::Auto,
        }
        .resolve(compiler.auto_limits, act_range.is_some());
        let armature = match merged.get("armature") {
            Some(s) => {
                let a = parse_nonneg_f64(&child.name, "armature", s, child.span)?;
                record_dim(
                    receipt,
                    recorded_dims,
                    "actuator",
                    "armature",
                    tx.as_str(),
                    vec![tx.armature_dims()],
                );
                a
            }
            None => 0.0,
        };
        let kp = match merged.get("kp") {
            Some(s) => {
                let v = parse_nonneg_f64(&child.name, "kp", s, child.span)?;
                record_dim(
                    receipt,
                    recorded_dims,
                    "actuator",
                    "kp",
                    tx.as_str(),
                    vec![tx.stiffness_dims()],
                );
                Some(v)
            }
            None => None,
        };
        let kv = match merged.get("kv") {
            Some(s) => {
                let v = parse_nonneg_f64(&child.name, "kv", s, child.span)?;
                record_dim(
                    receipt,
                    recorded_dims,
                    "actuator",
                    "kv",
                    tx.as_str(),
                    vec![tx.damping_dims()],
                );
                Some(v)
            }
            None => None,
        };
        let dampratio = merged
            .get("dampratio")
            .map(|s| parse_nonneg_f64(&child.name, "dampratio", s, child.span))
            .transpose()?;
        let timeconst = merged
            .get("timeconst")
            .map(|s| parse_nonneg_f64(&child.name, "timeconst", s, child.span))
            .transpose()?;
        let inherit_range = merged
            .get("inheritrange")
            .map(|s| parse_f64_scalar(&child.name, "inheritrange", s, child.span))
            .transpose()?;
        let crank_length = merged
            .get("cranklength")
            .map(|s| parse_nonneg_f64(&child.name, "cranklength", s, child.span))
            .transpose()?;
        let (motor_const, motor_const_ke) = match merged.get("motorconst") {
            Some(s) => {
                let v = parse_f64_vec(&child.name, "motorconst", s, child.span)?;
                if v.is_empty() || v.len() > 2 || v.iter().any(|x| !x.is_finite() || *x < 0.0) {
                    return Err(MjcfError::InvalidValue {
                        element: child.name.clone(),
                        attribute: "motorconst".to_owned(),
                        detail: "expected 1 or 2 finite non-negative numbers".to_owned(),
                        at: child.span,
                    });
                }
                (Some(v[0]), v.get(1).copied())
            }
            None => (None, None),
        };
        let resistance = merged
            .get("resistance")
            .map(|s| parse_nonneg_f64(&child.name, "resistance", s, child.span))
            .transpose()?;
        let (inductance, inductance_timeconst) = match merged.get("inductance") {
            Some(s) => {
                let v = parse_f64_vec(&child.name, "inductance", s, child.span)?;
                if v.is_empty() || v.len() > 2 || v.iter().any(|x| !x.is_finite() || *x < 0.0) {
                    return Err(MjcfError::InvalidValue {
                        element: child.name.clone(),
                        attribute: "inductance".to_owned(),
                        detail: "expected 1 or 2 finite non-negative numbers".to_owned(),
                        at: child.span,
                    });
                }
                (Some(v[0]), v.get(1).copied())
            }
            None => (None, None),
        };
        let input = merged.get("input").map(|s| {
            s.split_ascii_whitespace()
                .map(str::to_ascii_lowercase)
                .collect::<Vec<_>>()
                .join(" ")
        });
        let nsample = merged
            .get("nsample")
            .map(|s| parse_usize_scalar(&child.name, "nsample", s, child.span))
            .transpose()?;
        let interp = match merged.get("interp") {
            Some(s) => {
                let norm = s.trim().to_ascii_lowercase();
                if !matches!(norm.as_str(), "zoh" | "linear" | "cubic") {
                    return Err(MjcfError::InvalidValue {
                        element: child.name.clone(),
                        attribute: "interp".to_owned(),
                        detail: format!("expected \"zoh\", \"linear\", or \"cubic\", got {s:?}"),
                        at: child.span,
                    });
                }
                Some(norm)
            }
            None => None,
        };
        let delay_s = merged
            .get("delay")
            .map(|s| parse_nonneg_f64(&child.name, "delay", s, child.span))
            .transpose()?;
        if nsample == Some(0) && (delay_s.is_some_and(|d| d > 0.0) || interp.is_some()) {
            return Err(MjcfError::InvalidValue {
                element: child.name.clone(),
                attribute: "nsample".to_owned(),
                detail: "nsample=0 cannot be combined with positive delay or interp".to_owned(),
                at: child.span,
            });
        }
        let dyn_prm = match merged.get("dynprm") {
            Some(s) => parse_f64_vec(&child.name, "dynprm", s, child.span)?,
            None => Vec::new(),
        };
        let gain_prm = match merged.get("gainprm") {
            Some(s) => parse_f64_vec(&child.name, "gainprm", s, child.span)?,
            None => Vec::new(),
        };
        let bias_prm = match merged.get("biasprm") {
            Some(s) => parse_f64_vec(&child.name, "biasprm", s, child.span)?,
            None => Vec::new(),
        };
        let mut extra_params = BTreeMap::new();
        for key in [
            "area",
            "diameter",
            "bias",
            "scale",
            "force",
            "range",
            "lmin",
            "lmax",
            "vmax",
            "fpmax",
            "fvmax",
            "gain",
            "nominal",
            "saturation",
            "thermal",
            "cogging",
            "lugre",
            "controller",
            "damping",
            "lengthrange",
        ] {
            if let Some(s) = merged.get(key) {
                extra_params.insert(
                    key.to_string(),
                    parse_f64_vec(&child.name, key, s, child.span)?,
                );
            }
        }
        let group = match merged.get("group") {
            Some(s) => parse_i32_scalar(&child.name, "group", s, child.span)?,
            None => 0,
        };
        let act_early = match merged.get("actearly") {
            Some(s) => parse_bool(&child.name, "actearly", s, child.span)?,
            None => false,
        };
        let name = merged.get("name").cloned();
        let plugin = merged
            .get("plugin")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let plugin_instance = merged
            .get("instance")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let mut plugin_config = BTreeMap::new();
        for sub in &child.children {
            if sub.name == "config" {
                check_allowed_attrs_raw(sub, &["key", "value"], mode, receipt)?;
                let key = sub
                    .attr("key")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or(MjcfError::MissingAttribute {
                        element: "config".to_string(),
                        attribute: "key",
                        at: sub.span,
                    })?;
                let val = sub.attr("value").unwrap_or("").trim();
                plugin_config.insert(key.to_string(), val.to_string());
            } else {
                handle_unknown_element(
                    &child.name,
                    sub,
                    mode,
                    receipt,
                    "unsupported child inside <actuator> element",
                )?;
            }
        }
        if kind == MjcfActuatorKind::Plugin && plugin.is_none() && plugin_instance.is_none() {
            return Err(MjcfError::InvalidValue {
                element: "plugin".to_string(),
                attribute: "plugin".to_string(),
                detail: "<actuator><plugin> requires plugin=\"...\" or instance=\"...\"".to_string(),
                at: child.span,
            });
        }
        if let Some(ref aname) = name {
            actuator_tx_map.insert(aname.clone(), tx);
        }
        actuators.push(MjcfActuator {
            kind,
            name,
            class_name,
            target,
            gear,
            ctrl_limited,
            ctrl_range,
            force_limited,
            force_range,
            act_limited,
            act_range,
            act_early,
            armature,
            dyn_type: merged.get("dyntype").cloned(),
            gain_type: merged.get("gaintype").cloned(),
            bias_type: merged.get("biastype").cloned(),
            dyn_prm,
            gain_prm,
            bias_prm,
            kp,
            kv,
            dampratio,
            timeconst,
            inherit_range,
            crank_length,
            motor_const,
            motor_const_ke,
            resistance,
            inductance,
            inductance_timeconst,
            input,
            nsample,
            interp,
            delay_s,
            extra_params,
            transmission_kind: tx,
            force_dims: tx.f_dims(),
            group,
            plugin,
            plugin_instance,
            plugin_config,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn parse_sensor_section(
    el: &XmlElement,
    joint_tx_map: &BTreeMap<String, TransmissionKind>,
    tendon_tx_map: &BTreeMap<String, TransmissionKind>,
    actuator_tx_map: &BTreeMap<String, TransmissionKind>,
    mode: ParseMode,
    sensors: &mut Vec<MjcfSensor>,
    receipt: &mut RobotImportReceipt,
    recorded_dims: &mut BTreeSet<(String, String, String)>,
) -> Result<(), MjcfError> {
    const ALLOWED: &[&str] = &[
        "name",
        "noise",
        "cutoff",
        "user",
        "site",
        "joint",
        "tendon",
        "actuator",
        "camera",
        "body",
        "body1",
        "body2",
        "geom",
        "geom1",
        "geom2",
        "subtree1",
        "subtree2",
        "mesh",
        "objtype",
        "objname",
        "reftype",
        "refname",
        "data",
        "reduce",
        "num",
        "dim",
        "datatype",
        "needstage",
        "intprm",
        "nsample",
        "interp",
        "delay",
        "interval",
        "enclosed",
        "plugin",
        "instance",
    ];
    for child in &el.children {
        let Some(kind) = sensor_kind_from_tag(&child.name) else {
            handle_unknown_element(
                "sensor",
                child,
                mode,
                receipt,
                "unsupported sensor type inside <sensor>",
            )?;
            continue;
        };
        check_allowed_attrs_raw(child, ALLOWED, mode, receipt)?;
        let cutoff = child
            .attr("cutoff")
            .map(|s| parse_nonneg_f64(&child.name, "cutoff", s, child.span))
            .transpose()?;
        let noise = child
            .attr("noise")
            .map(|s| parse_nonneg_f64(&child.name, "noise", s, child.span))
            .transpose()?;
        let (target, refname, objtype, reftype) = if kind == MjcfSensorKind::InsideSite {
            // MuJoCo `<insidesite site="zone" objtype="..." objname="..."/>` (or `reftype="site" refname="zone"`):
            // `target` is the tested object, `refname` is the containing site.
            let target = child
                .attr("objname")
                .or_else(|| child.attr("body"))
                .or_else(|| child.attr("geom"))
                .or_else(|| child.attr("camera"))
                .or_else(|| child.attr("site"))
                .map(str::to_string);
            let refname = child
                .attr("site")
                .or_else(|| child.attr("refname"))
                .map(str::to_string);
            let objtype = child.attr("objtype").map(str::to_string);
            let reftype = child
                .attr("reftype")
                .or_else(|| child.attr("site").map(|_| "site"))
                .map(str::to_string);
            (target, refname, objtype, reftype)
        } else {
            let target = child
                .attr("site")
                .or_else(|| child.attr("joint"))
                .or_else(|| child.attr("tendon"))
                .or_else(|| child.attr("actuator"))
                .or_else(|| child.attr("objname"))
                .or_else(|| child.attr("body"))
                .or_else(|| child.attr("geom1"))
                .or_else(|| child.attr("body1"))
                .or_else(|| child.attr("subtree1"))
                .or_else(|| child.attr("geom"))
                .or_else(|| child.attr("camera"))
                .map(str::to_string);
            let refname = child
                .attr("refname")
                .or_else(|| child.attr("geom2"))
                .or_else(|| child.attr("body2"))
                .or_else(|| child.attr("subtree2"))
                .or_else(|| {
                    if kind == MjcfSensorKind::CamProjection {
                        child.attr("camera")
                    } else {
                        None
                    }
                })
                .map(str::to_string);
            let objtype = child
                .attr("objtype")
                .or_else(|| {
                    if kind == MjcfSensorKind::Rangefinder && child.attr("site").is_none() && child.attr("camera").is_some() {
                        Some("camera")
                    } else if matches!(
                        kind,
                        MjcfSensorKind::Distance
                            | MjcfSensorKind::Normal
                            | MjcfSensorKind::FromTo
                            | MjcfSensorKind::Contact
                    ) {
                        if child.attr("site").is_some() {
                            Some("site")
                        } else if child.attr("geom1").is_some() {
                            Some("geom")
                        } else if child.attr("body1").is_some() {
                            Some("body")
                        } else if child.attr("subtree1").is_some() {
                            Some("xbody")
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
                .map(str::to_string);
            let reftype = child
                .attr("reftype")
                .or_else(|| {
                    if matches!(
                        kind,
                        MjcfSensorKind::Distance
                            | MjcfSensorKind::Normal
                            | MjcfSensorKind::FromTo
                            | MjcfSensorKind::Contact
                    ) {
                        if child.attr("geom2").is_some() {
                            Some("geom")
                        } else if child.attr("body2").is_some() {
                            Some("body")
                        } else if child.attr("subtree2").is_some() {
                            Some("xbody")
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
                .map(str::to_string);
            (target, refname, objtype, reftype)
        };
        let tx = if let Some(j) = child.attr("joint") {
            joint_tx_map
                .get(j)
                .copied()
                .unwrap_or(TransmissionKind::Rotational)
        } else if let Some(t) = child.attr("tendon") {
            tendon_tx_map
                .get(t)
                .copied()
                .unwrap_or(TransmissionKind::Translational)
        } else if let Some(a) = child.attr("actuator") {
            actuator_tx_map
                .get(a)
                .copied()
                .unwrap_or(TransmissionKind::Rotational)
        } else {
            TransmissionKind::Rotational
        };
        let output_dims = sensor_output_dims(kind, tx);
        if let Some(dims) = output_dims {
            record_dim(
                receipt,
                recorded_dims,
                "sensor",
                &child.name,
                tx.as_str(),
                vec![dims],
            );
        }
        let sensor_delay_s = child
            .attr("delay")
            .map(|s| parse_nonneg_f64(&child.name, "delay", s, child.span))
            .transpose()?;
        let sensor_interval_period_s = match child.attr("interval") {
            Some(s) => {
                let v = parse_f64_vec(&child.name, "interval", s, child.span)?;
                if v.is_empty() || v.len() > 2 || !v[0].is_finite() || v[0] < 0.0 {
                    return Err(MjcfError::InvalidValue {
                        element: child.name.clone(),
                        attribute: "interval".to_owned(),
                        detail: "expected 1 or 2 finite numbers [period_s [phase_s]] with period_s >= 0"
                            .to_owned(),
                        at: child.span,
                    });
                }
                if v.len() == 2 && !v[1].is_finite() {
                    return Err(MjcfError::InvalidValue {
                        element: child.name.clone(),
                        attribute: "interval".to_owned(),
                        detail: "interval phase_s must be finite".to_owned(),
                        at: child.span,
                    });
                }
                Some(v[0])
            }
            None => None,
        };
        let sensor_interp_norm = match child.attr("interp") {
            Some(s) => {
                let norm = s.trim().to_ascii_lowercase();
                if !matches!(norm.as_str(), "zoh" | "linear" | "cubic") {
                    return Err(MjcfError::InvalidValue {
                        element: child.name.clone(),
                        attribute: "interp".to_owned(),
                        detail: format!("expected \"zoh\", \"linear\", or \"cubic\", got {s:?}"),
                        at: child.span,
                    });
                }
                Some(norm)
            }
            None => None,
        };
        if let Some(s) = child.attr("nsample") {
            let n = parse_usize_scalar(&child.name, "nsample", s, child.span)?;
            if n == 0
                && (sensor_delay_s.is_some_and(|d| d > 0.0)
                    || sensor_interval_period_s.is_some_and(|p| p > 0.0)
                    || sensor_interp_norm.is_some())
            {
                return Err(MjcfError::InvalidValue {
                    element: child.name.clone(),
                    attribute: "nsample".to_owned(),
                    detail: "nsample=0 cannot be combined with positive delay/interval or interp"
                        .to_owned(),
                    at: child.span,
                });
            }
        }
        let mut extra_attrs = BTreeMap::new();
        for attr in &child.attributes {
            if attr.name == "interp" {
                if let Some(ref norm) = sensor_interp_norm {
                    extra_attrs.insert(attr.name.clone(), norm.clone());
                }
            } else if matches!(
                attr.name.as_str(),
                "data"
                    | "reduce"
                    | "num"
                    | "dim"
                    | "datatype"
                    | "needstage"
                    | "nsample"
                    | "delay"
                    | "interval"
                    | "enclosed"
                    | "mesh"
            ) {
                extra_attrs.insert(attr.name.clone(), attr.value.clone());
            }
        }
        let plugin = child
            .attr("plugin")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let plugin_instance = child
            .attr("instance")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let mut plugin_config = BTreeMap::new();
        for sub in &child.children {
            if sub.name == "config" {
                check_allowed_attrs_raw(sub, &["key", "value"], mode, receipt)?;
                let key = sub
                    .attr("key")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or(MjcfError::MissingAttribute {
                        element: "config".to_string(),
                        attribute: "key",
                        at: sub.span,
                    })?;
                let val = sub.attr("value").unwrap_or("").trim();
                plugin_config.insert(key.to_string(), val.to_string());
            } else {
                handle_unknown_element(
                    &child.name,
                    sub,
                    mode,
                    receipt,
                    "unsupported child inside <sensor> element",
                )?;
            }
        }
        if kind == MjcfSensorKind::Plugin && plugin.is_none() && plugin_instance.is_none() {
            return Err(MjcfError::InvalidValue {
                element: "plugin".to_string(),
                attribute: "plugin".to_string(),
                detail: "<sensor><plugin> requires plugin=\"...\" or instance=\"...\"".to_string(),
                at: child.span,
            });
        }
        sensors.push(MjcfSensor {
            kind,
            name: child.attr("name").map(str::to_string),
            target,
            objtype,
            reftype,
            refname,
            cutoff,
            noise,
            extra_attrs,
            output_dims,
            plugin,
            plugin_instance,
            plugin_config,
        });
    }
    Ok(())
}

fn sensor_kind_from_tag(tag: &str) -> Option<MjcfSensorKind> {
    Some(match tag {
        "touch" => MjcfSensorKind::Touch,
        "accelerometer" => MjcfSensorKind::Accelerometer,
        "velocimeter" => MjcfSensorKind::Velocimeter,
        "gyro" => MjcfSensorKind::Gyro,
        "force" => MjcfSensorKind::Force,
        "torque" => MjcfSensorKind::Torque,
        "magnetometer" => MjcfSensorKind::Magnetometer,
        "camprojection" => MjcfSensorKind::CamProjection,
        "rangefinder" => MjcfSensorKind::Rangefinder,
        "jointpos" => MjcfSensorKind::JointPos,
        "jointvel" => MjcfSensorKind::JointVel,
        "tendonpos" => MjcfSensorKind::TendonPos,
        "tendonvel" => MjcfSensorKind::TendonVel,
        "actuatorpos" => MjcfSensorKind::ActuatorPos,
        "actuatorvel" => MjcfSensorKind::ActuatorVel,
        "actuatorfrc" => MjcfSensorKind::ActuatorFrc,
        "jointactuatorfrc" => MjcfSensorKind::JointActuatorFrc,
        "tendonactuatorfrc" => MjcfSensorKind::TendonActuatorFrc,
        "ballquat" => MjcfSensorKind::BallQuat,
        "ballangvel" => MjcfSensorKind::BallAngVel,
        "jointlimitpos" => MjcfSensorKind::JointLimitPos,
        "jointlimitvel" => MjcfSensorKind::JointLimitVel,
        "jointlimitfrc" => MjcfSensorKind::JointLimitFrc,
        "tendonlimitpos" => MjcfSensorKind::TendonLimitPos,
        "tendonlimitvel" => MjcfSensorKind::TendonLimitVel,
        "tendonlimitfrc" => MjcfSensorKind::TendonLimitFrc,
        "framepos" => MjcfSensorKind::FramePos,
        "framequat" => MjcfSensorKind::FrameQuat,
        "framexaxis" => MjcfSensorKind::FrameXAxis,
        "frameyaxis" => MjcfSensorKind::FrameYAxis,
        "framezaxis" => MjcfSensorKind::FrameZAxis,
        "framelinvel" => MjcfSensorKind::FrameLinVel,
        "frameangvel" => MjcfSensorKind::FrameAngVel,
        "framelinacc" => MjcfSensorKind::FrameLinAcc,
        "frameangacc" => MjcfSensorKind::FrameAngAcc,
        "subtreecom" => MjcfSensorKind::SubtreeCom,
        "subtreelinvel" => MjcfSensorKind::SubtreeLinVel,
        "subtreeangmom" => MjcfSensorKind::SubtreeAngMom,
        "insidesite" => MjcfSensorKind::InsideSite,
        "distance" => MjcfSensorKind::Distance,
        "normal" => MjcfSensorKind::Normal,
        "fromto" => MjcfSensorKind::FromTo,
        "contact" => MjcfSensorKind::Contact,
        "e_potential" => MjcfSensorKind::EPotential,
        "e_kinetic" => MjcfSensorKind::EKinetic,
        "clock" => MjcfSensorKind::Clock,
        "tactile" => MjcfSensorKind::Tactile,
        "user" => MjcfSensorKind::User,
        "plugin" => MjcfSensorKind::Plugin,
        _ => return None,
    })
}

fn parse_keyframe_section(
    el: &XmlElement,
    mode: ParseMode,
    keyframes: &mut Vec<MjcfKeyframe>,
    receipt: &mut RobotImportReceipt,
) -> Result<(), MjcfError> {
    for child in &el.children {
        if child.name != "key" {
            handle_unknown_element(
                "keyframe",
                child,
                mode,
                receipt,
                "unsupported child inside <keyframe>",
            )?;
            continue;
        }
        check_allowed_attrs_raw(
            child,
            &["name", "time", "qpos", "qvel", "act", "ctrl", "mpos", "mquat"],
            mode,
            receipt,
        )?;
        let time_s = match child.attr("time") {
            Some(s) => parse_f64_scalar("key", "time", s, child.span)?,
            None => 0.0,
        };
        keyframes.push(MjcfKeyframe {
            name: child.attr("name").map(str::to_string),
            time_s,
            qpos: match child.attr("qpos") {
                Some(s) => parse_f64_vec("key", "qpos", s, child.span)?,
                None => Vec::new(),
            },
            qvel: match child.attr("qvel") {
                Some(s) => parse_f64_vec("key", "qvel", s, child.span)?,
                None => Vec::new(),
            },
            act: match child.attr("act") {
                Some(s) => parse_f64_vec("key", "act", s, child.span)?,
                None => Vec::new(),
            },
            ctrl: match child.attr("ctrl") {
                Some(s) => parse_f64_vec("key", "ctrl", s, child.span)?,
                None => Vec::new(),
            },
            mpos: match child.attr("mpos") {
                Some(s) => parse_f64_vec("key", "mpos", s, child.span)?,
                None => Vec::new(),
            },
            mquat: match child.attr("mquat") {
                Some(s) => parse_f64_vec("key", "mquat", s, child.span)?,
                None => Vec::new(),
            },
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Orientation & scalar parsing helpers (zero FMA / deterministic fs_math::det)
// ---------------------------------------------------------------------------

fn parse_pose_from_map(
    element: &str,
    span: XmlSpan,
    map: &BTreeMap<String, String>,
    compiler: &MjcfCompiler,
) -> Result<MjcfPose, MjcfError> {
    let pos = match map.get("pos") {
        Some(s) => parse_f64_exact::<3>(element, "pos", s, span)?,
        None => [0.0, 0.0, 0.0],
    };
    let orient_keys = ["quat", "axisangle", "euler", "xyaxes", "zaxis"];
    let count = orient_keys.iter().filter(|k| map.contains_key(**k)).count();
    if count > 1 {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: "orientation".to_string(),
            detail: "quat/axisangle/euler/xyaxes/zaxis are mutually exclusive".to_string(),
            at: span,
        });
    }
    let quat = if let Some(s) = map.get("quat") {
        parse_unit_quat_attr(element, "quat", s, span)?
    } else if let Some(s) = map.get("axisangle") {
        let aa = parse_f64_exact::<4>(element, "axisangle", s, span)?;
        let n2 = aa[0] * aa[0] + aa[1] * aa[1] + aa[2] * aa[2];
        if !n2.is_finite() || n2 <= 0.0 {
            return Err(MjcfError::InvalidValue {
                element: element.to_string(),
                attribute: "axisangle".to_string(),
                detail: "axisangle axis must be nonzero".to_string(),
                at: span,
            });
        }
        let inv = 1.0 / det::sqrt(n2);
        let half = 0.5 * compiler.angle.to_radians(aa[3]);
        let (sh, ch) = (det::sin(half), det::cos(half));
        canonical_quat_wxyz([ch, sh * aa[0] * inv, sh * aa[1] * inv, sh * aa[2] * inv])
    } else if let Some(s) = map.get("euler") {
        let e = parse_f64_exact::<3>(element, "euler", s, span)?;
        euler_to_quat(e, compiler.angle, &compiler.euler_seq)
    } else if let Some(s) = map.get("xyaxes") {
        let xy = parse_f64_exact::<6>(element, "xyaxes", s, span)?;
        xyaxes_to_quat(element, xy, span)?
    } else if let Some(s) = map.get("zaxis") {
        let z = parse_f64_exact::<3>(element, "zaxis", s, span)?;
        zaxis_to_quat(element, z, span)?
    } else {
        [1.0, 0.0, 0.0, 0.0]
    };
    Ok(MjcfPose { pos, quat })
}

fn is_valid_eulerseq(seq: &str) -> bool {
    let b = seq.as_bytes();
    if b.len() != 3 {
        return false;
    }
    let all_lower = b.iter().all(|c| matches!(c, b'x' | b'y' | b'z'));
    let all_upper = b.iter().all(|c| matches!(c, b'X' | b'Y' | b'Z'));
    (all_lower || all_upper) && b[0] != b[1] && b[1] != b[2]
}

fn euler_to_quat(angles: [f64; 3], unit: MjcfAngleUnit, seq: &str) -> [f64; 4] {
    let bytes = seq.as_bytes();
    let extrinsic = bytes.first().is_some_and(u8::is_ascii_uppercase);
    let mut acc = [1.0, 0.0, 0.0, 0.0];
    for i in 0..3 {
        let a = unit.to_radians(angles[i]);
        let half = 0.5 * a;
        let (s, c) = (det::sin(half), det::cos(half));
        let qi = match bytes[i].to_ascii_lowercase() {
            b'x' => [c, s, 0.0, 0.0],
            b'y' => [c, 0.0, s, 0.0],
            _ => [c, 0.0, 0.0, s],
        };
        acc = if extrinsic {
            quat_mul(qi, acc)
        } else {
            quat_mul(acc, qi)
        };
    }
    canonical_quat_wxyz(acc)
}

fn xyaxes_to_quat(element: &str, xy: [f64; 6], span: XmlSpan) -> Result<[f64; 4], MjcfError> {
    let x_raw = [xy[0], xy[1], xy[2]];
    let y_raw = [xy[3], xy[4], xy[5]];
    let xn2 = x_raw[0] * x_raw[0] + x_raw[1] * x_raw[1] + x_raw[2] * x_raw[2];
    if !xn2.is_finite() || xn2 <= 1.0e-24 {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: "xyaxes".to_string(),
            detail: "x-axis vector is degenerate".to_string(),
            at: span,
        });
    }
    let x_inv = 1.0 / det::sqrt(xn2);
    let x = [x_raw[0] * x_inv, x_raw[1] * x_inv, x_raw[2] * x_inv];
    let proj = x[0] * y_raw[0] + x[1] * y_raw[1] + x[2] * y_raw[2];
    let yo = [
        y_raw[0] - proj * x[0],
        y_raw[1] - proj * x[1],
        y_raw[2] - proj * x[2],
    ];
    let yn2 = yo[0] * yo[0] + yo[1] * yo[1] + yo[2] * yo[2];
    if !yn2.is_finite() || yn2 <= 1.0e-24 {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: "xyaxes".to_string(),
            detail: "x and y axes are collinear or degenerate".to_string(),
            at: span,
        });
    }
    let y_inv = 1.0 / det::sqrt(yn2);
    let y = [yo[0] * y_inv, yo[1] * y_inv, yo[2] * y_inv];
    let z = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ];
    // Row-major matrix with columns x, y, z.
    let m = [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
    Ok(mat3_to_quat_wxyz(m))
}

fn zaxis_to_quat(element: &str, z_raw: [f64; 3], span: XmlSpan) -> Result<[f64; 4], MjcfError> {
    let n2 = z_raw[0] * z_raw[0] + z_raw[1] * z_raw[1] + z_raw[2] * z_raw[2];
    if !n2.is_finite() || n2 <= 1.0e-24 {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: "zaxis".to_string(),
            detail: "zaxis vector is degenerate".to_string(),
            at: span,
        });
    }
    let inv = 1.0 / det::sqrt(n2);
    let z = [z_raw[0] * inv, z_raw[1] * inv, z_raw[2] * inv];
    if z[2] >= 1.0 - 1.0e-15 {
        return Ok([1.0, 0.0, 0.0, 0.0]);
    }
    if z[2] <= -1.0 + 1.0e-15 {
        return Ok([0.0, 1.0, 0.0, 0.0]);
    }
    // Cross([0, 0, 1], z) = [-z.y, z.x, 0], dot = z.z.
    // q = (1 + dot, cross) normalized.
    Ok(canonical_quat_wxyz([1.0 + z[2], -z[1], z[0], 0.0]))
}

fn fromto_to_pose(
    element: &str,
    ft: [f64; 6],
    span: XmlSpan,
) -> Result<(MjcfPose, f64), MjcfError> {
    let dx = ft[3] - ft[0];
    let dy = ft[4] - ft[1];
    let dz = ft[5] - ft[2];
    let len_sq = dx * dx + dy * dy + dz * dz;
    if !len_sq.is_finite() || len_sq <= 1.0e-24 {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: "fromto".to_string(),
            detail: "fromto endpoints must be distinct".to_string(),
            at: span,
        });
    }
    let half_len = 0.5 * det::sqrt(len_sq);
    let pos = [
        0.5 * (ft[0] + ft[3]),
        0.5 * (ft[1] + ft[4]),
        0.5 * (ft[2] + ft[5]),
    ];
    let quat = zaxis_to_quat(element, [dx, dy, dz], span)?;
    Ok((MjcfPose { pos, quat }, half_len))
}

fn mat3_to_quat_wxyz(m: [f64; 9]) -> [f64; 4] {
    let candidates = [
        1.0 + m[0] + m[4] + m[8],
        1.0 + m[0] - m[4] - m[8],
        1.0 - m[0] + m[4] - m[8],
        1.0 - m[0] - m[4] + m[8],
    ];
    let mut idx = 0usize;
    for i in 1..4 {
        if candidates[i] > candidates[idx] {
            idx = i;
        }
    }
    let s = 2.0 * det::sqrt(candidates[idx].max(0.0));
    if s <= 0.0 || !s.is_finite() {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let raw = match idx {
        0 => [
            0.25 * s,
            (m[7] - m[5]) / s,
            (m[2] - m[6]) / s,
            (m[3] - m[1]) / s,
        ],
        1 => [
            (m[7] - m[5]) / s,
            0.25 * s,
            (m[1] + m[3]) / s,
            (m[2] + m[6]) / s,
        ],
        2 => [
            (m[2] - m[6]) / s,
            (m[1] + m[3]) / s,
            0.25 * s,
            (m[5] + m[7]) / s,
        ],
        _ => [
            (m[3] - m[1]) / s,
            (m[2] + m[6]) / s,
            (m[5] + m[7]) / s,
            0.25 * s,
        ],
    };
    canonical_quat_wxyz(raw)
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quat_rotate_vec3(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let tx = 2.0 * (q[2] * v[2] - q[3] * v[1]);
    let ty = 2.0 * (q[3] * v[0] - q[1] * v[2]);
    let tz = 2.0 * (q[1] * v[1] - q[2] * v[0]);
    [
        v[0] + q[0] * tx + (q[2] * tz - q[3] * ty),
        v[1] + q[0] * ty + (q[3] * tx - q[1] * tz),
        v[2] + q[0] * tz + (q[1] * ty - q[2] * tx),
    ]
}

fn parse_unit_quat_attr(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<[f64; 4], MjcfError> {
    let q = parse_f64_exact::<4>(element, attr, raw, span)?;
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() || n2 <= 1.0e-24 {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: "quaternion must be nonzero".to_string(),
            at: span,
        });
    }
    Ok(canonical_quat_wxyz(q))
}

fn parse_geom_type(element: &str, raw: &str, span: XmlSpan) -> Result<MjcfGeomType, MjcfError> {
    match raw {
        "plane" => Ok(MjcfGeomType::Plane),
        "hfield" => Ok(MjcfGeomType::Hfield),
        "sphere" => Ok(MjcfGeomType::Sphere),
        "capsule" => Ok(MjcfGeomType::Capsule),
        "ellipsoid" => Ok(MjcfGeomType::Ellipsoid),
        "cylinder" => Ok(MjcfGeomType::Cylinder),
        "box" => Ok(MjcfGeomType::Box),
        "mesh" => Ok(MjcfGeomType::Mesh),
        "sdf" => Ok(MjcfGeomType::Sdf),
        other => Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: "type".to_string(),
            detail: format!("unknown geom type {other:?}"),
            at: span,
        }),
    }
}

fn parse_condim(element: &str, raw: &str, span: XmlSpan) -> Result<u8, MjcfError> {
    let v = parse_u32_scalar(element, "condim", raw, span)?;
    if !matches!(v, 1 | 3 | 4 | 6) {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: "condim".to_string(),
            detail: format!("condim must be 1, 3, 4, or 6 (got {v})"),
            at: span,
        });
    }
    Ok(v as u8)
}

fn parse_solref(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<MjcfSolRef, MjcfError> {
    let pair = parse_f64_exact::<2>(element, attr, raw, span)?;
    MjcfSolRef::from_raw(pair).ok_or_else(|| MjcfError::InvalidSolRef {
        element: element.to_string(),
        attribute: attr.to_string(),
        raw: raw.to_string(),
        at: span,
    })
}

fn parse_solimp(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<[f64; 5], MjcfError> {
    let vals = parse_f64_vec(element, attr, raw, span)?;
    if vals.is_empty() || vals.len() > 5 {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: format!("solimp expects 1..=5 floats, got {}", vals.len()),
            at: span,
        });
    }
    let mut out = [0.9, 0.95, 0.001, 0.5, 2.0];
    for (i, &v) in vals.iter().enumerate() {
        out[i] = v;
    }
    if !(0.0..=1.0).contains(&out[0])
        || !(0.0..=1.0).contains(&out[1])
        || out[2] < 0.0
        || !(out[3] > 0.0 && out[3] < 1.0)
        || out[4] < 1.0
    {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: format!("solimp out of physical bounds: {out:?}"),
            at: span,
        });
    }
    Ok(out)
}

fn parse_polycoef(
    element: &str,
    raw: Option<&String>,
    span: XmlSpan,
) -> Result<[f64; 5], MjcfError> {
    let Some(s) = raw else {
        return Ok([0.0, 1.0, 0.0, 0.0, 0.0]);
    };
    let vals = parse_f64_vec(element, "polycoef", s, span)?;
    if vals.is_empty() || vals.len() > 5 {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: "polycoef".to_string(),
            detail: format!("polycoef expects 1..=5 floats, got {}", vals.len()),
            at: span,
        });
    }
    let mut out = [0.0; 5];
    for (i, &v) in vals.iter().enumerate() {
        out[i] = v;
    }
    Ok(out)
}

fn parse_limited(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<MjcfLimited, MjcfError> {
    match raw.trim() {
        "auto" => Ok(MjcfLimited::Auto),
        "true" => Ok(MjcfLimited::True),
        "false" => Ok(MjcfLimited::False),
        other => Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: format!("expected auto|true|false, got {other:?}"),
            at: span,
        }),
    }
}

fn parse_bool(element: &str, attr: &str, raw: &str, span: XmlSpan) -> Result<bool, MjcfError> {
    match raw.trim() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        other => Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: format!("expected true|false, got {other:?}"),
            at: span,
        }),
    }
}

fn parse_f64_scalar(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<f64, MjcfError> {
    let v = raw.trim().parse::<f64>().map_err(|_| MjcfError::InvalidValue {
        element: element.to_string(),
        attribute: attr.to_string(),
        detail: format!("expected finite float, got {raw:?}"),
        at: span,
    })?;
    if !v.is_finite() {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: format!("non-finite float {raw:?} refused"),
            at: span,
        });
    }
    Ok(v)
}

fn parse_nonneg_f64(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<f64, MjcfError> {
    let v = parse_f64_scalar(element, attr, raw, span)?;
    if v < 0.0 {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: format!("expected non-negative float, got {v}"),
            at: span,
        });
    }
    Ok(v)
}

fn parse_f64_exact<const N: usize>(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<[f64; N], MjcfError> {
    let mut out = [0.0_f64; N];
    let mut n = 0usize;
    for tok in raw.split_whitespace() {
        if n >= N {
            return Err(MjcfError::InvalidValue {
                element: element.to_string(),
                attribute: attr.to_string(),
                detail: format!("expected exactly {N} floats in {raw:?}"),
                at: span,
            });
        }
        out[n] = parse_f64_scalar(element, attr, tok, span)?;
        n += 1;
    }
    if n != N {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: format!("expected exactly {N} floats, got {n} in {raw:?}"),
            at: span,
        });
    }
    Ok(out)
}

fn parse_f64_vec(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<Vec<f64>, MjcfError> {
    let mut out = Vec::new();
    for tok in raw.split_whitespace() {
        out.push(parse_f64_scalar(element, attr, tok, span)?);
    }
    Ok(out)
}

fn parse_i32_scalar(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<i32, MjcfError> {
    raw.trim().parse::<i32>().map_err(|_| MjcfError::InvalidValue {
        element: element.to_string(),
        attribute: attr.to_string(),
        detail: format!("expected integer, got {raw:?}"),
        at: span,
    })
}

fn parse_i32_exact<const N: usize>(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<[i32; N], MjcfError> {
    let mut out = [0_i32; N];
    let mut n = 0usize;
    for tok in raw.split_whitespace() {
        if n >= N {
            return Err(MjcfError::InvalidValue {
                element: element.to_string(),
                attribute: attr.to_string(),
                detail: format!("expected {N} integers in {raw:?}"),
                at: span,
            });
        }
        out[n] = parse_i32_scalar(element, attr, tok, span)?;
        n += 1;
    }
    if n != N {
        return Err(MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: format!("expected {N} integers, got {n} in {raw:?}"),
            at: span,
        });
    }
    Ok(out)
}

fn parse_u32_scalar(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<u32, MjcfError> {
    raw.trim().parse::<u32>().map_err(|_| MjcfError::InvalidValue {
        element: element.to_string(),
        attribute: attr.to_string(),
        detail: format!("expected non-negative integer, got {raw:?}"),
        at: span,
    })
}

fn parse_u32_vec(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<Vec<u32>, MjcfError> {
    let mut out = Vec::new();
    for tok in raw.split_whitespace() {
        out.push(parse_u32_scalar(element, attr, tok, span)?);
    }
    Ok(out)
}

fn parse_usize_scalar(
    element: &str,
    attr: &str,
    raw: &str,
    span: XmlSpan,
) -> Result<usize, MjcfError> {
    raw.trim()
        .parse::<usize>()
        .map_err(|_| MjcfError::InvalidValue {
            element: element.to_string(),
            attribute: attr.to_string(),
            detail: format!("expected non-negative integer, got {raw:?}"),
            at: span,
        })
}

fn file_stem(rel: &str) -> String {
    let base = rel.rsplit('/').next().unwrap_or(rel);
    match base.rfind('.') {
        Some(idx) if idx > 0 => base[..idx].to_string(),
        _ => base.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Deterministic Pure-Rust Procedural Built-in Meshes (MuJoCo `user_mesh.cc` `7b4fdb8`, N6)
// ---------------------------------------------------------------------------

fn mesh_err(detail: impl Into<String>) -> MjcfError {
    MjcfError::InvalidValue {
        element: "mesh".to_string(),
        attribute: "builtin".to_string(),
        detail: detail.into(),
        at: XmlSpan::default(),
    }
}

#[inline]
fn signed_pow(v: f64, exp: f64) -> f64 {
    let a = v.abs();
    if a == 0.0 {
        0.0
    } else {
        let p = det::exp(exp * det::ln(a));
        if v < 0.0 { -p } else { p }
    }
}

#[inline]
fn quintic_fovea(x: f64, gamma: f64) -> f64 {
    if gamma == 0.0 {
        return x;
    }
    let g = gamma.clamp(0.0, 1.0);
    let x2 = x * x;
    let x5 = x2 * x2 * x;
    g * x5 + (1.0 - g) * x
}

/// Deterministically synthesize vertices and outward-oriented triangle faces for
/// MuJoCo's 12 procedural `<mesh builtin="..." params="..."/>` generators
/// (`plate`/`rect`, `wedge`, `hemisphere`, `sphere`, `supersphere`, `supertorus`,
/// `cone`, `grid`, `box`, `cylinder`, `ellipsoid`, `square`/`disc`).
///
/// Pure Rust, `#![forbid(unsafe_code)]`, zero FMA (`fs_math::det`), bounded
/// resolution so untrusted XML cannot OOM.
#[allow(clippy::too_many_lines)]
pub fn generate_builtin_mesh(
    builtin: &str,
    params: &[f64],
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 3]>), MjcfError> {
    const MAX_RES: usize = 256;
    const PI: f64 = core::f64::consts::PI;
    const TAU: f64 = core::f64::consts::TAU;

    let kind = builtin.trim().to_ascii_lowercase();
    for &p in params {
        if !p.is_finite() {
            return Err(mesh_err("non-finite procedural mesh parameter"));
        }
    }
    let parse_res = |val: f64, min_v: usize, label: &str| -> Result<usize, MjcfError> {
        if !(val.is_finite() && val >= min_v as f64 && val <= MAX_RES as f64) {
            return Err(mesh_err(format!(
                "{label} must be in [{min_v}, {MAX_RES}], got {val}"
            )));
        }
        Ok(val.round() as usize)
    };
    let parse_pos = |val: f64, label: &str| -> Result<f64, MjcfError> {
        if !(val.is_finite() && val > 0.0) {
            return Err(mesh_err(format!("{label} must be finite and > 0, got {val}")));
        }
        Ok(val)
    };

    match kind.as_str() {
        "box" => {
            let hx = parse_pos(params.first().copied().unwrap_or(1.0), "box hx")?;
            let hy = parse_pos(params.get(1).copied().unwrap_or(hx), "box hy")?;
            let hz = parse_pos(params.get(2).copied().unwrap_or(hy), "box hz")?;
            let verts = vec![
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, hy, -hz],
                [-hx, hy, -hz],
                [-hx, -hy, hz],
                [hx, -hy, hz],
                [hx, hy, hz],
                [-hx, hy, hz],
            ];
            let faces = vec![
                // -z
                [0, 2, 1],
                [0, 3, 2],
                // +z
                [4, 5, 6],
                [4, 6, 7],
                // -y
                [0, 1, 5],
                [0, 5, 4],
                // +y
                [3, 7, 6],
                [3, 6, 2],
                // -x
                [0, 4, 7],
                [0, 7, 3],
                // +x
                [1, 2, 6],
                [1, 6, 5],
            ];
            Ok((verts, faces))
        }
        "plate" | "rect" | "square" => {
            let nx = parse_res(params.first().copied().unwrap_or(1.0), 1, "plate nx")?;
            let ny = parse_res(params.get(1).copied().unwrap_or(nx as f64), 1, "plate ny")?;
            let hx = parse_pos(params.get(2).copied().unwrap_or(1.0), "plate hx")?;
            let hy = parse_pos(params.get(3).copied().unwrap_or(hx), "plate hy")?;
            let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
            for iy in 0..=ny {
                let ty = -1.0 + 2.0 * (iy as f64) / (ny as f64);
                for ix in 0..=nx {
                    let tx = -1.0 + 2.0 * (ix as f64) / (nx as f64);
                    verts.push([hx * tx, hy * ty, 0.0]);
                }
            }
            let stride = (nx + 1) as u32;
            let mut faces = Vec::with_capacity(2 * nx * ny);
            for iy in 0..ny as u32 {
                for ix in 0..nx as u32 {
                    let v00 = iy * stride + ix;
                    let v10 = v00 + 1;
                    let v01 = (iy + 1) * stride + ix;
                    let v11 = v01 + 1;
                    faces.push([v00, v10, v11]);
                    faces.push([v00, v11, v01]);
                }
            }
            Ok((verts, faces))
        }
        "grid" => {
            let nx = parse_res(params.first().copied().unwrap_or(2.0), 1, "grid nx")?;
            let ny = parse_res(params.get(1).copied().unwrap_or(nx as f64), 1, "grid ny")?;
            let dx = parse_pos(params.get(2).copied().unwrap_or(1.0), "grid dx")?;
            let dy = parse_pos(params.get(3).copied().unwrap_or(dx), "grid dy")?;
            let half_x = 0.5 * (nx as f64) * dx;
            let half_y = 0.5 * (ny as f64) * dy;
            let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
            for iy in 0..=ny {
                let y = -half_y + (iy as f64) * dy;
                for ix in 0..=nx {
                    let x = -half_x + (ix as f64) * dx;
                    verts.push([x, y, 0.0]);
                }
            }
            let stride = (nx + 1) as u32;
            let mut faces = Vec::with_capacity(2 * nx * ny);
            for iy in 0..ny as u32 {
                for ix in 0..nx as u32 {
                    let v00 = iy * stride + ix;
                    let v10 = v00 + 1;
                    let v01 = (iy + 1) * stride + ix;
                    let v11 = v01 + 1;
                    faces.push([v00, v10, v11]);
                    faces.push([v00, v11, v01]);
                }
            }
            Ok((verts, faces))
        }
        "disc" => {
            let nedge = parse_res(params.first().copied().unwrap_or(16.0), 3, "disc nedge")?;
            let radius = parse_pos(params.get(1).copied().unwrap_or(1.0), "disc radius")?;
            let mut verts = Vec::with_capacity(nedge + 1);
            verts.push([0.0, 0.0, 0.0]);
            for i in 0..nedge {
                let ang = TAU * (i as f64) / (nedge as f64);
                verts.push([radius * det::cos(ang), radius * det::sin(ang), 0.0]);
            }
            let mut faces = Vec::with_capacity(nedge);
            for i in 0..nedge {
                let a = (i + 1) as u32;
                let b = ((i + 1) % nedge + 1) as u32;
                faces.push([0, a, b]);
            }
            Ok((verts, faces))
        }
        "wedge" => {
            // MuJoCo `MakeWedge`: params = [nx, ny, fov_az_deg, fov_el_deg, gamma]
            let nx = parse_res(params.first().copied().unwrap_or(4.0), 1, "wedge nx")?;
            let ny = parse_res(params.get(1).copied().unwrap_or(4.0), 1, "wedge ny")?;
            let fov_az_deg = parse_pos(params.get(2).copied().unwrap_or(90.0), "wedge fov_az")?;
            let fov_el_deg = parse_pos(params.get(3).copied().unwrap_or(45.0), "wedge fov_el")?;
            if fov_az_deg > 180.0 || fov_el_deg > 90.0 {
                return Err(mesh_err("wedge fov_az must be <= 180 deg and fov_el <= 90 deg"));
            }
            let gamma = params.get(4).copied().unwrap_or(0.0);
            if !(0.0..=1.0).contains(&gamma) {
                return Err(mesh_err("wedge gamma must be in [0, 1]"));
            }
            let fov_az = fov_az_deg * DEG_TO_RAD;
            let fov_el = fov_el_deg * DEG_TO_RAD;
            let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
            for iy in 0..=ny {
                let ty = -1.0 + 2.0 * (iy as f64) / (ny as f64);
                let el = quintic_fovea(ty, gamma) * fov_el;
                let ce = det::cos(el);
                let se = det::sin(el);
                for ix in 0..=nx {
                    let tx = -1.0 + 2.0 * (ix as f64) / (nx as f64);
                    let az = quintic_fovea(tx, gamma) * fov_az;
                    verts.push([ce * det::sin(az), se, -ce * det::cos(az)]);
                }
            }
            let stride = (nx + 1) as u32;
            let mut faces = Vec::with_capacity(2 * nx * ny);
            for iy in 0..ny as u32 {
                for ix in 0..nx as u32 {
                    let v00 = iy * stride + ix;
                    let v10 = v00 + 1;
                    let v01 = (iy + 1) * stride + ix;
                    let v11 = v01 + 1;
                    faces.push([v00, v10, v11]);
                    faces.push([v00, v11, v01]);
                }
            }
            Ok((verts, faces))
        }
        "cone" => {
            let nedge = parse_res(params.first().copied().unwrap_or(16.0), 3, "cone nedge")?;
            let top_r = params.get(1).copied().unwrap_or(0.0);
            if !(top_r.is_finite() && (0.0..=1.0).contains(&top_r)) {
                return Err(mesh_err("cone top radius must be in [0, 1]"));
            }
            let bot_r = parse_pos(params.get(2).copied().unwrap_or(1.0), "cone base radius")?;
            let half_h = parse_pos(params.get(3).copied().unwrap_or(1.0), "cone half_height")?;
            let mut verts = Vec::new();
            let mut faces = Vec::new();
            let bot_center = 0u32;
            verts.push([0.0, 0.0, -half_h]);
            for i in 0..nedge {
                let ang = TAU * (i as f64) / (nedge as f64);
                verts.push([bot_r * det::cos(ang), bot_r * det::sin(ang), -half_h]);
            }
            if top_r <= 1.0e-12 {
                let apex = verts.len() as u32;
                verts.push([0.0, 0.0, half_h]);
                for i in 0..nedge {
                    let a = (i + 1) as u32;
                    let b = ((i + 1) % nedge + 1) as u32;
                    faces.push([bot_center, b, a]);
                    faces.push([a, b, apex]);
                }
            } else {
                let top_center = verts.len() as u32;
                verts.push([0.0, 0.0, half_h]);
                let top_base = verts.len() as u32;
                let r_top = top_r * bot_r;
                for i in 0..nedge {
                    let ang = TAU * (i as f64) / (nedge as f64);
                    verts.push([r_top * det::cos(ang), r_top * det::sin(ang), half_h]);
                }
                for i in 0..nedge {
                    let a = (i + 1) as u32;
                    let b = ((i + 1) % nedge + 1) as u32;
                    let c = top_base + i as u32;
                    let d = top_base + ((i + 1) % nedge) as u32;
                    faces.push([bot_center, b, a]);
                    faces.push([top_center, c, d]);
                    faces.push([a, b, d]);
                    faces.push([a, d, c]);
                }
            }
            Ok((verts, faces))
        }
        "cylinder" => {
            let nedge = parse_res(params.first().copied().unwrap_or(16.0), 3, "cylinder nedge")?;
            let radius = parse_pos(params.get(1).copied().unwrap_or(1.0), "cylinder radius")?;
            let half_h = parse_pos(
                params.get(2).copied().unwrap_or(1.0),
                "cylinder half_height",
            )?;
            generate_builtin_mesh("cone", &[nedge as f64, 1.0, radius, half_h])
        }
        "hemisphere" => {
            let res = parse_res(params.first().copied().unwrap_or(8.0), 2, "hemisphere res")?;
            let nlon = (4 * res).min(MAX_RES);
            let mut verts = Vec::new();
            let mut faces = Vec::new();
            let bot_center = 0u32;
            verts.push([0.0, 0.0, 0.0]);
            for lat in 0..res {
                let phi = 0.5 * PI * (lat as f64) / (res as f64);
                let cp = det::cos(phi);
                let sp = det::sin(phi);
                for lon in 0..nlon {
                    let th = TAU * (lon as f64) / (nlon as f64);
                    verts.push([cp * det::cos(th), cp * det::sin(th), sp]);
                }
            }
            let north = verts.len() as u32;
            verts.push([0.0, 0.0, 1.0]);
            for lon in 0..nlon {
                let a = 1 + lon as u32;
                let b = 1 + ((lon + 1) % nlon) as u32;
                faces.push([bot_center, b, a]);
            }
            for lat in 0..(res - 1) {
                let r0 = 1 + (lat * nlon) as u32;
                let r1 = 1 + ((lat + 1) * nlon) as u32;
                for lon in 0..nlon {
                    let l0 = lon as u32;
                    let l1 = ((lon + 1) % nlon) as u32;
                    faces.push([r0 + l0, r0 + l1, r1 + l1]);
                    faces.push([r0 + l0, r1 + l1, r1 + l0]);
                }
            }
            let top_ring = 1 + ((res - 1) * nlon) as u32;
            for lon in 0..nlon {
                let l0 = lon as u32;
                let l1 = ((lon + 1) % nlon) as u32;
                faces.push([top_ring + l0, top_ring + l1, north]);
            }
            Ok((verts, faces))
        }
        "sphere" | "ellipsoid" | "supersphere" => {
            let (nlon, nlat, rx, ry, rz, exp_e, exp_n) = match kind.as_str() {
                "sphere" => {
                    let subdiv = parse_res(params.first().copied().unwrap_or(2.0), 1, "sphere subdiv")?;
                    let nlat = (4 * subdiv).clamp(4, MAX_RES);
                    let nlon = (8 * subdiv).clamp(8, MAX_RES);
                    let r = parse_pos(params.get(1).copied().unwrap_or(1.0), "sphere radius")?;
                    (nlon, nlat, r, r, r, 1.0, 1.0)
                }
                "ellipsoid" => {
                    let nlon = parse_res(params.first().copied().unwrap_or(16.0), 4, "ellipsoid nlon")?;
                    let nlat = parse_res(params.get(1).copied().unwrap_or(12.0), 3, "ellipsoid nlat")?;
                    let rx = parse_pos(params.get(2).copied().unwrap_or(1.0), "ellipsoid rx")?;
                    let ry = parse_pos(params.get(3).copied().unwrap_or(rx), "ellipsoid ry")?;
                    let rz = parse_pos(params.get(4).copied().unwrap_or(ry), "ellipsoid rz")?;
                    (nlon, nlat, rx, ry, rz, 1.0, 1.0)
                }
                _ => {
                    let res = parse_res(
                        params.first().copied().unwrap_or(12.0),
                        3,
                        "supersphere res",
                    )?;
                    let e = parse_pos(params.get(1).copied().unwrap_or(1.0), "supersphere e")?;
                    let n = parse_pos(params.get(2).copied().unwrap_or(1.0), "supersphere n")?;
                    let nlon = (2 * res).clamp(6, MAX_RES);
                    (nlon, res, 1.0, 1.0, 1.0, e, n)
                }
            };
            let mut verts = Vec::with_capacity(2 + (nlat - 1) * nlon);
            let south = 0u32;
            verts.push([0.0, 0.0, -rz]);
            for lat in 1..nlat {
                let phi = -0.5 * PI + PI * (lat as f64) / (nlat as f64);
                let cp = signed_pow(det::cos(phi), exp_n);
                let sp = signed_pow(det::sin(phi), exp_n);
                for lon in 0..nlon {
                    let th = TAU * (lon as f64) / (nlon as f64);
                    let ct = signed_pow(det::cos(th), exp_e);
                    let st = signed_pow(det::sin(th), exp_e);
                    verts.push([rx * cp * ct, ry * cp * st, rz * sp]);
                }
            }
            let north = verts.len() as u32;
            verts.push([0.0, 0.0, rz]);
            let mut faces = Vec::with_capacity(2 * nlon * (nlat - 1));
            for lon in 0..nlon {
                let l0 = 1 + lon as u32;
                let l1 = 1 + ((lon + 1) % nlon) as u32;
                faces.push([south, l1, l0]);
            }
            for lat in 0..(nlat - 2) {
                let r0 = 1 + (lat * nlon) as u32;
                let r1 = 1 + ((lat + 1) * nlon) as u32;
                for lon in 0..nlon {
                    let l0 = lon as u32;
                    let l1 = ((lon + 1) % nlon) as u32;
                    faces.push([r0 + l0, r0 + l1, r1 + l1]);
                    faces.push([r0 + l0, r1 + l1, r1 + l0]);
                }
            }
            let top_ring = 1 + ((nlat - 2) * nlon) as u32;
            for lon in 0..nlon {
                let l0 = lon as u32;
                let l1 = ((lon + 1) % nlon) as u32;
                faces.push([top_ring + l0, top_ring + l1, north]);
            }
            Ok((verts, faces))
        }
        "supertorus" => {
            let res = parse_res(params.first().copied().unwrap_or(16.0), 4, "supertorus res")?;
            let tube_r = parse_pos(params.get(1).copied().unwrap_or(0.3), "supertorus radius")?;
            let s = parse_pos(params.get(2).copied().unwrap_or(1.0), "supertorus s")?;
            let t = parse_pos(params.get(3).copied().unwrap_or(1.0), "supertorus t")?;
            let major_r = 1.0_f64;
            let mut verts = Vec::with_capacity(res * res);
            for i in 0..res {
                let u = TAU * (i as f64) / (res as f64);
                let cu = signed_pow(det::cos(u), t);
                let su = signed_pow(det::sin(u), t);
                for j in 0..res {
                    let v = TAU * (j as f64) / (res as f64);
                    let cv = signed_pow(det::cos(v), s);
                    let sv = signed_pow(det::sin(v), s);
                    let rad = major_r + tube_r * cv;
                    verts.push([rad * cu, rad * su, tube_r * sv]);
                }
            }
            let mut faces = Vec::with_capacity(2 * res * res);
            for i in 0..res {
                let i1 = (i + 1) % res;
                for j in 0..res {
                    let j1 = (j + 1) % res;
                    let v00 = (i * res + j) as u32;
                    let v10 = (i1 * res + j) as u32;
                    let v11 = (i1 * res + j1) as u32;
                    let v01 = (i * res + j1) as u32;
                    faces.push([v00, v10, v11]);
                    faces.push([v00, v11, v01]);
                }
            }
            Ok((verts, faces))
        }
        other => Err(mesh_err(format!("unsupported procedural mesh builtin {other:?}"))),
    }
}

// ---------------------------------------------------------------------------
// Programmatic `MjcfDocument` DOM Mutators & `SpecEditSession` Undo/Redo (`R1`)
// ---------------------------------------------------------------------------

/// Stable inventory of named elements in an [`MjcfDocument`] for undo/redo &
/// recompile tracking (`R1`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ElementKeyMap {
    /// Body names in canonical sorted order.
    pub bodies: BTreeSet<String>,
    /// Joint names in canonical sorted order.
    pub joints: BTreeSet<String>,
    /// Geom names in canonical sorted order.
    pub geoms: BTreeSet<String>,
    /// Site names in canonical sorted order.
    pub sites: BTreeSet<String>,
    /// Actuator names in canonical sorted order.
    pub actuators: BTreeSet<String>,
    /// Sensor names in canonical sorted order.
    pub sensors: BTreeSet<String>,
    /// Tendon names in canonical sorted order.
    pub tendons: BTreeSet<String>,
    /// Equality names in canonical sorted order.
    pub equalities: BTreeSet<String>,
}

fn dom_err(element: &str, attribute: &str, detail: impl Into<String>) -> MjcfError {
    MjcfError::InvalidValue {
        element: element.to_string(),
        attribute: attribute.to_string(),
        detail: detail.into(),
        at: XmlSpan::default(),
    }
}

fn qualify_name(name: &str, prefix: Option<&str>, suffix: Option<&str>) -> String {
    let mut out = String::new();
    if let Some(p) = prefix {
        out.push_str(p);
    }
    out.push_str(name);
    if let Some(s) = suffix {
        out.push_str(s);
    }
    out
}

fn qualify_opt(name: &Option<String>, prefix: Option<&str>, suffix: Option<&str>) -> Option<String> {
    name.as_ref().map(|n| qualify_name(n, prefix, suffix))
}

fn rename_body_subtree(body: &mut MjcfBody, prefix: Option<&str>, suffix: Option<&str>) {
    body.name = qualify_name(&body.name, prefix, suffix);
    for j in &mut body.joints {
        j.name = qualify_opt(&j.name, prefix, suffix);
    }
    for g in &mut body.geoms {
        g.name = qualify_opt(&g.name, prefix, suffix);
    }
    for s in &mut body.sites {
        s.name = qualify_opt(&s.name, prefix, suffix);
    }
    for c in &mut body.cameras {
        c.name = qualify_opt(&c.name, prefix, suffix);
    }
    for f in &mut body.flexcomps {
        f.name = qualify_name(&f.name, prefix, suffix);
    }
    for child in &mut body.children {
        rename_body_subtree(child, prefix, suffix);
    }
}

fn collect_body_names(body: &MjcfBody, out: &mut BTreeSet<String>) {
    out.insert(body.name.clone());
    for c in &body.children {
        collect_body_names(c, out);
    }
}

fn find_body_mut<'a>(bodies: &'a mut [MjcfBody], name: &str) -> Option<&'a mut MjcfBody> {
    for b in bodies {
        if b.name == name {
            return Some(b);
        }
        if let Some(found) = find_body_mut(&mut b.children, name) {
            return Some(found);
        }
    }
    None
}

fn find_body_ref<'a>(bodies: &'a [MjcfBody], name: &str) -> Option<&'a MjcfBody> {
    for b in bodies {
        if b.name == name {
            return Some(b);
        }
        if let Some(found) = find_body_ref(&b.children, name) {
            return Some(found);
        }
    }
    None
}

fn remove_body_recursive(bodies: &mut Vec<MjcfBody>, name: &str) -> Option<MjcfBody> {
    if let Some(idx) = bodies.iter().position(|b| b.name == name) {
        return Some(bodies.remove(idx));
    }
    for b in bodies {
        if let Some(removed) = remove_body_recursive(&mut b.children, name) {
            return Some(removed);
        }
    }
    None
}

fn find_geom_mut<'a>(bodies: &'a mut [MjcfBody], name: &str) -> Option<&'a mut MjcfGeom> {
    for b in bodies {
        for g in &mut b.geoms {
            if g.name.as_deref() == Some(name) {
                return Some(g);
            }
        }
        if let Some(found) = find_geom_mut(&mut b.children, name) {
            return Some(found);
        }
    }
    None
}

fn find_joint_mut<'a>(bodies: &'a mut [MjcfBody], name: &str) -> Option<&'a mut MjcfJoint> {
    for b in bodies {
        for j in &mut b.joints {
            if j.name.as_deref() == Some(name) {
                return Some(j);
            }
        }
        if let Some(found) = find_joint_mut(&mut b.children, name) {
            return Some(found);
        }
    }
    None
}

fn collect_element_keys_body(body: &MjcfBody, map: &mut ElementKeyMap) {
    map.bodies.insert(body.name.clone());
    for j in &body.joints {
        if let Some(ref n) = j.name {
            map.joints.insert(n.clone());
        }
    }
    for g in &body.geoms {
        if let Some(ref n) = g.name {
            map.geoms.insert(n.clone());
        }
    }
    for s in &body.sites {
        if let Some(ref n) = s.name {
            map.sites.insert(n.clone());
        }
    }
    for c in &body.children {
        collect_element_keys_body(c, map);
    }
}

impl MjcfDocument {
    /// Collect all named elements into a canonical [`ElementKeyMap`].
    #[must_use]
    pub fn element_keys(&self) -> ElementKeyMap {
        let mut map = ElementKeyMap::default();
        for g in &self.world_geoms {
            if let Some(ref n) = g.name {
                map.geoms.insert(n.clone());
            }
        }
        for s in &self.world_sites {
            if let Some(ref n) = s.name {
                map.sites.insert(n.clone());
            }
        }
        for b in &self.bodies {
            collect_element_keys_body(b, &mut map);
        }
        for a in &self.actuators {
            if let Some(ref n) = a.name {
                map.actuators.insert(n.clone());
            }
        }
        for s in &self.sensors {
            if let Some(ref n) = s.name {
                map.sensors.insert(n.clone());
            }
        }
        for t in &self.tendons {
            if let Some(ref n) = t.name {
                map.tendons.insert(n.clone());
            }
        }
        for eq in &self.equalities {
            if let Some(ref n) = eq.name {
                map.equalities.insert(n.clone());
            }
        }
        map
    }

    /// Programmatically append `body` under `parent_body_name` (or `<worldbody>` when `None`).
    /// Refuses duplicate body names fail-closed.
    pub fn add_body(
        &mut self,
        parent_body_name: Option<&str>,
        body: MjcfBody,
    ) -> Result<(), MjcfError> {
        let mut existing = BTreeSet::new();
        for b in &self.bodies {
            collect_body_names(b, &mut existing);
        }
        let mut incoming = BTreeSet::new();
        collect_body_names(&body, &mut incoming);
        for name in &incoming {
            if existing.contains(name) {
                return Err(dom_err(
                    "body",
                    "name",
                    format!("duplicate body name {name:?}"),
                ));
            }
        }
        match parent_body_name {
            None => {
                self.bodies.push(body);
                Ok(())
            }
            Some(parent) => {
                let p = find_body_mut(&mut self.bodies, parent).ok_or_else(|| {
                    dom_err("body", "parent", format!("unknown parent body {parent:?}"))
                })?;
                p.children.push(body);
                Ok(())
            }
        }
    }

    /// Remove and return the named body subtree (failing closed if not found).
    pub fn remove_body(&mut self, name: &str) -> Result<MjcfBody, MjcfError> {
        remove_body_recursive(&mut self.bodies, name)
            .ok_or_else(|| dom_err("body", "name", format!("unknown body {name:?}")))
    }

    /// Attach a sub-document's bodies (or a single named `body_root` subtree) under
    /// `parent_body_name` (or `<worldbody>` when `None`), composing `pose` and applying
    /// `prefix`/`suffix` to all attached names, and merging referenced assets/actuators/sensors.
    pub fn attach_subdocument(
        &mut self,
        parent_body_name: Option<&str>,
        subdoc: &MjcfDocument,
        body_root: Option<&str>,
        pose: MjcfPose,
        prefix: Option<&str>,
        suffix: Option<&str>,
    ) -> Result<(), MjcfError> {
        let mut roots: Vec<MjcfBody> = match body_root {
            Some(rname) => {
                let found = find_body_ref(&subdoc.bodies, rname).ok_or_else(|| {
                    dom_err(
                        "attach",
                        "body",
                        format!("attached model {:?} has no body {rname:?}", subdoc.model_name),
                    )
                })?;
                vec![found.clone()]
            }
            None => subdoc.bodies.clone(),
        };
        for root in &mut roots {
            root.pose = pose.compose(root.pose);
            rename_body_subtree(root, prefix, suffix);
        }
        let mut existing = BTreeSet::new();
        for b in &self.bodies {
            collect_body_names(b, &mut existing);
        }
        let mut incoming = BTreeSet::new();
        for root in &roots {
            collect_body_names(root, &mut incoming);
        }
        for name in &incoming {
            if existing.contains(name) {
                return Err(dom_err(
                    "attach",
                    "name",
                    format!("attached body name {name:?} collides with existing body"),
                ));
            }
        }
        // Merge missing meshes / hfields / materials / textures cleanly by name.
        for m in &subdoc.assets.meshes {
            if !self.assets.meshes.iter().any(|x| x.name == m.name) {
                self.assets.meshes.push(m.clone());
            }
        }
        for h in &subdoc.assets.hfields {
            if !self.assets.hfields.iter().any(|x| x.name == h.name) {
                self.assets.hfields.push(h.clone());
            }
        }
        for mat in &subdoc.assets.materials {
            if !self.assets.materials.iter().any(|x| x.name == mat.name) {
                self.assets.materials.push(mat.clone());
            }
        }
        for tex in &subdoc.assets.textures {
            if !self.assets.textures.iter().any(|x| x.name == tex.name) {
                self.assets.textures.push(tex.clone());
            }
        }
        // Append prefixed/suffixed actuators and sensors when attaching the full subdocument.
        if body_root.is_none() {
            for act in &subdoc.actuators {
                let mut a = act.clone();
                a.name = qualify_opt(&a.name, prefix, suffix);
                a.target = match a.target {
                    MjcfActuatorTarget::Joint(j) => {
                        MjcfActuatorTarget::Joint(qualify_name(&j, prefix, suffix))
                    }
                    MjcfActuatorTarget::JointInParent(j) => {
                        MjcfActuatorTarget::JointInParent(qualify_name(&j, prefix, suffix))
                    }
                    MjcfActuatorTarget::Tendon(t) => {
                        MjcfActuatorTarget::Tendon(qualify_name(&t, prefix, suffix))
                    }
                    MjcfActuatorTarget::Site { site, refsite } => MjcfActuatorTarget::Site {
                        site: qualify_name(&site, prefix, suffix),
                        refsite: qualify_opt(&refsite, prefix, suffix),
                    },
                    MjcfActuatorTarget::Body(b) => {
                        MjcfActuatorTarget::Body(qualify_name(&b, prefix, suffix))
                    }
                    MjcfActuatorTarget::SliderCrank {
                        cranksite,
                        slidersite,
                    } => MjcfActuatorTarget::SliderCrank {
                        cranksite: qualify_name(&cranksite, prefix, suffix),
                        slidersite: qualify_name(&slidersite, prefix, suffix),
                    },
                };
                self.actuators.push(a);
            }
            for sen in &subdoc.sensors {
                let mut s = sen.clone();
                s.name = qualify_opt(&s.name, prefix, suffix);
                s.target = qualify_opt(&s.target, prefix, suffix);
                s.refname = qualify_opt(&s.refname, prefix, suffix);
                self.sensors.push(s);
            }
        }
        for root in roots {
            self.add_body(parent_body_name, root)?;
        }
        Ok(())
    }

    /// Edit a named geom's `size` (searches `<worldbody>` and all descendant bodies).
    pub fn edit_geom_size(
        &mut self,
        geom_name: &str,
        size: [f64; 3],
        size_len: usize,
    ) -> Result<(), MjcfError> {
        if !(1..=3).contains(&size_len) || !size[..size_len].iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(dom_err(
                "geom",
                "size",
                "size entries must be finite and strictly positive with size_len in 1..=3",
            ));
        }
        if let Some(g) = self
            .world_geoms
            .iter_mut()
            .find(|g| g.name.as_deref() == Some(geom_name))
        {
            g.size = size;
            g.size_len = size_len;
            return Ok(());
        }
        let g = find_geom_mut(&mut self.bodies, geom_name)
            .ok_or_else(|| dom_err("geom", "name", format!("unknown geom {geom_name:?}")))?;
        g.size = size;
        g.size_len = size_len;
        Ok(())
    }

    /// Update a named body's explicit `<inertial mass="..."/>` (scaling its existing inertia
    /// tensor proportionally to keep radii of gyration constant, or initializing an isotropic
    /// inertial if absent).
    pub fn set_body_mass(&mut self, body_name: &str, mass_kg: f64) -> Result<(), MjcfError> {
        if !(mass_kg.is_finite() && mass_kg > 0.0) {
            return Err(dom_err("inertial", "mass", "mass must be finite and > 0"));
        }
        let body = find_body_mut(&mut self.bodies, body_name)
            .ok_or_else(|| dom_err("body", "name", format!("unknown body {body_name:?}")))?;
        if let Some(ref mut inert) = body.inertial {
            let scale = if inert.mass_kg > 0.0 {
                mass_kg / inert.mass_kg
            } else {
                1.0
            };
            inert.mass_kg = mass_kg;
            if let Some(ref mut diag) = inert.diag_inertia {
                for v in diag.iter_mut() {
                    *v *= scale;
                }
            }
            if let Some(ref mut full) = inert.full_inertia_upper {
                for v in full.iter_mut() {
                    *v *= scale;
                }
            }
        } else {
            let iso = mass_kg * 1.0e-2;
            body.inertial = Some(MjcfInertial {
                pose: MjcfPose::default(),
                mass_kg,
                diag_inertia: Some([iso, iso, iso]),
                full_inertia_upper: None,
            });
        }
        Ok(())
    }

    /// Edit a named joint's `range` (`None` disables limits; `Some([lo, hi])` enables limits).
    pub fn edit_joint_range(
        &mut self,
        joint_name: &str,
        range: Option<[f64; 2]>,
    ) -> Result<(), MjcfError> {
        if let Some([lo, hi]) = range
            && !(lo.is_finite() && hi.is_finite() && lo <= hi)
        {
            return Err(dom_err("joint", "range", "joint range must be finite with lo <= hi"));
        }
        let j = find_joint_mut(&mut self.bodies, joint_name)
            .ok_or_else(|| dom_err("joint", "name", format!("unknown joint {joint_name:?}")))?;
        j.range = range;
        j.limited = range.is_some();
        Ok(())
    }
}

/// Default bounded undo/redo history depth for [`SpecEditSession`] (MuJoCo Studio `R1`).
pub const MAX_SPEC_EDIT_HISTORY: usize = 256;

/// Interactive DOM editing session over [`MjcfDocument`] with bounded 256-entry
/// transactional undo/redo, stable [`ElementKeyMap`] snapshots, and deterministic
/// BLAKE3 canonical XML hashing (`R1`).
#[derive(Debug, Clone)]
pub struct SpecEditSession {
    current: MjcfDocument,
    undo_stack: Vec<MjcfDocument>,
    redo_stack: Vec<MjcfDocument>,
    max_history: usize,
}

impl SpecEditSession {
    /// Start a new editing session with default 256-entry history cap.
    #[must_use]
    pub fn new(doc: MjcfDocument) -> Self {
        Self::with_capacity(doc, MAX_SPEC_EDIT_HISTORY)
    }

    /// Start a new editing session with explicit `max_history >= 1`.
    #[must_use]
    pub fn with_capacity(doc: MjcfDocument, max_history: usize) -> Self {
        Self {
            current: doc,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_history: max_history.max(1),
        }
    }

    /// Borrow the active [`MjcfDocument`].
    #[must_use]
    pub const fn document(&self) -> &MjcfDocument {
        &self.current
    }

    /// Consume the session and return the active [`MjcfDocument`].
    #[must_use]
    pub fn into_document(self) -> MjcfDocument {
        self.current
    }

    /// Stable named-element inventory of the current document.
    #[must_use]
    pub fn element_keys(&self) -> ElementKeyMap {
        self.current.element_keys()
    }

    /// Deterministic BLAKE3 digest of the canonical MJCF XML serialization of `self.current`.
    pub fn canonical_xml_hash(&self) -> Result<fs_blake3::ContentHash, crate::mjcf_writer::MjcfWriteError> {
        let xml = crate::mjcf_writer::write_mjcf_str(&self.current)?;
        Ok(fs_blake3::hash_domain("frankensim.mjcf.spec_edit.v1", xml.as_bytes()))
    }

    /// Transactionally apply an edit closure to a cloned candidate document.
    ///
    /// On `Ok`, pushes the previous snapshot onto the undo stack (evicting oldest
    /// if `len == max_history`), clears the redo stack, and commits the candidate.
    /// On `Err`, leaves `self` 100% untouched.
    pub fn apply<F, R>(&mut self, edit: F) -> Result<R, MjcfError>
    where
        F: FnOnce(&mut MjcfDocument) -> Result<R, MjcfError>,
    {
        let mut candidate = self.current.clone();
        let out = edit(&mut candidate)?;
        if self.undo_stack.len() >= self.max_history {
            self.undo_stack.remove(0);
        }
        let prev = core::mem::replace(&mut self.current, candidate);
        self.undo_stack.push(prev);
        self.redo_stack.clear();
        Ok(out)
    }

    /// Number of available undo steps.
    #[must_use]
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of available redo steps.
    #[must_use]
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Whether [`Self::undo`] will restore an earlier snapshot.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Whether [`Self::redo`] will re-apply an undone snapshot.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Revert to the previous snapshot (`false` if undo stack is empty).
    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        let cur = core::mem::replace(&mut self.current, prev);
        if self.redo_stack.len() >= self.max_history {
            self.redo_stack.remove(0);
        }
        self.redo_stack.push(cur);
        true
    }

    /// Re-apply the most recently undone snapshot (`false` if redo stack is empty).
    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        let cur = core::mem::replace(&mut self.current, next);
        if self.undo_stack.len() >= self.max_history {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(cur);
        true
    }
}
