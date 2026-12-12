#![forbid(unsafe_code)]
//! Pure-data robotics sensor metadata, SI dimensions, cutoff semantics, and
//! **outer-only** deterministic Philox noise application.
//!
//! ## Strict Noise Purity Contract (Gauntlet G5)
//! [`SensorNoiseSpec`] and [`SensorNoiseModel`] are **pure metadata**. They are
//! **never** sampled inside physics `step()`, so mutating any sensor's noise
//! specification produces zero bit change in physics states, raw sensor readings,
//! or [`RoboticsSensorSpec::raw_physics_identity_hash`].
//!
//! Observation noise is applied strictly at the outer readout boundary via
//! [`apply_sensor_noise`], driven by [`PhiloxStream`] (backed by `fs-rand`'s
//! full-width `StreamV2` / Philox4x64-10 keyed by `(run_id, step, sensor_id)`
//! with zero field narrowing) and strict cross-ISA Box--Muller normals via
//! `fs_math::det::{sqrt, ln, cos}` (zero `.mul_add` / FMA, zero `HashMap`/`RefCell`).
//!
//! ## Backwards Compatibility
//! Existing scenario thermal/process sensors ([`super::SensorKind`],
//! [`super::SensorQuantity`], and their canonical wire codecs) remain untouched
//! so exhaustive downstream matches keep compiling unchanged.

use core::fmt;
use fs_blake3::{ContentHash, DomainHasher};
use fs_math::det;
use fs_rand::StreamKeyV2;

/// Schema version bound into robotics sensor identity digests.
pub const ROBOTICS_SENSOR_SCHEMA_VERSION: u32 = 1;

/// Domain-separated hash namespace for full robotics sensor specs (including noise metadata).
pub const ROBOTICS_SENSOR_IDENTITY_DOMAIN: &str = "org.frankensim.scenario.robotics-sensor.v1";

/// Domain-separated hash namespace for raw physics-only identity (excluding noise metadata).
pub const ROBOTICS_SENSOR_RAW_IDENTITY_DOMAIN: &str =
    "org.frankensim.scenario.robotics-sensor-raw.v1";

/// Stable 64-bit Philox4x64-10 kernel tag (`b"ROBOSENS"`) separating robotics
/// sensor observation noise from every other `fs-rand` stream domain.
pub const ROBOTICS_SENSOR_NOISE_KERNEL_ID: u64 = 0x524F_424F_5345_4E53;

/// Maximum UTF-8 byte length for robotics sensor names and provenance strings.
pub const MAX_ROBOTICS_SENSOR_TEXT_BYTES: usize = 4_096;

/// Validation or noise-application refusal for robotics sensors.
#[derive(Debug, Clone, PartialEq)]
pub enum RoboticsSensorError {
    /// A required identifier string was blank or exceeded [`MAX_ROBOTICS_SENSOR_TEXT_BYTES`].
    InvalidText {
        /// Offending field label.
        field: &'static str,
    },
    /// A numeric parameter was NaN or infinite.
    NonFinite {
        /// Offending field label.
        field: &'static str,
    },
    /// A domain invariant failed (e.g., negative noise std-dev, zero cutoff, empty mask).
    InvalidParameter {
        /// Concise reason.
        what: &'static str,
    },
    /// A sensor slice `[offset .. offset + dim]` exceeded the supplied `readings` slice.
    SliceOutOfBounds {
        /// Logical `sensor_id`.
        sensor_id: u64,
        /// Starting scalar index.
        offset: usize,
        /// Requested scalar width.
        dim: usize,
        /// Available readings length.
        readings_len: usize,
    },
    /// Duplicate `sensor_id` or `name` in a validated sensor bank.
    DuplicateIdentifier {
        /// Kind of identifier (`sensor_id` or `name`).
        kind: &'static str,
    },
    /// Renormalizing a unit quaternion or axis failed due to near-zero norm after perturbation.
    DegenerateUnitVector {
        /// Logical `sensor_id`.
        sensor_id: u64,
    },
}

impl fmt::Display for RoboticsSensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidText { field } => {
                write!(f, "{field} must be non-empty and within length limit")
            }
            Self::NonFinite { field } => write!(f, "{field} must be finite"),
            Self::InvalidParameter { what } => f.write_str(what),
            Self::SliceOutOfBounds {
                sensor_id,
                offset,
                dim,
                readings_len,
            } => write!(
                f,
                "sensor {sensor_id} slice {offset}..{} exceeds readings length {readings_len}",
                offset.saturating_add(*dim)
            ),
            Self::DuplicateIdentifier { kind } => write!(f, "duplicate robotics sensor {kind}"),
            Self::DegenerateUnitVector { sensor_id } => {
                write!(f, "sensor {sensor_id} unit vector degenerated to zero norm")
            }
        }
    }
}

impl std::error::Error for RoboticsSensorError {}

/// Earliest simulation evaluation stage required by a robotics sensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SensorStage {
    /// Position / pose / geometry / clock stage.
    Pos = 0,
    /// Velocity / twist / subtree momentum stage.
    Vel = 1,
    /// Acceleration / force / torque / post-constraint RNE stage.
    Acc = 2,
}

impl SensorStage {
    const fn tag(self) -> u8 {
        match self {
            Self::Pos => 1,
            Self::Vel => 2,
            Self::Acc => 3,
        }
    }
}

/// Output numeric domain controlling cutoff clamping semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SensorDataType {
    /// Signed real: positive cutoff clamps to `[-cutoff, +cutoff]`.
    Real,
    /// Nonnegative real: positive cutoff clamps to `[0.0, +cutoff]`.
    Positive,
    /// Unit 3D axis vector: componentwise cutoff clamping is skipped.
    Axis,
    /// Unit quaternion `[w, x, y, z]`: componentwise cutoff clamping is skipped.
    Quaternion,
}

impl SensorDataType {
    const fn tag(self) -> u8 {
        match self {
            Self::Real => 1,
            Self::Positive => 2,
            Self::Axis => 3,
            Self::Quaternion => 4,
        }
    }
}

/// Principal axis selector for [`RoboticsSensorKind::FrameAxis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameAxis {
    /// Local `+X`.
    X = 0,
    /// Local `+Y`.
    Y = 1,
    /// Local `+Z`.
    Z = 2,
}

/// Symbolic reference to a rigid frame for spatial frame sensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameTargetRef {
    /// Stationary world origin frame.
    World,
    /// Link inertial COM frame (`xipos`).
    BodyCom(usize),
    /// Link body origin frame (`xpos`).
    XBody(usize),
    /// Declared mounting site index.
    Site(usize),
    /// Declared collision geometry index.
    Geom(usize),
    /// Declared pinhole camera index.
    Camera(usize),
}

/// Target selector for collision proximity sensors (`GeomDist`, `GeomNormal`, `GeomFromTo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollisionTargetRef {
    /// Single geometry index.
    Geom(usize),
    /// Single site index.
    Site(usize),
    /// Whole link body (all geoms attached to link).
    Body(usize),
    /// Link body or any descendant in its kinematic subtree.
    XBody(usize),
    /// All static world geometries.
    WorldGeoms,
}

/// Contact-side match rule for [`ContactSensorSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContactMatchTarget {
    /// Matches any geom or body.
    Wildcard,
    /// Matches only the static world/environment body.
    World,
    /// Filters contacts whose world position lies inside site zone `id`.
    Site(usize),
    /// Matches geometry `id`.
    Geom(usize),
    /// Matches exactly link `id`.
    Body(usize),
    /// Matches link `id` or any descendant in its kinematic subtree.
    XBody(usize),
}

/// 9-bit field mask matching MuJoCo `mjCONDATA_*` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContactFieldMask(u16);

impl ContactFieldMask {
    /// Matched contact count (`dim = 1`).
    pub const FOUND: Self = Self(1 << 0);
    /// Contact force vector (`dim = 3`).
    pub const FORCE: Self = Self(1 << 1);
    /// Contact torque vector (`dim = 3`).
    pub const TORQUE: Self = Self(1 << 2);
    /// Signed separation gap (`dim = 1`).
    pub const DIST: Self = Self(1 << 3);
    /// Contact world position or force-weighted centroid (`dim = 3`).
    pub const POS: Self = Self(1 << 4);
    /// Contact world normal (`dim = 3`).
    pub const NORMAL: Self = Self(1 << 5);
    /// Contact first tangent (`dim = 3`).
    pub const TANGENT: Self = Self(1 << 6);
    /// Relative linear velocity in contact frame (`dim = 3`).
    pub const LINVEL: Self = Self(1 << 7);
    /// Relative angular velocity in contact frame (`dim = 3`).
    pub const ANGVEL: Self = Self(1 << 8);
    /// Union of all 9 valid bits.
    pub const ALL: Self = Self((1 << 9) - 1);

    /// Underlying bit pattern.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Construct from raw bits, returning `None` if empty or containing unknown high bits.
    #[must_use]
    pub const fn from_bits_checked(bits: u16) -> Option<Self> {
        if bits == 0 || (bits & !Self::ALL.0) != 0 {
            None
        } else {
            Some(Self(bits))
        }
    }

    /// Union two masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Test whether every bit in `flag` is enabled.
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Whether no fields are enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Scalar width of a single contact slot.
    #[must_use]
    pub const fn slot_dim(self) -> usize {
        const SIZES: [usize; 9] = [1, 3, 3, 1, 3, 3, 3, 3, 3];
        let mut sum = 0usize;
        let mut i = 0usize;
        while i < 9 {
            if (self.0 & (1 << i)) != 0 {
                sum += SIZES[i];
            }
            i += 1;
        }
        sum
    }

    /// Earliest simulation stage required for this mask under `reduction`.
    #[must_use]
    pub const fn required_stage(self, reduction: ContactReduction) -> SensorStage {
        if matches!(
            reduction,
            ContactReduction::MaxForce | ContactReduction::NetForce
        ) || self.contains(Self::FORCE)
            || self.contains(Self::TORQUE)
        {
            SensorStage::Acc
        } else if self.contains(Self::LINVEL) || self.contains(Self::ANGVEL) {
            SensorStage::Vel
        } else {
            SensorStage::Pos
        }
    }
}

/// Deterministic reduction strategy for [`ContactSensorSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContactReduction {
    /// Emit matched contacts in scan order up to `max_slots`.
    None,
    /// Partial-sort by smallest `dist`, breaking ties by `contact_id` ascending.
    MinDist,
    /// Partial-sort by `-||force||^2`, breaking ties by `contact_id` ascending.
    MaxForce,
    /// Reduce all matched contacts to one world wrench about the force-weighted centroid.
    NetForce,
}

impl ContactReduction {
    const fn tag(self) -> u8 {
        match self {
            Self::None => 0,
            Self::MinDist => 1,
            Self::MaxForce => 2,
            Self::NetForce => 3,
        }
    }
}

/// Pure-data specification for a rich `ContactSensor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContactSensorSpec {
    /// Primary match criterion (`obj1`).
    pub obj1: ContactMatchTarget,
    /// Secondary match criterion (`obj2`).
    pub obj2: ContactMatchTarget,
    /// Selected per-slot bitmask fields.
    pub fields: ContactFieldMask,
    /// Deterministic reduction mode.
    pub reduction: ContactReduction,
    /// Emitted slot count (`>= 1`).
    pub max_slots: usize,
}

impl ContactSensorSpec {
    /// Total scalar output width (`fields.slot_dim() * max_slots`).
    #[must_use]
    pub const fn output_dim(self) -> usize {
        self.fields.slot_dim().saturating_mul(self.max_slots)
    }

    /// Earliest required simulation stage.
    #[must_use]
    pub const fn stage(self) -> SensorStage {
        self.fields.required_stage(self.reduction)
    }

    /// Validate bitmask non-emptiness, known bits, positive slot count, and non-overflowing width.
    pub fn validate(self) -> Result<(), RoboticsSensorError> {
        if self.fields.is_empty() || (self.fields.bits() & !ContactFieldMask::ALL.bits()) != 0 {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "contact sensor field mask must select at least one valid field",
            });
        }
        if self.max_slots == 0 {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "contact sensor max_slots must be at least 1",
            });
        }
        if self.fields.slot_dim().checked_mul(self.max_slots).is_none() {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "contact sensor output dimension overflow",
            });
        }
        Ok(())
    }
}

/// Pure-data 3-stage robotics sensor taxonomy mirroring `fs-mbd::sensors::RoboticsSensorKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoboticsSensorKind {
    /// Proper 3D linear acceleration in site frame [m/s²] (`Acc`, dim 3).
    Accelerometer {
        /// Mounting site index.
        site: usize,
    },
    /// 3D angular velocity in site frame [rad/s] (`Vel`, dim 3).
    Gyro {
        /// Mounting site index.
        site: usize,
    },
    /// 3D linear velocity in site frame [m/s] (`Vel`, dim 3).
    Velocimeter {
        /// Mounting site index.
        site: usize,
    },
    /// 3D interaction force at & in site frame [N] (`Acc`, dim 3).
    Force {
        /// Mounting site index.
        site: usize,
    },
    /// 3D interaction torque at & in site frame [N·m] (`Acc`, dim 3).
    Torque {
        /// Mounting site index.
        site: usize,
    },
    /// 3D magnetic flux density in site frame [T] (`Pos`, dim 3).
    Magnetometer {
        /// Mounting site index.
        site: usize,
    },
    /// Summed contact normal force over site zone [N] (`Acc`, dim 1).
    Touch {
        /// Mounting site index.
        site: usize,
    },
    /// Scalar joint position (`Pos`, dim 1).
    JointPos {
        /// Link index.
        link: usize,
    },
    /// Scalar joint velocity (`Vel`, dim 1).
    JointVel {
        /// Link index.
        link: usize,
    },
    /// Normalized spherical ball-joint quaternion `[w, x, y, z]` (`Pos`, dim 4).
    BallQuat {
        /// Link index.
        link: usize,
    },
    /// Spherical ball-joint angular velocity [rad/s] (`Vel`, dim 3).
    BallAngVel {
        /// Link index.
        link: usize,
    },
    /// Actuator transmission position (`Pos`, dim 1).
    ActuatorPos {
        /// Actuator index.
        actuator: usize,
    },
    /// Actuator transmission velocity (`Vel`, dim 1).
    ActuatorVel {
        /// Actuator index.
        actuator: usize,
    },
    /// Actuator output force/torque (`Acc`, dim 1).
    ActuatorFrc {
        /// Actuator index.
        actuator: usize,
    },
    /// Net actuator generalized force on joint (`Acc`, dim 1).
    JointActFrc {
        /// Link index.
        link: usize,
    },
    /// Joint limit margin violation (`Pos`, dim 1).
    JointLimitPos {
        /// Link index.
        link: usize,
    },
    /// Joint limit velocity (`Vel`, dim 1).
    JointLimitVel {
        /// Link index.
        link: usize,
    },
    /// Joint limit force (`Acc`, dim 1).
    JointLimitFrc {
        /// Link index.
        link: usize,
    },
    /// Tendon length [m] (`Pos`, dim 1).
    TendonPos {
        /// Tendon index.
        tendon: usize,
    },
    /// Tendon velocity [m/s] (`Vel`, dim 1).
    TendonVel {
        /// Tendon index.
        tendon: usize,
    },
    /// Tendon actuator force [N] (`Acc`, dim 1).
    TendonActFrc {
        /// Tendon index.
        tendon: usize,
    },
    /// Tendon limit margin violation [m] (`Pos`, dim 1).
    TendonLimitPos {
        /// Tendon index.
        tendon: usize,
    },
    /// Tendon limit velocity [m/s] (`Vel`, dim 1).
    TendonLimitVel {
        /// Tendon index.
        tendon: usize,
    },
    /// Tendon limit force [N] (`Acc`, dim 1).
    TendonLimitFrc {
        /// Tendon index.
        tendon: usize,
    },
    /// 3D frame position relative to optional `ref_frame` [m] (`Pos`, dim 3).
    FramePos {
        /// Observed frame.
        target: FrameTargetRef,
        /// Optional reference frame.
        ref_frame: Option<FrameTargetRef>,
    },
    /// Frame orientation quaternion `[w, x, y, z]` relative to optional `ref_frame` (`Pos`, dim 4).
    FrameQuat {
        /// Observed frame.
        target: FrameTargetRef,
        /// Optional reference frame.
        ref_frame: Option<FrameTargetRef>,
    },
    /// Unit axis column relative to optional `ref_frame` (`Pos`, dim 3).
    FrameAxis {
        /// Observed frame.
        target: FrameTargetRef,
        /// Principal axis.
        axis: FrameAxis,
        /// Optional reference frame.
        ref_frame: Option<FrameTargetRef>,
    },
    /// 3D frame linear velocity (with rotating-ref Coriolis `r x omega_ref`) [m/s] (`Vel`, dim 3).
    FrameLinVel {
        /// Observed frame.
        target: FrameTargetRef,
        /// Optional reference frame.
        ref_frame: Option<FrameTargetRef>,
    },
    /// 3D frame angular velocity [rad/s] (`Vel`, dim 3).
    FrameAngVel {
        /// Observed frame.
        target: FrameTargetRef,
        /// Optional reference frame.
        ref_frame: Option<FrameTargetRef>,
    },
    /// 3D frame linear acceleration [m/s²] (`Acc`, dim 3).
    FrameLinAcc {
        /// Observed frame.
        target: FrameTargetRef,
        /// Optional reference frame.
        ref_frame: Option<FrameTargetRef>,
    },
    /// 3D frame angular acceleration [rad/s²] (`Acc`, dim 3).
    FrameAngAcc {
        /// Observed frame.
        target: FrameTargetRef,
        /// Optional reference frame.
        ref_frame: Option<FrameTargetRef>,
    },
    /// Subtree center of mass [m] (`Pos`, dim 3).
    SubtreeCom {
        /// Subtree root link index.
        root_link: usize,
    },
    /// Subtree COM linear velocity [m/s] (`Vel`, dim 3).
    SubtreeLinVel {
        /// Subtree root link index.
        root_link: usize,
    },
    /// Subtree angular momentum about subtree COM [kg·m²/s] (`Vel`, dim 3).
    SubtreeAngMom {
        /// Subtree root link index.
        root_link: usize,
    },
    /// Minimum signed collision distance [m] (`Pos`, dim 1).
    GeomDist {
        /// First target.
        target1: CollisionTargetRef,
        /// Second target.
        target2: CollisionTargetRef,
    },
    /// Unit witness direction (`Pos`, dim 3).
    GeomNormal {
        /// First target.
        target1: CollisionTargetRef,
        /// Second target.
        target2: CollisionTargetRef,
    },
    /// Witness segment `[p1, p2]` in world coordinates [m] (`Pos`, dim 6).
    GeomFromTo {
        /// First target.
        target1: CollisionTargetRef,
        /// Second target.
        target2: CollisionTargetRef,
    },
    /// Multi-field reducible contact sensor (`Pos`, `Vel`, or `Acc`).
    Contact(ContactSensorSpec),
    /// Gravitational potential energy [J] (`Pos`, dim 1).
    PotentialEnergy,
    /// Total rigid-body kinetic energy [J] (`Vel`, dim 1).
    KineticEnergy,
    /// Simulation clock [s] (`Pos`, dim 1).
    Clock,
    /// 2D pinhole camera projection `[u, v]` [px] (`Pos`, dim 2).
    CamProjection {
        /// Target site index.
        site: usize,
        /// Camera index.
        camera: usize,
    },
    /// Binary point-in-site containment indicator (`1.0` inside, `0.0` outside; `Pos`, dim 1).
    InsideSite {
        /// Frame whose world origin is tested against `site`.
        target: FrameTargetRef,
        /// Site volume index.
        site: usize,
    },
    /// Signed directed Hausdorff convex-enclosure distance `d_H(target -> site)` `[m]`
    /// (`<= 0.0` when fully enclosed, `> 0.0` on protrusion; MuJoCo `insidesite enclosed="true"`,
    /// `Pos`, dim 1, `Real`).
    InsideSiteEnclosed {
        /// Observed convex geom, site, body, or subtree target.
        target: FrameTargetRef,
        /// Containing convex site index.
        site: usize,
    },
    /// Distance along site `+Z` ray to nearest primitive geom (`-1.0` on miss; `Pos`, dim 1, [m]).
    Rangefinder {
        /// Ray origin / boresight site index.
        site: usize,
    },
    /// Mesh-vertex tactile taxel array (`mjSENS_TACTILE`: `channels * taxel_count`,
    /// planar `[depth_0..N, slip_u_0..N, slip_v_0..N]`; `Vel`).
    Tactile {
        /// Sensorized geom index (excluded from self-contact).
        geom: usize,
        /// Number of taxel vertices on the sensor mesh (`> 0`).
        taxel_count: usize,
        /// Channel count per taxel (`1` depth-only or `3` `[depth, slip_t1, slip_t2]`).
        channels: usize,
    },
    /// Multi-field site rangefinder (`DIST|DIR|ORIGIN|POINT|NORMAL|DEPTH`, `R3`).
    RangefinderFields {
        /// Ray origin / boresight site index.
        site: usize,
        /// Bitmask matching `fs_mbd::sensors::RayDataFieldMask`.
        data_mask: u8,
        /// Scalar count per ray.
        scalar_dim: usize,
    },
    /// Camera-grid multi-field rangefinder (`width * height * scalar_dim`, `R3`).
    CameraRangefinder {
        /// Camera index.
        camera: usize,
        /// Bitmask matching `fs_mbd::sensors::RayDataFieldMask`.
        data_mask: u8,
        /// Camera horizontal pixel count.
        width: usize,
        /// Camera vertical pixel count.
        height: usize,
        /// Scalar count per ray.
        scalar_dim: usize,
    },
    /// Multi-dimensional actuator position (`dim >= 1`, e.g. 3D `SO(3)` actuator, `R3`).
    ActuatorPosMulti {
        /// Actuator index.
        actuator: usize,
        /// Output scalar width.
        dim: usize,
    },
    /// Multi-dimensional actuator velocity (`dim >= 1`, `R3`).
    ActuatorVelMulti {
        /// Actuator index.
        actuator: usize,
        /// Output scalar width.
        dim: usize,
    },
    /// Multi-dimensional actuator force (`dim >= 1`, `R3`).
    ActuatorFrcMulti {
        /// Actuator index.
        actuator: usize,
        /// Output scalar width.
        dim: usize,
    },
    /// Scoped plugin sensor (`mjSENS_PLUGIN`, `R3`).
    Plugin {
        /// Zero-based plugin sensor slot.
        plugin_id: usize,
        /// Output scalar width.
        dim: usize,
        /// Evaluation stage.
        stage: SensorStage,
    },
    /// Scoped user callback sensor (`mjSENS_USER`, `R3`).
    User {
        /// Zero-based user sensor slot.
        user_id: usize,
        /// Output scalar width.
        dim: usize,
        /// Evaluation stage.
        stage: SensorStage,
    },
}

impl RoboticsSensorKind {
    /// Earliest required simulation stage.
    #[must_use]
    pub const fn stage(self) -> SensorStage {
        match self {
            Self::Magnetometer { .. }
            | Self::JointPos { .. }
            | Self::BallQuat { .. }
            | Self::ActuatorPos { .. }
            | Self::JointLimitPos { .. }
            | Self::TendonPos { .. }
            | Self::TendonLimitPos { .. }
            | Self::FramePos { .. }
            | Self::FrameQuat { .. }
            | Self::FrameAxis { .. }
            | Self::SubtreeCom { .. }
            | Self::GeomDist { .. }
            | Self::GeomNormal { .. }
            | Self::GeomFromTo { .. }
            | Self::PotentialEnergy
            | Self::Clock
            | Self::CamProjection { .. }
            | Self::InsideSite { .. }
            | Self::InsideSiteEnclosed { .. }
            | Self::Rangefinder { .. }
            | Self::RangefinderFields { .. }
            | Self::CameraRangefinder { .. }
            | Self::ActuatorPosMulti { .. } => SensorStage::Pos,

            Self::Gyro { .. }
            | Self::Velocimeter { .. }
            | Self::JointVel { .. }
            | Self::BallAngVel { .. }
            | Self::ActuatorVel { .. }
            | Self::ActuatorVelMulti { .. }
            | Self::JointLimitVel { .. }
            | Self::TendonVel { .. }
            | Self::TendonLimitVel { .. }
            | Self::FrameLinVel { .. }
            | Self::FrameAngVel { .. }
            | Self::SubtreeLinVel { .. }
            | Self::SubtreeAngMom { .. }
            | Self::KineticEnergy
            | Self::Tactile { .. } => SensorStage::Vel,

            Self::Accelerometer { .. }
            | Self::Force { .. }
            | Self::Torque { .. }
            | Self::Touch { .. }
            | Self::ActuatorFrc { .. }
            | Self::ActuatorFrcMulti { .. }
            | Self::JointActFrc { .. }
            | Self::JointLimitFrc { .. }
            | Self::TendonActFrc { .. }
            | Self::TendonLimitFrc { .. }
            | Self::FrameLinAcc { .. }
            | Self::FrameAngAcc { .. } => SensorStage::Acc,

            Self::Plugin { stage, .. } | Self::User { stage, .. } => stage,
            Self::Contact(spec) => spec.stage(),
        }
    }

    /// Scalar output width.
    #[must_use]
    pub const fn dim(self) -> usize {
        match self {
            Self::Touch { .. }
            | Self::JointPos { .. }
            | Self::JointVel { .. }
            | Self::ActuatorPos { .. }
            | Self::ActuatorVel { .. }
            | Self::ActuatorFrc { .. }
            | Self::JointActFrc { .. }
            | Self::JointLimitPos { .. }
            | Self::JointLimitVel { .. }
            | Self::JointLimitFrc { .. }
            | Self::TendonPos { .. }
            | Self::TendonVel { .. }
            | Self::TendonActFrc { .. }
            | Self::TendonLimitPos { .. }
            | Self::TendonLimitVel { .. }
            | Self::TendonLimitFrc { .. }
            | Self::GeomDist { .. }
            | Self::PotentialEnergy
            | Self::KineticEnergy
            | Self::Clock
            | Self::InsideSite { .. }
            | Self::InsideSiteEnclosed { .. }
            | Self::Rangefinder { .. } => 1,

            Self::CamProjection { .. } => 2,

            Self::Accelerometer { .. }
            | Self::Gyro { .. }
            | Self::Velocimeter { .. }
            | Self::Force { .. }
            | Self::Torque { .. }
            | Self::Magnetometer { .. }
            | Self::BallAngVel { .. }
            | Self::FramePos { .. }
            | Self::FrameAxis { .. }
            | Self::FrameLinVel { .. }
            | Self::FrameAngVel { .. }
            | Self::FrameLinAcc { .. }
            | Self::FrameAngAcc { .. }
            | Self::SubtreeCom { .. }
            | Self::SubtreeLinVel { .. }
            | Self::SubtreeAngMom { .. }
            | Self::GeomNormal { .. } => 3,

            Self::BallQuat { .. } | Self::FrameQuat { .. } => 4,

            Self::GeomFromTo { .. } => 6,

            Self::Contact(spec) => spec.output_dim(),
            Self::Tactile {
                taxel_count,
                channels,
                ..
            } => taxel_count.saturating_mul(channels),
            Self::RangefinderFields { scalar_dim, .. } => scalar_dim,
            Self::CameraRangefinder {
                width,
                height,
                scalar_dim,
                ..
            } => width.saturating_mul(height).saturating_mul(scalar_dim),
            Self::ActuatorPosMulti { dim, .. }
            | Self::ActuatorVelMulti { dim, .. }
            | Self::ActuatorFrcMulti { dim, .. }
            | Self::Plugin { dim, .. }
            | Self::User { dim, .. } => dim,
        }
    }

    /// Output numeric domain controlling cutoff clamping.
    #[must_use]
    pub const fn data_type(self) -> SensorDataType {
        match self {
            Self::Touch { .. }
            | Self::KineticEnergy
            | Self::Clock
            | Self::InsideSite { .. }
            | Self::Rangefinder { .. } => SensorDataType::Positive,
            Self::FrameAxis { .. } | Self::GeomNormal { .. } => SensorDataType::Axis,
            Self::BallQuat { .. } | Self::FrameQuat { .. } => SensorDataType::Quaternion,
            _ => SensorDataType::Real,
        }
    }

    /// Six base SI dimension exponents `[m, kg, s, K, A, mol]`.
    #[must_use]
    pub const fn si_dims(self) -> [i8; 6] {
        match self {
            Self::Accelerometer { .. } | Self::FrameLinAcc { .. } => [1, 0, -2, 0, 0, 0],
            Self::Gyro { .. } | Self::BallAngVel { .. } | Self::FrameAngVel { .. } => {
                [0, 0, -1, 0, 0, 0]
            }
            Self::FrameAngAcc { .. } => [0, 0, -2, 0, 0, 0],
            Self::Velocimeter { .. }
            | Self::FrameLinVel { .. }
            | Self::SubtreeLinVel { .. }
            | Self::TendonVel { .. }
            | Self::TendonLimitVel { .. } => [1, 0, -1, 0, 0, 0],
            Self::Force { .. }
            | Self::Touch { .. }
            | Self::TendonActFrc { .. }
            | Self::TendonLimitFrc { .. } => [1, 1, -2, 0, 0, 0],
            Self::Torque { .. } | Self::PotentialEnergy | Self::KineticEnergy => {
                [2, 1, -2, 0, 0, 0]
            }
            Self::Magnetometer { .. } => [0, 1, -2, 0, -1, 0],
            Self::FramePos { .. }
            | Self::SubtreeCom { .. }
            | Self::GeomDist { .. }
            | Self::GeomFromTo { .. }
            | Self::TendonPos { .. }
            | Self::TendonLimitPos { .. }
            | Self::InsideSiteEnclosed { .. }
            | Self::Rangefinder { .. } => [1, 0, 0, 0, 0, 0],
            Self::SubtreeAngMom { .. } => [2, 1, -1, 0, 0, 0],
            Self::Clock => [0, 0, 1, 0, 0, 0],
            _ => [0, 0, 0, 0, 0, 0],
        }
    }

    /// Canonical SI unit label.
    #[must_use]
    pub const fn si_unit(self) -> &'static str {
        match self {
            Self::Accelerometer { .. } | Self::FrameLinAcc { .. } => "m/s^2",
            Self::Gyro { .. } | Self::BallAngVel { .. } | Self::FrameAngVel { .. } => "rad/s",
            Self::FrameAngAcc { .. } => "rad/s^2",
            Self::Velocimeter { .. }
            | Self::FrameLinVel { .. }
            | Self::SubtreeLinVel { .. }
            | Self::TendonVel { .. }
            | Self::TendonLimitVel { .. } => "m/s",
            Self::Force { .. }
            | Self::Touch { .. }
            | Self::TendonActFrc { .. }
            | Self::TendonLimitFrc { .. } => "N",
            Self::Torque { .. } => "N*m",
            Self::PotentialEnergy | Self::KineticEnergy => "J",
            Self::Magnetometer { .. } => "T",
            Self::FramePos { .. }
            | Self::SubtreeCom { .. }
            | Self::GeomDist { .. }
            | Self::GeomFromTo { .. }
            | Self::TendonPos { .. }
            | Self::TendonLimitPos { .. }
            | Self::InsideSiteEnclosed { .. }
            | Self::Rangefinder { .. } => "m",
            Self::SubtreeAngMom { .. } => "kg*m^2/s",
            Self::Clock => "s",
            Self::CamProjection { .. } => "px",
            _ => "1",
        }
    }

    /// Stable kebab-case sensor family label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Accelerometer { .. } => "accelerometer",
            Self::Gyro { .. } => "gyro",
            Self::Velocimeter { .. } => "velocimeter",
            Self::Force { .. } => "force",
            Self::Torque { .. } => "torque",
            Self::Magnetometer { .. } => "magnetometer",
            Self::Touch { .. } => "touch",
            Self::JointPos { .. } => "joint-pos",
            Self::JointVel { .. } => "joint-vel",
            Self::BallQuat { .. } => "ball-quat",
            Self::BallAngVel { .. } => "ball-ang-vel",
            Self::ActuatorPos { .. } => "actuator-pos",
            Self::ActuatorVel { .. } => "actuator-vel",
            Self::ActuatorFrc { .. } => "actuator-frc",
            Self::JointActFrc { .. } => "joint-act-frc",
            Self::JointLimitPos { .. } => "joint-limit-pos",
            Self::JointLimitVel { .. } => "joint-limit-vel",
            Self::JointLimitFrc { .. } => "joint-limit-frc",
            Self::TendonPos { .. } => "tendon-pos",
            Self::TendonVel { .. } => "tendon-vel",
            Self::TendonActFrc { .. } => "tendon-act-frc",
            Self::TendonLimitPos { .. } => "tendon-limit-pos",
            Self::TendonLimitVel { .. } => "tendon-limit-vel",
            Self::TendonLimitFrc { .. } => "tendon-limit-frc",
            Self::FramePos { .. } => "frame-pos",
            Self::FrameQuat { .. } => "frame-quat",
            Self::FrameAxis { .. } => "frame-axis",
            Self::FrameLinVel { .. } => "frame-lin-vel",
            Self::FrameAngVel { .. } => "frame-ang-vel",
            Self::FrameLinAcc { .. } => "frame-lin-acc",
            Self::FrameAngAcc { .. } => "frame-ang-acc",
            Self::SubtreeCom { .. } => "subtree-com",
            Self::SubtreeLinVel { .. } => "subtree-lin-vel",
            Self::SubtreeAngMom { .. } => "subtree-ang-mom",
            Self::GeomDist { .. } => "geom-dist",
            Self::GeomNormal { .. } => "geom-normal",
            Self::GeomFromTo { .. } => "geom-from-to",
            Self::Contact(_) => "contact",
            Self::PotentialEnergy => "potential-energy",
            Self::KineticEnergy => "kinetic-energy",
            Self::Clock => "clock",
            Self::CamProjection { .. } => "cam-projection",
            Self::InsideSite { .. } => "inside-site",
            Self::InsideSiteEnclosed { .. } => "inside-site-enclosed",
            Self::Rangefinder { .. } => "rangefinder",
            Self::Tactile { .. } => "tactile",
            Self::RangefinderFields { .. } => "rangefinder-fields",
            Self::CameraRangefinder { .. } => "camera-rangefinder",
            Self::ActuatorPosMulti { .. } => "actuator-pos-multi",
            Self::ActuatorVelMulti { .. } => "actuator-vel-multi",
            Self::ActuatorFrcMulti { .. } => "actuator-frc-multi",
            Self::Plugin { .. } => "plugin",
            Self::User { .. } => "user",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Accelerometer { .. } => 1,
            Self::Gyro { .. } => 2,
            Self::Velocimeter { .. } => 3,
            Self::Force { .. } => 4,
            Self::Torque { .. } => 5,
            Self::Magnetometer { .. } => 6,
            Self::Touch { .. } => 7,
            Self::JointPos { .. } => 8,
            Self::JointVel { .. } => 9,
            Self::BallQuat { .. } => 10,
            Self::BallAngVel { .. } => 11,
            Self::ActuatorPos { .. } => 12,
            Self::ActuatorVel { .. } => 13,
            Self::ActuatorFrc { .. } => 14,
            Self::JointActFrc { .. } => 15,
            Self::JointLimitPos { .. } => 16,
            Self::JointLimitVel { .. } => 17,
            Self::JointLimitFrc { .. } => 18,
            Self::TendonPos { .. } => 19,
            Self::TendonVel { .. } => 20,
            Self::TendonActFrc { .. } => 21,
            Self::TendonLimitPos { .. } => 22,
            Self::TendonLimitVel { .. } => 23,
            Self::TendonLimitFrc { .. } => 24,
            Self::FramePos { .. } => 25,
            Self::FrameQuat { .. } => 26,
            Self::FrameAxis { .. } => 27,
            Self::FrameLinVel { .. } => 28,
            Self::FrameAngVel { .. } => 29,
            Self::FrameLinAcc { .. } => 30,
            Self::FrameAngAcc { .. } => 31,
            Self::SubtreeCom { .. } => 32,
            Self::SubtreeLinVel { .. } => 33,
            Self::SubtreeAngMom { .. } => 34,
            Self::GeomDist { .. } => 35,
            Self::GeomNormal { .. } => 36,
            Self::GeomFromTo { .. } => 37,
            Self::Contact(_) => 38,
            Self::PotentialEnergy => 39,
            Self::KineticEnergy => 40,
            Self::Clock => 41,
            Self::CamProjection { .. } => 42,
            Self::InsideSite { .. } => 43,
            Self::Rangefinder { .. } => 44,
            Self::InsideSiteEnclosed { .. } => 45,
            Self::Tactile { .. } => 46,
            Self::RangefinderFields { .. } => 47,
            Self::CameraRangefinder { .. } => 48,
            Self::ActuatorPosMulti { .. } => 49,
            Self::ActuatorVelMulti { .. } => 50,
            Self::ActuatorFrcMulti { .. } => 51,
            Self::Plugin { .. } => 52,
            Self::User { .. } => 53,
        }
    }
}

/// Readout interpolation mode mirrored for pure-data scenario declarations
/// (maps 1:1 to `fs_control::history::HistoryInterp` in `fs-runtime`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SensorHistoryInterp {
    /// Hold the most recent sample at or before query time.
    ZeroOrderHold,
    /// Linear interpolation between bracketing samples.
    Linear,
    /// Catmull--Rom cubic Hermite interpolation.
    CubicHermite,
}

impl SensorHistoryInterp {
    const fn tag(self) -> u8 {
        match self {
            Self::ZeroOrderHold => 0,
            Self::Linear => 1,
            Self::CubicHermite => 2,
        }
    }
}

/// Optional pure-data periodic sampling and transport-delay declaration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorSamplingSpec {
    /// Ring-buffer sample capacity (`>= 1`).
    pub capacity: usize,
    /// Transport delay applied at readout (`now_s - delay_s`) [s] (`>= 0`).
    pub delay_s: f64,
    /// Sampling period [s] (`0.0` samples every step; `0.005` = 200 Hz IMU).
    pub interval_s: f64,
    /// Reference tick phase [s] (finite).
    pub phase_s: f64,
    /// Readout interpolation mode.
    pub interp: SensorHistoryInterp,
}

impl SensorSamplingSpec {
    /// Construct a periodic-rate channel (e.g. `rate_hz = 200.0`) with delay and capacity.
    pub fn periodic_hz(
        rate_hz: f64,
        delay_s: f64,
        capacity: usize,
        interp: SensorHistoryInterp,
    ) -> Result<Self, RoboticsSensorError> {
        if !rate_hz.is_finite() || rate_hz <= 0.0 {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "sampling rate_hz must be finite and strictly positive",
            });
        }
        let spec = Self {
            capacity,
            delay_s,
            interval_s: 1.0 / rate_hz,
            phase_s: 0.0,
            interp,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validate all fields for finiteness and nonnegativity.
    pub fn validate(self) -> Result<(), RoboticsSensorError> {
        if self.capacity == 0 {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "sampling capacity must be at least 1",
            });
        }
        if !self.delay_s.is_finite() || self.delay_s < 0.0 {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "sampling delay_s must be finite and nonnegative",
            });
        }
        if !self.interval_s.is_finite() || self.interval_s < 0.0 {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "sampling interval_s must be finite and nonnegative",
            });
        }
        if !self.phase_s.is_finite() {
            return Err(RoboticsSensorError::NonFinite {
                field: "sampling.phase_s",
            });
        }
        Ok(())
    }
}

/// Pure-metadata stochastic noise distribution applied strictly **outside** physics `step()`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SensorNoiseModel {
    /// Ideal noiseless readout (zero draws consumed).
    #[default]
    None,
    /// Additive i.i.d. Gaussian noise `N(bias, std_dev^2)` via deterministic Box--Muller.
    Gaussian {
        /// Standard deviation (`>= 0`, in sensor SI units).
        std_dev: f64,
        /// Constant additive bias (in sensor SI units).
        bias: f64,
    },
    /// Additive i.i.d. uniform noise `U(bias - half_width, bias + half_width)`.
    Uniform {
        /// Symmetric half-width (`>= 0`, in sensor SI units).
        half_width: f64,
        /// Constant additive bias (in sensor SI units).
        bias: f64,
    },
    /// Additive Gaussian noise followed by uniform ADC quantization `round(x / resolution) * resolution`.
    QuantizedGaussian {
        /// Standard deviation (`>= 0`).
        std_dev: f64,
        /// Constant additive bias.
        bias: f64,
        /// Quantization step (`> 0`).
        resolution: f64,
    },
}

impl SensorNoiseModel {
    /// Validate distribution parameters.
    pub fn validate(self) -> Result<(), RoboticsSensorError> {
        match self {
            Self::None => Ok(()),
            Self::Gaussian { std_dev, bias } => {
                if !std_dev.is_finite() || !bias.is_finite() {
                    return Err(RoboticsSensorError::NonFinite {
                        field: "noise.gaussian",
                    });
                }
                if std_dev < 0.0 {
                    return Err(RoboticsSensorError::InvalidParameter {
                        what: "Gaussian noise std_dev must be nonnegative",
                    });
                }
                Ok(())
            }
            Self::Uniform { half_width, bias } => {
                if !half_width.is_finite() || !bias.is_finite() {
                    return Err(RoboticsSensorError::NonFinite {
                        field: "noise.uniform",
                    });
                }
                if half_width < 0.0 {
                    return Err(RoboticsSensorError::InvalidParameter {
                        what: "Uniform noise half_width must be nonnegative",
                    });
                }
                Ok(())
            }
            Self::QuantizedGaussian {
                std_dev,
                bias,
                resolution,
            } => {
                if !std_dev.is_finite() || !bias.is_finite() || !resolution.is_finite() {
                    return Err(RoboticsSensorError::NonFinite {
                        field: "noise.quantized_gaussian",
                    });
                }
                if std_dev < 0.0 {
                    return Err(RoboticsSensorError::InvalidParameter {
                        what: "QuantizedGaussian std_dev must be nonnegative",
                    });
                }
                if resolution <= 0.0 {
                    return Err(RoboticsSensorError::InvalidParameter {
                        what: "QuantizedGaussian resolution must be strictly positive",
                    });
                }
                Ok(())
            }
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Gaussian { .. } => 1,
            Self::Uniform { .. } => 2,
            Self::QuantizedGaussian { .. } => 3,
        }
    }
}

/// Pure-metadata noise binding for one slice `[offset .. offset + dim]` of a flat sensor vector.
///
/// Never sampled inside physics `step()`; passed explicitly to [`apply_sensor_noise`].
#[derive(Debug, Clone, PartialEq)]
pub struct SensorNoiseSpec {
    /// Stable logical sensor identifier bound directly into the Philox stream key.
    pub sensor_id: u64,
    /// Starting scalar index in `readings`.
    pub offset: usize,
    /// Number of contiguous scalar components belonging to this sensor.
    pub dim: usize,
    /// Declared distribution metadata.
    pub model: SensorNoiseModel,
    /// Optional positive post-noise cutoff clamp (`None` skips clamping).
    pub cutoff: Option<f64>,
    /// Numeric domain controlling how `cutoff` clamps outputs.
    pub data_type: SensorDataType,
    /// When `true`, renormalize `readings[offset..offset+dim]` to unit Euclidean length
    /// after adding noise (for `Axis` / `Quaternion` sensors).
    pub renormalize_unit: bool,
    /// Optional datasheet or calibration provenance string.
    pub source: String,
}

impl SensorNoiseSpec {
    /// Construct a noiseless metadata slot.
    #[must_use]
    pub fn noiseless(sensor_id: u64, offset: usize, dim: usize, data_type: SensorDataType) -> Self {
        Self {
            sensor_id,
            offset,
            dim,
            model: SensorNoiseModel::None,
            cutoff: None,
            data_type,
            renormalize_unit: false,
            source: String::new(),
        }
    }

    /// Validate parameters and text bounds.
    pub fn validate(&self) -> Result<(), RoboticsSensorError> {
        if self.dim == 0 {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "SensorNoiseSpec::dim must be at least 1",
            });
        }
        if self.offset.checked_add(self.dim).is_none() {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "SensorNoiseSpec offset + dim overflow",
            });
        }
        self.model.validate()?;
        if let Some(c) = self.cutoff
            && (!c.is_finite() || c <= 0.0)
        {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "SensorNoiseSpec::cutoff must be finite and strictly positive when Some",
            });
        }
        if self.renormalize_unit && self.dim != 3 && self.dim != 4 {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "renormalize_unit requires dim == 3 (axis) or dim == 4 (quaternion)",
            });
        }
        if self.source.len() > MAX_ROBOTICS_SENSOR_TEXT_BYTES {
            return Err(RoboticsSensorError::InvalidText {
                field: "noise.source",
            });
        }
        Ok(())
    }
}

/// Complete authored declaration of one robotics sensor channel.
#[derive(Debug, Clone, PartialEq)]
pub struct RoboticsSensorSpec {
    /// Stable unique 64-bit identifier (used for deterministic Philox noise keying).
    pub sensor_id: u64,
    /// Stable unique non-empty human-readable name.
    pub name: String,
    /// Sensor family, stage, dimension, and target indices.
    pub kind: RoboticsSensorKind,
    /// Optional positive cutoff limit (clamping or proximity search radius [m]).
    pub cutoff: Option<f64>,
    /// Optional delay / periodic sampling declaration (wired to `HistoryChannelSpec` in `fs-runtime`).
    pub sampling: Option<SensorSamplingSpec>,
    /// Pure-metadata noise model (**never** sampled inside physics `step()`).
    pub noise: SensorNoiseModel,
    /// Optional datasheet / calibration provenance note for `noise`.
    pub noise_source: String,
}

impl RoboticsSensorSpec {
    /// Construct a clean noiseless, undelayed sensor spec.
    #[must_use]
    pub fn new(sensor_id: u64, name: impl Into<String>, kind: RoboticsSensorKind) -> Self {
        Self {
            sensor_id,
            name: name.into(),
            kind,
            cutoff: None,
            sampling: None,
            noise: SensorNoiseModel::None,
            noise_source: String::new(),
        }
    }

    /// Builder setting positive `cutoff`.
    #[must_use]
    pub const fn with_cutoff(mut self, cutoff: f64) -> Self {
        self.cutoff = Some(cutoff);
        self
    }

    /// Builder attaching periodic sampling / transport delay metadata.
    #[must_use]
    pub const fn with_sampling(mut self, sampling: SensorSamplingSpec) -> Self {
        self.sampling = Some(sampling);
        self
    }

    /// Builder attaching pure-metadata noise parameters (never sampled inside physics `step()`).
    #[must_use]
    pub fn with_noise(mut self, noise: SensorNoiseModel, source: impl Into<String>) -> Self {
        self.noise = noise;
        self.noise_source = source.into();
        self
    }

    /// Earliest simulation evaluation stage.
    #[must_use]
    pub const fn stage(&self) -> SensorStage {
        self.kind.stage()
    }

    /// Scalar output width.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.kind.dim()
    }

    /// Base SI dimensions `[m, kg, s, K, A, mol]`.
    #[must_use]
    pub const fn si_dims(&self) -> [i8; 6] {
        self.kind.si_dims()
    }

    /// Canonical SI unit label.
    #[must_use]
    pub const fn si_unit(&self) -> &'static str {
        self.kind.si_unit()
    }

    /// Project the outer-only [`SensorNoiseSpec`] bound at `offset` in a flat readout buffer.
    #[must_use]
    pub fn noise_spec(&self, offset: usize) -> SensorNoiseSpec {
        let cutoff = match self.kind {
            RoboticsSensorKind::Contact(_)
            | RoboticsSensorKind::GeomDist { .. }
            | RoboticsSensorKind::GeomFromTo { .. }
            | RoboticsSensorKind::GeomNormal { .. } => None,
            _ => self.cutoff,
        };
        let renormalize_unit = matches!(
            self.kind.data_type(),
            SensorDataType::Axis | SensorDataType::Quaternion
        ) && !matches!(self.noise, SensorNoiseModel::None);
        SensorNoiseSpec {
            sensor_id: self.sensor_id,
            offset,
            dim: self.kind.dim(),
            model: self.noise,
            cutoff,
            data_type: self.kind.data_type(),
            renormalize_unit,
            source: self.noise_source.clone(),
        }
    }

    /// Validate name, kind, cutoff, sampling, and noise metadata.
    pub fn validate(&self) -> Result<(), RoboticsSensorError> {
        if self.name.trim().is_empty() || self.name.len() > MAX_ROBOTICS_SENSOR_TEXT_BYTES {
            return Err(RoboticsSensorError::InvalidText { field: "name" });
        }
        if self.noise_source.len() > MAX_ROBOTICS_SENSOR_TEXT_BYTES {
            return Err(RoboticsSensorError::InvalidText {
                field: "noise_source",
            });
        }
        if let RoboticsSensorKind::Contact(c) = self.kind {
            c.validate()?;
        }
        if let RoboticsSensorKind::Tactile {
            taxel_count,
            channels,
            ..
        } = self.kind
            && (taxel_count == 0 || !matches!(channels, 1 | 3))
        {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "tactile sensor requires taxel_count > 0 and channels in {1, 3}",
            });
        }
        if let Some(c) = self.cutoff
            && (!c.is_finite() || c <= 0.0)
        {
            return Err(RoboticsSensorError::InvalidParameter {
                what: "sensor cutoff must be finite and strictly positive when Some",
            });
        }
        if let Some(s) = self.sampling {
            s.validate()?;
        }
        self.noise.validate()?;
        Ok(())
    }

    /// Domain-separated hash covering all physics-facing fields **and excluding**
    /// `noise` / `noise_source` (Gauntlet G5 purity check).
    #[must_use]
    pub fn raw_physics_identity_hash(&self) -> ContentHash {
        let mut h = DomainHasher::new(ROBOTICS_SENSOR_RAW_IDENTITY_DOMAIN);
        absorb_raw_physics(&mut h, self);
        h.finalize()
    }

    /// Domain-separated hash covering the complete spec **including** `noise` / `noise_source`.
    #[must_use]
    pub fn canonical_identity_hash(&self) -> ContentHash {
        let mut h = DomainHasher::new(ROBOTICS_SENSOR_IDENTITY_DOMAIN);
        absorb_raw_physics(&mut h, self);
        h.update(&[self.noise.tag()]);
        match self.noise {
            SensorNoiseModel::None => {}
            SensorNoiseModel::Gaussian { std_dev, bias } => {
                absorb_f64(&mut h, std_dev);
                absorb_f64(&mut h, bias);
            }
            SensorNoiseModel::Uniform { half_width, bias } => {
                absorb_f64(&mut h, half_width);
                absorb_f64(&mut h, bias);
            }
            SensorNoiseModel::QuantizedGaussian {
                std_dev,
                bias,
                resolution,
            } => {
                absorb_f64(&mut h, std_dev);
                absorb_f64(&mut h, bias);
                absorb_f64(&mut h, resolution);
            }
        }
        absorb_str(&mut h, &self.noise_source);
        h.finalize()
    }
}

/// Validate a slice of [`RoboticsSensorSpec`]s, enforcing unique `sensor_id`s and unique `name`s,
/// and return the total flat `f64` buffer width.
pub fn validate_robotics_sensor_set(
    specs: &[RoboticsSensorSpec],
) -> Result<usize, RoboticsSensorError> {
    let mut total = 0usize;
    for (i, spec) in specs.iter().enumerate() {
        spec.validate()?;
        for prev in &specs[..i] {
            if prev.sensor_id == spec.sensor_id {
                return Err(RoboticsSensorError::DuplicateIdentifier { kind: "sensor_id" });
            }
            if prev.name == spec.name {
                return Err(RoboticsSensorError::DuplicateIdentifier { kind: "name" });
            }
        }
        total = total
            .checked_add(spec.dim())
            .ok_or(RoboticsSensorError::InvalidParameter {
                what: "total robotics sensor bank width overflow",
            })?;
    }
    Ok(total)
}

/// Apply MuJoCo-compatible cutoff clamping to a single sensor's values slice.
pub fn apply_robotics_cutoff(values: &mut [f64], kind: RoboticsSensorKind, cutoff: Option<f64>) {
    let Some(c) = cutoff else {
        return;
    };
    if !(c.is_finite() && c > 0.0) {
        return;
    }
    match kind {
        RoboticsSensorKind::Contact(_)
        | RoboticsSensorKind::GeomFromTo { .. }
        | RoboticsSensorKind::GeomNormal { .. } => return,
        RoboticsSensorKind::GeomDist { .. } => {
            for v in values {
                if *v > c {
                    *v = c;
                }
            }
            return;
        }
        _ => {}
    }
    clamp_by_data_type(values, kind.data_type(), c);
}

fn clamp_by_data_type(values: &mut [f64], data_type: SensorDataType, cutoff: f64) {
    match data_type {
        SensorDataType::Real => {
            for v in values {
                *v = v.clamp(-cutoff, cutoff);
            }
        }
        SensorDataType::Positive => {
            for v in values {
                *v = v.clamp(0.0, cutoff);
            }
        }
        SensorDataType::Axis | SensorDataType::Quaternion => {}
    }
}

/// Counter-based Philox4x64-10 noise stream keyed losslessly by `(run_id, step, sensor_id)`.
///
/// Built on [`fs_rand::StreamKeyV2`] / [`fs_rand::StreamV2`], giving each axis its own
/// full 64-bit word (`seed = run_id`, `kernel = ROBOTICS_SENSOR_NOISE_KERNEL_ID`,
/// `tile = sensor_id`, `iteration = step`) with zero truncation and complete
/// permutation invariance across sensor ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhiloxStream {
    run_id: u64,
    step: u64,
    kernel_id: u64,
    draws_consumed: u64,
}

impl PhiloxStream {
    /// Open a deterministic observation-noise stream for `(run_id, step)`.
    #[must_use]
    pub const fn new(run_id: u64, step: u64) -> Self {
        Self {
            run_id,
            step,
            kernel_id: ROBOTICS_SENSOR_NOISE_KERNEL_ID,
            draws_consumed: 0,
        }
    }

    /// Open a stream with an explicit custom 64-bit domain `kernel_id`.
    #[must_use]
    pub const fn with_kernel(run_id: u64, step: u64, kernel_id: u64) -> Self {
        Self {
            run_id,
            step,
            kernel_id,
            draws_consumed: 0,
        }
    }

    /// Bound run identifier (`seed`).
    #[must_use]
    pub const fn run_id(&self) -> u64 {
        self.run_id
    }

    /// Bound discrete step index (`iteration`).
    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Advance or jump to a specific step counter.
    pub fn set_step(&mut self, step: u64) {
        self.step = step;
    }

    /// Re-key both `run_id` and `step`.
    pub fn rekey(&mut self, run_id: u64, step: u64) {
        self.run_id = run_id;
        self.step = step;
    }

    /// Total uniform 64-bit Philox draws consumed across all calls on this handle.
    #[must_use]
    pub const fn draws_consumed(&self) -> u64 {
        self.draws_consumed
    }

    /// Draw a single deterministic `Uniform[0, 1)` sample for `(run_id, step, sensor_id, draw_index)`.
    #[must_use]
    pub fn uniform_unit_at(&self, sensor_id: u64, draw_index: u64) -> f64 {
        let key =
            StreamKeyV2::from_exec_parts_v2(self.run_id, self.kernel_id, sensor_id, self.step);
        let word = fs_rand::StreamV2::at(key, draw_index)[0];
        (word >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Draw a single deterministic standard normal `N(0, 1)` via strict Box--Muller
    /// (`fs_math::det::{sqrt, ln, cos}`), consuming counter indices `2 * component`
    /// and `2 * component + 1`.
    #[must_use]
    pub fn standard_normal_for(&mut self, sensor_id: u64, component: u64) -> f64 {
        let base = component.wrapping_mul(2);
        let u_raw = self.uniform_unit_at(sensor_id, base);
        let v = self.uniform_unit_at(sensor_id, base.wrapping_add(1));
        self.draws_consumed = self.draws_consumed.saturating_add(2);
        let u = 1.0 - u_raw; // u in (0, 1]
        let radius = det::sqrt(-2.0 * det::ln(u));
        let angle = 2.0 * core::f64::consts::PI * v;
        radius * det::cos(angle)
    }

    /// Draw a single deterministic `Uniform[-1, 1)` sample for `(sensor_id, component)`.
    #[must_use]
    pub fn uniform_signed_for(&mut self, sensor_id: u64, component: u64) -> f64 {
        let u = self.uniform_unit_at(sensor_id, component);
        self.draws_consumed = self.draws_consumed.saturating_add(1);
        2.0 * u - 1.0
    }
}

/// Apply pure-metadata observation noise **outside** physics `step()` using a
/// counter-based [`PhiloxStream`] keyed by `(run_id, step, spec.sensor_id)`.
///
/// ## Determinism Properties
/// - **Shuffle-invariant**: permuting the order of `specs` yields bitwise identical
///   output for every sensor (assuming disjoint slices).
/// - **Isolation**: changing `spec_a.model` never changes any draw or bit of `spec_b`.
/// - **Atomic validation**: every spec and slice bound is validated before mutating `readings`.
/// - **Zero draws on `SensorNoiseModel::None`**: ideal sensors remain bitwise identical
///   (optional post-noise cutoff is still respected if explicitly configured on `spec`).
pub fn apply_sensor_noise(
    readings: &mut [f64],
    specs: &[SensorNoiseSpec],
    stream: &mut PhiloxStream,
) -> Result<(), RoboticsSensorError> {
    // Pass 1: validate all specs and input finiteness before mutating readings.
    for spec in specs {
        spec.validate()?;
        let end = spec.offset + spec.dim;
        if end > readings.len() {
            return Err(RoboticsSensorError::SliceOutOfBounds {
                sensor_id: spec.sensor_id,
                offset: spec.offset,
                dim: spec.dim,
                readings_len: readings.len(),
            });
        }
        for &val in &readings[spec.offset..end] {
            if !val.is_finite() {
                return Err(RoboticsSensorError::NonFinite { field: "readings" });
            }
        }
    }

    // Pass 2: perturb each sensor strictly from its own (run_id, step, sensor_id) key.
    for spec in specs {
        let slice = &mut readings[spec.offset..spec.offset + spec.dim];
        match spec.model {
            SensorNoiseModel::None => {}
            SensorNoiseModel::Gaussian { std_dev, bias } => {
                for (comp, slot) in slice.iter_mut().enumerate() {
                    let z = if std_dev > 0.0 {
                        stream.standard_normal_for(spec.sensor_id, comp as u64)
                    } else {
                        0.0
                    };
                    *slot = *slot + bias + std_dev * z;
                }
            }
            SensorNoiseModel::Uniform { half_width, bias } => {
                for (comp, slot) in slice.iter_mut().enumerate() {
                    let u = if half_width > 0.0 {
                        stream.uniform_signed_for(spec.sensor_id, comp as u64)
                    } else {
                        0.0
                    };
                    *slot = *slot + bias + half_width * u;
                }
            }
            SensorNoiseModel::QuantizedGaussian {
                std_dev,
                bias,
                resolution,
            } => {
                for (comp, slot) in slice.iter_mut().enumerate() {
                    let z = if std_dev > 0.0 {
                        stream.standard_normal_for(spec.sensor_id, comp as u64)
                    } else {
                        0.0
                    };
                    let noisy = *slot + bias + std_dev * z;
                    *slot = (noisy / resolution).round() * resolution;
                }
            }
        }
        if let Some(c) = spec.cutoff {
            clamp_by_data_type(slice, spec.data_type, c);
        }
        if spec.renormalize_unit {
            let mut ns = 0.0;
            for &v in slice.iter() {
                ns += v * v;
            }
            if !ns.is_finite() || ns <= 1.0e-24 {
                return Err(RoboticsSensorError::DegenerateUnitVector {
                    sensor_id: spec.sensor_id,
                });
            }
            let inv = 1.0 / det::sqrt(ns);
            for slot in slice.iter_mut() {
                *slot *= inv;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Canonical identity-hashing helpers
// ---------------------------------------------------------------------------

fn absorb_u64(h: &mut DomainHasher, v: u64) {
    h.update(&v.to_le_bytes());
}

fn absorb_f64(h: &mut DomainHasher, v: f64) {
    let canonical = if v == 0.0 { 0.0_f64 } else { v };
    h.update(&canonical.to_bits().to_le_bytes());
}

fn absorb_str(h: &mut DomainHasher, s: &str) {
    absorb_u64(h, s.len() as u64);
    h.update(s.as_bytes());
}

fn absorb_frame_ref(h: &mut DomainHasher, r: FrameTargetRef) {
    match r {
        FrameTargetRef::World => h.update(&[0]),
        FrameTargetRef::BodyCom(i) => {
            h.update(&[1]);
            absorb_u64(h, i as u64);
        }
        FrameTargetRef::XBody(i) => {
            h.update(&[2]);
            absorb_u64(h, i as u64);
        }
        FrameTargetRef::Site(i) => {
            h.update(&[3]);
            absorb_u64(h, i as u64);
        }
        FrameTargetRef::Geom(i) => {
            h.update(&[4]);
            absorb_u64(h, i as u64);
        }
        FrameTargetRef::Camera(i) => {
            h.update(&[5]);
            absorb_u64(h, i as u64);
        }
    }
}

fn absorb_opt_frame_ref(h: &mut DomainHasher, r: Option<FrameTargetRef>) {
    match r {
        None => h.update(&[0]),
        Some(f) => {
            h.update(&[1]);
            absorb_frame_ref(h, f);
        }
    }
}

fn absorb_collision_ref(h: &mut DomainHasher, r: CollisionTargetRef) {
    match r {
        CollisionTargetRef::Geom(i) => {
            h.update(&[1]);
            absorb_u64(h, i as u64);
        }
        CollisionTargetRef::Site(i) => {
            h.update(&[2]);
            absorb_u64(h, i as u64);
        }
        CollisionTargetRef::Body(i) => {
            h.update(&[3]);
            absorb_u64(h, i as u64);
        }
        CollisionTargetRef::WorldGeoms => h.update(&[4]),
        CollisionTargetRef::XBody(i) => {
            h.update(&[5]);
            absorb_u64(h, i as u64);
        }
    }
}

fn absorb_contact_target(h: &mut DomainHasher, t: ContactMatchTarget) {
    match t {
        ContactMatchTarget::Wildcard => h.update(&[0]),
        ContactMatchTarget::World => h.update(&[1]),
        ContactMatchTarget::Site(i) => {
            h.update(&[2]);
            absorb_u64(h, i as u64);
        }
        ContactMatchTarget::Geom(i) => {
            h.update(&[3]);
            absorb_u64(h, i as u64);
        }
        ContactMatchTarget::Body(i) => {
            h.update(&[4]);
            absorb_u64(h, i as u64);
        }
        ContactMatchTarget::XBody(i) => {
            h.update(&[5]);
            absorb_u64(h, i as u64);
        }
    }
}

fn absorb_raw_physics(h: &mut DomainHasher, spec: &RoboticsSensorSpec) {
    absorb_u64(h, u64::from(ROBOTICS_SENSOR_SCHEMA_VERSION));
    absorb_u64(h, spec.sensor_id);
    absorb_str(h, &spec.name);
    h.update(&[
        spec.kind.tag(),
        spec.kind.stage().tag(),
        spec.kind.data_type().tag(),
    ]);
    match spec.kind {
        RoboticsSensorKind::Accelerometer { site }
        | RoboticsSensorKind::Gyro { site }
        | RoboticsSensorKind::Velocimeter { site }
        | RoboticsSensorKind::Force { site }
        | RoboticsSensorKind::Torque { site }
        | RoboticsSensorKind::Magnetometer { site }
        | RoboticsSensorKind::Touch { site } => absorb_u64(h, site as u64),
        RoboticsSensorKind::JointPos { link }
        | RoboticsSensorKind::JointVel { link }
        | RoboticsSensorKind::BallQuat { link }
        | RoboticsSensorKind::BallAngVel { link }
        | RoboticsSensorKind::JointActFrc { link }
        | RoboticsSensorKind::JointLimitPos { link }
        | RoboticsSensorKind::JointLimitVel { link }
        | RoboticsSensorKind::JointLimitFrc { link }
        | RoboticsSensorKind::SubtreeCom { root_link: link }
        | RoboticsSensorKind::SubtreeLinVel { root_link: link }
        | RoboticsSensorKind::SubtreeAngMom { root_link: link } => absorb_u64(h, link as u64),
        RoboticsSensorKind::ActuatorPos { actuator }
        | RoboticsSensorKind::ActuatorVel { actuator }
        | RoboticsSensorKind::ActuatorFrc { actuator } => absorb_u64(h, actuator as u64),
        RoboticsSensorKind::TendonPos { tendon }
        | RoboticsSensorKind::TendonVel { tendon }
        | RoboticsSensorKind::TendonActFrc { tendon }
        | RoboticsSensorKind::TendonLimitPos { tendon }
        | RoboticsSensorKind::TendonLimitVel { tendon }
        | RoboticsSensorKind::TendonLimitFrc { tendon } => absorb_u64(h, tendon as u64),
        RoboticsSensorKind::FramePos { target, ref_frame }
        | RoboticsSensorKind::FrameQuat { target, ref_frame }
        | RoboticsSensorKind::FrameLinVel { target, ref_frame }
        | RoboticsSensorKind::FrameAngVel { target, ref_frame }
        | RoboticsSensorKind::FrameLinAcc { target, ref_frame }
        | RoboticsSensorKind::FrameAngAcc { target, ref_frame } => {
            absorb_frame_ref(h, target);
            absorb_opt_frame_ref(h, ref_frame);
        }
        RoboticsSensorKind::FrameAxis {
            target,
            axis,
            ref_frame,
        } => {
            absorb_frame_ref(h, target);
            h.update(&[axis as u8]);
            absorb_opt_frame_ref(h, ref_frame);
        }
        RoboticsSensorKind::GeomDist { target1, target2 }
        | RoboticsSensorKind::GeomNormal { target1, target2 }
        | RoboticsSensorKind::GeomFromTo { target1, target2 } => {
            absorb_collision_ref(h, target1);
            absorb_collision_ref(h, target2);
        }
        RoboticsSensorKind::Contact(c) => {
            absorb_contact_target(h, c.obj1);
            absorb_contact_target(h, c.obj2);
            h.update(&c.fields.bits().to_le_bytes());
            h.update(&[c.reduction.tag()]);
            absorb_u64(h, c.max_slots as u64);
        }
        RoboticsSensorKind::PotentialEnergy
        | RoboticsSensorKind::KineticEnergy
        | RoboticsSensorKind::Clock => {}
        RoboticsSensorKind::CamProjection { site, camera } => {
            absorb_u64(h, site as u64);
            absorb_u64(h, camera as u64);
        }
        RoboticsSensorKind::InsideSite { target, site }
        | RoboticsSensorKind::InsideSiteEnclosed { target, site } => {
            absorb_frame_ref(h, target);
            absorb_u64(h, site as u64);
        }
        RoboticsSensorKind::Rangefinder { site } => {
            absorb_u64(h, site as u64);
        }
        RoboticsSensorKind::Tactile {
            geom,
            taxel_count,
            channels,
        } => {
            absorb_u64(h, geom as u64);
            absorb_u64(h, taxel_count as u64);
            absorb_u64(h, channels as u64);
        }
        RoboticsSensorKind::RangefinderFields {
            site,
            data_mask,
            scalar_dim,
        } => {
            absorb_u64(h, site as u64);
            h.update(&[data_mask]);
            absorb_u64(h, scalar_dim as u64);
        }
        RoboticsSensorKind::CameraRangefinder {
            camera,
            data_mask,
            width,
            height,
            scalar_dim,
        } => {
            absorb_u64(h, camera as u64);
            h.update(&[data_mask]);
            absorb_u64(h, width as u64);
            absorb_u64(h, height as u64);
            absorb_u64(h, scalar_dim as u64);
        }
        RoboticsSensorKind::ActuatorPosMulti { actuator, dim }
        | RoboticsSensorKind::ActuatorVelMulti { actuator, dim }
        | RoboticsSensorKind::ActuatorFrcMulti { actuator, dim } => {
            absorb_u64(h, actuator as u64);
            absorb_u64(h, dim as u64);
        }
        RoboticsSensorKind::Plugin {
            plugin_id,
            dim,
            stage,
        } => {
            absorb_u64(h, plugin_id as u64);
            absorb_u64(h, dim as u64);
            h.update(&[stage as u8]);
        }
        RoboticsSensorKind::User {
            user_id,
            dim,
            stage,
        } => {
            absorb_u64(h, user_id as u64);
            absorb_u64(h, dim as u64);
            h.update(&[stage as u8]);
        }
    }
    match spec.cutoff {
        None => h.update(&[0]),
        Some(c) => {
            h.update(&[1]);
            absorb_f64(h, c);
        }
    }
    match spec.sampling {
        None => h.update(&[0]),
        Some(s) => {
            h.update(&[1]);
            absorb_u64(h, s.capacity as u64);
            absorb_f64(h, s.delay_s);
            absorb_f64(h, s.interval_s);
            absorb_f64(h, s.phase_s);
            h.update(&[s.interp.tag()]);
        }
    }
}
