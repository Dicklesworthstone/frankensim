//! Anthropometric 3D commercial kitchen staff whole-body IK, two-handed tool-grasp
//! manipulation, bidirectional physics coupling, zero-collision locomotion, and
//! deterministic byte-free `fldt.catering.sim_replay.v2` engine (`KM10.6`).
//!
//! Extends [`crate::kitchen_flow`] (`KM6.4`) without breaking any existing spatial
//! tests:
//! - Dimension-exact `p05`/`p50`/`p95` anthropometric skeletons (`29` articulated bones
//!   matching `assets/kitchens/staff/staff_rig_manifest.json` & `anthropometrics.tsv`);
//! - Analytic + damped-least-squares whole-body IK honoring exact anatomical joint ROM
//!   limits (`0` violations), stance-foot floor locking (`z_foot = 0.0 ± 0.001 m`,
//!   foot-skate `< 5 mm`), dynamic gaze tracking, and whole-body Center-of-Mass
//!   projection kept strictly inside the bipedal support polygon during deep leans;
//! - Coordinated two-handed culinary tool manipulation:
//!   - Knife chopping: `pinch_grip_R` on knife + `claw_grip_L` offset `>= 25 mm` behind
//!     the blade plane (zero finger-through-blade clipping);
//!   - Skillet sauté/deglaze/pour: `grip_L` steadies skillet handle while `grip_R` stirs
//!     (`stir_rpm`) or pours (`pour_u`);
//!   - Heavy dual-handle carry (`> 5 kg` stockpot / full hotel pan): automatic symmetric
//!     dual-hand hold + lumbar/shoulder torque proxy strictly tagged `Color::Estimated`;
//!   - Rolling `20.5" x 26"` speed-rack push/steer: both hands locked onto rear uprights
//!     with non-holonomic caster steering radius;
//!   - Active deep-fryer oil vat & open-flame forearm keep-out (`>= 120 mm` clearance);
//! - Exact 1-to-1 bidirectional physics signals (`door_u`, `stir_rpm`, `pour_u`,
//!   `basket_z`, `slice_xi`) feeding `KM4.2`, `KM2.2`, `KM6.1b`, `KM1.1`, `KM5.1`;
//! - Continuous swept 3D multi-capsule + `fs-contact` broad-phase zero-collision
//!   enforcement (`max_penetration_mm < 1.0` across 100% of frames);
//! - Deterministic zero-`serde` `fldt.catering.sim_replay.v2` wire codec with quantized
//!   `i16` smallest-three skeletal quaternions, pure-Rust trailing BLAKE3 digest,
//!   Law V-L16 OEM denylist, zero-PII, and zero-video-bytes gates.

/// Continuous 3D multi-capsule, held-object OBB, door-arc, and tight-aisle zero-collision engine.
pub mod collision;
/// Whole-body IK, bipedal zero-foot-skate gait, gaze tracking, CoM balance, and tool manipulation.
pub mod ik;
/// Byte-free `fldt.catering.sim_replay.v2` canonical codec, BLAKE3, and smallest-three `i16` quats.
pub mod replay_v2;

use core::fmt;

use fs_exec::CancelGate;
use fs_math::det;

use crate::Vec3;
use crate::kitchen_flow::geometry::{
    DoorGeometry, DoorKind, Obb2D, SPEED_RACK_LENGTH_M, Vec2, shortest_angle_delta, wrap_angle_rad,
};
use crate::kitchen_flow::replay::{
    ReplayActorSample, ReplayDoorSample, ReplayRackSample, ReplayThermalZoneSample,
    SIM_REPLAY_SCHEMA_ID, is_valid_generic_archetype_id, validate_clean_wire_identifier,
};
use crate::kitchen_flow::{KitchenFlowError, StationKind};

pub use collision::{
    Capsule3D, DynamicDoorState, DynamicRackState, FrameClearanceAudit, HeldObjectObb3D,
    audit_multi_cook_frame_clearance, build_body_capsules_world, cook_nav_radius_m,
    segment_segment_distance_sq_3d, step_zero_collision_locomotion,
    verify_external_trajectory_clearance,
};
pub use ik::{
    AnthropometricPreset, AnthropometricProfile, BipedalGaitState, BoneId, HeldSocketKind,
    JointAnglesDeg, JointRomLimits, LEG_MASS_FRACTION, MAX_JOINT_OMEGA_RAD_S, PELVIS_MASS_FRACTION,
    SkeletonPose, StanceFoot, UPPER_BODY_MASS_FRACTION, WholeBodyTargets, cook_local_to_world,
    gaze_alignment_error_deg, point_in_bipedal_support_polygon, projected_com_local_y_m,
    projected_com_world_xy, segment_clearance_to_thermal_zone, solve_whole_body_pose,
    world_to_cook_local,
};
pub use replay_v2::{
    CANONICAL_BONE_NAMES, EncodedReplayArtifactV2, Quat, ReplayCollisionAuditV2,
    ReplayEquipmentArticulationV2, ReplayFrameV2, ReplaySocketTransitionV2, ReplayStaffPoseV2,
    SIM_REPLAY_V2_SCHEMA_ID, SIM_REPLAY_V2_SCHEMA_VERSION, SKELETON_BONE_COUNT, SimReplayPayloadV2,
    SmallestThreeQuatI16, blake3_bytes, blake3_hex, decode_replay_v2, encode_replay_v2,
};

/// Explicit evidence color tag for ergonomic lumbar/shoulder torque proxies.
pub const ERGONOMIC_EVIDENCE_COLOR: &str = "Color::Estimated";

/// Explicit estimator identity for `fs_evidence::Color::Estimated`.
pub const ERGONOMIC_ESTIMATOR_ID: &str = "fs-mbd::kitchen_human::whole-body-ergonomic-proxy-v1";

/// Declared model-form dispersion band (`35%`) for ergonomic torque proxies.
pub const ERGONOMIC_ESTIMATOR_DISPERSION: f64 = 0.35;

/// Non-waivable no-claim disclaimer for ergonomic outputs (no OSHA/clinical certification).
pub const ERGONOMIC_NO_CLAIM: &str = "PreOperationalDesignScreen/NoClinicalOrOshaCertification";

/// Hard interpenetration ceiling across 100% of frames [mm].
pub const MAX_ADMITTED_HUMAN_PENETRATION_MM: f64 = 1.0;

/// Maximum permitted horizontal foot-skate while planted in stance [mm].
pub const MAX_FOOT_SKATE_MM: f64 = 5.0;

/// Maximum permitted stance-foot floor elevation error `|z_foot|` [m].
pub const MAX_STANCE_FOOT_Z_ERR_M: f64 = 0.001;

/// Minimum mandatory forearm clearance around active deep-fryer oil vats & open flames [m].
pub const MIN_FRYER_FOREARM_CLEARANCE_M: f64 = 0.120;

/// Minimum mandatory `claw_grip_L` safety offset behind chef-knife blade plane [m].
pub const MIN_CLAW_BLADE_OFFSET_M: f64 = 0.025;

/// Load mass threshold [kg] triggering automatic symmetric two-handed carry.
pub const HEAVY_DUAL_HAND_THRESHOLD_KG: f64 = 5.0;

/// Maximum simulation ticks admitted in one call (RULE 1.1 resource bound).
const MAX_HUMAN_SIM_TICKS: u64 = 120_000;

/// Structured refusal errors raised by the commercial kitchen articulated-staff engine.
#[derive(Debug, Clone, PartialEq)]
pub enum KitchenHumanError {
    /// Configuration or geometry input violated its admitted physical domain.
    InvalidSpec {
        /// Stable field path.
        field: &'static str,
        /// Explanation.
        detail: String,
    },
    /// Law V-L16 commercial kitchen OEM brand leak detected on a wire identifier.
    OemBrandLeak {
        /// Offending field.
        field: &'static str,
        /// Matched forbidden brand token.
        token: &'static str,
    },
    /// Forbidden PII, biometric, real-face, or raw video-byte token detected.
    PrivacyOrVideoBytesForbidden {
        /// Offending field.
        field: &'static str,
        /// Matched forbidden token.
        token: &'static str,
    },
    /// Deterministic `fs-contact` broad-phase refused.
    BroadPhase {
        /// Underlying error detail.
        detail: String,
    },
    /// Hard zero-collision invariant violated (`penetration_mm >= 1.0`).
    PenetrationInvariantViolated {
        /// Offending tick index.
        tick: u64,
        /// Colliding entity pair.
        pair: String,
        /// Observed penetration depth [mm].
        penetration_mm: f64,
    },
    /// Anatomical joint ROM invariant violated.
    JointRomViolated {
        /// Offending tick index.
        tick: u64,
        /// Offending actor identifier.
        actor_id: String,
        /// Violation count.
        violations: usize,
    },
    /// Mandatory thermal (`>= 120 mm`) or knife-claw (`>= 25 mm`) safety margin violated.
    SafetyKeepOutViolated {
        /// Offending tick index.
        tick: u64,
        /// Safety rule label.
        rule: &'static str,
        /// Observed clearance [mm].
        clearance_mm: f64,
    },
    /// Canonical `fldt.catering.sim_replay.v2` codec or cryptographic digest verification failed.
    ReplayCodec {
        /// Diagnosis.
        detail: String,
    },
    /// Cooperative cancellation requested via [`CancelGate`].
    Cancelled,
}

impl KitchenHumanError {
    pub(crate) fn from_flow(err: KitchenFlowError) -> Self {
        match err {
            KitchenFlowError::InvalidSpec { field, detail } => Self::InvalidSpec { field, detail },
            KitchenFlowError::OemBrandLeak { field, token } => Self::OemBrandLeak { field, token },
            KitchenFlowError::PrivacyOrVideoBytesForbidden { field, token } => {
                Self::PrivacyOrVideoBytesForbidden { field, token }
            }
            KitchenFlowError::BroadPhase { detail } => Self::BroadPhase { detail },
            KitchenFlowError::ReplayCodec { detail } => Self::ReplayCodec { detail },
            KitchenFlowError::Cancelled => Self::Cancelled,
            KitchenFlowError::RawMarkupForbidden { token } => Self::ReplayCodec {
                detail: format!("forbidden raw markup token {token:?}"),
            },
            KitchenFlowError::InitialCollision {
                entity_a,
                entity_b,
                penetration_mm,
            } => Self::PenetrationInvariantViolated {
                tick: 0,
                pair: format!("{entity_a}<>{entity_b}"),
                penetration_mm,
            },
            KitchenFlowError::PenetrationInvariantViolated {
                tick,
                penetration_mm,
            } => Self::PenetrationInvariantViolated {
                tick,
                pair: "spatial_flow".to_string(),
                penetration_mm,
            },
            KitchenFlowError::Tropical(e) => Self::InvalidSpec {
                field: "tropical",
                detail: e.to_string(),
            },
        }
    }
}

impl fmt::Display for KitchenHumanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec { field, detail } => {
                write!(f, "kitchen human spec invalid at {field}: {detail}")
            }
            Self::OemBrandLeak { field, token } => write!(
                f,
                "Law V-L16 refusal: forbidden OEM brand token {token:?} in {field}"
            ),
            Self::PrivacyOrVideoBytesForbidden { field, token } => write!(
                f,
                "zero-PII/zero-bytes refusal: forbidden token {token:?} in {field}"
            ),
            Self::BroadPhase { detail } => write!(f, "broad-phase refusal: {detail}"),
            Self::PenetrationInvariantViolated {
                tick,
                pair,
                penetration_mm,
            } => write!(
                f,
                "zero-collision invariant violated at tick {tick} ({pair}): {penetration_mm:.3} mm >= 1.0 mm"
            ),
            Self::JointRomViolated {
                tick,
                actor_id,
                violations,
            } => write!(
                f,
                "joint ROM invariant violated at tick {tick} for {actor_id:?} ({violations} joints)"
            ),
            Self::SafetyKeepOutViolated {
                tick,
                rule,
                clearance_mm,
            } => write!(
                f,
                "safety keep-out {rule:?} violated at tick {tick} (clearance {clearance_mm:.2} mm)"
            ),
            Self::ReplayCodec { detail } => write!(f, "replay v2 codec refusal: {detail}"),
            Self::Cancelled => f.write_str("kitchen human simulation cancelled"),
        }
    }
}

impl std::error::Error for KitchenHumanError {}

/// Static commercial kitchen fixture collision hull (`fs.kitchen.scene3d.v1` compatible).
#[derive(Clone, Debug, PartialEq)]
pub struct HumanFixtureHull {
    /// Generic Law V-L16 clean fixture identifier.
    pub fixture_id: String,
    /// Generic archetype ID (`^(NSF|ARCH)-[A-Z0-9-]+$`).
    pub archetype_id: String,
    /// Functional station classification.
    pub station_kind: StationKind,
    /// Plan-view oriented bounding box [m].
    pub footprint: Obb2D,
    /// Total solid fixture height [m].
    pub height_m: f64,
}

/// Active thermal hazard keep-out zone (deep-fryer oil surface or open charbroiler/range flame).
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalKeepOutZone {
    /// Clean hazard zone identifier.
    pub zone_id: String,
    /// Horizontal center `(x, y)` [m].
    pub center: Vec2,
    /// Horizontal hazard radius [m].
    pub radius_m: f64,
    /// Vertical bottom elevation of hot oil/flame [m].
    pub z_min_m: f64,
    /// Vertical top elevation of hot oil/flame [m].
    pub z_max_m: f64,
    /// Mandatory forearm keep-out clearance [m] (`>= 0.120 m`).
    pub keep_out_m: f64,
}

/// Articulated appliance door specification synchronized 1-to-1 with `KM4.2` `StratifiedOpening`.
#[derive(Clone, Debug, PartialEq)]
pub struct HumanDoorSpec {
    /// Clean door identifier.
    pub door_id: String,
    /// Door classification (`OvenDoor`, `CombiDoor`, `WalkInDoor`, `ReachInDoor`).
    pub kind: DoorKind,
    /// Exact hinge & circular swing geometry.
    pub geometry: DoorGeometry,
    /// Initial opening fraction `u_0 in [0, 1]`.
    pub initial_u: f64,
    /// Handle height above finished floor [m].
    pub handle_z_m: f64,
    /// Bottom elevation of door leaf [m].
    pub z_min_m: f64,
    /// Top elevation of door leaf [m].
    pub z_max_m: f64,
}

/// Rolling `20.5" x 26"` speed rack specification with non-holonomic caster steering.
#[derive(Clone, Debug, PartialEq)]
pub struct HumanSpeedRackSpec {
    /// Clean rack identifier.
    pub rack_id: String,
    /// Initial plan-view center `(x, y)` [m].
    pub initial_center: Vec2,
    /// Initial heading angle [rad].
    pub initial_theta_rad: f64,
    /// Minimum caster turning radius [m] (`>= 0.35 m`).
    pub min_turn_radius_m: f64,
    /// Rack height [m].
    pub height_m: f64,
    /// Loaded sheet pan count (`0..=20`).
    pub pan_count: u32,
}

/// Exact culinary & locomotion action primitive coupled 1-to-1 to FrankenSim physics owners.
#[derive(Clone, Debug, PartialEq)]
pub enum StaffActionPrimitive {
    /// Walk collision-free to `(target_xy, target_yaw_rad)` with zero foot-skate & path gaze.
    WalkTo {
        /// Floor target `(x, y)` [m].
        target_xy: Vec2,
        /// Final facing yaw [rad].
        target_yaw_rad: f64,
    },
    /// Track appliance door handle along true circular hinge arc while emitting `KM4.2` `door_u(t)`.
    OpenCloseDoor {
        /// Target door identifier (must match a [`HumanDoorSpec`]).
        door_id: String,
        /// Target opening fraction `u in [0, 1]`.
        target_u: f64,
    },
    /// Left hand steadies skillet handle while right hand stirs/tosses inside pan rim (`KM2.2` `stir_rpm`).
    StirAndTossVessel {
        /// Station/appliance fixture ID.
        fixture_id: String,
        /// Vessel identifier (e.g. `"skillet_ss_12in"`).
        vessel_id: String,
        /// Pan center in world coordinates `(x, y, z)` [m].
        pan_center_xyz: Vec3,
        /// Left-hand skillet handle socket in world coordinates [m].
        handle_xyz: Vec3,
        /// Circular stir radius inside pan rim [m].
        stir_radius_m: f64,
        /// Target stirring speed [rpm] coupled 1-to-1 to `MultiphaseVesselComponent`.
        stir_rpm: f64,
        /// Vertical toss oscillation amplitude [m].
        toss_amplitude_m: f64,
    },
    /// Left hand steadies target pan handle while right hand tilts pitcher/bottle spout (`KM6.1b` `pour_u`).
    PourLiquid {
        /// Source bottle/pitcher identifier.
        source_vessel: String,
        /// Target pan/vessel identifier.
        target_vessel: String,
        /// Target pan center `(x, y, z)` [m].
        target_pan_xyz: Vec3,
        /// Left-hand steady handle socket [m].
        steady_handle_xyz: Vec3,
        /// Spout elevation above pan center [m].
        pour_height_m: f64,
        /// Target pour volume [mL].
        volume_ml: f64,
        /// Normalized `PourValve` opening signal `u in [0, 1]`.
        pour_u: f64,
    },
    /// Lower/lift fry basket to hook-rest socket while maintaining `>= 120 mm` forearm oil clearance (`KM1.1` `basket_z`).
    LowerLiftFryBasket {
        /// Fryer fixture ID.
        fryer_id: String,
        /// Basket handle horizontal center `(x, y)` [m].
        handle_xy: Vec2,
        /// Starting basket handle elevation [m].
        start_basket_z_m: f64,
        /// Target basket handle elevation [m] (oil submerge or hook-rest socket).
        target_basket_z_m: f64,
    },
    /// Coordinated chef knife `pinch_grip_R` + safe `claw_grip_L` (`>= 25 mm` behind blade) feeding `KM5.1` `slice_xi`.
    KnifeSliceAndChop {
        /// Prep station fixture ID.
        station_id: String,
        /// Cutting board cut-line center `(x, y, z)` [m].
        board_center_xyz: Vec3,
        /// Unit direction along the cut line in XY.
        cut_line_dir_xy: Vec2,
        /// Atkins slice-push ratio `xi` (`>= 0`, coupled 1-to-1 to `fs-solid::cutting`).
        slice_push_ratio_xi: f64,
        /// Chopping cadence [Hz].
        stroke_hz: f64,
        /// Food item horizontal width [m].
        food_width_m: f64,
    },
    /// Operate rotary slicer / grater / food-processor carriage driving `KM5.1` `slice_xi`.
    OperateSlicerGraterProcessor {
        /// Appliance fixture ID.
        fixture_id: String,
        /// Carriage center `(x, y, z)` [m].
        carriage_center_xyz: Vec3,
        /// Linear carriage travel amplitude [m].
        carriage_stroke_m: f64,
        /// Carriage travel speed [m/s].
        carriage_speed_m_s: f64,
        /// Coupled slice-push ratio `xi`.
        slice_xi: f64,
    },
    /// Symmetric two-handed carry for heavy vessels (`> 5 kg` stockpot / full hotel pan) with `Color::Estimated` torque.
    HeavyDualHandCarry {
        /// Vessel identifier (e.g. `"stockpot_24qt"`).
        vessel_id: String,
        /// Carried mass [kg].
        load_mass_kg: f64,
        /// Destination floor point `(x, y)` [m].
        target_xy: Vec2,
        /// Final facing yaw [rad].
        target_yaw_rad: f64,
        /// Dual-handle span [m].
        handle_span_m: f64,
    },
    /// Dual-hand lock on `20.5" x 26"` speed-rack rear uprights with non-holonomic caster steering.
    PushSteerSpeedRack {
        /// Rack identifier (must match a [`HumanSpeedRackSpec`]).
        rack_id: String,
        /// Destination rack center `(x, y)` [m].
        target_xy: Vec2,
        /// Target final rack heading [rad].
        target_yaw_rad: f64,
        /// Total pushed rolling load mass [kg].
        load_mass_kg: f64,
    },
    /// Leaning work over a griddle, fryer, or deep steam kettle keeping CoM inside bipedal support polygon.
    LeanWorkOverAppliance {
        /// Appliance fixture ID.
        fixture_id: String,
        /// Far work target `(x, y, z)` [m].
        target_xyz: Vec3,
        /// Optional utensil mass [kg].
        utensil_mass_kg: f64,
    },
}

impl StaffActionPrimitive {
    /// Clean canonical action label for `fldt.catering.sim_replay.v2`.
    #[must_use]
    pub const fn wire_label(&self) -> &'static str {
        match self {
            Self::WalkTo { .. } => "walk_to",
            Self::OpenCloseDoor { .. } => "open_close_door",
            Self::StirAndTossVessel { .. } => "stir_and_toss_vessel",
            Self::PourLiquid { .. } => "pour_liquid",
            Self::LowerLiftFryBasket { .. } => "lower_lift_fry_basket",
            Self::KnifeSliceAndChop { .. } => "knife_slice_and_chop",
            Self::OperateSlicerGraterProcessor { .. } => "operate_slicer_grater_processor",
            Self::HeavyDualHandCarry { .. } => "heavy_dual_hand_carry",
            Self::PushSteerSpeedRack { .. } => "push_steer_speed_rack",
            Self::LeanWorkOverAppliance { .. } => "lean_work_over_appliance",
        }
    }
}

/// Time-windowed action assigned to a kitchen staff member.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledStaffAction {
    /// Action step duration [s] (for manipulation primitives; locomotion completes on arrival or duration).
    pub duration_s: f64,
    /// Action primitive to execute.
    pub primitive: StaffActionPrimitive,
}

/// Kitchen staff member specification (strictly non-PII generic actor ID + anthropometric cohort).
#[derive(Clone, Debug, PartialEq)]
pub struct StaffMemberSpec {
    /// Generic non-PII actor identifier (e.g. `"chef_line_1"`).
    pub actor_id: String,
    /// Anthropometric cohort (`P05Female`, `P50Adult`, `P95Male`).
    pub preset: AnthropometricPreset,
    /// Initial floor position `(x, y)` [m].
    pub start_xy: Vec2,
    /// Initial facing yaw [rad].
    pub start_yaw_rad: f64,
    /// Maximum walking speed [m/s] (typically `0.9..=1.35 m/s`).
    pub max_walk_speed_m_s: f64,
    /// Ordered sequence of actions to execute.
    pub actions: Vec<ScheduledStaffAction>,
}

/// Complete commercial kitchen scene and staff schedule for [`simulate_kitchen_human`].
#[derive(Clone, Debug, PartialEq)]
pub struct HumanSimScene {
    /// Generic kitchen archetype ID (`^(NSF|ARCH)-[A-Z0-9-]+$`).
    pub archetype_id: String,
    /// Room interior width [m].
    pub room_width_m: f64,
    /// Room interior depth [m].
    pub room_depth_m: f64,
    /// Static fixture hulls.
    pub fixtures: Vec<HumanFixtureHull>,
    /// Articulated swinging/sliding appliance doors.
    pub doors: Vec<HumanDoorSpec>,
    /// Rolling `20.5" x 26"` speed racks.
    pub racks: Vec<HumanSpeedRackSpec>,
    /// Active thermal hazard keep-out zones (fryer oil vats & open flames).
    pub thermal_keep_outs: Vec<ThermalKeepOutZone>,
    /// Articulated kitchen staff members.
    pub staff: Vec<StaffMemberSpec>,
}

/// Fixed-step simulation configuration for [`simulate_kitchen_human`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HumanSimConfig {
    /// Fixed simulation timestep [s] (e.g. `0.05` = 20 Hz or `0.10` = 10 Hz).
    pub dt_s: f64,
    /// Maximum simulated wall-clock horizon [s].
    pub max_duration_s: f64,
}

impl Default for HumanSimConfig {
    fn default() -> Self {
        Self {
            dt_s: 0.05,
            max_duration_s: 30.0,
        }
    }
}

/// Timestamped bidirectional physics coupling sample emitted 1-to-1 for downstream owners.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsSignalSample {
    /// Simulation timestamp [ms].
    pub t_ms: u64,
    /// Owning fixture / equipment / vessel ID.
    pub fixture_id: String,
    /// Scalar physical value (`door_u`, `stir_rpm`, `pour_u`, `basket_z_m`, or `slice_xi`).
    pub value: f64,
}

/// Complete collection of 1-to-1 physics coupling signals emitted by human manipulation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhysicsSignalTraces {
    /// `KM4.2` `StratifiedOpening` door opening fraction `u(t) in [0, 1]`.
    pub door_u: Vec<PhysicsSignalSample>,
    /// `KM2.2` `MultiphaseVesselComponent` stirring speed `stir_rpm(t)` [rpm].
    pub stir_rpm: Vec<PhysicsSignalSample>,
    /// `KM6.1b` `PourValve` opening fraction `pour_u(t) in [0, 1]`.
    pub pour_u: Vec<PhysicsSignalSample>,
    /// `KM1.1` fry-basket handle elevation `basket_z(t)` [m].
    pub basket_z: Vec<PhysicsSignalSample>,
    /// `KM5.1` `fs-solid::cutting` Atkins slice-push ratio `slice_xi(t)`.
    pub slice_xi: Vec<PhysicsSignalSample>,
}

/// Run-level ergonomic proxy summary strictly tagged `Color::Estimated`.
#[derive(Clone, Debug, PartialEq)]
pub struct HumanErgonomicSummary {
    /// Peak estimated lumbar (`L5/S1`) flexion/carry torque [N·m].
    pub peak_lumbar_torque_nm: f64,
    /// Peak estimated shoulder torque [N·m].
    pub peak_shoulder_torque_nm: f64,
    /// Explicit evidence tag (`"Color::Estimated"`).
    pub evidence_color: &'static str,
    /// Explicit estimator ID.
    pub estimator_id: &'static str,
    /// Declared fractional model-form dispersion (`0.35`).
    pub estimator_dispersion: f64,
    /// Non-waivable no-claim disclaimer.
    pub no_claim: &'static str,
}

/// Full output of [`simulate_kitchen_human`].
#[derive(Clone, Debug, PartialEq)]
pub struct KitchenHumanOutcome {
    /// Structured v2 skeletal replay payload.
    pub replay_v2: SimReplayPayloadV2,
    /// Sealed canonical JSON wire artifact with trailing BLAKE3 + SHA-256 digests.
    pub artifact_v2: EncodedReplayArtifactV2,
    /// Exact 1-to-1 physics coupling signal traces (`door_u`, `stir_rpm`, `pour_u`, `basket_z`, `slice_xi`).
    pub physics_signals: PhysicsSignalTraces,
    /// Per-frame zero-collision clearance audit logs.
    pub clearance_logs: Vec<FrameClearanceAudit>,
    /// Run-level ergonomic proxy summary (`Color::Estimated`).
    pub ergonomic_summary: HumanErgonomicSummary,
    /// Total simulated ticks.
    pub total_ticks: u64,
    /// True if every scheduled staff action completed before `max_duration_s`.
    pub all_actions_completed: bool,
}

fn validate_scene_and_config(
    scene: &HumanSimScene,
    config: &HumanSimConfig,
) -> Result<(), KitchenHumanError> {
    if !is_valid_generic_archetype_id(&scene.archetype_id) {
        return Err(KitchenHumanError::InvalidSpec {
            field: "archetype_id",
            detail: format!(
                "{:?} must match ^(NSF|ARCH)-[A-Z0-9-]+$",
                scene.archetype_id
            ),
        });
    }
    validate_clean_wire_identifier("archetype_id", &scene.archetype_id)
        .map_err(KitchenHumanError::from_flow)?;

    if !scene.room_width_m.is_finite()
        || scene.room_width_m <= 0.5
        || !scene.room_depth_m.is_finite()
        || scene.room_depth_m <= 0.5
    {
        return Err(KitchenHumanError::InvalidSpec {
            field: "room_dimensions",
            detail: "room_width_m and room_depth_m must be finite and > 0.5 m".to_string(),
        });
    }
    if !config.dt_s.is_finite()
        || config.dt_s <= 0.005
        || config.dt_s > 0.5
        || !config.max_duration_s.is_finite()
        || config.max_duration_s <= 0.0
    {
        return Err(KitchenHumanError::InvalidSpec {
            field: "config",
            detail: "dt_s must be in (0.005, 0.5] and max_duration_s > 0".to_string(),
        });
    }
    let ticks = (config.max_duration_s / config.dt_s).ceil() as u64;
    if ticks == 0 || ticks > MAX_HUMAN_SIM_TICKS {
        return Err(KitchenHumanError::InvalidSpec {
            field: "max_duration_s",
            detail: format!("tick count {ticks} outside 1..={MAX_HUMAN_SIM_TICKS}"),
        });
    }
    if scene.staff.is_empty() {
        return Err(KitchenHumanError::InvalidSpec {
            field: "staff",
            detail: "at least one staff member is required".to_string(),
        });
    }

    for fx in &scene.fixtures {
        validate_clean_wire_identifier("fixture_id", &fx.fixture_id)
            .map_err(KitchenHumanError::from_flow)?;
        validate_clean_wire_identifier("fixture.archetype_id", &fx.archetype_id)
            .map_err(KitchenHumanError::from_flow)?;
        if !is_valid_generic_archetype_id(&fx.archetype_id) {
            return Err(KitchenHumanError::InvalidSpec {
                field: "fixture.archetype_id",
                detail: format!("{:?} invalid generic archetype ID", fx.archetype_id),
            });
        }
    }
    for d in &scene.doors {
        validate_clean_wire_identifier("door_id", &d.door_id)
            .map_err(KitchenHumanError::from_flow)?;
        if !(0.0..=1.0).contains(&d.initial_u) {
            return Err(KitchenHumanError::InvalidSpec {
                field: "door.initial_u",
                detail: "initial_u must lie in [0, 1]".to_string(),
            });
        }
    }
    for r in &scene.racks {
        validate_clean_wire_identifier("rack_id", &r.rack_id)
            .map_err(KitchenHumanError::from_flow)?;
        if !r.min_turn_radius_m.is_finite() || r.min_turn_radius_m < 0.25 {
            return Err(KitchenHumanError::InvalidSpec {
                field: "rack.min_turn_radius_m",
                detail: "min_turn_radius_m must be >= 0.25 m".to_string(),
            });
        }
    }
    for tz in &scene.thermal_keep_outs {
        validate_clean_wire_identifier("thermal_keep_out.zone_id", &tz.zone_id)
            .map_err(KitchenHumanError::from_flow)?;
        if tz.keep_out_m < MIN_FRYER_FOREARM_CLEARANCE_M - 1.0e-9 {
            return Err(KitchenHumanError::InvalidSpec {
                field: "thermal_keep_out.keep_out_m",
                detail: format!(
                    "thermal keep-out {} m below mandatory 0.120 m minimum",
                    tz.keep_out_m
                ),
            });
        }
    }
    for s in &scene.staff {
        validate_clean_wire_identifier("actor_id", &s.actor_id)
            .map_err(KitchenHumanError::from_flow)?;
        if !s.max_walk_speed_m_s.is_finite()
            || s.max_walk_speed_m_s <= 0.1
            || s.max_walk_speed_m_s > 2.5
        {
            return Err(KitchenHumanError::InvalidSpec {
                field: "staff.max_walk_speed_m_s",
                detail: "max_walk_speed_m_s must be in (0.1, 2.5] m/s".to_string(),
            });
        }
        for act in &s.actions {
            if !act.duration_s.is_finite() || act.duration_s <= 0.0 {
                return Err(KitchenHumanError::InvalidSpec {
                    field: "action.duration_s",
                    detail: "action duration must be positive and finite".to_string(),
                });
            }
            match &act.primitive {
                StaffActionPrimitive::OpenCloseDoor { door_id, .. } => {
                    validate_clean_wire_identifier("action.door_id", door_id)
                        .map_err(KitchenHumanError::from_flow)?;
                }
                StaffActionPrimitive::StirAndTossVessel {
                    fixture_id,
                    vessel_id,
                    ..
                } => {
                    validate_clean_wire_identifier("action.fixture_id", fixture_id)
                        .map_err(KitchenHumanError::from_flow)?;
                    validate_clean_wire_identifier("action.vessel_id", vessel_id)
                        .map_err(KitchenHumanError::from_flow)?;
                }
                StaffActionPrimitive::PourLiquid {
                    source_vessel,
                    target_vessel,
                    ..
                } => {
                    validate_clean_wire_identifier("action.source_vessel", source_vessel)
                        .map_err(KitchenHumanError::from_flow)?;
                    validate_clean_wire_identifier("action.target_vessel", target_vessel)
                        .map_err(KitchenHumanError::from_flow)?;
                }
                StaffActionPrimitive::LowerLiftFryBasket { fryer_id, .. } => {
                    validate_clean_wire_identifier("action.fryer_id", fryer_id)
                        .map_err(KitchenHumanError::from_flow)?;
                }
                StaffActionPrimitive::KnifeSliceAndChop { station_id, .. } => {
                    validate_clean_wire_identifier("action.station_id", station_id)
                        .map_err(KitchenHumanError::from_flow)?;
                }
                StaffActionPrimitive::OperateSlicerGraterProcessor { fixture_id, .. }
                | StaffActionPrimitive::LeanWorkOverAppliance { fixture_id, .. } => {
                    validate_clean_wire_identifier("action.fixture_id", fixture_id)
                        .map_err(KitchenHumanError::from_flow)?;
                }
                StaffActionPrimitive::HeavyDualHandCarry { vessel_id, .. } => {
                    validate_clean_wire_identifier("action.vessel_id", vessel_id)
                        .map_err(KitchenHumanError::from_flow)?;
                }
                StaffActionPrimitive::PushSteerSpeedRack { rack_id, .. } => {
                    validate_clean_wire_identifier("action.rack_id", rack_id)
                        .map_err(KitchenHumanError::from_flow)?;
                }
                StaffActionPrimitive::WalkTo { .. } => {}
            }
        }
    }
    Ok(())
}

struct StaffRuntimeState {
    pos: Vec2,
    prev_pos: Vec2,
    yaw: f64,
    profile: AnthropometricProfile,
    gait: BipedalGaitState,
    action_idx: usize,
    action_elapsed_s: f64,
    active_socket_name: String,
    active_object_id: String,
    pushed_rack_idx: Option<usize>,
}

/// Run the deterministic whole-body IK, two-handed tool-grasp manipulation, bidirectional
/// physics coupling, and hard zero-collision multi-cook simulation engine.
pub fn simulate_kitchen_human(
    scene: &HumanSimScene,
    config: &HumanSimConfig,
    cancel: Option<&CancelGate>,
) -> Result<KitchenHumanOutcome, KitchenHumanError> {
    validate_scene_and_config(scene, config)?;
    if let Some(gate) = cancel
        && gate.is_requested()
    {
        return Err(KitchenHumanError::Cancelled);
    }

    let limits = JointRomLimits::CANONICAL;
    let max_ticks = (config.max_duration_s / config.dt_s).ceil() as u64;
    let sim_dt_ms = (config.dt_s * 1000.0).round().max(1.0) as u64;

    let cook_ids: Vec<String> = scene.staff.iter().map(|s| s.actor_id.clone()).collect();
    let profiles: Vec<AnthropometricProfile> =
        scene.staff.iter().map(|s| s.preset.profile()).collect();

    let mut staff_rt: Vec<StaffRuntimeState> = scene
        .staff
        .iter()
        .zip(profiles.iter())
        .map(|(s, &prof)| StaffRuntimeState {
            pos: s.start_xy,
            prev_pos: s.start_xy,
            yaw: wrap_angle_rad(s.start_yaw_rad),
            profile: prof,
            gait: BipedalGaitState::at_rest(s.start_xy, s.start_yaw_rad, prof),
            action_idx: 0,
            action_elapsed_s: 0.0,
            active_socket_name: "none".to_string(),
            active_object_id: String::new(),
            pushed_rack_idx: None,
        })
        .collect();

    let mut doors: Vec<DynamicDoorState> = scene
        .doors
        .iter()
        .map(|d| DynamicDoorState {
            door_id: d.door_id.clone(),
            geometry: d.geometry,
            open_u: d.initial_u,
            prev_u: d.initial_u,
            z_min_m: d.z_min_m,
            z_max_m: d.z_max_m,
        })
        .collect();

    let mut racks: Vec<DynamicRackState> = scene
        .racks
        .iter()
        .map(|r| DynamicRackState {
            rack_id: r.rack_id.clone(),
            center: r.initial_center,
            prev_center: r.initial_center,
            theta_rad: wrap_angle_rad(r.initial_theta_rad),
            prev_theta_rad: wrap_angle_rad(r.initial_theta_rad),
            min_turn_radius_m: r.min_turn_radius_m,
            height_m: r.height_m,
            pan_count: r.pan_count,
        })
        .collect();

    let mut frames: Vec<ReplayFrameV2> = Vec::with_capacity(max_ticks as usize + 1);
    let mut socket_transitions: Vec<ReplaySocketTransitionV2> = Vec::new();
    let mut clearance_logs: Vec<FrameClearanceAudit> = Vec::with_capacity(max_ticks as usize + 1);
    let mut physics_signals = PhysicsSignalTraces::default();

    let mut worst_pen_mm = 0.0_f64;
    let mut min_clr_mm = f64::INFINITY;
    let mut min_fryer_clr_mm = f64::INFINITY;
    let mut min_blade_claw_clr_mm = f64::INFINITY;
    let mut rom_violation_count = 0u64;
    let mut max_foot_skate_mm = 0.0_f64;
    let mut max_stance_z_err_mm = 0.0_f64;
    let mut max_joint_omega = 0.0_f64;
    let mut com_ok_count = 0u64;
    let mut com_total_count = 0u64;
    let mut peak_lumbar_nm = 0.0_f64;
    let mut peak_shoulder_nm = 0.0_f64;

    let mut total_ticks = 0u64;
    let mut all_done = false;

    for tick in 0..max_ticks {
        if let Some(gate) = cancel
            && gate.is_requested()
        {
            return Err(KitchenHumanError::Cancelled);
        }

        let t_ms = tick * sim_dt_ms;
        total_ticks = tick + 1;

        for d in &mut doors {
            d.prev_u = d.open_u;
        }
        for r in &mut racks {
            r.prev_center = r.center;
            r.prev_theta_rad = r.theta_rad;
        }
        for st in &mut staff_rt {
            st.prev_pos = st.pos;
            st.pushed_rack_idx = None;
        }

        let mut frame_artics: Vec<ReplayEquipmentArticulationV2> = Vec::new();
        let mut frame_targets: Vec<WholeBodyTargets> = Vec::with_capacity(scene.staff.len());
        let mut held_obbs: Vec<Option<HeldObjectObb3D>> = vec![None; scene.staff.len()];

        // Snapshot positions for symmetric multi-cook collision checks
        let mut cook_pos_snap: Vec<(usize, Vec2, Vec2, f64)> = staff_rt
            .iter()
            .enumerate()
            .map(|(idx, st)| (idx, st.prev_pos, st.pos, cook_nav_radius_m(st.profile)))
            .collect();

        for idx in 0..scene.staff.len() {
            let spec = &scene.staff[idx];
            let prof = staff_rt[idx].profile;

            let mut speed_m_s = 0.0_f64;
            let mut torso_tuck_rad = 0.0_f64;
            let mut left_hand_t: Option<Vec3> = None;
            let mut right_hand_t: Option<Vec3> = None;
            let mut gaze_t = cook_local_to_world(
                staff_rt[idx].pos,
                staff_rt[idx].yaw,
                Vec3::new(0.0, 1.25, prof.eye_height_m - 0.10),
            );
            let mut carried_mass_kg = 0.0_f64;
            let mut socket_kind = HeldSocketKind::None;
            let mut action_label = "idle".to_string();
            let mut blade_guard: Option<(Vec3, Vec3)> = None;
            let mut obj_id_now = String::new();

            if let Some(sched) = spec.actions.get(staff_rt[idx].action_idx) {
                action_label = sched.primitive.wire_label().to_string();
                let frac = ((staff_rt[idx].action_elapsed_s + config.dt_s) / sched.duration_s)
                    .clamp(0.0, 1.0);
                let mut completed_now = false;

                match &sched.primitive {
                    StaffActionPrimitive::WalkTo {
                        target_xy,
                        target_yaw_rad,
                    } => {
                        let (next_pos, move_yaw, spd, tuck) = step_zero_collision_locomotion(
                            idx,
                            staff_rt[idx].pos,
                            staff_rt[idx].yaw,
                            *target_xy,
                            spec.max_walk_speed_m_s,
                            config.dt_s,
                            prof,
                            scene.room_width_m,
                            scene.room_depth_m,
                            &scene.fixtures,
                            &doors,
                            &racks,
                            None,
                            &cook_pos_snap,
                        );
                        staff_rt[idx].pos = next_pos;
                        cook_pos_snap[idx].2 = next_pos;
                        speed_m_s = spd;
                        torso_tuck_rad = tuck;
                        if next_pos.distance_to(*target_xy) <= 0.05 {
                            staff_rt[idx].yaw = wrap_angle_rad(ik::step_yaw_bounded(
                                staff_rt[idx].yaw,
                                *target_yaw_rad,
                                3.0,
                                config.dt_s,
                            ));
                            completed_now = true;
                        } else if spd > 0.02 {
                            staff_rt[idx].yaw = wrap_angle_rad(ik::step_yaw_bounded(
                                staff_rt[idx].yaw,
                                move_yaw,
                                4.0,
                                config.dt_s,
                            ));
                        }
                        gaze_t = Vec3::new(target_xy.x, target_xy.y, prof.eye_height_m - 0.15);
                    }
                    StaffActionPrimitive::OpenCloseDoor { door_id, target_u } => {
                        if let Some((d_idx, d_spec)) = scene
                            .doors
                            .iter()
                            .enumerate()
                            .find(|(_, d)| d.door_id == *door_id)
                        {
                            let cur_u = doors[d_idx].open_u;
                            let step_u = (*target_u - cur_u).clamp(
                                -config.dt_s / sched.duration_s.max(0.1),
                                config.dt_s / sched.duration_s.max(0.1),
                            );
                            // Smooth proportional ramp toward target_u over duration_s
                            let next_u = if (cur_u - *target_u).abs() <= step_u.abs() + 1.0e-6 {
                                *target_u
                            } else {
                                (cur_u
                                    + (*target_u - cur_u)
                                        * (config.dt_s
                                            / (sched.duration_s - staff_rt[idx].action_elapsed_s)
                                                .max(config.dt_s)))
                                .clamp(0.0, 1.0)
                            };
                            // Verify swinging the door to next_u does not collide with any cook or speed rack!
                            let cand_obb = doors[d_idx].geometry.panel_obb_at(next_u);
                            let mut door_blocked = false;
                            for &(c_i, _, c_p, c_r) in &cook_pos_snap {
                                if crate::kitchen_flow::geometry::circle_vs_obb_penetration(
                                    c_p, c_r, cand_obb,
                                ) > 0.000_5
                                {
                                    door_blocked = true;
                                    break;
                                }
                                let _ = c_i;
                            }
                            if !door_blocked {
                                for r in &racks {
                                    if crate::kitchen_flow::geometry::obb_vs_obb_penetration(
                                        r.obb(),
                                        cand_obb,
                                    ) > 0.000_5
                                    {
                                        door_blocked = true;
                                        break;
                                    }
                                }
                            }
                            if !door_blocked {
                                doors[d_idx].open_u = next_u;
                            }
                            let realized_u = doors[d_idx].open_u;
                            // Exact door handle position along true circular hinge arc!
                            let theta = doors[d_idx].geometry.angle_at(realized_u);
                            let handle_r = 0.88 * doors[d_idx].geometry.leaf_width_m;
                            let handle_xy = doors[d_idx]
                                .geometry
                                .hinge
                                .add(Vec2::unit_from_angle(theta).scale(handle_r));
                            let handle_xyz = Vec3::new(handle_xy.x, handle_xy.y, d_spec.handle_z_m);
                            right_hand_t = Some(handle_xyz);
                            gaze_t = handle_xyz;
                            socket_kind = HeldSocketKind::GripRight;
                            obj_id_now = door_id.clone();

                            // Face door handle smoothly
                            let to_h = handle_xy.sub(staff_rt[idx].pos);
                            if to_h.norm() > 0.05 {
                                let desired_yaw = det::atan2(to_h.y, to_h.x);
                                staff_rt[idx].yaw = wrap_angle_rad(ik::step_yaw_bounded(
                                    staff_rt[idx].yaw,
                                    desired_yaw,
                                    3.0,
                                    config.dt_s,
                                ));
                            }

                            physics_signals.door_u.push(PhysicsSignalSample {
                                t_ms,
                                fixture_id: door_id.clone(),
                                value: realized_u,
                            });
                            frame_artics.push(ReplayEquipmentArticulationV2 {
                                fixture_id: door_id.clone(),
                                signal_kind: "door_u".to_string(),
                                value: realized_u,
                            });
                            if frac >= 1.0 - 1.0e-6 && (realized_u - *target_u).abs() <= 0.02 {
                                completed_now = true;
                            }
                        } else {
                            return Err(KitchenHumanError::InvalidSpec {
                                field: "OpenCloseDoor.door_id",
                                detail: format!("unknown door_id {door_id:?}"),
                            });
                        }
                    }
                    StaffActionPrimitive::StirAndTossVessel {
                        fixture_id,
                        vessel_id,
                        pan_center_xyz,
                        handle_xyz,
                        stir_radius_m,
                        stir_rpm,
                        toss_amplitude_m,
                    } => {
                        let omega = (*stir_rpm / 60.0) * 2.0 * core::f64::consts::PI;
                        let phi = omega * staff_rt[idx].action_elapsed_s;
                        let (sp, cp) = det::sin_cos(phi);
                        let r_eff = stir_radius_m.clamp(0.02, 0.14);
                        // Left hand steadies skillet handle; right hand orbits whisk/spatula inside rim!
                        left_hand_t = Some(*handle_xyz);
                        right_hand_t = Some(Vec3::new(
                            pan_center_xyz.x + r_eff * cp,
                            pan_center_xyz.y + r_eff * sp,
                            pan_center_xyz.z + 0.06 + toss_amplitude_m.abs() * sp.abs(),
                        ));
                        gaze_t = *pan_center_xyz;
                        socket_kind = HeldSocketKind::SkilletStabilizeAndWork;
                        obj_id_now = vessel_id.clone();

                        let to_pan = Vec2::new(
                            pan_center_xyz.x - staff_rt[idx].pos.x,
                            pan_center_xyz.y - staff_rt[idx].pos.y,
                        );
                        if to_pan.norm() > 0.05 {
                            staff_rt[idx].yaw = wrap_angle_rad(ik::step_yaw_bounded(
                                staff_rt[idx].yaw,
                                det::atan2(to_pan.y, to_pan.x),
                                3.0,
                                config.dt_s,
                            ));
                        }

                        physics_signals.stir_rpm.push(PhysicsSignalSample {
                            t_ms,
                            fixture_id: fixture_id.clone(),
                            value: *stir_rpm,
                        });
                        frame_artics.push(ReplayEquipmentArticulationV2 {
                            fixture_id: fixture_id.clone(),
                            signal_kind: "stir_rpm".to_string(),
                            value: *stir_rpm,
                        });
                        if frac >= 1.0 - 1.0e-6 {
                            completed_now = true;
                        }
                    }
                    StaffActionPrimitive::PourLiquid {
                        source_vessel,
                        target_vessel,
                        target_pan_xyz,
                        steady_handle_xyz,
                        pour_height_m,
                        volume_ml: _,
                        pour_u,
                    } => {
                        let u_clamped = pour_u.clamp(0.0, 1.0);
                        // Smooth trapezoidal valve opening over action duration (peaks at exact pour_u)
                        let env = if frac < 0.15 {
                            frac / 0.15
                        } else if frac > 0.85 {
                            (1.0 - frac) / 0.15
                        } else {
                            1.0
                        };
                        let realized_pour_u = u_clamped * env.clamp(0.0, 1.0);
                        // Left hand steadies target pan handle; right hand tilts pitcher/bottle spout above pan!
                        left_hand_t = Some(*steady_handle_xyz);
                        right_hand_t = Some(Vec3::new(
                            target_pan_xyz.x + 0.05,
                            target_pan_xyz.y,
                            target_pan_xyz.z + pour_height_m.clamp(0.10, 0.35),
                        ));
                        gaze_t = *target_pan_xyz;
                        socket_kind = HeldSocketKind::SkilletStabilizeAndWork;
                        obj_id_now = format!("{source_vessel}->{target_vessel}");

                        physics_signals.pour_u.push(PhysicsSignalSample {
                            t_ms,
                            fixture_id: target_vessel.clone(),
                            value: realized_pour_u,
                        });
                        frame_artics.push(ReplayEquipmentArticulationV2 {
                            fixture_id: target_vessel.clone(),
                            signal_kind: "pour_u".to_string(),
                            value: realized_pour_u,
                        });
                        if frac >= 1.0 - 1.0e-6 {
                            completed_now = true;
                        }
                    }
                    StaffActionPrimitive::LowerLiftFryBasket {
                        fryer_id,
                        handle_xy,
                        start_basket_z_m,
                        target_basket_z_m,
                    } => {
                        let z_now =
                            *start_basket_z_m + frac * (*target_basket_z_m - *start_basket_z_m);
                        let h_xyz = Vec3::new(handle_xy.x, handle_xy.y, z_now);
                        right_hand_t = Some(h_xyz);
                        gaze_t = h_xyz;
                        socket_kind = HeldSocketKind::GripRight;
                        obj_id_now = format!("{fryer_id}_basket");

                        physics_signals.basket_z.push(PhysicsSignalSample {
                            t_ms,
                            fixture_id: fryer_id.clone(),
                            value: z_now,
                        });
                        frame_artics.push(ReplayEquipmentArticulationV2 {
                            fixture_id: fryer_id.clone(),
                            signal_kind: "basket_z".to_string(),
                            value: z_now,
                        });
                        if frac >= 1.0 - 1.0e-6 {
                            completed_now = true;
                        }
                    }
                    StaffActionPrimitive::KnifeSliceAndChop {
                        station_id,
                        board_center_xyz,
                        cut_line_dir_xy,
                        slice_push_ratio_xi,
                        stroke_hz,
                        food_width_m,
                    } => {
                        let dir2 = cut_line_dir_xy.normalized().unwrap_or(Vec2::new(0.0, 1.0));
                        // Normal pointing toward left-hand claw grip side (`+90 deg` CCW from cut line)
                        let left_normal2 = dir2.perp_ccw();
                        let blade_normal = Vec3::new(left_normal2.x, left_normal2.y, 0.0);

                        let phase_rad = 2.0
                            * core::f64::consts::PI
                            * (*stroke_hz)
                            * staff_rt[idx].action_elapsed_s;
                        let (sp, cp) = det::sin_cos(phase_rad);
                        // Knife push/slice motion encodes exact Atkins slice-push ratio xi
                        let push_amp = 0.030;
                        let slice_amp = (push_amp * slice_push_ratio_xi.abs()).clamp(0.0, 0.085);
                        let blade_pt = Vec3::new(
                            board_center_xyz.x + dir2.x * slice_amp * cp,
                            board_center_xyz.y + dir2.y * slice_amp * cp,
                            board_center_xyz.z + 0.035 + push_amp * (0.5 * (1.0 + sp)),
                        );
                        // Safe claw_grip_L strictly >= 32 mm (>= 25 mm hard floor) behind blade plane!
                        let safe_claw_off =
                            (0.5 * food_width_m).clamp(MIN_CLAW_BLADE_OFFSET_M + 0.008, 0.065);
                        let claw_pt = Vec3::new(
                            board_center_xyz.x + left_normal2.x * safe_claw_off,
                            board_center_xyz.y + left_normal2.y * safe_claw_off,
                            board_center_xyz.z + 0.030,
                        );
                        right_hand_t = Some(blade_pt);
                        left_hand_t = Some(claw_pt);
                        blade_guard = Some((blade_pt, blade_normal));
                        gaze_t = *board_center_xyz;
                        socket_kind = HeldSocketKind::KnifePinchAndClaw;
                        obj_id_now = "chef_knife_8in".to_string();

                        physics_signals.slice_xi.push(PhysicsSignalSample {
                            t_ms,
                            fixture_id: station_id.clone(),
                            value: *slice_push_ratio_xi,
                        });
                        frame_artics.push(ReplayEquipmentArticulationV2 {
                            fixture_id: station_id.clone(),
                            signal_kind: "slice_xi".to_string(),
                            value: *slice_push_ratio_xi,
                        });
                        if frac >= 1.0 - 1.0e-6 {
                            completed_now = true;
                        }
                    }
                    StaffActionPrimitive::OperateSlicerGraterProcessor {
                        fixture_id,
                        carriage_center_xyz,
                        carriage_stroke_m,
                        carriage_speed_m_s,
                        slice_xi,
                    } => {
                        let stroke = carriage_stroke_m.clamp(0.05, 0.35);
                        let freq_hz = (*carriage_speed_m_s / (2.0 * stroke)).clamp(0.2, 3.0);
                        let s = det::sin(
                            2.0 * core::f64::consts::PI * freq_hz * staff_rt[idx].action_elapsed_s,
                        );
                        let hand_pt = Vec3::new(
                            carriage_center_xyz.x + 0.5 * stroke * s,
                            carriage_center_xyz.y,
                            carriage_center_xyz.z + 0.04,
                        );
                        right_hand_t = Some(hand_pt);
                        gaze_t = *carriage_center_xyz;
                        socket_kind = HeldSocketKind::GripRight;
                        obj_id_now = format!("{fixture_id}_carriage");

                        physics_signals.slice_xi.push(PhysicsSignalSample {
                            t_ms,
                            fixture_id: fixture_id.clone(),
                            value: *slice_xi,
                        });
                        frame_artics.push(ReplayEquipmentArticulationV2 {
                            fixture_id: fixture_id.clone(),
                            signal_kind: "slice_xi".to_string(),
                            value: *slice_xi,
                        });
                        if frac >= 1.0 - 1.0e-6 {
                            completed_now = true;
                        }
                    }
                    StaffActionPrimitive::HeavyDualHandCarry {
                        vessel_id,
                        load_mass_kg,
                        target_xy,
                        target_yaw_rad,
                        handle_span_m,
                    } => {
                        carried_mass_kg = *load_mass_kg;
                        // Heavy-load walking speed naturally moderated by mass
                        let carry_speed = (spec.max_walk_speed_m_s * 0.78).max(0.45);
                        let (next_pos, move_yaw, spd, tuck) = step_zero_collision_locomotion(
                            idx,
                            staff_rt[idx].pos,
                            staff_rt[idx].yaw,
                            *target_xy,
                            carry_speed,
                            config.dt_s,
                            prof,
                            scene.room_width_m,
                            scene.room_depth_m,
                            &scene.fixtures,
                            &doors,
                            &racks,
                            None,
                            &cook_pos_snap,
                        );
                        staff_rt[idx].pos = next_pos;
                        cook_pos_snap[idx].2 = next_pos;
                        speed_m_s = spd;
                        torso_tuck_rad = tuck;
                        if next_pos.distance_to(*target_xy) <= 0.06 {
                            staff_rt[idx].yaw = wrap_angle_rad(ik::step_yaw_bounded(
                                staff_rt[idx].yaw,
                                *target_yaw_rad,
                                2.5,
                                config.dt_s,
                            ));
                            completed_now = true;
                        } else if spd > 0.02 {
                            staff_rt[idx].yaw = wrap_angle_rad(ik::step_yaw_bounded(
                                staff_rt[idx].yaw,
                                move_yaw,
                                3.0,
                                config.dt_s,
                            ));
                        }

                        // Symmetric dual-handle grasp close to chest
                        let half_s = (0.5 * handle_span_m).clamp(0.12, 0.28);
                        let carry_y = 0.5 * prof.chest_depth_m + 0.18;
                        let carry_z = prof.elbow_height_m - 0.04;
                        left_hand_t = Some(cook_local_to_world(
                            staff_rt[idx].pos,
                            staff_rt[idx].yaw,
                            Vec3::new(-half_s, carry_y, carry_z),
                        ));
                        right_hand_t = Some(cook_local_to_world(
                            staff_rt[idx].pos,
                            staff_rt[idx].yaw,
                            Vec3::new(half_s, carry_y, carry_z),
                        ));
                        gaze_t = Vec3::new(target_xy.x, target_xy.y, prof.eye_height_m - 0.20);
                        socket_kind = HeldSocketKind::DualHandCarry;
                        obj_id_now = vessel_id.clone();

                        let obj_center = cook_local_to_world(
                            staff_rt[idx].pos,
                            staff_rt[idx].yaw,
                            Vec3::new(0.0, carry_y, carry_z),
                        );
                        held_obbs[idx] = Some(HeldObjectObb3D {
                            object_id: vessel_id.clone(),
                            obb_xy: Obb2D::new(
                                Vec2::new(obj_center.x, obj_center.y),
                                0.14,
                                half_s,
                                staff_rt[idx].yaw,
                            ),
                            z_min_m: carry_z - 0.12,
                            z_max_m: carry_z + 0.14,
                        });
                    }
                    StaffActionPrimitive::PushSteerSpeedRack {
                        rack_id,
                        target_xy,
                        target_yaw_rad,
                        load_mass_kg,
                    } => {
                        if let Some(r_idx) = racks.iter().position(|r| r.rack_id == *rack_id) {
                            staff_rt[idx].pushed_rack_idx = Some(r_idx);
                            carried_mass_kg = (*load_mass_kg * 0.18).min(20.0); // rolling push-force equivalent mass

                            // Non-holonomic caster steering: max yaw change <= ds / R_min
                            let to_target = target_xy.sub(racks[r_idx].center);
                            let dist = to_target.norm();
                            let push_speed = (spec.max_walk_speed_m_s * 0.72).min(0.85);
                            let ds = (push_speed * config.dt_s).min(dist);

                            if dist > 0.05 {
                                let desired_heading = det::atan2(to_target.y, to_target.x);
                                let max_dtheta = ds / racks[r_idx].min_turn_radius_m.max(0.35);
                                let dtheta =
                                    shortest_angle_delta(racks[r_idx].theta_rad, desired_heading)
                                        .clamp(-max_dtheta, max_dtheta);
                                let next_theta = wrap_angle_rad(racks[r_idx].theta_rad + dtheta);
                                let next_center = racks[r_idx]
                                    .center
                                    .add(Vec2::unit_from_angle(next_theta).scale(ds));
                                let cand_rack_obb = Obb2D::new(
                                    next_center,
                                    0.5 * SPEED_RACK_LENGTH_M,
                                    0.5 * crate::kitchen_flow::geometry::SPEED_RACK_WIDTH_M,
                                    next_theta,
                                );
                                // Compute coupled pusher position cleanly behind rear uprights
                                let rear_offset =
                                    0.5 * SPEED_RACK_LENGTH_M + cook_nav_radius_m(prof) + 0.08;
                                let next_cook_pos = next_center
                                    .sub(Vec2::unit_from_angle(next_theta).scale(rear_offset));

                                let prev_rack_obb = racks[r_idx].obb();
                                let pad = collision::CANDIDATE_SAFETY_MARGIN_M;
                                let prev_rack_padded = Obb2D::new(
                                    prev_rack_obb.center,
                                    prev_rack_obb.half_length_m + pad,
                                    prev_rack_obb.half_width_m + pad,
                                    prev_rack_obb.theta_rad,
                                );
                                let cand_rack_padded = Obb2D::new(
                                    cand_rack_obb.center,
                                    cand_rack_obb.half_length_m + pad,
                                    cand_rack_obb.half_width_m + pad,
                                    cand_rack_obb.theta_rad,
                                );

                                let rack_pen = collision::candidate_rack_move_penetration_m(
                                    r_idx,
                                    prev_rack_padded,
                                    cand_rack_padded,
                                    Some(idx),
                                    scene.room_width_m,
                                    scene.room_depth_m,
                                    &scene.fixtures,
                                    &doors,
                                    &racks,
                                    &cook_pos_snap,
                                );
                                let cook_pen = collision::candidate_cook_move_penetration_m(
                                    idx,
                                    staff_rt[idx].pos,
                                    next_cook_pos,
                                    cook_nav_radius_m(prof) + pad,
                                    scene.room_width_m,
                                    scene.room_depth_m,
                                    &scene.fixtures,
                                    &doors,
                                    &racks,
                                    Some(r_idx),
                                    &cook_pos_snap,
                                );
                                if rack_pen <= 0.0 && cook_pen <= 0.0 {
                                    racks[r_idx].center = next_center;
                                    racks[r_idx].theta_rad = next_theta;
                                    staff_rt[idx].pos = next_cook_pos;
                                    staff_rt[idx].yaw = next_theta;
                                    cook_pos_snap[idx].2 = next_cook_pos;
                                    speed_m_s = ds / config.dt_s;
                                }
                            } else {
                                staff_rt[idx].yaw = wrap_angle_rad(ik::step_yaw_bounded(
                                    staff_rt[idx].yaw,
                                    *target_yaw_rad,
                                    2.0,
                                    config.dt_s,
                                ));
                                completed_now = true;
                            }

                            // Lock BOTH hands symmetrically onto rear upright push-bar sockets!
                            let (l_sock, r_sock) =
                                racks[r_idx].push_bar_sockets(prof.elbow_height_m + 0.04);
                            left_hand_t = Some(l_sock);
                            right_hand_t = Some(r_sock);
                            gaze_t = Vec3::new(target_xy.x, target_xy.y, prof.eye_height_m - 0.15);
                            socket_kind = HeldSocketKind::SpeedRackUprights;
                            obj_id_now = rack_id.clone();
                        } else {
                            return Err(KitchenHumanError::InvalidSpec {
                                field: "PushSteerSpeedRack.rack_id",
                                detail: format!("unknown rack_id {rack_id:?}"),
                            });
                        }
                    }
                    StaffActionPrimitive::LeanWorkOverAppliance {
                        fixture_id,
                        target_xyz,
                        utensil_mass_kg,
                    } => {
                        carried_mass_kg = *utensil_mass_kg;
                        right_hand_t = Some(*target_xyz);
                        gaze_t = *target_xyz;
                        socket_kind = HeldSocketKind::GripRight;
                        obj_id_now = format!("{fixture_id}_utensil");
                        let to_t = Vec2::new(
                            target_xyz.x - staff_rt[idx].pos.x,
                            target_xyz.y - staff_rt[idx].pos.y,
                        );
                        if to_t.norm() > 0.05 {
                            staff_rt[idx].yaw = wrap_angle_rad(ik::step_yaw_bounded(
                                staff_rt[idx].yaw,
                                det::atan2(to_t.y, to_t.x),
                                3.0,
                                config.dt_s,
                            ));
                        }
                        if frac >= 1.0 - 1.0e-6 {
                            completed_now = true;
                        }
                    }
                }

                staff_rt[idx].action_elapsed_s += config.dt_s;
                if completed_now {
                    staff_rt[idx].action_idx += 1;
                    staff_rt[idx].action_elapsed_s = 0.0;
                }
            }

            // Record socket attachment/detachment transitions deterministically
            let new_sock_name = socket_kind.wire_name().to_string();
            if new_sock_name != staff_rt[idx].active_socket_name {
                let transitioned_obj = if !obj_id_now.is_empty() {
                    obj_id_now.clone()
                } else if !staff_rt[idx].active_object_id.is_empty() {
                    staff_rt[idx].active_object_id.clone()
                } else {
                    "hand_tool".to_string()
                };
                socket_transitions.push(ReplaySocketTransitionV2 {
                    t_ms,
                    actor_id: spec.actor_id.clone(),
                    object_id: transitioned_obj,
                    from_socket: staff_rt[idx].active_socket_name.clone(),
                    to_socket: new_sock_name.clone(),
                });
                staff_rt[idx].active_socket_name = new_sock_name;
                staff_rt[idx].active_object_id = obj_id_now;
            }

            frame_targets.push(WholeBodyTargets {
                root_xy: staff_rt[idx].pos,
                root_yaw_rad: staff_rt[idx].yaw,
                speed_m_s,
                torso_yaw_bias_rad: torso_tuck_rad,
                left_hand_target: left_hand_t,
                right_hand_target: right_hand_t,
                gaze_target: gaze_t,
                carried_mass_kg,
                socket_kind,
                action_label,
                knife_blade_guard: blade_guard,
            });
        }

        // Solve whole-body IK for every cook & audit ROM, foot-skate, CoM, thermal/blade safety
        let mut frame_poses: Vec<SkeletonPose> = Vec::with_capacity(scene.staff.len());
        let prev_positions: Vec<Vec2> = staff_rt.iter().map(|s| s.prev_pos).collect();
        let pushed_racks: Vec<Option<usize>> = staff_rt.iter().map(|s| s.pushed_rack_idx).collect();

        for idx in 0..scene.staff.len() {
            let prof = staff_rt[idx].profile;
            let pose = solve_whole_body_pose(
                prof,
                &limits,
                &frame_targets[idx],
                &scene.thermal_keep_outs,
                &mut staff_rt[idx].gait,
                config.dt_s,
            );
            if pose.rom_violations > 0 {
                rom_violation_count += pose.rom_violations as u64;
                return Err(KitchenHumanError::JointRomViolated {
                    tick,
                    actor_id: cook_ids[idx].clone(),
                    violations: pose.rom_violations,
                });
            }
            if pose.min_fryer_forearm_clearance_m.is_finite() {
                let clr_mm = pose.min_fryer_forearm_clearance_m * 1000.0;
                if clr_mm < min_fryer_clr_mm {
                    min_fryer_clr_mm = clr_mm;
                }
                if pose.min_fryer_forearm_clearance_m < MIN_FRYER_FOREARM_CLEARANCE_M - 1.0e-4 {
                    return Err(KitchenHumanError::SafetyKeepOutViolated {
                        tick,
                        rule: "fryer_oil_flame_forearm_120mm",
                        clearance_mm: clr_mm,
                    });
                }
            }
            if pose.min_blade_claw_clearance_m.is_finite() {
                let clr_mm = pose.min_blade_claw_clearance_m * 1000.0;
                if clr_mm < min_blade_claw_clr_mm {
                    min_blade_claw_clr_mm = clr_mm;
                }
                if pose.min_blade_claw_clearance_m < MIN_CLAW_BLADE_OFFSET_M - 1.0e-4 {
                    return Err(KitchenHumanError::SafetyKeepOutViolated {
                        tick,
                        rule: "knife_claw_grip_25mm",
                        clearance_mm: clr_mm,
                    });
                }
            }

            let skate_mm = pose.stance_foot_skate_m * 1000.0;
            if skate_mm > max_foot_skate_mm {
                max_foot_skate_mm = skate_mm;
            }
            let z_err_mm = pose.stance_foot_z_err_m * 1000.0;
            if z_err_mm > max_stance_z_err_mm {
                max_stance_z_err_mm = z_err_mm;
            }
            if pose.max_joint_omega_rad_s > max_joint_omega {
                max_joint_omega = pose.max_joint_omega_rad_s;
            }
            com_total_count += 1;
            if pose.com_inside_support {
                com_ok_count += 1;
            }
            if pose.lumbar_torque_nm > peak_lumbar_nm {
                peak_lumbar_nm = pose.lumbar_torque_nm;
            }
            if pose.shoulder_torque_nm > peak_shoulder_nm {
                peak_shoulder_nm = pose.shoulder_torque_nm;
            }
            frame_poses.push(pose);
        }

        // Hard Zero-Collision Audit via `fs-contact` broad-phase + exact 3D multi-capsule checks
        let clr_audit = audit_multi_cook_frame_clearance(
            tick,
            scene.room_width_m,
            scene.room_depth_m,
            &cook_ids,
            &prev_positions,
            &frame_poses,
            &profiles,
            &held_obbs,
            &pushed_racks,
            &scene.fixtures,
            &doors,
            &racks,
        )?;
        if clr_audit.max_penetration_mm > worst_pen_mm {
            worst_pen_mm = clr_audit.max_penetration_mm;
        }
        if clr_audit.min_clearance_mm < min_clr_mm {
            min_clr_mm = clr_audit.min_clearance_mm;
        }
        clearance_logs.push(clr_audit);

        // Build v1-compatible + v2 skeletal replay frame
        let actors_v1: Vec<ReplayActorSample> = scene
            .staff
            .iter()
            .enumerate()
            .map(|(i, s)| ReplayActorSample {
                actor_id: s.actor_id.clone(),
                x_mm: (frame_poses[i].root_pos.x * 1000.0).round() as i32,
                y_mm: (frame_poses[i].root_pos.y * 1000.0).round() as i32,
                theta_mrad: (frame_poses[i].root_yaw_rad * 1000.0).round() as i32,
                active_task_id: frame_targets[i].action_label.clone(),
                carrying_kg_x10: (frame_targets[i].carried_mass_kg * 10.0).round() as i64,
                lumbar_torque_nm_x10: (frame_poses[i].lumbar_torque_nm * 10.0).round() as i64,
                yielding: frame_targets[i].torso_yaw_bias_rad.abs() > 1.0e-3,
            })
            .collect();

        let doors_v1: Vec<ReplayDoorSample> = scene
            .doors
            .iter()
            .enumerate()
            .map(|(i, ds)| ReplayDoorSample {
                door_id: ds.door_id.clone(),
                kind: ds.kind.wire_name().to_string(),
                u_milli: (doors[i].open_u.clamp(0.0, 1.0) * 1000.0).round() as u16,
                angle_mrad: (doors[i].geometry.angle_at(doors[i].open_u) * 1000.0).round() as i32,
                infiltration_w: 0,
            })
            .collect();

        let racks_v1: Vec<ReplayRackSample> = racks
            .iter()
            .map(|r| ReplayRackSample {
                rack_id: r.rack_id.clone(),
                x_mm: (r.center.x * 1000.0).round() as i32,
                y_mm: (r.center.y * 1000.0).round() as i32,
                theta_mrad: (r.theta_rad * 1000.0).round() as i32,
                pan_count: u16::try_from(r.pan_count).unwrap_or(u16::MAX),
            })
            .collect();

        let thermal_zones_v1: Vec<ReplayThermalZoneSample> = scene
            .doors
            .iter()
            .map(|ds| ReplayThermalZoneSample {
                zone_id: ds.door_id.clone(),
                temp_deci_c: 220,
                band: "nominal".to_string(),
            })
            .collect();

        let staff_poses_v2: Vec<ReplayStaffPoseV2> = scene
            .staff
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let p = &frame_poses[i];
                let mut quats_s3 = [SmallestThreeQuatI16 {
                    largest_index: 0,
                    components: [0, 0, 0],
                }; SKELETON_BONE_COUNT];
                for b in 0..SKELETON_BONE_COUNT {
                    quats_s3[b] = SmallestThreeQuatI16::encode(p.local_quats[b]);
                }
                ReplayStaffPoseV2 {
                    actor_id: s.actor_id.clone(),
                    percentile: s.preset.wire_key().to_string(),
                    root_x_mm: (p.root_pos.x * 1000.0).round() as i32,
                    root_y_mm: (p.root_pos.y * 1000.0).round() as i32,
                    root_z_mm: (p.root_pos.z * 1000.0).round() as i32,
                    root_yaw_mrad: (p.root_yaw_rad * 1000.0).round() as i32,
                    bone_quats_s3: quats_s3,
                    active_action: frame_targets[i].action_label.clone(),
                    gaze_target_mm: [
                        (p.gaze_world.x * 1000.0).round() as i32,
                        (p.gaze_world.y * 1000.0).round() as i32,
                        (p.gaze_world.z * 1000.0).round() as i32,
                    ],
                    com_inside_support_polygon: p.com_inside_support,
                    left_foot_z_mm: (p.left_foot_world.z * 1000.0).round() as i32,
                    right_foot_z_mm: (p.right_foot_world.z * 1000.0).round() as i32,
                    stance_foot_skate_mm: p.stance_foot_skate_m * 1000.0,
                    held_object_socket: p.held_socket.wire_name().to_string(),
                    lumbar_torque_nm_est: p.lumbar_torque_nm,
                    shoulder_torque_nm_est: p.shoulder_torque_nm,
                }
            })
            .collect();

        frames.push(ReplayFrameV2 {
            t_ms,
            actors: actors_v1,
            doors: doors_v1,
            racks: racks_v1,
            thermal_zones: thermal_zones_v1,
            staff_poses: staff_poses_v2,
            equipment_articulations: frame_artics,
        });

        if staff_rt
            .iter()
            .zip(scene.staff.iter())
            .all(|(rt, sp)| rt.action_idx >= sp.actions.len())
        {
            all_done = true;
            break;
        }
    }

    let collision_audit = ReplayCollisionAuditV2 {
        max_penetration_mm: worst_pen_mm,
        min_clearance_mm: if min_clr_mm.is_finite() {
            min_clr_mm
        } else {
            1000.0
        },
        min_fryer_forearm_clearance_mm: if min_fryer_clr_mm.is_finite() {
            min_fryer_clr_mm
        } else {
            1000.0
        },
        min_blade_claw_clearance_mm: if min_blade_claw_clr_mm.is_finite() {
            min_blade_claw_clr_mm
        } else {
            1000.0
        },
        rom_violation_count,
        max_foot_skate_mm,
        max_stance_foot_z_err_mm: max_stance_z_err_mm,
        max_joint_omega_rad_s: max_joint_omega,
        com_balance_fraction: if com_total_count > 0 {
            (com_ok_count as f64) / (com_total_count as f64)
        } else {
            1.0
        },
        ergonomic_evidence_color: ERGONOMIC_EVIDENCE_COLOR.to_string(),
        ergonomic_no_claim: ERGONOMIC_NO_CLAIM.to_string(),
    };

    let replay_v2 = SimReplayPayloadV2 {
        schema_id: SIM_REPLAY_V2_SCHEMA_ID.to_string(),
        schema_version: SIM_REPLAY_V2_SCHEMA_VERSION,
        compat_v1_schema_id: SIM_REPLAY_SCHEMA_ID.to_string(),
        archetype_id: scene.archetype_id.clone(),
        sim_dt_ms,
        room_width_m: scene.room_width_m,
        room_depth_m: scene.room_depth_m,
        bone_names: CANONICAL_BONE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        frames,
        socket_transitions,
        collision_audit,
    };

    let artifact_v2 = encode_replay_v2(&replay_v2)?;

    let ergonomic_summary = HumanErgonomicSummary {
        peak_lumbar_torque_nm: peak_lumbar_nm,
        peak_shoulder_torque_nm: peak_shoulder_nm,
        evidence_color: ERGONOMIC_EVIDENCE_COLOR,
        estimator_id: ERGONOMIC_ESTIMATOR_ID,
        estimator_dispersion: ERGONOMIC_ESTIMATOR_DISPERSION,
        no_claim: ERGONOMIC_NO_CLAIM,
    };

    Ok(KitchenHumanOutcome {
        replay_v2,
        artifact_v2,
        physics_signals,
        clearance_logs,
        ergonomic_summary,
        total_ticks,
        all_actions_completed: all_done,
    })
}
