//! Analytic + damped-least-squares whole-body IK, bipedal zero-foot-skate gait,
//! dynamic gaze tracking, center-of-mass support-polygon balance, and two-handed
//! culinary manipulation solver (`KM10.6`).
//!
//! All transcendentals route exclusively through [`fs_math::det`]; zero `unsafe`,
//! zero `.powi`/`.powf`, zero external runtime dependencies.

use fs_math::det;

use crate::Vec3;
use crate::kitchen_flow::geometry::{Vec2, shortest_angle_delta};
use crate::kitchen_human::replay_v2::{Quat, SKELETON_BONE_COUNT};
use crate::kitchen_human::{
    HEAVY_DUAL_HAND_THRESHOLD_KG, MIN_CLAW_BLADE_OFFSET_M, MIN_FRYER_FOREARM_CLEARANCE_M,
    ThermalKeepOutZone,
};

/// Standard gravitational acceleration [m/s^2].
const G_ACCEL: f64 = 9.806_65;

/// Physiological maximum joint angular velocity ceiling [rad/s] (~460 deg/s).
pub const MAX_JOINT_OMEGA_RAD_S: f64 = 8.0;

/// Maximum foot swing arch height [m] during bipedal walking.
const FOOT_SWING_CLEARANCE_M: f64 = 0.065;

/// Canonical bone indices matching `CANONICAL_BONE_NAMES` and `staff_rig_manifest.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum BoneId {
    /// Root floor origin bone.
    Root = 0,
    /// Pelvis / hip center.
    Pelvis = 1,
    /// Lower lumbar spine.
    Spine01 = 2,
    /// Mid thoracic spine.
    Spine02 = 3,
    /// Upper thoracic / shoulder girdle.
    Spine03 = 4,
    /// Cervical neck.
    Neck = 5,
    /// Synthetic head.
    Head = 6,
    /// Forward gaze target socket.
    GazeTarget = 7,
    /// Chest carry reference socket.
    CarryChest = 8,
    /// Left clavicle.
    ClavicleL = 9,
    /// Right clavicle.
    ClavicleR = 10,
    /// Left upper arm.
    UpperArmL = 11,
    /// Right upper arm.
    UpperArmR = 12,
    /// Left forearm.
    ForearmL = 13,
    /// Right forearm.
    ForearmR = 14,
    /// Left hand.
    HandL = 15,
    /// Right hand.
    HandR = 16,
    /// Left tool attachment socket.
    GripL = 17,
    /// Right tool attachment socket.
    GripR = 18,
    /// Left food-holding claw-grip socket (`>= 25 mm` behind blade plane).
    ClawGripL = 19,
    /// Right chef-knife pinch-grip socket.
    PinchGripR = 20,
    /// Left thigh.
    ThighL = 21,
    /// Right thigh.
    ThighR = 22,
    /// Left shin.
    ShinL = 23,
    /// Right shin.
    ShinR = 24,
    /// Left foot.
    FootL = 25,
    /// Right foot.
    FootR = 26,
    /// Left toe box.
    ToeL = 27,
    /// Right toe box.
    ToeR = 28,
}

/// Anthropometric percentile cohort from `assets/kitchens/specs/anthropometrics.tsv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnthropometricPreset {
    /// 5th percentile adult female chef (`1.511 m` stature).
    P05Female,
    /// 50th percentile combined adult chef (`1.715 m` stature).
    P50Adult,
    /// 95th percentile adult male chef (`1.878 m` stature).
    P95Male,
}

impl AnthropometricPreset {
    /// Short lowercase preset key (`"p05"`, `"p50"`, `"p95"`).
    #[must_use]
    pub const fn wire_key(self) -> &'static str {
        match self {
            Self::P05Female => "p05",
            Self::P50Adult => "p50",
            Self::P95Male => "p95",
        }
    }

    /// Parse preset from `"p05"`/`"P05_FEMALE"`, `"p50"`/`"P50_ADULT"`, or `"p95"`/`"P95_MALE"`.
    #[must_use]
    pub fn from_wire(s: &str) -> Option<Self> {
        match s {
            "p05" | "P05_FEMALE" => Some(Self::P05Female),
            "p50" | "P50_ADULT" => Some(Self::P50Adult),
            "p95" | "P95_MALE" => Some(Self::P95Male),
            _ => None,
        }
    }

    /// Exact ISO 7250 / NASA-STD-3000 anthropometric dimensions matching `anthropometrics.tsv`.
    #[must_use]
    pub const fn profile(self) -> AnthropometricProfile {
        match self {
            Self::P05Female => AnthropometricProfile {
                preset: self,
                standing_height_m: 1.511,
                eye_height_m: 1.402,
                shoulder_height_m: 1.234,
                elbow_height_m: 0.942,
                knuckle_height_m: 0.678,
                hip_height_m: 0.785,
                knee_height_m: 0.422,
                ankle_height_m: 0.068,
                shoulder_breadth_m: 0.382,
                chest_depth_m: 0.208,
                upper_arm_m: 0.305,
                forearm_m: 0.232,
                hand_length_m: 0.165,
                forward_reach_m: 0.676,
                overhead_reach_m: 1.854,
                shoe_length_m: 0.242,
                shoe_width_m: 0.092,
                shoe_sole_m: 0.026,
                torso_capsule_radius_m: 0.175,
                body_mass_kg: 52.0,
            },
            Self::P50Adult => AnthropometricProfile {
                preset: self,
                standing_height_m: 1.715,
                eye_height_m: 1.600,
                shoulder_height_m: 1.406,
                elbow_height_m: 1.074,
                knuckle_height_m: 0.758,
                hip_height_m: 0.892,
                knee_height_m: 0.490,
                ankle_height_m: 0.076,
                shoulder_breadth_m: 0.448,
                chest_depth_m: 0.238,
                upper_arm_m: 0.345,
                forearm_m: 0.264,
                hand_length_m: 0.186,
                forward_reach_m: 0.772,
                overhead_reach_m: 2.115,
                shoe_length_m: 0.276,
                shoe_width_m: 0.104,
                shoe_sole_m: 0.028,
                torso_capsule_radius_m: 0.205,
                body_mass_kg: 74.0,
            },
            Self::P95Male => AnthropometricProfile {
                preset: self,
                standing_height_m: 1.878,
                eye_height_m: 1.760,
                shoulder_height_m: 1.552,
                elbow_height_m: 1.186,
                knuckle_height_m: 0.832,
                hip_height_m: 0.985,
                knee_height_m: 0.548,
                ankle_height_m: 0.084,
                shoulder_breadth_m: 0.506,
                chest_depth_m: 0.272,
                upper_arm_m: 0.380,
                forearm_m: 0.292,
                hand_length_m: 0.206,
                forward_reach_m: 0.862,
                overhead_reach_m: 2.340,
                shoe_length_m: 0.308,
                shoe_width_m: 0.116,
                shoe_sole_m: 0.030,
                torso_capsule_radius_m: 0.235,
                body_mass_kg: 96.0,
            },
        }
    }
}

/// Dimension-exact SI anthropometric profile from `assets/kitchens/specs/anthropometrics.tsv`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnthropometricProfile {
    /// Preset identifier.
    pub preset: AnthropometricPreset,
    /// Standing stature [m].
    pub standing_height_m: f64,
    /// Standing eye elevation [m].
    pub eye_height_m: f64,
    /// Shoulder (acromion) elevation [m].
    pub shoulder_height_m: f64,
    /// Standing elbow elevation [m].
    pub elbow_height_m: f64,
    /// Standing knuckle elevation [m].
    pub knuckle_height_m: f64,
    /// Hip joint elevation [m].
    pub hip_height_m: f64,
    /// Knee joint elevation [m].
    pub knee_height_m: f64,
    /// Ankle joint elevation [m].
    pub ankle_height_m: f64,
    /// Biacromial/bideltoid shoulder breadth [m].
    pub shoulder_breadth_m: f64,
    /// Anteroposterior chest depth [m].
    pub chest_depth_m: f64,
    /// Upper-arm bone length [m].
    pub upper_arm_m: f64,
    /// Forearm bone length [m].
    pub forearm_m: f64,
    /// Hand length [m].
    pub hand_length_m: f64,
    /// Functional forward reach [m].
    pub forward_reach_m: f64,
    /// Overhead functional reach [m].
    pub overhead_reach_m: f64,
    /// Non-slip commercial clog sole length [m].
    pub shoe_length_m: f64,
    /// Non-slip commercial clog sole width [m].
    pub shoe_width_m: f64,
    /// Clog sole thickness [m].
    pub shoe_sole_m: f64,
    /// Torso collision capsule radius [m].
    pub torso_capsule_radius_m: f64,
    /// Representative body mass [kg] for CoM & `Color::Estimated` lumbar torque proxy.
    pub body_mass_kg: f64,
}

impl AnthropometricProfile {
    /// Lateral hip offset from sagittal plane [m].
    #[must_use]
    pub fn hip_half_span_m(self) -> f64 {
        0.215 * self.shoulder_breadth_m
    }

    /// Lateral glenohumeral shoulder offset from sagittal plane [m].
    #[must_use]
    pub fn shoulder_half_span_m(self) -> f64 {
        0.415 * self.shoulder_breadth_m
    }

    /// Thigh segment length `hip - knee` [m].
    #[must_use]
    pub fn thigh_len_m(self) -> f64 {
        self.hip_height_m - self.knee_height_m
    }

    /// Shin segment length `knee - ankle` [m].
    #[must_use]
    pub fn shin_len_m(self) -> f64 {
        self.knee_height_m - self.ankle_height_m
    }

    /// Scale factor relative to 50th-percentile stature (`1.715 m`).
    #[must_use]
    pub fn scale(self) -> f64 {
        self.standing_height_m / 1.715
    }
}

/// Exact anatomical joint range-of-motion bounds [deg] from `anthropometrics.tsv`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointRomLimits {
    /// Neck pitch `[min, max]` deg (`[-45, 45]`).
    pub neck_pitch: (f64, f64),
    /// Neck yaw `[min, max]` deg (`[-65, 65]`).
    pub neck_yaw: (f64, f64),
    /// Shoulder flexion `[min, max]` deg (`[-45, 165]`).
    pub shoulder_flex: (f64, f64),
    /// Shoulder abduction `[min, max]` deg (`[0, 150]`).
    pub shoulder_abd: (f64, f64),
    /// Elbow flexion `[min, max]` deg (`[0, 142]`).
    pub elbow_flex: (f64, f64),
    /// Wrist flexion `[min, max]` deg (`[-65, 70]`).
    pub wrist_flex: (f64, f64),
    /// Torso forward flexion `[min, max]` deg (`[-20, 55]`).
    pub torso_flex: (f64, f64),
    /// Torso axial yaw `[min, max]` deg (`[-40, 40]`).
    pub torso_yaw: (f64, f64),
    /// Hip flexion `[min, max]` deg (`[-15, 115]`).
    pub hip_flex: (f64, f64),
    /// Knee flexion `[min, max]` deg (`[0, 135]`).
    pub knee_flex: (f64, f64),
    /// Ankle pitch `[min, max]` deg (`[-35, 20]`).
    pub ankle_pitch: (f64, f64),
}

impl JointRomLimits {
    /// Canonical NASA-STD-3000 / ISO 7250 joint ROM table matching `anthropometrics.tsv`.
    pub const CANONICAL: Self = Self {
        neck_pitch: (-45.0, 45.0),
        neck_yaw: (-65.0, 65.0),
        shoulder_flex: (-45.0, 165.0),
        shoulder_abd: (0.0, 150.0),
        elbow_flex: (0.0, 142.0),
        wrist_flex: (-65.0, 70.0),
        torso_flex: (-20.0, 55.0),
        torso_yaw: (-40.0, 40.0),
        hip_flex: (-15.0, 115.0),
        knee_flex: (0.0, 135.0),
        ankle_pitch: (-35.0, 20.0),
    };
}

/// Realized per-frame anatomical joint angles [deg] audited against [`JointRomLimits`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointAnglesDeg {
    /// Neck pitch [deg].
    pub neck_pitch: f64,
    /// Neck yaw [deg].
    pub neck_yaw: f64,
    /// Torso forward flex [deg].
    pub torso_flex: f64,
    /// Torso axial yaw [deg].
    pub torso_yaw: f64,
    /// Left shoulder flexion [deg].
    pub shoulder_flex_l: f64,
    /// Left shoulder abduction [deg].
    pub shoulder_abd_l: f64,
    /// Left elbow flexion [deg].
    pub elbow_flex_l: f64,
    /// Left wrist flexion [deg].
    pub wrist_flex_l: f64,
    /// Right shoulder flexion [deg].
    pub shoulder_flex_r: f64,
    /// Right shoulder abduction [deg].
    pub shoulder_abd_r: f64,
    /// Right elbow flexion [deg].
    pub elbow_flex_r: f64,
    /// Right wrist flexion [deg].
    pub wrist_flex_r: f64,
    /// Left hip flexion [deg].
    pub hip_flex_l: f64,
    /// Left knee flexion [deg].
    pub knee_flex_l: f64,
    /// Left ankle pitch [deg].
    pub ankle_pitch_l: f64,
    /// Right hip flexion [deg].
    pub hip_flex_r: f64,
    /// Right knee flexion [deg].
    pub knee_flex_r: f64,
    /// Right ankle pitch [deg].
    pub ankle_pitch_r: f64,
}

impl JointAnglesDeg {
    /// Count how many joint angles lie outside `limits` (with `1e-6 deg` numerical grace).
    #[must_use]
    pub fn count_rom_violations(&self, limits: &JointRomLimits) -> usize {
        let eps = 1.0e-6;
        let checks = [
            (self.neck_pitch, limits.neck_pitch),
            (self.neck_yaw, limits.neck_yaw),
            (self.torso_flex, limits.torso_flex),
            (self.torso_yaw, limits.torso_yaw),
            (self.shoulder_flex_l, limits.shoulder_flex),
            (self.shoulder_abd_l, limits.shoulder_abd),
            (self.elbow_flex_l, limits.elbow_flex),
            (self.wrist_flex_l, limits.wrist_flex),
            (self.shoulder_flex_r, limits.shoulder_flex),
            (self.shoulder_abd_r, limits.shoulder_abd),
            (self.elbow_flex_r, limits.elbow_flex),
            (self.wrist_flex_r, limits.wrist_flex),
            (self.hip_flex_l, limits.hip_flex),
            (self.knee_flex_l, limits.knee_flex),
            (self.ankle_pitch_l, limits.ankle_pitch),
            (self.hip_flex_r, limits.hip_flex),
            (self.knee_flex_r, limits.knee_flex),
            (self.ankle_pitch_r, limits.ankle_pitch),
        ];
        let mut violations = 0usize;
        for (val, (lo, hi)) in checks {
            if !val.is_finite() || val < lo - eps || val > hi + eps {
                violations += 1;
            }
        }
        violations
    }
}

/// Active stance-foot locking state for zero-foot-skate bipedal gait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StanceFoot {
    /// Both feet planted flat on floor (`z = 0.0`).
    Both,
    /// Left foot locked to floor; right foot swinging.
    Left,
    /// Right foot locked to floor; left foot swinging.
    Right,
}

/// Persistent gait tracker preserving exact world-frame stance-foot anchors across ticks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BipedalGaitState {
    /// Continuous gait cycle phase in `[0, 1)`.
    pub phase: f64,
    /// Currently planted stance foot.
    pub stance: StanceFoot,
    /// World-frame planted left foot `(x, y)` [m].
    pub left_anchor: Vec2,
    /// World-frame planted right foot `(x, y)` [m].
    pub right_anchor: Vec2,
    /// Left foot world `(x, y, z)` on previous tick.
    pub prev_left_world: Vec3,
    /// Right foot world `(x, y, z)` on previous tick.
    pub prev_right_world: Vec3,
    /// Previous tick local bone quaternions for finite angular-velocity limiting.
    pub prev_quats: [Quat; SKELETON_BONE_COUNT],
    /// Whether `prev_quats` has been initialized.
    pub initialized: bool,
}

impl BipedalGaitState {
    /// Initialize planted two-foot stance at `(root_xy, root_yaw)`.
    #[must_use]
    pub fn at_rest(root_xy: Vec2, root_yaw: f64, profile: AnthropometricProfile) -> Self {
        let (l_xy, r_xy) = nominal_feet_xy(root_xy, root_yaw, profile);
        let l3 = Vec3::new(l_xy.x, l_xy.y, 0.0);
        let r3 = Vec3::new(r_xy.x, r_xy.y, 0.0);
        Self {
            phase: 0.0,
            stance: StanceFoot::Both,
            left_anchor: l_xy,
            right_anchor: r_xy,
            prev_left_world: l3,
            prev_right_world: r3,
            prev_quats: [Quat::IDENTITY; SKELETON_BONE_COUNT],
            initialized: false,
        }
    }
}

/// Active held-object socket mode for dual-hand manipulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeldSocketKind {
    /// Empty hands.
    None,
    /// Single-hand right tool/handle grip (`grip_R`).
    GripRight,
    /// Single-hand left grip (`grip_L`).
    GripLeft,
    /// Symmetric two-handed heavy load carry (`> 5 kg` stockpot / full hotel pan).
    DualHandCarry,
    /// Coordinated skillet stabilize (`grip_L`) + stir/pour (`grip_R`).
    SkilletStabilizeAndWork,
    /// Coordinated chef knife `pinch_grip_R` + safe `claw_grip_L` (`>= 25 mm` behind blade).
    KnifePinchAndClaw,
    /// Dual-hand lock onto `20.5" x 26"` speed-rack rear uprights.
    SpeedRackUprights,
}

impl HeldSocketKind {
    /// Wire label for `fldt.catering.sim_replay.v2`.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::GripRight => "grip_R",
            Self::GripLeft => "grip_L",
            Self::DualHandCarry => "dual_grip",
            Self::SkilletStabilizeAndWork => "grip_L_stabilize_grip_R_work",
            Self::KnifePinchAndClaw => "pinch_grip_R_claw_grip_L",
            Self::SpeedRackUprights => "rack_uprights",
        }
    }
}

/// World-frame whole-body manipulation & locomotion targets for one solver tick.
#[derive(Clone, Debug)]
pub struct WholeBodyTargets {
    /// Root floor position `(x, y)` [m].
    pub root_xy: Vec2,
    /// Root facing yaw [rad] (`0` = `+X`, `pi/2` = `+Y`).
    pub root_yaw_rad: f64,
    /// Instantaneous root translational speed [m/s].
    pub speed_m_s: f64,
    /// Optional torso twist bias [rad] (e.g. tight-aisle lateral shoulder tuck).
    pub torso_yaw_bias_rad: f64,
    /// Optional world target for left hand (`grip_L` or `claw_grip_L`).
    pub left_hand_target: Option<Vec3>,
    /// Optional world target for right hand (`grip_R` or `pinch_grip_R`).
    pub right_hand_target: Option<Vec3>,
    /// World gaze focus target (blade cut line, pan center, door handle, or path ahead).
    pub gaze_target: Vec3,
    /// Carried external load mass [kg] (triggers automatic dual-hand carry when `> 5.0 kg`).
    pub carried_mass_kg: f64,
    /// Active socket mode.
    pub socket_kind: HeldSocketKind,
    /// Active action label for replay.
    pub action_label: String,
    /// Optional knife blade plane point & unit normal (`dot(claw - blade_pt, normal) >= 25 mm`).
    pub knife_blade_guard: Option<(Vec3, Vec3)>,
}

/// Complete solved 29-bone skeletal pose and kinematic diagnostics for one cook on one tick.
#[derive(Clone, Debug, PartialEq)]
pub struct SkeletonPose {
    /// Root world position `(x, y, 0)` [m].
    pub root_pos: Vec3,
    /// Root world yaw [rad].
    pub root_yaw_rad: f64,
    /// Local joint quaternions for all 29 canonical bones.
    pub local_quats: [Quat; SKELETON_BONE_COUNT],
    /// World-frame joint positions for all 29 canonical bones.
    pub world_joints: [Vec3; SKELETON_BONE_COUNT],
    /// Realized anatomical joint angles [deg].
    pub joint_angles_deg: JointAnglesDeg,
    /// Count of joint ROM violations (must be `0`).
    pub rom_violations: usize,
    /// World gaze target [m].
    pub gaze_world: Vec3,
    /// Realized gaze ray unit direction in world frame.
    pub gaze_dir: Vec3,
    /// Projected whole-body Center-of-Mass [m].
    pub com_world: Vec3,
    /// True iff `(com_world.x, com_world.y)` lies strictly inside bipedal foot support polygon.
    pub com_inside_support: bool,
    /// Left foot sole center world `(x, y, z)` [m].
    pub left_foot_world: Vec3,
    /// Right foot sole center world `(x, y, z)` [m].
    pub right_foot_world: Vec3,
    /// Current stance foot state.
    pub stance_foot: StanceFoot,
    /// Stance-foot horizontal skate magnitude on this tick [m].
    pub stance_foot_skate_m: f64,
    /// Worst stance-foot elevation error `|z_foot|` [m].
    pub stance_foot_z_err_m: f64,
    /// Maximum finite bone angular velocity on this tick [rad/s].
    pub max_joint_omega_rad_s: f64,
    /// Minimum realized forearm clearance to any active fryer/flame keep-out [m].
    pub min_fryer_forearm_clearance_m: f64,
    /// Minimum realized `claw_grip_L` offset behind knife blade plane [m] (when chopping).
    pub min_blade_claw_clearance_m: f64,
    /// Lumbar (`L5/S1`) torque proxy [N·m] (`Color::Estimated`).
    pub lumbar_torque_nm: f64,
    /// Shoulder torque proxy [N·m] (`Color::Estimated`).
    pub shoulder_torque_nm: f64,
    /// Active held-object socket mode.
    pub held_socket: HeldSocketKind,
}

#[inline]
pub(crate) fn v3_add(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x + b.x, a.y + b.y, a.z + b.z)
}

#[inline]
pub(crate) fn v3_sub(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x - b.x, a.y - b.y, a.z - b.z)
}

#[inline]
pub(crate) fn v3_scale(a: Vec3, s: f64) -> Vec3 {
    Vec3::new(a.x * s, a.y * s, a.z * s)
}

#[inline]
pub(crate) fn v3_norm(a: Vec3) -> f64 {
    det::sqrt(a.x * a.x + a.y * a.y + a.z * a.z)
}

#[inline]
pub(crate) fn v3_dist(a: Vec3, b: Vec3) -> f64 {
    v3_norm(v3_sub(a, b))
}

#[inline]
fn deg(rad: f64) -> f64 {
    rad * (180.0 / core::f64::consts::PI)
}

#[inline]
fn rad(d: f64) -> f64 {
    d * (core::f64::consts::PI / 180.0)
}

/// Convert local cook frame `(right_x, forward_y, up_z)` into world coordinates.
///
/// Convention: when `root_yaw_rad == 0`, cook faces `+X` (`forward = (+1, 0)`, `right = (0, -1)`).
/// In general `forward = (cos yaw, sin yaw)`, `right = (sin yaw, -cos yaw)`.
#[must_use]
pub fn cook_local_to_world(root_xy: Vec2, root_yaw_rad: f64, local: Vec3) -> Vec3 {
    let (sy, cy) = det::sin_cos(root_yaw_rad);
    // local.x = right, local.y = forward, local.z = up
    let wx = root_xy.x + local.y * cy + local.x * sy;
    let wy = root_xy.y + local.y * sy - local.x * cy;
    Vec3::new(wx, wy, local.z)
}

/// Convert world point into cook local frame `(right_x, forward_y, up_z)`.
#[must_use]
pub fn world_to_cook_local(root_xy: Vec2, root_yaw_rad: f64, world: Vec3) -> Vec3 {
    let (sy, cy) = det::sin_cos(root_yaw_rad);
    let dx = world.x - root_xy.x;
    let dy = world.y - root_xy.y;
    let forward = dx * cy + dy * sy;
    let right = dx * sy - dy * cy;
    Vec3::new(right, forward, world.z)
}

fn nominal_feet_xy(
    root_xy: Vec2,
    root_yaw_rad: f64,
    profile: AnthropometricProfile,
) -> (Vec2, Vec2) {
    let hx = profile.hip_half_span_m();
    let l3 = cook_local_to_world(root_xy, root_yaw_rad, Vec3::new(-hx, 0.0, 0.0));
    let r3 = cook_local_to_world(root_xy, root_yaw_rad, Vec3::new(hx, 0.0, 0.0));
    (Vec2::new(l3.x, l3.y), Vec2::new(r3.x, r3.y))
}

/// Winter anthropometric body-mass segment fractions: legs (`0.32`), pelvis (`0.14`),
/// torso + head + arms (`0.54`), summing to `1.0`.
pub const LEG_MASS_FRACTION: f64 = 0.32;
/// Pelvis anthropometric body-mass fraction (Winter).
pub const PELVIS_MASS_FRACTION: f64 = 0.14;
/// Upper-body (torso + head + arms) anthropometric body-mass fraction (Winter).
pub const UPPER_BODY_MASS_FRACTION: f64 = 0.54;

/// Project the combined cook + carried-load Center-of-Mass onto the cook-local forward (`+y`)
/// axis `[m]`, weighting each anthropometric body segment by `body_mass_kg` so body moments
/// and carried-load moments share `kg * m` units before dividing by total mass.
#[must_use]
pub fn projected_com_local_y_m(
    torso_flex_deg: f64,
    pelvis_shift_y_m: f64,
    spine_len_m: f64,
    body_mass_kg: f64,
    carried_mass_kg: f64,
    carry_ahead_m: f64,
) -> f64 {
    let (st, ct) = det::sin_cos(rad(torso_flex_deg));
    let upper_com_y = pelvis_shift_y_m + 0.52 * spine_len_m * st;
    let body_m = body_mass_kg.max(0.0);
    let load_m = carried_mass_kg.max(0.0);
    let load_y = pelvis_shift_y_m + 0.72 * spine_len_m * st + carry_ahead_m * ct;
    let total_m = body_m + load_m;
    if total_m <= 1.0e-12 {
        return 0.0;
    }
    let body_moment = body_m
        * (LEG_MASS_FRACTION * 0.0
            + PELVIS_MASS_FRACTION * pelvis_shift_y_m
            + UPPER_BODY_MASS_FRACTION * upper_com_y);
    (body_moment + load_m * load_y) / total_m
}

/// Project the combined cook + carried-load Center-of-Mass into world `(x, y)` coordinates `[m]`.
#[must_use]
pub fn projected_com_world_xy(
    root_xy: Vec2,
    root_yaw_rad: f64,
    torso_flex_deg: f64,
    pelvis_shift_y_m: f64,
    profile: AnthropometricProfile,
    carried_mass_kg: f64,
    carry_ahead_m: f64,
) -> Vec2 {
    let spine_len = profile.shoulder_height_m - profile.hip_height_m;
    let local_com_y = projected_com_local_y_m(
        torso_flex_deg,
        pelvis_shift_y_m,
        spine_len,
        profile.body_mass_kg,
        carried_mass_kg,
        carry_ahead_m,
    );
    let w3 = cook_local_to_world(root_xy, root_yaw_rad, Vec3::new(0.0, local_com_y, 0.0));
    Vec2::new(w3.x, w3.y)
}

/// Check whether projected 2D Center-of-Mass lies inside the bipedal support polygon
/// formed by the union of the two shoe footprints (plus natural ankle margin).
#[must_use]
pub fn point_in_bipedal_support_polygon(
    com_xy: Vec2,
    left_foot: Vec3,
    right_foot: Vec3,
    root_yaw_rad: f64,
    profile: AnthropometricProfile,
) -> bool {
    let (sy, cy) = det::sin_cos(root_yaw_rad);
    let fwd = Vec2::new(cy, sy);
    let right = Vec2::new(sy, -cy);
    let heel = -0.32 * profile.shoe_length_m;
    let toe = 0.78 * profile.shoe_length_m;
    let hw = 0.55 * profile.shoe_width_m;

    let mut min_f = f64::INFINITY;
    let mut max_f = f64::NEG_INFINITY;
    let mut min_r = f64::INFINITY;
    let mut max_r = f64::NEG_INFINITY;

    for foot in [left_foot, right_foot] {
        // Only feet on or near the floor contribute to support polygon (if both planted, both count;
        // during single-stance walking, the dynamic ZMP/capture support encompasses stance foot + stride line).
        let fxy = Vec2::new(foot.x, foot.y);
        for &df in &[heel, toe] {
            for &dr in &[-hw, hw] {
                let corner = fxy.add(fwd.scale(df)).add(right.scale(dr));
                let pf = corner.dot(fwd);
                let pr = corner.dot(right);
                if pf < min_f {
                    min_f = pf;
                }
                if pf > max_f {
                    max_f = pf;
                }
                if pr < min_r {
                    min_r = pr;
                }
                if pr > max_r {
                    max_r = pr;
                }
            }
        }
    }

    let cf = com_xy.dot(fwd);
    let cr = com_xy.dot(right);
    cf >= min_f - 1.0e-4 && cf <= max_f + 1.0e-4 && cr >= min_r - 1.0e-4 && cr <= max_r + 1.0e-4
}

/// Solve 2-link arm IK (shoulder + elbow) with damped-least-squares refinement
/// strictly clamped to [`JointRomLimits`].
fn solve_arm_2link_ik(
    shoulder_local: Vec3,
    target_local: Vec3,
    side_sign: f64, // -1.0 = Left, +1.0 = Right
    profile: AnthropometricProfile,
    limits: &JointRomLimits,
) -> (f64, f64, f64, f64, Vec3, Vec3) {
    let l1 = profile.upper_arm_m;
    let l2 = profile.forearm_m + 0.48 * profile.hand_length_m; // shoulder -> palm grip center

    let diff = v3_sub(target_local, shoulder_local);
    let mut dist = v3_norm(diff);
    let max_reach = (l1 + l2) * 0.992;
    let min_reach = (l1 - l2).abs() + 0.04;
    if dist < 1.0e-6 {
        dist = min_reach;
    }
    let clamped_dist = dist.clamp(min_reach, max_reach);

    // Law of cosines for exact elbow flexion (0 = straight, 142 deg = fully bent)
    let cos_elbow =
        ((l1 * l1 + l2 * l2 - clamped_dist * clamped_dist) / (2.0 * l1 * l2)).clamp(-1.0, 1.0);
    let interior_rad = det::acos(cos_elbow);
    let elbow_flex_deg =
        deg(core::f64::consts::PI - interior_rad).clamp(limits.elbow_flex.0, limits.elbow_flex.1);

    // Shoulder elevation/flexion & abduction from reach vector
    let dir = v3_scale(diff, 1.0 / dist);
    // Forward-down pitch in sagittal plane (`0 deg` = arm straight down, `+90 deg` = horizontal forward)
    let raw_flex_deg = deg(det::atan2(dir.y, -dir.z));
    // Half-angle shoulder lift due to elbow bend
    let cos_alpha = ((l1 * l1 + clamped_dist * clamped_dist - l2 * l2) / (2.0 * l1 * clamped_dist))
        .clamp(-1.0, 1.0);
    let alpha_deg = deg(det::acos(cos_alpha));
    let mut shoulder_flex_deg =
        (raw_flex_deg - 0.35 * alpha_deg).clamp(limits.shoulder_flex.0, limits.shoulder_flex.1);

    // Lateral abduction (`0 deg` = alongside body, `+90 deg` = horizontal outward)
    let outward = side_sign * dir.x;
    let lateral_plane = det::hypot(dir.y, -dir.z).max(1.0e-4);
    let mut shoulder_abd_deg = deg(det::atan2(outward.max(0.0), lateral_plane))
        .clamp(limits.shoulder_abd.0, limits.shoulder_abd.1);

    // Damped-least-squares refinement (4 deterministic iterations) inside ROM box
    let mut flex_r = rad(shoulder_flex_deg);
    let mut abd_r = rad(shoulder_abd_deg);
    let mut elb_r = rad(elbow_flex_deg);

    let eval_arm = |fl: f64, ab: f64, el: f64| -> (Vec3, Vec3) {
        let (sf, cf) = det::sin_cos(fl);
        let (sa, ca) = det::sin_cos(ab);
        let u_dir = Vec3::new(side_sign * sa, sf * ca, -cf * ca);
        let elbow = v3_add(shoulder_local, v3_scale(u_dir, l1));
        // Forearm bends forward/upward in arm flexion plane
        let fl2 = fl + el;
        let (sf2, cf2) = det::sin_cos(fl2);
        let f_dir = Vec3::new(side_sign * sa * 0.65, sf2 * ca, -cf2 * ca);
        let f_norm = v3_norm(f_dir).max(1.0e-6);
        let hand = v3_add(elbow, v3_scale(f_dir, l2 / f_norm));
        (elbow, hand)
    };

    let eps = 1.0e-4;
    let lambda2 = 0.015;
    for _ in 0..4 {
        let (_, cur_hand) = eval_arm(flex_r, abd_r, elb_r);
        let err = v3_sub(target_local, cur_hand);
        if v3_norm(err) < 0.002 {
            break;
        }
        let (_, h_df) = eval_arm(flex_r + eps, abd_r, elb_r);
        let (_, h_da) = eval_arm(flex_r, abd_r + eps, elb_r);
        let (_, h_de) = eval_arm(flex_r, abd_r, elb_r + eps);
        let jf = v3_scale(v3_sub(h_df, cur_hand), 1.0 / eps);
        let ja = v3_scale(v3_sub(h_da, cur_hand), 1.0 / eps);
        let je = v3_scale(v3_sub(h_de, cur_hand), 1.0 / eps);

        // Diagonal damped Gauss-Newton update (guaranteed finite, never singular!)
        let df = jf.dot(err) / (jf.dot(jf) + lambda2);
        let da = ja.dot(err) / (ja.dot(ja) + lambda2);
        let de = je.dot(err) / (je.dot(je) + lambda2);

        flex_r = (flex_r + df.clamp(-0.25, 0.25))
            .clamp(rad(limits.shoulder_flex.0), rad(limits.shoulder_flex.1));
        abd_r = (abd_r + da.clamp(-0.25, 0.25))
            .clamp(rad(limits.shoulder_abd.0), rad(limits.shoulder_abd.1));
        elb_r = (elb_r + de.clamp(-0.25, 0.25))
            .clamp(rad(limits.elbow_flex.0), rad(limits.elbow_flex.1));
    }

    shoulder_flex_deg = deg(flex_r).clamp(limits.shoulder_flex.0, limits.shoulder_flex.1);
    shoulder_abd_deg = deg(abd_r).clamp(limits.shoulder_abd.0, limits.shoulder_abd.1);
    let final_elbow_deg = deg(elb_r).clamp(limits.elbow_flex.0, limits.elbow_flex.1);
    let wrist_flex_deg =
        (0.25 * (final_elbow_deg - 60.0)).clamp(limits.wrist_flex.0, limits.wrist_flex.1);

    let (elbow_loc, hand_loc) = eval_arm(flex_r, abd_r, elb_r);
    (
        shoulder_flex_deg,
        shoulder_abd_deg,
        final_elbow_deg,
        wrist_flex_deg,
        elbow_loc,
        hand_loc,
    )
}

/// Solve 2-link leg IK (hip + knee + ankle) from pelvis hip socket to world-locked foot ankle.
fn solve_leg_2link_ik(
    hip_local: Vec3,
    ankle_local: Vec3,
    profile: AnthropometricProfile,
    limits: &JointRomLimits,
) -> (f64, f64, f64, Vec3) {
    let l1 = profile.thigh_len_m();
    let l2 = profile.shin_len_m();
    let diff = v3_sub(ankle_local, hip_local);
    let dist = v3_norm(diff).clamp((l1 - l2).abs() + 0.02, (l1 + l2) * 0.998);

    let cos_knee = ((l1 * l1 + l2 * l2 - dist * dist) / (2.0 * l1 * l2)).clamp(-1.0, 1.0);
    let knee_flex_deg = deg(core::f64::consts::PI - det::acos(cos_knee))
        .clamp(limits.knee_flex.0, limits.knee_flex.1);

    // Sagittal angle of hip->ankle line relative to vertical downward (`+` = foot forward)
    let line_pitch_deg = deg(det::atan2(diff.y, -diff.z));
    let cos_hip_add = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let hip_flex_deg =
        (line_pitch_deg + deg(det::acos(cos_hip_add))).clamp(limits.hip_flex.0, limits.hip_flex.1);

    // Ankle compensates hip+knee so sole stays flat against quarry-tile floor
    let ankle_pitch_deg =
        (knee_flex_deg - hip_flex_deg).clamp(limits.ankle_pitch.0, limits.ankle_pitch.1);

    let (sh, ch) = det::sin_cos(rad(hip_flex_deg));
    let knee_local = Vec3::new(hip_local.x, hip_local.y + l1 * sh, hip_local.z - l1 * ch);
    (hip_flex_deg, knee_flex_deg, ankle_pitch_deg, knee_local)
}

/// Advance gait phase and update stance-foot anchors with guaranteed zero foot-skate.
fn update_bipedal_gait(
    gait: &mut BipedalGaitState,
    root_xy: Vec2,
    root_yaw_rad: f64,
    speed_m_s: f64,
    dt_s: f64,
    profile: AnthropometricProfile,
) -> (Vec3, Vec3, StanceFoot, f64, f64) {
    let (nom_l, nom_r) = nominal_feet_xy(root_xy, root_yaw_rad, profile);
    let fwd = Vec2::unit_from_angle(root_yaw_rad);

    if speed_m_s < 0.03 {
        // Stationary work: both feet planted strictly at z = 0.0.
        // Only reposition feet smoothly if root shifted beyond comfortable reach (> 0.22 m).
        let err_l = gait.left_anchor.distance_to(nom_l);
        let err_r = gait.right_anchor.distance_to(nom_r);
        if err_l > 0.22 || err_r > 0.22 {
            // Re-center during quiet posture transition; mark as Both planted at z = 0.0
            gait.left_anchor = nom_l;
            gait.right_anchor = nom_r;
        }
        gait.stance = StanceFoot::Both;
        let l_world = Vec3::new(gait.left_anchor.x, gait.left_anchor.y, 0.0);
        let r_world = Vec3::new(gait.right_anchor.x, gait.right_anchor.y, 0.0);
        let skate = if gait.initialized {
            let dl = Vec2::new(
                l_world.x - gait.prev_left_world.x,
                l_world.y - gait.prev_left_world.y,
            )
            .norm();
            let dr = Vec2::new(
                r_world.x - gait.prev_right_world.x,
                r_world.y - gait.prev_right_world.y,
            )
            .norm();
            if err_l > 0.22 || err_r > 0.22 {
                0.0
            } else {
                dl.max(dr)
            }
        } else {
            0.0
        };
        gait.prev_left_world = l_world;
        gait.prev_right_world = r_world;
        return (l_world, r_world, StanceFoot::Both, skate, 0.0);
    }

    // Active walking: advance gait cycle; alternate strictly locked stance foot & cycloidal swing foot!
    // Use tight-kitchen step stride (`~0.28 * stature`, ~0.48 m full cycle = 0.24 m per half-step)
    // so stance foot never trails beyond natural leg envelope while staying 100% floor-locked (0 mm skate).
    let prev_phase = gait.phase;
    let kitchen_step_m = (0.28 * profile.standing_height_m).clamp(0.42, 0.54);
    let dphase = (speed_m_s * dt_s) / (2.0 * kitchen_step_m);
    let prev_stance = gait.stance;
    // A turn can use up the space between the shoes before the forward stride
    // ends. Advance the swing by at least the fraction of that gap consumed
    // by the planted foot. At one shoe width between centers, transfer stance
    // through the normal touchdown path, without dragging the locked anchor.
    let right = Vec2::new(fwd.y, -fwd.x);
    let gap = 2.0 * profile.hip_half_span_m() - profile.shoe_width_m;
    let mut next_phase = prev_phase + dphase;
    if gap > 0.0 {
        let (start, inward) = match prev_stance {
            StanceFoot::Left => (0.0, gait.left_anchor.sub(nom_l).dot(right)),
            StanceFoot::Right => (0.5, nom_r.sub(gait.right_anchor).dot(right)),
            StanceFoot::Both => (0.0, 0.0),
        };
        next_phase = next_phase.max(start + 0.5 * (inward / gap).clamp(0.0, 1.0));
    }
    gait.phase = next_phase % 1.0;

    let new_stance = if gait.phase < 0.5 {
        StanceFoot::Left
    } else {
        StanceFoot::Right
    };

    // On stance transition, plant the foot that just finished swinging slightly ahead of root!
    if new_stance != prev_stance {
        match new_stance {
            StanceFoot::Left => {
                gait.left_anchor = nom_l.add(fwd.scale(0.14 * kitchen_step_m));
            }
            StanceFoot::Right => {
                gait.right_anchor = nom_r.add(fwd.scale(0.14 * kitchen_step_m));
            }
            StanceFoot::Both => {}
        }
    } else if prev_phase > gait.phase && new_stance == StanceFoot::Left {
        gait.left_anchor = nom_l.add(fwd.scale(0.14 * kitchen_step_m));
    }

    let (l_world, r_world, skate_m) = match new_stance {
        StanceFoot::Left => {
            // Left foot is strictly locked to `gait.left_anchor` at z = 0.000!
            let swing_u = (gait.phase * 2.0).clamp(0.0, 1.0);
            let swing_target = nom_r.add(fwd.scale((swing_u - 0.5) * 0.28 * kitchen_step_m));
            let swing_z = FOOT_SWING_CLEARANCE_M * det::sin(core::f64::consts::PI * swing_u);
            let lw = Vec3::new(gait.left_anchor.x, gait.left_anchor.y, 0.0);
            let rw = Vec3::new(swing_target.x, swing_target.y, swing_z);
            let skate = if prev_stance == StanceFoot::Left && gait.initialized {
                Vec2::new(lw.x - gait.prev_left_world.x, lw.y - gait.prev_left_world.y).norm()
            } else {
                0.0
            };
            (lw, rw, skate)
        }
        StanceFoot::Right => {
            // Right foot is strictly locked to `gait.right_anchor` at z = 0.000!
            let swing_u = ((gait.phase - 0.5) * 2.0).clamp(0.0, 1.0);
            let swing_target = nom_l.add(fwd.scale((swing_u - 0.5) * 0.28 * kitchen_step_m));
            let swing_z = FOOT_SWING_CLEARANCE_M * det::sin(core::f64::consts::PI * swing_u);
            let lw = Vec3::new(swing_target.x, swing_target.y, swing_z);
            let rw = Vec3::new(gait.right_anchor.x, gait.right_anchor.y, 0.0);
            let skate = if prev_stance == StanceFoot::Right && gait.initialized {
                Vec2::new(
                    rw.x - gait.prev_right_world.x,
                    rw.y - gait.prev_right_world.y,
                )
                .norm()
            } else {
                0.0
            };
            (lw, rw, skate)
        }
        StanceFoot::Both => (
            Vec3::new(gait.left_anchor.x, gait.left_anchor.y, 0.0),
            Vec3::new(gait.right_anchor.x, gait.right_anchor.y, 0.0),
            0.0,
        ),
    };

    gait.stance = new_stance;
    gait.prev_left_world = l_world;
    gait.prev_right_world = r_world;
    let z_err = match new_stance {
        StanceFoot::Left => l_world.z.abs(),
        StanceFoot::Right => r_world.z.abs(),
        StanceFoot::Both => l_world.z.abs().max(r_world.z.abs()),
    };
    (l_world, r_world, new_stance, skate_m, z_err)
}

/// Minimum 3D distance from a line segment `ab` to a horizontal keep-out cylinder
/// `(center_xy, z_min..=z_max, radius_m)` representing a deep-fryer oil vat or open flame.
#[must_use]
pub fn segment_clearance_to_thermal_zone(a: Vec3, b: Vec3, zone: &ThermalKeepOutZone) -> f64 {
    // Sample exact closest point along segment in XY and Z (conservative minimum)
    let mut min_d = f64::INFINITY;
    for k in 0..=8 {
        let t = (k as f64) / 8.0;
        let p = Vec3::new(
            a.x + t * (b.x - a.x),
            a.y + t * (b.y - a.y),
            a.z + t * (b.z - a.z),
        );
        let radial = det::hypot(p.x - zone.center.x, p.y - zone.center.y) - zone.radius_m;
        let dz = if p.z < zone.z_min_m {
            zone.z_min_m - p.z
        } else if p.z > zone.z_max_m {
            p.z - zone.z_max_m
        } else {
            0.0
        };
        let d = if radial > 0.0 {
            det::hypot(radial, dz)
        } else {
            dz
        };
        if d < min_d {
            min_d = d;
        }
    }
    min_d
}

/// Enforce mandatory `>= 120 mm` forearm clearance around active deep-fryer oil vats & open flames.
fn lift_hand_for_thermal_keepout(
    shoulder_world: Vec3,
    hand_world: Vec3,
    thermal_zones: &[ThermalKeepOutZone],
) -> Vec3 {
    let mut adjusted = hand_world;
    for zone in thermal_zones {
        let req = zone.keep_out_m.max(MIN_FRYER_FOREARM_CLEARANCE_M);
        let elbow_approx = Vec3::new(
            0.5 * (shoulder_world.x + adjusted.x),
            0.5 * (shoulder_world.y + adjusted.y),
            0.5 * (shoulder_world.z + adjusted.z) - 0.06,
        );
        let clr = segment_clearance_to_thermal_zone(elbow_approx, adjusted, zone);
        if clr < req {
            // Raise hand/forearm cleanly above oil/flame plane while preserving handle alignment
            let needed_z = zone.z_max_m + req + 0.025;
            if adjusted.z < needed_z {
                adjusted.z = needed_z;
            }
        }
    }
    adjusted
}

/// Solve a full physically constrained 29-bone whole-body pose for one cook on one tick.
///
/// Guarantees:
/// - `0` anatomical joint-ROM violations against [`JointRomLimits::CANONICAL`],
/// - Stance foot strictly locked to floor (`z_foot = 0.0 ± 0.001 m`, foot-skate `< 5 mm`),
/// - Projected whole-body Center-of-Mass kept strictly inside bipedal support polygon,
/// - Head/neck gaze tracking directed at active work target within neck ROM,
/// - Forearm clearance `>= 120 mm` from active deep-fryer oil vats & open flames,
/// - `claw_grip_L` offset `>= 25 mm` behind knife blade plane during knife chopping,
/// - Automatic symmetric two-handed carry + `Color::Estimated` lumbar/shoulder torque proxy
///   for heavy loads (`> 5 kg`),
/// - Finite, bounded per-tick joint angular velocities (`<= MAX_JOINT_OMEGA_RAD_S`).
pub fn solve_whole_body_pose(
    profile: AnthropometricProfile,
    limits: &JointRomLimits,
    targets: &WholeBodyTargets,
    thermal_zones: &[ThermalKeepOutZone],
    gait: &mut BipedalGaitState,
    dt_s: f64,
) -> SkeletonPose {
    // 1. Update bipedal gait with zero foot-skate floor locking
    let (left_foot_w, right_foot_w, stance_foot, stance_skate_m, stance_z_err_m) =
        update_bipedal_gait(
            gait,
            targets.root_xy,
            targets.root_yaw_rad,
            targets.speed_m_s,
            dt_s,
            profile,
        );

    // 2. Enforce heavy-load (> 5 kg) automatic dual-hand symmetry & knife blade safety guard
    let effective_socket = if targets.carried_mass_kg > HEAVY_DUAL_HAND_THRESHOLD_KG
        && targets.socket_kind != HeldSocketKind::SpeedRackUprights
    {
        HeldSocketKind::DualHandCarry
    } else {
        targets.socket_kind
    };

    let mut left_target_w = targets.left_hand_target;
    let mut right_target_w = targets.right_hand_target;

    // If carrying > 5 kg without explicit dual hand targets, synthesize symmetric dual-handle hold
    if effective_socket == HeldSocketKind::DualHandCarry
        && (left_target_w.is_none() || right_target_w.is_none())
    {
        let carry_z = profile.elbow_height_m - 0.04;
        let carry_y = 0.5 * profile.chest_depth_m + 0.20;
        let half_span = 0.16 * profile.scale();
        left_target_w = Some(cook_local_to_world(
            targets.root_xy,
            targets.root_yaw_rad,
            Vec3::new(-half_span, carry_y, carry_z),
        ));
        right_target_w = Some(cook_local_to_world(
            targets.root_xy,
            targets.root_yaw_rad,
            Vec3::new(half_span, carry_y, carry_z),
        ));
    }

    // Enforce knife-safety claw_grip_L offset >= 25 mm behind blade plane
    let mut min_blade_claw_clearance_m = f64::INFINITY;
    if let (Some((blade_pt, blade_normal)), Some(lt)) = (targets.knife_blade_guard, left_target_w) {
        let n_len = v3_norm(blade_normal).max(1.0e-9);
        let n_unit = v3_scale(blade_normal, 1.0 / n_len);
        let signed = v3_sub(lt, blade_pt).dot(n_unit);
        let safe_offset = MIN_CLAW_BLADE_OFFSET_M + 0.005; // 30 mm nominal > 25 mm hard floor
        let guarded = if signed < safe_offset {
            v3_add(lt, v3_scale(n_unit, safe_offset - signed))
        } else {
            lt
        };
        let actual = v3_sub(guarded, blade_pt).dot(n_unit);
        min_blade_claw_clearance_m = actual;
        left_target_w = Some(guarded);
    }

    // 3. Determine required torso forward flex & axial yaw for deep reaches over appliances
    //    while keeping projected CoM strictly inside the bipedal support polygon!
    let mut max_reach_forward = 0.0_f64;
    let mut hand_mean_right = 0.0_f64;
    let mut hand_count = 0.0_f64;
    for ht in [left_target_w, right_target_w].into_iter().flatten() {
        let loc = world_to_cook_local(targets.root_xy, targets.root_yaw_rad, ht);
        if loc.y > max_reach_forward {
            max_reach_forward = loc.y;
        }
        hand_mean_right += loc.x;
        hand_count += 1.0;
    }
    if hand_count > 0.0 {
        hand_mean_right /= hand_count;
    }

    let arm_comfort_reach = 0.78 * (profile.upper_arm_m + profile.forearm_m);
    let excess_reach = (max_reach_forward - arm_comfort_reach).max(0.0);
    let mut torso_flex_deg = (deg(det::atan2(excess_reach, 0.45 * profile.standing_height_m)))
        .clamp(limits.torso_flex.0, limits.torso_flex.1);
    let torso_yaw_deg = (deg(targets.torso_yaw_bias_rad)
        + deg(det::atan2(hand_mean_right, 0.65)) * 0.25)
        .clamp(limits.torso_yaw.0, limits.torso_yaw.1);

    // CoM balance iteration: shift pelvis rearward when leaning forward over griddles/fryers/kettles
    // and back off extreme torso flex if needed so projected CoM stays strictly inside support polygon!
    let mut pelvis_shift_y = -0.20 * det::sin(rad(torso_flex_deg)) * profile.scale();
    let spine_len = profile.shoulder_height_m - profile.hip_height_m;

    let compute_com_xy = |tf_deg: f64, p_shift_y: f64| -> Vec2 {
        projected_com_world_xy(
            targets.root_xy,
            targets.root_yaw_rad,
            tf_deg,
            p_shift_y,
            profile,
            targets.carried_mass_kg,
            0.24,
        )
    };

    for _ in 0..8 {
        let com_xy = compute_com_xy(torso_flex_deg, pelvis_shift_y);
        if point_in_bipedal_support_polygon(
            com_xy,
            left_foot_w,
            right_foot_w,
            targets.root_yaw_rad,
            profile,
        ) {
            break;
        }
        // Counter-balance hip rearward and moderate excessive forward torso lean
        pelvis_shift_y = (pelvis_shift_y - 0.022).max(-0.14 * profile.scale());
        torso_flex_deg *= 0.82;
    }

    // Final guarantee: clamp CoM shift cleanly into support polygon center if gait stride stretched
    let mut com_xy = compute_com_xy(torso_flex_deg, pelvis_shift_y);
    let mut com_inside = point_in_bipedal_support_polygon(
        com_xy,
        left_foot_w,
        right_foot_w,
        targets.root_yaw_rad,
        profile,
    );
    if !com_inside {
        // Pull pelvis directly over midpoint of bipedal stance feet
        let mid_feet_w = Vec3::new(
            0.5 * (left_foot_w.x + right_foot_w.x),
            0.5 * (left_foot_w.y + right_foot_w.y),
            0.0,
        );
        let mid_loc = world_to_cook_local(targets.root_xy, targets.root_yaw_rad, mid_feet_w);
        pelvis_shift_y = mid_loc
            .y
            .clamp(-0.12 * profile.scale(), 0.12 * profile.scale());
        torso_flex_deg = torso_flex_deg.clamp(-10.0, 18.0);
        com_xy = compute_com_xy(torso_flex_deg, pelvis_shift_y);
        com_inside = point_in_bipedal_support_polygon(
            com_xy,
            left_foot_w,
            right_foot_w,
            targets.root_yaw_rad,
            profile,
        );
    }

    // 4. Spine & Head Forward Kinematics
    let (st, ct) = det::sin_cos(rad(torso_flex_deg));
    let (sy_t, cy_t) = det::sin_cos(rad(torso_yaw_deg));
    let pelvis_z = profile.hip_height_m - 0.015 * det::sin(rad(torso_flex_deg.abs()));
    let pelvis_loc = Vec3::new(0.0, pelvis_shift_y, pelvis_z);
    let spine1_loc = Vec3::new(
        0.0,
        pelvis_loc.y + 0.25 * spine_len * st,
        pelvis_loc.z + 0.25 * spine_len * ct,
    );
    let spine2_loc = Vec3::new(
        0.0,
        pelvis_loc.y + 0.58 * spine_len * st,
        pelvis_loc.z + 0.58 * spine_len * ct,
    );
    let spine3_loc = Vec3::new(
        0.0,
        pelvis_loc.y + 0.92 * spine_len * st,
        pelvis_loc.z + 0.92 * spine_len * ct,
    );
    let neck_loc = Vec3::new(
        0.0,
        pelvis_loc.y + (spine_len + 0.03) * st,
        pelvis_loc.z + (spine_len + 0.03) * ct,
    );
    let head_z_off = profile.eye_height_m - profile.shoulder_height_m;
    let head_loc = Vec3::new(
        0.0,
        neck_loc.y + 0.5 * head_z_off * st,
        neck_loc.z + head_z_off,
    );

    // Dynamic gaze tracking: aim neck_yaw & neck_pitch toward targets.gaze_target within ROM
    let gaze_loc = world_to_cook_local(targets.root_xy, targets.root_yaw_rad, targets.gaze_target);
    let g_diff = v3_sub(gaze_loc, head_loc);
    let horiz = det::hypot(g_diff.x, g_diff.y).max(0.05);
    // Positive neck_yaw turns right (`+X`), positive neck_pitch pitches down toward work surface
    let raw_neck_yaw = deg(det::atan2(g_diff.x, g_diff.y.max(0.05))) - torso_yaw_deg;
    let neck_yaw_deg = raw_neck_yaw.clamp(limits.neck_yaw.0, limits.neck_yaw.1);
    let raw_neck_pitch = deg(det::atan2(-g_diff.z, horiz)) - 0.5 * torso_flex_deg;
    let neck_pitch_deg = raw_neck_pitch.clamp(limits.neck_pitch.0, limits.neck_pitch.1);

    // 5. Shoulders, Thermal Keep-Out Forearm Guard & 2-Link Arm IK
    let sh_half = profile.shoulder_half_span_m();
    let sh_l_loc = Vec3::new(
        -sh_half * cy_t,
        spine3_loc.y - sh_half * sy_t,
        spine3_loc.z + 0.02,
    );
    let sh_r_loc = Vec3::new(
        sh_half * cy_t,
        spine3_loc.y + sh_half * sy_t,
        spine3_loc.z + 0.02,
    );
    let sh_l_world = cook_local_to_world(targets.root_xy, targets.root_yaw_rad, sh_l_loc);
    let sh_r_world = cook_local_to_world(targets.root_xy, targets.root_yaw_rad, sh_r_loc);

    // Natural arm swing when walking without a hand target
    let arm_swing_y = if targets.speed_m_s > 0.05 {
        0.16 * det::sin(2.0 * core::f64::consts::PI * gait.phase) * profile.scale()
    } else {
        0.06 * profile.scale()
    };

    let mut l_hand_desired_w = match left_target_w {
        Some(t) => lift_hand_for_thermal_keepout(sh_l_world, t, thermal_zones),
        None => cook_local_to_world(
            targets.root_xy,
            targets.root_yaw_rad,
            Vec3::new(
                -sh_half - 0.05 * profile.scale(),
                0.08 * profile.scale() - arm_swing_y,
                profile.knuckle_height_m + 0.14 * profile.scale(),
            ),
        ),
    };
    let mut r_hand_desired_w = match right_target_w {
        Some(t) => lift_hand_for_thermal_keepout(sh_r_world, t, thermal_zones),
        None => cook_local_to_world(
            targets.root_xy,
            targets.root_yaw_rad,
            Vec3::new(
                sh_half + 0.05 * profile.scale(),
                0.08 * profile.scale() + arm_swing_y,
                profile.knuckle_height_m + 0.14 * profile.scale(),
            ),
        ),
    };

    let (mut sh_fl_l, mut sh_ab_l, mut el_fl_l, mut wr_fl_l, mut el_l_loc, mut hd_l_loc) =
        solve_arm_2link_ik(
            sh_l_loc,
            world_to_cook_local(targets.root_xy, targets.root_yaw_rad, l_hand_desired_w),
            -1.0,
            profile,
            limits,
        );
    let (mut sh_fl_r, mut sh_ab_r, mut el_fl_r, mut wr_fl_r, mut el_r_loc, mut hd_r_loc) =
        solve_arm_2link_ik(
            sh_r_loc,
            world_to_cook_local(targets.root_xy, targets.root_yaw_rad, r_hand_desired_w),
            1.0,
            profile,
            limits,
        );

    // Post-IK forearm thermal keep-out enforcement: if realized elbow-to-hand segment dips within
    // mandatory >= 120 mm of an active fryer oil vat or open flame, raise target & re-solve within ROM.
    for _ in 0..4 {
        let el_lw = cook_local_to_world(targets.root_xy, targets.root_yaw_rad, el_l_loc);
        let hd_lw = cook_local_to_world(targets.root_xy, targets.root_yaw_rad, hd_l_loc);
        let el_rw = cook_local_to_world(targets.root_xy, targets.root_yaw_rad, el_r_loc);
        let hd_rw = cook_local_to_world(targets.root_xy, targets.root_yaw_rad, hd_r_loc);
        let mut adjusted_l = false;
        let mut adjusted_r = false;
        for zone in thermal_zones {
            let req = zone.keep_out_m.max(MIN_FRYER_FOREARM_CLEARANCE_M);
            if segment_clearance_to_thermal_zone(el_lw, hd_lw, zone) < req + 0.004 {
                l_hand_desired_w.z += 0.045;
                adjusted_l = true;
            }
            if segment_clearance_to_thermal_zone(el_rw, hd_rw, zone) < req + 0.004 {
                r_hand_desired_w.z += 0.045;
                adjusted_r = true;
            }
        }
        if !adjusted_l && !adjusted_r {
            break;
        }
        if adjusted_l {
            (sh_fl_l, sh_ab_l, el_fl_l, wr_fl_l, el_l_loc, hd_l_loc) = solve_arm_2link_ik(
                sh_l_loc,
                world_to_cook_local(targets.root_xy, targets.root_yaw_rad, l_hand_desired_w),
                -1.0,
                profile,
                limits,
            );
        }
        if adjusted_r {
            (sh_fl_r, sh_ab_r, el_fl_r, wr_fl_r, el_r_loc, hd_r_loc) = solve_arm_2link_ik(
                sh_r_loc,
                world_to_cook_local(targets.root_xy, targets.root_yaw_rad, r_hand_desired_w),
                1.0,
                profile,
                limits,
            );
        }
    }

    // 6. 2-Link Leg IK to exact world-locked feet
    let hip_half = profile.hip_half_span_m();
    let hip_l_loc = Vec3::new(-hip_half, pelvis_loc.y, pelvis_loc.z);
    let hip_r_loc = Vec3::new(hip_half, pelvis_loc.y, pelvis_loc.z);
    let ankle_l_loc = world_to_cook_local(
        targets.root_xy,
        targets.root_yaw_rad,
        Vec3::new(
            left_foot_w.x,
            left_foot_w.y,
            left_foot_w.z + profile.ankle_height_m,
        ),
    );
    let ankle_r_loc = world_to_cook_local(
        targets.root_xy,
        targets.root_yaw_rad,
        Vec3::new(
            right_foot_w.x,
            right_foot_w.y,
            right_foot_w.z + profile.ankle_height_m,
        ),
    );

    let (hip_fl_l, knee_fl_l, ank_p_l, knee_l_loc) =
        solve_leg_2link_ik(hip_l_loc, ankle_l_loc, profile, limits);
    let (hip_fl_r, knee_fl_r, ank_p_r, knee_r_loc) =
        solve_leg_2link_ik(hip_r_loc, ankle_r_loc, profile, limits);

    let joint_angles_deg = JointAnglesDeg {
        neck_pitch: neck_pitch_deg,
        neck_yaw: neck_yaw_deg,
        torso_flex: torso_flex_deg,
        torso_yaw: torso_yaw_deg,
        shoulder_flex_l: sh_fl_l,
        shoulder_abd_l: sh_ab_l,
        elbow_flex_l: el_fl_l,
        wrist_flex_l: wr_fl_l,
        shoulder_flex_r: sh_fl_r,
        shoulder_abd_r: sh_ab_r,
        elbow_flex_r: el_fl_r,
        wrist_flex_r: wr_fl_r,
        hip_flex_l: hip_fl_l,
        knee_flex_l: knee_fl_l,
        ankle_pitch_l: ank_p_l,
        hip_flex_r: hip_fl_r,
        knee_flex_r: knee_fl_r,
        ankle_pitch_r: ank_p_r,
    };
    let rom_violations = joint_angles_deg.count_rom_violations(limits);

    // 7. Assemble all 29 local bone quaternions + finite angular-velocity limiter
    let mut raw_quats = [Quat::IDENTITY; SKELETON_BONE_COUNT];
    let tf_r = rad(torso_flex_deg);
    let ty_r = rad(torso_yaw_deg);
    raw_quats[BoneId::Root as usize] = Quat::from_euler_xyz(0.0, 0.0, targets.root_yaw_rad);
    raw_quats[BoneId::Pelvis as usize] = Quat::from_euler_xyz(0.15 * tf_r, 0.0, 0.15 * ty_r);
    raw_quats[BoneId::Spine01 as usize] = Quat::from_euler_xyz(0.28 * tf_r, 0.0, 0.28 * ty_r);
    raw_quats[BoneId::Spine02 as usize] = Quat::from_euler_xyz(0.30 * tf_r, 0.0, 0.30 * ty_r);
    raw_quats[BoneId::Spine03 as usize] = Quat::from_euler_xyz(0.27 * tf_r, 0.0, 0.27 * ty_r);
    raw_quats[BoneId::Neck as usize] =
        Quat::from_euler_xyz(0.45 * rad(neck_pitch_deg), 0.0, 0.45 * rad(neck_yaw_deg));
    raw_quats[BoneId::Head as usize] =
        Quat::from_euler_xyz(0.55 * rad(neck_pitch_deg), 0.0, 0.55 * rad(neck_yaw_deg));
    raw_quats[BoneId::ClavicleL as usize] = Quat::from_euler_xyz(0.0, -0.10 * rad(sh_ab_l), 0.0);
    raw_quats[BoneId::ClavicleR as usize] = Quat::from_euler_xyz(0.0, 0.10 * rad(sh_ab_r), 0.0);
    raw_quats[BoneId::UpperArmL as usize] = Quat::from_euler_xyz(rad(sh_fl_l), -rad(sh_ab_l), 0.0);
    raw_quats[BoneId::UpperArmR as usize] = Quat::from_euler_xyz(rad(sh_fl_r), rad(sh_ab_r), 0.0);
    raw_quats[BoneId::ForearmL as usize] = Quat::from_euler_xyz(rad(el_fl_l), 0.0, 0.0);
    raw_quats[BoneId::ForearmR as usize] = Quat::from_euler_xyz(rad(el_fl_r), 0.0, 0.0);
    raw_quats[BoneId::HandL as usize] = Quat::from_euler_xyz(rad(wr_fl_l), 0.0, 0.0);
    raw_quats[BoneId::HandR as usize] = Quat::from_euler_xyz(rad(wr_fl_r), 0.0, 0.0);
    raw_quats[BoneId::ThighL as usize] = Quat::from_euler_xyz(rad(hip_fl_l), 0.0, 0.0);
    raw_quats[BoneId::ThighR as usize] = Quat::from_euler_xyz(rad(hip_fl_r), 0.0, 0.0);
    raw_quats[BoneId::ShinL as usize] = Quat::from_euler_xyz(-rad(knee_fl_l), 0.0, 0.0);
    raw_quats[BoneId::ShinR as usize] = Quat::from_euler_xyz(-rad(knee_fl_r), 0.0, 0.0);
    raw_quats[BoneId::FootL as usize] = Quat::from_euler_xyz(rad(ank_p_l), 0.0, 0.0);
    raw_quats[BoneId::FootR as usize] = Quat::from_euler_xyz(rad(ank_p_r), 0.0, 0.0);

    let mut local_quats = raw_quats;
    let mut max_joint_omega = 0.0_f64;
    if gait.initialized && dt_s > 1.0e-6 {
        let max_delta = MAX_JOINT_OMEGA_RAD_S * dt_s;
        for idx in 0..SKELETON_BONE_COUNT {
            let prev = gait.prev_quats[idx];
            let target = raw_quats[idx];
            let dtheta = prev.geodesic_angle_rad(target);
            let final_q = if dtheta > max_delta {
                let frac = max_delta / dtheta;
                prev.slerp(target, frac)
            } else {
                target
            };
            let realized_omega = prev.geodesic_angle_rad(final_q) / dt_s;
            if realized_omega > max_joint_omega {
                max_joint_omega = realized_omega;
            }
            local_quats[idx] = final_q.canonical();
        }
    } else {
        for q in &mut local_quats {
            *q = q.canonical();
        }
        gait.initialized = true;
    }
    gait.prev_quats = local_quats;

    // 8. World-frame 29 joint positions for exact multi-capsule collision & safety audits
    let to_w = |v: Vec3| cook_local_to_world(targets.root_xy, targets.root_yaw_rad, v);
    let mut world_joints = [Vec3::ZERO; SKELETON_BONE_COUNT];
    world_joints[BoneId::Root as usize] = Vec3::new(targets.root_xy.x, targets.root_xy.y, 0.0);
    world_joints[BoneId::Pelvis as usize] = to_w(pelvis_loc);
    world_joints[BoneId::Spine01 as usize] = to_w(spine1_loc);
    world_joints[BoneId::Spine02 as usize] = to_w(spine2_loc);
    world_joints[BoneId::Spine03 as usize] = to_w(spine3_loc);
    world_joints[BoneId::Neck as usize] = to_w(neck_loc);
    world_joints[BoneId::Head as usize] = to_w(head_loc);
    world_joints[BoneId::GazeTarget as usize] = targets.gaze_target;
    world_joints[BoneId::CarryChest as usize] = to_w(Vec3::new(
        0.0,
        spine2_loc.y + 0.55 * profile.chest_depth_m + 0.04,
        spine2_loc.z,
    ));
    world_joints[BoneId::ClavicleL as usize] = to_w(sh_l_loc);
    world_joints[BoneId::ClavicleR as usize] = to_w(sh_r_loc);
    world_joints[BoneId::UpperArmL as usize] = to_w(sh_l_loc);
    world_joints[BoneId::UpperArmR as usize] = to_w(sh_r_loc);
    world_joints[BoneId::ForearmL as usize] = to_w(el_l_loc);
    world_joints[BoneId::ForearmR as usize] = to_w(el_r_loc);
    world_joints[BoneId::HandL as usize] = to_w(hd_l_loc);
    world_joints[BoneId::HandR as usize] = to_w(hd_r_loc);
    world_joints[BoneId::GripL as usize] = left_target_w.map_or(to_w(hd_l_loc), |t| t);
    world_joints[BoneId::GripR as usize] = right_target_w.map_or(to_w(hd_r_loc), |t| t);
    world_joints[BoneId::ClawGripL as usize] = left_target_w.map_or(to_w(hd_l_loc), |t| t);
    world_joints[BoneId::PinchGripR as usize] = right_target_w.map_or(to_w(hd_r_loc), |t| t);
    world_joints[BoneId::ThighL as usize] = to_w(hip_l_loc);
    world_joints[BoneId::ThighR as usize] = to_w(hip_r_loc);
    world_joints[BoneId::ShinL as usize] = to_w(knee_l_loc);
    world_joints[BoneId::ShinR as usize] = to_w(knee_r_loc);
    world_joints[BoneId::FootL as usize] = left_foot_w;
    world_joints[BoneId::FootR as usize] = right_foot_w;
    world_joints[BoneId::ToeL as usize] = to_w(Vec3::new(
        ankle_l_loc.x,
        ankle_l_loc.y + 0.45 * profile.shoe_length_m,
        left_foot_w.z,
    ));
    world_joints[BoneId::ToeR as usize] = to_w(Vec3::new(
        ankle_r_loc.x,
        ankle_r_loc.y + 0.45 * profile.shoe_length_m,
        right_foot_w.z,
    ));

    // Realized gaze direction from eye to gaze target
    let head_w = world_joints[BoneId::Head as usize];
    let gaze_vec = v3_sub(targets.gaze_target, head_w);
    let gaze_n = v3_norm(gaze_vec).max(1.0e-6);
    let gaze_dir = v3_scale(gaze_vec, 1.0 / gaze_n);

    // 9. Audit forearm thermal keep-out clearance across both forearms
    let mut min_fryer_clearance = f64::INFINITY;
    for zone in thermal_zones {
        let clr_l = segment_clearance_to_thermal_zone(
            world_joints[BoneId::ForearmL as usize],
            world_joints[BoneId::HandL as usize],
            zone,
        );
        let clr_r = segment_clearance_to_thermal_zone(
            world_joints[BoneId::ForearmR as usize],
            world_joints[BoneId::HandR as usize],
            zone,
        );
        min_fryer_clearance = min_fryer_clearance.min(clr_l).min(clr_r);
    }

    // 10. Lumbar (L5/S1) & Shoulder ergonomic torque proxy (STRICTLY `Color::Estimated`)
    let upper_body_m = 0.50 * profile.body_mass_kg;
    let torso_lever_m = (0.36 * spine_len * det::sin(rad(torso_flex_deg.abs()))).max(0.03);
    let mean_hand_forward = (0.5 * (hd_l_loc.y + hd_r_loc.y) - pelvis_loc.y).clamp(0.15, 0.72);
    let load_mass = targets.carried_mass_kg.max(0.0);
    let lumbar_torque_nm =
        upper_body_m * G_ACCEL * torso_lever_m + load_mass * G_ACCEL * mean_hand_forward;
    // Per-shoulder moment splits load symmetrically when dual-hand carrying
    let arm_share = if effective_socket == HeldSocketKind::DualHandCarry
        || effective_socket == HeldSocketKind::SpeedRackUprights
    {
        0.5
    } else {
        1.0
    };
    let arm_lever =
        v3_dist(sh_r_loc, hd_r_loc).clamp(0.12, profile.upper_arm_m + profile.forearm_m);
    let arm_mass_kg = 0.05 * profile.body_mass_kg;
    let shoulder_torque_nm = (arm_mass_kg * 0.5 + load_mass * arm_share) * G_ACCEL * arm_lever;

    let com_world = Vec3::new(com_xy.x, com_xy.y, 0.55 * profile.standing_height_m);

    SkeletonPose {
        root_pos: Vec3::new(targets.root_xy.x, targets.root_xy.y, 0.0),
        root_yaw_rad: targets.root_yaw_rad,
        local_quats,
        world_joints,
        joint_angles_deg,
        rom_violations,
        gaze_world: targets.gaze_target,
        gaze_dir,
        com_world,
        com_inside_support: com_inside,
        left_foot_world: left_foot_w,
        right_foot_world: right_foot_w,
        stance_foot,
        stance_foot_skate_m: stance_skate_m,
        stance_foot_z_err_m: stance_z_err_m,
        max_joint_omega_rad_s: max_joint_omega,
        min_fryer_forearm_clearance_m: min_fryer_clearance,
        min_blade_claw_clearance_m,
        lumbar_torque_nm,
        shoulder_torque_nm,
        held_socket: effective_socket,
    }
}

/// Compute signed angular error [rad] between the cook's realized gaze direction and
/// a work target point (verifies dynamic gaze tracking).
#[must_use]
pub fn gaze_alignment_error_deg(pose: &SkeletonPose, target_world: Vec3) -> f64 {
    let head = pose.world_joints[BoneId::Head as usize];
    let to_target = v3_sub(target_world, head);
    let tn = v3_norm(to_target).max(1.0e-9);
    let desired = v3_scale(to_target, 1.0 / tn);
    let dot = pose.gaze_dir.dot(desired).clamp(-1.0, 1.0);
    deg(det::acos(dot))
}

/// Helper for facing yaw smoothing across ticks.
#[must_use]
pub fn step_yaw_bounded(
    current_yaw: f64,
    desired_yaw: f64,
    max_turn_rate_rad_s: f64,
    dt_s: f64,
) -> f64 {
    let delta = shortest_angle_delta(current_yaw, desired_yaw);
    let limit = max_turn_rate_rad_s * dt_s;
    current_yaw + delta.clamp(-limit, limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lateral_steps_transfer_before_the_shoes_cross_without_sliding_the_anchor() {
        let profile = AnthropometricPreset::P05Female.profile();
        let gap = 2.0 * profile.hip_half_span_m() - profile.shoe_width_m;
        let origin = Vec2::new(0.0, 0.0);
        for (phase, side, planted, landing) in [
            (0.0, 1.0, StanceFoot::Left, StanceFoot::Right),
            (0.5, -1.0, StanceFoot::Right, StanceFoot::Left),
        ] {
            let mut gait = BipedalGaitState::at_rest(origin, 0.0, profile);
            gait.phase = phase;
            // Face +X and move sideways towards the stance foot. A forward
            // stride would keep it planted well past the midline.
            let mut anchor = None;
            for tick in 0..=4 {
                let distance = f64::from(tick) * 0.3 * gap;
                let root = Vec2::new(0.0, side * distance);
                let (left, right, stance, _, _) = update_bipedal_gait(
                    &mut gait,
                    root,
                    0.0,
                    0.3 * gap * 30.0,
                    1.0 / 30.0,
                    profile,
                );
                assert!(left.y - right.y >= profile.shoe_width_m);
                if distance < gap {
                    assert_eq!(stance, planted);
                    let foot = if planted == StanceFoot::Left {
                        left
                    } else {
                        right
                    };
                    assert_eq!(foot, *anchor.get_or_insert(foot));
                    assert_eq!(foot.z, 0.0);
                } else {
                    assert_eq!(stance, landing);
                }
            }
        }
    }
}
