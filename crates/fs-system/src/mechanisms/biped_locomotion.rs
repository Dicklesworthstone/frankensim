//! Owner-composed Unitree G1 walking objective for the browser flagship.
//!
//! This L6 module is orchestration, not a robot-math island. The source-bound
//! model, 5,040-D feature map, residual policy, kinematics, and articulated-body
//! solve come from `fs-mbd`; `fs-ga` owns every pose/twist/wrench operation;
//! `fs-time` advances the base on SE(3); `fs-contact` supplies the compliant
//! normal law; and `fs-tribo` supplies dry friction. This module only declares
//! the experiment, composes those receipts in a fixed order, and scores the
//! resulting trajectory.

#![allow(missing_docs)]

use core::fmt;

use super::joint_stops::JointStops;
use fs_contact::normal_patch::{
    ApplicabilityInput, ApplicabilityLimits, InputUncertainty, NormalPatchGeometry,
    NormalPatchIdentity, NormalPatchLaw, NormalPatchReceipt, NormalPatchRequest,
};
use fs_ga::{Se3, Twist, Vec3, Wrench};
use fs_math::det;
use fs_mbd::articulated::tree_sparse::TreeBoundary;
use fs_mbd::articulated::{
    ArticulatedWorkspace, BaseState, FreeFloatingBaseState, forward_kinematics,
    forward_kinematics_into, free_floating_forward_dynamics_into,
};
use fs_mbd::articulated_contacts::compliant::CompliantPointContact;
use fs_mbd::robot_models::{
    CatalogRobotModel, G1_MODEL_ACTUATORS, G1_POLICY_ACTUATORS, G1_POLICY_DIMENSION,
    G1_POLICY_FEATURES_PER_ACTUATOR, G1PolicyObservation, G1ResidualPolicy, g1_policy_phase_basis,
    unitree_g1_29dof,
};
use fs_scene::{BodyRole, SceneBody, StaticScene};

mod controller;

// The governor acts only on the joints. Let the six unconstrained base
// coordinates react to those impulses before advancing either part of the pose.
type SpeedGovernor<'a> = JointStops<'a, { 6 + G1_MODEL_ACTUATORS }>;

fn limit_joint_speeds(
    governor: &mut SpeedGovernor<'_>,
    position: &[f64; G1_MODEL_ACTUATORS],
    base: &mut Twist,
    velocity: &mut [f64; G1_MODEL_ACTUATORS],
    workspace: &mut ArticulatedWorkspace,
    cx: &fs_exec::Cx<'_>,
) -> Result<(), G1WalkingError> {
    let mut rates = [0.0; 6 + G1_MODEL_ACTUATORS];
    rates[..6].copy_from_slice(&base.to_array());
    rates[6..].copy_from_slice(velocity);
    governor
        .resolve(position, &mut rates, None, workspace, cx)
        .map_err(G1WalkingError::Controller)?;
    *base = Twist::new(
        Vec3::new(rates[0], rates[1], rates[2]),
        Vec3::new(rates[3], rates[4], rates[5]),
    );
    velocity.copy_from_slice(&rates[6..]);
    Ok(())
}

// ─── Learned-policy hook (PPO bridge; used by the fs-g1-train adapter) ───

/// Observation dimensionality of the flattened G1 policy observation:
/// 15 joint positions + 15 joint velocities + 3 gravity + 3 angular
/// velocity + 3 velocity error + 2 contacts + 1 phase.
pub const G1_LEARNED_OBS_DIMS: usize = 42;

/// PPO transition data for one learned rollout episode. The rewards are
/// the RL shaping signal (survival + forward progress − penalties); the
/// CMA-ES evaluation objective in [`G1WalkingReceipt`] remains the
/// separate evaluation metric.
#[derive(Debug, Clone)]
pub struct EpisodeTrace {
    pub rewards: Vec<f32>,
    /// True when the step ended in a terminal guard (fall).
    pub done: Vec<bool>,
    pub completed_steps: usize,
    pub termination: G1TerminationReason,
    pub objective: f64,
}

impl Default for EpisodeTrace {
    fn default() -> Self {
        Self {
            rewards: Vec::new(),
            done: Vec::new(),
            completed_steps: 0,
            termination: G1TerminationReason::Horizon,
            objective: 0.0,
        }
    }
}

/// Anything that can drive the 29-DoF G1 rollout step-by-step (per-step
/// observation → 15-dimensional controlled-joint residual action). Implemented by the
/// fs-g1-train transformer adapter behind the `g1-learned` feature.
pub trait LearnedG1Policy {
    /// Observe, act, return the executed 15-dimensional residual action.
    fn act(&mut self, obs: &G1PolicyObservation, step: usize) -> [f64; G1_POLICY_ACTUATORS];
}

/// Flatten the kernel-owned observation into the transformer's input
/// order (f32).
#[must_use]
pub fn flatten_observation(obs: &G1PolicyObservation) -> [f32; G1_LEARNED_OBS_DIMS] {
    let mut out = [0.0f32; G1_LEARNED_OBS_DIMS];
    let mut k = 0usize;
    for v in obs.joint_position_rad.iter() {
        out[k] = *v as f32;
        k += 1;
    }
    for v in obs.joint_velocity_rad_per_s.iter() {
        out[k] = *v as f32;
        k += 1;
    }
    for v in [
        obs.gravity_direction_body.x,
        obs.gravity_direction_body.y,
        obs.gravity_direction_body.z,
    ] {
        out[k] = v as f32;
        k += 1;
    }
    for v in [
        obs.angular_velocity_body_rad_per_s.x,
        obs.angular_velocity_body_rad_per_s.y,
        obs.angular_velocity_body_rad_per_s.z,
    ] {
        out[k] = v as f32;
        k += 1;
    }
    for v in [
        obs.target_velocity_error_body_m_per_s.x,
        obs.target_velocity_error_body_m_per_s.y,
        obs.target_velocity_error_body_m_per_s.z,
    ] {
        out[k] = v as f32;
        k += 1;
    }
    out[k] = f32::from(u8::from(obs.foot_contact[0]));
    out[k + 1] = f32::from(u8::from(obs.foot_contact[1]));
    out[k + 2] = obs.phase_rad as f32;
    out
}

use fs_time::{RenormPolicy, se3_exp_step_renorm};
use fs_tribo::{
    ContactFrame, FrictionLaw, InputAuthority, InterfaceMedium, InterfaceSystemRef, TangentialSlip,
};
/// Arm swing starts after this fixed settling time, in seconds. The nominal
/// 1.55 Hz calibration defines these times; changing gait frequency does not.
pub const ARM_SWING_GATE_START_S: f64 = 1.0 / (2.0 * 1.55);
/// Arm swing reaches full amplitude at this fixed physical time, in seconds.
pub const ARM_SWING_GATE_END_S: f64 = 3.0 / (2.0 * 1.55);

/// Smoothstep used by the physical shoulder/elbow controller.
#[must_use]
pub fn arm_swing_scale(time_s: f64) -> f64 {
    let t = ((time_s - ARM_SWING_GATE_START_S) / (ARM_SWING_GATE_END_S - ARM_SWING_GATE_START_S))
        .clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Stable identity of the owner-composed walking experiment.
pub const G1_WALKING_MODEL_ID: &str = "fs-cmaes/g1-walking-owner-composition-v12";
/// Pelvis plus all 29 actuated links retained by the source-bound mode-11 catalog.
pub const G1_LINK_COUNT: usize = 30;
/// Scalar pose words per link: translation xyz followed by quaternion wxyz.
pub const G1_LINK_POSE_WORDS: usize = 7;

const LEFT_FOOT_LINK: usize = 6;
const RIGHT_FOOT_LINK: usize = 12;
// The source catalog deliberately omits visual/collision meshes, so the
// experiment owns a small, explicit support footprint instead of pretending
// that one point under each ankle represents a foot. The four equal-height
// points form the only admitted ground patches; their moments are accumulated
// onto the source foot link before the articulated-body solve.
const FOOT_CONTACT_POINTS_BODY_M: [Vec3; 4] = [
    Vec3 {
        x: -0.045,
        y: -0.035,
        z: -0.032,
    },
    Vec3 {
        x: -0.045,
        y: 0.035,
        z: -0.032,
    },
    Vec3 {
        x: 0.095,
        y: -0.035,
        z: -0.032,
    },
    Vec3 {
        x: 0.095,
        y: 0.035,
        z: -0.032,
    },
];
const GRAVITY_WORLD_M_PER_S2: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: -9.806_65,
};
const TWO_PI: f64 = 2.0 * core::f64::consts::PI;
const MAX_CONTACT_INDENTATION_M: f64 = 0.035;
const FOOT_EFFECTIVE_RADIUS_M: f64 = 0.035;
const FOOT_REDUCED_MODULUS_PA: f64 = 2.0e6;
const MINIMUM_UPRIGHT_HEIGHT_M: f64 = 0.55;
const MINIMUM_UPRIGHT_GRAVITY_Z: f64 = -0.866_025_403_784_438_6;
const GAIT_SWITCH_WINDOW: f64 = 0.20;
const TARGET_SWING_CLEARANCE_M: f64 = 0.055;
const POSTURE_HEIGHT_SCALE_M: f64 = 0.12;
const POSTURE_TILT_SINE_SCALE: f64 = 0.35;
const LATERAL_POSITION_SCALE_M: f64 = 0.15;
const HEADING_SINE_SCALE: f64 = 0.35;
// Survival is lexicographically primary for this walking experiment. The
// secondary physical shaping score is smoothly bounded below half of one
// horizon-step charge, so one additional survived step dominates every
// possible difference between shaping scores.
const UNCOMPLETED_STEP_PENALTY: f64 = 1_000.0;
const SHAPING_SCORE_LIMIT: f64 = 400.0;
const SHAPING_SCORE_SCALE: f64 = 200.0;

// Walking shaping weights.
//
// Measured at the curriculum seed, the pre-v069 weights spent 79% of the
// objective on contact-schedule matching and 7.8% on speed, with no forward
// progress reward at all -- only a backward penalty. A 300-generation study
// confirmed the consequence: the objective improved 1.32 -> -11.94 while the
// distance walked FELL from 0.329 m to 0.260 m. The search was correct; it was
// being asked to keep time, not to travel.
const WALK_SPEED_WEIGHT: f64 = 60.0;
const WALK_CONTACT_WEIGHT: f64 = 60.0;
/// Reward for covering the commanded distance, capped so a forward dive that
/// overshoots cannot buy more credit than arriving does.
///
/// Swept against DISTANCE rather than the objective, which is the only honest
/// way to tune a weight that decides what distance is worth. With NO obstacles
/// declared, at 200 generations from the same seat: 120 -> 0.700 m,
/// 200 -> 0.736 m, 300 -> 0.734 m while sliding 22% further per metre.
///
/// 200 was shipped on that evidence and reverted, because the sweep was run in
/// a configuration the site does not use. The browser declares 48 house
/// keep-out boxes, and measured there the reward that wins the bare sweep
/// LOSES: 0.61 m at generation 410 against 0.66 m by generation 192 for this
/// value. A weight tuned without the obstacles does not transfer to a search
/// that has them, so this stays at the value measured where it actually runs.
/// Re-tuned in exactly that sweep (zz_g1_shipped_roster_study, which carries
/// the 48 bodies the browser declares), and 120 held: at generation 320,
/// 120 -> 0.673 m, 160 -> 0.682 m, 200 -> 0.588 m, and 120 is far ahead earlier
/// (0.681 m by generation 128 against 0.467 m for 160). The roster study also
/// reproduces the shipped regression the bare sweep hid — 200 loses 13% here,
/// matching what the browser measured — which is the evidence that it is the
/// harness to trust for this weight.
const WALK_PROGRESS_REWARD: f64 = 120.0;
const WALK_PROGRESS_CAP: f64 = 1.25;
// Per-step survival bonus (cmaes-pvz, v068): a small reward per survived step
// inside the same objective, so the optimizer cannot game a single rollup by
// collapsing early. Bounded to ~half the full horizon by design
// (0.4 * 720 ≈ 288, below SHAPING_SCORE_LIMIT).
const SURVIVAL_BONUS_PER_STEP: f64 = 0.4;
/// Allowed sphere penetration into obstacles before the guard fires [m].
/// Per-step body motion is ~6 mm (bounded speeds x 1/480 s), so the first
/// violating step detects penetration within millimeters of contact.
const BODY_OBSTACLE_SKIN_M: f64 = 0.01;
/// Overlap tolerated with a declared support surface before it counts as
/// sinking through it [m]. Generous next to the keep-out skin because the
/// collider spheres sit at joint origins and are a coarse proxy for the
/// limb around them; it is still two orders of magnitude tighter than the
/// quarter-metre burial this guard exists to refuse.
const SUPPORT_SURFACE_SKIN_M: f64 = 0.06;
const MAX_BONUSED_STEPS: f64 = 720.0;
const SURVIVAL_BONUS_LIMIT: f64 = SURVIVAL_BONUS_PER_STEP * MAX_BONUSED_STEPS;
/// Maximum admitted total flight time for the published 1.5 s walking
/// curriculum. Longer aerial intervals are treated as jumping, not walking.
#[cfg(test)]
const MAX_CURRICULUM_FLIGHT_S: f64 = 0.10;
/// Peak height of the disclosed smooth challenge terrain [m].
pub const G1_TERRAIN_AMPLITUDE_M: f64 = 0.008;
/// Longitudinal spatial frequency of the disclosed terrain [rad/m].
pub const G1_TERRAIN_WAVENUMBER_RAD_PER_M: f64 = 2.4;
/// Start of the deterministic lateral push pulse [s].
pub const G1_PUSH_START_S: f64 = 0.55;
/// End of the deterministic lateral push pulse [s].
pub const G1_PUSH_END_S: f64 = 0.70;
/// Peak of the smooth half-sine lateral push [N].
pub const G1_PUSH_PEAK_FORCE_N: f64 = 24.0;
const RECOVERY_TILT_SINE: f64 = 0.10;
const RECOVERY_ANGULAR_SPEED_RAD_PER_S: f64 = 0.35;
const RECOVERY_HEIGHT_ERROR_M: f64 = 0.055;
const ARM_SWING_AMPLITUDE_RAD: f64 = 0.30;
const ARM_ROLL_DAMPING_TARGET_S: f64 = 0.10;
// v069 (cmaes-zi6): the v067 whole-body catalog adds arms/head/hands as
// integrated dynamic bodies. The v066 16-link model had the same 0.30 rad
// arm-swing reflex but those joints were display-only, so the swing cost
// nothing physically. On the 30-link catalog the swing injects ~12 kg of
// upper-body inertia that the disclosed curriculum was not calibrated for,
// pushing the standing prior and the 105-coordinate curriculum off-balance
// during the first gait cycle. Gate the swing on a smoothstep that engages
// only after the stabilizer has had a full cycle to settle:
//   swing_scale(time_s) = smoothstep(cycle_period / 2, cycle_period * 1.5, time_s)
// i.e. arms stay quiet through the balance phase (0..1 cycle) and ramp in
// The balance bootstrap stays separate from the walking curriculum. A walking
// retune is not allowed to silently replace the bias used by Balance-task
// evaluation or learned-policy seam tests.
const G1_STABILIZING_BIAS_MEAN: [f64; G1_POLICY_ACTUATORS] = [
    -0.088_357_745_771_314_22,
    -0.603_296_347_426_048_8,
    -0.214_763_739_300_847_86,
    0.032_825_314_911_039_856,
    0.052_714_458_321_082_125,
    0.350_591_085_810_838_1,
    -0.175_920_405_561_351_52,
    0.123_194_408_441_672_5,
    0.060_557_172_266_972_95,
    0.127_514_536_828_087_75,
    0.547_336_803_471_925,
    -0.760_283_195_913_984_6,
    -0.110_441_078_060_437_3,
    0.040_532_194_494_341_74,
    -0.860_483_620_894_292_5,
];

// v073 -> n7kbk refresh: source-bound walking bias for the 30-link whole-body
// catalog, originally calibrated by `recalibrate_mode_11_curriculum` (seeds
// 0x47315060..0x47315063, 120/140/180/220 gens, sigma 0.08/0.055/0.04/0.025,
// polished with seed 0x47315064), then warm-start re-polished jointly on
// `[Flat, TerrainAndPush]` (2-phase full CMA-ES, pop=24, 90+90 gens,
// sigma=0.025 -> 0.00625, seeds 0x47317413 / 0x47307413, unified dual-env
// lexicographic violation penalty toward d>=0.32 m, flight<=0.09375 s,
// lateral<=0.46 m*s, heading<=0.94 rad*s) after compensated arithmetic updates
// in `fs-ga` (`dc6a8bfef6`) and `fs-mbd` (`d887acfdae`) shifted sub-1e-16
// rounding along the 720-step explicit rollout (`frankensim-n7kbk`).
//
// n7kbk follow-up after the foot slip projection and owner arithmetic changes.
// Full CMA-ES starting from the 105 coefficients at 5130fc6e27, ordered
// bias/phase/feedback. Seed 0x4731_7417, population 16, sigma 0.00625,
// budget 576 evaluations. First jointly feasible sample at generation 16.
// Minimize the sum over TerrainAndPush and Flat of positive violations:
// (0.30 - distance) + 5*(flight - 0.09792) + (lateral - 0.5) + (heading - 1).
// Add 1 for no single support and 0.25 + (720 - steps)/720 for non-horizon.
// Native calibration reached 720 steps on both: Flat 0.30185 m, flight
// 0.06458 s, TerrainAndPush 0.32636 m, flight 0.07708 s. These are training
// cases. The larger >1.0 m / >0.5 m/s target remains unmet.
const G1_WALKING_BIAS_MEAN: [f64; G1_POLICY_ACTUATORS] = [
    -0.15287486162142258,
    -0.7744675209901085,
    0.05383238652611414,
    0.12577091959019573,
    -0.35467535494208474,
    1.1433914753028964,
    -0.0002885020880601665,
    0.3591546699849339,
    0.19453508611144726,
    0.8567555100660079,
    0.9587762858068316,
    -0.955828220974584,
    0.114196557088768,
    0.5599960213449826,
    -0.6871831672027672,
];

// Periodic gait phase weights from the dual-environment curriculum refresh.
// Values are actuator-major [sin(phi), cos(phi)].
const G1_WALKING_PHASE_MEAN: [f64; 2 * G1_POLICY_ACTUATORS] = [
    0.6639906568426779,
    0.46359264310551457,
    -0.07120367778579158,
    0.7488493148211316,
    -1.1099793082787683,
    -1.0907875012639194,
    -0.3033872151946726,
    -0.7123132882286949,
    -0.24295606546747725,
    -0.7709544098061814,
    -0.28817795994406076,
    0.1828740297380359,
    -0.8563265255023295,
    0.18168719664806274,
    0.018320036718281845,
    -0.17187575585431022,
    0.8680753291210941,
    0.9384578740975656,
    -1.3193364338444575,
    -0.8027855212538317,
    -1.1193683865447237,
    -0.9874513284333515,
    -0.9393001809788892,
    0.1745062369824264,
    -0.05278575036213272,
    0.12192748781817828,
    -0.649477376747973,
    0.631250881387351,
    0.1800941163523819,
    -0.23615598966245435,
];

// Balance-feedback coordinates from the dual-environment curriculum refresh.
// Values are actuator-major [gravity-x, gravity-y, angular-velocity-x,
// angular-velocity-y], each on the owner's constant phase basis.
const G1_WALKING_FEEDBACK_MEAN: [f64; 4 * G1_POLICY_ACTUATORS] = [
    -0.7894377867819257,
    -0.7176749272450247,
    -0.19917858483340292,
    1.4922048346815278,
    -1.3420518071947058,
    -0.10349206053347591,
    0.43798715332182847,
    -0.9160787378956361,
    -0.1900967637419364,
    -1.1759475355725533,
    0.06610702940110802,
    -0.4595880917548623,
    0.23581726215797952,
    0.6273942969992219,
    1.0955633361375063,
    -0.715365041742407,
    0.15761680469494596,
    -1.1318572334729853,
    0.18667100602203598,
    0.7300492279893989,
    0.3724065526314309,
    -1.3663195154861298,
    1.807821947287657,
    -0.4617291272150513,
    0.5593827287399961,
    -0.7198455311703608,
    1.0298277671302645,
    -0.48838656500240707,
    -1.4261830978149186,
    -0.1982235072965408,
    0.7360728648784027,
    -0.4483784272484234,
    0.22777774204319323,
    0.2838021441748827,
    -0.48498133892444395,
    1.5218951779172893,
    1.1067036840551552,
    -0.6825593260291851,
    0.9306338977273161,
    -0.6126057796528668,
    -0.9619171749415986,
    -1.3596774771128433,
    0.3242363790120628,
    0.9075902391793629,
    -0.08289554989168227,
    0.8437767843552784,
    -0.3248086983892475,
    0.535683520762523,
    -1.0344110736570724,
    -0.5823829629200175,
    0.8395169804522671,
    -0.40646621914546327,
    0.9304596814154673,
    0.45758472249681703,
    -0.5251470221706287,
    0.2824896203108332,
    -0.8543082041909873,
    -0.40728441362828544,
    1.3074259033127873,
    -1.3802679212715963,
];

// The standing PD controller must leave enough owner-model motor authority for
// a black-box policy to bend a swing knee and unload a foot. The earlier 0.32
// fraction could not overcome the knee posture gain over a useful excursion.
// The current stabilizing biases and walking curriculum were calibrated under
// this 0.65 envelope; changing it requires a fresh owner-physics retune.
const RESIDUAL_EFFORT_FRACTION: f64 = 0.65;

/// Declared curriculum task. Balance and walking are different black-box
/// objectives and are never silently mixed under one receipt.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum G1Task {
    /// Track zero velocity while upright in double support.
    Balance = 0,
    /// Track alternating support and swing clearance without translation.
    Stepping = 1,
    /// Track forward speed and the alternating-support gait schedule.
    Walking = 2,
}

/// Fixed environment challenge, separate from the mutable policy coordinates.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum G1Challenge {
    /// Horizontal ground with no external perturbation.
    Flat = 0,
    /// Smooth height field plus one disclosed deterministic lateral push.
    TerrainAndPush = 1,
}

/// Owner-layout 5,040-D mean learned by the disclosed deterministic balance
/// bootstrap. This is initialization data, not a hidden controller: 5,025
/// coordinates remain exactly zero and CMA-ES may change every coordinate.
#[must_use]
pub fn g1_stabilizing_policy_mean() -> [f64; G1_POLICY_DIMENSION] {
    let mut policy = [0.0; G1_POLICY_DIMENSION];
    for (actuator, bias) in G1_STABILIZING_BIAS_MEAN.iter().copied().enumerate() {
        policy[actuator * G1_POLICY_FEATURES_PER_ACTUATOR] = bias;
    }
    policy
}

/// Disclosed owner-layout walking curriculum mean used to initialize the live
/// 5,040-D scalable-CMA refinement. Exactly 105 coordinates are nonzero: 15
/// standing biases, 30 periodic gait weights, and 60 pelvis-state feedback
/// weights. This is initialization data, not a hidden trajectory or browser
/// controller; every owner policy coordinate remains mutable by CMA.
#[must_use]
pub fn g1_walking_curriculum_mean() -> [f64; G1_POLICY_DIMENSION] {
    let mut policy = g1_stabilizing_policy_mean();
    let values = G1_WALKING_BIAS_MEAN
        .iter()
        .chain(G1_WALKING_PHASE_MEAN.iter())
        .chain(G1_WALKING_FEEDBACK_MEAN.iter());
    for (index, value) in g1_walking_curriculum_indices().into_iter().zip(values) {
        policy[index] = *value;
    }
    policy
}

/// Actual initializer indices, ordered as 15 biases, 30 phase coefficients,
/// then 60 inertial-feedback coefficients. Each learned row has 42 signals
/// times eight phase bases. Source joint indices 0..15 are the learned rows;
/// source joint indices 15..29 are integrated reflex-controlled joints.
#[must_use]
pub const fn g1_walking_curriculum_indices() -> [usize; 105] {
    let mut indices = [0; 105];
    let mut actuator = 0;
    while actuator < G1_POLICY_ACTUATORS {
        let row = actuator * G1_POLICY_FEATURES_PER_ACTUATOR;
        indices[actuator] = row;
        indices[15 + 2 * actuator] = row + 1;
        indices[15 + 2 * actuator + 1] = row + 2;
        let mut feedback = 0;
        while feedback < 4 {
            indices[45 + 4 * actuator + feedback] = row + [31, 32, 34, 35][feedback] * 8;
            feedback += 1;
        }
        actuator += 1;
    }
    indices
}

/// Fixed, public experiment controls. They are intentionally not CMA search
/// coordinates: changing them defines a different black-box problem.
#[derive(Debug, Clone, PartialEq)]
pub struct G1WalkingConfig {
    /// Explicit balance or walking curriculum task.
    pub task: G1Task,
    /// Fixed terrain/perturbation contract for every candidate in the run.
    pub challenge: G1Challenge,
    /// Fixed integrator step [s].
    pub step_s: f64,
    /// Requested physical rollout duration [s].
    pub duration_s: f64,
    /// Commanded forward pelvis speed [m/s].
    pub target_forward_speed_m_per_s: f64,
    /// Open-loop phase frequency supplying the periodic policy basis [Hz].
    pub gait_frequency_hz: f64,
    /// State intervals between trace samples; objective-only runs retain none.
    pub trace_stride: usize,
    /// Solid obstacles the body must never pass through. Empty by default
    /// (zero behavior change); each is guarded per step.
    pub obstacles: Vec<crate::mechanisms::biped_locomotion::ObstacleBox>,
}

impl Default for G1WalkingConfig {
    fn default() -> Self {
        Self {
            task: G1Task::Walking,
            challenge: G1Challenge::Flat,
            step_s: 1.0 / 480.0,
            duration_s: 1.5,
            target_forward_speed_m_per_s: 0.65,
            gait_frequency_hz: 1.55,
            trace_stride: 12,
            obstacles: Vec::new(),
        }
    }
}

/// How configured obstacles interact with the G1 body colliders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum G1ObstacleResponse {
    /// Terminate the rollout on first body-sphere penetration past the
    /// declared skin depth (opt-in legacy adversarial guard mode).
    TerminateOnBreach,
    /// Exert unilateral viscoelastic normal repulsion and regularized
    /// Coulomb friction wrenches on colliding links through articulated
    /// `free_floating_forward_dynamics` without terminating on contact.
    #[default]
    ContactForces,
}

const OBSTACLE_CONTACT: CompliantPointContact = CompliantPointContact {
    stiffness_n_per_m: 14_000.0,
    damping_n_s_per_m: 320.0,
    friction: 0.45,
    slip_speed_m_per_s: 0.02,
};

/// Precomputed per-obstacle constants for the `ContactForces` loop, avoiding
/// repeated `det::sin_cos` evaluations and distant narrow-phase checks while
/// preserving bit-identical narrow-phase contact queries.
struct PreparedContactObstacle {
    center_m: [f64; 3],
    half_extents_m: [f64; 3],
    sin_yaw: f64,
    cos_yaw: f64,
    bound_radius_m: f64,
    is_support: bool,
}

impl PreparedContactObstacle {
    fn from_obstacle(obs: &ObstacleBox) -> Self {
        let (sin_yaw, cos_yaw) = det::sin_cos(obs.yaw_rad);
        let hx = obs.half_extents_m[0];
        let hy = obs.half_extents_m[1];
        let hz = obs.half_extents_m[2];
        Self {
            center_m: obs.center_m,
            half_extents_m: obs.half_extents_m,
            sin_yaw,
            cos_yaw,
            bound_radius_m: (hx * hx + hy * hy + hz * hz).sqrt(),
            is_support: obs.role == BodyRole::Support,
        }
    }

    #[inline]
    fn link_contact(&self, link: usize, pose: Se3, radius: f64) -> Option<(f64, Vec3, Vec3)> {
        if self.is_support && CONTACT_COLLIDER_LINKS.contains(&link) {
            return None;
        }
        let p = pose.translation();
        self.contact(&[p.x, p.y, p.z], radius)
    }

    #[inline]
    fn contact(&self, p: &[f64; 3], r: f64) -> Option<(f64, Vec3, Vec3)> {
        let dx = p[0] - self.center_m[0];
        let dy = p[1] - self.center_m[1];
        let dz = p[2] - self.center_m[2];
        let reach = r + self.bound_radius_m;
        // Conservative reject: never discards a valid sphere-box hit or NaN.
        if dx * dx + dy * dy + dz * dz > reach * reach * (1.0 + 8.0 * f64::EPSILON) {
            return None;
        }
        sphere_box_contact_with_trig(
            dx,
            dy,
            dz,
            r,
            &self.center_m,
            &self.half_extents_m,
            self.sin_yaw,
            self.cos_yaw,
        )
    }
}

/// Exact sphere-vs-yawed-box contact query returning `(penetration_m, outward_normal_world, contact_point_world)`.
#[cfg_attr(not(test), allow(dead_code))]
fn sphere_box_contact(
    p: &[f64; 3],
    r: f64,
    center_m: &[f64; 3],
    half: &[f64; 3],
    yaw_rad: f64,
) -> Option<(f64, Vec3, Vec3)> {
    let (s, c) = det::sin_cos(yaw_rad);
    sphere_box_contact_with_trig(
        p[0] - center_m[0],
        p[1] - center_m[1],
        p[2] - center_m[2],
        r,
        center_m,
        half,
        s,
        c,
    )
}

#[allow(clippy::too_many_arguments)]
fn sphere_box_contact_with_trig(
    dx: f64,
    dy: f64,
    dz: f64,
    r: f64,
    center_m: &[f64; 3],
    half: &[f64; 3],
    s: f64,
    c: f64,
) -> Option<(f64, Vec3, Vec3)> {
    if !r.is_finite() || r < 0.0 || !half.iter().all(|h| h.is_finite() && *h >= 0.0) {
        return None;
    }
    // world -> box frame: rotate by -yaw about Z
    let lx = c * dx + s * dy;
    let ly = -s * dx + c * dy;
    let lz = dz;
    let qx = lx.clamp(-half[0], half[0]);
    let qy = ly.clamp(-half[1], half[1]);
    let qz = lz.clamp(-half[2], half[2]);
    let ddx = lx - qx;
    let ddy = ly - qy;
    let ddz = lz - qz;
    let outside_sq = ddx * ddx + ddy * ddy + ddz * ddz;
    if !outside_sq.is_finite() {
        return None;
    }
    let (depth, n_local, q_local) = if outside_sq > 1.0e-24 {
        let d = outside_sq.sqrt();
        let depth = r - d;
        if depth <= 0.0 {
            return None;
        }
        (depth, [ddx / d, ddy / d, ddz / d], [qx, qy, qz])
    } else {
        let mx = half[0] - lx.abs();
        let my = half[1] - ly.abs();
        let mz = half[2] - lz.abs();
        if mx <= my && mx <= mz {
            let sign = if lx >= 0.0 { 1.0 } else { -1.0 };
            (r + mx, [sign, 0.0, 0.0], [sign * half[0], qy, qz])
        } else if my <= mz {
            let sign = if ly >= 0.0 { 1.0 } else { -1.0 };
            (r + my, [0.0, sign, 0.0], [qx, sign * half[1], qz])
        } else {
            let sign = if lz >= 0.0 { 1.0 } else { -1.0 };
            (r + mz, [0.0, 0.0, sign], [qx, qy, sign * half[2]])
        }
    };
    if !(depth > 0.0 && depth.is_finite()) {
        return None;
    }
    // box -> world frame: rotate by +yaw about Z
    let normal_world = Vec3::new(
        c * n_local[0] - s * n_local[1],
        s * n_local[0] + c * n_local[1],
        n_local[2],
    );
    let contact_world = Vec3::new(
        center_m[0] + c * q_local[0] - s * q_local[1],
        center_m[1] + s * q_local[0] + c * q_local[1],
        center_m[2] + q_local[2],
    );
    Some((depth, normal_world, contact_world))
}

/// World-oriented box obstacle for body-collision guarding. Walls,
/// furniture, and other solid geometry the robot must never pass through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstacleBox {
    /// Center in world frame [m].
    pub center_m: [f64; 3],
    /// Half-extents along the box frame axes [m].
    pub half_extents_m: [f64; 3],
    /// Yaw of the box frame about world +Z [rad].
    pub yaw_rad: f64,
    /// Keep-out (nothing may enter) or support (things rest on it).
    ///
    /// In force mode, sole patches load the top face of a support inside
    /// its footprint. Other links still interact with the solid box.
    pub role: BodyRole,
}

/// Penetration depth of a sphere (center `p`, radius `r`) against a yawed
/// box: positive = the sphere surface is inside the solid. Exact for the
/// sphere-vs-box distance; the returned depth also counts center-inside
/// cases (r + nearest-face distance).
pub fn sphere_box_penetration(
    p: &[f64; 3],
    r: f64,
    center_m: &[f64; 3],
    half: &[f64; 3],
    yaw_rad: f64,
) -> f64 {
    if !r.is_finite() || r < 0.0 || !half.iter().all(|h| h.is_finite() && *h >= 0.0) {
        return 0.0;
    }
    let dx = p[0] - center_m[0];
    let dy = p[1] - center_m[1];
    let dz = p[2] - center_m[2];
    // det, not the host libm: this runs inside the obstacle guard, so it is on
    // the trajectory whenever a roster is loaded, and a platform-dependent
    // rotation would make the same scene resolve differently on different
    // targets.
    let (s, c) = det::sin_cos(yaw_rad);
    // world -> box frame: rotate by -yaw about Z
    let lx = c * dx + s * dy;
    let ly = -s * dx + c * dy;
    let lz = dz;
    let qx = lx.clamp(-half[0], half[0]);
    let qy = ly.clamp(-half[1], half[1]);
    let qz = lz.clamp(-half[2], half[2]);
    let ddx = lx - qx;
    let ddy = ly - qy;
    let ddz = lz - qz;
    let outside_sq = ddx * ddx + ddy * ddy + ddz * ddz;
    if !outside_sq.is_finite() {
        return 0.0;
    }
    if outside_sq > 0.0 {
        // center outside: penetration iff r > distance to surface
        (r - outside_sq.sqrt()).max(0.0)
    } else {
        // center inside the solid: depth = r + distance to nearest face
        let face = (half[0] - lx.abs()).min((half[1] - ly.abs()).min(half[2] - lz.abs()));
        (r + face).max(0.0)
    }
}

/// Links whose spheres are the walking contact set. They are expected to
/// touch support surfaces, so only keep-out bodies apply to them.
const CONTACT_COLLIDER_LINKS: [usize; 4] = [5, 6, 11, 12];

/// Body collision spheres: (link index, conservative radius) — one sphere
/// at each link origin, radii chosen to conservatively cover the catalog
/// link geometry.
///
/// All 30 links are covered, including the ankles and wrists. The ground is
/// not an obstacle box (the foot contact model owns it), so a foot sphere can
/// only ever register against declared geometry such as a wall base or a
/// cabinet toe kick — which is exactly where a foot should not be. Leaving
/// the hands and feet out meant a rollout could put a hand through a table
/// and still be certified.
const BODY_COLLIDER_SPHERES: [(usize, f64); 30] = [
    (0, 0.16),  // pelvis
    (1, 0.10),  // left hip pitch
    (2, 0.10),  // left hip roll
    (3, 0.09),  // left hip yaw
    (4, 0.09),  // left knee
    (7, 0.10),  // right hip pitch
    (8, 0.10),  // right hip roll
    (9, 0.09),  // right hip yaw
    (10, 0.09), // right knee
    (13, 0.09), // waist yaw
    (14, 0.10), // waist roll
    (15, 0.17), // torso
    (16, 0.08), // left shoulder pitch
    (17, 0.08), // left shoulder roll
    (18, 0.07), // left shoulder yaw
    (19, 0.07), // left elbow
    (20, 0.06), // left wrist roll
    (21, 0.06), // left wrist pitch
    (22, 0.07), // left wrist yaw (hand)
    (23, 0.08), // right shoulder pitch
    (24, 0.08), // right shoulder roll
    (25, 0.07), // right shoulder yaw
    (26, 0.07), // right elbow
    (27, 0.06), // right wrist roll
    (28, 0.06), // right wrist pitch
    (29, 0.07), // right wrist yaw (hand)
    (5, 0.07),  // left ankle pitch
    (6, 0.08),  // left ankle roll (foot)
    (11, 0.07), // right ankle pitch
    (12, 0.08), // right ankle roll (foot)
];

/// One owner-derived render sample. No browser-side forward kinematics is
/// required or permitted by this contract.
#[derive(Debug, Clone, PartialEq)]
pub struct G1TraceSample {
    /// Physical sample time [s].
    pub time_s: f64,
    /// World-from-link poses in exact catalog link order, encoded xyz+wxyz.
    pub link_pose: [[f64; G1_LINK_POSE_WORDS]; G1_LINK_COUNT],
    /// Active left/right ground patches.
    pub foot_contact: [bool; 2],
}

/// Why a rollout ended. A constitutive-domain or state guard is an evaluated
/// black-box outcome, not a transport failure: CMA-ES must be able to rank the
/// remaining valid candidates instead of losing an entire generation.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum G1TerminationReason {
    /// Every requested fixed step completed without a terminal guard.
    Horizon = 0,
    /// The pelvis crossed the declared minimum height.
    BaseHeight = 1,
    /// The pelvis tilt crossed the declared upright envelope.
    BaseTilt = 2,
    /// A foot exceeded the maximum admitted ground indentation.
    ContactIndentation = 3,
    /// A foot exceeded the admitted normal contact speed.
    ContactSpeed = 4,
    /// The normal law refused the candidate-dependent contact state.
    ContactModel = 5,
    /// A source joint crossed its hard position limit.
    JointPositionLimit = 6,
    /// A body collision sphere penetrated a configured obstacle beyond the
    /// allowed skin depth.
    BodyObstacle = 7,
}

impl G1TerminationReason {
    /// Whether a guard ended the rollout instead of the requested horizon.
    #[must_use]
    pub const fn fell(self) -> bool {
        !matches!(self, Self::Horizon)
    }
}

/// Decomposed non-smooth objective and physical rollout diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct G1WalkingReceipt {
    /// Scalar minimized by CMA-ES.
    pub objective: f64,
    /// Forward pelvis displacement [m].
    pub distance_m: f64,
    /// Integral of squared forward-speed error [m²/s].
    pub speed_error_integral: f64,
    /// Absolute actuator work proxy `integral |tau*qdot| dt` [J].
    pub actuator_work_j: f64,
    /// Integrated tangent slip speed squared while in contact [m²/s].
    pub slip_integral: f64,
    /// Integrated squared tilt/height deviation.
    pub posture_integral: f64,
    /// Integrated squared normalized proximity to source hard limits.
    pub joint_limit_integral: f64,
    /// Kinetic energy dissipated by the joint speed governor on accepted steps [J].
    pub speed_limit_dissipation_j: f64,
    /// Integrated squared excess load above body weight, normalized by body weight.
    pub impact_integral: f64,
    /// Integrated backward pelvis travel [m].
    pub backward_distance_m: f64,
    /// Integrated squared lateral position, normalized by 0.15 m [s].
    pub lateral_error_integral: f64,
    /// Integrated squared heading sine, normalized by 0.35 [s].
    pub heading_error_integral: f64,
    /// Integrated disagreement with the declared alternating-support schedule [s].
    pub contact_schedule_mismatch_integral: f64,
    /// Integrated squared swing-sole clearance error [m² s].
    pub swing_clearance_error_integral: f64,
    /// Time with exactly one foot contacting the ground [s].
    pub single_support_s: f64,
    /// Time with both feet contacting the ground [s].
    pub double_support_s: f64,
    /// Time with neither foot contacting the ground [s].
    pub flight_s: f64,
    /// Time integral of the applied push magnitude [N s].
    pub push_impulse_n_s: f64,
    /// Delay after the push until the declared recovery envelope is regained [s].
    pub recovery_time_s: f64,
    /// Minimum pelvis height over the rollout [m].
    pub minimum_base_height_m: f64,
    /// Maximum pelvis tilt sine over the rollout.
    pub maximum_tilt_sine: f64,
    /// Maximum absolute terrain height visited by a contact sample [m].
    pub maximum_abs_terrain_height_m: f64,
    /// Number of fixed steps actually completed.
    pub completed_steps: usize,
    /// Maximum sampled body-sphere overlap [m]. The optional guard reports
    /// the first violating depth, which may exceed its skin.
    pub maximum_body_penetration_m: f64,
    /// Exact horizon or terminal guard that ended the rollout.
    pub termination_reason: G1TerminationReason,
    /// Optional owner-derived trajectory for rendering.
    pub trace: Vec<G1TraceSample>,
}

/// Typed refusal surface for the composed experiment.
#[derive(Debug)]
pub enum G1WalkingError {
    /// A fixed experiment control is non-finite or outside its admitted range.
    InvalidConfig { field: &'static str },
    /// The multibody owner refused a malformed or numerically invalid state.
    Robot(fs_mbd::articulated::ArticulatedError),
    /// The `fs-mbd` policy owner refused the parameter vector or observation.
    Policy(fs_mbd::robot_models::G1PolicyError),
    /// Signal graph admission or command evaluation failed.
    Controller(String),
    /// The normal-contact owner refused an inapplicable contact state.
    Contact(fs_contact::normal_patch::NormalPatchError),
    /// The friction owner refused an invalid interface or slip state.
    Friction(fs_tribo::TriboError),
    /// The time-integration owner refused an invalid group step.
    Time(fs_time::Se3Error),
    /// The Lie-group owner refused invalid geometry.
    Geometry(fs_ga::GaError),
    /// The configured sphere/plane request unexpectedly returned a line receipt.
    UnexpectedContactReceipt,
    /// A completed rollout produced a non-finite score.
    NonFiniteObjective,
}

impl fmt::Display for G1WalkingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field } => write!(formatter, "invalid G1 rollout {field}"),
            Self::Robot(error) => write!(formatter, "G1 articulated owner refused: {error}"),
            Self::Policy(error) => write!(formatter, "G1 policy owner refused: {error}"),
            Self::Controller(error) => write!(formatter, "G1 controller refused: {error}"),
            Self::Contact(error) => write!(formatter, "G1 normal-contact owner refused: {error}"),
            Self::Friction(error) => write!(formatter, "G1 friction owner refused: {error}"),
            Self::Time(error) => write!(formatter, "G1 time owner refused: {error}"),
            Self::Geometry(error) => write!(formatter, "G1 Lie owner refused: {error}"),
            Self::UnexpectedContactReceipt => {
                formatter.write_str("G1 sphere/plane contact returned a non-point receipt")
            }
            Self::NonFiniteObjective => {
                formatter.write_str("G1 rollout produced a non-finite objective")
            }
        }
    }
}

impl core::error::Error for G1WalkingError {}

impl From<fs_mbd::articulated::ArticulatedError> for G1WalkingError {
    fn from(value: fs_mbd::articulated::ArticulatedError) -> Self {
        Self::Robot(value)
    }
}

impl From<fs_mbd::robot_models::G1PolicyError> for G1WalkingError {
    fn from(value: fs_mbd::robot_models::G1PolicyError) -> Self {
        Self::Policy(value)
    }
}

impl From<fs_contact::normal_patch::NormalPatchError> for G1WalkingError {
    fn from(value: fs_contact::normal_patch::NormalPatchError) -> Self {
        Self::Contact(value)
    }
}

impl From<fs_tribo::TriboError> for G1WalkingError {
    fn from(value: fs_tribo::TriboError) -> Self {
        Self::Friction(value)
    }
}

impl From<fs_time::Se3Error> for G1WalkingError {
    fn from(value: fs_time::Se3Error) -> Self {
        Self::Time(value)
    }
}

impl From<fs_ga::GaError> for G1WalkingError {
    fn from(value: fs_ga::GaError) -> Self {
        Self::Geometry(value)
    }
}

/// Reusable single-threaded experiment object. The model and constitutive
/// interface identities are built once and reused across candidate rollouts.
#[derive(Debug, Clone)]
pub struct G1WalkingEvaluator {
    config: G1WalkingConfig,
    obstacle_response: G1ObstacleResponse,
    catalog: CatalogRobotModel,
    interface: InterfaceSystemRef,
    friction: FrictionLaw,
    reference_position: [f64; G1_MODEL_ACTUATORS],
    initial_base_height_m: f64,
    total_mass_kg: f64,
    step_count: usize,
}

impl G1WalkingEvaluator {
    /// The admitted environment, split by role.
    ///
    /// Keep-out bodies apply to every collider sphere. Support bodies apply
    /// only to the off-contact colliders, because the feet are supposed to
    /// rest on them and the compliant patch model already owns that contact.
    fn static_scenes(&self) -> Result<(StaticScene, StaticScene), G1WalkingError> {
        let mut keep_out = StaticScene::new();
        let mut support = StaticScene::new();
        for obstacle in &self.config.obstacles {
            let body = SceneBody::Box {
                center_m: obstacle.center_m,
                half_extents_m: obstacle.half_extents_m,
                yaw_rad: obstacle.yaw_rad,
            };
            let admitted = match obstacle.role {
                BodyRole::KeepOut => keep_out.push(body, BodyRole::KeepOut, BODY_OBSTACLE_SKIN_M),
                BodyRole::Support => support.push(body, BodyRole::Support, SUPPORT_SURFACE_SKIN_M),
            };
            admitted.map_err(|_| G1WalkingError::InvalidConfig { field: "obstacles" })?;
        }
        Ok((keep_out, support))
    }

    /// Admit the fixed experiment and build the source-bound model once.
    pub fn new(config: G1WalkingConfig) -> Result<Self, G1WalkingError> {
        validate_config(&config)?;
        let catalog = unitree_g1_29dof()?;
        let reference_position = reference_posture();
        let initial_base_height_m = initial_height(&catalog, &reference_position)?;
        let total_mass_kg = catalog
            .model()
            .links()
            .iter()
            .map(|link| link.inertia().mass())
            .sum();
        let interface = InterfaceSystemRef::new(
            "g1-rubber-foot--rigid-dry-ground",
            "g1-walking-rollout-v1",
            "caller-declared-browser-demo-interface",
            InputAuthority::Estimated,
            InterfaceMedium::Dry,
        )?;
        let friction = FrictionLaw::Stribeck {
            static_mu: 0.85,
            kinetic_mu: 0.68,
            characteristic_speed: 0.08,
            viscous_per_speed: 0.015,
        };
        let step_count = rounded_step_count(&config)?;
        Ok(Self {
            config,
            obstacle_response: G1ObstacleResponse::ContactForces,
            catalog,
            interface,
            friction,
            reference_position,
            initial_base_height_m,
            total_mass_kg,
            step_count,
        })
    }

    /// Select how configured obstacles interact with body colliders.
    ///
    /// [`G1ObstacleResponse::ContactForces`] exerts real unilateral normal
    /// repulsion and Coulomb friction wrenches on colliding links through
    /// articulated forward dynamics without terminating on contact.
    #[must_use]
    pub const fn with_obstacle_response(mut self, response: G1ObstacleResponse) -> Self {
        self.obstacle_response = response;
        self
    }

    /// Fixed controls admitted by this evaluator.
    #[must_use]
    pub fn config(&self) -> G1WalkingConfig {
        self.config.clone()
    }

    /// Evaluate one candidate without retaining a trajectory.
    pub fn evaluate(&self, parameters: &[f64]) -> Result<G1WalkingReceipt, G1WalkingError> {
        self.rollout(parameters, false)
    }

    /// Evaluate one candidate and retain decimated owner-derived link poses.
    pub fn trace(&self, parameters: &[f64]) -> Result<G1WalkingReceipt, G1WalkingError> {
        self.rollout(parameters, true)
    }

    fn rollout(
        &self,
        parameters: &[f64],
        retain_trace: bool,
    ) -> Result<G1WalkingReceipt, G1WalkingError> {
        self.rollout_inner(parameters, retain_trace, None, None)
    }

    /// Rollout driven by a LEARNED policy (feature `g1-learned`): records
    /// the PPO transition data (rewards / done flags / final objective)
    /// into `trace`, replacing the previous episode. The returned
    /// receipt carries the unchanged CMA-ES evaluation objective.
    pub fn rollout_learned(
        &self,
        policy: &mut dyn LearnedG1Policy,
        trace: &mut EpisodeTrace,
    ) -> Result<G1WalkingReceipt, G1WalkingError> {
        // G1ResidualPolicy::new validates finiteness only — the stabilizing
        // mean is a valid placeholder; the learned hook replaces it.
        let parameters = g1_stabilizing_policy_mean();
        self.rollout_inner(&parameters, false, Some(policy), Some(trace))
    }

    /// Same rollout, retaining the pose samples the browser renders.
    ///
    /// The search itself must NOT do this — retaining 720 whole-body poses per
    /// candidate would dominate both time and memory for a run that only reads
    /// one scalar. This is for showing a finished policy walking.
    pub fn rollout_learned_traced(
        &self,
        policy: &mut dyn LearnedG1Policy,
        trace: &mut EpisodeTrace,
    ) -> Result<G1WalkingReceipt, G1WalkingError> {
        let parameters = g1_stabilizing_policy_mean();
        self.rollout_inner(&parameters, true, Some(policy), Some(trace))
    }

    fn rollout_inner(
        &self,
        parameters: &[f64],
        retain_trace: bool,
        mut learned: Option<&mut dyn LearnedG1Policy>,
        mut learned_trace: Option<&mut EpisodeTrace>,
    ) -> Result<G1WalkingReceipt, G1WalkingError> {
        let policy = G1ResidualPolicy::new(parameters)?;
        let model = self.catalog.model();
        let mut workspace = ArticulatedWorkspace::new(model);
        let mut drive = controller::Drive::new(self)?;
        let mut governor = SpeedGovernor::new(&self.catalog, TreeBoundary::FreeFloating)?;
        let mut speed_limit_dissipation_j = 0.0;
        if let Some(episode) = learned_trace.as_deref_mut() {
            episode.rewards.clear();
            episode.done.clear();
        }
        let mut position = self.reference_position;
        let mut velocity = [0.0; G1_MODEL_ACTUATORS];
        let mut base = FreeFloatingBaseState::stationary(Se3::from_parts(
            fs_ga::So3::identity(),
            Vec3::new(0.0, 0.0, self.initial_base_height_m),
        )?);
        let initial_x = base.world_from_base.translation().x;
        let mut normal_request = normal_request(self.interface.clone(), self.config.step_s);
        let mut trace = if retain_trace {
            Vec::with_capacity(self.step_count / self.config.trace_stride + 2)
        } else {
            Vec::new()
        };
        // The symmetric reference posture begins at the analytically derived
        // static Hertz indentation. This supplies weight support on the first
        // step instead of injecting a timestep-dependent free-fall impact.
        let mut contact = [true; 2];
        let mut speed_error_integral = 0.0;
        let mut actuator_work_j = 0.0;
        let mut slip_integral = 0.0;
        let mut posture_integral = 0.0;
        let mut joint_limit_integral = 0.0;
        let mut impact_integral = 0.0;
        let mut backward_distance_m = 0.0;
        let mut lateral_error_integral = 0.0;
        let mut heading_error_integral = 0.0;
        let mut contact_schedule_mismatch_integral = 0.0;
        let mut swing_clearance_error_integral = 0.0;
        let mut single_support_s = 0.0;
        let mut double_support_s = 0.0;
        let mut flight_s = 0.0;
        let mut push_impulse_n_s = 0.0;
        let mut recovery_time_s = if self.config.challenge == G1Challenge::Flat {
            0.0
        } else {
            (self.config.duration_s - G1_PUSH_END_S).max(0.0)
        };
        let mut recovery_recorded = self.config.challenge == G1Challenge::Flat;
        let mut minimum_base_height_m = self.initial_base_height_m;
        let mut maximum_tilt_sine = 0.0_f64;
        let mut maximum_abs_terrain_height_m = 0.0_f64;
        let mut completed_steps = 0;
        let mut termination_reason = G1TerminationReason::Horizon;
        let mut maximum_body_penetration_m = 0.0_f64;
        let mut terminal_guard_penalty = 0.0;

        // Hoist per-obstacle constants (yaw trig, bounding radius) once per
        // rollout for the active obstacle response mode only; an empty roster
        // does zero heap allocation.
        let (prepared_bodies, prepared_contacts) = if self.config.obstacles.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            match self.obstacle_response {
                G1ObstacleResponse::TerminateOnBreach => {
                    let (keep_out_scene, support_scene) = self.static_scenes()?;
                    let mut bodies = keep_out_scene.prepare();
                    bodies.extend(support_scene.prepare());
                    (bodies, Vec::new())
                }
                G1ObstacleResponse::ContactForces => {
                    let contacts = self
                        .config
                        .obstacles
                        .iter()
                        .map(PreparedContactObstacle::from_obstacle)
                        .collect();
                    (Vec::new(), contacts)
                }
            }
        };

        // Sample the accepted pose before issuing any command. Include the
        // last endpoint even when there is no next force evaluation.
        'rollout: for step in 0..=self.step_count {
            let finished =
                step == self.step_count || termination_reason != G1TerminationReason::Horizon;
            if finished
                && !retain_trace
                && prepared_bodies.is_empty()
                && prepared_contacts.is_empty()
            {
                break;
            }
            let time_s = step as f64 * self.config.step_s;
            let work_before = actuator_work_j;
            let backward_before = backward_distance_m;
            let kinematics = forward_kinematics_into(
                model,
                BaseState::prescribed(base.world_from_base, base.twist_body, Twist::zero()),
                &position,
                &velocity,
                &mut workspace,
            )?;
            if retain_trace && (finished || step % self.config.trace_stride == 0) {
                trace.push(trace_sample(time_s, kinematics.world_from_link, contact));
            }
            // Guard in scene order, reporting the first breach. A body
            // already inside a wall must not be advanced another tick.
            for entry in &prepared_bodies {
                for &(link, radius) in &BODY_COLLIDER_SPHERES {
                    if entry.role == BodyRole::Support && CONTACT_COLLIDER_LINKS.contains(&link) {
                        continue;
                    }
                    let p = kinematics.world_from_link[link].translation();
                    let center = [p.x, p.y, p.z];
                    if !entry.may_breach(&center, radius) {
                        continue;
                    }
                    let depth = entry.sphere_overlap_depth(&center, radius);
                    maximum_body_penetration_m = maximum_body_penetration_m.max(depth);
                    if depth > entry.skin_m {
                        termination_reason = G1TerminationReason::BodyObstacle;
                        terminal_guard_penalty += 250.0 + 400.0 * (depth - entry.skin_m);
                        maximum_body_penetration_m = depth;
                        break 'rollout;
                    }
                }
            }
            if finished {
                for obs in &prepared_contacts {
                    for &(link, radius) in &BODY_COLLIDER_SPHERES {
                        let pose = kinematics.world_from_link[link];
                        if let Some((depth, _, _)) = obs.link_contact(link, pose, radius) {
                            maximum_body_penetration_m = maximum_body_penetration_m.max(depth);
                        }
                    }
                }
                break;
            }
            let rotation = base.world_from_base.rotation();
            let gravity_direction_body = rotation.inverse().rotate(Vec3::new(0.0, 0.0, -1.0))?;
            let target_forward_speed_m_per_s = match self.config.task {
                G1Task::Balance | G1Task::Stepping => 0.0,
                G1Task::Walking => self.config.target_forward_speed_m_per_s,
            };
            let target_velocity_body =
                rotation
                    .inverse()
                    .rotate(Vec3::new(target_forward_speed_m_per_s, 0.0, 0.0))?;
            let observation = G1PolicyObservation {
                joint_position_rad: core::array::from_fn(|actuator| position[actuator]),
                joint_velocity_rad_per_s: core::array::from_fn(|actuator| velocity[actuator]),
                gravity_direction_body,
                angular_velocity_body_rad_per_s: base.twist_body.angular,
                target_velocity_error_body_m_per_s: target_velocity_body - base.twist_body.linear,
                foot_contact: contact,
                phase_rad: TWO_PI * self.config.gait_frequency_hz * time_s,
            };
            let residual = if let Some(learned) = learned.as_deref_mut() {
                learned.act(&observation, step)
            } else {
                policy.evaluate(&observation)?
            };
            let mut external = [Wrench::default(); G1_LINK_COUNT];
            let mut next_slip_integral = slip_integral;
            let mut next_contact = [false; 2];
            let mut minimum_sole_height_m = [f64::INFINITY; 2];
            let mut total_normal_force_n = 0.0;
            for (foot, link) in [LEFT_FOOT_LINK, RIGHT_FOOT_LINK].into_iter().enumerate() {
                let pose = kinematics.world_from_link[link];
                for point_body in FOOT_CONTACT_POINTS_BODY_M {
                    let point_world = pose.transform_point(point_body)?;
                    let surface =
                        sole_surface(self.config.challenge, point_world, &prepared_contacts);
                    maximum_abs_terrain_height_m =
                        maximum_abs_terrain_height_m.max(surface.height_m.abs());
                    minimum_sole_height_m[foot] =
                        minimum_sole_height_m[foot].min(point_world.z - surface.height_m);
                    let point_velocity_body = kinematics.body_twist[link].linear
                        + kinematics.body_twist[link].angular.cross(point_body);
                    let point_velocity_world = pose.rotation().rotate(point_velocity_body)?;
                    let normal_speed_m_per_s = point_velocity_world.dot(surface.normal_world);
                    let indentation_m =
                        ((surface.height_m - point_world.z) * surface.normal_world.z).max(0.0);
                    if indentation_m == 0.0 {
                        continue;
                    }
                    if indentation_m > MAX_CONTACT_INDENTATION_M {
                        termination_reason = G1TerminationReason::ContactIndentation;
                        terminal_guard_penalty +=
                            220.0 + 120.0 * indentation_m / MAX_CONTACT_INDENTATION_M;
                        break 'rollout;
                    }
                    if normal_speed_m_per_s.abs() > 8.0 {
                        termination_reason = G1TerminationReason::ContactSpeed;
                        terminal_guard_penalty += 260.0 + 10.0 * normal_speed_m_per_s.abs();
                        break 'rollout;
                    }
                    next_contact[foot] = true;
                    normal_request.indentation_m = indentation_m;
                    normal_request.indentation_rate_m_per_s = -normal_speed_m_per_s;
                    let normal_force_n = match normal_request.evaluate() {
                        Ok(NormalPatchReceipt::Point(receipt)) => receipt.normal_force_n,
                        Ok(NormalPatchReceipt::Line(_)) => {
                            return Err(G1WalkingError::UnexpectedContactReceipt);
                        }
                        Err(_) => {
                            termination_reason = G1TerminationReason::ContactModel;
                            terminal_guard_penalty += 300.0;
                            break 'rollout;
                        }
                    };
                    total_normal_force_n += normal_force_n;
                    let tangent_velocity_world =
                        tangential_velocity(point_velocity_world, surface.normal_world);
                    let contact_frame = ContactFrame::new([
                        surface.normal_world.x,
                        surface.normal_world.y,
                        surface.normal_world.z,
                    ])?;
                    let slip = TangentialSlip::new(
                        &contact_frame,
                        [
                            tangent_velocity_world.x,
                            tangent_velocity_world.y,
                            tangent_velocity_world.z,
                        ],
                    )?;
                    let friction = self
                        .friction
                        .evaluate(&self.interface, normal_force_n, slip)?;
                    let traction = friction.traction_n();
                    let force_world = surface.normal_world.scale(normal_force_n)
                        + Vec3::new(traction[0], traction[1], traction[2]);
                    let force_body = pose.rotation().inverse().rotate(force_world)?;
                    let previous = external[link];
                    external[link] = Wrench::new(
                        previous.torque + point_body.cross(force_body),
                        previous.force + force_body,
                    );
                    next_slip_integral +=
                        tangent_velocity_world.dot(tangent_velocity_world) * self.config.step_s;
                }
            }
            let push_force_n = challenge_push_force_n(self.config.challenge, time_s);
            if push_force_n > 0.0 {
                let root_pose = kinematics.world_from_link[0];
                let force_world = Vec3::new(0.0, push_force_n, 0.0);
                let force_body = root_pose.rotation().inverse().rotate(force_world)?;
                let application_body = Vec3::new(0.0, 0.0, 0.42);
                let previous = external[0];
                external[0] = Wrench::new(
                    previous.torque + application_body.cross(force_body),
                    previous.force + force_body,
                );
            }
            if !prepared_contacts.is_empty() {
                for obs in &prepared_contacts {
                    for &(link, radius) in &BODY_COLLIDER_SPHERES {
                        let pose = kinematics.world_from_link[link];
                        let Some((depth, normal_world, contact_world)) =
                            obs.link_contact(link, pose, radius)
                        else {
                            continue;
                        };
                        if depth > maximum_body_penetration_m {
                            maximum_body_penetration_m = depth;
                        }
                        let r_world = contact_world - pose.translation();
                        let rot = pose.rotation();
                        let twist = kinematics.body_twist[link];
                        let v_world =
                            rot.rotate(twist.linear)? + rot.rotate(twist.angular)?.cross(r_world);
                        let Some(f_world) =
                            OBSTACLE_CONTACT.force_on_a(depth, normal_world, v_world)?
                        else {
                            continue;
                        };
                        let f_body = rot.inverse().rotate(f_world)?;
                        let r_body = rot.inverse().rotate(r_world)?;
                        let previous = external[link];
                        external[link] = Wrench::new(
                            previous.torque + r_body.cross(f_body),
                            previous.force + f_body,
                        );
                    }
                }
            }
            let phase_signal = g1_policy_phase_basis(observation.phase_rad)?[1];
            let generalized_force = drive.step(
                step,
                &position,
                &velocity,
                &residual,
                phase_signal,
                base.twist_body.angular,
            )?;

            let dynamics = free_floating_forward_dynamics_into(
                model,
                base,
                &position,
                &velocity,
                &generalized_force,
                GRAVITY_WORLD_M_PER_S2,
                &external,
                &mut workspace,
            )?;
            // A single refused joint must leave every joint at the same
            // time as the base, including the work and support integrals.
            let mut proposed_position = position;
            let mut proposed_velocity = velocity;
            let mut proposed_work_j = actuator_work_j;
            let mut proposed_limit_integral = joint_limit_integral;
            let mut proposed_twist = base.twist_body.plus(
                dynamics
                    .base_spatial_acceleration_body
                    .scale(self.config.step_s),
            );
            let mut over_speed = false;
            for actuator in 0..G1_MODEL_ACTUATORS {
                proposed_work_j +=
                    (generalized_force[actuator] * velocity[actuator]).abs() * self.config.step_s;
                let source = self.catalog.joints()[actuator];
                let next_velocity = velocity[actuator]
                    + dynamics.generalized_acceleration[actuator] * self.config.step_s;
                let velocity_limit = source.velocity_rad_per_second;
                if next_velocity.abs() > velocity_limit {
                    over_speed = true;
                    let normalized_overshoot =
                        (next_velocity.abs() - velocity_limit) / velocity_limit;
                    proposed_limit_integral += normalized_overshoot
                        .mul_add(normalized_overshoot, 0.0)
                        .min(1.0)
                        * self.config.step_s
                        / G1_MODEL_ACTUATORS as f64;
                }
                proposed_velocity[actuator] = next_velocity;
            }
            if over_speed {
                drive.clock.scope(step, |cx| {
                    limit_joint_speeds(
                        &mut governor,
                        &position,
                        &mut proposed_twist,
                        &mut proposed_velocity,
                        &mut workspace,
                        cx,
                    )
                })?;
            }
            for actuator in 0..G1_MODEL_ACTUATORS {
                let source = self.catalog.joints()[actuator];
                let next_position =
                    position[actuator] + proposed_velocity[actuator] * self.config.step_s;
                if next_position < source.lower_position_rad
                    || next_position > source.upper_position_rad
                {
                    let half_range = 0.5 * (source.upper_position_rad - source.lower_position_rad);
                    let overshoot = if next_position < source.lower_position_rad {
                        source.lower_position_rad - next_position
                    } else {
                        next_position - source.upper_position_rad
                    };
                    termination_reason = G1TerminationReason::JointPositionLimit;
                    terminal_guard_penalty += 200.0 + 100.0 * overshoot / half_range;
                    break 'rollout;
                }
                proposed_position[actuator] = next_position;
                let center = 0.5 * (source.lower_position_rad + source.upper_position_rad);
                let half_range = 0.5 * (source.upper_position_rad - source.lower_position_rad);
                let normalized = ((next_position - center) / half_range).abs();
                let soft_limit_excess = ((normalized - 0.80) / 0.20).max(0.0);
                proposed_limit_integral += {
                    let e2 = soft_limit_excess * soft_limit_excess;
                    e2 * e2
                } * self.config.step_s
                    / G1_MODEL_ACTUATORS as f64;
            }
            base.twist_body = proposed_twist;
            base.world_from_base = se3_exp_step_renorm(
                base.world_from_base,
                base.twist_body,
                self.config.step_s,
                &RenormPolicy::default(),
            )?
            .0;
            position = proposed_position;
            velocity = proposed_velocity;
            actuator_work_j = proposed_work_j;
            joint_limit_integral = proposed_limit_integral;
            speed_limit_dissipation_j = governor.dissipated_j;
            slip_integral = next_slip_integral;
            push_impulse_n_s += push_force_n * self.config.step_s;
            completed_steps = step + 1;
            contact = next_contact;
            let (desired_contact, target_clearance_m) =
                gait_targets(self.config.task, phase_signal);
            for foot in 0..2 {
                if contact[foot] != desired_contact[foot] {
                    contact_schedule_mismatch_integral += self.config.step_s;
                }
                if !desired_contact[foot] {
                    let clearance_error = minimum_sole_height_m[foot] - target_clearance_m[foot];
                    swing_clearance_error_integral +=
                        clearance_error * clearance_error * self.config.step_s;
                }
            }
            match contact {
                [true, true] => double_support_s += self.config.step_s,
                [false, false] => flight_s += self.config.step_s,
                _ => single_support_s += self.config.step_s,
            }
            let body_weight_n = self.total_mass_kg * GRAVITY_WORLD_M_PER_S2.z.abs();
            let excess_load = (total_normal_force_n / body_weight_n - 1.0).max(0.0);
            impact_integral += excess_load * excess_load * self.config.step_s;
            let updated_rotation = base.world_from_base.rotation();
            let updated_gravity_direction_body = updated_rotation
                .inverse()
                .rotate(Vec3::new(0.0, 0.0, -1.0))?;
            let world_velocity = updated_rotation.rotate(base.twist_body.linear)?;
            let speed_error = world_velocity.x - target_forward_speed_m_per_s;
            speed_error_integral += speed_error * speed_error * self.config.step_s;
            backward_distance_m += (-world_velocity.x).max(0.0) * self.config.step_s;
            // Per-step shaping reward for the learned-policy path: survival
            // bonus + forward progress − backward drift − actuator work.
            // (RL shaping signal — distinct from the CMA-ES objective.)
            if let Some(t) = learned_trace.as_deref_mut() {
                let progress = world_velocity.x.max(0.0) * self.config.step_s;
                let back = backward_distance_m - backward_before;
                let work = actuator_work_j - work_before;
                t.rewards
                    .push((0.4 + 2.0 * progress - 2.0 * back - 0.002 * work) as f32);
                t.done.push(false);
            }
            let height_error = base.world_from_base.translation().z - self.initial_base_height_m;
            let normalized_height_error = height_error / POSTURE_HEIGHT_SCALE_M;
            let tilt_sine = (updated_gravity_direction_body.x * updated_gravity_direction_body.x
                + updated_gravity_direction_body.y * updated_gravity_direction_body.y)
                .sqrt();
            let normalized_tilt = tilt_sine / POSTURE_TILT_SINE_SCALE;
            minimum_base_height_m = minimum_base_height_m.min(base.world_from_base.translation().z);
            maximum_tilt_sine = maximum_tilt_sine.max(tilt_sine);
            if !recovery_recorded
                && time_s + self.config.step_s >= G1_PUSH_END_S
                && tilt_sine <= RECOVERY_TILT_SINE
                && vec_norm(base.twist_body.angular) <= RECOVERY_ANGULAR_SPEED_RAD_PER_S
                && height_error.abs() <= RECOVERY_HEIGHT_ERROR_M
            {
                recovery_time_s = (time_s + self.config.step_s - G1_PUSH_END_S).max(0.0);
                recovery_recorded = true;
            }
            posture_integral += 0.5
                * (normalized_height_error * normalized_height_error
                    + normalized_tilt * normalized_tilt)
                * self.config.step_s;
            let lateral_position = base.world_from_base.translation().y;
            lateral_error_integral += {
                let u = lateral_position / LATERAL_POSITION_SCALE_M;
                u * u
            } * self.config.step_s;
            let forward_axis_world = updated_rotation.rotate(Vec3::new(1.0, 0.0, 0.0))?;
            heading_error_integral += {
                let u = forward_axis_world.y / HEADING_SINE_SCALE;
                u * u
            } * self.config.step_s;
            if base.world_from_base.translation().z < MINIMUM_UPRIGHT_HEIGHT_M {
                termination_reason = G1TerminationReason::BaseHeight;
            } else if updated_gravity_direction_body.z > MINIMUM_UPRIGHT_GRAVITY_Z {
                termination_reason = G1TerminationReason::BaseTilt;
            }
        }

        let final_time_s = completed_steps as f64 * self.config.step_s;
        if retain_trace
            && trace
                .last()
                .is_none_or(|sample| sample.time_s != final_time_s)
        {
            let kinematics = forward_kinematics_into(
                model,
                BaseState::prescribed(base.world_from_base, base.twist_body, Twist::zero()),
                &position,
                &velocity,
                &mut workspace,
            )?;
            trace.push(trace_sample(
                final_time_s,
                kinematics.world_from_link,
                contact,
            ));
        }
        let distance_m = base.world_from_base.translation().x - initial_x;
        // Falling is one distinct failure in addition to every skipped step.
        // This keeps the ordering strict even at the horizon boundary: a fall
        // on the final step is worse than completing the horizon upright, and
        // a fall one step earlier is worse again.
        let failed_horizon_steps =
            survival_charge_steps(self.step_count, completed_steps, termination_reason.fell());
        let completed_duration_s =
            (completed_steps as f64 * self.config.step_s).max(self.config.step_s);
        let target_forward_speed_m_per_s = match self.config.task {
            G1Task::Balance | G1Task::Stepping => 0.0,
            G1Task::Walking => self.config.target_forward_speed_m_per_s,
        };
        let speed_scale_m_per_s = target_forward_speed_m_per_s.max(0.25);
        let target_distance_m = (target_forward_speed_m_per_s * completed_duration_s).max(0.10);
        let body_weight_n = self.total_mass_kg * GRAVITY_WORLD_M_PER_S2.z.abs();
        let speed_tracking_error = speed_error_integral
            / (speed_scale_m_per_s * speed_scale_m_per_s * completed_duration_s);
        let normalized_stance_slip = slip_integral
            / (2.0
                * FOOT_CONTACT_POINTS_BODY_M.len() as f64
                * speed_scale_m_per_s
                * speed_scale_m_per_s
                * completed_duration_s);
        let normalized_contact_mismatch =
            contact_schedule_mismatch_integral / (2.0 * completed_duration_s);
        let normalized_clearance_error = swing_clearance_error_integral
            / (TARGET_SWING_CLEARANCE_M * TARGET_SWING_CLEARANCE_M * completed_duration_s);
        let cost_of_transport = actuator_work_j / (body_weight_n * target_distance_m);
        // v068 (cmaes-pvz): rebalance shaping weights for the whole-body 30-link
        // v067 kernel. The earlier weights were tuned for the 16-link v066 model
        // whose settling altitude was well above the 0.60 m height guard. The
        // v067 whole-body equilibrium settles lower (added arms/head/hands as
        // dynamic bodies), so the same penalty magnitudes now punish a
        // stabilizing prior that is doing small corrective work. The per-step
        // survival bonus is added below the same objective, so the optimizer
        // cannot game a single shaping rollup by collapsing early.
        let raw_shaping_score = match self.config.task {
            G1Task::Balance => {
                // Balance target is zero velocity; speed_err is a tiny numerical
                // scalar, slip/posture/contact are the real stability signals.
                // v068: remove the 30*flight term entirely (Balance is meant to
                // be near-stationary; penalizing zero-flight was anti-curriculum).
                4.0 * speed_tracking_error
                    + 12.0 * normalized_stance_slip
                    + 18.0 * posture_integral / completed_duration_s
                    + 12.0 * normalized_contact_mismatch
                    + 6.0 * lateral_error_integral / completed_duration_s
                    + 6.0 * heading_error_integral / completed_duration_s
                    + 4.0 * joint_limit_integral / completed_duration_s
                    + 2.0 * impact_integral / completed_duration_s
                    + 0.02 * cost_of_transport
                    + terminal_guard_penalty
            }
            G1Task::Stepping => {
                // Isolate the contact-mode transition before asking for
                // translation. The compact curriculum stage can therefore
                // learn genuine foot lift without sacrificing the stabilizer
                // merely to chase forward speed or stance slip.
                // v068: keep gait signals (contact_mismatch, clearance) dominant;
                // reduce posture weight so the whole-body inertia drift is not
                // punished; halve the flight penalty (the curriculum's whole-body
                // residual needs a little air to learn real stepping).
                2.0 * speed_tracking_error
                    + normalized_stance_slip
                    + 18.0 * posture_integral / completed_duration_s
                    + 260.0 * normalized_contact_mismatch
                    + 180.0 * normalized_clearance_error
                    + 14.0 * lateral_error_integral / completed_duration_s
                    + 10.0 * heading_error_integral / completed_duration_s
                    + 10.0 * joint_limit_integral / completed_duration_s
                    + 8.0 * impact_integral / completed_duration_s
                    + 0.02 * cost_of_transport
                    + 30.0 * flight_s / completed_duration_s
                    + terminal_guard_penalty
            }
            G1Task::Walking => {
                // Alternating support and real swing clearance dominate the
                // secondary score: a stable two-foot shuffle must not look
                // like successful walking. Survival remains lexicographically
                // primary through the separate uncompleted-step charge and
                // (v068) the per-step survival bonus.
                // v068: halve speed_err, slip, posture, CoT, flight. CoT was the
                // main culprit — it punishes any policy that lives long enough
                // to do real corrective work, which is exactly what the
                // whole-body prior needs. The per-step survival bonus below
                // (SURVIVAL_BONUS_PER_STEP * completed_steps) makes longer
                // survival visibly cheaper, so a slow stable walk is preferred
                // to a fast collapse.
                WALK_SPEED_WEIGHT * speed_tracking_error
                    - WALK_PROGRESS_REWARD
                        * (distance_m / target_distance_m).clamp(0.0, WALK_PROGRESS_CAP)
                    + 20.0 * normalized_stance_slip
                    + 12.0 * posture_integral / completed_duration_s
                    + WALK_CONTACT_WEIGHT * normalized_contact_mismatch
                    + 100.0 * normalized_clearance_error
                    + 12.0 * lateral_error_integral / completed_duration_s
                    + 10.0 * heading_error_integral / completed_duration_s
                    + 20.0 * backward_distance_m / target_distance_m
                    + 8.0 * joint_limit_integral / completed_duration_s
                    + 6.0 * impact_integral / completed_duration_s
                    + 0.04 * cost_of_transport
                    + 20.0 * flight_s / completed_duration_s
                    + terminal_guard_penalty
            }
        };
        if !raw_shaping_score.is_finite() {
            return Err(G1WalkingError::NonFiniteObjective);
        }
        let bounded_shaping_score =
            SHAPING_SCORE_LIMIT * det::tanh(raw_shaping_score / SHAPING_SCORE_SCALE);
        // Per-step survival bonus (cmaes-pvz, v068): the optimizer cannot game
        // a single shaping rollup by collapsing early, because longer survival
        // is visibly cheaper (bounded by SURVIVAL_BONUS_LIMIT = 0.4 * 720 = 288,
        // below the SHAPING_SCORE_LIMIT cap of 400 so it can never offset a fall
        // penalty but is enough to break ties between a slow stable walk and a
        // fast collapse).
        let survival_bonus = (SURVIVAL_BONUS_PER_STEP
            * (completed_steps as f64).min(MAX_BONUSED_STEPS))
        .min(SURVIVAL_BONUS_LIMIT);
        let objective = UNCOMPLETED_STEP_PENALTY * failed_horizon_steps as f64
            + bounded_shaping_score
            - survival_bonus;
        if !objective.is_finite()
            || !speed_limit_dissipation_j.is_finite()
            || speed_limit_dissipation_j < 0.0
        {
            return Err(G1WalkingError::NonFiniteObjective);
        }
        if let Some(t) = learned_trace {
            if let Some(last) = t.done.last_mut() {
                *last = termination_reason.fell();
            }
            t.completed_steps = completed_steps;
            t.termination = termination_reason;
            t.objective = objective;
        }
        Ok(G1WalkingReceipt {
            objective,
            distance_m,
            speed_error_integral,
            actuator_work_j,
            slip_integral,
            posture_integral,
            joint_limit_integral,
            speed_limit_dissipation_j,
            impact_integral,
            backward_distance_m,
            lateral_error_integral,
            heading_error_integral,
            contact_schedule_mismatch_integral,
            swing_clearance_error_integral,
            single_support_s,
            double_support_s,
            flight_s,
            push_impulse_n_s,
            recovery_time_s,
            minimum_base_height_m,
            maximum_tilt_sine,
            maximum_abs_terrain_height_m,
            completed_steps,
            maximum_body_penetration_m,
            termination_reason,
            trace,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct TerrainSurface {
    height_m: f64,
    normal_world: Vec3,
}

fn tangential_velocity(velocity: Vec3, normal: Vec3) -> Vec3 {
    // Near normal incidence, v - n (v·n) can leave roundoff at impact
    // speed in a much smaller slip. The outer cross keeps the residual
    // proportional to slip speed even for a rounded terrain normal.
    normal
        .cross(velocity.cross(normal))
        .scale(1.0 / normal.dot(normal))
}

/// Each sole point loads one surface, even when several boxes describe the
/// same floor. A shelf entirely above the point cannot push it upwards.
fn sole_surface(
    challenge: G1Challenge,
    point: Vec3,
    contacts: &[PreparedContactObstacle],
) -> TerrainSurface {
    let mut surface = terrain_surface(challenge, point.x, point.y);
    for body in contacts {
        let [x, y, z] = body.center_m;
        let [hx, hy, hz] = body.half_extents_m;
        if !body.is_support || z + hz <= surface.height_m || point.z < z - hz {
            continue;
        }
        let dx = point.x - x;
        let dy = point.y - y;
        let local_x = body.cos_yaw * dx + body.sin_yaw * dy;
        let local_y = body.cos_yaw * dy - body.sin_yaw * dx;
        if local_x.abs() <= hx && local_y.abs() <= hy {
            surface = TerrainSurface {
                height_m: z + hz,
                normal_world: Vec3::new(0.0, 0.0, 1.0),
            };
        }
    }
    surface
}

fn terrain_surface(challenge: G1Challenge, x_m: f64, y_m: f64) -> TerrainSurface {
    if challenge == G1Challenge::Flat {
        return TerrainSurface {
            height_m: 0.0,
            normal_world: Vec3::new(0.0, 0.0, 1.0),
        };
    }
    let phase = G1_TERRAIN_WAVENUMBER_RAD_PER_M * x_m;
    let (sine, cosine) = det::sin_cos(phase);
    let lateral_scale = 1.0 + 0.20 * det::sin(3.0 * y_m);
    let height_m = G1_TERRAIN_AMPLITUDE_M * sine * sine * lateral_scale;
    let gradient_x = G1_TERRAIN_AMPLITUDE_M
        * 2.0
        * sine
        * cosine
        * G1_TERRAIN_WAVENUMBER_RAD_PER_M
        * lateral_scale;
    let gradient_y = G1_TERRAIN_AMPLITUDE_M * sine * sine * 0.60 * det::cos(3.0 * y_m);
    let raw_normal = Vec3::new(-gradient_x, -gradient_y, 1.0);
    TerrainSurface {
        height_m,
        normal_world: raw_normal.scale(1.0 / vec_norm(raw_normal)),
    }
}

fn challenge_push_force_n(challenge: G1Challenge, time_s: f64) -> f64 {
    if challenge == G1Challenge::Flat || !(G1_PUSH_START_S..=G1_PUSH_END_S).contains(&time_s) {
        return 0.0;
    }
    let phase = (time_s - G1_PUSH_START_S) / (G1_PUSH_END_S - G1_PUSH_START_S);
    G1_PUSH_PEAK_FORCE_N * det::sin(core::f64::consts::PI * phase).max(0.0)
}

fn vec_norm(vector: Vec3) -> f64 {
    vector.dot(vector).sqrt()
}

const fn survival_charge_steps(total_steps: usize, completed_steps: usize, fell: bool) -> usize {
    debug_assert!(completed_steps <= total_steps);
    total_steps - completed_steps + fell as usize
}

fn validate_config(config: &G1WalkingConfig) -> Result<(), G1WalkingError> {
    for (index, obstacle) in config.obstacles.iter().enumerate() {
        let fields = [
            ("center_x", obstacle.center_m[0]),
            ("center_y", obstacle.center_m[1]),
            ("center_z", obstacle.center_m[2]),
            ("half_x", obstacle.half_extents_m[0]),
            ("half_y", obstacle.half_extents_m[1]),
            ("half_z", obstacle.half_extents_m[2]),
            ("yaw", obstacle.yaw_rad),
        ];
        for (_field, value) in fields {
            if !value.is_finite() {
                let _ = index;
                return Err(G1WalkingError::InvalidConfig { field: "obstacles" });
            }
        }
        if obstacle.half_extents_m[0] <= 0.0
            || obstacle.half_extents_m[1] <= 0.0
            || obstacle.half_extents_m[2] <= 0.0
        {
            return Err(G1WalkingError::InvalidConfig {
                field: concat!("obstacles[", "].half_extents_m"),
            });
        }
    }
    for (value, field) in [
        (config.step_s, "step_s"),
        (config.duration_s, "duration_s"),
        (
            config.target_forward_speed_m_per_s,
            "target_forward_speed_m_per_s",
        ),
        (config.gait_frequency_hz, "gait_frequency_hz"),
    ] {
        if !value.is_finite() {
            return Err(G1WalkingError::InvalidConfig { field });
        }
    }
    if config.step_s <= 0.0 {
        return Err(G1WalkingError::InvalidConfig { field: "step_s" });
    }
    if config.duration_s <= 0.0 {
        return Err(G1WalkingError::InvalidConfig {
            field: "duration_s",
        });
    }
    if config.target_forward_speed_m_per_s < 0.0 {
        return Err(G1WalkingError::InvalidConfig {
            field: "target_forward_speed_m_per_s",
        });
    }
    if config.gait_frequency_hz <= 0.0 {
        return Err(G1WalkingError::InvalidConfig {
            field: "gait_frequency_hz",
        });
    }
    if config.trace_stride == 0 {
        return Err(G1WalkingError::InvalidConfig {
            field: "trace_stride",
        });
    }
    Ok(())
}

fn rounded_step_count(config: &G1WalkingConfig) -> Result<usize, G1WalkingError> {
    let count = (config.duration_s / config.step_s).round();
    if !(count.is_finite() && (1.0..=10_000.0).contains(&count)) {
        return Err(G1WalkingError::InvalidConfig {
            field: "duration_s / step_s",
        });
    }
    Ok(count as usize)
}

fn gait_targets(task: G1Task, phase_signal: f64) -> ([bool; 2], [f64; 2]) {
    if task == G1Task::Balance {
        return ([true, true], [0.0, 0.0]);
    }
    let swing_progress =
        ((phase_signal.abs() - GAIT_SWITCH_WINDOW) / (1.0 - GAIT_SWITCH_WINDOW)).clamp(0.0, 1.0);
    let swing_clearance_m = TARGET_SWING_CLEARANCE_M * swing_progress;
    if phase_signal > GAIT_SWITCH_WINDOW {
        ([false, true], [swing_clearance_m, 0.0])
    } else if phase_signal < -GAIT_SWITCH_WINDOW {
        ([true, false], [0.0, swing_clearance_m])
    } else {
        ([true, true], [0.0, 0.0])
    }
}

const fn reference_posture() -> [f64; G1_MODEL_ACTUATORS] {
    [
        -0.20, 0.0, 0.0, 0.42, -0.22, 0.0, -0.20, 0.0, 0.0, 0.42, -0.22, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.10, 0.0, 0.30, 0.0, 0.0, 0.0, 0.0, -0.10, 0.0, 0.30, 0.0, 0.0, 0.0,
    ]
}

fn initial_height(
    catalog: &CatalogRobotModel,
    position: &[f64; G1_MODEL_ACTUATORS],
) -> Result<f64, G1WalkingError> {
    let kinematics = forward_kinematics(
        catalog.model(),
        BaseState::stationary(Se3::identity()),
        position,
        &[0.0; G1_MODEL_ACTUATORS],
    )?;
    let mut minimum_contact_z = f64::INFINITY;
    for link in [LEFT_FOOT_LINK, RIGHT_FOOT_LINK] {
        for point_body in FOOT_CONTACT_POINTS_BODY_M {
            let point = kinematics.world_from_link[link].transform_point(point_body)?;
            minimum_contact_z = minimum_contact_z.min(point.z);
        }
    }
    Ok(-minimum_contact_z - static_contact_indentation_m(catalog))
}

fn static_contact_indentation_m(catalog: &CatalogRobotModel) -> f64 {
    let total_mass_kg = catalog
        .model()
        .links()
        .iter()
        .map(|link| link.inertia().mass())
        .sum::<f64>();
    let contact_count = 2.0 * FOOT_CONTACT_POINTS_BODY_M.len() as f64;
    let force_per_patch_n = total_mass_kg * GRAVITY_WORLD_M_PER_S2.z.abs() / contact_count;
    let hertz_coefficient = (4.0 / 3.0) * FOOT_REDUCED_MODULUS_PA * FOOT_EFFECTIVE_RADIUS_M.sqrt();
    det::pow(force_per_patch_n / hertz_coefficient, 2.0 / 3.0)
}

// Unbounded request. The downstream SignalLimiter owns the actuator envelope.
#[allow(clippy::too_many_arguments)]
fn requested_torque(
    limits: &[f64; G1_MODEL_ACTUATORS],
    reference: &[f64; G1_MODEL_ACTUATORS],
    position: &[f64; G1_MODEL_ACTUATORS],
    velocity: &[f64; G1_MODEL_ACTUATORS],
    residual: &[f64; G1_POLICY_ACTUATORS],
    phase_signal: f64,
    body_angular_velocity_rad_per_s: Vec3,
    time_s: f64,
) -> [f64; G1_MODEL_ACTUATORS] {
    // v069 (cmaes-zi6): smoothstep gate on the arm-swing reflex. See
    // ARM_SWING_GATE_START_S / ARM_SWING_GATE_END_S for the rationale.
    let swing_scale = arm_swing_scale(time_s);
    let mut force = [0.0; G1_MODEL_ACTUATORS];
    for actuator in 0..G1_POLICY_ACTUATORS {
        let effort_limit = limits[actuator];
        let proportional_gain = if matches!(actuator, 3 | 9) {
            95.0
        } else {
            58.0
        };
        let derivative_gain = if matches!(actuator, 3 | 9) { 3.8 } else { 2.5 };
        let posture = proportional_gain * (reference[actuator] - position[actuator])
            - derivative_gain * velocity[actuator];
        // Mode 11 raises the four hip pitch/roll limits from 88 to 139 N m.
        // Preserve the learned v6 residual envelope instead of silently
        // amplifying every existing policy coordinate by 58%.
        let policy_effort_scale = if matches!(actuator, 0 | 1 | 6 | 7) {
            88.0 / 139.0
        } else {
            1.0
        };
        let residual_force =
            RESIDUAL_EFFORT_FRACTION * effort_limit * policy_effort_scale * residual[actuator];
        force[actuator] = posture + residual_force;
    }

    // The remaining fourteen source joints are not fake display motion. They
    // are integrated by the same articulated owner with their official
    // inertias and limits. A small disclosed reflex swings the shoulders
    // opposite the gait phase, bends the elbows, and damps body pitch/roll.
    let mut target = *reference;
    target[15] -= ARM_SWING_AMPLITUDE_RAD * phase_signal * swing_scale
        + ARM_ROLL_DAMPING_TARGET_S * body_angular_velocity_rad_per_s.y;
    target[22] += ARM_SWING_AMPLITUDE_RAD * phase_signal * swing_scale
        - ARM_ROLL_DAMPING_TARGET_S * body_angular_velocity_rad_per_s.y;
    target[16] -= ARM_ROLL_DAMPING_TARGET_S * body_angular_velocity_rad_per_s.x;
    target[23] -= ARM_ROLL_DAMPING_TARGET_S * body_angular_velocity_rad_per_s.x;
    target[18] += 0.08 * phase_signal.abs() * swing_scale;
    target[25] += 0.08 * phase_signal.abs() * swing_scale;
    for actuator in G1_POLICY_ACTUATORS..G1_MODEL_ACTUATORS {
        let local = if actuator < 22 {
            actuator - 15
        } else {
            actuator - 22
        };
        let (proportional_gain, derivative_gain) = match local {
            0..=2 => (32.0, 3.2),
            3 => (26.0, 2.6),
            _ => (12.0, 1.2),
        };
        let reflex = proportional_gain * (target[actuator] - position[actuator])
            - derivative_gain * velocity[actuator];
        force[actuator] = reflex;
    }
    force
}

fn normal_request(interface: InterfaceSystemRef, step_s: f64) -> NormalPatchRequest {
    NormalPatchRequest {
        identity: NormalPatchIdentity {
            model_id: G1_WALKING_MODEL_ID.to_owned(),
            source_id: "estimated-rubber-foot-sphere".to_owned(),
            state_id: "g1-walking-rollout-contact-state".to_owned(),
        },
        interface,
        law: NormalPatchLaw::HuntCrossleySphere {
            effective_radius_m: FOOT_EFFECTIVE_RADIUS_M,
            reduced_modulus_pa: FOOT_REDUCED_MODULUS_PA,
            dissipation_s_per_m: 0.25,
        },
        geometry: NormalPatchGeometry::SpherePlane,
        indentation_m: 0.0,
        indentation_rate_m_per_s: 0.0,
        step_s,
        line_load_n_per_m: 0.0,
        applicability: ApplicabilityInput {
            half_space_depth_m: 0.12,
            layer_thickness_m: 0.06,
            yield_strength_pa: 20.0e6,
            characteristic_rate_m_per_s: 8.0,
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
            radius_relative: 0.20,
            modulus_relative: 0.50,
            load_relative: 0.0,
        },
    }
}

fn trace_sample(time_s: f64, world_from_link: &[Se3], foot_contact: [bool; 2]) -> G1TraceSample {
    let mut link_pose = [[0.0; G1_LINK_POSE_WORDS]; G1_LINK_COUNT];
    for (output, pose) in link_pose.iter_mut().zip(world_from_link) {
        let translation = pose.translation();
        let rotation = pose.rotation();
        let quaternion = rotation.as_quat();
        *output = [
            translation.x,
            translation.y,
            translation.z,
            quaternion.w,
            quaternion.x,
            quaternion.y,
            quaternion.z,
        ];
    }
    G1TraceSample {
        time_s,
        link_pose,
        foot_contact,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_dfo::{CmaConfig, CmaFamily, CmaOptimizer};
    use fs_mbd::articulated::free_floating_forward_dynamics;

    /// G0. Use the prepared wall's measured overlap and outward normal.
    #[test]
    fn obstacle_force_follows_approach_and_releases_on_separation() -> Result<(), G1WalkingError> {
        let wall = PreparedContactObstacle::from_obstacle(&ObstacleBox {
            center_m: [0.0; 3],
            half_extents_m: [0.5; 3],
            yaw_rad: 0.0,
            role: BodyRole::KeepOut,
        });
        let (depth, n, _) = wall.contact(&[0.5625, 0.0, 0.0], 0.125).expect("overlap");
        let velocity = Vec3::new(-6.0, 0.03, -0.04);
        let force = OBSTACLE_CONTACT
            .force_on_a(depth, n, velocity)?
            .expect("load");
        // 1/16 m indentation and 6 m/s approach give 875 + 1,920 N.
        assert_eq!(force.x, 2795.0);
        assert!(force.y * velocity.y + force.z * velocity.z < 0.0);
        assert!(force.y.hypot(force.z) <= 0.45 * force.x);
        assert_eq!(
            OBSTACLE_CONTACT.force_on_a(depth, n, velocity.scale(-1.0))?,
            None
        );
        assert_eq!(OBSTACLE_CONTACT.force_on_a(0.0, n, velocity)?, None);
        assert!(OBSTACLE_CONTACT.force_on_a(f64::MAX, n, velocity).is_err());
        Ok(())
    }

    fn curriculum_coordinates() -> Vec<f64> {
        G1_WALKING_BIAS_MEAN
            .into_iter()
            .chain(G1_WALKING_PHASE_MEAN)
            .chain(G1_WALKING_FEEDBACK_MEAN)
            .collect()
    }

    fn policy_from_curriculum_coordinates(coordinates: &[f64]) -> [f64; G1_POLICY_DIMENSION] {
        assert_eq!(coordinates.len(), 7 * G1_POLICY_ACTUATORS);
        let mut policy = [0.0; G1_POLICY_DIMENSION];
        for actuator in 0..G1_POLICY_ACTUATORS {
            let row = actuator * G1_POLICY_FEATURES_PER_ACTUATOR;
            policy[row] = coordinates[actuator];
            policy[row + 1] = coordinates[G1_POLICY_ACTUATORS + 2 * actuator];
            policy[row + 2] = coordinates[G1_POLICY_ACTUATORS + 2 * actuator + 1];
            for (feedback, signal) in [31, 32, 34, 35].into_iter().enumerate() {
                policy[row + signal * 8] =
                    coordinates[3 * G1_POLICY_ACTUATORS + 4 * actuator + feedback];
            }
        }
        policy
    }

    #[derive(Debug, Clone, Copy)]
    struct CalibrationConstraints {
        minimum_distance_m: f64,
        maximum_lateral_error_integral: f64,
        maximum_heading_error_integral: f64,
    }

    impl CalibrationConstraints {
        const FORWARD_ONLY: Self = Self {
            minimum_distance_m: 0.0,
            maximum_lateral_error_integral: f64::INFINITY,
            maximum_heading_error_integral: f64::INFINITY,
        };

        const TRACKED_WALK: Self = Self {
            minimum_distance_m: 0.30,
            maximum_lateral_error_integral: 0.50,
            maximum_heading_error_integral: 1.00,
        };
    }

    fn optimize_curriculum_stage(
        label: &str,
        configs: &[G1WalkingConfig],
        initial: Vec<f64>,
        sigma: f64,
        generations: usize,
        seed: u64,
        constraints: CalibrationConstraints,
    ) -> Vec<f64> {
        const POPULATION: usize = 16;
        assert!(!configs.is_empty(), "calibration needs an environment");
        let evaluators = configs
            .iter()
            .cloned()
            .map(|config| G1WalkingEvaluator::new(config).expect("calibration evaluator"))
            .collect::<Vec<_>>();
        let mut cma_config = CmaConfig::standard(
            CmaFamily::Full,
            initial,
            sigma,
            POPULATION * generations,
            seed,
        );
        cma_config.population_size = Some(POPULATION);
        let mut optimizer = CmaOptimizer::new(cma_config).expect("calibration CMA");
        for generation in 0..generations {
            let candidates = optimizer.ask().expect("calibration ask");
            let objectives = candidates
                .candidates()
                .iter()
                .map(|coordinates| {
                    let policy = policy_from_curriculum_coordinates(coordinates);
                    evaluators
                        .iter()
                        .map(|evaluator| {
                            let receipt = evaluator.evaluate(&policy).expect("calibration rollout");
                            // The publication test rejects a curriculum that
                            // spends 0.10 s or more fully airborne. Put that
                            // boundary into calibration instead of discovering
                            // after a costly retune that the best scalar
                            // objective learned a jump. The one-step margin
                            // respects the test's strict `<`.
                            let calibration_limit_s =
                                (MAX_CURRICULUM_FLIGHT_S - evaluator.config.step_s).max(0.0);
                            let normalized_violation =
                                if receipt.termination_reason == G1TerminationReason::Horizon {
                                    0.0
                                } else {
                                    1.0
                                } + (receipt.flight_s - calibration_limit_s).max(0.0)
                                    / MAX_CURRICULUM_FLIGHT_S
                                    + (constraints.minimum_distance_m - receipt.distance_m)
                                        .max(0.0)
                                        / constraints.minimum_distance_m.max(1.0)
                                    + (receipt.lateral_error_integral
                                        - constraints.maximum_lateral_error_integral)
                                        .max(0.0)
                                        / constraints.maximum_lateral_error_integral
                                    + (receipt.heading_error_integral
                                        - constraints.maximum_heading_error_integral)
                                        .max(0.0)
                                        / constraints.maximum_heading_error_integral;
                            // Feasibility is lexicographically ahead of the
                            // smooth rollout objective. Without the fixed
                            // per-environment charge, the optimizer can trade
                            // a few extra airborne steps for slightly better
                            // heading and still appear to improve.
                            let feasibility_penalty = if normalized_violation > 0.0 {
                                1.0e9 + 1.0e6 * normalized_violation
                            } else {
                                0.0
                            };
                            receipt.objective + feasibility_penalty
                        })
                        .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let snapshot = optimizer
                .tell(&candidates, &objectives)
                .expect("calibration tell");
            if generation % 20 == 19 || generation + 1 == generations {
                let best = snapshot.best.as_ref().expect("calibration best");
                let policy = policy_from_curriculum_coordinates(&best.point);
                for evaluator in &evaluators {
                    let receipt = evaluator
                        .evaluate(&policy)
                        .expect("calibration best receipt");
                    eprintln!(
                        "{label} generation={} sigma={:.6} challenge={:?} objective={:.6} steps={} distance={:.6} lateral={:.6} heading={:.6} flight={:.6} single_support={:.6} ending={:?}",
                        generation + 1,
                        snapshot.sigma,
                        evaluator.config.challenge,
                        receipt.objective,
                        receipt.completed_steps,
                        receipt.distance_m,
                        receipt.lateral_error_integral,
                        receipt.heading_error_integral,
                        receipt.flight_s,
                        receipt.single_support_s,
                        receipt.termination_reason,
                    );
                }
            }
        }
        optimizer
            .snapshot()
            .best
            .expect("calibration completed best")
            .point
    }

    #[test]
    #[ignore = "deterministic offline provenance for the checked-in mode-11 curriculum"]
    fn recalibrate_mode_11_curriculum() {
        let short = optimize_curriculum_stage(
            "flat-0.65s",
            &[G1WalkingConfig {
                duration_s: 0.65,
                ..G1WalkingConfig::default()
            }],
            curriculum_coordinates(),
            0.08,
            120,
            0x4731_5060,
            CalibrationConstraints::FORWARD_ONLY,
        );
        let medium = optimize_curriculum_stage(
            "flat-1.0s",
            &[G1WalkingConfig {
                duration_s: 1.0,
                ..G1WalkingConfig::default()
            }],
            short,
            0.055,
            140,
            0x4731_5061,
            CalibrationConstraints::FORWARD_ONLY,
        );
        let long = optimize_curriculum_stage(
            "flat-1.5s",
            &[G1WalkingConfig::default()],
            medium,
            0.04,
            180,
            0x4731_5062,
            CalibrationConstraints::FORWARD_ONLY,
        );
        let robust = optimize_curriculum_stage(
            "flat-plus-terrain-push-1.5s",
            &[
                G1WalkingConfig::default(),
                G1WalkingConfig {
                    challenge: G1Challenge::TerrainAndPush,
                    ..G1WalkingConfig::default()
                },
            ],
            long,
            0.025,
            220,
            0x4731_5063,
            CalibrationConstraints::TRACKED_WALK,
        );
        let flat_evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default()).unwrap();
        let challenge_evaluator = G1WalkingEvaluator::new(G1WalkingConfig {
            challenge: G1Challenge::TerrainAndPush,
            ..G1WalkingConfig::default()
        })
        .unwrap();
        let policy = policy_from_curriculum_coordinates(&robust);
        let flat = flat_evaluator.evaluate(&policy).unwrap();
        let challenge = challenge_evaluator.evaluate(&policy).unwrap();
        eprintln!("MODE11_CALIBRATION_FLAT={flat:?}");
        eprintln!("MODE11_CALIBRATION_CHALLENGE={challenge:?}");
        eprintln!("MODE11_CALIBRATION_COORDINATES={robust:#?}");
        assert_eq!(flat.termination_reason, G1TerminationReason::Horizon);
        assert_eq!(challenge.termination_reason, G1TerminationReason::Horizon);
        for receipt in [&flat, &challenge] {
            assert!(receipt.distance_m >= 0.30, "receipt: {receipt:?}");
            assert!(
                receipt.flight_s < MAX_CURRICULUM_FLIGHT_S,
                "receipt: {receipt:?}"
            );
            assert!(
                receipt.lateral_error_integral <= 0.50,
                "receipt: {receipt:?}"
            );
            assert!(
                receipt.heading_error_integral <= 1.00,
                "receipt: {receipt:?}"
            );
        }
    }
    // v069 follow-up (cmaes-zi6): 3-stage retune for the 30-link whole-body
    // catalog (drops the terrain-push stage which trips a joint position
    // limit under the v069 dynamics — that stage is a follow-up to a
    // curriculum that's already better than the v0.6.6 baked-in one).
    // Prints the final 105-element coordinate array as Rust source we can
    // paste into G1_WALKING_BIAS_MEAN / G1_WALKING_PHASE_MEAN /
    // G1_WALKING_FEEDBACK_MEAN. Reduced generations per stage so the full
    // 3-stage run fits in ~4 minutes on the dev box.
    #[test]
    #[ignore = "offline curriculum retune; re-run to refresh the v0.6.9 curriculum constants"]
    fn retune_three_stage_curriculum_v069() {
        let short = optimize_curriculum_stage(
            "flat-0.65s",
            &[G1WalkingConfig {
                duration_s: 0.65,
                ..G1WalkingConfig::default()
            }],
            curriculum_coordinates(),
            0.08,
            80,
            0x4731_5060,
            CalibrationConstraints::FORWARD_ONLY,
        );
        let medium = optimize_curriculum_stage(
            "flat-1.0s",
            &[G1WalkingConfig {
                duration_s: 1.0,
                ..G1WalkingConfig::default()
            }],
            short,
            0.055,
            100,
            0x4731_5061,
            CalibrationConstraints::FORWARD_ONLY,
        );
        let long = optimize_curriculum_stage(
            "flat-1.5s",
            &[G1WalkingConfig::default()],
            medium,
            0.04,
            120,
            0x4731_5062,
            CalibrationConstraints::FORWARD_ONLY,
        );
        let flat_evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default()).unwrap();
        let policy = policy_from_curriculum_coordinates(&long);
        let flat = flat_evaluator.evaluate(&policy).unwrap();
        eprintln!("V069_CURRICULUM_FLAT={flat:?}");
        eprintln!("V069_CURRICULUM_COORDINATES={long:#?}");
        eprintln!("\n=== BEGIN RUST SOURCE FOR KERNEL CONSTANTS ===\n");
        eprintln!("const G1_WALKING_BIAS_MEAN: [f64; G1_POLICY_ACTUATORS] = [");
        for c in long.iter().take(G1_POLICY_ACTUATORS) {
            eprintln!("    {:.20},", c);
        }
        eprintln!("];\n");
        eprintln!("const G1_WALKING_PHASE_MEAN: [f64; 2 * G1_POLICY_ACTUATORS] = [");
        for c in long
            .iter()
            .skip(G1_POLICY_ACTUATORS)
            .take(2 * G1_POLICY_ACTUATORS)
        {
            eprintln!("    {:.20},", c);
        }
        eprintln!("];\n");
        eprintln!("const G1_WALKING_FEEDBACK_MEAN: [f64; 4 * G1_POLICY_ACTUATORS] = [");
        for c in long.iter().skip(3 * G1_POLICY_ACTUATORS) {
            eprintln!("    {:.20},", c);
        }
        eprintln!("];");
        eprintln!("\n=== END RUST SOURCE ===\n");
        assert_eq!(flat.termination_reason, G1TerminationReason::Horizon);
        assert_eq!(flat.completed_steps, flat_evaluator.step_count);
    }

    #[test]
    fn zero_policy_rollout_is_deterministic_and_owner_derived() -> Result<(), G1WalkingError> {
        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default())?;
        let parameters = vec![0.0; fs_mbd::robot_models::G1_POLICY_DIMENSION];
        let first = evaluator.trace(&parameters)?;
        let second = evaluator.trace(&parameters)?;
        assert_eq!(first, second);
        assert!(first.trace.len() >= 5);
        assert_eq!(first.trace[0].link_pose.len(), G1_LINK_COUNT);
        assert!(first.objective.is_finite());
        assert!(first.completed_steps > 0);
        // v069: with the arm-swing gate, the zero policy can still hit
        // a joint position limit on the upper-body links before the base
        // height guard fires. Either termination is a fair, deterministic
        // outcome for the zero policy (a baseline, not a learned policy).
        assert!(matches!(
            first.termination_reason,
            G1TerminationReason::BaseHeight | G1TerminationReason::JointPositionLimit
        ));
        let support_time = first.single_support_s + first.double_support_s + first.flight_s;
        assert!(
            (support_time - first.completed_steps as f64 * evaluator.config.step_s).abs() < 1.0e-9
        );
        Ok(())
    }

    #[test]
    fn evaluator_refuses_wrong_policy_shape_and_invalid_controls() -> Result<(), G1WalkingError> {
        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default())?;
        assert!(matches!(
            evaluator.evaluate(&[]),
            Err(G1WalkingError::Policy(
                fs_mbd::robot_models::G1PolicyError::ParameterCount { .. }
            ))
        ));
        assert!(matches!(
            G1WalkingEvaluator::new(G1WalkingConfig {
                step_s: 0.0,
                ..G1WalkingConfig::default()
            }),
            Err(G1WalkingError::InvalidConfig { field: "step_s" })
        ));
        Ok(())
    }

    /// G0/G3. Brake one knee in flight. Sum the moving links independently of
    /// the governor's mass matrix, including their moments about the world origin.
    #[test]
    fn knee_speed_limit_preserves_airborne_momentum() -> Result<(), G1WalkingError> {
        use fs_mbd::articulated::free_floating_momentum;

        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default())?;
        let drive = controller::Drive::new(&evaluator)?;
        let model = evaluator.catalog.model();
        let mut workspace = ArticulatedWorkspace::new(model);
        let mut governor = SpeedGovernor::new(&evaluator.catalog, TreeBoundary::FreeFloating)?;
        let q = evaluator.reference_position;
        let max = evaluator.catalog.joints()[3].velocity_rad_per_second;
        let mut base = FreeFloatingBaseState::stationary(Se3::identity());
        let mut v = [0.0; G1_MODEL_ACTUATORS];
        v[3] = max + 0.25;
        let free = v;
        let before = free_floating_momentum(model, base, &q, &v)?;
        drive.clock.scope(0, |cx| {
            limit_joint_speeds(
                &mut governor,
                &q,
                &mut base.twist_body,
                &mut v,
                &mut workspace,
                cx,
            )
        })?;
        let after = free_floating_momentum(model, base, &q, &v)?;
        assert_eq!(v[3], max);
        assert_ne!(base.twist_body, Twist::zero());
        assert!(vec_norm(after.linear_momentum_world - before.linear_momentum_world) < 1e-9);
        assert!(vec_norm(after.angular_momentum_world - before.angular_momentum_world) < 1e-9);
        assert!(after.kinetic_energy < before.kinetic_energy);
        let lost = governor.dissipated_j;
        assert!(lost > 0.0);
        assert!((before.kinetic_energy - after.kinetic_energy - lost).abs() < 1e-9);
        let delta: [f64; G1_MODEL_ACTUATORS] = core::array::from_fn(|i| v[i] - free[i]);
        let impulse = fs_mbd::articulated::inverse_dynamics_into(
            model,
            BaseState::prescribed(base.world_from_base, Twist::zero(), base.twist_body),
            &q,
            &[0.0; G1_MODEL_ACTUATORS],
            &delta,
            Vec3::default(),
            &[Wrench::default(); G1_LINK_COUNT],
            &mut workspace,
        )?
        .generalized_force;
        for (i, &p) in impulse.iter().enumerate() {
            if i != 3 {
                assert!(p.abs() < 1e-9, "free joint {i}: {p}");
            }
        }
        assert!((lost + 0.5 * impulse[3] * (free[3] + v[3])).abs() < 1e-9);
        let held = (base.twist_body, v);
        drive.clock.scope(1, |cx| {
            limit_joint_speeds(
                &mut governor,
                &q,
                &mut base.twist_body,
                &mut v,
                &mut workspace,
                cx,
            )
        })?;
        assert_eq!(held, (base.twist_body, v));
        assert_eq!(governor.dissipated_j, lost);
        // A small overspeed must also transmit its reaction to the base.
        v[3] = max + 1e-8;
        let before = free_floating_momentum(model, base, &q, &v)?;
        drive.clock.scope(2, |cx| {
            limit_joint_speeds(
                &mut governor,
                &q,
                &mut base.twist_body,
                &mut v,
                &mut workspace,
                cx,
            )
        })?;
        let after = free_floating_momentum(model, base, &q, &v)?;
        assert!(vec_norm(after.linear_momentum_world - before.linear_momentum_world) < 1e-10);
        assert!(vec_norm(after.angular_momentum_world - before.angular_momentum_world) < 1e-10);
        Ok(())
    }

    #[test]
    fn joint_limit_preserves_the_completed_prefix() -> Result<(), G1WalkingError> {
        // G3. Drive the knees toward extension. The last accepted state must
        // be identical to a rollout that ends just before the refused step.
        struct ExtendKnees;
        impl LearnedG1Policy for ExtendKnees {
            fn act(&mut self, _: &G1PolicyObservation, _: usize) -> [f64; G1_POLICY_ACTUATORS] {
                let mut action = [0.0; G1_POLICY_ACTUATORS];
                action[3] = -1.0;
                action[9] = -1.0;
                action
            }
        }
        let mut config = G1WalkingConfig {
            trace_stride: 1,
            ..G1WalkingConfig::default()
        };
        let mut episode = EpisodeTrace::default();
        let stopped = G1WalkingEvaluator::new(config.clone())?
            .rollout_learned_traced(&mut ExtendKnees, &mut episode)?;
        assert_eq!(
            stopped.termination_reason,
            G1TerminationReason::JointPositionLimit
        );
        assert_eq!(stopped.completed_steps, episode.rewards.len());
        assert_eq!(episode.done.last(), Some(&true));
        assert_eq!(stopped.trace.len(), stopped.completed_steps + 1);
        config.duration_s = stopped.completed_steps as f64 * config.step_s;
        let prefix = G1WalkingEvaluator::new(config)?
            .rollout_learned_traced(&mut ExtendKnees, &mut episode)?;
        assert_eq!(prefix.termination_reason, G1TerminationReason::Horizon);
        assert_eq!(episode.rewards.len(), prefix.completed_steps);
        assert_eq!(episode.done.len(), prefix.completed_steps);
        assert_eq!(episode.done.last(), Some(&false));
        assert_eq!(stopped.trace, prefix.trace);
        assert_eq!(stopped.actuator_work_j, prefix.actuator_work_j);
        assert_eq!(stopped.slip_integral, prefix.slip_integral);
        assert_eq!(stopped.joint_limit_integral, prefix.joint_limit_integral);
        assert_eq!(
            stopped.speed_limit_dissipation_j,
            prefix.speed_limit_dissipation_j
        );
        assert_eq!(stopped.double_support_s, prefix.double_support_s);
        Ok(())
    }

    #[test]
    fn early_termination_cannot_win_by_escaping_the_remaining_horizon() -> Result<(), G1WalkingError>
    {
        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default())?;
        let zero = evaluator.evaluate(&vec![0.0; fs_mbd::robot_models::G1_POLICY_DIMENSION])?;
        let aggressive =
            evaluator.evaluate(&vec![0.03; fs_mbd::robot_models::G1_POLICY_DIMENSION])?;
        assert!(
            aggressive.completed_steps < zero.completed_steps,
            "aggressive {aggressive:?}, zero {zero:?}"
        );
        assert!(
            aggressive.objective > zero.objective,
            "aggressive {aggressive:?}, zero {zero:?}"
        );
        Ok(())
    }

    #[test]
    fn survival_charge_is_strict_through_the_horizon_boundary() {
        assert_eq!(survival_charge_steps(180, 180, false), 0);
        assert_eq!(survival_charge_steps(180, 180, true), 1);
        assert_eq!(survival_charge_steps(180, 179, true), 2);
    }

    #[test]
    fn g0_nearly_normal_impact_preserves_small_tangential_slip() -> Result<(), G1WalkingError> {
        let normal = Vec3::new(1.0, 0.0, 1.0).scale(1.0 / 2.0_f64.sqrt());
        let frame = ContactFrame::new([normal.x, normal.y, normal.z])?;
        let slip = tangential_velocity(Vec3::new(1.0, 1.0e-8, 1.0), normal);
        TangentialSlip::new(&frame, [slip.x, slip.y, slip.z])?;
        assert_eq!((slip.x, slip.z), (0.0, 0.0));
        assert!((slip.y - 1.0e-8).abs() < 1.0e-22);
        assert_eq!(
            tangential_velocity(normal, normal),
            Vec3::new(0.0, 0.0, 0.0)
        );
        Ok(())
    }

    #[test]
    fn g3_wall_crossing_at_the_horizon_is_observed() -> Result<(), G1WalkingError> {
        let config = G1WalkingConfig {
            trace_stride: 1,
            ..G1WalkingConfig::default()
        };
        let policy = g1_walking_curriculum_mean();
        let free = G1WalkingEvaluator::new(config.clone())?.trace(&policy)?;
        let wall = ObstacleBox {
            center_m: [0.40, 0.0, 0.6],
            half_extents_m: [0.05, 2.0, 1.2],
            yaw_rad: 0.0,
            role: BodyRole::KeepOut,
        };
        for (mode, skin, reason) in [
            (
                G1ObstacleResponse::ContactForces,
                0.0,
                G1TerminationReason::Horizon,
            ),
            (
                G1ObstacleResponse::TerminateOnBreach,
                BODY_OBSTACLE_SKIN_M,
                G1TerminationReason::BodyObstacle,
            ),
        ] {
            // No force has acted before the first overlap. In guard mode
            // motion stays free until the first penetration past the skin.
            let plane = wall.center_m[0] - wall.half_extents_m[0] + skin;
            let (step, hit) = free
                .trace
                .iter()
                .enumerate()
                .find(|(_, sample)| {
                    BODY_COLLIDER_SPHERES
                        .iter()
                        .any(|&(link, radius)| sample.link_pose[link][0] + radius > plane)
                })
                .expect("walk reaches the wall");
            assert!(step > 0);
            let evaluator = G1WalkingEvaluator::new(G1WalkingConfig {
                duration_s: hit.time_s,
                obstacles: vec![wall],
                ..config.clone()
            })?
            .with_obstacle_response(mode);
            let receipt = evaluator.evaluate(&policy)?;
            assert_eq!(receipt.completed_steps, step);
            assert_eq!(receipt.termination_reason, reason);
            assert!(receipt.maximum_body_penetration_m > skin, "{mode:?}");
            let traced = evaluator.trace(&policy)?;
            assert_eq!(traced.trace.last(), Some(hit));
            assert_eq!(
                traced.maximum_body_penetration_m,
                receipt.maximum_body_penetration_m
            );
        }
        Ok(())
    }

    #[test]
    fn terrain_and_push_challenge_is_smooth_bounded_and_deterministic() {
        let flat = terrain_surface(G1Challenge::Flat, 0.37, -0.12);
        assert_eq!(flat.height_m, 0.0);
        assert_eq!(flat.normal_world, Vec3::new(0.0, 0.0, 1.0));

        let origin = terrain_surface(G1Challenge::TerrainAndPush, 0.0, 0.2);
        assert_eq!(origin.height_m, 0.0);
        assert!((origin.normal_world.z - 1.0).abs() < 1.0e-12);
        let crest = terrain_surface(
            G1Challenge::TerrainAndPush,
            core::f64::consts::FRAC_PI_2 / G1_TERRAIN_WAVENUMBER_RAD_PER_M,
            0.0,
        );
        assert!((crest.height_m - G1_TERRAIN_AMPLITUDE_M).abs() < 1.0e-12);
        assert!((vec_norm(crest.normal_world) - 1.0).abs() < 1.0e-12);

        assert_eq!(challenge_push_force_n(G1Challenge::Flat, 0.625), 0.0);
        assert_eq!(
            challenge_push_force_n(G1Challenge::TerrainAndPush, G1_PUSH_START_S),
            0.0
        );
        let midpoint = 0.5 * (G1_PUSH_START_S + G1_PUSH_END_S);
        assert!(
            (challenge_push_force_n(G1Challenge::TerrainAndPush, midpoint) - G1_PUSH_PEAK_FORCE_N)
                .abs()
                < 1.0e-12
        );
    }

    #[test]
    fn reference_feet_start_at_static_contact_preload() -> Result<(), G1WalkingError> {
        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default())?;
        let kinematics = forward_kinematics(
            evaluator.catalog.model(),
            BaseState::stationary(Se3::from_parts(
                fs_ga::So3::identity(),
                Vec3::new(0.0, 0.0, evaluator.initial_base_height_m),
            )?),
            &evaluator.reference_position,
            &[0.0; G1_MODEL_ACTUATORS],
        )?;
        let expected_z = -static_contact_indentation_m(&evaluator.catalog);
        for link in [LEFT_FOOT_LINK, RIGHT_FOOT_LINK] {
            for point_body in FOOT_CONTACT_POINTS_BODY_M {
                let point = kinematics.world_from_link[link].transform_point(point_body)?;
                assert!((point.z - expected_z).abs() < 1.0e-10);
            }
        }
        Ok(())
    }

    #[test]
    fn raised_support_loads_only_the_sole_patch_in_its_footprint() -> Result<(), G1WalkingError> {
        let mut config = G1WalkingConfig::default();
        config.duration_s = config.step_s;
        let flat = G1WalkingEvaluator::new(config.clone())?;
        let kinematics = forward_kinematics(
            flat.catalog.model(),
            BaseState::stationary(Se3::identity()),
            &flat.reference_position,
            &[0.0; G1_MODEL_ACTUATORS],
        )?;
        let heel = kinematics.world_from_link[LEFT_FOOT_LINK]
            .transform_point(FOOT_CONTACT_POINTS_BODY_M[0])?;
        let rise = 0.5 * static_contact_indentation_m(&flat.catalog);
        let ledge = ObstacleBox {
            center_m: [heel.x, heel.y + 0.015, rise - 0.03],
            half_extents_m: [0.025, 0.004, 0.03],
            yaw_rad: core::f64::consts::FRAC_PI_2,
            role: BodyRole::Support,
        };
        let policy = [0.0; fs_mbd::robot_models::G1_POLICY_DIMENSION];
        let run = |obstacles| {
            G1WalkingEvaluator::new(G1WalkingConfig {
                obstacles,
                ..config.clone()
            })?
            .trace(&policy)
        };
        let baseline = flat.trace(&policy)?;
        assert_eq!(
            run(vec![ObstacleBox {
                yaw_rad: 0.0,
                ..ledge
            }])?,
            baseline
        );
        assert_eq!(
            run(vec![ObstacleBox {
                center_m: [heel.x, heel.y, -0.03],
                ..ledge
            }])?,
            baseline
        );
        let loaded = run(vec![ledge])?;
        assert_eq!(loaded.termination_reason, G1TerminationReason::Horizon);
        assert_ne!(loaded.trace.last(), baseline.trace.last());
        // At rest Hertz force scales as indentation^(3/2). Only one of
        // eight equally preloaded patches has 1.5 times its initial sag.
        let excess = (1.5 * 1.5_f64.sqrt() - 1.0) / 8.0;
        let expected = config.step_s * excess * excess;
        assert!((loaded.impact_integral - expected).abs() < 1.0e-12);
        assert_eq!(run(vec![ledge, ledge])?, loaded);
        Ok(())
    }

    #[test]
    fn curriculum_targets_are_explicit_and_alternate_without_ambiguity() {
        assert_eq!(
            gait_targets(G1Task::Balance, 1.0),
            ([true, true], [0.0, 0.0])
        );
        let (left_swing, left_clearance) = gait_targets(G1Task::Walking, 1.0);
        assert_eq!(left_swing, [false, true]);
        assert_eq!(left_clearance, [TARGET_SWING_CLEARANCE_M, 0.0]);
        assert_eq!(
            gait_targets(G1Task::Stepping, 1.0),
            (left_swing, left_clearance)
        );
        let (right_swing, right_clearance) = gait_targets(G1Task::Walking, -1.0);
        assert_eq!(right_swing, [true, false]);
        assert_eq!(right_clearance, [0.0, TARGET_SWING_CLEARANCE_M]);
        assert_eq!(
            gait_targets(G1Task::Walking, 0.0),
            ([true, true], [0.0, 0.0])
        );
    }

    #[test]
    fn arm_reflex_is_bilateral_damped_and_owner_integrated() -> Result<(), G1WalkingError> {
        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default())?;
        let reference = evaluator.reference_position;
        let zero_velocity = [0.0; G1_MODEL_ACTUATORS];
        let zero_residual = [0.0; G1_POLICY_ACTUATORS];
        let limits = controller::effort_limits(&evaluator.catalog);
        let positive = requested_torque(
            &limits,
            &reference,
            &reference,
            &zero_velocity,
            &zero_residual,
            1.0,
            Vec3::new(0.0, 0.0, 0.0),
            // v069 (cmaes-zi6): time_s past ARM_SWING_GATE_END_S so the gate
            // is fully open; this test is checking bilateral symmetry, not
            // the gate ramp.
            2.0,
        );
        let negative = requested_torque(
            &limits,
            &reference,
            &reference,
            &zero_velocity,
            &zero_residual,
            -1.0,
            Vec3::new(0.0, 0.0, 0.0),
            2.0,
        );
        assert_eq!(positive[15].to_bits(), negative[22].to_bits());
        assert_eq!(positive[22].to_bits(), negative[15].to_bits());
        assert!(positive[18] > 0.0 && positive[25] > 0.0);

        let dynamics = free_floating_forward_dynamics(
            evaluator.catalog.model(),
            FreeFloatingBaseState::stationary(Se3::identity()),
            &reference,
            &zero_velocity,
            &positive,
            GRAVITY_WORLD_M_PER_S2,
            &[Wrench::default(); G1_LINK_COUNT],
        )?;
        assert!(dynamics.generalized_acceleration[15].abs() > 1.0e-6);
        assert!(dynamics.generalized_acceleration[22].abs() > 1.0e-6);
        Ok(())
    }

    #[test]
    fn disclosed_stabilizing_mean_is_sparse_in_the_owner_policy_layout() {
        let mean = g1_stabilizing_policy_mean();
        assert_eq!(mean.len(), G1_POLICY_DIMENSION);
        assert_eq!(
            mean.iter().filter(|value| **value != 0.0).count(),
            G1_POLICY_ACTUATORS
        );
        for (actuator, bias) in G1_STABILIZING_BIAS_MEAN.iter().copied().enumerate() {
            assert_eq!(mean[actuator * G1_POLICY_FEATURES_PER_ACTUATOR], bias);
        }
    }

    #[test]
    fn walking_curriculum_indices_match_the_exact_15_30_60_partition() {
        let mean = g1_walking_curriculum_mean();
        let indices = g1_walking_curriculum_indices();
        let mut expected = Vec::new();
        for row in 0..15 {
            expected.push(row * 336);
        }
        for row in 0..15 {
            expected.extend([row * 336 + 1, row * 336 + 2]);
        }
        for row in 0..15 {
            expected.extend([248, 256, 272, 280].map(|offset| row * 336 + offset));
        }
        assert_eq!(indices.as_slice(), expected.as_slice());
        assert_eq!(mean.iter().filter(|value| **value != 0.0).count(), 105);
        for (index, value) in mean.iter().enumerate() {
            assert_eq!(
                *value != 0.0,
                expected.contains(&index),
                "coordinate {index}"
            );
        }
    }

    #[test]
    fn arm_reflex_follows_the_admitted_fixed_time_gate() -> Result<(), G1WalkingError> {
        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default())?;
        let reference = evaluator.reference_position;
        let force_at = |time_s| {
            requested_torque(
                &controller::effort_limits(&evaluator.catalog),
                &reference,
                &reference,
                &[0.0; G1_MODEL_ACTUATORS],
                &[0.0; G1_POLICY_ACTUATORS],
                1.0,
                Vec3::new(0.0, 0.0, 0.0),
                time_s,
            )
        };
        let start = 1.0 / 3.1;
        let end = 3.0 / 3.1;
        let full = force_at(end);
        for (time, scale) in [
            (0.0, 0.0),
            (start, 0.0),
            ((start + end) / 2.0, 0.5),
            (end, 1.0),
            (2.0, 1.0),
        ] {
            assert!((arm_swing_scale(time) - scale).abs() < 1.0e-14);
            let force = force_at(time);
            for joint in [15, 22, 18, 25] {
                assert!(full[joint].abs() > 0.01);
                assert!(
                    (force[joint] - scale * full[joint]).abs() < 1.0e-12,
                    "joint {joint}, time {time}"
                );
            }
        }
        assert_eq!(evaluator.catalog.joints().len(), 29);
        assert_eq!(evaluator.catalog.model().links().len(), 30);
        Ok(())
    }
    #[test]
    fn balance_and_walking_biases_are_task_scoped() {
        let balance = g1_stabilizing_policy_mean();
        let walking = g1_walking_curriculum_mean();
        assert_ne!(G1_STABILIZING_BIAS_MEAN, G1_WALKING_BIAS_MEAN);
        for actuator in 0..G1_POLICY_ACTUATORS {
            let row = actuator * G1_POLICY_FEATURES_PER_ACTUATOR;
            assert_eq!(balance[row], G1_STABILIZING_BIAS_MEAN[actuator]);
            assert_eq!(walking[row], G1_WALKING_BIAS_MEAN[actuator]);
        }
    }

    #[test]
    fn walking_curriculum_mean_completes_with_forward_single_support() -> Result<(), G1WalkingError>
    {
        let mean = g1_walking_curriculum_mean();
        assert_eq!(mean.iter().filter(|value| **value != 0.0).count(), 105);
        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default())?;
        let receipt = evaluator.evaluate(&mean)?;
        assert_eq!(receipt.termination_reason, G1TerminationReason::Horizon);
        assert_eq!(receipt.completed_steps, evaluator.step_count);
        // Both environments must clear the distance, flight and tracking
        // gates before treating this seed as a walking initialization.
        assert!(
            receipt.distance_m >= 0.30,
            "curriculum must cover at least 0.30 m, got {} m",
            receipt.distance_m
        );
        assert!(
            receipt.single_support_s > 0.0,
            "curriculum must achieve at least one single-support step, got {} s",
            receipt.single_support_s
        );
        assert!(
            receipt.flight_s < MAX_CURRICULUM_FLIGHT_S,
            "curriculum flight time {} s suggests the robot is jumping not walking",
            receipt.flight_s
        );
        assert!(
            receipt.lateral_error_integral <= 0.50,
            "receipt: {receipt:?}"
        );
        assert!(
            receipt.heading_error_integral <= 1.00,
            "receipt: {receipt:?}"
        );
        Ok(())
    }

    #[test]
    fn walking_curriculum_survives_the_disclosed_terrain_and_push_challenge()
    -> Result<(), G1WalkingError> {
        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig {
            challenge: G1Challenge::TerrainAndPush,
            ..G1WalkingConfig::default()
        })?;
        let mean = g1_walking_curriculum_mean();
        let first = evaluator.evaluate(&mean)?;
        let second = evaluator.evaluate(&mean)?;
        assert_eq!(first, second);
        assert_eq!(
            first.termination_reason,
            G1TerminationReason::Horizon,
            "challenge receipt: {first:?}"
        );
        assert_eq!(first.completed_steps, evaluator.step_count);
        assert!(first.distance_m >= 0.30, "challenge receipt: {first:?}");
        assert!(
            first.flight_s < MAX_CURRICULUM_FLIGHT_S,
            "challenge receipt: {first:?}"
        );
        assert!(
            first.lateral_error_integral <= 0.50,
            "challenge receipt: {first:?}"
        );
        assert!(
            first.heading_error_integral <= 1.00,
            "challenge receipt: {first:?}"
        );
        assert!(first.push_impulse_n_s > 0.0);
        assert!(first.maximum_abs_terrain_height_m > 0.0);
        assert!(first.minimum_base_height_m > 0.0);
        assert!((0.0..=1.0).contains(&first.maximum_tilt_sine));
        Ok(())
    }

    // v069 (cmaes-zi6): single-stage curriculum retune for the 30-link
    // whole-body catalog. The full 4-stage recalibrate_mode_11_curriculum
    // is too expensive for the bead budget; this test runs a single
    // flat-1.5s stage (60 generations, pop=16) and prints the resulting
    // coordinates so a follow-up commit can paste them into
    // G1_WALKING_BIAS_MEAN / G1_WALKING_PHASE_MEAN /
    // G1_WALKING_FEEDBACK_MEAN.
    #[test]
    #[ignore = "deterministic offline retune for the 30-link catalog (cmaes-zi6)"]
    fn retune_curriculum_one_stage_v069() {
        let mut coordinates = curriculum_coordinates();
        // Warm-start the feedback terms at half-magnitude; the v066 values
        // overdrive the 30-link inertia (joint position limits at step 384).
        for value in coordinates.iter_mut().skip(3 * G1_POLICY_ACTUATORS) {
            *value *= 0.5;
        }
        let optimized = optimize_curriculum_stage(
            "v069-flat-1.5s",
            &[G1WalkingConfig::default()],
            coordinates,
            0.04,
            60,
            0x4731_5069,
            CalibrationConstraints::FORWARD_ONLY,
        );
        let evaluator = G1WalkingEvaluator::new(G1WalkingConfig::default()).unwrap();
        let policy = policy_from_curriculum_coordinates(&optimized);
        let receipt = evaluator.evaluate(&policy).unwrap();
        eprintln!("V069_CURRICULUM_COORDINATES={optimized:#?}");
        eprintln!("V069_CURRICULUM_RECEIPT={receipt:?}");
    }
}
#[test]
#[ignore = "diagnostic: prints the current curriculum mean's flat-1.5s receipt; run explicitly when refreshing constants"]
fn debug_distance() {
    let cfg = G1WalkingConfig::default();
    let ev = G1WalkingEvaluator::new(cfg).expect("e");
    let curriculum = crate::mechanisms::biped_locomotion::g1_walking_curriculum_mean();
    let r = ev.evaluate(&curriculum).expect("rollout");
    println!(
        "[dbg] distance_m={:.4} steps={} term={:?} objective={:.2} flight_s={:.6} single_support_s={:.6}",
        r.distance_m,
        r.completed_steps,
        r.termination_reason,
        r.objective,
        r.flight_s,
        r.single_support_s
    );
}

#[test]
#[ignore = "diagnostic: bounded authority sweep for curriculum refreshes; run explicitly when a whole-body retune drifts"]
fn debug_curriculum_authority_sweep() {
    let flat = G1WalkingEvaluator::new(G1WalkingConfig::default()).expect("flat evaluator");
    let challenge = G1WalkingEvaluator::new(G1WalkingConfig {
        challenge: G1Challenge::TerrainAndPush,
        ..G1WalkingConfig::default()
    })
    .expect("challenge evaluator");
    for scale in [0.80, 0.85, 0.90, 0.95, 1.00] {
        let mut policy = g1_walking_curriculum_mean();
        for actuator in 0..G1_POLICY_ACTUATORS {
            let row = actuator * G1_POLICY_FEATURES_PER_ACTUATOR;
            policy[row + 1] *= scale;
            policy[row + 2] *= scale;
            for signal in [31, 32, 34, 35] {
                policy[row + signal * 8] *= scale;
            }
        }
        let flat_receipt = flat.evaluate(&policy).expect("flat rollout");
        let challenge_receipt = challenge.evaluate(&policy).expect("challenge rollout");
        println!(
            "[authority-sweep] scale={scale:.2} flat=(objective={:.6}, distance={:.6}, flight={:.6}, steps={}) challenge=(objective={:.6}, distance={:.6}, flight={:.6}, steps={})",
            flat_receipt.objective,
            flat_receipt.distance_m,
            flat_receipt.flight_s,
            flat_receipt.completed_steps,
            challenge_receipt.objective,
            challenge_receipt.distance_m,
            challenge_receipt.flight_s,
            challenge_receipt.completed_steps,
        );
    }
}

#[test]
fn walking_into_wall_with_contact_forces_blocks_without_body_obstacle_termination()
-> Result<(), G1WalkingError> {
    let wall = ObstacleBox {
        center_m: [0.30, 0.0, 0.60],
        half_extents_m: [0.05, 2.0, 1.20],
        yaw_rad: 0.0,
        role: BodyRole::KeepOut,
    };
    let curriculum = g1_walking_curriculum_mean();
    let clear_eval = G1WalkingEvaluator::new(G1WalkingConfig::default())?;
    let clear = clear_eval.evaluate(&curriculum)?;

    let contact_eval = G1WalkingEvaluator::new(G1WalkingConfig {
        obstacles: vec![wall],
        ..G1WalkingConfig::default()
    })?;
    assert_eq!(
        contact_eval.obstacle_response,
        G1ObstacleResponse::ContactForces
    );
    let first = contact_eval.evaluate(&curriculum)?;
    let second = contact_eval.evaluate(&curriculum)?;
    assert_eq!(first, second);
    assert_ne!(
        first.termination_reason,
        G1TerminationReason::BodyObstacle,
        "contact-force obstacle mode must never terminate with BodyObstacle"
    );
    assert!(
        first.maximum_body_penetration_m > 0.0 && first.maximum_body_penetration_m < 0.08,
        "wall must physically contact and resist body without tunneling: max_pen={:.4} m",
        first.maximum_body_penetration_m
    );
    assert!(
        first.distance_m < clear.distance_m - 0.05,
        "wall contact forces must arrest forward walk: blocked={:.3} m vs clear={:.3} m",
        first.distance_m,
        clear.distance_m
    );

    // Explicit opt-in legacy TerminateOnBreach remains available when requested.
    let guard_eval = contact_eval.with_obstacle_response(G1ObstacleResponse::TerminateOnBreach);
    let guarded = guard_eval.evaluate(&curriculum)?;
    assert_eq!(
        guarded.termination_reason,
        G1TerminationReason::BodyObstacle
    );
    assert!(guarded.maximum_body_penetration_m > 0.0);
    Ok(())
}

#[test]
fn sphere_box_guards_nonfinite_and_negative_inputs_and_matches_prepared_contact() {
    let center = [0.3, -0.2, 0.5];
    let half = [0.15, 0.25, 0.4];
    let yaw = 0.63;
    for (p, r, h, y) in [
        ([f64::NAN, 0.0, 0.5], 0.1, half, yaw),
        ([0.3, f64::INFINITY, 0.5], 0.1, half, yaw),
        ([0.3, -0.2, 0.5], f64::NAN, half, yaw),
        ([0.3, -0.2, 0.5], -0.05, half, yaw),
        ([0.3, -0.2, 0.5], 0.1, [f64::NAN, 0.2, 0.2], yaw),
        ([0.3, -0.2, 0.5], 0.1, [-0.1, 0.2, 0.2], yaw),
        ([0.3, -0.2, 0.5], 0.1, half, f64::NAN),
    ] {
        assert_eq!(sphere_box_penetration(&p, r, &center, &h, y), 0.0);
        assert!(sphere_box_contact(&p, r, &center, &h, y).is_none());
    }

    let prepared = PreparedContactObstacle::from_obstacle(&ObstacleBox {
        center_m: center,
        half_extents_m: half,
        yaw_rad: yaw,
        role: BodyRole::KeepOut,
    });
    for p in [
        [0.3, -0.2, 0.5],   // deep inside
        [0.45, -0.15, 0.5], // grazing yawed face
        [0.52, -0.05, 0.6], // overlapping outside
        [0.3, -0.2, 0.999], // barely overlapping +z face
        [2.5, 2.5, 2.5],    // far outside bounding sphere
    ] {
        let direct = sphere_box_contact(&p, 0.1, &center, &half, yaw);
        let hoisted = prepared.contact(&p, 0.1);
        assert_eq!(direct, hoisted, "point {p:?} must match bit-for-bit");
    }
}
