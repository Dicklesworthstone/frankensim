//! Trajectory-level robotics system identification over [`LoadedRoboticsScene`]
//! (opt-in feature `robotics-sysid`), wiring [`fs_opt::sysid`] and
//! [`fs_opt::pseudo_inertia::LogCholeskyInertia`] directly onto live multi-body
//! rollouts.
//!
//! Supports simultaneous identification of:
//! - joint dynamics parameters (`damping`, `stiffness`, `armature`, `frictionloss`, `spring_ref`),
//! - rigid-body mass (`LinkMass`, with optional proportional inertia scaling) and
//!   physically realizable 10-DoF Rucker–Wensing log-Cholesky pseudo-inertia
//!   (`LinkPseudoInertia`, guaranteed positive mass + SPD inertia + triangle inequality
//!   at every optimizer iterate),
//! - per-geom Coulomb sliding friction (`GeomSlidingFriction`),
//! - actuator primary gain (`ActuatorGain`: `kp` for `Position`/`IntVelocity`, `gain` for
//!   `Motor`/`BodyAdhesion`, `kv` for `Velocity`/`Damper`) and velocity damping (`ActuatorKv`), and
//! - continuous actuator/command time delay (`ControlDelayS`), evaluated on a fixed
//!   un-clamped comparison window via [`fs_opt::sysid::apply_delayed_ts_window`].
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`.
//! - Fail-closed rollback: [`identify_robotics_scene`] always restores the caller's
//!   original `ArticulatedModel`, geom frictions, actuator parameters, and
//!   [`RoboticsSceneCheckpoint`] before returning (both on success and on error),
//!   returning [`RoboticsSysidResult`] with [`RoboticsSysidResult::apply_to`] so
//!   callers can inspect residuals and confidence intervals before committing.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use fs_control::drivetrain::DrivetrainSpec;
use fs_exec::hybrid_pool::{MAX_HYBRID_WORK_THREADS, parallel_for_steal};
use fs_ga::{Mat3, Vec3};
use fs_io::mjcf::{MjcfActuator, MjcfActuatorKind};
use fs_math::det;
use fs_mbd::articulated::tendon::{TendonSpec, TendonSpringLaw};
use fs_mbd::articulated::{ArticulatedError, ArticulatedModel, Link, SpatialInertia};
pub use fs_opt::pseudo_inertia::{
    LogCholeskyInertia, PseudoInertiaBoundsSpec, PseudoInertiaError, RigidBodyInertia,
};
pub use fs_opt::sysid::{
    ChannelAffineRule, ChannelDelayRule, ChannelSignalTransform, ConfidenceIntervalConfig,
    ConfidenceIntervalReport, FiniteDiffMode, IterLog, LeastSquaresConfig, LeastSquaresReport,
    LeastSquaresStatus, ParameterScaling, ResidualNorm, SysidError, SysidInsight,
    SysidInsightSeverity, TimeSeries, apply_delayed_ts_window, generate_sysid_insights,
    least_squares_box, least_squares_box_batched, normalize_residual_by_measured,
    normalize_residual_by_measured_into, parameter_confidence_intervals, student_t_critical,
};

use crate::robotics_import::{
    LoadedRoboticsScene, RoboticsImportError, RoboticsSceneCheckpoint,
};
use crate::robotics_world::RoboticsWorldError;

/// Refusal errors for trajectory-level robotics system identification.
#[derive(Debug)]
pub enum RoboticsSysidError {
    /// Underlying `fs-opt::sysid` error.
    Sysid(SysidError),
    /// Underlying Rucker–Wensing pseudo-inertia error.
    PseudoInertia(PseudoInertiaError),
    /// Underlying `fs-mbd` model rebuild refusal.
    Articulated(ArticulatedError),
    /// Underlying `RoboticsWorld` refusal.
    World(RoboticsWorldError),
    /// Underlying `LoadedRoboticsScene` refusal.
    Scene(RoboticsImportError),
    /// Unknown link or joint name referenced by a [`SysidTarget`].
    UnknownLink {
        /// Referenced link name.
        link_name: String,
    },
    /// Unknown colliding geom name referenced by [`SysidTarget::GeomSlidingFriction`].
    UnknownGeom {
        /// Referenced geom name.
        geom_name: String,
    },
    /// Unknown actuator name referenced by [`SysidTarget::ActuatorGain`] or [`SysidTarget::ActuatorKv`].
    UnknownActuator {
        /// Referenced actuator name.
        actuator_name: String,
    },
    /// Out-of-range drivetrain index referenced by a drivetrain [`SysidTarget`].
    UnknownDrivetrain {
        /// Referenced drivetrain index.
        drivetrain_index: usize,
    },
    /// Out-of-range tendon index referenced by a tendon [`SysidTarget`].
    UnknownTendon {
        /// Referenced tendon index.
        tendon_index: usize,
    },
    /// Invalid configuration, duplicate delay target, or malformed bounds.
    InvalidConfig {
        /// Human-readable reason.
        detail: String,
    },
}

impl fmt::Display for RoboticsSysidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sysid(e) => write!(f, "sysid optimizer error: {e}"),
            Self::PseudoInertia(e) => write!(f, "pseudo-inertia parameterization error: {e}"),
            Self::Articulated(e) => write!(f, "articulated model rebuild error: {e}"),
            Self::World(e) => write!(f, "robotics world error: {e}"),
            Self::Scene(e) => write!(f, "robotics scene error: {e}"),
            Self::UnknownLink { link_name } => {
                write!(f, "sysid target references unknown link {link_name:?}")
            }
            Self::UnknownGeom { geom_name } => {
                write!(f, "sysid target references unknown colliding geom {geom_name:?}")
            }
            Self::UnknownActuator { actuator_name } => {
                write!(f, "sysid target references unknown actuator {actuator_name:?}")
            }
            Self::UnknownDrivetrain { drivetrain_index } => {
                write!(
                    f,
                    "sysid target references unknown drivetrain index {drivetrain_index}"
                )
            }
            Self::UnknownTendon { tendon_index } => {
                write!(
                    f,
                    "sysid target references unknown tendon index {tendon_index}"
                )
            }
            Self::InvalidConfig { detail } => write!(f, "invalid robotics sysid config: {detail}"),
        }
    }
}

impl std::error::Error for RoboticsSysidError {}

impl From<SysidError> for RoboticsSysidError {
    fn from(err: SysidError) -> Self {
        Self::Sysid(err)
    }
}

impl From<PseudoInertiaError> for RoboticsSysidError {
    fn from(err: PseudoInertiaError) -> Self {
        Self::PseudoInertia(err)
    }
}

impl From<ArticulatedError> for RoboticsSysidError {
    fn from(err: ArticulatedError) -> Self {
        Self::Articulated(err)
    }
}

impl From<RoboticsWorldError> for RoboticsSysidError {
    fn from(err: RoboticsWorldError) -> Self {
        Self::World(err)
    }
}

impl From<RoboticsImportError> for RoboticsSysidError {
    fn from(err: RoboticsImportError) -> Self {
        Self::Scene(err)
    }
}

/// Physical parameter block to identify on a [`LoadedRoboticsScene`].
#[derive(Clone, Debug, PartialEq)]
pub enum SysidTarget {
    /// Viscous joint damping `[N·m·s/rad]` or `[N·s/m]` (`bounds[0] >= 0`).
    JointDamping {
        /// Surviving link name owning the joint.
        link_name: String,
        /// Inclusive box bounds `[min, max]`.
        bounds: [f64; 2],
    },
    /// Passive linear joint spring stiffness `[N·m/rad]` or `[N/m]` (`bounds[0] >= 0`).
    JointStiffness {
        /// Surviving link name owning the joint.
        link_name: String,
        /// Inclusive box bounds `[min, max]`.
        bounds: [f64; 2],
    },
    /// Joint rotor armature inertia `[kg·m²]` or `[kg]` (`bounds[0] >= 0`).
    JointArmature {
        /// Surviving link name owning the joint.
        link_name: String,
        /// Inclusive box bounds `[min, max]`.
        bounds: [f64; 2],
    },
    /// Dry joint friction loss `[N·m]` or `[N]` (`bounds[0] >= 0`).
    JointFrictionLoss {
        /// Surviving link name owning the joint.
        link_name: String,
        /// Inclusive box bounds `[min, max]`.
        bounds: [f64; 2],
    },
    /// Joint passive spring rest position `[rad]` or `[m]`.
    JointSpringRef {
        /// Surviving link name owning the joint.
        link_name: String,
        /// Inclusive box bounds `[min, max]`.
        bounds: [f64; 2],
    },
    /// Link mass `[kg]` (`bounds[0] > 0`); when `scale_inertia` is `true`, scales
    /// `inertia_com` proportionally (`m / m_0`, preserving uniform-density geometry).
    LinkMass {
        /// Surviving link name.
        link_name: String,
        /// Inclusive positive mass bounds `[min_kg, max_kg]`.
        bounds: [f64; 2],
        /// Scale rotational inertia about CoM proportionally to mass ratio.
        scale_inertia: bool,
    },
    /// Full 10-DoF physically consistent Rucker–Wensing log-Cholesky pseudo-inertia
    /// parameterization on `link_name` (mass, CoM, and 6-entry SPD inertia tensor).
    LinkPseudoInertia {
        /// Surviving link name.
        link_name: String,
        /// Physical-space relative/additive box bounds mapped to `θ ∈ ℝ¹⁰`.
        bounds: PseudoInertiaBoundsSpec,
    },
    /// Continuous command/actuator latency `delay_s` (`u_applied(t) = u_cmd(t - delay_s)`).
    /// At most one `ControlDelayS` target may be present per identification problem.
    ControlDelayS {
        /// Initial guess `[s]` inside `bounds`.
        initial_s: f64,
        /// Inclusive box bounds `[min_delay_s, max_delay_s]`.
        bounds: [f64; 2],
    },
    /// Isotropic Coulomb sliding friction `mu >= 0` on a named colliding `WorldGeom`
    /// (`bounds[0] >= 0`).
    GeomSlidingFriction {
        /// Colliding geom name from `scene.geom_id_by_name`.
        geom_name: String,
        /// Inclusive non-negative box bounds `[min_mu, max_mu]`.
        bounds: [f64; 2],
    },
    /// Primary scalar actuator gain (`kp` for `Position`/`IntVelocity`, `gain` for
    /// `Motor`/`BodyAdhesion`/`General(Fixed)`, or `kv` for `Velocity`/`Damper`).
    ActuatorGain {
        /// Named MJCF actuator (`scene.actuator_index_by_name`).
        actuator_name: String,
        /// Inclusive box bounds `[min_gain, max_gain]`.
        bounds: [f64; 2],
    },
    /// Actuator velocity damping gain `kv >= 0` (`Position`, `IntVelocity`, `Velocity`,
    /// `Damper`, or `General` with affine bias; `bounds[0] >= 0`).
    ActuatorKv {
        /// Named MJCF actuator (`scene.actuator_index_by_name`).
        actuator_name: String,
        /// Inclusive non-negative box bounds `[min_kv, max_kv]`.
        bounds: [f64; 2],
    },
    /// Multiplicative friction scale (`>= 0`) on attached electromechanical drivetrain
    /// `drivetrain_index` (scales motor Coulomb/static/viscous/iron/eddy drag, harmonic
    /// Dahl hysteresis torque, and roller/ball-screw preload via [`DrivetrainSpec::with_scaled_friction`]).
    DrivetrainFrictionScale {
        /// Attached drivetrain index (`0..scene.drivetrain_count()`).
        drivetrain_index: usize,
        /// Inclusive non-negative box bounds `[min_scale, max_scale]` (initial guess `1.0` clamped).
        bounds: [f64; 2],
    },
    /// Multiplicative transmission compliance stiffness scale (`> 0`) on attached
    /// electromechanical drivetrain `drivetrain_index` (scales flexspline/tooth/screw/tendon
    /// stiffness via [`DrivetrainSpec::with_scaled_stiffness`]).
    DrivetrainStiffnessScale {
        /// Attached drivetrain index (`0..scene.drivetrain_count()`).
        drivetrain_index: usize,
        /// Inclusive strictly positive box bounds `[min_scale, max_scale]` (initial guess `1.0` clamped).
        bounds: [f64; 2],
    },
    /// DC bus supply voltage `[V]` (`> 0`) on attached drivetrain `drivetrain_index`.
    DrivetrainBusVoltage {
        /// Attached drivetrain index (`0..scene.drivetrain_count()`).
        drivetrain_index: usize,
        /// Inclusive strictly positive box bounds `[min_v, max_v]`.
        bounds: [f64; 2],
    },
    /// PMSM torque constant `Kt` `[N·m/A]` (`> 0`) on attached drivetrain `drivetrain_index`
    /// (scales `back_emf_v_s_per_rad` proportionally to preserve SI `Ke/Kt` reciprocity).
    DrivetrainMotorKt {
        /// Attached drivetrain index (`0..scene.drivetrain_count()`).
        drivetrain_index: usize,
        /// Inclusive strictly positive box bounds `[min_kt, max_kt]`.
        bounds: [f64; 2],
    },
    /// Continuous per-channel sensor readout delay `delay_s` (`y_pred(t) = sim(t - delay_s)`).
    SensorDelay {
        /// Observation channel index (`0..obs_dim`).
        channel_index: usize,
        /// Initial guess `[s]` inside `bounds`.
        initial_s: f64,
        /// Inclusive box bounds `[min_delay_s, max_delay_s]`.
        bounds: [f64; 2],
    },
    /// Per-channel multiplicative sensor readout gain (`y_pred = gain * sim + bias`).
    SensorGain {
        /// Observation channel index (`0..obs_dim`).
        channel_index: usize,
        /// Initial gain guess inside `bounds`.
        initial: f64,
        /// Inclusive box bounds `[min_gain, max_gain]`.
        bounds: [f64; 2],
    },
    /// Per-channel additive sensor readout bias (`y_pred = gain * sim + bias`).
    SensorBias {
        /// Observation channel index (`0..obs_dim`).
        channel_index: usize,
        /// Initial bias guess inside `bounds`.
        initial: f64,
        /// Inclusive box bounds `[min_bias, max_bias]`.
        bounds: [f64; 2],
    },
    /// Passive spring stiffness `[N/m]` on registered tendon `tendon_index` (`bounds[0] >= 0`).
    TendonStiffness {
        /// Registered tendon index (`0..scene.tendon_count()`).
        tendon_index: usize,
        /// Inclusive nonnegative box bounds `[min_k, max_k]`.
        bounds: [f64; 2],
    },
    /// Passive viscous damping `[N·s/m]` on registered tendon `tendon_index` (`bounds[0] >= 0`).
    TendonDamping {
        /// Registered tendon index (`0..scene.tendon_count()`).
        tendon_index: usize,
        /// Inclusive nonnegative box bounds `[min_b, max_b]`.
        bounds: [f64; 2],
    },
    /// Dry Coulomb `frictionloss` `[N]` on registered tendon `tendon_index` (`bounds[0] >= 0`).
    TendonFrictionLoss {
        /// Registered tendon index (`0..scene.tendon_count()`).
        tendon_index: usize,
        /// Inclusive nonnegative box bounds `[min_f, max_f]`.
        bounds: [f64; 2],
    },
    /// Link mass `[kg]` plus 3D local center-of-mass `[cx, cy, cz]` `[m]` (4 scalar params).
    LinkMassAndCom {
        /// Surviving link name.
        link_name: String,
        /// Inclusive strictly positive mass bounds `[min_kg, max_kg]`.
        mass_bounds: [f64; 2],
        /// Inclusive local CoM box bounds `[[min_x, max_x], [min_y, max_y], [min_z, max_z]]`.
        com_bounds: [[f64; 2]; 3],
        /// Scale rotational inertia about CoM proportionally to `m / m_0`.
        scale_inertia: bool,
    },
    /// Full 5-tuple anisotropic contact friction `[slide1, slide2, spin, roll1, roll2]`
    /// on a named colliding `WorldGeom` (`bounds[k][0] >= 0`; equal bounds pin a component).
    GeomFrictionTuple {
        /// Colliding geom name from `scene.geom_id_by_name`.
        geom_name: String,
        /// Inclusive nonnegative box bounds for each of the 5 friction slots.
        bounds: [[f64; 2]; 5],
    },
}

/// Measured trajectory channels compared against simulated rollouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SysidObservation {
    /// Generalized joint positions `qpos` (`nq` channels).
    #[default]
    Qpos,
    /// Generalized joint velocities `qvel` (`nv` channels).
    Qvel,
    /// Concatenated `[qpos | qvel]` (`nq + nv` channels).
    QposAndQvel,
    /// Declared MJCF sensor outputs (`scene.sensor_bank.total_dim` channels).
    Sensors,
}

/// One recorded experiment for multi-experiment / multiple-shooting system identification
/// ([`identify_robotics_scene_multi`]).
#[derive(Clone, Debug)]
pub struct SysidExperiment {
    /// Initial committed scene checkpoint for this experiment (used directly for single
    /// shooting, and as the template checkpoint when `chunk_size` splits via `state_ts`).
    pub initial_state: RoboticsSceneCheckpoint,
    /// Control trajectory applied during rollout.
    pub control_ts: TimeSeries,
    /// Measured observation trajectory aligned with `RoboticsSysidConfig::observation`.
    pub measured_ts: TimeSeries,
    /// Optional full `[qpos | qvel]` state trajectory aligned with `measured_ts` timestamps,
    /// required when `chunk_size` is `Some(...)` to initialize each multiple-shooting chunk.
    pub state_ts: Option<TimeSeries>,
    /// Optional multiple-shooting chunk size (`>= 2` samples per chunk). Splits `measured_ts`
    /// into consecutive non-overlapping chunks initialized from `state_ts`, stabilizing
    /// unstable systems such as inverted pendulums and legged bipeds.
    pub chunk_size: Option<usize>,
    /// Positive scalar residual weight for this experiment (default `1.0`).
    pub weight: f64,
    /// Normalize per-channel residuals by measured RMS `||y_c||_2 / sqrt(2)` with zero-channel
    /// safety (`5babbee`, default `false`).
    pub normalize_by_measured: bool,
}

impl SysidExperiment {
    /// Create a standard single-shooting experiment with unit weight.
    #[must_use]
    pub fn single_shooting(
        initial_state: RoboticsSceneCheckpoint,
        control_ts: TimeSeries,
        measured_ts: TimeSeries,
    ) -> Self {
        Self {
            initial_state,
            control_ts,
            measured_ts,
            state_ts: None,
            chunk_size: None,
            weight: 1.0,
            normalize_by_measured: false,
        }
    }

    /// Create a multiple-shooting experiment split into consecutive chunks of `chunk_size`
    /// samples initialized from `state_ts` (`[qpos | qvel]`).
    #[must_use]
    pub fn multiple_shooting(
        initial_state: RoboticsSceneCheckpoint,
        control_ts: TimeSeries,
        measured_ts: TimeSeries,
        state_ts: TimeSeries,
        chunk_size: usize,
    ) -> Self {
        Self {
            initial_state,
            control_ts,
            measured_ts,
            state_ts: Some(state_ts),
            chunk_size: Some(chunk_size),
            weight: 1.0,
            normalize_by_measured: false,
        }
    }
}

/// Configuration for [`identify_robotics_scene`] and [`identify_robotics_scene_multi`].
#[derive(Clone, Debug, PartialEq)]
pub struct RoboticsSysidConfig {
    /// Box-constrained Gauss–Newton / Levenberg–Marquardt solver configuration
    /// (supports Huber/Cauchy robust M-estimator norms via `least_squares.norm`).
    pub least_squares: LeastSquaresConfig,
    /// Optional asymptotic covariance / Student-t confidence-interval configuration.
    pub confidence: Option<ConfidenceIntervalConfig>,
    /// Observed trajectory channels to match against `measured_ts`.
    pub observation: SysidObservation,
    /// Optional per-channel positive residual weights (`len == obs_dim`, empty = all `1.0`).
    pub channel_weights: Vec<f64>,
    /// Optional fixed integration substep `[s]` (defaults to `scene.default_dt_s`).
    pub substep_dt_s: Option<f64>,
    /// Number of parallel rollout workers for batched FD + multiple-shooting evaluation
    /// (clamped to `1..=8`, bit-identical 0-ULP across `1, 4, 8`; default `1`).
    pub num_workers: usize,
}

impl Default for RoboticsSysidConfig {
    fn default() -> Self {
        Self {
            least_squares: LeastSquaresConfig::default(),
            confidence: Some(ConfidenceIntervalConfig::default()),
            observation: SysidObservation::Qpos,
            channel_weights: Vec::new(),
            substep_dt_s: None,
            num_workers: 1,
        }
    }
}

/// Output of [`identify_robotics_scene`] and [`identify_robotics_scene_multi`].
#[derive(Clone, Debug)]
pub struct RoboticsSysidResult {
    /// Optimal flat parameter vector matching [`Self::parameter_names`].
    pub identified_values: Vec<f64>,
    /// Deterministic human-readable name for each scalar parameter in [`Self::identified_values`].
    pub parameter_names: Vec<String>,
    /// Full [`LeastSquaresReport`] from [`least_squares_box_batched`].
    pub report: LeastSquaresReport,
    /// Optional asymptotic covariance, correlation, and Student-`t` identifiability diagnostics.
    pub confidence_intervals: Option<ConfidenceIntervalReport>,
    /// Automated bound-hit, collinearity, and identifiability diagnostic insights.
    pub insights: Vec<SysidInsight>,
    /// Weighted RMS residual before optimization (`sqrt(mean(r(x_0)^2))`).
    pub rms_residual_before: f64,
    /// Weighted RMS residual at `x*` (`sqrt(mean(r(x*)^2))`).
    pub rms_residual_after: f64,
    /// Parameter-updated [`ArticulatedModel`] at `x*` ready to install via
    /// `scene.world.replace_model_preserving_topology(result.applied_model)`
    /// or [`Self::apply_to`].
    pub applied_model: Arc<ArticulatedModel>,
    /// Identified continuous control delay `[s]` if a [`SysidTarget::ControlDelayS`] was included.
    pub identified_control_delay_s: Option<f64>,
    /// Identified per-channel sensor delays `[s]` keyed by observation channel index.
    pub identified_sensor_delays_s: BTreeMap<usize, f64>,
    /// Identified per-channel sensor gains keyed by observation channel index.
    pub identified_sensor_gains: BTreeMap<usize, f64>,
    /// Identified per-channel sensor biases keyed by observation channel index.
    pub identified_sensor_biases: BTreeMap<usize, f64>,
    /// Identified isotropic Coulomb sliding friction `mu` keyed by colliding geom name.
    pub identified_geom_friction: BTreeMap<String, f64>,
    /// Identified full 5-tuple anisotropic friction keyed by colliding geom name.
    pub identified_geom_friction_tuples: BTreeMap<String, [f64; 5]>,
    /// Identified primary actuator gains (`kp` / motor gain) keyed by actuator name.
    pub identified_actuator_gains: BTreeMap<String, f64>,
    /// Identified actuator velocity damping gains (`kv`) keyed by actuator name.
    pub identified_actuator_kvs: BTreeMap<String, f64>,
    /// Identified electromechanical [`DrivetrainSpec`]s keyed by attached drivetrain index.
    pub identified_drivetrain_specs: BTreeMap<usize, DrivetrainSpec>,
    /// Identified [`TendonSpec`]s keyed by registered tendon index.
    pub identified_tendon_specs: BTreeMap<usize, TendonSpec>,
}

impl RoboticsSysidResult {
    /// Install the identified articulated model, geom sliding friction coefficients,
    /// and actuator gains/`kv`s onto `scene` (validating all names before mutating).
    ///
    /// # Errors
    /// Refuses unknown geoms/actuators or topology mismatch with `scene`.
    pub fn apply_to(&self, scene: &mut LoadedRoboticsScene) -> Result<(), RoboticsSysidError> {
        let mut geom_updates = Vec::with_capacity(self.identified_geom_friction.len());
        for (name, &mu) in &self.identified_geom_friction {
            let gid = scene
                .geom_id_by_name
                .get(name)
                .copied()
                .ok_or_else(|| RoboticsSysidError::UnknownGeom {
                    geom_name: name.clone(),
                })?;
            geom_updates.push((gid, mu));
        }
        let mut gain_updates = Vec::with_capacity(self.identified_actuator_gains.len());
        for (name, &gain) in &self.identified_actuator_gains {
            let idx = scene.actuator_index_by_name(name).ok_or_else(|| {
                RoboticsSysidError::UnknownActuator {
                    actuator_name: name.clone(),
                }
            })?;
            gain_updates.push((idx, gain));
        }
        let mut kv_updates = Vec::with_capacity(self.identified_actuator_kvs.len());
        for (name, &kv) in &self.identified_actuator_kvs {
            let idx = scene.actuator_index_by_name(name).ok_or_else(|| {
                RoboticsSysidError::UnknownActuator {
                    actuator_name: name.clone(),
                }
            })?;
            kv_updates.push((idx, kv));
        }
        let mut geom_tuple_updates =
            Vec::with_capacity(self.identified_geom_friction_tuples.len());
        for (name, &fric) in &self.identified_geom_friction_tuples {
            let gid = scene
                .geom_id_by_name
                .get(name)
                .copied()
                .ok_or_else(|| RoboticsSysidError::UnknownGeom {
                    geom_name: name.clone(),
                })?;
            geom_tuple_updates.push((gid, fric));
        }
        let mut tendon_updates = Vec::with_capacity(self.identified_tendon_specs.len());
        for (&tidx, spec) in &self.identified_tendon_specs {
            if scene.tendon_spec(tidx).is_none() {
                return Err(RoboticsSysidError::UnknownTendon { tendon_index: tidx });
            }
            tendon_updates.push((tidx, spec.clone()));
        }
        let mut dt_updates = Vec::with_capacity(self.identified_drivetrain_specs.len());
        for (&idx, &spec) in &self.identified_drivetrain_specs {
            if scene.drivetrain_spec(idx).is_none() {
                return Err(RoboticsSysidError::UnknownDrivetrain {
                    drivetrain_index: idx,
                });
            }
            spec.validate()
                .map_err(RoboticsWorldError::Drivetrain)?;
            dt_updates.push((idx, spec));
        }

        scene.replace_model_preserving_topology(Arc::clone(&self.applied_model))?;
        for (gid, mu) in geom_updates {
            scene.world.set_geom_sliding_friction(gid, mu)?;
        }
        for (gid, fric) in geom_tuple_updates {
            scene.world.set_geom_friction_tuple(gid, fric)?;
        }
        for (idx, gain) in gain_updates {
            scene.set_actuator_gain(idx, gain)?;
        }
        for (idx, kv) in kv_updates {
            scene.set_actuator_kv(idx, kv)?;
        }
        for (tidx, spec) in tendon_updates {
            scene.set_tendon_spec(tidx, spec)?;
        }
        for (idx, spec) in dt_updates {
            scene.set_drivetrain_spec(idx, spec)?;
        }
        Ok(())
    }
}

/// Convert `fs_mbd::articulated::SpatialInertia` into `fs_opt::pseudo_inertia::RigidBodyInertia`.
#[must_use]
pub fn spatial_to_rigid_body_inertia(si: SpatialInertia) -> RigidBodyInertia {
    let c = si.center_of_mass();
    let m = si.inertia_com().m;
    RigidBodyInertia {
        mass: si.mass(),
        com: [c.x, c.y, c.z],
        inertia_com: [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]],
    }
}

/// Convert `fs_opt::pseudo_inertia::RigidBodyInertia` into a validated
/// `fs_mbd::articulated::SpatialInertia`.
///
/// # Errors
/// Refuses non-positive mass or non-SPD rotational inertia tensors.
pub fn rigid_body_to_spatial_inertia(
    rbi: RigidBodyInertia,
) -> Result<SpatialInertia, ArticulatedError> {
    let i = rbi.inertia_com;
    let mat = Mat3 {
        m: [
            i[0][0], i[0][1], i[0][2], i[1][0], i[1][1], i[1][2], i[2][0], i[2][1], i[2][2],
        ],
    };
    SpatialInertia::new(rbi.mass, Vec3::new(rbi.com[0], rbi.com[1], rbi.com[2]), mat)
}

fn observation_dim(scene: &LoadedRoboticsScene, obs: SysidObservation) -> usize {
    match obs {
        SysidObservation::Qpos => scene.world.qpos().len(),
        SysidObservation::Qvel => scene.world.qvel().len(),
        SysidObservation::QposAndQvel => scene.world.qpos().len() + scene.world.qvel().len(),
        SysidObservation::Sensors => scene.sensor_bank.total_dim,
    }
}

fn capture_observation_into(
    scene: &mut LoadedRoboticsScene,
    obs: SysidObservation,
    out: &mut [f64],
) -> Result<(), RoboticsSysidError> {
    match obs {
        SysidObservation::Qpos => out.copy_from_slice(scene.world.qpos()),
        SysidObservation::Qvel => out.copy_from_slice(scene.world.qvel()),
        SysidObservation::QposAndQvel => {
            let nq = scene.world.qpos().len();
            out[..nq].copy_from_slice(scene.world.qpos());
            out[nq..].copy_from_slice(scene.world.qvel());
        }
        SysidObservation::Sensors => {
            scene.evaluate_sensors(out)?;
        }
    }
    Ok(())
}

/// Advance `scene` from its CURRENT committed state up to `end_time_s`,
/// applying linearly interpolated `control_ts` shifted by `control_delay_s`
/// (`u(t) = control_ts(t - control_delay_s)`) at each fixed substep `substep_dt_s`,
/// returning the recorded [`TimeSeries`].
fn rollout_from_current_state(
    scene: &mut LoadedRoboticsScene,
    control_ts: &TimeSeries,
    control_delay_s: f64,
    end_time_s: f64,
    substep_dt_s: f64,
    observation: SysidObservation,
) -> Result<TimeSeries, RoboticsSysidError> {
    let t0 = scene.world.time_s();
    if !end_time_s.is_finite() || end_time_s <= t0 {
        return Err(RoboticsSysidError::InvalidConfig {
            detail: format!("end_time_s ({end_time_s}) must be strictly greater than start ({t0})"),
        });
    }
    let nu = scene.actuators.len();
    if nu > 0 && control_ts.channels() != nu {
        return Err(RoboticsSysidError::InvalidConfig {
            detail: format!(
                "control_ts has {} channels, expected scene nu={nu}",
                control_ts.channels()
            ),
        });
    }
    let obs_dim = observation_dim(scene, observation);
    if obs_dim == 0 {
        return Err(RoboticsSysidError::InvalidConfig {
            detail: "selected observation has zero channels".to_string(),
        });
    }
    let n_steps = (((end_time_s - t0) / substep_dt_s).ceil() as usize).max(1);
    let mut times = Vec::with_capacity(n_steps + 1);
    let mut data = Vec::with_capacity((n_steps + 1) * obs_dim);
    let mut obs_buf = vec![0.0_f64; obs_dim];
    let mut ctrl_buf = vec![0.0_f64; nu];

    times.push(scene.world.time_s());
    capture_observation_into(scene, observation, &mut obs_buf)?;
    data.extend_from_slice(&obs_buf);

    for _ in 0..n_steps {
        let t_now = scene.world.time_s();
        if nu > 0 {
            control_ts.interpolate_at_into(t_now - control_delay_s, &mut ctrl_buf)?;
        }
        scene.step_ctrl(substep_dt_s, &ctrl_buf)?;
        times.push(scene.world.time_s());
        capture_observation_into(scene, observation, &mut obs_buf)?;
        data.extend_from_slice(&obs_buf);
    }
    Ok(TimeSeries::from_flat(times, data, obs_dim)?)
}

/// Deterministically roll out `scene` from `initial_state` up to `end_time_s`,
/// applying linearly interpolated `control_ts` shifted by `control_delay_s`
/// (`u(t) = control_ts(t - control_delay_s)`) at each fixed substep `substep_dt_s`,
/// and return the resulting trajectory as a [`TimeSeries`].
///
/// Restores `initial_state` after rollout so callers observe no residual mutation.
///
/// # Errors
/// Refuses non-positive `substep_dt_s`, invalid `end_time_s < initial_state.time_s()`,
/// mismatched control channel width, or simulation stepping failures.
pub fn simulate_scene_timeseries(
    scene: &mut LoadedRoboticsScene,
    initial_state: &RoboticsSceneCheckpoint,
    control_ts: &TimeSeries,
    control_delay_s: f64,
    end_time_s: f64,
    substep_dt_s: f64,
    observation: SysidObservation,
) -> Result<TimeSeries, RoboticsSysidError> {
    if !substep_dt_s.is_finite() || substep_dt_s <= 0.0 {
        return Err(RoboticsSysidError::InvalidConfig {
            detail: format!("substep_dt_s must be finite and > 0, got {substep_dt_s}"),
        });
    }
    if !control_delay_s.is_finite() {
        return Err(RoboticsSysidError::InvalidConfig {
            detail: format!("control_delay_s must be finite, got {control_delay_s}"),
        });
    }
    let result = (|| -> Result<TimeSeries, RoboticsSysidError> {
        scene.restore_full(initial_state)?;
        rollout_from_current_state(
            scene,
            control_ts,
            control_delay_s,
            end_time_s,
            substep_dt_s,
            observation,
        )
    })();

    let _ = scene.restore_full(initial_state);
    result
}

enum CompiledTarget {
    JointDamping { link_idx: usize, offset: usize },
    JointStiffness { link_idx: usize, offset: usize },
    JointArmature { link_idx: usize, offset: usize },
    JointFrictionLoss { link_idx: usize, offset: usize },
    JointSpringRef { link_idx: usize, offset: usize },
    LinkMass {
        link_idx: usize,
        offset: usize,
        base_mass: f64,
        scale_inertia: bool,
    },
    LinkPseudoInertia { link_idx: usize, offset: usize },
    ControlDelayS { offset: usize },
    GeomSlidingFriction {
        geom_id: usize,
        geom_name: String,
        offset: usize,
    },
    ActuatorGain {
        actuator_idx: usize,
        actuator_name: String,
        offset: usize,
    },
    ActuatorKv {
        actuator_idx: usize,
        actuator_name: String,
        offset: usize,
    },
    DrivetrainFrictionScale {
        drivetrain_idx: usize,
        offset: usize,
    },
    DrivetrainStiffnessScale {
        drivetrain_idx: usize,
        offset: usize,
    },
    DrivetrainBusVoltage {
        drivetrain_idx: usize,
        offset: usize,
    },
    DrivetrainMotorKt {
        drivetrain_idx: usize,
        base_kt: f64,
        offset: usize,
    },
    SensorDelay {
        channel_index: usize,
        offset: usize,
    },
    SensorGain {
        channel_index: usize,
        offset: usize,
    },
    SensorBias {
        channel_index: usize,
        offset: usize,
    },
    TendonStiffness {
        tendon_idx: usize,
        offset: usize,
    },
    TendonDamping {
        tendon_idx: usize,
        offset: usize,
    },
    TendonFrictionLoss {
        tendon_idx: usize,
        offset: usize,
    },
    LinkMassAndCom {
        link_idx: usize,
        offset: usize,
        base_mass: f64,
        scale_inertia: bool,
    },
    GeomFrictionTuple {
        geom_id: usize,
        geom_name: String,
        offset: usize,
    },
}

fn build_model_from_params(
    base_model: &ArticulatedModel,
    compiled: &[CompiledTarget],
    x: &[f64],
) -> Result<(Arc<ArticulatedModel>, Option<f64>), RoboticsSysidError> {
    let mut links: Vec<Link> = base_model.links().to_vec();
    let mut control_delay = None;

    for target in compiled {
        match *target {
            CompiledTarget::JointDamping { link_idx, offset } => {
                let l = &links[link_idx];
                let j = l.joint().with_damping(x[offset])?;
                links[link_idx] = Link::new(
                    l.name().to_string(),
                    l.parent(),
                    l.parent_from_child_zero(),
                    j,
                    l.inertia(),
                )
                .with_gravcomp(l.body_gravcomp())?;
            }
            CompiledTarget::JointStiffness { link_idx, offset } => {
                let l = &links[link_idx];
                let j = l.joint().with_stiffness(x[offset])?;
                links[link_idx] = Link::new(
                    l.name().to_string(),
                    l.parent(),
                    l.parent_from_child_zero(),
                    j,
                    l.inertia(),
                )
                .with_gravcomp(l.body_gravcomp())?;
            }
            CompiledTarget::JointArmature { link_idx, offset } => {
                let l = &links[link_idx];
                let j = l.joint().with_armature(x[offset])?;
                links[link_idx] = Link::new(
                    l.name().to_string(),
                    l.parent(),
                    l.parent_from_child_zero(),
                    j,
                    l.inertia(),
                )
                .with_gravcomp(l.body_gravcomp())?;
            }
            CompiledTarget::JointFrictionLoss { link_idx, offset } => {
                let l = &links[link_idx];
                let j = l.joint().with_frictionloss(x[offset])?;
                links[link_idx] = Link::new(
                    l.name().to_string(),
                    l.parent(),
                    l.parent_from_child_zero(),
                    j,
                    l.inertia(),
                )
                .with_gravcomp(l.body_gravcomp())?;
            }
            CompiledTarget::JointSpringRef { link_idx, offset } => {
                let l = &links[link_idx];
                let j = l.joint().with_spring_ref(x[offset])?;
                links[link_idx] = Link::new(
                    l.name().to_string(),
                    l.parent(),
                    l.parent_from_child_zero(),
                    j,
                    l.inertia(),
                )
                .with_gravcomp(l.body_gravcomp())?;
            }
            CompiledTarget::LinkMass {
                link_idx,
                offset,
                base_mass,
                scale_inertia,
            } => {
                let l = &links[link_idx];
                let m_new = x[offset];
                let si0 = l.inertia();
                let mut mat = si0.inertia_com();
                if scale_inertia {
                    let ratio = m_new / base_mass;
                    for entry in &mut mat.m {
                        *entry *= ratio;
                    }
                }
                let si_new = SpatialInertia::new(m_new, si0.center_of_mass(), mat)?;
                links[link_idx] = Link::new(
                    l.name().to_string(),
                    l.parent(),
                    l.parent_from_child_zero(),
                    l.joint(),
                    si_new,
                )
                .with_gravcomp(l.body_gravcomp())?;
            }
            CompiledTarget::LinkPseudoInertia { link_idx, offset } => {
                let l = &links[link_idx];
                let mut theta = [0.0_f64; 10];
                theta.copy_from_slice(&x[offset..offset + 10]);
                let lc = LogCholeskyInertia::from_array(theta)?;
                let rbi = lc.to_rigid_body_inertia()?;
                let si_new = rigid_body_to_spatial_inertia(rbi)?;
                links[link_idx] = Link::new(
                    l.name().to_string(),
                    l.parent(),
                    l.parent_from_child_zero(),
                    l.joint(),
                    si_new,
                )
                .with_gravcomp(l.body_gravcomp())?;
            }
            CompiledTarget::ControlDelayS { offset } => {
                control_delay = Some(x[offset]);
            }
            CompiledTarget::LinkMassAndCom {
                link_idx,
                offset,
                base_mass,
                scale_inertia,
            } => {
                let l = &links[link_idx];
                let m_new = x[offset];
                let com_new = Vec3::new(x[offset + 1], x[offset + 2], x[offset + 3]);
                let si0 = l.inertia();
                let mut mat = si0.inertia_com();
                if scale_inertia {
                    let ratio = m_new / base_mass;
                    for entry in &mut mat.m {
                        *entry *= ratio;
                    }
                }
                let si_new = SpatialInertia::new(m_new, com_new, mat)?;
                links[link_idx] = Link::new(
                    l.name().to_string(),
                    l.parent(),
                    l.parent_from_child_zero(),
                    l.joint(),
                    si_new,
                )
                .with_gravcomp(l.body_gravcomp())?;
            }
            CompiledTarget::GeomSlidingFriction { .. }
            | CompiledTarget::GeomFrictionTuple { .. }
            | CompiledTarget::ActuatorGain { .. }
            | CompiledTarget::ActuatorKv { .. }
            | CompiledTarget::DrivetrainFrictionScale { .. }
            | CompiledTarget::DrivetrainStiffnessScale { .. }
            | CompiledTarget::DrivetrainBusVoltage { .. }
            | CompiledTarget::DrivetrainMotorKt { .. }
            | CompiledTarget::SensorDelay { .. }
            | CompiledTarget::SensorGain { .. }
            | CompiledTarget::SensorBias { .. }
            | CompiledTarget::TendonStiffness { .. }
            | CompiledTarget::TendonDamping { .. }
            | CompiledTarget::TendonFrictionLoss { .. } => {}
        }
    }

    Ok((Arc::new(ArticulatedModel::new(links)?), control_delay))
}

fn build_tendon_specs_from_params(
    saved_tendons: &BTreeMap<usize, TendonSpec>,
    compiled: &[CompiledTarget],
    x: &[f64],
) -> Result<BTreeMap<usize, TendonSpec>, RoboticsSysidError> {
    let mut specs = saved_tendons.clone();
    for target in compiled {
        match *target {
            CompiledTarget::TendonStiffness { tendon_idx, offset } => {
                let s = specs
                    .get_mut(&tendon_idx)
                    .ok_or(RoboticsSysidError::UnknownTendon {
                        tendon_index: tendon_idx,
                    })?;
                let k = x[offset];
                s.spring = match s.spring {
                    TendonSpringLaw::None => TendonSpringLaw::TwoSided {
                        rest_range: [0.0, 0.0],
                        stiffness: k,
                        damping: 0.0,
                    },
                    TendonSpringLaw::TwoSided {
                        rest_range,
                        damping,
                        ..
                    } => TendonSpringLaw::TwoSided {
                        rest_range,
                        stiffness: k,
                        damping,
                    },
                    TendonSpringLaw::PullOnlyDampedCable {
                        rest_length,
                        damping,
                        ..
                    } => TendonSpringLaw::PullOnlyDampedCable {
                        rest_length,
                        stiffness: k,
                        damping,
                    },
                };
            }
            CompiledTarget::TendonDamping { tendon_idx, offset } => {
                let s = specs
                    .get_mut(&tendon_idx)
                    .ok_or(RoboticsSysidError::UnknownTendon {
                        tendon_index: tendon_idx,
                    })?;
                let b = x[offset];
                s.spring = match s.spring {
                    TendonSpringLaw::None => TendonSpringLaw::TwoSided {
                        rest_range: [0.0, 0.0],
                        stiffness: 0.0,
                        damping: b,
                    },
                    TendonSpringLaw::TwoSided {
                        rest_range,
                        stiffness,
                        ..
                    } => TendonSpringLaw::TwoSided {
                        rest_range,
                        stiffness,
                        damping: b,
                    },
                    TendonSpringLaw::PullOnlyDampedCable {
                        rest_length,
                        stiffness,
                        ..
                    } => TendonSpringLaw::PullOnlyDampedCable {
                        rest_length,
                        stiffness,
                        damping: b,
                    },
                };
            }
            CompiledTarget::TendonFrictionLoss { tendon_idx, offset } => {
                let s = specs
                    .get_mut(&tendon_idx)
                    .ok_or(RoboticsSysidError::UnknownTendon {
                        tendon_index: tendon_idx,
                    })?;
                s.frictionloss = x[offset];
            }
            _ => {}
        }
    }
    Ok(specs)
}

fn build_drivetrain_specs_from_params(
    saved_drivetrains: &BTreeMap<usize, DrivetrainSpec>,
    compiled: &[CompiledTarget],
    x: &[f64],
) -> Result<BTreeMap<usize, DrivetrainSpec>, RoboticsSysidError> {
    let mut specs = saved_drivetrains.clone();
    // Apply each target statelessly onto the original saved base spec so optimizer iterates
    // never compound multiplicative scales across finite-difference probes.
    for target in compiled {
        match *target {
            CompiledTarget::DrivetrainFrictionScale {
                drivetrain_idx,
                offset,
            } => {
                let s = specs.get_mut(&drivetrain_idx).ok_or(
                    RoboticsSysidError::UnknownDrivetrain {
                        drivetrain_index: drivetrain_idx,
                    },
                )?;
                *s = s
                    .with_scaled_friction(x[offset])
                    .map_err(RoboticsWorldError::Drivetrain)?;
            }
            CompiledTarget::DrivetrainStiffnessScale {
                drivetrain_idx,
                offset,
            } => {
                let s = specs.get_mut(&drivetrain_idx).ok_or(
                    RoboticsSysidError::UnknownDrivetrain {
                        drivetrain_index: drivetrain_idx,
                    },
                )?;
                *s = s
                    .with_scaled_stiffness(x[offset])
                    .map_err(RoboticsWorldError::Drivetrain)?;
            }
            CompiledTarget::DrivetrainBusVoltage {
                drivetrain_idx,
                offset,
            } => {
                let s = specs.get_mut(&drivetrain_idx).ok_or(
                    RoboticsSysidError::UnknownDrivetrain {
                        drivetrain_index: drivetrain_idx,
                    },
                )?;
                s.motor.bus_voltage_v = x[offset];
                s.validate().map_err(RoboticsWorldError::Drivetrain)?;
            }
            CompiledTarget::DrivetrainMotorKt {
                drivetrain_idx,
                base_kt,
                offset,
            } => {
                let s = specs.get_mut(&drivetrain_idx).ok_or(
                    RoboticsSysidError::UnknownDrivetrain {
                        drivetrain_index: drivetrain_idx,
                    },
                )?;
                let kt_new = x[offset];
                let ratio = kt_new / base_kt;
                s.motor.torque_constant_nm_per_a = kt_new;
                s.motor.back_emf_v_s_per_rad *= ratio;
                s.validate().map_err(RoboticsWorldError::Drivetrain)?;
            }
            _ => {}
        }
    }
    Ok(specs)
}

fn apply_scene_level_params(
    scene: &mut LoadedRoboticsScene,
    saved_drivetrains: &BTreeMap<usize, DrivetrainSpec>,
    saved_tendons: &BTreeMap<usize, TendonSpec>,
    compiled: &[CompiledTarget],
    x: &[f64],
) -> Result<(), RoboticsSysidError> {
    for target in compiled {
        match target {
            CompiledTarget::GeomSlidingFriction {
                geom_id, offset, ..
            } => {
                scene.world.set_geom_sliding_friction(*geom_id, x[*offset])?;
            }
            CompiledTarget::GeomFrictionTuple {
                geom_id, offset, ..
            } => {
                let fric = [
                    x[*offset],
                    x[*offset + 1],
                    x[*offset + 2],
                    x[*offset + 3],
                    x[*offset + 4],
                ];
                scene.world.set_geom_friction_tuple(*geom_id, fric)?;
            }
            CompiledTarget::ActuatorGain {
                actuator_idx,
                offset,
                ..
            } => {
                scene.set_actuator_gain(*actuator_idx, x[*offset])?;
            }
            CompiledTarget::ActuatorKv {
                actuator_idx,
                offset,
                ..
            } => {
                scene.set_actuator_kv(*actuator_idx, x[*offset])?;
            }
            _ => {}
        }
    }
    if !saved_tendons.is_empty() {
        let specs = build_tendon_specs_from_params(saved_tendons, compiled, x)?;
        for (tidx, spec) in specs {
            scene.set_tendon_spec(tidx, spec)?;
        }
    }
    if !saved_drivetrains.is_empty() {
        let specs = build_drivetrain_specs_from_params(saved_drivetrains, compiled, x)?;
        for (dt_idx, spec) in specs {
            scene.set_drivetrain_spec(dt_idx, spec)?;
        }
    }
    Ok(())
}

fn rms_norm(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = v.iter().map(|&x| x * x).sum();
    det::sqrt(sum_sq / (v.len() as f64))
}

/// Identify physical dynamics, Rucker–Wensing pseudo-inertia, and/or continuous
/// control-delay parameters on a live [`LoadedRoboticsScene`] against measured
/// trajectory data using box-constrained Gauss–Newton / Levenberg–Marquardt
/// (`fs_opt::sysid::least_squares_box`).
///
/// Always restores the original model and `initial_state` before returning.
///
/// # Errors
/// Refuses empty/invalid targets, unknown links, invalid bounds, channel
/// mismatches, or optimizer / rollout failures.
#[allow(clippy::too_many_lines)]
pub fn identify_robotics_scene(
    scene: &mut LoadedRoboticsScene,
    initial_state: &RoboticsSceneCheckpoint,
    control_ts: &TimeSeries,
    measured_ts: &TimeSeries,
    targets: &[SysidTarget],
    config: &RoboticsSysidConfig,
) -> Result<RoboticsSysidResult, RoboticsSysidError> {
    let exp = SysidExperiment::single_shooting(
        initial_state.clone(),
        control_ts.clone(),
        measured_ts.clone(),
    );
    identify_robotics_scene_multi(scene, &[exp], targets, config)
}

struct PreparedChunk {
    initial_state: RoboticsSceneCheckpoint,
    control_ts: TimeSeries,
    comparison_ts: TimeSeries,
    rollout_end_s: f64,
    weight: f64,
    normalize_by_measured: bool,
}

/// Multi-experiment, multiple-shooting, parallel-batched robotics system identification
/// over [`LoadedRoboticsScene`] (`S1`).
///
/// - Accepts one or more [`SysidExperiment`]s, splitting any experiment with
///   `chunk_size: Some(k)` into independent multiple-shooting chunks initialized from
///   `state_ts` (`[qpos | qvel]`).
/// - Evaluates `(n_fd * n_chunks)` rollouts in parallel across up to `config.num_workers.clamp(1, 8)`
///   workers on `fs_exec::hybrid_pool::parallel_for_steal`, assembling residuals in strict
///   canonical `(chunk, sample, channel)` order for **0-ULP bit-identical** results across
///   `1, 4, 8` threads.
/// - Always restores the caller's original model, geom frictions, actuators, tendons,
///   drivetrains, and checkpoint state before returning (both on success and on error).
#[allow(clippy::too_many_lines)]
pub fn identify_robotics_scene_multi(
    scene: &mut LoadedRoboticsScene,
    experiments: &[SysidExperiment],
    targets: &[SysidTarget],
    config: &RoboticsSysidConfig,
) -> Result<RoboticsSysidResult, RoboticsSysidError> {
    if experiments.is_empty() {
        return Err(RoboticsSysidError::InvalidConfig {
            detail: "experiments must be non-empty".to_string(),
        });
    }
    if targets.is_empty() {
        return Err(RoboticsSysidError::InvalidConfig {
            detail: "targets must be non-empty".to_string(),
        });
    }
    let substep_dt_s = config.substep_dt_s.unwrap_or(scene.default_dt_s);
    if !substep_dt_s.is_finite() || substep_dt_s <= 0.0 {
        return Err(RoboticsSysidError::InvalidConfig {
            detail: format!("substep_dt_s must be finite and > 0, got {substep_dt_s}"),
        });
    }
    let obs_dim = observation_dim(scene, config.observation);
    if obs_dim == 0 {
        return Err(RoboticsSysidError::InvalidConfig {
            detail: "selected observation has zero channels".to_string(),
        });
    }
    for (ei, exp) in experiments.iter().enumerate() {
        if exp.measured_ts.channels() != obs_dim {
            return Err(RoboticsSysidError::InvalidConfig {
                detail: format!(
                    "experiment[{ei}].measured_ts has {} channels, expected observation width {obs_dim}",
                    exp.measured_ts.channels()
                ),
            });
        }
        if !exp.weight.is_finite() || exp.weight <= 0.0 {
            return Err(RoboticsSysidError::InvalidConfig {
                detail: format!(
                    "experiment[{ei}].weight must be finite and > 0, got {}",
                    exp.weight
                ),
            });
        }
    }
    let weights = if config.channel_weights.is_empty() {
        vec![1.0_f64; obs_dim]
    } else {
        if config.channel_weights.len() != obs_dim {
            return Err(RoboticsSysidError::InvalidConfig {
                detail: format!(
                    "channel_weights len {} != observation width {obs_dim}",
                    config.channel_weights.len()
                ),
            });
        }
        for &w in &config.channel_weights {
            if !w.is_finite() || w <= 0.0 {
                return Err(RoboticsSysidError::InvalidConfig {
                    detail: format!("channel_weights entries must be finite and > 0, got {w}"),
                });
            }
        }
        config.channel_weights.clone()
    };

    let base_model = Arc::clone(scene.world.model());
    let base_checkpoint = scene.checkpoint_full();
    let resolve_link = |name: &str| -> Result<usize, RoboticsSysidError> {
        scene
            .link_index_by_name
            .get(name)
            .copied()
            .ok_or_else(|| RoboticsSysidError::UnknownLink {
                link_name: name.to_string(),
            })
    };

    let mut compiled = Vec::with_capacity(targets.len());
    let mut x0 = Vec::new();
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut parameter_names = Vec::new();
    let mut delay_bounds: Option<[f64; 2]> = None;
    let mut sensor_delay_bounds: Option<[f64; 2]> = None;
    let mut seen_geom_ids: BTreeSet<usize> = BTreeSet::new();
    let mut seen_act_gain_ids: BTreeSet<usize> = BTreeSet::new();
    let mut seen_act_kv_ids: BTreeSet<usize> = BTreeSet::new();
    let mut seen_dt_fric_ids: BTreeSet<usize> = BTreeSet::new();
    let mut seen_dt_stiff_ids: BTreeSet<usize> = BTreeSet::new();
    let mut seen_dt_bus_ids: BTreeSet<usize> = BTreeSet::new();
    let mut seen_dt_kt_ids: BTreeSet<usize> = BTreeSet::new();
    let mut seen_sensor_delay_ch: BTreeSet<usize> = BTreeSet::new();
    let mut seen_sensor_gain_ch: BTreeSet<usize> = BTreeSet::new();
    let mut seen_sensor_bias_ch: BTreeSet<usize> = BTreeSet::new();
    let mut seen_tendon_stiff: BTreeSet<usize> = BTreeSet::new();
    let mut seen_tendon_damp: BTreeSet<usize> = BTreeSet::new();
    let mut seen_tendon_fric: BTreeSet<usize> = BTreeSet::new();
    let mut saved_geom_frictions: Vec<(usize, [f64; 5])> = Vec::new();
    let mut saved_actuators: BTreeMap<usize, (Option<f64>, Option<f64>, MjcfActuator)> =
        BTreeMap::new();
    let mut saved_drivetrains: BTreeMap<usize, DrivetrainSpec> = BTreeMap::new();
    let mut saved_tendons: BTreeMap<usize, TendonSpec> = BTreeMap::new();

    let check_bounds = |label: &str, b: [f64; 2], min_lo: f64| -> Result<(), RoboticsSysidError> {
        if !b[0].is_finite() || !b[1].is_finite() || b[0] > b[1] || b[0] < min_lo {
            return Err(RoboticsSysidError::InvalidConfig {
                detail: format!("invalid bounds {b:?} for {label} (min allowed {min_lo})"),
            });
        }
        Ok(())
    };

    for target in targets {
        let offset = x0.len();
        match target {
            SysidTarget::JointDamping { link_name, bounds } => {
                check_bounds("JointDamping", *bounds, 0.0)?;
                let link_idx = resolve_link(link_name)?;
                let val = base_model.links()[link_idx]
                    .joint()
                    .dynamics()
                    .damping()
                    .clamp(bounds[0], bounds[1]);
                x0.push(val);
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("{link_name}.damping"));
                compiled.push(CompiledTarget::JointDamping { link_idx, offset });
            }
            SysidTarget::JointStiffness { link_name, bounds } => {
                check_bounds("JointStiffness", *bounds, 0.0)?;
                let link_idx = resolve_link(link_name)?;
                let val = base_model.links()[link_idx]
                    .joint()
                    .dynamics()
                    .stiffness()
                    .clamp(bounds[0], bounds[1]);
                x0.push(val);
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("{link_name}.stiffness"));
                compiled.push(CompiledTarget::JointStiffness { link_idx, offset });
            }
            SysidTarget::JointArmature { link_name, bounds } => {
                check_bounds("JointArmature", *bounds, 0.0)?;
                let link_idx = resolve_link(link_name)?;
                let val = base_model.links()[link_idx]
                    .joint()
                    .dynamics()
                    .armature()
                    .clamp(bounds[0], bounds[1]);
                x0.push(val);
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("{link_name}.armature"));
                compiled.push(CompiledTarget::JointArmature { link_idx, offset });
            }
            SysidTarget::JointFrictionLoss { link_name, bounds } => {
                check_bounds("JointFrictionLoss", *bounds, 0.0)?;
                let link_idx = resolve_link(link_name)?;
                let val = base_model.links()[link_idx]
                    .joint()
                    .dynamics()
                    .frictionloss()
                    .clamp(bounds[0], bounds[1]);
                x0.push(val);
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("{link_name}.frictionloss"));
                compiled.push(CompiledTarget::JointFrictionLoss { link_idx, offset });
            }
            SysidTarget::JointSpringRef { link_name, bounds } => {
                check_bounds("JointSpringRef", *bounds, f64::NEG_INFINITY)?;
                let link_idx = resolve_link(link_name)?;
                let val = base_model.links()[link_idx]
                    .joint()
                    .dynamics()
                    .spring_ref()
                    .clamp(bounds[0], bounds[1]);
                x0.push(val);
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("{link_name}.spring_ref"));
                compiled.push(CompiledTarget::JointSpringRef { link_idx, offset });
            }
            SysidTarget::LinkMass {
                link_name,
                bounds,
                scale_inertia,
            } => {
                check_bounds("LinkMass", *bounds, 1.0e-12)?;
                let link_idx = resolve_link(link_name)?;
                let base_mass = base_model.links()[link_idx].inertia().mass();
                x0.push(base_mass.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("{link_name}.mass"));
                compiled.push(CompiledTarget::LinkMass {
                    link_idx,
                    offset,
                    base_mass,
                    scale_inertia: *scale_inertia,
                });
            }
            SysidTarget::LinkPseudoInertia { link_name, bounds } => {
                let link_idx = resolve_link(link_name)?;
                let rbi = spatial_to_rigid_body_inertia(base_model.links()[link_idx].inertia());
                let lc = LogCholeskyInertia::from_rigid_body_inertia(rbi)?;
                let (lo10, hi10) = lc.theta_box_bounds(*bounds)?;
                let th = lc.to_array();
                for k in 0..10 {
                    x0.push(th[k]);
                    lower.push(lo10[k]);
                    upper.push(hi10[k]);
                    parameter_names.push(format!("{link_name}.pseudo_inertia[{k}]"));
                }
                compiled.push(CompiledTarget::LinkPseudoInertia { link_idx, offset });
            }
            SysidTarget::ControlDelayS { initial_s, bounds } => {
                if delay_bounds.is_some() {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: "at most one ControlDelayS target is allowed".to_string(),
                    });
                }
                check_bounds("ControlDelayS", *bounds, f64::NEG_INFINITY)?;
                if !initial_s.is_finite() || *initial_s < bounds[0] || *initial_s > bounds[1] {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "ControlDelayS initial_s ({initial_s}) must lie inside {bounds:?}"
                        ),
                    });
                }
                delay_bounds = Some(*bounds);
                x0.push(*initial_s);
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push("control_delay_s".to_string());
                compiled.push(CompiledTarget::ControlDelayS { offset });
            }
            SysidTarget::GeomSlidingFriction { geom_name, bounds } => {
                check_bounds("GeomSlidingFriction", *bounds, 0.0)?;
                let geom_id = scene
                    .geom_id_by_name
                    .get(geom_name)
                    .copied()
                    .ok_or_else(|| RoboticsSysidError::UnknownGeom {
                        geom_name: geom_name.clone(),
                    })?;
                if !seen_geom_ids.insert(geom_id) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate GeomSlidingFriction target for {geom_name:?}"),
                    });
                }
                let fric = scene.world.geom_friction(geom_id).ok_or_else(|| {
                    RoboticsSysidError::UnknownGeom {
                        geom_name: geom_name.clone(),
                    }
                })?;
                saved_geom_frictions.push((geom_id, fric));
                x0.push(fric[0].clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("geom.{geom_name}.friction_mu"));
                compiled.push(CompiledTarget::GeomSlidingFriction {
                    geom_id,
                    geom_name: geom_name.clone(),
                    offset,
                });
            }
            SysidTarget::ActuatorGain {
                actuator_name,
                bounds,
            } => {
                let actuator_idx = scene.actuator_index_by_name(actuator_name).ok_or_else(|| {
                    RoboticsSysidError::UnknownActuator {
                        actuator_name: actuator_name.clone(),
                    }
                })?;
                let kind = scene.actuator_specs[actuator_idx].kind;
                let min_lo = match kind {
                    MjcfActuatorKind::Position
                    | MjcfActuatorKind::IntVelocity
                    | MjcfActuatorKind::Velocity
                    | MjcfActuatorKind::Damper
                    | MjcfActuatorKind::Adhesion => 0.0,
                    _ => f64::NEG_INFINITY,
                };
                check_bounds("ActuatorGain", *bounds, min_lo)?;
                if !seen_act_gain_ids.insert(actuator_idx) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate ActuatorGain target for {actuator_name:?}"),
                    });
                }
                if seen_act_kv_ids.contains(&actuator_idx)
                    && matches!(kind, MjcfActuatorKind::Velocity | MjcfActuatorKind::Damper)
                {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "cannot target both ActuatorGain and ActuatorKv on {kind:?} actuator {actuator_name:?}"
                        ),
                    });
                }
                let val = scene.actuator_gain(actuator_idx).ok_or_else(|| {
                    RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "actuator {actuator_name:?} ({kind:?}) does not expose a scalar gain target"
                        ),
                    }
                })?;
                saved_actuators.entry(actuator_idx).or_insert_with(|| {
                    (
                        scene.actuator_gain(actuator_idx),
                        scene.actuator_kv(actuator_idx),
                        scene.actuator_specs[actuator_idx].clone(),
                    )
                });
                x0.push(val.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("actuator.{actuator_name}.gain"));
                compiled.push(CompiledTarget::ActuatorGain {
                    actuator_idx,
                    actuator_name: actuator_name.clone(),
                    offset,
                });
            }
            SysidTarget::ActuatorKv {
                actuator_name,
                bounds,
            } => {
                check_bounds("ActuatorKv", *bounds, 0.0)?;
                let actuator_idx = scene.actuator_index_by_name(actuator_name).ok_or_else(|| {
                    RoboticsSysidError::UnknownActuator {
                        actuator_name: actuator_name.clone(),
                    }
                })?;
                let kind = scene.actuator_specs[actuator_idx].kind;
                if !seen_act_kv_ids.insert(actuator_idx) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate ActuatorKv target for {actuator_name:?}"),
                    });
                }
                if seen_act_gain_ids.contains(&actuator_idx)
                    && matches!(kind, MjcfActuatorKind::Velocity | MjcfActuatorKind::Damper)
                {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "cannot target both ActuatorGain and ActuatorKv on {kind:?} actuator {actuator_name:?}"
                        ),
                    });
                }
                let val = scene.actuator_kv(actuator_idx).ok_or_else(|| {
                    RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "actuator {actuator_name:?} ({kind:?}) does not expose a kv target"
                        ),
                    }
                })?;
                saved_actuators.entry(actuator_idx).or_insert_with(|| {
                    (
                        scene.actuator_gain(actuator_idx),
                        scene.actuator_kv(actuator_idx),
                        scene.actuator_specs[actuator_idx].clone(),
                    )
                });
                x0.push(val.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("actuator.{actuator_name}.kv"));
                compiled.push(CompiledTarget::ActuatorKv {
                    actuator_idx,
                    actuator_name: actuator_name.clone(),
                    offset,
                });
            }
            SysidTarget::DrivetrainFrictionScale {
                drivetrain_index,
                bounds,
            } => {
                check_bounds("DrivetrainFrictionScale", *bounds, 0.0)?;
                let base_spec = *scene.drivetrain_spec(*drivetrain_index).ok_or(
                    RoboticsSysidError::UnknownDrivetrain {
                        drivetrain_index: *drivetrain_index,
                    },
                )?;
                if !seen_dt_fric_ids.insert(*drivetrain_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "duplicate DrivetrainFrictionScale target for drivetrain {drivetrain_index}"
                        ),
                    });
                }
                saved_drivetrains
                    .entry(*drivetrain_index)
                    .or_insert(base_spec);
                x0.push(1.0_f64.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("drivetrain[{drivetrain_index}].friction_scale"));
                compiled.push(CompiledTarget::DrivetrainFrictionScale {
                    drivetrain_idx: *drivetrain_index,
                    offset,
                });
            }
            SysidTarget::DrivetrainStiffnessScale {
                drivetrain_index,
                bounds,
            } => {
                check_bounds("DrivetrainStiffnessScale", *bounds, 1.0e-6)?;
                let base_spec = *scene.drivetrain_spec(*drivetrain_index).ok_or(
                    RoboticsSysidError::UnknownDrivetrain {
                        drivetrain_index: *drivetrain_index,
                    },
                )?;
                if !seen_dt_stiff_ids.insert(*drivetrain_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "duplicate DrivetrainStiffnessScale target for drivetrain {drivetrain_index}"
                        ),
                    });
                }
                saved_drivetrains
                    .entry(*drivetrain_index)
                    .or_insert(base_spec);
                x0.push(1.0_f64.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("drivetrain[{drivetrain_index}].stiffness_scale"));
                compiled.push(CompiledTarget::DrivetrainStiffnessScale {
                    drivetrain_idx: *drivetrain_index,
                    offset,
                });
            }
            SysidTarget::DrivetrainBusVoltage {
                drivetrain_index,
                bounds,
            } => {
                check_bounds("DrivetrainBusVoltage", *bounds, 1.0e-3)?;
                let base_spec = *scene.drivetrain_spec(*drivetrain_index).ok_or(
                    RoboticsSysidError::UnknownDrivetrain {
                        drivetrain_index: *drivetrain_index,
                    },
                )?;
                if !seen_dt_bus_ids.insert(*drivetrain_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "duplicate DrivetrainBusVoltage target for drivetrain {drivetrain_index}"
                        ),
                    });
                }
                saved_drivetrains
                    .entry(*drivetrain_index)
                    .or_insert(base_spec);
                x0.push(base_spec.motor.bus_voltage_v.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("drivetrain[{drivetrain_index}].bus_voltage_v"));
                compiled.push(CompiledTarget::DrivetrainBusVoltage {
                    drivetrain_idx: *drivetrain_index,
                    offset,
                });
            }
            SysidTarget::DrivetrainMotorKt {
                drivetrain_index,
                bounds,
            } => {
                check_bounds("DrivetrainMotorKt", *bounds, 1.0e-6)?;
                let base_spec = *scene.drivetrain_spec(*drivetrain_index).ok_or(
                    RoboticsSysidError::UnknownDrivetrain {
                        drivetrain_index: *drivetrain_index,
                    },
                )?;
                if !seen_dt_kt_ids.insert(*drivetrain_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "duplicate DrivetrainMotorKt target for drivetrain {drivetrain_index}"
                        ),
                    });
                }
                saved_drivetrains
                    .entry(*drivetrain_index)
                    .or_insert(base_spec);
                x0.push(
                    base_spec
                        .motor
                        .torque_constant_nm_per_a
                        .clamp(bounds[0], bounds[1]),
                );
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("drivetrain[{drivetrain_index}].motor_kt"));
                compiled.push(CompiledTarget::DrivetrainMotorKt {
                    drivetrain_idx: *drivetrain_index,
                    base_kt: base_spec.motor.torque_constant_nm_per_a,
                    offset,
                });
            }
            SysidTarget::SensorDelay {
                channel_index,
                initial_s,
                bounds,
            } => {
                if *channel_index >= obs_dim {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "SensorDelay channel_index {channel_index} >= obs_dim {obs_dim}"
                        ),
                    });
                }
                if !seen_sensor_delay_ch.insert(*channel_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate SensorDelay for channel {channel_index}"),
                    });
                }
                check_bounds("SensorDelay", *bounds, f64::NEG_INFINITY)?;
                if !initial_s.is_finite() || *initial_s < bounds[0] || *initial_s > bounds[1] {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "SensorDelay initial_s ({initial_s}) must lie inside {bounds:?}"
                        ),
                    });
                }
                sensor_delay_bounds = Some(match sensor_delay_bounds {
                    Some([lo, hi]) => [lo.min(bounds[0]), hi.max(bounds[1])],
                    None => *bounds,
                });
                x0.push(*initial_s);
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("sensor[{channel_index}].delay_s"));
                compiled.push(CompiledTarget::SensorDelay {
                    channel_index: *channel_index,
                    offset,
                });
            }
            SysidTarget::SensorGain {
                channel_index,
                initial,
                bounds,
            } => {
                if *channel_index >= obs_dim {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "SensorGain channel_index {channel_index} >= obs_dim {obs_dim}"
                        ),
                    });
                }
                if !seen_sensor_gain_ch.insert(*channel_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate SensorGain for channel {channel_index}"),
                    });
                }
                check_bounds("SensorGain", *bounds, f64::NEG_INFINITY)?;
                x0.push(initial.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("sensor[{channel_index}].gain"));
                compiled.push(CompiledTarget::SensorGain {
                    channel_index: *channel_index,
                    offset,
                });
            }
            SysidTarget::SensorBias {
                channel_index,
                initial,
                bounds,
            } => {
                if *channel_index >= obs_dim {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!(
                            "SensorBias channel_index {channel_index} >= obs_dim {obs_dim}"
                        ),
                    });
                }
                if !seen_sensor_bias_ch.insert(*channel_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate SensorBias for channel {channel_index}"),
                    });
                }
                check_bounds("SensorBias", *bounds, f64::NEG_INFINITY)?;
                x0.push(initial.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("sensor[{channel_index}].bias"));
                compiled.push(CompiledTarget::SensorBias {
                    channel_index: *channel_index,
                    offset,
                });
            }
            SysidTarget::TendonStiffness {
                tendon_index,
                bounds,
            } => {
                check_bounds("TendonStiffness", *bounds, 0.0)?;
                let spec = scene
                    .tendon_spec(*tendon_index)
                    .ok_or(RoboticsSysidError::UnknownTendon {
                        tendon_index: *tendon_index,
                    })?
                    .clone();
                if !seen_tendon_stiff.insert(*tendon_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate TendonStiffness for tendon {tendon_index}"),
                    });
                }
                let val = match spec.spring {
                    TendonSpringLaw::None => 0.0,
                    TendonSpringLaw::TwoSided { stiffness, .. }
                    | TendonSpringLaw::PullOnlyDampedCable { stiffness, .. } => stiffness,
                };
                saved_tendons.entry(*tendon_index).or_insert(spec);
                x0.push(val.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("tendon[{tendon_index}].stiffness"));
                compiled.push(CompiledTarget::TendonStiffness {
                    tendon_idx: *tendon_index,
                    offset,
                });
            }
            SysidTarget::TendonDamping {
                tendon_index,
                bounds,
            } => {
                check_bounds("TendonDamping", *bounds, 0.0)?;
                let spec = scene
                    .tendon_spec(*tendon_index)
                    .ok_or(RoboticsSysidError::UnknownTendon {
                        tendon_index: *tendon_index,
                    })?
                    .clone();
                if !seen_tendon_damp.insert(*tendon_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate TendonDamping for tendon {tendon_index}"),
                    });
                }
                let val = match spec.spring {
                    TendonSpringLaw::None => 0.0,
                    TendonSpringLaw::TwoSided { damping, .. }
                    | TendonSpringLaw::PullOnlyDampedCable { damping, .. } => damping,
                };
                saved_tendons.entry(*tendon_index).or_insert(spec);
                x0.push(val.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("tendon[{tendon_index}].damping"));
                compiled.push(CompiledTarget::TendonDamping {
                    tendon_idx: *tendon_index,
                    offset,
                });
            }
            SysidTarget::TendonFrictionLoss {
                tendon_index,
                bounds,
            } => {
                check_bounds("TendonFrictionLoss", *bounds, 0.0)?;
                let spec = scene
                    .tendon_spec(*tendon_index)
                    .ok_or(RoboticsSysidError::UnknownTendon {
                        tendon_index: *tendon_index,
                    })?
                    .clone();
                if !seen_tendon_fric.insert(*tendon_index) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate TendonFrictionLoss for tendon {tendon_index}"),
                    });
                }
                let val = spec.frictionloss;
                saved_tendons.entry(*tendon_index).or_insert(spec);
                x0.push(val.clamp(bounds[0], bounds[1]));
                lower.push(bounds[0]);
                upper.push(bounds[1]);
                parameter_names.push(format!("tendon[{tendon_index}].frictionloss"));
                compiled.push(CompiledTarget::TendonFrictionLoss {
                    tendon_idx: *tendon_index,
                    offset,
                });
            }
            SysidTarget::LinkMassAndCom {
                link_name,
                mass_bounds,
                com_bounds,
                scale_inertia,
            } => {
                check_bounds("LinkMassAndCom.mass", *mass_bounds, 1.0e-12)?;
                for axis in 0..3 {
                    check_bounds("LinkMassAndCom.com", com_bounds[axis], f64::NEG_INFINITY)?;
                }
                let link_idx = resolve_link(link_name)?;
                let si0 = base_model.links()[link_idx].inertia();
                let base_mass = si0.mass();
                let c0 = si0.center_of_mass();
                x0.push(base_mass.clamp(mass_bounds[0], mass_bounds[1]));
                lower.push(mass_bounds[0]);
                upper.push(mass_bounds[1]);
                parameter_names.push(format!("{link_name}.mass"));
                let com_vals = [c0.x, c0.y, c0.z];
                let axes = ["x", "y", "z"];
                for k in 0..3 {
                    x0.push(com_vals[k].clamp(com_bounds[k][0], com_bounds[k][1]));
                    lower.push(com_bounds[k][0]);
                    upper.push(com_bounds[k][1]);
                    parameter_names.push(format!("{link_name}.com_{}", axes[k]));
                }
                compiled.push(CompiledTarget::LinkMassAndCom {
                    link_idx,
                    offset,
                    base_mass,
                    scale_inertia: *scale_inertia,
                });
            }
            SysidTarget::GeomFrictionTuple { geom_name, bounds } => {
                for slot in 0..5 {
                    check_bounds("GeomFrictionTuple", bounds[slot], 0.0)?;
                }
                let geom_id = scene
                    .geom_id_by_name
                    .get(geom_name)
                    .copied()
                    .ok_or_else(|| RoboticsSysidError::UnknownGeom {
                        geom_name: geom_name.clone(),
                    })?;
                if !seen_geom_ids.insert(geom_id) {
                    return Err(RoboticsSysidError::InvalidConfig {
                        detail: format!("duplicate friction target for geom {geom_name:?}"),
                    });
                }
                let fric = scene.world.geom_friction(geom_id).ok_or_else(|| {
                    RoboticsSysidError::UnknownGeom {
                        geom_name: geom_name.clone(),
                    }
                })?;
                saved_geom_frictions.push((geom_id, fric));
                let slot_names = ["slide1", "slide2", "spin", "roll1", "roll2"];
                for slot in 0..5 {
                    x0.push(fric[slot].clamp(bounds[slot][0], bounds[slot][1]));
                    lower.push(bounds[slot][0]);
                    upper.push(bounds[slot][1]);
                    parameter_names.push(format!("geom.{geom_name}.friction_{}", slot_names[slot]));
                }
                compiled.push(CompiledTarget::GeomFrictionTuple {
                    geom_id,
                    geom_name: geom_name.clone(),
                    offset,
                });
            }
        }
    }

    // Expand all experiments (and multiple-shooting chunks) into self-contained PreparedChunks.
    // Wrap in a closure so any early error restores `base_checkpoint` fail-closed.
    let nq = scene.world.qpos().len();
    let nv = base_model.dof_count();
    let prep_res: Result<Vec<PreparedChunk>, RoboticsSysidError> = (|| {
        let mut chunks: Vec<PreparedChunk> = Vec::new();
        for (ei, exp) in experiments.iter().enumerate() {
            let sub_pairs: Vec<(RoboticsSceneCheckpoint, TimeSeries)> = match exp.chunk_size {
                None => vec![(exp.initial_state.clone(), exp.measured_ts.clone())],
                Some(cs) => {
                    let state_ts = exp.state_ts.as_ref().ok_or_else(|| {
                        RoboticsSysidError::InvalidConfig {
                            detail: format!(
                                "experiment[{ei}] sets chunk_size={cs} but state_ts is None"
                            ),
                        }
                    })?;
                    if state_ts.channels() != nq + nv {
                        return Err(RoboticsSysidError::InvalidConfig {
                            detail: format!(
                                "experiment[{ei}].state_ts has {} channels, expected nq+nv={}",
                                state_ts.channels(),
                                nq + nv
                            ),
                        });
                    }
                    let meas_chunks = exp.measured_ts.split_chunks(cs)?;
                    let mut pairs = Vec::with_capacity(meas_chunks.len());
                    let mut state_row = vec![0.0_f64; nq + nv];
                    for mc in meas_chunks {
                        let t_start = mc.start_time();
                        state_ts.interpolate_at_into(t_start, &mut state_row)?;
                        scene.restore_full(&exp.initial_state)?;
                        scene
                            .world
                            .reset_state(t_start, &state_row[..nq], &state_row[nq..])?;
                        let cp = scene.checkpoint_full();
                        pairs.push((cp, mc));
                    }
                    pairs
                }
            };

            for (chunk_cp, chunk_meas) in sub_pairs {
                let mut comp_ts = if let Some([dmin, dmax]) = delay_bounds {
                    apply_delayed_ts_window(&chunk_meas, &exp.control_ts, dmin, dmax)?
                } else {
                    chunk_meas
                };
                let t0 = chunk_cp.time_s();
                if let Some([sd_min, sd_max]) = sensor_delay_bounds {
                    let min_t = t0 + sd_max.max(0.0);
                    let max_t = comp_ts.end_time();
                    if min_t > comp_ts.start_time() {
                        comp_ts = comp_ts.slice_window(min_t, max_t)?;
                    }
                    let rollout_end = comp_ts.end_time() + (-sd_min).max(0.0);
                    if rollout_end <= t0 {
                        return Err(RoboticsSysidError::InvalidConfig {
                            detail: format!(
                                "chunk rollout_end ({rollout_end}) must exceed initial_state time ({t0})"
                            ),
                        });
                    }
                    chunks.push(PreparedChunk {
                        initial_state: chunk_cp,
                        control_ts: exp.control_ts.clone(),
                        comparison_ts: comp_ts,
                        rollout_end_s: rollout_end,
                        weight: exp.weight,
                        normalize_by_measured: exp.normalize_by_measured,
                    });
                } else {
                    let rollout_end = comp_ts.end_time();
                    if rollout_end <= t0 {
                        return Err(RoboticsSysidError::InvalidConfig {
                            detail: format!(
                                "comparison window end ({rollout_end}) must exceed initial_state time ({t0})"
                            ),
                        });
                    }
                    chunks.push(PreparedChunk {
                        initial_state: chunk_cp,
                        control_ts: exp.control_ts.clone(),
                        comparison_ts: comp_ts,
                        rollout_end_s: rollout_end,
                        weight: exp.weight,
                        normalize_by_measured: exp.normalize_by_measured,
                    });
                }
            }
        }
        Ok(chunks)
    })();
    if let Err(err) = prep_res {
        let _ = scene.restore_full(&base_checkpoint);
        return Err(err);
    }
    let chunks = prep_res?;
    scene.restore_full(&base_checkpoint)?;

    let eval_one_chunk = |worker_scene: &mut LoadedRoboticsScene,
                          chunk: &PreparedChunk,
                          cand_model: &Arc<ArticulatedModel>,
                          delay_opt: Option<f64>,
                          x: &[f64]|
     -> Result<Vec<f64>, RoboticsSysidError> {
        worker_scene.replace_model_preserving_topology(Arc::clone(&base_model))?;
        worker_scene.restore_full(&chunk.initial_state)?;
        worker_scene.replace_model_preserving_topology(Arc::clone(cand_model))?;
        apply_scene_level_params(worker_scene, &saved_drivetrains, &saved_tendons, &compiled, x)?;
        let sim_ts = rollout_from_current_state(
            worker_scene,
            &chunk.control_ts,
            delay_opt.unwrap_or(0.0),
            chunk.rollout_end_s,
            substep_dt_s,
            config.observation,
        )?;

        let n_samples = chunk.comparison_ts.len();
        let n_res = n_samples * obs_dim;
        let mut s_delays = vec![0.0_f64; obs_dim];
        let mut s_gains = vec![1.0_f64; obs_dim];
        let mut s_biases = vec![0.0_f64; obs_dim];
        let mut has_sensor_delay = false;
        for target in &compiled {
            match *target {
                CompiledTarget::SensorDelay {
                    channel_index,
                    offset,
                } => {
                    s_delays[channel_index] = x[offset];
                    has_sensor_delay = true;
                }
                CompiledTarget::SensorGain {
                    channel_index,
                    offset,
                } => {
                    s_gains[channel_index] = x[offset];
                }
                CompiledTarget::SensorBias {
                    channel_index,
                    offset,
                } => {
                    s_biases[channel_index] = x[offset];
                }
                _ => {}
            }
        }

        let mut sim_interp = vec![0.0_f64; n_res];
        if !has_sensor_delay {
            sim_ts.interpolate_into(chunk.comparison_ts.times(), &mut sim_interp)?;
        } else {
            let mut row_scratch = vec![0.0_f64; obs_dim];
            for (s, &t) in chunk.comparison_ts.times().iter().enumerate() {
                let row = s * obs_dim;
                for c in 0..obs_dim {
                    sim_ts.interpolate_at_into(t - s_delays[c], &mut row_scratch)?;
                    sim_interp[row + c] = row_scratch[c];
                }
            }
        }

        let meas = chunk.comparison_ts.data();
        let mut raw_res = vec![0.0_f64; n_res];
        for s in 0..n_samples {
            let row = s * obs_dim;
            for c in 0..obs_dim {
                let pred = s_gains[c] * sim_interp[row + c] + s_biases[c];
                raw_res[row + c] = pred - meas[row + c];
            }
        }
        if chunk.normalize_by_measured {
            let mut norm_res = vec![0.0_f64; n_res];
            normalize_residual_by_measured_into(&raw_res, &chunk.comparison_ts, &mut norm_res)?;
            raw_res = norm_res;
        }
        let w_exp = chunk.weight;
        for s in 0..n_samples {
            let row = s * obs_dim;
            for c in 0..obs_dim {
                raw_res[row + c] *= w_exp * weights[c];
            }
        }
        Ok(raw_res)
    };

    let requested_workers = config.num_workers.clamp(1, MAX_HYBRID_WORK_THREADS);
    let mut worker_scenes: Vec<Mutex<LoadedRoboticsScene>> = Vec::new();
    if requested_workers > 1 {
        let mut ok_clones = Vec::with_capacity(requested_workers);
        for _ in 0..requested_workers {
            match scene.clone_for_parallel_rollout()? {
                Some(cl) => ok_clones.push(Mutex::new(cl)),
                None => {
                    ok_clones.clear();
                    break;
                }
            }
        }
        worker_scenes = ok_clones;
    }

    let run_result = (|| -> Result<RoboticsSysidResult, RoboticsSysidError> {
        let mut inner_err: Option<RoboticsSysidError> = None;
        let mut eval_batch = |candidates: &[Vec<f64>]| -> Result<Vec<Vec<f64>>, SysidError> {
            let n_cand = candidates.len();
            let n_chunks = chunks.len();
            let mut built: Vec<(Arc<ArticulatedModel>, Option<f64>)> = Vec::with_capacity(n_cand);
            for x in candidates {
                match build_model_from_params(&base_model, &compiled, x) {
                    Ok(v) => built.push(v),
                    Err(e) => {
                        inner_err = Some(e);
                        return Err(SysidError::NonFinite {
                            field: "candidate_model",
                            index: 0,
                        });
                    }
                }
            }
            let total_jobs = n_cand * n_chunks;
            if worker_scenes.len() > 1 && total_jobs > 1 {
                let eff_workers = worker_scenes.len().min(total_jobs);
                let job_outs: Vec<Mutex<Option<Result<Vec<f64>, RoboticsSysidError>>>> =
                    (0..total_jobs).map(|_| Mutex::new(None)).collect();
                parallel_for_steal(eff_workers, total_jobs, |wid, job_idx| {
                    let ci = job_idx / n_chunks;
                    let ki = job_idx % n_chunks;
                    let (ref cand_model, delay_opt) = built[ci];
                    let res = {
                        let mut guard = worker_scenes[wid].lock().expect("worker scene mutex");
                        eval_one_chunk(
                            &mut guard,
                            &chunks[ki],
                            cand_model,
                            delay_opt,
                            &candidates[ci],
                        )
                    };
                    *job_outs[job_idx].lock().expect("job output mutex") = Some(res);
                });
                let mut all_res = Vec::with_capacity(n_cand);
                for ci in 0..n_cand {
                    let mut concat = Vec::new();
                    for ki in 0..n_chunks {
                        let slot = job_outs[ci * n_chunks + ki]
                            .lock()
                            .expect("job output mutex")
                            .take()
                            .expect("completed job");
                        match slot {
                            Ok(v) => concat.extend_from_slice(&v),
                            Err(e) => {
                                inner_err = Some(e);
                                return Err(SysidError::NonFinite {
                                    field: "parallel_rollout",
                                    index: ci * n_chunks + ki,
                                });
                            }
                        }
                    }
                    all_res.push(concat);
                }
                Ok(all_res)
            } else {
                let mut all_res = Vec::with_capacity(n_cand);
                for ci in 0..n_cand {
                    let (ref cand_model, delay_opt) = built[ci];
                    let mut concat = Vec::new();
                    for chunk in &chunks {
                        match eval_one_chunk(scene, chunk, cand_model, delay_opt, &candidates[ci]) {
                            Ok(v) => concat.extend_from_slice(&v),
                            Err(e) => {
                                inner_err = Some(e);
                                return Err(SysidError::NonFinite {
                                    field: "rollout",
                                    index: ci,
                                });
                            }
                        }
                    }
                    all_res.push(concat);
                }
                Ok(all_res)
            }
        };

        let r0 = match eval_batch(&[x0.clone()]) {
            Ok(mut v) => v.remove(0),
            Err(e) => return Err(inner_err.unwrap_or_else(|| e.into())),
        };
        let rms_residual_before = rms_norm(&r0);

        let report = match least_squares_box_batched(
            &x0,
            &lower,
            &upper,
            &config.least_squares,
            eval_batch,
        ) {
            Ok(rep) => rep,
            Err(e) => return Err(inner_err.unwrap_or_else(|| e.into())),
        };
        let rms_residual_after = rms_norm(&report.residual);
        let confidence_intervals = match config.confidence {
            Some(ci_cfg) if report.residual.len() > report.x.len() => Some(
                parameter_confidence_intervals(
                    &report.jacobian,
                    &report.residual,
                    report.x.len(),
                    &ci_cfg,
                )?,
            ),
            _ => None,
        };
        let insights = generate_sysid_insights(
            &parameter_names,
            &report.x,
            &lower,
            &upper,
            confidence_intervals.as_ref(),
        );
        let (applied_model, identified_control_delay_s) =
            build_model_from_params(&base_model, &compiled, &report.x)?;
        let mut identified_geom_friction = BTreeMap::new();
        let mut identified_geom_friction_tuples = BTreeMap::new();
        let mut identified_actuator_gains = BTreeMap::new();
        let mut identified_actuator_kvs = BTreeMap::new();
        let mut identified_sensor_delays_s = BTreeMap::new();
        let mut identified_sensor_gains = BTreeMap::new();
        let mut identified_sensor_biases = BTreeMap::new();
        for target in &compiled {
            match target {
                CompiledTarget::GeomSlidingFriction {
                    geom_name, offset, ..
                } => {
                    identified_geom_friction.insert(geom_name.clone(), report.x[*offset]);
                }
                CompiledTarget::GeomFrictionTuple {
                    geom_name, offset, ..
                } => {
                    identified_geom_friction_tuples.insert(
                        geom_name.clone(),
                        [
                            report.x[*offset],
                            report.x[*offset + 1],
                            report.x[*offset + 2],
                            report.x[*offset + 3],
                            report.x[*offset + 4],
                        ],
                    );
                }
                CompiledTarget::ActuatorGain {
                    actuator_name,
                    offset,
                    ..
                } => {
                    identified_actuator_gains.insert(actuator_name.clone(), report.x[*offset]);
                }
                CompiledTarget::ActuatorKv {
                    actuator_name,
                    offset,
                    ..
                } => {
                    identified_actuator_kvs.insert(actuator_name.clone(), report.x[*offset]);
                }
                CompiledTarget::SensorDelay {
                    channel_index,
                    offset,
                } => {
                    identified_sensor_delays_s.insert(*channel_index, report.x[*offset]);
                }
                CompiledTarget::SensorGain {
                    channel_index,
                    offset,
                } => {
                    identified_sensor_gains.insert(*channel_index, report.x[*offset]);
                }
                CompiledTarget::SensorBias {
                    channel_index,
                    offset,
                } => {
                    identified_sensor_biases.insert(*channel_index, report.x[*offset]);
                }
                _ => {}
            }
        }

        let identified_drivetrain_specs = if saved_drivetrains.is_empty() {
            BTreeMap::new()
        } else {
            build_drivetrain_specs_from_params(&saved_drivetrains, &compiled, &report.x)?
        };
        let identified_tendon_specs = if saved_tendons.is_empty() {
            BTreeMap::new()
        } else {
            build_tendon_specs_from_params(&saved_tendons, &compiled, &report.x)?
        };

        Ok(RoboticsSysidResult {
            identified_values: report.x.clone(),
            parameter_names,
            report,
            confidence_intervals,
            insights,
            rms_residual_before,
            rms_residual_after,
            applied_model,
            identified_control_delay_s,
            identified_sensor_delays_s,
            identified_sensor_gains,
            identified_sensor_biases,
            identified_geom_friction,
            identified_geom_friction_tuples,
            identified_actuator_gains,
            identified_actuator_kvs,
            identified_drivetrain_specs,
            identified_tendon_specs,
        })
    })();

    // Always restore caller's original model, geom frictions, actuator parameters,
    // tendons, drivetrain specifications, and checkpoint state before returning (success or error).
    let _ = scene.replace_model_preserving_topology(base_model);
    for &(gid, fric) in &saved_geom_frictions {
        let _ = scene.world.set_geom_friction_tuple(gid, fric);
    }
    for (&act_idx, (orig_gain, orig_kv, orig_spec)) in &saved_actuators {
        if let Some(g) = *orig_gain {
            let _ = scene.set_actuator_gain(act_idx, g);
        }
        if let Some(kv) = *orig_kv {
            let _ = scene.set_actuator_kv(act_idx, kv);
        }
        scene.actuator_specs[act_idx] = orig_spec.clone();
    }
    for (tidx, orig_spec) in saved_tendons {
        let _ = scene.set_tendon_spec(tidx, orig_spec);
    }
    for (&dt_idx, &orig_spec) in &saved_drivetrains {
        let _ = scene.set_drivetrain_spec(dt_idx, orig_spec);
    }
    let _ = scene.restore_full(&base_checkpoint);

    run_result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robotics_import::RoboticsImportOptions;
    use fs_mbd_material::RobotImportOptions;

    fn build_driven_pendulum_mjcf(damping: f64, stiffness: f64, mass: f64) -> String {
        format!(
            r#"
<mujoco model="sysid_pendulum">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="arm" pos="0 0 1.0">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="{damping}" stiffness="{stiffness}"/>
      <inertial pos="0 0 -0.35" mass="{mass}" diaginertia="0.04 0.04 0.02"/>
      <geom name="bob" type="sphere" pos="0 0 -0.35" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="drive" joint="hinge" gear="1.0"/>
  </actuator>
</mujoco>
"#
        )
    }

    #[test]
    fn sysid_recovers_damping_stiffness_and_control_delay_under_outliers() {
        // Ground truth physical parameters + 15 ms actuator latency.
        let true_damping = 0.42;
        let true_stiffness = 2.8;
        let true_delay_s = 0.015;
        let true_xml = build_driven_pendulum_mjcf(true_damping, true_stiffness, 1.5);
        let mut true_scene = LoadedRoboticsScene::from_mjcf_str(
            &true_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load true pendulum");
        let init_cp = true_scene.checkpoint_full();

        // Rich multi-frequency excitation torque over [-0.05s, 0.80s] so delay window is un-clamped.
        let mut u_times = Vec::new();
        let mut u_data = Vec::new();
        let dt_u = 0.005;
        for k in 0..=170 {
            let t = -0.05 + (k as f64) * dt_u;
            let tau = 3.5 * det::sin(2.0 * core::f64::consts::PI * 1.4 * t)
                + 1.8 * det::cos(2.0 * core::f64::consts::PI * 3.1 * t);
            u_times.push(t);
            u_data.push(tau);
        }
        let ctrl_ts = TimeSeries::from_flat(u_times, u_data, 1).expect("ctrl ts");

        let true_rollout = simulate_scene_timeseries(
            &mut true_scene,
            &init_cp,
            &ctrl_ts,
            true_delay_s,
            0.75,
            0.005,
            SysidObservation::QposAndQvel,
        )
        .expect("true rollout");

        // Subsample at 10ms intervals and corrupt two samples with gross sensor spikes.
        let mut meas_times = Vec::new();
        let mut meas_data = Vec::new();
        for (idx, &t) in true_rollout.times().iter().enumerate() {
            if idx % 2 == 0 && t >= 0.02 && t <= 0.72 {
                meas_times.push(t);
                let mut row = true_rollout.row(idx).to_vec();
                if idx == 30 {
                    row[0] += 0.8; // gross outlier
                }
                if idx == 70 {
                    row[1] -= 2.5; // gross velocity spike
                }
                meas_data.extend_from_slice(&row);
            }
        }
        let measured_ts = TimeSeries::from_flat(meas_times, meas_data, 2).expect("measured ts");

        // Perturbed initial guess model (damping off by 2.4x, stiffness off by 2.8x, delay off by 15ms).
        let guess_xml = build_driven_pendulum_mjcf(0.18, 1.0, 1.5);
        let mut guess_scene = LoadedRoboticsScene::from_mjcf_str(
            &guess_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load guess pendulum");
        let guess_cp = guess_scene.checkpoint_full();

        let targets = vec![
            SysidTarget::JointDamping {
                link_name: "arm".to_string(),
                bounds: [0.0, 5.0],
            },
            SysidTarget::JointStiffness {
                link_name: "arm".to_string(),
                bounds: [0.0, 20.0],
            },
            SysidTarget::ControlDelayS {
                initial_s: 0.0,
                bounds: [-0.01, 0.04],
            },
        ];
        let cfg = RoboticsSysidConfig {
            least_squares: LeastSquaresConfig {
                max_iters: 40,
                norm: ResidualNorm::Huber { delta: 0.02 },
                fd_mode: FiniteDiffMode::Central,
                fd_eps: 1.0e-5,
                ..LeastSquaresConfig::default()
            },
            confidence: Some(ConfidenceIntervalConfig::default()),
            observation: SysidObservation::QposAndQvel,
            channel_weights: vec![1.0, 0.25],
            substep_dt_s: Some(0.005),
            num_workers: 1,
        };

        let res = identify_robotics_scene(
            &mut guess_scene,
            &guess_cp,
            &ctrl_ts,
            &measured_ts,
            &targets,
            &cfg,
        )
        .expect("identify damping + stiffness + delay");

        // Caller's scene must remain cleanly restored to initial model and state.
        assert!((guess_scene.world.model().links()[0].joint().dynamics().damping() - 0.18).abs() < 1e-12);
        assert_eq!(guess_scene.world.time_s(), guess_cp.time_s());

        // Identified values must recover truth tightly despite gross outliers!
        let est_damping = res.identified_values[0];
        let est_stiffness = res.identified_values[1];
        let est_delay = res.identified_control_delay_s.expect("delay present");
        assert!(
            (est_damping - true_damping).abs() < 0.015,
            "damping: got {est_damping}, expected {true_damping}"
        );
        assert!(
            (est_stiffness - true_stiffness).abs() < 0.05,
            "stiffness: got {est_stiffness}, expected {true_stiffness}"
        );
        assert!(
            (est_delay - true_delay_s).abs() < 0.002,
            "control delay: got {est_delay}, expected {true_delay_s}"
        );
        // Huber cost must converge right onto the theoretical irreducible floor of the two
        // injected outliers (delta * (|0.8| - delta/2) + delta * (|0.625| - delta/2) = 0.0281),
        // and the 95th-percentile inlier residual must be tiny (< 2e-3).
        let outlier_huber_floor = 0.02 * (0.8 - 0.01) + 0.02 * (0.625 - 0.01);
        assert!(
            res.report.cost < outlier_huber_floor + 1.0e-3,
            "Huber cost {} must converge to theoretical outlier floor {outlier_huber_floor} (from {})",
            res.report.cost,
            res.report.initial_cost
        );
        let mut abs_res: Vec<f64> = res.report.residual.iter().map(|r| r.abs()).collect();
        abs_res.sort_by(|a, b| a.total_cmp(b));
        let p95_inlier = abs_res[(abs_res.len() * 95) / 100];
        assert!(
            p95_inlier < 2.0e-3,
            "95th-percentile inlier residual must be tiny despite outliers, got {p95_inlier}"
        );
        let ci = res.confidence_intervals.expect("CI report");
        assert_eq!(ci.identifiable, vec![true, true, true]);
    }

    #[test]
    fn sysid_recovers_link_mass_and_rucker_wensing_pseudo_inertia() {
        let true_mass = 2.4;
        let true_xml = build_driven_pendulum_mjcf(0.25, 1.2, true_mass);
        let mut true_scene = LoadedRoboticsScene::from_mjcf_str(
            &true_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load true mass pendulum");
        let init_cp = true_scene.checkpoint_full();

        let mut u_times = Vec::new();
        let mut u_data = Vec::new();
        for k in 0..=120 {
            let t = (k as f64) * 0.005;
            u_times.push(t);
            u_data.push(4.5 * det::sin(2.0 * core::f64::consts::PI * 1.2 * t) + 1.5);
        }
        let ctrl_ts = TimeSeries::from_flat(u_times, u_data, 1).expect("ctrl ts");
        let measured_ts = simulate_scene_timeseries(
            &mut true_scene,
            &init_cp,
            &ctrl_ts,
            0.0,
            0.60,
            0.005,
            SysidObservation::Qpos,
        )
        .expect("true mass rollout");

        // Wrong initial mass (1.3 kg vs true 2.4 kg).
        let guess_xml = build_driven_pendulum_mjcf(0.25, 1.2, 1.3);
        let mut guess_scene = LoadedRoboticsScene::from_mjcf_str(
            &guess_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load guess mass pendulum");
        let guess_cp = guess_scene.checkpoint_full();

        let mass_res = identify_robotics_scene(
            &mut guess_scene,
            &guess_cp,
            &ctrl_ts,
            &measured_ts,
            &[SysidTarget::LinkMass {
                link_name: "arm".to_string(),
                bounds: [0.3, 8.0],
                scale_inertia: false,
            }],
            &RoboticsSysidConfig::default(),
        )
        .expect("identify link mass");
        let est_mass = mass_res.identified_values[0];
        assert!(
            (est_mass - true_mass).abs() < 1.0e-3,
            "mass recovery: got {est_mass}, expected {true_mass}"
        );
        assert!(
            mass_res.rms_residual_after < 1.0e-5,
            "noiseless mass residual should vanish, got {}",
            mass_res.rms_residual_after
        );

        // Also exercise full 10-D Rucker-Wensing LogCholeskyInertia parameterization:
        // every iterate remains strictly physically realizable and slashes rollout residual.
        let pseudo_res = identify_robotics_scene(
            &mut guess_scene,
            &guess_cp,
            &ctrl_ts,
            &measured_ts,
            &[SysidTarget::LinkPseudoInertia {
                link_name: "arm".to_string(),
                bounds: PseudoInertiaBoundsSpec::default(),
            }],
            &RoboticsSysidConfig {
                least_squares: LeastSquaresConfig {
                    max_iters: 25,
                    fd_mode: FiniteDiffMode::OneSided,
                    ..LeastSquaresConfig::default()
                },
                ..RoboticsSysidConfig::default()
            },
        )
        .expect("identify pseudo-inertia");
        assert_eq!(pseudo_res.identified_values.len(), 10);
        assert!(
            pseudo_res.rms_residual_after < 0.02 * pseudo_res.rms_residual_before,
            "LogCholeskyInertia should shrink residual >50x ({} -> {})",
            pseudo_res.rms_residual_before,
            pseudo_res.rms_residual_after
        );
        // On a 1-axis Y-hinge, off-axis inertia components lie in the J^T J nullspace,
        // which parameter_confidence_intervals must explicitly detect (nullspace_dim > 0).
        let pseudo_ci = pseudo_res.confidence_intervals.expect("pseudo-inertia CI");
        assert!(
            pseudo_ci.nullspace_dim > 0,
            "1-DOF hinge must exhibit unidentifiable off-axis inertia nullspace"
        );
        // Returned model installs cleanly into RoboticsWorld and satisfies physical inertia validation.
        let identified_inertia = pseudo_res.applied_model.links()[0].inertia();
        assert!(identified_inertia.mass() > 0.0);
        guess_scene
            .replace_model_preserving_topology(pseudo_res.applied_model)
            .expect("install identified model");

        // Closed-loop mj_copyBack export -> fresh reload reproduces identified 10-DoF inertia & rollout!
        let exported_xml = guess_scene
            .export_mjcf_str(false)
            .expect("export identified MJCF");
        let mut reloaded_scene = LoadedRoboticsScene::from_mjcf_str(
            &exported_xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported SysID MJCF");
        let reloaded_inertia = reloaded_scene.world.model().links()[0].inertia();
        assert!((reloaded_inertia.mass() - identified_inertia.mass()).abs() < 1.0e-11);
        for k in 0..9 {
            assert!(
                (reloaded_inertia.inertia_com().m[k] - identified_inertia.inertia_com().m[k]).abs()
                    < 1.0e-11,
                "reloaded 10-DoF inertia_com[{k}] mismatch"
            );
        }
        let cp_after = guess_scene.checkpoint_full();
        let cp_reloaded = reloaded_scene.checkpoint_full();
        let ts_a = simulate_scene_timeseries(
            &mut guess_scene,
            &cp_after,
            &ctrl_ts,
            0.0,
            0.25,
            0.002,
            SysidObservation::Qpos,
        )
        .expect("rollout installed");
        let ts_b = simulate_scene_timeseries(
            &mut reloaded_scene,
            &cp_reloaded,
            &ctrl_ts,
            0.0,
            0.25,
            0.002,
            SysidObservation::Qpos,
        )
        .expect("rollout reloaded");
        assert_eq!(ts_a.len(), ts_b.len());
        for i in 0..ts_a.len() {
            assert!(
                (ts_a.row(i)[0] - ts_b.row(i)[0]).abs() < 1.0e-10,
                "SysID->MJCF reload rollout mismatch at sample {i}"
            );
        }
    }

    #[test]
    fn sysid_recovers_geom_sliding_friction_from_sliding_box_trajectory() {
        let make_box_xml = |box_mu: f64| -> String {
            format!(
                r#"
<mujoco model="sysid_sliding_box">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.05 0.005 0.0001"/>
    <body name="slider" pos="0 0 0.05">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.002 0.002 0.002"/>
      <geom name="box_geom" type="box" size="0.05 0.05 0.05" friction="{box_mu} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"#
            )
        };

        let true_mu = 0.35;
        let guess_mu = 0.78;
        let mut true_scene = LoadedRoboticsScene::from_mjcf_str(
            &make_box_xml(true_mu),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load true sliding box");
        let mut guess_scene = LoadedRoboticsScene::from_mjcf_str(
            &make_box_xml(guess_mu),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load guess sliding box");

        // Launch box horizontally at 2.5 m/s so Coulomb friction decelerates it continuously
        // across the measurement window without stopping early.
        let q0 = true_scene.world.qpos().to_vec();
        let mut v0 = true_scene.world.qvel().to_vec();
        v0[0] = 2.5;
        true_scene.world.reset_state(0.0, &q0, &v0).expect("set true v0");
        guess_scene.world.reset_state(0.0, &q0, &v0).expect("set guess v0");
        let true_cp = true_scene.checkpoint_full();
        let guess_cp = guess_scene.checkpoint_full();

        let ctrl_ts = TimeSeries::from_flat(vec![0.0, 0.5], vec![0.0, 0.0], 1).expect("dummy ctrl");
        let measured_ts = simulate_scene_timeseries(
            &mut true_scene,
            &true_cp,
            &ctrl_ts,
            0.0,
            0.35,
            0.005,
            SysidObservation::Qpos,
        )
        .expect("rollout true sliding box");

        let res = identify_robotics_scene(
            &mut guess_scene,
            &guess_cp,
            &ctrl_ts,
            &measured_ts,
            &[SysidTarget::GeomSlidingFriction {
                geom_name: "box_geom".to_string(),
                bounds: [0.08, 0.95],
            }],
            &RoboticsSysidConfig {
                least_squares: LeastSquaresConfig {
                    max_iters: 25,
                    fd_mode: FiniteDiffMode::Central,
                    ..LeastSquaresConfig::default()
                },
                ..RoboticsSysidConfig::default()
            },
        )
        .expect("identify geom sliding friction");

        let est_mu = res.identified_geom_friction["box_geom"];
        assert!(
            (est_mu - true_mu).abs() < 2.0e-3,
            "expected mu={true_mu}, identified {est_mu}"
        );
        assert!(
            res.rms_residual_after < 1.0e-4,
            "expected tiny residual after friction sysid, got {} -> {}",
            res.rms_residual_before,
            res.rms_residual_after
        );
        // Verify fail-closed rollback preserved caller's original guess friction.
        let box_gid = guess_scene.geom_id_by_name["box_geom"];
        assert!(
            (guess_scene.world.geom_friction(box_gid).unwrap()[0] - guess_mu).abs() < 1.0e-12,
            "identify_robotics_scene must restore original geom friction before returning"
        );

        // Apply identified friction + verify MJCF copyback export -> reload reproduces mu!
        res.apply_to(&mut guess_scene).expect("apply_to scene");
        assert!(
            (guess_scene.world.geom_friction(box_gid).unwrap()[0] - est_mu).abs() < 1.0e-12
        );
        let exported = guess_scene.export_mjcf_str(false).expect("export mjcf");
        let reloaded = LoadedRoboticsScene::from_mjcf_str(
            &exported,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported friction mjcf");
        let reloaded_gid = reloaded.geom_id_by_name["box_geom"];
        assert!(
            (reloaded.world.geom_friction(reloaded_gid).unwrap()[0] - est_mu).abs() < 1.0e-9,
            "MJCF copyback export must preserve identified geom sliding friction"
        );
    }

    #[test]
    fn sysid_recovers_position_servo_kp_and_kv_with_mjcf_roundtrip() {
        let make_servo_xml = |kp: f64, kv: f64| -> String {
            format!(
                r#"
<mujoco model="sysid_position_servo">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="arm" pos="0 0 1.0">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.05"/>
      <inertial pos="0 0 -0.35" mass="1.5" diaginertia="0.04 0.04 0.02"/>
      <geom name="bob" type="sphere" pos="0 0 -0.35" size="0.05"/>
    </body>
  </worldbody>
  <actuator>
    <position name="servo" joint="hinge" kp="{kp}" kv="{kv}"/>
  </actuator>
</mujoco>
"#
            )
        };

        let true_kp = 32.0;
        let true_kv = 2.4;
        let guess_kp = 12.0;
        let guess_kv = 0.6;
        let mut true_scene = LoadedRoboticsScene::from_mjcf_str(
            &make_servo_xml(true_kp, true_kv),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load true servo");
        let mut guess_scene = LoadedRoboticsScene::from_mjcf_str(
            &make_servo_xml(guess_kp, guess_kv),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("load guess servo");
        let true_cp = true_scene.checkpoint_full();
        let guess_cp = guess_scene.checkpoint_full();

        let ctrl_times: Vec<f64> = (0..=160).map(|k| (k as f64) * 0.005).collect();
        let ctrl_data: Vec<f64> = ctrl_times
            .iter()
            .map(|&t| 0.7 * det::sin(4.5 * t) + 0.35 * det::cos(11.0 * t))
            .collect();
        let ctrl_ts = TimeSeries::from_flat(ctrl_times, ctrl_data, 1).expect("ctrl ts");

        let measured_ts = simulate_scene_timeseries(
            &mut true_scene,
            &true_cp,
            &ctrl_ts,
            0.0,
            0.70,
            0.005,
            SysidObservation::QposAndQvel,
        )
        .expect("rollout true servo");

        let res = identify_robotics_scene(
            &mut guess_scene,
            &guess_cp,
            &ctrl_ts,
            &measured_ts,
            &[
                SysidTarget::ActuatorGain {
                    actuator_name: "servo".to_string(),
                    bounds: [1.0, 100.0],
                },
                SysidTarget::ActuatorKv {
                    actuator_name: "servo".to_string(),
                    bounds: [0.0, 20.0],
                },
            ],
            &RoboticsSysidConfig {
                observation: SysidObservation::QposAndQvel,
                least_squares: LeastSquaresConfig {
                    max_iters: 30,
                    fd_mode: FiniteDiffMode::Central,
                    ..LeastSquaresConfig::default()
                },
                ..RoboticsSysidConfig::default()
            },
        )
        .expect("identify servo kp and kv");

        let est_kp = res.identified_actuator_gains["servo"];
        let est_kv = res.identified_actuator_kvs["servo"];
        assert!(
            (est_kp - true_kp).abs() < 1.0e-2,
            "expected kp={true_kp}, identified {est_kp}"
        );
        assert!(
            (est_kv - true_kv).abs() < 1.0e-2,
            "expected kv={true_kv}, identified {est_kv}"
        );
        assert!(res.rms_residual_after < 1.0e-4);
        // Fail-closed rollback check.
        assert!((guess_scene.actuator_gain(0).unwrap() - guess_kp).abs() < 1.0e-12);
        assert!((guess_scene.actuator_kv(0).unwrap() - guess_kv).abs() < 1.0e-12);

        // Apply + MJCF copyback export -> reload roundtrip!
        res.apply_to(&mut guess_scene).expect("apply servo sysid");
        assert!((guess_scene.actuator_gain(0).unwrap() - est_kp).abs() < 1.0e-12);
        assert!((guess_scene.actuator_kv(0).unwrap() - est_kv).abs() < 1.0e-12);
        let exported = guess_scene.export_mjcf_str(false).expect("export servo mjcf");
        let reloaded = LoadedRoboticsScene::from_mjcf_str(
            &exported,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("reload exported servo mjcf");
        assert!((reloaded.actuator_gain(0).unwrap() - est_kp).abs() < 1.0e-9);
        assert!((reloaded.actuator_kv(0).unwrap() - est_kv).abs() < 1.0e-9);
    }

    #[test]
    fn sysid_recovers_harmonic_drive_stiffness_and_friction_scale() {
        use fs_control::drivetrain::DrivetrainCommand;

        // Single-link humanoid shoulder with a realistic Optimus harmonic drive holding a
        // motor-encoder PD setpoint while an external torque chirp excites BOTH flexspline
        // compliance and nonlinear motor/grease/Dahl friction simultaneously.
        let xml = r#"<mujoco model="harmonic_sysid">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="arm" pos="0 0 1.0">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.035" mass="2.2"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="ext_chirp" joint="shoulder" gear="1"/>
  </actuator>
</mujoco>"#;

        let base_spec = DrivetrainSpec::optimus_rotary_shoulder_class();
        let true_stiff_scale = 0.65;
        let true_fric_scale = 1.80;
        let true_spec = base_spec
            .with_scaled_friction(true_fric_scale)
            .unwrap()
            .with_scaled_stiffness(true_stiff_scale)
            .unwrap();

        let hold_cmd = DrivetrainCommand::MotorEncoderPd {
            target_q: 0.25,
            target_qd: 0.0,
            kp_joint: 240.0,
            kd_joint: 16.0,
            ff_torque: 0.0,
        };

        let mut true_scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("true scene");
        let dt_id = true_scene
            .add_joint_drivetrain_by_name("shoulder", true_spec)
            .expect("attach true harmonic");
        true_scene
            .set_drivetrain_command(dt_id, hold_cmd)
            .expect("set true cmd");
        let true_cp = true_scene.checkpoint_full();

        let mut guess_scene = LoadedRoboticsScene::from_mjcf_str(
            xml,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("guess scene");
        let g_id = guess_scene
            .add_joint_drivetrain_by_name("shoulder", base_spec)
            .expect("attach guess harmonic");
        guess_scene
            .set_drivetrain_command(g_id, hold_cmd)
            .expect("set guess cmd");
        let guess_cp = guess_scene.checkpoint_full();

        let ctrl_times: Vec<f64> = (0..=100).map(|k| (k as f64) * 0.004).collect();
        let ctrl_data: Vec<f64> = ctrl_times
            .iter()
            .map(|&t| 32.0 * det::sin(10.0 * t) + 22.0 * det::cos(27.0 * t))
            .collect();
        let ctrl_ts = TimeSeries::from_flat(ctrl_times, ctrl_data, 1).expect("ctrl ts");

        let measured_ts = simulate_scene_timeseries(
            &mut true_scene,
            &true_cp,
            &ctrl_ts,
            0.0,
            0.36,
            0.004,
            SysidObservation::QposAndQvel,
        )
        .expect("rollout true harmonic");

        let res = identify_robotics_scene(
            &mut guess_scene,
            &guess_cp,
            &ctrl_ts,
            &measured_ts,
            &[
                SysidTarget::DrivetrainFrictionScale {
                    drivetrain_index: g_id,
                    bounds: [0.2, 4.0],
                },
                SysidTarget::DrivetrainStiffnessScale {
                    drivetrain_index: g_id,
                    bounds: [0.2, 3.0],
                },
            ],
            &RoboticsSysidConfig {
                observation: SysidObservation::QposAndQvel,
                least_squares: LeastSquaresConfig {
                    max_iters: 25,
                    fd_mode: FiniteDiffMode::Central,
                    ..LeastSquaresConfig::default()
                },
                ..RoboticsSysidConfig::default()
            },
        )
        .expect("identify harmonic friction and stiffness scales");

        let est_fric = res.identified_values[0];
        let est_stiff = res.identified_values[1];
        assert!(
            (est_fric - true_fric_scale).abs() < 0.04,
            "expected friction_scale={true_fric_scale}, identified {est_fric} (rms {} -> {})",
            res.rms_residual_before,
            res.rms_residual_after
        );
        assert!(
            (est_stiff - true_stiff_scale).abs() < 0.02,
            "expected stiffness_scale={true_stiff_scale}, identified {est_stiff} (rms {} -> {})",
            res.rms_residual_before,
            res.rms_residual_after
        );
        assert!(res.rms_residual_after < res.rms_residual_before * 1.0e-2);

        // Fail-closed rollback check: caller's nominal drivetrain spec must be untouched.
        assert_eq!(*guess_scene.drivetrain_spec(g_id).unwrap(), base_spec);

        // Apply identified DrivetrainSpec cleanly!
        res.apply_to(&mut guess_scene)
            .expect("apply identified drivetrain spec");
        assert_eq!(
            *guess_scene.drivetrain_spec(g_id).unwrap(),
            res.identified_drivetrain_specs[&g_id]
        );
    }

    #[test]
    fn s1_unstable_inverted_pendulum_multiple_shooting_and_parallel_0_ulp_parity() {
        let make_xml = |mass: f64, damp: f64, stiff: f64| {
            format!(
                r#"
                <mujoco model="s1_inv_pendulum">
                  <compiler angle="radian"/>
                  <option timestep="0.01" gravity="0 0 -9.81"/>
                  <worldbody>
                    <body name="pole" pos="0 0 0">
                      <joint name="hinge" type="hinge" axis="0 1 0" damping="{damp}" stiffness="{stiff}"/>
                      <inertial pos="0 0 0.5" mass="{mass}" diaginertia="0.05 0.05 0.01"/>
                      <geom type="capsule" fromto="0 0 0 0 0 1.0" size="0.03"/>
                    </body>
                  </worldbody>
                  <actuator>
                    <motor name="u" joint="hinge" gear="1.0"/>
                  </actuator>
                </mujoco>
                "#
            )
        };
        let true_mass = 1.65_f64;
        let true_damp = 0.28_f64;
        let true_stiff = 0.45_f64;
        let mut true_scene = LoadedRoboticsScene::from_mjcf_str(
            &make_xml(true_mass, true_damp, true_stiff),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("true scene");
        true_scene
            .world
            .reset_state(0.0, &[0.06], &[0.12])
            .expect("seed upright tilt");
        let true_cp = true_scene.checkpoint_full();

        let n_steps = 100usize;
        let dt = 0.01_f64;
        let ctrl_times: Vec<f64> = (0..=n_steps + 2).map(|k| k as f64 * dt).collect();
        let ctrl_rows: Vec<[f64; 1]> = ctrl_times
            .iter()
            .map(|&t| [1.8 * (4.2 * t).sin() - 0.9 * (7.5 * t).cos()])
            .collect();
        let ctrl_ts = TimeSeries::from_rows(ctrl_times, &ctrl_rows).unwrap();

        let state_ts = simulate_scene_timeseries(
            &mut true_scene,
            &true_cp,
            &ctrl_ts,
            0.0,
            (n_steps as f64) * dt,
            dt,
            SysidObservation::QposAndQvel,
        )
        .expect("true rollout");

        let mut guess_scene = LoadedRoboticsScene::from_mjcf_str(
            &make_xml(0.95, 0.05, 0.10),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("guess scene");
        guess_scene
            .world
            .reset_state(0.0, &[0.06], &[0.12])
            .expect("seed guess");
        let guess_cp = guess_scene.checkpoint_full();

        let exp = SysidExperiment::multiple_shooting(
            guess_cp,
            ctrl_ts,
            state_ts.clone(),
            state_ts,
            25,
        );
        let targets = [
            SysidTarget::LinkMass {
                link_name: "pole".to_string(),
                bounds: [0.3, 4.0],
                scale_inertia: false,
            },
            SysidTarget::JointDamping {
                link_name: "pole".to_string(),
                bounds: [0.0, 2.0],
            },
            SysidTarget::JointStiffness {
                link_name: "pole".to_string(),
                bounds: [0.0, 3.0],
            },
        ];

        let mut run_with_workers = |workers: usize| {
            identify_robotics_scene_multi(
                &mut guess_scene,
                std::slice::from_ref(&exp),
                &targets,
                &RoboticsSysidConfig {
                    observation: SysidObservation::QposAndQvel,
                    num_workers: workers,
                    least_squares: LeastSquaresConfig {
                        max_iters: 30,
                        fd_mode: FiniteDiffMode::Central,
                        grad_tol: 1.0e-10,
                        step_tol: 1.0e-11,
                        cost_tol: 1.0e-14,
                        record_trace: true,
                        ..LeastSquaresConfig::default()
                    },
                    ..RoboticsSysidConfig::default()
                },
            )
            .expect("multiple-shooting sysid")
        };

        let r1 = run_with_workers(1);
        let r4 = run_with_workers(4);
        let r8 = run_with_workers(8);

        assert!(
            (r1.identified_values[0] - true_mass).abs() < 1.0e-4,
            "mass {} vs {true_mass}",
            r1.identified_values[0]
        );
        assert!(
            (r1.identified_values[1] - true_damp).abs() < 1.0e-4,
            "damp {} vs {true_damp}",
            r1.identified_values[1]
        );
        assert!(
            (r1.identified_values[2] - true_stiff).abs() < 1.0e-4,
            "stiff {} vs {true_stiff}",
            r1.identified_values[2]
        );
        assert_eq!(r1.identified_values, r4.identified_values);
        assert_eq!(r1.identified_values, r8.identified_values);
        assert_eq!(r1.report.residual, r4.report.residual);
        assert_eq!(r1.report.residual, r8.report.residual);
        assert!(r1.confidence_intervals.as_ref().unwrap().condition_number.is_finite());
        assert!(!r1.insights.is_empty());
    }

    #[test]
    fn s1_new_targets_sensor_gain_bias_delay_tendon_and_mass_com() {
        let make_xml = |tendon_k: f64, tendon_b: f64, com_z: f64| {
            format!(
                r#"
                <mujoco model="s1_tendon_sensor">
                  <compiler angle="radian"/>
                  <option timestep="0.005" gravity="0 0 -9.81"/>
                  <worldbody>
                    <body name="arm" pos="0 0 0">
                      <joint name="j0" type="hinge" axis="0 1 0" damping="0.05"/>
                      <inertial pos="0 0 {com_z}" mass="1.5" diaginertia="0.04 0.04 0.02"/>
                      <geom name="arm_geom" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.025"/>
                    </body>
                  </worldbody>
                  <tendon>
                    <fixed name="t0" stiffness="{tendon_k}" damping="{tendon_b}">
                      <joint joint="j0" coef="1.0"/>
                    </fixed>
                  </tendon>
                  <actuator>
                    <motor name="m0" joint="j0" gear="1.0"/>
                  </actuator>
                </mujoco>
                "#
            )
        };
        let true_tk = 12.5_f64;
        let true_tb = 0.65_f64;
        let true_com_z = -0.32_f64;
        let true_gain = 1.15_f64;
        let true_bias = -0.08_f64;
        let true_sdelay = 0.015_f64;

        let mut true_scene = LoadedRoboticsScene::from_mjcf_str(
            &make_xml(true_tk, true_tb, true_com_z),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("true tendon scene");
        true_scene
            .world
            .reset_state(0.0, &[0.35], &[0.0])
            .expect("seed");
        let true_cp = true_scene.checkpoint_full();
        let ctrl_times: Vec<f64> = (0..=140).map(|k| k as f64 * 0.005).collect();
        let ctrl_rows: Vec<[f64; 1]> = ctrl_times
            .iter()
            .map(|&t| [2.5 * (5.0 * t).sin()])
            .collect();
        let ctrl_ts = TimeSeries::from_rows(ctrl_times, &ctrl_rows).unwrap();
        let sim_true = simulate_scene_timeseries(
            &mut true_scene,
            &true_cp,
            &ctrl_ts,
            0.0,
            0.65,
            0.005,
            SysidObservation::Qpos,
        )
        .unwrap();
        let meas_times: Vec<f64> = (10..=120).map(|k| k as f64 * 0.005).collect();
        let mut meas_data = Vec::with_capacity(meas_times.len());
        let mut s_row = [0.0_f64; 1];
        for &t in &meas_times {
            sim_true.interpolate_at_into(t - true_sdelay, &mut s_row).unwrap();
            meas_data.push(true_gain * s_row[0] + true_bias);
        }
        let meas_ts = TimeSeries::from_flat(meas_times, meas_data, 1).unwrap();

        let mut guess_scene = LoadedRoboticsScene::from_mjcf_str(
            &make_xml(7.0, 0.2, -0.22),
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("guess tendon scene");
        guess_scene
            .world
            .reset_state(0.0, &[0.35], &[0.0])
            .expect("seed guess");
        let guess_cp = guess_scene.checkpoint_full();

        let res = identify_robotics_scene(
            &mut guess_scene,
            &guess_cp,
            &ctrl_ts,
            &meas_ts,
            &[
                SysidTarget::TendonStiffness {
                    tendon_index: 0,
                    bounds: [1.0, 30.0],
                },
                SysidTarget::TendonDamping {
                    tendon_index: 0,
                    bounds: [0.0, 5.0],
                },
                SysidTarget::LinkMassAndCom {
                    link_name: "arm".to_string(),
                    mass_bounds: [1.5, 1.5],
                    com_bounds: [[0.0, 0.0], [0.0, 0.0], [-0.5, -0.05]],
                    scale_inertia: false,
                },
                SysidTarget::SensorDelay {
                    channel_index: 0,
                    initial_s: 0.0,
                    bounds: [-0.03, 0.03],
                },
                SysidTarget::SensorGain {
                    channel_index: 0,
                    initial: 1.0,
                    bounds: [0.5, 2.0],
                },
                SysidTarget::SensorBias {
                    channel_index: 0,
                    initial: 0.0,
                    bounds: [-0.5, 0.5],
                },
            ],
            &RoboticsSysidConfig {
                observation: SysidObservation::Qpos,
                num_workers: 4,
                least_squares: LeastSquaresConfig {
                    max_iters: 40,
                    fd_mode: FiniteDiffMode::Central,
                    ..LeastSquaresConfig::default()
                },
                ..RoboticsSysidConfig::default()
            },
        )
        .expect("identify tendon + com + sensor params");

        assert!((res.identified_values[0] - true_tk).abs() < 1.0e-2, "tk={}", res.identified_values[0]);
        assert!((res.identified_values[1] - true_tb).abs() < 1.0e-2, "tb={}", res.identified_values[1]);
        assert!((res.identified_values[5] - true_com_z).abs() < 5.0e-3, "com_z={}", res.identified_values[5]);
        assert!((res.identified_sensor_delays_s[&0] - true_sdelay).abs() < 2.0e-3);
        assert!((res.identified_sensor_gains[&0] - true_gain).abs() < 1.0e-2);
        assert!((res.identified_sensor_biases[&0] - true_bias).abs() < 1.0e-2);

        res.apply_to(&mut guess_scene).expect("apply tendon + model");
        assert_eq!(guess_scene.tendon_spec(0).unwrap(), &res.identified_tendon_specs[&0]);
    }
}
