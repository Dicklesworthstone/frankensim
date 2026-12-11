//! Persistent worker-pool vectorized RL rollout executor over
//! [`LoadedRoboticsScene`] environments (`MJCF` / `URDF` / `.mjz`,
//! `feature = "robotics-import"`).
//!
//! Parses and lowers the robot model (including `.mjz` archive unpacking,
//! `<include>` expansion, STL/OBJ/PLY decoding, and `ConvexHull` compilation)
//! **once**, shares immutable `Arc` mesh/hull/model assets across all `env_count`
//! environments, and executes parallel rollouts with a persistent hybrid
//! spin-before-park worker pool (`0`-ULP bit-exact across `1` vs `N` workers).
//!
//! Faulting environments (e.g., `NaN` action or solver refusal) are quarantined
//! independently without stalling healthy peer environments, and recover cleanly
//! via [`LoadedRoboticsSceneBatch::reset_subset_to_neutral`],
//! [`LoadedRoboticsSceneBatch::reset_subset_to_keyframe`],
//! [`LoadedRoboticsSceneBatch::reset_to_neutral_all`],
//! [`LoadedRoboticsSceneBatch::reset_to_keyframe_all`],
//! [`LoadedRoboticsSceneBatch::restore_full_all`], or
//! [`LoadedRoboticsSceneBatch::replace_scene`].

#![forbid(unsafe_code)]

use core::ops::Range;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use fs_control::drivetrain::{
    DrivetrainCommand, DrivetrainSpec, DrivetrainState, DrivetrainStepReceipt, SharedDcBusReceipt,
    SharedDcBusSpec, SharedDcBusState,
};
use fs_control::sim_control::OuControlNoise;
use fs_ga::Se3;
use fs_io::mjcf::MjcfParseOptions;
use fs_io::urdf::UrdfParseOptions;
use fs_mbd::articulated::fluid::FluidMedium;
use fs_mbd_material::robot_import::{ImportedRobotModel, RobotImportOptions, import_urdf_str};
use fs_scenario::sensor::SensorSamplingSpec;

use crate::robotics_import::{
    CameraFrame, CameraOutputMask, LoadedRoboticsScene, RoboticsImportError, RoboticsImportOptions,
    RoboticsSceneCheckpoint, StereoCameraPair, ZipReadLimits, parse_and_lower_mjcf_with_assets,
    parse_and_lower_mjz,
};
use crate::robotics_sensors::RoboticsSensorBank;
use crate::robotics_world::{
    GeomSurfaceVelocity, InverseDynamicsJacobians, InverseFdConfig, SetConstGroupMask,
    SpatialJacobian, TransitionFdConfig, TransitionLinearization, WorldFwdInvAudit,
    WorldParitySnapshot, WorldShape, WorldStepReport,
};
use crate::robotics_world_batch::{BatchPoolStats, DEFAULT_SPIN_BEFORE_PARK_US};

const SPIN_CHECK_STRIDE: u32 = 32;
const QUARANTINED_MSG: &str = "environment is quarantined after prior step failure";
const PANIC_MSG: &str = "worker panicked while stepping LoadedRoboticsScene";

/// Backing storage strategy for parallel robotics scene batches (MuJoCo `mjBatch`, `O3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BatchStorageMode {
    /// Owns one persistent [`LoadedRoboticsScene`] per environment (`O(nsim)` memory);
    /// supports sleeping islands, stateful actuators, mocap bodies, per-env domain
    /// randomization, and split `step1`/`step2` continuation.
    Persistent,
    /// Owns only `<= 8` thread-local scratch [`LoadedRoboticsScene`] instances (`O(nthread)`
    /// memory) plus contiguous flat `(nsim, state_dim)` state storage; fails closed if
    /// sleeping, stateful actuators, or mocap bodies are enabled.
    ThreadScratch,
}

/// Per-environment execution status returned by flat multi-step rollout APIs
/// (`rollout_flat_into`), latching divergence or error frames without halting
/// healthy sibling environments.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RolloutEnvStatus {
    /// Number of healthy steps completed (`0..=n_steps`).
    pub completed_steps: usize,
    /// Zero-based step index at which this environment failed or produced a non-finite
    /// state, if any (`None` when all `n_steps` completed cleanly).
    pub diverged_at_step: Option<usize>,
    /// Diagnostic error text recorded at `diverged_at_step`, if any.
    pub error: Option<String>,
}

/// Per-environment physical domain randomization overrides applied atomically
/// to a single [`LoadedRoboticsScene`] (or [`crate::robotics_flex::LoadedFlexRoboticsScene`]).
///
/// Any omitted (`None` / empty) field leaves the target environment's existing
/// parameter untouched. On any unknown geom/actuator name or non-finite/out-of-range
/// value, [`Self::apply_to_scene`] rolls back atomically so zero partial state leaks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DomainRandomizationSpec {
    /// Optional replacement world gravity `[gx, gy, gz]` `[m/s^2]`.
    pub gravity_world: Option<[f64; 3]>,
    /// Optional replacement ambient aerodynamic/hydrodynamic [`FluidMedium`].
    pub fluid_medium: Option<FluidMedium>,
    /// Named geom sliding Coulomb friction overrides `(geom_name, mu >= 0)`.
    pub geom_sliding_frictions: Vec<(String, f64)>,
    /// Named geom full 5-tuple friction overrides `(geom_name, [slide1, slide2, spin, roll1, roll2])`.
    pub geom_friction_tuples: Vec<(String, [f64; 5])>,
    /// Named geom translated-cone adhesion pull overrides `(geom_name, adhesion_n >= 0)` `[N]`.
    pub geom_adhesions: Vec<(String, f64)>,
    /// Named geom moving-surface velocity overrides `(geom_name, GeomSurfaceVelocity)`.
    pub geom_surface_velocities: Vec<(String, GeomSurfaceVelocity)>,
    /// Named actuator primary gain overrides `(actuator_name, gain)`.
    pub actuator_gains: Vec<(String, f64)>,
    /// Named actuator velocity damping overrides `(actuator_name, kv >= 0)`.
    pub actuator_kvs: Vec<(String, f64)>,
    /// Named `<flexcomp>` deformable Coulomb friction overrides `(flex_name, mu >= 0)`.
    ///
    /// Applied on [`crate::robotics_flex::LoadedFlexRoboticsScene`]; refused fail-closed on
    /// rigid-only [`Self::apply_to_scene`].
    pub flex_frictions: Vec<(String, f64)>,
    /// Attached joint drivetrain full specification overrides `(drivetrain_idx, spec)`.
    pub drivetrain_specs: Vec<(usize, DrivetrainSpec)>,
    /// Attached joint drivetrain DC bus voltage overrides `(drivetrain_idx, v_bus > 0)` `[V]`
    /// (models battery state-of-charge sag across parallel RL environments).
    pub drivetrain_bus_voltages: Vec<(usize, f64)>,
    /// Attached joint drivetrain friction scale multipliers `(drivetrain_idx, scale >= 0)`
    /// scaling motor Coulomb/static/viscous/iron/eddy drag & Dahl hysteresis torque.
    pub drivetrain_friction_scales: Vec<(usize, f64)>,
    /// Attached joint drivetrain compliance stiffness multipliers `(drivetrain_idx, scale > 0)`
    /// scaling flexspline/tooth/screw/tendon spring stiffnesses.
    pub drivetrain_stiffness_scales: Vec<(usize, f64)>,
    /// Optional starting state-of-charge override (`soc_fraction` in `[0, 1]`) for an attached
    /// shared battery pack / regenerative DC bus (`SharedDcBusSpec`).
    pub shared_dc_bus_soc: Option<f64>,
    /// Named body mass scale multipliers `(body_name, scale > 0)` (triggers `FIXED | KIN0 | INERT0`).
    pub body_mass_scales: Vec<(String, f64)>,
    /// Named body CoM inertia tensor scale multipliers `(body_name, scale > 0)`
    /// (triggers `FIXED | KIN0 | INERT0`).
    pub body_inertia_scales: Vec<(String, f64)>,
    /// Named joint reflected armature overrides `(joint_or_body_name, armature >= 0)`
    /// (triggers `INERT0`).
    pub joint_armatures: Vec<(String, f64)>,
    /// Named joint viscous damping overrides `(joint_or_body_name, damping >= 0)`.
    pub joint_dampings: Vec<(String, f64)>,
    /// Named analytic primitive geom size scale multipliers `(geom_name, scale > 0)`
    /// (triggers `FIXED | KIN0`).
    pub geom_size_scales: Vec<(String, f64)>,
}

impl DomainRandomizationSpec {
    /// Returns `true` when no overrides are specified.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.gravity_world.is_none()
            && self.fluid_medium.is_none()
            && self.geom_sliding_frictions.is_empty()
            && self.geom_friction_tuples.is_empty()
            && self.geom_adhesions.is_empty()
            && self.geom_surface_velocities.is_empty()
            && self.actuator_gains.is_empty()
            && self.actuator_kvs.is_empty()
            && self.flex_frictions.is_empty()
            && self.drivetrain_specs.is_empty()
            && self.drivetrain_bus_voltages.is_empty()
            && self.drivetrain_friction_scales.is_empty()
            && self.drivetrain_stiffness_scales.is_empty()
            && self.shared_dc_bus_soc.is_none()
            && self.body_mass_scales.is_empty()
            && self.body_inertia_scales.is_empty()
            && self.joint_armatures.is_empty()
            && self.joint_dampings.is_empty()
            && self.geom_size_scales.is_empty()
    }

    /// Set world gravity `[gx, gy, gz]` `[m/s^2]`.
    #[must_use]
    pub fn with_gravity(mut self, gravity_world: [f64; 3]) -> Self {
        self.gravity_world = Some(gravity_world);
        self
    }

    /// Set ambient [`FluidMedium`] (density, viscosity, wind velocity).
    #[must_use]
    pub fn with_fluid_medium(mut self, medium: FluidMedium) -> Self {
        self.fluid_medium = Some(medium);
        self
    }

    /// Append a named geom sliding friction override (`mu >= 0`).
    #[must_use]
    pub fn with_geom_sliding_friction(mut self, geom_name: impl Into<String>, mu: f64) -> Self {
        self.geom_sliding_frictions.push((geom_name.into(), mu));
        self
    }

    /// Append a named geom 5-tuple friction override (`[slide1, slide2, spin, roll1, roll2]`).
    #[must_use]
    pub fn with_geom_friction_tuple(
        mut self,
        geom_name: impl Into<String>,
        friction: [f64; 5],
    ) -> Self {
        self.geom_friction_tuples.push((geom_name.into(), friction));
        self
    }

    /// Append a named geom translated-cone adhesion override (`adhesion_n >= 0`) `[N]`.
    #[must_use]
    pub fn with_geom_adhesion(mut self, geom_name: impl Into<String>, adhesion_n: f64) -> Self {
        self.geom_adhesions.push((geom_name.into(), adhesion_n));
        self
    }

    /// Append a named geom moving-surface velocity override.
    #[must_use]
    pub fn with_geom_surface_velocity(
        mut self,
        geom_name: impl Into<String>,
        surface_vel: GeomSurfaceVelocity,
    ) -> Self {
        self.geom_surface_velocities
            .push((geom_name.into(), surface_vel));
        self
    }

    /// Append a named actuator primary gain override (`kp` / `gain` / `kv`).
    #[must_use]
    pub fn with_actuator_gain(mut self, actuator_name: impl Into<String>, gain: f64) -> Self {
        self.actuator_gains.push((actuator_name.into(), gain));
        self
    }

    /// Append a named actuator velocity damping gain override (`kv >= 0`).
    #[must_use]
    pub fn with_actuator_kv(mut self, actuator_name: impl Into<String>, kv: f64) -> Self {
        self.actuator_kvs.push((actuator_name.into(), kv));
        self
    }

    /// Append a named `<flexcomp>` deformable Coulomb friction override (`mu >= 0`).
    #[must_use]
    pub fn with_flex_friction(mut self, flex_name: impl Into<String>, mu: f64) -> Self {
        self.flex_frictions.push((flex_name.into(), mu));
        self
    }

    /// Append a full [`DrivetrainSpec`] replacement for attached drivetrain `idx`.
    #[must_use]
    pub fn with_drivetrain_spec(mut self, idx: usize, spec: DrivetrainSpec) -> Self {
        self.drivetrain_specs.push((idx, spec));
        self
    }

    /// Append a DC bus voltage override (`v_bus > 0` `[V]`) for attached drivetrain `idx`.
    #[must_use]
    pub fn with_drivetrain_bus_voltage(mut self, idx: usize, v_bus: f64) -> Self {
        self.drivetrain_bus_voltages.push((idx, v_bus));
        self
    }

    /// Append a friction scale multiplier (`scale >= 0`) for attached drivetrain `idx`.
    #[must_use]
    pub fn with_drivetrain_friction_scale(mut self, idx: usize, scale: f64) -> Self {
        self.drivetrain_friction_scales.push((idx, scale));
        self
    }

    /// Append a transmission stiffness scale multiplier (`scale > 0`) for attached drivetrain `idx`.
    #[must_use]
    pub fn with_drivetrain_stiffness_scale(mut self, idx: usize, scale: f64) -> Self {
        self.drivetrain_stiffness_scales.push((idx, scale));
        self
    }

    /// Set starting state-of-charge (`soc_fraction` in `[0, 1]`) on an attached shared DC bus.
    #[must_use]
    pub fn with_shared_dc_bus_soc(mut self, soc_fraction: f64) -> Self {
        self.shared_dc_bus_soc = Some(soc_fraction);
        self
    }

    /// Append a named body mass scale multiplier (`scale > 0`).
    #[must_use]
    pub fn with_body_mass_scale(mut self, body_name: impl Into<String>, scale: f64) -> Self {
        self.body_mass_scales.push((body_name.into(), scale));
        self
    }

    /// Append a named body CoM inertia tensor scale multiplier (`scale > 0`).
    #[must_use]
    pub fn with_body_inertia_scale(mut self, body_name: impl Into<String>, scale: f64) -> Self {
        self.body_inertia_scales.push((body_name.into(), scale));
        self
    }

    /// Append a named joint reflected armature override (`armature >= 0`).
    #[must_use]
    pub fn with_joint_armature(
        mut self,
        joint_or_body_name: impl Into<String>,
        armature: f64,
    ) -> Self {
        self.joint_armatures
            .push((joint_or_body_name.into(), armature));
        self
    }

    /// Append a named joint viscous damping override (`damping >= 0`).
    #[must_use]
    pub fn with_joint_damping(
        mut self,
        joint_or_body_name: impl Into<String>,
        damping: f64,
    ) -> Self {
        self.joint_dampings
            .push((joint_or_body_name.into(), damping));
        self
    }

    /// Append a named analytic primitive geom size scale multiplier (`scale > 0`).
    #[must_use]
    pub fn with_geom_size_scale(mut self, geom_name: impl Into<String>, scale: f64) -> Self {
        self.geom_size_scales.push((geom_name.into(), scale));
        self
    }

    /// Atomically apply all overrides in `self` onto `scene`, rolling back cleanly
    /// via checkpoint if any lookup or parameter validation fails.
    pub fn apply_to_scene(
        &self,
        scene: &mut LoadedRoboticsScene,
    ) -> Result<(), RoboticsImportError> {
        if self.is_empty() {
            return Ok(());
        }
        let cp = scene.checkpoint_full();
        let saved_dt_specs: Vec<DrivetrainSpec> = (0..scene.drivetrain_count())
            .filter_map(|i| scene.drivetrain_spec(i).copied())
            .collect();
        let has_structural_dr = !self.body_mass_scales.is_empty()
            || !self.body_inertia_scales.is_empty()
            || !self.joint_armatures.is_empty()
            || !self.joint_dampings.is_empty()
            || !self.geom_size_scales.is_empty();
        let saved_model = has_structural_dr.then(|| Arc::clone(scene.world.model()));
        let saved_shapes: Vec<WorldShape> = if has_structural_dr {
            (0..scene.world.geom_count())
                .filter_map(|gid| scene.world.geom_shape(gid).cloned())
                .collect()
        } else {
            Vec::new()
        };
        let res = (|| -> Result<(), RoboticsImportError> {
            let mut set_const_mask = SetConstGroupMask::NONE;
            if let Some(g) = self.gravity_world {
                scene.world.set_gravity(g)?;
            }
            if let Some(medium) = self.fluid_medium {
                scene.world.set_fluid_medium(medium)?;
            }
            for (name, mu) in &self.geom_sliding_frictions {
                let &gid = scene.geom_id_by_name.get(name.as_str()).ok_or_else(|| {
                    RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.geom_sliding_friction",
                        name: name.clone(),
                    }
                })?;
                scene.world.set_geom_sliding_friction(gid, *mu)?;
            }
            for (name, fric) in &self.geom_friction_tuples {
                let &gid = scene.geom_id_by_name.get(name.as_str()).ok_or_else(|| {
                    RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.geom_friction_tuple",
                        name: name.clone(),
                    }
                })?;
                scene.world.set_geom_friction_tuple(gid, *fric)?;
            }
            for (name, adh) in &self.geom_adhesions {
                let &gid = scene.geom_id_by_name.get(name.as_str()).ok_or_else(|| {
                    RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.geom_adhesion",
                        name: name.clone(),
                    }
                })?;
                scene.world.set_geom_adhesion(gid, *adh)?;
            }
            for (name, svel) in &self.geom_surface_velocities {
                let &gid = scene.geom_id_by_name.get(name.as_str()).ok_or_else(|| {
                    RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.geom_surface_velocity",
                        name: name.clone(),
                    }
                })?;
                scene.world.set_geom_surface_velocity(gid, *svel)?;
            }
            for (name, gain) in &self.actuator_gains {
                let aidx = scene.actuator_index_by_name(name.as_str()).ok_or_else(|| {
                    RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.actuator_gain",
                        name: name.clone(),
                    }
                })?;
                scene.set_actuator_gain(aidx, *gain)?;
            }
            for (name, kv) in &self.actuator_kvs {
                let aidx = scene.actuator_index_by_name(name.as_str()).ok_or_else(|| {
                    RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.actuator_kv",
                        name: name.clone(),
                    }
                })?;
                scene.set_actuator_kv(aidx, *kv)?;
            }
            for &(idx, spec) in &self.drivetrain_specs {
                scene.set_drivetrain_spec(idx, spec)?;
            }
            for &(idx, v_bus) in &self.drivetrain_bus_voltages {
                if !(v_bus.is_finite() && v_bus > 0.0) {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "domain_randomization.drivetrain_bus_voltage",
                        detail: format!("bus voltage must be finite and > 0, got {v_bus}"),
                    });
                }
                let mut spec = *scene.drivetrain_spec(idx).ok_or_else(|| {
                    RoboticsImportError::InvalidParameter {
                        field: "domain_randomization.drivetrain_bus_voltage",
                        detail: format!("drivetrain index {idx} out of range"),
                    }
                })?;
                spec.motor.bus_voltage_v = v_bus;
                scene.set_drivetrain_spec(idx, spec)?;
            }
            for &(idx, scale) in &self.drivetrain_friction_scales {
                let base = *scene.drivetrain_spec(idx).ok_or_else(|| {
                    RoboticsImportError::InvalidParameter {
                        field: "domain_randomization.drivetrain_friction_scale",
                        detail: format!("drivetrain index {idx} out of range"),
                    }
                })?;
                let scaled = base.with_scaled_friction(scale).map_err(|err| {
                    RoboticsImportError::InvalidParameter {
                        field: "domain_randomization.drivetrain_friction_scale",
                        detail: err.to_string(),
                    }
                })?;
                scene.set_drivetrain_spec(idx, scaled)?;
            }
            for &(idx, scale) in &self.drivetrain_stiffness_scales {
                let base = *scene.drivetrain_spec(idx).ok_or_else(|| {
                    RoboticsImportError::InvalidParameter {
                        field: "domain_randomization.drivetrain_stiffness_scale",
                        detail: format!("drivetrain index {idx} out of range"),
                    }
                })?;
                let scaled = base.with_scaled_stiffness(scale).map_err(|err| {
                    RoboticsImportError::InvalidParameter {
                        field: "domain_randomization.drivetrain_stiffness_scale",
                        detail: err.to_string(),
                    }
                })?;
                scene.set_drivetrain_spec(idx, scaled)?;
            }
            if let Some(soc) = self.shared_dc_bus_soc {
                let Some(bus_spec) = scene.shared_dc_bus_spec().copied() else {
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "domain_randomization.shared_dc_bus_soc",
                        detail: "no shared DC bus attached to scene".to_owned(),
                    });
                };
                let bus_state = bus_spec.initial_state(soc).map_err(|err| {
                    RoboticsImportError::InvalidParameter {
                        field: "domain_randomization.shared_dc_bus_soc",
                        detail: err.to_string(),
                    }
                })?;
                scene.set_shared_dc_bus_state(bus_state)?;
            }
            for (name, scale) in &self.body_mass_scales {
                let &li = scene.link_index_by_name.get(name.as_str()).ok_or_else(|| {
                    RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.body_mass_scale",
                        name: name.clone(),
                    }
                })?;
                set_const_mask |= scene.world.scale_link_mass_inertia_deferred(li, *scale, 1.0)?;
            }
            for (name, scale) in &self.body_inertia_scales {
                let &li = scene.link_index_by_name.get(name.as_str()).ok_or_else(|| {
                    RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.body_inertia_scale",
                        name: name.clone(),
                    }
                })?;
                set_const_mask |= scene.world.scale_link_mass_inertia_deferred(li, 1.0, *scale)?;
            }
            for (name, arm) in &self.joint_armatures {
                let &li = scene
                    .joint_link_by_name
                    .get(name.as_str())
                    .or_else(|| scene.link_index_by_name.get(name.as_str()))
                    .ok_or_else(|| RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.joint_armature",
                        name: name.clone(),
                    })?;
                set_const_mask |= scene
                    .world
                    .set_link_joint_armature_damping_deferred(li, Some(*arm), None)?;
            }
            for (name, damp) in &self.joint_dampings {
                let &li = scene
                    .joint_link_by_name
                    .get(name.as_str())
                    .or_else(|| scene.link_index_by_name.get(name.as_str()))
                    .ok_or_else(|| RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.joint_damping",
                        name: name.clone(),
                    })?;
                set_const_mask |= scene
                    .world
                    .set_link_joint_armature_damping_deferred(li, None, Some(*damp))?;
            }
            for (name, scale) in &self.geom_size_scales {
                let &gid = scene.geom_id_by_name.get(name.as_str()).ok_or_else(|| {
                    RoboticsImportError::UnresolvedContactReference {
                        context: "domain_randomization.geom_size_scale",
                        name: name.clone(),
                    }
                })?;
                set_const_mask |= scene.world.scale_geom_size_deferred(gid, *scale)?;
            }
            if !set_const_mask.is_empty() {
                scene.world.set_const(set_const_mask)?;
            }
            if let Some((flex_name, _)) = self.flex_frictions.first() {
                return Err(RoboticsImportError::UnresolvedContactReference {
                    context: "domain_randomization.flex_friction",
                    name: flex_name.clone(),
                });
            }
            Ok(())
        })();
        if res.is_err() {
            if let Some(prev_model) = saved_model {
                scene
                    .world
                    .rollback_model_and_geom_shapes(prev_model, saved_shapes);
            }
            for (idx, prev_spec) in saved_dt_specs.into_iter().enumerate() {
                let _ = scene.set_drivetrain_spec(idx, prev_spec);
            }
            let _ = scene.restore_full(&cp);
        }
        res
    }
}

enum SceneBatchTask {
    StepCtrl {
        dt_s: Option<f64>,
        ctrls: Vec<Vec<f64>>,
        quarantined: Vec<bool>,
    },
    StepCtrlAndObserve {
        dt_s: f64,
        ctrls: Vec<Vec<f64>>,
        quarantined: Vec<bool>,
    },
    StepMocapCtrlAndObserve {
        dt_s: f64,
        mocap_updates: Vec<Vec<(String, Se3)>>,
        ctrls: Vec<Vec<f64>>,
        quarantined: Vec<bool>,
    },
    SetMocapPoseAll {
        name: String,
        poses: Vec<Se3>,
        snap_prev: bool,
        quarantined: Vec<bool>,
    },
    EvalSensors {
        quarantined: Vec<bool>,
    },
    RenderCameraChannels {
        camera_name: String,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
        quarantined: Vec<bool>,
    },
    RenderStereoCamera {
        camera_name: String,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
        quarantined: Vec<bool>,
    },
    StepCtrlObserveAndRender {
        dt_s: f64,
        ctrls: Vec<Vec<f64>>,
        camera_name: String,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
        quarantined: Vec<bool>,
    },
    StepMocapCtrlObserveAndRender {
        dt_s: f64,
        mocap_updates: Vec<Vec<(String, Se3)>>,
        ctrls: Vec<Vec<f64>>,
        camera_name: String,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
        quarantined: Vec<bool>,
    },
    BodyPosesByName {
        body_name: String,
        quarantined: Vec<bool>,
    },
    SitePosesByName {
        site_name: String,
        quarantined: Vec<bool>,
    },
    SiteJacobiansByName {
        site_name: String,
        quarantined: Vec<bool>,
    },
    FullMassMatrices {
        quarantined: Vec<bool>,
    },
    BiasForces {
        quarantined: Vec<bool>,
    },
    InverseDynamicsRne {
        qaccs: Vec<Vec<f64>>,
        quarantined: Vec<bool>,
    },
    TransitionFd {
        dt_s: f64,
        ctrls: Vec<Vec<f64>>,
        config: TransitionFdConfig,
        quarantined: Vec<bool>,
    },
    InverseFd {
        dt_s: f64,
        ctrls: Vec<Vec<f64>>,
        qaccs: Vec<Vec<f64>>,
        config: InverseFdConfig,
        quarantined: Vec<bool>,
    },
    ExtractForwardSnapshot {
        dt_s: f64,
        ctrls: Vec<Vec<f64>>,
        quarantined: Vec<bool>,
    },
    CheckFwdInv {
        dt_s: f64,
        ctrls: Vec<Vec<f64>>,
        tolerance: f64,
        quarantined: Vec<bool>,
    },
    ResetNeutralAll,
    ResetKeyframeAll {
        names: Vec<String>,
    },
    RestoreFullAll {
        checkpoints: Vec<RoboticsSceneCheckpoint>,
    },
    ApplyDomainRandomization {
        specs: Vec<DomainRandomizationSpec>,
        quarantined: Vec<bool>,
    },
    EvaluateFlatTactilePatchAtSite {
        site_name: String,
        nx: usize,
        ny: usize,
        half_x: f64,
        half_y: f64,
        plane_z: f64,
        with_slip: bool,
        quarantined: Vec<bool>,
    },
}

enum SceneBatchOutcome {
    Step(Result<WorldStepReport, RoboticsImportError>),
    StepAndObserve {
        result: Result<(WorldStepReport, Vec<f64>), RoboticsImportError>,
        quarantine: bool,
    },
    Sensors(Result<Vec<f64>, RoboticsImportError>),
    CameraFrame {
        result: Result<CameraFrame, RoboticsImportError>,
        panicked: bool,
    },
    StereoCameraPair {
        result: Result<StereoCameraPair, RoboticsImportError>,
        panicked: bool,
    },
    StepObserveAndRender {
        result: Result<(WorldStepReport, Vec<f64>, CameraFrame), RoboticsImportError>,
        quarantine: bool,
    },
    Pose {
        result: Result<Se3, RoboticsImportError>,
        panicked: bool,
    },
    Jacobian {
        result: Result<SpatialJacobian, RoboticsImportError>,
        panicked: bool,
    },
    VecF64 {
        result: Result<Vec<f64>, RoboticsImportError>,
        panicked: bool,
    },
    Unit {
        result: Result<(), RoboticsImportError>,
        panicked: bool,
    },
    MocapSet {
        result: Result<(), RoboticsImportError>,
        panicked: bool,
    },
    TransitionLinearization {
        result: Result<TransitionLinearization, RoboticsImportError>,
        panicked: bool,
    },
    InverseDynamicsJacobians {
        result: Result<InverseDynamicsJacobians, RoboticsImportError>,
        panicked: bool,
    },
    ParitySnapshot {
        result: Result<WorldParitySnapshot, RoboticsImportError>,
        panicked: bool,
    },
    FwdInvAudit {
        result: Result<WorldFwdInvAudit, RoboticsImportError>,
        panicked: bool,
    },
}

impl SceneBatchOutcome {
    fn quarantine_update(&self) -> Option<bool> {
        match self {
            Self::Step(res) => res.is_err().then_some(true),
            Self::StepAndObserve { quarantine, .. } => (*quarantine).then_some(true),
            Self::Sensors(_) => None,
            Self::CameraFrame { panicked, .. }
            | Self::StereoCameraPair { panicked, .. }
            | Self::Pose { panicked, .. }
            | Self::Jacobian { panicked, .. }
            | Self::VecF64 { panicked, .. }
            | Self::TransitionLinearization { panicked, .. }
            | Self::InverseDynamicsJacobians { panicked, .. }
            | Self::ParitySnapshot { panicked, .. }
            | Self::FwdInvAudit { panicked, .. } => panicked.then_some(true),
            Self::StepObserveAndRender { quarantine, .. } => (*quarantine).then_some(true),
            Self::Unit { result, panicked } => {
                if *panicked {
                    Some(true)
                } else if result.is_ok() {
                    Some(false)
                } else {
                    None
                }
            }
            Self::MocapSet { panicked, .. } => panicked.then_some(true),
        }
    }

    fn into_step(self) -> Result<WorldStepReport, RoboticsImportError> {
        match self {
            Self::Step(r) => r,
            _ => unreachable!("step dispatch always produces Step outcomes"),
        }
    }

    fn into_step_and_observe(self) -> Result<(WorldStepReport, Vec<f64>), RoboticsImportError> {
        match self {
            Self::StepAndObserve { result, .. } => result,
            _ => unreachable!("step_and_observe dispatch always produces StepAndObserve outcomes"),
        }
    }

    fn into_sensors(self) -> Result<Vec<f64>, RoboticsImportError> {
        match self {
            Self::Sensors(r) => r,
            _ => unreachable!("sensors dispatch always produces Sensors outcomes"),
        }
    }

    fn into_camera_frame(self) -> Result<CameraFrame, RoboticsImportError> {
        match self {
            Self::CameraFrame { result, .. } => result,
            _ => unreachable!("camera render dispatch always produces CameraFrame outcomes"),
        }
    }

    fn into_stereo_pair(self) -> Result<StereoCameraPair, RoboticsImportError> {
        match self {
            Self::StereoCameraPair { result, .. } => result,
            _ => unreachable!("stereo render dispatch always produces StereoCameraPair outcomes"),
        }
    }

    fn into_pose(self) -> Result<Se3, RoboticsImportError> {
        match self {
            Self::Pose { result, .. } => result,
            _ => unreachable!("pose dispatch always produces Pose outcomes"),
        }
    }

    fn into_jacobian(self) -> Result<SpatialJacobian, RoboticsImportError> {
        match self {
            Self::Jacobian { result, .. } => result,
            _ => unreachable!("jacobian dispatch always produces Jacobian outcomes"),
        }
    }

    fn into_vec_f64(self) -> Result<Vec<f64>, RoboticsImportError> {
        match self {
            Self::VecF64 { result, .. } => result,
            _ => unreachable!("dynamics dispatch always produces VecF64 outcomes"),
        }
    }

    fn into_step_observe_and_render(
        self,
    ) -> Result<(WorldStepReport, Vec<f64>, CameraFrame), RoboticsImportError> {
        match self {
            Self::StepObserveAndRender { result, .. } => result,
            _ => unreachable!(
                "step_observe_and_render dispatch always produces StepObserveAndRender outcomes"
            ),
        }
    }

    fn into_unit(self) -> Result<(), RoboticsImportError> {
        match self {
            Self::Unit { result, .. } | Self::MocapSet { result, .. } => result,
            _ => unreachable!("reset/restore/mocap dispatch always produces Unit outcomes"),
        }
    }

    fn into_transition_fd(self) -> Result<TransitionLinearization, RoboticsImportError> {
        match self {
            Self::TransitionLinearization { result, .. } => result,
            _ => unreachable!(
                "transition_fd dispatch always produces TransitionLinearization outcomes"
            ),
        }
    }

    fn into_inverse_fd(self) -> Result<InverseDynamicsJacobians, RoboticsImportError> {
        match self {
            Self::InverseDynamicsJacobians { result, .. } => result,
            _ => unreachable!(
                "inverse_fd dispatch always produces InverseDynamicsJacobians outcomes"
            ),
        }
    }

    fn into_parity_snapshot(self) -> Result<WorldParitySnapshot, RoboticsImportError> {
        match self {
            Self::ParitySnapshot { result, .. } => result,
            _ => unreachable!("parity snapshot dispatch always produces ParitySnapshot outcomes"),
        }
    }

    fn into_fwdinv_audit(self) -> Result<WorldFwdInvAudit, RoboticsImportError> {
        match self {
            Self::FwdInvAudit { result, .. } => result,
            _ => unreachable!("fwdinv dispatch always produces FwdInvAudit outcomes"),
        }
    }
}

struct ScenePoolShared {
    // Read callbacks can nest. Dispatch holds exclusive batch access until
    // all workers release their per-item guards.
    scenes: Vec<RwLock<LoadedRoboticsScene>>,
    worker_ranges: Vec<Range<usize>>,
    worker_outcomes: Vec<Mutex<Vec<SceneBatchOutcome>>>,
    task: RwLock<Option<Arc<SceneBatchTask>>>,
    generation: AtomicU64,
    remaining_workers: AtomicUsize,
    shutdown: AtomicBool,
    parked_workers: AtomicUsize,
    main_parked: AtomicBool,
    spin_before_park_ns: AtomicU64,
    dispatches: AtomicU64,
    worker_parks: AtomicU64,
    main_parks: AtomicU64,
    park_mu: Mutex<()>,
    start_cv: Condvar,
    done_cv: Condvar,
}

/// Persistent worker-pool executor for independent (homogeneous or heterogeneous)
/// [`LoadedRoboticsScene`] RL environments.
pub struct LoadedRoboticsSceneBatch {
    shared: Arc<ScenePoolShared>,
    quarantined: Vec<bool>,
    workers: Vec<JoinHandle<()>>,
}

impl LoadedRoboticsSceneBatch {
    /// Construct a batch owning `scenes` backed by up to `num_workers` persistent
    /// background threads.
    ///
    /// When `num_workers == 1` or `scenes.len() <= 1`, no background threads are
    /// spawned and batches run inline on the calling thread.
    pub fn new(
        scenes: Vec<LoadedRoboticsScene>,
        num_workers: usize,
    ) -> Result<Self, RoboticsImportError> {
        if num_workers == 0 {
            return Err(RoboticsImportError::InvalidParameter {
                field: "num_workers",
                detail: "num_workers must be >= 1".to_owned(),
            });
        }
        let n = scenes.len();
        let effective = if n <= 1 || num_workers == 1 {
            0
        } else {
            num_workers.min(n)
        };
        let mut worker_ranges = Vec::with_capacity(effective);
        let mut worker_outcomes = Vec::with_capacity(effective);
        if effective > 0 {
            let base = n / effective;
            let rem = n % effective;
            let mut cursor = 0usize;
            for wid in 0..effective {
                let len = base + usize::from(wid < rem);
                worker_ranges.push(cursor..cursor + len);
                worker_outcomes.push(Mutex::new(Vec::with_capacity(len)));
                cursor += len;
            }
        }
        let locked_scenes: Vec<RwLock<LoadedRoboticsScene>> =
            scenes.into_iter().map(RwLock::new).collect();
        let shared = Arc::new(ScenePoolShared {
            scenes: locked_scenes,
            worker_ranges,
            worker_outcomes,
            task: RwLock::new(None),
            generation: AtomicU64::new(0),
            remaining_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            parked_workers: AtomicUsize::new(0),
            main_parked: AtomicBool::new(false),
            spin_before_park_ns: AtomicU64::new(DEFAULT_SPIN_BEFORE_PARK_US.saturating_mul(1_000)),
            dispatches: AtomicU64::new(0),
            worker_parks: AtomicU64::new(0),
            main_parks: AtomicU64::new(0),
            park_mu: Mutex::new(()),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(effective);
        for wid in 0..effective {
            let range = shared.worker_ranges[wid].clone();
            let shared_clone = Arc::clone(&shared);
            let spawn_res = thread::Builder::new()
                .name(format!("fs-scene-batch-{wid}"))
                .spawn(move || worker_loop(&shared_clone, wid, range));
            match spawn_res {
                Ok(handle) => workers.push(handle),
                Err(e) => {
                    shutdown_workers(&shared, &mut workers);
                    return Err(RoboticsImportError::InvalidParameter {
                        field: "num_workers",
                        detail: format!("failed to spawn scene batch worker thread: {e}"),
                    });
                }
            }
        }

        Ok(Self {
            shared,
            quarantined: vec![false; n],
            workers,
        })
    }

    /// Materialize `env_count` independent environments from one lowered
    /// [`ImportedRobotModel`], sharing immutable `Arc` assets in `load_opts`.
    pub fn from_imported(
        imported: &ImportedRobotModel,
        env_count: usize,
        num_workers: usize,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let mut scenes = Vec::with_capacity(env_count);
        for _ in 0..env_count {
            scenes.push(LoadedRoboticsScene::from_imported(imported, load_opts)?);
        }
        Self::new(scenes, num_workers)
    }

    /// Parse and lower an MJCF XML string **once**, then materialize `env_count`
    /// independent parallel environments sharing all compiled `Arc<ConvexHull>` assets.
    pub fn from_mjcf_str(
        xml: &str,
        env_count: usize,
        num_workers: usize,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let (imported, eff_load) = parse_and_lower_mjcf_with_assets(
            xml,
            "",
            &BTreeMap::new(),
            &BTreeMap::new(),
            &MjcfParseOptions::default(),
            import_opts,
            load_opts,
        )?;
        Self::from_imported(&imported, env_count, num_workers, &eff_load)
    }

    /// Parse and lower a URDF XML string **once**, then materialize `env_count`
    /// independent parallel environments.
    pub fn from_urdf_str(
        xml: &str,
        env_count: usize,
        num_workers: usize,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let imported = import_urdf_str(xml, &UrdfParseOptions::default(), import_opts)?;
        Self::from_imported(&imported, env_count, num_workers, load_opts)
    }

    /// Unpack a self-contained `STORED` `.mjz` robotics bundle **once** (decoding
    /// embedded STL/OBJ/PLY meshes and building `ConvexHull`s once), then materialize
    /// `env_count` independent parallel environments sharing all `Arc` mesh/hull assets.
    pub fn from_mjz_bytes(
        archive_bytes: &[u8],
        archive_stem: Option<&str>,
        zip_limits: ZipReadLimits,
        env_count: usize,
        num_workers: usize,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let (imported, eff_load) =
            parse_and_lower_mjz(archive_bytes, archive_stem, zip_limits, import_opts, load_opts)?;
        Self::from_imported(&imported, env_count, num_workers, &eff_load)
    }

    /// Configure the hybrid spin-before-park duration (`Duration::ZERO` parks immediately).
    #[must_use]
    pub fn with_spin_before_park(self, duration: Duration) -> Self {
        self.set_spin_before_park(duration);
        self
    }

    /// Update the hybrid spin-before-park duration at runtime.
    pub fn set_spin_before_park(&self, duration: Duration) {
        let ns = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        self.shared.spin_before_park_ns.store(ns, Ordering::Relaxed);
    }

    /// Snapshot of cumulative dispatch and parking counters.
    #[must_use]
    pub fn stats(&self) -> BatchPoolStats {
        BatchPoolStats {
            dispatches: self.shared.dispatches.load(Ordering::Relaxed),
            worker_parks: self.shared.worker_parks.load(Ordering::Relaxed),
            main_parks: self.shared.main_parks.load(Ordering::Relaxed),
        }
    }

    /// Number of environments held in this batch.
    #[must_use]
    pub fn env_count(&self) -> usize {
        self.shared.scenes.len()
    }

    /// Number of persistent background worker threads (`0` when running inline).
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Whether environment `env_id` is currently quarantined following a prior failure.
    pub fn is_quarantined(&self, env_id: usize) -> Result<bool, RoboticsImportError> {
        self.quarantined
            .get(env_id)
            .copied()
            .ok_or_else(|| RoboticsImportError::InvalidParameter {
                field: "env_id",
                detail: format!("env_id {env_id} out of range (env_count={})", self.env_count()),
            })
    }

    /// Clear the quarantine flag for environment `env_id`.
    pub fn clear_quarantine(&mut self, env_id: usize) -> Result<(), RoboticsImportError> {
        let n = self.env_count();
        let slot = self.quarantined.get_mut(env_id).ok_or_else(|| {
            RoboticsImportError::InvalidParameter {
                field: "env_id",
                detail: format!("env_id {env_id} out of range (env_count={n})"),
            }
        })?;
        *slot = false;
        Ok(())
    }

    /// Borrow environment `env_id` immutably between batch dispatches.
    pub fn with_scene<R>(
        &self,
        env_id: usize,
        f: impl FnOnce(&LoadedRoboticsScene) -> R,
    ) -> Result<R, RoboticsImportError> {
        let lock = self.shared.scenes.get(env_id).ok_or_else(|| {
            RoboticsImportError::InvalidParameter {
                field: "env_id",
                detail: format!("env_id {env_id} out of range (env_count={})", self.env_count()),
            }
        })?;
        let guard = lock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(f(&guard))
    }

    /// Borrow environment `env_id` mutably between batch dispatches.
    pub fn with_scene_mut<R>(
        &mut self,
        env_id: usize,
        f: impl FnOnce(&mut LoadedRoboticsScene) -> R,
    ) -> Result<R, RoboticsImportError> {
        let lock = self.shared.scenes.get(env_id).ok_or_else(|| {
            RoboticsImportError::InvalidParameter {
                field: "env_id",
                detail: format!("env_id {env_id} out of range (env_count={})", self.env_count()),
            }
        })?;
        let mut guard = lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(f(&mut guard))
    }

    /// Replace environment `env_id` atomically and clear its quarantine status.
    pub fn replace_scene(
        &mut self,
        env_id: usize,
        scene: LoadedRoboticsScene,
    ) -> Result<LoadedRoboticsScene, RoboticsImportError> {
        let n = self.env_count();
        let lock = self.shared.scenes.get(env_id).ok_or_else(|| {
            RoboticsImportError::InvalidParameter {
                field: "env_id",
                detail: format!("env_id {env_id} out of range (env_count={n})"),
            }
        })?;
        let mut guard = lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = core::mem::replace(&mut *guard, scene);
        self.quarantined[env_id] = false;
        Ok(prev)
    }

    /// Advance every non-quarantined environment by `dt_s` under its actuator control vector.
    pub fn step_ctrl_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
    ) -> Result<Vec<Result<WorldStepReport, RoboticsImportError>>, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!("expected {} control vectors, got {}", self.env_count(), ctrls.len()),
            });
        }
        let task = SceneBatchTask::StepCtrl {
            dt_s: Some(dt_s),
            ctrls: ctrls.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_step)
            .collect())
    }

    /// Advance every non-quarantined environment by its own MJCF `<option timestep>` under `ctrls`.
    pub fn step_ctrl_default_all(
        &mut self,
        ctrls: &[Vec<f64>],
    ) -> Result<Vec<Result<WorldStepReport, RoboticsImportError>>, RoboticsImportError> {
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!("expected {} control vectors, got {}", self.env_count(), ctrls.len()),
            });
        }
        let task = SceneBatchTask::StepCtrl {
            dt_s: None,
            ctrls: ctrls.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_step)
            .collect())
    }

    /// Fused single-barrier RL hot loop: advance every non-quarantined environment by
    /// `dt_s` under `ctrls` and immediately evaluate all declared sensors into an
    /// observation vector (`sensor_bank.total_dim`).
    pub fn step_ctrl_and_observe_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
    ) -> Result<Vec<Result<(WorldStepReport, Vec<f64>), RoboticsImportError>>, RoboticsImportError>
    {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!("expected {} control vectors, got {}", self.env_count(), ctrls.len()),
            });
        }
        let task = SceneBatchTask::StepCtrlAndObserve {
            dt_s,
            ctrls: ctrls.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_step_and_observe)
            .collect())
    }

    /// Advance every non-quarantined environment by `dt_s` under `base_ctrls` perturbed
    /// by per-environment deterministic Ornstein–Uhlenbeck exploration noise
    /// ([`OuControlNoise`]) on the persistent worker pool.
    ///
    /// Validates `dt_s`, slice lengths, and channel dimensions before advancing any RNG.
    /// Quarantined environments do not advance their noise state.
    pub fn step_ctrl_with_ou_noise_all(
        &mut self,
        dt_s: f64,
        base_ctrls: &[Vec<f64>],
        noises: &mut [OuControlNoise],
    ) -> Result<Vec<Result<WorldStepReport, RoboticsImportError>>, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        let n = self.env_count();
        if base_ctrls.len() != n {
            return Err(RoboticsImportError::InvalidParameter {
                field: "base_ctrls",
                detail: format!("expected {n} control vectors, got {}", base_ctrls.len()),
            });
        }
        if noises.len() != n {
            return Err(RoboticsImportError::InvalidParameter {
                field: "noises",
                detail: format!("expected {n} OuControlNoise instances, got {}", noises.len()),
            });
        }
        for i in 0..n {
            if self.quarantined[i] || base_ctrls[i].is_empty() {
                continue;
            }
            if noises[i].state().len() != base_ctrls[i].len() {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "noises",
                    detail: format!(
                        "env {i} noise dim {} does not match base_ctrl len {}",
                        noises[i].state().len(),
                        base_ctrls[i].len()
                    ),
                });
            }
        }
        let mut noisy_ctrls = Vec::with_capacity(n);
        for i in 0..n {
            let base = &base_ctrls[i];
            if self.quarantined[i] || base.is_empty() || !base.iter().all(|v| v.is_finite()) {
                noisy_ctrls.push(base.clone());
                continue;
            }
            let mut noisy = vec![0.0_f64; base.len()];
            noises[i]
                .sample_into(dt_s, &mut noisy)
                .map_err(RoboticsImportError::SimControl)?;
            for (dst, &b) in noisy.iter_mut().zip(base.iter()) {
                *dst += b;
            }
            noisy_ctrls.push(noisy);
        }
        self.step_ctrl_all(dt_s, &noisy_ctrls)
    }

    /// Build one per-environment delayed/multi-rate [`RoboticsSensorBank`] mirroring each
    /// environment's declared MJCF `<sensor>` attributes (`nsample`/`delay`/`interval`/
    /// `interp`/`noise`/`cutoff`), seeded with each environment's current sensor readouts.
    pub fn build_delayed_sensor_banks_all(
        &mut self,
        default_sampling: Option<SensorSamplingSpec>,
        noise_provenance: &str,
    ) -> Vec<Result<RoboticsSensorBank, RoboticsImportError>> {
        let n = self.env_count();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if self.quarantined[i] {
                out.push(Err(quarantined_err()));
                continue;
            }
            let res = self.with_scene_mut(i, |sc| {
                sc.build_delayed_sensor_bank(default_sampling, noise_provenance)
            });
            out.push(match res {
                Ok(inner) => inner,
                Err(err) => Err(err),
            });
        }
        out
    }

    /// Fused single-barrier RL hot loop with delayed/multi-rate/noisy observations:
    /// advances every non-quarantined environment by `dt_s` under `ctrls` in parallel,
    /// records each environment's live sensor readout into `banks[env_id]`, and reads
    /// back delayed observations (`read_delayed` when `noise_key` is `None`, or
    /// deterministic Philox `read_delayed_noisy` with per-env `run_id = base_run_id + env_id`
    /// when `noise_key = Some((base_run_id, step))`).
    pub fn step_ctrl_and_observe_delayed_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
        banks: &mut [RoboticsSensorBank],
        noise_key: Option<(u64, u64)>,
    ) -> Result<Vec<Result<(WorldStepReport, Vec<f64>), RoboticsImportError>>, RoboticsImportError>
    {
        let n = self.env_count();
        if banks.len() != n {
            return Err(RoboticsImportError::InvalidParameter {
                field: "banks",
                detail: format!("expected {n} sensor banks, got {}", banks.len()),
            });
        }
        for (env_id, bank) in banks.iter().enumerate() {
            if self.quarantined[env_id] {
                continue;
            }
            let expected_dim = self.with_scene(env_id, |s| s.sensor_bank.total_dim)?;
            if bank.total_dim() != expected_dim {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "banks",
                    detail: format!(
                        "env {env_id} sensor bank total_dim {} does not match scene sensor dim {expected_dim}",
                        bank.total_dim()
                    ),
                });
            }
        }
        let raw_outcomes = self.step_ctrl_and_observe_all(dt_s, ctrls)?;
        let mut out = Vec::with_capacity(n);
        for (env_id, (outcome, bank)) in raw_outcomes.into_iter().zip(banks.iter_mut()).enumerate() {
            match outcome {
                Err(err) => out.push(Err(err)),
                Ok((report, raw)) => {
                    let t_s = report.time_s;
                    let rec = bank.record_all(t_s, &raw).map_err(RoboticsImportError::from);
                    match rec {
                        Err(err) => out.push(Err(err)),
                        Ok(_) => {
                            let mut delayed = vec![0.0_f64; bank.total_dim()];
                            let read_res = match noise_key {
                                Some((base_run_id, step)) => bank.read_delayed_noisy(
                                    t_s,
                                    base_run_id.wrapping_add(env_id as u64),
                                    step,
                                    &mut delayed,
                                ),
                                None => bank.read_delayed(t_s, &mut delayed),
                            };
                            match read_res {
                                Ok(_) => out.push(Ok((report, delayed))),
                                Err(err) => out.push(Err(RoboticsImportError::from(err))),
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Fused single-barrier RL manipulation step: update per-environment named mocap
    /// targets (`mocap_updates[env_id]`), step each environment by `dt_s` under `ctrls`,
    /// and evaluate all declared sensors into observation vectors in one worker-pool dispatch.
    pub fn step_mocap_and_ctrl_and_observe_all(
        &mut self,
        dt_s: f64,
        mocap_updates: &[Vec<(String, Se3)>],
        ctrls: &[Vec<f64>],
    ) -> Result<Vec<Result<(WorldStepReport, Vec<f64>), RoboticsImportError>>, RoboticsImportError>
    {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if mocap_updates.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "mocap_updates",
                detail: format!(
                    "expected {} mocap update lists, got {}",
                    self.env_count(),
                    mocap_updates.len()
                ),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!("expected {} control vectors, got {}", self.env_count(), ctrls.len()),
            });
        }
        let task = SceneBatchTask::StepMocapCtrlAndObserve {
            dt_s,
            mocap_updates: mocap_updates.to_vec(),
            ctrls: ctrls.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_step_and_observe)
            .collect())
    }

    /// Update the live world pose of named kinematic mocap body `name` in parallel across
    /// all non-quarantined environments.
    pub fn set_mocap_poses_by_name_all(
        &mut self,
        name: &str,
        poses: &[Se3],
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if poses.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "poses",
                detail: format!("expected {} mocap poses, got {}", self.env_count(), poses.len()),
            });
        }
        let task = SceneBatchTask::SetMocapPoseAll {
            name: name.to_owned(),
            poses: poses.to_vec(),
            snap_prev: false,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_unit)
            .collect())
    }

    /// Teleport named kinematic mocap body `name` (snapping previous pose for episode reset)
    /// in parallel across all non-quarantined environments.
    pub fn reset_mocap_poses_by_name_all(
        &mut self,
        name: &str,
        poses: &[Se3],
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if poses.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "poses",
                detail: format!("expected {} mocap poses, got {}", self.env_count(), poses.len()),
            });
        }
        let task = SceneBatchTask::SetMocapPoseAll {
            name: name.to_owned(),
            poses: poses.to_vec(),
            snap_prev: true,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_unit)
            .collect())
    }

    /// Read the current world pose of named kinematic mocap body `name` across every environment.
    #[must_use]
    pub fn mocap_poses_by_name_all(&self, name: &str) -> Vec<Result<Se3, RoboticsImportError>> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let guard = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.mocap_pose_by_name(name)
            })
            .collect()
    }

    /// Evaluate all declared sensors in parallel across every non-quarantined environment.
    pub fn evaluate_sensors_all(
        &mut self,
    ) -> Vec<Result<Vec<f64>, RoboticsImportError>> {
        let task = SceneBatchTask::EvalSensors {
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_sensors)
            .collect()
    }

    /// Evaluate a flat rectangular tactile taxel patch (`nx × ny` taxels on local
    /// `z = plane_z` over `[-half_x, +half_x] × [-half_y, +half_y]`) anchored at named
    /// `<site name="site_name"/>` in parallel across every non-quarantined environment.
    ///
    /// Guarantees `0`-ULP bit-exact parity across `1` vs `N` workers and pre-validates
    /// patch geometry without quarantining healthy environments.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_flat_tactile_patch_at_site_all(
        &mut self,
        site_name: &str,
        nx: usize,
        ny: usize,
        half_x: f64,
        half_y: f64,
        plane_z: f64,
        with_slip: bool,
    ) -> Result<Vec<Result<Vec<f64>, RoboticsImportError>>, RoboticsImportError> {
        if nx == 0 || ny == 0 {
            return Err(RoboticsImportError::InvalidParameter {
                field: "tactile_patch",
                detail: "flat tactile patch resolution nx and ny must be >= 1".to_owned(),
            });
        }
        if !(half_x.is_finite() && half_y.is_finite() && plane_z.is_finite())
            || half_x < 0.0
            || half_y < 0.0
        {
            return Err(RoboticsImportError::InvalidParameter {
                field: "tactile_patch",
                detail: "flat tactile patch extents/plane_z must be finite with half_x,half_y >= 0"
                    .to_owned(),
            });
        }
        let task = SceneBatchTask::EvaluateFlatTactilePatchAtSite {
            site_name: site_name.to_owned(),
            nx,
            ny,
            half_x,
            half_y,
            plane_z,
            with_slip,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_vec_f64)
            .collect())
    }

    /// Render selected multi-channel VLA/RL vision buffers (`DEPTH`, `DISTANCE`,
    /// `NORMAL`, `SEGMENTATION`, `RGB`) in parallel across every non-quarantined
    /// environment from named MJCF `<camera>`.
    ///
    /// Guarantees `0`-ULP bit-exact parity across `1` vs `N` workers. Read-only
    /// lookup errors (e.g. unknown camera name) return `Err` for the affected
    /// environment without quarantining healthy environments.
    #[allow(clippy::too_many_arguments)]
    pub fn render_camera_channels_all(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<Vec<Result<CameraFrame, RoboticsImportError>>, RoboticsImportError> {
        validate_batch_camera_params(width, height, cutoff_m)?;
        let task = SceneBatchTask::RenderCameraChannels {
            camera_name: camera_name.to_owned(),
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_camera_frame)
            .collect())
    }

    /// Render a rectified stereo camera pair (`±0.5 * ipd_m` along each camera's
    /// live `+X` right axis) in parallel across every non-quarantined environment.
    ///
    /// Guarantees `0`-ULP bit-exact parity across `1` vs `N` workers.
    #[allow(clippy::too_many_arguments)]
    pub fn render_stereo_camera_all(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<Vec<Result<StereoCameraPair, RoboticsImportError>>, RoboticsImportError> {
        validate_batch_camera_params(width, height, cutoff_m)?;
        let task = SceneBatchTask::RenderStereoCamera {
            camera_name: camera_name.to_owned(),
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_stereo_pair)
            .collect())
    }

    /// Fused single-barrier vectorized VLA/RL rollout step: advance physics by
    /// `dt_s` under `ctrls`, evaluate all declared proprioceptive/exteroceptive
    /// sensors, and render multi-channel vision from named `<camera>` in one
    /// persistent worker-pool dispatch.
    ///
    /// Guarantees `0`-ULP bit-exact parity across `1` vs `N` workers. Checks
    /// camera presence prior to stepping so a misspelled camera name refuses
    /// without mutating or quarantining healthy environments.
    #[allow(clippy::too_many_arguments)]
    pub fn step_ctrl_observe_and_render_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<
        Vec<Result<(WorldStepReport, Vec<f64>, CameraFrame), RoboticsImportError>>,
        RoboticsImportError,
    > {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!("expected {} control vectors, got {}", self.env_count(), ctrls.len()),
            });
        }
        validate_batch_camera_params(width, height, cutoff_m)?;
        let task = SceneBatchTask::StepCtrlObserveAndRender {
            dt_s,
            ctrls: ctrls.to_vec(),
            camera_name: camera_name.to_owned(),
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_step_observe_and_render)
            .collect())
    }

    /// Fused single-barrier mobile-manipulation / teleop VLA rollout step: update
    /// per-environment named mocap poses (`mocap_updates[env_id]`), advance physics
    /// by `dt_s` under `ctrls`, evaluate all declared sensors, and render the
    /// requested multi-channel vision [`CameraFrame`] from `camera_name` in one
    /// worker-pool dispatch.
    ///
    /// Camera presence is validated prior to mutating mocap poses or stepping, so a
    /// misspelled `camera_name` fails cleanly without mutating or quarantining any
    /// environment.
    #[allow(clippy::too_many_arguments)]
    pub fn step_mocap_ctrl_observe_and_render_all(
        &mut self,
        dt_s: f64,
        mocap_updates: &[Vec<(String, Se3)>],
        ctrls: &[Vec<f64>],
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<
        Vec<Result<(WorldStepReport, Vec<f64>, CameraFrame), RoboticsImportError>>,
        RoboticsImportError,
    > {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if mocap_updates.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "mocap_updates",
                detail: format!(
                    "expected {} mocap update lists, got {}",
                    self.env_count(),
                    mocap_updates.len()
                ),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!(
                    "expected {} control vectors, got {}",
                    self.env_count(),
                    ctrls.len()
                ),
            });
        }
        validate_batch_camera_params(width, height, cutoff_m)?;
        let task = SceneBatchTask::StepMocapCtrlObserveAndRender {
            dt_s,
            mocap_updates: mocap_updates.to_vec(),
            ctrls: ctrls.to_vec(),
            camera_name: camera_name.to_owned(),
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_step_observe_and_render)
            .collect())
    }

    /// Evaluate the live world-frame pose of named articulated or `fusestatic`-welded
    /// body `body_name` in parallel across every non-quarantined environment (non-mutating;
    /// query errors do not quarantine environments).
    pub fn body_poses_by_name_all(
        &mut self,
        body_name: &str,
    ) -> Vec<Result<Se3, RoboticsImportError>> {
        let task = SceneBatchTask::BodyPosesByName {
            body_name: body_name.to_owned(),
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_pose)
            .collect()
    }

    /// Evaluate the live world-frame pose of named MJCF `<site>` `site_name` in parallel
    /// across every non-quarantined environment.
    pub fn site_poses_by_name_all(
        &mut self,
        site_name: &str,
    ) -> Vec<Result<Se3, RoboticsImportError>> {
        let task = SceneBatchTask::SitePosesByName {
            site_name: site_name.to_owned(),
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_pose)
            .collect()
    }

    /// Compute the exact world-aligned `6 × nv` spatial Jacobian (`[v_w; ω_w] = J * qvel`)
    /// of named `<site>` `site_name` in parallel across every non-quarantined environment
    /// for batched Operational-Space / Whole-Body Control policies.
    pub fn site_jacobians_by_name_all(
        &mut self,
        site_name: &str,
    ) -> Vec<Result<SpatialJacobian, RoboticsImportError>> {
        let task = SceneBatchTask::SiteJacobiansByName {
            site_name: site_name.to_owned(),
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_jacobian)
            .collect()
    }

    /// Compute the dense symmetric row-major `nv × nv` joint-space mass matrix `M(q)`
    /// (including joint armature and reflected spatial-tendon inertia) in parallel across
    /// every non-quarantined environment.
    pub fn full_mass_matrices_all(&mut self) -> Vec<Result<Vec<f64>, RoboticsImportError>> {
        let task = SceneBatchTask::FullMassMatrices {
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_vec_f64)
            .collect()
    }

    /// Compute the Coriolis, centrifugal, gravitational, and reflected-tendon bias vector
    /// `C(q, q̇) q̇ + g(q)` (`len == nv`) in parallel across every non-quarantined environment.
    pub fn bias_forces_all(&mut self) -> Vec<Result<Vec<f64>, RoboticsImportError>> {
        let task = SceneBatchTask::BiasForces {
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_vec_f64)
            .collect()
    }

    /// Evaluate smooth Recursive Newton–Euler inverse dynamics `τ = M(q) q̈ + C(q, q̇) q̇ + g(q)`
    /// in parallel across every non-quarantined environment for per-environment target
    /// accelerations `qaccs[env_id]`.
    pub fn inverse_dynamics_rne_all(
        &mut self,
        qaccs: &[Vec<f64>],
    ) -> Result<Vec<Result<Vec<f64>, RoboticsImportError>>, RoboticsImportError> {
        if qaccs.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "qaccs",
                detail: format!(
                    "expected {} qacc vectors, got {}",
                    self.env_count(),
                    qaccs.len()
                ),
            });
        }
        let task = SceneBatchTask::InverseDynamicsRne {
            qaccs: qaccs.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_vec_f64)
            .collect())
    }

    /// Compute non-mutating discrete-time finite-difference state-transition
    /// Jacobians `(A, B [, C, D])` (MuJoCo `mjd_transitionFD`) in parallel across
    /// every non-quarantined environment (e.g., knot points along a trajectory for
    /// batched iLQR / DDP / MPC).
    ///
    /// Strictly non-mutating and `0`-ULP bit-identical across worker counts;
    /// per-environment parameter/validation errors do not quarantine the env.
    pub fn transition_fd_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
        config: TransitionFdConfig,
    ) -> Result<Vec<Result<TransitionLinearization, RoboticsImportError>>, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("transition_fd_all dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if !(config.eps.is_finite() && config.eps > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "eps",
                detail: format!(
                    "transition_fd_all eps must be finite and > 0, got {}",
                    config.eps
                ),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!(
                    "expected {} control vectors, got {}",
                    self.env_count(),
                    ctrls.len()
                ),
            });
        }
        let task = SceneBatchTask::TransitionFd {
            dt_s,
            ctrls: ctrls.to_vec(),
            config,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_transition_fd)
            .collect())
    }

    /// Compute non-mutating contact-consistent discrete inverse-dynamics
    /// finite-difference Jacobians `(DfDq, DfDv, DfDa [, DsDq, DsDv, DsDa])`
    /// (MuJoCo `mjd_inverseFD`) in parallel across every non-quarantined
    /// environment for direct collocation and batched system identification.
    ///
    /// Strictly non-mutating and `0`-ULP bit-identical across worker counts;
    /// per-environment parameter/validation errors do not quarantine the env.
    pub fn inverse_fd_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
        qaccs: &[Vec<f64>],
        config: InverseFdConfig,
    ) -> Result<Vec<Result<InverseDynamicsJacobians, RoboticsImportError>>, RoboticsImportError>
    {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("inverse_fd_all dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if !(config.eps.is_finite() && config.eps > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "eps",
                detail: format!("inverse_fd_all eps must be finite and > 0, got {}", config.eps),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!(
                    "expected {} control vectors, got {}",
                    self.env_count(),
                    ctrls.len()
                ),
            });
        }
        if qaccs.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "qaccs",
                detail: format!(
                    "expected {} qacc vectors, got {}",
                    self.env_count(),
                    qaccs.len()
                ),
            });
        }
        let task = SceneBatchTask::InverseFd {
            dt_s,
            ctrls: ctrls.to_vec(),
            qaccs: qaccs.to_vec(),
            config,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_inverse_fd)
            .collect())
    }

    /// Extract six-stage Level-2 batched GPU (`f32`) ↔ CPU (`f64`) referee parity
    /// snapshots ([`WorldParitySnapshot`], MuJoCo M1) in parallel across every
    /// non-quarantined environment without advancing committed scene state.
    pub fn extract_forward_snapshot_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
    ) -> Result<Vec<Result<WorldParitySnapshot, RoboticsImportError>>, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!(
                    "extract_forward_snapshot_all dt_s must be finite and > 0, got {dt_s}"
                ),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!(
                    "expected {} control vectors, got {}",
                    self.env_count(),
                    ctrls.len()
                ),
            });
        }
        let task = SceneBatchTask::ExtractForwardSnapshot {
            dt_s,
            ctrls: ctrls.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_parity_snapshot)
            .collect())
    }

    /// Run non-mutating algebraic forward-vs-inverse consistency self-checks
    /// ([`WorldFwdInvAudit`], MuJoCo `mj_fwdinv`) in parallel across every
    /// non-quarantined environment under `ctrls[env_id]` within `tolerance`.
    pub fn check_fwdinv_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
        tolerance: f64,
    ) -> Result<Vec<Result<WorldFwdInvAudit, RoboticsImportError>>, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("check_fwdinv_all dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        if !(tolerance.is_finite() && tolerance >= 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "tolerance",
                detail: format!(
                    "check_fwdinv_all tolerance must be finite and >= 0, got {tolerance}"
                ),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!(
                    "expected {} control vectors, got {}",
                    self.env_count(),
                    ctrls.len()
                ),
            });
        }
        let task = SceneBatchTask::CheckFwdInv {
            dt_s,
            ctrls: ctrls.to_vec(),
            tolerance,
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_fwdinv_audit)
            .collect())
    }

    /// Reset every environment in parallel to its neutral state and clear quarantine on success.
    pub fn reset_to_neutral_all(&mut self) -> Vec<Result<(), RoboticsImportError>> {
        self.dispatch(SceneBatchTask::ResetNeutralAll)
            .into_iter()
            .map(SceneBatchOutcome::into_unit)
            .collect()
    }

    /// Reset every environment in parallel to its named `<keyframe>` and clear quarantine on success.
    pub fn reset_to_keyframe_all(
        &mut self,
        keyframe_names: &[&str],
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if keyframe_names.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "keyframe_names",
                detail: format!(
                    "expected {} keyframe names, got {}",
                    self.env_count(),
                    keyframe_names.len()
                ),
            });
        }
        let task = SceneBatchTask::ResetKeyframeAll {
            names: keyframe_names.iter().map(|&s| s.to_owned()).collect(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_unit)
            .collect())
    }

    /// Reset ONLY the listed `env_indices` to neutral (leaving all other running
    /// environments untouched) and clear quarantine on every reset environment.
    pub fn reset_subset_to_neutral(
        &mut self,
        env_indices: &[usize],
    ) -> Result<(), RoboticsImportError> {
        let n = self.env_count();
        for &env_id in env_indices {
            if env_id >= n {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "env_indices",
                    detail: format!("env_id {env_id} out of range (env_count={n})"),
                });
            }
        }
        for &env_id in env_indices {
            let mut guard = self.shared.scenes[env_id]
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.reset_to_neutral()?;
            self.quarantined[env_id] = false;
        }
        Ok(())
    }

    /// Reset ONLY the listed `(env_id, keyframe_name)` environments (leaving all other
    /// running environments untouched) and clear quarantine on every reset environment.
    pub fn reset_subset_to_keyframe(
        &mut self,
        resets: &[(usize, &str)],
    ) -> Result<(), RoboticsImportError> {
        let n = self.env_count();
        for &(env_id, _) in resets {
            if env_id >= n {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "resets",
                    detail: format!("env_id {env_id} out of range (env_count={n})"),
                });
            }
        }
        for &(env_id, kf_name) in resets {
            let mut guard = self.shared.scenes[env_id]
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.reset_to_keyframe(kf_name)?;
            self.quarantined[env_id] = false;
        }
        Ok(())
    }

    /// Capture full checkpoints (world + stateful actuator activations) for every environment.
    #[must_use]
    pub fn checkpoint_full_all(&self) -> Vec<RoboticsSceneCheckpoint> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let guard = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.checkpoint_full()
            })
            .collect()
    }

    /// Restore every environment in parallel from full checkpoints and clear quarantine on success.
    pub fn restore_full_all(
        &mut self,
        checkpoints: &[RoboticsSceneCheckpoint],
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if checkpoints.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "checkpoints",
                detail: format!(
                    "expected {} checkpoints, got {}",
                    self.env_count(),
                    checkpoints.len()
                ),
            });
        }
        let task = SceneBatchTask::RestoreFullAll {
            checkpoints: checkpoints.to_vec(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_unit)
            .collect())
    }

    /// Apply per-environment physical [`DomainRandomizationSpec`] overrides in parallel
    /// across all `env_count` environments on the persistent worker pool.
    ///
    /// Each environment's overrides execute atomically (rolling back cleanly on any
    /// unknown name or invalid value without quarantining healthy environments).
    /// Quarantined environments are refused without mutating state.
    pub fn apply_domain_randomization_all(
        &mut self,
        specs: &[DomainRandomizationSpec],
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if specs.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "specs",
                detail: format!(
                    "expected {} domain randomization specs, got {}",
                    self.env_count(),
                    specs.len()
                ),
            });
        }
        let task = SceneBatchTask::ApplyDomainRandomization {
            specs: specs.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(SceneBatchOutcome::into_unit)
            .collect())
    }

    /// Update per-environment world gravity `[gx, gy, gz]` `[m/s^2]` in parallel across
    /// all `env_count` environments.
    pub fn set_gravity_all(
        &mut self,
        gravities: &[[f64; 3]],
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if gravities.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "gravities",
                detail: format!(
                    "expected {} gravity vectors, got {}",
                    self.env_count(),
                    gravities.len()
                ),
            });
        }
        let specs: Vec<DomainRandomizationSpec> = gravities
            .iter()
            .map(|&g| DomainRandomizationSpec::default().with_gravity(g))
            .collect();
        self.apply_domain_randomization_all(&specs)
    }

    /// Update per-environment ambient [`FluidMedium`] (density, viscosity, wind) in
    /// parallel across all `env_count` environments.
    pub fn set_fluid_medium_all(
        &mut self,
        mediums: &[FluidMedium],
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if mediums.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "mediums",
                detail: format!(
                    "expected {} fluid mediums, got {}",
                    self.env_count(),
                    mediums.len()
                ),
            });
        }
        let specs: Vec<DomainRandomizationSpec> = mediums
            .iter()
            .map(|&m| DomainRandomizationSpec::default().with_fluid_medium(m))
            .collect();
        self.apply_domain_randomization_all(&specs)
    }

    /// Attach an electromechanical [`DrivetrainSpec`] onto a named joint or body across all
    /// `env_count` environments (validating `spec` and joint resolution upfront so no partial
    /// topology mismatch can arise).
    pub fn add_joint_drivetrain_by_name_all(
        &mut self,
        joint_or_body_name: &str,
        spec: DrivetrainSpec,
    ) -> Result<Vec<usize>, RoboticsImportError> {
        spec.validate()
            .map_err(crate::robotics_world::RoboticsWorldError::Drivetrain)?;
        // Pre-validate joint/body resolution, scalar 1-DoF joint admissibility, AND
        // `spec.initial_state(q, qd)` on EVERY environment before mutating any of them.
        for lock in &self.shared.scenes {
            let sc = lock
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let link_index = sc
                .joint_link_by_name
                .get(joint_or_body_name)
                .or_else(|| sc.link_index_by_name.get(joint_or_body_name))
                .copied()
                .ok_or_else(|| RoboticsImportError::UnresolvedContactReference {
                    context: "add_joint_drivetrain_by_name_all",
                    name: joint_or_body_name.to_owned(),
                })?;
            let model = sc.world.model();
            if !model.links()[link_index].joint().is_scalar() {
                return Err(crate::robotics_world::RoboticsWorldError::Invalid(
                    "add_joint_drivetrain requires a scalar 1-DoF joint (Revolute, Prismatic, or Helical)",
                )
                .into());
            }
            let qi = model.qpos_adr(link_index).ok_or(
                crate::robotics_world::RoboticsWorldError::Invalid(
                    "drivetrain link missing qpos index",
                ),
            )?;
            let vi = model.dof_index(link_index).ok_or(
                crate::robotics_world::RoboticsWorldError::Invalid(
                    "drivetrain link missing dof index",
                ),
            )?;
            spec.initial_state(sc.world.qpos()[qi], sc.world.qvel()[vi])
                .map_err(crate::robotics_world::RoboticsWorldError::Drivetrain)?;
        }
        let mut ids = Vec::with_capacity(self.shared.scenes.len());
        for lock in &self.shared.scenes {
            let mut sc = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            ids.push(sc.add_joint_drivetrain_by_name(joint_or_body_name, spec)?);
        }
        Ok(ids)
    }

    /// Attach a canonical real-world actuator preset by name (see
    /// [`DrivetrainSpec::from_preset_name`]) onto a named joint or body across all
    /// `env_count` environments.
    pub fn add_joint_drivetrain_preset_by_name_all(
        &mut self,
        joint_or_body_name: &str,
        preset_name: &str,
    ) -> Result<Vec<usize>, RoboticsImportError> {
        let spec = DrivetrainSpec::from_preset_name(preset_name).ok_or_else(|| {
            RoboticsImportError::InvalidParameter {
                field: "preset_name",
                detail: format!("unknown drivetrain preset {preset_name:?}"),
            }
        })?;
        self.add_joint_drivetrain_by_name_all(joint_or_body_name, spec)
    }

    /// Set the persistent [`DrivetrainCommand`] for drivetrain `idx` across all `env_count`
    /// environments (quarantined environments are refused without mutation).
    pub fn set_drivetrain_command_all(
        &mut self,
        idx: usize,
        commands: &[DrivetrainCommand],
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if commands.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "commands",
                detail: format!(
                    "expected {} drivetrain commands, got {}",
                    self.env_count(),
                    commands.len()
                ),
            });
        }
        let mut out = Vec::with_capacity(self.env_count());
        for (env_id, lock) in self.shared.scenes.iter().enumerate() {
            if self.quarantined[env_id] {
                out.push(Err(quarantined_err()));
                continue;
            }
            let mut sc = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            out.push(sc.set_drivetrain_command(idx, commands[env_id]).map_err(Into::into));
        }
        Ok(out)
    }

    /// Set all persistent [`DrivetrainCommand`]s for every environment in one call
    /// (for vectorized RL control loops).
    pub fn set_drivetrain_commands_all(
        &mut self,
        per_env_commands: &[Vec<DrivetrainCommand>],
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if per_env_commands.len() != self.env_count() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "per_env_commands",
                detail: format!(
                    "expected {} per-env drivetrain command vectors, got {}",
                    self.env_count(),
                    per_env_commands.len()
                ),
            });
        }
        let mut out = Vec::with_capacity(self.env_count());
        for (env_id, lock) in self.shared.scenes.iter().enumerate() {
            if self.quarantined[env_id] {
                out.push(Err(quarantined_err()));
                continue;
            }
            let mut sc = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cmds = &per_env_commands[env_id];
            if cmds.len() != sc.drivetrain_count() {
                out.push(Err(RoboticsImportError::InvalidParameter {
                    field: "drivetrain_commands",
                    detail: format!(
                        "env {env_id} expected {} drivetrain commands, got {}",
                        sc.drivetrain_count(),
                        cmds.len()
                    ),
                }));
                continue;
            }
            let mut env_res = Ok(());
            // Validate all commands upfront so an invalid later entry never leaves partial mutations.
            for &cmd in cmds {
                if cmd.validate().is_err() {
                    env_res = Err(RoboticsImportError::InvalidParameter {
                        field: "drivetrain_commands",
                        detail: format!(
                            "env {env_id} drivetrain command must be finite with nonnegative PD gains"
                        ),
                    });
                    break;
                }
            }
            if env_res.is_ok() {
                for (idx, &cmd) in cmds.iter().enumerate() {
                    if let Err(err) = sc.set_drivetrain_command(idx, cmd) {
                        env_res = Err(err.into());
                        break;
                    }
                }
            }
            out.push(env_res);
        }
        Ok(out)
    }

    /// Snapshot live [`DrivetrainState`]s across all `env_count` environments.
    #[must_use]
    pub fn drivetrain_states_all(&self) -> Vec<Vec<DrivetrainState>> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let sc = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (0..sc.drivetrain_count())
                    .filter_map(|i| sc.drivetrain_state(i))
                    .collect()
            })
            .collect()
    }

    /// Snapshot last committed [`DrivetrainStepReceipt`]s across all `env_count` environments.
    #[must_use]
    pub fn last_drivetrain_receipts_all(&self) -> Vec<Vec<Option<DrivetrainStepReceipt>>> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let sc = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (0..sc.drivetrain_count())
                    .map(|i| sc.last_drivetrain_receipt(i))
                    .collect()
            })
            .collect()
    }

    /// Attach or replace a shared battery pack / regenerative DC bus ([`SharedDcBusSpec`])
    /// initialized at `initial_soc_fraction` in `[0, 1]` across all `env_count` environments
    /// (validating `spec` and `initial_soc_fraction` upfront so zero partial mutations occur).
    pub fn set_shared_dc_bus_all(
        &mut self,
        spec: SharedDcBusSpec,
        initial_soc_fraction: f64,
    ) -> Result<(), RoboticsImportError> {
        let _ = spec
            .initial_state(initial_soc_fraction)
            .map_err(crate::robotics_world::RoboticsWorldError::Drivetrain)?;
        for lock in &self.shared.scenes {
            let mut sc = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            sc.set_shared_dc_bus(spec, initial_soc_fraction)?;
        }
        Ok(())
    }

    /// Attach a canonical humanoid battery pack preset (`"optimus_52v_pack"`,
    /// `"unitree_g1_48v_pack"`) initialized at `initial_soc_fraction` across all environments.
    pub fn set_shared_dc_bus_preset_all(
        &mut self,
        preset_name: &str,
        initial_soc_fraction: f64,
    ) -> Result<(), RoboticsImportError> {
        let spec = SharedDcBusSpec::from_preset_name(preset_name).ok_or_else(|| {
            RoboticsImportError::InvalidParameter {
                field: "preset_name",
                detail: format!("unknown shared DC bus preset {preset_name:?}"),
            }
        })?;
        self.set_shared_dc_bus_all(spec, initial_soc_fraction)
    }

    /// Snapshot live [`SharedDcBusState`] across all `env_count` environments.
    #[must_use]
    pub fn shared_dc_bus_states_all(&self) -> Vec<Option<SharedDcBusState>> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let sc = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                sc.shared_dc_bus_state()
            })
            .collect()
    }

    /// Snapshot last committed [`SharedDcBusReceipt`] across all `env_count` environments.
    #[must_use]
    pub fn last_shared_dc_bus_receipts_all(&self) -> Vec<Option<SharedDcBusReceipt>> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let sc = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                sc.last_shared_dc_bus_receipt()
            })
            .collect()
    }

    fn dispatch(&mut self, task: SceneBatchTask) -> Vec<SceneBatchOutcome> {
        let n = self.shared.scenes.len();
        let outcomes = if self.workers.is_empty() {
            let mut local = Vec::with_capacity(n);
            for env_id in 0..n {
                local.push(execute_one(&self.shared.scenes[env_id], env_id, &task));
            }
            local
        } else {
            {
                let mut slot = self
                    .shared
                    .task
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *slot = Some(Arc::new(task));
            }
            self.shared.dispatches.fetch_add(1, Ordering::Relaxed);
            self.shared
                .remaining_workers
                .store(self.workers.len(), Ordering::Release);
            let next_gen = self.shared.generation.load(Ordering::Relaxed).wrapping_add(1);
            self.shared.generation.store(next_gen, Ordering::SeqCst);

            if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
                let _guard = self
                    .shared
                    .park_mu
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                self.shared.start_cv.notify_all();
            }

            wait_for_workers_done(&self.shared);

            {
                let mut slot = self
                    .shared
                    .task
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *slot = None;
            }

            let mut collected = Vec::with_capacity(n);
            for w_out in &self.shared.worker_outcomes {
                let mut guard = w_out
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                collected.extend(guard.drain(..));
            }
            debug_assert_eq!(collected.len(), n);
            collected
        };
        for (idx, outcome) in outcomes.iter().enumerate() {
            if let Some(q) = outcome.quarantine_update() {
                self.quarantined[idx] = q;
            }
        }
        outcomes
    }

    /// Backing storage mode of this batch (`BatchStorageMode::Persistent`).
    #[must_use]
    pub const fn storage_mode(&self) -> BatchStorageMode {
        BatchStorageMode::Persistent
    }

    /// Flat packed state dimension `[time_s | world_state_vector]` of environment `0`
    /// (`0` when `env_count() == 0`).
    #[must_use]
    pub fn state_dim(&self) -> usize {
        self.shared.scenes.first().map_or(0, |lock| {
            lock.read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .flat_state_len()
        })
    }

    /// Control input dimension (`actuators.len()`) of environment `0`
    /// (`0` when `env_count() == 0`).
    #[must_use]
    pub fn ctrl_dim(&self) -> usize {
        self.shared.scenes.first().map_or(0, |lock| {
            lock.read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .actuators
                .len()
        })
    }

    /// Pack all `env_count` environments into a contiguous row-major `(nsim, state_dim)`
    /// buffer `[time_s | qpos | qvel | plastic | drivetrains | shared_dc_bus]`.
    pub fn pack_states_flat_into(&self, states_out: &mut [f64]) -> Result<(), RoboticsImportError> {
        let n = self.env_count();
        let sdim = self.state_dim();
        let expected = n.saturating_mul(sdim);
        if states_out.len() != expected {
            return Err(RoboticsImportError::InvalidParameter {
                field: "states_out",
                detail: format!("expected flat states length {expected}, got {}", states_out.len()),
            });
        }
        if n == 0 || sdim == 0 {
            return Ok(());
        }
        for (i, chunk) in states_out.chunks_exact_mut(sdim).enumerate() {
            let sc = self.shared.scenes[i]
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            sc.pack_flat_state_into(chunk)?;
        }
        Ok(())
    }

    /// Restore all `env_count` environments from a contiguous row-major `(nsim, state_dim)`
    /// buffer packed by [`Self::pack_states_flat_into`], clearing quarantine on restored envs.
    pub fn restore_states_flat(&mut self, states_in: &[f64]) -> Result<(), RoboticsImportError> {
        let n = self.env_count();
        let sdim = self.state_dim();
        let expected = n.saturating_mul(sdim);
        if states_in.len() != expected {
            return Err(RoboticsImportError::InvalidParameter {
                field: "states_in",
                detail: format!("expected flat states length {expected}, got {}", states_in.len()),
            });
        }
        if n == 0 || sdim == 0 {
            return Ok(());
        }
        for (i, chunk) in states_in.chunks_exact(sdim).enumerate() {
            let mut sc = self.shared.scenes[i]
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            sc.restore_flat_state(chunk)?;
            self.quarantined[i] = false;
        }
        Ok(())
    }

    /// Phase 1 of persistent split stepping (`mj_step1`): compute FK and collision
    /// detection across all non-quarantined environments in parallel via
    /// [`fs_exec::parallel_for_steal`]. Follow with [`Self::step2_continue_all`].
    pub fn step1_all(
        &mut self,
        dt_s: f64,
    ) -> Result<Vec<Result<(), RoboticsImportError>>, RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("step1_all timestep must be finite and > 0, got {dt_s}"),
            });
        }
        let n = self.env_count();
        let results: Vec<Mutex<Option<Result<(), RoboticsImportError>>>> =
            (0..n).map(|_| Mutex::new(None)).collect();
        let scenes = &self.shared.scenes;
        let quarantined = &self.quarantined;
        let threads = self.workers.len().max(1);
        fs_exec::parallel_for_steal(threads, n, |_wid, i| {
            let out = if quarantined[i] {
                Err(RoboticsImportError::InvalidParameter {
                    field: "env",
                    detail: QUARANTINED_MSG.to_owned(),
                })
            } else {
                let mut sc = scenes[i]
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match catch_unwind(AssertUnwindSafe(|| sc.step1(dt_s).map(|_| ()))) {
                    Ok(res) => res,
                    Err(_) => Err(RoboticsImportError::InvalidParameter {
                        field: "env",
                        detail: PANIC_MSG.to_owned(),
                    }),
                }
            };
            *results[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(out);
        });
        let mut collected = Vec::with_capacity(n);
        for (i, slot) in results.into_iter().enumerate() {
            let res = slot
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .expect("every env ran");
            if res.is_err() && !self.quarantined[i] {
                self.quarantined[i] = true;
            }
            collected.push(res);
        }
        Ok(collected)
    }

    /// Phase 2 of persistent split stepping (`mj_step2` continuation after [`Self::step1_all`]):
    /// apply per-env controls `ctrls` and optional superposed external generalized forces
    /// `extra_qfrc` (waking sleeping trees when `extra_qfrc != 0` per MuJoCo `batch.cc:870-871`),
    /// solve constrained dynamics, and commit state in parallel via [`fs_exec::parallel_for_steal`].
    pub fn step2_continue_all(
        &mut self,
        ctrls: &[&[f64]],
        extra_qfrc: Option<&[&[f64]]>,
    ) -> Result<Vec<Result<WorldStepReport, RoboticsImportError>>, RoboticsImportError> {
        let n = self.env_count();
        if ctrls.len() != n {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrls",
                detail: format!("expected {n} control vectors, got {}", ctrls.len()),
            });
        }
        if let Some(qfrcs) = extra_qfrc
            && qfrcs.len() != n
        {
            return Err(RoboticsImportError::InvalidParameter {
                field: "extra_qfrc",
                detail: format!("expected {n} external force vectors, got {}", qfrcs.len()),
            });
        }
        let results: Vec<Mutex<Option<Result<WorldStepReport, RoboticsImportError>>>> =
            (0..n).map(|_| Mutex::new(None)).collect();
        let scenes = &self.shared.scenes;
        let quarantined = &self.quarantined;
        let threads = self.workers.len().max(1);
        fs_exec::parallel_for_steal(threads, n, |_wid, i| {
            let out = if quarantined[i] {
                Err(RoboticsImportError::InvalidParameter {
                    field: "env",
                    detail: QUARANTINED_MSG.to_owned(),
                })
            } else {
                let mut sc = scenes[i]
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let qfrc = extra_qfrc.map_or(&[][..], |q| q[i]);
                match catch_unwind(AssertUnwindSafe(|| {
                    sc.step2_ctrl_with_external_qfrc(ctrls[i], qfrc, &[])
                })) {
                    Ok(res) => res,
                    Err(_) => Err(RoboticsImportError::InvalidParameter {
                        field: "env",
                        detail: PANIC_MSG.to_owned(),
                    }),
                }
            };
            *results[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(out);
        });
        let mut collected = Vec::with_capacity(n);
        for (i, slot) in results.into_iter().enumerate() {
            let res = slot
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .expect("every env ran");
            if res.is_err() && !self.quarantined[i] {
                self.quarantined[i] = true;
            }
            collected.push(res);
        }
        Ok(collected)
    }

    /// Advance all `env_count` persistent environments by one substep `dt_s` from a
    /// contiguous row-major `(nsim, nu)` control slice, optionally packing updated
    /// `(nsim, state_dim)` flat states into `states_out`, dispatched via work-stealing
    /// [`fs_exec::parallel_for_steal`].
    pub fn step_ctrl_flat_into(
        &mut self,
        dt_s: f64,
        ctrl_flat: &[f64],
        states_out: Option<&mut [f64]>,
        reports_out: &mut [Result<WorldStepReport, RoboticsImportError>],
    ) -> Result<(), RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("step_ctrl_flat_into timestep must be finite and > 0, got {dt_s}"),
            });
        }
        let n = self.env_count();
        let nu = self.ctrl_dim();
        let sdim = self.state_dim();
        if reports_out.len() != n {
            return Err(RoboticsImportError::InvalidParameter {
                field: "reports_out",
                detail: format!("expected {n} report slots, got {}", reports_out.len()),
            });
        }
        let expected_ctrl = n.saturating_mul(nu);
        if ctrl_flat.len() != expected_ctrl {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrl_flat",
                detail: format!("expected flat ctrl length {expected_ctrl}, got {}", ctrl_flat.len()),
            });
        }
        if let Some(ref st_out) = states_out {
            let expected_st = n.saturating_mul(sdim);
            if st_out.len() != expected_st {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "states_out",
                    detail: format!(
                        "expected flat states_out length {expected_st}, got {}",
                        st_out.len()
                    ),
                });
            }
        }
        if n == 0 {
            return Ok(());
        }
        let report_slots: Vec<Mutex<&mut Result<WorldStepReport, RoboticsImportError>>> =
            reports_out.iter_mut().map(Mutex::new).collect();
        let state_slots: Option<Vec<Mutex<&mut [f64]>>> = states_out.map(|buf| {
            buf.chunks_exact_mut(sdim)
                .map(Mutex::new)
                .collect()
        });
        let failed: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
        let scenes = &self.shared.scenes;
        let quarantined = &self.quarantined;
        let threads = self.workers.len().max(1);

        fs_exec::parallel_for_steal(threads, n, |_wid, i| {
            let ctrl = &ctrl_flat[i * nu..(i + 1) * nu];
            let res = if quarantined[i] {
                Err(RoboticsImportError::InvalidParameter {
                    field: "env",
                    detail: QUARANTINED_MSG.to_owned(),
                })
            } else {
                let mut sc = scenes[i]
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let step_res = match catch_unwind(AssertUnwindSafe(|| sc.step_ctrl(dt_s, ctrl))) {
                    Ok(r) => r,
                    Err(_) => Err(RoboticsImportError::InvalidParameter {
                        field: "env",
                        detail: PANIC_MSG.to_owned(),
                    }),
                };
                if step_res.is_ok()
                    && let Some(ref s_slots) = state_slots
                {
                    let mut dst = s_slots[i]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Err(pack_err) = sc.pack_flat_state_into(&mut dst) {
                        failed[i].store(true, Ordering::Relaxed);
                        **report_slots[i]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Err(pack_err);
                        return;
                    }
                }
                step_res
            };
            if res.is_err() && !quarantined[i] {
                failed[i].store(true, Ordering::Relaxed);
            }
            **report_slots[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = res;
        });

        for i in 0..n {
            if failed[i].load(Ordering::Relaxed) {
                self.quarantined[i] = true;
            }
        }
        Ok(())
    }

    /// Run an `n_steps`-step parallel rollout across all `env_count` persistent
    /// environments using work-stealing [`fs_exec::parallel_for_steal`].
    ///
    /// - `ctrl_flat`: either `(nsim, nu)` (constant per-env control) or `(nsim, n_steps, nu)`
    ///   (time-varying per-step control).
    /// - `states_in`: optional `(nsim, state_dim)` initial states restored before step `0`.
    /// - `states_out`: either `(nsim, state_dim)` (final states) or `(nsim, n_steps, state_dim)`
    ///   (full trajectory).
    /// - On error or non-finite state at step `k`, latches `status_out[i].diverged_at_step = Some(k)`
    ///   and stops advancing env `i` without halting healthy sibling environments.
    #[allow(clippy::too_many_arguments)]
    pub fn rollout_flat_into(
        &mut self,
        dt_s: f64,
        n_steps: usize,
        ctrl_flat: &[f64],
        states_in: Option<&[f64]>,
        states_out: &mut [f64],
        status_out: &mut [RolloutEnvStatus],
    ) -> Result<(), RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("rollout_flat_into timestep must be finite and > 0, got {dt_s}"),
            });
        }
        let n = self.env_count();
        let nu = self.ctrl_dim();
        let sdim = self.state_dim();
        if status_out.len() != n {
            return Err(RoboticsImportError::InvalidParameter {
                field: "status_out",
                detail: format!("expected {n} status slots, got {}", status_out.len()),
            });
        }
        let per_step_ctrl = validate_rollout_ctrl_layout(n, n_steps, nu, ctrl_flat.len())?;
        let full_traj = validate_rollout_state_layout(n, n_steps, sdim, states_out.len())?;
        if let Some(s_in) = states_in {
            let expected_in = n.saturating_mul(sdim);
            if s_in.len() != expected_in {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "states_in",
                    detail: format!(
                        "expected flat states_in length {expected_in}, got {}",
                        s_in.len()
                    ),
                });
            }
        }
        if n == 0 {
            return Ok(());
        }
        let out_stride = if full_traj {
            n_steps.saturating_mul(sdim)
        } else {
            sdim
        };
        let state_slots: Vec<Mutex<&mut [f64]>> = if out_stride > 0 {
            states_out.chunks_exact_mut(out_stride).map(Mutex::new).collect()
        } else {
            Vec::new()
        };
        let status_slots: Vec<Mutex<&mut RolloutEnvStatus>> =
            status_out.iter_mut().map(Mutex::new).collect();
        let failed: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
        let restored: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
        let scenes = &self.shared.scenes;
        let quarantined = &self.quarantined;
        let threads = self.workers.len().max(1);

        fs_exec::parallel_for_steal(threads, n, |_wid, i| {
            let mut st_guard = (!state_slots.is_empty()).then(|| {
                state_slots[i]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            });
            let mut status = RolloutEnvStatus::default();
            let mut sc = scenes[i]
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut env_quarantined = quarantined[i];
            if let Some(s_in) = states_in {
                let slice_in = &s_in[i * sdim..(i + 1) * sdim];
                if let Err(err) = sc.restore_flat_state(slice_in) {
                    status.diverged_at_step = Some(0);
                    status.error = Some(err.to_string());
                    failed[i].store(true, Ordering::Relaxed);
                    **status_slots[i]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = status;
                    return;
                }
                env_quarantined = false;
                restored[i].store(true, Ordering::Relaxed);
            }
            if env_quarantined {
                status.diverged_at_step = Some(0);
                status.error = Some(QUARANTINED_MSG.to_owned());
                **status_slots[i]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = status;
                return;
            }

            let mut last_good = vec![0.0_f64; sdim];
            let _ = sc.pack_flat_state_into(&mut last_good);
            for step in 0..n_steps {
                let ctrl = if per_step_ctrl {
                    let off = (i * n_steps + step) * nu;
                    &ctrl_flat[off..off + nu]
                } else {
                    let off = i * nu;
                    &ctrl_flat[off..off + nu]
                };
                let step_res = match catch_unwind(AssertUnwindSafe(|| sc.step_ctrl(dt_s, ctrl))) {
                    Ok(r) => r,
                    Err(_) => Err(RoboticsImportError::InvalidParameter {
                        field: "env",
                        detail: PANIC_MSG.to_owned(),
                    }),
                };
                match step_res {
                    Ok(_) => {
                        if let Err(err) = sc.pack_flat_state_into(&mut last_good) {
                            status.diverged_at_step = Some(step);
                            status.error = Some(err.to_string());
                            failed[i].store(true, Ordering::Relaxed);
                            break;
                        }
                        if !last_good.iter().all(|v| v.is_finite()) {
                            status.diverged_at_step = Some(step);
                            status.error = Some("non-finite rollout state detected".to_owned());
                            failed[i].store(true, Ordering::Relaxed);
                            break;
                        }
                        status.completed_steps = step + 1;
                        if full_traj
                            && let Some(ref mut dst) = st_guard
                        {
                            dst[step * sdim..(step + 1) * sdim].copy_from_slice(&last_good);
                        }
                    }
                    Err(err) => {
                        status.diverged_at_step = Some(step);
                        status.error = Some(err.to_string());
                        failed[i].store(true, Ordering::Relaxed);
                        if full_traj
                            && let Some(ref mut dst) = st_guard
                        {
                            for rem in step..n_steps {
                                dst[rem * sdim..(rem + 1) * sdim].copy_from_slice(&last_good);
                            }
                        }
                        break;
                    }
                }
            }
            if !full_traj
                && let Some(ref mut dst) = st_guard
            {
                dst.copy_from_slice(&last_good);
            }
            **status_slots[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = status;
        });

        for i in 0..n {
            if restored[i].load(Ordering::Relaxed) {
                self.quarantined[i] = false;
            }
            if failed[i].load(Ordering::Relaxed) {
                self.quarantined[i] = true;
            }
        }
        Ok(())
    }
}

fn validate_rollout_ctrl_layout(
    n: usize,
    n_steps: usize,
    nu: usize,
    actual_len: usize,
) -> Result<bool, RoboticsImportError> {
    let const_len = n.saturating_mul(nu);
    let step_len = n.saturating_mul(n_steps).saturating_mul(nu);
    if n_steps > 1 && actual_len == step_len {
        Ok(true)
    } else if actual_len == const_len {
        Ok(false)
    } else if actual_len == step_len {
        Ok(true)
    } else {
        Err(RoboticsImportError::InvalidParameter {
            field: "ctrl_flat",
            detail: format!(
                "expected ctrl_flat length {const_len} (per-env) or {step_len} (per-step), got {actual_len}"
            ),
        })
    }
}

fn validate_rollout_state_layout(
    n: usize,
    n_steps: usize,
    sdim: usize,
    actual_len: usize,
) -> Result<bool, RoboticsImportError> {
    let final_len = n.saturating_mul(sdim);
    let traj_len = n.saturating_mul(n_steps).saturating_mul(sdim);
    if n_steps > 1 && actual_len == traj_len {
        Ok(true)
    } else if actual_len == final_len {
        Ok(false)
    } else if actual_len == traj_len {
        Ok(true)
    } else {
        Err(RoboticsImportError::InvalidParameter {
            field: "states_out",
            detail: format!(
                "expected states_out length {final_len} (final) or {traj_len} (trajectory), got {actual_len}"
            ),
        })
    }
}

/// Memory-compact `mjBatch`-grade vectorized scene batch backed by only
/// `<= 8` thread-local scratch [`LoadedRoboticsScene`] instances (`O(nthread)` memory
/// instead of `O(nsim)`) and a contiguous row-major `(nsim, state_dim)` state tensor (`O3`).
///
/// Fails closed during construction when the template requires persistent hidden state
/// (`enable_sleep == true`, stateful actuators, or mocap bodies); use
/// [`LoadedRoboticsSceneBatch`] (`BatchStorageMode::Persistent`) for those workloads.
pub struct ThreadScratchSceneBatch {
    scratch_scenes: Vec<Mutex<LoadedRoboticsScene>>,
    env_count: usize,
    num_workers: usize,
    state_dim: usize,
    ctrl_dim: usize,
    initial_state: Vec<f64>,
    states: Vec<f64>,
}

impl ThreadScratchSceneBatch {
    /// Materialize a `ThreadScratch` batch of `env_count` environments from `imported`,
    /// allocating only `num_workers.clamp(1, MAX_HYBRID_WORK_THREADS).min(env_count.max(1))`
    /// reusable scratch scenes (`<= 8` even when `env_count == 4096`).
    pub fn from_imported(
        imported: &ImportedRobotModel,
        env_count: usize,
        num_workers: usize,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        if num_workers == 0 {
            return Err(RoboticsImportError::InvalidParameter {
                field: "num_workers",
                detail: "num_workers must be >= 1".to_owned(),
            });
        }
        let template = LoadedRoboticsScene::from_imported(imported, load_opts)?;
        if template.world.config().enable_sleep {
            return Err(RoboticsImportError::InvalidParameter {
                field: "storage_mode",
                detail: "BatchStorageMode::ThreadScratch refuses enable_sleep == true; use LoadedRoboticsSceneBatch (Persistent)".to_owned(),
            });
        }
        if template.has_stateful_actuators() {
            return Err(RoboticsImportError::InvalidParameter {
                field: "storage_mode",
                detail: "BatchStorageMode::ThreadScratch refuses stateful actuators; use LoadedRoboticsSceneBatch (Persistent)".to_owned(),
            });
        }
        if template.world.mocap_count() > 0 {
            return Err(RoboticsImportError::InvalidParameter {
                field: "storage_mode",
                detail: "BatchStorageMode::ThreadScratch refuses mocap bodies; use LoadedRoboticsSceneBatch (Persistent)".to_owned(),
            });
        }
        let state_dim = template.flat_state_len();
        let ctrl_dim = template.actuators.len();
        let mut initial_state = vec![0.0_f64; state_dim];
        template.pack_flat_state_into(&mut initial_state)?;

        let pool_size = num_workers
            .clamp(1, fs_exec::MAX_HYBRID_WORK_THREADS)
            .min(env_count.max(1));
        let mut scratch_scenes = Vec::with_capacity(pool_size);
        scratch_scenes.push(Mutex::new(template));
        for _ in 1..pool_size {
            scratch_scenes.push(Mutex::new(LoadedRoboticsScene::from_imported(
                imported, load_opts,
            )?));
        }

        let mut states = Vec::with_capacity(env_count.saturating_mul(state_dim));
        for _ in 0..env_count {
            states.extend_from_slice(&initial_state);
        }
        Ok(Self {
            scratch_scenes,
            env_count,
            num_workers: pool_size,
            state_dim,
            ctrl_dim,
            initial_state,
            states,
        })
    }

    /// Parse and lower an MJCF XML string once and construct a `ThreadScratch` batch.
    pub fn from_mjcf_str(
        xml: &str,
        env_count: usize,
        num_workers: usize,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, RoboticsImportError> {
        let (imported, eff_load) = parse_and_lower_mjcf_with_assets(
            xml,
            "",
            &BTreeMap::new(),
            &BTreeMap::new(),
            &MjcfParseOptions::default(),
            import_opts,
            load_opts,
        )?;
        Self::from_imported(&imported, env_count, num_workers, &eff_load)
    }

    /// Backing storage mode (`BatchStorageMode::ThreadScratch`).
    #[must_use]
    pub const fn storage_mode(&self) -> BatchStorageMode {
        BatchStorageMode::ThreadScratch
    }

    /// Logical environment count (`nsim`).
    #[must_use]
    pub const fn env_count(&self) -> usize {
        self.env_count
    }

    /// Number of allocated scratch [`LoadedRoboticsScene`] instances (`<= 8`).
    #[must_use]
    pub fn scratch_scene_count(&self) -> usize {
        self.scratch_scenes.len()
    }

    /// Packed flat state dimension per environment (`[time_s | world_state_vector]`).
    #[must_use]
    pub const fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Control input dimension per environment (`nu`).
    #[must_use]
    pub const fn ctrl_dim(&self) -> usize {
        self.ctrl_dim
    }

    /// Borrow the contiguous row-major `(env_count, state_dim)` flat state tensor.
    #[must_use]
    pub fn states_flat(&self) -> &[f64] {
        &self.states
    }

    /// Mutably borrow the contiguous row-major `(env_count, state_dim)` flat state tensor.
    #[must_use]
    pub fn states_flat_mut(&mut self) -> &mut [f64] {
        &mut self.states
    }

    /// Reset all `env_count` flat state rows back to the template's initial state.
    pub fn reset_all_to_initial(&mut self) {
        if self.state_dim == 0 {
            return;
        }
        for chunk in self.states.chunks_exact_mut(self.state_dim) {
            chunk.copy_from_slice(&self.initial_state);
        }
    }

    /// Advance all `env_count` flat states in place by one substep `dt_s` under
    /// row-major `(nsim, nu)` controls `ctrl_flat` via work-stealing
    /// [`fs_exec::parallel_for_steal`] using only the `<= 8` thread-local scratch scenes.
    pub fn step_ctrl_flat_into(
        &mut self,
        dt_s: f64,
        ctrl_flat: &[f64],
        reports_out: &mut [Result<WorldStepReport, RoboticsImportError>],
    ) -> Result<(), RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("step_ctrl_flat_into timestep must be finite and > 0, got {dt_s}"),
            });
        }
        let n = self.env_count;
        let nu = self.ctrl_dim;
        let sdim = self.state_dim;
        if reports_out.len() != n {
            return Err(RoboticsImportError::InvalidParameter {
                field: "reports_out",
                detail: format!("expected {n} report slots, got {}", reports_out.len()),
            });
        }
        let expected_ctrl = n.saturating_mul(nu);
        if ctrl_flat.len() != expected_ctrl {
            return Err(RoboticsImportError::InvalidParameter {
                field: "ctrl_flat",
                detail: format!("expected flat ctrl length {expected_ctrl}, got {}", ctrl_flat.len()),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let state_slots: Vec<Mutex<&mut [f64]>> = self
            .states
            .chunks_exact_mut(sdim)
            .map(Mutex::new)
            .collect();
        let report_slots: Vec<Mutex<&mut Result<WorldStepReport, RoboticsImportError>>> =
            reports_out.iter_mut().map(Mutex::new).collect();
        let scratch = &self.scratch_scenes;
        let threads = self.num_workers;

        fs_exec::parallel_for_steal(threads, n, |wid, i| {
            let mut sc = scratch[wid % scratch.len()]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut st = state_slots[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ctrl = &ctrl_flat[i * nu..(i + 1) * nu];
            let res = match catch_unwind(AssertUnwindSafe(|| -> Result<WorldStepReport, RoboticsImportError> {
                sc.restore_flat_state(&st)?;
                let rep = sc.step_ctrl(dt_s, ctrl)?;
                sc.pack_flat_state_into(&mut st)?;
                Ok(rep)
            })) {
                Ok(r) => r,
                Err(_) => Err(RoboticsImportError::InvalidParameter {
                    field: "env",
                    detail: PANIC_MSG.to_owned(),
                }),
            };
            **report_slots[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = res;
        });
        Ok(())
    }

    /// Execute an `n_steps`-step parallel rollout across `env_count` environments on
    /// `<= 8` thread-local scratch scenes via [`fs_exec::parallel_for_steal`].
    ///
    /// Restores each env once into its thread-local scratch scene, executes all `n_steps`
    /// back-to-back (matching `Persistent` warmstart behavior 0-ULP bit-identically!),
    /// latches any divergence/error frame without halting sibling envs, and writes
    /// final (`nsim * state_dim`) or trajectory (`nsim * n_steps * state_dim`) states.
    #[allow(clippy::too_many_arguments)]
    pub fn rollout_flat_into(
        &mut self,
        dt_s: f64,
        n_steps: usize,
        ctrl_flat: &[f64],
        states_in: Option<&[f64]>,
        states_out: &mut [f64],
        status_out: &mut [RolloutEnvStatus],
    ) -> Result<(), RoboticsImportError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(RoboticsImportError::InvalidParameter {
                field: "dt_s",
                detail: format!("rollout_flat_into timestep must be finite and > 0, got {dt_s}"),
            });
        }
        let n = self.env_count;
        let nu = self.ctrl_dim;
        let sdim = self.state_dim;
        if status_out.len() != n {
            return Err(RoboticsImportError::InvalidParameter {
                field: "status_out",
                detail: format!("expected {n} status slots, got {}", status_out.len()),
            });
        }
        let per_step_ctrl = validate_rollout_ctrl_layout(n, n_steps, nu, ctrl_flat.len())?;
        let full_traj = validate_rollout_state_layout(n, n_steps, sdim, states_out.len())?;
        if let Some(s_in) = states_in {
            let expected_in = n.saturating_mul(sdim);
            if s_in.len() != expected_in {
                return Err(RoboticsImportError::InvalidParameter {
                    field: "states_in",
                    detail: format!(
                        "expected flat states_in length {expected_in}, got {}",
                        s_in.len()
                    ),
                });
            }
            self.states.copy_from_slice(s_in);
        }
        if n == 0 {
            return Ok(());
        }
        let out_stride = if full_traj {
            n_steps.saturating_mul(sdim)
        } else {
            sdim
        };
        let state_in_slots: Vec<Mutex<&mut [f64]>> = self
            .states
            .chunks_exact_mut(sdim)
            .map(Mutex::new)
            .collect();
        let out_slots: Vec<Mutex<&mut [f64]>> = if out_stride > 0 {
            states_out.chunks_exact_mut(out_stride).map(Mutex::new).collect()
        } else {
            Vec::new()
        };
        let status_slots: Vec<Mutex<&mut RolloutEnvStatus>> =
            status_out.iter_mut().map(Mutex::new).collect();
        let scratch = &self.scratch_scenes;
        let threads = self.num_workers;

        fs_exec::parallel_for_steal(threads, n, |wid, i| {
            let mut sc = scratch[wid % scratch.len()]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut live_st = state_in_slots[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut out_guard = (!out_slots.is_empty()).then(|| {
                out_slots[i]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            });
            let mut status = RolloutEnvStatus::default();
            if let Err(err) = sc.restore_flat_state(&live_st) {
                status.diverged_at_step = Some(0);
                status.error = Some(err.to_string());
                **status_slots[i]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = status;
                return;
            }
            let mut last_good = live_st.to_vec();
            for step in 0..n_steps {
                let ctrl = if per_step_ctrl {
                    let off = (i * n_steps + step) * nu;
                    &ctrl_flat[off..off + nu]
                } else {
                    let off = i * nu;
                    &ctrl_flat[off..off + nu]
                };
                let step_res = match catch_unwind(AssertUnwindSafe(|| sc.step_ctrl(dt_s, ctrl))) {
                    Ok(r) => r,
                    Err(_) => Err(RoboticsImportError::InvalidParameter {
                        field: "env",
                        detail: PANIC_MSG.to_owned(),
                    }),
                };
                match step_res {
                    Ok(_) => {
                        if let Err(err) = sc.pack_flat_state_into(&mut last_good) {
                            status.diverged_at_step = Some(step);
                            status.error = Some(err.to_string());
                            break;
                        }
                        if !last_good.iter().all(|v| v.is_finite()) {
                            status.diverged_at_step = Some(step);
                            status.error = Some("non-finite rollout state detected".to_owned());
                            break;
                        }
                        status.completed_steps = step + 1;
                        if full_traj
                            && let Some(ref mut dst) = out_guard
                        {
                            dst[step * sdim..(step + 1) * sdim].copy_from_slice(&last_good);
                        }
                    }
                    Err(err) => {
                        status.diverged_at_step = Some(step);
                        status.error = Some(err.to_string());
                        if full_traj
                            && let Some(ref mut dst) = out_guard
                        {
                            for rem in step..n_steps {
                                dst[rem * sdim..(rem + 1) * sdim].copy_from_slice(&last_good);
                            }
                        }
                        break;
                    }
                }
            }
            live_st.copy_from_slice(&last_good);
            if !full_traj
                && let Some(ref mut dst) = out_guard
            {
                dst.copy_from_slice(&last_good);
            }
            **status_slots[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = status;
        });
        Ok(())
    }
}

impl Drop for LoadedRoboticsSceneBatch {
    fn drop(&mut self) {
        shutdown_workers(&self.shared, &mut self.workers);
    }
}

fn wait_for_workers_done(shared: &ScenePoolShared) {
    if shared.remaining_workers.load(Ordering::Acquire) == 0 {
        return;
    }
    let spin_ns = shared.spin_before_park_ns.load(Ordering::Relaxed);
    if spin_ns > 0 {
        let start = Instant::now();
        loop {
            for _ in 0..SPIN_CHECK_STRIDE {
                if shared.remaining_workers.load(Ordering::Acquire) == 0 {
                    return;
                }
                core::hint::spin_loop();
            }
            if start.elapsed().as_nanos() >= u128::from(spin_ns) {
                break;
            }
        }
    }
    let mut guard = shared
        .park_mu
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    shared.main_parked.store(true, Ordering::SeqCst);
    let mut parked_once = false;
    while shared.remaining_workers.load(Ordering::SeqCst) > 0 {
        if !parked_once {
            shared.main_parks.fetch_add(1, Ordering::Relaxed);
            parked_once = true;
        }
        guard = shared
            .done_cv
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    shared.main_parked.store(false, Ordering::SeqCst);
}

fn shutdown_workers(shared: &ScenePoolShared, workers: &mut Vec<JoinHandle<()>>) {
    if workers.is_empty() {
        return;
    }
    shared.shutdown.store(true, Ordering::SeqCst);
    {
        let _guard = shared
            .park_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        shared.start_cv.notify_all();
    }
    for handle in workers.drain(..) {
        let _ = handle.join();
    }
}

fn worker_loop(shared: &ScenePoolShared, worker_id: usize, range: Range<usize>) {
    let _hybrid_guard = fs_exec::enter_hybrid_work_pool_scope();
    let mut seen_gen = 0u64;
    let mut local = Vec::with_capacity(range.len());
    loop {
        let mut next_gen = shared.generation.load(Ordering::Acquire);
        if next_gen == seen_gen && !shared.shutdown.load(Ordering::Acquire) {
            let spin_ns = shared.spin_before_park_ns.load(Ordering::Relaxed);
            if spin_ns > 0 {
                let start = Instant::now();
                'spin: loop {
                    for _ in 0..SPIN_CHECK_STRIDE {
                        next_gen = shared.generation.load(Ordering::Acquire);
                        if next_gen != seen_gen || shared.shutdown.load(Ordering::Acquire) {
                            break 'spin;
                        }
                        core::hint::spin_loop();
                    }
                    if start.elapsed().as_nanos() >= u128::from(spin_ns) {
                        break;
                    }
                }
            }
            if next_gen == seen_gen && !shared.shutdown.load(Ordering::Acquire) {
                let mut guard = shared
                    .park_mu
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                shared.parked_workers.fetch_add(1, Ordering::SeqCst);
                let mut parked_once = false;
                loop {
                    if shared.shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    next_gen = shared.generation.load(Ordering::SeqCst);
                    if next_gen != seen_gen {
                        break;
                    }
                    if !parked_once {
                        shared.worker_parks.fetch_add(1, Ordering::Relaxed);
                        parked_once = true;
                    }
                    guard = shared
                        .start_cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                shared.parked_workers.fetch_sub(1, Ordering::SeqCst);
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        seen_gen = next_gen;

        let task = {
            let slot = shared
                .task
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.as_ref().map(Arc::clone)
        };
        if let Some(task) = task {
            local.clear();
            for env_id in range.clone() {
                local.push(execute_one(&shared.scenes[env_id], env_id, &task));
            }
            let mut dst = shared.worker_outcomes[worker_id]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            dst.clear();
            dst.append(&mut local);
        }

        if shared.remaining_workers.fetch_sub(1, Ordering::SeqCst) == 1
            && shared.main_parked.load(Ordering::SeqCst)
        {
            let _guard = shared
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            shared.done_cv.notify_one();
        }
    }
}

fn quarantined_err() -> RoboticsImportError {
    RoboticsImportError::InvalidParameter {
        field: "quarantine",
        detail: QUARANTINED_MSG.to_owned(),
    }
}

fn panic_err() -> RoboticsImportError {
    RoboticsImportError::InvalidParameter {
        field: "worker_panic",
        detail: PANIC_MSG.to_owned(),
    }
}

fn validate_batch_camera_params(
    width: u32,
    height: u32,
    cutoff_m: f64,
) -> Result<(), RoboticsImportError> {
    if width == 0 || height == 0 {
        return Err(RoboticsImportError::InvalidParameter {
            field: "camera.resolution",
            detail: format!("camera width and height must be > 0, got {width}x{height}"),
        });
    }
    if !(cutoff_m.is_finite() && cutoff_m > 0.0) {
        return Err(RoboticsImportError::InvalidParameter {
            field: "cutoff_m",
            detail: format!("camera cutoff_m must be finite and > 0, got {cutoff_m}"),
        });
    }
    Ok(())
}

fn execute_one(
    lock: &RwLock<LoadedRoboticsScene>,
    env_id: usize,
    task: &SceneBatchTask,
) -> SceneBatchOutcome {
    match task {
        SceneBatchTask::StepCtrl {
            dt_s,
            ctrls,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::Step(Err(quarantined_err()));
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let res = catch_unwind(AssertUnwindSafe(|| match *dt_s {
                Some(dt) => guard.step_ctrl(dt, &ctrls[env_id]),
                None => guard.step_ctrl_default(&ctrls[env_id]),
            }))
            .unwrap_or_else(|_| Err(panic_err()));
            SceneBatchOutcome::Step(res)
        }
        SceneBatchTask::StepCtrlAndObserve {
            dt_s,
            ctrls,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::StepAndObserve {
                    result: Err(quarantined_err()),
                    quarantine: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                let rep = guard.step_ctrl(*dt_s, &ctrls[env_id])?;
                let mut obs = vec![0.0_f64; guard.sensor_bank.total_dim];
                if !obs.is_empty() {
                    guard.evaluate_sensors(&mut obs)?;
                }
                Ok((rep, obs))
            })) {
                Ok(Ok(pair)) => SceneBatchOutcome::StepAndObserve {
                    result: Ok(pair),
                    quarantine: false,
                },
                Ok(Err(err)) => SceneBatchOutcome::StepAndObserve {
                    result: Err(err),
                    quarantine: true,
                },
                Err(_) => SceneBatchOutcome::StepAndObserve {
                    result: Err(panic_err()),
                    quarantine: true,
                },
            }
        }
        SceneBatchTask::StepMocapCtrlAndObserve {
            dt_s,
            mocap_updates,
            ctrls,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::StepAndObserve {
                    result: Err(quarantined_err()),
                    quarantine: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (mname, _) in &mocap_updates[env_id] {
                if !guard.mocap_index_by_name.contains_key(mname.as_str()) {
                    return SceneBatchOutcome::StepAndObserve {
                        result: Err(RoboticsImportError::UnresolvedContactReference {
                            context: "step_mocap_ctrl_and_observe_all",
                            name: mname.clone(),
                        }),
                        quarantine: false,
                    };
                }
            }
            match catch_unwind(AssertUnwindSafe(|| {
                for (mname, mpose) in &mocap_updates[env_id] {
                    guard.set_mocap_pose_by_name(mname, *mpose)?;
                }
                let rep = guard.step_ctrl(*dt_s, &ctrls[env_id])?;
                let mut obs = vec![0.0_f64; guard.sensor_bank.total_dim];
                if !obs.is_empty() {
                    guard.evaluate_sensors(&mut obs)?;
                }
                Ok((rep, obs))
            })) {
                Ok(Ok(pair)) => SceneBatchOutcome::StepAndObserve {
                    result: Ok(pair),
                    quarantine: false,
                },
                Ok(Err(err)) => SceneBatchOutcome::StepAndObserve {
                    result: Err(err),
                    quarantine: true,
                },
                Err(_) => SceneBatchOutcome::StepAndObserve {
                    result: Err(panic_err()),
                    quarantine: true,
                },
            }
        }
        SceneBatchTask::SetMocapPoseAll {
            name,
            poses,
            snap_prev,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::MocapSet {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                if *snap_prev {
                    guard.reset_mocap_pose_by_name(name, poses[env_id])
                } else {
                    guard.set_mocap_pose_by_name(name, poses[env_id])
                }
            })) {
                Ok(result) => SceneBatchOutcome::MocapSet {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::MocapSet {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::EvalSensors { quarantined } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::Sensors(Err(quarantined_err()));
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut obs = vec![0.0_f64; guard.sensor_bank.total_dim];
                if !obs.is_empty() {
                    guard.evaluate_sensors(&mut obs)?;
                }
                Ok(obs)
            }))
            .unwrap_or_else(|_| Err(panic_err()));
            SceneBatchOutcome::Sensors(res)
        }
        SceneBatchTask::RenderCameraChannels {
            camera_name,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::CameraFrame {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                guard.render_camera_channels(
                    camera_name,
                    *width,
                    *height,
                    *cutoff_m,
                    *exclude_camera_body,
                    *mask,
                )
            })) {
                Ok(result) => SceneBatchOutcome::CameraFrame {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::CameraFrame {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::RenderStereoCamera {
            camera_name,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::StereoCameraPair {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                guard.render_stereo_camera(
                    camera_name,
                    *width,
                    *height,
                    *cutoff_m,
                    *exclude_camera_body,
                    *mask,
                )
            })) {
                Ok(result) => SceneBatchOutcome::StereoCameraPair {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::StereoCameraPair {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::StepCtrlObserveAndRender {
            dt_s,
            ctrls,
            camera_name,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::StepObserveAndRender {
                    result: Err(quarantined_err()),
                    quarantine: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !guard.camera_index_by_name.contains_key(camera_name.as_str()) {
                return SceneBatchOutcome::StepObserveAndRender {
                    result: Err(RoboticsImportError::UnresolvedContactReference {
                        context: "step_ctrl_observe_and_render_all",
                        name: camera_name.clone(),
                    }),
                    quarantine: false,
                };
            }
            match catch_unwind(AssertUnwindSafe(|| {
                let rep = guard.step_ctrl(*dt_s, &ctrls[env_id])?;
                let mut obs = vec![0.0_f64; guard.sensor_bank.total_dim];
                if !obs.is_empty() {
                    guard.evaluate_sensors(&mut obs)?;
                }
                let frame = guard.render_camera_channels(
                    camera_name,
                    *width,
                    *height,
                    *cutoff_m,
                    *exclude_camera_body,
                    *mask,
                )?;
                Ok((rep, obs, frame))
            })) {
                Ok(Ok(tuple)) => SceneBatchOutcome::StepObserveAndRender {
                    result: Ok(tuple),
                    quarantine: false,
                },
                Ok(Err(err)) => SceneBatchOutcome::StepObserveAndRender {
                    result: Err(err),
                    quarantine: true,
                },
                Err(_) => SceneBatchOutcome::StepObserveAndRender {
                    result: Err(panic_err()),
                    quarantine: true,
                },
            }
        }
        SceneBatchTask::StepMocapCtrlObserveAndRender {
            dt_s,
            mocap_updates,
            ctrls,
            camera_name,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::StepObserveAndRender {
                    result: Err(quarantined_err()),
                    quarantine: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !guard.camera_index_by_name.contains_key(camera_name.as_str()) {
                return SceneBatchOutcome::StepObserveAndRender {
                    result: Err(RoboticsImportError::UnresolvedContactReference {
                        context: "step_mocap_ctrl_observe_and_render_all",
                        name: camera_name.clone(),
                    }),
                    quarantine: false,
                };
            }
            for (mname, _) in &mocap_updates[env_id] {
                if !guard.mocap_index_by_name.contains_key(mname.as_str()) {
                    return SceneBatchOutcome::StepObserveAndRender {
                        result: Err(RoboticsImportError::UnresolvedContactReference {
                            context: "step_mocap_ctrl_observe_and_render_all",
                            name: mname.clone(),
                        }),
                        quarantine: false,
                    };
                }
            }
            match catch_unwind(AssertUnwindSafe(|| {
                for (mname, mpose) in &mocap_updates[env_id] {
                    guard.set_mocap_pose_by_name(mname, *mpose)?;
                }
                let rep = guard.step_ctrl(*dt_s, &ctrls[env_id])?;
                let mut obs = vec![0.0_f64; guard.sensor_bank.total_dim];
                if !obs.is_empty() {
                    guard.evaluate_sensors(&mut obs)?;
                }
                let frame = guard.render_camera_channels(
                    camera_name,
                    *width,
                    *height,
                    *cutoff_m,
                    *exclude_camera_body,
                    *mask,
                )?;
                Ok((rep, obs, frame))
            })) {
                Ok(Ok(tuple)) => SceneBatchOutcome::StepObserveAndRender {
                    result: Ok(tuple),
                    quarantine: false,
                },
                Ok(Err(err)) => SceneBatchOutcome::StepObserveAndRender {
                    result: Err(err),
                    quarantine: true,
                },
                Err(_) => SceneBatchOutcome::StepObserveAndRender {
                    result: Err(panic_err()),
                    quarantine: true,
                },
            }
        }
        SceneBatchTask::BodyPosesByName {
            body_name,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::Pose {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| guard.body_pose_by_name(body_name))) {
                Ok(result) => SceneBatchOutcome::Pose {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::Pose {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::SitePosesByName {
            site_name,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::Pose {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| guard.site_pose_by_name(site_name))) {
                Ok(result) => SceneBatchOutcome::Pose {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::Pose {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::SiteJacobiansByName {
            site_name,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::Jacobian {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| guard.site_jacobian_by_name(site_name))) {
                Ok(result) => SceneBatchOutcome::Jacobian {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::Jacobian {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::FullMassMatrices { quarantined } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::VecF64 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| guard.full_mass_matrix())) {
                Ok(result) => SceneBatchOutcome::VecF64 {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::VecF64 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::BiasForces { quarantined } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::VecF64 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| guard.bias_forces())) {
                Ok(result) => SceneBatchOutcome::VecF64 {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::VecF64 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::InverseDynamicsRne { qaccs, quarantined } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::VecF64 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                guard.inverse_dynamics_rne(&qaccs[env_id])
            })) {
                Ok(result) => SceneBatchOutcome::VecF64 {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::VecF64 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::TransitionFd {
            dt_s,
            ctrls,
            config,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::TransitionLinearization {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                guard.transition_fd(*dt_s, &ctrls[env_id], *config)
            })) {
                Ok(result) => SceneBatchOutcome::TransitionLinearization {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::TransitionLinearization {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::InverseFd {
            dt_s,
            ctrls,
            qaccs,
            config,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::InverseDynamicsJacobians {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                guard.inverse_fd(*dt_s, &ctrls[env_id], &qaccs[env_id], *config)
            })) {
                Ok(result) => SceneBatchOutcome::InverseDynamicsJacobians {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::InverseDynamicsJacobians {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::ExtractForwardSnapshot {
            dt_s,
            ctrls,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::ParitySnapshot {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                guard.extract_forward_snapshot(*dt_s, &ctrls[env_id])
            })) {
                Ok(result) => SceneBatchOutcome::ParitySnapshot {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::ParitySnapshot {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::CheckFwdInv {
            dt_s,
            ctrls,
            tolerance,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::FwdInvAudit {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                guard.check_fwdinv(*dt_s, &ctrls[env_id], *tolerance)
            })) {
                Ok(result) => SceneBatchOutcome::FwdInvAudit {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::FwdInvAudit {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::EvaluateFlatTactilePatchAtSite {
            site_name,
            nx,
            ny,
            half_x,
            half_y,
            plane_z,
            with_slip,
            quarantined,
        } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::VecF64 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                guard.evaluate_flat_tactile_patch_at_site(
                    site_name, *nx, *ny, *half_x, *half_y, *plane_z, *with_slip,
                )
            })) {
                Ok(result) => SceneBatchOutcome::VecF64 {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::VecF64 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::ResetNeutralAll => {
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| guard.reset_to_neutral())) {
                Ok(result) => SceneBatchOutcome::Unit {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::Unit {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::ResetKeyframeAll { names } => {
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| {
                guard.reset_to_keyframe(&names[env_id]).map(|_| ())
            })) {
                Ok(result) => SceneBatchOutcome::Unit {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::Unit {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::RestoreFullAll { checkpoints } => {
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| guard.restore_full(&checkpoints[env_id]))) {
                Ok(result) => SceneBatchOutcome::Unit {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::Unit {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        SceneBatchTask::ApplyDomainRandomization { specs, quarantined } => {
            if quarantined[env_id] {
                return SceneBatchOutcome::MocapSet {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match catch_unwind(AssertUnwindSafe(|| specs[env_id].apply_to_scene(&mut guard))) {
                Ok(result) => SceneBatchOutcome::MocapSet {
                    result,
                    panicked: false,
                },
                Err(_) => SceneBatchOutcome::MocapSet {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_io::asset_cache::{MjzBundleAsset, pack_mjz_bundle};

    const BATCH_CUBE_STL: &str = r#"solid cube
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
endsolid cube
"#;

    const BATCH_FLOOR_INCLUDE: &str = r#"<mujocoinclude>
  <geom name="floor" type="plane" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
</mujocoinclude>"#;

    const BATCH_MAIN_XML: &str = r#"<mujoco model="rl_scene_batch">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="sled_mesh" file="meshes/cube.stl" scale="0.08 0.08 0.08"/>
  </asset>
  <worldbody>
    <include file="parts/floor.xml"/>
    <body name="sled" pos="0 0 0.08">
      <joint name="slide_x" type="slide" axis="1 0 0" damping="0.8"/>
      <geom name="sled_geom" type="mesh" mesh="sled_mesh" density="500"/>
      <body name="arm" pos="0 0 0.08">
        <joint name="hinge_y" type="hinge" axis="0 1 0" damping="0.1"/>
        <geom name="arm_geom" type="capsule" fromto="0 0 0 0 0 0.25" size="0.025" density="500"/>
        <site name="tip" pos="0 0 0.25"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="drive" joint="slide_x" kp="25" kv="2.5"/>
    <dcmotor name="elbow" joint="hinge_y" nominal="24 4 40" damping="0.02 0.01 0.005" input="voltage"/>
  </actuator>
  <sensor>
    <jointpos name="sx" joint="slide_x"/>
    <jointvel name="svx" joint="slide_x"/>
    <jointpos name="sy" joint="hinge_y"/>
    <framepos name="tip_pos" objtype="site" objname="tip"/>
  </sensor>
  <keyframe>
    <key name="init" qpos="0.15 -0.25" qvel="0.0 0.0"/>
  </keyframe>
</mujoco>"#;

    fn build_test_mjz() -> Vec<u8> {
        let assets = vec![
            MjzBundleAsset {
                original_ref: "meshes/cube.stl".to_owned(),
                bytes: BATCH_CUBE_STL.as_bytes().to_vec(),
            },
            MjzBundleAsset {
                original_ref: "parts/floor.xml".to_owned(),
                bytes: BATCH_FLOOR_INCLUDE.as_bytes().to_vec(),
            },
        ];
        pack_mjz_bundle("model.xml", BATCH_MAIN_XML, &assets, ZipReadLimits::default())
            .expect("pack mjz")
            .0
    }

    #[test]
    fn read_callback_can_checkpoint_its_own_batch() {
        let batch = LoadedRoboticsSceneBatch::from_mjz_bytes(
            &build_test_mjz(),
            Some("rl_scene_batch"),
            ZipReadLimits::default(),
            2,
            2,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .unwrap();
        let (done, received) = std::sync::mpsc::channel();
        let thread = thread::spawn(move || {
            batch
                .with_scene(0, |_| assert_eq!(batch.checkpoint_full_all().len(), 2))
                .unwrap();
            drop(batch);
            done.send(()).unwrap();
        });
        received
            .recv_timeout(Duration::from_secs(10))
            .expect("checkpoint from within the read callback and drain the batch");
        thread.join().unwrap();
    }

    #[test]
    fn from_mjz_bytes_parallel_batch_matches_single_worker_bit_for_bit_with_fused_sensors_and_subset_reset() {
        let mjz = build_test_mjz();
        let env_count = 6usize;
        let load_opts = RoboticsImportOptions {
            initial_keyframe: Some("init".to_owned()),
            ..RoboticsImportOptions::default()
        };
        let mut batch_1 = LoadedRoboticsSceneBatch::from_mjz_bytes(
            &mjz,
            Some("rl_scene_batch"),
            ZipReadLimits::default(),
            env_count,
            1,
            &RobotImportOptions::default(),
            &load_opts,
        )
        .expect("1-worker batch");
        let mut batch_4 = LoadedRoboticsSceneBatch::from_mjz_bytes(
            &mjz,
            Some("rl_scene_batch"),
            ZipReadLimits::default(),
            env_count,
            4,
            &RobotImportOptions::default(),
            &load_opts,
        )
        .expect("4-worker batch");
        assert_eq!(batch_1.worker_count(), 0);
        assert_eq!(batch_4.worker_count(), 4);

        let mut ctrls: Vec<Vec<f64>> = (0..env_count)
            .map(|e| vec![-0.4 + 0.25 * (e as f64), -3.0 + 1.5 * (e as f64)])
            .collect();

        // 1. Run 25 fused step+observe steps and assert 0-ULP bit-exact parity across 1 vs 4 workers!
        for step in 0..25 {
            if step == 12 {
                for (e, c) in ctrls.iter_mut().enumerate() {
                    c[0] = -c[0];
                    c[1] += 0.5 * (e as f64);
                }
            }
            let out_1 = batch_1
                .step_ctrl_and_observe_all(0.004, &ctrls)
                .expect("step 1");
            let out_4 = batch_4
                .step_ctrl_and_observe_all(0.004, &ctrls)
                .expect("step 4");
            for e in 0..env_count {
                let (_, obs1) = out_1[e].as_ref().expect("env ok 1");
                let (_, obs4) = out_4[e].as_ref().expect("env ok 4");
                assert_eq!(obs1.len(), 6);
                assert_eq!(
                    obs1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    obs4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "0-ULP sensor mismatch at step {step} env {e}"
                );
            }
        }
        assert!(batch_4.stats().dispatches >= 25);

        // 2. Full checkpoint + diverge + restore_full_all reproduces 0-ULP bit-exact trajectory!
        let cps = batch_4.checkpoint_full_all();
        let ref_out = batch_4
            .step_ctrl_and_observe_all(0.004, &ctrls)
            .expect("ref branch");
        let restore_res = batch_4.restore_full_all(&cps).expect("restore");
        assert!(restore_res.iter().all(Result::is_ok));
        let replay_out = batch_4
            .step_ctrl_and_observe_all(0.004, &ctrls)
            .expect("replay branch");
        for e in 0..env_count {
            let (_, obs_a) = ref_out[e].as_ref().expect("ref");
            let (_, obs_b) = replay_out[e].as_ref().expect("replay");
            assert_eq!(
                obs_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                obs_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "0-ULP checkpoint replay mismatch at env {e}"
            );
        }

        // 3. Targeted vectorized-RL subset reset: reset ONLY envs 1 & 4 back to keyframe "init"
        //    while envs 0, 2, 3, 5 keep their exact mid-episode state!
        let q_env0_before = batch_4.with_scene(0, |s| s.world.qpos().to_vec()).unwrap();
        let q_env2_before = batch_4.with_scene(2, |s| s.world.qpos().to_vec()).unwrap();
        batch_4
            .reset_subset_to_keyframe(&[(1, "init"), (4, "init")])
            .expect("subset reset");
        assert_eq!(
            batch_4.with_scene(0, |s| s.world.qpos().to_vec()).unwrap(),
            q_env0_before
        );
        assert_eq!(
            batch_4.with_scene(2, |s| s.world.qpos().to_vec()).unwrap(),
            q_env2_before
        );
        assert_eq!(
            batch_4.with_scene(1, |s| s.world.qpos().to_vec()).unwrap(),
            vec![0.15, -0.25]
        );
        assert_eq!(
            batch_4.with_scene(4, |s| s.world.qpos().to_vec()).unwrap(),
            vec![0.15, -0.25]
        );
    }

    #[test]
    fn bad_ctrl_quarantines_faulting_env_without_blocking_healthy_peers_and_recovers_on_reset() {
        let mjz = build_test_mjz();
        let mut batch = LoadedRoboticsSceneBatch::from_mjz_bytes(
            &mjz,
            Some("rl_scene_batch"),
            ZipReadLimits::default(),
            4,
            2,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("batch");

        // Inject NaN into env 2 while envs 0, 1, 3 receive valid controls.
        let bad_ctrls = vec![
            vec![0.2, 1.0],
            vec![-0.2, -1.0],
            vec![f64::NAN, 0.0],
            vec![0.3, 0.5],
        ];
        let res = batch.step_ctrl_all(0.004, &bad_ctrls).expect("dispatch");
        assert!(res[0].is_ok());
        assert!(res[1].is_ok());
        assert!(res[2].is_err());
        assert!(res[3].is_ok());
        assert!(!batch.is_quarantined(0).unwrap());
        assert!(batch.is_quarantined(2).unwrap());

        // Subsequent step skips quarantined env 2 even with valid controls.
        let good_ctrls = vec![vec![0.1, 0.5]; 4];
        let res2 = batch.step_ctrl_all(0.004, &good_ctrls).expect("dispatch 2");
        assert!(res2[0].is_ok());
        assert!(res2[2].is_err());

        // Targeted subset reset on env 2 clears quarantine and resumes stepping cleanly!
        batch.reset_subset_to_neutral(&[2]).expect("reset env 2");
        assert!(!batch.is_quarantined(2).unwrap());
        let res3 = batch.step_ctrl_all(0.004, &good_ctrls).expect("dispatch 3");
        assert!(res3.iter().all(Result::is_ok));
    }

    #[test]
    fn fused_mocap_ctrl_and_observe_batch_is_0_ulp_across_1_vs_4_workers() {
        use fs_ga::{So3, So3Tangent, Vec3};

        let xml = r#"
<mujoco model="batch_mocap_rl">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="ee_target" mocap="true" pos="0 0 0.5">
      <site name="t_site" pos="0 0 0" size="0.01"/>
    </body>
    <body name="gripper" pos="0 0 0.5">
      <joint name="j_free" type="free" damping="2.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <site name="g_site" pos="0 0 0" size="0.01"/>
    </body>
  </worldbody>
  <equality>
    <weld body1="ee_target" body2="gripper" solref="0.02 1.0"/>
  </equality>
  <sensor>
    <framepos name="grip_pos" objtype="site" objname="g_site"/>
    <framepos name="targ_pos" objtype="site" objname="t_site"/>
  </sensor>
</mujoco>"#;

        let mut b1 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("b1");
        let mut b4 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("b4");

        let targets = [
            Se3::from_parts(
                So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, 0.4))).unwrap(),
                Vec3::new(0.30, 0.10, 0.70),
            )
            .unwrap(),
            Se3::from_parts(
                So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, -0.5))).unwrap(),
                Vec3::new(-0.25, 0.35, 0.60),
            )
            .unwrap(),
            Se3::from_parts(
                So3::exp(So3Tangent::new(Vec3::new(0.2, -0.3, 0.1))).unwrap(),
                Vec3::new(0.15, -0.40, 0.85),
            )
            .unwrap(),
            Se3::from_parts(
                So3::identity(),
                Vec3::new(-0.10, -0.20, 0.40),
            )
            .unwrap(),
        ];
        let ctrls: Vec<Vec<f64>> = vec![Vec::new(); 4];
        let mut cp4_mid = None;
        let mut obs1_final = Vec::new();
        let mut obs4_final = Vec::new();

        for step in 1..=60 {
            let alpha = (step as f64 / 40.0).min(1.0);
            let updates: Vec<Vec<(String, Se3)>> = targets
                .iter()
                .map(|t| {
                    let p0 = Vec3::new(0.0, 0.0, 0.5);
                    let p = p0 + (t.translation() - p0).scale(alpha);
                    let r = So3::exp(So3Tangent::new(t.rotation().log().angular.scale(alpha)))
                        .unwrap();
                    vec![("ee_target".to_owned(), Se3::from_parts(r, p).unwrap())]
                })
                .collect();
            let o1 = b1
                .step_mocap_and_ctrl_and_observe_all(0.005, &updates, &ctrls)
                .expect("b1 fused");
            let o4 = b4
                .step_mocap_and_ctrl_and_observe_all(0.005, &updates, &ctrls)
                .expect("b4 fused");
            if step == 30 {
                cp4_mid = Some(b4.checkpoint_full_all());
            }
            if step == 60 {
                obs1_final = o1.into_iter().map(|r| r.unwrap().1).collect();
                obs4_final = o4.into_iter().map(|r| r.unwrap().1).collect();
            }
        }

        // 0-ULP bit-exact parity across 1 vs 4 workers AND physical convergence to each env's target!
        for env_id in 0..4 {
            assert_eq!(
                obs1_final[env_id]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                obs4_final[env_id]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "env {env_id} 1 vs 4 worker fused mocap rollout mismatch"
            );
            let grip = Vec3::new(
                obs4_final[env_id][0],
                obs4_final[env_id][1],
                obs4_final[env_id][2],
            );
            let targ = Vec3::new(
                obs4_final[env_id][3],
                obs4_final[env_id][4],
                obs4_final[env_id][5],
            );
            assert!(
                (targ - targets[env_id].translation()).norm() < 1.0e-12,
                "env {env_id} target sensor mismatch"
            );
            assert!(
                (grip - targ).norm() < 0.01,
                "env {env_id} gripper failed to track mocap target: dist={}",
                (grip - targ).norm()
            );
        }

        // Verify set_mocap_poses_by_name_all + mocap_poses_by_name_all + 0-ULP checkpoint replay!
        let perturbed = vec![Se3::from_parts(So3::identity(), Vec3::new(2.0, 2.0, 2.0)).unwrap(); 4];
        let set_res = b4
            .set_mocap_poses_by_name_all("ee_target", &perturbed)
            .expect("set mocap all");
        assert!(set_res.iter().all(Result::is_ok));
        let read_back = b4.mocap_poses_by_name_all("ee_target");
        for r in read_back {
            assert!((r.unwrap().translation() - Vec3::new(2.0, 2.0, 2.0)).norm() < 1.0e-12);
        }

        let rest = b4
            .restore_full_all(&cp4_mid.unwrap())
            .expect("restore_full_all");
        assert!(rest.iter().all(Result::is_ok));
        let mut obs4_replay = Vec::new();
        for step in 31..=60 {
            let alpha = (step as f64 / 40.0).min(1.0);
            let updates: Vec<Vec<(String, Se3)>> = targets
                .iter()
                .map(|t| {
                    let p0 = Vec3::new(0.0, 0.0, 0.5);
                    let p = p0 + (t.translation() - p0).scale(alpha);
                    let r = So3::exp(So3Tangent::new(t.rotation().log().angular.scale(alpha)))
                        .unwrap();
                    vec![("ee_target".to_owned(), Se3::from_parts(r, p).unwrap())]
                })
                .collect();
            let o4 = b4
                .step_mocap_and_ctrl_and_observe_all(0.005, &updates, &ctrls)
                .expect("b4 replay");
            if step == 60 {
                obs4_replay = o4.into_iter().map(|r| r.unwrap().1).collect();
            }
        }
        for env_id in 0..4 {
            assert_eq!(
                obs4_replay[env_id]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                obs4_final[env_id]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "env {env_id} checkpoint replay diverged"
            );
        }
    }

    #[test]
    fn parallel_vla_camera_channels_stereo_and_fused_step_zero_ulp_parity() {
        let mjcf = r#"
        <mujoco model="vla_batch_vision">
          <option timestep="0.005" gravity="0 0 -9.81"/>
          <worldbody>
            <geom name="floor" type="plane" size="5 5 0.1" rgba="0.3 0.35 0.4 1"/>
            <camera name="stereo_top" pos="0 0 1.4" xyaxes="1 0 0 0 1 0" fovy="55" ipd="0.10"/>
            <camera name="ortho_top" pos="0 0 1.4" xyaxes="1 0 0 0 1 0" orthographic="true" fovy="1.0"/>
            <body name="slider" pos="0 0 0.15">
              <joint name="slide_x" type="slide" axis="1 0 0" damping="1.5"/>
              <geom name="target_box" type="box" size="0.12 0.12 0.12" mass="1.0" rgba="0.9 0.2 0.1 1"/>
            </body>
          </worldbody>
          <actuator>
            <motor name="push_x" joint="slide_x" gear="1"/>
          </actuator>
          <sensor>
            <jointpos name="jpos_x" joint="slide_x"/>
          </sensor>
        </mujoco>
        "#;

        let load_opts = RoboticsImportOptions::default();
        let mut b1 = LoadedRoboticsSceneBatch::from_mjcf_str(
            mjcf,
            4,
            1,
            &RobotImportOptions::default(),
            &load_opts,
        )
        .expect("build 1-worker VLA batch");
        let mut b4 = LoadedRoboticsSceneBatch::from_mjcf_str(
            mjcf,
            4,
            4,
            &RobotImportOptions::default(),
            &load_opts,
        )
        .expect("build 4-worker VLA batch");

        let ctrls = vec![vec![-12.0], vec![-4.0], vec![4.0], vec![12.0]];

        // Misspelled camera must refuse without advancing or quarantining any env.
        let bad = b4
            .step_ctrl_observe_and_render_all(
                0.005,
                &ctrls,
                "no_such_cam",
                12,
                10,
                5.0,
                true,
                CameraOutputMask::ALL,
            )
            .expect("dispatch ok");
        assert!(bad.iter().all(Result::is_err));
        for env_id in 0..4 {
            assert!(!b4.is_quarantined(env_id).unwrap());
            let t_s = b4.with_scene(env_id, |s| s.world.time_s()).unwrap();
            assert_eq!(t_s, 0.0, "misspelled camera must not advance env {env_id}");
        }

        // Run 20 fused step+observe+render ticks on 1 worker vs 4 workers.
        let mut final_1 = Vec::new();
        let mut final_4 = Vec::new();
        for step in 0..20 {
            let r1 = b1
                .step_ctrl_observe_and_render_all(
                    0.005,
                    &ctrls,
                    "stereo_top",
                    16,
                    12,
                    5.0,
                    true,
                    CameraOutputMask::ALL,
                )
                .expect("b1 fused VLA step");
            let r4 = b4
                .step_ctrl_observe_and_render_all(
                    0.005,
                    &ctrls,
                    "stereo_top",
                    16,
                    12,
                    5.0,
                    true,
                    CameraOutputMask::ALL,
                )
                .expect("b4 fused VLA step");
            if step == 19 {
                final_1 = r1.into_iter().map(Result::unwrap).collect();
                final_4 = r4.into_iter().map(Result::unwrap).collect();
            }
        }

        // 0-ULP bit-exact parity across 1 vs 4 workers for observations + all 6 vision buffers!
        for env_id in 0..4 {
            let (_, ref obs1, ref f1) = final_1[env_id];
            let (_, ref obs4, ref f4) = final_4[env_id];
            assert_eq!(
                obs1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                obs4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "env {env_id} obs mismatch"
            );
            assert_eq!(
                f1.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                f4.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "env {env_id} depth_m mismatch"
            );
            assert_eq!(
                f1.distance_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                f4.distance_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "env {env_id} distance_m mismatch"
            );
            assert_eq!(
                f1.normals_flat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                f4.normals_flat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "env {env_id} normals_flat mismatch"
            );
            assert_eq!(f1.geom_ids, f4.geom_ids, "env {env_id} geom_ids mismatch");
            assert_eq!(f1.body_ids, f4.body_ids, "env {env_id} body_ids mismatch");
            assert_eq!(f1.rgb_u8, f4.rgb_u8, "env {env_id} rgb_u8 mismatch");
            assert_eq!(f4.depth_m.len(), 16 * 12);
            assert_eq!(f4.rgb_u8.len(), 16 * 12 * 3);
        }

        // Opposite push controls must shift the box to distinct image columns across envs!
        assert!(final_4[0].1[0] < -0.02 && final_4[3].1[0] > 0.02);
        assert_ne!(
            final_4[0].2.geom_ids, final_4[3].2.geom_ids,
            "env 0 and env 3 must render the displaced box in different image pixels"
        );

        // Parallel orthographic camera + parallel rectified stereo camera parity (1 vs 4 workers).
        let o1 = b1
            .render_camera_channels_all("ortho_top", 12, 12, 5.0, true, CameraOutputMask::DEPTH | CameraOutputMask::SEGMENTATION)
            .expect("b1 ortho");
        let o4 = b4
            .render_camera_channels_all("ortho_top", 12, 12, 5.0, true, CameraOutputMask::DEPTH | CameraOutputMask::SEGMENTATION)
            .expect("b4 ortho");
        let s1 = b1
            .render_stereo_camera_all("stereo_top", 16, 12, 5.0, true, CameraOutputMask::DEPTH | CameraOutputMask::RGB)
            .expect("b1 stereo");
        let s4 = b4
            .render_stereo_camera_all("stereo_top", 16, 12, 5.0, true, CameraOutputMask::DEPTH | CameraOutputMask::RGB)
            .expect("b4 stereo");
        for env_id in 0..4 {
            let fo1 = o1[env_id].as_ref().unwrap();
            let fo4 = o4[env_id].as_ref().unwrap();
            assert_eq!(
                fo1.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                fo4.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
            let ps1 = s1[env_id].as_ref().unwrap();
            let ps4 = s4[env_id].as_ref().unwrap();
            assert!((ps4.ipd_m - 0.10).abs() < 1.0e-12);
            assert_eq!(
                ps1.left.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ps4.left.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
            assert_eq!(
                ps1.right.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ps4.right.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
            assert_ne!(
                ps4.left.depth_m, ps4.right.depth_m,
                "stereo baseline 0.10 m must yield distinct left/right parallax depths"
            );
        }
    }

    #[test]
    fn parallel_osc_wbc_poses_jacobians_mass_bias_and_rne_are_0_ulp_across_workers() {
        let xml = r#"
<mujoco model="batch_osc_2link">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link1" pos="0 0 1.0">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0.1"/>
      <inertial pos="0 0 -0.25" mass="1.2" diaginertia="0.03 0.03 0.01"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03"/>
      <body name="link2" pos="0 0 -0.5">
        <joint name="j2" type="hinge" axis="0 1 0" damping="0.05"/>
        <inertial pos="0 0 -0.20" mass="0.8" diaginertia="0.02 0.02 0.01"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.025"/>
        <site name="ee_tip" pos="0 0 -0.4" size="0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" gear="1"/>
    <motor name="m2" joint="j2" gear="1"/>
  </actuator>
</mujoco>"#;

        let mut b1 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("1-worker batch");
        let mut b4 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("4-worker batch");

        let ctrls = vec![
            vec![1.5, -0.5],
            vec![-2.0, 1.0],
            vec![0.4, 2.2],
            vec![-1.2, -1.8],
        ];
        for _ in 0..25 {
            let r1 = b1.step_ctrl_all(0.002, &ctrls).unwrap();
            let r4 = b4.step_ctrl_all(0.002, &ctrls).unwrap();
            assert!(r1.iter().all(Result::is_ok) && r4.iter().all(Result::is_ok));
        }

        let qaccs = vec![
            vec![1.0, -2.0],
            vec![-0.5, 3.0],
            vec![2.5, 0.25],
            vec![-1.5, -1.0],
        ];
        let bp1 = b1.body_poses_by_name_all("link2");
        let bp4 = b4.body_poses_by_name_all("link2");
        let sp1 = b1.site_poses_by_name_all("ee_tip");
        let sp4 = b4.site_poses_by_name_all("ee_tip");
        let sj1 = b1.site_jacobians_by_name_all("ee_tip");
        let sj4 = b4.site_jacobians_by_name_all("ee_tip");
        let mm1 = b1.full_mass_matrices_all();
        let mm4 = b4.full_mass_matrices_all();
        let bf1 = b1.bias_forces_all();
        let bf4 = b4.bias_forces_all();
        let rne1 = b1.inverse_dynamics_rne_all(&qaccs).unwrap();
        let rne4 = b4.inverse_dynamics_rne_all(&qaccs).unwrap();

        for env_id in 0..4 {
            let p1 = bp1[env_id].as_ref().unwrap().translation();
            let p4 = bp4[env_id].as_ref().unwrap().translation();
            assert_eq!(p1.x.to_bits(), p4.x.to_bits());
            assert_eq!(p1.y.to_bits(), p4.y.to_bits());
            assert_eq!(p1.z.to_bits(), p4.z.to_bits());

            let s1 = sp1[env_id].as_ref().unwrap().translation();
            let s4 = sp4[env_id].as_ref().unwrap().translation();
            assert_eq!(s1.x.to_bits(), s4.x.to_bits());
            assert_eq!(s1.z.to_bits(), s4.z.to_bits());

            let j1 = sj1[env_id].as_ref().unwrap();
            let j4 = sj4[env_id].as_ref().unwrap();
            assert_eq!(j1.jac_lin.len(), 2);
            assert_eq!(
                j1.jac_lin
                    .iter()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                j4.jac_lin
                    .iter()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                j1.jac_ang
                    .iter()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                j4.jac_ang
                    .iter()
                    .flatten()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );

            let m1 = mm1[env_id].as_ref().unwrap();
            let m4 = mm4[env_id].as_ref().unwrap();
            let bias1 = bf1[env_id].as_ref().unwrap();
            let bias4 = bf4[env_id].as_ref().unwrap();
            let tau1 = rne1[env_id].as_ref().unwrap();
            let tau4 = rne4[env_id].as_ref().unwrap();
            assert_eq!(
                m1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                m4.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                bias1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                bias4.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                tau1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                tau4.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // Exact algebraic consistency: tau = M(q) * qacc + bias(q, qvel)!
            let qa = &qaccs[env_id];
            for row in 0..2 {
                let lhs = m4[row * 2] * qa[0] + m4[row * 2 + 1] * qa[1] + bias4[row];
                assert!(
                    (lhs - tau4[row]).abs() < 1.0e-11,
                    "env {env_id} row {row}: M*qacc+bias={lhs} vs rne={}",
                    tau4[row]
                );
            }
        }
        // Misspelled name refuses without quarantining any environment.
        let bad = b4.site_jacobians_by_name_all("missing_site");
        assert!(bad.iter().all(Result::is_err));
        for env_id in 0..4 {
            assert!(!b4.is_quarantined(env_id).unwrap());
        }
    }

    #[test]
    fn batch_step_mocap_ctrl_observe_and_render_is_0_ulp_exact_across_workers() {
        let xml = r#"
<mujoco model="vla_mocap_batch">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.3 0.4 0.5 1"/>
    <body name="cam_rig" mocap="true" pos="0 0 1.4">
      <camera name="wrist_cam" pos="0 0 0" fovy="1.0"/>
    </body>
    <body name="box" pos="0 0 0.2">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="box_geom" type="box" size="0.15 0.15 0.15" rgba="0.9 0.2 0.1 1"/>
      <site name="box_site" pos="0 0 0"/>
    </body>
  </worldbody>
  <sensor>
    <framepos name="bp" objtype="site" objname="box_site"/>
  </sensor>
</mujoco>"#;

        let mut b1 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("1-worker batch");
        let mut b4 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("4-worker batch");

        let mocap_updates: Vec<Vec<(String, Se3)>> = (0..4)
            .map(|i| {
                let z = 1.2 + 0.15 * (i as f64);
                vec![(
                    "cam_rig".to_owned(),
                    Se3::from_parts(fs_ga::So3::identity(), fs_ga::Vec3::new(0.0, 0.0, z))
                        .expect("se3"),
                )]
            })
            .collect();
        let ctrls = vec![Vec::new(); 4];

        // Misspelled camera must fail cleanly BEFORE mutating or quarantining any env!
        let bad = b4
            .step_mocap_ctrl_observe_and_render_all(
                0.005,
                &mocap_updates,
                &ctrls,
                "no_such_cam",
                8,
                8,
                10.0,
                true,
                CameraOutputMask::ALL,
            )
            .expect("dispatch bad cam");
        assert!(bad.iter().all(Result::is_err));
        for env_id in 0..4 {
            assert!(!b4.is_quarantined(env_id).unwrap());
            assert_eq!(b4.with_scene(env_id, |s| s.world.time_s()).unwrap(), 0.0);
        }

        // Misspelled mocap name in a multi-mocap list must ALSO fail cleanly without
        // partially mutating earlier mocap entries or quarantining any env!
        let bad_mocap: Vec<Vec<(String, Se3)>> = (0..4)
            .map(|_| {
                vec![
                    (
                        "cam_rig".to_owned(),
                        Se3::from_parts(fs_ga::So3::identity(), fs_ga::Vec3::new(9.0, 0.0, 9.0))
                            .expect("se3"),
                    ),
                    ("missing_mocap".to_owned(), Se3::identity()),
                ]
            })
            .collect();
        let bad_m = b4
            .step_mocap_ctrl_observe_and_render_all(
                0.005,
                &bad_mocap,
                &ctrls,
                "wrist_cam",
                8,
                8,
                10.0,
                true,
                CameraOutputMask::ALL,
            )
            .expect("dispatch bad mocap");
        assert!(bad_m.iter().all(Result::is_err));
        for env_id in 0..4 {
            assert!(!b4.is_quarantined(env_id).unwrap());
            assert_eq!(b4.with_scene(env_id, |s| s.world.time_s()).unwrap(), 0.0);
            let p = b4
                .with_scene(env_id, |s| s.mocap_pose_by_name("cam_rig").unwrap())
                .unwrap();
            assert!(
                (p.translation().x).abs() < 1e-12,
                "failed mocap batch must not partially mutate cam_rig pose"
            );
        }

        // Misspelled mocap name in step_mocap_and_ctrl_and_observe_all must ALSO fail
        // cleanly without partially mutating earlier mocap entries or quarantining!
        let bad_obs_m = b4
            .step_mocap_and_ctrl_and_observe_all(0.005, &bad_mocap, &ctrls)
            .expect("dispatch bad mocap obs");
        assert!(bad_obs_m.iter().all(Result::is_err));
        for env_id in 0..4 {
            assert!(!b4.is_quarantined(env_id).unwrap());
            assert_eq!(b4.with_scene(env_id, |s| s.world.time_s()).unwrap(), 0.0);
            let p = b4
                .with_scene(env_id, |s| s.mocap_pose_by_name("cam_rig").unwrap())
                .unwrap();
            assert!(
                (p.translation().x).abs() < 1e-12,
                "failed step_mocap_and_ctrl_and_observe_all must not mutate cam_rig pose"
            );
        }

        let r1 = b1
            .step_mocap_ctrl_observe_and_render_all(
                0.005,
                &mocap_updates,
                &ctrls,
                "wrist_cam",
                12,
                12,
                10.0,
                true,
                CameraOutputMask::ALL,
            )
            .expect("1-worker mocap step+render");
        let r4 = b4
            .step_mocap_ctrl_observe_and_render_all(
                0.005,
                &mocap_updates,
                &ctrls,
                "wrist_cam",
                12,
                12,
                10.0,
                true,
                CameraOutputMask::ALL,
            )
            .expect("4-worker mocap step+render");

        let mut center_depths = Vec::new();
        for env_id in 0..4 {
            let (_, obs1, f1) = r1[env_id].as_ref().expect("env ok 1");
            let (_, obs4, f4) = r4[env_id].as_ref().expect("env ok 4");
            assert_eq!(
                obs1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                obs4.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                f1.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                f4.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(f1.rgb_u8, f4.rgb_u8);
            assert_eq!(f1.geom_ids, f4.geom_ids);
            center_depths.push(f4.depth_m[6 * 12 + 6]);
        }
        // Higher mocap camera rigs produce strictly larger optical depth to the box top!
        for i in 1..4 {
            assert!(
                center_depths[i] > center_depths[i - 1] + 0.10,
                "mocap camera rig height must shift rendered depth: {center_depths:?}"
            );
        }
    }

    #[test]
    fn batch_transition_fd_inverse_fd_parity_snapshot_and_fwdinv_are_0_ulp_exact_across_workers() {
        let xml = r#"
<mujoco model="batched_fd_parity_fwdinv">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <body name="link1" pos="0 0 1.0">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0.15"/>
      <inertial pos="0 0 -0.25" mass="1.5" diaginertia="0.03 0.03 0.01"/>
      <geom name="g1" type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03"/>
      <body name="link2" pos="0 0 -0.5">
        <joint name="j2" type="hinge" axis="0 1 0" damping="0.1"/>
        <inertial pos="0 0 -0.2" mass="1.0" diaginertia="0.02 0.02 0.008"/>
        <geom name="g2" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.025"/>
        <site name="tip" pos="0 0 -0.4"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" gear="1.0"/>
    <motor name="m2" joint="j2" gear="1.0"/>
  </actuator>
  <sensor>
    <jointpos name="s_q1" joint="j1"/>
    <jointvel name="s_v1" joint="j1"/>
    <framepos name="s_tip" objtype="site" objname="tip"/>
  </sensor>
</mujoco>"#;

        let mut b1 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("1-worker batch");
        let mut b4 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("4-worker batch");

        // Advance each env to a distinct dynamic state so every knot point has non-trivial Jacobians.
        let step_ctrls = vec![
            vec![0.8, -0.4],
            vec![-0.6, 0.7],
            vec![1.2, 0.3],
            vec![-0.9, -0.5],
        ];
        for _ in 0..8 {
            assert!(
                b1.step_ctrl_all(0.005, &step_ctrls)
                    .unwrap()
                    .iter()
                    .all(Result::is_ok)
            );
            assert!(
                b4.step_ctrl_all(0.005, &step_ctrls)
                    .unwrap()
                    .iter()
                    .all(Result::is_ok)
            );
        }

        // Snapshot committed state before running all 4 non-mutating batched queries.
        let before_states: Vec<(Vec<f64>, Vec<f64>, f64)> = (0..4)
            .map(|id| {
                b4.with_scene(id, |s| {
                    (
                        s.world.qpos().to_vec(),
                        s.world.qvel().to_vec(),
                        s.world.time_s(),
                    )
                })
                .unwrap()
            })
            .collect();

        let fd_cfg = TransitionFdConfig {
            eps: 1.0e-6,
            centered: true,
            include_sensors: true,
        };
        let t1 = b1.transition_fd_all(0.005, &step_ctrls, fd_cfg).unwrap();
        let t4 = b4.transition_fd_all(0.005, &step_ctrls, fd_cfg).unwrap();

        let qaccs = vec![
            vec![1.2, -0.8],
            vec![-0.5, 1.4],
            vec![0.7, 0.6],
            vec![-1.1, -0.3],
        ];
        let inv_cfg = InverseFdConfig {
            eps: 1.0e-6,
            centered: true,
            include_sensors: true,
        };
        let i1 = b1
            .inverse_fd_all(0.005, &step_ctrls, &qaccs, inv_cfg)
            .unwrap();
        let i4 = b4
            .inverse_fd_all(0.005, &step_ctrls, &qaccs, inv_cfg)
            .unwrap();
        let mm4 = b4.full_mass_matrices_all();

        let s1 = b1
            .extract_forward_snapshot_all(0.005, &step_ctrls)
            .unwrap();
        let s4 = b4
            .extract_forward_snapshot_all(0.005, &step_ctrls)
            .unwrap();

        let f1 = b1.check_fwdinv_all(0.005, &step_ctrls, 1.0e-9).unwrap();
        let f4 = b4.check_fwdinv_all(0.005, &step_ctrls, 1.0e-9).unwrap();

        for env_id in 0..4 {
            // 1. transition_fd_all: 0-ULP bit-exact across 1 vs 4 workers + sensor Jacobians populated.
            let lin1 = t1[env_id].as_ref().expect("t1 ok");
            let lin4 = t4[env_id].as_ref().expect("t4 ok");
            assert_eq!(lin1.nx, 4);
            assert_eq!(lin1.nu, 2);
            assert_eq!(lin1.ns, 5);
            assert_eq!(
                lin1.a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                lin4.a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                lin1.b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                lin4.b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                lin1.c
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                lin4.c
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert!(lin4.b.iter().any(|&v| v.abs() > 1.0e-4));

            // 2. inverse_fd_all: 0-ULP bit-exact + DfDa matches exact mass matrix M + h*D!
            let id1 = i1[env_id].as_ref().expect("i1 ok");
            let id4 = i4[env_id].as_ref().expect("i4 ok");
            assert_eq!(
                id1.df_dq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                id4.df_dq.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                id1.df_dv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                id4.df_dv.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                id1.df_da.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                id4.df_da.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let m = mm4[env_id].as_ref().expect("mass ok");
            // Under ImplicitFast with damping d = [0.15, 0.10], effective inertia is M + dt * diag(d)!
            let damp = [0.15, 0.10];
            for r in 0..2 {
                for c in 0..2 {
                    let expected = m[r * 2 + c] + if r == c { 0.005 * damp[r] } else { 0.0 };
                    assert!(
                        (id4.df_da_at(r, c) - expected).abs() < 1.0e-6,
                        "env {env_id} DfDa[{r},{c}]={} != M_eff={expected}",
                        id4.df_da_at(r, c)
                    );
                }
            }

            // 3. extract_forward_snapshot_all: 0-ULP bit-exact Level-2 parity snapshot!
            let snap1 = s1[env_id].as_ref().expect("s1 ok");
            let snap4 = s4[env_id].as_ref().expect("s4 ok");
            assert_eq!(
                snap1
                    .snapshot
                    .qacc
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                snap4
                    .snapshot
                    .qacc
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                snap1
                    .snapshot
                    .actuator_force
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                snap4
                    .snapshot
                    .actuator_force
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(snap4.snapshot.site_xpos.len(), 3);
            assert_eq!(
                snap1
                    .snapshot
                    .site_xpos
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                snap4
                    .snapshot
                    .site_xpos
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );

            // 4. check_fwdinv_all: 0-ULP bit-exact & algebraic discrepancy < 1e-10!
            let fi1 = f1[env_id].as_ref().expect("f1 ok");
            let fi4 = f4[env_id].as_ref().expect("f4 ok");
            assert_eq!(
                fi1.qacc_discrete
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                fi4.qacc_discrete
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert!(
                fi4.receipt.passed && fi4.receipt.linf_abs_err < 1.0e-10,
                "env {env_id} check_fwdinv failed: {:?}",
                fi4.receipt
            );

            // 5. All 4 queries left committed scene state 0-ULP untouched!
            let (q_after, v_after, t_after) = b4
                .with_scene(env_id, |s| {
                    (
                        s.world.qpos().to_vec(),
                        s.world.qvel().to_vec(),
                        s.world.time_s(),
                    )
                })
                .unwrap();
            assert_eq!(q_after, before_states[env_id].0);
            assert_eq!(v_after, before_states[env_id].1);
            assert_eq!(t_after.to_bits(), before_states[env_id].2.to_bits());
        }

        // 6. Per-env control mismatch in non-mutating queries fails cleanly without quarantining!
        let bad_ctrls = vec![vec![0.0]; 4];
        assert!(
            b4.transition_fd_all(0.005, &bad_ctrls, fd_cfg)
                .unwrap()
                .iter()
                .all(Result::is_err)
        );
        assert!(
            b4.extract_forward_snapshot_all(0.005, &bad_ctrls)
                .unwrap()
                .iter()
                .all(Result::is_err)
        );
        assert!(
            b4.check_fwdinv_all(0.005, &bad_ctrls, 1.0e-9)
                .unwrap()
                .iter()
                .all(Result::is_err)
        );
        for env_id in 0..4 {
            assert!(!b4.is_quarantined(env_id).unwrap());
        }
    }

    #[test]
    fn parallel_domain_randomization_diverges_physics_is_atomic_and_bit_exact_across_workers() {
        let xml = r#"
<mujoco model="dr_slider_arm">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="arm" pos="0 0 0.5">
      <joint name="j_arm" type="hinge" axis="0 1 0" damping="0.1"/>
      <inertial pos="0.15 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="arm_geom" type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a_arm" joint="j_arm" kp="25" kv="2.0" ctrlrange="-2 2"/>
  </actuator>
  <sensor>
    <jointpos name="s_q" joint="j_arm"/>
    <jointvel name="s_v" joint="j_arm"/>
  </sensor>
</mujoco>"#;

        let mut b1 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("build 1-worker batch");
        let mut b4 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("build 4-worker batch");

        let cp0_1 = b1.checkpoint_full_all();
        let cp0_4 = b4.checkpoint_full_all();

        let specs = vec![
            DomainRandomizationSpec::default()
                .with_gravity([0.0, 0.0, -1.62])
                .with_geom_sliding_friction("floor", 0.25)
                .with_actuator_gain("a_arm", 12.0)
                .with_actuator_kv("a_arm", 1.0),
            DomainRandomizationSpec::default()
                .with_gravity([0.0, 0.0, -9.81])
                .with_geom_sliding_friction("floor", 0.55)
                .with_actuator_gain("a_arm", 35.0)
                .with_actuator_kv("a_arm", 2.5),
            DomainRandomizationSpec::default()
                .with_gravity([0.0, 0.0, -15.0])
                .with_geom_sliding_friction("floor", 0.85)
                .with_actuator_gain("a_arm", 65.0)
                .with_actuator_kv("a_arm", 4.0),
            DomainRandomizationSpec::default()
                .with_gravity([0.0, 0.0, -24.79])
                .with_fluid_medium(FluidMedium::air(fs_ga::Vec3::new(2.0, 0.0, 0.0)))
                .with_actuator_gain("a_arm", 90.0)
                .with_actuator_kv("a_arm", 5.0),
        ];

        for r in b1.apply_domain_randomization_all(&specs).unwrap() {
            r.expect("b1 DR ok");
        }
        for r in b4.apply_domain_randomization_all(&specs).unwrap() {
            r.expect("b4 DR ok");
        }

        // Step with identical setpoint across all 4 randomized envs: trajectories diverge by gain/gravity
        // and remain 0-ULP bit-exact between 1 worker and 4 workers.
        let ctrls = vec![vec![0.8]; 4];
        let mut obs1 = Vec::new();
        let mut obs4 = Vec::new();
        for _ in 0..25 {
            obs1 = b1.step_ctrl_and_observe_all(0.005, &ctrls).unwrap();
            obs4 = b4.step_ctrl_and_observe_all(0.005, &ctrls).unwrap();
        }
        let mut q_final = Vec::with_capacity(4);
        for e in 0..4 {
            let (_, o1) = obs1[e].as_ref().expect("b1 step ok");
            let (_, o4) = obs4[e].as_ref().expect("b4 step ok");
            assert_eq!(
                o1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                o4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "1-vs-4 worker DR parity failed on env {e}"
            );
            q_final.push(o4[0]);
        }
        // Stronger actuator kp (env 2/3) reaches larger angle than weak actuator (env 0)
        // under gravity opposing rotation; all 4 trajectories are distinct.
        assert!(q_final[0] != q_final[1] && q_final[1] != q_final[2]);

        // Atomic rollback check: valid gravity + invalid geom name on env 1 leaves env 1's
        // gravity and quarantine state completely untouched!
        let mut bad_specs = vec![DomainRandomizationSpec::default(); 4];
        bad_specs[1] = DomainRandomizationSpec::default()
            .with_gravity([0.0, 0.0, -3.71])
            .with_geom_sliding_friction("no_such_geom", 0.5);
        let bad_res = b4.apply_domain_randomization_all(&bad_specs).unwrap();
        assert!(bad_res[0].is_ok());
        assert!(bad_res[1].is_err());
        assert!(!b4.is_quarantined(1).unwrap());
        let g1_after = b4
            .with_scene(1, |s| s.world.config().gravity_world)
            .unwrap();
        assert_eq!(g1_after, [0.0, 0.0, -9.81]);

        // Full checkpoint restore rolls back gravity, friction, fluid medium, and actuator gains
        // so all 4 envs replay identically to their un-randomized baseline!
        for r in b1.restore_full_all(&cp0_1).unwrap() {
            r.unwrap();
        }
        for r in b4.restore_full_all(&cp0_4).unwrap() {
            r.unwrap();
        }
        for e in 0..4 {
            let (g, mu, kp, kv) = b4
                .with_scene(e, |s| {
                    let gid = s.geom_id_by_name["floor"];
                    (
                        s.world.config().gravity_world,
                        s.world.geom_friction(gid).unwrap()[0],
                        s.actuator_gain(0).unwrap(),
                        s.actuator_kv(0).unwrap(),
                    )
                })
                .unwrap();
            assert_eq!(g, [0.0, 0.0, -9.81]);
            assert!((mu - 0.6).abs() < 1.0e-12);
            assert!((kp - 25.0).abs() < 1.0e-12);
            assert!((kv - 2.0).abs() < 1.0e-12);
        }
    }

    #[test]
    fn scene_batch_ou_noise_and_delayed_sensor_bank_1_vs_4_worker_parity() {
        let xml = r#"
<mujoco model="batch_delay_ou">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="arm" pos="0 0 1.0">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <geom name="ball" type="sphere" size="0.04"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m" joint="j" gear="2.0"/>
  </actuator>
  <sensor>
    <jointpos name="s_del" joint="j" nsample="16" delay="0.015" interval="0.005" interp="linear" noise="0.01"/>
    <jointpos name="s_live" joint="j" nsample="0" delay="0"/>
  </sensor>
</mujoco>"#;

        let mut b1 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("1-worker batch");
        let mut b4 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("4-worker batch");

        let mut banks1: Vec<RoboticsSensorBank> = b1
            .build_delayed_sensor_banks_all(None, "batch-delay-test")
            .into_iter()
            .map(|r| r.expect("bank1"))
            .collect();
        let mut banks4: Vec<RoboticsSensorBank> = b4
            .build_delayed_sensor_banks_all(None, "batch-delay-test")
            .into_iter()
            .map(|r| r.expect("bank4"))
            .collect();

        let mut ou1: Vec<OuControlNoise> = (0..4)
            .map(|i| OuControlNoise::new(1, 0.05, 0.8, 1000 + i as u64).unwrap())
            .collect();
        let mut ou4: Vec<OuControlNoise> = (0..4)
            .map(|i| OuControlNoise::new(1, 0.05, 0.8, 1000 + i as u64).unwrap())
            .collect();

        let base_ctrls = vec![vec![0.5_f64]; 4];
        for step in 0..8 {
            let r1 = b1
                .step_ctrl_with_ou_noise_all(0.005, &base_ctrls, &mut ou1)
                .unwrap();
            let r4 = b4
                .step_ctrl_with_ou_noise_all(0.005, &base_ctrls, &mut ou4)
                .unwrap();
            for e in 0..4 {
                assert!(r1[e].is_ok() && r4[e].is_ok());
            }
            let d1 = b1
                .step_ctrl_and_observe_delayed_all(0.005, &base_ctrls, &mut banks1, Some((42, step)))
                .unwrap();
            let d4 = b4
                .step_ctrl_and_observe_delayed_all(0.005, &base_ctrls, &mut banks4, Some((42, step)))
                .unwrap();
            for e in 0..4 {
                let (_, o1) = d1[e].as_ref().unwrap();
                let (_, o4) = d4[e].as_ref().unwrap();
                assert_eq!(o1, o4, "0-ULP 1-vs-4 parity on delayed noisy obs env {e} step {step}");
            }
        }

        // Delayed noiseless sensor lags behind live sensor, and distinct OU seeds diverge envs.
        let mut q_envs = Vec::new();
        for e in 0..4 {
            let t = b4.with_scene(e, |s| s.world.time_s()).unwrap();
            let mut del = [0.0_f64; 2];
            banks4[e].read_delayed(t, &mut del).unwrap();
            assert!(
                (del[0] - del[1]).abs() > 1.0e-3,
                "15ms delayed sensor ({}) must lag live sensor ({}) on env {e}",
                del[0],
                del[1]
            );
            q_envs.push(del[1]);
        }
        assert!(q_envs[0] != q_envs[1] && q_envs[1] != q_envs[2]);

        // Rigid-only scene fails closed on flex_frictions override without mutating state.
        let bad_flex = vec![
            DomainRandomizationSpec::default()
                .with_gravity([0.0, 0.0, -1.62])
                .with_flex_friction("cloth", 0.4);
            4
        ];
        for r in b4.apply_domain_randomization_all(&bad_flex).unwrap() {
            assert!(r.is_err());
        }
        assert_eq!(
            b4.with_scene(0, |s| s.world.config().gravity_world).unwrap(),
            [0.0, 0.0, -9.81]
        );

        // Pre-step bank dimension validation rejects mismatched banks without stepping physics!
        let t_before = b4.with_scene(0, |s| s.world.time_s()).unwrap();
        let mut wrong_banks: Vec<RoboticsSensorBank> = (0..4)
            .map(|_| RoboticsSensorBank::new(Vec::new(), 0.0, &[]).unwrap())
            .collect();
        assert!(
            b4.step_ctrl_and_observe_delayed_all(0.005, &base_ctrls, &mut wrong_banks, None)
                .is_err()
        );
        assert_eq!(b4.with_scene(0, |s| s.world.time_s()).unwrap(), t_before);
    }

    #[test]
    fn batch_parallel_flat_tactile_patch_at_site_has_zero_ulp_worker_parity() {
        let xml = r#"
<mujoco model="batch_tactile_patch">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="probe" pos="0 0 -0.006">
      <joint name="j_x" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="pad_skin" type="sphere" size="0.01" contype="0" conaffinity="0"/>
      <site name="pad_site" pos="0 0 0"/>
    </body>
  </worldbody>
</mujoco>"#;
        let mut b1 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("b1");
        let mut b4 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("b4");
        for e in 0..4 {
            let vx = 0.1 * (e as f64 + 1.0);
            b1.with_scene_mut(e, |s| s.world.reset_state(0.0, &[0.0], &[vx]))
                .unwrap()
                .unwrap();
            b4.with_scene_mut(e, |s| s.world.reset_state(0.0, &[0.0], &[vx]))
                .unwrap()
                .unwrap();
        }
        let p1 = b1
            .evaluate_flat_tactile_patch_at_site_all("pad_site", 2, 2, 0.005, 0.005, 0.0, true)
            .expect("p1");
        let p4 = b4
            .evaluate_flat_tactile_patch_at_site_all("pad_site", 2, 2, 0.005, 0.005, 0.0, true)
            .expect("p4");
        for e in 0..4 {
            let v1 = p1[e].as_ref().expect("env ok");
            let v4 = p4[e].as_ref().expect("env ok");
            assert_eq!(v1, v4, "0-ULP 1-vs-4 tactile patch parity env {e}");
            assert_eq!(v1.len(), 12);
            assert!((v1[0] - 0.006).abs() < 1.0e-12);
            let expected_slip = -0.1 * (e as f64 + 1.0);
            assert!((v1[4] - expected_slip).abs() < 1.0e-12);
        }
        assert!(
            b4.evaluate_flat_tactile_patch_at_site_all("pad_site", 0, 2, 0.01, 0.01, 0.0, false)
                .is_err()
        );
    }

    #[test]
    fn batch_drivetrain_presets_domain_randomization_and_zero_ulp_worker_parity() {
        let xml = r#"<mujoco model="batch_drivetrain_rl">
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
        let mut b1 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("b1");
        let mut b4 = LoadedRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("b4");
        for batch in [&mut b1, &mut b4] {
            let sh_ids = batch
                .add_joint_drivetrain_preset_by_name_all("shoulder_pitch", "optimus_rotary_shoulder")
                .expect("attach harmonic shoulder");
            let el_ids = batch
                .add_joint_drivetrain_preset_by_name_all("elbow_pitch", "unitree_g1_qdd_knee")
                .expect("attach qdd elbow");
            assert_eq!(sh_ids, vec![0, 0, 0, 0]);
            assert_eq!(el_ids, vec![1, 1, 1, 1]);
            // Unknown joint must fail closed without mutating any env.
            assert!(
                batch
                    .add_joint_drivetrain_preset_by_name_all("missing_joint", "cycloidal_hip")
                    .is_err()
            );
        }

        // Per-env sim-to-real actuator randomization:
        //   env 0: nominal 52 V bus, 1.0x friction
        //   env 1: severely sagged 18 V bus + 4.0x cold grease friction
        //   env 2: 0.6x compliant flexspline
        //   env 3: 1.5x stiffer flexspline
        let dr_specs = vec![
            DomainRandomizationSpec::default(),
            DomainRandomizationSpec::default()
                .with_drivetrain_bus_voltage(0, 18.0)
                .with_drivetrain_friction_scale(0, 4.0),
            DomainRandomizationSpec::default().with_drivetrain_stiffness_scale(0, 0.6),
            DomainRandomizationSpec::default().with_drivetrain_stiffness_scale(0, 1.5),
        ];
        for batch in [&mut b1, &mut b4] {
            let res = batch
                .apply_domain_randomization_all(&dr_specs)
                .expect("apply dr");
            assert!(res.iter().all(|r| r.is_ok()));
        }

        // Atomic rollback verification: valid bus change + invalid friction scale rolls back cleanly!
        let mut bad_dr = vec![DomainRandomizationSpec::default(); 4];
        bad_dr[0] = DomainRandomizationSpec::default()
            .with_drivetrain_bus_voltage(0, 12.0)
            .with_drivetrain_friction_scale(0, -1.0);
        let bad_res = b4.apply_domain_randomization_all(&bad_dr).expect("bad dr");
        assert!(bad_res[0].is_err());
        assert_eq!(
            b4.with_scene(0, |s| s.drivetrain_spec(0).unwrap().motor.bus_voltage_v)
                .unwrap(),
            52.0,
            "failed DomainRandomizationSpec must roll back drivetrain bus voltage atomically"
        );

        let per_env_cmds = vec![
            vec![
                DrivetrainCommand::MotorEncoderPd {
                    target_q: -0.45,
                    target_qd: 0.0,
                    kp_joint: 220.0,
                    kd_joint: 20.0,
                    ff_torque: 0.0,
                },
                DrivetrainCommand::JointPd {
                    target_q: -0.30,
                    target_qd: 0.0,
                    kp: 110.0,
                    kd: 10.0,
                    ff_torque: 0.0,
                },
            ];
            4
        ];
        for batch in [&mut b1, &mut b4] {
            let set_res = batch
                .set_drivetrain_commands_all(&per_env_cmds)
                .expect("set cmds");
            assert!(set_res.iter().all(|r| r.is_ok()));
        }

        let empty_ctrls: Vec<Vec<f64>> = vec![Vec::new(); 4];
        for _ in 0..50 {
            let r1 = b1.step_ctrl_default_all(&empty_ctrls).expect("step b1");
            let r4 = b4.step_ctrl_default_all(&empty_ctrls).expect("step b4");
            assert!(r1.iter().all(|r| r.is_ok()) && r4.iter().all(|r| r.is_ok()));
        }

        let st1 = b1.drivetrain_states_all();
        let st4 = b4.drivetrain_states_all();
        let rec1 = b1.last_drivetrain_receipts_all();
        let rec4 = b4.last_drivetrain_receipts_all();
        assert_eq!(st1, st4, "0-ULP 1-vs-4 worker parity on drivetrain_states_all");
        assert_eq!(rec1, rec4, "0-ULP 1-vs-4 worker parity on last_drivetrain_receipts_all");

        let q_env0 = b4.with_scene(0, |s| s.world.qpos()[0]).unwrap();
        let q_env1 = b4.with_scene(1, |s| s.world.qpos()[0]).unwrap();
        assert!(
            q_env0 < -0.15 && q_env0 < q_env1,
            "nominal 52 V shoulder ({q_env0}) must lift faster than 18 V sagged / 4x-friction env ({q_env1})"
        );

        // Shared DC bus attachment + per-env SoC domain randomization + 0-ULP 1-vs-4 parity:
        for batch in [&mut b1, &mut b4] {
            batch
                .set_shared_dc_bus_preset_all("optimus_52v_pack", 0.90)
                .expect("attach shared 52V pack");
        }
        let soc_dr = vec![
            DomainRandomizationSpec::default().with_shared_dc_bus_soc(0.95),
            DomainRandomizationSpec::default().with_shared_dc_bus_soc(0.25),
            DomainRandomizationSpec::default().with_shared_dc_bus_soc(0.60),
            DomainRandomizationSpec::default().with_shared_dc_bus_soc(0.80),
        ];
        for batch in [&mut b1, &mut b4] {
            let r = batch
                .apply_domain_randomization_all(&soc_dr)
                .expect("apply soc dr");
            assert!(r.iter().all(|x| x.is_ok()));
            for _ in 0..10 {
                let sr = batch.step_ctrl_default_all(&empty_ctrls).expect("step bus");
                assert!(sr.iter().all(|x| x.is_ok()));
            }
        }
        assert_eq!(
            b1.shared_dc_bus_states_all(),
            b4.shared_dc_bus_states_all(),
            "0-ULP 1-vs-4 worker parity on shared_dc_bus_states_all"
        );
        assert_eq!(
            b1.last_shared_dc_bus_receipts_all(),
            b4.last_shared_dc_bus_receipts_all(),
            "0-ULP 1-vs-4 worker parity on last_shared_dc_bus_receipts_all"
        );
    }

    #[test]
    fn wave_r3_2_thread_scratch_flat_rollout_split_step_and_inertial_dr() {
        let xml = r#"
        <mujoco model="batch_r3_2">
          <option timestep="0.005" gravity="0 0 -9.81"/>
          <worldbody>
            <geom name="floor" type="plane" size="5 5 0.1"/>
            <body name="arm" pos="0 0 0.8">
              <joint name="hinge" type="hinge" axis="0 1 0" damping="0.1" armature="0.02"/>
              <inertial pos="0.25 0 0" mass="1.5" diaginertia="0.05 0.05 0.05"/>
              <geom name="arm_geom" type="sphere" pos="0.25 0 0" size="0.08"/>
            </body>
          </worldbody>
          <actuator>
            <motor name="m0" joint="hinge" gear="1.0"/>
          </actuator>
        </mujoco>
        "#;
        let import_opts = RobotImportOptions::default();
        let load_opts = RoboticsImportOptions::default();
        let nsim = 12usize;
        let n_steps = 15usize;

        // 1. ThreadScratchSceneBatch allocates only `pool_size` (4) scratch scenes for 12 envs.
        let mut ts_batch =
            ThreadScratchSceneBatch::from_mjcf_str(xml, nsim, 4, &import_opts, &load_opts)
                .expect("thread scratch batch");
        assert_eq!(ts_batch.storage_mode(), BatchStorageMode::ThreadScratch);
        assert_eq!(ts_batch.env_count(), nsim);
        assert_eq!(ts_batch.scratch_scene_count(), 4);
        let sdim = ts_batch.state_dim();
        let nu = ts_batch.ctrl_dim();
        assert_eq!(nu, 1);

        // Fail-closed check: enable_sleep == true must be refused in ThreadScratch mode.
        let mut sleep_opts = RoboticsImportOptions::default();
        sleep_opts.base_config.enable_sleep = true;
        assert!(
            ThreadScratchSceneBatch::from_mjcf_str(xml, 4, 2, &import_opts, &sleep_opts).is_err(),
            "ThreadScratch must fail closed when enable_sleep == true"
        );

        // 2. Compare ThreadScratch rollout_flat_into vs Persistent rollout_flat_into vs serial scene (0-ULP!).
        let mut p_batch =
            LoadedRoboticsSceneBatch::from_mjcf_str(xml, nsim, 4, &import_opts, &load_opts)
                .expect("persistent batch");
        assert_eq!(p_batch.storage_mode(), BatchStorageMode::Persistent);

        let mut ctrl_flat = vec![0.0_f64; nsim * n_steps * nu];
        for i in 0..nsim {
            for k in 0..n_steps {
                ctrl_flat[i * n_steps + k] = (i as f64 - 5.0) * 0.4 + (k as f64) * 0.05;
            }
        }
        let init_states = ts_batch.states_flat().to_vec();
        let mut ts_out = vec![0.0_f64; nsim * n_steps * sdim];
        let mut p_out = vec![0.0_f64; nsim * n_steps * sdim];
        let mut ts_status = vec![RolloutEnvStatus::default(); nsim];
        let mut p_status = vec![RolloutEnvStatus::default(); nsim];

        ts_batch
            .rollout_flat_into(0.005, n_steps, &ctrl_flat, Some(&init_states), &mut ts_out, &mut ts_status)
            .expect("ts rollout");
        p_batch
            .rollout_flat_into(0.005, n_steps, &ctrl_flat, Some(&init_states), &mut p_out, &mut p_status)
            .expect("p rollout");

        for i in 0..nsim {
            assert_eq!(ts_status[i].completed_steps, n_steps);
            assert_eq!(ts_status[i].diverged_at_step, None);
            assert_eq!(p_status[i].completed_steps, n_steps);
            assert_eq!(p_status[i].diverged_at_step, None);
        }
        for idx in 0..ts_out.len() {
            assert_eq!(
                ts_out[idx].to_bits(),
                p_out[idx].to_bits(),
                "0-ULP mismatch between ThreadScratch and Persistent rollout at word {idx}"
            );
        }

        // Verify env 3 matches single standalone LoadedRoboticsScene::step_ctrl to 0 ULP.
        let mut solo = LoadedRoboticsScene::from_mjcf_str(xml, &import_opts, &load_opts).expect("solo");
        for k in 0..n_steps {
            solo.step_ctrl(0.005, &[ctrl_flat[3 * n_steps + k]])
                .expect("solo step");
        }
        let mut solo_st = vec![0.0_f64; sdim];
        solo.pack_flat_state_into(&mut solo_st).expect("solo pack");
        let ts_env3_final = &ts_out[((3 * n_steps + (n_steps - 1)) * sdim)..((3 * n_steps + n_steps) * sdim)];
        for d in 0..sdim {
            assert_eq!(
                ts_env3_final[d].to_bits(),
                solo_st[d].to_bits(),
                "0-ULP mismatch between ThreadScratch and standalone LoadedRoboticsScene at dim {d}"
            );
        }

        // 3. Divergence/NaN isolation: inject NaN at env 2 step 4 -> env 2 latches step 4 while peers finish!
        let mut bad_ctrl = ctrl_flat.clone();
        bad_ctrl[2 * n_steps + 4] = f64::NAN;
        let mut iso_out = vec![0.0_f64; nsim * sdim];
        let mut iso_status = vec![RolloutEnvStatus::default(); nsim];
        ts_batch
            .rollout_flat_into(0.005, n_steps, &bad_ctrl, Some(&init_states), &mut iso_out, &mut iso_status)
            .expect("isolated rollout");
        assert_eq!(iso_status[2].diverged_at_step, Some(4));
        assert_eq!(iso_status[2].completed_steps, 4);
        assert!(iso_status[2].error.is_some());
        for i in 0..nsim {
            if i != 2 {
                assert_eq!(iso_status[i].diverged_at_step, None);
                assert_eq!(iso_status[i].completed_steps, n_steps);
            }
        }

        // 4. Persistent split step1_all + step2_continue_all wakes sleeping tree when extra_qfrc != 0 (batch.cc:870-871).
        let mut sleep_batch =
            LoadedRoboticsSceneBatch::from_mjcf_str(xml, 2, 2, &import_opts, &sleep_opts)
                .expect("sleep batch");
        sleep_batch
            .with_scene_mut(0, |s| s.world.set_tree_awake(0, false))
            .expect("env 0")
            .expect("sleep tree 0");
        sleep_batch
            .with_scene_mut(1, |s| s.world.set_tree_awake(0, false))
            .expect("env 1")
            .expect("sleep tree 1");
        let s1 = sleep_batch.step1_all(0.005).expect("step1_all");
        assert!(s1.iter().all(|r| r.is_ok()));
        let ctrls_zero: [&[f64]; 2] = [&[0.0], &[0.0]];
        let qfrcs: [&[f64]; 2] = [&[3.0], &[0.0]];
        let s2 = sleep_batch
            .step2_continue_all(&ctrls_zero, Some(&qfrcs))
            .expect("step2_continue_all");
        assert!(s2.iter().all(|r| r.is_ok()));
        assert!(
            sleep_batch.with_scene(0, |s| s.world.tree_awake()[0]).unwrap(),
            "nonzero extra_qfrc in step2_continue_all must wake sleeping tree 0"
        );
        assert!(
            !sleep_batch.with_scene(1, |s| s.world.tree_awake()[0]).unwrap(),
            "zero ctrl + zero extra_qfrc must leave tree 1 asleep"
        );

        // 5. Inertial/armature/damping/geom-size DR in DomainRandomizationSpec + atomic rollback.
        let dr_specs = vec![
            DomainRandomizationSpec::default(),
            DomainRandomizationSpec::default()
                .with_body_mass_scale("arm", 2.0)
                .with_body_inertia_scale("arm", 2.0)
                .with_joint_armature("hinge", 0.25)
                .with_joint_damping("hinge", 0.5)
                .with_geom_size_scale("arm_geom", 1.5),
        ];
        let mut dr_batch =
            LoadedRoboticsSceneBatch::from_mjcf_str(xml, 2, 2, &import_opts, &load_opts)
                .expect("dr batch");
        let before_iw0 = dr_batch
            .with_scene(1, |s| s.world.invweight0().dof_invweight0[0])
            .unwrap();
        let dr_res = dr_batch
            .apply_domain_randomization_all(&dr_specs)
            .expect("apply dr");
        assert!(dr_res.iter().all(|r| r.is_ok()));
        let after_iw0 = dr_batch
            .with_scene(1, |s| s.world.invweight0().dof_invweight0[0])
            .unwrap();
        assert!(
            after_iw0 < 0.6 * before_iw0,
            "doubled mass/inertia + 12.5x armature must lower dof_invweight0 via set_const: {before_iw0} -> {after_iw0}"
        );
        // Atomic rollback on invalid trailing override leaves mass/invweight0 untouched!
        let bad_dr = vec![
            DomainRandomizationSpec::default(),
            DomainRandomizationSpec::default()
                .with_body_mass_scale("arm", 5.0)
                .with_geom_size_scale("nonexistent_geom", 2.0),
        ];
        let bad_res = dr_batch
            .apply_domain_randomization_all(&bad_dr)
            .expect("bad dr");
        assert!(bad_res[1].is_err());
        let after_rollback_iw0 = dr_batch
            .with_scene(1, |s| s.world.invweight0().dof_invweight0[0])
            .unwrap();
        assert_eq!(
            after_rollback_iw0.to_bits(),
            after_iw0.to_bits(),
            "failed DomainRandomizationSpec must roll back model mass/inertia & set_const atomically"
        );
    }
}
