//! Persistent worker-pool vectorized RL & VLA rollout executor over
//! [`LoadedFlexRoboticsScene`] environments (coupled rigid articulated robots +
//! 2D curved-rest $CR_1$ shells + 3D hyperelastic tetrahedral `<flexcomp>`
//! deformables, `feature = "robotics-flex"`).
//!
//! Parses and lowers the MJCF/asset bundle **once**, shares immutable `Arc`
//! rigid mesh/hull assets across all `env_count` independent environments, and
//! executes parallel coupled deformable rollouts + Z-buffered deformable+rigid
//! VLA camera rendering with a persistent hybrid spin-before-park worker pool
//! (`0`-ULP bit-exact across `1` vs `N` workers).
//!
//! Faulting environments (e.g. `NaN` action or solver refusal) are quarantined
//! independently without stalling healthy peer environments and recover cleanly
//! via [`LoadedFlexRoboticsSceneBatch::reset_subset_to_neutral`],
//! [`LoadedFlexRoboticsSceneBatch::reset_subset_to_keyframe`],
//! [`LoadedFlexRoboticsSceneBatch::reset_to_neutral_all`],
//! [`LoadedFlexRoboticsSceneBatch::reset_to_keyframe_all`], or
//! [`LoadedFlexRoboticsSceneBatch::restore_full_all`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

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
use fs_mbd::articulated::fluid::FluidMedium;
use fs_mbd_material::RobotImportOptions;
use fs_scenario::sensor::SensorSamplingSpec;

use crate::robotics_flex::{
    FlexCompRuntimeError, LoadedFlexRoboticsCheckpoint, LoadedFlexRoboticsScene,
    LoadedFlexStepReport,
};
use crate::robotics_import::{
    CameraFrame, CameraOutputMask, LoadedRoboticsScene, RoboticsImportError, RoboticsImportOptions,
    StereoCameraPair, ZipReadLimits, parse_and_lower_mjcf_with_source,
    parse_and_lower_mjz_with_source,
};
pub use crate::robotics_scene_batch::DomainRandomizationSpec;
use crate::robotics_sensors::RoboticsSensorBank;
use crate::robotics_world::SpatialJacobian;
use crate::robotics_world_batch::{BatchPoolStats, DEFAULT_SPIN_BEFORE_PARK_US};

const SPIN_CHECK_STRIDE: u32 = 32;
const QUARANTINED_MSG: &str = "environment is quarantined after prior step failure";
const PANIC_MSG: &str = "worker panicked while stepping LoadedFlexRoboticsScene";

enum FlexBatchTask {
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
    FlexCentersOfMass {
        flex_idx: usize,
        quarantined: Vec<bool>,
    },
    EvalSensors {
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
    ResetNeutralAll,
    ResetKeyframeAll {
        names: Vec<String>,
    },
    RestoreFullAll {
        checkpoints: Vec<LoadedFlexRoboticsCheckpoint>,
    },
    ApplyDomainRandomization {
        specs: Vec<DomainRandomizationSpec>,
        quarantined: Vec<bool>,
    },
}

enum FlexBatchOutcome {
    Step(Result<LoadedFlexStepReport, FlexCompRuntimeError>),
    StepAndObserve(Result<(LoadedFlexStepReport, Vec<f64>), FlexCompRuntimeError>),
    StepObserveAndRender {
        result: Result<(LoadedFlexStepReport, Vec<f64>, CameraFrame), FlexCompRuntimeError>,
        quarantine: bool,
    },
    CameraFrame {
        result: Result<CameraFrame, FlexCompRuntimeError>,
        panicked: bool,
    },
    StereoCameraPair {
        result: Result<StereoCameraPair, FlexCompRuntimeError>,
        panicked: bool,
    },
    Point3 {
        result: Result<[f64; 3], FlexCompRuntimeError>,
        panicked: bool,
    },
    Pose {
        result: Result<Se3, FlexCompRuntimeError>,
        panicked: bool,
    },
    Jacobian {
        result: Result<SpatialJacobian, FlexCompRuntimeError>,
        panicked: bool,
    },
    VecF64 {
        result: Result<Vec<f64>, FlexCompRuntimeError>,
        panicked: bool,
    },
    Unit {
        result: Result<(), FlexCompRuntimeError>,
        panicked: bool,
    },
    Mutate {
        result: Result<(), FlexCompRuntimeError>,
        panicked: bool,
    },
}

impl FlexBatchOutcome {
    fn quarantine_update(&self) -> Option<bool> {
        match self {
            Self::Step(res) => res.is_err().then_some(true),
            Self::StepAndObserve(res) => res.is_err().then_some(true),
            Self::StepObserveAndRender { quarantine, .. } => (*quarantine).then_some(true),
            Self::CameraFrame { panicked, .. }
            | Self::StereoCameraPair { panicked, .. }
            | Self::Point3 { panicked, .. }
            | Self::Pose { panicked, .. }
            | Self::Jacobian { panicked, .. }
            | Self::VecF64 { panicked, .. } => panicked.then_some(true),
            Self::Unit { result, panicked } => {
                if *panicked {
                    Some(true)
                } else if result.is_ok() {
                    Some(false)
                } else {
                    None
                }
            }
            Self::Mutate { panicked, .. } => panicked.then_some(true),
        }
    }

    fn into_step(self) -> Result<LoadedFlexStepReport, FlexCompRuntimeError> {
        match self {
            Self::Step(r) => r,
            _ => unreachable!("step dispatch always produces Step outcomes"),
        }
    }

    fn into_step_and_observe(
        self,
    ) -> Result<(LoadedFlexStepReport, Vec<f64>), FlexCompRuntimeError> {
        match self {
            Self::StepAndObserve(r) => r,
            _ => unreachable!("step_and_observe dispatch always produces StepAndObserve outcomes"),
        }
    }

    fn into_step_observe_and_render(
        self,
    ) -> Result<(LoadedFlexStepReport, Vec<f64>, CameraFrame), FlexCompRuntimeError> {
        match self {
            Self::StepObserveAndRender { result, .. } => result,
            _ => unreachable!(
                "step_observe_and_render dispatch always produces StepObserveAndRender outcomes"
            ),
        }
    }

    fn into_camera_frame(self) -> Result<CameraFrame, FlexCompRuntimeError> {
        match self {
            Self::CameraFrame { result, .. } => result,
            _ => unreachable!("camera render dispatch always produces CameraFrame outcomes"),
        }
    }

    fn into_stereo_pair(self) -> Result<StereoCameraPair, FlexCompRuntimeError> {
        match self {
            Self::StereoCameraPair { result, .. } => result,
            _ => unreachable!("stereo render dispatch always produces StereoCameraPair outcomes"),
        }
    }

    fn into_point3(self) -> Result<[f64; 3], FlexCompRuntimeError> {
        match self {
            Self::Point3 { result, .. } => result,
            _ => unreachable!("point3 dispatch always produces Point3 outcomes"),
        }
    }

    fn into_pose(self) -> Result<Se3, FlexCompRuntimeError> {
        match self {
            Self::Pose { result, .. } => result,
            _ => unreachable!("pose dispatch always produces Pose outcomes"),
        }
    }

    fn into_jacobian(self) -> Result<SpatialJacobian, FlexCompRuntimeError> {
        match self {
            Self::Jacobian { result, .. } => result,
            _ => unreachable!("jacobian dispatch always produces Jacobian outcomes"),
        }
    }

    fn into_vec_f64(self) -> Result<Vec<f64>, FlexCompRuntimeError> {
        match self {
            Self::VecF64 { result, .. } => result,
            _ => unreachable!("vec_f64 dispatch always produces VecF64 outcomes"),
        }
    }

    fn into_unit(self) -> Result<(), FlexCompRuntimeError> {
        match self {
            Self::Unit { result, .. } | Self::Mutate { result, .. } => result,
            _ => unreachable!("reset/restore/mutate dispatch always produces Unit/Mutate outcomes"),
        }
    }
}

struct FlexPoolShared {
    // Read callbacks can nest. Dispatch holds exclusive batch access until
    // all workers release their per-item guards.
    scenes: Vec<RwLock<LoadedFlexRoboticsScene>>,
    worker_ranges: Vec<Range<usize>>,
    worker_outcomes: Vec<Mutex<Vec<FlexBatchOutcome>>>,
    task: RwLock<Option<Arc<FlexBatchTask>>>,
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
/// [`LoadedFlexRoboticsScene`] deformable robotics RL & VLA environments.
pub struct LoadedFlexRoboticsSceneBatch {
    shared: Arc<FlexPoolShared>,
    quarantined: Vec<bool>,
    workers: Vec<JoinHandle<()>>,
}

impl LoadedFlexRoboticsSceneBatch {
    /// Construct a batch owning `scenes` backed by up to `num_workers` persistent
    /// background threads.
    ///
    /// When `num_workers == 1` or `scenes.len() <= 1`, no background threads are
    /// spawned and batches run inline on the calling thread.
    pub fn new(
        scenes: Vec<LoadedFlexRoboticsScene>,
        num_workers: usize,
    ) -> Result<Self, FlexCompRuntimeError> {
        if num_workers == 0 {
            return Err(FlexCompRuntimeError::InvalidParameter {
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
        let locked_scenes: Vec<RwLock<LoadedFlexRoboticsScene>> =
            scenes.into_iter().map(RwLock::new).collect();
        let shared = Arc::new(FlexPoolShared {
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
                .name(format!("fs-flex-batch-{wid}"))
                .spawn(move || worker_loop(&shared_clone, wid, range));
            match spawn_res {
                Ok(handle) => workers.push(handle),
                Err(e) => {
                    shutdown_workers(&shared, &mut workers);
                    return Err(FlexCompRuntimeError::InvalidParameter {
                        field: "num_workers",
                        detail: format!("failed to spawn flex batch worker thread: {e}"),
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

    /// Parse and lower an MJCF XML string **once**, then materialize `env_count`
    /// independent coupled rigid+deformable environments sharing all compiled `Arc`
    /// rigid hull/mesh assets.
    pub fn from_mjcf_str(
        xml: &str,
        env_count: usize,
        num_workers: usize,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, FlexCompRuntimeError> {
        Self::from_mjcf_with_assets(
            xml,
            "",
            &BTreeMap::new(),
            &BTreeMap::new(),
            &MjcfParseOptions::default(),
            env_count,
            num_workers,
            import_opts,
            load_opts,
        )
    }

    /// Parse and lower an MJCF XML string with in-memory `<include>` files and binary
    /// mesh assets **once**, then materialize `env_count` independent coupled
    /// rigid+deformable environments.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mjcf_with_assets(
        xml: &str,
        entry_dir: &str,
        virtual_xml_files: &BTreeMap<String, String>,
        binary_assets: &BTreeMap<String, Vec<u8>>,
        parse_opts: &MjcfParseOptions,
        env_count: usize,
        num_workers: usize,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, FlexCompRuntimeError> {
        let (imported, eff_load, source_doc, bundled_assets) = parse_and_lower_mjcf_with_source(
            xml,
            entry_dir,
            virtual_xml_files,
            binary_assets,
            parse_opts,
            import_opts,
            load_opts,
        )?;
        let mut scenes = Vec::with_capacity(env_count);
        for _ in 0..env_count {
            let mut rigid = LoadedRoboticsScene::from_imported(&imported, &eff_load)?;
            rigid.attach_source_mjcf(source_doc.clone(), bundled_assets.clone());
            scenes.push(LoadedFlexRoboticsScene::from_loaded_scene(rigid)?);
        }
        Self::new(scenes, num_workers)
    }

    /// Unpack a self-contained `STORED` `.mjz` robotics bundle **once**, then
    /// materialize `env_count` independent coupled rigid+deformable environments
    /// sharing all `Arc` rigid hull/mesh assets.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mjz_bytes(
        archive_bytes: &[u8],
        archive_stem: Option<&str>,
        zip_limits: ZipReadLimits,
        env_count: usize,
        num_workers: usize,
        import_opts: &RobotImportOptions,
        load_opts: &RoboticsImportOptions,
    ) -> Result<Self, FlexCompRuntimeError> {
        let (imported, eff_load, source_doc, bundled_assets) = parse_and_lower_mjz_with_source(
            archive_bytes,
            archive_stem,
            zip_limits,
            import_opts,
            load_opts,
        )?;
        let mut scenes = Vec::with_capacity(env_count);
        for _ in 0..env_count {
            let mut rigid = LoadedRoboticsScene::from_imported(&imported, &eff_load)?;
            rigid.attach_source_mjcf(source_doc.clone(), bundled_assets.clone());
            scenes.push(LoadedFlexRoboticsScene::from_loaded_scene(rigid)?);
        }
        Self::new(scenes, num_workers)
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
    pub fn is_quarantined(&self, env_id: usize) -> Result<bool, FlexCompRuntimeError> {
        self.quarantined
            .get(env_id)
            .copied()
            .ok_or_else(|| FlexCompRuntimeError::InvalidParameter {
                field: "env_id",
                detail: format!("env_id {env_id} out of range (env_count={})", self.env_count()),
            })
    }

    /// Clear the quarantine flag for environment `env_id`.
    pub fn clear_quarantine(&mut self, env_id: usize) -> Result<(), FlexCompRuntimeError> {
        let n = self.env_count();
        let slot = self.quarantined.get_mut(env_id).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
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
        f: impl FnOnce(&LoadedFlexRoboticsScene) -> R,
    ) -> Result<R, FlexCompRuntimeError> {
        let lock = self.shared.scenes.get(env_id).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "env_id",
                detail: format!("env_id {env_id} out of range (env_count={})", self.env_count()),
            }
        })?;
        let guard = lock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(f(&guard))
    }

    /// Borrow environment `env_id` mutably between batch dispatches (e.g. to attach
    /// K7 pneumatic cavity gas cards, update spring drags, or randomize flex RGBA/masks).
    pub fn with_scene_mut<R>(
        &mut self,
        env_id: usize,
        f: impl FnOnce(&mut LoadedFlexRoboticsScene) -> R,
    ) -> Result<R, FlexCompRuntimeError> {
        let n = self.env_count();
        let lock = self.shared.scenes.get(env_id).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "env_id",
                detail: format!("env_id {env_id} out of range (env_count={n})"),
            }
        })?;
        let mut guard = lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(f(&mut guard))
    }

    /// Advance every non-quarantined coupled rigid+deformable environment by `dt_s`
    /// under per-environment actuator controls `ctrls[env_id]`.
    pub fn step_ctrl_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
    ) -> Result<Vec<Result<LoadedFlexStepReport, FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "dt_s",
                detail: format!("step_ctrl_all timestep must be finite and > 0, got {dt_s}"),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "ctrls",
                detail: format!(
                    "expected {} control vectors, got {}",
                    self.env_count(),
                    ctrls.len()
                ),
            });
        }
        let task = FlexBatchTask::StepCtrl {
            dt_s: Some(dt_s),
            ctrls: ctrls.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_step)
            .collect())
    }

    /// Advance every non-quarantined environment by its MJCF `<option timestep=.../>`
    /// under per-environment actuator controls `ctrls[env_id]`.
    pub fn step_ctrl_default_all(
        &mut self,
        ctrls: &[Vec<f64>],
    ) -> Result<Vec<Result<LoadedFlexStepReport, FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if ctrls.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "ctrls",
                detail: format!(
                    "expected {} control vectors, got {}",
                    self.env_count(),
                    ctrls.len()
                ),
            });
        }
        let task = FlexBatchTask::StepCtrl {
            dt_s: None,
            ctrls: ctrls.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_step)
            .collect())
    }

    /// Fused single-barrier deformable RL rollout step: advance coupled rigid+deformable
    /// physics under `ctrls` and evaluate every declared MJCF sensor in one parallel pass.
    pub fn step_ctrl_and_observe_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
    ) -> Result<
        Vec<Result<(LoadedFlexStepReport, Vec<f64>), FlexCompRuntimeError>>,
        FlexCompRuntimeError,
    > {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "dt_s",
                detail: format!(
                    "step_ctrl_and_observe_all timestep must be finite and > 0, got {dt_s}"
                ),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "ctrls",
                detail: format!(
                    "expected {} control vectors, got {}",
                    self.env_count(),
                    ctrls.len()
                ),
            });
        }
        let task = FlexBatchTask::StepCtrlAndObserve {
            dt_s,
            ctrls: ctrls.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_step_and_observe)
            .collect())
    }

    /// Advance every non-quarantined coupled rigid+deformable environment by `dt_s` under
    /// `base_ctrls` perturbed by per-environment deterministic Ornstein–Uhlenbeck
    /// exploration noise ([`OuControlNoise`]) on the persistent worker pool.
    ///
    /// Validates `dt_s`, slice lengths, and channel dimensions before advancing any RNG.
    /// Quarantined environments do not advance their noise state.
    pub fn step_ctrl_with_ou_noise_all(
        &mut self,
        dt_s: f64,
        base_ctrls: &[Vec<f64>],
        noises: &mut [OuControlNoise],
    ) -> Result<Vec<Result<LoadedFlexStepReport, FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "dt_s",
                detail: format!("dt_s must be finite and > 0, got {dt_s}"),
            });
        }
        let n = self.env_count();
        if base_ctrls.len() != n {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "base_ctrls",
                detail: format!("expected {n} control vectors, got {}", base_ctrls.len()),
            });
        }
        if noises.len() != n {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "noises",
                detail: format!("expected {n} OuControlNoise instances, got {}", noises.len()),
            });
        }
        for i in 0..n {
            if self.quarantined[i] || base_ctrls[i].is_empty() {
                continue;
            }
            if noises[i].state().len() != base_ctrls[i].len() {
                return Err(FlexCompRuntimeError::InvalidParameter {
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
                .map_err(|e| FlexCompRuntimeError::Import(RoboticsImportError::SimControl(e)))?;
            for (dst, &b) in noisy.iter_mut().zip(base.iter()) {
                *dst += b;
            }
            noisy_ctrls.push(noisy);
        }
        self.step_ctrl_all(dt_s, &noisy_ctrls)
    }

    /// Build one per-environment deformable-aware delayed/multi-rate [`RoboticsSensorBank`]
    /// mirroring each environment's declared MJCF `<sensor>` attributes (`nsample`/`delay`/
    /// `interval`/`interp`/`noise`/`cutoff`), seeded with live deformable+rigid readouts.
    pub fn build_delayed_sensor_banks_all(
        &mut self,
        default_sampling: Option<SensorSamplingSpec>,
        noise_provenance: &str,
    ) -> Vec<Result<RoboticsSensorBank, FlexCompRuntimeError>> {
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

    /// Fused single-barrier deformable RL hot loop with delayed/multi-rate/noisy
    /// observations: advances every non-quarantined environment by `dt_s` under `ctrls`
    /// in parallel, records each environment's deformable-aware sensor readout into
    /// `banks[env_id]`, and reads back delayed observations (`read_delayed` when
    /// `noise_key` is `None`, or deterministic Philox `read_delayed_noisy` with per-env
    /// `run_id = base_run_id + env_id` when `noise_key = Some((base_run_id, step))`).
    #[allow(clippy::type_complexity)]
    pub fn step_ctrl_and_observe_delayed_all(
        &mut self,
        dt_s: f64,
        ctrls: &[Vec<f64>],
        banks: &mut [RoboticsSensorBank],
        noise_key: Option<(u64, u64)>,
    ) -> Result<
        Vec<Result<(LoadedFlexStepReport, Vec<f64>), FlexCompRuntimeError>>,
        FlexCompRuntimeError,
    > {
        let n = self.env_count();
        if banks.len() != n {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "banks",
                detail: format!("expected {n} sensor banks, got {}", banks.len()),
            });
        }
        for (env_id, bank) in banks.iter().enumerate() {
            if self.quarantined[env_id] {
                continue;
            }
            let expected_dim = self.with_scene(env_id, |s| s.scene.sensor_bank.total_dim)?;
            if bank.total_dim() != expected_dim {
                return Err(FlexCompRuntimeError::InvalidParameter {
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
                    let t_s = report.world_report.time_s;
                    let rec = bank
                        .record_all(t_s, &raw)
                        .map_err(|e| FlexCompRuntimeError::Import(RoboticsImportError::from(e)));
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
                                Err(err) => out.push(Err(FlexCompRuntimeError::Import(
                                    RoboticsImportError::from(err),
                                ))),
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Fused single-barrier deformable VLA rollout step: apply per-environment kinematic
    /// mocap pose updates, advance coupled rigid+deformable physics by `dt_s` under `ctrls`,
    /// evaluate sensors, and render a Z-buffered deformable+rigid multi-channel camera frame.
    ///
    /// Pre-validates `camera_name` across non-quarantined environments before mutating any
    /// state so a misspelled camera name fails atomically without quarantining environments.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
        Vec<Result<(LoadedFlexStepReport, Vec<f64>, CameraFrame), FlexCompRuntimeError>>,
        FlexCompRuntimeError,
    > {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "dt_s",
                detail: format!("timestep must be finite and > 0, got {dt_s}"),
            });
        }
        if mocap_updates.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "mocap_updates",
                detail: format!(
                    "expected {} mocap update lists, got {}",
                    self.env_count(),
                    mocap_updates.len()
                ),
            });
        }
        if ctrls.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "ctrls",
                detail: format!(
                    "expected {} control vectors, got {}",
                    self.env_count(),
                    ctrls.len()
                ),
            });
        }
        if width == 0 || height == 0 {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "resolution",
                detail: format!("camera resolution must be non-zero, got {width}x{height}"),
            });
        }
        if !(cutoff_m.is_finite() && cutoff_m > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "cutoff_m",
                detail: format!("cutoff_m must be finite and > 0, got {cutoff_m}"),
            });
        }
        // Validate camera presence on all non-quarantined environments prior to mutation.
        for (env_id, lock) in self.shared.scenes.iter().enumerate() {
            if self.quarantined[env_id] {
                continue;
            }
            let guard = lock
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = guard.scene.camera_info_by_name(camera_name)?;
        }

        let task = FlexBatchTask::StepMocapCtrlObserveAndRender {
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
            .map(FlexBatchOutcome::into_step_observe_and_render)
            .collect())
    }

    /// Render Z-buffered rigid+deformable multi-channel VLA camera frames in parallel
    /// across all non-quarantined environments.
    #[allow(clippy::too_many_arguments)]
    pub fn render_camera_channels_all(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<Vec<Result<CameraFrame, FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if width == 0 || height == 0 {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "resolution",
                detail: format!("camera resolution must be non-zero, got {width}x{height}"),
            });
        }
        if !(cutoff_m.is_finite() && cutoff_m > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "cutoff_m",
                detail: format!("cutoff_m must be finite and > 0, got {cutoff_m}"),
            });
        }
        let task = FlexBatchTask::RenderCameraChannels {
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
            .map(FlexBatchOutcome::into_camera_frame)
            .collect())
    }

    /// Render Z-buffered rigid+deformable rectified stereo camera pairs in parallel
    /// across all non-quarantined environments.
    #[allow(clippy::too_many_arguments)]
    pub fn render_stereo_camera_all(
        &mut self,
        camera_name: &str,
        width: u32,
        height: u32,
        cutoff_m: f64,
        exclude_camera_body: bool,
        mask: CameraOutputMask,
    ) -> Result<Vec<Result<StereoCameraPair, FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if width == 0 || height == 0 {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "resolution",
                detail: format!("camera resolution must be non-zero, got {width}x{height}"),
            });
        }
        if !(cutoff_m.is_finite() && cutoff_m > 0.0) {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "cutoff_m",
                detail: format!("cutoff_m must be finite and > 0, got {cutoff_m}"),
            });
        }
        let task = FlexBatchTask::RenderStereoCamera {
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
            .map(FlexBatchOutcome::into_stereo_pair)
            .collect())
    }

    /// Read mass-weighted world-frame center of mass `[m]` of deformable `flex_idx`
    /// in parallel across all non-quarantined environments.
    pub fn flex_centers_of_mass_all(
        &mut self,
        flex_idx: usize,
    ) -> Vec<Result<[f64; 3], FlexCompRuntimeError>> {
        let task = FlexBatchTask::FlexCentersOfMass {
            flex_idx,
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_point3)
            .collect()
    }

    /// Evaluate all declared rigid + deformable sensors (`<touch>`, `<rangefinder>`,
    /// `<tactile>`, and rigid stages) in parallel across every non-quarantined environment
    /// with `0`-ULP `1`-vs-`N` worker parity.
    pub fn evaluate_sensors_all(&mut self) -> Vec<Result<Vec<f64>, FlexCompRuntimeError>> {
        let task = FlexBatchTask::EvalSensors {
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_vec_f64)
            .collect()
    }

    /// Evaluate a flat rectangular vertex-based tactile taxel grid (`nx × ny` taxels on
    /// local `z = plane_z` over `[-half_x, +half_x] × [-half_y, +half_y]`) anchored at
    /// named `<site name="site_name"/>` against BOTH rigid geoms AND live 1D/2D/3D
    /// `<flexcomp>` deformables in parallel across every non-quarantined environment.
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
    ) -> Result<Vec<Result<Vec<f64>, FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if nx == 0 || ny == 0 {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "tactile_patch",
                detail: "flat tactile patch resolution nx and ny must be >= 1".to_owned(),
            });
        }
        if !(half_x.is_finite() && half_y.is_finite() && plane_z.is_finite())
            || half_x < 0.0
            || half_y < 0.0
        {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "tactile_patch",
                detail: "flat tactile patch extents/plane_z must be finite with half_x,half_y >= 0"
                    .to_owned(),
            });
        }
        let task = FlexBatchTask::EvaluateFlatTactilePatchAtSite {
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
            .map(FlexBatchOutcome::into_vec_f64)
            .collect())
    }

    /// Query world-frame pose `Se3` of named body `body_name` in parallel across every
    /// non-quarantined deformable environment.
    pub fn body_poses_by_name_all(
        &mut self,
        body_name: &str,
    ) -> Vec<Result<Se3, FlexCompRuntimeError>> {
        let task = FlexBatchTask::BodyPosesByName {
            body_name: body_name.to_owned(),
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_pose)
            .collect()
    }

    /// Query world-frame pose `Se3` of named `<site>` `site_name` in parallel across every
    /// non-quarantined deformable environment.
    pub fn site_poses_by_name_all(
        &mut self,
        site_name: &str,
    ) -> Vec<Result<Se3, FlexCompRuntimeError>> {
        let task = FlexBatchTask::SitePosesByName {
            site_name: site_name.to_owned(),
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_pose)
            .collect()
    }

    /// Query `6 × nv` world-frame spatial Jacobian at named `<site>` `site_name`
    /// (MuJoCo `mj_jacSite`) in parallel across every non-quarantined environment.
    pub fn site_jacobians_by_name_all(
        &mut self,
        site_name: &str,
    ) -> Vec<Result<SpatialJacobian, FlexCompRuntimeError>> {
        let task = FlexBatchTask::SiteJacobiansByName {
            site_name: site_name.to_owned(),
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_jacobian)
            .collect()
    }

    /// Query row-major `nv × nv` symmetric positive-definite mass matrix `M(q)`
    /// (MuJoCo `mj_fullM`) in parallel across every non-quarantined environment.
    pub fn full_mass_matrices_all(&mut self) -> Vec<Result<Vec<f64>, FlexCompRuntimeError>> {
        let task = FlexBatchTask::FullMassMatrices {
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_vec_f64)
            .collect()
    }

    /// Query generalized bias forces `qfrc_bias = C(q, v) v + g(q)` in parallel across
    /// every non-quarantined environment.
    pub fn bias_forces_all(&mut self) -> Vec<Result<Vec<f64>, FlexCompRuntimeError>> {
        let task = FlexBatchTask::BiasForces {
            quarantined: self.quarantined.clone(),
        };
        self.dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_vec_f64)
            .collect()
    }

    /// Evaluate smooth inverse dynamics `τ = M(q) qacc + C(q, v) v + g(q)` (MuJoCo `mj_rne`)
    /// in parallel across every non-quarantined environment.
    pub fn inverse_dynamics_rne_all(
        &mut self,
        qaccs: &[Vec<f64>],
    ) -> Result<Vec<Result<Vec<f64>, FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if qaccs.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "qaccs",
                detail: format!(
                    "expected {} qacc vectors, got {}",
                    self.env_count(),
                    qaccs.len()
                ),
            });
        }
        let task = FlexBatchTask::InverseDynamicsRne {
            qaccs: qaccs.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_vec_f64)
            .collect())
    }

    /// Reset every environment in parallel to its neutral state and clear quarantine on success.
    pub fn reset_to_neutral_all(&mut self) -> Vec<Result<(), FlexCompRuntimeError>> {
        self.dispatch(FlexBatchTask::ResetNeutralAll)
            .into_iter()
            .map(FlexBatchOutcome::into_unit)
            .collect()
    }

    /// Reset every environment in parallel to its named `<keyframe>` and clear quarantine on success.
    pub fn reset_to_keyframe_all(
        &mut self,
        keyframe_names: &[&str],
    ) -> Result<Vec<Result<(), FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if keyframe_names.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "keyframe_names",
                detail: format!(
                    "expected {} keyframe names, got {}",
                    self.env_count(),
                    keyframe_names.len()
                ),
            });
        }
        let task = FlexBatchTask::ResetKeyframeAll {
            names: keyframe_names.iter().map(|&s| s.to_owned()).collect(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_unit)
            .collect())
    }

    /// Reset ONLY the listed `env_indices` to neutral (leaving all other running
    /// environments untouched) and clear quarantine on every reset environment.
    pub fn reset_subset_to_neutral(
        &mut self,
        env_indices: &[usize],
    ) -> Result<(), FlexCompRuntimeError> {
        let n = self.env_count();
        for &env_id in env_indices {
            if env_id >= n {
                return Err(FlexCompRuntimeError::InvalidParameter {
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
    ) -> Result<(), FlexCompRuntimeError> {
        let n = self.env_count();
        for &(env_id, _) in resets {
            if env_id >= n {
                return Err(FlexCompRuntimeError::InvalidParameter {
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

    /// Capture complete deterministic rigid+deformable checkpoints for every environment.
    #[must_use]
    pub fn checkpoint_full_all(&self) -> Vec<LoadedFlexRoboticsCheckpoint> {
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

    /// Restore every environment in parallel from checkpoints and clear quarantine on success.
    pub fn restore_full_all(
        &mut self,
        checkpoints: &[LoadedFlexRoboticsCheckpoint],
    ) -> Result<Vec<Result<(), FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if checkpoints.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "checkpoints",
                detail: format!(
                    "expected {} checkpoints, got {}",
                    self.env_count(),
                    checkpoints.len()
                ),
            });
        }
        let task = FlexBatchTask::RestoreFullAll {
            checkpoints: checkpoints.to_vec(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_unit)
            .collect())
    }

    /// Apply per-environment physical [`DomainRandomizationSpec`] overrides in parallel
    /// across all `env_count` coupled rigid+deformable environments on the persistent pool.
    ///
    /// Gravity updates propagate to both rigid articulated links and all 1D/2D/3D `<flexcomp>`
    /// deformables via [`LoadedFlexRoboticsScene::set_gravity`]. Each environment rolls back
    /// atomically on any lookup or validation error without quarantining healthy peers.
    pub fn apply_domain_randomization_all(
        &mut self,
        specs: &[DomainRandomizationSpec],
    ) -> Result<Vec<Result<(), FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if specs.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
                field: "specs",
                detail: format!(
                    "expected {} domain randomization specs, got {}",
                    self.env_count(),
                    specs.len()
                ),
            });
        }
        let task = FlexBatchTask::ApplyDomainRandomization {
            specs: specs.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(FlexBatchOutcome::into_unit)
            .collect())
    }

    /// Update per-environment world gravity `[gx, gy, gz]` `[m/s^2]` across both rigid
    /// bodies and all 1D/2D/3D deformables in parallel.
    pub fn set_gravity_all(
        &mut self,
        gravities: &[[f64; 3]],
    ) -> Result<Vec<Result<(), FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if gravities.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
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

    /// Update per-environment ambient [`FluidMedium`] across all `env_count` environments
    /// in parallel.
    pub fn set_fluid_medium_all(
        &mut self,
        mediums: &[FluidMedium],
    ) -> Result<Vec<Result<(), FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if mediums.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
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
    /// `env_count` deformable environments (pre-validating joint admissibility and
    /// `spec.initial_state` across every environment before mutating any of them).
    pub fn add_joint_drivetrain_by_name_all(
        &mut self,
        joint_or_body_name: &str,
        spec: DrivetrainSpec,
    ) -> Result<Vec<usize>, FlexCompRuntimeError> {
        spec.validate()
            .map_err(crate::robotics_world::RoboticsWorldError::Drivetrain)?;
        for lock in &self.shared.scenes {
            let flex = lock
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sc = &flex.scene;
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
            let mut flex = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            ids.push(flex.add_joint_drivetrain_by_name(joint_or_body_name, spec)?);
        }
        Ok(ids)
    }

    /// Attach a canonical actuator preset (`DrivetrainSpec::from_preset_name`) onto a named
    /// joint or body across all `env_count` deformable environments.
    pub fn add_joint_drivetrain_preset_by_name_all(
        &mut self,
        joint_or_body_name: &str,
        preset_name: &str,
    ) -> Result<Vec<usize>, FlexCompRuntimeError> {
        let spec = DrivetrainSpec::from_preset_name(preset_name).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "preset_name",
                detail: format!("unknown drivetrain preset {preset_name:?}"),
            }
        })?;
        self.add_joint_drivetrain_by_name_all(joint_or_body_name, spec)
    }

    /// Set the persistent [`DrivetrainCommand`] for drivetrain `idx` across all `env_count`
    /// deformable environments (quarantined environments are refused without mutation).
    pub fn set_drivetrain_command_all(
        &mut self,
        idx: usize,
        commands: &[DrivetrainCommand],
    ) -> Result<Vec<Result<(), FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if commands.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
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
            let mut flex = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            out.push(flex.set_drivetrain_command(idx, commands[env_id]));
        }
        Ok(out)
    }

    /// Set all persistent [`DrivetrainCommand`]s for every deformable environment in one call.
    pub fn set_drivetrain_commands_all(
        &mut self,
        per_env_commands: &[Vec<DrivetrainCommand>],
    ) -> Result<Vec<Result<(), FlexCompRuntimeError>>, FlexCompRuntimeError> {
        if per_env_commands.len() != self.env_count() {
            return Err(FlexCompRuntimeError::InvalidParameter {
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
            let mut flex = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cmds = &per_env_commands[env_id];
            if cmds.len() != flex.drivetrain_count() {
                out.push(Err(FlexCompRuntimeError::InvalidParameter {
                    field: "drivetrain_commands",
                    detail: format!(
                        "env {env_id} expected {} drivetrain commands, got {}",
                        flex.drivetrain_count(),
                        cmds.len()
                    ),
                }));
                continue;
            }
            let mut env_res = Ok(());
            for &cmd in cmds {
                let ok = match cmd {
                    DrivetrainCommand::JointTorque(v)
                    | DrivetrainCommand::MotorTorqueNm(v)
                    | DrivetrainCommand::MotorCurrentA(v) => v.is_finite(),
                    DrivetrainCommand::JointPd {
                        target_q,
                        target_qd,
                        kp,
                        kd,
                        ff_torque,
                    }
                    | DrivetrainCommand::MotorEncoderPd {
                        target_q,
                        target_qd,
                        kp_joint: kp,
                        kd_joint: kd,
                        ff_torque,
                    } => {
                        target_q.is_finite()
                            && target_qd.is_finite()
                            && kp.is_finite()
                            && kp >= 0.0
                            && kd.is_finite()
                            && kd >= 0.0
                            && ff_torque.is_finite()
                    }
                };
                if !ok {
                    env_res = Err(FlexCompRuntimeError::InvalidParameter {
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
                    if let Err(err) = flex.set_drivetrain_command(idx, cmd) {
                        env_res = Err(err);
                        break;
                    }
                }
            }
            out.push(env_res);
        }
        Ok(out)
    }

    /// Snapshot live [`DrivetrainState`]s across all `env_count` deformable environments.
    #[must_use]
    pub fn drivetrain_states_all(&self) -> Vec<Vec<DrivetrainState>> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let flex = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (0..flex.drivetrain_count())
                    .filter_map(|i| flex.drivetrain_state(i))
                    .collect()
            })
            .collect()
    }

    /// Snapshot last committed [`DrivetrainStepReceipt`]s across all deformable environments.
    #[must_use]
    pub fn last_drivetrain_receipts_all(&self) -> Vec<Vec<Option<DrivetrainStepReceipt>>> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let flex = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (0..flex.drivetrain_count())
                    .map(|i| flex.last_drivetrain_receipt(i))
                    .collect()
            })
            .collect()
    }

    /// Attach or replace a shared DC battery pack ([`SharedDcBusSpec`]) initialized at
    /// `initial_soc_fraction` across all `env_count` deformable environments.
    pub fn set_shared_dc_bus_all(
        &mut self,
        spec: SharedDcBusSpec,
        initial_soc_fraction: f64,
    ) -> Result<(), FlexCompRuntimeError> {
        let _ = spec
            .initial_state(initial_soc_fraction)
            .map_err(crate::robotics_world::RoboticsWorldError::Drivetrain)?;
        for lock in &self.shared.scenes {
            let mut flex = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            flex.set_shared_dc_bus(spec, initial_soc_fraction)?;
        }
        Ok(())
    }

    /// Attach a canonical humanoid battery pack preset (`"optimus_52v_pack"`,
    /// `"unitree_g1_48v_pack"`) initialized at `initial_soc_fraction` across all environments.
    pub fn set_shared_dc_bus_preset_all(
        &mut self,
        preset_name: &str,
        initial_soc_fraction: f64,
    ) -> Result<(), FlexCompRuntimeError> {
        let spec = SharedDcBusSpec::from_preset_name(preset_name).ok_or_else(|| {
            FlexCompRuntimeError::InvalidParameter {
                field: "preset_name",
                detail: format!("unknown shared DC bus preset {preset_name:?}"),
            }
        })?;
        self.set_shared_dc_bus_all(spec, initial_soc_fraction)
    }

    /// Snapshot live [`SharedDcBusState`] across all `env_count` deformable environments.
    #[must_use]
    pub fn shared_dc_bus_states_all(&self) -> Vec<Option<SharedDcBusState>> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let flex = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                flex.shared_dc_bus_state()
            })
            .collect()
    }

    /// Snapshot last committed [`SharedDcBusReceipt`] across all deformable environments.
    #[must_use]
    pub fn last_shared_dc_bus_receipts_all(&self) -> Vec<Option<SharedDcBusReceipt>> {
        self.shared
            .scenes
            .iter()
            .map(|lock| {
                let flex = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                flex.last_shared_dc_bus_receipt()
            })
            .collect()
    }

    fn dispatch(&mut self, task: FlexBatchTask) -> Vec<FlexBatchOutcome> {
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
}

impl Drop for LoadedFlexRoboticsSceneBatch {
    fn drop(&mut self) {
        shutdown_workers(&self.shared, &mut self.workers);
    }
}

fn wait_for_workers_done(shared: &FlexPoolShared) {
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

fn shutdown_workers(shared: &FlexPoolShared, workers: &mut Vec<JoinHandle<()>>) {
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

fn worker_loop(shared: &FlexPoolShared, worker_id: usize, range: Range<usize>) {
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
                drop(guard);
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        seen_gen = next_gen;

        let task = {
            let guard = shared
                .task
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Arc::clone(guard.as_ref().expect("dispatched flex batch task missing"))
        };

        local.clear();
        for env_id in range.clone() {
            local.push(execute_one(&shared.scenes[env_id], env_id, &task));
        }

        {
            let mut out_guard = shared.worker_outcomes[worker_id]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            out_guard.clear();
            out_guard.append(&mut local);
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

fn quarantined_err() -> FlexCompRuntimeError {
    FlexCompRuntimeError::InvalidParameter {
        field: "env_id",
        detail: QUARANTINED_MSG.to_owned(),
    }
}

fn panic_err() -> FlexCompRuntimeError {
    FlexCompRuntimeError::InvalidParameter {
        field: "worker",
        detail: PANIC_MSG.to_owned(),
    }
}

#[allow(clippy::too_many_lines)]
fn execute_one(
    scene_lock: &RwLock<LoadedFlexRoboticsScene>,
    env_id: usize,
    task: &FlexBatchTask,
) -> FlexBatchOutcome {
    match task {
        FlexBatchTask::StepCtrl {
            dt_s,
            ctrls,
            quarantined,
        } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::Step(Err(quarantined_err()));
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match dt_s {
                    Some(dt) => scene.step_ctrl(*dt, &ctrls[env_id]),
                    None => scene.step_ctrl_default(&ctrls[env_id]),
                }
            }));
            FlexBatchOutcome::Step(match res {
                Ok(r) => r,
                Err(_) => Err(panic_err()),
            })
        }
        FlexBatchTask::StepCtrlAndObserve {
            dt_s,
            ctrls,
            quarantined,
        } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::StepAndObserve(Err(quarantined_err()));
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let rep = scene.step_ctrl(*dt_s, &ctrls[env_id])?;
                let mut obs = vec![0.0_f64; scene.scene.sensor_bank.total_dim];
                if !obs.is_empty() {
                    scene.evaluate_sensors(&mut obs)?;
                }
                Ok((rep, obs))
            }));
            FlexBatchOutcome::StepAndObserve(match res {
                Ok(r) => r,
                Err(_) => Err(panic_err()),
            })
        }
        FlexBatchTask::StepMocapCtrlObserveAndRender {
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
                return FlexBatchOutcome::StepObserveAndRender {
                    result: Err(quarantined_err()),
                    quarantine: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for (name, pose) in &mocap_updates[env_id] {
                    if let Err(e) = scene.scene.set_mocap_pose_by_name(name, *pose) {
                        return (Err(FlexCompRuntimeError::from(e)), true);
                    }
                }
                let rep = match scene.step_ctrl(*dt_s, &ctrls[env_id]) {
                    Ok(r) => r,
                    Err(e) => return (Err(e), true),
                };
                let mut obs = vec![0.0_f64; scene.scene.sensor_bank.total_dim];
                if !obs.is_empty()
                    && let Err(e) = scene.evaluate_sensors(&mut obs)
                {
                    return (Err(FlexCompRuntimeError::from(e)), true);
                }
                match scene.render_camera_channels(
                    camera_name,
                    *width,
                    *height,
                    *cutoff_m,
                    *exclude_camera_body,
                    *mask,
                ) {
                    Ok(frame) => (Ok((rep, obs, frame)), false),
                    Err(e) => (Err(e), false),
                }
            }));
            match res {
                Ok((result, quarantine)) => FlexBatchOutcome::StepObserveAndRender {
                    result,
                    quarantine,
                },
                Err(_) => FlexBatchOutcome::StepObserveAndRender {
                    result: Err(panic_err()),
                    quarantine: true,
                },
            }
        }
        FlexBatchTask::RenderCameraChannels {
            camera_name,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined,
        } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::CameraFrame {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene.render_camera_channels(
                    camera_name,
                    *width,
                    *height,
                    *cutoff_m,
                    *exclude_camera_body,
                    *mask,
                )
            }));
            match res {
                Ok(result) => FlexBatchOutcome::CameraFrame {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::CameraFrame {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::RenderStereoCamera {
            camera_name,
            width,
            height,
            cutoff_m,
            exclude_camera_body,
            mask,
            quarantined,
        } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::StereoCameraPair {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene.render_stereo_camera(
                    camera_name,
                    *width,
                    *height,
                    *cutoff_m,
                    *exclude_camera_body,
                    *mask,
                )
            }));
            match res {
                Ok(result) => FlexBatchOutcome::StereoCameraPair {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::StereoCameraPair {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::FlexCentersOfMass {
            flex_idx,
            quarantined,
        } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::Point3 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let scene = scene_lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene.flex_center_of_mass(*flex_idx).ok_or_else(|| {
                    FlexCompRuntimeError::InvalidParameter {
                        field: "flex_idx",
                        detail: format!(
                            "flex_idx {} out of range (nflex={})",
                            *flex_idx,
                            scene.flex_count()
                        ),
                    }
                })
            }));
            match res {
                Ok(result) => FlexBatchOutcome::Point3 {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::Point3 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::EvalSensors { quarantined } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::VecF64 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut obs = vec![0.0_f64; scene.scene.sensor_bank.total_dim];
                if !obs.is_empty() {
                    scene.evaluate_sensors(&mut obs)?;
                }
                Ok(obs)
            }));
            match res {
                Ok(result) => FlexBatchOutcome::VecF64 {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::VecF64 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::EvaluateFlatTactilePatchAtSite {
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
                return FlexBatchOutcome::VecF64 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene.evaluate_flat_tactile_patch_at_site(
                    site_name, *nx, *ny, *half_x, *half_y, *plane_z, *with_slip,
                )
            }));
            match res {
                Ok(result) => FlexBatchOutcome::VecF64 {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::VecF64 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::BodyPosesByName {
            body_name,
            quarantined,
        } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::Pose {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene
                    .scene
                    .body_pose_by_name(body_name)
                    .map_err(FlexCompRuntimeError::from)
            }));
            match res {
                Ok(result) => FlexBatchOutcome::Pose {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::Pose {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::SitePosesByName {
            site_name,
            quarantined,
        } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::Pose {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene
                    .scene
                    .site_pose_by_name(site_name)
                    .map_err(FlexCompRuntimeError::from)
            }));
            match res {
                Ok(result) => FlexBatchOutcome::Pose {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::Pose {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::SiteJacobiansByName {
            site_name,
            quarantined,
        } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::Jacobian {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene
                    .scene
                    .site_jacobian_by_name(site_name)
                    .map_err(FlexCompRuntimeError::from)
            }));
            match res {
                Ok(result) => FlexBatchOutcome::Jacobian {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::Jacobian {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::FullMassMatrices { quarantined } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::VecF64 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene
                    .scene
                    .full_mass_matrix()
                    .map_err(FlexCompRuntimeError::from)
            }));
            match res {
                Ok(result) => FlexBatchOutcome::VecF64 {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::VecF64 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::BiasForces { quarantined } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::VecF64 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene
                    .scene
                    .bias_forces()
                    .map_err(FlexCompRuntimeError::from)
            }));
            match res {
                Ok(result) => FlexBatchOutcome::VecF64 {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::VecF64 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::InverseDynamicsRne { qaccs, quarantined } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::VecF64 {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene
                    .scene
                    .inverse_dynamics_rne(&qaccs[env_id])
                    .map_err(FlexCompRuntimeError::from)
            }));
            match res {
                Ok(result) => FlexBatchOutcome::VecF64 {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::VecF64 {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::ResetNeutralAll => {
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene.reset_to_neutral()
            }));
            match res {
                Ok(result) => FlexBatchOutcome::Unit {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::Unit {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::ResetKeyframeAll { names } => {
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene.reset_to_keyframe(&names[env_id])
            }));
            match res {
                Ok(result) => FlexBatchOutcome::Unit {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::Unit {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::RestoreFullAll { checkpoints } => {
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                scene.restore_full(&checkpoints[env_id])
            }));
            match res {
                Ok(result) => FlexBatchOutcome::Unit {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::Unit {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
        FlexBatchTask::ApplyDomainRandomization { specs, quarantined } => {
            if quarantined[env_id] {
                return FlexBatchOutcome::Mutate {
                    result: Err(quarantined_err()),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut scene = scene_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                apply_domain_randomization_to_flex_scene(&specs[env_id], &mut scene)
            }));
            match res {
                Ok(result) => FlexBatchOutcome::Mutate {
                    result,
                    panicked: false,
                },
                Err(_) => FlexBatchOutcome::Mutate {
                    result: Err(panic_err()),
                    panicked: true,
                },
            }
        }
    }
}

fn apply_domain_randomization_to_flex_scene(
    spec: &DomainRandomizationSpec,
    flex: &mut LoadedFlexRoboticsScene,
) -> Result<(), FlexCompRuntimeError> {
    if spec.is_empty() {
        return Ok(());
    }
    let cp = flex.checkpoint_full();
    let res = (|| -> Result<(), FlexCompRuntimeError> {
        if let Some(g) = spec.gravity_world {
            flex.set_gravity(g)?;
        }
        for (name, mu) in &spec.flex_frictions {
            let fidx = flex.flex_index_by_name(name.as_str()).ok_or_else(|| {
                FlexCompRuntimeError::InvalidParameter {
                    field: "domain_randomization.flex_friction",
                    detail: format!("unknown flexcomp {name:?}"),
                }
            })?;
            flex.set_flex_friction(fidx, *mu)?;
        }
        let mut rigid_spec = spec.clone();
        rigid_spec.gravity_world = None;
        rigid_spec.flex_frictions.clear();
        rigid_spec.apply_to_scene(&mut flex.scene)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = flex.restore_full(&cp);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robotics_flex::FLEX_SEGMENTATION_ID_OFFSET;
    use fs_ga::{So3, Vec3};

    const BATCH_FLEX_XML: &str = r#"
<mujoco model="flex_batch_rl_vla">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" rgba="0.3 0.3 0.35 1"/>
    <camera name="vla_top" pos="0 0 0.85" quat="1 0 0 0" fovy="45" ipd="0.06"/>
    <body name="pusher" mocap="true" pos="0 0 0.25">
      <geom name="pusher_ball" type="sphere" size="0.03" rgba="0.8 0.8 0.2 1"/>
    </body>
    <body name="tray" pos="0 0 0.08" gravcomp="1.0">
      <joint name="j_tray" type="slide" axis="0 0 1" stiffness="300.0" damping="35.0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="tray_box" type="box" size="0.18 0.18 0.015" rgba="0.2 0.6 0.2 1"/>
    </body>
    <flexcomp name="balloon" type="ellipsoid" dim="2" count="3 3 3"
              spacing="0.05 0.05 0.05" pos="0 0 0.16" mass="0.25" radius="0.004"
              dof="full" rgba="0.92 0.15 0.12 1.0">
      <elasticity young="90000" poisson="0.30" damping="0.04" elastic2d="both" thickness="0.003"/>
      <contact friction="0.7" passive="true"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <motor name="m_tray" joint="j_tray" gear="1.0"/>
  </actuator>
  <sensor>
    <jointpos name="s_tray_z" joint="j_tray"/>
  </sensor>
</mujoco>
"#;

    #[test]
    fn read_callback_can_checkpoint_its_own_batch() {
        let batch = LoadedFlexRoboticsSceneBatch::from_mjcf_str(
            BATCH_FLEX_XML,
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
    fn flex_batch_1_vs_4_workers_is_0_ulp_exact_across_step_vla_render_quarantine_and_reset() {
        let import_opts = RobotImportOptions::default();
        let load_opts = RoboticsImportOptions::default();
        let n_envs = 4usize;

        let mut b1 = LoadedFlexRoboticsSceneBatch::from_mjcf_str(
            BATCH_FLEX_XML,
            n_envs,
            1,
            &import_opts,
            &load_opts,
        )
        .expect("build 1-worker flex batch");
        let mut b4 = LoadedFlexRoboticsSceneBatch::from_mjcf_str(
            BATCH_FLEX_XML,
            n_envs,
            4,
            &import_opts,
            &load_opts,
        )
        .expect("build 4-worker flex batch");
        assert_eq!(b1.env_count(), n_envs);
        assert_eq!(b1.worker_count(), 0);
        assert_eq!(b4.worker_count(), 4);

        // Attach distinct pneumatic inflation pressures per env (domain randomization!) on the
        // procedural 2D ellipsoid balloon in both batches identically!
        for env_id in 0..n_envs {
            let p_ref = 101_325.0 + (env_id as f64) * 5_000.0;
            b1.with_scene_mut(env_id, |s| {
                s.attach_flex_cavity_gas_at_current_volume(0, p_ref, 101_325.0, 1.4)
                    .unwrap()
            })
            .unwrap();
            b4.with_scene_mut(env_id, |s| {
                s.attach_flex_cavity_gas_at_current_volume(0, p_ref, 101_325.0, 1.4)
                    .unwrap()
            })
            .unwrap();
        }

        // Run 40 heterogeneous coupled deformable+mocap+actuator steps in lockstep.
        let dt = 0.002;
        let mut cp1_mid = None;
        let mut cp4_mid = None;
        for step_i in 0..40 {
            if step_i == 20 {
                cp1_mid = Some(b1.checkpoint_full_all());
                cp4_mid = Some(b4.checkpoint_full_all());
            }
            let ctrls: Vec<Vec<f64>> = (0..n_envs)
                .map(|e| vec![((e as f64) - 1.5) * 2.0])
                .collect();
            let r1 = b1.step_ctrl_and_observe_all(dt, &ctrls).unwrap();
            let r4 = b4.step_ctrl_and_observe_all(dt, &ctrls).unwrap();
            for e in 0..n_envs {
                let (rep1, obs1) = r1[e].as_ref().unwrap();
                let (rep4, obs4) = r4[e].as_ref().unwrap();
                assert_eq!(
                    rep1.total_reaction_norm_n.to_bits(),
                    rep4.total_reaction_norm_n.to_bits()
                );
                assert_eq!(obs1[0].to_bits(), obs4[0].to_bits());
            }
        }

        // Fused single-barrier mocap + ctrl + observe + Z-buffered deformable VLA render!
        let mocap_updates: Vec<Vec<(String, Se3)>> = (0..n_envs)
            .map(|e| {
                vec![(
                    "pusher".to_owned(),
                    Se3::from_parts(
                        So3::identity(),
                        Vec3::new(0.01 * (e as f64), 0.0, 0.24),
                    )
                    .unwrap(),
                )]
            })
            .collect();
        let ctrls: Vec<Vec<f64>> = vec![vec![0.0]; n_envs];
        let vla1 = b1
            .step_mocap_ctrl_observe_and_render_all(
                dt,
                &mocap_updates,
                &ctrls,
                "vla_top",
                24,
                24,
                4.0,
                false,
                CameraOutputMask::DEPTH | CameraOutputMask::SEGMENTATION | CameraOutputMask::RGB,
            )
            .unwrap();
        let vla4 = b4
            .step_mocap_ctrl_observe_and_render_all(
                dt,
                &mocap_updates,
                &ctrls,
                "vla_top",
                24,
                24,
                4.0,
                false,
                CameraOutputMask::DEPTH | CameraOutputMask::SEGMENTATION | CameraOutputMask::RGB,
            )
            .unwrap();

        for e in 0..n_envs {
            let (_, obs1, f1) = vla1[e].as_ref().unwrap();
            let (_, obs4, f4) = vla4[e].as_ref().unwrap();
            assert_eq!(obs1[0].to_bits(), obs4[0].to_bits());
            assert_eq!(f1.rgb_u8, f4.rgb_u8);
            assert_eq!(f1.geom_ids, f4.geom_ids);
            assert_eq!(
                f1.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                f4.depth_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            // Ellipsoid balloon must actually be visible in every env's VLA segmentation mask!
            assert!(
                f4.geom_ids
                    .iter()
                    .any(|&gid| gid == FLEX_SEGMENTATION_ID_OFFSET),
                "env {e} must render deformable balloon pixels"
            );
        }

        // Parallel CoM query matches 0-ULP across 1 vs 4 workers.
        let com1 = b1.flex_centers_of_mass_all(0);
        let com4 = b4.flex_centers_of_mass_all(0);
        for e in 0..n_envs {
            let c1 = com1[e].as_ref().unwrap();
            let c4 = com4[e].as_ref().unwrap();
            for k in 0..3 {
                assert_eq!(c1[k].to_bits(), c4[k].to_bits());
            }
        }

        // Misspelled camera name fails atomically without quarantining any env!
        assert!(
            b4.step_mocap_ctrl_observe_and_render_all(
                dt,
                &mocap_updates,
                &ctrls,
                "no_such_cam",
                16,
                16,
                4.0,
                false,
                CameraOutputMask::DEPTH,
            )
            .is_err()
        );
        for e in 0..n_envs {
            assert!(!b4.is_quarantined(e).unwrap());
        }

        // Fault isolation: NaN action on env 2 quarantines ONLY env 2; envs 0, 1, 3 keep stepping!
        let bad_ctrls = vec![vec![0.0], vec![0.0], vec![f64::NAN], vec![0.0]];
        let step_fault = b4.step_ctrl_all(dt, &bad_ctrls).unwrap();
        assert!(step_fault[0].is_ok());
        assert!(step_fault[1].is_ok());
        assert!(step_fault[2].is_err());
        assert!(step_fault[3].is_ok());
        assert!(b4.is_quarantined(2).unwrap());
        assert!(!b4.is_quarantined(0).unwrap());

        // Targeted subset reset recovers ONLY env 2 without resetting env 0's clock!
        let t0_before = b4.with_scene(0, |s| s.scene.world.time_s()).unwrap();
        b4.reset_subset_to_neutral(&[2]).unwrap();
        assert!(!b4.is_quarantined(2).unwrap());
        assert_eq!(
            b4.with_scene(0, |s| s.scene.world.time_s()).unwrap().to_bits(),
            t0_before.to_bits()
        );
        assert_eq!(
            b4.with_scene(2, |s| s.scene.world.time_s()).unwrap().to_bits(),
            0.0_f64.to_bits()
        );

        // Full checkpoint restore replays 0-ULP bit-identically across 1 vs 4 workers!
        for r in b1.restore_full_all(&cp1_mid.unwrap()).unwrap() {
            r.unwrap();
        }
        for r in b4.restore_full_all(&cp4_mid.unwrap()).unwrap() {
            r.unwrap();
        }
        for _ in 0..10 {
            let c: Vec<Vec<f64>> = vec![vec![0.5]; n_envs];
            let r1 = b1.step_ctrl_default_all(&c).unwrap();
            let r4 = b4.step_ctrl_default_all(&c).unwrap();
            for e in 0..n_envs {
                assert_eq!(
                    r1[e].as_ref().unwrap().total_reaction_norm_n.to_bits(),
                    r4[e].as_ref().unwrap().total_reaction_norm_n.to_bits()
                );
            }
        }
    }

    #[test]
    fn flex_batch_parallel_domain_randomization_syncs_deformable_gravity_is_atomic_and_0_ulp_exact()
    {
        let xml = r#"
<mujoco model="flex_dr_batch">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.7 0.005 0.0001"/>
    <body name="anchor" pos="0 0 0.4">
      <joint name="j_anchor" type="slide" axis="0 0 1" damping="5.0"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="anchor_box" type="box" size="0.03 0.03 0.03" friction="0.7 0.005 0.0001"/>
    </body>
    <flexcomp name="cable" type="grid" dim="1" count="5 1 1" spacing="0.06 0.01 0.01"
              pos="0 0 0.25" mass="0.15" radius="0.01">
      <elasticity young="400000" poisson="0.30" damping="0.02"/>
      <contact friction="0.6" passive="true"/>
      <pin id="0"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <position name="a_anchor" joint="j_anchor" kp="40" kv="4"/>
  </actuator>
</mujoco>"#;

        let mut b1 = LoadedFlexRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("build 1-worker flex batch");
        let mut b4 = LoadedFlexRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("build 4-worker flex batch");

        let specs = vec![
            DomainRandomizationSpec::default()
                .with_gravity([0.0, 0.0, -1.62])
                .with_geom_sliding_friction("floor", 0.3)
                .with_actuator_gain("a_anchor", 20.0),
            DomainRandomizationSpec::default()
                .with_gravity([0.0, 0.0, -9.81])
                .with_geom_sliding_friction("floor", 0.7)
                .with_actuator_gain("a_anchor", 40.0),
            DomainRandomizationSpec::default()
                .with_gravity([0.0, 0.0, -19.62])
                .with_geom_sliding_friction("floor", 0.9)
                .with_actuator_gain("a_anchor", 60.0),
            DomainRandomizationSpec::default()
                .with_gravity([0.0, 0.0, 9.81]) // inverted gravity lifts 1D DER cable upward!
                .with_actuator_kv("a_anchor", 6.0),
        ];

        for r in b1.apply_domain_randomization_all(&specs).unwrap() {
            r.expect("b1 flex DR ok");
        }
        for r in b4.apply_domain_randomization_all(&specs).unwrap() {
            r.expect("b4 flex DR ok");
        }

        let ctrls = vec![vec![0.0]; 4];
        for _ in 0..35 {
            for r in b1.step_ctrl_default_all(&ctrls).unwrap() {
                r.expect("b1 flex step ok");
            }
            for r in b4.step_ctrl_default_all(&ctrls).unwrap() {
                r.expect("b4 flex step ok");
            }
        }

        let com1 = b1.flex_centers_of_mass_all(0);
        let com4 = b4.flex_centers_of_mass_all(0);
        let mut zs = Vec::with_capacity(4);
        for e in 0..4 {
            let p1 = com1[e].as_ref().unwrap();
            let p4 = com4[e].as_ref().unwrap();
            assert_eq!(
                p1.map(f64::to_bits),
                p4.map(f64::to_bits),
                "1-vs-4 worker flex DR parity failed on env {e}"
            );
            zs.push(p4[2]);
        }
        // Stronger downward gravity sags cable lower; inverted gravity (+9.81) lifts it above 0.25 m!
        assert!(
            zs[2] < zs[1] && zs[1] < zs[0] && zs[3] > 0.25,
            "expected monotonic cable z ordering under randomized gravity, got {zs:?}"
        );

        // Atomic rollback on bad geom name leaves env 0's gravity and quarantine untouched.
        let mut bad_specs = vec![DomainRandomizationSpec::default(); 4];
        bad_specs[0] = DomainRandomizationSpec::default()
            .with_gravity([0.0, 0.0, -50.0])
            .with_geom_sliding_friction("missing_geom", 0.5);
        let bad_res = b4.apply_domain_randomization_all(&bad_specs).unwrap();
        assert!(bad_res[0].is_err());
        assert!(!b4.is_quarantined(0).unwrap());
        let g0 = b4
            .with_scene(0, |s| s.scene.world.config().gravity_world)
            .unwrap();
        assert_eq!(g0, [0.0, 0.0, -1.62]);
    }

    #[test]
    fn flex_batch_friction_dr_ou_noise_and_delayed_sensors_1_vs_4_parity() {
        let xml = r#"
<mujoco model="flex_batch_dr_delay_ou">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="ramp" type="plane" pos="0 0 0" quat="0.98078528 0 0.19509032 0" size="5 5 0.1" friction="0.02 0.005 0.0001"/>
    <site name="rf_site" pos="0 0 0.45" quat="0 1 0 0" size="0.01"/>
    <body name="arm" pos="1.5 0 0.6">
      <joint name="j_arm" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <geom name="arm_ball" type="sphere" size="0.04"/>
    </body>
    <flexcomp name="block" type="grid" dim="3" count="2 2 2"
              spacing="0.05 0.05 0.05" pos="0 0 0.055" mass="0.3"
              radius="0.005" dof="full">
      <elasticity young="4.0e4" poisson="0.3" damping="0.02"/>
      <contact friction="0.6"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <motor name="m_arm" joint="j_arm" gear="2.0"/>
  </actuator>
  <sensor>
    <rangefinder name="rf_del" site="rf_site" nsample="12" delay="0.015" interval="0.005" interp="linear" noise="0.002"/>
    <jointpos name="s_arm" joint="j_arm"/>
  </sensor>
</mujoco>"#;

        let mut b1 = LoadedFlexRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("1-worker flex batch");
        let mut b4 = LoadedFlexRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("4-worker flex batch");

        let mus = [0.05_f64, 0.25, 0.6, 1.2];
        let specs: Vec<DomainRandomizationSpec> = mus
            .iter()
            .map(|&mu| DomainRandomizationSpec::default().with_flex_friction("block", mu))
            .collect();
        for r in b1.apply_domain_randomization_all(&specs).unwrap() {
            r.expect("b1 flex friction DR ok");
        }
        for r in b4.apply_domain_randomization_all(&specs).unwrap() {
            r.expect("b4 flex friction DR ok");
        }
        // Reset preserves DR flex frictions across episodes!
        for r in b1.reset_to_neutral_all() {
            r.expect("b1 reset");
        }
        for r in b4.reset_to_neutral_all() {
            r.expect("b4 reset");
        }
        for e in 0..4 {
            let mu_live = b4.with_scene(e, |s| s.flex_friction(0).unwrap()).unwrap();
            assert!((mu_live - mus[e]).abs() < 1.0e-12);
        }

        let mut banks1: Vec<RoboticsSensorBank> = b1
            .build_delayed_sensor_banks_all(None, "flex-batch-delay")
            .into_iter()
            .map(|r| r.expect("bank1"))
            .collect();
        let mut banks4: Vec<RoboticsSensorBank> = b4
            .build_delayed_sensor_banks_all(None, "flex-batch-delay")
            .into_iter()
            .map(|r| r.expect("bank4"))
            .collect();
        let mut ou1: Vec<OuControlNoise> = (0..4)
            .map(|i| OuControlNoise::new(1, 0.05, 0.5, 900 + i as u64).unwrap())
            .collect();
        let mut ou4: Vec<OuControlNoise> = (0..4)
            .map(|i| OuControlNoise::new(1, 0.05, 0.5, 900 + i as u64).unwrap())
            .collect();

        let ctrls = vec![vec![0.0_f64]; 4];
        for step in 0..24 {
            for r in b1
                .step_ctrl_with_ou_noise_all(0.005, &ctrls, &mut ou1)
                .unwrap()
            {
                r.expect("b1 OU step");
            }
            for r in b4
                .step_ctrl_with_ou_noise_all(0.005, &ctrls, &mut ou4)
                .unwrap()
            {
                r.expect("b4 OU step");
            }
            let d1 = b1
                .step_ctrl_and_observe_delayed_all(0.005, &ctrls, &mut banks1, Some((99, step)))
                .unwrap();
            let d4 = b4
                .step_ctrl_and_observe_delayed_all(0.005, &ctrls, &mut banks4, Some((99, step)))
                .unwrap();
            for e in 0..4 {
                let (_, o1) = d1[e].as_ref().unwrap();
                let (_, o4) = d4[e].as_ref().unwrap();
                assert_eq!(o1, o4, "0-ULP 1-vs-4 flex delayed noisy parity env {e} step {step}");
            }
        }

        let coms = b4.flex_centers_of_mass_all(0);
        let x0 = coms[0].as_ref().unwrap()[0];
        let x3 = coms[3].as_ref().unwrap()[0];
        assert!(
            x0 > x3 + 0.01,
            "env 0 (mu=0.05, x={x0}) must slide further down ramp than env 3 (mu=1.2, x={x3})"
        );

        // Atomic rollback on unknown flexcomp name leaves live flex friction untouched.
        let mut bad = vec![DomainRandomizationSpec::default(); 4];
        bad[0] = DomainRandomizationSpec::default()
            .with_flex_friction("block", 2.0)
            .with_flex_friction("no_such_flex", 0.5);
        let bad_res = b4.apply_domain_randomization_all(&bad).unwrap();
        assert!(bad_res[0].is_err());
        assert!((b4.with_scene(0, |s| s.flex_friction(0).unwrap()).unwrap() - 0.05).abs() < 1.0e-12);
    }

    #[test]
    fn flex_batch_parallel_tactile_sensors_and_wbc_have_zero_ulp_worker_parity() {
        let xml = r#"
<mujoco model="flex_batch_tactile_wbc">
  <compiler angle="radian" discardvisual="true"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="tip_mesh" vertex="0 0 0  0 0 0.50" face=""/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 -1.0" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="probe" pos="0 0 0.20">
      <joint name="j_x" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
      <geom name="pad_skin" type="sphere" size="0.01" contype="0" conaffinity="0"/>
      <site name="pad_site" pos="0 0 0"/>
    </body>
    <flexcomp name="soft_cube" type="grid" dim="3" count="2 2 2"
              spacing="0.10 0.10 0.10" pos="0 0 0.20" mass="0.4"
              radius="0.01" dof="full">
      <elasticity young="4.0e4" poisson="0.3" damping="0.02"/>
      <contact friction="0.6"/>
    </flexcomp>
  </worldbody>
  <sensor>
    <tactile name="s_pad" geom="pad_skin" mesh="tip_mesh"/>
  </sensor>
</mujoco>"#;

        let mut b1 = LoadedFlexRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            1,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("b1");
        let mut b4 = LoadedFlexRoboticsSceneBatch::from_mjcf_str(
            xml,
            4,
            4,
            &RobotImportOptions::default(),
            &RoboticsImportOptions::default(),
        )
        .expect("b4");
        for e in 0..4 {
            let vx = 0.2 * (e as f64 + 1.0);
            b1.with_scene_mut(e, |s| s.scene.world.reset_state(0.0, &[0.0], &[vx]))
                .unwrap()
                .unwrap();
            b4.with_scene_mut(e, |s| s.scene.world.reset_state(0.0, &[0.0], &[vx]))
                .unwrap()
                .unwrap();
        }

        let s1 = b1.evaluate_sensors_all();
        let s4 = b4.evaluate_sensors_all();
        let p1 = b1
            .evaluate_flat_tactile_patch_at_site_all("pad_site", 1, 1, 0.0, 0.0, 0.0, true)
            .expect("p1");
        let p4 = b4
            .evaluate_flat_tactile_patch_at_site_all("pad_site", 1, 1, 0.0, 0.0, 0.0, true)
            .expect("p4");
        let bp1 = b1.body_poses_by_name_all("probe");
        let bp4 = b4.body_poses_by_name_all("probe");
        let sp1 = b1.site_poses_by_name_all("pad_site");
        let sp4 = b4.site_poses_by_name_all("pad_site");
        let sj1 = b1.site_jacobians_by_name_all("pad_site");
        let sj4 = b4.site_jacobians_by_name_all("pad_site");
        let m1 = b1.full_mass_matrices_all();
        let m4 = b4.full_mass_matrices_all();
        let bf1 = b1.bias_forces_all();
        let bf4 = b4.bias_forces_all();
        let qaccs = vec![vec![2.0], vec![4.0], vec![6.0], vec![8.0]];
        let rne1 = b1.inverse_dynamics_rne_all(&qaccs).expect("rne1");
        let rne4 = b4.inverse_dynamics_rne_all(&qaccs).expect("rne4");

        for e in 0..4 {
            assert_eq!(s1[e].as_ref().unwrap(), s4[e].as_ref().unwrap());
            assert!((s4[e].as_ref().unwrap()[0] - 0.06).abs() < 1.0e-9);
            assert_eq!(s4[e].as_ref().unwrap()[1], 0.0);
            let pv1 = p1[e].as_ref().unwrap();
            let pv4 = p4[e].as_ref().unwrap();
            assert_eq!(pv1, pv4);
            assert!((pv4[0] - 0.06).abs() < 1.0e-9);
            assert!((pv4[1] + 0.2 * (e as f64 + 1.0)).abs() < 1.0e-9);
            assert_eq!(
                bp1[e].as_ref().unwrap().translation(),
                bp4[e].as_ref().unwrap().translation()
            );
            assert_eq!(
                sp1[e].as_ref().unwrap().translation(),
                sp4[e].as_ref().unwrap().translation()
            );
            assert_eq!(sj1[e].as_ref().unwrap().jac_lin, sj4[e].as_ref().unwrap().jac_lin);
            assert_eq!(m1[e].as_ref().unwrap(), m4[e].as_ref().unwrap());
            assert!((m4[e].as_ref().unwrap()[0] - 0.5).abs() < 1.0e-12);
            assert_eq!(bf1[e].as_ref().unwrap(), bf4[e].as_ref().unwrap());
            assert_eq!(rne1[e].as_ref().unwrap(), rne4[e].as_ref().unwrap());
            assert!((rne4[e].as_ref().unwrap()[0] - 0.5 * qaccs[e][0]).abs() < 1.0e-12);
        }
    }
}
