//! Persistent worker-pool parallel runner over heterogeneous [`RoboticsWorld`]
//! instances (`fs-mbd` + `fs-contact` `SAP` + `collide_geom_pair` +
//! `discrete_metric` / `primal_proximal` + sleep/wake islands).
//!
//! Unlike ad-hoc per-step `std::thread::scope` spawns, [`RoboticsWorldBatch`]
//! spawns its background worker threads once at construction, assigns each
//! worker a fixed disjoint contiguous slice of world indices, dispatches via a
//! generation-counter [`Condvar`] barrier, and joins all workers cleanly on
//! [`Drop`]. Results are always indexed by original world ID and are bit-exact
//! across worker counts (`1, 2, 4, ...`).
//!
//! Any world that returns an error (or panics unexpectedly) during stepping is
//! quarantined so all healthy peer worlds complete cleanly; callers inspect
//! [`RoboticsWorldBatch::is_quarantined`] and explicitly call
//! [`RoboticsWorldBatch::clear_quarantine`] or
//! [`RoboticsWorldBatch::replace_world`] once recovered.

#![forbid(unsafe_code)]

use core::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Default hybrid spin-before-park window (`50 µs`, matching MuJoCo `mju_threadPool`)
/// to avoid OS futex wakeup jitter during tight sub-millisecond RL rollout loops.
pub const DEFAULT_SPIN_BEFORE_PARK_US: u64 = 50;

/// Maximum atomic-load iterations between `Instant::now()` checks during spinning.
const SPIN_CHECK_STRIDE: u32 = 32;

use fs_mbd::sensors::{CameraSpec, SensorBinding, SensorScene, SensorStage, SiteSpec};

use crate::robotics_sensors::RoboticsSensorBank;
use crate::robotics_world::{
    ExternalContact, PreparedSubstep, RoboticsWorld, RoboticsWorldCheckpoint, RoboticsWorldError,
    WorldCommand, WorldStepReport,
};

const QUARANTINED_MSG: &str = "world is quarantined after prior step failure";
const PANIC_MSG: &str = "worker panicked while stepping RoboticsWorld";

enum BatchTask {
    Step {
        dt_s: f64,
        commands: Vec<WorldCommand>,
        quarantined: Vec<bool>,
    },
    Prepare {
        dt_s: f64,
        commands: Vec<WorldCommand>,
        quarantined: Vec<bool>,
    },
    Finish {
        extra_contacts: Vec<Vec<ExternalContact>>,
        quarantined: Vec<bool>,
    },
    EvalSensors {
        scenes: Vec<SensorScene>,
        bindings: Vec<Vec<SensorBinding>>,
        widths: Vec<usize>,
        quarantined: Vec<bool>,
    },
    StepAndEvalSensors {
        dt_s: f64,
        commands: Vec<WorldCommand>,
        scenes: Vec<SensorScene>,
        bindings: Vec<Vec<SensorBinding>>,
        widths: Vec<usize>,
        quarantined: Vec<bool>,
    },
    RecordSensorBanks {
        scenes: Vec<SensorScene>,
        bindings: Vec<Vec<SensorBinding>>,
        banks: Vec<Mutex<Option<RoboticsSensorBank>>>,
        quarantined: Vec<bool>,
    },
    ResetAll {
        states: Vec<(f64, Vec<f64>, Vec<f64>)>,
    },
    RestoreAll {
        checkpoints: Vec<RoboticsWorldCheckpoint>,
    },
}

enum BatchOutcome {
    Step(Result<WorldStepReport, RoboticsWorldError>),
    Prepare(Result<PreparedSubstep, RoboticsWorldError>),
    EvalSensors {
        result: Result<Vec<f64>, RoboticsWorldError>,
        panicked: bool,
    },
    StepAndEvalSensors {
        result: Result<(WorldStepReport, Vec<f64>), RoboticsWorldError>,
        step_failed: bool,
    },
    RecordBank {
        bank: RoboticsSensorBank,
        result: Result<usize, RoboticsWorldError>,
        panicked: bool,
    },
    Unit {
        result: Result<(), RoboticsWorldError>,
        panicked: bool,
    },
}

impl BatchOutcome {
    const fn quarantine_update(&self) -> Option<bool> {
        match self {
            Self::Step(res) => {
                if res.is_err() {
                    Some(true)
                } else {
                    None
                }
            }
            Self::Prepare(res) => {
                if res.is_err() {
                    Some(true)
                } else {
                    None
                }
            }
            Self::EvalSensors { panicked, .. } => {
                if *panicked {
                    Some(true)
                } else {
                    None
                }
            }
            Self::StepAndEvalSensors { step_failed, .. } => {
                if *step_failed {
                    Some(true)
                } else {
                    None
                }
            }
            Self::RecordBank { panicked, .. } => {
                if *panicked {
                    Some(true)
                } else {
                    None
                }
            }
            Self::Unit { result, panicked } => {
                if *panicked {
                    Some(true)
                } else if result.is_ok() {
                    Some(false)
                } else {
                    None
                }
            }
        }
    }

    fn into_unit(self) -> Result<(), RoboticsWorldError> {
        match self {
            Self::Unit { result, .. } => result,
            _ => unreachable!("reset/restore dispatch always produces Unit outcomes"),
        }
    }

    fn into_step(self) -> Result<WorldStepReport, RoboticsWorldError> {
        match self {
            Self::Step(res) => res,
            _ => unreachable!("step dispatch always produces Step outcomes"),
        }
    }

    fn into_prepare(self) -> Result<PreparedSubstep, RoboticsWorldError> {
        match self {
            Self::Prepare(res) => res,
            _ => unreachable!("prepare dispatch always produces Prepare outcomes"),
        }
    }

    fn into_eval_sensors(self) -> Result<Vec<f64>, RoboticsWorldError> {
        match self {
            Self::EvalSensors { result, .. } => result,
            _ => unreachable!("eval_sensors dispatch always produces EvalSensors outcomes"),
        }
    }

    fn into_step_and_eval_sensors(
        self,
    ) -> Result<(WorldStepReport, Vec<f64>), RoboticsWorldError> {
        match self {
            Self::StepAndEvalSensors { result, .. } => result,
            _ => unreachable!(
                "step_and_eval_sensors dispatch always produces StepAndEvalSensors outcomes"
            ),
        }
    }

    fn into_record_bank(self) -> (RoboticsSensorBank, Result<usize, RoboticsWorldError>) {
        match self {
            Self::RecordBank { bank, result, .. } => (bank, result),
            _ => unreachable!("record_sensor_banks dispatch always produces RecordBank outcomes"),
        }
    }
}

/// Lightweight observability counters for [`RoboticsWorldBatch`] hybrid
/// spin-then-park dispatch synchronization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchPoolStats {
    /// Total parallel dispatches executed through the persistent worker pool.
    pub dispatches: u64,
    /// Cumulative number of times a worker thread transitioned past the spin
    /// window into an OS `Condvar` sleep.
    pub worker_parks: u64,
    /// Cumulative number of times the coordinator thread transitioned past the
    /// spin window into an OS `Condvar` sleep awaiting worker completion.
    pub main_parks: u64,
}

struct PoolShared {
    // Read callbacks can nest. Dispatch holds exclusive batch access until
    // all workers release their per-item guards.
    worlds: Vec<RwLock<RoboticsWorld>>,
    worker_ranges: Vec<Range<usize>>,
    worker_outcomes: Vec<Mutex<Vec<BatchOutcome>>>,
    task: RwLock<Option<Arc<BatchTask>>>,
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

/// Persistent worker-pool executor for independent (possibly heterogeneous)
/// [`RoboticsWorld`] instances.
pub struct RoboticsWorldBatch {
    shared: Arc<PoolShared>,
    quarantined: Vec<bool>,
    workers: Vec<JoinHandle<()>>,
}

impl RoboticsWorldBatch {
    /// Create a batch owning `worlds` backed by up to `num_workers` persistent
    /// threads.
    ///
    /// When `num_workers == 1` or `worlds.len() <= 1`, no background threads
    /// are spawned and batches execute inline on the calling thread.
    ///
    /// # Errors
    /// Returns [`RoboticsWorldError::Invalid`] if `num_workers == 0` or if an
    /// OS worker thread cannot be spawned.
    pub fn new(
        worlds: Vec<RoboticsWorld>,
        num_workers: usize,
    ) -> Result<Self, RoboticsWorldError> {
        if num_workers == 0 {
            return Err(RoboticsWorldError::Invalid("num_workers must be >= 1"));
        }
        let n = worlds.len();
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
        let locked_worlds: Vec<RwLock<RoboticsWorld>> = worlds.into_iter().map(RwLock::new).collect();
        let shared = Arc::new(PoolShared {
            worlds: locked_worlds,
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
                .name(format!("fs-robotics-batch-{wid}"))
                .spawn(move || worker_loop(&shared_clone, wid, range));
            match spawn_res {
                Ok(handle) => workers.push(handle),
                Err(_) => {
                    shutdown_workers(&shared, &mut workers);
                    return Err(RoboticsWorldError::Invalid(
                        "failed to spawn persistent RoboticsWorldBatch worker thread",
                    ));
                }
            }
        }

        Ok(Self {
            shared,
            quarantined: vec![false; n],
            workers,
        })
    }

    /// Configure the bounded spin-before-park duration used by workers and the
    /// coordinator before falling back to OS `Condvar` parking (default `50 µs`;
    /// pass `Duration::ZERO` for immediate OS parking).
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

    /// Current hybrid spin-before-park duration.
    #[must_use]
    pub fn spin_before_park(&self) -> Duration {
        Duration::from_nanos(self.shared.spin_before_park_ns.load(Ordering::Relaxed))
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

    /// Number of worlds held in this batch.
    #[must_use]
    pub fn world_count(&self) -> usize {
        self.shared.worlds.len()
    }

    /// Number of persistent background worker threads (`0` when batches run
    /// inline on the calling thread).
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Whether world `world_id` is currently quarantined following an error.
    ///
    /// # Errors
    /// Returns [`RoboticsWorldError::Invalid`] if `world_id >= world_count()`.
    pub fn is_quarantined(&self, world_id: usize) -> Result<bool, RoboticsWorldError> {
        self.quarantined
            .get(world_id)
            .copied()
            .ok_or(RoboticsWorldError::Invalid("world_id out of range"))
    }

    /// Clear the quarantine flag for world `world_id`.
    ///
    /// # Errors
    /// Returns [`RoboticsWorldError::Invalid`] if `world_id >= world_count()`.
    pub fn clear_quarantine(&mut self, world_id: usize) -> Result<(), RoboticsWorldError> {
        let slot = self
            .quarantined
            .get_mut(world_id)
            .ok_or(RoboticsWorldError::Invalid("world_id out of range"))?;
        *slot = false;
        Ok(())
    }

    /// Borrow world `world_id` immutably between batch dispatches.
    ///
    /// # Errors
    /// Returns [`RoboticsWorldError::Invalid`] if `world_id >= world_count()`.
    pub fn with_world<R>(
        &self,
        world_id: usize,
        f: impl FnOnce(&RoboticsWorld) -> R,
    ) -> Result<R, RoboticsWorldError> {
        let lock = self
            .shared
            .worlds
            .get(world_id)
            .ok_or(RoboticsWorldError::Invalid("world_id out of range"))?;
        let guard = lock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(f(&guard))
    }

    /// Borrow world `world_id` mutably between batch dispatches.
    ///
    /// # Errors
    /// Returns [`RoboticsWorldError::Invalid`] if `world_id >= world_count()`.
    pub fn with_world_mut<R>(
        &mut self,
        world_id: usize,
        f: impl FnOnce(&mut RoboticsWorld) -> R,
    ) -> Result<R, RoboticsWorldError> {
        let lock = self
            .shared
            .worlds
            .get(world_id)
            .ok_or(RoboticsWorldError::Invalid("world_id out of range"))?;
        let mut guard = lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(f(&mut guard))
    }

    /// Replace world `world_id` with `replacement`, clearing any quarantine flag
    /// and returning the previous world instance.
    ///
    /// # Errors
    /// Returns [`RoboticsWorldError::Invalid`] if `world_id >= world_count()`.
    pub fn replace_world(
        &mut self,
        world_id: usize,
        replacement: RoboticsWorld,
    ) -> Result<RoboticsWorld, RoboticsWorldError> {
        let lock = self
            .shared
            .worlds
            .get(world_id)
            .ok_or(RoboticsWorldError::Invalid("world_id out of range"))?;
        let mut guard = lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = core::mem::replace(&mut *guard, replacement);
        self.quarantined[world_id] = false;
        Ok(prev)
    }

    /// Advance every non-quarantined world by `dt_s` with its matching entry in
    /// `commands`.
    ///
    /// # Errors
    /// Returns a top-level [`RoboticsWorldError::Invalid`] without mutating any
    /// world if `commands.len() != world_count()`. Per-world physics failures are
    /// returned in their corresponding output slot and quarantine only that world.
    pub fn step_all(
        &mut self,
        dt_s: f64,
        commands: &[WorldCommand],
    ) -> Result<Vec<Result<WorldStepReport, RoboticsWorldError>>, RoboticsWorldError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        if commands.len() != self.world_count() {
            return Err(RoboticsWorldError::Invalid(
                "commands length must match world_count",
            ));
        }
        let task = BatchTask::Step {
            dt_s,
            commands: commands.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(BatchOutcome::into_step)
            .collect())
    }

    /// Run [`RoboticsWorld::prepare_substep`] across every non-quarantined world
    /// for split external-contact workflows.
    ///
    /// # Errors
    /// Returns a top-level [`RoboticsWorldError::Invalid`] without mutating any
    /// world if `commands.len() != world_count()`.
    pub fn prepare_all(
        &mut self,
        dt_s: f64,
        commands: &[WorldCommand],
    ) -> Result<Vec<Result<PreparedSubstep, RoboticsWorldError>>, RoboticsWorldError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        if commands.len() != self.world_count() {
            return Err(RoboticsWorldError::Invalid(
                "commands length must match world_count",
            ));
        }
        let task = BatchTask::Prepare {
            dt_s,
            commands: commands.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(BatchOutcome::into_prepare)
            .collect())
    }

    /// Run [`RoboticsWorld::finish_substep`] across every non-quarantined world
    /// using each world's caller-supplied slice of extra external contacts.
    ///
    /// # Errors
    /// Returns a top-level [`RoboticsWorldError::Invalid`] without mutating any
    /// world if `extra_contacts.len() != world_count()`.
    pub fn finish_all(
        &mut self,
        extra_contacts: &[&[ExternalContact]],
    ) -> Result<Vec<Result<WorldStepReport, RoboticsWorldError>>, RoboticsWorldError> {
        if extra_contacts.len() != self.world_count() {
            return Err(RoboticsWorldError::Invalid(
                "extra_contacts length must match world_count",
            ));
        }
        let task = BatchTask::Finish {
            extra_contacts: extra_contacts.iter().map(|s| (*s).to_vec()).collect(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(BatchOutcome::into_step)
            .collect())
    }

    /// Build a live primitive-backed [`SensorScene`] and geom index map for every
    /// world in the batch via [`RoboticsWorld::build_sensor_scene`].
    ///
    /// # Errors
    /// Returns [`RoboticsWorldError::Invalid`] if `sites.len() != world_count()`
    /// or `cameras.len() != world_count()`.
    pub fn build_sensor_scenes_all(
        &self,
        sites: &[Vec<SiteSpec>],
        cameras: &[Vec<CameraSpec>],
    ) -> Result<Vec<(SensorScene, Vec<Option<usize>>)>, RoboticsWorldError> {
        let n = self.world_count();
        if sites.len() != n || cameras.len() != n {
            return Err(RoboticsWorldError::Invalid(
                "sites and cameras lengths must match world_count",
            ));
        }
        let mut out = Vec::with_capacity(n);
        for idx in 0..n {
            let guard = self.shared.worlds[idx]
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            out.push(guard.build_sensor_scene(sites[idx].clone(), cameras[idx].clone()));
        }
        Ok(out)
    }

    /// Evaluate all three sensor stages (`Pos`, `Vel`, `Acc`) in parallel across
    /// every non-quarantined world using the persistent worker pool.
    ///
    /// Pure sensor-read errors (for example buffer width or binding mismatches)
    /// are returned in their world's slot without quarantining healthy physics
    /// state; unexpected panics quarantine only the panicking world. Results are
    /// bit-identical across worker counts.
    ///
    /// # Errors
    /// Returns a top-level [`RoboticsWorldError::Invalid`] without mutating any
    /// world if `scenes`, `bindings`, or `widths` lengths disagree with `world_count()`.
    pub fn evaluate_sensors_all(
        &mut self,
        scenes: &[SensorScene],
        bindings: &[&[SensorBinding]],
        widths: &[usize],
    ) -> Result<Vec<Result<Vec<f64>, RoboticsWorldError>>, RoboticsWorldError> {
        let n = self.world_count();
        if scenes.len() != n || bindings.len() != n || widths.len() != n {
            return Err(RoboticsWorldError::Invalid(
                "scenes, bindings, and widths lengths must match world_count",
            ));
        }
        let task = BatchTask::EvalSensors {
            scenes: scenes.to_vec(),
            bindings: bindings.iter().map(|s| (*s).to_vec()).collect(),
            widths: widths.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(BatchOutcome::into_eval_sensors)
            .collect())
    }

    /// Advance every non-quarantined world by `dt_s` and immediately evaluate all
    /// three sensor stages (`Pos`, `Vel`, `Acc`) in a single persistent-pool
    /// barrier wakeup.
    ///
    /// Physics step failures or unexpected panics quarantine only the failing
    /// world; pure sensor-read errors after a successful step are returned in that
    /// world's slot without quarantining its healthy physics state.
    ///
    /// # Errors
    /// Returns a top-level [`RoboticsWorldError::Invalid`] without mutating any
    /// world if `dt_s` is non-positive/non-finite or any slice length disagrees
    /// with `world_count()`.
    pub fn step_and_evaluate_sensors_all(
        &mut self,
        dt_s: f64,
        commands: &[WorldCommand],
        scenes: &[SensorScene],
        bindings: &[&[SensorBinding]],
        widths: &[usize],
    ) -> Result<Vec<Result<(WorldStepReport, Vec<f64>), RoboticsWorldError>>, RoboticsWorldError>
    {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(RoboticsWorldError::Invalid("dt_s must be finite and > 0"));
        }
        let n = self.world_count();
        if commands.len() != n || scenes.len() != n || bindings.len() != n || widths.len() != n {
            return Err(RoboticsWorldError::Invalid(
                "commands, scenes, bindings, and widths lengths must match world_count",
            ));
        }
        let task = BatchTask::StepAndEvalSensors {
            dt_s,
            commands: commands.to_vec(),
            scenes: scenes.to_vec(),
            bindings: bindings.iter().map(|s| (*s).to_vec()).collect(),
            widths: widths.to_vec(),
            quarantined: self.quarantined.clone(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(BatchOutcome::into_step_and_eval_sensors)
            .collect())
    }

    /// Evaluate all three sensor stages and commit samples into each world's
    /// delayed/multi-rate [`RoboticsSensorBank`] in parallel across the persistent
    /// worker pool with zero bank clones.
    ///
    /// Every supplied bank is always returned in exact world index order (even
    /// for quarantined or failing worlds) alongside each world's committed sample
    /// count result. Pure sensor/bank errors do not quarantine healthy physics
    /// worlds; unexpected panics quarantine only the panicking world.
    ///
    /// # Errors
    /// Returns a top-level [`RoboticsWorldError::Invalid`] without mutating any
    /// world if `scenes`, `bindings`, or `banks` lengths disagree with `world_count()`.
    pub fn record_sensor_banks_all(
        &mut self,
        scenes: &[SensorScene],
        bindings: &[&[SensorBinding]],
        banks: Vec<RoboticsSensorBank>,
    ) -> Result<(Vec<RoboticsSensorBank>, Vec<Result<usize, RoboticsWorldError>>), RoboticsWorldError>
    {
        let n = self.world_count();
        if scenes.len() != n || bindings.len() != n || banks.len() != n {
            return Err(RoboticsWorldError::Invalid(
                "scenes, bindings, and banks lengths must match world_count",
            ));
        }
        let task = BatchTask::RecordSensorBanks {
            scenes: scenes.to_vec(),
            bindings: bindings.iter().map(|s| (*s).to_vec()).collect(),
            banks: banks.into_iter().map(|b| Mutex::new(Some(b))).collect(),
            quarantined: self.quarantined.clone(),
        };
        let mut out_banks = Vec::with_capacity(n);
        let mut out_results = Vec::with_capacity(n);
        for outcome in self.dispatch(task) {
            let (bank, res) = outcome.into_record_bank();
            out_banks.push(bank);
            out_results.push(res);
        }
        Ok((out_banks, out_results))
    }

    /// Capture a [`RoboticsWorldCheckpoint`] for every world in canonical index order.
    #[must_use]
    pub fn checkpoint_all(&self) -> Vec<RoboticsWorldCheckpoint> {
        let n = self.world_count();
        let mut out = Vec::with_capacity(n);
        for idx in 0..n {
            let guard = self.shared.worlds[idx]
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            out.push(guard.checkpoint());
        }
        out
    }

    /// Atomically reset every world's `(time_s, qpos, qvel)` in parallel on the
    /// persistent worker pool via [`RoboticsWorld::reset_state`].
    ///
    /// Worlds whose reset succeeds have their quarantine flag cleared; worlds
    /// whose reset fails atomically preserve their prior quarantine flag (while
    /// an unexpected worker panic quarantines that world).
    ///
    /// # Errors
    /// Returns a top-level [`RoboticsWorldError::Invalid`] without mutating any
    /// world if `states.len() != world_count()`.
    pub fn reset_all(
        &mut self,
        states: &[(f64, Vec<f64>, Vec<f64>)],
    ) -> Result<Vec<Result<(), RoboticsWorldError>>, RoboticsWorldError> {
        if states.len() != self.world_count() {
            return Err(RoboticsWorldError::Invalid(
                "states length must match world_count",
            ));
        }
        let task = BatchTask::ResetAll {
            states: states.to_vec(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(BatchOutcome::into_unit)
            .collect())
    }

    /// Restore every world from its matching [`RoboticsWorldCheckpoint`] in
    /// parallel on the persistent worker pool via [`RoboticsWorld::restore`].
    ///
    /// Worlds whose restore succeeds have their quarantine flag cleared; worlds
    /// whose restore fails atomically preserve their prior quarantine flag
    /// (while an unexpected worker panic quarantines that world).
    ///
    /// # Errors
    /// Returns a top-level [`RoboticsWorldError::Invalid`] without mutating any
    /// world if `checkpoints.len() != world_count()`.
    pub fn restore_all(
        &mut self,
        checkpoints: &[RoboticsWorldCheckpoint],
    ) -> Result<Vec<Result<(), RoboticsWorldError>>, RoboticsWorldError> {
        if checkpoints.len() != self.world_count() {
            return Err(RoboticsWorldError::Invalid(
                "checkpoints length must match world_count",
            ));
        }
        let task = BatchTask::RestoreAll {
            checkpoints: checkpoints.to_vec(),
        };
        Ok(self
            .dispatch(task)
            .into_iter()
            .map(BatchOutcome::into_unit)
            .collect())
    }

    fn dispatch(&mut self, task: BatchTask) -> Vec<BatchOutcome> {
        let n = self.world_count();
        if n == 0 {
            return Vec::new();
        }
        let outcomes: Vec<BatchOutcome> = if self.workers.is_empty() {
            (0..n)
                .map(|idx| eval_world(&self.shared.worlds[idx], idx, &task))
                .collect()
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

            // Dekker SeqCst check: only acquire `park_mu` & issue `notify_all` if at least
            // one worker is parked or entering park. Hot-spinning workers wake with 0 syscalls.
            if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
                let _guard = self
                    .shared
                    .park_mu
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                self.shared.start_cv.notify_all();
            }

            // Coordinator hybrid spin-then-park wait for `remaining_workers == 0`.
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

impl Drop for RoboticsWorldBatch {
    fn drop(&mut self) {
        shutdown_workers(&self.shared, &mut self.workers);
    }
}

fn wait_for_workers_done(shared: &PoolShared) {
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

fn shutdown_workers(shared: &PoolShared, workers: &mut Vec<JoinHandle<()>>) {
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

fn worker_loop(shared: &PoolShared, worker_id: usize, range: Range<usize>) {
    let _hybrid_guard = fs_exec::enter_hybrid_work_pool_scope();
    let mut seen_gen = 0u64;
    let mut local = Vec::with_capacity(range.len());
    loop {
        // Hybrid spin-then-park wait for next generation or shutdown.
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
            Arc::clone(
                slot.as_ref()
                    .expect("task is always installed before advancing generation"),
            )
        };

        local.clear();
        for idx in range.clone() {
            local.push(eval_world(&shared.worlds[idx], idx, &task));
        }
        {
            let mut out_guard = shared.worker_outcomes[worker_id]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            out_guard.clear();
            out_guard.extend(local.drain(..));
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

fn eval_world(lock: &RwLock<RoboticsWorld>, idx: usize, task: &BatchTask) -> BatchOutcome {
    match task {
        BatchTask::Step {
            dt_s,
            commands,
            quarantined,
        } => {
            if quarantined[idx] {
                return BatchOutcome::Step(Err(RoboticsWorldError::Invalid(QUARANTINED_MSG)));
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut guard = lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.step(*dt_s, &commands[idx])
            }));
            BatchOutcome::Step(res.unwrap_or(Err(RoboticsWorldError::Invalid(PANIC_MSG))))
        }
        BatchTask::Prepare {
            dt_s,
            commands,
            quarantined,
        } => {
            if quarantined[idx] {
                return BatchOutcome::Prepare(Err(RoboticsWorldError::Invalid(QUARANTINED_MSG)));
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut guard = lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.prepare_substep(*dt_s, &commands[idx]).cloned()
            }));
            BatchOutcome::Prepare(res.unwrap_or(Err(RoboticsWorldError::Invalid(PANIC_MSG))))
        }
        BatchTask::Finish {
            extra_contacts,
            quarantined,
        } => {
            if quarantined[idx] {
                return BatchOutcome::Step(Err(RoboticsWorldError::Invalid(QUARANTINED_MSG)));
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut guard = lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.finish_substep(&extra_contacts[idx])
            }));
            BatchOutcome::Step(res.unwrap_or(Err(RoboticsWorldError::Invalid(PANIC_MSG))))
        }
        BatchTask::EvalSensors {
            scenes,
            bindings,
            widths,
            quarantined,
        } => {
            if quarantined[idx] {
                return BatchOutcome::EvalSensors {
                    result: Err(RoboticsWorldError::Invalid(QUARANTINED_MSG)),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut guard = lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                eval_all_three_stages(&mut guard, &scenes[idx], &bindings[idx], widths[idx])
            }));
            match res {
                Ok(inner) => BatchOutcome::EvalSensors {
                    result: inner,
                    panicked: false,
                },
                Err(_) => BatchOutcome::EvalSensors {
                    result: Err(RoboticsWorldError::Invalid(PANIC_MSG)),
                    panicked: true,
                },
            }
        }
        BatchTask::StepAndEvalSensors {
            dt_s,
            commands,
            scenes,
            bindings,
            widths,
            quarantined,
        } => {
            if quarantined[idx] {
                return BatchOutcome::StepAndEvalSensors {
                    result: Err(RoboticsWorldError::Invalid(QUARANTINED_MSG)),
                    step_failed: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut guard = lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let report = match guard.step(*dt_s, &commands[idx]) {
                    Ok(rep) => rep,
                    Err(err) => return (Err(err), true),
                };
                match eval_all_three_stages(&mut guard, &scenes[idx], &bindings[idx], widths[idx]) {
                    Ok(obs) => (Ok((report, obs)), false),
                    Err(err) => (Err(err), false),
                }
            }));
            match res {
                Ok((result, step_failed)) => BatchOutcome::StepAndEvalSensors {
                    result,
                    step_failed,
                },
                Err(_) => BatchOutcome::StepAndEvalSensors {
                    result: Err(RoboticsWorldError::Invalid(PANIC_MSG)),
                    step_failed: true,
                },
            }
        }
        BatchTask::RecordSensorBanks {
            scenes,
            bindings,
            banks,
            quarantined,
        } => {
            let mut bank = banks[idx]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .expect("each world index is visited by exactly one worker");
            if quarantined[idx] {
                return BatchOutcome::RecordBank {
                    bank,
                    result: Err(RoboticsWorldError::Invalid(QUARANTINED_MSG)),
                    panicked: false,
                };
            }
            let res = catch_unwind(AssertUnwindSafe(|| {
                let mut guard = lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.record_sensor_bank(&scenes[idx], &bindings[idx], &mut bank)
            }));
            match res {
                Ok(inner) => BatchOutcome::RecordBank {
                    bank,
                    result: inner,
                    panicked: false,
                },
                Err(_) => BatchOutcome::RecordBank {
                    bank,
                    result: Err(RoboticsWorldError::Invalid(PANIC_MSG)),
                    panicked: true,
                },
            }
        }
        BatchTask::ResetAll { states } => {
            let (t, ref q, ref v) = states[idx];
            match catch_unwind(AssertUnwindSafe(|| {
                let mut guard = lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.reset_state(t, q, v)
            })) {
                Ok(result) => BatchOutcome::Unit {
                    result,
                    panicked: false,
                },
                Err(_) => BatchOutcome::Unit {
                    result: Err(RoboticsWorldError::Invalid(PANIC_MSG)),
                    panicked: true,
                },
            }
        }
        BatchTask::RestoreAll { checkpoints } => {
            match catch_unwind(AssertUnwindSafe(|| {
                let mut guard = lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.restore(&checkpoints[idx])
            })) {
                Ok(result) => BatchOutcome::Unit {
                    result,
                    panicked: false,
                },
                Err(_) => BatchOutcome::Unit {
                    result: Err(RoboticsWorldError::Invalid(PANIC_MSG)),
                    panicked: true,
                },
            }
        }
    }
}

fn eval_all_three_stages(
    world: &mut RoboticsWorld,
    scene: &SensorScene,
    bindings: &[SensorBinding],
    width: usize,
) -> Result<Vec<f64>, RoboticsWorldError> {
    let mut out = vec![0.0_f64; width];
    for stage in [SensorStage::Pos, SensorStage::Vel, SensorStage::Acc] {
        world.evaluate_sensors(scene, bindings, stage, &mut out)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use fs_query::primitives::ColliderShape;
    use fs_ga::{Mat3, Se3, Vec3};
    use fs_mbd::articulated::{ArticulatedModel, JointModel, Link, SpatialInertia};

    use super::*;
    use crate::robotics_world::{RoboticsWorldConfig, WorldGeom, WorldShape};

    fn make_dropping_sphere(z0: f64, mass: f64) -> RoboticsWorld {
        let i = 0.4 * mass * 0.01;
        let inertia = SpatialInertia::new(
            mass,
            Vec3::new(0.0, 0.0, 0.0),
            Mat3 {
                m: [i, 0.0, 0.0, 0.0, i, 0.0, 0.0, 0.0, i],
            },
        )
        .expect("inertia");
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "ball",
                None,
                Se3::identity(),
                JointModel::free(),
                inertia,
            )])
            .expect("model"),
        );
        let q0 = vec![0.0, 0.0, z0, 1.0, 0.0, 0.0, 0.0];
        let v0 = vec![0.0; 6];
        let mut world =
            RoboticsWorld::new(model, q0, v0, RoboticsWorldConfig::default()).expect("world");
        world
            .add_geom(WorldGeom::new(
                None,
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Plane),
                0.6,
            ))
            .expect("floor");
        world
            .add_geom(WorldGeom::new(
                Some(0),
                Se3::identity(),
                WorldShape::Primitive(ColliderShape::Sphere { radius: 0.1 }),
                0.6,
            ))
            .expect("sphere");
        world
    }

    fn make_hinge_world(q0: f64) -> RoboticsWorld {
        let inertia = SpatialInertia::new(
            1.5,
            Vec3::new(0.0, 0.0, -0.25),
            Mat3 {
                m: [0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.05],
            },
        )
        .expect("inertia");
        let model = Arc::new(
            ArticulatedModel::new(vec![Link::new(
                "pendulum",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).expect("rev"),
                inertia,
            )])
            .expect("model"),
        );
        RoboticsWorld::new(model, vec![q0], vec![0.0], RoboticsWorldConfig::default()).expect("hinge")
    }

    #[test]
    fn persistent_pool_is_bit_exact_across_worker_counts_on_heterogeneous_worlds() {
        let build_worlds = || {
            vec![
                make_dropping_sphere(0.105, 1.0),
                make_hinge_world(0.4),
                make_dropping_sphere(0.115, 2.2),
                make_hinge_world(-0.7),
                make_dropping_sphere(0.125, 0.8),
                make_hinge_world(1.1),
            ]
        };
        let mut cmds = vec![
            WorldCommand::zero(6),
            WorldCommand::zero(1),
            WorldCommand::zero(6),
            WorldCommand::zero(1),
            WorldCommand::zero(6),
            WorldCommand::zero(1),
        ];
        cmds[1].qfrc_applied[0] = 0.75;
        cmds[3].qfrc_applied[0] = -1.25;
        cmds[4].qfrc_applied[0] = 2.0;

        let mut single = RoboticsWorldBatch::new(build_worlds(), 1).expect("1 worker");
        let mut multi = RoboticsWorldBatch::new(build_worlds(), 4).expect("4 workers");
        assert_eq!(single.worker_count(), 0, "single-worker executes inline");
        assert_eq!(multi.worker_count(), 4);

        for _ in 0..10 {
            let r1 = single.step_all(0.004, &cmds).expect("step single");
            let r4 = multi.step_all(0.004, &cmds).expect("step multi");
            for i in 0..6 {
                let a = r1[i].as_ref().expect("single ok");
                let b = r4[i].as_ref().expect("multi ok");
                assert_eq!(a.time_s.to_bits(), b.time_s.to_bits());
                assert_eq!(a.contact_count, b.contact_count);
                assert_eq!(a.awake_trees, b.awake_trees);
            }
        }
        // Also exercise split prepare_all / finish_all parity.
        let empty: [&[ExternalContact]; 6] = [&[]; 6];
        let p1 = single.prepare_all(0.004, &cmds).expect("prep 1");
        let p4 = multi.prepare_all(0.004, &cmds).expect("prep 4");
        for i in 0..6 {
            assert_eq!(
                p1[i].as_ref().expect("p1").detected_contacts.len(),
                p4[i].as_ref().expect("p4").detected_contacts.len()
            );
        }
        let _ = single.finish_all(&empty).expect("fin 1");
        let _ = multi.finish_all(&empty).expect("fin 4");

        for i in 0..6 {
            let (q1, v1) = single
                .with_world(i, |w| (w.qpos().to_vec(), w.qvel().to_vec()))
                .expect("w1");
            let (q4, v4) = multi
                .with_world(i, |w| (w.qpos().to_vec(), w.qvel().to_vec()))
                .expect("w4");
            let q1_bits: Vec<u64> = q1.into_iter().map(f64::to_bits).collect();
            let q4_bits: Vec<u64> = q4.into_iter().map(f64::to_bits).collect();
            let v1_bits: Vec<u64> = v1.into_iter().map(f64::to_bits).collect();
            let v4_bits: Vec<u64> = v4.into_iter().map(f64::to_bits).collect();
            assert_eq!(q1_bits, q4_bits, "world {i} qpos must be bit-identical");
            assert_eq!(v1_bits, v4_bits, "world {i} qvel must be bit-identical");
        }
    }

    #[test]
    fn failure_quarantines_only_failing_world_and_replace_recovers() {
        assert!(RoboticsWorldBatch::new(Vec::new(), 0).is_err());
        let mut batch = RoboticsWorldBatch::new(
            vec![make_hinge_world(0.2), make_hinge_world(0.5), make_hinge_world(-0.3)],
            2,
        )
        .expect("batch");
        // Invalid batch-wide dt_s or mismatched command length fails closed without quarantining.
        let valid_cmds = vec![WorldCommand::zero(1); 3];
        assert!(batch.step_all(f64::NAN, &valid_cmds).is_err());
        assert!(batch.step_all(0.0, &valid_cmds).is_err());
        assert!(batch.step_all(0.005, &[WorldCommand::zero(1)]).is_err());
        assert!(!batch.is_quarantined(0).expect("q0"));
        assert!(!batch.is_quarantined(1).expect("q1"));

        // Feed a wrong-length command only to world 1 -> world 1 fails and is quarantined,
        // while worlds 0 and 2 keep advancing cleanly.
        let bad_cmds = vec![
            WorldCommand::zero(1),
            WorldCommand::zero(9),
            WorldCommand::zero(1),
        ];
        let res = batch.step_all(0.005, &bad_cmds).expect("dispatch ok");
        assert!(res[0].is_ok());
        assert!(res[1].is_err());
        assert!(res[2].is_ok());
        assert!(!batch.is_quarantined(0).expect("q0"));
        assert!(batch.is_quarantined(1).expect("q1"));
        assert!(!batch.is_quarantined(2).expect("q2"));

        // Subsequent step with valid commands still skips quarantined world 1.
        let good_cmds = vec![WorldCommand::zero(1); 3];
        let res2 = batch.step_all(0.005, &good_cmds).expect("dispatch 2");
        assert!(res2[0].is_ok());
        assert!(res2[1].is_err());
        assert!(res2[2].is_ok());

        // Replacing world 1 clears quarantine and resumes stepping cleanly.
        let _ = batch.replace_world(1, make_hinge_world(0.0)).expect("replace");
        assert!(!batch.is_quarantined(1).expect("q1 cleared"));
        let res3 = batch.step_all(0.005, &good_cmds).expect("dispatch 3");
        assert!(res3.iter().all(Result::is_ok));
    }

    #[test]
    fn parallel_sensor_evaluation_and_bank_recording_are_bit_exact_across_worker_counts() {
        use fs_ga::{So3, So3Tangent};
        use fs_mbd::sensors::{RoboticsSensorKind, SiteShape};
        use fs_scenario::sensor::robotics::SensorHistoryInterp;
        use fs_scenario::sensor::{
            RoboticsSensorKind as ScenSensorKind, RoboticsSensorSpec, SensorSamplingSpec,
        };

        let build_batch = |workers: usize| {
            let worlds = vec![
                make_dropping_sphere(0.105, 1.0),
                make_hinge_world(0.45),
                make_dropping_sphere(0.115, 2.0),
                make_hinge_world(-0.65),
            ];
            RoboticsWorldBatch::new(worlds, workers).expect("batch")
        };

        let mut single = build_batch(1);
        let mut multi = build_batch(4);

        let down_rot = So3::exp(So3Tangent {
            angular: Vec3::new(core::f64::consts::PI, 0.0, 0.0),
        })
        .expect("rot");
        let down_pose = Se3::from_parts(down_rot, Vec3::new(0.0, 0.0, 0.0)).expect("se3");
        let sites: Vec<Vec<SiteSpec>> = vec![
            vec![SiteSpec {
                body: Some(0),
                local_pose: down_pose,
                shape: SiteShape::Sphere { radius: 0.02 },
            }],
            Vec::new(),
            vec![SiteSpec {
                body: Some(0),
                local_pose: down_pose,
                shape: SiteShape::Sphere { radius: 0.02 },
            }],
            Vec::new(),
        ];
        let cameras: Vec<Vec<CameraSpec>> = vec![Vec::new(); 4];
        let built1 = single
            .build_sensor_scenes_all(&sites, &cameras)
            .expect("scenes 1");
        let built4 = multi
            .build_sensor_scenes_all(&sites, &cameras)
            .expect("scenes 4");
        assert_eq!(built1.len(), 4);
        assert_eq!(built1[0].1, vec![Some(0), Some(1)]);
        assert_eq!(built1[1].1, Vec::<Option<usize>>::new());

        let scenes1: Vec<SensorScene> = built1.into_iter().map(|(s, _)| s).collect();
        let scenes4: Vec<SensorScene> = built4.into_iter().map(|(s, _)| s).collect();

        let b_sphere = [
            SensorBinding::new(RoboticsSensorKind::Rangefinder { site: 0 }, Some(5.0), 0),
            SensorBinding::new(RoboticsSensorKind::Touch { site: 0 }, None, 1),
        ];
        let b_sphere_bank = [
            SensorBinding::new(RoboticsSensorKind::Touch { site: 0 }, None, 0),
            SensorBinding::new(RoboticsSensorKind::Accelerometer { site: 0 }, None, 1),
        ];
        let b_hinge = [
            SensorBinding::new(RoboticsSensorKind::JointPos { link: 0 }, None, 0),
            SensorBinding::new(RoboticsSensorKind::JointVel { link: 0 }, None, 1),
            SensorBinding::new(RoboticsSensorKind::JointActFrc { link: 0 }, None, 2),
        ];
        let bindings: [&[SensorBinding]; 4] = [&b_sphere, &b_hinge, &b_sphere, &b_hinge];
        let bank_bindings: [&[SensorBinding]; 4] =
            [&b_sphere_bank, &b_hinge, &b_sphere_bank, &b_hinge];
        let widths = [2_usize, 3, 2, 3];
        let bank_widths = [4_usize, 3, 4, 3];

        let mut cmds = vec![
            WorldCommand::zero(6),
            WorldCommand::zero(1),
            WorldCommand::zero(6),
            WorldCommand::zero(1),
        ];
        cmds[1].qfrc_act_other[0] = 1.8;
        cmds[3].qfrc_act_other[0] = -2.2;

        let make_banks = || {
            let sampling = SensorSamplingSpec {
                capacity: 16,
                delay_s: 0.008,
                interval_s: 0.004,
                phase_s: 0.0,
                interp: SensorHistoryInterp::ZeroOrderHold,
            };
            vec![
                RoboticsSensorBank::new(
                    vec![
                        RoboticsSensorSpec::new(1, "touch0", ScenSensorKind::Touch { site: 0 })
                            .with_sampling(sampling),
                        RoboticsSensorSpec::new(
                            2,
                            "acc0",
                            ScenSensorKind::Accelerometer { site: 0 },
                        ),
                    ],
                    0.0,
                    &[0.0; 4],
                )
                .expect("bank 0"),
                RoboticsSensorBank::new(
                    vec![
                        RoboticsSensorSpec::new(1, "q1", ScenSensorKind::JointPos { link: 0 }),
                        RoboticsSensorSpec::new(2, "v1", ScenSensorKind::JointVel { link: 0 }),
                        RoboticsSensorSpec::new(3, "a1", ScenSensorKind::JointActFrc { link: 0 }),
                    ],
                    0.0,
                    &[0.45, 0.0, 0.0],
                )
                .expect("bank 1"),
                RoboticsSensorBank::new(
                    vec![
                        RoboticsSensorSpec::new(1, "touch2", ScenSensorKind::Touch { site: 0 })
                            .with_sampling(sampling),
                        RoboticsSensorSpec::new(
                            2,
                            "acc2",
                            ScenSensorKind::Accelerometer { site: 0 },
                        ),
                    ],
                    0.0,
                    &[0.0; 4],
                )
                .expect("bank 2"),
                RoboticsSensorBank::new(
                    vec![
                        RoboticsSensorSpec::new(1, "q3", ScenSensorKind::JointPos { link: 0 }),
                        RoboticsSensorSpec::new(2, "v3", ScenSensorKind::JointVel { link: 0 }),
                        RoboticsSensorSpec::new(3, "a3", ScenSensorKind::JointActFrc { link: 0 }),
                    ],
                    0.0,
                    &[-0.65, 0.0, 0.0],
                )
                .expect("bank 3"),
            ]
        };

        let mut banks1 = make_banks();
        let mut banks4 = make_banks();

        for _ in 0..12 {
            let out1 = single
                .step_and_evaluate_sensors_all(0.004, &cmds, &scenes1, &bindings, &widths)
                .expect("step+eval 1");
            let out4 = multi
                .step_and_evaluate_sensors_all(0.004, &cmds, &scenes4, &bindings, &widths)
                .expect("step+eval 4");
            for i in 0..4 {
                let (rep1, obs1) = out1[i].as_ref().expect("ok 1");
                let (rep4, obs4) = out4[i].as_ref().expect("ok 4");
                assert_eq!(rep1.time_s.to_bits(), rep4.time_s.to_bits());
                let bits1: Vec<u64> = obs1.iter().copied().map(f64::to_bits).collect();
                let bits4: Vec<u64> = obs4.iter().copied().map(f64::to_bits).collect();
                assert_eq!(bits1, bits4, "world {i} step_and_evaluate_sensors_all drift");
            }

            let (b1, r1) = single
                .record_sensor_banks_all(&scenes1, &bank_bindings, banks1)
                .expect("record 1");
            let (b4, r4) = multi
                .record_sensor_banks_all(&scenes4, &bank_bindings, banks4)
                .expect("record 4");
            banks1 = b1;
            banks4 = b4;
            for i in 0..4 {
                assert_eq!(r1[i].as_ref().expect("rec 1"), r4[i].as_ref().expect("rec 4"));
            }
        }

        // Verify direct standalone evaluate_sensors_all parity and physical readouts.
        let ev1 = single
            .evaluate_sensors_all(&scenes1, &bindings, &widths)
            .expect("eval 1");
        let ev4 = multi
            .evaluate_sensors_all(&scenes4, &bindings, &widths)
            .expect("eval 4");
        for i in 0..4 {
            let o1 = ev1[i].as_ref().expect("ev1 ok");
            let o4 = ev4[i].as_ref().expect("ev4 ok");
            let b1: Vec<u64> = o1.iter().copied().map(f64::to_bits).collect();
            let b4: Vec<u64> = o4.iter().copied().map(f64::to_bits).collect();
            assert_eq!(b1, b4, "world {i} evaluate_sensors_all drift");
        }
        // Spheres settled onto the z=0 plane: Rangefinder reads ~0.1 m height, hinge reads live JointActFrc.
        assert!((ev1[0].as_ref().unwrap()[0] - 0.1).abs() < 0.02);
        assert!((ev1[1].as_ref().unwrap()[2] - 1.8).abs() < 1.0e-12);
        assert!((ev1[3].as_ref().unwrap()[2] - (-2.2)).abs() < 1.0e-12);

        // Delayed bank readouts at final clock must be bit-exact between 1 and 4 workers.
        let t_now = single.with_world(0, |w| w.time_s()).expect("t_now");
        for i in 0..4 {
            let mut d1 = vec![0.0_f64; bank_widths[i]];
            let mut d4 = vec![0.0_f64; bank_widths[i]];
            banks1[i].read_delayed(t_now, &mut d1).expect("read 1");
            banks4[i].read_delayed(t_now, &mut d4).expect("read 4");
            let b1: Vec<u64> = d1.into_iter().map(f64::to_bits).collect();
            let b4: Vec<u64> = d4.into_iter().map(f64::to_bits).collect();
            assert_eq!(b1, b4, "world {i} delayed bank readout drift");
        }

        // Pure sensor-read width mismatch on world 1 must fail ONLY world 1 without quarantining it.
        let bad_widths = [2_usize, 1, 2, 3];
        let bad_ev = multi
            .evaluate_sensors_all(&scenes4, &bindings, &bad_widths)
            .expect("dispatch ok");
        assert!(bad_ev[0].is_ok());
        assert!(bad_ev[1].is_err());
        assert!(bad_ev[2].is_ok());
        assert!(bad_ev[3].is_ok());
        assert!(
            !multi.is_quarantined(1).expect("q1"),
            "benign sensor-read error must not quarantine healthy physics world"
        );
    }

    #[test]
    fn batch_checkpoint_restore_and_reset_all_are_bit_exact_and_clear_quarantine() {
        let build = |workers: usize| {
            RoboticsWorldBatch::new(
                vec![
                    make_dropping_sphere(0.11, 1.2),
                    make_hinge_world(0.35),
                    make_dropping_sphere(0.12, 1.8),
                    make_hinge_world(-0.55),
                ],
                workers,
            )
            .expect("batch")
        };
        let mut b1 = build(1);
        let mut b4 = build(4);
        let mut cmds = vec![
            WorldCommand::zero(6),
            WorldCommand::zero(1),
            WorldCommand::zero(6),
            WorldCommand::zero(1),
        ];
        cmds[1].qfrc_applied[0] = 1.5;
        cmds[3].qfrc_applied[0] = -1.1;

        for _ in 0..5 {
            let _ = b1.step_all(0.004, &cmds).expect("warmup 1");
            let _ = b4.step_all(0.004, &cmds).expect("warmup 4");
        }
        let cps1 = b1.checkpoint_all();
        let cps4 = b4.checkpoint_all();

        for _ in 0..10 {
            let _ = b1.step_all(0.004, &cmds).expect("roll 1a");
            let _ = b4.step_all(0.004, &cmds).expect("roll 4a");
        }
        let ref_q: Vec<Vec<u64>> = (0..4)
            .map(|i| {
                b1.with_world(i, |w| w.qpos().iter().copied().map(f64::to_bits).collect())
                    .expect("q")
            })
            .collect();

        // Poison world 1 into quarantine, then restore_all -> clears quarantine and replays 0-ULP identically.
        let bad_cmds = vec![
            WorldCommand::zero(6),
            WorldCommand::zero(9),
            WorldCommand::zero(6),
            WorldCommand::zero(1),
        ];
        let _ = b4.step_all(0.004, &bad_cmds).expect("quarantine world 1");
        assert!(b4.is_quarantined(1).expect("q1 true"));

        let res1 = b1.restore_all(&cps1).expect("restore 1");
        let res4 = b4.restore_all(&cps4).expect("restore 4");
        assert!(res1.iter().all(Result::is_ok));
        assert!(res4.iter().all(Result::is_ok));
        assert!(!b4.is_quarantined(1).expect("q1 cleared by restore_all"));

        for _ in 0..10 {
            let _ = b1.step_all(0.004, &cmds).expect("roll 1b");
            let _ = b4.step_all(0.004, &cmds).expect("roll 4b");
        }
        for i in 0..4 {
            let got1: Vec<u64> = b1
                .with_world(i, |w| w.qpos().iter().copied().map(f64::to_bits).collect())
                .expect("got1");
            let got4: Vec<u64> = b4
                .with_world(i, |w| w.qpos().iter().copied().map(f64::to_bits).collect())
                .expect("got4");
            assert_eq!(got1, ref_q[i], "world {i} single-worker restore replay drift");
            assert_eq!(got4, ref_q[i], "world {i} multi-worker restore replay drift");
        }

        // Atomic reset failure on a healthy world must NOT quarantine it.
        let bad_reset = vec![
            (f64::NAN, vec![0.0, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0], vec![0.0; 6]),
            (0.0, vec![0.0], vec![0.0]),
            (0.0, vec![0.0, 0.0, 0.20, 1.0, 0.0, 0.0, 0.0], vec![0.0; 6]),
            (0.0, vec![0.0], vec![0.0]),
        ];
        let bad_res = b4.reset_all(&bad_reset).expect("bad_reset dispatch");
        assert!(bad_res[0].is_err());
        assert!(bad_res[1..].iter().all(Result::is_ok));
        assert!(
            !b4.is_quarantined(0).expect("q0"),
            "atomic reset_all validation failure must not quarantine healthy world 0"
        );

        // reset_all resets every world cleanly to t=0 and clears quarantine.
        let reset_states = vec![
            (0.0, vec![0.0, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0], vec![0.0; 6]),
            (0.0, vec![0.0], vec![0.0]),
            (0.0, vec![0.0, 0.0, 0.20, 1.0, 0.0, 0.0, 0.0], vec![0.0; 6]),
            (0.0, vec![0.0], vec![0.0]),
        ];
        let r_res = b4.reset_all(&reset_states).expect("reset_all");
        assert!(r_res.iter().all(Result::is_ok));
        for i in 0..4 {
            assert_eq!(b4.with_world(i, |w| w.time_s()).expect("t"), 0.0);
        }
    }

    #[test]
    fn read_callback_can_checkpoint_its_own_batch() {
        let batch =
            RoboticsWorldBatch::new(vec![make_hinge_world(0.45), make_hinge_world(-0.35)], 2)
                .unwrap();
        let (done, received) = std::sync::mpsc::channel();
        let thread = thread::spawn(move || {
            batch
                .with_world(0, |_| assert_eq!(batch.checkpoint_all().len(), 2))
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
    fn hybrid_spin_then_park_preserves_bit_exact_parity_and_clean_park_wake() {
        let make_worlds = || {
            vec![
                make_dropping_sphere(0.18, 1.5),
                make_hinge_world(0.45),
                make_dropping_sphere(0.24, 1.8),
                make_hinge_world(-0.35),
            ]
        };
        let mut b_seq = RoboticsWorldBatch::new(make_worlds(), 1).expect("seq");
        let mut b_park = RoboticsWorldBatch::new(make_worlds(), 4)
            .expect("park")
            .with_spin_before_park(Duration::ZERO);
        let mut b_hybrid = RoboticsWorldBatch::new(make_worlds(), 4)
            .expect("hybrid")
            .with_spin_before_park(Duration::from_micros(DEFAULT_SPIN_BEFORE_PARK_US));
        assert_eq!(
            b_hybrid.spin_before_park(),
            Duration::from_micros(DEFAULT_SPIN_BEFORE_PARK_US)
        );

        let mut cmds = vec![
            WorldCommand::zero(6),
            WorldCommand::zero(1),
            WorldCommand::zero(6),
            WorldCommand::zero(1),
        ];
        cmds[1].qfrc_applied[0] = 0.8;
        cmds[3].qfrc_applied[0] = -0.6;

        // Observe the idle workers entering the wait before dispatching again.
        for step in 0..20 {
            if step == 12 {
                let start = Instant::now();
                while b_hybrid.shared.parked_workers.load(Ordering::SeqCst)
                    < b_hybrid.worker_count()
                {
                    assert!(
                        start.elapsed() < Duration::from_secs(10),
                        "worker park stalled"
                    );
                    thread::yield_now();
                }
            }
            let r_seq = b_seq.step_all(0.004, &cmds).expect("seq step");
            let r_park = b_park.step_all(0.004, &cmds).expect("park step");
            let r_hyb = b_hybrid.step_all(0.004, &cmds).expect("hyb step");
            assert!(r_seq.iter().all(Result::is_ok));
            assert!(r_park.iter().all(Result::is_ok));
            assert!(r_hyb.iter().all(Result::is_ok));
        }

        let st_hyb = b_hybrid.stats();
        assert_eq!(st_hyb.dispatches, 20);
        assert!(
            st_hyb.worker_parks >= 1,
            "workers should park during the idle phase (stats={st_hyb:?})"
        );
        let st_park = b_park.stats();
        assert_eq!(st_park.dispatches, 20);

        for i in 0..4 {
            let q_seq: Vec<u64> = b_seq
                .with_world(i, |w| w.qpos().iter().copied().map(f64::to_bits).collect())
                .expect("q_seq");
            let q_park: Vec<u64> = b_park
                .with_world(i, |w| w.qpos().iter().copied().map(f64::to_bits).collect())
                .expect("q_park");
            let q_hyb: Vec<u64> = b_hybrid
                .with_world(i, |w| w.qpos().iter().copied().map(f64::to_bits).collect())
                .expect("q_hyb");
            assert_eq!(q_park, q_seq, "world {i} pure-park parity drift");
            assert_eq!(q_hyb, q_seq, "world {i} hybrid spin-park parity drift");
        }
    }
}
