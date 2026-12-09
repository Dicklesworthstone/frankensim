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
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::robotics_world::{
    ExternalContact, PreparedSubstep, RoboticsWorld, RoboticsWorldError, WorldCommand,
    WorldStepReport,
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
}

enum BatchOutcome {
    Step(Result<WorldStepReport, RoboticsWorldError>),
    Prepare(Result<PreparedSubstep, RoboticsWorldError>),
}

impl BatchOutcome {
    const fn is_err(&self) -> bool {
        match self {
            Self::Step(res) => res.is_err(),
            Self::Prepare(res) => res.is_err(),
        }
    }

    fn into_step(self) -> Result<WorldStepReport, RoboticsWorldError> {
        match self {
            Self::Step(res) => res,
            Self::Prepare(_) => unreachable!("step dispatch always produces Step outcomes"),
        }
    }

    fn into_prepare(self) -> Result<PreparedSubstep, RoboticsWorldError> {
        match self {
            Self::Prepare(res) => res,
            Self::Step(_) => unreachable!("prepare dispatch always produces Prepare outcomes"),
        }
    }
}

struct PoolState {
    generation: u64,
    shutdown: bool,
    remaining_workers: usize,
    task: Option<Arc<BatchTask>>,
    outcomes: Vec<Option<BatchOutcome>>,
}

struct PoolShared {
    worlds: Vec<Mutex<RoboticsWorld>>,
    state: Mutex<PoolState>,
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
        let locked_worlds: Vec<Mutex<RoboticsWorld>> = worlds.into_iter().map(Mutex::new).collect();
        let outcomes = (0..n).map(|_| None).collect();
        let shared = Arc::new(PoolShared {
            worlds: locked_worlds,
            state: Mutex::new(PoolState {
                generation: 0,
                shutdown: false,
                remaining_workers: 0,
                task: None,
                outcomes,
            }),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let effective = if n <= 1 || num_workers == 1 {
            0
        } else {
            num_workers.min(n)
        };
        let mut workers = Vec::with_capacity(effective);
        if effective > 0 {
            let base = n / effective;
            let rem = n % effective;
            let mut cursor = 0usize;
            for wid in 0..effective {
                let len = base + usize::from(wid < rem);
                let range = cursor..cursor + len;
                cursor += len;
                let shared_clone = Arc::clone(&shared);
                let spawn_res = thread::Builder::new()
                    .name(format!("fs-robotics-batch-{wid}"))
                    .spawn(move || worker_loop(&shared_clone, range));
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
        }

        Ok(Self {
            shared,
            quarantined: vec![false; n],
            workers,
        })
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
            .lock()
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
            .lock()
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
            .lock()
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
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for slot in &mut state.outcomes {
                *slot = None;
            }
            state.task = Some(Arc::new(task));
            state.remaining_workers = self.workers.len();
            state.generation = state.generation.wrapping_add(1);
            self.shared.start_cv.notify_all();
            while state.remaining_workers > 0 {
                state = self
                    .shared
                    .done_cv
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            state.task = None;
            state
                .outcomes
                .iter_mut()
                .map(|slot| slot.take().expect("every world index is assigned to one worker"))
                .collect()
        };
        for (idx, outcome) in outcomes.iter().enumerate() {
            if outcome.is_err() {
                self.quarantined[idx] = true;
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

fn shutdown_workers(shared: &PoolShared, workers: &mut Vec<JoinHandle<()>>) {
    if workers.is_empty() {
        return;
    }
    {
        let mut state = shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.shutdown = true;
        shared.start_cv.notify_all();
    }
    for handle in workers.drain(..) {
        let _ = handle.join();
    }
}

fn worker_loop(shared: &PoolShared, range: Range<usize>) {
    let mut seen_gen = 0u64;
    let mut local = Vec::with_capacity(range.len());
    loop {
        let task = {
            let mut state = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !state.shutdown && state.generation == seen_gen {
                state = shared
                    .start_cv
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if state.shutdown {
                break;
            }
            seen_gen = state.generation;
            Arc::clone(
                state
                    .task
                    .as_ref()
                    .expect("task is always installed before advancing generation"),
            )
        };

        local.clear();
        for idx in range.clone() {
            local.push((idx, eval_world(&shared.worlds[idx], idx, &task)));
        }

        let mut state = shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (idx, outcome) in local.drain(..) {
            state.outcomes[idx] = Some(outcome);
        }
        state.remaining_workers -= 1;
        if state.remaining_workers == 0 {
            shared.done_cv.notify_one();
        }
    }
}

fn eval_world(lock: &Mutex<RoboticsWorld>, idx: usize, task: &BatchTask) -> BatchOutcome {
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
                    .lock()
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
                    .lock()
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
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.finish_substep(&extra_contacts[idx])
            }));
            BatchOutcome::Step(res.unwrap_or(Err(RoboticsWorldError::Invalid(PANIC_MSG))))
        }
    }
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
}
