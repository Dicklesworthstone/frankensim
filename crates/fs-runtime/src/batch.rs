#![forbid(unsafe_code)]
//! Native CPU [`BatchRunner`] with dual allocation modes, `step2` continuation,
//! shallow-copy `Arc<[T]>` asset sharing, MJWarp-style modulo broadcasting
//! ([`BroadcastField`]), `Mixed-3` heterogeneous multi-topology batches,
//! declarative `set_const` auto-derived domain randomization fixpoint,
//! safe `Result`-based divergence quarantine, optional deterministic global
//! burst contact pool, Philox 4x32-10 per-world RNG streams, and `fs_exec::Cx`
//! cancellation (`frankensim-mujoco-robotics-k6d9k.32`).

/// Zero-FMA 3D spatial articulated dynamics, CRBA/`L D L^T`, contacts, sleeping, and `set_const`.
pub mod dynamics;
/// Model specifications, shared `Arc<[T]>` assets, `BroadcastField<T>`, `BatchStateMask`, and dependency metadata.
pub mod model;
/// Pure-Rust Random123 Philox 4x32-10 per-world RNG streams.
pub mod rng;
#[cfg(feature = "robotics-world")]
mod robotics;

use core::ops::Range;
use std::collections::BTreeSet;
use std::sync::Arc;

use fs_alloc::{ArenaConfig, ArenaPool, CachePadded};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, RunId, StreamKey, weighted_ranges};

pub use dynamics::{BatchWorldData, ContactPoint, MaxBatchDims, compute_set_const_groups};
pub use model::{
    ALL_BATCH_STATE_BITS, ActuatorSpec, BatchAssets, BatchError, BatchJointKind, BatchKeyframe,
    BatchModelSpec, BatchSleepConfig, BatchSleepPolicy, BatchStage, BatchStateLayout,
    BatchStateMask, BatchWorldModel, BodySpec, BroadcastField, BvhNodeAsset, DivergenceGuard,
    FieldMeta, GeomSpec, HeightFieldAsset, JointSpec, MeshAsset, ModelField, ModelOverrideTable,
    NUM_BATCH_STATE_BITS, OctreeNodeAsset, SetConstGroup, SetConstGroupMask, SetConstReceipt,
    WorldFailure, WorldScalars, WorldStatus, f64_slice_bits_eq, free_qvel_from_mbd,
    free_qvel_to_mbd,
};
pub use rng::{BATCH_RNG_KERNEL_ID, WorldRngStream, philox4x32_10};

use dynamics::{
    compute_set_const_groups_for_world, forward_to_stage, full_step, fwd_position,
    fwd_velocity_with_contacts, step2,
};

/// Default maximum worker thread count permitted under repository RULE 1.1.
pub const DEFAULT_MAX_THREADS_CAP: usize = 8;

/// Explicit admission capability authorizing a worker thread count above
/// [`DEFAULT_MAX_THREADS_CAP`] (RULE 1.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElevatedThreadBudget {
    max_threads: usize,
    approval_reason: String,
}

impl ElevatedThreadBudget {
    /// Admit a thread ceiling above [`DEFAULT_MAX_THREADS_CAP`] with an explicit
    /// non-empty approval reason string for audit provenance.
    pub fn admit(
        max_threads: usize,
        approval_reason: impl Into<String>,
    ) -> Result<Self, BatchError> {
        let reason = approval_reason.into();
        if max_threads == 0 {
            return Err(BatchError::InvalidElevatedBudget(
                "max_threads must be >= 1".to_owned(),
            ));
        }
        if reason.trim().is_empty() {
            return Err(BatchError::InvalidElevatedBudget(
                "approval_reason must be non-empty".to_owned(),
            ));
        }
        Ok(Self {
            max_threads,
            approval_reason: reason,
        })
    }

    /// Admitted maximum thread count.
    #[must_use]
    pub const fn max_threads(&self) -> usize {
        self.max_threads
    }

    /// Recorded owner approval rationale.
    #[must_use]
    pub fn approval_reason(&self) -> &str {
        &self.approval_reason
    }
}

/// Configuration for the optional persistent-mode cross-world burst contact pool
/// (mirroring MJWarp's `naconmax` pattern with deterministic ascending-world
/// prefix commit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalContactPoolConfig {
    /// Maximum total simultaneous active contacts committed across all selected worlds.
    pub max_total_contacts: usize,
    /// Hard maximum active contacts permitted for any single world on one substep.
    pub per_world_cap: usize,
}

/// Fixed-capacity cross-world burst contact pool owned by a persistent [`BatchRunner`].
///
/// Populated in strictly ascending `world_id` order during the deterministic
/// prefix-commit barrier so slot assignments and `ContactBudgetExceeded`
/// quarantines are bit-identical across every thread count.
#[derive(Debug, Clone)]
pub struct GlobalContactPool {
    config: GlobalContactPoolConfig,
    contacts: Vec<ContactPoint>,
    world_ranges: Vec<Range<usize>>,
    last_used: usize,
    peak_used: usize,
    overflow_events: u64,
}

impl GlobalContactPool {
    /// Pre-allocate a fixed-cap pool for `nsim` worlds.
    pub fn new(config: GlobalContactPoolConfig, nsim: usize) -> Result<Self, BatchError> {
        if config.max_total_contacts == 0 || config.per_world_cap == 0 {
            return Err(BatchError::InvalidContactPoolConfig {
                max_total_contacts: config.max_total_contacts,
                per_world_cap: config.per_world_cap,
            });
        }
        Ok(Self {
            config,
            contacts: Vec::with_capacity(config.max_total_contacts),
            world_ranges: vec![0..0; nsim],
            last_used: 0,
            peak_used: 0,
            overflow_events: 0,
        })
    }

    /// Maximum total simultaneous contact slots (`naconmax`).
    #[must_use]
    pub const fn max_total_contacts(&self) -> usize {
        self.config.max_total_contacts
    }

    /// Per-world single-step contact cap.
    #[must_use]
    pub const fn per_world_cap(&self) -> usize {
        self.config.per_world_cap
    }

    /// Total contacts committed on the most recent substep.
    #[must_use]
    pub const fn last_used(&self) -> usize {
        self.last_used
    }

    /// High-water mark of committed contacts across the runner's lifetime.
    #[must_use]
    pub const fn peak_used(&self) -> usize {
        self.peak_used
    }

    /// Total world-substep global contact budget overflow quarantines observed.
    #[must_use]
    pub const fn overflow_events(&self) -> u64 {
        self.overflow_events
    }

    /// Committed flat contact slice from the most recent substep.
    #[must_use]
    pub fn contacts(&self) -> &[ContactPoint] {
        &self.contacts
    }

    /// Committed slot range within [`Self::contacts`] for `world_id`.
    #[must_use]
    pub fn world_range(&self, world_id: usize) -> Range<usize> {
        self.world_ranges.get(world_id).cloned().unwrap_or(0..0)
    }
}

/// Configuration for [`BatchRunner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchConfig {
    /// Requested number of execution threads (must be `>= 1`).
    pub n_threads: usize,
    /// `false`: allocate only `effective_threads` worker scratch `BatchWorldData`s.
    /// `true`: allocate `nsim` persistent `BatchWorldData`s (first-touch on worker
    /// slices) plus `effective_threads` scratch `BatchWorldData`s for `set_const`.
    pub persistent: bool,
    /// Upper thread cap enforced when `elevated_budget` is `None` (default: `8`).
    pub max_threads_cap: usize,
    /// Optional explicit admission authorizing `n_threads > DEFAULT_MAX_THREADS_CAP`.
    pub elevated_budget: Option<ElevatedThreadBudget>,
    /// Execution determinism mode stamped into `fs_exec::Cx`.
    pub exec_mode: ExecMode,
    /// Logical run identifier seeding per-world Philox 4x32-10 RNG streams.
    pub run_id: RunId,
    /// Optional cross-world burst contact pool (requires `persistent = true`).
    pub global_contact_pool: Option<GlobalContactPoolConfig>,
    /// Optional per-thread slice weights forwarded to `fs_exec::weighted_ranges`.
    pub thread_weights: Vec<u32>,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            n_threads: 1,
            persistent: false,
            max_threads_cap: DEFAULT_MAX_THREADS_CAP,
            elevated_budget: None,
            exec_mode: ExecMode::Deterministic,
            run_id: RunId(0),
            global_contact_pool: None,
            thread_weights: Vec::new(),
        }
    }
}

impl BatchConfig {
    /// Effective fail-closed thread ceiling (enforces RULE 1.1 `<= 8` unless
    /// `elevated_budget` is supplied).
    #[must_use]
    pub fn effective_cap(&self) -> usize {
        match &self.elevated_budget {
            Some(budget) => budget.max_threads(),
            None => self.max_threads_cap.min(DEFAULT_MAX_THREADS_CAP),
        }
    }

    /// Validate thread count, RULE 1.1 cap, and contact pool compatibility.
    pub fn validate(&self) -> Result<(), BatchError> {
        if self.n_threads == 0 {
            return Err(BatchError::ZeroThreads);
        }
        if self.max_threads_cap == 0 {
            return Err(BatchError::InvalidThreadCap { cap: 0 });
        }
        let cap = self.effective_cap();
        if self.n_threads > cap {
            return Err(BatchError::ThreadCapExceeded {
                requested: self.n_threads,
                cap,
            });
        }
        if let Some(pool_cfg) = self.global_contact_pool {
            if !self.persistent {
                return Err(BatchError::GlobalContactPoolRequiresPersistent);
            }
            if pool_cfg.max_total_contacts == 0 || pool_cfg.per_world_cap == 0 {
                return Err(BatchError::InvalidContactPoolConfig {
                    max_total_contacts: pool_cfg.max_total_contacts,
                    per_world_cap: pool_cfg.per_world_cap,
                });
            }
        }
        Ok(())
    }
}

/// Keyframe selection mode for [`BatchRunner::reset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResetKey<'a> {
    /// Reset every selected world to its model's default `qpos0` configuration.
    Default,
    /// Reset every selected world to keyframe index `idx`.
    Index(usize),
    /// Reset every selected world to the keyframe matching `name`.
    Name(&'a str),
    /// Reset each selected call position `j` to `keys[j]` (`None` = default `qpos0`).
    PerSelected(&'a [Option<usize>]),
}

/// Per-substep control trajectory passed to [`BatchRunner::rollout`].
#[derive(Debug, Clone, Copy)]
pub enum BatchRolloutControls<'a> {
    /// Keep each world's current user inputs (`ctrl`, `qfrc_applied`, `xfrc_applied`).
    None,
    /// Flat row-major `(n_selected, n_steps, width)` control buffer for homogeneous batches.
    Homogeneous {
        /// Subset of [`BatchStateMask::USER`] written before each substep.
        mask: BatchStateMask,
        /// Flat row-major buffer of length `n_selected * n_steps * width`.
        values: &'a [f64],
    },
    /// Per-selected-world control matrices `(n_steps, width_i)` supporting heterogeneous batches.
    PerWorld {
        /// Subset of [`BatchStateMask::USER`] written before each substep.
        mask: BatchStateMask,
        /// One flat `(n_steps * width_i)` vector per selected world.
        rows: &'a [Vec<f64>],
    },
}

/// Output channel recorded on every substep of [`BatchRunner::rollout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BatchRecordSpec {
    /// Canonical packed state subset selected by [`BatchStateMask`].
    State(BatchStateMask),
    /// Generalized accelerations `qacc` (`nv` scalars).
    Qacc,
    /// World-frame body origins `xpos` (`3 * nbody` scalars).
    Xpos,
    /// Energies `[energy_pos, energy_vel]` (`2` scalars).
    Energy,
    /// Active contact count `[ncon as f64]` (`1` scalar).
    ContactCount,
    /// Per-tree circular-list sleep words (`ntree` scalars).
    SleepWords,
    /// Generalized actuator forces `qfrc_actuator` (`nv` scalars).
    QfrcActuator,
}

impl BatchRecordSpec {
    /// Scalar width of this recorder for one substep of `model`.
    #[must_use]
    pub const fn width_for(self, model: &BatchWorldModel) -> usize {
        match self {
            Self::State(mask) => model.layout.state_size(mask),
            Self::Qacc | Self::QfrcActuator => model.nv,
            Self::Xpos => 3 * model.nbody,
            Self::Energy => 2,
            Self::ContactCount => 1,
            Self::SleepWords => model.ntree,
        }
    }
}

/// Contiguous recorded trajectory buffer emitted by [`BatchRunner::rollout`].
///
/// For homogeneous batches, layout is exact `(n_selected, n_steps, width)` row-major.
/// For heterogeneous batches, each selected world `j` packs `n_steps * width_j`
/// contiguous scalars starting at `world_offsets[j]`.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchRecordBuffer {
    spec: BatchRecordSpec,
    n_selected: usize,
    n_steps: usize,
    world_offsets: Vec<usize>,
    world_widths: Vec<usize>,
    data: Vec<f64>,
}

impl BatchRecordBuffer {
    fn allocate(spec: BatchRecordSpec, models: &[&BatchWorldModel], n_steps: usize) -> Self {
        let n_selected = models.len();
        let mut world_offsets = Vec::with_capacity(n_selected);
        let mut world_widths = Vec::with_capacity(n_selected);
        let mut total = 0usize;
        for m in models {
            let w = spec.width_for(m);
            world_offsets.push(total);
            world_widths.push(w);
            total += w * n_steps;
        }
        Self {
            spec,
            n_selected,
            n_steps,
            world_offsets,
            world_widths,
            data: vec![0.0; total],
        }
    }

    /// Recorder specification that produced this buffer.
    #[must_use]
    pub const fn spec(&self) -> BatchRecordSpec {
        self.spec
    }

    /// Number of selected worlds recorded.
    #[must_use]
    pub const fn n_selected(&self) -> usize {
        self.n_selected
    }

    /// Number of substeps recorded per selected world.
    #[must_use]
    pub const fn n_steps(&self) -> usize {
        self.n_steps
    }

    /// Total flat scalar count stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` when zero scalars are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Flat underlying buffer (useful for exact bitwise comparisons across thread counts).
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Per-step scalar width for selected call position `call_pos`.
    #[must_use]
    pub fn world_width(&self, call_pos: usize) -> usize {
        self.world_widths[call_pos]
    }

    /// Slice recorded for selected call position `call_pos` at substep `step` (`0..n_steps`).
    #[must_use]
    pub fn world_step_slice(&self, call_pos: usize, step: usize) -> &[f64] {
        let w = self.world_widths[call_pos];
        let start = self.world_offsets[call_pos] + step * w;
        &self.data[start..start + w]
    }
}

/// Deterministic evaluation counters aggregated across a batch call or runner lifetime.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchCounters {
    /// Completed `Position` stage evaluations.
    pub pos_evals: u64,
    /// Completed `Velocity` stage evaluations.
    pub vel_evals: u64,
    /// Completed `step1` (`Position + Velocity`) evaluations.
    pub pos_vel_evals: u64,
    /// Completed `Acceleration` stage evaluations.
    pub acc_evals: u64,
    /// Substeps that continued from cached `Position + Velocity` via `step2`.
    pub step2_continuations: u64,
    /// Tree-substeps skipped due to circular-list sleeping.
    pub sleep_skipped_trees: u64,
    /// Total integrated substeps completed.
    pub steps_completed: u64,
}

impl BatchCounters {
    fn from_data(d: &BatchWorldData) -> Self {
        Self {
            pos_evals: d.pos_evals,
            vel_evals: d.vel_evals,
            pos_vel_evals: d.pos_vel_evals,
            acc_evals: d.acc_evals,
            step2_continuations: d.step2_continuations,
            sleep_skipped_trees: d.sleep_skipped_trees,
            steps_completed: d.steps_completed,
        }
    }

    fn delta_since(now: Self, before: Self) -> Self {
        Self {
            pos_evals: now.pos_evals.saturating_sub(before.pos_evals),
            vel_evals: now.vel_evals.saturating_sub(before.vel_evals),
            pos_vel_evals: now.pos_vel_evals.saturating_sub(before.pos_vel_evals),
            acc_evals: now.acc_evals.saturating_sub(before.acc_evals),
            step2_continuations: now
                .step2_continuations
                .saturating_sub(before.step2_continuations),
            sleep_skipped_trees: now
                .sleep_skipped_trees
                .saturating_sub(before.sleep_skipped_trees),
            steps_completed: now.steps_completed.saturating_sub(before.steps_completed),
        }
    }

    fn add_assign(&mut self, rhs: Self) {
        self.pos_evals += rhs.pos_evals;
        self.vel_evals += rhs.vel_evals;
        self.pos_vel_evals += rhs.pos_vel_evals;
        self.acc_evals += rhs.acc_evals;
        self.step2_continuations += rhs.step2_continuations;
        self.sleep_skipped_trees += rhs.sleep_skipped_trees;
        self.steps_completed += rhs.steps_completed;
    }
}

/// Summary receipt returned by `step`, `forward`, `reset`, and `apply`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchStepReceipt {
    /// Number of selected worlds targeted by the call.
    pub selected_worlds: usize,
    /// Number of selected worlds finishing with [`WorldStatus::Healthy`].
    pub healthy_worlds: usize,
    /// Number of selected worlds finishing with [`WorldStatus::Failed`].
    pub failed_worlds: usize,
    /// Number of selected worlds finishing with [`WorldStatus::Cancelled`].
    pub cancelled_worlds: usize,
    /// Exact count of complete atomic substeps committed for each selected call position `j`.
    pub completed_steps: Vec<usize>,
    /// Evaluation counters incurred during this call.
    pub counters: BatchCounters,
    /// Global burst contact pool slots used on the final substep (`0` if disabled).
    pub global_contacts_used: usize,
    /// Global burst contact pool peak slots used so far (`0` if disabled).
    pub global_contacts_peak: usize,
}

/// Output returned by [`BatchRunner::rollout`] and [`BatchRunner::rollout_with_cx`].
#[derive(Debug, Clone, PartialEq)]
pub struct BatchRolloutOutput {
    /// Per-call completion receipt (quarantines, cancellations, counters).
    pub receipt: BatchStepReceipt,
    /// Recorded trajectory buffers in the same order as `recorders`.
    pub records: Vec<BatchRecordBuffer>,
}

type SetConstWorkerUpdates = Vec<(usize, WorldScalars, Vec<(ModelField, Vec<f64>)>)>;

#[inline]
fn take_prefix_mut<'a, T>(slot: &mut &'a mut [T], len: usize) -> &'a mut [T] {
    let whole = core::mem::take(slot);
    let (head, tail) = whole.split_at_mut(len);
    *slot = tail;
    head
}

#[inline]
fn run_once<R>(f: impl FnOnce() -> R) -> R {
    f()
}

/// Disjoint call-position and world-index interval assigned to one worker thread.
#[derive(Debug, Clone, Copy)]
struct WorkerBounds {
    call_start: usize,
    call_end: usize,
    world_base: usize,
    world_end: usize,
}

/// Native multi-world deterministic CPU simulation runner (`D2` determinism).
pub struct BatchRunner {
    nsim: usize,
    effective_threads: usize,
    config: BatchConfig,
    /// Shared template model for homogeneous batches (`None` for heterogeneous batches).
    template: Option<Arc<BatchWorldModel>>,
    /// Per-world immutable model references (`len == nsim`).
    models: Vec<Arc<BatchWorldModel>>,
    /// Modulo-broadcast override table (homogeneous mode only).
    overrides: Option<ModelOverrideTable>,
    /// Per-thread shallow-copy models sharing `Arc<[T]>` assets (homogeneous mode once expanded).
    worker_models: Vec<BatchWorldModel>,
    /// Contiguous packed [`BatchStateMask::INTEGRATION`] rows across all `nsim` worlds.
    state_buf: Vec<f64>,
    /// Starting scalar offset of each world's state row inside `state_buf` (`nsim`).
    row_offsets: Vec<usize>,
    /// Scalar length of each world's state row (`nsim`).
    row_lens: Vec<usize>,
    /// Per-world status from the most recent call (`nsim`).
    statuses: Vec<WorldStatus>,
    /// Persistent per-world `BatchWorldData` (`nsim` when `persistent`, empty otherwise).
    persistent_data: Vec<BatchWorldData>,
    /// Per-world flag tracking whether `persistent_data[i]` holds valid cached `Position + Velocity`.
    current: Vec<bool>,
    /// Per-thread scratch `BatchWorldData` (`effective_threads` in BOTH modes).
    scratch_data: Vec<BatchWorldData>,
    /// Optional shared fixed-cap burst contact pool (persistent mode only).
    global_pool: Option<GlobalContactPool>,
    /// Arena pool for building per-worker `fs_exec::Cx` handles.
    arena_pool: ArenaPool,
    /// Cumulative instrumentation counters across all calls.
    total_counters: BatchCounters,
}

impl BatchRunner {
    /// Construct a homogeneous batch of `nsim` worlds sharing `model` (and its
    /// `Arc<[T]>` heavy assets) with zero per-world override duplication until expanded.
    pub fn new(
        model: Arc<BatchWorldModel>,
        nsim: usize,
        config: BatchConfig,
    ) -> Result<Self, BatchError> {
        if nsim == 0 {
            return Err(BatchError::ZeroWorlds);
        }
        config.validate()?;
        let models = vec![Arc::clone(&model); nsim];
        Self::build(Some(model), models, config)
    }

    /// Construct a heterogeneous (`Mixed-3` or arbitrary multi-topology) batch
    /// where world `i` simulates `models[i]`.
    pub fn with_heterogeneous_models(
        models: Vec<Arc<BatchWorldModel>>,
        config: BatchConfig,
    ) -> Result<Self, BatchError> {
        if models.is_empty() {
            return Err(BatchError::ZeroWorlds);
        }
        config.validate()?;
        Self::build(None, models, config)
    }

    #[allow(clippy::too_many_lines)]
    fn build(
        template: Option<Arc<BatchWorldModel>>,
        models: Vec<Arc<BatchWorldModel>>,
        config: BatchConfig,
    ) -> Result<Self, BatchError> {
        let nsim = models.len();
        let effective_threads = config.n_threads.min(nsim).max(1);
        let persistent = config.persistent;

        let mut max_dims = MaxBatchDims::default();
        let mut row_offsets = Vec::with_capacity(nsim);
        let mut row_lens = Vec::with_capacity(nsim);
        let mut total_state = 0usize;
        for m in &models {
            max_dims = max_dims.include(m);
            let len = m.layout.integration_size();
            row_offsets.push(total_state);
            row_lens.push(len);
            total_state += len;
        }

        let global_pool = match config.global_contact_pool {
            Some(pool_cfg) => Some(GlobalContactPool::new(pool_cfg, nsim)?),
            None => None,
        };

        let weights = normalized_weights(&config.thread_weights, effective_threads);

        // First-touch allocation on owning worker slices (matches `mjBatch_::MakeData`).
        let persistent_data = if persistent {
            let ranges = weighted_ranges(nsim as u64, &weights);
            let mut slots: Vec<Option<BatchWorldData>> = (0..nsim).map(|_| None).collect();
            if effective_threads == 1 {
                for (i, slot) in slots.iter_mut().enumerate() {
                    *slot = Some(BatchWorldData::new(&models[i]));
                }
            } else {
                let models_ref = &models;
                std::thread::scope(|scope| {
                    let mut rem = slots.as_mut_slice();
                    let mut tasks: Vec<(usize, &mut [Option<BatchWorldData>])> =
                        Vec::with_capacity(effective_threads);
                    for r in &ranges {
                        let start = r.start as usize;
                        let len = (r.end as usize) - start;
                        let head = take_prefix_mut(&mut rem, len);
                        tasks.push((start, head));
                    }
                    let last = tasks.pop();
                    for (start, slice) in tasks {
                        scope.spawn(move || {
                            for (offset, slot) in slice.iter_mut().enumerate() {
                                *slot = Some(BatchWorldData::new(&models_ref[start + offset]));
                            }
                        });
                    }
                    if let Some((start, slice)) = last {
                        for (offset, slot) in slice.iter_mut().enumerate() {
                            *slot = Some(BatchWorldData::new(&models_ref[start + offset]));
                        }
                    }
                });
            }
            slots
                .into_iter()
                .map(|opt| opt.expect("every persistent slot initialized"))
                .collect()
        } else {
            Vec::new()
        };

        let scratch_data = {
            let mut slots: Vec<Option<BatchWorldData>> =
                (0..effective_threads).map(|_| None).collect();
            if effective_threads == 1 {
                slots[0] = Some(BatchWorldData::with_max_capacity(max_dims));
            } else {
                std::thread::scope(|scope| {
                    let mut rem = slots.as_mut_slice();
                    let mut tasks: Vec<&mut [Option<BatchWorldData>]> =
                        Vec::with_capacity(effective_threads);
                    for _ in 0..effective_threads {
                        let head = take_prefix_mut(&mut rem, 1);
                        tasks.push(head);
                    }
                    let last = tasks.pop();
                    for slice in tasks {
                        scope.spawn(move || {
                            slice[0] = Some(BatchWorldData::with_max_capacity(max_dims));
                        });
                    }
                    if let Some(slice) = last {
                        slice[0] = Some(BatchWorldData::with_max_capacity(max_dims));
                    }
                });
            }
            slots
                .into_iter()
                .map(|opt| opt.expect("every scratch slot initialized"))
                .collect()
        };

        // Initialize canonical `INTEGRATION` state rows from each world's default reset.
        let mut state_buf = vec![0.0; total_state];
        if persistent {
            for i in 0..nsim {
                let off = row_offsets[i];
                let len = row_lens[i];
                persistent_data[i]
                    .pack_state(BatchStateMask::INTEGRATION, &mut state_buf[off..off + len]);
            }
        } else {
            let mut init_scratch = BatchWorldData::with_max_capacity(max_dims);
            for i in 0..nsim {
                init_scratch.reset_default(&models[i]);
                let off = row_offsets[i];
                let len = row_lens[i];
                init_scratch
                    .pack_state(BatchStateMask::INTEGRATION, &mut state_buf[off..off + len]);
            }
        }

        let overrides = template
            .as_ref()
            .map(|tpl| ModelOverrideTable::from_template(tpl, nsim, persistent));

        let current = if persistent {
            vec![false; nsim]
        } else {
            Vec::new()
        };

        Ok(Self {
            nsim,
            effective_threads,
            config,
            template,
            models,
            overrides,
            worker_models: Vec::new(),
            state_buf,
            row_offsets,
            row_lens,
            statuses: vec![WorldStatus::Healthy; nsim],
            persistent_data,
            current,
            scratch_data,
            global_pool,
            arena_pool: ArenaPool::new(ArenaConfig::default()),
            total_counters: BatchCounters::default(),
        })
    }

    // --- Introspection & memory accounting ---

    /// Number of worlds in this batch (`nsim >= 1`).
    #[must_use]
    pub const fn nsim(&self) -> usize {
        self.nsim
    }

    /// Effective number of execution threads (`min(config.n_threads, nsim)`).
    #[must_use]
    pub const fn n_threads(&self) -> usize {
        self.effective_threads
    }

    /// Whether this batch uses persistent per-world `BatchWorldData` allocation.
    #[must_use]
    pub const fn is_persistent(&self) -> bool {
        self.config.persistent
    }

    /// Whether this batch was constructed with heterogeneous per-world models.
    #[must_use]
    pub const fn is_heterogeneous(&self) -> bool {
        self.template.is_none()
    }

    /// Active [`BatchConfig`].
    #[must_use]
    pub const fn config(&self) -> &BatchConfig {
        &self.config
    }

    /// Number of allocated persistent per-world `BatchWorldData` structs (`0` or `nsim`).
    #[must_use]
    pub fn persistent_data_count(&self) -> usize {
        self.persistent_data.len()
    }

    /// Number of allocated per-worker scratch `BatchWorldData` structs (`effective_threads`).
    #[must_use]
    pub fn scratch_data_count(&self) -> usize {
        self.scratch_data.len()
    }

    /// Total allocated `BatchWorldData` structs (`effective_threads` in non-persistent
    /// mode; `nsim + effective_threads` in persistent mode).
    #[must_use]
    pub fn total_allocated_data_count(&self) -> usize {
        self.persistent_data.len() + self.scratch_data.len()
    }

    /// Approximate total heap bytes reserved across all `BatchWorldData` allocations.
    #[must_use]
    pub fn allocated_data_bytes_estimate(&self) -> usize {
        let p_bytes: usize = self
            .persistent_data
            .iter()
            .map(BatchWorldData::allocated_bytes_estimate)
            .sum();
        let s_bytes: usize = self
            .scratch_data
            .iter()
            .map(BatchWorldData::allocated_bytes_estimate)
            .sum();
        p_bytes + s_bytes
    }

    /// Common [`BatchStateMask::INTEGRATION`] row length for homogeneous batches.
    #[must_use]
    pub fn nstate(&self) -> Option<usize> {
        self.template
            .as_ref()
            .map(|tpl| tpl.layout.integration_size())
    }

    /// Packed [`BatchStateMask::INTEGRATION`] row length for world `world`.
    pub fn world_nstate(&self, world: usize) -> Result<usize, BatchError> {
        self.check_world(world)?;
        Ok(self.row_lens[world])
    }

    /// Template model for homogeneous batches (`None` for heterogeneous batches).
    #[must_use]
    pub const fn template_model(&self) -> Option<&Arc<BatchWorldModel>> {
        self.template.as_ref()
    }

    /// Underlying `Arc<BatchWorldModel>` for world `world`.
    pub fn world_model_arc(&self, world: usize) -> Result<&Arc<BatchWorldModel>, BatchError> {
        self.check_world(world)?;
        Ok(&self.models[world])
    }

    /// Materialize a shallow copy of world `world`'s effective model including
    /// all expanded domain-randomization overrides and derived constants while
    /// sharing the exact same `Arc<[T]>` heavy assets (`meshes`, `hfields`,
    /// `bvhs`, `octrees`).
    pub fn get_world_model(&self, world: usize) -> Result<BatchWorldModel, BatchError> {
        self.check_world(world)?;
        let mut copy = (*self.models[world]).clone();
        if let Some(ov) = &self.overrides {
            ov.apply_to_model(world, &mut copy, false);
        }
        Ok(copy)
    }

    /// Returns `true` when every allocated per-worker shallow-copy model shares
    /// exact `Arc::ptr_eq` identity on all heavy asset slices with the template.
    #[must_use]
    pub fn worker_models_share_assets(&self) -> bool {
        let Some(tpl) = &self.template else {
            return true;
        };
        self.worker_models
            .iter()
            .all(|wm| wm.assets.shares_all_arcs_with(&tpl.assets))
    }

    /// Deterministic Philox 4x32-10 RNG stream keyed by `(config.run_id, world, episode_id)`.
    pub fn world_rng(&self, world: usize, episode_id: u64) -> Result<WorldRngStream, BatchError> {
        self.check_world(world)?;
        Ok(WorldRngStream::new(
            self.config.run_id,
            world as u64,
            episode_id,
        ))
    }

    /// Cumulative evaluation counters across all calls on this runner.
    #[must_use]
    pub const fn counters(&self) -> BatchCounters {
        self.total_counters
    }

    /// Reset cumulative runner instrumentation counters to zero.
    pub fn reset_counters(&mut self) {
        self.total_counters = BatchCounters::default();
    }

    /// Per-world status slice (`len == nsim`).
    #[must_use]
    pub fn statuses(&self) -> &[WorldStatus] {
        &self.statuses
    }

    /// Status of world `world` from its most recent call.
    pub fn status(&self, world: usize) -> Result<&WorldStatus, BatchError> {
        self.check_world(world)?;
        Ok(&self.statuses[world])
    }

    /// Inspect the optional global burst contact pool (persistent mode only).
    #[must_use]
    pub const fn global_contact_pool(&self) -> Option<&GlobalContactPool> {
        self.global_pool.as_ref()
    }

    /// Inspect persistent `BatchWorldData` for world `world` (`None` in non-persistent mode).
    pub fn persistent_world_data(
        &self,
        world: usize,
    ) -> Result<Option<&BatchWorldData>, BatchError> {
        self.check_world(world)?;
        Ok(self.persistent_data.get(world))
    }

    // --- State row accessors ---

    /// Full contiguous packed state buffer across all `nsim` worlds.
    #[must_use]
    pub fn state_flat(&self) -> &[f64] {
        &self.state_buf
    }

    /// Mutable full contiguous packed state buffer across all `nsim` worlds.
    pub fn state_flat_mut(&mut self) -> &mut [f64] {
        &mut self.state_buf
    }

    /// Packed [`BatchStateMask::INTEGRATION`] row for `world`.
    pub fn world_state(&self, world: usize) -> Result<&[f64], BatchError> {
        self.check_world(world)?;
        let off = self.row_offsets[world];
        Ok(&self.state_buf[off..off + self.row_lens[world]])
    }

    /// Mutable packed [`BatchStateMask::INTEGRATION`] row for `world`.
    pub fn world_state_mut(&mut self, world: usize) -> Result<&mut [f64], BatchError> {
        self.check_world(world)?;
        let off = self.row_offsets[world];
        let len = self.row_lens[world];
        Ok(&mut self.state_buf[off..off + len])
    }

    /// Read a single canonical state component of `world`.
    pub fn world_state_component(
        &self,
        world: usize,
        bit: BatchStateMask,
    ) -> Result<&[f64], BatchError> {
        self.check_world(world)?;
        let (rel, len) = self.models[world].layout.component_range(bit)?;
        let base = self.row_offsets[world] + rel;
        Ok(&self.state_buf[base..base + len])
    }

    /// Mutably borrow a single canonical state component of `world`.
    pub fn world_state_component_mut(
        &mut self,
        world: usize,
        bit: BatchStateMask,
    ) -> Result<&mut [f64], BatchError> {
        self.check_world(world)?;
        let (rel, len) = self.models[world].layout.component_range(bit)?;
        let base = self.row_offsets[world] + rel;
        Ok(&mut self.state_buf[base..base + len])
    }

    /// Simulation clock `time` of `world`, in s.
    pub fn world_time(&self, world: usize) -> Result<f64, BatchError> {
        Ok(self.world_state_component(world, BatchStateMask::TIME)?[0])
    }

    /// Read `qpos` slice of `world`.
    pub fn world_qpos(&self, world: usize) -> Result<&[f64], BatchError> {
        self.world_state_component(world, BatchStateMask::QPOS)
    }

    /// Mutably borrow `qpos` slice of `world`.
    pub fn world_qpos_mut(&mut self, world: usize) -> Result<&mut [f64], BatchError> {
        self.world_state_component_mut(world, BatchStateMask::QPOS)
    }

    /// Read `qvel` slice of `world`.
    pub fn world_qvel(&self, world: usize) -> Result<&[f64], BatchError> {
        self.world_state_component(world, BatchStateMask::QVEL)
    }

    /// Mutably borrow `qvel` slice of `world`.
    pub fn world_qvel_mut(&mut self, world: usize) -> Result<&mut [f64], BatchError> {
        self.world_state_component_mut(world, BatchStateMask::QVEL)
    }

    /// Read `ctrl` slice of `world`.
    pub fn world_ctrl(&self, world: usize) -> Result<&[f64], BatchError> {
        self.world_state_component(world, BatchStateMask::CTRL)
    }

    /// Mutably borrow `ctrl` slice of `world`.
    pub fn world_ctrl_mut(&mut self, world: usize) -> Result<&mut [f64], BatchError> {
        self.world_state_component_mut(world, BatchStateMask::CTRL)
    }

    /// Mutably borrow `qfrc_applied` slice of `world`.
    pub fn world_qfrc_applied_mut(&mut self, world: usize) -> Result<&mut [f64], BatchError> {
        self.world_state_component_mut(world, BatchStateMask::QFRC_APPLIED)
    }

    /// Mutably borrow `xfrc_applied` slice of `world`.
    pub fn world_xfrc_applied_mut(&mut self, world: usize) -> Result<&mut [f64], BatchError> {
        self.world_state_component_mut(world, BatchStateMask::XFRC_APPLIED)
    }

    /// Read `sleep` slice (`tree_asleep` words) of `world`.
    pub fn world_sleep(&self, world: usize) -> Result<&[f64], BatchError> {
        self.world_state_component(world, BatchStateMask::SLEEP)
    }

    // --- Domain randomization & modulo broadcast ---

    /// Borrow the [`BroadcastField`] for `field` (unrandomized fields have `len() == 1`).
    pub fn field(&self, field: ModelField) -> Result<&BroadcastField<f64>, BatchError> {
        let ov = self
            .overrides
            .as_ref()
            .ok_or(BatchError::HeterogeneousUnsupported("field"))?;
        Ok(ov.field(field))
    }

    /// Returns `true` when `field` has been expanded for per-world or periodic overrides.
    pub fn is_field_expanded(&self, field: ModelField) -> Result<bool, BatchError> {
        Ok(self.field(field)?.is_expanded())
    }

    /// Expand `field` to `nsim` independent rows (seeded from template / current
    /// modulo values) and return mutable access for domain randomization.
    ///
    /// Lazily allocates one shallow-copy model per worker thread whose heavy
    /// `Arc<[T]>` assets (`meshes`, `hfields`, `bvhs`, `octrees`) remain shared
    /// with the template (`Arc::ptr_eq`).
    pub fn expand_field(
        &mut self,
        field: ModelField,
    ) -> Result<&mut BroadcastField<f64>, BatchError> {
        if self.template.is_none() {
            return Err(BatchError::HeterogeneousUnsupported("expand_field"));
        }
        self.ensure_worker_models();
        let nsim = self.nsim;
        let persistent = self.config.persistent;
        let ov = self
            .overrides
            .as_mut()
            .expect("homogeneous runner has overrides");
        ov.expand(field, nsim, false, persistent);
        Ok(ov.field_mut(field))
    }

    /// Configure `field` with a periodic MJWarp-style modulo-broadcast table
    /// (`world_id % batch_len`, e.g. `batch_len = 2` for alternating values).
    pub fn set_periodic_field(
        &mut self,
        field: ModelField,
        batch_len: usize,
        values: Vec<f64>,
    ) -> Result<(), BatchError> {
        if self.template.is_none() {
            return Err(BatchError::HeterogeneousUnsupported("set_periodic_field"));
        }
        self.ensure_worker_models();
        let nsim = self.nsim;
        let persistent = self.config.persistent;
        let ov = self
            .overrides
            .as_mut()
            .expect("homogeneous runner has overrides");
        ov.set_periodic(field, batch_len, values, nsim, persistent)
    }

    fn ensure_worker_models(&mut self) {
        if self.worker_models.is_empty() {
            if let Some(tpl) = &self.template {
                self.worker_models = (0..self.effective_threads)
                    .map(|_| (**tpl).clone())
                    .collect();
            }
        }
    }

    /// Run the declarative `set_const` auto-DR fixpoint loop on `ids` (`None` = all worlds).
    ///
    /// Executes only the transitive closure of dirty [`SetConstGroup`]s, compares
    /// outputs against template via `to_bits()`, and auto-expands every newly
    /// mutated derived field until no further unexpanded output changes.
    pub fn set_const(&mut self, ids: Option<&[usize]>) -> Result<SetConstReceipt, BatchError> {
        let gate = CancelGate::new_clock_free();
        let pool = self.arena_pool.clone();
        let mode = self.config.exec_mode;
        let key = StreamKey {
            seed: self.config.run_id.0,
            kernel_id: BATCH_RNG_KERNEL_ID,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, mode);
            self.set_const_with_cx(ids, &cx)
        })
    }

    /// Cancellation-aware [`Self::set_const`] polling `cx.checkpoint()` between worlds.
    #[allow(clippy::too_many_lines)]
    pub fn set_const_with_cx(
        &mut self,
        ids: Option<&[usize]>,
        cx: &Cx<'_>,
    ) -> Result<SetConstReceipt, BatchError> {
        let n_sel = self.validate_ids(ids)?;
        let Some(tpl) = self.template.clone() else {
            return Err(BatchError::HeterogeneousUnsupported("set_const"));
        };
        let (groups_run, input_fields) = self
            .overrides
            .as_ref()
            .expect("homogeneous overrides")
            .dirty_set_const_groups();

        if groups_run.is_empty() || n_sel == 0 {
            let ov = self.overrides.as_mut().expect("homogeneous overrides");
            for j in 0..n_sel {
                let w = sel_world(ids, j);
                self.statuses[w] = WorldStatus::Healthy;
                for f in ModelField::DERIVED_OUTPUTS {
                    if ov.field(f).is_expanded() && !ov.is_set_const_input(f) {
                        if ov.field(f).len() != self.nsim {
                            ov.expand(f, self.nsim, true, self.config.persistent);
                        }
                        if let Ok(dst) = ov.field_mut(f).row_mut(w) {
                            dst.copy_from_slice(tpl.field_slice(f));
                        }
                    }
                }
                ov.scalars[w] = tpl.scalars;
            }
            let all_expanded_fields = ov.expanded_set();
            return Ok(SetConstReceipt {
                groups_run,
                iterations: 0,
                input_fields,
                newly_expanded_derived: BTreeSet::new(),
                all_expanded_fields,
                failed_worlds: 0,
                cancelled_worlds: 0,
            });
        }

        self.ensure_worker_models();
        let persistent = self.config.persistent;
        let gate = cx.cancel_gate();
        let budget = cx.budget();
        let mode = cx.mode();
        let run_seed = self.config.run_id.0;
        let arena_pool = self.arena_pool.clone();

        let mut newly_expanded_derived = BTreeSet::new();
        let mut iterations = 0usize;
        let max_fixpoint_rounds = ModelField::DERIVED_OUTPUTS.len() + 2;

        loop {
            iterations += 1;
            let p = self.effective_threads.min(n_sel).max(1);
            let weights = normalized_weights(&self.config.thread_weights, p);
            let bounds = compute_worker_bounds(ids, n_sel, self.nsim, &weights);

            let ov_ref = self.overrides.as_ref().expect("homogeneous overrides");
            let expanded_derived_now: Vec<ModelField> = ModelField::DERIVED_OUTPUTS
                .iter()
                .copied()
                .filter(|&f| ov_ref.field(f).is_expanded() && !ov_ref.is_set_const_input(f))
                .collect();
            let unexpanded_outputs: Vec<ModelField> = ModelField::DERIVED_OUTPUTS
                .iter()
                .copied()
                .filter(|&f| {
                    f.meta().writes.intersects(groups_run) && !ov_ref.field(f).is_expanded()
                })
                .collect();

            let mut round_results: Vec<(BTreeSet<ModelField>, SetConstWorkerUpdates)> =
                Vec::with_capacity(p);

            let tpl_ref = tpl.as_ref();
            let expanded_ref = &expanded_derived_now;
            let unexpanded_ref = &unexpanded_outputs;
            let statuses_slice = self.statuses.as_mut_slice();
            let current_slice = self.current.as_mut_slice();
            let scratch_slice = self.scratch_data.as_mut_slice();
            let wmodels_slice = self.worker_models.as_mut_slice();
            let pool_ref = &arena_pool;

            std::thread::scope(|scope| {
                let mut rem_st = statuses_slice;
                let mut rem_cur = current_slice;
                let mut rem_scr = scratch_slice;
                let mut rem_wm = wmodels_slice;
                let mut handles = Vec::with_capacity(p.saturating_sub(1));
                let mut inline_task = None;

                for (t, wb) in bounds.iter().copied().enumerate() {
                    let take_w = wb.world_end - wb.world_base;
                    let st_h = take_prefix_mut(&mut rem_st, take_w);
                    let cur_h = if persistent {
                        take_prefix_mut(&mut rem_cur, take_w)
                    } else {
                        &mut []
                    };
                    let scr_h = take_prefix_mut(&mut rem_scr, 1);
                    let wm_h = take_prefix_mut(&mut rem_wm, 1);

                    let work = move || {
                        let mut changed = BTreeSet::new();
                        let mut updates: SetConstWorkerUpdates =
                            Vec::with_capacity(wb.call_end - wb.call_start);
                        let scr = &mut scr_h[0];
                        let wm = &mut wm_h[0];
                        pool_ref.scope(|arena| {
                            let mut cancelled = false;
                            for j in wb.call_start..wb.call_end {
                                let w = sel_world(ids, j);
                                let local_w = w - wb.world_base;
                                if cancelled {
                                    st_h[local_w] = WorldStatus::Cancelled;
                                    continue;
                                }
                                let key = StreamKey {
                                    seed: run_seed,
                                    kernel_id: BATCH_RNG_KERNEL_ID,
                                    tile: w as u64,
                                    iteration: iterations as u64,
                                };
                                let wcx = Cx::new(gate, arena, key, budget, mode);
                                if wcx.checkpoint().is_err() {
                                    cancelled = true;
                                    st_h[local_w] = WorldStatus::Cancelled;
                                    continue;
                                }

                                wm.restore_all_fields_from(tpl_ref);
                                ov_ref.apply_to_model(w, wm, true);
                                match compute_set_const_groups_for_world(w, wm, scr, groups_run) {
                                    Ok(()) => {
                                        st_h[local_w] = WorldStatus::Healthy;
                                        if persistent {
                                            cur_h[local_w] = false;
                                        }
                                        let mut row_vals = Vec::with_capacity(expanded_ref.len());
                                        for &ef in expanded_ref {
                                            row_vals.push((ef, wm.field_slice(ef).to_vec()));
                                        }
                                        updates.push((w, wm.scalars, row_vals));
                                        for &uf in unexpanded_ref {
                                            if !f64_slice_bits_eq(
                                                wm.field_slice(uf),
                                                tpl_ref.field_slice(uf),
                                            ) {
                                                changed.insert(uf);
                                            }
                                        }
                                    }
                                    Err(failure) => {
                                        st_h[local_w] = WorldStatus::Failed(failure);
                                        if persistent {
                                            cur_h[local_w] = false;
                                        }
                                    }
                                }
                                wm.restore_set_const_outputs_from(tpl_ref);
                                scr.reset_default(tpl_ref);
                            }
                        });
                        (changed, updates)
                    };

                    if t + 1 == p {
                        inline_task = Some(work);
                    } else {
                        handles.push(scope.spawn(work));
                    }
                }

                let last_out = inline_task.map(run_once);
                for h in handles {
                    round_results.push(h.join().expect("set_const worker must not panic"));
                }
                if let Some(lo) = last_out {
                    round_results.push(lo);
                }
            });

            let mut round_changed = BTreeSet::new();
            let ov_mut = self.overrides.as_mut().expect("homogeneous overrides");
            for (changed, updates) in round_results {
                for f in changed {
                    round_changed.insert(f);
                }
                for (w, scalars, vals) in updates {
                    ov_mut.scalars[w] = scalars;
                    for (ef, slice) in vals {
                        if ov_mut.field(ef).len() != self.nsim {
                            ov_mut.expand(ef, self.nsim, true, persistent);
                        }
                        if let Ok(dst) = ov_mut.field_mut(ef).row_mut(w) {
                            dst.copy_from_slice(&slice);
                        }
                    }
                }
            }

            let any_cancelled = (0..n_sel)
                .any(|j| matches!(self.statuses[sel_world(ids, j)], WorldStatus::Cancelled));
            if round_changed.is_empty() || any_cancelled || iterations >= max_fixpoint_rounds {
                break;
            }
            for f in round_changed {
                ov_mut.expand(f, self.nsim, true, persistent);
                newly_expanded_derived.insert(f);
            }
        }

        let mut failed_worlds = 0usize;
        let mut cancelled_worlds = 0usize;
        for j in 0..n_sel {
            match &self.statuses[sel_world(ids, j)] {
                WorldStatus::Healthy => {}
                WorldStatus::Failed(_) => failed_worlds += 1,
                WorldStatus::Cancelled => cancelled_worlds += 1,
            }
        }
        let all_expanded_fields = self
            .overrides
            .as_ref()
            .expect("homogeneous overrides")
            .expanded_set();

        Ok(SetConstReceipt {
            groups_run,
            iterations,
            input_fields,
            newly_expanded_derived,
            all_expanded_fields,
            failed_worlds,
            cancelled_worlds,
        })
    }

    // --- Execution APIs: step, forward, reset, rollout, apply ---

    /// Advance selected worlds by `n_steps` substeps, then evaluate forward
    /// stages up to `stage` (`step2` continuation activates automatically in
    /// persistent mode when the prior call ended at `stage >= Velocity` and
    /// only `ctrl` / applied wrenches changed).
    pub fn step(
        &mut self,
        ids: Option<&[usize]>,
        n_steps: usize,
        stage: BatchStage,
    ) -> Result<BatchStepReceipt, BatchError> {
        let gate = CancelGate::new_clock_free();
        let pool = self.arena_pool.clone();
        let mode = self.config.exec_mode;
        let key = StreamKey {
            seed: self.config.run_id.0,
            kernel_id: BATCH_RNG_KERNEL_ID,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, mode);
            self.step_with_cx(ids, n_steps, stage, &cx)
        })
    }

    /// Cancellation-aware [`Self::step`] polling `cx.checkpoint()`.
    pub fn step_with_cx(
        &mut self,
        ids: Option<&[usize]>,
        n_steps: usize,
        stage: BatchStage,
        cx: &Cx<'_>,
    ) -> Result<BatchStepReceipt, BatchError> {
        if n_steps == 0 {
            return Err(BatchError::ZeroSteps);
        }
        let n_sel = self.validate_ids(ids)?;
        if n_sel == 0 {
            return Ok(self.empty_receipt(0));
        }
        if self.global_pool.is_some() {
            return self.step_with_global_contact_pool(ids, n_sel, n_steps, stage, cx);
        }
        self.run_world_op(ids, n_sel, cx, |w, m, d, row, is_current, ov, wcx| {
            let mut completed = 0usize;
            let pre_row = row.to_vec();
            let mut last_good = pre_row;

            let persistent_cont = *is_current
                && ov.is_none_or(|table| table.matches_applied(w))
                && d.can_continue_step2(m, row);

            d.unpack_state(m, BatchStateMask::INTEGRATION, row);
            if !persistent_cont {
                d.scrub_transient(m);
            }

            let mut k = 0usize;
            if persistent_cont {
                if wcx.checkpoint().is_err() {
                    return WorldOpOutcome::Cancelled { completed: 0 };
                }
                match step2(w, m, d) {
                    Ok(()) => {
                        d.step2_continuations += 1;
                        completed = 1;
                        d.pack_state(BatchStateMask::INTEGRATION, &mut last_good);
                        k = 1;
                    }
                    Err(failure) => {
                        row.copy_from_slice(&last_good);
                        d.reset_default(m);
                        *is_current = false;
                        return WorldOpOutcome::Failed { completed, failure };
                    }
                }
            }

            while k < n_steps {
                if wcx.checkpoint().is_err() {
                    row.copy_from_slice(&last_good);
                    *is_current = false;
                    return WorldOpOutcome::Cancelled { completed };
                }
                match full_step(w, m, d) {
                    Ok(()) => {
                        completed += 1;
                        d.pack_state(BatchStateMask::INTEGRATION, &mut last_good);
                        k += 1;
                    }
                    Err(failure) => {
                        row.copy_from_slice(&last_good);
                        d.reset_default(m);
                        *is_current = false;
                        return WorldOpOutcome::Failed { completed, failure };
                    }
                }
            }

            if let Err(failure) = forward_to_stage(w, m, d, stage) {
                row.copy_from_slice(&last_good);
                d.reset_default(m);
                *is_current = false;
                return WorldOpOutcome::Failed { completed, failure };
            }
            d.pack_state(BatchStateMask::INTEGRATION, row);
            *is_current = stage >= BatchStage::Velocity;
            WorldOpOutcome::Healthy { completed }
        })
    }

    /// Evaluate forward stages up to `stage` on selected worlds without advancing time.
    pub fn forward(
        &mut self,
        ids: Option<&[usize]>,
        stage: BatchStage,
    ) -> Result<BatchStepReceipt, BatchError> {
        let gate = CancelGate::new_clock_free();
        let pool = self.arena_pool.clone();
        let mode = self.config.exec_mode;
        let key = StreamKey {
            seed: self.config.run_id.0,
            kernel_id: BATCH_RNG_KERNEL_ID,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, mode);
            self.forward_with_cx(ids, stage, &cx)
        })
    }

    /// Cancellation-aware [`Self::forward`].
    pub fn forward_with_cx(
        &mut self,
        ids: Option<&[usize]>,
        stage: BatchStage,
        cx: &Cx<'_>,
    ) -> Result<BatchStepReceipt, BatchError> {
        let n_sel = self.validate_ids(ids)?;
        if n_sel == 0 {
            return Ok(self.empty_receipt(0));
        }
        self.run_world_op(ids, n_sel, cx, |w, m, d, row, is_current, _ov, wcx| {
            if wcx.checkpoint().is_err() {
                return WorldOpOutcome::Cancelled { completed: 0 };
            }
            let backup = row.to_vec();
            d.unpack_state(m, BatchStateMask::INTEGRATION, row);
            d.scrub_transient(m);
            match forward_to_stage(w, m, d, stage) {
                Ok(()) => {
                    d.pack_state(BatchStateMask::INTEGRATION, row);
                    *is_current = stage >= BatchStage::Velocity;
                    WorldOpOutcome::Healthy { completed: 0 }
                }
                Err(failure) => {
                    row.copy_from_slice(&backup);
                    d.reset_default(m);
                    *is_current = false;
                    WorldOpOutcome::Failed {
                        completed: 0,
                        failure,
                    }
                }
            }
        })
    }

    /// Reset selected worlds to default `qpos0` or a named/indexed keyframe, then
    /// evaluate forward stages up to `stage`.
    pub fn reset(
        &mut self,
        ids: Option<&[usize]>,
        key: ResetKey<'_>,
        stage: BatchStage,
    ) -> Result<BatchStepReceipt, BatchError> {
        let gate = CancelGate::new_clock_free();
        let pool = self.arena_pool.clone();
        let mode = self.config.exec_mode;
        let skey = StreamKey {
            seed: self.config.run_id.0,
            kernel_id: BATCH_RNG_KERNEL_ID,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, skey, Budget::INFINITE, mode);
            self.reset_with_cx(ids, key, stage, &cx)
        })
    }

    /// Cancellation-aware [`Self::reset`].
    pub fn reset_with_cx(
        &mut self,
        ids: Option<&[usize]>,
        key: ResetKey<'_>,
        stage: BatchStage,
        cx: &Cx<'_>,
    ) -> Result<BatchStepReceipt, BatchError> {
        let n_sel = self.validate_ids(ids)?;
        let resolved_keys = self.resolve_reset_keys(ids, n_sel, key)?;
        if n_sel == 0 {
            return Ok(self.empty_receipt(0));
        }
        // Build world-indexed map for quick lookup inside parallel worker.
        let mut world_key: Vec<Option<usize>> = vec![None; self.nsim];
        for (j, &kopt) in resolved_keys.iter().enumerate() {
            world_key[sel_world(ids, j)] = kopt;
        }
        let world_key_ref = &world_key;
        self.run_world_op(ids, n_sel, cx, |w, m, d, row, is_current, _ov, wcx| {
            if wcx.checkpoint().is_err() {
                return WorldOpOutcome::Cancelled { completed: 0 };
            }
            let backup = row.to_vec();
            match world_key_ref[w] {
                Some(kidx) => d.reset_keyframe(m, kidx),
                None => d.reset_default(m),
            }
            match forward_to_stage(w, m, d, stage) {
                Ok(()) => {
                    d.pack_state(BatchStateMask::INTEGRATION, row);
                    *is_current = stage >= BatchStage::Velocity;
                    WorldOpOutcome::Healthy { completed: 0 }
                }
                Err(failure) => {
                    row.copy_from_slice(&backup);
                    d.reset_default(m);
                    *is_current = false;
                    WorldOpOutcome::Failed {
                        completed: 0,
                        failure,
                    }
                }
            }
        })
    }

    /// Run a custom safe Rust closure across selected worlds (mirroring `mjb_apply`).
    pub fn apply_with_cx<F>(
        &mut self,
        ids: Option<&[usize]>,
        save_state: bool,
        cx: &Cx<'_>,
        func: F,
    ) -> Result<BatchStepReceipt, BatchError>
    where
        F: Fn(usize, &BatchWorldModel, &mut BatchWorldData, &Cx<'_>) -> Result<(), String> + Sync,
    {
        let n_sel = self.validate_ids(ids)?;
        if n_sel == 0 {
            return Ok(self.empty_receipt(0));
        }
        let func_ref = &func;
        self.run_world_op(ids, n_sel, cx, |w, m, d, row, is_current, _ov, wcx| {
            if wcx.checkpoint().is_err() {
                return WorldOpOutcome::Cancelled { completed: 0 };
            }
            let backup = row.to_vec();
            d.unpack_state(m, BatchStateMask::INTEGRATION, row);
            match func_ref(w, m, d, wcx) {
                Ok(()) => {
                    if save_state {
                        d.pack_state(BatchStateMask::INTEGRATION, row);
                    }
                    *is_current = false;
                    WorldOpOutcome::Healthy { completed: 1 }
                }
                Err(message) => {
                    row.copy_from_slice(&backup);
                    d.reset_default(m);
                    *is_current = false;
                    WorldOpOutcome::Failed {
                        completed: 0,
                        failure: WorldFailure::UserError { world: w, message },
                    }
                }
            }
        })
    }

    /// Execute an `n_steps` rollout with optional per-substep controls and output
    /// recorders. Quarantined worlds cleanly repeat step `k - 1` recorded rows
    /// for all remaining substeps without affecting sibling worlds.
    pub fn rollout(
        &mut self,
        ids: Option<&[usize]>,
        n_steps: usize,
        controls: BatchRolloutControls<'_>,
        recorders: &[BatchRecordSpec],
    ) -> Result<BatchRolloutOutput, BatchError> {
        let gate = CancelGate::new_clock_free();
        let pool = self.arena_pool.clone();
        let mode = self.config.exec_mode;
        let key = StreamKey {
            seed: self.config.run_id.0,
            kernel_id: BATCH_RNG_KERNEL_ID,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, mode);
            self.rollout_with_cx(ids, n_steps, controls, recorders, &cx)
        })
    }

    /// Cancellation-aware [`Self::rollout`].
    pub fn rollout_with_cx(
        &mut self,
        ids: Option<&[usize]>,
        n_steps: usize,
        controls: BatchRolloutControls<'_>,
        recorders: &[BatchRecordSpec],
        cx: &Cx<'_>,
    ) -> Result<BatchRolloutOutput, BatchError> {
        self.rollout_with_cx_hook(ids, n_steps, controls, recorders, cx, |_, _| {})
    }

    /// Cancellation-aware rollout invoking `on_world_step(world_id, completed_step_idx)`
    /// after each completed atomic substep (e.g. for deterministic mid-batch
    /// progress telemetry or cancellation triggers).
    #[allow(clippy::too_many_lines)]
    pub fn rollout_with_cx_hook<F>(
        &mut self,
        ids: Option<&[usize]>,
        n_steps: usize,
        controls: BatchRolloutControls<'_>,
        recorders: &[BatchRecordSpec],
        cx: &Cx<'_>,
        on_world_step: F,
    ) -> Result<BatchRolloutOutput, BatchError>
    where
        F: Fn(usize, usize) + Sync,
    {
        if n_steps == 0 {
            return Err(BatchError::ZeroSteps);
        }
        let n_sel = self.validate_ids(ids)?;
        self.validate_rollout_controls(ids, n_sel, n_steps, controls)?;

        let sel_models: Vec<&BatchWorldModel> = (0..n_sel)
            .map(|j| self.models[sel_world(ids, j)].as_ref())
            .collect();
        let mut rec_bufs: Vec<BatchRecordBuffer> = recorders
            .iter()
            .map(|&spec| BatchRecordBuffer::allocate(spec, &sel_models, n_steps))
            .collect();
        if n_sel == 0 {
            return Ok(BatchRolloutOutput {
                receipt: self.empty_receipt(0),
                records: rec_bufs,
            });
        }

        if self.global_pool.is_some() {
            let receipt = self.rollout_with_global_contact_pool(
                ids,
                n_sel,
                n_steps,
                controls,
                &mut rec_bufs,
                cx,
                &on_world_step,
            )?;
            return Ok(BatchRolloutOutput {
                receipt,
                records: rec_bufs,
            });
        }

        let use_worker_models = self
            .overrides
            .as_ref()
            .is_some_and(ModelOverrideTable::any_expanded);
        if use_worker_models {
            self.ensure_worker_models();
        }

        let persistent = self.config.persistent;
        let p = self.effective_threads.min(n_sel).max(1);
        let weights = normalized_weights(&self.config.thread_weights, p);
        let bounds = compute_worker_bounds(ids, n_sel, self.nsim, &weights);

        let gate = cx.cancel_gate();
        let budget = cx.budget();
        let mode = cx.mode();
        let run_seed = self.config.run_id.0;
        let arena_pool = self.arena_pool.clone();
        let models_ref = &self.models;
        let ov_ref = self.overrides.as_ref();
        let tpl_ref = self.template.as_deref();
        let row_offsets_ref = &self.row_offsets;
        let row_lens_ref = &self.row_lens;
        let total_state_len = self.state_buf.len();
        let hook_ref = &on_world_step;

        let mut completed_steps = vec![0usize; n_sel];
        let mut worker_counters: Vec<CachePadded<BatchCounters>> =
            vec![CachePadded::new(BatchCounters::default()); p];

        // Extract immutable recorder metadata alongside mutable data slices for disjoint splitting.
        let rec_specs: Vec<BatchRecordSpec> = rec_bufs.iter().map(|b| b.spec).collect();
        let rec_offsets: Vec<Vec<usize>> =
            rec_bufs.iter().map(|b| b.world_offsets.clone()).collect();
        let rec_widths: Vec<Vec<usize>> = rec_bufs.iter().map(|b| b.world_widths.clone()).collect();
        let rec_totals: Vec<usize> = rec_bufs.iter().map(|b| b.data.len()).collect();
        let mut rem_recs: Vec<&mut [f64]> =
            rec_bufs.iter_mut().map(|b| b.data.as_mut_slice()).collect();
        let mut rec_bases = vec![0usize; rem_recs.len()];

        let rec_specs_ref = &rec_specs;
        let rec_offsets_ref = &rec_offsets;
        let rec_widths_ref = &rec_widths;

        let mut rem_state = self.state_buf.as_mut_slice();
        let mut state_base = 0usize;
        let mut rem_st = self.statuses.as_mut_slice();
        let mut rem_pd = self.persistent_data.as_mut_slice();
        let mut rem_cur = self.current.as_mut_slice();
        let mut rem_scr = self.scratch_data.as_mut_slice();
        let mut rem_wm = self.worker_models.as_mut_slice();
        let mut rem_comp = completed_steps.as_mut_slice();
        let mut rem_cnt = worker_counters.as_mut_slice();
        let nsim = self.nsim;
        let pool_ref = &arena_pool;

        std::thread::scope(|scope| {
            let mut inline_task = None;
            for (t, wb) in bounds.iter().copied().enumerate() {
                let take_w = wb.world_end - wb.world_base;
                let end_state_off = if wb.world_end == nsim {
                    total_state_len
                } else {
                    row_offsets_ref[wb.world_end]
                };
                let state_h = take_prefix_mut(&mut rem_state, end_state_off - state_base);
                let my_state_base = state_base;
                state_base = end_state_off;

                let st_h = take_prefix_mut(&mut rem_st, take_w);
                let (pd_h, cur_h) = if persistent {
                    (
                        take_prefix_mut(&mut rem_pd, take_w),
                        take_prefix_mut(&mut rem_cur, take_w),
                    )
                } else {
                    (&mut [][..], &mut [][..])
                };
                let scr_h = take_prefix_mut(&mut rem_scr, 1);
                let wm_h = if use_worker_models {
                    take_prefix_mut(&mut rem_wm, 1)
                } else {
                    &mut []
                };
                let take_c = wb.call_end - wb.call_start;
                let comp_h = take_prefix_mut(&mut rem_comp, take_c);
                let cnt_h = take_prefix_mut(&mut rem_cnt, 1);

                let mut my_rec_slices: Vec<(usize, &mut [f64])> =
                    Vec::with_capacity(rem_recs.len());
                for r_idx in 0..rem_recs.len() {
                    let end_off = if wb.call_end == n_sel {
                        rec_totals[r_idx]
                    } else {
                        rec_offsets_ref[r_idx][wb.call_end]
                    };
                    let take_r = end_off - rec_bases[r_idx];
                    let rh = take_prefix_mut(&mut rem_recs[r_idx], take_r);
                    my_rec_slices.push((rec_bases[r_idx], rh));
                    rec_bases[r_idx] = end_off;
                }

                let work = move || {
                    let scr = &mut scr_h[0];
                    let mut local_cnt = BatchCounters::default();
                    let mut cancelled_flag = false;

                    pool_ref.scope(|arena| {
                        for j in wb.call_start..wb.call_end {
                            let w = sel_world(ids, j);
                            let local_w = w - wb.world_base;
                            let local_c = j - wb.call_start;
                            let r_off = row_offsets_ref[w] - my_state_base;
                            let r_len = row_lens_ref[w];
                            let row = &mut state_h[r_off..r_off + r_len];

                            let m_ref: &BatchWorldModel = if let (Some(wm), Some(ov), Some(tpl)) =
                                (wm_h.first_mut(), ov_ref, tpl_ref)
                            {
                                wm.restore_all_fields_from(tpl);
                                ov.apply_to_model(w, wm, false);
                                wm
                            } else {
                                models_ref[w].as_ref()
                            };

                            let d_ref: &mut BatchWorldData =
                                if persistent { &mut pd_h[local_w] } else { scr };

                            if persistent {
                                cur_h[local_w] = false;
                            }

                            let before = BatchCounters::from_data(d_ref);
                            let mut last_good = row.to_vec();
                            let mut stopped = false;
                            let mut status = WorldStatus::Healthy;
                            let mut done_steps = 0usize;

                            d_ref.unpack_state(m_ref, BatchStateMask::INTEGRATION, row);
                            d_ref.scrub_transient(m_ref);

                            for k in 0..n_steps {
                                if !stopped {
                                    let skey = StreamKey {
                                        seed: run_seed,
                                        kernel_id: BATCH_RNG_KERNEL_ID,
                                        tile: w as u64,
                                        iteration: k as u64,
                                    };
                                    let wcx = Cx::new(gate, arena, skey, budget, mode);
                                    if cancelled_flag || wcx.checkpoint().is_err() {
                                        cancelled_flag = true;
                                        stopped = true;
                                        status = WorldStatus::Cancelled;
                                        row.copy_from_slice(&last_good);
                                        d_ref.reset_default(m_ref);
                                    } else {
                                        apply_rollout_control(
                                            controls, m_ref, d_ref, j, k, n_steps,
                                        );
                                        match full_step(w, m_ref, d_ref) {
                                            Ok(()) => {
                                                done_steps += 1;
                                                d_ref.pack_state(
                                                    BatchStateMask::INTEGRATION,
                                                    &mut last_good,
                                                );
                                                hook_ref(w, k);
                                            }
                                            Err(failure) => {
                                                stopped = true;
                                                status = WorldStatus::Failed(failure);
                                                row.copy_from_slice(&last_good);
                                                d_ref.reset_default(m_ref);
                                            }
                                        }
                                    }
                                }

                                // Write recorder slice for substep `k`, repeating `k - 1` when stopped.
                                for (r_idx, (r_base, r_slice)) in
                                    my_rec_slices.iter_mut().enumerate()
                                {
                                    let width = rec_widths_ref[r_idx][j];
                                    if width == 0 {
                                        continue;
                                    }
                                    let dst_start =
                                        (rec_offsets_ref[r_idx][j] - *r_base) + k * width;
                                    if stopped {
                                        if k > 0 {
                                            let prev = dst_start - width;
                                            r_slice.copy_within(prev..prev + width, dst_start);
                                        } else {
                                            record_from_state_row(
                                                rec_specs_ref[r_idx],
                                                m_ref,
                                                &last_good,
                                                &mut r_slice[dst_start..dst_start + width],
                                            );
                                        }
                                    } else {
                                        record_from_data(
                                            rec_specs_ref[r_idx],
                                            m_ref,
                                            d_ref,
                                            &mut r_slice[dst_start..dst_start + width],
                                        );
                                    }
                                }
                            }

                            if matches!(status, WorldStatus::Healthy) {
                                row.copy_from_slice(&last_good);
                            }
                            let after = BatchCounters::from_data(d_ref);
                            local_cnt.add_assign(BatchCounters::delta_since(after, before));
                            if !persistent {
                                d_ref.reset_default(m_ref);
                            }
                            st_h[local_w] = status;
                            comp_h[local_c] = done_steps;
                        }
                    });
                    *cnt_h[0].get_mut() = local_cnt;
                };

                if t + 1 == p {
                    inline_task = Some(work);
                } else {
                    scope.spawn(work);
                }
            }
            if let Some(work) = inline_task {
                run_once(work);
            }
        });

        let mut call_cnt = BatchCounters::default();
        for c in &worker_counters {
            call_cnt.add_assign(*c.get());
        }
        self.total_counters.add_assign(call_cnt);
        let receipt = self.build_receipt(ids, n_sel, completed_steps, call_cnt);
        Ok(BatchRolloutOutput {
            receipt,
            records: rec_bufs,
        })
    }

    // --- Deterministic 2-phase Global Burst Contact Pool execution (persistent only) ---

    fn step_with_global_contact_pool(
        &mut self,
        ids: Option<&[usize]>,
        n_sel: usize,
        n_steps: usize,
        stage: BatchStage,
        cx: &Cx<'_>,
    ) -> Result<BatchStepReceipt, BatchError> {
        let mut empty_recs = Vec::new();
        let receipt = self.run_global_pool_steps(
            ids,
            n_sel,
            n_steps,
            BatchRolloutControls::None,
            &mut empty_recs,
            stage,
            cx,
            &|_, _| {},
        )?;
        Ok(receipt)
    }

    #[allow(clippy::too_many_arguments)]
    fn rollout_with_global_contact_pool<F>(
        &mut self,
        ids: Option<&[usize]>,
        n_sel: usize,
        n_steps: usize,
        controls: BatchRolloutControls<'_>,
        rec_bufs: &mut [BatchRecordBuffer],
        cx: &Cx<'_>,
        on_world_step: &F,
    ) -> Result<BatchStepReceipt, BatchError>
    where
        F: Fn(usize, usize) + Sync,
    {
        self.run_global_pool_steps(
            ids,
            n_sel,
            n_steps,
            controls,
            rec_bufs,
            BatchStage::None,
            cx,
            on_world_step,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_global_pool_steps<F>(
        &mut self,
        ids: Option<&[usize]>,
        n_sel: usize,
        n_steps: usize,
        controls: BatchRolloutControls<'_>,
        rec_bufs: &mut [BatchRecordBuffer],
        trailing_stage: BatchStage,
        cx: &Cx<'_>,
        on_world_step: &F,
    ) -> Result<BatchStepReceipt, BatchError>
    where
        F: Fn(usize, usize) + Sync,
    {
        let use_worker_models = self
            .overrides
            .as_ref()
            .is_some_and(ModelOverrideTable::any_expanded);
        if use_worker_models {
            self.ensure_worker_models();
        }
        let per_world_cap = self
            .global_pool
            .as_ref()
            .expect("global pool present")
            .per_world_cap();
        let gate = cx.cancel_gate();
        let budget = cx.budget();
        let mode = cx.mode();
        let run_seed = self.config.run_id.0;
        let arena_pool = self.arena_pool.clone();
        let p = self.effective_threads.min(n_sel).max(1);
        let weights = normalized_weights(&self.config.thread_weights, p);
        let bounds = compute_worker_bounds(ids, n_sel, self.nsim, &weights);

        let mut active = vec![true; n_sel];
        let mut completed_steps = vec![0usize; n_sel];
        let mut last_good: Vec<Vec<f64>> = (0..n_sel)
            .map(|j| {
                let w = sel_world(ids, j);
                let off = self.row_offsets[w];
                self.state_buf[off..off + self.row_lens[w]].to_vec()
            })
            .collect();
        for j in 0..n_sel {
            let w = sel_world(ids, j);
            self.statuses[w] = WorldStatus::Healthy;
            self.current[w] = false;
            self.persistent_data[w].unpack_state(
                &self.models[w],
                BatchStateMask::INTEGRATION,
                &last_good[j],
            );
            self.persistent_data[w].scrub_transient(&self.models[w]);
        }

        let mut call_cnt = BatchCounters::default();

        for k in 0..n_steps {
            // Poll cancel gate before starting substep `k`.
            if gate.is_requested() {
                for j in 0..n_sel {
                    if active[j] {
                        let w = sel_world(ids, j);
                        active[j] = false;
                        self.statuses[w] = WorldStatus::Cancelled;
                        let off = self.row_offsets[w];
                        self.state_buf[off..off + self.row_lens[w]].copy_from_slice(&last_good[j]);
                        self.persistent_data[w].reset_default(&self.models[w]);
                    }
                    fill_stopped_recorders(
                        rec_bufs,
                        j,
                        k,
                        &self.models[sel_world(ids, j)],
                        &last_good[j],
                    );
                }
                continue;
            }

            // Phase A: parallel `Position` + contact detection (respecting per-world cap).
            let mut phase_a_cnt: Vec<CachePadded<BatchCounters>> =
                vec![CachePadded::new(BatchCounters::default()); p];
            {
                let models_ref = &self.models;
                let ov_ref = self.overrides.as_ref();
                let tpl_ref = self.template.as_deref();
                let mut rem_pd = self.persistent_data.as_mut_slice();
                let mut rem_st = self.statuses.as_mut_slice();
                let mut rem_act = active.as_mut_slice();
                let mut rem_wm = self.worker_models.as_mut_slice();
                let mut rem_cnt = phase_a_cnt.as_mut_slice();
                let pool_ref = &arena_pool;

                std::thread::scope(|scope| {
                    let mut inline_task = None;
                    for (t, wb) in bounds.iter().copied().enumerate() {
                        let take_w = wb.world_end - wb.world_base;
                        let take_c = wb.call_end - wb.call_start;
                        let pd_h = take_prefix_mut(&mut rem_pd, take_w);
                        let st_h = take_prefix_mut(&mut rem_st, take_w);
                        let act_h = take_prefix_mut(&mut rem_act, take_c);
                        let wm_h = if use_worker_models {
                            take_prefix_mut(&mut rem_wm, 1)
                        } else {
                            &mut []
                        };
                        let cnt_h = take_prefix_mut(&mut rem_cnt, 1);

                        let work = move || {
                            let mut lcnt = BatchCounters::default();
                            pool_ref.scope(|arena| {
                                for j in wb.call_start..wb.call_end {
                                    let lc = j - wb.call_start;
                                    if !act_h[lc] {
                                        continue;
                                    }
                                    let w = sel_world(ids, j);
                                    let lw = w - wb.world_base;
                                    let skey = StreamKey {
                                        seed: run_seed,
                                        kernel_id: BATCH_RNG_KERNEL_ID,
                                        tile: w as u64,
                                        iteration: k as u64,
                                    };
                                    let wcx = Cx::new(gate, arena, skey, budget, mode);
                                    if wcx.checkpoint().is_err() {
                                        act_h[lc] = false;
                                        st_h[lw] = WorldStatus::Cancelled;
                                        pd_h[lw].reset_default(models_ref[w].as_ref());
                                        continue;
                                    }
                                    let m_ref: &BatchWorldModel =
                                        if let (Some(wm), Some(ov), Some(tpl)) =
                                            (wm_h.first_mut(), ov_ref, tpl_ref)
                                        {
                                            wm.restore_all_fields_from(tpl);
                                            ov.apply_to_model(w, wm, false);
                                            wm
                                        } else {
                                            models_ref[w].as_ref()
                                        };
                                    let d = &mut pd_h[lw];
                                    let before = BatchCounters::from_data(d);
                                    apply_rollout_control(controls, m_ref, d, j, k, n_steps);
                                    if let Err(failure) =
                                        fwd_position(w, m_ref, d, Some(per_world_cap))
                                    {
                                        act_h[lc] = false;
                                        st_h[lw] = WorldStatus::Failed(failure);
                                        d.reset_default(m_ref);
                                    }
                                    lcnt.add_assign(BatchCounters::delta_since(
                                        BatchCounters::from_data(d),
                                        before,
                                    ));
                                }
                            });
                            *cnt_h[0].get_mut() = lcnt;
                        };
                        if t + 1 == p {
                            inline_task = Some(work);
                        } else {
                            scope.spawn(work);
                        }
                    }
                    if let Some(work) = inline_task {
                        run_once(work);
                    }
                });
            }
            for c in &phase_a_cnt {
                call_cnt.add_assign(*c.get());
            }

            // Phase B: canonical ascending-world deterministic prefix commit into `GlobalContactPool`.
            let pool = self.global_pool.as_mut().expect("global pool present");
            pool.contacts.clear();
            let max_total = pool.config.max_total_contacts;
            let mut cursor = 0usize;
            for j in 0..n_sel {
                let w = sel_world(ids, j);
                if !active[j] {
                    pool.world_ranges[w] = 0..0;
                    continue;
                }
                let staged = &self.persistent_data[w].contacts;
                let need = staged.len();
                if cursor + need <= max_total {
                    pool.contacts.extend_from_slice(staged);
                    pool.world_ranges[w] = cursor..cursor + need;
                    cursor += need;
                } else {
                    let remaining = max_total.saturating_sub(cursor);
                    pool.world_ranges[w] = 0..0;
                    pool.overflow_events += 1;
                    active[j] = false;
                    self.statuses[w] = WorldStatus::Failed(WorldFailure::ContactBudgetExceeded {
                        world: w,
                        needed: need,
                        capacity: remaining,
                        global_pool: true,
                    });
                    let off = self.row_offsets[w];
                    self.state_buf[off..off + self.row_lens[w]].copy_from_slice(&last_good[j]);
                    self.persistent_data[w].reset_default(&self.models[w]);
                }
            }
            pool.last_used = cursor;
            if cursor > pool.peak_used {
                pool.peak_used = cursor;
            }

            // Phase C: parallel `Velocity` + `step2` reading disjoint committed pool slices.
            let mut phase_c_cnt: Vec<CachePadded<BatchCounters>> =
                vec![CachePadded::new(BatchCounters::default()); p];
            {
                let pool_ro = self.global_pool.as_ref().expect("global pool present");
                let committed_contacts = pool_ro.contacts.as_slice();
                let committed_ranges = pool_ro.world_ranges.as_slice();
                let models_ref = &self.models;
                let ov_ref = self.overrides.as_ref();
                let tpl_ref = self.template.as_deref();
                let mut rem_pd = self.persistent_data.as_mut_slice();
                let mut rem_st = self.statuses.as_mut_slice();
                let mut rem_act = active.as_mut_slice();
                let mut rem_comp = completed_steps.as_mut_slice();
                let mut rem_lg = last_good.as_mut_slice();
                let mut rem_wm = self.worker_models.as_mut_slice();
                let mut rem_cnt = phase_c_cnt.as_mut_slice();

                std::thread::scope(|scope| {
                    let mut inline_task = None;
                    for (t, wb) in bounds.iter().copied().enumerate() {
                        let take_w = wb.world_end - wb.world_base;
                        let take_c = wb.call_end - wb.call_start;
                        let pd_h = take_prefix_mut(&mut rem_pd, take_w);
                        let st_h = take_prefix_mut(&mut rem_st, take_w);
                        let act_h = take_prefix_mut(&mut rem_act, take_c);
                        let comp_h = take_prefix_mut(&mut rem_comp, take_c);
                        let lg_h = take_prefix_mut(&mut rem_lg, take_c);
                        let wm_h = if use_worker_models {
                            take_prefix_mut(&mut rem_wm, 1)
                        } else {
                            &mut []
                        };
                        let cnt_h = take_prefix_mut(&mut rem_cnt, 1);

                        let work = move || {
                            let mut lcnt = BatchCounters::default();
                            for j in wb.call_start..wb.call_end {
                                let lc = j - wb.call_start;
                                if !act_h[lc] {
                                    continue;
                                }
                                let w = sel_world(ids, j);
                                let lw = w - wb.world_base;
                                let m_ref: &BatchWorldModel =
                                    if let (Some(wm), Some(ov), Some(tpl)) =
                                        (wm_h.first_mut(), ov_ref, tpl_ref)
                                    {
                                        wm.restore_all_fields_from(tpl);
                                        ov.apply_to_model(w, wm, false);
                                        wm
                                    } else {
                                        models_ref[w].as_ref()
                                    };
                                let d = &mut pd_h[lw];
                                let before = BatchCounters::from_data(d);
                                let crange = committed_ranges[w].clone();
                                let res = fwd_velocity_with_contacts(
                                    w,
                                    m_ref,
                                    d,
                                    &committed_contacts[crange],
                                )
                                .and_then(|()| step2(w, m_ref, d));
                                match res {
                                    Ok(()) => {
                                        comp_h[lc] += 1;
                                        d.pack_state(BatchStateMask::INTEGRATION, &mut lg_h[lc]);
                                        on_world_step(w, k);
                                    }
                                    Err(failure) => {
                                        act_h[lc] = false;
                                        st_h[lw] = WorldStatus::Failed(failure);
                                        d.reset_default(m_ref);
                                    }
                                }
                                lcnt.add_assign(BatchCounters::delta_since(
                                    BatchCounters::from_data(d),
                                    before,
                                ));
                            }
                            *cnt_h[0].get_mut() = lcnt;
                        };
                        if t + 1 == p {
                            inline_task = Some(work);
                        } else {
                            scope.spawn(work);
                        }
                    }
                    if let Some(work) = inline_task {
                        run_once(work);
                    }
                });
            }
            for c in &phase_c_cnt {
                call_cnt.add_assign(*c.get());
            }

            // Record substep `k` outputs (or repeat `k - 1` for quarantined/cancelled worlds).
            for j in 0..n_sel {
                let w = sel_world(ids, j);
                if active[j] {
                    for rb in rec_bufs.iter_mut() {
                        let width = rb.world_widths[j];
                        if width == 0 {
                            continue;
                        }
                        let start = rb.world_offsets[j] + k * width;
                        record_from_data(
                            rb.spec,
                            &self.models[w],
                            &self.persistent_data[w],
                            &mut rb.data[start..start + width],
                        );
                    }
                } else {
                    fill_stopped_recorders(rec_bufs, j, k, &self.models[w], &last_good[j]);
                }
            }
        }

        // Write clean final states back to `state_buf` and optionally evaluate trailing `stage`.
        for j in 0..n_sel {
            let w = sel_world(ids, j);
            let off = self.row_offsets[w];
            let len = self.row_lens[w];
            self.state_buf[off..off + len].copy_from_slice(&last_good[j]);
            if active[j] && trailing_stage != BatchStage::None {
                let d = &mut self.persistent_data[w];
                let before = BatchCounters::from_data(d);
                let res = if let (Some(wm), Some(ov), Some(tpl)) = (
                    self.worker_models.first_mut(),
                    self.overrides.as_ref(),
                    self.template.as_deref(),
                ) {
                    wm.restore_all_fields_from(tpl);
                    ov.apply_to_model(w, wm, false);
                    forward_to_stage(w, wm, d, trailing_stage)
                } else {
                    forward_to_stage(w, &self.models[w], d, trailing_stage)
                };
                call_cnt.add_assign(BatchCounters::delta_since(
                    BatchCounters::from_data(d),
                    before,
                ));
                if let Err(failure) = res {
                    self.statuses[w] = WorldStatus::Failed(failure);
                    d.reset_default(&self.models[w]);
                }
            }
            // Global pool always re-runs the deterministic prefix scan on the next `step`.
            self.current[w] = false;
        }

        self.total_counters.add_assign(call_cnt);
        Ok(self.build_receipt(ids, n_sel, completed_steps, call_cnt))
    }

    // --- Shared safe disjoint-slice parallel dispatcher ---

    #[allow(clippy::too_many_lines)]
    fn run_world_op<F>(
        &mut self,
        ids: Option<&[usize]>,
        n_sel: usize,
        cx: &Cx<'_>,
        op: F,
    ) -> Result<BatchStepReceipt, BatchError>
    where
        F: Fn(
                usize,
                &BatchWorldModel,
                &mut BatchWorldData,
                &mut [f64],
                &mut bool,
                Option<&ModelOverrideTable>,
                &Cx<'_>,
            ) -> WorldOpOutcome
            + Sync,
    {
        let use_worker_models = self
            .overrides
            .as_ref()
            .is_some_and(ModelOverrideTable::any_expanded);
        if use_worker_models {
            self.ensure_worker_models();
        }

        let persistent = self.config.persistent;
        let p = self.effective_threads.min(n_sel).max(1);
        let weights = normalized_weights(&self.config.thread_weights, p);
        let bounds = compute_worker_bounds(ids, n_sel, self.nsim, &weights);

        let gate = cx.cancel_gate();
        let budget = cx.budget();
        let mode = cx.mode();
        let run_seed = self.config.run_id.0;
        let arena_pool = self.arena_pool.clone();
        let models_ref = &self.models;
        let ov_ref = self.overrides.as_ref();
        let tpl_ref = self.template.as_deref();
        let row_offsets_ref = &self.row_offsets;
        let row_lens_ref = &self.row_lens;
        let total_state_len = self.state_buf.len();
        let op_ref = &op;
        let nsim = self.nsim;

        let mut completed_steps = vec![0usize; n_sel];
        let mut worker_counters: Vec<CachePadded<BatchCounters>> =
            vec![CachePadded::new(BatchCounters::default()); p];

        let mut rem_state = self.state_buf.as_mut_slice();
        let mut state_base = 0usize;
        let mut rem_st = self.statuses.as_mut_slice();
        let mut rem_pd = self.persistent_data.as_mut_slice();
        let mut rem_cur = self.current.as_mut_slice();
        let mut rem_scr = self.scratch_data.as_mut_slice();
        let mut rem_wm = self.worker_models.as_mut_slice();
        let mut rem_comp = completed_steps.as_mut_slice();
        let mut rem_cnt = worker_counters.as_mut_slice();
        let pool_ref = &arena_pool;

        std::thread::scope(|scope| {
            let mut inline_task = None;
            for (t, wb) in bounds.iter().copied().enumerate() {
                let take_w = wb.world_end - wb.world_base;
                let end_state_off = if wb.world_end == nsim {
                    total_state_len
                } else {
                    row_offsets_ref[wb.world_end]
                };
                let state_h = take_prefix_mut(&mut rem_state, end_state_off - state_base);
                let my_state_base = state_base;
                state_base = end_state_off;

                let st_h = take_prefix_mut(&mut rem_st, take_w);
                let (pd_h, cur_h) = if persistent {
                    (
                        take_prefix_mut(&mut rem_pd, take_w),
                        take_prefix_mut(&mut rem_cur, take_w),
                    )
                } else {
                    (&mut [][..], &mut [][..])
                };
                let scr_h = take_prefix_mut(&mut rem_scr, 1);
                let wm_h = if use_worker_models {
                    take_prefix_mut(&mut rem_wm, 1)
                } else {
                    &mut []
                };
                let take_c = wb.call_end - wb.call_start;
                let comp_h = take_prefix_mut(&mut rem_comp, take_c);
                let cnt_h = take_prefix_mut(&mut rem_cnt, 1);

                let work = move || {
                    let scr = &mut scr_h[0];
                    let mut local_cnt = BatchCounters::default();
                    let mut cancelled_flag = false;

                    pool_ref.scope(|arena| {
                        for j in wb.call_start..wb.call_end {
                            let w = sel_world(ids, j);
                            let local_w = w - wb.world_base;
                            let local_c = j - wb.call_start;
                            if cancelled_flag {
                                st_h[local_w] = WorldStatus::Cancelled;
                                comp_h[local_c] = 0;
                                continue;
                            }
                            let skey = StreamKey {
                                seed: run_seed,
                                kernel_id: BATCH_RNG_KERNEL_ID,
                                tile: w as u64,
                                iteration: 0,
                            };
                            let wcx = Cx::new(gate, arena, skey, budget, mode);
                            let r_off = row_offsets_ref[w] - my_state_base;
                            let r_len = row_lens_ref[w];
                            let row = &mut state_h[r_off..r_off + r_len];

                            let m_ref: &BatchWorldModel = if let (Some(wm), Some(ov), Some(tpl)) =
                                (wm_h.first_mut(), ov_ref, tpl_ref)
                            {
                                wm.restore_all_fields_from(tpl);
                                ov.apply_to_model(w, wm, false);
                                wm
                            } else {
                                models_ref[w].as_ref()
                            };

                            let mut scratch_current = false;
                            let (d_ref, cur_flag): (&mut BatchWorldData, &mut bool) = if persistent
                            {
                                (&mut pd_h[local_w], &mut cur_h[local_w])
                            } else {
                                (scr, &mut scratch_current)
                            };

                            let before = BatchCounters::from_data(d_ref);
                            let outcome = op_ref(w, m_ref, d_ref, row, cur_flag, ov_ref, &wcx);
                            let after = BatchCounters::from_data(d_ref);
                            local_cnt.add_assign(BatchCounters::delta_since(after, before));

                            if !persistent {
                                d_ref.reset_default(m_ref);
                            }

                            match outcome {
                                WorldOpOutcome::Healthy { completed } => {
                                    st_h[local_w] = WorldStatus::Healthy;
                                    comp_h[local_c] = completed;
                                }
                                WorldOpOutcome::Failed { completed, failure } => {
                                    st_h[local_w] = WorldStatus::Failed(failure);
                                    comp_h[local_c] = completed;
                                }
                                WorldOpOutcome::Cancelled { completed } => {
                                    cancelled_flag = true;
                                    st_h[local_w] = WorldStatus::Cancelled;
                                    comp_h[local_c] = completed;
                                }
                            }
                        }
                    });
                    *cnt_h[0].get_mut() = local_cnt;
                };

                if t + 1 == p {
                    inline_task = Some(work);
                } else {
                    scope.spawn(work);
                }
            }
            if let Some(work) = inline_task {
                run_once(work);
            }
        });

        // Update persistent `applied` snapshots for every selected world whose cache is live.
        if persistent {
            if let Some(ov) = &mut self.overrides {
                if ov.any_expanded() {
                    for j in 0..n_sel {
                        let w = sel_world(ids, j);
                        if self.current[w] {
                            ov.snapshot_applied(w);
                        }
                    }
                }
            }
        }

        let mut call_cnt = BatchCounters::default();
        for c in &worker_counters {
            call_cnt.add_assign(*c.get());
        }
        self.total_counters.add_assign(call_cnt);
        Ok(self.build_receipt(ids, n_sel, completed_steps, call_cnt))
    }

    // --- Validation helpers ---

    #[inline]
    fn check_world(&self, world: usize) -> Result<(), BatchError> {
        if world >= self.nsim {
            return Err(BatchError::WorldOutOfBounds {
                world,
                nsim: self.nsim,
            });
        }
        Ok(())
    }

    /// Validate `ids` is strictly ascending, duplicate-free, and every element `< nsim`.
    fn validate_ids(&self, ids: Option<&[usize]>) -> Result<usize, BatchError> {
        let Some(slice) = ids else {
            return Ok(self.nsim);
        };
        for (pos, &id) in slice.iter().enumerate() {
            if id >= self.nsim {
                return Err(BatchError::InvalidSubsetIds {
                    position: pos,
                    id,
                    nsim: self.nsim,
                    reason: "world id out of range [0, nsim)",
                });
            }
            if pos > 0 {
                let prev = slice[pos - 1];
                if id == prev {
                    return Err(BatchError::InvalidSubsetIds {
                        position: pos,
                        id,
                        nsim: self.nsim,
                        reason: "duplicate world id",
                    });
                }
                if id < prev {
                    return Err(BatchError::InvalidSubsetIds {
                        position: pos,
                        id,
                        nsim: self.nsim,
                        reason: "world ids must be strictly sorted ascending",
                    });
                }
            }
        }
        Ok(slice.len())
    }

    fn resolve_reset_keys(
        &self,
        ids: Option<&[usize]>,
        n_sel: usize,
        key: ResetKey<'_>,
    ) -> Result<Vec<Option<usize>>, BatchError> {
        match key {
            ResetKey::Default => Ok(vec![None; n_sel]),
            ResetKey::Index(idx) => {
                for j in 0..n_sel {
                    let w = sel_world(ids, j);
                    let nkey = self.models[w].keyframes.len();
                    if idx >= nkey {
                        return Err(BatchError::InvalidKeyframe(format!(
                            "world {w}: keyframe index {idx} out of range (nkey={nkey})"
                        )));
                    }
                }
                Ok(vec![Some(idx); n_sel])
            }
            ResetKey::Name(name) => {
                let mut out = Vec::with_capacity(n_sel);
                for j in 0..n_sel {
                    let w = sel_world(ids, j);
                    let Some(idx) = self.models[w].keyframe_index(name) else {
                        return Err(BatchError::InvalidKeyframe(format!(
                            "world {w}: unknown keyframe `{name}`"
                        )));
                    };
                    out.push(Some(idx));
                }
                Ok(out)
            }
            ResetKey::PerSelected(keys) => {
                if keys.len() != n_sel {
                    return Err(BatchError::InvalidKeyframe(format!(
                        "expected {n_sel} keyframe entries, got {}",
                        keys.len()
                    )));
                }
                for (j, &kopt) in keys.iter().enumerate() {
                    if let Some(idx) = kopt {
                        let w = sel_world(ids, j);
                        let nkey = self.models[w].keyframes.len();
                        if idx >= nkey {
                            return Err(BatchError::InvalidKeyframe(format!(
                                "world {w}: keyframe index {idx} out of range (nkey={nkey})"
                            )));
                        }
                    }
                }
                Ok(keys.to_vec())
            }
        }
    }

    fn validate_rollout_controls(
        &self,
        ids: Option<&[usize]>,
        n_sel: usize,
        n_steps: usize,
        controls: BatchRolloutControls<'_>,
    ) -> Result<(), BatchError> {
        match controls {
            BatchRolloutControls::None => Ok(()),
            BatchRolloutControls::Homogeneous { mask, values } => {
                if !BatchStateMask::USER.contains(mask) {
                    return Err(BatchError::InvalidRolloutControls(format!(
                        "control mask {:#x} must be a subset of BatchStateMask::USER",
                        mask.bits()
                    )));
                }
                let Some(tpl) = &self.template else {
                    return Err(BatchError::InvalidRolloutControls(
                        "use BatchRolloutControls::PerWorld for heterogeneous batches".to_owned(),
                    ));
                };
                let width = tpl.layout.state_size(mask);
                let expected = n_sel
                    .checked_mul(n_steps)
                    .and_then(|v| v.checked_mul(width))
                    .ok_or_else(|| {
                        BatchError::InvalidRolloutControls(
                            "control buffer size overflow".to_owned(),
                        )
                    })?;
                if values.len() != expected {
                    return Err(BatchError::InvalidRolloutControls(format!(
                        "homogeneous control buffer len {} != {} * {} * {}",
                        values.len(),
                        n_sel,
                        n_steps,
                        width
                    )));
                }
                Ok(())
            }
            BatchRolloutControls::PerWorld { mask, rows } => {
                if !BatchStateMask::USER.contains(mask) {
                    return Err(BatchError::InvalidRolloutControls(format!(
                        "control mask {:#x} must be a subset of BatchStateMask::USER",
                        mask.bits()
                    )));
                }
                if rows.len() != n_sel {
                    return Err(BatchError::InvalidRolloutControls(format!(
                        "expected {n_sel} per-world control rows, got {}",
                        rows.len()
                    )));
                }
                for (j, row) in rows.iter().enumerate() {
                    let w = sel_world(ids, j);
                    let width = self.models[w].layout.state_size(mask);
                    let expected = n_steps.checked_mul(width).ok_or_else(|| {
                        BatchError::InvalidRolloutControls("control row size overflow".to_owned())
                    })?;
                    if row.len() != expected {
                        return Err(BatchError::InvalidRolloutControls(format!(
                            "world {w} (pos {j}) control row len {} != {} * {}",
                            row.len(),
                            n_steps,
                            width
                        )));
                    }
                }
                Ok(())
            }
        }
    }

    fn empty_receipt(&self, selected_worlds: usize) -> BatchStepReceipt {
        let (used, peak) = self
            .global_pool
            .as_ref()
            .map_or((0, 0), |gp| (gp.last_used(), gp.peak_used()));
        BatchStepReceipt {
            selected_worlds,
            healthy_worlds: 0,
            failed_worlds: 0,
            cancelled_worlds: 0,
            completed_steps: Vec::new(),
            counters: BatchCounters::default(),
            global_contacts_used: used,
            global_contacts_peak: peak,
        }
    }

    fn build_receipt(
        &self,
        ids: Option<&[usize]>,
        n_sel: usize,
        completed_steps: Vec<usize>,
        counters: BatchCounters,
    ) -> BatchStepReceipt {
        let mut healthy_worlds = 0usize;
        let mut failed_worlds = 0usize;
        let mut cancelled_worlds = 0usize;
        for j in 0..n_sel {
            match &self.statuses[sel_world(ids, j)] {
                WorldStatus::Healthy => healthy_worlds += 1,
                WorldStatus::Failed(_) => failed_worlds += 1,
                WorldStatus::Cancelled => cancelled_worlds += 1,
            }
        }
        let (used, peak) = self
            .global_pool
            .as_ref()
            .map_or((0, 0), |gp| (gp.last_used(), gp.peak_used()));
        BatchStepReceipt {
            selected_worlds: n_sel,
            healthy_worlds,
            failed_worlds,
            cancelled_worlds,
            completed_steps,
            counters,
            global_contacts_used: used,
            global_contacts_peak: peak,
        }
    }
}

enum WorldOpOutcome {
    Healthy {
        completed: usize,
    },
    Failed {
        completed: usize,
        failure: WorldFailure,
    },
    Cancelled {
        completed: usize,
    },
}

#[inline]
fn sel_world(ids: Option<&[usize]>, call_pos: usize) -> usize {
    match ids {
        Some(slice) => slice[call_pos],
        None => call_pos,
    }
}

fn normalized_weights(configured: &[u32], p: usize) -> Vec<u32> {
    let mut w = Vec::with_capacity(p);
    for i in 0..p {
        let raw = configured.get(i).copied().unwrap_or(1);
        w.push(raw.max(1));
    }
    w
}

/// Partition strictly-sorted selected worlds into `p` disjoint contiguous
/// `(call_start..call_end, world_base..world_end)` intervals via `fs_exec::weighted_ranges`.
fn compute_worker_bounds(
    ids: Option<&[usize]>,
    n_sel: usize,
    nsim: usize,
    weights: &[u32],
) -> Vec<WorkerBounds> {
    let p = weights.len();
    let ranges = weighted_ranges(n_sel as u64, weights);
    let mut out = Vec::with_capacity(p);
    let mut cur_world_base = 0usize;
    for t in 0..p {
        let call_start = ranges[t].start as usize;
        let call_end = ranges[t].end as usize;
        let world_end = if t + 1 == p {
            nsim
        } else {
            let mut next_first = nsim;
            for r in &ranges[t + 1..] {
                if r.start < r.end {
                    next_first = sel_world(ids, r.start as usize);
                    break;
                }
            }
            next_first
        };
        out.push(WorkerBounds {
            call_start,
            call_end,
            world_base: cur_world_base,
            world_end,
        });
        cur_world_base = world_end;
    }
    out
}

fn apply_rollout_control(
    controls: BatchRolloutControls<'_>,
    model: &BatchWorldModel,
    data: &mut BatchWorldData,
    call_pos: usize,
    step: usize,
    n_steps: usize,
) {
    match controls {
        BatchRolloutControls::None => {}
        BatchRolloutControls::Homogeneous { mask, values } => {
            let width = model.layout.state_size(mask);
            if width > 0 {
                let start = (call_pos * n_steps + step) * width;
                data.unpack_state(model, mask, &values[start..start + width]);
            }
        }
        BatchRolloutControls::PerWorld { mask, rows } => {
            let width = model.layout.state_size(mask);
            if width > 0 {
                let start = step * width;
                data.unpack_state(model, mask, &rows[call_pos][start..start + width]);
            }
        }
    }
}

fn record_from_data(
    spec: BatchRecordSpec,
    model: &BatchWorldModel,
    data: &BatchWorldData,
    dst: &mut [f64],
) {
    match spec {
        BatchRecordSpec::State(mask) => data.pack_state(mask, dst),
        BatchRecordSpec::Qacc => dst.copy_from_slice(&data.qacc),
        BatchRecordSpec::Xpos => {
            for b in 0..model.nbody {
                let o = 3 * b;
                dst[o] = data.xpos[b][0];
                dst[o + 1] = data.xpos[b][1];
                dst[o + 2] = data.xpos[b][2];
            }
        }
        BatchRecordSpec::Energy => {
            dst[0] = data.energy_pos;
            dst[1] = data.energy_vel;
        }
        BatchRecordSpec::ContactCount => {
            dst[0] = data.ncon as f64;
        }
        BatchRecordSpec::SleepWords => dst.copy_from_slice(&data.sleep),
        BatchRecordSpec::QfrcActuator => dst.copy_from_slice(&data.qfrc_actuator),
    }
}

fn record_from_state_row(
    spec: BatchRecordSpec,
    model: &BatchWorldModel,
    integration_row: &[f64],
    dst: &mut [f64],
) {
    match spec {
        BatchRecordSpec::State(mask) => {
            let mut src_off = 0usize;
            let mut dst_off = 0usize;
            for bit in BatchStateMask::ALL_SINGLE_BITS {
                let len = model.layout.single_bit_len(bit);
                if mask.contains(bit) {
                    dst[dst_off..dst_off + len]
                        .copy_from_slice(&integration_row[src_off..src_off + len]);
                    dst_off += len;
                }
                src_off += len;
            }
        }
        BatchRecordSpec::SleepWords => {
            if let Ok((off, len)) = model.layout.component_range(BatchStateMask::SLEEP) {
                dst.copy_from_slice(&integration_row[off..off + len]);
            } else {
                dst.fill(0.0);
            }
        }
        BatchRecordSpec::Qacc
        | BatchRecordSpec::Xpos
        | BatchRecordSpec::Energy
        | BatchRecordSpec::ContactCount
        | BatchRecordSpec::QfrcActuator => dst.fill(0.0),
    }
}

fn fill_stopped_recorders(
    rec_bufs: &mut [BatchRecordBuffer],
    call_pos: usize,
    step: usize,
    model: &BatchWorldModel,
    last_good: &[f64],
) {
    for rb in rec_bufs.iter_mut() {
        let width = rb.world_widths[call_pos];
        if width == 0 {
            continue;
        }
        let start = rb.world_offsets[call_pos] + step * width;
        if step > 0 {
            let prev = start - width;
            rb.data.copy_within(prev..prev + width, start);
        } else {
            record_from_state_row(
                rb.spec,
                model,
                last_good,
                &mut rb.data[start..start + width],
            );
        }
    }
}
