//! Simulation telemetry, warning ledgers, branching checkpoint history, and
//! deterministic real-time step pacing (MuJoCo Studio M7: `mjSolverStat`,
//! `mjWarningStat`, `mjTimerStat`, `SimHistory`, `StepControl`).
//!
//! All types are backend- and clock-agnostic so they work identically in native
//! servers, headless RL trainers, and `wasm32` browser studios.
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, zero FMA (`.mul_add`), zero `HashMap`/`HashSet`.
//! - Uses `fs_math::det::{exp, ln, sqrt, cos}` and an explicit caller-owned
//!   SplitMix64 PRNG for Ornstein–Uhlenbeck control noise (never global state).

#![forbid(unsafe_code)]

use core::fmt;
use fs_math::det;

/// Refusal errors for telemetry, history buffers, and step pacing.
#[derive(Clone, Debug, PartialEq)]
pub enum TelemetryError {
    /// Invalid numeric parameter (non-finite or out of valid domain).
    InvalidParameter {
        /// Diagnostic field name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Invalid structural capacity or configuration.
    InvalidConfiguration {
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Slice length mismatch.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
}

impl fmt::Display for TelemetryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid telemetry parameter {field}={value}")
            }
            Self::InvalidConfiguration { reason } => {
                write!(f, "invalid telemetry configuration: {reason}")
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field}: expected length {expected}, got {actual}"),
        }
    }
}

impl std::error::Error for TelemetryError {}

// ---------------------------------------------------------------------------
// Per-iteration solver telemetry & warning / timer counters
// ---------------------------------------------------------------------------

/// Per-iteration constraint solver telemetry record (MuJoCo `mjSolverStat`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolverStat {
    /// Cost reduction achieved on this iteration (scaled by inertia).
    pub improvement: f64,
    /// Gradient norm `‖g‖` (for primal Newton/CG) or residual norm (for PGS).
    pub gradient: f64,
    /// Directional derivative along the line-search step.
    pub lineslope: f64,
    /// Number of active constraints at the end of this iteration.
    pub nactive: u32,
    /// Number of active-set membership changes on this iteration.
    pub nchange: u32,
    /// Number of cost/gradient evaluations performed in line search.
    pub neval: u32,
    /// Number of incremental Cholesky rank-1 updates/downdates performed.
    pub nupdate: u32,
}

/// Canonical simulation runtime warning classes (MuJoCo `mjtWarning`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum WarningKind {
    /// Singular or near-singular mass/inertia matrix.
    Inertia = 0,
    /// Contact buffer reached capacity and dropped candidate contacts.
    ContactFull = 1,
    /// Constraint row buffer reached capacity.
    ConstraintFull = 2,
    /// Non-finite or huge generalized position `qpos`.
    BadQpos = 3,
    /// Non-finite or huge generalized velocity `qvel`.
    BadQvel = 4,
    /// Non-finite or huge generalized acceleration `qacc`.
    BadQacc = 5,
    /// Solver or integrator diverged / exceeded numerical safety bounds.
    Diverged = 6,
}

impl WarningKind {
    /// Total number of canonical warning classes.
    pub const COUNT: usize = 7;

    /// All warning kinds in canonical index order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Inertia,
        Self::ContactFull,
        Self::ConstraintFull,
        Self::BadQpos,
        Self::BadQvel,
        Self::BadQacc,
        Self::Diverged,
    ];

    /// Whether this warning indicates numerical state divergence (matches MuJoCo
    /// `StepControl`'s auto-pause triggers).
    #[must_use]
    pub const fn is_divergence(self) -> bool {
        matches!(
            self,
            Self::BadQpos | Self::BadQvel | Self::BadQacc | Self::Diverged
        )
    }
}

/// Accumulated warning counter for one [`WarningKind`] (MuJoCo `mjWarningStat`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarningStat {
    /// Last diagnostic payload (e.g. offending DOF, link, or contact index).
    pub last_info: i64,
    /// Total number of times this warning fired since last clear.
    pub number: u64,
}

/// Fixed-size zero-allocation ledger tracking all 7 canonical simulation warnings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarningLedger {
    stats: [WarningStat; WarningKind::COUNT],
}

impl WarningLedger {
    /// Create a cleared warning ledger.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stats: [WarningStat {
                last_info: 0,
                number: 0,
            }; WarningKind::COUNT],
        }
    }

    /// Record one warning occurrence with auxiliary index/code `info`.
    pub fn record(&mut self, kind: WarningKind, info: i64) {
        let slot = &mut self.stats[kind as usize];
        slot.last_info = info;
        slot.number = slot.number.saturating_add(1);
    }

    /// Inspect the counter for a specific [`WarningKind`].
    #[must_use]
    pub const fn get(&self, kind: WarningKind) -> WarningStat {
        self.stats[kind as usize]
    }

    /// Total warning occurrences across all classes.
    #[must_use]
    pub fn total_count(&self) -> u64 {
        let mut sum = 0u64;
        for s in &self.stats {
            sum = sum.saturating_add(s.number);
        }
        sum
    }

    /// Whether any divergence warning (`BadQpos`, `BadQvel`, `BadQacc`, `Diverged`) fired.
    #[must_use]
    pub fn any_diverged(&self) -> bool {
        self.stats[WarningKind::BadQpos as usize].number > 0
            || self.stats[WarningKind::BadQvel as usize].number > 0
            || self.stats[WarningKind::BadQacc as usize].number > 0
            || self.stats[WarningKind::Diverged as usize].number > 0
    }

    /// Reset all counters to zero.
    pub fn clear(&mut self) {
        self.stats = [WarningStat {
            last_info: 0,
            number: 0,
        }; WarningKind::COUNT];
    }
}

/// Accumulated timing bucket for one simulation pipeline stage (MuJoCo `mjTimerStat`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimerStat {
    /// Cumulative elapsed duration `[s]`.
    pub duration_s: f64,
    /// Number of recorded samples.
    pub number: u64,
}

impl TimerStat {
    /// Record one sample duration `duration_s >= 0` (ignores negative/non-finite inputs).
    pub fn record(&mut self, duration_s: f64) {
        if duration_s.is_finite() && duration_s >= 0.0 {
            self.duration_s += duration_s;
            self.number = self.number.saturating_add(1);
        }
    }

    /// Mean duration `[s]` across recorded samples, or `0.0` if empty.
    #[must_use]
    pub fn mean_s(&self) -> f64 {
        if self.number == 0 {
            0.0
        } else {
            self.duration_s / (self.number as f64)
        }
    }
}

/// Canonical simulation pipeline stage buckets (MuJoCo `mjtTimer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum TimerStage {
    /// Full step (`step`).
    Step = 0,
    /// Forward dynamics (`forward`).
    Forward = 1,
    /// Inverse dynamics (`inverse`).
    Inverse = 2,
    /// Position-stage kinematics & collision.
    Position = 3,
    /// Velocity-stage twists & bias forces.
    Velocity = 4,
    /// Actuation & control evaluation.
    Actuation = 5,
    /// Constraint & contact solver.
    Constraint = 6,
    /// Broad-phase + narrow-phase collision detection.
    Collision = 7,
    /// Smooth inertia factorization & mass solves.
    MassFactor = 8,
    /// Passive forces (springs, dampers, tendons, fluid).
    Passive = 9,
    /// Sensor bank evaluation.
    Sensors = 10,
}

impl TimerStage {
    /// Number of canonical timer buckets.
    pub const COUNT: usize = 11;
}

/// Fixed-size zero-allocation stage profiler ledger.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimerLedger {
    buckets: [TimerStat; TimerStage::COUNT],
}

impl TimerLedger {
    /// Create a zeroed timer ledger.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buckets: [TimerStat {
                duration_s: 0.0,
                number: 0,
            }; TimerStage::COUNT],
        }
    }

    /// Record one timing sample in `stage`.
    pub fn record(&mut self, stage: TimerStage, duration_s: f64) {
        self.buckets[stage as usize].record(duration_s);
    }

    /// Inspect accumulated statistics for `stage`.
    #[must_use]
    pub const fn get(&self, stage: TimerStage) -> TimerStat {
        self.buckets[stage as usize]
    }

    /// Reset all buckets to zero.
    pub fn clear(&mut self) {
        self.buckets = [TimerStat {
            duration_s: 0.0,
            number: 0,
        }; TimerStage::COUNT];
    }
}

// ---------------------------------------------------------------------------
// O(1) Byte-Budgeted Branching Simulation History (`SimHistory<T>`)
// ---------------------------------------------------------------------------

/// Default maximum checkpoint entries retained in [`SimHistory`].
pub const DEFAULT_MAX_HISTORY_ENTRIES: usize = 2_000;

/// Default byte budget for [`SimHistory`] (`100 MiB`, matching MuJoCo Studio).
pub const DEFAULT_MAX_HISTORY_BYTES: usize = 100 * 1024 * 1024;

/// Byte-budgeted `O(1)` ring-buffer branching timeline for simulation checkpoints
/// (MuJoCo Studio `SimHistory`).
///
/// Supports negative offsets `offset ∈ [-(len - 1), 0]` where `0` is the latest recorded
/// state and `-k` is `k` steps in the past. Calling [`Self::push`] while scrubbed to a
/// past offset `offset < 0` discards the future tail `[offset + 1 ..= 0]` in **`O(1)`**
/// time (with zero copying of older checkpoints) and begins a new timeline branch.
#[derive(Clone, Debug)]
pub struct SimHistory<T> {
    slots: Vec<Option<T>>,
    /// Index where the next `push` writes when `offset == 0`.
    cursor: usize,
    /// Current scrubbed offset in `[-(size - 1), 0]` (always `0` when `size == 0`).
    offset: isize,
    /// Number of valid states currently stored (`0..=capacity`).
    size: usize,
}

impl<T> SimHistory<T> {
    /// Create a history buffer capped by both `max_entries` and
    /// `max_bytes / estimated_entry_bytes`.
    ///
    /// # Errors
    /// Refuses `max_entries == 0`, `max_bytes == 0`, or `estimated_entry_bytes == 0`,
    /// or a byte budget smaller than a single checkpoint.
    pub fn new(
        max_entries: usize,
        max_bytes: usize,
        estimated_entry_bytes: usize,
    ) -> Result<Self, TelemetryError> {
        if max_entries == 0 {
            return Err(TelemetryError::InvalidConfiguration {
                reason: "SimHistory max_entries must be >= 1",
            });
        }
        if max_bytes == 0 || estimated_entry_bytes == 0 {
            return Err(TelemetryError::InvalidConfiguration {
                reason: "SimHistory max_bytes and estimated_entry_bytes must be >= 1",
            });
        }
        let byte_cap = max_bytes / estimated_entry_bytes;
        if byte_cap == 0 {
            return Err(TelemetryError::InvalidConfiguration {
                reason: "SimHistory byte budget cannot fit even one checkpoint",
            });
        }
        let capacity = max_entries.min(byte_cap);
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, || None);
        Ok(Self {
            slots,
            cursor: 0,
            offset: 0,
            size: 0,
        })
    }

    /// Maximum number of checkpoints retained before overwriting the oldest entry.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Number of checkpoints currently stored.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.size
    }

    /// Whether no checkpoints are stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Currently active scrub offset (`0` = head, `-k` = `k` steps before head).
    #[must_use]
    pub const fn offset(&self) -> isize {
        self.offset
    }

    /// Clear all stored checkpoints and reset offset to `0`.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.cursor = 0;
        self.offset = 0;
        self.size = 0;
    }

    fn slot_index_for_clamped_offset(&self, clamped_offset: isize) -> Option<usize> {
        if self.size == 0 {
            return None;
        }
        let cap = self.slots.len();
        let back = (-clamped_offset) as usize;
        // Latest written slot is `(cursor + cap - 1) % cap`; step `back` further behind it.
        Some((self.cursor + cap - 1 + cap - (back % cap)) % cap)
    }

    /// Clamp a requested offset to the valid range `[-(len - 1), 0]` (or `0` when empty).
    #[must_use]
    pub fn clamp_offset(&self, offset: isize) -> isize {
        if self.size == 0 {
            0
        } else {
            let min_off = 1 - (self.size as isize);
            offset.clamp(min_off, 0)
        }
    }

    /// Scrub the active timeline offset to `offset` (clamped to `[-(len - 1), 0]`) and
    /// return a shared reference to the checkpoint at that offset.
    ///
    /// Future calls to [`Self::push`] branch cleanly from this offset unless you scrub
    /// back to `set_offset(0)` first.
    pub fn set_offset(&mut self, offset: isize) -> Option<&T> {
        self.offset = self.clamp_offset(offset);
        let idx = self.slot_index_for_clamped_offset(self.offset)?;
        self.slots[idx].as_ref()
    }

    /// Peek at any offset without moving the active scrub cursor.
    #[must_use]
    pub fn peek_offset(&self, offset: isize) -> Option<&T> {
        let clamped = self.clamp_offset(offset);
        let idx = self.slot_index_for_clamped_offset(clamped)?;
        self.slots[idx].as_ref()
    }

    /// Return a shared reference to the checkpoint at the current scrub offset.
    #[must_use]
    pub fn current(&self) -> Option<&T> {
        let idx = self.slot_index_for_clamped_offset(self.offset)?;
        self.slots[idx].as_ref()
    }

    /// Record a new checkpoint at the head of the timeline in `O(1)` time.
    ///
    /// If the history cursor is currently scrubbed into the past (`offset < 0`), all
    /// states newer than `offset` are discarded in `O(1)` time and `state` becomes the
    /// new head (`offset = 0`) of the branched timeline.
    pub fn push(&mut self, state: T) -> &T {
        let cap = self.slots.len();
        if self.offset < 0 && self.size > 0 {
            let discard = (-self.offset) as usize;
            let active_idx = self
                .slot_index_for_clamped_offset(self.offset)
                .expect("non-empty history has valid slot");
            // Drop discarded future entries so their memory is freed promptly.
            for k in 1..=discard {
                let drop_idx = (active_idx + k) % cap;
                self.slots[drop_idx] = None;
            }
            self.size = self.size.saturating_sub(discard);
            self.cursor = (active_idx + 1) % cap;
            self.offset = 0;
        }
        let write_idx = self.cursor;
        self.slots[write_idx] = Some(state);
        self.cursor = (write_idx + 1) % cap;
        if self.size < cap {
            self.size += 1;
        }
        self.offset = 0;
        self.slots[write_idx]
            .as_ref()
            .expect("slot just populated")
    }
}

// ---------------------------------------------------------------------------
// Real-Time Step Pacemaker & Ornstein–Uhlenbeck Control Noise (`StepControl`)
// ---------------------------------------------------------------------------

/// Running vs paused playback state for [`StepControl`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseState {
    /// Simulation advances paced to the target real-time speed percentage.
    Running,
    /// Simulation is paused; only `forward_fn` runs unless a single step is requested.
    Paused,
}

/// Outcome returned by one frame call to [`StepControl::advance_with_clock`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepControlStatus {
    /// Frame budget completed normally while running (or single-stepped).
    Ok,
    /// Simulation remained paused (`forward_fn` refreshed derived kinematics/sensors).
    Paused,
    /// A step reported numerical divergence (auto-paused when configured).
    Diverged,
    /// Simulation time moved backward, indicating an upstream auto-reset.
    AutoReset,
}

/// Per-step feedback returned by the caller's step closure into [`StepControl`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepAdvanceSample {
    /// Updated simulation time `t_next` `[s]` after the step.
    pub next_sim_time_s: f64,
    /// Whether this step triggered a divergence warning.
    pub diverged: bool,
}

/// Configuration for [`StepControl`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepControlConfig {
    /// Target playback speed in percent of real time (`100.0` = 1× real time, clamped to `[0.001, 100.0]`).
    pub speed_percent: f64,
    /// Maximum wall-vs-sim misalignment `[s]` before triggering a resync (default `0.1 s`).
    pub sync_misalign_s: f64,
    /// Maximum CPU wall time spent stepping inside a single render frame `[s]` (default `0.012 s` = 70% of 60 Hz).
    pub max_frame_cpu_s: f64,
    /// Hard cap on substeps per frame to prevent spiral-of-death (default `128`).
    pub max_steps_per_frame: usize,
    /// Automatically pause when a step reports divergence (default `true`).
    pub auto_pause_on_divergence: bool,
}

impl Default for StepControlConfig {
    fn default() -> Self {
        Self {
            speed_percent: 100.0,
            sync_misalign_s: 0.1,
            max_frame_cpu_s: 0.012,
            max_steps_per_frame: 128,
            auto_pause_on_divergence: true,
        }
    }
}

impl StepControlConfig {
    /// Validate configuration invariants.
    ///
    /// # Errors
    /// Refuses non-finite or non-positive parameters.
    pub fn validate(&self) -> Result<(), TelemetryError> {
        if !self.speed_percent.is_finite() || self.speed_percent <= 0.0 {
            return Err(TelemetryError::InvalidParameter {
                field: "speed_percent",
                value: self.speed_percent,
            });
        }
        if !self.sync_misalign_s.is_finite() || self.sync_misalign_s <= 0.0 {
            return Err(TelemetryError::InvalidParameter {
                field: "sync_misalign_s",
                value: self.sync_misalign_s,
            });
        }
        if !self.max_frame_cpu_s.is_finite() || self.max_frame_cpu_s <= 0.0 {
            return Err(TelemetryError::InvalidParameter {
                field: "max_frame_cpu_s",
                value: self.max_frame_cpu_s,
            });
        }
        if self.max_steps_per_frame == 0 {
            return Err(TelemetryError::InvalidConfiguration {
                reason: "max_steps_per_frame must be >= 1",
            });
        }
        Ok(())
    }
}

/// Summary report emitted by [`StepControl::advance_with_clock`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepControlReport {
    /// Terminal frame status.
    pub status: StepControlStatus,
    /// Number of simulation steps executed during this frame.
    pub steps_executed: usize,
    /// Whether the wall-vs-sim sync anchor was reset on this frame.
    pub resynced: bool,
    /// Most recently measured effective real-time speed percentage.
    pub speed_measured_percent: f64,
}

/// Deterministic real-time step pacemaker (MuJoCo Studio `StepControl`).
#[derive(Clone, Debug, PartialEq)]
pub struct StepControl {
    config: StepControlConfig,
    pause_state: PauseState,
    single_step_pending: bool,
    synced: bool,
    force_sync: bool,
    sync_cpu_s: f64,
    sync_sim_s: f64,
    speed_measured_percent: f64,
}

impl StepControl {
    /// Construct a new [`StepControl`] in the [`PauseState::Running`] state.
    ///
    /// # Errors
    /// Refuses invalid configuration parameters.
    pub fn new(config: StepControlConfig) -> Result<Self, TelemetryError> {
        config.validate()?;
        let clamped_speed = config.speed_percent.clamp(0.001, 100.0);
        Ok(Self {
            config: StepControlConfig {
                speed_percent: clamped_speed,
                ..config
            },
            pause_state: PauseState::Running,
            single_step_pending: false,
            synced: false,
            force_sync: true,
            sync_cpu_s: 0.0,
            sync_sim_s: 0.0,
            speed_measured_percent: clamped_speed,
        })
    }

    /// Current playback pause state.
    #[must_use]
    pub const fn pause_state(&self) -> PauseState {
        self.pause_state
    }

    /// Set playback pause state. Resuming forces a clean sync anchor on the next frame.
    pub fn set_pause_state(&mut self, state: PauseState) {
        if self.pause_state != state {
            self.pause_state = state;
            self.force_sync = true;
        }
    }

    /// Queue a single simulation step while paused.
    pub fn request_single_step(&mut self) {
        self.single_step_pending = true;
    }

    /// Update target playback speed percentage (clamped to `[0.001, 100.0]`) and force resync.
    ///
    /// # Errors
    /// Refuses non-finite or non-positive percentages.
    pub fn set_speed_percent(&mut self, speed_percent: f64) -> Result<(), TelemetryError> {
        if !speed_percent.is_finite() || speed_percent <= 0.0 {
            return Err(TelemetryError::InvalidParameter {
                field: "speed_percent",
                value: speed_percent,
            });
        }
        self.config.speed_percent = speed_percent.clamp(0.001, 100.0);
        self.force_sync = true;
        Ok(())
    }

    /// Target playback speed percentage.
    #[must_use]
    pub const fn speed_percent(&self) -> f64 {
        self.config.speed_percent
    }

    /// Most recently measured effective playback speed percentage.
    #[must_use]
    pub const fn speed_measured_percent(&self) -> f64 {
        self.speed_measured_percent
    }

    /// Force a wall-vs-simulation resync on the next [`Self::advance_with_clock`] call
    /// (e.g. after restoring a checkpoint from [`SimHistory`]).
    pub fn mark_resync(&mut self) {
        self.force_sync = true;
    }

    /// Advance the simulation for one host/render frame using a caller-supplied monotonic
    /// clock `clock_s` (returning wall seconds), `step_fn` (advancing one physics step),
    /// and `forward_fn` (refreshing derived kinematics/sensors when paused).
    ///
    /// # Errors
    /// Refuses non-finite `sim_time_s` or non-finite clock readings.
    pub fn advance_with_clock<C, S, F>(
        &mut self,
        sim_time_s: f64,
        mut clock_s: C,
        mut step_fn: S,
        mut forward_fn: F,
    ) -> Result<StepControlReport, TelemetryError>
    where
        C: FnMut() -> f64,
        S: FnMut() -> StepAdvanceSample,
        F: FnMut(),
    {
        if !sim_time_s.is_finite() {
            return Err(TelemetryError::InvalidParameter {
                field: "sim_time_s",
                value: sim_time_s,
            });
        }

        if self.pause_state == PauseState::Paused {
            self.force_sync = true;
            if !self.single_step_pending {
                forward_fn();
                return Ok(StepControlReport {
                    status: StepControlStatus::Paused,
                    steps_executed: 0,
                    resynced: false,
                    speed_measured_percent: self.speed_measured_percent,
                });
            }
            self.single_step_pending = false;
            let sample = step_fn();
            let status = if sample.diverged {
                StepControlStatus::Diverged
            } else if sample.next_sim_time_s < sim_time_s {
                StepControlStatus::AutoReset
            } else {
                StepControlStatus::Ok
            };
            return Ok(StepControlReport {
                status,
                steps_executed: 1,
                resynced: true,
                speed_measured_percent: self.speed_measured_percent,
            });
        }

        let start_cpu = clock_s();
        if !start_cpu.is_finite() {
            return Err(TelemetryError::InvalidParameter {
                field: "clock_s",
                value: start_cpu,
            });
        }
        let slowdown = 100.0 / self.config.speed_percent.clamp(0.001, 100.0);
        let mut cur_sim = sim_time_s;
        let elapsed_cpu_0 = start_cpu - self.sync_cpu_s;
        let elapsed_sim_0 = cur_sim - self.sync_sim_s;

        let resync = self.force_sync
            || !self.synced
            || elapsed_cpu_0 < 0.0
            || elapsed_sim_0 < 0.0
            || (elapsed_cpu_0 / slowdown - elapsed_sim_0).abs() > self.config.sync_misalign_s;

        if resync {
            self.force_sync = false;
            self.synced = true;
            self.sync_cpu_s = start_cpu;
            self.sync_sim_s = cur_sim;
        }

        let mut steps_executed = 0usize;
        let mut measured = false;

        loop {
            if !resync {
                if steps_executed >= self.config.max_steps_per_frame {
                    break;
                }
                let now_cpu = clock_s();
                if !now_cpu.is_finite() {
                    return Err(TelemetryError::InvalidParameter {
                        field: "clock_s",
                        value: now_cpu,
                    });
                }
                let elapsed_cpu = now_cpu - self.sync_cpu_s;
                let elapsed_sim = cur_sim - self.sync_sim_s;

                if elapsed_sim * slowdown >= elapsed_cpu {
                    break;
                }
                if now_cpu - start_cpu >= self.config.max_frame_cpu_s {
                    break;
                }
                if !measured && elapsed_sim > 0.0 && elapsed_cpu > 0.0 {
                    let measured_slowdown = elapsed_cpu / elapsed_sim;
                    self.speed_measured_percent = 100.0 / measured_slowdown;
                    measured = true;
                }
            }

            let prev_sim = cur_sim;
            let sample = step_fn();
            steps_executed += 1;
            cur_sim = sample.next_sim_time_s;

            if sample.diverged {
                if self.config.auto_pause_on_divergence {
                    self.set_pause_state(PauseState::Paused);
                }
                return Ok(StepControlReport {
                    status: StepControlStatus::Diverged,
                    steps_executed,
                    resynced: resync,
                    speed_measured_percent: self.speed_measured_percent,
                });
            }
            if cur_sim < prev_sim {
                self.force_sync = true;
                return Ok(StepControlReport {
                    status: StepControlStatus::AutoReset,
                    steps_executed,
                    resynced: resync,
                    speed_measured_percent: self.speed_measured_percent,
                });
            }
            if resync {
                break;
            }
        }

        Ok(StepControlReport {
            status: StepControlStatus::Ok,
            steps_executed,
            resynced: resync,
            speed_measured_percent: self.speed_measured_percent,
        })
    }
}

/// Deterministic caller-owned SplitMix64 Gaussian PRNG for [`inject_ou_control_noise`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OuNoiseRng {
    state: u64,
}

impl OuNoiseRng {
    /// Seed a deterministic PRNG stream.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample strictly inside `(0, 1)`.
    fn next_open_unit(&mut self) -> f64 {
        // Use 53 high bits shifted by 0.5 ULP so neither 0.0 nor 1.0 can occur.
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal sample `N(0, 1)` via deterministic Box–Muller transform.
    #[must_use]
    pub fn next_standard_normal(&mut self) -> f64 {
        let u1 = self.next_open_unit();
        let u2 = self.next_open_unit();
        let r = det::sqrt(-2.0 * det::ln(u1));
        r * det::cos(core::f64::consts::TAU * u2)
    }
}

/// Apply discrete-time Ornstein–Uhlenbeck exploration noise in-place to an actuator
/// control vector `ctrl` (MuJoCo Studio `StepControl::InjectNoise`):
///
/// `rate = exp(-dt_s / rate_s)`, `scale = std_dev * sqrt(1 - rate²)`,
/// `u_next = rate * u + (1 - rate) * midpoint + scale * halfrange * z`,
/// clipped to `ctrl_ranges[i]` whenever bounded.
///
/// # Errors
/// Refuses non-positive `dt_s` or `rate_s`, negative/non-finite `std_dev`, invalid bounds,
/// or mismatched slice lengths.
pub fn inject_ou_control_noise(
    ctrl: &mut [f64],
    ctrl_ranges: &[Option<[f64; 2]>],
    dt_s: f64,
    std_dev: f64,
    rate_s: f64,
    rng: &mut OuNoiseRng,
) -> Result<(), TelemetryError> {
    if ctrl.len() != ctrl_ranges.len() {
        return Err(TelemetryError::LengthMismatch {
            field: "ctrl_ranges",
            expected: ctrl.len(),
            actual: ctrl_ranges.len(),
        });
    }
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(TelemetryError::InvalidParameter {
            field: "dt_s",
            value: dt_s,
        });
    }
    if !std_dev.is_finite() || std_dev < 0.0 {
        return Err(TelemetryError::InvalidParameter {
            field: "std_dev",
            value: std_dev,
        });
    }
    if std_dev == 0.0 {
        return Ok(());
    }
    if !rate_s.is_finite() || rate_s <= 0.0 {
        return Err(TelemetryError::InvalidParameter {
            field: "rate_s",
            value: rate_s,
        });
    }
    let rate = det::exp(-dt_s / rate_s);
    let one_minus_r2 = (1.0 - rate * rate).max(0.0);
    let scale = std_dev * det::sqrt(one_minus_r2);

    for (u, range) in ctrl.iter_mut().zip(ctrl_ranges.iter()) {
        if !u.is_finite() {
            return Err(TelemetryError::InvalidParameter {
                field: "ctrl",
                value: *u,
            });
        }
        let (midpoint, halfrange, bounds) = match *range {
            Some([lo, hi]) => {
                if !lo.is_finite() || !hi.is_finite() || lo > hi {
                    return Err(TelemetryError::InvalidConfiguration {
                        reason: "ctrl_range must satisfy finite lo <= hi",
                    });
                }
                (0.5 * (lo + hi), 0.5 * (hi - lo), Some((lo, hi)))
            }
            None => (0.0, 1.0, None),
        };
        let mut next = rate * (*u) + (1.0 - rate) * midpoint + scale * halfrange * rng.next_standard_normal();
        if let Some((lo, hi)) = bounds {
            next = next.clamp(lo, hi);
        }
        *u = next;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_history_ring_wraparound_scrub_and_o1_branching() {
        // Byte budget caps 100 entries down to 4 (400 / 100 = 4).
        let mut h: SimHistory<i32> = SimHistory::new(100, 450, 100).unwrap();
        assert_eq!(h.capacity(), 4);
        assert!(h.is_empty());
        assert_eq!(h.current(), None);

        // Push 6 states -> wraps cleanly, retaining [2, 3, 4, 5].
        for i in 0..6 {
            h.push(i);
        }
        assert_eq!(h.len(), 4);
        assert_eq!(h.offset(), 0);
        assert_eq!(h.current(), Some(&5));
        assert_eq!(h.peek_offset(-1), Some(&4));
        assert_eq!(h.peek_offset(-2), Some(&3));
        assert_eq!(h.peek_offset(-3), Some(&2));
        // Clamped past oldest entry -> returns oldest (2).
        assert_eq!(h.peek_offset(-99), Some(&2));

        // Scrub back to -2 (value 3) and branch by pushing 100.
        assert_eq!(h.set_offset(-2), Some(&3));
        assert_eq!(h.offset(), -2);
        h.push(100);
        // Timeline is now [2, 3, 100]: size=3, offset=0.
        assert_eq!(h.len(), 3);
        assert_eq!(h.offset(), 0);
        assert_eq!(h.current(), Some(&100));
        assert_eq!(h.peek_offset(-1), Some(&3));
        assert_eq!(h.peek_offset(-2), Some(&2));
        assert_eq!(h.peek_offset(-3), Some(&2));
    }

    #[test]
    fn step_control_pacemaker_pause_single_step_divergence_and_budget_cap() {
        let cfg = StepControlConfig {
            speed_percent: 100.0,
            sync_misalign_s: 0.1,
            max_frame_cpu_s: 0.012,
            max_steps_per_frame: 10,
            auto_pause_on_divergence: true,
        };
        let mut sc = StepControl::new(cfg).unwrap();
        let mut sim_t = 0.0_f64;
        let dt = 0.002_f64;
        let wall_t = core::cell::Cell::new(10.0_f64);
        let mut fwd_calls = 0usize;

        // First running frame resyncs and takes exactly 1 step.
        let r0 = sc
            .advance_with_clock(
                sim_t,
                || wall_t.get(),
                || {
                    sim_t += dt;
                    StepAdvanceSample {
                        next_sim_time_s: sim_t,
                        diverged: false,
                    }
                },
                || fwd_calls += 1,
            )
            .unwrap();
        assert_eq!(r0.status, StepControlStatus::Ok);
        assert!(r0.resynced);
        assert_eq!(r0.steps_executed, 1);

        // Advance wall clock by 10 ms (5 steps of 2 ms); step takes 0.5 ms CPU each.
        wall_t.set(wall_t.get() + 0.010);
        let r1 = sc
            .advance_with_clock(
                sim_t,
                || wall_t.get(),
                || {
                    wall_t.set(wall_t.get() + 0.0005);
                    sim_t += dt;
                    StepAdvanceSample {
                        next_sim_time_s: sim_t,
                        diverged: false,
                    }
                },
                || fwd_calls += 1,
            )
            .unwrap();
        assert_eq!(r1.status, StepControlStatus::Ok);
        assert!(!r1.resynced);
        assert!(r1.steps_executed >= 4 && r1.steps_executed <= 10);

        // Pause -> forward_fn runs, 0 steps executed.
        sc.set_pause_state(PauseState::Paused);
        let r_pause = sc
            .advance_with_clock(
                sim_t,
                || wall_t.get(),
                || unreachable!("must not step while paused"),
                || fwd_calls += 1,
            )
            .unwrap();
        assert_eq!(r_pause.status, StepControlStatus::Paused);
        assert_eq!(r_pause.steps_executed, 0);
        assert_eq!(fwd_calls, 1);

        // Single-step while paused -> runs exactly 1 step, stays paused next frame.
        sc.request_single_step();
        let r_ss = sc
            .advance_with_clock(
                sim_t,
                || wall_t.get(),
                || {
                    sim_t += dt;
                    StepAdvanceSample {
                        next_sim_time_s: sim_t,
                        diverged: false,
                    }
                },
                || fwd_calls += 1,
            )
            .unwrap();
        assert_eq!(r_ss.status, StepControlStatus::Ok);
        assert_eq!(r_ss.steps_executed, 1);
        assert_eq!(sc.pause_state(), PauseState::Paused);

        // Divergence while running auto-pauses immediately.
        sc.set_pause_state(PauseState::Running);
        let r_div = sc
            .advance_with_clock(
                sim_t,
                || wall_t.get(),
                || StepAdvanceSample {
                    next_sim_time_s: sim_t + dt,
                    diverged: true,
                },
                || fwd_calls += 1,
            )
            .unwrap();
        assert_eq!(r_div.status, StepControlStatus::Diverged);
        assert_eq!(sc.pause_state(), PauseState::Paused);
    }

    #[test]
    fn warning_ledger_timer_ledger_and_ou_noise_stationary_distribution() {
        let mut wl = WarningLedger::new();
        assert!(!wl.any_diverged());
        wl.record(WarningKind::ContactFull, 128);
        assert!(!wl.any_diverged());
        assert_eq!(wl.get(WarningKind::ContactFull).last_info, 128);
        wl.record(WarningKind::BadQacc, 7);
        assert!(wl.any_diverged());
        assert_eq!(wl.total_count(), 2);
        wl.clear();
        assert!(!wl.any_diverged());
        assert_eq!(wl.total_count(), 0);

        let mut tl = TimerLedger::new();
        tl.record(TimerStage::Constraint, 0.002);
        tl.record(TimerStage::Constraint, 0.004);
        assert!((tl.get(TimerStage::Constraint).mean_s() - 0.003).abs() < 1.0e-15);

        // Verify Ornstein-Uhlenbeck stationary variance matches std_dev^2 * halfrange^2
        // and respects control bounds strictly, deterministically across identical seeds.
        let mut rng_a = OuNoiseRng::new(0xDEAD_BEEF_CAFE_BABEu64);
        let mut rng_b = OuNoiseRng::new(0xDEAD_BEEF_CAFE_BABEu64);
        let mut u_a = [0.0, 2.0];
        let mut u_b = [0.0, 2.0];
        let ranges = [None, Some([1.0, 3.0])]; // midpoint=2.0, halfrange=1.0
        let mut sum_sq = 0.0;
        let n_steps = 4000usize;
        for _ in 0..n_steps {
            inject_ou_control_noise(&mut u_a, &ranges, 0.01, 0.25, 0.05, &mut rng_a).unwrap();
            inject_ou_control_noise(&mut u_b, &ranges, 0.01, 0.25, 0.05, &mut rng_b).unwrap();
            assert_eq!(u_a, u_b, "OU noise must be bit-reproducible");
            assert!(u_a[1] >= 1.0 && u_a[1] <= 3.0, "bounded ctrl must stay in range");
            sum_sq += u_a[0] * u_a[0];
        }
        let emp_std = det::sqrt(sum_sq / (n_steps as f64));
        assert!(
            (emp_std - 0.25).abs() < 0.03,
            "OU stationary std must match 0.25, got {emp_std}"
        );
    }
}
