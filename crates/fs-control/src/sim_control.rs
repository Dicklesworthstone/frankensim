//! Interactive robotics simulation timeline & stepping primitives (Round-2 M7,
//! inspired by MuJoCo Studio `sim_history` and `step_control`):
//!
//! 1. [`SimHistory`]: byte-budgeted `O(1)` ring buffer of full simulation state
//!    snapshots with instant scrub-back/scrub-forward and **branch-on-resume**
//!    (resuming from an earlier scrubbed frame truncates the superseded future
//!    branch in `O(1)` with zero reallocations).
//! 2. [`StepControl`]: deterministic real-time step pacer with `12 ms` default
//!    wall-frame cap (preventing browser/WASM spiral-of-death), speed scaling,
//!    single-step / pause / resume controls, and automatic divergence latch
//!    ([`DivergenceReason`]).
//! 3. [`OuControlNoise`]: exact discrete-time Ornstein–Uhlenbeck exploration
//!    noise generator (`x_{k+1} = exp(-dt/τ) x_k + σ sqrt(1 - exp(-2 dt/τ)) z_k`)
//!    driven by a deterministic SplitMix64 + Box–Muller PRNG (`fs_math::det`,
//!    zero external RNG dependencies, cross-ISA reproducible).
//! 4. [`SolverStat`] & [`WarningStat`]: lightweight per-iteration solver and
//!    runtime warning telemetry structs suitable for Studio/WASM HUD overlays.
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, `wasm32`-clean, zero `.mul_add` / FMA, zero `HashMap`.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;

use fs_math::det;

/// Default maximum wall-clock frame delta consumed per render tick (`12 ms`).
pub const DEFAULT_MAX_WALL_DT_S: f64 = 0.012;

/// Refusal errors for [`SimHistory`], [`StepControl`], and [`OuControlNoise`].
#[derive(Clone, Debug, PartialEq)]
pub enum SimControlError {
    /// Invalid configuration parameter.
    InvalidParameter {
        /// Parameter name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Invalid buffer size or zero frame width/capacity.
    InvalidCapacity {
        /// Diagnostic context.
        reason: &'static str,
    },
    /// Snapshot or channel slice length did not match configured width.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Non-finite scalar encountered where a finite value is required.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
    },
}

impl fmt::Display for SimControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid simulation control parameter {field}={value}")
            }
            Self::InvalidCapacity { reason } => write!(f, "invalid capacity: {reason}"),
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field}: expected length {expected}, got {actual}"),
            Self::NonFinite { field } => write!(f, "non-finite value in {field}"),
        }
    }
}

impl std::error::Error for SimControlError {}

/// Byte-budgeted `O(1)` simulation state scrub ring with branch-on-resume.
///
/// Stores fixed-width state vectors (`state_len` `f64`s per frame) alongside
/// simulation timestamps in a single contiguous pre-allocated slab. Pushing new
/// frames performs **zero heap allocations** after construction.
#[derive(Clone, Debug, PartialEq)]
pub struct SimHistory {
    state_len: usize,
    capacity: usize,
    /// Ring index of the oldest retained frame (`0..capacity`).
    head: usize,
    /// Total valid frames currently retained (`0..=capacity`).
    len: usize,
    /// Logical cursor offset from `head` (`0..len` when `len > 0`).
    cursor: usize,
    /// Flat state storage (`capacity * state_len`).
    states: Vec<f64>,
    /// Per-slot timestamps (`capacity`).
    times: Vec<f64>,
}

impl SimHistory {
    /// Allocate a scrub ring holding at most `max_bytes` of snapshot payload for
    /// frames of width `state_len` (`f64` scalars per frame).
    ///
    /// Each frame consumes `(state_len + 1) * 8` bytes (`state_len` state scalars
    /// plus one `f64` timestamp). Refuses `state_len == 0` or `max_bytes` too small
    /// for at least 1 frame.
    ///
    /// # Errors
    /// Returns [`SimControlError::InvalidCapacity`] if `state_len == 0` or fewer
    /// than 1 frame fits in `max_bytes`.
    pub fn with_byte_budget(state_len: usize, max_bytes: usize) -> Result<Self, SimControlError> {
        if state_len == 0 {
            return Err(SimControlError::InvalidCapacity {
                reason: "state_len must be >= 1",
            });
        }
        let frame_bytes = state_len
            .checked_add(1)
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .ok_or(SimControlError::InvalidCapacity {
                reason: "frame byte size overflow",
            })?;
        let capacity = max_bytes / frame_bytes;
        if capacity == 0 {
            return Err(SimControlError::InvalidCapacity {
                reason: "max_bytes cannot fit even one snapshot frame",
            });
        }
        Self::with_capacity(state_len, capacity)
    }

    /// Allocate a scrub ring with an explicit frame capacity (`>= 1`).
    ///
    /// # Errors
    /// Returns [`SimControlError::InvalidCapacity`] if `state_len == 0`, `capacity == 0`,
    /// or total scalar count overflows `usize`.
    pub fn with_capacity(state_len: usize, capacity: usize) -> Result<Self, SimControlError> {
        if state_len == 0 || capacity == 0 {
            return Err(SimControlError::InvalidCapacity {
                reason: "state_len and capacity must both be >= 1",
            });
        }
        let total_scalars = state_len
            .checked_mul(capacity)
            .ok_or(SimControlError::InvalidCapacity {
                reason: "history slab size overflow",
            })?;
        Ok(Self {
            state_len,
            capacity,
            head: 0,
            len: 0,
            cursor: 0,
            states: vec![0.0; total_scalars],
            times: vec![0.0; capacity],
        })
    }

    /// Number of `f64` scalars per stored snapshot.
    #[must_use]
    pub const fn state_len(&self) -> usize {
        self.state_len
    }

    /// Maximum number of frames retained before overwriting the oldest frame.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of valid frames currently stored (`0..=capacity()`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the history ring currently holds zero frames.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Current logical cursor offset from the oldest retained frame (`0..len()`).
    #[must_use]
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Number of frames behind the latest tip (`0` when live at the newest frame).
    #[must_use]
    pub const fn frames_behind_tip(&self) -> usize {
        if self.len == 0 {
            0
        } else {
            (self.len - 1) - self.cursor
        }
    }

    /// Clear all stored frames without releasing memory.
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        self.cursor = 0;
    }

    /// Append a new `(time, state)` snapshot in `O(1)` time with zero allocations.
    ///
    /// **Branch-on-resume:** if the cursor was scrubbed into the past
    /// (`cursor < len - 1`), all future frames after `cursor` are discarded in `O(1)`
    /// before appending the new frame, cleanly starting a new timeline branch.
    ///
    /// # Errors
    /// Refuses non-finite `time` or `state.len() != state_len()`.
    pub fn push(&mut self, time: f64, state: &[f64]) -> Result<(), SimControlError> {
        if !time.is_finite() {
            return Err(SimControlError::NonFinite { field: "time" });
        }
        if state.len() != self.state_len {
            return Err(SimControlError::LengthMismatch {
                field: "state",
                expected: self.state_len,
                actual: state.len(),
            });
        }
        // Branch-on-resume: drop future frames beyond cursor in O(1).
        if self.len > 0 && self.cursor + 1 < self.len {
            self.len = self.cursor + 1;
        }
        let slot = if self.len < self.capacity {
            let s = (self.head + self.len) % self.capacity;
            self.len += 1;
            s
        } else {
            let s = self.head;
            self.head = (self.head + 1) % self.capacity;
            s
        };
        self.times[slot] = time;
        let base = slot * self.state_len;
        self.states[base..base + self.state_len].copy_from_slice(state);
        self.cursor = self.len - 1;
        Ok(())
    }

    /// Read `(time, state_slice)` at logical index `logical_idx` (`0` = oldest, `len - 1` = newest).
    #[must_use]
    pub fn get(&self, logical_idx: usize) -> Option<(f64, &[f64])> {
        if logical_idx >= self.len {
            return None;
        }
        let slot = (self.head + logical_idx) % self.capacity;
        let base = slot * self.state_len;
        Some((self.times[slot], &self.states[base..base + self.state_len]))
    }

    /// Read `(time, state_slice)` at the current scrub cursor.
    #[must_use]
    pub fn current(&self) -> Option<(f64, &[f64])> {
        self.get(self.cursor)
    }

    /// Move the scrub cursor to `logical_idx` (clamped to `0..len - 1`) and return the snapshot.
    pub fn scrub_to(&mut self, logical_idx: usize) -> Option<(f64, &[f64])> {
        if self.len == 0 {
            return None;
        }
        self.cursor = logical_idx.min(self.len - 1);
        self.current()
    }

    /// Move the scrub cursor by signed `delta` frames (negative = backward in time,
    /// positive = forward), clamped to `[0, len - 1]`, and return the snapshot.
    pub fn scrub_by(&mut self, delta: isize) -> Option<(f64, &[f64])> {
        if self.len == 0 {
            return None;
        }
        let max_idx = (self.len - 1) as isize;
        let next = (self.cursor as isize).saturating_add(delta).clamp(0, max_idx) as usize;
        self.cursor = next;
        self.current()
    }
}

/// Reason [`StepControl`] automatically paused the simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DivergenceReason {
    /// A monitored state or velocity component became `NaN` or infinite.
    NonFinite {
        /// First offending element index.
        index: usize,
    },
    /// A monitored component exceeded `max_abs_state`.
    ThresholdExceeded {
        /// First offending element index.
        index: usize,
        /// Observed absolute magnitude.
        magnitude: f64,
    },
}

/// Deterministic real-time step pacer, single-step controller, and divergence guard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepControl {
    /// Fixed physics step size `dt > 0` `[s]`.
    sim_dt_s: f64,
    /// Maximum wall-clock time consumed per render frame `[s]` (default `12 ms`).
    max_wall_dt_s: f64,
    /// Real-time playback speed multiplier (`1.0` = real time, `0.5` = half speed).
    speed_scale: f64,
    /// Maximum physics steps allowed in a single frame tick.
    max_steps_per_frame: usize,
    /// Optional finite magnitude threshold triggering automatic pause on divergence.
    divergence_limit: Option<f64>,
    /// Accumulated wall time awaiting physics steps `[s]`.
    accumulator_s: f64,
    /// Whether continuous stepping is currently paused.
    paused: bool,
    /// Pending explicit single-step requests while paused.
    pending_single_steps: usize,
    /// Latched divergence fault, if any.
    divergence: Option<DivergenceReason>,
}

impl StepControl {
    /// Construct a real-time step pacer for fixed physics step `sim_dt_s > 0`.
    ///
    /// # Errors
    /// Refuses non-positive or non-finite `sim_dt_s`.
    pub fn new(sim_dt_s: f64) -> Result<Self, SimControlError> {
        if !sim_dt_s.is_finite() || sim_dt_s <= 0.0 {
            return Err(SimControlError::InvalidParameter {
                field: "sim_dt_s",
                value: sim_dt_s,
            });
        }
        Ok(Self {
            sim_dt_s,
            max_wall_dt_s: DEFAULT_MAX_WALL_DT_S,
            speed_scale: 1.0,
            max_steps_per_frame: 32,
            divergence_limit: Some(1.0e6),
            accumulator_s: 0.0,
            paused: false,
            pending_single_steps: 0,
            divergence: None,
        })
    }

    /// Set the wall-clock frame cap `[s]` (`> 0`).
    ///
    /// # Errors
    /// Refuses non-positive or non-finite `max_wall_dt_s`.
    pub fn with_max_wall_dt(mut self, max_wall_dt_s: f64) -> Result<Self, SimControlError> {
        if !max_wall_dt_s.is_finite() || max_wall_dt_s <= 0.0 {
            return Err(SimControlError::InvalidParameter {
                field: "max_wall_dt_s",
                value: max_wall_dt_s,
            });
        }
        self.max_wall_dt_s = max_wall_dt_s;
        Ok(self)
    }

    /// Set the playback speed multiplier (`> 0`).
    ///
    /// # Errors
    /// Refuses non-positive or non-finite `speed_scale`.
    pub fn with_speed_scale(mut self, speed_scale: f64) -> Result<Self, SimControlError> {
        if !speed_scale.is_finite() || speed_scale <= 0.0 {
            return Err(SimControlError::InvalidParameter {
                field: "speed_scale",
                value: speed_scale,
            });
        }
        self.speed_scale = speed_scale;
        Ok(self)
    }

    /// Set maximum physics steps executed per frame tick (`>= 1`).
    #[must_use]
    pub const fn with_max_steps_per_frame(mut self, max_steps: usize) -> Self {
        self.max_steps_per_frame = if max_steps == 0 { 1 } else { max_steps };
        self
    }

    /// Set or disable the automatic divergence magnitude guard.
    ///
    /// # Errors
    /// Refuses non-positive or non-finite `Some(limit)`.
    pub fn with_divergence_limit(mut self, limit: Option<f64>) -> Result<Self, SimControlError> {
        if let Some(lim) = limit {
            if !lim.is_finite() || lim <= 0.0 {
                return Err(SimControlError::InvalidParameter {
                    field: "divergence_limit",
                    value: lim,
                });
            }
        }
        self.divergence_limit = limit;
        Ok(self)
    }

    /// Configured fixed physics step size `[s]`.
    #[must_use]
    pub const fn sim_dt_s(&self) -> f64 {
        self.sim_dt_s
    }

    /// Configured maximum wall-clock interval consumed per frame `[s]`.
    #[must_use]
    pub const fn max_wall_dt_s(&self) -> f64 {
        self.max_wall_dt_s
    }

    /// Configured real-time playback speed multiplier.
    #[must_use]
    pub const fn speed_scale(&self) -> f64 {
        self.speed_scale
    }

    /// Configured hard cap on physics steps executed per frame tick.
    #[must_use]
    pub const fn max_steps_per_frame(&self) -> usize {
        self.max_steps_per_frame
    }

    /// Whether continuous stepping is paused.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Latched divergence fault, if auto-paused due to blow-up.
    #[must_use]
    pub const fn divergence(&self) -> Option<DivergenceReason> {
        self.divergence
    }

    /// Update the playback speed multiplier (`> 0`) in place without discarding
    /// accumulated wall time, pause state, or pending single-step requests.
    ///
    /// # Errors
    /// Refuses non-positive or non-finite `speed_scale`.
    pub fn set_speed_scale(&mut self, speed_scale: f64) -> Result<(), SimControlError> {
        if !speed_scale.is_finite() || speed_scale <= 0.0 {
            return Err(SimControlError::InvalidParameter {
                field: "speed_scale",
                value: speed_scale,
            });
        }
        self.speed_scale = speed_scale;
        Ok(())
    }

    /// Clear any latched divergence fault after a reset/restore, resuming only if
    /// stepping was auto-paused by that divergence (preserving explicit manual pause).
    pub fn clear_divergence(&mut self) {
        if self.divergence.take().is_some() {
            self.paused = false;
            self.accumulator_s = 0.0;
            self.pending_single_steps = 0;
        }
    }

    /// Pause continuous stepping and clear residual wall-time accumulator.
    pub fn pause(&mut self) {
        self.paused = true;
        self.accumulator_s = 0.0;
    }

    /// Resume continuous stepping (clears any prior divergence latch).
    pub fn resume(&mut self) {
        self.paused = false;
        self.divergence = None;
        self.pending_single_steps = 0;
    }

    /// Request `count` explicit single steps while paused.
    pub fn request_single_steps(&mut self, count: usize) {
        self.pending_single_steps = self.pending_single_steps.saturating_add(count);
    }

    /// Compute how many fixed `sim_dt_s` physics steps to execute for an elapsed
    /// render-frame interval `wall_dt_s >= 0`.
    ///
    /// Clamps `wall_dt_s` to `max_wall_dt_s` so stalled frames never cause a
    /// runaway catch-up spiral.
    #[must_use]
    pub fn steps_for_frame(&mut self, wall_dt_s: f64) -> usize {
        if self.paused {
            let take = self.pending_single_steps.min(self.max_steps_per_frame);
            self.pending_single_steps -= take;
            return take;
        }
        if !wall_dt_s.is_finite() || wall_dt_s <= 0.0 {
            return 0;
        }
        let clamped = wall_dt_s.min(self.max_wall_dt_s);
        self.accumulator_s += clamped * self.speed_scale;
        let mut steps = 0usize;
        while self.accumulator_s + 1.0e-12 >= self.sim_dt_s && steps < self.max_steps_per_frame {
            self.accumulator_s = (self.accumulator_s - self.sim_dt_s).max(0.0);
            steps += 1;
        }
        // Cap leftover debt at one step so slow hosts never build unbounded backlog.
        if self.accumulator_s > self.sim_dt_s {
            self.accumulator_s = self.sim_dt_s;
        }
        steps
    }

    /// Inspect a state or velocity slice after a step; if any entry is non-finite
    /// or exceeds `divergence_limit`, immediately pauses stepping and latches the
    /// [`DivergenceReason`].
    pub fn check_state(&mut self, values: &[f64]) -> Option<DivergenceReason> {
        for (index, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                let reason = DivergenceReason::NonFinite { index };
                self.divergence = Some(reason);
                self.pause();
                return Some(reason);
            }
            if let Some(limit) = self.divergence_limit {
                let mag = v.abs();
                if mag > limit {
                    let reason = DivergenceReason::ThresholdExceeded {
                        index,
                        magnitude: mag,
                    };
                    self.divergence = Some(reason);
                    self.pause();
                    return Some(reason);
                }
            }
        }
        None
    }
}

/// Deterministic discrete-time Ornstein–Uhlenbeck exploration noise generator
/// for robotics actuator excitation (zero external RNG dependencies, cross-ISA
/// reproducible via SplitMix64 + Box–Muller using `fs_math::det`).
///
/// Exact update over interval `dt >= 0`:
/// `x_{k+1} = exp(-dt / tau) * x_k + sigma * sqrt(1 - exp(-2 dt / tau)) * z_k`,
/// where `z_k ~ N(0, 1)` so stationary marginal variance is exactly `sigma²` for
/// every timestep `dt`!
#[derive(Clone, Debug, PartialEq)]
pub struct OuControlNoise {
    tau_s: f64,
    sigma: f64,
    rng_state: u64,
    state: Vec<f64>,
}

impl OuControlNoise {
    /// Construct an `n_channels` OU noise process with correlation time `tau_s > 0`,
    /// stationary standard deviation `sigma >= 0`, and deterministic `seed`.
    ///
    /// # Errors
    /// Refuses `n_channels == 0`, non-positive `tau_s`, or negative/non-finite `sigma`.
    pub fn new(
        n_channels: usize,
        tau_s: f64,
        sigma: f64,
        seed: u64,
    ) -> Result<Self, SimControlError> {
        if n_channels == 0 {
            return Err(SimControlError::InvalidCapacity {
                reason: "n_channels must be >= 1",
            });
        }
        if !tau_s.is_finite() || tau_s <= 0.0 {
            return Err(SimControlError::InvalidParameter {
                field: "tau_s",
                value: tau_s,
            });
        }
        if !sigma.is_finite() || sigma < 0.0 {
            return Err(SimControlError::InvalidParameter {
                field: "sigma",
                value: sigma,
            });
        }
        Ok(Self {
            tau_s,
            sigma,
            rng_state: seed ^ 0x9E37_79B9_7F4A_7C15,
            state: vec![0.0; n_channels],
        })
    }

    /// Borrow current OU noise vector.
    #[must_use]
    pub fn state(&self) -> &[f64] {
        &self.state
    }

    /// Reset internal noise state to zero without reseeding.
    pub fn reset_state(&mut self) {
        self.state.fill(0.0);
    }

    /// Advance the OU process by `dt >= 0` and copy the resulting noise into `out`.
    /// Zero heap allocations.
    ///
    /// # Errors
    /// Refuses negative/non-finite `dt` or `out.len() != state().len()`.
    pub fn sample_into(&mut self, dt: f64, out: &mut [f64]) -> Result<(), SimControlError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(SimControlError::InvalidParameter {
                field: "dt",
                value: dt,
            });
        }
        if out.len() != self.state.len() {
            return Err(SimControlError::LengthMismatch {
                field: "ou_noise_out",
                expected: self.state.len(),
                actual: out.len(),
            });
        }
        if dt == 0.0 {
            out.copy_from_slice(&self.state);
            return Ok(());
        }
        let phi = det::exp(-dt / self.tau_s);
        let innov_scale = self.sigma * det::sqrt((1.0 - phi * phi).max(0.0));
        let n = self.state.len();
        let mut i = 0usize;
        while i < n {
            let (z0, z1) = self.next_standard_normal_pair();
            self.state[i] = phi * self.state[i] + innov_scale * z0;
            out[i] = self.state[i];
            if i + 1 < n {
                self.state[i + 1] = phi * self.state[i + 1] + innov_scale * z1;
                out[i + 1] = self.state[i + 1];
            }
            i += 2;
        }
        Ok(())
    }

    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform_open01(&mut self) -> f64 {
        // Map top 53 bits strictly into (0, 1) avoiding 0.0 for ln(u).
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    fn next_standard_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_uniform_open01();
        let u2 = self.next_uniform_open01();
        let r = det::sqrt(-2.0 * det::ln(u1));
        let (s, c) = det::sin_cos(2.0 * PI * u2);
        (r * c, r * s)
    }
}

/// Per-iteration constraint solver telemetry record (MuJoCo `mjSolverStat`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolverStat {
    /// Scaled primal/dual cost improvement on this iteration.
    pub improvement: f64,
    /// Scaled gradient norm at iteration end.
    pub gradient: f64,
    /// Final 1D linesearch directional slope.
    pub lineslope: f64,
    /// Number of active constraint rows.
    pub nactive: u32,
    /// Number of constraint state transitions since previous iteration.
    pub nchange: u32,
    /// Number of 1D linesearch evaluations on this iteration.
    pub neval: u32,
    /// Number of incremental Cholesky rank-1 updates on this iteration.
    pub nupdate: u32,
}

/// Categorized runtime warning counters (MuJoCo `mjWarningStat` / 7 classes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarningStat {
    /// Non-positive-definite inertia matrix encountered.
    pub inertia_singular: u64,
    /// Contact buffer capacity reached.
    pub contact_full: u64,
    /// Constraint row capacity reached.
    pub constraint_full: u64,
    /// VGEOM / visualization primitive buffer capacity reached.
    pub vgeom_full: u64,
    /// Bad / non-finite `qpos` detected.
    pub bad_qpos: u64,
    /// Bad / non-finite `qvel` detected.
    pub bad_qvel: u64,
    /// Bad / non-finite `qacc` detected.
    pub bad_qacc: u64,
}

/// Caller-injected monotonic clock for opt-in stage profiling (`R5`).
///
/// Keeping timing behind an explicit trait ensures zero hidden OS clock calls
/// and `0`-ULP deterministic physics checkpoints whether profiling is enabled
/// or disabled.
pub trait ProfilerClock {
    /// Current monotonic timestamp in seconds (`>= 0`, finite).
    fn now_s(&self) -> f64;
}

/// Canonical simulation pipeline stage buckets (consolidated from MuJoCo `mjtTimer`, `R5`).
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
    /// Total number of canonical timer buckets.
    pub const COUNT: usize = 11;

    /// Canonical snake_case bucket label for JSON/telemetry export.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Forward => "forward",
            Self::Inverse => "inverse",
            Self::Position => "position",
            Self::Velocity => "velocity",
            Self::Actuation => "actuation",
            Self::Constraint => "constraint",
            Self::Collision => "collision",
            Self::MassFactor => "mass_factor",
            Self::Passive => "passive",
            Self::Sensors => "sensors",
        }
    }
}

/// Accumulated timing statistics for one simulation stage (MuJoCo `mjTimerStat`, `R5`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimerStat {
    /// Cumulative elapsed duration `[s]`.
    pub duration_s: f64,
    /// Number of recorded samples.
    pub number: u64,
}

impl TimerStat {
    /// Record one non-negative finite sample duration `[s]`.
    pub fn record(&mut self, duration_s: f64) {
        if duration_s.is_finite() && duration_s >= 0.0 {
            self.duration_s += duration_s;
            self.number = self.number.saturating_add(1);
        }
    }

    /// Mean duration `[s]`, or `0.0` if empty.
    #[must_use]
    pub fn mean_s(&self) -> f64 {
        if self.number == 0 {
            0.0
        } else {
            self.duration_s / (self.number as f64)
        }
    }
}

/// Fixed-size zero-allocation stage profiler ledger (`R5`).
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

    /// Record one duration sample `[s]` into `stage`.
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

/// Single-step CPU timing and problem-dimension profile sample (MuJoCo Studio `SimProfiler`, `R5`).
///
/// Kept completely outside checkpointed `D2` physics state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepProfile {
    /// Simulation time at the end of this step `[s]`.
    pub time_s: f64,
    /// Total step wall duration `[s]`.
    pub total_s: f64,
    /// Collision detection duration `[s]`.
    pub collision_s: f64,
    /// Preparation / kinematics / passive force duration `[s]`.
    pub prepare_s: f64,
    /// Constraint/contact solver duration `[s]`.
    pub solve_s: f64,
    /// Remaining step overhead `max(0, total - collision - prepare - solve)` `[s]`.
    pub other_s: f64,
    /// Active DOF count (`nv`).
    pub dim_dof: u32,
    /// Body count (`nbody`).
    pub dim_body: u32,
    /// Active constraint row count.
    pub dim_constraint: u32,
    /// Active contact count.
    pub dim_contact: u32,
    /// Solver iterations performed on this step.
    pub dim_iteration: u32,
    /// Solver convergence telemetry for the step.
    pub solver_stat: SolverStat,
}

/// Default bounded frame capacity of [`SimProfiler`] (matching MuJoCo Studio's 200-frame ring).
pub const DEFAULT_SIM_PROFILER_FRAMES: usize = 200;

/// Bounded 200-frame rolling simulation profiler ring (MuJoCo Studio `SimProfiler`, `R5`).
///
/// Never included in `D2` physics checkpoints so turning profiling on/off has zero
/// effect on physics state hashes (`0`-ULP identical).
#[derive(Clone, Debug, PartialEq)]
pub struct SimProfiler {
    capacity: usize,
    frames: Vec<StepProfile>,
    head: usize,
    len: usize,
    timers: TimerLedger,
    warnings: WarningStat,
}

impl Default for SimProfiler {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_SIM_PROFILER_FRAMES)
    }
}

impl SimProfiler {
    /// Construct a rolling profiler retaining the most recent `capacity` frames (`>= 1`).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            frames: Vec::with_capacity(cap),
            head: 0,
            len: 0,
            timers: TimerLedger::new(),
            warnings: WarningStat::default(),
        }
    }

    /// Clear all recorded frames, timers, and warnings.
    pub fn clear(&mut self) {
        self.frames.clear();
        self.head = 0;
        self.len = 0;
        self.timers.clear();
        self.warnings = WarningStat::default();
    }

    /// Reset cumulative timer buckets while preserving rolling frame history.
    pub fn reset_timers(&mut self) {
        self.timers.clear();
    }

    /// Record one completed [`StepProfile`] into the rolling ring and cumulative [`TimerLedger`].
    pub fn push_step(&mut self, mut profile: StepProfile) {
        let rem = profile.total_s - profile.collision_s - profile.prepare_s - profile.solve_s;
        profile.other_s = if rem.is_finite() && rem > 0.0 { rem } else { 0.0 };
        self.timers.record(TimerStage::Step, profile.total_s);
        self.timers.record(TimerStage::Collision, profile.collision_s);
        self.timers.record(TimerStage::Position, profile.prepare_s);
        self.timers.record(TimerStage::Constraint, profile.solve_s);
        if self.frames.len() < self.capacity {
            self.frames.push(profile);
            self.len = self.frames.len();
        } else {
            self.frames[self.head] = profile;
            self.head = (self.head + 1) % self.capacity;
            self.len = self.capacity;
        }
    }

    /// Record an individual timer stage sample.
    pub fn record_stage(&mut self, stage: TimerStage, duration_s: f64) {
        self.timers.record(stage, duration_s);
    }

    /// Mutable reference to cumulative warning counters.
    pub fn warnings_mut(&mut self) -> &mut WarningStat {
        &mut self.warnings
    }

    /// Read cumulative warning counters.
    #[must_use]
    pub const fn warnings(&self) -> WarningStat {
        self.warnings
    }

    /// Read cumulative timer ledger.
    #[must_use]
    pub const fn timers(&self) -> &TimerLedger {
        &self.timers
    }

    /// Number of valid frames currently stored (`<= capacity`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether zero frames have been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Configured rolling ring capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Most recently recorded [`StepProfile`], if any.
    #[must_use]
    pub fn latest(&self) -> Option<StepProfile> {
        if self.len == 0 {
            return None;
        }
        let idx = if self.frames.len() < self.capacity {
            self.len - 1
        } else {
            (self.head + self.capacity - 1) % self.capacity
        };
        Some(self.frames[idx])
    }

    /// Materialize retained frames in chronological order (oldest -> newest).
    #[must_use]
    pub fn chronological_frames(&self) -> Vec<StepProfile> {
        let mut out = Vec::with_capacity(self.len);
        if self.frames.len() < self.capacity {
            out.extend_from_slice(&self.frames);
        } else {
            out.extend_from_slice(&self.frames[self.head..]);
            out.extend_from_slice(&self.frames[..self.head]);
        }
        out
    }

    /// Serialize profiler summary and recent frame stats to deterministic JSON (zero external crates).
    #[must_use]
    pub fn to_json_string(&self) -> String {
        use core::fmt::Write as _;
        let mut s = String::new();
        let latest = self.latest().unwrap_or_default();
        let step_t = self.timers.get(TimerStage::Step);
        let col_t = self.timers.get(TimerStage::Collision);
        let prep_t = self.timers.get(TimerStage::Position);
        let sol_t = self.timers.get(TimerStage::Constraint);
        let _ = write!(
            s,
            "{{\"frame_count\":{},\"capacity\":{},\"mean_step_ms\":{:.6},\"mean_collision_ms\":{:.6},\"mean_prepare_ms\":{:.6},\"mean_solve_ms\":{:.6},\"latest\":{{\"time_s\":{:.6},\"total_ms\":{:.6},\"collision_ms\":{:.6},\"prepare_ms\":{:.6},\"solve_ms\":{:.6},\"other_ms\":{:.6},\"dof\":{},\"body\":{},\"constraint\":{},\"contact\":{},\"iteration\":{}}}}}",
            self.len,
            self.capacity,
            step_t.mean_s() * 1.0e3,
            col_t.mean_s() * 1.0e3,
            prep_t.mean_s() * 1.0e3,
            sol_t.mean_s() * 1.0e3,
            latest.time_s,
            latest.total_s * 1.0e3,
            latest.collision_s * 1.0e3,
            latest.prepare_s * 1.0e3,
            latest.solve_s * 1.0e3,
            latest.other_s * 1.0e3,
            latest.dim_dof,
            latest.dim_body,
            latest.dim_constraint,
            latest.dim_contact,
            latest.dim_iteration,
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_history_scrub_wrap_and_branch_on_resume_work_in_o1() {
        // 3 scalars + 1 timestamp = 32 bytes/frame -> 128 bytes fits exactly 4 frames!
        let mut hist = SimHistory::with_byte_budget(3, 128).expect("history");
        assert_eq!(hist.capacity(), 4);
        assert!(hist.is_empty());

        for k in 0..6 {
            let t = k as f64 * 0.01;
            hist.push(t, &[k as f64, 10.0 + k as f64, 20.0 + k as f64])
                .unwrap();
        }
        // Ring wrapped: retains frames [2, 3, 4, 5].
        assert_eq!(hist.len(), 4);
        assert_eq!(hist.cursor(), 3);
        assert_eq!(hist.frames_behind_tip(), 0);
        assert_eq!(hist.get(0).unwrap().1, &[2.0, 12.0, 22.0]);
        assert_eq!(hist.current().unwrap().1, &[5.0, 15.0, 25.0]);

        // Scrub back 2 frames to frame 3 (logical index 1).
        let (t_scrub, s_scrub) = hist.scrub_by(-2).unwrap();
        assert!((t_scrub - 0.03).abs() < 1.0e-12);
        assert_eq!(s_scrub, &[3.0, 13.0, 23.0]);
        assert_eq!(hist.frames_behind_tip(), 2);

        // Branch-on-resume: pushing a new frame drops frames 4 & 5 and appends branch frame 99!
        hist.push(0.04, &[99.0, 199.0, 299.0]).unwrap();
        assert_eq!(hist.len(), 3);
        assert_eq!(hist.cursor(), 2);
        assert_eq!(hist.frames_behind_tip(), 0);
        assert_eq!(hist.get(0).unwrap().1, &[2.0, 12.0, 22.0]);
        assert_eq!(hist.get(1).unwrap().1, &[3.0, 13.0, 23.0]);
        assert_eq!(hist.get(2).unwrap().1, &[99.0, 199.0, 299.0]);
    }

    #[test]
    fn step_control_pacer_caps_stalled_frames_and_auto_pauses_on_divergence() {
        let mut ctrl = StepControl::new(0.002)
            .unwrap()
            .with_max_wall_dt(0.012)
            .unwrap()
            .with_divergence_limit(Some(500.0))
            .unwrap();

        // A 1.0-second browser stall is clamped to 12 ms -> exactly 6 steps of 2 ms!
        assert_eq!(ctrl.steps_for_frame(1.0), 6);

        // Single-step mode while paused.
        ctrl.pause();
        assert_eq!(ctrl.steps_for_frame(0.016), 0);
        ctrl.request_single_steps(2);
        assert_eq!(ctrl.steps_for_frame(0.016), 2);
        assert_eq!(ctrl.steps_for_frame(0.016), 0);

        // Divergence guard catches threshold overflow and NaN, pausing immediately.
        ctrl.resume();
        assert_eq!(ctrl.check_state(&[1.0, -42.0, 100.0]), None);
        assert!(!ctrl.is_paused());

        let fault = ctrl.check_state(&[1.0, -650.0, 0.0]).unwrap();
        assert_eq!(
            fault,
            DivergenceReason::ThresholdExceeded {
                index: 1,
                magnitude: 650.0
            }
        );
        assert!(ctrl.is_paused());
        assert_eq!(ctrl.steps_for_frame(0.012), 0);

        ctrl.resume();
        let nan_fault = ctrl.check_state(&[0.0, 0.0, f64::NAN]).unwrap();
        assert_eq!(nan_fault, DivergenceReason::NonFinite { index: 2 });
        assert!(ctrl.is_paused());

        // `clear_divergence()` un-sticks divergence-induced pause, while leaving manual pause intact.
        ctrl.clear_divergence();
        assert!(!ctrl.is_paused());
        assert_eq!(ctrl.divergence(), None);

        ctrl.pause();
        ctrl.request_single_steps(1);
        ctrl.set_speed_scale(2.0).unwrap();
        assert!(ctrl.set_speed_scale(0.0).is_err());
        ctrl.clear_divergence();
        assert!(ctrl.is_paused(), "manual pause must survive clear_divergence()");
        assert_eq!(
            ctrl.steps_for_frame(0.012),
            1,
            "in-place set_speed_scale must preserve pending single steps"
        );
    }

    #[test]
    fn ou_control_noise_is_deterministic_and_matches_stationary_variance() {
        let mut ou1 = OuControlNoise::new(2, 0.05, 1.5, 42).unwrap();
        let mut ou2 = OuControlNoise::new(2, 0.05, 1.5, 42).unwrap();
        let mut buf1 = [0.0; 2];
        let mut buf2 = [0.0; 2];

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        let n_steps = 8000usize;
        for _ in 0..n_steps {
            ou1.sample_into(0.005, &mut buf1).unwrap();
            ou2.sample_into(0.005, &mut buf2).unwrap();
            assert_eq!(buf1[0].to_bits(), buf2[0].to_bits());
            assert_eq!(buf1[1].to_bits(), buf2[1].to_bits());
            sum += buf1[0];
            sum_sq += buf1[0] * buf1[0];
        }
        let mean = sum / (n_steps as f64);
        let var = sum_sq / (n_steps as f64) - mean * mean;
        // Stationary variance is sigma^2 = 2.25; empirical sample variance over 8000 steps
        // (800 correlation times) lies well within 20% of 2.25 with mean near 0.
        assert!(mean.abs() < 0.2, "OU mean = {mean}");
        assert!((var - 2.25).abs() < 0.45, "OU empirical variance = {var} vs 2.25");
    }
}
