//! Zero-allocation, time-stamped sample history for delayed and multi-rate signals.
//!
//! One [`HistoryBuffer`] holds the most recent `capacity` samples of a
//! `dim`-wide signal in a ring. It serves both directions of a sampled loop:
//! an actuator command that arrives after a transport delay (a CAN bus or
//! EtherCAT frame) and a sensor that samples on its own clock (a 200 Hz IMU
//! under a 1 kHz torque loop) and reports a held, delayed or interpolated value.
//!
//! The mechanism follows the MuJoCo 4.1.1 history buffers
//! (`engine_util_misc.c:1769-1989`, `engine_forward.c:1359-1423`,
//! `engine_support.c:1003-1110`): a ring indexed from the newest slot, a
//! circular binary search, exact-time overwrite, monotonic append, rare
//! out-of-order insertion, zero-order-hold / linear / Catmull-Rom cubic Hermite
//! readout with constant extrapolation outside the retained window, and a
//! sampling phase that advances by whole intervals in continuous time
//! (`time_prev += interval`) rather than snapping to the plant clock.
//!
//! Deliberate differences from MuJoCo, each one a refusal of a silent wrong:
//!
//! - The sampling phase is a double-double ([`Dd`]). A 30 Hz channel under a
//!   480 Hz plant clock keeps its phase within 1e-13 s (the test bound) over
//!   100 000 steps; a plain `f64` accumulator rounds the same way at every
//!   tick inside one binade and drifts linearly.
//! - Time comparisons use one relative resolution, [`TIME_RESOLUTION_ULPS`]
//!   units of `f64::EPSILON` times the larger magnitude, instead of an absolute
//!   1e-15 s. Two clocks that represent the same rational instant (tick 16 of a
//!   1/30 s channel and step 256 of a 1/480 s plant) then agree at any time.
//! - A buffer starts with one authored sample and grows to `capacity`; there
//!   are no synthetic zero samples at negative times.
//! - A sample older than every retained sample of a full buffer is refused.
//!   MuJoCo overwrites the oldest slot with it, which drops a newer sample.
//! - When one plant step spans several sampling ticks, they are coalesced into
//!   one sample and the phase lands on the latest elapsed tick. MuJoCo advances
//!   one tick per step, so its phase lags and later short steps sample in a burst.
//!
//! The ring stores sample times and values in one flat `Vec<f64>`, allocated
//! once at construction. [`HistoryBuffer::insert`], every read,
//! [`HistoryBuffer::is_due`] and [`HistoryBuffer::advance_tick`] allocate
//! nothing. [`HistoryBuffer::encode_words`] and [`HistoryBuffer::decode_words`]
//! give an exact word image, so a component that hosts a buffer carries its
//! in-flight delayed commands and readings through a durable snapshot.

use fs_math::dd::Dd;

use crate::ControlError;

/// Relative time resolution in units of `f64::EPSILON` times the larger magnitude.
///
/// Two instants closer than this are the same instant: an insert overwrites,
/// a read returns that sample exactly, and a sampling tick is due. At 200 s it
/// is about 7e-13 s, far below any physical sample spacing.
pub const TIME_RESOLUTION_ULPS: f64 = 16.0;

/// Largest flat sample storage, in `f64` words, a channel may declare (512 MiB).
pub const MAX_HISTORY_WORDS: usize = 1 << 26;

/// Words before the flat sample storage in [`HistoryBuffer::encode_words`]:
/// phase high and low parts, newest physical slot and retained count.
pub const HISTORY_HEADER_WORDS: usize = 4;

/// Whether `a` and `b` are the same instant at [`TIME_RESOLUTION_ULPS`].
#[must_use]
pub fn same_instant(a: f64, b: f64) -> bool {
    (a - b).abs() <= TIME_RESOLUTION_ULPS * f64::EPSILON * a.abs().max(b.abs())
}

/// How a read between two retained samples combines them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HistoryInterp {
    /// The most recent sample at or before the query; a zero-copy slice.
    ZeroOrderHold,
    /// Straight line between the bracketing samples.
    Linear,
    /// Cubic Hermite with Catmull-Rom slopes, `(x[i+1]-x[i-1])/(t[i+1]-t[i-1])`
    /// at interior samples and zero slope at the oldest and newest sample.
    CubicHermite,
}

impl HistoryInterp {
    /// Stable code in identity words: 0, 1 and 2 in declaration order.
    #[must_use]
    pub const fn code(self) -> u64 {
        match self {
            Self::ZeroOrderHold => 0,
            Self::Linear => 1,
            Self::CubicHermite => 2,
        }
    }

    /// The mode with [`Self::code`] `code`, if any.
    #[must_use]
    pub const fn from_code(code: u64) -> Option<Self> {
        match code {
            0 => Some(Self::ZeroOrderHold),
            1 => Some(Self::Linear),
            2 => Some(Self::CubicHermite),
            _ => None,
        }
    }
}

/// The authored shape and clock of one history channel.
///
/// Sampling ticks fall at `phase_s + k * interval_s` for every integer `k`;
/// the first one a buffer can take is the first at or after its start time.
/// `interval_s == 0` samples at every call. A delayed read at time `t` returns
/// the signal at `t - delay_s`. For an exact delay with samples `h` seconds
/// apart, retain at least `delay_s / h + 2` samples; an older query clamps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoryChannelSpec {
    dim: usize,
    capacity: usize,
    delay_s: f64,
    interval_s: f64,
    phase_s: f64,
    interp: HistoryInterp,
}

fn parameter(what: &'static str) -> ControlError {
    ControlError::InvalidParameter { what }
}

fn sample_error(what: &'static str) -> ControlError {
    ControlError::InvalidSample { what }
}

impl HistoryChannelSpec {
    /// Admit a channel of `dim` values per sample retaining `capacity` samples.
    pub fn new(
        dim: usize,
        capacity: usize,
        delay_s: f64,
        interval_s: f64,
        phase_s: f64,
        interp: HistoryInterp,
    ) -> Result<Self, ControlError> {
        if dim == 0 {
            return Err(parameter("history dimension must be at least 1"));
        }
        if capacity == 0 {
            return Err(parameter("history capacity must be at least 1"));
        }
        let words = dim
            .checked_add(1)
            .and_then(|width| width.checked_mul(capacity))
            .filter(|&words| words <= MAX_HISTORY_WORDS);
        if words.is_none() {
            return Err(parameter(
                "history capacity * (1 + dim) exceeds MAX_HISTORY_WORDS",
            ));
        }
        if !(delay_s.is_finite() && delay_s >= 0.0) {
            return Err(parameter("history delay must be finite and nonnegative"));
        }
        if !(interval_s.is_finite() && interval_s >= 0.0) {
            return Err(parameter(
                "history sampling interval must be finite and nonnegative",
            ));
        }
        if !phase_s.is_finite() {
            return Err(parameter("history sampling phase must be finite"));
        }
        Ok(Self {
            dim,
            capacity,
            delay_s,
            interval_s,
            phase_s,
            interp,
        })
    }

    /// Values per sample.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Most samples retained.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Transport delay applied by [`HistoryBuffer::read_delayed`] [s].
    #[must_use]
    pub const fn delay_s(&self) -> f64 {
        self.delay_s
    }

    /// Sampling interval [s]; zero samples at every call.
    #[must_use]
    pub const fn interval_s(&self) -> f64 {
        self.interval_s
    }

    /// Time of the sampling tick with `k = 0` [s].
    #[must_use]
    pub const fn phase_s(&self) -> f64 {
        self.phase_s
    }

    /// Default readout mode.
    #[must_use]
    pub const fn interp(&self) -> HistoryInterp {
        self.interp
    }

    /// Length of a buffer's word image: [`HISTORY_HEADER_WORDS`] plus
    /// `capacity * (1 + dim)`.
    #[must_use]
    pub const fn state_words(&self) -> usize {
        HISTORY_HEADER_WORDS + self.capacity * (1 + self.dim)
    }

    /// Append what fixes the channel: dim, capacity, delay, interval and phase
    /// bits, then the [`HistoryInterp::code`].
    pub fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.dim as u64,
            self.capacity as u64,
            self.delay_s.to_bits(),
            self.interval_s.to_bits(),
            self.phase_s.to_bits(),
            self.interp.code(),
        ]);
    }
}

/// Where a query time fell relative to the retained samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryPosition {
    /// Before the oldest retained sample: the oldest value was returned.
    BeforeOldest,
    /// Inside the retained window, including either end.
    Within,
    /// After the newest sample: the newest value was returned.
    AfterNewest,
}

/// What [`HistoryBuffer::insert`] did with a sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryInsert {
    /// Newer than every retained sample. A full buffer dropped its oldest.
    Appended,
    /// At the same instant as a retained sample, whose values it replaced.
    Overwritten,
    /// Between retained samples, shifting later ones. A full buffer dropped its oldest.
    Reordered,
}

/// A readout as a weighted sum of at most four retained samples.
///
/// Every mode is linear in the sample values for fixed sample times, so these
/// weights are also the exact derivative of the readout with respect to each
/// sample. Indices are logical: 0 is the oldest retained sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoryWeights {
    indices: [usize; 4],
    weights: [f64; 4],
    count: usize,
}

impl HistoryWeights {
    fn single(index: usize) -> Self {
        Self {
            indices: [index, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
            count: 1,
        }
    }

    fn push(&mut self, index: usize, weight: f64) {
        self.indices[self.count] = index;
        self.weights[self.count] = weight;
        self.count += 1;
    }

    /// The `(logical index, weight)` terms, oldest first.
    pub fn terms(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.indices[..self.count]
            .iter()
            .copied()
            .zip(self.weights[..self.count].iter().copied())
    }

    /// The weight of logical sample `index`, zero when it does not contribute.
    #[must_use]
    pub fn weight_of(&self, index: usize) -> f64 {
        self.terms()
            .find(|&(i, _)| i == index)
            .map_or(0.0, |(_, w)| w)
    }
}

/// Where a query falls in a strictly increasing sequence of sample times.
enum Bracket {
    /// At, or clamped to, logical sample `index`.
    At {
        index: usize,
        position: HistoryPosition,
    },
    /// Strictly between logical samples `hi - 1` and `hi`, distinct from both.
    Between { hi: usize },
}

fn bracket(len: usize, time: impl Fn(usize) -> f64, t: f64) -> Bracket {
    let oldest = time(0);
    if t <= oldest || same_instant(t, oldest) {
        let position = if t < oldest && !same_instant(t, oldest) {
            HistoryPosition::BeforeOldest
        } else {
            HistoryPosition::Within
        };
        return Bracket::At { index: 0, position };
    }
    let newest = time(len - 1);
    if t >= newest || same_instant(t, newest) {
        let position = if t > newest && !same_instant(t, newest) {
            HistoryPosition::AfterNewest
        } else {
            HistoryPosition::Within
        };
        return Bracket::At {
            index: len - 1,
            position,
        };
    }
    // Here time(0) < t < time(len - 1): find the smallest hi with time(hi) >= t.
    let (mut lo, mut hi) = (0, len - 1);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if time(mid) < t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let position = HistoryPosition::Within;
    if same_instant(t, time(hi)) {
        Bracket::At {
            index: hi,
            position,
        }
    } else if same_instant(t, time(hi - 1)) {
        Bracket::At {
            index: hi - 1,
            position,
        }
    } else {
        Bracket::Between { hi }
    }
}

/// Hermite basis `[h00, h10, h01, h11]` at fraction `alpha` of a segment.
fn hermite_basis(alpha: f64) -> [f64; 4] {
    let alpha2 = alpha * alpha;
    let alpha3 = alpha2 * alpha;
    [
        2.0 * alpha3 - 3.0 * alpha2 + 1.0,
        alpha3 - 2.0 * alpha2 + alpha,
        -2.0 * alpha3 + 3.0 * alpha2,
        alpha3 - alpha2,
    ]
}

fn weights_over(
    len: usize,
    time: impl Fn(usize) -> f64,
    t: f64,
    interp: HistoryInterp,
) -> (HistoryWeights, HistoryPosition) {
    let hi = match bracket(len, &time, t) {
        Bracket::At { index, position } => return (HistoryWeights::single(index), position),
        Bracket::Between { hi } => hi,
    };
    let lo = hi - 1;
    let mut weights = HistoryWeights {
        indices: [0; 4],
        weights: [0.0; 4],
        count: 0,
    };
    let (t_lo, t_hi) = (time(lo), time(hi));
    let dt = t_hi - t_lo;
    let alpha = (t - t_lo) / dt;
    match interp {
        HistoryInterp::ZeroOrderHold => weights.push(lo, 1.0),
        HistoryInterp::Linear => {
            weights.push(lo, 1.0 - alpha);
            weights.push(hi, alpha);
        }
        HistoryInterp::CubicHermite => {
            let [h00, h10, h01, h11] = hermite_basis(alpha);
            // res = h00 x_lo + h10 dt m_lo + h01 x_hi + h11 dt m_hi with
            // m_lo = (x_hi - x_{lo-1}) / span_lo, m_hi = (x_{hi+1} - x_lo) / span_hi.
            let lo_slope = (lo > 0).then(|| h10 * dt / (t_hi - time(lo - 1)));
            let hi_slope = (hi + 1 < len).then(|| h11 * dt / (time(hi + 1) - t_lo));
            if let Some(c) = lo_slope {
                weights.push(lo - 1, -c);
            }
            weights.push(lo, h00 - hi_slope.unwrap_or(0.0));
            weights.push(hi, h01 + lo_slope.unwrap_or(0.0));
            if let Some(c) = hi_slope {
                weights.push(hi + 1, c);
            }
        }
    }
    (weights, HistoryPosition::Within)
}

/// A ring of the most recent time-stamped samples of one channel.
///
/// Logical index 0 is the oldest retained sample and `retained() - 1` the
/// newest. Sample times are strictly increasing and pairwise distinct at
/// [`TIME_RESOLUTION_ULPS`]. A buffer always retains at least one sample.
#[derive(Debug, PartialEq)]
pub struct HistoryBuffer {
    spec: HistoryChannelSpec,
    /// Time of the latest sampling tick taken (MuJoCo's `time_prev`).
    tick: Dd,
    /// Physical slot of the newest sample.
    cursor: usize,
    /// Retained samples, `1..=capacity`.
    len: usize,
    /// `times[capacity]` then `values[capacity * dim]`, physical order.
    data: Vec<f64>,
}

impl Clone for HistoryBuffer {
    fn clone(&self) -> Self {
        Self {
            spec: self.spec,
            tick: self.tick,
            cursor: self.cursor,
            len: self.len,
            data: self.data.clone(),
        }
    }

    /// Reuses this buffer's storage: no allocation between equal channels.
    fn clone_from(&mut self, source: &Self) {
        self.spec = source.spec;
        self.tick = source.tick;
        self.cursor = source.cursor;
        self.len = source.len;
        self.data.clone_from(&source.data);
    }
}

impl HistoryBuffer {
    /// A buffer holding the single sample `initial` at time `t0_s`.
    ///
    /// Reads before `t0_s` return `initial`. The sampling phase starts one
    /// interval before `spec.phase_s()`, so the first tick due is at the phase.
    pub fn new(spec: HistoryChannelSpec, t0_s: f64, initial: &[f64]) -> Result<Self, ControlError> {
        check_sample(&spec, t0_s, initial)?;
        let tick = Dd::from_f64(spec.phase_s) - Dd::from_f64(spec.interval_s);
        if !(tick.hi.is_finite() && tick.lo.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "history sampling phase minus one interval",
            });
        }
        let mut data = vec![0.0; spec.capacity * (1 + spec.dim)];
        data[0] = t0_s;
        data[spec.capacity..spec.capacity + spec.dim].copy_from_slice(initial);
        Ok(Self {
            spec,
            tick,
            cursor: 0,
            len: 1,
            data,
        })
    }

    /// The channel this buffer serves.
    #[must_use]
    pub const fn spec(&self) -> &HistoryChannelSpec {
        &self.spec
    }

    /// Retained samples, at least one.
    #[must_use]
    pub const fn retained(&self) -> usize {
        self.len
    }

    /// Whether the next newer sample drops the oldest.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.len == self.spec.capacity
    }

    fn phys(&self, logical: usize) -> usize {
        (self.cursor + self.spec.capacity + 1 - self.len + logical) % self.spec.capacity
    }

    fn time(&self, logical: usize) -> f64 {
        self.data[self.phys(logical)]
    }

    fn values_at(&self, phys: usize) -> &[f64] {
        let start = self.spec.capacity + phys * self.spec.dim;
        &self.data[start..start + self.spec.dim]
    }

    fn write(&mut self, phys: usize, t: f64, value: &[f64]) {
        self.data[phys] = t;
        let start = self.spec.capacity + phys * self.spec.dim;
        self.data[start..start + self.spec.dim].copy_from_slice(value);
    }

    fn move_slot(&mut self, from: usize, to: usize) {
        let (n, dim) = (self.spec.capacity, self.spec.dim);
        self.data[to] = self.data[from];
        self.data
            .copy_within(n + from * dim..n + (from + 1) * dim, n + to * dim);
    }

    /// Time [s] and values of logical sample `index`, oldest first.
    #[must_use]
    pub fn sample(&self, index: usize) -> Option<(f64, &[f64])> {
        (index < self.len).then(|| {
            let phys = self.phys(index);
            (self.data[phys], self.values_at(phys))
        })
    }

    /// Time of the oldest retained sample [s].
    #[must_use]
    pub fn oldest_time_s(&self) -> f64 {
        self.time(0)
    }

    /// Time of the newest sample [s].
    #[must_use]
    pub fn newest_time_s(&self) -> f64 {
        self.time(self.len - 1)
    }

    /// Insert `value` sampled at `t_s`, keeping times sorted and the newest
    /// `capacity` samples.
    ///
    /// A sample at the same instant as a retained one overwrites its values.
    /// A newer one appends; one between retained samples shifts the later
    /// ones. A full buffer drops its oldest sample in both cases. A sample
    /// older than every retained sample of a full buffer, a non-finite time or
    /// value, or a wrong width is refused and changes nothing.
    pub fn insert(&mut self, t_s: f64, value: &[f64]) -> Result<HistoryInsert, ControlError> {
        check_sample(&self.spec, t_s, value)?;
        let n = self.spec.capacity;
        let newest = self.newest_time_s();
        let at = if t_s > newest && !same_instant(t_s, newest) {
            None
        } else {
            Some(bracket(self.len, |j| self.time(j), t_s))
        };
        match at {
            None
            | Some(Bracket::At {
                position: HistoryPosition::AfterNewest,
                ..
            }) => {
                self.cursor = (self.cursor + 1) % n;
                self.len = (self.len + 1).min(n);
                self.write(self.cursor, t_s, value);
                Ok(HistoryInsert::Appended)
            }
            Some(Bracket::At {
                index,
                position: HistoryPosition::Within,
            }) => {
                // Keep the retained stamp: the instants are the same.
                let phys = self.phys(index);
                let start = n + phys * self.spec.dim;
                self.data[start..start + self.spec.dim].copy_from_slice(value);
                Ok(HistoryInsert::Overwritten)
            }
            Some(Bracket::At {
                position: HistoryPosition::BeforeOldest,
                ..
            }) => {
                if self.is_full() {
                    return Err(sample_error(
                        "sample is older than every retained sample of a full history",
                    ));
                }
                self.insert_before(0, t_s, value);
                Ok(HistoryInsert::Reordered)
            }
            Some(Bracket::Between { hi }) => {
                if self.is_full() {
                    // Drop the oldest: shift logical 1..hi down by one.
                    for j in 0..hi - 1 {
                        let (from, to) = (self.phys(j + 1), self.phys(j));
                        self.move_slot(from, to);
                    }
                    let phys = self.phys(hi - 1);
                    self.write(phys, t_s, value);
                } else {
                    self.insert_before(hi, t_s, value);
                }
                Ok(HistoryInsert::Reordered)
            }
        }
    }

    /// Grow a buffer that is not full and place the sample at logical `index`.
    fn insert_before(&mut self, index: usize, t_s: f64, value: &[f64]) {
        // Appending an empty newest slot keeps every logical index in place.
        self.cursor = (self.cursor + 1) % self.spec.capacity;
        self.len += 1;
        for j in (index..self.len - 1).rev() {
            let (from, to) = (self.phys(j), self.phys(j + 1));
            self.move_slot(from, to);
        }
        let phys = self.phys(index);
        self.write(phys, t_s, value);
    }

    /// Where `t_s` falls relative to the retained samples, without reading.
    pub fn position_of(&self, t_s: f64) -> Result<HistoryPosition, ControlError> {
        check_time(t_s)?;
        Ok(match bracket(self.len, |j| self.time(j), t_s) {
            Bracket::At { position, .. } => position,
            Bracket::Between { .. } => HistoryPosition::Within,
        })
    }

    /// Zero-copy zero-order hold at `t_s`: the latest sample at or before it,
    /// or the oldest sample before the window.
    pub fn held_at(&self, t_s: f64) -> Result<&[f64], ControlError> {
        check_time(t_s)?;
        let index = match bracket(self.len, |j| self.time(j), t_s) {
            Bracket::At { index, .. } => index,
            Bracket::Between { hi } => hi - 1,
        };
        Ok(self.values_at(self.phys(index)))
    }

    /// Read the signal at `t_s` with the channel's mode into `out`.
    pub fn read_at(&self, t_s: f64, out: &mut [f64]) -> Result<HistoryPosition, ControlError> {
        self.interpolate(t_s, self.spec.interp, out)
    }

    /// Read the signal at `now_s - delay_s` with the channel's mode into `out`.
    pub fn read_delayed(
        &self,
        now_s: f64,
        out: &mut [f64],
    ) -> Result<HistoryPosition, ControlError> {
        self.read_at(self.delayed_time(now_s)?, out)
    }

    /// The query time of a delayed read at `now_s` [s].
    pub fn delayed_time(&self, now_s: f64) -> Result<f64, ControlError> {
        check_time(now_s)?;
        let query = now_s - self.spec.delay_s;
        check_time(query)?;
        Ok(query)
    }

    /// Read the signal at `t_s` with mode `interp` into `out`.
    ///
    /// Outside the retained window the nearest end sample is returned
    /// (constant extrapolation). At the same instant as a sample, that sample
    /// is returned exactly in every mode.
    pub fn interpolate(
        &self,
        t_s: f64,
        interp: HistoryInterp,
        out: &mut [f64],
    ) -> Result<HistoryPosition, ControlError> {
        check_time(t_s)?;
        if out.len() != self.spec.dim {
            return Err(sample_error("history read buffer width differs from dim"));
        }
        let hi = match bracket(self.len, |j| self.time(j), t_s) {
            Bracket::At { index, position } => {
                out.copy_from_slice(self.values_at(self.phys(index)));
                return Ok(position);
            }
            Bracket::Between { hi } => hi,
        };
        let lo = hi - 1;
        let (p_lo, p_hi) = (self.phys(lo), self.phys(hi));
        let (x_lo, x_hi) = (self.values_at(p_lo), self.values_at(p_hi));
        let (t_lo, t_hi) = (self.data[p_lo], self.data[p_hi]);
        let dt = t_hi - t_lo;
        let alpha = (t_s - t_lo) / dt;
        match interp {
            HistoryInterp::ZeroOrderHold => out.copy_from_slice(x_lo),
            HistoryInterp::Linear => {
                for ((o, &a), &b) in out.iter_mut().zip(x_lo).zip(x_hi) {
                    *o = a + alpha * (b - a);
                }
            }
            HistoryInterp::CubicHermite => {
                let [h00, h10, h01, h11] = hermite_basis(alpha);
                let before = (lo > 0).then(|| {
                    let p = self.phys(lo - 1);
                    (self.values_at(p), t_hi - self.data[p])
                });
                let after = (hi + 1 < self.len).then(|| {
                    let p = self.phys(hi + 1);
                    (self.values_at(p), self.data[p] - t_lo)
                });
                for (d, o) in out.iter_mut().enumerate() {
                    // Catmull-Rom slopes; zero at the retained ends.
                    let m_lo = before.map_or(0.0, |(x, span)| (x_hi[d] - x[d]) / span);
                    let m_hi = after.map_or(0.0, |(x, span)| (x[d] - x_lo[d]) / span);
                    *o = h00 * x_lo[d] + h10 * dt * m_lo + h01 * x_hi[d] + h11 * dt * m_hi;
                }
            }
        }
        if out.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "interpolated history value",
            });
        }
        Ok(HistoryPosition::Within)
    }

    /// The readout at `t_s` under `interp` as weights on retained samples.
    pub fn weights_at(
        &self,
        t_s: f64,
        interp: HistoryInterp,
    ) -> Result<(HistoryWeights, HistoryPosition), ControlError> {
        check_time(t_s)?;
        Ok(weights_over(self.len, |j| self.time(j), t_s, interp))
    }

    /// Weight a readout at `query_s` would give a sample inserted at `t_new_s`,
    /// as if [`Self::insert`] were called first, without changing the buffer.
    ///
    /// This is the derivative of that readout with respect to the inserted
    /// value. Only an append or an overwrite of the newest sample is
    /// supported; an earlier `t_new_s` is refused.
    pub fn appended_weight(
        &self,
        t_new_s: f64,
        query_s: f64,
        interp: HistoryInterp,
    ) -> Result<f64, ControlError> {
        check_time(t_new_s)?;
        check_time(query_s)?;
        let newest = self.newest_time_s();
        if same_instant(t_new_s, newest) {
            let (weights, _) = weights_over(self.len, |j| self.time(j), query_s, interp);
            return Ok(weights.weight_of(self.len - 1));
        }
        if t_new_s < newest {
            return Err(sample_error(
                "appended weight needs a sample at or after the newest",
            ));
        }
        let len = (self.len + 1).min(self.spec.capacity);
        let drop = usize::from(self.is_full());
        let time = |j: usize| {
            if j + 1 == len {
                t_new_s
            } else {
                self.time(j + drop)
            }
        };
        let (weights, _) = weights_over(len, time, query_s, interp);
        Ok(weights.weight_of(len - 1))
    }

    /// Time of the latest sampling tick taken [s] (MuJoCo's `time_prev`).
    #[must_use]
    pub const fn last_tick_s(&self) -> f64 {
        self.tick.hi
    }

    /// The latest sampling tick taken, as a double-double [s].
    #[must_use]
    pub const fn last_tick(&self) -> Dd {
        self.tick
    }

    /// Time of the next sampling tick [s], or `None` when every call samples.
    #[must_use]
    pub fn next_tick_s(&self) -> Option<f64> {
        (self.spec.interval_s > 0.0).then(|| (self.tick + Dd::from_f64(self.spec.interval_s)).hi)
    }

    /// Whether a sampling tick has elapsed at `t_s`: always for a channel with
    /// zero interval, else when the next tick is at or before `t_s`.
    #[must_use]
    pub fn is_due(&self, t_s: f64) -> bool {
        t_s.is_finite()
            && (self.spec.interval_s <= 0.0
                || reached(self.tick + Dd::from_f64(self.spec.interval_s), t_s))
    }

    /// Advance the phase over every tick elapsed at `t_s` and return their count.
    ///
    /// One tick advances `time_prev += interval` in continuous time, never to
    /// `t_s`. Several elapsed ticks are coalesced: the phase lands on the latest
    /// and the caller takes one sample. Zero means none was due; a channel with
    /// zero interval always returns one and keeps its phase.
    pub fn advance_tick(&mut self, t_s: f64) -> Result<u64, ControlError> {
        check_time(t_s)?;
        let interval = self.spec.interval_s;
        if interval <= 0.0 {
            return Ok(1);
        }
        let step = Dd::from_f64(interval);
        let at = |k: f64| self.tick + Dd::from_f64(k) * step;
        if !reached(at(1.0), t_s) {
            return Ok(0);
        }
        // Ticks closer than the time resolution cannot be told apart at t_s.
        if interval <= 2.0 * TIME_RESOLUTION_ULPS * f64::EPSILON * t_s.abs() {
            return Err(ControlError::NumericalRange {
                what: "history sampling interval is below the time resolution at this time",
            });
        }
        let behind = (Dd::from_f64(t_s) - at(1.0)).hi;
        let mut k = 1.0 + (behind / interval).floor().max(0.0);
        if !(k < 9_007_199_254_740_992.0) {
            return Err(ControlError::NumericalRange {
                what: "elapsed history sampling ticks",
            });
        }
        // The quotient is within a tick or two of the count; settle it exactly.
        while k > 1.0 && !reached(at(k), t_s) {
            k -= 1.0;
        }
        while reached(at(k + 1.0), t_s) {
            k += 1.0;
        }
        let tick = at(k);
        if !(tick.hi.is_finite() && tick.lo.is_finite()) {
            return Err(ControlError::NumericalRange {
                what: "history sampling phase",
            });
        }
        self.tick = tick;
        Ok(k as u64)
    }

    /// Append the exact word image: phase high and low bits, newest physical
    /// slot, retained count, then every stored time and value as its bits.
    pub fn encode_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.tick.hi.to_bits(),
            self.tick.lo.to_bits(),
            self.cursor as u64,
            self.len as u64,
        ]);
        words.extend(self.data.iter().map(|x| x.to_bits()));
    }

    /// The buffer that [`Self::encode_words`] wrote as exactly `words` for `spec`.
    ///
    /// Refuses a wrong count, a non-finite or unnormalized phase, an
    /// out-of-range slot or count, non-finite or unordered retained samples,
    /// and any nonzero word in a slot that holds no sample.
    pub fn decode_words(spec: HistoryChannelSpec, words: &[u64]) -> Result<Self, ControlError> {
        let invalid = || sample_error("history words do not encode a valid buffer");
        if words.len() != spec.state_words() {
            return Err(invalid());
        }
        let (hi, lo) = (f64::from_bits(words[0]), f64::from_bits(words[1]));
        let tick = Dd { hi, lo };
        if !(hi.is_finite() && lo.is_finite()) || Dd::from_pair(hi, lo) != tick {
            return Err(invalid());
        }
        let n = spec.capacity;
        let cursor = usize::try_from(words[2]).map_err(|_| invalid())?;
        let len = usize::try_from(words[3]).map_err(|_| invalid())?;
        if cursor >= n || len == 0 || len > n {
            return Err(invalid());
        }
        let buffer = Self {
            spec,
            tick,
            cursor,
            len,
            data: words[HISTORY_HEADER_WORDS..]
                .iter()
                .map(|&w| f64::from_bits(w))
                .collect(),
        };
        let mut previous: Option<f64> = None;
        for j in 0..len {
            let (t, values) = buffer.sample(j).ok_or_else(invalid)?;
            let ordered = previous.is_none_or(|p| t > p && !same_instant(p, t));
            if !t.is_finite() || !ordered || values.iter().any(|x| !x.is_finite()) {
                return Err(invalid());
            }
            previous = Some(t);
        }
        // Slots outside the window were never written: canonical zero bits.
        for empty in 0..n - len {
            let phys = (cursor + 1 + empty) % n;
            let start = HISTORY_HEADER_WORDS + n + phys * spec.dim;
            if words[HISTORY_HEADER_WORDS + phys] != 0
                || words[start..start + spec.dim].iter().any(|&w| w != 0)
            {
                return Err(invalid());
            }
        }
        Ok(buffer)
    }
}

fn reached(tick: Dd, t_s: f64) -> bool {
    !Dd::from_f64(t_s).lt(tick) || same_instant(tick.hi, t_s)
}

fn check_time(t_s: f64) -> Result<(), ControlError> {
    if t_s.is_finite() {
        Ok(())
    } else {
        Err(sample_error("history time must be finite"))
    }
}

fn check_sample(spec: &HistoryChannelSpec, t_s: f64, value: &[f64]) -> Result<(), ControlError> {
    check_time(t_s)?;
    if value.len() != spec.dim {
        return Err(sample_error("history sample width differs from dim"));
    }
    if value.iter().any(|x| !x.is_finite()) {
        return Err(sample_error("history sample values must be finite"));
    }
    Ok(())
}
