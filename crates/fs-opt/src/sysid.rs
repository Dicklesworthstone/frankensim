//! Robotics system identification core: multi-channel [`TimeSeries`], bound-fixed
//! delayed time windowing ([`apply_delayed_ts_window`]), signal delay/gain/bias
//! transforms ([`SignalTransform`]), box-constrained Levenberg–Marquardt nonlinear
//! least squares ([`least_squares_box`]) with robust M-estimators ([`ResidualNorm`]),
//! and nullspace-aware parameter confidence intervals ([`parameter_confidence_intervals`]).
//!
//! Designed to compose directly with [`crate::pseudo_inertia::LogCholeskyInertia`]
//! for strictly physical rigid-body inertial identification alongside actuator,
//! friction, and sensor-delay parameters.
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]`.
//! - Zero `.mul_add` / FMA, zero `HashMap`.
//! - Uses `fs_math::det::{ln, sqrt}` for bit-reproducible transcendentals.

#![forbid(unsafe_code)]

use core::fmt;
use fs_math::det;
use fs_solver::box_qp::{BoxQpOptions, BoxQpStatus, BoxQpWorkspace, solve_box_qp};

const NORM_TINY: f64 = 1.0e-12;
const JACOBI_TOL: f64 = 1.0e-13;
const JACOBI_MAX_SWEEPS: usize = 64;

/// Standard normal 95% two-sided critical value `Φ⁻¹(0.975)`.
pub const Z_SCORE_95: f64 = 1.959_963_984_540_054;

/// Refusal errors for system-identification primitives.
#[derive(Clone, Debug, PartialEq)]
pub enum SysidError {
    /// An input vector or time series was empty where at least one element is required.
    EmptyInput {
        /// Diagnostic field name.
        field: &'static str,
    },
    /// A scalar input was NaN or infinite where a finite value is required.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Element index.
        index: usize,
    },
    /// Timestamps were not strictly increasing (`times[i] <= times[i - 1]`).
    NonIncreasingTimes {
        /// First offending index `i >= 1`.
        index: usize,
        /// Previous timestamp `times[i - 1]`.
        prev: f64,
        /// Current timestamp `times[i]`.
        curr: f64,
    },
    /// Two inputs had incompatible lengths or dimensions.
    LengthMismatch {
        /// Diagnostic context.
        context: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Invalid box bounds (`lower > upper` or NaN bound).
    InvalidBounds {
        /// Parameter index.
        index: usize,
        /// Lower bound.
        lower: f64,
        /// Upper bound.
        upper: f64,
    },
    /// Invalid time window or delay interval, or window left zero samples.
    InvalidWindow {
        /// Lower time bound `[s]`.
        min_t: f64,
        /// Upper time bound `[s]`.
        max_t: f64,
    },
    /// Invalid solver or loss configuration parameter.
    InvalidParameter {
        /// Parameter name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// The residual callback changed its output dimension between evaluations.
    ResidualLengthChanged {
        /// Residual length from the initial evaluation.
        expected: usize,
        /// Residual length returned by a subsequent evaluation.
        actual: usize,
    },
    /// The normal equations remained numerically singular even at maximum damping.
    SingularNormalEquations,
    /// User residual or Jacobian callback reported a failure.
    CallbackFailed(String),
}

impl fmt::Display for SysidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput { field } => write!(f, "empty input for {field}"),
            Self::NonFinite { field, index } => {
                write!(f, "non-finite value in {field}[{index}]")
            }
            Self::NonIncreasingTimes { index, prev, curr } => write!(
                f,
                "timestamps must be strictly increasing: times[{index}]={curr} <= times[{}]={prev}",
                index - 1
            ),
            Self::LengthMismatch {
                context,
                expected,
                actual,
            } => write!(f, "{context}: expected length {expected}, got {actual}"),
            Self::InvalidBounds {
                index,
                lower,
                upper,
            } => write!(f, "invalid bounds for parameter {index}: [{lower}, {upper}]"),
            Self::InvalidWindow { min_t, max_t } => {
                write!(f, "invalid or empty time window [{min_t}, {max_t}]")
            }
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid parameter {field}={value}")
            }
            Self::ResidualLengthChanged { expected, actual } => write!(
                f,
                "residual length changed mid-optimization: expected {expected}, got {actual}"
            ),
            Self::SingularNormalEquations => {
                write!(f, "normal equations remained singular at maximum damping")
            }
            Self::CallbackFailed(msg) => write!(f, "sysid callback failed: {msg}"),
        }
    }
}

impl std::error::Error for SysidError {}

fn check_finite_slice(field: &'static str, values: &[f64]) -> Result<(), SysidError> {
    for (index, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(SysidError::NonFinite { field, index });
        }
    }
    Ok(())
}

/// Multi-channel sampled trajectory with strictly increasing finite timestamps.
///
/// Data is stored row-major (`len() * channels()`): sample `t` channel `c` is at
/// `data[t * channels + c]`.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeSeries {
    times: Vec<f64>,
    data: Vec<f64>,
    channels: usize,
}

impl TimeSeries {
    /// Construct from strictly increasing `times` and row-major `data` with `channels` columns.
    ///
    /// # Errors
    /// Refuses empty inputs, zero channels, non-finite values, non-increasing times,
    /// or `data.len() != times.len() * channels`.
    pub fn from_flat(
        times: Vec<f64>,
        data: Vec<f64>,
        channels: usize,
    ) -> Result<Self, SysidError> {
        if times.is_empty() {
            return Err(SysidError::EmptyInput { field: "times" });
        }
        if channels == 0 {
            return Err(SysidError::EmptyInput { field: "channels" });
        }
        check_finite_slice("times", &times)?;
        for i in 1..times.len() {
            if times[i] <= times[i - 1] {
                return Err(SysidError::NonIncreasingTimes {
                    index: i,
                    prev: times[i - 1],
                    curr: times[i],
                });
            }
        }
        let expected = times.len().saturating_mul(channels);
        if data.len() != expected {
            return Err(SysidError::LengthMismatch {
                context: "timeseries data",
                expected,
                actual: data.len(),
            });
        }
        check_finite_slice("data", &data)?;
        Ok(Self {
            times,
            data,
            channels,
        })
    }

    /// Construct from `times` and a slice of equal-length sample rows.
    ///
    /// # Errors
    /// Refuses empty inputs, inconsistent row lengths, non-finite values, or non-increasing times.
    pub fn from_rows<R: AsRef<[f64]>>(times: Vec<f64>, rows: &[R]) -> Result<Self, SysidError> {
        if rows.is_empty() {
            return Err(SysidError::EmptyInput { field: "rows" });
        }
        if rows.len() != times.len() {
            return Err(SysidError::LengthMismatch {
                context: "timeseries rows",
                expected: times.len(),
                actual: rows.len(),
            });
        }
        let channels = rows[0].as_ref().len();
        if channels == 0 {
            return Err(SysidError::EmptyInput { field: "channels" });
        }
        let mut data = Vec::with_capacity(times.len() * channels);
        for row in rows {
            let s = row.as_ref();
            if s.len() != channels {
                return Err(SysidError::LengthMismatch {
                    context: "timeseries row width",
                    expected: channels,
                    actual: s.len(),
                });
            }
            data.extend_from_slice(s);
        }
        Self::from_flat(times, data, channels)
    }

    /// Number of time samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Always false for a valid [`TimeSeries`] (included for clippy completeness).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Number of scalar channels per sample.
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Strictly increasing timestamps `[s]`.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// Flattened row-major channel samples (`len() * channels()`).
    #[must_use]
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// First timestamp `[s]`.
    #[must_use]
    pub fn start_time(&self) -> f64 {
        self.times[0]
    }

    /// Last timestamp `[s]`.
    #[must_use]
    pub fn end_time(&self) -> f64 {
        self.times[self.times.len() - 1]
    }

    /// Channel slice at sample index `sample_idx`.
    #[must_use]
    pub fn row(&self, sample_idx: usize) -> &[f64] {
        let start = sample_idx * self.channels;
        &self.data[start..start + self.channels]
    }

    /// Linearly interpolate all channels at a single timestamp `t`, clamping to
    /// boundary samples outside `[start_time(), end_time()]`.
    ///
    /// # Errors
    /// Refuses non-finite `t` or mismatched `out.len() != channels()`.
    pub fn interpolate_at_into(&self, t: f64, out: &mut [f64]) -> Result<(), SysidError> {
        if !t.is_finite() {
            return Err(SysidError::NonFinite {
                field: "query_time",
                index: 0,
            });
        }
        if out.len() != self.channels {
            return Err(SysidError::LengthMismatch {
                context: "interpolate_at_into output",
                expected: self.channels,
                actual: out.len(),
            });
        }
        let n = self.times.len();
        if n == 1 || t <= self.times[0] {
            out.copy_from_slice(self.row(0));
            return Ok(());
        }
        if t >= self.times[n - 1] {
            out.copy_from_slice(self.row(n - 1));
            return Ok(());
        }
        // Smallest index hi such that times[hi] >= t. Since times[0] < t < times[n-1],
        // hi is guaranteed in 1..n.
        let hi = self.times.partition_point(|&ti| ti < t);
        let lo = hi - 1;
        let t0 = self.times[lo];
        let t1 = self.times[hi];
        let alpha = (t - t0) / (t1 - t0);
        let one_minus = 1.0 - alpha;
        let r0 = self.row(lo);
        let r1 = self.row(hi);
        for c in 0..self.channels {
            out[c] = one_minus * r0[c] + alpha * r1[c];
        }
        Ok(())
    }

    /// Linearly interpolate all channels at every timestamp in `query_times`
    /// into caller-provided flat buffer `out` (`query_times.len() * channels()`).
    /// Zero heap allocations.
    ///
    /// # Errors
    /// Refuses non-finite `query_times` or mismatched `out.len()`.
    pub fn interpolate_into(
        &self,
        query_times: &[f64],
        out: &mut [f64],
    ) -> Result<(), SysidError> {
        let expected = query_times.len().saturating_mul(self.channels);
        if out.len() != expected {
            return Err(SysidError::LengthMismatch {
                context: "interpolate_into output",
                expected,
                actual: out.len(),
            });
        }
        for (i, &t) in query_times.iter().enumerate() {
            let start = i * self.channels;
            self.interpolate_at_into(t, &mut out[start..start + self.channels])?;
        }
        Ok(())
    }

    /// Resample this time series onto strictly increasing `query_times`.
    ///
    /// # Errors
    /// Refuses empty, non-finite, or non-increasing `query_times`.
    pub fn resample(&self, query_times: &[f64]) -> Result<Self, SysidError> {
        if query_times.is_empty() {
            return Err(SysidError::EmptyInput {
                field: "query_times",
            });
        }
        let mut out = vec![0.0; query_times.len() * self.channels];
        self.interpolate_into(query_times, &mut out)?;
        Self::from_flat(query_times.to_vec(), out, self.channels)
    }

    /// Resample this time series onto a uniform grid with exact spacing `target_dt > 0`
    /// covering `[start_time(), end_time()]` (MuJoCo Nov-2026 `dfd93c9` ULP-safe spacing).
    ///
    /// Preserves exact requested spacing `t_k = start + k * target_dt` without shrinking
    /// the timestep via `linspace`, and corrects floating-point division rounding so
    /// aligned spans such as `[0.0, 0.3]` at `target_dt = 0.1` produce exact `4` samples
    /// `[0.0, 0.1, 0.2, 0.3]` instead of an extra overshoot sample.
    ///
    /// # Errors
    /// Refuses non-finite or non-positive `target_dt`.
    pub fn resample_by_dt(&self, target_dt: f64) -> Result<Self, SysidError> {
        if !target_dt.is_finite() || target_dt <= 0.0 {
            return Err(SysidError::InvalidParameter {
                field: "target_dt",
                value: target_dt,
            });
        }
        let start = self.start_time();
        let end = self.end_time();
        let span = end - start;
        let mut n_intervals = if span <= 0.0 {
            0usize
        } else {
            let raw = (span / target_dt).ceil();
            if !raw.is_finite() || raw > (usize::MAX - 1) as f64 {
                return Err(SysidError::InvalidParameter {
                    field: "target_dt",
                    value: target_dt,
                });
            }
            raw as usize
        };
        // MuJoCo dfd93c9: division can round an aligned endpoint just above an integer.
        if n_intervals > 0 && start + ((n_intervals - 1) as f64) * target_dt >= end {
            n_intervals -= 1;
        }
        let mut query_times = Vec::with_capacity(n_intervals + 1);
        for k in 0..=n_intervals {
            query_times.push(start + (k as f64) * target_dt);
        }
        self.resample(&query_times)
    }

    /// Split into consecutive non-overlapping multiple-shooting chunks of `chunk_size`
    /// samples each (discarding incomplete trailing samples, matching MuJoCo
    /// `SystemTrajectory.split`).
    ///
    /// # Errors
    /// Refuses `chunk_size < 2` or `self.len() < chunk_size`.
    pub fn split_chunks(&self, chunk_size: usize) -> Result<Vec<Self>, SysidError> {
        if chunk_size < 2 {
            return Err(SysidError::InvalidParameter {
                field: "chunk_size",
                value: chunk_size as f64,
            });
        }
        let n_chunks = self.times.len() / chunk_size;
        if n_chunks == 0 {
            return Err(SysidError::LengthMismatch {
                context: "split_chunks requires at least one full chunk",
                expected: chunk_size,
                actual: self.times.len(),
            });
        }
        let mut out = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let start = c * chunk_size;
            let end = start + chunk_size;
            out.push(Self {
                times: self.times[start..end].to_vec(),
                data: self.data[start * self.channels..end * self.channels].to_vec(),
                channels: self.channels,
            });
        }
        Ok(out)
    }

    /// Select the inclusive sub-window `min_t <= t <= max_t`.
    ///
    /// # Errors
    /// Refuses non-finite bounds, `min_t > max_t`, or an empty resulting window.
    pub fn slice_window(&self, min_t: f64, max_t: f64) -> Result<Self, SysidError> {
        if !min_t.is_finite() || !max_t.is_finite() || min_t > max_t {
            return Err(SysidError::InvalidWindow { min_t, max_t });
        }
        let min_i = self.times.partition_point(|&t| t < min_t);
        let max_i = self.times.partition_point(|&t| t <= max_t);
        if min_i >= max_i {
            return Err(SysidError::InvalidWindow { min_t, max_t });
        }
        let times = self.times[min_i..max_i].to_vec();
        let data = self.data[min_i * self.channels..max_i * self.channels].to_vec();
        Ok(Self {
            times,
            data,
            channels: self.channels,
        })
    }
}

/// Window `reference` to timestamps guaranteed to lie strictly within the valid
/// un-clamped domain of `delayed_source` for *every* delay `d ∈ [min_delay, max_delay]`.
///
/// When `delayed_source` is evaluated at `t - d`, every `t` in the returned series satisfies:
/// `delayed_source.start_time() <= t - d <= delayed_source.end_time()`
/// for all `d ∈ [min_delay, max_delay]` (equivalently
/// `t ∈ [delayed_source.start_time() + max_delay, delayed_source.end_time() + min_delay]`).
///
/// Fixing the comparison window from the *delay bounds* rather than the current delay
/// iterate keeps residual dimensionality constant during optimization and eliminates
/// artificial flat-clamped boundary gradients (MuJoCo 4.x `apply_delayed_ts_window`).
///
/// # Errors
/// Refuses non-finite delays, `min_delay > max_delay`, or an empty overlap window.
pub fn apply_delayed_ts_window(
    reference: &TimeSeries,
    delayed_source: &TimeSeries,
    min_delay: f64,
    max_delay: f64,
) -> Result<TimeSeries, SysidError> {
    if !min_delay.is_finite() || !max_delay.is_finite() || min_delay > max_delay {
        return Err(SysidError::InvalidWindow {
            min_t: min_delay,
            max_t: max_delay,
        });
    }
    let min_t = delayed_source.start_time() + max_delay;
    let max_t = delayed_source.end_time() + min_delay;
    reference.slice_window(min_t, max_t)
}

/// Affine + time-delay sensor/command signal model:
/// `y_out(t) = gain * y_in(t - delay_s) + bias`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalTransform {
    /// Positive delay shifts `y_in` later in time (`y_out(t)` samples `y_in(t - delay_s)`).
    pub delay_s: f64,
    /// Multiplicative sensor/actuator gain (default `1.0`).
    pub gain: f64,
    /// Additive sensor/actuator offset (default `0.0`).
    pub bias: f64,
}

impl Default for SignalTransform {
    fn default() -> Self {
        Self {
            delay_s: 0.0,
            gain: 1.0,
            bias: 0.0,
        }
    }
}

impl SignalTransform {
    /// Evaluate `gain * source(t - delay_s) + bias` for every `t` in `query_times`
    /// into caller-allocated flat buffer `out` (`query_times.len() * source.channels()`).
    /// Zero heap allocations.
    ///
    /// # Errors
    /// Refuses non-finite transform parameters, non-finite `query_times`, or mismatched `out.len()`.
    pub fn apply_into(
        self,
        source: &TimeSeries,
        query_times: &[f64],
        out: &mut [f64],
    ) -> Result<(), SysidError> {
        if !self.delay_s.is_finite() {
            return Err(SysidError::NonFinite {
                field: "delay_s",
                index: 0,
            });
        }
        if !self.gain.is_finite() {
            return Err(SysidError::NonFinite {
                field: "gain",
                index: 0,
            });
        }
        if !self.bias.is_finite() {
            return Err(SysidError::NonFinite {
                field: "bias",
                index: 0,
            });
        }
        let channels = source.channels();
        let expected = query_times.len().saturating_mul(channels);
        if out.len() != expected {
            return Err(SysidError::LengthMismatch {
                context: "SignalTransform::apply_into output",
                expected,
                actual: out.len(),
            });
        }
        for (i, &t) in query_times.iter().enumerate() {
            let start = i * channels;
            let row_out = &mut out[start..start + channels];
            source.interpolate_at_into(t - self.delay_s, row_out)?;
            for v in row_out.iter_mut() {
                *v = self.gain * *v + self.bias;
            }
        }
        Ok(())
    }

    /// Evaluate and return a new [`TimeSeries`] on `query_times`.
    ///
    /// # Errors
    /// Refuses invalid transform parameters or invalid `query_times`.
    pub fn apply(
        self,
        source: &TimeSeries,
        query_times: &[f64],
    ) -> Result<TimeSeries, SysidError> {
        if query_times.is_empty() {
            return Err(SysidError::EmptyInput {
                field: "query_times",
            });
        }
        let mut out = vec![0.0; query_times.len() * source.channels()];
        self.apply_into(source, query_times, &mut out)?;
        TimeSeries::from_flat(query_times.to_vec(), out, source.channels())
    }
}

/// Normalize a row-major `(n_timesteps × n_channels)` residual vector per channel by
/// `||measured[:, c]||_2 / sqrt(2)`, leaving zero-signal measured channels unscaled
/// (`scale = 1.0`) so stationary channels stay finite and nonzero (MuJoCo Nov-2026 `5babbee`).
///
/// # Errors
/// Refuses dimension mismatches or non-finite inputs.
pub fn normalize_residual_by_measured_into(
    residual: &[f64],
    measured: &TimeSeries,
    out: &mut [f64],
) -> Result<(), SysidError> {
    let n_steps = measured.len();
    let channels = measured.channels();
    let total = n_steps.saturating_mul(channels);
    if residual.len() != total {
        return Err(SysidError::LengthMismatch {
            context: "normalize_residual_by_measured residual",
            expected: total,
            actual: residual.len(),
        });
    }
    if out.len() != total {
        return Err(SysidError::LengthMismatch {
            context: "normalize_residual_by_measured output",
            expected: total,
            actual: out.len(),
        });
    }
    check_finite_slice("residual", residual)?;
    let inv_sqrt2 = 1.0 / det::sqrt(2.0);
    let mut inv_scales = vec![1.0_f64; channels];
    for c in 0..channels {
        let mut sum_sq = 0.0_f64;
        for t in 0..n_steps {
            let v = measured.data()[t * channels + c];
            sum_sq += v * v;
        }
        let scale = det::sqrt(sum_sq) * inv_sqrt2;
        if scale > 0.0 && scale.is_finite() {
            inv_scales[c] = 1.0 / scale;
        }
    }
    for t in 0..n_steps {
        let row_off = t * channels;
        for c in 0..channels {
            out[row_off + c] = residual[row_off + c] * inv_scales[c];
        }
    }
    Ok(())
}

/// Allocating convenience wrapper around [`normalize_residual_by_measured_into`] (`5babbee`).
pub fn normalize_residual_by_measured(
    residual: &[f64],
    measured: &TimeSeries,
) -> Result<Vec<f64>, SysidError> {
    let mut out = vec![0.0_f64; residual.len()];
    normalize_residual_by_measured_into(residual, measured, &mut out)?;
    Ok(out)
}

/// Wildcard glob matcher (`*` matches 0+ chars, `?` matches 1 char) for channel names
/// in [`ChannelSignalTransform`].
fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Per-channel delay specification with static optimization bounds `[min_delay_s, max_delay_s]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelDelayRule {
    /// Channel name or wildcard glob pattern (`*`, `?`).
    pub pattern: String,
    /// Current delay iterate `[s]` (positive shifts source later in time).
    pub delay_s: f64,
    /// Static lower bound on delay `[s]`.
    pub min_delay_s: f64,
    /// Static upper bound on delay `[s]`.
    pub max_delay_s: f64,
}

/// Per-channel affine modifier (`gain * x + bias`).
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelAffineRule {
    /// Channel name or wildcard glob pattern (`*`, `?`).
    pub pattern: String,
    /// Multiplicative gain.
    pub gain: f64,
    /// Additive bias.
    pub bias: f64,
}

/// Multi-channel signal transform supporting per-column delays, gains, and biases with
/// active-column-bounded window calculation (MuJoCo Nov-2026 `79b8cc5`).
///
/// When multiple rules match a channel, the **last matching rule wins** (matching
/// MuJoCo `signal_transform.py`). Columns with no matching delay rule have exact delay `0.0`,
/// and rules that match **zero** active columns (or are completely overridden by a later rule)
/// do **not** shrink the valid time window!
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChannelSignalTransform {
    /// Ordered per-channel delay rules (last matching rule wins).
    pub delay_rules: Vec<ChannelDelayRule>,
    /// Ordered per-channel affine rules applied sequentially per matched column.
    pub affine_rules: Vec<ChannelAffineRule>,
}

impl ChannelSignalTransform {
    /// Create an empty identity multi-channel transform.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a per-channel delay rule with static optimization bounds.
    pub fn with_delay(
        mut self,
        pattern: impl Into<String>,
        delay_s: f64,
        min_delay_s: f64,
        max_delay_s: f64,
    ) -> Self {
        self.delay_rules.push(ChannelDelayRule {
            pattern: pattern.into(),
            delay_s,
            min_delay_s,
            max_delay_s,
        });
        self
    }

    /// Append a per-channel multiplicative gain + additive bias rule.
    pub fn with_affine(mut self, pattern: impl Into<String>, gain: f64, bias: f64) -> Self {
        self.affine_rules.push(ChannelAffineRule {
            pattern: pattern.into(),
            gain,
            bias,
        });
        self
    }

    /// Compute the active delay bounds `(min_delay, max_delay)` strictly across the
    /// active signal columns named in `channel_names` (MuJoCo `79b8cc5`).
    ///
    /// Unused delay rules whose patterns match no column in `channel_names`, or rules
    /// completely superseded by a later matching rule, do not clip the returned window.
    ///
    /// # Errors
    /// Refuses non-finite bounds or `min_delay_s > max_delay_s` on any matched rule.
    pub fn active_delay_bounds(&self, channel_names: &[&str]) -> Result<(f64, f64), SysidError> {
        if channel_names.is_empty() {
            return Ok((0.0, 0.0));
        }
        let mut col_min = vec![0.0_f64; channel_names.len()];
        let mut col_max = vec![0.0_f64; channel_names.len()];
        for rule in &self.delay_rules {
            for (c, &name) in channel_names.iter().enumerate() {
                if glob_match(&rule.pattern, name) {
                    if !rule.min_delay_s.is_finite()
                        || !rule.max_delay_s.is_finite()
                        || rule.min_delay_s > rule.max_delay_s
                    {
                        return Err(SysidError::InvalidWindow {
                            min_t: rule.min_delay_s,
                            max_t: rule.max_delay_s,
                        });
                    }
                    col_min[c] = rule.min_delay_s;
                    col_max[c] = rule.max_delay_s;
                }
            }
        }
        let mut min_d = col_min[0];
        let mut max_d = col_max[0];
        for c in 1..channel_names.len() {
            if col_min[c] < min_d {
                min_d = col_min[c];
            }
            if col_max[c] > max_d {
                max_d = col_max[c];
            }
        }
        Ok((min_d, max_d))
    }

    /// Window `reference` to timestamps strictly inside the un-clamped domain of
    /// `delayed_source` for all active column delay bounds (`79b8cc5`).
    pub fn apply_window(
        &self,
        reference: &TimeSeries,
        delayed_source: &TimeSeries,
        channel_names: &[&str],
    ) -> Result<TimeSeries, SysidError> {
        if channel_names.len() != reference.channels() {
            return Err(SysidError::LengthMismatch {
                context: "channel_names vs reference.channels()",
                expected: reference.channels(),
                actual: channel_names.len(),
            });
        }
        let (min_d, max_d) = self.active_delay_bounds(channel_names)?;
        apply_delayed_ts_window(reference, delayed_source, min_d, max_d)
    }

    /// Evaluate per-column delayed + affine-transformed values of `source` at
    /// `query_times` into row-major `out` (`query_times.len() * source.channels()`).
    pub fn apply_into(
        &self,
        source: &TimeSeries,
        channel_names: &[&str],
        query_times: &[f64],
        out: &mut [f64],
    ) -> Result<(), SysidError> {
        let channels = source.channels();
        if channel_names.len() != channels {
            return Err(SysidError::LengthMismatch {
                context: "channel_names vs source.channels()",
                expected: channels,
                actual: channel_names.len(),
            });
        }
        let expected = query_times.len().saturating_mul(channels);
        if out.len() != expected {
            return Err(SysidError::LengthMismatch {
                context: "ChannelSignalTransform::apply_into output",
                expected,
                actual: out.len(),
            });
        }
        let mut delays = vec![0.0_f64; channels];
        for rule in &self.delay_rules {
            if !rule.delay_s.is_finite() {
                return Err(SysidError::NonFinite {
                    field: "delay_s",
                    index: 0,
                });
            }
            for (c, &name) in channel_names.iter().enumerate() {
                if glob_match(&rule.pattern, name) {
                    delays[c] = rule.delay_s;
                }
            }
        }
        let mut gains = vec![1.0_f64; channels];
        let mut biases = vec![0.0_f64; channels];
        for rule in &self.affine_rules {
            if !rule.gain.is_finite() {
                return Err(SysidError::NonFinite {
                    field: "gain",
                    index: 0,
                });
            }
            if !rule.bias.is_finite() {
                return Err(SysidError::NonFinite {
                    field: "bias",
                    index: 0,
                });
            }
            for (c, &name) in channel_names.iter().enumerate() {
                if glob_match(&rule.pattern, name) {
                    gains[c] *= rule.gain;
                    biases[c] = biases[c] * rule.gain + rule.bias;
                }
            }
        }
        let mut scratch_row = vec![0.0_f64; channels];
        for (i, &t) in query_times.iter().enumerate() {
            let row_off = i * channels;
            // Fast path when all columns share the same delay.
            let first_d = delays[0];
            let uniform_delay = delays.iter().all(|&d| d == first_d);
            if uniform_delay {
                source.interpolate_at_into(t - first_d, &mut out[row_off..row_off + channels])?;
                for c in 0..channels {
                    out[row_off + c] = gains[c] * out[row_off + c] + biases[c];
                }
            } else {
                for c in 0..channels {
                    source.interpolate_at_into(t - delays[c], &mut scratch_row)?;
                    out[row_off + c] = gains[c] * scratch_row[c] + biases[c];
                }
            }
        }
        Ok(())
    }
}

/// Robust M-estimator loss applied elementwise to the residual vector `r ∈ ℝᵐ`.
///
/// Every variant defines:
/// - scalar loss `ρ(r_i)` summed to `L(x) = Σ_i ρ(r_i(x))`,
/// - exact derivative `ψ(r_i) = ρ'(r_i)` giving the exact gradient `g = Jᵀ ψ(r)`,
/// - strictly positive IRLS Gauss–Newton weight `w(r_i) = ψ(r_i) / r_i > 0`
///   giving a guaranteed symmetric positive-semidefinite Gauss–Newton curvature
///   matrix `H_gn = Jᵀ diag(w(r)) J ≽ 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResidualNorm {
    /// Standard squared error: `ρ(r) = 0.5 r²`, `ψ(r) = r`, `w(r) = 1`.
    Quadratic,
    /// Huber M-estimator with transition scale `delta > 0`:
    /// quadratic for `|r| <= delta`, linear `delta * (|r| - 0.5 * delta)` for `|r| > delta`.
    Huber {
        /// Positive transition threshold `δ > 0`.
        delta: f64,
    },
    /// Cauchy / Lorentzian M-estimator with scale `delta > 0`:
    /// `ρ(r) = 0.5 δ² ln(1 + (r / δ)²)`, heavily down-weighting gross sensor outliers.
    Cauchy {
        /// Positive outlier scale `δ > 0`.
        delta: f64,
    },
}

impl ResidualNorm {
    /// Validate norm parameters.
    ///
    /// # Errors
    /// Refuses non-finite or non-positive `delta`.
    pub fn validate(self) -> Result<(), SysidError> {
        match self {
            Self::Quadratic => Ok(()),
            Self::Huber { delta } | Self::Cauchy { delta } => {
                if !delta.is_finite() || delta <= 0.0 {
                    Err(SysidError::InvalidParameter {
                        field: "delta",
                        value: delta,
                    })
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Evaluate `(loss, psi, irls_weight)` for one scalar residual `r`.
    #[must_use]
    pub fn eval_scalar(self, r: f64) -> (f64, f64, f64) {
        match self {
            Self::Quadratic => (0.5 * r * r, r, 1.0),
            Self::Huber { delta } => {
                let a = r.abs();
                if a <= delta {
                    (0.5 * r * r, r, 1.0)
                } else {
                    let loss = delta * (a - 0.5 * delta);
                    let psi = if r >= 0.0 { delta } else { -delta };
                    let w = delta / a;
                    (loss, psi, w)
                }
            }
            Self::Cauchy { delta } => {
                let u = r / delta;
                let denom = 1.0 + u * u;
                let loss = 0.5 * delta * delta * det::ln(denom);
                let w = 1.0 / denom;
                let psi = r * w;
                (loss, psi, w)
            }
        }
    }

    /// Evaluate total scalar cost `L(r) = Σ_i ρ(r_i)`.
    #[must_use]
    pub fn total_cost(self, residual: &[f64]) -> f64 {
        let mut sum = 0.0;
        for &r in residual {
            sum += self.eval_scalar(r).0;
        }
        sum
    }

    /// Evaluate cancellation-free scalar cost reduction `L(old_r) - L(new_r)`.
    ///
    /// Computes `0.5 * (r0 - r1) * (r0 + r1)` in quadratic branches so non-zero-residual
    /// problems preserve 8–12 extra digits of decrease precision near the optimum where
    /// `L(old_r) - L(new_r)` would otherwise underflow `ulp(L)`.
    #[must_use]
    pub fn cost_reduction(self, old_residual: &[f64], new_residual: &[f64]) -> f64 {
        let mut sum = 0.0;
        for (&r0, &r1) in old_residual.iter().zip(new_residual.iter()) {
            let dr = match self {
                Self::Quadratic => 0.5 * (r0 - r1) * (r0 + r1),
                Self::Huber { delta } => {
                    let a0 = r0.abs();
                    let a1 = r1.abs();
                    if a0 <= delta && a1 <= delta {
                        0.5 * (r0 - r1) * (r0 + r1)
                    } else if a0 > delta && a1 > delta {
                        delta * (a0 - a1)
                    } else {
                        self.eval_scalar(r0).0 - self.eval_scalar(r1).0
                    }
                }
                Self::Cauchy { delta } => {
                    let d2 = delta * delta;
                    let denom1 = d2 + r1 * r1;
                    let ratio_minus_1 = ((r0 - r1) * (r0 + r1)) / denom1;
                    if ratio_minus_1.abs() < 0.25 {
                        // Exact 0.5 * delta^2 * ln(1 + ratio_minus_1) via det::ln(1 + x)
                        // or low-cancellation series for tiny |x|.
                        let x = ratio_minus_1;
                        if x.abs() < 1.0e-5 {
                            0.5 * d2 * x * (1.0 - x * (0.5 - x * (1.0 / 3.0 - 0.25 * x)))
                        } else {
                            0.5 * d2 * det::ln(1.0 + x)
                        }
                    } else {
                        self.eval_scalar(r0).0 - self.eval_scalar(r1).0
                    }
                }
            };
            sum += dr;
        }
        sum
    }

    /// Assemble exact gradient `g = Jᵀ ψ(r)` and PSD Gauss–Newton Hessian `H = Jᵀ diag(w) J`
    /// from row-major Jacobian `jac` (`m × n`, `m = residual.len()`).
    ///
    /// # Errors
    /// Refuses invalid norm parameters or dimension mismatches.
    pub fn grad_hess_into(
        self,
        residual: &[f64],
        jac: &[f64],
        n_params: usize,
        grad_out: &mut [f64],
        hess_out: &mut [f64],
    ) -> Result<f64, SysidError> {
        self.validate()?;
        let m = residual.len();
        if jac.len() != m.saturating_mul(n_params) {
            return Err(SysidError::LengthMismatch {
                context: "residual Jacobian",
                expected: m.saturating_mul(n_params),
                actual: jac.len(),
            });
        }
        if grad_out.len() != n_params {
            return Err(SysidError::LengthMismatch {
                context: "gradient output",
                expected: n_params,
                actual: grad_out.len(),
            });
        }
        if hess_out.len() != n_params.saturating_mul(n_params) {
            return Err(SysidError::LengthMismatch {
                context: "Hessian output",
                expected: n_params.saturating_mul(n_params),
                actual: hess_out.len(),
            });
        }
        grad_out.fill(0.0);
        hess_out.fill(0.0);
        let mut total_cost = 0.0;
        for row_i in 0..m {
            let (loss, psi, w) = self.eval_scalar(residual[row_i]);
            total_cost += loss;
            let j_row = &jac[row_i * n_params..(row_i + 1) * n_params];
            for a in 0..n_params {
                let ja = j_row[a];
                grad_out[a] += ja * psi;
                let wja = w * ja;
                let h_row = a * n_params;
                for b in a..n_params {
                    hess_out[h_row + b] += wja * j_row[b];
                }
            }
        }
        // Symmetrize lower triangle identically.
        for a in 0..n_params {
            for b in (a + 1)..n_params {
                hess_out[b * n_params + a] = hess_out[a * n_params + b];
            }
        }
        Ok(total_cost)
    }
}

/// Diagonal damping metric / variable scaling inside [`least_squares_box`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParameterScaling {
    /// Unit diagonal damping `λ I`.
    None,
    /// Scale-invariant Jacobian column-norm damping `λ diag(||J[:, j]||₂²)`.
    JacobianColumnNorm,
    /// Log-space reparameterization `u_j = ln(x_j)` for strictly positive parameters
    /// (`lower[j] > 0`), with chain-rule Jacobian `J_u[:, j] = x_j * J_x[:, j]` and
    /// Jacobian column-norm damping in log space (ideal for multi-decade stiffness/damping/mass).
    LogSpace,
}

/// Finite-difference scheme used when no analytical Jacobian callback is supplied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiniteDiffMode {
    /// Forward/backward 1-sided difference (1 extra residual evaluation per parameter).
    OneSided,
    /// Central 2-sided difference (2 extra evaluations per interior parameter, 1-sided at active bounds).
    Central,
}

/// Configuration for [`least_squares_box`].
#[derive(Clone, Debug, PartialEq)]
pub struct LeastSquaresConfig {
    /// Maximum number of outer Levenberg–Marquardt iterations (default `100`).
    pub max_iters: usize,
    /// Robust residual loss norm (default [`ResidualNorm::Quadratic`]).
    pub norm: ResidualNorm,
    /// Diagonal damping scaling mode (default [`ParameterScaling::JacobianColumnNorm`]).
    pub scaling: ParameterScaling,
    /// Finite-difference mode when analytical Jacobian is not provided (default [`FiniteDiffMode::Central`]).
    pub fd_mode: FiniteDiffMode,
    /// Relative finite-difference step `h_j = fd_eps * max(1, |x_j|)` (default `1e-6`).
    pub fd_eps: f64,
    /// Stop when `||proj_grad(x)||_∞ <= grad_tol` (default `1e-9`).
    pub grad_tol: f64,
    /// Stop when `||step||_∞ <= step_tol * (1 + ||x||_∞)` (default `1e-10`).
    pub step_tol: f64,
    /// Stop when relative cost improvement `actual / max(1, cost) <= cost_tol` (default `1e-12`).
    pub cost_tol: f64,
    /// Initial Levenberg–Marquardt damping factor `λ₀` (default `1e-3`).
    pub initial_lambda: f64,
    /// Minimum damping factor `λ_min` (default `1e-12`).
    pub min_lambda: f64,
    /// Maximum damping factor `λ_max` (default `1e12`).
    pub max_lambda: f64,
    /// Maximum active-set box-QP inner iterations per LM subproblem (default `64`).
    pub max_qp_iters: usize,
    /// Nudge initial guess `x0` slightly inside `(lower, upper)` if sitting directly on a
    /// finite box bound, avoiding 1-sided FD collapse on iteration 0 (default `false`).
    pub move_off_bounds: bool,
    /// When using an analytical Jacobian ([`least_squares_box_with_jac`]), run an initial
    /// central finite-difference derivative verification at `x0` and report
    /// `LeastSquaresReport::max_jacobian_fd_error` (default `false`).
    pub check_derivatives: bool,
    /// Record per-iteration [`IterLog`] entries in `LeastSquaresReport::trace` (default `false`).
    pub record_trace: bool,
}

impl Default for LeastSquaresConfig {
    fn default() -> Self {
        Self {
            max_iters: 100,
            norm: ResidualNorm::Quadratic,
            scaling: ParameterScaling::JacobianColumnNorm,
            fd_mode: FiniteDiffMode::Central,
            fd_eps: 1.0e-6,
            grad_tol: 1.0e-9,
            step_tol: 1.0e-10,
            cost_tol: 1.0e-12,
            initial_lambda: 1.0e-3,
            min_lambda: 1.0e-12,
            max_lambda: 1.0e12,
            max_qp_iters: 64,
            move_off_bounds: false,
            check_derivatives: false,
            record_trace: false,
        }
    }
}

impl LeastSquaresConfig {
    fn validate(&self) -> Result<(), SysidError> {
        self.norm.validate()?;
        if !self.fd_eps.is_finite() || self.fd_eps <= 0.0 {
            return Err(SysidError::InvalidParameter {
                field: "fd_eps",
                value: self.fd_eps,
            });
        }
        if !self.grad_tol.is_finite() || self.grad_tol < 0.0 {
            return Err(SysidError::InvalidParameter {
                field: "grad_tol",
                value: self.grad_tol,
            });
        }
        if !self.step_tol.is_finite() || self.step_tol < 0.0 {
            return Err(SysidError::InvalidParameter {
                field: "step_tol",
                value: self.step_tol,
            });
        }
        if !self.cost_tol.is_finite() || self.cost_tol < 0.0 {
            return Err(SysidError::InvalidParameter {
                field: "cost_tol",
                value: self.cost_tol,
            });
        }
        if !self.initial_lambda.is_finite()
            || !self.min_lambda.is_finite()
            || !self.max_lambda.is_finite()
            || self.min_lambda <= 0.0
            || self.initial_lambda < self.min_lambda
            || self.max_lambda < self.initial_lambda
        {
            return Err(SysidError::InvalidParameter {
                field: "initial_lambda",
                value: self.initial_lambda,
            });
        }
        Ok(())
    }
}

/// Reason [`least_squares_box`] terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeastSquaresStatus {
    /// Projected gradient infinity norm reached `grad_tol`.
    GradientConverged,
    /// Accepted step infinity norm reached `step_tol`.
    StepConverged,
    /// Relative cost reduction reached `cost_tol`.
    CostConverged,
    /// Damping reached `max_lambda` without finding a strictly decreasing step.
    DampingSaturated,
    /// Reached `max_iters`.
    MaxIterations,
}

/// Single-iteration trace record emitted when `LeastSquaresConfig::record_trace` is `true`
/// (matching MuJoCo `minimize.py::IterLog`).
#[derive(Clone, Debug, PartialEq)]
pub struct IterLog {
    /// Zero-based outer iteration index (`0` = initial iterate).
    pub iteration: usize,
    /// Parameter iterate `x` in physical space.
    pub x: Vec<f64>,
    /// Objective cost `L(x)`.
    pub cost: f64,
    /// Accepted cost reduction `L(x_prev) - L(x)` (`0.0` at iteration `0`).
    pub reduction: f64,
    /// Regularizer / LM damping factor `λ`.
    pub lambda: f64,
    /// Projected gradient infinity norm.
    pub projected_grad_inf: f64,
    /// Accepted physical step infinity norm (`0.0` at iteration `0`).
    pub step_inf: f64,
}

/// Solution and diagnostics returned by [`least_squares_box`], [`least_squares_box_batched`],
/// and [`least_squares_box_with_jac`].
#[derive(Clone, Debug, PartialEq)]
pub struct LeastSquaresReport {
    /// Optimal parameter vector `x* ∈ [lower, upper]`.
    pub x: Vec<f64>,
    /// Final residual vector `r(x*) ∈ ℝᵐ`.
    pub residual: Vec<f64>,
    /// Final row-major Jacobian `J(x*) ∈ ℝ^{m × n}` in physical coordinates.
    pub jacobian: Vec<f64>,
    /// Final scalar objective cost `Σ_i ρ(r_i(x*))`.
    pub cost: f64,
    /// Initial scalar objective cost `Σ_i ρ(r_i(x₀))`.
    pub initial_cost: f64,
    /// Initial Gauss–Newton normal-matrix condition number `λ_max(J₀ᵀ J₀) / λ_min(J₀ᵀ J₀)`
    /// (`f64::INFINITY` when singular or rank-deficient).
    pub initial_condition_number: f64,
    /// Maximum absolute discrepancy `||J_analytic - J_fd||_∞` at `x₀` when
    /// `LeastSquaresConfig::check_derivatives` is `true` in [`least_squares_box_with_jac`].
    pub max_jacobian_fd_error: Option<f64>,
    /// Final projected gradient infinity norm.
    pub projected_grad_inf: f64,
    /// Final Levenberg–Marquardt damping factor `λ`.
    pub final_lambda: f64,
    /// Number of outer iterations completed.
    pub iterations: usize,
    /// Number of accepted parameter updates.
    pub accepted_steps: usize,
    /// Total residual function evaluations.
    pub residual_evals: usize,
    /// Total Jacobian evaluations (analytical or finite-difference).
    pub jacobian_evals: usize,
    /// Optional per-iteration trace when `LeastSquaresConfig::record_trace` is `true`.
    pub trace: Vec<IterLog>,
    /// Termination reason.
    pub status: LeastSquaresStatus,
}

/// Solve a box-constrained nonlinear least-squares problem using finite-difference
/// Jacobians, Fletcher gain-ratio Levenberg–Marquardt damping, Jacobian column
/// scaling, robust M-estimator norms, and an exact projected-Newton box-QP step:
///
/// `min_{lower <= x <= upper}  Σ_i ρ(r_i(x))`.
///
/// Bounds may use `f64::NEG_INFINITY` / `f64::INFINITY` for unconstrained directions.
///
/// # Errors
/// Refuses invalid bounds, empty or non-finite initial guesses, invalid config,
/// non-finite residuals, or residual length changes.
pub fn least_squares_box<F>(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: &LeastSquaresConfig,
    mut residual_fn: F,
) -> Result<LeastSquaresReport, SysidError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SysidError>,
{
    least_squares_box_batched(x0, lower, upper, config, |batch| {
        let mut out = Vec::with_capacity(batch.len());
        for cand in batch {
            out.push(residual_fn(cand)?);
        }
        Ok(out)
    })
}

/// Batched-evaluation sibling of [`least_squares_box`] that dispatches all finite-difference
/// perturbations for one Jacobian evaluation in a **single** call to `eval_batch(&candidates)`
/// (enabling parallel rollouts across `(n_fd * n_chunks)` workers with 0-ULP bit-identical
/// iterates relative to sequential [`least_squares_box`]).
///
/// # Errors
/// Refuses invalid bounds, invalid config, batch-size mismatch, or non-finite residuals.
pub fn least_squares_box_batched<B>(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: &LeastSquaresConfig,
    mut eval_batch: B,
) -> Result<LeastSquaresReport, SysidError>
where
    B: FnMut(&[Vec<f64>]) -> Result<Vec<Vec<f64>>, SysidError>,
{
    let fd_mode = config.fd_mode;
    let fd_eps = config.fd_eps;
    let mut residual_evals = 0usize;

    let report = least_squares_box_internal(
        x0,
        lower,
        upper,
        config,
        &mut |batch| {
            residual_evals += batch.len();
            let res = eval_batch(batch)?;
            if res.len() != batch.len() {
                return Err(SysidError::LengthMismatch {
                    context: "least_squares_box_batched batch output",
                    expected: batch.len(),
                    actual: res.len(),
                });
            }
            Ok(res)
        },
        &mut |x, r0, jac_out, batch_fn| {
            let n = x.len();
            let m = r0.len();
            let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(2 * n);
            enum ColPlan {
                Zero,
                Central { pos_idx: usize, neg_idx: usize, inv_den: f64 },
                OneSided { pert_idx: usize, inv_step: f64 },
            }
            let mut plans = Vec::with_capacity(n);
            for col in 0..n {
                let xi = x[col];
                let lo = lower[col];
                let hi = upper[col];
                let h_nom = fd_eps * xi.abs().max(1.0);
                if hi - lo == 0.0 {
                    plans.push(ColPlan::Zero);
                    continue;
                }
                let h_pos = (hi - xi).min(h_nom);
                let h_neg = (xi - lo).min(h_nom);
                match fd_mode {
                    FiniteDiffMode::Central
                        if h_pos > 1.0e-12 * h_nom && h_neg > 1.0e-12 * h_nom =>
                    {
                        let mut xp = x.to_vec();
                        xp[col] = xi + h_pos;
                        let pos_idx = candidates.len();
                        candidates.push(xp);
                        let mut xm = x.to_vec();
                        xm[col] = xi - h_neg;
                        let neg_idx = candidates.len();
                        candidates.push(xm);
                        plans.push(ColPlan::Central {
                            pos_idx,
                            neg_idx,
                            inv_den: 1.0 / (h_pos + h_neg),
                        });
                    }
                    _ => {
                        let (step, forward) = if h_pos >= h_neg {
                            (h_pos, true)
                        } else {
                            (h_neg, false)
                        };
                        if step <= 0.0 {
                            plans.push(ColPlan::Zero);
                            continue;
                        }
                        let mut xp = x.to_vec();
                        xp[col] = if forward { xi + step } else { xi - step };
                        let pert_idx = candidates.len();
                        candidates.push(xp);
                        plans.push(ColPlan::OneSided {
                            pert_idx,
                            inv_step: if forward { 1.0 / step } else { -1.0 / step },
                        });
                    }
                }
            }
            let results = if candidates.is_empty() {
                Vec::new()
            } else {
                let res = batch_fn(&candidates)?;
                for r in &res {
                    if r.len() != m {
                        return Err(SysidError::ResidualLengthChanged {
                            expected: m,
                            actual: r.len(),
                        });
                    }
                    check_finite_slice("residual", r)?;
                }
                res
            };
            for (col, plan) in plans.into_iter().enumerate() {
                match plan {
                    ColPlan::Zero => {
                        for row in 0..m {
                            jac_out[row * n + col] = 0.0;
                        }
                    }
                    ColPlan::Central {
                        pos_idx,
                        neg_idx,
                        inv_den,
                    } => {
                        let rp = &results[pos_idx];
                        let rm = &results[neg_idx];
                        for row in 0..m {
                            jac_out[row * n + col] = (rp[row] - rm[row]) * inv_den;
                        }
                    }
                    ColPlan::OneSided { pert_idx, inv_step } => {
                        let rp = &results[pert_idx];
                        for row in 0..m {
                            jac_out[row * n + col] = (rp[row] - r0[row]) * inv_step;
                        }
                    }
                }
            }
            Ok(())
        },
        false,
    )?;

    Ok(LeastSquaresReport {
        residual_evals: report.residual_evals + residual_evals,
        ..report
    })
}

/// Solve a box-constrained nonlinear least-squares problem with a caller-supplied
/// analytical Jacobian `jacobian_fn(x, &residual) -> Result<Vec<f64>, SysidError>`
/// (row-major `m × n`).
///
/// # Errors
/// Refuses invalid bounds, invalid config, mismatched Jacobian dimensions, or
/// non-finite residuals/Jacobians.
pub fn least_squares_box_with_jac<F, J>(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: &LeastSquaresConfig,
    mut residual_fn: F,
    mut jacobian_fn: J,
) -> Result<LeastSquaresReport, SysidError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SysidError>,
    J: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, SysidError>,
{
    let mut residual_evals = 0usize;
    let report = least_squares_box_internal(
        x0,
        lower,
        upper,
        config,
        &mut |batch| {
            let mut out = Vec::with_capacity(batch.len());
            for cand in batch {
                residual_evals += 1;
                out.push(residual_fn(cand)?);
            }
            Ok(out)
        },
        &mut |x, r0, jac_out, _batch_fn| {
            let j_vec = jacobian_fn(x, r0)?;
            if j_vec.len() != jac_out.len() {
                return Err(SysidError::LengthMismatch {
                    context: "analytical Jacobian",
                    expected: jac_out.len(),
                    actual: j_vec.len(),
                });
            }
            check_finite_slice("jacobian", &j_vec)?;
            jac_out.copy_from_slice(&j_vec);
            Ok(())
        },
        true,
    )?;

    Ok(LeastSquaresReport {
        residual_evals: report.residual_evals + residual_evals,
        ..report
    })
}

fn validate_box_inputs(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<Vec<f64>, SysidError> {
    let n = x0.len();
    if n == 0 {
        return Err(SysidError::EmptyInput { field: "x0" });
    }
    if lower.len() != n {
        return Err(SysidError::LengthMismatch {
            context: "lower bounds",
            expected: n,
            actual: lower.len(),
        });
    }
    if upper.len() != n {
        return Err(SysidError::LengthMismatch {
            context: "upper bounds",
            expected: n,
            actual: upper.len(),
        });
    }
    check_finite_slice("x0", x0)?;
    let mut x = Vec::with_capacity(n);
    for i in 0..n {
        let lo = lower[i];
        let hi = upper[i];
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(SysidError::InvalidBounds {
                index: i,
                lower: lo,
                upper: hi,
            });
        }
        x.push(x0[i].clamp(lo, hi));
    }
    Ok(x)
}

#[allow(clippy::too_many_arguments)]
fn compute_fd_jacobian<F>(
    x: &[f64],
    r0: &[f64],
    lower: &[f64],
    upper: &[f64],
    mode: FiniteDiffMode,
    eps: f64,
    x_pert: &mut [f64],
    jac_out: &mut [f64],
    residual_fn: &mut F,
) -> Result<(), SysidError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SysidError>,
{
    let n = x.len();
    let m = r0.len();
    x_pert.copy_from_slice(x);
    for col in 0..n {
        let xi = x[col];
        let lo = lower[col];
        let hi = upper[col];
        let h_nom = eps * xi.abs().max(1.0);
        let span = hi - lo;
        if span == 0.0 {
            for row in 0..m {
                jac_out[row * n + col] = 0.0;
            }
            continue;
        }
        let h_pos = (hi - xi).min(h_nom);
        let h_neg = (xi - lo).min(h_nom);

        match mode {
            FiniteDiffMode::Central if h_pos > 1.0e-12 * h_nom && h_neg > 1.0e-12 * h_nom => {
                x_pert[col] = xi + h_pos;
                let rp = residual_fn(x_pert)?;
                if rp.len() != m {
                    return Err(SysidError::ResidualLengthChanged {
                        expected: m,
                        actual: rp.len(),
                    });
                }
                check_finite_slice("residual", &rp)?;

                x_pert[col] = xi - h_neg;
                let rm = residual_fn(x_pert)?;
                if rm.len() != m {
                    return Err(SysidError::ResidualLengthChanged {
                        expected: m,
                        actual: rm.len(),
                    });
                }
                check_finite_slice("residual", &rm)?;

                x_pert[col] = xi;
                let inv_den = 1.0 / (h_pos + h_neg);
                for row in 0..m {
                    jac_out[row * n + col] = (rp[row] - rm[row]) * inv_den;
                }
            }
            _ => {
                let (step, forward) = if h_pos >= h_neg {
                    (h_pos, true)
                } else {
                    (h_neg, false)
                };
                if step <= 0.0 {
                    for row in 0..m {
                        jac_out[row * n + col] = 0.0;
                    }
                    continue;
                }
                x_pert[col] = if forward { xi + step } else { xi - step };
                let rp = residual_fn(x_pert)?;
                if rp.len() != m {
                    return Err(SysidError::ResidualLengthChanged {
                        expected: m,
                        actual: rp.len(),
                    });
                }
                check_finite_slice("residual", &rp)?;
                x_pert[col] = xi;
                let inv_step = if forward { 1.0 / step } else { -1.0 / step };
                for row in 0..m {
                    jac_out[row * n + col] = (rp[row] - r0[row]) * inv_step;
                }
            }
        }
    }
    Ok(())
}

fn projected_gradient_inf(x: &[f64], grad: &[f64], lower: &[f64], upper: &[f64]) -> f64 {
    let mut max_pg = 0.0_f64;
    for i in 0..x.len() {
        let g = grad[i];
        let at_lo = lower[i].is_finite() && x[i] <= lower[i] + 1.0e-15 * lower[i].abs().max(1.0);
        let at_hi = upper[i].is_finite() && x[i] >= upper[i] - 1.0e-15 * upper[i].abs().max(1.0);
        let pg = if (at_lo && g > 0.0) || (at_hi && g < 0.0) {
            0.0
        } else {
            g.abs()
        };
        if pg > max_pg {
            max_pg = pg;
        }
    }
    max_pg
}

fn compute_jtj_condition_number(jacobian: &[f64], m: usize, n: usize) -> f64 {
    if n == 0 || m == 0 {
        return f64::INFINITY;
    }
    let mut h = vec![0.0_f64; n * n];
    for row in 0..m {
        let j_row = &jacobian[row * n..(row + 1) * n];
        for a in 0..n {
            let ja = j_row[a];
            for b in a..n {
                h[a * n + b] += ja * j_row[b];
            }
        }
    }
    for a in 0..n {
        for b in (a + 1)..n {
            h[b * n + a] = h[a * n + b];
        }
    }
    let (eigs, _) = symmetric_jacobi_eigen_desc(&h, n);
    let max_e = eigs.first().copied().unwrap_or(0.0);
    let min_e = eigs.last().copied().unwrap_or(0.0);
    if max_e <= 0.0 || min_e <= 1.0e-30 * max_e {
        f64::INFINITY
    } else {
        max_e / min_e
    }
}

#[allow(clippy::too_many_lines)]
fn least_squares_box_internal<F, JF>(
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    config: &LeastSquaresConfig,
    batch_fn: &mut F,
    jacobian_eval: &mut JF,
    is_analytical_jac: bool,
) -> Result<LeastSquaresReport, SysidError>
where
    F: FnMut(&[Vec<f64>]) -> Result<Vec<Vec<f64>>, SysidError>,
    JF: FnMut(&[f64], &[f64], &mut [f64], &mut F) -> Result<(), SysidError>,
{
    config.validate()?;
    let mut x = validate_box_inputs(x0, lower, upper)?;
    let n = x.len();
    let log_space = config.scaling == ParameterScaling::LogSpace;
    if log_space {
        for i in 0..n {
            if !(lower[i].is_finite() && lower[i] > 0.0) || x[i] <= 0.0 {
                return Err(SysidError::InvalidBounds {
                    index: i,
                    lower: lower[i],
                    upper: upper[i],
                });
            }
        }
    }
    if config.move_off_bounds {
        for i in 0..n {
            let lo = lower[i];
            let hi = upper[i];
            if lo.is_finite() && hi.is_finite() && hi > lo {
                let nudge = 1.0e-6 * (hi - lo);
                if x[i] <= lo + 0.5 * nudge {
                    x[i] = (lo + nudge).min(0.5 * (lo + hi));
                } else if x[i] >= hi - 0.5 * nudge {
                    x[i] = (hi - nudge).max(0.5 * (lo + hi));
                }
            }
        }
    }

    let eval_single = |pt: &[f64], bf: &mut F| -> Result<Vec<f64>, SysidError> {
        let mut out = bf(&[pt.to_vec()])?;
        if out.len() != 1 {
            return Err(SysidError::LengthMismatch {
                context: "single residual batch evaluation",
                expected: 1,
                actual: out.len(),
            });
        }
        Ok(out.remove(0))
    };

    let mut residual = eval_single(&x, batch_fn)?;
    if residual.is_empty() {
        return Err(SysidError::EmptyInput { field: "residual" });
    }
    check_finite_slice("residual", &residual)?;
    let m = residual.len();

    let mut jacobian = vec![0.0; m * n];
    let mut scaled_jac = vec![0.0; m * n];
    let mut grad = vec![0.0; n];
    let mut hess = vec![0.0; n * n];
    let mut damped_hess = vec![0.0; n * n];
    let mut diag_scale_sq = vec![1.0; n];
    let mut step_lo = vec![0.0; n];
    let mut step_hi = vec![0.0; n];
    let mut step = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut qp_ws = BoxQpWorkspace::new(n);

    jacobian_eval(&x, &residual, &mut jacobian, batch_fn)?;
    let mut jacobian_evals = 1usize;
    let initial_condition_number = compute_jtj_condition_number(&jacobian, m, n);

    let max_jacobian_fd_error = if config.check_derivatives && is_analytical_jac {
        let mut fd_jac = vec![0.0; m * n];
        let mut fd_buf = vec![0.0; n];
        let mut single_fn = |pt: &[f64]| eval_single(pt, batch_fn);
        compute_fd_jacobian(
            &x,
            &residual,
            lower,
            upper,
            FiniteDiffMode::Central,
            config.fd_eps,
            &mut fd_buf,
            &mut fd_jac,
            &mut single_fn,
        )?;
        let mut max_err = 0.0_f64;
        for (&ja, &jf) in jacobian.iter().zip(fd_jac.iter()) {
            max_err = max_err.max((ja - jf).abs());
        }
        Some(max_err)
    } else {
        None
    };

    let build_work_jac = |x_cur: &[f64], phys_j: &[f64], out_j: &mut [f64]| {
        if log_space {
            for row in 0..m {
                let off = row * n;
                for col in 0..n {
                    out_j[off + col] = phys_j[off + col] * x_cur[col];
                }
            }
        } else {
            out_j.copy_from_slice(phys_j);
        }
    };

    build_work_jac(&x, &jacobian, &mut scaled_jac);
    let mut cost = config
        .norm
        .grad_hess_into(&residual, &scaled_jac, n, &mut grad, &mut hess)?;
    let initial_cost = cost;

    let mut lambda = config.initial_lambda;
    let mut nu = 2.0_f64;
    let mut iterations = 0usize;
    let mut accepted_steps = 0usize;
    let mut pg_inf = if log_space {
        let mut g_phys = vec![0.0_f64; n];
        for i in 0..n {
            g_phys[i] = grad[i] / x[i];
        }
        projected_gradient_inf(&x, &g_phys, lower, upper)
    } else {
        projected_gradient_inf(&x, &grad, lower, upper)
    };
    let mut status = LeastSquaresStatus::MaxIterations;
    let mut trace = if config.record_trace {
        vec![IterLog {
            iteration: 0,
            x: x.clone(),
            cost,
            reduction: 0.0,
            lambda,
            projected_grad_inf: pg_inf,
            step_inf: 0.0,
        }]
    } else {
        Vec::new()
    };

    if pg_inf <= config.grad_tol {
        status = LeastSquaresStatus::GradientConverged;
        return Ok(LeastSquaresReport {
            x,
            residual,
            jacobian,
            cost,
            initial_cost,
            initial_condition_number,
            max_jacobian_fd_error,
            projected_grad_inf: pg_inf,
            final_lambda: lambda,
            iterations,
            accepted_steps,
            residual_evals: 0,
            jacobian_evals,
            trace,
            status,
        });
    }

    let qp_opts = BoxQpOptions {
        max_iter: config.max_qp_iters.max(1),
        min_grad_sq: 1.0e-28,
        min_pivot: 1.0e-30,
        ..BoxQpOptions::default()
    };

    for iter in 0..config.max_iters {
        iterations = iter + 1;

        match config.scaling {
            ParameterScaling::None => diag_scale_sq.fill(1.0),
            ParameterScaling::JacobianColumnNorm | ParameterScaling::LogSpace => {
                for col in 0..n {
                    let mut col_sq = 0.0;
                    for row in 0..m {
                        let v = scaled_jac[row * n + col];
                        col_sq += v * v;
                    }
                    // Keep scale bounded away from zero so nullspace directions stay strictly SPD
                    // across the full lambda range [1e-12, 1e12] inside solve_box_qp (min_pivot = 1e-30).
                    diag_scale_sq[col] = col_sq.max(NORM_TINY);
                }
            }
        }

        for i in 0..n {
            if log_space {
                let u_i = det::ln(x[i]);
                step_lo[i] = det::ln(lower[i]) - u_i;
                step_hi[i] = if upper[i].is_finite() {
                    det::ln(upper[i]) - u_i
                } else {
                    f64::INFINITY
                };
            } else {
                step_lo[i] = if lower[i].is_finite() {
                    lower[i] - x[i]
                } else {
                    f64::NEG_INFINITY
                };
                step_hi[i] = if upper[i].is_finite() {
                    upper[i] - x[i]
                } else {
                    f64::INFINITY
                };
            }
        }

        let mut step_accepted = false;
        let mut converged_inside = None;

        loop {
            damped_hess.copy_from_slice(&hess);
            for i in 0..n {
                damped_hess[i * n + i] += lambda * diag_scale_sq[i];
            }

            step.fill(0.0);
            let qp_res = solve_box_qp(
                &damped_hess,
                &grad,
                Some(&step_lo),
                Some(&step_hi),
                qp_opts,
                &mut step,
                &mut qp_ws,
            );
            let solved = matches!(
                qp_res,
                Ok(ref rep) if !matches!(rep.status, BoxQpStatus::NotSpd | BoxQpStatus::NoDescent)
            );

            if solved {
                let mut step_inf = 0.0_f64;
                let mut x_inf = 0.0_f64;
                for i in 0..n {
                    if log_space {
                        step[i] = step[i].clamp(step_lo[i], step_hi[i]);
                        let u_new = det::ln(x[i]) + step[i];
                        x_trial[i] = det::exp(u_new).clamp(lower[i], upper[i]);
                        let dx_i = x_trial[i] - x[i];
                        step_inf = step_inf.max(dx_i.abs());
                        x_inf = x_inf.max(x[i].abs());
                    } else {
                        x_trial[i] = (x[i] + step[i]).clamp(lower[i], upper[i]);
                        step[i] = x_trial[i] - x[i];
                        step_inf = step_inf.max(step[i].abs());
                        x_inf = x_inf.max(x[i].abs());
                    }
                }

                if step_inf == 0.0 {
                    converged_inside = Some(LeastSquaresStatus::DampingSaturated);
                    break;
                }

                // Predicted reduction of the undamped Gauss-Newton model:
                // pred = -(g^T p + 0.5 p^T H p).
                let mut g_dot_p = 0.0;
                let mut p_h_p = 0.0;
                for i in 0..n {
                    g_dot_p += grad[i] * step[i];
                    let mut hp_i = 0.0;
                    for j in 0..n {
                        hp_i += hess[i * n + j] * step[j];
                    }
                    p_h_p += step[i] * hp_i;
                }
                let pred = -(g_dot_p + 0.5 * p_h_p);

                if pred > 0.0 {
                    let r_trial = eval_single(&x_trial, batch_fn)?;
                    if r_trial.len() != m {
                        return Err(SysidError::ResidualLengthChanged {
                            expected: m,
                            actual: r_trial.len(),
                        });
                    }
                    check_finite_slice("residual", &r_trial)?;
                    let trial_cost = config.norm.total_cost(&r_trial);
                    let actual = config.norm.cost_reduction(&residual, &r_trial);

                    if actual > 0.0 {
                        let rho = actual / pred;
                        x.copy_from_slice(&x_trial);
                        residual = r_trial;
                        cost = trial_cost;
                        accepted_steps += 1;

                        // Fletcher (1971) smooth gain-ratio damping update.
                        let t = 2.0 * rho - 1.0;
                        let factor = (1.0 - t * t * t).max(1.0 / 3.0);
                        lambda = (lambda * factor).clamp(config.min_lambda, config.max_lambda);
                        nu = 2.0;

                        jacobian_eval(&x, &residual, &mut jacobian, batch_fn)?;
                        jacobian_evals += 1;
                        build_work_jac(&x, &jacobian, &mut scaled_jac);
                        let _ = config
                            .norm
                            .grad_hess_into(&residual, &scaled_jac, n, &mut grad, &mut hess)?;
                        pg_inf = if log_space {
                            let mut g_phys = vec![0.0_f64; n];
                            for i in 0..n {
                                g_phys[i] = grad[i] / x[i];
                            }
                            projected_gradient_inf(&x, &g_phys, lower, upper)
                        } else {
                            projected_gradient_inf(&x, &grad, lower, upper)
                        };
                        step_accepted = true;
                        if config.record_trace {
                            trace.push(IterLog {
                                iteration: iterations,
                                x: x.clone(),
                                cost,
                                reduction: actual,
                                lambda,
                                projected_grad_inf: pg_inf,
                                step_inf,
                            });
                        }

                        if pg_inf <= config.grad_tol {
                            converged_inside = Some(LeastSquaresStatus::GradientConverged);
                        } else if step_inf <= config.step_tol * (1.0 + x_inf) {
                            converged_inside = Some(LeastSquaresStatus::StepConverged);
                        } else if actual <= config.cost_tol * cost.max(1.0) {
                            converged_inside = Some(LeastSquaresStatus::CostConverged);
                        }
                        break;
                    }
                }
            }

            if lambda >= config.max_lambda {
                converged_inside = Some(LeastSquaresStatus::DampingSaturated);
                break;
            }
            lambda = (lambda * nu).min(config.max_lambda);
            nu = (nu * 2.0).min(1.0e6);
        }

        if let Some(done_status) = converged_inside {
            status = done_status;
            break;
        }
        if !step_accepted {
            status = LeastSquaresStatus::DampingSaturated;
            break;
        }
    }

    Ok(LeastSquaresReport {
        x,
        residual,
        jacobian,
        cost,
        initial_cost,
        initial_condition_number,
        max_jacobian_fd_error,
        projected_grad_inf: pg_inf,
        final_lambda: lambda,
        iterations,
        accepted_steps,
        residual_evals: 0,
        jacobian_evals,
        trace,
        status,
    })
}

/// Pure-Rust deterministic Lanczos approximation of `ln(Gamma(z))` for `z > 0`
/// (accuracy `< 1e-13`, zero `.mul_add`).
fn ln_gamma_pos(z: f64) -> f64 {
    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let sin_pz = det::sin(core::f64::consts::PI * z);
        det::ln(core::f64::consts::PI / sin_pz) - ln_gamma_pos(1.0 - z)
    } else {
        let zm1 = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (zm1 + (i as f64));
        }
        let t = zm1 + G + 0.5;
        0.5 * det::ln(2.0 * core::f64::consts::PI) + (zm1 + 0.5) * det::ln(t) - t + det::ln(x)
    }
}

/// Lentz continued-fraction evaluation for regularized incomplete beta `I_x(a, b)`.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` for `x in [0, 1]`, `a > 0, b > 0`.
fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma_pos(a + b) - ln_gamma_pos(a) - ln_gamma_pos(b)
        + a * det::ln(x)
        + b * det::ln(1.0 - x);
    let bt = det::exp(ln_bt);
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Exact two-sided Student-`t` critical value `t_{dof, (1 + confidence_level)/2}` for
/// `dof >= 1` and `confidence_level in (0, 1)` (pure Rust, `< 1e-10` accuracy).
///
/// For `dof = 1` (Cauchy) and `dof = 2` uses exact closed-form inverses; for `dof >= 3`
/// solves `I_{dof / (dof + t^2)}(dof / 2, 1 / 2) = 1 - confidence_level` via monotone
/// bracketed bisection/secant.
///
/// # Errors
/// Refuses `dof == 0` or `confidence_level` outside `(0, 1)`.
pub fn student_t_critical(dof: usize, confidence_level: f64) -> Result<f64, SysidError> {
    if dof == 0 {
        return Err(SysidError::InvalidParameter {
            field: "dof",
            value: 0.0,
        });
    }
    if !confidence_level.is_finite() || !(confidence_level > 0.0 && confidence_level < 1.0) {
        return Err(SysidError::InvalidParameter {
            field: "confidence_level",
            value: confidence_level,
        });
    }
    let alpha = 1.0 - confidence_level;
    if dof == 1 {
        return Ok(det::tan(core::f64::consts::FRAC_PI_2 * confidence_level));
    }
    if dof == 2 {
        let p = 0.5 * (1.0 + confidence_level);
        return Ok((2.0 * p - 1.0) / det::sqrt(2.0 * p * (1.0 - p)));
    }
    let a = 0.5 * (dof as f64);
    let b = 0.5_f64;
    // Solve I_x(a, b) = alpha for x = dof / (dof + t^2) in (0, 1).
    // Note I_x(a, b) is strictly increasing in x.
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let val = regularized_incomplete_beta(a, b, mid);
        if val < alpha {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1.0e-15 * hi.max(1.0e-30) {
            break;
        }
    }
    let x = 0.5 * (lo + hi);
    Ok(det::sqrt((dof as f64) * (1.0 - x) / x))
}

/// Configuration for [`parameter_confidence_intervals`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfidenceIntervalConfig {
    /// Two-sided normal critical multiplier used when `known_noise_variance.is_some()`
    /// or `use_student_t == false` (default [`Z_SCORE_95`] for 95% confidence).
    pub z_score: f64,
    /// Two-sided confidence level `(0, 1)` used to compute the exact Student-`t`
    /// critical multiplier `t_{dof, (1 + confidence_level)/2}` when `use_student_t == true`
    /// and `known_noise_variance.is_none()` (default `0.95`).
    pub confidence_level: f64,
    /// Use exact Student-`t` quantiles for estimated residual variance (`known_noise_variance == None`,
    /// default `true`). Falls back to `z_score` when `known_noise_variance` is supplied.
    pub use_student_t: bool,
    /// Relative eigenvalue threshold `λ_i <= eig_rel_tol * max(λ)` defining the
    /// unidentifiable nullspace of `Jᵀ J` (default `1e-10`).
    pub eig_rel_tol: f64,
    /// Minimum normalized nullspace eigenvector loading `|V[j, i]| / ||V[:, i]||_∞`
    /// required to flag parameter `j` as unidentifiable (default `0.1`).
    pub nullspace_loading_tol: f64,
    /// Optional known measurement noise variance `σ²`; when `None`, uses unbiased
    /// sample estimate `s² = ||r||₂² / (m - n)` (requiring `m > n`).
    pub known_noise_variance: Option<f64>,
}

impl Default for ConfidenceIntervalConfig {
    fn default() -> Self {
        Self {
            z_score: Z_SCORE_95,
            confidence_level: 0.95,
            use_student_t: true,
            eig_rel_tol: 1.0e-10,
            nullspace_loading_tol: 0.1,
            known_noise_variance: None,
        }
    }
}

/// Asymptotic covariance, correlation, identifiability flags, and Student-`t` / normal
/// confidence half-widths for identified parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfidenceIntervalReport {
    /// Estimated (or provided) scalar residual variance `s²`.
    pub residual_variance: f64,
    /// Residual degrees of freedom `m.saturating_sub(n)`.
    pub degrees_of_freedom: usize,
    /// Critical multiplier actually applied to `subspace_std_err` (`t_{dof, (1+p)/2}` or `z_score`).
    pub critical_value: f64,
    /// Eigenvalues of `Jᵀ J` sorted in descending order.
    pub eigenvalues: Vec<f64>,
    /// Condition number `λ_max / λ_min` of `Jᵀ J` (`f64::INFINITY` if singular).
    pub condition_number: f64,
    /// Number of eigenvalues at or below the identifiability threshold.
    pub nullspace_dim: usize,
    /// Per-parameter identifiability flag (`false` if parameter loads onto any nullspace mode).
    pub identifiable: Vec<bool>,
    /// Per-parameter standard error projected onto the identifiable eigenspace (`sqrt(Cov_pinv[j, j])`).
    pub subspace_std_err: Vec<f64>,
    /// Per-parameter confidence interval half-width (`critical_value * std_err`, or `f64::INFINITY` if unidentifiable).
    pub half_widths: Vec<f64>,
    /// Row-major `n × n` identifiable-subspace covariance matrix `s² (Jᵀ J)⁺`.
    pub covariance: Vec<f64>,
    /// Row-major `n × n` parameter correlation matrix `Cov[i,j] / sqrt(Cov[i,i] * Cov[j,j])`
    /// (`0.0` where variance is zero, matching MuJoCo `covariance.py::_compute_correlation`).
    pub correlation: Vec<f64>,
}

/// Severity level for automated identification diagnostic insights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysidInsightSeverity {
    /// Healthy identification summary (no bound hits or degeneracies).
    Info,
    /// Actionable warning (bound hit, high collinearity, nullspace, or ill-conditioning).
    Warning,
}

/// Structured automated diagnostic finding (MuJoCo `sysid/report/sections/insights.py`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SysidInsight {
    /// Severity level.
    pub severity: SysidInsightSeverity,
    /// Short machine-friendly category title.
    pub title: String,
    /// Human-readable actionable diagnostic message.
    pub message: String,
}

/// Generate automated bound-hit, identifiability, and correlation insights for an
/// identification result (matching MuJoCo `AutomatedInsights` plus collinearity checks).
#[must_use]
pub fn generate_sysid_insights(
    parameter_names: &[String],
    x: &[f64],
    lower: &[f64],
    upper: &[f64],
    ci: Option<&ConfidenceIntervalReport>,
) -> Vec<SysidInsight> {
    let n = x.len().min(parameter_names.len()).min(lower.len()).min(upper.len());
    let mut insights = Vec::new();
    for i in 0..n {
        let val = x[i];
        let lb = lower[i];
        let ub = upper[i];
        let name = &parameter_names[i];
        if lb.is_finite() && ub.is_finite() && ub > lb {
            let rng = (ub - lb).max(1.0e-9);
            let thresh = (rng * 1.0e-3).max(1.0e-8);
            if (val - lb).abs() < thresh {
                insights.push(SysidInsight {
                    severity: SysidInsightSeverity::Warning,
                    title: "Lower Bound Hit".to_string(),
                    message: format!("Parameter {name} ({val:.4e}) is at its lower bound ({lb:.4e})."),
                });
            } else if (val - ub).abs() < thresh {
                insights.push(SysidInsight {
                    severity: SysidInsightSeverity::Warning,
                    title: "Upper Bound Hit".to_string(),
                    message: format!("Parameter {name} ({val:.4e}) is at its upper bound ({ub:.4e})."),
                });
            }
        } else if lb.is_finite() && (val - lb).abs() < 1.0e-8 {
            insights.push(SysidInsight {
                severity: SysidInsightSeverity::Warning,
                title: "Lower Bound Hit".to_string(),
                message: format!("Parameter {name} ({val:.4e}) is at its lower bound ({lb:.4e})."),
            });
        } else if ub.is_finite() && (val - ub).abs() < 1.0e-8 {
            insights.push(SysidInsight {
                severity: SysidInsightSeverity::Warning,
                title: "Upper Bound Hit".to_string(),
                message: format!("Parameter {name} ({val:.4e}) is at its upper bound ({ub:.4e})."),
            });
        }
    }
    if let Some(report) = ci {
        for i in 0..n.min(report.identifiable.len()) {
            if !report.identifiable[i] {
                insights.push(SysidInsight {
                    severity: SysidInsightSeverity::Warning,
                    title: "Unidentifiable Parameter".to_string(),
                    message: format!(
                        "Parameter {} loads onto the nullspace of J^T J (nullspace_dim={}).",
                        parameter_names[i], report.nullspace_dim
                    ),
                });
            }
        }
        if report.correlation.len() == n * n {
            for i in 0..n {
                for j in (i + 1)..n {
                    let rho = report.correlation[i * n + j];
                    if rho.is_finite() && rho.abs() > 0.95 {
                        insights.push(SysidInsight {
                            severity: SysidInsightSeverity::Warning,
                            title: "High Parameter Correlation".to_string(),
                            message: format!(
                                "Parameters {} and {} are strongly correlated (rho={rho:.4}).",
                                parameter_names[i], parameter_names[j]
                            ),
                        });
                    }
                }
            }
        }
    }
    if insights.is_empty() {
        insights.push(SysidInsight {
            severity: SysidInsightSeverity::Info,
            title: "No Issues Detected".to_string(),
            message: "All parameters lie strictly inside bounds with well-conditioned covariance."
                .to_string(),
        });
    }
    insights
}

/// Compute asymptotic parameter covariance, identifiability diagnostics, and
/// confidence-interval half-widths from the Gauss–Newton normal matrix `H = Jᵀ J`.
///
/// Nullspace detection normalizes every nullspace eigenvector `V[:, i]` by its own
/// infinity norm `||V[:, i]||_∞` (`max_k |V[k, i]|`), avoiding the cross-column
/// indexing defect present in MuJoCo `sysid/_src/optimize.py:339` (`V[:, j]`).
///
/// # Errors
/// Refuses invalid config, empty or non-finite inputs, dimension mismatches, or
/// `m <= n` when `known_noise_variance` is `None`.
pub fn parameter_confidence_intervals(
    jacobian: &[f64],
    residual: &[f64],
    n_params: usize,
    config: &ConfidenceIntervalConfig,
) -> Result<ConfidenceIntervalReport, SysidError> {
    if n_params == 0 {
        return Err(SysidError::EmptyInput { field: "n_params" });
    }
    let m = residual.len();
    if m == 0 {
        return Err(SysidError::EmptyInput { field: "residual" });
    }
    if jacobian.len() != m.saturating_mul(n_params) {
        return Err(SysidError::LengthMismatch {
            context: "confidence interval Jacobian",
            expected: m.saturating_mul(n_params),
            actual: jacobian.len(),
        });
    }
    check_finite_slice("jacobian", jacobian)?;
    check_finite_slice("residual", residual)?;
    if !config.z_score.is_finite() || config.z_score < 0.0 {
        return Err(SysidError::InvalidParameter {
            field: "z_score",
            value: config.z_score,
        });
    }
    if !config.eig_rel_tol.is_finite() || config.eig_rel_tol < 0.0 {
        return Err(SysidError::InvalidParameter {
            field: "eig_rel_tol",
            value: config.eig_rel_tol,
        });
    }
    if !config.nullspace_loading_tol.is_finite()
        || config.nullspace_loading_tol <= 0.0
        || config.nullspace_loading_tol > 1.0
    {
        return Err(SysidError::InvalidParameter {
            field: "nullspace_loading_tol",
            value: config.nullspace_loading_tol,
        });
    }

    let dof = m.saturating_sub(n_params);
    let residual_variance = match config.known_noise_variance {
        Some(v) => {
            if !v.is_finite() || v < 0.0 {
                return Err(SysidError::InvalidParameter {
                    field: "known_noise_variance",
                    value: v,
                });
            }
            v
        }
        None => {
            if dof == 0 {
                return Err(SysidError::InvalidParameter {
                    field: "degrees_of_freedom",
                    value: 0.0,
                });
            }
            let mut rss = 0.0;
            for &r in residual {
                rss += r * r;
            }
            rss / (dof as f64)
        }
    };

    // Assemble symmetric H = J^T J.
    let mut h = vec![0.0; n_params * n_params];
    for row in 0..m {
        let j_row = &jacobian[row * n_params..(row + 1) * n_params];
        for a in 0..n_params {
            let ja = j_row[a];
            for b in a..n_params {
                h[a * n_params + b] += ja * j_row[b];
            }
        }
    }
    for a in 0..n_params {
        for b in (a + 1)..n_params {
            h[b * n_params + a] = h[a * n_params + b];
        }
    }

    // Symmetric Jacobi eigendecomposition H = V diag(λ) V^T, sorted descending.
    let (eigenvalues, v_mat) = symmetric_jacobi_eigen_desc(&h, n_params);
    let eig_max = eigenvalues.first().copied().unwrap_or(0.0).max(0.0);
    let threshold = if eig_max > 0.0 {
        config.eig_rel_tol * eig_max
    } else {
        0.0
    };

    let mut identifiable = vec![true; n_params];
    let mut nullspace_dim = 0usize;

    for (eig_idx, &lam) in eigenvalues.iter().enumerate() {
        if lam <= threshold {
            nullspace_dim += 1;
            // Correct per-eigenvector infinity norm: max_k |V[k, eig_idx]|.
            let mut v_i_inf = 0.0_f64;
            for k in 0..n_params {
                v_i_inf = v_i_inf.max(v_mat[k * n_params + eig_idx].abs());
            }
            if v_i_inf > 0.0 {
                for j in 0..n_params {
                    let loading = v_mat[j * n_params + eig_idx].abs() / v_i_inf;
                    if loading > config.nullspace_loading_tol {
                        identifiable[j] = false;
                    }
                }
            }
        }
    }

    // Pseudoinverse covariance on the identifiable subspace:
    // Cov = s^2 * sum_{λ_i > threshold} (1 / λ_i) v_i v_i^T.
    let mut covariance = vec![0.0; n_params * n_params];
    for (eig_idx, &lam) in eigenvalues.iter().enumerate() {
        if lam > threshold {
            let weight = residual_variance / lam;
            for a in 0..n_params {
                let va = v_mat[a * n_params + eig_idx] * weight;
                for b in a..n_params {
                    covariance[a * n_params + b] += va * v_mat[b * n_params + eig_idx];
                }
            }
        }
    }
    for a in 0..n_params {
        for b in (a + 1)..n_params {
            covariance[b * n_params + a] = covariance[a * n_params + b];
        }
    }

    let critical_value = if config.known_noise_variance.is_none() && config.use_student_t {
        student_t_critical(dof, config.confidence_level)?
    } else {
        config.z_score
    };

    let eig_min = eigenvalues.last().copied().unwrap_or(0.0);
    let condition_number = if eig_max <= 0.0 || eig_min <= 1.0e-30 * eig_max {
        f64::INFINITY
    } else {
        eig_max / eig_min
    };

    let mut subspace_std_err = vec![0.0; n_params];
    let mut half_widths = vec![0.0; n_params];
    for j in 0..n_params {
        let var_j = covariance[j * n_params + j].max(0.0);
        let se = det::sqrt(var_j);
        subspace_std_err[j] = se;
        half_widths[j] = if identifiable[j] {
            critical_value * se
        } else {
            f64::INFINITY
        };
    }

    let mut correlation = vec![0.0_f64; n_params * n_params];
    for i in 0..n_params {
        let si = subspace_std_err[i];
        for j in 0..n_params {
            let denom = si * subspace_std_err[j];
            if denom > 0.0 {
                correlation[i * n_params + j] = (covariance[i * n_params + j] / denom).clamp(-1.0, 1.0);
            }
        }
    }

    Ok(ConfidenceIntervalReport {
        residual_variance,
        degrees_of_freedom: dof,
        critical_value,
        eigenvalues,
        condition_number,
        nullspace_dim,
        identifiable,
        subspace_std_err,
        half_widths,
        covariance,
        correlation,
    })
}

/// Deterministic cyclic Jacobi symmetric eigensolver returning `(eigenvalues, V)`
/// where columns of row-major `V` (`n × n`) are unit eigenvectors sorted by
/// descending eigenvalue.
fn symmetric_jacobi_eigen_desc(sym_a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = sym_a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut max_diag = 0.0_f64;
        let mut max_off = 0.0_f64;
        for p in 0..n {
            max_diag = max_diag.max(a[p * n + p].abs());
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        let tol = JACOBI_TOL * max_diag.max(1.0e-300);
        if max_off <= tol {
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 0.1 * tol {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + det::sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + det::sqrt(1.0 + tau * tau))
                };
                let c = 1.0 / det::sqrt(1.0 + t * t);
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[r * n + p] = new_rp;
                        a[p * n + r] = new_rp;
                        a[r * n + q] = new_rq;
                        a[q * n + r] = new_rq;
                    }
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    // Sort eigenvalues descending with deterministic tie-breaking by original index.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[j * n + j]
            .total_cmp(&a[i * n + i])
            .then_with(|| i.cmp(&j))
    });

    let mut evals = Vec::with_capacity(n);
    let mut v_sorted = vec![0.0; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        evals.push(a[old_col * n + old_col]);
        for row in 0..n {
            v_sorted[row * n + new_col] = v[row * n + old_col];
        }
    }
    (evals, v_sorted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pseudo_inertia::{LogCholeskyInertia, RigidBodyInertia};

    fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    /// Rigid-body Newton–Euler 6-D spatial wrench about body origin:
    /// `f = m a_lin + α × h + ω × (ω × h)`,
    /// `τ = h × a_lin + I_origin α + ω × (I_origin ω)`.
    /// Linear in the 10-D inertial parameter vector `π = [m, h, I_origin]`.
    fn newton_euler_wrench(
        theta: [f64; 10],
        a_lin: [f64; 3],
        omega: [f64; 3],
        alpha: [f64; 3],
    ) -> [f64; 6] {
        let pi = LogCholeskyInertia::from_array(theta)
            .expect("finite theta")
            .to_inertial_params()
            .expect("physical inertial params");
        let m = pi.mass;
        let h = pi.first_moment;
        let i_org = pi.inertia_origin_mat3();

        let alpha_x_h = cross3(alpha, h);
        let omega_x_h = cross3(omega, h);
        let omega_x_omega_x_h = cross3(omega, omega_x_h);
        let f = [
            m * a_lin[0] + alpha_x_h[0] + omega_x_omega_x_h[0],
            m * a_lin[1] + alpha_x_h[1] + omega_x_omega_x_h[1],
            m * a_lin[2] + alpha_x_h[2] + omega_x_omega_x_h[2],
        ];

        let h_x_a = cross3(h, a_lin);
        let i_alpha = mat3_mul_vec(i_org, alpha);
        let i_omega = mat3_mul_vec(i_org, omega);
        let omega_x_i_omega = cross3(omega, i_omega);
        let tau = [
            h_x_a[0] + i_alpha[0] + omega_x_i_omega[0],
            h_x_a[1] + i_alpha[1] + omega_x_i_omega[1],
            h_x_a[2] + i_alpha[2] + omega_x_i_omega[2],
        ];
        [f[0], f[1], f[2], tau[0], tau[1], tau[2]]
    }

    #[test]
    fn delayed_window_and_signal_transform_preserve_constant_length_and_exact_shift() {
        let times: Vec<f64> = (0..=100).map(|i| i as f64 * 0.01).collect();
        let rows: Vec<[f64; 2]> = times
            .iter()
            .map(|&t| [2.5 * t - 0.3, -1.2 * t + 4.0])
            .collect();
        let ts = TimeSeries::from_rows(times, &rows).expect("valid series");

        let min_delay = -0.05;
        let max_delay = 0.08;
        let windowed = apply_delayed_ts_window(&ts, &ts, min_delay, max_delay)
            .expect("valid overlap window");
        assert!(windowed.start_time() >= ts.start_time() + max_delay - 1.0e-12);
        assert!(windowed.end_time() <= ts.end_time() + min_delay + 1.0e-12);

        // Evaluate at any delay in [min_delay, max_delay]: linear signals interpolate EXACTLY
        // with zero endpoint clamping!
        let transform = SignalTransform {
            delay_s: 0.037,
            gain: 1.5,
            bias: -0.25,
        };
        let transformed = transform
            .apply(&ts, windowed.times())
            .expect("apply transform");
        assert_eq!(transformed.len(), windowed.len());
        for (i, &t) in windowed.times().iter().enumerate() {
            let td = t - transform.delay_s;
            let expected0 = transform.gain * (2.5 * td - 0.3) + transform.bias;
            let expected1 = transform.gain * (-1.2 * td + 4.0) + transform.bias;
            let row = transformed.row(i);
            assert!((row[0] - expected0).abs() < 1.0e-12);
            assert!((row[1] - expected1).abs() < 1.0e-12);
        }

        // Refusal checks.
        assert!(matches!(
            apply_delayed_ts_window(&ts, &ts, 0.1, 0.05),
            Err(SysidError::InvalidWindow { .. })
        ));
        assert!(matches!(
            TimeSeries::from_flat(vec![0.0, 0.5, 0.5], vec![1.0, 2.0, 3.0], 1),
            Err(SysidError::NonIncreasingTimes { index: 2, .. })
        ));
    }

    #[test]
    fn confidence_intervals_detect_permuted_nullspace_without_column_swap_bug() {
        // 4 parameters, 8 observations:
        //   r[k] = 2 * x0 + 3 * x1 + (x2 + x3) * c_k
        // Exact nullspace vector is v_null = [0, 0, 1/sqrt(2), -1/sqrt(2)]^T (eigenvalue 0,
        // placed at eig_idx = 3). Crucially, parameter j = 2 has eig_idx = 3 != j, which
        // specifically triggers MuJoCo optimize.py:339's `V[:, j]` vs `V[:, i]` bug!
        let n = 4usize;
        let m = 8usize;
        let mut jac = vec![0.0; m * n];
        for k in 0..m {
            let t = (k as f64) - 3.5;
            jac[k * n] = 1.0;
            jac[k * n + 1] = t;
            jac[k * n + 2] = t * t - 5.25;
            jac[k * n + 3] = t * t - 5.25; // Col 3 == Col 2 -> exact 1-D nullspace on (2, 3)
        }
        let residual = vec![0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1, -0.1];
        let cfg = ConfidenceIntervalConfig {
            known_noise_variance: Some(0.04),
            ..ConfidenceIntervalConfig::default()
        };
        let ci = parameter_confidence_intervals(&jac, &residual, n, &cfg).expect("ci");
        assert_eq!(ci.nullspace_dim, 1);
        assert!(ci.identifiable[0], "param 0 must be identifiable");
        assert!(ci.identifiable[1], "param 1 must be identifiable");
        assert!(!ci.identifiable[2], "param 2 must be flagged unidentifiable");
        assert!(!ci.identifiable[3], "param 3 must be flagged unidentifiable");
        assert!(ci.half_widths[0].is_finite() && ci.half_widths[0] > 0.0);
        assert!(ci.half_widths[1].is_finite() && ci.half_widths[1] > 0.0);
        assert!(ci.half_widths[2].is_infinite());
        assert!(ci.half_widths[3].is_infinite());

        // Columns 0 and 1 are orthogonal to each other and to (t^2 - 5.25) over symmetric grid
        // {-3.5, -2.5, ..., +3.5}, so Var(x0) = sigma^2 / 8, Var(x1) = sigma^2 / sum(t^2) = 0.04 / 42.
        let expected_se0 = det::sqrt(0.04 / 8.0);
        let expected_se1 = det::sqrt(0.04 / 42.0);
        assert!((ci.subspace_std_err[0] - expected_se0).abs() < 1.0e-12);
        assert!((ci.subspace_std_err[1] - expected_se1).abs() < 1.0e-12);
    }

    #[test]
    fn joint_log_cholesky_inertia_and_delay_sysid_recovers_truth_under_outliers() {
        // True rigid body with off-diagonal inertia tensor and non-zero COM.
        let true_body = RigidBodyInertia {
            mass: 2.4,
            com: [0.08, -0.04, 0.11],
            inertia_com: [
                [0.052, 0.006, -0.004],
                [0.006, 0.068, 0.005],
                [-0.004, 0.005, 0.044],
            ],
        };
        let true_theta = LogCholeskyInertia::from_rigid_body_inertia(true_body)
            .expect("physical true body")
            .to_array();
        let true_delay = 0.032_f64;

        // Build exciting trajectory kinematics (a_lin, omega, alpha) on t in [0.0, 2.0] s.
        let n_steps = 81usize;
        let dt = 0.025_f64;
        let times: Vec<f64> = (0..n_steps).map(|k| k as f64 * dt).collect();
        let mut kin_rows = Vec::with_capacity(n_steps);
        let mut true_wrench_rows = Vec::with_capacity(n_steps);
        for &t in &times {
            let a_lin = [
                1.8 * (2.3 * t).sin() + 0.7 * (5.1 * t).cos(),
                -1.4 * (3.1 * t).cos() + 0.9 * (1.7 * t).sin(),
                2.1 * (1.9 * t + 0.4).sin() - 9.81,
            ];
            let omega = [
                1.5 * (2.7 * t).cos(),
                -1.2 * (3.5 * t).sin() + 0.6 * (1.3 * t).cos(),
                1.7 * (2.1 * t + 0.8).sin(),
            ];
            let alpha = [
                -1.5 * 2.7 * (2.7 * t).sin(),
                -1.2 * 3.5 * (3.5 * t).cos() - 0.6 * 1.3 * (1.3 * t).sin(),
                1.7 * 2.1 * (2.1 * t + 0.8).cos(),
            ];
            let mut kin = [0.0; 9];
            kin[0..3].copy_from_slice(&a_lin);
            kin[3..6].copy_from_slice(&omega);
            kin[6..9].copy_from_slice(&alpha);
            kin_rows.push(kin);
            true_wrench_rows.push(newton_euler_wrench(true_theta, a_lin, omega, alpha));
        }
        let kin_ts = TimeSeries::from_rows(times.clone(), &kin_rows).expect("kin ts");
        let true_wrench_ts = TimeSeries::from_rows(times, &true_wrench_rows).expect("wrench ts");

        // Measured wrench is delayed by true_delay, plus 2 gross outlier spikes to test Huber robustness.
        let delay_min = -0.06;
        let delay_max = 0.06;
        let meas_window = apply_delayed_ts_window(&true_wrench_ts, &kin_ts, delay_min, delay_max)
            .expect("delayed window");
        let delayed_meas = SignalTransform {
            delay_s: true_delay,
            gain: 1.0,
            bias: 0.0,
        }
        .apply(&true_wrench_ts, meas_window.times())
        .expect("delayed measured wrench");

        let mut meas_data = delayed_meas.data().to_vec();
        // Inject two massive sensor glitch spikes (+25 N and -18 N*m).
        meas_data[10 * 6] += 25.0;
        meas_data[27 * 6 + 4] -= 18.0;
        let noisy_meas =
            TimeSeries::from_flat(delayed_meas.times().to_vec(), meas_data, 6).expect("noisy");

        // Perturbed starting guess (10 log-Cholesky inertia params + 1 sensor delay).
        let init_body = RigidBodyInertia {
            mass: 1.5,
            com: [0.0, 0.0, 0.0],
            inertia_com: [
                [0.03, 0.0, 0.0],
                [0.0, 0.03, 0.0],
                [0.0, 0.0, 0.03],
            ],
        };
        let init_theta = LogCholeskyInertia::from_rigid_body_inertia(init_body)
            .expect("init body")
            .to_array();
        let mut x0 = Vec::with_capacity(11);
        x0.extend_from_slice(&init_theta);
        x0.push(0.0); // initial delay guess = 0 s

        let mut lower = vec![-6.0; 11];
        let mut upper = vec![6.0; 11];
        lower[10] = delay_min;
        upper[10] = delay_max;

        let config = LeastSquaresConfig {
            max_iters: 80,
            norm: ResidualNorm::Huber { delta: 0.25 },
            scaling: ParameterScaling::JacobianColumnNorm,
            fd_mode: FiniteDiffMode::Central,
            fd_eps: 1.0e-6,
            grad_tol: 1.0e-8,
            step_tol: 1.0e-10,
            cost_tol: 1.0e-13,
            ..LeastSquaresConfig::default()
        };

        let query_times = noisy_meas.times();
        let mut kin_sample = [0.0; 9];
        let report = least_squares_box(&x0, &lower, &upper, &config, |params| {
            let mut theta = [0.0; 10];
            theta.copy_from_slice(&params[0..10]);
            let delay = params[10];
            // Verify every iterate stays strictly physical by construction.
            let _phys = LogCholeskyInertia::from_array(theta)
                .map_err(|e| SysidError::CallbackFailed(e.to_string()))?
                .to_rigid_body_inertia()
                .map_err(|e| SysidError::CallbackFailed(e.to_string()))?;

            let mut res = Vec::with_capacity(query_times.len() * 6);
            for (k, &t) in query_times.iter().enumerate() {
                // Predicted wrench evaluated at t - delay matches delayed measurement at t.
                kin_ts.interpolate_at_into(t - delay, &mut kin_sample)?;
                let a_lin = [kin_sample[0], kin_sample[1], kin_sample[2]];
                let omega = [kin_sample[3], kin_sample[4], kin_sample[5]];
                let alpha = [kin_sample[6], kin_sample[7], kin_sample[8]];
                let pred = newton_euler_wrench(theta, a_lin, omega, alpha);
                let meas = noisy_meas.row(k);
                for c in 0..6 {
                    res.push(pred[c] - meas[c]);
                }
            }
            Ok(res)
        })
        .expect("joint sysid solve");

        // Two outliers (+25, -18) impose an irreducible Huber(0.25) floor of ~10.69;
        // verify cost drops dramatically into the outlier-floor neighborhood.
        assert!(
            report.cost < 0.15 * report.initial_cost,
            "cost {} vs initial {} (status {:?}, iters {})",
            report.cost,
            report.initial_cost,
            report.status,
            report.iterations
        );
        let mut est_theta = [0.0; 10];
        est_theta.copy_from_slice(&report.x[0..10]);
        let est_body = LogCholeskyInertia::from_array(est_theta)
            .expect("est theta")
            .to_rigid_body_inertia()
            .expect("est body");
        let est_delay = report.x[10];

        // Even with two massive outliers (+25 N, -18 N*m) AND linear interpolation discretization
        // across dt = 25ms, Huber LM recovers mass, COM, inertia tensor, and sub-sample delay!
        assert!(
            (est_body.mass - true_body.mass).abs() < 0.03,
            "mass est {} vs true {}",
            est_body.mass,
            true_body.mass
        );
        for k in 0..3 {
            assert!(
                (est_body.com[k] - true_body.com[k]).abs() < 0.005,
                "com[{k}] est {} vs true {}",
                est_body.com[k],
                true_body.com[k]
            );
        }
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (est_body.inertia_com[r][c] - true_body.inertia_com[r][c]).abs() < 0.005,
                    "I[{r}][{c}] est {} vs true {}",
                    est_body.inertia_com[r][c],
                    true_body.inertia_com[r][c]
                );
            }
        }
        assert!(
            (est_delay - true_delay).abs() < 0.002,
            "delay est {est_delay} vs true {true_delay}"
        );

        let ci = parameter_confidence_intervals(
            &report.jacobian,
            &report.residual,
            11,
            &ConfidenceIntervalConfig::default(),
        )
        .expect("ci report");
        assert_eq!(ci.nullspace_dim, 0);
        assert!(ci.identifiable.iter().all(|&ok| ok));
        assert!(ci.half_widths.iter().all(|w| w.is_finite() && *w > 0.0));
    }

    #[test]
    fn analytical_jacobian_and_active_box_bounds_converge_to_constrained_optimum() {
        // Minimize 0.5 * ((x0 - 2.0)^2 + (x1 + 3.0)^2 + (x0 + x1 - 1.0)^2)
        // subject to x0 in [-1.0, 1.0], x1 in [-2.0, 5.0].
        // Unconstrained min is (2.0, -2.0) -> wait: grad = [2 x0 + x1 - 3, x0 + 2 x1 + 2] = 0
        // => x0 = 8/3, x1 = -7/3. With box x0 <= 1.0, x1 >= -2.0:
        // At x0 = 1.0: grad_1 = 1 + 2 x1 + 2 = 0 => x1 = -1.5 (strictly interior in [-2, 5])!
        // And grad_0(1.0, -1.5) = 2 - 1.5 - 3 = -2.5 < 0 (active upper bound x0 = 1.0!).
        let x0 = [-0.5, 4.0];
        let lower = [-1.0, -2.0];
        let upper = [1.0, 5.0];
        let cfg = LeastSquaresConfig {
            norm: ResidualNorm::Quadratic,
            grad_tol: 1.0e-12,
            step_tol: 1.0e-14,
            cost_tol: 1.0e-15,
            ..LeastSquaresConfig::default()
        };
        let report = least_squares_box_with_jac(
            &x0,
            &lower,
            &upper,
            &cfg,
            |x| Ok(vec![x[0] - 2.0, x[1] + 3.0, x[0] + x[1] - 1.0]),
            |_x, _r| Ok(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        )
        .expect("constrained solve");

        assert_eq!(report.status, LeastSquaresStatus::GradientConverged);
        assert!((report.x[0] - 1.0).abs() < 1.0e-11, "x0={}", report.x[0]);
        assert!((report.x[1] + 1.5).abs() < 1.0e-11, "x1={}", report.x[1]);
        assert!(report.projected_grad_inf < 1.0e-11);
    }

    #[test]
    fn s1_nov2026_fixes_5babbee_dfd93c9_79b8cc5_and_split_chunks() {
        // 1. 5babbee: zero measured channel retains unscaled finite residual (no NaN / div0).
        let meas = TimeSeries::from_rows(vec![0.0, 0.1], &[[0.0, 1.0], [0.0, 3.0]]).unwrap();
        let res = vec![2.0, 2.0, 2.0, 6.0];
        let norm_res = normalize_residual_by_measured(&res, &meas).unwrap();
        assert_eq!(norm_res[0], 2.0);
        assert_eq!(norm_res[2], 2.0);
        let expected_scale = det::sqrt(1.0 + 9.0) / det::sqrt(2.0);
        assert!((norm_res[1] - 2.0 / expected_scale).abs() < 1.0e-14);
        assert!((norm_res[3] - 6.0 / expected_scale).abs() < 1.0e-14);

        // 2. dfd93c9: resample_by_dt(0.1) on [0.0, 0.3] returns exact 4 samples [0.0, 0.1, 0.2, 0.3],
        //    even when endpoint has +1 ULP IEEE-754 representation error.
        let ts_exact = TimeSeries::from_rows(vec![0.0, 0.3], &[[0.0], [3.0]]).unwrap();
        let r_exact = ts_exact.resample_by_dt(0.1).unwrap();
        assert_eq!(r_exact.len(), 4);
        assert!((r_exact.times()[3] - 0.3).abs() < 1.0e-15);

        let ts_ulp = TimeSeries::from_rows(vec![0.0, 0.300_000_000_000_000_04], &[[0.0], [3.0]]).unwrap();
        let r_ulp = ts_ulp.resample_by_dt(0.1).unwrap();
        assert_eq!(r_ulp.len(), 4, "dfd93c9 ULP overshoot must not add a 5th sample");

        // 3. 79b8cc5: unused high-delay rule must NOT clip active sensor window!
        let xform = ChannelSignalTransform::new()
            .with_delay("unused_lidar_*", 0.45, 0.0, 0.5)
            .with_delay("enc_*", 0.01, -0.02, 0.03);
        let (min_d, max_d) = xform.active_delay_bounds(&["enc_0", "imu_0"]).unwrap();
        assert_eq!(min_d, -0.02);
        assert_eq!(max_d, 0.03);

        // Overridden rule also does not leak old wider bounds.
        let xform_override = ChannelSignalTransform::new()
            .with_delay("enc_*", 0.1, -0.4, 0.4)
            .with_delay("enc_0", 0.005, -0.01, 0.02);
        let (min_o, max_o) = xform_override.active_delay_bounds(&["enc_0"]).unwrap();
        assert_eq!(min_o, -0.01);
        assert_eq!(max_o, 0.02);

        // 4. split_chunks: 100 samples split into 4 non-overlapping chunks of 25.
        let times: Vec<f64> = (0..100).map(|k| k as f64 * 0.01).collect();
        let data: Vec<f64> = (0..100).map(|k| k as f64).collect();
        let ts100 = TimeSeries::from_flat(times, data, 1).unwrap();
        let chunks = ts100.split_chunks(25).unwrap();
        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks[0].len(), 25);
        assert_eq!(chunks[3].row(24)[0], 99.0);
    }

    #[test]
    fn s1_logspace_batched_student_t_correlation_and_automated_insights() {
        // Exact Student-t 95% two-sided quantiles against textbook tables:
        // dof=1: 12.7062047364, dof=2: 4.3026527299, dof=5: 2.5705818356,
        // dof=10: 2.2281388520, dof=30: 2.0422724563, dof=10000: ~1.9602.
        assert!((student_t_critical(1, 0.95).unwrap() - 12.706_204_736_4).abs() < 1.0e-8);
        assert!((student_t_critical(2, 0.95).unwrap() - 4.302_652_729_9).abs() < 1.0e-8);
        assert!((student_t_critical(5, 0.95).unwrap() - 2.570_581_835_6).abs() < 1.0e-8);
        assert!((student_t_critical(10, 0.95).unwrap() - 2.228_138_852_0).abs() < 1.0e-8);
        assert!((student_t_critical(30, 0.95).unwrap() - 2.042_272_456_3).abs() < 1.0e-8);
        assert!((student_t_critical(10_000, 0.95).unwrap() - Z_SCORE_95).abs() < 3.0e-4);

        // Multi-decade positive parameters solved cleanly with LogSpace + move_off_bounds + trace
        // + exact 0-ULP parity between least_squares_box and least_squares_box_batched.
        let true_x = [1.0e-3_f64, 5.0e3_f64];
        let x0 = [1.0e-4, 5.0e2]; // starts right on lower bound for x0!
        let lower = [1.0e-4, 1.0e1];
        let upper = [1.0e-1, 1.0e5];
        let cfg = LeastSquaresConfig {
            scaling: ParameterScaling::LogSpace,
            move_off_bounds: true,
            record_trace: true,
            grad_tol: 1.0e-10,
            step_tol: 1.0e-12,
            cost_tol: 1.0e-15,
            ..LeastSquaresConfig::default()
        };
        let eval_res = |p: &[f64]| -> Result<Vec<f64>, SysidError> {
            let mut r = Vec::with_capacity(12);
            for k in 1..=12 {
                let t = k as f64 * 0.1;
                let y_pred = p[0] * 1.0e3 * (2.0 * t).sin() + (p[1] / 1.0e3) * (3.0 * t).cos();
                let y_true =
                    true_x[0] * 1.0e3 * (2.0 * t).sin() + (true_x[1] / 1.0e3) * (3.0 * t).cos();
                r.push(y_pred - y_true);
            }
            Ok(r)
        };
        let rep_seq = least_squares_box(&x0, &lower, &upper, &cfg, eval_res).unwrap();
        let rep_bat = least_squares_box_batched(&x0, &lower, &upper, &cfg, |batch| {
            batch.iter().map(|p| eval_res(p)).collect()
        })
        .unwrap();
        assert_eq!(rep_seq.x, rep_bat.x, "batched LM must match sequential 0-ULP");
        assert!((rep_seq.x[0] - true_x[0]).abs() < 1.0e-11);
        assert!((rep_seq.x[1] - true_x[1]).abs() < 1.0e-6);
        assert!(rep_seq.initial_condition_number.is_finite());
        assert!(!rep_seq.trace.is_empty());

        // Check derivatives verification + bound-hit insight + correlation matrix.
        let cfg_chk = LeastSquaresConfig {
            check_derivatives: true,
            ..LeastSquaresConfig::default()
        };
        let rep_jac = least_squares_box_with_jac(
            &[-0.5, 4.0],
            &[-1.0, -2.0],
            &[1.0, 5.0],
            &cfg_chk,
            |p| Ok(vec![p[0] - 2.0, p[1] + 3.0, p[0] + p[1] - 1.0, 0.5 * p[0] - p[1]]),
            |_p, _r| Ok(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, -1.0]),
        )
        .unwrap();
        assert!(rep_jac.max_jacobian_fd_error.unwrap() < 1.0e-8);
        let ci = parameter_confidence_intervals(
            &rep_jac.jacobian,
            &rep_jac.residual,
            2,
            &ConfidenceIntervalConfig::default(),
        )
        .unwrap();
        assert!((ci.critical_value - student_t_critical(2, 0.95).unwrap()).abs() < 1.0e-12);
        assert_eq!(ci.correlation.len(), 4);
        assert!((ci.correlation[0] - 1.0).abs() < 1.0e-12);
        assert!((ci.correlation[3] - 1.0).abs() < 1.0e-12);
        let names = vec!["p0".to_string(), "p1".to_string()];
        let insights = generate_sysid_insights(&names, &rep_jac.x, &[-1.0, -2.0], &[1.0, 5.0], Some(&ci));
        assert!(
            insights.iter().any(|ins| ins.title == "Upper Bound Hit" && ins.message.contains("p0")),
            "expected Upper Bound Hit insight for p0, got {insights:?}"
        );
    }
}
