//! Sampled-data control runtime, typed Clarke/Park convention battery, MTPA +
//! field-weakening allocation, multirate SuperdenseTime scheduling, fixed-point
//! replay, PLL/Kalman observers with sensor-fault isolation receipts, and PO-23
//! stability honesty (local LTI margins vs saturated/delayed reachability and
//! Poincare/Floquet audits) (`frankensim-ext-control-runtime-0a1k`,
//! `e4.control_runtime`).
//!
//! **Key architectural discipline (PO-23 / D11):**
//! 1. Every three-phase / alpha-beta / d-q vector carries an explicit
//!    [`ClarkeParkConvention`] declaring normalization (`PowerInvariant` vs
//!    `AmplitudeInvariant`), phase order (`AbcPositive` vs `AcbNegative`),
//!    angle domain (`MechanicalRad { pole_pairs }` vs `ElectricalRad`), and
//!    quadrature sign (`QLeadsD` vs `QLagsD`). Mixing mismatched conventions is
//!    refused with a typed error.
//! 2. Local LTI stability margins ([`LtiStabilityReceipt`]) explicitly declare
//!    `certifies_saturated_loop = false` and CANNOT certify a saturated,
//!    delayed, quantized, or periodic/hybrid loop. Nonlinear closed-loop
//!    reachability ([`audit_saturated_closed_loop`]) and Poincare/Floquet
//!    ([`audit_poincare_floquet_2d`]) catch unstable saturated operating regions
//!    even when local LTI margins pass cleanly.

#![deny(unsafe_code)]

use core::fmt;

use fs_math::det;

/// Maximum number of scheduled tasks in a single [`MultirateClock`].
pub const MAX_MULTIRATE_TASKS: usize = 16;

/// Maximum simulation steps allowed in a single bounded stability or replay audit.
pub const MAX_AUDIT_STEPS: usize = 50_000;

/// Normalization convention for Clarke/Park transformations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformNormalization {
    /// Power-invariant (`k_a = sqrt(2/3)`, `k_b = 1/sqrt(2)`, `P = v_d i_d + v_q i_q + v_0 i_0`).
    PowerInvariant,
    /// Amplitude-invariant (`k_a = 2/3`, `k_b = 1/sqrt(3)`, `|i_dq| == I_peak`, `P = 1.5(v_d i_d + v_q i_q) + 3 v_0 i_0`).
    AmplitudeInvariant,
}

/// Three-phase sequence order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseOrder {
    /// Standard positive sequence `a, b, c`.
    AbcPositive,
    /// Reversed negative sequence `a, c, b` (swaps `b` and `c` phases).
    AcbNegative,
}

/// Angle domain attached to a Clarke/Park frame convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AngleDomain {
    /// Rotor mechanical angle [rad]; converted to electrical angle via `pole_pairs * theta_mech`.
    MechanicalRad {
        /// Positive pole-pair count (`>= 1`).
        pole_pairs: u32,
    },
    /// Already-scaled electrical angle [rad].
    ElectricalRad,
}

/// Quadrature-axis orientation relative to the direct (`d`) axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuadratureSign {
    /// Standard counterclockwise convention: `q` leads `d` by `+pi/2`.
    QLeadsD,
    /// Clockwise convention: `q` lags `d` by `-pi/2`.
    QLagsD,
}

/// Complete, self-describing Clarke/Park coordinate convention carried by every signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClarkeParkConvention {
    /// Power-invariant vs amplitude-invariant scaling.
    pub normalization: TransformNormalization,
    /// Three-phase sequence (`a-b-c` vs `a-c-b`).
    pub phase_order: PhaseOrder,
    /// Mechanical (with explicit `pole_pairs`) vs electrical angle domain.
    pub angle_domain: AngleDomain,
    /// Direction of `q` axis relative to `d` axis.
    pub quadrature_sign: QuadratureSign,
}

impl ClarkeParkConvention {
    /// FrankenSim standard power-invariant mechanical-angle convention (`fs-control::synchronous`).
    #[must_use]
    pub const fn power_invariant_mechanical(pole_pairs: u32) -> Self {
        Self {
            normalization: TransformNormalization::PowerInvariant,
            phase_order: PhaseOrder::AbcPositive,
            angle_domain: AngleDomain::MechanicalRad { pole_pairs },
            quadrature_sign: QuadratureSign::QLeadsD,
        }
    }

    /// Validate that pole-pair count is nonzero when `MechanicalRad` is declared.
    pub fn validate(&self) -> Result<(), RuntimeControlError> {
        if let AngleDomain::MechanicalRad { pole_pairs } = self.angle_domain
            && pole_pairs == 0
        {
            return Err(RuntimeControlError::InvalidParameter(
                "pole_pairs must be >= 1 for MechanicalRad convention",
            ));
        }
        Ok(())
    }
}

/// Typed angle tagged with its explicit [`AngleDomain`] so mechanical and electrical angles
/// cannot be silently confused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaggedAngle {
    /// Angle value [rad].
    pub value_rad: f64,
    /// Declared angle domain (must match the transform's [`ClarkeParkConvention::angle_domain`]).
    pub domain: AngleDomain,
}

impl TaggedAngle {
    /// Construct a validated mechanical angle [rad].
    pub fn mechanical(value_rad: f64, pole_pairs: u32) -> Result<Self, RuntimeControlError> {
        if !value_rad.is_finite() || pole_pairs == 0 {
            return Err(RuntimeControlError::InvalidParameter(
                "mechanical angle must be finite with pole_pairs >= 1",
            ));
        }
        Ok(Self {
            value_rad,
            domain: AngleDomain::MechanicalRad { pole_pairs },
        })
    }

    /// Construct a validated electrical angle [rad].
    pub fn electrical(value_rad: f64) -> Result<Self, RuntimeControlError> {
        if !value_rad.is_finite() {
            return Err(RuntimeControlError::InvalidParameter(
                "electrical angle must be finite",
            ));
        }
        Ok(Self {
            value_rad,
            domain: AngleDomain::ElectricalRad,
        })
    }

    /// Electrical angle [rad] after validating domain agreement with `convention`.
    pub fn electrical_rad_for(
        &self,
        convention: ClarkeParkConvention,
    ) -> Result<f64, RuntimeControlError> {
        convention.validate()?;
        if !self.value_rad.is_finite() {
            return Err(RuntimeControlError::InvalidParameter(
                "angle must be finite",
            ));
        }
        if self.domain != convention.angle_domain {
            return Err(RuntimeControlError::AngleDomainMismatch {
                expected: convention.angle_domain,
                found: self.domain,
            });
        }
        let elec = match self.domain {
            AngleDomain::MechanicalRad { pole_pairs } => f64::from(pole_pairs) * self.value_rad,
            AngleDomain::ElectricalRad => self.value_rad,
        };
        if !elec.is_finite() {
            return Err(RuntimeControlError::InvalidParameter(
                "electrical angle overflowed finite range",
            ));
        }
        Ok(elec)
    }
}

/// Three-phase `[a, b, c]` signal carrying its declared [`ClarkeParkConvention`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbcSignal {
    /// Phase values `[a, b, c]` in physical units.
    pub phases: [f64; 3],
    /// Declared convention.
    pub convention: ClarkeParkConvention,
}

/// Stationary `[alpha, beta, zero]` signal carrying its declared [`ClarkeParkConvention`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlphaBetaSignal {
    /// Alpha-axis component.
    pub alpha: f64,
    /// Beta-axis component.
    pub beta: f64,
    /// Zero-sequence (homopolar) component.
    pub zero: f64,
    /// Declared convention.
    pub convention: ClarkeParkConvention,
}

/// Rotating `[d, q, zero]` signal carrying its declared [`ClarkeParkConvention`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DqSignal {
    /// Direct-axis component.
    pub d: f64,
    /// Quadrature-axis component.
    pub q: f64,
    /// Zero-sequence component.
    pub zero: f64,
    /// Declared convention.
    pub convention: ClarkeParkConvention,
}

/// Structured sensor-fault isolation receipt produced by [`KalmanObserver2`] or [`AnglePllObserver`].
#[derive(Debug, Clone, PartialEq)]
pub struct FaultIsolationReceipt {
    /// Stable sensor channel identifier.
    pub channel_id: String,
    /// Fault classification tag (e.g. `"innovation_chi2_exceeded"`, `"pll_phase_slip"`).
    pub fault_kind: &'static str,
    /// Superdense timestamp when isolation latched.
    pub timestamp: SuperdenseTimestamp,
    /// Observed normalized innovation squared (Mahalanobis statistic) or phase error magnitude.
    pub statistic: f64,
    /// Configured detection threshold exceeded.
    pub threshold: f64,
    /// Number of consecutive violations observed before latching isolation.
    pub consecutive_violations: u32,
    /// Whether the monitor transitioned the channel into isolated fallback mode.
    pub isolated: bool,
}

/// Typed refusal surface for sampled-data control runtime, convention enforcement,
/// observability/fault checks, and PO-23 stability certification.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeControlError {
    /// Invalid, non-finite, or out-of-range parameter/input.
    InvalidParameter(&'static str),
    /// Mismatched [`ClarkeParkConvention`] across coupled transform or power stages.
    ConventionMismatch {
        /// Convention expected by the receiver.
        expected: ClarkeParkConvention,
        /// Convention tagged on the supplied signal.
        found: ClarkeParkConvention,
    },
    /// Mismatched [`AngleDomain`] (mechanical vs electrical or wrong `pole_pairs`).
    AngleDomainMismatch {
        /// Domain required by the transform convention.
        expected: AngleDomain,
        /// Domain carried by the supplied [`TaggedAngle`].
        found: AngleDomain,
    },
    /// Linear discrete system failed full-rank observability check.
    UnobservableSystem {
        /// State dimension `n`.
        state_dim: usize,
        /// Computed rank of `[C; C A; ...; C A^{n-1}]`.
        rank: usize,
    },
    /// Active sensor fault isolated by the observer monitor.
    SensorFaultIsolated(FaultIsolationReceipt),
    /// PO-23 stability certification refused (e.g., LTI margins pass, yet saturated or
    /// delayed loop diverges outside RoA, or Floquet multiplier `>= 1`).
    StabilityRefused {
        /// Reason code.
        reason: &'static str,
        /// Local LTI closed-loop spectral radius (or Floquet modulus).
        spectral_metric: f64,
        /// First step index where nonlinear trajectory escaped (if applicable).
        divergence_step: Option<usize>,
    },
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl fmt::Display for RuntimeControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "control runtime error: {self:?}")
    }
}

impl std::error::Error for RuntimeControlError {}

// ---------------------------------------------------------------------------
// 1. Typed Clarke / Park Convention Battery
// ---------------------------------------------------------------------------

/// Forward Clarke transform `abc -> alpha/beta/zero` honoring all declared convention fields.
pub fn clarke_forward(abc: &AbcSignal) -> Result<AlphaBetaSignal, RuntimeControlError> {
    abc.convention.validate()?;
    if abc.phases.iter().any(|v| !v.is_finite()) {
        return Err(RuntimeControlError::InvalidParameter(
            "abc phases must be finite",
        ));
    }
    let a = abc.phases[0];
    let (b, c) = match abc.convention.phase_order {
        PhaseOrder::AbcPositive => (abc.phases[1], abc.phases[2]),
        PhaseOrder::AcbNegative => (abc.phases[2], abc.phases[1]),
    };
    let (alpha, beta, zero) = match abc.convention.normalization {
        TransformNormalization::PowerInvariant => {
            let s23 = det::sqrt(2.0 / 3.0);
            let inv_s2 = det::sqrt(0.5);
            let inv_s3 = 1.0 / det::sqrt(3.0);
            (
                s23 * (a - 0.5 * (b + c)),
                inv_s2 * (b - c),
                inv_s3 * (a + b + c),
            )
        }
        TransformNormalization::AmplitudeInvariant => {
            let inv_s3 = 1.0 / det::sqrt(3.0);
            (
                (2.0 / 3.0) * (a - 0.5 * (b + c)),
                inv_s3 * (b - c),
                (a + b + c) / 3.0,
            )
        }
    };
    if !alpha.is_finite() || !beta.is_finite() || !zero.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "clarke_forward overflowed finite range",
        ));
    }
    Ok(AlphaBetaSignal {
        alpha,
        beta,
        zero,
        convention: abc.convention,
    })
}

/// Inverse Clarke transform `alpha/beta/zero -> abc`, strictly refusing mismatched conventions.
pub fn clarke_inverse(
    ab: &AlphaBetaSignal,
    expected: ClarkeParkConvention,
) -> Result<AbcSignal, RuntimeControlError> {
    expected.validate()?;
    if ab.convention != expected {
        return Err(RuntimeControlError::ConventionMismatch {
            expected,
            found: ab.convention,
        });
    }
    if !ab.alpha.is_finite() || !ab.beta.is_finite() || !ab.zero.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "alpha/beta/zero components must be finite",
        ));
    }
    let (a, p1, p2) = match expected.normalization {
        TransformNormalization::PowerInvariant => {
            let s23 = det::sqrt(2.0 / 3.0);
            let inv_s2 = det::sqrt(0.5);
            let inv_s3 = 1.0 / det::sqrt(3.0);
            let a = s23 * ab.alpha + inv_s3 * ab.zero;
            let p1 = -0.5 * s23 * ab.alpha + inv_s2 * ab.beta + inv_s3 * ab.zero;
            let p2 = -0.5 * s23 * ab.alpha - inv_s2 * ab.beta + inv_s3 * ab.zero;
            (a, p1, p2)
        }
        TransformNormalization::AmplitudeInvariant => {
            let h_s3 = 0.5 * det::sqrt(3.0);
            let a = ab.alpha + ab.zero;
            let p1 = -0.5 * ab.alpha + h_s3 * ab.beta + ab.zero;
            let p2 = -0.5 * ab.alpha - h_s3 * ab.beta + ab.zero;
            (a, p1, p2)
        }
    };
    let phases = match expected.phase_order {
        PhaseOrder::AbcPositive => [a, p1, p2],
        PhaseOrder::AcbNegative => [a, p2, p1],
    };
    if phases.iter().any(|v| !v.is_finite()) {
        return Err(RuntimeControlError::InvalidParameter(
            "clarke_inverse overflowed finite range",
        ));
    }
    Ok(AbcSignal {
        phases,
        convention: expected,
    })
}

/// Forward Park transform `alpha/beta -> d/q`, validating angle domain and quadrature sign.
pub fn park_forward(
    ab: &AlphaBetaSignal,
    angle: TaggedAngle,
) -> Result<DqSignal, RuntimeControlError> {
    if !ab.alpha.is_finite() || !ab.beta.is_finite() || !ab.zero.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "alpha/beta/zero components must be finite",
        ));
    }
    let theta_e = angle.electrical_rad_for(ab.convention)?;
    let (s, c) = (det::sin(theta_e), det::cos(theta_e));
    let (d, q) = match ab.convention.quadrature_sign {
        QuadratureSign::QLeadsD => (c * ab.alpha + s * ab.beta, -s * ab.alpha + c * ab.beta),
        QuadratureSign::QLagsD => (c * ab.alpha + s * ab.beta, s * ab.alpha - c * ab.beta),
    };
    if !d.is_finite() || !q.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "park_forward overflowed finite range",
        ));
    }
    Ok(DqSignal {
        d,
        q,
        zero: ab.zero,
        convention: ab.convention,
    })
}

/// Inverse Park transform `d/q -> alpha/beta`, strictly refusing mismatched conventions or angle domains.
pub fn park_inverse(
    dq: &DqSignal,
    angle: TaggedAngle,
    expected: ClarkeParkConvention,
) -> Result<AlphaBetaSignal, RuntimeControlError> {
    expected.validate()?;
    if dq.convention != expected {
        return Err(RuntimeControlError::ConventionMismatch {
            expected,
            found: dq.convention,
        });
    }
    if !dq.d.is_finite() || !dq.q.is_finite() || !dq.zero.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "d/q/zero components must be finite",
        ));
    }
    let theta_e = angle.electrical_rad_for(expected)?;
    let (s, c) = (det::sin(theta_e), det::cos(theta_e));
    let q_ccw = match expected.quadrature_sign {
        QuadratureSign::QLeadsD => dq.q,
        QuadratureSign::QLagsD => -dq.q,
    };
    let alpha = c * dq.d - s * q_ccw;
    let beta = s * dq.d + c * q_ccw;
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "park_inverse overflowed finite range",
        ));
    }
    Ok(AlphaBetaSignal {
        alpha,
        beta,
        zero: dq.zero,
        convention: expected,
    })
}

/// Exact three-phase instantaneous electrical power [W] from convention-matched `v_dq` and `i_dq`.
pub fn three_phase_dq_power_w(v: &DqSignal, i: &DqSignal) -> Result<f64, RuntimeControlError> {
    v.convention.validate()?;
    if v.convention != i.convention {
        return Err(RuntimeControlError::ConventionMismatch {
            expected: v.convention,
            found: i.convention,
        });
    }
    if ![v.d, v.q, v.zero, i.d, i.q, i.zero]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err(RuntimeControlError::InvalidParameter(
            "dq power inputs must be finite",
        ));
    }
    let p = match v.convention.normalization {
        TransformNormalization::PowerInvariant => v.d * i.d + v.q * i.q + v.zero * i.zero,
        TransformNormalization::AmplitudeInvariant => {
            1.5 * (v.d * i.d + v.q * i.q) + 3.0 * v.zero * i.zero
        }
    };
    if !p.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "three_phase_dq_power_w overflowed finite range",
        ));
    }
    Ok(p)
}

// ---------------------------------------------------------------------------
// 2. SuperdenseTime Multirate Clock, Quantizer & Fixed-Point PI Replay
// ---------------------------------------------------------------------------

/// Drift-free superdense discrete timestamp `(time_ns, micro_step)` for deterministic
/// simultaneous multirate task ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct SuperdenseTimestamp {
    /// Physical elapsed time in integer nanoseconds.
    pub time_ns: u64,
    /// Discrete micro-step ordering simultaneous events at the same `time_ns`.
    pub micro_step: u32,
}

/// One periodic task registered in [`MultirateClock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultirateTaskSpec {
    /// Stable task identifier (used for deterministic tie-breaking).
    pub task_id: String,
    /// Sampling period in integer nanoseconds (`> 0`).
    pub period_ns: u64,
    /// Priority rank (lower value executes first at equal `time_ns`).
    pub priority: u16,
}

/// One deterministic scheduled firing emitted by [`MultirateClock::next_firing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledFiring {
    /// Task identifier.
    pub task_id: String,
    /// Priority rank.
    pub priority: u16,
    /// Exact superdense timestamp `(time_ns, micro_step)`.
    pub timestamp: SuperdenseTimestamp,
    /// Monotonic firing counter for this task (`0, 1, 2, ...`).
    pub tick_index: u64,
}

#[derive(Debug, Clone)]
struct ClockTaskState {
    spec: MultirateTaskSpec,
    next_due_ns: u64,
    tick_count: u64,
}

/// Deterministic superdense multirate scheduler enforcing exact simultaneous-event ordering.
#[derive(Debug, Clone)]
pub struct MultirateClock {
    tasks: Vec<ClockTaskState>,
    last_time_ns: Option<u64>,
    micro_step: u32,
}

impl MultirateClock {
    /// Build a validated multirate clock over `1..=MAX_MULTIRATE_TASKS` distinct tasks.
    pub fn new(specs: Vec<MultirateTaskSpec>) -> Result<Self, RuntimeControlError> {
        if specs.is_empty() || specs.len() > MAX_MULTIRATE_TASKS {
            return Err(RuntimeControlError::InvalidParameter(
                "MultirateClock requires 1..=MAX_MULTIRATE_TASKS tasks",
            ));
        }
        let mut tasks = Vec::with_capacity(specs.len());
        for (idx, s) in specs.iter().enumerate() {
            if s.task_id.trim().is_empty() || s.period_ns == 0 {
                return Err(RuntimeControlError::InvalidParameter(
                    "multirate task requires non-empty task_id and period_ns > 0",
                ));
            }
            if specs[..idx]
                .iter()
                .any(|prev| prev.task_id.trim() == s.task_id.trim())
            {
                return Err(RuntimeControlError::InvalidParameter(
                    "duplicate task_id in MultirateClock",
                ));
            }
            tasks.push(ClockTaskState {
                spec: s.clone(),
                next_due_ns: 0,
                tick_count: 0,
            });
        }
        Ok(Self {
            tasks,
            last_time_ns: None,
            micro_step: 0,
        })
    }

    /// Pop the next deterministic firing `(time_ns, priority, task_id)` with exact superdense micro-step.
    pub fn next_firing(&mut self) -> Result<ScheduledFiring, RuntimeControlError> {
        let mut best_idx = 0usize;
        for i in 1..self.tasks.len() {
            let a = &self.tasks[i];
            let b = &self.tasks[best_idx];
            let better = a.next_due_ns.cmp(&b.next_due_ns)
                .then_with(|| a.spec.priority.cmp(&b.spec.priority))
                .then_with(|| a.spec.task_id.cmp(&b.spec.task_id))
                .is_lt();
            if better {
                best_idx = i;
            }
        }
        let t_ns = self.tasks[best_idx].next_due_ns;
        let micro = match self.last_time_ns {
            Some(prev) if prev == t_ns => {
                self.micro_step = self.micro_step.checked_add(1).ok_or(
                    RuntimeControlError::InvalidParameter("superdense micro_step overflow"),
                )?;
                self.micro_step
            }
            _ => {
                self.last_time_ns = Some(t_ns);
                self.micro_step = 0;
                0
            }
        };
        let task = &mut self.tasks[best_idx];
        let tick_index = task.tick_count;
        task.tick_count = task
            .tick_count
            .checked_add(1)
            .ok_or(RuntimeControlError::InvalidParameter("tick_count overflow"))?;
        task.next_due_ns = task
            .next_due_ns
            .checked_add(task.spec.period_ns)
            .ok_or(RuntimeControlError::InvalidParameter("time_ns overflow"))?;
        Ok(ScheduledFiring {
            task_id: task.spec.task_id.clone(),
            priority: task.spec.priority,
            timestamp: SuperdenseTimestamp {
                time_ns: t_ns,
                micro_step: micro,
            },
            tick_index,
        })
    }
}

/// Uniform ADC / DAC / fixed-point quantizer with explicit saturation bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformQuantizer {
    /// Least-significant-bit quantum (`> 0`).
    pub lsb: f64,
    /// Lower saturation rail.
    pub min_val: f64,
    /// Upper saturation rail (`>= min_val`).
    pub max_val: f64,
}

impl UniformQuantizer {
    /// Validate quantizer parameters.
    pub fn validate(&self) -> Result<(), RuntimeControlError> {
        if !self.lsb.is_finite()
            || self.lsb <= 0.0
            || !self.min_val.is_finite()
            || !self.max_val.is_finite()
            || self.min_val > self.max_val
        {
            return Err(RuntimeControlError::InvalidParameter(
                "UniformQuantizer requires finite lsb > 0 and min_val <= max_val",
            ));
        }
        Ok(())
    }

    /// Quantize `x` using ties-to-even rounding and hard rail saturation.
    pub fn quantize(&self, x: f64) -> Result<f64, RuntimeControlError> {
        self.validate()?;
        if !x.is_finite() {
            return Err(RuntimeControlError::InvalidParameter(
                "quantizer input must be finite",
            ));
        }
        let clamped = x.clamp(self.min_val, self.max_val);
        let scaled = clamped / self.lsb;
        if !scaled.is_finite() {
            return Err(RuntimeControlError::InvalidParameter(
                "quantizer ratio clamped / lsb overflowed finite range",
            ));
        }
        let q = scaled.round_ties_even() * self.lsb;
        if !q.is_finite() {
            return Err(RuntimeControlError::InvalidParameter(
                "quantizer output overflowed finite range",
            ));
        }
        Ok(q.clamp(self.min_val, self.max_val))
    }
}

/// Bit-exact Q16.16 fixed-point PI controller with clamping and back-calculation anti-windup
/// for deterministic embedded-target replay comparison against floating-point control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedPointPiQ16 {
    kp_q16: i64,
    ki_ts_q16: i64,
    kaw_ts_q16: i64,
    u_min_q16: i64,
    u_max_q16: i64,
    integrator_q16: i64,
}

const Q16_SCALE: f64 = 65_536.0;
const Q16_SHIFT: i32 = 16;

fn to_q16(val: f64) -> Result<i64, RuntimeControlError> {
    if !val.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "Q16.16 value must be finite",
        ));
    }
    let scaled = (val * Q16_SCALE).round_ties_even();
    if scaled.abs() > 1.0e14 {
        return Err(RuntimeControlError::InvalidParameter(
            "Q16.16 conversion out of representable range",
        ));
    }
    Ok(scaled as i64)
}

fn mul_q16(a: i64, b: i64) -> Result<i64, RuntimeControlError> {
    let prod = i128::from(a) * i128::from(b);
    let rounded = if prod >= 0 {
        (prod + (1i128 << (Q16_SHIFT - 1))) >> Q16_SHIFT
    } else {
        -((-prod + (1i128 << (Q16_SHIFT - 1))) >> Q16_SHIFT)
    };
    i64::try_from(rounded).map_err(|_| {
        RuntimeControlError::InvalidParameter("Q16.16 multiplication overflowed i64")
    })
}

impl FixedPointPiQ16 {
    /// Construct a Q16.16 fixed-point PI controller from physical gains and saturation bounds.
    pub fn new(
        kp: f64,
        ki: f64,
        sample_period_s: f64,
        anti_windup_time_s: f64,
        u_min: f64,
        u_max: f64,
    ) -> Result<Self, RuntimeControlError> {
        if !kp.is_finite()
            || kp < 0.0
            || !ki.is_finite()
            || ki < 0.0
            || !sample_period_s.is_finite()
            || sample_period_s <= 0.0
            || !anti_windup_time_s.is_finite()
            || anti_windup_time_s < 0.0
            || !u_min.is_finite()
            || !u_max.is_finite()
            || u_min > u_max
        {
            return Err(RuntimeControlError::InvalidParameter(
                "invalid FixedPointPiQ16 gains, sample period, or limits",
            ));
        }
        let track = if anti_windup_time_s == 0.0 {
            1.0
        } else {
            sample_period_s / (anti_windup_time_s + sample_period_s)
        };
        Ok(Self {
            kp_q16: to_q16(kp)?,
            ki_ts_q16: to_q16(ki * sample_period_s)?,
            kaw_ts_q16: to_q16(track)?,
            u_min_q16: to_q16(u_min)?,
            u_max_q16: to_q16(u_max)?,
            integrator_q16: 0,
        })
    }

    /// Execute one bit-exact integer Q16.16 PI step with back-calculation anti-windup,
    /// returning `(saturated_output_f64, saturated_flag)`.
    pub fn step(&mut self, error: f64) -> Result<(f64, bool), RuntimeControlError> {
        let e_q16 = to_q16(error)?;
        let p_q16 = mul_q16(self.kp_q16, e_q16)?;
        let di_q16 = mul_q16(self.ki_ts_q16, e_q16)?;
        let z_pred = self
            .integrator_q16
            .checked_add(di_q16)
            .ok_or(RuntimeControlError::InvalidParameter("Q16.16 integrator overflow"))?;
        let u_unsat = p_q16
            .checked_add(z_pred)
            .ok_or(RuntimeControlError::InvalidParameter("Q16.16 output overflow"))?;
        let u_sat = u_unsat.clamp(self.u_min_q16, self.u_max_q16);
        let saturated = u_sat != u_unsat;
        let sat_diff = u_sat
            .checked_sub(u_unsat)
            .ok_or(RuntimeControlError::InvalidParameter("Q16.16 anti-windup diff overflow"))?;
        let aw_corr = mul_q16(self.kaw_ts_q16, sat_diff)?;
        self.integrator_q16 = z_pred
            .checked_add(aw_corr)
            .ok_or(RuntimeControlError::InvalidParameter("Q16.16 anti-windup overflow"))?;
        Ok((u_sat as f64 / Q16_SCALE, saturated))
    }

    /// Current Q16.16 integer integrator word (for exact bit-replay verification).
    #[must_use]
    pub const fn integrator_q16_raw(&self) -> i64 {
        self.integrator_q16
    }
}

// ---------------------------------------------------------------------------
// 3. Exact MTPA + Field-Weakening Interior/Surface PM Allocator
// ---------------------------------------------------------------------------

/// Interior or surface permanent-magnet synchronous machine electrical parameters in
/// power-invariant d/q coordinates (`T_em = p * (lambda_pm * i_q + (Ld - Lq) * i_d * i_q)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IpmsmParameters {
    /// Positive pole-pair count (`>= 1`).
    pub pole_pairs: u32,
    /// Permanent-magnet d-axis flux linkage in power-invariant units [Wb] (`> 0`).
    pub lambda_pm_wb: f64,
    /// Direct-axis inductance `L_d` [H] (`> 0`).
    pub ld_h: f64,
    /// Quadrature-axis inductance `L_q` [H] (`> 0`).
    pub lq_h: f64,
    /// Per-phase stator resistance `R_s` [Ohm] (`>= 0`).
    pub rs_ohm: f64,
    /// Maximum power-invariant stator current vector magnitude `I_max` [A] (`> 0`).
    pub i_max_a: f64,
}

impl IpmsmParameters {
    /// Validate machine electrical parameters.
    pub fn validate(&self) -> Result<(), RuntimeControlError> {
        if self.pole_pairs == 0
            || !self.lambda_pm_wb.is_finite()
            || self.lambda_pm_wb <= 0.0
            || !self.ld_h.is_finite()
            || self.ld_h <= 0.0
            || !self.lq_h.is_finite()
            || self.lq_h <= 0.0
            || !self.rs_ohm.is_finite()
            || self.rs_ohm < 0.0
            || !self.i_max_a.is_finite()
            || self.i_max_a <= 0.0
        {
            return Err(RuntimeControlError::InvalidParameter(
                "invalid IpmsmParameters",
            ));
        }
        Ok(())
    }

    /// Electromagnetic torque [N m] for power-invariant `[i_d, i_q]` [A].
    #[must_use]
    pub fn torque_nm(&self, id: f64, iq: f64) -> f64 {
        f64::from(self.pole_pairs) * (self.lambda_pm_wb * iq + (self.ld_h - self.lq_h) * id * iq)
    }

    /// Steady-state stator voltage magnitude [V] at electrical speed `omega_e_rad_s`.
    #[must_use]
    pub fn steady_voltage_mag_v(&self, id: f64, iq: f64, omega_e_rad_s: f64) -> f64 {
        let vd = self.rs_ohm * id - omega_e_rad_s * self.lq_h * iq;
        let vq = self.rs_ohm * iq + omega_e_rad_s * (self.ld_h * id + self.lambda_pm_wb);
        det::sqrt(vd * vd + vq * vq)
    }
}

/// Result of MTPA + voltage-ellipse field-weakening current allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpaFieldWeakeningReceipt {
    /// Allocated power-invariant `[i_d, i_q]` current command [A].
    pub current_dq_a: [f64; 2],
    /// Achieved constitutive electromagnetic torque [N m].
    pub achieved_torque_nm: f64,
    /// Steady-state stator voltage magnitude at allocated operating point [V].
    pub steady_voltage_v: f64,
    /// True if the voltage ellipse forced negative `i_d` field weakening relative to MTPA.
    pub field_weakening_active: bool,
    /// True if the current-circle ceiling `I_max` was active.
    pub current_limited: bool,
    /// True if the voltage-ellipse ceiling `V_max` was active.
    pub voltage_limited: bool,
}

/// Cancellation-free exact MTPA curve `i_d(i_q)` satisfying `delta_L * i_d^2 + lambda_pm * i_d - delta_L * i_q^2 = 0`.
fn mtpa_id_from_iq(params: &IpmsmParameters, iq: f64) -> f64 {
    let dl = params.ld_h - params.lq_h;
    let num = 2.0 * dl * iq * iq;
    let rad = det::sqrt(params.lambda_pm_wb * params.lambda_pm_wb + 4.0 * dl * dl * iq * iq);
    num / (params.lambda_pm_wb + rad)
}

/// Allocate optimal power-invariant `[i_d, i_q]` honoring MTPA, current circle `||i|| <= I_max`,
/// and high-speed voltage-ellipse field weakening `||v_ss|| <= v_max_v`.
pub fn allocate_mtpa_field_weakening(
    params: &IpmsmParameters,
    requested_torque_nm: f64,
    omega_e_rad_s: f64,
    v_max_v: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<MtpaFieldWeakeningReceipt, RuntimeControlError> {
    if cancelled() {
        return Err(RuntimeControlError::Cancelled);
    }
    params.validate()?;
    if !requested_torque_nm.is_finite()
        || !omega_e_rad_s.is_finite()
        || !v_max_v.is_finite()
        || v_max_v < 0.0
    {
        return Err(RuntimeControlError::InvalidParameter(
            "allocate_mtpa_field_weakening requires finite torque, speed, and v_max_v >= 0",
        ));
    }

    // 1. Find maximum MTPA |iq| inside the current circle i_d(iq)^2 + iq^2 <= I_max^2:
    let mut lo = 0.0_f64;
    let mut hi = params.i_max_a;
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        let id_m = mtpa_id_from_iq(params, mid);
        if id_m * id_m + mid * mid <= params.i_max_a * params.i_max_a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let iq_mtpa_max = lo;
    let sign = if requested_torque_nm < 0.0 { -1.0 } else { 1.0 };
    let t_abs_req = requested_torque_nm.abs();
    let t_mtpa_max = params.torque_nm(mtpa_id_from_iq(params, iq_mtpa_max), iq_mtpa_max);

    let (id_mtpa, iq_mtpa, mut current_limited) = if t_abs_req >= t_mtpa_max {
        (mtpa_id_from_iq(params, iq_mtpa_max), sign * iq_mtpa_max, true)
    } else if t_abs_req == 0.0 {
        (0.0, 0.0, false)
    } else {
        let mut a = 0.0_f64;
        let mut b = iq_mtpa_max;
        for _ in 0..70 {
            let mid = 0.5 * (a + b);
            let t_mid = params.torque_nm(mtpa_id_from_iq(params, mid), mid);
            if t_mid < t_abs_req {
                a = mid;
            } else {
                b = mid;
            }
        }
        let iq_sol = 0.5 * (a + b);
        (mtpa_id_from_iq(params, iq_sol), sign * iq_sol, false)
    };

    let v_mtpa = params.steady_voltage_mag_v(id_mtpa, iq_mtpa, omega_e_rad_s);
    if !v_mtpa.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "MTPA steady voltage magnitude overflowed finite range",
        ));
    }
    if v_mtpa <= v_max_v + 1.0e-12 {
        return Ok(MtpaFieldWeakeningReceipt {
            current_dq_a: [id_mtpa, iq_mtpa],
            achieved_torque_nm: params.torque_nm(id_mtpa, iq_mtpa),
            steady_voltage_v: v_mtpa,
            field_weakening_active: false,
            current_limited,
            voltage_limited: false,
        });
    }

    // 2. Voltage ellipse exceeded: search feasible i_d using exact closed-form quadratic
    // intersection of the voltage ellipse ||v(id, iq)||^2 <= v_max^2 and current circle
    // id^2 + iq^2 <= I_max^2, with a second-stage local zoom around best_id.
    struct BestFw {
        id: f64,
        iq: f64,
        t: f64,
        v: f64,
        found_feasible: bool,
        cost: f64,
    }
    let init_id = -params.i_max_a;
    let init_v = params.steady_voltage_mag_v(init_id, 0.0, omega_e_rad_s);
    let init_feasible = init_v <= v_max_v + 1.0e-12;
    let mut best = BestFw {
        id: init_id,
        iq: 0.0,
        t: 0.0,
        v: init_v,
        found_feasible: init_feasible,
        cost: if init_feasible {
            requested_torque_nm.abs() + 1.0e-6 * init_id.abs()
        } else {
            init_v
        },
    };

    let eval_id = |best: &mut BestFw, id: f64| {
        let iq_circle = det::sqrt((params.i_max_a * params.i_max_a - id * id).max(0.0));
        let a_d = params.rs_ohm * id;
        let b_d = -omega_e_rad_s * params.lq_h;
        let a_q = omega_e_rad_s * (params.ld_h * id + params.lambda_pm_wb);
        let b_q = params.rs_ohm;
        let qa = b_d * b_d + b_q * b_q;
        let qb = a_d * b_d + a_q * b_q;
        let qc = a_d * a_d + a_q * a_q - v_max_v * v_max_v;
        if !qa.is_finite() || !qb.is_finite() || !qc.is_finite() {
            return;
        }

        let interval = if qa <= 1.0e-30 {
            if qc <= 1.0e-24 {
                Some((-iq_circle, iq_circle))
            } else {
                None
            }
        } else {
            let disc = qb * qb - qa * qc;
            if !disc.is_finite() || disc < 0.0 {
                None
            } else {
                let sd = det::sqrt(disc);
                let lo = ((-qb - sd) / qa).max(-iq_circle);
                let hi = ((-qb + sd) / qa).min(iq_circle);
                if lo <= hi {
                    Some((lo, hi))
                } else {
                    None
                }
            }
        };

        if let Some((q_lo, q_hi)) = interval {
            let kt_eff = f64::from(params.pole_pairs)
                * (params.lambda_pm_wb + (params.ld_h - params.lq_h) * id);
            let iq_cand = if requested_torque_nm == 0.0 || kt_eff.abs() <= 1.0e-12 {
                0.0_f64.clamp(q_lo, q_hi)
            } else {
                (requested_torque_nm / kt_eff).clamp(q_lo, q_hi)
            };
            let v_cand = params.steady_voltage_mag_v(id, iq_cand, omega_e_rad_s);
            let t_cand = params.torque_nm(id, iq_cand);
            let cost = (t_cand - requested_torque_nm).abs()
                + 1.0e-6 * det::sqrt(id * id + iq_cand * iq_cand);
            if !best.found_feasible || cost < best.cost {
                best.found_feasible = true;
                best.cost = cost;
                best.id = id;
                best.iq = iq_cand;
                best.t = t_cand;
                best.v = v_cand;
            }
        } else if !best.found_feasible {
            let iq_min_v = if qa > 1.0e-30 {
                (-qb / qa).clamp(-iq_circle, iq_circle)
            } else {
                0.0
            };
            let v_min = params.steady_voltage_mag_v(id, iq_min_v, omega_e_rad_s);
            if v_min < best.cost {
                best.cost = v_min;
                best.id = id;
                best.iq = iq_min_v;
                best.t = params.torque_nm(id, iq_min_v);
                best.v = v_min;
            }
        }
    };

    let n_grid = 256usize;
    let id_lo_bound = -params.i_max_a;
    let id_hi_bound = if params.ld_h <= params.lq_h {
        id_mtpa.max(0.0).clamp(-params.i_max_a, params.i_max_a)
    } else {
        params.i_max_a
    };
    for k in 0..=n_grid {
        if cancelled() {
            return Err(RuntimeControlError::Cancelled);
        }
        let alpha = (k as f64) / (n_grid as f64);
        eval_id(&mut best, id_lo_bound + alpha * (id_hi_bound - id_lo_bound));
    }
    let coarse_step = (id_hi_bound - id_lo_bound) / (n_grid as f64);
    if coarse_step > 0.0 {
        let zoom_lo = (best.id - 2.0 * coarse_step).max(id_lo_bound);
        let zoom_hi = (best.id + 2.0 * coarse_step).min(id_hi_bound);
        let n_zoom = 64usize;
        for k in 0..=n_zoom {
            if cancelled() {
                return Err(RuntimeControlError::Cancelled);
            }
            let alpha = (k as f64) / (n_zoom as f64);
            eval_id(&mut best, zoom_lo + alpha * (zoom_hi - zoom_lo));
        }
    }
    if !best.found_feasible || !best.v.is_finite() || best.v > v_max_v + 1.0e-6 {
        return Err(RuntimeControlError::InvalidParameter(
            "operating speed exceeds feasible voltage ellipse within I_max",
        ));
    }
    let i_norm = det::sqrt(best.id * best.id + best.iq * best.iq);
    current_limited = i_norm >= params.i_max_a * (1.0 - 1.0e-4);

    Ok(MtpaFieldWeakeningReceipt {
        current_dq_a: [best.id, best.iq],
        achieved_torque_nm: best.t,
        steady_voltage_v: best.v,
        field_weakening_active: true,
        current_limited,
        voltage_limited: true,
    })
}

// ---------------------------------------------------------------------------
// 4. Observability Check, Angle PLL, Joseph-Form Kalman Observer & Fault Isolation
// ---------------------------------------------------------------------------

/// Verify exact algebraic observability rank of a linear discrete system `(A, C)` (`A: n x n`, `C: m x n`),
/// returning the rank of `[C; C A; ...; C A^{n-1}]` or refusing with [`RuntimeControlError::UnobservableSystem`].
pub fn verify_observability_rank(
    a_row_major: &[f64],
    c_row_major: &[f64],
    n: usize,
    m: usize,
    rank_tol: f64,
) -> Result<usize, RuntimeControlError> {
    if n == 0
        || m == 0
        || n > 16
        || m > 16
        || a_row_major.len() != n * n
        || c_row_major.len() != m * n
        || !rank_tol.is_finite()
        || rank_tol <= 0.0
        || a_row_major.iter().any(|v| !v.is_finite())
        || c_row_major.iter().any(|v| !v.is_finite())
    {
        return Err(RuntimeControlError::InvalidParameter(
            "invalid matrices or tolerance for verify_observability_rank",
        ));
    }
    let rows = m * n;
    // Build observability matrix O = [C; C A; ...; C A^{n-1}] stored column-major for pivoted Gram-Schmidt rank.
    let mut o_row = vec![0.0_f64; rows * n];
    let mut ca = c_row_major.to_vec();
    for k in 0..n {
        for r in 0..m {
            for col in 0..n {
                o_row[(k * m + r) * n + col] = ca[r * n + col];
            }
        }
        if k + 1 < n {
            let mut next_ca = vec![0.0_f64; m * n];
            for r in 0..m {
                for col in 0..n {
                    let mut sum = 0.0_f64;
                    for p in 0..n {
                        sum += ca[r * n + p] * a_row_major[p * n + col];
                    }
                    next_ca[r * n + col] = sum;
                }
            }
            ca = next_ca;
        }
    }

    // Column-pivoted modified Gram-Schmidt on columns of O with scale-safe norms:
    let col_norm_safe = |col: &[f64]| -> f64 {
        let s = col.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if s == 0.0 || !s.is_finite() {
            return s;
        }
        let inv = 1.0 / s;
        s * det::sqrt(col.iter().map(|v| (v * inv) * (v * inv)).sum::<f64>())
    };
    let mut cols: Vec<Vec<f64>> = (0..n)
        .map(|c| (0..rows).map(|r| o_row[r * n + c]).collect())
        .collect();
    let mut used = vec![false; n];
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut max_pivot = 0.0_f64;
    for _ in 0..n {
        let mut best_c = None;
        let mut best_norm = 0.0_f64;
        for (c, col) in cols.iter().enumerate() {
            if used[c] {
                continue;
            }
            let norm = col_norm_safe(col);
            if !norm.is_finite() {
                return Err(RuntimeControlError::InvalidParameter(
                    "observability matrix norm overflowed finite range",
                ));
            }
            if norm > best_norm {
                best_norm = norm;
                best_c = Some(c);
            }
        }
        let Some(piv) = best_c else { break };
        if basis.is_empty() {
            max_pivot = best_norm;
        }
        if max_pivot == 0.0 || best_norm <= rank_tol * max_pivot {
            break;
        }
        used[piv] = true;
        let q: Vec<f64> = cols[piv].iter().map(|v| v / best_norm).collect();
        for (c, col) in cols.iter_mut().enumerate() {
            if used[c] {
                continue;
            }
            let proj: f64 = col.iter().zip(&q).map(|(x, y)| x * y).sum();
            for (x, y) in col.iter_mut().zip(&q) {
                *x -= proj * *y;
            }
        }
        basis.push(q);
    }
    let rank = basis.len();
    if rank < n {
        return Err(RuntimeControlError::UnobservableSystem { state_dim: n, rank });
    }
    Ok(rank)
}

/// Quadrature phase-locked loop (PLL) electrical angle & speed observer with innovation fault detection.
#[derive(Debug, Clone)]
pub struct AnglePllObserver {
    channel_id: String,
    kp_rad_s: f64,
    ki_rad_s2: f64,
    sample_period_s: f64,
    phase_fault_threshold_rad: f64,
    trigger_count: u32,
    theta_hat_rad: f64,
    omega_hat_rad_s: f64,
    consecutive_violations: u32,
    isolated: bool,
}

impl AnglePllObserver {
    /// Construct a validated quadrature PLL observer.
    pub fn new(
        channel_id: impl Into<String>,
        kp_rad_s: f64,
        ki_rad_s2: f64,
        sample_period_s: f64,
        phase_fault_threshold_rad: f64,
        trigger_count: u32,
    ) -> Result<Self, RuntimeControlError> {
        let channel_id = channel_id.into();
        if channel_id.trim().is_empty()
            || !kp_rad_s.is_finite()
            || kp_rad_s <= 0.0
            || !ki_rad_s2.is_finite()
            || ki_rad_s2 <= 0.0
            || !sample_period_s.is_finite()
            || sample_period_s <= 0.0
            || !phase_fault_threshold_rad.is_finite()
            || phase_fault_threshold_rad <= 0.0
            || trigger_count == 0
        {
            return Err(RuntimeControlError::InvalidParameter(
                "invalid AnglePllObserver parameters",
            ));
        }
        Ok(Self {
            channel_id,
            kp_rad_s,
            ki_rad_s2,
            sample_period_s,
            phase_fault_threshold_rad,
            trigger_count,
            theta_hat_rad: 0.0,
            omega_hat_rad_s: 0.0,
            consecutive_violations: 0,
            isolated: false,
        })
    }

    /// Update PLL from measured angle `theta_meas_rad` at `timestamp`, returning `(theta_hat, omega_hat, phase_error)`
    /// or [`RuntimeControlError::SensorFaultIsolated`] when persistent phase slip exceeds threshold.
    pub fn update(
        &mut self,
        theta_meas_rad: f64,
        timestamp: SuperdenseTimestamp,
    ) -> Result<(f64, f64, f64), RuntimeControlError> {
        if !theta_meas_rad.is_finite() {
            return Err(RuntimeControlError::InvalidParameter(
                "measured angle must be finite",
            ));
        }
        let diff = theta_meas_rad - self.theta_hat_rad;
        let sin_err = det::sin(diff);
        let cos_err = det::cos(diff);
        let wrapped_err = det::atan2(sin_err, cos_err);
        if self.isolated {
            self.theta_hat_rad += self.sample_period_s * self.omega_hat_rad_s;
            return Err(RuntimeControlError::SensorFaultIsolated(
                FaultIsolationReceipt {
                    channel_id: self.channel_id.clone(),
                    fault_kind: "pll_phase_slip",
                    timestamp,
                    statistic: wrapped_err.abs(),
                    threshold: self.phase_fault_threshold_rad,
                    consecutive_violations: self.consecutive_violations,
                    isolated: true,
                },
            ));
        }
        if wrapped_err.abs() > self.phase_fault_threshold_rad {
            self.consecutive_violations = self.consecutive_violations.saturating_add(1);
            // Gate (reject) suspect measurement during debounce so corrupt samples cannot
            // poison `omega_hat`/`theta_hat` or mask a persistent hard fault!
            self.theta_hat_rad += self.sample_period_s * self.omega_hat_rad_s;
            if self.consecutive_violations >= self.trigger_count {
                self.isolated = true;
                return Err(RuntimeControlError::SensorFaultIsolated(
                    FaultIsolationReceipt {
                        channel_id: self.channel_id.clone(),
                        fault_kind: "pll_phase_slip",
                        timestamp,
                        statistic: wrapped_err.abs(),
                        threshold: self.phase_fault_threshold_rad,
                        consecutive_violations: self.consecutive_violations,
                        isolated: true,
                    },
                ));
            }
            return Ok((self.theta_hat_rad, self.omega_hat_rad_s, wrapped_err));
        } else {
            self.consecutive_violations = 0;
        }
        self.omega_hat_rad_s += self.ki_rad_s2 * self.sample_period_s * sin_err;
        let omega_eff = self.omega_hat_rad_s + self.kp_rad_s * sin_err;
        self.theta_hat_rad += self.sample_period_s * omega_eff;
        Ok((self.theta_hat_rad, self.omega_hat_rad_s, wrapped_err))
    }

    /// Explicitly clear a latched sensor isolation state after external fault recovery.
    pub fn clear_isolation(&mut self) {
        self.isolated = false;
        self.consecutive_violations = 0;
    }

    /// Current estimated angle [rad].
    #[must_use]
    pub const fn theta_hat_rad(&self) -> f64 {
        self.theta_hat_rad
    }

    /// Current estimated speed [rad/s].
    #[must_use]
    pub const fn omega_hat_rad_s(&self) -> f64 {
        self.omega_hat_rad_s
    }

    /// Whether the sensor channel is currently isolated.
    #[must_use]
    pub const fn is_isolated(&self) -> bool {
        self.isolated
    }
}

/// 2-state discrete linear Kalman observer (`x_{k+1} = A x_k + B u_k`, `y_k = C x_k`, scalar measurement)
/// using Joseph-form covariance update for guaranteed symmetry/PSD and Mahalanobis chi-squared fault isolation.
#[derive(Debug, Clone)]
pub struct KalmanObserver2 {
    channel_id: String,
    a: [[f64; 2]; 2],
    b: [f64; 2],
    c: [f64; 2],
    q_cov: [[f64; 2]; 2],
    r_var: f64,
    chi2_threshold: f64,
    trigger_count: u32,
    x_hat: [f64; 2],
    p_cov: [[f64; 2]; 2],
    consecutive_violations: u32,
    isolated: bool,
}

impl KalmanObserver2 {
    /// Construct and verify full observability of a 2-state scalar-output Kalman observer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        channel_id: impl Into<String>,
        a: [[f64; 2]; 2],
        b: [f64; 2],
        c: [f64; 2],
        q_cov: [[f64; 2]; 2],
        r_var: f64,
        p0_cov: [[f64; 2]; 2],
        chi2_threshold: f64,
        trigger_count: u32,
    ) -> Result<Self, RuntimeControlError> {
        let channel_id = channel_id.into();
        if channel_id.trim().is_empty()
            || !r_var.is_finite()
            || r_var <= 0.0
            || !chi2_threshold.is_finite()
            || chi2_threshold <= 0.0
            || trigger_count == 0
        {
            return Err(RuntimeControlError::InvalidParameter(
                "invalid KalmanObserver2 noise or fault-gate parameters",
            ));
        }
        let a_flat = [a[0][0], a[0][1], a[1][0], a[1][1]];
        verify_observability_rank(&a_flat, &c, 2, 1, 1.0e-10)?;
        let q_sym_scale = q_cov[0][0].abs().max(q_cov[1][1].abs()).max(1.0);
        let p0_sym_scale = p0_cov[0][0].abs().max(p0_cov[1][1].abs()).max(1.0);
        let q_off = 0.5 * (q_cov[0][1] + q_cov[1][0]);
        let p0_off = 0.5 * (p0_cov[0][1] + p0_cov[1][0]);
        let q_psd = q_cov[0][0] >= 0.0
            && q_cov[1][1] >= 0.0
            && q_off.abs() <= det::sqrt(q_cov[0][0]) * det::sqrt(q_cov[1][1]) * (1.0 + 1.0e-12);
        let p0_spd = p0_cov[0][0] > 0.0
            && p0_cov[1][1] > 0.0
            && p0_off.abs() < det::sqrt(p0_cov[0][0]) * det::sqrt(p0_cov[1][1]);
        if b.iter().any(|v| !v.is_finite())
            || q_cov.iter().flatten().any(|v| !v.is_finite())
            || p0_cov.iter().flatten().any(|v| !v.is_finite())
            || (q_cov[0][1] - q_cov[1][0]).abs() > 1.0e-12 * q_sym_scale
            || (p0_cov[0][1] - p0_cov[1][0]).abs() > 1.0e-12 * p0_sym_scale
            || !q_psd
            || !p0_spd
        {
            return Err(RuntimeControlError::InvalidParameter(
                "invalid KalmanObserver2 B/Q/P0 matrices (Q must be symmetric PSD, P0 symmetric SPD)",
            ));
        }
        Ok(Self {
            channel_id,
            a,
            b,
            c,
            q_cov,
            r_var,
            chi2_threshold,
            trigger_count,
            x_hat: [0.0, 0.0],
            p_cov: p0_cov,
            consecutive_violations: 0,
            isolated: false,
        })
    }

    /// Predict & update from input `u` and scalar measurement `y_meas` at `timestamp`.
    /// On persistent chi-squared innovation breach, isolates the faulty sensor channel (freezing update
    /// to open-loop prediction so the corrupt sensor cannot poison `x_hat`) and returns
    /// [`RuntimeControlError::SensorFaultIsolated`].
    pub fn step(
        &mut self,
        u: f64,
        y_meas: f64,
        timestamp: SuperdenseTimestamp,
    ) -> Result<([f64; 2], f64), RuntimeControlError> {
        if !u.is_finite() || !y_meas.is_finite() {
            return Err(RuntimeControlError::InvalidParameter(
                "KalmanObserver2 input/measurement must be finite",
            ));
        }
        // 1. Time update (predict):
        let x_pred = [
            self.a[0][0] * self.x_hat[0] + self.a[0][1] * self.x_hat[1] + self.b[0] * u,
            self.a[1][0] * self.x_hat[0] + self.a[1][1] * self.x_hat[1] + self.b[1] * u,
        ];
        // P_pred = A P A^T + Q:
        let ap = [
            [
                self.a[0][0] * self.p_cov[0][0] + self.a[0][1] * self.p_cov[1][0],
                self.a[0][0] * self.p_cov[0][1] + self.a[0][1] * self.p_cov[1][1],
            ],
            [
                self.a[1][0] * self.p_cov[0][0] + self.a[1][1] * self.p_cov[1][0],
                self.a[1][0] * self.p_cov[0][1] + self.a[1][1] * self.p_cov[1][1],
            ],
        ];
        let p_pred = [
            [
                ap[0][0] * self.a[0][0] + ap[0][1] * self.a[0][1] + self.q_cov[0][0],
                ap[0][0] * self.a[1][0] + ap[0][1] * self.a[1][1] + self.q_cov[0][1],
            ],
            [
                ap[1][0] * self.a[0][0] + ap[1][1] * self.a[0][1] + self.q_cov[1][0],
                ap[1][0] * self.a[1][0] + ap[1][1] * self.a[1][1] + self.q_cov[1][1],
            ],
        ];

        // 2. Innovation & Mahalanobis NIS = nu^2 / S:
        let y_pred = self.c[0] * x_pred[0] + self.c[1] * x_pred[1];
        let nu = y_meas - y_pred;
        let pc = [
            p_pred[0][0] * self.c[0] + p_pred[0][1] * self.c[1],
            p_pred[1][0] * self.c[0] + p_pred[1][1] * self.c[1],
        ];
        let s_var = self.c[0] * pc[0] + self.c[1] * pc[1] + self.r_var;
        if !s_var.is_finite() || s_var <= 0.0 {
            return Err(RuntimeControlError::InvalidParameter(
                "Kalman innovation variance non-positive",
            ));
        }
        let nis = (nu * nu) / s_var;
        if !x_pred.iter().all(|v| v.is_finite())
            || !p_pred.iter().flatten().all(|v| v.is_finite())
            || !nis.is_finite()
        {
            return Err(RuntimeControlError::InvalidParameter(
                "KalmanObserver2 prediction or innovation statistic overflowed finite range",
            ));
        }
        if self.isolated {
            self.x_hat = x_pred;
            self.p_cov = p_pred;
            return Err(RuntimeControlError::SensorFaultIsolated(
                FaultIsolationReceipt {
                    channel_id: self.channel_id.clone(),
                    fault_kind: "innovation_chi2_exceeded",
                    timestamp,
                    statistic: nis,
                    threshold: self.chi2_threshold,
                    consecutive_violations: self.consecutive_violations,
                    isolated: true,
                },
            ));
        }
        if nis > self.chi2_threshold {
            self.consecutive_violations = self.consecutive_violations.saturating_add(1);
            // Innovation gating: hold open-loop prediction during debounce so corrupt
            // outlier/bias samples never poison `x_hat` or mask a persistent sensor fault!
            self.x_hat = x_pred;
            self.p_cov = p_pred;
            if self.consecutive_violations >= self.trigger_count {
                self.isolated = true;
                return Err(RuntimeControlError::SensorFaultIsolated(
                    FaultIsolationReceipt {
                        channel_id: self.channel_id.clone(),
                        fault_kind: "innovation_chi2_exceeded",
                        timestamp,
                        statistic: nis,
                        threshold: self.chi2_threshold,
                        consecutive_violations: self.consecutive_violations,
                        isolated: true,
                    },
                ));
            }
            return Ok((self.x_hat, nis));
        } else {
            self.consecutive_violations = 0;
        }

        // 3. Measurement update using Joseph form P = (I - K C) P_pred (I - K C)^T + K R K^T:
        let k_gain = [pc[0] / s_var, pc[1] / s_var];
        self.x_hat = [x_pred[0] + k_gain[0] * nu, x_pred[1] + k_gain[1] * nu];
        let ikc = [
            [1.0 - k_gain[0] * self.c[0], -k_gain[0] * self.c[1]],
            [-k_gain[1] * self.c[0], 1.0 - k_gain[1] * self.c[1]],
        ];
        let tmp = [
            [
                ikc[0][0] * p_pred[0][0] + ikc[0][1] * p_pred[1][0],
                ikc[0][0] * p_pred[0][1] + ikc[0][1] * p_pred[1][1],
            ],
            [
                ikc[1][0] * p_pred[0][0] + ikc[1][1] * p_pred[1][0],
                ikc[1][0] * p_pred[0][1] + ikc[1][1] * p_pred[1][1],
            ],
        ];
        let p_new = [
            [
                tmp[0][0] * ikc[0][0] + tmp[0][1] * ikc[0][1] + k_gain[0] * self.r_var * k_gain[0],
                tmp[0][0] * ikc[1][0] + tmp[0][1] * ikc[1][1] + k_gain[0] * self.r_var * k_gain[1],
            ],
            [
                tmp[1][0] * ikc[0][0] + tmp[1][1] * ikc[0][1] + k_gain[1] * self.r_var * k_gain[0],
                tmp[1][0] * ikc[1][0] + tmp[1][1] * ikc[1][1] + k_gain[1] * self.r_var * k_gain[1],
            ],
        ];
        // Symmetrize tiny roundoff while keeping exact Joseph PSD property:
        let off = 0.5 * (p_new[0][1] + p_new[1][0]);
        self.p_cov = [[p_new[0][0], off], [off, p_new[1][1]]];
        Ok((self.x_hat, nis))
    }

    /// Current state estimate `[x0, x1]`.
    #[must_use]
    pub const fn state_estimate(&self) -> [f64; 2] {
        self.x_hat
    }

    /// Current covariance matrix `P`.
    #[must_use]
    pub const fn covariance(&self) -> [[f64; 2]; 2] {
        self.p_cov
    }

    /// Whether the sensor channel is currently isolated.
    #[must_use]
    pub const fn is_isolated(&self) -> bool {
        self.isolated
    }

    /// Explicitly clear a latched sensor isolation state after external fault recovery.
    pub fn clear_isolation(&mut self) {
        self.isolated = false;
        self.consecutive_violations = 0;
    }
}

// ---------------------------------------------------------------------------
// 5. PO-23 Stability Honesty: LTI Margins vs Saturated Reachability & Floquet
// ---------------------------------------------------------------------------

/// Explicit PO-23 scope declaration preventing local LTI margins from masquerading
/// as saturated, delayed, quantized, or periodic/hybrid stability certificates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StabilityClaimScope {
    /// Local linearized LTI stability around the nominal operating point.
    pub certifies_local_lti: bool,
    /// Explicitly FALSE for local LTI receipts; true ONLY after nonlinear reachability/RoA audit.
    pub certifies_saturated_loop: bool,
    /// Explicitly FALSE unless explicit transport delay was modeled in the audit.
    pub certifies_delayed_loop: bool,
    /// Explicitly FALSE unless explicit quantization was modeled in the audit.
    pub certifies_quantized_loop: bool,
    /// Explicitly FALSE unless Poincare/Floquet multipliers were audited.
    pub certifies_periodic_hybrid_loop: bool,
}

impl StabilityClaimScope {
    /// Honest scope for local LTI analysis (explicitly disclaims saturation/delay/quantization/hybrid).
    #[must_use]
    pub const fn local_lti_only() -> Self {
        Self {
            certifies_local_lti: true,
            certifies_saturated_loop: false,
            certifies_delayed_loop: false,
            certifies_quantized_loop: false,
            certifies_periodic_hybrid_loop: false,
        }
    }
}

/// Local discrete-time LTI stability analysis receipt for a 2x2 closed-loop matrix `A_cl`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LtiStabilityReceipt {
    /// Exact spectral radius `max(|lambda_1|, |lambda_2|)` of `A_cl`.
    pub spectral_radius: f64,
    /// Discrete Schur stability (`spectral_radius < 1.0`).
    pub schur_stable: bool,
    /// Stability margin `1.0 - spectral_radius` (`> 0` iff strictly Schur stable).
    pub radial_margin: f64,
    /// Explicit PO-23 scope (always `local_lti_only()`).
    pub scope: StabilityClaimScope,
}

/// Exact overflow/underflow-safe spectral radius of a real 2x2 matrix.
#[must_use]
pub fn spectral_radius_2x2(m: [[f64; 2]; 2]) -> f64 {
    let scale = m[0][0]
        .abs()
        .max(m[0][1].abs())
        .max(m[1][0].abs())
        .max(m[1][1].abs());
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let inv = 1.0 / scale;
    let a = m[0][0] * inv;
    let b = m[0][1] * inv;
    let c = m[1][0] * inv;
    let d = m[1][1] * inv;
    let tr = a + d;
    let det_m = a * d - b * c;
    let disc = tr * tr - 4.0 * det_m;
    let rho_scaled = if disc >= 0.0 {
        let s = det::sqrt(disc);
        let l1 = 0.5 * (tr + s);
        let l2 = 0.5 * (tr - s);
        l1.abs().max(l2.abs())
    } else {
        det::sqrt(det_m.max(0.0))
    };
    scale * rho_scaled
}

/// Analyze local discrete-time LTI stability for `x_{k+1} = (A - B K) x_k` with explicit PO-23 no-claim scope.
pub fn analyze_lti_discrete_2x2(
    a: [[f64; 2]; 2],
    b: [f64; 2],
    k_gain: [f64; 2],
) -> Result<LtiStabilityReceipt, RuntimeControlError> {
    if a.iter().flatten().any(|v| !v.is_finite())
        || b.iter().any(|v| !v.is_finite())
        || k_gain.iter().any(|v| !v.is_finite())
    {
        return Err(RuntimeControlError::InvalidParameter(
            "LTI matrices must be finite",
        ));
    }
    let a_cl = [
        [a[0][0] - b[0] * k_gain[0], a[0][1] - b[0] * k_gain[1]],
        [a[1][0] - b[1] * k_gain[0], a[1][1] - b[1] * k_gain[1]],
    ];
    let rho = spectral_radius_2x2(a_cl);
    if !rho.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "spectral radius overflowed finite range",
        ));
    }
    Ok(LtiStabilityReceipt {
        spectral_radius: rho,
        schur_stable: rho < 1.0,
        radial_margin: 1.0 - rho,
        scope: StabilityClaimScope::local_lti_only(),
    })
}

/// Nonlinear saturated/delayed/quantized closed-loop reachability specification for `x_{k+1} = A x_k + B sat(u_{k-d})`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaturatedLoopAuditSpec {
    /// Open-loop discrete state matrix `A`.
    pub a: [[f64; 2]; 2],
    /// Input matrix `B`.
    pub b: [f64; 2],
    /// State-feedback gain `K` (`u = -K x`).
    pub k_gain: [f64; 2],
    /// Symmetric actuator saturation limit `u_max > 0` (`u in [-u_max, +u_max]`).
    pub u_max: f64,
    /// Discrete transport delay in steps (`0..=8`).
    pub delay_steps: usize,
    /// Optional uniform command quantizer LSB (`None` for unquantized).
    pub quantizer_lsb: Option<f64>,
    /// Claimed operating-box radius `||x_0||_inf <= operating_radius` to audit.
    pub operating_radius: f64,
    /// Escape radius beyond which a trajectory is classified as divergent (`> sqrt(2) * operating_radius`
    /// so every corner of the `||x_0||_inf <= operating_radius` box starts strictly inside the escape ball).
    pub escape_radius: f64,
    /// Settling tolerance at the end of horizon (`||x_N||_2 <= settling_radius`).
    pub settling_radius: f64,
    /// Horizon length (`1..=MAX_AUDIT_STEPS`).
    pub horizon_steps: usize,
}

/// Verdict emitted by [`audit_saturated_closed_loop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaturatedStabilityVerdict {
    /// Both local LTI and all tested initial states in the declared operating box converged cleanly.
    VerifiedInOperatingBox,
    /// PO-23 HONESTY CATCH: local LTI margins PASS (`rho < 1`), YET actuator saturation / delay /
    /// quantization caused divergence or non-convergence inside the claimed operating box!
    LtiPassesButSaturatedUnstable,
    /// Local LTI loop is already unstable (`rho >= 1`).
    LocallyUnstable,
}

/// Detailed nonlinear reachability / RoA audit receipt for a saturated, delayed, quantized loop.
#[derive(Debug, Clone, PartialEq)]
pub struct SaturatedLoopAuditReceipt {
    /// Local LTI stability receipt (always explicitly scoped to local LTI only).
    pub lti: LtiStabilityReceipt,
    /// Combined PO-23 verdict.
    pub verdict: SaturatedStabilityVerdict,
    /// Conservative empirical safe RoA lower bound discovered along boundary rays.
    pub safe_roa_radius_lower_bound: f64,
    /// Peak state norm observed across all tested operating-box initial conditions.
    pub max_observed_state_norm: f64,
    /// First initial state that failed to settle or escaped (if any).
    pub first_failing_initial_state: Option<[f64; 2]>,
    /// First step at which escape occurred (if any).
    pub first_divergence_step: Option<usize>,
    /// Resulting honestly earned claim scope.
    pub earned_scope: StabilityClaimScope,
}

fn simulate_saturated_trajectory(
    spec: &SaturatedLoopAuditSpec,
    x0: [f64; 2],
) -> (bool, f64, Option<usize>) {
    let mut x = x0;
    let mut delay_buf = vec![0.0_f64; spec.delay_steps + 1];
    let mut head = 0usize;
    let mut max_norm = det::sqrt(x[0] * x[0] + x[1] * x[1]);
    for step in 0..spec.horizon_steps {
        let mut u_cmd = -(spec.k_gain[0] * x[0] + spec.k_gain[1] * x[1]);
        if let Some(lsb) = spec.quantizer_lsb {
            u_cmd = (u_cmd / lsb).round_ties_even() * lsb;
        }
        let u_sat = u_cmd.clamp(-spec.u_max, spec.u_max);
        let u_applied = if spec.delay_steps == 0 {
            u_sat
        } else {
            delay_buf[head] = u_sat;
            let delayed_idx = (head + 1) % delay_buf.len();
            head = delayed_idx;
            delay_buf[delayed_idx]
        };
        let x_next = [
            spec.a[0][0] * x[0] + spec.a[0][1] * x[1] + spec.b[0] * u_applied,
            spec.a[1][0] * x[0] + spec.a[1][1] * x[1] + spec.b[1] * u_applied,
        ];
        x = x_next;
        let norm = det::sqrt(x[0] * x[0] + x[1] * x[1]);
        if !norm.is_finite() || norm > spec.escape_radius {
            return (false, norm, Some(step + 1));
        }
        max_norm = max_norm.max(norm);
    }
    let final_norm = det::sqrt(x[0] * x[0] + x[1] * x[1]);
    (final_norm <= spec.settling_radius, max_norm, None)
}

/// Audit nonlinear closed-loop stability under actuator saturation, transport delay, and quantization,
/// catching any operating box where local LTI margins pass yet nonlinear trajectories escape (PO-23).
pub fn audit_saturated_closed_loop(
    spec: &SaturatedLoopAuditSpec,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SaturatedLoopAuditReceipt, RuntimeControlError> {
    if cancelled() {
        return Err(RuntimeControlError::Cancelled);
    }
    if !spec.u_max.is_finite()
        || spec.u_max <= 0.0
        || spec.delay_steps > 8
        || !spec.operating_radius.is_finite()
        || spec.operating_radius <= 0.0
        || !spec.escape_radius.is_finite()
        || spec.escape_radius <= det::sqrt(2.0) * spec.operating_radius
        || !spec.settling_radius.is_finite()
        || spec.settling_radius <= 0.0
        || spec.horizon_steps == 0
        || spec.horizon_steps > MAX_AUDIT_STEPS
    {
        return Err(RuntimeControlError::InvalidParameter(
            "invalid SaturatedLoopAuditSpec",
        ));
    }
    if let Some(lsb) = spec.quantizer_lsb
        && (!lsb.is_finite() || lsb <= 0.0)
    {
        return Err(RuntimeControlError::InvalidParameter(
            "quantizer_lsb must be finite positive",
        ));
    }
    let lti = analyze_lti_discrete_2x2(spec.a, spec.b, spec.k_gain)?;

    // Test deterministic 16-ray boundary + 5x5 interior grid over [-R, R]^2:
    let mut test_points: Vec<[f64; 2]> = Vec::with_capacity(41);
    let r = spec.operating_radius;
    for k in 0..16 {
        let ang = core::f64::consts::TAU * (k as f64) / 16.0;
        test_points.push([r * det::cos(ang), r * det::sin(ang)]);
    }
    for ix in -2..=2 {
        for iy in -2..=2 {
            if ix == 0 && iy == 0 {
                continue;
            }
            test_points.push([0.5 * (ix as f64) * r, 0.5 * (iy as f64) * r]);
        }
    }

    let mut max_norm = 0.0_f64;
    let mut first_fail: Option<[f64; 2]> = None;
    let mut first_div_step: Option<usize> = None;
    let mut min_failing_radius = spec.operating_radius;
    for pt in &test_points {
        if cancelled() {
            return Err(RuntimeControlError::Cancelled);
        }
        let (ok, peak, div_step) = simulate_saturated_trajectory(spec, *pt);
        if peak.is_finite() {
            max_norm = max_norm.max(peak);
        }
        if !ok {
            let pt_rad = det::sqrt(pt[0] * pt[0] + pt[1] * pt[1]);
            min_failing_radius = min_failing_radius.min(pt_rad);
            if first_fail.is_none() {
                first_fail = Some(*pt);
                first_div_step = div_step;
            }
        }
    }

    // Bisect conservative empirical safe RoA radius across 8 cardinal/diagonal directions
    // (capped by the smallest radius of any failing grid/boundary test point so the
    // reported safe lower bound never exceeds an observed failing initial condition):
    let dirs: [[f64; 2]; 8] = [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [det::sqrt(0.5), det::sqrt(0.5)],
        [-det::sqrt(0.5), det::sqrt(0.5)],
        [det::sqrt(0.5), -det::sqrt(0.5)],
        [-det::sqrt(0.5), -det::sqrt(0.5)],
    ];
    let mut safe_roa = min_failing_radius;
    for d in &dirs {
        if cancelled() {
            return Err(RuntimeControlError::Cancelled);
        }
        let mut lo = 0.0_f64;
        let mut hi = spec.operating_radius;
        if simulate_saturated_trajectory(spec, [hi * d[0], hi * d[1]]).0 {
            continue;
        }
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if simulate_saturated_trajectory(spec, [mid * d[0], mid * d[1]]).0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        safe_roa = safe_roa.min(lo);
    }

    let (verdict, earned_scope) = if !lti.schur_stable {
        (
            SaturatedStabilityVerdict::LocallyUnstable,
            StabilityClaimScope {
                certifies_local_lti: false,
                certifies_saturated_loop: false,
                certifies_delayed_loop: false,
                certifies_quantized_loop: false,
                certifies_periodic_hybrid_loop: false,
            },
        )
    } else if first_fail.is_some() {
        (
            SaturatedStabilityVerdict::LtiPassesButSaturatedUnstable,
            StabilityClaimScope::local_lti_only(),
        )
    } else {
        (
            SaturatedStabilityVerdict::VerifiedInOperatingBox,
            StabilityClaimScope {
                certifies_local_lti: true,
                certifies_saturated_loop: true,
                certifies_delayed_loop: spec.delay_steps > 0,
                certifies_quantized_loop: spec.quantizer_lsb.is_some(),
                certifies_periodic_hybrid_loop: false,
            },
        )
    };

    Ok(SaturatedLoopAuditReceipt {
        lti,
        verdict,
        safe_roa_radius_lower_bound: safe_roa,
        max_observed_state_norm: max_norm,
        first_failing_initial_state: first_fail,
        first_divergence_step: first_div_step,
        earned_scope,
    })
}

/// Strictly enforce PO-23 stability certification: refuses with [`RuntimeControlError::StabilityRefused`]
/// whenever nonlinear saturation/delay/quantization invalidates a passing local LTI verdict.
pub fn certify_saturated_closed_loop(
    spec: &SaturatedLoopAuditSpec,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SaturatedLoopAuditReceipt, RuntimeControlError> {
    let rcpt = audit_saturated_closed_loop(spec, cancelled)?;
    match rcpt.verdict {
        SaturatedStabilityVerdict::VerifiedInOperatingBox => Ok(rcpt),
        SaturatedStabilityVerdict::LtiPassesButSaturatedUnstable => {
            Err(RuntimeControlError::StabilityRefused {
                reason: "lti_margins_pass_but_saturated_loop_unstable_in_operating_box",
                spectral_metric: rcpt.lti.spectral_radius,
                divergence_step: rcpt.first_divergence_step,
            })
        }
        SaturatedStabilityVerdict::LocallyUnstable => Err(RuntimeControlError::StabilityRefused {
            reason: "local_lti_loop_schur_unstable",
            spectral_metric: rcpt.lti.spectral_radius,
            divergence_step: rcpt.first_divergence_step,
        }),
    }
}

/// Poincare return-map / Floquet multiplier receipt for a periodic discrete/hybrid orbit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoincareFloquetReceipt {
    /// Fixed-point closure residual `||P(x*) - x*||_2`.
    pub fixed_point_residual: f64,
    /// Estimated 2x2 Poincare return-map Jacobian `DP(x*)`.
    pub monodromy_jacobian: [[f64; 2]; 2],
    /// Maximum Floquet multiplier modulus `max |mu_i|`.
    pub max_floquet_modulus: f64,
    /// True iff `max_floquet_modulus < 1.0`.
    pub orbit_stable: bool,
    /// Earned scope (`certifies_periodic_hybrid_loop = orbit_stable`).
    pub scope: StabilityClaimScope,
}

/// Audit periodic-orbit Floquet multipliers of a 2-D Poincare return map `poincare_map(x)`
/// around candidate fixed point `x_star` using centered finite-difference monodromy estimation.
pub fn audit_poincare_floquet_2d<F>(
    mut poincare_map: F,
    x_star: [f64; 2],
    fd_eps: f64,
    fixed_point_tol: f64,
) -> Result<PoincareFloquetReceipt, RuntimeControlError>
where
    F: FnMut([f64; 2]) -> Result<[f64; 2], RuntimeControlError>,
{
    if x_star.iter().any(|v| !v.is_finite())
        || !fd_eps.is_finite()
        || fd_eps <= 0.0
        || !fixed_point_tol.is_finite()
        || fixed_point_tol < 0.0
    {
        return Err(RuntimeControlError::InvalidParameter(
            "invalid Poincare Floquet audit parameters",
        ));
    }
    let px = poincare_map(x_star)?;
    let dx0 = px[0] - x_star[0];
    let dx1 = px[1] - x_star[1];
    let fp_res = det::sqrt(dx0 * dx0 + dx1 * dx1);
    if !fp_res.is_finite() || fp_res > fixed_point_tol {
        return Err(RuntimeControlError::StabilityRefused {
            reason: "candidate_is_not_a_poincare_fixed_point",
            spectral_metric: fp_res,
            divergence_step: None,
        });
    }
    let px_p0 = poincare_map([x_star[0] + fd_eps, x_star[1]])?;
    let px_m0 = poincare_map([x_star[0] - fd_eps, x_star[1]])?;
    let px_p1 = poincare_map([x_star[0], x_star[1] + fd_eps])?;
    let px_m1 = poincare_map([x_star[0], x_star[1] - fd_eps])?;
    let inv_2eps = 0.5 / fd_eps;
    let jac = [
        [
            (px_p0[0] - px_m0[0]) * inv_2eps,
            (px_p1[0] - px_m1[0]) * inv_2eps,
        ],
        [
            (px_p0[1] - px_m0[1]) * inv_2eps,
            (px_p1[1] - px_m1[1]) * inv_2eps,
        ],
    ];
    let mu_max = spectral_radius_2x2(jac);
    if !mu_max.is_finite() {
        return Err(RuntimeControlError::InvalidParameter(
            "Floquet multiplier overflowed finite range",
        ));
    }
    let orbit_stable = mu_max < 1.0;
    Ok(PoincareFloquetReceipt {
        fixed_point_residual: fp_res,
        monodromy_jacobian: jac,
        max_floquet_modulus: mu_max,
        orbit_stable,
        scope: StabilityClaimScope {
            certifies_local_lti: false,
            certifies_saturated_loop: false,
            certifies_delayed_loop: false,
            certifies_quantized_loop: false,
            certifies_periodic_hybrid_loop: orbit_stable,
        },
    })
}
