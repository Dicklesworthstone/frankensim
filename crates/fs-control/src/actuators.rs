#![forbid(unsafe_code)]
//! Composable, zero-allocation general actuator family (`ActivationDyn` ×
//! `ForceLaw`) with exact analytical derivatives (`PortTangent`), optional
//! [`HistoryBuffer`] transport delay, rotational setpoint wrapping, and
//! `act_early` look-ahead evaluation.
//!
//! Keeps `fs-control` completely lean (depends only on `fs-math`, plus optional
//! `fs-exec` / `fs-ports` under the `component` feature). Articulated-tree
//! transmission Jacobians and `reflected_mass` live in
//! `fs_mbd::articulated::transmission`.
//!
//! With `#[cfg(feature = "component")]`, [`GeneralActuatorComponent`] exposes
//! any [`ActuatorSpec`] on the frozen `Component` v1 contract with
//! [`PortTangent`], [`StateIdentityCharterV2`], durable word codec, and
//! allocation-free warm proposals.

/// Millard et al. (2013) muscle activation and fiber force curves.
pub mod muscle;

/// Ergonomic SI-typed presets (`motor`, `position`, `velocity`, `int_velocity`,
/// `damper`, `cylinder`, `muscle`, `adhesion`, `pid`, `so3_orientation`).
pub mod presets;

use core::f64::consts::{LN_2, PI, TAU};

use fs_math::dd::Dd;
use fs_math::det;

use crate::ControlError;
use crate::actuators::muscle::{MuscleDynParams, MuscleForceParams};
use crate::history::{
    HistoryBuffer, HistoryChannelSpec, HistoryInterp, HistoryPosition, same_instant,
};

#[cfg(feature = "component")]
use core::num::NonZeroUsize;
#[cfg(feature = "component")]
use fs_exec::Cx;
#[cfg(feature = "component")]
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
#[cfg(feature = "component")]
use fs_ports::StableId;
#[cfg(feature = "component")]
use fs_ports::component::{Class, Component, PortSpec, PortTangent, Proposal, Receipt};

/// Maximum control input dimension (`4` for `SO(3)` quaternion setpoint).
pub const MAX_CTRL_DIM: usize = 4;

/// Maximum force/length/velocity output dimension (`3` for `SO(3)` geodesic servo).
pub const MAX_OUT_DIM: usize = 3;

/// Maximum internal activation slot count (`3` for `SO(3)` integrator, `2` for PID).
pub const MAX_ACT_DIM: usize = 3;

/// Threshold for switching `FilterExact` between `-expm1(-r)` and `1 - exp(-r)`.
const EXACT_FILTER_SPLIT: f64 = 0.5 * LN_2;

/// Minimum admissible quaternion norm squared for `So3InputChart::Quaternion`.
const MIN_QUAT_NORM_SQ: f64 = 1.0e-24;

/// Small-angle squared threshold for `SO(3)` Taylor series (`exp`, `J_r`, `J_r^{-1}`).
const SO3_SMALL_ANGLE_SQ: f64 = 1.0e-8;

/// Representative of rotational `setpoint` nearest to `reference` modulo `period`
/// (`wrapSetpoint`, `engine_forward.c:346-349`).
///
/// The returned value satisfies `|out - reference| <= 0.5 * period` for finite
/// `period > 0`.
#[must_use]
pub fn wrap_setpoint(setpoint: f64, reference: f64, period: f64) -> f64 {
    let err = setpoint - reference;
    setpoint - period * (err / period).round()
}

/// Shortest signed angular error modulo `period` in `[-0.5 * period, 0.5 * period]`.
#[must_use]
pub fn wrap_error(error: f64, period: f64) -> f64 {
    error - period * (error / period).round()
}

/// Re-anchor an `SO(3)` exponential-map rotation vector to the canonical ball
/// `||out|| <= pi` representing the same rotation (`exp(out) == exp(v)`).
///
/// Mirrors MuJoCo `mj_advance` (`engine_forward.c:1519-1527`): whenever
/// `angle = ||v|| > pi`, scales `v` by `(angle - 2*pi*round(angle/(2*pi))) / angle`.
#[must_use]
pub fn reanchor_so3_expmap(v: [f64; 3]) -> [f64; 3] {
    let angle = det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if angle > PI {
        let scale = (angle - TAU * (angle / TAU).round()) / angle;
        if scale == 0.0 {
            [0.0, 0.0, 0.0]
        } else {
            [v[0] * scale, v[1] * scale, v[2] * scale]
        }
    } else {
        v
    }
}

/// Compute derivative gain `kv = 2 * dampratio * sqrt(kp * reflected_mass)` for
/// a dimensionless damping ratio `dampratio >= 0` (`zeta`).
pub fn dampratio_to_kv(kp: f64, dampratio: f64, reflected_mass: f64) -> Result<f64, ControlError> {
    if !(kp.is_finite() && kp >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "kp must be finite and nonnegative",
        });
    }
    if !(dampratio.is_finite() && dampratio >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "dampratio must be finite and nonnegative",
        });
    }
    if !(reflected_mass.is_finite() && reflected_mass >= 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "reflected_mass must be finite and nonnegative",
        });
    }
    let prod = kp * reflected_mass;
    let kv = 2.0 * dampratio * det::sqrt(prod);
    if !kv.is_finite() {
        return Err(ControlError::NumericalRange {
            what: "dampratio derivative gain kv",
        });
    }
    Ok(kv)
}

/// Internal activation dynamics law (orthogonal to [`ForceLaw`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActivationDyn {
    /// Stateless actuator (`act_dim = 0`).
    None,
    /// Pure integrator `da/dt = u`, optionally clamped to `act_range`.
    /// Uses `1` slot for scalar laws and `3` slots for `SO(3)` expmap servos.
    Integrator {
        /// Optional inclusive `[min, max]` activation clamp.
        act_range: Option<[f64; 2]>,
    },
    /// First-order forward-Euler filter `a_{k+1} = a_k + dt * (u - a_k) / tau`.
    Filter {
        /// Strictly positive finite filter time constant `[s]`.
        time_const_s: f64,
        /// Optional inclusive `[min, max]` activation clamp.
        act_range: Option<[f64; 2]>,
    },
    /// First-order exact exponential filter using `fs_math::det::exp` (and
    /// `det::expm1` for small `dt / tau` to prevent cancellation).
    /// Unconditionally stable for arbitrary `dt >> time_const_s`.
    FilterExact {
        /// Strictly positive finite filter time constant `[s]`.
        time_const_s: f64,
        /// Optional inclusive `[min, max]` activation clamp.
        act_range: Option<[f64; 2]>,
    },
    /// Millard et al. (2013) asymmetric muscle activation dynamics with optional
    /// quintic-sigmoid smoothing width.
    Muscle(MuscleDynParams),
    /// PID internal controller states in canonical slot order `[slew?, integral?]`.
    Pid {
        /// Nonnegative integral gain (must match [`GainLaw::Pid::ki`]).
        ki: f64,
        /// Optional positive symmetric anti-windup clamp `|z| <= integral_max`.
        integral_max: Option<f64>,
        /// Optional positive setpoint slew-rate limit `[unit/s]`.
        slew_rate_max: Option<f64>,
    },
}

impl ActivationDyn {
    /// Validate dynamics parameter domains.
    pub fn validate(&self) -> Result<(), ControlError> {
        match *self {
            Self::None => Ok(()),
            Self::Integrator { act_range } => validate_opt_range("act_range", act_range),
            Self::Filter {
                time_const_s,
                act_range,
            }
            | Self::FilterExact {
                time_const_s,
                act_range,
            } => {
                if !(time_const_s.is_finite() && time_const_s > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "filter time_const_s must be finite and strictly positive",
                    });
                }
                validate_opt_range("act_range", act_range)
            }
            Self::Muscle(p) => p.validate(),
            Self::Pid {
                ki,
                integral_max,
                slew_rate_max,
            } => {
                if !(ki.is_finite() && ki >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "pid activation ki must be finite and nonnegative",
                    });
                }
                if let Some(imax) = integral_max {
                    if !(imax.is_finite() && imax > 0.0) {
                        return Err(ControlError::InvalidParameter {
                            what: "pid integral_max must be finite and strictly positive",
                        });
                    }
                }
                if let Some(smax) = slew_rate_max {
                    if !(smax.is_finite() && smax > 0.0) {
                        return Err(ControlError::InvalidParameter {
                            what: "pid slew_rate_max must be finite and strictly positive",
                        });
                    }
                }
                Ok(())
            }
        }
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        match *self {
            Self::None => words.push(0),
            Self::Integrator { act_range } => {
                words.push(1);
                push_opt_range(act_range, words);
            }
            Self::Filter {
                time_const_s,
                act_range,
            } => {
                words.push(2);
                words.push(time_const_s.to_bits());
                push_opt_range(act_range, words);
            }
            Self::FilterExact {
                time_const_s,
                act_range,
            } => {
                words.push(3);
                words.push(time_const_s.to_bits());
                push_opt_range(act_range, words);
            }
            Self::Muscle(p) => {
                words.push(4);
                p.identity_words(words);
            }
            Self::Pid {
                ki,
                integral_max,
                slew_rate_max,
            } => {
                words.push(5);
                words.push(ki.to_bits());
                push_opt_f64(integral_max, words);
                push_opt_f64(slew_rate_max, words);
            }
        }
    }
}

/// Control input layout for [`GainLaw::Pid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PidInputSpec {
    /// 1 control input: `[q_ref]` (`v_ref = 0`, `ff = 0`).
    Pos,
    /// 2 control inputs: `[q_ref, v_ref]` (`ff = 0`).
    PosVel,
    /// 3 control inputs: `[q_ref, v_ref, feedforward]`.
    PosVelFf,
}

impl PidInputSpec {
    /// Number of scalar control channels.
    #[must_use]
    pub const fn ctrl_dim(self) -> usize {
        match self {
            Self::Pos => 1,
            Self::PosVel => 2,
            Self::PosVelFf => 3,
        }
    }

    #[must_use]
    const fn code(self) -> u64 {
        match self {
            Self::Pos => 0,
            Self::PosVel => 1,
            Self::PosVelFf => 2,
        }
    }
}

/// Target orientation parameterization for [`GainLaw::So3Geodesic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum So3InputChart {
    /// 3-vector exponential map rotation target `[rad]`.
    ExpMap,
    /// 4-element quaternion target `[w, x, y, z]` (normalized on evaluation; zero refused).
    Quaternion,
}

impl So3InputChart {
    /// Number of scalar control channels.
    #[must_use]
    pub const fn ctrl_dim(self) -> usize {
        match self {
            Self::ExpMap => 3,
            Self::Quaternion => 4,
        }
    }

    #[must_use]
    const fn code(self) -> u64 {
        match self {
            Self::ExpMap => 0,
            Self::Quaternion => 1,
        }
    }
}

/// Actuator gain law (`force = gain * input + bias`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GainLaw {
    /// Constant scalar gain `g`.
    Fixed(f64),
    /// Affine scalar gain `constant + kp * length + kv * velocity`.
    Affine {
        /// Constant term.
        constant: f64,
        /// Length-proportional gain term.
        kp: f64,
        /// Velocity-proportional gain term (e.g. `-kv` for `Damper`).
        kv: f64,
    },
    /// Millard active fiber force gain `-F0 * FL(L) * FV(V)`.
    Muscle(MuscleForceParams),
    /// MIMO PID servo law `kp * (q_ref - length) + kv * (v_ref - velocity) + ff + ki * z`.
    Pid {
        /// Proportional stiffness gain.
        kp: f64,
        /// Derivative damping gain.
        kv: f64,
        /// Integral gain (paired with [`ActivationDyn::Pid`] when `> 0`).
        ki: f64,
        /// Control vector layout (`[pos]`, `[pos, vel]`, or `[pos, vel, ff]`).
        input_spec: PidInputSpec,
    },
    /// 3-output geodesic `SO(3)` orientation servo:
    /// `force = kp * log(q_cur^{-1} * q_tgt) + constant_bias - kv * velocity`.
    So3Geodesic {
        /// Geodesic rotational stiffness `[N*m/rad]`.
        kp: f64,
        /// Body-frame angular damping `[N*m*s/rad]`.
        kv: f64,
        /// Optional constant torque bias `[N*m]`.
        constant_bias: [f64; 3],
        /// Target chart (`ExpMap` 3D or `Quaternion` 4D).
        input_chart: So3InputChart,
    },
}

/// Additive bias law (`force = gain * input + bias`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BiasLaw {
    /// Zero bias.
    None,
    /// Affine scalar bias `constant + kp * length + kv * velocity`.
    Affine {
        /// Constant offset term.
        constant: f64,
        /// Length coefficient (e.g. `-kp` for `Position`).
        kp: f64,
        /// Velocity coefficient (e.g. `-kv` for `Position` / `Velocity`).
        kv: f64,
    },
    /// Millard passive parallel elastic fiber bias `-F0 * FP(L)`.
    Muscle(MuscleForceParams),
}

/// Combined gain and bias constitutive force law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForceLaw {
    /// Gain factor applied to `ctrl` (or `act` when stateful).
    pub gain: GainLaw,
    /// Additive bias term.
    pub bias: BiasLaw,
}

impl ForceLaw {
    /// Validate finiteness and parameter compatibility.
    pub fn validate(&self) -> Result<(), ControlError> {
        match self.gain {
            GainLaw::Fixed(g) => check_finite_param("gain.fixed", g)?,
            GainLaw::Affine { constant, kp, kv } => {
                check_finite_param("gain.affine.constant", constant)?;
                check_finite_param("gain.affine.kp", kp)?;
                check_finite_param("gain.affine.kv", kv)?;
            }
            GainLaw::Muscle(p) => p.validate()?,
            GainLaw::Pid { kp, kv, ki, .. } => {
                check_finite_param("gain.pid.kp", kp)?;
                check_finite_param("gain.pid.kv", kv)?;
                if !(ki.is_finite() && ki >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "gain.pid.ki must be finite and nonnegative",
                    });
                }
            }
            GainLaw::So3Geodesic {
                kp,
                kv,
                constant_bias,
                ..
            } => {
                check_finite_param("gain.so3.kp", kp)?;
                check_finite_param("gain.so3.kv", kv)?;
                for b in constant_bias {
                    check_finite_param("gain.so3.constant_bias", b)?;
                }
                if !matches!(self.bias, BiasLaw::None) {
                    return Err(ControlError::InvalidParameter {
                        what: "So3Geodesic gain requires BiasLaw::None (use constant_bias field)",
                    });
                }
            }
        }
        match self.bias {
            BiasLaw::None => Ok(()),
            BiasLaw::Affine { constant, kp, kv } => {
                check_finite_param("bias.affine.constant", constant)?;
                check_finite_param("bias.affine.kp", kp)?;
                check_finite_param("bias.affine.kv", kv)?;
                Ok(())
            }
            BiasLaw::Muscle(p) => p.validate(),
        }
    }

    /// Control input width (`ctrl_dim`).
    #[must_use]
    pub const fn ctrl_dim(&self) -> usize {
        match self.gain {
            GainLaw::Fixed(_) | GainLaw::Affine { .. } | GainLaw::Muscle(_) => 1,
            GainLaw::Pid { input_spec, .. } => input_spec.ctrl_dim(),
            GainLaw::So3Geodesic { input_chart, .. } => input_chart.ctrl_dim(),
        }
    }

    /// Force/length/velocity output width (`out_dim`).
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        match self.gain {
            GainLaw::So3Geodesic { .. } => 3,
            GainLaw::Fixed(_)
            | GainLaw::Affine { .. }
            | GainLaw::Muscle(_)
            | GainLaw::Pid { .. } => 1,
        }
    }

    /// Whether this law is a scalar position servo (`Fixed(kp)` + `Affine(kp: -kp)`),
    /// enabling rotational setpoint wrapping in the force stage.
    #[must_use]
    fn is_scalar_position_servo(&self) -> bool {
        match (self.gain, self.bias) {
            (GainLaw::Fixed(kp), BiasLaw::Affine { kp: b_kp, .. }) => kp == -b_kp && kp != 0.0,
            _ => false,
        }
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        match self.gain {
            GainLaw::Fixed(g) => {
                words.push(0);
                words.push(g.to_bits());
            }
            GainLaw::Affine { constant, kp, kv } => {
                words.push(1);
                words.extend([constant, kp, kv].map(f64::to_bits));
            }
            GainLaw::Muscle(p) => {
                words.push(2);
                p.identity_words(words);
            }
            GainLaw::Pid {
                kp,
                kv,
                ki,
                input_spec,
            } => {
                words.push(3);
                words.extend([kp, kv, ki].map(f64::to_bits));
                words.push(input_spec.code());
            }
            GainLaw::So3Geodesic {
                kp,
                kv,
                constant_bias,
                input_chart,
            } => {
                words.push(4);
                words.extend([kp, kv].map(f64::to_bits));
                words.extend(constant_bias.map(f64::to_bits));
                words.push(input_chart.code());
            }
        }
        match self.bias {
            BiasLaw::None => words.push(0),
            BiasLaw::Affine { constant, kp, kv } => {
                words.push(1);
                words.extend([constant, kp, kv].map(f64::to_bits));
            }
            BiasLaw::Muscle(p) => {
                words.push(2);
                p.identity_words(words);
            }
        }
    }
}

/// Complete, validated specification of one orthogonal actuator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorSpec {
    dyn_law: ActivationDyn,
    force_law: ForceLaw,
    act_early: bool,
    ctrl_range: Option<[f64; 2]>,
    force_range: Option<[f64; 2]>,
    wrap_period: Option<f64>,
    delay: Option<HistoryChannelSpec>,
}

/// Accepted state of one actuator: compensated clock (used when a delay
/// [`HistoryBuffer`] is attached), fixed-capacity activation vector, and
/// optional transport-delay history buffer.
///
/// Contains **zero** transient scratch fields so `PartialEq` reflects exact
/// semantic state. [`Clone::clone_from`] reuses the history buffer's allocation
/// so warm proposals perform zero heap allocations.
#[derive(Debug, PartialEq)]
pub struct ActuatorState {
    clock_s: Dd,
    act: [f64; MAX_ACT_DIM],
    history: Option<HistoryBuffer>,
}

impl Clone for ActuatorState {
    fn clone(&self) -> Self {
        Self {
            clock_s: self.clock_s,
            act: self.act,
            history: self.history.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.clock_s = source.clock_s;
        self.act = source.act;
        match (&mut self.history, &source.history) {
            (Some(dst), Some(src)) => dst.clone_from(src),
            _ => self.history = source.history.clone(),
        }
    }
}

impl ActuatorState {
    /// Current compensated clock time `[s]`.
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.clock_s.to_f64()
    }

    /// Borrow all activation slots (`&act[0..spec.act_dim()]` are active).
    #[must_use]
    pub const fn act_raw(&self) -> &[f64; MAX_ACT_DIM] {
        &self.act
    }

    /// Borrow the first `act_dim` active activation slots.
    #[must_use]
    pub fn act(&self, act_dim: usize) -> &[f64] {
        &self.act[..act_dim]
    }

    /// Borrow the optional transport-delay [`HistoryBuffer`].
    #[must_use]
    pub const fn history(&self) -> Option<&HistoryBuffer> {
        self.history.as_ref()
    }
}

/// Diagnostic summary returned by [`ActuatorSpec::eval_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorStepInfo {
    /// Control vector after `ctrl_range` clamp (entries `0..ctrl_dim`).
    pub ctrl_clamped: [f64; MAX_CTRL_DIM],
    /// Control vector after optional [`HistoryBuffer`] delay (entries `0..ctrl_dim`).
    pub ctrl_delayed: [f64; MAX_CTRL_DIM],
    /// Unclamped force before `force_range` (entries `0..out_dim`).
    pub force_raw: [f64; MAX_OUT_DIM],
    /// Activation time derivative `da/dt` (entries `0..act_dim`).
    pub act_dot: [f64; MAX_ACT_DIM],
    /// Whether `force_range` modified the output.
    pub force_saturated: bool,
}

/// Exact analytical first derivatives of the actuator step map
/// `force = f(ctrl, length, velocity)` at fixed `(old, dt_s)`.
///
/// Accounts for control clamping, history delay feedthrough weight, `act_early`,
/// activation clamping, PID slew-rate and anti-windup clamping, muscle sigmoid
/// smoothing, and force clamping (zero at scalar saturation boundaries; exact
/// spherical projection `(fmax / ||f||) (I - f_hat f_hat^T)` for saturated `SO(3)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorDerivatives {
    /// Active control input count.
    pub ctrl_dim: usize,
    /// Active output count (`1` scalar, `3` `SO(3)`).
    pub out_dim: usize,
    /// `d(force[r]) / d(ctrl[c])` for `r < out_dim`, `c < ctrl_dim`.
    pub d_force_d_ctrl: [[f64; MAX_CTRL_DIM]; MAX_OUT_DIM],
    /// `d(force[r]) / d(length[k])` for `r < out_dim`, `k < out_dim`.
    pub d_force_d_len: [[f64; MAX_OUT_DIM]; MAX_OUT_DIM],
    /// `d(force[r]) / d(velocity[k])` for `r < out_dim`, `k < out_dim`.
    pub d_force_d_vel: [[f64; MAX_OUT_DIM]; MAX_OUT_DIM],
    /// Whether the force output is clamped at or past `force_range`.
    pub force_saturated: bool,
    /// Per-control saturation flags (`ctrl[c]` at or outside `ctrl_range`).
    pub ctrl_saturated: [bool; MAX_CTRL_DIM],
    /// Per-activation saturation flags (when `act_early` is active).
    pub act_saturated: [bool; MAX_ACT_DIM],
}

impl ActuatorDerivatives {
    /// Scalar convenience getter for `d(force[0]) / d(ctrl[0])`.
    #[must_use]
    pub const fn d_force_d_ctrl_scalar(&self) -> f64 {
        self.d_force_d_ctrl[0][0]
    }

    /// Scalar convenience getter for `d(force[0]) / d(length[0])`.
    #[must_use]
    pub const fn d_force_d_len_scalar(&self) -> f64 {
        self.d_force_d_len[0][0]
    }

    /// Scalar convenience getter for `d(force[0]) / d(velocity[0])`.
    #[must_use]
    pub const fn d_force_d_vel_scalar(&self) -> f64 {
        self.d_force_d_vel[0][0]
    }
}

impl ActuatorSpec {
    /// Construct and validate a composable actuator from `dyn_law` and `force_law`.
    pub fn new(dyn_law: ActivationDyn, force_law: ForceLaw) -> Result<Self, ControlError> {
        let spec = Self {
            dyn_law,
            force_law,
            act_early: false,
            ctrl_range: None,
            force_range: None,
            wrap_period: None,
            delay: None,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Enable or disable `act_early`: when `true`, evaluates `next_activation`
    /// before force computation so `force` sees `a_{k+1}` with zero 1-step phase delay.
    #[must_use]
    pub const fn with_act_early(mut self, act_early: bool) -> Self {
        self.act_early = act_early;
        self
    }

    /// Set inclusive per-channel control clamp `[min, max]` (stage 1 of canonical order).
    pub fn with_ctrl_range(mut self, range: [f64; 2]) -> Result<Self, ControlError> {
        validate_range("ctrl_range", range)?;
        self.ctrl_range = Some(range);
        Ok(self)
    }

    /// Set inclusive force clamp `[min, max]`. For [`GainLaw::So3Geodesic`],
    /// enforces norm-preserving `||force|| <= max` (requires `max >= 0`).
    pub fn with_force_range(mut self, range: [f64; 2]) -> Result<Self, ControlError> {
        validate_range("force_range", range)?;
        if self.is_so3() && range[1] < 0.0 {
            return Err(ControlError::InvalidParameter {
                what: "SO(3) force_range upper bound must be nonnegative",
            });
        }
        self.force_range = Some(range);
        Ok(self)
    }

    /// Set strictly positive rotational setpoint wrap period `2 * pi * ||gear||`.
    pub fn with_wrap_period(mut self, period: f64) -> Result<Self, ControlError> {
        if !(period.is_finite() && period > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "wrap_period must be finite and strictly positive",
            });
        }
        if self.is_so3() {
            return Err(ControlError::InvalidParameter {
                what: "So3Geodesic is inherently ray-periodic and does not use scalar wrap_period",
            });
        }
        self.wrap_period = Some(period);
        Ok(self)
    }

    /// Attach a transport-delay [`HistoryChannelSpec`] (width must equal `ctrl_dim`).
    pub fn with_delay(mut self, channel: HistoryChannelSpec) -> Result<Self, ControlError> {
        if channel.dim() != self.ctrl_dim() {
            return Err(ControlError::InvalidParameter {
                what: "delay history dimension must match actuator ctrl_dim",
            });
        }
        self.delay = Some(channel);
        Ok(self)
    }

    /// Replace the activation dynamics law and revalidate compatibility.
    pub fn with_activation_dyn(mut self, dyn_law: ActivationDyn) -> Result<Self, ControlError> {
        self.dyn_law = dyn_law;
        self.validate()?;
        Ok(self)
    }

    /// Activation dynamics law.
    #[must_use]
    pub const fn dyn_law(&self) -> &ActivationDyn {
        &self.dyn_law
    }

    /// Constitutive gain + bias force law.
    #[must_use]
    pub const fn force_law(&self) -> &ForceLaw {
        &self.force_law
    }

    /// Whether force evaluates against `a_{k+1}` instead of `a_k`.
    #[must_use]
    pub const fn act_early(&self) -> bool {
        self.act_early
    }

    /// Optional control clamping range `[min, max]`.
    #[must_use]
    pub const fn ctrl_range(&self) -> Option<[f64; 2]> {
        self.ctrl_range
    }

    /// Optional force clamping range `[min, max]`.
    #[must_use]
    pub const fn force_range(&self) -> Option<[f64; 2]> {
        self.force_range
    }

    /// Optional rotational wrap period `2 * pi * ||gear||`.
    #[must_use]
    pub const fn wrap_period(&self) -> Option<f64> {
        self.wrap_period
    }

    /// Optional delay channel specification.
    #[must_use]
    pub const fn delay(&self) -> Option<&HistoryChannelSpec> {
        self.delay.as_ref()
    }

    /// Control input width (`ctrl_dim`).
    #[must_use]
    pub const fn ctrl_dim(&self) -> usize {
        self.force_law.ctrl_dim()
    }

    /// Force/length/velocity output width (`out_dim`).
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        self.force_law.out_dim()
    }

    /// Number of active scalar activation states (`0..=MAX_ACT_DIM`).
    #[must_use]
    pub const fn act_dim(&self) -> usize {
        match self.dyn_law {
            ActivationDyn::None => 0,
            ActivationDyn::Integrator { .. } => self.out_dim(),
            ActivationDyn::Filter { .. }
            | ActivationDyn::FilterExact { .. }
            | ActivationDyn::Muscle(_) => 1,
            ActivationDyn::Pid {
                ki, slew_rate_max, ..
            } => (if slew_rate_max.is_some() { 1 } else { 0 }) + (if ki > 0.0 { 1 } else { 0 }),
        }
    }

    /// Whether this actuator is a 3-output `SO(3)` geodesic orientation servo.
    #[must_use]
    pub const fn is_so3(&self) -> bool {
        matches!(self.force_law.gain, GainLaw::So3Geodesic { .. })
    }

    /// Validate full orthogonal compatibility across dynamics, force, wrap,
    /// ranges, and delay channel.
    pub fn validate(&self) -> Result<(), ControlError> {
        self.dyn_law.validate()?;
        self.force_law.validate()?;
        validate_opt_range("ctrl_range", self.ctrl_range)?;
        validate_opt_range("force_range", self.force_range)?;

        if let Some(p) = self.wrap_period {
            if !(p.is_finite() && p > 0.0) {
                return Err(ControlError::InvalidParameter {
                    what: "wrap_period must be finite and strictly positive",
                });
            }
            if self.is_so3() {
                return Err(ControlError::InvalidParameter {
                    what: "So3Geodesic does not accept scalar wrap_period",
                });
            }
        }
        if let Some(ch) = self.delay {
            if ch.dim() != self.ctrl_dim() {
                return Err(ControlError::InvalidParameter {
                    what: "delay history dimension must match actuator ctrl_dim",
                });
            }
        }
        if let GainLaw::So3Geodesic { input_chart, .. } = self.force_law.gain {
            if let Some(fr) = self.force_range {
                if fr[1] < 0.0 {
                    return Err(ControlError::InvalidParameter {
                        what: "SO(3) force_range upper bound must be nonnegative",
                    });
                }
            }
            match (self.dyn_law, input_chart) {
                (ActivationDyn::None, _)
                | (ActivationDyn::Integrator { .. }, So3InputChart::ExpMap) => {}
                _ => {
                    return Err(ControlError::InvalidParameter {
                        what: "So3Geodesic supports ActivationDyn::None (or Integrator with ExpMap)",
                    });
                }
            }
        }
        match (self.dyn_law, self.force_law.gain) {
            (ActivationDyn::Pid { ki: d_ki, .. }, GainLaw::Pid { ki: g_ki, .. }) => {
                if d_ki != g_ki {
                    return Err(ControlError::InvalidParameter {
                        what: "ActivationDyn::Pid ki must match GainLaw::Pid ki",
                    });
                }
            }
            (ActivationDyn::Pid { .. }, _) => {
                return Err(ControlError::InvalidParameter {
                    what: "ActivationDyn::Pid requires GainLaw::Pid",
                });
            }
            (ActivationDyn::None, GainLaw::Pid { ki, .. }) => {
                if ki > 0.0 {
                    return Err(ControlError::InvalidParameter {
                        what: "GainLaw::Pid with ki > 0 requires ActivationDyn::Pid",
                    });
                }
            }
            (_, GainLaw::Pid { .. }) => {
                return Err(ControlError::InvalidParameter {
                    what: "GainLaw::Pid supports only ActivationDyn::None or ActivationDyn::Pid",
                });
            }
            _ => {}
        }
        Ok(())
    }

    /// Construct a valid default initial state (requires `delay == None`).
    ///
    /// Activation slots default to `0.0`, clamped into any declared `act_range`.
    pub fn initial_state(&self) -> Result<ActuatorState, ControlError> {
        if self.delay.is_some() {
            return Err(ControlError::InvalidParameter {
                what: "delayed actuator requires initial_state_with_history",
            });
        }
        let mut act = [0.0; MAX_ACT_DIM];
        if let Some([lo, hi]) = self.scalar_act_range() {
            for slot in act.iter_mut().take(self.act_dim()) {
                *slot = 0.0_f64.clamp(lo, hi);
            }
        }
        let state = ActuatorState {
            clock_s: Dd::ZERO,
            act,
            history: None,
        };
        self.validate_state(&state)?;
        Ok(state)
    }

    /// Construct an initial state with explicit activation slice (requires `delay == None`).
    pub fn initial_state_with_act(
        &self,
        initial_act: &[f64],
    ) -> Result<ActuatorState, ControlError> {
        if self.delay.is_some() {
            return Err(ControlError::InvalidParameter {
                what: "delayed actuator requires initial_state_with_history",
            });
        }
        let ad = self.act_dim();
        if initial_act.len() != ad {
            return Err(ControlError::InvalidSample {
                what: "initial_act length differs from act_dim",
            });
        }
        let mut act = [0.0; MAX_ACT_DIM];
        act[..ad].copy_from_slice(initial_act);
        let state = ActuatorState {
            clock_s: Dd::ZERO,
            act,
            history: None,
        };
        self.validate_state(&state)?;
        Ok(state)
    }

    /// Construct an initial state with an authored pre-history [`HistoryBuffer`]
    /// (requires `delay == Some(_)`).
    pub fn initial_state_with_history(
        &self,
        start_s: f64,
        initial_act: &[f64],
        history: HistoryBuffer,
    ) -> Result<ActuatorState, ControlError> {
        if self.delay.is_none() {
            return Err(ControlError::InvalidParameter {
                what: "non-delayed actuator cannot attach a HistoryBuffer",
            });
        }
        if !start_s.is_finite() {
            return Err(ControlError::InvalidSample {
                what: "actuator start_s must be finite",
            });
        }
        let ad = self.act_dim();
        if initial_act.len() != ad {
            return Err(ControlError::InvalidSample {
                what: "initial_act length differs from act_dim",
            });
        }
        let mut act = [0.0; MAX_ACT_DIM];
        act[..ad].copy_from_slice(initial_act);
        let state = ActuatorState {
            clock_s: Dd::from_f64(start_s),
            act,
            history: Some(history),
        };
        self.validate_state(&state)?;
        Ok(state)
    }

    /// Validate that `state` belongs to this specification and satisfies all
    /// activation bounds, clock normalization, and history invariants.
    pub fn validate_state(&self, state: &ActuatorState) -> Result<(), ControlError> {
        let clock = state.clock_s;
        if !(clock.hi.is_finite() && clock.lo.is_finite())
            || Dd::from_pair(clock.hi, clock.lo) != clock
        {
            return Err(ControlError::InvalidSample {
                what: "actuator clock must be finite and normalized Dd",
            });
        }
        let ad = self.act_dim();
        for &a in &state.act[..ad] {
            if !a.is_finite() {
                return Err(ControlError::InvalidSample {
                    what: "actuator activation state must be finite",
                });
            }
        }
        for &unused in &state.act[ad..] {
            if unused != 0.0 {
                return Err(ControlError::InvalidSample {
                    what: "unused actuator activation slot must be zero",
                });
            }
        }
        match self.dyn_law {
            ActivationDyn::None => {}
            ActivationDyn::Integrator { act_range }
            | ActivationDyn::Filter { act_range, .. }
            | ActivationDyn::FilterExact { act_range, .. } => {
                if let Some([lo, hi]) = act_range {
                    for &a in &state.act[..ad] {
                        if a < lo || a > hi {
                            return Err(ControlError::InvalidSample {
                                what: "activation state outside declared act_range",
                            });
                        }
                    }
                }
            }
            ActivationDyn::Muscle(p) => {
                let [lo, hi] = p.act_range;
                if state.act[0] < lo || state.act[0] > hi {
                    return Err(ControlError::InvalidSample {
                        what: "muscle activation state outside declared act_range",
                    });
                }
            }
            ActivationDyn::Pid {
                ki,
                integral_max: Some(imax),
                slew_rate_max,
            } if ki > 0.0 => {
                let i_slot = usize::from(slew_rate_max.is_some());
                if state.act[i_slot] < -imax || state.act[i_slot] > imax {
                    return Err(ControlError::InvalidSample {
                        what: "pid integral state outside [-integral_max, integral_max]",
                    });
                }
            }
            ActivationDyn::Pid { .. } => {}
        }
        match (self.delay, &state.history) {
            (None, None) => Ok(()),
            (Some(spec), Some(buf)) => {
                let newest = buf.newest_time_s();
                if *buf.spec() != spec || !(newest <= clock.hi || same_instant(newest, clock.hi)) {
                    return Err(ControlError::InvalidSample {
                        what: "actuator delay history mismatches spec or has sample after clock",
                    });
                }
                Ok(())
            }
            _ => Err(ControlError::InvalidSample {
                what: "actuator state history presence disagrees with specification",
            }),
        }
    }

    /// Evaluate one step (`ctrl` clamp -> optional `HistoryBuffer` delay ->
    /// activation dynamics -> force -> `force_range` clamp) with zero heap
    /// allocations on warm `new` slots.
    ///
    /// Does not modify `force_out` on refusal.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn eval_step(
        &self,
        old: &ActuatorState,
        dt_s: f64,
        ctrl: &[f64],
        length: &[f64],
        velocity: &[f64],
        new: &mut ActuatorState,
        force_out: &mut [f64],
    ) -> Result<ActuatorStepInfo, ControlError> {
        self.validate_step_inputs(old, dt_s, ctrl, length, velocity)?;
        let cd = self.ctrl_dim();
        let od = self.out_dim();
        let ad = self.act_dim();
        if force_out.len() != od {
            return Err(ControlError::InvalidSample {
                what: "force_out width differs from actuator out_dim",
            });
        }

        // Stage 1: clamp raw control to `ctrl_range`.
        let mut ctrl_clamped = [0.0; MAX_CTRL_DIM];
        for c in 0..cd {
            ctrl_clamped[c] = match self.ctrl_range {
                Some([lo, hi]) => ctrl[c].clamp(lo, hi),
                None => ctrl[c],
            };
        }

        // Stage 2: optional HistoryBuffer transport delay.
        let mut ctrl_delayed = [0.0; MAX_CTRL_DIM];
        let next_clock = if self.delay.is_some() {
            let clock = old.clock_s + Dd::from_f64(dt_s);
            if !(clock.hi.is_finite() && clock.lo.is_finite() && old.clock_s.lt(clock)) {
                return Err(ControlError::NumericalRange {
                    what: "delayed actuator clock",
                });
            }
            let now = old.clock_s.to_f64();
            // Validate capacity & read virtually before touching `new` if invalid,
            // then apply directly to reused `new.history` slot.
            let old_hist = old.history.as_ref().expect("validated history");
            let query = old_hist.delayed_time(now)?;
            let mut tmp_delayed = [0.0; MAX_CTRL_DIM];
            if old_hist.is_due(now) {
                virtual_read_appended(
                    old_hist,
                    now,
                    &ctrl_clamped[..cd],
                    query,
                    &mut tmp_delayed[..cd],
                )?;
            } else {
                if old_hist.is_full()
                    && old_hist.position_of(query)? == HistoryPosition::BeforeOldest
                {
                    return Err(ControlError::InvalidSample {
                        what: "delay reaches past the retained history; raise the capacity",
                    });
                }
                old_hist.read_at(query, &mut tmp_delayed[..cd])?;
            }
            ctrl_delayed = tmp_delayed;
            clock
        } else {
            ctrl_delayed[..cd].copy_from_slice(&ctrl_clamped[..cd]);
            old.clock_s
        };

        // Stage 3: activation dynamics (and PID slew-limited setpoint).
        let mut next_act = [0.0; MAX_ACT_DIM];
        let mut act_dot = [0.0; MAX_ACT_DIM];
        let mut pid_qref_eff = ctrl_delayed[0];

        match self.dyn_law {
            ActivationDyn::None => {}
            ActivationDyn::Integrator { act_range } => {
                for k in 0..ad {
                    let u = ctrl_delayed[k];
                    act_dot[k] = u;
                    let raw = old.act[k] + dt_s * u;
                    check_finite_num("integrator activation", raw)?;
                    next_act[k] = match act_range {
                        Some([lo, hi]) => raw.clamp(lo, hi),
                        None => raw,
                    };
                }
            }
            ActivationDyn::Filter {
                time_const_s,
                act_range,
            } => {
                let a = old.act[0];
                let u = match self.wrap_period {
                    Some(p) => wrap_setpoint(ctrl_delayed[0], a, p),
                    None => ctrl_delayed[0],
                };
                let adot = (u - a) / time_const_s;
                let raw = a + dt_s * adot;
                check_finite_num("filter activation", raw)?;
                act_dot[0] = adot;
                next_act[0] = match act_range {
                    Some([lo, hi]) => raw.clamp(lo, hi),
                    None => raw,
                };
            }
            ActivationDyn::FilterExact {
                time_const_s,
                act_range,
            } => {
                let a = old.act[0];
                let u = match self.wrap_period {
                    Some(p) => wrap_setpoint(ctrl_delayed[0], a, p),
                    None => ctrl_delayed[0],
                };
                let ratio = dt_s / time_const_s;
                if !ratio.is_finite() {
                    return Err(ControlError::NumericalRange {
                        what: "FilterExact dt / tau ratio",
                    });
                }
                let raw = if ratio < EXACT_FILTER_SPLIT {
                    let alpha = -det::expm1(-ratio);
                    a + (u - a) * alpha
                } else {
                    let e = det::exp(-ratio);
                    u + (a - u) * e
                };
                check_finite_num("FilterExact activation", raw)?;
                let adot = (u - a) / time_const_s;
                act_dot[0] = if adot.is_finite() { adot } else { 0.0 };
                next_act[0] = match act_range {
                    Some([lo, hi]) => raw.clamp(lo, hi),
                    None => raw,
                };
            }
            ActivationDyn::Muscle(p) => {
                let a = old.act[0];
                let adot = p.activation_rate(ctrl_delayed[0], a);
                let raw = a + dt_s * adot;
                check_finite_num("muscle activation", raw)?;
                act_dot[0] = adot;
                next_act[0] = raw.clamp(p.act_range[0], p.act_range[1]);
            }
            ActivationDyn::Pid {
                ki,
                integral_max,
                slew_rate_max,
            } => {
                let mut slot = 0usize;
                if let Some(slew_max) = slew_rate_max {
                    let u_prev = old.act[slot];
                    let u_w = match self.wrap_period {
                        Some(p) => wrap_setpoint(ctrl_delayed[0], u_prev, p),
                        None => ctrl_delayed[0],
                    };
                    let step_cap = slew_max * dt_s;
                    check_finite_num("pid slew step", step_cap)?;
                    let u_eff = u_w.clamp(u_prev - step_cap, u_prev + step_cap);
                    act_dot[slot] = (u_eff - u_prev) / dt_s;
                    next_act[slot] = u_eff;
                    pid_qref_eff = u_eff;
                    slot += 1;
                }
                if ki > 0.0 {
                    let z_old = old.act[slot];
                    let mut err = pid_qref_eff - length[0];
                    if let Some(p) = self.wrap_period {
                        err = wrap_error(err, p);
                    }
                    if let Some(imax) = integral_max {
                        if z_old >= imax {
                            err = err.min(0.0);
                        } else if z_old <= -imax {
                            err = err.max(0.0);
                        }
                    }
                    let raw = z_old + dt_s * err;
                    check_finite_num("pid integral activation", raw)?;
                    act_dot[slot] = err;
                    next_act[slot] = match integral_max {
                        Some(imax) => raw.clamp(-imax, imax),
                        None => raw,
                    };
                }
            }
        }

        // Stage 4: compute raw force.
        let mut force_raw = [0.0; MAX_OUT_DIM];
        match self.force_law.gain {
            GainLaw::So3Geodesic {
                kp,
                kv,
                constant_bias,
                input_chart,
            } => {
                let q_tgt = match input_chart {
                    So3InputChart::Quaternion => normalize_quat([
                        ctrl_delayed[0],
                        ctrl_delayed[1],
                        ctrl_delayed[2],
                        ctrl_delayed[3],
                    ])?,
                    So3InputChart::ExpMap => {
                        let u = if ad == 0 {
                            [ctrl_delayed[0], ctrl_delayed[1], ctrl_delayed[2]]
                        } else if self.act_early {
                            [next_act[0], next_act[1], next_act[2]]
                        } else {
                            [old.act[0], old.act[1], old.act[2]]
                        };
                        so3_exp_quat(u)
                    }
                };
                let q_cur = so3_exp_quat([length[0], length[1], length[2]]);
                let err = so3_sub_quat(q_tgt, q_cur);
                for k in 0..3 {
                    let val = kp * err[k] + constant_bias[k] - kv * velocity[k];
                    check_finite_num("SO(3) force", val)?;
                    force_raw[k] = val;
                }
            }
            GainLaw::Pid {
                kp,
                kv,
                ki,
                input_spec,
            } => {
                let vref = match input_spec {
                    PidInputSpec::Pos => 0.0,
                    PidInputSpec::PosVel | PidInputSpec::PosVelFf => ctrl_delayed[1],
                };
                let ff = match input_spec {
                    PidInputSpec::Pos | PidInputSpec::PosVel => 0.0,
                    PidInputSpec::PosVelFf => ctrl_delayed[2],
                };
                let mut err = pid_qref_eff - length[0];
                if let Some(p) = self.wrap_period {
                    err = wrap_error(err, p);
                }
                let z = if ki > 0.0 {
                    let slot = ad - 1;
                    if self.act_early {
                        next_act[slot]
                    } else {
                        old.act[slot]
                    }
                } else {
                    0.0
                };
                let bias = eval_bias(self.force_law.bias, length[0], velocity[0]);
                let val = kp * err + kv * (vref - velocity[0]) + ff + ki * z + bias;
                check_finite_num("PID force", val)?;
                force_raw[0] = val;
            }
            GainLaw::Fixed(g) => {
                let mut u = if ad == 0 {
                    ctrl_delayed[0]
                } else if self.act_early {
                    next_act[ad - 1]
                } else {
                    old.act[ad - 1]
                };
                if let Some(p) = self.wrap_period {
                    if self.force_law.is_scalar_position_servo() {
                        u = wrap_setpoint(u, length[0], p);
                    }
                }
                let bias = eval_bias(self.force_law.bias, length[0], velocity[0]);
                let val = g * u + bias;
                check_finite_num("fixed-gain actuator force", val)?;
                force_raw[0] = val;
            }
            GainLaw::Affine { constant, kp, kv } => {
                let gain = constant + kp * length[0] + kv * velocity[0];
                let u = if ad == 0 {
                    ctrl_delayed[0]
                } else if self.act_early {
                    next_act[ad - 1]
                } else {
                    old.act[ad - 1]
                };
                let bias = eval_bias(self.force_law.bias, length[0], velocity[0]);
                let val = gain * u + bias;
                check_finite_num("affine-gain actuator force", val)?;
                force_raw[0] = val;
            }
            GainLaw::Muscle(p) => {
                let gain = p.active_gain(length[0], velocity[0]);
                let u = if ad == 0 {
                    ctrl_delayed[0]
                } else if self.act_early {
                    next_act[ad - 1]
                } else {
                    old.act[ad - 1]
                };
                let bias = eval_bias(self.force_law.bias, length[0], velocity[0]);
                let val = gain * u + bias;
                check_finite_num("muscle actuator force", val)?;
                force_raw[0] = val;
            }
        }

        // Stage 5: per-actuator force_range clamp (norm-preserving for SO(3)).
        let mut force_clamped = force_raw;
        let mut force_saturated = false;
        if let Some([lo, hi]) = self.force_range {
            if self.is_so3() {
                let norm_sq = force_raw[0] * force_raw[0]
                    + force_raw[1] * force_raw[1]
                    + force_raw[2] * force_raw[2];
                let norm = det::sqrt(norm_sq);
                check_finite_num("SO(3) force norm", norm)?;
                if norm > hi {
                    let scale = hi / norm;
                    force_clamped[0] = force_raw[0] * scale;
                    force_clamped[1] = force_raw[1] * scale;
                    force_clamped[2] = force_raw[2] * scale;
                    force_saturated = true;
                }
            } else {
                let c = force_raw[0].clamp(lo, hi);
                force_saturated = c != force_raw[0];
                force_clamped[0] = c;
            }
        }

        // Commit-time projection of rotational setpoints stored in `next_act`
        // (MuJoCo `mj_advance`, `engine_forward.c:1500-1528`): keeps unbounded
        // rotational activations from drifting over long continuous-rotation
        // rollouts without altering `act_dot` or `force_raw`, while preserving
        // any explicit `act_range` invariant enforced by `validate_state`.
        match self.dyn_law {
            ActivationDyn::Integrator { .. }
            | ActivationDyn::Filter { .. }
            | ActivationDyn::FilterExact { .. } => {
                if let Some(p) = self.wrap_period {
                    if self.force_law.is_scalar_position_servo() && ad > 0 {
                        let wrapped = wrap_setpoint(next_act[ad - 1], length[0], p);
                        check_finite_num("wrapped rotational activation", wrapped)?;
                        if self
                            .scalar_act_range()
                            .is_none_or(|[lo, hi]| wrapped >= lo && wrapped <= hi)
                        {
                            next_act[ad - 1] = wrapped;
                        }
                    }
                } else if matches!(
                    self.force_law.gain,
                    GainLaw::So3Geodesic {
                        input_chart: So3InputChart::ExpMap,
                        ..
                    }
                ) && ad == 3
                {
                    let reanchored = reanchor_so3_expmap([next_act[0], next_act[1], next_act[2]]);
                    for &c in &reanchored {
                        check_finite_num("reanchored SO(3) activation", c)?;
                    }
                    if self
                        .scalar_act_range()
                        .is_none_or(|[lo, hi]| reanchored.iter().all(|&c| c >= lo && c <= hi))
                    {
                        next_act[0] = reanchored[0];
                        next_act[1] = reanchored[1];
                        next_act[2] = reanchored[2];
                    }
                }
            }
            ActivationDyn::Pid {
                slew_rate_max: Some(_),
                ..
            } => {
                if let Some(p) = self.wrap_period {
                    let wrapped = wrap_setpoint(next_act[0], length[0], p);
                    check_finite_num("wrapped PID slew activation", wrapped)?;
                    next_act[0] = wrapped;
                }
            }
            ActivationDyn::None | ActivationDyn::Muscle(_) | ActivationDyn::Pid { .. } => {}
        }

        // Commit state & outputs only after every stage has succeeded.
        new.clone_from(old);
        if let Some(ref mut hist) = new.history {
            let now = old.clock_s.to_f64();
            if hist.is_due(now) {
                hist.advance_tick(now)?;
                hist.insert(now, &ctrl_clamped[..cd])?;
            }
        }
        new.clock_s = next_clock;
        new.act = next_act;
        force_out.copy_from_slice(&force_clamped[..od]);

        Ok(ActuatorStepInfo {
            ctrl_clamped,
            ctrl_delayed,
            force_raw,
            act_dot,
            force_saturated,
        })
    }

    /// Compute exact analytical derivatives `d_force / d_{ctrl, length, velocity}`
    /// at `(old, dt_s, ctrl, length, velocity)` without heap allocation.
    #[allow(clippy::too_many_lines)]
    pub fn eval_derivatives(
        &self,
        old: &ActuatorState,
        dt_s: f64,
        ctrl: &[f64],
        length: &[f64],
        velocity: &[f64],
    ) -> Result<ActuatorDerivatives, ControlError> {
        self.validate_step_inputs(old, dt_s, ctrl, length, velocity)?;
        let cd = self.ctrl_dim();
        let od = self.out_dim();
        let ad = self.act_dim();

        let mut ctrl_clamped = [0.0; MAX_CTRL_DIM];
        let mut ctrl_saturated = [false; MAX_CTRL_DIM];
        let mut d_cc_d_c = [1.0; MAX_CTRL_DIM];
        for c in 0..cd {
            if let Some([lo, hi]) = self.ctrl_range {
                ctrl_clamped[c] = ctrl[c].clamp(lo, hi);
                if ctrl[c] <= lo || ctrl[c] >= hi {
                    ctrl_saturated[c] = true;
                    d_cc_d_c[c] = 0.0;
                }
            } else {
                ctrl_clamped[c] = ctrl[c];
            }
        }

        // Delay readout and feedthrough weight `d(ctrl_delayed) / d(ctrl_clamped)`.
        let mut ctrl_delayed = [0.0; MAX_CTRL_DIM];
        let feedthrough = if let Some(hspec) = self.delay {
            let clock = old.clock_s + Dd::from_f64(dt_s);
            if !(clock.hi.is_finite() && clock.lo.is_finite() && old.clock_s.lt(clock)) {
                return Err(ControlError::NumericalRange {
                    what: "delayed actuator clock",
                });
            }
            let now = old.clock_s.to_f64();
            let hist = old.history.as_ref().expect("validated history");
            let query = hist.delayed_time(now)?;
            if hist.is_due(now) {
                virtual_read_appended(
                    hist,
                    now,
                    &ctrl_clamped[..cd],
                    query,
                    &mut ctrl_delayed[..cd],
                )?;
                hist.appended_weight(now, query, hspec.interp())?
            } else {
                if hist.is_full() && hist.position_of(query)? == HistoryPosition::BeforeOldest {
                    return Err(ControlError::InvalidSample {
                        what: "delay reaches past the retained history; raise the capacity",
                    });
                }
                hist.read_at(query, &mut ctrl_delayed[..cd])?;
                0.0
            }
        } else {
            ctrl_delayed[..cd].copy_from_slice(&ctrl_clamped[..cd]);
            1.0
        };

        // Combined `d(ctrl_delayed[c]) / d(ctrl[c])`.
        let mut d_cd_d_c = [0.0; MAX_CTRL_DIM];
        for c in 0..cd {
            d_cd_d_c[c] = feedthrough * d_cc_d_c[c];
        }

        // Activation state used in force evaluation & its derivative w.r.t. ctrl_delayed.
        let mut act_used = [0.0; MAX_ACT_DIM];
        let mut d_act_d_cd = [0.0; MAX_ACT_DIM];
        let mut act_saturated = [false; MAX_ACT_DIM];
        let mut pid_qref_eff = ctrl_delayed[0];
        let mut pid_d_qref_d_cd0 = 1.0;
        let mut pid_d_z_d_err = 0.0;

        match self.dyn_law {
            ActivationDyn::None => {}
            ActivationDyn::Integrator { act_range } => {
                for k in 0..ad {
                    let raw = old.act[k] + dt_s * ctrl_delayed[k];
                    check_finite_num("integrator activation", raw)?;
                    let (next, sat) = clamp_with_boundary(raw, act_range);
                    if self.act_early {
                        act_used[k] = next;
                        act_saturated[k] = sat;
                        d_act_d_cd[k] = if sat { 0.0 } else { dt_s };
                    } else {
                        act_used[k] = old.act[k];
                    }
                }
            }
            ActivationDyn::Filter {
                time_const_s,
                act_range,
            } => {
                let a = old.act[0];
                let u = match self.wrap_period {
                    Some(p) => wrap_setpoint(ctrl_delayed[0], a, p),
                    None => ctrl_delayed[0],
                };
                let raw = a + dt_s * ((u - a) / time_const_s);
                check_finite_num("filter activation", raw)?;
                let (next, sat) = clamp_with_boundary(raw, act_range);
                if self.act_early {
                    act_used[0] = next;
                    act_saturated[0] = sat;
                    d_act_d_cd[0] = if sat { 0.0 } else { dt_s / time_const_s };
                } else {
                    act_used[0] = a;
                }
            }
            ActivationDyn::FilterExact {
                time_const_s,
                act_range,
            } => {
                let a = old.act[0];
                let u = match self.wrap_period {
                    Some(p) => wrap_setpoint(ctrl_delayed[0], a, p),
                    None => ctrl_delayed[0],
                };
                let ratio = dt_s / time_const_s;
                if !ratio.is_finite() {
                    return Err(ControlError::NumericalRange {
                        what: "FilterExact dt / tau ratio",
                    });
                }
                let (raw, alpha) = if ratio < EXACT_FILTER_SPLIT {
                    let al = -det::expm1(-ratio);
                    (a + (u - a) * al, al)
                } else {
                    let e = det::exp(-ratio);
                    (u + (a - u) * e, 1.0 - e)
                };
                check_finite_num("FilterExact activation", raw)?;
                let (next, sat) = clamp_with_boundary(raw, act_range);
                if self.act_early {
                    act_used[0] = next;
                    act_saturated[0] = sat;
                    d_act_d_cd[0] = if sat { 0.0 } else { alpha };
                } else {
                    act_used[0] = a;
                }
            }
            ActivationDyn::Muscle(p) => {
                let a = old.act[0];
                let adot = p.activation_rate(ctrl_delayed[0], a);
                let raw = a + dt_s * adot;
                check_finite_num("muscle activation", raw)?;
                let (next, sat) = clamp_with_boundary(raw, Some(p.act_range));
                if self.act_early {
                    act_used[0] = next;
                    act_saturated[0] = sat;
                    d_act_d_cd[0] = if sat {
                        0.0
                    } else {
                        dt_s * p.activation_rate_d_ctrl(ctrl_delayed[0], a)
                    };
                } else {
                    act_used[0] = a;
                }
            }
            ActivationDyn::Pid {
                ki,
                integral_max,
                slew_rate_max,
            } => {
                let mut slot = 0usize;
                if let Some(slew_max) = slew_rate_max {
                    let u_prev = old.act[slot];
                    let u_w = match self.wrap_period {
                        Some(p) => wrap_setpoint(ctrl_delayed[0], u_prev, p),
                        None => ctrl_delayed[0],
                    };
                    let step_cap = slew_max * dt_s;
                    check_finite_num("pid slew step", step_cap)?;
                    let (u_eff, sat) =
                        clamp_with_boundary(u_w, Some([u_prev - step_cap, u_prev + step_cap]));
                    pid_qref_eff = u_eff;
                    pid_d_qref_d_cd0 = if sat { 0.0 } else { 1.0 };
                    act_saturated[slot] = sat;
                    slot += 1;
                }
                if ki > 0.0 {
                    let z_old = old.act[slot];
                    let err = match self.wrap_period {
                        Some(p) => wrap_error(pid_qref_eff - length[0], p),
                        None => pid_qref_eff - length[0],
                    };
                    let (err_int, d_err_int) = match integral_max {
                        Some(imax) if z_old >= imax && err >= 0.0 => (0.0, 0.0),
                        Some(imax) if z_old <= -imax && err <= 0.0 => (0.0, 0.0),
                        _ => (err, 1.0),
                    };
                    let raw = z_old + dt_s * err_int;
                    check_finite_num("pid integral activation", raw)?;
                    let range = integral_max.map(|m| [-m, m]);
                    let (z_next, sat) = clamp_with_boundary(raw, range);
                    if self.act_early {
                        act_used[slot] = z_next;
                        act_saturated[slot] = sat;
                        pid_d_z_d_err = if sat { 0.0 } else { dt_s * d_err_int };
                    } else {
                        act_used[slot] = z_old;
                    }
                }
            }
        }

        let mut d_force_d_ctrl = [[0.0; MAX_CTRL_DIM]; MAX_OUT_DIM];
        let mut d_force_d_len = [[0.0; MAX_OUT_DIM]; MAX_OUT_DIM];
        let mut d_force_d_vel = [[0.0; MAX_OUT_DIM]; MAX_OUT_DIM];
        let mut force_raw = [0.0; MAX_OUT_DIM];

        match self.force_law.gain {
            GainLaw::So3Geodesic {
                kp,
                kv,
                constant_bias,
                input_chart,
            } => {
                let phi_cur = [length[0], length[1], length[2]];
                let q_cur = so3_exp_quat(phi_cur);
                let (q_tgt, phi_tgt_opt, q_raw_norm) = match input_chart {
                    So3InputChart::Quaternion => {
                        let raw = [
                            ctrl_delayed[0],
                            ctrl_delayed[1],
                            ctrl_delayed[2],
                            ctrl_delayed[3],
                        ];
                        let nsq =
                            raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3];
                        if !(nsq.is_finite() && nsq > MIN_QUAT_NORM_SQ) {
                            return Err(ControlError::InvalidSample {
                                what: "SO(3) quaternion setpoint must be finite and nonzero",
                            });
                        }
                        let n = det::sqrt(nsq);
                        ([raw[0] / n, raw[1] / n, raw[2] / n, raw[3] / n], None, n)
                    }
                    So3InputChart::ExpMap => {
                        let u = if ad == 0 {
                            [ctrl_delayed[0], ctrl_delayed[1], ctrl_delayed[2]]
                        } else {
                            [act_used[0], act_used[1], act_used[2]]
                        };
                        (so3_exp_quat(u), Some(u), 1.0)
                    }
                };
                let err = so3_sub_quat(q_tgt, q_cur);
                for k in 0..3 {
                    let val = kp * err[k] + constant_bias[k] - kv * velocity[k];
                    check_finite_num("SO(3) force", val)?;
                    force_raw[k] = val;
                }
                let jri_e = so3_right_jac_inv(err);
                let jli_e = so3_right_jac_inv([-err[0], -err[1], -err[2]]);
                let jr_cur = so3_right_jac(phi_cur);
                let ded_cur = mat3_mul(jli_e, jr_cur);
                for r in 0..3 {
                    for c in 0..3 {
                        d_force_d_len[r][c] = -kp * ded_cur[r][c];
                    }
                    d_force_d_vel[r][r] = -kv;
                }
                match input_chart {
                    So3InputChart::ExpMap => {
                        let phi_tgt = phi_tgt_opt.expect("expmap target");
                        let jr_tgt = so3_right_jac(phi_tgt);
                        let ded_tgt = mat3_mul(jri_e, jr_tgt);
                        for r in 0..3 {
                            for c in 0..3 {
                                let chain = if ad == 0 {
                                    d_cd_d_c[c]
                                } else {
                                    d_act_d_cd[c] * d_cd_d_c[c]
                                };
                                d_force_d_ctrl[r][c] = kp * ded_tgt[r][c] * chain;
                            }
                        }
                    }
                    So3InputChart::Quaternion => {
                        // imag(conj(q_hat) * dq) * (2 / ||q_raw||)
                        let s = 2.0 / q_raw_norm;
                        let e_mat = [
                            [-q_tgt[1], q_tgt[0], q_tgt[3], -q_tgt[2]],
                            [-q_tgt[2], -q_tgt[3], q_tgt[0], q_tgt[1]],
                            [-q_tgt[3], q_tgt[2], -q_tgt[1], q_tgt[0]],
                        ];
                        for r in 0..3 {
                            for c in 0..4 {
                                let mut sum = 0.0;
                                for m in 0..3 {
                                    sum += jri_e[r][m] * e_mat[m][c];
                                }
                                d_force_d_ctrl[r][c] = kp * s * sum * d_cd_d_c[c];
                            }
                        }
                    }
                }
            }
            GainLaw::Pid {
                kp,
                kv,
                ki,
                input_spec,
            } => {
                let vref = match input_spec {
                    PidInputSpec::Pos => 0.0,
                    PidInputSpec::PosVel | PidInputSpec::PosVelFf => ctrl_delayed[1],
                };
                let ff = match input_spec {
                    PidInputSpec::Pos | PidInputSpec::PosVel => 0.0,
                    PidInputSpec::PosVelFf => ctrl_delayed[2],
                };
                let err = match self.wrap_period {
                    Some(p) => wrap_error(pid_qref_eff - length[0], p),
                    None => pid_qref_eff - length[0],
                };
                let z = if ki > 0.0 { act_used[ad - 1] } else { 0.0 };
                let (bias, db_dl, db_dv) =
                    eval_bias_and_derivs(self.force_law.bias, length[0], velocity[0]);
                force_raw[0] = kp * err + kv * (vref - velocity[0]) + ff + ki * z + bias;
                let k_eff = kp + ki * pid_d_z_d_err;
                d_force_d_ctrl[0][0] = k_eff * pid_d_qref_d_cd0 * d_cd_d_c[0];
                if matches!(input_spec, PidInputSpec::PosVel | PidInputSpec::PosVelFf) {
                    d_force_d_ctrl[0][1] = kv * d_cd_d_c[1];
                }
                if matches!(input_spec, PidInputSpec::PosVelFf) {
                    d_force_d_ctrl[0][2] = d_cd_d_c[2];
                }
                d_force_d_len[0][0] = -k_eff + db_dl;
                d_force_d_vel[0][0] = -kv + db_dv;
            }
            GainLaw::Fixed(g) => {
                let (mut u, du_dc) = if ad == 0 {
                    (ctrl_delayed[0], d_cd_d_c[0])
                } else {
                    (act_used[ad - 1], d_act_d_cd[ad - 1] * d_cd_d_c[0])
                };
                if let Some(p) = self.wrap_period {
                    if self.force_law.is_scalar_position_servo() {
                        u = wrap_setpoint(u, length[0], p);
                    }
                }
                let (bias, db_dl, db_dv) =
                    eval_bias_and_derivs(self.force_law.bias, length[0], velocity[0]);
                force_raw[0] = g * u + bias;
                d_force_d_ctrl[0][0] = g * du_dc;
                d_force_d_len[0][0] = db_dl;
                d_force_d_vel[0][0] = db_dv;
            }
            GainLaw::Affine { constant, kp, kv } => {
                let gain = constant + kp * length[0] + kv * velocity[0];
                let (u, du_dc) = if ad == 0 {
                    (ctrl_delayed[0], d_cd_d_c[0])
                } else {
                    (act_used[ad - 1], d_act_d_cd[ad - 1] * d_cd_d_c[0])
                };
                let (bias, db_dl, db_dv) =
                    eval_bias_and_derivs(self.force_law.bias, length[0], velocity[0]);
                force_raw[0] = gain * u + bias;
                d_force_d_ctrl[0][0] = gain * du_dc;
                d_force_d_len[0][0] = kp * u + db_dl;
                d_force_d_vel[0][0] = kv * u + db_dv;
            }
            GainLaw::Muscle(p) => {
                let gain = p.active_gain(length[0], velocity[0]);
                let dg_dl = p.active_gain_d_len(length[0], velocity[0]);
                let dg_dv = p.active_gain_d_vel(length[0], velocity[0]);
                let (u, du_dc) = if ad == 0 {
                    (ctrl_delayed[0], d_cd_d_c[0])
                } else {
                    (act_used[ad - 1], d_act_d_cd[ad - 1] * d_cd_d_c[0])
                };
                let (bias, db_dl, db_dv) =
                    eval_bias_and_derivs(self.force_law.bias, length[0], velocity[0]);
                force_raw[0] = gain * u + bias;
                d_force_d_ctrl[0][0] = gain * du_dc;
                d_force_d_len[0][0] = dg_dl * u + db_dl;
                d_force_d_vel[0][0] = dg_dv * u + db_dv;
            }
        }

        // Apply saturation boundary derivatives for `force_range`.
        let mut force_saturated = false;
        if let Some([lo, hi]) = self.force_range {
            if self.is_so3() {
                let norm = det::sqrt(
                    force_raw[0] * force_raw[0]
                        + force_raw[1] * force_raw[1]
                        + force_raw[2] * force_raw[2],
                );
                check_finite_num("SO(3) force norm", norm)?;
                if hi == 0.0 {
                    force_saturated = true;
                    d_force_d_ctrl = [[0.0; MAX_CTRL_DIM]; MAX_OUT_DIM];
                    d_force_d_len = [[0.0; MAX_OUT_DIM]; MAX_OUT_DIM];
                    d_force_d_vel = [[0.0; MAX_OUT_DIM]; MAX_OUT_DIM];
                } else if norm >= hi {
                    force_saturated = true;
                    let s = hi / norm;
                    let fh = [
                        force_raw[0] / norm,
                        force_raw[1] / norm,
                        force_raw[2] / norm,
                    ];
                    let proj = [
                        [
                            s * (1.0 - fh[0] * fh[0]),
                            -s * fh[0] * fh[1],
                            -s * fh[0] * fh[2],
                        ],
                        [
                            -s * fh[1] * fh[0],
                            s * (1.0 - fh[1] * fh[1]),
                            -s * fh[1] * fh[2],
                        ],
                        [
                            -s * fh[2] * fh[0],
                            -s * fh[2] * fh[1],
                            s * (1.0 - fh[2] * fh[2]),
                        ],
                    ];
                    let orig_c = d_force_d_ctrl;
                    let orig_l = d_force_d_len;
                    let orig_v = d_force_d_vel;
                    for r in 0..3 {
                        for c in 0..cd {
                            d_force_d_ctrl[r][c] = proj[r][0] * orig_c[0][c]
                                + proj[r][1] * orig_c[1][c]
                                + proj[r][2] * orig_c[2][c];
                        }
                        for k in 0..3 {
                            d_force_d_len[r][k] = proj[r][0] * orig_l[0][k]
                                + proj[r][1] * orig_l[1][k]
                                + proj[r][2] * orig_l[2][k];
                            d_force_d_vel[r][k] = proj[r][0] * orig_v[0][k]
                                + proj[r][1] * orig_v[1][k]
                                + proj[r][2] * orig_v[2][k];
                        }
                    }
                }
            } else if force_raw[0] <= lo || force_raw[0] >= hi {
                force_saturated = true;
                d_force_d_ctrl = [[0.0; MAX_CTRL_DIM]; MAX_OUT_DIM];
                d_force_d_len = [[0.0; MAX_OUT_DIM]; MAX_OUT_DIM];
                d_force_d_vel = [[0.0; MAX_OUT_DIM]; MAX_OUT_DIM];
            }
        }

        for r in 0..od {
            for c in 0..cd {
                check_finite_num("d_force_d_ctrl", d_force_d_ctrl[r][c])?;
            }
            for k in 0..od {
                check_finite_num("d_force_d_len", d_force_d_len[r][k])?;
                check_finite_num("d_force_d_vel", d_force_d_vel[r][k])?;
            }
        }

        Ok(ActuatorDerivatives {
            ctrl_dim: cd,
            out_dim: od,
            d_force_d_ctrl,
            d_force_d_len,
            d_force_d_vel,
            force_saturated,
            ctrl_saturated,
            act_saturated,
        })
    }

    /// Encode `state` into exact 64-bit words for durable snapshot persistence.
    pub fn encode_state_words(&self, state: &ActuatorState, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        let ad = self.act_dim();
        words.push(state.clock_s.hi.to_bits());
        words.push(state.clock_s.lo.to_bits());
        words.push(ad as u64);
        for &a in &state.act[..ad] {
            words.push(a.to_bits());
        }
        match &state.history {
            None => words.push(0),
            Some(buf) => {
                words.push(1);
                buf.encode_words(words);
            }
        }
        true
    }

    /// Decode a state image previously written by [`Self::encode_state_words`].
    #[must_use]
    pub fn decode_state_words(&self, words: &[u64]) -> Option<ActuatorState> {
        let ad = self.act_dim();
        if words.len() < 4 + ad {
            return None;
        }
        let clock_s = Dd {
            hi: f64::from_bits(words[0]),
            lo: f64::from_bits(words[1]),
        };
        if words[2] != ad as u64 {
            return None;
        }
        let mut act = [0.0; MAX_ACT_DIM];
        for (k, dst) in act[..ad].iter_mut().enumerate() {
            *dst = f64::from_bits(words[3 + k]);
        }
        let has_hist = words[3 + ad];
        let rest = &words[4 + ad..];
        let history = match (has_hist, self.delay) {
            (0, None) if rest.is_empty() => None,
            (1, Some(spec)) => Some(HistoryBuffer::decode_words(spec, rest).ok()?),
            _ => return None,
        };
        let state = ActuatorState {
            clock_s,
            act,
            history,
        };
        self.validate_state(&state).ok().map(|()| state)
    }

    /// Append stable parameter identity words characterizing this actuator.
    pub fn identity_words(&self, words: &mut Vec<u64>) {
        self.dyn_law.identity_words(words);
        self.force_law.identity_words(words);
        words.push(u64::from(self.act_early));
        push_opt_range(self.ctrl_range, words);
        push_opt_range(self.force_range, words);
        push_opt_f64(self.wrap_period, words);
        match self.delay {
            None => words.push(0),
            Some(spec) => {
                words.push(1);
                spec.identity_words(words);
            }
        }
    }

    fn scalar_act_range(&self) -> Option<[f64; 2]> {
        match self.dyn_law {
            ActivationDyn::Integrator { act_range }
            | ActivationDyn::Filter { act_range, .. }
            | ActivationDyn::FilterExact { act_range, .. } => act_range,
            ActivationDyn::Muscle(p) => Some(p.act_range),
            ActivationDyn::None | ActivationDyn::Pid { .. } => None,
        }
    }

    fn validate_step_inputs(
        &self,
        old: &ActuatorState,
        dt_s: f64,
        ctrl: &[f64],
        length: &[f64],
        velocity: &[f64],
    ) -> Result<(), ControlError> {
        self.validate_state(old)?;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(ControlError::InvalidSample {
                what: "actuator dt_s must be finite and strictly positive",
            });
        }
        if ctrl.len() != self.ctrl_dim() || ctrl.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "ctrl must match ctrl_dim and contain only finite values",
            });
        }
        if length.len() != self.out_dim() || length.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "length must match out_dim and contain only finite values",
            });
        }
        if velocity.len() != self.out_dim() || velocity.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "velocity must match out_dim and contain only finite values",
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Frozen Component v1 adapter (`#[cfg(feature = "component")]`)
// ---------------------------------------------------------------------------

/// Frozen `Component` v1 adapter placing any [`ActuatorSpec`] on the shared
/// composition kernel with exact [`PortTangent`] and durable [`StateIdentityCharterV2`].
///
/// Signal ports in order:
/// 0. `ctrl` (`signal_in`, width `spec.ctrl_dim()`)
/// 1. `length` (`signal_in`, width `spec.out_dim()`)
/// 2. `velocity` (`signal_in`, width `spec.out_dim()`)
/// 3. `force` (`signal_out`, width `spec.out_dim()`)
///
/// Because all ports are one-way signals, this component carries no physical
/// energy store (`stored_energy_j = 0.0`, `Receipt::lossless(0.0, 0.0)`);
/// mechanical work is booked at the plant effort source receiving `force`.
#[cfg(feature = "component")]
#[derive(Debug, Clone)]
pub struct GeneralActuatorComponent {
    spec: ActuatorSpec,
    ports: [PortSpec; 4],
}

#[cfg(feature = "component")]
impl GeneralActuatorComponent {
    /// Admit a validated [`ActuatorSpec`] onto the composition kernel.
    pub fn new(spec: ActuatorSpec) -> Result<Self, ControlError> {
        spec.validate()?;
        let ctrl_w = NonZeroUsize::new(spec.ctrl_dim()).ok_or(ControlError::InvalidParameter {
            what: "actuator ctrl_dim must be at least 1",
        })?;
        let out_w = NonZeroUsize::new(spec.out_dim()).ok_or(ControlError::InvalidParameter {
            what: "actuator out_dim must be at least 1",
        })?;
        Ok(Self {
            spec,
            ports: [
                PortSpec::signal_in(StableId::new("ctrl").expect("static actuator port"), ctrl_w),
                PortSpec::signal_in(
                    StableId::new("length").expect("static actuator port"),
                    out_w,
                ),
                PortSpec::signal_in(
                    StableId::new("velocity").expect("static actuator port"),
                    out_w,
                ),
                PortSpec::signal_out(StableId::new("force").expect("static actuator port"), out_w),
            ],
        })
    }

    /// Borrow the underlying [`ActuatorSpec`].
    #[must_use]
    pub const fn spec(&self) -> &ActuatorSpec {
        &self.spec
    }

    /// Convenience forwarder to [`ActuatorSpec::initial_state`].
    pub fn initial_state(&self) -> Result<ActuatorState, ControlError> {
        self.spec.initial_state()
    }

    /// Convenience forwarder to [`ActuatorSpec::initial_state_with_act`].
    pub fn initial_state_with_act(&self, act: &[f64]) -> Result<ActuatorState, ControlError> {
        self.spec.initial_state_with_act(act)
    }

    /// Convenience forwarder to [`ActuatorSpec::initial_state_with_history`].
    pub fn initial_state_with_history(
        &self,
        start_s: f64,
        act: &[f64],
        history: HistoryBuffer,
    ) -> Result<ActuatorState, ControlError> {
        self.spec.initial_state_with_history(start_s, act, history)
    }

    fn split_inputs<'a>(
        &self,
        inputs: &'a [f64],
    ) -> Result<(&'a [f64], &'a [f64], &'a [f64]), ControlError> {
        let cd = self.spec.ctrl_dim();
        let od = self.spec.out_dim();
        let expected = cd + 2 * od;
        if inputs.len() != expected {
            return Err(ControlError::InvalidSample {
                what: "actuator input vector width differs from ctrl_dim + 2 * out_dim",
            });
        }
        Ok((&inputs[..cd], &inputs[cd..cd + od], &inputs[cd + od..]))
    }
}

#[cfg(feature = "component")]
fn poll(cx: &Cx<'_>) -> Result<(), ControlError> {
    cx.checkpoint().map_err(|_| ControlError::Cancelled)
}

#[cfg(feature = "component")]
impl Component for GeneralActuatorComponent {
    type State = ActuatorState;
    type Error = ControlError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::actuators::GeneralActuatorComponent",
        state_family: "general-actuator",
        schema_grammar: "normalized double-double clock seconds; active activation slots act[0..act_dim] (unused slots zero); optional HistoryBuffer",
        codec_grammar: "u64 words: clock hi bits, clock lo bits, act_dim, act[0..act_dim] bits, has_history (0|1), optional HistoryBuffer words",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &ActuatorState) -> Result<f64, ControlError> {
        self.spec.validate_state(state)?;
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &ActuatorState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut ActuatorState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ControlError> {
        poll(cx)?;
        let (ctrl, length, velocity) = self.split_inputs(inputs)?;
        let od = self.spec.out_dim();
        if outputs.len() != od {
            return Err(ControlError::InvalidSample {
                what: "actuator output width differs from out_dim",
            });
        }
        let mut force_tmp = [0.0; MAX_OUT_DIM];
        self.spec
            .eval_step(old, dt_s, ctrl, length, velocity, new, &mut force_tmp[..od])?;
        poll(cx)?;
        outputs.copy_from_slice(&force_tmp[..od]);
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }

    fn encode_state(&self, state: &ActuatorState, words: &mut Vec<u64>) -> bool {
        self.spec.encode_state_words(state, words)
    }

    fn decode_state(&self, words: &[u64]) -> Option<ActuatorState> {
        self.spec.decode_state_words(words)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.spec.identity_words(words);
    }
}

#[cfg(feature = "component")]
impl PortTangent for GeneralActuatorComponent {
    fn jvp(
        &self,
        old: &ActuatorState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        let (ctrl, length, velocity) = self.split_inputs(inputs)?;
        let (d_ctrl, d_len, d_vel) = self.split_inputs(d_inputs)?;
        let od = self.spec.out_dim();
        let cd = self.spec.ctrl_dim();
        if d_outputs.len() != od || d_inputs.iter().any(|x| !x.is_finite()) {
            return Err(ControlError::InvalidSample {
                what: "finite actuator tangent directions and matching output width required",
            });
        }
        let deriv = self
            .spec
            .eval_derivatives(old, dt_s, ctrl, length, velocity)?;
        let mut out_tmp = [0.0; MAX_OUT_DIM];
        for r in 0..od {
            let mut sum = 0.0;
            for c in 0..cd {
                sum += deriv.d_force_d_ctrl[r][c] * d_ctrl[c];
            }
            for k in 0..od {
                sum += deriv.d_force_d_len[r][k] * d_len[k];
                sum += deriv.d_force_d_vel[r][k] * d_vel[k];
            }
            check_finite_num("actuator JVP", sum)?;
            out_tmp[r] = sum;
        }
        poll(cx)?;
        d_outputs.copy_from_slice(&out_tmp[..od]);
        Ok(())
    }

    fn vjp(
        &self,
        old: &ActuatorState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ControlError> {
        poll(cx)?;
        let (ctrl, length, velocity) = self.split_inputs(inputs)?;
        let cd = self.spec.ctrl_dim();
        let od = self.spec.out_dim();
        let expected_in = cd + 2 * od;
        if bar_outputs.len() != od
            || bar_inputs.len() != expected_in
            || bar_outputs.iter().any(|x| !x.is_finite())
        {
            return Err(ControlError::InvalidSample {
                what: "finite actuator cotangents and matching input width required",
            });
        }
        let deriv = self
            .spec
            .eval_derivatives(old, dt_s, ctrl, length, velocity)?;
        let mut bar_tmp = [0.0; MAX_CTRL_DIM + 2 * MAX_OUT_DIM];
        for c in 0..cd {
            let mut sum = 0.0;
            for r in 0..od {
                sum += deriv.d_force_d_ctrl[r][c] * bar_outputs[r];
            }
            check_finite_num("actuator VJP ctrl", sum)?;
            bar_tmp[c] = sum;
        }
        for k in 0..od {
            let mut sum_l = 0.0;
            let mut sum_v = 0.0;
            for r in 0..od {
                sum_l += deriv.d_force_d_len[r][k] * bar_outputs[r];
                sum_v += deriv.d_force_d_vel[r][k] * bar_outputs[r];
            }
            check_finite_num("actuator VJP length", sum_l)?;
            check_finite_num("actuator VJP velocity", sum_v)?;
            bar_tmp[cd + k] = sum_l;
            bar_tmp[cd + od + k] = sum_v;
        }
        poll(cx)?;
        bar_inputs.copy_from_slice(&bar_tmp[..expected_in]);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Internal helpers (zero allocation, no fused multiply-add, deterministic `fs_math::det`)
// ---------------------------------------------------------------------------

fn eval_bias(bias: BiasLaw, length: f64, velocity: f64) -> f64 {
    match bias {
        BiasLaw::None => 0.0,
        BiasLaw::Affine { constant, kp, kv } => constant + kp * length + kv * velocity,
        BiasLaw::Muscle(p) => p.passive_bias(length),
    }
}

fn eval_bias_and_derivs(bias: BiasLaw, length: f64, velocity: f64) -> (f64, f64, f64) {
    match bias {
        BiasLaw::None => (0.0, 0.0, 0.0),
        BiasLaw::Affine { constant, kp, kv } => (constant + kp * length + kv * velocity, kp, kv),
        BiasLaw::Muscle(p) => (p.passive_bias(length), p.passive_bias_d_len(length), 0.0),
    }
}

fn clamp_with_boundary(raw: f64, range: Option<[f64; 2]>) -> (f64, bool) {
    match range {
        Some([lo, hi]) => (raw.clamp(lo, hi), raw <= lo || raw >= hi),
        None => (raw, false),
    }
}

fn check_finite_param(what: &'static str, v: f64) -> Result<(), ControlError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(ControlError::InvalidParameter { what })
    }
}

fn check_finite_num(what: &'static str, v: f64) -> Result<(), ControlError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(ControlError::NumericalRange { what })
    }
}

fn validate_range(what: &'static str, [lo, hi]: [f64; 2]) -> Result<(), ControlError> {
    if lo.is_finite() && hi.is_finite() && lo <= hi {
        Ok(())
    } else {
        Err(ControlError::InvalidParameter { what })
    }
}

fn validate_opt_range(what: &'static str, range: Option<[f64; 2]>) -> Result<(), ControlError> {
    match range {
        Some(r) => validate_range(what, r),
        None => Ok(()),
    }
}

fn push_opt_f64(value: Option<f64>, words: &mut Vec<u64>) {
    match value {
        None => words.push(0),
        Some(v) => {
            words.push(1);
            words.push(v.to_bits());
        }
    }
}

fn push_opt_range(range: Option<[f64; 2]>, words: &mut Vec<u64>) {
    match range {
        None => words.push(0),
        Some([lo, hi]) => {
            words.push(1);
            words.push(lo.to_bits());
            words.push(hi.to_bits());
        }
    }
}

/// Zero-allocation readout of `hist` at `query_s` as if `(now_s, appended)` had
/// already been inserted at the newest end (`same_instant(now_s, newest)` overwrites).
fn virtual_read_appended<'a>(
    hist: &'a HistoryBuffer,
    now_s: f64,
    appended: &'a [f64],
    query_s: f64,
    out: &mut [f64],
) -> Result<(), ControlError> {
    let spec = hist.spec();
    let cap = spec.capacity();
    let retained = hist.retained();
    let newest = hist.newest_time_s();
    let overwrite = same_instant(now_s, newest);
    if !overwrite && now_s < newest {
        return Err(ControlError::InvalidSample {
            what: "actuator clock precedes newest retained history sample",
        });
    }
    let (len, drop) = if overwrite {
        (retained, 0usize)
    } else {
        ((retained + 1).min(cap), usize::from(hist.is_full()))
    };
    let time_of = |j: usize| -> f64 {
        if j + 1 == len {
            if overwrite { newest } else { now_s }
        } else {
            hist.sample(j + drop).expect("valid virtual slot").0
        }
    };
    let val_of = |j: usize| -> &'a [f64] {
        if j + 1 == len {
            appended
        } else {
            hist.sample(j + drop).expect("valid virtual slot").1
        }
    };

    let oldest = time_of(0);
    if query_s < oldest && !same_instant(query_s, oldest) {
        if len == cap {
            return Err(ControlError::InvalidSample {
                what: "delay reaches past the retained history; raise the capacity",
            });
        }
        out.copy_from_slice(val_of(0));
        return Ok(());
    }
    if query_s <= oldest || same_instant(query_s, oldest) {
        out.copy_from_slice(val_of(0));
        return Ok(());
    }
    let last_t = time_of(len - 1);
    if query_s >= last_t || same_instant(query_s, last_t) {
        out.copy_from_slice(val_of(len - 1));
        return Ok(());
    }

    let (mut lo, mut hi) = (0usize, len - 1);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if time_of(mid) < query_s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if same_instant(query_s, time_of(hi)) {
        out.copy_from_slice(val_of(hi));
        return Ok(());
    }
    if same_instant(query_s, time_of(hi - 1)) {
        out.copy_from_slice(val_of(hi - 1));
        return Ok(());
    }

    let lo = hi - 1;
    let (t_lo, t_hi) = (time_of(lo), time_of(hi));
    let (x_lo, x_hi) = (val_of(lo), val_of(hi));
    let dt = t_hi - t_lo;
    let alpha = (query_s - t_lo) / dt;
    match spec.interp() {
        HistoryInterp::ZeroOrderHold => out.copy_from_slice(x_lo),
        HistoryInterp::Linear => {
            for ((dst, &a), &b) in out.iter_mut().zip(x_lo).zip(x_hi) {
                *dst = a + alpha * (b - a);
            }
        }
        HistoryInterp::CubicHermite => {
            let a2 = alpha * alpha;
            let a3 = a2 * alpha;
            let h00 = 2.0 * a3 - 3.0 * a2 + 1.0;
            let h10 = a3 - 2.0 * a2 + alpha;
            let h01 = -2.0 * a3 + 3.0 * a2;
            let h11 = a3 - a2;
            let before = (lo > 0).then(|| (val_of(lo - 1), t_hi - time_of(lo - 1)));
            let after = (hi + 1 < len).then(|| (val_of(hi + 1), time_of(hi + 1) - t_lo));
            for (d, dst) in out.iter_mut().enumerate() {
                let m_lo = before.map_or(0.0, |(x, span)| (x_hi[d] - x[d]) / span);
                let m_hi = after.map_or(0.0, |(x, span)| (x[d] - x_lo[d]) / span);
                *dst = h00 * x_lo[d] + h10 * dt * m_lo + h01 * x_hi[d] + h11 * dt * m_hi;
            }
        }
    }
    if out.iter().any(|x| !x.is_finite()) {
        return Err(ControlError::NumericalRange {
            what: "interpolated delayed actuator control",
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal deterministic SO(3) math (keeps `fs-control` free of `fs-ga` dep)
// ---------------------------------------------------------------------------

fn canonical_quat(q: [f64; 4]) -> [f64; 4] {
    for &c in &q {
        if c > 0.0 {
            return q;
        }
        if c < 0.0 {
            return [-q[0], -q[1], -q[2], -q[3]];
        }
    }
    q
}

fn normalize_quat(q: [f64; 4]) -> Result<[f64; 4], ControlError> {
    let nsq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !(nsq.is_finite() && nsq > MIN_QUAT_NORM_SQ) {
        return Err(ControlError::InvalidSample {
            what: "SO(3) quaternion setpoint must be finite and nonzero",
        });
    }
    let inv = 1.0 / det::sqrt(nsq);
    Ok(canonical_quat([
        q[0] * inv,
        q[1] * inv,
        q[2] * inv,
        q[3] * inv,
    ]))
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn so3_exp_quat(phi: [f64; 3]) -> [f64; 4] {
    let t2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    let (w, s) = if t2 < SO3_SMALL_ANGLE_SQ {
        let t4 = t2 * t2;
        (1.0 - t2 / 8.0 + t4 / 384.0, 0.5 - t2 / 48.0 + t4 / 3840.0)
    } else {
        let t = det::sqrt(t2);
        let half = 0.5 * t;
        (det::cos(half), det::sin(half) / t)
    };
    canonical_quat([w, s * phi[0], s * phi[1], s * phi[2]])
}

fn so3_log_quat(q_in: [f64; 4]) -> [f64; 3] {
    let q = canonical_quat(q_in);
    let vn = det::sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    let s = if vn < f64::EPSILON {
        let iw = 1.0 / q[0];
        2.0 * (iw - vn * vn * iw * iw * iw / 3.0)
    } else {
        2.0 * det::atan2(vn, q[0]) / vn
    };
    [s * q[1], s * q[2], s * q[3]]
}

/// Geodesic difference `log(q_cur^{-1} * q_tgt)` (`mji_subQuat(q_tgt, q_cur)`).
fn so3_sub_quat(q_tgt: [f64; 4], q_cur: [f64; 4]) -> [f64; 3] {
    let q_cur_inv = [q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]];
    so3_log_quat(quat_mul(q_cur_inv, q_tgt))
}

fn hat3(w: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn so3_right_jac(phi: [f64; 3]) -> [[f64; 3]; 3] {
    let t2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    let w = hat3(phi);
    let w2 = mat3_mul(w, w);
    let (c1, c2) = if t2 < SO3_SMALL_ANGLE_SQ {
        let t4 = t2 * t2;
        (
            -0.5 + t2 / 24.0 - t4 / 720.0,
            1.0 / 6.0 - t2 / 120.0 + t4 / 5040.0,
        )
    } else {
        let t = det::sqrt(t2);
        (-(1.0 - det::cos(t)) / t2, (t - det::sin(t)) / (t2 * t))
    };
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let id = if r == c { 1.0 } else { 0.0 };
            out[r][c] = id + c1 * w[r][c] + c2 * w2[r][c];
        }
    }
    out
}

fn so3_right_jac_inv(phi: [f64; 3]) -> [[f64; 3]; 3] {
    let t2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    let w = hat3(phi);
    let w2 = mat3_mul(w, w);
    let c2 = if t2 < SO3_SMALL_ANGLE_SQ {
        let t4 = t2 * t2;
        1.0 / 12.0 + t2 / 720.0 + t4 / 30240.0
    } else {
        let t = det::sqrt(t2);
        let half = 0.5 * t;
        // Write `half * cos(half) / sin(half)` instead of `half / tan(half)` so
        // `t -> pi` (`sin(half) = 1`, `cos(half) = 0`) never divides by infinity.
        (1.0 - half * det::cos(half) / det::sin(half)) / t2
    };
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let id = if r == c { 1.0 } else { 0.0 };
            out[r][c] = id + 0.5 * w[r][c] + c2 * w2[r][c];
        }
    }
    out
}
