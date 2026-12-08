//! Millard et al. (2013) muscle activation dynamics and active/passive fiber
//! force-length / force-velocity curves with exact analytical derivatives.
//!
//! Follows MuJoCo 4.1.1 (`engine_util_misc.c:1462-1604`,
//! `engine_derivative.c:1176-1337`, `user_api.cc:1867-1919`):
//! - Asymmetric activation / deactivation timescales:
//!   `tau_act = t_a * (0.5 + 1.5 * a_clamp)`,
//!   `tau_deact = t_d / (0.5 + 1.5 * a_clamp)` with optional quintic `C^2`
//!   sigmoid transition of width `tau_smooth`.
//! - Piecewise-quadratic `C^1` active force-length curve `FL(L)` with
//!   `FL(1) = 1` and support `[lmin, lmax]`.
//! - Piecewise-quadratic `C^1` force-velocity curve `FV(V)` with `FV(-1) = 0`,
//!   `FV(0) = 1`, and eccentric plateau `FV(V >= fvmax - 1) = fvmax`.
//! - Half-quadratic-to-linear passive parallel elastic fiber bias `FP(L)`.
//! - Explicit `peak_force_n` or automatic `scale / acc0` peak force scaling.

use crate::ControlError;

/// Floor guarding timescale and range denominators against division by zero
/// (matches MuJoCo `mjMINVAL = 1e-15`).
pub const MIN_MUSCLE_VALUE: f64 = 1.0e-15;

/// Quintic `C^2` smoothstep sigmoid `6 x^5 - 15 x^4 + 10 x^3` clamped to `[0, 1]`.
///
/// Satisfies `f(0) = f'(0) = f''(0) = 0`, `f(1) = 1`, `f'(1) = f''(1) = 0`
/// (`mju_sigmoid`, `engine_util_misc.c:2808-2820`).
#[must_use]
pub fn quintic_sigmoid(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)
}

/// Exact first derivative `30 x^2 (1 - x)^2` of [`quintic_sigmoid`], zero
/// outside `(0, 1)`.
#[must_use]
pub fn quintic_sigmoid_deriv(x: f64) -> f64 {
    if x <= 0.0 || x >= 1.0 {
        return 0.0;
    }
    let one_minus_x = 1.0 - x;
    30.0 * x * x * one_minus_x * one_minus_x
}

/// Millard et al. (2013) asymmetric activation dynamics parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuscleDynParams {
    /// Base activation time constant `t_a` `[s]` (`>= 0`, default `0.01`).
    pub tau_act_s: f64,
    /// Base deactivation time constant `t_d` `[s]` (`>= 0`, default `0.04`).
    pub tau_deact_s: f64,
    /// Optional quintic-sigmoid transition width (`>= 0`, `0.0` = hard switch).
    pub tau_smooth: f64,
    /// Activation clamp interval (default `[0.0, 1.0]`).
    pub act_range: [f64; 2],
}

impl Default for MuscleDynParams {
    fn default() -> Self {
        Self {
            tau_act_s: 0.01,
            tau_deact_s: 0.04,
            tau_smooth: 0.0,
            act_range: [0.0, 1.0],
        }
    }
}

impl MuscleDynParams {
    /// Construct and validate activation dynamics parameters with default
    /// `act_range = [0.0, 1.0]`.
    pub fn new(tau_act_s: f64, tau_deact_s: f64, tau_smooth: f64) -> Result<Self, ControlError> {
        let params = Self {
            tau_act_s,
            tau_deact_s,
            tau_smooth,
            act_range: [0.0, 1.0],
        };
        params.validate()?;
        Ok(params)
    }

    /// Override `act_range` after validating `lower <= upper` and finiteness.
    pub fn with_act_range(mut self, act_range: [f64; 2]) -> Result<Self, ControlError> {
        self.act_range = act_range;
        self.validate()?;
        Ok(self)
    }

    /// Validate all parameter bounds and finiteness.
    pub fn validate(&self) -> Result<(), ControlError> {
        if !(self.tau_act_s.is_finite() && self.tau_act_s >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "muscle tau_act_s must be finite and nonnegative",
            });
        }
        if !(self.tau_deact_s.is_finite() && self.tau_deact_s >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "muscle tau_deact_s must be finite and nonnegative",
            });
        }
        if !(self.tau_smooth.is_finite() && self.tau_smooth >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "muscle tau_smooth must be finite and nonnegative",
            });
        }
        if !(self.act_range[0].is_finite()
            && self.act_range[1].is_finite()
            && self.act_range[0] <= self.act_range[1])
        {
            return Err(ControlError::InvalidParameter {
                what: "muscle act_range must be finite with lower <= upper",
            });
        }
        Ok(())
    }

    /// Instantaneous activation and deactivation timescales `(tau_act, tau_deact)` `[s]`
    /// at current activation `act` (`act` clamped to `[0, 1]`).
    #[must_use]
    pub fn timescales(&self, act: f64) -> (f64, f64) {
        let act_clamp = act.clamp(0.0, 1.0);
        let factor = 0.5 + 1.5 * act_clamp;
        (self.tau_act_s * factor, self.tau_deact_s / factor)
    }

    /// Blended effective timescale `[s]` for excess excitation `dctrl = u_clamp - act`
    /// (`mju_muscleDynamicsTimescale`).
    #[must_use]
    pub fn effective_timescale(&self, dctrl: f64, act: f64) -> f64 {
        let (tau_act, tau_deact) = self.timescales(act);
        if self.tau_smooth < MIN_MUSCLE_VALUE {
            if dctrl > 0.0 { tau_act } else { tau_deact }
        } else {
            let x = dctrl / self.tau_smooth + 0.5;
            tau_deact + (tau_act - tau_deact) * quintic_sigmoid(x)
        }
    }

    /// Time derivative `da/dt` (`mju_muscleDynamics`, `engine_util_misc.c:1587-1604`).
    #[must_use]
    pub fn activation_rate(&self, ctrl: f64, act: f64) -> f64 {
        let ctrl_clamp = ctrl.clamp(0.0, 1.0);
        let dctrl = ctrl_clamp - act;
        let tau = self.effective_timescale(dctrl, act).max(MIN_MUSCLE_VALUE);
        dctrl / tau
    }

    /// Exact partial derivative `d(da/dt) / d(ctrl)`, zero when `ctrl` is
    /// clamped at or outside `[0, 1]` and including the quintic-sigmoid
    /// quotient term when `tau_smooth >= MIN_MUSCLE_VALUE`.
    #[must_use]
    pub fn activation_rate_d_ctrl(&self, ctrl: f64, act: f64) -> f64 {
        if ctrl <= 0.0 || ctrl >= 1.0 {
            return 0.0;
        }
        let (tau_act, tau_deact) = self.timescales(act);
        let dctrl = ctrl - act;
        if self.tau_smooth < MIN_MUSCLE_VALUE {
            let tau = if dctrl > 0.0 { tau_act } else { tau_deact };
            return 1.0 / tau.max(MIN_MUSCLE_VALUE);
        }
        let x = dctrl / self.tau_smooth + 0.5;
        let tau_raw = tau_deact + (tau_act - tau_deact) * quintic_sigmoid(x);
        if tau_raw <= MIN_MUSCLE_VALUE {
            return 1.0 / MIN_MUSCLE_VALUE;
        }
        let dtau_dctrl = (tau_act - tau_deact) * quintic_sigmoid_deriv(x) / self.tau_smooth;
        (tau_raw - dctrl * dtau_dctrl) / (tau_raw * tau_raw)
    }

    /// Append stable parameter identity words for durable snapshot checking.
    pub fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend(
            [
                self.tau_act_s,
                self.tau_deact_s,
                self.tau_smooth,
                self.act_range[0],
                self.act_range[1],
            ]
            .map(f64::to_bits),
        );
    }
}

/// Millard-style active & passive muscle fiber force curve parameters.
///
/// Defaults match MuJoCo 4.1.1 (`mjs_setToMuscle`, `user_api.cc:1883-1891`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuscleForceParams {
    /// Normalized operating length range `[r_min, r_max]` corresponding to `length_range`
    /// (default `[0.75, 1.05]`).
    pub range: [f64; 2],
    /// Physical actuator length range `[l_lo, l_hi]` used to compute `L0`
    /// (default `[0.75, 1.05]`, giving `L0 = 1.0`).
    pub length_range: [f64; 2],
    /// Explicit peak isometric force `F0 >= 0` `[N]`. When `None`, `F0 = scale / acc0`.
    pub peak_force_n: Option<f64>,
    /// Automatic force-scaling numerator when `peak_force_n` is `None` (default `200.0`).
    pub scale: f64,
    /// Transmission `qpos0` acceleration norm `||M^{-1} J^T||_2` used when
    /// `peak_force_n` is `None` (default `1.0`).
    pub acc0: f64,
    /// Lower zero-force normalized fiber length `lmin` in `(0, 1)` (default `0.5`).
    pub lmin: f64,
    /// Upper zero-force normalized fiber length `lmax > 1` (default `1.6`).
    pub lmax: f64,
    /// Maximum normalized shortening velocity `vmax > 0` `[L0/s]` (default `1.5`).
    pub vmax: f64,
    /// Passive parallel elastic force scale at `lmax` (`>= 0`, default `1.3`).
    pub fpmax: f64,
    /// Maximum eccentric force-velocity multiplier (`>= 1.0`, default `1.2`).
    pub fvmax: f64,
}

impl Default for MuscleForceParams {
    fn default() -> Self {
        Self {
            range: [0.75, 1.05],
            length_range: [0.75, 1.05],
            peak_force_n: None,
            scale: 200.0,
            acc0: 1.0,
            lmin: 0.5,
            lmax: 1.6,
            vmax: 1.5,
            fpmax: 1.3,
            fvmax: 1.2,
        }
    }
}

impl MuscleForceParams {
    /// Validate every curve bound and ensure finite peak force and `L0`.
    pub fn validate(&self) -> Result<(), ControlError> {
        if !(self.range[0].is_finite()
            && self.range[1].is_finite()
            && self.range[0] > 0.0
            && self.range[0] < self.range[1])
        {
            return Err(ControlError::InvalidParameter {
                what: "muscle normalized range requires 0 < range[0] < range[1]",
            });
        }
        if !(self.length_range[0].is_finite()
            && self.length_range[1].is_finite()
            && self.length_range[0] < self.length_range[1])
        {
            return Err(ControlError::InvalidParameter {
                what: "muscle length_range requires finite length_range[0] < length_range[1]",
            });
        }
        match self.peak_force_n {
            Some(f) if f.is_finite() && f >= 0.0 => {}
            Some(_) => {
                return Err(ControlError::InvalidParameter {
                    what: "muscle peak_force_n must be finite and nonnegative",
                });
            }
            None => {
                if !(self.scale.is_finite() && self.scale >= 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "muscle scale must be finite and nonnegative",
                    });
                }
                if !(self.acc0.is_finite() && self.acc0 > 0.0) {
                    return Err(ControlError::InvalidParameter {
                        what: "muscle acc0 must be finite and strictly positive for auto peak force",
                    });
                }
                let auto_force = self.scale / self.acc0.max(MIN_MUSCLE_VALUE);
                if !auto_force.is_finite() {
                    return Err(ControlError::NumericalRange {
                        what: "muscle auto peak force scale / acc0",
                    });
                }
            }
        }
        if !(self.lmin.is_finite() && self.lmin > 0.0 && self.lmin < 1.0) {
            return Err(ControlError::InvalidParameter {
                what: "muscle lmin must lie strictly in (0, 1)",
            });
        }
        if !(self.lmax.is_finite() && self.lmax > 1.0) {
            return Err(ControlError::InvalidParameter {
                what: "muscle lmax must be finite and > 1",
            });
        }
        if !(self.vmax.is_finite() && self.vmax > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "muscle vmax must be finite and > 0",
            });
        }
        if !(self.fpmax.is_finite() && self.fpmax >= 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "muscle fpmax must be finite and >= 0",
            });
        }
        if !(self.fvmax.is_finite() && self.fvmax >= 1.0) {
            return Err(ControlError::InvalidParameter {
                what: "muscle fvmax must be finite and >= 1",
            });
        }
        let l0 = self.optimum_length();
        if !(l0.is_finite() && l0 > 0.0) || !(l0 * self.vmax).is_finite() {
            return Err(ControlError::NumericalRange {
                what: "muscle optimum length L0",
            });
        }
        Ok(())
    }

    /// Resolved peak isometric force `F0` `[N]` (`peak_force_n` or `scale / acc0`).
    #[must_use]
    pub fn effective_peak_force(&self) -> f64 {
        match self.peak_force_n {
            Some(f) => f,
            None => self.scale / self.acc0.max(MIN_MUSCLE_VALUE),
        }
    }

    /// Optimal fiber length `L0 = (length_range[1] - length_range[0]) / (range[1] - range[0])`.
    #[must_use]
    pub fn optimum_length(&self) -> f64 {
        (self.length_range[1] - self.length_range[0])
            / (self.range[1] - self.range[0]).max(MIN_MUSCLE_VALUE)
    }

    /// Normalized muscle fiber length `L = range[0] + (len - length_range[0]) / L0`.
    #[must_use]
    pub fn normalize_length(&self, len: f64) -> f64 {
        let l0 = self.optimum_length().max(MIN_MUSCLE_VALUE);
        self.range[0] + (len - self.length_range[0]) / l0
    }

    /// Normalized muscle fiber velocity `V = vel / (L0 * vmax)`.
    #[must_use]
    pub fn normalize_velocity(&self, vel: f64) -> f64 {
        let denom = (self.optimum_length() * self.vmax).max(MIN_MUSCLE_VALUE);
        vel / denom
    }

    /// Active muscle gain `-F0 * FL(L) * FV(V)` (`mju_muscleGain`, negative = pulling).
    #[must_use]
    pub fn active_gain(&self, len: f64, vel: f64) -> f64 {
        let force = self.effective_peak_force();
        let l = self.normalize_length(len);
        let v = self.normalize_velocity(vel);
        let fl = force_length(l, self.lmin, self.lmax);
        let fv = force_velocity(v, self.fvmax);
        -force * fl * fv
    }

    /// Exact partial derivative `d(active_gain) / d(len)` (`mjd_muscleGain_len`).
    #[must_use]
    pub fn active_gain_d_len(&self, len: f64, vel: f64) -> f64 {
        let force = self.effective_peak_force();
        let l0 = self.optimum_length().max(MIN_MUSCLE_VALUE);
        let l = self.range[0] + (len - self.length_range[0]) / l0;
        let v = vel / (l0 * self.vmax).max(MIN_MUSCLE_VALUE);
        let dfl = force_length_deriv(l, self.lmin, self.lmax);
        let fv = force_velocity(v, self.fvmax);
        -force * dfl * fv / l0
    }

    /// Exact partial derivative `d(active_gain) / d(vel)` (`mjd_muscleGain_vel`).
    #[must_use]
    pub fn active_gain_d_vel(&self, len: f64, vel: f64) -> f64 {
        let force = self.effective_peak_force();
        let l0 = self.optimum_length().max(MIN_MUSCLE_VALUE);
        let l = self.range[0] + (len - self.length_range[0]) / l0;
        let denom = (l0 * self.vmax).max(MIN_MUSCLE_VALUE);
        let v = vel / denom;
        let fl = force_length(l, self.lmin, self.lmax);
        let dfv = force_velocity_deriv(v, self.fvmax);
        -force * fl * dfv / denom
    }

    /// Passive elastic muscle bias `-F0 * FP(L)` (`mju_muscleBias`, negative = pulling).
    #[must_use]
    pub fn passive_bias(&self, len: f64) -> f64 {
        let force = self.effective_peak_force();
        let l = self.normalize_length(len);
        -force * passive_force_length(l, self.lmax, self.fpmax)
    }

    /// Exact partial derivative `d(passive_bias) / d(len)` (`mjd_muscleBias_len`).
    #[must_use]
    pub fn passive_bias_d_len(&self, len: f64) -> f64 {
        let force = self.effective_peak_force();
        let l0 = self.optimum_length().max(MIN_MUSCLE_VALUE);
        let l = self.range[0] + (len - self.length_range[0]) / l0;
        -force * passive_force_length_deriv(l, self.lmax, self.fpmax) / l0
    }

    /// Append stable parameter identity words for durable snapshot checking.
    pub fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend(
            [
                self.range[0],
                self.range[1],
                self.length_range[0],
                self.length_range[1],
                self.peak_force_n.unwrap_or(-1.0),
                self.scale,
                self.acc0,
                self.lmin,
                self.lmax,
                self.vmax,
                self.fpmax,
                self.fvmax,
            ]
            .map(f64::to_bits),
        );
        words.push(u64::from(self.peak_force_n.is_some()));
    }
}

/// Normalized active force-length curve `FL(L)` (`mju_muscleGainLength`).
///
/// Zero outside `[lmin, lmax]`, peaks at `FL(1.0) = 1.0`, `C^1` continuous.
#[must_use]
pub fn force_length(length: f64, lmin: f64, lmax: f64) -> f64 {
    if lmin <= length && length <= lmax {
        let a = 0.5 * (lmin + 1.0);
        let b = 0.5 * (1.0 + lmax);
        if length <= a {
            let x = (length - lmin) / (a - lmin).max(MIN_MUSCLE_VALUE);
            0.5 * x * x
        } else if length <= 1.0 {
            let x = (1.0 - length) / (1.0 - a).max(MIN_MUSCLE_VALUE);
            1.0 - 0.5 * x * x
        } else if length <= b {
            let x = (length - 1.0) / (b - 1.0).max(MIN_MUSCLE_VALUE);
            1.0 - 0.5 * x * x
        } else {
            let x = (lmax - length) / (lmax - b).max(MIN_MUSCLE_VALUE);
            0.5 * x * x
        }
    } else {
        0.0
    }
}

/// Exact derivative `d(FL)/dL` of [`force_length`] (`mjd_muscleGainLength`).
#[must_use]
pub fn force_length_deriv(length: f64, lmin: f64, lmax: f64) -> f64 {
    if lmin <= length && length <= lmax {
        let a = 0.5 * (lmin + 1.0);
        let b = 0.5 * (1.0 + lmax);
        if length <= a {
            let span = (a - lmin).max(MIN_MUSCLE_VALUE);
            ((length - lmin) / span) / span
        } else if length <= 1.0 {
            let span = (1.0 - a).max(MIN_MUSCLE_VALUE);
            ((1.0 - length) / span) / span
        } else if length <= b {
            let span = (b - 1.0).max(MIN_MUSCLE_VALUE);
            -((length - 1.0) / span) / span
        } else {
            let span = (lmax - b).max(MIN_MUSCLE_VALUE);
            -((lmax - length) / span) / span
        }
    } else {
        0.0
    }
}

/// Normalized active force-velocity curve `FV(V)` (`C^1` at `V = -1, 0, fvmax - 1`).
///
/// Concentric shortening (`V < 0`): `(V + 1)^2` for `-1 <= V <= 0`, `0` below `-1`.
/// Isometric (`V = 0`): `FV(0) = 1.0`.
/// Eccentric lengthening (`V > 0`): `fvmax - (y - V)^2 / y` up to `y = fvmax - 1`,
/// saturating at `fvmax`.
#[must_use]
pub fn force_velocity(vel: f64, fvmax: f64) -> f64 {
    let y = fvmax - 1.0;
    if vel <= -1.0 {
        0.0
    } else if vel <= 0.0 {
        let t = vel + 1.0;
        t * t
    } else if y > 0.0 && vel <= y {
        let d = y - vel;
        fvmax - (d * d) / y.max(MIN_MUSCLE_VALUE)
    } else {
        fvmax
    }
}

/// Exact derivative `d(FV)/dV` of [`force_velocity`].
#[must_use]
pub fn force_velocity_deriv(vel: f64, fvmax: f64) -> f64 {
    let y = fvmax - 1.0;
    if vel <= -1.0 {
        0.0
    } else if vel <= 0.0 {
        2.0 * (vel + 1.0)
    } else if y > 0.0 && vel <= y {
        2.0 * (y - vel) / y.max(MIN_MUSCLE_VALUE)
    } else {
        0.0
    }
}

/// Normalized passive parallel elastic fiber curve `FP(L)` (`>= 0`).
///
/// Zero for `L <= 1`, half-quadratic on `[1, 0.5 * (1 + lmax)]`, linear beyond.
#[must_use]
pub fn passive_force_length(length: f64, lmax: f64, fpmax: f64) -> f64 {
    let b = 0.5 * (1.0 + lmax);
    if length <= 1.0 {
        0.0
    } else if length <= b {
        let x = (length - 1.0) / (b - 1.0).max(MIN_MUSCLE_VALUE);
        fpmax * 0.5 * x * x
    } else {
        let x = (length - b) / (b - 1.0).max(MIN_MUSCLE_VALUE);
        fpmax * (0.5 + x)
    }
}

/// Exact derivative `d(FP)/dL` of [`passive_force_length`].
#[must_use]
pub fn passive_force_length_deriv(length: f64, lmax: f64, fpmax: f64) -> f64 {
    let b = 0.5 * (1.0 + lmax);
    let span = (b - 1.0).max(MIN_MUSCLE_VALUE);
    if length <= 1.0 {
        0.0
    } else if length <= b {
        fpmax * ((length - 1.0) / span) / span
    } else {
        fpmax / span
    }
}
