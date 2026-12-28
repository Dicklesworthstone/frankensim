//! State equations for RMS-domain dynamics: induction-motor speed and a
//! voltage regulator's taps (FE B-W2-ACNET-RMS.1, plan §6.11).
//!
//! A sequence of phasor network snapshots needs two things from a machine:
//! what it draws at its present state, and how that state moves. [`RmsMotor`]
//! reduces the seven flux and shaft states of
//! [`InductionMotor`] to the shaft speed, with
//! the windings at their steady state for the present slip `s`:
//!
//! ```text
//! Z(s) = R_s + j X_ls + j X_m || (R_r / s + j X_lr)
//! J dw/dt = T_e(s, V) - T_load(w) - D w
//! ```
//!
//! Stall is not declared here. It is what the equation does when the load's
//! torque stays above the motor's: the speed falls through the breakdown slip
//! to rest, and `Z(1)` is what the network then sees. A load torque opposes
//! motion, so it holds a rotor at rest and never drives it backwards.
//!
//! [`TapState`] is a step voltage regulator's relay: a band, a delay the
//! voltage must stay outside it, and one tap at the end of the delay.
//!
//! Nothing here integrates. The caller owns the network, the time steps and
//! the events; `fs-time` has the adaptive integrator.
//!
//! **Phasors.** This module and the network solver use RMS phasors with
//! `exp(+j w t)`. [`crate::harmonic`] uses peak phasors with `exp(-i w t)`, and
//! the flux model uses power-invariant axes. [`rms_from_peak`],
//! [`peak_from_rms`], [`alpha_beta_from_rms`] and [`rms_from_alpha_beta`] are
//! the only places that conjugate or scale.
//!
//! No claim: electromagnetic transients and their torque, an unbalanced
//! supply, saturation, deep-bar or double-cage rotors, temperature, or a
//! frequency other than the stated one.

use core::fmt;

use fs_math::c64::C64;
use fs_math::det;

use crate::circuit::induction::InductionMotor;

/// Why a machine or regulator state was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum RmsError {
    /// The data do not describe a machine or a control.
    Invalid {
        /// What is wrong with them.
        what: &'static str,
    },
    /// A query outside the range the data cover.
    OutOfDomain {
        /// The quantity.
        quantity: &'static str,
        /// Its value.
        value: f64,
        /// The range covered.
        range: [f64; 2],
    },
}

impl fmt::Display for RmsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { what } => write!(f, "{what}"),
            Self::OutOfDomain {
                quantity,
                value,
                range: [low, high],
            } => write!(f, "{quantity} {value:e} is outside {low:e} to {high:e}"),
        }
    }
}

impl std::error::Error for RmsError {}

pub(crate) fn invalid(what: &'static str) -> RmsError {
    RmsError::Invalid { what }
}

/// An RMS phasor with `exp(+j w t)` from a peak phasor with `exp(-i w t)`.
#[must_use]
pub fn rms_from_peak(peak: C64) -> C64 {
    peak.conj().scale(core::f64::consts::FRAC_1_SQRT_2)
}

/// The inverse of [`rms_from_peak`].
#[must_use]
pub fn peak_from_rms(rms: C64) -> C64 {
    rms.conj().scale(core::f64::consts::SQRT_2)
}

/// The power-invariant stator axes at `t = 0` of a balanced positive-sequence
/// set whose phase `a` has this RMS phasor: `sqrt(3)` times it, since the
/// three phases' `3 |V| |I|` is the axes' `|v| |i|`.
#[must_use]
pub fn alpha_beta_from_rms(rms: C64) -> [f64; 2] {
    let k = det::sqrt(3.0);
    [k * rms.re, k * rms.im]
}

/// The inverse of [`alpha_beta_from_rms`].
#[must_use]
pub fn rms_from_alpha_beta(axes: [f64; 2]) -> C64 {
    C64::new(axes[0], axes[1]).scale(1.0 / det::sqrt(3.0))
}

/// A load's torque against shaft speed: straight lines between stated points,
/// and nothing beyond the last one.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadTorque {
    points: Vec<[f64; 2]>,
}

impl LoadTorque {
    /// Points `[speed in rad/s, torque in N m]`, from rest, with rising speeds
    /// and no negative torque.
    pub fn new(points: Vec<[f64; 2]>) -> Result<Self, RmsError> {
        if points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("a load torque curve needs finite points"));
        }
        if points.len() < 2 || points[0][0] != 0.0 {
            return Err(invalid(
                "a load torque curve needs two or more points, the first at rest",
            ));
        }
        if points.windows(2).any(|w| w[0][0] >= w[1][0]) {
            return Err(invalid("a load torque curve needs rising speeds"));
        }
        if points.iter().any(|p| p[1] < 0.0) {
            return Err(invalid(
                "a negative load torque drives the shaft; this model has only a load",
            ));
        }
        Ok(Self { points })
    }

    /// The highest speed the curve covers, in rad/s.
    #[must_use]
    pub fn max_speed_rad_s(&self) -> f64 {
        self.points[self.points.len() - 1][0]
    }

    /// The torque at `speed`, in N m.
    pub fn at(&self, speed_rad_s: f64) -> Result<f64, RmsError> {
        interpolate(&self.points, speed_rad_s, "shaft speed (rad/s)")
    }
}

/// The value at `x` on straight lines between two or more points `[x, y]`
/// with rising `x`, and a refusal outside them.
pub(crate) fn interpolate(
    points: &[[f64; 2]],
    x: f64,
    quantity: &'static str,
) -> Result<f64, RmsError> {
    let range = [points[0][0], points[points.len() - 1][0]];
    if !(range[0]..=range[1]).contains(&x) {
        return Err(RmsError::OutOfDomain {
            quantity,
            value: x,
            range,
        });
    }
    let next = points.partition_point(|p| p[0] < x).max(1);
    let [[x0, y0], [x1, y1]] = [points[next - 1], points[next]];
    Ok(y0 + (y1 - y0) * ((x - x0) / (x1 - x0)))
}

/// The most torque a motor makes at one voltage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Breakdown {
    /// The slip where it makes it.
    pub slip: f64,
    /// That torque, in N m.
    pub torque_nm: f64,
}

/// An induction motor and its load, with the shaft speed as the only state.
#[derive(Debug, Clone, PartialEq)]
pub struct RmsMotor {
    stator: C64,
    magnetizing: C64,
    rotor_ohm: [f64; 2],
    synchronous_rad_s: f64,
    inertia_kg_m2: f64,
    drag_nm_s: f64,
    load: LoadTorque,
    /// `V_th / V` squared, and the Thevenin impedance behind the rotor.
    open_circuit_ratio_sq: f64,
    thevenin: C64,
}

impl RmsMotor {
    /// Reduce `model` at one supply frequency. Its stator is held still, and
    /// `load_inertia_kg_m2` turns with its rotor. The load curve must reach
    /// synchronous speed.
    pub fn reduce(
        model: &InductionMotor,
        angular_frequency_rad_s: f64,
        load_inertia_kg_m2: f64,
        load: LoadTorque,
    ) -> Result<Self, RmsError> {
        if model.magnetizing_curve().is_some() {
            return Err(invalid(
                "a saturable magnetizing law has no one circuit at every voltage",
            ));
        }
        let p = model.parameters();
        let w = angular_frequency_rad_s;
        if !(w.is_finite() && w > 0.0) {
            return Err(invalid("the supply frequency must be finite and positive"));
        }
        if !(load_inertia_kg_m2.is_finite() && load_inertia_kg_m2 >= 0.0) {
            return Err(invalid(
                "the load's inertia must be finite and not negative",
            ));
        }
        if !(p.rotor_resistance_ohm > 0.0 && p.magnetizing_inductance_h > 0.0) {
            return Err(invalid(
                "a motor needs a rotor resistance and a magnetizing inductance to make torque",
            ));
        }
        let synchronous_rad_s = w / f64::from(p.pole_pairs);
        if load.max_speed_rad_s() < synchronous_rad_s {
            return Err(invalid(
                "the load torque curve must reach synchronous speed",
            ));
        }
        let stator = C64::new(p.stator_resistance_ohm, w * p.stator_leakage_inductance_h);
        let magnetizing = C64::new(0.0, w * p.magnetizing_inductance_h);
        let ratio = magnetizing / (stator + magnetizing);
        let motor = Self {
            stator,
            magnetizing,
            rotor_ohm: [p.rotor_resistance_ohm, w * p.rotor_leakage_inductance_h],
            synchronous_rad_s,
            inertia_kg_m2: p.rotor_inertia_kg_m2 + load_inertia_kg_m2,
            drag_nm_s: p.bearing_drag_nm_s_per_rad,
            load,
            open_circuit_ratio_sq: ratio.norm_sq(),
            thevenin: ratio * stator,
        };
        let derived = [
            motor.open_circuit_ratio_sq,
            motor.thevenin.norm_sq(),
            motor.rotor_ohm[1],
            motor.inertia_kg_m2,
        ];
        if derived.iter().any(|v| !v.is_finite()) {
            return Err(invalid("the motor's circuit is not representable"));
        }
        Ok(motor)
    }

    /// The speed of the field, in rad/s of the shaft.
    #[must_use]
    pub fn synchronous_speed_rad_s(&self) -> f64 {
        self.synchronous_rad_s
    }

    /// The slip at a shaft speed: 1 at rest, 0 at synchronous speed.
    #[must_use]
    pub fn slip(&self, speed_rad_s: f64) -> f64 {
        (self.synchronous_rad_s - speed_rad_s) / self.synchronous_rad_s
    }

    /// The impedance of one phase at `slip`, in ohms; `impedance(1.0)` is a
    /// stalled motor's.
    #[must_use]
    pub fn impedance(&self, slip: f64) -> C64 {
        // Both arms times the slip, so synchronous speed needs no limit.
        let rotor = C64::new(self.rotor_ohm[0], slip * self.rotor_ohm[1]);
        self.stator + self.magnetizing * rotor / (rotor + self.magnetizing.scale(slip))
    }

    /// The current into phase `a` at the phase voltage `v`, both RMS.
    #[must_use]
    pub fn current(&self, slip: f64, v: C64) -> C64 {
        v / self.impedance(slip)
    }

    /// `[k, a, b, c]` of `T_e = k s / (a s^2 + b s + c)` at a phase voltage.
    fn torque_terms(&self, phase_v: f64) -> [f64; 4] {
        let [r, x] = self.rotor_ohm;
        let z = self.thevenin;
        [
            3.0 * self.open_circuit_ratio_sq * phase_v * phase_v * r / self.synchronous_rad_s,
            z.re * z.re + (z.im + x) * (z.im + x),
            2.0 * z.re * r,
            r * r,
        ]
    }

    /// The torque on the rotor at `slip` and a phase voltage in volts RMS.
    #[must_use]
    pub fn torque_nm(&self, slip: f64, phase_v: f64) -> f64 {
        let [k, a, b, c] = self.torque_terms(phase_v);
        k * slip / ((a * slip + b) * slip + c)
    }

    /// Where the motor makes its most torque at a phase voltage. The slip does
    /// not depend on the voltage, and exceeds 1 for a high rotor resistance.
    #[must_use]
    pub fn breakdown(&self, phase_v: f64) -> Breakdown {
        let [_, a, _, c] = self.torque_terms(phase_v);
        let slip = det::sqrt(c / a);
        Breakdown {
            slip,
            torque_nm: self.torque_nm(slip, phase_v),
        }
    }

    /// The torque against the motor at `speed`, with its bearing's drag, in N m.
    pub fn load_torque_nm(&self, speed_rad_s: f64) -> Result<f64, RmsError> {
        Ok(self.load.at(speed_rad_s)? + self.drag_nm_s * speed_rad_s)
    }

    /// The state equation: `dw/dt` in rad/s^2 at a shaft speed and a phase
    /// voltage in volts RMS. Zero at rest while the load's torque holds.
    pub fn acceleration_rad_s2(&self, speed_rad_s: f64, phase_v: f64) -> Result<f64, RmsError> {
        check_voltage(phase_v)?;
        let load = self.load_torque_nm(speed_rad_s)?;
        let net = self.torque_nm(self.slip(speed_rad_s), phase_v) - load;
        let held = speed_rad_s == 0.0 && net < 0.0;
        Ok(if held { 0.0 } else { net / self.inertia_kg_m2 })
    }

    /// The running speed at a constant phase voltage: the highest at which the
    /// torques balance, between synchronous speed and breakdown. `None` when
    /// the load exceeds the motor over that whole range.
    ///
    /// A small disturbance dies out there, because below breakdown the motor's
    /// torque rises with the slip faster than the load's where they first meet.
    pub fn steady_speed_rad_s(&self, phase_v: f64) -> Result<Option<f64>, RmsError> {
        check_voltage(phase_v)?;
        let [k, a, b, c] = self.torque_terms(phase_v);
        let ws = self.synchronous_rad_s;
        let end = self.breakdown(phase_v).slip.min(1.0);
        let net = |slip: f64| -> Result<f64, RmsError> {
            Ok(self.torque_nm(slip, phase_v) - self.load_torque_nm(ws * (1.0 - slip))?)
        };
        // Below breakdown the motor's torque is concave in the slip and the
        // load is straight between its points, so on each piece the net torque
        // is concave: it has at most one top, and before it at most one root.
        let mut knots = vec![0.0];
        let inner = self.load.points.iter().rev().map(|p| self.slip(p[0]));
        knots.extend(inner.filter(|s| *s > 0.0 && *s < end));
        knots.push(end);
        if net(0.0)? >= 0.0 {
            return Ok(Some(ws));
        }
        for piece in knots.windows(2) {
            let [low, mut high] = [piece[0], piece[1]];
            let load = |slip: f64| self.load_torque_nm(ws * (1.0 - slip));
            let load_slope = (load(high)? - load(low)?) / (high - low);
            let rising = |s: f64| {
                let d = (a * s + b) * s + c;
                k * (c - a * s * s) / (d * d) > load_slope
            };
            if net(high)? < 0.0 {
                // The top, if it is inside this piece.
                high = first_true(low, high, |s| Ok(!rising(s)))?;
                if net(high)? < 0.0 {
                    continue;
                }
            }
            let slip = first_true(low, high, |s| Ok(net(s)? >= 0.0))?;
            return Ok(Some(ws * (1.0 - slip)));
        }
        Ok(None)
    }
}

fn check_voltage(phase_v: f64) -> Result<(), RmsError> {
    if phase_v.is_finite() && phase_v >= 0.0 {
        Ok(())
    } else {
        Err(invalid("a phase voltage must be finite and not negative"))
    }
}

/// The least value in `(low, high]` where `test` holds, by bisection to
/// adjacent numbers; `high` when it holds nowhere before.
fn first_true(
    mut low: f64,
    mut high: f64,
    mut test: impl FnMut(f64) -> Result<bool, RmsError>,
) -> Result<f64, RmsError> {
    loop {
        let middle = low + 0.5 * (high - low);
        if middle <= low || middle >= high {
            return Ok(high);
        }
        if test(middle)? {
            high = middle;
        } else {
            low = middle;
        }
    }
}

/// A step voltage regulator's control. Every field is the caller's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TapControl {
    /// The lowest tap.
    pub tap_min: i32,
    /// The highest tap.
    pub tap_max: i32,
    /// The centre of the relay's band, in volts.
    pub setpoint_v: f64,
    /// The width of the whole band, in volts.
    pub bandwidth_v: f64,
    /// How long the voltage must stay outside the band, on one side, before
    /// the first tap, in seconds.
    pub delay_s: f64,
    /// The same for each further tap while it stays there.
    pub repeat_delay_s: f64,
}

/// The way a tap moves the regulated voltage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapMove {
    /// One tap up.
    Raise,
    /// One tap down.
    Lower,
}

/// What [`TapState::advance`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TapAdvance {
    /// The time that passed, in seconds: the whole step, or up to the tap.
    pub elapsed_s: f64,
    /// The tap that ended it.
    pub moved: Option<TapMove>,
}

/// A regulator's tap and its relay's timer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TapState {
    control: TapControl,
    tap: i32,
    /// The side the voltage is out on, the time it has been, and the delay
    /// that applies.
    timing: Option<(TapMove, f64, f64)>,
}

impl TapState {
    /// A regulator at `tap` with its timer at zero.
    pub fn new(control: TapControl, tap: i32) -> Result<Self, RmsError> {
        let c = control;
        let positive = [c.setpoint_v, c.bandwidth_v, c.delay_s, c.repeat_delay_s];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(invalid(
                "a regulator's set point, bandwidth and delays must be finite and positive",
            ));
        }
        if !(c.tap_min..=c.tap_max).contains(&tap) {
            return Err(invalid("a regulator's tap must lie in its range"));
        }
        Ok(Self {
            control,
            tap,
            timing: None,
        })
    }

    /// The present tap.
    #[must_use]
    pub fn tap(&self) -> i32 {
        self.tap
    }

    /// The tap change a relay voltage asks for. `None` in the band, whose
    /// edges belong to it, and at the limit that stops the change.
    #[must_use]
    pub fn wanted(&self, relay_v: f64) -> Option<TapMove> {
        let c = &self.control;
        let half = 0.5 * c.bandwidth_v;
        if relay_v < c.setpoint_v - half && self.tap < c.tap_max {
            Some(TapMove::Raise)
        } else if relay_v > c.setpoint_v + half && self.tap > c.tap_min {
            Some(TapMove::Lower)
        } else {
            None
        }
    }

    /// The side, time out and delay that apply at a relay voltage: a change of
    /// side, or a return to the band, starts the timer again.
    fn timing_at(&self, relay_v: f64) -> Option<(TapMove, f64, f64)> {
        let side = self.wanted(relay_v)?;
        let running = self.timing.filter(|(was, _, _)| *was == side);
        Some(running.unwrap_or((side, 0.0, self.control.delay_s)))
    }

    /// The time to the next tap if the relay voltage stays as it is, in
    /// seconds; `None` when it asks for none.
    pub fn time_to_tap_s(&self, relay_v: f64) -> Result<Option<f64>, RmsError> {
        check_voltage(relay_v)?;
        Ok(self.timing_at(relay_v).map(|(_, out, delay)| delay - out))
    }

    /// Hold the relay voltage for up to `duration_s`. A tap ends the step
    /// early, because it changes the voltage.
    pub fn advance(&mut self, relay_v: f64, duration_s: f64) -> Result<TapAdvance, RmsError> {
        check_voltage(relay_v)?;
        if !(duration_s.is_finite() && duration_s >= 0.0) {
            return Err(invalid("a time step must be finite and not negative"));
        }
        let mut done = TapAdvance {
            elapsed_s: duration_s,
            moved: None,
        };
        self.timing = self.timing_at(relay_v);
        if let Some((side, out, delay)) = &mut self.timing {
            let left = *delay - *out;
            if duration_s < left {
                *out += duration_s;
            } else {
                self.tap += match side {
                    TapMove::Raise => 1,
                    TapMove::Lower => -1,
                };
                done = TapAdvance {
                    elapsed_s: left,
                    moved: Some(*side),
                };
                (*out, *delay) = (0.0, self.control.repeat_delay_s);
            }
        }
        Ok(done)
    }
}
