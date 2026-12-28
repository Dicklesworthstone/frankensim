//! A generator set in the RMS domain: the wound-field machine with its voltage
//! regulator, its governor and its shaft (FE B-W2-ACNET-RMS.2, plan §6.11).
//!
//! [`WoundFieldMachine`] leaves two inputs open. The regulator sets the field
//! voltage `E` from the terminal voltage, and the governor sets the shaft torque
//! from the speed:
//!
//! ```text
//! T_e dE/dt = clamp(K (V_set - |V|) + r, 0, E_max s(|V|)) - E
//!     dr/dt = K_i (V_set - |V|) g
//! T_g dM/dt = clamp((w_0 - w) / R, 0, M_max) - M
//!   J dw/dt = M - M_load
//! ```
//!
//! `s` is [`Excitation::supply_ratio`]: a shunt machine's field ceiling falls
//! with its own terminal voltage, a PMG or AREP machine's does not. `r` stops
//! while the clamp holds the field and the error would push it further: `g` is
//! 1 up to the clamp and falls in a straight line to 0 over [`WINDUP_BAND`] of
//! the ceiling past it, where the field is the clamp's all the same. A jump in
//! `dr/dt` at the clamp itself would stop an adaptive step where the state
//! slides along the clamp as the error eases.
//!
//! As in [`crate::rms`], nothing here integrates. The caller owns the network,
//! the time steps and the events.
//!
//! No claim: a regulator that lowers its set voltage at low speed, the engine's
//! turbocharger and fuel limits beyond one lag and one ceiling, an unbalanced
//! load, and what [`crate::wound_field`] leaves out, among it the change of the
//! reactances and of `E` with speed.
//!
//! [`Excitation::supply_ratio`]: crate::wound_field::Excitation::supply_ratio

use fs_math::c64::C64;

use crate::rms::{RmsError, invalid};
use crate::wound_field::{WoundFieldMachine, WoundFieldState};

/// How far past either clamp, as a share of the ceiling, the regulator's
/// integral part slows to a stop.
pub const WINDUP_BAND: f64 = 1e-3;

/// The voltage regulator and the exciter it drives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoltageRegulator {
    /// The phase voltage it holds, in volts RMS.
    pub set_phase_v: f64,
    /// `K`: field volts per volt of error.
    pub gain: f64,
    /// `K_i`: field volts per volt of error and second; above zero, or the set
    /// voltage is not held.
    pub integral_per_s: f64,
    /// `T_e`: the exciter's lag, in seconds.
    pub exciter_time_s: f64,
    /// `E_max`: the most field voltage at the exciter's rated supply, in
    /// open-circuit phase volts.
    pub ceiling_v: f64,
}

/// The governor and the engine it drives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Governor {
    /// `w_0`: the shaft speed without load, in rad/s.
    pub no_load_rad_s: f64,
    /// `R`: the fall of the speed with torque, in rad/s per N m; above zero.
    pub droop_rad_s_per_nm: f64,
    /// `T_g`: the engine's lag, in seconds.
    pub time_constant_s: f64,
    /// `M_max`: the most torque, in N m.
    pub max_torque_nm: f64,
}

/// What a generator set remembers. [`Genset::rates`] gives the same fields per
/// second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GensetState {
    /// The rotor's currents.
    pub rotor: WoundFieldState,
    /// `E`, in open-circuit phase volts.
    pub field_v: f64,
    /// `r`, the regulator's integral part, in the same.
    pub reset_v: f64,
    /// `w`, the shaft's speed, in rad/s.
    pub speed_rad_s: f64,
    /// `M`, the engine's torque, in N m.
    pub shaft_nm: f64,
}

/// A generator set with admitted controls.
#[derive(Debug, Clone, PartialEq)]
pub struct Genset {
    machine: WoundFieldMachine,
    regulator: VoltageRegulator,
    governor: Governor,
}

impl Genset {
    /// Admit the controls of `machine`.
    pub fn new(
        machine: WoundFieldMachine,
        regulator: VoltageRegulator,
        governor: Governor,
    ) -> Result<Self, RmsError> {
        let positive = |values: &[f64]| values.iter().all(|x| x.is_finite() && *x > 0.0);
        let r = &regulator;
        let above_zero = [
            r.set_phase_v,
            r.integral_per_s,
            r.exciter_time_s,
            r.ceiling_v,
        ];
        if !(positive(&above_zero) && r.gain.is_finite() && r.gain >= 0.0) {
            return Err(invalid(
                "a voltage regulator needs a positive set voltage, integral gain, exciter lag and ceiling, and a gain not below zero",
            ));
        }
        let g = &governor;
        if !positive(&[
            g.no_load_rad_s,
            g.droop_rad_s_per_nm,
            g.time_constant_s,
            g.max_torque_nm,
        ]) {
            return Err(invalid(
                "a governor needs a positive speed without load, droop, lag and largest torque",
            ));
        }
        Ok(Self {
            machine,
            regulator,
            governor,
        })
    }

    /// The machine.
    #[must_use]
    pub fn machine(&self) -> &WoundFieldMachine {
        &self.machine
    }

    /// The voltage regulator.
    #[must_use]
    pub fn regulator(&self) -> &VoltageRegulator {
        &self.regulator
    }

    /// The frequency at the terminals, in Hz.
    #[must_use]
    pub fn frequency_hz(&self, state: &GensetState) -> f64 {
        state.speed_rad_s * f64::from(self.machine.card().pole_pairs) / core::f64::consts::TAU
    }

    /// The most field voltage at the phase voltage `terminal_v`.
    #[must_use]
    pub fn field_ceiling_v(&self, terminal_v: f64) -> f64 {
        let supply = terminal_v / self.machine.rated_phase_v();
        self.regulator.ceiling_v * self.machine.card().excitation.supply_ratio(supply)
    }

    /// The steady state that delivers `current` at the set voltage, whose phasor
    /// is at angle zero, and the angle of the rotor's `q` axis in rad.
    ///
    /// Refused as [`RmsError::OutOfDomain`] when it takes more field or more
    /// torque than there is, or none.
    pub fn equilibrium(&self, current: C64) -> Result<(GensetState, f64), RmsError> {
        let v = C64::from_re(self.regulator.set_phase_v);
        let point = self.machine.equilibrium(v, current)?;
        let within = |quantity, value: f64, most: f64| {
            if value >= 0.0 && value <= most {
                Ok(())
            } else {
                Err(RmsError::OutOfDomain {
                    quantity,
                    value,
                    range: [0.0, most],
                })
            }
        };
        let ceiling_v = self.field_ceiling_v(self.regulator.set_phase_v);
        within("field voltage (V)", point.field_v, ceiling_v)?;
        let shaft_nm = self.machine.torque_nm(&point.state, point.angle_rad, v);
        within("shaft torque (N m)", shaft_nm, self.governor.max_torque_nm)?;
        let g = &self.governor;
        Ok((
            GensetState {
                rotor: point.state,
                field_v: point.field_v,
                reset_v: point.field_v,
                speed_rad_s: g.droop_rad_s_per_nm.mul_add(-shaft_nm, g.no_load_rad_s),
                shaft_nm,
            },
            point.angle_rad,
        ))
    }

    /// The state equation at the phase voltage `v`, with the rotor's `q` axis at
    /// `angle_rad`.
    #[must_use]
    pub fn rates(&self, state: &GensetState, angle_rad: f64, v: C64) -> GensetState {
        let (r, g) = (&self.regulator, &self.governor);
        let error_v = r.set_phase_v - v.abs();
        let ceiling_v = self.field_ceiling_v(v.abs());
        let asked_v = r.gain.mul_add(error_v, state.reset_v);
        // How far the asked field is past the clamp the error pushes it towards.
        let past_v = if error_v > 0.0 {
            asked_v - ceiling_v
        } else {
            -asked_v
        };
        let running = 1.0 - (past_v / (WINDUP_BAND * r.ceiling_v)).clamp(0.0, 1.0);
        let asked_nm = (g.no_load_rad_s - state.speed_rad_s) / g.droop_rad_s_per_nm;
        let load_nm = self.machine.torque_nm(&state.rotor, angle_rad, v);
        GensetState {
            rotor: self
                .machine
                .rates(&state.rotor, angle_rad, v, state.field_v),
            field_v: (asked_v.clamp(0.0, ceiling_v) - state.field_v) / r.exciter_time_s,
            reset_v: running * r.integral_per_s * error_v,
            speed_rad_s: self.machine.acceleration_rad_s2(state.shaft_nm, load_nm),
            shaft_nm: (asked_nm.clamp(0.0, g.max_torque_nm) - state.shaft_nm) / g.time_constant_s,
        }
    }
}
