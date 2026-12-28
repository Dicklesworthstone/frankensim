//! A wound-field synchronous generator in the RMS domain, from its datasheet
//! (FE B-W2-GEN.1, plan §6.15 FS-K15).
//!
//! The rotor's `q` axis lies along the field's voltage `E` and `d` lags it by
//! a quarter turn, so `V = (V_q - j V_d) e^(j angle)` and the same for the
//! current out of the machine. A datasheet states what a short circuit does:
//! the reactances `X''_d < X'_d < X_d` and the time constants `T''_d`, `T'_d`
//! of the current's two decays. Those are this model's own parameters:
//!
//! ```text
//! I_d = a' + a'' - V_q / X''_d         I_q = V_d / X''_q - b''
//! T'_d  da'/dt  = E / X_d + V_q (1/X'_d - 1/X_d) - a'
//! T''_d da''/dt = V_q (1/X''_d - 1/X'_d) - a''
//! T''_q db''/dt = V_d (1/X''_q - 1/X_q) - b''
//! ```
//!
//! At rest it is the salient-pole machine `V_q = E - X_d I_d`, `V_d = X_q I_q`.
//! A bolted fault from no load gives the classical decrement, exactly:
//! `E [1/X_d + (1/X'_d - 1/X_d) e^(-t/T'_d) + (1/X''_d - 1/X'_d) e^(-t/T''_d)]`.
//!
//! **Interfaces.** The exciter and its regulator set `E`, the field voltage in
//! open-circuit phase volts, and read the terminal voltage. The governor sets
//! the shaft torque and reads the speed. Neither is modelled here, and
//! [`Excitation::supply_ratio`] says what the exciter has to work with.
//!
//! Phasors are RMS with `exp(+j w t)`, as in [`crate::rms`], which holds the
//! only conversions.
//!
//! No claim: the DC offset, saturation, an unbalanced load, the winding's
//! resistance (put it in series), the change of the reactances and of `E` with
//! speed, derating, or a value the datasheet does not state.

use core::str::FromStr;

use fs_math::c64::C64;
use fs_math::det;

use crate::rms::{RmsError, interpolate, invalid};

/// What feeds the field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Excitation {
    /// The machine's own terminals.
    Shunt,
    /// A permanent-magnet generator on the shaft.
    Pmg,
    /// Auxiliary windings in the stator.
    Arep,
}

impl Excitation {
    /// Every kind.
    pub const ALL: [Self; 3] = [Self::Shunt, Self::Pmg, Self::Arep];

    /// Its exact label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Shunt => "shunt",
            Self::Pmg => "PMG",
            Self::Arep => "AREP",
        }
    }

    /// The exciter's supply as a fraction of its rated one, at a terminal
    /// voltage in per unit. A shunt machine's follows its terminals, so a
    /// bolted fault there leaves it nothing.
    #[must_use]
    pub fn supply_ratio(self, terminal_pu: f64) -> f64 {
        match self {
            Self::Shunt => terminal_pu,
            Self::Pmg | Self::Arep => 1.0,
        }
    }
}

impl FromStr for Excitation {
    type Err = RmsError;

    fn from_str(label: &str) -> Result<Self, RmsError> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.label() == label)
            .ok_or_else(|| invalid("an excitation is exactly shunt, PMG or AREP"))
    }
}

/// The short-circuit current a datasheet says the excitation holds up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SustainedCurrent {
    /// In per unit of the rated current.
    pub current_pu: f64,
    /// For how long, in seconds.
    pub duration_s: f64,
}

/// A generator's datasheet. Reactances are in per unit of the rating; the
/// time constants are the short-circuit ones.
#[derive(Debug, Clone, PartialEq)]
pub struct WoundFieldCard {
    /// Rated apparent power, in VA.
    pub rated_va: f64,
    /// Rated voltage between lines, in volts RMS.
    pub rated_line_v: f64,
    /// Rated electrical frequency, in rad/s.
    pub angular_frequency_rad_s: f64,
    /// Pole pairs.
    pub pole_pairs: u32,
    /// `X_d`.
    pub xd_pu: f64,
    /// `X'_d`.
    pub xd_transient_pu: f64,
    /// `X''_d`.
    pub xd_subtransient_pu: f64,
    /// `X_q`.
    pub xq_pu: f64,
    /// `X''_q`.
    pub xq_subtransient_pu: f64,
    /// `T'_d`, in seconds.
    pub td_transient_s: f64,
    /// `T''_d`, in seconds.
    pub td_subtransient_s: f64,
    /// `T''_q`, in seconds.
    pub tq_subtransient_s: f64,
    /// Rotor and engine, in kg m^2.
    pub inertia_kg_m2: f64,
    /// What feeds the field.
    pub excitation: Excitation,
    /// What it sustains. A shunt machine sustains nothing and states none;
    /// the others must state it.
    pub sustained: Option<SustainedCurrent>,
    /// The voltage dip against the applied step, where the datasheet has the
    /// curve: points `[step in VA, dip as a fraction]`, from no step.
    pub dip_curve: Option<Vec<[f64; 2]>>,
}

/// The rotor's currents, in amperes RMS referred to one stator phase.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WoundFieldState {
    /// `a'`, which follows the field and decays with `T'_d`.
    pub transient_d_a: f64,
    /// `a''`, in the `d` axis damper.
    pub subtransient_d_a: f64,
    /// `b''`, in the `q` axis damper.
    pub subtransient_q_a: f64,
}

/// A steady operating point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WoundFieldEquilibrium {
    /// The rotor's currents.
    pub state: WoundFieldState,
    /// The angle of the `q` axis, in rad.
    pub angle_rad: f64,
    /// The field voltage `E`, in open-circuit phase volts.
    pub field_v: f64,
}

/// A generator admitted from its datasheet.
#[derive(Debug, Clone, PartialEq)]
pub struct WoundFieldMachine {
    card: WoundFieldCard,
    /// Ohms per unit.
    base_ohm: f64,
}

/// `[1/X, 1/X' - 1/X, 1/X'' - 1/X']` in siemens.
fn admittances(x: [f64; 3]) -> [f64; 3] {
    let y = x.map(|x| 1.0 / x);
    [y[0], y[1] - y[0], y[2] - y[1]]
}

impl WoundFieldMachine {
    /// Admit a datasheet, or say what it lacks.
    pub fn new(card: WoundFieldCard) -> Result<Self, RmsError> {
        let c = &card;
        let positive = [
            c.rated_va,
            c.rated_line_v,
            c.angular_frequency_rad_s,
            f64::from(c.pole_pairs),
            c.xd_subtransient_pu,
            c.xq_subtransient_pu,
            c.td_transient_s,
            c.td_subtransient_s,
            c.tq_subtransient_s,
            c.inertia_kg_m2,
        ];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(invalid(
                "a generator's rating, reactances, time constants and inertia must be finite and positive",
            ));
        }
        let falls = |low: f64, high: f64| low <= high && high.is_finite();
        if !(falls(c.xd_subtransient_pu, c.xd_transient_pu)
            && falls(c.xd_transient_pu, c.xd_pu)
            && falls(c.xq_subtransient_pu, c.xq_pu))
        {
            return Err(invalid(
                "a generator's reactances must not fall from subtransient to transient to steady",
            ));
        }
        if c.td_subtransient_s >= c.td_transient_s {
            return Err(invalid(
                "a generator's subtransient time constant must be below its transient one",
            ));
        }
        match (c.excitation, c.sustained) {
            (Excitation::Shunt, Some(_)) => {
                return Err(invalid(
                    "a shunt-excited generator sustains no short-circuit current",
                ));
            }
            (Excitation::Pmg | Excitation::Arep, None) => {
                return Err(invalid(
                    "a PMG or AREP generator needs its sustained short-circuit current and time",
                ));
            }
            (_, Some(s)) if !(s.current_pu.is_finite() && s.current_pu > 0.0) => {
                return Err(invalid("a sustained current must be finite and positive"));
            }
            (_, Some(s)) if !(s.duration_s.is_finite() && s.duration_s > 0.0) => {
                return Err(invalid(
                    "a sustained current's time must be finite and positive",
                ));
            }
            _ => {}
        }
        if let Some(points) = &c.dip_curve {
            let ordered = points
                .windows(2)
                .all(|w| w[0][0] < w[1][0] && w[0][1] <= w[1][1]);
            let inside = points.iter().all(|p| (0.0..1.0).contains(&p[1]));
            if points.len() < 2 || !points[0].iter().all(|v| v.abs() <= 0.0) || !ordered || !inside
            {
                return Err(invalid(
                    "a voltage-dip curve starts at no step and no dip and never falls, below 1",
                ));
            }
        }
        let base_ohm = c.rated_line_v * c.rated_line_v / c.rated_va;
        if !(base_ohm.is_finite() && base_ohm > 0.0) {
            return Err(invalid(
                "the generator's base impedance is not representable",
            ));
        }
        Ok(Self { card, base_ohm })
    }

    /// The datasheet.
    #[must_use]
    pub fn card(&self) -> &WoundFieldCard {
        &self.card
    }

    /// The rated phase voltage, in volts RMS.
    #[must_use]
    pub fn rated_phase_v(&self) -> f64 {
        self.card.rated_line_v / det::sqrt(3.0)
    }

    /// The rated line current, in amperes RMS.
    #[must_use]
    pub fn rated_current_a(&self) -> f64 {
        self.card.rated_va / (det::sqrt(3.0) * self.card.rated_line_v)
    }

    /// `[X_d, X'_d, X''_d]` in ohms.
    #[must_use]
    pub fn direct_ohm(&self) -> [f64; 3] {
        let c = &self.card;
        [c.xd_pu, c.xd_transient_pu, c.xd_subtransient_pu].map(|x| x * self.base_ohm)
    }

    /// `[X_q, X''_q]` in ohms.
    #[must_use]
    pub fn quadrature_ohm(&self) -> [f64; 2] {
        [self.card.xq_pu, self.card.xq_subtransient_pu].map(|x| x * self.base_ohm)
    }

    /// The steady state that delivers `current` at the phase voltage `v`.
    pub fn equilibrium(&self, v: C64, current: C64) -> Result<WoundFieldEquilibrium, RmsError> {
        let [xq, xq2] = self.quadrature_ohm();
        let along = v + C64::new(0.0, xq) * current;
        let size = along.abs();
        if !(size.is_finite() && size > 0.0) {
            return Err(invalid(
                "a generator's operating point needs a finite voltage behind its q reactance",
            ));
        }
        let angle_rad = det::atan2(along.im, along.re);
        let turn = along.conj().scale(1.0 / size);
        let ([vd, vq], [id, _]) = (axes(v * turn), axes(current * turn));
        let [xd, ..] = self.direct_ohm();
        let field_v = vq + xd * id;
        let [y, y1, y2] = admittances(self.direct_ohm());
        Ok(WoundFieldEquilibrium {
            state: WoundFieldState {
                transient_d_a: field_v * y + vq * y1,
                subtransient_d_a: vq * y2,
                subtransient_q_a: vd * (1.0 / xq2 - 1.0 / xq),
            },
            angle_rad,
            field_v,
        })
    }

    /// The current out of the machine at the phase voltage `v`.
    #[must_use]
    pub fn current(&self, state: &WoundFieldState, angle_rad: f64, v: C64) -> C64 {
        let turn = turn(angle_rad);
        let [vd, vq] = axes(v * turn.conj());
        let ([.., xd2], [_, xq2]) = (self.direct_ohm(), self.quadrature_ohm());
        let id = state.transient_d_a + state.subtransient_d_a - vq / xd2;
        let iq = vd / xq2 - state.subtransient_q_a;
        C64::new(iq, -id) * turn
    }

    /// The torque of the load on the shaft, in N m.
    #[must_use]
    pub fn torque_nm(&self, state: &WoundFieldState, angle_rad: f64, v: C64) -> f64 {
        let power = 3.0 * (v * self.current(state, angle_rad, v).conj()).re;
        power * f64::from(self.card.pole_pairs) / self.card.angular_frequency_rad_s
    }

    /// The state equation: how the rotor's currents move, in A/s, at a phase
    /// voltage `v` and the field voltage the exciter sets.
    #[must_use]
    pub fn rates(
        &self,
        state: &WoundFieldState,
        angle_rad: f64,
        v: C64,
        field_v: f64,
    ) -> WoundFieldState {
        let [vd, vq] = axes(v * turn(angle_rad).conj());
        let [y, y1, y2] = admittances(self.direct_ohm());
        let [xq, xq2] = self.quadrature_ohm();
        let c = &self.card;
        WoundFieldState {
            transient_d_a: (field_v * y + vq * y1 - state.transient_d_a) / c.td_transient_s,
            subtransient_d_a: (vq * y2 - state.subtransient_d_a) / c.td_subtransient_s,
            subtransient_q_a: (vd * (1.0 / xq2 - 1.0 / xq) - state.subtransient_q_a)
                / c.tq_subtransient_s,
        }
    }

    /// The shaft's state equation, in rad/s^2: the governor's torque against
    /// the load's.
    #[must_use]
    pub fn acceleration_rad_s2(&self, shaft_nm: f64, load_nm: f64) -> f64 {
        (shaft_nm - load_nm) / self.card.inertia_kg_m2
    }

    /// The datasheet's voltage dip for a step, as a fraction; `None` when it
    /// has no curve.
    pub fn dip_for_step(&self, step_va: f64) -> Result<Option<f64>, RmsError> {
        let curve = self.card.dip_curve.as_deref();
        curve
            .map(|points| interpolate(points, step_va, "applied step (VA)"))
            .transpose()
    }
}

/// `[d, q]` of a phasor already turned onto the `q` axis.
fn axes(turned: C64) -> [f64; 2] {
    [-turned.im, turned.re]
}

fn turn(angle_rad: f64) -> C64 {
    let (sin, cos) = det::sin_cos(angle_rad);
    C64::new(cos, sin)
}
