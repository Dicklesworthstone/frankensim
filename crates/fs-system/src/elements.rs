//! Ideal lumped elements for one-dimensional mechanical, rotational,
//! electrical and thermal networks.
//!
//! Each element is a [`Component`] with a closed energy account and the
//! tangent of its port map, so a device made of masses, springs, dampers,
//! heat capacities and conductances can be written down as data and stepped
//! by [`crate::System`] with no element-specific code in the driver.
//! Reference parameters are constants in SI units. A [`Damper`] can follow a
//! [`DissipationLaw`] at its live temperature and relative flow. Material-card
//! resolution and the constitutive law itself remain with the physics owner.
//!
//! # Domains
//!
//! [`Mass`], [`Spring`], [`Damper`] and [`Force`] are written for a point on
//! a line, and their `in_domain` constructors give the same four laws in any
//! other power domain of [`PortKind`], where effort times flow is power:
//!
//! | element | translation | rotation | electrical (series loop) |
//! |---|---|---|---|
//! | [`Mass`] | mass [kg] | inertia [kg m^2] | inductance [H] |
//! | [`Spring`] | stiffness [N/m] | stiffness [N m/rad] | 1 / capacitance [1/F] |
//! | [`Damper`] | damping [N s/m] | damping [N m s/rad] | resistance [ohm] |
//! | [`Force`] | force [N] | torque [N m] | source voltage [V] |
//!
//! The flow is velocity, angular velocity or current; a spring's state is
//! the displacement, twist or charge. A [`Gyrator`] joins two domains without
//! loss: it is the ideal DC machine between a current loop and a rotor.
//! A [`GapField`] joins them through storage: the field of a capacitor or an
//! air gap whose energy depends on the width of the gap, which its force
//! opens or closes.
//!
//! # Signs
//!
//! Every port value is positive into the element that owns it (the kernel's
//! rule). A [`Mass`] is joined to what it carries by a common-flow junction:
//! it returns its velocity and receives the sum of the members' efforts as
//! its net force, and each member receives minus the mass's velocity. A
//! two-port element ([`Spring`], [`Damper`]) whose port `a` is on mass A and
//! port `b` on mass B therefore sees its extension `x_B - x_A` grow at
//! `f_a - f_b`, and returns the force it exerts on A at `a` and on B at `b`.
//! A port held still from outside receives zero flow.
//!
//! Heat ports carry temperature [K] and heat rate [W]. A [`HeatCapacity`]
//! returns its temperature and receives the heat rate into it; an element
//! that sits at a temperature (damper, conductance, heater) receives the
//! temperature and returns the heat rate into itself, which is negative when
//! heat leaves it. A [`ConductanceMatrix`] does the same at every point of
//! two field heat ports, the traces of two bodies on an interface.
//!
//! Stream ports carry material. A [`GasVolume`] is a storage: it returns
//! what it holds is like (pressure, specific enthalpy, the mass fraction of
//! each carried quantity) and receives what crosses into it (mass rate,
//! enthalpy rate, the rate of each carried quantity). A [`Restriction`]
//! between two storages receives both sides' values and returns what crosses
//! into itself at each port; the enthalpy and carried quantities are those
//! of the side the mass leaves. Storages are the nodes streams meet at.
//!
//! # Integration
//!
//! Physical storage elements use the trapezoidal (implicit midpoint) rule on their state
//! under the step-mean port values the kernel holds: a mass returns the mean
//! of its old and new velocity, a heat capacity the mean of its old and new
//! temperature, a spring the discrete gradient of its potential. Joined in a
//! loop, the kernel solves the interface equations, so the composed device
//! is integrated by the same rule as one monolithic system: second order,
//! A-stable, and energy-exact for the lossless parts.
//! Signal controllers have their own explicitly authored timing: published
//! observations use accepted states and sampled controllers hold commands
//! between events. Those feedback discretizations need not be second order.

use core::f64::consts::PI;
use core::fmt;
use core::num::NonZeroUsize;
use std::sync::Arc;

use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_exec::{Cancelled, Cx};
use fs_ports::component::{
    Carrier, Class, Component, ContractViolation, HeatImpulseReceipt, PortRole, PortSpec,
    PortTangent, Proposal, Receipt, StageResidual,
};
use fs_ports::{PortKind, StableId};
use fs_qty::Dims;

use crate::ledger::Sum;

mod affine_signal;
pub use affine_signal::AffineSignal;
mod chain_bank;
pub use chain_bank::{LumpedChainBank, LumpedChainState};
mod node;
pub use node::HeatNode;
mod conductance_matrix;
pub use conductance_matrix::{ConductanceLaw, ConductanceMatrix, GuardRow, InterfacePoint};
mod controlled_source;
pub use controlled_source::ControlledSource;
mod dirac;
pub use dirac::{DiracError, DiracJunction};
mod dissipation;
pub use dissipation::DissipationLaw;
mod electrical;
pub use electrical::{IdealDiode, IdealSwitch};
mod escapement;
pub use escapement::{Escapement, EscapementParams, EscapementState};
mod events;
pub use events::{
    BouncingBody, BouncingState, PhaseChangeCell, PhaseChangeState, PhaseMode, SwitchMode,
    ThresholdSwitch, ThresholdSwitchState,
};
mod gap_field;
pub use gap_field::{GapField, GapFieldState};
mod lookup_signal;
pub use lookup_signal::LookupSignal;
mod modal_bank;
pub use modal_bank::{ModalBank, ModalBankState};
mod modulated_transformer;
pub use modulated_transformer::ModulatedTransformer;
mod multiport_inertia;
pub use multiport_inertia::MultiportInertia;
mod pose_gap;
pub use pose_gap::{Pose, PoseGap};
mod resistance;
pub use resistance::Resistance;
mod sampled_controller;
pub use sampled_controller::{ControllerState, SampledController};
mod signal_limiter;
pub use signal_limiter::SignalLimiter;
mod signal_source;
pub use signal_source::{SignalClock, SignalSource};
mod slider;
pub use slider::{Slider, SliderEnd, SliderRow, Slip};
mod stream;
pub use stream::{GasContents, GasVolume, Restriction};

/// Why an element was not built or refused a step.
#[derive(Debug, Clone, PartialEq)]
pub enum ElementError {
    /// An identified stream basis violates the shared port contract.
    StreamBasis(ContractViolation),
    /// A parameter is not finite or is outside its admitted range.
    Parameter {
        /// Parameter name, with its unit.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// A waveform table is empty or its times are not finite and increasing.
    Table {
        /// What is wrong with it.
        what: &'static str,
    },
    /// A temperature received or reached is not positive and finite.
    Temperature {
        /// The rejected temperature [K].
        kelvin: f64,
    },
    /// A flow or effort received is not finite.
    Input {
        /// The rejected value.
        value: f64,
    },
    /// A matrix entry differs from its mirror entry (a signed zero equals its mirror).
    Asymmetric {
        /// Row of the entry below the diagonal.
        row: usize,
        /// Its column.
        column: usize,
    },
    /// A matrix whose Cholesky factorization met a pivot that is not positive: it is not positive
    /// definite, so some flow would make the element absorb no power or deliver it.
    NotPositiveDefinite {
        /// The row of the failed pivot.
        pivot: usize,
        /// The pivot's value.
        value: f64,
    },
    /// The span a slider was given for one of its ends cannot be that
    /// end's.
    Span {
        /// The end, `a` or `b`.
        end: &'static str,
        /// What is wrong with it.
        what: &'static str,
    },
    /// A law an element follows has no answer at the state it was asked for, for example a
    /// temperature outside the validity of the card behind it. The step is refused; the state
    /// is not clamped and the law is not extrapolated.
    Law {
        /// The law's own reason.
        reason: String,
    },
    /// Cancellation was requested.
    Cancelled,
}

impl fmt::Display for ElementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StreamBasis(violation) => write!(f, "stream basis: {violation}"),
            Self::Parameter { name, value } => {
                write!(f, "parameter {name} = {value} is not admitted")
            }
            Self::Table { what } => write!(f, "waveform table: {what}"),
            Self::Temperature { kelvin } => {
                write!(f, "temperature {kelvin} K is not positive and finite")
            }
            Self::Input { value } => write!(f, "input {value} is not finite"),
            Self::Asymmetric { row, column } => {
                write!(f, "matrix entry ({row}, {column}) differs from its mirror")
            }
            Self::NotPositiveDefinite { pivot, value } => write!(
                f,
                "matrix is not positive definite: Cholesky pivot {pivot} is {value}"
            ),
            Self::Span { end, what } => write!(f, "the span given for end `{end}`: {what}"),
            Self::Law { reason } => write!(f, "the law the element follows refused: {reason}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for ElementError {}

impl From<Cancelled> for ElementError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

fn port(name: &str, kind: Option<PortKind>, role: PortRole) -> PortSpec {
    let id = StableId::new(name).expect("element port names are valid stable ids");
    match kind {
        Some(kind) => PortSpec::power(id, kind, role, NonZeroUsize::MIN),
        None => PortSpec::heat(id, role),
    }
    .expect("element ports are valid power or heat ports")
}

fn heat(name: &str, role: PortRole) -> PortSpec {
    port(name, None, role)
}

fn integrated_flow_dims(p: &PortSpec) -> Option<Dims> {
    match p.carrier() {
        Carrier::Power(k) => k
            .canonical_flow_dimensions()
            .checked_plus(Dims([0, 0, 1, 0, 0, 0])),
        _ => None,
    }
}

#[inline]
fn positive(name: &'static str, value: f64) -> Result<f64, ElementError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ElementError::Parameter { name, value })
    }
}

#[inline]
fn nonnegative(name: &'static str, value: f64) -> Result<f64, ElementError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(ElementError::Parameter { name, value })
    }
}

fn finite(name: &'static str, value: f64) -> Result<f64, ElementError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ElementError::Parameter { name, value })
    }
}

#[inline]
fn inputs_finite(inputs: &[f64]) -> Result<(), ElementError> {
    match inputs.iter().find(|value| !value.is_finite()) {
        Some(&value) => Err(ElementError::Input { value }),
        None => Ok(()),
    }
}

#[inline]
fn temperature(kelvin: f64) -> Result<f64, ElementError> {
    if kelvin.is_finite() && kelvin > 0.0 {
        Ok(kelvin)
    } else {
        Err(ElementError::Temperature { kelvin })
    }
}

/// Roundoff allowance for an energy balance whose terms have size `scale`:
/// relative to that size only, so that it scales with the unit of energy.
/// Below the normal range of f64 the rounding is absolute; fs-ports'
/// `audit_step` adds that underflow allowance itself.
fn roundoff(scale: f64) -> f64 {
    64.0 * f64::EPSILON * scale
}

/// A value prescribed as a function of time. Built only by its constructors,
/// which refuse parameters that are not finite or exceed [`Waveform::LIMIT`]
/// in size, so that no sum or difference of them overflows. Asked at a time
/// that is not finite, it returns NaN, which every source refuses.
#[derive(Debug, Clone, PartialEq)]
pub struct Waveform(Shape);

#[derive(Debug, Clone, PartialEq)]
enum Shape {
    /// The same value at every time.
    Constant(f64),
    /// `offset + amplitude sin(2 pi frequency t + phase)`.
    Sine {
        amplitude: f64,
        frequency_hz: f64,
        phase_rad: f64,
        offset: f64,
    },
    /// Linear between `(time [s], value)` knots with increasing times, and
    /// the end values held before the first knot and after the last.
    Table(Vec<(f64, f64)>),
    /// The value at a knot is held until the next knot. At a knot, use its
    /// new value; before the first knot, hold the first value.
    HeldTable(Vec<(f64, f64)>),
}

fn bounded(name: &'static str, value: f64) -> Result<f64, ElementError> {
    if value.is_finite() && value.abs() <= Waveform::LIMIT {
        Ok(value)
    } else {
        Err(ElementError::Parameter { name, value })
    }
}

impl Waveform {
    /// Largest size of a waveform value, time or angular frequency.
    pub const LIMIT: f64 = 1.0e150;

    /// Preserve the complete prescribed law in a source's problem identity.
    /// The tag and table length keep distinct shapes and knot sequences apart.
    fn identity_words(&self, words: &mut Vec<u64>) {
        match &self.0 {
            Shape::Constant(value) => words.extend([0, value.to_bits()]),
            Shape::Sine {
                amplitude,
                frequency_hz,
                phase_rad,
                offset,
            } => words.extend([
                1,
                amplitude.to_bits(),
                frequency_hz.to_bits(),
                phase_rad.to_bits(),
                offset.to_bits(),
            ]),
            Shape::Table(knots) | Shape::HeldTable(knots) => {
                let tag = if matches!(&self.0, Shape::HeldTable(_)) {
                    3
                } else {
                    2
                };
                words.extend([tag, knots.len() as u64]);
                for &(time_s, value) in knots {
                    words.extend([time_s.to_bits(), value.to_bits()]);
                }
            }
        }
    }

    /// A constant value.
    ///
    /// # Errors
    /// A value that is not finite.
    pub fn constant(value: f64) -> Result<Self, ElementError> {
        Ok(Self(Shape::Constant(bounded("value", value)?)))
    }

    /// `offset + amplitude sin(2 pi frequency_hz t + phase_rad)`.
    ///
    /// # Errors
    /// A parameter that is not finite, or a negative frequency.
    pub fn sine(
        amplitude: f64,
        frequency_hz: f64,
        phase_rad: f64,
        offset: f64,
    ) -> Result<Self, ElementError> {
        // The angular frequency is what is multiplied by a time.
        let frequency_hz = nonnegative("frequency_hz", frequency_hz)?;
        if !(2.0 * PI * frequency_hz <= Self::LIMIT) {
            return Err(ElementError::Parameter {
                name: "frequency_hz",
                value: frequency_hz,
            });
        }
        Ok(Self(Shape::Sine {
            amplitude: bounded("amplitude", amplitude)?,
            frequency_hz,
            phase_rad: bounded("phase_rad", phase_rad)?,
            offset: bounded("offset", offset)?,
        }))
    }

    /// Linear between `(time [s], value)` knots, with the end values held
    /// before the first knot and after the last.
    ///
    /// # Errors
    /// An empty table, a value or time that is not finite, or times that do
    /// not strictly increase.
    pub fn table(knots: Vec<(f64, f64)>) -> Result<Self, ElementError> {
        Self::validate_knots(&knots)?;
        Ok(Self(Shape::Table(knots)))
    }

    /// Piecewise-constant values, with each `(time [s], value)` taking
    /// effect at its time and held until the next knot. The first and last
    /// values extend outside the table. This is a right-continuous command
    /// schedule: unlike [`Self::table`], it never interpolates a switch's
    /// off/on values. Every knot after the first is a scheduled event.
    ///
    /// # Errors
    /// The same finite, bounded, strictly increasing knots as [`Self::table`]
    /// are required, including at least one knot.
    pub fn held_table(knots: Vec<(f64, f64)>) -> Result<Self, ElementError> {
        Self::validate_knots(&knots)?;
        Ok(Self(Shape::HeldTable(knots)))
    }

    fn validate_knots(knots: &[(f64, f64)]) -> Result<(), ElementError> {
        if knots.is_empty() {
            return Err(ElementError::Table {
                what: "it has no knots",
            });
        }
        let admitted = |x: f64| x.is_finite() && x.abs() <= Self::LIMIT;
        if knots.iter().any(|(t, v)| !admitted(*t) || !admitted(*v)) {
            return Err(ElementError::Table {
                what: "a time or value is not finite or exceeds 1e150",
            });
        }
        if knots.windows(2).any(|pair| !(pair[1].0 > pair[0].0)) {
            return Err(ElementError::Table {
                what: "times do not strictly increase",
            });
        }
        Ok(())
    }

    /// The lowest value the waveform takes at any time.
    #[must_use]
    pub fn lowest(&self) -> f64 {
        match &self.0 {
            Shape::Constant(value) => *value,
            Shape::Sine {
                amplitude,
                frequency_hz,
                phase_rad,
                offset,
            } => {
                if *frequency_hz == 0.0 {
                    offset + amplitude * phase_rad.sin()
                } else {
                    offset - amplitude.abs()
                }
            }
            Shape::Table(knots) | Shape::HeldTable(knots) => knots
                .iter()
                .map(|knot| knot.1)
                .fold(f64::INFINITY, f64::min),
        }
    }

    /// The value at time `t_s`.
    #[must_use]
    pub fn value_at(&self, t_s: f64) -> f64 {
        if !t_s.is_finite() {
            return f64::NAN;
        }
        match &self.0 {
            Shape::Constant(value) => *value,
            Shape::Sine {
                amplitude,
                frequency_hz,
                phase_rad,
                offset,
            } => offset + amplitude * (2.0 * PI * frequency_hz * t_s + phase_rad).sin(),
            Shape::Table(knots) => table_value(knots, t_s),
            Shape::HeldTable(knots) => held_table_value(knots, t_s),
        }
    }

    /// Absolute times at which a table's slope or held value may change,
    /// in increasing order. A held table's first knot is not an event:
    /// its first value already applies before that time. Constants, sine
    /// waves and one-knot tables have no such events.
    ///
    /// A prescribed input can pass these times to
    /// [`crate::SystemBuilder::scheduled_boundary`]. For a vector of
    /// waveforms, pass their sorted, deduplicated union.
    pub fn event_times_s(&self) -> impl Iterator<Item = f64> + '_ {
        let knots = match &self.0 {
            Shape::Table(knots) if knots.len() > 1 => knots.as_slice(),
            Shape::HeldTable(knots) => &knots[1..],
            _ => &[],
        };
        knots.iter().map(|knot| knot.0)
    }

    /// Time to the next table knot, strictly after the accepted source
    /// clock. Each knot may change the slope, including where a held
    /// endpoint joins a ramp. The driver must resolve that change before
    /// a coupled law interprets the step's mean and endpoint values.
    fn next_event_s(&self, clock_s: Sum) -> Option<f64> {
        let t_s = clock_s.value();
        if !t_s.is_finite() {
            return Some(f64::NAN);
        }
        match &self.0 {
            Shape::Table(knots) if knots.len() > 1 => {
                let next = knots.partition_point(|knot| knot.0 <= t_s);
                knots.get(next).map(|knot| clock_s.interval_to(knot.0))
            }
            Shape::HeldTable(knots) => {
                let next = knots.partition_point(|knot| knot.0 <= t_s).max(1);
                knots.get(next).map(|knot| clock_s.interval_to(knot.0))
            }
            Shape::Constant(_) | Shape::Sine { .. } | Shape::Table(_) => None,
        }
    }

    /// Avoid leaving just clock rounding between a requested cap and a
    /// knot. Halving the remaining interval preserves the strict cap and
    /// leaves a useful final step. Distinct nearby knots are still events.
    fn limit_dt_s(&self, clock_s: Sum, proposed_s: f64) -> f64 {
        if let Some(event_s) = self.next_event_s(clock_s) {
            return clock_s.limit_before_event(proposed_s, event_s);
        }
        proposed_s
    }

    /// The exact mean over `[t0_s, t0_s + dt_s]`; the value at `t0_s` when
    /// `dt_s` is not positive.
    #[must_use]
    pub fn mean(&self, t0_s: f64, dt_s: f64) -> f64 {
        if !(t0_s.is_finite() && dt_s.is_finite()) {
            return f64::NAN;
        }
        if !(dt_s > 0.0) {
            return self.value_at(t0_s);
        }
        match &self.0 {
            Shape::Constant(value) => *value,
            Shape::Sine {
                amplitude,
                frequency_hz,
                phase_rad,
                offset,
            } => {
                // mean of sin(w t + p) over [t0, t0 + dt]
                //   = sin(w (t0 + dt / 2) + p) sin(w dt / 2) / (w dt / 2),
                // written without the cancelling difference of cosines.
                let omega = 2.0 * PI * frequency_hz;
                let half = 0.5 * omega * dt_s;
                let sinc = if half == 0.0 { 1.0 } else { half.sin() / half };
                offset + amplitude * (omega * (t0_s + 0.5 * dt_s) + phase_rad).sin() * sinc
            }
            Shape::Table(knots) => {
                // Divide by the interval the two ends actually span: at a
                // large time `t0 + dt` is rounded, and dividing by `dt`
                // would carry that rounding into the mean.
                let end = t0_s + dt_s;
                let span = end - t0_s;
                if span > 0.0 {
                    table_integral(knots, t0_s, end) / span
                } else {
                    table_value(knots, t0_s)
                }
            }
            Shape::HeldTable(knots) => held_table_mean(knots, t0_s, t0_s + dt_s),
        }
    }
}

fn held_table_value(knots: &[(f64, f64)], time_s: f64) -> f64 {
    let upper = knots.partition_point(|knot| knot.0 <= time_s);
    knots[upper.saturating_sub(1)].1
}

/// Weight each constant interval before summing, so a finite mean does
/// not overflow merely because the time integral would be too large.
fn held_table_mean(knots: &[(f64, f64)], start: f64, end: f64) -> f64 {
    let span = end - start;
    if !end.is_finite() || !span.is_finite() {
        return f64::NAN;
    }
    if span <= 0.0 {
        return held_table_value(knots, start);
    }
    let mut value = held_table_value(knots, start);
    let mut from = start;
    let mut total = Sum::default();
    let next = knots.partition_point(|knot| knot.0 <= start).max(1);
    for &(time_s, next_value) in &knots[next..] {
        if time_s >= end {
            break;
        }
        total.add(value * ((time_s - from) / span));
        from = time_s;
        value = next_value;
    }
    total.add(value * ((end - from) / span));
    total.value()
}

fn table_value(knots: &[(f64, f64)], t: f64) -> f64 {
    let (first, last) = (knots[0], knots[knots.len() - 1]);
    if t <= first.0 {
        return first.1;
    }
    if t >= last.0 {
        return last.1;
    }
    // First knot strictly after t; it exists and is not the first.
    let upper = knots.partition_point(|knot| knot.0 <= t);
    let ((t0, v0), (t1, v1)) = (knots[upper - 1], knots[upper]);
    v0 + (v1 - v0) * (t - t0) / (t1 - t0)
}

/// Integral of the table over `[start, end]`, piece by piece. Each piece is
/// linear, so the trapezoid of its end values is exact.
fn table_integral(knots: &[(f64, f64)], start: f64, end: f64) -> f64 {
    let piece = |a: f64, b: f64| -> f64 {
        let (lo, hi) = (a.max(start), b.min(end));
        if hi > lo {
            (hi - lo) * 0.5 * (table_value(knots, lo) + table_value(knots, hi))
        } else {
            0.0
        }
    };
    let (first, last) = (knots[0].0, knots[knots.len() - 1].0);
    let mut total = piece(f64::NEG_INFINITY, first) + piece(last, f64::INFINITY);
    // Segments that can overlap [start, end].
    let from = knots
        .partition_point(|knot| knot.0 <= start)
        .saturating_sub(1);
    for pair in knots[from..].windows(2) {
        if pair[0].0 >= end {
            break;
        }
        total += piece(pair[0].0, pair[1].0);
    }
    total
}

/// Position and velocity of a [`Mass`]. In another domain the same two
/// fields hold its displacement and flow: angle [rad] and angular velocity
/// [rad/s], or charge passed [C] and current [A].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    /// Position [m].
    pub position_m: f64,
    /// Velocity [m/s].
    pub velocity_m_s: f64,
}

/// A point mass on a line. Port `p` receives the net force [N] and returns
/// the mean velocity of the step [m/s].
///
/// [`Mass::publishing`] adds zero-power `position` and `velocity` signals
/// from the accepted state at the start of the step. A controller reading
/// them therefore uses held, left-end feedback, not the candidate state or
/// the power port's mean velocity.
#[derive(Debug, Clone)]
pub struct Mass {
    mass_kg: f64,
    ports: Vec<PortSpec>,
}

impl Mass {
    /// A mass of `mass_kg`.
    ///
    /// # Errors
    /// A mass that is not positive and finite.
    pub fn new(mass_kg: f64) -> Result<Self, ElementError> {
        Self::in_domain(PortKind::MechanicalForceVelocity, mass_kg)
    }

    /// The same law in the power domain `kind`: `inertance` is momentum per
    /// unit flow there, a moment of inertia [kg m^2] for rotation or an
    /// inductance [H] for a current loop.
    ///
    /// # Errors
    /// An inertance that is not positive and finite.
    pub fn in_domain(kind: PortKind, inertance: f64) -> Result<Self, ElementError> {
        Ok(Self {
            mass_kg: positive("mass_kg", inertance)?,
            ports: vec![port("p", Some(kind), PortRole::EffortIn)],
        })
    }

    /// Publish the accepted displacement and flow as scalar signal outputs
    /// `position` and `velocity`, after the existing power port `p`.
    ///
    /// The values use the same SI coordinates as [`Motion`]: position and
    /// velocity for translation, angle and angular velocity for rotation,
    /// or passed charge and current in an electrical loop. Feedback based
    /// on these observations is held over each step; this adds no sampling
    /// policy or control-stability guarantee. Asking twice adds them once.
    #[must_use]
    pub fn publishing(mut self) -> Self {
        if self.ports.len() == 1 {
            for name in ["position", "velocity"] {
                self.ports.push(PortSpec::signal_out(
                    StableId::new(name).expect("static mass signal name"),
                    NonZeroUsize::MIN,
                ));
            }
        }
        self
    }

    /// Mass [kg].
    #[must_use]
    pub fn mass_kg(&self) -> f64 {
        self.mass_kg
    }
}

impl Component for Mass {
    type State = Motion;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Mass",
        state_family: "motion",
        schema_grammar: "position_m f64; velocity_m_s f64; both finite with finite kinetic energy",
        codec_grammar: "two u64 words: the bits of position_m then velocity_m_s",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Motion, words: &mut Vec<u64>) -> bool {
        if !(state.position_m.is_finite()
            && state.velocity_m_s.is_finite()
            && self.stored_energy_j(state).is_ok_and(f64::is_finite))
        {
            return false;
        }
        words.extend([state.position_m.to_bits(), state.velocity_m_s.to_bits()]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Motion> {
        let &[position, velocity] = words else {
            return None;
        };
        let state = Motion {
            position_m: f64::from_bits(position),
            velocity_m_s: f64::from_bits(velocity),
        };
        (state.position_m.is_finite()
            && state.velocity_m_s.is_finite()
            && self.stored_energy_j(&state).is_ok_and(f64::is_finite))
        .then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.mass_kg.to_bits());
    }

    fn state_dimensions(&self) -> Option<Dims> {
        match self.ports[0].carrier() {
            Carrier::Power(k) => Some(k.canonical_flow_dimensions()),
            _ => None,
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &Motion) -> Result<f64, ElementError> {
        Ok(0.5 * self.mass_kg * state.velocity_m_s * state.velocity_m_s)
    }

    fn propose(
        &self,
        old: &Motion,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Motion,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let force_n = inputs[0];
        // Evaluate the midpoint from the same impulse as the endpoint.
        // Averaging the rounded endpoint with the start rounds twice. In
        // a held load line that bias can alternate until the next release.
        let delta = dt_s * force_n / self.mass_kg;
        let velocity = old.velocity_m_s + delta;
        let mean = 0.5_f64.mul_add(delta, old.velocity_m_s);
        *new = Motion {
            position_m: old.position_m + dt_s * mean,
            velocity_m_s: velocity,
        };
        outputs[0] = mean;
        if self.ports.len() > 1 {
            outputs[1] = old.position_m;
            outputs[2] = old.velocity_m_s;
        }
        let stored_change_j = self.mass_kg * mean * (velocity - old.velocity_m_s);
        let scale =
            self.stored_energy_j(old)? + self.stored_energy_j(new)? + (dt_s * force_n * mean).abs();
        Ok(Proposal::Step(Receipt::lossless(
            stored_change_j,
            roundoff(scale),
        )))
    }
}

impl PortTangent for Mass {
    fn jvp(
        &self,
        _old: &Motion,
        dt_s: f64,
        _inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        d_outputs[0] = 0.5 * dt_s / self.mass_kg * d_inputs[0];
        if self.ports.len() > 1 {
            // Port derivatives hold the accepted state fixed.
            d_outputs[1] = 0.0;
            d_outputs[2] = 0.0;
        }
        Ok(())
    }

    fn vjp(
        &self,
        _old: &Motion,
        dt_s: f64,
        _inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        bar_inputs[0] = 0.5 * dt_s / self.mass_kg * bar_outputs[0];
        Ok(())
    }
}

impl StageResidual for Mass {
    fn unknowns(&self) -> usize {
        1
    }

    fn initial_guess(
        &self,
        old: &Motion,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)?;
        z[0] = old.velocity_m_s + dt_s * inputs[0] / self.mass_kg;
        Ok(())
    }

    fn residual(
        &self,
        old: &Motion,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        inputs_finite(z)?;
        r[0] = self.mass_kg * (z[0] - old.velocity_m_s) - dt_s * inputs[0];
        outputs[0] = 0.5 * (old.velocity_m_s + z[0]);
        if self.ports.len() > 1 {
            outputs[1] = old.position_m;
            outputs[2] = old.velocity_m_s;
        }
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &Motion,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(z)?;
        dr[0] = self.mass_kg * dz[0];
        d_outputs[0] = 0.5 * dz[0];
        if self.ports.len() > 1 {
            d_outputs[1] = 0.0;
            d_outputs[2] = 0.0;
        }
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &Motion,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(z)?;
        bar_z[0] = self.mass_kg * bar_r[0] + 0.5 * bar_outputs[0];
        Ok(())
    }

    fn accept(
        &self,
        old: &Motion,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut Motion,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        inputs_finite(inputs)?;
        inputs_finite(z)?;
        let velocity = z[0];
        let mean = 0.5 * (old.velocity_m_s + velocity);
        *new = Motion {
            position_m: old.position_m + dt_s * mean,
            velocity_m_s: velocity,
        };
        let stored_change_j = self.mass_kg * mean * (velocity - old.velocity_m_s);
        let scale = self.stored_energy_j(old)?
            + self.stored_energy_j(new)?
            + (dt_s * inputs[0] * mean).abs();
        Ok(Receipt::lossless(stored_change_j, roundoff(scale)))
    }
}

/// A one-port linear storage element. Port `p` receives flow, integrates it
/// into the state `q`, and returns the step-mean effort `q / capacity`.
/// Its stored energy is `q² / (2 capacity)`.
///
/// This is the dual of [`Mass`]: a compliance [m/N] in translation, a
/// rotational compliance [rad/(N m)], or a capacitance [F] in a parallel
/// electrical network. The state is displacement, twist or charge [C]. A
/// common-effort junction joins this element to its parallel branches.
#[derive(Debug, Clone)]
pub struct Storage {
    capacity: f64,
    ports: [PortSpec; 1],
}

impl Storage {
    /// A mechanical compliance `capacity` [m/N].
    ///
    /// # Errors
    /// A capacity that is not positive and finite.
    pub fn new(capacity: f64) -> Result<Self, ElementError> {
        Self::in_domain(PortKind::MechanicalForceVelocity, capacity)
    }

    /// A linear storage law in `kind`, with capacity in units of integrated
    /// flow per effort. In the electrical domain `capacity` is capacitance
    /// [F], and the state is charge [C].
    ///
    /// # Errors
    /// A capacity that is not positive and finite.
    pub fn in_domain(kind: PortKind, capacity: f64) -> Result<Self, ElementError> {
        Ok(Self {
            capacity: positive("capacity", capacity)?,
            ports: [port("p", Some(kind), PortRole::FlowIn)],
        })
    }
}

impl Component for Storage {
    type State = f64;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Storage",
        state_family: "integrated-flow",
        schema_grammar: "integrated flow f64; finite with finite stored energy",
        codec_grammar: "one u64 word: the bits of integrated flow",
        codec_version: 1,
    });

    fn encode_state(&self, state: &f64, words: &mut Vec<u64>) -> bool {
        if !(state.is_finite() && self.stored_energy_j(state).is_ok_and(f64::is_finite)) {
            return false;
        }
        words.push(state.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<f64> {
        let &[word] = words else { return None };
        let state = f64::from_bits(word);
        (state.is_finite() && self.stored_energy_j(&state).is_ok_and(f64::is_finite))
            .then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.capacity.to_bits());
    }

    fn state_dimensions(&self) -> Option<Dims> {
        integrated_flow_dims(&self.ports[0])
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &f64) -> Result<f64, ElementError> {
        Ok(0.5 * state * (state / self.capacity))
    }

    fn propose(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        new: &mut f64,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        *new = old + dt_s * inputs[0];
        outputs[0] = (0.5 * old + 0.5 * *new) / self.capacity;
        let change_j = outputs[0] * (*new - old);
        let scale =
            self.stored_energy_j(old)?.abs() + self.stored_energy_j(new)?.abs() + change_j.abs();
        Ok(Proposal::Step(Receipt::lossless(change_j, roundoff(scale))))
    }
}

impl PortTangent for Storage {
    fn jvp(
        &self,
        _old: &f64,
        dt_s: f64,
        _inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        d_outputs[0] = 0.5 * dt_s / self.capacity * d_inputs[0];
        Ok(())
    }

    fn vjp(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        self.jvp(old, dt_s, inputs, bar_outputs, bar_inputs, cx)
    }
}

impl StageResidual for Storage {
    fn unknowns(&self) -> usize {
        1
    }

    fn initial_guess(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)?;
        z[0] = old + dt_s * inputs[0];
        Ok(())
    }

    fn residual(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        inputs_finite(z)?;
        r[0] = (z[0] - old) - dt_s * inputs[0];
        outputs[0] = (0.5 * old + 0.5 * z[0]) / self.capacity;
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(z)?;
        dr[0] = dz[0];
        d_outputs[0] = 0.5 * dz[0] / self.capacity;
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(z)?;
        bar_z[0] = bar_r[0] + 0.5 * bar_outputs[0] / self.capacity;
        Ok(())
    }

    fn accept(
        &self,
        old: &f64,
        _dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut f64,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        inputs_finite(inputs)?;
        inputs_finite(z)?;
        *new = z[0];
        let mean = (0.5 * old + 0.5 * *new) / self.capacity;
        let change_j = mean * (*new - old);
        let scale =
            self.stored_energy_j(old)?.abs() + self.stored_energy_j(new)?.abs() + change_j.abs();
        Ok(Receipt::lossless(change_j, roundoff(scale)))
    }
}

/// A spring between ports `a` and `b` with force
/// `stiffness e + cubic e^3` at extension `e` [m]. The state is the extension
/// from the unloaded length. Each port receives a flow [m/s] and returns the
/// force [N] the spring exerts at that end.
///
/// The force of a step is the discrete gradient of the potential between the
/// old and the new extension, so the stored change equals the port work for
/// any step, also with the cubic term.
#[derive(Debug, Clone)]
pub struct Spring {
    stiffness_n_m: f64,
    cubic_n_m3: f64,
    ports: [PortSpec; 2],
}

impl Spring {
    /// A spring with linear stiffness `stiffness_n_m` and cubic coefficient
    /// `cubic_n_m3` (positive hardens, negative softens; zero is linear).
    ///
    /// # Errors
    /// A stiffness that is not positive and finite, or a cubic coefficient
    /// that is not finite.
    pub fn new(stiffness_n_m: f64, cubic_n_m3: f64) -> Result<Self, ElementError> {
        Self::in_domain(PortKind::MechanicalForceVelocity, stiffness_n_m, cubic_n_m3)
    }

    /// The same law in the power domain `kind`: effort per unit displacement
    /// there, a torsional stiffness [N m/rad] for rotation or the reciprocal
    /// of a capacitance [1/F] in a current loop (the state is then the
    /// charge on the capacitor).
    ///
    /// # Errors
    /// As for [`Self::new`].
    pub fn in_domain(kind: PortKind, stiffness: f64, cubic: f64) -> Result<Self, ElementError> {
        Ok(Self {
            stiffness_n_m: positive("stiffness_n_m", stiffness)?,
            cubic_n_m3: finite("cubic_n_m3", cubic)?,
            ports: [
                port("a", Some(kind), PortRole::FlowIn),
                port("b", Some(kind), PortRole::FlowIn),
            ],
        })
    }

    fn potential(&self, e: f64) -> f64 {
        0.5 * self.stiffness_n_m * e * e + 0.25 * self.cubic_n_m3 * e * e * e * e
    }

    fn potential_size(&self, e: f64) -> f64 {
        0.5 * self.stiffness_n_m * e * e + 0.25 * self.cubic_n_m3.abs() * e * e * e * e
    }

    /// `(V(b) - V(a)) / (b - a)`, written without the division.
    fn discrete_force(&self, a: f64, b: f64) -> f64 {
        0.5 * self.stiffness_n_m * (a + b) + 0.25 * self.cubic_n_m3 * (a + b) * (a * a + b * b)
    }

    /// Derivative of [`Self::discrete_force`] with respect to `b`.
    fn discrete_slope(&self, a: f64, b: f64) -> f64 {
        0.5 * self.stiffness_n_m + 0.25 * self.cubic_n_m3 * (a * a + 2.0 * a * b + 3.0 * b * b)
    }
}

impl Component for Spring {
    type State = f64;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Spring",
        state_family: "extension",
        schema_grammar: "extension f64; finite with finite potential energy",
        codec_grammar: "one u64 word: the bits of extension",
        codec_version: 1,
    });

    fn encode_state(&self, state: &f64, words: &mut Vec<u64>) -> bool {
        if !(state.is_finite() && self.stored_energy_j(state).is_ok_and(f64::is_finite)) {
            return false;
        }
        words.push(state.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<f64> {
        let &[word] = words else { return None };
        let state = f64::from_bits(word);
        (state.is_finite() && self.stored_energy_j(&state).is_ok_and(f64::is_finite))
            .then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([self.stiffness_n_m.to_bits(), self.cubic_n_m3.to_bits()]);
    }

    fn state_dimensions(&self) -> Option<Dims> {
        integrated_flow_dims(&self.ports[0])
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        if self.cubic_n_m3 == 0.0 {
            Class::ExactLinear
        } else {
            Class::Smooth
        }
    }

    fn stored_energy_j(&self, extension_m: &f64) -> Result<f64, ElementError> {
        Ok(self.potential(*extension_m))
    }

    fn propose(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        new: &mut f64,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let (a, b) = (*old, old + dt_s * (inputs[0] - inputs[1]));
        *new = b;
        let force_n = self.discrete_force(a, b);
        outputs[0] = force_n;
        outputs[1] = -force_n;
        let stored_change_j = force_n * (b - a);
        // The kernel books `dt f_a F - dt f_b F`. When both ends move
        // together those two products are large and cancel, so their
        // rounding is set by the common travel, not by the stretch.
        let paired = dt_s * force_n.abs() * (inputs[0].abs() + inputs[1].abs());
        let scale =
            self.potential_size(a) + self.potential_size(b) + stored_change_j.abs() + paired;
        Ok(Proposal::Step(Receipt::lossless(
            stored_change_j,
            roundoff(scale),
        )))
    }
}

impl PortTangent for Spring {
    fn jvp(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        let (a, b) = (*old, old + dt_s * (inputs[0] - inputs[1]));
        let d_force = self.discrete_slope(a, b) * dt_s * (d_inputs[0] - d_inputs[1]);
        d_outputs[0] = d_force;
        d_outputs[1] = -d_force;
        Ok(())
    }

    fn vjp(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        // The Jacobian is s [[1, -1], [-1, 1]]: symmetric.
        self.jvp(old, dt_s, inputs, bar_outputs, bar_inputs, cx)
    }
}

impl StageResidual for Spring {
    fn unknowns(&self) -> usize {
        1
    }

    fn initial_guess(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)?;
        z[0] = old + dt_s * (inputs[0] - inputs[1]);
        Ok(())
    }

    fn residual(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        inputs_finite(z)?;
        r[0] = (z[0] - old) - dt_s * (inputs[0] - inputs[1]);
        let force_n = self.discrete_force(*old, z[0]);
        outputs[0] = force_n;
        outputs[1] = -force_n;
        Ok(())
    }

    fn jvp_z(
        &self,
        old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(z)?;
        dr[0] = dz[0];
        let d_force = self.discrete_slope(*old, z[0]) * dz[0];
        d_outputs[0] = d_force;
        d_outputs[1] = -d_force;
        Ok(())
    }

    fn vjp_z(
        &self,
        old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(z)?;
        bar_z[0] = bar_r[0] + self.discrete_slope(*old, z[0]) * (bar_outputs[0] - bar_outputs[1]);
        Ok(())
    }

    fn accept(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut f64,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        inputs_finite(inputs)?;
        inputs_finite(z)?;
        let (a, b) = (*old, z[0]);
        *new = b;
        let force_n = self.discrete_force(a, b);
        let stored_change_j = force_n * (b - a);
        let paired = dt_s * force_n.abs() * (inputs[0].abs() + inputs[1].abs());
        let scale =
            self.potential_size(a) + self.potential_size(b) + stored_change_j.abs() + paired;
        Ok(Receipt::lossless(stored_change_j, roundoff(scale)))
    }
}

/// A viscous damper between ports `a` and `b`, force
/// `damping (f_a - f_b)`. The power it absorbs leaves as heat through port
/// `heat` at the temperature that port receives. Without [`Self::following`]
/// its coefficient is constant; a constitutive law may scale it at the
/// live heat-port temperature and signed relative flow.
#[derive(Debug, Clone)]
pub struct Damper {
    damping_n_s_m: f64,
    ports: [PortSpec; 3],
    law: Option<Arc<dyn DissipationLaw>>,
}

impl Damper {
    /// A damper of `damping_n_s_m`.
    ///
    /// # Errors
    /// A damping coefficient that is not positive and finite.
    pub fn new(damping_n_s_m: f64) -> Result<Self, ElementError> {
        Self::in_domain(PortKind::MechanicalForceVelocity, damping_n_s_m)
    }

    /// The same law in the power domain `kind`: effort per unit flow there,
    /// a rotary damping [N m s/rad] or a resistance [ohm]. Its heat port is
    /// where the Joule or friction heat leaves.
    ///
    /// # Errors
    /// A coefficient that is not positive and finite.
    pub fn in_domain(kind: PortKind, resistance: f64) -> Result<Self, ElementError> {
        Ok(Self {
            damping_n_s_m: positive("damping_n_s_m", resistance)?,
            ports: [
                port("a", Some(kind), PortRole::FlowIn),
                port("b", Some(kind), PortRole::FlowIn),
                heat("heat", PortRole::EffortIn),
            ],
            law: None,
        })
    }

    /// Scale the reference resistance by `law` at the temperature received
    /// through `heat` and the signed relative flow `f_a - f_b`.
    ///
    /// Every proposal and tangent uses the same live inputs. All absorbed
    /// power still leaves through `heat`; no new state or integrator is
    /// introduced. A source-domain refusal, negative factor, or non-finite
    /// response refuses the step rather than clamping the law. The class
    /// stays [`Class::Smooth`]: passivity does not imply a monotone response
    /// or a unique solution of a coupled graph.
    #[must_use]
    pub fn following(mut self, law: Arc<dyn DissipationLaw>) -> Self {
        self.law = Some(law);
        self
    }
}

impl Component for Damper {
    type State = ();
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Damper",
        state_family: "stateless",
        schema_grammar: "()",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.damping_n_s_m.to_bits());
        if let Some(law) = &self.law {
            words.push(u64::from_le_bytes(*b"dissip01"));
            law.identity_words(words);
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, _output_port: usize) -> u64 {
        if self.law.is_none() {
            // Constant damping: forces and heat rate depend only on end
            // velocities (ports 0 and 1); port 2 (temperature) enters only
            // entropy accounting in the receipt.
            (1_u64 << 0) | (1_u64 << 1)
        } else {
            u64::MAX
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        if self.law.is_none() {
            // End forces (ports 0, 1) are linear in end velocities; only the
            // dissipated heat rate (port 2) is quadratic in velocity difference.
            if output_port == 2 {
                (1_u64 << 0) | (1_u64 << 1)
            } else {
                0
            }
        } else {
            u64::MAX
        }
    }

    fn stored_energy_j(&self, _state: &()) -> Result<f64, ElementError> {
        Ok(0.0)
    }

    fn propose(
        &self,
        _old: &(),
        dt_s: f64,
        inputs: &[f64],
        _new: &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let rate = inputs[0] - inputs[1];
        let kelvin = temperature(inputs[2])?;
        let force_n = match &self.law {
            None => self.damping_n_s_m * rate,
            Some(law) => {
                dissipation::response(self.damping_n_s_m, law.as_ref(), kelvin, rate)?.effort
            }
        };
        let loss_w = force_n * rate;
        outputs[0] = force_n;
        outputs[1] = -force_n;
        outputs[2] = -loss_w;
        let dissipated_j = dt_s * loss_w;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / kelvin,
            energy_tolerance_j: roundoff(
                dt_s * (force_n * inputs[0]).abs()
                    + dt_s * (force_n * inputs[1]).abs()
                    + dissipated_j,
            ),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for Damper {
    fn jvp(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        if let Some(law) = &self.law {
            cx.checkpoint()?;
            inputs_finite(inputs)?;
            let response = dissipation::response(
                self.damping_n_s_m,
                law.as_ref(),
                inputs[2],
                inputs[0] - inputs[1],
            )?;
            let d_rate = d_inputs[0] - d_inputs[1];
            let effort =
                response.effort_by_flow * d_rate + response.effort_by_temperature * d_inputs[2];
            let power =
                response.power_by_flow * d_rate + response.power_by_temperature * d_inputs[2];
            d_outputs[0] = effort;
            d_outputs[1] = -effort;
            d_outputs[2] = -power;
            return Ok(());
        }
        let rate = inputs[0] - inputs[1];
        let d_rate = d_inputs[0] - d_inputs[1];
        d_outputs[0] = self.damping_n_s_m * d_rate;
        d_outputs[1] = -self.damping_n_s_m * d_rate;
        d_outputs[2] = -2.0 * self.damping_n_s_m * rate * d_rate;
        Ok(())
    }

    fn vjp(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        if let Some(law) = &self.law {
            cx.checkpoint()?;
            inputs_finite(inputs)?;
            let response = dissipation::response(
                self.damping_n_s_m,
                law.as_ref(),
                inputs[2],
                inputs[0] - inputs[1],
            )?;
            let effort = bar_outputs[0] - bar_outputs[1];
            let along = response.effort_by_flow * effort - response.power_by_flow * bar_outputs[2];
            bar_inputs[0] = along;
            bar_inputs[1] = -along;
            bar_inputs[2] = response.effort_by_temperature * effort
                - response.power_by_temperature * bar_outputs[2];
            return Ok(());
        }
        let rate = inputs[0] - inputs[1];
        let c = self.damping_n_s_m;
        let along = c * (bar_outputs[0] - bar_outputs[1]) - 2.0 * c * rate * bar_outputs[2];
        bar_inputs[0] = along;
        bar_inputs[1] = -along;
        bar_inputs[2] = 0.0;
        Ok(())
    }
}

impl StageResidual for Damper {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)
    }

    fn residual(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let rate = inputs[0] - inputs[1];
        let kelvin = temperature(inputs[2])?;
        let force_n = match &self.law {
            None => self.damping_n_s_m * rate,
            Some(law) => {
                dissipation::response(self.damping_n_s_m, law.as_ref(), kelvin, rate)?.effort
            }
        };
        outputs[0] = force_n;
        outputs[1] = -force_n;
        outputs[2] = -(force_n * rate);
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        Ok(())
    }

    fn accept(
        &self,
        _old: &(),
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _new: &mut (),
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        inputs_finite(inputs)?;
        let rate = inputs[0] - inputs[1];
        let kelvin = temperature(inputs[2])?;
        let force_n = match &self.law {
            None => self.damping_n_s_m * rate,
            Some(law) => {
                dissipation::response(self.damping_n_s_m, law.as_ref(), kelvin, rate)?.effort
            }
        };
        let dissipated_j = dt_s * force_n * rate;
        Ok(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / kelvin,
            energy_tolerance_j: roundoff(
                dt_s * (force_n * inputs[0]).abs()
                    + dt_s * (force_n * inputs[1]).abs()
                    + dissipated_j,
            ),
            residual: 0.0,
            tolerance: 0.0,
        })
    }
}

/// A dissipative branch driven by an effort difference. Ports `a` and `b`
/// receive effort and return opposite flows `g (e_a - e_b)`, positive into
/// the branch at `a`. All absorbed power leaves through port `heat`.
///
/// In an electrical network the coefficient is conductance [S], the efforts
/// are terminal voltages [V], and the flows are currents [A]. In mechanics
/// it is a mobility [m/(N s)]. The heat port receives temperature [K], so the
/// generated entropy is the dissipated energy divided by that temperature.
#[derive(Debug, Clone)]
pub struct Admittance {
    conductance: f64,
    ports: [PortSpec; 3],
}

impl Admittance {
    /// A mechanical mobility `conductance` [m/(N s)].
    ///
    /// # Errors
    /// A coefficient that is not positive and finite.
    pub fn new(conductance: f64) -> Result<Self, ElementError> {
        Self::in_domain(PortKind::MechanicalForceVelocity, conductance)
    }

    /// A dissipative branch in `kind`, with conductance in flow per effort.
    ///
    /// # Errors
    /// A coefficient that is not positive and finite.
    pub fn in_domain(kind: PortKind, conductance: f64) -> Result<Self, ElementError> {
        Ok(Self {
            conductance: positive("conductance", conductance)?,
            ports: [
                port("a", Some(kind), PortRole::EffortIn),
                port("b", Some(kind), PortRole::EffortIn),
                heat("heat", PortRole::EffortIn),
            ],
        })
    }
}

impl Component for Admittance {
    type State = ();
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Admittance",
        state_family: "stateless",
        schema_grammar: "()",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.conductance.to_bits());
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, _output_port: usize) -> u64 {
        // Constant conductance: currents and Joule heat rate depend only on
        // terminal voltages (ports 0 and 1); port 2 (temperature) enters only
        // entropy accounting in the receipt.
        (1_u64 << 0) | (1_u64 << 1)
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        // Terminal currents (ports 0, 1) are linear in terminal voltages; only
        // Joule heat (port 2) is quadratic in voltage difference.
        if output_port == 2 {
            (1_u64 << 0) | (1_u64 << 1)
        } else {
            0
        }
    }

    fn stored_energy_j(&self, _state: &()) -> Result<f64, ElementError> {
        Ok(0.0)
    }

    fn propose(
        &self,
        _old: &(),
        dt_s: f64,
        inputs: &[f64],
        _new: &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let difference = inputs[0] - inputs[1];
        let kelvin = temperature(inputs[2])?;
        let flow = self.conductance * difference;
        let loss_w = flow * difference;
        outputs[0] = flow;
        outputs[1] = -flow;
        outputs[2] = -loss_w;
        let dissipated_j = dt_s * loss_w;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / kelvin,
            energy_tolerance_j: roundoff(
                dt_s * (flow * inputs[0]).abs() + dt_s * (flow * inputs[1]).abs() + dissipated_j,
            ),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for Admittance {
    fn jvp(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        let difference = inputs[0] - inputs[1];
        let d_difference = d_inputs[0] - d_inputs[1];
        d_outputs[0] = self.conductance * d_difference;
        d_outputs[1] = -d_outputs[0];
        d_outputs[2] = -2.0 * self.conductance * difference * d_difference;
        Ok(())
    }

    fn vjp(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        let difference = inputs[0] - inputs[1];
        let along = self.conductance * (bar_outputs[0] - bar_outputs[1])
            - 2.0 * self.conductance * difference * bar_outputs[2];
        bar_inputs[0] = along;
        bar_inputs[1] = -along;
        bar_inputs[2] = 0.0;
        Ok(())
    }
}

impl StageResidual for Admittance {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)
    }

    fn residual(
        &self,
        old: &(),
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        self.propose(old, dt_s, inputs, &mut (), outputs, cx)?;
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        Ok(())
    }

    fn accept(
        &self,
        _old: &(),
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _new: &mut (),
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        inputs_finite(inputs)?;
        let difference = inputs[0] - inputs[1];
        let kelvin = temperature(inputs[2])?;
        let flow = self.conductance * difference;
        let dissipated_j = dt_s * (flow * difference);
        Ok(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / kelvin,
            energy_tolerance_j: roundoff(
                dt_s * (flow * inputs[0]).abs() + dt_s * (flow * inputs[1]).abs() + dissipated_j,
            ),
            residual: 0.0,
            tolerance: 0.0,
        })
    }
}

/// Clock and energy account of a prescribed source
/// ([`Force`], [`FlowSource`], [`Heater`]).
///
/// The clock is summed with the same compensation as the kernel's own, so a
/// source started with the system reads the time a prescribed boundary
/// receives, bit for bit, however many steps have been taken.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SourceAccount {
    /// Time since the start [s].
    pub clock_s: Sum,
    /// Energy that has entered the source through its port [J]; negative when
    /// the source has delivered energy to the system.
    pub energy_in_j: f64,
}

impl SourceAccount {
    /// An account whose clock starts at `time_s`.
    #[must_use]
    pub fn starting_at(time_s: f64) -> Self {
        let mut clock_s = Sum::default();
        clock_s.add(time_s);
        Self {
            clock_s,
            energy_in_j: 0.0,
        }
    }

    /// Time on the source's clock [s].
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.clock_s.value()
    }
}

/// A source clock is two words, not its rounded total: the compensation
/// controls which side of a later waveform knot a resumed step reaches.
pub(super) fn encode_source_account(state: &SourceAccount, words: &mut Vec<u64>) -> bool {
    let clock = state.clock_s.to_words();
    if !(clock.iter().all(|&word| f64::from_bits(word).is_finite())
        && state.time_s().is_finite()
        && state.energy_in_j.is_finite())
    {
        return false;
    }
    words.extend(clock);
    words.push(state.energy_in_j.to_bits());
    true
}

pub(super) fn decode_source_account(words: &[u64]) -> Option<SourceAccount> {
    let &[sum, compensation, energy] = words else {
        return None;
    };
    if !words.iter().all(|&word| f64::from_bits(word).is_finite()) {
        return None;
    }
    let state = SourceAccount {
        clock_s: Sum::from_words([sum, compensation]),
        energy_in_j: f64::from_bits(energy),
    };
    state.time_s().is_finite().then_some(state)
}

/// The step mean of a prescribed value, refused if it is not finite.
fn prescribed(wave: &Waveform, account: &SourceAccount, dt_s: f64) -> Result<f64, ElementError> {
    let value = wave.mean(account.time_s(), dt_s);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ElementError::Input { value })
    }
}

fn source_step(old: &SourceAccount, dt_s: f64, change_j: f64) -> (SourceAccount, Receipt) {
    let mut clock_s = old.clock_s;
    clock_s.add(dt_s);
    let new = SourceAccount {
        clock_s,
        energy_in_j: old.energy_in_j + change_j,
    };
    let scale = old.energy_in_j.abs() + new.energy_in_j.abs() + change_j.abs();
    (new, Receipt::lossless(change_j, roundoff(scale)))
}

/// A prescribed force [N] as a function of time, applied at port `p`. Its
/// stored energy is the account of the work it has exchanged, so a device
/// driven by it still closes its first law.
#[derive(Debug, Clone)]
pub struct Force {
    force_n: Waveform,
    ports: [PortSpec; 1],
}

impl Force {
    /// A force that follows `force_n`.
    #[must_use]
    pub fn new(force_n: Waveform) -> Self {
        Self::in_domain(PortKind::MechanicalForceVelocity, force_n)
    }

    /// The same source in the power domain `kind`: a prescribed torque
    /// [N m] or a source voltage [V].
    #[must_use]
    pub fn in_domain(kind: PortKind, effort: Waveform) -> Self {
        Self {
            force_n: effort,
            ports: [port("p", Some(kind), PortRole::FlowIn)],
        }
    }
}

impl Component for Force {
    type State = SourceAccount;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Force",
        state_family: "source-account",
        schema_grammar: "clock_s: finite running sum and compensation with finite total; \
            energy_in_j finite f64",
        codec_grammar: "three u64 words: Sum::to_words of clock_s, then the bits of energy_in_j",
        codec_version: 1,
    });

    fn encode_state(&self, state: &SourceAccount, words: &mut Vec<u64>) -> bool {
        encode_source_account(state, words)
    }

    fn decode_state(&self, words: &[u64]) -> Option<SourceAccount> {
        decode_source_account(words)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.force_n.identity_words(words);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &SourceAccount) -> Result<f64, ElementError> {
        Ok(state.energy_in_j)
    }

    fn next_event_s(&self, state: &SourceAccount) -> Option<f64> {
        self.force_n.next_event_s(state.clock_s)
    }

    fn limit_dt_s(&self, state: &SourceAccount, proposed_s: f64) -> Result<f64, ElementError> {
        Ok(self.force_n.limit_dt_s(state.clock_s, proposed_s))
    }

    fn propose(
        &self,
        old: &SourceAccount,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SourceAccount,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let force_n = prescribed(&self.force_n, old, dt_s)?;
        outputs[0] = force_n;
        let (next, receipt) = source_step(old, dt_s, dt_s * force_n * inputs[0]);
        *new = next;
        Ok(Proposal::Step(receipt))
    }
}

impl PortTangent for Force {
    fn jvp(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        d_outputs[0] = 0.0;
        Ok(())
    }

    fn vjp(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        bar_inputs[0] = 0.0;
        Ok(())
    }
}

impl StageResidual for Force {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)
    }

    fn residual(
        &self,
        old: &SourceAccount,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        outputs[0] = prescribed(&self.force_n, old, dt_s)?;
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs[0] = 0.0;
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        Ok(())
    }

    fn accept(
        &self,
        old: &SourceAccount,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        new: &mut SourceAccount,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        inputs_finite(inputs)?;
        let force_n = prescribed(&self.force_n, old, dt_s)?;
        let (next, receipt) = source_step(old, dt_s, dt_s * force_n * inputs[0]);
        *new = next;
        Ok(receipt)
    }
}

/// A prescribed flow at port `p`, receiving the effort against which it acts.
/// The output is the waveform's exact average over the step. Positive flow
/// enters the source; an electrical current source supplying a positive
/// current to its connected node therefore has a negative waveform.
///
/// Its [`SourceAccount`] stores the work received (negative when delivered),
/// closing the energy account of a device driven through a common-effort
/// junction. This is the dual of [`Force`].
///
/// [`FlowSource::publishing`] adds a signal output `span` of width two:
/// the waveform's value at the start and at the end of the step. A mean
/// does not say where a flow ends its step; what has to know (a
/// [`Slider`] on a side this source moves) is told through this signal.
#[derive(Debug, Clone)]
pub struct FlowSource {
    flow: Waveform,
    ports: Vec<PortSpec>,
}

impl FlowSource {
    /// A mechanical velocity source [m/s].
    #[must_use]
    pub fn new(flow: Waveform) -> Self {
        Self::in_domain(PortKind::MechanicalForceVelocity, flow)
    }

    /// A source in `kind`: current [A], angular velocity [rad/s], or another
    /// power-conjugate flow, positive into the source.
    #[must_use]
    pub fn in_domain(kind: PortKind, flow: Waveform) -> Self {
        Self {
            flow,
            ports: vec![port("p", Some(kind), PortRole::EffortIn)],
        }
    }

    /// The same source with the signal output `span`: its flow at the
    /// start and at the end of each step, in the waveform's own sign. It
    /// carries no power. Asking twice adds it once.
    #[must_use]
    pub fn publishing(mut self) -> Self {
        if self.ports.len() == 1 {
            let id = StableId::new("span").expect("element port names are valid stable ids");
            self.ports.push(PortSpec::signal_out(
                id,
                NonZeroUsize::MIN.saturating_add(1),
            ));
        }
        self
    }
}

impl Component for FlowSource {
    type State = SourceAccount;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::FlowSource",
        state_family: "source-account",
        schema_grammar: "clock_s: finite running sum and compensation with finite total; \
            energy_in_j finite f64",
        codec_grammar: "three u64 words: Sum::to_words of clock_s, then the bits of energy_in_j",
        codec_version: 1,
    });

    fn encode_state(&self, state: &SourceAccount, words: &mut Vec<u64>) -> bool {
        encode_source_account(state, words)
    }

    fn decode_state(&self, words: &[u64]) -> Option<SourceAccount> {
        decode_source_account(words)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.flow.identity_words(words);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &SourceAccount) -> Result<f64, ElementError> {
        Ok(state.energy_in_j)
    }

    fn next_event_s(&self, state: &SourceAccount) -> Option<f64> {
        self.flow.next_event_s(state.clock_s)
    }

    fn limit_dt_s(&self, state: &SourceAccount, proposed_s: f64) -> Result<f64, ElementError> {
        Ok(self.flow.limit_dt_s(state.clock_s, proposed_s))
    }

    fn propose(
        &self,
        old: &SourceAccount,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SourceAccount,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let flow = prescribed(&self.flow, old, dt_s)?;
        outputs[0] = flow;
        let (next, receipt) = source_step(old, dt_s, dt_s * inputs[0] * flow);
        if self.ports.len() > 1 {
            // At the two ends of the interval the mean was taken over.
            let start_s = old.time_s();
            for (slot, time_s) in [start_s, start_s + dt_s].into_iter().enumerate() {
                let value = self.flow.value_at(time_s);
                if !value.is_finite() {
                    return Err(ElementError::Input { value });
                }
                outputs[1 + slot] = value;
            }
        }
        *new = next;
        Ok(Proposal::Step(receipt))
    }
}

impl PortTangent for FlowSource {
    fn jvp(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        bar_inputs[0] = 0.0;
        Ok(())
    }
}

impl StageResidual for FlowSource {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)
    }

    fn residual(
        &self,
        old: &SourceAccount,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        // Reuse the exact mean and optional endpoint signal, discarding the
        // private candidate: source clocks advance only when the step accepts.
        let mut candidate = *old;
        self.propose(old, dt_s, inputs, &mut candidate, outputs, cx)?;
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        Ok(())
    }

    fn accept(
        &self,
        old: &SourceAccount,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        new: &mut SourceAccount,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        inputs_finite(inputs)?;
        let flow = prescribed(&self.flow, old, dt_s)?;
        let (next, receipt) = source_step(old, dt_s, dt_s * inputs[0] * flow);
        *new = next;
        Ok(receipt)
    }
}

/// A body that stores heat. Port `heat` receives the heat rate into it [W] and
/// returns its mean temperature over the step [K].
///
/// [`HeatCapacity::new`] takes one capacity [J/K]; its stored energy is measured
/// from absolute zero, `C T`. [`HeatCapacity::following`] takes the capacity of
/// the body's material at several temperatures and refuses to leave them.
///
/// [`HeatCapacity::publishing`] adds a signal output `temperature`: the
/// body's temperature at the start of the step [K]. It carries no power. A
/// law that reads it (a damping form, a relaxation time) is therefore held
/// over the step at the temperature the step began with, which is
/// first-order feedback; refine the step for it.
#[derive(Debug, Clone)]
pub struct HeatCapacity {
    /// The one capacity, or that of the first point.
    capacity_j_k: f64,
    /// Where the capacity is known. Empty: one capacity at every temperature.
    points: Arc<[CapacityPoint]>,
    /// Two points differ in capacity.
    varies: bool,
    ports: Vec<PortSpec>,
}

/// A temperature, the capacity there, and the energy a body stores there.
#[derive(Debug, Clone, Copy)]
struct CapacityPoint {
    kelvin: f64,
    capacity_j_k: f64,
    energy_j: f64,
}

impl HeatCapacity {
    /// A body of `capacity_j_k`.
    ///
    /// # Errors
    /// A capacity that is not positive and finite.
    pub fn new(capacity_j_k: f64) -> Result<Self, ElementError> {
        Ok(Self {
            capacity_j_k: positive("capacity_j_k", capacity_j_k)?,
            points: Arc::new([]),
            varies: false,
            ports: vec![heat("heat", PortRole::FlowIn)],
        })
    }

    /// A body whose capacity [J/K] runs in straight lines between `points` of
    /// temperature [K] and capacity.
    ///
    /// The heat it takes up between two temperatures is the area under those
    /// lines. A step finds its end from that area piece by piece, each by the
    /// root of a quadratic, without iteration. The stored energy counts the
    /// first capacity from absolute zero to the first point, so a body whose
    /// points all have one capacity stores `C T` and steps as
    /// [`HeatCapacity::new`] does, to the bit.
    ///
    /// A state, step or heat impulse outside the points is refused with
    /// [`ElementError::Law`]. The last capacity is never held beyond them.
    ///
    /// # Errors
    /// Fewer than two points, temperatures that do not increase from above
    /// zero, or a capacity that is not positive and finite.
    pub fn following(points: &[(f64, f64)]) -> Result<Self, ElementError> {
        if points.len() < 2 {
            return Err(ElementError::Table {
                what: "a heat capacity over temperature needs two points",
            });
        }
        let mut known: Vec<CapacityPoint> = Vec::with_capacity(points.len());
        for &(kelvin, capacity) in points {
            let kelvin = temperature(kelvin)?;
            let capacity_j_k = positive("capacity_j_k", capacity)?;
            let energy_j = match known.last() {
                None => capacity_j_k * kelvin,
                Some(before) if before.kelvin < kelvin => {
                    let across = kelvin - before.kelvin;
                    let rise = capacity_j_k - before.capacity_j_k;
                    finite("slope of a heat capacity [J/K^2]", rise / across)?;
                    before.energy_j + (0.5 * before.capacity_j_k + 0.5 * capacity_j_k) * across
                }
                Some(_) => {
                    return Err(ElementError::Table {
                        what: "the temperatures of a heat capacity must increase",
                    });
                }
            };
            known.push(CapacityPoint {
                kelvin,
                capacity_j_k,
                energy_j: finite("stored energy [J]", energy_j)?,
            });
        }
        let first = known[0].capacity_j_k;
        Ok(Self {
            varies: known
                .iter()
                .any(|point| point.capacity_j_k.to_bits() != first.to_bits()),
            points: known.into(),
            ..Self::new(first)?
        })
    }

    /// The temperatures [K] between which the capacity is known. `None`: one
    /// capacity at every temperature.
    #[must_use]
    pub fn covers(&self) -> Option<(f64, f64)> {
        Some((self.points.first()?.kelvin, self.points.last()?.kelvin))
    }

    /// `kelvin`, where the capacity is known there.
    fn admit(&self, kelvin: f64) -> Result<f64, ElementError> {
        match self.covers() {
            Some((first, last)) if !(first..=last).contains(&kelvin) => Err(ElementError::Law {
                reason: format!(
                    "the material's heat capacity is known from {first} K to {last} K, and the body would be at {kelvin} K"
                ),
            }),
            _ => Ok(kelvin),
        }
    }

    /// The start of the line that ends at point `upper`, and its slope [J/K^2].
    fn line(&self, upper: usize) -> (CapacityPoint, f64) {
        let (from, to) = (self.points[upper - 1], self.points[upper]);
        let slope = (to.capacity_j_k - from.capacity_j_k) / (to.kelvin - from.kelvin);
        (from, slope)
    }

    /// The end of the line a temperature lies on: to the right of a point, and
    /// to the left of the last.
    fn line_at(&self, kelvin: f64) -> usize {
        let after = self.points.partition_point(|point| point.kelvin <= kelvin);
        after.clamp(1, self.points.len() - 1)
    }

    /// The capacity at a temperature [J/K].
    fn capacity_at(&self, kelvin: f64) -> Result<f64, ElementError> {
        let kelvin = self.admit(kelvin)?;
        if !self.varies {
            return Ok(self.capacity_j_k);
        }
        let upper = self.line_at(kelvin);
        Ok(self.capacity_on_line(upper, kelvin))
    }

    fn capacity_on_line(&self, upper: usize, t: f64) -> f64 {
        let (start, slope) = self.line(upper);
        let end = self.points[upper];
        // Evaluate from the nearer endpoint so the knots stay exact.
        let near = if t - start.kelvin < end.kelvin - t {
            start
        } else {
            end
        };
        near.capacity_j_k + slope * (t - near.kelvin)
    }

    /// Sum over the lines from the colder to the warmer temperature of
    /// `part(capacity at the piece's start, slope, start, end)`, negative where
    /// `next` is the colder. No difference of two stored energies is taken, so
    /// a small change loses nothing.
    fn between(&self, old: f64, next: f64, part: impl Fn(f64, f64, f64, f64) -> f64) -> f64 {
        let (low, high) = (old.min(next), old.max(next));
        let last = self.points.partition_point(|point| point.kelvin < high);
        let mut sum = 0.0;
        for upper in self.line_at(low)..=last.clamp(1, self.points.len() - 1) {
            let (from, slope) = self.line(upper);
            let (start, end) = (from.kelvin.max(low), self.points[upper].kelvin.min(high));
            let capacity = self.capacity_on_line(upper, start);
            sum += part(capacity, slope, start, end);
        }
        if next < old { -sum } else { sum }
    }

    /// The heat [J] that takes the body from `old` to `next`.
    fn heat_between(&self, old: f64, next: f64) -> Result<f64, ElementError> {
        if !self.varies {
            return Ok(self.capacity_j_k * (self.admit(next)? - self.admit(old)?));
        }
        Ok(self.between(
            self.admit(old)?,
            self.admit(next)?,
            |capacity, slope, start, end| {
                let across = end - start;
                across * (capacity + 0.5 * slope * across)
            },
        ))
    }

    /// The temperature the body reaches from `old` with `heat_j` more. Of a
    /// body of one capacity at every temperature it may be zero or less.
    fn after(&self, old: f64, heat_j: f64) -> Result<f64, ElementError> {
        if !self.varies {
            return self.admit(self.admit(old)? + heat_j / self.capacity_j_k);
        }
        finite("heat over the step [J]", heat_j)?;
        let warming = heat_j > 0.0;
        let (mut at, mut left) = (self.admit(old)?, heat_j);
        // The line the body enters by this heat: at a point, the one beyond it.
        let mut upper = self
            .points
            .partition_point(|point| point.kelvin < at || (warming && point.kelvin <= at));
        while left.abs() > 0.0 {
            if upper == 0 || upper == self.points.len() {
                let (first, last) = (self.points[0], self.points[self.points.len() - 1]);
                return Err(ElementError::Law {
                    reason: format!(
                        "the material's heat capacity is known from {} K to {} K, and {heat_j} J in one step take the body from {old} K out of that range",
                        first.kelvin, last.kelvin
                    ),
                });
            }
            let knot = self.points[if warming { upper } else { upper - 1 }];
            let end = knot.kelvin;
            let capacity = self.capacity_on_line(upper, at);
            let across = end - at;
            let room = across * capacity.midpoint(knot.capacity_j_k);
            if left.abs() == room.abs() {
                return Ok(end);
            }
            if left.abs() < room.abs() {
                // C(T)^2 is affine in heat. Work in fractions of this
                // segment so squaring a large or tiny capacity stays finite.
                let fraction = left / room;
                if fraction == 0.0 {
                    return Ok(at);
                }
                let scale = capacity.max(knot.capacity_j_k);
                let (a, b) = (capacity / scale, knot.capacity_j_k / scale);
                let there = ((1.0 - fraction) * a * a + fraction * b * b).sqrt();
                let next = at + across * (fraction * (a + b) / (a + there));
                return Ok(next.clamp(at.min(end), at.max(end)));
            }
            left -= room;
            at = end;
            upper = if warming { upper + 1 } else { upper - 1 };
        }
        Ok(at)
    }

    /// The capacity where a step ends [J/K].
    fn capacity_after(&self, old: f64, dt_s: f64, inputs: &[f64]) -> Result<f64, ElementError> {
        if self.points.is_empty() {
            return Ok(self.capacity_j_k);
        }
        self.capacity_at(self.after(old, dt_s * inputs[0])?)
    }

    /// The size of the terms in the balance of a step, for its rounding [J].
    fn balance_scale(&self, old: f64, next: f64) -> Result<f64, ElementError> {
        if !self.varies {
            return Ok(self.capacity_j_k * (old.abs() + next.abs()));
        }
        Ok(self.stored_energy_j(&old)?
            + self.stored_energy_j(&next)?
            + self.capacity_at(old)? * old
            + self.capacity_at(next)? * next)
    }

    /// The same body with the signal output `temperature`, its temperature
    /// at the start of each step. Asking twice adds it once.
    #[must_use]
    pub fn publishing(mut self) -> Self {
        if self.ports.len() == 1 {
            let id = StableId::new("temperature").expect("element port names are valid stable ids");
            self.ports.push(PortSpec::signal_out(id, NonZeroUsize::MIN));
        }
        self
    }
}

impl Component for HeatCapacity {
    type State = f64;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::HeatCapacity",
        state_family: "temperature",
        schema_grammar: "temperature_k: positive finite f64 with finite thermal energy",
        codec_grammar: "one u64 word: the bits of temperature_k",
        codec_version: 1,
    });

    fn encode_state(&self, state: &f64, words: &mut Vec<u64>) -> bool {
        if !(temperature(*state).is_ok() && self.stored_energy_j(state).is_ok_and(f64::is_finite)) {
            return false;
        }
        words.push(state.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<f64> {
        let &[word] = words else { return None };
        let state = temperature(f64::from_bits(word)).ok()?;
        self.stored_energy_j(&state)
            .is_ok_and(f64::is_finite)
            .then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.capacity_j_k.to_bits());
        // The words of one capacity end here, as they did before there were points.
        if !self.points.is_empty() {
            words.push(u64::from_le_bytes(*b"heatcrv1"));
            words.push(self.points.len() as u64);
            for point in self.points.iter() {
                words.extend([point.kelvin.to_bits(), point.capacity_j_k.to_bits()]);
            }
        }
    }

    fn state_dimensions(&self) -> Option<Dims> {
        Some(Dims([0, 0, 0, 1, 0, 0]))
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        if self.varies {
            Class::Smooth
        } else {
            Class::ExactLinear
        }
    }

    fn stored_energy_j(&self, temperature_k: &f64) -> Result<f64, ElementError> {
        let kelvin = self.admit(*temperature_k)?;
        if !self.varies {
            return Ok(self.capacity_j_k * kelvin);
        }
        let (from, slope) = self.line(self.line_at(kelvin));
        let across = kelvin - from.kelvin;
        Ok(from.energy_j + across * (from.capacity_j_k + 0.5 * slope * across))
    }

    fn propose(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        new: &mut f64,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let heat_j = dt_s * inputs[0];
        let next = self.after(*old, heat_j)?;
        if !(next > 0.0) {
            // A constant capacity holds only above absolute zero; a step that
            // would cross it is too long for the heat it carries.
            return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s });
        }
        *new = next;
        outputs[0] = 0.5 * (old + next);
        // The published temperature is the one the step began with.
        if let Some(published) = outputs.get_mut(1) {
            *published = *old;
        }
        let scale = self.balance_scale(*old, next)?;
        Ok(Proposal::Step(Receipt::lossless(heat_j, roundoff(scale))))
    }

    fn receive_heat_impulse(
        &self,
        old: &f64,
        port: usize,
        heat_j: f64,
        new: &mut f64,
        cx: &Cx<'_>,
    ) -> Result<Option<HeatImpulseReceipt>, ElementError> {
        cx.checkpoint()?;
        if port != 0 {
            return Ok(None);
        }
        nonnegative("heat impulse [J]", heat_j)?;
        let old_k = self.admit(temperature(*old)?)?;
        // The temperature at which `heat_j` carries the entropy the body gains.
        let (next_k, rep_k) = if self.varies {
            let next_k = self.after(old_k, heat_j)?;
            let entropy_j_k = self.between(old_k, next_k, |capacity, slope, start, end| {
                let across = end - start;
                (capacity - slope * start) * (across / start).ln_1p() + slope * across
            });
            let rep_k = if entropy_j_k > 0.0 {
                (heat_j / entropy_j_k).clamp(old_k, next_k)
            } else {
                old_k
            };
            (next_k, rep_k)
        } else {
            let delta_k = finite(
                "heat impulse temperature rise [K]",
                heat_j / self.capacity_j_k,
            )?;
            let next_k = self.admit(temperature(old_k + delta_k)?)?;
            let ratio = delta_k / old_k;
            let rep_k = if ratio == 0.0 {
                old_k
            } else {
                delta_k / ratio.ln_1p()
            };
            (next_k, rep_k)
        };
        *new = next_k;
        let scale = self.balance_scale(old_k, next_k)? + heat_j;
        Ok(Some(HeatImpulseReceipt {
            receipt: Receipt::lossless(heat_j, roundoff(scale)),
            temperature_k: rep_k,
        }))
    }
}

impl PortTangent for HeatCapacity {
    fn jvp(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        let there = self.capacity_after(*old, dt_s, inputs)?;
        d_outputs[0] = 0.5 * dt_s / there * d_inputs[0];
        // The published start temperature does not depend on the heat of
        // this step.
        if let Some(published) = d_outputs.get_mut(1) {
            *published = 0.0;
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        let there = self.capacity_after(*old, dt_s, inputs)?;
        bar_inputs[0] = 0.5 * dt_s / there * bar_outputs[0];
        Ok(())
    }
}

impl StageResidual for HeatCapacity {
    fn unknowns(&self) -> usize {
        1
    }

    fn initial_guess(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)?;
        // A guess of the inputs may lie beyond the points; the solved step may not.
        z[0] = match self.after(*old, dt_s * inputs[0]) {
            Ok(next) if next.is_finite() && next > 0.0 => next,
            _ => *old,
        };
        Ok(())
    }

    fn residual(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        let next = temperature(z[0])?;
        r[0] = self.heat_between(*old, next)? - dt_s * inputs[0];
        outputs[0] = 0.5 * (old + next);
        if let Some(published) = outputs.get_mut(1) {
            *published = *old;
        }
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        dr[0] = self.capacity_at(temperature(z[0])?)? * dz[0];
        d_outputs[0] = 0.5 * dz[0];
        if let Some(published) = d_outputs.get_mut(1) {
            *published = 0.0;
        }
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &f64,
        _dt_s: f64,
        _inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        bar_z[0] = self.capacity_at(temperature(z[0])?)? * bar_r[0] + 0.5 * bar_outputs[0];
        Ok(())
    }

    fn accept(
        &self,
        old: &f64,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut f64,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        inputs_finite(inputs)?;
        self.admit(*old)?;
        let next = self.admit(temperature(z[0])?)?;
        *new = next;
        let heat_j = dt_s * inputs[0];
        let scale = self.balance_scale(*old, next)? + heat_j.abs();
        Ok(Receipt::lossless(heat_j, roundoff(scale)))
    }
}

/// A thermal conductance [W/K] between heat ports `a` and `b`. Heat
/// `G (T_a - T_b)` enters at `a` and leaves at `b`; it stores nothing and
/// generates `G (T_a - T_b)^2 / (T_a T_b)` of entropy per second. It declares
/// its stored entropy, zero, so the kernel audits each step's generation
/// against the entropy its heat carries through the two ports.
#[derive(Debug, Clone)]
pub struct Conductance {
    conductance_w_k: f64,
    ports: [PortSpec; 2],
}

impl Conductance {
    /// A conductance of `conductance_w_k`.
    ///
    /// # Errors
    /// A conductance that is not positive and finite.
    pub fn new(conductance_w_k: f64) -> Result<Self, ElementError> {
        Ok(Self {
            conductance_w_k: positive("conductance_w_k", conductance_w_k)?,
            ports: [heat("a", PortRole::EffortIn), heat("b", PortRole::EffortIn)],
        })
    }
}

impl Component for Conductance {
    type State = ();
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Conductance",
        state_family: "stateless",
        schema_grammar: "()",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.conductance_w_k.to_bits());
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, _state: &()) -> Result<f64, ElementError> {
        Ok(0.0)
    }

    fn stored_entropy_j_per_k(&self, _state: &()) -> Result<Option<f64>, ElementError> {
        Ok(Some(0.0))
    }

    fn propose(
        &self,
        _old: &(),
        dt_s: f64,
        inputs: &[f64],
        _new: &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        let (hot, cold) = (temperature(inputs[0])?, temperature(inputs[1])?);
        let rate_w = self.conductance_w_k * (hot - cold);
        outputs[0] = rate_w;
        outputs[1] = -rate_w;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dt_s * self.conductance_w_k * (hot - cold) * (hot - cold)
                / (hot * cold),
            energy_tolerance_j: roundoff(dt_s * rate_w.abs()),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for Conductance {
    fn jvp(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        let d_rate = self.conductance_w_k * (d_inputs[0] - d_inputs[1]);
        d_outputs[0] = d_rate;
        d_outputs[1] = -d_rate;
        Ok(())
    }

    fn vjp(
        &self,
        old: &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        // The Jacobian is G [[1, -1], [-1, 1]]: symmetric.
        self.jvp(old, dt_s, inputs, bar_outputs, bar_inputs, cx)
    }
}

impl StageResidual for Conductance {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)
    }

    fn residual(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        let (hot, cold) = (temperature(inputs[0])?, temperature(inputs[1])?);
        let rate_w = self.conductance_w_k * (hot - cold);
        outputs[0] = rate_w;
        outputs[1] = -rate_w;
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        Ok(())
    }

    fn accept(
        &self,
        _old: &(),
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _new: &mut (),
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        let (hot, cold) = (temperature(inputs[0])?, temperature(inputs[1])?);
        let rate_w = self.conductance_w_k * (hot - cold);
        Ok(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dt_s * self.conductance_w_k * (hot - cold) * (hot - cold)
                / (hot * cold),
            energy_tolerance_j: roundoff(dt_s * rate_w.abs()),
            residual: 0.0,
            tolerance: 0.0,
        })
    }
}

/// A Joule heater: electrical power [W], prescribed or commanded, turned into
/// heat at the temperature port `heat` receives. Its stored energy is the
/// account of the energy it has delivered (negative), and the conversion
/// generates `P / T` of entropy per second.
#[derive(Debug, Clone)]
pub struct Heater {
    /// The prescribed power, or `None` when the signal input `command` sets it.
    power_w: Option<Waveform>,
    ports: Vec<PortSpec>,
}

impl Heater {
    /// A heater that follows `power_w`.
    ///
    /// # Errors
    /// A power that is negative at some time: Joule heating only turns work
    /// into heat.
    pub fn new(power_w: Waveform) -> Result<Self, ElementError> {
        nonnegative("power_w", power_w.lowest())?;
        Ok(Self {
            power_w: Some(power_w),
            ports: vec![heat("heat", PortRole::EffortIn)],
        })
    }

    /// A heater whose power [W] the signal input `command` sets, held over
    /// the step. A negative command refuses, as Joule heating only turns work
    /// into heat: a feedback law that can ask for cooling reaches it through
    /// a [`SignalLimiter`] with lower bound 0.
    #[must_use]
    pub fn commanded() -> Self {
        let id = StableId::new("command").expect("element port names are valid stable ids");
        Self {
            power_w: None,
            ports: vec![
                heat("heat", PortRole::EffortIn),
                PortSpec::signal_in(id, NonZeroUsize::MIN),
            ],
        }
    }

    /// The power over the step: the prescribed mean, non-negative by
    /// construction, or the command.
    fn power(&self, old: &SourceAccount, dt_s: f64, inputs: &[f64]) -> Result<f64, ElementError> {
        match &self.power_w {
            Some(wave) => Ok(prescribed(wave, old, dt_s)?.max(0.0)),
            None => nonnegative("commanded heater power [W]", inputs[1]),
        }
    }
}

impl Component for Heater {
    type State = SourceAccount;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Heater",
        state_family: "source-account",
        schema_grammar: "clock_s: finite running sum and compensation with finite total; \
            energy_in_j finite f64",
        codec_grammar: "three u64 words: Sum::to_words of clock_s, then the bits of energy_in_j",
        codec_version: 1,
    });

    fn encode_state(&self, state: &SourceAccount, words: &mut Vec<u64>) -> bool {
        encode_source_account(state, words)
    }

    fn decode_state(&self, words: &[u64]) -> Option<SourceAccount> {
        decode_source_account(words)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        match &self.power_w {
            Some(wave) => wave.identity_words(words),
            None => words.push(u64::from_le_bytes(*b"command ")),
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &SourceAccount) -> Result<f64, ElementError> {
        Ok(state.energy_in_j)
    }

    fn next_event_s(&self, state: &SourceAccount) -> Option<f64> {
        self.power_w.as_ref()?.next_event_s(state.clock_s)
    }

    fn limit_dt_s(&self, state: &SourceAccount, proposed_s: f64) -> Result<f64, ElementError> {
        let wave = self.power_w.as_ref();
        Ok(wave.map_or(proposed_s, |w| w.limit_dt_s(state.clock_s, proposed_s)))
    }

    fn propose(
        &self,
        old: &SourceAccount,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SourceAccount,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        let kelvin = temperature(inputs[0])?;
        let power_w = self.power(old, dt_s, inputs)?;
        outputs[0] = -power_w;
        let (next, mut receipt) = source_step(old, dt_s, -dt_s * power_w);
        *new = next;
        receipt.dissipated_j = dt_s * power_w;
        receipt.entropy_generated_j_per_k = dt_s * power_w / kelvin;
        Ok(Proposal::Step(receipt))
    }
}

impl PortTangent for Heater {
    fn jvp(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        d_outputs[0] = if self.power_w.is_some() {
            0.0
        } else {
            -d_inputs[1]
        };
        Ok(())
    }

    fn vjp(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        bar_inputs[0] = 0.0;
        if self.power_w.is_none() {
            bar_inputs[1] = -bar_outputs[0];
        }
        Ok(())
    }
}

impl StageResidual for Heater {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)
    }

    fn residual(
        &self,
        old: &SourceAccount,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        let _ = temperature(inputs[0])?;
        let power_w = self.power(old, dt_s, inputs)?;
        outputs[0] = -power_w;
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs[0] = 0.0;
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &SourceAccount,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        Ok(())
    }

    fn accept(
        &self,
        old: &SourceAccount,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        new: &mut SourceAccount,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        let kelvin = temperature(inputs[0])?;
        let power_w = self.power(old, dt_s, inputs)?;
        let (next, mut receipt) = source_step(old, dt_s, -dt_s * power_w);
        *new = next;
        receipt.dissipated_j = dt_s * power_w;
        receipt.entropy_generated_j_per_k = dt_s * power_w / kelvin;
        Ok(receipt)
    }
}

/// A lossless gyrator between ports `a` and `b`, which may be in different
/// power domains: the effort at each port is `ratio` times the flow at the
/// other, with opposite signs, so the power entering at one port leaves at
/// the other.
///
/// It is the ideal DC machine. With its constant as `ratio` [N m/A, the same
/// number in V s/rad], port `a` in a current loop and port `b` on a rotor,
/// both joined as members of common-flow junctions, a positive loop current
/// drives the rotor with torque `ratio i` and a positive rotor speed puts
/// the back-EMF `ratio w` against the loop. Each port receives a flow and
/// returns an effort: `e_a = ratio f_b` and `e_b = -ratio f_a`.
#[derive(Debug, Clone)]
pub struct Gyrator {
    ratio: f64,
    ports: [PortSpec; 2],
}

impl Gyrator {
    /// A gyrator of `ratio` between the power domains `kind_a` and `kind_b`.
    ///
    /// # Errors
    /// A ratio that is zero or not finite.
    pub fn new(kind_a: PortKind, kind_b: PortKind, ratio: f64) -> Result<Self, ElementError> {
        if !(ratio.is_finite() && ratio != 0.0) {
            return Err(ElementError::Parameter {
                name: "ratio",
                value: ratio,
            });
        }
        Ok(Self {
            ratio,
            ports: [
                port("a", Some(kind_a), PortRole::FlowIn),
                port("b", Some(kind_b), PortRole::FlowIn),
            ],
        })
    }
}

impl Component for Gyrator {
    type State = ();
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Gyrator",
        state_family: "stateless",
        schema_grammar: "()",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.ratio.to_bits());
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, _state: &()) -> Result<f64, ElementError> {
        Ok(0.0)
    }

    fn propose(
        &self,
        _old: &(),
        dt_s: f64,
        inputs: &[f64],
        _new: &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        inputs_finite(inputs)?;
        outputs[0] = self.ratio * inputs[1];
        outputs[1] = -self.ratio * inputs[0];
        // The two port powers are equal and opposite products of the same
        // three numbers; what is left is their rounding.
        Ok(Proposal::Step(Receipt::lossless(
            0.0,
            roundoff(2.0 * dt_s * (self.ratio * inputs[0] * inputs[1]).abs()),
        )))
    }
}

impl PortTangent for Gyrator {
    fn jvp(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        d_outputs[0] = self.ratio * d_inputs[1];
        d_outputs[1] = -self.ratio * d_inputs[0];
        Ok(())
    }

    fn vjp(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        bar_inputs[0] = -self.ratio * bar_outputs[1];
        bar_inputs[1] = self.ratio * bar_outputs[0];
        Ok(())
    }
}

impl StageResidual for Gyrator {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        _old: &(),
        _dt_s: f64,
        inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)
    }

    fn residual(
        &self,
        old: &(),
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        self.propose(old, dt_s, inputs, &mut (), outputs, cx)?;
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &(),
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        Ok(())
    }

    fn accept(
        &self,
        _old: &(),
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _new: &mut (),
        _cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        inputs_finite(inputs)?;
        Ok(Receipt::lossless(
            0.0,
            roundoff(2.0 * dt_s * (self.ratio * inputs[0] * inputs[1]).abs()),
        ))
    }
}
