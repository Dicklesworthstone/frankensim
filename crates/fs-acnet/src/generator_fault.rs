//! A wound-field generator that feeds a fault (FE bead B-W2-GEN.2, plan §5.5
//! and §6.15).
//!
//! # Representation
//! In the positive sequence the machine is an EMF behind a reactance, and both
//! change with the time after the fault:
//! - at once `E'' = V_1 + j X''_d I_1` behind `X''_d`, from the recorded
//!   prefault state;
//! - when the damper's current has gone, `E' = V_1 + j X'_d I_1` behind `X'_d`;
//! - at last the field voltage the excitation keeps up, behind `X_d`.
//!
//! Its negative and zero sequence stay `Z_2` and `Z_0`. The network's sources
//! carry `Z_2` in the positive sequence too, so their EMF is set to the value
//! that gives `V_1 = E - j X I_1` at the terminals. The faulted network is
//! linear, so one or two solves say how `I_1` follows that EMF, and one more is
//! the state itself, checked against that equation.
//!
//! # What the field does
//! [`FaultField::Held`] keeps the prefault field voltage, which gives the
//! classical decrement. [`FaultField::Excited`] follows the datasheet:
//! - a PMG or AREP excitation has its own supply. The current the datasheet says
//!   it sustains is that of a terminal fault, so the field's ceiling is
//!   `X_d I_sustained`. A fault that leaves more than the set voltage at the
//!   terminals has the regulator hold that voltage instead. Nothing is said
//!   past the datasheet's duration;
//! - a shunt excitation is fed from the terminals. It holds the set voltage
//!   where the field that one terminal volt asks for is below what one terminal
//!   volt gives, and otherwise collapses to nothing. A bolted three-phase fault
//!   at the terminals always collapses. Any other fault needs the exciter's
//!   ceiling, which datasheets seldom state: [`AcNetError::MissingInput`]
//!   (`shunt_field_ceiling`).
//!
//! # In between
//! The rotor's two d-axis currents decay by the state equation of
//! [`fs_phs::wound_field`], here with the terminal voltage that the network
//! gives. Every phasor of the network then is
//! `x(t) = x'' q(t) + x_sustained (1 - p(t))`, with `q` and `p` sums of the same
//! two exponentials ([`GeneratorDecrement::weights`]). At the terminals this is
//! the datasheet's own decrement, with `T''_d` and `T'_d`. A device sees this
//! current over time, and not its first value for ever (plan §5.5).

use fs_exec::Cx;
use fs_math::c64::C64;
use fs_math::det;
use fs_phs::wound_field::{Excitation, WoundFieldMachine};

use crate::generator::TURNS;
use crate::{
    AcNetError, ElementCurrents, ElementKind, FaultBranch, FaultRegime, NetworkReport, NetworkSpec,
    PreparedFault, RegulatedGenerator, SequenceComponents, solve,
};

/// What a generator fault does not say.
pub const GENERATOR_FAULT_NO_CLAIM: &str = "the fundamental current by the datasheet's d-axis reactances in both axes and the short-circuit time constants; not the DC offset, saturation, the exciter's own lag (the field takes its last value at once), a change of speed, or anything after a device opens";
/// Below this share of `E'` the terminals count as shorted.
const SHORTED: f64 = 1e-9;
/// The largest relative difference between two statements of one rating.
const SAME: f64 = 1e-9;

/// What the generator's field does after the fault.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FaultField {
    /// The field voltage stays at its prefault value.
    Held,
    /// The excitation of the machine's datasheet (module docs).
    Excited {
        /// For a shunt excitation, the field voltage it reaches at the rated
        /// terminal voltage, in open-circuit phase volts.
        shunt_ceiling_v: Option<f64>,
    },
}

/// What [`generator_fault`] is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorFaultStudy {
    /// The fault.
    pub branches: Vec<FaultBranch>,
    /// The field.
    pub field: FaultField,
    /// The largest difference from `V_1 = E - j X I_1`, and of the prefault
    /// voltage from the regulator's set value, in volts.
    pub voltage_tol_v: f64,
}

/// The machine and the faulted network with one EMF behind one reactance.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorFaultState {
    /// The positive-sequence EMF, in volts.
    pub emf_v: C64,
    /// The reactance in front of it, in ohms.
    pub reactance_ohm: f64,
    /// Line-to-neutral terminal voltages by sequence, in volts.
    pub voltage_v: SequenceComponents,
    /// Line currents out of the machine by sequence, in amperes.
    pub current_a: SequenceComponents,
    /// The network.
    pub network: NetworkReport,
}

/// What decides the current that is left at last.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SustainedBasis {
    /// The prefault field voltage behind `X_d`.
    PrefaultField,
    /// The field that gives the datasheet's sustained current at a terminal
    /// fault, behind `X_d`.
    DatasheetCurrent,
    /// The regulator holds the set voltage at the terminals.
    RegulatedVoltage,
    /// A shunt excitation without the voltage it needs: no current.
    ShuntCollapse,
}

impl SustainedBasis {
    /// The basis' name in a record.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::PrefaultField => "prefault_field",
            Self::DatasheetCurrent => "datasheet_current",
            Self::RegulatedVoltage => "regulated_voltage",
            Self::ShuntCollapse => "shunt_collapse",
        }
    }
}

/// How the first state passes into the last.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorDecrement {
    /// `E'` behind `X'_d`: the state between the two decays, which the law
    /// itself does not use.
    pub transient: GeneratorFaultState,
    /// The last state; `None` when the machine gives nothing.
    pub sustained: Option<GeneratorFaultState>,
    /// What decides it.
    pub basis: SustainedBasis,
    /// The two decay rates, the slower first, in 1/s.
    pub rates_per_s: [f64; 2],
    /// How long the law holds, in seconds: the datasheet's duration of the
    /// sustained current; `None` without one.
    pub lasts_s: Option<f64>,
    /// `q` as amplitudes of the two exponentials.
    initial: [f64; 2],
    /// `p`, the same.
    forced: [f64; 2],
}

impl GeneratorDecrement {
    /// The shares `[q, 1 - p]` of the first and of the last state in every
    /// phasor of the network at `time_s` after the fault; `None` before it or
    /// past [`Self::lasts_s`].
    #[must_use]
    pub fn weights(&self, time_s: f64) -> Option<[f64; 2]> {
        let known = time_s >= 0.0 && self.lasts_s.is_none_or(|last| time_s <= last);
        let sum = |amplitudes: [f64; 2]| {
            let [slow, fast] = self.rates_per_s.map(|rate| det::exp(-rate * time_s));
            amplitudes[0].mul_add(slow, amplitudes[1] * fast)
        };
        known.then(|| [sum(self.initial), 1.0 - sum(self.forced)])
    }
}

/// What [`generator_fault`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorFaultReport {
    /// The regime the network was prepared for.
    pub regime: FaultRegime,
    /// Positive-sequence terminal voltage before the fault, in volts.
    pub prefault_voltage_v: C64,
    /// Positive-sequence current out of the machine before it, in amperes.
    pub prefault_current_a: C64,
    /// `E''` behind `X''_d`: the state at once after the fault.
    pub subtransient: GeneratorFaultState,
    /// What follows; `None` for [`FaultRegime::FirstCycle`].
    pub decrement: Option<GeneratorDecrement>,
    /// [`GENERATOR_FAULT_NO_CLAIM`].
    pub no_claim: &'static str,
}

impl GeneratorFaultReport {
    /// The current into `element` at its terminal `terminal`, `time_s` after
    /// the fault, in amperes. `None` for an element or terminal the faulted
    /// network does not have, a current it does not determine, or a time the
    /// law does not reach. A first-cycle study reaches only time zero.
    #[must_use]
    pub fn current(&self, element: &str, terminal: usize, time_s: f64) -> Option<C64> {
        let read = |state: &GeneratorFaultState| {
            let found = state.network.elements.iter().find(|e| e.id == element)?;
            match &found.currents {
                ElementCurrents::Computed(into) => into.get(terminal).copied(),
                ElementCurrents::Indeterminate(_) => None,
            }
        };
        let first = read(&self.subtransient)?;
        let Some(decrement) = &self.decrement else {
            return (0.0..=0.0).contains(&time_s).then_some(first);
        };
        let [share, rest] = decrement.weights(time_s)?;
        let last = match &decrement.sustained {
            Some(state) => read(state)?,
            None => C64::ZERO,
        };
        Some(first.scale(share) + last.scale(rest))
    }
}

/// The faulted network with the machine's sources in it.
struct Faulted<'a> {
    network: NetworkSpec,
    generator: &'a RegulatedGenerator,
    sources: [usize; 3],
    voltage_tol_v: f64,
    /// `[I_1 without the machine's EMF, I_1 per volt of it]`.
    response: [C64; 2],
}

fn bad(generator: &RegulatedGenerator, reason: &'static str) -> AcNetError {
    AcNetError::BadGeneratorFault {
        element: generator.id.clone(),
        reason,
    }
}

impl Faulted<'_> {
    /// The network with `emf` in the machine's sources, and its terminals'
    /// voltage and current by sequence.
    fn at(
        &mut self,
        emf: C64,
        cx: &Cx<'_>,
    ) -> Result<(NetworkReport, SequenceComponents, SequenceComponents), AcNetError> {
        for (i, turn) in self.sources.into_iter().zip(TURNS) {
            if let ElementKind::TheveninSource { emf: own, .. } = &mut self.network.elements[i].kind
            {
                *own = emf * turn;
            }
        }
        let report = solve(&self.network, cx)?;
        let terminals = self.generator.terminals(&report)?;
        Ok((report, terminals.voltage, terminals.current))
    }

    /// `emf_v` behind `reactance_ohm`.
    fn behind(
        &mut self,
        emf_v: C64,
        reactance_ohm: f64,
        cx: &Cx<'_>,
    ) -> Result<GeneratorFaultState, AcNetError> {
        let reactance = C64::new(0.0, reactance_ohm);
        let extra = reactance - self.generator.z2_ohm;
        let [own, per_volt] = self.response;
        let source = (emf_v - extra * own) / (C64::ONE + extra * per_volt);
        if !(source.re.is_finite() && source.im.is_finite()) {
            return Err(bad(
                self.generator,
                "the network resonates with its reactance, so no EMF gives its state",
            ));
        }
        let (network, voltage_v, current_a) = self.at(source, cx)?;
        let off = voltage_v.positive - (emf_v - reactance * current_a.positive);
        if off.abs() > self.voltage_tol_v {
            return Err(bad(
                self.generator,
                "the solved network misses its EMF behind its reactance by more than voltage_tol_v",
            ));
        }
        Ok(GeneratorFaultState {
            emf_v,
            reactance_ohm,
            voltage_v,
            current_a,
            network,
        })
    }

    /// The state with the set voltage at the terminals, from `state`, whose
    /// voltage is not zero.
    fn regulated(
        &mut self,
        state: &GeneratorFaultState,
        cx: &Cx<'_>,
    ) -> Result<GeneratorFaultState, AcNetError> {
        let ratio = self.generator.set_phase_v() / state.voltage_v.positive.abs();
        self.behind(state.emf_v.scale(ratio), state.reactance_ohm, cx)
    }
}

/// `[slower, faster]` decay and the amplitudes of `q` and `p`.
struct Decay {
    rates_per_s: [f64; 2],
    initial: [f64; 2],
    forced: [f64; 2],
}

/// The rotor's state equation in a network that leaves the share `share` of
/// `E''` at the terminals. `a'` and `a''` are the machine's two currents before
/// the fault.
fn decay(machine: &WoundFieldMachine, share: f64, before: [f64; 2]) -> Option<Decay> {
    let [xd, x1, x2] = machine.direct_ohm();
    let card = machine.card();
    let (slow_s, fast_s) = (card.td_transient_s, card.td_subtransient_s);
    // Terminal volts per ampere of `a' + a''`.
    let m = share * x2;
    let (y1, y2) = (1.0 / x1 - 1.0 / xd, 1.0 / x2 - 1.0 / x1);
    let a = [
        [(y1 * m - 1.0) / slow_s, y1 * m / slow_s],
        [y2 * m / fast_s, (y2 * m - 1.0) / fast_s],
    ];
    let half = 0.5 * (a[0][0] + a[1][1]);
    let gap = 0.5 * (a[0][0] - a[1][1]);
    let root = gap.mul_add(gap, a[0][1] * a[1][0]).sqrt();
    let rates_per_s = [-(half + root), -(half - root)];
    // The sum of the two parts of `exp(A t) v`, per unit of that of `v`.
    let sum = |v: [f64; 2]| {
        let total = v[0] + v[1];
        let slope = (a[0][0] + a[1][0]).mul_add(v[0], (a[0][1] + a[1][1]) * v[1]);
        let fast = -(slope / total + rates_per_s[0]) / (rates_per_s[1] - rates_per_s[0]);
        [1.0 - fast, fast]
    };
    // `A^-1` times the field's place in the equation, up to a factor.
    let found = Decay {
        rates_per_s,
        initial: sum(before),
        forced: sum([a[1][1], -a[1][0]]),
    };
    let all = found.rates_per_s.iter().chain(&found.initial);
    (all.chain(&found.forced).all(|x| x.is_finite()) && found.rates_per_s[0] > 0.0).then_some(found)
}

/// Whether the datasheet is of the generator's rated voltage and the network's
/// frequency.
pub(crate) fn same_rating(
    generator: &RegulatedGenerator,
    machine: &WoundFieldMachine,
    frequency_hz: f64,
) -> bool {
    let card = machine.card();
    let same = |a: f64, b: f64| (a - b).abs() <= SAME * b.abs();
    same(card.rated_line_v, generator.rated_line_v)
        && same(
            card.angular_frequency_rad_s,
            std::f64::consts::TAU * frequency_hz,
        )
}

/// Refuse a machine, a network or a prefault state that do not belong
/// together.
fn check(
    prepared: &PreparedFault,
    generator: &RegulatedGenerator,
    machine: &WoundFieldMachine,
    sources: [usize; 3],
) -> Result<(), AcNetError> {
    let kept = prepared.nonlinear_elements();
    if !kept.is_empty() {
        return Err(AcNetError::OutsideCompensationDomain {
            elements: kept.into_iter().map(str::to_string).collect(),
        });
    }
    if !same_rating(generator, machine, prepared.network.frequency_hz) {
        return Err(bad(
            generator,
            "its datasheet has another rated voltage or frequency than the network's",
        ));
    }
    let first = prepared.regime == FaultRegime::FirstCycle;
    for (i, e) in prepared.network.elements.iter().enumerate() {
        let other = match e.kind {
            ElementKind::TheveninSource { .. } => !first && !sources.contains(&i),
            ElementKind::IdealSource { .. } | ElementKind::CurrentSource { .. } => true,
            _ => false,
        };
        if other {
            return Err(bad(
                generator,
                "another source feeds the fault; its share is known only for a motor in the first cycle",
            ));
        }
    }
    Ok(())
}

/// The last state and what decides it. `field_v` is the prefault field voltage
/// as a phasor.
fn sustained(
    faulted: &mut Faulted<'_>,
    machine: &WoundFieldMachine,
    field: FaultField,
    transient: &GeneratorFaultState,
    field_v: C64,
    cx: &Cx<'_>,
) -> Result<(Option<GeneratorFaultState>, SustainedBasis, Option<f64>), AcNetError> {
    let [xd, ..] = machine.direct_ohm();
    let card = machine.card();
    let generator = faulted.generator;
    let FaultField::Excited { shunt_ceiling_v } = field else {
        let state = faulted.behind(field_v, xd, cx)?;
        return Ok((Some(state), SustainedBasis::PrefaultField, None));
    };
    if card.excitation == Excitation::Shunt {
        let terminal_v = transient.voltage_v.positive.abs();
        if terminal_v <= SHORTED * transient.emf_v.abs() {
            return Ok((None, SustainedBasis::ShuntCollapse, None));
        }
        let ceiling_v = shunt_ceiling_v.ok_or_else(|| AcNetError::MissingInput {
            element: generator.id.clone(),
            input: "shunt_field_ceiling",
        })?;
        if !(ceiling_v.is_finite() && ceiling_v > 0.0) {
            return Err(bad(
                generator,
                "its shunt field ceiling must be finite and positive",
            ));
        }
        let asked = transient.voltage_v.positive + C64::new(0.0, xd) * transient.current_a.positive;
        if asked.abs() / terminal_v >= ceiling_v / machine.rated_phase_v() {
            return Ok((None, SustainedBasis::ShuntCollapse, None));
        }
        let state = faulted.behind(field_v, xd, cx)?;
        let state = faulted.regulated(&state, cx)?;
        return Ok((Some(state), SustainedBasis::RegulatedVoltage, None));
    }
    // An admitted card with its own supply states the current.
    let datasheet = card.sustained.ok_or_else(|| AcNetError::MissingInput {
        element: generator.id.clone(),
        input: "sustained_current",
    })?;
    let ceiling_v = xd * datasheet.current_pu * machine.rated_current_a();
    let state = faulted.behind(field_v.scale(ceiling_v / field_v.abs()), xd, cx)?;
    let lasts_s = Some(datasheet.duration_s);
    if state.voltage_v.positive.abs() > generator.set_phase_v() {
        let state = faulted.regulated(&state, cx)?;
        return Ok((Some(state), SustainedBasis::RegulatedVoltage, lasts_s));
    }
    Ok((Some(state), SustainedBasis::DatasheetCurrent, lasts_s))
}

/// The current that `generator` feeds into a fault, over time.
///
/// `prepared` is the network [`crate::hold_voltage`] returned, through
/// [`crate::prepare_fault`]; `machine` is the generator's datasheet. In the
/// first cycle motors may feed the fault as `prepare_fault` represents them,
/// and only that state is given. In a later regime the generator is the only
/// source.
///
/// # Errors
/// - [`AcNetError::BadGeneratorFault`] for a datasheet of another rating, a
///   prefault voltage away from the set value, another source, a network that
///   loads the machine as a capacitor would, or a tolerance that is not met;
/// - [`AcNetError::MissingInput`] (`shunt_field_ceiling`), as the module docs
///   say;
/// - [`AcNetError::OutsideCompensationDomain`] for a kept load or a
///   current-limited source;
/// - [`AcNetError::BadRegulatedGenerator`] for a network without its elements;
/// - any error of [`crate::solve`] on the faulted network.
pub fn generator_fault(
    prepared: &PreparedFault,
    generator: &RegulatedGenerator,
    machine: &WoundFieldMachine,
    study: &GeneratorFaultStudy,
    cx: &Cx<'_>,
) -> Result<GeneratorFaultReport, AcNetError> {
    if !(study.voltage_tol_v.is_finite() && study.voltage_tol_v > 0.0) {
        return Err(bad(generator, "voltage_tol_v must be finite and positive"));
    }
    let sources = generator.sources(&prepared.network)?;
    check(prepared, generator, machine, sources)?;
    let before = generator.terminals(&prepared.prefault_state)?;
    let (voltage, current) = (before.voltage.positive, before.current.positive);
    if (voltage.abs() - generator.set_phase_v()).abs() > study.voltage_tol_v {
        return Err(bad(
            generator,
            "its prefault voltage is not the set one; prepare the network that hold_voltage returned",
        ));
    }
    let [xd, x1, x2] = machine.direct_ohm();
    let internal = |x: f64| voltage + C64::new(0.0, x) * current;
    let (field_v, transient_v, subtransient_v) = (internal(xd), internal(x1), internal(x2));

    let mut faulted = Faulted {
        network: prepared.with_branches(&study.branches)?,
        generator,
        sources,
        voltage_tol_v: study.voltage_tol_v,
        response: [C64::ZERO; 2],
    };
    let whole = faulted.at(subtransient_v, cx)?.2.positive;
    faulted.response = if prepared.regime == FaultRegime::FirstCycle {
        let half_v = subtransient_v.scale(0.5);
        let per_volt = (whole - faulted.at(half_v, cx)?.2.positive) / half_v;
        [whole - per_volt * subtransient_v, per_volt]
    } else {
        [C64::ZERO, whole / subtransient_v]
    };
    let subtransient = faulted.behind(subtransient_v, x2, cx)?;
    let decrement = if prepared.regime == FaultRegime::FirstCycle {
        None
    } else {
        let transient = faulted.behind(transient_v, x1, cx)?;
        let (sustained, basis, lasts_s) =
            sustained(&mut faulted, machine, study.field, &transient, field_v, cx)?;
        let share = (subtransient.voltage_v.positive / subtransient_v).re;
        let slow_a = transient_v.abs() / x1;
        let rotor = [slow_a, subtransient_v.abs() / x2 - slow_a];
        let decay = (-SHORTED..=1.0 + SHORTED)
            .contains(&share)
            .then(|| decay(machine, share.clamp(0.0, 1.0), rotor))
            .flatten()
            .ok_or_else(|| {
                bad(
                    generator,
                    "the faulted network loads it as a capacitor would, which its decrement does not describe",
                )
            })?;
        Some(GeneratorDecrement {
            transient,
            sustained,
            basis,
            rates_per_s: decay.rates_per_s,
            lasts_s,
            initial: decay.initial,
            forced: decay.forced,
        })
    };
    Ok(GeneratorFaultReport {
        regime: prepared.regime,
        prefault_voltage_v: voltage,
        prefault_current_a: current,
        subtransient,
        decrement,
        no_claim: GENERATOR_FAULT_NO_CLAIM,
    })
}
