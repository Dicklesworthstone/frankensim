//! Motors that start on a generator (FE bead B-W2-GEN.3, plan §5.5 and §10.3
//! S12-R0).
//!
//! A regulator brings the voltage back within a second or so. While the motor
//! stands still the machine is the EMF it had before the start, behind its
//! transient reactance (or the subtransient one for the first cycles):
//!
//! ```text
//! E = V_1 + j X I_1   before the start, with the voltage held
//! V_1 = E - j X I_1   with the motors at standstill
//! ```
//!
//! [`start_motors`] solves both states. Where the datasheet has a curve of the
//! voltage dip against the applied step, the terminals are put at that dip
//! instead when it is the deeper one. The regulated steady state itself is never
//! the answer: it shows next to no dip.
//!
//! In the other sequences the machine is as in [`crate::hold_voltage`]:
//! `V_2 = -Z_2 I_2` and `V_0 = -Z_0 I_0`. Motors that ran before the start keep
//! their slips.

use fs_exec::Cx;
use fs_math::c64::C64;
use fs_phs::wound_field::WoundFieldMachine;

use crate::generator::{Held, Terminals, hold};
use crate::generator_fault::same_rating;
use crate::regulator::RegulatedState;
use crate::{
    AcNetError, Element, ElementKind, InductionMotor, NetworkReport, NetworkSpec,
    RegulatedGenerator, Rotation, SequenceComponents, VoltageHoldControls, VoltageHoldReport,
    hold_voltage, sequence_components,
};

/// What the result does not say.
pub const MOTOR_START_NO_CLAIM: &str = "one steady state with the starting motors at standstill and the others at the speed they had; not how long the start lasts, whether the motor pulls up, what the regulator and the engine do meanwhile, or whether a contactor or another load drops out";

/// The reactance the EMF stays behind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartReactance {
    /// `X'_d`: the start as a whole.
    Transient,
    /// `X''_d`: its first cycles.
    Subtransient,
}

impl StartReactance {
    /// The name the verb uses.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Transient => "transient",
            Self::Subtransient => "subtransient",
        }
    }
}

/// What gave the voltage during the start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartBasis {
    /// The EMF from before the start behind the reactance.
    InternalEmf,
    /// The datasheet's curve of dip against step, which was deeper.
    DatasheetCurve,
}

impl StartBasis {
    /// The name the verb uses.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::InternalEmf => "internal_emf",
            Self::DatasheetCurve => "datasheet_dip_curve",
        }
    }
}

/// What [`start_motors`] is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct MotorStartStudy {
    /// The motors that start together, each an [`InductionMotor`] of the
    /// network at slip 1.
    pub starting: Vec<String>,
    /// Motors and two-terminal loads whose dip to report beside theirs.
    pub watched: Vec<String>,
    /// The reactance the EMF stays behind.
    pub reactance: StartReactance,
    /// How the voltage is held before the start. Its tolerance and its number
    /// of solves hold for each state.
    pub hold: VoltageHoldControls,
}

/// The voltage at a motor or a load before the start and during it.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementDip {
    /// The element.
    pub element: String,
    /// Before: across a load; for a motor the positive sequence, line to
    /// neutral. In volts.
    pub before_v: f64,
    /// During the start, likewise.
    pub during_v: f64,
    /// The fall as a fraction of `before_v`.
    pub dip: f64,
}

/// What [`start_motors`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct MotorStartReport {
    /// The state before, without the starting motors.
    pub before: VoltageHoldReport,
    /// The EMF held through the start, in volts.
    pub emf_v: C64,
    /// What it stays behind, in ohm.
    pub reactance_ohm: f64,
    /// The power the starting motors take at standstill and the generator's
    /// rated voltage, in VA.
    pub step_va: C64,
    /// The dip of the terminals' positive-sequence voltage with that EMF, as a
    /// fraction.
    pub emf_dip: f64,
    /// The datasheet's dip for the step; `None` without a curve.
    pub curve_dip: Option<f64>,
    /// Which of them the state below is.
    pub basis: StartBasis,
    /// Line-to-neutral terminal voltages by sequence during the start.
    pub voltage_v: SequenceComponents,
    /// Line currents out of the machine by sequence.
    pub current_a: SequenceComponents,
    /// The starting motors, then the watched elements.
    pub dips: Vec<ElementDip>,
    /// Network solves with the motors at standstill.
    pub solves: usize,
    /// The network during the start. With [`StartBasis::InternalEmf`] the
    /// angles are those of the state before; with the curve the terminals'
    /// phase a is at angle zero.
    pub network: NetworkSpec,
    /// Its steady state.
    pub steady_state: RegulatedState,
    /// [`MOTOR_START_NO_CLAIM`].
    pub no_claim: &'static str,
}

fn bad(element: &str, reason: &'static str) -> AcNetError {
    AcNetError::BadMotorStart {
        element: element.to_string(),
        reason,
    }
}

/// The starting motor `id`, refused when it is not one.
fn starter<'a>(
    spec: &'a NetworkSpec,
    study: &MotorStartStudy,
    id: &str,
) -> Result<&'a InductionMotor, AcNetError> {
    let element = spec.elements.iter().find(|e| e.id == id);
    let Some(ElementKind::InductionMotor(motor)) = element.map(|e| &e.kind) else {
        return Err(bad(id, "the network has no induction motor of this id"));
    };
    motor.check(id)?;
    if motor.slip < 1.0 {
        return Err(bad(id, "a starting motor stands still, at slip 1"));
    }
    let loads = study.hold.shaft_loads.as_ref();
    if loads.is_some_and(|l| l.motors.iter().any(|m| m.element == id)) {
        return Err(bad(
            id,
            "a starting motor carries no load yet, so it has no shaft load to solve for",
        ));
    }
    Ok(motor)
}

/// The voltage at `element` ([`ElementDip::before_v`]).
fn voltage_at(network: &NetworkReport, element: &Element) -> Result<f64, AcNetError> {
    let node = |name: &String| {
        let found = network.node_voltages.iter().find(|n| &n.node == name);
        found.map(|n| n.voltage).ok_or_else(|| {
            bad(
                &element.id,
                "its voltage before the start is not in the network without the starting motors",
            )
        })
    };
    match &element.kind {
        ElementKind::Impedance { a, b, .. } | ElementKind::ZipLoad { a, b, .. } => {
            Ok((node(a)? - node(b)?).abs())
        }
        ElementKind::InductionMotor(m) => {
            let [a, b, c] = &m.lines;
            let lines = [node(a)?, node(b)?, node(c)?];
            sequence_components(lines, Rotation::Abc)
                .map(|s| s.positive.abs())
                .map_err(|_| AcNetError::NonFiniteSolution)
        }
        _ => Err(bad(
            &element.id,
            "a dip is reported for motors, impedances and loads",
        )),
    }
}

/// The network with the EMF `emf_v` behind `reactance`, by the secant method on
/// the EMF of the machine's elements, which stay behind `Z_2`. A linear network
/// takes three solves.
fn behind(
    network: NetworkSpec,
    generator: &RegulatedGenerator,
    [emf_v, reactance]: [C64; 2],
    controls: &VoltageHoldControls,
    cx: &Cx<'_>,
) -> Result<Held, AcNetError> {
    let mut trial = Held::of(network, generator, emf_v, controls, cx)?;
    let miss = |t: &Terminals| t.voltage.positive + reactance * t.current.positive - emf_v;
    let mut source = emf_v;
    let mut slope = C64::ONE;
    for solves in 1..=controls.max_solves {
        let off = miss(&trial.terminals);
        if off.abs() <= controls.voltage_tol_v {
            trial.solves = solves;
            return Ok(trial);
        }
        if solves == controls.max_solves {
            break;
        }
        let next = source - off / slope;
        if !(next.re.is_finite() && next.im.is_finite()) {
            return Err(bad(
                &generator.id,
                "the network resonates with its reactance, so no EMF gives its state",
            ));
        }
        trial = Held::of(trial.network, generator, next, controls, cx)?;
        slope = (miss(&trial.terminals) - off) / (next - source);
        source = next;
    }
    Err(AcNetError::MotorStartNotSolved {
        element: generator.id.clone(),
        max_solves: controls.max_solves,
    })
}

/// The dip of `during` from `before`, as a fraction.
fn dip(before: f64, during: f64) -> f64 {
    1.0 - during / before
}

/// Start the motors `study` names on `generator`, whose datasheet is `machine`
/// (module docs). `spec` holds the generator's elements
/// ([`RegulatedGenerator::elements`]) and the starting motors at slip 1.
///
/// # Errors
/// - [`AcNetError::BadMotorStart`] for a starting motor that is not one, a
///   datasheet of another voltage or frequency, and a watched element with no
///   voltage before the start;
/// - [`AcNetError::StepBeyondDipCurve`] when the datasheet's curve ends below the
///   step, so which dip is deeper is not known;
/// - [`AcNetError::MotorStartNotSolved`] when the solves run out;
/// - the refusals of [`hold_voltage`] for the state before the start, among them
///   a load above the capability and a motor that is neither running nor named;
/// - any error of [`crate::solve`] or [`crate::solve_nonlinear`] on the way.
pub fn start_motors(
    spec: &NetworkSpec,
    generator: &RegulatedGenerator,
    machine: &WoundFieldMachine,
    study: &MotorStartStudy,
    cx: &Cx<'_>,
) -> Result<MotorStartReport, AcNetError> {
    if !same_rating(generator, machine, spec.frequency_hz) {
        return Err(bad(
            &generator.id,
            "its datasheet has another rated voltage or frequency than the network's",
        ));
    }
    if study.starting.is_empty() {
        return Err(bad(&generator.id, "no motor starts"));
    }
    let starts = |id: &String| study.starting.contains(id);
    let mut step_va = C64::ZERO;
    for (k, id) in study.starting.iter().enumerate() {
        if study.starting[..k].contains(id) {
            return Err(bad(id, "it is named twice"));
        }
        let standstill = starter(spec, study, id)?.impedance_at(1.0);
        let rated = generator.rated_line_v * generator.rated_line_v;
        step_va = step_va + C64::from_re(rated) / standstill.conj();
    }

    let mut without = spec.clone();
    without.elements.retain(|e| !starts(&e.id));
    let before = hold_voltage(&without, generator, &study.hold, cx)?;
    let (voltage, current) = (before.voltage_v.positive, before.current_a.positive);
    let [_, transient, subtransient] = machine.direct_ohm();
    let reactance_ohm = match study.reactance {
        StartReactance::Transient => transient,
        StartReactance::Subtransient => subtransient,
    };
    let reactance = C64::new(0.0, reactance_ohm);
    let emf_v = voltage + reactance * current;

    // The state before, with its slips, and the motors where `spec` has them.
    let mut network = spec.clone();
    for e in &mut network.elements {
        if let Some(settled) = before.network.elements.iter().find(|s| s.id == e.id) {
            e.clone_from(settled);
        }
    }
    let by_emf = behind(
        network.clone(),
        generator,
        [emf_v, reactance],
        &study.hold,
        cx,
    )?;
    let fall = |held: &Held| dip(voltage.abs(), held.terminals.voltage.positive.abs());
    let emf_dip = fall(&by_emf);
    let curve_dip =
        machine
            .dip_for_step(step_va.abs())
            .map_err(|_| AcNetError::StepBeyondDipCurve {
                element: generator.id.clone(),
                step_va: step_va.abs(),
            })?;
    let mut solves = by_emf.solves;
    let (basis, held) = match curve_dip {
        Some(deeper) if deeper > emf_dip => {
            let lowered = RegulatedGenerator {
                set_line_v: generator.set_line_v * (1.0 - deeper),
                ..generator.clone()
            };
            let sources = generator.sources(&network)?;
            let held = hold(&network, &lowered, sources, &study.hold, cx)?;
            solves += held.solves;
            (StartBasis::DatasheetCurve, held)
        }
        _ => (StartBasis::InternalEmf, by_emf),
    };

    let mut dips = Vec::with_capacity(study.starting.len() + study.watched.len());
    for id in study.starting.iter().chain(&study.watched) {
        let element = (spec.elements.iter().find(|e| e.id == *id))
            .ok_or_else(|| bad(id, "the network has no element of this id"))?;
        let before_v = voltage_at(before.steady_state.network(), element)?;
        let during_v = voltage_at(held.steady_state.network(), element)?;
        if before_v <= 0.0 {
            return Err(bad(id, "it has no voltage before the start"));
        }
        dips.push(ElementDip {
            element: id.clone(),
            before_v,
            during_v,
            dip: dip(before_v, during_v),
        });
    }
    Ok(MotorStartReport {
        before,
        emf_v,
        reactance_ohm,
        step_va,
        emf_dip,
        curve_dip,
        basis,
        voltage_v: held.terminals.voltage,
        current_a: held.terminals.current,
        dips,
        solves,
        network: held.network,
        steady_state: held.steady_state,
        no_claim: MOTOR_START_NO_CLAIM,
    })
}
