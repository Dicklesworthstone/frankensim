//! A three-phase generator whose voltage regulator holds its terminals (FE
//! bead B-W2-GEN.1).
//!
//! An automatic voltage regulator moves the field until the terminals are at
//! the set voltage. In the steady state the machine therefore shows its
//! positive sequence no impedance at the terminals, and the other two
//! sequences their own, with `I` the current out of its lines:
//!
//! ```text
//! V_1 = set voltage    V_2 = -Z2 I_2    V_0 = -Z0 I_0
//! ```
//!
//! # The solve
//! Any positive-sequence impedance gives these terminals, once the EMF behind
//! it is the one that puts `V_1` at the set voltage. [`hold_voltage`] takes
//! `Z2` for it, so that the machine is a [`SequenceSource`], which is
//! reciprocal, and turns and scales the EMF by `set / V_1` until `V_1` is
//! within the tolerance. `V_1` is proportional to the EMF on a linear network,
//! which has no other source, so its second solve is already there. The first
//! EMF is above the set voltage by the drop of the full derated current, so
//! that a load with a least voltage is approached from above.
//!
//! The EMF found is a number of this solve, not the machine's internal
//! voltage, and `Z2` in its place is not the machine's reactance. A fault, a
//! motor start or any other change is a different calculation.
//!
//! # The limit
//! The regulator holds the voltage as far as the machine and its engine can
//! carry the load. The caller states that as the datasheet's derated apparent
//! and active power for the site ([`GeneratorCapability`]). Nothing here
//! derates, and a machine without the statement is refused
//! ([`AcNetError::MissingInput`]). When the load at the set voltage asks for
//! more, the limit is active and the voltage is not held. What it falls to is
//! not in a datasheet, so the answer is [`AcNetError::GeneratorLimitActive`]
//! with what the load asks for and what the machine has, and no voltages.
//!
//! # Not covered
//! - Another source in the network: engines share a load by their governors.
//! - A motor beyond its slip of largest power, which is starting or stalled:
//!   a regulator takes tenths of a second to answer, and a start is over or
//!   lost by then. It is refused.
//! - A single-phase machine, and one whose neutral is not brought out.

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::regulator::RegulatedState;
use crate::shaft::{ShaftLoadControls, ShaftLoadReport, carry_with, largest_power_slip};
use crate::{
    AcNetError, ElementCurrents, ElementKind, NetworkReport, NetworkSpec, NonlinearControls,
    Rotation, SequenceComponents, SequenceSource, SequenceSourceElements, sequence_components,
    solve, solve_nonlinear,
};

/// The most network solves [`VoltageHoldControls::max_solves`] may ask for.
pub const MAX_VOLTAGE_HOLD_SOLVES: usize = 100;
/// `a^2` and `a`, the turns of phases b and c in the rotation a, b, c.
pub(crate) const TURNS: [C64; 3] = [
    C64::ONE,
    C64::new(-0.5, -0.866_025_403_784_438_6),
    C64::new(-0.5, 0.866_025_403_784_438_6),
];
/// What the result does not say.
pub const VOLTAGE_HOLD_NO_CLAIM: &str = "the steady state with the positive-sequence terminal voltage at its set value; not a motor start, a fault, a voltage dip or recovery, harmonics, or how long the engine carries the load";

/// What a generator carries continuously at its site, from its datasheet
/// after the datasheet's own derating.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneratorCapability {
    /// Apparent power at the rated voltage, three phases, in VA. It limits
    /// the largest line current.
    pub apparent_va: f64,
    /// Active power of the engine, in watts.
    pub power_w: f64,
}

/// A four-wire three-phase generator with a voltage regulator.
#[derive(Debug, Clone, PartialEq)]
pub struct RegulatedGenerator {
    /// Its id. Its elements are `{id}.a`, `{id}.b`, `{id}.c` and `{id}.n`.
    pub id: String,
    /// Line nodes in the machine's own rotation: b lags a.
    pub lines: [String; 3],
    /// The neutral node.
    pub neutral: String,
    /// The regulator's set voltage between lines, in volts RMS.
    pub set_line_v: f64,
    /// The rated voltage between lines, in volts RMS, at which the apparent
    /// power is stated.
    pub rated_line_v: f64,
    /// Negative-sequence impedance, in ohms; not zero.
    pub z2_ohm: C64,
    /// Zero-sequence impedance, in ohms, with three times any impedance from
    /// the star point to `neutral`.
    pub z0_ohm: C64,
    /// What it carries at its site; `None` is refused.
    pub capability: Option<GeneratorCapability>,
}

/// What [`hold_voltage`] is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct VoltageHoldControls {
    /// The largest `|V_1 - set|`, line to neutral, in volts.
    pub voltage_tol_v: f64,
    /// The most network solves for one set of slips,
    /// `1..=`[`MAX_VOLTAGE_HOLD_SOLVES`].
    pub max_solves: usize,
    /// The nonlinear steady state's controls; `None` solves a linear network
    /// directly.
    pub solve: Option<NonlinearControls>,
    /// Motors that state a power instead of a slip. Their `solve` is not
    /// used.
    pub shaft_loads: Option<ShaftLoadControls>,
}

/// A load on a generator, or what the generator has for one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneratorLoad {
    /// Largest line current, in amperes RMS.
    pub line_current_a: f64,
    /// Active power out of the terminals, three phases, in watts.
    pub power_w: f64,
}

/// What [`hold_voltage`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct VoltageHoldReport {
    /// Line-to-neutral terminal voltages by sequence, in volts.
    pub voltage_v: SequenceComponents,
    /// Line currents out of the machine by sequence, in amperes.
    pub current_a: SequenceComponents,
    /// What the network takes.
    pub load: GeneratorLoad,
    /// Reactive power out of the terminals, in var.
    pub reactive_var: f64,
    /// What the machine has.
    pub capability: GeneratorLoad,
    /// Network solves used at the reported slips.
    pub solves: usize,
    /// The motors that state a power, at their slips.
    pub shaft_loads: Option<ShaftLoadReport>,
    /// The network with the EMF and the slips found.
    pub network: NetworkSpec,
    /// Its steady state.
    pub steady_state: RegulatedState,
    /// [`VOLTAGE_HOLD_NO_CLAIM`].
    pub no_claim: &'static str,
}

fn finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

impl RegulatedGenerator {
    fn bad(&self, reason: &'static str) -> AcNetError {
        AcNetError::BadRegulatedGenerator {
            element: self.id.clone(),
            reason,
        }
    }

    /// The set voltage from line to neutral, in volts.
    pub(crate) fn set_phase_v(&self) -> f64 {
        self.set_line_v / 3.0_f64.sqrt()
    }

    /// What the machine has: the derated apparent power as a line current at
    /// the rated voltage, and the engine's power.
    pub(crate) fn limits(&self) -> Result<GeneratorLoad, AcNetError> {
        let Some(c) = self.capability else {
            return Err(AcNetError::MissingInput {
                element: self.id.clone(),
                input: "derated_capability",
            });
        };
        let line_current_a = c.apparent_va / (3.0_f64.sqrt() * self.rated_line_v);
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !(positive(c.apparent_va) && positive(c.power_w) && positive(line_current_a)) {
            return Err(
                self.bad("its derated apparent and active power must be finite and positive")
            );
        }
        if c.power_w > c.apparent_va {
            return Err(self.bad("its derated active power is above its apparent power"));
        }
        Ok(GeneratorLoad {
            line_current_a,
            power_w: c.power_w,
        })
    }

    /// The machine as network elements, its EMF at the first value the solve
    /// tries. The network declares the star point when there is one.
    ///
    /// # Errors
    /// [`AcNetError::MissingInput`] without a capability,
    /// [`AcNetError::BadRegulatedGenerator`] for a value out of range, and
    /// [`AcNetError::BadSequenceSource`] as [`SequenceSource::elements`].
    pub fn elements(&self) -> Result<SequenceSourceElements, AcNetError> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !(positive(self.set_line_v) && positive(self.rated_line_v)) {
            return Err(self.bad("its set and rated voltages must be finite and positive"));
        }
        let limits = self.limits()?;
        let first = C64::new(
            self.set_phase_v() + self.z2_ohm.abs() * limits.line_current_a,
            0.0,
        );
        SequenceSource {
            lines: self.lines.clone(),
            neutral: self.neutral.clone(),
            emf_v: TURNS.map(|turn| first * turn),
            z1_ohm: self.z2_ohm,
            z2_ohm: self.z2_ohm,
            z0_ohm: self.z0_ohm,
        }
        .elements(&self.id)
    }

    /// The machine's three line sources in `spec`, a to c.
    pub(crate) fn sources(&self, spec: &NetworkSpec) -> Result<[usize; 3], AcNetError> {
        let mut found = [0; 3];
        for ((slot, phase), line) in found.iter_mut().zip(["a", "b", "c"]).zip(&self.lines) {
            let id = format!("{}.{phase}", self.id);
            let place = spec.elements.iter().position(|e| {
                e.id == id
                    && matches!(&e.kind, ElementKind::TheveninSource { pos, z, .. }
                        if pos == line && *z == self.z2_ohm)
            });
            *slot = place.ok_or_else(|| {
                self.bad("the network does not hold the elements it was built into")
            })?;
        }
        Ok(found)
    }

    /// Refuse a network this steady state does not describe.
    pub(crate) fn check_network(
        &self,
        spec: &NetworkSpec,
        sources: &[usize],
        loaded: Option<&ShaftLoadControls>,
    ) -> Result<(), AcNetError> {
        self.check_alone(spec, sources)?;
        for e in &spec.elements {
            if let ElementKind::InductionMotor(m) = &e.kind {
                m.check(&e.id)?;
                let solved = loaded.is_some_and(|c| c.motors.iter().any(|l| l.element == e.id));
                if !solved && m.slip > largest_power_slip(m) {
                    return Err(AcNetError::BadInductionMotor {
                        element: e.id.clone(),
                        reason: "is beyond its slip of largest power, so it is starting or stalled; a regulated generator's steady state does not describe that",
                    });
                }
            }
        }
        Ok(())
    }

    /// Refuse a network with a source that is not among `sources`.
    pub(crate) fn check_alone(
        &self,
        spec: &NetworkSpec,
        sources: &[usize],
    ) -> Result<(), AcNetError> {
        let other = spec.elements.iter().enumerate().any(|(i, e)| {
            matches!(
                e.kind,
                ElementKind::TheveninSource { .. }
                    | ElementKind::IdealSource { .. }
                    | ElementKind::CurrentSource { .. }
                    | ElementKind::CurrentLimitedSource { .. }
            ) && !sources.contains(&i)
        });
        if other {
            return Err(self
                .bad("the network has another source, and what each of them gives is not stated"));
        }
        Ok(())
    }

    /// The terminals in a solved network.
    pub(crate) fn terminals(&self, report: &NetworkReport) -> Result<Terminals, AcNetError> {
        let node = |name: &String| {
            let found = report.node_voltages.iter().find(|n| &n.node == name);
            found
                .map(|n| n.voltage)
                .ok_or(AcNetError::NonFiniteSolution)
        };
        let neutral = node(&self.neutral)?;
        let mut voltage = [C64::ZERO; 3];
        let mut current = [C64::ZERO; 3];
        for (k, phase) in ["a", "b", "c"].iter().enumerate() {
            let id = format!("{}.{phase}", self.id);
            voltage[k] = node(&self.lines[k])? - neutral;
            let element = report.elements.iter().find(|e| e.id == id);
            current[k] = match element.map(|e| &e.currents) {
                Some(ElementCurrents::Computed(into)) => -into[0],
                _ => return Err(AcNetError::NonFiniteSolution),
            };
        }
        let parts = |set| {
            sequence_components(set, Rotation::Abc).map_err(|_| AcNetError::NonFiniteSolution)
        };
        let power = (0..3).fold(C64::ZERO, |s, k| s + voltage[k] * current[k].conj());
        Ok(Terminals {
            voltage: parts(voltage)?,
            current: parts(current)?,
            line_current_a: current.iter().fold(0.0, |m, i| i.abs().max(m)),
            power,
        })
    }
}

/// The machine's terminals in one solved network.
pub(crate) struct Terminals {
    pub(crate) voltage: SequenceComponents,
    pub(crate) current: SequenceComponents,
    pub(crate) line_current_a: f64,
    /// Out of the machine, in VA.
    pub(crate) power: C64,
}

/// The network with the voltage held, at the slips it states.
pub(crate) struct Held {
    pub(crate) network: NetworkSpec,
    pub(crate) steady_state: RegulatedState,
    pub(crate) terminals: Terminals,
    pub(crate) solves: usize,
}

impl Held {
    /// `network` solved once with `emf` in the machine's elements.
    pub(crate) fn of(
        mut network: NetworkSpec,
        generator: &RegulatedGenerator,
        emf: C64,
        controls: &VoltageHoldControls,
        cx: &Cx<'_>,
    ) -> Result<Self, AcNetError> {
        for (i, turn) in generator.sources(&network)?.into_iter().zip(TURNS) {
            if let ElementKind::TheveninSource { emf: own, .. } = &mut network.elements[i].kind {
                *own = emf * turn;
            }
        }
        let steady_state = match &controls.solve {
            Some(c) => RegulatedState::Nonlinear(solve_nonlinear(&network, c, cx)?),
            None => RegulatedState::Linear(solve(&network, cx)?),
        };
        let terminals = generator.terminals(steady_state.network())?;
        Ok(Self {
            network,
            steady_state,
            terminals,
            solves: 1,
        })
    }
}

pub(crate) fn hold(
    spec: &NetworkSpec,
    generator: &RegulatedGenerator,
    sources: [usize; 3],
    controls: &VoltageHoldControls,
    cx: &Cx<'_>,
) -> Result<Held, AcNetError> {
    let set = C64::new(generator.set_phase_v(), 0.0);
    let mut network = spec.clone();
    for solves in 1..=controls.max_solves {
        let steady_state = match &controls.solve {
            Some(c) => RegulatedState::Nonlinear(solve_nonlinear(&network, c, cx)?),
            None => RegulatedState::Linear(solve(&network, cx)?),
        };
        let terminals = generator.terminals(steady_state.network())?;
        let positive = terminals.voltage.positive;
        if (positive - set).abs() <= controls.voltage_tol_v {
            return Ok(Held {
                network,
                steady_state,
                terminals,
                solves,
            });
        }
        let ratio = set / positive;
        if !finite(ratio) {
            return Err(generator.bad("its terminals are shorted, so no EMF holds their voltage"));
        }
        for i in sources {
            if let ElementKind::TheveninSource { emf, .. } = &mut network.elements[i].kind {
                *emf = *emf * ratio;
            }
        }
    }
    Err(AcNetError::GeneratorVoltageNotHeld {
        element: generator.id.clone(),
        max_solves: controls.max_solves,
    })
}

/// Solve `spec`, which holds `generator`'s elements
/// ([`RegulatedGenerator::elements`]), with the generator's positive-sequence
/// terminal voltage at its set value (module docs). Phase a of that voltage
/// is at angle zero.
///
/// # Errors
/// - [`AcNetError::MissingInput`] (`derated_capability`) when the generator
///   states none;
/// - [`AcNetError::GeneratorLimitActive`] when the load at the set voltage is
///   above it;
/// - [`AcNetError::BadRegulatedGenerator`] for a value out of range, a network
///   without its elements or with another source, or shorted terminals;
/// - [`AcNetError::BadInductionMotor`] for a motor that is not running;
/// - [`AcNetError::BadVoltageHoldControls`] for `voltage_tol_v` or
///   `max_solves`;
/// - [`AcNetError::GeneratorVoltageNotHeld`] when the solves run out;
/// - any error of [`crate::solve`], [`crate::solve_nonlinear`] or
///   [`crate::carry_shaft_loads`] on the way.
pub fn hold_voltage(
    spec: &NetworkSpec,
    generator: &RegulatedGenerator,
    controls: &VoltageHoldControls,
    cx: &Cx<'_>,
) -> Result<VoltageHoldReport, AcNetError> {
    if !(controls.voltage_tol_v.is_finite() && controls.voltage_tol_v > 0.0) {
        return Err(AcNetError::BadVoltageHoldControls {
            reason: "voltage_tol_v must be finite and positive",
        });
    }
    if !(1..=MAX_VOLTAGE_HOLD_SOLVES).contains(&controls.max_solves) {
        return Err(AcNetError::BadVoltageHoldControls {
            reason: "max_solves must be from 1 to 100",
        });
    }
    // Also checks the generator's own values.
    generator.elements()?;
    let capability = generator.limits()?;
    let sources = generator.sources(spec)?;
    let loaded = controls.shaft_loads.as_ref();
    generator.check_network(spec, &sources, loaded)?;

    let shaft_loads = loaded
        .map(|loads| {
            carry_with(spec, loads, |network| {
                Ok(hold(network, generator, sources, controls, cx)?.steady_state)
            })
        })
        .transpose()?;
    let slips = shaft_loads.as_ref().map_or(spec, |r| &r.network);
    let held = hold(slips, generator, sources, controls, cx)?;
    let load = GeneratorLoad {
        line_current_a: held.terminals.line_current_a,
        power_w: held.terminals.power.re,
    };
    if load.line_current_a > capability.line_current_a || load.power_w > capability.power_w {
        return Err(AcNetError::GeneratorLimitActive {
            element: generator.id.clone(),
            load,
            capability,
        });
    }
    Ok(VoltageHoldReport {
        voltage_v: held.terminals.voltage,
        current_a: held.terminals.current,
        load,
        reactive_var: held.terminals.power.im,
        capability,
        solves: held.solves,
        shaft_loads,
        network: held.network,
        steady_state: held.steady_state,
        no_claim: VOLTAGE_HOLD_NO_CLAIM,
    })
}
