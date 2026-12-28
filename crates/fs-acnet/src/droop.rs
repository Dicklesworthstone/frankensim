//! Generators in parallel that share a load by their droop (FE bead
//! B-W2-GEN.2, plan §5.5).
//!
//! Two machines that each hold a voltage and a frequency of their own do not
//! have a common steady state: the network does not say who carries what. A
//! droop does. The governor lets the frequency fall with the active power and
//! the regulator lets the voltage fall with the reactive power
//! ([`Droop`]):
//!
//! ```text
//! f         = no_load_hz - hz_per_w  P
//! |V_1| r3  = set_line_v - v_per_var Q
//! ```
//!
//! with `P` and `Q` out of each machine's terminals, three phases together, and
//! one frequency for all. [`share_load`] finds the machines' EMFs and that
//! frequency by Newton's method, with the network solved at every trial. Two or
//! more machines of which one states no droop are refused as
//! [`AcNetError::UnsupportedConfiguration`]
//! (`parallel_grid_forming_without_droop`).
//!
//! In the other sequences each machine is as in [`crate::hold_voltage`]:
//! `V_2 = -Z_2 I_2` and `V_0 = -Z_0 I_0`. The network's reactances stay those of
//! its own frequency.

use fs_exec::Cx;
use fs_la::factor::lu;
use fs_math::c64::C64;
use fs_math::det;

use crate::generator::{TURNS, Terminals};
use crate::regulator::RegulatedState;
use crate::shaft::{ShaftLoadControls, ShaftLoadReport, carry_with};
use crate::{
    AcNetError, ElementKind, GeneratorLoad, NetworkSpec, NonlinearControls, RegulatedGenerator,
    SequenceComponents, solve, solve_nonlinear,
};

/// The most machines [`share_load`] takes.
pub const MAX_PARALLEL_GENERATORS: usize = 8;
/// The most Newton steps [`LoadShareControls::max_iterations`] may ask for.
pub const MAX_LOAD_SHARE_ITERATIONS: usize = 100;
/// The configuration two machines without a droop are refused as.
pub const PARALLEL_WITHOUT_DROOP: &str = "parallel_grid_forming_without_droop";
/// What the result does not say.
pub const LOAD_SHARE_NO_CLAIM: &str = "the steady state at the frequency and voltages the droop settings give; not the way there, a load step, synchronizing, a machine that trips, or the change of the network's reactances with the frequency";
/// The relative step of an EMF, and the turn in rad, for a column of the
/// Jacobian.
const STEP: f64 = 1e-4;
/// The most times one Newton step is halved.
const HALVINGS: usize = 12;

/// How a machine's settings fall with its load.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Droop {
    /// The governor's frequency without load, in Hz.
    pub no_load_hz: f64,
    /// Fall of the frequency with active power, three phases, in Hz per W;
    /// above zero.
    pub hz_per_w: f64,
    /// Fall of the voltage between lines with reactive power, three phases, in
    /// V per var; above zero.
    pub v_per_var: f64,
}

/// A generator and its droop.
#[derive(Debug, Clone, PartialEq)]
pub struct ParallelGenerator {
    /// The machine. Its `set_line_v` is the voltage without reactive power.
    pub generator: RegulatedGenerator,
    /// Its settings; `None` is refused.
    pub droop: Option<Droop>,
}

/// What [`share_load`] is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadShareControls {
    /// The largest difference from the voltage droop, line to neutral, in
    /// volts.
    pub voltage_tol_v: f64,
    /// The largest difference from the frequency droop, in Hz.
    pub frequency_tol_hz: f64,
    /// The most Newton steps, `1..=`[`MAX_LOAD_SHARE_ITERATIONS`].
    pub max_iterations: usize,
    /// The nonlinear steady state's controls; `None` solves a linear network
    /// directly.
    pub solve: Option<NonlinearControls>,
    /// Motors that state a power instead of a slip. Their `solve` is not used.
    pub shaft_loads: Option<ShaftLoadControls>,
}

/// One machine's part.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorShare {
    /// The machine's id.
    pub id: String,
    /// Line-to-neutral terminal voltages by sequence, in volts.
    pub voltage_v: SequenceComponents,
    /// Line currents out of the machine by sequence, in amperes.
    pub current_a: SequenceComponents,
    /// What it carries.
    pub load: GeneratorLoad,
    /// Reactive power out of its terminals, in var.
    pub reactive_var: f64,
    /// What it has.
    pub capability: GeneratorLoad,
}

/// What [`share_load`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadShareReport {
    /// The common frequency, in Hz.
    pub frequency_hz: f64,
    /// Each machine, in the order given.
    pub shares: Vec<GeneratorShare>,
    /// Newton steps at the reported slips.
    pub iterations: usize,
    /// The motors that state a power, at their slips.
    pub shaft_loads: Option<ShaftLoadReport>,
    /// The network with the EMFs and the slips found. The first machine's
    /// phase a voltage is at angle zero.
    pub network: NetworkSpec,
    /// Its steady state.
    pub steady_state: RegulatedState,
    /// [`LOAD_SHARE_NO_CLAIM`].
    pub no_claim: &'static str,
}

fn bad(element: &str, reason: &'static str) -> AcNetError {
    AcNetError::BadLoadShare {
        element: element.to_string(),
        reason,
    }
}

/// The unit phasor at `angle_rad`.
fn turned(angle_rad: f64) -> C64 {
    let (sin, cos) = det::sin_cos(angle_rad);
    C64::new(cos, sin)
}

/// The machines in one network.
struct Machines<'a> {
    units: Vec<(&'a RegulatedGenerator, Droop, [usize; 3])>,
    controls: &'a LoadShareControls,
}

/// The network at one set of EMFs.
struct Trial {
    network: NetworkSpec,
    steady_state: RegulatedState,
    terminals: Vec<Terminals>,
}

/// EMFs, then the frequency.
#[derive(Clone)]
struct Guess {
    emfs: Vec<C64>,
    frequency_hz: f64,
}

impl Machines<'_> {
    fn solve(&self, network: &NetworkSpec, emfs: &[C64], cx: &Cx<'_>) -> Result<Trial, AcNetError> {
        let mut network = network.clone();
        for ((_, _, sources), emf) in self.units.iter().zip(emfs) {
            for (i, turn) in sources.iter().zip(TURNS) {
                if let ElementKind::TheveninSource { emf: own, .. } = &mut network.elements[*i].kind
                {
                    *own = *emf * turn;
                }
            }
        }
        let steady_state = match &self.controls.solve {
            Some(c) => RegulatedState::Nonlinear(solve_nonlinear(&network, c, cx)?),
            None => RegulatedState::Linear(solve(&network, cx)?),
        };
        let terminals = (self.units.iter())
            .map(|(generator, ..)| generator.terminals(steady_state.network()))
            .collect::<Result<_, _>>()?;
        Ok(Trial {
            network,
            steady_state,
            terminals,
        })
    }

    /// Each machine's distance from its voltage droop, then from its frequency
    /// droop, in units of the tolerances.
    fn off(&self, trial: &Trial, frequency_hz: f64) -> Vec<f64> {
        let pairs = || self.units.iter().zip(&trial.terminals);
        let voltage = pairs().map(|((generator, droop, _), t)| {
            let fall = droop.v_per_var * t.power.im / 3.0_f64.sqrt();
            (t.voltage.positive.abs() - generator.set_phase_v() + fall)
                / self.controls.voltage_tol_v
        });
        let frequency = pairs().map(|((_, droop, _), t)| {
            (droop.hz_per_w.mul_add(-t.power.re, droop.no_load_hz) - frequency_hz)
                / self.controls.frequency_tol_hz
        });
        voltage.chain(frequency).collect()
    }

    /// Newton's step from `at`, whose residual is `off`: the change of each
    /// EMF's size as a share of it, of each angle but the first, and of the
    /// frequency.
    fn step(
        &self,
        at: &Guess,
        network: &NetworkSpec,
        off: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Option<Vec<f64>>, AcNetError> {
        let n = self.units.len();
        let mut jacobian = vec![0.0; 4 * n * n];
        let mut fill = |column: usize, changed: &[f64], step: f64| {
            for (row, (new, old)) in changed.iter().zip(off).enumerate() {
                jacobian[row * 2 * n + column] = (new - old) / step;
            }
        };
        for column in 0..2 * n - 1 {
            let mut emfs = at.emfs.clone();
            // Sizes first, then the angles of all but the first machine.
            let (machine, factor) = if column < n {
                (column, C64::new(1.0 + STEP, 0.0))
            } else {
                (column - n + 1, turned(STEP))
            };
            emfs[machine] = emfs[machine] * factor;
            let trial = self.solve(network, &emfs, cx)?;
            fill(column, &self.off(&trial, at.frequency_hz), STEP);
        }
        // Only the frequency droop reads the frequency.
        let shifted: Vec<f64> = (off.iter().enumerate())
            .map(|(row, x)| if row < n { *x } else { x - 1.0 })
            .collect();
        fill(2 * n - 1, &shifted, self.controls.frequency_tol_hz);
        let Ok(factor) = lu(&jacobian, 2 * n) else {
            return Ok(None);
        };
        let mut change: Vec<f64> = off.iter().map(|x| -x).collect();
        factor.solve(&mut change);
        Ok(change.iter().all(|x| x.is_finite()).then_some(change))
    }

    fn moved(&self, at: &Guess, change: &[f64], share: f64) -> Guess {
        let n = self.units.len();
        let emfs = at.emfs.iter().enumerate().map(|(k, emf)| {
            let turn = if k == 0 {
                0.0
            } else {
                share * change[n + k - 1]
            };
            let size = share.mul_add(change[k], 1.0);
            *emf * turned(turn).scale(size)
        });
        Guess {
            emfs: emfs.collect(),
            frequency_hz: share.mul_add(change[2 * n - 1], at.frequency_hz),
        }
    }

    /// The common steady state at the slips `spec` states.
    fn settle(&self, spec: &NetworkSpec, cx: &Cx<'_>) -> Result<(Trial, f64, usize), AcNetError> {
        let worst = |off: &[f64]| off.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let count = f64::from(u32::try_from(self.units.len()).unwrap_or(u32::MAX));
        let mut at = Guess {
            emfs: (self.units.iter())
                .map(|(generator, ..)| C64::new(generator.set_phase_v(), 0.0))
                .collect(),
            frequency_hz: self.units.iter().map(|(_, d, _)| d.no_load_hz).sum::<f64>() / count,
        };
        let mut trial = self.solve(spec, &at.emfs, cx)?;
        let mut off = self.off(&trial, at.frequency_hz);
        let unsettled = |off: &[f64]| {
            let (voltage, frequency) = off.split_at(self.units.len());
            AcNetError::LoadShareNotSettled {
                max_iterations: self.controls.max_iterations,
                voltage_off_v: worst(voltage) * self.controls.voltage_tol_v,
                frequency_off_hz: worst(frequency) * self.controls.frequency_tol_hz,
            }
        };
        for iterations in 0..=self.controls.max_iterations {
            if worst(&off) <= 1.0 {
                // Phase a of the first machine to angle zero.
                let first = trial.terminals[0].voltage.positive;
                let back = first.conj().scale(1.0 / first.abs());
                let emfs: Vec<C64> = at.emfs.iter().map(|emf| *emf * back).collect();
                return Ok((self.solve(spec, &emfs, cx)?, at.frequency_hz, iterations));
            }
            if iterations == self.controls.max_iterations {
                break;
            }
            let Some(change) = self.step(&at, spec, &off, cx)? else {
                return Err(unsettled(&off));
            };
            let mut share = 1.0;
            let mut better = None;
            for _ in 0..=HALVINGS {
                let next = self.moved(&at, &change, share);
                match self.solve(spec, &next.emfs, cx) {
                    Ok(state) => {
                        let next_off = self.off(&state, next.frequency_hz);
                        if worst(&next_off) < worst(&off) {
                            better = Some((next, state, next_off));
                            break;
                        }
                    }
                    Err(AcNetError::Cancelled) => return Err(AcNetError::Cancelled),
                    // The network has no state there: a step too far.
                    Err(_) => {}
                }
                share *= 0.5;
            }
            let Some(next) = better else {
                return Err(unsettled(&off));
            };
            (at, trial, off) = next;
        }
        Err(unsettled(&off))
    }
}

/// Refuse settings that give no common state.
fn admit<'a>(
    spec: &NetworkSpec,
    generators: &'a [ParallelGenerator],
    controls: &'a LoadShareControls,
) -> Result<Machines<'a>, AcNetError> {
    let positive = |x: f64| x.is_finite() && x > 0.0;
    if !(2..=MAX_PARALLEL_GENERATORS).contains(&generators.len()) {
        return Err(bad("load_share", "it takes 2 to 8 generators"));
    }
    let names = || generators.iter().map(|g| g.generator.id.clone());
    if let Some(twice) = names().find(|id| names().filter(|other| other == id).count() > 1) {
        return Err(bad(&twice, "two generators have this id"));
    }
    let without = generators.iter().filter(|g| g.droop.is_none());
    let without: Vec<String> = without.map(|g| g.generator.id.clone()).collect();
    if !without.is_empty() {
        return Err(AcNetError::UnsupportedConfiguration {
            what: PARALLEL_WITHOUT_DROOP,
            elements: without,
        });
    }
    if !(positive(controls.voltage_tol_v) && positive(controls.frequency_tol_hz)) {
        return Err(bad(
            "load_share",
            "its tolerances must be finite and positive",
        ));
    }
    if !(1..=MAX_LOAD_SHARE_ITERATIONS).contains(&controls.max_iterations) {
        return Err(bad("load_share", "max_iterations must be from 1 to 100"));
    }
    let mut units = Vec::with_capacity(generators.len());
    for g in generators {
        let Some(droop) = g.droop else { continue };
        if ![droop.no_load_hz, droop.hz_per_w, droop.v_per_var]
            .into_iter()
            .all(positive)
        {
            return Err(bad(
                &g.generator.id,
                "its droop's frequency and slopes must be finite and positive",
            ));
        }
        // Also checks the machine's own values.
        g.generator.elements()?;
        g.generator.limits()?;
        units.push((&g.generator, droop, g.generator.sources(spec)?));
    }
    let sources: Vec<usize> = units.iter().flat_map(|(_, _, own)| *own).collect();
    for (generator, ..) in &units {
        generator.check_network(spec, &sources, controls.shaft_loads.as_ref())?;
    }
    Ok(Machines { units, controls })
}

/// Solve `spec`, which holds the elements of each of `generators`
/// ([`RegulatedGenerator::elements`]) and no other source, with every machine on
/// its droop (module docs).
///
/// # Errors
/// - [`AcNetError::UnsupportedConfiguration`]
///   (`parallel_grid_forming_without_droop`) when a machine states no droop;
/// - [`AcNetError::GeneratorLimitActive`] for the first machine whose share is
///   above its capability;
/// - [`AcNetError::BadLoadShare`] for a value out of range or a number of
///   machines outside 2 to [`MAX_PARALLEL_GENERATORS`];
/// - [`AcNetError::LoadShareNotSettled`] when no step comes closer or the steps
///   run out;
/// - the refusals of [`crate::hold_voltage`] for a machine, a network or a motor;
/// - any error of [`crate::solve`], [`crate::solve_nonlinear`] or
///   [`crate::carry_shaft_loads`] on the way.
pub fn share_load(
    spec: &NetworkSpec,
    generators: &[ParallelGenerator],
    controls: &LoadShareControls,
    cx: &Cx<'_>,
) -> Result<LoadShareReport, AcNetError> {
    let machines = admit(spec, generators, controls)?;
    let shaft_loads = (controls.shaft_loads.as_ref())
        .map(|loads| {
            carry_with(spec, loads, |network| {
                Ok(machines.settle(network, cx)?.0.steady_state)
            })
        })
        .transpose()?;
    let slips = shaft_loads.as_ref().map_or(spec, |r| &r.network);
    let (trial, frequency_hz, iterations) = machines.settle(slips, cx)?;
    let mut shares = Vec::with_capacity(generators.len());
    for ((generator, ..), t) in machines.units.iter().zip(trial.terminals) {
        let capability = generator.limits()?;
        let load = GeneratorLoad {
            line_current_a: t.line_current_a,
            power_w: t.power.re,
        };
        if load.line_current_a > capability.line_current_a || load.power_w > capability.power_w {
            return Err(AcNetError::GeneratorLimitActive {
                element: generator.id.clone(),
                load,
                capability,
            });
        }
        shares.push(GeneratorShare {
            id: generator.id.clone(),
            voltage_v: t.voltage,
            current_a: t.current,
            load,
            reactive_var: t.power.im,
            capability,
        });
    }
    Ok(LoadShareReport {
        frequency_hz,
        shares,
        iterations,
        shaft_loads,
        network: trial.network,
        steady_state: trial.steady_state,
        no_claim: LOAD_SHARE_NO_CLAIM,
    })
}
