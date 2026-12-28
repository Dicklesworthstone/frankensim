//! RMS quasi-static dynamics (FE B-W2-ACNET-RMS.3, plan §6.11 FS-K9): a sequence
//! of phasor network snapshots coupled to the states of motors, one generator set
//! and step regulators.
//!
//! The states are each motor's shaft speed, the seven of a
//! [`Genset`](fs_phs::genset::Genset), and each regulator's tap with its relay's
//! timer. At every moment the network is solved for the slips, the machine's EMF
//! and the taps those states give, and the solution gives the states' rates:
//!
//! ```text
//! J dw/dt = p / w_field (P_2+ / s - P_2- / (2 - s)) - T_load(w)
//! s = 1 - p w / w_field
//! ```
//!
//! `P_2+` and `P_2-` are the rotor losses of the two sequences, so an unbalanced
//! supply brakes the motor as it should. `w_field` is the supply's frequency, or
//! the generator's where one feeds the network. A motor faster than its field has
//! a negative slip and generates.
//!
//! The generator's current has to be the one its rotor gives at its terminal
//! voltage. The network sees an EMF behind `z2_ohm`, and the EMF is corrected
//! until the two currents are the same. The machine is the network's only source,
//! so a linear network's terminal voltage is a fixed multiple of the EMF, and two
//! solves suffice.
//!
//! [`fs_time::rk45_adaptive_controlled`] integrates between the samples, the
//! declared events and the tap changes, which all fall on step ends. Its error
//! per step is held below `tolerance` in every state, each in units of its rated
//! value. A step that leaves the model's range or meets a network without a
//! solution is tried again with a quarter of its length, down to a nanosecond.
//! Then a state outside its range ends the run as [`DynamicsEnd::LeftDomain`],
//! and an unsolved network is the refusal [`AcNetError::DynamicsStopped`], which
//! holds the solver's own error and draws no conclusion from it.

use core::cell::RefCell;
use core::f64::consts::TAU;
use std::collections::BTreeSet;

use fs_exec::Cx;
use fs_math::c64::C64;
use fs_phs::genset::{Genset, GensetState};
use fs_phs::rms::{LoadTorque, TapControl, TapState};
use fs_phs::wound_field::WoundFieldState;
use fs_time::{AdaptiveState, AdaptiveStatus, PiController, rk45_adaptive_controlled};

use crate::generator::{Held, Terminals, hold};
use crate::generator_fault::same_rating;
use crate::motor_start::voltage_at;
use crate::regulator::{RegulatedState, Unit};
use crate::{
    AcNetError, Element, ElementKind, MAX_VOLTAGE_HOLD_SOLVES, NetworkReport, NetworkSpec,
    NonlinearControls, RegulatedGenerator, RegulatorControl, VoltageHoldControls, solve,
    solve_nonlinear,
};

/// The most motors and regulators of one run, each.
pub const MAX_DYNAMIC_MACHINES: usize = 32;

/// The most sampling intervals of one run.
pub const MAX_DYNAMIC_SAMPLES: u32 = 100_000;

/// What the states and the network are.
pub const DYNAMICS_MODEL: &str = "phasor network snapshots at the declared frequency's reactances, coupled to shaft speeds, a generator's rotor, regulator and governor, and regulator taps";

/// What a run does not say.
pub const DYNAMICS_NO_CLAIM: &str = "the states' course from the declared start through the declared events; not a voltage between two samples, currents within a cycle, the network's reactances at another frequency, contactors or protection that act on their own, or what another start or other events would give";

/// The shortest step tried before a failure counts, in seconds.
const LEAST_STEP_S: f64 = 1e-9;

/// The first step after the start and after every event, in seconds.
const FIRST_STEP_S: f64 = 1e-4;

/// A slip closer to zero is taken as this: at zero the rotor's circuit is open.
const LEAST_SLIP: f64 = 1e-9;

/// The EMF corrections allowed in one snapshot.
const MAX_EMF_SOLVES: usize = 50;

/// The shaft of one [`ElementKind::InductionMotor`]. Its speed at the start is
/// the one its element's slip gives.
#[derive(Debug, Clone, PartialEq)]
pub struct MotorShaft {
    /// The motor's element.
    pub element: String,
    /// Its pole pairs.
    pub pole_pairs: u32,
    /// The inertia of its rotor and its load, in kg m^2.
    pub inertia_kg_m2: f64,
    /// The load's torque, with the motor's friction and windage. It must reach
    /// every speed the shaft reaches.
    pub load: LoadTorque,
}

/// The generator that feeds the network. It starts in the steady state that
/// holds its set voltage.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicGenerator {
    /// The machine as the network's elements.
    pub generator: RegulatedGenerator,
    /// Its rotor, regulator and governor.
    pub genset: Genset,
}

/// A step regulator whose relay waits.
#[derive(Debug, Clone, PartialEq)]
pub struct DelayedRegulator {
    /// The element, its taps and its relay's band.
    pub control: RegulatorControl,
    /// How long the voltage must stay outside the band before a tap, in seconds.
    pub delay_s: f64,
    /// The same for each further tap.
    pub repeat_delay_s: f64,
}

/// What an event does.
#[derive(Debug, Clone, PartialEq)]
pub enum Change {
    /// Connect an element: a motor starts, a load comes on.
    Connect {
        /// Its id.
        element: String,
    },
    /// Disconnect an element. A disconnected motor coasts.
    Disconnect {
        /// Its id.
        element: String,
    },
    /// Give a Thevenin or ideal source another EMF.
    SourceVoltage {
        /// Its id.
        element: String,
        /// The EMF, in volts RMS.
        emf_v: C64,
    },
}

impl Change {
    fn element(&self) -> &String {
        match self {
            Self::Connect { element }
            | Self::Disconnect { element }
            | Self::SourceVoltage { element, .. } => element,
        }
    }
}

/// A declared event.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicEvent {
    /// When, in seconds from the start.
    pub time_s: f64,
    /// What.
    pub change: Change,
}

/// How a run is integrated.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicsControls {
    /// The end of the run, in seconds.
    pub horizon_s: f64,
    /// The time between two samples, in seconds. A regulator's relay reads the
    /// voltage of the last sample.
    pub sample_s: f64,
    /// The largest error of a step in any state, in units of its rated value.
    pub tolerance: f64,
    /// The difference allowed between the generator's EMF and the one its rotor
    /// gives, in volts.
    pub emf_tol_v: f64,
    /// The most network solves of the whole run.
    pub max_solves: usize,
    /// Set for a network with ZIP loads.
    pub solve: Option<NonlinearControls>,
}

/// One run: the study kind of FS-K9.
#[derive(Debug, Clone, PartialEq)]
pub struct RmsDynamics {
    /// Every induction motor of the network.
    pub motors: Vec<MotorShaft>,
    /// The generator, when one feeds the network.
    pub generator: Option<DynamicGenerator>,
    /// The regulators whose taps move.
    pub regulators: Vec<DelayedRegulator>,
    /// The elements that are not connected at the start.
    pub disconnected: Vec<String>,
    /// The events, by rising time.
    pub events: Vec<DynamicEvent>,
    /// The motors, impedances and loads whose voltage is recorded.
    pub watched: Vec<String>,
    /// A battery's state of charge, from 0 to 1, that the caller declares for
    /// this run. It is recorded and changes nothing: no state here is a charge.
    pub state_of_charge: Option<f64>,
    /// The integration.
    pub controls: DynamicsControls,
}

/// One motor at a sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotorSample {
    /// Whether it is connected. A disconnected one has no torque or current.
    pub connected: bool,
    /// Its shaft's speed, in rad/s.
    pub speed_rad_s: f64,
    /// Its slip against the field.
    pub slip: f64,
    /// The torque on its rotor, in N m.
    pub torque_nm: f64,
    /// Its line current's positive sequence, in amperes RMS.
    pub current_a: f64,
}

/// The generator at a sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneratorSample {
    /// The frequency, in Hz.
    pub frequency_hz: f64,
    /// The terminal voltage's positive sequence, line to neutral, in volts RMS.
    pub voltage_v: f64,
    /// The current's positive sequence, in amperes RMS.
    pub current_a: f64,
    /// The power delivered, in watts.
    pub power_w: f64,
    /// Its states.
    pub state: GensetState,
}

/// The system at one time. An event or a tap change has one sample before it and
/// one after it, at the same time.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicsSample {
    /// The time, in seconds.
    pub time_s: f64,
    /// The voltage across each watched element, or a motor's positive sequence
    /// to neutral, in volts RMS, in the order of `watched`.
    pub watched_v: Vec<f64>,
    /// The motors, in the order of `motors`.
    pub motors: Vec<MotorSample>,
    /// The generator.
    pub generator: Option<GeneratorSample>,
    /// The taps, in the order of `regulators`.
    pub taps: Vec<i32>,
}

/// The lowest voltage of one watched element.
#[derive(Debug, Clone, PartialEq)]
pub struct WatchedDip {
    /// Its id.
    pub element: String,
    /// The first sample's voltage, in volts RMS.
    pub before_v: f64,
    /// The lowest sample's voltage, in volts RMS.
    pub lowest_v: f64,
    /// When, in seconds.
    pub at_s: f64,
    /// The fall, as a fraction of `before_v`.
    pub dip: f64,
}

/// The generator's lowest voltage and frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneratorDip {
    /// The first sample's voltage, line to neutral, in volts RMS.
    pub before_v: f64,
    /// The lowest sample's, in volts RMS.
    pub lowest_v: f64,
    /// When, in seconds.
    pub lowest_v_at_s: f64,
    /// The first sample's frequency, in Hz.
    pub before_hz: f64,
    /// The lowest sample's, in Hz.
    pub lowest_hz: f64,
    /// When, in seconds.
    pub lowest_hz_at_s: f64,
}

/// A tap change.
#[derive(Debug, Clone, PartialEq)]
pub struct TapChange {
    /// When, in seconds.
    pub time_s: f64,
    /// The regulator.
    pub element: String,
    /// Its new tap.
    pub tap: i32,
}

/// Where a run ended.
#[derive(Debug, Clone, PartialEq)]
pub enum DynamicsEnd {
    /// At its horizon.
    Horizon,
    /// Before it, where a state left the range its model covers.
    LeftDomain {
        /// The last time inside, in seconds.
        time_s: f64,
        /// The state.
        variable: &'static str,
        /// The motor, load or generator.
        element: String,
        /// The value outside.
        value: f64,
    },
}

/// What a run gives.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicsReport {
    /// The course of the states.
    pub samples: Vec<DynamicsSample>,
    /// The dip of each watched element, in the order of `watched`.
    pub dips: Vec<WatchedDip>,
    /// The generator's dip.
    pub generator_dip: Option<GeneratorDip>,
    /// Every tap change.
    pub tap_changes: Vec<TapChange>,
    /// Where it ended.
    pub end: DynamicsEnd,
    /// The network solves used.
    pub solves: usize,
    /// The declared state of charge, unchanged.
    pub state_of_charge: Option<f64>,
    /// The connected network at the start: its slips and taps, and the EMF that
    /// holds the generator's voltage.
    pub start_network: NetworkSpec,
    /// The same at the end.
    pub end_network: NetworkSpec,
    /// [`DYNAMICS_MODEL`].
    pub model: &'static str,
    /// [`DYNAMICS_NO_CLAIM`].
    pub no_claim: &'static str,
}

fn bad(element: &str, reason: &'static str) -> AcNetError {
    AcNetError::BadDynamics {
        element: element.to_string(),
        reason,
    }
}

/// Why a snapshot has no rates.
enum Failed {
    /// A state is outside its model's range.
    Outside {
        variable: &'static str,
        element: String,
        value: f64,
    },
    /// The network has no solution there.
    Network(AcNetError),
    /// The run is over: cancelled, or out of solves.
    Final(AcNetError),
}

impl From<AcNetError> for Failed {
    fn from(e: AcNetError) -> Self {
        match e {
            AcNetError::Cancelled => Self::Final(e),
            // A settled state with a load below the voltage its law is declared for.
            AcNetError::ConstantPowerBelowMinimumVoltage {
                element, voltage_v, ..
            } if voltage_v > 0.0 => Self::Outside {
                variable: "load voltage (V)",
                element,
                value: voltage_v,
            },
            _ => Self::Network(e),
        }
    }
}

/// The states in their own units.
struct States {
    speeds: Vec<f64>,
    genset: Option<GensetState>,
}

/// What changes during a run besides the states.
struct Now {
    /// Every element, with the taps and source voltages of the moment.
    whole: NetworkSpec,
    /// The ids that are not connected.
    out: BTreeSet<String>,
    /// The connected part of `whole`, with the slips and EMFs last solved.
    network: NetworkSpec,
    /// Where each motor and each regulator is in `network`.
    motors_at: Vec<Option<usize>>,
    regulators_at: Vec<Option<usize>>,
    /// The generator's EMF.
    emf: C64,
    solves: usize,
    failed: Option<Failed>,
}

impl Now {
    /// Take the connected part of `whole` again.
    fn connect(&mut self, study: &RmsDynamics) {
        self.network.elements.clear();
        let own = (self.whole.elements.iter()).filter(|e| !self.out.contains(&e.id));
        self.network.elements.extend(own.cloned());
        let elements = &self.network.elements;
        let at = |id: &String| elements.iter().position(|e| e.id == *id);
        self.motors_at = study.motors.iter().map(|m| at(&m.element)).collect();
        self.regulators_at = (study.regulators.iter())
            .map(|r| at(&r.control.element))
            .collect();
    }

    fn whole_mut(&mut self, id: &str) -> Option<&mut ElementKind> {
        let found = self.whole.elements.iter_mut().find(|e| e.id == id);
        found.map(|e| &mut e.kind)
    }
}

/// A solved moment.
struct Snapshot {
    steady_state: RegulatedState,
    terminals: Option<Terminals>,
    motors: Vec<MotorSample>,
}

struct Run<'a, 'c> {
    study: &'a RmsDynamics,
    hold: VoltageHoldControls,
    cx: &'a Cx<'c>,
    /// The supply's angular frequency, in rad/s.
    supply_rad_s: f64,
    /// The angle of the rotor's `q` axis, to which the phasors keep.
    angle_rad: f64,
    /// Each state's rated value.
    rated: Vec<f64>,
    now: RefCell<Now>,
}

fn genset_list(s: &GensetState) -> [f64; 7] {
    [
        s.rotor.transient_d_a,
        s.rotor.subtransient_d_a,
        s.rotor.subtransient_q_a,
        s.field_v,
        s.reset_v,
        s.speed_rad_s,
        s.shaft_nm,
    ]
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// The study's own values, and every name in it.
fn admit(spec: &NetworkSpec, study: &RmsDynamics) -> Result<(), AcNetError> {
    let c = &study.controls;
    if ![c.horizon_s, c.sample_s, c.tolerance, c.emf_tol_v]
        .into_iter()
        .all(positive)
    {
        return Err(bad(
            "controls",
            "its times and tolerances must be finite and positive",
        ));
    }
    if c.horizon_s / c.sample_s > f64::from(MAX_DYNAMIC_SAMPLES) {
        return Err(bad("controls", "the run has more than 100000 samples"));
    }
    if study.motors.len() > MAX_DYNAMIC_MACHINES || study.regulators.len() > MAX_DYNAMIC_MACHINES {
        return Err(bad(
            "controls",
            "a run takes at most 32 motors and 32 regulators",
        ));
    }
    if study
        .state_of_charge
        .is_some_and(|x| !(0.0..=1.0).contains(&x))
    {
        return Err(bad("state_of_charge", "it must be from 0 to 1"));
    }
    let find = |id: &String| {
        let found = spec.elements.iter().find(|e| e.id == *id);
        found.ok_or_else(|| bad(id, "the network has no element of this id"))
    };
    for (k, m) in study.motors.iter().enumerate() {
        let ElementKind::InductionMotor(motor) = &find(&m.element)?.kind else {
            return Err(bad(&m.element, "a shaft belongs to an induction motor"));
        };
        motor.check(&m.element)?;
        if study.motors[..k].iter().any(|o| o.element == m.element) {
            return Err(bad(&m.element, "it has two shafts"));
        }
        if m.pole_pairs == 0 || !positive(m.inertia_kg_m2) {
            return Err(bad(
                &m.element,
                "its pole pairs and inertia must be finite and positive",
            ));
        }
    }
    let shaftless = spec.elements.iter().find(|e| {
        matches!(e.kind, ElementKind::InductionMotor(_))
            && !study.motors.iter().any(|m| m.element == e.id)
    });
    if let Some(e) = shaftless {
        return Err(bad(
            &e.id,
            "a motor without a shaft has no speed; every induction motor needs one",
        ));
    }
    for id in &study.watched {
        find(id)?;
    }
    let mut out = BTreeSet::new();
    for id in &study.disconnected {
        find(id)?;
        if !out.insert(id) {
            return Err(bad(id, "it is disconnected twice"));
        }
    }
    let mut last = 0.0;
    for event in &study.events {
        let id = event.change.element();
        let element = find(id)?;
        if !(last..=c.horizon_s).contains(&event.time_s) {
            return Err(bad(
                id,
                "its event is not in order, or outside the run's time",
            ));
        }
        last = event.time_s;
        match &event.change {
            Change::Connect { .. } => {
                if !out.remove(id) {
                    return Err(bad(id, "it is already connected"));
                }
            }
            Change::Disconnect { .. } => {
                if !out.insert(id) {
                    return Err(bad(id, "it is already disconnected"));
                }
            }
            Change::SourceVoltage { emf_v, .. } => {
                let source = matches!(
                    element.kind,
                    ElementKind::TheveninSource { .. } | ElementKind::IdealSource { .. }
                );
                if !(source && emf_v.re.is_finite() && emf_v.im.is_finite()) {
                    return Err(bad(id, "only a source takes a voltage, and a finite one"));
                }
            }
        }
    }
    Ok(())
}

/// What a generator in the network asks besides.
fn admit_generator(
    spec: &NetworkSpec,
    study: &RmsDynamics,
    g: &DynamicGenerator,
) -> Result<(), AcNetError> {
    let id = &g.generator.id;
    let built = g.generator.elements()?;
    let sources = g.generator.sources(spec)?;
    g.generator.check_alone(spec, &sources)?;
    if !same_rating(&g.generator, g.genset.machine(), spec.frequency_hz) {
        return Err(bad(
            id,
            "its datasheet has another rated voltage or frequency than the network's",
        ));
    }
    let (set, held) = (g.generator.set_phase_v(), g.genset.regulator().set_phase_v);
    if (set - held).abs() > 1e-9 * set {
        return Err(bad(
            id,
            "its regulator holds another voltage than set_line_v",
        ));
    }
    let own = |id: &String| built.elements.iter().any(|e| e.id == *id);
    let mut touched =
        (study.disconnected.iter()).chain(study.events.iter().map(|e| e.change.element()));
    if touched.any(own) {
        return Err(bad(
            id,
            "its own elements stay connected and follow its states",
        ));
    }
    Ok(())
}

impl<'a, 'c> Run<'a, 'c> {
    /// The run and its states at the start.
    fn start(
        spec: &NetworkSpec,
        study: &'a RmsDynamics,
        cx: &'a Cx<'c>,
    ) -> Result<(Self, States), AcNetError> {
        admit(spec, study)?;
        let mut now = Now {
            whole: spec.clone(),
            out: study.disconnected.iter().cloned().collect(),
            network: spec.clone(),
            motors_at: Vec::new(),
            regulators_at: Vec::new(),
            emf: C64::ZERO,
            solves: 0,
            failed: None,
        };
        now.connect(study);
        let hold_controls = VoltageHoldControls {
            voltage_tol_v: study.controls.emf_tol_v,
            max_solves: MAX_VOLTAGE_HOLD_SOLVES,
            solve: study.controls.solve,
            shaft_loads: None,
        };
        let supply_rad_s = TAU * spec.frequency_hz;
        let (mut genset, mut angle_rad, mut field) = (None, 0.0, supply_rad_s);
        if let Some(g) = &study.generator {
            admit_generator(spec, study, g)?;
            let sources = g.generator.sources(&now.network)?;
            let held = hold(&now.network, &g.generator, sources, &hold_controls, cx)?;
            now.solves = held.solves;
            if let ElementKind::TheveninSource { emf, .. } = &held.network.elements[sources[0]].kind
            {
                now.emf = *emf;
            }
            let (state, angle) =
                (g.genset.equilibrium(held.terminals.current.positive)).map_err(|_| {
                    bad(
                        &g.generator.id,
                        "its field or its engine does not carry the load at the start",
                    )
                })?;
            field = TAU * g.genset.frequency_hz(&state);
            (genset, angle_rad) = (Some(state), angle);
        }
        let mut speeds = Vec::with_capacity(study.motors.len());
        let mut rated = Vec::with_capacity(study.motors.len() + 7);
        for m in &study.motors {
            let kind = now.whole_mut(&m.element);
            let Some(ElementKind::InductionMotor(motor)) = kind else {
                return Err(bad(&m.element, "a shaft belongs to an induction motor"));
            };
            let pairs = f64::from(m.pole_pairs);
            speeds.push((1.0 - motor.slip) * field / pairs);
            rated.push(supply_rad_s / pairs);
        }
        if let Some(g) = &study.generator {
            let machine = g.genset.machine();
            let (amps, volts) = (machine.rated_current_a(), machine.rated_phase_v());
            let speed = supply_rad_s / f64::from(machine.card().pole_pairs);
            let torque = machine.card().rated_va / speed;
            rated.extend([amps, amps, amps, volts, volts, speed, torque]);
        }
        let run = Self {
            study,
            hold: hold_controls,
            cx,
            supply_rad_s,
            angle_rad,
            rated,
            now: RefCell::new(now),
        };
        Ok((run, States { speeds, genset }))
    }

    fn encode(&self, states: &States) -> Vec<f64> {
        let genset = states.genset.iter().flat_map(genset_list);
        let all = states.speeds.iter().copied().chain(genset);
        all.zip(&self.rated).map(|(x, rated)| x / rated).collect()
    }

    fn decode(&self, u: &[f64]) -> States {
        let x: Vec<f64> = u.iter().zip(&self.rated).map(|(x, r)| x * r).collect();
        let (speeds, genset) = x.split_at(self.study.motors.len());
        let genset = genset.first_chunk::<7>().map(|g| GensetState {
            rotor: WoundFieldState {
                transient_d_a: g[0],
                subtransient_d_a: g[1],
                subtransient_q_a: g[2],
            },
            field_v: g[3],
            reset_v: g[4],
            speed_rad_s: g[5],
            shaft_nm: g[6],
        });
        States {
            // The load's torque holds a shaft at rest and does not turn it back.
            speeds: speeds.iter().map(|w| w.max(0.0)).collect(),
            genset,
        }
    }

    fn spend(&self, now: &mut Now) -> Result<(), Failed> {
        if now.solves >= self.study.controls.max_solves {
            return Err(Failed::Final(AcNetError::DynamicsOutOfSolves {
                max_solves: self.study.controls.max_solves,
            }));
        }
        now.solves += 1;
        Ok(())
    }

    /// The network with the EMF that gives it the rotor's current.
    fn with_machine(
        &self,
        now: &mut Now,
        g: &DynamicGenerator,
        s: &GensetState,
    ) -> Result<(RegulatedState, Terminals), Failed> {
        let z2 = g.generator.z2_ohm;
        let current = |v: C64| g.genset.machine().current(&s.rotor, self.angle_rad, v);
        // A failed search leaves the last EMF that was met as the next start.
        let mut emf = now.emf;
        for _ in 0..MAX_EMF_SOLVES {
            self.spend(now)?;
            let network = now.network.clone();
            let held = Held::of(network, &g.generator, emf, &self.hold, self.cx)?;
            let v = held.terminals.voltage.positive;
            let at = current(v);
            let off = v + z2 * at - emf;
            if off.abs() <= self.hold.voltage_tol_v {
                now.network = held.network;
                now.emf = emf;
                return Ok((held.steady_state, held.terminals));
            }
            // `off` for an EMF that moves by `d`: the terminals follow it by
            // `v / emf`, and the rotor's current is linear in the two parts of
            // the voltage, but not in the phasor where `X''_d` is not `X''_q`.
            let follows = v / emf;
            let left = |d: C64| {
                let dv = follows * d;
                d - dv - z2 * (current(v + dv) - at)
            };
            let (re, im) = (left(C64::ONE), left(C64::new(0.0, 1.0)));
            let det = re.re.mul_add(im.im, -(im.re * re.im));
            emf = emf
                + C64::new(
                    off.re.mul_add(im.im, -(im.re * off.im)) / det,
                    re.re.mul_add(off.im, -(re.im * off.re)) / det,
                );
            if !(emf.re.is_finite() && emf.im.is_finite()) {
                break;
            }
        }
        Err(Failed::Network(AcNetError::MachineNotMatched {
            element: g.generator.id.clone(),
            max_solves: MAX_EMF_SOLVES,
        }))
    }

    /// Solve the network the states give, and every motor's torque in it.
    fn snapshot(&self, now: &mut Now, states: &States) -> Result<Snapshot, Failed> {
        let machine = self.study.generator.as_ref().zip(states.genset.as_ref());
        let field = machine.map_or(self.supply_rad_s, |(g, s)| TAU * g.genset.frequency_hz(s));
        if let Some((g, _)) = machine
            && !positive(field)
        {
            return Err(Failed::Outside {
                variable: "the generator's frequency (Hz)",
                element: g.generator.id.clone(),
                value: field / TAU,
            });
        }
        let shafts = || self.study.motors.iter().zip(&states.speeds);
        let mut motors = Vec::with_capacity(states.speeds.len());
        for ((shaft, speed), at) in shafts().zip(&now.motors_at) {
            let synchronous = field / f64::from(shaft.pole_pairs);
            let mut slip = (synchronous - speed) / synchronous;
            if slip.abs() < LEAST_SLIP {
                slip = LEAST_SLIP.copysign(slip);
            }
            if slip < -1.0 {
                return Err(Failed::Outside {
                    variable: "slip",
                    element: shaft.element.clone(),
                    value: slip,
                });
            }
            if let Some(at) = at
                && let ElementKind::InductionMotor(m) = &mut now.network.elements[*at].kind
            {
                m.slip = slip;
            }
            motors.push(MotorSample {
                connected: at.is_some(),
                speed_rad_s: *speed,
                slip,
                torque_nm: 0.0,
                current_a: 0.0,
            });
        }
        let (steady_state, terminals) = if let Some((g, s)) = machine {
            let (state, terminals) = self.with_machine(now, g, s)?;
            (state, Some(terminals))
        } else {
            self.spend(now)?;
            let state = match &self.study.controls.solve {
                Some(c) => RegulatedState::Nonlinear(solve_nonlinear(&now.network, c, self.cx)?),
                None => RegulatedState::Linear(solve(&now.network, self.cx)?),
            };
            (state, None)
        };
        for ((shaft, _), (at, sample)) in shafts().zip(now.motors_at.iter().zip(&mut motors)) {
            let Some(at) = at else { continue };
            if let ElementKind::InductionMotor(m) = &now.network.elements[*at].kind {
                let o = m.operation(&shaft.element, steady_state.network())?;
                let crossing =
                    o.rotor_loss_positive_w / m.slip - o.rotor_loss_negative_w / (2.0 - m.slip);
                sample.torque_nm = crossing * f64::from(shaft.pole_pairs) / field;
                sample.current_a = o.currents.positive.abs();
            }
        }
        Ok(Snapshot {
            steady_state,
            terminals,
            motors,
        })
    }

    /// The states' rates, in rated values per second.
    fn rates(&self, now: &mut Now, u: &[f64]) -> Result<Vec<f64>, Failed> {
        let states = self.decode(u);
        let snapshot = self.snapshot(now, &states)?;
        let mut rates = Vec::with_capacity(u.len());
        for (shaft, m) in self.study.motors.iter().zip(&snapshot.motors) {
            let load = shaft.load.at(m.speed_rad_s).map_err(|_| Failed::Outside {
                variable: "shaft speed (rad/s)",
                element: shaft.element.clone(),
                value: m.speed_rad_s,
            })?;
            let net = m.torque_nm - load;
            let resting = m.speed_rad_s == 0.0 && net < 0.0;
            rates.push(if resting {
                0.0
            } else {
                net / shaft.inertia_kg_m2
            });
        }
        if let (Some(g), Some(s), Some(t)) =
            (&self.study.generator, &states.genset, &snapshot.terminals)
        {
            let moved = g.genset.rates(s, self.angle_rad, t.voltage.positive);
            rates.extend(genset_list(&moved));
        }
        for (rate, rated) in rates.iter_mut().zip(&self.rated) {
            *rate /= rated;
        }
        Ok(rates)
    }

    /// Integrate to `end`; what left its range, when something did.
    fn advance(&self, ode: &mut AdaptiveState, end: f64) -> Result<Option<Failed>, AcNetError> {
        let rhs = |_: f64, u: &[f64], du: &mut [f64]| {
            let mut now = self.now.borrow_mut();
            match self.rates(&mut now, u) {
                Ok(rates) => du.copy_from_slice(&rates),
                Err(failed) => {
                    now.failed = Some(failed);
                    // The integrator gives up a step with a rate that is not finite.
                    du.fill(f64::NAN);
                }
            }
        };
        if ode.u.is_empty() {
            // No machine moves: only events and taps change the network.
            ode.t = end;
            return Ok(None);
        }
        let (pi, tolerance) = (PiController::default(), self.study.controls.tolerance);
        let mut cancelled = || self.cx.is_cancel_requested();
        loop {
            let done = rk45_adaptive_controlled(
                ode,
                &rhs,
                end,
                0.0,
                tolerance,
                &pi,
                usize::MAX,
                &mut cancelled,
            );
            if let Ok(report) = done {
                return match report.status {
                    AdaptiveStatus::ReachedEnd => Ok(None),
                    AdaptiveStatus::Cancelled | AdaptiveStatus::StepLimit => {
                        Err(AcNetError::Cancelled)
                    }
                };
            }
            let failed = self.now.borrow_mut().failed.take();
            if let Some(Failed::Final(e)) = failed {
                return Err(e);
            }
            // The last accepted state still stands in `ode`.
            let shorter = 0.25 * ode.h.min(end - ode.t);
            if shorter >= LEAST_STEP_S {
                ode.h = shorter;
                continue;
            }
            return match failed {
                Some(outside @ Failed::Outside { .. }) => Ok(Some(outside)),
                Some(Failed::Network(e) | Failed::Final(e)) => Err(stopped(ode.t, e)),
                None => Err(stopped(ode.t, AcNetError::NonFiniteSolution)),
            };
        }
    }

    /// The sample at `time_s`, and what each regulator's relay reads in it.
    fn sample(&self, time_s: f64, u: &[f64]) -> Result<(DynamicsSample, Vec<Option<f64>>), Failed> {
        let states = self.decode(u);
        let mut now = self.now.borrow_mut();
        let solved = self.snapshot(&mut now, &states)?;
        let report: &NetworkReport = solved.steady_state.network();
        let mut watched_v = Vec::with_capacity(self.study.watched.len());
        for id in &self.study.watched {
            let element: Option<&Element> = now.whole.elements.iter().find(|e| e.id == *id);
            let volts = element.map_or(Err("the network has no element of this id"), |e| {
                voltage_at(report, e)
            });
            watched_v.push(volts.map_err(|reason| Failed::Final(bad(id, reason)))?);
        }
        let mut relays = Vec::with_capacity(self.study.regulators.len());
        let mut taps = Vec::with_capacity(self.study.regulators.len());
        for (r, at) in self.study.regulators.iter().zip(&now.regulators_at) {
            let unit = at.map(|index| Unit {
                control: &r.control,
                index,
                tap_start: 0,
            });
            let read = unit.map(|unit| unit.read(&now.network, report));
            let read = read.transpose().map_err(Failed::Final)?;
            relays.push(read.map(|reading| reading.relay_v));
            let own = (now.whole.elements.iter()).find(|e| e.id == r.control.element);
            if let Some(ElementKind::StepRegulator(regulator)) = own.map(|e| &e.kind) {
                taps.push(regulator.tap);
            }
        }
        let generator = (self.study.generator.as_ref())
            .zip(states.genset)
            .zip(solved.terminals.as_ref())
            .map(|((g, state), t)| GeneratorSample {
                frequency_hz: g.genset.frequency_hz(&state),
                voltage_v: t.voltage.positive.abs(),
                current_a: t.current.positive.abs(),
                power_w: t.power.re,
                state,
            });
        let sample = DynamicsSample {
            time_s,
            watched_v,
            motors: solved.motors,
            generator,
            taps,
        };
        Ok((sample, relays))
    }

    /// Apply an event to the whole network.
    fn apply(&self, change: &Change) {
        let mut now = self.now.borrow_mut();
        match change {
            Change::Connect { element } => {
                now.out.remove(element);
            }
            Change::Disconnect { element } => {
                now.out.insert(element.clone());
            }
            Change::SourceVoltage { element, emf_v } => {
                if let Some(
                    ElementKind::TheveninSource { emf, .. } | ElementKind::IdealSource { emf, .. },
                ) = now.whole_mut(element)
                {
                    *emf = *emf_v;
                }
            }
        }
    }

    fn taps(&self) -> Result<Vec<TapState>, AcNetError> {
        let mut now = self.now.borrow_mut();
        let mut taps: Vec<TapState> = Vec::with_capacity(self.study.regulators.len());
        for (k, r) in self.study.regulators.iter().enumerate() {
            let c = &r.control;
            let named = |o: &DelayedRegulator| o.control.element == c.element;
            if self.study.regulators[..k].iter().any(named) {
                return Err(bad(&c.element, "it has two controls"));
            }
            let Some(ElementKind::StepRegulator(element)) = now.whole_mut(&c.element) else {
                return Err(bad(&c.element, "a control belongs to a step regulator"));
            };
            let control = TapControl {
                tap_min: c.tap_min,
                tap_max: c.tap_max,
                setpoint_v: c.setpoint_v,
                bandwidth_v: c.bandwidth_v,
                delay_s: r.delay_s,
                repeat_delay_s: r.repeat_delay_s,
            };
            let state = TapState::new(control, element.tap).map_err(|_| {
                bad(
                    &c.element,
                    "its band and delays must be finite and positive, and its tap in its range",
                )
            })?;
            taps.push(state);
        }
        Ok(taps)
    }

    fn go(&self, start: &States) -> Result<DynamicsReport, AcNetError> {
        let c = &self.study.controls;
        let mut taps = self.taps()?;
        let mut tap_changes = Vec::new();
        let mut start_network = None;
        let mut samples = Vec::new();
        let mut events = self.study.events.iter().peekable();
        let mut ode = AdaptiveState::new(0.0, &self.encode(start), FIRST_STEP_S);
        let mut moved = false;
        // The next sample's number.
        let mut tick = 1_u32;
        let end = loop {
            let t = ode.t;
            let (sample, mut relays) = self.sample(t, &ode.u).map_err(|f| refusal(t, f))?;
            samples.push(sample);
            if start_network.is_none() {
                start_network = Some(self.now.borrow().network.clone());
            }
            while let Some(event) = events.next_if(|e| e.time_s <= t) {
                self.apply(&event.change);
                moved = true;
            }
            if moved {
                self.reconnect(&taps);
                match self.sample(t, &ode.u) {
                    Ok((sample, read)) => {
                        samples.push(sample);
                        relays = read;
                    }
                    Err(Failed::Outside {
                        variable,
                        element,
                        value,
                    }) => {
                        break DynamicsEnd::LeftDomain {
                            time_s: t,
                            variable,
                            element,
                            value,
                        };
                    }
                    Err(failed) => return Err(refusal(t, failed)),
                }
                ode = AdaptiveState::new(t, &ode.u, FIRST_STEP_S);
                moved = false;
            }
            if t >= c.horizon_s {
                break DynamicsEnd::Horizon;
            }
            while f64::from(tick) * c.sample_s <= t {
                tick += 1;
            }
            let mut next = (f64::from(tick) * c.sample_s).min(c.horizon_s);
            if let Some(event) = events.peek() {
                next = next.min(event.time_s);
            }
            let mut waits = Vec::with_capacity(taps.len());
            for (tap, relay) in taps.iter().zip(&relays) {
                let wait = match relay {
                    Some(v) => tap.time_to_tap_s(*v).map_err(|_| unread())?,
                    None => None,
                };
                next = wait.map_or(next, |wait| next.min(t + wait));
                waits.push(wait);
            }
            if let Some(Failed::Outside {
                variable,
                element,
                value,
            }) = self.advance(&mut ode, next)?
            {
                let sample = self.sample(ode.t, &ode.u);
                let (sample, _) = sample.map_err(|f| refusal(ode.t, f))?;
                samples.push(sample);
                break DynamicsEnd::LeftDomain {
                    time_s: ode.t,
                    variable,
                    element,
                    value,
                };
            }
            let relays = relays.iter().zip(&waits).zip(&self.study.regulators);
            for (tap, ((relay, wait), r)) in taps.iter_mut().zip(relays) {
                let Some(relay_v) = relay else { continue };
                // Exactly the wait when it is what ended the step.
                let passed = wait.filter(|wait| t + wait <= next).unwrap_or(next - t);
                let done = tap.advance(*relay_v, passed).map_err(|_| unread())?;
                if done.moved.is_some() {
                    moved = true;
                    tap_changes.push(TapChange {
                        time_s: next,
                        element: r.control.element.clone(),
                        tap: tap.tap(),
                    });
                }
            }
        };
        self.report(samples, tap_changes, end, start_network)
    }

    /// Whether the states of what is connected at the end stopped moving `over_s`
    /// before it.
    fn settled(&self, samples: &[DynamicsSample], over_s: f64, within: f64) -> bool {
        let Some(last) = samples.last() else {
            return false;
        };
        let states = |s: &DynamicsSample| {
            let motors = s.motors.iter().zip(&last.motors);
            let speeds = motors.map(|(m, end)| if end.connected { m.speed_rad_s } else { 0.0 });
            self.encode(&States {
                speeds: speeds.collect(),
                genset: s.generator.map(|g| g.state),
            })
        };
        let end = states(last);
        let near = |s: &DynamicsSample| {
            let states = states(s);
            states
                .iter()
                .zip(&end)
                .all(|(x, y)| (x - y).abs() <= within)
        };
        let mut late = (samples.iter()).filter(|s| s.time_s >= last.time_s - over_s);
        late.all(|s| s.taps == last.taps && near(s))
    }

    /// Give the regulators their taps and take the connected part again.
    fn reconnect(&self, taps: &[TapState]) {
        let mut now = self.now.borrow_mut();
        for (r, tap) in self.study.regulators.iter().zip(taps) {
            if let Some(ElementKind::StepRegulator(element)) = now.whole_mut(&r.control.element) {
                element.tap = tap.tap();
            }
        }
        now.connect(self.study);
    }

    fn report(
        &self,
        samples: Vec<DynamicsSample>,
        tap_changes: Vec<TapChange>,
        end: DynamicsEnd,
        start_network: Option<NetworkSpec>,
    ) -> Result<DynamicsReport, AcNetError> {
        let mut dips = Vec::with_capacity(self.study.watched.len());
        for (k, id) in self.study.watched.iter().enumerate() {
            let before_v = samples[0].watched_v[k];
            if !positive(before_v) {
                return Err(bad(id, "it has no voltage at the start"));
            }
            let (lowest_v, at_s) = lowest(&samples, |s| Some(s.watched_v[k]));
            dips.push(WatchedDip {
                element: id.clone(),
                before_v,
                lowest_v,
                at_s,
                dip: 1.0 - lowest_v / before_v,
            });
        }
        let generator_dip = samples[0].generator.map(|before| {
            let (lowest_v, lowest_v_at_s) = lowest(&samples, |s| s.generator.map(|g| g.voltage_v));
            let (lowest_hz, lowest_hz_at_s) =
                lowest(&samples, |s| s.generator.map(|g| g.frequency_hz));
            GeneratorDip {
                before_v: before.voltage_v,
                lowest_v,
                lowest_v_at_s,
                before_hz: before.frequency_hz,
                lowest_hz,
                lowest_hz_at_s,
            }
        });
        let now = self.now.borrow();
        Ok(DynamicsReport {
            samples,
            dips,
            generator_dip,
            tap_changes,
            end,
            solves: now.solves,
            state_of_charge: self.study.state_of_charge,
            start_network: start_network.unwrap_or_else(|| now.network.clone()),
            end_network: now.network.clone(),
            model: DYNAMICS_MODEL,
            no_claim: DYNAMICS_NO_CLAIM,
        })
    }
}

fn stopped(time_s: f64, cause: AcNetError) -> AcNetError {
    AcNetError::DynamicsStopped {
        time_s,
        cause: Box::new(cause),
    }
}

/// A failure at `time_s` that ends the run without a report.
fn refusal(time_s: f64, failed: Failed) -> AcNetError {
    match failed {
        Failed::Final(e) => e,
        Failed::Network(e) => stopped(time_s, e),
        Failed::Outside { element, .. } => bad(
            &element,
            "its state at the start is outside its model's range",
        ),
    }
}

fn unread() -> AcNetError {
    AcNetError::NonFiniteSolution
}

/// The lowest value over the samples and the first time it has it.
fn lowest(samples: &[DynamicsSample], of: impl Fn(&DynamicsSample) -> Option<f64>) -> (f64, f64) {
    let mut found = (f64::INFINITY, 0.0);
    for s in samples {
        if let Some(x) = of(s)
            && x < found.0
        {
            found = (x, s.time_s);
        }
    }
    found
}

/// How fast each motor would change its speed at the start, in rated speeds per
/// second; zero for one that is not connected.
pub(crate) fn imbalance(
    spec: &NetworkSpec,
    study: &RmsDynamics,
    cx: &Cx<'_>,
) -> Result<Vec<f64>, AcNetError> {
    let (run, start) = Run::start(spec, study, cx)?;
    let mut now = run.now.borrow_mut();
    let at = (run.snapshot(&mut now, &start)).map_err(|f| refusal(0.0, f))?;
    let motors = study.motors.iter().zip(&at.motors).zip(&run.rated);
    let off = motors.map(|((shaft, m), rated)| {
        if !m.connected {
            return Ok(0.0);
        }
        let load = shaft.load.at(m.speed_rad_s).map_err(|_| {
            bad(
                &shaft.element,
                "its load's torque does not reach its speed at the start",
            )
        })?;
        Ok((m.torque_nm - load) / shaft.inertia_kg_m2 / rated)
    });
    off.collect()
}

/// [`run_dynamics`], and whether every state was within `within` rated values of
/// its last one during the last `over_s` seconds.
pub(crate) fn run_and_settle(
    spec: &NetworkSpec,
    study: &RmsDynamics,
    over_s: f64,
    within: f64,
    cx: &Cx<'_>,
) -> Result<(DynamicsReport, bool), AcNetError> {
    let (run, start) = Run::start(spec, study, cx)?;
    let report = run.go(&start)?;
    let settled = run.settled(&report.samples, over_s, within);
    Ok((report, settled))
}

/// Run `study` on `spec` from its start to its horizon (module docs).
///
/// The start is what `spec` and `study` declare: each motor at its element's
/// slip, the taps of the elements, `disconnected` left out, and a generator in
/// the steady state that holds its set voltage under that network. To start from
/// the equilibrium of a loaded motor, give the network
/// [`crate::carry_shaft_loads`] settled.
///
/// # Errors
/// - [`AcNetError::BadDynamics`] for a study this network cannot take, with the
///   element and the reason;
/// - [`AcNetError::DynamicsStopped`] when the network has no solution at a time,
///   with the solver's own error;
/// - [`AcNetError::DynamicsOutOfSolves`] when `max_solves` runs out;
/// - any error of the generator's elements, of its voltage at the start and of a
///   regulator's reading;
/// - [`AcNetError::Cancelled`].
pub fn run_dynamics(
    spec: &NetworkSpec,
    study: &RmsDynamics,
    cx: &Cx<'_>,
) -> Result<DynamicsReport, AcNetError> {
    let (run, start) = Run::start(spec, study, cx)?;
    run.go(&start)
}
