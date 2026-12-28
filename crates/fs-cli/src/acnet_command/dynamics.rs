//! The `dynamics` block of `frankensim acnet` (FE bead B-W2-ACNET-RMS.4): where
//! the system goes from each declared start through the declared events.
//!
//! Each of `initial_states` is one run of [`fs_acnet::assess_stability`]. The
//! receipt adds `dynamics`, and only there does `dynamic_stability` read
//! `assessed`, with the model, the start, the disturbance and the outcome. Every
//! other output is of the network at the first start, before the events, and
//! keeps its own labels.

use fs_acnet::{
    AcNetError, Change, DelayedRegulator, DynamicEvent, DynamicGenerator, DynamicsControls,
    DynamicsSample, ElementKind, InitialState, MotorShaft, NetworkSpec, NonlinearControls,
    RmsDynamics, StabilityAssessment, StabilityControls, StabilityOutcome,
};
use fs_phs::genset::{Genset, GensetState, Governor, VoltageRegulator};
use fs_phs::rms::LoadTorque;

use super::generator::{self, Machine};
use super::nonlinear::{count, number};
use super::prepare::{Refusal, one_of};
use super::{
    Failure, bad, complex, complex_field, field, generator_fault, in_cx, num, object, quote,
    refused, regulator, solve_failure, string, strings,
};
use crate::json_read::JsonValue as J;

const PATH: &str = "dynamics";

/// The request blocks that read the network at another state than a start.
const ANOTHER_STATE: [&str; 16] = [
    "thevenin",
    "faults",
    "xr",
    "peak_multimode",
    "fault_preparation",
    "islands",
    "steady_states",
    "regulation",
    "shaft_loads",
    "voltage_hold",
    "load_share",
    "motor_start",
    "generator_fault",
    "island",
    "thermal",
    "harmonics",
];

/// A declared start.
struct Start {
    id: String,
    from: InitialState,
    /// The slips of the motors it names; the others keep their elements'.
    slips: Vec<(String, f64)>,
}

/// The block, read.
pub(super) struct Dynamics {
    machine: Option<Machine>,
    study: RmsDynamics,
    starts: Vec<Start>,
    settled_over_s: f64,
    settled_within: f64,
}

impl Dynamics {
    /// The generator's internal star point, which the network declares beside the
    /// request's own nodes.
    pub(super) fn star(&self) -> Option<String> {
        self.machine.as_ref().and_then(|m| m.star.clone())
    }
}

/// The array `key` of `value`, each entry read by `each` at its path; empty when
/// the key is absent and not `required`.
fn list<T>(
    value: &J,
    key: &str,
    path: &str,
    required: bool,
    each: impl Fn(&J, &str) -> Result<T, Failure>,
) -> Result<Vec<T>, Failure> {
    if !required && value.get(key).is_none() {
        return Ok(Vec::new());
    }
    let items = field(value, key, path)?
        .as_array()
        .ok_or_else(|| bad(format!("{path}.{key} must be an array")))?;
    (items.iter().enumerate())
        .map(|(i, item)| each(item, &format!("{path}.{key}[{i}]")))
        .collect()
}

fn shaft(value: &J, path: &str) -> Result<MotorShaft, Failure> {
    let keys = ["element", "pole_pairs", "inertia_kg_m2", "load_torque_nm"];
    object(value, &keys, path)?;
    let points = list(value, "load_torque_nm", path, true, |point, path| {
        let pair = point.as_array().filter(|p| p.len() == 2);
        pair.and_then(|p| Some([p[0].as_f64()?, p[1].as_f64()?]))
            .ok_or_else(|| bad(format!("{path} must be [rad/s, N m]")))
    })?;
    Ok(MotorShaft {
        element: string(value, "element", path)?,
        pole_pairs: u32::try_from(count(value, "pole_pairs", path)?)
            .map_err(|_| bad(format!("{path}.pole_pairs is too large")))?,
        inertia_kg_m2: number(value, "inertia_kg_m2", path)?,
        load: LoadTorque::new(points)
            .map_err(|e| refused("acnet.bad_dynamics", format!("{path}.load_torque_nm: {e}")))?,
    })
}

fn delayed(value: &J, path: &str) -> Result<DelayedRegulator, Failure> {
    Ok(DelayedRegulator {
        control: regulator::control(value, path, &["delay_s", "repeat_delay_s"])?,
        delay_s: number(value, "delay_s", path)?,
        repeat_delay_s: number(value, "repeat_delay_s", path)?,
    })
}

fn event(value: &J, path: &str) -> Result<DynamicEvent, Failure> {
    let keys = ["time_s", "connect", "disconnect", "source", "emf_v"];
    object(value, &keys, path)?;
    let has = |key: &str| value.get(key).is_some();
    let change = match (has("connect"), has("disconnect"), has("source")) {
        (true, false, false) if !has("emf_v") => Change::Connect {
            element: string(value, "connect", path)?,
        },
        (false, true, false) if !has("emf_v") => Change::Disconnect {
            element: string(value, "disconnect", path)?,
        },
        (false, false, true) => Change::SourceVoltage {
            element: string(value, "source", path)?,
            emf_v: complex_field(value, "emf_v", path)?,
        },
        _ => {
            return Err(bad(format!(
                "{path} must state one of connect, disconnect, and source with emf_v"
            )));
        }
    };
    Ok(DynamicEvent {
        time_s: number(value, "time_s", path)?,
        change,
    })
}

fn start(value: &J, path: &str) -> Result<Start, Failure> {
    object(value, &["id", "from", "slips"], path)?;
    if value.get("from").and_then(J::as_str) == Some("stall_bracket") {
        return Err(bracket(&format!("{path}.from")));
    }
    let kinds = [InitialState::Equilibrium, InitialState::Carried];
    Ok(Start {
        id: string(value, "id", path)?,
        from: one_of(value, "from", path, &kinds.map(|k| (k.name(), k)))?,
        slips: list(value, "slips", path, false, |slip, path| {
            object(slip, &["element", "slip"], path)?;
            Ok((string(slip, "element", path)?, number(slip, "slip", path)?))
        })?,
    })
}

/// A static stall bracket is no start.
fn bracket(what: &str) -> Failure {
    refused(
        "acnet.stall_bracket_start",
        format!(
            "{what}: the states of a stall bracket bound a motor's voltage and are no state its speed passes; start from an equilibrium or a carried state"
        ),
    )
}

fn genset(block: &J, machine: Machine) -> Result<(Machine, DynamicGenerator), Failure> {
    let path = "dynamics.generator";
    let value = field(block, "generator", PATH)?;
    object(value, &["datasheet", "regulator", "governor"], path)?;
    let sheet = generator_fault::datasheet(value, path)?;
    let (regulator, governor) = (
        field(value, "regulator", path)?,
        field(value, "governor", path)?,
    );
    let (r_path, g_path) = (
        "dynamics.generator.regulator",
        "dynamics.generator.governor",
    );
    let keys = ["gain", "integral_per_s", "exciter_time_s", "ceiling_v"];
    object(regulator, &keys, r_path)?;
    let keys = [
        "no_load_rad_s",
        "droop_rad_s_per_nm",
        "time_constant_s",
        "max_torque_nm",
    ];
    object(governor, &keys, g_path)?;
    let genset = Genset::new(
        sheet,
        VoltageRegulator {
            set_phase_v: machine.generator.set_line_v / 3f64.sqrt(),
            gain: number(regulator, "gain", r_path)?,
            integral_per_s: number(regulator, "integral_per_s", r_path)?,
            exciter_time_s: number(regulator, "exciter_time_s", r_path)?,
            ceiling_v: number(regulator, "ceiling_v", r_path)?,
        },
        Governor {
            no_load_rad_s: number(governor, "no_load_rad_s", g_path)?,
            droop_rad_s_per_nm: number(governor, "droop_rad_s_per_nm", g_path)?,
            time_constant_s: number(governor, "time_constant_s", g_path)?,
            max_torque_nm: number(governor, "max_torque_nm", g_path)?,
        },
    )
    .map_err(|e| refused("acnet.bad_dynamics", format!("{path}: {e}")))?;
    let generator = machine.generator.clone();
    Ok((machine, DynamicGenerator { generator, genset }))
}

/// Refuse the block beside one that reads the network at another state.
pub(super) fn admit(root: &J) -> Result<(), Failure> {
    if root.get(PATH).is_none() {
        return Ok(());
    }
    if root.get("stall").is_some() {
        return Err(bracket("dynamics with stall"));
    }
    (ANOTHER_STATE.iter().find(|name| root.get(name).is_some()))
        .map_or(Ok(()), |name| Err(another_state(name)))
}

fn another_state(name: &str) -> Failure {
    refused(
        "acnet.unsupported",
        format!("dynamics with {name}, which reads the network at a state that is not a start"),
    )
}

/// The block, if the request has it, and the machines it leaves to the others.
/// `solve` is the request's `nonlinear` controls.
pub(super) fn parse(
    root: &J,
    mut machines: Vec<Machine>,
    solve: Option<NonlinearControls>,
    subtransient: bool,
) -> Result<(Option<Dynamics>, Vec<Machine>), Failure> {
    let Some(block) = root.get(PATH) else {
        return Ok((None, machines));
    };
    if subtransient {
        return Err(another_state("a subtransient_source"));
    }
    if machines.len() > 1 {
        return Err(refused(
            "acnet.unsupported",
            "dynamics with several regulated_generators: how they share a change is not modelled",
        ));
    }
    let keys = [
        "motors",
        "generator",
        "regulators",
        "disconnected",
        "events",
        "watched",
        "state_of_charge",
        "initial_states",
        "settled",
        "horizon_s",
        "sample_s",
        "tolerance",
        "emf_tol_v",
        "max_solves",
    ];
    object(block, &keys, PATH)?;
    let (machine, generator) = match (machines.pop(), block.get("generator").is_some()) {
        (None, false) => (None, None),
        (Some(machine), true) => {
            if machine.droop.is_some() {
                return Err(bad(
                    "a regulated_generator with a droop: dynamics.generator states its governor's",
                ));
            }
            let (machine, generator) = genset(block, machine)?;
            (Some(machine), Some(generator))
        }
        (Some(_), false) => {
            return Err(bad("a regulated_generator needs dynamics.generator"));
        }
        (None, true) => {
            return Err(bad("dynamics.generator without a regulated_generator"));
        }
    };
    let settled = field(block, "settled", PATH)?;
    object(settled, &["over_s", "within"], "dynamics.settled")?;
    let starts = list(block, "initial_states", PATH, true, start)?;
    if starts.is_empty() {
        return Err(bad("dynamics.initial_states must state where to start"));
    }
    let twice = |(k, s): (usize, &Start)| starts[..k].iter().any(|o| o.id == s.id);
    if starts.iter().enumerate().any(twice) {
        return Err(bad("dynamics.initial_states has an id twice"));
    }
    let study = RmsDynamics {
        motors: list(block, "motors", PATH, true, shaft)?,
        generator,
        regulators: list(block, "regulators", PATH, false, delayed)?,
        disconnected: strings(block, "disconnected", PATH)?,
        events: list(block, "events", PATH, true, event)?,
        watched: strings(block, "watched", PATH)?,
        state_of_charge: match block.get("state_of_charge") {
            Some(_) => Some(number(block, "state_of_charge", PATH)?),
            None => None,
        },
        controls: DynamicsControls {
            horizon_s: number(block, "horizon_s", PATH)?,
            sample_s: number(block, "sample_s", PATH)?,
            tolerance: number(block, "tolerance", PATH)?,
            emf_tol_v: number(block, "emf_tol_v", PATH)?,
            max_solves: count(block, "max_solves", PATH)?,
            solve,
        },
    };
    let dynamics = Dynamics {
        machine,
        study,
        starts,
        settled_over_s: number(settled, "over_s", "dynamics.settled")?,
        settled_within: number(settled, "within", "dynamics.settled")?,
    };
    Ok((Some(dynamics), machines))
}

/// The network at the first start, and the receipt's `dynamics` object followed
/// by a comma.
pub(super) fn settle(spec: &NetworkSpec, d: &Dynamics) -> Result<(NetworkSpec, String), Refusal> {
    switched(spec, &d.study)?;
    let mut assessments = Vec::with_capacity(d.starts.len());
    let mut first = None;
    for (k, start) in d.starts.iter().enumerate() {
        let network = at_start(spec, start)?;
        let controls = StabilityControls {
            initial: start.from,
            settled_over_s: d.settled_over_s,
            settled_within: d.settled_within,
        };
        let a = in_cx(|cx| fs_acnet::assess_stability(&network, &d.study, &controls, cx)).map_err(
            |e| Refusal {
                failure: solve_failure(&e, Some(&format!("initial state {:?}", start.id))),
                fields: refusal_fields(&e, start),
            },
        )?;
        assessments.push(assessment(
            &a,
            start,
            d,
            &format!("dynamics.assessments[{k}]"),
        )?);
        first.get_or_insert(a.run.start_network);
    }
    let at = |key: &str| format!("dynamics.{key}");
    let c = &d.study.controls;
    let generator = d.machine.as_ref().map_or("null".into(), |m| {
        format!(
            "{{\"id\":{},\"elements\":[{}],\"star\":{}}}",
            quote(&m.generator.id),
            names(&m.elements),
            m.star.as_deref().map_or("null".into(), quote),
        )
    });
    let fields = format!(
        "\"dynamics\":{{\"generator\":{generator},\"watched\":[{}],\"state_of_charge\":{},\"controls\":{{\"horizon_s\":{},\"sample_s\":{},\"tolerance\":{},\"emf_tol_v\":{},\"max_solves\":{},\"settled\":{{\"over_s\":{},\"within\":{}}}}},\"assessments\":[{}],\"no_claim\":{}}},",
        names(&d.study.watched),
        super::opt(d.study.state_of_charge, &at("state_of_charge"))?,
        num(c.horizon_s, &at("controls.horizon_s"))?,
        num(c.sample_s, &at("controls.sample_s"))?,
        num(c.tolerance, &at("controls.tolerance"))?,
        num(c.emf_tol_v, &at("controls.emf_tol_v"))?,
        c.max_solves,
        num(d.settled_over_s, &at("controls.settled.over_s"))?,
        num(d.settled_within, &at("controls.settled.within"))?,
        assessments.join(","),
        quote(fs_acnet::DYNAMICS_NO_CLAIM),
    );
    Ok((first.unwrap_or_else(|| spec.clone()), fields))
}

/// Refuse to connect or disconnect an element the receipt reads elsewhere.
fn switched(spec: &NetworkSpec, study: &RmsDynamics) -> Result<(), Failure> {
    let events = study.events.iter().filter_map(|e| match &e.change {
        Change::Connect { element } | Change::Disconnect { element } => Some(element),
        Change::SourceVoltage { .. } => None,
    });
    for id in study.disconnected.iter().chain(events) {
        let fixed = spec.elements.iter().any(|e| {
            e.id == *id
                && !matches!(
                    e.kind,
                    ElementKind::InductionMotor(_)
                        | ElementKind::ZipLoad { .. }
                        | ElementKind::Impedance { .. }
                )
        });
        if fixed {
            return Err(refused(
                "acnet.unsupported",
                format!(
                    "dynamics connects and disconnects motors, zip_loads and impedances, and {id:?} is none of them"
                ),
            ));
        }
    }
    Ok(())
}

/// `spec` with the slips a start names.
fn at_start(spec: &NetworkSpec, start: &Start) -> Result<NetworkSpec, Failure> {
    let mut network = spec.clone();
    for (id, slip) in &start.slips {
        let element = network.elements.iter_mut().find(|e| e.id == *id);
        let Some(ElementKind::InductionMotor(m)) = element.map(|e| &mut e.kind) else {
            return Err(bad(format!(
                "initial state {:?} states a slip of {id:?}, which is no induction_motor of the request",
                start.id
            )));
        };
        m.slip = *slip;
    }
    Ok(network)
}

/// The typed fields of a refusal, each preceded by a comma.
fn refusal_fields(e: &AcNetError, start: &Start) -> String {
    match e {
        AcNetError::DynamicsStopped { time_s, cause } => format!(
            ",\"dynamics_stopped\":{{\"initial_state\":{},\"time_s\":{}}}{}",
            quote(&start.id),
            num(*time_s, "time_s").unwrap_or_else(|_| "null".to_string()),
            generator::refusal_fields(cause)
        ),
        _ => generator::refusal_fields(e),
    }
}

fn names(ids: &[String]) -> String {
    ids.iter().map(|id| quote(id)).collect::<Vec<_>>().join(",")
}

fn numbers(values: &[f64], path: &str) -> Result<String, Failure> {
    let values = values.iter().enumerate();
    let written = values.map(|(i, x)| num(*x, &format!("{path}[{i}]")));
    Ok(written.collect::<Result<Vec<_>, _>>()?.join(","))
}

fn assessment(
    a: &StabilityAssessment,
    start: &Start,
    d: &Dynamics,
    path: &str,
) -> Result<String, Failure> {
    let at = |key: &str| format!("{path}.{key}");
    let slips = (d.study.motors.iter().zip(&a.slips))
        .map(|(m, slip)| {
            Ok(format!(
                "{{\"element\":{},\"slip\":{}}}",
                quote(&m.element),
                num(*slip, &at("initial_state.slips"))?
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let events = (d.study.events.iter())
        .map(|e| {
            let what = match &e.change {
                Change::Connect { element } => format!("\"connect\":{}", quote(element)),
                Change::Disconnect { element } => format!("\"disconnect\":{}", quote(element)),
                Change::SourceVoltage { element, emf_v } => format!(
                    "\"source\":{},\"emf_v\":{}",
                    quote(element),
                    complex(*emf_v, &at("disturbance.emf_v"))?
                ),
            };
            let time_s = num(e.time_s, &at("disturbance.time_s"))?;
            Ok(format!("{{\"time_s\":{time_s},{what}}}"))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let outcome = match &a.outcome {
        StabilityOutcome::Settles { to_equilibrium } => format!(
            "{{\"settles\":{{\"to_equilibrium\":{}}}}}",
            sample(to_equilibrium, d, &at("outcome"))?
        ),
        StabilityOutcome::DoesNotSettle { state_at_horizon } => format!(
            "{{\"does_not_settle\":{{\"state_at_horizon\":{}}}}}",
            sample(state_at_horizon, d, &at("outcome"))?
        ),
        StabilityOutcome::LeavesDomain {
            variable,
            element,
            time_s,
            value,
        } => format!(
            "{{\"leaves_domain\":{{\"variable\":{},\"element\":{},\"time_s\":{},\"value\":{}}}}}",
            quote(variable),
            quote(element),
            num(*time_s, &at("outcome.time_s"))?,
            num(*value, &at("outcome.value"))?
        ),
    };
    let samples = (a.run.samples.iter().enumerate())
        .map(|(i, s)| sample(s, d, &at(&format!("samples[{i}]"))))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!(
        "{{\"dynamic_stability\":{{\"assessed\":{{\"model\":{},\"initial_state\":{{\"id\":{},\"from\":\"{}\",\"slips\":[{}]}},\"disturbance\":{{\"disconnected\":[{}],\"events\":[{}]}},\"outcome\":{outcome}}}}},{},\"samples\":[{}],\"solves\":{}}}",
        quote(a.run.model),
        quote(&start.id),
        a.initial.name(),
        slips.join(","),
        names(&d.study.disconnected),
        events.join(","),
        extremes(a, path)?,
        samples.join(","),
        a.run.solves,
    ))
}

/// The dips and the tap changes.
fn extremes(a: &StabilityAssessment, path: &str) -> Result<String, Failure> {
    let at = |key: &str| format!("{path}.{key}");
    let dips = (a.run.dips.iter())
        .map(|d| {
            let at = |key: &str| at(&format!("dips.{}.{key}", d.element));
            Ok(format!(
                "{{\"element\":{},\"before_v\":{},\"lowest_v\":{},\"at_s\":{},\"dip\":{}}}",
                quote(&d.element),
                num(d.before_v, &at("before_v"))?,
                num(d.lowest_v, &at("lowest_v"))?,
                num(d.at_s, &at("at_s"))?,
                num(d.dip, &at("dip"))?
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let generator = match &a.run.generator_dip {
        None => "null".to_string(),
        Some(g) => {
            let at = |key: &str| at(&format!("generator_dip.{key}"));
            format!(
                "{{\"before_v\":{},\"lowest_v\":{},\"lowest_v_at_s\":{},\"before_hz\":{},\"lowest_hz\":{},\"lowest_hz_at_s\":{}}}",
                num(g.before_v, &at("before_v"))?,
                num(g.lowest_v, &at("lowest_v"))?,
                num(g.lowest_v_at_s, &at("lowest_v_at_s"))?,
                num(g.before_hz, &at("before_hz"))?,
                num(g.lowest_hz, &at("lowest_hz"))?,
                num(g.lowest_hz_at_s, &at("lowest_hz_at_s"))?
            )
        }
    };
    let taps = (a.run.tap_changes.iter())
        .map(|t| {
            Ok(format!(
                "{{\"time_s\":{},\"element\":{},\"tap\":{}}}",
                num(t.time_s, &at("tap_changes.time_s"))?,
                quote(&t.element),
                t.tap
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(format!(
        "\"dips\":[{}],\"generator_dip\":{generator},\"tap_changes\":[{}]",
        dips.join(","),
        taps.join(",")
    ))
}

fn sample(s: &DynamicsSample, d: &Dynamics, path: &str) -> Result<String, Failure> {
    let at = |key: &str| format!("{path}.{key}");
    let motors = (d.study.motors.iter().zip(&s.motors))
        .map(|(shaft, m)| {
            let at = |key: &str| at(&format!("motors.{}.{key}", shaft.element));
            Ok(format!(
                "{{\"element\":{},\"connected\":{},\"speed_rad_s\":{},\"slip\":{},\"torque_nm\":{},\"current_a\":{}}}",
                quote(&shaft.element),
                m.connected,
                num(m.speed_rad_s, &at("speed_rad_s"))?,
                num(m.slip, &at("slip"))?,
                num(m.torque_nm, &at("torque_nm"))?,
                num(m.current_a, &at("current_a"))?
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let generator = match &s.generator {
        None => "null".to_string(),
        Some(g) => format!(
            "{{\"frequency_hz\":{},\"voltage_v\":{},\"current_a\":{},\"power_w\":{},{}}}",
            num(g.frequency_hz, &at("generator.frequency_hz"))?,
            num(g.voltage_v, &at("generator.voltage_v"))?,
            num(g.current_a, &at("generator.current_a"))?,
            num(g.power_w, &at("generator.power_w"))?,
            machine(&g.state, &at("generator"))?
        ),
    };
    let taps: Vec<String> = s.taps.iter().map(i32::to_string).collect();
    Ok(format!(
        "{{\"time_s\":{},\"watched_v\":[{}],\"motors\":[{}],\"generator\":{generator},\"taps\":[{}]}}",
        num(s.time_s, &at("time_s"))?,
        numbers(&s.watched_v, &at("watched_v"))?,
        motors.join(","),
        taps.join(",")
    ))
}

/// What of the generator's states a reader can compare with its datasheet.
fn machine(s: &GensetState, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "\"field_v\":{},\"shaft_nm\":{}",
        num(s.field_v, &format!("{path}.field_v"))?,
        num(s.shaft_nm, &format!("{path}.shaft_nm"))?
    ))
}
