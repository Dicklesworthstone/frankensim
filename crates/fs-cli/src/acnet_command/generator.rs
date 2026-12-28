//! The `regulated_generator` element and the `voltage_hold` block of
//! `frankensim acnet` (FE bead B-W2-GEN.1).
//!
//! The element is a three-phase machine whose regulator holds its terminal
//! voltage. The verb first finds the EMF that does
//! ([`fs_acnet::hold_voltage`]), together with the slips of motors that state
//! a power. Every other output is then of the network with that EMF, and the
//! receipt adds `regulated_generator`.
//!
//! A load above the machine's derated capability is refused with the limit
//! active (`acnet.generator_limit_active`), and a machine that does not state
//! one with `acnet.missing_input`.

use fs_acnet::{
    AcNetError, Droop, Element, GeneratorCapability, GeneratorLoad, LoadShareControls, NetworkSpec,
    NonlinearControls, RegulatedGenerator, SequenceComponents, ShaftLoadControls,
    VoltageHoldControls, VoltageHoldReport,
};

use super::load_share;
use super::motor_start::{self, MotorStart};
use super::nonlinear::{self, count, number};
use super::prepare::Refusal;
use super::{
    Failure, bad, complex, complex_field, coupled, in_cx, num, object, quote, refused, shaft,
    solve_failure, string, strings,
};
use crate::json_read::JsonValue as J;

/// The request blocks that read the network at another state than the one
/// whose voltage is held.
const ANOTHER_STATE: [&str; 11] = [
    "thevenin",
    "faults",
    "xr",
    "peak_multimode",
    "fault_preparation",
    "islands",
    "stall",
    "steady_states",
    "continuation",
    "regulation",
    "harmonics",
];

/// One of the request's generators and the elements it became.
pub(super) struct Machine {
    pub(super) generator: RegulatedGenerator,
    pub(super) droop: Option<Droop>,
    pub(super) elements: Vec<String>,
    pub(super) star: Option<String>,
}

/// How the machines are held.
enum By {
    /// One, at its set voltage.
    Voltage(VoltageHoldControls),
    /// One, at its set voltage until motors start on it.
    Start(Box<MotorStart>),
    /// Several, each on its droop.
    Droop(LoadShareControls),
}

/// The generators, at least one, and how closely they are held.
pub(super) struct Hold {
    machines: Vec<Machine>,
    by: By,
}

impl Hold {
    /// The internal star points, which the network declares beside the
    /// request's own nodes.
    pub(super) fn stars(&self) -> Vec<String> {
        self.machines
            .iter()
            .filter_map(|m| m.star.clone())
            .collect()
    }

    /// The machine whose voltage is held; `None` for several.
    pub(super) fn generator(&self) -> Option<&RegulatedGenerator> {
        match (&self.by, self.machines.as_slice()) {
            (By::Voltage(_), [machine]) => Some(&machine.generator),
            _ => None,
        }
    }
}

/// `elements[index]` as the elements the network holds.
pub(super) fn parse(
    value: &J,
    index: usize,
    machines: &mut Vec<Machine>,
) -> Result<Vec<Element>, coupled::Rejected> {
    let path = format!("elements[{index}]");
    let keys = [
        "id",
        "kind",
        "lines",
        "neutral",
        "set_line_v",
        "rated_line_v",
        "z2_ohm",
        "z0_ohm",
        "derated",
        "droop",
    ];
    object(value, &keys, &path)?;
    let capability = value
        .get("derated")
        .map(|derated| {
            let path = format!("{path}.derated");
            object(derated, &["apparent_va", "power_w"], &path)?;
            Ok::<_, Failure>(GeneratorCapability {
                apparent_va: number(derated, "apparent_va", &path)?,
                power_w: number(derated, "power_w", &path)?,
            })
        })
        .transpose()?;
    let generator = RegulatedGenerator {
        id: string(value, "id", &path)?,
        lines: strings(value, "lines", &path)?
            .try_into()
            .map_err(|_| bad(format!("{path}.lines must have three entries")))?,
        neutral: string(value, "neutral", &path)?,
        set_line_v: number(value, "set_line_v", &path)?,
        rated_line_v: number(value, "rated_line_v", &path)?,
        z2_ohm: complex_field(value, "z2_ohm", &path)?,
        z0_ohm: complex_field(value, "z0_ohm", &path)?,
        capability,
    };
    let built = generator.elements().map_err(coupled::Rejected::Built)?;
    machines.push(Machine {
        generator,
        droop: load_share::droop(value, &path)?,
        elements: built.elements.iter().map(|e| e.id.clone()).collect(),
        star: built.star,
    });
    Ok(built.elements)
}

/// How the request's generators are held: one needs the `voltage_hold` block and
/// several need `load_share`. `solve` is the request's `nonlinear` controls and
/// `shaft_loads` its loaded motors.
pub(super) fn hold(
    root: &J,
    machines: Vec<Machine>,
    solve: Option<NonlinearControls>,
    shaft_loads: Option<&ShaftLoadControls>,
) -> Result<Option<Hold>, Failure> {
    if machines.len() > 1 {
        let controls = load_share::parse(root, &machines, solve, shaft_loads)?;
        refuse_another_state(root, false)?;
        if root.get("motor_start").is_some() {
            return Err(refused(
                "acnet.unsupported",
                "motor_start on several regulated_generators: how they share the start is not modelled",
            ));
        }
        return Ok(Some(Hold {
            machines,
            by: By::Droop(controls),
        }));
    }
    if root.get("load_share").is_some() {
        return Err(bad("load_share needs two or more regulated_generators"));
    }
    if root.get("motor_start").is_some() && machines.is_empty() {
        return Err(bad("motor_start without a regulated_generator"));
    }
    let (block, machine) = match (root.get("voltage_hold"), machines.first()) {
        (None, None) => return Ok(None),
        (Some(block), Some(machine)) => (block, machine),
        (None, Some(_)) => return Err(bad("a regulated_generator needs the voltage_hold block")),
        (Some(_), None) => return Err(bad("voltage_hold without a regulated_generator")),
    };
    if machine.droop.is_some() {
        return Err(bad(format!(
            "regulated_generator {:?} has a droop, which says how several share a load; one alone holds its set voltage",
            machine.generator.id
        )));
    }
    object(block, &["voltage_tol_v", "max_solves"], "voltage_hold")?;
    let controls = VoltageHoldControls {
        voltage_tol_v: number(block, "voltage_tol_v", "voltage_hold")?,
        max_solves: count(block, "max_solves", "voltage_hold")?,
        solve,
        shaft_loads: shaft_loads.cloned(),
    };
    // The `generator_fault` block gives the machine its elements for a fault.
    refuse_another_state(root, root.get("generator_fault").is_some())?;
    let by = match root.get("motor_start") {
        Some(block) => By::Start(Box::new(motor_start::parse(block, controls)?)),
        None => By::Voltage(controls),
    };
    Ok(Some(Hold { machines, by }))
}

/// Refuse a block that reads the network at another state. With `faulted` a
/// fault is not one.
fn refuse_another_state(root: &J, faulted: bool) -> Result<(), Failure> {
    let refuses = |name: &str| {
        root.get(name).is_some() && !(faulted && matches!(name, "faults" | "fault_preparation"))
    };
    if let Some(name) = ANOTHER_STATE.iter().find(|name| refuses(name)) {
        return Err(refused(
            "acnet.unsupported",
            format!(
                "a regulated_generator with {name}: its elements stand for the machine in the one steady state whose voltage is held, and not in a fault, at another load or at another frequency"
            ),
        ));
    }
    Ok(())
}

/// The declared network with the voltage held, and the receipt's
/// `regulated_generator` object, any `shaft_loads` object after it, each
/// followed by a comma.
pub(super) fn settle(spec: &NetworkSpec, hold: &Hold) -> Result<(NetworkSpec, String), Refusal> {
    let (machine, controls) = match (&hold.by, hold.machines.as_slice()) {
        (By::Voltage(controls), [machine]) => (machine, controls),
        (By::Droop(controls), machines) => {
            return load_share::settle(spec, machines, controls);
        }
        (By::Start(start), [machine]) => return motor_start::settle(spec, machine, start),
        (By::Voltage(_) | By::Start(_), _) => {
            return Err(bad("voltage_hold holds one machine").into());
        }
    };
    let report = in_cx(|cx| fs_acnet::hold_voltage(spec, &machine.generator, controls, cx))
        .map_err(|e| Refusal {
            failure: solve_failure(&e, None),
            fields: refusal_fields(&e),
        })?;
    let mut fields = render(&report, machine, controls)?;
    if let (Some(report), Some(controls)) = (&report.shaft_loads, &controls.shaft_loads) {
        fields += &shaft::render(report, controls)?;
    }
    Ok((report.network, fields))
}

/// The typed fields of a refusal while the voltage is held, each preceded by
/// a comma.
pub(super) fn refusal_fields(e: &AcNetError) -> String {
    match e {
        AcNetError::GeneratorLimitActive {
            element,
            load,
            capability,
        } => limit_fields(element, load, capability, "load_at_set_voltage"),
        AcNetError::GeneratorVoltageNotHeld {
            element,
            max_solves,
        } => format!(
            ",\"generator_voltage_not_held\":{{\"element\":{},\"max_solves\":{max_solves}}}",
            quote(element)
        ),
        AcNetError::ShaftLoadNotCarried { .. } => shaft::refusal_fields(e),
        _ => nonlinear::refusal_fields(e),
    }
}

/// The active limit's fields, preceded by a comma. `load_key` names the state in
/// which the machine would give `load`.
pub(super) fn limit_fields(
    element: &str,
    load: &GeneratorLoad,
    capability: &GeneratorLoad,
    load_key: &str,
) -> String {
    // A load with no finite value has no JSON number.
    let side = |l: &GeneratorLoad| {
        let number = |x: f64| num(x, "load").unwrap_or_else(|_| "null".to_string());
        format!(
            "{{\"line_current_a\":{},\"power_w\":{}}}",
            number(l.line_current_a),
            number(l.power_w)
        )
    };
    let active: Vec<&str> = [
        (
            load.line_current_a > capability.line_current_a,
            "\"line_current\"",
        ),
        (load.power_w > capability.power_w, "\"power\""),
    ]
    .into_iter()
    .filter_map(|(active, name)| active.then_some(name))
    .collect();
    format!(
        ",\"generator_limit_active\":{{\"element\":{},\"limits\":[{}],{}:{},\"capability\":{}}}",
        quote(element),
        active.join(","),
        quote(load_key),
        side(load),
        side(capability)
    )
}

/// A load's line current and power, without braces.
pub(super) fn load_json(l: &GeneratorLoad, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "\"line_current_a\":{},\"power_w\":{}",
        num(l.line_current_a, &format!("{path}.line_current_a"))?,
        num(l.power_w, &format!("{path}.power_w"))?,
    ))
}

pub(super) fn sequences(s: &SequenceComponents, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "{{\"positive\":{},\"negative\":{},\"zero\":{}}}",
        complex(s.positive, &format!("{path}.positive"))?,
        complex(s.negative, &format!("{path}.negative"))?,
        complex(s.zero, &format!("{path}.zero"))?,
    ))
}

fn render(
    report: &VoltageHoldReport,
    machine: &Machine,
    controls: &VoltageHoldControls,
) -> Result<String, Failure> {
    let at = |key: &str| format!("regulated_generator.{key}");
    let g = &machine.generator;
    let ids: Vec<String> = machine.elements.iter().map(|id| quote(id)).collect();
    Ok(format!(
        "\"regulated_generator\":{{\"id\":{},\"elements\":[{}],\"star\":{},\"set_line_v\":{},\"voltage_v\":{},\"current_a\":{},\"load\":{{{},\"reactive_var\":{}}},\"capability\":{{{}}},\"solves\":{},\"max_solves\":{},\"voltage_tol_v\":{},\"no_claim\":{}}},",
        quote(&g.id),
        ids.join(","),
        machine.star.as_deref().map_or("null".into(), quote),
        num(g.set_line_v, &at("set_line_v"))?,
        sequences(&report.voltage_v, &at("voltage_v"))?,
        sequences(&report.current_a, &at("current_a"))?,
        load_json(&report.load, &at("load"))?,
        num(report.reactive_var, &at("load.reactive_var"))?,
        load_json(&report.capability, &at("capability"))?,
        report.solves,
        controls.max_solves,
        num(controls.voltage_tol_v, &at("voltage_tol_v"))?,
        quote(report.no_claim),
    ))
}
