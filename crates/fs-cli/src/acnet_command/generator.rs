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
    AcNetError, Element, GeneratorCapability, GeneratorLoad, NetworkSpec, NonlinearControls,
    RegulatedGenerator, SequenceComponents, ShaftLoadControls, VoltageHoldControls,
    VoltageHoldReport,
};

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

/// The request's generator and the elements it became.
pub(super) struct Machine {
    generator: RegulatedGenerator,
    elements: Vec<String>,
    star: Option<String>,
}

/// A generator and how closely its voltage is held.
pub(super) struct Hold {
    machine: Machine,
    controls: VoltageHoldControls,
}

impl Hold {
    /// The internal star point, which the network declares beside the
    /// request's own nodes.
    pub(super) fn star(&self) -> Option<String> {
        self.machine.star.clone()
    }

    /// The machine.
    pub(super) fn generator(&self) -> &RegulatedGenerator {
        &self.machine.generator
    }
}

/// `elements[index]` as the elements the network holds.
pub(super) fn parse(
    value: &J,
    index: usize,
    machine: &mut Option<Machine>,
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
    ];
    object(value, &keys, &path)?;
    if machine.is_some() {
        return Err(refused(
            "acnet.unsupported",
            format!("{path} is a second regulated_generator; how two share a load is not modelled"),
        )
        .into());
    }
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
    *machine = Some(Machine {
        generator,
        elements: built.elements.iter().map(|e| e.id.clone()).collect(),
        star: built.star,
    });
    Ok(built.elements)
}

/// The block, required exactly when the request has a generator. `solve` is
/// the request's `nonlinear` controls and `shaft_loads` its loaded motors.
pub(super) fn hold(
    root: &J,
    machine: Option<Machine>,
    solve: Option<NonlinearControls>,
    shaft_loads: Option<&ShaftLoadControls>,
) -> Result<Option<Hold>, Failure> {
    let (block, machine) = match (root.get("voltage_hold"), machine) {
        (None, None) => return Ok(None),
        (Some(block), Some(machine)) => (block, machine),
        (None, Some(_)) => return Err(bad("a regulated_generator needs the voltage_hold block")),
        (Some(_), None) => return Err(bad("voltage_hold without a regulated_generator")),
    };
    object(block, &["voltage_tol_v", "max_solves"], "voltage_hold")?;
    let controls = VoltageHoldControls {
        voltage_tol_v: number(block, "voltage_tol_v", "voltage_hold")?,
        max_solves: count(block, "max_solves", "voltage_hold")?,
        solve,
        shaft_loads: shaft_loads.cloned(),
    };
    // The `generator_fault` block gives the machine its elements for a fault.
    let faulted = root.get("generator_fault").is_some();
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
    Ok(Some(Hold { machine, controls }))
}

/// The declared network with the voltage held, and the receipt's
/// `regulated_generator` object, any `shaft_loads` object after it, each
/// followed by a comma.
pub(super) fn settle(spec: &NetworkSpec, hold: &Hold) -> Result<(NetworkSpec, String), Refusal> {
    let Hold { machine, controls } = hold;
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
fn refusal_fields(e: &AcNetError) -> String {
    match e {
        AcNetError::GeneratorLimitActive {
            element,
            load,
            capability,
        } => {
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
                ",\"generator_limit_active\":{{\"element\":{},\"limits\":[{}],\"load_at_set_voltage\":{},\"capability\":{}}}",
                quote(element),
                active.join(","),
                side(load),
                side(capability)
            )
        }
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
    let pair = |l: &GeneratorLoad, key: &str| {
        Ok::<_, Failure>(format!(
            "\"line_current_a\":{},\"power_w\":{}",
            num(l.line_current_a, &at(&format!("{key}.line_current_a")))?,
            num(l.power_w, &at(&format!("{key}.power_w")))?,
        ))
    };
    Ok(format!(
        "\"regulated_generator\":{{\"id\":{},\"elements\":[{}],\"star\":{},\"set_line_v\":{},\"voltage_v\":{},\"current_a\":{},\"load\":{{{},\"reactive_var\":{}}},\"capability\":{{{}}},\"solves\":{},\"max_solves\":{},\"voltage_tol_v\":{},\"no_claim\":{}}},",
        quote(&g.id),
        ids.join(","),
        machine.star.as_deref().map_or("null".into(), quote),
        num(g.set_line_v, &at("set_line_v"))?,
        sequences(&report.voltage_v, &at("voltage_v"))?,
        sequences(&report.current_a, &at("current_a"))?,
        pair(&report.load, "load")?,
        num(report.reactive_var, &at("load.reactive_var"))?,
        pair(&report.capability, "capability")?,
        report.solves,
        controls.max_solves,
        num(controls.voltage_tol_v, &at("voltage_tol_v"))?,
        quote(report.no_claim),
    ))
}
