//! The `stall` block of `frankensim acnet` (FE bead B-W1-ACNET-04C).
//!
//! `stall {motors [{element, stall_below_v, reaccelerate_at_v,
//! locked_rotor_ohm}], enumeration_cap}` asks for the network's
//! self-consistent stall states instead of one steady state: a motor (a
//! `zip_load`) below its stall voltage stays on the network as its
//! locked-rotor impedance, and between that voltage and its reacceleration
//! voltage either state can hold itself up.
//!
//! Beside a `continuation` block every state is followed up from no load with
//! its controls, so each names its branch, and a state whose loads meet a
//! fold first is in `stall.unsolved`.
//!
//! The receipt has no steady state at its top level, since the network has
//! no single one. `stall.states` lists each state's stalled motors, every
//! motor's terminal voltage, and the same solve fields and `nonlinear`
//! object a nonlinear receipt has. `stall.path` says how they were found,
//! and `stall.enumeration_closed` is false when a cap was reached or a
//! candidate had no computed steady state (`stall.unsolved`).

use std::fmt::Write as _;

use fs_acnet::{
    BracketRefusal, ContinuationControls, NetworkSpec, NonlinearControls, STALL_NO_CLAIM,
    StallControls, StallModel, StallPath, StallReport, StallState,
};

use super::nonlinear::{count, number, object_json};
use super::{
    Built, Failure, bad, complex_field, continuation, error_code, field, head, line,
    network_fields, num, object, quote, refused, string,
};
use crate::json_read::JsonValue as J;

/// The request's `stall` block.
pub(super) struct Stall {
    pub(super) motors: Vec<StallModel>,
    pub(super) controls: StallControls,
}

fn motor(value: &J, path: &str) -> Result<StallModel, Failure> {
    let keys = [
        "element",
        "stall_below_v",
        "reaccelerate_at_v",
        "locked_rotor_ohm",
    ];
    object(value, &keys, path)?;
    Ok(StallModel {
        element: string(value, "element", path)?,
        stall_below_v: number(value, "stall_below_v", path)?,
        reaccelerate_at_v: number(value, "reaccelerate_at_v", path)?,
        locked_rotor_ohm: complex_field(value, "locked_rotor_ohm", path)?,
    })
}

/// The block, if the request has it. `solve` is the request's `nonlinear`
/// controls, `trace` its `continuation` ones, and `beside` names the present
/// blocks it is refused with.
pub(super) fn parse(
    root: &J,
    solve: Option<NonlinearControls>,
    trace: Option<ContinuationControls>,
    beside: &[(bool, &str)],
) -> Result<Option<Stall>, Failure> {
    let Some(block) = root.get("stall") else {
        return Ok(None);
    };
    object(block, &["motors", "enumeration_cap"], "stall")?;
    let motors = field(block, "motors", "stall")?
        .as_array()
        .ok_or_else(|| bad("stall.motors must be an array"))?
        .iter()
        .enumerate()
        .map(|(i, m)| motor(m, &format!("stall.motors[{i}]")))
        .collect::<Result<Vec<_>, Failure>>()?;
    let enumeration_cap = count(block, "enumeration_cap", "stall")?;
    let Some(solve) = solve else {
        return Err(bad(
            "stall needs the nonlinear block: its controls solve every state",
        ));
    };
    if let Some((_, what)) = beside.iter().find(|(present, _)| *present) {
        return Err(refused(
            "acnet.unsupported",
            format!("stall with {what}: a stall study has a set of steady states, not one"),
        ));
    }
    Ok(Some(Stall {
        motors,
        controls: StallControls {
            solve,
            enumeration_cap,
            trace,
        },
    }))
}

fn list(items: &[String]) -> String {
    let quoted: Vec<String> = items.iter().map(|s| quote(s)).collect();
    format!("[{}]", quoted.join(","))
}

fn path_json(path: &StallPath) -> String {
    let because = match path {
        StallPath::Bracket => return "{\"kind\":\"bracket\"}".to_string(),
        StallPath::JointEnumeration { because } => because,
    };
    let reason = match because {
        BracketRefusal::Capacitance { element } => {
            format!("\"capacitance\",\"element\":{}", quote(element))
        }
        BracketRefusal::CurrentLimitedSource { element } => {
            format!("\"current_limited_source\",\"element\":{}", quote(element))
        }
        BracketRefusal::VoltageRoseWithStall { element } => {
            format!("\"voltage_rose_with_stall\",\"element\":{}", quote(element))
        }
        BracketRefusal::StateNotSolved { stalled } => {
            format!("\"state_not_solved\",\"stalled\":{}", list(stalled))
        }
        BracketRefusal::EndsNotNested { least, most } => format!(
            "\"ends_not_nested\",\"least\":{},\"most\":{}",
            list(least),
            list(most)
        ),
    };
    format!("{{\"kind\":\"joint_enumeration\",\"because\":{{\"reason\":{reason}}}}}")
}

fn state_json(
    state: &StallState,
    spec: &NetworkSpec,
    built: &Built,
    cards: &line::Cards,
    path: &str,
) -> Result<String, Failure> {
    let stalled: Vec<String> = state
        .motors
        .iter()
        .filter(|m| m.stalled)
        .map(|m| m.element.clone())
        .collect();
    let mut motors = String::new();
    for (i, m) in state.motors.iter().enumerate() {
        let sep = if i == 0 { "" } else { "," };
        let _ = write!(
            motors,
            "{sep}{{\"element\":{},\"stalled\":{},\"voltage_v\":{},\"in_band\":{}}}",
            quote(&m.element),
            m.stalled,
            num(m.voltage_v, &format!("{path}.motors[{i}].voltage_v"))?,
            m.in_band,
        );
    }
    let r = &state.steady_state;
    let network = network_fields(&r.network, spec, built, cards, &format!("{path}."))?;
    let nonlinear = object_json(r, &format!("{path}.nonlinear"))?;
    let nonlinear = nonlinear.strip_suffix(',').unwrap_or(&nonlinear);
    Ok(format!(
        "{{\"stalled\":{},\"motors\":[{motors}],{network}{nonlinear}}}",
        list(&stalled),
    ))
}

/// The stall study's receipt.
pub(super) fn receipt(
    spec: &NetworkSpec,
    report: &StallReport,
    controls: &StallControls,
    built: &Built,
    cards: &line::Cards,
) -> Result<String, Failure> {
    let states = report
        .states
        .iter()
        .enumerate()
        .map(|(i, s)| state_json(s, spec, built, cards, &format!("stall.states[{i}]")))
        .collect::<Result<Vec<_>, Failure>>()?
        .join(",");
    let unsolved = report
        .unsolved
        .iter()
        .map(|u| {
            format!(
                "{{\"stalled\":{},\"code\":{},\"message\":{}}}",
                list(&u.stalled),
                quote(error_code(&u.refusal)),
                quote(&u.refusal.to_string()),
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let cascade = report
        .cascade
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let path = format!("stall.stall_cascade_indicated[{i}]");
            Ok(format!(
                "{{\"element\":{},\"voltage_before_v\":{},\"voltage_after_v\":{}}}",
                quote(&m.element),
                num(m.voltage_before_v, &format!("{path}.voltage_before_v"))?,
                num(m.voltage_after_v, &format!("{path}.voltage_after_v"))?,
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?
        .join(",");
    let (traced, no_claim) = match &controls.trace {
        Some(trace) => (
            format!(",\"continuation\":{}", continuation::controls_echo(trace)?),
            continuation::REACHED_NO_CLAIM,
        ),
        None => (String::new(), super::nonlinear::no_claim(spec)),
    };
    let index = |k: Option<usize>| k.map_or_else(|| "null".to_string(), |k| k.to_string());
    Ok(format!(
        "{}\"stall\":{{\"path\":{},\"enumeration_cap\":{},\"enumeration_closed\":{},\"solves\":{},\"least_stalled\":{},\"most_stalled\":{},\"states\":[{states}],\"unsolved\":[{unsolved}],\"stall_cascade_indicated\":[{cascade}],\"stall_cascade_not_computed\":{}{traced}}},\"no_claim\":{}}}\n",
        head(spec)?,
        path_json(&report.path),
        controls.enumeration_cap,
        report.enumeration_closed,
        report.solves,
        index(report.least_stalled),
        index(report.most_stalled),
        list(&report.cascade_not_computed),
        quote(&format!("{no_claim} Its states are {STALL_NO_CLAIM}.")),
    ))
}
