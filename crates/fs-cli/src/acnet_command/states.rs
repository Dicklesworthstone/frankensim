//! The `steady_states` block of `frankensim acnet` (FE bead fe-o2mj).
//!
//! `steady_states {loads, distinct_voltage_v}` asks, beside the `nonlinear`
//! block, for every distinct steady state that Newton reaches from the
//! linear solve and from the solves with each named load made heavy and
//! light. The receipt's top level stays the state the plain solve or the
//! continuation reached. `steady_states.states` lists the ones the search
//! found, each with its start and the same solve fields, `unbalance`
//! readings (when the request asks for them) and `nonlinear`
//! object a nonlinear receipt has; `reported_state` is the index of the
//! top-level one among them, or null when the search did not reach it.
//! `exhaustive` is always false.

use fs_acnet::{
    NetworkReport, NetworkSpec, NonlinearControls, STATE_SEARCH_NO_CLAIM, ShaftLoadControls,
    StateSearch, StateStart, same_state, search_steady_states,
};

use super::derived::{Derived, unbalance_fields};
use super::nonlinear::{number, object_json};
use super::{
    Built, Failure, bad, error_code, field, in_cx, line, num, object, quote, refused,
    settled_network_fields, shaft, solve_failure,
};
use crate::json_read::JsonValue as J;

/// The block, and the request's `shaft_loads` controls beside it.
#[derive(Clone)]
pub(super) struct Search {
    pub(super) search: StateSearch,
    pub(super) shaft_loads: Option<ShaftLoadControls>,
}

/// The block, if the request has it. `nonlinear` says whether that block is
/// present, and `beside` names the present blocks this one is refused with.
pub(super) fn parse(
    root: &J,
    nonlinear: bool,
    beside: &[(bool, &str)],
) -> Result<Option<Search>, Failure> {
    let Some(block) = root.get("steady_states") else {
        return Ok(None);
    };
    object(block, &["loads", "distinct_voltage_v"], "steady_states")?;
    let loads = field(block, "loads", "steady_states")?
        .as_array()
        .and_then(|a| {
            a.iter()
                .map(|v| v.as_str().map(str::to_string))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| bad("steady_states.loads must be an array of element ids"))?;
    let distinct_voltage_v = number(block, "distinct_voltage_v", "steady_states")?;
    if !nonlinear {
        return Err(bad(
            "steady_states needs the nonlinear block: its controls run every start",
        ));
    }
    if let Some((_, what)) = beside.iter().find(|(present, _)| *present) {
        return Err(refused(
            "acnet.unsupported",
            format!("steady_states with {what}: the search is of the stated network alone"),
        ));
    }
    Ok(Some(Search {
        search: StateSearch {
            loads,
            distinct_voltage_v,
        },
        shaft_loads: None,
    }))
}

fn start_json(start: &StateStart, path: &str) -> Result<String, Failure> {
    Ok(match start {
        StateStart::Linear => "{\"kind\":\"linear\"}".to_string(),
        StateStart::ScaledLoad { element, scale } => format!(
            "{{\"kind\":\"scaled_load\",\"element\":{},\"scale\":{}}}",
            quote(element),
            num(*scale, &format!("{path}.start.scale"))?
        ),
    })
}

/// The receipt's `steady_states` object, followed by a comma; empty when
/// the request has no block. `reported` is the top-level state, if any.
pub(super) fn fields(
    spec: &NetworkSpec,
    derived: &Derived,
    controls: &NonlinearControls,
    reported: Option<&NetworkReport>,
    built: &Built,
    cards: &line::Cards,
) -> Result<String, Failure> {
    let Some(Search {
        search,
        shaft_loads,
    }) = &derived.states
    else {
        return Ok(String::new());
    };
    let report = in_cx(|cx| search_steady_states(spec, search, controls, shaft_loads.as_ref(), cx))
        .map_err(|e| solve_failure(&e, Some("steady_states")))?;
    let states = report
        .states
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let path = format!("steady_states.states[{i}]");
            let r = &s.steady_state;
            let (spec, settled) = match (&s.shaft_loads, shaft_loads) {
                (Some(own), Some(controls)) => (&own.network, shaft::render(own, controls)?),
                _ => (spec, built.settled.clone()),
            };
            let network = settled_network_fields(
                &r.network,
                spec,
                built,
                &settled,
                cards,
                &format!("{path}."),
            )?;
            let unbalance = unbalance_fields(derived, Some(&r.network))?;
            let nonlinear = object_json(r, &format!("{path}.nonlinear"))?;
            let nonlinear = nonlinear.strip_suffix(',').unwrap_or(&nonlinear);
            Ok(format!(
                "{{\"start\":{},{network}{unbalance}{nonlinear}}}",
                start_json(&s.start, &path)?
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?
        .join(",");
    let unsolved = report
        .unsolved
        .iter()
        .enumerate()
        .map(|(i, u)| {
            Ok(format!(
                "{{\"start\":{},\"code\":{},\"message\":{}}}",
                start_json(&u.start, &format!("steady_states.unsolved[{i}]"))?,
                quote(error_code(&u.refusal)),
                quote(&u.refusal.to_string()),
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?
        .join(",");
    let index = reported
        .and_then(|r| {
            report
                .states
                .iter()
                .position(|s| same_state(&s.steady_state.network, r, search.distinct_voltage_v))
        })
        .map_or_else(|| "null".to_string(), |k| k.to_string());
    Ok(format!(
        "\"steady_states\":{{\"distinct_voltage_v\":{},\"starts\":{},\"exhaustive\":false,\"reported_state\":{index},\"states\":[{states}],\"unsolved\":[{unsolved}],\"no_claim\":{}}},",
        num(
            search.distinct_voltage_v,
            "steady_states.distinct_voltage_v"
        )?,
        report.starts,
        quote(STATE_SEARCH_NO_CLAIM),
    ))
}
