//! The `load_share` block of `frankensim acnet` (FE bead B-W2-GEN.2): two or
//! more `regulated_generator`s in parallel, each on the `droop` it states.
//!
//! The verb first finds the machines' EMFs and their common frequency
//! ([`fs_acnet::share_load`]), together with the slips of motors that state a
//! power. Every other output is then of the network with those EMFs, and the
//! receipt adds `load_share`. A machine without a droop is refused as
//! `unsupported_configuration(parallel_grid_forming_without_droop)`.

use fs_acnet::{
    AcNetError, Droop, GeneratorShare, LoadShareControls, NetworkSpec, NonlinearControls,
    PARALLEL_WITHOUT_DROOP, ParallelGenerator, ShaftLoadControls,
};

use super::generator::{self, Machine, load_json, sequences};
use super::nonlinear::{count, number};
use super::prepare::Refusal;
use super::{Failure, bad, field, in_cx, num, object, quote, shaft, solve_failure};
use crate::json_read::JsonValue as J;

/// An element's `droop`, `None` without it.
pub(super) fn droop(element: &J, path: &str) -> Result<Option<Droop>, Failure> {
    let Some(droop) = element.get("droop") else {
        return Ok(None);
    };
    let path = format!("{path}.droop");
    object(droop, &["no_load_hz", "hz_per_w", "v_per_var"], &path)?;
    Ok(Some(Droop {
        no_load_hz: number(droop, "no_load_hz", &path)?,
        hz_per_w: number(droop, "hz_per_w", &path)?,
        v_per_var: number(droop, "v_per_var", &path)?,
    }))
}

/// The block for `machines`, of which there are two or more.
pub(super) fn parse(
    root: &J,
    machines: &[Machine],
    solve: Option<NonlinearControls>,
    shaft_loads: Option<&ShaftLoadControls>,
) -> Result<LoadShareControls, Failure> {
    let path = "load_share";
    let without = machines.iter().filter(|m| m.droop.is_none());
    let without: Vec<String> = without.map(|m| m.generator.id.clone()).collect();
    if !without.is_empty() {
        let refusal = AcNetError::UnsupportedConfiguration {
            what: PARALLEL_WITHOUT_DROOP,
            elements: without,
        };
        return Err(solve_failure(&refusal, None));
    }
    if root.get("voltage_hold").is_some() {
        return Err(bad(
            "voltage_hold is for one regulated_generator; several are on their droops, by the load_share block",
        ));
    }
    let block = field(root, path, "request")?;
    let keys = ["voltage_tol_v", "frequency_tol_hz", "max_iterations"];
    object(block, &keys, path)?;
    Ok(LoadShareControls {
        voltage_tol_v: number(block, "voltage_tol_v", path)?,
        frequency_tol_hz: number(block, "frequency_tol_hz", path)?,
        max_iterations: count(block, "max_iterations", path)?,
        solve,
        shaft_loads: shaft_loads.cloned(),
    })
}

/// The declared network with every machine on its droop, and the receipt's
/// `load_share` object, any `shaft_loads` object after it, each followed by a
/// comma.
pub(super) fn settle(
    spec: &NetworkSpec,
    machines: &[Machine],
    controls: &LoadShareControls,
) -> Result<(NetworkSpec, String), Refusal> {
    let units: Vec<ParallelGenerator> = machines
        .iter()
        .map(|m| ParallelGenerator {
            generator: m.generator.clone(),
            droop: m.droop,
        })
        .collect();
    let report =
        in_cx(|cx| fs_acnet::share_load(spec, &units, controls, cx)).map_err(|e| Refusal {
            failure: solve_failure(&e, None),
            fields: refusal_fields(&e),
        })?;
    let shares = (machines.iter().zip(&report.shares).enumerate())
        .map(|(i, (machine, share))| {
            share_json(machine, share, &format!("load_share.generators[{i}]"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut fields = format!(
        "\"load_share\":{{\"frequency_hz\":{},\"generators\":[{}],\"iterations\":{},\"max_iterations\":{},\"voltage_tol_v\":{},\"frequency_tol_hz\":{},\"no_claim\":{}}},",
        num(report.frequency_hz, "load_share.frequency_hz")?,
        shares.join(","),
        report.iterations,
        controls.max_iterations,
        num(controls.voltage_tol_v, "load_share.voltage_tol_v")?,
        num(controls.frequency_tol_hz, "load_share.frequency_tol_hz")?,
        quote(report.no_claim),
    );
    if let (Some(report), Some(controls)) = (&report.shaft_loads, &controls.shaft_loads) {
        fields += &shaft::render(report, controls)?;
    }
    Ok((report.network, fields))
}

/// The typed fields of a refusal, each preceded by a comma.
fn refusal_fields(e: &AcNetError) -> String {
    // A difference with no finite value has no JSON number.
    let number = |x: f64| num(x, "load_share").unwrap_or_else(|_| "null".to_string());
    match e {
        AcNetError::GeneratorLimitActive {
            element,
            load,
            capability,
        } => generator::limit_fields(element, load, capability, "load_on_its_droop"),
        AcNetError::LoadShareNotSettled {
            max_iterations,
            voltage_off_v,
            frequency_off_hz,
        } => format!(
            ",\"load_share_not_settled\":{{\"max_iterations\":{max_iterations},\"voltage_off_v\":{},\"frequency_off_hz\":{}}}",
            number(*voltage_off_v),
            number(*frequency_off_hz)
        ),
        _ => generator::refusal_fields(e),
    }
}

fn share_json(machine: &Machine, share: &GeneratorShare, path: &str) -> Result<String, Failure> {
    let at = |key: &str| format!("{path}.{key}");
    let ids: Vec<String> = machine.elements.iter().map(|id| quote(id)).collect();
    let droop = match &machine.droop {
        Some(d) => format!(
            "{{\"no_load_hz\":{},\"hz_per_w\":{},\"v_per_var\":{}}}",
            num(d.no_load_hz, &at("droop.no_load_hz"))?,
            num(d.hz_per_w, &at("droop.hz_per_w"))?,
            num(d.v_per_var, &at("droop.v_per_var"))?,
        ),
        None => "null".into(),
    };
    Ok(format!(
        "{{\"id\":{},\"elements\":[{}],\"star\":{},\"set_line_v\":{},\"droop\":{droop},\"voltage_v\":{},\"current_a\":{},\"load\":{{{},\"reactive_var\":{}}},\"capability\":{{{}}}}}",
        quote(&share.id),
        ids.join(","),
        machine.star.as_deref().map_or("null".into(), quote),
        num(machine.generator.set_line_v, &at("set_line_v"))?,
        sequences(&share.voltage_v, &at("voltage_v"))?,
        sequences(&share.current_a, &at("current_a"))?,
        load_json(&share.load, &at("load"))?,
        num(share.reactive_var, &at("load.reactive_var"))?,
        load_json(&share.capability, &at("capability"))?,
    ))
}
