//! The `motor_start` block of `frankensim acnet` (FE bead B-W2-GEN.3): the
//! motors it names start on the request's `regulated_generator`.
//!
//! The verb holds the voltage without those motors, and then puts the EMF of
//! that state behind the datasheet's reactance with the motors at standstill
//! ([`fs_acnet::start_motors`]). Every other output is then of the network
//! during the start, and the receipt adds `motor_start` with the dip at each
//! motor and at the elements the block names.

use fs_acnet::{
    AcNetError, MotorStartReport, MotorStartStudy, NetworkSpec, StartReactance, VoltageHoldControls,
};
use fs_phs::wound_field::WoundFieldMachine;

use super::generator::{self, Machine, load_json, sequences};
use super::prepare::{Refusal, one_of};
use super::{
    Failure, complex, generator_fault, in_cx, num, object, opt, quote, shaft, solve_failure,
    strings,
};
use crate::json_read::JsonValue as J;

/// The block, read.
pub(super) struct MotorStart {
    machine: WoundFieldMachine,
    study: MotorStartStudy,
}

/// The block; `hold` is how the voltage is held before the start.
pub(super) fn parse(block: &J, hold: VoltageHoldControls) -> Result<MotorStart, Failure> {
    let path = "motor_start";
    object(
        block,
        &["datasheet", "starting", "elements", "reactance"],
        path,
    )?;
    let kinds = [StartReactance::Transient, StartReactance::Subtransient];
    Ok(MotorStart {
        machine: generator_fault::datasheet(block, path)?,
        study: MotorStartStudy {
            starting: strings(block, "starting", path)?,
            watched: strings(block, "elements", path)?,
            reactance: one_of(block, "reactance", path, &kinds.map(|k| (k.name(), k)))?,
            hold,
        },
    })
}

/// The declared network during the start, and the receipt's `motor_start`
/// object, any `shaft_loads` object after it, each followed by a comma.
pub(super) fn settle(
    spec: &NetworkSpec,
    machine: &Machine,
    start: &MotorStart,
) -> Result<(NetworkSpec, String), Refusal> {
    let report = in_cx(|cx| {
        fs_acnet::start_motors(spec, &machine.generator, &start.machine, &start.study, cx)
    })
    .map_err(|e| Refusal {
        failure: solve_failure(&e, None),
        fields: refusal_fields(&e),
    })?;
    let mut fields = render(&report, machine, start)?;
    if let (Some(report), Some(controls)) =
        (&report.before.shaft_loads, &start.study.hold.shaft_loads)
    {
        fields += &shaft::render(report, controls)?;
    }
    Ok((report.network, fields))
}

/// The typed fields of a refusal, each preceded by a comma.
fn refusal_fields(e: &AcNetError) -> String {
    match e {
        AcNetError::StepBeyondDipCurve { element, step_va } => format!(
            ",\"step_beyond_dip_curve\":{{\"element\":{},\"step_va\":{}}}",
            quote(element),
            num(*step_va, "step_va").unwrap_or_else(|_| "null".to_string())
        ),
        _ => generator::refusal_fields(e),
    }
}

fn render(r: &MotorStartReport, machine: &Machine, start: &MotorStart) -> Result<String, Failure> {
    let at = |key: &str| format!("motor_start.{key}");
    let list = |ids: &[String]| ids.iter().map(|id| quote(id)).collect::<Vec<_>>().join(",");
    let dips = r
        .dips
        .iter()
        .map(|d| {
            let at = |key: &str| at(&format!("dips.{}.{key}", d.element));
            Ok(format!(
                "{{\"element\":{},\"before_v\":{},\"during_v\":{},\"dip\":{}}}",
                quote(&d.element),
                num(d.before_v, &at("before_v"))?,
                num(d.during_v, &at("during_v"))?,
                num(d.dip, &at("dip"))?,
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let before = &r.before;
    Ok(format!(
        "\"motor_start\":{{\"generator\":{},\"elements\":[{}],\"star\":{},\"starting\":[{}],\"before\":{{\"voltage_v\":{},\"current_a\":{},\"load\":{{{},\"reactive_var\":{}}},\"capability\":{{{}}}}},\"reactance\":\"{}\",\"reactance_ohm\":{},\"emf_v\":{},\"step_va\":{},\"emf_dip\":{},\"curve_dip\":{},\"governs\":\"{}\",\"voltage_v\":{},\"current_a\":{},\"dips\":[{}],\"solves\":{},\"max_solves\":{},\"voltage_tol_v\":{},\"no_claim\":{}}},",
        quote(&machine.generator.id),
        list(&machine.elements),
        machine.star.as_deref().map_or("null".into(), quote),
        list(&start.study.starting),
        sequences(&before.voltage_v, &at("before.voltage_v"))?,
        sequences(&before.current_a, &at("before.current_a"))?,
        load_json(&before.load, &at("before.load"))?,
        num(before.reactive_var, &at("before.load.reactive_var"))?,
        load_json(&before.capability, &at("before.capability"))?,
        start.study.reactance.name(),
        num(r.reactance_ohm, &at("reactance_ohm"))?,
        complex(r.emf_v, &at("emf_v"))?,
        complex(r.step_va, &at("step_va"))?,
        num(r.emf_dip, &at("emf_dip"))?,
        opt(r.curve_dip, &at("curve_dip"))?,
        r.basis.name(),
        sequences(&r.voltage_v, &at("voltage_v"))?,
        sequences(&r.current_a, &at("current_a"))?,
        dips.join(","),
        r.solves,
        start.study.hold.max_solves,
        num(start.study.hold.voltage_tol_v, &at("voltage_tol_v"))?,
        quote(r.no_claim),
    ))
}
