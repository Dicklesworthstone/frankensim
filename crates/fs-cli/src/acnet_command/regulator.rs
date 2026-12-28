//! The `step_regulator` element and the `regulation` block of `frankensim
//! acnet` (FE bead B-W1-ACNET-10).
//!
//! A `step_regulator` is linear at its stated `tap`. The `regulation` block
//! gives some of them a control, and the verb then settles their taps before
//! anything else: every other block of the request, faults included, is of
//! the declared network at the settled taps. The receipt adds `regulation`
//! with each tap, whether it is a limit, and the voltage it holds.
//!
//! Taps that do not settle are refused (`acnet.regulator_non_convergence`)
//! with the regulators and the taps they move between.

use std::fmt::Write as _;

use fs_acnet::{
    AcNetError, Element, ElementKind, NetworkSpec, NonlinearControls, RegulationControls,
    RegulationReport, RegulatorCause, RegulatorControl, StepRegulator, TapPosition,
};

use super::nonlinear::{self, count, number};
use super::prepare::Refusal;
use super::{
    Failure, bad, complex_field, field, in_cx, num, object, quote, refused, solve_failure, string,
};
use crate::json_read::JsonValue as J;

/// A tap written as a JSON integer (no fraction or exponent).
fn tap(value: &J, key: &str, path: &str) -> Result<i32, Failure> {
    field(value, key, path)?
        .number_raw()
        .and_then(|raw| raw.parse().ok())
        .ok_or_else(|| bad(format!("{path}.{key} must be an integer")))
}

/// `elements[index]` of kind `step_regulator`. Its values are checked by
/// fs-acnet (`acnet.bad_step_regulator`).
pub(super) fn parse_element(value: &J, index: usize) -> Result<Element, Failure> {
    let path = format!("elements[{index}]");
    let keys = [
        "id",
        "kind",
        "source",
        "load",
        "common",
        "ratio_per_step",
        "tap",
        "z_ohm",
    ];
    object(value, &keys, &path)?;
    Ok(Element {
        id: string(value, "id", &path)?,
        kind: ElementKind::StepRegulator(StepRegulator {
            source: string(value, "source", &path)?,
            load: string(value, "load", &path)?,
            common: string(value, "common", &path)?,
            ratio_per_step: number(value, "ratio_per_step", &path)?,
            tap: tap(value, "tap", &path)?,
            z_ohm: complex_field(value, "z_ohm", &path)?,
        }),
    })
}

/// A regulator's control; `more` names the keys the caller reads itself.
pub(super) fn control(value: &J, path: &str, more: &[&str]) -> Result<RegulatorControl, Failure> {
    let mut keys = vec![
        "element",
        "tap_min",
        "tap_max",
        "setpoint_v",
        "bandwidth_v",
        "line_drop_ohm",
    ];
    keys.extend(more);
    object(value, &keys, path)?;
    Ok(RegulatorControl {
        element: string(value, "element", path)?,
        tap_min: tap(value, "tap_min", path)?,
        tap_max: tap(value, "tap_max", path)?,
        setpoint_v: number(value, "setpoint_v", path)?,
        bandwidth_v: number(value, "bandwidth_v", path)?,
        line_drop_ohm: complex_field(value, "line_drop_ohm", path)?,
    })
}

/// The block, if the request has it. `solve` is the request's `nonlinear`
/// controls; each of `beside` is something present that it is refused with,
/// and why.
pub(super) fn parse(
    root: &J,
    solve: Option<NonlinearControls>,
    beside: &[(bool, &str)],
) -> Result<Option<RegulationControls>, Failure> {
    let Some(block) = root.get("regulation") else {
        return Ok(None);
    };
    object(block, &["regulators", "max_tap_changes"], "regulation")?;
    let regulators = field(block, "regulators", "regulation")?
        .as_array()
        .ok_or_else(|| bad("regulation.regulators must be an array"))?
        .iter()
        .enumerate()
        .map(|(i, r)| control(r, &format!("regulation.regulators[{i}]"), &[]))
        .collect::<Result<Vec<_>, Failure>>()?;
    if regulators.is_empty() {
        return Err(bad("regulation.regulators must name a step_regulator"));
    }
    let max_tap_changes = count(block, "max_tap_changes", "regulation")?;
    if let Some((_, why)) = beside.iter().find(|(present, _)| *present) {
        return Err(refused(
            "acnet.unsupported",
            format!("regulation with {why}"),
        ));
    }
    Ok(Some(RegulationControls {
        regulators,
        max_tap_changes,
        solve,
    }))
}

/// The declared network at its settled taps, and the receipt's `regulation`
/// object followed by a comma.
pub(super) fn settle(
    spec: &NetworkSpec,
    controls: &RegulationControls,
) -> Result<(NetworkSpec, String), Refusal> {
    let report =
        in_cx(|cx| fs_acnet::settle_regulators(spec, controls, cx)).map_err(|e| Refusal {
            failure: solve_failure(&e, None),
            fields: refusal_fields(&e),
        })?;
    let fields = render(&report, controls)?;
    Ok((report.network, fields))
}

/// The typed fields of a refusal while the taps settle, each preceded by a
/// comma.
fn refusal_fields(e: &AcNetError) -> String {
    let AcNetError::RegulatorNonConvergence { cause } = e else {
        return nonlinear::refusal_fields(e);
    };
    match cause {
        RegulatorCause::Hunting(ranges) => {
            let ranges: Vec<String> = ranges
                .iter()
                .map(|r| {
                    format!(
                        "{{\"element\":{},\"low\":{},\"high\":{}}}",
                        quote(&r.element),
                        r.low,
                        r.high
                    )
                })
                .collect();
            format!(
                ",\"regulator_non_convergence\":{{\"cause\":\"hunting\",\"taps\":[{}]}}",
                ranges.join(",")
            )
        }
        RegulatorCause::TapChangeLimit(limit) => format!(
            ",\"regulator_non_convergence\":{{\"cause\":\"tap_change_limit\",\"max_tap_changes\":{limit}}}"
        ),
    }
}

fn render(report: &RegulationReport, controls: &RegulationControls) -> Result<String, Failure> {
    let mut regulators = String::new();
    for (i, r) in report.regulators.iter().enumerate() {
        let path = format!("regulation.regulators[{i}]");
        let limit = match r.position {
            TapPosition::Within => "null",
            TapPosition::AtMinimum => "\"tap_min\"",
            TapPosition::AtMaximum => "\"tap_max\"",
        };
        let _ = write!(
            regulators,
            "{}{{\"element\":{},\"tap_start\":{},\"tap\":{},\"ratio\":{},\"at_limit\":{limit},\"relay_v\":{},\"regulated_v\":{},\"in_band\":{}}}",
            if i == 0 { "" } else { "," },
            quote(&r.element),
            r.tap_start,
            r.tap,
            num(r.ratio, &format!("{path}.ratio"))?,
            num(r.relay_v, &format!("{path}.relay_v"))?,
            num(r.regulated_v, &format!("{path}.regulated_v"))?,
            r.in_band,
        );
    }
    Ok(format!(
        "\"regulation\":{{\"regulators\":[{regulators}],\"tap_changes\":{},\"max_tap_changes\":{},\"no_claim\":{}}},",
        report.tap_changes,
        controls.max_tap_changes,
        quote(report.no_claim),
    ))
}
