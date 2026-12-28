//! The `converted_w` of an `induction_motor` and the `shaft_loads` block of
//! `frankensim acnet` (FE fe-ld65).
//!
//! A motor states either its slip or the power it converts. With a power, the
//! verb first finds the slip together with the network
//! ([`fs_acnet::carry_shaft_loads`]); every other output is then of the network
//! at the solved slips, and the receipt adds `shaft_loads`.
//!
//! A load that a motor cannot carry is refused
//! (`acnet.shaft_load_not_carried`) with the most it converts.

use fs_acnet::{
    AcNetError, NetworkSpec, NonlinearControls, ShaftLoad, ShaftLoadCause, ShaftLoadControls,
    ShaftLoadReport,
};

use super::nonlinear::{self, count, number};
use super::prepare::Refusal;
use super::{Failure, bad, in_cx, num, object, quote, refused, solve_failure};
use crate::json_read::JsonValue as J;

/// The block, required exactly when some motor of `motors` states a power.
/// `solve` is the request's `nonlinear` controls; each of `beside` is
/// something present that it is refused with, its name and why.
pub(super) fn parse(
    root: &J,
    motors: Vec<ShaftLoad>,
    solve: Option<NonlinearControls>,
    beside: &[(bool, &str, &str)],
) -> Result<Option<ShaftLoadControls>, Failure> {
    let block = match (root.get("shaft_loads"), motors.is_empty()) {
        (None, true) => return Ok(None),
        (Some(block), false) => block,
        (None, false) => {
            return Err(bad(
                "an induction_motor with converted_w needs the shaft_loads block",
            ));
        }
        (Some(_), true) => {
            return Err(bad(
                "shaft_loads without an induction_motor that states converted_w",
            ));
        }
    };
    object(block, &["power_tol_w", "max_solves"], "shaft_loads")?;
    let controls = ShaftLoadControls {
        motors,
        power_tol_w: number(block, "power_tol_w", "shaft_loads")?,
        max_solves: count(block, "max_solves", "shaft_loads")?,
        solve,
    };
    if let Some((_, name, why)) = beside.iter().find(|(present, ..)| *present) {
        return Err(refused(
            "acnet.unsupported",
            format!("shaft_loads with {name}: {why}"),
        ));
    }
    Ok(Some(controls))
}

/// The declared network at its solved slips, and the receipt's `shaft_loads`
/// object followed by a comma.
pub(super) fn settle(
    spec: &NetworkSpec,
    controls: &ShaftLoadControls,
) -> Result<(NetworkSpec, String), Refusal> {
    let report =
        in_cx(|cx| fs_acnet::carry_shaft_loads(spec, controls, cx)).map_err(|e| Refusal {
            failure: solve_failure(&e, None),
            fields: refusal_fields(&e),
        })?;
    let fields = render(&report, controls)?;
    Ok((report.network, fields))
}

/// The typed fields of a refusal while the slips are solved, each preceded by
/// a comma.
pub(super) fn refusal_fields(e: &AcNetError) -> String {
    let AcNetError::ShaftLoadNotCarried { cause } = e else {
        return nonlinear::refusal_fields(e);
    };
    let fields = match cause {
        ShaftLoadCause::BeyondLargestPower {
            element,
            load_w,
            largest_w,
        } => {
            // A power with no finite value has no JSON number.
            let watts = |w: f64| num(w, "largest_w").unwrap_or_else(|_| "null".to_string());
            format!(
                "\"cause\":\"beyond_largest_power\",\"element\":{},\"load_w\":{},\"largest_w\":{}",
                quote(element),
                watts(*load_w),
                watts(*largest_w)
            )
        }
        ShaftLoadCause::SolveLimit(limit) => {
            format!("\"cause\":\"solve_limit\",\"max_solves\":{limit}")
        }
    };
    format!(",\"shaft_load_not_carried\":{{{fields}}}")
}

pub(super) fn render(
    report: &ShaftLoadReport,
    controls: &ShaftLoadControls,
) -> Result<String, Failure> {
    let motors = report
        .motors
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let path = format!("shaft_loads.motors[{i}]");
            Ok(format!(
                "{{\"element\":{},\"load_w\":{},\"slip\":{},\"converted_w\":{}}}",
                quote(&m.element),
                num(m.load_w, &format!("{path}.load_w"))?,
                num(m.slip, &format!("{path}.slip"))?,
                num(m.converted_w, &format!("{path}.converted_w"))?,
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(format!(
        "\"shaft_loads\":{{\"motors\":[{}],\"solves\":{},\"max_solves\":{},\"power_tol_w\":{},\"no_claim\":{}}},",
        motors.join(","),
        report.solves,
        controls.max_solves,
        num(controls.power_tol_w, "shaft_loads.power_tol_w")?,
        quote(report.no_claim),
    ))
}
