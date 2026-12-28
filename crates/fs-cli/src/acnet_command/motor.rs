//! The `induction_motor` element of `frankensim acnet` (FE bead
//! B-W1-ACNET-04C): fs-acnet's sequence-correct three-phase motor at a
//! stated slip, or at the slip that converts a stated power (`shaft.rs`).
//!
//! A receipt whose network holds one adds `motors`, in request order: each
//! motor's two sequence impedances and currents, the rotor loss each
//! sequence causes, and the power converted to mechanical form. Every
//! number is fs-acnet's ([`fs_acnet::InductionMotor::operation`]).

use fs_acnet::{Element, ElementKind, InductionMotor, NetworkReport, NetworkSpec, ShaftLoad};

use super::nonlinear::number;
use super::{
    Failure, bad, complex, complex_field, num, object, quote, solve_failure, string, strings,
};
use crate::json_read::JsonValue as J;

/// `elements[index]` of kind `induction_motor`. Its values are checked by
/// fs-acnet (`acnet.bad_induction_motor`). A motor that states `converted_w`
/// adds it to `loads`; its slip is then a placeholder until it is solved.
pub(super) fn parse(
    value: &J,
    index: usize,
    loads: &mut Vec<ShaftLoad>,
) -> Result<Element, Failure> {
    let path = format!("elements[{index}]");
    let keys = [
        "id",
        "kind",
        "lines",
        "stator_ohm",
        "magnetizing_ohm",
        "rotor_ohm",
        "slip",
        "converted_w",
    ];
    object(value, &keys, &path)?;
    let lines = <[String; 3]>::try_from(strings(value, "lines", &path)?)
        .map_err(|_| bad(format!("{path}.lines must be an array of 3 node names")))?;
    let id = string(value, "id", &path)?;
    let slip = match (value.get("slip"), value.get("converted_w")) {
        (Some(_), None) => number(value, "slip", &path)?,
        (None, Some(_)) => {
            loads.push(ShaftLoad {
                element: id.clone(),
                converted_w: number(value, "converted_w", &path)?,
            });
            1.0
        }
        _ => {
            return Err(bad(format!(
                "{path} must state one of slip and converted_w"
            )));
        }
    };
    Ok(Element {
        id,
        kind: ElementKind::InductionMotor(InductionMotor {
            lines,
            stator_ohm: complex_field(value, "stator_ohm", &path)?,
            magnetizing_ohm: complex_field(value, "magnetizing_ohm", &path)?,
            rotor_ohm: complex_field(value, "rotor_ohm", &path)?,
            slip,
        }),
    })
}

/// The receipt's `motors` array, followed by a comma; empty when `spec`
/// holds no induction motor. `prefix` leads each field path a refusal names.
pub(super) fn render(
    spec: &NetworkSpec,
    report: &NetworkReport,
    prefix: &str,
) -> Result<String, Failure> {
    let motors = spec.elements.iter().filter_map(|e| match &e.kind {
        ElementKind::InductionMotor(m) => Some((e.id.as_str(), m)),
        _ => None,
    });
    let motors = motors
        .enumerate()
        .map(|(k, (id, m))| {
            let path = format!("{prefix}motors[{k}]");
            let o = m
                .operation(id, report)
                .map_err(|e| solve_failure(&e, Some(&path)))?;
            let at = |key: &str| format!("{path}.{key}");
            Ok(format!(
                "{{\"id\":{},\"slip\":{},\"z_positive_ohm\":{},\"z_negative_ohm\":{},\"i_positive_a\":{},\"i_negative_a\":{},\"rotor_loss_positive_w\":{},\"rotor_loss_negative_w\":{},\"converted_w\":{}}}",
                quote(id),
                num(m.slip, &at("slip"))?,
                complex(o.z_positive_ohm, &at("z_positive_ohm"))?,
                complex(o.z_negative_ohm, &at("z_negative_ohm"))?,
                complex(o.currents.positive, &at("i_positive_a"))?,
                complex(o.currents.negative, &at("i_negative_a"))?,
                num(o.rotor_loss_positive_w, &at("rotor_loss_positive_w"))?,
                num(o.rotor_loss_negative_w, &at("rotor_loss_negative_w"))?,
                num(o.converted_w, &at("converted_w"))?,
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(if motors.is_empty() {
        String::new()
    } else {
        format!("\"motors\":[{}],", motors.join(","))
    })
}
