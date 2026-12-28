//! ZIP loads, current-limited sources and the nonlinear steady state of
//! `frankensim acnet` (FE beads B-W1-ACNET-04A slice 4 and B-W1-ACNET-13
//! slice 5).
//!
//! A `zip_load` element is fs-acnet's `ZipLoad`, and a
//! `current_limited_source` its `CurrentLimitedSource`. Every field is
//! required, `v_min_v` included, with no per-unit default (L-2, L-17). The
//! request's `nonlinear` block holds the five solver controls, all
//! required, and selects `fs_acnet::solve_nonlinear`: the fixed point with
//! Anderson acceleration, then Newton with an Armijo line search. Either
//! kind without the block is refused. The block with `faults` needs the
//! `fault_preparation` block (see [`super::prepare`]); with `thevenin` or a
//! `subtransient_source` it is refused as `acnet.unsupported`.
//!
//! The receipt's `nonlinear` object, and the typed fields of the
//! `acnet.non_convergence` and `acnet.constant_power_below_minimum_voltage`
//! diagnostics, appear only for a request with the block. A request without
//! it keeps the v1 receipt and diagnostics byte for byte, and one with ZIP
//! loads alone keeps its `no_claim`.

use super::{Failure, bad, complex_field, field, num, object, quote, refused, string};
use crate::json_read::JsonValue as J;
use fs_acnet::{
    AcNetError, BranchId, DynamicStability, Element, ElementKind, NetworkSpec, NonConvergenceCause,
    NonlinearControls, NonlinearReport, NonlinearStage,
};

/// The receipt's `no_claim` for a nonlinear steady state.
pub(super) const NO_CLAIM: &str = "Nonlinear single-frequency phasor steady state of the stated network with ZIP loads: an equilibrium that meets the stated tolerances (equilibrium_found). Its branch is undetermined (no continuation traced it) and its dynamic stability is not assessed. Small residuals show the iteration closed; they are not evidence that any load follows a ZIP law, that the impedances, topology or model match any installation, nor any code or listing finding.";

/// The receipt's `no_claim` for a nonlinear steady state whose network
/// holds a current-limited source.
const LIMITED_NO_CLAIM: &str = "Nonlinear single-frequency phasor steady state of the stated network with ZIP loads or current-limited sources: an equilibrium that meets the stated tolerances (equilibrium_found). Its branch is undetermined (no continuation traced it) and its dynamic stability is not assessed. A current-limited source is constant-PQ with proportional limiting: not an inverter response envelope, and never the current available to operate a protective device. Small residuals show the iteration closed; they are not evidence that any load follows a ZIP law, that any source follows its stated limit, that the impedances, topology or model match any installation, nor any code or listing finding.";

/// The `no_claim` of `spec`'s nonlinear steady state: [`NO_CLAIM`] unless
/// it holds a current-limited source.
pub(super) fn no_claim(spec: &NetworkSpec) -> &'static str {
    if spec
        .elements
        .iter()
        .any(|e| matches!(e.kind, ElementKind::CurrentLimitedSource { .. }))
    {
        LIMITED_NO_CLAIM
    } else {
        NO_CLAIM
    }
}

/// The `nonlinear` block's fields, every one required.
pub(super) const CONTROLS: [&str; 5] = [
    "voltage_tol_v",
    "power_tol_va",
    "fixed_point_max_iterations",
    "anderson_depth",
    "newton_max_iterations",
];

pub(super) fn number(value: &J, key: &str, path: &str) -> Result<f64, Failure> {
    field(value, key, path)?
        .as_f64()
        .ok_or_else(|| bad(format!("{path}.{key} must be a number")))
}

/// A count written as a JSON integer (no fraction or exponent).
pub(super) fn count(value: &J, key: &str, path: &str) -> Result<usize, Failure> {
    field(value, key, path)?
        .number_raw()
        .and_then(|raw| raw.parse().ok())
        .ok_or_else(|| bad(format!("{path}.{key} must be a non-negative integer")))
}

/// A ZIP share triple `[z, i, p]`.
fn shares(value: &J, key: &str, path: &str) -> Result<[f64; 3], Failure> {
    let wrong = || bad(format!("{path}.{key} must be [z, i, p], three numbers"));
    let items = field(value, key, path)?
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(wrong)?;
    let mut out = [0.0; 3];
    for (share, item) in out.iter_mut().zip(items) {
        *share = item.as_f64().ok_or_else(wrong)?;
    }
    Ok(out)
}

/// `elements[index]` of kind `zip_load`. Its values are checked by
/// fs-acnet (`acnet.bad_zip_load`).
pub(super) fn parse_zip_load(value: &J, index: usize) -> Result<Element, Failure> {
    let path = format!("elements[{index}]");
    object(
        value,
        &[
            "id", "kind", "a", "b", "v_ref_v", "s_ref_va", "zip_p", "zip_q", "v_min_v",
        ],
        &path,
    )?;
    Ok(Element {
        id: string(value, "id", &path)?,
        kind: ElementKind::ZipLoad {
            a: string(value, "a", &path)?,
            b: string(value, "b", &path)?,
            v_ref_v: number(value, "v_ref_v", &path)?,
            s_ref_va: complex_field(value, "s_ref_va", &path)?,
            zip_p: shares(value, "zip_p", &path)?,
            zip_q: shares(value, "zip_q", &path)?,
            v_min_v: number(value, "v_min_v", &path)?,
        },
    })
}

/// `elements[index]` of kind `current_limited_source`. Its values are
/// checked by fs-acnet (`acnet.bad_current_limited_source`).
pub(super) fn parse_current_limited_source(value: &J, index: usize) -> Result<Element, Failure> {
    let path = format!("elements[{index}]");
    object(
        value,
        &["id", "kind", "pos", "neg", "s_va", "i_limit_a"],
        &path,
    )?;
    Ok(Element {
        id: string(value, "id", &path)?,
        kind: ElementKind::CurrentLimitedSource {
            pos: string(value, "pos", &path)?,
            neg: string(value, "neg", &path)?,
            s_va: complex_field(value, "s_va", &path)?,
            i_limit_a: number(value, "i_limit_a", &path)?,
        },
    })
}

/// Why the `nonlinear` block cannot go with the study `name`.
fn unsupported_with_the_block(name: &str) -> String {
    match name {
        "faults" => "faults with the nonlinear block need the request's fault_preparation block (B-W1-ACNET-13): each ZIP load's and current-limited source's fault representation is declared there, never defaulted".into(),
        "subtransient_source" => "subtransient_source with the nonlinear block: its E'' is taken at no load, which a network with ZIP loads or current-limited sources does not have; a running motor is a zip_load declared in fault_preparation.motors".into(),
        _ => format!("{name} with the nonlinear block: this verb computes no Thevenin equivalent of a network with ZIP loads or current-limited sources"),
    }
}

/// The request's `nonlinear` block, `None` without it. A `zip_load` or
/// `current_limited_source` without the block is refused (exit 3), and the
/// block with any of the `studies` named is refused (exit 4), except
/// `faults` when the request is `prepared` (it has the `fault_preparation`
/// block). The controls' values are checked by fs-acnet
/// (`acnet.bad_nonlinear_controls`).
pub(super) fn parse_controls(
    root: &J,
    elements: &[Element],
    studies: &[&str],
    prepared: bool,
) -> Result<Option<NonlinearControls>, Failure> {
    let Some(block) = root.get("nonlinear") else {
        return match elements.iter().find(|e| e.kind.is_nonlinear()) {
            Some(e) => Err(bad(format!(
                "{} {:?} needs the request's nonlinear block {{{}}}; nothing is defaulted",
                if matches!(e.kind, ElementKind::ZipLoad { .. }) {
                    "zip_load"
                } else {
                    "current_limited_source"
                },
                e.id,
                CONTROLS.join(", ")
            ))),
            None => Ok(None),
        };
    };
    let path = "nonlinear";
    object(block, &CONTROLS, path)?;
    let controls = NonlinearControls {
        voltage_tol_v: number(block, "voltage_tol_v", path)?,
        power_tol_va: number(block, "power_tol_va", path)?,
        fixed_point_max_iterations: count(block, "fixed_point_max_iterations", path)?,
        anderson_depth: count(block, "anderson_depth", path)?,
        newton_max_iterations: count(block, "newton_max_iterations", path)?,
    };
    let reasons = studies
        .iter()
        .filter(|s| !(prepared && **s == "faults"))
        .map(|s| unsupported_with_the_block(s))
        .collect::<Vec<_>>();
    if !reasons.is_empty() {
        return Err(refused("acnet.unsupported", reasons.join("; ")));
    }
    Ok(Some(controls))
}

fn stage_name(stage: NonlinearStage) -> &'static str {
    match stage {
        NonlinearStage::FixedPoint => "fixed_point",
        NonlinearStage::Newton => "newton",
        NonlinearStage::Continuation => "continuation",
    }
}

/// The echo of the `nonlinear` block's controls, at `path`.
pub(super) fn controls_json(c: &NonlinearControls, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "{{\"voltage_tol_v\":{},\"power_tol_va\":{},\"fixed_point_max_iterations\":{},\"anderson_depth\":{},\"newton_max_iterations\":{}}}",
        num(c.voltage_tol_v, &format!("{path}.voltage_tol_v"))?,
        num(c.power_tol_va, &format!("{path}.power_tol_va"))?,
        c.fixed_point_max_iterations,
        c.anderson_depth,
        c.newton_max_iterations,
    ))
}

/// The `nonlinear` object of `r`, followed by a comma; `path` (the
/// object's own) leads each field path a refusal names.
pub(super) fn object_json(r: &NonlinearReport, path: &str) -> Result<String, Failure> {
    let branch = match r.branch_id {
        BranchId::Undetermined => "undetermined",
        BranchId::UpperVoltageContinuation => "upper_voltage_continuation",
    };
    let stability = match r.dynamic_stability {
        DynamicStability::NotAssessed => "not_assessed",
    };
    Ok(format!(
        "\"nonlinear\":{{\"stage\":{},\"fixed_point_iterations\":{},\"newton_iterations\":{},\"controls\":{},\"achieved_voltage_update_v\":{},\"achieved_power_mismatch_va\":{}{},\"equilibrium_found\":true,\"branch_id\":{},\"dynamic_stability\":{}}},",
        quote(stage_name(r.stage)),
        r.fixed_point_iterations,
        r.newton_iterations,
        controls_json(&r.controls, &format!("{path}.controls"))?,
        num(
            r.achieved_voltage_update_v,
            &format!("{path}.achieved_voltage_update_v")
        )?,
        num(
            r.achieved_power_mismatch_va,
            &format!("{path}.achieved_power_mismatch_va")
        )?,
        if r.restarted_from_linear_solve {
            ",\"restarted_from_linear_solve\":true"
        } else {
            ""
        },
        quote(branch),
        quote(stability),
    ))
}

/// The receipt's (empty) study arrays and `nonlinear` object, each
/// followed by a comma.
pub(super) fn render(r: &NonlinearReport) -> Result<String, Failure> {
    Ok(format!(
        "\"subtransient_sources\":[],\"thevenin\":[],\"faults\":[],{}",
        object_json(r, "nonlinear")?
    ))
}

/// The typed fields a nonlinear refusal adds to its JSON diagnostic, each
/// preceded by a comma; empty for every other refusal, and when a value
/// cannot be written as a JSON number (the message still carries it).
pub(super) fn refusal_fields(e: &AcNetError) -> String {
    let fields = match e {
        AcNetError::NonConvergence {
            stage,
            cause,
            fixed_point_iterations,
            newton_iterations,
            worst_node,
            mismatch,
        } => {
            let cause = match cause {
                NonConvergenceCause::IterationCap => "iteration_cap",
                NonConvergenceCause::LineSearchStall => "line_search_stall",
                NonConvergenceCause::SingularJacobian => "singular_jacobian",
                NonConvergenceCause::StepBelowMinimum => "step_below_minimum",
                NonConvergenceCause::UnresolvedBalance => "unresolved_balance",
            };
            num(*mismatch, "non_convergence.mismatch_va").map(|m| {
                format!(
                    ",\"non_convergence\":{{\"stage\":{},\"cause\":{},\"fixed_point_iterations\":{fixed_point_iterations},\"newton_iterations\":{newton_iterations},\"worst_node\":{},\"mismatch_va\":{m}}}",
                    quote(stage_name(*stage)),
                    quote(cause),
                    quote(worst_node),
                )
            })
        }
        AcNetError::ConstantPowerBelowMinimumVoltage {
            element,
            voltage_v,
            v_min_v,
        } => num(*voltage_v, "voltage_v").and_then(|v| {
            num(*v_min_v, "v_min_v").map(|m| {
                format!(
                    ",\"constant_power_below_minimum_voltage\":{{\"element\":{},\"voltage_v\":{v},\"v_min_v\":{m}}}",
                    quote(element)
                )
            })
        }),
        _ => return String::new(),
    };
    fields.unwrap_or_default()
}
