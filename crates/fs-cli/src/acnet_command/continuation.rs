//! The `continuation` block of `frankensim acnet` (FE bead B-W1-ACNET-04B
//! slice 3): the load family traced from no load by
//! `fs_acnet::trace_load_family`.
//!
//! The block holds the trace's five controls, every one required, with no
//! default. It is valid only beside the `nonlinear` block, whose tolerances
//! and `newton_max_iterations` the corrector uses (its fixed-point fields
//! are checked and otherwise unused); without that block the request is
//! refused (`acnet.input`). With the block the verb traces the family and
//! never calls `solve_nonlinear`: there is no fallback.
//!
//! The trace has two outcomes, both exit 0:
//! - `reached`: the stated network on the upper-voltage branch. The receipt
//!   is the nonlinear receipt (stage `continuation`, `branch_id`
//!   `upper_voltage_continuation`) plus a `continuation` object.
//! - `fold_indicated`: the family's nose before the stated level, a
//!   computed finding and not a refusal. The receipt has no steady state at
//!   its top level (no `node_voltages`, `elements` or `nonlinear`). The
//!   nose member's results are under `continuation.nose_network`, which is
//!   not the stated network, so a reader branches on
//!   `continuation.outcome`.
//!
//! A trace that fails without a fold is `acnet.non_convergence` with stage
//! `continuation` (exit 4), and a node group that only ZIP loads connect is
//! `acnet.unsupported`.

use super::nonlinear::{CONTROLS as NONLINEAR_CONTROLS, controls_json, count, number};
use super::{Failure, bad, num, object, quote};
use crate::json_read::JsonValue as J;
use fs_acnet::{
    ContinuationControls, ContinuationReport, DynamicStability, FoldIndicated, LoadFamily,
    NonlinearControls, TraceStats,
};

/// The receipt's `no_claim` for the stated network the trace reached.
pub(super) const REACHED_NO_CLAIM: &str = "Nonlinear single-frequency phasor steady state of the stated network with ZIP loads, reached by tracing its load family from no load (pseudo-arclength continuation): an equilibrium that meets the stated tolerances (equilibrium_found), on the branch the trace followed (upper_voltage_continuation). Its dynamic stability is not assessed. Small residuals show the iteration closed; they are not evidence that any load follows a ZIP law, that the impedances, topology or model match any installation, nor any code or listing finding.";

/// The receipt's `no_claim` for a fold.
pub(super) const FOLD_NO_CLAIM: &str = "Static trace of the load family of the stated network, every ZIP load scaled from no load: the trace indicates the family's nose (fold_indicated) at the reported load factor, below the stated level, and reports no steady state of the stated network. nose_network is the family member at the nose, not the stated network. It claims neither a dynamic collapse nor that no other admissible operating state serves the stated load; dynamic stability is not assessed. Small residuals show the iteration closed; they are not evidence that any load follows a ZIP law, that the impedances, topology or model match any installation, nor any code or listing finding.";

/// The `continuation` block's fields, every one required.
const CONTROLS: [&str; 5] = [
    "initial_step",
    "min_step",
    "max_step",
    "max_steps",
    "nose_load_factor_tol",
];

/// The request's `continuation` block, `None` without it. `nonlinear`
/// says whether the request has the `nonlinear` block, which this block
/// needs (exit 3 without it). The values are checked by fs-acnet
/// (`acnet.bad_nonlinear_controls`).
pub(super) fn parse(root: &J, nonlinear: bool) -> Result<Option<ContinuationControls>, Failure> {
    let Some(block) = root.get("continuation") else {
        return Ok(None);
    };
    if !nonlinear {
        return Err(bad(format!(
            "the continuation block needs the request's nonlinear block {{{}}}, whose tolerances and newton_max_iterations its corrector uses; nothing is defaulted",
            NONLINEAR_CONTROLS.join(", ")
        )));
    }
    let path = "continuation";
    object(block, &CONTROLS, path)?;
    Ok(Some(ContinuationControls {
        initial_step: number(block, "initial_step", path)?,
        min_step: number(block, "min_step", path)?,
        max_step: number(block, "max_step", path)?,
        max_steps: count(block, "max_steps", path)?,
        nose_load_factor_tol: number(block, "nose_load_factor_tol", path)?,
    }))
}

/// Element ids as a JSON array's items.
fn names(ids: &[String]) -> String {
    ids.iter().map(|id| quote(id)).collect::<Vec<_>>().join(",")
}

/// `{label, scaled_zip_loads, held_current_sources}`.
fn family_json(f: &LoadFamily) -> String {
    format!(
        "{{\"label\":{},\"scaled_zip_loads\":[{}],\"held_current_sources\":[{}]}}",
        quote(&f.label()),
        names(&f.scaled_zip_loads),
        names(&f.held_current_sources)
    )
}

/// `{accepted_steps, rejected_steps, corrector_iterations, bisections,
/// v_scale_v}`.
fn trace_json(t: &TraceStats) -> Result<String, Failure> {
    Ok(format!(
        "{{\"accepted_steps\":{},\"rejected_steps\":{},\"corrector_iterations\":{},\"bisections\":{},\"v_scale_v\":{}}}",
        t.accepted_steps,
        t.rejected_steps,
        t.corrector_iterations,
        t.bisections,
        num(t.v_scale_v, "continuation.trace.v_scale_v")?
    ))
}

/// The echo of the `continuation` block.
pub(super) fn controls_echo(c: &ContinuationControls) -> Result<String, Failure> {
    Ok(format!(
        "{{\"initial_step\":{},\"min_step\":{},\"max_step\":{},\"max_steps\":{},\"nose_load_factor_tol\":{}}}",
        num(c.initial_step, "continuation.controls.initial_step")?,
        num(c.min_step, "continuation.controls.min_step")?,
        num(c.max_step, "continuation.controls.max_step")?,
        c.max_steps,
        num(
            c.nose_load_factor_tol,
            "continuation.controls.nose_load_factor_tol"
        )?,
    ))
}

/// The `continuation` object of a reached steady state, followed by a
/// comma.
pub(super) fn render_reached(
    r: &ContinuationReport,
    c: &ContinuationControls,
) -> Result<String, Failure> {
    Ok(format!(
        "\"continuation\":{{\"outcome\":\"reached\",\"family\":{},\"trace\":{},\"controls\":{}}},",
        family_json(&r.family),
        trace_json(&r.trace)?,
        controls_echo(c)?
    ))
}

/// The `continuation` object of a fold, followed by a comma.
/// `nose_network` is the nose member's solve fields, without braces.
pub(super) fn render_fold(
    f: &FoldIndicated,
    nonlinear: &NonlinearControls,
    c: &ContinuationControls,
    nose_network: &str,
) -> Result<String, Failure> {
    let stability = match f.dynamic_stability {
        DynamicStability::NotAssessed => "not_assessed",
    };
    Ok(format!(
        "\"continuation\":{{\"outcome\":\"fold_indicated\",\"nose_load_factor\":{},\"nose_voltage_v\":{},\"critical_node\":{},\"achieved_voltage_update_v\":{},\"achieved_power_mismatch_va\":{},\"dynamic_stability\":{},\"family\":{},\"trace\":{},\"controls\":{},\"nonlinear_controls\":{},\"nose_network\":{{{nose_network}}}}},",
        num(f.nose_load_factor, "continuation.nose_load_factor")?,
        num(f.nose_voltage_v, "continuation.nose_voltage_v")?,
        quote(&f.critical_node),
        num(
            f.achieved_voltage_update_v,
            "continuation.achieved_voltage_update_v"
        )?,
        num(
            f.achieved_power_mismatch_va,
            "continuation.achieved_power_mismatch_va"
        )?,
        quote(stability),
        family_json(&f.family),
        trace_json(&f.trace)?,
        controls_echo(c)?,
        controls_json(nonlinear, "continuation.nonlinear_controls")?,
    ))
}
