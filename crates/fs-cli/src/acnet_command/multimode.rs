//! The `peak_multimode` block of `frankensim acnet` (FE bead B-W1-ACNET-14):
//! fs-acnet's `peak_multimode` of each of the request's faults, on the
//! network that fault was solved on (the prepared one when the request has a
//! fault_preparation). The three limits are the request's; nothing is
//! defaulted.
//!
//! A network outside the domain is an exit-0 `not_computed` value naming the
//! element. The receipt array is written only when the request has the block,
//! so a request without it keeps its bytes.

use fs_acnet::{
    CurrentPeak, ElementPeaks, MultimodeCause, MultimodeControls, MultimodeOutOfRange,
    MultimodeOutcome, MultimodePeak, NetworkSpec, PEAK_MULTIMODE_DOMAIN, PeakCurrent,
    peak_multimode,
};
use fs_exec::Cx;

use super::nonlinear::count;
use super::study::FaultStudy;
use super::{Failure, bad, field, num, object, opt, quote, solve_failure};
use crate::json_read::JsonValue as J;

const PATH: &str = "peak_multimode";

/// The request's `peak_multimode` block; `None` where it has none.
pub(super) fn parse(root: &J) -> Result<Option<MultimodeControls>, Failure> {
    let Some(v) = root.get(PATH) else {
        return Ok(None);
    };
    object(v, &["max_states", "max_evaluations", "relative_gap"], PATH)?;
    let relative_gap = field(v, "relative_gap", PATH)?
        .as_f64()
        .ok_or_else(|| bad(format!("{PATH}.relative_gap must be a number")))?;
    if root
        .get("faults")
        .and_then(J::as_array)
        .is_none_or(<[_]>::is_empty)
    {
        return Err(bad(format!(
            "{PATH} is the peak of each of the request's faults, and the request has none"
        )));
    }
    Ok(Some(MultimodeControls {
        max_states: count(v, "max_states", PATH)?,
        max_evaluations: count(v, "max_evaluations", PATH)?,
        relative_gap,
    }))
}

fn cause_name(cause: MultimodeCause) -> &'static str {
    match cause {
        MultimodeCause::NonlinearLoad => "nonlinear_load",
        MultimodeCause::CurrentLimitedSource => "current_limited_source",
        MultimodeCause::InductionMotor => "induction_motor",
        MultimodeCause::CurrentSource => "current_source",
        MultimodeCause::ShuntAdmittance => "shunt_admittance",
        MultimodeCause::CapacitiveReactance => "capacitive_reactance",
        MultimodeCause::NegativeResistance => "negative_resistance",
        MultimodeCause::NotReciprocal => "not_reciprocal",
        MultimodeCause::NotPassive => "not_passive",
        MultimodeCause::StateCount { .. } => "state_count",
    }
}

fn out_of_range_json(o: &MultimodeOutOfRange) -> String {
    let element = o.element.as_deref().map_or_else(|| "null".into(), quote);
    let cause = cause_name(o.cause);
    match o.cause {
        MultimodeCause::StateCount { states, limit } => format!(
            "\"not_computed\":\"unavailable\",\"cause\":\"{cause}\",\"element\":{element},\"states\":{states},\"limit\":{limit}"
        ),
        _ => format!(
            "\"not_computed\":\"method_out_of_range\",\"cause\":\"{cause}\",\"element\":{element}"
        ),
    }
}

fn peak_json(p: &CurrentPeak, path: &str) -> Result<String, Failure> {
    let of = |v: f64, key: &str| num(v, &format!("{path}.{key}"));
    Ok(format!(
        "{{\"sym_rms_a\":{},\"prefault_rms_a\":{},\"peak_a\":{},\"peak_bound_a\":{},\"factor\":{},\"time_s\":{},\"closing_angle_deg\":{},\"numerical\":{},\"evaluations\":{}}}",
        of(p.sym_rms_a, "sym_rms_a")?,
        of(p.prefault_rms_a, "prefault_rms_a")?,
        of(p.peak_a, "peak_a")?,
        of(p.peak_bound_a, "peak_bound_a")?,
        opt(p.factor, &format!("{path}.factor"))?,
        of(p.time_s, "time_s")?,
        of(p.closing_angle_rad.to_degrees(), "closing_angle_deg")?,
        match p.numerical_relative() {
            Some(v) => format!(
                "{{\"state\":\"relative_estimate\",\"value\":{}}}",
                of(v, "numerical.value")?
            ),
            None => "{\"state\":\"not_applicable\"}".into(),
        },
        p.evaluations,
    ))
}

fn current_json(c: &PeakCurrent, path: &str) -> Result<String, Failure> {
    match c {
        PeakCurrent::Computed(p) => peak_json(p, path),
        PeakCurrent::Indeterminate(reason) => Ok(format!(
            "{{\"indeterminate\":{}}}",
            quote(super::indeterminate_code(*reason))
        )),
    }
}

fn peaks_json(items: &[ElementPeaks], path: &str) -> Result<String, Failure> {
    let mut out = Vec::with_capacity(items.len());
    for (i, e) in items.iter().enumerate() {
        let currents = e
            .currents
            .iter()
            .enumerate()
            .map(|(t, c)| current_json(c, &format!("{path}[{i}].currents_into_terminals[{t}]")))
            .collect::<Result<Vec<_>, _>>()?;
        out.push(format!(
            "{{\"id\":{},\"currents_into_terminals\":[{}]}}",
            quote(&e.id),
            currents.join(",")
        ));
    }
    Ok(format!("[{}]", out.join(",")))
}

fn computed_json(p: &MultimodePeak, path: &str) -> Result<String, Failure> {
    let terminals = p
        .terminals
        .iter()
        .enumerate()
        .map(|(i, t)| {
            Ok(format!(
                "{{\"node\":{},\"current_into_fault\":{}}}",
                quote(&t.node),
                current_json(
                    &t.current_into_fault,
                    &format!("{path}.terminals[{i}].current_into_fault")
                )?
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(format!(
        "\"method\":{},\"states\":{},\"slowest_decay_per_s\":{},\"steady_residual_relative\":{},\"terminals\":[{}],\"branches\":{},\"elements\":{}",
        quote(p.method),
        p.states,
        opt(
            p.slowest_decay_per_s,
            &format!("{path}.slowest_decay_per_s")
        )?,
        num(
            p.steady_residual_relative,
            &format!("{path}.steady_residual_relative")
        )?,
        terminals.join(","),
        peaks_json(&p.branches, &format!("{path}.branches"))?,
        peaks_json(&p.elements, &format!("{path}.elements"))?,
    ))
}

/// The receipt's `peak_multimode` array followed by a comma, one entry per
/// fault in request order, or nothing when the request has no such block.
/// `spec` is the network the faults were solved on.
pub(super) fn fields(
    controls: Option<&MultimodeControls>,
    spec: &NetworkSpec,
    faults: &[FaultStudy],
    cx: &Cx<'_>,
) -> Result<String, Failure> {
    let Some(controls) = controls else {
        return Ok(String::new());
    };
    let mut entries = Vec::with_capacity(faults.len());
    for (i, f) in faults.iter().enumerate() {
        let path = format!("{PATH}[{i}]");
        let outcome = peak_multimode(spec, &f.branches, controls, cx)
            .map_err(|e| solve_failure(&e, Some(&format!("{path} {:?}", f.id))))?;
        let body = match &outcome {
            MultimodeOutcome::Computed(p) => computed_json(p, &path)?,
            MultimodeOutcome::OutOfRange(o) => out_of_range_json(o),
        };
        entries.push(format!(
            "{{\"fault\":{},{body},\"domain\":{}}}",
            quote(&f.id),
            quote(PEAK_MULTIMODE_DOMAIN)
        ));
    }
    Ok(format!(
        "\"peak_multimode\":{{\"controls\":{{\"max_states\":{},\"max_evaluations\":{},\"relative_gap\":{}}},\"faults\":[{}]}},",
        controls.max_states,
        controls.max_evaluations,
        num(controls.relative_gap, "peak_multimode.relative_gap")?,
        entries.join(",")
    ))
}
