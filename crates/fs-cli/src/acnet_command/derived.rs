//! Derived outputs of `frankensim acnet` (FE bead B-W1-ACNET-06 slice 4).
//!
//! - `xr [{id, at [p] | [p, q]}]`: X/R at a driving point both ways and
//!   `peak_equivalent_xr` (fs-acnet's `peak_equivalent_xr`, which carries
//!   `x_over_r`'s result). Each entry factors the stated network again, and
//!   the separate-R/X reduction factors its two reduced networks, so the
//!   one-factor rule of the studies in `study.rs` does not cover it. A ratio
//!   or a factor that does not exist is an exit-0 `not_computed` value. An
//!   fs-acnet refusal names the entry (`xr[i] "id": ...`) and refuses the
//!   run. With the nonlinear block, `xr` is refused: X/R is of the linear
//!   network, and fs-acnet refuses a ZIP load there.
//! - `unbalance [{id, lines [a, b, c], rotation abc | acb}]`: the voltage
//!   unbalance of three line voltages from their line-to-line set, by the
//!   maximum-deviation and negative-sequence definitions together, with the
//!   line-to-line set's sequence components. It reads the receipt's
//!   top-level steady state: linear, nonlinear, or continuation reached. A
//!   fold has none, so each entry is `not_computed` `no_steady_state`,
//!   never read from the nose network.
//!
//! Each block's receipt array is written only when the request has the
//! block, so a request without either keeps its bytes.

use fs_acnet::{
    COMPLEX_THEVENIN_DOMAIN, ComplexXrUndefined, DrivingPoint, EstimateReason, MultimodeControls,
    NetworkReport, NetworkSpec, PEAK_EQUIVALENT_XR_DOMAIN, PeakEquivalentXr, PeakFactor,
    PeakFactorUndefined, PeakLabel, Rotation, SEPARATE_RX_DOMAIN, SequenceError, SplitCause,
    SplitCulprit, SplitPart, voltage_unbalance,
};
use fs_exec::Cx;
use fs_math::c64::C64;

use super::states::Search;
use super::study::unique;
use super::{
    Failure, bad, complex, complex_array, error_code, field, num, object, opt, quote,
    solve_failure, string, strings,
};
use crate::json_read::JsonValue as J;

/// What the unbalance figures are.
const UNBALANCE_DEFINITIONS: &str = "line_to_line_v is [V_a - V_b, V_b - V_c, V_c - V_a] of the three line voltages; max_deviation_ratio is the largest deviation of a line-to-line magnitude from their average, over the average; negative_sequence_ratio is |V2| / |V1| of the line-to-line set under the stated rotation; sequences are the line-to-line set's components";

struct XrStudy {
    id: String,
    at: DrivingPoint,
}

struct UnbalanceStudy {
    id: String,
    lines: Vec<String>,
    rotation: Rotation,
}

/// The request's `xr`, `unbalance` and `peak_multimode` blocks; `None` where
/// it has none.
#[derive(Default)]
pub(super) struct Derived {
    xr: Option<Vec<XrStudy>>,
    unbalance: Option<Vec<UnbalanceStudy>>,
    multimode: Option<MultimodeControls>,
    /// The `steady_states` block, which `states.rs` parses and renders.
    pub(super) states: Option<Search>,
}

impl Derived {
    /// Whether the request has the `xr` block, which the nonlinear block
    /// refuses.
    pub(super) fn has_xr(&self) -> bool {
        self.xr.is_some()
    }

    /// The limits of the `peak_multimode` block, which `multimode.rs` renders.
    pub(super) fn multimode(&self) -> Option<&MultimodeControls> {
        self.multimode.as_ref()
    }
}

fn items<'a>(value: &'a J, what: &str) -> Result<&'a [J], Failure> {
    value
        .as_array()
        .ok_or_else(|| bad(format!("request.{what} must be an array")))
}

fn parse_xr(value: &J, index: usize) -> Result<XrStudy, Failure> {
    let path = format!("xr[{index}]");
    object(value, &["id", "at"], &path)?;
    let id = string(value, "id", &path)?;
    let mut at = strings(value, "at", &path)?;
    let at = match at.len() {
        1 => DrivingPoint::ToReference(at.remove(0)),
        2 => {
            let q = at.remove(1);
            DrivingPoint::Between(at.remove(0), q)
        }
        n => {
            return Err(bad(format!(
                "{path}.at names {n} nodes; it names one (against the reference) or two"
            )));
        }
    };
    Ok(XrStudy { id, at })
}

fn parse_unbalance(value: &J, index: usize) -> Result<UnbalanceStudy, Failure> {
    let path = format!("unbalance[{index}]");
    object(value, &["id", "lines", "rotation"], &path)?;
    let id = string(value, "id", &path)?;
    let lines = strings(value, "lines", &path)?;
    if lines.len() != 3 {
        return Err(bad(format!(
            "{path}.lines names {} nodes; it names the three line nodes a, b, c",
            lines.len()
        )));
    }
    let rotation = match field(value, "rotation", &path)?.as_str() {
        Some("abc") => Rotation::Abc,
        Some("acb") => Rotation::Acb,
        _ => {
            return Err(bad(format!(
                "{path}.rotation must be \"abc\" or \"acb\"; nothing is defaulted"
            )));
        }
    };
    Ok(UnbalanceStudy {
        id,
        lines,
        rotation,
    })
}

/// The request's optional `xr` and `unbalance` arrays and `peak_multimode`
/// block.
pub(super) fn parse(root: &J) -> Result<Derived, Failure> {
    let mut derived = Derived {
        multimode: super::multimode::parse(root)?,
        ..Derived::default()
    };
    if let Some(v) = root.get("xr") {
        let xr = items(v, "xr")?
            .iter()
            .enumerate()
            .map(|(i, x)| parse_xr(x, i))
            .collect::<Result<Vec<_>, _>>()?;
        unique(xr.iter().map(|x| &x.id), "xr")?;
        derived.xr = Some(xr);
    }
    if let Some(v) = root.get("unbalance") {
        let unbalance = items(v, "unbalance")?
            .iter()
            .enumerate()
            .map(|(i, u)| parse_unbalance(u, i))
            .collect::<Result<Vec<_>, _>>()?;
        unique(unbalance.iter().map(|u| &u.id), "unbalance")?;
        derived.unbalance = Some(unbalance);
    }
    Ok(derived)
}

/// Each `unbalance` entry names three distinct declared nodes.
pub(super) fn check_nodes(derived: &Derived, nodes: &[String]) -> Result<(), Failure> {
    for (i, u) in derived.unbalance.iter().flatten().enumerate() {
        for (k, node) in u.lines.iter().enumerate() {
            if !nodes.contains(node) {
                return Err(bad(format!(
                    "unbalance[{i}].lines[{k}] {node:?} is not in request.nodes"
                )));
            }
            if u.lines[..k].contains(node) {
                return Err(bad(format!(
                    "unbalance[{i}].lines names {node:?} twice; it names three distinct line nodes"
                )));
            }
        }
    }
    Ok(())
}

fn part_name(part: SplitPart) -> &'static str {
    match part {
        SplitPart::Resistance => "resistance",
        SplitPart::Reactance => "reactance",
    }
}

fn names(ids: &[String]) -> String {
    format!(
        "[{}]",
        ids.iter().map(|s| quote(s)).collect::<Vec<_>>().join(",")
    )
}

fn separate_json(p: &PeakEquivalentXr, path: &str) -> Result<String, Failure> {
    Ok(match &p.xr.separate_rx {
        Ok(s) => format!(
            "{{\"r_sep_ohm\":{},\"x_sep_ohm\":{},\"x_over_r\":{},\"shorted_in_r_network\":{},\"shorted_in_x_network\":{}}}",
            num(s.r_sep_ohm, &format!("{path}.r_sep_ohm"))?,
            num(s.x_sep_ohm, &format!("{path}.x_sep_ohm"))?,
            num(s.x_over_r, &format!("{path}.x_over_r"))?,
            names(&s.shorted_in_r_network),
            names(&s.shorted_in_x_network),
        ),
        Err(u) => {
            let (cause, error) = match &u.cause {
                SplitCause::ShortedAtDrivingPoint => ("shorted_at_driving_point", None),
                SplitCause::NotSeparable => ("not_separable", None),
                SplitCause::Refused(e) => ("refused", Some(error_code(e))),
                SplitCause::RatioOverflow => ("ratio_overflow", None),
            };
            let element = match &u.culprit {
                SplitCulprit::Element(id) => quote(id),
                SplitCulprit::DrivingPoint => "null".into(),
            };
            format!(
                "{{\"not_computed\":\"separate_rx_undefined\",\"part\":\"{}\",\"cause\":\"{cause}\",\"element\":{element},\"error\":{}}}",
                part_name(u.part),
                error.map_or_else(|| "null".into(), quote),
            )
        }
    })
}

fn factor_json(f: &Result<PeakFactor, PeakFactorUndefined>, path: &str) -> Result<String, Failure> {
    Ok(match f {
        Ok(f) => format!(
            "{{\"x_over_r\":{},\"factor\":{},\"peak_a\":{}}}",
            num(f.x_over_r, &format!("{path}.x_over_r"))?,
            num(f.factor, &format!("{path}.factor"))?,
            num(f.peak_a, &format!("{path}.peak_a"))?,
        ),
        Err(e) => format!(
            "{{\"not_computed\":\"{}\"}}",
            match e {
                PeakFactorUndefined::RatioNotComputed => "ratio_not_computed",
                PeakFactorUndefined::NonFiniteRatio => "non_finite_ratio",
                PeakFactorUndefined::NegativeRatio => "negative_ratio",
                PeakFactorUndefined::NoFiniteCurrent => "no_finite_current",
            }
        ),
    })
}

fn reason_json(reason: Option<&EstimateReason>) -> String {
    match reason {
        None => "null".into(),
        Some(EstimateReason::ShuntAdmittance { element }) => {
            format!(
                "{{\"kind\":\"shunt_admittance\",\"element\":{}}}",
                quote(element)
            )
        }
        Some(EstimateReason::CurrentSource { element }) => {
            format!(
                "{{\"kind\":\"current_source\",\"element\":{}}}",
                quote(element)
            )
        }
        Some(EstimateReason::SeveralRatios { first, second }) => format!(
            "{{\"kind\":\"several_ratios\",\"first\":{},\"second\":{}}}",
            quote(first),
            quote(second)
        ),
        Some(EstimateReason::PrefaultCurrent { element }) => {
            format!(
                "{{\"kind\":\"prefault_current\",\"element\":{}}}",
                quote(element)
            )
        }
    }
}

fn xr_json(study: &XrStudy, p: &PeakEquivalentXr, path: &str) -> Result<String, Failure> {
    let at = match &study.at {
        DrivingPoint::ToReference(n) => names(std::slice::from_ref(n)),
        DrivingPoint::Between(a, b) => names(&[a.clone(), b.clone()]),
    };
    let complex_thevenin = match p.xr.complex_thevenin {
        Ok(r) => format!(
            "{{\"x_over_r\":{}}}",
            num(r, &format!("{path}.complex_thevenin.x_over_r"))?
        ),
        Err(ComplexXrUndefined::ZeroResistance) => "{\"not_computed\":\"zero_resistance\"}".into(),
    };
    let reason = match &p.label {
        PeakLabel::ExactSingleRl => None,
        PeakLabel::EstimateSingleRlEquivalent(r) => Some(r),
    };
    let peak = format!(
        "{{\"label\":{},\"reason\":{},\"complex_thevenin\":{},\"separate_rx\":{}}}",
        quote(p.label.label()),
        reason_json(reason),
        factor_json(
            &p.complex_thevenin,
            &format!("{path}.peak_equivalent_xr.complex_thevenin")
        )?,
        factor_json(
            &p.separate_rx,
            &format!("{path}.peak_equivalent_xr.separate_rx")
        )?,
    );
    Ok(format!(
        "{{\"id\":{},\"at\":{at},\"z_ohm\":{},\"i_sym_a\":{},\"complex_thevenin\":{complex_thevenin},\"separate_rx\":{},\"peak_equivalent_xr\":{peak},\"domains\":{{\"complex_thevenin\":{},\"separate_rx\":{},\"peak_equivalent_xr\":{}}}}}",
        quote(&study.id),
        complex(p.xr.z_ohm, &format!("{path}.z_ohm"))?,
        opt(p.i_sym_a, &format!("{path}.i_sym_a"))?,
        separate_json(p, &format!("{path}.separate_rx"))?,
        quote(COMPLEX_THEVENIN_DOMAIN),
        quote(SEPARATE_RX_DOMAIN),
        quote(PEAK_EQUIVALENT_XR_DOMAIN),
    ))
}

/// The receipt's `xr` array followed by a comma, or nothing when the
/// request has no `xr` block. `spec` is the solved spec (each subtransient
/// source carrying its E'').
pub(super) fn xr_fields(
    derived: &Derived,
    spec: &NetworkSpec,
    cx: &Cx<'_>,
) -> Result<String, Failure> {
    let Some(xr) = &derived.xr else {
        return Ok(String::new());
    };
    let mut entries = Vec::with_capacity(xr.len());
    for (i, x) in xr.iter().enumerate() {
        let p = fs_acnet::peak_equivalent_xr(spec, &x.at, cx)
            .map_err(|e| solve_failure(&e, Some(&format!("xr[{i}] {:?}", x.id))))?;
        entries.push(xr_json(x, &p, &format!("xr[{i}]"))?);
    }
    Ok(format!("\"xr\":[{}],", entries.join(",")))
}

fn rotation_name(rotation: Rotation) -> &'static str {
    match rotation {
        Rotation::Abc => "abc",
        Rotation::Acb => "acb",
    }
}

fn unbalance_json(
    u: &UnbalanceStudy,
    report: Option<&NetworkReport>,
    index: usize,
) -> Result<String, Failure> {
    let path = format!("unbalance[{index}]");
    let head = format!(
        "{{\"id\":{},\"lines\":{},\"rotation\":\"{}\",",
        quote(&u.id),
        names(&u.lines),
        rotation_name(u.rotation)
    );
    let Some(report) = report else {
        return Ok(format!(
            "{head}\"not_computed\":\"no_steady_state\",\"definitions\":{}}}",
            quote(UNBALANCE_DEFINITIONS)
        ));
    };
    let mut v = [C64::ZERO; 3];
    for (slot, node) in v.iter_mut().zip(&u.lines) {
        *slot = report
            .node_voltages
            .iter()
            .find(|n| &n.node == node)
            .map(|n| n.voltage)
            .ok_or_else(|| {
                bad(format!(
                    "{path}.lines names {node:?}, which is not a node of the solved network"
                ))
            })?;
    }
    let body = match voltage_unbalance(v, u.rotation) {
        Ok(r) => {
            let s = &r.sequences;
            format!(
                "\"line_to_line_v\":{},\"magnitudes_v\":[{},{},{}],\"average_v\":{},\"max_deviation_ratio\":{},\"negative_sequence_ratio\":{},\"sequences\":{{\"zero\":{},\"positive\":{},\"negative\":{}}}",
                complex_array(&r.line_to_line_v, &format!("{path}.line_to_line_v"))?,
                num(r.magnitudes_v[0], &format!("{path}.magnitudes_v[0]"))?,
                num(r.magnitudes_v[1], &format!("{path}.magnitudes_v[1]"))?,
                num(r.magnitudes_v[2], &format!("{path}.magnitudes_v[2]"))?,
                num(r.average_v, &format!("{path}.average_v"))?,
                num(
                    r.max_deviation_ratio,
                    &format!("{path}.max_deviation_ratio")
                )?,
                num(
                    r.negative_sequence_ratio,
                    &format!("{path}.negative_sequence_ratio")
                )?,
                complex(s.zero, &format!("{path}.sequences.zero"))?,
                complex(s.positive, &format!("{path}.sequences.positive"))?,
                complex(s.negative, &format!("{path}.sequences.negative"))?,
            )
        }
        Err(e) => format!(
            "\"not_computed\":\"{}\"",
            match e {
                SequenceError::NonFinite { .. } => "non_finite",
                SequenceError::NonFiniteResult => "non_finite_result",
                SequenceError::ZeroAverage => "zero_average",
                SequenceError::NoPositiveSequence => "no_positive_sequence",
            }
        ),
    };
    Ok(format!(
        "{head}{body},\"definitions\":{}}}",
        quote(UNBALANCE_DEFINITIONS)
    ))
}

/// The receipt's `unbalance` array followed by a comma, or nothing when
/// the request has no `unbalance` block. `report` is the receipt's
/// top-level steady state, `None` on a fold.
pub(super) fn unbalance_fields(
    derived: &Derived,
    report: Option<&NetworkReport>,
) -> Result<String, Failure> {
    let Some(unbalance) = &derived.unbalance else {
        return Ok(String::new());
    };
    let entries = unbalance
        .iter()
        .enumerate()
        .map(|(i, u)| unbalance_json(u, report, i))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!("\"unbalance\":[{}],", entries.join(",")))
}
