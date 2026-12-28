//! `sequence_source` elements of `frankensim acnet` (FE bead B-W1-STUDY-03).
//!
//! One element states a three-phase four-wire source by its three EMFs and
//! its sequence impedances. fs-acnet's `SequenceSource` builds the elements
//! the network holds, and the receipt lists them with the internal star
//! point, so that every current and voltage reported for them can be read
//! against what was stated. A request without one keeps its receipt byte
//! for byte.

use fs_acnet::{Element, SequenceSource, SequenceSourceElements};

use super::{
    Failure, bad, complex, complex_field, complex_list, object, quote, solve_failure, string,
    strings,
};
use crate::json_read::JsonValue as J;

/// What the elements stand for.
const MODEL: &str = "three constant EMFs behind z1_ohm that meet at the star point, and neutral_ohm = (z0_ohm - z1_ohm) / 3 from there to the neutral; z2_ohm = z1_ohm";

/// One request element and what it became.
struct Source {
    id: String,
    stated: SequenceSource,
    built: SequenceSourceElements,
}

/// The request's sequence sources, in request order.
#[derive(Default)]
pub(super) struct Sources(Vec<Source>);

impl Sources {
    /// The internal star points, which the network declares beside the
    /// request's own nodes.
    pub(super) fn stars(&self) -> impl Iterator<Item = String> + '_ {
        self.0.iter().filter_map(|s| s.built.star.clone())
    }
}

/// `elements[index]` as the elements the network holds.
pub(super) fn parse(
    value: &J,
    index: usize,
    sources: &mut Sources,
) -> Result<Vec<Element>, Failure> {
    let path = format!("elements[{index}]");
    object(
        value,
        &[
            "id", "kind", "lines", "neutral", "emf_v", "z1_ohm", "z2_ohm", "z0_ohm",
        ],
        &path,
    )?;
    let three = |key: &str| {
        bad(format!(
            "{path}.{key} must have three entries, one per line"
        ))
    };
    let id = string(value, "id", &path)?;
    let stated = SequenceSource {
        lines: strings(value, "lines", &path)?
            .try_into()
            .map_err(|_| three("lines"))?,
        neutral: string(value, "neutral", &path)?,
        emf_v: complex_list(value, "emf_v", &path)?
            .try_into()
            .map_err(|_| three("emf_v"))?,
        z1_ohm: complex_field(value, "z1_ohm", &path)?,
        z2_ohm: complex_field(value, "z2_ohm", &path)?,
        z0_ohm: complex_field(value, "z0_ohm", &path)?,
    };
    let built = stated.elements(&id).map_err(|e| solve_failure(&e, None))?;
    let elements = built.elements.clone();
    sources.0.push(Source { id, stated, built });
    Ok(elements)
}

/// The receipt's `sequence_sources` array, followed by a comma; empty
/// without one. `prefix` leads each field path a refusal names.
pub(super) fn render(sources: &Sources, prefix: &str) -> Result<String, Failure> {
    let rows = sources
        .0
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let at = |key: &str| format!("{prefix}sequence_sources[{k}].{key}");
            let ids: Vec<String> = s.built.elements.iter().map(|e| quote(&e.id)).collect();
            Ok(format!(
                "{{\"id\":{},\"elements\":[{}],\"star\":{},\"z1_ohm\":{},\"z2_ohm\":{},\"z0_ohm\":{},\"neutral_ohm\":{},\"model\":{}}}",
                quote(&s.id),
                ids.join(","),
                s.built.star.as_deref().map_or("null".into(), quote),
                complex(s.stated.z1_ohm, &at("z1_ohm"))?,
                complex(s.stated.z2_ohm, &at("z2_ohm"))?,
                complex(s.stated.z0_ohm, &at("z0_ohm"))?,
                complex(s.built.neutral_ohm, &at("neutral_ohm"))?,
                quote(MODEL),
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(if rows.is_empty() {
        String::new()
    } else {
        format!("\"sequence_sources\":[{}],", rows.join(","))
    })
}
