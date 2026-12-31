//! Shared material-coordinate grammar for file-driven physics commands.
//! Units and semantic kinds survive admission into the canonical QueryPoint;
//! neither a command name nor a material name selects their interpretation.

use std::collections::BTreeSet;

pub(crate) use crate::json_read::JsonValue;

use fs_matdb::{ClaimSet, QueryPoint};
use fs_qty::parse::parse_qty;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};

/// Explicit legacy, dimensional or semantic coordinate convention. Equal
/// dimensions alone do not equate pressure with stress or energy with torque.
pub(crate) fn quantity(name: &str, dims: Dims) -> Result<Option<QuantitySpec>, String> {
    if name == "legacy" {
        return Ok(None);
    }
    if name == "dimensional" {
        return Ok(Some(QuantitySpec::dimensional(dims)));
    }
    let kind = match name {
        "absolute-temperature" => QuantityKind::AbsoluteTemperature,
        "temperature-difference" => QuantityKind::TemperatureDifference,
        "pressure" => QuantityKind::Pressure,
        "stress" => QuantityKind::Stress,
        "energy" => QuantityKind::Energy,
        "torque" => QuantityKind::Torque,
        "entropy" => QuantityKind::Entropy,
        "heat-capacity" => QuantityKind::HeatCapacity,
        name => QuantityKind::from_material_convention_name(name)
            .ok_or_else(|| format!("unsupported quantity kind {name:?}"))?,
    };
    if kind.expected_dims() != dims {
        return Err("quantity kind and unit dimensions disagree".into());
    }
    Ok(Some(QuantitySpec::semantic(SemanticType::new(
        kind,
        ValueForm::Static,
    ))))
}

/// A `state` entry exists only to query one card, and the query ignores a
/// condition the selected claim never mentions. So a name that no source on the
/// card mentions is refused here: it is misspelled, or it describes another
/// material, and the values would come back as if it had been checked.
pub(crate) fn require_mentioned(point: &QueryPoint, claims: &ClaimSet) -> Result<(), String> {
    let stated = |axis: &str| claims.claims_ordered().any(|(_, c)| c.declares_axis(axis));
    let unknown: Vec<_> = point
        .axes()
        .keys()
        .filter(|axis| !stated(axis))
        .map(|axis| {
            // A card's table may write `temper_state` where the compiled card writes `temper-state`.
            let twin = [axis.replace('_', "-"), axis.replace('-', "_")];
            match twin.iter().find(|name| stated(name)) {
                Some(name) => format!("{axis} (this card writes {name})"),
                None => axis.clone(),
            }
        })
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    Err(format!(
        "no source on this card mentions {}; remove it or use a card that states it",
        unknown.join(", ")
    ))
}

/// Why this card does not answer for a property at these points, for a refusal that has already happened. Silent when a
/// source states the property at all of them: the cause is another one then.
pub(crate) fn unanswered(name: &str, points: &[&QueryPoint], claims: &ClaimSet) -> Option<String> {
    let sources = claims.claims_for(name);
    if sources.is_empty() {
        let given: BTreeSet<&str> = claims
            .claims_ordered()
            .map(|(_, claim)| claim.key.name())
            .collect();
        let given: Vec<_> = given.into_iter().collect();
        return Some(format!(
            "this card gives no {name}; it gives {}",
            given.join(", ")
        ));
    }
    let mut nearest: Option<Vec<String>> = None;
    for (_, claim) in sources {
        let missed: Vec<_> = claim
            .validity
            .bounds()
            .iter()
            .filter_map(|(axis, (lo, hi))| {
                let range = if lo == hi {
                    format!("{axis} = {lo}")
                } else {
                    format!("{axis} from {lo} to {hi}")
                };
                points
                    .iter()
                    .find_map(|point| match point.axes().get(axis) {
                        None => Some(format!("{range}, which is not stated here")),
                        Some(asked) if !(*lo..=*hi).contains(asked) => {
                            Some(format!("{range}, not for {asked}"))
                        }
                        Some(_) => None,
                    })
            })
            .collect();
        if missed.is_empty() {
            return None;
        }
        if nearest
            .as_ref()
            .is_none_or(|known| missed.len() < known.len())
        {
            nearest = Some(missed);
        }
    }
    nearest.map(|missed| format!("this card gives {name} for {}", missed.join("; and for ")))
}

/// The same bounded fixed-coordinate input for bulk, interface and fluid
/// source queries. Commands retain their complete surrounding JSON document.
pub(crate) fn state_point(definition: &JsonValue, claims: &ClaimSet) -> Result<QueryPoint, String> {
    let point = coordinates(definition)?;
    require_mentioned(&point, claims)?;
    Ok(point)
}

/// The coordinates alone, for a caller that resolves its card later and then
/// calls [`require_mentioned`].
pub(crate) fn coordinates(definition: &JsonValue) -> Result<QueryPoint, String> {
    let axes = definition
        .get("state")
        .ok_or("state is required")?
        .as_array()
        .ok_or("state must be an array")?;
    if axes.len() > 32 {
        return Err("state exceeds 32 entries".into());
    }
    let mut point = QueryPoint::new();
    for axis in axes {
        let object = axis.as_object().ok_or("expected an object")?;
        if let Some((key, _)) = object
            .iter()
            .find(|(key, _)| !["name", "value", "kind"].contains(&key.as_str()))
        {
            return Err(format!("unsupported field {key:?}"));
        }
        let text = |key: &str| -> Result<&str, String> {
            axis.get(key)
                .ok_or_else(|| format!("{key} is required"))?
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("{key} must be a nonempty string"))
        };
        let name = text("name")?;
        if point.axes().contains_key(name) {
            return Err(format!("duplicate state axis {name}"));
        }
        let v = parse_qty(text("value")?).map_err(|e| e.to_string())?;
        point = match quantity(text("kind")?, v.dims)? {
            Some(q) => point.with_quantity(name, q, v.value),
            None => point.with(name, v.value),
        }
        .map_err(|e| e.to_string())?;
    }
    Ok(point)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_coordinates_keep_units_and_distinct_semantic_kinds() {
        let input = JsonValue::parse(
            r#"{"state":[
            {"name":"temperature","value":"300 K","kind":"absolute-temperature"},
            {"name":"pressure","value":"100 kPa","kind":"pressure"},
            {"name":"stress","value":"100 kPa","kind":"stress"}
        ]}"#,
        )
        .unwrap();
        let point = coordinates(&input).unwrap();
        assert_eq!(point.axes()["pressure"], 100_000.0);
        assert_eq!(point.axes()["pressure"], point.axes()["stress"]);
        assert_ne!(
            point.axis_quantities()["pressure"],
            point.axis_quantities()["stress"]
        );
        assert_eq!(
            point.axis_quantities()["temperature"],
            quantity("absolute-temperature", fs_qty::Temperature::DIMS)
                .unwrap()
                .unwrap()
        );
    }

    #[test]
    fn a_condition_no_source_on_the_card_mentions_is_refused_by_name() {
        use fs_evidence::ValidityDomain;
        use fs_matdb::{
            InterpolationPolicy, PropertyClaim, PropertyKey, PropertyValue, Provenance,
            UncertaintyModel,
        };
        let mut claims = ClaimSet::new();
        for (name, axis) in [("density", "T"), ("specific-heat-capacity", "grade-pvc")] {
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::new(name, Dims::NONE),
                    value: PropertyValue::Scalar {
                        value: 1.0,
                        dims: Dims::NONE,
                    },
                    validity: ValidityDomain::unconstrained().with(axis, 1.0, 400.0),
                    uncertainty: UncertaintyModel::Unstated,
                    interpolation: InterpolationPolicy::ConstantWithinValidity,
                    observations: Vec::new(),
                    provenance: Provenance {
                        source: "software fixture".into(),
                        license: "CC0-1.0".into(),
                        artifact: None,
                    },
                })
                .unwrap();
        }
        let state = |names: &[&str]| {
            let rows: Vec<_> = names
                .iter()
                .map(|n| format!(r#"{{"name":"{n}","value":"1","kind":"legacy"}}"#))
                .collect();
            let input = JsonValue::parse(&format!(r#"{{"state":[{}]}}"#, rows.join(","))).unwrap();
            state_point(&input, &claims)
        };
        // A refused question is told what the card gives instead.
        let at = |axis: &str, value| QueryPoint::new().with(axis, value).unwrap();
        let why = |name, point: &QueryPoint| unanswered(name, &[point], &claims);
        for (name, point, said) in [
            (
                "heat-capacity",
                at("T", 300.0),
                "this card gives no heat-capacity; it gives density, specific-heat-capacity",
            ),
            (
                "density",
                at("temperature", 300.0),
                "this card gives density for T from 1 to 400, which is not stated here",
            ),
            (
                "density",
                at("T", 500.0),
                "this card gives density for T from 1 to 400, not for 500",
            ),
        ] {
            assert_eq!(why(name, &point).as_deref(), Some(said));
        }
        assert_eq!(why("density", &at("T", 300.0)), None);
        // One property's condition serves the whole card.
        assert!(state(&["T", "grade-pvc"]).is_ok());
        let error = state(&["T", "grade-abs", "grade-pvc", "moisture"]).unwrap_err();
        assert!(error.contains("mentions grade-abs, moisture;"), "{error}");
        let error = state(&["T", "grade_pvc"]).unwrap_err();
        let hint = "mentions grade_pvc (this card writes grade-pvc);";
        assert!(error.contains(hint), "{error}");
    }

    #[test]
    fn malformed_and_ambiguous_material_coordinates_refuse() {
        for input in [
            r#"{"state":[{"name":"T","value":"300 K","kind":"pressure"}]}"#,
            r#"{"state":[{"name":"T","value":"300 K","kind":"legacy"},{"name":"T","value":"310 K","kind":"legacy"}]}"#,
            r#"{"state":[{"name":"T","value":"300 K","kind":"legacy","ignored":true}]}"#,
            r#"{"state":[{"name":"T","value":"300 K"}]}"#,
        ] {
            assert!(
                coordinates(&JsonValue::parse(input).unwrap()).is_err(),
                "{input}"
            );
        }
    }

    #[test]
    fn legacy_and_dimensional_coordinates_remain_explicitly_distinct() {
        let input = JsonValue::parse(
            r#"{"state":[
            {"name":"T","value":"300 K","kind":"legacy"},
            {"name":"temperature","value":"300 K","kind":"dimensional"}
        ]}"#,
        )
        .unwrap();
        let point = coordinates(&input).unwrap();
        assert!(!point.axis_quantities().contains_key("T"));
        assert_eq!(
            point.axis_quantities()["temperature"],
            QuantitySpec::dimensional(fs_qty::Temperature::DIMS)
        );
    }
}
