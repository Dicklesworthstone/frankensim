//! The question a material binding asks of its card.
//!
//! A card states a property over temperature and, usually, under further
//! conditions: the phase, the temper, whether its source gave a pressure. The
//! project states those conditions in the binding's `:query-at`; the
//! temperature comes from the solve. The card itself says which of its axes is
//! the temperature, by the kind it declares for that axis, so no axis name is
//! guessed and no condition is assumed: a binding that leaves one out is
//! refused with the list to write.

use std::collections::BTreeMap;

use fs_matdb::{ClaimId, ClaimSet, MatDbError, PropertyClaim, PropertyKey, QueryPoint};
use fs_qty::semantic::QuantityKind;
use fs_qty::{Dims, QtyAny, QuantitySpec};
use fs_scenario::Violation;

use crate::bind::TEMPERATURE_AXIS;

/// One property of a card at the project's stated conditions, open only in
/// temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialQuery {
    /// The property with the quantity kind the card declares for it.
    pub key: PropertyKey,
    /// The card's own name for its absolute-temperature axis.
    pub temperature_axis: String,
    temperature: Option<QuantitySpec>,
    fixed: QueryPoint,
}

impl MaterialQuery {
    /// The query point at one temperature in kelvin.
    ///
    /// # Errors
    /// A non-finite temperature, or one its declared kind does not admit.
    pub fn at(&self, kelvin: f64) -> Result<QueryPoint, MatDbError> {
        let point = self.fixed.clone();
        match self.temperature {
            Some(kind) => point.with_quantity(self.temperature_axis.as_str(), kind, kelvin),
            None => point.with(self.temperature_axis.as_str(), kelvin),
        }
    }
}

/// One condition axis of a claim.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Condition {
    bounds: Option<(f64, f64)>,
    quantity: Option<QuantitySpec>,
    dims: Option<Dims>,
}

/// Everything a claim asks besides its property name.
struct Asked<'a> {
    id: ClaimId,
    key: &'a PropertyKey,
    temperature: Option<String>,
    conditions: BTreeMap<String, Condition>,
}

fn asked(id: ClaimId, claim: &PropertyClaim) -> Asked<'_> {
    let kinds = claim.validity.axis_quantities();
    let mut conditions: BTreeMap<String, Condition> = BTreeMap::new();
    for (axis, dims) in claim.value.axes() {
        conditions.insert(
            axis.to_string(),
            Condition {
                bounds: None,
                quantity: kinds.get(axis).copied(),
                dims: Some(dims),
            },
        );
    }
    for (axis, &bounds) in claim.validity.bounds() {
        let quantity = kinds.get(axis).copied();
        conditions
            .entry(axis.clone())
            .or_insert(Condition {
                bounds: None,
                quantity,
                dims: quantity.map(QuantitySpec::dims),
            })
            .bounds = Some(bounds);
    }
    let mut absolute = conditions.iter().filter(|(_, condition)| {
        condition
            .quantity
            .and_then(QuantitySpec::semantic_type)
            .is_some_and(|kind| kind.kind() == QuantityKind::AbsoluteTemperature)
    });
    let temperature = if conditions.contains_key(TEMPERATURE_AXIS) {
        Some(TEMPERATURE_AXIS.to_string())
    } else {
        match (absolute.next(), absolute.next()) {
            (Some((axis, _)), None) => Some(axis.clone()),
            // Older cards leave the kind out, or type a second temperature.
            _ => conditions
                .contains_key("temperature")
                .then(|| "temperature".to_string()),
        }
    };
    Asked {
        id,
        key: &claim.key,
        temperature,
        conditions,
    }
}

impl Asked<'_> {
    /// Answered by the property's name and `T` alone.
    fn plain(&self) -> bool {
        self.key.quantity().semantic_type().is_none()
            && self
                .conditions
                .iter()
                .all(|(axis, condition)| axis == TEMPERATURE_AXIS && condition.quantity.is_none())
    }

    fn others(&self) -> impl Iterator<Item = (&String, &Condition)> {
        self.conditions
            .iter()
            .filter(|(axis, _)| Some(*axis) != self.temperature.as_ref())
    }

    /// The conditions in words, and the `:query-at` that states them.
    fn describe(&self) -> (String, String) {
        let mut words = Vec::new();
        let mut row = Vec::new();
        for (axis, condition) in self.others() {
            let dims = condition.dims.unwrap_or(Dims::NONE);
            match condition.bounds {
                Some((low, high)) if low == high => {
                    words.push(format!("{axis} = {}", spell(low, dims)));
                    row.push(format!("{axis} {}", spell(low, dims)));
                }
                Some((low, high)) => {
                    let range = format!("{} to {}", spell(low, dims), spell(high, dims));
                    words.push(format!("{axis} from {range}"));
                    row.push(format!("{axis} <a value from {range}>"));
                }
                None => {
                    words.push(format!("{axis} (no range stated)"));
                    row.push(format!("{axis} <value>"));
                }
            }
        }
        (words.join(", "), format!(":query-at ({})", row.join(" ")))
    }
}

/// A number as the project file writes it.
fn spell(value: f64, dims: Dims) -> String {
    crate::wire::condition_node(QtyAny::new(value, dims))
        .ok()
        .and_then(|node| fs_ir::sexpr::print(&node).ok())
        .unwrap_or_else(|| format!("{value} {}", dims.unit_string()))
}

/// The conditions of one claim, as a binding could state them.
#[derive(Debug, Clone, PartialEq)]
pub struct ClaimConditions {
    /// The temperatures [K] the claim covers, when it names one.
    pub covers: Option<(f64, f64)>,
    /// Conditions with one admitted value, each at that value.
    pub only: Vec<(String, QtyAny)>,
    /// Conditions the project has to choose a value for: the name, and the name with its range in words.
    pub open: Vec<(String, String)>,
}

/// What each claim for `property` asks besides the temperature.
#[must_use]
pub fn claim_conditions(claims: &ClaimSet, property: &str) -> Vec<ClaimConditions> {
    let each = claims.claims_for(property).into_iter().map(|(id, claim)| {
        let asked = asked(id, claim);
        let mut row = ClaimConditions {
            covers: asked
                .temperature
                .as_ref()
                .and_then(|axis| asked.conditions[axis].bounds),
            only: Vec::new(),
            open: Vec::new(),
        };
        for (axis, condition) in asked.others() {
            match condition.bounds {
                Some((low, high)) if low == high => row.only.push((
                    axis.clone(),
                    QtyAny::new(low, condition.dims.unwrap_or(Dims::NONE)),
                )),
                Some((low, high)) => {
                    let dims = condition.dims.unwrap_or(Dims::NONE);
                    let words =
                        format!("{axis} from {} to {}", spell(low, dims), spell(high, dims));
                    row.open.push((axis.clone(), words));
                }
                None => row
                    .open
                    .push((axis.clone(), format!("{axis} (no range stated)"))),
            }
        }
        row
    });
    each.collect()
}

/// Stated conditions as `:query-at` takes them: `(source-phase-liquid 0.0 …)`.
#[must_use]
pub fn conditions_row(stated: &[(String, QtyAny)]) -> String {
    let each: Vec<String> = stated
        .iter()
        .map(|(axis, value)| format!("{axis} {}", spell(value.value, value.dims)))
        .collect();
    format!("({})", each.join(" "))
}

/// Stated conditions in one line: `source-phase-liquid = 0.0, …`.
#[must_use]
pub fn conditions_text(stated: &[(String, QtyAny)]) -> String {
    let each: Vec<String> = stated
        .iter()
        .map(|(axis, value)| format!("{axis} = {}", spell(value.value, value.dims)))
        .collect();
    each.join(", ")
}

fn refusal(what: String, fix: impl Into<String>) -> Violation {
    Violation {
        code: "project-material-conditions",
        what,
        fix: fix.into(),
    }
}

/// What to ask `claims` for `property` when the project states `stated`.
///
/// `None` means that the property's name and the temperature are the whole
/// question, and that the project states no condition: the plain query by name
/// answers it, or refuses it with its own reason. `target` names the region in
/// a refusal.
///
/// # Errors
/// A condition that the card asks for and the project leaves out, one the card
/// does not have, one in other units or outside the card's range, a card whose
/// source gives no temperature, or claims under different conditions that need
/// a pin.
pub fn material_query(
    target: &str,
    claims: &ClaimSet,
    property: &str,
    pin: Option<ClaimId>,
    stated: &[(String, QtyAny)],
) -> Result<Option<MaterialQuery>, Violation> {
    let candidates: Vec<Asked<'_>> = claims
        .claims_for(property)
        .into_iter()
        .filter(|(id, _)| pin.is_none_or(|pin| pin == *id))
        .map(|(id, claim)| asked(id, claim))
        .collect();
    let Some(first) = candidates.first() else {
        return Ok(None);
    };
    if stated.is_empty() && candidates.iter().any(Asked::plain) {
        return Ok(None);
    }
    let matching: Vec<&Asked<'_>> = candidates
        .iter()
        .filter(|claim| {
            claim.temperature.is_some()
                && claim.others().count() == stated.len()
                && claim
                    .others()
                    .all(|(axis, _)| stated.iter().any(|(name, _)| name == axis))
        })
        .collect();
    let Some(chosen) = matching.first() else {
        return Err(unmatched(target, property, first, candidates.len(), stated));
    };
    if matching.iter().any(|other| {
        other.key != chosen.key
            || other.temperature != chosen.temperature
            || other
                .conditions
                .iter()
                .zip(&chosen.conditions)
                .any(|(a, b)| a.0 != b.0 || a.1.quantity != b.1.quantity)
    }) {
        let ids: Vec<String> = matching.iter().map(|claim| claim.id.0.to_hex()).collect();
        return Err(refusal(
            format!(
                "{target}: the card states `{property}` in {} ways that these conditions do not tell apart",
                matching.len()
            ),
            format!(
                "name the one you mean with `:claim <hex>`: {}",
                ids.join(", ")
            ),
        ));
    }
    let mut fixed = QueryPoint::new();
    for (axis, value) in stated {
        let condition = chosen.conditions[axis];
        let dims = condition.dims.unwrap_or(value.dims);
        if value.dims != dims {
            return Err(refusal(
                format!(
                    "{target}: `{axis}` is stated in {}, and the card keeps it in {}",
                    value.dims.unit_string(),
                    dims.unit_string()
                ),
                format!("write `{}`", chosen.describe().1),
            ));
        }
        // With several claims alike, the card's own selection refuses a point
        // that none of them covers.
        if let (1, Some((low, high))) = (matching.len(), condition.bounds)
            && !(value.value >= low && value.value <= high)
        {
            return Err(refusal(
                format!(
                    "{target}: `{axis}` is stated as {}, and the card's `{property}` holds {}",
                    spell(value.value, dims),
                    if low == high {
                        format!("only at {}", spell(low, dims))
                    } else {
                        format!("from {} to {}", spell(low, dims), spell(high, dims))
                    }
                ),
                "state the condition the part really has; if the card does not cover it, bind another card",
            ));
        }
        let next = match condition.quantity {
            Some(quantity) => fixed.with_quantity(axis.as_str(), quantity, value.value),
            None => fixed.with(axis.as_str(), value.value),
        };
        fixed = next.map_err(|error| {
            refusal(
                format!("{target}: `{axis}` cannot be used: {error}"),
                format!("write `{}`", chosen.describe().1),
            )
        })?;
    }
    let temperature_axis = chosen
        .temperature
        .clone()
        .expect("matching claims have one");
    Ok(Some(MaterialQuery {
        key: chosen.key.clone(),
        temperature: chosen.conditions[&temperature_axis].quantity,
        temperature_axis,
        fixed,
    }))
}

fn unmatched(
    target: &str,
    property: &str,
    claim: &Asked<'_>,
    claims: usize,
    stated: &[(String, QtyAny)],
) -> Violation {
    let Some(temperature) = &claim.temperature else {
        return refusal(
            format!("{target}: the card does not say at which temperature its `{property}` holds"),
            "bind a card whose source gives the value over temperature; a value at an unknown temperature cannot answer a thermal solve",
        );
    };
    let (words, row) = claim.describe();
    if stated.iter().any(|(axis, _)| axis == temperature) {
        return refusal(
            format!("{target}: `{temperature}` is the card's temperature, not a condition"),
            "leave it out of `:query-at`; the solve supplies the temperature, inside `:temp-lo` and `:temp-hi`",
        );
    }
    if let Some((axis, _)) = stated
        .iter()
        .find(|(axis, _)| axis != temperature && !claim.conditions.contains_key(axis))
    {
        return refusal(
            format!(
                "{target}: the card's `{property}` has no condition `{axis}`{}",
                if words.is_empty() {
                    String::new()
                } else {
                    format!("; it has {words}")
                }
            ),
            if words.is_empty() {
                "leave `:query-at` out: this card needs only a temperature".to_string()
            } else {
                format!("write `{row}`")
            },
        );
    }
    let several = if claims > 1 {
        format!(" (this is claim {} of {claims})", claim.id.0.to_hex())
    } else {
        String::new()
    };
    refusal(
        format!("{target}: the card states `{property}` only under conditions{several}: {words}"),
        format!(
            "if they hold for this part, add `{row}` to its material binding; if not, bind another card"
        ),
    )
}
