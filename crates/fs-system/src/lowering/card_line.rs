//! A material property along the temperature axis of its card.
//!
//! The declared query point selects the claim, fixes every coordinate but the temperature, and
//! gives the reference value. Between the card's points the property is the card's own straight
//! line. A law built on the line refuses beyond its ends: it never holds an end value or extends
//! a line. A card that says nothing about other temperatures has no line, and its one value is
//! held: one value at one temperature, no temperature at all, or separate points without a line
//! between them.

use fs_blake3::ContentHash;
use fs_matdb::{
    ClaimSelection, InterpolationPolicy, PropertySample, PropertyUsageReceipt, PropertyValue,
};
use fs_qty::Dims;

use super::{
    HEAT_CAPACITY_DIMS, LoweringError, PartLoweringContext, ProvenanceRecorder, TEMPERATURE_DIMS,
};
use crate::elements::HeatCapacity;

const SPECIFIC_HEAT_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);

/// The temperature where the property is meant, under the two names cards use.
pub(super) const LOCAL_TEMPERATURE: [&str; 2] = ["temperature", "T"];

/// A property on straight lines between the points its card bends at.
#[derive(Debug)]
pub(super) struct CardLine {
    pub(super) card: ContentHash,
    /// The receipt of the answer at the declared query point.
    pub(super) receipt: ContentHash,
    /// The axis the card files the property under.
    pub(super) axis: &'static str,
    /// Temperature [K], increasing, and the positive value there.
    pub(super) knots: Vec<(f64, f64)>,
    /// The declared query point's temperature [K] and the value there.
    pub(super) reference: (f64, f64),
}

impl CardLine {
    /// The temperatures between which the card gives the property [K].
    pub(super) fn covers(&self) -> (f64, f64) {
        (self.knots[0].0, self.knots[self.knots.len() - 1].0)
    }

    /// Whether the property differs between two of the card's points.
    fn varies(&self) -> bool {
        let first = self.knots[0].1.to_bits();
        self.knots.iter().any(|(_, value)| value.to_bits() != first)
    }
}

/// A property as a part's first card gives it.
pub(super) struct Reading {
    /// The answer at the declared query point.
    pub(super) sample: PropertySample,
    pub(super) receipt: PropertyUsageReceipt,
    pub(super) card: ContentHash,
    pub(super) line: Option<CardLine>,
}

/// Read `property` of the part's first card over whichever of `axes` the card files it under.
/// The caller records the answer: only the caller knows whether it is held or a reference value.
pub(super) fn read(
    ctx: &PartLoweringContext<'_>,
    property: &str,
    dims: Dims,
    axes: &[&'static str],
) -> Result<Reading, LoweringError> {
    let scope = format!("part:{}", ctx.part.name);
    let invalid = |detail: String| LoweringError::Invalid {
        item: scope.clone(),
        detail,
    };
    let material = ctx
        .part
        .materials
        .first()
        .ok_or_else(|| invalid("material reference index 0 is missing".to_owned()))?;
    let (card, point, answer) = ProvenanceRecorder::select_material_property(
        &scope,
        ctx.cards,
        material,
        property,
        ctx.query_env(),
    )?;
    let sample = answer.evidence.value;
    if sample.dims != dims {
        return Err(invalid(format!(
            "`{property}` needs the dimensions {:?}, got {:?}",
            dims.0, sample.dims.0
        )));
    }
    let selected = answer.receipt.selected;
    let claim = card
        .claims()
        .claim(selected)
        .ok_or_else(|| invalid(format!("the selected claim of `{property}` is missing")))?;
    let filed_under = axes.iter().copied().find(|axis| {
        claim.validity.bound(axis).is_some() || claim.value.axes().any(|(name, _)| name == *axis)
    });
    let span = filed_under.and_then(|axis| {
        let (mut low, mut high) = claim
            .validity
            .bound(axis)
            .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
        if let PropertyValue::Curve {
            abscissa, knots, ..
        } = &claim.value
            && abscissa == axis
        {
            low = low.max(knots[0].0);
            high = high.min(knots[knots.len() - 1].0);
        }
        let separate = claim.interpolation == InterpolationPolicy::TabulatedOnly;
        (low < high && !separate).then_some((axis, low.max(f64::MIN_POSITIVE), high))
    });
    let Some((axis, low, high)) = span else {
        return Ok(Reading {
            sample,
            receipt: answer.receipt,
            card: material.card,
            line: None,
        });
    };
    let of_card = |detail: String| invalid(format!("`{property}` over `{axis}`: {detail}"));
    if claim
        .value
        .axes()
        .any(|(name, dims)| name == axis && dims != TEMPERATURE_DIMS)
    {
        return Err(of_card("the card does not give it in kelvin".to_owned()));
    }
    let at = |kelvin: f64| {
        point
            .clone()
            .with(axis, kelvin)
            .map_err(|error| of_card(error.to_string()))
    };
    // The card's own line at the other declared conditions, with every point it bends at.
    let line = card
        .claims()
        .query_line_typed(
            &claim.key,
            axis,
            &at(low)?,
            &at(high)?,
            ClaimSelection::Pinned(selected),
        )
        .map_err(|error| of_card(format!("{error:?}")))?;
    let knots: Vec<(f64, f64)> = line
        .knots
        .iter()
        .map(|(kelvin, answer)| (*kelvin, answer.evidence.value.value))
        .collect();
    if !knots
        .iter()
        .all(|(_, value)| value.is_finite() && *value > 0.0)
    {
        return Err(of_card(
            "every point of the card needs a positive value".to_owned(),
        ));
    }
    if knots.len() < 2
        || knots.windows(2).any(|pair| {
            let ((t0, v0), (t1, v1)) = (pair[0], pair[1]);
            !(t0.is_finite() && t1.is_finite() && t0 < t1 && ((v1 - v0) / (t1 - t0)).is_finite())
        })
    {
        return Err(of_card(
            "the card needs distinct temperatures in increasing order and finite slopes".into(),
        ));
    }
    let kelvin = *point
        .axes()
        .get(axis)
        .ok_or_else(|| of_card("the query point has no such temperature".to_owned()))?;
    let line = CardLine {
        card: material.card,
        receipt: answer.receipt.content_hash(),
        axis,
        knots,
        reference: (kelvin, sample.value),
    };
    Ok(Reading {
        sample,
        receipt: answer.receipt,
        card: material.card,
        line: Some(line),
    })
}

/// The heat a lumped body stores per kilogram and kelvin, from its card.
pub(super) struct SpecificHeat {
    /// At the declared query point [J/(kg K)].
    pub(super) value: f64,
    line: Option<CardLine>,
}

impl SpecificHeat {
    /// Read `property`, the specific heat capacity of the part's first card, into `rec`.
    ///
    /// Where it varies over the card's temperatures, the recorded value is only the one at the
    /// declared state and is labelled `.reference`.
    pub(super) fn of(
        ctx: &PartLoweringContext<'_>,
        rec: &mut ProvenanceRecorder,
        property: &str,
    ) -> Result<Self, LoweringError> {
        let read = read(ctx, property, SPECIFIC_HEAT_DIMS, &LOCAL_TEMPERATURE)?;
        let parameter = if read.line.as_ref().is_some_and(CardLine::varies) {
            "specific_heat_capacity.reference"
        } else {
            "specific_heat_capacity"
        };
        rec.record_matdb_claim(parameter, &read.sample, read.card, &read.receipt);
        Ok(Self {
            value: read.sample.value,
            line: read.line,
        })
    }

    /// Record the heat capacity [J/K] of a body of `mass_kg`. Where it varies, that is the one at
    /// the declared state, and with it the least on the card, by which an energy error bounds a
    /// temperature error.
    pub(super) fn record_capacity(
        &self,
        ctx: &PartLoweringContext<'_>,
        rec: &mut ProvenanceRecorder,
        mass_kg: f64,
        generator: &str,
        formula: &str,
    ) {
        let mut record = |name: &str, value: f64, formula: &str| {
            rec.record_geometry_derived(
                name,
                mass_kg * value,
                HEAT_CAPACITY_DIMS,
                ctx.geometry_fingerprint,
                generator,
                formula,
            );
        };
        let Some(line) = self.line.as_ref().filter(|line| line.varies()) else {
            return record("heat_capacity", self.value, formula);
        };
        record("heat_capacity.reference", self.value, formula);
        let values = line.knots.iter().map(|&(_, value)| value);
        record(
            "heat_capacity.least",
            values.fold(f64::INFINITY, f64::min),
            "mass * the least specific_heat_capacity on the card",
        );
    }

    /// The heat store of a body of `mass_kg` that starts at `start_kelvin`. It follows the card
    /// over the temperatures the card covers and refuses the others.
    pub(super) fn store(
        &self,
        scope: &str,
        mass_kg: f64,
        start_kelvin: f64,
    ) -> Result<HeatCapacity, LoweringError> {
        let element = |source| LoweringError::Element {
            item: scope.to_owned(),
            source,
        };
        let Some(line) = &self.line else {
            return HeatCapacity::new(mass_kg * self.value).map_err(element);
        };
        let (first, last) = line.covers();
        if !(first..=last).contains(&start_kelvin) {
            return Err(LoweringError::Invalid {
                item: scope.to_owned(),
                detail: format!(
                    "the body starts at {start_kelvin} K, and its card has the heat capacity from {first} K to {last} K"
                ),
            });
        }
        let points: Vec<(f64, f64)> = line
            .knots
            .iter()
            .map(|&(kelvin, value)| (kelvin, mass_kg * value))
            .collect();
        HeatCapacity::following(&points).map_err(element)
    }
}
