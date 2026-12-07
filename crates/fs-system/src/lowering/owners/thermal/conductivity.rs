//! Pin the material source once; evaluate its original k(T) chart in native
//! implicit trials without querying, changing claims or allocating at runtime.

use fs_matdb::{ClaimSelection, InterpolationPolicy, PropertyValue};
use fs_material::thermal::conduction::ConductivityCurve;
use fs_qty::QuantitySpec;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};

use super::{
    CONDUCTIVITY, CaloricRequest, DepositionError, LoweringError, ProvenanceRecorder,
    TEMPERATURE_DIMS,
};

pub(super) enum CardConductivity {
    /// A source without a temperature interval retains the declared held
    /// approximation, including a scalar measured at one reference temperature.
    Held(f64),
    Temperature(ConductivityCurve),
}

impl CardConductivity {
    /// k and dk/dT on the same source segment. The material owner chooses the
    /// right derivative at interior knots and the left at the upper endpoint.
    pub(super) fn at_temperature(&self, temperature_k: f64) -> Result<(f64, f64), DepositionError> {
        if !temperature_k.is_finite() || temperature_k <= 0.0 {
            return Err(DepositionError::MaterialDomain);
        }
        match self {
            Self::Held(value) => Ok((*value, 0.0)),
            Self::Temperature(curve) => {
                curve.conductivity_and_temperature_derivative(temperature_k)
            }
        }
    }
}

pub(super) fn lower(
    request: &CaloricRequest<'_>,
    recorder: &mut ProvenanceRecorder,
) -> Result<CardConductivity, LoweringError> {
    let invalid = |detail: String| LoweringError::Invalid {
        item: request.item.to_owned(),
        detail: format!("thermal_conductivity: {detail}"),
    };
    if request.material.query_point.iter().any(|(key, value)| {
        matches!(key.name.as_str(), "T" | "temperature")
            && (key.dims != TEMPERATURE_DIMS || value.dims != TEMPERATURE_DIMS)
    }) {
        return Err(invalid("reference temperature requires kelvin".to_owned()));
    }
    let (card, point, answer) = ProvenanceRecorder::select_material_property(
        request.item,
        request.cards,
        request.material,
        "thermal_conductivity",
        request.env,
    )?;
    let sample = &answer.evidence.value;
    if sample.dims != CONDUCTIVITY || !sample.value.is_finite() || sample.value <= 0.0 {
        return Err(invalid("requires finite positive W/(m K)".to_owned()));
    }
    let selected = answer.receipt.selected;
    let claim = card
        .claims()
        .claim(selected)
        .ok_or_else(|| invalid("selected claim is missing".to_owned()))?;
    let absolute_temperature = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let named_temperature =
        claim.validity.axis_quantities().get("temperature") == Some(&absolute_temperature);
    if !named_temperature
        && (claim.validity.bound("temperature").is_some()
            || claim.value.axes().any(|(axis, _)| axis == "temperature"))
    {
        return Err(invalid(
            "named temperature must declare absolute temperature".to_owned(),
        ));
    }
    let axis = if named_temperature {
        if claim.validity.bound("T").is_some() || claim.value.axes().any(|(axis, _)| axis == "T") {
            return Err(invalid(
                "has two candidate live temperature axes".to_owned(),
            ));
        }
        "temperature"
    } else {
        "T"
    };
    let validity = claim.validity.bound(axis);
    let span = match &claim.value {
        PropertyValue::Curve {
            abscissa,
            abscissa_dims,
            knots,
            ..
        } if abscissa == axis => {
            if *abscissa_dims != TEMPERATURE_DIMS
                || claim.interpolation != InterpolationPolicy::LinearInside
            {
                return Err(invalid(
                    "k(T) requires a LinearInside curve over kelvin".to_owned(),
                ));
            }
            let (lo, hi) = validity.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
            Some((lo.max(knots[0].0), hi.min(knots[knots.len() - 1].0)))
        }
        PropertyValue::Surface2D { axes, .. }
            if axes
                .iter()
                .any(|axis| matches!(axis.as_str(), "T" | "temperature")) =>
        {
            return Err(invalid(
                "k(T) requires a one-dimensional temperature curve".to_owned(),
            ));
        }
        PropertyValue::Scalar { .. }
            if claim.interpolation == InterpolationPolicy::ConstantWithinValidity
                && validity.is_some_and(|(lo, hi)| lo == hi) =>
        {
            None
        }
        _ => validity,
    };
    let parameter = if span.is_some() {
        "thermal_conductivity.reference"
    } else {
        "thermal_conductivity.held"
    };
    recorder.record_matdb_claim(parameter, sample, request.material.card, &answer.receipt);
    let law = if let Some((lo, hi)) = span {
        // Only absolute temperatures can reach the caloric owner. Restrict
        // source support to positive kelvin without extending it at either end.
        let lo = lo.max(f64::from_bits(1));
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(invalid(
                "needs a nonempty positive temperature interval".to_owned(),
            ));
        }
        let at = |temperature| {
            point
                .clone()
                .with(axis, temperature)
                .map_err(|error| invalid(error.to_string()))
        };
        // The canonical source-line owner proves continuous support, fixes all
        // other query coordinates, and retains every crossed source knot.
        let line = card
            .claims()
            .query_line_typed(
                &claim.key,
                axis,
                &at(lo)?,
                &at(hi)?,
                ClaimSelection::Pinned(selected),
            )
            .map_err(|error| {
                invalid(format!(
                    "continuous temperature support required: {error:?}"
                ))
            })?;
        let mut knots = Vec::with_capacity(line.knots.len());
        for (i, (temperature, answer)) in line.knots.into_iter().enumerate() {
            let sample = &answer.evidence.value;
            if sample.dims != CONDUCTIVITY || !sample.value.is_finite() || sample.value <= 0.0 {
                return Err(invalid(
                    "every source knot requires finite positive W/(m K)".to_owned(),
                ));
            }
            recorder.record_matdb_claim(
                format!("thermal_conductivity.knot_{i}"),
                sample,
                request.material.card,
                &answer.receipt,
            );
            knots.push([temperature, sample.value]);
        }
        CardConductivity::Temperature(
            ConductivityCurve::new(knots).map_err(|error| invalid(format!("{error:?}")))?,
        )
    } else {
        CardConductivity::Held(sample.value)
    };
    law.at_temperature(request.temperature_k)
        .map_err(|error| invalid(format!("initial temperature: {error:?}")))?;
    Ok(law)
}
