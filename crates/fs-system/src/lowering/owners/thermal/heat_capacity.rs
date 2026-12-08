//! A pinned Cp(T) source on the material owner's exact single-phase caloric
//! chart. Density stays held; the authored datum and phase are never inferred.

use fs_matdb::{ClaimSelection, InitialStatePolicy, InterpolationPolicy, PropertyValue};
use fs_material::phase::{
    EquilibriumEnthalpyPhaseCurve, HeatCapacityKnot, MAX_HEAT_CAPACITY_ENTHALPY_KNOTS,
    SolidLiquidPhase,
};
use fs_qty::QuantitySpec;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};

use super::{
    CaloricCell, CaloricRequest, ConstitutiveModelRef, DENSITY, Dims, LoweringError,
    ProvenanceRecorder, SPECIFIC_HEAT, TEMPERATURE_DIMS, enthalpy,
};

pub(super) fn heat_capacity(
    request: &CaloricRequest<'_>,
    recorder: &mut ProvenanceRecorder,
) -> Result<CaloricCell, LoweringError> {
    let (curve, initial_h) = prepare_curve(request, recorder)?;
    enthalpy::caloric_cell(request, recorder, curve, initial_h)
}

/// Admit the original material chart without constructing a timeline law.
pub(super) fn prepare_curve(
    request: &CaloricRequest<'_>,
    recorder: &mut ProvenanceRecorder,
) -> Result<(EquilibriumEnthalpyPhaseCurve, f64), LoweringError> {
    let invalid = |detail: &str| LoweringError::Invalid {
        item: request.item.to_owned(),
        detail: format!("heat-capacity: {detail}"),
    };
    let model = request.model;
    if model.law_version != 1
        || model.state_schema_version != 1
        || model.initial_state != InitialStatePolicy::ZeroInternalState
    {
        return Err(invalid(
            "requires model/state version 1 with no hidden internal state",
        ));
    }
    if model.parameters.len() != 2 {
        return Err(invalid(
            "requires exactly datum_temperature and liquid_mass_fraction",
        ));
    }
    let model_hash = model.content_hash();
    let mut parameter = |name: &str, dims| {
        let value = model
            .parameters
            .get(name)
            .filter(|value| value.dims == dims && value.value.is_finite())
            .ok_or_else(|| invalid(&format!("missing or incorrectly dimensioned `{name}`")))?;
        recorder.record_model_parameter(
            name,
            value.value,
            dims,
            ConstitutiveModelRef {
                card_hash: request.material.card,
                model_hash,
                law: &model.law.0,
                law_version: model.law_version,
                parameter: name,
            },
        );
        Ok::<_, LoweringError>(value.value)
    };
    let datum = parameter("datum_temperature", TEMPERATURE_DIMS)?;
    let phase = match parameter("liquid_mass_fraction", Dims::NONE)? {
        0.0 => SolidLiquidPhase::Solid,
        1.0 => SolidLiquidPhase::Liquid,
        _ => return Err(invalid("liquid_mass_fraction must be exactly 0 or 1")),
    };
    let Some((mut lo, mut hi)) = model.validity.bound("T") else {
        return Err(invalid("requires a finite positive T validity interval"));
    };
    if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || lo >= hi {
        return Err(invalid("requires a finite positive T validity interval"));
    }
    if model.validity.bounds().keys().any(|axis| axis != "T") {
        return Err(invalid("only the model T validity axis is supported"));
    }
    for (name, value) in [("validity.T.lower", lo), ("validity.T.upper", hi)] {
        recorder.record_model_parameter(
            name,
            value,
            TEMPERATURE_DIMS,
            ConstitutiveModelRef {
                card_hash: request.material.card,
                model_hash,
                law: &model.law.0,
                law_version: model.law_version,
                parameter: name,
            },
        );
    }
    if request.material.query_point.iter().any(|(key, value)| {
        matches!(key.name.as_str(), "T" | "temperature")
            && (key.dims != TEMPERATURE_DIMS || value.dims != TEMPERATURE_DIMS)
    }) {
        return Err(invalid("reference temperature requires kelvin"));
    }
    // Packs use both spellings. Neither can bypass an explicit unknown, and
    // two declarations must not silently select different sources by owner.
    let names = ["specific_heat_capacity", "specific-heat-capacity"];
    for name in names {
        if request.material.require_known(name).is_err() {
            return Err(LoweringError::UnknownPropertyDefaulted {
                item: request.item.to_owned(),
                property: name.to_owned(),
            });
        }
    }
    let card =
        request
            .cards
            .material(&request.material.card)
            .ok_or(LoweringError::MissingCard {
                item: request.item.to_owned(),
                card_kind: "material",
                card_hash: request.material.card,
            })?;
    let has = |name| !card.claims().claims_for(name).is_empty();
    let property = match (has(names[0]), has(names[1])) {
        (true, true) => {
            return Err(invalid(
                "both specific_heat_capacity and specific-heat-capacity are declared; the material property is ambiguous",
            ));
        }
        (false, true) => names[1],
        _ => names[0],
    };
    let (card, point, answer) = ProvenanceRecorder::select_material_property(
        request.item,
        request.cards,
        request.material,
        property,
        request.env,
    )?;
    let sample = &answer.evidence.value;
    if sample.dims != SPECIFIC_HEAT || !sample.value.is_finite() || sample.value <= 0.0 {
        return Err(invalid("specific_heat_capacity requires positive J/(kg K)"));
    }
    let selected = answer.receipt.selected;
    let claim = card
        .claims()
        .claim(selected)
        .ok_or_else(|| invalid("selected heat-capacity claim is missing"))?;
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
            "named temperature must declare absolute temperature",
        ));
    }
    let axis = if named_temperature {
        if claim.validity.bound("T").is_some() || claim.value.axes().any(|(axis, _)| axis == "T") {
            return Err(invalid("has two candidate live temperature axes"));
        }
        "temperature"
    } else {
        "T"
    };
    if let Some((claim_lo, claim_hi)) = claim.validity.bound(axis) {
        lo = lo.max(claim_lo);
        hi = hi.min(claim_hi);
    }
    match &claim.value {
        PropertyValue::Scalar { .. }
            if claim.interpolation == InterpolationPolicy::ConstantWithinValidity => {}
        PropertyValue::Curve {
            abscissa,
            abscissa_dims,
            knots,
            ..
        } if abscissa == axis
            && *abscissa_dims == TEMPERATURE_DIMS
            && claim.interpolation == InterpolationPolicy::LinearInside =>
        {
            lo = lo.max(knots[0].0);
            hi = hi.min(knots[knots.len() - 1].0);
        }
        _ => {
            return Err(invalid(
                "requires a ConstantWithinValidity scalar or a LinearInside Cp(T) curve over kelvin",
            ));
        }
    }
    if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || lo >= hi {
        return Err(invalid(
            "model and heat-capacity source have no temperature interval",
        ));
    }
    if !(lo..=hi).contains(&datum) || !(lo..=hi).contains(&request.temperature_k) {
        return Err(invalid(
            "datum and initial temperature must lie inside the admitted heat-capacity interval",
        ));
    }
    recorder.record_matdb_claim(
        "specific_heat_capacity.reference",
        sample,
        request.material.card,
        &answer.receipt,
    );
    let at = |temperature| {
        point
            .clone()
            .with(axis, temperature)
            .map_err(|error| invalid(&error.to_string()))
    };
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
            invalid(&format!(
                "continuous heat-capacity support required: {error:?}"
            ))
        })?;
    if !(2..=MAX_HEAT_CAPACITY_ENTHALPY_KNOTS).contains(&line.knots.len()) {
        return Err(invalid(
            "heat-capacity source exceeds the native knot budget",
        ));
    }
    let (density, _) = recorder.query_material_property(
        request.item,
        request.cards,
        request.material,
        "density",
        "density.held",
        request.env,
    )?;
    if density.dims != DENSITY || !density.value.is_finite() || density.value <= 0.0 {
        return Err(invalid("density must be finite and positive [kg/m3]"));
    }
    let mut knots = Vec::with_capacity(line.knots.len());
    for (i, (temperature, answer)) in line.knots.into_iter().enumerate() {
        let sample = &answer.evidence.value;
        if sample.dims != SPECIFIC_HEAT || !sample.value.is_finite() || sample.value <= 0.0 {
            return Err(invalid(
                "every heat-capacity knot requires positive J/(kg K)",
            ));
        }
        recorder.record_matdb_claim(
            format!("specific_heat_capacity.knot_{i}"),
            sample,
            request.material.card,
            &answer.receipt,
        );
        knots.push(HeatCapacityKnot {
            temperature_k: temperature,
            specific_heat_capacity_j_kg_k: sample.value,
            bulk_density_kg_m3: density.value,
        });
    }
    let build = |lower_h| {
        EquilibriumEnthalpyPhaseCurve::try_from_heat_capacity_exact(
            request.material.card,
            phase,
            lower_h,
            &knots,
        )
        .map_err(|error| invalid(&error.to_string()))
    };
    let enthalpy_at = |curve: &EquilibriumEnthalpyPhaseCurve, temperature| {
        let interval = curve
            .knots()
            .windows(2)
            .position(|pair| {
                pair[0].temperature_k <= temperature && temperature <= pair[1].temperature_k
            })
            .ok_or_else(|| invalid("temperature is outside the admitted caloric chart"))?;
        curve
            .specific_enthalpy_on_sensible_interval(interval, temperature)
            .map_err(|error| invalid(&error.to_string()))
    };
    // The native constructor anchors h at the lower temperature. Rebase using
    // its exact Cp integral, preserving the authored h(datum_temperature) = 0.
    // No interpolation of the public h/T boundary chords enters either pass.
    let unshifted = build(0.0)?;
    let offset = enthalpy_at(&unshifted, datum)?;
    let curve = build(-offset)?;
    let initial_h = enthalpy_at(&curve, request.temperature_k)?;
    Ok((curve, initial_h))
}
