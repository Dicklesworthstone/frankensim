//! Card-defined calorics on the material owner's original enthalpy coordinate.
//! The timeline still owns heat transfer, integration and conservation. Density
//! and geometry are held, so this adds no expansion work or moving phase front.

use fs_matdb::InitialStatePolicy;
use fs_material::phase::{
    EnthalpyPhaseKnot, EquilibriumEnthalpyPhaseCurve, MAX_HEAT_CAPACITY_ENTHALPY_KNOTS,
    SolidLiquidPhase,
};
use fs_thermal::enthalpy::conduction::implicit::ImplicitConductionObservables;

use super::*;

const SPECIFIC_ENERGY: Dims = Dims([2, 0, -2, 0, 0, 0]);

/// The same material chart supplies temperature, entropy and the implicit
/// derivative. A pinned conductivity source supplies only the transport law.
struct EnthalpyLaw {
    curve: EquilibriumEnthalpyPhaseCurve,
    conductivity: Option<CardConductivity>,
}

impl ThermalLaw for EnthalpyLaw {
    fn temperature_k(&self, h: f64) -> Result<f64, DepositionError> {
        ThermalLaw::temperature_k(&self.curve, h)
    }

    fn maximum_temperature_slope(&self) -> f64 {
        self.curve.maximum_temperature_slope()
    }

    fn bulk_density_kg_m3(&self, h: f64) -> Result<Option<f64>, DepositionError> {
        ThermalLaw::bulk_density_kg_m3(&self.curve, h)
    }

    fn caloric_identity(&self) -> Option<[u8; 32]> {
        self.curve.caloric_identity()
    }

    fn specific_entropy_change_j_kg_k(
        &self,
        initial: f64,
        end: f64,
    ) -> Result<Option<f64>, DepositionError> {
        ThermalLaw::specific_entropy_change_j_kg_k(&self.curve, initial, end)
    }
}

impl ConductivityLaw for EnthalpyLaw {
    fn conductivity_w_m_k(&self, h: f64) -> Result<f64, DepositionError> {
        let temperature = self.temperature_k(h)?;
        self.conductivity
            .as_ref()
            .ok_or(DepositionError::MaterialDomain)?
            .at_temperature(temperature)
            .map(|(k, _)| k)
    }
}

impl ImplicitConductionLaw for EnthalpyLaw {
    fn caloric_law(&self) -> &dyn ThermalLaw {
        self
    }

    fn conductivity_law(&self) -> &dyn ConductivityLaw {
        self
    }

    fn enthalpy_bounds_j_kg(&self) -> [f64; 2] {
        let knots = self.curve.knots();
        [
            knots[0].specific_enthalpy_j_kg,
            knots[knots.len() - 1].specific_enthalpy_j_kg,
        ]
    }

    fn state_at_specific_enthalpy(
        &self,
        h: f64,
    ) -> Result<ImplicitConductionState, DepositionError> {
        let temperature_k = self.temperature_k(h)?;
        let temperature_slope_kg_k_j = self
            .curve
            .temperature_derivative_at_specific_enthalpy(h)
            .map_err(|_| DepositionError::MaterialDomain)?;
        let (conductivity_w_m_k, conductivity_slope) = self
            .conductivity
            .as_ref()
            .ok_or(DepositionError::MaterialDomain)?
            .at_temperature(temperature_k)?;
        Ok(ImplicitConductionState {
            temperature_k,
            temperature_slope_kg_k_j,
            conductivity_w_m_k,
            conductivity_slope_kg_w_m_k_j: conductivity_slope * temperature_slope_kg_k_j,
        })
    }

    fn time_observables(&self, h: f64) -> Result<ImplicitConductionObservables, DepositionError> {
        let state = self
            .curve
            .values_at_specific_enthalpy(h)
            .map_err(|_| DepositionError::MaterialDomain)?;
        Ok(ImplicitConductionObservables {
            temperature_k: state.temperature_k,
            phase_mass_fraction: Some(state.liquid_mass_fraction),
        })
    }
}

/// Version 1 uses consecutive, zero-based triples `specific_enthalpy_i`
/// [J/kg], `temperature_i` [K] and `liquid_mass_fraction_i` [1]. Every value
/// is an authored constitutive-model parameter with its original provenance.
/// The exact T(h) and fraction(h) interpolation belongs to fs-material.
pub(super) fn equilibrium_enthalpy(
    request: &CaloricRequest<'_>,
    recorder: &mut ProvenanceRecorder,
) -> Result<CaloricCell, LoweringError> {
    let (curve, initial_h) = prepare_curve(request, recorder)?;
    caloric_cell(request, recorder, curve, initial_h)
}

/// Admit the original material chart without constructing a timeline law.
pub(super) fn prepare_curve(
    request: &CaloricRequest<'_>,
    recorder: &mut ProvenanceRecorder,
) -> Result<(EquilibriumEnthalpyPhaseCurve, f64), LoweringError> {
    let model = request.model;
    let refuse = |detail: &str| LoweringError::Invalid {
        item: request.item.to_owned(),
        detail: format!("equilibrium-enthalpy: {detail}"),
    };
    if model.law_version != 1
        || model.state_schema_version != 1
        || model.initial_state != InitialStatePolicy::ZeroInternalState
    {
        return Err(refuse(
            "requires model/state version 1 with no hidden internal state",
        ));
    }
    let count = model.parameters.len() / 3;
    if !(2..=MAX_HEAT_CAPACITY_ENTHALPY_KNOTS).contains(&count)
        || model.parameters.len() != 3 * count
    {
        return Err(refuse(
            "needs complete, consecutive enthalpy/temperature/liquid-fraction triples",
        ));
    }
    let (cards, material, env) = (request.cards, request.material, request.env);
    let (density, _) = recorder.query_material_property(
        request.item,
        cards,
        material,
        "density",
        "density.held",
        env,
    )?;
    if density.dims != DENSITY || !density.value.is_finite() || density.value <= 0.0 {
        return Err(refuse("density must be finite and positive [kg/m3]"));
    }
    let model_hash = model.content_hash();
    let mut parameter = |name: &str, dims| {
        let value = model
            .parameters
            .get(name)
            .filter(|value| value.dims == dims && value.value.is_finite())
            .ok_or_else(|| refuse(&format!("missing or incorrectly dimensioned `{name}`")))?;
        recorder.record_model_parameter(
            name,
            value.value,
            dims,
            ConstitutiveModelRef {
                card_hash: material.card,
                model_hash,
                law: &model.law.0,
                law_version: model.law_version,
                parameter: name,
            },
        );
        Ok::<_, LoweringError>(value.value)
    };
    let mut knots = Vec::with_capacity(count);
    for index in 0..count {
        knots.push(EnthalpyPhaseKnot {
            specific_enthalpy_j_kg: parameter(
                &format!("specific_enthalpy_{index}"),
                SPECIFIC_ENERGY,
            )?,
            temperature_k: parameter(&format!("temperature_{index}"), TEMPERATURE_DIMS)?,
            liquid_mass_fraction: parameter(&format!("liquid_mass_fraction_{index}"), Dims::NONE)?,
            bulk_density_kg_m3: density.value,
        });
    }
    let Some((lo, hi)) = model.validity.bound("T") else {
        return Err(refuse(
            "requires a T validity band covering exactly its temperature knots",
        ));
    };
    if lo != knots[0].temperature_k || hi != knots[count - 1].temperature_k {
        return Err(refuse(
            "T validity band must equal the first and last temperature knots",
        ));
    }
    // No independently evolving constitutive coordinate is supplied by this
    // caloric adapter. Do not silently discard another model-domain constraint.
    if model.validity.bounds().keys().any(|axis| axis != "T") {
        return Err(refuse(
            "only the T validity axis is supported by this caloric model",
        ));
    }
    for (name, value) in [("validity.T.lower", lo), ("validity.T.upper", hi)] {
        recorder.record_model_parameter(
            name,
            value,
            TEMPERATURE_DIMS,
            ConstitutiveModelRef {
                card_hash: material.card,
                model_hash,
                law: &model.law.0,
                law_version: model.law_version,
                parameter: name,
            },
        );
    }
    let phase = knots[0].liquid_mass_fraction;
    let curve = if knots.iter().all(|knot| knot.liquid_mass_fraction == phase)
        && (phase == 0.0 || phase == 1.0)
    {
        let phase = if phase == 0.0 {
            SolidLiquidPhase::Solid
        } else {
            SolidLiquidPhase::Liquid
        };
        EquilibriumEnthalpyPhaseCurve::try_single_phase(material.card, phase, knots)
    } else {
        EquilibriumEnthalpyPhaseCurve::try_new(material.card, knots)
    }
    .map_err(|error| refuse(&error.to_string()))?;
    let temperature = request.temperature_k;
    if curve
        .knots()
        .windows(2)
        .any(|pair| pair[0].temperature_k == temperature && pair[1].temperature_k == temperature)
    {
        return Err(refuse(
            "initial temperature lies on a latent plateau; it does not determine enthalpy or phase fraction",
        ));
    }
    let interval = curve
        .knots()
        .windows(2)
        .position(|pair| {
            pair[0].temperature_k <= temperature && temperature <= pair[1].temperature_k
        })
        .ok_or_else(|| refuse("initial temperature is outside the caloric domain"))?;
    let specific_energy_j_kg = curve
        .specific_enthalpy_on_sensible_interval(interval, temperature)
        .map_err(|error| refuse(&error.to_string()))?;
    Ok((curve, specific_energy_j_kg))
}

/// Retain the material owner's original caloric chart and enthalpy coordinate
/// for either authored h/T knots or exact integration of a source Cp(T) chart.
pub(super) fn caloric_cell(
    request: &CaloricRequest<'_>,
    recorder: &mut ProvenanceRecorder,
    curve: EquilibriumEnthalpyPhaseCurve,
    specific_energy_j_kg: f64,
) -> Result<CaloricCell, LoweringError> {
    let conductivity = if request.implicit {
        Some(conductivity::lower(request, recorder)?)
    } else {
        None
    };
    let law = Rc::new(EnthalpyLaw {
        curve,
        conductivity,
    });
    let implicit = Rc::clone(&law) as Rc<dyn ImplicitCaloricLaw>;
    Ok(CaloricCell {
        law,
        implicit: request.implicit.then_some(implicit),
        specific_energy_j_kg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_material::thermal::conduction::ConductivityCurve;

    #[test]
    fn conductivity_tangent_follows_sensible_branches_and_vanishes_on_the_plateau() {
        let knots = [
            (0.0, 300.0, 0.0),
            (10_000.0, 310.0, 0.0),
            (30_000.0, 310.0, 1.0),
            (50_000.0, 320.0, 1.0),
        ]
        .map(
            |(specific_enthalpy_j_kg, temperature_k, liquid_mass_fraction)| EnthalpyPhaseKnot {
                specific_enthalpy_j_kg,
                temperature_k,
                liquid_mass_fraction,
                bulk_density_kg_m3: 1.0,
            },
        );
        let law = EnthalpyLaw {
            curve: EquilibriumEnthalpyPhaseCurve::try_new(
                fs_blake3::hash_bytes(b"synthetic caloric-conductivity tangent"),
                knots.to_vec(),
            )
            .unwrap(),
            conductivity: Some(CardConductivity::Temperature(
                ConductivityCurve::new(vec![[300.0, 1.0], [310.0, 3.0], [320.0, 4.0]]).unwrap(),
            )),
        };
        for (h, k, slope) in [
            (5000.0, 2.0, 0.0002),
            (20000.0, 3.0, 0.0),
            (40000.0, 3.5, 0.00005),
        ] {
            let state = law.state_at_specific_enthalpy(h).unwrap();
            assert_eq!(state.conductivity_w_m_k, k);
            assert_eq!(law.conductivity_w_m_k(h).unwrap(), k);
            assert!((state.conductivity_slope_kg_w_m_k_j - slope).abs() < 1e-15);
        }
    }
}
