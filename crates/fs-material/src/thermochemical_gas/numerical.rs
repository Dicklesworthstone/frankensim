//! Receipt-free numerical queries over source-admitted constant transport.

use fs_evidence::ValidityDomain;
use fs_matdb::{InterpolationPolicy, PropertyValue, QueryPoint};

use super::{
    ResolvedThermochemicalGasState, THERMAL_CONDUCTIVITY_PROPERTY, ThermochemicalGasModel,
    coordinates, failure,
};
use crate::{MaterialError, gas::GasState};

/// Immutable numerical view of a thermochemical gas model.
///
/// The Wilke and WMS arithmetic depends only on the fixed composition, molar
/// masses, and pure transport values. When each pure value comes from a single
/// constant scalar claim, its mixture value is reusable inside their common
/// typed support. NASA-9 and the EOS still evaluate at the actual query.
#[derive(Clone, Debug)]
pub struct ThermochemicalGasNumerics {
    model: ThermochemicalGasModel,
    constant_transport: Option<ConstantTransport>,
}

#[derive(Clone, Debug)]
struct ConstantTransport {
    domain: ValidityDomain,
    reference_point: QueryPoint,
    viscosity: f64,
    conductivity: f64,
}

impl ThermochemicalGasNumerics {
    /// Bind an immutable model and return its fully resolved reference state.
    ///
    /// # Errors
    /// The original model's refusal at the reference query.
    pub fn new(
        model: ThermochemicalGasModel,
        reference_point: &QueryPoint,
    ) -> Result<(Self, ResolvedThermochemicalGasState), MaterialError> {
        let reference = model.evaluate(reference_point)?;
        let constant_transport = constant_domain(&model).map(|domain| ConstantTransport {
            domain,
            reference_point: reference_point.clone(),
            viscosity: reference.state().dynamic_viscosity,
            conductivity: reference.state().thermal_conductivity,
        });
        Ok((
            Self {
                model,
                constant_transport,
            },
            reference,
        ))
    }

    /// Original source model for full receipt-bearing evaluation and export.
    #[must_use]
    pub const fn model(&self) -> &ThermochemicalGasModel {
        &self.model
    }

    /// Evaluate the same numerical gas state as the original source path.
    ///
    /// Queries outside the prepared support and other transport laws use the
    /// full model with its original selection, validation and refusal.
    ///
    /// # Errors
    /// The original model's source, quantity or thermodynamic refusals.
    pub fn evaluate(&self, point: &QueryPoint) -> Result<GasState, MaterialError> {
        if let Some(transport) = &self.constant_transport
            && point
                .axes()
                .keys()
                .eq(transport.reference_point.axes().keys())
            && point.axis_quantities() == transport.reference_point.axis_quantities()
            && transport
                .domain
                .contains_typed(point.axes(), point.axis_quantities())
        {
            let (temperature, pressure) = coordinates(point)?;
            let properties = self
                .model
                .thermodynamics()
                .evaluate_properties(temperature, pressure)
                .map_err(|error| failure("thermodynamics", error))?;
            let gas =
                ThermochemicalGasModel::gas_thermodynamics(temperature, pressure, properties)?;
            return Ok(self
                .model
                .gas_transport_fields(&gas, transport.viscosity, transport.conductivity)?
                .state);
        }
        self.model.evaluate(point).map(|resolved| *resolved.state())
    }
}

fn constant_domain(model: &ThermochemicalGasModel) -> Option<ValidityDomain> {
    let mut domain = ValidityDomain::unconstrained();
    for material in model.transport_materials() {
        for name in ["dynamic_viscosity", THERMAL_CONDUCTIVITY_PROPERTY] {
            let claims = material.material.claims_for(name);
            let [(_, claim)] = claims.as_slice() else {
                return None;
            };
            if !matches!(claim.value, PropertyValue::Scalar { .. })
                || claim.interpolation != InterpolationPolicy::ConstantWithinValidity
            {
                return None;
            }
            domain = domain.intersect(&claim.validity);
        }
    }
    Some(domain)
}

#[cfg(test)]
mod tests {
    use fs_matdb::{ClaimSet, MaterialCard};

    use super::*;
    use crate::thermochemical_gas::tests::{model, point};

    #[test]
    fn constant_transport_uses_common_support_and_keeps_source_refusals() {
        let reference = point(300.0, 100_000.0);
        let mut gas = model(vec![0.71, 0.29], 0.001);
        for (index, binding) in gas.transport.iter_mut().enumerate() {
            let mut claims = ClaimSet::new();
            for name in ["dynamic_viscosity", THERMAL_CONDUCTIVITY_PROPERTY] {
                let mut claim = binding.material.claims_for(name)[0].1.clone();
                let PropertyValue::Curve { knots, dims, .. } = claim.value else {
                    panic!("fixture must contain transport curves");
                };
                claim.value = PropertyValue::Scalar {
                    value: knots[0].1,
                    dims,
                };
                claim.interpolation = InterpolationPolicy::ConstantWithinValidity;
                claim.validity = claim.validity.with_quantity(
                    "pressure",
                    reference.axis_quantities()["pressure"],
                    1_000.0,
                    120_000.0 + index as f64 * 30_000.0,
                );
                claims.insert_claim(claim).unwrap();
            }
            binding.material =
                MaterialCard::assemble(binding.material.id().clone(), claims, vec![]).unwrap();
        }
        let (numerics, _) = ThermochemicalGasNumerics::new(gas, &reference).unwrap();
        assert!(numerics.constant_transport.is_some());
        for (t, p) in [(200.0, 1_000.0), (370.0, 120_000.0), (675.0, 85_000.0)] {
            let query = point(t, p);
            assert_eq!(
                numerics.evaluate(&query).unwrap(),
                *numerics.model().evaluate(&query).unwrap().state()
            );
        }
        let outside = point(370.0, 120_001.0);
        assert_eq!(
            numerics.evaluate(&outside).unwrap_err().to_string(),
            numerics.model().evaluate(&outside).unwrap_err().to_string()
        );
    }

    #[test]
    fn temperature_dependent_claims_use_the_original_model() {
        let reference = point(300.0, 100_000.0);
        let (numerics, _) =
            ThermochemicalGasNumerics::new(model(vec![0.71, 0.29], 0.001), &reference).unwrap();
        assert!(numerics.constant_transport.is_none());
        let query = point(675.0, 110_000.0);
        let resolved = numerics.model().evaluate(&query).unwrap();
        assert_eq!(numerics.evaluate(&query).unwrap(), *resolved.state());
        assert_ne!(
            numerics.evaluate(&reference).unwrap().dynamic_viscosity,
            resolved.state().dynamic_viscosity
        );
    }
}
