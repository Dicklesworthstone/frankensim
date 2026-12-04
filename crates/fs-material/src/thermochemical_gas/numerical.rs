//! Receipt-free numerical queries over source-admitted constant transport.

use fs_evidence::ValidityDomain;
use fs_matdb::{InterpolationPolicy, PropertyValue, QueryPoint};
use fs_qty::{Pressure, Temperature};

use super::{
    ResolvedThermochemicalGasState, THERMAL_CONDUCTIVITY_PROPERTY, ThermochemicalGasModel,
    coordinates, failure, positive,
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
    reference_bounds: Option<[(f64, f64); 2]>,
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
            // The other axes and their types stay fixed at a point that the
            // common support has already admitted. Only T and p can move.
            reference_bounds: domain
                .contains_typed(reference_point.axes(), reference_point.axis_quantities())
                .then(|| ["temperature", "pressure"].map(|axis| {
                    domain.bound(axis).unwrap_or((0.0, f64::MAX))
                })),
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
            return self.evaluate_constant_transport(temperature, pressure, transport);
        }
        self.model.evaluate(point).map(|resolved| *resolved.state())
    }

    /// Change just the absolute temperature and pressure of the reference query.
    /// The constant-transport path can use its previously admitted axis types
    /// and fixed values without building a new query point. `None` requests a
    /// full typed query, including its original validation and error details.
    pub fn evaluate_on_reference_axes(
        &self,
        temperature: Temperature,
        pressure: Pressure,
    ) -> Option<Result<GasState, MaterialError>> {
        let transport = self.constant_transport.as_ref()?;
        let bounds = transport.reference_bounds?;
        if [temperature.value(), pressure.value()]
            .into_iter()
            .zip(bounds)
            .all(|(value, (lo, hi))| positive(value) && value >= lo && value <= hi)
        {
            return Some(self.evaluate_constant_transport(temperature, pressure, transport));
        }
        None
    }

    fn evaluate_constant_transport(
        &self,
        temperature: Temperature,
        pressure: Pressure,
        transport: &ConstantTransport,
    ) -> Result<GasState, MaterialError> {
        let properties = self
            .model
            .thermodynamics()
            .evaluate_properties(temperature, pressure)
            .map_err(|error| failure("thermodynamics", error))?;
        let gas = ThermochemicalGasModel::gas_thermodynamics(temperature, pressure, properties)?;
        Ok(self
            .model
            .gas_transport_fields(&gas, transport.viscosity, transport.conductivity)?
            .state)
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
        let fixed_context = |t, p| point(t, p).with("fixture_batch", 3.0).unwrap();
        let reference = fixed_context(300.0, 100_000.0);
        let mut gas = model(vec![0.71, 0.29], 0.001);
        for (index, binding) in gas.inner_mut().transport.iter_mut().enumerate() {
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
                claim.validity = claim.validity.with("fixture_batch", 2.0, 4.0)
                    .with_quantity(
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
            let query = fixed_context(t, p);
            let original = *numerics.model().evaluate(&query).unwrap().state();
            assert_eq!(numerics.evaluate(&query).unwrap(), original);
            assert_eq!(
                numerics.evaluate_on_reference_axes(Temperature::new(t), Pressure::new(p))
                    .unwrap().unwrap(),
                original,
            );
        }
        for (t, p) in [(370.0, 120_001.0), (200.0, 999.0), (-1.0, 85_000.0), (370.0, f64::NAN)] {
            assert!(numerics.evaluate_on_reference_axes(Temperature::new(t), Pressure::new(p)).is_none());
        }
        let outside = fixed_context(370.0, 120_001.0);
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
        assert!(numerics.evaluate_on_reference_axes(Temperature::new(675.0), Pressure::new(110_000.0)).is_none());
        let query = point(675.0, 110_000.0);
        let resolved = numerics.model().evaluate(&query).unwrap();
        assert_eq!(numerics.evaluate(&query).unwrap(), *resolved.state());
        assert_ne!(
            numerics.evaluate(&reference).unwrap().dynamic_viscosity,
            resolved.state().dynamic_viscosity
        );
    }
}
