//! The numbers a project declares that a person can change one at a time.
//!
//! [`declared_inputs`] lists them with the value in the file and the range the
//! project itself allows; [`changed`] returns a validated copy with new values.
//! Geometry, material cards and requirements are not on the list: they are not
//! one number. Neither function decides what a change does to a result.

use std::collections::BTreeMap;

use super::{ProjectSpec, Result, Target, UniformParameter, apply, error, validate_project};
use crate::{InterfaceState, ThermalBoundaryCondition, TransientInitialTemperature};

/// What a [`DeclaredInput`] changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputField {
    /// One of the fields that an uncertainty study can vary.
    Study(Target),
    /// The warm end of the declared ambient range, for which a run already
    /// checks its requirement.
    WarmestAmbient,
}

/// One declared number, in coherent SI units.
#[derive(Debug, Clone, PartialEq)]
pub struct DeclaredInput {
    /// The field.
    pub field: InputField,
    /// The region, boundary, branch, fan bank, surface or interface it belongs to.
    pub entity: String,
    /// The value in the project.
    pub value: f64,
    /// Lowest value the project's own declarations allow.
    pub lowest: f64,
    /// Highest value the project's own declarations allow; infinite if none is stated.
    pub highest: f64,
}

impl DeclaredInput {
    /// `field:entity`, unique within one project.
    #[must_use]
    pub fn name(&self) -> String {
        match self.field {
            InputField::Study(target) => format!("{}:{}", target.name(), self.entity),
            InputField::WarmestAmbient => "warmest-ambient".to_string(),
        }
    }

    /// Unit of [`Self::value`].
    #[must_use]
    pub const fn unit(&self) -> &'static str {
        match self.field {
            InputField::Study(target) => target.unit(),
            InputField::WarmestAmbient => "K",
        }
    }

    /// Whether the person who designs the part chooses this value. The
    /// temperature of the room, of the incoming air and of the surroundings is
    /// what the part has to live with.
    #[must_use]
    pub const fn is_design_choice(&self) -> bool {
        !matches!(
            self.field,
            InputField::WarmestAmbient
                | InputField::Study(
                    Target::ConvectionTemperature
                        | Target::AirInletTemperature
                        | Target::NaturalConvectionAmbient
                        | Target::RadiationReservoirTemperature
                        | Target::InitialTemperature
                        | Target::InitialSpecificEnthalpy
                )
        )
    }
}

/// Every declared number of `project` that [`changed`] can change, in the order
/// of the project file.
#[must_use]
pub fn declared_inputs(project: &ProjectSpec) -> Vec<DeclaredInput> {
    let mut found = Vec::new();
    let mut add = |target: Target, entity: &str, value: f64, range: (f64, f64)| {
        found.push(DeclaredInput {
            field: InputField::Study(target),
            entity: entity.to_string(),
            value,
            lowest: range.0,
            highest: range.1,
        });
    };
    let positive = (0.0, f64::INFINITY);
    let any = (f64::NEG_INFINITY, f64::INFINITY);
    let ambient = project
        .envelope
        .as_ref()
        .map_or(positive, |e| (e.ambient_lo.value, e.ambient_hi.value));
    let cooling = project.cooling.as_ref();
    let conduction = cooling.and_then(|c| c.conduction.as_ref());
    let transient = conduction.and_then(|c| c.transient.as_ref());

    for row in project.power.iter().flatten() {
        let scheduled = transient
            .is_some_and(|time| time.power_schedules.iter().any(|s| s.region == row.region));
        if !scheduled {
            add(Target::Power, &row.region, row.watts.value, positive);
        }
    }
    for schedule in transient.iter().flat_map(|time| &time.power_schedules) {
        add(Target::PowerScheduleScale, &schedule.region, 1.0, positive);
    }
    for bank in cooling
        .and_then(|c| c.fan_system.as_ref())
        .iter()
        .flat_map(|system| &system.banks)
    {
        add(
            Target::FanSpeedRatio,
            &bank.bank_id,
            bank.speed_ratio,
            bank.speed_ratio_domain,
        );
    }
    // All segments of a branch meet the same incoming air.
    let mut inlets: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for row in conduction.iter().flat_map(|c| &c.boundaries) {
        match &row.condition {
            ThermalBoundaryCondition::FixedTemperature { temperature } => add(
                Target::FixedTemperature,
                &row.target,
                temperature.value,
                positive,
            ),
            ThermalBoundaryCondition::HeatFlux { outward_flux } => {
                add(Target::HeatFlux, &row.target, outward_flux.value, any);
            }
            ThermalBoundaryCondition::Convection {
                coefficient,
                reference_temperature,
            } => {
                add(
                    Target::ConvectionCoefficient,
                    &row.target,
                    coefficient.value,
                    positive,
                );
                add(
                    Target::ConvectionTemperature,
                    &row.target,
                    reference_temperature.value,
                    ambient,
                );
            }
            ThermalBoundaryCondition::AirflowConvection {
                branch,
                inlet_temperature,
                ..
            } => inlets
                .entry(branch)
                .or_default()
                .push(inlet_temperature.value),
            ThermalBoundaryCondition::NaturalConvection {
                ambient_temperature,
                ..
            } => add(
                Target::NaturalConvectionAmbient,
                &row.target,
                ambient_temperature.value,
                ambient,
            ),
        }
    }
    for (branch, values) in inlets {
        if values.iter().all(|v| v.to_bits() == values[0].to_bits()) {
            add(Target::AirInletTemperature, branch, values[0], ambient);
        }
    }
    if let Some(setup) = conduction {
        for surface in setup.radiation.iter().flat_map(|r| &r.surfaces) {
            add(
                Target::RadiationReservoirTemperature,
                &surface.name,
                surface.reservoir_temperature.value,
                positive,
            );
        }
        if let Some(bath) = setup
            .enclosure_radiation
            .as_ref()
            .and_then(|e| e.ambient_temperature.as_ref())
        {
            add(
                Target::RadiationReservoirTemperature,
                "enclosure-environment",
                bath.value,
                positive,
            );
        }
    }
    if let Some(time) = transient {
        if let Some(storage) = &time.enthalpy {
            for material in &storage.materials {
                add(
                    Target::InitialSpecificEnthalpy,
                    &material.region,
                    material.initial_specific_enthalpy.value,
                    any,
                );
                add(
                    Target::EnthalpyReferenceDensity,
                    &material.region,
                    material.reference_density.value,
                    positive,
                );
            }
        } else {
            if let TransientInitialTemperature::Uniform(temperature) = &time.initial_temperature {
                add(
                    Target::InitialTemperature,
                    "initial-state",
                    temperature.value,
                    positive,
                );
            }
            add(
                Target::ThermalCapacityScale,
                "thermal-storage",
                1.0,
                positive,
            );
        }
    }
    for binding in project.interface_cards.iter().flatten() {
        let (target, value) = match &binding.state {
            InterfaceState::DryContact { pressure, .. } => {
                (Target::ContactPressure, pressure.value)
            }
            InterfaceState::Tim { thickness, .. } | InterfaceState::Adhesive { thickness, .. } => {
                (Target::ContactThickness, thickness.value)
            }
            InterfaceState::GapWithFluid { gap, .. } => (Target::ContactGap, gap.value),
            InterfaceState::BoltedWithPattern { torque, .. } => {
                (Target::ContactTorque, torque.value)
            }
        };
        add(target, &binding.interface, value, positive);
    }
    // A field that a declared history replaces, or that this project's storage
    // model does not have, cannot be changed: `apply` refuses it.
    found.retain(|input| changed(project, &[(input, input.value)]).is_ok());
    if let Some(envelope) = &project.envelope {
        found.push(DeclaredInput {
            field: InputField::WarmestAmbient,
            entity: String::new(),
            value: envelope.ambient_hi.value,
            lowest: envelope.ambient_lo.value,
            highest: f64::INFINITY,
        });
    }
    found
}

/// A validated copy of `project` with new values for the given inputs.
///
/// # Errors
/// If an input is not one of this project's, or the project's own rules refuse
/// a value.
pub fn changed(project: &ProjectSpec, values: &[(&DeclaredInput, f64)]) -> Result<ProjectSpec> {
    let mut copy = project.clone();
    for &(input, value) in values {
        if !value.is_finite() || value < input.lowest || value > input.highest {
            return Err(error(format!(
                "{} cannot be {value} {}: the project allows {} to {}",
                input.name(),
                input.unit(),
                input.lowest,
                input.highest
            )));
        }
        match input.field {
            InputField::Study(target) => apply(
                &mut copy,
                &UniformParameter {
                    name: input.name(),
                    target,
                    entity: input.entity.clone(),
                    low: value,
                    high: value,
                },
                value,
            )?,
            InputField::WarmestAmbient => {
                copy.envelope
                    .as_mut()
                    .ok_or_else(|| error("missing operating envelope"))?
                    .ambient_hi
                    .value = value;
            }
        }
    }
    validate_project(&copy)?;
    Ok(copy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(source: &str) -> ProjectSpec {
        crate::parse_sexpr_migrating(source).unwrap().decoded.spec
    }

    /// Every input of the shipped heatsink and contact pair is found with its
    /// value, and changing one changes that number and nothing else.
    #[test]
    fn each_declared_number_is_listed_once_and_changes_alone() {
        let heatsink = project(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/heatsink-fan/heatsink-fan.fsim"
        )));
        let pair = project(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/contact-pair/contact-pair.fsim"
        )));
        let listed = |project: &ProjectSpec| -> Vec<(String, f64)> {
            declared_inputs(project)
                .iter()
                .map(|input| (input.name(), input.value))
                .collect()
        };
        let names = listed(&heatsink);
        assert!(
            names.contains(&("power:metal".to_string(), 3.0)),
            "{names:?}"
        );
        assert!(
            names.contains(&("warmest-ambient".to_string(), 313.15)),
            "{names:?}"
        );
        assert!(
            names
                .iter()
                .any(|(name, value)| name.starts_with("fan-speed-ratio:") && *value == 0.7),
            "{names:?}"
        );
        assert!(
            listed(&pair)
                .iter()
                .any(|(name, _)| name == "contact-pressure:cold-hot-joint")
        );
        for base in [&heatsink, &pair] {
            let inputs = declared_inputs(base);
            for input in &inputs {
                // Inside the range that the project allows, away from its ends.
                let value = if input.highest.is_finite() && input.value >= input.highest {
                    0.5 * (input.lowest + input.highest)
                } else {
                    (input.value * 1.01).min(input.highest)
                };
                let moved = changed(base, &[(input, value)])
                    .unwrap_or_else(|e| panic!("{}: {e:?}", input.name()));
                let after = declared_inputs(&moved);
                assert_eq!(after.len(), inputs.len(), "{}", input.name());
                for (a, b) in after.iter().zip(&inputs) {
                    let expected = if a.name() == input.name() {
                        value
                    } else {
                        b.value
                    };
                    assert_eq!(a.value, expected, "{} after {}", a.name(), input.name());
                }
            }
        }
    }

    #[test]
    fn a_value_the_project_does_not_allow_is_refused() {
        let heatsink = project(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/heatsink-fan/heatsink-fan.fsim"
        )));
        let inputs = declared_inputs(&heatsink);
        let fan = inputs
            .iter()
            .find(|i| i.field == InputField::Study(Target::FanSpeedRatio))
            .unwrap();
        assert!(fan.is_design_choice());
        assert!(changed(&heatsink, &[(fan, fan.highest * 1.5)]).is_err());
        assert!(changed(&heatsink, &[(fan, f64::NAN)]).is_err());
        let room = inputs.last().unwrap();
        assert!(!room.is_design_choice());
        assert!(changed(&heatsink, &[(room, room.lowest - 1.0)]).is_err());
    }

    /// The names are the words of the uncertainty-study grammar.
    #[test]
    fn every_target_name_is_read_back() {
        for target in Target::ALL {
            let node = fs_ir::sexpr::parse(target.name()).unwrap();
            assert_eq!(super::super::parse_target(&node).unwrap(), target);
        }
    }
}
