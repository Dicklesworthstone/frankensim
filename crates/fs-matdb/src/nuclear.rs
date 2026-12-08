//! Canonical L1 property names and coherent-SI dimensions for nuclear fuel,
//! point-reactor kinetics/feedback/decay-heat, and pin-to-coolant interface cards
//! (bead `frankensim-rc-1109-root-3gc12.11.21.2`).
//!
//! Data-only schema descriptors: no executable evaluators, cross-section lookups,
//! or stateful reactor kinetics live in `fs-matdb`. Coherent-SI dimension order is
//! `[m, kg, s, K, A, mol]`.

#![deny(unsafe_code)]

use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};

use crate::PropertyKey;

/// Delayed-energy authority flag value indicating that the card's decay-heat
/// groups (`decay_heat_group_alpha`, `decay_heat_group_lambda`) are authoritative
/// for delayed fission-product energy and ENDF MF1/MT458 delayed beta/gamma
/// reference entries must NOT be added a second time.
pub const DELAYED_ENERGY_SOURCE_DECAY_HEAT_GROUPS: f64 = 1.0;

/// Delayed-energy authority flag value indicating that ENDF MF1/MT458 delayed
/// beta and gamma terms are authoritative and no separate decay-heat groups
/// are summed on top.
pub const DELAYED_ENERGY_SOURCE_MT458_DELAYED: f64 = 2.0;

/// Dimension specification for one canonical nuclear material or interface property.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NuclearPropertySpec {
    /// Canonical `PropertyKey` name stored in `.fsmcdpk` / `.fsintpk` packs.
    pub name: &'static str,
    /// Required coherent-SI dimension exponents `[m, kg, s, K, A, mol]`.
    pub dims: Dims,
    /// Required semantic quantity kind, or `None` for dimension-only claims.
    pub kind: Option<QuantityKind>,
    /// Concise physical definition and unit note.
    pub description: &'static str,
}

const DIMS_DENSITY: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const DIMS_SPECIFIC_HEAT: Dims = Dims([2, 0, -2, -1, 0, 0]);
const DIMS_MOLAR_HEAT: Dims = Dims([2, 1, -2, -1, 0, -1]);
const DIMS_THERMAL_COND: Dims = Dims([1, 1, -3, -1, 0, 0]);
const DIMS_MOLAR_MASS: Dims = Dims([0, 1, 0, 0, 0, -1]);
const DIMS_TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const DIMS_RATE: Dims = Dims([0, 0, -1, 0, 0, 0]);
const DIMS_TEMP: Dims = Dims([0, 0, 0, 1, 0, 0]);
const DIMS_INV_TEMP: Dims = Dims([0, 0, 0, -1, 0, 0]);
const DIMS_ENERGY: Dims = Dims([2, 1, -2, 0, 0, 0]);
const DIMS_POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const DIMS_MASS: Dims = Dims([0, 1, 0, 0, 0, 0]);
const DIMS_NUMBER_DENSITY: Dims = Dims([-3, 0, 0, 0, 0, 0]);
const DIMS_HTC: Dims = Dims([0, 1, -3, -1, 0, 0]);
const DIMS_THERMAL_RESISTANCE_AREA: Dims = Dims([0, -1, 3, 1, 0, 0]);

/// Complete canonical schema of nuclear fuel, point-reactor, and pin-to-coolant
/// property names recognized by `fs-matdb` (`.11.21.2`).
pub const NUCLEAR_PROPERTY_SCHEMA: &[NuclearPropertySpec] = &[
    // Solid UO2 fuel thermophysical properties
    NuclearPropertySpec {
        name: "density",
        dims: DIMS_DENSITY,
        kind: None,
        description: "Fuel mass density [kg/m^3]",
    },
    NuclearPropertySpec {
        name: "specific_heat_capacity",
        dims: DIMS_SPECIFIC_HEAT,
        kind: None,
        description: "Isobaric specific heat capacity c_p(T) [J/(kg*K)]",
    },
    NuclearPropertySpec {
        name: "molar_heat_capacity",
        dims: DIMS_MOLAR_HEAT,
        kind: None,
        description: "Isobaric molar heat capacity C_p(T) [J/(mol*K)]",
    },
    NuclearPropertySpec {
        name: "thermal_conductivity",
        dims: DIMS_THERMAL_COND,
        kind: None,
        description: "Thermal conductivity k(T) [W/(m*K)]",
    },
    NuclearPropertySpec {
        name: "molar_mass",
        dims: DIMS_MOLAR_MASS,
        kind: None,
        description: "Molecular weight of stoichiometric UO2 [kg/mol]",
    },
    // Point-reactor delayed-neutron groups (Keepin et al. 1957)
    NuclearPropertySpec {
        name: "delayed_neutron_total_fraction",
        dims: Dims::NONE,
        kind: None,
        description: "Total delayed-neutron fraction beta [1]",
    },
    NuclearPropertySpec {
        name: "delayed_neutron_relative_yield",
        dims: Dims::NONE,
        kind: None,
        description: "Relative delayed-neutron group abundance a_i = beta_i / beta [1]",
    },
    NuclearPropertySpec {
        name: "delayed_neutron_group_fraction",
        dims: Dims::NONE,
        kind: None,
        description: "Absolute delayed-neutron group fraction beta_i [1]",
    },
    NuclearPropertySpec {
        name: "delayed_neutron_decay_constant",
        dims: DIMS_RATE,
        kind: None,
        description: "Delayed-neutron precursor group decay constant lambda_i [s^-1]",
    },
    // Core prompt kinetics and fuel-temperature (Doppler) reactivity feedback
    NuclearPropertySpec {
        name: "prompt_neutron_generation_time",
        dims: DIMS_TIME,
        kind: None,
        description: "Prompt-neutron generation time Lambda [s]",
    },
    NuclearPropertySpec {
        name: "effective_delayed_neutron_fraction",
        dims: Dims::NONE,
        kind: None,
        description: "Core effective delayed-neutron fraction beta_eff [1]",
    },
    NuclearPropertySpec {
        name: "fuel_temperature_reactivity_coefficient_linear",
        dims: DIMS_INV_TEMP,
        kind: None,
        description: "Linear Doppler fuel reactivity coefficient d(rho)/dT [K^-1]",
    },
    NuclearPropertySpec {
        name: "fuel_temperature_reactivity_coefficient_logarithmic",
        dims: Dims::NONE,
        kind: None,
        description: "Logarithmic Doppler coefficient alpha in rho(T)-rho(T_ref) = alpha*ln(T/T_ref) [1]",
    },
    NuclearPropertySpec {
        name: "fission_feedback_reference_temperature",
        dims: DIMS_TEMP,
        kind: Some(QuantityKind::AbsoluteTemperature),
        description: "Reference absolute fuel temperature T_ref for Doppler feedback [K]",
    },
    // Fission energy release components (ENDF/B-VIII.0 MF1/MT458)
    NuclearPropertySpec {
        name: "fission_energy_prompt_deposited",
        dims: DIMS_ENERGY,
        kind: None,
        description: "Prompt locally deposited energy per fission EFR+ENP+END+EGP (excludes delayed beta/gamma) [J]",
    },
    NuclearPropertySpec {
        name: "fission_energy_delayed_beta",
        dims: DIMS_ENERGY,
        kind: None,
        description: "ENDF MF1/MT458 delayed-beta energy per fission EB [J]",
    },
    NuclearPropertySpec {
        name: "fission_energy_delayed_gamma",
        dims: DIMS_ENERGY,
        kind: None,
        description: "ENDF MF1/MT458 delayed-gamma energy per fission EGD [J]",
    },
    NuclearPropertySpec {
        name: "fission_energy_delayed_recoverable_mt458",
        dims: DIMS_ENERGY,
        kind: None,
        description: "ENDF MF1/MT458 delayed recoverable energy per fission EB+EGD [J]",
    },
    NuclearPropertySpec {
        name: "fission_energy_escaped_neutrino",
        dims: DIMS_ENERGY,
        kind: None,
        description: "Non-recoverable antineutrino energy per fission ENU [J]",
    },
    NuclearPropertySpec {
        name: "fission_energy_total_recoverable_mt458",
        dims: DIMS_ENERGY,
        kind: None,
        description: "ENDF MF1/MT458 total recoverable energy per fission ER = ET - ENU [J]",
    },
    NuclearPropertySpec {
        name: "fission_energy_total_q_mt458",
        dims: DIMS_ENERGY,
        kind: None,
        description: "ENDF MF1/MT458 total fission Q-value ET including neutrinos [J]",
    },
    NuclearPropertySpec {
        name: "fission_energy_delayed_source_flag",
        dims: Dims::NONE,
        kind: None,
        description: "Delayed-energy owner flag (1 = decay_heat_groups authoritative, 2 = MT458 delayed) [1]",
    },
    // Fission-product decay-heat exponential groups (ANSI/ANS-5.1)
    NuclearPropertySpec {
        name: "decay_heat_group_alpha",
        dims: DIMS_POWER,
        kind: None,
        description: "Decay-heat pulse amplitude alpha_k per fission [W = J/s]",
    },
    NuclearPropertySpec {
        name: "decay_heat_group_lambda",
        dims: DIMS_RATE,
        kind: None,
        description: "Decay-heat exponential group decay constant lambda_k [s^-1]",
    },
    NuclearPropertySpec {
        name: "decay_heat_group_energy_sum",
        dims: DIMS_ENERGY,
        kind: None,
        description: "Integrated delayed decay-heat energy sum(alpha_k / lambda_k) per fission [J]",
    },
    // Fuel fissile inventory
    NuclearPropertySpec {
        name: "u235_mass_enrichment",
        dims: Dims::NONE,
        kind: None,
        description: "U-235 mass fraction of total uranium in fuel [1]",
    },
    NuclearPropertySpec {
        name: "core_total_uranium_mass",
        dims: DIMS_MASS,
        kind: None,
        description: "Total uranium mass inventory in named benchmark core [kg]",
    },
    NuclearPropertySpec {
        name: "core_u235_mass",
        dims: DIMS_MASS,
        kind: None,
        description: "Initial U-235 mass inventory in named benchmark core [kg]",
    },
    NuclearPropertySpec {
        name: "u235_number_density",
        dims: DIMS_NUMBER_DENSITY,
        kind: None,
        description: "Fissile U-235 atomic number density in fuel [m^-3]",
    },
    // Pin-to-coolant thermal conductance interface
    NuclearPropertySpec {
        name: "fuel_clad_gap_conductance",
        dims: DIMS_HTC,
        kind: None,
        description: "Pellet-to-cladding gas-gap thermal conductance h_gap [W/(m^2*K)]",
    },
    NuclearPropertySpec {
        name: "cladding_wall_conductance",
        dims: DIMS_HTC,
        kind: None,
        description: "Cylindrical cladding conduction h_clad = k/(r_co*ln(r_co/r_ci)) referenced to clad OD [W/(m^2*K)]",
    },
    NuclearPropertySpec {
        name: "coolant_film_conductance",
        dims: DIMS_HTC,
        kind: None,
        description: "Clad-to-coolant convective film heat transfer coefficient h_film [W/(m^2*K)]",
    },
    NuclearPropertySpec {
        name: "pin_to_coolant_overall_conductance",
        dims: DIMS_HTC,
        kind: None,
        description: "Overall series pin-to-coolant thermal conductance U referenced to clad OD [W/(m^2*K)]",
    },
    NuclearPropertySpec {
        name: "area-specific-thermal-contact-resistance",
        dims: DIMS_THERMAL_RESISTANCE_AREA,
        kind: None,
        description: "Area-specific overall pin-to-coolant thermal resistance 1/U referenced to clad OD [m^2*K/W]",
    },
];

/// Look up a canonical nuclear property specification by exact name.
#[must_use]
pub fn lookup_nuclear_property(name: &str) -> Option<&'static NuclearPropertySpec> {
    NUCLEAR_PROPERTY_SCHEMA
        .iter()
        .find(|spec| spec.name == name)
}

/// Construct the canonical [`PropertyKey`] for a registered nuclear property name.
#[must_use]
pub fn nuclear_property_key(name: &str) -> Option<PropertyKey> {
    let spec = lookup_nuclear_property(name)?;
    let quantity = match spec.kind {
        Some(kind) => QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static)),
        None => QuantitySpec::dimensional(spec.dims),
    };
    Some(PropertyKey::with_quantity(spec.name, quantity))
}

/// Validate that a [`PropertyKey`] matching a canonical nuclear property name carries
/// the exact required coherent-SI dimensions, semantic kind/form (rejecting unexpected
/// semantic descriptors on dimension-only entries), and no extraneous hardness or
/// tensor context.
///
/// # Errors
/// Returns a static diagnostic if the property name is unregistered or carries
/// mismatched dimensions, semantic kind/form, or tensor/hardness context.
pub fn validate_nuclear_property_key(key: &PropertyKey) -> Result<(), &'static str> {
    let Some(spec) = lookup_nuclear_property(key.name()) else {
        return Err("unregistered nuclear property name");
    };
    if key.dims() != spec.dims {
        return Err("nuclear property dimensions do not match fs-matdb schema");
    }
    let expected_qty = match spec.kind {
        Some(kind) => QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static)),
        None => QuantitySpec::dimensional(spec.dims),
    };
    if key.quantity() != expected_qty {
        return Err("nuclear property semantic quantity kind/form does not match fs-matdb schema");
    }
    if key.hardness_test().is_some()
        || key.elastic_component().is_some()
        || key.strain_component().is_some()
        || key.stress_component().is_some()
    {
        return Err("nuclear property must not carry hardness or tensor component context");
    }
    Ok(())
}
