//! Evidence-bearing material-property resolution at one physical state point.
//!
//! This module is the shared bridge from immutable [`fs_matdb::MaterialCard`]
//! data to executable physics.  A consumer declares exactly which scalar
//! properties it needs, their quantity schemas, and their admissible numerical
//! domains.  Resolution evaluates every property at the same caller-supplied
//! condition point, retains every usage receipt, and publishes one bundle
//! identity.  No material name implies a property and no missing datum is
//! replaced by a representative preset.

use core::fmt;

use fs_blake3::{ContentHash, DomainHasher};
use fs_matdb::{
    ClaimId, ClaimSet, InterfaceSystemCard, MatDbError, MaterialAnswer, MaterialCard,
    MaterialStateId, PropertyKey, PropertyUsageReceiptError, QueryPoint, SelectionPolicy,
    canonical_property_name,
};
use fs_qty::semantic::{AttenuationConvention, QuantityKind, SemanticType, ValueForm};
use fs_qty::{Density, Dims, Pressure, QuantitySpec};

use crate::elastic::OrthotropicElastic;

mod reference_ratios;
pub use reference_ratios::*;

mod fixed_environment;
pub use fixed_environment::{MaterialEnvironmentError, MAX_FIXED_ENVIRONMENT_COORDINATES,
    append_held_environment, query_at_fixed_environment, query_with_source_conventions};

mod isotropic_parameters;
pub use isotropic_parameters::*;

mod linear_interface;
pub use linear_interface::*;

mod shear_layer;
pub use shear_layer::*;

mod sellmeier;
pub use sellmeier::*;

mod spectral_complex_index;
pub use spectral_complex_index::*;

mod spectral_optics;
pub use spectral_optics::*;

mod thermal_expansion;
pub use thermal_expansion::*;
mod hygroscopic_expansion;
pub use hygroscopic_expansion::*;

mod moisture_diffusion;
pub use moisture_diffusion::KirchhoffMoistureDiffusivity;

mod moisture_sorption;
pub use moisture_sorption::MonotoneMoistureSorption;

mod moisture_energy;
pub use moisture_energy::{
    MOISTURE_ISOSTERIC_HEAT_DIMS, MOISTURE_ISOSTERIC_HEAT_PROPERTY, MoistureSorptionEnergy,
};

pub use fs_matdb::{
    CorrelationUnknownReason, ElasticTensorBasis, ElasticTensorComponent, ElasticTensorNotation,
    ElasticTensorOrder, ElasticTensorSymmetry, JointCorrelation, JointUsageReceipt,
    StrainTensorBasis, StrainTensorComponent, StressTensorBasis, StressTensorComponent,
};

/// Identity domain for a complete resolved material state-point bundle.
pub const MATERIAL_STATE_POINT_IDENTITY_DOMAIN: &str = "org.frankensim.fs-material.state-point.v1";
/// Identity domain for a complete resolved ordered-interface property bundle.
pub const INTERFACE_STATE_POINT_IDENTITY_DOMAIN: &str =
    "org.frankensim.fs-material.interface-state-point.v1";
/// Identity domain for material bundles with semantic property requirements.
pub const TYPED_MATERIAL_STATE_POINT_IDENTITY_DOMAIN: &str =
    "org.frankensim.fs-material.state-point.v2";
/// Identity domain for interface bundles with semantic property requirements.
pub const TYPED_INTERFACE_STATE_POINT_IDENTITY_DOMAIN: &str =
    "org.frankensim.fs-material.interface-state-point.v2";
/// Maximum scalar requirements admitted by one bounded resolution.
pub const MAX_MATERIAL_STATE_PROPERTIES: usize = 64;
/// Maximum UTF-8 bytes in one required property name.
pub const MAX_MATERIAL_PROPERTY_NAME_BYTES: usize = 128;

/// Canonical property key for bulk density in kg/m3.
pub const DENSITY_PROPERTY: &str = "density";
/// Canonical property key for isotropic Young's modulus in pascals.
pub const YOUNG_MODULUS_PROPERTY: &str = "young_modulus";
/// Canonical property key for isotropic shear modulus in pascals.
pub const SHEAR_MODULUS_PROPERTY: &str = "shear_modulus";
/// Canonical property key for isotropic bulk modulus in pascals.
pub const BULK_MODULUS_PROPERTY: &str = "bulk_modulus";
/// Canonical property key for isotropic Poisson ratio.
pub const POISSON_RATIO_PROPERTY: &str = "poisson_ratio";
/// Canonical property key for uniaxial yield stress in pascals.
pub const YIELD_STRESS_PROPERTY: &str = "yield_stress";
/// Canonical property key for isotropic linear thermal expansion [1/K].
pub const LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY: &str =
    "linear_thermal_expansion_coefficient";
/// Dimensions of an inverse thermodynamic-temperature interval [1/K].
pub const INVERSE_TEMPERATURE_DIMS: Dims = Dims([0, 0, 0, -1, 0, 0]);
/// Canonical specific heat at constant pressure [J/(kg K)].
pub const SPECIFIC_HEAT_CAPACITY_PROPERTY: &str = "specific_heat_capacity";
/// Canonical isotropic thermal conductivity [W/(m K)].
pub const THERMAL_CONDUCTIVITY_PROPERTY: &str = "thermal_conductivity";
/// Dimensions of specific heat [J/(kg K)].
pub const SPECIFIC_HEAT_CAPACITY_DIMS: Dims = Dims([2, 0, -2, -1, 0, 0]);
/// Dimensions of thermal conductivity [W/(m K)].
pub const THERMAL_CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);
/// Canonical orthotropic Young's-modulus keys along material axes 1, 2, 3.
pub const ORTHOTROPIC_YOUNG_MODULUS_PROPERTIES: [&str; 3] =
    ["young_modulus_1", "young_modulus_2", "young_modulus_3"];
/// Canonical orthotropic major Poisson-ratio keys `(nu12, nu13, nu23)`.
pub const ORTHOTROPIC_POISSON_RATIO_PROPERTIES: [&str; 3] =
    ["poisson_ratio_12", "poisson_ratio_13", "poisson_ratio_23"];
/// Canonical orthotropic shear-modulus keys `(G12, G23, G31)`.
pub const ORTHOTROPIC_SHEAR_MODULUS_PROPERTIES: [&str; 3] =
    ["shear_modulus_12", "shear_modulus_23", "shear_modulus_31"];
/// Fixed visible wavelengths used by the current evidence-bearing complex-IOR
/// bridge [vacuum nm]. The physics value is the sampled constitutive response;
/// this grid is a bounded transport convention, not a material preset.
pub const VISIBLE_COMPLEX_IOR_WAVELENGTHS_NM: [f64; 9] = [
    380.0, 430.0, 480.0, 530.0, 580.0, 630.0, 680.0, 730.0, 780.0,
];
/// Canonical material-card keys for the real part of visible complex index.
pub const VISIBLE_COMPLEX_IOR_ETA_PROPERTIES: [&str; 9] = [
    "optical_eta_380nm",
    "optical_eta_430nm",
    "optical_eta_480nm",
    "optical_eta_530nm",
    "optical_eta_580nm",
    "optical_eta_630nm",
    "optical_eta_680nm",
    "optical_eta_730nm",
    "optical_eta_780nm",
];
/// Canonical material-card keys for the nonnegative extinction coefficient.
pub const VISIBLE_COMPLEX_IOR_K_PROPERTIES: [&str; 9] = [
    "optical_k_380nm",
    "optical_k_430nm",
    "optical_k_480nm",
    "optical_k_530nm",
    "optical_k_580nm",
    "optical_k_630nm",
    "optical_k_680nm",
    "optical_k_730nm",
    "optical_k_780nm",
];
/// Canonical material-card key for the dimensionless Cauchy `A` coefficient.
pub const VISIBLE_DIELECTRIC_CAUCHY_A_PROPERTY: &str = "optical_cauchy_a";
/// Canonical material-card key for the Cauchy `B` coefficient in SI m2.
pub const VISIBLE_DIELECTRIC_CAUCHY_B_M2_PROPERTY: &str = "optical_cauchy_b_m2";
/// Canonical material-card key for the Cauchy `C` coefficient in SI m4.
pub const VISIBLE_DIELECTRIC_CAUCHY_C_M4_PROPERTY: &str = "optical_cauchy_c_m4";
/// Canonical material-card keys for linear-RGB reference transmittance.
pub const VISIBLE_DIELECTRIC_TRANSMITTANCE_PROPERTIES: [&str; 3] = [
    "optical_transmittance_linear_r",
    "optical_transmittance_linear_g",
    "optical_transmittance_linear_b",
];
/// Canonical material-card keys for bulk spectral absorption [1/m] at
/// [`VISIBLE_COMPLEX_IOR_WAVELENGTHS_NM`]. Values attenuate radiance/power as
/// `exp(-alpha * distance_m)`; amplitude-neper and decibel coefficients are
/// different quantity kinds and cannot silently fill these roles.
pub const VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES: [&str; 9] = [
    "optical_absorption_per_m_380nm",
    "optical_absorption_per_m_430nm",
    "optical_absorption_per_m_480nm",
    "optical_absorption_per_m_530nm",
    "optical_absorption_per_m_580nm",
    "optical_absorption_per_m_630nm",
    "optical_absorption_per_m_680nm",
    "optical_absorption_per_m_730nm",
    "optical_absorption_per_m_780nm",
];
/// Exact quantity schema for spectral Beer-Lambert intensity absorption.
pub const VISIBLE_DIELECTRIC_ABSORPTION_QUANTITY: QuantitySpec =
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::Attenuation(AttenuationConvention::PowerNepersPerMetre),
        ValueForm::Static,
    ));

/// Canonical material-card key for the Beer-Lambert reference distance [m].
pub const VISIBLE_DIELECTRIC_REFERENCE_DISTANCE_M_PROPERTY: &str =
    "optical_transmittance_reference_distance_m";
/// Vacuum wavelengths of the tabulated dielectric material response [nm].
pub const VISIBLE_DIELECTRIC_WAVELENGTHS_NM: [f64; 9] = VISIBLE_COMPLEX_IOR_WAVELENGTHS_NM;
/// Absolute phase-index samples for the transmitting dielectric family.
/// Separate keys prevent a conductor's complex-index table from implicitly
/// selecting a transparent boundary model.
pub const VISIBLE_DIELECTRIC_IOR_PROPERTIES: [&str; 9] = [
    "optical_dielectric_eta_380nm",
    "optical_dielectric_eta_430nm",
    "optical_dielectric_eta_480nm",
    "optical_dielectric_eta_530nm",
    "optical_dielectric_eta_580nm",
    "optical_dielectric_eta_630nm",
    "optical_dielectric_eta_680nm",
    "optical_dielectric_eta_730nm",
    "optical_dielectric_eta_780nm",
];
const LENGTH_SQUARED_DIMS: Dims = Dims([2, 0, 0, 0, 0, 0]);
const LENGTH_FOURTH_DIMS: Dims = Dims([4, 0, 0, 0, 0, 0]);

/// Numerical domain a resolved scalar must satisfy before a solver may use it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarAdmissibility {
    /// Any finite scalar is admitted.
    Finite,
    /// The scalar must be strictly greater than zero.
    StrictlyPositive,
    /// The scalar must be greater than or equal to zero.
    NonNegative,
    /// The scalar must lie strictly between two finite ordered endpoints.
    OpenInterval {
        /// Exclusive lower endpoint.
        lower: f64,
        /// Exclusive upper endpoint.
        upper: f64,
    },
}

impl ScalarAdmissibility {
    fn validate(self) -> bool {
        match self {
            Self::Finite | Self::StrictlyPositive | Self::NonNegative => true,
            Self::OpenInterval { lower, upper } => {
                lower.is_finite() && upper.is_finite() && lower < upper
            }
        }
    }

    fn admits(self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        match self {
            Self::Finite => true,
            Self::StrictlyPositive => value > 0.0,
            Self::NonNegative => value >= 0.0,
            Self::OpenInterval { lower, upper } => value > lower && value < upper,
        }
    }

    fn encode(self, hasher: &mut DomainHasher) {
        match self {
            Self::Finite => hasher.update(&[0]),
            Self::StrictlyPositive => hasher.update(&[1]),
            Self::NonNegative => hasher.update(&[2]),
            Self::OpenInterval { lower, upper } => {
                hasher.update(&[3]);
                hasher.update(&lower.to_bits().to_le_bytes());
                hasher.update(&upper.to_bits().to_le_bytes());
            }
        }
    }
}

/// One solver-declared scalar property requirement.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarPropertyRequirement {
    name: String,
    quantity: QuantitySpec,
    hardness_test: Option<Box<fs_matdb::HardnessTestContext>>,
    elastic_component: Option<ElasticTensorComponent>,
    strain_component: Option<StrainTensorComponent>,
    stress_component: Option<StressTensorComponent>,
    admissibility: ScalarAdmissibility,
}

impl ScalarPropertyRequirement {
    /// Construct one bounded property requirement.
    pub fn try_new(
        name: impl Into<String>,
        dims: Dims,
        admissibility: ScalarAdmissibility,
    ) -> Result<Self, MaterialStatePointError> {
        Self::try_with_quantity(name, QuantitySpec::dimensional(dims), admissibility)
    }

    /// Require the exact dimensions, quantity kind and value form. A
    /// dimension-only requirement is explicit missing-kind information,
    /// never permission to erase a semantic claim's convention.
    pub fn try_with_quantity(
        name: impl Into<String>,
        quantity: QuantitySpec,
        admissibility: ScalarAdmissibility,
    ) -> Result<Self, MaterialStatePointError> {
        let name = name.into();
        if name.trim().is_empty() || name.len() > MAX_MATERIAL_PROPERTY_NAME_BYTES {
            return Err(MaterialStatePointError::InvalidRequirement {
                property: name,
                reason: "property name must be nonblank and within its byte cap",
            });
        }
        if !admissibility.validate() {
            return Err(MaterialStatePointError::InvalidRequirement {
                property: name,
                reason: "scalar admissibility domain is malformed",
            });
        }
        Ok(Self {
            name,
            quantity,
            hardness_test: None,
            elastic_component: None,
            strain_component: None,
            stress_component: None,
            admissibility,
        })
    }

    /// Require the complete material property key, including a source-declared
    /// hardness test when present. The existing key remains the context owner.
    pub fn try_with_key(
        key: &PropertyKey,
        admissibility: ScalarAdmissibility,
    ) -> Result<Self, MaterialStatePointError> {
        let mut requirement = Self::try_with_quantity(key.name(), key.quantity(), admissibility)?;
        requirement.hardness_test = key.hardness_test().cloned().map(Box::new);
        requirement.elastic_component = key.elastic_component();
        requirement.strain_component = key.strain_component();
        requirement.stress_component = key.stress_component();
        Ok(requirement)
    }

    /// Exact apparatus/protocol/specimen context requested by the operator.
    #[must_use]
    pub fn hardness_test(&self) -> Option<&fs_matdb::HardnessTestContext> {
        self.hardness_test.as_deref()
    }

    /// Exact source tensor coordinates required by the consumer.
    #[must_use]
    pub const fn elastic_component(&self) -> Option<ElasticTensorComponent> {
        self.elastic_component
    }

    /// Exact symmetric strain coordinate requested by the consumer.
    #[must_use]
    pub const fn strain_component(&self) -> Option<StrainTensorComponent> {
        self.strain_component
    }

    /// Exact symmetric stress coordinate requested by the consumer.
    #[must_use]
    pub const fn stress_component(&self) -> Option<StressTensorComponent> {
        self.stress_component
    }

    fn matches_key(&self, key: &PropertyKey) -> bool {
        self.name == key.name()
            && self.quantity == key.quantity()
            && self.hardness_test() == key.hardness_test()
            && self.elastic_component == key.elastic_component()
            && self.strain_component == key.strain_component()
            && self.stress_component == key.stress_component()
    }

    /// Exact property key queried from the material card.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Dimensions required by the consuming physics operator.
    #[must_use]
    pub const fn dims(&self) -> Dims {
        self.quantity.dims()
    }

    /// Exact quantity schema required by the consuming operator.
    #[must_use]
    pub const fn quantity(&self) -> QuantitySpec {
        self.quantity
    }

    /// Numerical domain required by the consuming physics operator.
    #[must_use]
    pub const fn admissibility(&self) -> ScalarAdmissibility {
        self.admissibility
    }
}

/// Explicit claim-selection decision applied to a property query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MaterialPropertySelection {
    /// Exactly one in-domain claim must exist.
    SingleClaimOnly,
    /// Prefer an observation-backed claim, but still refuse a surviving tie.
    PreferObservationBacked,
    /// Use one caller-pinned immutable claim identity for every named property.
    /// The plan must cover the requirement set exactly; omissions and foreign
    /// property names refuse before any result is published.
    /// Repeated names require distinct claims whose complete keys match the
    /// corresponding tensor coefficients or test contexts.
    PinnedByProperty(Vec<(String, ClaimId)>),
}

/// One property value and the complete matdb evidence/usage receipt behind it.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedScalarProperty {
    requirement: ScalarPropertyRequirement,
    answer: MaterialAnswer,
    // Captured at portable admission. The retained answer is immutable.
    receipt_identity: ContentHash,
    // Derived only from the exact selected claim, already bound by the receipt
    // and card identities. A sampled value alone cannot establish these axes.
    source_axes: Vec<(String, Dims)>,
}

/// Shared source-domain policy for mechanical laws held at fixed external
/// conditions. Evolving strain, stress, rates and field coordinates need their
/// own physical owner; matching dimensions alone never freezes those roles.
/// This classifies one coordinate only; the source owner must still admit
/// complete typed queries, validity domains and any required path support.
pub fn is_fixed_external_coordinate(
    axis: &str,
    quantity: Option<QuantitySpec>,
    value: Option<f64>,
) -> bool {
    let Some(value) = value.filter(|value| value.is_finite()) else {
        return false;
    };
    let semantic = quantity.and_then(QuantitySpec::semantic_type);
    let static_external = semantic.is_some_and(|ty| {
        ty.form() == ValueForm::Static
            && matches!(
                ty.kind(),
                QuantityKind::AbsoluteTemperature
                    | QuantityKind::Pressure
                    | QuantityKind::Composition(_)
                    | QuantityKind::Moisture(_)
                    | QuantityKind::MassConcentration
                    | QuantityKind::AmountConcentration
            )
            && (ty.kind() != QuantityKind::AbsoluteTemperature || value > 0.0)
    });
    let legacy_temperature = axis == "T"
        && semantic.is_none()
        && (quantity.is_none()
            || quantity == Some(QuantitySpec::dimensional(fs_qty::Temperature::DIMS)))
        && value > 0.0;
    static_external || legacy_temperature
}

impl ResolvedScalarProperty {
    /// Requirement that this answer satisfied.
    #[must_use]
    pub const fn requirement(&self) -> &ScalarPropertyRequirement {
        &self.requirement
    }

    /// Resolved SI scalar.
    #[must_use]
    pub fn value_si(&self) -> f64 {
        self.answer.evidence.value.value
    }

    /// Complete evidence and usage receipt from fs-matdb.
    #[must_use]
    pub const fn answer(&self) -> &MaterialAnswer {
        &self.answer
    }

    /// Independent coordinates of the selected source model, in source order.
    /// Applicability coordinates without a declared value dependence are not
    /// included. An evaluated surface remains a two-axis law, even at a vertex.
    #[must_use]
    pub fn source_axes(&self) -> &[(String, Dims)] {
        &self.source_axes
    }

    /// Admission shared by source-bound mechanical and thermal owners, in this
    /// crate and in fs-couple's native thermal expansion.
    /// The optional temperature owner excludes any second temperature axis.
    /// Frequency may describe applicability only when explicitly requested;
    /// the caller must still check its static/relaxed frequency coverage.
    #[must_use]
    pub fn has_only_fixed_external_conditions(
        &self,
        temperature_axis: Option<&str>,
        allow_frequency_applicability: bool,
    ) -> bool {
        self.fixed_external_support(temperature_axis, allow_frequency_applicability, false)
    }

    /// Whether `axis` is a provenance or applicability flag that the source
    /// holds rather than a physical coordinate: the selected claim's validity
    /// bounds it to one value, the claim's value does not depend on it, the
    /// validity declares it exactly dimensionless (an untyped bound has no
    /// known dimension) and the query gives it a finite value, which fs-matdb
    /// already checked against the bound. `engineering_reference_model = 1`
    /// on a seed card is one; a dimensionless range, such as a phase fraction
    /// over [0, 1], is not. The thermal owner
    /// (`ThermalMaterialPoint::admit_static`) holds such a flag the same way.
    fn is_held_flag(&self, axis: &str) -> bool {
        let receipt = &self.answer.receipt;
        let validity = &self.answer.evidence.model.validity;
        !self.source_axes.iter().any(|(source, _)| source == axis)
            && validity
                .bound(axis)
                .is_some_and(|(low, high)| high - low == 0.0)
            && validity.axis_quantities().get(axis)
                == Some(&QuantitySpec::dimensional(Dims([0; 6])))
            && receipt
                .query_point
                .iter()
                .find(|(name, _)| name == axis)
                .is_some_and(|(_, value)| value.is_finite())
    }

    /// [`Self::has_only_fixed_external_conditions`], and with `held_flags`
    /// also admitting every validity coordinate that [`Self::is_held_flag`]
    /// names. Finite-band optical tables and static electrical consumers
    /// opt in. The public fixed-condition predicates keep the strict rule.
    pub(crate) fn fixed_external_support(
        &self,
        temperature_axis: Option<&str>,
        allow_frequency_applicability: bool,
        held_flags: bool,
    ) -> bool {
        if self.source_axes.is_empty()
            && self.answer.receipt.decision != fs_matdb::EvaluationDecision::ConstantWithinValidity
        {
            return false;
        }
        let receipt = &self.answer.receipt;
        let supported = |axis: &str, dims: Option<Dims>| {
            let quantity = receipt.axis_quantities.get(axis).copied();
            let value = receipt
                .query_point
                .iter()
                .find(|(name, _)| name == axis)
                .map(|(_, value)| *value);
            if let Some(owner) = temperature_axis {
                if axis == owner {
                    let absolute = QuantitySpec::semantic(SemanticType::new(
                        QuantityKind::AbsoluteTemperature,
                        ValueForm::Static,
                    ));
                    return value.is_some_and(|v| v.is_finite() && v > 0.0)
                        && dims.is_none_or(|d| d == fs_qty::Temperature::DIMS)
                        && quantity.is_none_or(|q| {
                            q == absolute
                                || q == QuantitySpec::dimensional(fs_qty::Temperature::DIMS)
                        });
                }
                if dims == Some(fs_qty::Temperature::DIMS)
                    || quantity.is_some_and(|q| q.dims() == fs_qty::Temperature::DIMS)
                    || axis == "T" && quantity.is_none()
                {
                    return false;
                }
            }
            is_fixed_external_coordinate(axis, quantity, value)
                && dims.is_none_or(|d| {
                    quantity.map_or(axis == "T" && d == fs_qty::Temperature::DIMS, |q| {
                        q.dims() == d
                    })
                })
        };
        if !self
            .source_axes
            .iter()
            .all(|(axis, dims)| supported(axis, Some(*dims)))
        {
            return false;
        }
        self.answer
            .evidence
            .model
            .validity
            .bounds()
            .keys()
            .all(|axis| {
                if supported(axis, None) || held_flags && self.is_held_flag(axis) {
                    return true;
                }
                let quantity = receipt.axis_quantities.get(axis).copied();
                let semantic = quantity.and_then(QuantitySpec::semantic_type);
                let static_frequency = semantic.is_some_and(|ty| {
                    ty.form() == ValueForm::Static
                        && matches!(ty.kind(), QuantityKind::Frequency(_))
                }) || axis == "omega"
                    && quantity
                        .is_none_or(|q| q == QuantitySpec::dimensional(fs_qty::Frequency::DIMS));
                allow_frequency_applicability
                    && static_frequency
                    && !self.source_axes.iter().any(|(source, _)| source == axis)
            })
    }

    /// Whether this source is a static scalar at the complete resolved context.
    ///
    /// Every declared value axis and applicability bound must describe fixed
    /// absolute temperature, pressure, composition, moisture, mass concentration
    /// or amount concentration. External roles require explicit static quantity
    /// semantics, except the legacy absolute-temperature coordinate `T`.
    /// Field, frequency, strain, stress and rate dependence or restrictions refuse,
    /// including applicability-only restrictions on a constant scalar.
    ///
    /// This classifies one source snapshot; it neither proves support between
    /// queries nor evolves a physical coordinate. Consumers must hold this
    /// context fixed or explicitly account for the work, entropy and history
    /// associated with changing a coefficient. Original source axes and receipts
    /// are retained; no new constitutive claim is inferred.
    #[must_use]
    pub fn is_static_at_fixed_external_conditions(&self) -> bool {
        self.has_only_fixed_external_conditions(None, false)
    }

    /// Whether this is a constant mechanical coefficient at a held environment.
    ///
    /// Uses the same explicit fixed-external policy as
    /// `is_static_at_fixed_external_conditions`, allowing a frequency coordinate
    /// only as applicability. A source value depending on frequency, strain,
    /// stress, rate or field still refuses. Typed temperature, pressure,
    /// composition, moisture and concentration can describe curves or surfaces;
    /// every coordinate remains fixed at the original resolved state.
    ///
    /// The consumer must intersect `angular_frequency_band_rad_s` for all
    /// selected coefficients and admit its actual frequencies. This predicate
    /// neither turns a sampled spectrum into a broadband law nor updates a
    /// coefficient during evolution. Source models and receipts are unchanged.
    #[must_use]
    pub fn is_constant_at_fixed_environment(&self) -> bool {
        self.has_only_fixed_external_conditions(None, true)
    }

    /// Admit one explicitly evolved coordinate and otherwise fixed external context.
    ///
    /// The owned coordinate must be present with the EXACT declared quantity and
    /// a finite value. Every other response axis and applicability bound uses the
    /// same canonical fixed-external policy as
    /// [`Self::is_static_at_fixed_external_conditions`]: static temperature,
    /// pressure, composition, moisture or concentration, with only the existing
    /// legacy `T` exception. Response dimensions must match their descriptors.
    /// A scalar still needs validity-wide constant support.
    ///
    /// This classifies source support, not a physical evolution law. The caller
    /// must actually evolve the named coordinate, hold all other conditions
    /// fixed, and retain the original source/selection during runtime queries.
    /// It does not broaden `is_static_at_fixed_external_conditions` or admit
    /// unowned frequency, strain, stress, field or rate dependence.
    #[must_use]
    pub fn has_only_owned_and_fixed_external_conditions(
        &self,
        owned_axis: &str,
        owned_quantity: QuantitySpec,
    ) -> bool {
        self.has_only_owned_coordinates_and_fixed_external_conditions(&[(
            owned_axis,
            owned_quantity,
        )])
    }

    /// Admit several coordinates evolved by the SAME physical owner, retaining
    /// the single-coordinate method's exact quantity and fixed-external policy.
    /// Duplicate names, absent/untyped coordinates, and every unowned response
    /// or applicability axis refuse. This supplies no evolution or closure law.
    #[must_use]
    pub fn has_only_owned_coordinates_and_fixed_external_conditions(
        &self,
        owned: &[(&str, QuantitySpec)],
    ) -> bool {
        self.owned_coordinate_support(owned, false)
    }

    /// [`Self::has_only_owned_coordinates_and_fixed_external_conditions`], and
    /// with `held_flags` also admitting every validity coordinate that
    /// [`Self::is_held_flag`] names.
    pub(crate) fn owned_coordinate_support(
        &self,
        owned: &[(&str, QuantitySpec)],
        held_flags: bool,
    ) -> bool {
        if self.source_axes.is_empty()
            && self.answer.receipt.decision != fs_matdb::EvaluationDecision::ConstantWithinValidity
        {
            return false;
        }
        let receipt = &self.answer.receipt;
        let value = |axis: &str| {
            receipt
                .query_point
                .iter()
                .find(|(name, _)| name == axis)
                .map(|(_, value)| *value)
        };
        if owned.iter().enumerate().any(|(index, (axis, quantity))| {
            receipt.axis_quantities.get(*axis) != Some(quantity)
                || !value(axis).is_some_and(f64::is_finite)
                || owned[..index].iter().any(|(other, _)| other == axis)
        }) {
            return false;
        }
        let supported = |axis: &str, dims: Option<Dims>| {
            if let Some((_, quantity)) = owned.iter().find(|(name, _)| *name == axis) {
                return dims.is_none_or(|d| d == quantity.dims());
            }
            let quantity = receipt.axis_quantities.get(axis).copied();
            is_fixed_external_coordinate(axis, quantity, value(axis))
                && dims.is_none_or(|d| {
                    quantity.map_or(axis == "T" && d == fs_qty::Temperature::DIMS, |q| {
                        q.dims() == d
                    })
                })
        };
        self.source_axes
            .iter()
            .all(|(axis, dims)| supported(axis, Some(*dims)))
            && self
                .answer
                .evidence
                .model
                .validity
                .bounds()
                .keys()
                .all(|axis| supported(axis, None) || held_flags && self.is_held_flag(axis))
    }

    /// Whether this source supplies a constant coefficient when temperature is
    /// held at the resolved state. Accepts validity-wide scalar constants or
    /// positive absolute-temperature curves. A semantic AbsoluteTemperature/Static
    /// descriptor identifies a temperature axis under any source name; legacy
    /// untyped or purely dimensional temperature coordinates require the name T.
    /// Other curves and multiaxis surfaces are not frozen.
    ///
    /// This classifies the declared source model, not its physical accuracy.
    /// The consumer must still intersect all coefficient applicability domains
    /// and check its actual frequencies. Receipts retain the original sampled
    /// or interpolated decision; no broadband measurement is inferred.
    #[must_use]
    pub fn is_constant_at_fixed_temperature(&self) -> bool {
        use fs_matdb::EvaluationDecision;
        if self.source_axes.is_empty() {
            return self.answer.receipt.decision == EvaluationDecision::ConstantWithinValidity;
        }
        let [(axis, dims)] = self.source_axes.as_slice() else {
            return false;
        };
        if *dims != fs_qty::Temperature::DIMS
            || !matches!(
                self.answer.receipt.decision,
                EvaluationDecision::ExactTabulated { .. } | EvaluationDecision::LinearInside { .. }
            )
        {
            return false;
        }
        let receipt = &self.answer.receipt;
        let temperature_axis = match receipt.axis_quantities.get(axis) {
            Some(quantity) => {
                *quantity
                    == QuantitySpec::semantic(SemanticType::new(
                        QuantityKind::AbsoluteTemperature,
                        ValueForm::Static,
                    ))
                    || axis == "T"
                        && *quantity == QuantitySpec::dimensional(fs_qty::Temperature::DIMS)
            }
            None => axis == "T",
        };
        temperature_axis
            && receipt
                .query_point
                .iter()
                .any(|(name, value)| name == axis && value.is_finite() && *value > 0.0)
    }

    /// Frequency applicability of the selected claim, expressed in rad/s.
    ///
    /// The query must identify at most one frequency coordinate: a semantic
    /// `Frequency/Static` axis under any name, or legacy `omega` [rad/s]. Cyclic
    /// frequency is converted with `omega = 2*pi*f`; source receipts and domains
    /// are unchanged. Other state coordinates remain at the resolved point.
    /// `None` means the claim does not constrain that frequency coordinate.
    ///
    /// # Errors
    /// Multiple frequency coordinates are ambiguous without a consumer-owned
    /// axis mapping. Non-frequency semantics on `omega`, unsupported value forms,
    /// negative bounds or unrepresentable converted bounds also refuse. This is
    /// a nominal SI conversion, not an interval enclosure or physical validation.
    pub fn angular_frequency_band_rad_s(
        &self,
    ) -> Result<Option<(f64, f64)>, MaterialStatePointError> {
        use fs_qty::semantic::FrequencyConvention;
        let receipt = &self.answer.receipt;
        let mut frequency_axis = None;
        for (axis, _) in &receipt.query_point {
            let quantity = receipt.axis_quantities.get(axis).copied();
            let semantic = quantity.and_then(QuantitySpec::semantic_type);
            let convention = match semantic.map(SemanticType::kind) {
                Some(QuantityKind::Frequency(convention)) => {
                    if semantic.is_some_and(|ty| ty.form() != ValueForm::Static) {
                        return Err(MaterialStatePointError::InvalidDerived {
                            quantity: "frequency applicability requires a static frequency coordinate",
                        });
                    }
                    convention
                }
                _ if axis == "omega"
                    && quantity.is_none_or(|q| {
                        q == QuantitySpec::dimensional(fs_qty::Frequency::DIMS)
                    }) =>
                {
                    FrequencyConvention::Angular
                }
                _ if axis == "omega" => {
                    return Err(MaterialStatePointError::InvalidDerived {
                        quantity: "omega applicability has incompatible quantity semantics",
                    });
                }
                _ => continue,
            };
            if frequency_axis.replace((axis, convention)).is_some() {
                return Err(MaterialStatePointError::InvalidDerived {
                    quantity: "loss applicability requires one unambiguous frequency coordinate",
                });
            }
        }
        let Some((axis, convention)) = frequency_axis else {
            return Ok(None);
        };
        let Some((lo, hi)) = self.answer.evidence.model.validity.bound(axis) else {
            return Ok(None);
        };
        let scale = match convention {
            FrequencyConvention::Angular => 1.0,
            FrequencyConvention::Cyclic => core::f64::consts::TAU,
        };
        let (lo, hi) = (scale * lo, scale * hi);
        if !(lo.is_finite() && hi.is_finite() && lo >= 0.0 && hi >= lo) {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "frequency applicability cannot form a finite nonnegative rad/s band",
            });
        }
        Ok(Some((lo, hi)))
    }
}

/// Canonically ordered property bundle for one named material and state point.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedMaterialStatePoint {
    material: MaterialStateId,
    card_identity: ContentHash,
    query_point: Vec<(String, f64)>,
    properties: Vec<ResolvedScalarProperty>,
    identity: ContentHash,
}

/// Canonically ordered property bundle for one immutable ordered interface.
///
/// Interface properties are deliberately separate from bulk material
/// properties: friction, adhesion, conductance, and wear depend on both
/// surfaces, their texture frames, medium, environment, and history. The
/// complete [`InterfaceSystemCard`] identity binds those conditions.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedInterfaceStatePoint {
    card_identity: ContentHash,
    surface_materials: [MaterialStateId; 2],
    query_point: Vec<(String, f64)>,
    properties: Vec<ResolvedScalarProperty>,
    identity: ContentHash,
}

impl ResolvedInterfaceStatePoint {
    /// Immutable ordered-interface card identity.
    #[must_use]
    pub const fn card_identity(&self) -> ContentHash {
        self.card_identity
    }

    /// Bulk material-state identities in ordered surface roles.
    #[must_use]
    pub const fn surface_materials(&self) -> &[MaterialStateId; 2] {
        &self.surface_materials
    }

    /// Canonically ordered physical condition coordinates.
    #[must_use]
    pub fn query_point(&self) -> &[(String, f64)] {
        &self.query_point
    }

    /// Exact axis descriptors retained by every member receipt and transitively
    /// bound into this bundle's identity. The bundle always has a member.
    #[must_use]
    pub fn axis_quantities(&self) -> &std::collections::BTreeMap<String, QuantitySpec> {
        &self.properties[0].answer.receipt.axis_quantities
    }

    /// Reconstruct the complete interface query with its original axis meanings.
    #[must_use]
    pub fn query(&self) -> QueryPoint {
        resolved_query(&self.query_point, self.axis_quantities())
    }

    /// Refresh every interface property together from the SAME ordered surface
    /// card and exact selected claims. Temperature, pressure, gap and other
    /// declared coordinates may change together; their names and quantity
    /// conventions cannot change. Missing support in any property refuses the
    /// entire candidate, without switching sources or mutating the old state.
    ///
    /// This evaluates a physical endpoint, not wear/history evolution, a source
    /// substitution, or support along the path between the two points.
    pub fn at_query_point(
        &self,
        card: &InterfaceSystemCard,
        point: &QueryPoint,
    ) -> Result<Self, MaterialStatePointError> {
        if card.content_hash() != self.card_identity {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "interface refresh requires the original ordered surface card",
            });
        }
        require_refresh_coordinates(&self.query_point, self.axis_quantities(), point)?;
        let (requirements, selection) = refresh_requirements(&self.properties);
        resolve_interface_state_point(card, point, &requirements, selection)
    }

    /// Look up one state coordinate by exact axis name.
    #[must_use]
    pub fn state_coordinate(&self, axis: &str) -> Option<f64> {
        self.query_point
            .binary_search_by(|(name, _)| name.as_str().cmp(axis))
            .ok()
            .map(|index| self.query_point[index].1)
    }

    /// Canonically ordered resolved interface properties.
    #[must_use]
    pub fn properties(&self) -> &[ResolvedScalarProperty] {
        &self.properties
    }

    /// Fetch a uniquely named property; ambiguous names return `None`.
    #[must_use]
    pub fn property(&self, name: &str) -> Option<&ResolvedScalarProperty> {
        unique_named_property(&self.properties, name)
    }

    /// Fetch one resolved property by its complete quantity and source context.
    #[must_use]
    pub fn property_by_key(&self, key: &PropertyKey) -> Option<&ResolvedScalarProperty> {
        self.properties
            .iter()
            .find(|p| p.requirement.matches_key(key))
    }

    /// Identity binding the complete card, state point, requirements, values,
    /// and property-use receipts.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }
}

impl ResolvedMaterialStatePoint {
    /// Named chemistry/phase/process/revision resolved by this bundle.
    #[must_use]
    pub const fn material(&self) -> &MaterialStateId {
        &self.material
    }

    /// Immutable material-card identity.
    #[must_use]
    pub const fn card_identity(&self) -> ContentHash {
        self.card_identity
    }

    /// Canonically ordered physical condition coordinates.
    #[must_use]
    pub fn query_point(&self) -> &[(String, f64)] {
        &self.query_point
    }

    /// Look up one state coordinate by exact axis name.
    #[must_use]
    pub fn state_coordinate(&self, axis: &str) -> Option<f64> {
        self.query_point
            .binary_search_by(|(name, _)| name.as_str().cmp(axis))
            .ok()
            .map(|index| self.query_point[index].1)
    }

    /// Exact coordinate conventions, shared by all member receipts.
    #[must_use]
    pub fn axis_quantities(&self) -> &std::collections::BTreeMap<String, QuantitySpec> {
        &self.properties[0].answer.receipt.axis_quantities
    }

    /// Reconstruct the complete physical query, retaining every axis convention.
    /// Callers may change coordinate values with `QueryPoint::with` and pass the
    /// result to [`Self::at_query_point`] without rebuilding property requirements.
    #[must_use]
    pub fn query(&self) -> QueryPoint {
        resolved_query(&self.query_point, self.axis_quantities())
    }

    /// Re-evaluate this entire bundle at a new physical state using the SAME
    /// immutable material card, complete property keys and exact source claims.
    ///
    /// All coordinate values may change together: temperature, pressure,
    /// moisture, strain rate or any other declared source axis. Axis names and
    /// quantity conventions must remain identical; this operation neither
    /// converts units nor infers omitted conditions. Source validity and the
    /// original consumer admissibility apply to EVERY property at the new point.
    ///
    /// The selected claims remain pinned even if another claim becomes usable.
    /// This evaluates an endpoint, not a constitutive-history update, phase
    /// change, source switch, or guarantee of support along the intervening path.
    ///
    /// # Errors
    /// Refuses a different card, changed coordinate schema, or any property
    /// query/admissibility failure. No partially refreshed state is returned and
    /// the original bundle, source receipts and physical state remain unchanged.
    pub fn at_query_point(
        &self,
        card: &MaterialCard,
        point: &QueryPoint,
    ) -> Result<Self, MaterialStatePointError> {
        if card.content_hash() != self.card_identity {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "material refresh requires the original immutable card",
            });
        }
        require_refresh_coordinates(&self.query_point, self.axis_quantities(), point)?;
        let (requirements, selection) = refresh_requirements(&self.properties);
        resolve_material_state_point(card, point, &requirements, selection)
    }

    /// Add disjoint source requirements at this exact state without re-querying
    /// or reselecting any original property. Every existing usage receipt and
    /// consumer requirement is retained verbatim in the expanded bundle.
    ///
    /// The same immutable card, complete typed query, bounded property count,
    /// unique complete keys and ordinary material admission remain mandatory.
    /// A failure returns no partially extended state.
    pub fn with_additional_requirements(
        &self,
        card: &MaterialCard,
        requirements: &[ScalarPropertyRequirement],
        selection: MaterialPropertySelection,
    ) -> Result<Self, MaterialStatePointError> {
        if card.content_hash() != self.card_identity {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "material extension requires the original immutable card",
            });
        }
        if requirements.is_empty() { return Ok(self.clone()); }
        let count = self.properties.len().saturating_add(requirements.len());
        if count > MAX_MATERIAL_STATE_PROPERTIES {
            return Err(MaterialStatePointError::RequirementCount {
                observed: count, maximum: MAX_MATERIAL_STATE_PROPERTIES,
            });
        }
        let all_requirements: Vec<_> = self.properties.iter().map(|p|p.requirement.clone())
            .chain(requirements.iter().cloned()).collect();
        scalar_property_queries(&all_requirements)?;
        let additional = resolve_material_state_point(card, &self.query(), requirements, selection)?;
        if additional.axis_quantities() != self.axis_quantities() {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "material extension must retain the original coordinate schema",
            });
        }
        let mut properties = self.properties.clone();
        properties.extend(additional.properties);
        properties.sort_by(|a,b|a.requirement.name.cmp(&b.requirement.name)
            .then_with(||a.answer.receipt.selected.cmp(&b.answer.receipt.selected)));
        let identity = resolved_identity(MATERIAL_STATE_POINT_IDENTITY_DOMAIN,
            TYPED_MATERIAL_STATE_POINT_IDENTITY_DOMAIN, self.card_identity,
            &self.query_point, &properties);
        Ok(Self { material: self.material.clone(), card_identity: self.card_identity,
            query_point: self.query_point.clone(), properties, identity })
    }

    /// Canonically ordered resolved properties.
    #[must_use]
    pub fn properties(&self) -> &[ResolvedScalarProperty] {
        &self.properties
    }

    /// Identity binding the card, state point, requirements, values, and receipts.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }

    /// Fetch a uniquely named property; ambiguous names return `None`.
    #[must_use]
    pub fn property(&self, name: &str) -> Option<&ResolvedScalarProperty> {
        unique_named_property(&self.properties, name)
    }

    /// Fetch one resolved property by its complete quantity and source context.
    #[must_use]
    pub fn property_by_key(&self, key: &PropertyKey) -> Option<&ResolvedScalarProperty> {
        self.properties
            .iter()
            .find(|p| p.requirement.matches_key(key))
    }
}

fn resolved_query(
    coordinates: &[(String, f64)],
    quantities: &std::collections::BTreeMap<String, QuantitySpec>,
) -> QueryPoint {
    let mut point = QueryPoint::new();
    for (axis, value) in coordinates {
        point = match quantities.get(axis) {
            Some(&quantity) => point.with_quantity(axis, quantity, *value),
            None => point.with(axis, *value),
        }
        .expect("resolved coordinates have already been admitted");
    }
    point
}

fn require_refresh_coordinates(
    coordinates: &[(String, f64)],
    quantities: &std::collections::BTreeMap<String, QuantitySpec>,
    point: &QueryPoint,
) -> Result<(), MaterialStatePointError> {
    if point.axis_quantities() != quantities
        || !point.axes().keys().eq(coordinates.iter().map(|(axis, _)| axis))
    {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "state refresh must retain every coordinate name and quantity convention",
        });
    }
    Ok(())
}

fn refresh_requirements(
    properties: &[ResolvedScalarProperty],
) -> (Vec<ScalarPropertyRequirement>, MaterialPropertySelection) {
    let requirements = properties.iter().map(|p| p.requirement.clone()).collect();
    let pins = properties.iter().map(|p| {
        (p.requirement.name.clone(), p.answer.receipt.selected)
    }).collect();
    (requirements, MaterialPropertySelection::PinnedByProperty(pins))
}

fn unique_named_property<'a>(
    properties: &'a [ResolvedScalarProperty],
    name: &str,
) -> Option<&'a ResolvedScalarProperty> {
    let name = canonical_property_name(name);
    let mut named = properties
        .iter()
        .filter(|p| canonical_property_name(&p.requirement.name) == name);
    let property = named.next()?;
    if named.next().is_some() {
        None
    } else {
        Some(property)
    }
}

/// Resolve a bounded set of scalar properties from one immutable material card.
///
/// Every property is evaluated at the same `point`. Requirements are
/// canonicalized by name and selected claim, so caller ordering cannot move
/// the bundle identity, including for distinct same-name tensor coefficients.
/// Missing, ambiguous, out-of-domain, dimensionally wrong, or numerically
/// inadmissible properties refuse the complete bundle; no partial state is
/// published.
pub fn resolve_material_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    requirements: &[ScalarPropertyRequirement],
    selection: MaterialPropertySelection,
) -> Result<ResolvedMaterialStatePoint, MaterialStatePointError> {
    let (query_point, properties) =
        resolve_scalar_property_set(card.claims(), point, requirements, selection)?;
    let card_identity = card.content_hash();
    let identity = resolved_identity(
        MATERIAL_STATE_POINT_IDENTITY_DOMAIN,
        TYPED_MATERIAL_STATE_POINT_IDENTITY_DOMAIN,
        card_identity,
        &query_point,
        &properties,
    );
    Ok(ResolvedMaterialStatePoint {
        material: card.id().clone(),
        card_identity,
        query_point,
        properties,
        identity,
    })
}

/// Resolve a bounded set of scalar properties from one immutable ordered
/// interface card at one complete physical state point.
///
/// This applies the same atomic, dimension-checked, receipt-preserving query
/// contract as [`resolve_material_state_point`], while binding the result to
/// both surface roles, texture frames, medium, environment, and history via
/// the interface-card content identity.
pub fn resolve_interface_state_point(
    card: &InterfaceSystemCard,
    point: &QueryPoint,
    requirements: &[ScalarPropertyRequirement],
    selection: MaterialPropertySelection,
) -> Result<ResolvedInterfaceStatePoint, MaterialStatePointError> {
    let (query_point, properties) =
        resolve_scalar_property_set(card.claims(), point, requirements, selection)?;
    let card_identity = card.content_hash();
    let identity = resolved_identity(
        INTERFACE_STATE_POINT_IDENTITY_DOMAIN,
        TYPED_INTERFACE_STATE_POINT_IDENTITY_DOMAIN,
        card_identity,
        &query_point,
        &properties,
    );
    Ok(ResolvedInterfaceStatePoint {
        card_identity,
        surface_materials: [
            card.surface_a().material.clone(),
            card.surface_b().material.clone(),
        ],
        query_point,
        properties,
        identity,
    })
}

type ResolvedScalarPropertySet = (Vec<(String, f64)>, Vec<ResolvedScalarProperty>);

enum ScalarQuerySelection {
    Policy(SelectionPolicy),
    Pinned(Vec<ClaimId>),
}

fn resolve_scalar_property_set(
    claims: &ClaimSet,
    point: &QueryPoint,
    requirements: &[ScalarPropertyRequirement],
    selection: MaterialPropertySelection,
) -> Result<ResolvedScalarPropertySet, MaterialStatePointError> {
    if requirements.is_empty() || requirements.len() > MAX_MATERIAL_STATE_PROPERTIES {
        return Err(MaterialStatePointError::RequirementCount {
            observed: requirements.len(),
            maximum: MAX_MATERIAL_STATE_PROPERTIES,
        });
    }
    let queries = scalar_property_queries(requirements)?;
    let selection = scalar_query_selection(claims, &queries, selection)?;

    let mut properties = Vec::with_capacity(requirements.len());
    for (index, (requirement, key)) in queries.into_iter().enumerate() {
        let answer = match &selection {
            ScalarQuerySelection::Policy(policy) => claims.query_typed(&key, point, *policy),
            ScalarQuerySelection::Pinned(pins) => {
                claims.query_pinned_typed(&key, point, pins[index])
            }
        }
        .map_err(|source| match source {
            MatDbError::QuantityMismatch {
                expected, found, ..
            } if expected.dims() != found.dims() => MaterialStatePointError::DimensionMismatch {
                property: requirement.name.clone(),
                expected: expected.dims(),
                found: found.dims(),
            },
            source => MaterialStatePointError::Query {
                property: requirement.name.clone(),
                source,
            },
        })?;
        let value = answer.evidence.value.value;
        if !requirement.admissibility.admits(value) {
            return Err(MaterialStatePointError::OutsideConsumerDomain {
                property: requirement.name,
                value,
                admissibility: requirement.admissibility,
            });
        }
        let receipt_identity = answer
            .receipt
            .try_content_hash()
            .map_err(|source| MaterialStatePointError::Receipt {
                property: requirement.name.clone(),
                source,
            })?;
        let source_axes = claims
            .claim(answer.receipt.selected)
            .expect("successful query selected a claim from this immutable set")
            .value
            .axes()
            .map(|(axis, dims)| (axis.to_owned(), dims))
            .collect();
        properties.push(ResolvedScalarProperty {
            requirement,
            answer,
            receipt_identity,
            source_axes,
        });
    }
    properties.sort_by(|left, right| {
        left.requirement
            .name
            .cmp(&right.requirement.name)
            .then_with(|| {
                left.answer
                    .receipt
                    .selected
                    .cmp(&right.answer.receipt.selected)
            })
    });

    let query_point = point
        .axes()
        .iter()
        .map(|(axis, value)| (axis.clone(), *value))
        .collect::<Vec<_>>();
    Ok((query_point, properties))
}

fn scalar_property_queries(
    requirements: &[ScalarPropertyRequirement],
) -> Result<Vec<(ScalarPropertyRequirement, PropertyKey)>, MaterialStatePointError> {
    let mut queries = Vec::with_capacity(requirements.len());
    for requirement in requirements {
        let mut key = PropertyKey::with_quantity(&requirement.name, requirement.quantity);
        let context_error = |source| MaterialStatePointError::Query {
            property: requirement.name.clone(),
            source,
        };
        if let Some(context) = requirement.hardness_test() {
            key = key
                .with_hardness_test(context.clone())
                .map_err(context_error)?;
        }
        if let Some(component) = requirement.elastic_component() {
            key = key
                .with_elastic_component(component)
                .map_err(context_error)?;
        }
        if let Some(component) = requirement.strain_component() {
            key = key
                .with_strain_component(component)
                .map_err(context_error)?;
        }
        if let Some(component) = requirement.stress_component() {
            key = key
                .with_stress_component(component)
                .map_err(context_error)?;
        }
        if queries.iter().any(|(_, prior)| *prior == key) {
            return Err(MaterialStatePointError::DuplicateRequirement {
                property: requirement.name.clone(),
            });
        }
        queries.push((requirement.clone(), key));
    }
    queries.sort_by(|(left, _), (right, _)| left.name.cmp(&right.name));

    Ok(queries)
}

fn scalar_query_selection(
    claims: &ClaimSet,
    queries: &[(ScalarPropertyRequirement, PropertyKey)],
    selection: MaterialPropertySelection,
) -> Result<ScalarQuerySelection, MaterialStatePointError> {
    let selected = match selection {
        MaterialPropertySelection::SingleClaimOnly => {
            ScalarQuerySelection::Policy(SelectionPolicy::SingleClaimOnly)
        }
        MaterialPropertySelection::PreferObservationBacked => {
            ScalarQuerySelection::Policy(SelectionPolicy::PreferObservationBacked)
        }
        MaterialPropertySelection::PinnedByProperty(offered) => {
            if offered.len() != queries.len() {
                return Err(MaterialStatePointError::InvalidSelectionPlan);
            }
            let mut used = vec![false; offered.len()];
            let mut pins = Vec::with_capacity(queries.len());
            for (requirement, key) in queries {
                let repeated_name = queries
                    .iter()
                    .filter(|(other, _)| other.name == requirement.name)
                    .count()
                    > 1;
                let mut matches = offered.iter().enumerate().filter(|(index, (name, id))| {
                    !used[*index]
                        && *name == requirement.name
                        && (!repeated_name
                            || claims.claim(*id).is_some_and(|claim| claim.key == *key))
                });
                let Some((index, (_, claim))) = matches.next() else {
                    return Err(MaterialStatePointError::InvalidSelectionPlan);
                };
                if matches.next().is_some() {
                    return Err(MaterialStatePointError::InvalidSelectionPlan);
                }
                used[index] = true;
                pins.push(*claim);
            }
            ScalarQuerySelection::Pinned(pins)
        }
    };
    Ok(selected)
}

/// The three scalar properties needed by isotropic linear elasticity.
///
/// Yield is deliberately absent: free-vibration eigenmodes need density and
/// the tangent stiffness, while contact/plastic admission additionally needs
/// a yield surface. Requiring unrelated data would prevent valid acoustic
/// calculations; silently inventing it would be worse.
#[derive(Clone, Debug, PartialEq)]
pub struct IsotropicElasticStatePoint {
    resolved: ResolvedMaterialStatePoint,
    density_kg_m3: f64,
    young_modulus_pa: f64,
    poisson_ratio: f64,
    derivation: Option<IsotropicElasticDerivation>,
}

/// Evidence-bearing instantaneous isotropic thermal-expansion coefficient.
///
/// This is a state-point value, not a total strain. A thermomechanical driver
/// integrates it over the actual temperature path before constructing a solid
/// operator's stress-free strain state. Negative coefficients are admissible;
/// material names never select a sign or value.
#[derive(Clone, Debug, PartialEq)]
pub struct IsotropicThermalExpansionStatePoint {
    resolved: ResolvedMaterialStatePoint,
    linear_coefficient_per_k: f64,
}

impl IsotropicThermalExpansionStatePoint {
    /// Complete evidence-bearing property bundle.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Instantaneous isotropic linear expansion coefficient [1/K].
    #[must_use]
    pub const fn linear_coefficient_per_k(&self) -> f64 {
        self.linear_coefficient_per_k
    }
}

/// Resolve the instantaneous isotropic thermal-expansion coefficient.
///
/// The material card owns temperature dependence and validity. This resolver
/// neither extrapolates nor replaces a missing coefficient with a preset.
pub fn resolve_isotropic_thermal_expansion_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<IsotropicThermalExpansionStatePoint, MaterialStatePointError> {
    let requirements = [ScalarPropertyRequirement::try_new(
        LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
        INVERSE_TEMPERATURE_DIMS,
        ScalarAdmissibility::Finite,
    )?];
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    let linear_coefficient_per_k = resolved
        .property(LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY)
        .expect("canonical isotropic thermal-expansion requirement was resolved")
        .value_si();
    Ok(IsotropicThermalExpansionStatePoint {
        resolved,
        linear_coefficient_per_k,
    })
}

/// Endpoint engineering strain derived from a source-declared mean linear
/// expansion coefficient. The denominator is the length at the reference
/// temperature; this is neither an instantaneous coefficient nor a path law.
#[derive(Clone, Debug, PartialEq)]
pub struct MeanThermalExpansionStrain {
    resolved: ResolvedMaterialStatePoint,
    reference_temperature_k: f64,
    endpoint_temperature_k: f64,
    engineering_strain: f64,
    identity: ContentHash,
}

impl MeanThermalExpansionStrain {
    /// Parent property evidence, including its unmodified uncertainty and receipt.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Temperature defining the reference length [K].
    #[must_use]
    pub const fn reference_temperature_k(&self) -> f64 {
        self.reference_temperature_k
    }

    /// Temperature at which the endpoint strain applies [K].
    #[must_use]
    pub const fn endpoint_temperature_k(&self) -> f64 {
        self.endpoint_temperature_k
    }

    /// `(L_endpoint - L_reference) / L_reference`.
    #[must_use]
    pub const fn engineering_strain(&self) -> f64 {
        self.engineering_strain
    }

    /// Identity binding the source, axis roles and algebraic consequence.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }
}

/// Resolve `mean_alpha * (T_endpoint - T_reference)` for one admitted interval.
///
/// The caller selects a property documented as a mean engineering-length
/// coefficient; dimensions alone cannot distinguish it from instantaneous alpha.
/// Both named temperature coordinates must be explicit in the source validity
/// and typed query. No continuous interpolation, density law, stress, or new
/// statistical uncertainty claim is inferred from this endpoint consequence.
pub fn resolve_mean_thermal_expansion_strain(
    card: &MaterialCard,
    mean_coefficient: &PropertyKey,
    point: &QueryPoint,
    reference_axis: &str,
    endpoint_axis: &str,
    selection: MaterialPropertySelection,
) -> Result<MeanThermalExpansionStrain, MaterialStatePointError> {
    if reference_axis == endpoint_axis || mean_coefficient.dims() != INVERSE_TEMPERATURE_DIMS {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "mean expansion requires distinct temperature axes and inverse-kelvin coefficient",
        });
    }
    let absolute = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let temperature = |axis: &str| -> Result<f64, MaterialStatePointError> {
        let quantity = point.axis_quantities().get(axis);
        let value = point.axes().get(axis).copied();
        if !matches!(quantity, Some(q) if *q == absolute || *q == QuantitySpec::dimensional(fs_qty::Temperature::DIMS))
            || !matches!(value, Some(t) if t.is_finite() && t > 0.0)
        {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "mean expansion requires typed positive absolute temperatures",
            });
        }
        Ok(value.expect("positive temperature validated"))
    };
    let reference_temperature_k = temperature(reference_axis)?;
    let endpoint_temperature_k = temperature(endpoint_axis)?;
    let requirement =
        ScalarPropertyRequirement::try_with_key(mean_coefficient, ScalarAdmissibility::Finite)?;
    let resolved = resolve_material_state_point(card, point, &[requirement], selection)?;
    let parent = resolved
        .property(mean_coefficient.name())
        .expect("required mean coefficient resolved");
    let claim = card
        .claims()
        .claim(parent.answer().receipt.selected)
        .expect("immutable selected claim");
    if claim.validity.bound(reference_axis).is_none()
        || claim.validity.bound(endpoint_axis).is_none()
    {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "mean expansion interval must be constrained by source validity",
        });
    }
    let engineering_strain = parent.value_si() * (endpoint_temperature_k - reference_temperature_k);
    if !engineering_strain.is_finite() || engineering_strain <= -1.0 {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "mean expansion must yield a finite positive length ratio",
        });
    }
    let mut identity = DomainHasher::new("org.frankensim.fs-material.mean-expansion-strain.v1");
    identity.update(resolved.identity().as_bytes());
    for axis in [reference_axis, endpoint_axis] {
        identity.update(&(axis.len() as u64).to_le_bytes());
        identity.update(axis.as_bytes());
    }
    identity.update(&engineering_strain.to_bits().to_le_bytes());
    Ok(MeanThermalExpansionStrain {
        resolved,
        reference_temperature_k,
        endpoint_temperature_k,
        engineering_strain,
        identity: identity.finalize(),
    })
}

/// One complete material state for the isotropic Zener loss approximation.
///
/// Property receipts retain their original uncertainty. The loss model is
/// an estimate for a homogeneous thin beam/plate with one through-thickness
/// thermal relaxation mode, not an anisotropic or resolved heat-flow model.
#[derive(Clone, Debug)]
pub struct IsotropicThermoelasticStatePoint {
    resolved: ResolvedMaterialStatePoint,
    law: crate::visco::ThermoelasticZener,
    poisson_ratio: f64,
}

impl IsotropicThermoelasticStatePoint {
    /// The six thermal/elastic property-use receipts and any explicitly requested
    /// auxiliary properties, all at the same state point and original authority.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Estimated loss law populated only from the admitted property bundle.
    #[must_use]
    pub const fn law(&self) -> crate::visco::ThermoelasticZener {
        self.law
    }

    /// Isotropic Poisson ratio used by the consuming plate's elastic operator.
    #[must_use]
    pub const fn poisson_ratio(&self) -> f64 {
        self.poisson_ratio
    }
}

/// Resolve elasticity and thermal properties together at absolute `T` [K].
///
/// The caller explicitly selects the isotropic approximation. Missing data,
/// ambiguous claims, wrong dimensions, and out-of-domain states refuse through
/// the existing material query; density never selects a representative metal.
pub fn resolve_isotropic_thermoelastic_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<IsotropicThermoelasticStatePoint, MaterialStatePointError> {
    resolve_isotropic_thermoelastic_state_point_with_requirements(card, point, selection, &[])
}

/// Resolve the mandatory thermoelastic bundle and additional consumer properties
/// atomically, using one card, state point and claim-selection policy.
///
/// Extra properties can supply a separate physical mechanism, such as bending
/// viscosity. They cannot replace, weaken or make ambiguous any mandatory
/// thermal/elastic requirement. Their names must be distinct from each other
/// and from the six required names. All receipts participate in the resolved
/// state's identity; no authority or thermal-evolution claim is added.
///
/// # Errors
/// Duplicate names, missing properties, invalid quantities/domains and selection
/// errors refuse through the existing material resolver.
pub fn resolve_isotropic_thermoelastic_state_point_with_requirements(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
    additional: &[ScalarPropertyRequirement],
) -> Result<IsotropicThermoelasticStatePoint, MaterialStatePointError> {
    let property_count = 6usize.saturating_add(additional.len());
    if property_count > MAX_MATERIAL_STATE_PROPERTIES {
        return Err(MaterialStatePointError::RequirementCount {
            observed: property_count,
            maximum: MAX_MATERIAL_STATE_PROPERTIES,
        });
    }
    let absolute = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    if point
        .axis_quantities()
        .get("T")
        .is_some_and(|quantity| *quantity != absolute)
    {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "thermoelastic absolute-temperature axis convention",
        });
    }
    let temperature = point.axes().get("T").copied().filter(|t| *t > 0.0).ok_or(
        MaterialStatePointError::InvalidDerived {
            quantity: "thermoelastic positive absolute T coordinate",
        },
    )?;
    let mut requirements = thermoelastic_requirements(card)?;
    for extra in additional {
        if requirements
            .iter()
            .any(|required| required.name == extra.name)
        {
            return Err(MaterialStatePointError::InvalidRequirement {
                property: extra.name.clone(),
                reason: "auxiliary thermoelastic property must have a distinct name; required properties cannot be shadowed",
            });
        }
        requirements.push(extra.clone());
    }
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    let value = |name: &str| {
        resolved
            .property(name)
            .expect("canonical thermoelastic requirement was resolved")
            .value_si()
    };
    let law = crate::visco::ThermoelasticZener {
        e: value(YOUNG_MODULUS_PROPERTY),
        rho: value(DENSITY_PROPERTY),
        alpha_t: value(LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY),
        cp: value(SPECIFIC_HEAT_CAPACITY_PROPERTY),
        conductivity: value(THERMAL_CONDUCTIVITY_PROPERTY),
        t0: temperature,
    };
    if !law.relaxation_strength().is_finite() {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "thermoelastic relaxation strength",
        });
    }
    Ok(IsotropicThermoelasticStatePoint {
        poisson_ratio: value(POISSON_RATIO_PROPERTY),
        resolved,
        law,
    })
}

fn thermoelastic_requirements(
    card: &MaterialCard,
) -> Result<Vec<ScalarPropertyRequirement>, MaterialStatePointError> {
    [
        (
            DENSITY_PROPERTY,
            Density::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        ),
        (
            YOUNG_MODULUS_PROPERTY,
            Pressure::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        ),
        (
            POISSON_RATIO_PROPERTY,
            Dims::NONE,
            ScalarAdmissibility::OpenInterval {
                lower: -1.0,
                upper: 0.5,
            },
        ),
        (
            LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
            INVERSE_TEMPERATURE_DIMS,
            ScalarAdmissibility::Finite,
        ),
        (
            SPECIFIC_HEAT_CAPACITY_PROPERTY,
            SPECIFIC_HEAT_CAPACITY_DIMS,
            ScalarAdmissibility::StrictlyPositive,
        ),
        (
            THERMAL_CONDUCTIVITY_PROPERTY,
            THERMAL_CONDUCTIVITY_DIMS,
            ScalarAdmissibility::StrictlyPositive,
        ),
    ]
    .into_iter()
    .map(|(name, dims, domain)| {
        // Legacy packs explicitly lack quantity kinds. When a conductivity
        // claim declares one, require the law's exact static thermal schema;
        // never adopt an arbitrary schema offered by the source.
        if name == THERMAL_CONDUCTIVITY_PROPERTY
            && card
                .claims()
                .registered_quantity(name)
                .is_some_and(|quantity| quantity.semantic_type().is_some())
        {
            ScalarPropertyRequirement::try_with_quantity(
                name,
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::ThermalConductivity,
                    ValueForm::Static,
                )),
                domain,
            )
        } else {
            ScalarPropertyRequirement::try_new(name, dims, domain)
        }
    })
    .collect()
}

/// Total isotropic free linear strain integrated over one temperature path.
#[derive(Clone, Debug, PartialEq)]
pub struct IntegratedIsotropicThermalExpansion {
    reference: IsotropicThermalExpansionStatePoint,
    current: IsotropicThermalExpansionStatePoint,
    selected_claim: ClaimId,
    free_linear_strain: f64,
    identity: ContentHash,
}

impl IntegratedIsotropicThermalExpansion {
    /// Expansion state at the path's reference temperature.
    #[must_use]
    pub const fn reference(&self) -> &IsotropicThermalExpansionStatePoint {
        &self.reference
    }

    /// Expansion state at the path's current temperature.
    #[must_use]
    pub const fn current(&self) -> &IsotropicThermalExpansionStatePoint {
        &self.current
    }

    /// Exact property claim integrated over the path.
    #[must_use]
    pub const fn selected_claim(&self) -> ClaimId {
        self.selected_claim
    }

    /// Signed free linear strain `integral(alpha(T) dT)`.
    #[must_use]
    pub const fn free_linear_strain(&self) -> f64 {
        self.free_linear_strain
    }

    /// Identity binding the card, path endpoints, selected curve, and result.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }
}

/// Integrate one selected isotropic expansion claim exactly over temperature.
///
/// Scalar claims use `alpha * delta_T`; piecewise-linear temperature paths,
/// including fixed-context slices through two-coordinate source surfaces, are
/// integrated segment by segment without quadrature error. The path runs
/// along [`thermal_path_axis`]: `T`, or the points' one static
/// absolute-temperature axis. Every other
/// coordinate and its quantity descriptor must be identical at both endpoints.
/// The canonical source owner checks the complete path, including every crossed
/// cell and any unsupported gap. Both endpoints and the path stay pinned to the
/// reference claim; valid endpoints alone do not establish continuous support.
pub fn integrate_isotropic_thermal_expansion(
    card: &MaterialCard,
    reference_point: &QueryPoint,
    current_point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<IntegratedIsotropicThermalExpansion, MaterialStatePointError> {
    let (reference_temperature_k, current_temperature_k) =
        matching_temperature_path(reference_point, current_point)?;
    let reference =
        resolve_isotropic_thermal_expansion_state_point(card, reference_point, selection)?;
    let selected_claim = reference
        .resolved()
        .property(LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY)
        .expect("canonical thermal-expansion requirement was resolved")
        .answer()
        .receipt
        .selected;
    let current = resolve_isotropic_thermal_expansion_state_point(
        card,
        current_point,
        MaterialPropertySelection::PinnedByProperty(vec![(
            LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY.to_owned(),
            selected_claim,
        )]),
    )?;
    let free_linear_strain = integrate_selected_thermal_expansion(
        card,
        reference_point,
        current_point,
        selected_claim,
        reference_temperature_k,
        current_temperature_k,
    )?;
    let mut identity =
        DomainHasher::new("org.frankensim.fs-material.integrated-isotropic-thermal-expansion.v1");
    identity.update(card.content_hash().as_bytes());
    identity.update(selected_claim.0.as_bytes());
    identity.update(reference.resolved().identity().as_bytes());
    identity.update(current.resolved().identity().as_bytes());
    identity.update(&free_linear_strain.to_bits().to_le_bytes());
    Ok(IntegratedIsotropicThermalExpansion {
        reference,
        current,
        selected_claim,
        free_linear_strain,
        identity: identity.finalize(),
    })
}

// Shared exact integration for every admitted principal expansion coefficient.
// Path admission is always delegated to the source owner, even for constant
// claims and zero-length paths; supported endpoints cannot bridge a source gap.
fn integrate_selected_thermal_expansion(
    card: &MaterialCard,
    reference_point: &QueryPoint,
    current_point: &QueryPoint,
    selected_claim: ClaimId,
    reference_temperature_k: f64,
    current_temperature_k: f64,
) -> Result<f64, MaterialStatePointError> {
    let claim =
        card.claims()
            .claim(selected_claim)
            .ok_or(MaterialStatePointError::InvalidDerived {
                quantity: "selected thermal-expansion claim",
            })?;
    let axis = thermal_path_axis(reference_point).unwrap_or("T");
    let path = pinned_temperature_line(
        card,
        &claim.key,
        axis,
        reference_point,
        current_point,
        selected_claim,
    )?;
    let free_linear_strain = match &claim.value {
        fs_matdb::PropertyValue::Scalar { value, .. } => {
            value * (current_temperature_k - reference_temperature_k)
        }
        fs_matdb::PropertyValue::Curve {
            abscissa, knots, ..
        } if abscissa == axis => {
            integrate_piecewise_linear(knots, reference_temperature_k, current_temperature_k)?
        }
        fs_matdb::PropertyValue::Curve { .. } | fs_matdb::PropertyValue::Surface2D { .. } => {
            integrate_piecewise_linear(&path, reference_temperature_k, current_temperature_k)?
        }
    };
    if !free_linear_strain.is_finite() {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "integrated free linear strain",
        });
    }
    Ok(free_linear_strain)
}

/// The coordinate a thermal path runs along: the legacy untyped `T` when the
/// point has it, or else the point's one axis declared a static absolute
/// temperature, whatever its name (the seed cards name theirs `temperature`).
/// `None` when the point has neither, or more than one such axis.
#[must_use]
pub fn thermal_path_axis(point: &QueryPoint) -> Option<&str> {
    if point.axes().contains_key("T") {
        return Some("T");
    }
    let absolute = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    let mut typed = point
        .axis_quantities()
        .iter()
        .filter(|(axis, quantity)| **quantity == absolute && point.axes().contains_key(*axis))
        .map(|(axis, _)| axis.as_str());
    match (typed.next(), typed.next()) {
        (Some(axis), None) => Some(axis),
        _ => None,
    }
}

fn matching_temperature_path(
    reference: &QueryPoint,
    current: &QueryPoint,
) -> Result<(f64, f64), MaterialStatePointError> {
    if reference.axes().len() != current.axes().len() {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "thermal path coordinate set",
        });
    }
    let absolute = QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ));
    // A point without `T` and without one absolute-temperature axis keeps the
    // legacy name, and is refused below exactly as before.
    let path_axis = thermal_path_axis(reference).unwrap_or("T");
    if [reference, current].iter().any(|point| {
        let quantity = point.axis_quantities().get(path_axis);
        quantity.is_some_and(|quantity| {
            *quantity != QuantitySpec::dimensional(fs_qty::Temperature::DIMS)
                && *quantity != absolute
        }) || (path_axis != "T" && quantity != Some(&absolute))
    }) {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "thermal path coordinate must be an absolute temperature",
        });
    }
    for (axis, reference_value) in reference.axes() {
        let Some(current_value) = current.axes().get(axis) else {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "thermal path coordinate set",
            });
        };
        if axis != path_axis && reference_value.to_bits() != current_value.to_bits() {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "non-temperature path coordinate changed",
            });
        }
    }
    let reference_temperature_k = reference.axes().get(path_axis).copied().ok_or(
        MaterialStatePointError::InvalidDerived {
            quantity: "reference temperature coordinate",
        },
    )?;
    let current_temperature_k =
        current
            .axes()
            .get(path_axis)
            .copied()
            .ok_or(MaterialStatePointError::InvalidDerived {
                quantity: "current temperature coordinate",
            })?;
    if reference_temperature_k <= 0.0 || current_temperature_k <= 0.0 {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "positive absolute temperature path",
        });
    }
    Ok((reference_temperature_k, current_temperature_k))
}

// One canonical continuous-support check serves the material path consumers.
// Ordering the endpoints does not change their signed physical integration.
// A legacy untyped query cannot erase a source's declared coordinate dimension.
pub(crate) fn pinned_temperature_line(
    card: &MaterialCard,
    property: &PropertyKey,
    axis: &str,
    from: &QueryPoint,
    to: &QueryPoint,
    selected: ClaimId,
) -> Result<Vec<(f64, f64)>, MaterialStatePointError> {
    if card.claims().claim(selected).is_some_and(|claim| {
        claim
            .value
            .axes()
            .any(|(source_axis, dims)| source_axis == axis && dims != fs_qty::Temperature::DIMS)
    }) {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "temperature path source coordinate must have temperature dimensions",
        });
    }
    let from_value = from
        .axes()
        .get(axis)
        .ok_or(MaterialStatePointError::InvalidDerived {
            quantity: "property path start coordinate",
        })?;
    let to_value = to
        .axes()
        .get(axis)
        .ok_or(MaterialStatePointError::InvalidDerived {
            quantity: "property path end coordinate",
        })?;
    let (lower, upper) = if from_value <= to_value {
        (from, to)
    } else {
        (to, from)
    };
    let path = card
        .claims()
        .query_line_typed(
            property,
            axis,
            lower,
            upper,
            fs_matdb::ClaimSelection::Pinned(selected),
        )
        .map_err(|source| MaterialStatePointError::Support {
            property: property.name().to_owned(),
            source: Box::new(source),
        })?;
    Ok(path
        .knots
        .into_iter()
        .map(|(coordinate, answer)| (coordinate, answer.evidence.value.value))
        .collect())
}

/// One differentiable affine coefficient over every admitted source-line cell.
/// A derivative jump carries entropy/energy absent from an affine caloric model.
/// Shared by thermoplastic solids, retained thermal shear layers and acoustic
/// thermoelasticity. The caller supplies the complete, source-admitted path;
/// this arithmetic check does not resolve sources or extend their validity.
///
/// # Errors
/// Refuses an incomplete/non-affine path, inconsistent reference value or
/// unrepresentable derivative. Constant paths return an exact zero slope.
pub fn affine_temperature_slope(
    knots: &[(f64, f64)],
    reference_k: f64,
    reference_value: f64,
) -> Result<f64, &'static str> {
    let finite = |value: f64| if value.is_finite() { Ok(value) }
        else { Err("unrepresentable affine modulus arithmetic") };
    if knots.len() < 2 {
        return Err("affine modulus needs a complete temperature path");
    }
    if knots.iter().all(|(_, value)| *value == reference_value) {
        return Ok(0.0);
    }
    let first = knots[0];
    let last = knots[knots.len() - 1];
    let width = last.0 - first.0;
    if !width.is_finite() || width <= 0.0 {
        return Err("modulus temperature span is invalid");
    }
    let slope = finite((last.1 - first.1) / width)?;
    for pair in knots.windows(2) {
        let width = pair[1].0 - pair[0].0;
        if !width.is_finite() || width <= 0.0 {
            return Err("modulus source temperatures must increase");
        }
        let local = finite((pair[1].1 - pair[0].1) / width)?;
        let scale = local.abs().max(slope.abs());
        if (local - slope).abs() > 128.0 * f64::EPSILON * scale {
            return Err("elastic and hardening moduli must be globally affine; derivative jumps need a different caloric model");
        }
    }
    let expected = finite(slope.mul_add(reference_k - first.0, first.1))?;
    if (expected - reference_value).abs()
        > 128.0 * f64::EPSILON * expected.abs().max(reference_value.abs()) {
        return Err("reference modulus differs from its admitted affine path");
    }
    Ok(slope)
}

pub(crate) fn integrate_piecewise_linear(
    knots: &[(f64, f64)],
    start: f64,
    end: f64,
) -> Result<f64, MaterialStatePointError> {
    if start.to_bits() == end.to_bits() {
        return Ok(0.0);
    }
    let (lower, upper, sign) = if start < end {
        (start, end, 1.0)
    } else {
        (end, start, -1.0)
    };
    let mut cuts = Vec::with_capacity(knots.len() + 2);
    cuts.push(lower);
    cuts.extend(
        knots
            .iter()
            .map(|(temperature, _)| *temperature)
            .filter(|temperature| *temperature > lower && *temperature < upper),
    );
    cuts.push(upper);
    let interpolate = |temperature: f64| {
        let upper_index = knots.partition_point(|(knot, _)| *knot < temperature);
        if upper_index == 0 {
            return knots.first().map(|(_, value)| *value);
        }
        if upper_index == knots.len() {
            return knots.last().map(|(_, value)| *value);
        }
        let (x0, y0) = knots[upper_index - 1];
        let (x1, y1) = knots[upper_index];
        Some((temperature - x0).mul_add((y1 - y0) / (x1 - x0), y0))
    };
    let mut integral = 0.0;
    for pair in cuts.windows(2) {
        let y0 = interpolate(pair[0]).ok_or(MaterialStatePointError::InvalidDerived {
            quantity: "empty piecewise-linear property curve",
        })?;
        let y1 = interpolate(pair[1]).ok_or(MaterialStatePointError::InvalidDerived {
            quantity: "empty piecewise-linear property curve",
        })?;
        integral = (0.5 * (y0 + y1)).mul_add(pair[1] - pair[0], integral);
    }
    Ok(sign * integral)
}

impl IsotropicElasticStatePoint {
    /// Complete evidence-bearing property bundle.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Density at the queried state [kg/m3].
    #[must_use]
    pub const fn density_kg_m3(&self) -> f64 {
        self.density_kg_m3
    }

    /// Young's modulus at the queried state [Pa].
    #[must_use]
    pub const fn young_modulus_pa(&self) -> f64 {
        self.young_modulus_pa
    }

    /// Isotropic Poisson ratio.
    #[must_use]
    pub const fn poisson_ratio(&self) -> f64 {
        self.poisson_ratio
    }
}

/// Resolve density and isotropic tangent elasticity at one exact state point.
pub fn resolve_isotropic_elastic_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<IsotropicElasticStatePoint, MaterialStatePointError> {
    let requirements = [
        ScalarPropertyRequirement::try_new(
            DENSITY_PROPERTY,
            Density::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )?,
        ScalarPropertyRequirement::try_new(
            POISSON_RATIO_PROPERTY,
            Dims::NONE,
            ScalarAdmissibility::OpenInterval {
                lower: -1.0,
                upper: 0.5,
            },
        )?,
        ScalarPropertyRequirement::try_new(
            YOUNG_MODULUS_PROPERTY,
            Pressure::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )?,
    ];
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    IsotropicElasticStatePoint::try_from_resolved(resolved)
}

/// Complete source-frame elastic matrix resolved from one immutable material
/// card and one physical query point. Individual usage receipts retain their
/// uncertainty; this nominal matrix is not a joint uncertainty propagation or
/// stability certificate. The solid operator must admit the complete law.
#[derive(Clone, Debug, PartialEq)]
pub struct ElasticTensorStatePoint {
    resolved: ResolvedMaterialStatePoint,
    density_kg_m3: f64,
    stiffness_pa: [[f64; 6]; 6],
    descriptor: ElasticTensorComponent,
}

impl ElasticTensorStatePoint {
    /// Complete density/coefficient evidence, including all 37 usage receipts.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Density at the queried point [kg/m3].
    #[must_use]
    pub const fn density_kg_m3(&self) -> f64 {
        self.density_kg_m3
    }

    /// Matrix in the declared source order and shear convention [Pa].
    #[must_use]
    pub const fn stiffness_pa(&self) -> &[[f64; 6]; 6] {
        &self.stiffness_pa
    }

    /// Basis shared by all selected coefficients.
    #[must_use]
    pub const fn basis(&self) -> ElasticTensorBasis {
        self.descriptor.basis()
    }

    /// Source-declared complete tensor identity shared by all coefficients.
    #[must_use]
    pub const fn source_tensor_identity(&self) -> ContentHash {
        self.descriptor.source_tensor()
    }

    /// Declared symmetry class; numerical admission remains the consumer's job.
    #[must_use]
    pub const fn symmetry(&self) -> ElasticTensorSymmetry {
        self.descriptor.symmetry()
    }
}

/// Resolve density and all 36 explicitly addressed elastic coefficients.
/// Requirements must share one basis, frame, symmetry and source tensor id.
/// Zero coefficients are required data; neither triangle nor missing entries
/// are inferred. Every scalar query rechecks its full physical support domain.
pub fn resolve_elastic_tensor_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    components: &[[PropertyKey; 6]; 6],
    selection: MaterialPropertySelection,
) -> Result<ElasticTensorStatePoint, MaterialStatePointError> {
    let descriptor = components[0][0].elastic_component().ok_or_else(|| {
        MaterialStatePointError::InvalidRequirement {
            property: components[0][0].name().to_owned(),
            reason: "every elastic coefficient requires explicit tensor coordinates",
        }
    })?;
    let mut requirements = Vec::with_capacity(37);
    requirements.push(ScalarPropertyRequirement::try_new(
        DENSITY_PROPERTY,
        Density::DIMS,
        ScalarAdmissibility::StrictlyPositive,
    )?);
    for (row, keys) in components.iter().enumerate() {
        for (column, key) in keys.iter().enumerate() {
            if !key.elastic_component().is_some_and(|component| {
                component.indices() == (row, column)
                    && component.basis() == descriptor.basis()
                    && component.symmetry() == descriptor.symmetry()
                    && component.source_tensor() == descriptor.source_tensor()
            }) {
                return Err(MaterialStatePointError::InvalidRequirement {
                    property: key.name().to_owned(),
                    reason: "elastic coefficients must address one complete tensor in one source basis",
                });
            }
            requirements.push(ScalarPropertyRequirement::try_with_key(
                key,
                ScalarAdmissibility::Finite,
            )?);
        }
    }
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    let stiffness_pa = core::array::from_fn(|row| {
        core::array::from_fn(|column| {
            resolved
                .property_by_key(&components[row][column])
                .expect("all elastic coefficient requirements were resolved")
                .value_si()
        })
    });
    Ok(ElasticTensorStatePoint {
        density_kg_m3: resolved
            .property(DENSITY_PROPERTY)
            .expect("density requirement was resolved")
            .value_si(),
        resolved,
        stiffness_pa,
        descriptor,
    })
}

/// Complete symmetric strain in its declared source coordinates. All six
/// nominal values share one material card, query point and tensor declaration;
/// individual uncertainties and source evidence remain in the resolved bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct StrainTensorStatePoint {
    resolved: ResolvedMaterialStatePoint,
    strain: [f64; 6],
    descriptor: StrainTensorComponent,
}

impl StrainTensorStatePoint {
    /// Complete component evidence and source receipts at the queried point.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Dimensionless values in the declared order and shear convention.
    #[must_use]
    pub const fn strain(&self) -> &[f64; 6] {
        &self.strain
    }

    /// Declared source order, frame and strain-shear convention.
    #[must_use]
    pub const fn basis(&self) -> StrainTensorBasis {
        self.descriptor.basis()
    }

    /// Source-declared identity shared by all six strain components.
    #[must_use]
    pub const fn source_tensor_identity(&self) -> ContentHash {
        self.descriptor.source_tensor()
    }
}

/// Resolve all six explicitly addressed symmetric strain components. Missing
/// shear entries are not implicitly zero. This does not integrate a thermal
/// expansion coefficient or infer a reference temperature or loading path.
pub fn resolve_strain_tensor_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    components: &[PropertyKey; 6],
    selection: MaterialPropertySelection,
) -> Result<StrainTensorStatePoint, MaterialStatePointError> {
    let descriptor = components[0].strain_component().ok_or_else(|| {
        MaterialStatePointError::InvalidRequirement {
            property: components[0].name().to_owned(),
            reason: "every strain component requires explicit tensor coordinates",
        }
    })?;
    let mut requirements = Vec::with_capacity(6);
    for (index, key) in components.iter().enumerate() {
        if !key.strain_component().is_some_and(|component| {
            component.index() == index
                && component.basis() == descriptor.basis()
                && component.source_tensor() == descriptor.source_tensor()
        }) {
            return Err(MaterialStatePointError::InvalidRequirement {
                property: key.name().to_owned(),
                reason: "strain components must address one complete tensor in one source basis",
            });
        }
        requirements.push(ScalarPropertyRequirement::try_with_key(
            key,
            ScalarAdmissibility::Finite,
        )?);
    }
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    let strain = core::array::from_fn(|index| {
        resolved
            .property_by_key(&components[index])
            .expect("all strain component requirements were resolved")
            .value_si()
    });
    Ok(StrainTensorStatePoint {
        resolved,
        strain,
        descriptor,
    })
}

/// Six source-declared symmetric Cauchy stress components at one material
/// state point. This is observed/source data, not a solved equilibrium field.
#[derive(Clone, Debug, PartialEq)]
pub struct StressTensorStatePoint {
    resolved: ResolvedMaterialStatePoint,
    stress_pa: [f64; 6],
    descriptor: StressTensorComponent,
}

impl StressTensorStatePoint {
    /// Selected claims, marginal uncertainties and source receipts.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Values in pascals in the declared stress notation and order.
    #[must_use]
    pub const fn stress_pa(&self) -> &[f64; 6] {
        &self.stress_pa
    }

    /// Exact source coordinates, with engineering stress shear undoubled.
    #[must_use]
    pub const fn basis(&self) -> StressTensorBasis {
        self.descriptor.basis()
    }

    /// Source-declared identity shared by all six components.
    #[must_use]
    pub const fn source_tensor_identity(&self) -> ContentHash {
        self.descriptor.source_tensor()
    }
}

/// Resolve all six explicit stress coordinates from one card and query point.
/// Missing shear values never imply zero; mixed frames, orders and source
/// tensors refuse. This performs no constitutive solve or covariance inference.
pub fn resolve_stress_tensor_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    components: &[PropertyKey; 6],
    selection: MaterialPropertySelection,
) -> Result<StressTensorStatePoint, MaterialStatePointError> {
    let descriptor = components[0].stress_component().ok_or_else(|| {
        MaterialStatePointError::InvalidRequirement {
            property: components[0].name().to_owned(),
            reason: "every stress component requires explicit tensor coordinates",
        }
    })?;
    let mut requirements = Vec::with_capacity(6);
    for (index, key) in components.iter().enumerate() {
        if !key.stress_component().is_some_and(|component| {
            component.index() == index
                && component.basis() == descriptor.basis()
                && component.source_tensor() == descriptor.source_tensor()
        }) {
            return Err(MaterialStatePointError::InvalidRequirement {
                property: key.name().to_owned(),
                reason: "stress components must address one complete tensor in one source basis",
            });
        }
        requirements.push(ScalarPropertyRequirement::try_with_key(
            key,
            ScalarAdmissibility::Finite,
        )?);
    }
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    let stress_pa = core::array::from_fn(|index| {
        resolved
            .property_by_key(&components[index])
            .expect("all stress component requirements were resolved")
            .value_si()
    });
    Ok(StressTensorStatePoint {
        resolved,
        stress_pa,
        descriptor,
    })
}

/// Nominal strain and source joint statistics selected from the same immutable
/// material-card pack. Private fields prevent a caller-supplied covariance from
/// acquiring the authority of a queried source block.
#[derive(Clone, Debug, PartialEq)]
pub struct JointStrainTensorStatePoint {
    nominal: StrainTensorStatePoint,
    joint: JointUsageReceipt,
    identity: ContentHash,
}

impl JointStrainTensorStatePoint {
    /// Six nominal source strain coordinates and their scalar evidence.
    #[must_use]
    pub const fn nominal(&self) -> &StrainTensorStatePoint {
        &self.nominal
    }

    /// Covariance is packed in the six source-coordinate positions. An unknown
    /// correlation never implies independence or a zero covariance.
    #[must_use]
    pub const fn joint_receipt(&self) -> &JointUsageReceipt {
        &self.joint
    }

    /// Identity binding the nominal strain state and its joint source receipt.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }
}

/// Resolve the six nominal components and their joint statistics together.
/// The existing joint-query selection policies apply; this does not fabricate
/// covariance from marginal widths, integrate a path or rotate a tensor.
pub fn resolve_joint_strain_tensor_state_point(
    pack: &fs_matdb::NormalizedMaterialCardPack,
    point: &QueryPoint,
    components: &[PropertyKey; 6],
    selection: SelectionPolicy,
) -> Result<JointStrainTensorStatePoint, MaterialStatePointError> {
    let nominal = resolve_strain_tensor_state_point(
        pack.card(),
        point,
        components,
        match selection {
            SelectionPolicy::SingleClaimOnly => MaterialPropertySelection::SingleClaimOnly,
            SelectionPolicy::PreferObservationBacked => {
                MaterialPropertySelection::PreferObservationBacked
            }
        },
    )?;
    let answer = pack
        .claims_pack()
        .query_joint_typed(components, point, selection)
        .map_err(|source| MaterialStatePointError::Query {
            property: "strain tensor joint statistics".into(),
            source,
        })?;
    for (key, member) in components.iter().zip(&answer.members) {
        let scalar = nominal
            .resolved()
            .property_by_key(key)
            .expect("all nominal tensor components were resolved");
        if scalar.answer().receipt != member.receipt {
            return Err(MaterialStatePointError::Query {
                property: key.name().to_owned(),
                source: MatDbError::ReceiptMismatch {
                    field: "joint strain member",
                },
            });
        }
    }
    let mut identity = DomainHasher::new("org.frankensim.fs-material.joint-strain-state-point.v1");
    identity.update(nominal.resolved().identity().as_bytes());
    identity.update(answer.receipt.content_hash().as_bytes());
    Ok(JointStrainTensorStatePoint {
        nominal,
        joint: answer.receipt,
        identity: identity.finalize(),
    })
}

/// Nominal source stress and its joint statistics selected from the same
/// immutable pack. Private fields prevent unrelated covariance from borrowing
/// the nominal components' source evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct JointStressTensorStatePoint {
    nominal: StressTensorStatePoint,
    joint: JointUsageReceipt,
    identity: ContentHash,
}

impl JointStressTensorStatePoint {
    /// Six nominal source stress coordinates and their scalar evidence.
    #[must_use]
    pub const fn nominal(&self) -> &StressTensorStatePoint {
        &self.nominal
    }

    /// Covariance in source coordinate order, or the exact unknown reason.
    #[must_use]
    pub const fn joint_receipt(&self) -> &JointUsageReceipt {
        &self.joint
    }

    /// Identity binding the nominal state and admitted joint source receipt.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }
}

/// Resolve nominal stress and its joint receipt at one exact material point.
/// This retains source correlations; marginal widths never imply covariance,
/// and nominal values are not asserted to be distribution means.
pub fn resolve_joint_stress_tensor_state_point(
    pack: &fs_matdb::NormalizedMaterialCardPack,
    point: &QueryPoint,
    components: &[PropertyKey; 6],
    selection: SelectionPolicy,
) -> Result<JointStressTensorStatePoint, MaterialStatePointError> {
    let nominal = resolve_stress_tensor_state_point(
        pack.card(),
        point,
        components,
        match selection {
            SelectionPolicy::SingleClaimOnly => MaterialPropertySelection::SingleClaimOnly,
            SelectionPolicy::PreferObservationBacked => {
                MaterialPropertySelection::PreferObservationBacked
            }
        },
    )?;
    let answer = pack
        .claims_pack()
        .query_joint_typed(components, point, selection)
        .map_err(|source| MaterialStatePointError::Query {
            property: "stress tensor joint statistics".into(),
            source,
        })?;
    for (key, member) in components.iter().zip(&answer.members) {
        let scalar = nominal
            .resolved()
            .property_by_key(key)
            .expect("all nominal stress components were resolved");
        if scalar.answer().receipt != member.receipt {
            return Err(MaterialStatePointError::Query {
                property: key.name().to_owned(),
                source: MatDbError::ReceiptMismatch {
                    field: "joint stress member",
                },
            });
        }
    }
    let mut identity = DomainHasher::new("org.frankensim.fs-material.joint-stress-state-point.v1");
    identity.update(nominal.resolved().identity().as_bytes());
    identity.update(answer.receipt.content_hash().as_bytes());
    Ok(JointStressTensorStatePoint {
        nominal,
        joint: answer.receipt,
        identity: identity.finalize(),
    })
}

/// Evidence-bearing orthotropic tangent elasticity in its material frame.
///
/// Orientation is intentionally not part of this bulk property bundle. A
/// geometry/material-field consumer must supply and identity-bind the mapping
/// from material axes to its spatial frame.
#[derive(Clone, Debug, PartialEq)]
pub struct OrthotropicElasticStatePoint {
    resolved: ResolvedMaterialStatePoint,
    density_kg_m3: f64,
    law: OrthotropicElastic,
    derivation: Option<ReferenceRatioDerivation>,
}

impl OrthotropicElasticStatePoint {
    /// Complete evidence-bearing property bundle.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Density at the queried state [kg/m3].
    #[must_use]
    pub const fn density_kg_m3(&self) -> f64 {
        self.density_kg_m3
    }

    /// Admitted principal-axis orthotropic constitutive law.
    #[must_use]
    pub const fn law(&self) -> &OrthotropicElastic {
        &self.law
    }

    /// Explicit ratio-to-engineering-constant derivation, absent for canonical cards.
    #[must_use]
    pub const fn derivation(&self) -> Option<&ReferenceRatioDerivation> {
        self.derivation.as_ref()
    }
}

/// Resolve a complete principal-axis orthotropic tangent at one state point.
///
/// All ten scalars resolve atomically from one immutable card and query point.
/// The derived compliance must be positive definite; no material name selects
/// anisotropy and no isotropic fallback exists.
pub fn resolve_orthotropic_elastic_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
    strain_limit: f64,
) -> Result<OrthotropicElasticStatePoint, MaterialStatePointError> {
    if !(strain_limit.is_finite() && strain_limit > 0.0) {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "orthotropic_linear_strain_limit",
        });
    }
    let mut requirements = Vec::with_capacity(10);
    requirements.push(ScalarPropertyRequirement::try_new(
        DENSITY_PROPERTY,
        Density::DIMS,
        ScalarAdmissibility::StrictlyPositive,
    )?);
    for property in ORTHOTROPIC_YOUNG_MODULUS_PROPERTIES {
        requirements.push(ScalarPropertyRequirement::try_new(
            property,
            Pressure::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )?);
    }
    for property in ORTHOTROPIC_POISSON_RATIO_PROPERTIES {
        requirements.push(ScalarPropertyRequirement::try_new(
            property,
            Dims::NONE,
            ScalarAdmissibility::Finite,
        )?);
    }
    for property in ORTHOTROPIC_SHEAR_MODULUS_PROPERTIES {
        requirements.push(ScalarPropertyRequirement::try_new(
            property,
            Pressure::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )?);
    }
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    let value = |name: &str| {
        resolved
            .property(name)
            .expect("canonical orthotropic requirement was resolved")
            .value_si()
    };
    let law = OrthotropicElastic::new(
        ORTHOTROPIC_YOUNG_MODULUS_PROPERTIES.map(value),
        ORTHOTROPIC_POISSON_RATIO_PROPERTIES.map(value),
        ORTHOTROPIC_SHEAR_MODULUS_PROPERTIES.map(value),
        strain_limit,
    )
    .map_err(|_| MaterialStatePointError::InvalidDerived {
        quantity: "orthotropic_compliance",
    })?;
    Ok(OrthotropicElasticStatePoint {
        density_kg_m3: value(DENSITY_PROPERTY),
        resolved,
        law,
        derivation: None,
    })
}

/// The four scalar properties needed by an isotropic elastic contact/body rung.
#[derive(Clone, Debug, PartialEq)]
pub struct IsotropicSolidStatePoint {
    elastic: IsotropicElasticStatePoint,
    yield_requirement: ScalarPropertyRequirement,
    yield_stress_pa: f64,
    identity: ContentHash,
}

/// One evidence-bearing absolute complex-index sample at a material state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisibleComplexIndexSample {
    /// Vacuum wavelength [nm].
    pub wavelength_nm: f64,
    /// Absolute real refractive index.
    pub eta: f64,
    /// Absolute extinction coefficient.
    pub k: f64,
}

/// Visible-band complex refractive index resolved from the same immutable
/// material-card/state-point machinery as mechanical properties.
#[derive(Clone, Debug, PartialEq)]
pub struct VisibleConductorStatePoint {
    resolved: ResolvedMaterialStatePoint,
    samples: [VisibleComplexIndexSample; 9],
}

/// Visible homogeneous-dielectric response resolved at one material state.
///
/// Cauchy coefficients are retained in SI (`B` in m2, `C` in m4). Absorption
/// retains either the source spectrum or an explicitly RGB-based reference;
/// a spectrum is never projected through RGB. Surface roughness is deliberately
/// not a bulk-material property and is bound separately.
#[derive(Clone, Debug, PartialEq)]
pub struct VisibleDielectricStatePoint {
    resolved: ResolvedMaterialStatePoint,
    cauchy_coefficients_si: [f64; 3],
    absorption: VisibleDielectricAbsorption,
}

/// Source parameterization of a homogeneous dielectric's bulk absorption.
///
/// These coefficients exclude interface reflection and scattering. A measured
/// external slab transmittance must first be corrected under an explicit
/// interface/geometry model; it cannot be relabeled as internal transmittance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VisibleDielectricAbsorption {
    /// RGB reference intended for the existing spectral-lifting approximation.
    ReferenceRgb {
        /// Internal linear-RGB transmittance at the reference distance.
        transmittance_linear_rgb: [f64; 3],
        /// Positive propagation distance through the homogeneous medium [m].
        reference_distance_m: f64,
    },
    /// Intensity absorption at [`VISIBLE_COMPLEX_IOR_WAVELENGTHS_NM`] [1/m].
    ///
    /// The renderer interpolates alpha, not transmittance, linearly between
    /// knots. Features finer than this source grid are not resolved.
    Spectral {
        /// Nonnegative radiance/power absorption, without RGB lifting.
        absorption_per_m: [f64; 9],
    },
}

/// One supported sample of a homogeneous transmitting dielectric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisibleDielectricSample {
    /// Vacuum wavelength [nm].
    pub wavelength_nm: f64,
    /// Absolute real phase index for Snell refraction and dielectric Fresnel.
    pub phase_index: f64,
    /// Nonnegative intensity absorption coefficient in `exp(-sigma_a d)` [1/m].
    pub absorption_per_m: f64,
}

/// A material-state-selected phase-index and absorption spectrum.
///
/// The nine source-selected knots span 380--780 vacuum nm. Between knots the
/// renderer linearly interpolates phase index and absorption, not transmission.
/// This is the geometric-optics, weakly absorbing dielectric model: it does not
/// infer complex Fresnel, birefringence or thermal emissivity from these inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct VisibleTabulatedDielectricStatePoint {
    resolved: ResolvedMaterialStatePoint,
    samples: [VisibleDielectricSample; 9],
}

impl VisibleTabulatedDielectricStatePoint {
    /// Complete card/state/property-use bundle, including all eighteen samples.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Exact selected visible samples; no Cauchy fit or RGB lifting is applied.
    #[must_use]
    pub const fn samples(&self) -> &[VisibleDielectricSample; 9] {
        &self.samples
    }

    /// Refresh every phase-index and absorption sample from its original claim
    /// at one new complete condition. Source pins, quantity conventions and
    /// support are retained, and the visible phase-index domain is readmitted.
    pub fn at_query_point(
        &self,
        card: &MaterialCard,
        point: &QueryPoint,
    ) -> Result<Self, MaterialStatePointError> {
        visible_tabulated_dielectric_from_resolved(self.resolved.at_query_point(card, point)?)
    }
}

/// Data-selected visible optical constitutive family at one material state.
///
/// Selection depends only on which complete, admissible property schema the
/// immutable material card supplies. Material names and chemistry strings are
/// never inspected. A card that supplies multiple schemas is ambiguous unless a
/// pinned per-property selection plan makes exactly one family resolvable.
#[derive(Clone, Debug, PartialEq)]
pub enum VisibleOpticalStatePoint {
    /// Opaque complex-index response sampled over the visible band.
    Conductor(VisibleConductorStatePoint),
    /// Homogeneous transmitting response with Cauchy dispersion and
    /// Beer-Lambert absorption.
    Dielectric(VisibleDielectricStatePoint),
    /// Sampled phase-index dispersion and spectral intensity absorption.
    TabulatedDielectric(VisibleTabulatedDielectricStatePoint),
    /// Homogeneous transmitting response with source-backed Sellmeier dispersion
    /// and the same Beer-Lambert absorption convention.
    DielectricSellmeier(VisibleSellmeierStatePoint),
}

impl VisibleOpticalStatePoint {
    /// Complete card/state/property-use bundle for the selected family.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        match self {
            Self::Conductor(state) => state.resolved(),
            Self::Dielectric(state) => state.resolved(),
            Self::TabulatedDielectric(state) => state.resolved(),
            Self::DielectricSellmeier(state) => state.resolved(),
        }
    }

    /// Extend this exact optical snapshot with name-disjoint source requirements.
    /// The original family, absorption schema and every selected optical
    /// receipt remain fixed. This permits a wave consumer to retain explicitly
    /// sourced permeability in the SAME bundle without reselecting its optics.
    /// The ordinary immutable-card, coordinate and property-count admission
    /// applies atomically; the added properties participate in later refreshes.
    pub fn with_additional_requirements(
        &self,
        card: &MaterialCard,
        requirements: &[ScalarPropertyRequirement],
        selection: MaterialPropertySelection,
    ) -> Result<Self, MaterialStatePointError> {
        // Scalar optical reconstruction uses unique canonical names. The
        // generic material bundle also permits distinct same-name tensor keys;
        // adding one here cannot shadow an already selected optical property.
        let count = self.resolved().properties().len().saturating_add(requirements.len());
        if count > MAX_MATERIAL_STATE_PROPERTIES {
            return Err(MaterialStatePointError::RequirementCount {
                observed: count,
                maximum: MAX_MATERIAL_STATE_PROPERTIES,
            });
        }
        for requirement in requirements {
            if self.resolved().properties().iter().any(|property| {
                property.requirement().name() == requirement.name()
            }) {
                return Err(MaterialStatePointError::DuplicateRequirement {
                    property: requirement.name().to_owned(),
                });
            }
        }
        let resolved = self
            .resolved()
            .with_additional_requirements(card, requirements, selection)?;
        match self {
            Self::Conductor(_) => {
                VisibleConductorStatePoint::try_from_material(resolved).map(Self::Conductor)
            }
            Self::Dielectric(source) => visible_dielectric_from_resolved(
                resolved,
                matches!(source.absorption(), VisibleDielectricAbsorption::Spectral { .. }),
            )
            .map(Self::Dielectric),
            Self::TabulatedDielectric(_) => {
                visible_tabulated_dielectric_from_resolved(resolved).map(Self::TabulatedDielectric)
            }
            Self::DielectricSellmeier(source) => sellmeier::visible_sellmeier_from_resolved(
                resolved,
                matches!(source.absorption(), VisibleDielectricAbsorption::Spectral { .. }),
            )
            .map(Self::DielectricSellmeier),
        }
    }

    /// Refresh the original optical family and source claims at a new complete
    /// physical condition. A different family becoming available does not
    /// replace the admitted law. All original quantity conventions, validity
    /// domains and consumer admissibility remain binding.
    pub fn at_query_point(
        &self,
        card: &MaterialCard,
        point: &QueryPoint,
    ) -> Result<Self, MaterialStatePointError> {
        match self {
            Self::Conductor(state) => state.at_query_point(card, point).map(Self::Conductor),
            Self::Dielectric(state) => state.at_query_point(card, point).map(Self::Dielectric),
            Self::TabulatedDielectric(state) => state
                .at_query_point(card, point)
                .map(Self::TabulatedDielectric),
            Self::DielectricSellmeier(state) => state
                .at_query_point(card, point)
                .map(Self::DielectricSellmeier),
        }
    }
}

impl VisibleDielectricStatePoint {
    /// Complete card/state/property-use bundle.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Cauchy `(A, B_m2, C_m4)` coefficients.
    #[must_use]
    pub const fn cauchy_coefficients_si(&self) -> [f64; 3] {
        self.cauchy_coefficients_si
    }

    /// Absorption in its original source parameterization.
    #[must_use]
    pub const fn absorption(&self) -> VisibleDielectricAbsorption {
        self.absorption
    }

    /// Reevaluate the same Cauchy and absorption claims together. The admitted
    /// spectral or RGB parameterization is retained; newly available spectra
    /// cannot substitute for an original RGB law, or vice versa. Refresh also
    /// reapplies the passive-transmittance bound before returning a candidate.
    pub fn at_query_point(
        &self,
        card: &MaterialCard,
        point: &QueryPoint,
    ) -> Result<Self, MaterialStatePointError> {
        visible_dielectric_from_resolved(
            self.resolved.at_query_point(card, point)?,
            matches!(
                self.absorption,
                VisibleDielectricAbsorption::Spectral { .. }
            ),
        )
    }
}

impl VisibleConductorStatePoint {
    /// Adopt all eighteen canonical optical knots from one complete material
    /// snapshot, retaining every other selected property and receipt unchanged.
    /// The knots describe fixed vacuum wavelengths; their values may depend on
    /// held external conditions, but not an additional unowned frequency, field
    /// or deformation coordinate. No interpolation or material preset is added.
    ///
    /// # Errors
    /// Missing/ambiguous knots, noncanonical quantities or source coordinates,
    /// nonpositive real index, or negative extinction. The original requirement
    /// may be more permissive; every adopted and refreshed value is rechecked.
    pub fn try_from_material(
        resolved: ResolvedMaterialStatePoint,
    ) -> Result<Self, MaterialStatePointError> {
        for (names, admissibility) in [
            (
                VISIBLE_COMPLEX_IOR_ETA_PROPERTIES,
                ScalarAdmissibility::StrictlyPositive,
            ),
            (
                VISIBLE_COMPLEX_IOR_K_PROPERTIES,
                ScalarAdmissibility::NonNegative,
            ),
        ] {
            for name in names {
                let property = resolved.property(name).ok_or_else(|| {
                    MaterialStatePointError::InvalidRequirement {
                        property: name.to_owned(),
                        reason: "visible complex-index knot is missing or ambiguous",
                    }
                })?;
                if !property
                    .requirement()
                    .matches_key(&PropertyKey::new(name, Dims::NONE))
                    || !property.is_static_at_fixed_external_conditions()
                {
                    return Err(MaterialStatePointError::InvalidRequirement {
                        property: name.to_owned(),
                        reason: "visible complex-index knots require canonical dimensionless scalars at fixed external conditions",
                    });
                }
                if !admissibility.admits(property.value_si()) {
                    return Err(MaterialStatePointError::OutsideConsumerDomain {
                        property: name.to_owned(),
                        value: property.value_si(),
                        admissibility,
                    });
                }
            }
        }
        Ok(visible_conductor_from_resolved(resolved))
    }

    /// Complete card/state/property-use bundle.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        &self.resolved
    }

    /// Canonical visible-band complex-index samples.
    #[must_use]
    pub const fn samples(&self) -> &[VisibleComplexIndexSample; 9] {
        &self.samples
    }

    /// Reevaluate every eta/k knot from its original source claim at one new
    /// complete condition. Missing support or nonphysical values refuse the
    /// whole candidate without changing the original table.
    pub fn at_query_point(
        &self,
        card: &MaterialCard,
        point: &QueryPoint,
    ) -> Result<Self, MaterialStatePointError> {
        Self::try_from_material(self.resolved.at_query_point(card, point)?)
    }
}

/// Resolve a visible complex-index table at one exact material state point.
///
/// No chemistry name selects optical constants. All eighteen dimensionless
/// values must exist in the supplied card and be valid at `point`; the entire
/// table refuses atomically on missing, ambiguous, extrapolated, wrongly
/// dimensioned, or nonphysical data.
pub fn resolve_visible_conductor_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<VisibleConductorStatePoint, MaterialStatePointError> {
    let mut requirements = Vec::with_capacity(18);
    for name in VISIBLE_COMPLEX_IOR_ETA_PROPERTIES {
        requirements.push(ScalarPropertyRequirement::try_new(
            name,
            Dims::NONE,
            ScalarAdmissibility::StrictlyPositive,
        )?);
    }
    for name in VISIBLE_COMPLEX_IOR_K_PROPERTIES {
        requirements.push(ScalarPropertyRequirement::try_new(
            name,
            Dims::NONE,
            ScalarAdmissibility::NonNegative,
        )?);
    }
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    VisibleConductorStatePoint::try_from_material(resolved)
}

fn visible_conductor_from_resolved(
    resolved: ResolvedMaterialStatePoint,
) -> VisibleConductorStatePoint {
    let samples = core::array::from_fn(|index| VisibleComplexIndexSample {
        wavelength_nm: VISIBLE_COMPLEX_IOR_WAVELENGTHS_NM[index],
        eta: resolved
            .property(VISIBLE_COMPLEX_IOR_ETA_PROPERTIES[index])
            .expect("canonical eta requirement was resolved")
            .value_si(),
        k: resolved
            .property(VISIBLE_COMPLEX_IOR_K_PROPERTIES[index])
            .expect("canonical extinction requirement was resolved")
            .value_si(),
    });
    VisibleConductorStatePoint { resolved, samples }
}

/// Resolve a homogeneous visible dielectric at one exact material state.
///
/// No chemistry name selects an optical model. Cauchy dispersion and either
/// nine intensity-absorption knots or an RGB transmittance/distance reference
/// must resolve from one immutable card at the same state. Spectral absorption
/// has an explicit power-neper-per-metre quantity kind; amplitude coefficients
/// are refused even though their dimensions match.
///
/// The presence of any spectral property selects the complete spectral schema;
/// missing, wrongly typed or out-of-domain knots never fall back to RGB.
/// Simultaneously declared spectral and RGB schemas require an explicit
/// `PinnedByProperty` plan selecting one, or resolution refuses ambiguity.
pub fn resolve_visible_dielectric_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<VisibleDielectricStatePoint, MaterialStatePointError> {
    let spectral = visible_dielectric_uses_spectral_absorption(card, &selection)?;
    let mut requirements = Vec::with_capacity(if spectral { 12 } else { 7 });
    requirements.push(ScalarPropertyRequirement::try_new(
        VISIBLE_DIELECTRIC_CAUCHY_A_PROPERTY,
        Dims::NONE,
        ScalarAdmissibility::StrictlyPositive,
    )?);
    requirements.push(ScalarPropertyRequirement::try_new(
        VISIBLE_DIELECTRIC_CAUCHY_B_M2_PROPERTY,
        LENGTH_SQUARED_DIMS,
        ScalarAdmissibility::NonNegative,
    )?);
    requirements.push(ScalarPropertyRequirement::try_new(
        VISIBLE_DIELECTRIC_CAUCHY_C_M4_PROPERTY,
        LENGTH_FOURTH_DIMS,
        ScalarAdmissibility::NonNegative,
    )?);
    append_visible_dielectric_absorption_requirements(&mut requirements, spectral)?;
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    visible_dielectric_from_resolved(resolved, spectral)
}

fn visible_dielectric_from_resolved(
    resolved: ResolvedMaterialStatePoint,
    spectral: bool,
) -> Result<VisibleDielectricStatePoint, MaterialStatePointError> {
    let value = |name: &str| {
        resolved
            .property(name)
            .expect("canonical visible-dielectric requirement was resolved")
            .value_si()
    };
    let absorption = visible_dielectric_absorption(&resolved, spectral)?;
    Ok(VisibleDielectricStatePoint {
        cauchy_coefficients_si: [
            value(VISIBLE_DIELECTRIC_CAUCHY_A_PROPERTY),
            value(VISIBLE_DIELECTRIC_CAUCHY_B_M2_PROPERTY),
            value(VISIBLE_DIELECTRIC_CAUCHY_C_M4_PROPERTY),
        ],
        absorption,
        resolved,
    })
}

fn visible_dielectric_uses_spectral_absorption(
    card: &MaterialCard,
    selection: &MaterialPropertySelection,
) -> Result<bool, MaterialStatePointError> {
    let declares = |name: &str| match selection {
        MaterialPropertySelection::PinnedByProperty(plan) => {
            plan.iter().any(|(property, _)| property == name)
        }
        _ => !card.claims_for(name).is_empty(),
    };
    let spectral = VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES
        .iter()
        .any(|name| declares(name));
    let rgb = VISIBLE_DIELECTRIC_TRANSMITTANCE_PROPERTIES
        .iter()
        .any(|name| declares(name))
        || declares(VISIBLE_DIELECTRIC_REFERENCE_DISTANCE_M_PROPERTY);
    if spectral && rgb {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "ambiguous_visible_dielectric_absorption",
        });
    }
    Ok(spectral)
}

fn append_visible_dielectric_absorption_requirements(
    requirements: &mut Vec<ScalarPropertyRequirement>,
    spectral: bool,
) -> Result<(), MaterialStatePointError> {
    if spectral {
        for name in VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES {
            requirements.push(ScalarPropertyRequirement::try_with_quantity(
                name,
                VISIBLE_DIELECTRIC_ABSORPTION_QUANTITY,
                ScalarAdmissibility::NonNegative,
            )?);
        }
    } else {
        for name in VISIBLE_DIELECTRIC_TRANSMITTANCE_PROPERTIES {
            requirements.push(ScalarPropertyRequirement::try_new(
                name,
                Dims::NONE,
                ScalarAdmissibility::StrictlyPositive,
            )?);
        }
        requirements.push(ScalarPropertyRequirement::try_new(
            VISIBLE_DIELECTRIC_REFERENCE_DISTANCE_M_PROPERTY,
            Dims([1, 0, 0, 0, 0, 0]),
            ScalarAdmissibility::StrictlyPositive,
        )?);
    }
    Ok(())
}

fn visible_dielectric_absorption(
    resolved: &ResolvedMaterialStatePoint,
    spectral: bool,
) -> Result<VisibleDielectricAbsorption, MaterialStatePointError> {
    let value = |name: &str| {
        resolved
            .property(name)
            .expect("canonical visible-dielectric absorption requirement was resolved")
            .value_si()
    };
    let absorption = if spectral {
        VisibleDielectricAbsorption::Spectral {
            absorption_per_m: VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES.map(value),
        }
    } else {
        let transmittance_linear_rgb = VISIBLE_DIELECTRIC_TRANSMITTANCE_PROPERTIES.map(value);
        if transmittance_linear_rgb.iter().any(|value| *value > 1.0) {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "visible_dielectric_reference_transmittance",
            });
        }
        VisibleDielectricAbsorption::ReferenceRgb {
            transmittance_linear_rgb,
            reference_distance_m: value(VISIBLE_DIELECTRIC_REFERENCE_DISTANCE_M_PROPERTY),
        }
    };
    Ok(absorption)
}

/// Resolve a tabulated visible dielectric at one exact material state.
///
/// Every phase-index and absorption sample must resolve from the same card and
/// query point. Phase indices outside the renderer's `[1, 3]` domain, negative
/// absorption, missing samples, wrong quantity kinds and extrapolation refuse.
/// Absorption uses the same explicit power-neper-per-metre convention as the
/// Cauchy dielectric's spectral absorption; amplitude coefficients cannot fill it.
/// This resolver neither fits the spectrum nor promotes source authority.
pub fn resolve_visible_tabulated_dielectric_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<VisibleTabulatedDielectricStatePoint, MaterialStatePointError> {
    let mut requirements = Vec::with_capacity(18);
    for name in VISIBLE_DIELECTRIC_IOR_PROPERTIES {
        requirements.push(ScalarPropertyRequirement::try_new(
            name,
            Dims::NONE,
            ScalarAdmissibility::StrictlyPositive,
        )?);
    }
    append_visible_dielectric_absorption_requirements(&mut requirements, true)?;
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    visible_tabulated_dielectric_from_resolved(resolved)
}

fn visible_tabulated_dielectric_from_resolved(
    resolved: ResolvedMaterialStatePoint,
) -> Result<VisibleTabulatedDielectricStatePoint, MaterialStatePointError> {
    let value = |name: &str| {
        resolved
            .property(name)
            .expect("canonical tabulated-dielectric requirement was resolved")
            .value_si()
    };
    let samples = core::array::from_fn(|index| VisibleDielectricSample {
        wavelength_nm: VISIBLE_DIELECTRIC_WAVELENGTHS_NM[index],
        phase_index: value(VISIBLE_DIELECTRIC_IOR_PROPERTIES[index]),
        absorption_per_m: value(VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES[index]),
    });
    if samples
        .iter()
        .any(|sample| !(1.0..=3.0).contains(&sample.phase_index))
    {
        return Err(MaterialStatePointError::InvalidDerived {
            quantity: "visible_dielectric_phase_index",
        });
    }
    Ok(VisibleTabulatedDielectricStatePoint { resolved, samples })
}

/// Resolve exactly one visible optical constitutive family from card data.
///
/// This is the generic material-to-rendering ingress. It admits a family only
/// when every required property resolves at the caller's exact state point.
/// Partial schemas never receive defaults, and multiple simultaneously complete
/// schemas refuse rather than being selected by material name or call order.
pub fn resolve_visible_optical_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<VisibleOpticalStatePoint, VisibleOpticalStatePointError> {
    let conductor = resolve_visible_conductor_state_point(card, point, selection.clone());
    let dielectric = resolve_visible_dielectric_state_point(card, point, selection.clone());
    let tabulated = resolve_visible_tabulated_dielectric_state_point(card, point, selection.clone());
    let sellmeier = resolve_visible_sellmeier_state_point(card, point, selection);
    match (conductor, dielectric, tabulated, sellmeier) {
        (Ok(conductor), Err(_), Err(_), Err(_)) => {
            Ok(VisibleOpticalStatePoint::Conductor(conductor))
        }
        (Err(_), Ok(dielectric), Err(_), Err(_)) => {
            Ok(VisibleOpticalStatePoint::Dielectric(dielectric))
        }
        (Err(_), Err(_), Ok(tabulated), Err(_)) => {
            Ok(VisibleOpticalStatePoint::TabulatedDielectric(tabulated))
        }
        (Err(_), Err(_), Err(_), Ok(sellmeier)) => {
            Ok(VisibleOpticalStatePoint::DielectricSellmeier(sellmeier))
        }
        (Err(conductor), Err(dielectric), Err(tabulated), Err(sellmeier)) => {
            Err(VisibleOpticalStatePointError::NoCompleteFamily {
                conductor: Box::new(conductor),
                dielectric: Box::new(dielectric),
                tabulated_dielectric: Box::new(tabulated),
                sellmeier: Box::new(sellmeier),
            })
        }
        _ => Err(VisibleOpticalStatePointError::AmbiguousFamilies),
    }
}

impl IsotropicSolidStatePoint {
    /// Complete evidence-bearing property bundle.
    #[must_use]
    pub const fn resolved(&self) -> &ResolvedMaterialStatePoint {
        self.elastic.resolved()
    }

    /// Elastic projection and its original independent source roles.
    #[must_use]
    pub const fn elastic_state(&self) -> &IsotropicElasticStatePoint {
        &self.elastic
    }

    /// Physical solid identity, including selected elastic and yield roles.
    /// Canonical density/Young/Poisson/yield states retain their original identity.
    #[must_use]
    pub const fn identity(&self) -> ContentHash {
        self.identity
    }

    /// Original source requirement supplying the positive yield limit.
    #[must_use]
    pub const fn yield_requirement(&self) -> &ScalarPropertyRequirement {
        &self.yield_requirement
    }

    /// Density at the queried state [kg/m3].
    #[must_use]
    pub const fn density_kg_m3(&self) -> f64 {
        self.elastic.density_kg_m3()
    }

    /// Young's modulus at the queried state [Pa].
    #[must_use]
    pub const fn young_modulus_pa(&self) -> f64 {
        self.elastic.young_modulus_pa()
    }

    /// Isotropic Poisson ratio at the queried state.
    #[must_use]
    pub const fn poisson_ratio(&self) -> f64 {
        self.elastic.poisson_ratio()
    }

    /// Yield stress at the queried state [Pa].
    #[must_use]
    pub const fn yield_stress_pa(&self) -> f64 {
        self.yield_stress_pa
    }

    /// Hertz reduced modulus against another isotropic solid [Pa].
    ///
    /// This is the standard two-half-space combination
    /// `1/E* = (1-nu_a^2)/E_a + (1-nu_b^2)/E_b`.  The returned identity binds
    /// both complete resolved material bundles in their ordered surface roles.
    /// Independent bulk/shear sources retain their original moduli: converting
    /// back through E and nu loses accuracy near the auxetic limit nu = -1.
    pub fn reduced_modulus_against(
        &self,
        other: &Self,
    ) -> Result<ResolvedReducedModulus, MaterialStatePointError> {
        let [(modulus_a, factor_a), (modulus_b, factor_b)] = [self, other].map(|solid| {
            let elastic = solid.elastic_state();
            if elastic.derivation().is_some_and(|derivation| {
                !matches!(
                    derivation.parameters(),
                    IsotropicElasticParameters::YoungPoisson { .. }
                )
            }) {
                // Half-space compliance is factor/G. With independent K/G,
                // factor = (3K+4G)/(4(3K+G)); normalize before the sums so
                // neither extreme modulus ratio can overflow.
                let shear = elastic.shear_modulus_pa();
                let bulk = elastic.bulk_modulus_pa();
                let factor = if bulk >= shear {
                    let ratio = shear / bulk;
                    (0.75 + ratio) / (3.0 + ratio)
                } else {
                    let ratio = bulk / shear;
                    (0.75 * ratio + 1.0) / (3.0 * ratio + 1.0)
                };
                (shear, factor)
            } else {
                // Preserve directly sourced E/nu too. Factoring 1-nu^2
                // avoids cancellation and does not require a derived G.
                let poisson = solid.poisson_ratio();
                (solid.young_modulus_pa(), (1.0 - poisson) * (1.0 + poisson))
            }
        });
        // Combine the half-spaces without forming either reciprocal modulus
        // or an overflowing sum. The smaller source modulus sets the scale.
        let value_pa = if modulus_a <= modulus_b {
            modulus_a / (factor_a + factor_b * (modulus_a / modulus_b))
        } else {
            modulus_b / (factor_b + factor_a * (modulus_b / modulus_a))
        };
        if !value_pa.is_finite() || value_pa <= 0.0 {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "hertz_reduced_modulus_pa",
            });
        }
        let mut hasher = DomainHasher::new("org.frankensim.fs-material.reduced-modulus.v1");
        hasher.update(self.identity().as_bytes());
        hasher.update(other.identity().as_bytes());
        hasher.update(&value_pa.to_bits().to_le_bytes());
        Ok(ResolvedReducedModulus {
            value_pa,
            surface_a_state_identity: self.identity(),
            surface_b_state_identity: other.identity(),
            identity: hasher.finalize(),
        })
    }
}

/// Resolve the canonical isotropic elastic properties at one state point.
pub fn resolve_isotropic_solid_state_point(
    card: &MaterialCard,
    point: &QueryPoint,
    selection: MaterialPropertySelection,
) -> Result<IsotropicSolidStatePoint, MaterialStatePointError> {
    let requirements = [
        ScalarPropertyRequirement::try_new(
            DENSITY_PROPERTY,
            Density::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )?,
        ScalarPropertyRequirement::try_new(
            POISSON_RATIO_PROPERTY,
            Dims::NONE,
            ScalarAdmissibility::OpenInterval {
                lower: -1.0,
                upper: 0.5,
            },
        )?,
        ScalarPropertyRequirement::try_new(
            YIELD_STRESS_PROPERTY,
            Pressure::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )?,
        ScalarPropertyRequirement::try_new(
            YOUNG_MODULUS_PROPERTY,
            Pressure::DIMS,
            ScalarAdmissibility::StrictlyPositive,
        )?,
    ];
    let resolved = resolve_material_state_point(card, point, &requirements, selection)?;
    IsotropicSolidStatePoint::try_from_resolved(resolved)
}

/// Ordered two-material Hertz elasticity derived from resolved state points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedReducedModulus {
    /// Reduced modulus [Pa].
    pub value_pa: f64,
    /// Ordered surface-A resolved-state identity.
    pub surface_a_state_identity: ContentHash,
    /// Ordered surface-B resolved-state identity.
    pub surface_b_state_identity: ContentHash,
    /// Identity binding both ordered states and the derived value.
    pub identity: ContentHash,
}

fn resolved_identity(
    domain: &'static str,
    typed_domain: &'static str,
    card_identity: ContentHash,
    query_point: &[(String, f64)],
    properties: &[ResolvedScalarProperty],
) -> ContentHash {
    let typed = properties
        .iter()
        .any(|property| property.requirement.quantity.semantic_type().is_some());
    let mut hasher = DomainHasher::new(if typed { typed_domain } else { domain });
    hasher.update(card_identity.as_bytes());
    hasher.update(&(query_point.len() as u64).to_le_bytes());
    for (axis, value) in query_point {
        hasher.update(&(axis.len() as u64).to_le_bytes());
        hasher.update(axis.as_bytes());
        hasher.update(&value.to_bits().to_le_bytes());
    }
    hasher.update(&(properties.len() as u64).to_le_bytes());
    for property in properties {
        hasher.update(&(property.requirement.name.len() as u64).to_le_bytes());
        hasher.update(property.requirement.name.as_bytes());
        if typed {
            hasher.update(&property.requirement.quantity.canonical_bytes());
        } else {
            // Preserve the exact v1 preimage for dimension-only bundles.
            for exponent in property.requirement.dims().0 {
                hasher.update(&exponent.to_le_bytes());
            }
        }
        property.requirement.admissibility.encode(&mut hasher);
        hasher.update(&property.value_si().to_bits().to_le_bytes());
        hasher.update(property.receipt_identity.as_bytes());
    }
    hasher.finalize()
}

/// Typed, fail-closed material state-point refusal.
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialStatePointError {
    /// Requirement count was empty or exceeded the bounded bundle cap.
    RequirementCount {
        /// Offered count.
        observed: usize,
        /// Maximum admitted count.
        maximum: usize,
    },
    /// One requirement was malformed.
    InvalidRequirement {
        /// Offending property name.
        property: String,
        /// Stable explanation.
        reason: &'static str,
    },
    /// One property was required more than once.
    DuplicateRequirement {
        /// Duplicate property key.
        property: String,
    },
    /// A per-property pin plan did not cover the canonical requirement set exactly.
    InvalidSelectionPlan,
    /// The immutable material database refused a query.
    Query {
        /// Property being resolved.
        property: String,
        /// Exact matdb refusal, including out-of-domain and ambiguity cases.
        source: MatDbError,
    },
    /// The selected property does not continuously support a physical path.
    Support {
        /// Property whose path was requested.
        property: String,
        /// Original source-domain, interpolation, coordinate or selection refusal.
        source: Box<fs_matdb::PropertySupportError>,
    },
    /// The selected claim has different dimensions from the consuming operator.
    DimensionMismatch {
        /// Property being resolved.
        property: String,
        /// Consumer-required dimensions.
        expected: Dims,
        /// Claim dimensions.
        found: Dims,
    },
    /// A finite selected value lies outside the consumer's constitutive domain.
    OutsideConsumerDomain {
        /// Property being resolved.
        property: String,
        /// Selected SI value.
        value: f64,
        /// Required numerical domain.
        admissibility: ScalarAdmissibility,
    },
    /// A property receipt was not portable under the current receipt schema.
    Receipt {
        /// Property being resolved.
        property: String,
        /// Exact portable-receipt refusal.
        source: PropertyUsageReceiptError,
    },
    /// A derived physical property was non-finite or outside its mathematical domain.
    InvalidDerived {
        /// Stable derived quantity name.
        quantity: &'static str,
    },
}

impl fmt::Display for MaterialStatePointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for MaterialStatePointError {}

/// Typed refusal from data-driven visible optical-family selection.
#[derive(Clone, Debug, PartialEq)]
pub enum VisibleOpticalStatePointError {
    /// No supported optical property schema resolved completely.
    NoCompleteFamily {
        /// Exact refusal from the complex-index conductor schema.
        conductor: Box<MaterialStatePointError>,
        /// Exact refusal from the Cauchy/Beer-Lambert dielectric schema.
        dielectric: Box<MaterialStatePointError>,
        /// Exact refusal from the sampled phase-index/absorption schema.
        tabulated_dielectric: Box<MaterialStatePointError>,
        /// Exact refusal from the Sellmeier/Beer-Lambert dielectric schema.
        sellmeier: Box<MaterialStatePointError>,
    },
    /// Multiple schemas resolved, so property presence alone cannot select one
    /// constitutive interpretation without inventing caller intent.
    AmbiguousFamilies,
}

impl fmt::Display for VisibleOpticalStatePointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for VisibleOpticalStatePointError {}

#[cfg(test)]
mod tests {
    use fs_evidence::ValidityDomain;
    use fs_matdb::{
        ClaimSet, InterpolationPolicy, MaterialStateId, PropertyClaim, PropertyKey, PropertyValue,
        Provenance, SurfaceSpec, SystemContext, UncertaintyModel,
    };

    use super::*;

    fn claim(
        name: &str,
        dims: Dims,
        knots: Vec<(f64, f64)>,
        upper_temperature_k: f64,
    ) -> PropertyClaim {
        PropertyClaim {
            key: PropertyKey::new(name, dims),
            value: PropertyValue::Curve {
                abscissa: "T".to_owned(),
                abscissa_dims: fs_qty::Temperature::DIMS,
                knots,
                dims,
            },
            validity: ValidityDomain::unconstrained().with("T", 250.0, upper_temperature_k),
            uncertainty: UncertaintyModel::RelativeHalfWidth {
                fraction: 0.01,
                confidence: 0.95,
            },
            interpolation: InterpolationPolicy::LinearInside,
            observations: Vec::new(),
            provenance: Provenance {
                source: format!("synthetic {name} curve"),
                license: "CC0-1.0".to_owned(),
                artifact: None,
            },
        }
    }

    // Synthetic independent curves exercise source plumbing, not a measured
    // material model or a claim about joint physical validity.
    fn multiaxis_refresh_fixture() -> (MaterialCard, ResolvedMaterialStatePoint) {
        let axes = [
            (
                "T",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::AbsoluteTemperature,
                    ValueForm::Static,
                )),
                300.0,
                400.0,
            ),
            (
                "pressure",
                QuantitySpec::dimensional(Pressure::DIMS),
                100_000.0,
                200_000.0,
            ),
            ("moisture", QuantitySpec::dimensional(Dims::NONE), 0.0, 1.0),
            (
                "shear_rate",
                QuantitySpec::dimensional(Dims([0, 0, -1, 0, 0, 0])),
                0.0,
                100.0,
            ),
        ];
        let mut validity = ValidityDomain::unconstrained();
        let mut point = QueryPoint::new();
        for (axis, quantity, low, high) in axes {
            validity = validity.with_quantity(axis, quantity, low, high);
            point = point.with_quantity(axis, quantity, low).unwrap();
        }
        let conductivity = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::ThermalConductivity,
            ValueForm::Static,
        ));
        let mut claims = ClaimSet::new();
        let mut requirements = Vec::new();
        for (name, quantity, axis_index, values) in [
            (
                DENSITY_PROPERTY,
                QuantitySpec::dimensional(Density::DIMS),
                1,
                [1000.0, 1100.0],
            ),
            (
                YOUNG_MODULUS_PROPERTY,
                QuantitySpec::dimensional(Pressure::DIMS),
                0,
                [2e9, 1e9],
            ),
            (THERMAL_CONDUCTIVITY_PROPERTY, conductivity, 0, [0.5, 1.0]),
            (
                crate::conductor::ELECTRICAL_RESISTIVITY_PROPERTY,
                QuantitySpec::dimensional(crate::conductor::ELECTRICAL_RESISTIVITY_DIMS),
                2,
                [2e-7, 4e-7],
            ),
            (
                crate::liquid::DYNAMIC_VISCOSITY_PROPERTY,
                QuantitySpec::dimensional(crate::liquid::DYNAMIC_VISCOSITY_DIMS),
                3,
                [0.02, 0.01],
            ),
        ] {
            let (axis, axis_quantity, low, high) = axes[axis_index];
            let mut property = claim(name, quantity.dims(), vec![], 400.0);
            property.key = PropertyKey::with_quantity(name, quantity);
            property.validity = validity.clone();
            property.value = PropertyValue::Curve {
                abscissa: axis.into(),
                abscissa_dims: axis_quantity.dims(),
                knots: vec![(low, values[0]), (high, values[1])],
                dims: quantity.dims(),
            };
            claims.insert_claim(property).unwrap();
            requirements.push(
                ScalarPropertyRequirement::try_with_quantity(
                    name,
                    quantity,
                    ScalarAdmissibility::StrictlyPositive,
                )
                .unwrap(),
            );
        }
        let card = MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic multiaxis refresh fixture".into(),
                phase: "test".into(),
                process: "test".into(),
                revision: 0,
            },
            claims,
            vec![],
        )
        .unwrap();
        let state = resolve_material_state_point(
            &card,
            &point,
            &requirements,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        (card, state)
    }

    #[test]
    fn g0_refresh_updates_the_complete_multiphysics_bundle_at_one_new_query() {
        let (card, initial) = multiaxis_refresh_fixture();
        let retained = initial.clone();
        let point = initial
            .query()
            .with("T", 400.0)
            .unwrap()
            .with("pressure", 200_000.0)
            .unwrap()
            .with("moisture", 1.0)
            .unwrap()
            .with("shear_rate", 100.0)
            .unwrap();
        let refreshed = initial.at_query_point(&card, &point).unwrap();
        for (name, expected) in [
            (DENSITY_PROPERTY, 1100.0),
            (YOUNG_MODULUS_PROPERTY, 1e9),
            (THERMAL_CONDUCTIVITY_PROPERTY, 1.0),
            (crate::conductor::ELECTRICAL_RESISTIVITY_PROPERTY, 4e-7),
            (crate::liquid::DYNAMIC_VISCOSITY_PROPERTY, 0.01),
        ] {
            let before = initial.property(name).unwrap();
            let after = refreshed.property(name).unwrap();
            assert_eq!(after.value_si(), expected);
            assert_ne!(after.value_si(), before.value_si());
            assert_eq!(after.requirement(), before.requirement());
            assert_eq!(
                after.answer().receipt.selected,
                before.answer().receipt.selected
            );
            assert_eq!(
                after.answer().receipt.axis_quantities,
                *point.axis_quantities()
            );
            assert_eq!(
                after.answer().receipt.query_point.as_slice(),
                refreshed.query_point()
            );
            card.claims()
                .verify_receipt(&after.answer().receipt)
                .unwrap();
        }
        assert_eq!(refreshed.query(), point);
        assert_ne!(refreshed.identity(), initial.identity());
        assert_eq!(refreshed, initial.at_query_point(&card, &point).unwrap());
        assert_eq!(initial, retained);
    }

    #[test]
    fn g0_refresh_refuses_foreign_sources_schema_changes_and_partial_states() {
        let (card, initial) = multiaxis_refresh_fixture();
        let retained = initial.clone();
        // A later revision of the same state, with the same claims. assemble
        // starts a lineage at revision 0, so the successor comes from supersede.
        let foreign = MaterialCard::supersede(&card, card.claims().clone(), vec![]).unwrap();
        assert!(initial.at_query_point(&foreign, &initial.query()).is_err());
        let altered_temperature = initial
            .query()
            .with_quantity(
                "T",
                QuantitySpec::semantic(SemanticType::new(
                    QuantityKind::TemperatureDifference,
                    ValueForm::Static,
                )),
                300.0,
            )
            .unwrap();
        for point in [
            altered_temperature,
            initial.query().with("unmodeled_axis", 1.0).unwrap(),
            QueryPoint::new().with("T", 300.0).unwrap(),
            initial.query().with("shear_rate", 101.0).unwrap(),
        ] {
            assert!(initial.at_query_point(&card, &point).is_err());
            assert_eq!(initial, retained);
        }
        // Source support is sufficient, but a retained operator domain can be
        // narrower. Refresh cannot replace it with generic positivity.
        let mut requirements: Vec<_> = initial
            .properties()
            .iter()
            .map(|p| p.requirement().clone())
            .collect();
        requirements
            .iter_mut()
            .find(|r| r.name() == YOUNG_MODULUS_PROPERTY)
            .unwrap()
            .admissibility = ScalarAdmissibility::OpenInterval {
            lower: 1.5e9,
            upper: 2.5e9,
        };
        let bounded = resolve_material_state_point(
            &card,
            &initial.query(),
            &requirements,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        assert!(
            matches!(bounded.at_query_point(&card, &bounded.query().with("T", 400.0).unwrap()),
            Err(MaterialStatePointError::OutsideConsumerDomain { property, .. })
                if property == YOUNG_MODULUS_PROPERTY)
        );
        assert_eq!(initial, retained);
    }

    #[test]
    fn g0_frequency_applicability_converts_semantics_and_preserves_sources() {
        use fs_qty::semantic::FrequencyConvention::{Angular, Cyclic};
        let resolve = |axis: &str, quantity: Option<QuantitySpec>, band: Option<(f64, f64)>| {
            let mut claim = claim(YOUNG_MODULUS_PROPERTY, Pressure::DIMS, vec![], 400.0);
            claim.value = fs_matdb::PropertyValue::Scalar {
                value: 2e9,
                dims: Pressure::DIMS,
            };
            claim.interpolation = fs_matdb::InterpolationPolicy::ConstantWithinValidity;
            claim.validity = match (quantity, band) {
                (Some(q), Some((lo, hi))) => {
                    ValidityDomain::unconstrained().with_quantity(axis, q, lo, hi)
                }
                (None, Some((lo, hi))) => ValidityDomain::unconstrained().with(axis, lo, hi),
                (_, None) => ValidityDomain::unconstrained(),
            };
            let point = match quantity {
                Some(q) => QueryPoint::new().with_quantity(axis, q, 20.0).unwrap(),
                None => QueryPoint::new().with(axis, 20.0).unwrap(),
            };
            let mut claims = ClaimSet::new();
            claims.insert_claim(claim).unwrap();
            let card = MaterialCard::assemble(
                MaterialStateId {
                    chemistry: "synthetic frequency applicability".into(),
                    phase: "solid".into(),
                    process: "synthetic".into(),
                    revision: 0,
                },
                claims,
                vec![],
            )
            .unwrap();
            resolve_material_state_point(
                &card,
                &point,
                &[ScalarPropertyRequirement::try_new(
                    YOUNG_MODULUS_PROPERTY,
                    Pressure::DIMS,
                    ScalarAdmissibility::StrictlyPositive,
                )
                .unwrap()],
                MaterialPropertySelection::SingleClaimOnly,
            )
            .unwrap()
        };
        let frequency = |convention| {
            QuantitySpec::semantic(SemanticType::new(
                QuantityKind::Frequency(convention),
                ValueForm::Static,
            ))
        };
        for (axis, quantity, scale) in [
            ("omega", None, 1.0),
            (
                "omega",
                Some(QuantitySpec::dimensional(fs_qty::Frequency::DIMS)),
                1.0,
            ),
            ("response", Some(frequency(Angular)), 1.0),
            ("frequency", Some(frequency(Cyclic)), core::f64::consts::TAU),
            ("omega", Some(frequency(Cyclic)), core::f64::consts::TAU),
        ] {
            let state = resolve(axis, quantity, Some((10.0, 100.0)));
            let property = state.property(YOUNG_MODULUS_PROPERTY).unwrap();
            let before = property.answer().clone();
            assert_eq!(
                property.angular_frequency_band_rad_s().unwrap(),
                Some((10.0 * scale, 100.0 * scale))
            );
            assert_eq!(
                property.answer(),
                &before,
                "unit conversion cannot rewrite the source"
            );
        }
        for (axis, quantity) in [
            ("T", None),
            (
                "strain_rate",
                Some(QuantitySpec::dimensional(fs_qty::Frequency::DIMS)),
            ),
        ] {
            assert_eq!(
                resolve(axis, quantity, Some((10.0, 100.0)))
                    .property(YOUNG_MODULUS_PROPERTY)
                    .unwrap()
                    .angular_frequency_band_rad_s()
                    .unwrap(),
                None
            );
        }
        assert_eq!(
            resolve("frequency", Some(frequency(Cyclic)), None)
                .property(YOUNG_MODULUS_PROPERTY)
                .unwrap()
                .angular_frequency_band_rad_s()
                .unwrap(),
            None
        );
        for (quantity, band) in [
            (
                Some(QuantitySpec::dimensional(Pressure::DIMS)),
                (10.0, 100.0),
            ),
            (None, (-10.0, 100.0)),
            (Some(frequency(Cyclic)), (10.0, f64::MAX)),
        ] {
            assert!(
                resolve("omega", quantity, Some(band))
                    .property(YOUNG_MODULUS_PROPERTY)
                    .unwrap()
                    .angular_frequency_band_rad_s()
                    .is_err()
            );
        }
    }

    #[test]
    fn g0_frequency_applicability_refuses_independent_frequency_coordinates() {
        use fs_qty::semantic::FrequencyConvention::Cyclic;
        let frequency = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Frequency(Cyclic),
            ValueForm::Static,
        ));
        let mut source = claim(YOUNG_MODULUS_PROPERTY, Pressure::DIMS, vec![], 400.0);
        source.value = fs_matdb::PropertyValue::Scalar {
            value: 2e9,
            dims: Pressure::DIMS,
        };
        source.interpolation = fs_matdb::InterpolationPolicy::ConstantWithinValidity;
        source.validity = ValidityDomain::unconstrained().with("omega", 1.0, 1000.0);
        let mut claims = ClaimSet::new();
        claims.insert_claim(source).unwrap();
        let card = MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic frequency ambiguity".into(),
                phase: "solid".into(),
                process: "synthetic".into(),
                revision: 0,
            },
            claims,
            vec![],
        )
        .unwrap();
        // Even if a claim bounds only one axis, the consumer cannot presume
        // that a separate pump frequency names the same physical variable.
        let point = QueryPoint::new()
            .with("omega", 100.0)
            .unwrap()
            .with_quantity("pump_frequency", frequency, 100.0)
            .unwrap();
        let state = resolve_material_state_point(
            &card,
            &point,
            &[ScalarPropertyRequirement::try_new(
                YOUNG_MODULUS_PROPERTY,
                Pressure::DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap()],
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        assert!(matches!(
            state
                .property(YOUNG_MODULUS_PROPERTY)
                .unwrap()
                .angular_frequency_band_rad_s(),
            Err(MaterialStatePointError::InvalidDerived {
                quantity: "loss applicability requires one unambiguous frequency coordinate",
            })
        ));
    }

    #[test]
    fn g0_fixed_temperature_coefficients_respect_source_axes_and_temperature_kinds() {
        let temperature = fs_qty::Temperature::DIMS;
        let frequency = fs_qty::Frequency::DIMS;
        let absolute = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let difference = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::TemperatureDifference,
            ValueForm::Static,
        ));
        let angular = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Frequency(fs_qty::semantic::FrequencyConvention::Angular),
            ValueForm::Static,
        ));
        let cyclic = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Frequency(fs_qty::semantic::FrequencyConvention::Cyclic),
            ValueForm::Static,
        ));
        for (axis, dims, quantity, lo, at, expected) in [
            ("T", temperature, Some(absolute), 300.0, 325.0, true),
            (
                "temperature",
                temperature,
                Some(absolute),
                300.0,
                325.0,
                true,
            ),
            (
                "temperature",
                temperature,
                Some(QuantitySpec::dimensional(temperature)),
                300.0,
                325.0,
                false,
            ),
            ("T", temperature, Some(absolute), 300.0, 300.0, true),
            ("T", temperature, None, 300.0, 325.0, true),
            (
                "T",
                temperature,
                Some(QuantitySpec::dimensional(temperature)),
                300.0,
                325.0,
                true,
            ),
            ("T", temperature, Some(difference), 300.0, 325.0, false),
            ("omega", frequency, Some(angular), 300.0, 325.0, false),
            ("frequency", frequency, Some(cyclic), 300.0, 325.0, false),
            ("T", frequency, Some(angular), 300.0, 325.0, false),
            ("moisture", Dims::NONE, None, 300.0, 325.0, false),
            ("T", temperature, None, 0.0, 0.0, false),
            ("T", temperature, None, -400.0, -325.0, false),
        ] {
            let mut property = claim(YOUNG_MODULUS_PROPERTY, Pressure::DIMS, vec![], lo + 100.0);
            property.value = PropertyValue::Curve {
                abscissa: axis.into(),
                abscissa_dims: dims,
                knots: vec![(lo, 2e9), (lo + 100.0, 4e9)],
                dims: Pressure::DIMS,
            };
            property.validity = match quantity {
                Some(quantity) => {
                    ValidityDomain::unconstrained().with_quantity(axis, quantity, lo, lo + 100.0)
                }
                None => ValidityDomain::unconstrained().with(axis, lo, lo + 100.0),
            };
            let point = match quantity {
                Some(quantity) => QueryPoint::new().with_quantity(axis, quantity, at).unwrap(),
                None => QueryPoint::new().with(axis, at).unwrap(),
            };
            let mut claims = ClaimSet::new();
            let id = claims.insert_claim(property).unwrap();
            let card = MaterialCard::assemble(
                MaterialStateId {
                    chemistry: "synthetic axis classification".into(),
                    phase: "solid".into(),
                    process: "synthetic".into(),
                    revision: 0,
                },
                claims,
                vec![],
            )
            .unwrap();
            let requirement = ScalarPropertyRequirement::try_new(
                YOUNG_MODULUS_PROPERTY,
                Pressure::DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap();
            let state = resolve_material_state_point(
                &card,
                &point,
                &[requirement],
                MaterialPropertySelection::PinnedByProperty(vec![(
                    YOUNG_MODULUS_PROPERTY.into(),
                    id,
                )]),
            )
            .unwrap();
            let resolved = state.property(YOUNG_MODULUS_PROPERTY).unwrap();
            assert_eq!(
                resolved.is_constant_at_fixed_temperature(),
                expected,
                "{axis}/{quantity:?} at {at}"
            );
            let original = card
                .claims()
                .query_pinned(YOUNG_MODULUS_PROPERTY, &point, id)
                .unwrap();
            assert_eq!(
                resolved.answer(),
                &original,
                "classification cannot rewrite evidence"
            );
            assert_ne!(
                resolved.answer().receipt.decision,
                fs_matdb::EvaluationDecision::ConstantWithinValidity
            );
        }
    }

    #[test]
    fn g0_fixed_temperature_coefficients_follow_the_selected_claim() {
        let mut claims = ClaimSet::new();
        let mut ids = Vec::new();
        for (axis, dims) in [
            ("T", fs_qty::Temperature::DIMS),
            ("omega", fs_qty::Frequency::DIMS),
        ] {
            let mut property = claim(YOUNG_MODULUS_PROPERTY, Pressure::DIMS, vec![], 400.0);
            property.value = PropertyValue::Curve {
                abscissa: axis.into(),
                abscissa_dims: dims,
                knots: vec![(300.0, 2e9), (400.0, 4e9)],
                dims: Pressure::DIMS,
            };
            property.validity = ValidityDomain::unconstrained()
                .with("T", 300.0, 400.0)
                .with("omega", 300.0, 400.0);
            ids.push(claims.insert_claim(property).unwrap());
        }
        let card = MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic axis selection".into(),
                phase: "solid".into(),
                process: "synthetic".into(),
                revision: 0,
            },
            claims,
            vec![],
        )
        .unwrap();
        let point = QueryPoint::new()
            .with("T", 325.0)
            .unwrap()
            .with("omega", 325.0)
            .unwrap();
        for (id, expected) in ids.into_iter().zip([true, false]) {
            let requirement = ScalarPropertyRequirement::try_new(
                YOUNG_MODULUS_PROPERTY,
                Pressure::DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap();
            let state = resolve_material_state_point(
                &card,
                &point,
                &[requirement],
                MaterialPropertySelection::PinnedByProperty(vec![(
                    YOUNG_MODULUS_PROPERTY.into(),
                    id,
                )]),
            )
            .unwrap();
            let property = state.property(YOUNG_MODULUS_PROPERTY).unwrap();
            assert_eq!(property.value_si(), 2.5e9);
            assert_eq!(property.is_constant_at_fixed_temperature(), expected);
            assert_eq!(property.answer().receipt.selected, id);
        }
    }

    #[test]
    fn g0_owned_rate_preserves_the_shared_fixed_external_policy() {
        let speed = QuantitySpec::dimensional(Dims([1, 0, -1, 0, 0, 0]));
        let static_quantity =
            |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
        for (external, low, high, admitted) in [
            (
                static_quantity(QuantityKind::Pressure),
                90_000.0,
                110_000.0,
                true,
            ),
            (
                static_quantity(QuantityKind::Composition(
                    fs_qty::semantic::CompositionBasis::MoleFraction,
                )),
                0.0,
                1.0,
                true,
            ),
            (
                QuantitySpec::dimensional(Pressure::DIMS),
                90_000.0,
                110_000.0,
                false,
            ),
            (
                static_quantity(QuantityKind::Stress),
                90_000.0,
                110_000.0,
                false,
            ),
        ] {
            for extra_rate in [false, true] {
                let mut source = claim("synthetic-angle", Dims::NONE, vec![], 400.0);
                source.value = PropertyValue::Surface2D {
                    axes: ["line_speed".into(), "environment".into()],
                    axis_dims: [speed.dims(), external.dims()],
                    samples: vec![
                        ([0.0, low], 1.0),
                        ([1.0, low], 1.2),
                        ([0.0, high], 1.1),
                        ([1.0, high], 1.3),
                    ],
                    triangles: vec![[0, 1, 2], [1, 3, 2]],
                    dims: Dims::NONE,
                };
                source.validity = source
                    .validity
                    .with_quantity("line_speed", speed, 0.0, 1.0)
                    .with_quantity("environment", external, low, high);
                let mut point = QueryPoint::new()
                    .with("T", 300.0)
                    .unwrap()
                    .with_quantity("line_speed", speed, 0.25)
                    .unwrap()
                    .with_quantity("environment", external, f64::midpoint(low, high))
                    .unwrap();
                if extra_rate {
                    let rate = QuantitySpec::dimensional(fs_qty::Frequency::DIMS);
                    source.validity = source
                        .validity
                        .with_quantity("another_rate", rate, 0.0, 1.0);
                    point = point.with_quantity("another_rate", rate, 0.25).unwrap();
                }
                let mut claims = ClaimSet::new();
                claims.insert_claim(source).unwrap();
                let card = MaterialCard::assemble(
                    MaterialStateId {
                        chemistry: "synthetic contact source".into(),
                        phase: "liquid".into(),
                        process: "numerical fixture".into(),
                        revision: 0,
                    },
                    claims,
                    vec![],
                )
                .unwrap();
                let requirement = ScalarPropertyRequirement::try_new(
                    "synthetic-angle",
                    Dims::NONE,
                    ScalarAdmissibility::StrictlyPositive,
                )
                .unwrap();
                let state = resolve_material_state_point(
                    &card,
                    &point,
                    &[requirement],
                    MaterialPropertySelection::SingleClaimOnly,
                )
                .unwrap();
                let property = state.property("synthetic-angle").unwrap();
                let original = property.answer().clone();
                assert_eq!(
                    property.has_only_owned_and_fixed_external_conditions("line_speed", speed),
                    admitted && !extra_rate,
                    "{external:?}, extra rate {extra_rate}",
                );
                assert!(!property.is_static_at_fixed_external_conditions());
                assert!(!property.has_only_owned_and_fixed_external_conditions(
                    "line_speed",
                    QuantitySpec::dimensional(fs_qty::Frequency::DIMS),
                ));
                assert!(
                    !property.has_only_owned_and_fixed_external_conditions("missing_speed", speed)
                );
                assert_eq!(
                    property.answer(),
                    &original,
                    "admission cannot rewrite source evidence"
                );
            }
        }
    }

    #[test]
    fn g0_owned_coordinate_keeps_the_scalar_constant_support_gate() {
        let speed = QuantitySpec::dimensional(Dims([1, 0, -1, 0, 0, 0]));
        for interpolation in [
            InterpolationPolicy::ConstantWithinValidity,
            InterpolationPolicy::TabulatedOnly,
        ] {
            let mut source = claim("synthetic-angle", Dims::NONE, vec![], 400.0);
            source.value = PropertyValue::Scalar {
                value: 1.2,
                dims: Dims::NONE,
            };
            source.interpolation = interpolation;
            // Exact-only scalar evidence resolves only at point validity. Both
            // claims resolve, but only the declared constant supports freezing.
            source.validity = source.validity.with("T", 300.0, 300.0).with_quantity(
                "line_speed",
                speed,
                0.0,
                0.0,
            );
            let mut claims = ClaimSet::new();
            claims.insert_claim(source).unwrap();
            let card = MaterialCard::assemble(
                MaterialStateId {
                    chemistry: "synthetic scalar support".into(),
                    phase: "liquid".into(),
                    process: "numerical fixture".into(),
                    revision: 0,
                },
                claims,
                vec![],
            )
            .unwrap();
            let point = QueryPoint::new()
                .with("T", 300.0)
                .unwrap()
                .with_quantity("line_speed", speed, 0.0)
                .unwrap();
            let requirement = ScalarPropertyRequirement::try_new(
                "synthetic-angle",
                Dims::NONE,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap();
            let state = resolve_material_state_point(
                &card,
                &point,
                &[requirement],
                MaterialPropertySelection::SingleClaimOnly,
            )
            .unwrap();
            let property = state.property("synthetic-angle").unwrap();
            assert_eq!(
                property.has_only_owned_and_fixed_external_conditions("line_speed", speed),
                interpolation == InterpolationPolicy::ConstantWithinValidity,
            );
            assert!(!property.is_static_at_fixed_external_conditions());
        }
    }

    fn solid_card(
        chemistry: &str,
        density: [f64; 2],
        young: [f64; 2],
        poisson: [f64; 2],
        yield_stress: [f64; 2],
    ) -> MaterialCard {
        let mut claims = ClaimSet::new();
        for property in [
            claim(
                DENSITY_PROPERTY,
                Density::DIMS,
                vec![(250.0, density[0]), (600.0, density[1])],
                600.0,
            ),
            claim(
                YOUNG_MODULUS_PROPERTY,
                Pressure::DIMS,
                vec![(250.0, young[0]), (600.0, young[1])],
                600.0,
            ),
            claim(
                POISSON_RATIO_PROPERTY,
                Dims::NONE,
                vec![(250.0, poisson[0]), (600.0, poisson[1])],
                600.0,
            ),
            claim(
                YIELD_STRESS_PROPERTY,
                Pressure::DIMS,
                vec![(250.0, yield_stress[0]), (600.0, yield_stress[1])],
                600.0,
            ),
            claim(
                LINEAR_THERMAL_EXPANSION_COEFFICIENT_PROPERTY,
                INVERSE_TEMPERATURE_DIMS,
                vec![(250.0, 10.0e-6), (600.0, 24.0e-6)],
                600.0,
            ),
        ] {
            claims
                .insert_claim(property)
                .expect("valid synthetic property");
        }
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: chemistry.to_owned(),
                phase: "solid".to_owned(),
                process: "synthetic-temperature-series".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .expect("material card")
    }

    fn point(temperature_k: f64) -> QueryPoint {
        QueryPoint::new()
            .with("T", temperature_k)
            .expect("finite temperature")
    }

    #[test]
    fn g0_hardness_state_requirements_preserve_test_context_for_every_selection_path() {
        use fs_matdb::{HardnessLoadStep, HardnessTestContext, ObservationDataset};
        use fs_qty::{QtyAny, semantic::HardnessScale};
        let scale = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Hardness(HardnessScale::Vickers),
            ValueForm::Static,
        ));
        let mut property = claim(
            "hardness",
            Dims::NONE,
            vec![(250.0, 210.0), (600.0, 210.0)],
            600.0,
        );
        let mut claims = ClaimSet::new();
        let observation = claims
            .register_observation(ObservationDataset {
                specimen: "synthetic specimen".into(),
                method: "synthetic hardness test".into(),
                artifact: fs_blake3::hash_domain("fixture", b"synthetic hardness"),
                caveats: "no empirical claim".into(),
                provenance: property.provenance.clone(),
            })
            .unwrap();
        let key = PropertyKey::with_quantity("hardness", scale)
            .with_hardness_test(
                HardnessTestContext::new(
                    "synthetic diamond pyramid geometry A",
                    vec![
                        HardnessLoadStep::new(
                            QtyAny::new(20.0, Dims([1, 1, -2, 0, 0, 0])),
                            QtyAny::new(10.0, Dims([0, 0, 1, 0, 0, 0])),
                        )
                        .unwrap(),
                    ],
                    "synthetic protocol revision 1",
                    observation,
                )
                .unwrap(),
            )
            .unwrap();
        property.key = key.clone();
        property.observations = vec![observation];
        let pin = claims.insert_claim(property).unwrap();
        let other_key = PropertyKey::with_quantity("hardness", scale)
            .with_hardness_test(
                HardnessTestContext::new(
                    "synthetic diamond pyramid geometry B",
                    vec![
                        HardnessLoadStep::new(
                            QtyAny::new(40.0, Dims([1, 1, -2, 0, 0, 0])),
                            QtyAny::new(10.0, Dims([0, 0, 1, 0, 0, 0])),
                        )
                        .unwrap(),
                    ],
                    "synthetic protocol revision 1",
                    observation,
                )
                .unwrap(),
            )
            .unwrap();
        let mut other_property = claims.claim(pin).unwrap().clone();
        other_property.key = other_key.clone();
        other_property.value = PropertyValue::Scalar {
            value: 310.0,
            dims: Dims::NONE,
        };
        other_property.interpolation = InterpolationPolicy::ConstantWithinValidity;
        let other_pin = claims.insert_claim(other_property).unwrap();
        let interface_base = interface_card("synthetic hardness requirement");
        let material = MaterialCard::assemble(
            interface_base.surface_a().material.clone(),
            claims.clone(),
            vec![],
        )
        .unwrap();
        let interface = InterfaceSystemCard::assemble(
            interface_base.surface_a().clone(),
            interface_base.surface_b().clone(),
            interface_base.context().clone(),
            claims,
            vec![],
        )
        .unwrap();
        let exact =
            ScalarPropertyRequirement::try_with_key(&key, ScalarAdmissibility::StrictlyPositive)
                .unwrap();
        let bare = ScalarPropertyRequirement::try_with_quantity(
            "hardness",
            scale,
            ScalarAdmissibility::StrictlyPositive,
        )
        .unwrap();
        for selection in [
            MaterialPropertySelection::SingleClaimOnly,
            MaterialPropertySelection::PreferObservationBacked,
            MaterialPropertySelection::PinnedByProperty(vec![("hardness".into(), pin)]),
        ] {
            let bulk = resolve_material_state_point(
                &material,
                &point(300.0),
                &[exact.clone()],
                selection.clone(),
            )
            .unwrap();
            let surface = resolve_interface_state_point(
                &interface,
                &point(300.0),
                &[exact.clone()],
                selection.clone(),
            )
            .unwrap();
            for value in [
                bulk.property("hardness").unwrap(),
                surface.property("hardness").unwrap(),
            ] {
                assert_eq!(value.value_si(), 210.0);
                assert_eq!(value.requirement().hardness_test(), key.hardness_test());
                assert_eq!(value.answer().receipt.selected, pin);
                material
                    .claims()
                    .verify_receipt(&value.answer().receipt)
                    .unwrap();
            }
            for result in [
                resolve_material_state_point(
                    &material,
                    &point(300.0),
                    &[bare.clone()],
                    selection.clone(),
                )
                .map(|_| ()),
                resolve_interface_state_point(
                    &interface,
                    &point(300.0),
                    &[bare.clone()],
                    selection.clone(),
                )
                .map(|_| ()),
            ] {
                assert!(matches!(
                    result,
                    Err(MaterialStatePointError::Query {
                        source: MatDbError::MissingHardnessContext { .. },
                        ..
                    })
                ));
            }
        }
        let requirements = [
            exact,
            ScalarPropertyRequirement::try_with_key(
                &other_key,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap(),
        ];
        for selection in [
            MaterialPropertySelection::SingleClaimOnly,
            MaterialPropertySelection::PreferObservationBacked,
            MaterialPropertySelection::PinnedByProperty(vec![
                ("hardness".into(), other_pin),
                ("hardness".into(), pin),
            ]),
        ] {
            let bulk = resolve_material_state_point(
                &material,
                &point(300.0),
                &requirements,
                selection.clone(),
            )
            .unwrap();
            let surface = resolve_interface_state_point(
                &interface,
                &point(300.0),
                &requirements,
                selection.clone(),
            )
            .unwrap();
            assert!(bulk.property("hardness").is_none());
            assert!(surface.property("hardness").is_none());
            let refreshed = bulk
                .at_query_point(&material, &bulk.query().with("T", 500.0).unwrap())
                .unwrap();
            assert!(refreshed.property("hardness").is_none());
            for (required_key, expected) in [(&key, 210.0), (&other_key, 310.0)] {
                for value in [
                    bulk.property_by_key(required_key).unwrap(),
                    surface.property_by_key(required_key).unwrap(),
                    refreshed.property_by_key(required_key).unwrap(),
                ] {
                    assert_eq!(value.value_si(), expected);
                    material
                        .claims()
                        .verify_receipt(&value.answer().receipt)
                        .unwrap();
                }
            }
            let reversed = [requirements[1].clone(), requirements[0].clone()];
            assert_eq!(
                bulk.identity(),
                resolve_material_state_point(
                    &material,
                    &point(300.0),
                    &reversed,
                    selection.clone()
                )
                .unwrap()
                .identity()
            );
            assert_eq!(
                surface.identity(),
                resolve_interface_state_point(&interface, &point(300.0), &reversed, selection)
                    .unwrap()
                    .identity()
            );
        }
    }

    #[test]
    fn g0_semantic_material_and_interface_requirements_preserve_kinds_and_pins() {
        use fs_qty::semantic::FrequencyConvention;

        let cyclic = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Frequency(FrequencyConvention::Cyclic),
            ValueForm::Static,
        ));
        let angular = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::Frequency(FrequencyConvention::Angular),
            ValueForm::Static,
        ));
        let mut frequency = claim(
            "frequency",
            cyclic.dims(),
            vec![(250.0, 40.0), (600.0, 60.0)],
            600.0,
        );
        frequency.key = PropertyKey::with_quantity("frequency", cyclic);
        let mut claims = ClaimSet::new();
        let pin = claims.insert_claim(frequency).unwrap();
        let interface_base = interface_card("synthetic semantic query test");
        let material = MaterialCard::assemble(
            interface_base.surface_a().material.clone(),
            claims.clone(),
            Vec::new(),
        )
        .unwrap();
        let interface = InterfaceSystemCard::assemble(
            interface_base.surface_a().clone(),
            interface_base.surface_b().clone(),
            interface_base.context().clone(),
            claims,
            Vec::new(),
        )
        .unwrap();
        let requirement = |quantity| {
            ScalarPropertyRequirement::try_with_quantity(
                "frequency",
                quantity,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap()
        };

        for selection in [
            MaterialPropertySelection::SingleClaimOnly,
            MaterialPropertySelection::PreferObservationBacked,
            MaterialPropertySelection::PinnedByProperty(vec![("frequency".to_owned(), pin)]),
        ] {
            let requirements = [requirement(cyclic)];
            let bulk = resolve_material_state_point(
                &material,
                &point(425.0),
                &requirements,
                selection.clone(),
            )
            .unwrap();
            let surface = resolve_interface_state_point(
                &interface,
                &point(425.0),
                &requirements,
                selection.clone(),
            )
            .unwrap();
            for property in [
                bulk.property("frequency").unwrap(),
                surface.property("frequency").unwrap(),
            ] {
                assert_eq!(property.value_si().to_bits(), 50.0_f64.to_bits());
                assert_eq!(property.requirement().quantity(), cyclic);
                assert_eq!(property.answer().evidence.value.quantity, cyclic);
                assert_eq!(property.answer().receipt.selected, pin);
                material
                    .claims()
                    .verify_receipt(&property.answer().receipt)
                    .unwrap();
            }
            assert_ne!(bulk.identity(), surface.identity());
            // Same dimensions, different meanings; a valid claim pin cannot
            // override the consumer's exact schema on either query path.
            for wrong in [angular, QuantitySpec::dimensional(cyclic.dims())] {
                let requirements = [requirement(wrong)];
                for result in [
                    resolve_material_state_point(
                        &material,
                        &point(425.0),
                        &requirements,
                        selection.clone(),
                    )
                    .map(|_| ()),
                    resolve_interface_state_point(
                        &interface,
                        &point(425.0),
                        &requirements,
                        selection.clone(),
                    )
                    .map(|_| ()),
                ] {
                    assert!(matches!(result, Err(MaterialStatePointError::Query {
                        source: MatDbError::QuantityMismatch { expected, found, .. }, ..
                    }) if expected == wrong && found == cyclic));
                }
            }
        }
        assert!(matches!(
            resolve_material_state_point(
                &material,
                &point(700.0),
                &[requirement(cyclic)],
                MaterialPropertySelection::SingleClaimOnly
            ),
            Err(MaterialStatePointError::Query {
                source: MatDbError::NoClaimInDomain { .. },
                ..
            })
        ));
        assert!(matches!(
            resolve_material_state_point(
                &material,
                &point(425.0),
                &[requirement(QuantitySpec::dimensional(Dims::NONE))],
                MaterialPropertySelection::SingleClaimOnly
            ),
            Err(MaterialStatePointError::DimensionMismatch { .. })
        ));
    }

    fn thermoelastic_card() -> MaterialCard {
        let base = solid_card(
            "synthetic-thermoelastic",
            [5000.0, 5000.0],
            [70e9, 70e9],
            [0.3, 0.3],
            [1e8, 1e8],
        );
        let mut claims = base.claims().clone();
        for (name, dims, low, high) in [
            (
                SPECIFIC_HEAT_CAPACITY_PROPERTY,
                SPECIFIC_HEAT_CAPACITY_DIMS,
                500.0,
                700.0,
            ),
            (
                THERMAL_CONDUCTIVITY_PROPERTY,
                THERMAL_CONDUCTIVITY_DIMS,
                80.0,
                40.0,
            ),
        ] {
            claims
                .insert_claim(claim(name, dims, vec![(250.0, low), (600.0, high)], 600.0))
                .expect("thermal curve");
        }
        MaterialCard::assemble(base.id().clone(), claims, Vec::new()).expect("thermal card")
    }

    #[test]
    fn g1_thermoelastic_state_point_resolves_temperature_dependent_properties() {
        let card = thermoelastic_card();
        let resolve = |t| {
            resolve_isotropic_thermoelastic_state_point(
                &card,
                &point(t),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .expect("complete isotropic thermal state")
        };
        let middle = resolve(425.0);
        let law = middle.law();
        assert_eq!(middle.resolved().properties().len(), 6);
        assert_eq!(middle.resolved().card_identity(), card.content_hash());
        assert_eq!(law.cp, 600.0);
        assert_eq!(law.conductivity, 60.0);
        assert_eq!(law.alpha_t.to_bits(), 17.0e-6_f64.to_bits());
        assert_eq!(law.t0, 425.0);
        assert_eq!(law.rho, 5000.0);
        assert_eq!(law.e, 70e9);
        assert_eq!(middle.poisson_ratio(), 0.3);
        let low = resolve(250.0);
        let high = resolve(600.0);
        assert_ne!(low.resolved().identity(), high.resolved().identity());
        assert!(high.law().loss_factor(1000.0, 0.002) > low.law().loss_factor(1000.0, 0.002));
        // Independent single-thermal-mode Zener expression at the midpoint.
        let tau = 0.002_f64.powi(2) * 5000.0 * 600.0 / (core::f64::consts::PI.powi(2) * 60.0);
        let expected = 70e9 * (17e-6_f64).powi(2) * 425.0 / (5000.0 * 600.0) * (1000.0 * tau)
            / (1.0 + (1000.0 * tau).powi(2));
        assert!((law.loss_factor(1000.0, 0.002) / expected - 1.0).abs() < 1e-12);
    }

    #[test]
    fn g0_thermoelastic_state_point_requires_complete_data_and_temperature() {
        let bare = solid_card("incomplete", [5000.0; 2], [70e9; 2], [0.3; 2], [1e8; 2]);
        assert!(matches!(
            resolve_isotropic_thermoelastic_state_point(&bare, &point(300.0),
                MaterialPropertySelection::SingleClaimOnly),
            Err(MaterialStatePointError::Query { property, .. })
                if property == SPECIFIC_HEAT_CAPACITY_PROPERTY
        ));
        let card = thermoelastic_card();
        for query in [
            QueryPoint::new(),
            point(0.0),
            QueryPoint::new()
                .with_quantity(
                    "T",
                    QuantitySpec::semantic(SemanticType::new(
                        QuantityKind::TemperatureDifference,
                        ValueForm::Static,
                    )),
                    300.0,
                )
                .unwrap(),
        ] {
            assert!(matches!(
                resolve_isotropic_thermoelastic_state_point(
                    &card,
                    &query,
                    MaterialPropertySelection::SingleClaimOnly
                ),
                Err(MaterialStatePointError::InvalidDerived { .. })
            ));
        }
        assert!(matches!(
            resolve_isotropic_thermoelastic_state_point(
                &card,
                &point(700.0),
                MaterialPropertySelection::SingleClaimOnly
            ),
            Err(MaterialStatePointError::Query {
                source: MatDbError::NoClaimInDomain { .. },
                ..
            })
        ));
    }

    fn optical_card(upper_temperature_k: f64) -> MaterialCard {
        let mut claims = ClaimSet::new();
        for (index, name) in VISIBLE_COMPLEX_IOR_ETA_PROPERTIES.iter().enumerate() {
            claims
                .insert_claim(claim(
                    name,
                    Dims::NONE,
                    vec![
                        (250.0, 1.5 + index as f64 * 0.1),
                        (600.0, 1.4 + index as f64 * 0.1),
                    ],
                    upper_temperature_k,
                ))
                .unwrap();
        }
        for (index, name) in VISIBLE_COMPLEX_IOR_K_PROPERTIES.iter().enumerate() {
            claims
                .insert_claim(claim(
                    name,
                    Dims::NONE,
                    vec![
                        (250.0, 2.0 + index as f64 * 0.1),
                        (600.0, 2.5 + index as f64 * 0.1),
                    ],
                    upper_temperature_k,
                ))
                .unwrap();
        }
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "test-visible-conductor".to_owned(),
                phase: "solid".to_owned(),
                process: "polished".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    }

    fn dielectric_optical_card(red_transmittance: f64) -> MaterialCard {
        let mut claims = ClaimSet::new();
        for property in [
            claim(
                VISIBLE_DIELECTRIC_CAUCHY_A_PROPERTY,
                Dims::NONE,
                vec![(250.0, 1.50), (600.0, 1.48)],
                600.0,
            ),
            claim(
                VISIBLE_DIELECTRIC_CAUCHY_B_M2_PROPERTY,
                LENGTH_SQUARED_DIMS,
                vec![(250.0, 4.2e-15), (600.0, 4.0e-15)],
                600.0,
            ),
            claim(
                VISIBLE_DIELECTRIC_CAUCHY_C_M4_PROPERTY,
                LENGTH_FOURTH_DIMS,
                vec![(250.0, 0.0), (600.0, 0.0)],
                600.0,
            ),
            claim(
                VISIBLE_DIELECTRIC_TRANSMITTANCE_PROPERTIES[0],
                Dims::NONE,
                vec![(250.0, red_transmittance), (600.0, red_transmittance)],
                600.0,
            ),
            claim(
                VISIBLE_DIELECTRIC_TRANSMITTANCE_PROPERTIES[1],
                Dims::NONE,
                vec![(250.0, 0.99), (600.0, 0.97)],
                600.0,
            ),
            claim(
                VISIBLE_DIELECTRIC_TRANSMITTANCE_PROPERTIES[2],
                Dims::NONE,
                vec![(250.0, 0.96), (600.0, 0.92)],
                600.0,
            ),
            claim(
                VISIBLE_DIELECTRIC_REFERENCE_DISTANCE_M_PROPERTY,
                Dims([1, 0, 0, 0, 0, 0]),
                vec![(250.0, 0.01), (600.0, 0.01)],
                600.0,
            ),
        ] {
            claims.insert_claim(property).unwrap();
        }
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "test-visible-dielectric".to_owned(),
                phase: "solid".to_owned(),
                process: "polished".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    }

    fn ambiguous_optical_card() -> MaterialCard {
        let conductor = optical_card(600.0);
        let dielectric = dielectric_optical_card(0.98);
        let mut claims = conductor.claims().clone();
        for (_, claim) in dielectric.claims().claims_ordered() {
            claims.insert_claim(claim.clone()).unwrap();
        }
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "test-visible-ambiguous".to_owned(),
                phase: "solid".to_owned(),
                process: "polished".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    }

    fn tabulated_optical_card(
        transform: impl Fn(PropertyClaim) -> Option<PropertyClaim>,
    ) -> MaterialCard {
        let mut claims = ClaimSet::new();
        for index in 0..9 {
            let n = 1.6 - index as f64 * 0.01;
            let absorption = if index == 3 { 20.0 } else { 2.0 };
            for mut property in [
                claim(
                    VISIBLE_DIELECTRIC_IOR_PROPERTIES[index],
                    Dims::NONE,
                    vec![(250.0, n), (600.0, n + 0.1)],
                    600.0,
                ),
                claim(
                    VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES[index],
                    VISIBLE_DIELECTRIC_ABSORPTION_QUANTITY.dims(),
                    vec![(250.0, absorption), (600.0, 2.0 * absorption)],
                    600.0,
                ),
            ] {
                if VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES.contains(&property.key.name()) {
                    property.key = PropertyKey::with_quantity(
                        property.key.name(),
                        VISIBLE_DIELECTRIC_ABSORPTION_QUANTITY,
                    );
                }
                if let Some(property) = transform(property) {
                    claims.insert_claim(property).unwrap();
                }
            }
        }
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic sampled transmitting material".into(),
                phase: "solid".into(),
                process: "synthetic visible spectral fixture".into(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    }

    fn orthotropic_card(poisson: [f64; 3]) -> MaterialCard {
        let mut claims = ClaimSet::new();
        claims
            .insert_claim(claim(
                DENSITY_PROPERTY,
                Density::DIMS,
                vec![(250.0, 800.0), (600.0, 760.0)],
                600.0,
            ))
            .unwrap();
        for (index, property) in ORTHOTROPIC_YOUNG_MODULUS_PROPERTIES.iter().enumerate() {
            claims
                .insert_claim(claim(
                    property,
                    Pressure::DIMS,
                    vec![
                        (250.0, [12.0e9, 3.0e9, 1.5e9][index]),
                        (600.0, [10.0e9, 2.5e9, 1.2e9][index]),
                    ],
                    600.0,
                ))
                .unwrap();
        }
        for (index, property) in ORTHOTROPIC_POISSON_RATIO_PROPERTIES.iter().enumerate() {
            claims
                .insert_claim(claim(
                    property,
                    Dims::NONE,
                    vec![(250.0, poisson[index]), (600.0, poisson[index])],
                    600.0,
                ))
                .unwrap();
        }
        for (index, property) in ORTHOTROPIC_SHEAR_MODULUS_PROPERTIES.iter().enumerate() {
            claims
                .insert_claim(claim(
                    property,
                    Pressure::DIMS,
                    vec![
                        (250.0, [1.2e9, 0.8e9, 0.6e9][index]),
                        (600.0, [1.0e9, 0.7e9, 0.5e9][index]),
                    ],
                    600.0,
                ))
                .unwrap();
        }
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "test-orthotropic-solid".to_owned(),
                phase: "solid".to_owned(),
                process: "oriented-principal-axis-data".to_owned(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    }

    fn interface_card(history: &str) -> InterfaceSystemCard {
        let mut claims = ClaimSet::new();
        for property in [
            claim(
                "kinetic-friction-coefficient",
                Dims::NONE,
                vec![(250.0, 0.28), (600.0, 0.20)],
                600.0,
            ),
            claim(
                "adhesion-energy",
                Dims([0, 1, -2, 0, 0, 0]),
                vec![(250.0, 0.05), (600.0, 0.02)],
                600.0,
            ),
        ] {
            claims
                .insert_claim(property)
                .expect("valid synthetic interface property");
        }
        InterfaceSystemCard::assemble(
            SurfaceSpec {
                material: MaterialStateId {
                    chemistry: "copper-c110".to_owned(),
                    phase: "solid".to_owned(),
                    process: "diamond-turned".to_owned(),
                    revision: 0,
                },
                texture_frame: "disc-edge/trace-17".to_owned(),
            },
            SurfaceSpec {
                material: MaterialStateId {
                    chemistry: "soda-lime-glass".to_owned(),
                    phase: "solid".to_owned(),
                    process: "float-polished".to_owned(),
                    revision: 0,
                },
                texture_frame: "base/trace-4".to_owned(),
            },
            SystemContext {
                medium: "dry".to_owned(),
                third_body: None,
                environment: "air".to_owned(),
                history: history.to_owned(),
            },
            claims,
            Vec::new(),
        )
        .expect("interface card")
    }

    #[test]
    fn g0_state_point_interpolates_every_property_and_is_order_invariant() {
        let lead = solid_card(
            "lead-pb99.99",
            [11_360.0, 11_100.0],
            [16.0e9, 8.0e9],
            [0.44, 0.46],
            [18.0e6, 3.0e6],
        );
        let first = resolve_isotropic_solid_state_point(
            &lead,
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("solid lead state resolves inside all supplied domains");
        assert_eq!(first.density_kg_m3().to_bits(), 11_230.0_f64.to_bits());
        assert_eq!(first.young_modulus_pa().to_bits(), 12.0e9_f64.to_bits());
        assert_eq!(first.poisson_ratio().to_bits(), 0.45_f64.to_bits());
        assert_eq!(first.resolved().properties().len(), 4);

        let mut requirements = [
            ScalarPropertyRequirement::try_new(
                DENSITY_PROPERTY,
                Density::DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap(),
            ScalarPropertyRequirement::try_new(
                YOUNG_MODULUS_PROPERTY,
                Pressure::DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap(),
        ];
        let forward = resolve_material_state_point(
            &lead,
            &point(425.0),
            &requirements,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        requirements.reverse();
        let reverse = resolve_material_state_point(
            &lead,
            &point(425.0),
            &requirements,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        assert_eq!(forward.identity(), reverse.identity());
    }

    #[test]
    fn g0_isotropic_thermal_expansion_is_card_resolved_and_domain_bounded() {
        let lead = solid_card(
            "lead-pb99.99",
            [11_360.0, 11_100.0],
            [16.0e9, 8.0e9],
            [0.44, 0.46],
            [18.0e6, 3.0e6],
        );
        let resolved = resolve_isotropic_thermal_expansion_state_point(
            &lead,
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("temperature-dependent expansion resolves inside its evidence domain");
        assert_eq!(
            resolved.linear_coefficient_per_k().to_bits(),
            17.0e-6_f64.to_bits()
        );
        assert_eq!(resolved.resolved().card_identity(), lead.content_hash());
        assert!(matches!(
            resolve_isotropic_thermal_expansion_state_point(
                &lead,
                &point(700.0),
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(MaterialStatePointError::Query {
                source: MatDbError::NoClaimInDomain { .. },
                ..
            })
        ));
    }

    #[test]
    fn g0_piecewise_linear_thermal_expansion_integrates_exactly_and_reverses() {
        let lead = solid_card(
            "lead-pb99.99",
            [11_360.0, 11_100.0],
            [16.0e9, 8.0e9],
            [0.44, 0.46],
            [18.0e6, 3.0e6],
        );
        let forward = integrate_isotropic_thermal_expansion(
            &lead,
            &point(300.0),
            &point(500.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("one selected alpha(T) curve spans the path");
        let reverse = integrate_isotropic_thermal_expansion(
            &lead,
            &point(500.0),
            &point(300.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("the same admitted path reverses");
        assert!((forward.free_linear_strain() - 0.0032).abs() < 1.0e-15);
        assert_eq!(
            reverse.free_linear_strain().to_bits(),
            (-forward.free_linear_strain()).to_bits()
        );
        assert_eq!(forward.selected_claim(), reverse.selected_claim());

        let reference = point(300.0).with("pressure", 1.0e5).unwrap();
        let current = point(500.0).with("pressure", 2.0e5).unwrap();
        assert!(matches!(
            integrate_isotropic_thermal_expansion(
                &lead,
                &reference,
                &current,
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(MaterialStatePointError::InvalidDerived {
                quantity: "non-temperature path coordinate changed"
            })
        ));
    }

    #[test]
    fn g0_visible_complex_index_is_state_resolved_and_extrapolation_refuses() {
        let card = optical_card(600.0);
        let resolved = resolve_visible_conductor_state_point(
            &card,
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        assert_eq!(resolved.samples().len(), 9);
        assert_eq!(
            resolved.samples()[0].wavelength_nm.to_bits(),
            380.0_f64.to_bits()
        );
        assert_eq!(
            resolved.samples()[8].wavelength_nm.to_bits(),
            780.0_f64.to_bits()
        );
        assert_eq!(resolved.samples()[0].eta.to_bits(), 1.45_f64.to_bits());
        assert_eq!(resolved.samples()[0].k.to_bits(), 2.25_f64.to_bits());
        assert_eq!(resolved.resolved().card_identity(), card.content_hash());

        assert!(matches!(
            resolve_visible_conductor_state_point(
                &card,
                &point(700.0),
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(MaterialStatePointError::Query {
                source: MatDbError::NoClaimInDomain { .. },
                ..
            })
        ));
    }

    #[test]
    fn g0_visible_complex_index_adopts_complete_state_and_rechecks_refresh() {
        use crate::field_storage::{MAGNETIC_PERMEABILITY_DIMS, MAGNETIC_PERMEABILITY_PROPERTY};
        let base = optical_card(600.0);
        let mut claims = ClaimSet::new();
        for (_, source) in base.claims().claims_ordered() {
            let source = if source.key.name() == VISIBLE_COMPLEX_IOR_K_PROPERTIES[0] {
                claim(
                    source.key.name(),
                    Dims::NONE,
                    vec![(250.0, 2.5), (600.0, -0.5)],
                    600.0,
                )
            } else {
                source.clone()
            };
            claims.insert_claim(source).unwrap();
        }
        claims
            .insert_claim(claim(
                MAGNETIC_PERMEABILITY_PROPERTY,
                MAGNETIC_PERMEABILITY_DIMS,
                vec![(250.0, 1.0e-6), (600.0, 1.0e-6)],
                600.0,
            ))
            .unwrap();
        let card = MaterialCard::assemble(base.id().clone(), claims, Vec::new()).unwrap();
        // Deliberately permissive original numerical domains: adoption and
        // refresh must enforce the optical law without rewriting requirements.
        let mut requirements: Vec<_> = VISIBLE_COMPLEX_IOR_ETA_PROPERTIES
            .into_iter()
            .chain(VISIBLE_COMPLEX_IOR_K_PROPERTIES)
            .map(|name| {
                ScalarPropertyRequirement::try_new(name, Dims::NONE, ScalarAdmissibility::Finite)
                    .unwrap()
            })
            .collect();
        requirements.push(
            ScalarPropertyRequirement::try_new(
                MAGNETIC_PERMEABILITY_PROPERTY,
                MAGNETIC_PERMEABILITY_DIMS,
                ScalarAdmissibility::StrictlyPositive,
            )
            .unwrap(),
        );
        let material = resolve_material_state_point(
            &card,
            &point(425.0),
            &requirements,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        let optical = VisibleConductorStatePoint::try_from_material(material.clone()).unwrap();
        assert_eq!(optical.resolved(), &material);
        assert_eq!(optical.resolved().properties().len(), 19);
        assert_eq!(
            optical
                .resolved()
                .property(MAGNETIC_PERMEABILITY_PROPERTY)
                .unwrap()
                .value_si(),
            1.0e-6
        );
        let refreshed = optical.at_query_point(&card, &point(450.0)).unwrap();
        assert_eq!(
            refreshed.resolved(),
            &material.at_query_point(&card, &point(450.0)).unwrap()
        );
        assert!(matches!(optical.at_query_point(&card, &point(600.0)),
            Err(MaterialStatePointError::OutsideConsumerDomain { property, .. })
                if property == VISIBLE_COMPLEX_IOR_K_PROPERTIES[0]));
        assert_eq!(optical.resolved(), &material);
        let incomplete = resolve_material_state_point(
            &card,
            &point(425.0),
            &requirements[1..],
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        assert!(VisibleConductorStatePoint::try_from_material(incomplete).is_err());
    }

    #[test]
    fn g0_visible_complex_index_adoption_refuses_noncanonical_or_dynamic_knots() {
        for wrong_dimensions in [true, false] {
            let base = optical_card(600.0);
            let mut claims = ClaimSet::new();
            let mut requirements = Vec::new();
            for (_, source) in base.claims().claims_ordered() {
                let mut source = source.clone();
                if source.key.name() == VISIBLE_COMPLEX_IOR_ETA_PROPERTIES[0] {
                    if wrong_dimensions {
                        source = claim(
                            source.key.name(),
                            Pressure::DIMS,
                            vec![(250.0, 1.0), (600.0, 2.0)],
                            600.0,
                        );
                    } else {
                        // An extra frequency applicability bound cannot be
                        // frozen into a knot that already names its wavelength.
                        // The bound declares the query's own angular-frequency
                        // quantity, so the query admits the claim and the
                        // refusal comes from the frequency role.
                        source.validity = source.validity.with_quantity(
                            "omega",
                            QuantitySpec::semantic(SemanticType::new(
                                QuantityKind::Frequency(
                                    fs_qty::semantic::FrequencyConvention::Angular,
                                ),
                                ValueForm::Static,
                            )),
                            1.0,
                            2.0,
                        );
                    }
                }
                requirements.push(
                    ScalarPropertyRequirement::try_with_key(
                        &source.key,
                        ScalarAdmissibility::Finite,
                    )
                    .unwrap(),
                );
                claims.insert_claim(source).unwrap();
            }
            let card = MaterialCard::assemble(base.id().clone(), claims, Vec::new()).unwrap();
            let query = point(425.0)
                .with_quantity(
                    "omega",
                    QuantitySpec::semantic(SemanticType::new(
                        QuantityKind::Frequency(fs_qty::semantic::FrequencyConvention::Angular),
                        ValueForm::Static,
                    )),
                    1.5,
                )
                .unwrap();
            let material = resolve_material_state_point(
                &card,
                &query,
                &requirements,
                MaterialPropertySelection::SingleClaimOnly,
            )
            .unwrap();
            assert!(matches!(
                VisibleConductorStatePoint::try_from_material(material),
                Err(MaterialStatePointError::InvalidRequirement { .. })
            ));
        }
    }

    #[test]
    fn g0_visible_dielectric_is_state_resolved_and_refuses_gain() {
        let card = dielectric_optical_card(0.98);
        let resolved = resolve_visible_dielectric_state_point(
            &card,
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("complete homogeneous dielectric state resolves");
        let cauchy = resolved.cauchy_coefficients_si();
        assert!((cauchy[0] - 1.49).abs() <= 1.0e-15);
        assert!((cauchy[1] - 4.1e-15).abs() <= 1.0e-30);
        assert_eq!(cauchy[2].to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            resolved.absorption(),
            VisibleDielectricAbsorption::ReferenceRgb {
                transmittance_linear_rgb: [0.98, 0.98, 0.94],
                reference_distance_m: 0.01,
            },
        );
        assert_eq!(resolved.resolved().card_identity(), card.content_hash());

        assert!(matches!(
            resolve_visible_dielectric_state_point(
                &dielectric_optical_card(1.01),
                &point(425.0),
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(MaterialStatePointError::InvalidDerived {
                quantity: "visible_dielectric_reference_transmittance"
            })
        ));
    }

    #[test]
    fn g0_visible_refresh_pins_original_family_and_claims_through_competing_sources() {
        let base = ambiguous_optical_card();
        let mut claims = ClaimSet::new();
        for (_, source) in base.claims().claims_ordered() {
            let mut source = source.clone();
            if source.key.name() == VISIBLE_COMPLEX_IOR_ETA_PROPERTIES[0] {
                source.validity = ValidityDomain::unconstrained().with("T", 250.0, 450.0);
            }
            claims.insert_claim(source).unwrap();
        }
        let mut alternative = claim(
            VISIBLE_COMPLEX_IOR_ETA_PROPERTIES[0],
            Dims::NONE,
            vec![(400.0, 4.0), (600.0, 5.0)],
            600.0,
        );
        alternative.validity = ValidityDomain::unconstrained().with("T", 400.0, 600.0);
        alternative.provenance.source = "independent competing optical source".into();
        claims.insert_claim(alternative).unwrap();
        let card = MaterialCard::assemble(base.id().clone(), claims, Vec::new()).unwrap();
        let initial = VisibleOpticalStatePoint::Conductor(
            resolve_visible_conductor_state_point(
                &card,
                &point(250.0),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .unwrap(),
        );
        let retained = initial.clone();
        assert!(
            resolve_visible_conductor_state_point(
                &card,
                &point(425.0),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .is_err(),
            "a fresh selection is now ambiguous"
        );
        let refreshed = initial.at_query_point(&card, &point(425.0)).unwrap();
        let VisibleOpticalStatePoint::Conductor(conductor) = &refreshed else {
            panic!("the admitted conductor cannot become a dielectric");
        };
        assert_eq!(conductor.samples()[0].eta, 1.45);
        assert_eq!(conductor.samples()[0].k, 2.25);
        for (before, after) in initial
            .resolved()
            .properties()
            .iter()
            .zip(refreshed.resolved().properties())
        {
            assert_eq!(before.requirement(), after.requirement());
            assert_eq!(
                before.answer().receipt.selected,
                after.answer().receipt.selected
            );
            card.claims()
                .verify_receipt(&after.answer().receipt)
                .unwrap();
        }
        assert!(
            resolve_visible_conductor_state_point(
                &card,
                &point(550.0),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .is_ok(),
            "the replacement source would cover the unsupported endpoint"
        );
        assert!(refreshed.at_query_point(&card, &point(550.0)).is_err());
        assert_eq!(initial, retained);
        assert_eq!(
            refreshed.at_query_point(&card, &point(250.0)).unwrap(),
            initial.at_query_point(&card, &point(250.0)).unwrap()
        );
    }

    #[test]
    fn g0_visible_dielectric_refresh_reapplies_passivity_without_mutating_source() {
        let base = dielectric_optical_card(0.9);
        let mut claims = ClaimSet::new();
        for (_, source) in base.claims().claims_ordered() {
            let mut source = source.clone();
            if source.key.name() == VISIBLE_DIELECTRIC_TRANSMITTANCE_PROPERTIES[0] {
                source.value = fs_matdb::PropertyValue::Curve {
                    abscissa: "T".into(),
                    abscissa_dims: fs_qty::Temperature::DIMS,
                    knots: vec![(250.0, 0.9), (600.0, 1.1)],
                    dims: Dims::NONE,
                };
            }
            claims.insert_claim(source).unwrap();
        }
        let card = MaterialCard::assemble(base.id().clone(), claims, Vec::new()).unwrap();
        let initial = resolve_visible_dielectric_state_point(
            &card,
            &point(250.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        let retained = initial.clone();
        let middle = initial.at_query_point(&card, &point(400.0)).unwrap();
        assert!(matches!(
            middle.absorption(),
            VisibleDielectricAbsorption::ReferenceRgb { .. }
        ));
        assert_ne!(
            initial.cauchy_coefficients_si(),
            middle.cauchy_coefficients_si()
        );
        assert!(matches!(
            initial.at_query_point(&card, &point(600.0)),
            Err(MaterialStatePointError::InvalidDerived {
                quantity: "visible_dielectric_reference_transmittance"
            })
        ));
        assert_eq!(initial, retained);
    }

    // Synthetic spectra isolate source/state/quantity plumbing. They are not
    // measured glass data and make no material-identification claim.
    fn spectral_dielectric_card(
        count: usize,
        quantity: QuantitySpec,
        include_rgb: bool,
    ) -> MaterialCard {
        let base = dielectric_optical_card(0.98);
        let mut claims = ClaimSet::new();
        for (_, property) in base.claims().claims_ordered() {
            if include_rgb || property.key.name().starts_with("optical_cauchy_") {
                claims.insert_claim(property.clone()).unwrap();
            }
        }
        for (index, name) in VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES
            .iter()
            .take(count)
            .enumerate()
        {
            let low = if index == 3 { 100.0 } else { 0.0 };
            let mut property = claim(
                name,
                quantity.dims(),
                vec![(250.0, low), (600.0, low + 20.0)],
                600.0,
            );
            property.key = PropertyKey::with_quantity(*name, quantity);
            claims.insert_claim(property).unwrap();
        }
        MaterialCard::assemble(base.id().clone(), claims, Vec::new()).unwrap()
    }

    /// G0/G3: full spectra retain their temperature/source identities and an
    /// absorption feature that an RGB reference cannot express independently.
    #[test]
    fn g0_spectral_dielectric_absorption_is_atomic_and_state_resolved() {
        let card = spectral_dielectric_card(9, VISIBLE_DIELECTRIC_ABSORPTION_QUANTITY, false);
        let resolve = |temperature| {
            resolve_visible_dielectric_state_point(
                &card,
                &point(temperature),
                MaterialPropertySelection::SingleClaimOnly,
            )
        };
        let middle = resolve(425.0).unwrap();
        assert_eq!(middle.resolved().properties().len(), 12);
        assert_eq!(middle.resolved().card_identity(), card.content_hash());
        let VisibleDielectricAbsorption::Spectral { absorption_per_m } = middle.absorption() else {
            panic!("source spectrum must never become RGB");
        };
        assert_eq!(
            absorption_per_m,
            [10.0, 10.0, 10.0, 110.0, 10.0, 10.0, 10.0, 10.0, 10.0]
        );
        assert_ne!(
            resolve(250.0).unwrap().resolved().identity(),
            middle.resolved().identity()
        );
        assert!(matches!(
            resolve(700.0),
            Err(MaterialStatePointError::Query {
                source: MatDbError::NoClaimInDomain { .. },
                ..
            })
        ));
        assert!(matches!(
            resolve_visible_optical_state_point(
                &card,
                &point(425.0),
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Ok(VisibleOpticalStatePoint::Dielectric(_))
        ));
    }

    /// G0: equal inverse-length dimensions cannot erase intensity/amplitude
    /// conventions, missing knots, or a competing RGB model.
    #[test]
    fn g0_spectral_dielectric_refuses_wrong_kinds_partial_data_and_ambiguous_models() {
        for quantity in [
            QuantitySpec::dimensional(Dims([-1, 0, 0, 0, 0, 0])),
            QuantitySpec::semantic(SemanticType::new(
                QuantityKind::Attenuation(AttenuationConvention::AmplitudeNepersPerMetre),
                ValueForm::Static,
            )),
            QuantitySpec::semantic(SemanticType::new(
                QuantityKind::Attenuation(AttenuationConvention::DecibelsPerMetre),
                ValueForm::Static,
            )),
        ] {
            assert!(
                resolve_visible_dielectric_state_point(
                    &spectral_dielectric_card(9, quantity, false),
                    &point(425.0),
                    MaterialPropertySelection::SingleClaimOnly,
                )
                .is_err()
            );
        }
        assert!(
            resolve_visible_dielectric_state_point(
                &spectral_dielectric_card(8, VISIBLE_DIELECTRIC_ABSORPTION_QUANTITY, false),
                &point(425.0),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .is_err()
        );
        let ambiguous = spectral_dielectric_card(9, VISIBLE_DIELECTRIC_ABSORPTION_QUANTITY, true);
        assert!(matches!(
            resolve_visible_dielectric_state_point(
                &ambiguous,
                &point(425.0),
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(MaterialStatePointError::InvalidDerived {
                quantity: "ambiguous_visible_dielectric_absorption",
            })
        ));
        // Explicit source selection resolves ambiguity without material-name
        // heuristics or silently dropping any selected property.
        let selected = ambiguous
            .claims()
            .claims_ordered()
            .filter(|(_, property)| {
                property.key.name().starts_with("optical_cauchy_")
                    || VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES.contains(&property.key.name())
            })
            .map(|(id, property)| (property.key.name().to_owned(), id))
            .collect();
        let resolved = resolve_visible_dielectric_state_point(
            &ambiguous,
            &point(425.0),
            MaterialPropertySelection::PinnedByProperty(selected),
        )
        .unwrap();
        assert!(matches!(
            resolved.absorption(),
            VisibleDielectricAbsorption::Spectral { .. }
        ));
        let refreshed = resolved.at_query_point(&ambiguous, &point(600.0)).unwrap();
        assert_eq!(
            refreshed.absorption(),
            VisibleDielectricAbsorption::Spectral {
                absorption_per_m: [20.0, 20.0, 20.0, 120.0, 20.0, 20.0, 20.0, 20.0, 20.0],
            }
        );
        assert_eq!(refreshed.resolved().properties().len(), 12);
        for (before, after) in resolved
            .resolved()
            .properties()
            .iter()
            .zip(refreshed.resolved().properties())
        {
            assert_eq!(
                before.answer().receipt.selected,
                after.answer().receipt.selected
            );
        }
    }

    fn sellmeier_optical_card(
        resonance_dims: Dims,
        red_transmittance: f64,
        complete: bool,
    ) -> MaterialCard {
        let mut claims = ClaimSet::new();
        for (index, name) in VISIBLE_DIELECTRIC_SELLMEIER_B_PROPERTIES.iter().enumerate() {
            let cold = [1.0, 0.2, 1.0][index];
            let hot = [1.1, 0.2, 1.0][index];
            claims
                .insert_claim(claim(
                    name,
                    Dims::NONE,
                    vec![(250.0, cold), (600.0, hot)],
                    600.0,
                ))
                .unwrap();
        }
        for (index, name) in VISIBLE_DIELECTRIC_SELLMEIER_C_M2_PROPERTIES
            .iter()
            .enumerate()
        {
            if !complete && index == 2 {
                continue;
            }
            let value = [6.0e-15, 2.0e-14, 1.0e-10][index];
            claims
                .insert_claim(claim(
                    name,
                    resonance_dims,
                    vec![(250.0, value), (600.0, value)],
                    600.0,
                ))
                .unwrap();
        }
        for (name, value) in VISIBLE_DIELECTRIC_TRANSMITTANCE_PROPERTIES
            .into_iter()
            .zip([red_transmittance, 0.98, 0.94])
        {
            claims
                .insert_claim(claim(
                    name,
                    Dims::NONE,
                    vec![(250.0, value), (600.0, value)],
                    600.0,
                ))
                .unwrap();
        }
        claims
            .insert_claim(claim(
                VISIBLE_DIELECTRIC_REFERENCE_DISTANCE_M_PROPERTY,
                Dims([1, 0, 0, 0, 0, 0]),
                vec![(250.0, 0.01), (600.0, 0.01)],
                600.0,
            ))
            .unwrap();
        MaterialCard::assemble(
            MaterialStateId {
                chemistry: "synthetic-sellmeier-source".into(),
                phase: "solid".into(),
                process: "source-ingress-test".into(),
                revision: 0,
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    }

    /// G0/G3: a source-only change selects and updates the actual optical law,
    /// with SI resonance units and the original state/claim identities retained.
    #[test]
    fn g0_visible_sellmeier_retains_sources_and_selects_one_complete_schema() {
        let card = sellmeier_optical_card(LENGTH_SQUARED_DIMS, 0.96, true);
        let resolve = |temperature| {
            resolve_visible_optical_state_point(
                &card,
                &point(temperature),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .unwrap()
        };
        let VisibleOpticalStatePoint::DielectricSellmeier(state) = resolve(425.0) else {
            panic!("six Sellmeier coefficients must select their own law")
        };
        let (strengths, resonances) = state.sellmeier_coefficients_si();
        assert!((strengths[0] - 1.05).abs() < 1.0e-14);
        assert_eq!(resonances, [6.0e-15, 2.0e-14, 1.0e-10]);
        assert_eq!(
            state.absorption(),
            VisibleDielectricAbsorption::ReferenceRgb {
                transmittance_linear_rgb: [0.96, 0.98, 0.94],
                reference_distance_m: 0.01,
            },
        );
        assert_eq!(state.resolved().card_identity(), card.content_hash());
        assert_ne!(
            resolve(250.0).resolved().identity(),
            state.resolved().identity()
        );

        let mut claims = card.claims().clone();
        for (name, dims, value) in [
            (VISIBLE_DIELECTRIC_CAUCHY_A_PROPERTY, Dims::NONE, 1.5),
            (
                VISIBLE_DIELECTRIC_CAUCHY_B_M2_PROPERTY,
                LENGTH_SQUARED_DIMS,
                4.0e-15,
            ),
            (
                VISIBLE_DIELECTRIC_CAUCHY_C_M4_PROPERTY,
                LENGTH_FOURTH_DIMS,
                0.0,
            ),
        ] {
            claims
                .insert_claim(claim(
                    name,
                    dims,
                    vec![(250.0, value), (600.0, value)],
                    600.0,
                ))
                .unwrap();
        }
        let ambiguous = MaterialCard::assemble(card.id().clone(), claims, Vec::new()).unwrap();
        assert!(matches!(
            resolve_visible_optical_state_point(
                &ambiguous,
                &point(425.0),
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(VisibleOpticalStatePointError::AmbiguousFamilies),
        ));
    }

    #[test]
    fn g0_visible_sellmeier_refuses_missing_units_gain_and_extrapolation() {
        for card in [
            sellmeier_optical_card(Dims::NONE, 0.96, true),
            sellmeier_optical_card(LENGTH_SQUARED_DIMS, 0.96, false),
            sellmeier_optical_card(LENGTH_SQUARED_DIMS, 1.01, true),
        ] {
            assert!(
                resolve_visible_sellmeier_state_point(
                    &card,
                    &point(425.0),
                    MaterialPropertySelection::SingleClaimOnly,
                )
                .is_err()
            );
            assert!(matches!(
                resolve_visible_optical_state_point(
                    &card,
                    &point(425.0),
                    MaterialPropertySelection::SingleClaimOnly,
                ),
                Err(VisibleOpticalStatePointError::NoCompleteFamily { .. }),
            ));
        }
        assert!(
            resolve_visible_sellmeier_state_point(
                &sellmeier_optical_card(LENGTH_SQUARED_DIMS, 0.96, true),
                &point(700.0),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .is_err()
        );
    }

    /// G0/G3: Sellmeier keeps the same typed, state-resolved source spectrum as
    /// Cauchy without replacing its nine independent knots with an RGB fit.
    #[test]
    fn g0_visible_sellmeier_accepts_typed_spectral_absorption() {
        let optical = sellmeier_optical_card(LENGTH_SQUARED_DIMS, 0.96, true);
        let spectral = spectral_dielectric_card(
            9,
            VISIBLE_DIELECTRIC_ABSORPTION_QUANTITY,
            false,
        );
        let mut claims = ClaimSet::new();
        for (_, property) in optical.claims().claims_ordered() {
            if property.key.name().starts_with("optical_sellmeier_") {
                claims.insert_claim(property.clone()).unwrap();
            }
        }
        for (_, property) in spectral.claims().claims_ordered() {
            if VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES.contains(&property.key.name()) {
                claims.insert_claim(property.clone()).unwrap();
            }
        }
        let card = MaterialCard::assemble(optical.id().clone(), claims, Vec::new()).unwrap();
        let resolve = |temperature| {
            resolve_visible_optical_state_point(
                &card,
                &point(temperature),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .unwrap()
        };
        let VisibleOpticalStatePoint::DielectricSellmeier(state) = resolve(425.0) else {
            panic!("Sellmeier coefficients must retain the spectral absorption schema")
        };
        assert_eq!(state.resolved().properties().len(), 15);
        assert_eq!(state.resolved().card_identity(), card.content_hash());
        assert_eq!(
            state.absorption(),
            VisibleDielectricAbsorption::Spectral {
                absorption_per_m: [10.0, 10.0, 10.0, 110.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            },
        );
        assert_ne!(
            resolve(250.0).resolved().identity(),
            state.resolved().identity(),
        );
    }

    #[test]
    fn g0_visible_optical_family_is_data_selected_and_ambiguous_cards_refuse() {
        let conductor = resolve_visible_optical_state_point(
            &optical_card(600.0),
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("complex-index schema selects conductor optics");
        assert!(matches!(conductor, VisibleOpticalStatePoint::Conductor(_)));

        let dielectric = resolve_visible_optical_state_point(
            &dielectric_optical_card(0.98),
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("Cauchy and transmittance schema selects dielectric optics");
        assert!(matches!(
            dielectric,
            VisibleOpticalStatePoint::Dielectric(_)
        ));

        assert!(matches!(
            resolve_visible_optical_state_point(
                &ambiguous_optical_card(),
                &point(425.0),
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(VisibleOpticalStatePointError::AmbiguousFamilies)
        ));
    }

    #[test]
    fn g1_tabulated_dielectric_selects_state_dependent_spectra_without_rgb_or_fit() {
        let card = tabulated_optical_card(Some);
        let optical = resolve_visible_optical_state_point(
            &card,
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("complete sampled dielectric family");
        let VisibleOpticalStatePoint::TabulatedDielectric(optical) = optical else {
            panic!("sampled dielectric keys must not select an opaque conductor");
        };
        assert_eq!(optical.resolved().properties().len(), 18);
        for (index, sample) in optical.samples().iter().enumerate() {
            assert_eq!(
                sample.wavelength_nm,
                VISIBLE_DIELECTRIC_WAVELENGTHS_NM[index]
            );
            assert!((sample.phase_index - (1.65 - index as f64 * 0.01)).abs() < 1.0e-14);
            assert_eq!(sample.absorption_per_m, if index == 3 { 30.0 } else { 3.0 });
        }
        for property in optical.resolved().properties() {
            card.claims()
                .verify_receipt(&property.answer().receipt)
                .unwrap();
        }
        assert!(
            resolve_visible_tabulated_dielectric_state_point(
                &card,
                &point(601.0),
                MaterialPropertySelection::SingleClaimOnly,
            )
            .is_err()
        );
    }

    #[test]
    fn g0_tabulated_dielectric_refuses_missing_wrong_units_and_nonphysical_samples() {
        let missing = tabulated_optical_card(|claim| {
            (claim.key.name() != VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES[3]).then_some(claim)
        });
        let dimensionless_absorption = tabulated_optical_card(|mut claim| {
            if claim.key.name() == VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES[3] {
                claim.key = PropertyKey::new(claim.key.name(), Dims::NONE);
                if let PropertyValue::Curve { dims, .. } = &mut claim.value {
                    *dims = Dims::NONE;
                }
            }
            Some(claim)
        });
        let amplitude_absorption = tabulated_optical_card(|mut claim| {
            if claim.key.name() == VISIBLE_DIELECTRIC_ABSORPTION_PER_M_PROPERTIES[3] {
                claim.key = PropertyKey::with_quantity(
                    claim.key.name(),
                    QuantitySpec::semantic(SemanticType::new(
                        QuantityKind::Attenuation(AttenuationConvention::AmplitudeNepersPerMetre),
                        ValueForm::Static,
                    )),
                );
            }
            Some(claim)
        });
        let invalid_index = tabulated_optical_card(|mut claim| {
            if claim.key.name() == VISIBLE_DIELECTRIC_IOR_PROPERTIES[3] {
                if let PropertyValue::Curve { knots, .. } = &mut claim.value {
                    for (_, value) in knots {
                        *value = 0.9;
                    }
                }
            }
            Some(claim)
        });
        for card in [
            missing,
            dimensionless_absorption,
            amplitude_absorption,
            invalid_index,
        ] {
            assert!(
                resolve_visible_tabulated_dielectric_state_point(
                    &card,
                    &point(425.0),
                    MaterialPropertySelection::SingleClaimOnly,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn g0_tabulated_and_cauchy_dielectric_models_require_explicit_selection() {
        let sampled = tabulated_optical_card(Some);
        let cauchy = dielectric_optical_card(0.98);
        let mut claims = sampled.claims().clone();
        for (_, claim) in cauchy.claims().claims_ordered() {
            if [
                VISIBLE_DIELECTRIC_CAUCHY_A_PROPERTY,
                VISIBLE_DIELECTRIC_CAUCHY_B_M2_PROPERTY,
                VISIBLE_DIELECTRIC_CAUCHY_C_M4_PROPERTY,
            ]
            .contains(&claim.key.name())
            {
                claims.insert_claim(claim.clone()).unwrap();
            }
        }
        let card = MaterialCard::supersede(&sampled, claims, Vec::new()).unwrap();
        assert!(matches!(
            resolve_visible_optical_state_point(
                &card,
                &point(425.0),
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(VisibleOpticalStatePointError::AmbiguousFamilies)
        ));
        // Explicitly choosing the sampled constitutive family remains valid.
        resolve_visible_tabulated_dielectric_state_point(
            &card,
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
    }

    #[test]
    fn g0_elastic_resolvers_request_only_their_law_and_admit_orthotropy_atomically() {
        let complete_contact_card = solid_card(
            "test-isotropic-solid",
            [1_000.0, 900.0],
            [10.0e9, 8.0e9],
            [0.25, 0.30],
            [50.0e6, 30.0e6],
        );
        let elastic = resolve_isotropic_elastic_state_point(
            &complete_contact_card,
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        assert_eq!(elastic.resolved().properties().len(), 3);
        assert_eq!(elastic.density_kg_m3().to_bits(), 950.0_f64.to_bits());
        assert_eq!(elastic.young_modulus_pa().to_bits(), 9.0e9_f64.to_bits());
        assert_eq!(elastic.poisson_ratio().to_bits(), 0.275_f64.to_bits());

        let card = orthotropic_card([0.25, 0.10, 0.20]);
        let orthotropic = resolve_orthotropic_elastic_state_point(
            &card,
            &point(425.0),
            MaterialPropertySelection::SingleClaimOnly,
            1.0e-3,
        )
        .unwrap();
        assert_eq!(orthotropic.resolved().properties().len(), 10);
        assert_eq!(orthotropic.density_kg_m3().to_bits(), 780.0_f64.to_bits());
        assert_eq!(
            orthotropic.law().e.map(f64::to_bits),
            [11.0e9_f64, 2.75e9_f64, 1.35e9_f64].map(f64::to_bits)
        );
        assert_eq!(
            orthotropic.law().nu.map(f64::to_bits),
            [0.25_f64, 0.10_f64, 0.20_f64].map(f64::to_bits)
        );
        assert_eq!(
            orthotropic.law().g.map(f64::to_bits),
            [1.1e9_f64, 0.75e9_f64, 0.55e9_f64].map(f64::to_bits)
        );

        assert!(matches!(
            resolve_orthotropic_elastic_state_point(
                &orthotropic_card([2.0, 2.0, 2.0]),
                &point(425.0),
                MaterialPropertySelection::SingleClaimOnly,
                1.0e-3,
            ),
            Err(MaterialStatePointError::InvalidDerived {
                quantity: "orthotropic_compliance"
            })
        ));
    }

    #[test]
    fn g0_hot_solid_extrapolation_refuses_instead_of_reusing_room_temperature_data() {
        let lead = solid_card(
            "lead-pb99.99",
            [11_360.0, 11_100.0],
            [16.0e9, 8.0e9],
            [0.44, 0.46],
            [18.0e6, 3.0e6],
        );
        assert!(matches!(
            resolve_isotropic_solid_state_point(
                &lead,
                &point(700.0),
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(MaterialStatePointError::Query {
                source: MatDbError::NoClaimInDomain { .. },
                ..
            })
        ));
    }

    #[test]
    fn g0_reduced_modulus_binds_ordered_state_identities() {
        let lead = solid_card(
            "lead-pb99.99",
            [11_360.0, 11_100.0],
            [16.0e9, 8.0e9],
            [0.44, 0.46],
            [18.0e6, 3.0e6],
        );
        let glass = solid_card(
            "soda-lime-glass",
            [2500.0, 2480.0],
            [72.0e9, 68.0e9],
            [0.22, 0.23],
            [1.0e9, 0.8e9],
        );
        let lead = resolve_isotropic_solid_state_point(
            &lead,
            &point(293.15),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        let glass = resolve_isotropic_solid_state_point(
            &glass,
            &point(293.15),
            MaterialPropertySelection::SingleClaimOnly,
        )
        .unwrap();
        let lead_glass = lead.reduced_modulus_against(&glass).unwrap();
        let glass_lead = glass.reduced_modulus_against(&lead).unwrap();
        assert_eq!(lead_glass.value_pa.to_bits(), glass_lead.value_pa.to_bits());
        assert_ne!(lead_glass.identity, glass_lead.identity);
        assert_eq!(
            lead_glass.surface_a_state_identity,
            lead.resolved().identity()
        );
        assert_eq!(
            lead_glass.surface_b_state_identity,
            glass.resolved().identity()
        );
    }

    #[test]
    fn g0_interface_state_is_atomic_order_invariant_and_history_bound() {
        let requirements = [
            ScalarPropertyRequirement::try_new(
                "kinetic-friction-coefficient",
                Dims::NONE,
                ScalarAdmissibility::NonNegative,
            )
            .unwrap(),
            ScalarPropertyRequirement::try_new(
                "adhesion-energy",
                Dims([0, 1, -2, 0, 0, 0]),
                ScalarAdmissibility::NonNegative,
            )
            .unwrap(),
        ];
        let virgin = interface_card("virgin-cleaned");
        let forward = resolve_interface_state_point(
            &virgin,
            &point(425.0),
            &requirements,
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("complete interface state resolves");
        let reverse = resolve_interface_state_point(
            &virgin,
            &point(425.0),
            &[requirements[1].clone(), requirements[0].clone()],
            MaterialPropertySelection::SingleClaimOnly,
        )
        .expect("requirement order is not semantic");
        assert_eq!(forward.identity(), reverse.identity());
        let pins = requirements
            .iter()
            .rev()
            .map(|requirement| {
                (
                    requirement.name().to_owned(),
                    virgin.claims_for(requirement.name())[0].0,
                )
            })
            .collect();
        let pinned = resolve_interface_state_point(
            &virgin,
            &point(425.0),
            &requirements,
            MaterialPropertySelection::PinnedByProperty(pins),
        )
        .expect("exact per-property pins admit independently of offered order");
        assert_ne!(
            forward.identity(),
            pinned.identity(),
            "selection policy is provenance and remains identity-bearing"
        );
        let friction = forward
            .property("kinetic-friction-coefficient")
            .unwrap()
            .value_si();
        assert!((friction - 0.24).abs() < 1.0e-15);
        assert_ne!(
            forward.identity(),
            resolve_interface_state_point(
                &interface_card("run-in-1000-cycles"),
                &point(425.0),
                &requirements,
                MaterialPropertySelection::SingleClaimOnly,
            )
            .expect("second complete state resolves")
            .identity(),
            "interface history is load-bearing even when values happen to match"
        );
    }

    #[test]
    fn g0_interface_state_refuses_partial_or_out_of_domain_resolution() {
        let requirements = [
            ScalarPropertyRequirement::try_new(
                "kinetic-friction-coefficient",
                Dims::NONE,
                ScalarAdmissibility::NonNegative,
            )
            .unwrap(),
            ScalarPropertyRequirement::try_new(
                "missing-wear-coefficient",
                Dims::NONE,
                ScalarAdmissibility::NonNegative,
            )
            .unwrap(),
        ];
        let card = interface_card("virgin-cleaned");
        assert!(matches!(
            resolve_interface_state_point(
                &card,
                &point(425.0),
                &requirements,
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(MaterialStatePointError::Query {
                source: MatDbError::UnknownProperty { .. },
                ..
            })
        ));
        assert!(matches!(
            resolve_interface_state_point(
                &card,
                &point(700.0),
                &requirements[..1],
                MaterialPropertySelection::SingleClaimOnly,
            ),
            Err(MaterialStatePointError::Query {
                source: MatDbError::NoClaimInDomain { .. },
                ..
            })
        ));
    }
}

