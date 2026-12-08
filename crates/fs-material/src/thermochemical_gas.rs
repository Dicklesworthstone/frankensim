//! One species/temperature/composition evaluation for acoustics and fluid heat transport.
//!
//! NASA-9 thermodynamics, the ideal-gas EOS and Wilke viscosity remain owned by
//! `fs-thermochem`. Pure-species viscosity and conductivity are queried through
//! the existing material-card resolver at exactly the same state. Conductivity
//! uses Wassiljewa--Mason--Saxena with the already evaluated Wilke denominators.
//! No calorically-perfect gamma, air preset or second species registry is used.
//! WMS reference: Mason and Saxena, Phys. Fluids 1, 361 (1958),
//! doi:10.1063/1.1724352. The shared viscosity interaction is retained explicitly.
//!
//! This is a frozen-composition, dilute ideal gas with local-equilibrium heat
//! capacities. Sound speed is the frozen-composition adiabatic derivative;
//! chemical-equilibrium sound speed, molecular relaxation, condensation and
//! real-gas effects are NOT modeled. The legacy USSA gas evaluator is unchanged.

mod temperature;

/// Original temperature-dependent Wilke/WMS conductivity and interval means.
pub mod conductivity;
/// Prepared numerical gas-state queries with full material authority retained.
pub mod numerical;

/// Conservative density/energy reconstruction and closed-volume gas heating.
pub mod energy;
/// Explicit nonideal mechanical/phase binding over the same canonical species.
pub mod nonideal;
/// Explicit binding of verified species, NASA-9 and transport packs.
pub mod packs;

use std::sync::Arc;

use fs_matdb::{MaterialCard, QueryPoint};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{DynViscosity, Pressure, QuantitySpec, Temperature};
use fs_thermochem::SpeciesId;
use fs_thermochem::eos::{IdealGasEosEvaluationV1, IdealGasEosV1};
use fs_thermochem::mixture::{
    FrozenIdealGasMixtureEvaluationV1, FrozenIdealGasMixtureModelV1,
    FrozenIdealGasMixturePropertiesV1,
};
use fs_thermochem::transport::{
    WilkeGasViscosityComponentV1, WilkeGasViscosityEvaluationV1, WilkeGasViscosityMixtureV1,
};

use crate::MaterialError;
use crate::fluid_transport::{FluidTransport, FluidTransportState};
use crate::gas::GasState;
use crate::state_point::{
    MaterialPropertySelection, ResolvedMaterialStatePoint, ScalarAdmissibility,
    ScalarPropertyRequirement, THERMAL_CONDUCTIVITY_DIMS, THERMAL_CONDUCTIVITY_PROPERTY,
    resolve_material_state_point,
};

/// Explicit assignment of pure-species transport data to a canonical species.
/// The assignment is caller authority; a material name does not identify a gas.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeciesTransportMaterial {
    /// Species identity shared with the NASA-9 mixture, not a new name system.
    pub species: SpeciesId,
    /// Source-backed pure viscosity [Pa s] and conductivity [W/(m K)].
    pub material: MaterialCard,
    /// Explicit source-selection policy for this species, including any pinned claims.
    pub selection: MaterialPropertySelection,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ThermochemicalGasModelInner {
    pub(crate) thermodynamics: FrozenIdealGasMixtureModelV1,
    pub(crate) transport: Vec<SpeciesTransportMaterial>,
    pub(crate) water_component: Option<usize>,
    pub(crate) source_packs: Vec<packs::ThermochemicalPackReceipt>,
}

/// Re-evaluable physical medium. Changing composition or source data constructs
/// a new model; changing temperature/pressure evaluates the same source laws.
#[derive(Clone)]
pub struct ThermochemicalGasModel {
    inner: Arc<ThermochemicalGasModelInner>,
}

impl core::fmt::Debug for ThermochemicalGasModel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ThermochemicalGasModel")
            .field("thermodynamics", &self.inner.thermodynamics)
            .field("transport", &self.inner.transport)
            .field("water_component", &self.inner.water_component)
            .field("source_packs", &self.inner.source_packs)
            .finish()
    }
}

impl PartialEq for ThermochemicalGasModel {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner) || *self.inner == *other.inner
    }
}

struct GasThermodynamics {
    temperature: Temperature,
    pressure: Pressure,
    properties: FrozenIdealGasMixturePropertiesV1,
    eos: IdealGasEosEvaluationV1,
    gamma: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::thermochemical_gas) struct GasTransportFields {
    pub(in crate::thermochemical_gas) state: GasState,
    pub(in crate::thermochemical_gas) transport: FluidTransportState,
    pub(in crate::thermochemical_gas) internal_energy: f64,
    pub(in crate::thermochemical_gas) enthalpy: f64,
}

fn invalid(what: impl Into<String>) -> MaterialError {
    MaterialError::Parameters { what: what.into() }
}
fn failure(stage: &str, error: impl core::fmt::Display) -> MaterialError {
    invalid(format!("thermochemical gas {stage}: {error}"))
}
fn positive(value: f64) -> bool { value.is_finite() && value > 0.0 }
fn typed(kind: QuantityKind) -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static))
}

/// The same explicitly typed coordinate convention as source-backed GasState.
fn coordinates(point: &QueryPoint) -> Result<(Temperature, Pressure), MaterialError> {
    let coordinate = |axis: &str, kind| {
        if point.axis_quantities().get(axis) != Some(&typed(kind)) {
            return Err(invalid(format!("{axis} needs its explicit absolute physical quantity")));
        }
        point.axes().get(axis).copied().ok_or_else(|| invalid(format!("missing {axis}")))
    };
    let t = coordinate("temperature", QuantityKind::AbsoluteTemperature)?;
    let p = coordinate("pressure", QuantityKind::Pressure)?;
    // NASA-9 regions and every pure-transport claim own the supported domain.
    // The legacy calorically-perfect air fit's envelope is not this model's.
    // Source support still does not prove ideal-gas accuracy or phase stability.
    if !positive(t) || !positive(p) {
        return Err(invalid(
            "thermochemical gas requires finite positive absolute temperature and pressure",
        ));
    }
    Ok((Temperature::new(t), Pressure::new(p)))
}

impl ThermochemicalGasModel {
    /// Bind exactly one transport card to every active canonical species.
    /// Input order is immaterial; species/card pairs are sorted together.
    /// Zero species, duplicate assignments, unknown/missing species and an
    /// absent water label refuse before any material evaluation.
    pub fn new(
        thermodynamics: FrozenIdealGasMixtureModelV1,
        mut transport: Vec<SpeciesTransportMaterial>,
        water_species: Option<&SpeciesId>,
    ) -> Result<Self, MaterialError> {
        let components = thermodynamics.components();
        if transport.len() != components.len() {
            return Err(invalid("each active thermochemical species needs exactly one transport material"));
        }
        transport.sort_by(|a, b| a.species.cmp(&b.species));
        if transport.iter().zip(components).any(|(data, model)| &data.species != model.species()) {
            return Err(invalid("duplicate, missing or foreign species in transport material assignments"));
        }
        let water_component = water_species.map(|species| {
            components.iter().position(|model| model.species() == species)
                .ok_or_else(|| invalid("explicit water species is absent from the active mixture"))
        }).transpose()?;
        Ok(Self {
            inner: Arc::new(ThermochemicalGasModelInner {
                thermodynamics,
                transport,
                water_component,
                source_packs: Vec::new(),
            }),
        })
    }

    pub(crate) fn inner_mut(&mut self) -> &mut ThermochemicalGasModelInner {
        Arc::make_mut(&mut self.inner)
    }

    /// Retained NASA-9 species and canonical composition.
    #[must_use]
    pub fn thermodynamics(&self) -> &FrozenIdealGasMixtureModelV1 {
        &self.inner.thermodynamics
    }
    /// Source transport assignments in exactly the same canonical species order.
    #[must_use]
    pub fn transport_materials(&self) -> &[SpeciesTransportMaterial] {
        &self.inner.transport
    }
    /// Pack bindings retained by a source-backed constructor; empty for models
    /// assembled directly from cards. Empty does not assert source authority.
    #[must_use]
    pub fn source_packs(&self) -> &[packs::ThermochemicalPackReceipt] {
        &self.inner.source_packs
    }

    /// Append the words that name this medium: the mixture
    /// ([`FrozenIdealGasMixtureModelV1::identity_words`]), each species'
    /// transport card by its content hash with its selection policy, the
    /// water component, and every pack receipt with its four fields. Two
    /// models with the same words evaluate alike at every point.
    pub fn identity_words(&self, words: &mut Vec<u64>) {
        self.inner.thermodynamics.identity_words(words);
        self.source_identity_words(words);
    }

    /// Append the immutable catalog identity without composition or live state.
    ///
    /// Retains every species' complete caloric model, transport card and
    /// selection policy, explicit water identity and original pack receipts in
    /// canonical species order. Different mixtures of the same catalog share
    /// these words; different source laws or bindings do not. Material query
    /// axes belong to each parcel and are not part of a stream's catalog.
    pub fn catalog_identity_words(&self, words: &mut Vec<u64>) {
        words.push(u64::from_le_bytes(*b"gascat01"));
        let components = self.inner.thermodynamics.components();
        words.push(components.len() as u64);
        for component in components {
            component.identity_words(words);
        }
        self.source_identity_words(words);
    }

    // Shared suffix of the original model identity and catalog identity. Keep
    // the original word order so existing closed-parcel identities do not move.
    fn source_identity_words(&self, words: &mut Vec<u64>) {
        use fs_thermochem::byte_words;
        let ThermochemicalGasModelInner {
            thermodynamics: _,
            transport,
            water_component,
            source_packs,
        } = self.inner.as_ref();
        words.push(transport.len() as u64);
        for assigned in transport {
            let SpeciesTransportMaterial {
                species,
                material,
                selection,
            } = assigned;
            byte_words(species.as_str().as_bytes(), words);
            byte_words(material.content_hash().as_bytes(), words);
            match selection {
                MaterialPropertySelection::SingleClaimOnly => words.push(0),
                MaterialPropertySelection::PreferObservationBacked => words.push(1),
                MaterialPropertySelection::PinnedByProperty(pins) => {
                    words.extend([2, pins.len() as u64]);
                    for (property, fs_matdb::ClaimId(claim)) in pins {
                        byte_words(property.as_bytes(), words);
                        byte_words(claim.as_bytes(), words);
                    }
                }
            }
        }
        match water_component {
            None => words.push(0),
            Some(index) => words.extend([1, *index as u64]),
        }
        words.push(source_packs.len() as u64);
        for receipt in source_packs {
            let packs::ThermochemicalPackReceipt {
                species,
                species_pack,
                nasa9_pack,
                transport_pack,
            } = receipt;
            byte_words(species.as_str().as_bytes(), words);
            for pack in [species_pack, nasa9_pack, transport_pack] {
                byte_words(pack.as_bytes(), words);
            }
        }
    }

    /// Explicitly identified water species, if any; never inferred from a name
    /// or molar mass. A zero-fraction composition replacement omits its label.
    #[must_use]
    pub fn water_species(&self) -> Option<&SpeciesId> {
        self.inner
            .water_component
            .map(|index| self.inner.thermodynamics.components()[index].species())
    }

    /// Replace composition while retaining each active species' NASA-9 law,
    /// pure transport source, phase label and original pack identity. Fractions refer
    /// to [`Self::thermodynamics`]' canonical component order, not the order in
    /// which the original model was constructed. This creates a new static
    /// constitutive model; it does not change the mass or energy of a gas parcel.
    /// Explicit zero fractions are omitted before calling the shared active-
    /// species owner, so a source-backed gas can enter a field from zero without
    /// an invented trace concentration. `self` retains the full source set.
    ///
    /// # Errors
    /// The existing mixture owner refuses an unsupported basis, missing
    /// fractions, or a composition whose canonical sum is not exact one.
    pub fn with_composition(
        &self,
        composition: fs_thermochem::Composition,
    ) -> Result<Self, MaterialError> {
        let components = self.inner.thermodynamics.components();
        let fractions = composition.fractions();
        if fractions.len() != components.len() {
            return Err(invalid("replacement composition must cover every source species in canonical order"));
        }
        let active = fractions.iter().enumerate().filter(|(_, fraction)| **fraction > 0.0)
            .map(|(index, _)| index).collect::<Vec<_>>();
        let thermodynamics = FrozenIdealGasMixtureModelV1::new(
            active.iter().map(|&index| components[index].clone()).collect(),
            fs_thermochem::Composition::new(composition.basis(),
                active.iter().map(|&index| fractions[index]).collect())
                .map_err(|error| failure("active composition", error))?,
        )
        .map_err(|error| failure("composition replacement", error))?;
        let water = self.inner.water_component.filter(|&index| fractions[index] > 0.0)
            .map(|index| components[index].species());
        let mut revised = Self::new(
            thermodynamics,
            active.iter().map(|&index| self.inner.transport[index].clone()).collect(),
            water,
        )?;
        let surviving = self.inner.source_packs.iter().filter(|receipt|
            revised.inner.thermodynamics.components().iter().any(|component| component.species() == &receipt.species))
            .cloned().collect();
        revised.inner_mut().source_packs = surviving;
        Ok(revised)
    }

    /// Resolve a generated composition from nonnegative species amounts [mol].
    ///
    /// Amounts use this bank's canonical species order. Only exact zeros are
    /// omitted; a positive amount that cannot be represented as a positive
    /// mole fraction refuses instead of silently losing a reaction product.
    /// The existing generated-simplex closure corrects floating-point roundoff
    /// before the original composition owner checks its exact unit sum. Every
    /// surviving NASA-9, transport, water and pack identity is retained.
    /// This changes an immutable constitutive model, not parcel mass or energy.
    pub fn with_mole_amounts(&self, amounts: &[fs_qty::Amount]) -> Result<Self, MaterialError> {
        self.with_composition(self.mole_composition_from_amounts(amounts)?)
    }

    // Shared original amount conversion for complete gas models and immutable
    // caloric laws. Producing only the composition avoids cloning source cards
    // once here and again when a cell's caloric law is constructed.
    pub(crate) fn mole_composition_from_amounts(
        &self, amounts: &[fs_qty::Amount],
    ) -> Result<fs_thermochem::Composition, MaterialError> {
        if amounts.len() != self.inner.thermodynamics.components().len()
            || amounts.iter().any(|amount| !amount.value().is_finite() || amount.value() < 0.0)
        {
            return Err(invalid("mole amounts must cover every source species and be finite/nonnegative"));
        }
        // Scaling first avoids overflowing a valid extensive inventory. It also
        // makes composition independent of the caller's total parcel size.
        let scale = amounts.iter().map(|amount| amount.value()).fold(0.0_f64, f64::max);
        if !positive(scale) {
            return Err(invalid("at least one positive species amount is required"));
        }
        let mut fractions: Vec<_> = amounts.iter().map(|amount| amount.value() / scale).collect();
        let total: f64 = fractions.iter().sum();
        for fraction in &mut fractions { *fraction /= total; }
        if fractions.iter().zip(amounts).any(|(&fraction, amount)| amount.value() > 0.0 && !positive(fraction)) {
            return Err(invalid("positive species amount has an unrepresentable mole fraction"));
        }
        fs_thermal::enthalpy::advection::species::close_generated_simplex(&mut fractions)
            .map_err(|error| failure("generated mole composition", error))?;
        let composition = fs_thermochem::Composition::new(
            fs_thermochem::CompositionBasis::MoleFraction, fractions,
        ).map_err(|error| failure("generated mole composition", error))?;
        Ok(composition)
    }

    /// Resolve a declared vapor in equilibrium with liquid water. The caller
    /// chooses this phase condition explicitly; the ordinary frozen-gas
    /// evaluator makes no condensation claim. Uses the existing Buck owner
    /// within its stated liquid-water temperature window, without extrapolation.
    pub fn evaluate_with_liquid_water_limit(
        &self,
        point: &QueryPoint,
    ) -> Result<ResolvedThermochemicalGasState, MaterialError> {
        let (temperature, pressure) = coordinates(point)?;
        let water = self
            .inner
            .water_component
            .ok_or_else(|| invalid("liquid-water phase check needs an explicit water species"))?;
        let fraction = self.inner.thermodynamics.mole_composition().fractions()[water];
        let saturation = crate::gas::saturation_pressure_water_pa(temperature.value())?;
        if fraction > saturation / pressure.value() {
            return Err(invalid(
                "supersaturated thermochemical gas needs condensation physics",
            ));
        }
        self.evaluate(point)
    }

    /// Admit the SAME IAPWS saturation reference used by finite condensation.
    ///
    /// This explicit policy preserves the legacy Buck policy unchanged. It
    /// admits the condensation owner's 273.16--323.15 K, 20--200 kPa ideal-gas
    /// domain, with no enhancement/fugacity or liquid-pressure correction.
    /// Only 256 machine epsilons of pressure-reconstruction roundoff are
    /// allowed; physically supersaturated primitives still refuse. This is a
    /// phase check, not a sink: no water or latent heat disappears here.
    pub fn evaluate_with_iapws_liquid_water_limit(
        &self,
        point: &QueryPoint,
    ) -> Result<ResolvedThermochemicalGasState, MaterialError> {
        use crate::phase::condensation::{MINIMUM_TEMPERATURE_K, MAXIMUM_TEMPERATURE_K,
            MINIMUM_PRESSURE_PA, MAXIMUM_PRESSURE_PA};
        let (temperature, pressure) = coordinates(point)?;
        let water = self.inner.water_component
            .ok_or_else(|| invalid("IAPWS liquid-water admission needs an explicit water species"))?;
        if !(MINIMUM_TEMPERATURE_K..=MAXIMUM_TEMPERATURE_K).contains(&temperature.value())
            || !(MINIMUM_PRESSURE_PA..=MAXIMUM_PRESSURE_PA).contains(&pressure.value())
            || (self.inner.thermodynamics.components()[water].molar_mass().value()
                / 0.018_015_268 - 1.0).abs() > 1.0e-5
        {
            return Err(invalid("IAPWS moist-gas phase check requires ordinary H2O, 273.16..=323.15 K and 20..=200 kPa"));
        }
        let saturation = fs_thermochem::water::SaturatedWaterState::at_temperature(temperature)
            .map_err(|error| failure("IAPWS saturation", error))?.pressure().value();
        let partial = self.inner.thermodynamics.mole_composition().fractions()[water] * pressure.value();
        if partial - saturation > 256.0 * f64::EPSILON * saturation {
            return Err(invalid("supersaturated thermochemical gas needs condensation physics"));
        }
        self.evaluate(point)
    }

    /// Resolve ALL physical coefficients at one common typed temperature/pressure.
    /// Other source conditions remain in `point` and are never invented here.
    /// Transport cards supply `dynamic_viscosity` and `thermal_conductivity`;
    /// heat capacity, molar mass and the gas constant belong solely to NASA-9.
    /// Pure transport is evaluated at total pressure, as in the dilute Wilke law.
    ///
    /// # Errors
    /// Refuses out-of-domain/ambiguous/incomplete source claims, invalid heat
    /// capacities, invalid thermodynamic states and unrepresentable arithmetic.
    /// No partially updated medium is returned.
    pub fn evaluate(
        &self, point: &QueryPoint,
    ) -> Result<ResolvedThermochemicalGasState, MaterialError> {
        let (temperature, pressure) = coordinates(point)?;
        let thermodynamics = self.inner.thermodynamics.evaluate(temperature, pressure)
            .map_err(|error| failure("thermodynamics", error))?;
        let gas = Self::gas_thermodynamics(temperature, pressure, thermodynamics.properties())?;
        let requirements = [
            ScalarPropertyRequirement::try_new("dynamic_viscosity", DynViscosity::DIMS,
                ScalarAdmissibility::StrictlyPositive).map_err(|error| failure("viscosity requirement", error))?,
            ScalarPropertyRequirement::try_new(THERMAL_CONDUCTIVITY_PROPERTY, THERMAL_CONDUCTIVITY_DIMS,
                ScalarAdmissibility::StrictlyPositive).map_err(|error| failure("conductivity requirement", error))?,
        ];
        let mut resolved = Vec::with_capacity(self.inner.transport.len());
        let mut viscosities = Vec::with_capacity(self.inner.transport.len());
        for (data, species) in self.inner.transport.iter().zip(self.inner.thermodynamics.components()) {
            let material = resolve_material_state_point(&data.material, point, &requirements, data.selection.clone())
                .map_err(|error| failure("transport material", error))?;
            let mu = material.property("dynamic_viscosity")
                .ok_or_else(|| invalid("missing resolved species viscosity"))?.value_si();
            viscosities.push(WilkeGasViscosityComponentV1::new(
                data.species.clone(), species.molar_mass(), DynViscosity::new(mu),
            ).map_err(|error| failure("species viscosity", error))?);
            resolved.push(material);
        }
        let mole_comp = self.inner.thermodynamics.mole_composition();
        let mole_sum: f64 = mole_comp.fractions().iter().sum();
        let wilke_comp = if mole_sum.to_bits() == 1.0_f64.to_bits() {
            mole_comp.clone()
        } else {
            self.inner.thermodynamics.declared_composition().clone()
        };
        let viscosity = WilkeGasViscosityMixtureV1::new(
            gas.temperature, viscosities, wilke_comp,
        ).map_err(|error| failure("viscosity mixture", error))?
            .evaluate().map_err(|error| failure("Wilke evaluation", error))?;
        let fractions = mole_comp.fractions();
        let conductivity = wms_conductivity(
            resolved.iter().map(|material| material.property(THERMAL_CONDUCTIVITY_PROPERTY)
                .map(|property| property.value_si())
                .ok_or_else(|| invalid("missing resolved species conductivity"))),
            fractions, viscosity.receipt().denominator_bits(),
        )?;
        let fields = self.gas_transport_fields(&gas, viscosity.dynamic_viscosity().value(), conductivity)?;
        Ok(ResolvedThermochemicalGasState {
            state: fields.state, thermodynamics, eos: gas.eos,
            viscosity, components: resolved, transport: fields.transport,
            specific_internal_energy_j_kg: fields.internal_energy,
            specific_enthalpy_j_kg: fields.enthalpy,
            source_packs: self.inner.source_packs.clone(),
        })
    }

    fn gas_thermodynamics(
        temperature: Temperature, pressure: Pressure, properties: FrozenIdealGasMixturePropertiesV1,
    ) -> Result<GasThermodynamics, MaterialError> {
        let cp = properties.mass_specific_cp().value();
        let cv = properties.mass_specific_cv().value();
        let gamma = cp / cv;
        if !positive(cp) || !positive(cv) || !gamma.is_finite()
            || gamma <= 1.0 || gamma > 5.0 / 3.0 + 1.0e-9 {
            return Err(invalid("NASA-9 gas needs positive cp/cv and physical frozen gamma in (1,5/3]"));
        }
        let eos = IdealGasEosV1::new(properties.molar_mass())
            .map_err(|error| failure("EOS construction", error))?
            .evaluate_pt(temperature, pressure).map_err(|error| failure("EOS", error))?;
        Ok(GasThermodynamics { temperature, pressure, properties, eos, gamma })
    }

    fn gas_transport_fields(
        &self, gas: &GasThermodynamics, mu: f64, conductivity: f64,
    ) -> Result<GasTransportFields, MaterialError> {
        let properties = gas.properties;
        let cp = properties.mass_specific_cp().value();
        let density = gas.eos.mass_density().value();
        let gas_constant = gas.eos.specific_gas_constant().value();
        let sound_speed = fs_math::det::sqrt(gas.gamma * gas_constant * gas.temperature.value());
        let transport = FluidTransportState::try_new(density, cp, conductivity, mu)?;
        let impedance = density * sound_speed;
        let molar_mass = properties.molar_mass().value();
        let internal_energy = properties.u().value() / molar_mass;
        let enthalpy = properties.h().value() / molar_mass;
        if !positive(sound_speed) || !positive(impedance)
            || !internal_energy.is_finite() || !enthalpy.is_finite() {
            return Err(invalid("thermochemical sound speed, impedance or specific energy is unrepresentable"));
        }
        let state = GasState {
            temperature: gas.temperature.value(), pressure: gas.pressure.value(), density, sound_speed,
            dynamic_viscosity: mu, thermal_conductivity: conductivity, gamma: gas.gamma,
            specific_gas_constant: gas_constant, specific_heat_cp: cp,
            prandtl: transport.prandtl(), characteristic_impedance: impedance,
            water_mole_fraction: self.inner.water_component.map_or(0.0, |index| {
                self.inner.thermodynamics.mole_composition().fractions()[index]
            }),
        };
        Ok(GasTransportFields { state, transport, internal_energy, enthalpy })
    }
}


// These immutable denominators are the L1 Wilke operation's actual outputs.
// Share precisely the original WMS operation with prepared source integration;
// neither a new interaction formula nor an averaged-conductivity model belongs here.
fn wms_conductivity(
    pure_values: impl IntoIterator<Item = Result<f64, MaterialError>>,
    fractions: &[f64], denominator_bits: &[u64],
) -> Result<f64, MaterialError> {
    let mut conductivity = 0.0;
    let mut pure_values = pure_values.into_iter();
    if fractions.len() != denominator_bits.len() {
        return Err(invalid("WMS source arrays differ"));
    }
    for (&fraction, &bits) in fractions.iter().zip(denominator_bits) {
        let pure = pure_values.next().ok_or_else(|| invalid("missing WMS pure source"))??;
        let contribution = fraction * (pure / f64::from_bits(bits));
        if !positive(contribution) { return Err(invalid("WMS conductivity contribution is unrepresentable")); }
        conductivity += contribution;
    }
    if pure_values.next().is_some() || !positive(conductivity) {
        return Err(invalid("WMS conductivity is unrepresentable"));
    }
    Ok(conductivity)
}

/// Immutable common state retaining its original thermodynamic and material sources.
/// A borrowed GasState is a numerical view, not a replacement source authority.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedThermochemicalGasState {
    state: GasState,
    thermodynamics: FrozenIdealGasMixtureEvaluationV1,
    eos: IdealGasEosEvaluationV1,
    viscosity: WilkeGasViscosityEvaluationV1,
    components: Vec<ResolvedMaterialStatePoint>,
    transport: FluidTransportState,
    specific_internal_energy_j_kg: f64,
    specific_enthalpy_j_kg: f64,
    source_packs: Vec<packs::ThermochemicalPackReceipt>,
}
impl ResolvedThermochemicalGasState {
    /// Exact species/model/transport pack identities used to construct this
    /// state. Composition and evaluation receipts remain in `thermodynamics`.
    #[must_use]
    pub fn source_packs(&self) -> &[packs::ThermochemicalPackReceipt] {
        &self.source_packs
    }
    /// Complete medium consumed by the existing duct, radiation and gas solvers.
    #[must_use]
    pub const fn state(&self) -> &GasState { &self.state }
    /// Original species thermodynamics, including source enthalpy references.
    #[must_use]
    pub const fn thermodynamics(&self) -> &FrozenIdealGasMixtureEvaluationV1 { &self.thermodynamics }
    /// Mechanical EOS evaluated with that mixture's actual molar mass.
    #[must_use]
    pub const fn equation_of_state(&self) -> &IdealGasEosEvaluationV1 { &self.eos }
    /// Actual shared L1 viscosity evaluation.
    #[must_use]
    pub const fn viscosity(&self) -> &WilkeGasViscosityEvaluationV1 { &self.viscosity }
    /// Pure transport source bundles in canonical species order.
    #[must_use]
    pub fn components(&self) -> &[ResolvedMaterialStatePoint] { &self.components }
    /// Mass-specific internal energy [J/kg], including the declared reference.
    #[must_use]
    pub const fn specific_internal_energy_j_kg(&self) -> f64 { self.specific_internal_energy_j_kg }
    /// Mass-specific enthalpy [J/kg], including the declared reference.
    #[must_use]
    pub const fn specific_enthalpy_j_kg(&self) -> f64 { self.specific_enthalpy_j_kg }
}
impl FluidTransport for ResolvedThermochemicalGasState {
    fn transport_state(&self) -> Result<FluidTransportState, MaterialError> { Ok(self.transport) }
}

#[cfg(test)]
#[path = "thermochemical_gas_tests.rs"]
pub(crate) mod tests;
