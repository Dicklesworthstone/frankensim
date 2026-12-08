//! Nonisothermal molecular exchange between solids and the original gas.
//!
//! Both temperatures evolve. The shared molecular owner supplies outgoing and
//! incoming mass fluxes at their respective temperatures; the original NASA-9
//! species supplies the energy of each stream. Maxwellian molecules crossing
//! a surface carry h(T)-R_specific*T/2, including the original energy datum.
//! The flux-weighted translational mean is 2RT rather than the bulk 3RT/2:
//! Nathanson (2021), sections 1 and 3,
//! <https://doi.org/10.1007/978-3-030-63963-1_27>.
//!
//! Assumes equilibrium internal modes, energy/angle-independent equal sticking
//! probabilities, specular reflection of nonsticking molecules, and a local
//! free-molecular vapor. Carrier/nonsticking molecules supply no additional
//! thermal accommodation by default. The explicit `accommodation` extension
//! adds their reflected heat to the SAME endpoint. There is no gas film,
//! Knudsen-layer flow, jet energy,
//! external heat, solid pressure work, or moving-mesh update in this operation.
//!
//! Rates are explicit, frozen at the initial temperatures. BOTH gross streams
//! are inventory-bounded, including zero net mass with unequal temperatures.
//! Exact isothermal saturation is a stationary solution: its equal counterflows
//! may turn over the inventory repeatedly without depleting it. Refine the
//! physical timestep to resolve evolving temperatures and backpressure.

/// Explicit reflected-molecule heat on the original caloric and gas owners.
pub mod accommodation;
/// Finite solid inventory and fusion energy on the original equilibrium chart.
pub mod equilibrium;
/// Source-resolved molecular mass, momentum and energy at a drifting interface.
pub mod kinetic;
/// Reciprocal molecular loads on explicitly stationary, supported surfaces.
pub mod momentum;

/// Joint exchange of heterogeneous surfaces against one evolving gas snapshot.
pub mod chamber;
/// Coupled original heat histories and one evolving thermochemical gas.
#[cfg(feature = "frozen-process-plants")]
#[path = "gas/timeline.rs"]
pub mod timeline;

use crate::thermochemical_gas::{
    ThermochemicalGasModel,
    energy::{
        GasEnergyError,
        parcel::{
            ClosedGasParcel,
            transfer::species::boundary::{
                GasSpeciesBoundaryCandidate, GasSpeciesBoundarySolve, SpeciesBoundaryRelativeTransfer,
            },
        },
    },
};
use fs_thermal::sublimation::{
    SolidSurfaceState, SublimationError, SublimationLaw, SublimationProperties, SurfaceKinetics,
    VaporReservoir,
    molecular::{molecular_mass_flux, molecular_mass_flux_with_kinetics},
};
use fs_thermochem::{SpeciesId, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K};

/// Explicit caller binding; neither chemical identity nor datum follows from a name.
#[derive(Clone, Debug, PartialEq)]
pub struct GasSurfaceBinding {
    /// Canonical gas species explicitly associated with the sublimation law.
    pub species: SpeciesId,
    pub accommodation_coefficient: f64,
    /// Added to the original solid h to express storage in the gas species datum.
    /// This is a fixed reference offset, not extra latent heat or supplied heat.
    pub solid_enthalpy_offset_j_kg: f64,
}

/// Existing gas reconstruction plus explicit phase-coupling admission budgets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasSurfaceSolve {
    pub gas: GasSpeciesBoundarySolve,
    /// Each gross withdrawal / its own initial solid or vapor inventory, in (0,1).
    /// This controls counterflow stiffness even at zero net mass with unequal
    /// temperatures. Exact isothermal saturation is exempt only when the WHOLE
    /// exchanging system is stationary; gross turnover is still reported.
    /// The opt-in equilibrium lane uses only the initially SOLID condensed mass.
    pub maximum_gross_inventory_fraction: f64,
    /// Absolute agreement required for h_v(T)-(h_s+offset)=L(T), at BOTH endpoints.
    /// A reference offset cannot repair incompatible temperature dependence.
    pub latent_compatibility_tolerance_j_kg: f64,
}

/// Original-owner refusal or a failed physical compatibility/balance check.
#[derive(Clone, Debug, PartialEq)]
pub enum GasSurfaceError {
    Invalid(&'static str),
    /// Frozen gross rates exceed an original inventory allowance. A caller may
    /// retry the entire interval at or below this conservative duration.
    InventoryLimit {
        maximum_duration_s: f64,
    },
    Surface(SublimationError),
    Gas(GasEnergyError),
    CaloricMismatch {
        temperature_k: f64,
        residual_j_kg: f64,
        tolerance_j_kg: f64,
    },
    EnergyBalance {
        residual_j: f64,
        tolerance_j: f64,
    },
}
impl core::fmt::Display for GasSurfaceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "nonisothermal solid/gas exchange: {self:?}")
    }
}
impl std::error::Error for GasSurfaceError {}
impl From<SublimationError> for GasSurfaceError {
    fn from(value: SublimationError) -> Self {
        Self::Surface(value)
    }
}
impl From<GasEnergyError> for GasSurfaceError {
    fn from(value: GasEnergyError) -> Self {
        Self::Gas(value)
    }
}

/// Accounts for the SAME accepted molecular streams, in coherent SI units.
#[derive(Clone, Debug, PartialEq)]
pub struct GasSurfaceStep {
    pub outgoing_mass_kg: f64,
    pub incoming_mass_kg: f64,
    /// Positive sublimation, negative deposition.
    pub transferred_mass_kg: f64,
    pub surface_temperature_k: [f64; 2],
    pub gas_temperature_k: [f64; 2],
    pub vapor_partial_pressure_pa: [f64; 2],
    pub outgoing_specific_energy_j_kg: f64,
    /// None when no incoming molecules require this caloric query.
    pub incoming_specific_energy_j_kg: Option<f64>,
    /// Complete signed energy delivered to the gas; already includes phase energy.
    /// The accommodation extension also includes its separately reported heat.
    pub energy_into_gas_j: f64,
    /// Actual original-chart caloric storage plus intended transferred-mass
    /// reference energy (including fusion storage when the chart supplies it).
    /// Mass representation roundoff is independently admitted by its mass budget.
    pub solid_energy_change_j: f64,
    pub gas_energy_change_j: f64,
    /// Sum of original-law solid and gas caloric residuals, with formation
    /// constants canceled before evaluation. Absolute reports can round away
    /// this small balance; their displayed sum is not the acceptance criterion.
    pub energy_residual_j: f64,
    pub mass_residual_kg: f64,
    /// Positive thickness loss, negative frost growth, using endpoint density.
    pub recession_m: f64,
}

/// Publish the solid and gas together after the surrounding coupling accepts.
#[derive(Clone, Debug, PartialEq)]
pub struct GasSurfaceCandidate<'catalog> {
    solid: SolidSurfaceState,
    gas: GasSpeciesBoundaryCandidate<'catalog>,
    step: GasSurfaceStep,
}
impl<'catalog> GasSurfaceCandidate<'catalog> {
    #[must_use]
    pub const fn solid(&self) -> SolidSurfaceState {
        self.solid
    }
    #[must_use]
    pub const fn gas(&self) -> &ClosedGasParcel {
        self.gas.gas()
    }
    #[must_use]
    pub const fn catalog(&self) -> &'catalog ThermochemicalGasModel {
        self.gas.catalog()
    }
    #[must_use]
    pub const fn gas_exchange(&self) -> &GasSpeciesBoundaryCandidate<'catalog> {
        &self.gas
    }
    #[must_use]
    pub const fn step(&self) -> &GasSurfaceStep {
        &self.step
    }
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        SolidSurfaceState,
        ClosedGasParcel,
        &'catalog ThermochemicalGasModel,
        GasSurfaceStep,
    ) {
        let (gas, catalog, _) = self.gas.into_parts();
        (self.solid, gas, catalog, self.step)
    }
}

fn invalid(message: &'static str) -> GasSurfaceError {
    GasSurfaceError::Invalid(message)
}
fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}
fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), GasSurfaceError> {
    if cancelled() {
        Err(SublimationError::Cancelled.into())
    } else {
        Ok(())
    }
}

// Admission, not a constitutive law: the supplied original chart still owns
// all values, domains and temperature dependence.
fn phase_at<L: SublimationLaw + ?Sized>(
    law: &L,
    temperature: f64,
    molar_mass: f64,
) -> Result<SublimationProperties, GasSurfaceError> {
    let [lower, upper] = law.temperature_range_k();
    if !positive(lower) || !positive(upper) || lower > upper {
        return Err(invalid(
            "invalid solid/vapor constitutive temperature range",
        ));
    }
    if !temperature.is_finite() || temperature < lower || temperature > upper {
        return Err(SublimationError::TemperatureOutOfRange {
            temperature_k: temperature,
            minimum_k: lower,
            maximum_k: upper,
        }
        .into());
    }
    let properties = law.properties(temperature)?;
    if !positive(properties.latent_heat_j_kg)
        || !positive(properties.solid_density_kg_m3)
        || !positive(properties.molar_mass_kg_mol)
        || !nonnegative(properties.saturation_pressure_pa)
        || !nonnegative(properties.saturation_pressure_derivative_pa_k)
        || !properties.latent_heat_derivative_j_kg_k.is_finite()
        || (properties.molar_mass_kg_mol / molar_mass - 1.0).abs() > 64.0 * f64::EPSILON
    {
        return Err(invalid(
            "inadmissible phase data or disagreement with the original gas species molar mass",
        ));
    }
    Ok(properties)
}
fn compatibility(
    vapor_enthalpy: f64,
    solid_enthalpy: f64,
    offset: f64,
    latent: f64,
    temperature: f64,
    tolerance: f64,
) -> Result<f64, GasSurfaceError> {
    let residual = (vapor_enthalpy - (solid_enthalpy + offset)) - latent;
    if !residual.is_finite() || residual.abs() > tolerance {
        return Err(GasSurfaceError::CaloricMismatch {
            temperature_k: temperature,
            residual_j_kg: residual,
            tolerance_j_kg: tolerance,
        });
    }
    Ok(residual)
}

#[derive(Clone, Copy)]
struct GasSpeciesSnapshot {
    molar_mass: f64,
    specific_gas_constant: f64,
    temperature_k: f64,
    partial_pressure_pa: f64,
    vapor_mass_kg: f64,
    incoming_specific_energy_j_kg: Option<f64>,
}

#[derive(Clone, Copy)]
struct SurfaceSnapshot {
    solid: SolidSurfaceState,
    /// Equality is checked on temperature and pressure BEFORE multiplying by
    /// exposure. A tiny underflowed net transfer is not proof of stationarity.
    stationary_equilibrium: bool,
    /// The initially emitting phase; distinct from total condensed storage.
    available_solid_mass_kg: f64,
    gas: GasSpeciesSnapshot,
    temperature_k: f64,
    /// Admitted original phase anchor and pure-solid storage, retained when a
    /// mixed-phase owner replaces `solid` with its complete bulk inventory.
    latent_heat_j_kg: f64,
    /// Actual admitted h_v-(h_s+offset)-L. A tolerance is not exact equality:
    /// retain this correction in the solid target instead of hiding dm*delta.
    source_alignment_residual_j_kg: f64,
    pure_solid_enthalpy_j_kg: f64,
    /// Original species h(T_surface)-h(T_gas), evaluated before formation terms.
    partial_enthalpy_change_j_kg: f64,
    outgoing_mass_kg: f64,
    incoming_mass_kg: f64,
    transferred_mass_kg: f64,
    outgoing_specific_energy_j_kg: f64,
    incoming_specific_energy_j_kg: Option<f64>,
}

#[derive(Clone, Copy)]
struct PreparedSurface {
    solid: SolidSurfaceState,
    surface_temperature_k: [f64; 2],
    outgoing_mass_kg: f64,
    incoming_mass_kg: f64,
    transferred_mass_kg: f64,
    outgoing_specific_energy_j_kg: f64,
    incoming_specific_energy_j_kg: Option<f64>,
    energy_into_gas_j: f64,
    phase_relative_energy_into_gas_j: f64,
    relative_energy_into_gas_j: f64,
    /// External heat supplied to condensed storage, excluding molecular/reflected heat.
    supplied_heat_j: f64,
    solid_energy_change_j: f64,
    energy_residual_j: f64,
    recession_m: f64,
}

fn validate_controls(controls: GasSurfaceSolve, duration_s: f64) -> Result<(), GasSurfaceError> {
    controls.gas.gas.validate()?;
    if !nonnegative(duration_s)
        || !positive(controls.maximum_gross_inventory_fraction)
        || controls.maximum_gross_inventory_fraction >= 1.0
        || !positive(controls.latent_compatibility_tolerance_j_kg)
        || !positive(controls.gas.mass_tolerance_kg)
        || !positive(controls.gas.energy_tolerance_j)
    {
        return Err(invalid(
            "finite duration and positive bounded solve controls required",
        ));
    }
    Ok(())
}

// Cache only evaluated numerical views of the ORIGINAL old gas. A chamber
// queries each participating species once, independently of surface count.
fn species_snapshot(
    gas: &ClosedGasParcel,
    catalog: &ThermochemicalGasModel,
    id: &SpeciesId,
) -> Result<GasSpeciesSnapshot, GasSurfaceError> {
    let species = catalog
        .thermodynamics()
        .components()
        .iter()
        .find(|species| species.species() == id)
        .ok_or(invalid(
            "sublimating species needs its complete original gas source",
        ))?;
    let molar_mass = species.molar_mass().value();
    let specific_gas_constant = UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K / molar_mass;
    if !positive(molar_mass) || !positive(specific_gas_constant) {
        return Err(invalid(
            "original gas species has an unrepresentable molar mass or gas constant",
        ));
    }
    let temperature_k = gas.state().state().temperature;
    let partial_pressure_pa = gas.species_partial_pressure_pa(id)?;
    let vapor_mass_kg = gas.species_mass_kg(id)?;
    let incoming_specific_energy_j_kg = if vapor_mass_kg == 0.0 {
        None
    } else {
        let energy = catalog.species_specific_enthalpy_j_kg(id, temperature_k)?
            - 0.5 * specific_gas_constant * temperature_k;
        if !energy.is_finite() {
            return Err(invalid("incoming molecular energy is unrepresentable"));
        }
        Some(energy)
    };
    Ok(GasSpeciesSnapshot {
        molar_mass,
        specific_gas_constant,
        temperature_k,
        partial_pressure_pa,
        vapor_mass_kg,
        incoming_specific_energy_j_kg,
    })
}

// No endpoint or gas reconstruction here: all surfaces must first see the
// same old gas and jointly admit their gross inventory budget.
fn snapshot_surface<L, F>(
    law: &L,
    binding: &GasSurfaceBinding,
    solid: SolidSurfaceState,
    gas: GasSpeciesSnapshot,
    catalog: &ThermochemicalGasModel,
    temperature_from_enthalpy: &F,
    duration_s: f64,
    controls: GasSurfaceSolve,
) -> Result<SurfaceSnapshot, GasSurfaceError>
where
    L: SublimationLaw + ?Sized,
    F: Fn(f64) -> Result<f64, SublimationError> + ?Sized,
{
    if !positive(solid.mass_kg) {
        return Err(invalid(
            "finite surface state, datum and admissible sticking probability required",
        ));
    }
    validate_surface(binding, solid)?;
    let temperature_k = temperature_from_enthalpy(solid.specific_enthalpy_j_kg)?;
    snapshot_surface_at_temperature(
        law, binding, solid, gas, catalog, temperature_k, duration_s, controls,
    )
}

// A supported interface may have no volatile inventory. Its nonvolatile
// substrate owns temperature and storage; its deposit still owns species h.
fn validate_surface(
    binding: &GasSurfaceBinding,
    solid: SolidSurfaceState,
) -> Result<(), GasSurfaceError> {
    if !nonnegative(solid.mass_kg)
        || !solid.specific_enthalpy_j_kg.is_finite()
        || !nonnegative(solid.area_m2)
        || !binding.solid_enthalpy_offset_j_kg.is_finite()
        || !binding.accommodation_coefficient.is_finite()
        || !(0.0..=1.0).contains(&binding.accommodation_coefficient)
    {
        return Err(invalid(
            "finite surface state, datum and admissible sticking probability required",
        ));
    }
    Ok(())
}

// Both condensed owners validate their actual inventory before entering this
// shared molecular snapshot. A bare admitted substrate has an incoming stream
// but cannot emit a nonexistent coating, even at the species saturation point.
#[allow(clippy::too_many_arguments)]
fn snapshot_surface_at_temperature<L: SublimationLaw + ?Sized>(
    law: &L,
    binding: &GasSurfaceBinding,
    solid: SolidSurfaceState,
    gas: GasSpeciesSnapshot,
    catalog: &ThermochemicalGasModel,
    temperature_k: f64,
    duration_s: f64,
    controls: GasSurfaceSolve,
) -> Result<SurfaceSnapshot, GasSurfaceError> {
    snapshot_surface_at_temperature_with_kinetics(
        law,
        binding,
        solid,
        gas,
        catalog,
        temperature_k,
        SurfaceKinetics {
            accommodation_coefficient: binding.accommodation_coefficient,
            mass_transfer_coefficient_m_s: None,
        },
        duration_s,
        controls,
    )
}

#[allow(clippy::too_many_arguments)]
fn snapshot_surface_at_temperature_with_kinetics<L: SublimationLaw + ?Sized>(
    law: &L,
    binding: &GasSurfaceBinding,
    solid: SolidSurfaceState,
    gas: GasSpeciesSnapshot,
    catalog: &ThermochemicalGasModel,
    temperature_k: f64,
    kinetics: SurfaceKinetics,
    duration_s: f64,
    controls: GasSurfaceSolve,
) -> Result<SurfaceSnapshot, GasSurfaceError> {
    let phase = phase_at(law, temperature_k, gas.molar_mass)?;
    let vapor_enthalpy = catalog.species_specific_enthalpy_j_kg(&binding.species, temperature_k)?;
    let source_alignment_residual_j_kg = compatibility(
        vapor_enthalpy,
        solid.specific_enthalpy_j_kg,
        binding.solid_enthalpy_offset_j_kg,
        phase.latent_heat_j_kg,
        temperature_k,
        controls.latent_compatibility_tolerance_j_kg,
    )?;
    let flux = molecular_mass_flux_with_kinetics(
        law,
        temperature_k,
        kinetics,
        VaporReservoir::Prescribed {
            partial_pressure_pa: gas.partial_pressure_pa,
            temperature_k: gas.temperature_k,
        },
    )?;
    let exposure = solid.area_m2 * duration_s;
    let outgoing_mass_kg = if solid.mass_kg == 0.0 {
        0.0
    } else {
        flux.outgoing_kg_m2_s * exposure
    };
    let incoming_mass_kg = flux.incoming_kg_m2_s * exposure;
    let transferred_mass_kg = if solid.mass_kg == 0.0 {
        -incoming_mass_kg
    } else {
        flux.net_kg_m2_s * exposure
    };
    let outgoing_specific_energy_j_kg =
        vapor_enthalpy - 0.5 * gas.specific_gas_constant * temperature_k;
    if !nonnegative(exposure)
        || !nonnegative(outgoing_mass_kg)
        || !nonnegative(incoming_mass_kg)
        || !transferred_mass_kg.is_finite()
        || !outgoing_specific_energy_j_kg.is_finite()
        || (gas.vapor_mass_kg == 0.0 && incoming_mass_kg != 0.0)
    {
        return Err(invalid(
            "molecular gross streams or energy are unrepresentable",
        ));
    }
    let incoming_specific_energy_j_kg = if incoming_mass_kg == 0.0 {
        None
    } else {
        gas.incoming_specific_energy_j_kg
    };
    let partial_enthalpy_change_j_kg = if outgoing_mass_kg == 0.0 && incoming_mass_kg == 0.0 {
        0.0
    } else {
        catalog.species_specific_enthalpy_change_j_kg(
            &binding.species, gas.temperature_k, temperature_k,
        )?
    };
    Ok(SurfaceSnapshot {
        solid,
        stationary_equilibrium: solid.mass_kg > 0.0
            && temperature_k == gas.temperature_k
            && phase.saturation_pressure_pa == gas.partial_pressure_pa,
        available_solid_mass_kg: solid.mass_kg,
        gas,
        temperature_k,
        latent_heat_j_kg: phase.latent_heat_j_kg,
        source_alignment_residual_j_kg,
        pure_solid_enthalpy_j_kg: solid.specific_enthalpy_j_kg,
        partial_enthalpy_change_j_kg,
        outgoing_mass_kg,
        incoming_mass_kg,
        transferred_mass_kg,
        outgoing_specific_energy_j_kg,
        incoming_specific_energy_j_kg,
    })
}

#[derive(Clone, Copy)]
struct MolecularStreamEnergy {
    difference_j_kg: f64,
    phase_relative_energy_into_gas_j: f64,
    relative_energy_into_gas_j: f64,
    energy_into_gas_j: f64,
}

// Share the original NASA enthalpy increment and molecular kinetic correction
// across whole-body and supported storage. Formation references cancel BEFORE
// the sensible terms are combined; reflection is included exactly once.
fn molecular_stream_energy(
    snapshot: SurfaceSnapshot,
    reflected_heat_into_gas_j: f64,
) -> Result<MolecularStreamEnergy, GasSurfaceError> {
    if !reflected_heat_into_gas_j.is_finite() {
        return Err(invalid("reflected molecular heat is unrepresentable"));
    }
    let difference = snapshot.partial_enthalpy_change_j_kg
        - 0.5 * snapshot.gas.specific_gas_constant
            * (snapshot.temperature_k - snapshot.gas.temperature_k);
    let phase_relative_energy_into_gas_j = snapshot.transferred_mass_kg
        * (snapshot.partial_enthalpy_change_j_kg
            - 0.5 * snapshot.gas.specific_gas_constant * snapshot.temperature_k)
        + snapshot.incoming_mass_kg * difference;
    let relative_energy_into_gas_j =
        phase_relative_energy_into_gas_j + reflected_heat_into_gas_j;
    let energy_into_gas_j = snapshot.transferred_mass_kg
        * snapshot.outgoing_specific_energy_j_kg
        + snapshot.incoming_mass_kg * difference;
    let energy_into_gas_j = if reflected_heat_into_gas_j == 0.0 {
        energy_into_gas_j
    } else {
        energy_into_gas_j + reflected_heat_into_gas_j
    };
    if !energy_into_gas_j.is_finite() || !relative_energy_into_gas_j.is_finite() {
        return Err(invalid("molecular stream energy is unrepresentable"));
    }
    Ok(MolecularStreamEnergy {
        difference_j_kg: difference,
        phase_relative_energy_into_gas_j,
        relative_energy_into_gas_j,
        energy_into_gas_j,
    })
}

// Original condensed storage increment, evaluated relative to an authored h.
// At the current bulk h this is the thermal update. At a terminal fusion h it
// is the same balance's event denominator, without subtracting formation terms
// or replaying a gas reconstruction.
fn condensed_thermal_target(
    snapshot: SurfaceSnapshot,
    reference_enthalpy_j_kg: f64,
    molecular_energy_difference_j_kg: f64,
    reflected_heat_into_gas_j: f64,
) -> f64 {
    let caloric_change = snapshot.transferred_mass_kg
        * (reference_enthalpy_j_kg
            - snapshot.pure_solid_enthalpy_j_kg
            - snapshot.latent_heat_j_kg
            - snapshot.source_alignment_residual_j_kg
            + 0.5 * snapshot.gas.specific_gas_constant * snapshot.temperature_k)
        - snapshot.incoming_mass_kg * molecular_energy_difference_j_kg;
    caloric_change - reflected_heat_into_gas_j
}

// Called only for finite, nonnegative gross transfers. Rounding the admitted
// duration downward makes the returned bound conservative; zero means no
// positive duration was representable under this original inventory budget.
fn inventory_limit(
    duration_s: f64,
    gross_mass_kg: f64,
    inventory_kg: f64,
    maximum_fraction: f64,
) -> Option<f64> {
    if gross_mass_kg == 0.0
        || (inventory_kg > 0.0 && gross_mass_kg / inventory_kg <= maximum_fraction)
    {
        return None;
    }
    let limit = duration_s * ((inventory_kg * maximum_fraction) / gross_mass_kg);
    Some(if limit > 0.0 {
        limit.next_down().max(0.0)
    } else {
        0.0
    })
}

fn prepare_surface<L, F>(
    law: &L,
    binding: &GasSurfaceBinding,
    snapshot: SurfaceSnapshot,
    catalog: &ThermochemicalGasModel,
    temperature_from_enthalpy: &F,
    controls: GasSurfaceSolve,
) -> Result<PreparedSurface, GasSurfaceError>
where
    L: SublimationLaw + ?Sized,
    F: Fn(f64) -> Result<f64, SublimationError> + ?Sized,
{
    prepare_surface_with_heat(
        law, binding, snapshot, catalog, temperature_from_enthalpy, controls, 0.0,
    )
}

// A reflected stream carries heat but no net species mass. Deposit its opposite
// into the ORIGINAL solid caloric endpoint, not a later temperature-only patch.
#[allow(clippy::too_many_arguments)]
fn prepare_surface_with_heat<L, F>(
    law: &L,
    binding: &GasSurfaceBinding,
    snapshot: SurfaceSnapshot,
    catalog: &ThermochemicalGasModel,
    temperature_from_enthalpy: &F,
    controls: GasSurfaceSolve,
    reflected_heat_into_gas_j: f64,
) -> Result<PreparedSurface, GasSurfaceError>
where
    L: SublimationLaw + ?Sized,
    F: Fn(f64) -> Result<f64, SublimationError> + ?Sized,
{
    prepare_surface_with_endpoint(binding, snapshot, controls, reflected_heat_into_gas_j, |h| {
        let temperature = temperature_from_enthalpy(h)?;
        let properties = phase_at(law, temperature, snapshot.gas.molar_mass)?;
        let vapor_h = catalog.species_specific_enthalpy_j_kg(&binding.species, temperature)?;
        compatibility(vapor_h, h, binding.solid_enthalpy_offset_j_kg,
            properties.latent_heat_j_kg, temperature, controls.latent_compatibility_tolerance_j_kg)?;
        Ok((temperature, properties))
    })
}

// One original extensive mass/energy update for pure and mixed condensed stores.
// The physical caloric owner admits the final h and its PURE SOLID properties;
// no apparent latent heat capacity or separate fusion source is introduced.
fn prepare_surface_with_endpoint(
    binding: &GasSurfaceBinding,
    snapshot: SurfaceSnapshot,
    controls: GasSurfaceSolve,
    reflected_heat_into_gas_j: f64,
    endpoint: impl FnOnce(f64) -> Result<(f64, SublimationProperties), GasSurfaceError>,
) -> Result<PreparedSurface, GasSurfaceError> {
    prepare_surface_with_boundary(
        binding,
        snapshot,
        controls,
        reflected_heat_into_gas_j,
        None,
        endpoint,
    )
}

// A terminal interface event may select the exact original fusion knot. Its
// actual extensive energy defect still passes the same storage budget below;
// all ordinary callers retain the original computed endpoint bit for bit.
fn prepare_surface_with_boundary(
    binding: &GasSurfaceBinding,
    snapshot: SurfaceSnapshot,
    controls: GasSurfaceSolve,
    reflected_heat_into_gas_j: f64,
    terminal_enthalpy_j_kg: Option<f64>,
    endpoint: impl FnOnce(f64) -> Result<(f64, SublimationProperties), GasSurfaceError>,
) -> Result<PreparedSurface, GasSurfaceError> {
    let energy = molecular_stream_energy(snapshot, reflected_heat_into_gas_j)?;
    let SurfaceSnapshot {
        solid,
        temperature_k,
        outgoing_mass_kg,
        incoming_mass_kg,
        transferred_mass_kg,
        outgoing_specific_energy_j_kg,
        incoming_specific_energy_j_kg,
        ..
    } = snapshot;
    let next_mass = solid.mass_kg - transferred_mass_kg;
    let mass_residual = (next_mass - solid.mass_kg) + transferred_mass_kg;
    if !positive(next_mass)
        || (transferred_mass_kg != 0.0 && next_mass == solid.mass_kg)
        || !mass_residual.is_finite()
        || mass_residual.abs() > controls.gas.mass_tolerance_kg
    {
        return Err(invalid(
            "molecular solid mass or energy increment is unrepresentable",
        ));
    }
    let offset = binding.solid_enthalpy_offset_j_kg;
    // The phase law supplies the already-admitted latent anchor. In a mixed
    // store only bulk-minus-pure-solid h is additional storage (fusion once).
    let thermal_target = condensed_thermal_target(
        snapshot,
        solid.specific_enthalpy_j_kg,
        energy.difference_j_kg,
        reflected_heat_into_gas_j,
    );
    let specific_change = thermal_target / next_mass;
    let computed_enthalpy = solid.specific_enthalpy_j_kg + specific_change;
    let next_enthalpy = terminal_enthalpy_j_kg.unwrap_or(computed_enthalpy);
    if !specific_change.is_finite()
        || !computed_enthalpy.is_finite()
        || !next_enthalpy.is_finite()
        || (specific_change != 0.0 && next_enthalpy == solid.specific_enthalpy_j_kg)
    {
        return Err(invalid(
            "molecular solid caloric increment is unrepresentable",
        ));
    }
    let (final_temperature, final_phase) = endpoint(next_enthalpy)?;
    let thermal_change = next_mass * (next_enthalpy - solid.specific_enthalpy_j_kg);
    let solid_energy_change_j = thermal_change
        - transferred_mass_kg * (solid.specific_enthalpy_j_kg + offset);
    let energy_residual_j = thermal_change - thermal_target;
    if !solid_energy_change_j.is_finite()
        || !energy_residual_j.is_finite()
        || energy_residual_j.abs() > controls.gas.energy_tolerance_j
    {
        return Err(GasSurfaceError::EnergyBalance {
            residual_j: energy_residual_j,
            tolerance_j: controls.gas.energy_tolerance_j,
        });
    }
    let recession_m = if solid.area_m2 == 0.0 {
        0.0
    } else {
        transferred_mass_kg / final_phase.solid_density_kg_m3 / solid.area_m2
    };
    if !recession_m.is_finite() {
        return Err(invalid("molecular surface recession is unrepresentable"));
    }
    Ok(PreparedSurface {
        solid: SolidSurfaceState {
            mass_kg: next_mass,
            specific_enthalpy_j_kg: next_enthalpy,
            area_m2: solid.area_m2,
        },
        surface_temperature_k: [temperature_k, final_temperature],
        outgoing_mass_kg,
        incoming_mass_kg,
        transferred_mass_kg,
        outgoing_specific_energy_j_kg,
        incoming_specific_energy_j_kg,
        energy_into_gas_j: energy.energy_into_gas_j,
        phase_relative_energy_into_gas_j: energy.phase_relative_energy_into_gas_j,
        relative_energy_into_gas_j: energy.relative_energy_into_gas_j,
        supplied_heat_j: 0.0,
        solid_energy_change_j,
        energy_residual_j,
        recession_m,
    })
}

fn admit_surface_inventory(
    snapshot: SurfaceSnapshot,
    duration_s: f64,
    controls: GasSurfaceSolve,
) -> Result<(), GasSurfaceError> {
    // Both streams are retained for molecular pressure and gross histories.
    // Only the artificial turnover time restriction disappears: at equal T
    // and exact saturation neither the solid nor the gas changes, including
    // optional reflected heat. No tolerance-based equilibrium is inferred.
    if snapshot.stationary_equilibrium {
        return Ok(());
    }
    let limit = [
        inventory_limit(
            duration_s,
            snapshot.outgoing_mass_kg,
            snapshot.available_solid_mass_kg,
            controls.maximum_gross_inventory_fraction,
        ),
        inventory_limit(
            duration_s,
            snapshot.incoming_mass_kg,
            snapshot.gas.vapor_mass_kg,
            controls.maximum_gross_inventory_fraction,
        ),
    ]
    .into_iter()
    .flatten()
    .reduce(f64::min);
    if let Some(maximum_duration_s) = limit {
        return Err(GasSurfaceError::InventoryLimit { maximum_duration_s });
    }
    Ok(())
}

/// One explicit conservative molecular interval against an evolving original gas.
///
/// The callback inverts the original solid specific-enthalpy chart. The binding
/// must align that chart with the original species h, with the declared latent
/// difference at both endpoints. No constant-cp gas or second energy inversion
/// is used. The original parcel reconstructs all accepted gas properties once.
///
/// All gross rates use the initial state. Except at exact isothermal saturation,
/// a step that exceeds either gross inventory allowance returns a conservative
/// duration bound instead of clipping a stream. At that stationary solution,
/// equal opposing turnover is integrated without a timestep restriction while
/// retaining its gross streams. Exact extinction/vacuum and unsupported states refuse.
/// Both endpoints are returned together; no accepted input is ever modified.
#[allow(clippy::too_many_arguments)]
pub fn advance_surface_with_gas<'catalog, L: SublimationLaw + ?Sized>(
    law: &L,
    binding: &GasSurfaceBinding,
    solid: SolidSurfaceState,
    gas: &ClosedGasParcel,
    catalog: &'catalog ThermochemicalGasModel,
    temperature_from_enthalpy: impl Fn(f64) -> Result<f64, SublimationError>,
    duration_s: f64,
    controls: GasSurfaceSolve,
    mut cancelled: impl FnMut() -> bool,
) -> Result<GasSurfaceCandidate<'catalog>, GasSurfaceError> {
    poll(&mut cancelled)?;
    validate_controls(controls, duration_s)?;
    let gas_snapshot = species_snapshot(gas, catalog, &binding.species)?;
    let snapshot = snapshot_surface(
        law,
        binding,
        solid,
        gas_snapshot,
        catalog,
        &temperature_from_enthalpy,
        duration_s,
        controls,
    )?;
    admit_surface_inventory(snapshot, duration_s, controls)?;
    poll(&mut cancelled)?;
    let prepared = prepare_surface(
        law,
        binding,
        snapshot,
        catalog,
        &temperature_from_enthalpy,
        controls,
    )?;
    poll(&mut cancelled)?;
    let row = SpeciesBoundaryRelativeTransfer {
        species: binding.species.clone(),
        mass_into_gas_kg: prepared.transferred_mass_kg,
        relative_energy_into_gas_j: prepared.relative_energy_into_gas_j,
    };
    let endpoint = gas.exchange_species_boundary_relative(catalog, &[row], controls.gas, &mut cancelled)?;
    finish_surface(binding, solid, gas, gas_snapshot, prepared, endpoint, controls, cancelled)
}

// Shared publication checks for the specular and accommodating scalar paths.
#[allow(clippy::too_many_arguments)]
fn finish_surface<'catalog>(
    binding: &GasSurfaceBinding,
    solid: SolidSurfaceState,
    gas: &ClosedGasParcel,
    gas_snapshot: GasSpeciesSnapshot,
    prepared: PreparedSurface,
    endpoint: GasSpeciesBoundaryCandidate<'catalog>,
    controls: GasSurfaceSolve,
    mut cancelled: impl FnMut() -> bool,
) -> Result<GasSurfaceCandidate<'catalog>, GasSurfaceError> {
    let gas_change = endpoint.step().stored_energy_change_j;
    let residual = prepared.energy_residual_j + endpoint.step().energy_residual_j;
    if !residual.is_finite() || residual.abs() > controls.gas.energy_tolerance_j {
        return Err(GasSurfaceError::EnergyBalance {
            residual_j: residual,
            tolerance_j: controls.gas.energy_tolerance_j,
        });
    }
    let mass_residual =
        (prepared.solid.mass_kg - solid.mass_kg) + (endpoint.gas().mass_kg() - gas.mass_kg());
    if !mass_residual.is_finite() || mass_residual.abs() > controls.gas.mass_tolerance_kg {
        return Err(invalid("molecular endpoints failed total mass accounting"));
    }
    let final_pressure = endpoint
        .gas()
        .species_partial_pressure_pa(&binding.species)?;
    let final_gas_temperature = endpoint.gas().state().state().temperature;
    poll(&mut cancelled)?;
    Ok(GasSurfaceCandidate {
        solid: prepared.solid,
        gas: endpoint,
        step: GasSurfaceStep {
            outgoing_mass_kg: prepared.outgoing_mass_kg,
            incoming_mass_kg: prepared.incoming_mass_kg,
            transferred_mass_kg: prepared.transferred_mass_kg,
            surface_temperature_k: prepared.surface_temperature_k,
            gas_temperature_k: [gas_snapshot.temperature_k, final_gas_temperature],
            vapor_partial_pressure_pa: [gas_snapshot.partial_pressure_pa, final_pressure],
            outgoing_specific_energy_j_kg: prepared.outgoing_specific_energy_j_kg,
            incoming_specific_energy_j_kg: prepared.incoming_specific_energy_j_kg,
            energy_into_gas_j: prepared.energy_into_gas_j,
            solid_energy_change_j: prepared.solid_energy_change_j,
            gas_energy_change_j: gas_change,
            energy_residual_j: residual,
            mass_residual_kg: mass_residual,
            recession_m: prepared.recession_m,
        },
    })
}

#[cfg(test)]
mod tests;

