//! Continuum liquid evaporation/condensation into the original finite gas.
//!
//! The shared Stefan-film law determines signed species mass. The original
//! liquid enthalpy chart and NASA-9 gas owner determine the two energy changes;
//! no constant-cp gas, humidity clipping, or second equation of state is used.
//! A fixed, explicit caloric-datum offset must reconcile the phase and gas
//! sources. An admitted source mismatch is retained in the energy transfer,
//! rather than silently losing mass times that mismatch.
//!
//! The original free-surface entry points use first-order, frozen-rate intervals.
//! Their film uses the initial gas
//! temperature, pressure and composition and a caller-supplied mass-transfer
//! coefficient. Incoming vapor carries its upstream gas enthalpy; outgoing
//! vapor carries its surface enthalpy. The optional [`heat`] path first solves
//! reciprocal sensible film heat on the same original calorics. A step that
//! overshoots equilibrium, consumes too much inventory or
//! changes temperature too far refuses with a smaller duration to retry.
//! The opt-in [`implicit`] owner solves the original thermal network and finite
//! gas at one endpoint, including latent, vapor-carried and sensible-film energy;
//! its adaptive window controls physical time error on the same coupled states.
//!
//! Gas volume and thermal reference geometry are fixed. The conserved thermal
//! account is liquid enthalpy plus gas internal energy; this is not a moving
//! liquid boundary, a rigid two-phase vessel, a boiling or a spray model.

/// Simultaneous retained liquid films sharing one finite gas inventory.
pub mod chamber;
/// Shrinking or growing spherical liquid inventory on the original phase owner.
pub mod droplet;
/// Liquid-interface exchange with sensible and fusion storage in one condensed body.
pub mod equilibrium;
/// Implicit reciprocal sensible film heat, separately from vapor-carried energy.
pub mod heat;
/// Simultaneous original heat-network, vapor-inventory and gas-energy endpoints.
pub mod implicit;
/// Original heat transport and finite humidity feedback on one physical clock.
#[cfg(feature = "frozen-process-plants")]
pub mod timeline;
/// Fully-wetting wall films with dry onset and complete finite-inventory dry-out.
pub mod wall_film;
pub use heat::{
    GasEvaporationHeatCandidate, GasFilmHeatSolve, GasFilmHeatStep,
    advance_surface_with_gas_and_heat, advance_surface_with_gas_and_heat_mass_selection,
};

use crate::thermochemical_gas::{
    ThermochemicalGasModel,
    energy::{
        GasEnergyError,
        parcel::{
            ClosedGasParcel,
            transfer::species::boundary::{
                GasSpeciesBoundaryCandidate, GasSpeciesBoundarySolve,
                SpeciesBoundaryRelativeTransfer,
            },
        },
    },
};
use fs_thermal::evaporation::{
    EvaporationError, EvaporationLaw, GasFilm, LiquidSurfaceState, properties, surface_flux,
};
use fs_thermochem::SpeciesId;

/// Neither volatile identity nor its energy reference follows from a name.
#[derive(Clone, Debug, PartialEq)]
pub struct GasLiquidBinding {
    pub species: SpeciesId,
    /// Added to the original liquid h to express storage in the gas datum.
    pub liquid_enthalpy_offset_j_kg: f64,
}

/// Explicit physical-step and original gas reconstruction budgets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasEvaporationSolve {
    pub gas: GasSpeciesBoundarySolve,
    /// Maximum withdrawal divided by initial donor mass, strictly in (0,1).
    pub maximum_inventory_fraction: f64,
    /// Maximum absolute departure of either surface or gas temperature [K].
    pub maximum_temperature_increment_k: f64,
    /// Admitted |h_v - (h_l + offset) - L| at both surface endpoints [J/kg].
    pub latent_compatibility_tolerance_j_kg: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GasEvaporationError {
    Invalid(&'static str),
    Surface(EvaporationError),
    Gas(GasEnergyError),
    /// Retry from the same original states; no state was published.
    StepSizeLimit {
        maximum_duration_s: f64,
        reason: &'static str,
    },
    CaloricMismatch {
        temperature_k: f64,
        residual_j_kg: f64,
        tolerance_j_kg: f64,
    },
    EnergyBalance {
        residual_j: f64,
        tolerance_j: f64,
    },
    /// The admitted original gas/liquid branches do not contain the heat endpoint.
    HeatOutsideBracket {
        residual_temperature_k: [f64; 2],
    },
    /// The implicit sensible heat equation could not meet its temperature budget.
    HeatNotConverged {
        iterations: usize,
        residual_temperature_k: f64,
    },
    /// The admitted source domains do not bracket the joint heat-energy root.
    HeatEnergyOutsideBracket {
        residual_energy_j: [f64; 2],
    },
    /// Bounded scalar gas-temperature work was exhausted without a heat endpoint.
    HeatEnergyNotConverged {
        iterations: usize,
        residual_energy_j: f64,
    },
    Cancelled,
}
impl core::fmt::Display for GasEvaporationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "finite-gas liquid evaporation: {self:?}")
    }
}
impl std::error::Error for GasEvaporationError {}
impl From<EvaporationError> for GasEvaporationError {
    fn from(value: EvaporationError) -> Self {
        Self::Surface(value)
    }
}
impl From<GasEnergyError> for GasEvaporationError {
    fn from(value: GasEnergyError) -> Self {
        Self::Gas(value)
    }
}

/// All accounts refer to the same admitted signed species transfer.
#[derive(Clone, Debug, PartialEq)]
pub struct GasEvaporationStep {
    pub duration_s: f64,
    /// Original film flux integrated over area and duration, before the native
    /// inventory representation selects its nearby admitted increment.
    pub requested_transferred_mass_kg: f64,
    /// Positive liquid-to-gas evaporation; negative condensation.
    pub transferred_mass_kg: f64,
    pub surface_temperature_k: [f64; 2],
    pub gas_temperature_k: [f64; 2],
    pub vapor_partial_pressure_pa: [f64; 2],
    /// Phase-law latent portion only, already included in carried vapor energy.
    pub latent_energy_j: f64,
    /// Complete signed carried vapor energy, including the original gas datum.
    pub energy_into_gas_j: f64,
    /// Actual caloric increment plus intended transferred-mass reference energy.
    /// Represented inventory rounding is separately bounded by the mass budget.
    pub liquid_enthalpy_change_j: f64,
    /// Original gas owner's source-relative storage change, with the same
    /// separately budgeted mass-reference rounding convention.
    pub gas_internal_energy_change_j: f64,
    /// Formation references cancel before evaluating this actual thermal defect.
    pub energy_residual_j: f64,
    /// Actual liquid mass change plus actual volatile gas mass change.
    pub mass_residual_kg: f64,
    /// Positive thickness loss; geometry remains caller-owned.
    pub recession_m: f64,
}

/// Proposed original gas and liquid states, accepted or discarded together.
#[derive(Clone, Debug, PartialEq)]
pub struct GasEvaporationCandidate<'catalog> {
    liquid: LiquidSurfaceState,
    gas: GasSpeciesBoundaryCandidate<'catalog>,
    step: GasEvaporationStep,
}
impl<'catalog> GasEvaporationCandidate<'catalog> {
    pub const fn liquid(&self) -> LiquidSurfaceState {
        self.liquid
    }
    pub const fn gas(&self) -> &ClosedGasParcel {
        self.gas.gas()
    }
    pub const fn catalog(&self) -> &'catalog ThermochemicalGasModel {
        self.gas.catalog()
    }
    pub const fn step(&self) -> &GasEvaporationStep {
        &self.step
    }
    pub const fn gas_exchange(&self) -> &GasSpeciesBoundaryCandidate<'catalog> {
        &self.gas
    }
    pub fn into_parts(
        self,
    ) -> (
        LiquidSurfaceState,
        ClosedGasParcel,
        &'catalog ThermochemicalGasModel,
        GasEvaporationStep,
    ) {
        let (gas, catalog, _) = self.gas.into_parts();
        (self.liquid, gas, catalog, self.step)
    }
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}
fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), GasEvaporationError> {
    if cancelled() {
        Err(GasEvaporationError::Cancelled)
    } else {
        Ok(())
    }
}
fn smaller_step(duration_s: f64, reason: &'static str) -> GasEvaporationError {
    GasEvaporationError::StepSizeLimit {
        maximum_duration_s: (0.5 * duration_s).max(0.0),
        reason,
    }
}
fn compatibility(
    vapor: f64,
    liquid: f64,
    offset: f64,
    latent: f64,
    temperature: f64,
    tolerance: f64,
) -> Result<f64, GasEvaporationError> {
    let residual = (vapor - (liquid + offset)) - latent;
    if !residual.is_finite() || residual.abs() > tolerance {
        return Err(GasEvaporationError::CaloricMismatch {
            temperature_k: temperature,
            residual_j_kg: residual,
            tolerance_j_kg: tolerance,
        });
    }
    Ok(residual)
}

pub(super) fn validate_controls(
    controls: GasEvaporationSolve,
    duration_s: f64,
    mass_transfer_coefficient_m_s: f64,
) -> Result<(), GasEvaporationError> {
    controls.gas.gas.validate()?;
    if !nonnegative(duration_s)
        || !nonnegative(mass_transfer_coefficient_m_s)
        || !positive(controls.maximum_inventory_fraction)
        || controls.maximum_inventory_fraction >= 1.0
        || !positive(controls.maximum_temperature_increment_k)
        || !nonnegative(controls.latent_compatibility_tolerance_j_kg)
        || !positive(controls.gas.mass_tolerance_kg)
        || !positive(controls.gas.energy_tolerance_j)
    {
        return Err(GasEvaporationError::Invalid(
            "finite film/duration and positive bounded solve controls required",
        ));
    }
    Ok(())
}

/// Transfer one bounded interval through the shared continuum film law.
///
/// The callback inverts the original, admitted pure-liquid enthalpy branch.
/// The retained catalog permits a currently absent vapor to enter with its
/// original species, transport and caloric sources. Carrier species amounts,
/// auxiliary query coordinates and gas volume survive reconstruction.
///
/// Refine physical time for the frozen-film/rate approximation. The temperature
/// and equilibrium-crossing checks are admission limits, not error estimates.
/// Every failure, including cancellation, leaves both caller-owned inputs intact.
#[allow(clippy::too_many_arguments)]
pub fn advance_surface_with_gas<'catalog, L: EvaporationLaw + ?Sized>(
    law: &L,
    binding: &GasLiquidBinding,
    liquid: LiquidSurfaceState,
    gas: &ClosedGasParcel,
    catalog: &'catalog ThermochemicalGasModel,
    temperature_from_enthalpy: impl Fn(f64) -> Result<f64, EvaporationError>,
    mass_transfer_coefficient_m_s: f64,
    duration_s: f64,
    controls: GasEvaporationSolve,
    cancelled: impl FnMut() -> bool,
) -> Result<GasEvaporationCandidate<'catalog>, GasEvaporationError> {
    advance_surface_with_gas_mass_selection(
        law,
        binding,
        liquid,
        gas,
        catalog,
        temperature_from_enthalpy,
        mass_transfer_coefficient_m_s,
        duration_s,
        controls,
        Ok,
        cancelled,
    )
}

/// Original phase/gas source admission shared by free and wall-bound films.
struct GasLiquidSource {
    phase: fs_thermal::evaporation::EvaporationProperties,
    molecular_mass: f64,
    alignment: f64,
}

fn admit_liquid_source<L: EvaporationLaw + ?Sized>(
    law: &L,
    binding: &GasLiquidBinding,
    catalog: &ThermochemicalGasModel,
    surface_t: f64,
    liquid_h: f64,
    controls: GasEvaporationSolve,
) -> Result<GasLiquidSource, GasEvaporationError> {
    use GasEvaporationError as Error;
    if !liquid_h.is_finite() || !binding.liquid_enthalpy_offset_j_kg.is_finite() {
        return Err(Error::Invalid(
            "finite original liquid caloric datum required",
        ));
    }
    let phase = properties(law, surface_t)?;
    let original_species = catalog
        .thermodynamics()
        .components()
        .iter()
        .find(|source| source.species() == &binding.species)
        .ok_or(Error::Invalid(
            "evaporating species requires its complete original gas source",
        ))?;
    let molecular_mass = original_species.molar_mass().value();
    if !positive(molecular_mass)
        || (phase.molar_mass_kg_mol / molecular_mass - 1.0).abs() > 64.0 * f64::EPSILON
    {
        return Err(Error::Invalid(
            "phase and original gas species molar masses disagree",
        ));
    }
    let vapor_h = catalog.species_specific_enthalpy_j_kg(&binding.species, surface_t)?;
    let alignment = compatibility(
        vapor_h,
        liquid_h,
        binding.liquid_enthalpy_offset_j_kg,
        phase.latent_heat_j_kg,
        surface_t,
        controls.latent_compatibility_tolerance_j_kg,
    )?;
    Ok(GasLiquidSource {
        phase,
        molecular_mass,
        alignment,
    })
}

/// Prepared entirely against one original gas state. The chamber and legacy
/// single-surface paths share this rate, liquid-caloric and source-alignment owner.
struct PreparedGasLiquidSurface {
    original: LiquidSurfaceState,
    liquid: LiquidSurfaceState,
    duration_s: f64,
    terminal_enthalpy_j_kg: Option<f64>,
    requested_dm: f64,
    dm: f64,
    surface_temperature_k: [f64; 2],
    gas_temperature_k: f64,
    vapor_partial_pressure_pa: f64,
    old_vapor_mass_kg: f64,
    relative_energy_into_gas_j: f64,
    liquid_energy_residual_j: f64,
    liquid_mass_residual_kg: f64,
    liquid_enthalpy_change_j: f64,
    latent_energy_j: f64,
    recession_m: f64,
}

/// The original bulk chart supplies its liquid constituent separately from
/// bulk storage. They coincide in the legacy pure-liquid path.
struct LiquidCaloricState {
    temperature_k: f64,
    liquid_enthalpy_j_kg: f64,
    liquid_mass_fraction: f64,
    /// A resolved mixed-phase source can require its actual liquid density.
    liquid_density_kg_m3: Option<f64>,
}
impl LiquidCaloricState {
    fn admit_phase(
        &self,
        phase: fs_thermal::evaporation::EvaporationProperties,
        allow_completed: bool,
    ) -> Result<(), GasEvaporationError> {
        if !self.liquid_enthalpy_j_kg.is_finite()
            || !nonnegative(self.liquid_mass_fraction)
            || (!allow_completed && self.liquid_mass_fraction == 0.0)
            || self.liquid_mass_fraction > 1.0
        {
            return Err(GasEvaporationError::Invalid(
                "original caloric state requires a finite liquid constituent and an admitted liquid fraction",
            ));
        }
        if let Some(density) = self.liquid_density_kg_m3 {
            if !positive(density)
                || (phase.liquid_density_kg_m3 / density - 1.0).abs() > 64.0 * f64::EPSILON
            {
                return Err(GasEvaporationError::Invalid(
                    "evaporation density disagrees with the original LIQUID caloric branch",
                ));
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_surface<L: EvaporationLaw + ?Sized>(
    law: &L,
    binding: &GasLiquidBinding,
    liquid: LiquidSurfaceState,
    gas: &ClosedGasParcel,
    catalog: &ThermochemicalGasModel,
    temperature_from_enthalpy: impl Fn(f64) -> Result<f64, EvaporationError>,
    mass_transfer_coefficient_m_s: f64,
    duration_s: f64,
    controls: GasEvaporationSolve,
    select_mass: impl FnOnce(f64) -> Result<f64, GasEvaporationError>,
    cancelled: impl FnMut() -> bool,
) -> Result<PreparedGasLiquidSurface, GasEvaporationError> {
    prepare_surface_with_caloric(
        law,
        binding,
        liquid,
        gas,
        catalog,
        |h| {
            Ok(LiquidCaloricState {
                temperature_k: temperature_from_enthalpy(h)?,
                liquid_enthalpy_j_kg: h,
                liquid_mass_fraction: 1.0,
                liquid_density_kg_m3: None,
            })
        },
        mass_transfer_coefficient_m_s,
        duration_s,
        controls,
        select_mass,
        cancelled,
    )
}

/// Shared film, represented mass, source alignment and extensive storage owner.
/// Only constituent admission differs between pure and sharply melting bodies.
#[allow(clippy::too_many_arguments)]
fn prepare_surface_with_caloric<L: EvaporationLaw + ?Sized>(
    law: &L,
    binding: &GasLiquidBinding,
    liquid: LiquidSurfaceState,
    gas: &ClosedGasParcel,
    catalog: &ThermochemicalGasModel,
    caloric_at_enthalpy: impl Fn(f64) -> Result<LiquidCaloricState, GasEvaporationError>,
    mass_transfer_coefficient_m_s: f64,
    duration_s: f64,
    controls: GasEvaporationSolve,
    select_mass: impl FnOnce(f64) -> Result<f64, GasEvaporationError>,
    cancelled: impl FnMut() -> bool,
) -> Result<PreparedGasLiquidSurface, GasEvaporationError> {
    prepare_surface_with_boundary(
        law,
        binding,
        liquid,
        gas,
        catalog,
        caloric_at_enthalpy,
        mass_transfer_coefficient_m_s,
        duration_s,
        controls,
        select_mass,
        None,
        cancelled,
    )
}

fn requested_surface_mass(
    area_m2: f64,
    duration_s: f64,
    flux_kg_m2_s: f64,
) -> Result<f64, GasEvaporationError> {
    let exposure = area_m2 * duration_s;
    let mass = exposure * flux_kg_m2_s;
    if !nonnegative(exposure)
        || !mass.is_finite()
        || (duration_s > 0.0 && area_m2 > 0.0 && exposure == 0.0)
        || (exposure > 0.0 && flux_kg_m2_s != 0.0 && mass == 0.0)
    {
        return Err(GasEvaporationError::Invalid(
            "exposure or nonzero transferred mass is unrepresentable",
        ));
    }
    Ok(mass)
}

// Terminal intervals can be much shorter than the requested horizon. Preserve
// legacy arithmetic when representable, otherwise change only multiplication
// order so an intermediate exposure cannot hide a finite event transfer.
fn requested_event_mass(
    area_m2: f64,
    duration_s: f64,
    flux_kg_m2_s: f64,
) -> Result<f64, GasEvaporationError> {
    match requested_surface_mass(area_m2, duration_s, flux_kg_m2_s) {
        Ok(mass) => Ok(mass),
        Err(error) => {
            let rate = area_m2 * flux_kg_m2_s;
            let mass = rate * duration_s;
            if rate.is_finite() && mass.is_finite() && rate != 0.0 && mass != 0.0 {
                Ok(mass)
            } else {
                Err(error)
            }
        }
    }
}

/// The same storage/film owner, optionally ending at an original caloric
/// boundary. Event mass and time are solved analytically for the frozen rate;
/// every actual endpoint still passes the original mass and energy budgets.
#[allow(clippy::too_many_arguments)]
fn prepare_surface_with_boundary<L: EvaporationLaw + ?Sized>(
    law: &L,
    binding: &GasLiquidBinding,
    liquid: LiquidSurfaceState,
    gas: &ClosedGasParcel,
    catalog: &ThermochemicalGasModel,
    caloric_at_enthalpy: impl Fn(f64) -> Result<LiquidCaloricState, GasEvaporationError>,
    mass_transfer_coefficient_m_s: f64,
    mut duration_s: f64,
    controls: GasEvaporationSolve,
    select_mass: impl FnOnce(f64) -> Result<f64, GasEvaporationError>,
    lower_enthalpy_boundary_j_kg: Option<f64>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<PreparedGasLiquidSurface, GasEvaporationError> {
    use GasEvaporationError as Error;
    poll(&mut cancelled)?;
    validate_controls(controls, duration_s, mass_transfer_coefficient_m_s)?;
    if !positive(liquid.mass_kg)
        || !nonnegative(liquid.area_m2)
        || !liquid.specific_enthalpy_j_kg.is_finite()
        || !binding.liquid_enthalpy_offset_j_kg.is_finite()
    {
        return Err(Error::Invalid(
            "finite liquid/film data and positive bounded solve controls required",
        ));
    }
    let initial_caloric = caloric_at_enthalpy(liquid.specific_enthalpy_j_kg)?;
    if !positive(initial_caloric.liquid_mass_fraction) {
        return Err(Error::Invalid(
            "a liquid-interface interval requires an initial liquid seed",
        ));
    }
    let surface_t = initial_caloric.temperature_k;
    let gas_t = gas.state().state().temperature;
    let partial_pressure = gas.species_partial_pressure_pa(&binding.species)?;
    let film = GasFilm {
        total_pressure_pa: gas.state().state().pressure,
        vapor_partial_pressure_pa: partial_pressure,
        temperature_k: gas_t,
        mass_transfer_coefficient_m_s,
    };
    let flux = surface_flux(law, surface_t, film)?;
    let source = admit_liquid_source(
        law,
        binding,
        catalog,
        surface_t,
        initial_caloric.liquid_enthalpy_j_kg,
        controls,
    )?;
    let phase = source.phase;
    initial_caloric.admit_phase(phase, false)?;
    let molecular_mass = source.molecular_mass;
    let alignment = source.alignment;
    // Use original source increments so a large formation datum cannot erase
    // carried sensible heat. Legacy paths evaluate this after mass selection,
    // exactly as before; an event also needs it to locate its stopping time.
    let carried_energy = |dm: f64| -> Result<(f64, f64), Error> {
        let vapor_h_difference = if dm == 0.0 {
            0.0
        } else {
            catalog.species_specific_enthalpy_change_j_kg(&binding.species, gas_t, surface_t)?
        };
        let gap = phase.latent_heat_j_kg
            + alignment
            + (initial_caloric.liquid_enthalpy_j_kg - liquid.specific_enthalpy_j_kg)
            - if dm < 0.0 { vapor_h_difference } else { 0.0 };
        Ok((vapor_h_difference, gap))
    };
    let mut cached_energy = None;
    let mut terminal_enthalpy_j_kg = None;
    let mut terminal_mass_kg = None;
    let mut later_boundary_mass_kg = None;
    if let Some(boundary_h) = lower_enthalpy_boundary_j_kg {
        let gap_to_boundary = liquid.specific_enthalpy_j_kg - boundary_h;
        if !boundary_h.is_finite() || !positive(gap_to_boundary) {
            return Err(Error::Invalid(
                "terminal enthalpy must be an original boundary below the active state",
            ));
        }
        if duration_s > 0.0 && liquid.area_m2 > 0.0 && flux.mass_flux_kg_m2_s != 0.0 {
            // Only direction enters the stream calorics. Locate an early event
            // before multiplying area by the possibly enormous full horizon.
            let energy = carried_energy(flux.mass_flux_kg_m2_s)?;
            cached_energy = Some(energy);
            // m1*(h_boundary-h0) = -dm*g, m1=m0-dm. This signed root
            // also covers condensation whose upstream vapor cools the body.
            let denominator = gap_to_boundary + energy.1;
            if !denominator.is_finite() {
                return Err(Error::Invalid(
                    "terminal enthalpy balance is unrepresentable",
                ));
            }
            if denominator != 0.0 {
                let boundary_dm = liquid.mass_kg * (gap_to_boundary / denominator);
                if boundary_dm.is_finite()
                    && boundary_dm != 0.0
                    && boundary_dm.is_sign_negative() == flux.mass_flux_kg_m2_s.is_sign_negative()
                {
                    let rate = liquid.area_m2 * flux.mass_flux_kg_m2_s;
                    let event_time = if rate.is_finite() && rate != 0.0 {
                        boundary_dm / rate
                    } else {
                        (boundary_dm / flux.mass_flux_kg_m2_s) / liquid.area_m2
                    };
                    if event_time == 0.0 {
                        return Err(Error::Invalid("terminal phase duration is unrepresentable"));
                    }
                    if positive(event_time) {
                        if event_time <= duration_s {
                            duration_s = event_time;
                            terminal_enthalpy_j_kg = Some(boundary_h);
                            terminal_mass_kg = Some(boundary_dm);
                        } else {
                            later_boundary_mass_kg = Some(boundary_dm);
                        }
                    }
                }
            }
        }
    }
    let requested_dm = if terminal_enthalpy_j_kg.is_some() {
        requested_event_mass(liquid.area_m2, duration_s, flux.mass_flux_kg_m2_s)?
    } else {
        requested_surface_mass(liquid.area_m2, duration_s, flux.mass_flux_kg_m2_s)?
    };
    // A root rounding just beyond the requested endpoint may use that endpoint
    // only within the ORIGINAL absolute mass budget. Keep the physical-rate
    // request in the receipt, so this small selection is never hidden.
    if let Some(boundary_dm) = later_boundary_mass_kg {
        if requested_dm != 0.0
            && boundary_dm.abs() - requested_dm.abs() <= controls.gas.mass_tolerance_kg
        {
            terminal_enthalpy_j_kg = lower_enthalpy_boundary_j_kg;
            terminal_mass_kg = Some(boundary_dm);
        }
    }
    let dm = select_mass(terminal_mass_kg.unwrap_or(requested_dm))?;
    if !dm.is_finite()
        || (requested_dm == 0.0 && dm != 0.0)
        || (requested_dm != 0.0
            && (dm == 0.0 || dm.is_sign_negative() != requested_dm.is_sign_negative()))
        || (dm - requested_dm).abs() > controls.gas.mass_tolerance_kg
    {
        return Err(Error::Invalid(
            "native phase mass selection changes or loses the physical transfer",
        ));
    }
    let old_vapor_mass = gas.species_mass_kg(&binding.species)?;
    let donor_mass = if dm < 0.0 {
        old_vapor_mass
    } else {
        liquid.mass_kg * initial_caloric.liquid_mass_fraction
    };
    let withdrawal = dm.abs().max(requested_dm.abs());
    if dm != 0.0
        && (donor_mass <= 0.0 || withdrawal / donor_mass > controls.maximum_inventory_fraction)
    {
        let duration =
            duration_s * ((controls.maximum_inventory_fraction * donor_mass) / withdrawal);
        return Err(Error::StepSizeLimit {
            maximum_duration_s: duration.next_down().max(0.0),
            reason: "initial liquid or vapor inventory withdrawal limit",
        });
    }
    let next_mass = liquid.mass_kg - dm;
    let liquid_mass_residual = (next_mass - liquid.mass_kg) + dm;
    if !positive(next_mass)
        || (dm != 0.0 && next_mass == liquid.mass_kg)
        || !liquid_mass_residual.is_finite()
        || liquid_mass_residual.abs() > controls.gas.mass_tolerance_kg
    {
        return Err(Error::Invalid("liquid inventory change is unrepresentable"));
    }
    let (vapor_h_difference, carried_gap) = match cached_energy {
        Some(energy) => energy,
        None => carried_energy(dm)?,
    };
    let liquid_thermal_target = -dm * carried_gap;
    let delta_h = liquid_thermal_target / next_mass;
    let computed_h = liquid.specific_enthalpy_j_kg + delta_h;
    // A terminal event uses the exact ORIGINAL chart knot. Its represented
    // extensive defect is measured below and must fit the same energy budget.
    let next_h = terminal_enthalpy_j_kg.unwrap_or(computed_h);
    if !liquid_thermal_target.is_finite()
        || !delta_h.is_finite()
        || !computed_h.is_finite()
        || !next_h.is_finite()
        || (liquid_thermal_target != 0.0 && delta_h == 0.0)
        || (delta_h != 0.0 && next_h == liquid.specific_enthalpy_j_kg)
    {
        return Err(Error::Invalid(
            "liquid caloric increment is unrepresentable",
        ));
    }
    let final_caloric = caloric_at_enthalpy(next_h)?;
    let final_surface_t = final_caloric.temperature_k;
    let final_phase = properties(law, final_surface_t)?;
    final_caloric.admit_phase(final_phase, terminal_enthalpy_j_kg.is_some())?;
    compatibility(
        catalog.species_specific_enthalpy_j_kg(&binding.species, final_surface_t)?,
        final_caloric.liquid_enthalpy_j_kg,
        binding.liquid_enthalpy_offset_j_kg,
        final_phase.latent_heat_j_kg,
        final_surface_t,
        controls.latent_compatibility_tolerance_j_kg,
    )?;
    if (final_phase.molar_mass_kg_mol / molecular_mass - 1.0).abs() > 64.0 * f64::EPSILON {
        return Err(Error::Invalid(
            "volatile molar mass must remain the same original species",
        ));
    }
    if (final_surface_t - surface_t).abs() > controls.maximum_temperature_increment_k {
        return Err(smaller_step(duration_s, "surface temperature departure"));
    }
    let liquid_thermal_change = next_mass * (next_h - liquid.specific_enthalpy_j_kg);
    let liquid_residual = liquid_thermal_change - liquid_thermal_target;
    if terminal_enthalpy_j_kg.is_some()
        && (!liquid_residual.is_finite() || liquid_residual.abs() > controls.gas.energy_tolerance_j)
    {
        return Err(Error::EnergyBalance {
            residual_j: liquid_residual,
            tolerance_j: controls.gas.energy_tolerance_j,
        });
    }
    let relative_energy = if dm > 0.0 {
        dm * vapor_h_difference
    } else {
        0.0
    };
    let liquid_enthalpy_change = liquid_thermal_change
        - dm * (liquid.specific_enthalpy_j_kg + binding.liquid_enthalpy_offset_j_kg);
    let recession = if liquid.area_m2 == 0.0 {
        0.0
    } else {
        dm / final_phase.liquid_density_kg_m3 / liquid.area_m2
    };
    let latent_energy = dm * phase.latent_heat_j_kg;
    if ![
        liquid_residual,
        liquid_enthalpy_change,
        recession,
        latent_energy,
        relative_energy,
    ]
    .into_iter()
    .all(f64::is_finite)
    {
        return Err(Error::Invalid(
            "prepared liquid/gas accounts are unrepresentable",
        ));
    }
    Ok(PreparedGasLiquidSurface {
        original: liquid,
        duration_s,
        terminal_enthalpy_j_kg,
        liquid: LiquidSurfaceState {
            mass_kg: next_mass,
            specific_enthalpy_j_kg: next_h,
            area_m2: liquid.area_m2,
        },
        requested_dm,
        dm,
        surface_temperature_k: [surface_t, final_surface_t],
        gas_temperature_k: gas_t,
        vapor_partial_pressure_pa: partial_pressure,
        old_vapor_mass_kg: old_vapor_mass,
        relative_energy_into_gas_j: relative_energy,
        liquid_energy_residual_j: liquid_residual,
        liquid_mass_residual_kg: liquid_mass_residual,
        liquid_enthalpy_change_j: liquid_enthalpy_change,
        latent_energy_j: latent_energy,
        recession_m: recession,
    })
}

/// Every surface checks the same accepted gas endpoint; local preparation is
/// insufficient to certify a joint finite-atmosphere step.
#[allow(clippy::too_many_arguments)]
fn check_surface_endpoint<L: EvaporationLaw + ?Sized>(
    prepared: &PreparedGasLiquidSurface,
    law: &L,
    binding: &GasLiquidBinding,
    gas: &ClosedGasParcel,
    mass_transfer_coefficient_m_s: f64,
    duration_s: f64,
    controls: GasEvaporationSolve,
) -> Result<f64, GasEvaporationError> {
    check_interface_endpoint(
        law,
        binding,
        prepared.surface_temperature_k[1],
        prepared.gas_temperature_k,
        prepared.dm,
        gas,
        mass_transfer_coefficient_m_s,
        duration_s,
        controls,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_interface_endpoint<L: EvaporationLaw + ?Sized>(
    law: &L,
    binding: &GasLiquidBinding,
    surface_temperature_k: f64,
    initial_gas_temperature_k: f64,
    transferred_mass_kg: f64,
    gas: &ClosedGasParcel,
    mass_transfer_coefficient_m_s: f64,
    duration_s: f64,
    controls: GasEvaporationSolve,
) -> Result<f64, GasEvaporationError> {
    let final_gas_t = gas.state().state().temperature;
    let final_pressure = gas.species_partial_pressure_pa(&binding.species)?;
    if (final_gas_t - initial_gas_temperature_k).abs() > controls.maximum_temperature_increment_k {
        return Err(smaller_step(duration_s, "gas temperature departure"));
    }
    let final_flux = surface_flux(
        law,
        surface_temperature_k,
        GasFilm {
            total_pressure_pa: gas.state().state().pressure,
            vapor_partial_pressure_pa: final_pressure,
            temperature_k: final_gas_t,
            mass_transfer_coefficient_m_s,
        },
    )?;
    if (transferred_mass_kg > 0.0 && final_flux.mass_flux_kg_m2_s < 0.0)
        || (transferred_mass_kg < 0.0 && final_flux.mass_flux_kg_m2_s > 0.0)
    {
        return Err(smaller_step(
            duration_s,
            "finite-atmosphere equilibrium overshoot",
        ));
    }
    Ok(final_pressure)
}

/// The same original film and caloric solve with a represented mass selector.
///
/// Native volume/mass owners may select the nearest increment they can store.
/// The callback receives signed liquid-to-gas mass [kg] and runs BEFORE either
/// caloric update. It cannot reverse a transfer, swallow a nonzero transfer,
/// create one from zero or change it beyond the original absolute mass budget.
/// Inventory, temperature and equilibrium limits apply to the selected amount.
/// This does not permit clipping a physically inadmissible step to inventory.
#[allow(clippy::too_many_arguments)]
pub fn advance_surface_with_gas_mass_selection<'catalog, L: EvaporationLaw + ?Sized>(
    law: &L,
    binding: &GasLiquidBinding,
    liquid: LiquidSurfaceState,
    gas: &ClosedGasParcel,
    catalog: &'catalog ThermochemicalGasModel,
    temperature_from_enthalpy: impl Fn(f64) -> Result<f64, EvaporationError>,
    mass_transfer_coefficient_m_s: f64,
    duration_s: f64,
    controls: GasEvaporationSolve,
    select_mass: impl FnOnce(f64) -> Result<f64, GasEvaporationError>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<GasEvaporationCandidate<'catalog>, GasEvaporationError> {
    let prepared = prepare_surface(
        law,
        binding,
        liquid,
        gas,
        catalog,
        temperature_from_enthalpy,
        mass_transfer_coefficient_m_s,
        duration_s,
        controls,
        select_mass,
        &mut cancelled,
    )?;
    finish_surface(
        prepared,
        law,
        binding,
        gas,
        catalog,
        mass_transfer_coefficient_m_s,
        duration_s,
        controls,
        cancelled,
    )
}

/// Publish the original gas reconstruction and the same prepared bulk endpoint
/// together. Phase-aware callers share all finite-gas and conservation checks.
#[allow(clippy::too_many_arguments)]
fn finish_surface<'catalog, L: EvaporationLaw + ?Sized>(
    prepared: PreparedGasLiquidSurface,
    law: &L,
    binding: &GasLiquidBinding,
    gas: &ClosedGasParcel,
    catalog: &'catalog ThermochemicalGasModel,
    mass_transfer_coefficient_m_s: f64,
    duration_s: f64,
    controls: GasEvaporationSolve,
    mut cancelled: impl FnMut() -> bool,
) -> Result<GasEvaporationCandidate<'catalog>, GasEvaporationError> {
    poll(&mut cancelled)?;
    let endpoint = gas.exchange_species_boundary_relative(
        catalog,
        &[SpeciesBoundaryRelativeTransfer {
            species: binding.species.clone(),
            mass_into_gas_kg: prepared.dm,
            relative_energy_into_gas_j: prepared.relative_energy_into_gas_j,
        }],
        controls.gas,
        &mut cancelled,
    )?;
    let final_pressure = check_surface_endpoint(
        &prepared,
        law,
        binding,
        endpoint.gas(),
        mass_transfer_coefficient_m_s,
        duration_s,
        controls,
    )?;
    let residual = prepared.liquid_energy_residual_j + endpoint.step().energy_residual_j;
    let mass_residual = (prepared.liquid.mass_kg - prepared.original.mass_kg)
        + (endpoint.gas().species_mass_kg(&binding.species)? - prepared.old_vapor_mass_kg);
    if !residual.is_finite()
        || !mass_residual.is_finite()
        || mass_residual.abs() > controls.gas.mass_tolerance_kg
    {
        return Err(GasEvaporationError::Invalid(
            "accepted liquid/gas accounts are unrepresentable or fail mass balance",
        ));
    }
    if residual.abs() > controls.gas.energy_tolerance_j {
        return Err(GasEvaporationError::EnergyBalance {
            residual_j: residual,
            tolerance_j: controls.gas.energy_tolerance_j,
        });
    }
    poll(&mut cancelled)?;
    let step = GasEvaporationStep {
        duration_s,
        requested_transferred_mass_kg: prepared.requested_dm,
        transferred_mass_kg: prepared.dm,
        surface_temperature_k: prepared.surface_temperature_k,
        gas_temperature_k: [
            prepared.gas_temperature_k,
            endpoint.gas().state().state().temperature,
        ],
        vapor_partial_pressure_pa: [prepared.vapor_partial_pressure_pa, final_pressure],
        latent_energy_j: prepared.latent_energy_j,
        energy_into_gas_j: endpoint.step().energy_into_gas_j,
        liquid_enthalpy_change_j: prepared.liquid_enthalpy_change_j,
        gas_internal_energy_change_j: endpoint.step().stored_energy_change_j,
        energy_residual_j: residual,
        mass_residual_kg: mass_residual,
        recession_m: prepared.recession_m,
    };
    Ok(GasEvaporationCandidate {
        liquid: prepared.liquid,
        gas: endpoint,
        step,
    })
}

#[cfg(test)]
mod tests;
