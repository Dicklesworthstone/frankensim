//! Frozen-composition material closure of the existing NSF solver.
//!
//! Cell/face states use the original named-mixture or NASA9 and transport
//! laws at actual conditions. The named near-ambient model has constant source
//! heat capacities; NASA9 retains its original variable-cv caloric inversion.

use super::{MAX_VERIFIED_LATTICE_VISCOSITY, NsfError, NsfLaw, NsfSpec};
use fs_matdb::QueryPoint;
use fs_material::gas::{GasSpec, GasState};
use fs_material::gas_species::{GasSpecies, resolve_gas_mixture};
use fs_material::thermochemical_gas::energy::GasEnergySolve;
use fs_material::thermochemical_gas::energy::increment::GasCaloricBranch;
use fs_material::thermochemical_gas::numerical::ThermochemicalGasNumerics;
use fs_material::thermochemical_gas::{ResolvedThermochemicalGasState, ThermochemicalGasModel};
use fs_qty::{Pressure, Temperature};
use fs_qty::semantic::Composition;

mod conductivity;
pub use conductivity::NsfSourceConductivityControl;
mod state_cache;
use state_cache::GasStateCache;

/// Original named species and composition of a frozen near-ambient mixture.
///
/// EOS, viscosity and conductivity use `resolve_gas_mixture` at every actual
/// cell/face T/p. Its heat capacities are explicitly frozen at 298.15 K, so
/// the conserved sensible energy is `(cp - R) T`, with cp and R from that
/// same source. No effective single-species GasSpec is fitted or substituted.
/// The original [273.15, 323.15] K / [10000, 200000] Pa domain and liquid-water
/// saturation refusal remain active. No species transport or phase change is
/// implied; the supplied bulk/shear ratio remains an independent input.
#[derive(Clone, Debug)]
pub struct NamedMixtureNsfGas {
    species: Vec<GasSpecies>,
    composition: Composition,
    reference: GasState,
}

impl NamedMixtureNsfGas {
    /// Retain the declared species order and mass/mole composition basis.
    /// The reference T/p must also be used by the receiving NSF specification.
    ///
    /// # Errors
    /// Any composition, material-domain or water-phase refusal of the original
    /// named-mixture owner. No coefficients or fractions are repaired here.
    pub fn new(
        species: Vec<GasSpecies>,
        composition: Composition,
        temperature_k: f64,
        pressure_pa: f64,
    ) -> Result<Self, NsfError> {
        let reference = resolve_gas_mixture(&species, &composition, temperature_k, pressure_pa)
            .map_err(gas_error)?;
        Ok(Self { species, composition, reference })
    }

    /// Canonical named species in the caller's declared order.
    #[must_use]
    pub fn species(&self) -> &[GasSpecies] {
        &self.species
    }

    /// Original composition, including its declared mass/mole basis.
    #[must_use]
    pub const fn composition(&self) -> &Composition {
        &self.composition
    }

    /// Source-evaluated reference, suitable for the coupled duct and reservoir.
    #[must_use]
    pub const fn reference_state(&self) -> &GasState {
        &self.reference
    }

    /// Evaluate the retained original named-mixture law at actual T/p.
    ///
    /// # Errors
    /// Original domain, composition or water-saturation refusals.
    pub fn at(&self, temperature_k: f64, pressure_pa: f64) -> Result<GasState, NsfError> {
        resolve_gas_mixture(&self.species, &self.composition, temperature_k, pressure_pa)
            .map_err(gas_error)
    }

    fn cell(
        &self,
        law: &NsfLaw,
        density_lattice: f64,
        theta: f64,
    ) -> Result<NsfCellMaterial, NsfError> {
        let state = self.at(
            law.kelvin_of_theta(theta),
            law.pressure_pa(density_lattice, theta),
        )?;
        let mu_lattice = state.dynamic_viscosity * law.transport_scale();
        let nu = mu_lattice / density_lattice;
        if !nu.is_finite() || nu <= 0.0 || nu > MAX_VERIFIED_LATTICE_VISCOSITY {
            return Err(NsfError::Viscosity {
                observed: nu,
                maximum: MAX_VERIFIED_LATTICE_VISCOSITY,
            });
        }
        let cv = state.specific_heat_cp - state.specific_gas_constant;
        let sensible_energy_lattice = cv * state.temperature / law.specific_energy_unit_j_kg();
        if !sensible_energy_lattice.is_finite() {
            return Err(NsfError::Input("unrepresentable sensible mixture energy"));
        }
        Ok(NsfCellMaterial { state, mu_lattice, sensible_energy_lattice, bulk: None })
    }

    pub(super) fn reconstruct(
        &self,
        law: &NsfLaw,
        density_lattice: f64,
        sensible_energy_lattice: f64,
    ) -> Result<(f64, NsfCellMaterial), NsfError> {
        // This analytic inversion is the named source's constant-cv law,
        // not a reference-cv approximation to the separate NASA9 model.
        let cv = self.reference.specific_heat_cp - self.reference.specific_gas_constant;
        let temperature = sensible_energy_lattice * law.specific_energy_unit_j_kg() / cv;
        let theta = law.theta_of_kelvin(temperature);
        let material = self.cell(law, density_lattice, theta)?;
        Ok((theta, material))
    }
}

/// Original source laws and typed conditions of one frozen-composition gas.
///
/// Temperature and pressure evolve; all other query axes and species fractions
/// stay fixed. This does not provide chemistry, species transport or phase change.
#[derive(Clone, Debug)]
pub struct ThermochemicalNsfGas {
    model: ThermochemicalGasNumerics,
    context: QueryPoint,
    energy_solve: GasEnergySolve,
    reference: GasState,
    energy_reference_j_kg: f64,
    sensible_reference_j_kg: f64,
    source_conductivity: Option<NsfSourceConductivityControl>,
    state_cache: GasStateCache,
}

impl ThermochemicalNsfGas {
    /// Bind the source owner and its bounded existing energy inversion.
    ///
    /// The conserved chart is u_s(T) = cv(T_ref) T_ref + integral Cv dT from
    /// T_ref to T, using the original NASA9 increment owner. This equals
    /// u_NASA9(T) - u_offset, where u_offset = u_NASA9(T_ref) - cv(T_ref) T_ref,
    /// without subtracting large absolute formation energies during evolution.
    /// Its value at the reference state equals the legacy cv*T energy.
    /// Negative NASA9 absolute energies are admitted and remain in source states.
    /// The complete inversion bracket must have source-supported positive Cv.
    /// Raw NASA9 data must stay within one region per species; crossing a region
    /// boundary requires the source owner's explicit `with_caloric_continuity`
    /// policy. Construction checks this before a grid can reach its first step.
    ///
    /// # Errors
    /// Original material support/quantity failures, invalid inversion controls,
    /// or refusal of the source's continuous caloric branch over the whole bracket.
    pub fn new(
        model: ThermochemicalGasModel,
        context: QueryPoint,
        energy_solve: GasEnergySolve,
    ) -> Result<Self, NsfError> {
        model.prepare_caloric_branch(energy_solve, || false).map_err(gas_error)?;
        let (model, resolved) = ThermochemicalGasNumerics::new(model, &context).map_err(gas_error)?;
        let reference = *resolved.state();
        let cv = reference.specific_heat_cp - reference.specific_gas_constant;
        let sensible_reference_j_kg = cv * reference.temperature;
        let energy_reference_j_kg =
            resolved.specific_internal_energy_j_kg() - sensible_reference_j_kg;
        if !energy_reference_j_kg.is_finite() || !sensible_reference_j_kg.is_finite() {
            return Err(NsfError::Input("unrepresentable gas energy reference"));
        }
        Ok(Self {
            model,
            context,
            energy_solve,
            reference,
            energy_reference_j_kg,
            sensible_reference_j_kg,
            source_conductivity: None,
            state_cache: GasStateCache::default(),
        })
    }

    /// Use the original WMS conductivity integral on every molecular face.
    ///
    /// Preparation uses each face's actual pressure and the complete temperature
    /// interval needed by its stencil or boundary root. Unsupported interior
    /// source segments and exhausted per-face work refuse transactionally.
    /// The original native step still owns its cancellation checkpoints; each
    /// face's added work is bounded by these controls and the source knot cap.
    /// This does not change the internal-energy chart or enable composition change.
    pub fn with_source_conductivity(
        mut self,
        control: NsfSourceConductivityControl,
    ) -> Result<Self, NsfError> {
        control.validate()?;
        self.source_conductivity = Some(control);
        Ok(self)
    }

    /// Selected source-integral controls; `None` retains midpoint conductivity.
    #[must_use]
    pub const fn source_conductivity(&self) -> Option<NsfSourceConductivityControl> {
        self.source_conductivity
    }

    /// Original NASA9 mixture and source-selected transport materials.
    #[must_use]
    pub const fn model(&self) -> &ThermochemicalGasModel {
        self.model.model()
    }

    /// Reference typed conditions; extra material coordinates remain fixed.
    #[must_use]
    pub const fn context(&self) -> &QueryPoint {
        &self.context
    }

    /// Explicit work, residual and temperature bounds of caloric inversion.
    #[must_use]
    pub const fn energy_solve(&self) -> GasEnergySolve {
        self.energy_solve
    }

    /// Fixed value subtracted from NASA9 specific internal energy [J/kg].
    ///
    /// Grid energies and manufactured energy sources use this sensible chart.
    /// A source carrying mass must also subtract this value times its mass
    /// supply when converting an absolute NASA9 energy supply to this chart.
    #[must_use]
    pub const fn energy_reference_j_kg(&self) -> f64 {
        self.energy_reference_j_kg
    }

    fn at(
        &self,
        temperature_k: f64,
        pressure_pa: f64,
    ) -> Result<ResolvedThermochemicalGasState, NsfError> {
        self.model().evaluate(&self.point(temperature_k, pressure_pa)?).map_err(gas_error)
    }

    fn point(&self, temperature_k: f64, pressure_pa: f64) -> Result<QueryPoint, NsfError> {
        self.context
            .clone()
            .with("temperature", temperature_k)
            .and_then(|p| p.with("pressure", pressure_pa))
            .map_err(gas_error)
    }

    fn gas_state(&self, temperature_k: f64, pressure_pa: f64) -> Result<GasState, NsfError> {
        self.state_cache.resolve(temperature_k, pressure_pa, || {
            if let Some(result) = self.model.evaluate_on_reference_axes(
                Temperature::new(temperature_k), Pressure::new(pressure_pa),
            ) {
                return result.map_err(gas_error);
            }
            self.model.evaluate(&self.point(temperature_k, pressure_pa)?).map_err(gas_error)
        })
    }

    fn cell(
        &self,
        law: &NsfLaw,
        density_lattice: f64,
        state: GasState,
    ) -> Result<NsfCellMaterial, NsfError> {
        let mu_lattice = state.dynamic_viscosity * law.transport_scale();
        // The relaxation rate depends on local kinematic viscosity, including
        // pressure/density changes, not only on the reference transport table.
        let nu = mu_lattice / density_lattice;
        if !nu.is_finite() || nu > MAX_VERIFIED_LATTICE_VISCOSITY {
            return Err(NsfError::Viscosity {
                observed: nu,
                maximum: MAX_VERIFIED_LATTICE_VISCOSITY,
            });
        }
        // Cancel the formation reference in the original caloric law BEFORE
        // floating-point evaluation. Subtracting absolute u values here would
        // let an arbitrary energy zero quantize thermal/acoustic perturbations.
        let change = self.model().thermodynamics().specific_internal_energy_change(
            Temperature::new(self.reference.temperature),
            Temperature::new(state.temperature),
        ).map_err(gas_error)?.value();
        let unit = law.specific_energy_unit_j_kg();
        let sensible_energy_lattice = self.sensible_reference_j_kg / unit + change / unit;
        if !sensible_energy_lattice.is_finite() {
            return Err(NsfError::Input("unrepresentable sensible gas energy"));
        }
        Ok(NsfCellMaterial {
            state,
            mu_lattice,
            sensible_energy_lattice,
            bulk: None,
        })
    }

    pub(super) fn reconstruct(
        &self,
        branch: &GasCaloricBranch<'_>,
        law: &NsfLaw,
        density_lattice: f64,
        sensible_energy_lattice: f64,
    ) -> Result<(f64, NsfCellMaterial), NsfError> {
        let unit = law.specific_energy_unit_j_kg();
        // Invert the SAME reference-plus-increment chart used by cell/face
        // energies. Taking the difference in lattice units preserves an exact
        // zero increment at the reference instead of a multiply/divide residue.
        let change = (sensible_energy_lattice - self.sensible_reference_j_kg / unit) * unit;
        let solved = branch
            .reconstruct_density_internal_energy_increment(
                &self.context,
                density_lattice * law.rho_ref_kg_m3,
                change,
                || false,
            )
            .map_err(gas_error)?;
        let material = self.cell(law, density_lattice, *solved.state().state())?;
        Ok((law.theta_of_kelvin(material.state.temperature), material))
    }

    // One borrow per native timestep shares source-interval admission across
    // every fluid cell and corrector. No per-cell source cloning or separate
    // caloric solver is introduced; all endpoint transport queries remain live.
    pub(super) fn prepare_caloric_branch(&self) -> Result<GasCaloricBranch<'_>, NsfError> {
        self.model().prepare_caloric_branch(self.energy_solve, || false).map_err(gas_error)
    }
}

/// Gas law accepted by the same NSF grid, without another solver type.
#[derive(Clone, Debug)]
pub enum NsfGasMedium {
    /// Existing constant-cv GasSpec path, with its original arithmetic.
    CaloricallyPerfect(GasSpec),
    /// Original frozen named mixture, with per-state domain/phase admission.
    NamedMixture(NamedMixtureNsfGas),
    /// Source-owned NASA9 caloric properties and local transport.
    Thermochemical(ThermochemicalNsfGas),
}

impl From<GasSpec> for NsfGasMedium {
    fn from(value: GasSpec) -> Self {
        Self::CaloricallyPerfect(value)
    }
}
impl From<ThermochemicalNsfGas> for NsfGasMedium {
    fn from(value: ThermochemicalNsfGas) -> Self {
        Self::Thermochemical(value)
    }
}
impl From<NamedMixtureNsfGas> for NsfGasMedium {
    fn from(value: NamedMixtureNsfGas) -> Self {
        Self::NamedMixture(value)
    }
}

/// Small numerical cache; the original source cards stay in the medium owner.
#[derive(Clone, Copy, Debug)]
pub(super) struct NsfCellMaterial {
    pub(super) state: GasState,
    pub(super) mu_lattice: f64,
    pub(super) sensible_energy_lattice: f64,
    pub(super) bulk: Option<super::bulk::BulkTransport>,
}

fn gas_error(error: impl core::fmt::Display) -> NsfError {
    NsfError::Gas(error.to_string())
}

impl NsfGasMedium {
    pub(super) fn reference(&self, spec: &NsfSpec<Self, String>) -> Result<GasState, NsfError> {
        if let Self::NamedMixture(source) = self {
            if source.reference.temperature != spec.temperature_k
                || source.reference.pressure != spec.pressure_pa
            {
                return Err(NsfError::Input(
                    "named mixture reference T/p must match the NSF reference",
                ));
            }
        }
        if let Self::Thermochemical(source) = self {
            let controls = source.energy_solve;
            if source.reference.temperature != spec.temperature_k
                || source.reference.pressure != spec.pressure_pa
                || controls.minimum_temperature_k != spec.temperature_window_k[0]
                || controls.maximum_temperature_k != spec.temperature_window_k[1]
                || spec.temperature_k < spec.temperature_window_k[0]
                || spec.temperature_k > spec.temperature_window_k[1]
            {
                return Err(NsfError::Input(
                    "source reference T/p and energy bracket must match the NSF reference and run window",
                ));
            }
        }
        self.at(spec.temperature_k, spec.pressure_pa)
    }

    pub(super) fn at(&self, temperature_k: f64, pressure_pa: f64) -> Result<GasState, NsfError> {
        match self {
            Self::CaloricallyPerfect(gas) => {
                GasState::try_new(gas, temperature_k, pressure_pa).map_err(gas_error)
            }
            Self::NamedMixture(source) => source.at(temperature_k, pressure_pa),
            Self::Thermochemical(source) => source.gas_state(temperature_k, pressure_pa),
        }
    }

    pub(super) fn resolve(
        &self,
        law: &NsfLaw,
        density_lattice: f64,
        theta: f64,
    ) -> Result<Option<NsfCellMaterial>, NsfError> {
        match self {
            Self::CaloricallyPerfect(_) => {
                // A dilute cell has a larger relaxation time even though the
                // gas's dynamic viscosity is pressure-independent. The
                // reference-density table check cannot admit rarefied cells
                // or reservoir states on its own.
                let nu = law.mu_lattice(theta) / density_lattice;
                if !nu.is_finite() || nu <= 0.0 || nu > MAX_VERIFIED_LATTICE_VISCOSITY {
                    return Err(NsfError::Viscosity {
                        observed: nu,
                        maximum: MAX_VERIFIED_LATTICE_VISCOSITY,
                    });
                }
                Ok(None)
            }
            Self::NamedMixture(source) => source.cell(law, density_lattice, theta).map(Some),
            Self::Thermochemical(source) => {
                let temperature = law.kelvin_of_theta(theta);
                let pressure = law.pressure_pa(density_lattice, theta);
                let state = source.gas_state(temperature, pressure)?;
                source.cell(law, density_lattice, state).map(Some)
            }
        }
    }

    pub(super) fn source_state(
        &self,
        law: &NsfLaw,
        density_lattice: f64,
        theta: f64,
    ) -> Result<Option<ResolvedThermochemicalGasState>, NsfError> {
        match self {
            Self::CaloricallyPerfect(_) | Self::NamedMixture(_) => Ok(None),
            Self::Thermochemical(source) => {
                let temperature = law.kelvin_of_theta(theta);
                let pressure = law.pressure_pa(density_lattice, theta);
                source.at(temperature, pressure).map(Some)
            }
        }
    }

    pub(super) fn face_conductivity(
        &self,
        law: &NsfLaw,
        theta: f64,
        pressure_pa: f64,
    ) -> Result<f64, NsfError> {
        match self {
            Self::CaloricallyPerfect(_) => Ok(law.kappa_lattice(theta)),
            Self::NamedMixture(source) => {
                let state = source.at(law.kelvin_of_theta(theta), pressure_pa)?;
                Ok(state.thermal_conductivity * law.transport_scale() / law.gas_constant)
            }
            Self::Thermochemical(source) => {
                let state = source.gas_state(law.kelvin_of_theta(theta), pressure_pa)?;
                Ok(state.thermal_conductivity * law.transport_scale() / law.gas_constant)
            }
        }
    }
}

impl NsfLaw {
    pub(super) fn pressure_pa(&self, density_lattice: f64, theta: f64) -> f64 {
        density_lattice * self.rho_ref_kg_m3 * self.gas_constant * self.kelvin_of_theta(theta)
    }

    /// SI specific-energy unit [(m/s)^2 = J/kg] of the lattice chart.
    #[must_use]
    pub fn specific_energy_unit_j_kg(&self) -> f64 {
        (self.dx_m / self.dt_s).powi(2)
    }

    pub(super) fn transport_scale(&self) -> f64 {
        self.dt_s / (self.rho_ref_kg_m3 * self.dx_m * self.dx_m)
    }
}
