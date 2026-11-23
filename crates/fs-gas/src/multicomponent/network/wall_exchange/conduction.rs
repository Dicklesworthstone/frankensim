//! Source-qualified solid resistance on the original gas/wall heat transaction.

use super::{NetworkWallOperator, WallContact, WallExchangeError, WallThermal, poll};
use crate::multicomponent::wall_exchange::{MaterialWallCaloric, WallControl, WallHeatResponse};
use crate::multicomponent::{allocated, positive};
use fs_material::thermal::conduction::ReservoirLayerGeometry;
use fs_material::thermal::transport::PreparedThermalTransport;
use fs_qty::{Area, Length};
use std::sync::Arc;

mod phase;
pub use phase::PhaseWallConductionSource;
mod profile;
use profile::IntegratedWallProfile;

/// Fixed-geometry conduction between the gas-facing surface and the retained
/// wall temperature. The original material supplies directional k(T).
///
/// [`Self::new`] uses planar `length / area` resistance geometry. For a finite
/// uniform wall whose state represents its centre, supply the distance from
/// surface to centre, not the complete wall thickness. [`Self::from_geometry`]
/// admits exact cylindrical and spherical radial resistance, including either
/// exposed face and explicit area fractions. The existing contact conductance
/// represents ONLY the gas-side film. This adds their resistances in series;
/// it never adds a second wall mass, heat supply, or caloric law.
///
/// By default conductivity is sampled at the actual wall state at the beginning
/// of each source half and frozen for that half's conservative implicit exchange.
/// The final wall state must remain in the original source domain. This
/// is a first-order local constitutive approximation, not an exact nonlinear
/// through-wall profile. [`Self::with_integrated_profile`] opts into the exact
/// source-integrated quasi-steady material/film law. Refine the wall discretization
/// when transient internal temperature gradients matter.
/// [`WallConductionEvaluation::ImplicitEndpoint`] instead closes conductivity
/// on the proposed caloric wall state inside the same backward-Euler equation.
///
/// The temperature-source constructor admits temperature-coordinate contacts.
/// The phase-source constructor consumes the same enthalpy chart as the finite
/// caloric wall and evaluates source k(T(h),phi(h)), including latent plateaus.
/// Neither form invents a phase conductivity interpolation or extra heat store.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialWallConduction {
    source: ConductionSource,
    length: Length,
    area: Area,
    length_over_area: f64,
    geometry: Option<ReservoirLayerGeometry>,
    integrated_profile: Option<Arc<IntegratedWallProfile>>,
    evaluation: WallConductionEvaluation,
}

/// State at which the original material conductivity enters the heat equation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallConductionEvaluation {
    /// Sample at the start of each source half; retain its constitutive lag.
    InitialState,
    /// Resolve k(T(h),phi(h)) at every proposed endpoint using the original
    /// caloric source and scalar heat solve. Gas film and drag remain frozen.
    /// All trial states must lie in the selected conductivity source domain.
    /// Nonlinear conductivity does not imply uniqueness of the admitted root.
    ImplicitEndpoint,
}

#[derive(Clone, Debug, PartialEq)]
enum ConductionSource {
    Temperature(Arc<PreparedThermalTransport>),
    Phase(Arc<PhaseWallConductionSource>),
}

impl MaterialWallConduction {
    /// Retain the admitted original material, direction and all source receipts.
    /// Density and heat capacity stay available on the source but are not
    /// converted to additional storage by this resistance binding.
    pub fn new(
        source: Arc<PreparedThermalTransport>,
        length: Length,
        area: Area,
    ) -> Result<Self, WallExchangeError> {
        Self::with_source(ConductionSource::Temperature(source), length, area)
    }

    /// Retain the original temperature-dependent material with exact source-free
    /// resistance geometry. Cylindrical radii run from the contacted surface to
    /// the retained wall-temperature trace, with insulated ends; spherical
    /// geometry describes the analogous shell. Conductivity must apply along
    /// the represented radial normals; no directional averaging or lateral
    /// spreading is inferred. This resolves radial area variation, while
    /// conductivity still follows the selected time evaluation. It neither
    /// resolves transient radial diffusion nor adds wall storage.
    pub fn from_geometry(
        source: Arc<PreparedThermalTransport>,
        geometry: ReservoirLayerGeometry,
    ) -> Result<Self, WallExchangeError> {
        Self::with_source_geometry(ConductionSource::Temperature(source), geometry)
    }

    /// Use the original phase chart and pinned k(T,phi) source with this same
    /// resistance geometry. Bind the matching `MaterialWallCaloric::from_phase_curve`
    /// before attaching this layer to a network; a different chart refuses.
    pub fn from_phase_source(
        source: Arc<PhaseWallConductionSource>,
        length: Length,
        area: Area,
    ) -> Result<Self, WallExchangeError> {
        Self::with_source(ConductionSource::Phase(source), length, area)
    }

    /// Use the matching original phase chart with exact planar or radial
    /// resistance geometry. The phase caloric binding must be attached first,
    /// as for [`Self::from_phase_source`]; latent heat remains in its original h.
    pub fn from_phase_source_with_geometry(
        source: Arc<PhaseWallConductionSource>,
        geometry: ReservoirLayerGeometry,
    ) -> Result<Self, WallExchangeError> {
        Self::with_source_geometry(ConductionSource::Phase(source), geometry)
    }

    fn with_source(
        source: ConductionSource,
        length: Length,
        area: Area,
    ) -> Result<Self, WallExchangeError> {
        let length_over_area = length.value() / area.value();
        if !positive(length.value()) || !positive(area.value()) || !positive(length_over_area) {
            return Err(WallExchangeError::Invalid("wall conduction geometry"));
        }
        Ok(Self {
            source,
            length,
            area,
            length_over_area,
            geometry: None,
            integrated_profile: None,
            evaluation: WallConductionEvaluation::InitialState,
        })
    }

    fn with_source_geometry(
        source: ConductionSource,
        geometry: ReservoirLayerGeometry,
    ) -> Result<Self, WallExchangeError> {
        let area = geometry.surface_area_m2();
        let length_over_area = 1.0 / geometry.conductance_multiplier_m();
        let equivalent_length = area * length_over_area;
        if !positive(length_over_area) || !positive(equivalent_length) {
            return Err(WallExchangeError::Invalid("wall conduction geometry"));
        }
        Ok(Self {
            source,
            length: Length::new(equivalent_length),
            area: Area::new(area),
            length_over_area,
            geometry: Some(geometry),
            integrated_profile: None,
            evaluation: WallConductionEvaluation::InitialState,
        })
    }

    /// Select the constitutive time evaluation without changing material data,
    /// geometry, gas film, storage or energy ownership. Implicit evaluation
    /// requires an original material caloric binding when attached to a network.
    /// An integrated profile requires `ImplicitEndpoint`; selecting `InitialState`
    /// afterward refuses at binding instead of silently discarding the profile.
    pub fn with_evaluation(mut self, evaluation: WallConductionEvaluation) -> Self {
        self.evaluation = evaluation;
        self
    }

    /// Constitutive time evaluation used in the native heat equation.
    pub const fn evaluation(&self) -> WallConductionEvaluation {
        self.evaluation
    }

    /// Original prepared temperature-only source, when that form is selected.
    pub fn source(&self) -> Option<&PreparedThermalTransport> {
        match &self.source {
            ConductionSource::Temperature(source) => Some(source),
            ConductionSource::Phase(_) => None,
        }
    }
    /// Original chart, material, typed context and pinned phase conductivity.
    pub fn phase_source(&self) -> Option<&PhaseWallConductionSource> {
        match &self.source {
            ConductionSource::Phase(source) => Some(source),
            ConductionSource::Temperature(_) => None,
        }
    }
    /// Planar thickness, or equivalent planar length A_surface/C for a radial
    /// profile. The radial value is generally not the difference of the radii.
    pub const fn length(&self) -> Length {
        self.length
    }
    /// Actual exposed conduction area, counted once for this contact.
    pub const fn area(&self) -> Area {
        self.area
    }

    /// Explicitly admitted geometric multiplier and actual exposed face area.
    /// The original planar constructors retain their authored length and area
    /// directly and return None, preserving their full numerical input range.
    pub const fn geometry(&self) -> Option<ReservoirLayerGeometry> {
        self.geometry
    }

    pub(crate) fn conductance(
        &self,
        thermal: WallThermal,
        caloric: Option<&MaterialWallCaloric<'_>>,
    ) -> Result<(f64, f64), WallExchangeError> {
        if self.integrated_profile.is_some()
            && self.evaluation != WallConductionEvaluation::ImplicitEndpoint
        {
            return Err(WallExchangeError::Invalid(
                "integrated wall profile requires implicit endpoint evaluation",
            ));
        }
        let (conductivity, film) = match &self.source {
            ConductionSource::Temperature(source) => {
                let (temperature, film) = thermal_state(thermal)?;
                let sample = source
                    .at_temperature(temperature)
                    .map_err(WallExchangeError::Conduction)?;
                (sample.conductivity_w_m_k(), film)
            }
            ConductionSource::Phase(source) => {
                source.admit_caloric(caloric)?;
                // The original law checks its mass, h-domain and caloric state.
                caloric
                    .expect("phase source admitted its caloric binding")
                    .temperature_k(thermal)?;
                let WallThermal::Caloric {
                    specific_energy_j_kg,
                    conductance_w_per_k,
                    ..
                } = thermal
                else {
                    return Err(WallExchangeError::Invalid(
                        "phase conductivity requires the original enthalpy coordinate",
                    ));
                };
                let resolved = source.at_specific_enthalpy(specific_energy_j_kg)?;
                (resolved.properties()[0].value_si(), conductance_w_per_k)
            }
        };
        let conductance = conductivity / self.length_over_area;
        if !positive(conductance) {
            return Err(WallExchangeError::Invalid(
                "wall conduction is unrepresentable",
            ));
        }
        Ok((conductance, film))
    }
}

#[derive(Clone)]
pub(super) struct BoundWallConduction {
    layer: MaterialWallConduction,
    // Keep the authored film separate from the combined coefficient stored in
    // accepted contacts, so repeated steps cannot accumulate the same resistance.
    fixed_film_w_k: f64,
}

impl NetworkWallOperator<'_> {
    /// Bind original k(T) or k(T,phi) and geometry to branch/plenum contacts.
    ///
    /// The original contact's conductance becomes the gas-side film coefficient.
    /// A bound circular gas-transport model still refreshes that film from its
    /// actual gas composition, T and p. Other contacts retain the initial film;
    /// the resulting series conductance is never mistaken for a new film on the
    /// next half. `None` leaves the original contact path unchanged.
    ///
    /// Finite thermal storage remains exclusively in the original contact and
    /// optional material caloric binding. The gas/wall heat debit is performed
    /// exactly once by that same exchange owner. Bind before evolution; source,
    /// geometry and topology refusals publish no gas or wall state. Phase-aware
    /// layers require their identical original caloric chart to be bound first.
    /// An integrated profile at a prescribed-temperature reservoir needs no
    /// caloric binding: its heat belongs to the original external reservoir.
    pub fn with_material_conduction(
        mut self,
        branches: Vec<Vec<Option<MaterialWallConduction>>>,
        plenums: Vec<Option<MaterialWallConduction>>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, WallExchangeError> {
        poll(&mut cancelled)?;
        if self.last_report.is_some()
            || self.trial_active
            || self.conduction.is_some()
            || branches.len() != self.branches.len()
            || plenums.len() != self.plenum_volumes.len()
            || !branches
                .iter()
                .flatten()
                .chain(&plenums)
                .any(Option::is_some)
        {
            return Err(WallExchangeError::Invalid(
                "material wall conduction state or topology",
            ));
        }
        for (input, shape) in branches.iter().zip(&self.branches) {
            poll(&mut cancelled)?;
            if input.len() != shape.mesh.cell_count() {
                return Err(WallExchangeError::Invalid(
                    "material conduction branch cell count",
                ));
            }
        }
        let mut bindings = allocated(self.contacts.len(), None)?;
        for (index, layer) in branches.into_iter().flatten().chain(plenums).enumerate() {
            poll(&mut cancelled)?;
            if let Some(layer) = layer {
                let prescribed_profile = layer.has_integrated_profile()
                    && matches!(self.contacts[index].thermal, WallThermal::Reservoir { .. });
                if layer.evaluation == WallConductionEvaluation::ImplicitEndpoint
                    && self.caloric[index].is_none()
                    && !prescribed_profile
                {
                    return Err(WallExchangeError::Invalid(
                        "implicit wall conductivity requires original caloric storage",
                    ));
                }
                let (_, film) = layer
                    .conductance(self.contacts[index].thermal, self.caloric[index].as_ref())?;
                bindings[index] = Some(BoundWallConduction {
                    layer,
                    fixed_film_w_k: film,
                });
            }
        }
        poll(&mut cancelled)?;
        self.conduction = Some(bindings);
        Ok(self)
    }

    /// Original conduction source/geometry for a particular branch cell.
    pub fn branch_conduction(&self, branch: usize, cell: usize) -> Option<&MaterialWallConduction> {
        let shape = self.branches.get(branch)?;
        if cell >= shape.mesh.cell_count() {
            return None;
        }
        Some(
            &self
                .conduction
                .as_ref()?
                .get(shape.start + cell)?
                .as_ref()?
                .layer,
        )
    }

    /// Original conduction source/geometry for a compact plenum contact.
    pub fn plenum_conduction(&self, plenum: usize) -> Option<&MaterialWallConduction> {
        if plenum >= self.plenum_volumes.len() {
            return None;
        }
        Some(
            &self
                .conduction
                .as_ref()?
                .get(self.plenum_start + plenum)?
                .as_ref()?
                .layer,
        )
    }

    pub(super) fn film_contact(&self, index: usize, mut contact: WallContact) -> WallContact {
        if let Some(binding) = self.conduction.as_ref().and_then(|all| all[index].as_ref()) {
            set_conductance(&mut contact, binding.fixed_film_w_k);
        }
        contact
    }

    pub(super) fn conduction_contact(
        &self,
        index: usize,
        mut contact: WallContact,
    ) -> Result<WallContact, WallExchangeError> {
        if let Some(binding) = self.conduction.as_ref().and_then(|all| all[index].as_ref()) {
            if binding.layer.has_integrated_profile() {
                return Err(WallExchangeError::Invalid(
                    "integrated wall profile requires both endpoint temperatures",
                ));
            }
            let (solid, film) = binding
                .layer
                .conductance(contact.thermal, self.caloric[index].as_ref())?;
            // Stable harmonic combination without overflowing Gfilm * Gsolid
            // or taking the reciprocal of an exactly disabled gas film.
            let smaller = film.min(solid);
            let combined = smaller / (1.0 + smaller / film.max(solid));
            if !combined.is_finite() || combined < 0.0 || film > 0.0 && combined == 0.0 {
                return Err(WallExchangeError::Invalid(
                    "series wall conductance is unrepresentable",
                ));
            }
            set_conductance(&mut contact, combined);
        }
        Ok(contact)
    }

    pub(super) fn implicit_conduction(&self, index: usize) -> bool {
        self.conduction
            .as_ref()
            .and_then(|all| all[index].as_ref())
            .is_some_and(|binding| {
                binding.layer.evaluation == WallConductionEvaluation::ImplicitEndpoint
            })
    }

    pub(super) fn endpoint_conductance_bound(
        &self,
        index: usize,
        contact: WallContact,
    ) -> Result<Option<f64>, WallExchangeError> {
        let film = endpoint_film(contact)?;
        Ok(self
            .conduction
            .as_ref()
            .and_then(|all| all[index].as_ref())
            .and_then(|binding| binding.layer.integrated_profile.as_ref())
            .map(|profile| profile.gas_conductance_bound(film)))
    }

    pub(super) fn endpoint_conductance(
        &self,
        index: usize,
        contact: WallContact,
        temperatures_k: [f64; 2],
        duration: fs_qty::Time,
        control: WallControl,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<WallHeatResponse, WallExchangeError> {
        if let Some(profile) = self
            .conduction
            .as_ref()
            .and_then(|all| all[index].as_ref())
            .and_then(|binding| binding.layer.integrated_profile.as_ref())
        {
            return profile.evaluate(
                temperatures_k,
                endpoint_film(contact)?,
                duration,
                control,
                cancelled,
            );
        }
        let contact = self.conduction_contact(index, contact)?;
        let conductance = endpoint_film(contact)?;
        Ok(WallHeatResponse {
            conductance_w_per_k: conductance,
            power_to_gas_w: conductance * (temperatures_k[0] - temperatures_k[1]),
            temperature_derivative_w_per_k: None,
            flux_error_w: 0.0,
        })
    }

    pub(super) fn admit_conduction_endpoint(
        &self,
        index: usize,
        contact: WallContact,
    ) -> Result<(), WallExchangeError> {
        if let Some(binding) = self.conduction.as_ref().and_then(|all| all[index].as_ref()) {
            binding
                .layer
                .conductance(contact.thermal, self.caloric[index].as_ref())?;
        }
        Ok(())
    }
}

fn endpoint_film(contact: WallContact) -> Result<f64, WallExchangeError> {
    match contact.thermal {
        WallThermal::Lumped {
            conductance_w_per_k,
            ..
        }
        | WallThermal::Caloric {
            conductance_w_per_k,
            ..
        }
        | WallThermal::Reservoir {
            conductance_w_per_k,
            ..
        } => Ok(conductance_w_per_k),
        _ => Err(WallExchangeError::Invalid(
            "implicit conductivity requires a thermal contact",
        )),
    }
}

fn thermal_state(thermal: WallThermal) -> Result<(f64, f64), WallExchangeError> {
    match thermal {
        WallThermal::Lumped {
            temperature_k,
            conductance_w_per_k,
            ..
        }
        | WallThermal::Reservoir {
            temperature_k,
            conductance_w_per_k,
        } => {
            if !positive(temperature_k)
                || !conductance_w_per_k.is_finite()
                || conductance_w_per_k < 0.0
            {
                return Err(WallExchangeError::Invalid("wall conduction contact state"));
            }
            Ok((temperature_k, conductance_w_per_k))
        }
        WallThermal::Adiabatic => Err(WallExchangeError::Invalid(
            "adiabatic wall has no conduction temperature",
        )),
        WallThermal::Caloric { .. } => Err(WallExchangeError::Invalid(
            "energy-coordinate wall requires phase-aware conductivity",
        )),
    }
}

fn set_conductance(contact: &mut WallContact, conductance: f64) {
    match &mut contact.thermal {
        WallThermal::Lumped {
            conductance_w_per_k,
            ..
        }
        | WallThermal::Reservoir {
            conductance_w_per_k,
            ..
        }
        | WallThermal::Caloric {
            conductance_w_per_k,
            ..
        } => *conductance_w_per_k = conductance,
        WallThermal::Adiabatic => {}
    }
}
