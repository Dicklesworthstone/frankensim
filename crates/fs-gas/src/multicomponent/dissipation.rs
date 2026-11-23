//! Conservative molecular transport on an axial gas mesh.
//!
//! Maxwell--Stefan species fluxes use the mass-averaged frame. Their original
//! partial enthalpies accompany diffusion; Fourier heat conduction and Newtonian
//! longitudinal stress share the same total-energy face flux. No independent
//! heat-release or viscous-heating source is added to conservative total energy.
//! Explicitly supplied heats of transport add Soret separation and its reciprocal
//! Dufour energy flux together. Viscous stresses in variable-area geometry
//! require additional closures. An explicit diffusion-only constructor admits
//! fixed varying areas while refusing shear and bulk viscosity at every state.

pub(in crate::multicomponent) mod entropy;
pub(super) mod evolve;
mod face;
mod law;
pub(in crate::multicomponent) mod reservoir;
pub(in crate::multicomponent) mod stabilized;

pub use entropy::{
    MolecularEntropyControl, MolecularEntropyReport, ReservoirMolecularEntropyReport,
};
pub use face::{PlanarTransport, SpatialTransport, TransportFaceReport, WallThermalCondition};
#[cfg(feature = "material")]
pub(crate) use law::validate_binary;
pub use law::{
    ConstantTransport, KineticTransport, SoretDufourTransport, TransportCoefficients,
    TransportDomain, TransportLaw,
};
pub use stabilized::{Rkl2Scheme, StabilizedDissipationControl, StabilizedDissipationReport};

use super::{
    Boundaries, Boundary, Error as FlowError, MAX_COMPONENTS, Mesh1d, MixtureEuler1d, MixtureGas,
    Primitive, Totals, allocated, positive,
};
use fs_qty::Time;
use fs_thermochem::transport::kinetic::KineticTransportErrorV1;
pub use fs_thermochem::transport::maxwell_stefan::MaxwellStefanSolveV1;
use fs_thermochem::transport::maxwell_stefan::{
    MaxwellStefanErrorV1, MaxwellStefanV1, MaxwellStefanWorkspaceV1,
};

/// Explicit diffusion work, step-size, and constitutive residual budgets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DissipationControl {
    /// Maximum estimated parabolic number, in (0,0.45]. Checked at both stages.
    pub parabolic_cfl: f64,
    /// Largest internal molecular-transport substep [s].
    pub maximum_step_s: f64,
    /// Smallest permitted retry step [s], except an exact final remainder.
    pub minimum_step_s: f64,
    /// Maximum accepted plus rejected internal attempts, at most 1,000,000.
    pub maximum_steps: usize,
    /// Maximum halvings for one substep, at most 32.
    pub maximum_halvings: usize,
    /// Checks on the original Maxwell--Stefan equations and zero net mass flux.
    pub diffusion: MaxwellStefanSolveV1,
}
impl Default for DissipationControl {
    fn default() -> Self {
        Self {
            parabolic_cfl: 0.4,
            maximum_step_s: 1.0,
            minimum_step_s: 1e-16,
            maximum_steps: 10000,
            maximum_halvings: 20,
            diffusion: MaxwellStefanSolveV1::default(),
        }
    }
}
impl DissipationControl {
    /// Admit the same bounded molecular controls for axial and spatial owners.
    pub fn validate(self) -> Result<(), DissipationError> {
        if !positive(self.parabolic_cfl)
            || self.parabolic_cfl > 0.45
            || !positive(self.maximum_step_s)
            || !positive(self.minimum_step_s)
            || self.minimum_step_s > self.maximum_step_s
            || !(1..=1_000_000).contains(&self.maximum_steps)
            || self.maximum_halvings > 32
            || !positive(self.diffusion.relative_tolerance)
            || self.diffusion.relative_tolerance > 1e-3
            || !positive(self.diffusion.absolute_gradient_tolerance_per_m)
            || !positive(self.diffusion.absolute_mass_flux_tolerance_kg_m2_s)
        {
            return Err(DissipationError::Invalid("molecular transport controls"));
        }
        Ok(())
    }
}

/// A complete requested-duration molecular update; the flow clock is unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DissipationReport {
    /// Complete physical duration represented by the molecular operator.
    pub elapsed: Time,
    /// Accepted internal transport steps (SSP RK2 or opt-in RKL2 macrosteps).
    pub accepted_steps: usize,
    /// Rejected and halved internal attempts.
    pub rejected_steps: usize,
    /// Largest estimated parabolic number over accepted stages.
    pub maximum_parabolic_number: f64,
    /// Largest original Maxwell--Stefan equation residual [1/m].
    pub maximum_gradient_residual_per_m: f64,
    /// Largest absolute net diffusive mass flux [kg/(m² s)].
    pub maximum_mass_frame_residual_kg_m2_s: f64,
    /// Initial physical integrals.
    pub before: Totals,
    /// Final physical integrals.
    pub after: Totals,
    /// Time/area-integrated left inflow minus right outflow.
    pub boundary_change: Totals,
    /// Signed conservative transfer into the gas through its left end.
    pub left_boundary_change: Totals,
    /// Signed conservative transfer into the gas through its right end.
    pub right_boundary_change: Totals,
    /// `after - before - boundary_change` for every conservative component.
    pub conservation_residual: Totals,
    /// Physical total-energy balance including original species references [J].
    pub absolute_energy_residual_j: f64,
}

/// Refusal before any caller field or clock is changed.
#[derive(Clone, Debug, PartialEq)]
pub enum DissipationError {
    /// Invalid source identity, geometry, state, law or controls.
    Invalid(&'static str),
    /// Original conservative/caloric flow owner refused.
    Flow(FlowError),
    /// Original Maxwell--Stefan constitutive owner refused.
    MaxwellStefan(MaxwellStefanErrorV1),
    /// Original kinetic transport-property owner refused.
    Kinetic(KineticTransportErrorV1),
    /// Original source-card material resolver refused the actual face state.
    #[cfg(feature = "material")]
    Material(fs_material::MaterialError),
    /// An accepted-stage parabolic estimate exceeds its declared bound.
    ParabolicNumber { observed: f64, maximum: f64 },
    /// A full/two-half molecular probe exceeded its declared local accuracy.
    /// This is a measured estimate, not a bound on global or splitting error.
    EstimatedTemporalError { observed: f64, maximum: f64 },
    /// An opt-in molecular trial decreased its inventory-corrected state
    /// entropy minus declared reservoir input beyond the absolute allowance.
    EntropyDecrease { change_j_k: f64, tolerance_j_k: f64 },
    /// A molecular trial changed one species' total mass, after declared
    /// boundary transfer, beyond its relative allowance. Entropy references
    /// cannot hide this continuity defect.
    SpeciesInventoryDrift {
        species: usize,
        residual_kg: f64,
        tolerance_kg: f64,
    },
    /// Complete requested evolution exceeded its bounded attempt count.
    WorkLimit {
        elapsed_time_s: f64,
        accepted_steps: usize,
        rejected_steps: usize,
    },
    /// A stabilized update exhausted its declared spatial-operator budget.
    OperatorWorkLimit {
        elapsed_time_s: f64,
        operator_evaluations: usize,
    },
    /// No admissible complete internal substep remained.
    StepFailure {
        elapsed_time_s: f64,
        step_s: f64,
        last: Box<DissipationError>,
    },
    /// Cancellation before complete publication.
    Cancelled,
}
impl core::fmt::Display for DissipationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "molecular gas transport: {self:?}")
    }
}
impl std::error::Error for DissipationError {}
impl From<FlowError> for DissipationError {
    fn from(error: FlowError) -> Self {
        match error {
            FlowError::Cancelled => Self::Cancelled,
            FlowError::EntropyDomain(reason) => Self::Invalid(reason),
            FlowError::EntropyDecrease {
                change_j_k,
                tolerance_j_k,
            } => Self::EntropyDecrease {
                change_j_k,
                tolerance_j_k,
            },
            FlowError::SpeciesInventoryDrift {
                species,
                residual_kg,
                tolerance_kg,
            } => Self::SpeciesInventoryDrift {
                species,
                residual_kg,
                tolerance_kg,
            },
            other => Self::Flow(other),
        }
    }
}
impl From<MaxwellStefanErrorV1> for DissipationError {
    fn from(error: MaxwellStefanErrorV1) -> Self {
        match error {
            MaxwellStefanErrorV1::Cancelled => Self::Cancelled,
            other => Self::MaxwellStefan(other),
        }
    }
}
impl From<KineticTransportErrorV1> for DissipationError {
    fn from(error: KineticTransportErrorV1) -> Self {
        match error {
            KineticTransportErrorV1::Cancelled => Self::Cancelled,
            other => Self::Kinetic(other),
        }
    }
}
fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), DissipationError> {
    if cancelled() {
        Err(DissipationError::Cancelled)
    } else {
        Ok(())
    }
}

struct Workspace {
    current: Vec<f64>,
    stage: Vec<f64>,
    candidate: Vec<f64>,
    primitive: Vec<Primitive>,
    heat_capacity_v: Vec<f64>,
    faces: Vec<f64>,
    // Lazily reserved only by the opt-in stabilized time integrator.
    stabilized_faces: Vec<f64>,
    face_rates: Vec<f64>,
    binary_diffusivities: Vec<f64>,
    diffusion: MaxwellStefanWorkspaceV1,
}

/// Prepared conservative molecular, heat and viscous field operator.
///
/// The original flow source, physical mesh, boundaries and transport law
/// are bound at construction. Complete requested-duration updates reuse one
/// flat candidate, SSP-stage, face and molecular workspace; physical state is
/// published once, after all internal substeps pass. The operator never moves
/// the flow's clock, allowing a composing integrator to own physical time.
pub struct DissipationOperator<L: TransportLaw> {
    gas: MixtureGas,
    mesh: Mesh1d,
    // A composing piston owner prepares this private mesh, then swaps it only
    // after the entire molecular/chemical/mechanical transaction is accepted.
    motion_mesh: Option<Mesh1d>,
    boundaries: Boundaries,
    law: law::GeometryTransport<L>,
    maxwell_stefan: MaxwellStefanV1,
    widths: Vec<f64>,
    mass_ratio: f64,
    work: Workspace,
}
impl<L: TransportLaw> DissipationOperator<L> {
    /// Bind one stationary, constant-area, source-consistent flow.
    pub fn new(
        flow: &MixtureEuler1d,
        law: L,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, DissipationError> {
        Self::new_inner(flow, law, false, cancelled)
    }

    /// Bind heat and multicomponent diffusion to a fixed quasi-one-dimensional
    /// channel, including varying cross-sectional area and nonuniform cells.
    ///
    /// Each original face area and integrated cell volume enters the same
    /// conservative divergence and parabolic bound. Maxwell--Stefan pressure
    /// diffusion, partial-enthalpy transport and any authored Soret/Dufour law
    /// retain their existing source owner. The source must supply exactly zero
    /// shear AND bulk viscosity at every evaluated state: nonzero stress is
    /// refused rather than silently dropped. This supplies no lateral wall
    /// flux, abrupt-junction mixing or variable-area viscous geometry closure.
    /// Physical volume integration remains the original mesh producer's duty.
    pub fn new_diffusion_only(
        flow: &MixtureEuler1d,
        law: L,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, DissipationError> {
        Self::new_inner(flow, law, true, cancelled)
    }

    fn new_inner(
        flow: &MixtureEuler1d,
        law: L,
        diffusion_only: bool,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, DissipationError> {
        poll(&mut cancelled)?;
        if law.source() != flow.gas().source() {
            return Err(DissipationError::Invalid(
                "flow and molecular law have different original species banks",
            ));
        }
        if matches!(
            flow.boundaries,
            Boundaries::Ends {
                left: Boundary::Reservoir(_),
                ..
            } | Boundaries::Ends {
                right: Boundary::Reservoir(_),
                ..
            }
        ) {
            return Err(DissipationError::Invalid(
                "molecular reservoir requires species-bearing state and energy references",
            ));
        }
        let area = flow.mesh().uniform_cross_section();
        if area.is_none() && !diffusion_only {
            return Err(DissipationError::Invalid(
                "molecular operator requires constant cross-sectional area",
            ));
        }
        let count = flow.cell_count();
        let n = flow.gas().species_count();
        let m = n + 2;
        let mut widths = allocated(count, 0.0)?;
        for i in 0..count {
            poll(&mut cancelled)?;
            widths[i] = flow.mesh().uniform_cell_width().map_or_else(
                || flow.mesh().positions()[i + 1] - flow.mesh().positions()[i],
                |w| w.value(),
            );
            if let Some(area) = area {
                let expected = area * widths[i];
                if !positive(expected)
                    || (flow.mesh().volumes()[i] - expected).abs()
                        > 64.0 * f64::EPSILON * expected.max(flow.mesh().volumes()[i])
                {
                    return Err(DissipationError::Invalid(
                        "constant-area volume differs from area times cell width",
                    ));
                }
            }
        }
        let (maxwell_stefan, mass_ratio) = face::prepare_diffusion(flow.gas())?;
        let work = Workspace {
            current: allocated(count * m, 0.0)?,
            stage: allocated(count * m, 0.0)?,
            candidate: allocated(count * m, 0.0)?,
            primitive: allocated(count, Primitive::default())?,
            heat_capacity_v: allocated(count, 0.0)?,
            faces: allocated((count + 1) * m, 0.0)?,
            stabilized_faces: Vec::new(),
            face_rates: allocated(count + 1, 0.0)?,
            binary_diffusivities: allocated(n * n, 0.0)?,
            diffusion: maxwell_stefan.workspace()?,
        };
        poll(&mut cancelled)?;
        Ok(Self {
            gas: flow.gas().clone(),
            mesh: flow.mesh().clone(),
            motion_mesh: None,
            boundaries: flow.boundaries,
            law: law::GeometryTransport::new(law, diffusion_only),
            maxwell_stefan,
            widths,
            mass_ratio,
            work,
        })
    }
    /// Original immutable caloric/source bank admitted at construction.
    pub const fn gas(&self) -> &MixtureGas {
        &self.gas
    }
    /// Original transport-law owner, including its authored data and validity.
    pub const fn law(&self) -> &L {
        self.law.original()
    }

    /// Accepted physical geometry. Trial motion never changes this binding.
    pub const fn mesh(&self) -> &Mesh1d {
        &self.mesh
    }

    pub(in crate::multicomponent) fn admit_motion(
        &mut self,
        flow: &MixtureEuler1d,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), DissipationError> {
        poll(cancelled)?;
        if self.mesh.uniform_cross_section().is_none() {
            return Err(DissipationError::Invalid(
                "moving molecular geometry requires constant cross-sectional area",
            ));
        }
        if flow.gas != self.gas
            || flow.mesh != self.mesh
            || flow.boundaries != self.boundaries
            || self.law.source() != self.gas.source()
        {
            return Err(DissipationError::Invalid(
                "molecular operator and accepted moving flow ownership differ",
            ));
        }
        if self.motion_mesh.is_none() {
            self.motion_mesh = Some(
                self.mesh
                    .try_copy()
                    .map_err(super::moving::geometry_error)?,
            );
        }
        Ok(())
    }

    pub(in crate::multicomponent) fn advance_moving_trial(
        &mut self,
        flow: &mut MixtureEuler1d,
        duration: Time,
        controls: DissipationControl,
        wall_velocity_m_s: [f64; 2],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<DissipationReport, DissipationError> {
        self.motion_mesh
            .as_mut()
            .ok_or(DissipationError::Invalid(
                "molecular motion was not admitted",
            ))?
            .reset_motion_from(flow.mesh(), cancelled)
            .map_err(super::moving::geometry_error)?;
        evolve::advance_moving(self, flow, duration, controls, wall_velocity_m_s, cancelled)
    }

    pub(in crate::multicomponent) fn publish_motion(&mut self) {
        core::mem::swap(
            &mut self.mesh,
            self.motion_mesh
                .as_mut()
                .expect("completed molecular motion"),
        );
    }

    /// Advance the entire requested duration without advancing the flow clock.
    ///
    /// SSP RK2 uses actual-state molecular coefficients and a parabolic scale
    /// estimate at both stages. Failed stages halve the step instead of clipping
    /// density, composition or temperature. This is an Estimated engineering
    /// discretization, not a fully discrete entropy or invariant-domain proof.
    pub fn advance_for(
        &mut self,
        flow: &mut MixtureEuler1d,
        duration: Time,
        controls: DissipationControl,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<DissipationReport, DissipationError> {
        evolve::advance(self, flow, duration, controls, [None; 2], &mut cancelled)
    }
}

#[cfg(test)]
mod tests;
