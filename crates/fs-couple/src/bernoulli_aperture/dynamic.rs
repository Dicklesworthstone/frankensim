//! Stateful moving-slit junction with caller-supplied mechanics and contact.
//!
//! This is a public host for the existing massive-reed midpoint island, not a
//! new stepper. The caller supplies every pressure/body-flow sample and an
//! fs-dcontact obstacle (including one constructed from a matdb receipt).
//! No instrument preset, attack envelope, inferred lay stiffness or default
//! damping enters this path. Observer propagation and the external bore/plate
//! dynamics remain the caller's responsibility. Energy records describe this
//! local junction only; they are not physical-validation certificates.
//!
//! Storage and nonlinear trials currently allocate through the existing
//! owners. A bounded iteration count is not an allocation-free or hard-real-
//! time claim. Cancellation is observed between complete mechanical steps.

/// Hereditary bending and accepted material history of the retained plate.
pub mod relaxation;
/// Work-conjugate physical force footprints on the retained source plate.
pub mod force;
use relaxation::{ApertureRelaxation, MemoryTrial};

use super::{BernoulliAperture, plate::{PlateApertureReduction, closure::{PlateClosure, PlateClosureSpec}}};
use super::viscous::ViscousSlit;
use crate::acoustic_realize::AcousticRealizeError;
use crate::reed_bore::{FastSolveStats, ReedSolverMode, reed_pressure_face, reed_structural};
use crate::unilateral_contact::distributed::ApertureContactStep;
use fs_dcontact::{ContactStorage, Obstacle};
use fs_exec::CancelGate;
use fs_phs::Storage;
use fs_scenario::BeatingReed;
use std::rc::Rc;

/// Explicit SI parameters for a moving slit and its characteristic load.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicApertureSpec {
    /// Rest geometry and static closing pressure; together with stiffness these
    /// define the effective pressure area A = k H / P_c.
    pub aperture: BernoulliAperture,
    /// Moving effective mass [kg], strictly positive.
    pub mass_kg: f64,
    /// Restoring stiffness [N/m], strictly positive (no inferred fallback).
    pub stiffness_n_m: f64,
    /// Viscous damping ratio, nonnegative and explicitly supplied.
    pub damping_ratio: f64,
    /// Fluid density [kg/m^3].
    pub density_kg_m3: f64,
    /// Positive characteristic pressure/volume-flow impedance [Pa s/m^3].
    pub impedance_pa_s_m3: f64,
    /// Fixed mechanical step [s].
    pub time_step_s: f64,
    /// Total accepted-step budget, including steps preceding a resume.
    pub max_steps: u64,
}

/// Mechanical opening coordinate. It is a local gap only on the uniform-slit
/// path; a profiled plate derives each physical clearance from this coordinate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ApertureState {
    /// Opening coordinate [m].
    pub opening_m: f64,
    /// Opening velocity [m/s]; positive widens the slit.
    pub opening_velocity_m_s: f64,
}

/// Inputs held during one midpoint solve. Reverse pressure/flow is supported.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ApertureDrive {
    /// Upstream pressure [Pa], not an acoustic output or a pitch target.
    pub upstream_pressure_pa: f64,
    /// Incoming characteristic pressure wave [Pa].
    pub incoming_pressure_pa: f64,
    /// Additional body-supplied volume flow into the bore [m^3/s].
    pub body_flow_m3_s: f64,
}

/// One accepted physical step. Fluxes and work refer to its midpoint;
/// `state` and `stored_energy_j` refer to the end of the step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ApertureFrame {
    /// One-based accepted-step ordinal (unchanged by block partitioning).
    pub step: u64,
    /// End time [s], derived from ordinal rather than accumulated additions.
    pub time_s: f64,
    /// End-of-step mechanical state.
    pub state: ApertureState,
    /// Flow-equivalent nonnegative midpoint opening [m]: spatial open area /
    /// slit width on the profiled path, otherwise the uniform midpoint opening.
    pub midpoint_opening_m: f64,
    /// Outgoing characteristic pressure [Pa].
    pub outgoing_pressure_pa: f64,
    /// Sum of incoming and outgoing characteristic pressure [Pa].
    pub bore_pressure_pa: f64,
    /// Signed slit flow [m^3/s], including explicitly selected viscous resistance.
    pub jet_flow_m3_s: f64,
    /// Signed flow due to moving pressure face, -A v_mid [m^3/s].
    pub swept_flow_m3_s: f64,
    /// Net characteristic flow (p_plus - p_minus) / Z [m^3/s].
    pub bore_flow_m3_s: f64,
    /// Jet + swept + supplied body flow - characteristic flow [m^3/s].
    pub flow_residual_m3_s: f64,
    /// Mechanical plus contact stored energy [J].
    pub stored_energy_j: f64,
    /// Change in stored energy over this step [J].
    pub storage_change_j: f64,
    /// Slit (separation plus any selected wall resistance), structural and
    /// nonadhesive contact dissipation over this step [J].
    pub dissipated_energy_j: f64,
    /// Differential-pressure work on this junction [J]. This excludes any
    /// storage/loss in a downstream bore or an externally driven plate.
    pub pressure_work_j: f64,
    /// Work supplied by a separately prescribed mechanical force [J], F v_mid dt.
    /// Positive force increases the opening coordinate. This is not pressure work,
    /// jet loss, contact loss, or a reset of the rest geometry/material history.
    pub mechanical_work_j: f64,
    /// Material arm storage [J], already included in stored_energy_j.
    pub relaxation_energy_j: f64,
    /// Material loss in this step [J], already included in dissipated_energy_j.
    pub relaxation_loss_j: f64,
}

impl ApertureFrame {
    /// Local energy-balance residual [J]; numerical diagnostic, not a proof.
    #[must_use]
    pub fn balance_residual_j(&self) -> f64 {
        self.storage_change_j + self.dissipated_energy_j - self.pressure_work_j - self.mechanical_work_j
    }
}

/// Why an otherwise valid block stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApertureTerminal {
    /// Every requested input was stepped.
    Complete,
    /// Cancellation was observed before the next step.
    Cancelled,
    /// The total accepted-step budget was reached.
    BudgetExhausted,
}

/// Only `completed` output slots were written. The suffix remains untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApertureProgress {
    /// Accepted steps in this call, not over the model's whole lifetime.
    pub completed: usize,
    /// Completion/cancellation/budget state.
    pub terminal: ApertureTerminal,
}

/// A persistent moving slit whose contact law is never chosen implicitly.
/// Clones retain independent motion, material memory, clocks and port accounts;
/// only the immutable contact potential is shared.
#[derive(Clone)]
pub struct DynamicAperture {
    spec: DynamicApertureSpec,
    reed: BeatingReed,
    lay: Obstacle,
    contact_storage: Rc<ContactStorage>,
    // A physical reduction is retained, not flattened into unguarded scalars.
    plate: Option<Box<PlateApertureReduction>>,
    closure: Option<Box<PlateClosure>>,
    viscous_slit: Option<ViscousSlit>,
    relaxation: Option<ApertureRelaxation>,
    exact: Option<super::paired::ExactBlade>,
    // The added-mass impedance of a fixed supply passage, installed by the coupling after construction (zero
    // otherwise). `spec.impedance_pa_s_m3` stays the DECLARED load (ducts plus wall friction); the mechanical solve
    // sees the sum (`load_impedance_pa_s_m3`). It is inertance, not loss: the band admission never counts it and the
    // coupling's parasitic-root admission bounds it instead.
    supply_inertance_pa_s_m3: f64,
    state: ApertureState,
    accepted_steps: u64,
    ports: crate::port_adoption::ModulePorts,
}

fn invalid(what: &'static str) -> AcousticRealizeError {
    AcousticRealizeError::InvalidDescription { what }
}

// Ordinals remain exactly representable in the floating-point time projection.
const MAX_EXACT_STEPS: u64 = 1_u64 << 53;
// Relative work-balance limit of the manufactured distributed-contact test.
const WINDOW_ENERGY_REL_TOL: f64 = 1.0e-10;

struct ZeroStorage;
impl Storage for ZeroStorage {
    fn hamiltonian(&self, _x: &[f64]) -> f64 { 0.0 }
    fn gradient(&self, _x: &[f64], out: &mut [f64]) { out.fill(0.0); }
}

impl DynamicAperture {
    /// Admit explicit mechanics, initial state and a scalar-coordinate obstacle.
    /// The obstacle's gap, weight, K, alpha, chi and provenance are preserved.
    /// Multiple collocation rows retain their own gaps and local normal speeds;
    /// unloading is capped pointwise, not after summing the generalized forces.
    /// At most 4096 points are admitted per scalar solve. For a no-contact
    /// comparison, supply an explicit zero-stiffness obstacle.
    ///
    /// # Errors
    /// Invalid or nonfinite mechanics, contact shape/law, time/budget or energy.
    pub fn new(
        spec: DynamicApertureSpec,
        state: ApertureState,
        lay: Obstacle,
    ) -> Result<Self, AcousticRealizeError> {
        Self::new_with_propagator(spec, state, lay, super::paired::BladePropagator::Midpoint)
    }

    /// [`Self::new`] with an explicitly selected linear propagator for the
    /// opening coordinate. `Midpoint` keeps the one-cent band refusal;
    /// `ExactZoh` propagates the mass/damping/stiffness block exactly with the
    /// contact, pressure and any prescribed force held over the step, so it
    /// admits any omega*dt. Plate reductions and closures use it through
    /// [`Self::from_plate_with_propagator`]; attached Maxwell arms become
    /// states of the same exact block, with their loss integrated exactly.
    ///
    /// # Errors
    /// As [`Self::new`], or an unrepresentable exact map.
    pub fn new_with_propagator(
        spec: DynamicApertureSpec,
        state: ApertureState,
        lay: Obstacle,
        propagator: super::paired::BladePropagator,
    ) -> Result<Self, AcousticRealizeError> {
        if ![
            spec.aperture.rest_opening_m, spec.aperture.width_m,
            spec.aperture.closing_pressure_pa, spec.mass_kg, spec.stiffness_n_m,
            spec.damping_ratio, spec.density_kg_m3, spec.impedance_pa_s_m3,
            spec.time_step_s, state.opening_m, state.opening_velocity_m_s,
        ].iter().all(|x| x.is_finite())
            || spec.aperture.rest_opening_m <= 0.0 || spec.aperture.width_m <= 0.0
            || spec.aperture.closing_pressure_pa <= 0.0 || spec.mass_kg <= 0.0
            || spec.stiffness_n_m <= 0.0 || spec.damping_ratio < 0.0
            || spec.density_kg_m3 <= 0.0 || spec.impedance_pa_s_m3 <= 0.0
            || spec.time_step_s <= 0.0 || spec.max_steps == 0
            || spec.max_steps > MAX_EXACT_STEPS
            || !(spec.time_step_s * spec.max_steps as f64).is_finite()
        {
            return Err(invalid("dynamic aperture requires finite explicit mechanics and a positive step budget"));
        }
        // Scalar collocation may have many geometric contact points. Validate
        // the complete raw shape before any generic storage indexing.
        if lay.provenance().trim().is_empty() {
            return Err(invalid("dynamic aperture contact requires explicit provenance"));
        }
        ApertureContactStep::new(&lay, state.opening_m)
            .and_then(|law| law.response(state.opening_m, state.opening_velocity_m_s))
            .map_err(|e| AcousticRealizeError::Nonlinear(e.to_string()))?;
        let contact_storage = ContactStorage::new(Box::new(ZeroStorage), 1, vec![lay.clone()])
            .map_err(|e| AcousticRealizeError::Nonlinear(e.to_string()))?;
        let reed = BeatingReed {
            rest_opening_m: spec.aperture.rest_opening_m,
            width_m: spec.aperture.width_m,
            closing_pressure_pa: spec.aperture.closing_pressure_pa,
            mass_kg: spec.mass_kg,
            stiffness_n_m: spec.stiffness_n_m,
            damping_ratio: spec.damping_ratio,
            // These fields do not enter the mechanical island. Every actual
            // input is an explicit ApertureDrive; no envelope is synthesized.
            blowing_pressure_pa: 0.0,
            attack_s: 0.0,
        };
        let ports = crate::port_adoption::ModulePorts::new(
            "dynamic-aperture",
            vec![
                ("upstream", fs_ports::PortKind::FluidPressureFlux),
                ("downstream", fs_ports::PortKind::FluidPressureFlux),
                ("plate", fs_ports::PortKind::MechanicalForceVelocity),
            ],
        );
        let exact = match propagator {
            super::paired::BladePropagator::Midpoint => None,
            super::paired::BladePropagator::ExactZoh => {
                let (stiffness, damping) = reed_structural(reed);
                Some(super::paired::ExactBlade::from_mechanics(
                    spec.mass_kg, damping, stiffness, spec.time_step_s)?)
            }
        };
        let model = Self {
            spec,
            reed,
            lay,
            contact_storage: contact_storage.into(),
            plate: None,
            closure: None,
            viscous_slit: None,
            relaxation: None,
            exact,
            supply_inertance_pa_s_m3: 0.0,
            state,
            accepted_steps: 0,
            ports,
        };
        model.admit_linear_clock()?;
        let (stiffness, damping) = reed_structural(reed);
        if !reed_pressure_face(reed).is_finite() || !stiffness.is_finite()
            || !damping.is_finite() || !model.energy_at(state).is_finite()
        {
            return Err(invalid("dynamic aperture derived mechanics or initial energy overflowed"));
        }
        Ok(model)
    }

    /// Select uniform-slit wall resistance before the first accepted sample.
    /// Both the implicit pressure/contact solve and the reported slit loss use
    /// this law. Existing inviscid behavior remains the default, with no inferred
    /// viscosity or streamwise length. Tube/network owners retain this choice.
    ///
    /// # Errors
    /// An already advanced model or unrepresentable initial resistance. A spatial
    /// closure integrates the actual positive local gaps, never area/width.
    /// A refusal leaves all physical parameters and accepted state unchanged.
    pub fn set_viscous_slit(&mut self, law: ViscousSlit) -> Result<(), AcousticRealizeError> {
        if self.accepted_steps != 0 {
            return Err(invalid("viscous slit law must be selected before the first accepted sample"));
        }
        match &self.closure {
            Some(closure) => { closure.viscous_flow(law, self.state.opening_m, self.spec.density_kg_m3, 0.0)?; }
            None => { law.evaluate(self.spec.aperture.width_m, self.state.opening_m.max(0.0),
                self.spec.density_kg_m3, 0.0)?; }
        }
        self.viscous_slit = Some(law);
        Ok(())
    }

    /// Explicit fluid wall-loss choice; None retains the original Bernoulli law.
    #[must_use]
    pub const fn viscous_slit(&self) -> Option<ViscousSlit> { self.viscous_slit }

    // A fixed supply passage's added mass joins an unadvanced valve that was built (and band-admitted) with the
    // declared load: the duct load plus the passage's wall friction. The declared load itself is not rewritten.
    pub(super) fn install_supply_inertance(&mut self, inertance_pa_s_m3: f64) -> Result<(), AcousticRealizeError> {
        if self.accepted_steps != 0 || self.supply_inertance_pa_s_m3 != 0.0
            || !(inertance_pa_s_m3.is_finite() && inertance_pa_s_m3 > 0.0)
        {
            return Err(invalid("supply inertance installs once, on an unadvanced valve, as a finite positive impedance"));
        }
        self.supply_inertance_pa_s_m3 = inertance_pa_s_m3;
        self.admit_linear_clock()
    }
    // The load the mechanical solve sees: declared load plus the supply passage's added mass [Pa s/m^3].
    fn load_impedance_pa_s_m3(&self) -> f64 { self.spec.impedance_pa_s_m3 + self.supply_inertance_pa_s_m3 }
    // A^2/m of the single coordinate [m^4/kg]: the term the supply's added-mass ratio multiplies.
    pub(super) fn pressure_area_squared_over_mass(&self) -> f64 {
        let area = reed_pressure_face(self.reed);
        area * area / self.spec.mass_kg
    }

    // The DG transaction prepares all acoustic participants first. This final
    // source update changes only the algebraic gas/load law: structural mass,
    // position, velocity, contact and relaxation storage retain their owners.
    pub(super) fn rebind_exact_gas_load(
        &mut self, gas: &fs_material::gas::GasState, impedance_pa_s_m3: f64,
    ) -> Result<(), AcousticRealizeError> {
        gas.validate_coherence().map_err(|_| invalid("live aperture requires one coherent source gas"))?;
        if self.exact.is_none() || !impedance_pa_s_m3.is_finite() || impedance_pa_s_m3 <= 0.0 {
            return Err(invalid("live aperture gas refresh requires ExactZoh mechanics and positive finite impedance"));
        }
        let law = self.viscous_slit.map(|law| law.rebind_source_gas(gas)).transpose()?;
        if let Some(law) = law {
            match &self.closure {
                Some(closure) => { closure.viscous_flow(law, self.state.opening_m, gas.density, 0.0)?; }
                None => { law.evaluate(self.spec.aperture.width_m, self.state.opening_m.max(0.0), gas.density, 0.0)?; }
            }
        }
        self.spec.density_kg_m3 = gas.density;
        self.spec.impedance_pa_s_m3 = impedance_pa_s_m3;
        self.viscous_slit = law;
        Ok(())
    }

    /// Bind the actual plate specimen to the existing nonlinear slit junction.
    /// Geometry-derived mass, stiffness, width and pressure area cannot be
    /// independently overridden. Fluid/load, clock, initial state and lay law
    /// remain explicit, independent physical inputs. The plate and its material
    /// receipts stay available throughout tube/network composition and resume.
    ///
    /// Every initial/candidate opening must satisfy the specimen's linear-slope
    /// limit. A refused candidate changes neither this valve nor a composed
    /// tube/network: both are still in their immutable preview phase.
    ///
    /// # Errors
    /// Invalid specimen state, load/clock, or the existing contact/solver refusal.
    pub fn from_plate(
        plate: PlateApertureReduction,
        density_kg_m3: f64,
        impedance_pa_s_m3: f64,
        time_step_s: f64,
        max_steps: u64,
        state: ApertureState,
        lay: Obstacle,
    ) -> Result<Self, AcousticRealizeError> {
        Self::from_plate_with_propagator(plate, density_kg_m3, impedance_pa_s_m3, time_step_s,
            max_steps, state, lay, super::paired::BladePropagator::Midpoint)
    }

    /// [`Self::from_plate`] with an explicitly selected opening propagator
    /// (see [`Self::new_with_propagator`]). A later
    /// [`Self::with_plate_relaxation`] adds the material arms to the exact block.
    ///
    /// # Errors
    /// As [`Self::from_plate`], or an unrepresentable exact map.
    #[allow(clippy::too_many_arguments)]
    pub fn from_plate_with_propagator(
        plate: PlateApertureReduction,
        density_kg_m3: f64,
        impedance_pa_s_m3: f64,
        time_step_s: f64,
        max_steps: u64,
        state: ApertureState,
        lay: Obstacle,
        propagator: super::paired::BladePropagator,
    ) -> Result<Self, AcousticRealizeError> {
        plate.validate_opening(state.opening_m)?;
        let spec = plate.dynamic_spec(density_kg_m3, impedance_pa_s_m3, time_step_s, max_steps);
        let mut model = Self::new_with_propagator(spec, state, lay, propagator)?;
        model.plate = Some(Box::new(plate));
        Ok(model)
    }

    /// Bind nodal lay clearances and spatial slit area to this exact plate.
    /// Contact areas and local shape rows derive from the supplied triangles;
    /// geometry enters the SAME implicit pressure/velocity/contact equation.
    /// Existing uniform-slit constructors remain unchanged when not selected.
    ///
    /// # Errors
    /// Invalid profile/law, initial slope/penetration, gas/load/clock admission.
    #[allow(clippy::too_many_arguments)]
    pub fn from_plate_with_closure(
        plate: PlateApertureReduction, closure: PlateClosureSpec,
        density_kg_m3: f64, impedance_pa_s_m3: f64, time_step_s: f64,
        max_steps: u64, state: ApertureState,
    ) -> Result<Self, AcousticRealizeError> {
        Self::from_plate_with_closure_and_propagator(plate, closure, density_kg_m3,
            impedance_pa_s_m3, time_step_s, max_steps, state, super::paired::BladePropagator::Midpoint)
    }

    /// [`Self::from_plate_with_closure`] with an explicitly selected opening
    /// propagator. The profiled slit area and lay law enter the same junction
    /// solve under either propagator.
    ///
    /// # Errors
    /// As [`Self::from_plate_with_closure`], or an unrepresentable exact map.
    #[allow(clippy::too_many_arguments)]
    pub fn from_plate_with_closure_and_propagator(
        plate: PlateApertureReduction, closure: PlateClosureSpec,
        density_kg_m3: f64, impedance_pa_s_m3: f64, time_step_s: f64,
        max_steps: u64, state: ApertureState, propagator: super::paired::BladePropagator,
    ) -> Result<Self, AcousticRealizeError> {
        let closure = plate.compile_closure(closure)?;
        closure.validate_opening(state.opening_m)?;
        let lay = closure.contact_law().clone();
        let mut model = Self::from_plate_with_propagator(plate,density_kg_m3,impedance_pa_s_m3,
            time_step_s,max_steps,state,lay,propagator)?;
        model.closure = Some(Box::new(closure));
        Ok(model)
    }

    /// Spatial gap/contact input retained on the explicitly profiled path.
    #[must_use]
    pub fn plate_closure(&self) -> Option<&PlateClosure> { self.closure.as_deref() }

    /// The opening propagator selected at construction.
    #[must_use]
    pub const fn blade_propagator(&self) -> super::paired::BladePropagator {
        if self.exact.is_some() {
            super::paired::BladePropagator::ExactZoh
        } else {
            super::paired::BladePropagator::Midpoint
        }
    }

    fn flow_opening(&self, coordinate: f64) -> Result<f64, AcousticRealizeError> {
        match &self.closure {
            Some(profile) => Ok(profile.open_area_m2(coordinate)? / self.spec.aperture.width_m),
            None => Ok(coordinate.max(0.0)),
        }
    }

    /// Original geometry/material reduction, absent on the authored-scalar path.
    /// Read-only access prevents a moving specimen from silently changing basis.
    #[must_use]
    pub fn plate_reduction(&self) -> Option<&PlateApertureReduction> {
        self.plate.as_deref()
    }

    /// Current accepted mechanical state, including nonzero vibration on resume.
    #[must_use]
    pub const fn state(&self) -> ApertureState { self.state }

    /// Total accepted steps; failed trials do not advance this clock.
    #[must_use]
    pub const fn accepted_steps(&self) -> u64 { self.accepted_steps }

    /// Immutable explicit parameters, including the current total step budget.
    #[must_use]
    pub const fn spec(&self) -> &DynamicApertureSpec { &self.spec }

    /// Contact law supplied at admission; no synthetic source is substituted.
    #[must_use]
    pub fn contact_law(&self) -> &Obstacle { &self.lay }

    /// Current mechanical, contact and retained material storage [J].
    #[must_use]
    pub fn stored_energy_j(&self) -> f64 {
        self.energy_at(self.state) + self.relaxation.as_ref().map_or(0.0, |m|m.stored_energy_j())
    }

    fn energy_at(&self, state: ApertureState) -> f64 {
        let displacement = state.opening_m - self.reed.rest_opening_m;
        0.5 * self.reed.mass_kg * state.opening_velocity_m_s * state.opening_velocity_m_s
            + 0.5 * self.reed.stiffness_n_m * displacement * displacement
            + self.contact_storage.hamiltonian(&[state.opening_m, 0.0])
    }

    /// Increase the total budget without resetting physical state or time.
    ///
    /// # Errors
    /// A non-increase, unrepresentable ordinal or overflowing time horizon.
    pub fn extend_step_budget(&mut self, new_total: u64) -> Result<(), AcousticRealizeError> {
        self.validate_step_budget(new_total)?;
        self.spec.max_steps = new_total;
        Ok(())
    }

    // Composite owners preflight every participant before extending any clock.
    pub(super) fn validate_step_budget(&self, new_total: u64) -> Result<(), AcousticRealizeError> {
        if new_total <= self.spec.max_steps || new_total > MAX_EXACT_STEPS
            || !(new_total as f64 * self.spec.time_step_s).is_finite()
        {
            return Err(invalid("dynamic aperture budget extension must increase a finite exact-step horizon"));
        }
        Ok(())
    }

    /// Advance one input transactionally through the existing midpoint solver.
    ///
    /// # Errors
    /// Budget, invalid input, numerical solve or nonfinite observation. Every
    /// failure leaves the old state and accepted-step count unchanged.
    pub fn step(&mut self, drive: ApertureDrive) -> Result<ApertureFrame, AcousticRealizeError> {
        self.step_with_force(drive, 0.0)
    }

    /// Advance with an independently prescribed generalized force [N], conjugate
    /// to the opening coordinate [m]. Positive force opens; zero releases the
    /// actuator without resetting motion, contact or material history. A physical
    /// plate footprint is projected by `PlateApertureReduction::force_port`.
    /// The force enters the SAME implicit momentum/pressure/contact solve and its
    /// work remains separate from fluid supplies. It is not a lip/contact law.
    ///
    /// # Errors
    /// Nonfinite force or the same physical/budget refusal as [`Self::step`].
    /// A failed sample leaves every accepted state unchanged.
    pub fn step_with_force(&mut self, drive: ApertureDrive, force_n: f64)
        -> Result<ApertureFrame, AcousticRealizeError>
    {
        let trial = self.preview_step_with_force(drive, force_n)?;
        let frame = trial.frame;
        self.accept_frame(trial);
        Ok(frame)
    }

    // Sibling coupled runtimes may validate the other participant before
    // publication. Neither preview nor a failed outer observation changes state.
    pub(super) fn preview_step(&self, drive: ApertureDrive) -> Result<ApertureTrial, AcousticRealizeError> {
        self.preview_step_with_force(drive, 0.0)
    }

    pub(super) fn preview_step_with_force(
        &self,
        drive: ApertureDrive,
        force_n: f64,
    ) -> Result<ApertureTrial, AcousticRealizeError> {
        self.admit_linear_clock()?;
        if !force_n.is_finite() {
            return Err(invalid("aperture mechanical force must be finite newtons"));
        }
        if self.accepted_steps >= self.spec.max_steps {
            return Err(AcousticRealizeError::Reed { what: "dynamic aperture step budget exhausted" });
        }
        if ![drive.upstream_pressure_pa, drive.incoming_pressure_pa, drive.body_flow_m3_s]
            .iter().all(|x| x.is_finite())
        {
            return Err(invalid("dynamic aperture pressure and flow inputs must be finite"));
        }
        let old = self.state;
        let dt = self.spec.time_step_s;
        let material_force = |opening| -> Result<f64, AcousticRealizeError> {
            let restoring = self.relaxation.as_ref().map_or(Ok(0.0), |m|m.restoring_force(
                old.opening_m-self.spec.aperture.rest_opening_m,
                opening-self.spec.aperture.rest_opening_m,dt))?;
            // A prescribed force is the opposite of a restoring force. This
            // uses the existing candidate-dependent momentum residual; pressure,
            // contact and material history are not stepped or corrected later.
            Ok(if force_n == 0.0 { restoring } else { restoring - force_n })
        };
        let has_memory=self.relaxation.as_ref().is_some_and(|m|!m.branches().is_empty());
        // Accepted arm memories enter the exact block as its own states.
        let arm_memory: &[f64] = self.relaxation.as_ref().map_or(&[], |m| m.memory_sqrt_j());
        let (outgoing, opening, velocity) = if let Some(law) = self.viscous_slit {
            let propagator = match &self.exact {
                Some(blade) => crate::reed_bore::OpeningPropagator::Exact {
                    blade, external_n: force_n, memory: arm_memory,
                },
                None => crate::reed_bore::OpeningPropagator::Midpoint,
            };
            propagator.step_with_junction(self.reed, self.spec.density_kg_m3,
                self.load_impedance_pa_s_m3(), drive.incoming_pressure_pa, drive.upstream_pressure_pa,
                old.opening_m, old.opening_velocity_m_s, dt, drive.body_flow_m3_s, &self.lay,
                |opening| Ok(opening),
                if self.exact.is_none() && (has_memory || force_n != 0.0) { Some(&material_force) } else { None },
                |opening, moving| match &self.closure {
                    Some(closure) => super::viscous::profiled_characteristic_pressure(
                        self.load_impedance_pa_s_m3(), drive.incoming_pressure_pa, drive.upstream_pressure_pa, moving,
                        |dp| closure.viscous_flow(law, opening, self.spec.density_kg_m3, dp)),
                    None => law.characteristic_pressure(self.reed.width_m, opening.max(0.0),
                        self.spec.density_kg_m3, self.load_impedance_pa_s_m3(),
                        drive.incoming_pressure_pa, drive.upstream_pressure_pa, moving),
                })?
        } else if let Some(blade) = &self.exact {
            // The prescribed force is held with the contact and pressure forces.
            crate::reed_bore::step_profiled_aperture(self.reed,self.spec.density_kg_m3,
                self.load_impedance_pa_s_m3(),drive.incoming_pressure_pa,drive.upstream_pressure_pa,
                old.opening_m,old.opening_velocity_m_s,dt,drive.body_flow_m3_s,&self.lay,
                |opening| self.flow_opening(opening), None,
                crate::reed_bore::OpeningPropagator::Exact { blade, external_n: force_n, memory: arm_memory })?
        } else if self.closure.is_some() || has_memory || force_n != 0.0 {
            crate::reed_bore::step_profiled_aperture(self.reed,self.spec.density_kg_m3,
                self.load_impedance_pa_s_m3(),drive.incoming_pressure_pa,drive.upstream_pressure_pa,
                old.opening_m,old.opening_velocity_m_s,dt,drive.body_flow_m3_s,&self.lay,
                |opening| self.flow_opening(opening),
                if has_memory || force_n != 0.0 {Some(&material_force)} else {None},
                crate::reed_bore::OpeningPropagator::Midpoint)?
        } else {
            crate::reed_bore::step_massive_reed(
                self.reed, self.spec.density_kg_m3, self.load_impedance_pa_s_m3(),
                drive.incoming_pressure_pa, drive.upstream_pressure_pa,
                old.opening_m, old.opening_velocity_m_s, dt, drive.body_flow_m3_s,
                Some(&self.lay), ReedSolverMode::Strict, &mut FastSolveStats::default(),
            )?
        };
        let state = ApertureState { opening_m: opening, opening_velocity_m_s: velocity };
        if let Some(plate) = &self.plate {
            // The admissible one-mode opening interval is convex, so checking
            // the old and new endpoints also covers the midpoint used below.
            plate.validate_opening(opening)?;
        }
        if let Some(closure) = &self.closure { closure.validate_opening(opening)?; }
        let midpoint_opening_m = self.flow_opening(f64::midpoint(old.opening_m, opening))?;
        // Step-mean velocity: dy/dt for the exact block; midpoint's own average.
        let vm = if self.exact.is_some() {
            (opening - old.opening_m) / dt
        } else {
            f64::midpoint(old.opening_velocity_m_s, velocity)
        };
        let bore = outgoing + drive.incoming_pressure_pa;
        let dp = drive.upstream_pressure_pa - bore;
        let jet = match self.viscous_slit {
            Some(law) => match &self.closure {
                Some(closure) => closure.viscous_flow(law, f64::midpoint(old.opening_m, opening),
                    self.spec.density_kg_m3, dp)?.flow_m3_s,
                None => law.evaluate(self.reed.width_m, midpoint_opening_m,
                    self.spec.density_kg_m3, dp)?.flow_m3_s,
            },
            None => super::moving::volume_flow(
                self.reed.width_m, midpoint_opening_m, dp, self.spec.density_kg_m3,
            ),
        };
        let swept = -reed_pressure_face(self.reed) * vm;
        let wave = (outgoing - drive.incoming_pressure_pa) / self.load_impedance_pa_s_m3();
        let contact = ApertureContactStep::new(&self.lay, old.opening_m)
            .and_then(|law| law.response(opening, vm))
            .map_err(|e| AcousticRealizeError::Nonlinear(e.to_string()))?;
        let (_, damping) = reed_structural(self.reed);
        let start = super::paired::BladeState {
            displacement_m: old.opening_m - self.reed.rest_opening_m,
            velocity_m_s: old.opening_velocity_m_s,
        };
        // The force the exact block held: prescribed, contact and pressure.
        let held = force_n + contact.force - reed_pressure_face(self.reed) * dp;
        let memory = match (&self.exact, self.relaxation.as_ref()) {
            (Some(blade), Some(m)) => Some(m.exact_trial(
                blade.end_memory(start, held, arm_memory),
                opening-self.spec.aperture.rest_opening_m,
                blade.arm_loss_j(start, held, arm_memory))?),
            (None, Some(m)) => Some(m.preview(
                old.opening_m-self.spec.aperture.rest_opening_m,
                opening-self.spec.aperture.rest_opening_m,dt)?),
            (_, None) => None,
        };
        let relaxation_energy_j=memory.as_ref().map_or(0.0,|m|m.energy);
        let relaxation_loss_j=memory.as_ref().map_or(0.0,|m|m.loss);
        let energy = self.energy_at(state)+relaxation_energy_j;
        let frame = ApertureFrame {
            step: self.accepted_steps + 1,
            time_s: (self.accepted_steps + 1) as f64 * dt,
            state,
            midpoint_opening_m,
            outgoing_pressure_pa: outgoing,
            bore_pressure_pa: bore,
            jet_flow_m3_s: jet,
            swept_flow_m3_s: swept,
            bore_flow_m3_s: wave,
            flow_residual_m3_s: jet + swept + drive.body_flow_m3_s - wave,
            stored_energy_j: energy,
            storage_change_j: energy - self.stored_energy_j(),
            dissipated_energy_j: match &self.exact {
                // The exact block integrates c*v^2 along its own trajectory.
                Some(blade) => dt * (dp * jet + contact.dissipated_power) + relaxation_loss_j
                    + blade.viscous_loss_j(start, held, arm_memory),
                None => dt * (dp * jet + damping * vm * vm + contact.dissipated_power) + relaxation_loss_j,
            },
            pressure_work_j: dt * dp * (wave - drive.body_flow_m3_s),
            mechanical_work_j: if force_n == 0.0 { 0.0 } else { dt * force_n * vm },
            relaxation_energy_j, relaxation_loss_j,
        };
        if ![frame.time_s, frame.bore_pressure_pa, frame.jet_flow_m3_s,
            frame.swept_flow_m3_s, frame.bore_flow_m3_s, frame.flow_residual_m3_s,
            frame.stored_energy_j, frame.storage_change_j, frame.dissipated_energy_j,
            frame.pressure_work_j, frame.mechanical_work_j, frame.balance_residual_j()].iter().all(|v| v.is_finite())
        {
            return Err(AcousticRealizeError::Reed { what: "dynamic aperture observation left the finite set" });
        }
        let volume = dt * (wave - drive.body_flow_m3_s);
        let transfers = [
            crate::port_adoption::PortTransfer::work(drive.upstream_pressure_pa * volume, true),
            crate::port_adoption::PortTransfer::work(-bore * volume, true),
            crate::port_adoption::PortTransfer::work(frame.mechanical_work_j, true),
        ];
        let balance_tolerance_j = [
            frame.stored_energy_j, frame.storage_change_j, frame.dissipated_energy_j,
            frame.pressure_work_j, frame.mechanical_work_j,
        ]
        .into_iter()
        .map(|energy| WINDOW_ENERGY_REL_TOL * energy.abs())
        .sum::<f64>();
        // The audit receives two separately rounded pressure/volume
        // products. Account for cancellation of common-mode pressure.
        let pressure_roundoff_j = 16.0 * f64::EPSILON * transfers[0].energy_j.abs()
            + 16.0 * f64::EPSILON * transfers[1].energy_j.abs();
        Ok(ApertureTrial {
            frame,
            memory,
            transfers,
            energy_tolerance_j: balance_tolerance_j + pressure_roundoff_j,
        })
    }

    // Only the parent module's coupled runtimes can publish a checked frame.
    pub(super) fn accept_frame(&mut self, trial: ApertureTrial) {
        self.ports.accept(crate::port_adoption::StepAccount {
            tick:trial.frame.step,duration_s:self.spec.time_step_s,
            storage_change_j:Some(trial.frame.storage_change_j),loss_j:Some(trial.frame.dissipated_energy_j),
            included_work_j:0.0,entropy_change_j_k:0.0,
            tolerance_j:Some(trial.energy_tolerance_j),unavailable:None,
        },trial.transfers);
        if let (Some(memory),Some(next))=(&mut self.relaxation,trial.memory) {memory.accept(next);}
        self.state = trial.frame.state;
        self.accepted_steps = trial.frame.step;
    }

    /// Step a caller-sized block with sample-boundary cancellation and resume.
    /// The output suffix is never touched after cancellation or exhaustion.
    /// Resume with the unused input/output suffix and a fresh cancellation gate;
    /// after budget exhaustion, explicitly extend the total step budget first.
    ///
    /// # Errors
    /// Shape mismatch (no progress), or a per-step refusal. On a numerical/input
    /// refusal, previously completed steps remain accepted; inspect
    /// `accepted_steps()` to recover that prefix, then retry the refused input.
    pub fn advance_block(
        &mut self,
        inputs: &[ApertureDrive],
        out: &mut [ApertureFrame],
        gate: &CancelGate,
    ) -> Result<ApertureProgress, AcousticRealizeError> {
        if inputs.len() != out.len() {
            return Err(invalid("dynamic aperture input/output block lengths must match"));
        }
        for (completed, (drive, slot)) in inputs.iter().zip(out.iter_mut()).enumerate() {
            if gate.is_requested() {
                return Ok(ApertureProgress { completed, terminal: ApertureTerminal::Cancelled });
            }
            if self.accepted_steps >= self.spec.max_steps {
                return Ok(ApertureProgress { completed, terminal: ApertureTerminal::BudgetExhausted });
            }
            *slot = self.step(*drive)?;
        }
        Ok(ApertureProgress { completed: inputs.len(), terminal: ApertureTerminal::Complete })
    }
}

impl DynamicAperture {
    fn admit_linear_clock(&self) -> Result<(), AcousticRealizeError> {
        // The exact block does not warp; the band applies only to Midpoint.
        if self.exact.is_some() { return Ok(()); }
        let s = self.spec;
        let omega = fs_math::det::sqrt(s.stiffness_n_m / s.mass_kg);
        let area = reed_pressure_face(self.reed);
        // The passive characteristic load contributes at most Z*A² to C;
        // positive jet admittance can only reduce that instantaneous load.
        // `s.impedance_pa_s_m3` is the declared load: ducts plus a supply passage's wall friction. The passage's added
        // mass (`supply_inertance_pa_s_m3`) is not a loss: it only lowers omega and every resistive rate, so leaving it
        // out while keeping the valve's own m in omega and in Z*A²/m is the conservative side (an upper bound on the
        // rate). Its parasitic mode is admitted separately, by the coupling.
        let damping_rate = 2.0 * s.damping_ratio * omega
            + s.impedance_pa_s_m3 * area * area / s.mass_kg;
        let mut rate = omega + damping_rate;
        if let Some(memory) = self.relaxation.as_ref().filter(|m| !m.branches().is_empty()) {
            let instantaneous = s.stiffness_n_m + memory.branches().iter().map(|b| b.stiffness).sum::<f64>();
            // In coordinates [omega_inf*q, v, omega_inf*epsilon_j],
            // mechanical row sums are <=2*omega_inf+c/m and arm rows <=2/tau.
            rate = 2.0 * fs_math::det::sqrt(instantaneous / s.mass_kg) + damping_rate;
            for branch in memory.branches() { rate = rate.max(2.0 / branch.relaxation_time_s); }
        }
        fs_phs::linear_exact::admit_midpoint_band(rate, s.time_step_s)
            .map_err(AcousticRealizeError::TimeResolution)
    }
}

// Internal candidate owns every memory value until the coupled system accepts.
// Public scalar frames stay Copy; no fallible memory update follows wave commit.
pub(super) struct ApertureTrial {
    pub(super) frame: ApertureFrame,
    memory: Option<MemoryTrial>,
    transfers: [crate::port_adoption::PortTransfer; 3],
    energy_tolerance_j: f64,
}

crate::port_adoption::impl_ported_module!(DynamicAperture, ports);
