use super::dissipation::entropy::EntropyTracker;
use super::flux::Face;
use super::pressure_equilibrium::{
    ContactEquilibriumControl, ContactEquilibriumStepReport, ContactWorkspace,
};
use super::{
    Boundaries, Boundary, Cell, Conserved, Error, MAX_COMPONENTS, MAX_SPECIES, Mesh1d, MixtureGas,
    Primitive, Reconstruction, StepControl, allocated, cell, poll, positive, sum,
};
use crate::body_force::{BodyForce, ForceChange, ForceControl};
use fs_qty::{Length, Time};

mod entropy;
pub(super) mod forcing;
mod gravity;
pub use gravity::{IsothermalMixtureGravity, MixtureGravityStep};

/// Extensive conserved integrals in the canonical source-species order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Totals {
    /// Species masses [kg]. Only the first `species_count` entries are active.
    pub species_masses: [f64; MAX_SPECIES],
    /// Active canonical species count; remaining mass entries are exactly zero.
    pub species_count: usize,
    /// Axial momentum [kg m/s].
    pub momentum: f64,
    /// Species-referenced total energy [J].
    pub energy: f64,
}
impl Totals {
    /// Total mass, derived from all species masses.
    pub fn mass(&self) -> f64 {
        sum(self.species_masses[..self.species_count].iter().copied())
    }
    /// Physical total energy with the owner's original formation references.
    pub fn absolute_energy(&self, gas: &MixtureGas) -> Result<f64, Error> {
        if self.species_count != gas.species_count() {
            return Err(Error::Invalid("total/source species axis"));
        }
        let energy = self.energy
            + sum(self.species_masses[..self.species_count]
                .iter()
                .zip(gas.energy_references())
                .map(|(a, b)| a * b));
        if !energy.is_finite() {
            return Err(Error::Invalid("non-finite physical extensive energy"));
        }
        Ok(energy)
    }
    pub(super) fn from_values(v: &[f64], n: usize) -> Self {
        let mut species_masses = [0.0; MAX_SPECIES];
        species_masses[..n].copy_from_slice(&v[..n]);
        Self {
            species_masses,
            species_count: n,
            momentum: v[n],
            energy: v[n + 1],
        }
    }
    pub(super) fn get(&self, k: usize) -> f64 {
        if k < self.species_count {
            self.species_masses[k]
        } else if k == self.species_count {
            self.momentum
        } else {
            self.energy
        }
    }
}

/// One complete accepted SSP RK2 step, including species boundary balances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport {
    /// Accepted duration, no greater than the caller's maximum.
    pub elapsed: Time,
    /// Actual maximum stage face-speed CFL.
    pub maximum_cfl: f64,
    /// Number of rejected, halved attempts.
    pub halvings: usize,
    /// Accepted-stage interfaces using the admissible HLL fallback.
    pub hll_fallback_faces: usize,
    /// Accepted-stage cells with reduced reconstruction slopes.
    pub limited_cells: usize,
    /// Whether an admissibility retry switched the step to first-order space.
    pub first_order_retry: bool,
    /// Original extensive conserved quantities.
    pub before: Totals,
    /// Accepted extensive conserved quantities.
    pub after: Totals,
    /// Area/time-integrated left inflow minus right outflow.
    pub boundary_change: Totals,
    /// Accepted exchange into the branch through its left end.
    pub left_boundary_change: Totals,
    /// Accepted exchange into the branch through its right end.
    pub right_boundary_change: Totals,
    /// Stationary area-wall pressure impulse [kg m/s].
    pub area_momentum_impulse: f64,
    /// Distributed mechanical source, without changing the species amounts.
    pub source_change: ForceChange,
    /// `after - before - boundary_change - area momentum impulse - body source`.
    pub conservation_residual: Totals,
}

pub(super) struct Workspace {
    pub(super) primitive: Vec<Primitive>,
    pub(super) slopes: Vec<f64>,
    pub(super) faces: Vec<f64>,
    pub(super) face_data: Vec<Face>,
    pub(super) stage: Vec<f64>,
    pub(super) candidate: Vec<f64>,
}

/// Conservative variable-composition finite-volume flow with optional axial
/// moving-wall evolution through [`Self::step_with_moving_walls`].
///
/// A contiguous cell-major species/momentum/energy buffer and preallocated RK
/// and face buffers keep stationary steps allocation-free. Moving geometry
/// scratch is allocated on first use and retained for later steps. All
/// species share each face's wave speeds and one conservative energy flux.
/// No species clipping, trace seeding or composition normalization is applied.
/// Periodic, reflecting, transmissive, pressure-outlet and acoustic
/// characteristic-outlet boundaries are supported. Both outlets retain the
/// current interior composition and refuse backflow. The shared
/// frozen-gas `Boundary::Reservoir` variant refuses because it cannot specify
/// the required species masses and their separate formation-energy references.
/// Prescribed species-bearing reservoirs use [`Self::step_with_reservoirs`].
pub struct MixtureEuler1d {
    pub(super) gas: MixtureGas,
    pub(super) states: Vec<f64>,
    pub(super) mesh: Mesh1d,
    pub(super) boundaries: Boundaries,
    pub(super) time: f64,
    pub(super) work: Workspace,
    pub(super) moving: Option<crate::dynamics::MovingWorkspace>,
    pub(super) body_force_stage: Option<Vec<f64>>,
}
impl MixtureEuler1d {
    /// Construct a uniform fixed-area flow from complete conservative cells.
    pub fn new(
        gas: MixtureGas,
        width: Length,
        area: f64,
        states: Vec<Conserved>,
        boundaries: Boundaries,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, Error> {
        let mesh = Mesh1d::uniform(states.len(), width, area)?;
        Self::new_on_mesh(gas, mesh, states, boundaries, cancelled)
    }
    /// Construct on a stationary nonuniform, possibly variable-area mesh.
    pub fn new_on_mesh(
        gas: MixtureGas,
        mesh: Mesh1d,
        states: Vec<Conserved>,
        boundaries: Boundaries,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, Error> {
        poll(&mut cancelled)?;
        admit_boundaries(boundaries)?;
        let count = mesh.cell_count();
        let n = gas.species_count();
        let m = n + 2;
        if states.len() != count {
            return Err(Error::Invalid("state count differs from mesh"));
        }
        let mut flat = allocated(count.checked_mul(m).ok_or(Error::Allocation)?, 0.0)?;
        for (i, q) in states.iter().enumerate() {
            poll(&mut cancelled)?;
            if q.partial_densities.len() != n {
                return Err(Error::Invalid("cell species axis"));
            }
            flat[i * m..i * m + n].copy_from_slice(&q.partial_densities);
            flat[i * m + n] = q.momentum;
            flat[i * m + n + 1] = q.energy;
        }
        Self::from_flat(gas, mesh, flat, boundaries, 0.0, &mut cancelled)
    }
    fn from_flat(
        gas: MixtureGas,
        mesh: Mesh1d,
        states: Vec<f64>,
        boundaries: Boundaries,
        time: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, Error> {
        admit_boundaries(boundaries)?;
        let count = mesh.cell_count();
        let m = gas.species_count() + 2;
        if states.len() != count * m {
            return Err(Error::Invalid("flattened cell dimension"));
        }
        if boundaries == Boundaries::Periodic && mesh.face_areas()[0] != mesh.face_areas()[count] {
            return Err(Error::Invalid("periodic end areas differ"));
        }
        let mut primitive = allocated(count, Primitive::default())?;
        for (i, q) in states.chunks_exact(m).enumerate() {
            primitive[i] = gas.decode(q, None, cancelled)?;
        }
        // Public totals are infallible only after every extensive quantity has
        // been admitted. Finite densities alone do not prevent volume overflow.
        totals(&states, mesh.volumes(), m - 2, cancelled)?;
        let work = Workspace {
            primitive,
            // Primitive reconstruction carries rho separately from every Yi.
            slopes: allocated(count * (m + 1), 0.0)?,
            faces: allocated((count + 1) * m, 0.0)?,
            face_data: allocated(count + 1, Face::default())?,
            stage: allocated(count * m, 0.0)?,
            candidate: allocated(count * m, 0.0)?,
        };
        poll(cancelled)?;
        Ok(Self {
            gas,
            states,
            mesh,
            boundaries,
            time,
            work,
            moving: None,
            body_force_stage: None,
        })
    }
    /// Source bank, formation-energy gauge and caloric domain.
    pub const fn gas(&self) -> &MixtureGas {
        &self.gas
    }
    /// Number of finite-volume cells.
    pub fn cell_count(&self) -> usize {
        self.mesh.cell_count()
    }
    /// Borrow a cell in canonical species order; no reconstruction or allocation.
    pub fn cell(&self, index: usize) -> Option<Cell<'_>> {
        let m = self.gas.species_count() + 2;
        if index >= self.cell_count() {
            return None;
        }
        Some(cell(&self.states[index * m..(index + 1) * m], m - 2))
    }
    /// Accepted physical geometry, including accepted axial wall motion.
    pub const fn mesh(&self) -> &Mesh1d {
        &self.mesh
    }
    /// Declared endpoint conditions of this accepted flow.
    pub fn boundaries(&self) -> Boundaries {
        self.boundaries
    }
    /// Replace prescribed physical boundaries without advancing the field.
    /// Pressure values remain fixed during an accepted RK step; a caller can
    /// update them between steps for a prescribed pressure history. Invalid
    /// pressure, incompatible periodic geometry or cancellation changes nothing.
    pub fn set_boundaries(
        &mut self,
        boundaries: Boundaries,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), Error> {
        poll(&mut cancelled)?;
        admit_boundaries(boundaries)?;
        let areas = self.mesh.face_areas();
        if boundaries == Boundaries::Periodic && areas[0] != areas[self.cell_count()] {
            return Err(Error::Invalid(
                "periodic end faces must have identical physical area",
            ));
        }
        poll(&mut cancelled)?;
        self.boundaries = boundaries;
        Ok(())
    }
    /// Current accepted time.
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }
    /// Compensated extensive species, momentum and energy integrals.
    pub fn totals(&self) -> Totals {
        totals(
            &self.states,
            self.mesh.volumes(),
            self.gas.species_count(),
            &mut || false,
        )
        .expect("infallible cancellation callback")
    }
    /// Create a same-owner scratch flow once for an atomic coupled integrator.
    pub(super) fn duplicate(&self, cancelled: &mut impl FnMut() -> bool) -> Result<Self, Error> {
        let mut states = allocated(self.states.len(), 0.0)?;
        states.copy_from_slice(&self.states);
        Self::from_flat(
            self.gas.clone(),
            self.mesh.clone(),
            states,
            self.boundaries,
            self.time,
            cancelled,
        )
    }
    /// Synchronize already admitted physical state without allocating. The
    /// caller holds two instances constructed from the same immutable owner.
    pub(super) fn copy_physical_from(&mut self, other: &Self) -> Result<(), Error> {
        if self.states.len() != other.states.len()
            || self.gas != other.gas
            || self.mesh != other.mesh
            || self.boundaries != other.boundaries
        {
            return Err(Error::Invalid("coupled scratch flow has a different owner"));
        }
        self.states.copy_from_slice(&other.states);
        self.work.primitive.copy_from_slice(&other.work.primitive);
        self.time = other.time;
        Ok(())
    }
    /// Reset only a private coupled trial after accepted or refused axial motion.
    /// The ordinary stationary-owner copy above retains its exact-mesh guard.
    pub(super) fn copy_physical_with_motion_from(
        &mut self,
        other: &Self,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), Error> {
        if self.mesh == other.mesh {
            return self.copy_physical_from(other);
        }
        if self.states.len() != other.states.len()
            || self.gas != other.gas
            || self.boundaries != other.boundaries
        {
            return Err(Error::Invalid(
                "moving coupled scratch flow has a different owner",
            ));
        }
        self.mesh
            .reset_motion_from(&other.mesh, cancelled)
            .map_err(super::moving::geometry_error)?;
        let width = self.gas.species_count() + 2;
        for (to, from) in self
            .states
            .chunks_exact_mut(width)
            .zip(other.states.chunks_exact(width))
        {
            poll(cancelled)?;
            to.copy_from_slice(from);
        }
        self.work.primitive.copy_from_slice(&other.work.primitive);
        self.time = other.time;
        Ok(())
    }
    /// Validate a complete in-place scratch field before coupled publication.
    pub(super) fn validate_states(
        &self,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), Error> {
        for q in self.states.chunks_exact(self.gas.species_count() + 2) {
            self.gas.decode(q, None, cancelled)?;
        }
        totals(
            &self.states,
            self.mesh.volumes(),
            self.gas.species_count(),
            cancelled,
        )?;
        Ok(())
    }
    /// Advance one atomic conservative step. Actual face CFL is checked at both
    /// stages; inadmissibility halves dt and may reduce spatial order.
    pub fn step(
        &mut self,
        maximum_duration: Time,
        controls: StepControl,
        cancelled: impl FnMut() -> bool,
    ) -> Result<StepReport, Error> {
        self.advance(maximum_duration, controls, [None; 2], None, None, cancelled)
    }

    /// Transport verified equilibrium contacts through fixed, constant-area cells.
    ///
    /// Species and momentum use the original conservative fluxes. Only cells
    /// whose actual incident traces share their pressure and velocity receive
    /// a source-owned energy reconstruction. Both forward-Euler stages and the
    /// final SSP average are corrected; the returned RK-weighted numerical
    /// energy defect is separate from physical heat or mechanical work.
    ///
    /// The caller prepares reusable scratch and explicitly bounds the absolute
    /// energy defect. Physical boundary cells and HLL fallback stencils retain
    /// the conservative update. This opt-in method does not enable correction
    /// in moving-mesh, reacting, molecular or forced compositions. Any refusal
    /// or cancellation leaves the accepted state and time unchanged.
    pub fn step_with_contact_equilibrium(
        &mut self,
        maximum_duration: Time,
        controls: StepControl,
        equilibrium: ContactEquilibriumControl,
        workspace: &mut ContactWorkspace,
        cancelled: impl FnMut() -> bool,
    ) -> Result<ContactEquilibriumStepReport<StepReport>, Error> {
        let transport = self.advance(
            maximum_duration,
            controls,
            [None; 2],
            None,
            Some((equilibrium, &mut *workspace)),
            cancelled,
        )?;
        let correction = workspace.receipt();
        Ok(ContactEquilibriumStepReport {
            corrected_energy_residual_j: transport.conservation_residual.energy
                - correction.signed_energy_j,
            transport,
            correction,
        })
    }

    /// Advance against prescribed stationary reservoirs at the left/right ends.
    ///
    /// Each `Some` overrides that end's declared physical boundary for this
    /// call; `None` retains it. Both `None` execute the original step exactly.
    /// Periodic intervals cannot have reservoirs. The borrowed cells must use
    /// this gas owner's canonical species order and per-species energy gauges,
    /// exactly as for [`MixtureGas::reservoir_flux`]. Momentum must be zero;
    /// the complete source state is admitted before starting a trial.
    ///
    /// Pressure and temperature are stagnation conditions for inflow; the
    /// reservoir pressure supplies outflow backpressure. Inflow transports the
    /// reservoir composition and stagnation enthalpy, while outflow transports
    /// the evolving interior composition and total enthalpy. The original
    /// characteristic closure handles sonic transitions and original calorics.
    /// Its flux is recomputed from the actual end cell at BOTH RK stages and
    /// every halved retry, with the same face CFL and extensive balance report.
    ///
    /// These reservoirs remain prescribed throughout the accepted step and
    /// are not depleted. Change their source states between calls for an
    /// explicit boundary drive; use the existing finite network owner for
    /// reservoir feedback. No reservoir state or flux is retained, no numerical
    /// workspace is allocated per step, and refusal/cancellation publishes no
    /// cell or time change.
    pub fn step_with_reservoirs(
        &mut self,
        maximum_duration: Time,
        controls: StepControl,
        reservoirs: [Option<Cell<'_>>; 2],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<StepReport, Error> {
        if reservoirs.iter().all(Option::is_none) {
            return self.step(maximum_duration, controls, cancelled);
        }
        let admitted = self.admit_reservoirs(reservoirs, &mut cancelled)?;
        self.advance(maximum_duration, controls, admitted, None, None, cancelled)
    }

    fn admit_reservoirs<'a>(
        &self,
        reservoirs: [Option<Cell<'a>>; 2],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ReservoirEnds<'a>, Error> {
        if reservoirs.iter().all(Option::is_none) {
            return Ok([None; 2]);
        }
        poll(cancelled)?;
        if self.boundaries == Boundaries::Periodic {
            return Err(Error::Invalid(
                "prescribed mixture reservoirs require physical ends",
            ));
        }
        let mut admitted = [None; 2];
        for (target, reservoir) in admitted.iter_mut().zip(reservoirs) {
            if let Some(state) = reservoir {
                poll(cancelled)?;
                if state.momentum != 0.0 {
                    return Err(Error::Invalid(
                        "stationary mixture reservoir has nonzero momentum",
                    ));
                }
                *target = Some((state, self.gas.primitive(state, &mut *cancelled)?));
            }
        }
        Ok(admitted)
    }

    fn advance(
        &mut self,
        maximum_duration: Time,
        controls: StepControl,
        reservoirs: ReservoirEnds<'_>,
        forcing: Option<(BodyForce<'_>, ForceControl)>,
        equilibrium: Option<(ContactEquilibriumControl, &mut ContactWorkspace)>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<StepReport, Error> {
        self.advance_inner::<false>(
            maximum_duration,
            controls,
            reservoirs,
            forcing,
            equilibrium,
            None,
            cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_inner<const ENTROPY_FLUX: bool>(
        &mut self,
        maximum_duration: Time,
        controls: StepControl,
        reservoirs: ReservoirEnds<'_>,
        forcing: Option<(BodyForce<'_>, ForceControl)>,
        equilibrium: Option<(ContactEquilibriumControl, &mut ContactWorkspace)>,
        entropy: Option<&mut EntropyTracker>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<StepReport, Error> {
        self.advance_inner_with_gravity::<ENTROPY_FLUX>(
            maximum_duration,
            controls,
            reservoirs,
            forcing,
            equilibrium,
            entropy,
            None,
            cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_inner_with_gravity<const ENTROPY_FLUX: bool>(
        &mut self,
        maximum_duration: Time,
        controls: StepControl,
        reservoirs: ReservoirEnds<'_>,
        forcing: Option<(BodyForce<'_>, ForceControl)>,
        mut equilibrium: Option<(ContactEquilibriumControl, &mut ContactWorkspace)>,
        mut entropy: Option<&mut EntropyTracker>,
        mut gravity: Option<(&IsothermalMixtureGravity, &mut gravity::Balance)>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<StepReport, Error> {
        poll(&mut cancelled)?;
        if !positive(maximum_duration.value())
            || !positive(controls.cfl)
            || controls.cfl > 0.45
            || controls.maximum_halvings > 32
        {
            return Err(Error::Invalid("time step, CFL or retry controls"));
        }
        let n = self.gas.species_count();
        let m = n + 2;
        if let Some((control, workspace)) = equilibrium.as_ref() {
            workspace.admit(self.cell_count(), *control)?;
            if forcing.is_some() || self.mesh.uniform_cross_section().is_none() {
                return Err(Error::Invalid(
                    "contact equilibrium requires unforced constant-area transport",
                ));
            }
        }
        let mut signal_rate = 0.0_f64;
        for (i, q) in self.states.chunks_exact(m).enumerate() {
            let p = self
                .gas
                .decode(q, Some(self.work.primitive[i].temperature), &mut cancelled)?;
            self.work.primitive[i] = p;
            let area = 0.5 * self.mesh.face_areas()[i] + 0.5 * self.mesh.face_areas()[i + 1];
            signal_rate = signal_rate
                .max((p.velocity.abs() + p.sound_speed) * (area / self.mesh.volumes()[i]));
        }
        let mut dt = maximum_duration
            .value()
            .min(0.9 * controls.cfl / signal_rate);
        let before = totals(&self.states, self.mesh.volumes(), n, &mut cancelled)?;
        let mut last = Error::Invalid("no admissible time increment");
        let mut first_order_retry = false;
        for halvings in 0..=controls.maximum_halvings {
            poll(&mut cancelled)?;
            if !positive(dt)
                || !positive(self.time + dt - self.time)
                || !(self.time + dt).is_finite()
            {
                return Err(Error::Invalid("time step cannot advance represented clock"));
            }
            let order = if first_order_retry {
                Reconstruction::FirstOrder
            } else {
                controls.reconstruction
            };
            if let Some((control, workspace)) = equilibrium.as_mut() {
                workspace.begin_attempt(*control)?;
            }
            let result = if let Some((reference, balance)) = gravity.as_mut() {
                attempt_with_gravity::<ENTROPY_FLUX>(
                    &self.gas,
                    &self.states,
                    &self.mesh,
                    self.boundaries,
                    dt,
                    controls.cfl,
                    order,
                    reservoirs,
                    &mut self.work,
                    equilibrium.as_mut().map(|(_, workspace)| &mut **workspace),
                    entropy.as_deref_mut(),
                    Some(*reference),
                    &mut cancelled,
                )
                .map(|(a, b, exchange)| {
                    balance.physical_impulse = exchange.physical_impulse();
                    balance.reference_impulse_defect = exchange.reference_impulse_defect();
                    (a, b, exchange.finish(), 0.0)
                })
            } else if let Some((force, force_controls)) = forcing {
                forcing::attempt(
                    &self.gas,
                    &self.states,
                    &self.mesh,
                    self.boundaries,
                    [self.time, dt],
                    controls.cfl,
                    order,
                    reservoirs,
                    &mut self.work,
                    self.body_force_stage
                        .as_mut()
                        .expect("body-force scratch admitted"),
                    force,
                    force_controls,
                    &mut cancelled,
                )
            } else {
                attempt_with_scheme::<ENTROPY_FLUX>(
                    &self.gas,
                    &self.states,
                    &self.mesh,
                    self.boundaries,
                    dt,
                    controls.cfl,
                    order,
                    reservoirs,
                    &mut self.work,
                    equilibrium.as_mut().map(|(_, workspace)| &mut **workspace),
                    entropy.as_deref_mut(),
                    &mut cancelled,
                )
                .map(|(a, b)| (a, b, ForceChange::default(), 0.0))
            };
            match result {
                Ok((a, b, source_change, source_signal_rate)) => {
                    let after =
                        totals(&self.work.candidate, self.mesh.volumes(), n, &mut cancelled)?;
                    let mut boundary = [0.0; MAX_COMPONENTS];
                    let mut left = [0.0; MAX_COMPONENTS];
                    let mut right = [0.0; MAX_COMPONENTS];
                    let mut residual = [0.0; MAX_COMPONENTS];
                    let area_momentum_impulse = 0.5 * dt * (a.area_force + b.area_force);
                    for k in 0..m {
                        left[k] = 0.5 * dt * self.mesh.face_areas()[0] * (a.left[k] + b.left[k]);
                        right[k] = -0.5
                            * dt
                            * self.mesh.face_areas()[self.cell_count()]
                            * (a.right[k] + b.right[k]);
                        boundary[k] = 0.5
                            * dt
                            * (self.mesh.face_areas()[0] * (a.left[k] + b.left[k])
                                - self.mesh.face_areas()[self.cell_count()]
                                    * (a.right[k] + b.right[k]));
                        residual[k] = after.get(k)
                            - before.get(k)
                            - boundary[k]
                            - if k == n {
                                area_momentum_impulse + source_change.impulse
                            } else if k == n + 1 {
                                source_change.work
                            } else {
                                0.0
                            };
                    }
                    if !boundary[..m]
                        .iter()
                        .chain(&left[..m])
                        .chain(&right[..m])
                        .chain(&residual[..m])
                        .all(|x| x.is_finite())
                        || !area_momentum_impulse.is_finite()
                    {
                        return Err(Error::Invalid("non-finite mixture extensive balance"));
                    }
                    if let Some((_, workspace)) = equilibrium.as_ref()
                        && !(residual[n + 1] - workspace.receipt().signed_energy_j).is_finite()
                    {
                        return Err(Error::Invalid("non-finite contact energy balance"));
                    }
                    if let Some((reference, balance)) = gravity.as_mut() {
                        **balance = reference.balance(
                            &self.states,
                            &self.work.candidate,
                            residual[n + 1],
                            source_change,
                            **balance,
                            &mut cancelled,
                        )?;
                    }
                    poll(&mut cancelled)?;
                    core::mem::swap(&mut self.states, &mut self.work.candidate);
                    self.time += dt;
                    return Ok(StepReport {
                        elapsed: Time::new(dt),
                        maximum_cfl: a.signal_rate.max(b.signal_rate).max(source_signal_rate) * dt,
                        halvings,
                        hll_fallback_faces: a.fallbacks + b.fallbacks,
                        limited_cells: a.limited + b.limited,
                        first_order_retry: first_order_retry
                            && controls.reconstruction == Reconstruction::Muscl,
                        before,
                        after,
                        boundary_change: Totals::from_values(&boundary[..m], n),
                        left_boundary_change: Totals::from_values(&left[..m], n),
                        right_boundary_change: Totals::from_values(&right[..m], n),
                        area_momentum_impulse,
                        source_change,
                        conservation_residual: Totals::from_values(&residual[..m], n),
                    });
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(e) => {
                    if !matches!(
                        e,
                        Error::CflExceeded { .. } | Error::ContactEnergyBudget { .. }
                    ) {
                        first_order_retry = true;
                    }
                    last = e;
                    dt *= 0.5;
                }
            }
        }
        Err(Error::StepRetries {
            attempts: controls.maximum_halvings + 1,
            last: Box::new(last),
        })
    }
}

fn admit_boundaries(boundaries: Boundaries) -> Result<(), Error> {
    if let Boundaries::Ends { left, right } = boundaries {
        for (boundary, normal) in [(left, -1.0), (right, 1.0)] {
            if let Boundary::CharacteristicOutlet {
                pressure_pa,
                velocity_m_per_s,
            } = boundary
            {
                if !positive(pressure_pa)
                    || !velocity_m_per_s.is_finite()
                    || normal * velocity_m_per_s < 0.0
                {
                    return Err(Error::Invalid(
                        "characteristic outlet needs positive pressure and outward reference velocity",
                    ));
                }
            }
            if let Boundary::PressureOutlet { pressure_pa } = boundary {
                if !pressure_pa.is_finite() || pressure_pa < 0.0 {
                    return Err(Error::Invalid(
                        "pressure outlet needs nonnegative absolute pressure",
                    ));
                }
            }
        }
    }
    if matches!(
        boundaries,
        Boundaries::Ends {
            left: Boundary::Reservoir(_),
            ..
        } | Boundaries::Ends {
            right: Boundary::Reservoir(_),
            ..
        }
    ) {
        return Err(Error::Invalid(
            "mixture reservoir requires species-bearing state and energy references",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct EndpointFlux<'a> {
    pub(super) values: &'a [f64],
    pub(super) data: Face,
}

type ReservoirEnds<'a> = [Option<(Cell<'a>, Primitive)>; 2];

// The state and primitive refer to the SAME RK stage. Only the prescribed
// outside primitive is reusable; the interior trace and flux are always fresh.
fn reservoir_fluxes<'a>(
    gas: &MixtureGas,
    states: &[f64],
    primitive: &[Primitive],
    reservoirs: ReservoirEnds<'_>,
    storage: &'a mut [[f64; MAX_COMPONENTS]; 2],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<[Option<EndpointFlux<'a>>; 2], Error> {
    reservoir_fluxes_with_scheme::<false>(gas, states, primitive, reservoirs, storage, cancelled)
}

// Prescribed exterior traces share the ORIGINAL interface flux and source axis.
// Only the opt-in entropy lane uses this exterior Riemann flux; the existing
// stationary compact-reservoir characteristic closure retains its semantics.
fn reservoir_fluxes_with_scheme<'a, const ENTROPY_FLUX: bool>(
    gas: &MixtureGas,
    states: &[f64],
    primitive: &[Primitive],
    reservoirs: ReservoirEnds<'_>,
    storage: &'a mut [[f64; MAX_COMPONENTS]; 2],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<[Option<EndpointFlux<'a>>; 2], Error> {
    let n = gas.species_count();
    let m = n + 2;
    let mut result = [None; 2];
    for (end, (reservoir, values)) in reservoirs.into_iter().zip(storage.iter_mut()).enumerate() {
        if let Some((outside, outside_primitive)) = reservoir {
            let i = if end == 0 { 0 } else { states.len() / m - 1 };
            let inside = cell(&states[i * m..(i + 1) * m], n);
            let inside_primitive =
                gas.decode_cell(inside, Some(primitive[i].temperature), cancelled)?;
            let data = if ENTROPY_FLUX {
                let mut exterior = [0.0; MAX_COMPONENTS];
                exterior[..n].copy_from_slice(outside.partial_densities);
                exterior[n] = outside.momentum;
                exterior[n + 1] = outside.energy;
                let interior = &states[i * m..(i + 1) * m];
                if end == 0 {
                    gas.interface_entropy(
                        &exterior[..m],
                        outside_primitive,
                        interior,
                        inside_primitive,
                        &mut values[..m],
                        cancelled,
                    )?
                } else {
                    gas.interface_entropy(
                        interior,
                        inside_primitive,
                        &exterior[..m],
                        outside_primitive,
                        &mut values[..m],
                        cancelled,
                    )?
                }
            } else {
                gas.plenum_flux(
                    inside,
                    inside_primitive,
                    outside,
                    outside_primitive,
                    if end == 0 { -1.0 } else { 1.0 },
                    &mut values[..m],
                    cancelled,
                )?
            };
            result[end] = Some(EndpointFlux {
                values: &values[..m],
                data,
            });
        }
    }
    Ok(result)
}

#[derive(Clone, Copy)]
pub(super) struct Stage {
    pub(super) left: [f64; MAX_COMPONENTS],
    pub(super) right: [f64; MAX_COMPONENTS],
    pub(super) signal_rate: f64,
    pub(super) area_force: f64,
    pub(super) fallbacks: usize,
    pub(super) limited: usize,
}
#[allow(clippy::too_many_arguments)]
fn attempt(
    gas: &MixtureGas,
    states: &[f64],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    dt: f64,
    cfl: f64,
    reconstruction: Reconstruction,
    reservoirs: ReservoirEnds<'_>,
    work: &mut Workspace,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Stage, Stage), Error> {
    attempt_with_contact(
        gas,
        states,
        mesh,
        boundaries,
        dt,
        cfl,
        reconstruction,
        reservoirs,
        work,
        None,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
fn attempt_with_contact(
    gas: &MixtureGas,
    states: &[f64],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    dt: f64,
    cfl: f64,
    reconstruction: Reconstruction,
    reservoirs: ReservoirEnds<'_>,
    work: &mut Workspace,
    contact: Option<&mut ContactWorkspace>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Stage, Stage), Error> {
    attempt_with_scheme::<false>(
        gas,
        states,
        mesh,
        boundaries,
        dt,
        cfl,
        reconstruction,
        reservoirs,
        work,
        contact,
        None,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
fn attempt_with_scheme<const ENTROPY_FLUX: bool>(
    gas: &MixtureGas,
    states: &[f64],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    dt: f64,
    cfl: f64,
    reconstruction: Reconstruction,
    reservoirs: ReservoirEnds<'_>,
    work: &mut Workspace,
    contact: Option<&mut ContactWorkspace>,
    entropy: Option<&mut EntropyTracker>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Stage, Stage), Error> {
    attempt_with_gravity::<ENTROPY_FLUX>(
        gas,
        states,
        mesh,
        boundaries,
        dt,
        cfl,
        reconstruction,
        reservoirs,
        work,
        contact,
        entropy,
        None,
        cancelled,
    )
    .map(|(a, b, _)| (a, b))
}

#[allow(clippy::too_many_arguments)]
fn attempt_with_gravity<const ENTROPY_FLUX: bool>(
    gas: &MixtureGas,
    states: &[f64],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    dt: f64,
    cfl: f64,
    reconstruction: Reconstruction,
    reservoirs: ReservoirEnds<'_>,
    work: &mut Workspace,
    mut contact: Option<&mut ContactWorkspace>,
    mut entropy: Option<&mut EntropyTracker>,
    gravity: Option<&IsothermalMixtureGravity>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Stage, Stage, gravity::Exchange), Error> {
    let n = gas.species_count();
    let m = n + 2;
    let mut gravity_exchange = gravity::Exchange::default();
    let mut endpoint_storage = [[0.0; MAX_COMPONENTS]; 2];
    let ends = reservoir_fluxes_with_scheme::<ENTROPY_FLUX>(
        gas,
        states,
        &work.primitive,
        reservoirs,
        &mut endpoint_storage,
        cancelled,
    )?;
    let a = operator_core_with_gravity::<ENTROPY_FLUX>(
        gas,
        states,
        mesh,
        boundaries,
        reconstruction,
        &mut work.primitive,
        &mut work.slopes,
        &mut work.faces,
        &mut work.face_data,
        ends,
        None,
        contact.as_deref_mut().map(|workspace| (workspace, true)),
        gravity,
        cancelled,
    )?;
    check_cfl(a.signal_rate * dt, cfl)?;
    if let Some(account) = &mut entropy {
        account.begin_attempt(&work.primitive);
    }
    for (i, q) in states.chunks_exact(m).enumerate() {
        poll(cancelled)?;
        forward(
            q,
            i,
            dt,
            mesh,
            &work.primitive,
            &work.faces,
            &mut work.stage[i * m..(i + 1) * m],
            n,
        );
        let stage = &mut work.stage[i * m..(i + 1) * m];
        if let Some(reference) = gravity {
            reference.correct_forward(i, q, dt, &work.faces, stage, &mut gravity_exchange)?;
        }
        if let Some(workspace) = contact.as_deref_mut() {
            stage[n + 1] = workspace.project_energy(
                gas,
                i,
                &stage[..n],
                &stage[n..n + 1],
                stage[n + 1],
                mesh.volumes()[i],
                0.5,
                &mut *cancelled,
            )?;
        }
        if !gas.admissible(stage) {
            return Err(Error::Invalid(
                "first mixture RK stage outside source domain",
            ));
        }
    }
    let ends = reservoir_fluxes_with_scheme::<ENTROPY_FLUX>(
        gas,
        &work.stage,
        &work.primitive,
        reservoirs,
        &mut endpoint_storage,
        cancelled,
    )?;
    let b = operator_core_with_gravity::<ENTROPY_FLUX>(
        gas,
        &work.stage,
        mesh,
        boundaries,
        reconstruction,
        &mut work.primitive,
        &mut work.slopes,
        &mut work.faces,
        &mut work.face_data,
        ends,
        None,
        contact.as_deref_mut().map(|workspace| (workspace, false)),
        gravity,
        cancelled,
    )?;
    check_cfl(b.signal_rate * dt, cfl)?;
    let mut second = [0.0; MAX_COMPONENTS];
    for (i, q) in work.stage.chunks_exact(m).enumerate() {
        poll(cancelled)?;
        forward(
            q,
            i,
            dt,
            mesh,
            &work.primitive,
            &work.faces,
            &mut second[..m],
            n,
        );
        if let Some(reference) = gravity {
            reference.correct_forward(
                i,
                q,
                dt,
                &work.faces,
                &mut second[..m],
                &mut gravity_exchange,
            )?;
        }
        if let Some(workspace) = contact.as_deref_mut() {
            second[n + 1] = workspace.project_energy(
                gas,
                i,
                &second[..n],
                &second[n..n + 1],
                second[n + 1],
                mesh.volumes()[i],
                0.5,
                &mut *cancelled,
            )?;
        }
        if !gas.admissible(&second[..m]) {
            return Err(Error::Invalid(
                "second mixture RK stage outside source domain",
            ));
        }
        let candidate = &mut work.candidate[i * m..(i + 1) * m];
        for k in 0..m {
            candidate[k] = 0.5 * states[i * m + k] + 0.5 * second[k];
        }
        if let Some(workspace) = contact.as_deref_mut() {
            candidate[n + 1] = workspace.project_energy(
                gas,
                i,
                &candidate[..n],
                &candidate[n..n + 1],
                candidate[n + 1],
                mesh.volumes()[i],
                1.0,
                &mut *cancelled,
            )?;
        }
        let accepted = gas.decode(candidate, Some(work.primitive[i].temperature), cancelled)?;
        if let Some(account) = &mut entropy {
            account.candidate_cell(
                gas,
                i,
                &states[i * m..(i + 1) * m],
                candidate,
                accepted.temperature,
                mesh.volumes()[i],
                cancelled,
            )?;
        }
    }
    if let Some(account) = &mut entropy {
        account.admit_transport_step(
            gas,
            &a,
            &b,
            dt,
            [mesh.face_areas()[0], mesh.face_areas()[mesh.cell_count()]],
            cancelled,
        )?;
    }
    Ok((a, b, gravity_exchange))
}
fn check_cfl(observed: f64, maximum: f64) -> Result<(), Error> {
    if !observed.is_finite() || observed > maximum * (1.0 + 64.0 * f64::EPSILON) {
        Err(Error::CflExceeded { observed, maximum })
    } else {
        Ok(())
    }
}

// Reconstruct Yi, rho, velocity and pressure, with one common composition
// limiter. The stored cell averages remain the original conserved species.
// A uniform inert or linear elemental fraction must stay uniform through a
// density wave; separately limiting partial densities does not preserve that.
#[allow(clippy::too_many_arguments)]
pub(super) fn operator(
    gas: &MixtureGas,
    states: &[f64],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    reconstruction: Reconstruction,
    primitive: &mut [Primitive],
    slopes: &mut [f64],
    faces: &mut [f64],
    face_data: &mut [Face],
    endpoint_fluxes: [Option<EndpointFlux<'_>>; 2],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Stage, Error> {
    operator_with_face_motion(
        gas,
        states,
        mesh,
        boundaries,
        reconstruction,
        primitive,
        slopes,
        faces,
        face_data,
        endpoint_fluxes,
        None,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn operator_with_face_motion(
    gas: &MixtureGas,
    states: &[f64],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    reconstruction: Reconstruction,
    primitive: &mut [Primitive],
    slopes: &mut [f64],
    faces: &mut [f64],
    face_data: &mut [Face],
    endpoint_fluxes: [Option<EndpointFlux<'_>>; 2],
    face_velocity: Option<&[f64]>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Stage, Error> {
    operator_core(
        gas,
        states,
        mesh,
        boundaries,
        reconstruction,
        primitive,
        slopes,
        faces,
        face_data,
        endpoint_fluxes,
        face_velocity,
        None,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn operator_core(
    gas: &MixtureGas,
    states: &[f64],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    reconstruction: Reconstruction,
    primitive: &mut [Primitive],
    slopes: &mut [f64],
    faces: &mut [f64],
    face_data: &mut [Face],
    endpoint_fluxes: [Option<EndpointFlux<'_>>; 2],
    face_velocity: Option<&[f64]>,
    contact: Option<(&mut ContactWorkspace, bool)>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Stage, Error> {
    operator_core_with_scheme::<false>(
        gas,
        states,
        mesh,
        boundaries,
        reconstruction,
        primitive,
        slopes,
        faces,
        face_data,
        endpoint_fluxes,
        face_velocity,
        contact,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
fn operator_core_with_scheme<const ENTROPY_FLUX: bool>(
    gas: &MixtureGas,
    states: &[f64],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    reconstruction: Reconstruction,
    primitive: &mut [Primitive],
    slopes: &mut [f64],
    faces: &mut [f64],
    face_data: &mut [Face],
    endpoint_fluxes: [Option<EndpointFlux<'_>>; 2],
    face_velocity: Option<&[f64]>,
    contact: Option<(&mut ContactWorkspace, bool)>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Stage, Error> {
    operator_core_with_gravity::<ENTROPY_FLUX>(
        gas,
        states,
        mesh,
        boundaries,
        reconstruction,
        primitive,
        slopes,
        faces,
        face_data,
        endpoint_fluxes,
        face_velocity,
        contact,
        None,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
fn operator_core_with_gravity<const ENTROPY_FLUX: bool>(
    gas: &MixtureGas,
    states: &[f64],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    reconstruction: Reconstruction,
    primitive: &mut [Primitive],
    slopes: &mut [f64],
    faces: &mut [f64],
    face_data: &mut [Face],
    endpoint_fluxes: [Option<EndpointFlux<'_>>; 2],
    face_velocity: Option<&[f64]>,
    mut contact: Option<(&mut ContactWorkspace, bool)>,
    gravity: Option<&IsothermalMixtureGravity>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Stage, Error> {
    let n = gas.species_count();
    let m = n + 2;
    let primitive_width = n + 3;
    let count = mesh.cell_count();
    for (i, q) in states.chunks_exact(m).enumerate() {
        primitive[i] = if let Some(reference) = gravity {
            reference.primitive(i, q, primitive[i].temperature, cancelled)?
        } else {
            gas.decode(q, Some(primitive[i].temperature), cancelled)?
        };
    }
    if let Some((workspace, first_stage)) = contact.as_mut() {
        for (i, p) in primitive.iter().enumerate() {
            poll(cancelled)?;
            workspace.set_reference(
                i,
                p.pressure,
                [p.velocity, 0.0, 0.0],
                p.sound_speed,
                *first_stage,
            )?;
        }
        if boundaries != Boundaries::Periodic {
            workspace.exclude(0)?;
            workspace.exclude(count - 1)?;
        }
    }
    slopes.fill(0.0);
    let value = |i: usize, k: usize| {
        if k < n {
            let fraction = states[i * m + k] / primitive[i].density;
            gravity.map_or(fraction, |reference| {
                reference.composition_value(i, k, fraction)
            })
        } else if k == n {
            gravity.map_or(primitive[i].density, |reference| {
                reference.relative_density(i, primitive[i].density)
            })
        } else if k == n + 1 {
            primitive[i].velocity
        } else {
            gravity.map_or(primitive[i].pressure, |reference| {
                reference.relative_pressure(i, primitive[i].pressure)
            })
        }
    };
    let center =
        |i: usize| mesh.positions()[i] + 0.5 * (mesh.positions()[i + 1] - mesh.positions()[i]);
    let mut limited = 0;
    let mut trial = [0.0; MAX_COMPONENTS + 1];
    let mut densities = [0.0; MAX_SPECIES];
    let mut out = [0.0; MAX_COMPONENTS];
    for i in 0..count {
        poll(cancelled)?;
        if reconstruction == Reconstruction::FirstOrder {
            continue;
        }
        let (prev, next) = if boundaries == Boundaries::Periodic {
            ((i + count - 1) % count, (i + 1) % count)
        } else if i == 0 || i + 1 == count {
            continue;
        } else {
            (i - 1, i + 1)
        };
        if gravity.is_some_and(|reference| {
            [prev, i, next]
                .into_iter()
                .all(|cell| reference.is_reference_cell(cell, &states[cell * m..(cell + 1) * m]))
        }) {
            // Exact equilibrium has no perturbation slope. In particular,
            // density-dependent division roundoff in a constant mass fraction
            // must not create a composition wave in an unchanged atmosphere.
            continue;
        }
        let length = mesh.positions()[count] - mesh.positions()[0];
        let x = center(i);
        let xl = center(prev) - if i == 0 { length } else { 0.0 };
        let xr = center(next) + if i + 1 == count { length } else { 0.0 };
        let width = mesh.positions()[i + 1] - mesh.positions()[i];
        let row = &mut slopes[i * primitive_width..(i + 1) * primitive_width];
        let factors = [width / (x - xl), width / (xr - xl), width / (xr - x)];
        super::reconstruction::slopes_with_geometry(
            &states[prev * m..prev * m + n],
            &states[i * m..i * m + n],
            &states[next * m..next * m + n],
            factors,
            &mut row[..n],
        )?;
        if let Some(reference) = gravity {
            reference.subtract_reference_slopes([prev, i, next], factors, &mut row[..n])?;
        }
        for k in n..primitive_width {
            let (a, b, c) = (value(prev, k), value(i, k), value(next, k));
            row[k] = minmod(
                2.0 * (b - a) / (x - xl),
                (c - a) / (xr - xl),
                2.0 * (c - b) / (xr - x),
            ) * width;
        }
        let mut scale = 1.0;
        let mut valid = false;
        for reduction in 0..=12 {
            valid = true;
            for sign in [-0.5, 0.5] {
                for k in 0..primitive_width {
                    trial[k] = value(i, k) + sign * scale * row[k];
                }
                let admitted = if let Some(reference) = gravity {
                    reference.reconstruct_values(
                        if sign < 0.0 { i } else { i + 1 },
                        &trial[..primitive_width],
                        &states[i * m..i * m + n],
                        &mut out[..m],
                    )
                } else {
                    for k in 0..n {
                        densities[k] = trial[n] * trial[k];
                    }
                    gas.state_at(&densities[..n], trial[n + 1], trial[n + 2], &mut out[..m])
                };
                if !positive(trial[n]) || admitted.is_err() {
                    valid = false;
                    break;
                }
            }
            if valid {
                break;
            }
            if reduction == 0 {
                limited += 1;
            }
            scale *= 0.5;
        }
        for value in row {
            *value = if valid { scale * *value } else { 0.0 };
        }
    }
    let reconstruct = |i: usize, sign: f64, target: &mut [f64]| -> Result<Primitive, Error> {
        let row = &slopes[i * primitive_width..(i + 1) * primitive_width];
        if let Some(reference) = gravity {
            let face = if sign < 0.0 { i } else { i + 1 };
            if row.iter().all(|x| *x == 0.0) {
                return reference.reconstruct(
                    i,
                    face,
                    &states[i * m..(i + 1) * m],
                    primitive[i],
                    target,
                );
            }
            let mut values = [0.0; MAX_COMPONENTS + 1];
            for k in 0..primitive_width {
                values[k] = value(i, k) + sign * row[k];
            }
            return reference.reconstruct_values(
                face,
                &values[..primitive_width],
                &states[i * m..i * m + n],
                target,
            );
        }
        if row.iter().all(|x| *x == 0.0) {
            target.copy_from_slice(&states[i * m..(i + 1) * m]);
            return Ok(primitive[i]);
        }
        let mut densities = [0.0; MAX_SPECIES];
        let density = value(i, n) + sign * row[n];
        if !positive(density) {
            return Err(Error::Invalid("reconstructed mixture density"));
        }
        for k in 0..n {
            densities[k] = density * (value(i, k) + sign * row[k]);
        }
        gas.state_at(
            &densities[..n],
            value(i, n + 1) + sign * row[n + 1],
            value(i, n + 2) + sign * row[n + 2],
            target,
        )
    };
    let mut left = [0.0; MAX_COMPONENTS];
    let mut right = [0.0; MAX_COMPONENTS];
    let mut fallbacks = 0;
    for face in 0..=count {
        poll(cancelled)?;
        if face == 0 || face == count {
            if let Some(flux) = endpoint_fluxes[usize::from(face == count)] {
                if boundaries == Boundaries::Periodic
                    || flux.values.len() != m
                    || !positive(flux.data.signal_speed)
                    || !flux.values.iter().all(|x| x.is_finite())
                {
                    return Err(Error::Invalid("invalid physical mixture endpoint flux"));
                }
                faces[face * m..(face + 1) * m].copy_from_slice(flux.values);
                face_data[face] = flux.data;
                fallbacks += usize::from(flux.data.used_hll_fallback);
                continue;
            }
            if let Boundaries::Ends {
                left: lower,
                right: upper,
            } = boundaries
            {
                if let Boundary::PressureOutlet { pressure_pa } =
                    if face == 0 { lower } else { upper }
                {
                    let inner = reconstruct(
                        if face == 0 { 0 } else { count - 1 },
                        if face == 0 { -0.5 } else { 0.5 },
                        &mut left[..m],
                    )?;
                    face_data[face] = gas.pressure_outlet_admitted_flux(
                        &left[..n],
                        inner,
                        if face == 0 { -1.0 } else { 1.0 },
                        pressure_pa,
                        &mut faces[face * m..(face + 1) * m],
                        cancelled,
                    )?;
                    continue;
                }
                if let Boundary::CharacteristicOutlet {
                    pressure_pa,
                    velocity_m_per_s,
                } = if face == 0 { lower } else { upper }
                {
                    let inner = reconstruct(
                        if face == 0 { 0 } else { count - 1 },
                        if face == 0 { -0.5 } else { 0.5 },
                        &mut left[..m],
                    )?;
                    face_data[face] = gas.characteristic_outlet_admitted_flux(
                        &left[..n],
                        inner,
                        if face == 0 { -1.0 } else { 1.0 },
                        pressure_pa,
                        velocity_m_per_s,
                        &mut faces[face * m..(face + 1) * m],
                        cancelled,
                    )?;
                    continue;
                }
            }
        }
        if face == count && boundaries == Boundaries::Periodic {
            let (prefix, suffix) = faces.split_at_mut(count * m);
            suffix[..m].copy_from_slice(&prefix[..m]);
            face_data[count] = face_data[0];
            continue;
        }
        let (pl, pr, wall) = if face == 0 || face == count {
            match boundaries {
                Boundaries::Periodic => (
                    reconstruct(count - 1, 0.5, &mut left[..m])?,
                    reconstruct(0, -0.5, &mut right[..m])?,
                    false,
                ),
                Boundaries::Ends {
                    left: lb,
                    right: rb,
                } => {
                    let i = if face == 0 { 0 } else { count - 1 };
                    let sign = if face == 0 { -0.5 } else { 0.5 };
                    let inner = reconstruct(i, sign, &mut left[..m])?;
                    right[..m].copy_from_slice(&left[..m]);
                    let wall = if face == 0 { lb } else { rb } == Boundary::Reflecting;
                    (inner, inner, wall)
                }
            }
        } else {
            (
                reconstruct(face - 1, 0.5, &mut left[..m])?,
                reconstruct(face, -0.5, &mut right[..m])?,
                false,
            )
        };
        let flux = &mut faces[face * m..(face + 1) * m];
        let data = if wall {
            let normal = if face == 0 { -1.0 } else { 1.0 };
            if let Some(velocity) = face_velocity {
                gas.moving_wall_flux(
                    cell(&left[..m], n),
                    pl,
                    normal,
                    velocity[face],
                    flux,
                    cancelled,
                )?
            } else {
                gas.wall_flux(cell(&left[..m], n), pl, normal, flux, cancelled)?
            }
        } else if let Some(velocity) = face_velocity {
            gas.moving_interface(
                &left[..m],
                pl,
                &right[..m],
                pr,
                velocity[face],
                flux,
                cancelled,
            )?
        } else if ENTROPY_FLUX {
            gas.interface_entropy(&left[..m], pl, &right[..m], pr, flux, cancelled)?
        } else {
            gas.interface(&left[..m], pl, &right[..m], pr, flux, cancelled)?
        };
        fallbacks += usize::from(data.used_hll_fallback);
        face_data[face] = data;
        if let Some((workspace, _)) = contact.as_mut() {
            let recipients = if face == 0 && boundaries == Boundaries::Periodic {
                [Some(count - 1), Some(0)]
            } else {
                [face.checked_sub(1), (face < count).then_some(face)]
            };
            for i in recipients.into_iter().flatten() {
                workspace.observe_pair(
                    i,
                    pl.pressure,
                    [pl.velocity, 0.0, 0.0],
                    pr.pressure,
                    [pr.velocity, 0.0, 0.0],
                    data.used_hll_fallback,
                )?;
            }
        }
    }
    let mut signal_rate = 0.0_f64;
    let mut force = 0.0;
    let mut correction = 0.0;
    for i in 0..count {
        poll(cancelled)?;
        let rate = (0.5 * mesh.face_areas()[i] * face_data[i].signal_speed
            + 0.5 * mesh.face_areas()[i + 1] * face_data[i + 1].signal_speed)
            / mesh.volumes()[i];
        if !positive(rate) {
            return Err(Error::Invalid("unrepresentable mixture face CFL"));
        }
        signal_rate = signal_rate.max(rate);
        let term = primitive[i].pressure * (mesh.face_areas()[i + 1] - mesh.face_areas()[i]);
        let y = term - correction;
        let next = force + y;
        correction = (next - force) - y;
        force = next;
    }
    let mut lf = [0.0; MAX_COMPONENTS];
    let mut rf = [0.0; MAX_COMPONENTS];
    lf[..m].copy_from_slice(&faces[..m]);
    rf[..m].copy_from_slice(&faces[count * m..(count + 1) * m]);
    Ok(Stage {
        left: lf,
        right: rf,
        signal_rate,
        area_force: force,
        fallbacks,
        limited,
    })
}
fn minmod(a: f64, b: f64, c: f64) -> f64 {
    if a > 0.0 && b > 0.0 && c > 0.0 {
        a.min(b).min(c)
    } else if a < 0.0 && b < 0.0 && c < 0.0 {
        a.max(b).max(c)
    } else {
        0.0
    }
}
pub(super) fn forward(
    q: &[f64],
    i: usize,
    dt: f64,
    mesh: &Mesh1d,
    primitive: &[Primitive],
    faces: &[f64],
    out: &mut [f64],
    n: usize,
) {
    let m = n + 2;
    let al = mesh.face_areas()[i];
    let ar = mesh.face_areas()[i + 1];
    let ratio = dt / mesh.volumes()[i];
    for k in 0..m {
        let pressure = if k == n { primitive[i].pressure } else { 0.0 };
        out[k] = q[k]
            + ratio
                * (al * (faces[i * m + k] - pressure) - ar * (faces[(i + 1) * m + k] - pressure));
    }
}
pub(super) fn totals(
    states: &[f64],
    volumes: &[f64],
    n: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Totals, Error> {
    let m = n + 2;
    let mut values = [0.0; MAX_COMPONENTS];
    let mut corrections = [0.0; MAX_COMPONENTS];
    for (i, q) in states.chunks_exact(m).enumerate() {
        poll(cancelled)?;
        for k in 0..m {
            let y = q[k] * volumes[i] - corrections[k];
            let next = values[k] + y;
            corrections[k] = (next - values[k]) - y;
            values[k] = next;
        }
    }
    if !values[..m].iter().all(|x| x.is_finite()) {
        return Err(Error::Invalid("non-finite extensive mixture state"));
    }
    Ok(Totals::from_values(&values[..m], n))
}

#[cfg(test)]
#[path = "reservoir_boundary_tests.rs"]
mod reservoir_boundary_tests;
