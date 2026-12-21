use super::hydrostatic::HydrostaticBalance;
use super::{Conserved, Error, FaceFlux, FrozenGas, Mesh1d, Primitive, allocated, poll, positive};
use crate::body_force::{BodyForce, ForceChange, ForceControl};
use fs_qty::{Length, Time};

pub(super) mod forcing;
mod junction;
mod team;
use junction::StepSet;
pub use team::{CELL_SOURCE_BLOCK_LEN, CellSourceBlock, MAX_EULER_WORKERS};
use team::EulerTeam;

/// Physical boundary on one end of a stationary interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Boundary {
    /// Zero-gradient ghost state. This is not a nonreflecting subsonic outlet.
    Transmissive,
    /// Stationary impermeable adiabatic wall, with exactly zero mass/energy flux.
    Reflecting,
    /// Nonnegative absolute static backpressure [Pa] at a stationary open end.
    /// The source-owned outgoing shock/rarefaction selects the face state,
    /// including sonic discharge and departing supersonic characteristics.
    /// Backflow refuses because pressure alone supplies no entering gas state.
    /// This boundary is not nonreflecting; use a reservoir when inflow is needed.
    /// Zero denotes exterior vacuum with an admitted positive-density sonic
    /// face; it does not supply internal vacuum or rarefied exterior dynamics.
    PressureOutlet { pressure_pa: f64 },
    /// Incoming acoustic characteristic relative to a mean pressure [Pa] and
    /// signed axial velocity [m/s]. Outgoing sound and entropy are taken from
    /// the interior, so the instantaneous face pressure may fluctuate. This
    /// passes smooth outgoing simple waves and entropy contacts; it does not
    /// assert nonreflection for shocks or entropy-gradient interactions.
    /// Reference and interior flow must point outward. See
    /// [`FrozenGas::characteristic_outlet_flux`] for sonic/source-path policy.
    CharacteristicOutlet {
        pressure_pa: f64,
        velocity_m_per_s: f64,
    },
    /// Fixed, stationary reservoir state in this gas owner's energy reference.
    /// Its pressure and temperature are stagnation conditions for inflow and
    /// its pressure is the backpressure for outflow. Momentum must be zero.
    /// A source-aware characteristic interface supplies the shared flux;
    /// this is not a zero-gradient or nonreflecting boundary.
    Reservoir(Conserved),
}

/// End conditions; a periodic face is computed once and shared bit-for-bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Boundaries {
    /// Both ends are the same periodic interface.
    Periodic,
    /// Independent physical left and right boundaries.
    Ends {
        /// Boundary at the smallest coordinate.
        left: Boundary,
        /// Boundary at the largest coordinate.
        right: Boundary,
    },
}

/// Spatial reconstruction admitted by this engineering baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reconstruction {
    /// Piecewise-constant conservative finite volumes.
    FirstOrder,
    /// Monotonized-central primitive slopes, reduced together to retain the source domain.
    Muscl,
}

/// Explicit per-step stability and retry budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepControl {
    /// Maximum face-speed CFL, in (0, 0.45]. Checked at both SSP RK stages.
    pub cfl: f64,
    /// Spatial order before an admissibility-triggered first-order retry.
    pub reconstruction: Reconstruction,
    /// Maximum halvings after the first attempt, in 0..=32.
    pub maximum_halvings: usize,
}
impl Default for StepControl {
    fn default() -> Self {
        Self {
            cfl: 0.4,
            reconstruction: Reconstruction::Muscl,
            maximum_halvings: 16,
        }
    }
}

/// Extensive integrals over the actual cross-sectional area and cell widths.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    /// Mass [kg].
    pub mass: f64,
    /// Axial momentum [kg m/s].
    pub momentum: f64,
    /// Referenced total energy [J]. Physical energy adds `gas.energy_reference()*mass`.
    pub energy: f64,
}
impl Totals {
    pub(super) fn from_array(v: [f64; 3]) -> Self {
        Self {
            mass: v[0],
            momentum: v[1],
            energy: v[2],
        }
    }
    pub(super) fn array(self) -> [f64; 3] {
        [self.mass, self.momentum, self.energy]
    }
    /// Recover the physical total energy with the original signed source reference.
    pub fn absolute_energy(self, gas: &FrozenGas) -> f64 {
        self.energy + gas.energy_reference() * self.mass
    }
}

/// Accepted single-step result. No stage or failed retry is published.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport {
    /// Actual elapsed time, at most the requested maximum [s].
    pub elapsed: Time,
    /// Maximum face-speed CFL across the two accepted stages.
    pub maximum_cfl: f64,
    /// Number of rejected and halved attempts before acceptance.
    pub halvings: usize,
    /// Number of accepted-stage interfaces that used HLL fallback.
    pub hll_fallback_faces: usize,
    /// Number of accepted-stage cells whose slope was reduced for source admission.
    pub limited_cells: usize,
    /// Whether retry changed the whole step to first-order spatial reconstruction.
    pub first_order_retry: bool,
    /// Original extensive state.
    pub before: Totals,
    /// Accepted extensive state.
    pub after: Totals,
    /// Area- and time-integrated left inflow minus right outflow, using both RK stages.
    pub boundary_change: Totals,
    /// Accepted left-face exchange, signed into this interval, using both RK stages.
    pub left_boundary_change: Totals,
    /// Accepted right-face exchange, signed into this interval, using both RK stages.
    pub right_boundary_change: Totals,
    /// Integrated p*dA/dx force on the gas [kg m/s]. Stationary walls do no work.
    pub area_momentum_impulse: f64,
    /// Integrated gravitational force [kg m/s], zero without an atmosphere.
    pub gravity_momentum_impulse: f64,
    /// Work by gravity on the gas [J], using the same transported mass flux.
    pub gravity_work: f64,
    /// Signed wall impulse on this branch's gas [kg m/s], in its own axial
    /// coordinate. The wall/drive receives the opposite impulse.
    pub wall_momentum_impulse: f64,
    /// Actual heat transferred into this branch's gas [J]. Drag converts kinetic
    /// to internal energy at fixed total energy and is not added to this term.
    pub wall_heat: f64,
    /// Mechanical work entering gas from prescribed sliding radial walls [J].
    /// End-wall pressure work, when present, remains in boundary_change.
    pub wall_work: f64,
    /// Held distributed body-force impulse/work, separate from gravity and walls.
    pub source_change: ForceChange,
    /// `after - before - boundary_change - geometric/gravitational/wall/body sources`.
    pub conservation_residual: Totals,
}

/// One SSP RK stage's end cells, offered to caller-owned end ports.
///
/// Boundary cells of a non-periodic interval are never reconstructed, so each
/// trace is exactly its cell average, resolved through the original source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortStage {
    /// 0: the predictor, on the accepted field at the step's start time;
    /// 1: the corrector, on the predicted field at the step's end time.
    pub stage: usize,
    /// Physical time the offered field represents [s].
    pub time: f64,
    /// Trial step duration [s]. A halved retry offers a smaller value.
    pub dt: f64,
    /// Cell at the smallest coordinate and its resolved primitive.
    pub left: (Conserved, Primitive),
    /// Cell at the largest coordinate and its resolved primitive.
    pub right: (Conserved, Primitive),
}

type NoPorts = fn(&PortStage) -> Result<[Option<FaceFlux>; 2], Error>;

pub(super) struct Workspace {
    pub(super) primitive: Vec<Primitive>,
    cached_primitive: Vec<Primitive>,
    cached_primitive_for: Vec<Conserved>,
    candidate_primitive: Vec<Primitive>,
    candidate_primitive_for: Vec<Conserved>,
    pub(super) slopes: Vec<[f64; 3]>,
    pub(super) faces: Vec<FaceFlux>,
    pub(super) stage: Vec<Conserved>,
    pub(super) candidate: Vec<Conserved>,
    /// Radius steps carrying a two-sided junction face; empty on every other mesh.
    steps: StepSet,
}

impl Workspace {
    #[cfg(test)]
    pub(super) fn invalidate_primitive_cache(&mut self) {
        for pf in &mut self.cached_primitive_for {
            *pf = Conserved::default();
        }
    }
}

#[inline]
fn conserved_bits_eq(a: Conserved, b: Conserved) -> bool {
    a.density.to_bits() == b.density.to_bits()
        && a.momentum.to_bits() == b.momentum.to_bits()
        && a.energy.to_bits() == b.energy.to_bits()
}

/// Quasi-one-dimensional finite-volume field of one frozen source-owned mixture.
///
/// Evolution conserves mass, axial momentum and total energy through shared face
/// fluxes. Spatial reconstruction is MUSCL; time integration is SSP RK2. Accepted
/// stages remain inside the declared NASA-9 temperature path, with positive density
/// and pressure. Refusal/cancellation preserves every cell and the original time.
/// Stationary workspace is allocated once at construction. The moving-wall
/// entry allocates its geometry scratch at first use and reuses it thereafter.
pub struct Euler1d {
    pub(super) gas: FrozenGas,
    pub(super) states: Vec<Conserved>,
    pub(super) mesh: Mesh1d,
    pub(super) boundaries: Boundaries,
    pub(super) time: f64,
    pub(super) work: Workspace,
    pub(super) hydrostatic: Option<HydrostaticBalance>,
    pub(super) moving: Option<super::moving::MovingWorkspace>,
    pub(super) body_force_stage: Option<Vec<Conserved>>,
    team: Option<EulerTeam>,
}

impl Euler1d {
    /// Construct a fixed-area mesh from validated conservative cell averages.
    /// `cross_section` is in m²; coordinates are `i*cell_width` plus a caller-owned origin.
    pub fn new(
        gas: FrozenGas,
        cell_width: Length,
        cross_section: f64,
        states: Vec<Conserved>,
        boundaries: Boundaries,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, Error> {
        poll(&mut cancelled)?;
        let mesh = Mesh1d::uniform(states.len(), cell_width, cross_section)?;
        Self::new_on_mesh(gas, mesh, states, boundaries, cancelled)
    }

    /// Construct on a stationary, possibly nonuniform and tapered mesh.
    /// Face areas and integrated cell volumes enter the same conservative
    /// operator; periodic ends must have identical physical area.
    pub fn new_on_mesh(
        gas: FrozenGas,
        mesh: Mesh1d,
        states: Vec<Conserved>,
        boundaries: Boundaries,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, Error> {
        poll(&mut cancelled)?;
        let n = states.len();
        if n != mesh.cell_count() {
            return Err(Error::Invalid("state count differs from physical mesh"));
        }
        if boundaries == Boundaries::Periodic && mesh.face_areas()[0] != mesh.face_areas()[n] {
            return Err(Error::Invalid(
                "periodic end faces must have identical physical area",
            ));
        }
        validate_reservoirs(&gas, boundaries, &mut cancelled)?;
        let mut primitive = allocated(n, Primitive::default())?;
        let mut cached_primitive = allocated(n, Primitive::default())?;
        let mut cached_primitive_for = allocated(n, Conserved::default())?;
        for (i, &state) in states.iter().enumerate() {
            let p = gas.decode(state, None, &mut cancelled)?;
            primitive[i] = p;
            cached_primitive[i] = p;
            cached_primitive_for[i] = state;
        }
        let work = Workspace {
            primitive,
            cached_primitive,
            cached_primitive_for,
            candidate_primitive: allocated(n, Primitive::default())?,
            candidate_primitive_for: allocated(n, Conserved::default())?,
            slopes: allocated(n, [0.0; 3])?,
            faces: allocated(n + 1, FaceFlux::default())?,
            stage: allocated(n, Conserved::default())?,
            candidate: allocated(n, Conserved::default())?,
            steps: StepSet::default(),
        };
        poll(&mut cancelled)?;
        Ok(Self {
            gas,
            states,
            mesh,
            boundaries,
            time: 0.0,
            work,
            hydrostatic: None,
            moving: None,
            body_force_stage: None,
            team: None,
        })
    }
    /// Construct on a stationary mesh with abrupt radius steps at interior faces.
    ///
    /// `steps` lists `(face, area_after)` in increasing face order. At such a face
    /// `mesh.face_areas()[face]` is the area the cell on the left sees and `area_after`
    /// the area the cell on the right sees, so no cell contains the step. The face flux
    /// is a stationary, adiabatic, isentropic area change between the two cells' wave
    /// curves of this source: mass and total enthalpy are conserved across the step,
    /// the pressure difference is the Bernoulli term of the isentrope, and in small
    /// signal it is the plane-wave transfer matrix of the step (equal pressure, equal
    /// volume flow). There is no friction or mixing loss: a Borda-Carnot expansion loss
    /// is a different closure. A junction with no admissible state refuses: its chord
    /// iteration does not converge, or lands within 0.1 percent of sonic. The momentum the
    /// annulus gives the gas is part of `StepReport::area_momentum_impulse`.
    ///
    /// Moving walls, body forces and a gravitational atmosphere refuse on a stepped
    /// solver. With no steps this is [`Self::new_on_mesh`].
    pub fn new_on_stepped_mesh(
        gas: FrozenGas,
        mesh: Mesh1d,
        steps: &[(usize, f64)],
        states: Vec<Conserved>,
        boundaries: Boundaries,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, Error> {
        let set = StepSet::new(&mesh, steps)?;
        let mut solver = Self::new_on_mesh(gas, mesh, states, boundaries, &mut cancelled)?;
        solver.work.steps = set;
        Ok(solver)
    }
    /// Original frozen-mixture EOS and source.
    pub const fn gas(&self) -> &FrozenGas {
        &self.gas
    }

    /// Configure the persistent worker team used for parallel gas and wall-source
    /// steps on stationary meshes. `1` runs strictly serially (the default);
    /// `2..=MAX_EULER_WORKERS` spawns `workers - 1` persistent worker threads
    /// whose output is bit-for-bit identical to the serial path.
    pub fn set_workers(&mut self, workers: usize) -> Result<(), Error> {
        if workers == 0 || workers > MAX_EULER_WORKERS {
            return Err(Error::Invalid("worker count must be in 1..=8"));
        }
        if workers == 1 {
            self.team = None;
            return Ok(());
        }
        if self.team.as_ref().is_some_and(|t| t.workers() == workers) {
            return Ok(());
        }
        self.team = Some(EulerTeam::new(
            workers,
            self.gas.clone(),
            self.mesh.clone(),
            self.work.steps.clone(),
        )?);
        Ok(())
    }

    /// Configured worker count (`1` for the default serial path, `2..=8` with
    /// a persistent worker team).
    pub const fn workers(&self) -> usize {
        match &self.team {
            Some(team) => team.workers(),
            None => 1,
        }
    }
    /// Physical end conditions used by this interval.
    pub const fn boundaries(&self) -> Boundaries {
        self.boundaries
    }
    /// Replace prescribed physical end conditions without advancing the field.
    /// Reservoirs remain fixed throughout each subsequent RK step. A caller
    /// may update them between accepted steps to supply a prescribed drive.
    /// Invalid source states or cancellation retain the previous boundaries.
    pub fn set_boundaries(
        &mut self,
        boundaries: Boundaries,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), Error> {
        poll(&mut cancelled)?;
        let areas = self.mesh.face_areas();
        if boundaries == Boundaries::Periodic && areas[0] != areas[self.states.len()] {
            return Err(Error::Invalid(
                "periodic end faces must have identical physical area",
            ));
        }
        validate_reservoirs(&self.gas, boundaries, &mut cancelled)?;
        if self.hydrostatic.is_some() && boundaries == Boundaries::Periodic {
            return Err(Error::Invalid(
                "a gravitational atmosphere needs physical end boundaries",
            ));
        }
        poll(&mut cancelled)?;
        self.boundaries = boundaries;
        Ok(())
    }
    /// Current conservative cell averages, all sharing the owner's energy reference.
    pub fn states(&self) -> &[Conserved] {
        &self.states
    }
    /// Accepted physical time.
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }
    /// Accepted geometry and integrated physical volumes, including accepted
    /// motion from [`Self::step_with_moving_walls`].
    pub const fn mesh(&self) -> &Mesh1d {
        &self.mesh
    }
    /// `(face, area seen by the cell on its right)` of every abrupt radius step built by
    /// [`Self::new_on_stepped_mesh`]; empty on every other solver. The area the cell on
    /// the left sees is `mesh().face_areas()[face]`.
    pub fn radius_steps(&self) -> Vec<(usize, f64)> {
        self.work.steps.steps()
    }
    /// Uniform mesh cell width [m], or None on a nonuniform mesh.
    pub fn cell_width(&self) -> Option<Length> {
        self.mesh.uniform_cell_width()
    }
    /// Uniform cross-sectional area [m²], or None in a variable-area mesh.
    pub const fn cross_section(&self) -> Option<f64> {
        self.mesh.uniform_cross_section()
    }
    /// Extensive conserved state, accumulated in canonical cell order with compensation.
    pub fn totals(&self) -> Totals {
        totals(&self.states, self.mesh.volumes(), &mut || false)
            .expect("an infallible cancellation callback cannot refuse")
    }

    /// Advance by one accepted step no greater than `maximum_duration`.
    ///
    /// Initial dt uses cell acoustic speeds; both stages check the actual face
    /// speeds. An inadmissible trial halves dt and uses first-order reconstruction.
    /// No density, pressure, temperature or energy is clipped. Exhausted retries,
    /// invalid source states, and cancellation leave the physical field unchanged.
    pub fn step(
        &mut self,
        maximum_duration: Time,
        controls: StepControl,
        cancelled: impl FnMut() -> bool,
    ) -> Result<StepReport, Error> {
        self.advance(
            maximum_duration,
            controls,
            None::<&mut NoPorts>,
            None,
            cancelled,
        )
    }

    /// [`Self::step`] whose end faces may be supplied by caller-owned ports.
    ///
    /// `ports` is called once per RK stage, before that stage's fluxes, with
    /// both end cells. Each `Some` flux replaces that end's declared boundary
    /// for the stage; `None` keeps it. Fluxes are per unit face area, along the
    /// increasing coordinate, like every interior face. The accepted step's end
    /// exchange is the stage average reported in [`StepReport`]. A port error
    /// is a refusal of the trial: it is retried like any other and, when the
    /// retries are exhausted, leaves the field and time unchanged. A port that
    /// keeps its own memory must therefore commit it only after acceptance.
    pub fn step_with_ports(
        &mut self,
        maximum_duration: Time,
        controls: StepControl,
        mut ports: impl FnMut(&PortStage) -> Result<[Option<FaceFlux>; 2], Error>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<StepReport, Error> {
        if self.boundaries == Boundaries::Periodic {
            return Err(Error::Invalid("end ports need a non-periodic interval"));
        }
        if self.hydrostatic.is_some() {
            return Err(Error::Invalid(
                "atmosphere end ports need a gravitational energy convention",
            ));
        }
        self.advance(
            maximum_duration,
            controls,
            Some(&mut ports),
            None,
            cancelled,
        )
    }

    /// Replace every cell average through a local, caller-owned source update
    /// between accepted steps (wall friction, wall heat exchange).
    ///
    /// `update(cell, average, primitive)` returns the new average. Every
    /// candidate is resolved through the original caloric law before any is
    /// published; a refusal or cancellation leaves the field unchanged. Time
    /// does not advance: the caller owns the duration the sources represent.
    pub fn apply_cell_sources(
        &mut self,
        mut update: impl FnMut(usize, Conserved, Primitive) -> Result<Conserved, Error>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), Error> {
        poll(&mut cancelled)?;
        for (i, &q) in self.states.iter().enumerate() {
            let p = if conserved_bits_eq(self.work.cached_primitive_for[i], q) {
                poll(&mut cancelled)?;
                self.work.cached_primitive[i]
            } else {
                let p = self.gas.decode(
                    q,
                    Some(self.work.primitive[i].temperature),
                    &mut cancelled,
                )?;
                self.work.primitive[i] = p;
                self.work.cached_primitive[i] = p;
                self.work.cached_primitive_for[i] = q;
                p
            };
            let next = update(i, q, p)?;
            if !self.gas.admissible_state(next) {
                return Err(Error::Invalid("cell source left the source domain"));
            }
            self.work.candidate_primitive[i] =
                self.gas.decode(next, Some(p.temperature), &mut cancelled)?;
            self.work.candidate_primitive_for[i] = next;
            self.work.candidate[i] = next;
        }
        poll(&mut cancelled)?;
        core::mem::swap(&mut self.states, &mut self.work.candidate);
        core::mem::swap(
            &mut self.work.cached_primitive,
            &mut self.work.candidate_primitive,
        );
        core::mem::swap(
            &mut self.work.cached_primitive_for,
            &mut self.work.candidate_primitive_for,
        );
        Ok(())
    }

    /// Replace every cell average through a block-parallel caller-owned source
    /// update between accepted steps (wall friction, wall heat exchange).
    ///
    /// When `workers() > 1` on a stationary, non-hydrostatic mesh with at least
    /// two blocks (`>= 2 * CELL_SOURCE_BLOCK_LEN` cells), the persistent worker
    /// team executes independent blocks concurrently and reduces errors and
    /// outputs in ascending cell order, matching [`Self::apply_cell_sources`]
    /// bit-for-bit. Otherwise runs the exact same block partition serially.
    pub fn apply_cell_sources_parallel(
        &mut self,
        source: std::sync::Arc<dyn CellSourceBlock>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), Error> {
        poll(&mut cancelled)?;
        let n = self.states.len();
        let use_team = self.team.is_some()
            && self.hydrostatic.is_none()
            && self.moving.is_none()
            && n >= CELL_SOURCE_BLOCK_LEN * 2;
        if use_team {
            let all_cached = self
                .states
                .iter()
                .zip(&self.work.cached_primitive_for)
                .all(|(&q, &pf)| conserved_bits_eq(pf, q));
            let prim_slice = if all_cached {
                &self.work.cached_primitive[..]
            } else {
                for (i, &q) in self.states.iter().enumerate() {
                    if conserved_bits_eq(self.work.cached_primitive_for[i], q) {
                        self.work.primitive[i] = self.work.cached_primitive[i];
                    }
                }
                &self.work.primitive[..]
            };
            let team = self.team.as_mut().expect("checked is_some");
            team.apply_cell_sources(
                &self.states,
                prim_slice,
                &self.work.cached_primitive_for,
                source,
                &mut self.work.candidate,
                &mut self.work.candidate_primitive,
                &mut self.work.candidate_primitive_for,
            )?;
            poll(&mut cancelled)?;
            core::mem::swap(&mut self.states, &mut self.work.candidate);
            core::mem::swap(
                &mut self.work.cached_primitive,
                &mut self.work.candidate_primitive,
            );
            core::mem::swap(
                &mut self.work.cached_primitive_for,
                &mut self.work.candidate_primitive_for,
            );
            return Ok(());
        }

        let mut pre_prims = [Primitive::default(); CELL_SOURCE_BLOCK_LEN];
        let n_blocks = n.div_ceil(CELL_SOURCE_BLOCK_LEN);
        for b in 0..n_blocks {
            poll(&mut cancelled)?;
            let start = b * CELL_SOURCE_BLOCK_LEN;
            let end = (start + CELL_SOURCE_BLOCK_LEN).min(n);
            let len = end - start;
            for local in 0..len {
                let i = start + local;
                let q = self.states[i];
                let p = if conserved_bits_eq(self.work.cached_primitive_for[i], q) {
                    poll(&mut cancelled)?;
                    self.work.cached_primitive[i]
                } else {
                    let p = self.gas.decode(
                        q,
                        Some(self.work.primitive[i].temperature),
                        &mut cancelled,
                    )?;
                    self.work.primitive[i] = p;
                    self.work.cached_primitive[i] = p;
                    self.work.cached_primitive_for[i] = q;
                    p
                };
                pre_prims[local] = p;
            }
            source.update_block(
                b,
                start,
                &self.states[start..end],
                &pre_prims[..len],
                &mut self.work.candidate[start..end],
            )?;
            for local in 0..len {
                let i = start + local;
                let next = self.work.candidate[i];
                if !self.gas.admissible_state(next) {
                    return Err(Error::Invalid("cell source left the source domain"));
                }
                self.work.candidate_primitive[i] = self.gas.decode(
                    next,
                    Some(pre_prims[local].temperature),
                    &mut cancelled,
                )?;
                self.work.candidate_primitive_for[i] = next;
            }
        }
        poll(&mut cancelled)?;
        core::mem::swap(&mut self.states, &mut self.work.candidate);
        core::mem::swap(
            &mut self.work.cached_primitive,
            &mut self.work.candidate_primitive,
        );
        core::mem::swap(
            &mut self.work.cached_primitive_for,
            &mut self.work.candidate_primitive_for,
        );
        Ok(())
    }

    fn advance<P>(
        &mut self,
        maximum_duration: Time,
        controls: StepControl,
        mut ports: Option<&mut P>,
        forcing: Option<(BodyForce<'_>, ForceControl)>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<StepReport, Error>
    where
        P: FnMut(&PortStage) -> Result<[Option<FaceFlux>; 2], Error>,
    {
        poll(&mut cancelled)?;
        if !positive(maximum_duration.value())
            || !positive(controls.cfl)
            || controls.cfl > 0.45
            || controls.maximum_halvings > 32
        {
            return Err(Error::Invalid("time step, CFL or retry controls"));
        }
        if forcing.is_some() && !self.work.steps.is_empty() {
            return Err(Error::Invalid(
                "a body force on a stepped mesh is not admitted",
            ));
        }
        let mut signal_rate = 0.0_f64;
        for (i, &state) in self.states.iter().enumerate() {
            let p = if let Some(balance) =
                self.hydrostatic.as_ref().filter(|b| b.cells[i].0 == state)
            {
                poll(&mut cancelled)?;
                balance.cells[i].1
            } else if conserved_bits_eq(self.work.cached_primitive_for[i], state) {
                poll(&mut cancelled)?;
                self.work.cached_primitive[i]
            } else {
                let p = self.gas.decode(
                    state,
                    Some(self.work.primitive[i].temperature),
                    &mut cancelled,
                )?;
                self.work.cached_primitive[i] = p;
                self.work.cached_primitive_for[i] = state;
                p
            };
            self.work.primitive[i] = p;
            let area = 0.5 * self.work.steps.left_area(i, self.mesh.face_areas()[i])
                + 0.5 * self.mesh.face_areas()[i + 1];
            let rate = (p.velocity.abs() + p.sound_speed) * (area / self.mesh.volumes()[i]);
            signal_rate = signal_rate.max(rate);
        }
        // Reserve ten percent for reconstructed/stage signal-speed growth;
        // the actual face CFL still decides admission at both stages.
        let mut dt = maximum_duration
            .value()
            .min((0.9 * controls.cfl) / signal_rate);
        let before = totals(&self.states, self.mesh.volumes(), &mut cancelled)?;
        let mut last = Error::Invalid("no admissible time increment");
        let mut first_order_retry = false;
        for halvings in 0..=controls.maximum_halvings {
            poll(&mut cancelled)?;
            if !positive(dt)
                || !positive(self.time + dt - self.time)
                || !(self.time + dt).is_finite()
            {
                return Err(Error::Invalid(
                    "time step cannot advance the represented clock",
                ));
            }
            let reconstruction = if first_order_retry {
                Reconstruction::FirstOrder
            } else {
                controls.reconstruction
            };
            let result = if let Some((force, force_controls)) = forcing {
                forcing::attempt(
                    &self.gas,
                    &self.states,
                    &self.mesh,
                    self.boundaries,
                    [self.time, dt],
                    controls.cfl,
                    reconstruction,
                    self.hydrostatic.as_ref(),
                    &mut self.work,
                    self.body_force_stage
                        .as_mut()
                        .expect("body-force scratch admitted"),
                    force,
                    force_controls,
                    ports.as_deref_mut(),
                    &mut cancelled,
                )
            } else {
                let active_team = if self.hydrostatic.is_none()
                    && self.moving.is_none()
                    && self.states.len() >= CELL_SOURCE_BLOCK_LEN * 2
                {
                    self.team.as_mut()
                } else {
                    None
                };
                attempt(
                    &self.gas,
                    &self.states,
                    &self.mesh,
                    self.boundaries,
                    [self.time, dt],
                    controls.cfl,
                    reconstruction,
                    self.hydrostatic.as_ref(),
                    &mut self.work,
                    active_team,
                    ports.as_deref_mut(),
                    &mut cancelled,
                )
                .map(|(a, b)| (a, b, ForceChange::default(), 0.0))
            };
            match result {
                Ok((a, b, source_change, source_signal_rate)) => {
                    let after = totals(&self.work.candidate, self.mesh.volumes(), &mut cancelled)?;
                    let factor = 0.5 * dt;
                    let left_area = self.mesh.face_areas()[0];
                    let right_area = self.mesh.face_areas()[self.states.len()];
                    let boundary = Totals::from_array(core::array::from_fn(|k| {
                        factor
                            * (left_area * (a.left.array()[k] + b.left.array()[k])
                                - right_area * (a.right.array()[k] + b.right.array()[k]))
                    }));
                    let left_boundary_change = Totals::from_array(core::array::from_fn(|k| {
                        factor * left_area * (a.left.array()[k] + b.left.array()[k])
                    }));
                    let right_boundary_change = Totals::from_array(core::array::from_fn(|k| {
                        -factor * right_area * (a.right.array()[k] + b.right.array()[k])
                    }));
                    let area_momentum_impulse = factor * (a.area_force + b.area_force);
                    let gravity_momentum_impulse = factor * (a.gravity_force + b.gravity_force);
                    let gravity_work = factor * (a.gravity_power + b.gravity_power);
                    let residual = Totals::from_array(core::array::from_fn(|k| {
                        after.array()[k]
                            - before.array()[k]
                            - boundary.array()[k]
                            - match k {
                                1 => {
                                    area_momentum_impulse
                                        + gravity_momentum_impulse
                                        + source_change.impulse
                                }
                                2 => gravity_work + source_change.work,
                                _ => 0.0,
                            }
                    }));
                    if !after
                        .array()
                        .iter()
                        .chain(&boundary.array())
                        .chain(&left_boundary_change.array())
                        .chain(&right_boundary_change.array())
                        .chain(&residual.array())
                        .all(|x| x.is_finite())
                    {
                        return Err(Error::Invalid("non-finite extensive balance"));
                    }
                    poll(&mut cancelled)?;
                    core::mem::swap(&mut self.states, &mut self.work.candidate);
                    if forcing.is_none() {
                        core::mem::swap(
                            &mut self.work.cached_primitive,
                            &mut self.work.candidate_primitive,
                        );
                        core::mem::swap(
                            &mut self.work.cached_primitive_for,
                            &mut self.work.candidate_primitive_for,
                        );
                    }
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
                        boundary_change: boundary,
                        left_boundary_change,
                        right_boundary_change,
                        area_momentum_impulse,
                        gravity_momentum_impulse,
                        gravity_work,
                        wall_momentum_impulse: 0.0,
                        wall_heat: 0.0,
                        wall_work: 0.0,
                        source_change,
                        conservation_residual: residual,
                    });
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(error) => {
                    // A CFL-only refusal changes dt, not the spatial scheme.
                    // Smooth reconstructed waves must retain MUSCL accuracy.
                    if !matches!(error, Error::CflExceeded { .. }) {
                        first_order_retry = true;
                    }
                    last = error;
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

#[derive(Clone, Copy)]
pub(super) struct Stage {
    pub(super) left: FaceFlux,
    pub(super) right: FaceFlux,
    pub(super) signal_rate: f64,
    pub(super) area_force: f64,
    pub(super) gravity_force: f64,
    pub(super) gravity_power: f64,
    pub(super) fallbacks: usize,
    pub(super) limited: usize,
}

#[allow(clippy::too_many_arguments)]
fn attempt<P>(
    gas: &FrozenGas,
    states: &[Conserved],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    [time, dt]: [f64; 2],
    cfl: f64,
    reconstruction: Reconstruction,
    hydrostatic: Option<&HydrostaticBalance>,
    work: &mut Workspace,
    mut team: Option<&mut EulerTeam>,
    mut ports: Option<&mut P>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Stage, Stage), Error>
where
    P: FnMut(&PortStage) -> Result<[Option<FaceFlux>; 2], Error>,
{
    let ends = offer(
        gas,
        states,
        [time, dt],
        0,
        &work.primitive,
        &work.cached_primitive,
        &work.cached_primitive_for,
        ports.as_deref_mut(),
        cancelled,
    )?;
    let a = operator_stepped(
        gas,
        states,
        mesh,
        boundaries,
        reconstruction,
        hydrostatic,
        &mut work.primitive,
        Some((&work.cached_primitive, &work.cached_primitive_for)),
        &mut work.slopes,
        &mut work.faces,
        ends,
        None,
        &mut work.steps,
        team.as_deref_mut(),
        cancelled,
    )?;
    if a.signal_rate * dt > cfl * (1.0 + 64.0 * f64::EPSILON) {
        return Err(Error::CflExceeded {
            observed: a.signal_rate * dt,
            maximum: cfl,
        });
    }
    for (i, &q) in states.iter().enumerate() {
        poll(cancelled)?;
        work.stage[i] = forward_entering(
            q,
            i,
            dt,
            mesh,
            &work.primitive,
            &work.faces,
            hydrostatic,
            work.steps.entering(i),
        );
        if !gas.admissible_state(work.stage[i]) {
            return Err(Error::Invalid("first RK stage outside source domain"));
        }
    }
    let ends = offer(
        gas,
        &work.stage,
        [time + dt, dt],
        1,
        &work.primitive,
        &work.cached_primitive,
        &work.cached_primitive_for,
        ports,
        cancelled,
    )?;
    let b = operator_stepped(
        gas,
        &work.stage,
        mesh,
        boundaries,
        reconstruction,
        hydrostatic,
        &mut work.primitive,
        None,
        &mut work.slopes,
        &mut work.faces,
        ends,
        None,
        &mut work.steps,
        team.as_deref_mut(),
        cancelled,
    )?;
    if b.signal_rate * dt > cfl * (1.0 + 64.0 * f64::EPSILON) {
        return Err(Error::CflExceeded {
            observed: b.signal_rate * dt,
            maximum: cfl,
        });
    }
    if let Some(team) = team.filter(|_| hydrostatic.is_none() && states.len() >= CELL_SOURCE_BLOCK_LEN * 2) {
        poll(cancelled)?;
        team.finalize_candidates(
            states,
            &work.stage,
            &work.primitive,
            &work.faces,
            &work.steps,
            dt,
            &mut work.candidate,
            &mut work.candidate_primitive,
            &mut work.candidate_primitive_for,
        )?;
        poll(cancelled)?;
    } else {
        for (i, &q) in work.stage.iter().enumerate() {
            poll(cancelled)?;
            let second = forward_entering(
                q,
                i,
                dt,
                mesh,
                &work.primitive,
                &work.faces,
                hydrostatic,
                work.steps.entering(i),
            );
            if !gas.admissible_state(second) {
                return Err(Error::Invalid("second RK stage outside source domain"));
            }
            let candidate = Conserved::from_array(core::array::from_fn(|k| {
                0.5 * states[i].array()[k] + 0.5 * second.array()[k]
            }));
            // Exact reference states already carry the immutable source evaluation.
            // Every changed candidate receives the complete EOS admission.
            if let Some(balance) = hydrostatic.filter(|balance| balance.cells[i].0 == candidate) {
                work.candidate_primitive[i] = balance.cells[i].1;
                work.candidate_primitive_for[i] = candidate;
            } else {
                work.candidate_primitive[i] =
                    gas.decode(candidate, Some(work.primitive[i].temperature), cancelled)?;
                work.candidate_primitive_for[i] = candidate;
            }
            work.candidate[i] = candidate;
        }
    }
    Ok((a, b))
}

// The same guess the stage operator uses, so an offered trace is the exact
// average and primitive that operator would pair with a declared boundary.
#[allow(clippy::too_many_arguments)]
fn offer<P>(
    gas: &FrozenGas,
    states: &[Conserved],
    [time, dt]: [f64; 2],
    stage: usize,
    primitive: &[Primitive],
    cached_primitive: &[Primitive],
    cached_primitive_for: &[Conserved],
    ports: Option<&mut P>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<[Option<FaceFlux>; 2], Error>
where
    P: FnMut(&PortStage) -> Result<[Option<FaceFlux>; 2], Error>,
{
    let Some(port) = ports else {
        return Ok([None; 2]);
    };
    let n = states.len();
    let left = if conserved_bits_eq(cached_primitive_for[0], states[0]) {
        poll(cancelled)?;
        cached_primitive[0]
    } else {
        gas.decode(states[0], Some(primitive[0].temperature), cancelled)?
    };
    let right = if conserved_bits_eq(cached_primitive_for[n - 1], states[n - 1]) {
        poll(cancelled)?;
        cached_primitive[n - 1]
    } else {
        gas.decode(states[n - 1], Some(primitive[n - 1].temperature), cancelled)?
    };
    poll(cancelled)?;
    let ends = port(&PortStage {
        stage,
        time,
        dt,
        left: (states[0], left),
        right: (states[n - 1], right),
    })?;
    for flux in ends.iter().flatten() {
        if ![flux.mass, flux.momentum, flux.energy]
            .iter()
            .all(|x| x.is_finite())
            || !positive(flux.signal_speed)
        {
            return Err(Error::Invalid("end port flux or signal speed"));
        }
    }
    Ok(ends)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn operator(
    gas: &FrozenGas,
    states: &[Conserved],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    reconstruction: Reconstruction,
    hydrostatic: Option<&HydrostaticBalance>,
    primitive: &mut [Primitive],
    slopes: &mut [[f64; 3]],
    faces: &mut [FaceFlux],
    endpoint_overrides: [Option<FaceFlux>; 2],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Stage, Error> {
    operator_with_face_motion(
        gas,
        states,
        mesh,
        boundaries,
        reconstruction,
        hydrostatic,
        primitive,
        slopes,
        faces,
        endpoint_overrides,
        None,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn operator_with_face_motion(
    gas: &FrozenGas,
    states: &[Conserved],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    reconstruction: Reconstruction,
    hydrostatic: Option<&HydrostaticBalance>,
    primitive: &mut [Primitive],
    slopes: &mut [[f64; 3]],
    faces: &mut [FaceFlux],
    endpoint_overrides: [Option<FaceFlux>; 2],
    face_velocity: Option<&[f64]>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Stage, Error> {
    operator_stepped(
        gas,
        states,
        mesh,
        boundaries,
        reconstruction,
        hydrostatic,
        primitive,
        None,
        slopes,
        faces,
        endpoint_overrides,
        face_velocity,
        &mut StepSet::default(),
        None,
        cancelled,
    )
}

/// The stage operator; `steps` is empty on every mesh without a junction face, and then
/// every statement below is the plain operator.
#[allow(clippy::too_many_arguments)]
fn operator_stepped(
    gas: &FrozenGas,
    states: &[Conserved],
    mesh: &Mesh1d,
    boundaries: Boundaries,
    reconstruction: Reconstruction,
    hydrostatic: Option<&HydrostaticBalance>,
    primitive: &mut [Primitive],
    cached: Option<(&[Primitive], &[Conserved])>,
    slopes: &mut [[f64; 3]],
    faces: &mut [FaceFlux],
    endpoint_overrides: [Option<FaceFlux>; 2],
    face_velocity: Option<&[f64]>,
    steps: &mut StepSet,
    mut team: Option<&mut EulerTeam>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Stage, Error> {
    let n = states.len();
    let use_team = team.is_some()
        && hydrostatic.is_none()
        && face_velocity.is_none()
        && n >= CELL_SOURCE_BLOCK_LEN * 2;
    if let Some(team) = team.as_deref_mut().filter(|_| use_team) {
        let mut all_cached = false;
        if let Some((cp, cf)) = cached {
            all_cached = true;
            for i in 0..n {
                if conserved_bits_eq(cf[i], states[i]) {
                    primitive[i] = cp[i];
                } else {
                    all_cached = false;
                }
            }
        }
        if !all_cached {
            poll(cancelled)?;
            let cf_slice = cached.map(|(_, cf)| cf);
            team.decode_cells(states, primitive, cf_slice)?;
            poll(cancelled)?;
        }
    } else {
        for (i, &q) in states.iter().enumerate() {
            if let Some(balance) = hydrostatic.filter(|b| b.cells[i].0 == q) {
                poll(cancelled)?;
                primitive[i] = balance.cells[i].1;
            } else if let Some((cp, _cf)) = cached.filter(|(_, cf)| conserved_bits_eq(cf[i], q)) {
                poll(cancelled)?;
                primitive[i] = cp[i];
            } else {
                primitive[i] = gas.decode(q, Some(primitive[i].temperature), cancelled)?;
            }
        }
    }
    let values = |p: Primitive| [p.density, p.velocity, p.pressure];
    let deviations = |i: usize| {
        let value = values(primitive[i]);
        if let Some(balance) = hydrostatic {
            let reference = values(balance.cells[i].1);
            core::array::from_fn(|k| value[k] - reference[k])
        } else {
            value
        }
    };
    let trace_values = |i: usize, side: f64, slope: [f64; 3]| {
        let value = deviations(i);
        let reference = hydrostatic.map_or([0.0; 3], |balance| {
            values(balance.faces[i + usize::from(side > 0.0)].1)
        });
        core::array::from_fn::<_, 3, _>(|k| reference[k] + value[k] + side * slope[k])
    };
    let mut limited = 0;
    for i in 0..n {
        poll(cancelled)?;
        slopes[i] = [0.0; 3];
        if reconstruction == Reconstruction::FirstOrder {
            continue;
        }
        let (prev, next) = if boundaries == Boundaries::Periodic {
            ((i + n - 1) % n, (i + 1) % n)
        } else if i == 0 || i + 1 == n {
            continue;
        } else {
            (i - 1, i + 1)
        };
        let (mut a, b, mut c) = (deviations(prev), deviations(i), deviations(next));
        if !steps.is_empty() {
            // Across a radius step the velocity jumps by the area ratio at equal pressure and
            // volume flow: compare the neighbour's velocity as the volume flow this cell sees,
            // or the limiter reads the geometric jump as a discontinuity and drops to first order.
            a[1] *= steps.neighbour_scale(i, prev, mesh);
            c[1] *= steps.neighbour_scale(i, next, mesh);
        }
        let slope = core::array::from_fn(|k| {
            let x = mesh.center(i);
            let length = mesh.positions()[n] - mesh.positions()[0];
            let xl = mesh.center(prev) - if i == 0 { length } else { 0.0 };
            let xr = mesh.center(next) + if i + 1 == n { length } else { 0.0 };
            let width = mesh.width(i);
            minmod(
                2.0 * (b[k] - a[k]) / (x - xl),
                (c[k] - a[k]) / (xr - xl),
                2.0 * (c[k] - b[k]) / (xr - x),
            ) * width
        });
        let mut scale = 1.0;
        for reduction in 0..=12 {
            let valid = [-0.5, 0.5].into_iter().all(|side| {
                let [rho, u, p] = trace_values(i, side, slope.map(|s| scale * s));
                let t = (p / rho) / gas.gas_constant();
                positive(rho)
                    && positive(p)
                    && u.is_finite()
                    && (gas.domain().minimum_temperature..=gas.domain().maximum_temperature)
                        .contains(&t)
            });
            if valid {
                slopes[i] = slope.map(|x| scale * x);
                break;
            }
            if reduction == 0 {
                limited += 1;
            }
            scale *= 0.5;
        }
    }
    let reconstruct = |i: usize, sign: f64| {
        if let Some(balance) = hydrostatic {
            if slopes[i] == [0.0; 3] {
                return balance.end_trace(
                    gas,
                    states[i],
                    primitive[i],
                    i,
                    i + usize::from(sign > 0.0),
                );
            }
            let [rho, u, p] = trace_values(i, sign, slopes[i]);
            return gas.state_at(rho, u, p);
        }
        if slopes[i] == [0.0; 3] {
            return Ok((states[i], primitive[i]));
        }
        let p = values(primitive[i]);
        gas.state_at(
            p[0] + sign * slopes[i][0],
            p[1] + sign * slopes[i][1],
            p[2] + sign * slopes[i][2],
        )
    };
    let fallbacks = if let Some(team) = team.filter(|_| use_team) {
        poll(cancelled)?;
        let f = team.solve_faces(
            states,
            primitive,
            slopes,
            boundaries,
            endpoint_overrides,
            faces,
            steps,
        )?;
        poll(cancelled)?;
        f
    } else {
        let mut fallbacks = 0;
        for face in 0..=n {
            poll(cancelled)?;
            if face == 0 || face == n {
                if let Some(flux) = endpoint_overrides[usize::from(face == n)] {
                    fallbacks += usize::from(flux.used_hll_fallback);
                    faces[face] = flux;
                    continue;
                }
                if let Boundaries::Ends { left, right } = boundaries {
                    if let Boundary::PressureOutlet { pressure_pa } =
                        if face == 0 { left } else { right }
                    {
                        let inner = if face == 0 {
                            reconstruct(0, -0.5)?
                        } else {
                            reconstruct(n - 1, 0.5)?
                        };
                        let (state, signal) = gas.pressure_outlet_state(
                            inner.1,
                            if face == 0 { -1.0 } else { 1.0 },
                            pressure_pa,
                            cancelled,
                        )?;
                        faces[face] = gas.face_flux(state, signal)?;
                        continue;
                    }
                    if let Boundary::Reservoir(reservoir) = if face == 0 { left } else { right } {
                        let inner = if face == 0 {
                            reconstruct(0, -0.5)?
                        } else {
                            reconstruct(n - 1, 0.5)?
                        };
                        let exterior = gas.decode(reservoir, None, cancelled)?;
                        faces[face] = gas.plenum_flux(
                            inner.0,
                            inner.1,
                            reservoir,
                            exterior,
                            if face == 0 { -1.0 } else { 1.0 },
                            cancelled,
                        )?;
                        continue;
                    }
                    if let Boundary::CharacteristicOutlet {
                        pressure_pa,
                        velocity_m_per_s,
                    } = if face == 0 { left } else { right }
                    {
                        let inner = if face == 0 {
                            reconstruct(0, -0.5)?
                        } else {
                            reconstruct(n - 1, 0.5)?
                        };
                        let (state, signal) = gas.characteristic_outlet_state(
                            inner.1,
                            if face == 0 { -1.0 } else { 1.0 },
                            pressure_pa,
                            velocity_m_per_s,
                            cancelled,
                        )?;
                        faces[face] = gas.face_flux(state, signal)?;
                        continue;
                    }
                }
            }
            if face == n && boundaries == Boundaries::Periodic {
                faces[n] = faces[0];
                continue;
            }
            let (left, right, wall) = if face == 0 || face == n {
                match boundaries {
                    Boundaries::Periodic => {
                        (reconstruct(n - 1, 0.5)?, reconstruct(0, -0.5)?, false)
                    }
                    Boundaries::Ends { left, right } => {
                        let inner = if face == 0 {
                            reconstruct(0, -0.5)?
                        } else {
                            reconstruct(n - 1, 0.5)?
                        };
                        let boundary = if face == 0 { left } else { right };
                        let mut ghost = inner;
                        if boundary == Boundary::Reflecting {
                            ghost.0.momentum = -ghost.0.momentum;
                            ghost.1.velocity = -ghost.1.velocity;
                        }
                        if face == 0 {
                            (ghost, inner, boundary == Boundary::Reflecting)
                        } else {
                            (inner, ghost, boundary == Boundary::Reflecting)
                        }
                    }
                }
            } else {
                (reconstruct(face - 1, 0.5)?, reconstruct(face, -0.5)?, false)
            };
            if !steps.is_empty() {
                if face_velocity.is_some() {
                    return Err(Error::Invalid("moving faces on a stepped mesh"));
                }
                if let Some(flux) = steps.solve(
                    gas,
                    face,
                    left.1,
                    right.1,
                    mesh.face_areas()[face],
                    cancelled,
                )? {
                    faces[face] = flux;
                    continue;
                }
            }
            let flux = if wall {
                let (inside, normal) = if face == 0 {
                    (right, -1.0)
                } else {
                    (left, 1.0)
                };
                if let Some(velocity) = face_velocity {
                    gas.moving_wall_flux(inside.0, inside.1, normal, velocity[face], cancelled)?
                } else {
                    gas.wall_flux(inside.0, inside.1, normal, cancelled)?
                }
            } else if let Some(velocity) = face_velocity {
                gas.moving_interface(left.0, left.1, right.0, right.1, velocity[face], cancelled)?
            } else {
                gas.interface(left.0, left.1, right.0, right.1, cancelled)?
            };
            fallbacks += usize::from(flux.used_hll_fallback);
            faces[face] = flux;
        }
        fallbacks
    };
    let mut signal_rate = 0.0_f64;
    let mut area_force = 0.0;
    let mut compensation = 0.0;
    let mut gravity_force = 0.0;
    let mut gravity_power = 0.0;
    let mut gravity_compensation = [0.0; 2];
    for i in 0..n {
        poll(cancelled)?;
        // The area and signal speed the cell sees on its left: its own side of a step.
        let (left_area, left_signal) = steps.entering(i).map_or(
            (mesh.face_areas()[i], faces[i].signal_speed),
            |(area, flux)| (area, flux.signal_speed),
        );
        let rate = (0.5 * left_area * left_signal
            + 0.5 * mesh.face_areas()[i + 1] * faces[i + 1].signal_speed)
            / mesh.volumes()[i];
        if !positive(rate) {
            return Err(Error::Invalid("unrepresentable geometric face CFL"));
        }
        signal_rate = signal_rate.max(rate);
        let term = primitive[i].pressure * (mesh.face_areas()[i + 1] - left_area);
        let y = term - compensation;
        let next = area_force + y;
        compensation = (next - area_force) - y;
        area_force = next;
        if let Some(balance) = hydrostatic {
            let force = balance.force(i, states[i], mesh);
            let power = balance.power(i, mesh, faces);
            let y = force - gravity_compensation[0];
            let next = gravity_force + y;
            gravity_compensation[0] = (next - gravity_force) - y;
            gravity_force = next;
            let y = power - gravity_compensation[1];
            let next = gravity_power + y;
            gravity_compensation[1] = (next - gravity_power) - y;
            gravity_power = next;
        }
    }
    // The annulus of each radius step pushes on the gas with the difference of the two
    // sides' momentum fluxes; no cell's area source contains it.
    for jump in steps.impulses(faces, mesh) {
        let y = jump - compensation;
        let next = area_force + y;
        compensation = (next - area_force) - y;
        area_force = next;
    }
    Ok(Stage {
        left: faces[0],
        right: faces[n],
        signal_rate,
        area_force,
        gravity_force,
        gravity_power,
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
    q: Conserved,
    i: usize,
    dt: f64,
    mesh: &Mesh1d,
    primitive: &[Primitive],
    faces: &[FaceFlux],
    hydrostatic: Option<&HydrostaticBalance>,
) -> Conserved {
    forward_entering(q, i, dt, mesh, primitive, faces, hydrostatic, None)
}
/// [`forward`] for a cell whose left face is a radius step: `entering` is the area the cell
/// sees there and the flux it receives; `None` takes both from the shared face arrays.
#[allow(clippy::too_many_arguments)]
fn forward_entering(
    q: Conserved,
    i: usize,
    dt: f64,
    mesh: &Mesh1d,
    primitive: &[Primitive],
    faces: &[FaceFlux],
    hydrostatic: Option<&HydrostaticBalance>,
    entering: Option<(f64, FaceFlux)>,
) -> Conserved {
    let (al, left) = match entering {
        Some((area, flux)) => (area, flux.array()),
        None => (mesh.face_areas()[i], faces[i].array()),
    };
    let right = faces[i + 1].array();
    let ar = mesh.face_areas()[i + 1];
    let ratio = dt / mesh.volumes()[i];
    if let Some(balance) = hydrostatic {
        // Cancel the hydrostatic pressure traction before time scaling. The
        // perturbation source is the physical rho*g minus its reference value.
        return Conserved {
            density: q.density + ratio * (al * left[0] - ar * right[0]),
            momentum: q.momentum
                + ratio
                    * (al * (left[1] - balance.faces[i].1.pressure)
                        - ar * (right[1] - balance.faces[i + 1].1.pressure)
                        + balance.perturbation_force(i, q, mesh)),
            energy: q.energy
                + ratio * (al * left[2] - ar * right[2] + balance.power(i, mesh, faces)),
        };
    }
    Conserved::from_array(super::geometry::balance::pressure_balanced_update(
        q.array(),
        ratio,
        [al, ar],
        [left, right],
        primitive[i].pressure,
    ))
}
pub(super) fn totals(
    states: &[Conserved],
    volumes: &[f64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Totals, Error> {
    let mut sum = [0.0; 3];
    let mut compensation = [0.0; 3];
    for (i, (q, &volume)) in states.iter().zip(volumes).enumerate() {
        if i % 64 == 0 {
            poll(cancelled)?;
        }
        for k in 0..3 {
            let y = q.array()[k] * volume - compensation[k];
            let next = sum[k] + y;
            compensation[k] = (next - sum[k]) - y;
            sum[k] = next;
        }
    }
    Ok(Totals::from_array(sum))
}

fn validate_reservoirs(
    gas: &FrozenGas,
    boundaries: Boundaries,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), Error> {
    if let Boundaries::Ends { left, right } = boundaries {
        for (boundary, normal) in [(left, -1.0), (right, 1.0)] {
            poll(cancelled)?;
            if let Boundary::PressureOutlet { pressure_pa } = boundary {
                if !pressure_pa.is_finite() || pressure_pa < 0.0 {
                    return Err(Error::Invalid(
                        "pressure outlet needs nonnegative absolute pressure",
                    ));
                }
            }
            if let Boundary::Reservoir(state) = boundary {
                if state.momentum != 0.0 {
                    return Err(Error::Invalid("stationary reservoir has nonzero momentum"));
                }
                gas.decode(state, None, cancelled)?;
            }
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
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "port_tests.rs"]
mod port_tests;

#[cfg(test)]
#[path = "pressure_boundary_tests.rs"]
mod pressure_boundary_tests;
