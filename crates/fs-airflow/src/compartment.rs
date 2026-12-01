//! Conservative, pressure-coupled networks of original-source two-zone rooms.
//!
//! The original stratified opening owner computes every directional slab;
//! fs-gas transports those species and enthalpies and accounts for moving
//! layer-interface work. A bounded Newton solve makes opening pressure implicit
//! so low-Mach compartment compressibility does not impose an acoustic-size
//! explicit step. Temperature, composition and interface geometry in the vent
//! flux are frozen at the beginning of a step. This is a first-order estimated
//! zone-network integrator, not a field fire or general compressible duct solver.

use crate::stratified::{self, TwoLayerColumn, VentError, WallOpening};
use fs_gas::multicomponent::compartment::{Layer, LayerRates, TwoZone, ZoneError, ZoneSolve};
use fs_gas::multicomponent::{MAX_SPECIES, MixtureGas};
use fs_la::prepared_lu::{LuWorkspace, LuWorkspaceError};
use fs_qty::{Acceleration, Density, Length, MassFlowRate, Power, Pressure, Temperature, Time};

/// Original enthalpy-kernel, finite-volume wall conduction and gas contacts.
pub mod wall;

/// Original-source plume entrainment and explicitly prescribed heat release.
pub mod fire;

/// Reciprocal gray gas-layer radiation with original surface material sources.
pub mod radiation;

/// Cooper shallow ceiling/floor openings with pressure and buoyant counterflow.
pub mod ceiling;

/// Finite source operators inside the coupled opening-pressure equation.
pub mod pressure_source;

/// Original NASA volatile calorics and conservative solid-to-gas source transfer.
pub mod pyrolysis;

/// Pressure-dependent fan curves, density-aware duct flow and gas work.
pub mod mechanical;

/// Signed power-law crack leakage in the original implicit pressure solve.
pub mod leakage;

#[cfg(test)]
mod tests;

/// Maximum number of coupled rooms in the bounded dense pressure solve.
pub const MAX_ROOMS: usize = 32;
/// Maximum number of authored passive and mechanical connections in total.
pub const MAX_CONNECTIONS: usize = 512;

/// One room and its floor elevation in the shared vertical coordinate system.
#[derive(Clone, Debug, PartialEq)]
pub struct Room {
    /// Source-owned gas inventories and moving interface.
    pub gas: TwoZone,
    /// Floor height relative to the common vent datum.
    pub floor_elevation: Length,
}

/// Source-matched, fixed ambient reservoir. Fractions are in the rooms' common
/// original species order. No default atmosphere or oxygen content is inferred.
#[derive(Clone, Debug, PartialEq)]
pub struct Ambient {
    /// Absolute pressure at the supplied reference height.
    pub pressure: Pressure,
    /// Height at which pressure is declared.
    pub reference_height: Length,
    /// Reservoir temperature.
    pub temperature: Temperature,
    /// Canonical mass fractions.
    pub mass_fractions: Vec<f64>,
}

/// One endpoint of an opening or prescribed mechanical transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    /// An index into the original ordered room list.
    Room(usize),
    /// The declared external reservoir.
    Ambient,
}

/// A bidirectional wall opening between rooms or between one room and ambient.
#[derive(Clone, Debug, PartialEq)]
pub struct WallVent {
    /// Left side of the original signed opening law.
    pub left: Endpoint,
    /// Right side of the original signed opening law.
    pub right: Endpoint,
    /// World-coordinate rectangular opening and source-bearing discharge law.
    pub opening: WallOpening,
}

/// Horizontal aperture joining the ceiling of the physically lower room to
/// the floor of the physically upper room. Ambient may occupy either side.
/// Transfers use the immediately adjacent layers; plug-holing and vent-plume
/// redistribution are not introduced by this topology adapter.
#[derive(Clone, Debug, PartialEq)]
pub struct CeilingVent {
    /// Space physically below the opening.
    pub below: Endpoint,
    /// Space physically above the opening.
    pub above: Endpoint,
    /// Actual aperture area, shape and world elevation.
    pub opening: ceiling::CeilingOpening,
}

/// Prescribed mechanical ventilation. The caller explicitly supplies any fan
/// work delivered to the receiving gas; zero means no deposited mechanical heat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MechanicalVent {
    /// Donor compartment or ambient.
    pub from: Endpoint,
    /// Donor layer (ignored for a homogeneous ambient).
    pub from_layer: Layer,
    /// Receiver compartment or ambient.
    pub to: Endpoint,
    /// Receiver layer (ignored for ambient).
    pub to_layer: Layer,
    /// Nonnegative directed mass transfer.
    pub mass_rate: MassFlowRate,
    /// External mechanical power delivered to the receiver, nonnegative.
    pub deposited_power: Power,
}

/// Explicit nonlinear, source-domain, and duration budgets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetworkControl {
    /// Maximum Newton iterations of the coupled pressure endpoint equation.
    pub maximum_iterations: usize,
    /// Maximum whole-step halvings after a failed nonlinear/source attempt.
    pub maximum_halvings: usize,
    /// Smallest admitted attempted duration [s].
    pub minimum_step_s: f64,
    /// Maximum absolute pressure-equation residual [Pa].
    pub pressure_tolerance_pa: f64,
    /// Maximum nominal forward pressure difference [Pa]. It shrinks with the
    /// pressure residual, with a representable-increment floor at the trial pressure.
    pub pressure_difference_pa: f64,
    /// Original per-room moving-interface solve controls.
    pub zone: ZoneSolve,
}
impl Default for NetworkControl {
    fn default() -> Self {
        Self {
            maximum_iterations: 24,
            maximum_halvings: 20,
            minimum_step_s: 1e-8,
            pressure_tolerance_pa: 1e-5,
            pressure_difference_pa: 0.01,
            zone: ZoneSolve::default(),
        }
    }
}

/// Balance of one fully accepted network step. Every room advances exactly the
/// same duration; all report values exclude discarded pressure trials.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetworkStepReport {
    /// Common accepted physical duration.
    pub elapsed: Time,
    /// Whole-step duration reductions.
    pub halvings: usize,
    /// Accepted pressure iterations.
    pub iterations: usize,
    /// Largest solved pressure-equation residual [Pa]. Includes operators passed
    /// to `step_with_pressure_sources`; a subsequent `step_with_stages` source
    /// has its additional pressure change reported separately.
    pub maximum_pressure_residual_pa: f64,
    /// Largest pressure change [Pa] after the pressure solve from an optional
    /// split source. Zero for sources evaluated inside the pressure equation.
    pub maximum_split_pressure_change_pa: f64,
    /// Integrated net authored source and ambient exchange in canonical
    /// species order [kg], including any declared reaction sources.
    pub external_species_change_kg: [f64; MAX_SPECIES],
    /// Integrated net physical energy supplied to gas [J], including ambient
    /// enthalpy, authored heat, wall exchange and deposited mechanical power.
    pub external_physical_energy_j: f64,
    /// Species residuals against authored sources, ambient exchange and fans [kg].
    pub species_residual_kg: [f64; MAX_SPECIES],
    /// Whole-network mass residual [kg].
    pub mass_residual_kg: f64,
    /// Whole-network physical energy residual [J].
    pub physical_energy_residual_j: f64,
}

/// No public room is modified on any failed attempt or cancellation.
#[derive(Clone, Debug, PartialEq)]
pub enum NetworkError {
    /// Invalid dimensions, sources, room identity, controls, or geometry.
    Invalid(&'static str),
    /// An original two-zone owner refused an endpoint.
    Zone(ZoneError),
    /// The original opening owner refused a profile or flow.
    Vent(VentError),
    /// The shared prepared dense solver refused a pressure Jacobian.
    Linear(LuWorkspaceError),
    /// The original wall enthalpy/conduction adapter refused a candidate.
    Wall(wall::WallError),
    /// The original prescribed-fire/plume source refused its regime.
    Fire(fire::PrescribedFireError),
    /// Participating gas/surface radiation refused its geometry or solve.
    Radiation(radiation::RadiationError),
    /// Coupled participating radiation and finite-wall endpoints refused.
    RadiatingWalls(radiation::walls::EnclosureWallError),
    /// Finite gas/wall endpoint feedback refused inside a source trial.
    RadiatingRoom(radiation::walls::closed_room::ClosedRoomWallError),
    /// Condensed-fuel release refused its original gas source or transfer balance.
    Pyrolysis(pyrolysis::VolatileGasError),
    /// An original fan source, operating point or applicability gate refused.
    Fan(mechanical::FanError),
    /// A source-bound leakage law refused unrepresentable pressure/flow arithmetic.
    Leakage(crate::leakage::PowerLawError),
    /// The original inventory-limited reaction adapter refused a split source.
    Burning(fs_gas::multicomponent::compartment::burning::BurningError),
    /// Original finite-rate chemistry refused a source-bound zone candidate.
    Kinetics(fs_gas::multicomponent::compartment::kinetics::ZoneKineticsError),
    /// Pressure closure exhausted its bounded nonlinear budget.
    PressureIterations,
    /// All bounded complete-network attempts failed.
    RetryLimit {
        attempts: usize,
        last: Box<NetworkError>,
    },
    /// Cancellation before publication.
    Cancelled,
}
impl core::fmt::Display for NetworkError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "compartment network: {self:?}")
    }
}
impl std::error::Error for NetworkError {}
impl From<ZoneError> for NetworkError {
    fn from(e: ZoneError) -> Self {
        match e {
            ZoneError::Cancelled => Self::Cancelled,
            other => Self::Zone(other),
        }
    }
}
impl From<VentError> for NetworkError {
    fn from(e: VentError) -> Self {
        match e {
            VentError::Cancelled => Self::Cancelled,
            other => Self::Vent(other),
        }
    }
}
impl From<LuWorkspaceError> for NetworkError {
    fn from(e: LuWorkspaceError) -> Self {
        Self::Linear(e)
    }
}
impl From<wall::WallError> for NetworkError {
    fn from(e: wall::WallError) -> Self {
        match e {
            wall::WallError::Cancelled => Self::Cancelled,
            other => Self::Wall(other),
        }
    }
}
impl From<fire::PrescribedFireError> for NetworkError {
    fn from(e: fire::PrescribedFireError) -> Self {
        match e {
            fire::PrescribedFireError::Cancelled => Self::Cancelled,
            other => Self::Fire(other),
        }
    }
}
impl From<radiation::RadiationError> for NetworkError {
    fn from(e: radiation::RadiationError) -> Self {
        match e {
            radiation::RadiationError::Cancelled => Self::Cancelled,
            other => Self::Radiation(other),
        }
    }
}
impl From<radiation::walls::EnclosureWallError> for NetworkError {
    fn from(e: radiation::walls::EnclosureWallError) -> Self {
        match e {
            radiation::walls::EnclosureWallError::Cancelled => Self::Cancelled,
            other => Self::RadiatingWalls(other),
        }
    }
}
impl From<radiation::walls::closed_room::ClosedRoomWallError> for NetworkError {
    fn from(e: radiation::walls::closed_room::ClosedRoomWallError) -> Self {
        use radiation::walls::closed_room::ClosedRoomWallError;
        match e {
            ClosedRoomWallError::Cancelled => Self::Cancelled,
            other => Self::RadiatingRoom(other),
        }
    }
}
impl From<pyrolysis::VolatileGasError> for NetworkError {
    fn from(e: pyrolysis::VolatileGasError) -> Self {
        match e {
            pyrolysis::VolatileGasError::Cancelled => Self::Cancelled,
            other => Self::Pyrolysis(other),
        }
    }
}
impl From<mechanical::FanError> for NetworkError {
    fn from(e: mechanical::FanError) -> Self {
        match e {
            mechanical::FanError::Cancelled => Self::Cancelled,
            other => Self::Fan(other),
        }
    }
}
impl From<fs_gas::multicomponent::compartment::burning::BurningError> for NetworkError {
    fn from(e: fs_gas::multicomponent::compartment::burning::BurningError) -> Self {
        use fs_gas::multicomponent::compartment::burning::BurningError;
        match e {
            BurningError::Cancelled => Self::Cancelled,
            other => Self::Burning(other),
        }
    }
}
impl From<fs_gas::multicomponent::compartment::kinetics::ZoneKineticsError> for NetworkError {
    fn from(e: fs_gas::multicomponent::compartment::kinetics::ZoneKineticsError) -> Self {
        use fs_gas::multicomponent::compartment::kinetics::ZoneKineticsError;
        match e {
            ZoneKineticsError::Cancelled => Self::Cancelled,
            other => Self::Kinetics(other),
        }
    }
}
fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), NetworkError> {
    if cancelled() {
        Err(NetworkError::Cancelled)
    } else {
        Ok(())
    }
}
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}
fn max_abs(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |a, b| a.max(b.abs()))
}

/// Reusable multi-room owner, including pressure Jacobian/LU storage and a
/// complete unpublished candidate. Built-in pressure transport/LU evaluations
/// reuse vectors, matrices, gas banks and flow slabs. Caller-supplied source
/// operators and their candidate payloads retain their own allocation budgets.
pub struct ZoneNetwork {
    rooms: Vec<Room>,
    trial: Vec<Room>,
    ambient: Ambient,
    ambient_density: f64,
    walls: Vec<WallVent>,
    ceilings: Vec<CeilingVent>,
    mechanical: Vec<MechanicalVent>,
    fans: Vec<mechanical::FanVent>,
    fan_flows: Vec<Option<mechanical::FanTransfer>>,
    fan_trials: Vec<Option<mechanical::FanTransfer>>,
    leakage: Vec<leakage::LeakageVent>,
    leakage_flows: Vec<Option<leakage::LeakageTransfer>>,
    leakage_trials: Vec<Option<leakage::LeakageTransfer>>,
    gravity: Acceleration,
    rates: Vec<[LayerRates; 2]>,
    external: LayerRates,
    pressures: Vec<f64>,
    perturbation: Vec<f64>,
    residual: Vec<f64>,
    evaluated: Vec<f64>,
    matrix: Vec<f64>,
    rhs: Vec<f64>,
    delta: Vec<f64>,
    solver: LuWorkspace,
}
impl ZoneNetwork {
    /// Admit a bounded topology over identical original species/caloric banks.
    pub fn new(
        rooms: Vec<Room>,
        ambient: Ambient,
        walls: Vec<WallVent>,
        mechanical: Vec<MechanicalVent>,
        gravity: Acceleration,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, NetworkError> {
        Self::new_with_ceiling_vents(
            rooms,
            ambient,
            walls,
            Vec::new(),
            mechanical,
            gravity,
            cancelled,
        )
    }

    /// Admit wall, horizontal ceiling/floor, and mechanical connections over
    /// one common original gas bank. Ceiling geometry must coincide with each
    /// finite room boundary within floating-point coordinate roundoff.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_ceiling_vents(
        rooms: Vec<Room>,
        ambient: Ambient,
        walls: Vec<WallVent>,
        ceilings: Vec<CeilingVent>,
        mechanical: Vec<MechanicalVent>,
        gravity: Acceleration,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, NetworkError> {
        poll(&mut cancelled)?;
        let n = rooms.len();
        if !(1..=MAX_ROOMS).contains(&n)
            || walls
                .len()
                .saturating_add(ceilings.len())
                .saturating_add(mechanical.len())
                > MAX_CONNECTIONS
            || !gravity.value().is_finite()
            || gravity.value() < 0.0
            || !positive(ambient.pressure.value())
            || !ambient.reference_height.value().is_finite()
        {
            return Err(NetworkError::Invalid(
                "network size, gravity or ambient pressure",
            ));
        }
        for room in &rooms {
            let ceiling = room.floor_elevation.value() + room.gas.height().value();
            if !room.floor_elevation.value().is_finite()
                || !ceiling.is_finite()
                || ceiling <= room.floor_elevation.value()
                || room.gas.gas() != rooms[0].gas.gas()
                || room.gas.time() != rooms[0].gas.time()
            {
                return Err(NetworkError::Invalid(
                    "room source, clock or elevation mismatch",
                ));
            }
        }
        rooms[0].gas.inflow(
            MassFlowRate::new(1.0),
            &ambient.mass_fractions,
            ambient.temperature,
        )?;
        let inverse_mass: f64 = ambient
            .mass_fractions
            .iter()
            .zip(rooms[0].gas.gas().source().models())
            .map(|(y, m)| y / m.molar_mass().value())
            .sum();
        let ambient_density = ambient.pressure.value()
            / (fs_thermochem::UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K
                * ambient.temperature.value()
                * inverse_mass);
        if !positive(ambient_density) {
            return Err(NetworkError::Invalid("ambient density"));
        }
        for vent in &walls {
            admit_wall(&rooms, vent)?;
        }
        for vent in &ceilings {
            admit_ceiling(&rooms, vent)?;
        }
        for vent in &mechanical {
            admit_endpoints(n, vent.from, vent.to)?;
            if !vent.mass_rate.value().is_finite()
                || vent.mass_rate.value() < 0.0
                || !vent.deposited_power.value().is_finite()
                || vent.deposited_power.value() < 0.0
            {
                return Err(NetworkError::Invalid(
                    "mechanical mass rate or deposited power",
                ));
            }
        }
        let trial = rooms.clone();
        Ok(Self {
            rooms,
            trial,
            ambient,
            ambient_density,
            walls,
            ceilings,
            mechanical,
            gravity,
            rates: vec![[LayerRates::default(); 2]; n],
            fans: Vec::new(),
            fan_flows: Vec::new(),
            fan_trials: Vec::new(),
            leakage: Vec::new(),
            leakage_flows: Vec::new(),
            leakage_trials: Vec::new(),
            external: LayerRates::default(),
            pressures: vec![0.0; n],
            perturbation: vec![0.0; n],
            residual: vec![0.0; n],
            evaluated: vec![0.0; n],
            matrix: vec![0.0; n * n],
            rhs: vec![0.0; n],
            delta: vec![0.0; n],
            solver: LuWorkspace::new(n)?,
        })
    }
    /// Accepted compartments in original topology order.
    pub fn rooms(&self) -> &[Room] {
        &self.rooms
    }
    /// Original ambient reservoir declaration.
    pub const fn ambient(&self) -> &Ambient {
        &self.ambient
    }
    /// Authored horizontal apertures in their original connection order.
    pub fn ceiling_vents(&self) -> &[CeilingVent] {
        &self.ceilings
    }
    /// Change one authored opening between steps, including exact zero-area
    /// closure. Existing state, other connections and original loss laws persist.
    pub fn set_wall_opening(
        &mut self,
        index: usize,
        opening: WallOpening,
    ) -> Result<(), NetworkError> {
        let old = self
            .walls
            .get(index)
            .ok_or(NetworkError::Invalid("wall index"))?;
        let next = WallVent {
            left: old.left,
            right: old.right,
            opening,
        };
        admit_wall(&self.rooms, &next)?;
        self.walls[index] = next;
        Ok(())
    }

    /// Change one horizontal aperture between accepted steps, including exact
    /// zero-area closure. A refused geometry leaves the original vent intact.
    pub fn set_ceiling_opening(
        &mut self,
        index: usize,
        opening: ceiling::CeilingOpening,
    ) -> Result<(), NetworkError> {
        let old = self
            .ceilings
            .get(index)
            .ok_or(NetworkError::Invalid("ceiling index"))?;
        let next = CeilingVent {
            below: old.below,
            above: old.above,
            opening,
        };
        admit_ceiling(&self.rooms, &next)?;
        self.ceilings[index] = next;
        Ok(())
    }

    /// Advance with explicit source rates frozen over the accepted duration.
    /// Opening pressure is solved implicitly; all other supplied source/closure
    /// states must be refreshed by the caller after each accepted step.
    pub fn step(
        &mut self,
        maximum_duration: Time,
        sources: &[[LayerRates; 2]],
        controls: NetworkControl,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<NetworkStepReport, NetworkError> {
        poll(&mut cancelled)?;
        if sources.len() != self.rooms.len() {
            return Err(NetworkError::Invalid("network source axis"));
        }
        self.step_with_sources(
            maximum_duration,
            controls,
            |_, _, output, _| {
                output.copy_from_slice(sources);
                Ok(())
            },
            cancelled,
        )
        .map(|(report, ())| report)
    }

    /// Recompute duration-dependent sources from accepted rooms once per
    /// attempted interval. The provider returns an unpublished payload, such
    /// as wall candidates. It must not modify an external physical owner.
    /// Failed attempts drop their payload; only the accepted payload is returned
    /// alongside the atomically accepted network. The caller may then install
    /// that payload by an infallible move, without another cancellation point.
    pub fn step_with_sources<T>(
        &mut self,
        maximum_duration: Time,
        controls: NetworkControl,
        prepare: impl FnMut(
            &[Room],
            Time,
            &mut [[LayerRates; 2]],
            &mut dyn FnMut() -> bool,
        ) -> Result<T, NetworkError>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<(NetworkStepReport, T), NetworkError> {
        self.step_with_stages(
            maximum_duration,
            controls,
            prepare,
            |_, _, _, _, _| Ok(()),
            cancelled,
        )
    }

    /// Compose transport and a subsequent source operator on one unpublished
    /// candidate. The finish provider sees transported inventories, so reactions
    /// can consume oxygen remaining after outflow. It must preserve identity,
    /// geometry and clocks and add its actual aggregate species/energy source
    /// rates to additional for the balance report. Use the reaction owner's
    /// apply_split to avoid counting elapsed physical time twice.
    ///
    /// Both providers run again after every whole-step halving. Their payloads
    /// and all rooms remain unpublished on any failure. A source stage changes
    /// pressure after the implicit vent solve; the report distinguishes that
    /// change from the transport pressure residual. This is a first-order
    /// operator composition, without a second-order or entropy certificate.
    pub fn step_with_stages<T>(
        &mut self,
        maximum_duration: Time,
        controls: NetworkControl,
        mut prepare: impl FnMut(
            &[Room],
            Time,
            &mut [[LayerRates; 2]],
            &mut dyn FnMut() -> bool,
        ) -> Result<T, NetworkError>,
        mut finish: impl FnMut(
            &mut [Room],
            Time,
            &mut T,
            &mut LayerRates,
            &mut dyn FnMut() -> bool,
        ) -> Result<(), NetworkError>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(NetworkStepReport, T), NetworkError> {
        poll(&mut cancelled)?;
        let n = self.rooms.len();
        let mut dt = maximum_duration.value();
        if !positive(dt)
            || !(1..=128).contains(&controls.maximum_iterations)
            || controls.maximum_halvings > 32
            || !positive(controls.minimum_step_s)
            || !positive(controls.pressure_tolerance_pa)
            || !positive(controls.pressure_difference_pa)
        {
            return Err(NetworkError::Invalid("network duration or controls"));
        }
        let mut last = NetworkError::PressureIterations;
        let mut attempts = 0;
        // Bounded stack storage, cleared before each duration-dependent source.
        let mut source_storage = [[LayerRates::default(); 2]; MAX_ROOMS];
        for halving in 0..=controls.maximum_halvings {
            poll(&mut cancelled)?;
            if dt < controls.minimum_step_s {
                break;
            }
            attempts += 1;
            let sources = &mut source_storage[..n];
            sources.fill([LayerRates::default(); 2]);
            for i in 0..n {
                self.pressures[i] = self.rooms[i].gas.pressure().value();
            }
            let candidate: Result<_, NetworkError> = (|| {
                let duration = Time::new(dt);
                let mut payload = prepare(&self.rooms, duration, sources, &mut cancelled)?;
                let (iterations, residual) = self.attempt(dt, sources, controls, &mut cancelled)?;
                let mut before_split = [0.0; MAX_ROOMS];
                for (i, room) in self.trial.iter().enumerate() {
                    before_split[i] = room.gas.pressure().value();
                }
                let mut additional = LayerRates::default();
                finish(
                    &mut self.trial,
                    duration,
                    &mut payload,
                    &mut additional,
                    &mut cancelled,
                )?;
                self.admit_source_trial(dt, &additional)?;
                let mut split_pressure_change = 0.0_f64;
                for (i, room) in self.trial.iter().enumerate() {
                    split_pressure_change = split_pressure_change
                        .max((room.gas.pressure().value() - before_split[i]).abs());
                }
                self.external.add(&additional)?;
                Ok((iterations, residual, split_pressure_change, payload))
            })();
            match candidate {
                Ok((iterations, residual, split_pressure_change, payload)) => {
                    let report = self.publish_trial(
                        dt,
                        halving,
                        iterations,
                        residual,
                        split_pressure_change,
                        &mut cancelled,
                    )?;
                    return Ok((report, payload));
                }
                Err(NetworkError::Cancelled) => return Err(NetworkError::Cancelled),
                Err(error) => {
                    last = error;
                    dt *= 0.5;
                }
            }
        }
        Err(NetworkError::RetryLimit {
            attempts,
            last: Box::new(last),
        })
    }

    fn admit_source_trial(&self, dt: f64, additional: &LayerRates) -> Result<(), NetworkError> {
        for (room, original) in self.trial.iter().zip(&self.rooms) {
            if room.floor_elevation != original.floor_elevation
                || room.gas.gas() != original.gas.gas()
                || room.gas.floor_area() != original.gas.floor_area()
                || room.gas.height() != original.gas.height()
                || room.gas.time().value() != original.gas.time().value() + dt
            {
                return Err(NetworkError::Invalid(
                    "split source changed room identity or clock",
                ));
            }
        }
        if additional.species_kg_s[self.rooms[0].gas.gas().species_count()..]
            .iter()
            .any(|v| *v != 0.0)
        {
            return Err(NetworkError::Invalid("split source species axis"));
        }
        Ok(())
    }

    fn publish_trial(
        &mut self,
        dt: f64,
        halving: usize,
        iterations: usize,
        residual: f64,
        split_pressure_change: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<NetworkStepReport, NetworkError> {
        let ns = self.rooms[0].gas.gas().species_count();
        let mut species = [0.0; MAX_SPECIES];
        let mut energy = 0.0;
        for i in 0..self.rooms.len() {
            energy += self.trial[i].gas.sensible_internal_energy().value()
                - self.rooms[i].gas.sensible_internal_energy().value();
            for layer in [Layer::Lower, Layer::Upper] {
                for s in 0..ns {
                    species[s] += self.trial[i].gas.layer(layer).species_masses()[s]
                        - self.rooms[i].gas.layer(layer).species_masses()[s];
                }
            }
        }
        energy -= dt * self.external.referenced_energy_w;
        for s in 0..ns {
            species[s] -= dt * self.external.species_kg_s[s];
            energy += species[s] * self.rooms[0].gas.gas().energy_references()[s];
        }
        let mass = species[..ns].iter().sum();
        let mut external_species = [0.0; MAX_SPECIES];
        let mut external_energy = self.external.referenced_energy_w;
        for s in 0..ns {
            external_species[s] = dt * self.external.species_kg_s[s];
            external_energy +=
                self.external.species_kg_s[s] * self.rooms[0].gas.gas().energy_references()[s];
        }
        external_energy *= dt;
        if !energy.is_finite()
            || !external_energy.is_finite()
            || species[..ns].iter().any(|v| !v.is_finite())
        {
            return Err(NetworkError::Invalid("network extensive balance"));
        }
        poll(cancelled)?;
        core::mem::swap(&mut self.rooms, &mut self.trial);
        self.fan_flows.copy_from_slice(&self.fan_trials);
        self.leakage_flows.copy_from_slice(&self.leakage_trials);
        Ok(NetworkStepReport {
            elapsed: Time::new(dt),
            halvings: halving,
            iterations,
            maximum_pressure_residual_pa: residual,
            maximum_split_pressure_change_pa: split_pressure_change,
            external_species_change_kg: external_species,
            external_physical_energy_j: external_energy,
            species_residual_kg: species,
            mass_residual_kg: mass,
            physical_energy_residual_j: energy,
        })
    }

    fn attempt(
        &mut self,
        dt: f64,
        sources: &[[LayerRates; 2]],
        controls: NetworkControl,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(usize, f64), NetworkError> {
        self.attempt_with_evaluation(
            dt,
            sources,
            controls,
            cancelled,
            |network, dt, sources, zone, cancelled| network.evaluate(dt, sources, zone, cancelled),
        )
    }

    fn attempt_with_evaluation<C: FnMut() -> bool>(
        &mut self,
        dt: f64,
        sources: &[[LayerRates; 2]],
        controls: NetworkControl,
        cancelled: &mut C,
        mut evaluate: impl FnMut(
            &mut Self,
            f64,
            &[[LayerRates; 2]],
            ZoneSolve,
            &mut C,
        ) -> Result<(), NetworkError>,
    ) -> Result<(usize, f64), NetworkError> {
        let n = self.rooms.len();
        for iteration in 0..controls.maximum_iterations {
            poll(cancelled)?;
            self.perturbation.copy_from_slice(&self.pressures);
            evaluate(self, dt, sources, controls.zone, cancelled)?;
            self.residual.copy_from_slice(&self.evaluated);
            let norm = max_abs(&self.residual);
            if norm <= controls.pressure_tolerance_pa {
                return Ok((iteration + 1, norm));
            }
            for j in 0..n {
                poll(cancelled)?;
                self.perturbation.copy_from_slice(&self.pressures);
                // A fixed pressure difference can span a nearby neutral-plane
                // transition and leave a biased Jacobian even at convergence.
                // Tighten the linearization with the actual closure residual,
                // while retaining a representable difference at the pressure scale.
                let difference = controls
                    .pressure_difference_pa
                    .min(0.1 * norm)
                    .max(64.0 * f64::EPSILON * self.pressures[j].abs());
                self.perturbation[j] += difference;
                let actual_difference = self.perturbation[j] - self.pressures[j];
                if !positive(actual_difference) {
                    return Err(NetworkError::Invalid("unrepresentable pressure difference"));
                }
                evaluate(self, dt, sources, controls.zone, cancelled)?;
                for i in 0..n {
                    self.matrix[i * n + j] =
                        (self.evaluated[i] - self.residual[i]) / actual_difference;
                }
            }
            for i in 0..n {
                self.rhs[i] = -self.residual[i];
            }
            poll(cancelled)?;
            self.solver
                .solve_into(&self.matrix, &self.rhs, &mut self.delta)?;
            let mut scale = 1.0;
            let mut accepted = false;
            for _ in 0..24 {
                poll(cancelled)?;
                for i in 0..n {
                    self.perturbation[i] = self.pressures[i] + scale * self.delta[i];
                }
                if self.perturbation.iter().all(|p| positive(*p)) {
                    match evaluate(self, dt, sources, controls.zone, cancelled) {
                        Ok(()) if max_abs(&self.evaluated) < norm => {
                            accepted = true;
                            break;
                        }
                        Err(NetworkError::Cancelled) => return Err(NetworkError::Cancelled),
                        _ => {}
                    }
                }
                scale *= 0.5;
            }
            if !accepted {
                return Err(NetworkError::PressureIterations);
            }
            self.pressures.copy_from_slice(&self.perturbation);
        }
        Err(NetworkError::PressureIterations)
    }

    fn evaluate(
        &mut self,
        dt: f64,
        sources: &[[LayerRates; 2]],
        zone: ZoneSolve,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), NetworkError> {
        self.rates.copy_from_slice(sources);
        self.external = LayerRates::default();
        for source in sources {
            self.external.add(&source[0])?;
            self.external.add(&source[1])?;
        }
        for index in 0..self.walls.len() {
            poll(cancelled)?;
            let vent = &self.walls[index];
            let left = column(
                &self.rooms,
                &self.ambient,
                self.ambient_density,
                &self.perturbation,
                vent.left,
            )?;
            let right = column(
                &self.rooms,
                &self.ambient,
                self.ambient_density,
                &self.perturbation,
                vent.right,
            )?;
            let flow = stratified::wall_vent_flow(
                &vent.opening,
                left,
                right,
                self.gravity,
                &mut *cancelled,
            )?;
            for slab in flow.slabs() {
                let (from, from_layer, to, to_layer, rate) = if slab.mass_rate.value() >= 0.0 {
                    (
                        vent.left,
                        gas_layer(slab.left_layer),
                        vent.right,
                        gas_layer(slab.right_layer),
                        slab.mass_rate,
                    )
                } else {
                    (
                        vent.right,
                        gas_layer(slab.right_layer),
                        vent.left,
                        gas_layer(slab.left_layer),
                        MassFlowRate::new(-slab.mass_rate.value()),
                    )
                };
                let carried = carried(&self.rooms, &self.ambient, from, from_layer, rate)?;
                transfer(
                    &mut self.rates,
                    &mut self.external,
                    from,
                    from_layer,
                    to,
                    to_layer,
                    carried,
                )?;
            }
        }
        for vent in &self.ceilings {
            poll(cancelled)?;
            let below = column(
                &self.rooms,
                &self.ambient,
                self.ambient_density,
                &self.perturbation,
                vent.below,
            )?;
            let above = column(
                &self.rooms,
                &self.ambient,
                self.ambient_density,
                &self.perturbation,
                vent.above,
            )?;
            let below_layer = ceiling_layer(&self.rooms, vent.below, true);
            let above_layer = ceiling_layer(&self.rooms, vent.above, false);
            let flow = ceiling::flow_from_layers(
                &vent.opening,
                below,
                above,
                vent_layer(below_layer),
                vent_layer(above_layer),
                self.gravity,
                &mut *cancelled,
            )?;
            for (from, from_layer, to, to_layer, rate) in [
                (
                    vent.below,
                    below_layer,
                    vent.above,
                    above_layer,
                    flow.upward_mass_rate,
                ),
                (
                    vent.above,
                    above_layer,
                    vent.below,
                    below_layer,
                    flow.downward_mass_rate,
                ),
            ] {
                if rate.value() > 0.0 {
                    let carried = carried(&self.rooms, &self.ambient, from, from_layer, rate)?;
                    transfer(
                        &mut self.rates,
                        &mut self.external,
                        from,
                        from_layer,
                        to,
                        to_layer,
                        carried,
                    )?;
                }
            }
        }
        for vent in &self.mechanical {
            poll(cancelled)?;
            if vent.mass_rate.value() > 0.0 {
                let carried = carried(
                    &self.rooms,
                    &self.ambient,
                    vent.from,
                    vent.from_layer,
                    vent.mass_rate,
                )?;
                transfer(
                    &mut self.rates,
                    &mut self.external,
                    vent.from,
                    vent.from_layer,
                    vent.to,
                    vent.to_layer,
                    carried,
                )?;
            }
            if let Endpoint::Room(i) = vent.to {
                self.rates[i][vent.to_layer.index()].add_heat(vent.deposited_power)?;
                self.external.add_heat(vent.deposited_power)?;
            }
        }
        self.evaluate_fans(cancelled)?;
        self.evaluate_leakage(cancelled)?;
        for i in 0..self.rooms.len() {
            poll(cancelled)?;
            self.trial[i].gas.copy_state_from(&self.rooms[i].gas)?;
            self.trial[i]
                .gas
                .advance(Time::new(dt), self.rates[i], zone, &mut *cancelled)?;
            self.evaluated[i] = self.trial[i].gas.pressure().value() - self.perturbation[i];
        }
        Ok(())
    }
}

// Select the physical layer at a point, including completely empty layers.
// Mechanical and passive point ports must agree on this inventory owner.
fn point_layer(rooms: &[Room], endpoint: Endpoint, height: Length) -> Layer {
    match endpoint {
        Endpoint::Ambient => Layer::Lower,
        Endpoint::Room(i) => {
            let room = &rooms[i];
            let gas = &room.gas;
            if gas.layer(Layer::Lower).mass_kg() == 0.0 {
                Layer::Upper
            } else if gas.layer(Layer::Upper).mass_kg() == 0.0 {
                Layer::Lower
            } else if height.value()
                < room.floor_elevation.value() + gas.interface_height().value()
            {
                Layer::Lower
            } else {
                Layer::Upper
            }
        }
    }
}

fn gas_layer(layer: stratified::Layer) -> Layer {
    match layer {
        stratified::Layer::Lower => Layer::Lower,
        stratified::Layer::Upper => Layer::Upper,
    }
}
fn vent_layer(layer: Layer) -> stratified::Layer {
    match layer {
        Layer::Lower => stratified::Layer::Lower,
        Layer::Upper => stratified::Layer::Upper,
    }
}
fn ceiling_layer(rooms: &[Room], endpoint: Endpoint, below: bool) -> Layer {
    let adjacent = if below { Layer::Upper } else { Layer::Lower };
    match endpoint {
        Endpoint::Room(i) if rooms[i].gas.layer(adjacent).mass_kg() == 0.0 => {
            if below {
                Layer::Lower
            } else {
                Layer::Upper
            }
        }
        _ => adjacent,
    }
}
fn admit_endpoints(n: usize, left: Endpoint, right: Endpoint) -> Result<(), NetworkError> {
    if left == right {
        return Err(NetworkError::Invalid(
            "a connection must join distinct endpoints",
        ));
    }
    for endpoint in [left, right] {
        if let Endpoint::Room(i) = endpoint {
            if i >= n {
                return Err(NetworkError::Invalid("room endpoint index"));
            }
        }
    }
    Ok(())
}
fn admit_wall(rooms: &[Room], vent: &WallVent) -> Result<(), NetworkError> {
    admit_endpoints(rooms.len(), vent.left, vent.right)?;
    for endpoint in [vent.left, vent.right] {
        if let Endpoint::Room(i) = endpoint {
            let floor = rooms[i].floor_elevation.value();
            let ceiling = floor + rooms[i].gas.height().value();
            if vent.opening.bottom().value() < floor || vent.opening.top().value() > ceiling {
                return Err(NetworkError::Invalid("opening outside room height"));
            }
        }
    }
    Ok(())
}
fn admit_ceiling(rooms: &[Room], vent: &CeilingVent) -> Result<(), NetworkError> {
    admit_endpoints(rooms.len(), vent.below, vent.above)?;
    let opening = vent.opening.height().value();
    for (endpoint, below) in [(vent.below, true), (vent.above, false)] {
        if let Endpoint::Room(i) = endpoint {
            let room = &rooms[i];
            let floor = room.floor_elevation.value();
            let height = room.gas.height().value();
            let ceiling = floor + height;
            if !ceiling.is_finite() || ceiling <= floor {
                return Err(NetworkError::Invalid("unrepresentable ceiling elevation"));
            }
            let boundary = if below { ceiling } else { floor };
            // Independently authored sums (e.g. 0.1 + 0.2 versus 0.3) may differ
            // by roundoff. Eight epsilons cover the boundary additions and
            // comparison, not a physical gap/overlap allowance. Reject a datum
            // so large that this band could conceal a substantial room height.
            let scale = floor
                .abs()
                .max(ceiling.abs())
                .max(opening.abs())
                .max(height);
            let tolerance = 8.0 * f64::EPSILON * scale;
            if tolerance >= 0.25 * height {
                return Err(NetworkError::Invalid(
                    "ceiling coordinate precision requires rebasing",
                ));
            }
            if (opening - boundary).abs() > tolerance {
                return Err(NetworkError::Invalid(
                    "horizontal opening must join a ceiling to a floor",
                ));
            }
        }
    }
    Ok(())
}
fn column(
    rooms: &[Room],
    ambient: &Ambient,
    ambient_density: f64,
    pressures: &[f64],
    endpoint: Endpoint,
) -> Result<TwoLayerColumn, NetworkError> {
    Ok(match endpoint {
        Endpoint::Ambient => TwoLayerColumn::new(
            ambient.reference_height,
            ambient.pressure,
            ambient.reference_height,
            Density::new(ambient_density),
            Density::new(ambient_density),
        )?,
        Endpoint::Room(i) => {
            let room = &rooms[i];
            let lower = room.gas.layer(Layer::Lower).density_kg_m3();
            let upper = room.gas.layer(Layer::Upper).density_kg_m3();
            let lower = lower
                .or(upper)
                .ok_or(NetworkError::Invalid("empty compartment"))?;
            let upper = upper.unwrap_or(lower);
            let ratio = pressures[i] / room.gas.pressure().value();
            TwoLayerColumn::new(
                room.floor_elevation,
                Pressure::new(pressures[i]),
                Length::new(room.floor_elevation.value() + room.gas.interface_height().value()),
                Density::new(lower * ratio),
                Density::new(upper * ratio),
            )?
        }
    })
}
fn carried(
    rooms: &[Room],
    ambient: &Ambient,
    from: Endpoint,
    layer: Layer,
    rate: MassFlowRate,
) -> Result<LayerRates, NetworkError> {
    Ok(match from {
        Endpoint::Room(i) => rooms[i].gas.carried_rate(layer, rate)?,
        Endpoint::Ambient => {
            rooms[0]
                .gas
                .inflow(rate, &ambient.mass_fractions, ambient.temperature)?
        }
    })
}
fn transfer(
    rates: &mut [[LayerRates; 2]],
    external: &mut LayerRates,
    from: Endpoint,
    from_layer: Layer,
    to: Endpoint,
    to_layer: Layer,
    carried: LayerRates,
) -> Result<(), NetworkError> {
    match from {
        Endpoint::Room(i) => rates[i][from_layer.index()].add(&carried.opposite())?,
        Endpoint::Ambient => external.add(&carried)?,
    }
    match to {
        Endpoint::Room(i) => rates[i][to_layer.index()].add(&carried)?,
        Endpoint::Ambient => external.add(&carried.opposite())?,
    }
    Ok(())
}

/// Convert an absolute JANAF-298.15K enthalpy flow rate [W] carried by
/// `species_mass_rates_kg_s` into [`TwoZone`]'s `T_min`-referenced energy gauge [W].
///
/// [`TwoZone`] evolves sensible internal energy relative to each species's
/// absolute specific internal energy at `T_min` (`gas.energy_references()[i]`).
/// Stream ports on the `janaf-298.15K-formation` basis carry absolute enthalpy
/// rate $\dot{H}_{\text{JANAF}} = \sum_i \dot{m}_i h_i^{\text{abs}}(T) + \dot{Q}$.
/// Subtracting $\sum_i \dot{m}_i u_i^{\text{abs}}(T_{\min})$ maps identically
/// into [`LayerRates::referenced_energy_w`] so that advancing [`TwoZone`] shifts
/// [`physical_internal_energy_j`] by exact $\Delta t \cdot \dot{H}_{\text{JANAF}}$
/// with zero phantom energy leak.
pub fn janaf_to_referenced_energy_rate_w(
    gas: &MixtureGas,
    species_mass_rates_kg_s: &[f64],
    wire_enthalpy_rate_w: f64,
) -> Result<f64, NetworkError> {
    if !wire_enthalpy_rate_w.is_finite() {
        return Err(NetworkError::Invalid("non-finite JANAF enthalpy rate"));
    }
    let offset = species_energy_reference_rate_w(gas, species_mass_rates_kg_s)?;
    let referenced = wire_enthalpy_rate_w - offset;
    if !referenced.is_finite() {
        return Err(NetworkError::Invalid(
            "JANAF-to-referenced energy rate overflow",
        ));
    }
    Ok(referenced)
}

/// Inverse of [`janaf_to_referenced_energy_rate_w`]: recover the absolute
/// JANAF-298.15K enthalpy flow rate [W] from a [`TwoZone`] `T_min`-referenced
/// energy rate [W] and the matching species mass rates [kg/s].
pub fn referenced_to_janaf_energy_rate_w(
    gas: &MixtureGas,
    species_mass_rates_kg_s: &[f64],
    referenced_energy_rate_w: f64,
) -> Result<f64, NetworkError> {
    if !referenced_energy_rate_w.is_finite() {
        return Err(NetworkError::Invalid("non-finite referenced energy rate"));
    }
    let offset = species_energy_reference_rate_w(gas, species_mass_rates_kg_s)?;
    let wire = referenced_energy_rate_w + offset;
    if !wire.is_finite() {
        return Err(NetworkError::Invalid(
            "referenced-to-JANAF energy rate overflow",
        ));
    }
    Ok(wire)
}

/// Build [`LayerRates`] directly from wire-gauge species mass rates [kg/s] and
/// an absolute JANAF-298.15K total energy rate [W] (advected absolute enthalpy
/// plus any direct thermal power entering the layer).
pub fn janaf_layer_rates(
    gas: &MixtureGas,
    species_mass_rates_kg_s: &[f64],
    wire_enthalpy_rate_w: f64,
) -> Result<LayerRates, NetworkError> {
    let referenced_energy_w =
        janaf_to_referenced_energy_rate_w(gas, species_mass_rates_kg_s, wire_enthalpy_rate_w)?;
    let mut out = LayerRates {
        species_kg_s: [0.0; MAX_SPECIES],
        referenced_energy_w,
    };
    out.species_kg_s[..species_mass_rates_kg_s.len()].copy_from_slice(species_mass_rates_kg_s);
    Ok(out)
}

/// Whole-compartment physical internal energy [J] in the absolute JANAF
/// formation-energy gauge (suitable for `Component::stored_energy_j()`).
pub fn physical_internal_energy_j(zone: &TwoZone) -> Result<f64, NetworkError> {
    let energy = zone.physical_internal_energy().value();
    if !energy.is_finite() {
        return Err(NetworkError::Invalid(
            "non-finite compartment physical internal energy",
        ));
    }
    Ok(energy)
}

/// Single-layer physical internal energy [J] in the absolute JANAF
/// formation-energy gauge. Returns `0.0` for an empty layer.
pub fn layer_physical_internal_energy_j(zone: &TwoZone, layer: Layer) -> Result<f64, NetworkError> {
    let state = zone.layer(layer);
    let masses = state.species_masses();
    let refs = zone.gas().energy_references();
    if masses.len() != refs.len() {
        return Err(NetworkError::Invalid(
            "layer species count disagrees with gas energy references",
        ));
    }
    let mut sum = state.sensible_internal_energy().value();
    let mut comp = 0.0_f64;
    for (&m, &u_ref) in masses.iter().zip(refs.iter()) {
        let term = m * u_ref;
        let next = sum + term;
        comp += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    let total = sum + comp;
    if !total.is_finite() {
        return Err(NetworkError::Invalid(
            "non-finite layer physical internal energy",
        ));
    }
    Ok(total)
}

/// Absolute JANAF-298.15K specific enthalpy [J/kg] of gas leaving `layer`,
/// matching `H_k / M_k = (U_phys,k + P V_k) / M_k`.
///
/// Refuses an absent (zero-mass) layer rather than inventing a synthetic datum.
pub fn layer_janaf_specific_enthalpy_j_kg(
    zone: &TwoZone,
    layer: Layer,
) -> Result<f64, NetworkError> {
    let state = zone.layer(layer);
    let mass = state.mass_kg();
    if !mass.is_finite() || mass <= 0.0 {
        return Err(NetworkError::Invalid(
            "cannot compute specific enthalpy of an absent layer",
        ));
    }
    let u_phys = layer_physical_internal_energy_j(zone, layer)?;
    let pv = zone.pressure().value() * state.volume().value();
    let h_specific = (u_phys + pv) / mass;
    if !h_specific.is_finite() {
        return Err(NetworkError::Invalid(
            "non-finite layer JANAF specific enthalpy",
        ));
    }
    Ok(h_specific)
}

fn species_energy_reference_rate_w(
    gas: &MixtureGas,
    species_mass_rates_kg_s: &[f64],
) -> Result<f64, NetworkError> {
    let refs = gas.energy_references();
    if species_mass_rates_kg_s.len() != refs.len() {
        return Err(NetworkError::Invalid(
            "species mass-rate length does not match mixture gas species count",
        ));
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&mdot, &u_ref) in species_mass_rates_kg_s.iter().zip(refs.iter()) {
        if !mdot.is_finite() {
            return Err(NetworkError::Invalid("non-finite species mass rate"));
        }
        let term = mdot * u_ref;
        let next = sum + term;
        comp += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    let total = sum + comp;
    if !total.is_finite() {
        return Err(NetworkError::Invalid(
            "species energy-reference rate overflow",
        ));
    }
    Ok(total)
}
