//! Finite gas storage and original heat/volume work at one NSF reservoir opening.
//!
//! The accepted chamber pressure and temperature are held through one complete
//! fluid/acoustic interval. Its actual streamed mass and conservative total
//! energy then update the same source-owned gas inventory. Optional prescribed
//! volume motion and heat use the original material midpoint law AFTER
//! that exchange, before the same atomic acceptance. This source partition is
//! first order: interval refinement remains necessary. No nozzle law, mean
//! transport into the acoustic bore, or separate acoustic work is added.

use super::*;
use fs_lbm::nsf3::NsfReservoirExchange;
use fs_math::dd::Dd;
use fs_material::thermochemical_gas::energy::{
    GasEnergyError, parcel::{ClosedGasParcel, midpoint::GasHeatVolumeStep},
};
mod inventory;
use inventory::Inventory;

/// Explicit inventory-movement and conservation limits for the held-source step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsfFiniteReservoirLimits {
    /// Sum of absolute original substep mass transfers divided by starting mass.
    /// Strictly between zero and one; opposing transfers cannot hide movement.
    pub maximum_relative_mass_exchange: f64,
    /// Sum of absolute original substep energy transfers, supplied heat and
    /// volume work divided by the magnitude of starting sensible-chart energy.
    /// Strictly between zero and one; cancelling heat/work cannot hide movement.
    pub maximum_relative_energy_exchange: f64,
    /// Absolute allowance for actual inventory change minus streamed mass [kg].
    pub mass_absolute_tolerance_kg: f64,
    /// Absolute allowance for original-law sensible storage minus NSF energy
    /// and prescribed heat minus original midpoint work [J].
    pub energy_absolute_tolerance_j: f64,
    /// Relative allowance on the actual and requested changes, in (0, 1e-3].
    /// Formation energy and the complete starting inventory do not scale residuals.
    pub relative_tolerance: f64,
}

impl NsfFiniteReservoirLimits {
    pub fn validate(&self) -> Result<(), NsfDgError> {
        if ![
            self.maximum_relative_mass_exchange,
            self.maximum_relative_energy_exchange,
            self.mass_absolute_tolerance_kg,
            self.energy_absolute_tolerance_j,
            self.relative_tolerance,
        ].into_iter().all(f64::is_finite)
            || !(0.0 < self.maximum_relative_mass_exchange
                && self.maximum_relative_mass_exchange < 1.0)
            || !(0.0 < self.maximum_relative_energy_exchange
                && self.maximum_relative_energy_exchange < 1.0)
            || self.mass_absolute_tolerance_kg <= 0.0
            || self.energy_absolute_tolerance_j <= 0.0
            || !(0.0 < self.relative_tolerance && self.relative_tolerance <= 1e-3)
        {
            return Err(NsfDgError::Input(
                "finite reservoir requires relative exchange bounds in (0,1), positive absolute balances and relative tolerance in (0,1e-3]",
            ));
        }
        Ok(())
    }
}

/// Retained source family of a finite frozen-composition reservoir.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NsfFiniteReservoirSource {
    /// Original NASA9 calorics, transport sources and ClosedGasParcel.
    Thermochemical,
    /// Original bounded named mixture with its declared constant heat capacity.
    NamedMixture,
}

/// Accepted finite storage shared by named-mixture and thermochemical sources.
/// This numerical view does not replace the retained material/composition owner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsfFiniteReservoirInventory {
    pub aperture: usize,
    pub volume_m3: f64,
    pub mass_kg: f64,
    pub gas: GasState,
    /// Same sensible chart as the original NSF total-energy flux [J].
    pub sensible_energy_j: f64,
    pub energy_reference_j_kg: f64,
    pub source_kind: NsfFiniteReservoirSource,
}

/// Original simultaneous heat/volume receipt for the post-exchange source.
/// The midpoint pressure is the work-conjugate effort. No endpoint-pressure
/// substitute or extra acoustic work is included in the original step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsfFiniteReservoirActuationFrame {
    pub midpoint_pressure_pa: f64,
    pub step: GasHeatVolumeStep,
}

/// Accepted chamber storage and the original source exchange that changed it.
/// Positive source mass/energy leaves NSF and enters this finite chamber.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NsfFiniteReservoirFrame {
    pub aperture: usize,
    /// Starting chamber volume, before exchange and optional actuation [m3].
    pub volume_m3: f64,
    pub final_volume_m3: f64,
    pub initial_mass_kg: f64,
    pub final_mass_kg: f64,
    /// Change in retained inventory, including increments below the spacing
    /// of the binary64 material masses reported at the endpoints.
    pub mass_change_kg: f64,
    pub mass_residual_kg: f64,
    pub initial_pressure_pa: f64,
    pub final_pressure_pa: f64,
    pub initial_temperature_k: f64,
    pub final_temperature_k: f64,
    /// Storage in the same fixed sensible chart as the NSF total energy.
    pub initial_sensible_energy_j: f64,
    pub final_sensible_energy_j: f64,
    /// Change in retained sensible energy, including the bounded difference
    /// between the conserved inventory and the rounded material state.
    pub sensible_energy_change_j: f64,
    /// Actual whole-source storage minus streamed energy, supplied heat and
    /// negative work by the gas: Delta U - (E_NSF + Q - W) [J].
    pub energy_residual_j: f64,
    pub energy_reference_j_kg: f64,
    /// Includes pressure work, advection, conduction and viscous work already.
    /// Acoustic pressure work is a diagnostic subset, never a second debit.
    pub source_exchange: NsfReservoirExchange,
    /// Original post-exchange heat/volume step, if explicitly requested.
    pub actuation: Option<NsfFiniteReservoirActuationFrame>,
    /// Flow-reconstruction iterations, zero for the named source's analytic
    /// constant-Cv inverse. Actuator iterations remain in its original receipt.
    pub caloric_iterations: usize,
}

pub(super) struct FiniteReservoir {
    pub(super) aperture: usize,
    gas: Inventory,
    storage: ConservedStorage,
    limits: NsfFiniteReservoirLimits,
}

pub(super) struct Candidate {
    gas: Inventory,
    storage: ConservedStorage,
    frame: NsfFiniteReservoirFrame,
}

/// Conserved extensive quantities plus the original sensible chart at the
/// rounded material temperature. The chart advances through direct caloric
/// increments, so repeated projection cannot reintroduce formation-energy
/// cancellation or discard sub-ULP thermal changes.
#[derive(Clone, Copy)]
struct ConservedStorage {
    mass_kg: Dd,
    sensible_energy_j: Dd,
    specific_sensible_j_kg: Dd,
}

impl ConservedStorage {
    fn new(gas: &Inventory) -> Self {
        let mass_kg = Dd::from_f64(gas.mass_kg());
        let specific_sensible_j_kg = Dd::from_f64(gas.sensible_specific_energy_j_kg());
        Self {
            mass_kg,
            sensible_energy_j: mass_kg * specific_sensible_j_kg,
            specific_sensible_j_kg,
        }
    }
}

fn material(error: GasEnergyError) -> NsfDgError {
    if error == GasEnergyError::Cancelled {
        NsfDgError::Cancelled
    } else {
        NsfDgError::FiniteReservoir(error)
    }
}

impl FiniteReservoir {
    /// Bind the same original material inventory for either acoustic assembly.
    /// The caller separately admits its cold history and attachment ownership.
    pub(super) fn bind<L: Lattice3<27>>(
        zone: &NsfGrid3<L>, aperture: usize, volume_m3: f64,
        limits: NsfFiniteReservoirLimits, gate: &CancelGate,
    ) -> Result<Self, NsfDgError> {
        poll(gate)?;
        limits.validate()?;
        if !volume_m3.is_finite() || volume_m3 <= 0.0 {
            return Err(NsfDgError::Input(
                "finite reservoir requires one cold positive volume and a source distinct from passive radiation",
            ));
        }
        let opening = zone.reservoir_aperture_at(aperture).ok_or(NsfDgError::Input(
            "finite reservoir requires an existing selected transverse opening",
        ))?;
        if opening.state.velocity_m_s != [0.0; 3] {
            return Err(NsfDgError::Input(
                "a quiescent finite rigid reservoir cannot prescribe ghost momentum",
            ));
        }
        let gas = Inventory::new(zone.medium(), opening.state, volume_m3,
            zone.temperature_window_k(), gate)?;
        let authored_mass = opening.state.density_kg_m3 * volume_m3;
        let mass_residual = gas.mass_kg() - authored_mass;
        let sensible = gas.sensible_specific_energy_j_kg();
        let storage = gas.mass_kg() * sensible;
        if ![authored_mass, mass_residual, sensible, storage].into_iter().all(f64::is_finite)
            || authored_mass <= 0.0 || storage == 0.0
            || mass_residual.abs() > limits.mass_absolute_tolerance_kg
        {
            return Err(NsfDgError::Input(
                "finite reservoir initial source inventory or sensible energy is unrepresentable",
            ));
        }
        poll(gate)?;
        let storage = ConservedStorage::new(&gas);
        Ok(Self { aperture, gas, storage, limits })
    }

    pub(super) fn thermochemical(&self) -> Option<&ClosedGasParcel> {
        self.gas.thermochemical()
    }

    pub(super) fn inventory(&self) -> NsfFiniteReservoirInventory {
        NsfFiniteReservoirInventory {
            aperture: self.aperture,
            volume_m3: self.gas.volume_m3(),
            mass_kg: self.gas.mass_kg(),
            gas: *self.gas.state(),
            sensible_energy_j: self.storage.sensible_energy_j.to_f64(),
            energy_reference_j_kg: self.gas.energy_reference_j_kg(),
            source_kind: self.gas.source_kind(),
        }
    }

    pub(super) const fn limits(&self) -> &NsfFiniteReservoirLimits {
        &self.limits
    }

    pub(super) fn admit_drive(
        owner: Option<&Self>, drive: NsfDgDrive,
    ) -> Result<(), NsfDgError> {
        match (owner, drive) {
            (Some(owner), NsfDgDrive::FiniteReservoir { aperture })
                if owner.aperture == aperture => Ok(()),
            (Some(owner), NsfDgDrive::FiniteReservoirActuation {
                aperture, maximum_relative_volume_change, ..
            }) if owner.aperture == aperture => {
                if !drive.is_finite()
                    || !(0.0 < maximum_relative_volume_change
                        && maximum_relative_volume_change < 1.0)
                {
                    return Err(NsfDgError::Input(
                        "finite source actuation requires finite rates and a relative volume bound in (0,1)",
                    ));
                }
                Ok(())
            }
            (None, NsfDgDrive::FiniteReservoir { .. }
                | NsfDgDrive::FiniteReservoirActuation { .. }) => Err(NsfDgError::Input(
                "finite reservoir drive requires its attached inventory",
            )),
            (Some(_), _) => Err(NsfDgError::Input(
                "an attached finite reservoir exclusively owns its selected source control",
            )),
            (None, _) => Ok(()),
        }
    }

    pub(super) fn state<L: Lattice3<27>>(
        &self, zone: &NsfGrid3<L>,
    ) -> Result<NsfOpenState, NsfDgError> {
        let gas = self.gas.state();
        zone.reservoir_aperture_state_for(self.aperture, gas.pressure, gas.temperature)
            .map_err(NsfDgError::Flow)
    }
}

impl<L: Lattice3<27>> NsfDg<L> {
    /// Attach one finite source to an existing quiescent transverse opening.
    ///
    /// Its initial density and temperature come from that opening. The SAME
    /// named-mixture or thermochemical medium supplies pressure, composition,
    /// caloric reference and all transport properties. Source laws stay intact.
    /// Only finite-reservoir drives are admitted while this owner is attached.
    /// A distinct opening may retain passive radiation in either binding order.
    ///
    /// Incoming resolved kinetic energy thermalizes in this well-mixed chamber.
    /// There is no stored chamber momentum or extra acoustic p*Q debit. Explicit
    /// actuation uses the retained source's original calorics and simultaneous
    /// heat/volume work; a passive source retains its volume.
    pub fn with_finite_reservoir(
        mut self,
        aperture: usize,
        volume_m3: f64,
        limits: NsfFiniteReservoirLimits,
        gate: &CancelGate,
    ) -> Result<Self, NsfDgError> {
        poll(gate)?;
        limits.validate()?;
        if self.steps != 0 || self.finite_reservoir.is_some()
            || !volume_m3.is_finite() || volume_m3 <= 0.0
            || self.reservoir_radiation_at(aperture).is_some()
        {
            return Err(NsfDgError::Input(
                "finite reservoir requires one cold positive volume and a source distinct from passive radiation",
            ));
        }
        self.finite_reservoir = Some(FiniteReservoir::bind(
            &self.zone, aperture, volume_m3, limits, gate,
        )?);
        Ok(self)
    }

    /// Accepted original NASA9 parcel; None for a named-mixture inventory.
    /// Use finite_reservoir_inventory for either source family. Failed trials
    /// leave both forms of retained storage unchanged.
    pub fn finite_reservoir(&self) -> Option<&ClosedGasParcel> {
        self.finite_reservoir.as_ref().and_then(FiniteReservoir::thermochemical)
    }

    /// Accepted finite storage and its source family, without losing named gas
    /// inventories merely because they do not have a NASA9 parcel receipt.
    pub fn finite_reservoir_inventory(&self) -> Option<NsfFiniteReservoirInventory> {
        self.finite_reservoir.as_ref().map(FiniteReservoir::inventory)
    }

    pub fn finite_reservoir_aperture(&self) -> Option<usize> {
        self.finite_reservoir.as_ref().map(|owner| owner.aperture)
    }

    pub fn finite_reservoir_limits(&self) -> Option<&NsfFiniteReservoirLimits> {
        self.finite_reservoir.as_ref().map(FiniteReservoir::limits)
    }

    pub(super) fn admit_finite_reservoir_drive(
        &self, drive: NsfDgDrive,
    ) -> Result<(), NsfDgError> {
        FiniteReservoir::admit_drive(self.finite_reservoir.as_ref(), drive)
    }

    pub(super) fn finite_reservoir_state(
        &self, aperture: usize,
    ) -> Result<NsfOpenState, NsfDgError> {
        self.admit_finite_reservoir_drive(NsfDgDrive::FiniteReservoir { aperture })?;
        self.finite_reservoir.as_ref()
            .expect("admitted finite reservoir").state(&self.zone)
    }

    pub(super) fn step_with_finite_reservoir(
        &mut self, aperture: usize, drive: NsfDgDrive, gate: &CancelGate,
    ) -> Result<NsfDgFrame, NsfDgError> {
        poll(gate)?;
        self.admit_finite_reservoir_drive(drive)?;
        let state = self.finite_reservoir_state(aperture)?;
        if self.upstream.is_some() {
            self.step_with_upstream_conditions(0.0, &[(aperture, state)], drive, gate)
        } else {
            self.step_with_boundary_conditions(
                NsfBoundaryDrive::IncomingCharacteristic(0.0), &[(aperture, state)], drive, gate,
            )
        }
    }
}

/// Refuse a held-source interval if ANY prefix permitted by the original total
/// variations can leave the caloric bracket or consume its admitted inventory.
/// All four energy/mass corners are checked; sensible energy may have either sign.
fn admit_envelope(
    owner: &FiniteReservoir, exchange: &NsfReservoirExchange, gate: &CancelGate,
) -> Result<(), NsfDgError> {
    poll(gate)?;
    let old = &owner.gas;
    let storage = owner.storage;
    let mass = storage.mass_kg.to_f64();
    let sensible = storage.specific_sensible_j_kg.to_f64();
    let energy = storage.sensible_energy_j.to_f64();
    let dm = exchange.mass_out_kg;
    let de = exchange.total_energy_out_j;
    let mv = exchange.mass_exchange_variation_kg;
    let ev = exchange.energy_exchange_variation_j;
    if ![mass, sensible, energy, dm, de, mv, ev].into_iter().all(f64::is_finite)
        || mass <= 0.0 || energy == 0.0 || mv < 0.0 || ev < 0.0
        || mv < dm.abs() * (1.0 - 64.0 * f64::EPSILON)
        || ev < de.abs() * (1.0 - 64.0 * f64::EPSILON)
        || mv > owner.limits.maximum_relative_mass_exchange * mass
        || ev > owner.limits.maximum_relative_energy_exchange * energy.abs()
    {
        return Err(NsfDgError::Input(
            "finite reservoir interval exceeds its original mass or sensible-energy movement bound",
        ));
    }
    if mv == 0.0 && ev == 0.0 && dm == 0.0 && de == 0.0 {
        return Ok(());
    }
    // Outward rounding encloses signed-reduction roundoff as well as every
    // chronological prefix. These are whole original substep transfers.
    let mass_variation = Dd::from_f64(mv.max(dm.abs()).next_up());
    let energy_variation = Dd::from_f64(ev.max(de.abs()).next_up());
    let low_mass = (storage.mass_kg - mass_variation).to_f64().next_down();
    let high_mass = (storage.mass_kg + mass_variation).to_f64().next_up();
    let low_energy = (storage.sensible_energy_j - energy_variation).to_f64().next_down();
    let high_energy = (storage.sensible_energy_j + energy_variation).to_f64().next_up();
    let temperature = old.state().temperature;
    let window = old.temperature_window_k();
    let lower_change = old.specific_energy_change(temperature, window[0],
        "original caloric source refused the finite reservoir lower energy envelope",
    )?;
    let upper_change = old.specific_energy_change(temperature, window[1],
        "original caloric source refused the finite reservoir upper energy envelope",
    )?;
    let lower = sensible + lower_change;
    let upper = sensible + upper_change;
    if ![low_mass, high_mass, low_energy, high_energy, lower, upper]
        .into_iter().all(f64::is_finite)
        || low_mass <= 0.0 || lower >= upper
        || [low_energy, high_energy].into_iter().any(|e| {
            [low_mass, high_mass].into_iter().any(|m| {
                let value = e / m;
                !value.is_finite() || value.next_down() < lower || value.next_up() > upper
            })
        })
    {
        return Err(NsfDgError::Input(
            "finite reservoir substep envelope can leave its original caloric branch; refine the interval",
        ));
    }
    old.admit_domain_envelope(low_mass, high_mass, low_energy, high_energy, gate)?;
    poll(gate)
}

/// Prepare only after the original fluid/acoustic solution is admitted.
/// No accepted inventory, ghost, clock or acoustic history is changed here.
pub(super) fn prepare<L: Lattice3<27>>(
    owner: Option<&FiniteReservoir>,
    fluid: &NsfCharacteristicTrial<'_, L>,
    drive: NsfDgDrive,
    dt: f64,
    gate: &CancelGate,
) -> Result<Option<Candidate>, NsfDgError> {
    let Some(owner) = owner else { return Ok(None); };
    poll(gate)?;
    if !owner.gas.matches_source(fluid.grid().medium(), fluid.grid().temperature_window_k())
    {
        return Err(NsfDgError::Input("finite reservoir and NSF must retain identical source laws and energy reference"));
    }
    let exchange = *fluid.reservoir_exchange_at(owner.aperture).ok_or(NsfDgError::Input(
        "finite reservoir lost its original indexed conservative exchange",
    ))?;
    if exchange.aperture != owner.aperture {
        return Err(NsfDgError::Input("finite reservoir exchange changed its original owner"));
    }
    prepare_exchange(owner, exchange, drive, dt, gate, |gas| {
        // A supported material state must also satisfy the original NSF
        // viscosity, temperature-ratio and Mach admission at this opening.
        fluid.grid().reservoir_aperture_state_for(owner.aperture, gas.pressure, gas.temperature)
            .map(|_| ()).map_err(NsfDgError::Flow)
    }).map(Some)
}

fn prepare_exchange(
    owner: &FiniteReservoir,
    exchange: NsfReservoirExchange,
    drive: NsfDgDrive,
    dt: f64,
    gate: &CancelGate,
    admit_state: impl Fn(&GasState) -> Result<(), NsfDgError>,
) -> Result<Candidate, NsfDgError> {
    admit_envelope(owner, &exchange, gate)?;
    let old = &owner.gas;
    let before = owner.storage;
    let dm = exchange.mass_out_kg;
    let de = exchange.total_energy_out_j;
    let target_mass = before.mass_kg + Dd::from_f64(dm);
    let mass_change = (target_mass - before.mass_kg).to_f64();
    let mass_residual = mass_change - dm;
    let mass_allowance = owner.limits.mass_absolute_tolerance_kg
        + owner.limits.relative_tolerance * (mass_change.abs() + dm.abs());
    if !target_mass.hi.is_finite() || !target_mass.lo.is_finite() || target_mass.hi <= 0.0
        || !mass_residual.is_finite() || !mass_allowance.is_finite()
        || mass_residual.abs() > mass_allowance
        || (dm != 0.0 && (mass_change == 0.0 || mass_change.is_sign_positive() != dm.is_sign_positive()))
    {
        return Err(NsfDgError::Input("finite reservoir cannot exhaust or lose a streamed mass increment"));
    }
    // Form the specific sensible-energy request from the conserved inventory.
    // The NSF energy already contains pressure work, advection, and heat.
    let flow_energy = before.sensible_energy_j + Dd::from_f64(de);
    let thermal = flow_energy - target_mass * before.specific_sensible_j_kg;
    let change = (thermal / target_mass).to_f64();
    if !thermal.hi.is_finite() || !thermal.lo.is_finite() || !change.is_finite()
        || (thermal != Dd::ZERO && change == 0.0)
    {
        return Err(NsfDgError::Input("finite reservoir thermal increment is unrepresentable"));
    }
    let projected_change = old.rounded_energy_increment(change)?;
    let (mut gas, iterations) = if projected_change == 0.0 && target_mass.hi == before.mass_kg.hi {
        (old.clone(), 0)
    } else {
        old.reconstruct_energy_change(target_mass.hi, projected_change, gate)?
    };
    let audit = |gas: &Inventory, actuation: Option<NsfFiniteReservoirActuationFrame>| {
        admit_state(gas.state())?;
        let (heat, work) = actuation.map_or((0.0, 0.0), |receipt|
            (receipt.step.supplied_heat_j, receipt.step.work_by_gas_j));
        let expected_dd = Dd::from_f64(de) + Dd::from_f64(heat) - Dd::from_f64(work);
        let expected = expected_dd.to_f64();
        let sensible_energy_j = before.sensible_energy_j + expected_dd;
        let stored_dd = sensible_energy_j - before.sensible_energy_j;
        let stored = stored_dd.to_f64();
        let energy_residual = (stored_dd - expected_dd).to_f64();
        let du = old.specific_energy_change(old.state().temperature, gas.state().temperature,
            "original caloric source refused the finite reservoir storage audit",
        )?;
        let specific_sensible_j_kg = before.specific_sensible_j_kg + Dd::from_f64(du);
        let projected_mass = Dd::from_f64(gas.mass_kg());
        let mass_projection = (projected_mass - target_mass).to_f64();
        let energy_projection = (projected_mass * specific_sensible_j_kg - sensible_energy_j).to_f64();
        let energy_allowance = owner.limits.energy_absolute_tolerance_j
            + owner.limits.relative_tolerance
                * (stored.abs() + de.abs() + heat.abs() + work.abs());
        if ![heat, work, expected, du, stored, sensible_energy_j.hi, sensible_energy_j.lo,
            energy_residual, energy_allowance, mass_projection, energy_projection]
            .into_iter().all(f64::is_finite)
            || mass_projection.abs() > mass_allowance
            || energy_projection.abs() > energy_allowance
            || energy_residual.abs() > energy_allowance
            || (expected != 0.0 && (stored == 0.0
                || stored.is_sign_positive() != expected.is_sign_positive()))
        {
            return Err(NsfDgError::Input(
                "finite reservoir actual source inventory failed mass or sensible-energy conservation",
            ));
        }
        let storage = ConservedStorage { mass_kg: target_mass, sensible_energy_j, specific_sensible_j_kg };
        let frame = NsfFiniteReservoirFrame {
            aperture: owner.aperture,
            volume_m3: old.volume_m3(),
            final_volume_m3: gas.volume_m3(),
            initial_mass_kg: old.mass_kg(),
            final_mass_kg: gas.mass_kg(),
            mass_change_kg: mass_change,
            mass_residual_kg: mass_residual,
            initial_pressure_pa: old.state().pressure,
            final_pressure_pa: gas.state().pressure,
            initial_temperature_k: old.state().temperature,
            final_temperature_k: gas.state().temperature,
            initial_sensible_energy_j: before.sensible_energy_j.to_f64(),
            final_sensible_energy_j: sensible_energy_j.to_f64(),
            sensible_energy_change_j: stored,
            energy_residual_j: energy_residual,
            energy_reference_j_kg: old.energy_reference_j_kg(),
            source_exchange: exchange,
            actuation,
            caloric_iterations: iterations,
        };
        Ok((storage, frame))
    };
    // First certify the original flow exchange independently, so later heat or
    // work cannot conceal its loss. All candidates remain private throughout.
    let (mut storage, mut frame) = audit(&gas, None)?;
    if let NsfDgDrive::FiniteReservoirActuation {
        aperture, volume_rate_m3_s, heat_power_w, maximum_relative_volume_change,
    } = drive {
        let initial_volume = gas.volume_m3();
        let volume_change = volume_rate_m3_s * dt;
        let heat = heat_power_w * dt;
        let final_volume = initial_volume + volume_change;
        let volume_allowance = maximum_relative_volume_change * initial_volume;
        if aperture != owner.aperture
            || ![dt, volume_rate_m3_s, heat_power_w, maximum_relative_volume_change,
                volume_change, heat, final_volume, volume_allowance]
                .into_iter().all(f64::is_finite)
            || dt <= 0.0 || final_volume <= 0.0 || volume_allowance <= 0.0
            || !(0.0 < maximum_relative_volume_change
                && maximum_relative_volume_change < 1.0)
            || (volume_rate_m3_s != 0.0 && volume_change == 0.0)
            || (heat_power_w != 0.0 && heat == 0.0)
            || (volume_change != 0.0 && final_volume == initial_volume)
            || volume_change.abs() > volume_allowance
            || (final_volume - initial_volume).abs() > volume_allowance
        {
            return Err(NsfDgError::Input(
                "finite reservoir actuation loses an increment or exceeds its positive bounded volume movement; refine the interval",
            ));
        }
        // The original simultaneous update supplies BOTH the endpoint and its
        // work-conjugate midpoint pressure. Do not apply isentropic motion and
        // heat sequentially or debit NSF/acoustic pressure work a second time.
        let (next, receipt, midpoint) = gas.midpoint_heat_volume(
            final_volume, heat, &owner.limits, gate,
        )?;
        // Work uses this actual conservative midpoint, so it must be a valid
        // original NSF source stage as well as a supported material state.
        admit_state(&midpoint)?;
        if next.mass_kg().to_bits() != gas.mass_kg().to_bits() {
            return Err(NsfDgError::Input(
                "finite reservoir closed heat/volume work changed retained mass",
            ));
        }
        let energy_movement = exchange.energy_exchange_variation_j
            + receipt.step.supplied_heat_j.abs() + receipt.step.work_by_gas_j.abs();
        if !energy_movement.is_finite()
            || energy_movement > owner.limits.maximum_relative_energy_exchange
                * before.sensible_energy_j.to_f64().abs()
        {
            return Err(NsfDgError::Input(
                "finite reservoir exchange, heat and volume work exceed the combined sensible-energy movement bound",
            ));
        }
        (storage, frame) = audit(&next, Some(receipt))?;
        gas = next;
    }
    poll(gate)?;
    Ok(Candidate { gas, storage, frame })
}

/// Infallible publication after the caller's final cancellation poll and audits.
pub(super) fn publish(
    owner: &mut Option<FiniteReservoir>, candidate: Option<Candidate>,
) -> Option<NsfFiniteReservoirFrame> {
    candidate.map(|candidate| {
        let owner = owner.as_mut().expect("prepared finite reservoir owner");
        owner.gas = candidate.gas;
        owner.storage = candidate.storage;
        candidate.frame
    })
}
