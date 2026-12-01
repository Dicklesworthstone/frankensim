//! Full-energy boundary using the shared passive fixed-clock piston.

use super::{DgEulerSpatial, MAX_COMPONENTS, MAX_SPECIES};
use crate::dg::nonlinear::radiation::PistonMemory;
use fs_gas::multicomponent::{Cell, Conserved, Error, MixtureGas, StorageOutletTransfer};
use fs_math::det;

/// Accepted thermochemical and mechanical exchange at the right outlet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DgEulerRadiationReport {
    /// Outward species mass in source order with zero padding [kg].
    pub exterior_species_kg: [f64; MAX_SPECIES],
    /// Outward total energy carried by the conservative flux [J].
    pub exterior_energy_j: f64,
    /// Outward physical entropy carried with the gas [J/K].
    pub exterior_entropy_j_k: f64,
    /// Energy accepted by the stationary reference reservoir after acoustic work [J].
    pub reservoir_energy_j: f64,
    /// Outward acoustic work from the independently contracted gas flux [J].
    pub radiation_work_j: f64,
    /// Signed piston history storage change [J].
    pub storage_change_j: f64,
    /// Loss from the positive-lag squares and the within-step stage variance [J].
    pub dissipation_j: f64,
    /// Defect in the split of acoustic work into storage and loss [J].
    pub work_residual_j: f64,
    /// Physical outward volumetric flow of the trace at each SSP stage [m³/s].
    pub stage_volume_flows_m3_s: [f64; 2],
}

#[derive(Clone, Copy)]
pub(super) struct RadiationFace {
    trace: [f64; MAX_COMPONENTS],
    flow: f64,
    volume_flow: f64,
}

impl RadiationFace {
    pub(super) fn trace(&self, n: usize) -> Cell<'_> {
        Cell {
            partial_densities: &self.trace[..n],
            momentum: self.trace[n],
            energy: self.trace[n + 1],
        }
    }
}

pub(super) struct RadiationOutlet {
    pub(super) reservoir: Conserved,
    memory: PistonMemory,
    density: f64,
    sound: f64,
    area: f64,
    pub(super) face: Option<RadiationFace>,
    trial_flow: f64,
}

impl RadiationOutlet {
    pub(super) fn new(
        spatial: &DgEulerSpatial<'_>,
        ambient_densities: &[f64],
        dt: f64,
    ) -> Result<Self, Error> {
        let material = &spatial.duct.gas;
        let area = *spatial.face_areas.last().expect("admitted right face");
        let reservoir = spatial
            .gas
            .conserved(ambient_densities, 0.0, material.pressure)?;
        let p = spatial.gas.primitive(reservoir.as_cell(), || false)?;
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 * a.abs().max(b.abs());
        if !close(p.density, material.density)
            || !close(p.sound_speed, material.sound_speed)
            || !close(p.temperature, material.temperature)
        {
            return Err(Error::Invalid(
                "radiation reservoir and material stamp disagree",
            ));
        }
        let transit = 2.0 * det::sqrt(area / core::f64::consts::PI) / p.sound_speed;
        let scale = dt * area * p.density * p.sound_speed.powi(3);
        let memory = PistonMemory::new(dt, transit, scale).map_err(Error::Invalid)?;
        Ok(Self {
            reservoir,
            memory,
            density: p.density,
            sound: p.sound_speed,
            area,
            face: None,
            trial_flow: 0.0,
        })
    }

    pub(super) fn prepare(&mut self, dt: f64) -> Result<(), Error> {
        self.memory.prepare(dt).map_err(Error::Invalid)
    }

    pub(super) fn storage_j(&self) -> f64 {
        self.memory.stored()
    }

    pub(super) fn commit(&mut self) {
        self.memory.commit(self.trial_flow);
    }

    pub(super) fn flux(
        &mut self,
        gas: &MixtureGas,
        interior: Cell<'_>,
        flux: &mut [f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<f64, Error> {
        let n = gas.species_count();
        let (gain, held) = self.memory.coefficients();
        let mut face = RadiationFace {
            trace: [0.0; MAX_COMPONENTS],
            flow: 0.0,
            volume_flow: 0.0,
        };
        let (p, _) = gas.subsonic_right_impedance_trace(
            interior,
            self.reservoir.as_cell(),
            [gain * self.sound / self.density, held * self.sound.powi(2)],
            &mut face.trace[..n + 2],
            &mut *cancelled,
        )?;
        face.volume_flow = self.area * p.velocity;
        for (i, value) in flux[..n].iter_mut().enumerate() {
            *value = face.volume_flow * face.trace[i];
        }
        flux[n] = face.volume_flow * face.trace[n] + self.area * p.pressure;
        flux[n + 1] = face.volume_flow * (face.trace[n + 1] + p.pressure);
        let mass_flow = flux[..n].iter().sum::<f64>();
        face.flow = mass_flow / (self.area * self.density * self.sound);
        self.face = Some(face);
        Ok(p.velocity.abs() + p.sound_speed)
    }

    pub(super) fn report(
        &mut self,
        faces: [RadiationFace; 2],
        transfer: &StorageOutletTransfer,
        dt: f64,
    ) -> Result<DgEulerRadiationReport, Error> {
        let [flow, storage, loss] = self.memory.two_stage_balance(faces.map(|face| face.flow));
        let work = transfer.available_work_j;
        let residual = work - (storage + loss);
        let transported = faces.iter().map(|face| face.flow.abs()).sum::<f64>()
            * (0.5 * dt * self.area * self.density * self.sound.powi(3));
        let tolerance =
            256.0 * f64::EPSILON * transported + 1e-12 * (work.abs() + storage.abs() + loss);
        let reservoir_energy = transfer.energy_j - work;
        if ![flow, storage, loss, residual, tolerance, reservoir_energy]
            .into_iter()
            .all(f64::is_finite)
            || loss < 0.0
            || residual.abs() > tolerance
        {
            return Err(Error::Invalid("piston exterior work and storage balance"));
        }
        self.trial_flow = flow;
        Ok(DgEulerRadiationReport {
            exterior_species_kg: transfer.outward_species_kg(),
            exterior_energy_j: transfer.energy_j,
            exterior_entropy_j_k: transfer.source_entropy_j_k,
            reservoir_energy_j: reservoir_energy,
            radiation_work_j: work,
            storage_change_j: storage,
            dissipation_j: loss,
            work_residual_j: residual,
            stage_volume_flows_m3_s: faces.map(|face| face.volume_flow),
        })
    }
}
