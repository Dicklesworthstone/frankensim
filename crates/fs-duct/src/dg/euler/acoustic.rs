//! Subsonic incident-wave drive and matched termination.

use super::{DgEulerSpatial, MAX_COMPONENTS, MAX_SPECIES};
use fs_gas::multicomponent::{Cell, Conserved, Error, MixtureGas, StorageOutletTransfer};

/// Accepted exchange through a driven or matched acoustic face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DgEulerAcousticReport {
    /// Outward species mass in source order, with zero padding [kg].
    pub exterior_species_kg: [f64; MAX_SPECIES],
    /// Outward total energy [J].
    pub exterior_energy_j: f64,
    /// Outward physical entropy [J/K].
    pub exterior_entropy_j_k: f64,
    /// Outward mechanical work relative to the stationary ambient gas [J].
    pub acoustic_work_j: f64,
}

impl From<&StorageOutletTransfer> for DgEulerAcousticReport {
    fn from(value: &StorageOutletTransfer) -> Self {
        Self {
            exterior_species_kg: value.outward_species_kg(),
            exterior_energy_j: value.energy_j,
            exterior_entropy_j_k: value.source_entropy_j_k,
            acoustic_work_j: value.available_work_j,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AcousticTrace([f64; MAX_COMPONENTS]);

impl AcousticTrace {
    pub(super) fn cell(&self, n: usize) -> Cell<'_> {
        Cell {
            partial_densities: &self.0[..n],
            momentum: self.0[n],
            energy: self.0[n + 1],
        }
    }
}

pub(super) struct AcousticBoundary {
    pub(super) reservoir: Conserved,
    pub(super) trace: Option<AcousticTrace>,
    ambient_pressure_pa: f64,
    area_m2: f64,
    normal: f64,
}

impl AcousticBoundary {
    pub(super) fn new(
        spatial: &DgEulerSpatial<'_>,
        right: bool,
        partial_densities: &[f64],
    ) -> Result<Self, Error> {
        let material = &spatial.duct.gas;
        let reservoir = spatial
            .gas
            .conserved(partial_densities, 0.0, material.pressure)?;
        let p = spatial.gas.primitive(reservoir.as_cell(), || false)?;
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 * a.abs().max(b.abs());
        if !close(p.density, material.density)
            || !close(p.sound_speed, material.sound_speed)
            || !close(p.temperature, material.temperature)
        {
            return Err(Error::Invalid(
                "acoustic reservoir and material stamp disagree",
            ));
        }
        let face = if right {
            spatial.face_areas.len() - 1
        } else {
            0
        };
        Ok(Self {
            reservoir,
            trace: None,
            ambient_pressure_pa: material.pressure,
            area_m2: spatial.face_areas[face],
            normal: if right { 1.0 } else { -1.0 },
        })
    }

    pub(super) fn flux(
        &mut self,
        gas: &MixtureGas,
        inside: Cell<'_>,
        incident_pressure_pa: f64,
        flux: &mut [f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<f64, Error> {
        let n = gas.species_count();
        let mut trace = AcousticTrace([0.0; MAX_COMPONENTS]);
        let p = gas.driven_acoustic_trace(
            inside,
            self.normal,
            [self.ambient_pressure_pa, incident_pressure_pa],
            &mut trace.0[..n + 2],
            &mut *cancelled,
        )?;
        let volume_flow = self.area_m2 * p.velocity;
        for (i, value) in flux[..n].iter_mut().enumerate() {
            *value = volume_flow * trace.0[i];
        }
        flux[n] = volume_flow * trace.0[n] + self.area_m2 * p.pressure;
        flux[n + 1] = volume_flow * (trace.0[n + 1] + p.pressure);
        self.trace = Some(trace);
        Ok(p.velocity.abs() + p.sound_speed)
    }
}
