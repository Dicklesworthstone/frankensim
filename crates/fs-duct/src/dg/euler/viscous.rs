//! Passive Bessel series source in the conservative gas energy chart.

use super::DgEulerSpatial;
use super::thermal::{DgEulerThermalReport, ThermalWall};
use fs_gas::multicomponent::{Conserved, Error, MixtureGas};
use fs_math::{dd::Dd, det};
use fs_phs::ZkDiffusive;

/// Extensive mechanical and thermal transfers of one accepted Euler DG step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DgEulerViscousReport {
    /// Work extracted from resolved gas motion by both wall half-steps [J].
    pub work_from_gas_j: f64,
    /// Signed change of viscous pole storage [J].
    pub storage_change_j: f64,
    /// Irreversible slip and static-drag heat deposited into the gas [J].
    pub heat_j: f64,
    /// Largest local relative defect in work minus storage and heat.
    pub maximum_relative_work_residual: f64,
}

struct Pole {
    gain_root: f64,
    rate_root: f64,
    rate: f64,
    integral: f64,
    square_integral: f64,
}

struct Series {
    // Its material density is fixed by the admitted linear wall data. Each
    // arm stores z²/2 per unit volume even when transport changes gas density.
    scale: f64,
    poles: Vec<Pole>,
    drag: f64,
    half_step: f64,
    direct: f64,
    slope: f64,
}

pub(super) struct ViscousWall {
    series: Series,
    accepted: Vec<f64>,
    trial: Vec<f64>,
    pub(super) pre_transport: Vec<Conserved>,
    pub(super) thermal: Option<ThermalWall>,
}

impl ViscousWall {
    pub(super) fn new(
        spatial: &DgEulerSpatial<'_>,
        law: &ZkDiffusive,
        density: f64,
    ) -> Result<Self, Error> {
        let drag = law.series_drag_per_s();
        let terms = law.series_terms();
        if !density.is_finite()
            || density <= 0.0
            || !drag.is_finite()
            || drag < 0.0
            || terms.is_empty()
        {
            return Err(Error::Invalid("invalid full-energy Bessel series"));
        }
        let count = spatial.volumes.len() * terms.len();
        let poles = terms
            .iter()
            .map(|p| Pole {
                gain_root: det::sqrt(p.gain_per_s),
                rate_root: det::sqrt(p.rate_per_s),
                rate: p.rate_per_s,
                integral: 0.0,
                square_integral: 0.0,
            })
            .collect();
        let blank = Conserved {
            partial_densities: vec![0.0; spatial.gas.species_count()],
            momentum: 0.0,
            energy: 0.0,
        };
        Ok(Self {
            series: Series {
                scale: det::sqrt(density),
                poles,
                drag,
                half_step: 0.0,
                direct: 0.0,
                slope: 0.0,
            },
            accepted: vec![0.0; count],
            trial: vec![0.0; count],
            pre_transport: vec![blank; spatial.volumes.len()],
            thermal: None,
        })
    }

    pub(super) fn begin(
        &mut self,
        spatial: &DgEulerSpatial<'_>,
        states: &[Conserved],
        dt: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(DgEulerViscousReport, Option<DgEulerThermalReport>), Error> {
        self.series.prepare(0.5 * dt)?;
        self.trial.copy_from_slice(&self.accepted);
        for (trial, old) in self.pre_transport.iter_mut().zip(states) {
            trial
                .partial_densities
                .copy_from_slice(&old.partial_densities);
            trial.momentum = old.momentum;
            trial.energy = old.energy;
        }
        let viscous = self.series.apply(
            spatial.gas,
            &spatial.volumes,
            &mut self.pre_transport,
            &mut self.trial,
            cancelled,
        )?;
        let thermal = self
            .thermal
            .as_mut()
            .map(|wall| {
                wall.begin(dt)?;
                wall.apply(spatial, &mut self.pre_transport, cancelled)
            })
            .transpose()?;
        Ok((viscous, thermal))
    }

    pub(super) fn end(
        &mut self,
        spatial: &DgEulerSpatial<'_>,
        states: &mut [Conserved],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(DgEulerViscousReport, Option<DgEulerThermalReport>), Error> {
        // Reverse the source ordering around the inviscid transport step.
        let thermal = self
            .thermal
            .as_mut()
            .map(|wall| wall.apply(spatial, states, cancelled))
            .transpose()?;
        let viscous = self.series.apply(
            spatial.gas,
            &spatial.volumes,
            states,
            &mut self.trial,
            cancelled,
        )?;
        Ok((viscous, thermal))
    }

    pub(super) fn commit(&mut self) {
        core::mem::swap(&mut self.accepted, &mut self.trial);
        if let Some(wall) = &mut self.thermal {
            wall.commit();
        }
    }

    pub(super) fn storage_j(&self, volumes: &[f64]) -> f64 {
        self.accepted
            .chunks_exact(self.series.poles.len())
            .zip(volumes)
            .map(|(arms, &v)| 0.5 * v * arms.iter().map(|z| z * z).sum::<f64>())
            .sum()
    }
}

impl Series {
    fn prepare(&mut self, half_step: f64) -> Result<(), Error> {
        if !half_step.is_finite() || half_step <= 0.0 {
            return Err(Error::Invalid("invalid full-energy wall half-step"));
        }
        if self.half_step == half_step {
            return Ok(());
        }
        self.direct = self.drag * half_step;
        self.slope = self.direct;
        let moment = |clock: f64| {
            if clock == 0.0 {
                half_step
            } else {
                half_step * (-det::expm1(-clock) / clock)
            }
        };
        for p in &mut self.poles {
            let clock = p.rate * half_step;
            p.integral = moment(clock);
            p.square_integral = moment(2.0 * clock);
            self.slope += p.gain_root * p.gain_root * p.integral;
        }
        if !self.slope.is_finite() || self.slope <= 0.0 {
            return Err(Error::Invalid("unrepresentable full-energy wall impulse"));
        }
        self.half_step = half_step;
        Ok(())
    }

    fn apply(
        &self,
        gas: &MixtureGas,
        volumes: &[f64],
        states: &mut [Conserved],
        history: &mut [f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<DgEulerViscousReport, Error> {
        let mut report = DgEulerViscousReport::default();
        for ((state, &volume), arms) in states
            .iter_mut()
            .zip(volumes)
            .zip(history.chunks_exact_mut(self.poles.len()))
        {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let density = state.as_cell().density();
            let momentum = state.momentum;
            let velocity = momentum / density;
            let bias: f64 = self
                .poles
                .iter()
                .zip(&*arms)
                .map(|(p, z)| p.gain_root * p.rate_root * z * p.integral)
                .sum();
            // Enforce the momentum work conjugate exactly: held velocity is
            // the mean of the two endpoint velocities at the fixed gas mass.
            let half_scale_over_density = (0.5 * self.scale) / density;
            let x = self.scale
                * ((velocity + half_scale_over_density * bias)
                    / (1.0 + half_scale_over_density * self.scale * self.slope));
            let mut impulse = self.direct * x;
            let mut heat = impulse * x;
            let mut storage = Dd::ZERO;
            let mut storage_scale = 0.0;
            for (pole, y) in self.poles.iter().zip(arms) {
                let old = *y;
                let slip = pole.gain_root.mul_add(x, -pole.rate_root * old);
                let integrated = slip * pole.integral;
                *y = pole.rate_root.mul_add(integrated, old);
                impulse += pole.gain_root * integrated;
                heat += (slip * slip) * pole.square_integral;
                storage = storage
                    + Dd::from_f64(0.5 * (*y + old)) * (Dd::from_f64(*y) - Dd::from_f64(old));
                storage_scale += 0.5 * (old * old + *y * *y);
            }
            let updated = momentum - self.scale * impulse;
            let mean_velocity = 0.5 * velocity + 0.5 * (updated / density);
            let work =
                Dd::from_f64(mean_velocity) * (Dd::from_f64(momentum) - Dd::from_f64(updated));
            let defect = (work - storage - Dd::from_f64(heat)).to_f64();
            let work_scale =
                storage_scale + 0.5 * (velocity * momentum + (updated / density) * updated);
            let relative = defect.abs() / work_scale.max(f64::MIN_POSITIVE);
            if !relative.is_finite()
                || !work_scale.is_finite()
                || !heat.is_finite()
                || heat < 0.0
                || relative > 1e-12
            {
                return Err(Error::Invalid("full-energy Bessel series work balance"));
            }
            state.momentum = updated;
            // -stored equals the sum of resolved kinetic work and irreversible
            // heating. Use this form to preserve the closed energy invariant.
            state.energy = (Dd::from_f64(state.energy) - storage).to_f64();
            gas.primitive(state.as_cell(), &mut *cancelled)?;
            report.work_from_gas_j += volume * work.to_f64();
            report.storage_change_j += volume * storage.to_f64();
            report.heat_j += volume * heat;
            report.maximum_relative_work_residual =
                report.maximum_relative_work_residual.max(relative);
        }
        if ![
            report.work_from_gas_j,
            report.storage_change_j,
            report.heat_j,
        ]
        .iter()
        .all(|x| x.is_finite())
        {
            return Err(Error::Invalid("nonfinite full-energy viscous wall report"));
        }
        Ok(report)
    }
}
