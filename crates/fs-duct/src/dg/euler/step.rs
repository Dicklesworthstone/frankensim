//! Closed-gas SSP-RK2 with transactional source-state admission.

use super::DgEulerSpatial;
use super::thermal::DgEulerThermalReport;
use super::viscous::{DgEulerViscousReport, ViscousWall};
use fs_gas::multicomponent::{
    ClosedStorageEntropy, Conserved, Error, MixtureEntropyControl, MixtureEntropyReport,
};
use fs_math::dd::Dd;

/// Clock and thermochemical admission controls for one closed Euler DG step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DgEulerStepControl {
    /// Requested upper bound on the accepted duration [s].
    pub maximum_duration_s: f64,
    /// Courant cap on the shortest LGL nodal length, in (0, 1].
    pub cfl: f64,
    /// Source entropy and species balance allowances.
    pub entropy: MixtureEntropyControl,
}

/// Receipt for the duration and actual state change of an accepted closed step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DgEulerStep {
    /// Duration the caller must add to its clock [s].
    pub duration_s: f64,
    /// Number of failed trial durations before acceptance.
    pub retries: usize,
    /// Rejected trials that failed the local entropy gate.
    pub local_entropy_retries: usize,
    /// Actual source entropy change and species continuity.
    pub entropy: MixtureEntropyReport,
    /// Actual signed change in total referenced gas plus wall energy [J].
    pub energy_residual_j: f64,
    /// Smallest signed entropy production divided by its element scale.
    pub minimum_element_entropy_production_relative: f64,
    /// Series work, storage and heat when a viscous wall is bound.
    pub viscous: Option<DgEulerViscousReport>,
    /// Finite thermal storage, reservoir heat and produced entropy.
    pub thermal: Option<DgEulerThermalReport>,
}

/// Physical entropy balance in a common source-normalized chart [J/K].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DgEulerElementEntropy {
    /// Direct source change of physical entropy in the actual committed states.
    pub storage_change_j_k: f64,
    /// Entropy carried in the positive axial direction at the left face.
    pub left_transport_j_k: f64,
    /// Entropy carried in the positive axial direction at the right face.
    pub right_transport_j_k: f64,
    /// Extensive gas heat capacity plus absolute face transports.
    pub scale_j_k: f64,
}

impl DgEulerElementEntropy {
    /// Signed physical entropy produced by this element [J/K].
    pub fn produced_j_k(self) -> f64 {
        (Dd::from_f64(self.storage_change_j_k) - Dd::from_f64(self.left_transport_j_k)
            + Dd::from_f64(self.right_transport_j_k))
        .to_f64()
    }
}

/// Reuses the spatial operator and stage storage over repeated closed steps.
pub struct DgEulerStepper<'a> {
    spatial: DgEulerSpatial<'a>,
    shortest_length_m: f64,
    stage: Vec<Conserved>,
    final_trial: Vec<Conserved>,
    initial_rates: Vec<f64>,
    stage_rates: Vec<f64>,
    initial_fluxes: Vec<f64>,
    element_entropy: Vec<DgEulerElementEntropy>,
    trial_entropy: Vec<DgEulerElementEntropy>,
    viscous: Option<ViscousWall>,
}

const MAX_ATTEMPTS: usize = 16;
const ENERGY_RELATIVE_TOLERANCE: f64 = 1e-12;
const ENTROPY_RELATIVE_TOLERANCE: f64 = 1e-14;

impl<'a> DgEulerSpatial<'a> {
    /// Prepare the time-stepping workspace for the admitted closed, inviscid duct.
    pub fn into_stepper(self) -> DgEulerStepper<'a> {
        let species = self.gas.species_count();
        let nodes = self.volumes.len();
        let elements = self.duct.elements.len();
        let initial_fluxes = vec![0.0; self.exterior_fluxes.len()];
        let shortest_length_m = self
            .duct
            .elements
            .iter()
            .flat_map(|element| {
                self.duct
                    .lgl
                    .weights
                    .iter()
                    .map(move |weight| 0.5 * element.length * weight)
            })
            .fold(f64::INFINITY, f64::min);
        let stage = vec![
            Conserved {
                partial_densities: vec![0.0; species],
                momentum: 0.0,
                energy: 0.0,
            };
            nodes
        ];
        DgEulerStepper {
            spatial: self,
            shortest_length_m,
            final_trial: stage.clone(),
            stage,
            initial_rates: vec![0.0; nodes * (species + 2)],
            stage_rates: vec![0.0; nodes * (species + 2)],
            initial_fluxes,
            element_entropy: Vec::with_capacity(elements),
            trial_entropy: vec![DgEulerElementEntropy::default(); elements],
            viscous: None,
        }
    }

    pub(super) fn into_viscous_stepper(self, wall: ViscousWall) -> DgEulerStepper<'a> {
        let mut stepper = self.into_stepper();
        stepper.viscous = Some(wall);
        stepper
    }
}

impl DgEulerStepper<'_> {
    /// LGL weights including the local geometric volume [m³].
    pub fn nodal_volumes_m3(&self) -> &[f64] {
        self.spatial.nodal_volumes_m3()
    }

    /// Balances of the last accepted transport leg, in axial element order.
    /// For a split wall step these cover the inviscid leg between wall updates.
    pub fn last_element_entropy(&self) -> &[DgEulerElementEntropy] {
        &self.element_entropy
    }

    /// Accepted viscous pole storage [J] for a stepper with a series wall.
    pub fn viscous_wall_storage_j(&self) -> Option<f64> {
        self.viscous
            .as_ref()
            .map(|wall| wall.storage_j(&self.spatial.volumes))
    }

    /// Accepted thermal wall energy including signed reservoir heat [J].
    pub fn thermal_wall_energy_j(&self) -> Option<f64> {
        self.viscous
            .as_ref()?
            .thermal
            .as_ref()
            .map(|wall| wall.storage_j(&self.spatial.volumes))
    }

    /// Worst relative pressure-shunt reconstruction error on the bound band.
    pub fn thermal_shunt_relative_error(&self) -> Option<f64> {
        self.viscous
            .as_ref()?
            .thermal
            .as_ref()
            .map(|wall| wall.shunt_error())
    }

    /// Advance the given state using fixed subcell weights in both SSP stages.
    ///
    /// The requested duration is capped by the acoustic clock and may be
    /// halved to meet stage and final caloric, entropy and conservation gates.
    /// The caller advances its clock by the returned duration after success.
    /// No state is published on cancellation or exhausted retries.
    pub fn advance(
        &mut self,
        states: &mut [Conserved],
        subcell_fractions: &[f64],
        control: DgEulerStepControl,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<DgEulerStep, Error> {
        let mut viscous = self.viscous.take();
        let result = self.advance_inner(
            states,
            subcell_fractions,
            control,
            viscous.as_mut(),
            &mut cancelled,
        );
        self.viscous = viscous;
        result
    }

    fn advance_inner(
        &mut self,
        states: &mut [Conserved],
        subcell_fractions: &[f64],
        control: DgEulerStepControl,
        mut wall: Option<&mut ViscousWall>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<DgEulerStep, Error> {
        if !(control.maximum_duration_s.is_finite()
            && control.maximum_duration_s > 0.0
            && control.cfl > 0.0
            && control.cfl <= 1.0
            && control.entropy.absolute_tolerance_j_k.is_finite()
            && control.entropy.absolute_tolerance_j_k >= 0.0
            && (0.0..=1e-3).contains(&control.entropy.relative_species_tolerance))
        {
            return Err(Error::Invalid("full-energy Euler DG step controls"));
        }
        let initial_speed = if wall.is_some() {
            self.viscous_initial_speed(states, subcell_fractions, cancelled)?
        } else {
            self.prepare_transport(states, subcell_fractions, cancelled)?
        };
        self.trial_entropy.resize(
            self.spatial.duct.elements.len(),
            DgEulerElementEntropy::default(),
        );
        let mut duration_s = control
            .maximum_duration_s
            .min((control.cfl * self.shortest_length_m) / initial_speed);
        let mut local_entropy_retries = 0;
        for retries in 0..MAX_ATTEMPTS {
            if duration_s <= 0.0 {
                return Err(Error::Invalid(
                    "unrepresentable full-energy Euler DG duration",
                ));
            }
            let attempt = match wall.as_deref_mut() {
                Some(wall) => self
                    .attempt_with_wall(
                        wall,
                        states,
                        subcell_fractions,
                        control,
                        duration_s,
                        cancelled,
                    )
                    .map(|(entropy, energy, minimum, wall, thermal)| {
                        (entropy, energy, minimum, Some(wall), thermal)
                    }),
                None => self
                    .attempt(states, subcell_fractions, control, duration_s, cancelled)
                    .map(|(entropy, energy, minimum)| (entropy, energy, minimum, None, None)),
            };
            match attempt {
                Ok((
                    entropy,
                    energy_residual_j,
                    minimum_element_entropy_production_relative,
                    viscous,
                    thermal,
                )) => {
                    if cancelled() {
                        return Err(Error::Cancelled);
                    }
                    states.swap_with_slice(&mut self.final_trial);
                    core::mem::swap(&mut self.element_entropy, &mut self.trial_entropy);
                    if let Some(wall) = wall {
                        wall.commit();
                    }
                    return Ok(DgEulerStep {
                        duration_s,
                        retries,
                        local_entropy_retries,
                        entropy,
                        energy_residual_j,
                        minimum_element_entropy_production_relative,
                        viscous,
                        thermal,
                    });
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(last) if retries + 1 == MAX_ATTEMPTS => {
                    return Err(Error::StepRetries {
                        attempts: MAX_ATTEMPTS,
                        last: Box::new(last),
                    });
                }
                Err(error) => {
                    local_entropy_retries +=
                        usize::from(matches!(error, Error::LocalEntropyDecrease { .. }));
                    duration_s *= 0.5;
                }
            }
        }
        unreachable!("the last bounded attempt returns")
    }

    fn prepare_transport(
        &mut self,
        states: &[Conserved],
        subcell_fractions: &[f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<f64, Error> {
        let residual = self.spatial.residual_with_subcell_blend(
            states,
            subcell_fractions,
            &mut self.initial_rates,
            cancelled,
        )?;
        self.initial_fluxes
            .copy_from_slice(&self.spatial.exterior_fluxes);
        Ok(residual.maximum_signal_speed_m_s)
    }

    // A wall half-step changes the first transport state, so only the clock
    // and source admission use the original state. The transport rate and
    // entropy flux are assembled once that half-step has completed.
    fn viscous_initial_speed(
        &self,
        states: &[Conserved],
        subcell_fractions: &[f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<f64, Error> {
        self.spatial.validate_field(states, subcell_fractions)?;
        let support = &states[0].partial_densities;
        let mut speed = 0.0_f64;
        for state in states {
            let primitive = self
                .spatial
                .gas
                .primitive(state.as_cell(), &mut *cancelled)?;
            if state
                .partial_densities
                .iter()
                .zip(support)
                .any(|(&a, &b)| (a == 0.0) != (b == 0.0))
            {
                return Err(Error::Invalid(
                    "full-energy Euler DG requires common species support",
                ));
            }
            speed = speed.max(primitive.velocity.abs() + primitive.sound_speed);
        }
        Ok(speed)
    }

    fn attempt_with_wall(
        &mut self,
        wall: &mut ViscousWall,
        states: &[Conserved],
        subcell_fractions: &[f64],
        control: DgEulerStepControl,
        dt: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<
        (
            MixtureEntropyReport,
            f64,
            f64,
            DgEulerViscousReport,
            Option<DgEulerThermalReport>,
        ),
        Error,
    > {
        let (first, thermal_first) = wall.begin(&self.spatial, states, dt, cancelled)?;
        let speed = self.prepare_transport(&wall.pre_transport, subcell_fractions, cancelled)?;
        self.check_clock(speed, dt, control.cfl)?;
        let (_, _, minimum) = self.attempt(
            &wall.pre_transport,
            subcell_fractions,
            control,
            dt,
            cancelled,
        )?;
        let (last, thermal_last) = wall.end(&self.spatial, &mut self.final_trial, cancelled)?;
        let viscous = DgEulerViscousReport {
            work_from_gas_j: first.work_from_gas_j + last.work_from_gas_j,
            storage_change_j: first.storage_change_j + last.storage_change_j,
            heat_j: first.heat_j + last.heat_j,
            maximum_relative_work_residual: first
                .maximum_relative_work_residual
                .max(last.maximum_relative_work_residual),
        };
        let thermal = thermal_first
            .zip(thermal_last)
            .map(|(first, last)| first.combine(last));
        let wall_change = viscous.storage_change_j
            + thermal.map_or(0.0, |t| t.storage_change_j + t.reservoir_heat_j);
        let balance = self.energy_balance(states, wall_change)?;
        let entropy = self.spatial.gas.admit_closed_storage_entropy_with_wall(
            states,
            &self.final_trial,
            &self.spatial.volumes,
            thermal.map_or(0.0, |t| t.wall_entropy_change_j_k),
            control.entropy,
            cancelled,
        )?;
        Ok((entropy, balance, minimum, viscous, thermal))
    }

    fn check_clock(&self, speed: f64, dt: f64, maximum: f64) -> Result<(), Error> {
        let observed = dt * (speed / self.shortest_length_m);
        if observed > maximum * (1.0 + 8.0 * f64::EPSILON) {
            return Err(Error::CflExceeded { observed, maximum });
        }
        Ok(())
    }

    fn attempt(
        &mut self,
        states: &[Conserved],
        subcell_fractions: &[f64],
        control: DgEulerStepControl,
        dt: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(MixtureEntropyReport, f64, f64), Error> {
        let n = self.spatial.gas.species_count();
        let m = n + 2;
        for ((stage, old), rate) in self
            .stage
            .iter_mut()
            .zip(states)
            .zip(self.initial_rates.chunks_exact(m))
        {
            for (k, next) in stage.partial_densities.iter_mut().enumerate() {
                *next = old.partial_densities[k] + dt * rate[k];
            }
            stage.momentum = old.momentum + dt * rate[n];
            stage.energy = old.energy + dt * rate[n + 1];
        }
        let stage = self.spatial.residual_with_subcell_blend(
            &self.stage,
            subcell_fractions,
            &mut self.stage_rates,
            &mut *cancelled,
        )?;
        self.check_clock(stage.maximum_signal_speed_m_s, dt, control.cfl)?;
        // The SSP convex combination in increment form keeps an untouched
        // conservative coordinate identical even at the smallest magnitudes.
        let finish = |old, initial, stage| old + dt * (0.5 * initial + 0.5 * stage);
        for (((trial, old), initial_rate), stage_rate) in self
            .final_trial
            .iter_mut()
            .zip(states)
            .zip(self.initial_rates.chunks_exact(m))
            .zip(self.stage_rates.chunks_exact(m))
        {
            for (k, next) in trial.partial_densities.iter_mut().enumerate() {
                *next = finish(old.partial_densities[k], initial_rate[k], stage_rate[k]);
                if (*next > 0.0) != (old.partial_densities[k] > 0.0) {
                    return Err(Error::Invalid(
                        "full-energy Euler DG changed species support",
                    ));
                }
            }
            trial.momentum = finish(old.momentum, initial_rate[n], stage_rate[n]);
            trial.energy = finish(old.energy, initial_rate[n + 1], stage_rate[n + 1]);
        }
        let (entropy, minimum_production) = self.measure_entropy(states, control, dt, cancelled)?;
        Ok((
            entropy,
            self.energy_balance(states, 0.0)?,
            minimum_production,
        ))
    }

    fn energy_balance(&self, states: &[Conserved], wall_change_j: f64) -> Result<f64, Error> {
        let mut energy_scale = Dd::ZERO;
        let mut energy_residual = Dd::from_f64(wall_change_j);
        for ((old, next), &volume) in states
            .iter()
            .zip(&self.final_trial)
            .zip(&self.spatial.volumes)
        {
            let v = Dd::from_f64(volume);
            energy_scale = energy_scale + v * Dd::from_f64(old.energy.abs());
            energy_residual =
                energy_residual + v * (Dd::from_f64(next.energy) - Dd::from_f64(old.energy));
        }
        let energy_residual_j = energy_residual.to_f64();
        let tolerance = ENERGY_RELATIVE_TOLERANCE * energy_scale.to_f64();
        if !energy_residual_j.is_finite()
            || !tolerance.is_finite()
            || energy_residual_j.abs() > tolerance
        {
            return Err(Error::Invalid("full-energy Euler DG total-energy balance"));
        }
        Ok(energy_residual_j)
    }

    fn measure_entropy(
        &mut self,
        states: &[Conserved],
        control: DgEulerStepControl,
        dt: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(MixtureEntropyReport, f64), Error> {
        let account = self.spatial.gas.prepare_closed_storage_entropy(
            states,
            &self.spatial.volumes,
            control.entropy,
            &mut *cancelled,
        )?;
        let n = self.spatial.duct.lgl.nodes.len();
        let m = self.spatial.gas.species_count() + 2;
        self.trial_entropy.fill(DgEulerElementEntropy::default());
        for face in 1..self.trial_entropy.len() {
            let left_node = face * n - 1;
            let area = self.spatial.face_areas[face];
            let offset = face * m;
            let initial_flux = &self.initial_fluxes[offset..offset + m];
            let stage_flux = &self.spatial.exterior_fluxes[offset..offset + m];
            let initial = transport(&account, states, left_node, initial_flux, area, cancelled)?;
            let stage = transport(
                &account,
                &self.stage,
                left_node,
                stage_flux,
                area,
                cancelled,
            )?;
            let transfer = dt * (0.5 * initial + 0.5 * stage);
            // The same integral leaves the left element and enters the right.
            // Reflecting ends start at zero and have no physical transport.
            self.trial_entropy[face - 1].right_transport_j_k = transfer;
            self.trial_entropy[face].left_transport_j_k = transfer;
        }
        let entropy = account.admit_trial(
            &self.final_trial,
            |node, change, capacity| {
                let element = &mut self.trial_entropy[node / n];
                element.storage_change_j_k += change;
                element.scale_j_k += capacity;
            },
            &mut *cancelled,
        )?;
        let mut minimum = f64::INFINITY;
        for (element, ledger) in self.trial_entropy.iter_mut().enumerate() {
            ledger.scale_j_k += ledger.left_transport_j_k.abs() + ledger.right_transport_j_k.abs();
            let produced = ledger.produced_j_k();
            let relative = produced / ledger.scale_j_k;
            if !relative.is_finite()
                || !ledger.scale_j_k.is_finite()
                || relative < -ENTROPY_RELATIVE_TOLERANCE
            {
                return Err(Error::LocalEntropyDecrease {
                    element,
                    produced_j_k: produced,
                    scale_j_k: ledger.scale_j_k,
                });
            }
            minimum = minimum.min(relative);
        }
        Ok((entropy, minimum))
    }
}

fn transport(
    account: &ClosedStorageEntropy<'_>,
    states: &[Conserved],
    left_node: usize,
    flux: &[f64],
    area: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<f64, Error> {
    account.face_transport_w_k(
        [states[left_node].as_cell(), states[left_node + 1].as_cell()],
        flux,
        area,
        cancelled,
    )
}
