//! Closed-gas SSP-RK2 with transactional source-state admission.

use super::DgEulerSpatial;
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
    /// Actual signed change in total referenced gas energy [J].
    pub energy_residual_j: f64,
    /// Smallest signed entropy production divided by its element scale.
    pub minimum_element_entropy_production_relative: f64,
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
        }
    }
}

impl DgEulerStepper<'_> {
    /// LGL weights including the local geometric volume [m³].
    pub fn nodal_volumes_m3(&self) -> &[f64] {
        self.spatial.nodal_volumes_m3()
    }

    /// Balances of the last accepted step, in axial element order.
    pub fn last_element_entropy(&self) -> &[DgEulerElementEntropy] {
        &self.element_entropy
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
        let initial = self.spatial.residual_with_subcell_blend(
            states,
            subcell_fractions,
            &mut self.initial_rates,
            &mut cancelled,
        )?;
        self.initial_fluxes
            .copy_from_slice(&self.spatial.exterior_fluxes);
        self.trial_entropy.resize(
            self.spatial.duct.elements.len(),
            DgEulerElementEntropy::default(),
        );
        let mut duration_s = control
            .maximum_duration_s
            .min((control.cfl * self.shortest_length_m) / initial.maximum_signal_speed_m_s);
        let mut local_entropy_retries = 0;
        for retries in 0..MAX_ATTEMPTS {
            if duration_s <= 0.0 {
                return Err(Error::Invalid(
                    "unrepresentable full-energy Euler DG duration",
                ));
            }
            let attempt = self.attempt(
                states,
                subcell_fractions,
                control,
                duration_s,
                &mut cancelled,
            );
            match attempt {
                Ok((entropy, energy_residual_j, minimum_element_entropy_production_relative)) => {
                    if cancelled() {
                        return Err(Error::Cancelled);
                    }
                    states.swap_with_slice(&mut self.final_trial);
                    core::mem::swap(&mut self.element_entropy, &mut self.trial_entropy);
                    return Ok(DgEulerStep {
                        duration_s,
                        retries,
                        local_entropy_retries,
                        entropy,
                        energy_residual_j,
                        minimum_element_entropy_production_relative,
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
        let observed = dt * (stage.maximum_signal_speed_m_s / self.shortest_length_m);
        if observed > control.cfl * (1.0 + 8.0 * f64::EPSILON) {
            return Err(Error::CflExceeded {
                observed,
                maximum: control.cfl,
            });
        }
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
        let mut energy_scale = Dd::ZERO;
        let mut energy_residual = Dd::ZERO;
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
        Ok((entropy, energy_residual_j, minimum_production))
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
