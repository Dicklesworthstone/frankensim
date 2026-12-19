//! The existing DG reaction iteration around the original simultaneous solve.
use super::*;
use super::super::nonlinear::{NonlinearContactWork, NonlinearInternalStorage, NonlinearTrial, NonlinearTrialWork};

struct MultipleTrial<'a> {
    inner: &'a mut MultiFrictionModalSystem,
    drives: &'a [FrictionDrive],
    obstacle_offsets: Option<&'a [f64]>,
    initial_contact_energy_j: Option<f64>,
    initial_internal_energy_j: Option<f64>,
    frame: Option<MultiFrictionFrame>,
}
impl NonlinearTrial for MultipleTrial<'_> {
    fn core(&self) -> &FrictionModalSystem { &self.inner.core }
    fn stage(&mut self, forces: &[f64], gate: Option<&CancelGate>)
        -> Result<NonlinearTrialWork, ModalFrictionError>
    {
        let frame = self.inner.stage_multiple(forces, self.drives, self.obstacle_offsets, gate)?;
        let mut absolute_drive_work_j = 0.0;
        for port in &self.inner.staged_ports {
            absolute_drive_work_j = finite(absolute_drive_work_j + port.drive_work_j.abs())?;
        }
        let work = NonlinearTrialWork {
            observer_pressure_pa: frame.observer_pressure_pa,
            network_energy_j: frame.network_energy_j,
            drive_work_j: frame.drive_work_j,
            absolute_drive_work_j,
            network_dissipation_j: frame.network_dissipation_j,
            friction_dissipation_j: frame.friction_dissipation_j,
            declared_slip_work_j: frame.declared_slip_work_j,
            internal_storage: self.initial_internal_energy_j.map(|before_energy_j| {
                let series_energy: f64 = self.inner.series_drives.iter()
                    .zip(&self.inner.staged_stretch)
                    .filter_map(|(drive, &stretch)| drive.map(|drive| drive.spring_energy_j(stretch)))
                    .sum();
                let after_energy_j = frame.shear_layer_energy_j + frame.mindlin_energy_j + series_energy;
                // The bows' omitted modes hold F G F / 2 at the staged tractions, and the step's
                // dF G dF / 2 is their declared numerical loss, as in the linear ledger.
                if self.inner.friction_residual.is_some() {
                    NonlinearInternalStorage { before_energy_j,
                        after_energy_j: after_energy_j + frame.friction_residual_energy_j,
                        numerical_loss_j: frame.friction_residual_loss_j }
                } else { NonlinearInternalStorage { before_energy_j, after_energy_j, numerical_loss_j: 0.0 } }
            }),
            contacts: match (&self.inner.obstacles, self.initial_contact_energy_j) {
                (Some(obstacles), Some(before_energy_j)) => {
                    // The accepted energy holds the omitted modes' R G R / 2; the staged
                    // end holds it too, and the step's dR G dR / 2 is its declared loss,
                    // as in the linear ledger.
                    let (after_energy_j, dissipation_j) = if obstacles.has_residual() {
                        (finite(frame.obstacle_energy_j+frame.obstacle_residual_energy_j)?,
                            finite(frame.obstacle_dissipation_j+frame.obstacle_residual_loss_j)?)
                    } else { (frame.obstacle_energy_j, frame.obstacle_dissipation_j) };
                    Some(NonlinearContactWork {
                        before_energy_j,
                        after_energy_j,
                        dissipation_j,
                        work_j: frame.obstacle_work_j,
                        absolute_work_j: obstacles.staged_absolute_work_j()?,
                    })
                },
                (None, None) => None,
                _ => return Err(invalid("nonlinear trial lost its original contact storage").into()),
            },
        };
        self.frame = Some(frame);
        Ok(work)
    }
    fn branch_memory(&self) -> Vec<crate::stribeck_friction::ContactBranch> { self.inner.branches.clone() }
    fn set_branch_memory(&mut self, memory: &[crate::stribeck_friction::ContactBranch]) {
        self.inner.branches.copy_from_slice(memory);
    }
    // Active-set rescues clear `staged_branches` to `Fresh` so Pass 1 keeps its
    // published memory untouched. Inside the reaction iteration's held pass,
    // recover the resolved dry branch from `staged_ports` so a Gauss-Seidel
    // sweep on the next trial stays on a sliding branch instead of restarting
    // from `Fresh` (which prefers `Stuck` inside the cone) and does not count
    // a rescue<->sweep handoff on the same physical partition as a branch flip.
    fn staged_branches(&self) -> Vec<crate::stribeck_friction::ContactBranch> {
        self.inner
            .staged_branches
            .iter()
            .zip(&self.inner.staged_ports)
            .map(|(&branch, port)| {
                if branch != crate::stribeck_friction::ContactBranch::Fresh {
                    return branch;
                }
                match port.regime {
                    ModalFrictionRegime::Sticking => {
                        crate::stribeck_friction::ContactBranch::Stuck
                    }
                    ModalFrictionRegime::Sliding if port.traction_n > 0.0 => {
                        crate::stribeck_friction::ContactBranch::SlidingHigh { positive: true }
                    }
                    ModalFrictionRegime::Sliding if port.traction_n < 0.0 => {
                        crate::stribeck_friction::ContactBranch::SlidingHigh { positive: false }
                    }
                    _ => branch,
                }
            })
            .collect()
    }
    // Read from the staged ports as the rescue reads an accepted frame: a
    // sliding port in its traction's direction, any other port stuck.
    fn hold_partition(&mut self) -> Vec<bool> {
        let staged: Vec<active_set::Branch> = self.inner.staged_ports.iter().map(|port| match port.regime {
            ModalFrictionRegime::Sliding if port.traction_n > 0.0 => active_set::Branch::SlidePos,
            ModalFrictionRegime::Sliding if port.traction_n < 0.0 => active_set::Branch::SlideNeg,
            _ => active_set::Branch::Stuck,
        }).collect();
        let moved = match &self.inner.held_partition {
            Some(before) => staged.iter().zip(before).map(|(now, before)| now != before).collect(),
            None => vec![false; staged.len()],
        };
        self.inner.held_partition = Some(staged);
        moved
    }
    fn release_partition(&mut self) { self.inner.held_partition = None; }
    fn rest_sweeps(&mut self, rest: bool) -> bool {
        self.inner.sweep_to_rest = rest;
        true
    }
}
impl MultiFrictionModalSystem {
    pub(super) fn stage_with_nonlinear(&mut self, external: &[f64],
        drives: &[FrictionDrive], obstacle_offsets: Option<&[f64]>, gate: Option<&CancelGate>)
        -> Result<MultiFrictionFrame, ModalFrictionError>
    {
        // Accepted support offsets, never the pending commanded endpoints.
        let initial_contact_energy_j = self.obstacles.as_ref()
            .map(|obstacles| obstacles.energy(self.components())).transpose()?;
        // Every outer trial starts from the same accepted layer strain and
        // compliant-drive stretch, and the bows' omitted modes from the accepted
        // tractions. stage_multiple only replaces their scratch;
        // publish_step commits them once after the complete DG solve succeeds.
        let initial_internal_energy_j = if self.shear_layers.iter().any(Option::is_some)
            || self.mindlin_contacts.iter().any(Option::is_some)
            || self.series_drives.iter().any(Option::is_some) || self.friction_residual.is_some() {
            let layer_energy: f64 = self.shear_layers.iter().flatten()
                .map(layer::MaterialShearLayer::energy_j).sum();
            let series_energy: f64 = self.series_drives.iter().flatten()
                .map(|drive| drive.spring_energy_j(drive.stretch_m())).sum();
            let mindlin_energy: f64 = self.mindlin_contacts.iter().flatten()
                .map(mindlin::MaterialMindlinContact::energy_j).sum();
            let stored = finite(layer_energy + mindlin_energy + series_energy)?;
            Some(match &self.friction_residual {
                Some(residual) => finite(stored + residual.energy_j()?)?,
                None => stored,
            })
        } else { None };
        let mut state = self.core.nonlinear.take()
            .ok_or_else(|| invalid("nonlinear trial requires retained constitutive storage"))?;
        let result = (|| {
            let mut trial = MultipleTrial { inner: &mut *self, drives,
                obstacle_offsets, initial_contact_energy_j, initial_internal_energy_j, frame: None };
            let correction = state.stage_trial(&mut trial, external, gate)?;
            let mut frame = trial.frame
                .ok_or_else(|| invalid("nonlinear solve accepted no simultaneous mechanical trial"))?;
            frame.observer_pressure_pa = correction.observer_pressure_pa;
            frame.network_energy_j = correction.network_energy_j;
            frame.network_dissipation_j = correction.network_dissipation_j;
            frame.external_work_j = correction.external_work_j;
            frame.energy_residual_j = correction.energy_residual_j;
            frame.energy_tolerance_j = correction.energy_tolerance_j;
            frame.nonlinear = Some(correction.diagnostics);
            Ok(frame)
        })();
        // Restore even on domain, budget, convergence or cancellation failure.
        // Neither the accepted state nor its report was changed by the trials.
        self.core.nonlinear = Some(state);
        result
    }
}
