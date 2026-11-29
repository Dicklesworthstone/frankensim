//! Both original molecular/source owners in one shared-piston speed solve.

use super::initial_duration;
use crate::body_force::{BodyForce, ForceControl};
use crate::dynamics::piston::{
    MechanicalExchange, Piston, PistonControl, PistonLoad, PistonStep, PistonSuspension,
    SuspendedPistonStep, mechanical_report, solve_boxed, suspension, validate,
};
use crate::multicomponent::Error as FlowError;
use crate::multicomponent::dissipation::{DissipationControl, DissipationOperator, TransportLaw};
use crate::multicomponent::reactive::piston::molecular::MovingMolecularTrial;
use crate::multicomponent::reactive::{
    ReactingEuler1d, ReactiveError, ReactiveStepControl, ReactiveStepReport, poll, positive, sum,
};
use fs_qty::Time;

/// Both complete original chamber reports from the same accepted speed trial.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReactiveSharedPistonGasReport {
    /// Left chemistry/transport report, including both molecular half reports.
    pub left: ReactiveStepReport,
    /// Right chemistry/transport report, in its own original source order.
    pub right: ReactiveStepReport,
    /// Physical chemical-energy changes [J], ordered [left, right].
    /// Each chamber uses its own species-reference changes exactly once.
    pub gas_energy_change_j: [f64; 2],
}

impl ReactingEuler1d {
    /// Advance two reacting, diffusing chambers through one finite-mass piston.
    ///
    /// Each candidate midpoint speed runs the original D/C/A/C/D composition
    /// independently in both chambers at one common duration. The left ends
    /// move at [0, speed], the right ends at [speed, 0]. Pressure and longitudinal
    /// molecular stress use those same velocities and their actual integrated
    /// impulses and work in the original scalar mechanical solve. The gas
    /// pressures are both resolved; the supplied force excludes their loads.
    ///
    /// Both original transport laws, species banks, energy references and
    /// chemistry controls remain distinct. D uses the old then moved physical
    /// meshes; C uses the corresponding actual cell volumes. Fourier heat and
    /// Maxwell--Stefan/Soret/Dufour transport retain the supplied original law.
    /// Walls are impermeable and adiabatic. No species, conductive heat or
    /// thermal storage crosses the shared piston; finite piston heat requires
    /// a separate jointly owned thermal inventory.
    ///
    /// Complete endpoint chemical gas energies, piston kinetic storage and
    /// actual applied-force displacement work must balance. Momentum includes
    /// both fixed outer support impulses. No duplicate heat-release or viscous
    /// heating source is added. Symmetric splitting alone proves neither an
    /// accuracy order nor entropy stability.
    ///
    /// A shortened acoustic interval restarts both whole field compositions
    /// and the speed root. Reusable native trial fields, reactors and molecular
    /// workspaces own all proposals. Both fields, clocks, moved meshes, bound
    /// molecular geometries and piston publish together after the final poll.
    /// The two molecular controls are ordered [left, right]; original source
    /// domains and explicit parabolic work budgets remain authoritative.
    ///
    /// # Errors
    /// Invalid source/geometry, clock mismatch, source or transport refusal,
    /// unresolved balances, exhausted retries or cancellation preserves every
    /// accepted physical owner and both molecular geometry bindings.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_shared_piston_and_dissipation<L: TransportLaw, R: TransportLaw>(
        &mut self,
        right: &mut ReactingEuler1d,
        left_operator: &mut DissipationOperator<L>,
        right_operator: &mut DissipationOperator<R>,
        piston: &mut Piston,
        maximum_duration: Time,
        controls: ReactiveStepControl,
        dissipation_controls: [DissipationControl; 2],
        external_force_n: f64,
        piston_controls: PistonControl,
        cancelled: impl FnMut() -> bool,
    ) -> Result<PistonStep<ReactiveSharedPistonGasReport>, ReactiveError> {
        self.step_with_shared_piston_dissipation_suspension(
            right,
            left_operator,
            right_operator,
            piston,
            maximum_duration,
            controls,
            dissipation_controls,
            external_force_n,
            None,
            piston_controls,
            [None; 2],
            cancelled,
        )
        .map(|step| step.piston)
    }

    /// Advance two independently accelerated reacting molecular chambers.
    ///
    /// Each chamber keeps its own source field, material law and force controls.
    /// Their original forced molecular trials share one midpoint piston speed
    /// and accepted duration. The source arrays and controls are [left, right].
    /// Only actual pressure and viscous traction exchange momentum with the
    /// piston; the complete balance removes each external body impulse/work
    /// once and retains both fixed outer support impulses.
    ///
    /// # Errors
    /// Any source, Mach, geometry, balance or cancellation refusal preserves
    /// both chambers, clocks, molecular bindings and the shared piston.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_shared_piston_dissipation_and_body_force<L: TransportLaw, R: TransportLaw>(
        &mut self,
        right: &mut ReactingEuler1d,
        left_operator: &mut DissipationOperator<L>,
        right_operator: &mut DissipationOperator<R>,
        piston: &mut Piston,
        maximum_duration: Time,
        controls: ReactiveStepControl,
        dissipation_controls: [DissipationControl; 2],
        external_force_n: f64,
        piston_controls: PistonControl,
        forces: [BodyForce<'_>; 2],
        force_controls: [ForceControl; 2],
        cancelled: impl FnMut() -> bool,
    ) -> Result<PistonStep<ReactiveSharedPistonGasReport>, ReactiveError> {
        self.step_with_shared_piston_dissipation_suspension(
            right,
            left_operator,
            right_operator,
            piston,
            maximum_duration,
            controls,
            dissipation_controls,
            external_force_n,
            None,
            piston_controls,
            [
                Some((forces[0], force_controls[0])),
                Some((forces[1], force_controls[1])),
            ],
            cancelled,
        )
        .map(|step| step.piston)
    }

    /// Couple both original reacting molecular fields to a suspended piston.
    ///
    /// Each original D/C/A/C/D proposal includes the shared spring and damper
    /// in its midpoint-speed equation. Both actual pressure and molecular-stress
    /// impulses retain their conjugate wall work. The accepted balance includes
    /// both physical chemical energies, kinetic and spring storage, and the
    /// independent mechanical damper loss. Original gas viscous heating remains
    /// in the molecular owner; suspension damping is a distinct exported loss.
    ///
    /// The stationary suspension is held over the complete reported step;
    /// caller changes to stiffness or anchor between calls own their work.
    /// Source, geometry, thermal-boundary and work-budget limits remain those of
    /// [`Self::step_with_shared_piston_and_dissipation`].
    ///
    /// # Errors
    /// Any source, pressure/work or suspension refusal, or cancellation, leaves
    /// both accepted fields, clocks, piston and molecular bindings unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_shared_suspended_piston_and_dissipation<L: TransportLaw, R: TransportLaw>(
        &mut self,
        right: &mut ReactingEuler1d,
        left_operator: &mut DissipationOperator<L>,
        right_operator: &mut DissipationOperator<R>,
        piston: &mut Piston,
        maximum_duration: Time,
        controls: ReactiveStepControl,
        dissipation_controls: [DissipationControl; 2],
        external_force_n: f64,
        suspension: PistonSuspension,
        piston_controls: PistonControl,
        cancelled: impl FnMut() -> bool,
    ) -> Result<SuspendedPistonStep<ReactiveSharedPistonGasReport>, ReactiveError> {
        self.step_with_shared_piston_dissipation_suspension(
            right,
            left_operator,
            right_operator,
            piston,
            maximum_duration,
            controls,
            dissipation_controls,
            external_force_n,
            Some(suspension),
            piston_controls,
            [None; 2],
            cancelled,
        )
    }

    /// Include the original finite spring storage and mechanical damper loss.
    ///
    /// The stationary suspension participates in the same shared speed root as
    /// both forced molecular fields. Its heat export remains distinct from gas
    /// viscous heating and body work. Direct piston weight belongs in the
    /// supplied external force; it is not inferred from either gas source.
    ///
    /// # Errors
    /// Source, suspension, balance, geometry or cancellation refusal preserves
    /// every accepted owner and both geometry bindings.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_shared_suspended_piston_dissipation_and_body_force<
        L: TransportLaw,
        R: TransportLaw,
    >(
        &mut self,
        right: &mut ReactingEuler1d,
        left_operator: &mut DissipationOperator<L>,
        right_operator: &mut DissipationOperator<R>,
        piston: &mut Piston,
        maximum_duration: Time,
        controls: ReactiveStepControl,
        dissipation_controls: [DissipationControl; 2],
        external_force_n: f64,
        suspension: PistonSuspension,
        piston_controls: PistonControl,
        forces: [BodyForce<'_>; 2],
        force_controls: [ForceControl; 2],
        cancelled: impl FnMut() -> bool,
    ) -> Result<SuspendedPistonStep<ReactiveSharedPistonGasReport>, ReactiveError> {
        self.step_with_shared_piston_dissipation_suspension(
            right,
            left_operator,
            right_operator,
            piston,
            maximum_duration,
            controls,
            dissipation_controls,
            external_force_n,
            Some(suspension),
            piston_controls,
            [
                Some((forces[0], force_controls[0])),
                Some((forces[1], force_controls[1])),
            ],
            cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_with_shared_piston_dissipation_suspension<L: TransportLaw, R: TransportLaw>(
        &mut self,
        right: &mut ReactingEuler1d,
        left_operator: &mut DissipationOperator<L>,
        right_operator: &mut DissipationOperator<R>,
        piston: &mut Piston,
        maximum_duration: Time,
        controls: ReactiveStepControl,
        dissipation_controls: [DissipationControl; 2],
        external_force_n: f64,
        suspension: Option<PistonSuspension>,
        piston_controls: PistonControl,
        mut forcing: [Option<(BodyForce<'_>, ForceControl)>; 2],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<SuspendedPistonStep<ReactiveSharedPistonGasReport>, ReactiveError> {
        poll(&mut cancelled)?;
        for (side, flow) in [&self.accepted, &right.accepted].into_iter().enumerate() {
            if let Some((force, force_controls)) = forcing[side] {
                force_controls.admit::<FlowError>()?;
                if force.admit::<FlowError>(flow.cell_count(), &mut cancelled)? {
                    for i in 0..flow.cell_count() {
                        let primitive = flow
                            .gas()
                            .primitive(flow.cell(i).expect("admitted cell"), &mut cancelled)?;
                        force_controls.admit_velocity::<FlowError>(
                            primitive.velocity,
                            primitive.sound_speed,
                        )?;
                    }
                } else {
                    forcing[side] = None;
                }
            }
        }
        let load = PistonLoad {
            exterior_pressure_pa: 0.0,
            external_force_n,
        };
        validate(
            *piston,
            maximum_duration,
            controls.transport,
            load,
            piston_controls,
        )?;
        if controls.maximum_coupling_retries > 32 {
            return Err(ReactiveError::Invalid(
                "shared molecular reacting piston retry budget exceeds 32",
            ));
        }
        for molecular_controls in dissipation_controls {
            molecular_controls.validate()?;
        }
        let mut duration = initial_duration(
            &self.accepted,
            &right.accepted,
            maximum_duration,
            controls,
            piston_controls,
            &mut cancelled,
        )?;
        left_operator.admit_motion(&self.accepted, &mut cancelled)?;
        right_operator.admit_motion(&right.accepted, &mut cancelled)?;
        let before = [self.accepted.totals(), right.accepted.totals()];
        let original_piston = *piston;
        let area = self.accepted.mesh.face_areas()[0];
        let interface = self.accepted.cell_count();
        let suspension = suspension
            .map(|law| law.bind(self.accepted.mesh.positions()[interface]))
            .transpose()?;
        let mut gas_trials = 0;
        let mut last =
            ReactiveError::Invalid("no admissible shared molecular reacting piston increment");
        for retry in 0..=controls.maximum_coupling_retries {
            poll(&mut cancelled)?;
            if !positive(duration)
                || !positive(0.5 * duration)
                || !positive(self.accepted.time + duration - self.accepted.time)
                || !(self.accepted.time + duration).is_finite()
            {
                return Err(ReactiveError::Invalid(
                    "shared molecular reacting piston cannot advance both clocks",
                ));
            }
            let mut shorter_duration = None;
            let attempt = solve_boxed(original_piston.velocity_m_s(), piston_controls, |speed| {
                poll(&mut cancelled)?;
                gas_trials += 1;
                let left = match self.moving_molecular_trial(
                    left_operator,
                    None,
                    before[0],
                    duration,
                    controls,
                    dissipation_controls[0],
                    [0.0, speed],
                    retry,
                    forcing[0],
                    &mut cancelled,
                )? {
                    MovingMolecularTrial::Complete(report) => report,
                    MovingMolecularTrial::Shorter(elapsed) => {
                        shorter_duration = Some(elapsed.value());
                        return Err(ReactiveError::Invalid(
                            "left molecular chamber shortened the shared duration",
                        ));
                    }
                };
                let right_report = match right.moving_molecular_trial(
                    right_operator,
                    None,
                    before[1],
                    duration,
                    controls,
                    dissipation_controls[1],
                    [speed, 0.0],
                    retry,
                    forcing[1],
                    &mut cancelled,
                )? {
                    MovingMolecularTrial::Complete(report) => report,
                    MovingMolecularTrial::Shorter(elapsed) => {
                        shorter_duration = Some(elapsed.value());
                        return Err(ReactiveError::Invalid(
                            "right molecular chamber shortened the shared duration",
                        ));
                    }
                };
                if self.trial.mesh.positions()[interface] != right.trial.mesh.positions()[0]
                    || self.trial.time != right.trial.time
                {
                    return Err(ReactiveError::Invalid(
                        "shared molecular chamber endpoints or clocks diverged",
                    ));
                }
                let exchange = MechanicalExchange {
                    duration_s: duration,
                    momentum_change: sum([
                        left.after.momentum
                            - before[0].momentum
                            - left.flow.transport.source_change.impulse,
                        right_report.after.momentum
                            - before[1].momentum
                            - right_report.flow.transport.source_change.impulse,
                    ]),
                    energy_change: sum([
                        left.accounted_energy_change_j,
                        right_report.accounted_energy_change_j,
                    ]),
                    // MechanicalExchange's left slot is the aggregate fixed
                    // support, and its right slot is the one shared piston.
                    left_impulse: sum([
                        left.boundary_impulse_n_s[0],
                        right_report.boundary_impulse_n_s[1],
                    ]),
                    right_impulse: sum([
                        left.boundary_impulse_n_s[1],
                        right_report.boundary_impulse_n_s[0],
                    ]),
                    right_work: sum([left.boundary_work_j[1], right_report.boundary_work_j[0]]),
                };
                let displacement = self.trial.mesh.positions()[interface]
                    - self.accepted.mesh.positions()[interface];
                let trial_load = match suspension {
                    Some(law) => law.load(load, speed, displacement)?,
                    None => load,
                };
                mechanical_report(
                    ReactiveSharedPistonGasReport {
                        left: left.flow,
                        right: right_report.flow,
                        gas_energy_change_j: [
                            left.gas_energy_change_j,
                            right_report.gas_energy_change_j,
                        ],
                    },
                    exchange,
                    original_piston,
                    trial_load,
                    speed,
                    displacement,
                    area,
                )
                .map(Box::new)
                .map_err(ReactiveError::from)
            })
            .and_then(|report| {
                suspension::finish(suspension, *report, load, duration, piston_controls)
                    .map(Box::new)
                    .map_err(ReactiveError::from)
            });
            match attempt {
                Ok(mut step) => {
                    let report = &mut step.piston;
                    report.gas_trials = gas_trials;
                    poll(&mut cancelled)?;
                    core::mem::swap(&mut self.accepted, &mut self.trial);
                    core::mem::swap(&mut right.accepted, &mut right.trial);
                    left_operator.publish_motion();
                    right_operator.publish_motion();
                    piston.accept(report);
                    return Ok(*step);
                }
                Err(ReactiveError::Cancelled) => return Err(ReactiveError::Cancelled),
                Err(error) => {
                    last = error;
                    duration = shorter_duration.unwrap_or(0.5 * duration);
                }
            }
        }
        Err(ReactiveError::RetryLimit {
            attempts: controls.maximum_coupling_retries + 1,
            last: Box::new(last),
        })
    }
}
