//! One sampled G1 feedback graph per rollout. The policy supplies residuals
//! once, outside proposal retries. Only accepted commands reach the ABA solve.

use super::{
    CatalogRobotModel, G1_MODEL_ACTUATORS as JOINTS, G1_POLICY_ACTUATORS as RESIDUALS,
    G1WalkingError, G1WalkingEvaluator, Vec3, requested_torque,
};
use core::cell::RefCell;
use core::num::NonZeroUsize;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortSpec, Proposal, Receipt};
use crate::elements::{ElementError, SignalLimiter};
use crate::{PortRef, System, SystemBuilder};
use std::rc::Rc;

const INPUTS: [(&str, usize); 6] = [
    ("position_rad", JOINTS),
    ("velocity_rad_s", JOINTS),
    ("residual", RESIDUALS),
    ("phase_sine", 1),
    ("angular_velocity_rad_s", 3),
    ("time_s", 1),
];
const PHASE: usize = 2 * JOINTS + RESIDUALS;
const WIDTH: usize = PHASE + 5;

pub(super) fn effort_limits(catalog: &CatalogRobotModel) -> [f64; JOINTS] {
    core::array::from_fn(|i| catalog.joints()[i].effort_newton_metres)
}

struct Feedback {
    ports: Vec<PortSpec>,
    reference: [f64; JOINTS],
    limits: [f64; JOINTS],
}

impl Feedback {
    fn new(evaluator: &G1WalkingEvaluator) -> Self {
        let id = |name| StableId::new(name).expect("static G1 signal name");
        let width = |n| NonZeroUsize::new(n).expect("nonempty G1 signal");
        let mut ports: Vec<_> = INPUTS
            .map(|(name, n)| PortSpec::signal_in(id(name), width(n)))
            .into();
        ports.push(PortSpec::signal_out(id("request_nm"), width(JOINTS)));
        Self {
            ports,
            reference: evaluator.reference_position,
            limits: effort_limits(&evaluator.catalog),
        }
    }
}

impl Component for Feedback {
    type State = ();
    type Error = ElementError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth // The elbow target depends on the absolute phase sine.
    }

    fn stored_energy_j(&self, _: &()) -> Result<f64, ElementError> {
        Ok(0.0)
    }

    fn propose(
        &self,
        _: &(),
        dt_s: f64,
        inputs: &[f64],
        _: &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        if !dt_s.is_finite() || dt_s <= 0.0 || inputs.len() != WIDTH || outputs.len() != JOINTS {
            return Err(ElementError::Law {
                reason: "invalid G1 sample interval or signal width".into(),
            });
        }
        if let Some(&value) = inputs.iter().find(|x| !x.is_finite()) {
            return Err(ElementError::Input { value });
        }
        let (q, rest) = inputs.split_first_chunk::<JOINTS>().expect("checked width");
        let (v, rest) = rest.split_first_chunk::<JOINTS>().expect("checked width");
        let (residual, tail) = rest
            .split_first_chunk::<RESIDUALS>()
            .expect("checked width");
        let request = requested_torque(
            &self.limits,
            &self.reference,
            q,
            v,
            residual,
            tail[0],
            Vec3::new(tail[1], tail[2], tail[3]),
            tail[4],
        );
        if let Some(&value) = request.iter().find(|x| !x.is_finite()) {
            return Err(ElementError::Input { value });
        }
        outputs.copy_from_slice(&request);
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

pub(super) struct Drive {
    system: System,
    output: PortRef,
    sample: Rc<RefCell<[f64; WIDTH]>>,
    dt_s: f64,
    gate: CancelGate,
    pool: ArenaPool,
}

fn refused(error: impl core::fmt::Display) -> G1WalkingError {
    G1WalkingError::Controller(error.to_string())
}

impl Drive {
    pub(super) fn new(evaluator: &G1WalkingEvaluator) -> Result<Self, G1WalkingError> {
        let feedback = Feedback::new(evaluator);
        let upper = feedback.limits.to_vec();
        let limiter =
            SignalLimiter::new(upper.iter().map(|x| -x).collect(), upper).map_err(refused)?;
        let mut builder = SystemBuilder::new();
        let controller = builder.add("feedback", feedback, ()).map_err(refused)?;
        let limits = builder.add("effort_limits", limiter, ()).map_err(refused)?;
        let sample = Rc::new(RefCell::new([0.0; WIDTH]));
        let mut start = 0;
        for (name, width) in INPUTS {
            let port = builder.port(controller, name).map_err(refused)?;
            let values = Rc::clone(&sample);
            let range = start..start + width;
            builder
                .boundary(
                    port,
                    Box::new(move |_, _, out| {
                        out.copy_from_slice(&values.borrow()[range.clone()]);
                    }),
                )
                .map_err(refused)?;
            start += width;
        }
        let request = builder.port(controller, "request_nm").map_err(refused)?;
        let input = builder.port(limits, "input").map_err(refused)?;
        builder.signal(request, input).map_err(refused)?;
        Ok(Self {
            output: builder.port(limits, "output").map_err(refused)?,
            system: builder.seal().map_err(refused)?,
            sample,
            dt_s: evaluator.config.step_s,
            gate: CancelGate::new_clock_free(),
            pool: ArenaPool::new(ArenaConfig::default()),
        })
    }

    pub(super) fn step(
        &mut self,
        step: usize,
        position: &[f64; JOINTS],
        velocity: &[f64; JOINTS],
        residual: &[f64; RESIDUALS],
        phase: f64,
        omega: Vec3,
    ) -> Result<[f64; JOINTS], G1WalkingError> {
        {
            let mut sample = self.sample.borrow_mut();
            sample[..JOINTS].copy_from_slice(position);
            sample[JOINTS..2 * JOINTS].copy_from_slice(velocity);
            sample[2 * JOINTS..PHASE].copy_from_slice(residual);
            sample[PHASE..].copy_from_slice(&[
                phase,
                omega.x,
                omega.y,
                omega.z,
                step as f64 * self.dt_s,
            ]);
        }
        self.pool.scope(|arena| {
            let key = StreamKey {
                seed: 0,
                kernel_id: 0x4731,
                tile: 0,
                iteration: step as u64,
            };
            let cx = Cx::new(
                &self.gate,
                arena,
                key,
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            self.system.step(self.dt_s, &cx).map_err(refused)
        })?;
        Ok(self
            .system
            .last_output(self.output)
            .try_into()
            .expect("catalog width"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ports::component::conformance::{Case, Observed, check_component};

    /// G0. The signal graph bounds every command independently, while the
    /// articulated owner remains responsible for all mechanical work.
    #[test]
    fn feedback_conforms_and_rejects_invalid_samples() -> Result<(), G1WalkingError> {
        let evaluator = G1WalkingEvaluator::new(Default::default())?;
        let mut drive = Drive::new(&evaluator)?;
        let q = evaluator.reference_position;
        let residual = [0.0; RESIDUALS];
        let command = drive.step(0, &q, &[1000.0; JOINTS], &residual, 0.0, Vec3::default())?;
        let limits = effort_limits(&evaluator.catalog);
        assert_eq!(command, limits.map(|x| -x));
        let feedback = Feedback::new(&evaluator);
        drive.pool.scope(|arena| {
            let key = StreamKey {
                seed: 0,
                kernel_id: 0x4731,
                tile: 0,
                iteration: 0,
            };
            let cx = Cx::new(
                &drive.gate,
                arena,
                key,
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let case = Case {
                state: &(),
                stale: &(),
                dt_s: drive.dt_s,
                inputs: &*drive.sample.borrow(),
            };
            assert!(matches!(
                check_component(&feedback, &case, &cx).unwrap(),
                Observed::Stepped { .. }
            ));
        });
        let bad = drive.step(
            1,
            &q,
            &[0.0; JOINTS],
            &[f64::NAN; RESIDUALS],
            0.0,
            Vec3::default(),
        );
        assert!(matches!(bad, Err(G1WalkingError::Controller(_))));
        assert_eq!(drive.system.last_output(drive.output), command);
        let next = drive.step(1, &q, &[-1000.0; JOINTS], &residual, 0.0, Vec3::default())?;
        assert_eq!(next, limits);
        assert_eq!(drive.system.ledger().energy_residual_j(), 0.0);
        Ok(())
    }
}
