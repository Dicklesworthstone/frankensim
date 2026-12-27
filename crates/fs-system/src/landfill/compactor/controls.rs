//! The lane follower owns only its sampled controls. Feedback is taken from
//! the last accepted mechanical state, never from Runge–Kutta trial poses.

use std::cell::Cell;
use std::num::NonZeroUsize;
use std::rc::Rc;

use fs_exec::Cx;
use fs_math::det;
use fs_ports::StableId;
use fs_ports::component::{Class, Component, PortSpec, Proposal, Receipt};

use super::{AXLE_X, Compactor, Hands, Job, PUMP_M3_S, STEER_MAX, steer_reach};
use crate::{NodeId, System, SystemBuilder};

/// Observed hinge position, rear/front headings, forward speed, articulation
/// angle and crank speed.
type Feedback = [f64; 7];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Controls {
    pub hands: Hands,
    settling_s: f64,
    pub pass: usize,
    pub lane: usize,
    pub lift: usize,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            hands: Hands {
                direction: 0.0,
                clutch: 0.0,
                gear: 0,
                governor_rpm: 1_000.0,
                brake: 1.0,
                steer: 0.0,
                blade: Compactor::CARRY,
            },
            settling_s: 0.0,
            pass: 0,
            lane: 0,
            lift: 0,
        }
    }
}

struct Operator {
    job: Job,
    ports: [PortSpec; 2],
}

impl Operator {
    fn new(job: Job) -> Self {
        Self {
            job,
            ports: [
                PortSpec::signal_in(
                    StableId::new("feedback").unwrap(),
                    NonZeroUsize::new(7).unwrap(),
                ),
                PortSpec::signal_out(
                    StableId::new("commands").unwrap(),
                    NonZeroUsize::new(6).unwrap(),
                ),
            ],
        }
    }

    fn follow(&self, control: &mut Controls, dt: f64, feedback: Feedback) {
        let [x, y, rear, front, speed, angle, rpm] = feedback;
        let h = &mut control.hands;
        let ahead = if control.pass % 2 == 0 { 1.0 } else { -1.0 };
        let left = Compactor::run_m(&self.job) - ahead * x;
        let coming = left < 0.55 * speed.abs() * speed.abs() + 0.25;
        let steer = if control.settling_s < 1.5 {
            // Keep the operator's sampled brake timer in its own state.
            // The compensated graph clock crosses 1.5 s one tick earlier
            // than the original sequence of binary64 additions at 240 Hz.
            control.settling_s += dt;
            h.brake = 1.0;
            0.0
        } else if coming {
            h.brake = (h.brake + dt / 0.4).min(0.7);
            h.governor_rpm += (1_100.0 - h.governor_rpm) * (dt / 0.35).min(1.0);
            h.clutch = (h.clutch - dt / 0.3).max(0.0);
            if speed.abs() < 0.04 && h.clutch == 0.0 {
                control.pass += 1;
                if control.pass % self.job.passes == 0 {
                    control.lane += 1;
                    if control.lane == self.job.lanes.len() {
                        control.lane = 0;
                        control.lift += 1;
                    }
                }
            }
            h.steer
        } else {
            h.direction = ahead;
            h.brake = (h.brake - dt / 0.3).max(0.0);
            h.clutch = (h.clutch + dt / 0.6).min(1.0);
            h.governor_rpm += (1_900.0 - h.governor_rpm) * (dt / 0.8).min(1.0);
            let heading = if ahead > 0.0 { front } else { rear };
            let error = y + ahead * AXLE_X * det::sin(heading) - self.job.lanes[control.lane];
            let wanted = -ahead * det::atan(error / 3.6);
            (ahead * 1.5 * (wanted - heading)).clamp(-0.6 * STEER_MAX, 0.6 * STEER_MAX)
        };
        // The pump feeds the steering cylinders first. dV/dtheta is also
        // the mechanical lever arm times piston area, by virtual work.
        let flow = PUMP_M3_S * (rpm / 1_900.0).clamp(0.3, 1.1);
        let reach = steer_reach(angle, steer > h.steer).max(1.0e-4);
        let most = 0.7 * flow / reach * dt;
        h.steer += (steer - h.steer).clamp(-most, most);
    }
}

impl Component for Operator {
    type State = Controls;
    type Error = &'static str;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }
    fn class(&self) -> Class {
        Class::NonSmooth
    }
    fn stored_energy_j(&self, _: &Controls) -> Result<f64, Self::Error> {
        // The operator stores commands only. Work is measured at the shafts.
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &Controls,
        dt: f64,
        inputs: &[f64],
        new: &mut Controls,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint().map_err(|_| "operator cancelled")?;
        if !(dt.is_finite() && dt > 0.0)
            || outputs.len() != 6
            || inputs.iter().any(|v| !v.is_finite())
        {
            return Err("invalid operator interval or feedback");
        }
        *new = *old;
        self.follow(
            new,
            dt,
            inputs
                .try_into()
                .map_err(|_| "expected seven feedback signals")?,
        );
        let h = new.hands;
        outputs.copy_from_slice(&[
            h.direction,
            h.clutch,
            h.governor_rpm,
            h.brake,
            h.steer,
            h.blade,
        ]);
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

pub(super) struct OperatorLoop {
    pub system: System,
    node: NodeId,
    feedback: Rc<Cell<Feedback>>,
}

impl OperatorLoop {
    pub fn lower(job: Job) -> Result<Self, String> {
        let mut builder = SystemBuilder::new();
        let node = builder
            .add("operator", Operator::new(job), Controls::default())
            .map_err(|e| e.to_string())?;
        let port = builder.port(node, "feedback").map_err(|e| e.to_string())?;
        let feedback = Rc::new(Cell::new([0.0; 7]));
        let read = Rc::clone(&feedback);
        builder
            .boundary(
                port,
                Box::new(move |_, _, out| out.copy_from_slice(&read.get())),
            )
            .map_err(|e| e.to_string())?;
        Ok(Self {
            system: builder.seal().map_err(|e| e.to_string())?,
            node,
            feedback,
        })
    }

    pub fn controls(&self) -> Controls {
        *self
            .system
            .state::<Controls>(self.node)
            .expect("operator state")
    }

    pub fn advance(
        &mut self,
        feedback: Feedback,
        dt: f64,
        cx: &Cx<'_>,
    ) -> Result<Controls, String> {
        self.feedback.set(feedback);
        self.system.step(dt, cx).map_err(|e| e.to_string())?;
        Ok(self.controls())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
    use fs_ports::component::conformance::{Case, check_component};

    #[test]
    fn controller_changes_lift_only_after_stopping_with_the_clutch_open() {
        let job = Job {
            passes: 1,
            ..Job::default()
        };
        let initial = Controls {
            lane: 2,
            pass: 2,
            settling_s: 1.5,
            ..Controls::default()
        };
        let mut inputs = [Compactor::run_m(&job), 0.0, 0.0, 0.0, 0.1, 0.0, 1_100.0];
        let gate = CancelGate::new_clock_free();
        let key = StreamKey {
            seed: 0,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            let op = Operator::new(job);
            let dt = super::super::MAX_STEP_S;
            let mut next = Controls::default();
            op.propose(&initial, dt, &inputs, &mut next, &mut [0.0; 6], &cx)
                .unwrap();
            assert_eq!((next.pass, next.lane, next.lift), (2, 2, 0));
            inputs[4] = 0.0;
            let case = Case {
                state: &initial,
                stale: &next,
                dt_s: dt,
                inputs: &inputs,
            };
            check_component(&op, &case, &cx).unwrap();
            op.propose(&initial, dt, &inputs, &mut next, &mut [0.0; 6], &cx)
                .unwrap();
            assert_eq!((next.pass, next.lane, next.lift), (3, 0, 1));
        });
    }
}
