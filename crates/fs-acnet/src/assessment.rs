//! The dynamic stability of one declared start under declared events (FE
//! B-W2-ACNET-RMS.4, plan §6.11).
//!
//! A steady-state solve finds an equilibrium and says `not_assessed` about its
//! stability. [`assess_stability`] runs the system from a start through its
//! events ([`run_dynamics`](crate::run_dynamics)) and says where it went: it
//! settles, it is still moving at the horizon, or a state leaves its model's
//! range. That is an answer for this start and these events alone.
//!
//! A start is the slips the elements state, or the equilibrium found from them.
//! The states of a static stall bracket are no start: they bound a motor's
//! voltage and are not a course of its speed.
//!
//! A connected motor that rests under its load from some time to the horizon has
//! stalled. One that comes to rest and starts again has not.

use fs_exec::Cx;
use fs_la::factor::lu;

use crate::dynamics::{imbalance, run_and_settle};
use crate::{
    AcNetError, DynamicsEnd, DynamicsReport, DynamicsSample, ElementKind, NetworkSpec, RmsDynamics,
};

/// The most Newton steps to an equilibrium.
const MAX_EQUILIBRIUM_STEPS: usize = 50;

/// The change of a slip that gives a column of the Jacobian.
const SLIP_STEP: f64 = 1e-6;

/// The least share of a Newton step that is tried.
const LEAST_SHARE: f64 = 1e-6;

/// The variable of a stall ([`StabilityOutcome::LeavesDomain`]).
pub const STALLED: &str = "shaft speed (rad/s), at rest under its load";

/// Where a run starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitialState {
    /// The equilibrium of the network before the events, where the torque of
    /// every connected motor is its load's. It is found from the slips the
    /// elements state.
    Equilibrium,
    /// The slips the elements state, as another study left them.
    Carried,
}

impl InitialState {
    /// Its name in a request and a receipt.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Equilibrium => "equilibrium",
            Self::Carried => "carried",
        }
    }
}

/// What counts as settled, and from where.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StabilityControls {
    /// The start.
    pub initial: InitialState,
    /// How long before the horizon every state must have stopped moving, in
    /// seconds. It lies after the last event and is longer than every tap delay.
    pub settled_over_s: f64,
    /// The largest difference from the last state in that time, in units of each
    /// state's rated value.
    pub settled_within: f64,
}

/// Where the system went.
#[derive(Debug, Clone, PartialEq)]
pub enum StabilityOutcome {
    /// It stopped moving.
    Settles {
        /// Where.
        to_equilibrium: DynamicsSample,
    },
    /// It was still moving at the horizon.
    DoesNotSettle {
        /// Its state there.
        state_at_horizon: DynamicsSample,
    },
    /// A state left the range its model covers, or a motor stalled.
    LeavesDomain {
        /// The state.
        variable: &'static str,
        /// The motor, load or generator.
        element: String,
        /// When, in seconds; for a stall, the first sample at rest.
        time_s: f64,
        /// The value outside; 0 for a stall.
        value: f64,
    },
}

/// One start's answer.
#[derive(Debug, Clone, PartialEq)]
pub struct StabilityAssessment {
    /// Where it started.
    pub initial: InitialState,
    /// Each motor's slip there, in the order of the study's motors.
    pub slips: Vec<f64>,
    /// Where it went.
    pub outcome: StabilityOutcome,
    /// The course between.
    pub run: DynamicsReport,
}

fn bad(element: &str, reason: &'static str) -> AcNetError {
    AcNetError::BadDynamics {
        element: element.to_string(),
        reason,
    }
}

fn not_found(element: &str, reason: &'static str) -> AcNetError {
    AcNetError::EquilibriumNotFound {
        element: element.to_string(),
        reason,
    }
}

fn slip_mut<'a>(network: &'a mut NetworkSpec, id: &str) -> Option<&'a mut f64> {
    let found = network.elements.iter_mut().find(|e| e.id == id);
    match found.map(|e| &mut e.kind) {
        Some(ElementKind::InductionMotor(m)) => Some(&mut m.slip),
        _ => None,
    }
}

/// The place and size of the largest entry.
fn largest(off: &[f64]) -> (usize, f64) {
    let mut found = (0, 0.0);
    for (k, x) in off.iter().enumerate() {
        if x.abs() > found.1 {
            found = (k, x.abs());
        }
    }
    found
}

/// The connected motors, whose slips an equilibrium settles.
struct Balance<'a, 'c> {
    study: &'a RmsDynamics,
    /// Their places in `study.motors`.
    motors: Vec<usize>,
    cx: &'a Cx<'c>,
}

impl Balance<'_, '_> {
    /// How fast each of them would change its speed.
    fn off(&self, network: &NetworkSpec) -> Result<Vec<f64>, AcNetError> {
        let all = imbalance(network, self.study, self.cx)?;
        let off: Vec<f64> = self.motors.iter().map(|k| all[*k]).collect();
        if !off.iter().all(|x| x.is_finite()) {
            return Err(AcNetError::NonFiniteSolution);
        }
        Ok(off)
    }

    fn moved(&self, network: &NetworkSpec, change: &[f64], share: f64) -> NetworkSpec {
        let mut moved = network.clone();
        for (k, d) in self.motors.iter().zip(change) {
            if let Some(slip) = slip_mut(&mut moved, &self.study.motors[*k].element) {
                *slip = share.mul_add(*d, *slip);
            }
        }
        moved
    }

    /// The change of `off` with each slip, by rows.
    fn jacobian(&self, network: &NetworkSpec, off: &[f64]) -> Result<Vec<f64>, AcNetError> {
        let n = self.motors.len();
        let mut jacobian = vec![0.0; n * n];
        for column in 0..n {
            let mut change = vec![0.0; n];
            change[column] = SLIP_STEP;
            let new = self.off(&self.moved(network, &change, 1.0))?;
            for (row, (new, old)) in new.iter().zip(off).enumerate() {
                jacobian[row * n + column] = (new - old) / SLIP_STEP;
            }
        }
        Ok(jacobian)
    }

    fn id(&self, k: usize) -> &str {
        &self.study.motors[self.motors[k]].element
    }

    /// The network at the equilibrium Newton's method reaches from its slips.
    fn settle(&self, network: &NetworkSpec) -> Result<NetworkSpec, AcNetError> {
        const APART: &str = "no slips near the stated ones balance the motors and their loads";
        let n = self.motors.len();
        let (mut at, mut off) = (network.clone(), self.off(network)?);
        for _ in 0..MAX_EQUILIBRIUM_STEPS {
            let (worst, size) = largest(&off);
            let jacobian = self.jacobian(&at, &off)?;
            if size <= self.study.controls.tolerance {
                // Beyond its largest torque a motor slips more as it slips more.
                let falling = (0..n).find(|k| jacobian[k * n + k] <= 0.0);
                return falling.map_or(Ok(at), |k| {
                    Err(not_found(
                        self.id(k),
                        "the slips nearby balance it beyond its largest torque, where it does not stay",
                    ))
                });
            }
            let Ok(factor) = lu(&jacobian, n) else {
                return Err(not_found(self.id(worst), APART));
            };
            let mut change: Vec<f64> = off.iter().map(|x| -x).collect();
            factor.solve(&mut change);
            let mut share = 1.0;
            (at, off) = loop {
                if share < LEAST_SHARE || !change.iter().all(|x| x.is_finite()) {
                    return Err(not_found(self.id(worst), APART));
                }
                let trial = self.moved(&at, &change, share);
                match self.off(&trial) {
                    Ok(new) if largest(&new).1 < size => break (trial, new),
                    Err(AcNetError::Cancelled) => return Err(AcNetError::Cancelled),
                    // A slip out of its range, or a network without a solution.
                    _ => share *= 0.5,
                }
            };
        }
        Err(not_found(self.id(largest(&off).0), APART))
    }
}

/// The motor that stalled first and the time of its first sample at rest.
fn stalled(run: &DynamicsReport, study: &RmsDynamics) -> Option<(String, f64)> {
    let mut first: Option<(String, f64)> = None;
    for (k, shaft) in study.motors.iter().enumerate() {
        let holds = shaft.load.at(0.0);
        let rests = |s: &DynamicsSample| {
            let m = &s.motors[k];
            m.connected
                && m.speed_rad_s <= 0.0
                && holds.as_ref().is_ok_and(|load| m.torque_nm < *load)
        };
        let from = run.samples.iter().rposition(|s| !rests(s));
        let since = run.samples.get(from.map_or(0, |k| k + 1));
        if let Some(s) = since
            && first.as_ref().is_none_or(|(_, t)| s.time_s < *t)
        {
            first = Some((shaft.element.clone(), s.time_s));
        }
    }
    first
}

/// Run `study` on `spec` from the stated start and say where it goes (module
/// docs).
///
/// # Errors
/// - [`AcNetError::BadDynamics`] for controls that are not finite and positive, a
///   settled time that is not after the last event or not longer than every tap
///   delay, and an equilibrium without an event;
/// - [`AcNetError::EquilibriumNotFound`];
/// - every error of [`run_dynamics`](crate::run_dynamics).
pub fn assess_stability(
    spec: &NetworkSpec,
    study: &RmsDynamics,
    controls: &StabilityControls,
    cx: &Cx<'_>,
) -> Result<StabilityAssessment, AcNetError> {
    let (over, within) = (controls.settled_over_s, controls.settled_within);
    if ![over, within].iter().all(|x| x.is_finite() && *x > 0.0) {
        return Err(bad(
            "settled",
            "its time and its difference must be finite and positive",
        ));
    }
    let last = study.events.iter().map(|e| e.time_s).fold(0.0, f64::max);
    if over > study.controls.horizon_s - last {
        return Err(bad(
            "settled",
            "its time must lie between the last event and the horizon",
        ));
    }
    if (study.regulators.iter()).any(|r| over <= r.delay_s.max(r.repeat_delay_s)) {
        return Err(bad(
            "settled",
            "its time must be longer than every tap delay, or a tap may still be due",
        ));
    }
    let start = match controls.initial {
        InitialState::Carried => spec.clone(),
        InitialState::Equilibrium => {
            if study.events.is_empty() {
                return Err(bad(
                    "events",
                    "an equilibrium that no event disturbs says nothing about its stability",
                ));
            }
            let motors = study.motors.iter().enumerate();
            let connected = motors.filter(|(_, m)| !study.disconnected.contains(&m.element));
            let balance = Balance {
                study,
                motors: connected.map(|(k, _)| k).collect(),
                cx,
            };
            if balance.motors.is_empty() {
                spec.clone()
            } else {
                balance.settle(spec)?
            }
        }
    };
    let (run, settled) = run_and_settle(&start, study, over, within, cx)?;
    let outcome = if let DynamicsEnd::LeftDomain {
        time_s,
        variable,
        element,
        value,
    } = &run.end
    {
        StabilityOutcome::LeavesDomain {
            variable,
            element: element.clone(),
            time_s: *time_s,
            value: *value,
        }
    } else if let Some((element, time_s)) = stalled(&run, study) {
        StabilityOutcome::LeavesDomain {
            variable: STALLED,
            element,
            time_s,
            value: 0.0,
        }
    } else {
        let end = run.samples[run.samples.len() - 1].clone();
        if settled {
            StabilityOutcome::Settles {
                to_equilibrium: end,
            }
        } else {
            StabilityOutcome::DoesNotSettle {
                state_at_horizon: end,
            }
        }
    };
    Ok(StabilityAssessment {
        initial: controls.initial,
        slips: run.samples[0].motors.iter().map(|m| m.slip).collect(),
        outcome,
        run,
    })
}
