//! State-triggered events located by replaying the ordinary coupled step, plus
//! audited atomic component resets and impact heat-impulse routing.

use core::fmt;
use std::collections::BTreeMap;

use fs_exec::Cx;
use fs_ports::component::{
    Carrier, ContractViolation, GuardDirection, PortRole, ResetReceipt, audit_heat_impulse,
    audit_reset,
};

use super::{Checkpoint, CheckpointError, StepReport, System, SystemError};
use crate::erased::OwnerError;
use crate::wiring::{Connection, Driver, NodeId, PortRef, RouteTemperature};

/// Which sign change of a continuous guard counts as an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventDirection {
    /// Either negative-to-nonnegative or positive-to-nonpositive.
    Either,
    /// Negative-to-nonnegative.
    Rising,
    /// Positive-to-nonpositive.
    Falling,
}

impl From<GuardDirection> for EventDirection {
    fn from(direction: GuardDirection) -> Self {
        match direction {
            GuardDirection::Either => Self::Either,
            GuardDirection::Rising => Self::Rising,
            GuardDirection::Falling => Self::Falling,
        }
    }
}

impl EventDirection {
    fn crosses(self, before: f64, after: f64) -> bool {
        match self {
            Self::Either => (before < 0.0 && after >= 0.0) || (before > 0.0 && after <= 0.0),
            Self::Rising => before < 0.0 && after >= 0.0,
            Self::Falling => before > 0.0 && after <= 0.0,
        }
    }

    fn enters_from_zero(self, after: f64) -> bool {
        match self {
            Self::Either => after != 0.0,
            Self::Rising => after > 0.0,
            Self::Falling => after < 0.0,
        }
    }
}

/// Limits for locating a state threshold within one coupled step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventConfig {
    /// Direction of the crossing to locate.
    pub direction: EventDirection,
    /// Largest retained time-bracket width [s], positive and finite.
    /// This is a root-location tolerance, not a trajectory-error bound.
    pub time_tolerance_s: f64,
    /// Maximum additional trial steps after the initial full trial.
    pub max_bisections: u32,
}

impl Default for EventConfig {
    fn default() -> Self {
        Self {
            direction: EventDirection::Either,
            time_tolerance_s: 1.0e-9,
            max_bisections: 64,
        }
    }
}

/// Shared limits for locating the earliest crossing in a set of guards.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventSetConfig {
    /// Largest retained common time-bracket width [s], positive and finite.
    /// This is a root-location tolerance, not a trajectory-error bound.
    pub time_tolerance_s: f64,
    /// Maximum additional trial steps, shared by every guard in the set.
    pub max_bisections: u32,
}

impl Default for EventSetConfig {
    fn default() -> Self {
        let single = EventConfig::default();
        Self {
            time_tolerance_s: single.time_tolerance_s,
            max_bisections: single.max_bisections,
        }
    }
}

/// Two sampled durations from the call's entry state bracketing a guard zero.
///
/// The accepted state is at `upper_dt_s`, on the crossing side. A sampled
/// exact zero has equal endpoints and zero guard values when no other guard
/// may cross earlier. Durations are used instead of differences of absolute
/// timestamps to retain clock precision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventBracket {
    /// Duration before the crossing [s].
    pub lower_dt_s: f64,
    /// Duration on the crossing side [s].
    pub upper_dt_s: f64,
    /// Guard value at the lower duration.
    pub lower_value: f64,
    /// Guard value at the upper duration.
    pub upper_value: f64,
}

/// How an event-aware step ended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EventStatus {
    /// The ordinary step's endpoints do not bracket the requested crossing.
    Advanced,
    /// The guard was exactly zero on entry; no step was taken.
    AtStart,
    /// A crossing was located to the requested time tolerance or sampled exactly.
    Located(EventBracket),
}

/// Accepted result of [`System::step_to_event`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventReport {
    /// Whether the step reached a guard zero.
    pub status: EventStatus,
    /// The single retained ordinary step, or `None` for [`EventStatus::AtStart`].
    pub step: Option<StepReport>,
    /// Accepted absolute simulation time [s].
    pub time_s: f64,
    /// Guard value at the accepted state.
    pub value: f64,
    /// Completed ordinary trial steps, including discarded trials.
    pub trial_steps: u64,
}

/// One guard reached within the earliest common event bracket.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocatedEvent {
    /// Position in the direction slice and guard output slice.
    pub index: usize,
    /// This guard's values at the common lower and upper durations.
    pub bracket: EventBracket,
}

/// How an event-set step ended. Indices are always in declaration order.
#[derive(Debug, Clone, PartialEq)]
pub enum EventSetStatus {
    /// No guard bracketed a crossing in its requested direction.
    Advanced,
    /// Indices of every guard exactly zero on entry; no step was taken.
    AtStart(Vec<usize>),
    /// All requested crossings reached within the earliest common bracket.
    /// These events share a numerical bracket, not necessarily an exact root.
    Located(Vec<LocatedEvent>),
}

/// Accepted result of [`System::step_to_events`].
#[derive(Debug, Clone, PartialEq)]
pub struct EventSetReport {
    /// Whether the step reached any guard zero.
    pub status: EventSetStatus,
    /// The single retained ordinary step, or `None` on entry zeros.
    pub step: Option<StepReport>,
    /// Accepted absolute simulation time [s].
    pub time_s: f64,
    /// Every guard's value at the accepted state, in declaration order.
    pub values: Vec<f64>,
    /// Completed ordinary trial steps, shared by all guards.
    pub trial_steps: u64,
}

/// Why the event-aware step was refused. Every refusal leaves accepted state
/// and accounts as they were on entry.
#[derive(Debug)]
pub enum EventError {
    /// An invalid event-location limit.
    InvalidConfig {
        /// Field that was refused.
        field: &'static str,
    },
    /// The guard returned a nonfinite value.
    InvalidGuard {
        /// Absolute time at which the guard was evaluated [s].
        time_s: f64,
        /// Rejected value.
        value: f64,
    },
    /// No finite, progressing trial could refine this duration bracket.
    /// This includes a component shortening a trial to or before its lower end.
    Resolution {
        /// Lower duration from entry [s].
        lower_dt_s: f64,
        /// Upper duration from entry [s].
        upper_dt_s: f64,
    },
    /// The allowed bisections were spent before the time tolerance was met.
    Bisections {
        /// Number of additional trials completed.
        count: u32,
        /// Last bracket; no endpoint from it was retained.
        bracket: EventBracket,
    },
    /// The ordinary driver refused, including cancellation.
    Step(SystemError),
    /// Accepted state could not be captured or restored.
    Checkpoint(CheckpointError),
}

impl fmt::Display for EventError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field } => write!(f, "invalid event configuration: {field}"),
            Self::InvalidGuard { time_s, value } => {
                write!(f, "event guard at {time_s} s must be finite, got {value}")
            }
            Self::Resolution {
                lower_dt_s,
                upper_dt_s,
            } => write!(
                f,
                "cannot refine event interval [{lower_dt_s}, {upper_dt_s}] s from entry"
            ),
            Self::Bisections { count, bracket } => write!(
                f,
                "event bisection budget exhausted after {count} trials with interval [{}, {}] s",
                bracket.lower_dt_s, bracket.upper_dt_s
            ),
            Self::Step(error) => fmt::Display::fmt(error, f),
            Self::Checkpoint(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for EventError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Step(error) => Some(error),
            Self::Checkpoint(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SystemError> for EventError {
    fn from(error: SystemError) -> Self {
        Self::Step(error)
    }
}

impl From<CheckpointError> for EventError {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(error)
    }
}

/// Why an event-set step was refused. Every refusal restores entry state and
/// accounts, including last-step allowances.
#[derive(Debug)]
pub enum EventSetError {
    /// At least one guard and direction are required.
    EmptySet,
    /// An invalid shared event-location limit.
    InvalidConfig {
        /// Field that was refused.
        field: &'static str,
    },
    /// A guard was not written or returned a nonfinite value.
    InvalidGuard {
        /// Position of the first invalid output in declaration order.
        index: usize,
        /// Absolute time at which the guards were evaluated [s].
        time_s: f64,
        /// Rejected value; unwritten outputs are initialized to NaN.
        value: f64,
    },
    /// No finite, progressing trial could refine the common duration bracket.
    Resolution {
        /// Lower duration from entry [s].
        lower_dt_s: f64,
        /// Upper duration from entry [s].
        upper_dt_s: f64,
    },
    /// The shared trial budget was spent before the time tolerance was met.
    Bisections {
        /// Number of additional trials completed.
        count: u32,
        /// Crossings still in the common bracket; no endpoint was retained.
        events: Vec<LocatedEvent>,
    },
    /// The ordinary driver refused, including cancellation.
    Step(SystemError),
    /// Accepted state could not be captured or restored.
    Checkpoint(CheckpointError),
}

impl fmt::Display for EventSetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySet => write!(f, "an event set must contain at least one guard"),
            Self::InvalidConfig { field } => write!(f, "invalid event configuration: {field}"),
            Self::InvalidGuard {
                index,
                time_s,
                value,
            } => write!(
                f,
                "event guard {index} at {time_s} s must be finite, got {value}"
            ),
            Self::Resolution {
                lower_dt_s,
                upper_dt_s,
            } => write!(
                f,
                "cannot refine event interval [{lower_dt_s}, {upper_dt_s}] s from entry"
            ),
            Self::Bisections { count, events } => write!(
                f,
                "event-set bisection budget exhausted after {count} trials with {} unresolved crossings",
                events.len()
            ),
            Self::Step(error) => fmt::Display::fmt(error, f),
            Self::Checkpoint(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for EventSetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Step(error) => Some(error),
            Self::Checkpoint(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SystemError> for EventSetError {
    fn from(error: SystemError) -> Self {
        Self::Step(error)
    }
}

impl From<CheckpointError> for EventSetError {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(error)
    }
}

impl EventSetError {
    // Only used by the singleton adapter, preserving the scalar error API.
    fn into_single(self) -> EventError {
        match self {
            Self::EmptySet => EventError::InvalidConfig {
                field: "directions",
            },
            Self::InvalidConfig { field } => EventError::InvalidConfig { field },
            Self::InvalidGuard { time_s, value, .. } => EventError::InvalidGuard { time_s, value },
            Self::Resolution {
                lower_dt_s,
                upper_dt_s,
            } => EventError::Resolution {
                lower_dt_s,
                upper_dt_s,
            },
            Self::Bisections { count, events } => EventError::Bisections {
                count,
                bracket: events[0].bracket,
            },
            Self::Step(error) => EventError::Step(error),
            Self::Checkpoint(error) => EventError::Checkpoint(error),
        }
    }
}

/// A trial's accepted state and last-step diagnostics. Retaining the
/// checkpoint avoids re-solving an already audited endpoint.
struct Retained {
    checkpoint: Checkpoint,
}

impl Retained {
    fn capture(system: &System) -> Result<Self, CheckpointError> {
        Ok(Self {
            checkpoint: system.checkpoint()?,
        })
    }

    fn restore(&self, system: &mut System) -> Result<(), CheckpointError> {
        system.restore(&self.checkpoint)
    }
}

fn guard_values(
    system: &System,
    guards: &mut impl FnMut(&System, &mut [f64]),
    values: &mut [f64],
    cx: &Cx<'_>,
) -> Result<(), EventSetError> {
    cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
    values.fill(f64::NAN);
    guards(system, values);
    // A user callback may request cancellation, even on an early-return path.
    cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(EventSetError::InvalidGuard {
                index,
                time_s: system.time_s(),
                value,
            });
        }
    }
    Ok(())
}

fn crossings<'a>(
    directions: &'a [EventDirection],
    before: &'a [f64],
    after: &'a [f64],
) -> impl Iterator<Item = usize> + 'a {
    directions
        .iter()
        .zip(before)
        .zip(after)
        .enumerate()
        .filter_map(|(index, ((direction, &before), &after))| {
            direction.crosses(before, after).then_some(index)
        })
}

fn located_events(
    directions: &[EventDirection],
    before: &[f64],
    lower_values: &[f64],
    upper_values: &[f64],
    lower_dt_s: f64,
    upper_dt_s: f64,
) -> Vec<LocatedEvent> {
    // Membership uses entry signs, including after an exact-zero collapse
    // makes both bracket values zero. No requested crossing preceded lower.
    crossings(directions, before, upper_values)
        .map(|index| LocatedEvent {
            index,
            bracket: EventBracket {
                lower_dt_s,
                upper_dt_s,
                lower_value: lower_values[index],
                upper_value: upper_values[index],
            },
        })
        .collect()
}

impl System {
    /// Advance one ordinary coupled step, stopping at a directional guard crossing.
    ///
    /// `guard` evaluates a continuous scalar function of accepted physical
    /// state or time. First try the ordinary step up to `dt_max_s`; scheduled
    /// events and component limits still cap its actual interval. If its
    /// endpoints bracket the requested crossing, bisect in duration, replaying
    /// every trial from the same entry state through [`Self::step`]. Retain
    /// only the crossing-side endpoint when the bracket is no wider than
    /// `time_tolerance_s`, or a sampled exact zero. The accepted state, clock,
    /// warm starts, port values, allowances and ledger are those of that one
    /// audited ordinary step. Discarded trials add no accepted accounts.
    ///
    /// An exact zero on entry returns [`EventStatus::AtStart`] for every
    /// direction without advancing. Handle or disarm that event before the
    /// next call. Otherwise direction is tested using strict starting signs;
    /// the opposite crossing is treated as an ordinary step.
    ///
    /// The guard must have at most one zero in the trial interval. Endpoint
    /// sampling cannot detect hidden multiple crossings or tangencies, and
    /// a discontinuous guard is outside this contract. The bracket locates
    /// a zero of the numerical one-step trajectory; it is not a bound on the
    /// physical event time. No interpolation, state reset, impact law or
    /// adaptive integration is supplied. Guard values must not depend on
    /// last-step means, counters or solver diagnostics, which generally are
    /// discontinuous functions of trial duration.
    /// The initial full trial must itself be admissible: an owner refusal
    /// at an invalid endpoint is propagated, rather than locating an earlier
    /// event before the refused endpoint.
    ///
    /// Boundary closures, components and the guard may be called repeatedly;
    /// they must be externally pure, except that they may request cancellation.
    /// External side effects cannot be rewound. Checkpoint storage is allocated
    /// per call; this driver makes no allocation-free stepping claim.
    ///
    /// # Errors
    /// Invalid limits or guard values, a failed/cancelled ordinary step, an
    /// exhausted trial budget, or a bracket that cannot make represented
    /// progress. Every error restores entry state and accounts, including
    /// last-step allowances. Panics, as for [`Self::step`], are not intercepted.
    pub fn step_to_event(
        &mut self,
        dt_max_s: f64,
        config: EventConfig,
        mut guard: impl FnMut(&System) -> f64,
        cx: &Cx<'_>,
    ) -> Result<EventReport, EventError> {
        let report = self
            .step_to_events(
                dt_max_s,
                EventSetConfig {
                    time_tolerance_s: config.time_tolerance_s,
                    max_bisections: config.max_bisections,
                },
                &[config.direction],
                |system, values| values[0] = guard(system),
                cx,
            )
            .map_err(EventSetError::into_single)?;
        Ok(EventReport {
            status: match report.status {
                EventSetStatus::Advanced => EventStatus::Advanced,
                EventSetStatus::AtStart(_) => EventStatus::AtStart,
                EventSetStatus::Located(events) => EventStatus::Located(events[0].bracket),
            },
            step: report.step,
            time_s: report.time_s,
            value: report.values[0],
            trial_steps: report.trial_steps,
        })
    }

    /// Advance one coupled step to the earliest requested crossing among guards.
    ///
    /// `directions` defines the guard count and declaration order. On each call,
    /// `guards` must fill every output with a finite, continuous function of
    /// accepted physical state or time. Outputs are reset to NaN before each
    /// evaluation, so omitted values refuse with their index. All outputs are
    /// validated before any entry zero is returned. Entry zeros are reported
    /// together, independently of direction, without advancing.
    ///
    /// As in [`Self::step_to_event`], every trial replays the ordinary coupled
    /// step from the entry state. All guards share a bisection and trial budget;
    /// adding guards does not multiply the number of physics solves. The common
    /// lower endpoint precedes every requested crossing, and the upper endpoint
    /// reaches at least one. Once the bracket meets `time_tolerance_s`, return
    /// every requested crossing reached within it, in declaration order. These
    /// are numerically unresolved events, not a claim of exact simultaneity.
    /// A later root just beyond the retained endpoint is not included.
    ///
    /// An exact upper zero collapses the bracket only when it is the sole
    /// crossed guard: another guard may have crossed earlier. Each guard must
    /// have at most one zero in the admitted trial interval; hidden crossings,
    /// tangencies and discontinuities remain outside the contract. The initial
    /// full trial must be admissible. Only one ordinary step and its ledger
    /// accounts are retained; no interpolation or physical reset is applied.
    ///
    /// The purity, numerical-trajectory, allocation and rollback requirements
    /// of [`Self::step_to_event`] also apply here. In particular, guards must
    /// not depend on last-step means or diagnostics. Callback cancellation is
    /// checked even on the entry-zero and no-crossing return paths.
    ///
    /// # Errors
    /// An empty set, invalid limits or guard output, a failed/cancelled ordinary
    /// step, or an exhausted or unresolvable bracket. Every error restores the
    /// full entry state, including last-step allowances. Panics are not caught.
    pub fn step_to_events(
        &mut self,
        dt_max_s: f64,
        config: EventSetConfig,
        directions: &[EventDirection],
        mut guards: impl FnMut(&System, &mut [f64]),
        cx: &Cx<'_>,
    ) -> Result<EventSetReport, EventSetError> {
        if directions.is_empty() {
            return Err(EventSetError::EmptySet);
        }
        if !(config.time_tolerance_s.is_finite() && config.time_tolerance_s > 0.0) {
            return Err(EventSetError::InvalidConfig {
                field: "time_tolerance_s",
            });
        }
        if config.max_bisections == 0 {
            return Err(EventSetError::InvalidConfig {
                field: "max_bisections",
            });
        }
        if !(dt_max_s.is_finite() && dt_max_s > 0.0) {
            return Err(SystemError::Step { dt_s: dt_max_s }.into());
        }
        cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
        let initial = Retained::capture(self)?;
        let result = self.event_trials(dt_max_s, config, directions, &initial, &mut guards, cx);
        if result.is_err() {
            initial.restore(self)?;
        }
        result
    }

    fn event_trials(
        &mut self,
        dt_max_s: f64,
        config: EventSetConfig,
        directions: &[EventDirection],
        initial: &Retained,
        guards: &mut impl FnMut(&System, &mut [f64]),
        cx: &Cx<'_>,
    ) -> Result<EventSetReport, EventSetError> {
        let start_s = initial.checkpoint.time_s();
        if !start_s.is_finite() {
            return Err(EventSetError::Resolution {
                lower_dt_s: 0.0,
                upper_dt_s: dt_max_s,
            });
        }
        let mut before = vec![f64::NAN; directions.len()];
        guard_values(self, guards, &mut before, cx)?;
        let at_start: Vec<_> = before
            .iter()
            .enumerate()
            .filter_map(|(index, &value)| (value == 0.0).then_some(index))
            .collect();
        if !at_start.is_empty() {
            return Ok(EventSetReport {
                status: EventSetStatus::AtStart(at_start),
                step: None,
                time_s: start_s,
                values: before,
                trial_steps: 0,
            });
        }
        let mut report = self.step(dt_max_s, cx)?;
        progressing(report, start_s, 0.0, dt_max_s)?;
        let mut upper_values = vec![f64::NAN; directions.len()];
        guard_values(self, guards, &mut upper_values, cx)?;
        let mut trials = 1_u64;
        if crossings(directions, &before, &upper_values)
            .next()
            .is_none()
        {
            return Ok(EventSetReport {
                status: EventSetStatus::Advanced,
                step: Some(report),
                time_s: report.time_s,
                values: upper_values,
                trial_steps: trials,
            });
        }
        let mut lower_dt_s = 0.0;
        let mut upper_dt_s = report.dt_s;
        let mut lower_values = before.clone();
        let mut sample_values = vec![f64::NAN; directions.len()];
        let mut upper = Retained::capture(self)?;
        let mut bisections = 0_u32;
        loop {
            let exact_single = {
                let mut crossed = crossings(directions, &before, &upper_values);
                crossed
                    .next()
                    .filter(|&index| upper_values[index] == 0.0 && crossed.next().is_none())
            };
            if let Some(index) = exact_single {
                lower_dt_s = upper_dt_s;
                lower_values.copy_from_slice(&upper_values);
                lower_values[index] = 0.0;
            }
            if upper_dt_s - lower_dt_s <= config.time_tolerance_s {
                upper.restore(self)?;
                cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
                return Ok(EventSetReport {
                    status: EventSetStatus::Located(located_events(
                        directions,
                        &before,
                        &lower_values,
                        &upper_values,
                        lower_dt_s,
                        upper_dt_s,
                    )),
                    step: Some(report),
                    time_s: report.time_s,
                    values: upper_values,
                    trial_steps: trials,
                });
            }
            if bisections == config.max_bisections {
                return Err(EventSetError::Bisections {
                    count: bisections,
                    events: located_events(
                        directions,
                        &before,
                        &lower_values,
                        &upper_values,
                        lower_dt_s,
                        upper_dt_s,
                    ),
                });
            }
            let middle = lower_dt_s + 0.5 * (upper_dt_s - lower_dt_s);
            if !(middle > lower_dt_s && middle < upper_dt_s) {
                return Err(EventSetError::Resolution {
                    lower_dt_s,
                    upper_dt_s,
                });
            }
            initial.restore(self)?;
            let sample = self.step(middle, cx)?;
            trials += 1;
            bisections += 1;
            progressing(sample, start_s, lower_dt_s, middle)?;
            guard_values(self, guards, &mut sample_values, cx)?;
            if crossings(directions, &before, &sample_values)
                .next()
                .is_some()
            {
                upper_dt_s = sample.dt_s;
                core::mem::swap(&mut upper_values, &mut sample_values);
                report = sample;
                upper = Retained::capture(self)?;
            } else {
                lower_dt_s = sample.dt_s;
                core::mem::swap(&mut lower_values, &mut sample_values);
            }
        }
    }
}

fn progressing(
    report: StepReport,
    start_s: f64,
    lower_dt_s: f64,
    cap_s: f64,
) -> Result<(), EventSetError> {
    if report.dt_s.is_finite()
        && report.dt_s > lower_dt_s
        && report.dt_s <= cap_s
        && start_s.is_finite()
        && report.time_s.is_finite()
        && report.time_s > start_s
    {
        Ok(())
    } else {
        Err(EventSetError::Resolution {
            lower_dt_s,
            upper_dt_s: cap_s,
        })
    }
}

/// One component-declared guard located within the earliest common event bracket.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComponentEvent {
    /// Component owning the guard.
    pub node: NodeId,
    /// Local guard index on `node` (`0..guard_count`).
    pub guard: usize,
    /// Common time bracket and this guard's endpoint values.
    pub bracket: EventBracket,
}

/// One audited instantaneous (`dt = 0`) reset executed on a component.
#[derive(Debug, Clone, PartialEq)]
pub struct AppliedReset {
    /// Component whose reset ran.
    pub node: NodeId,
    /// Local guard indices on `node` that triggered this reset, in declaration order.
    pub guards: Vec<usize>,
    /// Audited reset receipt returned by the component.
    pub receipt: ResetReceipt,
}

/// How one hybrid step (coupled step, guard bisection, and atomic reset) ended.
#[derive(Debug, Clone, PartialEq)]
pub enum HybridStepStatus {
    /// No component guard crossed; advanced smoothly by one coupled step.
    Advanced,
    /// One or more component guards sat at zero on entry while moving into their
    /// crossing side, so the triggered components were reset in place (`dt = 0`).
    ResetAtStart {
        /// Audited resets applied at the entry instant.
        resets: Vec<AppliedReset>,
    },
    /// One or more component guards crossed, were bisected to `time_tolerance_s`,
    /// and the triggered components were atomically reset at the located instant.
    EventReset {
        /// Located component guards in `(node, guard)` declaration order.
        events: Vec<ComponentEvent>,
        /// Audited resets applied atomically at the located instant.
        resets: Vec<AppliedReset>,
    },
}

/// Accepted result of the hybrid stepping methods on [`System`].
#[derive(Debug, Clone, PartialEq)]
pub struct HybridStepReport {
    /// Whether the step advanced smoothly or located and reset an event.
    pub status: HybridStepStatus,
    /// The retained smooth coupled step, or `None` for [`HybridStepStatus::ResetAtStart`].
    pub step: Option<StepReport>,
    /// Accepted absolute simulation time after the step and any reset [s].
    pub time_s: f64,
    /// Completed ordinary trial steps spent locating the event.
    pub trial_steps: u64,
}

/// Why a hybrid event-location or atomic-reset step was refused. Every refusal
/// restores the full accepted state, clock, warm starts, and ledger as they
/// were on entry.
#[derive(Debug)]
pub enum HybridStepError {
    /// Guard bisection or configuration failed.
    Event(EventSetError),
    /// The ordinary coupled step or interface conservation failed, including cancellation.
    Step(SystemError),
    /// Accepted state could not be captured or restored.
    Checkpoint(CheckpointError),
    /// A component refused during guard evaluation, reset, or heat-impulse absorption.
    Component {
        /// Component name.
        node: String,
        /// The owner's refusal, unchanged.
        error: OwnerError,
    },
    /// A reset or heat-impulse broke the Component contract (including energy increase).
    Contract {
        /// Component name.
        node: String,
        /// The violated law.
        violation: ContractViolation,
    },
    /// Emitted reset heat could not be routed through the declared heat port.
    HeatRoute {
        /// Source component name.
        node: String,
        /// Source heat port identifier.
        port: String,
        /// Reason the route could not carry the heat impulse.
        reason: &'static str,
    },
    /// A thermal receiver on a reset's heat route does not implement heat impulses.
    UnsupportedHeatImpulse {
        /// Receiver component name.
        node: String,
        /// Receiver heat port identifier.
        port: String,
    },
    /// The reset phase would destroy entropy.
    SecondLaw {
        /// Net entropy generated across the reset [J/K].
        generated_j_per_k: f64,
    },
}

impl fmt::Display for HybridStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Event(error) => fmt::Display::fmt(error, f),
            Self::Step(error) => fmt::Display::fmt(error, f),
            Self::Checkpoint(error) => fmt::Display::fmt(error, f),
            Self::Component { node, error } => {
                write!(
                    f,
                    "component `{node}` refused during hybrid event/reset: {error:?}"
                )
            }
            Self::Contract { node, violation } => {
                write!(
                    f,
                    "component `{node}` reset contract violation: {violation}"
                )
            }
            Self::HeatRoute { node, port, reason } => {
                write!(f, "reset heat port `{node}.{port}`: {reason}")
            }
            Self::UnsupportedHeatImpulse { node, port } => write!(
                f,
                "thermal receiver `{node}.{port}` does not accept instantaneous heat impulses"
            ),
            Self::SecondLaw { generated_j_per_k } => write!(
                f,
                "hybrid reset would generate {generated_j_per_k} J/K of entropy"
            ),
        }
    }
}

impl std::error::Error for HybridStepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Event(error) => Some(error),
            Self::Step(error) => Some(error),
            Self::Checkpoint(error) => Some(error),
            _ => None,
        }
    }
}

impl From<EventSetError> for HybridStepError {
    fn from(error: EventSetError) -> Self {
        match error {
            EventSetError::Step(step_err) => Self::Step(step_err),
            EventSetError::Checkpoint(cp_err) => Self::Checkpoint(cp_err),
            other => Self::Event(other),
        }
    }
}

impl From<SystemError> for HybridStepError {
    fn from(error: SystemError) -> Self {
        Self::Step(error)
    }
}

impl From<CheckpointError> for HybridStepError {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(error)
    }
}

/// Static descriptor of one component-declared guard in declaration order.
#[derive(Clone, Copy)]
struct ComponentGuardSpec {
    node: usize,
    guard: usize,
    direction: EventDirection,
}

impl System {
    /// Advance one hybrid step of at most `dt_max_s` toward absolute time `end_s`.
    ///
    /// Caps the interval with the compensated clock's low bits (identical to
    /// [`Self::step_toward`]) and delegates to [`Self::step_hybrid`].
    ///
    /// # Errors
    /// [`HybridStepError`] on invalid horizon/cap, bisection refusal, reset
    /// refusal, contract violation, or cancellation. Every error restores entry
    /// state and accounts.
    pub fn step_hybrid_toward(
        &mut self,
        end_s: f64,
        dt_max_s: f64,
        config: EventSetConfig,
        cx: &Cx<'_>,
    ) -> Result<HybridStepReport, HybridStepError> {
        let dt_s = self.step_cap_toward(end_s, dt_max_s)?;
        self.step_hybrid(dt_s, config, cx)
    }

    /// Advance toward `end_s`, observing the retained smooth endpoint before
    /// any instantaneous reset or routed heat impulse.
    ///
    /// Uses the same compensated clock cap as [`Self::step_hybrid_toward`].
    /// Observation timing and provisional-result rules are those of
    /// [`Self::step_hybrid_observed`].
    ///
    /// # Errors
    /// The same errors and rollback guarantees as [`Self::step_hybrid_toward`].
    pub fn step_hybrid_toward_observed<T>(
        &mut self,
        end_s: f64,
        dt_max_s: f64,
        config: EventSetConfig,
        observe: impl FnOnce(&System, &StepReport) -> T,
        cx: &Cx<'_>,
    ) -> Result<(HybridStepReport, Option<T>), HybridStepError> {
        let dt_s = self.step_cap_toward(end_s, dt_max_s)?;
        self.step_hybrid_observed(dt_s, config, observe, cx)
    }

    /// Whether any component declares state guards requiring hybrid stepping.
    ///
    /// Ordinary [`Self::step`] does not locate these guards or apply their
    /// resets. Runtime adapters can use this query at load time to require
    /// explicit event-location limits before advancing such a system.
    #[must_use]
    pub fn has_event_guards(&self) -> bool {
        self.nodes
            .iter()
            .any(|component| component.guard_count() != 0)
    }

    /// Advance one coupled step with component-declared event guards, driver
    /// bisection to `config.time_tolerance_s`, and audited atomic resets.
    ///
    /// When no component in the system declares any guard (`guard_count() == 0`
    /// for all nodes), this reduces directly to [`Self::step`] with zero extra
    /// checkpointing or guard overhead.
    ///
    /// When one or more components declare guards:
    /// 1. All component guards are evaluated from accepted states alone.
    /// 2. An initial ordinary step of up to `dt_max_s` is tried. If any entry-zero
    ///    guard moves into its crossing side, the trial is rolled back and the
    ///    triggered components are atomically reset at `dt = 0`.
    /// 3. Otherwise, if any guard brackets a directional crossing, the driver
    ///    bisects duration via checkpoint replay of [`Self::step`] until the
    ///    common bracket width meets `config.time_tolerance_s` (or an exact
    ///    isolated zero is sampled).
    /// 4. At the retained pre-event state, every triggered component executes
    ///    `apply_reset`. Each reset is audited by `audit_reset` (passivity:
    ///    stored energy never increases across an impact or mode switch, plus
    ///    first-law and endpoint closure). Any dissipated energy declared on a
    ///    `heat_port` is routed across its `HeatRoute`, `CommonEffort` bond, or
    ///    boundary into thermal receivers (`receive_heat_impulse`, audited by
    ///    `audit_heat_impulse`) and external `HeatSink`s, closing the window
    ///    ledger and verifying the second law before atomic publication.
    ///
    /// # Errors
    /// Any refusal or cancellation restores the exact accepted state, clock,
    /// warm starts, and ledger from before the call.
    pub fn step_hybrid(
        &mut self,
        dt_max_s: f64,
        config: EventSetConfig,
        cx: &Cx<'_>,
    ) -> Result<HybridStepReport, HybridStepError> {
        self.step_hybrid_observed(dt_max_s, config, |_, _| (), cx)
            .map(|(report, _)| report)
    }

    /// Advance one hybrid step and observe its retained smooth endpoint before
    /// any instantaneous reset or routed heat impulse.
    ///
    /// `observe` runs exactly once when the returned report contains a positive
    /// duration step, including when no guard crosses. It sees that step's
    /// accepted state and ledger before the reset phase. It never observes
    /// discarded bisection trials, and does not run for a reset at entry
    /// (`dt = 0`), which returns `None` as its observation.
    ///
    /// The observation is provisional until the entire call succeeds: a later
    /// reset, heat route, audit or cancellation can refuse, in which case its
    /// value is dropped and the kernel restores its entry state. The callback
    /// must stage data rather than publish external state; its own side effects
    /// cannot be rolled back. Callers such as lagged sensors publish the returned
    /// value only after `Ok`. A returned `T` does not itself veto physics.
    ///
    /// # Errors
    /// The same errors and rollback guarantees as [`Self::step_hybrid`].
    /// Panics in the observer, as in components, are not intercepted.
    pub fn step_hybrid_observed<T>(
        &mut self,
        dt_max_s: f64,
        config: EventSetConfig,
        observe: impl FnOnce(&System, &StepReport) -> T,
        cx: &Cx<'_>,
    ) -> Result<(HybridStepReport, Option<T>), HybridStepError> {
        if !(config.time_tolerance_s.is_finite() && config.time_tolerance_s > 0.0) {
            return Err(EventSetError::InvalidConfig {
                field: "time_tolerance_s",
            }
            .into());
        }
        if config.max_bisections == 0 {
            return Err(EventSetError::InvalidConfig {
                field: "max_bisections",
            }
            .into());
        }
        if !(dt_max_s.is_finite() && dt_max_s > 0.0) {
            return Err(SystemError::Step { dt_s: dt_max_s }.into());
        }
        cx.checkpoint().map_err(|_| SystemError::Cancelled)?;

        let specs = self.collect_component_guards();
        if specs.is_empty() {
            let step = self.step(dt_max_s, cx)?;
            let observation = observe(self, &step);
            return Ok((
                HybridStepReport {
                    status: HybridStepStatus::Advanced,
                    step: Some(step),
                    time_s: step.time_s,
                    trial_steps: 1,
                },
                Some(observation),
            ));
        }

        let entry = Retained::capture(self)?;
        let result = self.hybrid_trials(dt_max_s, config, &specs, &entry, observe, cx);
        if result.is_err() {
            entry.restore(self)?;
        }
        result
    }

    fn collect_component_guards(&self) -> Vec<ComponentGuardSpec> {
        let mut specs = Vec::new();
        for (node, component) in self.nodes.iter().enumerate() {
            let count = component.guard_count();
            for guard in 0..count {
                specs.push(ComponentGuardSpec {
                    node,
                    guard,
                    direction: component.guard_direction(guard).into(),
                });
            }
        }
        specs
    }

    fn eval_component_guards(
        &self,
        specs: &[ComponentGuardSpec],
        values: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), HybridStepError> {
        cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
        values.fill(f64::NAN);
        let mut offset = 0_usize;
        for (node, component) in self.nodes.iter().enumerate() {
            let count = component.guard_count();
            if count == 0 {
                continue;
            }
            let slice = &mut values[offset..offset + count];
            component
                .eval_guards(self.accepted[node].as_ref(), slice)
                .map_err(|error| {
                    if cx.is_cancel_requested() {
                        HybridStepError::Step(SystemError::Cancelled)
                    } else {
                        HybridStepError::Component {
                            node: self.names[node].clone(),
                            error,
                        }
                    }
                })?;
            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
            for (local, &value) in slice.iter().enumerate() {
                if !value.is_finite() {
                    return Err(EventSetError::InvalidGuard {
                        index: offset + local,
                        time_s: self.time_s(),
                        value,
                    }
                    .into());
                }
            }
            offset += count;
        }
        debug_assert_eq!(offset, specs.len());
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn hybrid_trials<T>(
        &mut self,
        dt_max_s: f64,
        config: EventSetConfig,
        specs: &[ComponentGuardSpec],
        entry: &Retained,
        observe: impl FnOnce(&System, &StepReport) -> T,
        cx: &Cx<'_>,
    ) -> Result<(HybridStepReport, Option<T>), HybridStepError> {
        let start_s = entry.checkpoint.time_s();
        if !start_s.is_finite() {
            return Err(EventSetError::Resolution {
                lower_dt_s: 0.0,
                upper_dt_s: dt_max_s,
            }
            .into());
        }
        let directions: Vec<EventDirection> = specs.iter().map(|s| s.direction).collect();
        let mut before = vec![f64::NAN; specs.len()];
        self.eval_component_guards(specs, &mut before, cx)?;

        let mut report = self.step(dt_max_s, cx)?;
        progressing(report, start_s, 0.0, dt_max_s)?;
        let mut upper_values = vec![f64::NAN; specs.len()];
        self.eval_component_guards(specs, &mut upper_values, cx)?;
        let mut trials = 1_u64;

        // If any guard sat exactly on zero at entry AND the trial moved it into
        // its crossing side, rewind to entry and reset in place at dt = 0.
        let entering_zeros: Vec<usize> = before
            .iter()
            .zip(&upper_values)
            .zip(&directions)
            .enumerate()
            .filter_map(|(idx, ((&b, &a), &dir))| {
                (b == 0.0 && dir.enters_from_zero(a)).then_some(idx)
            })
            .collect();
        if !entering_zeros.is_empty() {
            entry.restore(self)?;
            let grouped = group_triggered_guards(specs, &entering_zeros);
            let resets = self.apply_component_resets(&grouped, cx)?;
            return Ok((
                HybridStepReport {
                    status: HybridStepStatus::ResetAtStart { resets },
                    step: None,
                    time_s: start_s,
                    trial_steps: trials,
                },
                None,
            ));
        }

        if crossings(&directions, &before, &upper_values)
            .next()
            .is_none()
        {
            let observation = observe(self, &report);
            return Ok((
                HybridStepReport {
                    status: HybridStepStatus::Advanced,
                    step: Some(report),
                    time_s: report.time_s,
                    trial_steps: trials,
                },
                Some(observation),
            ));
        }

        let mut lower_dt_s = 0.0;
        let mut upper_dt_s = report.dt_s;
        let mut lower_values = before.clone();
        let mut sample_values = vec![f64::NAN; specs.len()];
        let mut upper = Retained::capture(self)?;
        let mut bisections = 0_u32;
        loop {
            let exact_single = {
                let mut crossed = crossings(&directions, &before, &upper_values);
                crossed
                    .next()
                    .filter(|&index| upper_values[index] == 0.0 && crossed.next().is_none())
            };
            if let Some(index) = exact_single {
                lower_dt_s = upper_dt_s;
                lower_values.copy_from_slice(&upper_values);
                lower_values[index] = 0.0;
            }
            if upper_dt_s - lower_dt_s <= config.time_tolerance_s {
                upper.restore(self)?;
                cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
                let located = located_events(
                    &directions,
                    &before,
                    &lower_values,
                    &upper_values,
                    lower_dt_s,
                    upper_dt_s,
                );
                let indices: Vec<usize> = located.iter().map(|e| e.index).collect();
                let events: Vec<ComponentEvent> = located
                    .iter()
                    .map(|e| ComponentEvent {
                        node: NodeId(specs[e.index].node),
                        guard: specs[e.index].guard,
                        bracket: e.bracket,
                    })
                    .collect();
                let grouped = group_triggered_guards(specs, &indices);
                let observation = observe(self, &report);
                let resets = self.apply_component_resets(&grouped, cx)?;
                return Ok((
                    HybridStepReport {
                        status: HybridStepStatus::EventReset { events, resets },
                        step: Some(report),
                        time_s: report.time_s,
                        trial_steps: trials,
                    },
                    Some(observation),
                ));
            }
            if bisections == config.max_bisections {
                return Err(EventSetError::Bisections {
                    count: bisections,
                    events: located_events(
                        &directions,
                        &before,
                        &lower_values,
                        &upper_values,
                        lower_dt_s,
                        upper_dt_s,
                    ),
                }
                .into());
            }
            let middle = lower_dt_s + 0.5 * (upper_dt_s - lower_dt_s);
            if !(middle > lower_dt_s && middle < upper_dt_s) {
                return Err(EventSetError::Resolution {
                    lower_dt_s,
                    upper_dt_s,
                }
                .into());
            }
            entry.restore(self)?;
            let sample = self.step(middle, cx)?;
            trials += 1;
            bisections += 1;
            progressing(sample, start_s, lower_dt_s, middle)?;
            self.eval_component_guards(specs, &mut sample_values, cx)?;
            if crossings(&directions, &before, &sample_values)
                .next()
                .is_some()
            {
                upper_dt_s = sample.dt_s;
                core::mem::swap(&mut upper_values, &mut sample_values);
                report = sample;
                upper = Retained::capture(self)?;
            } else {
                lower_dt_s = sample.dt_s;
                core::mem::swap(&mut lower_values, &mut sample_values);
            }
        }
    }

    fn resolve_reset_inputs(&self, node: usize) -> Vec<f64> {
        let range = self.node_inputs(node);
        let mut inputs = self.accepted_inputs[range.clone()].to_vec();
        for (port, spec) in self.nodes[node].ports().iter().enumerate() {
            if spec.carrier() == Carrier::Heat
                && spec.role() == PortRole::EffortIn
                && spec.width() == 1
            {
                let local = self.layouts[node].input_range(port).start;
                if !(inputs[local].is_finite() && inputs[local] > 0.0) {
                    let global = range.start + local;
                    match &self.drivers[global] {
                        Driver::Fixed(kelvin) if kelvin.is_finite() && *kelvin > 0.0 => {
                            inputs[local] = *kelvin;
                        }
                        Driver::EquivalentTemperature {
                            terms,
                            fixed,
                            total,
                        } if terms.is_empty() && *fixed > 0.0 => {
                            let eq_k = *total / *fixed;
                            if eq_k.is_finite() && eq_k > 0.0 {
                                inputs[local] = eq_k;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        inputs
    }

    fn audit_group_leader(&self, connection: usize) -> usize {
        self.audit_groups
            .iter()
            .position(|group| group.contains(&connection))
            .unwrap_or(connection)
    }

    #[allow(clippy::too_many_lines)]
    fn apply_component_resets(
        &mut self,
        triggered_nodes: &[(usize, Vec<usize>)],
        cx: &Cx<'_>,
    ) -> Result<Vec<AppliedReset>, HybridStepError> {
        let node_count = self.nodes.len();
        let conn_count = self.connections.len();
        let sink_count = self.ledger.sinks.len();
        let boundary_count = self.boundaries.len();

        let mut pending_states: Vec<Option<crate::erased::StateSlot>> =
            (0..node_count).map(|_| None).collect();
        let mut node_port_e = vec![0.0_f64; node_count];
        let mut node_stored_e = vec![0.0_f64; node_count];
        let mut node_diss_e = vec![0.0_f64; node_count];
        let mut node_num_loss = vec![0.0_f64; node_count];
        let mut node_ent_gen = vec![0.0_f64; node_count];
        let mut node_defect = vec![0.0_f64; node_count];
        let mut node_abs_defect = vec![0.0_f64; node_count];
        let mut node_entropy_audit: Vec<Option<(f64, f64, f64, f64)>> = vec![None; node_count];

        let mut conn_energy = vec![0.0_f64; conn_count];
        let mut conn_energy_scale = vec![0.0_f64; conn_count];
        let mut conn_entropy = vec![0.0_f64; conn_count];
        let mut conn_entropy_scale = vec![0.0_f64; conn_count];
        let mut conn_touched = vec![false; conn_count];
        let mut sink_heat = vec![0.0_f64; sink_count];
        let mut boundary_energy = vec![0.0_f64; boundary_count];
        let mut boundary_entropy = vec![0.0_f64; boundary_count];

        // Map receiver PortRef -> list of (emitted_idx, leader_conn_idx, heat_j).
        let mut receiver_deliveries: BTreeMap<PortRef, Vec<(usize, usize, f64)>> = BTreeMap::new();
        let mut emitted_records: Vec<EmittedHeatRecord> = Vec::new();
        let mut applied = Vec::with_capacity(triggered_nodes.len());

        // Phase 1: execute and audit every triggered component's reset.
        for (node, local_guards) in triggered_nodes {
            let node = *node;
            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
            let old_state = self.accepted[node].as_ref();
            let stored_old_j = self.nodes[node]
                .stored_energy_j(old_state)
                .map_err(|error| HybridStepError::Component {
                    node: self.names[node].clone(),
                    error,
                })?;
            let old_mass = self.nodes[node]
                .stored_mass_kg(old_state)
                .map_err(|error| HybridStepError::Component {
                    node: self.names[node].clone(),
                    error,
                })?;
            let old_entropy =
                self.nodes[node]
                    .stored_entropy_j_per_k(old_state)
                    .map_err(|error| HybridStepError::Component {
                        node: self.names[node].clone(),
                        error,
                    })?;

            let reset_inputs = self.resolve_reset_inputs(node);
            let mut candidate = self.nodes[node]
                .clone_state_slot(&self.accepted[node])
                .map_err(|source| CheckpointError::State {
                    node: self.names[node].clone(),
                    source,
                })?;
            let receipt = self.nodes[node]
                .apply_reset(
                    old_state,
                    &reset_inputs,
                    local_guards,
                    candidate.as_mut(),
                    cx,
                )
                .map_err(|error| {
                    if cx.is_cancel_requested() {
                        HybridStepError::Step(SystemError::Cancelled)
                    } else {
                        HybridStepError::Component {
                            node: self.names[node].clone(),
                            error,
                        }
                    }
                })?;
            let stored_new_j = self.nodes[node]
                .stored_energy_j(candidate.as_ref())
                .map_err(|error| HybridStepError::Component {
                    node: self.names[node].clone(),
                    error,
                })?;
            let audit = audit_reset(
                self.nodes[node].ports(),
                &receipt,
                stored_old_j,
                stored_new_j,
            )
            .map_err(|violation| HybridStepError::Contract {
                node: self.names[node].clone(),
                violation,
            })?;

            let new_mass = self.nodes[node]
                .stored_mass_kg(candidate.as_ref())
                .map_err(|error| HybridStepError::Component {
                    node: self.names[node].clone(),
                    error,
                })?;
            check_reset_mass(&self.names[node], old_mass, new_mass)?;

            let new_entropy = self.nodes[node]
                .stored_entropy_j_per_k(candidate.as_ref())
                .map_err(|error| HybridStepError::Component {
                    node: self.names[node].clone(),
                    error,
                })?;
            if audit.emitted_heat_j > 0.0 {
                let port = receipt
                    .heat_port
                    .expect("audit_reset verified heat_port for emitted heat");
                let port_name = self.nodes[node].ports()[port].id().as_str().to_owned();
                let local_in = self.layouts[node].input_range(port).start;
                let source_temp_k = reset_inputs[local_in];
                if !(source_temp_k.is_finite() && source_temp_k > 0.0) {
                    return Err(HybridStepError::HeatRoute {
                        node: self.names[node].clone(),
                        port: port_name,
                        reason: "heat port has no positive finite temperature at reset instant",
                    });
                }
                let emitted_j = audit.emitted_heat_j;
                let source_port_entropy = -emitted_j / source_temp_k;
                let src_ref = PortRef { node, port };
                let rec = self.route_reset_heat(
                    src_ref,
                    emitted_j,
                    receipt.entropy_generated_j_per_k,
                    source_port_entropy,
                    old_entropy,
                    new_entropy,
                    emitted_records.len(),
                    &mut receiver_deliveries,
                    &mut conn_energy,
                    &mut conn_energy_scale,
                    &mut conn_touched,
                    &mut sink_heat,
                    &mut boundary_energy,
                    &mut boundary_entropy,
                )?;
                emitted_records.push(rec);
            } else if let Some(ent_row) = check_reset_entropy(
                &self.names[node],
                old_entropy,
                new_entropy,
                0.0,
                receipt.entropy_generated_j_per_k,
            )? {
                node_entropy_audit[node] = Some(ent_row);
            }

            node_port_e[node] += -audit.emitted_heat_j;
            node_stored_e[node] += audit.stored_change_j;
            node_diss_e[node] += receipt.dissipated_j;
            node_ent_gen[node] += receipt.entropy_generated_j_per_k;
            node_defect[node] += audit.balance_defect_j;
            node_abs_defect[node] += audit.balance_defect_j.abs();
            pending_states[node] = Some(candidate);
            applied.push(AppliedReset {
                node: NodeId(node),
                guards: local_guards.clone(),
                receipt,
            });
        }

        // Phase 2: deliver accumulated heat impulses to thermal receiver components.
        for (recv_port, deliveries) in &receiver_deliveries {
            cx.checkpoint().map_err(|_| SystemError::Cancelled)?;
            let recv_node = recv_port.node;
            let total_q_in: f64 = deliveries.iter().map(|&(_, _, q)| q).sum();
            let cur_slot = pending_states[recv_node]
                .as_ref()
                .unwrap_or(&self.accepted[recv_node]);
            let cur_state = cur_slot.as_ref();
            let old_e = self.nodes[recv_node]
                .stored_energy_j(cur_state)
                .map_err(|error| HybridStepError::Component {
                    node: self.names[recv_node].clone(),
                    error,
                })?;
            let old_mass = self.nodes[recv_node]
                .stored_mass_kg(cur_state)
                .map_err(|error| HybridStepError::Component {
                    node: self.names[recv_node].clone(),
                    error,
                })?;
            let old_entropy = self.nodes[recv_node]
                .stored_entropy_j_per_k(cur_state)
                .map_err(|error| HybridStepError::Component {
                    node: self.names[recv_node].clone(),
                    error,
                })?;
            let mut next_state =
                self.nodes[recv_node]
                    .clone_state_slot(cur_slot)
                    .map_err(|source| CheckpointError::State {
                        node: self.names[recv_node].clone(),
                        source,
                    })?;
            let maybe_impulse = self.nodes[recv_node]
                .receive_heat_impulse(
                    cur_state,
                    recv_port.port,
                    total_q_in,
                    next_state.as_mut(),
                    cx,
                )
                .map_err(|error| {
                    if cx.is_cancel_requested() {
                        HybridStepError::Step(SystemError::Cancelled)
                    } else {
                        HybridStepError::Component {
                            node: self.names[recv_node].clone(),
                            error,
                        }
                    }
                })?;
            let Some(impulse) = maybe_impulse else {
                let port_name = self.nodes[recv_node].ports()[recv_port.port]
                    .id()
                    .as_str()
                    .to_owned();
                return Err(HybridStepError::UnsupportedHeatImpulse {
                    node: self.names[recv_node].clone(),
                    port: port_name,
                });
            };
            let new_e = self.nodes[recv_node]
                .stored_energy_j(next_state.as_ref())
                .map_err(|error| HybridStepError::Component {
                    node: self.names[recv_node].clone(),
                    error,
                })?;
            let defect = audit_heat_impulse(
                self.nodes[recv_node].ports(),
                recv_port.port,
                total_q_in,
                &impulse,
                old_e,
                new_e,
            )
            .map_err(|violation| HybridStepError::Contract {
                node: self.names[recv_node].clone(),
                violation,
            })?;
            let new_mass = self.nodes[recv_node]
                .stored_mass_kg(next_state.as_ref())
                .map_err(|error| HybridStepError::Component {
                    node: self.names[recv_node].clone(),
                    error,
                })?;
            check_reset_mass(&self.names[recv_node], old_mass, new_mass)?;

            let port_entropy_in = total_q_in / impulse.temperature_k;
            let new_entropy = self.nodes[recv_node]
                .stored_entropy_j_per_k(next_state.as_ref())
                .map_err(|error| HybridStepError::Component {
                    node: self.names[recv_node].clone(),
                    error,
                })?;
            if let Some(ent_row) = check_reset_entropy(
                &self.names[recv_node],
                old_entropy,
                new_entropy,
                port_entropy_in,
                impulse.receipt.entropy_generated_j_per_k,
            )? {
                match &mut node_entropy_audit[recv_node] {
                    Some(prev) => {
                        prev.0 += ent_row.0;
                        prev.1 += ent_row.1;
                        prev.2 += ent_row.2;
                        prev.3 += ent_row.3;
                    }
                    slot => *slot = Some(ent_row),
                }
            }

            node_port_e[recv_node] += total_q_in;
            node_stored_e[recv_node] += impulse.receipt.stored_change_j;
            node_diss_e[recv_node] += impulse.receipt.dissipated_j;
            node_num_loss[recv_node] += impulse.receipt.numerical_loss_j;
            node_ent_gen[recv_node] += impulse.receipt.entropy_generated_j_per_k;
            node_defect[recv_node] += defect;
            node_abs_defect[recv_node] += defect.abs();
            for &(emitted_idx, leader, q_share) in deliveries {
                conn_energy[leader] += q_share;
                conn_energy_scale[leader] += q_share.abs();
                emitted_records[emitted_idx].delivered_entropy_j_per_k +=
                    q_share / impulse.temperature_k;
                conn_touched[leader] = true;
            }
            pending_states[recv_node] = Some(next_state);
        }

        // Phase 2.5: reconcile emitted-heat entropy using exact post-impulse
        // delivery temperatures on reversible junctions (CommonEffort bonds and
        // RouteTemperature::SinkEquivalent heat routes).
        for rec in &emitted_records {
            let source_port_entropy = if rec.sink_equivalent {
                -rec.delivered_entropy_j_per_k
            } else {
                rec.source_port_entropy
            };
            let source_ent_gen = if rec.sink_equivalent && rec.old_entropy.is_none() {
                node_ent_gen[rec.node] +=
                    rec.delivered_entropy_j_per_k - rec.pre_entropy_gen_j_per_k;
                rec.delivered_entropy_j_per_k
            } else {
                rec.pre_entropy_gen_j_per_k
            };
            if let Some(ent_row) = check_reset_entropy(
                &self.names[rec.node],
                rec.old_entropy,
                rec.new_entropy,
                source_port_entropy,
                source_ent_gen,
            )? {
                match &mut node_entropy_audit[rec.node] {
                    Some(prev) => {
                        prev.0 += ent_row.0;
                        prev.1 += ent_row.1;
                        prev.2 += ent_row.2;
                        prev.3 += ent_row.3;
                    }
                    slot => *slot = Some(ent_row),
                }
            }
            if let Some(leader) = rec.leader {
                let delta_s = if rec.sink_equivalent {
                    0.0
                } else {
                    source_port_entropy + rec.delivered_entropy_j_per_k
                };
                conn_entropy[leader] += delta_s;
                conn_entropy_scale[leader] +=
                    source_port_entropy.abs() + rec.delivered_entropy_j_per_k.abs();
            }
        }

        // Phase 3: verify connection energy closure and the second law before commit.
        let mut total_generated = 0.0_f64;
        let mut total_entropy_scale = 0.0_f64;
        for &ent_gen in &node_ent_gen {
            total_generated += ent_gen;
            total_entropy_scale += ent_gen.abs();
        }
        for c in 0..conn_count {
            if !conn_touched[c] {
                continue;
            }
            let tol =
                self.config.interface_energy_tolerance * conn_energy_scale[c] + f64::MIN_POSITIVE;
            if !(conn_energy[c].is_finite() && tol.is_finite() && conn_energy[c].abs() <= tol) {
                return Err(SystemError::Interface {
                    connection: c,
                    defect_j: conn_energy[c],
                    tolerance_j: tol,
                }
                .into());
            }
            total_generated += conn_entropy[c];
            total_entropy_scale += conn_entropy_scale[c];
        }
        if !(total_generated.is_finite() && total_generated >= -1.0e-9 * total_entropy_scale) {
            return Err(HybridStepError::SecondLaw {
                generated_j_per_k: total_generated,
            });
        }
        cx.checkpoint().map_err(|_| SystemError::Cancelled)?;

        // Phase 4: atomic publish into accepted state store and window ledger.
        for (slot, pending) in self.accepted.iter_mut().zip(pending_states) {
            if let Some(next) = pending {
                *slot = next;
            }
        }
        for (node, account) in self.ledger.nodes.iter_mut().enumerate() {
            account.port_energy_in_j.add(node_port_e[node]);
            account.stored_change_j.add(node_stored_e[node]);
            account.dissipated_j.add(node_diss_e[node]);
            account.numerical_loss_j.add(node_num_loss[node]);
            account.entropy_generated_j_per_k.add(node_ent_gen[node]);
            account.balance_defect_j.add(node_defect[node]);
            account.absolute_defect_j.add(node_abs_defect[node]);
            if let Some((port_s, gen_s, stored_s, def_s)) = node_entropy_audit[node] {
                let ent = account.entropy.get_or_insert_with(Default::default);
                ent.port_entropy_in_j_per_k.add(port_s);
                ent.entropy_generated_j_per_k.add(gen_s);
                ent.stored_change_j_per_k.add(stored_s);
                ent.balance_defect_j_per_k.add(def_s);
                ent.absolute_defect_j_per_k.add(def_s.abs());
            }
        }
        for c in 0..conn_count {
            if conn_touched[c] {
                let account = &mut self.ledger.connections[c];
                account.energy_defect_j.add(conn_energy[c]);
                account.entropy_generated_j_per_k.add(conn_entropy[c]);
                account.absolute_energy_defect_j.add(conn_energy[c].abs());
            }
        }
        for (account, &heat) in self.ledger.sinks.iter_mut().zip(&sink_heat) {
            if heat != 0.0 {
                account.heat_j.add(heat);
            }
        }
        for ((account, &energy), &entropy) in self
            .ledger
            .boundaries
            .iter_mut()
            .zip(&boundary_energy)
            .zip(&boundary_entropy)
        {
            if energy != 0.0 || entropy != 0.0 {
                account.energy_in_j.add(energy);
                account.entropy_in_j_per_k.add(entropy);
            }
        }
        self.accepted_generation = self.accepted_generation.wrapping_add(1);
        self.invalidate_caches();
        Ok(applied)
    }

    #[allow(clippy::too_many_arguments)]
    fn route_reset_heat(
        &self,
        src_ref: PortRef,
        emitted_j: f64,
        pre_entropy_gen_j_per_k: f64,
        source_port_entropy: f64,
        old_entropy: Option<f64>,
        new_entropy: Option<f64>,
        emitted_idx: usize,
        receiver_deliveries: &mut BTreeMap<PortRef, Vec<(usize, usize, f64)>>,
        conn_energy: &mut [f64],
        conn_energy_scale: &mut [f64],
        conn_touched: &mut [bool],
        sink_heat: &mut [f64],
        boundary_energy: &mut [f64],
        boundary_entropy: &mut [f64],
    ) -> Result<EmittedHeatRecord, HybridStepError> {
        for (idx, connection) in self.connections.iter().enumerate() {
            match connection {
                Connection::HeatRoute {
                    source,
                    sinks,
                    remainder,
                    temperature,
                } if *source == src_ref => {
                    let leader = self.audit_group_leader(idx);
                    conn_touched[leader] = true;
                    conn_energy[leader] += -emitted_j;
                    conn_energy_scale[leader] += emitted_j.abs();
                    for &(sink_port, fraction) in sinks {
                        let share = fraction * emitted_j;
                        receiver_deliveries.entry(sink_port).or_default().push((
                            emitted_idx,
                            leader,
                            share,
                        ));
                    }
                    let mut delivered_entropy = 0.0_f64;
                    if let Some((sink_idx, fraction, sink_kelvin)) = *remainder {
                        let q_rem = fraction * emitted_j;
                        sink_heat[sink_idx] += q_rem;
                        conn_energy[leader] += q_rem;
                        conn_energy_scale[leader] += q_rem.abs();
                        delivered_entropy += q_rem / sink_kelvin;
                    }
                    return Ok(EmittedHeatRecord {
                        node: src_ref.node,
                        pre_entropy_gen_j_per_k,
                        source_port_entropy,
                        old_entropy,
                        new_entropy,
                        leader: Some(leader),
                        sink_equivalent: matches!(temperature, RouteTemperature::SinkEquivalent),
                        delivered_entropy_j_per_k: delivered_entropy,
                    });
                }
                Connection::CommonEffort { setter, members }
                    if members.iter().any(|(port, _)| *port == src_ref) =>
                {
                    let leader = self.audit_group_leader(idx);
                    conn_touched[leader] = true;
                    conn_energy[leader] += -emitted_j;
                    conn_energy_scale[leader] += emitted_j.abs();
                    receiver_deliveries.entry(*setter).or_default().push((
                        emitted_idx,
                        leader,
                        emitted_j,
                    ));
                    return Ok(EmittedHeatRecord {
                        node: src_ref.node,
                        pre_entropy_gen_j_per_k,
                        source_port_entropy,
                        old_entropy,
                        new_entropy,
                        leader: Some(leader),
                        sink_equivalent: true,
                        delivered_entropy_j_per_k: 0.0,
                    });
                }
                _ => {}
            }
        }
        if let Some(b_idx) = self
            .boundaries
            .iter()
            .position(|(port, _)| *port == src_ref)
        {
            boundary_energy[b_idx] += -emitted_j;
            boundary_entropy[b_idx] += source_port_entropy;
            return Ok(EmittedHeatRecord {
                node: src_ref.node,
                pre_entropy_gen_j_per_k,
                source_port_entropy,
                old_entropy,
                new_entropy,
                leader: None,
                sink_equivalent: false,
                delivered_entropy_j_per_k: 0.0,
            });
        }
        let port_name = self.nodes[src_ref.node].ports()[src_ref.port]
            .id()
            .as_str()
            .to_owned();
        Err(HybridStepError::HeatRoute {
            node: self.names[src_ref.node].clone(),
            port: port_name,
            reason: "reset heat port is not connected to a HeatRoute, heat bond, or boundary",
        })
    }
}

struct EmittedHeatRecord {
    node: usize,
    pre_entropy_gen_j_per_k: f64,
    source_port_entropy: f64,
    old_entropy: Option<f64>,
    new_entropy: Option<f64>,
    leader: Option<usize>,
    sink_equivalent: bool,
    delivered_entropy_j_per_k: f64,
}

fn group_triggered_guards(
    specs: &[ComponentGuardSpec],
    global_indices: &[usize],
) -> Vec<(usize, Vec<usize>)> {
    let mut by_node: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &idx in global_indices {
        let spec = specs[idx];
        by_node.entry(spec.node).or_default().push(spec.guard);
    }
    by_node.into_iter().collect()
}

fn check_reset_mass(
    node_name: &str,
    old_mass: Option<f64>,
    new_mass: Option<f64>,
) -> Result<(), HybridStepError> {
    match (old_mass, new_mass) {
        (None, None) => Ok(()),
        (Some(old), Some(new)) => {
            if !(old.is_finite() && old >= 0.0) {
                return Err(HybridStepError::Contract {
                    node: node_name.to_owned(),
                    violation: ContractViolation::StoredMass {
                        endpoint: "accepted",
                        value_kg: old,
                    },
                });
            }
            if !(new.is_finite() && new >= 0.0) {
                return Err(HybridStepError::Contract {
                    node: node_name.to_owned(),
                    violation: ContractViolation::StoredMass {
                        endpoint: "candidate",
                        value_kg: new,
                    },
                });
            }
            let diff = new - old;
            let tol = 128.0 * f64::EPSILON * old.max(new);
            if diff.abs() <= tol {
                Ok(())
            } else {
                Err(HybridStepError::Contract {
                    node: node_name.to_owned(),
                    violation: ContractViolation::MassBalance {
                        port_mass_in_kg: 0.0,
                        stored_change_kg: diff,
                        tolerance_kg: tol,
                    },
                })
            }
        }
        _ => Err(HybridStepError::Contract {
            node: node_name.to_owned(),
            violation: ContractViolation::MassAvailability {
                old_available: old_mass.is_some(),
                new_available: new_mass.is_some(),
            },
        }),
    }
}

fn check_reset_entropy(
    node_name: &str,
    old_entropy: Option<f64>,
    new_entropy: Option<f64>,
    port_entropy_in: f64,
    generated: f64,
) -> Result<Option<(f64, f64, f64, f64)>, HybridStepError> {
    match (old_entropy, new_entropy) {
        (None, None) => Ok(None),
        (Some(old), Some(new)) => {
            if !old.is_finite() {
                return Err(HybridStepError::Contract {
                    node: node_name.to_owned(),
                    violation: ContractViolation::StoredEntropy {
                        endpoint: "accepted",
                        value_j_per_k: old,
                    },
                });
            }
            if !new.is_finite() {
                return Err(HybridStepError::Contract {
                    node: node_name.to_owned(),
                    violation: ContractViolation::StoredEntropy {
                        endpoint: "candidate",
                        value_j_per_k: new,
                    },
                });
            }
            let stored_change = new - old;
            let defect = port_entropy_in + generated - stored_change;
            let scale = old
                .abs()
                .max(new.abs())
                .max(port_entropy_in.abs())
                .max(generated.abs());
            let tol = 128.0 * f64::EPSILON * scale + f64::MIN_POSITIVE;
            if defect.is_finite() && defect.abs() <= tol {
                Ok(Some((port_entropy_in, generated, stored_change, defect)))
            } else {
                Err(HybridStepError::Contract {
                    node: node_name.to_owned(),
                    violation: ContractViolation::EntropyBalance {
                        port_entropy_in_j_per_k: port_entropy_in,
                        entropy_generated_j_per_k: generated,
                        stored_change_j_per_k: stored_change,
                        tolerance_j_per_k: tol,
                    },
                })
            }
        }
        _ => Err(HybridStepError::Contract {
            node: node_name.to_owned(),
            violation: ContractViolation::EntropyAvailability {
                old_available: old_entropy.is_some(),
                new_available: new_entropy.is_some(),
            },
        }),
    }
}
