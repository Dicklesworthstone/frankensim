//! Stalled motors with hysteresis (FE B-W1-ACNET-04C, plan §6.3.1).
//!
//! A motor whose terminal voltage falls below its stall voltage draws its
//! locked-rotor current and stays on the network; it runs again only when
//! that voltage reaches its reacceleration voltage. Between the two, both
//! states can hold themselves up, so a network has a set of self-consistent
//! stall states, not one. [`solve_stall_states`] returns them and never
//! picks one by iteration history.
//!
//! With `S` the stalled set and `V_m(S)` motor `m`'s terminal voltage in the
//! nonlinear steady state of the network with `S` stalled, `S` is
//! self-consistent when every stalled motor is below its reacceleration
//! voltage and every running one is at or above its stall voltage.
//!
//! - **The bracket.** The most-stalled state is reached from every motor
//!   stalled by releasing each that reaches its reacceleration voltage, and
//!   the least-stalled from every motor running by stalling each below its
//!   stall voltage: at most `n + 1` solves each, every motor looked at after
//!   every solve. Where a stall raises no motor's terminal voltage, every
//!   self-consistent set lies between the two, and the sets between them are
//!   enumerated over the motors on which they differ.
//! - **When it applies.** The network has no capacitance and no
//!   current-limited source, and no stall raised the terminal voltage of any
//!   motor or ZIP load: along both iterations, and for each motor stalled
//!   alone and each released alone. The iterations by themselves do not show
//!   it: two like motors on opposite legs of a shared neutral stall and run
//!   together along both, balanced, while either one stalled alone raises the
//!   other's voltage and can hold itself up.
//! - **Otherwise** every set of the motors is solved, up to the caller's
//!   cap ([`StallPath::JointEnumeration`] says why).
//! - A running motor whose solve ends below its load's minimum voltage,
//!   which is at most its stall voltage, is below its stall voltage there:
//!   that set is not self-consistent.
//!
//! With [`StallControls::trace`] every candidate is followed up from no load
//! ([`crate::trace_load_family`]) instead of solved by Newton's method from a
//! linear start, so each state is on the upper-voltage branch of its own
//! load family and says so. A candidate whose family folds before the
//! stated load is unsolved.
//!
//! No-claim boundary: a static envelope over self-consistent states. It
//! does not say which of them occurs, how long one lasts, or that any is
//! dynamically stable.

use std::collections::{BTreeMap, BTreeSet};

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::continuation::{ContinuationControls, ContinuationOutcome, trace_load_family};
use crate::islands::has_capacitance;
use crate::nonlinear::{NonlinearControls, NonlinearReport, check_controls, solve_nonlinear};
use crate::{AcNetError, ElementKind, NetworkReport, NetworkSpec};

/// Most motors one request may give a stall model.
pub const MAX_STALL_MOTORS: usize = 32;
/// Largest enumeration cap a request may set: `2^10` candidate solves.
pub const MAX_STALL_ENUMERATION: usize = 10;
/// What a stall report does not say.
pub const STALL_NO_CLAIM: &str = "a static envelope over self-consistent stall states: not which \
one occurs, how long it lasts, or whether it is dynamically stable";

/// One motor's stall behaviour, all of it the caller's data.
#[derive(Debug, Clone, PartialEq)]
pub struct StallModel {
    /// The [`ElementKind::ZipLoad`] that is the motor while it runs.
    pub element: String,
    /// Below this terminal voltage magnitude, in volts, a running motor
    /// stalls. At least the load's `v_min_v`.
    pub stall_below_v: f64,
    /// At or above this terminal voltage magnitude, in volts, a stalled
    /// motor runs again. Above `stall_below_v`.
    pub reaccelerate_at_v: f64,
    /// The impedance across its terminals while stalled, in ohms.
    pub locked_rotor_ohm: C64,
}

/// Controls of a stall study. There are no defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StallControls {
    /// Controls of every steady-state solve.
    pub solve: NonlinearControls,
    /// Most motors enumerated jointly, `1..=MAX_STALL_ENUMERATION`.
    pub enumeration_cap: usize,
    /// Follow every state up from no load, which names its branch. `None`
    /// solves each from a linear start, and leaves its branch unnamed.
    pub trace: Option<ContinuationControls>,
}

/// Why the bracket was not used.
#[derive(Debug, Clone, PartialEq)]
pub enum BracketRefusal {
    /// This element has capacitance, so a stall can raise a voltage.
    Capacitance {
        /// First such element id, sorted.
        element: String,
    },
    /// This element is a current-limited source.
    CurrentLimitedSource {
        /// First such element id, sorted.
        element: String,
    },
    /// Between two compared states, more stalled motors came with a higher
    /// voltage across this motor or ZIP load.
    VoltageRoseWithStall {
        /// First such element id, sorted.
        element: String,
    },
    /// A state the bracket needs has no computed steady state, or its solve
    /// ended with a running motor below its load's minimum voltage.
    StateNotSolved {
        /// The motors stalled in it, sorted.
        stalled: Vec<String>,
    },
    /// The two iterations did not end at self-consistent states with one
    /// stalled set inside the other.
    EndsNotNested {
        /// Where the iteration from every motor running ended, sorted.
        least: Vec<String>,
        /// Where the iteration from every motor stalled ended, sorted.
        most: Vec<String>,
    },
}

/// How the states were found.
#[derive(Debug, Clone, PartialEq)]
pub enum StallPath {
    /// The two extreme states, and the sets between them.
    Bracket,
    /// Every set of the motors, up to the cap.
    JointEnumeration {
        /// Why the bracket was not used.
        because: BracketRefusal,
    },
}

/// One motor in one state.
#[derive(Debug, Clone, PartialEq)]
pub struct MotorState {
    /// The motor's element id.
    pub element: String,
    /// Whether it is stalled.
    pub stalled: bool,
    /// Its terminal voltage magnitude, in volts.
    pub voltage_v: f64,
    /// Whether that voltage is in its hysteresis band, where the other
    /// state is admissible too.
    pub in_band: bool,
}

/// One self-consistent state.
#[derive(Debug, Clone, PartialEq)]
pub struct StallState {
    /// Every motor with a stall model, sorted by element id.
    pub motors: Vec<MotorState>,
    /// The network's steady state, each stalled motor as its locked-rotor
    /// impedance under its own element id.
    pub steady_state: NonlinearReport,
}

/// A candidate state with no computed steady state.
#[derive(Debug, Clone, PartialEq)]
pub struct UnsolvedState {
    /// The motors stalled in it, sorted.
    pub stalled: Vec<String>,
    /// The refusal.
    pub refusal: AcNetError,
}

/// A motor that other motors' stall pulls below its stall voltage: at or
/// above it with every motor running, below it with the others of a
/// returned state stalled and itself still running.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeMotor {
    /// The motor's element id.
    pub element: String,
    /// Its terminal voltage with every motor running, in volts.
    pub voltage_before_v: f64,
    /// Its terminal voltage, still running, with the others stalled, in
    /// volts (the lowest over the returned states).
    pub voltage_after_v: f64,
}

/// The self-consistent stall states of a network.
#[derive(Debug, Clone, PartialEq)]
pub struct StallReport {
    /// How they were found.
    pub path: StallPath,
    /// Whether every self-consistent state the path covers is in `states`:
    /// false when a cap was reached or a candidate was not solved.
    pub enumeration_closed: bool,
    /// The states, fewest stalled motors first, then by motor id.
    pub states: Vec<StallState>,
    /// Index of the state whose stalled set lies in every other's.
    pub least_stalled: Option<usize>,
    /// Index of the state whose stalled set holds every other's.
    pub most_stalled: Option<usize>,
    /// Candidates with no computed steady state.
    pub unsolved: Vec<UnsolvedState>,
    /// `stall_cascade_indicated`: empty when no returned state shows one.
    pub cascade: Vec<CascadeMotor>,
    /// Motors whose part in a cascade could not be computed, sorted: a
    /// state it needs has no computed steady state.
    pub cascade_not_computed: Vec<String>,
    /// Steady-state solves run.
    pub solves: usize,
}

/// Stalled motors, one bit each in sorted id order.
type Set = u64;

/// What solving one candidate gave.
enum Outcome {
    Solved {
        report: Box<NonlinearReport>,
        /// Each motor's terminal voltage magnitude.
        motor_v: Vec<f64>,
        /// Each other ZIP load's.
        load_v: Vec<f64>,
    },
    /// The solve ended with this running motor below its load's minimum
    /// voltage, which is at most its stall voltage.
    RunningBelowMinimum {
        motor: usize,
        voltage_v: f64,
    },
    Refused(AcNetError),
}

impl Outcome {
    /// Motor `m`'s terminal voltage in a state where it runs, when known.
    fn running(&self, m: usize) -> Option<f64> {
        match self {
            Self::Solved { motor_v, .. } => Some(motor_v[m]),
            Self::RunningBelowMinimum { motor, voltage_v } if *motor == m => Some(*voltage_v),
            _ => None,
        }
    }
}

struct Study<'a, 'c> {
    spec: &'a NetworkSpec,
    controls: &'a StallControls,
    motors: Vec<&'a StallModel>,
    /// Ids and terminals of the ZIP loads with no stall model.
    loads: Vec<(&'a str, [&'a str; 2])>,
    solved: BTreeMap<Set, Outcome>,
    cx: &'a Cx<'c>,
}

fn bad(element: &str, reason: &'static str) -> AcNetError {
    AcNetError::BadStallModel {
        element: element.to_string(),
        reason,
    }
}

fn check_model(spec: &NetworkSpec, m: &StallModel) -> Result<(), AcNetError> {
    let Some(e) = spec.elements.iter().find(|e| e.id == m.element) else {
        return Err(bad(&m.element, "names no element of the network"));
    };
    let ElementKind::ZipLoad { v_min_v, .. } = &e.kind else {
        return Err(bad(&m.element, "is not a ZIP load"));
    };
    if !(m.stall_below_v.is_finite() && m.stall_below_v > 0.0) {
        return Err(bad(&m.element, "stall_below_v must be finite and positive"));
    }
    if !(m.reaccelerate_at_v.is_finite() && m.reaccelerate_at_v > m.stall_below_v) {
        return Err(bad(
            &m.element,
            "reaccelerate_at_v must be finite and above stall_below_v",
        ));
    }
    if *v_min_v > m.stall_below_v {
        return Err(bad(
            &m.element,
            "stall_below_v must be at least the load's v_min_v",
        ));
    }
    let z = m.locked_rotor_ohm;
    if !(z.re.is_finite() && z.im.is_finite() && z.re >= 0.0 && z != C64::ZERO) {
        return Err(bad(
            &m.element,
            "locked_rotor_ohm must be finite and nonzero, with no negative resistance",
        ));
    }
    Ok(())
}

/// The steady state of one candidate's network.
fn steady_state(
    spec: &NetworkSpec,
    controls: &StallControls,
    cx: &Cx<'_>,
) -> Result<NonlinearReport, AcNetError> {
    let Some(trace) = &controls.trace else {
        return solve_nonlinear(spec, &controls.solve, cx);
    };
    match trace_load_family(spec, &controls.solve, trace, cx)? {
        ContinuationOutcome::Reached(reached) => Ok(reached.steady_state),
        ContinuationOutcome::Fold(fold) => Err(AcNetError::FoldBeforeDemand {
            nose_load_factor: fold.nose_load_factor,
            critical_node: fold.critical_node,
        }),
    }
}

fn across(report: &NetworkReport, [a, b]: [&str; 2]) -> f64 {
    let at = |node: &str| {
        report
            .node_voltages
            .binary_search_by(|n| n.node.as_str().cmp(node))
            .map_or(C64::ZERO, |k| report.node_voltages[k].voltage)
    };
    (at(a) - at(b)).abs()
}

fn zip_terminals(kind: &ElementKind) -> Option<[&str; 2]> {
    match kind {
        ElementKind::ZipLoad { a, b, .. } => Some([a, b]),
        _ => None,
    }
}

impl<'a, 'c> Study<'a, 'c> {
    fn new(
        spec: &'a NetworkSpec,
        models: &'a [StallModel],
        controls: &'a StallControls,
        cx: &'a Cx<'c>,
    ) -> Result<Self, AcNetError> {
        check_controls(&controls.solve)?;
        if !(1..=MAX_STALL_ENUMERATION).contains(&controls.enumeration_cap) {
            return Err(AcNetError::BadNonlinearControls {
                reason: "enumeration_cap must be in 1..=MAX_STALL_ENUMERATION",
            });
        }
        if models.is_empty() {
            return Err(bad("", "a stall study needs at least one motor"));
        }
        if models.len() > MAX_STALL_MOTORS {
            return Err(AcNetError::TooLarge {
                what: "motors with a stall model",
                count: models.len(),
                limit: MAX_STALL_MOTORS,
            });
        }
        let mut motors: Vec<&StallModel> = models.iter().collect();
        motors.sort_by(|a, b| a.element.cmp(&b.element));
        for pair in motors.windows(2) {
            if pair[0].element == pair[1].element {
                return Err(bad(&pair[0].element, "has two stall models"));
            }
        }
        for m in &motors {
            check_model(spec, m)?;
        }
        let mut loads: Vec<(&str, [&str; 2])> = spec
            .elements
            .iter()
            .filter(|e| !motors.iter().any(|m| m.element == e.id))
            .filter_map(|e| Some((e.id.as_str(), zip_terminals(&e.kind)?)))
            .collect();
        loads.sort_unstable();
        Ok(Self {
            spec,
            controls,
            motors,
            loads,
            solved: BTreeMap::new(),
            cx,
        })
    }

    fn all(&self) -> Set {
        (1 << self.motors.len()) - 1
    }

    fn names(&self, set: Set) -> Vec<String> {
        self.members(set)
            .map(|k| self.motors[k].element.clone())
            .collect()
    }

    fn members(&self, set: Set) -> impl Iterator<Item = usize> + use<> {
        (0..self.motors.len()).filter(move |k| (set >> k) & 1 == 1)
    }

    /// The network with `set` stalled.
    fn network(&self, set: Set) -> NetworkSpec {
        let mut spec = self.spec.clone();
        for k in self.members(set) {
            let model = self.motors[k];
            for e in spec.elements.iter_mut().filter(|e| e.id == model.element) {
                if let Some([a, b]) = zip_terminals(&e.kind).map(|t| t.map(str::to_string)) {
                    e.kind = ElementKind::Impedance {
                        a,
                        b,
                        z: model.locked_rotor_ohm,
                    };
                }
            }
        }
        spec
    }

    /// Solves `set` once. A cancelled solve ends the study; every other
    /// refusal is the candidate's outcome.
    fn solve(&mut self, set: Set) -> Result<&Outcome, AcNetError> {
        if !self.solved.contains_key(&set) {
            let outcome = match steady_state(&self.network(set), self.controls, self.cx) {
                Ok(report) => {
                    let site = |id: &str| {
                        let e = self.spec.elements.iter().find(|e| e.id == id);
                        e.and_then(|e| zip_terminals(&e.kind))
                    };
                    Outcome::Solved {
                        motor_v: self
                            .motors
                            .iter()
                            .filter_map(|m| Some(across(&report.network, site(&m.element)?)))
                            .collect(),
                        load_v: self
                            .loads
                            .iter()
                            .map(|&(_, ends)| across(&report.network, ends))
                            .collect(),
                        report: Box::new(report),
                    }
                }
                Err(AcNetError::Cancelled) => return Err(AcNetError::Cancelled),
                Err(AcNetError::ConstantPowerBelowMinimumVoltage {
                    element,
                    voltage_v,
                    v_min_v,
                }) => match self.motors.iter().position(|m| m.element == element) {
                    Some(motor) => Outcome::RunningBelowMinimum { motor, voltage_v },
                    None => Outcome::Refused(AcNetError::ConstantPowerBelowMinimumVoltage {
                        element,
                        voltage_v,
                        v_min_v,
                    }),
                },
                Err(e) => Outcome::Refused(e),
            };
            self.solved.insert(set, outcome);
        }
        Ok(&self.solved[&set])
    }

    /// The motors whose terminal voltage is below their `limit`.
    fn where_below(&self, volts: &[f64], limit: impl Fn(&StallModel) -> f64) -> Set {
        (0..self.motors.len())
            .filter(|&k| volts[k] < limit(self.motors[k]))
            .fold(0, |set, k| set | (1 << k))
    }

    /// Whether `set` holds itself up at these voltages.
    fn consistent(&self, set: Set, volts: &[f64]) -> bool {
        let must_stall = self.where_below(volts, |m| m.stall_below_v);
        let may_stall = self.where_below(volts, |m| m.reaccelerate_at_v);
        must_stall & !set == 0 && set & !may_stall == 0
    }

    /// The first motor or load whose voltage is higher in `more` than in
    /// `fewer`, beyond twice the solver's voltage tolerance.
    fn rose(&self, fewer: Set, more: Set) -> Option<String> {
        let volts = |set: Set| match self.solved.get(&set) {
            Some(Outcome::Solved {
                motor_v, load_v, ..
            }) => Some(motor_v.iter().chain(load_v)),
            _ => None,
        };
        let slack = 2.0 * self.controls.solve.voltage_tol_v;
        let ids = (self.motors.iter().map(|m| m.element.as_str()))
            .chain(self.loads.iter().map(|&(id, _)| id));
        volts(fewer)?
            .zip(volts(more)?)
            .zip(ids)
            .filter(|((few, many), _)| **many > **few + slack)
            .map(|(_, id)| id.to_string())
            .min()
    }

    /// One monotone iteration from `start`: `next` gives the following set
    /// from the current one and its motor voltages. Ends at a set it maps to
    /// itself, after at most `n + 1` solves.
    fn iterate(
        &mut self,
        start: Set,
        next: impl Fn(&Self, Set, &[f64]) -> Set,
    ) -> Result<Result<Set, BracketRefusal>, AcNetError> {
        let mut set = start;
        loop {
            let volts = match self.solve(set)? {
                Outcome::Solved { motor_v, .. } => motor_v.clone(),
                _ => {
                    return Ok(Err(BracketRefusal::StateNotSolved {
                        stalled: self.names(set),
                    }));
                }
            };
            let following = next(self, set, &volts);
            if following == set {
                return Ok(Ok(set));
            }
            self.solve(following)?;
            let (fewer, more) = if following & !set == 0 {
                (following, set)
            } else {
                (set, following)
            };
            if let Some(element) = self.rose(fewer, more) {
                return Ok(Err(BracketRefusal::VoltageRoseWithStall { element }));
            }
            set = following;
        }
    }

    /// The least- and most-stalled sets, or why the bracket does not apply.
    fn bracket(&mut self) -> Result<Result<(Set, Set), BracketRefusal>, AcNetError> {
        let first = |hit: &dyn Fn(&ElementKind) -> bool| {
            let ids = self.spec.elements.iter().filter(|e| hit(&e.kind));
            ids.map(|e| e.id.clone()).min()
        };
        if let Some(element) = first(&|k| matches!(k, ElementKind::CurrentLimitedSource { .. })) {
            return Ok(Err(BracketRefusal::CurrentLimitedSource { element }));
        }
        if let Some(element) = first(&has_capacitance) {
            return Ok(Err(BracketRefusal::Capacitance { element }));
        }
        let all = self.all();
        for m in self.members(all) {
            let one = 1 << m;
            for (fewer, more) in [(0, one), (all & !one, all)] {
                for set in [fewer, more] {
                    if !matches!(self.solve(set)?, Outcome::Solved { .. }) {
                        return Ok(Err(BracketRefusal::StateNotSolved {
                            stalled: self.names(set),
                        }));
                    }
                }
                if let Some(element) = self.rose(fewer, more) {
                    return Ok(Err(BracketRefusal::VoltageRoseWithStall { element }));
                }
            }
        }
        let release =
            |s: &Self, set: Set, volts: &[f64]| set & s.where_below(volts, |m| m.reaccelerate_at_v);
        let most = match self.iterate(all, release)? {
            Ok(set) => set,
            Err(why) => return Ok(Err(why)),
        };
        let stall =
            |s: &Self, set: Set, volts: &[f64]| set | s.where_below(volts, |m| m.stall_below_v);
        let least = match self.iterate(0, stall)? {
            Ok(set) => set,
            Err(why) => return Ok(Err(why)),
        };
        let holds = |set: Set| match self.solved.get(&set) {
            Some(Outcome::Solved { motor_v, .. }) => self.consistent(set, motor_v),
            _ => false,
        };
        if !(holds(least) && holds(most) && least & !most == 0) {
            return Ok(Err(BracketRefusal::EndsNotNested {
                least: self.names(least),
                most: self.names(most),
            }));
        }
        Ok(Ok((least, most)))
    }

    /// Solves `base` with every subset of `over` stalled too.
    fn enumerate(&mut self, base: Set, over: Set) -> Result<(), AcNetError> {
        let mut sub = over;
        loop {
            self.solve(base | sub)?;
            if sub == 0 {
                return Ok(());
            }
            sub = (sub - 1) & over;
        }
    }

    /// The cascade finding over the self-consistent `sets`.
    fn cascade(&mut self, sets: &[Set]) -> Result<(Vec<CascadeMotor>, Vec<String>), AcNetError> {
        let mut found: BTreeMap<usize, CascadeMotor> = BTreeMap::new();
        let mut unknown = BTreeSet::new();
        for &set in sets {
            for m in self.members(set) {
                let before = self.solve(0)?.running(m);
                let after = self.solve(set & !(1 << m))?.running(m);
                let stall = self.motors[m].stall_below_v;
                match (before, after) {
                    // It stalls with every other motor running: no cascade.
                    (Some(before), _) if before < stall => {}
                    (_, Some(after)) if after >= stall => {}
                    (Some(voltage_before_v), Some(voltage_after_v)) => {
                        let entry = found.entry(m).or_insert_with(|| CascadeMotor {
                            element: self.motors[m].element.clone(),
                            voltage_before_v,
                            voltage_after_v,
                        });
                        entry.voltage_after_v = entry.voltage_after_v.min(voltage_after_v);
                    }
                    _ => {
                        unknown.insert(m);
                    }
                }
            }
        }
        let unknown = unknown.iter().filter(|m| !found.contains_key(*m));
        let unknown = unknown.map(|&m| self.motors[m].element.clone()).collect();
        Ok((found.into_values().collect(), unknown))
    }
}

/// The self-consistent stall states of `spec`, whose motors are the ZIP
/// loads named by `models` (module docs).
///
/// # Errors
/// - [`AcNetError::BadStallModel`] for a model that names no ZIP load, or
///   one twice, or whose voltages or impedance are out of range;
/// - [`AcNetError::BadNonlinearControls`] and [`AcNetError::TooLarge`] for
///   the controls and the number of motors;
/// - the refusal of the all-running network when no candidate state has a
///   computed steady state, unless a trace found a fold: that is a finding,
///   and the report then has no state;
/// - [`AcNetError::Cancelled`], polled in every solve.
pub fn solve_stall_states(
    spec: &NetworkSpec,
    models: &[StallModel],
    controls: &StallControls,
    cx: &Cx<'_>,
) -> Result<StallReport, AcNetError> {
    let mut study = Study::new(spec, models, controls, cx)?;
    let all = study.all();
    let (path, within_cap, bracket) = match study.bracket()? {
        Ok((least, most)) => {
            let between = most & !least;
            let ambiguous = between.count_ones() as usize;
            let within_cap = ambiguous <= controls.enumeration_cap;
            // With at most one motor between them, the ends are every state.
            if ambiguous >= 2 && within_cap {
                study.enumerate(least, between)?;
            }
            (StallPath::Bracket, ambiguous < 2 || within_cap, Some(most))
        }
        Err(because) => {
            let within_cap = study.motors.len() <= controls.enumeration_cap;
            if within_cap {
                study.enumerate(0, all)?;
            } else {
                study.solve(0)?;
                study.solve(all)?;
            }
            (StallPath::JointEnumeration { because }, within_cap, None)
        }
    };

    let mut sets: Vec<Set> = study
        .solved
        .iter()
        .filter(|(set, outcome)| match outcome {
            Outcome::Solved { motor_v, .. } => study.consistent(**set, motor_v),
            _ => false,
        })
        .map(|(&set, _)| set)
        .collect();
    sets.sort_by_key(|&set| (set.count_ones(), study.names(set)));
    let refused: Vec<(Set, AcNetError)> = study
        .solved
        .iter()
        .filter_map(|(&set, outcome)| match outcome {
            Outcome::Refused(e) => Some((set, e.clone())),
            _ => None,
        })
        .collect();
    let folded = |e: &AcNetError| matches!(e, AcNetError::FoldBeforeDemand { .. });
    if refused.len() == study.solved.len()
        && !refused.iter().any(|(_, e)| folded(e))
        && let Some((_, refusal)) = refused.first()
    {
        return Err(refusal.clone());
    }

    // Where the bracket applies, the most-stalled state shows any cascade.
    let (cascade, cascade_not_computed) = match bracket {
        Some(most) => study.cascade(&[most])?,
        None => study.cascade(&sets)?,
    };
    let least_stalled = (0..sets.len()).find(|&k| sets.iter().all(|s| sets[k] & !s == 0));
    let most_stalled = (0..sets.len()).find(|&k| sets.iter().all(|s| s & !sets[k] == 0));
    let states = sets
        .iter()
        .filter_map(|&set| match &study.solved[&set] {
            Outcome::Solved {
                report, motor_v, ..
            } => Some(StallState {
                motors: study
                    .motors
                    .iter()
                    .zip(motor_v)
                    .enumerate()
                    .map(|(k, (m, &voltage_v))| MotorState {
                        element: m.element.clone(),
                        stalled: (set >> k) & 1 == 1,
                        voltage_v,
                        in_band: (m.stall_below_v..m.reaccelerate_at_v).contains(&voltage_v),
                    })
                    .collect(),
                steady_state: (**report).clone(),
            }),
            _ => None,
        })
        .collect();
    Ok(StallReport {
        path,
        enumeration_closed: within_cap && refused.is_empty(),
        states,
        least_stalled,
        most_stalled,
        unsolved: refused
            .into_iter()
            .map(|(set, refusal)| UnsolvedState {
                stalled: study.names(set),
                refusal,
            })
            .collect(),
        cascade,
        cascade_not_computed,
        solves: study.solved.len(),
    })
}
