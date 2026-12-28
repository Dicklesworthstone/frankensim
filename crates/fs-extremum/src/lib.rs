//! Bounded search for the least favourable admissible state of one quantity
//! (FE B-W1-EXTREMA-02, plan §6.21, FS-K24).
//!
//! A [`Domain`] is a finite list of modes (source combinations, switch and
//! control states) and a box of uncertain inputs. The model is a black box: a
//! callback from a mode and a point of the box to an [`Observation`]. Inputs
//! that move together are one [`Dimension`] the callback uses more than once,
//! never several dimensions.
//!
//! - Every mode is searched as its own region: a maximum found on one branch
//!   says nothing about another.
//! - Within a mode the callback names the state its answer belongs to (a tap
//!   position, a stalled motor, a tripped device). Where two states meet, the
//!   search closes in on the boundary and evaluates both sides of it
//!   ([`Threshold`]), because the worst value may sit just short of a jump.
//! - The worst state found is reduced to a [`Minimal`] case: each input is put
//!   back to nominal while the finding persists.
//!
//! What a result may be called follows from its [`MethodLabel`] alone. Only a
//! finite set with every member evaluated is a bound, over that set. A search
//! or a corner set is an observed extremum, whatever its budget, and finding nothing beyond the
//! limit shows nothing beyond the points evaluated.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use fs_dfo::differential_evolution::{
    DifferentialEvolutionConfig, DifferentialEvolutionError, DifferentialEvolutionRunError,
    DifferentialEvolutionState,
};
use fs_dfo::direct::{DirectConfig, DirectError, DirectRunError, DirectState, DirectStop};
use fs_exec::Cx;

/// Crate version, for replay records.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Most uncertain inputs of one domain.
pub const MAX_DIMENSIONS: usize = 32;
/// Most modes of one domain.
pub const MAX_MODES: usize = 4096;
/// Largest evaluation budget: every evaluated point is kept.
pub const MAX_EVALUATIONS: usize = 100_000;

/// States of one region whose boundary is followed, worst first.
const FOLLOWED_STATES: usize = 8;
/// Halvings of a segment that crosses a state boundary: at most this many
/// evaluations, and an interval of 2^-48 of the segment.
const HALVINGS: usize = 48;
/// The share of a value within which a case without a limit still counts as
/// the same finding while it is reduced.
const SAME_FINDING: f64 = 1e-9;

/// One uncertain input, with the value it takes when nothing is wrong.
#[derive(Debug, Clone, PartialEq)]
pub struct Dimension {
    /// Its name in the request and the report.
    pub id: String,
    /// Smallest admissible value.
    pub lo: f64,
    /// Largest admissible value; equal to `lo` for a fixed input.
    pub hi: f64,
    /// The value a reduced case returns to.
    pub nominal: f64,
}

/// Where a value lies in its dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// The dimension has one value.
    Fixed,
    /// At the smallest admissible value.
    Lower,
    /// At the largest admissible value.
    Upper,
    /// Between the two.
    Interior,
}

impl Place {
    /// The place's stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Lower => "lower",
            Self::Upper => "upper",
            Self::Interior => "interior",
        }
    }
}

impl Dimension {
    /// Where `x` lies in this dimension.
    #[must_use]
    #[allow(clippy::float_cmp)] // the ends are evaluated exactly as declared
    pub fn place(&self, x: f64) -> Place {
        if self.lo == self.hi {
            Place::Fixed
        } else if x == self.lo {
            Place::Lower
        } else if x == self.hi {
            Place::Upper
        } else {
            Place::Interior
        }
    }
}

/// The admissible states: every mode with every point of the box.
#[derive(Debug, Clone, PartialEq)]
pub struct Domain {
    /// The uncertain inputs, independent of each other.
    pub dimensions: Vec<Dimension>,
    /// The discrete states, at least one; the first is the nominal one.
    pub modes: Vec<String>,
}

/// Which end of the quantity is the unfavourable one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sense {
    /// A larger value is worse.
    Largest,
    /// A smaller value is worse.
    Smallest,
}

impl Sense {
    /// Whether `a` is worse than `b`.
    #[must_use]
    pub fn worse(self, a: f64, b: f64) -> bool {
        match self {
            Self::Largest => a > b,
            Self::Smallest => a < b,
        }
    }

    /// The quantity as something to minimize.
    fn score(self, value: f64) -> f64 {
        match self {
            Self::Largest => -value,
            Self::Smallest => value,
        }
    }
}

/// How the domain is explored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Every mode of a domain in which no input has a range.
    Exhaustive,
    /// Every corner of the box in every mode, and nothing between them.
    Corners,
    /// Corners, then DIRECT in each mode, then the state boundaries it met.
    /// Nothing is drawn at random.
    Direct,
    /// As `Direct`, with differential evolution from this seed.
    DifferentialEvolution {
        /// Seed of its random draws.
        seed: u64,
    },
}

/// What is asked of the search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plan {
    /// Which end is unfavourable.
    pub sense: Sense,
    /// How the domain is explored.
    pub method: Method,
    /// Most evaluations before the reduction, refused ones included.
    pub max_evaluations: usize,
    /// The value beyond which a state is a counterexample. Without it the
    /// worst state found is reduced for itself.
    pub limit: Option<f64>,
}

/// The model's answer at one point.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    /// The quantity.
    pub value: f64,
    /// The state the answer belongs to; empty when the model has only one.
    pub state: String,
}

/// Which stage of the search evaluated a point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoundBy {
    /// The nominal point of a mode.
    Nominal,
    /// A member of a finite set.
    Member,
    /// A corner of the box.
    Corner,
    /// The global search inside the box.
    Search,
    /// One side of a state boundary.
    Threshold,
    /// The reduction to a minimal case.
    Reduction,
}

impl FoundBy {
    /// The stage's stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Member => "member",
            Self::Corner => "corner",
            Self::Search => "search",
            Self::Threshold => "threshold",
            Self::Reduction => "reduction",
        }
    }
}

/// One evaluated point.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Index of the mode in [`Domain::modes`].
    pub mode: usize,
    /// One value per dimension, in the domain's order.
    pub point: Vec<f64>,
    /// The quantity there.
    pub value: f64,
    /// The state the model named.
    pub state: String,
    /// The stage that evaluated it.
    pub found_by: FoundBy,
}

/// A state boundary between two evaluated points of one mode, as close as the
/// halvings brought them.
#[derive(Debug, Clone, PartialEq)]
pub struct Threshold {
    /// The side whose state was followed.
    pub inside: Sample,
    /// The first point beyond it.
    pub outside: Sample,
}

/// What a result may be called.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultKind {
    /// No member of the declared finite set is worse.
    ExactDiscreteExtremum,
    /// The worst of the evaluated points, and nothing more.
    ObservedExtremum,
}

impl ResultKind {
    /// The kind's stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ExactDiscreteExtremum => "exact_discrete_extremum",
            Self::ObservedExtremum => "observed_extremum",
        }
    }
}

/// The one extremum method a result declares (plan §5.11.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MethodLabel {
    /// Every member of a finite set, each with a value.
    ExhaustiveEnumeration {
        /// Members evaluated.
        members: usize,
    },
    /// A search that stopped at its budget or its resolution.
    BoundedSearch {
        /// Evaluations allowed.
        budget: usize,
        /// What was run.
        method: &'static str,
    },
    /// A chosen set of points.
    SampledStress {
        /// Points evaluated.
        n: usize,
        /// How they were chosen.
        scheme: &'static str,
    },
}

impl MethodLabel {
    /// What a result of this method may be called. There is no other way to a
    /// [`ResultKind`], so a search or a sample cannot be reported as a bound.
    #[must_use]
    pub const fn kind(&self) -> ResultKind {
        match self {
            Self::ExhaustiveEnumeration { .. } => ResultKind::ExactDiscreteExtremum,
            Self::BoundedSearch { .. } | Self::SampledStress { .. } => ResultKind::ObservedExtremum,
        }
    }
}

/// A finding with as few inputs away from nominal as the reduction reached.
#[derive(Debug, Clone, PartialEq)]
pub struct Minimal {
    /// The reduced point and its value.
    pub sample: Sample,
    /// Dimensions still away from nominal.
    pub changed: Vec<usize>,
    /// Whether it needs a mode other than the first.
    pub mode_changed: bool,
    /// Evaluations the reduction took, on top of the search's budget.
    pub evaluations: usize,
}

/// What was explored in one mode.
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    /// Index of the mode.
    pub mode: usize,
    /// Points with a value.
    pub evaluated: usize,
    /// The states met there, sorted.
    pub states: Vec<String>,
    /// The worst value there.
    pub worst: Option<f64>,
    /// Why the global search ended there.
    pub stop: &'static str,
}

/// What was explored altogether.
#[derive(Debug, Clone, PartialEq)]
pub struct Coverage {
    /// Evaluations allowed.
    pub budget: usize,
    /// Evaluations made before the reduction, refused ones included.
    pub evaluations: usize,
    /// Points the model refused, by its code. They have no value and are not
    /// evidence of anything.
    pub refused: BTreeMap<String, usize>,
    /// Corners evaluated, over all modes.
    pub corners_evaluated: usize,
    /// Corners of the domain, saturating.
    pub corners_total: u64,
    /// One entry per mode.
    pub regions: Vec<Region>,
}

/// The search's result.
#[derive(Debug, Clone, PartialEq)]
pub struct Extremum {
    label: MethodLabel,
    /// The worst evaluated point.
    pub worst: Sample,
    /// The reduced case: of a state beyond the limit, or of the worst state
    /// when no limit was stated. `None` when no evaluated point is beyond the
    /// limit.
    pub minimal: Option<Minimal>,
    /// The state boundaries the search closed in on.
    pub thresholds: Vec<Threshold>,
    /// What was explored.
    pub coverage: Coverage,
}

impl Extremum {
    /// The method, and through it what the result may be called.
    #[must_use]
    pub const fn label(&self) -> MethodLabel {
        self.label
    }
}

/// Why there is no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtremumError {
    /// The domain or the plan is not one that can be searched.
    Input(String),
    /// Cancellation was requested.
    Cancelled,
    /// The model refused every point, by its codes.
    NothingEvaluated(BTreeMap<String, usize>),
    /// The optimizer refused its inputs or its workspace.
    Optimizer(String),
}

impl fmt::Display for ExtremumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(what) => f.write_str(what),
            Self::Cancelled => f.write_str("the search was cancelled; nothing is reported"),
            Self::NothingEvaluated(codes) => {
                write!(f, "the model refused every point of the search: {codes:?}")
            }
            Self::Optimizer(what) => write!(f, "optimizer: {what}"),
        }
    }
}

impl std::error::Error for ExtremumError {}

/// The model as the search calls it: the value at a point of a mode, or its
/// own refusal code.
pub type Model<'a> = dyn FnMut(usize, &[f64]) -> Result<Observation, String> + 'a;

impl Domain {
    fn check(&self, plan: &Plan) -> Result<Vec<usize>, ExtremumError> {
        let input = |what: String| Err(ExtremumError::Input(what));
        if self.modes.is_empty() || self.modes.len() > MAX_MODES {
            return input(format!("a domain has 1 to {MAX_MODES} modes"));
        }
        if self.dimensions.len() > MAX_DIMENSIONS {
            return input(format!("a domain has at most {MAX_DIMENSIONS} dimensions"));
        }
        let mut names = BTreeSet::new();
        if !self.modes.iter().all(|m| names.insert(m)) {
            return input("two modes have the same id".into());
        }
        names.clear();
        for d in &self.dimensions {
            if !names.insert(&d.id) {
                return input(format!("two dimensions are called {:?}", d.id));
            }
            let ordered = d.lo <= d.nominal && d.nominal <= d.hi && (d.hi - d.lo).is_finite();
            if !ordered {
                return input(format!(
                    "dimension {:?} needs finite lo <= nominal <= hi",
                    d.id
                ));
            }
        }
        if plan.max_evaluations == 0 || plan.max_evaluations > MAX_EVALUATIONS {
            return input(format!("the budget is 1 to {MAX_EVALUATIONS} evaluations"));
        }
        if plan.limit.is_some_and(|l| !l.is_finite()) {
            return input("the limit must be finite".into());
        }
        let ranged: Vec<usize> = (0..self.dimensions.len())
            .filter(|&i| self.dimensions[i].lo < self.dimensions[i].hi)
            .collect();
        match plan.method {
            Method::Exhaustive if !ranged.is_empty() => input(
                "exhaustive enumeration needs a finite set: every dimension must have one value"
                    .into(),
            ),
            Method::Exhaustive => Ok(ranged),
            _ if ranged.is_empty() => input(
                "no dimension has a range: enumerate the modes instead of searching them".into(),
            ),
            _ => Ok(ranged),
        }
    }

    fn nominal(&self) -> Vec<f64> {
        self.dimensions.iter().map(|d| d.nominal).collect()
    }
}

struct Run<'r, 'c, 'm> {
    domain: &'r Domain,
    plan: &'r Plan,
    ranged: Vec<usize>,
    cx: &'r Cx<'c>,
    model: &'r mut Model<'m>,
    /// Every point with a value, by mode, in the order evaluated.
    samples: Vec<Vec<Sample>>,
    refused: BTreeMap<String, usize>,
    evaluations: usize,
    /// Where the state boundaries of the current mode stop.
    ceiling: usize,
}

impl Run<'_, '_, '_> {
    /// Evaluates one point; `None` when the model refused it.
    fn at(
        &mut self,
        mode: usize,
        point: &[f64],
        found_by: FoundBy,
    ) -> Result<Option<Sample>, ExtremumError> {
        self.cx.checkpoint().map_err(|_| ExtremumError::Cancelled)?;
        self.evaluations += 1;
        let code = match (self.model)(mode, point) {
            Ok(o) if o.value.is_finite() => {
                let sample = Sample {
                    mode,
                    point: point.to_vec(),
                    value: o.value,
                    state: o.state,
                    found_by,
                };
                self.samples[mode].push(sample.clone());
                return Ok(Some(sample));
            }
            Ok(_) => "extremum.value_not_finite".to_string(),
            Err(code) => code,
        };
        *self.refused.entry(code).or_insert(0) += 1;
        Ok(None)
    }

    /// The first of the worst samples of `mode`.
    fn worst_of(&self, mode: usize) -> Option<&Sample> {
        worst(self.plan.sense, self.samples[mode].iter())
    }

    /// The corners in every mode, up to `allowance` evaluations: how many were
    /// asked for, and how many the domain has.
    fn corners(&mut self, allowance: usize) -> Result<(usize, u64), ExtremumError> {
        let per_mode = 1_u64 << self.ranged.len(); // at most MAX_DIMENSIONS bits
        let total = per_mode.saturating_mul(self.domain.modes.len() as u64);
        let mut done = 0;
        let mut point = self.domain.nominal();
        for corner in 0..per_mode {
            for (bit, &i) in self.ranged.iter().enumerate() {
                let d = &self.domain.dimensions[i];
                point[i] = if corner >> bit & 1 == 0 { d.lo } else { d.hi };
            }
            for mode in 0..self.domain.modes.len() {
                if done == allowance {
                    return Ok((done, total));
                }
                self.at(mode, &point, FoundBy::Corner)?;
                done += 1;
            }
        }
        Ok((done, total))
    }

    /// Whether the points of `mode` belong to more than one state.
    fn has_boundary(&self, mode: usize) -> bool {
        let mut states = self.samples[mode].iter().map(|s| &s.state);
        states
            .next()
            .is_some_and(|first| states.any(|s| s != first))
    }

    /// The global search in one mode, at most `allowance` evaluations: why it
    /// ended. A fifth of them is left for the state boundaries when it met any.
    fn inside(&mut self, mode: usize, allowance: usize) -> Result<&'static str, ExtremumError> {
        if allowance == 0 {
            return Ok("no_budget_left");
        }
        let sense = self.plan.sense;
        let bounds: Vec<[f64; 2]> = self
            .ranged
            .iter()
            .map(|&i| [self.domain.dimensions[i].lo, self.domain.dimensions[i].hi])
            .collect();
        let mut point = self.domain.nominal();
        let ranged = self.ranged.clone();
        // A refused point has no value. The optimizer needs one, and the least
        // interesting value seen so far neither attracts it nor becomes a finding.
        let mut dull = self.samples[mode]
            .iter()
            .map(|s| sense.score(s.value))
            .fold(f64::NEG_INFINITY, f64::max);
        let (cx, method) = (self.cx, self.plan.method);
        let mut score = |run: &mut Self, x: &[f64]| -> Result<f64, ExtremumError> {
            for (&i, &x) in ranged.iter().zip(x) {
                point[i] = x;
            }
            let found = run.at(mode, &point, FoundBy::Search)?;
            if let Some(s) = &found {
                dull = dull.max(sense.score(s.value));
            }
            Ok(match found {
                Some(s) => sense.score(s.value),
                None if dull.is_finite() => dull,
                None => 0.0,
            })
        };
        let first = allowance - allowance / 5;
        if let Method::DifferentialEvolution { seed } = method {
            let failed = |e| match e {
                DifferentialEvolutionRunError::Evaluation(e) => e,
                DifferentialEvolutionRunError::Solver(DifferentialEvolutionError::Cancelled) => {
                    ExtremumError::Cancelled
                }
                DifferentialEvolutionRunError::Solver(e) => ExtremumError::Optimizer(e.to_string()),
            };
            let population = (10 * bounds.len()).min(allowance / 4).max(4);
            let config = DifferentialEvolutionConfig {
                population_size: population,
                differential_weight: 0.7,
                crossover_probability: 0.9,
                seed: seed.wrapping_add(mode as u64),
                max_evaluations: allowance,
                max_population_entries: population * bounds.len(),
                target: None,
            };
            let mut state = DifferentialEvolutionState::new(cx, &bounds, None, config)
                .map_err(|e| failed(e.into()))?;
            state
                .advance(cx, first, &mut |x: &[f64]| score(self, x))
                .map_err(failed)?;
            if !self.has_boundary(mode) {
                state
                    .advance(cx, allowance - first, &mut |x: &[f64]| score(self, x))
                    .map_err(failed)?;
            }
            return Ok("evaluation_limit");
        }
        let failed = |e| match e {
            DirectRunError::Evaluation(e) => e,
            DirectRunError::Solver(DirectError::Cancelled) => ExtremumError::Cancelled,
            DirectRunError::Solver(e) => ExtremumError::Optimizer(e.to_string()),
        };
        let boxes = allowance + 1;
        let config = DirectConfig {
            max_evaluations: allowance,
            max_rectangles: boxes,
            max_rectangle_entries: boxes * bounds.len(),
            max_selection_comparisons: boxes.saturating_mul(boxes),
            epsilon: 1e-4,
            target: None,
        };
        let mut state = DirectState::new(cx, &bounds, config).map_err(|e| failed(e.into()))?;
        let mut report = state
            .advance(cx, first, &mut |x: &[f64]| score(self, x))
            .map_err(failed)?;
        if report.stop == DirectStop::Paused && !self.has_boundary(mode) {
            report = state
                .advance(cx, allowance - first, &mut |x: &[f64]| score(self, x))
                .map_err(failed)?;
        }
        Ok(match report.stop {
            DirectStop::ResolutionLimit => "resolution_limit",
            DirectStop::RectangleLimit | DirectStop::SelectionLimit => "partition_limit",
            DirectStop::EvaluationLimit | DirectStop::Paused | DirectStop::TargetReached => {
                "evaluation_limit"
            }
        })
    }

    /// Closes in on the boundary between each state met in `mode` and the
    /// nearest point of another state.
    fn boundaries(&mut self, mode: usize) -> Result<Vec<Threshold>, ExtremumError> {
        let sense = self.plan.sense;
        let mut best: Vec<Sample> = Vec::new();
        for s in &self.samples[mode] {
            match best.iter_mut().find(|b| b.state == s.state) {
                Some(b) if sense.worse(s.value, b.value) => *b = s.clone(),
                Some(_) => {}
                None => best.push(s.clone()),
            }
        }
        if best.len() < 2 {
            return Ok(Vec::new());
        }
        best.sort_by(|a, b| sense.score(a.value).total_cmp(&sense.score(b.value)));
        let mut found = Vec::new();
        for inside in best.into_iter().take(FOLLOWED_STATES) {
            let mut nearest: Option<(f64, &Sample)> = None;
            for s in self.samples[mode]
                .iter()
                .filter(|s| s.state != inside.state)
            {
                let far = self.distance(&inside.point, &s.point);
                if nearest.is_none_or(|(d, _)| far < d) {
                    nearest = Some((far, s));
                }
            }
            let Some((_, outside)) = nearest else {
                continue;
            };
            let outside = outside.clone();
            found.extend(self.close_in(inside, outside)?);
        }
        Ok(found)
    }

    /// Distance between two points of the box in units of its sides, squared.
    fn distance(&self, a: &[f64], b: &[f64]) -> f64 {
        self.ranged
            .iter()
            .map(|&i| {
                let d = &self.domain.dimensions[i];
                let part = (a[i] - b[i]) / (d.hi - d.lo);
                part * part
            })
            .sum()
    }

    /// Halves the segment from `inside` to `outside`, keeping its ends in
    /// different states, until the budget ends. `None` when the model refuses
    /// a point on the way: the boundary is then not placed.
    fn close_in(
        &mut self,
        mut inside: Sample,
        mut outside: Sample,
    ) -> Result<Option<Threshold>, ExtremumError> {
        for _ in 0..HALVINGS {
            let middle: Vec<f64> = inside
                .point
                .iter()
                .zip(&outside.point)
                .map(|(a, b)| a + 0.5 * (b - a))
                .collect();
            if middle == inside.point || middle == outside.point {
                break;
            }
            if self.evaluations >= self.ceiling {
                break;
            }
            match self.at(inside.mode, &middle, FoundBy::Threshold)? {
                None => return Ok(None),
                Some(s) if s.state == inside.state => inside = s,
                Some(s) => outside = s,
            }
        }
        Ok(Some(Threshold { inside, outside }))
    }

    /// Puts the mode and each input back to nominal while the finding stays.
    fn reduce(&mut self, worst: &Sample) -> Result<Option<Minimal>, ExtremumError> {
        let sense = self.plan.sense;
        let holds = |value: f64| match self.plan.limit {
            Some(limit) => sense.worse(value, limit),
            None => {
                !sense.worse(worst.value, value)
                    || (worst.value - value).abs() <= SAME_FINDING * worst.value.abs()
            }
        };
        if !holds(worst.value) {
            return Ok(None);
        }
        let before = self.evaluations;
        let nominal = self.domain.nominal();
        let mut kept = worst.clone();
        // Every pass but the last puts at least one more input back.
        loop {
            let mut progress = false;
            for step in 0..=nominal.len() {
                let (mut mode, mut point) = (kept.mode, kept.point.clone());
                match step.checked_sub(1) {
                    None => mode = 0,
                    Some(i) => point[i] = nominal[i],
                }
                if mode == kept.mode && point == kept.point {
                    continue;
                }
                if let Some(s) = self.at(mode, &point, FoundBy::Reduction)?
                    && holds(s.value)
                {
                    kept = s;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        #[allow(clippy::float_cmp)] // nominal values are copied, not computed
        let changed = (0..nominal.len())
            .filter(|&i| kept.point[i] != nominal[i])
            .collect();
        Ok(Some(Minimal {
            changed,
            mode_changed: kept.mode != 0,
            evaluations: self.evaluations - before,
            sample: kept,
        }))
    }
}

/// The first of the worst samples.
fn worst<'s>(sense: Sense, samples: impl Iterator<Item = &'s Sample>) -> Option<&'s Sample> {
    samples.fold(None, |kept, s| match kept {
        Some(k) if !sense.worse(s.value, k.value) => Some(k),
        _ => Some(s),
    })
}

/// Searches `domain` for its least favourable state.
///
/// The same domain, plan and model give the same result: points are evaluated
/// one at a time in an order that depends on nothing else, and the first of
/// equal values is kept.
///
/// # Errors
/// [`ExtremumError`]. A point the model refuses is counted in
/// [`Coverage::refused`]; only when it refuses all of them is that an error.
pub fn search(
    domain: &Domain,
    plan: &Plan,
    cx: &Cx<'_>,
    model: &mut Model<'_>,
) -> Result<Extremum, ExtremumError> {
    let ranged = domain.check(plan)?;
    let modes = domain.modes.len();
    let mut run = Run {
        domain,
        plan,
        ranged,
        cx,
        model,
        samples: vec![Vec::new(); modes],
        refused: BTreeMap::new(),
        evaluations: 0,
        ceiling: 0,
    };
    let mut stops = vec!["not_searched"; modes];
    let mut thresholds = Vec::new();
    let (mut corners_evaluated, mut corners_total) = (0, 0);
    match plan.method {
        Method::Exhaustive => {
            let point = domain.nominal();
            for mode in 0..modes.min(plan.max_evaluations) {
                run.at(mode, &point, FoundBy::Member)?;
            }
        }
        Method::Corners => {
            (corners_evaluated, corners_total) = run.corners(plan.max_evaluations)?;
        }
        Method::Direct | Method::DifferentialEvolution { .. } => {
            let point = domain.nominal();
            for mode in 0..modes.min(plan.max_evaluations / 4) {
                run.at(mode, &point, FoundBy::Nominal)?;
            }
            (corners_evaluated, corners_total) = run.corners(plan.max_evaluations / 2)?;
            for (mode, stop) in stops.iter_mut().enumerate() {
                // An equal share of what is left, the last mode taking the rest.
                let share = (plan.max_evaluations - run.evaluations) / (modes - mode);
                run.ceiling = run.evaluations + share;
                *stop = run.inside(mode, share)?;
                thresholds.extend(run.boundaries(mode)?);
            }
        }
    }
    let evaluations = run.evaluations;
    let searched: Vec<usize> = run.samples.iter().map(Vec::len).collect();
    let label = match plan.method {
        Method::Exhaustive if evaluations == modes && run.refused.is_empty() => {
            MethodLabel::ExhaustiveEnumeration { members: modes }
        }
        Method::Exhaustive => MethodLabel::SampledStress {
            n: searched.iter().sum(),
            scheme: "part_of_a_finite_set",
        },
        Method::Corners => MethodLabel::SampledStress {
            n: searched.iter().sum(),
            scheme: "deterministic_corners",
        },
        Method::Direct => MethodLabel::BoundedSearch {
            budget: plan.max_evaluations,
            method: "corners+direct+state_boundaries",
        },
        Method::DifferentialEvolution { .. } => MethodLabel::BoundedSearch {
            budget: plan.max_evaluations,
            method: "corners+differential_evolution+state_boundaries",
        },
    };
    let regions = (0..modes)
        .map(|mode| Region {
            mode,
            evaluated: searched[mode],
            states: run.samples[mode]
                .iter()
                .map(|s| s.state.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            worst: run.worst_of(mode).map(|s| s.value),
            stop: stops[mode],
        })
        .collect();
    let Some(found) = worst(plan.sense, run.samples.iter().flatten()).cloned() else {
        return Err(ExtremumError::NothingEvaluated(run.refused));
    };
    let coverage = Coverage {
        budget: plan.max_evaluations,
        evaluations,
        refused: run.refused.clone(),
        corners_evaluated,
        corners_total,
        regions,
    };
    let minimal = run.reduce(&found)?;
    // Putting an input back can uncover a worse state still.
    let found = worst(plan.sense, run.samples.iter().flatten())
        .cloned()
        .unwrap_or(found);
    Ok(Extremum {
        label,
        worst: found,
        minimal,
        thresholds,
        coverage,
    })
}
