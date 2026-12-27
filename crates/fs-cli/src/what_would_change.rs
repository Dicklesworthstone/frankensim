//! `run` and `solve` with `--what-would-change`: which declared input changes the answer, and how far it has to move.
//!
//! The finished run is the starting point. Every step after it is a full solve of a copy of the project in which one
//! number differs, kept in the same ledger under its own run id. A slope only says where to look: each limit that is
//! reported lies between two solves, one with the answer of the run and one without it, at most 1 % of the distance
//! away on either side.
//!
//! The room of a requirement is what is left of its margin after every measured uncertainty. The answer is yes while
//! no requirement is short of room. A run with an uncertainty that nobody measured has not decided; its limits are
//! those of the measured part and the output says so.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use fs_blake3::ContentHash;
use fs_ledger::{EdgeRole, Ledger};
use fs_project::uncertainty::{DeclaredInput, InputField, Target, changed, declared_inputs};
use fs_project::{DecodedProject, ProjectSpec};

use crate::cli_output::{Diagnostic, OutputMode, exit, push_json_string, refusal};
use crate::json_read::JsonValue;
use crate::solve::{SolveRefusal, SolveRunStatus};
use crate::{CardPackSet, CommandOutput};

/// Solves that the search for one limit may use, and how many of them follow the slope before it halves the interval.
const MAX_SOLVES: usize = 16;
const BY_SLOPE: usize = 4;
/// The first step: 2 % of the way to the end of the range that is searched.
const FIRST_STEP: f64 = 0.02;
/// A limit is confirmed when the solves on its two sides are within 1 % of the distance from it.
const NEAR: f64 = 0.01;
/// How far a temperature may move [K], and by which factor any other input may change, unless `--free` says otherwise.
const TEMPERATURE_REACH_K: f64 = 100.0;
const FACTOR_REACH: f64 = 10.0;

/// What the user asked for.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Options {
    /// Inputs named with `--free`, with the range the user allows. Empty: the usual ones.
    free: Vec<(String, Option<(f64, f64)>)>,
}

/// Take `--what-would-change` and `--free` out of the arguments and leave the others in their order.
pub(crate) fn take_options(
    verb: &'static str,
    args: &[String],
) -> Result<(Vec<String>, Option<Options>), Diagnostic> {
    let usage = |what: String| {
        Diagnostic::new(
            verb,
            "cli-change-usage",
            what,
            "write `--what-would-change`, then for each input you may change `--free power:metal` or, with a range in SI units, `--free power:metal=1..5`",
        )
    };
    let (mut rest, mut asked, mut free) = (Vec::with_capacity(args.len()), false, Vec::new());
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--what-would-change" => asked = true,
            "--free" => {
                let value = args
                    .next()
                    .ok_or_else(|| usage("`--free` needs the name of an input".to_string()))?;
                let (name, range) = match value.rsplit_once('=') {
                    None => (value.as_str(), None),
                    Some((name, range)) => {
                        let ends = range.split_once("..").and_then(|(low, high)| {
                            Some((low.parse::<f64>().ok()?, high.parse::<f64>().ok()?))
                        });
                        match ends {
                            Some((low, high))
                                if low.is_finite() && high.is_finite() && low < high =>
                            {
                                (name, Some((low, high)))
                            }
                            _ => {
                                return Err(usage(format!(
                                    "`{range}` is not a range from a lower to a higher number"
                                )));
                            }
                        }
                    }
                };
                free.push((name.to_string(), range));
            }
            _ => rest.push(arg.clone()),
        }
    }
    if !asked && !free.is_empty() {
        return Err(usage(
            "`--free` belongs to `--what-would-change`".to_string(),
        ));
    }
    Ok((rest, asked.then_some(Options { free })))
}

/// The answer of one solve.
#[derive(Debug, Clone, PartialEq)]
struct Solved {
    run: String,
    /// Requirement and its room [its own unit].
    rooms: Vec<(String, f64)>,
    /// Uncertainties that nobody measured.
    unmeasured: Vec<String>,
    /// `yes`, `no` or `undecided`.
    word: &'static str,
}

impl Solved {
    fn yes(&self) -> bool {
        self.word == "yes"
    }

    fn room(&self) -> f64 {
        self.rooms
            .iter()
            .fold(f64::INFINITY, |low, (_, room)| low.min(*room))
    }

    /// Read the requirements and the uncertainties of a report.
    fn read(run: &str, report: &JsonValue) -> Option<Self> {
        let rows = |key: &str| report.get(key).and_then(JsonValue::as_array).unwrap_or(&[]);
        let (mut rooms, mut unmeasured) = (Vec::new(), Vec::new());
        let (mut yes, mut no) = (true, false);
        for requirement in rows("requirements") {
            let qoi = requirement.str_field("qoi")?;
            let known: f64 = rows("budget_terms")
                .iter()
                .filter(|term| term.str_field("qoi") == Some(qoi))
                .filter_map(|term| term.f64_field("value"))
                .sum();
            let left = requirement.f64_field("nominal_margin")?
                - requirement.f64_field("required_margin")?;
            let missing: Vec<String> = requirement
                .get("unmeasured_terms")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[])
                .iter()
                .filter_map(|term| term.as_str().map(str::to_string))
                .collect();
            if missing.is_empty() {
                let outcome = requirement.str_field("outcome")?;
                yes &= outcome == "satisfied";
                no |= outcome == "violated";
            } else {
                yes &= left - known >= 0.0;
                no |= left + known < 0.0;
            }
            for term in missing {
                if !unmeasured.contains(&term) {
                    unmeasured.push(term);
                }
            }
            rooms.push((qoi.to_string(), left - known));
        }
        (!rooms.is_empty()).then(|| Self {
            run: run.to_string(),
            rooms,
            unmeasured,
            word: if yes {
                "yes"
            } else if no {
                "no"
            } else {
                "undecided"
            },
        })
    }
}

/// One solve on the way from the declared values: how far it is from them, and its answer.
#[derive(Debug, Clone, PartialEq)]
struct Point {
    distance: f64,
    solved: Solved,
}

/// What lies on the way from the declared values to the end of the range.
#[derive(Debug, Clone, PartialEq)]
enum Found {
    /// The answer changes at `limit`; `same` and `other` are the solves on its two sides.
    Limit {
        limit: f64,
        same: Point,
        other: Point,
        /// Set when the two solves are further apart than [`NEAR`] promises: where the next one belonged, and why
        /// there is none. `limit` is then only where a straight line between the two runs out of room.
        open: Option<(f64, String)>,
    },
    /// The answer of the run as far as `last`. `refused` is where the solver no longer took the project, and why.
    Holds {
        last: Point,
        refused: Option<(f64, String)>,
    },
}

/// Find the nearest change of the answer in one direction, starting from `same`, which has the answer of the run.
/// `before` is a second point on that line (distance and room) and gives the first slope; it may lie behind the
/// declared values. `other` is a solve further out that is known to have another answer. `at` solves at a distance.
fn first_change(
    at: &mut dyn FnMut(f64) -> Result<Solved, String>,
    mut before: (f64, f64),
    mut same: Point,
    mut other: Option<Point>,
    end: f64,
) -> Found {
    let yes = same.solved.yes();
    let mut refused: Option<(f64, String)> = None;
    let mut between = 0;
    // Solves between `same` and `other` that gave no answer, and the point nearer to `same` to try after the first.
    let (mut misses, mut missed) = (0, None);
    let mut retry = None;
    for _ in 0..MAX_SOLVES {
        let next = if let Some(other) = &other {
            if near(&same, other) {
                break;
            }
            between += 1;
            let middle = 0.5 * (same.distance + other.distance);
            let guess = crossing(&same, other);
            if let Some(nearer) = retry.take() {
                nearer
            } else if between > BY_SLOPE {
                middle
            } else if guess * (1.0 - NEAR) > same.distance {
                guess * (1.0 - NEAR)
            } else if guess * (1.0 + NEAR) < other.distance {
                guess * (1.0 + NEAR)
            } else {
                middle
            }
        } else {
            let wall = refused.as_ref().map(|(distance, _)| *distance);
            if same.distance >= end || wall.is_some_and(|wall| wall <= same.distance * 1.02) {
                break;
            }
            let room = same.solved.room();
            let guess = same.distance + room * (same.distance - before.0) / (before.1 - room);
            let ahead = if guess.is_finite() && guess > same.distance {
                (guess * (1.0 + NEAR)).min(end)
            } else {
                end
            };
            match wall {
                Some(wall) if ahead >= wall => 0.5 * (same.distance + wall),
                _ => ahead,
            }
        };
        match at(next) {
            Err(why) if other.is_some() => {
                missed = Some((next, why));
                misses += 1;
                if misses == 2 {
                    break;
                }
                retry = Some(0.5 * (same.distance + next));
            }
            Err(why) => refused = Some((next, why)),
            Ok(solved) => {
                let point = Point {
                    distance: next,
                    solved,
                };
                if point.solved.yes() == yes {
                    before = (same.distance, same.solved.room());
                    same = point;
                } else {
                    other = Some(point);
                }
            }
        }
    }
    match other {
        Some(other) => {
            let crossed = crossing(&same, &other);
            let (limit, open) = if near(&same, &other) {
                let limit = crossed
                    .max(other.distance / (1.0 + NEAR))
                    .min(same.distance / (1.0 - NEAR))
                    .clamp(same.distance, other.distance);
                (limit, None)
            } else {
                let spent = || {
                    (
                        crossed,
                        format!("the search stops after {MAX_SOLVES} solves"),
                    )
                };
                (crossed, Some(missed.unwrap_or_else(spent)))
            };
            Found::Limit {
                limit,
                same,
                other,
                open,
            }
        }
        None => Found::Holds {
            last: same,
            refused,
        },
    }
}

/// Whether some limit lies within 1 % of its distance from both points.
fn near(same: &Point, other: &Point) -> bool {
    other.distance <= same.distance * (1.0 + NEAR) / (1.0 - NEAR) * (1.0 + 1.0e-12)
}

/// Where the room runs out on the straight line between two solves.
fn crossing(same: &Point, other: &Point) -> f64 {
    let (a, b) = (same.solved.room(), other.solved.room());
    let share = a / (a - b);
    let share = if share.is_finite() {
        share.clamp(0.0, 1.0)
    } else {
        0.5
    };
    same.distance + share * (other.distance - same.distance)
}

/// One input, what moving it does, and the work it took.
#[derive(Debug, Clone, PartialEq)]
struct Traced {
    input: DeclaredInput,
    /// Change of room for one unit of the input, from the first step.
    slope: f64,
    /// Where that slope alone would put the limit.
    predicted: Option<f64>,
    /// Direction of the search: `1` up, `-1` down.
    toward: f64,
    found: Option<Found>,
    /// A requirement that fails where the ones that were short of room are met.
    breaks: Option<String>,
    solves: usize,
    /// The lowest and the highest value that was solved.
    tested: (f64, f64),
}

impl Traced {
    fn value(&self, distance: f64) -> f64 {
        self.input.value + self.toward * distance
    }

    /// The size of a change: for a temperature its share of the distance to the limit of the requirement, for any
    /// other input its share of the declared value.
    fn share(&self, distance: f64, limit_k: f64) -> f64 {
        let whole = if self.input.unit() == "K" {
            (limit_k - self.input.value).abs().max(1.0)
        } else {
            self.input.value.abs()
        };
        distance / whole
    }
}

/// The range that is searched for one input, or `None` for an input that is zero and has no range from the user.
fn reach(input: &DeclaredInput, range: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let (low, high) = match range {
        Some(range) => range,
        None if input.unit() == "K" => (
            input.value - TEMPERATURE_REACH_K,
            input.value + TEMPERATURE_REACH_K,
        ),
        None if input.value == 0.0 => return None,
        None => {
            let (a, b) = (input.value / FACTOR_REACH, input.value * FACTOR_REACH);
            (a.min(b), a.max(b))
        }
    };
    Some((
        low.max(input.lowest).min(input.value),
        high.min(input.highest).max(input.value),
    ))
}

/// Move one input from its declared value until the answer changes.
fn trace(
    input: &DeclaredInput,
    range: (f64, f64),
    base: &Solved,
    solve: &mut dyn FnMut(f64) -> Result<Solved, String>,
) -> Traced {
    let (up, down) = (range.1 - input.value, input.value - range.0);
    let mut tried: Vec<Solved> = Vec::new();
    let mut solves = 0;
    let mut tested = (input.value, input.value);
    let mut at = |value: f64| {
        solves += 1;
        let solved = solve(value)?;
        tested = (tested.0.min(value), tested.1.max(value));
        tried.push(solved.clone());
        Ok(solved)
    };
    let same = (base.room().abs().max(1.0)) * 1.0e-5;
    let start = Point {
        distance: 0.0,
        solved: base.clone(),
    };
    let mut traced = Traced {
        input: input.clone(),
        slope: 0.0,
        predicted: None,
        toward: 1.0,
        found: None,
        breaks: None,
        solves: 0,
        tested: (input.value, input.value),
    };
    // A small step first, then the ends of the range: an input without a slope may still have an effect further out.
    let mut step = None;
    let mut wall: Option<(f64, String)> = None;
    'steps: for share in [FIRST_STEP, 1.0] {
        for (toward, length) in [(1.0, up), (-1.0, down)] {
            if length <= 0.0 || (share < 1.0 && step.is_some()) {
                continue;
            }
            let mut distance = share * length;
            // Where the solver refuses the project, ask again closer to the declared value.
            for _ in 0..4 {
                match at(input.value + toward * distance) {
                    Ok(solved) => {
                        let gain = solved.room() - base.room();
                        step = Some((toward, distance, solved));
                        if gain.abs() > same {
                            break 'steps;
                        }
                        break;
                    }
                    Err(why) => {
                        wall = Some((toward * distance, why));
                        distance *= 0.5;
                    }
                }
            }
        }
    }
    if let Some((toward, distance, solved)) = step {
        let gain = solved.room() - base.room();
        if gain.abs() > same {
            traced.slope = gain / (toward * distance);
            // A yes is lost where the room shrinks; anything else is won where it grows.
            let wanted = if base.yes() { -1.0 } else { 1.0 };
            traced.toward = wanted * traced.slope.signum();
            let predicted = input.value - base.room() / traced.slope;
            traced.predicted = Some(predicted);
            let end = if traced.toward > 0.0 { up } else { down };
            let toward_change = traced.toward;
            let mut along = |distance: f64| at(input.value + toward_change * distance);
            traced.found = Some(if toward != traced.toward {
                first_change(&mut along, (-distance, solved.room()), start, None, end)
            } else if solved.yes() == base.yes() {
                let before = (0.0, base.room());
                first_change(&mut along, before, Point { distance, solved }, None, end)
            } else {
                // This step already changed the answer: the limit is on this side of it.
                let known = Point { distance, solved };
                first_change(&mut along, (0.0, base.room()), start, Some(known), distance)
            });
        }
    } else if let Some((distance, why)) = wall {
        // No solve anywhere but at the declared value.
        traced.toward = distance.signum();
        traced.found = Some(Found::Holds {
            last: start,
            refused: Some((distance.abs(), why)),
        });
    }
    traced.solves = solves;
    traced.tested = tested;
    if !matches!(traced.found, Some(Found::Limit { .. })) && !base.yes() {
        traced.breaks = tried.iter().find_map(|solved| broken(base, solved));
    }
    traced
}

/// A requirement that `solved` fails although `base` meets it, where every requirement that `base` fails is met.
fn broken(base: &Solved, solved: &Solved) -> Option<String> {
    let pairs = || base.rooms.iter().zip(&solved.rooms);
    if pairs().any(|((_, was), (_, is))| *was < 0.0 && *is < 0.0) {
        return None;
    }
    pairs()
        .find(|((_, was), (_, is))| *was >= 0.0 && *is < 0.0)
        .map(|((name, _), _)| name.clone())
}

/// Two inputs that give a yes together, each moved by the same share of the way to the end of its range.
#[derive(Debug, Clone, PartialEq)]
struct Pair {
    /// Positions in the list of traced inputs, and the values at the limit.
    inputs: [(usize, f64); 2],
    same: Point,
    other: Point,
    solves: usize,
}

/// Everything there is to say.
struct Advice {
    base: Solved,
    limit_k: f64,
    traced: Vec<Traced>,
    skipped: Vec<DeclaredInput>,
    pair: Option<Pair>,
    /// The most room that any pair reached, when no change gives a yes.
    closest_pair: Option<([usize; 2], f64)>,
    solves: usize,
    seconds: f64,
}

/// Solve and append the answer to the output of a finished `run` or `solve`.
pub(crate) fn append(
    verb: &'static str,
    mut out: CommandOutput,
    options: Option<&Options>,
    ledger_path: &Path,
    cards: &[(crate::CardPackKind, std::path::PathBuf)],
    mode: OutputMode,
) -> CommandOutput {
    let Some(options) = options else {
        return out;
    };
    let Some(run) = (out.exit_code == exit::SUCCESS)
        .then(|| crate::extract_run_id_from_output(&out.stdout, mode))
        .flatten()
    else {
        return out;
    };
    let ledger = match crate::open_solve_ledger(ledger_path, &run, mode) {
        Ok(ledger) => ledger,
        Err(refused) => return with_stdout(out.stdout, refused),
    };
    let cards = match crate::admit_card_packs(cards, mode) {
        Ok(cards) => cards,
        Err(refused) => return with_stdout(out.stdout, refused),
    };
    match advise(&ledger, &cards, &run, options, mode == OutputMode::Text) {
        Ok(advice) => {
            match mode {
                OutputMode::Text => out.stdout.push_str(&advice.text()),
                OutputMode::Json => crate::inject_json_field(
                    &mut out.stdout,
                    "what_would_change",
                    &advice.json(&run),
                ),
            }
            out
        }
        Err(why) => {
            let diagnostic = Diagnostic::new(verb, why.code, why.what, why.fix).with_subject(run);
            with_stdout(out.stdout, refusal(mode, exit::REFUSED, &diagnostic, None))
        }
    }
}

/// Refuse a file whose run keeps no cooling report, before it is solved.
pub(crate) fn covers(project: &Path, mode: OutputMode) -> Result<(), CommandOutput> {
    let what = if crate::frankenscript::is_program(project) {
        "a program"
    } else if crate::assembly_run::cli::read_run_assembly(project, mode).is_some() {
        "an assembly"
    } else if crate::system_ledger::looks_like_scene(project) {
        "a system scene"
    } else {
        return Ok(());
    };
    let diagnostic = Diagnostic::new(
        "run",
        "cli-change-kind",
        format!("`--what-would-change` reads cooling projects so far, and this file is {what}"),
        "run it without `--what-would-change`; an assembly's inputs can be varied with `frankensim study`",
    )
    .with_subject(project.to_string_lossy());
    Err(refusal(mode, exit::USAGE, &diagnostic, None))
}

/// A refusal after a finished run: what the run printed stays.
fn with_stdout(stdout: String, refused: CommandOutput) -> CommandOutput {
    CommandOutput {
        stdout: stdout + &refused.stdout,
        ..refused
    }
}

fn advise(
    ledger: &Ledger,
    cards: &CardPackSet,
    run: &str,
    options: &Options,
    live: bool,
) -> Result<Advice, SolveRefusal> {
    let started = Instant::now();
    let project = retained_project(ledger, run)?;
    let base = answer_of(ledger, run)?;
    let limit_k = project
        .spec
        .requirements
        .iter()
        .flatten()
        .next()
        .map_or(f64::NAN, |requirement| requirement.limit.value);
    let mut inputs = Vec::new();
    let mut skipped = Vec::new();
    for (input, range) in chosen(&project.spec, &base, options)? {
        match reach(&input, range) {
            Some(range) => inputs.push((input, range)),
            None => skipped.push(input),
        }
    }
    let mut solves = 0;
    let mut first_s = None;
    let count = inputs.len();
    let mut solve = |moved: &[(&DeclaredInput, f64)]| {
        let clock = Instant::now();
        solves += 1;
        let solved = solve_changed(ledger, cards, run, &project.spec, moved);
        if first_s.is_none() {
            let seconds = clock.elapsed().as_secs_f64();
            first_s = Some(seconds);
            if live {
                eprintln!(
                    "What would change the answer: {count} inputs, 4 or more solves each. The first took {seconds:.1} s, so this takes about {:.0} s.",
                    seconds * 4.0 * count as f64
                );
            }
        }
        solved
    };
    let mut traced = Vec::new();
    for (input, range) in &inputs {
        if live {
            eprintln!("  {} ...", input.name());
        }
        traced.push(trace(input, *range, &base, &mut |value| {
            solve(&[(input, value)])
        }));
    }
    let none = !traced
        .iter()
        .any(|t| matches!(t.found, Some(Found::Limit { .. })));
    let (pair, closest_pair) = if none && !base.yes() {
        best_pair(&traced, &base, limit_k, &mut solve)
    } else {
        (None, None)
    };
    let rank = |t: &Traced| match &t.found {
        Some(Found::Limit { limit, .. }) => t.share(*limit, limit_k),
        _ => f64::INFINITY,
    };
    if pair.is_none() {
        traced.sort_by(|a, b| rank(a).total_cmp(&rank(b)));
    }
    Ok(Advice {
        base,
        limit_k,
        traced,
        skipped,
        pair,
        closest_pair,
        solves,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The inputs to move: those the user named; for a yes all of them; for a no those a designer chooses.
fn chosen(
    spec: &ProjectSpec,
    base: &Solved,
    options: &Options,
) -> Result<Vec<(DeclaredInput, Option<(f64, f64)>)>, SolveRefusal> {
    let all = declared_inputs(spec);
    if options.free.is_empty() {
        return Ok(all
            .into_iter()
            .filter(|input| base.yes() || input.is_design_choice())
            .map(|input| (input, None))
            .collect());
    }
    options
        .free
        .iter()
        .map(|(name, range)| {
            let input = all.iter().find(|input| input.name() == *name).ok_or_else(|| {
                let names: Vec<String> = all.iter().map(DeclaredInput::name).collect();
                SolveRefusal::plain(
                    "cli-change-input",
                    format!("this project has no input `{name}`"),
                    format!("use one of: {}", names.join(", ")),
                )
            })?;
            if let Some((low, high)) = range
                && !(*low..=*high).contains(&input.value)
            {
                return Err(SolveRefusal::plain(
                    "cli-change-range",
                    format!(
                        "the range {low}..{high} for `{name}` does not contain its present value {} {}",
                        input.value,
                        input.unit()
                    ),
                    "give a range in SI units around the value in the project",
                ));
            }
            Ok((input.clone(), *range))
        })
        .collect()
}

type SolveFn<'a> = dyn FnMut(&[(&DeclaredInput, f64)]) -> Result<Solved, String> + 'a;

/// When no input is enough alone: the three that help most, two at a time.
fn best_pair(
    traced: &[Traced],
    base: &Solved,
    limit_k: f64,
    solve: &mut SolveFn<'_>,
) -> (Option<Pair>, Option<([usize; 2], f64)>) {
    let mut helpful: Vec<(usize, f64, f64)> = traced
        .iter()
        .enumerate()
        .filter_map(|(index, t)| match &t.found {
            Some(Found::Holds { last, .. }) if last.solved.room() > base.room() => {
                Some((index, last.distance, last.solved.room()))
            }
            _ => None,
        })
        .collect();
    helpful.sort_by(|a, b| b.2.total_cmp(&a.2));
    helpful.truncate(3);
    let (mut best, mut best_share, mut closest) = (None, f64::INFINITY, None);
    for (rank, a) in helpful.iter().enumerate() {
        for b in &helpful[rank + 1..] {
            let ends = [(a.0, a.1), (b.0, b.1)];
            let values = |share: f64| ends.map(|(i, far)| (i, traced[i].value(share * far)));
            let mut solves = 0;
            let mut along = |share: f64| {
                solves += 1;
                let [x, y] = values(share);
                solve(&[(&traced[x.0].input, x.1), (&traced[y.0].input, y.1)])
            };
            let Ok(both) = along(1.0) else {
                continue;
            };
            let room = both.room();
            if !both.yes() {
                if closest.is_none_or(|(_, most)| room > most) {
                    closest = Some(([a.0, b.0], room));
                }
                continue;
            }
            let start = Point {
                distance: 0.0,
                solved: base.clone(),
            };
            let known = Point {
                distance: 1.0,
                solved: both,
            };
            let Found::Limit {
                limit,
                same,
                other,
                open,
            } = first_change(&mut along, (0.0, base.room()), start, Some(known), 1.0)
            else {
                continue;
            };
            // Where the limit was not pinned down, give the pair that was solved and says yes.
            let limit = if open.is_some() {
                other.distance
            } else {
                limit
            };
            let share: f64 = ends
                .iter()
                .map(|(i, far)| traced[*i].share(limit * far, limit_k))
                .sum();
            if share < best_share {
                best_share = share;
                best = Some(Pair {
                    inputs: values(limit),
                    same,
                    other,
                    solves,
                });
            }
        }
    }
    (best, closest)
}

/// Solve a copy of the project with these values, in the ledger of the run. The error says why there is no answer.
fn solve_changed(
    ledger: &Ledger,
    cards: &CardPackSet,
    run: &str,
    spec: &ProjectSpec,
    moved: &[(&DeclaredInput, f64)],
) -> Result<Solved, String> {
    let copy = changed(spec, moved).map_err(|e| e.to_string())?;
    let source = fs_project::print_sexpr(&copy).map_err(|e| e.to_string())?;
    let solved = solve_text(ledger, cards, run, &source)?;
    answer_of(ledger, &solved).map_err(|why| format!("{} [{}]", why.what, why.code))
}

/// Solve a project that has the geometry of `run`, in the ledger of that run, and return the new run. The error says
/// why there is no answer.
pub(crate) fn solve_text(
    ledger: &Ledger,
    cards: &CardPackSet,
    run: &str,
    source: &str,
) -> Result<String, String> {
    let copy = fs_project::parse_sexpr_migrating(source)
        .map_err(|e| e.to_string())?
        .decoded;
    let refused = |why: SolveRefusal| format!("{} [{}]", why.what, why.code);
    crate::voi_settle::ensure_escalated_geometry_imported(ledger, run, &copy).map_err(refused)?;
    let gate = fs_exec::CancelGate::new_clock_free();
    let started = Instant::now();
    let mut clock = move || started.elapsed().as_secs_f64();
    let outcome = crate::solve::run_solve(ledger, &gate, &mut clock, &copy, cards, &mut Vec::new())
        .map_err(refused)?;
    match outcome.status {
        SolveRunStatus::Completed => Ok(outcome.run),
        SolveRunStatus::BudgetExceeded {
            resource,
            used,
            granted,
        } => Err(format!(
            "the solve used {used:.3} of the {granted:.3} that the project allows for {resource}"
        )),
        SolveRunStatus::Cancelled => Err("the solve was cancelled".to_string()),
    }
}

/// The report that a finished run retained, or `None` when it cannot be read.
pub(crate) fn report_of(ledger: &Ledger, run: &str) -> Result<Option<JsonValue>, SolveRefusal> {
    let kept = crate::solve::load_completed_run(ledger, run)?;
    Ok(std::str::from_utf8(&kept.report_json)
        .ok()
        .and_then(|text| JsonValue::parse(text).ok()))
}

/// The answer that a finished run retained.
fn answer_of(ledger: &Ledger, run: &str) -> Result<Solved, SolveRefusal> {
    report_of(ledger, run)?
        .and_then(|report| Solved::read(run, &report))
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-change-no-requirement",
                format!("run `{run}` judges no requirement, so it has no answer that could change"),
                "declare a requirement in the project, for example a temperature limit",
            )
        })
}

/// The project that a finished run solved, with any budget or refinement that the command line added.
fn retained_project(ledger: &Ledger, run: &str) -> Result<DecodedProject, SolveRefusal> {
    let broken = |what: String| {
        SolveRefusal::plain(
            "cli-change-project",
            what,
            "solve the project again in a new ledger",
        )
    };
    let kept = crate::solve::load_completed_run(ledger, run)?;
    let first = kept
        .stages
        .first()
        .ok_or_else(|| broken(format!("run `{run}` has no first stage")))?;
    let edges = ledger
        .op_artifact_edges_bounded(first.1, 64)
        .map_err(|e| broken(format!("cannot read the inputs of run `{run}`: {e}")))?;
    let source = |artifact: &ContentHash| -> Option<String> {
        let info = ledger.artifact_info(artifact).ok()??;
        if info.kind != crate::solve::PROJECT_SOURCE_KIND {
            return None;
        }
        String::from_utf8(ledger.get_artifact(artifact).ok()??).ok()
    };
    let source = edges
        .edges
        .iter()
        .filter(|edge| edge.role == EdgeRole::In)
        .find_map(|edge| source(&edge.artifact))
        .ok_or_else(|| broken(format!("run `{run}` did not keep its project")))?;
    fs_project::parse_sexpr_migrating(&source)
        .map(|read| read.decoded)
        .map_err(|e| broken(format!("cannot read the project of run `{run}`: {e}")))
}

/// An input in words.
fn plain(input: &DeclaredInput) -> String {
    let what = match input.field {
        InputField::WarmestAmbient => {
            return "the warmest surroundings the project allows for".to_string();
        }
        InputField::Study(target) => match target {
            Target::Power => "the power in",
            Target::PowerScheduleScale => "the scale of the power history in",
            Target::ConvectionCoefficient => "the heat transfer coefficient on",
            Target::ConvectionTemperature => "the temperature of the fluid at",
            Target::AirInletTemperature => "the temperature of the air entering",
            Target::HeatFlux => "the heat flux out of",
            Target::FanSpeedRatio => "the speed ratio of fan bank",
            Target::NaturalConvectionAmbient => "the temperature of the still air at",
            Target::RadiationReservoirTemperature => "the temperature seen by",
            Target::FixedTemperature => "the held temperature of",
            Target::InitialTemperature => "the starting temperature,",
            Target::InitialSpecificEnthalpy => "the starting enthalpy of",
            Target::ThermalCapacityScale => "the scale of the heat capacity,",
            Target::EnthalpyReferenceDensity => "the density of",
            Target::ContactPressure => "the contact pressure in",
            Target::ContactThickness => "the thickness of the layer in",
            Target::ContactGap => "the gap in",
            Target::ContactTorque => "the bolt torque in",
        },
    };
    format!("{what} {}", input.entity)
}

/// A value with the digits that a 1 % limit can carry.
fn show(value: f64, unit: &str) -> String {
    let digits = if value == 0.0 {
        0
    } else {
        (3 - value.abs().log10().floor() as i32).clamp(0, 9) as usize
    };
    let digits = if unit == "K" { 2 } else { digits };
    let number = if value != 0.0 && !(1.0e-4..1.0e7).contains(&value.abs()) {
        format!("{value:.3e}")
    } else {
        let fixed = format!("{value:.digits$}");
        if fixed.contains('.') {
            fixed
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        } else {
            fixed
        }
    };
    if unit == "1" || unit.is_empty() {
        number
    } else {
        format!("{number} {unit}")
    }
}

impl Advice {
    #[allow(clippy::type_complexity)] // One row of the list, taken apart where it is printed.
    fn limits(
        &self,
    ) -> impl Iterator<Item = (&Traced, f64, &Point, &Point, Option<&(f64, String)>)> {
        self.traced.iter().filter_map(|t| match &t.found {
            Some(Found::Limit {
                limit,
                same,
                other,
                open,
            }) => Some((t, *limit, same, other, open.as_ref())),
            _ => None,
        })
    }

    fn text(&self) -> String {
        let mut out = String::new();
        let yes = self.base.yes();
        let _ = writeln!(
            out,
            "\nWhat would change the answer ({} solves, {:.0} s). The answer now is {}.",
            self.solves, self.seconds, self.base.word
        );
        if !self.base.unmeasured.is_empty() {
            let _ = writeln!(
                out,
                "Nobody measured {}, so this run has not decided. The limits below count the measured uncertainties only.",
                self.base.unmeasured.join(", ")
            );
        }
        for (rank, (t, limit, same, other, open)) in self.limits().enumerate() {
            if yes && rank == 3 {
                let _ = writeln!(
                    out,
                    "  {} more inputs have a limit further away; --json lists them.",
                    self.limits().count() - 3
                );
                break;
            }
            let unit = t.input.unit();
            let side = if t.toward > 0.0 { "up to" } else { "down to" };
            if let Some((distance, why)) = open {
                let _ = writeln!(
                    out,
                    "  {} ({}) is {}: the answer changes somewhere between {} ({}) and {} ({}), on a straight line at {}. No answer at {}: {why}.",
                    capital(&plain(&t.input)),
                    t.input.name(),
                    show(t.input.value, unit),
                    show(t.value(same.distance), unit),
                    same.solved.word,
                    show(t.value(other.distance), unit),
                    other.solved.word,
                    show(t.value(limit), unit),
                    show(t.value(*distance), unit),
                );
                continue;
            }
            let _ = writeln!(
                out,
                "  {} ({}) is {}: {}. Solved: {} at {}, {} at {}.",
                capital(&plain(&t.input)),
                t.input.name(),
                show(t.input.value, unit),
                if yes {
                    format!("yes {side} {}", show(t.value(limit), unit))
                } else {
                    format!("yes from {}", show(t.value(limit), unit))
                },
                same.solved.word,
                show(t.value(same.distance), unit),
                other.solved.word,
                show(t.value(other.distance), unit),
            );
        }
        for t in &self.traced {
            let unit = t.input.unit();
            match &t.found {
                None => {
                    let _ = writeln!(
                        out,
                        "  {} ({}) has no effect from {} to {}.",
                        capital(&plain(&t.input)),
                        t.input.name(),
                        show(t.tested.0, unit),
                        show(t.tested.1, unit)
                    );
                }
                Some(Found::Holds { last, refused }) => {
                    let _ = write!(
                        out,
                        "  {} ({}): still {} at {}, room {:.2} K",
                        capital(&plain(&t.input)),
                        t.input.name(),
                        last.solved.word,
                        show(t.value(last.distance), unit),
                        last.solved.room()
                    );
                    if let Some(name) = &t.breaks {
                        let _ = write!(out, "; far enough to help, it makes {name} fail");
                    }
                    match refused {
                        Some((distance, why)) => {
                            let _ = writeln!(
                                out,
                                ". No answer at {}: {why}",
                                show(t.value(*distance), unit)
                            );
                        }
                        None => out.push_str(".\n"),
                    }
                }
                Some(Found::Limit { .. }) => {}
            }
        }
        for input in &self.skipped {
            let _ = writeln!(
                out,
                "  {} ({}) is zero. Give a range to try it: --free {}=<low>..<high>.",
                capital(&plain(input)),
                input.name(),
                input.name()
            );
        }
        if !yes && self.limits().next().is_none() {
            match (&self.pair, &self.closest_pair) {
                (Some(pair), _) => {
                    let part = |(index, value): (usize, f64)| {
                        let input = &self.traced[index].input;
                        format!(
                            "{} ({}) {}",
                            plain(input),
                            input.name(),
                            show(value, input.unit())
                        )
                    };
                    let _ = writeln!(
                        out,
                        "No single change gives a yes. Two together do: {} and {}.",
                        part(pair.inputs[0]),
                        part(pair.inputs[1])
                    );
                }
                (None, Some((_, room))) => {
                    let _ = writeln!(
                        out,
                        "No change of one or two of these inputs gives a yes. The best pair is still {:.2} K short.",
                        -room
                    );
                }
                (None, None) => {
                    let _ = writeln!(out, "No change of these inputs gives a yes.");
                }
            }
        }
        out.push_str(
            "Each input moves alone from its declared value. For several that vary together: `frankensim study <uncertainty-study.fsim> <ledger.db>`.\n",
        );
        out
    }

    fn json(&self, run: &str) -> String {
        let point = |out: &mut String, value: String, solved: &Solved| {
            let _ = write!(
                out,
                "{{{value},\"answer\":\"{}\",\"room\":{},\"run\":\"{}\"}}",
                solved.word,
                number(solved.room()),
                solved.run
            );
        };
        let mut out = String::from("{\"run\":");
        push_json_string(&mut out, run);
        let _ = write!(
            out,
            ",\"answer\":\"{}\",\"room\":{},\"unmeasured_terms\":[",
            self.base.word,
            number(self.base.room())
        );
        strings(&mut out, self.base.unmeasured.iter().map(String::as_str));
        out.push_str("],\"inputs\":[");
        for (index, t) in self.traced.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            input_fields(&mut out, &t.input);
            let _ = write!(
                out,
                ",\"room_per_unit\":{},\"predicted_limit\":{},\"solves\":{}",
                number(t.slope),
                t.predicted.map_or("null".to_string(), number),
                t.solves
            );
            let at = |distance: f64| format!("\"value\":{}", number(t.value(distance)));
            match &t.found {
                None => {
                    let _ = write!(
                        out,
                        ",\"finding\":\"no-effect\",\"tested\":[{},{}]",
                        number(t.tested.0),
                        number(t.tested.1)
                    );
                }
                Some(Found::Limit {
                    limit,
                    same,
                    other,
                    open,
                }) => {
                    let (finding, name) = match open {
                        None => ("limit", "limit"),
                        Some(_) => ("between", "straight_line_estimate"),
                    };
                    let _ = write!(
                        out,
                        ",\"finding\":\"{finding}\",\"{name}\":{},\"share\":{},\"same\":",
                        number(t.value(*limit)),
                        number(t.share(*limit, self.limit_k))
                    );
                    point(&mut out, at(same.distance), &same.solved);
                    out.push_str(",\"changed\":");
                    point(&mut out, at(other.distance), &other.solved);
                    if let Some((distance, why)) = open {
                        let _ = write!(out, ",\"refused\":{{{},\"why\":", at(*distance));
                        push_json_string(&mut out, why);
                        out.push('}');
                    }
                }
                Some(Found::Holds { last, refused }) => {
                    out.push_str(",\"finding\":\"holds\",\"last\":");
                    point(&mut out, at(last.distance), &last.solved);
                    if let Some((distance, why)) = refused {
                        let _ = write!(out, ",\"refused\":{{{},\"why\":", at(*distance));
                        push_json_string(&mut out, why);
                        out.push('}');
                    }
                    if let Some(name) = &t.breaks {
                        out.push_str(",\"breaks\":");
                        push_json_string(&mut out, name);
                    }
                }
            }
            out.push('}');
        }
        out.push_str("],\"zero_inputs\":[");
        let zero: Vec<String> = self.skipped.iter().map(DeclaredInput::name).collect();
        strings(&mut out, zero.iter().map(String::as_str));
        out.push_str("],\"pair\":");
        match (&self.pair, &self.closest_pair) {
            (Some(pair), _) => {
                out.push_str("{\"finding\":\"limit\",\"inputs\":[");
                for (index, (input, value)) in pair.inputs.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    input_fields(&mut out, &self.traced[*input].input);
                    let _ = write!(out, ",\"limit\":{}}}", number(*value));
                }
                let share = |p: &Point| format!("\"share_of_range\":{}", number(p.distance));
                out.push_str("],\"same\":");
                point(&mut out, share(&pair.same), &pair.same.solved);
                out.push_str(",\"changed\":");
                point(&mut out, share(&pair.other), &pair.other.solved);
                let _ = write!(out, ",\"solves\":{}}}", pair.solves);
            }
            (None, Some((inputs, room))) => {
                out.push_str("{\"finding\":\"holds\",\"inputs\":[");
                for (index, input) in inputs.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    input_fields(&mut out, &self.traced[*input].input);
                    out.push('}');
                }
                let _ = write!(out, "],\"room\":{}}}", number(*room));
            }
            (None, None) => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"solves\":{},\"seconds\":{:.3},\"moved\":\"one input at a time from its declared value\",\"joint_variation\":\"frankensim study <uncertainty-study.fsim> <ledger.db>\"}}",
            self.solves, self.seconds
        );
        out
    }
}

/// The opening brace and the fields that name an input.
fn input_fields(out: &mut String, input: &DeclaredInput) {
    out.push_str("{\"input\":");
    push_json_string(out, &input.name());
    out.push_str(",\"unit\":");
    push_json_string(out, input.unit());
    let _ = write!(out, ",\"declared\":{}", number(input.value));
}

fn strings<'a>(out: &mut String, values: impl Iterator<Item = &'a str>) {
    for (index, value) in values.enumerate() {
        if index > 0 {
            out.push(',');
        }
        push_json_string(out, value);
    }
}

fn number(value: f64) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".to_string()
    }
}

fn capital(text: &str) -> String {
    let mut letters = text.chars();
    letters.next().map_or_else(String::new, |first| {
        first.to_uppercase().collect::<String>() + letters.as_str()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(value: f64) -> DeclaredInput {
        DeclaredInput {
            field: InputField::Study(Target::Power),
            entity: "block".to_string(),
            value,
            lowest: 0.0,
            highest: f64::INFINITY,
        }
    }

    fn solved(rooms: &[f64]) -> Solved {
        let low = rooms.iter().copied().fold(f64::INFINITY, f64::min);
        Solved {
            run: format!("{low}"),
            rooms: rooms
                .iter()
                .enumerate()
                .map(|(index, room)| (format!("requirement-{index}"), *room))
                .collect(),
            unmeasured: Vec::new(),
            word: if low >= 0.0 { "yes" } else { "no" },
        }
    }

    fn traced(now: f64, room: impl Fn(f64) -> Result<Vec<f64>, String>) -> Traced {
        let input = input(now);
        let base = solved(&room(now).unwrap());
        let range = reach(&input, None).unwrap();
        trace(&input, range, &base, &mut |value| {
            room(value).map(|rooms| solved(&rooms))
        })
    }

    /// The limit, after checking what every reported limit promises: two solves with different answers, each within
    /// 1 % of the distance.
    fn limit_of(t: &Traced) -> f64 {
        let Some(Found::Limit {
            limit,
            same,
            other,
            open: None,
        }) = &t.found
        else {
            panic!("no limit: {t:?}");
        };
        assert_ne!(same.solved.yes(), other.solved.yes(), "{t:?}");
        assert!(same.distance >= 0.99 * limit * (1.0 - 1e-12), "{t:?}");
        assert!(other.distance <= 1.01 * limit * (1.0 + 1e-12), "{t:?}");
        t.value(*limit)
    }

    #[test]
    fn a_straight_line_takes_three_solves() {
        // 40 K of room, 5 K per watt, 3 W now: yes up to 8 W.
        let t = traced(3.0, |p| Ok(vec![40.0 - 5.0 * p]));
        assert!((limit_of(&t) - 8.0).abs() < 1e-9, "{t:?}");
        assert_eq!(t.solves, 3);
        assert!((t.slope + 5.0).abs() < 1e-9 && (t.predicted.unwrap() - 8.0).abs() < 1e-9);
        // The other way: no at 12 W, yes from 8 W down.
        let t = traced(12.0, |p| Ok(vec![40.0 - 5.0 * p]));
        assert!((limit_of(&t) - 8.0).abs() < 1e-9 && t.toward < 0.0, "{t:?}");
    }

    #[test]
    fn a_curved_response_is_followed_to_its_limit() {
        for (now, room, limit) in [
            // A coefficient that has to rise: 100/h K of temperature rise against 4 K allowed.
            (
                5.0,
                Box::new(|h: f64| 4.0 - 100.0 / h) as Box<dyn Fn(f64) -> f64>,
                25.0,
            ),
            // A fourth power, met from below.
            (
                1.0,
                Box::new(|x: f64| 81.0 - x.powi(4)) as Box<dyn Fn(f64) -> f64>,
                3.0,
            ),
            // Hardly any slope at first.
            (
                1.0,
                Box::new(|x: f64| 1.0 - (0.2 * x).powi(9)) as Box<dyn Fn(f64) -> f64>,
                5.0,
            ),
        ] {
            let t = traced(now, |x| Ok(vec![room(x)]));
            assert!((limit_of(&t) / limit - 1.0).abs() < 0.01, "{limit}: {t:?}");
            assert!(t.solves <= 2 + MAX_SOLVES, "{t:?}");
        }
    }

    /// A solve that runs out of its budget once is made up for. When it does so again, the limit stays open between
    /// two solves far apart, and is not drawn to the nearer one.
    #[test]
    fn a_solve_without_an_answer_makes_no_false_limit() {
        let line = |p: f64| Ok(vec![40.0 - 5.0 * p]);
        let failed = std::cell::Cell::new(false);
        let once = traced(3.0, |p| {
            if (7.0..8.0).contains(&p) && !failed.replace(true) {
                Err("out of time".to_string())
            } else {
                line(p)
            }
        });
        assert!(
            failed.get() && (limit_of(&once) - 8.0).abs() < 1e-9,
            "{once:?}"
        );
        let always = traced(3.0, |p| {
            if (7.0..8.0).contains(&p) {
                Err("out of time".to_string())
            } else {
                line(p)
            }
        });
        let Some(Found::Limit {
            limit,
            same,
            other,
            open: Some((at, why)),
        }) = &always.found
        else {
            panic!("{always:?}");
        };
        assert!((always.value(*limit) - 8.0).abs() < 1e-9, "{always:?}");
        assert!(always.value(same.distance) < 7.0 && always.value(other.distance) > 8.0);
        assert!((7.0..8.0).contains(&always.value(*at)) && why == "out of time");
    }

    #[test]
    fn a_limit_closer_than_the_first_step_is_found() {
        let t = traced(3.0, |p| Ok(vec![15.03 - 5.0 * p]));
        assert!((limit_of(&t) - 3.006).abs() < 1e-3, "{t:?}");
    }

    #[test]
    fn no_effect_no_limit_and_no_model_are_told_apart() {
        let t = traced(3.0, |_| Ok(vec![7.0]));
        assert_eq!(t.found, None);
        // Room is left at ten times the value.
        let t = traced(3.0, |p| Ok(vec![1000.0 - 5.0 * p]));
        assert!(
            matches!(&t.found, Some(Found::Holds { last, refused: None }) if last.distance == 27.0),
            "{t:?}"
        );
        // The solver has no answer above 6 W, and the limit would be 8 W.
        let t = traced(3.0, |p| {
            if p > 6.0 {
                Err("outside the card".to_string())
            } else {
                Ok(vec![40.0 - 5.0 * p])
            }
        });
        let Some(Found::Holds { last, refused }) = &t.found else {
            panic!("{t:?}");
        };
        let (at, why) = refused.as_ref().unwrap();
        assert!(t.value(last.distance) <= 6.0 && t.value(*at) > 6.0);
        assert!(t.value(last.distance) > 5.7 && t.value(*at) < 6.3, "{t:?}");
        assert_eq!(why, "outside the card");
    }

    #[test]
    fn a_change_that_breaks_another_requirement_is_named() {
        // Less power would meet the first requirement and starve the second.
        let t = traced(10.0, |p| Ok(vec![5.0 - p, p - 6.0]));
        assert!(matches!(t.found, Some(Found::Holds { .. })), "{t:?}");
        assert_eq!(t.breaks.as_deref(), Some("requirement-1"));
    }

    #[test]
    fn two_inputs_together_reach_what_neither_does() {
        // Each alone gains at most 9; 12 are missing.
        let room = |x: f64, y: f64| vec![-12.0 + (10.0 - x) + (10.0 - y)];
        let base = solved(&room(10.0, 10.0));
        let names = ["a", "b"];
        let inputs = names.map(|entity| DeclaredInput {
            entity: entity.to_string(),
            ..input(10.0)
        });
        let value = |moved: &[(&DeclaredInput, f64)], name: &str| {
            moved
                .iter()
                .find(|(input, _)| input.entity == name)
                .map_or(10.0, |(_, value)| *value)
        };
        let mut solve = |moved: &[(&DeclaredInput, f64)]| {
            Ok(solved(&room(value(moved, "a"), value(moved, "b"))))
        };
        let traced: Vec<Traced> = inputs
            .iter()
            .map(|input| {
                trace(input, reach(input, None).unwrap(), &base, &mut |x| {
                    solve(&[(input, x)])
                })
            })
            .collect();
        assert!(
            traced
                .iter()
                .all(|t| matches!(t.found, Some(Found::Holds { .. })))
        );
        let (pair, _) = best_pair(&traced, &base, 350.0, &mut solve);
        let pair = pair.expect("a pair");
        // Both go the same share of their way: 6 each.
        for (_, value) in pair.inputs {
            assert!((value - 4.0).abs() < 0.1, "{pair:?}");
        }
        assert!(!pair.same.solved.yes() && pair.other.solved.yes());
        // With 20 missing nothing helps, and the shortfall is told.
        let base = solved(&[-20.0]);
        let mut solve = |moved: &[(&DeclaredInput, f64)]| {
            Ok(solved(&[-20.0
                + (10.0 - value(moved, "a"))
                + (10.0 - value(moved, "b"))]))
        };
        let traced: Vec<Traced> = inputs
            .iter()
            .map(|input| {
                trace(input, reach(input, None).unwrap(), &base, &mut |x| {
                    solve(&[(input, x)])
                })
            })
            .collect();
        let (pair, closest) = best_pair(&traced, &base, 350.0, &mut solve);
        assert!(pair.is_none());
        assert!((closest.unwrap().1 + 2.0).abs() < 1e-9);
    }

    #[test]
    fn the_options_leave_the_other_arguments_alone() {
        let args = |text: &str| -> Vec<String> { text.split(' ').map(str::to_string).collect() };
        let (rest, options) = take_options(
            "run",
            &args("--materials a.pack --what-would-change --free power:metal=1.5..4 --free fan-speed-ratio:bank"),
        )
        .unwrap();
        assert_eq!(rest, args("--materials a.pack"));
        assert_eq!(
            options.unwrap().free,
            [
                ("power:metal".to_string(), Some((1.5, 4.0))),
                ("fan-speed-ratio:bank".to_string(), None)
            ]
        );
        assert_eq!(take_options("run", &args("--within 5s")).unwrap().1, None);
        for wrong in [
            "--free power:metal",
            "--what-would-change --free",
            "--what-would-change --free power:metal=4..1",
            "--what-would-change --free power:metal=4",
        ] {
            assert!(take_options("run", &args(wrong)).is_err(), "{wrong}");
        }
    }

    #[test]
    fn the_answer_counts_measured_uncertainties_and_names_the_others() {
        let report = |outcome: &str, missing: &str| {
            JsonValue::parse(&format!(
                r#"{{"requirements":[{{"qoi":"t","required_margin":5.0,"nominal_margin":30.0,"outcome":"{outcome}","unmeasured_terms":[{missing}]}}],
                "budget_terms":[{{"qoi":"t","kind":"a","state":"interval","value":20.0}},{{"qoi":"t","kind":"b","state":"no-data","value":null}},{{"qoi":"other","kind":"a","state":"interval","value":99.0}}]}}"#
            ))
            .unwrap()
        };
        let open = Solved::read("r", &report("indeterminate", "\"b\"")).unwrap();
        assert_eq!((open.room(), open.word), (5.0, "yes"));
        assert_eq!(open.unmeasured, ["b"]);
        // With every term measured the word is the one of the report, whatever the sum here says.
        let decided = Solved::read("r", &report("violated", "")).unwrap();
        assert_eq!(decided.word, "no");
        assert_eq!(Solved::read("r", &JsonValue::parse("{}").unwrap()), None);
    }
}
