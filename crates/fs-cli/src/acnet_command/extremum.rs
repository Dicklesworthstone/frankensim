//! `frankensim extremum`: the least favourable admissible state of one quantity
//! of an `acnet` network (FE B-W1-EXTREMA-02, plan §6.21).
//!
//! Every point the search asks for is an `acnet` request: the stated network
//! with the point's values written into its elements. The reduced case in the
//! report is that request, so `frankensim acnet` replays it. The search is
//! `fs-extremum`'s; this module reads the domain and calls the solver.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read as _;

use fs_acnet::{ElementCurrents, ElementKind, NetworkReport, NetworkSpec};
use fs_extremum::{
    Dimension, Domain, Extremum, ExtremumError, Method, MethodLabel, Observation, Place, Plan,
    Sample, Sense, search,
};

use super::{
    Failure, J, MAX_INPUT_BYTES, arguments, bad, coupled, field, in_cx, line, num, object,
    parse_root, quote, refused, regulator, shaft, solve_failure, string,
};
use crate::{CommandOutput, exit};

const REQUEST_SCHEMA: &str = "frankensim.extremum.request.v0";
const REPORT_SCHEMA: &str = "frankensim.extremum.report.v0";
const DIAGNOSTIC_SCHEMA: &str = "frankensim.extremum.diagnostic.v0";
const NO_CLAIM: &str = "The worst of the evaluated points of the stated domain. Only a finite set with every member evaluated has no worse member; a search or a set of corners shows nothing about the points between them, and a refused point has no value. Every point is a phasor solve of the stated network, not evidence that the network or the domain matches an installation.";

const HELP: &str = "frankensim extremum <request.json> [--materials <card.fsmcdpk>]...\n\nSearches a domain of admissible states for the least favourable value of one quantity of an\nacnet network (fs-extremum, fs-acnet). Nothing is defaulted.\nRequest fields: schema (\"frankensim.extremum.request.v0\"), network, dimensions, modes, quantity,\nobjective, limit?, method, max_evaluations.\nnetwork: an acnet request with schema, frequency_hz, convention, reference, nodes, elements and,\n  if it needs them, tolerances, nonlinear, regulation, shaft_loads.\ndimensions [{id, unit, lo, hi, nominal, sets}]: uncertain inputs, independent of each other. sets\n  names the values that follow one input, so that correlated values move together:\n  {element, field, factor, offset}: the number at field of the element is offset + factor x;\n  {element, field, x_over_r_at_magnitude}: the [re, im] there has this magnitude and X/R = x.\n  field is a path in the element, for example [\"z\", 0].\nmodes [{id, set [{element, field, value}]}]: the admissible discrete states, such as switch\n  positions; the first is the nominal one. Each is searched on its own.\nquantity: {kind: voltage, between: [node, node]} (V), {kind: current, element, terminal} (A) or\n  {kind: active_power, element} (W absorbed); magnitudes are RMS.\nobjective: maximize | minimize. limit: the value beyond which a state counts as a counterexample.\nmethod: {kind: exhaustive} (no dimension has a range), {kind: corners}, {kind: direct} or\n  {kind: differential_evolution, seed}. The last two evaluate the corners, search inside the box,\n  and close in on both sides of each boundary between solver states (tap positions, active\n  current limits).\nmax_evaluations: 1 to 100000, before the reduction.\nThe report has extremum_method and result_kind (observed_extremum, or exact_discrete_extremum for\na finite set with every member evaluated), worst, binding, minimal_case (each input back at\nnominal unless the finding needs it, with the acnet request that replays it), state_boundaries,\ncoverage and replay. Exit 0 whether or not a state is beyond the limit.\nExit codes: 0 ok, 2 usage, 3 input, 4 refused, 130 cancelled.\n";

/// The blocks of an `acnet` request whose result is one steady state.
const NETWORK_FIELDS: [&str; 10] = [
    "schema",
    "frequency_hz",
    "convention",
    "reference",
    "nodes",
    "elements",
    "tolerances",
    "nonlinear",
    "regulation",
    "shaft_loads",
];

/// Element fields whose first component is a resistance.
const IMPEDANCES: [&str; 5] = ["z", "z_ohm", "stator_ohm", "magnetizing_ohm", "rotor_ohm"];

/// One step into an element.
#[derive(Clone, PartialEq)]
enum Step {
    Key(String),
    Index(usize),
}

/// A value inside one element of the network.
#[derive(Clone, PartialEq)]
struct Spot {
    element: usize,
    steps: Vec<Step>,
}

impl Spot {
    /// Whether one of the two holds the other.
    fn overlaps(&self, other: &Self) -> bool {
        self.element == other.element && self.steps.iter().zip(&other.steps).all(|(a, b)| a == b)
    }

    fn of<'a>(&self, network: &'a mut J) -> Option<&'a mut J> {
        let mut at = child(network, &Step::Key("elements".into()))?;
        at = child(at, &Step::Index(self.element))?;
        for step in &self.steps {
            at = child(at, step)?;
        }
        Some(at)
    }
}

fn child<'a>(value: &'a mut J, step: &Step) -> Option<&'a mut J> {
    match (value, step) {
        (J::Object(fields), Step::Key(k)) => {
            fields.iter_mut().find(|(key, _)| key == k).map(|(_, v)| v)
        }
        (J::Array(items), Step::Index(i)) => items.get_mut(*i),
        _ => None,
    }
}

/// What a dimension's value `x` writes at a spot.
enum Rule {
    /// `offset + factor x`.
    Linear { factor: f64, offset: f64 },
    /// The impedance of this magnitude whose X/R is `x`.
    XOverR { magnitude: f64 },
}

impl Rule {
    fn at(&self, x: f64) -> J {
        match *self {
            Self::Linear { factor, offset } => number(offset + factor * x),
            Self::XOverR { magnitude } => {
                let r = magnitude / 1.0_f64.hypot(x);
                J::Array(vec![number(r), number(x * r)])
            }
        }
    }
}

fn number(value: f64) -> J {
    let value = if value == 0.0 { 0.0 } else { value };
    J::Number {
        value,
        raw: format!("{value:?}"),
    }
}

/// `value` as JSON text; every number keeps the spelling it was read with.
fn text(value: &J) -> String {
    match value {
        J::Null => "null".into(),
        J::Bool(b) => b.to_string(),
        J::Number { raw, .. } => raw.clone(),
        J::Str(s) => quote(s),
        J::Array(items) => {
            let items: Vec<_> = items.iter().map(text).collect();
            format!("[{}]", items.join(","))
        }
        J::Object(fields) => {
            let fields: Vec<_> = fields
                .iter()
                .map(|(k, v)| format!("{}:{}", quote(k), text(v)))
                .collect();
            format!("{{{}}}", fields.join(","))
        }
    }
}

enum Quantity {
    Voltage([String; 2]),
    Current { element: String, terminal: usize },
    ActivePower { element: String },
}

struct Request {
    network: J,
    domain: Domain,
    /// What each dimension writes, in the domain's order.
    rules: Vec<Vec<(Spot, Rule)>>,
    /// What each mode writes.
    sets: Vec<Vec<(Spot, J)>>,
    quantity: Quantity,
    plan: Plan,
}

fn finite(value: &J, key: &str, path: &str) -> Result<f64, Failure> {
    field(value, key, path)?
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| bad(format!("{path}.{key} must be a finite number")))
}

fn items<'a>(value: &'a J, key: &str, path: &str) -> Result<&'a [J], Failure> {
    field(value, key, path)?
        .as_array()
        .ok_or_else(|| bad(format!("{path}.{key} must be an array")))
}

fn whole(value: &J, key: &str, path: &str) -> Result<u64, Failure> {
    field(value, key, path)?
        .number_raw()
        .and_then(|raw| raw.parse().ok())
        .ok_or_else(|| bad(format!("{path}.{key} must be a nonnegative integer")))
}

/// The spot an entry names by `element` and `field`; it must hold a value.
fn spot(entry: &J, network: &mut J, path: &str) -> Result<Spot, Failure> {
    let id = string(entry, "element", path)?;
    let element = items(network, "elements", "request.network")?
        .iter()
        .position(|e| e.str_field("id") == Some(&id))
        .ok_or_else(|| bad(format!("{path}: the network has no element {id:?}")))?;
    let steps = items(entry, "field", path)?
        .iter()
        .map(|step| match step {
            J::Str(key) => Ok(Step::Key(key.clone())),
            J::Number { raw, .. } => raw
                .parse()
                .map(Step::Index)
                .map_err(|_| bad(format!("{path}.field: {raw} is not an index"))),
            _ => Err(bad(format!("{path}.field has names and indices only"))),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if steps.is_empty()
        || steps[0] == Step::Key("id".into())
        || steps[0] == Step::Key("kind".into())
    {
        return Err(bad(format!(
            "{path}.field must name a value of the element, not the element, its id or its kind"
        )));
    }
    let spot = Spot { element, steps };
    if spot.of(network).is_none() {
        return Err(bad(format!(
            "{path}.field: element {id:?} has no such value"
        )));
    }
    Ok(spot)
}

fn rule(entry: &J, network: &mut J, ends: [f64; 2], path: &str) -> Result<(Spot, Rule), Failure> {
    let spot = spot(entry, network, path)?;
    let held = spot.of(network).cloned();
    if entry.get("x_over_r_at_magnitude").is_some() {
        object(entry, &["element", "field", "x_over_r_at_magnitude"], path)?;
        let magnitude = finite(entry, "x_over_r_at_magnitude", path)?;
        let pair = held.is_some_and(|v| v.as_array().is_some_and(|a| a.len() == 2));
        if !(pair && magnitude > 0.0 && ends[0] >= 0.0) {
            return Err(bad(format!(
                "{path}: X/R needs a [re, im] value, a positive magnitude and lo >= 0"
            )));
        }
        return Ok((spot, Rule::XOverR { magnitude }));
    }
    object(entry, &["element", "field", "factor", "offset"], path)?;
    let (factor, offset) = (
        finite(entry, "factor", path)?,
        finite(entry, "offset", path)?,
    );
    if held.and_then(|v| v.as_f64()).is_none() {
        return Err(bad(format!("{path}.field must name a number")));
    }
    let resistance = matches!(&spot.steps[0], Step::Key(k) if IMPEDANCES.contains(&k.as_str()))
        && spot.steps.last() == Some(&Step::Index(0));
    // A linear rule takes its least value at an end.
    if resistance && ends.iter().any(|x| offset + factor * x < 0.0) {
        return Err(bad(format!(
            "{path}: the domain holds a negative resistance; every admissible network is passive"
        )));
    }
    Ok((spot, Rule::Linear { factor, offset }))
}

fn parse_quantity(root: &J) -> Result<Quantity, Failure> {
    let q = field(root, "quantity", "request")?;
    let path = "request.quantity";
    match string(q, "kind", path)?.as_str() {
        "voltage" => {
            object(q, &["kind", "between"], path)?;
            match items(q, "between", path)? {
                [J::Str(a), J::Str(b)] => Ok(Quantity::Voltage([a.clone(), b.clone()])),
                _ => Err(bad(format!("{path}.between must be two node names"))),
            }
        }
        "current" => {
            object(q, &["kind", "element", "terminal"], path)?;
            Ok(Quantity::Current {
                element: string(q, "element", path)?,
                terminal: whole(q, "terminal", path)? as usize,
            })
        }
        "active_power" => {
            object(q, &["kind", "element"], path)?;
            Ok(Quantity::ActivePower {
                element: string(q, "element", path)?,
            })
        }
        other => Err(bad(format!(
            "{path}.kind {other:?} is not voltage, current or active_power"
        ))),
    }
}

fn parse_plan(root: &J) -> Result<Plan, Failure> {
    let sense = match string(root, "objective", "request")?.as_str() {
        "maximize" => Sense::Largest,
        "minimize" => Sense::Smallest,
        other => {
            return Err(bad(format!(
                "request.objective {other:?} is not maximize or minimize"
            )));
        }
    };
    let m = field(root, "method", "request")?;
    let kind = string(m, "kind", "request.method")?;
    let method = if kind == "differential_evolution" {
        object(m, &["kind", "seed"], "request.method")?;
        Method::DifferentialEvolution {
            seed: whole(m, "seed", "request.method")?,
        }
    } else {
        object(m, &["kind"], "request.method")?;
        match kind.as_str() {
            "exhaustive" => Method::Exhaustive,
            "corners" => Method::Corners,
            "direct" => Method::Direct,
            other => {
                return Err(bad(format!(
                    "request.method.kind {other:?} is not exhaustive, corners, direct or differential_evolution"
                )));
            }
        }
    };
    let limit = root
        .get("limit")
        .map(|_| finite(root, "limit", "request"))
        .transpose()?;
    Ok(Plan {
        sense,
        method,
        max_evaluations: whole(root, "max_evaluations", "request")? as usize,
        limit,
    })
}

fn parse(input: &str) -> Result<Request, Failure> {
    let root = J::parse(input).map_err(|e| bad(e.to_string()))?;
    object(
        &root,
        &[
            "schema",
            "network",
            "dimensions",
            "modes",
            "quantity",
            "objective",
            "limit",
            "method",
            "max_evaluations",
        ],
        "request",
    )?;
    let schema = string(&root, "schema", "request")?;
    if schema != REQUEST_SCHEMA {
        return Err(bad(format!(
            "request.schema {schema:?} is not {REQUEST_SCHEMA:?}"
        )));
    }
    let mut network = field(&root, "network", "request")?.clone();
    object(&network, &NETWORK_FIELDS, "request.network")?;

    let mut taken: Vec<Spot> = Vec::new();
    let mut dimensions = Vec::new();
    let mut rules = Vec::new();
    for (i, d) in items(&root, "dimensions", "request")?.iter().enumerate() {
        let path = format!("request.dimensions[{i}]");
        object(d, &["id", "unit", "lo", "hi", "nominal", "sets"], &path)?;
        string(d, "unit", &path)?;
        let (lo, hi) = (finite(d, "lo", &path)?, finite(d, "hi", &path)?);
        let mut written = Vec::new();
        for (j, entry) in items(d, "sets", &path)?.iter().enumerate() {
            let path = format!("{path}.sets[{j}]");
            let (spot, rule) = rule(entry, &mut network, [lo, hi], &path)?;
            if taken.iter().any(|t| t.overlaps(&spot)) {
                return Err(bad(format!(
                    "{path}: another entry already sets this value"
                )));
            }
            taken.push(spot.clone());
            written.push((spot, rule));
        }
        if written.is_empty() {
            return Err(bad(format!("{path}.sets names nothing that follows it")));
        }
        dimensions.push(Dimension {
            id: string(d, "id", &path)?,
            lo,
            hi,
            nominal: finite(d, "nominal", &path)?,
        });
        rules.push(written);
    }

    let mut modes = Vec::new();
    let mut sets = Vec::new();
    for (i, m) in items(&root, "modes", "request")?.iter().enumerate() {
        let path = format!("request.modes[{i}]");
        object(m, &["id", "set"], &path)?;
        let mut written: Vec<(Spot, J)> = Vec::new();
        for (j, entry) in items(m, "set", &path)?.iter().enumerate() {
            let path = format!("{path}.set[{j}]");
            object(entry, &["element", "field", "value"], &path)?;
            let spot = spot(entry, &mut network, &path)?;
            let mut others = taken.iter().chain(written.iter().map(|(s, _)| s));
            if others.any(|t| t.overlaps(&spot)) {
                return Err(bad(format!(
                    "{path}: another entry already sets this value"
                )));
            }
            written.push((spot, field(entry, "value", &path)?.clone()));
        }
        modes.push(string(m, "id", &path)?);
        sets.push(written);
    }
    Ok(Request {
        network,
        domain: Domain { dimensions, modes },
        rules,
        sets,
        quantity: parse_quantity(&root)?,
        plan: parse_plan(&root)?,
    })
}

impl Request {
    /// The `acnet` request at a point of a mode.
    fn case(&self, mode: usize, point: &[f64]) -> Result<J, Failure> {
        let mut network = self.network.clone();
        let of_mode = self.sets[mode].iter().map(|(s, v)| (s, v.clone()));
        let of_point = self
            .rules
            .iter()
            .zip(point)
            .flat_map(|(rules, &x)| rules.iter().map(move |(s, r)| (s, r.at(x))));
        for (spot, value) in of_mode.chain(of_point) {
            *spot
                .of(&mut network)
                .ok_or_else(|| bad("a mode removed a value that another entry sets"))? = value;
        }
        Ok(network)
    }

    /// The quantity in the steady state of `network`, and the solver state it
    /// belongs to.
    fn observe(&self, network: &J, cards: &line::Cards) -> Result<Observation, Failure> {
        let (mut spec, _, _, _, controls, _, _, _, _, regulation, shaft_loads, _) =
            parse_root(network, cards).map_err(|e| match e {
                coupled::Rejected::Failure(f) => f,
                coupled::Rejected::Built(e) => solve_failure(&e, None),
            })?;
        if let Some(regulation) = &regulation {
            spec = regulator::settle(&spec, regulation)
                .map_err(|r| r.failure)?
                .0;
        }
        if let Some(loads) = &shaft_loads {
            spec = shaft::settle(&spec, loads).map_err(|r| r.failure)?.0;
        }
        let report = in_cx(|cx| match &controls {
            Some(c) => fs_acnet::solve_nonlinear(&spec, c, cx).map(|r| r.network),
            None => fs_acnet::solve(&spec, cx),
        })
        .map_err(|e| solve_failure(&e, None))?;
        Ok(Observation {
            value: self.quantity.read(&spec, &report)?,
            state: solver_state(&spec, &report),
        })
    }
}

impl Quantity {
    fn read(&self, spec: &NetworkSpec, report: &NetworkReport) -> Result<f64, Failure> {
        let element = |id: &str| {
            report.elements.iter().find(|e| e.id == id).ok_or_else(|| {
                refused(
                    "extremum.no_such_element",
                    format!("the solved network has no element {id:?}"),
                )
            })
        };
        match self {
            Self::Voltage([a, b]) => {
                let island = |n: &str| {
                    let holds = |g: &fs_acnet::GaugeIsland| g.nodes.iter().any(|m| m == n);
                    report.gauge_islands.iter().position(holds)
                };
                let v = |n: &String| {
                    if *n == spec.reference {
                        return Ok(fs_math::c64::C64::ZERO);
                    }
                    let found = report.node_voltages.iter().find(|v| v.node == *n);
                    found.map(|v| v.voltage).ok_or_else(|| {
                        refused(
                            "extremum.no_such_node",
                            format!("the network has no node {n:?}"),
                        )
                    })
                };
                if island(a) != island(b) {
                    return Err(refused(
                        "extremum.no_common_reference",
                        format!("nothing in the network fixes the voltage between {a:?} and {b:?}"),
                    ));
                }
                Ok((v(a)? - v(b)?).abs())
            }
            Self::Current {
                element: id,
                terminal,
            } => match &element(id)?.currents {
                ElementCurrents::Computed(currents) => {
                    currents.get(*terminal).map(|i| i.abs()).ok_or_else(|| {
                        refused(
                            "extremum.no_such_terminal",
                            format!("element {id:?} has {} terminals", currents.len()),
                        )
                    })
                }
                ElementCurrents::Indeterminate(_) => Err(indeterminate(id)),
            },
            Self::ActivePower { element: id } => element(id)?
                .power_absorbed
                .map(|s| s.re)
                .ok_or_else(|| indeterminate(id)),
        }
    }

    const fn unit(&self) -> &'static str {
        match self {
            Self::Voltage(_) => "V",
            Self::Current { .. } => "A",
            Self::ActivePower { .. } => "W",
        }
    }

    fn json(&self) -> String {
        match self {
            Self::Voltage([a, b]) => format!(
                "{{\"kind\":\"voltage\",\"between\":[{},{}]}}",
                quote(a),
                quote(b)
            ),
            Self::Current { element, terminal } => format!(
                "{{\"kind\":\"current\",\"element\":{},\"terminal\":{terminal}}}",
                quote(element)
            ),
            Self::ActivePower { element } => format!(
                "{{\"kind\":\"active_power\",\"element\":{}}}",
                quote(element)
            ),
        }
    }
}

fn indeterminate(id: &str) -> Failure {
    refused(
        "extremum.indeterminate_current",
        format!("the network does not determine the current of element {id:?}"),
    )
}

/// The discrete state of a solved network: each regulator's tap, and whether
/// each current limit is active. Empty when it has neither.
fn solver_state(spec: &NetworkSpec, report: &NetworkReport) -> String {
    let mut parts = Vec::new();
    for e in &spec.elements {
        match &e.kind {
            ElementKind::StepRegulator(r) => parts.push(format!("{} tap {}", e.id, r.tap)),
            ElementKind::CurrentLimitedSource { i_limit_a, .. } => {
                let row = report.elements.iter().find(|r| r.id == e.id);
                let limited = matches!(
                    row.map(|r| &r.currents),
                    Some(ElementCurrents::Computed(i))
                        if i.first().is_some_and(|i| i.abs() >= i_limit_a * (1.0 - 1e-6))
                );
                let state = if limited {
                    "at its limit"
                } else {
                    "below its limit"
                };
                parts.push(format!("{} {state}", e.id));
            }
            _ => {}
        }
    }
    parts.sort();
    parts.join("; ")
}

/// `{value, mode, values, state, found_by}` without its braces.
fn sample_fields(request: &Request, s: &Sample, path: &str) -> Result<String, Failure> {
    let values = request
        .domain
        .dimensions
        .iter()
        .zip(&s.point)
        .map(|(d, &x)| Ok(format!("{}:{}", quote(&d.id), num(x, path)?)))
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(format!(
        "\"value\":{},\"mode\":{},\"values\":{{{}}},\"state\":{},\"found_by\":\"{}\"",
        num(s.value, path)?,
        quote(&request.domain.modes[s.mode]),
        values.join(","),
        quote(&s.state),
        s.found_by.name(),
    ))
}

fn names<'a>(ids: impl Iterator<Item = &'a str>) -> String {
    let ids: Vec<_> = ids.map(quote).collect();
    format!("[{}]", ids.join(","))
}

/// The label in the form FE's `ExtremumMethodLabel` reads.
fn method_json(found: &Extremum) -> String {
    match found.label() {
        MethodLabel::ExhaustiveEnumeration { members } => {
            format!("{{\"method\":\"exhaustive_enumeration\",\"total_corners\":{members}}}")
        }
        MethodLabel::BoundedSearch { budget, method } => format!(
            "{{\"method\":\"bounded_search\",\"budget\":{budget},\"solver_method\":\"{method}\"}}"
        ),
        MethodLabel::SampledStress { n, scheme } => format!(
            "{{\"method\":\"sampled_stress\",\"evaluated_corners\":{n},\"total_corners\":{},\"scheme\":\"{scheme}\"}}",
            found
                .coverage
                .corners_total
                .max(found.coverage.regions.len() as u64)
        ),
    }
}

/// What makes the worst point the worst: the ends it sits at, its mode and
/// solver state, and whether that state ends right beside it.
fn binding_json(request: &Request, found: &Extremum) -> String {
    let at = |place: Place| {
        let dimensions = &request.domain.dimensions;
        let there = dimensions.iter().zip(&found.worst.point);
        names(
            there
                .filter(move |(d, x)| d.place(**x) == place)
                .map(|(d, _)| d.id.as_str()),
        )
    };
    let edge = found
        .thresholds
        .iter()
        .flat_map(|t| [&t.inside, &t.outside])
        .any(|side| side.mode == found.worst.mode && side.point == found.worst.point);
    format!(
        "{{\"mode\":{},\"at_lower\":{},\"at_upper\":{},\"interior\":{},\"state\":{},\"at_state_boundary\":{edge}}}",
        quote(&request.domain.modes[found.worst.mode]),
        at(Place::Lower),
        at(Place::Upper),
        at(Place::Interior),
        quote(&found.worst.state),
    )
}

fn coverage_json(request: &Request, found: &Extremum) -> Result<String, Failure> {
    let c = &found.coverage;
    let refused: Vec<_> = c
        .refused
        .iter()
        .map(|(code, n)| format!("{}:{n}", quote(code)))
        .collect();
    let mut regions = Vec::new();
    for r in &c.regions {
        let worst = match r.worst {
            Some(v) => num(v, "coverage.regions.worst")?,
            None => "null".into(),
        };
        regions.push(format!(
            "{{\"mode\":{},\"evaluated\":{},\"worst\":{worst},\"states\":{},\"search_ended\":\"{}\"}}",
            quote(&request.domain.modes[r.mode]),
            r.evaluated,
            names(r.states.iter().map(String::as_str)),
            r.stop,
        ));
    }
    Ok(format!(
        "{{\"budget\":{},\"evaluations\":{},\"refused\":{{{}}},\"corners_evaluated\":{},\"corners_total\":{},\"regions\":[{}]}}",
        c.budget,
        c.evaluations,
        refused.join(","),
        c.corners_evaluated,
        c.corners_total,
        regions.join(","),
    ))
}

fn report(request: &Request, input: &str, found: &Extremum) -> Result<String, Failure> {
    let limit = match request.plan.limit {
        Some(l) => num(l, "limit")?,
        None => "null".into(),
    };
    let beyond = match request.plan.limit {
        Some(_) => found.minimal.is_some().to_string(),
        None => "null".into(),
    };
    let minimal = match &found.minimal {
        None => "null".to_string(),
        Some(m) => {
            let changed = m
                .changed
                .iter()
                .map(|&i| request.domain.dimensions[i].id.as_str());
            format!(
                "{{{},\"changed\":{},\"mode_changed\":{},\"evaluations\":{},\"request\":{}}}",
                sample_fields(request, &m.sample, "minimal_case")?,
                names(changed),
                m.mode_changed,
                m.evaluations,
                text(&request.case(m.sample.mode, &m.sample.point)?),
            )
        }
    };
    let mut boundaries = Vec::new();
    for t in &found.thresholds {
        boundaries.push(format!(
            "{{\"inside\":{{{}}},\"outside\":{{{}}}}}",
            sample_fields(request, &t.inside, "state_boundaries")?,
            sample_fields(request, &t.outside, "state_boundaries")?,
        ));
    }
    let seed = match request.plan.method {
        Method::DifferentialEvolution { seed } => seed.to_string(),
        _ => "null".into(),
    };
    let objective = match request.plan.sense {
        Sense::Largest => "maximize",
        Sense::Smallest => "minimize",
    };
    let mut out = format!(
        "{{\"schema\":{},\"command\":\"extremum\",\"status\":\"ok\",\"quantity\":{},\"unit\":\"{}\",\"objective\":\"{objective}\",\"limit\":{limit},",
        quote(REPORT_SCHEMA),
        request.quantity.json(),
        request.quantity.unit(),
    );
    let _ = write!(
        out,
        "\"extremum_method\":{},\"result_kind\":\"{}\",\"worst\":{{{}}},\"binding\":{},\"beyond_limit\":{beyond},\"minimal_case\":{minimal},\"state_boundaries\":[{}],\"coverage\":{},",
        method_json(found),
        found.label().kind().name(),
        sample_fields(request, &found.worst, "worst")?,
        binding_json(request, found),
        boundaries.join(","),
        coverage_json(request, found)?,
    );
    let _ = writeln!(
        out,
        "\"replay\":{{\"fs_extremum\":{},\"frankensim\":{},\"seed\":{seed},\"request_blake3\":\"{}\"}},\"no_claim\":{}}}",
        quote(fs_extremum::VERSION),
        quote(env!("CARGO_PKG_VERSION")),
        fs_blake3::hash_bytes(input.as_bytes()).to_hex(),
        quote(NO_CLAIM),
    );
    Ok(out)
}

/// A refusal of the search, with `fields` for its diagnostic.
fn search_failure(e: &ExtremumError) -> (Failure, String) {
    let (exit_code, code) = match e {
        ExtremumError::Input(_) => (exit::INPUT, "extremum.input"),
        ExtremumError::Cancelled => (exit::CANCELLED, "extremum.cancelled"),
        ExtremumError::NothingEvaluated(_) => (exit::REFUSED, "extremum.nothing_evaluated"),
        ExtremumError::Optimizer(_) => (exit::REFUSED, "extremum.optimizer"),
    };
    let fields = match e {
        ExtremumError::NothingEvaluated(codes) => {
            let codes: Vec<_> = codes
                .iter()
                .map(|(code, n)| format!("{}:{n}", quote(code)))
                .collect();
            format!(",\"refused\":{{{}}}", codes.join(","))
        }
        _ => String::new(),
    };
    let failure = Failure {
        exit_code,
        code: code.into(),
        message: e.to_string(),
    };
    (failure, fields)
}

fn compute(args: &[OsString]) -> Result<String, (Failure, String)> {
    let plain = |f: Failure| (f, String::new());
    let (path, materials) = arguments(args).map_err(|_| {
        plain(Failure {
            exit_code: exit::USAGE,
            code: "extremum.usage".into(),
            message: HELP.into(),
        })
    })?;
    let mut input = String::new();
    File::open(std::path::Path::new(path))
        .and_then(|f| f.take(MAX_INPUT_BYTES + 1).read_to_string(&mut input))
        .map_err(|e| plain(bad(e.to_string())))?;
    if input.len() as u64 > MAX_INPUT_BYTES {
        return Err(plain(bad("request exceeds 16 MiB")));
    }
    let cards = line::Cards::admit(&materials).map_err(plain)?;
    let request = parse(&input).map_err(|f| {
        plain(Failure {
            code: "extremum.input".into(),
            ..f
        })
    })?;
    // A network the solver cannot read is a fault of the request, not a point
    // without a value.
    let nominal: Vec<f64> = request
        .domain
        .dimensions
        .iter()
        .map(|d| d.nominal)
        .collect();
    for (mode, id) in request.domain.modes.iter().enumerate() {
        let read = request
            .case(mode, &nominal)
            .and_then(|n| match parse_root(&n, &cards) {
                Ok(_) => Ok(()),
                Err(coupled::Rejected::Failure(f)) => Err(f),
                Err(coupled::Rejected::Built(e)) => Err(solve_failure(&e, None)),
            });
        if let Err(mut f) = read {
            f.message = format!("network in mode {id:?}: {}", f.message);
            return Err(plain(f));
        }
    }
    let found = in_cx(|cx| {
        search(&request.domain, &request.plan, cx, &mut |mode, point| {
            request
                .case(mode, point)
                .and_then(|n| request.observe(&n, &cards))
                .map_err(|f| f.code)
        })
    })
    .map_err(|e| search_failure(&e))?;
    report(&request, &input, &found).map_err(plain)
}

/// The verb.
pub(crate) fn run(args: &[OsString], json_mode: bool) -> CommandOutput {
    let ok = |stdout| CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    };
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        return ok(if json_mode {
            format!(
                "{{\"schema\":{},\"command\":\"extremum\",\"status\":\"ok\",\"help\":{}}}\n",
                quote(REPORT_SCHEMA),
                quote(HELP)
            )
        } else {
            HELP.into()
        });
    }
    let (failure, fields) = match compute(args) {
        Ok(stdout) => return ok(stdout),
        Err(refusal) => refusal,
    };
    let stderr = if json_mode {
        format!(
            "{{\"schema\":{},\"code\":{},\"message\":{}{fields}}}\n",
            quote(DIAGNOSTIC_SCHEMA),
            quote(&failure.code),
            quote(&failure.message)
        )
    } else {
        format!("{}: {}\n", failure.code, failure.message)
    };
    CommandOutput {
        exit_code: failure.exit_code,
        stdout: String::new(),
        stderr,
    }
}
